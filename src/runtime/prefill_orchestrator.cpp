#include "runtime/prefill_orchestrator.h"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/kv_page_abi.h"
#include "qwen4/push_constants_1c.h"
#include "qwen4/push_constants_2a.h"

namespace qwen4::runtime {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline uint32_t div_up(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

void cmd_compute_barrier(VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
}

void cmd_transfer_to_compute_barrier(VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
}

void cmd_compute_to_transfer_barrier(VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
}

void cmd_transfer_to_host_barrier(VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
}

template <typename PcT>
void cmd_dispatch(VkCommandBuffer cmd,
                  const Q4PipelineEntry& entry,
                  const PcT& pc,
                  uint32_t gx, uint32_t gy, uint32_t gz) noexcept {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
    vkCmdPushConstants(cmd, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PcT), &pc);
    vkCmdDispatch(cmd, gx, gy, gz);
}

struct BorrowedSlotInfo {
    uint32_t    layer_id        = 0u;
    uint32_t    expert_id       = 0u;
    uint32_t    vram_slot_idx   = 0u;
    uint64_t    file_offset_4p5 = 0ULL;
    const void* ram_ptr         = nullptr; // Non-null for Elastic ram_4p5 shadow slots -> fast RAM DMA restore!
};

constexpr uint32_t kColdRingMaxWave   = 8u;  // Up to 8 experts/wave on Headless (4 on Wayland)
constexpr uint64_t kGttWaveBankStride = 16ULL * 1024ULL * 1024ULL; // 4 banks in [0..64 MiB), Aux in [96..128 MiB)

struct PrefillArenaLayout {
    uint64_t base_off        = 0ULL;
    uint64_t base_bda        = 0ULL;
    uint64_t total_bytes     = 0ULL;
    uint32_t b_dense         = 256u;
    uint32_t wave_slots      = 4u;
    uint64_t cold_ring_off   = 0ULL; // Contiguous 4 KiB-aligned byte-packed cold-expert ring!
    uint64_t cold_ring_bytes = 0ULL;

    // Persistent across L=0..39 for one macro-chunk [B_chunk]
    uint64_t x_stream       = 0ULL; // [B_chunk, 4, 2048] FP32
    uint64_t mixed_moe      = 0ULL; // [B_chunk, 2048] FP32
    uint64_t moe_accum      = 0ULL; // [B_chunk, 2048] FP32
    uint64_t inj_attn       = 0ULL; // [B_chunk, 4] FP32
    uint64_t inj_mlp        = 0ULL; // [B_chunk, 4] FP32
    uint64_t router_logits  = 0ULL; // [B_chunk, 256] FP32
    uint64_t shared_gate    = 0ULL; // [B_chunk] FP32
    uint64_t cold_ring[2][kColdRingMaxWave]{}; // Wayland 2-bank alias inside cold_ring_off

    // Aliased scratch region base
    uint64_t scratch_base   = 0ULL;
    uint64_t hc_mixed       = 0ULL; // [B_dense, 2048] FP32
    uint64_t mixer_out      = 0ULL; // [B_dense, 2048] FP32
    uint64_t sub_base       = 0ULL; // Aliased across HC / PLE / GDN / QSA

    // Embed temp
    uint64_t embed_f16      = 0ULL; // [B_chunk, 2048] FP16

    // HC temp (aliases sub_base)
    uint64_t h_norm         = 0ULL; // [B_dense, 8192] FP32
    uint64_t hc_z256        = 0ULL; // [B_dense, 256] FP32
    uint64_t hc_wup         = 0ULL; // [B_dense, 8192] FP32

    // PLE temp (aliases sub_base)
    uint64_t ple_engram     = 0ULL; // [B_dense, 2048] FP32
    uint64_t ple_key        = 0ULL; // [B_dense, 8192] FP32
    uint64_t ple_val        = 0ULL; // [B_dense, 2048] FP32
    uint64_t ple_conv_tmp   = 0ULL; // [9, 8192] FP32 (288 KiB)

    // GDN temp (aliases sub_base)
    uint64_t gdn_qkv        = 0ULL; // [B_dense, 8192] FP32
    uint64_t gdn_z          = 0ULL; // [B_dense, 4096] FP32
    uint64_t gdn_a          = 0ULL; // [B_dense, 32] FP32
    uint64_t gdn_b          = 0ULL; // [B_dense, 32] FP32
    uint64_t gdn_q          = 0ULL; // [B_dense, 2048] FP32
    uint64_t gdn_k          = 0ULL; // [B_dense, 2048] FP32
    uint64_t gdn_v          = 0ULL; // [B_dense, 4096] FP32
    uint64_t gdn_g          = 0ULL; // [B_dense, 32] FP32
    uint64_t gdn_beta       = 0ULL; // [B_dense, 32] FP32
    uint64_t gdn_o          = 0ULL; // [B_dense, 4096] FP16
    uint64_t gdn_conv_tmp   = 0ULL; // [3, 8192] FP32 (96 KiB)

    // QSA temp (aliases sub_base)
    uint64_t qsa_q_gate     = 0ULL; // [B_dense, 8192] FP32
    uint64_t qsa_k          = 0ULL; // [B_dense, 512] FP32
    uint64_t qsa_v          = 0ULL; // [B_dense, 512] FP32
    uint64_t qsa_idx_qk     = 0ULL; // [B_dense, 640] FP32
    uint64_t qsa_q_rot      = 0ULL; // [B_dense, 4096] FP16
    uint64_t qsa_q_idx_rot  = 0ULL; // [B_dense, 512] FP16
    uint64_t qsa_o_fa2      = 0ULL; // [B_dense, 4096] FP16
    uint64_t qsa_o_gated    = 0ULL; // [B_dense, 4096] FP16
    uint64_t qsa_idx_scores = 0ULL; // [64, 66048] u32
    uint64_t qsa_idx_hist   = 0ULL; // [64, 2048] u32
    uint64_t qsa_sel_blk    = 0ULL; // [B_dense, 512] u32
    uint64_t qsa_tail_tmp   = 0ULL; // [4, 128] FP32 (2 KiB)

    // MoE temp (aliases scratch_base; no moe_x_exp or moe_down needed for routed experts!)
    uint64_t moe_tok_ids    = 0ULL; // [B_chunk * 8] u32
    uint64_t moe_tok_wts    = 0ULL; // [B_chunk * 8] FP32
    uint64_t moe_gate       = 0ULL; // [512, 512] FP32
    uint64_t moe_up         = 0ULL; // [512, 512] FP32
    uint64_t moe_mid        = 0ULL; // [512, 512] FP16
    uint64_t moe_shared_dn  = 0ULL; // [512, 2048] FP32 (shared expert only)

    uint64_t bda(uint64_t off) const noexcept { return base_bda + (off - base_off); }
};

PrefillArenaLayout compute_arena_layout(uint64_t base_off,
                                        uint64_t base_bda,
                                        uint32_t b_chunk,
                                        uint32_t b_dense,
                                        uint32_t wave_slots,
                                        uint64_t cold_ring_bytes) noexcept {
    PrefillArenaLayout l{};
    l.base_off        = base_off;
    l.base_bda        = base_bda;
    l.b_dense         = b_dense;
    l.wave_slots      = wave_slots;
    const uint64_t min_ring_bytes = 2ULL * static_cast<uint64_t>(wave_slots) * kSlot4p5Bytes;
    l.cold_ring_bytes = align_up_u64(std::max(cold_ring_bytes, min_ring_bytes), 4096ULL);

    uint64_t cur = base_off;
    auto alloc = [&](uint64_t bytes, uint64_t align = 256ULL) -> uint64_t {
        cur = align_up_u64(cur, align);
        uint64_t off = cur;
        cur += bytes;
        return off;
    };

    const uint64_t bd = static_cast<uint64_t>(b_dense);

    l.x_stream      = alloc(static_cast<uint64_t>(b_chunk) * 4ULL * kHiddenDim * sizeof(float), 4096ULL);
    l.mixed_moe     = alloc(static_cast<uint64_t>(b_chunk) * kHiddenDim * sizeof(float), 4096ULL);
    l.moe_accum     = alloc(static_cast<uint64_t>(b_chunk) * kHiddenDim * sizeof(float), 4096ULL);
    l.inj_attn      = alloc(static_cast<uint64_t>(b_chunk) * 4ULL * sizeof(float), 256ULL);
    l.inj_mlp       = alloc(static_cast<uint64_t>(b_chunk) * 4ULL * sizeof(float), 256ULL);
    l.router_logits = alloc(static_cast<uint64_t>(b_chunk) * 256ULL * sizeof(float), 256ULL);
    l.shared_gate   = alloc(static_cast<uint64_t>(b_chunk) * sizeof(float), 256ULL);

    l.cold_ring_off = alloc(l.cold_ring_bytes, 4096ULL);
    for (uint32_t b = 0u; b < 2u; ++b) {
        for (uint32_t s = 0u; s < wave_slots; ++s) {
            l.cold_ring[b][s] = l.cold_ring_off +
                                static_cast<uint64_t>(b * wave_slots + s) * align_up_u64(kSlot4p5Bytes, 4096ULL);
        }
    }

    l.scratch_base = align_up_u64(cur, 4096ULL);
    uint64_t max_end = l.scratch_base;

    // 1. Embed temp
    {
        uint64_t p = l.scratch_base;
        l.embed_f16 = p; p += align_up_u64(static_cast<uint64_t>(b_chunk) * kHiddenDim * sizeof(uint16_t), 256ULL);
        max_end = std::max(max_end, p);
    }

    // Shared mixer I/O inside scratch_base
    {
        uint64_t p = l.scratch_base;
        l.hc_mixed  = p; p += align_up_u64(bd * kHiddenDim * sizeof(float), 256ULL);
        l.mixer_out = p; p += align_up_u64(bd * kHiddenDim * sizeof(float), 256ULL);
        l.sub_base  = align_up_u64(p, 4096ULL);
    }

    // 2. HC temp
    {
        uint64_t p = l.sub_base;
        l.h_norm  = p; p += align_up_u64(bd * 8192ULL * sizeof(float), 256ULL);
        l.hc_z256 = p; p += align_up_u64(bd * 256ULL * sizeof(float), 256ULL);
        l.hc_wup  = p; p += align_up_u64(bd * 8192ULL * sizeof(float), 256ULL);
        max_end = std::max(max_end, p);
    }

    // 3. PLE temp
    {
        uint64_t p = l.sub_base;
        l.ple_engram   = p; p += align_up_u64(bd * kHiddenDim * sizeof(float), 256ULL);
        l.ple_key      = p; p += align_up_u64(bd * 8192ULL * sizeof(float), 256ULL);
        l.ple_val      = p; p += align_up_u64(bd * kHiddenDim * sizeof(float), 256ULL);
        l.ple_conv_tmp = p; p += align_up_u64(9ULL * 8192ULL * sizeof(float), 256ULL);
        max_end = std::max(max_end, p);
    }

    // 4. GDN temp
    {
        uint64_t p = l.sub_base;
        l.gdn_qkv      = p; p += align_up_u64(bd * 8192ULL * sizeof(float), 256ULL);
        l.gdn_z        = p; p += align_up_u64(bd * 4096ULL * sizeof(float), 256ULL);
        l.gdn_a        = p; p += align_up_u64(bd * 32ULL * sizeof(float), 256ULL);
        l.gdn_b        = p; p += align_up_u64(bd * 32ULL * sizeof(float), 256ULL);
        l.gdn_q        = p; p += align_up_u64(bd * 2048ULL * sizeof(float), 256ULL);
        l.gdn_k        = p; p += align_up_u64(bd * 2048ULL * sizeof(float), 256ULL);
        l.gdn_v        = p; p += align_up_u64(bd * 4096ULL * sizeof(float), 256ULL);
        l.gdn_g        = p; p += align_up_u64(bd * 32ULL * sizeof(float), 256ULL);
        l.gdn_beta     = p; p += align_up_u64(bd * 32ULL * sizeof(float), 256ULL);
        l.gdn_o        = p; p += align_up_u64(bd * 4096ULL * sizeof(uint16_t), 256ULL);
        l.gdn_conv_tmp = p; p += align_up_u64(3ULL * 8192ULL * sizeof(float), 256ULL);
        max_end = std::max(max_end, p);
    }

    // 5. QSA temp
    {
        uint64_t p = l.sub_base;
        l.qsa_q_gate     = p; p += align_up_u64(bd * 8192ULL * sizeof(float), 256ULL);
        l.qsa_k          = p; p += align_up_u64(bd * 512ULL * sizeof(float), 256ULL);
        l.qsa_v          = p; p += align_up_u64(bd * 512ULL * sizeof(float), 256ULL);
        l.qsa_idx_qk     = p; p += align_up_u64(bd * 640ULL * sizeof(float), 256ULL);
        l.qsa_q_rot      = p; p += align_up_u64(bd * 4096ULL * sizeof(uint16_t), 256ULL);
        l.qsa_q_idx_rot  = p; p += align_up_u64(bd * 512ULL * sizeof(uint16_t), 256ULL);
        l.qsa_o_fa2      = p; p += align_up_u64(bd * 4096ULL * sizeof(uint16_t), 256ULL);
        l.qsa_o_gated    = p; p += align_up_u64(bd * 4096ULL * sizeof(uint16_t), 256ULL);
        l.qsa_idx_scores = p; p += align_up_u64(64ULL * 66048ULL * sizeof(uint32_t), 256ULL);
        l.qsa_idx_hist   = p; p += align_up_u64(64ULL * 2048ULL * sizeof(uint32_t), 256ULL);
        l.qsa_sel_blk    = p; p += align_up_u64(bd * 512ULL * sizeof(uint32_t), 256ULL);
        l.qsa_tail_tmp   = p; p += align_up_u64(4ULL * 128ULL * sizeof(float), 256ULL);
        max_end = std::max(max_end, p);
    }

    // 6. MoE temp (aliases scratch_base)
    {
        uint64_t p = l.scratch_base;
        l.moe_tok_ids   = p; p += align_up_u64(static_cast<uint64_t>(b_chunk) * 8ULL * sizeof(uint32_t), 256ULL);
        l.moe_tok_wts   = p; p += align_up_u64(static_cast<uint64_t>(b_chunk) * 8ULL * sizeof(float), 256ULL);
        l.moe_gate      = p; p += align_up_u64(512ULL * kMoeInterDim * sizeof(float), 256ULL);
        l.moe_up        = p; p += align_up_u64(512ULL * kMoeInterDim * sizeof(float), 256ULL);
        l.moe_mid       = p; p += align_up_u64(512ULL * kMoeInterDim * sizeof(uint16_t), 256ULL);
        l.moe_shared_dn = p; p += align_up_u64(512ULL * kHiddenDim * sizeof(float), 256ULL);
        max_end = std::max(max_end, p);
    }

    l.total_bytes = align_up_u64(max_end - base_off, 4096ULL);
    return l;
}

void compute_router_top8(const float* logits_256, uint32_t out_ids[8], float out_wts[8]) noexcept {
    float max_l = logits_256[0];
    for (uint32_t e = 1u; e < 256u; ++e) {
        if (logits_256[e] > max_l) max_l = logits_256[e];
    }
    bool picked[256]{};
    float top_l[8]{};
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t best_e = 0u;
        float best_v = -1e38f;
        bool first = true;
        for (uint32_t e = 0u; e < 256u; ++e) {
            if (picked[e]) continue;
            const float v = logits_256[e];
            if (first || v > best_v) {
                best_v = v;
                best_e = e;
                first = false;
            }
        }
        picked[best_e] = true;
        out_ids[k] = best_e;
        top_l[k]   = best_v;
    }
    float sum_exp = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        out_wts[k] = std::exp(top_l[k] - max_l);
        sum_exp += out_wts[k];
    }
    const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.125f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        out_wts[k] *= inv_s;
    }
}

bool pread_exact(int fd, void* dst, size_t bytes, uint64_t offset) noexcept {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = bytes;
    uint64_t off = offset;
    while (rem > 0u) {
        const ssize_t n = ::pread(fd, p, rem, static_cast<off_t>(off));
        if (n <= 0) return false;
        p   += static_cast<size_t>(n);
        off += static_cast<uint64_t>(n);
        rem -= static_cast<size_t>(n);
    }
    return true;
}

// Multi-threaded RAM -> GTT memcpy task for WorkerPool (saturates dual-channel DDR4!)
struct ParallelCopyJob {
    struct Item {
        const void* src;
        void*       dst;
        size_t      bytes;
    };
    Item     items[kColdRingMaxWave]{};
    uint32_t count = 0u;
};

void parallel_copy_worker(int tid, int /*num_workers*/, void* ctx) noexcept {
    // Phase 2A Slice 4E: 3 threads (Cores 1..3) saturate Zen 3 dual-channel DDR4 -> MemType[5] GTT
    // while staying L3-resident (<= 11 MiB/wave) AND leaving Cores 4..5 100% free for AsyncEngram!
    if (tid >= 3) return;
    const auto* job = static_cast<const ParallelCopyJob*>(ctx);
    for (uint32_t i = static_cast<uint32_t>(tid); i < job->count; i += 3u) {
        std::memcpy(job->items[i].dst, job->items[i].src, job->items[i].bytes);
    }
}

} // namespace

PrefillOrchestrator::~PrefillOrchestrator() {
    shutdown();
}

void PrefillOrchestrator::shutdown() noexcept {
    if (device_ == VK_NULL_HANDLE) {
        initialized_ = false;
        return;
    }
    for (uint32_t i = 0u; i < kNumCmdBanks; ++i) {
        if (fence_[i] != VK_NULL_HANDLE) {
            vkDestroyFence(device_, fence_[i], nullptr);
            fence_[i] = VK_NULL_HANDLE;
        }
        cb_[i] = VK_NULL_HANDLE;
        xfer_cb_[i] = VK_NULL_HANDLE;
        in_flight_[i] = false;
    }
    if (compute_.sem) vkDestroySemaphore(device_, compute_.sem, nullptr);
    compute_ = {};
    if (uploads_.sem != VK_NULL_HANDLE) {
        vkDestroySemaphore(device_, uploads_.sem, nullptr);
        uploads_.sem = VK_NULL_HANDLE;
    }
    if (prof_qpool_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, prof_qpool_, nullptr);
        prof_qpool_ = VK_NULL_HANDLE;
    }
    if (fa2_dpool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, fa2_dpool_, nullptr);
        fa2_dpool_ = VK_NULL_HANDLE;
        fa2_dset_  = VK_NULL_HANDLE;
    }
    pipes_.shutdown();
    device_         = VK_NULL_HANDLE;
    use_async_xfer_ = false;
    uploads_ = {};
    initialized_    = false;
}

Q4Status PrefillOrchestrator::init(const VkContext& vk,
                                   const std::string& shader_dir,
                                   const std::string& isa_dump_dir,
                                   std::string* err) {
    shutdown();
    if (!vk.is_initialized()) {
        if (err) *err = "PrefillOrchestrator::init: VkContext not initialized";
        return Q4Status::INVALID_ARGUMENT;
    }
    device_ = vk.device();

    Q4Status st = pipes_.init(device_, shader_dir, isa_dump_dir);
    if (!is_ok(st)) {
        if (err) *err = "PrefillOrchestrator::init: PrefillPipelines::init failed";
        shutdown();
        return st;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = vk.command_pool();
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = kNumCmdBanks;
    if (vkAllocateCommandBuffers(device_, &cbai, cb_) != VK_SUCCESS) {
        if (err) *err = "PrefillOrchestrator::init: vkAllocateCommandBuffers failed";
        shutdown();
        return Q4Status::VK_COMMAND_FAILED;
    }

    use_async_xfer_ = vk.has_async_transfer_queue() && vk.has_timeline_semaphore() &&
                      (vk.transfer_command_pool() != VK_NULL_HANDLE);
    if (use_async_xfer_) {
        VkCommandBufferAllocateInfo xcbai{};
        xcbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        xcbai.commandPool        = vk.transfer_command_pool();
        xcbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        xcbai.commandBufferCount = kNumCmdBanks;
        if (vkAllocateCommandBuffers(device_, &xcbai, xfer_cb_) != VK_SUCCESS) {
            use_async_xfer_ = false;
        }
    }

    if (vk.has_timeline_semaphore()) {
        VkSemaphoreTypeCreateInfo stci{};
        stci.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue  = 0ULL;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;
        if (vkCreateSemaphore(device_, &sci, nullptr, &uploads_.sem) != VK_SUCCESS ||
            vkCreateSemaphore(device_, &sci, nullptr, &compute_.sem) != VK_SUCCESS) {
            use_async_xfer_ = false;
        }
        uploads_.submitted = 0ULL;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    for (uint32_t i = 0u; i < kNumCmdBanks; ++i) {
        if (vkCreateFence(device_, &fci, nullptr, &fence_[i]) != VK_SUCCESS) {
            if (err) *err = "PrefillOrchestrator::init: vkCreateFence failed";
            shutdown();
            return Q4Status::VK_COMMAND_FAILED;
        }
    }

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes    = &dps;
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &fa2_dpool_) != VK_SUCCESS) {
        if (err) *err = "PrefillOrchestrator::init: vkCreateDescriptorPool failed";
        shutdown();
        return Q4Status::VK_PIPELINE_CREATE_FAILED;
    }

    VkDescriptorSetLayout dsl = pipes_.prefill_fa2_ds_layout();
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = fa2_dpool_;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts        = &dsl;
    if (vkAllocateDescriptorSets(device_, &dsai, &fa2_dset_) != VK_SUCCESS) {
        if (err) *err = "PrefillOrchestrator::init: vkAllocateDescriptorSets failed";
        shutdown();
        return Q4Status::VK_PIPELINE_CREATE_FAILED;
    }

    VkQueryPoolCreateInfo qpci{};
    qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 32u;
    if (vkCreateQueryPool(device_, &qpci, nullptr, &prof_qpool_) != VK_SUCCESS) {
        prof_qpool_ = VK_NULL_HANDLE; // non-fatal optional profiling pool
    }

    initialized_ = true;
    return Q4Status::OK;
}

Q4Status PrefillOrchestrator::wait_bank(const VkContext& vk, uint32_t bank, double* out_wait_ms, std::string* err) {
    if (!in_flight_[bank]) {
        if (out_wait_ms) *out_wait_ms = 0.0;
        return Q4Status::OK;
    }
    const auto t0 = Clock::now();
    if (vkWaitForFences(vk.device(), 1u, &fence_[bank], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        if (err) *err = "PrefillOrchestrator::wait_bank: vkWaitForFences failed";
        return Q4Status::VK_COMMAND_FAILED;
    }
    vkResetFences(vk.device(), 1u, &fence_[bank]);
    in_flight_[bank] = false;
    if (out_wait_ms) *out_wait_ms = elapsed_ms(t0, Clock::now());
    return Q4Status::OK;
}

Q4Status PrefillOrchestrator::submit_and_wait(const VkContext& vk,
                                              uint32_t bank,
                                              double* out_submit_ms,
                                              std::string* err) {
    if (vkEndCommandBuffer(cb_[bank]) != VK_SUCCESS) {
        if (err) *err = "PrefillOrchestrator::submit_and_wait: vkEndCommandBuffer failed";
        return Q4Status::VK_COMMAND_FAILED;
    }
    const auto t0 = Clock::now();
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cb_[bank];
    if (vkQueueSubmit(vk.compute_queue(), 1u, &si, fence_[bank]) != VK_SUCCESS) {
        if (err) *err = "PrefillOrchestrator::submit_and_wait: vkQueueSubmit failed";
        return Q4Status::VK_COMMAND_FAILED;
    }
    if (vkWaitForFences(vk.device(), 1u, &fence_[bank], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        if (err) *err = "PrefillOrchestrator::submit_and_wait: vkWaitForFences failed";
        return Q4Status::VK_COMMAND_FAILED;
    }
    vkResetFences(vk.device(), 1u, &fence_[bank]);
    in_flight_[bank] = false;
    if (out_submit_ms) *out_submit_ms = elapsed_ms(t0, Clock::now());
    return Q4Status::OK;
}

Q4Status PrefillOrchestrator::run_prefill(const PrefillExecContext& ctx,
                                          const uint32_t* token_ids,
                                          uint32_t count,
                                          uint32_t out_next_engram_ctx[2],
                                          PrefillStats* out_stats,
                                          std::string* err) {
    if (!initialized_ || !ctx.vk || !ctx.arena || !ctx.staging || !ctx.ert || !ctx.q4k ||
        !ctx.weights || !ctx.rt_bdas || !ctx.cfg || !ctx.embed_table || !token_ids || count == 0u) {
        if (err) *err = "PrefillOrchestrator::run_prefill: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    const auto total_t0 = Clock::now();
    PrefillStats stats{};
    stats.tokens_prefilled = count;
    stats.used_async_sdma  = use_async_xfer_;

    const VkContext& vk          = *ctx.vk;
    const VramArena& arena       = *ctx.arena;
    const StagingRing& staging   = *ctx.staging;
    const ErtTable& ert          = *ctx.ert;
    const io::Q4kReader& q4k     = *ctx.q4k;
    const uint32_t num_l         = q4k.header().num_layers;
    const uint32_t hot_cap       = arena.hot_expert_slot_count();
    const bool is_wayland        = (ctx.cfg->profile == Q4RuntimeProfile::WAYLAND_32K);
    const auto& sindex           = q4k.slot_index();

    // 1. Find contiguous unlocked VRAM tail strictly above all LOCK_PINNED slots
    uint32_t max_pinned_slot = 0u;
    bool has_pinned = false;
    for (uint32_t l = 0u; l < num_l; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& ent = ert.entry(l, e);
            if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT &&
                ert_get_lock_state(ent) == Q4ErtLockState::PINNED) {
                const uint32_t vs = ert_get_vram_slot(ent);
                if (!has_pinned || vs > max_pinned_slot) {
                    max_pinned_slot = vs;
                    has_pinned = true;
                }
            }
        }
    }
    const uint32_t first_unlock_slot = has_pinned ? (max_pinned_slot + 1u) : 0u;
    if (first_unlock_slot >= hot_cap) {
        if (err) *err = "PrefillOrchestrator: no unlocked VRAM tail slots available";
        return Q4Status::OUT_OF_MEMORY;
    }
    const uint32_t avail_tail_slots = hot_cap - first_unlock_slot;

    // Phase 2A Slice 4C:
    // - Headless (B >= 1,024): widen b_dense -> 2,048 (1x cold Q8 weight read instead of 4x!) + byte-packed
    //   320 MiB cold-expert prefetch ring (~215-230 experts, 100% of a layer!) strictly below active KV frontier.
    // - Wayland stays strictly conservative (b_dense = 256, 2x4 ring = 13.5 MiB, <= 28 ms/submit).
    const uint32_t req_wave_slots = is_wayland ? 4u : 8u;
    uint32_t b_chunk = std::min<uint32_t>(2048u, std::max<uint32_t>(256u, div_up(count, 256u) * 256u));
    uint32_t b_dense = is_wayland ? 256u : b_chunk;
    uint32_t wave_slots = req_wave_slots;
    uint64_t cold_ring_bytes = 2ULL * static_cast<uint64_t>(wave_slots) * align_up_u64(kSlot4p5Bytes, 4096ULL);

    PrefillArenaLayout layout{};
    uint32_t needed_slots = 0u;
    while (b_chunk >= 256u) {
        bool fit = false;
        if (is_wayland) {
            b_dense = 256u;
            const uint64_t wl_ring = 2ULL * static_cast<uint64_t>(wave_slots) * align_up_u64(kSlot4p5Bytes, 4096ULL);
            layout = compute_arena_layout(0ULL, 0ULL, b_chunk, b_dense, wave_slots, wl_ring);
            needed_slots = static_cast<uint32_t>((layout.total_bytes + kSlot4p5Bytes - 1ULL) / kSlot4p5Bytes);
            if (needed_slots + 64u <= avail_tail_slots || (b_chunk == 256u && needed_slots <= avail_tail_slots)) {
                cold_ring_bytes = wl_ring;
                fit = true;
            }
        } else {
            struct RingCand { uint32_t bd; uint64_t ring_mib; };
            const RingCand cands_large[8] = {
                {2048u, 320ULL}, {2048u, 256ULL},
                {1024u, 320ULL}, {1024u, 224ULL},
                { 512u, 256ULL}, { 512u, 192ULL},
                { 512u, 128ULL}, { 256u,  32ULL},
            };
            const RingCand cands_small[2] = {
                {512u, 32ULL}, {256u, 32ULL},
            };
            const RingCand* cands = (count >= 1024u) ? cands_large : cands_small;
            const uint32_t n_cands = (count >= 1024u) ? 8u : 2u;
            for (uint32_t ci = 0u; ci < n_cands; ++ci) {
                const uint32_t bd_try = std::min(cands[ci].bd, b_chunk);
                const uint64_t rb_try = cands[ci].ring_mib * 1024ULL * 1024ULL;
                layout = compute_arena_layout(0ULL, 0ULL, b_chunk, bd_try, wave_slots, rb_try);
                needed_slots = static_cast<uint32_t>((layout.total_bytes + kSlot4p5Bytes - 1ULL) / kSlot4p5Bytes);
                if (needed_slots + 64u <= avail_tail_slots ||
                    (b_chunk == 256u && ci + 1u == n_cands && needed_slots <= avail_tail_slots)) {
                    b_dense = bd_try;
                    cold_ring_bytes = layout.cold_ring_bytes;
                    fit = true;
                    break;
                }
            }
        }
        if (fit) break;
        b_chunk /= 2u;
    }
    if (needed_slots > avail_tail_slots) {
        if (err) *err = "PrefillOrchestrator: insufficient unlocked VRAM tail for transient workspace";
        return Q4Status::OUT_OF_MEMORY;
    }

    const uint32_t borrow_start_slot = hot_cap - needed_slots;
    const uint64_t borrow_base_off   = arena.expert_slot_offset(borrow_start_slot);
    const uint64_t borrow_base_bda   = arena.expert_slot_bda(borrow_start_slot);
    layout = compute_arena_layout(borrow_base_off, borrow_base_bda, b_chunk, b_dense, wave_slots, cold_ring_bytes);

    // Hard overlap == 0 guard: transient workspace + prefetch ring MUST stay strictly above PINNED slots
    // and strictly below active top-down KV watermark!
    if (borrow_start_slot < first_unlock_slot ||
        borrow_base_off + layout.total_bytes > arena.top_down_frontier_offset()) {
        if (err) *err = "PrefillOrchestrator: transient borrow would overlap PINNED slots or active KV frontier";
        return Q4Status::VK_VRAM_BUDGET_EXCEEDED;
    }

    stats.borrowed_vram_slots = needed_slots;
    stats.prefetch_ring_slots = static_cast<uint32_t>(layout.cold_ring_bytes / kSlot3p5Bytes);
    stats.prefetch_ring_mib   = static_cast<double>(layout.cold_ring_bytes) / (1024.0 * 1024.0);
    stats.macro_chunk_size    = b_chunk;

    // Resolve CPU RAM 4.5-bpw pointer ONLY for slots backed by ram_4p5 (< num_slots_4p5).
    // Elastic VRAM slots backed by ram_3p5 (>= num_slots_4p5) MUST return nullptr so
    // restore reads their native 4.5-bpw image from .q4k slab_4p5 (NEVER memcpy Q3_SYM_E4M3!).
    auto resolve_ram_ptr = [&](uint32_t l, uint32_t e) -> const void* {
        const Q4ErtEntry& ent = ert.entry(l, e);
        const uint32_t rslot  = ert_get_ram_slot(ent);
        if (ctx.uring_pool && ctx.uring_pool->is_initialized() &&
            rslot < ctx.uring_pool->num_slots_4p5()) {
            return ctx.uring_pool->slot_ptr(rslot);
        }
        return nullptr;
    };

    // Record all VRAM experts occupying [borrow_start_slot .. hot_cap - 1] for deterministic restore.
    // Note: Tail Elastic ram_4p5 shadow slots resolve via resolve_ram_ptr() -> fast RAM->GTT DMA restore!
    std::vector<BorrowedSlotInfo> borrowed_experts;
    borrowed_experts.reserve(needed_slots);
    for (uint32_t l = 0u; l < num_l; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& ent = ert.entry(l, e);
            if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT &&
                ert_get_vram_slot(ent) >= borrow_start_slot) {
                const uint32_t flat = ert_flat_index(l, e);
                borrowed_experts.push_back(BorrowedSlotInfo{
                    l, e, ert_get_vram_slot(ent), sindex[flat].file_offset_4p5, resolve_ram_ptr(l, e)
                });
            }
        }
    }

    // Update FA-2 descriptor set ONCE for the borrowed arena offsets (0 dynamic allocs!)
    {
        const VkDeviceSize q_bytes = static_cast<VkDeviceSize>(b_dense) * 4096ULL * sizeof(uint16_t);
        const VkDeviceSize o_bytes = static_cast<VkDeviceSize>(b_dense) * 4096ULL * sizeof(uint16_t);
        VkDescriptorBufferInfo dbis[4] = {
            {arena.buffer(), layout.qsa_q_rot, q_bytes},
            {arena.buffer(), layout.qsa_q_rot, 64ULL},
            {arena.buffer(), layout.qsa_q_rot, 64ULL},
            {arena.buffer(), layout.qsa_o_fa2, o_bytes},
        };
        VkWriteDescriptorSet ws[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            ws[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet          = fa2_dset_;
            ws[i].dstBinding      = i;
            ws[i].descriptorCount = 1u;
            ws[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo     = &dbis[i];
        }
        vkUpdateDescriptorSets(vk.device(), 4u, ws, 0u, nullptr);
    }

    auto wait_timeline = [&](const PrefillStream& stream, uint64_t target_val,
                             double* out_ms, std::string* werr) -> Q4Status {
        const auto t0 = Clock::now();
        if (stream.wait(device_, target_val) != VK_SUCCESS) {
            if (werr) *werr = "PrefillOrchestrator: vkWaitSemaphores failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
        if (out_ms) *out_ms = elapsed_ms(t0, Clock::now());
        return Q4Status::OK;
    };

    // O_DIRECT-safe read of a single expert slot (<= 2 MiB) into GTT staging via UringPool bounce
    auto read_slot_to_gtt = [&](uint64_t file_offset, size_t bytes, uint8_t* dst_gtt, std::string* rerr) -> Q4Status {
        if (ctx.uring_pool && ctx.uring_pool->bulk_stage_ptr(0u) != nullptr &&
            bytes <= ctx.uring_pool->bulk_stage_bytes()) {
            void* bounce = ctx.uring_pool->bulk_stage_ptr(0u);
            if (ctx.uring_pool->rings_initialized()) {
                Q4Status st = ctx.uring_pool->read_fixed_bulk(q4k.fd(), file_offset, bytes, 0u, rerr);
                if (!is_ok(st)) return st;
            } else {
                if (!pread_exact(q4k.fd(), bounce, bytes, file_offset)) {
                    if (rerr) *rerr = "PrefillOrchestrator: pread_exact into bulk bounce failed";
                    return Q4Status::IO_READ_FAILED;
                }
            }
            std::memcpy(dst_gtt, bounce, bytes);
            return Q4Status::OK;
        }
        void* tmp = nullptr;
        if (posix_memalign(&tmp, kPageAlignBytes, bytes) != 0 || !tmp) {
            if (rerr) *rerr = "PrefillOrchestrator: OOM allocating temporary slot bounce";
            return Q4Status::OUT_OF_MEMORY;
        }
        const bool ok = pread_exact(q4k.fd(), tmp, bytes, file_offset);
        if (ok) std::memcpy(dst_gtt, tmp, bytes);
        std::free(tmp);
        if (!ok) {
            if (rerr) *rerr = "PrefillOrchestrator: pread_exact fallback failed";
            return Q4Status::IO_READ_FAILED;
        }
        return Q4Status::OK;
    };

    // Restore all borrowed VRAM tail slots (fast 4-bank SDMA pipeline for RAM-backed Elastic shadows, .q4k for base)
    auto restore_borrowed_slots = [&](std::string* rerr) -> Q4Status {
        for (uint32_t b = 0u; b < kNumCmdBanks; ++b) {
            Q4Status wst = wait_bank(vk, b, nullptr, rerr);
            if (!is_ok(wst)) return wst;
        }
        if (compute_.wait(device_, compute_.submitted) != VK_SUCCESS) return Q4Status::VK_COMMAND_FAILED;
        if (uploads_.submitted > 0ULL && uploads_.sem != VK_NULL_HANDLE) {
            Q4Status tst = wait_timeline(uploads_, uploads_.submitted, nullptr, rerr);
            if (!is_ok(tst)) return tst;
        }
        const auto rt0 = Clock::now();
        uint32_t ram_cnt  = 0u;
        uint32_t nvme_cnt = 0u;
        uint8_t* gtt = static_cast<uint8_t*>(staging.mapped_ptr());

        if (use_async_xfer_ && !is_wayland && vk.has_dedicated_transfer_queue()) {
            // 4-bank L3-resident (6 slots = 10.1 MiB/wave) pipelined 4T memcpy + dedicated SDMA restore!
            constexpr uint32_t kSdmaRestoreWave = 6u;
            uint64_t bank_done[kNumCmdBanks]{};
            uint32_t gb = 0u;
            for (size_t i0 = 0u; i0 < borrowed_experts.size(); i0 += kSdmaRestoreWave) {
                const size_t cnt = std::min<size_t>(kSdmaRestoreWave, borrowed_experts.size() - i0);
                if (bank_done[gb] > 0ULL) {
                    Q4Status wst = wait_timeline(uploads_, bank_done[gb], nullptr, rerr);
                    if (!is_ok(wst)) return wst;
                }
                const uint64_t gb_off = static_cast<uint64_t>(gb) * kGttWaveBankStride;
                uint8_t* gb_ptr = gtt + gb_off;
                ParallelCopyJob ram_job{};
                for (size_t j = 0u; j < cnt; ++j) {
                    const auto& bs = borrowed_experts[i0 + j];
                    if (bs.ram_ptr != nullptr) {
                        ram_job.items[ram_job.count++] = {bs.ram_ptr, gb_ptr + j * kSlot4p5Bytes, kSlot4p5Bytes};
                        ++ram_cnt;
                    } else {
                        Q4Status rst_rd = read_slot_to_gtt(bs.file_offset_4p5, kSlot4p5Bytes, gb_ptr + j * kSlot4p5Bytes, rerr);
                        if (!is_ok(rst_rd)) return rst_rd;
                        ++nvme_cnt;
                    }
                }
                if (ram_job.count > 0u) {
                    if (ctx.workers && ctx.workers->is_initialized() && ram_job.count >= 2u) {
                        ctx.workers->run_parallel(parallel_copy_worker, &ram_job);
                    } else {
                        for (uint32_t k = 0u; k < ram_job.count; ++k) {
                            std::memcpy(ram_job.items[k].dst, ram_job.items[k].src, ram_job.items[k].bytes);
                        }
                    }
                }
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(xfer_cb_[gb], 0u);
                vkBeginCommandBuffer(xfer_cb_[gb], &bi);
                VkBufferCopy regs[kSdmaRestoreWave]{};
                for (size_t j = 0u; j < cnt; ++j) {
                    const auto& bs = borrowed_experts[i0 + j];
                    regs[j] = {gb_off + j * kSlot4p5Bytes, arena.expert_slot_offset(bs.vram_slot_idx), kSlot4p5Bytes};
                }
                vkCmdCopyBuffer(xfer_cb_[gb], staging.buffer(), arena.buffer(), static_cast<uint32_t>(cnt), regs);
                if (vkEndCommandBuffer(xfer_cb_[gb]) != VK_SUCCESS) {
                    if (rerr) *rerr = "restore_borrowed_slots: vkEndCommandBuffer failed";
                    return Q4Status::VK_COMMAND_FAILED;
                }
                if (uploads_.submit(vk.transfer_queue(), xfer_cb_[gb]) != VK_SUCCESS) {
                    if (rerr) *rerr = "prefill uploads submit failed";
                    return Q4Status::VK_COMMAND_FAILED;
                }
                const uint64_t sig_v = uploads_.submitted;
                bank_done[gb] = sig_v;
                gb = (gb + 1u) % kNumCmdBanks;
            }
            if (uploads_.submitted > 0ULL) {
                Q4Status wst = wait_timeline(uploads_, uploads_.submitted, nullptr, rerr);
                if (!is_ok(wst)) return wst;
            }
        } else {
            // Wayland / single-queue safe path: cap Wayland to 4 slots (6.7 MiB -> ~1 ms/submit, << 28 ms TDR!)
            const uint32_t kRestoreBatch = is_wayland ? 4u : 8u;
            for (size_t i0 = 0u; i0 < borrowed_experts.size(); i0 += kRestoreBatch) {
                const size_t cnt = std::min<size_t>(kRestoreBatch, borrowed_experts.size() - i0);
                ParallelCopyJob ram_job{};
                for (size_t j = 0u; j < cnt; ++j) {
                    const auto& bs = borrowed_experts[i0 + j];
                    if (bs.ram_ptr != nullptr) {
                        ram_job.items[ram_job.count++] = {bs.ram_ptr, gtt + j * kSlot4p5Bytes, kSlot4p5Bytes};
                        ++ram_cnt;
                    } else {
                        Q4Status rst_rd = read_slot_to_gtt(bs.file_offset_4p5, kSlot4p5Bytes, gtt + j * kSlot4p5Bytes, rerr);
                        if (!is_ok(rst_rd)) return rst_rd;
                        ++nvme_cnt;
                    }
                }
                if (ram_job.count > 0u) {
                    if (ctx.workers && ctx.workers->is_initialized() && ram_job.count >= 2u) {
                        ctx.workers->run_parallel(parallel_copy_worker, &ram_job);
                    } else {
                        for (uint32_t k = 0u; k < ram_job.count; ++k) {
                            std::memcpy(ram_job.items[k].dst, ram_job.items[k].src, ram_job.items[k].bytes);
                        }
                    }
                }
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(cb_[0], 0u);
                vkBeginCommandBuffer(cb_[0], &bi);
                VkBufferCopy regs[8]{};
                for (size_t j = 0u; j < cnt; ++j) {
                    const auto& bs = borrowed_experts[i0 + j];
                    regs[j] = {j * kSlot4p5Bytes, arena.expert_slot_offset(bs.vram_slot_idx), kSlot4p5Bytes};
                }
                vkCmdCopyBuffer(cb_[0], staging.buffer(), arena.buffer(), static_cast<uint32_t>(cnt), regs);
                double sms = 0.0;
                Q4Status sst = submit_and_wait(vk, 0u, &sms, rerr);
                if (!is_ok(sst)) return sst;
                stats.max_submit_ms = std::max(stats.max_submit_ms, sms);
                ++stats.total_submits;
            }
        }
        stats.restore_ms = elapsed_ms(rt0, Clock::now());
        stats.restore_slab_reads = nvme_cnt;
        stats.restore_ram_slots = ram_cnt;
        std::fprintf(stderr, "[residency] borrowed_slots=%zu prefill_restore_ram_slots=%u "
                     "prefill_restore_slab_reads=%u prefill_restore_ms=%.3f\n",
                     borrowed_experts.size(), ram_cnt, nvme_cnt, stats.restore_ms);
        if (std::getenv("QWEN4_PREFILL_PROFILE") != nullptr && std::getenv("QWEN4_PREFILL_PROFILE")[0] == '1') {
            const double mib = static_cast<double>(borrowed_experts.size()) * static_cast<double>(kSlot4p5Bytes) / (1024.0 * 1024.0);
            const double gbps = (stats.restore_ms > 0.0) ? (mib / 1024.0 / (stats.restore_ms * 1e-3)) : 0.0;
            std::printf("[PREFILL_RESTORE] restore_ram_slots=%u restore_nvme_slots=%u total=%.1f MiB time=%.2f ms (%.2f GB/s)\n",
                        ram_cnt, nvme_cnt, mib, stats.restore_ms, gbps);
            std::fflush(stdout);
        }
        const Q4Error inv = ert.verify_ert_hybrid_invariants(num_l, ert.allow_exit_boundary_ram4p5());
        if (inv != Q4Error::OK) {
            if (rerr) *rerr = "PrefillOrchestrator: ERT hybrid invariant check failed after restore";
            return to_q4_status(inv);
        }
        return Q4Status::OK;
    };

    auto begin_cb = [&](VkCommandBuffer c) {
        vkResetCommandBuffer(c, 0u);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(c, &bi);
    };

    uint32_t    max_sub_chunk = 0u;
    uint32_t    max_sub_layer = 0u;
    const char* max_sub_stage = "none";
    auto note_max_submit = [&](double ms, uint32_t cidx, uint32_t lay, const char* stg) {
        if (ms > stats.max_submit_ms) {
            stats.max_submit_ms = ms;
            max_sub_chunk       = cidx;
            max_sub_layer       = lay;
            max_sub_stage       = stg;
        }
    };

    auto record_submit = [&](uint32_t bank, double* bucket_ms, std::string* serr) -> Q4Status {
        double sms = 0.0;
        Q4Status sst = submit_and_wait(vk, bank, &sms, serr);
        if (!is_ok(sst)) return sst;
        note_max_submit(sms, 0u, 0u, "sync_submit");
        ++stats.total_submits;
        if (bucket_ms) *bucket_ms += sms;
        return Q4Status::OK;
    };

    auto dispatch_dense_wmma = [&](VkCommandBuffer cmd,
                                   bool is_q8,
                                   uint64_t x_bda,
                                   uint64_t w_quant_bda,
                                   uint64_t w_scl_bda,
                                   uint64_t y_bda,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float scale,
                                   uint32_t act_mode,
                                   uint32_t flags) {
        PcPrefillWmma pc{};
        pc.x_addr       = x_bda;
        pc.w_quant_addr = w_quant_bda;
        pc.w_qhi_addr   = 0ULL;
        pc.w_scl_addr   = w_scl_bda;
        pc.y_addr       = y_bda;
        pc.m_dim        = M;
        pc.n_dim        = N;
        pc.k_dim        = K;
        pc.output_scale = scale;
        pc.act_mode     = act_mode;
        pc.flags        = flags;
        const bool use_m32 = is_q8 && (N <= 256u);
        const auto& pipe = is_q8
                               ? (use_m32 ? pipes_.prefill_q8_wmma_m32() : pipes_.prefill_q8_wmma())
                               : pipes_.prefill_nvfp4_wmma();
        cmd_dispatch(cmd, pipe, pc, div_up(N, 64u), div_up(M, use_m32 ? 32u : 64u), 1u);
    };

    // Host scratch vectors reused across chunks/layers
    const bool do_chunk_ple = ctx.ple_enabled && ctx.engram && ctx.engram->is_open() &&
                              (ctx.weights->layers[1].ple_key_proj_nib != 0ULL);
    // Phase 2A Slice 4B: Overlap Chunk 0 Engram behind Layer 0 and Chunk c+1 behind Layers 1..39 on Headless!
    const bool use_async_engram = do_chunk_ple && !is_wayland;
    std::vector<float> engram_chunk_f32[2];
    if (do_chunk_ple) {
        engram_chunk_f32[0].resize(static_cast<size_t>(b_chunk) * kHiddenDim);
        if (use_async_engram && count > b_chunk) {
            engram_chunk_f32[1].resize(static_cast<size_t>(b_chunk) * kHiddenDim);
        }
    }
    std::vector<uint32_t> exp_tok_ids[kExpertsPerLayer];
    std::vector<float>    exp_tok_wts[kExpertsPerLayer];
    std::vector<uint32_t> flat_tok_ids(static_cast<size_t>(b_chunk) * 8u);
    std::vector<float>    flat_tok_wts(static_cast<size_t>(b_chunk) * 8u);
    std::vector<uint32_t> exp_flat_off(kExpertsPerLayer, 0u);
    std::vector<uint32_t> exp_counts(kExpertsPerLayer, 0u);
    std::vector<uint32_t> vram_active_exps;
    std::vector<uint32_t> cold_active_exps;
    vram_active_exps.reserve(kExpertsPerLayer);
    cold_active_exps.reserve(kExpertsPerLayer);

    // GTT staging layout (128 MiB):
    //   - Banks 0..3 [0..64 MiB): 4 x 16 MiB cold wave banks (<= 11 MiB/wave L3 sweet spot)
    //   - Compute uploads [64..96 MiB): embeddings and PLE, never a cold bank
    //   - Aux        [96..128 MiB): router_logits (<= 2 MiB), tok_ids/wts (<= 128 KiB), vram_meta (<= 4 KiB)
    // Keeping Aux in [96..128 MiB) means Banks 0..3 NEVER alias with Aux!
    constexpr uint64_t input_off = 64ULL * 1024ULL * 1024ULL;
    const uint64_t gtt_aux_off = 96ULL * 1024ULL * 1024ULL;
    uint8_t* gtt_base          = static_cast<uint8_t*>(staging.mapped_ptr());
    uint8_t* gtt_aux           = gtt_base + gtt_aux_off;

    // Phase 2A Slice 4C: Cache all VRAM-resident experts' 12 B tensor_scales ONCE at start of run_prefill()
    // (1 tiny ~0.1 ms D2H submit instead of 40 per-layer D2H + fence-wait submits per chunk!).
    std::vector<std::array<float, 3>> vram_ts_cache(static_cast<size_t>(num_l) * kExpertsPerLayer, {1.0f, 1.0f, 1.0f});
    {
        std::vector<uint32_t> vram_flats;
        std::vector<VkBufferCopy> meta_copies;
        vram_flats.reserve(borrow_start_slot);
        meta_copies.reserve(borrow_start_slot);
        for (uint32_t l = 0u; l < num_l; ++l) {
            for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                const Q4ErtEntry& ent = ert.entry(l, e);
                if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT &&
                    ert_get_vram_slot(ent) < borrow_start_slot) {
                    const uint32_t vslot = ert_get_vram_slot(ent);
                    VkBufferCopy mc{};
                    mc.srcOffset = arena.expert_slot_offset(vslot) + offsetof(Q4Nvfp4ExpertSlot, meta_tail);
                    mc.dstOffset = gtt_aux_off + static_cast<uint64_t>(vram_flats.size()) * 16ULL;
                    mc.size      = 16ULL;
                    meta_copies.push_back(mc);
                    vram_flats.push_back(ert_flat_index(l, e));
                }
            }
        }
        if (!meta_copies.empty()) {
            begin_cb(cb_[0]);
            vkCmdCopyBuffer(cb_[0], arena.buffer(), staging.buffer(),
                            static_cast<uint32_t>(meta_copies.size()), meta_copies.data());
            cmd_transfer_to_host_barrier(cb_[0]);
            Q4Status mst = submit_and_wait(vk, 0u, nullptr, err);
            if (!is_ok(mst)) {
                std::string rerr;
                (void)restore_borrowed_slots(&rerr);
                return mst;
            }
            for (size_t i = 0u; i < vram_flats.size(); ++i) {
                std::memcpy(vram_ts_cache[vram_flats[i]].data(), gtt_aux + i * 16ULL, 12u);
            }
        }
    }

    uint32_t cur_engram_ctx[2] = {ctx.engram_ctx[0], ctx.engram_ctx[1]};
    const uint32_t cur_buf     = ctx.gdn_state_buf_idx & 1u;
    const uint32_t q_sub_limit = is_wayland ? 128u : 256u;

    const char* prof_env = std::getenv("QWEN4_PREFILL_PROFILE");
    const bool prof_enabled = (prof_env != nullptr && prof_env[0] == '1' && prof_qpool_ != VK_NULL_HANDLE);
    const double ts_ms_scale = static_cast<double>(vk.device_properties().limits.timestampPeriod) * 1e-6;
    stats.dedicated_sdma = vk.has_dedicated_transfer_queue();

    struct AsyncEngramState {
        std::thread thread;
        Q4Status    status = Q4Status::OK;
        std::string err;
        uint32_t    next_ctx[2]{};
        double      fetch_ms = 0.0;
        bool        active = false;
        ~AsyncEngramState() {
            if (thread.joinable()) thread.join();
        }
    } async_eng{};

    auto launch_async_engram = [&](uint32_t tok_start, uint32_t tok_count, uint32_t dst_bank,
                                   uint32_t prev_c0, uint32_t prev_c1) {
        async_eng.status = Q4Status::OK;
        async_eng.err.clear();
        async_eng.fetch_ms = 0.0;
        async_eng.active = true;
        async_eng.thread = std::thread([&ctx, &engram_chunk_f32, &async_eng,
                                        token_ids, tok_start, tok_count, dst_bank, prev_c0, prev_c1]() {
            // Pin AsyncEngram to dedicated physical Core 5 (free of Core 0 & WorkerPool 3T Cores 1..3!)
            const long ncpus = ::sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpus >= 6L) {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(5, &cs);
                (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
            const auto ft0 = Clock::now();
            // Uninitialized dummy UringPool -> fetch_chunk uses its thread-local QD=64 io_uring!
            io::UringPool bg_dummy_pool{};
            io::EngramFetchStats estats{};
            const uint32_t pctx[2] = {prev_c0, prev_c1};
            async_eng.status = ctx.engram->fetch_chunk(bg_dummy_pool,
                                                       token_ids + tok_start,
                                                       tok_count,
                                                       pctx,
                                                       engram_chunk_f32[dst_bank].data(),
                                                       async_eng.next_ctx,
                                                       &estats,
                                                       &async_eng.err);
            async_eng.fetch_ms = elapsed_ms(ft0, Clock::now());
        });
    };

    Q4Status run_st = Q4Status::OK;

    const bool report_progress = std::getenv("Q4_REPLAY_PROGRESS") != nullptr;
    auto next_report = Clock::now();
    for (uint32_t chunk_idx = 0u, chunk_start = 0u; chunk_start < count; ++chunk_idx, chunk_start += b_chunk) {
        const uint32_t B = std::min(b_chunk, count - chunk_start);
        const uint32_t chunk_pos_base = ctx.pos_base + chunk_start;
        const bool is_final_chunk = (chunk_start + B == count);
        const uint32_t cur_eng_bank = (use_async_engram && count > b_chunk) ? (chunk_idx & 1u) : 0u;

        // 2a. Upload [B, 2048] FP16 embeddings -> INIT_X_FROM_EMBED -> X_stream [B, 4, 2048] FP32
        {
            uint16_t* dst_emb = reinterpret_cast<uint16_t*>(gtt_base + input_off);
            for (uint32_t t = 0u; t < B; ++t) {
                const uint32_t tid = token_ids[chunk_start + t];
                std::memcpy(dst_emb + static_cast<size_t>(t) * kHiddenDim,
                            ctx.embed_table + static_cast<size_t>(tid) * kHiddenDim,
                            kHiddenDim * sizeof(uint16_t));
            }
            begin_cb(cb_[0]);
            VkBufferCopy cpy{input_off, layout.embed_f16, static_cast<uint64_t>(B) * kHiddenDim * sizeof(uint16_t)};
            vkCmdCopyBuffer(cb_[0], staging.buffer(), arena.buffer(), 1u, &cpy);
            vkCmdFillBuffer(cb_[0], arena.buffer(), layout.qsa_idx_hist, 64ULL * 2048ULL * sizeof(uint32_t), 0u);
            cmd_transfer_to_compute_barrier(cb_[0]);

            PcPrefillMoeAux pc{};
            pc.src_a_addr = layout.bda(layout.embed_f16);
            pc.dst_addr   = layout.bda(layout.x_stream);
            pc.rows       = B;
            pc.dim        = kHiddenDim;
            pc.op_mode    = PREFILL_MOE_AUX_INIT_X_FROM_EMBED;
            pc.flags      = PREFILL_MOE_AUX_FLAG_SRC_IS_FP16;
            cmd_dispatch(cb_[0], pipes_.prefill_moe_aux(), pc, div_up(kHiddenDim, 256u), B, 1u);
            cmd_compute_barrier(cb_[0]);

            run_st = record_submit(0u, &stats.dense_ms, err);
            if (!is_ok(run_st)) break;
        }

        // 2b. Engram L1 fetch:
        //     - Headless (use_async_engram): Chunk 0 is launched async BEFORE L=0 (overlaps L=0!),
        //       joined right before L=1, and Chunk c+1 is launched right before L=1 (overlaps L=1..39!).
        //     - Wayland: synchronous QD=64 READ_FIXED before L=0.
        if (do_chunk_ple) {
            if (use_async_engram) {
                if (!async_eng.active) {
                    launch_async_engram(chunk_start, B, cur_eng_bank, cur_engram_ctx[0], cur_engram_ctx[1]);
                }
            } else {
                const auto et0 = Clock::now();
                uint32_t next_ctx[2]{};
                io::EngramFetchStats estats{};
                run_st = ctx.engram->fetch_chunk(*ctx.uring_pool,
                                                 token_ids + chunk_start,
                                                 B,
                                                 cur_engram_ctx,
                                                 engram_chunk_f32[cur_eng_bank].data(),
                                                 next_ctx,
                                                 &estats,
                                                 err);
                const double ems = elapsed_ms(et0, Clock::now());
                stats.engram_ms += ems;
                stats.engram_wait_ms += ems;
                if (!is_ok(run_st)) break;
                cur_engram_ctx[0] = next_ctx[0];
                cur_engram_ctx[1] = next_ctx[1];
            }
        } else {
            for (uint32_t t = 0u; t < B; ++t) {
                cur_engram_ctx[0] = cur_engram_ctx[1];
                cur_engram_ctx[1] = token_ids[chunk_start + t];
            }
        }

        // 2c. 40-Layer Execution Loop
        struct ColdWaveMeta {
            uint32_t count = 0u;
            uint64_t xfer_sig_v = 0ULL;
            uint32_t exps[kColdRingMaxWave]{};
            bool     is_q3[kColdRingMaxWave]{};
            uint64_t bytes[kColdRingMaxWave]{};
            uint64_t ring_off[kColdRingMaxWave]{};
            float    ts[kColdRingMaxWave][3]{};
        };
        struct PreStagedExp {
            uint64_t ring_off   = 0ULL;
            uint64_t xfer_sig_v = 0ULL;
            float    ts[3]{};
            bool     is_q3      = false;
            bool     staged     = false;
        };
        constexpr uint64_t kL3WaveMaxBytes = 11ULL * 1024ULL * 1024ULL; // Zen 3 32 MiB L3 sweet spot

        // L1 -> L2 zero-cost lookahead state (L1 is 100% VRAM-pinned, 0 cold experts)
        PreStagedExp l2_pre_exp[kExpertsPerLayer]{};
        uint64_t     l2_ring_write_off  = 0ULL;
        uint32_t     l2_pre_wave_cnt    = 0u;
        uint64_t     l2_pre_bytes_total = 0ULL;
        double       l2_pre_memcpy_ms   = 0.0;
        uint32_t     l2_next_e          = 0u;
        uint64_t     l2_gtt_xfer_done[kNumCmdBanks]{};
        uint32_t     l2_gtt_bank_cur    = 0u;

        for (uint32_t L = 0u; L < num_l; ++L) {
            if (report_progress && Clock::now() >= next_report) {
                std::fprintf(stderr, "[progress] Prefill %u/%u tokens complete, current chunk layer %u/%u\n",
                             chunk_start, count, L + 1, num_l);
                next_report = Clock::now() + std::chrono::seconds(5);
            }
            const Q4LayerWeightBdas& lw = ctx.weights->layers[L];
            const bool is_qsa = ((L % 4u) == 3u);

            // --- Entry-L1 PLE (L == 1) ---
            if (L == 1u && do_chunk_ple) {
                if (use_async_engram && async_eng.active) {
                    const auto et0 = Clock::now();
                    if (async_eng.thread.joinable()) async_eng.thread.join();
                    const double wait_ms = elapsed_ms(et0, Clock::now());
                    stats.engram_ms += wait_ms;
                    if (chunk_idx > 0u) stats.engram_wait_ms += wait_ms;
                    if (prof_enabled && chunk_idx < 4u) {
                        std::printf("[PREFILL_ENGRAM chunk=%u B=%u] wait=%.2f ms fetch=%.2f ms\n",
                                    chunk_idx, B, wait_ms, async_eng.fetch_ms);
                        std::fflush(stdout);
                    }
                    async_eng.active = false;
                    if (!is_ok(async_eng.status)) {
                        run_st = async_eng.status;
                        if (err) *err = async_eng.err;
                        break;
                    }
                    cur_engram_ctx[0] = async_eng.next_ctx[0];
                    cur_engram_ctx[1] = async_eng.next_ctx[1];

                    // Immediately launch Chunk c+1 Engram prefetch into the opposite bank while L=1..39 run!
                    // Main thread only reads engram_chunk_f32[cur_eng_bank] during L=1 and never touches
                    // ctx.engram->row_cache() during L=1..39 -> 100% race-free!
                    if (!is_final_chunk) {
                        const uint32_t next_start = chunk_start + B;
                        const uint32_t next_B     = std::min(b_chunk, count - next_start);
                        const uint32_t next_bank  = cur_eng_bank ^ 1u;
                        launch_async_engram(next_start, next_B, next_bank, cur_engram_ctx[0], cur_engram_ctx[1]);
                    }
                }
                for (uint32_t sub0 = 0u; sub0 < B; sub0 += b_dense) {
                    const uint32_t sb = std::min(b_dense, B - sub0);
                    const uint64_t ple_bytes = static_cast<uint64_t>(sb) * kHiddenDim * sizeof(float);
                    std::memcpy(gtt_base + input_off, engram_chunk_f32[cur_eng_bank].data() + static_cast<size_t>(sub0) * kHiddenDim, ple_bytes);

                    begin_cb(cb_[0]);
                    VkBufferCopy cpy{input_off, layout.ple_engram, ple_bytes};
                    vkCmdCopyBuffer(cb_[0], staging.buffer(), arena.buffer(), 1u, &cpy);
                    cmd_transfer_to_compute_barrier(cb_[0]);

                    dispatch_dense_wmma(cb_[0], lw.ple_key_proj_is_q8,
                                        layout.bda(layout.ple_engram), lw.ple_key_proj_nib, lw.ple_key_proj_scl,
                                        layout.bda(layout.ple_key), sb, 8192u, kHiddenDim,
                                        lw.ple_key_proj_is_q8 ? 1.0f : lw.ple_key_proj_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_X_IS_FP32);
                    dispatch_dense_wmma(cb_[0], lw.ple_val_proj_is_q8,
                                        layout.bda(layout.ple_engram), lw.ple_val_proj_nib, lw.ple_val_proj_scl,
                                        layout.bda(layout.ple_val), sb, kHiddenDim, kHiddenDim,
                                        lw.ple_val_proj_is_q8 ? 1.0f : lw.ple_val_proj_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_X_IS_FP32);
                    cmd_compute_barrier(cb_[0]);

                    PcPlePrefillGateConv ppc{};
                    ppc.x_addr              = layout.bda(layout.x_stream) + static_cast<uint64_t>(sub0) * 4ULL * kHiddenDim * sizeof(float);
                    ppc.ple_key_addr        = layout.bda(layout.ple_key);
                    ppc.ple_val_addr        = layout.bda(layout.ple_val);
                    ppc.norm_key_w_addr     = lw.ple_norm_key_fp32;
                    ppc.norm_query_w_addr   = lw.ple_norm_key_fp32 + 8192ULL * sizeof(float);
                    ppc.norm_conv_w_addr    = lw.ple_norm_key_fp32 + 16384ULL * sizeof(float);
                    ppc.conv_w_addr         = lw.ple_conv1d_fp32;
                    ppc.conv_state_in_addr  = ctx.rt_bdas->ple_conv_state_bda[cur_buf];
                    ppc.conv_state_out_addr = layout.bda(layout.ple_conv_tmp);
                    ppc.seq_len             = sb;
                    ppc.norm_eps            = 1e-6f;
                    ppc.flags               = PLE_PREFILL_FLAG_NONE;
                    cmd_dispatch(cb_[0], pipes_.ple_prefill_gate_conv(), ppc, 1u, 1u, 1u);
                    cmd_compute_to_transfer_barrier(cb_[0]);

                    VkBufferCopy scpy{layout.ple_conv_tmp, ctx.off_ple_conv_cur, 9ULL * 8192ULL * sizeof(float)};
                    vkCmdCopyBuffer(cb_[0], arena.buffer(), ctx.scratch_buf, 1u, &scpy);

                    run_st = record_submit(0u, &stats.dense_ms, err);
                    if (!is_ok(run_st)) break;
                }
                if (!is_ok(run_st)) break;
            }

            // --- Pre-Mixer HC + Mixer (GDN or QSA) + Post-Mixer HC + Router ---
            // Headless: batch ALL B_dense sub-batches + Router + Shared Gate into 1 single submit/layer!
            // Wayland:  submit per B_dense=256 sub-batch & Q_sub=128 sparse slice for strict <= 28 ms TDR!
            const bool prof_layer = prof_enabled && (chunk_start == 0u) && (L == 0u || L == 3u);
            const bool batch_non_moe_cb = !is_wayland && (!prof_layer || b_dense >= B);
            double prof_acc[16]{};
            uint64_t prof_ts[24]{};
            auto prof_mark = [&](VkCommandBuffer cmd, uint32_t idx) {
                if (prof_layer) {
                    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_qpool_, idx);
                }
            };
            if (batch_non_moe_cb) {
                begin_cb(cb_[0]);
                if (prof_layer) {
                    vkCmdResetQueryPool(cb_[0], prof_qpool_, 0u, 24u);
                }
            }

            for (uint32_t sub0 = 0u; sub0 < B; sub0 += b_dense) {
                const uint32_t sb = std::min(b_dense, B - sub0);
                const uint64_t x_sub_bda     = layout.bda(layout.x_stream) + static_cast<uint64_t>(sub0) * 4ULL * kHiddenDim * sizeof(float);
                const uint64_t inj_attn_sub  = layout.bda(layout.inj_attn) + static_cast<uint64_t>(sub0) * 4ULL * sizeof(float);
                const uint64_t inj_mlp_sub   = layout.bda(layout.inj_mlp)  + static_cast<uint64_t>(sub0) * 4ULL * sizeof(float);
                const uint64_t mixed_moe_sub = layout.bda(layout.mixed_moe) + static_cast<uint64_t>(sub0) * kHiddenDim * sizeof(uint16_t);

                if (!batch_non_moe_cb) {
                    begin_cb(cb_[0]);
                    if (prof_layer) {
                        vkCmdResetQueryPool(cb_[0], prof_qpool_, 0u, 24u);
                    }
                }

                // 1. Pre-Mixer HC
                {
                    prof_mark(cb_[0], 0u);
                    PcHcPrefillOps pc{};
                    pc.x_addr            = x_sub_bda;
                    pc.h_norm_addr       = layout.bda(layout.h_norm);
                    pc.norm_w_addr       = lw.attn_hc_norm_fp32;
                    pc.w_inj_or_wup_addr = lw.attn_hc_inject_fp16;
                    pc.inj_addr          = inj_attn_sub;
                    pc.seq_len           = sb;
                    pc.norm_eps          = 1e-6f;
                    pc.flags             = HC_PREFILL_FLAG_NORM_AND_INJ;
                    cmd_dispatch(cb_[0], pipes_.hc_prefill_ops(), pc, sb, 1u, 1u);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 1u);

                    dispatch_dense_wmma(cb_[0], lw.attn_hc_wdown_is_q8,
                                        layout.bda(layout.h_norm), lw.attn_hc_wdown_nib, lw.attn_hc_wdown_scl,
                                        layout.bda(layout.hc_z256), sb, 256u, 8192u,
                                        lw.attn_hc_wdown_is_q8 ? 0.25f : (lw.attn_hc_wdown_tensor_scale * 0.25f),
                                        PREFILL_ACT_SILU, PREFILL_WMMA_FLAG_X_IS_FP32 | PREFILL_WMMA_FLAG_OUT_IS_FP16);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 2u);

                    dispatch_dense_wmma(cb_[0], lw.attn_hc_wup_is_q8,
                                        layout.bda(layout.hc_z256), lw.attn_hc_wup_nib, lw.attn_hc_wup_scl,
                                        layout.bda(layout.hc_wup), sb, 8192u, 256u,
                                        lw.attn_hc_wup_is_q8 ? 1.0f : lw.attn_hc_wup_tensor_scale,
                                        PREFILL_ACT_SIGMOID, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 3u);

                    pc = {};
                    pc.h_norm_addr       = layout.bda(layout.h_norm);
                    pc.w_inj_or_wup_addr = layout.bda(layout.hc_wup);
                    pc.mixed_out_addr    = layout.bda(layout.hc_mixed);
                    pc.seq_len           = sb;
                    pc.flags             = HC_PREFILL_FLAG_COMBINE_WUP | HC_PREFILL_FLAG_OUT_FP16;
                    cmd_dispatch(cb_[0], pipes_.hc_prefill_ops(), pc, sb, 1u, 1u);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 4u);
                }

                // 2. Token Mixer: GDN or QSA
                if (!is_qsa) {
                    const uint32_t gdn_l = (L / 4u) * 3u + (L % 4u);
                    const uint64_t s_layer_bytes    = 32ULL * 128ULL * 128ULL * sizeof(float);
                    const uint64_t conv_layer_bytes = 3ULL * 8192ULL * sizeof(float);

                    dispatch_dense_wmma(cb_[0], lw.gdn_inproj_qkv_is_q8,
                                        layout.bda(layout.hc_mixed), lw.gdn_inproj_qkv_nib, lw.gdn_inproj_qkv_scl,
                                        layout.bda(layout.gdn_qkv), sb, 8192u, kHiddenDim,
                                        lw.gdn_inproj_qkv_is_q8 ? 1.0f : lw.gdn_inproj_qkv_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    dispatch_dense_wmma(cb_[0], lw.gdn_inproj_z_is_q8,
                                        layout.bda(layout.hc_mixed), lw.gdn_inproj_z_nib, lw.gdn_inproj_z_scl,
                                        layout.bda(layout.gdn_z), sb, 4096u, kHiddenDim,
                                        lw.gdn_inproj_z_is_q8 ? 1.0f : lw.gdn_inproj_z_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    if (prof_layer) cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 5u);
                    {
                        PcPrefillFp16Gemm gpc{};
                        gpc.x_addr = layout.bda(layout.hc_mixed);
                        gpc.w_addr = lw.gdn_inproj_a_fp16;
                        gpc.y_addr = layout.bda(layout.gdn_a);
                        gpc.m_dim  = sb;
                        gpc.n_dim  = 32u;
                        gpc.k_dim  = kHiddenDim;
                        gpc.flags  = PREFILL_FP16_GEMM_FLAG_NONE;
                        cmd_dispatch(cb_[0], pipes_.prefill_fp16_gemm(), gpc, div_up(32u, 32u), div_up(sb, 64u), 1u);

                        gpc.w_addr = lw.gdn_inproj_a_fp16 + 32ULL * kHiddenDim * sizeof(uint16_t);
                        gpc.y_addr = layout.bda(layout.gdn_b);
                        cmd_dispatch(cb_[0], pipes_.prefill_fp16_gemm(), gpc, div_up(32u, 32u), div_up(sb, 64u), 1u);
                    }
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 6u);

                    {
                        PcGdnConv1dPrefill cpc{};
                        cpc.qkv_in_addr         = layout.bda(layout.gdn_qkv);
                        cpc.a_in_addr           = layout.bda(layout.gdn_a);
                        cpc.b_in_addr           = layout.bda(layout.gdn_b);
                        cpc.conv_w_addr         = lw.gdn_conv1d_fp32;
                        cpc.a_log_addr          = lw.gdn_a_log_fp32;
                        cpc.dt_bias_addr        = lw.gdn_a_log_fp32 + 32ULL * sizeof(float);
                        cpc.conv_state_in_addr  = ctx.rt_bdas->gdn_conv_state_bda[cur_buf] + gdn_l * conv_layer_bytes;
                        cpc.conv_state_out_addr = layout.bda(layout.gdn_conv_tmp);
                        cpc.q_out_addr          = layout.bda(layout.gdn_q);
                        cpc.k_out_addr          = layout.bda(layout.gdn_k);
                        cpc.v_out_addr          = layout.bda(layout.gdn_v);
                        cpc.g_out_addr          = layout.bda(layout.gdn_g);
                        cpc.beta_out_addr       = layout.bda(layout.gdn_beta);
                        cpc.seq_len             = sb;
                        cpc.flags               = GDN_CONV_PREFILL_FLAG_NONE;
                        cmd_dispatch(cb_[0], pipes_.gdn_conv1d_prefill(), cpc, 64u, 1u, 1u);
                        cmd_compute_to_transfer_barrier(cb_[0]);

                        VkBufferCopy scpy{layout.gdn_conv_tmp, ctx.off_gdn_conv_cur + gdn_l * conv_layer_bytes, conv_layer_bytes};
                        vkCmdCopyBuffer(cb_[0], arena.buffer(), ctx.scratch_buf, 1u, &scpy);
                        cmd_transfer_to_compute_barrier(cb_[0]);
                    }
                    prof_mark(cb_[0], 7u);

                    {
                        const uint64_t s_addr = ctx.rt_bdas->gdn_s_state_bda[cur_buf] + gdn_l * s_layer_bytes;
                        PcGdnPrefillWy32 wpc{};
                        wpc.q_addr      = layout.bda(layout.gdn_q);
                        wpc.k_addr      = layout.bda(layout.gdn_k);
                        wpc.v_addr      = layout.bda(layout.gdn_v);
                        wpc.g_addr      = layout.bda(layout.gdn_g);
                        wpc.beta_addr   = layout.bda(layout.gdn_beta);
                        wpc.z_addr      = layout.bda(layout.gdn_z);
                        wpc.norm_w_addr = lw.gdn_norm_fp32;
                        wpc.s_in_addr   = s_addr;
                        wpc.s_out_addr  = s_addr;
                        wpc.o_out_addr  = layout.bda(layout.gdn_o);
                        wpc.seq_len     = sb;
                        wpc.norm_eps    = 1e-6f;
                        wpc.flags       = GDN_WY32_FLAG_APPLY_GATED_NORM | GDN_WY32_FLAG_OUT_FP16;
                        cmd_dispatch(cb_[0], pipes_.gdn_prefill_wy32(), wpc, 1u, 32u, 1u);
                        cmd_compute_barrier(cb_[0]);
                    }
                    prof_mark(cb_[0], 8u);

                    dispatch_dense_wmma(cb_[0], lw.gdn_out_proj_is_q8,
                                        layout.bda(layout.gdn_o), lw.gdn_out_proj_nib, lw.gdn_out_proj_scl,
                                        layout.bda(layout.mixer_out), sb, kHiddenDim, 4096u,
                                        lw.gdn_out_proj_is_q8 ? 1.0f : lw.gdn_out_proj_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 9u);
                } else {
                    const uint32_t qsa_l = L / 4u;
                    const uint64_t kv_pt_addr  = ctx.rt_bdas->qsa_kv_page_table_bda +
                                                 static_cast<uint64_t>(qsa_l) * ctx.rt_bdas->qsa_kv_page_table_stride * sizeof(uint64_t);
                    const uint64_t idx_pt_addr = ctx.rt_bdas->qsa_idx_page_table_bda +
                                                 static_cast<uint64_t>(qsa_l) * ctx.rt_bdas->qsa_idx_page_table_stride * sizeof(uint64_t);
                    const uint64_t tail_layer_bytes = 4ULL * 128ULL * sizeof(float);
                    const uint32_t sub_pos_base     = chunk_pos_base + sub0;
                    const uint32_t sub_pos_end      = sub_pos_base + sb;
                    const bool     use_fa2_dense    = (sub_pos_end <= 2048u);

                    dispatch_dense_wmma(cb_[0], lw.qsa_q_proj_is_q8,
                                        layout.bda(layout.hc_mixed), lw.qsa_q_proj_nib, lw.qsa_q_proj_scl,
                                        layout.bda(layout.qsa_q_gate), sb, 8192u, kHiddenDim,
                                        lw.qsa_q_proj_is_q8 ? 1.0f : lw.qsa_q_proj_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    dispatch_dense_wmma(cb_[0], lw.qsa_k_proj_is_q8,
                                        layout.bda(layout.hc_mixed), lw.qsa_k_proj_nib, lw.qsa_k_proj_scl,
                                        layout.bda(layout.qsa_k), sb, 512u, kHiddenDim,
                                        lw.qsa_k_proj_is_q8 ? 1.0f : lw.qsa_k_proj_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    dispatch_dense_wmma(cb_[0], lw.qsa_v_proj_is_q8,
                                        layout.bda(layout.hc_mixed), lw.qsa_v_proj_nib, lw.qsa_v_proj_scl,
                                        layout.bda(layout.qsa_v), sb, 512u, kHiddenDim,
                                        lw.qsa_v_proj_is_q8 ? 1.0f : lw.qsa_v_proj_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    dispatch_dense_wmma(cb_[0], lw.qsa_idx_qk_is_q8,
                                        layout.bda(layout.hc_mixed), lw.qsa_idx_qk_nib, lw.qsa_idx_qk_scl,
                                        layout.bda(layout.qsa_idx_qk), sb, 640u, kHiddenDim,
                                        lw.qsa_idx_qk_is_q8 ? 1.0f : lw.qsa_idx_qk_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 5u);

                    {
                        PcQsaRopeKvNvfp4Prefill rpc{};
                        rpc.q_in_addr          = layout.bda(layout.qsa_q_gate);
                        rpc.k_in_addr          = layout.bda(layout.qsa_k);
                        rpc.v_in_addr          = layout.bda(layout.qsa_v);
                        rpc.idx_qk_in_addr     = layout.bda(layout.qsa_idx_qk);
                        rpc.norm_weights_addr  = lw.qsa_q_norm_fp32;
                        rpc.q_rot_out_addr     = layout.bda(layout.qsa_q_rot);
                        rpc.q_idx_rot_out_addr = layout.bda(layout.qsa_q_idx_rot);
                        rpc.kv_page_bda_addr   = kv_pt_addr;
                        rpc.idx_page_bda_addr  = idx_pt_addr;
                        rpc.idx_tail_in_addr   = ctx.rt_bdas->qsa_tail_state_bda[cur_buf] + qsa_l * tail_layer_bytes;
                        rpc.idx_tail_out_addr  = layout.bda(layout.qsa_tail_tmp);
                        rpc.pos_base           = sub_pos_base;
                        rpc.seq_len            = sb;
                        rpc.q_in_stride        = 8192u;
                        rpc.rotary_dim         = 64u;
                        rpc.rope_theta         = 10000000.0f;
                        rpc.norm_eps           = 1e-6f;
                        rpc.flags              = use_fa2_dense ? QSA_PREFILL_ROPE_FLAG_Q_HEAD_MAJOR : QSA_PREFILL_ROPE_FLAG_NONE;
                        cmd_dispatch(cb_[0], pipes_.qsa_rope_kv_nvfp4_prefill(), rpc, 21u, sb, 1u);
                        cmd_compute_to_transfer_barrier(cb_[0]);

                        VkBufferCopy tcpy{layout.qsa_tail_tmp, ctx.off_qsa_tail_cur + qsa_l * tail_layer_bytes, tail_layer_bytes};
                        vkCmdCopyBuffer(cb_[0], arena.buffer(), ctx.scratch_buf, 1u, &tcpy);
                        cmd_transfer_to_compute_barrier(cb_[0]);
                    }
                    prof_mark(cb_[0], 6u);

                    if (use_fa2_dense) {
                        PcPrefillFa2Hd256 fpc{};
                        fpc.kv_page_bda_addr = kv_pt_addr;
                        fpc.q_sub_offset     = 0u;
                        fpc.q_len            = sb;
                        fpc.kv_len           = sub_pos_end;
                        fpc.kv_q_offset      = sub_pos_base;
                        fpc.inv_sqrt_d       = 0.0625f;
                        vkCmdBindPipeline(cb_[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.prefill_fa2_hd256_nvfp4().pipeline);
                        vkCmdBindDescriptorSets(cb_[0], VK_PIPELINE_BIND_POINT_COMPUTE,
                                                pipes_.prefill_fa2_hd256_nvfp4().layout, 0u, 1u, &fa2_dset_, 0u, nullptr);
                        vkCmdPushConstants(cb_[0], pipes_.prefill_fa2_hd256_nvfp4().layout,
                                           VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PcPrefillFa2Hd256), &fpc);
                        vkCmdDispatch(cb_[0], div_up(sb, 64u), 16u, 1u);
                        cmd_compute_barrier(cb_[0]);
                        prof_mark(cb_[0], 7u);

                        PcQsaGateApplyPrefill gpc{};
                        gpc.o_in_addr    = layout.bda(layout.qsa_o_fa2);
                        gpc.gate_addr    = layout.bda(layout.qsa_q_gate) + 4096ULL * sizeof(float);
                        gpc.o_out_addr   = layout.bda(layout.qsa_o_gated);
                        gpc.seq_len      = sb;
                        gpc.q_sub_offset = 0u;
                        gpc.gate_stride  = 8192u;
                        gpc.flags        = QSA_GATE_APPLY_FLAG_O_IN_HEAD_MAJOR | QSA_GATE_APPLY_FLAG_OUT_FP16;
                        cmd_dispatch(cb_[0], pipes_.qsa_gate_apply_prefill(), gpc, 16u, sb, 1u);
                        cmd_compute_barrier(cb_[0]);
                        prof_mark(cb_[0], 8u);
                    } else {
                        if (!batch_non_moe_cb) {
                            run_st = record_submit(0u, &stats.qsa_ms, err);
                            if (!is_ok(run_st)) break;
                        }

                        for (uint32_t qb0 = 0u; qb0 < sb; qb0 += 64u) {
                            const uint32_t qbn = std::min(64u, sb - qb0);
                            const uint32_t max_blk = (sub_pos_base + qb0 + qbn) >> 2;
                            const uint32_t stride  = (max_blk + 3u) & ~3u;
                            const uint32_t n_pages = std::max(1u, (max_blk + kQsaIdxBlocksPerPage - 1u) / kQsaIdxBlocksPerPage);

                            if (!batch_non_moe_cb) begin_cb(cb_[0]);
                            if (qb0 == 0u) {
                                // qsa_idx_hist aliases sub_base with GDN temp when b_dense >= 1024 -> zero before atomicAdd!
                                vkCmdFillBuffer(cb_[0], arena.buffer(), layout.qsa_idx_hist,
                                                64ULL * 2048ULL * sizeof(uint32_t), 0u);
                                cmd_transfer_to_compute_barrier(cb_[0]);
                            }
                            PcQsaIndexerPrefillScoreHist ipc{};
                            ipc.idx_page_bda_addr = idx_pt_addr;
                            ipc.q_idx_rot_addr    = layout.bda(layout.qsa_q_idx_rot);
                            ipc.scores_u32_addr   = layout.bda(layout.qsa_idx_scores);
                            ipc.hist_global_addr  = layout.bda(layout.qsa_idx_hist);
                            ipc.pos_base          = sub_pos_base;
                            ipc.q_sub_offset      = qb0;
                            ipc.q_batch           = qbn;
                            ipc.num_blocks        = max_blk;
                            ipc.score_stride      = stride;
                            cmd_dispatch(cb_[0], pipes_.qsa_indexer_prefill_score_hist(), ipc,
                                         std::min(n_pages, 128u), div_up(qbn, 16u), 1u);
                            cmd_compute_barrier(cb_[0]);

                            PcQsaIndexerPrefillTop512 tpc{};
                            tpc.scores_u32_addr  = layout.bda(layout.qsa_idx_scores);
                            tpc.hist_global_addr = layout.bda(layout.qsa_idx_hist);
                            tpc.out_blk_ids_addr = layout.bda(layout.qsa_sel_blk) + static_cast<uint64_t>(qb0) * 512ULL * sizeof(uint32_t);
                            tpc.pos_base         = sub_pos_base;
                            tpc.q_sub_offset     = qb0;
                            tpc.q_batch          = qbn;
                            tpc.num_blocks       = max_blk;
                            tpc.score_stride     = stride;
                            tpc.k_top            = 512u;
                            cmd_dispatch(cb_[0], pipes_.qsa_indexer_prefill_top512(), tpc, 1u, qbn, 1u);
                            cmd_compute_barrier(cb_[0]);

                            if (!batch_non_moe_cb) {
                                run_st = record_submit(0u, &stats.qsa_ms, err);
                                if (!is_ok(run_st)) break;
                            }
                        }
                        if (!is_ok(run_st)) break;

                        for (uint32_t qs0 = 0u; qs0 < sb; qs0 += q_sub_limit) {
                            const uint32_t qsn = std::min(q_sub_limit, sb - qs0);
                            if (!batch_non_moe_cb) begin_cb(cb_[0]);
                            PcQsaSparsePrefillNvfp4 spc{};
                            spc.q_rot_addr       = layout.bda(layout.qsa_q_rot);
                            spc.gate_addr        = layout.bda(layout.qsa_q_gate) + 4096ULL * sizeof(float);
                            spc.kv_page_bda_addr = kv_pt_addr;
                            spc.sel_blk_addr     = layout.bda(layout.qsa_sel_blk) + static_cast<uint64_t>(qs0) * 512ULL * sizeof(uint32_t);
                            spc.o_out_addr       = layout.bda(layout.qsa_o_gated);
                            spc.pos_base         = sub_pos_base;
                            spc.q_sub_offset     = qs0;
                            spc.q_sub_len        = qsn;
                            spc.gate_stride      = 8192u;
                            spc.inv_sqrt_d       = 0.0625f;
                            spc.flags            = QSA_SPARSE_PREFILL_FLAG_APPLY_SIGMOID_GATE | QSA_SPARSE_PREFILL_FLAG_OUT_FP16;
                            cmd_dispatch(cb_[0], pipes_.qsa_sparse_prefill_nvfp4(), spc, qsn, 2u, 1u);
                            cmd_compute_barrier(cb_[0]);
                            if (!batch_non_moe_cb) {
                                run_st = record_submit(0u, &stats.qsa_ms, err);
                                if (!is_ok(run_st)) break;
                            }
                        }
                        if (!is_ok(run_st)) break;

                        if (!batch_non_moe_cb) begin_cb(cb_[0]);
                        prof_mark(cb_[0], 7u);
                        prof_mark(cb_[0], 8u);
                    }

                    dispatch_dense_wmma(cb_[0], lw.qsa_o_proj_is_q8,
                                        layout.bda(layout.qsa_o_gated), lw.qsa_o_proj_nib, lw.qsa_o_proj_scl,
                                        layout.bda(layout.mixer_out), sb, kHiddenDim, 4096u,
                                        lw.qsa_o_proj_is_q8 ? 1.0f : lw.qsa_o_proj_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 9u);
                }

                // 3. Post-Mixer / Pre-MoE HC (Fused ADD_MIXER | NORM_AND_INJ in 1 dispatch!)
                {
                    PcHcPrefillOps pc{};
                    pc.x_addr            = x_sub_bda;
                    pc.h_norm_addr       = layout.bda(layout.h_norm);
                    pc.norm_w_addr       = lw.mlp_hc_norm_fp32;
                    pc.w_inj_or_wup_addr = lw.mlp_hc_inject_fp16;
                    pc.mixer_out_addr    = layout.bda(layout.mixer_out);
                    pc.inj_addr          = inj_attn_sub;
                    pc.inj_out_addr      = inj_mlp_sub;
                    pc.seq_len           = sb;
                    pc.norm_eps          = 1e-6f;
                    pc.flags             = HC_PREFILL_FLAG_ADD_MIXER | HC_PREFILL_FLAG_NORM_AND_INJ;
                    cmd_dispatch(cb_[0], pipes_.hc_prefill_ops(), pc, sb, 1u, 1u);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 10u);
                    prof_mark(cb_[0], 11u);

                    dispatch_dense_wmma(cb_[0], lw.mlp_hc_wdown_is_q8,
                                        layout.bda(layout.h_norm), lw.mlp_hc_wdown_nib, lw.mlp_hc_wdown_scl,
                                        layout.bda(layout.hc_z256), sb, 256u, 8192u,
                                        lw.mlp_hc_wdown_is_q8 ? 0.25f : (lw.mlp_hc_wdown_tensor_scale * 0.25f),
                                        PREFILL_ACT_SILU, PREFILL_WMMA_FLAG_X_IS_FP32 | PREFILL_WMMA_FLAG_OUT_IS_FP16);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 12u);

                    dispatch_dense_wmma(cb_[0], lw.mlp_hc_wup_is_q8,
                                        layout.bda(layout.hc_z256), lw.mlp_hc_wup_nib, lw.mlp_hc_wup_scl,
                                        layout.bda(layout.hc_wup), sb, 8192u, 256u,
                                        lw.mlp_hc_wup_is_q8 ? 1.0f : lw.mlp_hc_wup_tensor_scale,
                                        PREFILL_ACT_SIGMOID, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 13u);

                    pc = {};
                    pc.h_norm_addr       = layout.bda(layout.h_norm);
                    pc.w_inj_or_wup_addr = layout.bda(layout.hc_wup);
                    pc.mixed_out_addr    = mixed_moe_sub;
                    pc.seq_len           = sb;
                    pc.flags             = HC_PREFILL_FLAG_COMBINE_WUP | HC_PREFILL_FLAG_OUT_FP16;
                    cmd_dispatch(cb_[0], pipes_.hc_prefill_ops(), pc, sb, 1u, 1u);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 14u);
                }

                if (!batch_non_moe_cb) {
                    run_st = record_submit(0u, is_qsa ? &stats.qsa_ms : &stats.gdn_ms, err);
                    if (!is_ok(run_st)) break;
                    if (prof_layer) {
                        if (vkGetQueryPoolResults(device_, prof_qpool_, 0u, 15u, 15u * sizeof(uint64_t), prof_ts,
                                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                            for (uint32_t pi = 0u; pi < 14u; ++pi) {
                                if (prof_ts[pi + 1u] >= prof_ts[pi]) {
                                    prof_acc[pi] += static_cast<double>(prof_ts[pi + 1u] - prof_ts[pi]) * ts_ms_scale;
                                }
                            }
                        }
                    }
                }
            }
            if (!is_ok(run_st)) break;

            // --- 4a. Router + Shared Gate + D2H copy (folded into Headless non-MoE CB!) ---
            {
                if (!batch_non_moe_cb) {
                    begin_cb(cb_[0]);
                    if (prof_layer) {
                        vkCmdResetQueryPool(cb_[0], prof_qpool_, 0u, 8u);
                        prof_mark(cb_[0], 0u);
                    }
                }
                PcPrefillFp16Gemm rpc{};
                rpc.x_addr = layout.bda(layout.mixed_moe);
                rpc.w_addr = lw.router_gate_fp16;
                rpc.y_addr = layout.bda(layout.router_logits);
                rpc.m_dim  = B;
                rpc.n_dim  = 256u;
                rpc.k_dim  = kHiddenDim;
                rpc.flags  = PREFILL_FP16_GEMM_FLAG_NONE;
                cmd_dispatch(cb_[0], pipes_.prefill_fp16_gemm(), rpc, div_up(256u, 32u), div_up(B, 64u), 1u);

                PcPrefillFp16Gemm spc{};
                spc.x_addr = layout.bda(layout.mixed_moe);
                spc.w_addr = lw.shared_expert_gate;
                spc.y_addr = layout.bda(layout.shared_gate);
                spc.m_dim  = B;
                spc.n_dim  = 1u;
                spc.k_dim  = kHiddenDim;
                spc.flags  = PREFILL_FP16_GEMM_FLAG_W_IS_FP32;
                cmd_dispatch(cb_[0], pipes_.prefill_fp16_gemm(), spc, 1u, div_up(B, 64u), 1u);

                cmd_compute_to_transfer_barrier(cb_[0]);
                if (prof_layer) prof_mark(cb_[0], batch_non_moe_cb ? 15u : 1u);
                VkBufferCopy rcpy{layout.router_logits, gtt_aux_off, static_cast<uint64_t>(B) * 256ULL * sizeof(float)};
                vkCmdCopyBuffer(cb_[0], arena.buffer(), staging.buffer(), 1u, &rcpy);
                cmd_transfer_to_host_barrier(cb_[0]);
                if (prof_layer) prof_mark(cb_[0], batch_non_moe_cb ? 16u : 2u);
            }

            auto emit_prof_layer = [&]() {
                if (!prof_layer) return;
                if (batch_non_moe_cb) {
                    if (vkGetQueryPoolResults(device_, prof_qpool_, 0u, 17u, 17u * sizeof(uint64_t), prof_ts,
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                        for (uint32_t pi = 0u; pi < 16u; ++pi) {
                            if (prof_ts[pi + 1u] >= prof_ts[pi]) {
                                prof_acc[pi] = static_cast<double>(prof_ts[pi + 1u] - prof_ts[pi]) * ts_ms_scale;
                            }
                        }
                    }
                } else {
                    if (vkGetQueryPoolResults(device_, prof_qpool_, 0u, 3u, 3u * sizeof(uint64_t), prof_ts,
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                        prof_acc[14] = static_cast<double>(prof_ts[1] - prof_ts[0]) * ts_ms_scale;
                        prof_acc[15] = static_cast<double>(prof_ts[2] - prof_ts[1]) * ts_ms_scale;
                    }
                }
                double tot_prof = 0.0;
                for (int pi = 0; pi < 16; ++pi) tot_prof += prof_acc[pi];
                if (!is_qsa) {
                    std::printf("[PREFILL_PROF L%02u GDN B=%u b_dense=%u] total=%.2f ms | "
                                "pre_hc(norm=%.2f wdn=%.2f wup=%.2f cmb=%.2f) | "
                                "gdn(qkv+z=%.2f ab=%.2f conv=%.2f wy32=%.2f out=%.2f) | "
                                "post_hc(add=%.2f norm=%.2f wdn=%.2f wup=%.2f cmb=%.2f) | "
                                "router=%.2f d2h=%.2f\n",
                                L, B, b_dense, tot_prof,
                                prof_acc[0], prof_acc[1], prof_acc[2], prof_acc[3],
                                prof_acc[4], prof_acc[5], prof_acc[6], prof_acc[7], prof_acc[8],
                                prof_acc[9], prof_acc[10], prof_acc[11], prof_acc[12], prof_acc[13],
                                prof_acc[14], prof_acc[15]);
                } else {
                    std::printf("[PREFILL_PROF L%02u QSA B=%u b_dense=%u] total=%.2f ms | "
                                "pre_hc(norm=%.2f wdn=%.2f wup=%.2f cmb=%.2f) | "
                                "qsa(projs=%.2f rope=%.2f fa2=%.2f gate=%.2f o_proj=%.2f) | "
                                "post_hc(add=%.2f norm=%.2f wdn=%.2f wup=%.2f cmb=%.2f) | "
                                "router=%.2f d2h=%.2f\n",
                                L, B, b_dense, tot_prof,
                                prof_acc[0], prof_acc[1], prof_acc[2], prof_acc[3],
                                prof_acc[4], prof_acc[5], prof_acc[6], prof_acc[7], prof_acc[8],
                                prof_acc[9], prof_acc[10], prof_acc[11], prof_acc[12], prof_acc[13],
                                prof_acc[14], prof_acc[15]);
                }
                std::fflush(stdout);
            };

            const bool do_non_moe_sdma_overlap =
                batch_non_moe_cb && use_async_xfer_ && vk.has_dedicated_transfer_queue() && (B >= 1024u);
            if (!do_non_moe_sdma_overlap) {
                run_st = record_submit(0u, is_qsa ? &stats.qsa_ms : &stats.gdn_ms, err);
                if (!is_ok(run_st)) break;
                emit_prof_layer();
            }

            // 4a-overlap: Phase 2A Slice 4D — Byte-Packed Full-Layer (~320 MiB) Elastic-Safe Cold-Expert Prefetch Ring
            // On Headless + dedicated SDMA + B >= 1024, submit non-MoE CB async and continuously stream ALL cold RAM
            // experts of Layer L (~215 experts ≈ ~295 MiB) tightly packed (4 KiB-aligned, 0% Q3 stride waste!) into
            // layout.cold_ring_off via 4-bank GTT ping-pong (<= 11 MiB/wave, 4T cached memcpy) + dedicated SDMA!
            // During L=1 (100% VRAM-pinned), pre-stream L=2's cold experts for zero-cost lookahead!
            PreStagedExp pre_exp[kExpertsPerLayer]{};
            uint64_t     ring_write_off = 0ULL;
            uint32_t     pre_wave_cnt   = 0u;
            uint64_t     pre_bytes_total = 0ULL;
            double       pre_memcpy_ms  = 0.0;
            double       layer_non_moe_ms = 0.0;
            uint32_t     layer_submits_before = stats.total_submits;
            uint64_t     gtt_xfer_done[kNumCmdBanks]{};
            uint32_t     gtt_bank_cur = 0u;
            uint32_t     pre_next_e   = 0u;
            const bool   l1_can_lookahead_l2 = (L == 1u) && (num_l > 2u) && (borrow_start_slot >= 512u) && do_non_moe_sdma_overlap;

            if (L == 2u && l2_pre_wave_cnt > 0u) {
                std::memcpy(pre_exp, l2_pre_exp, sizeof(pre_exp));
                ring_write_off  = l2_ring_write_off;
                pre_wave_cnt    = l2_pre_wave_cnt;
                pre_bytes_total = l2_pre_bytes_total;
                pre_memcpy_ms   = l2_pre_memcpy_ms;
                pre_next_e      = l2_next_e;
                std::memcpy(gtt_xfer_done, l2_gtt_xfer_done, sizeof(gtt_xfer_done));
                gtt_bank_cur    = l2_gtt_bank_cur;
            }

            auto pump_cold_layer = [&](uint32_t target_L,
                                       PreStagedExp* dst_exp,
                                       uint64_t& dst_ring_off,
                                       uint32_t& dst_next_e,
                                       uint32_t& dst_waves,
                                       uint64_t& dst_bytes,
                                       double& dst_mc_ms,
                                       uint64_t* dst_gtt_done,
                                       uint32_t& dst_gtt_cur,
                                       VkFence stop_fence,
                                       uint64_t stop_tl_val) -> Q4Status {
                while (dst_next_e < kExpertsPerLayer) {
                    if (dst_waves > 0u && stop_fence != VK_NULL_HANDLE &&
                        vkGetFenceStatus(device_, stop_fence) == VK_SUCCESS) {
                        break;
                    }
                    if (dst_waves > 0u && stop_tl_val > 0ULL) {
                        uint64_t cur_tl = 0ULL;
                        if (vkGetSemaphoreCounterValue(device_, compute_.sem, &cur_tl) == VK_SUCCESS && cur_tl >= stop_tl_val) {
                            break;
                        }
                    }
                    if (dst_ring_off + kSlot3p5Bytes > layout.cold_ring_bytes) {
                        break;
                    }
                    const uint32_t gb = dst_gtt_cur;
                    if (dst_gtt_done[gb] > 0ULL) {
                        Q4Status wst = wait_timeline(uploads_, dst_gtt_done[gb], nullptr, err);
                        if (!is_ok(wst)) return wst;
                    }

                    ColdWaveMeta pw{};
                    const uint64_t gb_off = static_cast<uint64_t>(gb) * kGttWaveBankStride;
                    uint8_t* gb_ptr       = gtt_base + gb_off;
                    ParallelCopyJob ram_job{};
                    uint64_t wave_bytes = 0ULL;

                    for (; dst_next_e < kExpertsPerLayer && pw.count < wave_slots; ++dst_next_e) {
                        const Q4ErtEntry& ent = ert.entry(target_L, dst_next_e);
                        const Q4ExpertTier tier = ert_get_tier(ent);
                        const void* rptr = resolve_ram_ptr(target_L, dst_next_e);
                        const bool is_ram_cold = (tier == Q4ExpertTier::LOC_RAM_SLOT) && (rptr != nullptr);
                        const bool is_borrowed_elastic =
                            (tier == Q4ExpertTier::LOC_VRAM_SLOT) &&
                            (ert_get_vram_slot(ent) >= borrow_start_slot) &&
                            (rptr != nullptr);
                        if (!is_ram_cold && !is_borrowed_elastic) continue;

                        const bool is_q3 = is_ram_cold &&
                            (ert_get_format_id(ent) == static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3));
                        const uint64_t eb = is_q3 ? kSlot3p5Bytes : kSlot4p5Bytes;
                        const uint64_t eb_aligned = align_up_u64(eb, 4096ULL);
                        if (dst_ring_off + eb_aligned > layout.cold_ring_bytes) break;
                        if (pw.count > 0u && wave_bytes + eb > kL3WaveMaxBytes) break;

                        const uint32_t j = pw.count++;
                        uint8_t* dst     = gb_ptr + j * kSlot4p5Bytes;
                        pw.exps[j]     = dst_next_e;
                        pw.is_q3[j]    = is_q3;
                        pw.bytes[j]    = eb;
                        pw.ring_off[j] = layout.cold_ring_off + dst_ring_off;
                        dst_ring_off  += eb_aligned;
                        if (is_q3) {
                            const auto* mt = reinterpret_cast<const Q4Cold3p5ExpertSlot*>(rptr);
                            std::memcpy(pw.ts[j], mt->meta_tail.tensor_scale, 12u);
                        } else {
                            const auto* mt = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(rptr);
                            std::memcpy(pw.ts[j], mt->meta_tail.tensor_scale, 12u);
                        }
                        ram_job.items[ram_job.count++] = {rptr, dst, eb};
                        wave_bytes += eb;
                    }

                    if (ram_job.count == 0u) break;

                    const auto mc_t0 = Clock::now();
                    if (ctx.workers && ctx.workers->is_initialized() && ram_job.count >= 2u) {
                        ctx.workers->run_parallel(parallel_copy_worker, &ram_job);
                    } else {
                        for (uint32_t k = 0u; k < ram_job.count; ++k) {
                            std::memcpy(ram_job.items[k].dst, ram_job.items[k].src, ram_job.items[k].bytes);
                        }
                    }
                    dst_mc_ms += elapsed_ms(mc_t0, Clock::now());

                    begin_cb(xfer_cb_[gb]);
                    VkBufferCopy ecps[kColdRingMaxWave]{};
                    for (uint32_t j = 0u; j < pw.count; ++j) {
                        ecps[j] = {gb_off + j * kSlot4p5Bytes, pw.ring_off[j], pw.bytes[j]};
                    }
                    vkCmdCopyBuffer(xfer_cb_[gb], staging.buffer(), arena.buffer(), pw.count, ecps);
                    if (vkEndCommandBuffer(xfer_cb_[gb]) != VK_SUCCESS) return Q4Status::VK_COMMAND_FAILED;

                    if (uploads_.submit(vk.transfer_queue(), xfer_cb_[gb]) != VK_SUCCESS) {
                        if (err) *err = "prefill uploads submit failed";
                        return Q4Status::VK_COMMAND_FAILED;
                    }
                    const uint64_t sig_v = uploads_.submitted;
                    for (uint32_t j = 0u; j < pw.count; ++j) {
                        PreStagedExp& pe = dst_exp[pw.exps[j]];
                        pe.ring_off   = pw.ring_off[j];
                        pe.xfer_sig_v = sig_v;
                        pe.is_q3      = pw.is_q3[j];
                        std::memcpy(pe.ts, pw.ts[j], 12u);
                        pe.staged     = true;
                    }
                    dst_gtt_done[gb] = sig_v;
                    dst_gtt_cur      = (gb + 1u) % kNumCmdBanks;
                    dst_bytes       += wave_bytes;
                    ++dst_waves;
                }
                return Q4Status::OK;
            };

            if (do_non_moe_sdma_overlap) {
                if (vkEndCommandBuffer(cb_[0]) != VK_SUCCESS) { if (err) *err = "non_moe vkEndCommandBuffer failed"; run_st = Q4Status::VK_COMMAND_FAILED; break; }
                vkResetFences(device_, 1u, &fence_[0]);
                VkSubmitInfo si{};
                si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1u;
                si.pCommandBuffers    = &cb_[0];
                const auto nm_t0 = Clock::now();
                if (VkResult qr = vkQueueSubmit(vk.compute_queue(), 1u, &si, fence_[0]); qr != VK_SUCCESS) {
                    if (err) *err = "non_moe vkQueueSubmit failed (chunk=" + std::to_string(chunk_idx) + " L=" + std::to_string(L) + " VkResult=" + std::to_string(static_cast<int>(qr)) + ")";
                    run_st = Q4Status::VK_COMMAND_FAILED;
                    break;
                }
                ++stats.total_submits;

                if (l1_can_lookahead_l2) {
                    run_st = pump_cold_layer(2u, l2_pre_exp, l2_ring_write_off, l2_next_e,
                                             l2_pre_wave_cnt, l2_pre_bytes_total, l2_pre_memcpy_ms,
                                             l2_gtt_xfer_done, l2_gtt_bank_cur, fence_[0], 0ULL);
                } else {
                    run_st = pump_cold_layer(L, pre_exp, ring_write_off, pre_next_e,
                                             pre_wave_cnt, pre_bytes_total, pre_memcpy_ms,
                                             gtt_xfer_done, gtt_bank_cur, fence_[0], 0ULL);
                }
                if (!is_ok(run_st)) break;

                // Wait for non-MoE CB (which ran concurrently with full-layer pre-stage waves!)
                if (vkWaitForFences(device_, 1u, &fence_[0], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
                    run_st = Q4Status::VK_COMMAND_FAILED;
                    break;
                }
                layer_non_moe_ms = elapsed_ms(nm_t0, Clock::now());
                note_max_submit(layer_non_moe_ms, chunk_idx, L, is_qsa ? "qsa_non_moe" : "gdn_non_moe");
                *(is_qsa ? &stats.qsa_ms : &stats.gdn_ms) += layer_non_moe_ms;
                emit_prof_layer();
            }

            // 4b. Core-0 deterministic Top-8 routing + expert partitioning (VRAM vs PreStaged vs Tail Cold)
            for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                exp_tok_ids[e].clear();
                exp_tok_wts[e].clear();
            }
            const float* host_logits = reinterpret_cast<const float*>(gtt_aux);
            for (uint32_t t = 0u; t < B; ++t) {
                uint32_t ids[8];
                float wts[8];
                compute_router_top8(host_logits + static_cast<size_t>(t) * 256u, ids, wts);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    exp_tok_ids[ids[k]].push_back(t);
                    exp_tok_wts[ids[k]].push_back(wts[k]);
                }
            }

            if (ctx.diag_first) {
                uint32_t crc = ~0u, cold = 0;
                for (size_t j=0; j<size_t(B)*256*sizeof(float); ++j) {
                    crc ^= gtt_aux[j];
                    for (int bit=0; bit<8; ++bit) crc = (crc>>1) ^ ((0u-(crc&1u)) & 0x82f63b78u);
                }
                for (unsigned e=0; e<kExpertsPerLayer; ++e)
                    if (ert_get_format_id(ert.entry(L,e)) == static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3))
                        cold += exp_tok_ids[e].size();
                std::fprintf(stderr,"[prefill] L%02u router_crc=%08x ert45=%u ert35=%u\n",L,~crc,B*8-cold,cold);
            }
            vram_active_exps.clear();
            cold_active_exps.clear();
            std::vector<uint32_t> prestaged_active_exps;
            prestaged_active_exps.reserve(kExpertsPerLayer);
            uint32_t flat_cursor = 0u;
            for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                const uint32_t me = static_cast<uint32_t>(exp_tok_ids[e].size());
                exp_counts[e]   = me;
                exp_flat_off[e] = flat_cursor;
                if (me == 0u) continue;
                if (ctx.out_prompt_expert_hits != nullptr && L < kNumLayers) {
                    ctx.out_prompt_expert_hits[L * kExpertsPerLayer + e] += me;
                }
                std::memcpy(flat_tok_ids.data() + flat_cursor, exp_tok_ids[e].data(), me * sizeof(uint32_t));
                std::memcpy(flat_tok_wts.data() + flat_cursor, exp_tok_wts[e].data(), me * sizeof(float));
                flat_cursor += me;

                const Q4ErtEntry& ent = ert.entry(L, e);
                if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT &&
                    ert_get_vram_slot(ent) < borrow_start_slot) {
                    vram_active_exps.push_back(e);
                } else if (pre_exp[e].staged) {
                    prestaged_active_exps.push_back(e);
                } else {
                    cold_active_exps.push_back(e);
                }
            }

            // Helper: Fused Gather/Scatter + SPEC_M_TILE=32/64 expert recorder (4 dispatches/expert, 0 gather/scatter aux!)
            auto record_expert = [&](VkCommandBuffer cmd, uint32_t e, uint64_t slot_bda,
                                     bool is_q3, const float tscale[3]) {
                const uint32_t me   = exp_counts[e];
                const uint32_t foff = exp_flat_off[e];

                const uint64_t g_q = slot_bda + (is_q3 ? offsetof(Q4Cold3p5ExpertSlot, gate_qlo) : offsetof(Q4Nvfp4ExpertSlot, gate_nib));
                const uint64_t u_q = slot_bda + (is_q3 ? offsetof(Q4Cold3p5ExpertSlot, up_qlo)   : offsetof(Q4Nvfp4ExpertSlot, up_nib));
                const uint64_t d_q = slot_bda + (is_q3 ? offsetof(Q4Cold3p5ExpertSlot, down_qlo) : offsetof(Q4Nvfp4ExpertSlot, down_nib));
                const uint64_t g_h = is_q3 ? (slot_bda + offsetof(Q4Cold3p5ExpertSlot, gate_qhi)) : 0ULL;
                const uint64_t u_h = is_q3 ? (slot_bda + offsetof(Q4Cold3p5ExpertSlot, up_qhi))   : 0ULL;
                const uint64_t d_h = is_q3 ? (slot_bda + offsetof(Q4Cold3p5ExpertSlot, down_qhi)) : 0ULL;
                const uint64_t g_s = slot_bda + (is_q3 ? offsetof(Q4Cold3p5ExpertSlot, gate_scl) : offsetof(Q4Nvfp4ExpertSlot, gate_scl));
                const uint64_t u_s = slot_bda + (is_q3 ? offsetof(Q4Cold3p5ExpertSlot, up_scl)   : offsetof(Q4Nvfp4ExpertSlot, up_scl));
                const uint64_t d_s = slot_bda + (is_q3 ? offsetof(Q4Cold3p5ExpertSlot, down_scl) : offsetof(Q4Nvfp4ExpertSlot, down_scl));

                for (uint32_t s0 = 0u; s0 < me; s0 += 512u) {
                    const uint32_t sn      = std::min(512u, me - s0);
                    const bool use_m32     = (sn <= 32u);
                    const uint32_t m_tile  = use_m32 ? 32u : 64u;
                    const auto& wpipe      = is_q3
                                                 ? (use_m32 ? pipes_.prefill_q3_wmma_m32() : pipes_.prefill_q3_wmma())
                                                 : (use_m32 ? pipes_.prefill_nvfp4_wmma_m32() : pipes_.prefill_nvfp4_wmma());
                    const uint64_t idx_bda = layout.bda(layout.moe_tok_ids) + static_cast<uint64_t>(foff + s0) * sizeof(uint32_t);
                    const uint64_t wt_bda  = layout.bda(layout.moe_tok_wts) + static_cast<uint64_t>(foff + s0) * sizeof(float);

                    // Fused GATHER_X on gate & up directly from mixed_moe FP16!
                    PcPrefillWmma wpc{};
                    wpc.x_addr       = layout.bda(layout.mixed_moe);
                    wpc.w_quant_addr = g_q;
                    wpc.w_qhi_addr   = g_h;
                    wpc.w_scl_addr   = g_s;
                    wpc.y_addr       = layout.bda(layout.moe_gate);
                    wpc.m_dim        = sn;
                    wpc.n_dim        = kMoeInterDim;
                    wpc.k_dim        = kHiddenDim;
                    wpc.output_scale = q4k_effective_tensor_scale(tscale[0]);
                    wpc.act_mode     = PREFILL_ACT_NONE;
                    wpc.flags        = PREFILL_WMMA_FLAG_GATHER_X;
                    wpc.tok_ids_addr = idx_bda;
                    wpc.weights_addr = 0ULL;
                    cmd_dispatch(cmd, wpipe, wpc, div_up(kMoeInterDim, 64u), div_up(sn, m_tile), 1u);

                    wpc.w_quant_addr = u_q;
                    wpc.w_qhi_addr   = u_h;
                    wpc.w_scl_addr   = u_s;
                    wpc.y_addr       = layout.bda(layout.moe_up);
                    wpc.output_scale = q4k_effective_tensor_scale(tscale[1]);
                    cmd_dispatch(cmd, wpipe, wpc, div_up(kMoeInterDim, 64u), div_up(sn, m_tile), 1u);
                    cmd_compute_barrier(cmd);

                    PcPrefillMoeAux swpc{};
                    swpc.src_a_addr = layout.bda(layout.moe_gate);
                    swpc.src_b_addr = layout.bda(layout.moe_up);
                    swpc.dst_addr   = layout.bda(layout.moe_mid);
                    swpc.rows       = sn;
                    swpc.dim        = kMoeInterDim;
                    swpc.op_mode    = PREFILL_MOE_AUX_SWIGLU_FUSE;
                    cmd_dispatch(cmd, pipes_.prefill_moe_aux(), swpc, div_up(kMoeInterDim, 256u), sn, 1u);
                    cmd_compute_barrier(cmd);

                    // Fused SCATTER_ADD on down directly into moe_accum FP32!
                    wpc.x_addr       = layout.bda(layout.moe_mid);
                    wpc.w_quant_addr = d_q;
                    wpc.w_qhi_addr   = d_h;
                    wpc.w_scl_addr   = d_s;
                    wpc.y_addr       = layout.bda(layout.moe_accum);
                    wpc.n_dim        = kHiddenDim;
                    wpc.k_dim        = kMoeInterDim;
                    wpc.output_scale = q4k_effective_tensor_scale(tscale[2]);
                    wpc.flags        = PREFILL_WMMA_FLAG_SCATTER_ADD;
                    wpc.tok_ids_addr = idx_bda;
                    wpc.weights_addr = wt_bda;
                    cmd_dispatch(cmd, wpipe, wpc, div_up(kHiddenDim, 64u), div_up(sn, m_tile), 1u);
                    cmd_compute_barrier(cmd);
                }
            };

            // Stage routing tables (VRAM tensor_scales are already cached in vram_ts_cache!)
            const uint64_t ids_bytes   = static_cast<uint64_t>(flat_cursor) * sizeof(uint32_t);
            const uint64_t wts_bytes   = static_cast<uint64_t>(flat_cursor) * sizeof(float);
            const uint64_t wts_gtt_off = gtt_aux_off + align_up_u64(ids_bytes, 256ULL);
            if (flat_cursor > 0u) {
                std::memcpy(gtt_aux, flat_tok_ids.data(), ids_bytes);
                std::memcpy(gtt_base + wts_gtt_off, flat_tok_wts.data(), wts_bytes);
            }

            auto record_routing_h2d_and_shared = [&](VkCommandBuffer cmd) {
                if (flat_cursor > 0u) {
                    VkBufferCopy c_id{gtt_aux_off, layout.moe_tok_ids, ids_bytes};
                    VkBufferCopy c_wt{wts_gtt_off, layout.moe_tok_wts, wts_bytes};
                    vkCmdCopyBuffer(cmd, staging.buffer(), arena.buffer(), 1u, &c_id);
                    vkCmdCopyBuffer(cmd, staging.buffer(), arena.buffer(), 1u, &c_wt);
                }
                cmd_transfer_to_compute_barrier(cmd);

                for (uint32_t s0 = 0u; s0 < B; s0 += 512u) {
                    const uint32_t sn = std::min(512u, B - s0);
                    const uint64_t x_s = layout.bda(layout.mixed_moe) + static_cast<uint64_t>(s0) * kHiddenDim * sizeof(uint16_t);
                    dispatch_dense_wmma(cmd, lw.shared_expert_is_q8,
                                        x_s, lw.shared_gate_nib, lw.shared_gate_scl,
                                        layout.bda(layout.moe_gate), sn, kMoeInterDim, kHiddenDim,
                                        lw.shared_expert_is_q8 ? 1.0f : lw.shared_gate_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    dispatch_dense_wmma(cmd, lw.shared_expert_is_q8,
                                        x_s, lw.shared_up_nib, lw.shared_up_scl,
                                        layout.bda(layout.moe_up), sn, kMoeInterDim, kHiddenDim,
                                        lw.shared_expert_is_q8 ? 1.0f : lw.shared_up_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cmd);

                    PcPrefillMoeAux swpc{};
                    swpc.src_a_addr = layout.bda(layout.moe_gate);
                    swpc.src_b_addr = layout.bda(layout.moe_up);
                    swpc.dst_addr   = layout.bda(layout.moe_mid);
                    swpc.rows       = sn;
                    swpc.dim        = kMoeInterDim;
                    swpc.op_mode    = PREFILL_MOE_AUX_SWIGLU_FUSE;
                    cmd_dispatch(cmd, pipes_.prefill_moe_aux(), swpc, div_up(kMoeInterDim, 256u), sn, 1u);
                    cmd_compute_barrier(cmd);

                    dispatch_dense_wmma(cmd, lw.shared_expert_is_q8,
                                        layout.bda(layout.moe_mid), lw.shared_down_nib, lw.shared_down_scl,
                                        layout.bda(layout.moe_shared_dn), sn, kHiddenDim, kMoeInterDim,
                                        lw.shared_expert_is_q8 ? 1.0f : lw.shared_down_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cmd);

                    PcPrefillMoeAux sgpc{};
                    sgpc.src_a_addr   = layout.bda(layout.moe_shared_dn);
                    sgpc.dst_addr     = layout.bda(layout.moe_accum) + static_cast<uint64_t>(s0) * kHiddenDim * sizeof(float);
                    sgpc.weights_addr = layout.bda(layout.shared_gate) + static_cast<uint64_t>(s0) * sizeof(float);
                    sgpc.rows         = sn;
                    sgpc.dim          = kHiddenDim;
                    sgpc.op_mode      = PREFILL_MOE_AUX_SHARED_GATE_SCALE;
                    sgpc.flags        = PREFILL_MOE_AUX_FLAG_NONE;
                    cmd_dispatch(cmd, pipes_.prefill_moe_aux(), sgpc, div_up(kHiddenDim, 256u), sn, 1u);
                    cmd_compute_barrier(cmd);
                }
            };

            // Helper: Stage wave [c0 .. c0 + cn) of cold experts into GTT bank (L3-sized <= 11 MiB, 1-2T memcpy!)
            auto stage_cold_wave_to_gtt = [&](size_t c0, uint32_t gtt_bank, ColdWaveMeta* out_meta, std::string* serr) -> Q4Status {
                const auto ht0 = Clock::now();
                const size_t max_cn = std::min<size_t>(wave_slots, cold_active_exps.size() - c0);
                out_meta->count = 0u;
                const uint64_t bank_gtt_off = static_cast<uint64_t>(gtt_bank) * kGttWaveBankStride;
                uint8_t* bank_gtt_ptr = gtt_base + bank_gtt_off;

                ParallelCopyJob ram_job{};
                uint64_t wave_bytes = 0ULL;
                for (size_t j = 0u; j < max_cn; ++j) {
                    const uint32_t e      = cold_active_exps[c0 + j];
                    const Q4ErtEntry& ent = ert.entry(L, e);
                    const uint32_t flat   = ert_flat_index(L, e);
                    const bool ent_is_q3  = (ert_get_tier(ent) == Q4ExpertTier::LOC_RAM_SLOT)
                                                ? (ert_get_format_id(ent) == static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3))
                                                : ((ert_get_tier(ent) != Q4ExpertTier::LOC_VRAM_SLOT) &&
                                                   (sindex[flat].sealed_format_id == static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3)) &&
                                                   (sindex[flat].file_offset_3p5 != 0ULL));
                    const uint64_t eb = ent_is_q3 ? kSlot3p5Bytes : kSlot4p5Bytes;
                    if (out_meta->count > 0u && wave_bytes + eb > kL3WaveMaxBytes) break;
                    const uint32_t slot_j = out_meta->count++;
                    wave_bytes += eb;

                    uint8_t* dst            = bank_gtt_ptr + slot_j * kSlot4p5Bytes;
                    out_meta->exps[slot_j]  = e;

                    if (ert_get_tier(ent) == Q4ExpertTier::LOC_RAM_SLOT) {
                        const void* rptr = ert.ram_slot_ptr(L, e);
                        if (ent_is_q3) {
                            out_meta->is_q3[slot_j] = true;
                            out_meta->bytes[slot_j] = kSlot3p5Bytes;
                            const auto* mt = reinterpret_cast<const Q4Cold3p5ExpertSlot*>(rptr);
                            std::memcpy(out_meta->ts[slot_j], mt->meta_tail.tensor_scale, 12u);
                            ram_job.items[ram_job.count++] = {rptr, dst, kSlot3p5Bytes};
                        } else {
                            out_meta->is_q3[slot_j] = false;
                            out_meta->bytes[slot_j] = kSlot4p5Bytes;
                            const auto* mt = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(rptr);
                            std::memcpy(out_meta->ts[slot_j], mt->meta_tail.tensor_scale, 12u);
                            ram_job.items[ram_job.count++] = {rptr, dst, kSlot4p5Bytes};
                        }
                    } else if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT) {
                        out_meta->is_q3[slot_j] = false;
                        out_meta->bytes[slot_j] = kSlot4p5Bytes;
                        const void* rptr = resolve_ram_ptr(L, e);
                        if (rptr != nullptr) {
                            // Borrowed Elastic ram_4p5 shadow slot -> fast RAM copy (0 NVMe reads!)
                            const auto* mt = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(rptr);
                            std::memcpy(out_meta->ts[slot_j], mt->meta_tail.tensor_scale, 12u);
                            ram_job.items[ram_job.count++] = {rptr, dst, kSlot4p5Bytes};
                        } else {
                            Q4Status st = read_slot_to_gtt(sindex[flat].file_offset_4p5, kSlot4p5Bytes, dst, serr);
                            if (!is_ok(st)) return st;
                            const auto* mt = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(dst);
                            std::memcpy(out_meta->ts[slot_j], mt->meta_tail.tensor_scale, 12u);
                        }
                    } else {
                        out_meta->is_q3[slot_j] = ent_is_q3;
                        out_meta->bytes[slot_j] = eb;
                        const uint64_t foff = ent_is_q3 ? sindex[flat].file_offset_3p5 : sindex[flat].file_offset_4p5;
                        Q4Status st = read_slot_to_gtt(foff, eb, dst, serr);
                        if (!is_ok(st)) return st;
                        if (ent_is_q3) {
                            const auto* mt = reinterpret_cast<const Q4Cold3p5ExpertSlot*>(dst);
                            std::memcpy(out_meta->ts[slot_j], mt->meta_tail.tensor_scale, 12u);
                        } else {
                            const auto* mt = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(dst);
                            std::memcpy(out_meta->ts[slot_j], mt->meta_tail.tensor_scale, 12u);
                        }
                    }
                }

                if (ram_job.count > 0u) {
                    if (ctx.workers && ctx.workers->is_initialized() && ram_job.count >= 2u) {
                        ctx.workers->run_parallel(parallel_copy_worker, &ram_job);
                    } else {
                        for (uint32_t k = 0u; k < ram_job.count; ++k) {
                            std::memcpy(ram_job.items[k].dst, ram_job.items[k].src, ram_job.items[k].bytes);
                        }
                    }
                }
                stats.moe_h2d_ms += elapsed_ms(ht0, Clock::now());
                return Q4Status::OK;
            };

            // Helper: Record Layer Close (ADD_MIXER: moe_accum -> X_stream)
            auto record_layer_close = [&](VkCommandBuffer cmd) {
                PcHcPrefillOps pc{};
                pc.x_addr         = layout.bda(layout.x_stream);
                pc.mixer_out_addr = layout.bda(layout.moe_accum);
                pc.inj_addr       = layout.bda(layout.inj_mlp);
                pc.seq_len        = B;
                pc.flags          = HC_PREFILL_FLAG_ADD_MIXER;
                cmd_dispatch(cmd, pipes_.hc_prefill_ops(), pc, B, 1u, 1u);
                cmd_compute_barrier(cmd);
            };

            // 4c & 4d: VRAM-resident hot experts + Double-Buffered Async SDMA Cold MoE + Folded Layer Close
            const bool layer_has_cold = !cold_active_exps.empty();
            bool layer_closed = false;

            if (use_async_xfer_ && !is_wayland) {
                // --- PHASE 2A SLICE 4E: ZERO-STALL BATCH A0 (wait=0: Shared + VRAM-hot) + BATCH A1 (PreStaged Cold) + BATCH B (Tail) ---
                const bool prof_moe = prof_enabled && (chunk_idx == 0u) && (L <= 3u);
                const auto moe_wall_t0 = Clock::now();
                double     moe_host_wait_ms = 0.0;
                bool       prof_a1_written  = false;
                bool       prof_b_written   = false;
                uint64_t cb_done_val[kNumCmdBanks]{};
                uint32_t cb_cur = 0u;

                double   layer_sdma_wait_ms = 0.0;
                uint64_t tail_bytes_total = 0ULL;
                uint32_t wraps = 0;

                auto submit_compute_tl = [&](uint32_t cbi, uint64_t wait_v, uint64_t* out_sig_v) -> Q4Status {
                    if (vkEndCommandBuffer(cb_[cbi]) != VK_SUCCESS) return Q4Status::VK_COMMAND_FAILED;
                    if (compute_.submit(vk.compute_queue(), cb_[cbi], uploads_.sem, wait_v) != VK_SUCCESS) {
                        if (err) *err = "prefill compute submit failed";
                        return Q4Status::VK_COMMAND_FAILED;
                    }
                    const uint64_t sig_v = compute_.submitted;
                    cb_done_val[cbi] = sig_v;
                    *out_sig_v       = sig_v;
                    ++stats.total_submits;
                    return Q4Status::OK;
                };

                // 1a. Batch A0 (wait_v = 0ULL!): Routing H2D + Shared Expert + ALL VRAM-hot experts!
                //     Starts 0.00 ms after Router D2H, 100% overlapped with any in-flight SDMA waves!
                uint64_t batch_a_sig = 0ULL;
                {
                    const uint32_t cbi = cb_cur;
                    cb_cur = (cb_cur + 1u) % kNumCmdBanks;
                    begin_cb(cb_[cbi]);
                    if (prof_moe) {
                        vkCmdResetQueryPool(cb_[cbi], prof_qpool_, 18u, 6u);
                        vkCmdWriteTimestamp(cb_[cbi], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, prof_qpool_, 18u);
                    }
                    record_routing_h2d_and_shared(cb_[cbi]);
                    for (uint32_t e : vram_active_exps) {
                        const uint32_t vslot = ert_get_vram_slot(ert.entry(L, e));
                        record_expert(cb_[cbi], e, arena.expert_slot_bda(vslot), false,
                                      vram_ts_cache[ert_flat_index(L, e)].data());
                    }
                    if (prestaged_active_exps.empty() && !layer_has_cold) {
                        record_layer_close(cb_[cbi]);
                        layer_closed = true;
                    }
                    if (prof_moe) {
                        vkCmdWriteTimestamp(cb_[cbi], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_qpool_, 19u);
                    }
                    run_st = submit_compute_tl(cbi, 0ULL, &batch_a_sig);
                    if (!is_ok(run_st)) break;

                    // While L1 (100% VRAM-pinned, 0 cold experts) runs its 256-expert VRAM MoE (~10 ms),
                    // finish pre-streaming Layer 2's cold experts into the 320 MiB ring for 0-wait L2!
                    if (l1_can_lookahead_l2 && !layer_has_cold && l2_next_e < kExpertsPerLayer) {
                        run_st = pump_cold_layer(2u, l2_pre_exp, l2_ring_write_off, l2_next_e,
                                                 l2_pre_wave_cnt, l2_pre_bytes_total, l2_pre_memcpy_ms,
                                                 l2_gtt_xfer_done, l2_gtt_bank_cur, VK_NULL_HANDLE, batch_a_sig);
                        if (!is_ok(run_st)) break;
                    }
                }

                // 1b. Batch A1 (wait_v = pre_max_xfer_sig): ALL already-landed PreStaged Cold experts!
                //     Because Batch A0 ran first with wait_v=0, SDMA waves have already landed behind A0!
                if (!prestaged_active_exps.empty()) {
                    const uint32_t cbi = cb_cur;
                    cb_cur = (cb_cur + 1u) % kNumCmdBanks;
                    begin_cb(cb_[cbi]);
                    if (prof_moe) {
                        vkCmdWriteTimestamp(cb_[cbi], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, prof_qpool_, 20u);
                    }
                    uint64_t wait_v = 0ULL;
                    for (uint32_t e : prestaged_active_exps) {
                        wait_v = std::max(wait_v, pre_exp[e].xfer_sig_v);
                    }
                    cmd_transfer_to_compute_barrier(cb_[cbi]);
                    cmd_compute_barrier(cb_[cbi]);
                    for (uint32_t e : prestaged_active_exps) {
                        const auto& pe = pre_exp[e];
                        record_expert(cb_[cbi], e, layout.bda(pe.ring_off), pe.is_q3, pe.ts);
                    }
                    if (!layer_has_cold) {
                        record_layer_close(cb_[cbi]);
                        layer_closed = true;
                    }
                    if (prof_moe) {
                        vkCmdWriteTimestamp(cb_[cbi], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_qpool_, 21u);
                        prof_a1_written = true;
                    }
                    run_st = submit_compute_tl(cbi, wait_v, &batch_a_sig);
                    if (!is_ok(run_st)) break;
                }

                // 2. Tail Cold Stream (only any remaining M_e > 0 cold experts not yet landed during GDN/QSA):
                //    Stream tightly into the free tail [ring_write_off .. cold_ring_bytes) while Batch A0+A1 compute,
                //    and dispatch in ONE batched compute CB (or per-wrap if ring < full layer)!
                if (layer_has_cold) {
                    struct TailStaged {
                        uint32_t exp;
                        uint64_t ring_off;
                        bool     is_q3;
                        float    ts[3];
                    };
                    std::vector<TailStaged> tail_batch;
                    tail_batch.reserve(cold_active_exps.size());
                    uint64_t tail_max_xfer_sig = 0ULL;


                    auto flush_tail_batch = [&](bool close_layer) -> Q4Status {
                        if (tail_batch.empty() && !close_layer) return Q4Status::OK;
                        const uint32_t cbi = cb_cur;
                        cb_cur = (cb_cur + 1u) % kNumCmdBanks;
                        if (cb_done_val[cbi] > 0ULL) {
                            double wms = 0.0;
                            Q4Status wst = wait_timeline(compute_, cb_done_val[cbi], &wms, err);
                            if (!is_ok(wst)) return wst;
                            stats.moe_compute_ms += wms;
                            moe_host_wait_ms += wms;
                        }
                        begin_cb(cb_[cbi]);
                        if (prof_moe && close_layer) {
                            vkCmdWriteTimestamp(cb_[cbi], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, prof_qpool_, 22u);
                        }
                        cmd_transfer_to_compute_barrier(cb_[cbi]);
                        cmd_compute_barrier(cb_[cbi]);
                        for (const auto& ts_e : tail_batch) {
                            record_expert(cb_[cbi], ts_e.exp, layout.bda(ts_e.ring_off), ts_e.is_q3, ts_e.ts);
                        }
                        if (close_layer) {
                            record_layer_close(cb_[cbi]);
                            layer_closed = true;
                        }
                        if (prof_moe && close_layer) {
                            vkCmdWriteTimestamp(cb_[cbi], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_qpool_, 23u);
                            prof_b_written = true;
                        }
                        uint64_t sig_v = 0ULL;
                        Q4Status sst = submit_compute_tl(cbi, tail_max_xfer_sig, &sig_v);
                        tail_batch.clear();
                        tail_max_xfer_sig = 0ULL;
                        return sst;
                    };

                    for (size_t c0 = 0u; c0 < cold_active_exps.size(); ) {
                        // Ensure at least 1 wave fits before wrapping ring_write_off
                        if (ring_write_off + kSlot4p5Bytes > layout.cold_ring_bytes) {
                            run_st = flush_tail_batch(false);
                            if (!is_ok(run_st)) break;
                            // Retire the readers just submitted by flush, including
                            // pre-staged A1 if the tail was empty on the first wrap.
                            double wms = 0.0;
                            run_st = wait_timeline(compute_, compute_.submitted, &wms, err);
                            if (!is_ok(run_st)) break;
                            stats.moe_compute_ms += wms;
                            ++wraps;
                            ring_write_off = 0ULL;
                        }

                        const uint32_t gb = gtt_bank_cur;
                        if (gtt_xfer_done[gb] > 0ULL) {
                            double wms = 0.0;
                            run_st = wait_timeline(uploads_, gtt_xfer_done[gb], &wms, err);
                            if (!is_ok(run_st)) break;
                            stats.moe_h2d_ms += wms;
                            layer_sdma_wait_ms += wms;
                        }

                        ColdWaveMeta meta{};
                        run_st = stage_cold_wave_to_gtt(c0, gb, &meta, err);
                        if (!is_ok(run_st)) break;

                        // Check how many experts of this wave fit before end of ring
                        uint32_t fit_n = 0u;
                        uint64_t tmp_off = ring_write_off;
                        for (uint32_t j = 0u; j < meta.count; ++j) {
                            const uint64_t eba = align_up_u64(meta.bytes[j], 4096ULL);
                            if (tmp_off + eba > layout.cold_ring_bytes) break;
                            meta.ring_off[j] = layout.cold_ring_off + tmp_off;
                            tmp_off += eba;
                            ++fit_n;
                        }
                        if (fit_n == 0u) {
                            if (err) *err = "prefill cold ring cannot fit one expert";
                            run_st = Q4Status::VK_COMMAND_FAILED;
                            break;
                        }
                        ring_write_off = tmp_off;
                        c0 += fit_n;

                        const uint64_t bank_gtt_off = static_cast<uint64_t>(gb) * kGttWaveBankStride;
                        begin_cb(xfer_cb_[gb]);
                        VkBufferCopy ecps[kColdRingMaxWave]{};
                        for (uint32_t j = 0u; j < fit_n; ++j) {
                            ecps[j] = {bank_gtt_off + j * kSlot4p5Bytes, meta.ring_off[j], meta.bytes[j]};
                            tail_bytes_total += meta.bytes[j];
                        }
                        vkCmdCopyBuffer(xfer_cb_[gb], staging.buffer(), arena.buffer(), fit_n, ecps);
                        if (vkEndCommandBuffer(xfer_cb_[gb]) != VK_SUCCESS) { run_st = Q4Status::VK_COMMAND_FAILED; break; }

                        if (uploads_.submit(vk.transfer_queue(), xfer_cb_[gb]) != VK_SUCCESS) {
                            run_st = Q4Status::VK_COMMAND_FAILED;
                            break;
                        }
                        gtt_xfer_done[gb] = uploads_.submitted;
                        tail_max_xfer_sig = uploads_.submitted;

                        for (uint32_t j = 0u; j < fit_n; ++j) {
                            TailStaged ts_e{};
                            ts_e.exp      = meta.exps[j];
                            ts_e.ring_off = meta.ring_off[j];
                            ts_e.is_q3    = meta.is_q3[j];
                            std::memcpy(ts_e.ts, meta.ts[j], 12u);
                            tail_batch.push_back(ts_e);
                        }
                        gtt_bank_cur = (gb + 1u) % kNumCmdBanks;
                    }
                    if (!is_ok(run_st)) break;
                    run_st = flush_tail_batch(true);
                    if (!is_ok(run_st)) break;
                }

                if (ctx.diag_first) {
                    std::fprintf(stderr, "[prefill] L%02u cold_unique=%zu tail_bytes=%llu ring_bytes=%llu wraps=%u\n",
                                 L, cold_active_exps.size(), static_cast<unsigned long long>(tail_bytes_total),
                                 static_cast<unsigned long long>(layout.cold_ring_bytes), wraps);
                }
                // Drain all in-flight compute & SDMA transfers of this layer before Layer L+1
                // (For L1 lookahead, l2_gtt_xfer_done is handed off directly to L2 so L2 non-MoE overlaps it!)
                double drain_ms = 0;
                run_st = wait_timeline(compute_, compute_.submitted, &drain_ms, err);
                if (!is_ok(run_st)) break;
                stats.moe_compute_ms += drain_ms;
                moe_host_wait_ms += drain_ms;
                if (!l1_can_lookahead_l2) {
                    run_st = wait_timeline(uploads_, uploads_.submitted, nullptr, err);
                    if (!is_ok(run_st)) break;
                }

                if (prof_moe) {
                    const double wall_ms = elapsed_ms(moe_wall_t0, Clock::now());
                    double a0_ms = 0.0, a1_ms = 0.0, b_ms = 0.0;
                    uint64_t mts[6]{};
                    if (vkGetQueryPoolResults(device_, prof_qpool_, 18u, 2u, 2u * sizeof(uint64_t), &mts[0],
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                        mts[1] >= mts[0]) {
                        a0_ms = static_cast<double>(mts[1] - mts[0]) * ts_ms_scale;
                    }
                    if (prof_a1_written &&
                        vkGetQueryPoolResults(device_, prof_qpool_, 20u, 2u, 2u * sizeof(uint64_t), &mts[2],
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                        mts[3] >= mts[2]) {
                        a1_ms = static_cast<double>(mts[3] - mts[2]) * ts_ms_scale;
                    }
                    if (prof_b_written &&
                        vkGetQueryPoolResults(device_, prof_qpool_, 22u, 2u, 2u * sizeof(uint64_t), &mts[4],
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                        mts[5] >= mts[4]) {
                        b_ms = static_cast<double>(mts[5] - mts[4]) * ts_ms_scale;
                    }
                    std::printf("[PREFILL_MOE L%02u B=%u] wall=%.2f ms host_wait=%.2f ms | "
                                "gpu_exec=%.2f ms (A0=%.2f A1=%.2f B=%.2f) | vram=%zu pre=%zu tail=%zu\n",
                                L, B, wall_ms, moe_host_wait_ms,
                                a0_ms + a1_ms + b_ms, a0_ms, a1_ms, b_ms,
                                vram_active_exps.size(), prestaged_active_exps.size(), cold_active_exps.size());
                    std::fflush(stdout);
                }

                if (prof_enabled && chunk_idx == 0u && (L == 2u || L == 3u)) {
                    uint32_t ram_candidates = 0u;
                    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                        const Q4ErtEntry& ent = ert.entry(L, e);
                        const Q4ExpertTier tier = ert_get_tier(ent);
                        const void* rptr = resolve_ram_ptr(L, e);
                        if ((tier == Q4ExpertTier::LOC_RAM_SLOT && rptr != nullptr) ||
                            (tier == Q4ExpertTier::LOC_VRAM_SLOT && ert_get_vram_slot(ent) >= borrow_start_slot && rptr != nullptr)) {
                            ++ram_candidates;
                        }
                    }
                    const uint32_t total_cold_exps =
                        static_cast<uint32_t>(prestaged_active_exps.size() + cold_active_exps.size());
                    const double total_cold_mib =
                        static_cast<double>(pre_bytes_total + tail_bytes_total) / (1024.0 * 1024.0);
                    const double pre_mib = static_cast<double>(pre_bytes_total) / (1024.0 * 1024.0);
                    const double eff_gbps = (layer_non_moe_ms > 0.0 && pre_bytes_total > 0ULL)
                                                ? (static_cast<double>(pre_bytes_total) / (layer_non_moe_ms * 1e6))
                                                : 0.0;
                    std::printf("[PREFILL_SDMA L%02u B=%u] ram_candidates=%u cold_experts=%u cold_bytes=%.1f MiB | "
                                "pre_waves=%u pre_bytes=%.1f MiB (tail=%zu) | non_moe=%.2f ms cpu_memcpy=%.2f ms "
                                "sdma_wait_exposed=%.2f ms eff_sdma=%.2f GB/s | submits=%u\n",
                                L, B, ram_candidates, total_cold_exps, total_cold_mib,
                                pre_wave_cnt, pre_mib, cold_active_exps.size(),
                                layer_non_moe_ms, pre_memcpy_ms, layer_sdma_wait_ms, eff_gbps,
                                stats.total_submits - layer_submits_before);
                    std::fflush(stdout);
                }
            } else {
                // --- WAYLAND / SINGLE-QUEUE SAFE PATH (strict <= 28 ms/submit) ---
                {
                    begin_cb(cb_[0]);
                    record_routing_h2d_and_shared(cb_[0]);
                    run_st = record_submit(0u, &stats.moe_compute_ms, err);
                    if (!is_ok(run_st)) break;
                }
                const uint32_t vram_batch_cap = is_wayland ? 16u : 64u;
                for (size_t v0 = 0u; v0 < vram_active_exps.size(); v0 += vram_batch_cap) {
                    const size_t vn = std::min<size_t>(vram_batch_cap, vram_active_exps.size() - v0);
                    begin_cb(cb_[0]);
                    for (size_t j = 0u; j < vn; ++j) {
                        const uint32_t e     = vram_active_exps[v0 + j];
                        const uint32_t vslot = ert_get_vram_slot(ert.entry(L, e));
                        record_expert(cb_[0], e, arena.expert_slot_bda(vslot), false,
                                      vram_ts_cache[ert_flat_index(L, e)].data());
                    }
                    run_st = record_submit(0u, &stats.moe_compute_ms, err);
                    if (!is_ok(run_st)) break;
                }
                if (!is_ok(run_st)) break;

                if (is_wayland) {
                    // Wayland: 1-deep synchronous submits per wave so GPU queue stays <= 15 ms/submit
                    // and CPU NVMe staging time is never charged to GPU max_submit_ms!
                    for (size_t c0 = 0u; c0 < cold_active_exps.size(); ) {
                        ColdWaveMeta meta{};
                        run_st = stage_cold_wave_to_gtt(c0, 0u, &meta, err);
                        if (!is_ok(run_st)) break;
                        c0 += meta.count;

                        begin_cb(cb_[0]);
                        cmd_compute_barrier(cb_[0]);
                        for (uint32_t j = 0u; j < meta.count; ++j) {
                            VkBufferCopy ecpy{j * kSlot4p5Bytes, layout.cold_ring[0][j], meta.bytes[j]};
                            vkCmdCopyBuffer(cb_[0], staging.buffer(), arena.buffer(), 1u, &ecpy);
                        }
                        cmd_transfer_to_compute_barrier(cb_[0]);
                        for (uint32_t j = 0u; j < meta.count; ++j) {
                            record_expert(cb_[0], meta.exps[j], layout.bda(layout.cold_ring[0][j]), meta.is_q3[j], meta.ts[j]);
                        }
                        run_st = record_submit(0u, &stats.moe_compute_ms, err);
                        if (!is_ok(run_st)) break;
                    }
                } else {
                    uint32_t bank = 0u;
                    Clock::time_point bank_clk[2]{};
                    for (size_t c0 = 0u; c0 < cold_active_exps.size(); ) {
                        if (in_flight_[bank]) {
                            double wms = 0.0;
                            run_st = wait_bank(vk, bank, &wms, err);
                            if (!is_ok(run_st)) break;
                            stats.max_submit_ms = std::max(stats.max_submit_ms, elapsed_ms(bank_clk[bank], Clock::now()));
                            stats.moe_compute_ms += wms;
                        }
                        ColdWaveMeta meta{};
                        run_st = stage_cold_wave_to_gtt(c0, bank, &meta, err);
                        if (!is_ok(run_st)) break;
                        c0 += meta.count;

                        const uint64_t bank_gtt_off = static_cast<uint64_t>(bank) * kGttWaveBankStride;
                        begin_cb(cb_[bank]);
                        cmd_compute_barrier(cb_[bank]);
                        for (uint32_t j = 0u; j < meta.count; ++j) {
                            VkBufferCopy ecpy{bank_gtt_off + j * kSlot4p5Bytes, layout.cold_ring[bank][j], meta.bytes[j]};
                            vkCmdCopyBuffer(cb_[bank], staging.buffer(), arena.buffer(), 1u, &ecpy);
                        }
                        cmd_transfer_to_compute_barrier(cb_[bank]);
                        for (uint32_t j = 0u; j < meta.count; ++j) {
                            record_expert(cb_[bank], meta.exps[j], layout.bda(layout.cold_ring[bank][j]), meta.is_q3[j], meta.ts[j]);
                        }
                        if (vkEndCommandBuffer(cb_[bank]) != VK_SUCCESS) { run_st = Q4Status::VK_COMMAND_FAILED; break; }

                        bank_clk[bank] = Clock::now();
                        VkSubmitInfo si{};
                        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        si.commandBufferCount = 1u;
                        si.pCommandBuffers    = &cb_[bank];
                        if (vkQueueSubmit(vk.compute_queue(), 1u, &si, fence_[bank]) != VK_SUCCESS) {
                            run_st = Q4Status::VK_COMMAND_FAILED;
                            break;
                        }
                        in_flight_[bank] = true;
                        ++stats.total_submits;
                        bank ^= 1u;
                    }
                    for (uint32_t b = 0u; b < 2u; ++b) {
                        if (in_flight_[b]) {
                            double wms = 0.0;
                            Q4Status wst = wait_bank(vk, b, &wms, err);
                            if (!is_ok(wst) && is_ok(run_st)) run_st = wst;
                            stats.max_submit_ms = std::max(stats.max_submit_ms, elapsed_ms(bank_clk[b], Clock::now()));
                            stats.moe_compute_ms += wms;
                        }
                    }
                }
                if (!is_ok(run_st)) break;
            }

            // --- 5. Layer Close (if not already folded into final MoE submit) ---
            if (!layer_closed) {
                begin_cb(cb_[0]);
                record_layer_close(cb_[0]);
                run_st = record_submit(0u, &stats.dense_ms, err);
                if (!is_ok(run_st)) break;
            }
            if (ctx.diag_first) {
                // All routing uploads have retired. Reuse their GTT window.
                constexpr uint64_t row = 4ULL * kHiddenDim * sizeof(float);
                uint32_t crc = ~0u;
                // Bound each readback by the 32 MiB GTT auxiliary window.
                for (uint32_t t = 0; t < B; t += 1024u) {
                    const uint64_t bytes = std::min(1024u, B-t) * row;
                    begin_cb(cb_[0]);
                    cmd_compute_to_transfer_barrier(cb_[0]);
                    VkBufferCopy copy{layout.x_stream + t*row, gtt_aux_off, bytes};
                    vkCmdCopyBuffer(cb_[0], arena.buffer(), staging.buffer(), 1u, &copy);
                    cmd_transfer_to_host_barrier(cb_[0]);
                    run_st = record_submit(0u, &stats.dense_ms, err);
                    if (!is_ok(run_st)) break;
                    for (size_t j=0; j<bytes; ++j) {
                        crc ^= gtt_aux[j];
                        for (int bit=0; bit<8; ++bit) crc = (crc>>1) ^ ((0u-(crc&1u)) & 0x82f63b78u);
                    }
                }
                if (!is_ok(run_st)) break;
                std::fprintf(stderr,"[prefill] L%02u hidden_crc=%08x\n", L, ~crc);
            }
        } // end Layer 0..39
        if (!is_ok(run_st)) break;

        // 2d. After Layer 39 on the final macro-chunk: Final HC Collapse + LM Head + Argmax on last token (B - 1)
        if (is_final_chunk) {
            begin_cb(cb_[0]);
            // The final HC update is a shader write, not a transfer write.
            cmd_compute_to_transfer_barrier(cb_[0]);
            const uint64_t last_x_off = layout.x_stream + static_cast<uint64_t>(B - 1u) * 4ULL * kHiddenDim * sizeof(float);
            VkBufferCopy xcpy{last_x_off, ctx.off_x_stream, 4ULL * kHiddenDim * sizeof(float)};
            vkCmdCopyBuffer(cb_[0], arena.buffer(), ctx.scratch_buf, 1u, &xcpy);
            cmd_transfer_to_compute_barrier(cb_[0]);

            {
                PcFinalHcCollapse pc{};
                pc.x_addr      = ctx.rt_bdas->x_stream_bda;
                pc.h_norm_addr = ctx.rt_bdas->h_norm_bda;
                pc.norm_w_addr = ctx.weights->global.final_hc_norm_fp32;
                pc.active_m    = 1u;
                pc.flags       = FINAL_HC_FLAG_NORM_ONLY;
                pc.norm_eps    = 1e-6f;
                cmd_dispatch(cb_[0], ctx.pipelines_1d->final_hc_collapse_q4(), pc, 1u, 1u, 1u);
                cmd_compute_barrier(cb_[0]);
            }
            {
                const auto& gw = ctx.weights->global;
                PcDenseNvfp4Gemv pc{};
                pc.x_addr       = ctx.rt_bdas->h_norm_bda;
                pc.w_nib_addr   = gw.final_hc_wdown_nib;
                pc.w_scl_addr   = gw.final_hc_wdown_scl;
                pc.y_addr       = ctx.rt_bdas->hc_z256_bda;
                pc.m_count      = 1u;
                pc.n_dim        = 256u;
                pc.k_dim        = 8192u;
                pc.tensor_scale = gw.final_hc_wdown_is_q8 ? 0.25f : (gw.final_hc_wdown_tensor_scale * 0.25f);
                pc.act_mode     = DENSE_ACT_SILU;
                pc.flags        = gw.final_hc_wdown_is_q8 ? DENSE_FLAG_X_IS_FP32
                                                          : (DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_ONE_ROW_PER_WG);
                const auto& pipe = gw.final_hc_wdown_is_q8 ? ctx.pipelines_1c->dense_q8_gemv(1u)
                                                           : ctx.pipelines_1c->dense_nvfp4_gemv(1u);
                const uint32_t gx = gw.final_hc_wdown_is_q8 ? 64u : 256u;
                cmd_dispatch(cb_[0], pipe, pc, gx, 1u, 1u);
                cmd_compute_barrier(cb_[0]);
            }
            {
                const auto& gw = ctx.weights->global;
                PcHcWupCombineNvfp4 pc{};
                pc.z256_addr         = ctx.rt_bdas->hc_z256_bda;
                pc.w_nib_addr        = gw.final_hc_wup_nib;
                pc.w_scl_addr        = gw.final_hc_wup_scl;
                pc.h_norm_addr       = ctx.rt_bdas->h_norm_bda;
                pc.mixed_out_addr    = ctx.rt_bdas->h_final_bda;
                pc.rebar_mirror_addr = 0ULL;
                pc.active_m          = 1u;
                pc.k_dim             = 256u;
                pc.hidden_dim        = kHiddenDim;
                pc.tensor_scale      = gw.final_hc_wup_is_q8 ? 1.0f : gw.final_hc_wup_tensor_scale;
                pc.flags             = HC_WUP_COMBINE_FLAG_NONE;
                const auto& pipe     = gw.final_hc_wup_is_q8 ? ctx.pipelines_1c->hc_wup_combine_q8(1u)
                                                              : ctx.pipelines_1c->hc_wup_combine_nvfp4(1u);
                const uint32_t gx    = gw.final_hc_wup_is_q8 ? (kHiddenDim / 4u) : (kHiddenDim / 8u);
                cmd_dispatch(cb_[0], pipe, pc, gx, 1u, 1u);
                cmd_compute_barrier(cb_[0]);
            }
            {
                PcLmHeadQ8Gemv pc{};
                pc.x_addr          = ctx.rt_bdas->h_final_bda;
                pc.w_q8_addr       = ctx.weights->global.lm_head_q8_int8;
                pc.w_scl_fp16_addr = ctx.weights->global.lm_head_q8_fp16scl;
                pc.logits_out_addr = ctx.rt_bdas->lm_logits_bda;
                pc.active_m        = 1u;
                pc.vocab_size      = kVocabSize;
                pc.hidden_dim      = kHiddenDim;
                pc.flags           = LM_HEAD_FLAG_NONE;
                cmd_dispatch(cb_[0], ctx.pipelines_1d->lm_head_q8_gemv_q4(1u), pc, div_up(kVocabSize, 4u), 1u, 1u);
                cmd_compute_barrier(cb_[0]);
            }
            {
                PcLmHeadArgmaxTopk pc{};
                pc.logits_addr       = ctx.rt_bdas->lm_logits_bda;
                pc.partial_vals_addr = ctx.rt_bdas->lm_partial_vals_bda;
                pc.partial_ids_addr  = ctx.rt_bdas->lm_partial_ids_bda;
                pc.lm_out_addr       = ctx.rt_bdas->rebar_bda + 0x5CF40ULL;
                pc.active_m          = 1u;
                pc.vocab_size        = kVocabSize;
                pc.num_stage1_wgs    = kLmHeadStage1Wgs;
                pc.stage             = 0u;
                cmd_dispatch(cb_[0], ctx.pipelines_1d->lm_head_argmax_topk_q4(), pc, kLmHeadStage1Wgs, 1u, 1u);
                cmd_compute_barrier(cb_[0]);

                pc.stage = 1u;
                cmd_dispatch(cb_[0], ctx.pipelines_1d->lm_head_argmax_topk_q4(), pc, 1u, 1u, 1u);
            }

            run_st = record_submit(0u, &stats.dense_ms, err);
            if (!is_ok(run_st)) break;

            if (ctx.rebar && ctx.rebar->mailbox() != nullptr) {
                stats.last_lm_out = ctx.rebar->mailbox()->lm_out[0];
            }
        }
    } // end macro-chunks

    // 3. ALWAYS restore borrowed VRAM tail slots from .q4k slab_4p5 before returning!
    std::string restore_err;
    Q4Status rst = restore_borrowed_slots(&restore_err);
    if (!is_ok(rst)) {
        if (is_ok(run_st)) {
            run_st = rst;
            if (err) *err = restore_err;
        }
        return run_st;
    }

    if (!is_ok(run_st)) return run_st;

    if (prof_enabled) {
        std::printf("[PREFILL_MAX_SUBMIT] max_submit=%.2f ms (chunk=%u L%02u stage=%s)\n",
                    stats.max_submit_ms, max_sub_chunk, max_sub_layer, max_sub_stage);
        std::fflush(stdout);
    }

    if (out_next_engram_ctx) {
        out_next_engram_ctx[0] = cur_engram_ctx[0];
        out_next_engram_ctx[1] = cur_engram_ctx[1];
    }

    stats.total_ms = elapsed_ms(total_t0, Clock::now());
    stats.prefill_tok_s = (stats.total_ms > 0.0) ? (static_cast<double>(count) * 1000.0 / stats.total_ms) : 0.0;
    if (out_stats) *out_stats = stats;
    return Q4Status::OK;
}

} // namespace qwen4::runtime
