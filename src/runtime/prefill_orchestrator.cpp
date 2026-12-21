#include "runtime/prefill_orchestrator.h"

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
    uint32_t layer_id        = 0u;
    uint32_t expert_id       = 0u;
    uint32_t vram_slot_idx   = 0u;
    uint64_t file_offset_4p5 = 0ULL;
};

constexpr uint32_t kColdRingMaxWave = 8u; // Up to 8 experts/wave on Headless (4 on Wayland)

struct PrefillArenaLayout {
    uint64_t base_off    = 0ULL;
    uint64_t base_bda    = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint32_t b_dense     = 256u;
    uint32_t wave_slots  = 4u;

    // Persistent across L=0..39 for one macro-chunk [B_chunk]
    uint64_t x_stream       = 0ULL; // [B_chunk, 4, 2048] FP32
    uint64_t mixed_moe      = 0ULL; // [B_chunk, 2048] FP32
    uint64_t moe_accum      = 0ULL; // [B_chunk, 2048] FP32
    uint64_t inj_attn       = 0ULL; // [B_chunk, 4] FP32
    uint64_t inj_mlp        = 0ULL; // [B_chunk, 4] FP32
    uint64_t router_logits  = 0ULL; // [B_chunk, 256] FP32
    uint64_t shared_gate    = 0ULL; // [B_chunk] FP32
    uint64_t cold_ring[2][kColdRingMaxWave]{}; // 2 x wave_slots transient expert slots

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
                                        uint32_t wave_slots) noexcept {
    PrefillArenaLayout l{};
    l.base_off   = base_off;
    l.base_bda   = base_bda;
    l.b_dense    = b_dense;
    l.wave_slots = wave_slots;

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

    for (uint32_t b = 0u; b < 2u; ++b) {
        for (uint32_t s = 0u; s < wave_slots; ++s) {
            l.cold_ring[b][s] = alloc(kSlot4p5Bytes, 4096ULL);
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
    // Phase 2A Slice 4B: Empirical Zen 3 L3 sweet spot is 1-2 threads memcpy (<= 11 MiB/wave).
    if (tid >= 2) return;
    const auto* job = static_cast<const ParallelCopyJob*>(ctx);
    for (uint32_t i = static_cast<uint32_t>(tid); i < job->count; i += 2u) {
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
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (fence_[i] != VK_NULL_HANDLE) {
            vkDestroyFence(device_, fence_[i], nullptr);
            fence_[i] = VK_NULL_HANDLE;
        }
        cb_[i] = VK_NULL_HANDLE;
        xfer_cb_[i] = VK_NULL_HANDLE;
        in_flight_[i] = false;
    }
    if (tl_sem_ != VK_NULL_HANDLE) {
        vkDestroySemaphore(device_, tl_sem_, nullptr);
        tl_sem_ = VK_NULL_HANDLE;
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
    tl_val_         = 0ULL;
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
    cbai.commandBufferCount = 2u;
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
        xcbai.commandBufferCount = 2u;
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
        if (vkCreateSemaphore(device_, &sci, nullptr, &tl_sem_) != VK_SUCCESS) {
            tl_sem_         = VK_NULL_HANDLE;
            use_async_xfer_ = false;
        }
        tl_val_ = 0ULL;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    for (uint32_t i = 0u; i < 2u; ++i) {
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

    // Headless uses B_dense = 512 (2x dense weight reuse!) & 8-slot cold waves; Wayland uses 256 & 4-slot waves.
    const uint32_t req_wave_slots = is_wayland ? 4u : 8u;
    uint32_t b_chunk = std::min<uint32_t>(2048u, std::max<uint32_t>(256u, div_up(count, 256u) * 256u));
    uint32_t b_dense = is_wayland ? 256u : std::min<uint32_t>(512u, b_chunk);
    uint32_t wave_slots = req_wave_slots;

    PrefillArenaLayout layout{};
    uint32_t needed_slots = 0u;
    while (b_chunk >= 256u) {
        b_dense = is_wayland ? 256u : std::min<uint32_t>(512u, b_chunk);
        layout = compute_arena_layout(0ULL, 0ULL, b_chunk, b_dense, wave_slots);
        needed_slots = static_cast<uint32_t>((layout.total_bytes + kSlot4p5Bytes - 1ULL) / kSlot4p5Bytes);
        if (needed_slots + 64u <= avail_tail_slots || (b_chunk == 256u && needed_slots <= avail_tail_slots)) {
            break;
        }
        if (b_dense > 256u) {
            b_dense = 256u;
            layout = compute_arena_layout(0ULL, 0ULL, b_chunk, b_dense, wave_slots);
            needed_slots = static_cast<uint32_t>((layout.total_bytes + kSlot4p5Bytes - 1ULL) / kSlot4p5Bytes);
            if (needed_slots + 64u <= avail_tail_slots) break;
        }
        b_chunk /= 2u;
    }
    if (needed_slots > avail_tail_slots) {
        if (err) *err = "PrefillOrchestrator: insufficient unlocked VRAM tail for transient workspace";
        return Q4Status::OUT_OF_MEMORY;
    }

    const uint32_t borrow_start_slot = hot_cap - needed_slots;
    const uint64_t borrow_base_off   = arena.expert_slot_offset(borrow_start_slot);
    const uint64_t borrow_base_bda   = arena.expert_slot_bda(borrow_start_slot);
    layout = compute_arena_layout(borrow_base_off, borrow_base_bda, b_chunk, b_dense, wave_slots);
    stats.borrowed_vram_slots = needed_slots;
    stats.macro_chunk_size    = b_chunk;

    // Record all VRAM experts occupying [borrow_start_slot .. hot_cap - 1] for deterministic restore
    std::vector<BorrowedSlotInfo> borrowed_experts;
    borrowed_experts.reserve(needed_slots);
    for (uint32_t l = 0u; l < num_l; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& ent = ert.entry(l, e);
            if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT &&
                ert_get_vram_slot(ent) >= borrow_start_slot) {
                const uint32_t flat = ert_flat_index(l, e);
                borrowed_experts.push_back(BorrowedSlotInfo{
                    l, e, ert_get_vram_slot(ent), sindex[flat].file_offset_4p5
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

    auto wait_timeline = [&](uint64_t target_val, double* out_ms, std::string* werr) -> Q4Status {
        if (target_val == 0ULL || tl_sem_ == VK_NULL_HANDLE) {
            if (out_ms) *out_ms = 0.0;
            return Q4Status::OK;
        }
        const auto t0 = Clock::now();
        VkSemaphoreWaitInfo wi{};
        wi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1u;
        wi.pSemaphores    = &tl_sem_;
        wi.pValues        = &target_val;
        if (vkWaitSemaphores(vk.device(), &wi, UINT64_MAX) != VK_SUCCESS) {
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

    // Restore all borrowed VRAM tail slots from .q4k slab_4p5 via existing StagingRing
    auto restore_borrowed_slots = [&](std::string* rerr) -> Q4Status {
        for (uint32_t b = 0u; b < 2u; ++b) {
            Q4Status wst = wait_bank(vk, b, nullptr, rerr);
            if (!is_ok(wst)) return wst;
        }
        if (tl_val_ > 0ULL && tl_sem_ != VK_NULL_HANDLE) {
            Q4Status tst = wait_timeline(tl_val_, nullptr, rerr);
            if (!is_ok(tst)) return tst;
        }
        const auto rt0 = Clock::now();
        constexpr uint32_t kRestoreBatch = 16u;
        uint8_t* gtt = static_cast<uint8_t*>(staging.mapped_ptr());
        for (size_t i0 = 0u; i0 < borrowed_experts.size(); i0 += kRestoreBatch) {
            const size_t cnt = std::min<size_t>(kRestoreBatch, borrowed_experts.size() - i0);
            for (size_t j = 0u; j < cnt; ++j) {
                const auto& bs = borrowed_experts[i0 + j];
                Q4Status rst_rd = read_slot_to_gtt(bs.file_offset_4p5, kSlot4p5Bytes, gtt + j * kSlot4p5Bytes, rerr);
                if (!is_ok(rst_rd)) return rst_rd;
            }
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(cb_[0], 0u);
            vkBeginCommandBuffer(cb_[0], &bi);
            for (size_t j = 0u; j < cnt; ++j) {
                const auto& bs = borrowed_experts[i0 + j];
                VkBufferCopy reg{};
                reg.srcOffset = j * kSlot4p5Bytes;
                reg.dstOffset = arena.expert_slot_offset(bs.vram_slot_idx);
                reg.size      = kSlot4p5Bytes;
                vkCmdCopyBuffer(cb_[0], staging.buffer(), arena.buffer(), 1u, &reg);
            }
            double sms = 0.0;
            Q4Status sst = submit_and_wait(vk, 0u, &sms, rerr);
            if (!is_ok(sst)) return sst;
            stats.max_submit_ms = std::max(stats.max_submit_ms, sms);
            ++stats.total_submits;
        }
        stats.restore_ms = elapsed_ms(rt0, Clock::now());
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

    auto record_submit = [&](uint32_t bank, double* bucket_ms, std::string* serr) -> Q4Status {
        double sms = 0.0;
        Q4Status sst = submit_and_wait(vk, bank, &sms, serr);
        if (!is_ok(sst)) return sst;
        stats.max_submit_ms = std::max(stats.max_submit_ms, sms);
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
    const bool use_async_engram = do_chunk_ple && (count > b_chunk) && !is_wayland;
    std::vector<float> engram_chunk_f32[2];
    if (do_chunk_ple) {
        engram_chunk_f32[0].resize(static_cast<size_t>(b_chunk) * kHiddenDim);
        if (use_async_engram) {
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

    // GTT staging layout (128 MiB = 2 x 64 MiB):
    //   - Bank 0 [0..16 MiB):     cold wave bank 0 (<= 8 * 1.69 MiB = 13.53 MiB)
    //   - Bank 1 [64..80 MiB):    cold wave bank 1 (<= 8 * 1.69 MiB = 13.53 MiB)
    //   - Aux    [96..128 MiB):   router_logits (<= 2 MiB), tok_ids/wts (<= 128 KiB), vram_meta (<= 4 KiB)
    // Keeping Aux in [96..128 MiB) means Bank 0 and Bank 1 NEVER alias with Aux!
    const uint64_t gtt_aux_off = 96ULL * 1024ULL * 1024ULL;
    uint8_t* gtt_base          = static_cast<uint8_t*>(staging.mapped_ptr());
    uint8_t* gtt_aux           = gtt_base + gtt_aux_off;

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
        bool        active = false;
        ~AsyncEngramState() {
            if (thread.joinable()) thread.join();
        }
    } async_eng{};

    Q4Status run_st = Q4Status::OK;

    for (uint32_t chunk_idx = 0u, chunk_start = 0u; chunk_start < count; ++chunk_idx, chunk_start += b_chunk) {
        const uint32_t B = std::min(b_chunk, count - chunk_start);
        const uint32_t chunk_pos_base = ctx.pos_base + chunk_start;
        const bool is_final_chunk = (chunk_start + B == count);
        const uint32_t cur_eng_bank = use_async_engram ? (chunk_idx & 1u) : 0u;

        // 2a. Upload [B, 2048] FP16 embeddings -> INIT_X_FROM_EMBED -> X_stream [B, 4, 2048] FP32
        {
            uint16_t* dst_emb = reinterpret_cast<uint16_t*>(gtt_base);
            for (uint32_t t = 0u; t < B; ++t) {
                const uint32_t tid = token_ids[chunk_start + t];
                std::memcpy(dst_emb + static_cast<size_t>(t) * kHiddenDim,
                            ctx.embed_table + static_cast<size_t>(tid) * kHiddenDim,
                            kHiddenDim * sizeof(uint16_t));
            }
            begin_cb(cb_[0]);
            VkBufferCopy cpy{0ULL, layout.embed_f16, static_cast<uint64_t>(B) * kHiddenDim * sizeof(uint16_t)};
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

            run_st = record_submit(0u, &stats.dense_ms, err);
            if (!is_ok(run_st)) break;
        }

        // 2b. Obtain L1 Engram [B, 2048] FP32 rows for this chunk, then overlap Chunk c+1 prefetch
        //     behind Chunk c's 40-layer GPU compute (Headless multi-chunk, 0 disk experts).
        if (do_chunk_ple) {
            if (async_eng.active) {
                const auto et0 = Clock::now();
                if (async_eng.thread.joinable()) async_eng.thread.join();
                stats.engram_ms += elapsed_ms(et0, Clock::now());
                async_eng.active = false;
                if (!is_ok(async_eng.status)) {
                    run_st = async_eng.status;
                    if (err) *err = async_eng.err;
                    break;
                }
                cur_engram_ctx[0] = async_eng.next_ctx[0];
                cur_engram_ctx[1] = async_eng.next_ctx[1];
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
                stats.engram_ms += elapsed_ms(et0, Clock::now());
                if (!is_ok(run_st)) break;
                cur_engram_ctx[0] = next_ctx[0];
                cur_engram_ctx[1] = next_ctx[1];
            }

            // Launch Chunk c+1 Engram prefetch on a single background thread while GPU executes Chunk c.
            // Uses an uninitialized dummy UringPool so fetch_chunk takes its thread-safe aligned O_DIRECT
            // pread path (respecting IORING_SETUP_SINGLE_ISSUER on the main thread's ring_engram).
            if (use_async_engram && !is_final_chunk) {
                const uint32_t next_start = chunk_start + B;
                const uint32_t next_B     = std::min(b_chunk, count - next_start);
                const uint32_t next_bank  = cur_eng_bank ^ 1u;
                const uint32_t prev_c0    = cur_engram_ctx[0];
                const uint32_t prev_c1    = cur_engram_ctx[1];
                async_eng.status = Q4Status::OK;
                async_eng.err.clear();
                async_eng.active = true;
                async_eng.thread = std::thread([&ctx, &engram_chunk_f32, &async_eng,
                                                token_ids, next_start, next_B, next_bank, prev_c0, prev_c1]() {
                    io::UringPool bg_dummy_pool{};
                    io::EngramFetchStats estats{};
                    const uint32_t pctx[2] = {prev_c0, prev_c1};
                    async_eng.status = ctx.engram->fetch_chunk(bg_dummy_pool,
                                                               token_ids + next_start,
                                                               next_B,
                                                               pctx,
                                                               engram_chunk_f32[next_bank].data(),
                                                               async_eng.next_ctx,
                                                               &estats,
                                                               &async_eng.err);
                });
            }
        } else {
            for (uint32_t t = 0u; t < B; ++t) {
                cur_engram_ctx[0] = cur_engram_ctx[1];
                cur_engram_ctx[1] = token_ids[chunk_start + t];
            }
        }

        // 2c. 40-Layer Execution Loop
        for (uint32_t L = 0u; L < num_l; ++L) {
            const Q4LayerWeightBdas& lw = ctx.weights->layers[L];
            const bool is_qsa = ((L % 4u) == 3u);

            // --- Entry-L1 PLE (L == 1) ---
            if (L == 1u && do_chunk_ple) {
                for (uint32_t sub0 = 0u; sub0 < B; sub0 += b_dense) {
                    const uint32_t sb = std::min(b_dense, B - sub0);
                    const uint64_t ple_bytes = static_cast<uint64_t>(sb) * kHiddenDim * sizeof(float);
                    std::memcpy(gtt_base, engram_chunk_f32[cur_eng_bank].data() + static_cast<size_t>(sub0) * kHiddenDim, ple_bytes);

                    begin_cb(cb_[0]);
                    VkBufferCopy cpy{0ULL, layout.ple_engram, ple_bytes};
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
            const bool batch_non_moe_cb = !is_wayland && !prof_layer;
            double prof_acc[16]{};
            uint64_t prof_ts[24]{};
            auto prof_mark = [&](VkCommandBuffer cmd, uint32_t idx) {
                if (prof_layer) {
                    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_qpool_, idx);
                }
            };
            if (batch_non_moe_cb) {
                begin_cb(cb_[0]);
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

                // 3. Post-Mixer / Pre-MoE HC
                {
                    PcHcPrefillOps pc{};
                    pc.x_addr            = x_sub_bda;
                    pc.h_norm_addr       = layout.bda(layout.h_norm);
                    pc.norm_w_addr       = lw.mlp_hc_norm_fp32;
                    pc.w_inj_or_wup_addr = lw.mlp_hc_inject_fp16;
                    pc.mixer_out_addr    = layout.bda(layout.mixer_out);
                    pc.inj_addr          = inj_attn_sub;
                    pc.seq_len           = sb;
                    pc.norm_eps          = 1e-6f;
                    pc.flags             = HC_PREFILL_FLAG_ADD_MIXER;
                    cmd_dispatch(cb_[0], pipes_.hc_prefill_ops(), pc, sb, 1u, 1u);
                    cmd_compute_barrier(cb_[0]);
                    prof_mark(cb_[0], 10u);

                    pc = {};
                    pc.x_addr            = x_sub_bda;
                    pc.h_norm_addr       = layout.bda(layout.h_norm);
                    pc.norm_w_addr       = lw.mlp_hc_norm_fp32;
                    pc.w_inj_or_wup_addr = lw.mlp_hc_inject_fp16;
                    pc.inj_addr          = inj_mlp_sub;
                    pc.seq_len           = sb;
                    pc.norm_eps          = 1e-6f;
                    pc.flags             = HC_PREFILL_FLAG_NORM_AND_INJ;
                    cmd_dispatch(cb_[0], pipes_.hc_prefill_ops(), pc, sb, 1u, 1u);
                    cmd_compute_barrier(cb_[0]);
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
                if (prof_layer) prof_mark(cb_[0], 1u);
                VkBufferCopy rcpy{layout.router_logits, gtt_aux_off, static_cast<uint64_t>(B) * 256ULL * sizeof(float)};
                vkCmdCopyBuffer(cb_[0], arena.buffer(), staging.buffer(), 1u, &rcpy);
                cmd_transfer_to_host_barrier(cb_[0]);
                if (prof_layer) prof_mark(cb_[0], 2u);

                // Phase 2A Slice 4B: Full-layer non-MoE SDMA overlap on Headless (B >= 1024, dedicated_sdma=1)
                // Submit non-MoE CB asynchronously, then stage + SDMA-copy Wave 0 of Layer L's cold RAM experts
                // into bank 0 concurrently while GPU computes GDN/QSA + HC + Router!
                const bool do_non_moe_sdma_overlap =
                    batch_non_moe_cb && use_async_xfer_ && vk.has_dedicated_transfer_queue() && (B >= 1024u);
                if (!do_non_moe_sdma_overlap) {
                    run_st = record_submit(0u, is_qsa ? &stats.qsa_ms : &stats.gdn_ms, err);
                    if (!is_ok(run_st)) break;
                }

                if (prof_layer) {
                    if (vkGetQueryPoolResults(device_, prof_qpool_, 0u, 3u, 3u * sizeof(uint64_t), prof_ts,
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                        prof_acc[14] = static_cast<double>(prof_ts[1] - prof_ts[0]) * ts_ms_scale;
                        prof_acc[15] = static_cast<double>(prof_ts[2] - prof_ts[1]) * ts_ms_scale;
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
                }
            }

            // 4a-overlap: If Headless + dedicated SDMA + B >= 1024, submit non-MoE CB async and overlap Wave 0 RAM->SDMA!
            struct ColdWaveMeta {
                uint32_t count = 0u;
                uint32_t exps[kColdRingMaxWave]{};
                bool     is_q3[kColdRingMaxWave]{};
                uint64_t bytes[kColdRingMaxWave]{};
                float    ts[kColdRingMaxWave][3]{};
            };
            constexpr uint64_t kL3WaveMaxBytes = 11ULL * 1024ULL * 1024ULL; // Zen 3 32 MiB L3 sweet spot (2x <= 22 MiB)
            ColdWaveMeta pre_wave{};
            uint64_t     pre_xfer_sig_v = 0ULL;
            bool         exp_prestaged[kExpertsPerLayer]{};
            {
                const bool do_non_moe_sdma_overlap =
                    batch_non_moe_cb && use_async_xfer_ && vk.has_dedicated_transfer_queue() && (B >= 1024u);
                if (do_non_moe_sdma_overlap) {
                    if (vkEndCommandBuffer(cb_[0]) != VK_SUCCESS) { run_st = Q4Status::VK_COMMAND_FAILED; break; }
                    vkResetFences(device_, 1u, &fence_[0]);
                    VkSubmitInfo si{};
                    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1u;
                    si.pCommandBuffers    = &cb_[0];
                    const auto nm_t0 = Clock::now();
                    if (vkQueueSubmit(vk.compute_queue(), 1u, &si, fence_[0]) != VK_SUCCESS) {
                        run_st = Q4Status::VK_COMMAND_FAILED;
                        break;
                    }
                    ++stats.total_submits;

                    // Speculatively stage first <= 11 MiB of Layer L's LOC_RAM_SLOT experts into bank 0
                    ParallelCopyJob ram_job{};
                    uint64_t wave_bytes = 0ULL;
                    for (uint32_t e = 0u; e < kExpertsPerLayer && pre_wave.count < wave_slots; ++e) {
                        const Q4ErtEntry& ent = ert.entry(L, e);
                        if (ert_get_tier(ent) != Q4ExpertTier::LOC_RAM_SLOT) continue;
                        const bool is_q3 = (ert_get_format_id(ent) == static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3));
                        const uint64_t eb = is_q3 ? kSlot3p5Bytes : kSlot4p5Bytes;
                        if (pre_wave.count > 0u && wave_bytes + eb > kL3WaveMaxBytes) break;
                        const uint32_t j = pre_wave.count++;
                        const void* rptr = ert.ram_slot_ptr(L, e);
                        uint8_t* dst     = gtt_base + j * kSlot4p5Bytes;
                        pre_wave.exps[j]  = e;
                        pre_wave.is_q3[j] = is_q3;
                        pre_wave.bytes[j] = eb;
                        if (is_q3) {
                            const auto* mt = reinterpret_cast<const Q4Cold3p5ExpertSlot*>(rptr);
                            std::memcpy(pre_wave.ts[j], mt->meta_tail.tensor_scale, 12u);
                        } else {
                            const auto* mt = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(rptr);
                            std::memcpy(pre_wave.ts[j], mt->meta_tail.tensor_scale, 12u);
                        }
                        ram_job.items[ram_job.count++] = {rptr, dst, eb};
                        wave_bytes += eb;
                        exp_prestaged[e] = true;
                    }
                    if (ram_job.count > 0u) {
                        if (ctx.workers && ctx.workers->is_initialized() && ram_job.count >= 2u) {
                            ctx.workers->run_parallel(parallel_copy_worker, &ram_job);
                        } else {
                            for (uint32_t k = 0u; k < ram_job.count; ++k) {
                                std::memcpy(ram_job.items[k].dst, ram_job.items[k].src, ram_job.items[k].bytes);
                            }
                        }
                        begin_cb(xfer_cb_[0]);
                        for (uint32_t j = 0u; j < pre_wave.count; ++j) {
                            VkBufferCopy ecpy{j * kSlot4p5Bytes, layout.cold_ring[0][j], pre_wave.bytes[j]};
                            vkCmdCopyBuffer(xfer_cb_[0], staging.buffer(), arena.buffer(), 1u, &ecpy);
                        }
                        if (vkEndCommandBuffer(xfer_cb_[0]) != VK_SUCCESS) { run_st = Q4Status::VK_COMMAND_FAILED; break; }
                        pre_xfer_sig_v = ++tl_val_;
                        VkTimelineSemaphoreSubmitInfo tlsi{};
                        tlsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                        tlsi.signalSemaphoreValueCount = 1u;
                        tlsi.pSignalSemaphoreValues    = &pre_xfer_sig_v;
                        VkSubmitInfo xsi{};
                        xsi.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        xsi.pNext                = &tlsi;
                        xsi.commandBufferCount   = 1u;
                        xsi.pCommandBuffers      = &xfer_cb_[0];
                        xsi.signalSemaphoreCount = 1u;
                        xsi.pSignalSemaphores    = &tl_sem_;
                        if (vkQueueSubmit(vk.transfer_queue(), 1u, &xsi, VK_NULL_HANDLE) != VK_SUCCESS) {
                            run_st = Q4Status::VK_COMMAND_FAILED;
                            break;
                        }
                    }

                    // Now wait for non-MoE CB (which ran concurrently with Wave 0 memcpy + SDMA!)
                    if (vkWaitForFences(device_, 1u, &fence_[0], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
                        run_st = Q4Status::VK_COMMAND_FAILED;
                        break;
                    }
                    const double nm_ms = elapsed_ms(nm_t0, Clock::now());
                    if (nm_ms > stats.max_submit_ms) stats.max_submit_ms = nm_ms;
                    *(is_qsa ? &stats.qsa_ms : &stats.gdn_ms) += nm_ms;
                }
            }

            // 4b. Core-0 deterministic Top-8 routing + expert partitioning (VRAM vs Cold)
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

            vram_active_exps.clear();
            cold_active_exps.clear();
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
                } else if (!exp_prestaged[e]) {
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

            // Stage routing tables + read VRAM experts' 12 B tensor_scales + run Shared Expert
            const uint64_t ids_bytes         = static_cast<uint64_t>(flat_cursor) * sizeof(uint32_t);
            const uint64_t wts_bytes         = static_cast<uint64_t>(flat_cursor) * sizeof(float);
            const uint64_t wts_gtt_off       = gtt_aux_off + align_up_u64(ids_bytes, 256ULL);
            const uint64_t vram_meta_gtt_off = wts_gtt_off + align_up_u64(wts_bytes, 256ULL);
            if (flat_cursor > 0u) {
                std::memcpy(gtt_aux, flat_tok_ids.data(), ids_bytes);
                std::memcpy(gtt_base + wts_gtt_off, flat_tok_wts.data(), wts_bytes);
            }

            {
                begin_cb(cb_[0]);
                if (flat_cursor > 0u) {
                    VkBufferCopy c_id{gtt_aux_off, layout.moe_tok_ids, ids_bytes};
                    VkBufferCopy c_wt{wts_gtt_off, layout.moe_tok_wts, wts_bytes};
                    vkCmdCopyBuffer(cb_[0], staging.buffer(), arena.buffer(), 1u, &c_id);
                    vkCmdCopyBuffer(cb_[0], staging.buffer(), arena.buffer(), 1u, &c_wt);
                }
                for (size_t vi = 0u; vi < vram_active_exps.size(); ++vi) {
                    const uint32_t e     = vram_active_exps[vi];
                    const uint32_t vslot = ert_get_vram_slot(ert.entry(L, e));
                    VkBufferCopy mcpy{};
                    mcpy.srcOffset = arena.expert_slot_offset(vslot) + offsetof(Q4Nvfp4ExpertSlot, meta_tail);
                    mcpy.dstOffset = vram_meta_gtt_off + vi * 16ULL;
                    mcpy.size      = 16ULL;
                    vkCmdCopyBuffer(cb_[0], arena.buffer(), staging.buffer(), 1u, &mcpy);
                }
                cmd_transfer_to_host_barrier(cb_[0]);
                cmd_transfer_to_compute_barrier(cb_[0]);

                for (uint32_t s0 = 0u; s0 < B; s0 += 512u) {
                    const uint32_t sn = std::min(512u, B - s0);
                    const uint64_t x_s = layout.bda(layout.mixed_moe) + static_cast<uint64_t>(s0) * kHiddenDim * sizeof(uint16_t);
                    dispatch_dense_wmma(cb_[0], lw.shared_expert_is_q8,
                                        x_s, lw.shared_gate_nib, lw.shared_gate_scl,
                                        layout.bda(layout.moe_gate), sn, kMoeInterDim, kHiddenDim,
                                        lw.shared_expert_is_q8 ? 1.0f : lw.shared_gate_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    dispatch_dense_wmma(cb_[0], lw.shared_expert_is_q8,
                                        x_s, lw.shared_up_nib, lw.shared_up_scl,
                                        layout.bda(layout.moe_up), sn, kMoeInterDim, kHiddenDim,
                                        lw.shared_expert_is_q8 ? 1.0f : lw.shared_up_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cb_[0]);

                    PcPrefillMoeAux swpc{};
                    swpc.src_a_addr = layout.bda(layout.moe_gate);
                    swpc.src_b_addr = layout.bda(layout.moe_up);
                    swpc.dst_addr   = layout.bda(layout.moe_mid);
                    swpc.rows       = sn;
                    swpc.dim        = kMoeInterDim;
                    swpc.op_mode    = PREFILL_MOE_AUX_SWIGLU_FUSE;
                    cmd_dispatch(cb_[0], pipes_.prefill_moe_aux(), swpc, div_up(kMoeInterDim, 256u), sn, 1u);
                    cmd_compute_barrier(cb_[0]);

                    dispatch_dense_wmma(cb_[0], lw.shared_expert_is_q8,
                                        layout.bda(layout.moe_mid), lw.shared_down_nib, lw.shared_down_scl,
                                        layout.bda(layout.moe_shared_dn), sn, kHiddenDim, kMoeInterDim,
                                        lw.shared_expert_is_q8 ? 1.0f : lw.shared_down_tensor_scale,
                                        PREFILL_ACT_NONE, PREFILL_WMMA_FLAG_NONE);
                    cmd_compute_barrier(cb_[0]);

                    PcPrefillMoeAux sgpc{};
                    sgpc.src_a_addr   = layout.bda(layout.moe_shared_dn);
                    sgpc.dst_addr     = layout.bda(layout.moe_accum) + static_cast<uint64_t>(s0) * kHiddenDim * sizeof(float);
                    sgpc.weights_addr = layout.bda(layout.shared_gate) + static_cast<uint64_t>(s0) * sizeof(float);
                    sgpc.rows         = sn;
                    sgpc.dim          = kHiddenDim;
                    sgpc.op_mode      = PREFILL_MOE_AUX_SHARED_GATE_SCALE;
                    sgpc.flags        = PREFILL_MOE_AUX_FLAG_NONE;
                    cmd_dispatch(cb_[0], pipes_.prefill_moe_aux(), sgpc, div_up(kHiddenDim, 256u), sn, 1u);
                    cmd_compute_barrier(cb_[0]);
                }

                run_st = record_submit(0u, &stats.moe_compute_ms, err);
                if (!is_ok(run_st)) break;
            }

            // Helper: Stage wave [c0 .. c0 + cn) of cold experts into GTT bank (L3-sized <= 11 MiB, 1-2T memcpy!)
            auto stage_cold_wave_to_gtt = [&](size_t c0, uint32_t bank, ColdWaveMeta* out_meta, std::string* serr) -> Q4Status {
                const auto ht0 = Clock::now();
                const size_t max_cn = std::min<size_t>(wave_slots, cold_active_exps.size() - c0);
                out_meta->count = 0u;
                const uint64_t bank_gtt_off = static_cast<uint64_t>(bank) * kGttStagingHalfBytes;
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
                        Q4Status st = read_slot_to_gtt(sindex[flat].file_offset_4p5, kSlot4p5Bytes, dst, serr);
                        if (!is_ok(st)) return st;
                        const auto* mt = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(dst);
                        std::memcpy(out_meta->ts[slot_j], mt->meta_tail.tensor_scale, 12u);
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
            };

            // 4c & 4d: VRAM-resident hot experts + Double-Buffered Async SDMA Cold MoE + Folded Layer Close
            const bool layer_has_cold = !cold_active_exps.empty();
            bool layer_closed = false;

            if (use_async_xfer_ && !is_wayland) {
                // --- ASYNC SDMA + TIMELINE SEMAPHORE PIPELINE (Headless) ---
                // Extra hide window: submit ALL VRAM-hot experts + any non-MoE pre-staged Wave 0 experts
                // asynchronously on cb_[0], then immediately stage + SDMA-transfer next wave on bank 1!
                uint64_t comp_done_val[2] = {0ULL, 0ULL};
                bool has_active_pre = false;
                for (uint32_t j = 0u; j < pre_wave.count; ++j) {
                    if (exp_counts[pre_wave.exps[j]] > 0u) { has_active_pre = true; break; }
                }
                if (!vram_active_exps.empty() || has_active_pre) {
                    begin_cb(cb_[0]);
                    if (pre_xfer_sig_v > 0ULL) {
                        cmd_transfer_to_compute_barrier(cb_[0]);
                        cmd_compute_barrier(cb_[0]);
                    }
                    for (size_t j = 0u; j < vram_active_exps.size(); ++j) {
                        const uint32_t e     = vram_active_exps[j];
                        const uint32_t vslot = ert_get_vram_slot(ert.entry(L, e));
                        const float* ts      = reinterpret_cast<const float*>(gtt_base + vram_meta_gtt_off + j * 16ULL);
                        record_expert(cb_[0], e, arena.expert_slot_bda(vslot), false, ts);
                    }
                    for (uint32_t j = 0u; j < pre_wave.count; ++j) {
                        if (exp_counts[pre_wave.exps[j]] == 0u) continue;
                        record_expert(cb_[0], pre_wave.exps[j], layout.bda(layout.cold_ring[0][j]),
                                      pre_wave.is_q3[j], pre_wave.ts[j]);
                    }
                    if (!layer_has_cold) {
                        record_layer_close(cb_[0]);
                        layer_closed = true;
                    }
                    if (vkEndCommandBuffer(cb_[0]) != VK_SUCCESS) { run_st = Q4Status::VK_COMMAND_FAILED; break; }
                    const uint64_t sig_v = ++tl_val_;
                    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    VkTimelineSemaphoreSubmitInfo tlsi{};
                    tlsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                    tlsi.waitSemaphoreValueCount   = (pre_xfer_sig_v > 0ULL) ? 1u : 0u;
                    tlsi.pWaitSemaphoreValues      = (pre_xfer_sig_v > 0ULL) ? &pre_xfer_sig_v : nullptr;
                    tlsi.signalSemaphoreValueCount = 1u;
                    tlsi.pSignalSemaphoreValues    = &sig_v;
                    VkSubmitInfo si{};
                    si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.pNext                = &tlsi;
                    si.waitSemaphoreCount   = (pre_xfer_sig_v > 0ULL) ? 1u : 0u;
                    si.pWaitSemaphores      = (pre_xfer_sig_v > 0ULL) ? &tl_sem_ : nullptr;
                    si.pWaitDstStageMask    = (pre_xfer_sig_v > 0ULL) ? &wait_stage : nullptr;
                    si.commandBufferCount   = 1u;
                    si.pCommandBuffers      = &cb_[0];
                    si.signalSemaphoreCount = 1u;
                    si.pSignalSemaphores    = &tl_sem_;
                    if (vkQueueSubmit(vk.compute_queue(), 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
                        run_st = Q4Status::VK_COMMAND_FAILED;
                        break;
                    }
                    comp_done_val[0] = sig_v;
                    ++stats.total_submits;
                } else if (pre_xfer_sig_v > 0ULL) {
                    // Drain unused speculative pre-stage transfer before reusing bank 0
                    double wms = 0.0;
                    run_st = wait_timeline(pre_xfer_sig_v, &wms, err);
                    if (!is_ok(run_st)) break;
                }

                // Start cold waves on bank 1 if cb_[0] is in-flight so Wave 1 overlaps 100% with VRAM-hot + pre_wave!
                uint32_t bank = (comp_done_val[0] > 0ULL) ? 1u : 0u;
                for (size_t c0 = 0u; c0 < cold_active_exps.size(); ) {
                    // Wait only for previous compute use of `bank` (2 waves ago) before overwriting GTT[bank] + cold_ring[bank]
                    if (comp_done_val[bank] > 0ULL) {
                        double wms = 0.0;
                        run_st = wait_timeline(comp_done_val[bank], &wms, err);
                        if (!is_ok(run_st)) break;
                        stats.moe_compute_ms += wms;
                    }

                    ColdWaveMeta meta{};
                    run_st = stage_cold_wave_to_gtt(c0, bank, &meta, err);
                    if (!is_ok(run_st)) break;
                    c0 += meta.count;
                    const bool is_last_wave = (c0 >= cold_active_exps.size());

                    // Stage 1: Submit GTT[bank] -> cold_ring[bank] on Async SDMA Queue
                    const uint64_t bank_gtt_off = static_cast<uint64_t>(bank) * kGttStagingHalfBytes;
                    begin_cb(xfer_cb_[bank]);
                    for (uint32_t j = 0u; j < meta.count; ++j) {
                        VkBufferCopy ecpy{bank_gtt_off + j * kSlot4p5Bytes, layout.cold_ring[bank][j], meta.bytes[j]};
                        vkCmdCopyBuffer(xfer_cb_[bank], staging.buffer(), arena.buffer(), 1u, &ecpy);
                    }
                    if (vkEndCommandBuffer(xfer_cb_[bank]) != VK_SUCCESS) { run_st = Q4Status::VK_COMMAND_FAILED; break; }

                    const uint64_t xfer_sig_v = ++tl_val_;
                    {
                        VkTimelineSemaphoreSubmitInfo tlsi{};
                        tlsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                        tlsi.signalSemaphoreValueCount = 1u;
                        tlsi.pSignalSemaphoreValues    = &xfer_sig_v;
                        VkSubmitInfo si{};
                        si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        si.pNext                = &tlsi;
                        si.commandBufferCount   = 1u;
                        si.pCommandBuffers      = &xfer_cb_[bank];
                        si.signalSemaphoreCount = 1u;
                        si.pSignalSemaphores    = &tl_sem_;
                        if (vkQueueSubmit(vk.transfer_queue(), 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
                            run_st = Q4Status::VK_COMMAND_FAILED;
                            break;
                        }
                    }

                    // Stage 2: Submit Compute Queue waiting on xfer_sig_v (0 host blocking!)
                    begin_cb(cb_[bank]);
                    cmd_transfer_to_compute_barrier(cb_[bank]);
                    cmd_compute_barrier(cb_[bank]);
                    for (uint32_t j = 0u; j < meta.count; ++j) {
                        record_expert(cb_[bank], meta.exps[j], layout.bda(layout.cold_ring[bank][j]), meta.is_q3[j], meta.ts[j]);
                    }
                    if (is_last_wave) {
                        record_layer_close(cb_[bank]);
                        layer_closed = true;
                    }
                    if (vkEndCommandBuffer(cb_[bank]) != VK_SUCCESS) { run_st = Q4Status::VK_COMMAND_FAILED; break; }

                    const uint64_t comp_sig_v = ++tl_val_;
                    {
                        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                        VkTimelineSemaphoreSubmitInfo tlsi{};
                        tlsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                        tlsi.waitSemaphoreValueCount   = 1u;
                        tlsi.pWaitSemaphoreValues      = &xfer_sig_v;
                        tlsi.signalSemaphoreValueCount = 1u;
                        tlsi.pSignalSemaphoreValues    = &comp_sig_v;
                        VkSubmitInfo si{};
                        si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        si.pNext                = &tlsi;
                        si.waitSemaphoreCount   = 1u;
                        si.pWaitSemaphores      = &tl_sem_;
                        si.pWaitDstStageMask    = &wait_stage;
                        si.commandBufferCount   = 1u;
                        si.pCommandBuffers      = &cb_[bank];
                        si.signalSemaphoreCount = 1u;
                        si.pSignalSemaphores    = &tl_sem_;
                        if (vkQueueSubmit(vk.compute_queue(), 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
                            run_st = Q4Status::VK_COMMAND_FAILED;
                            break;
                        }
                        comp_done_val[bank] = comp_sig_v;
                        ++stats.total_submits;
                    }
                    bank ^= 1u;
                }
                if (!is_ok(run_st)) break;

                // Drain final wave(s) of this layer
                const uint64_t final_wait = std::max(comp_done_val[0], comp_done_val[1]);
                if (final_wait > 0ULL) {
                    double wms = 0.0;
                    run_st = wait_timeline(final_wait, &wms, err);
                    if (!is_ok(run_st)) break;
                    stats.moe_compute_ms += wms;
                }
            } else {
                // --- WAYLAND / SINGLE-QUEUE SAFE PATH (strict <= 28 ms/submit) ---
                const uint32_t vram_batch_cap = is_wayland ? 16u : 64u;
                for (size_t v0 = 0u; v0 < vram_active_exps.size(); v0 += vram_batch_cap) {
                    const size_t vn = std::min<size_t>(vram_batch_cap, vram_active_exps.size() - v0);
                    begin_cb(cb_[0]);
                    for (size_t j = 0u; j < vn; ++j) {
                        const uint32_t e     = vram_active_exps[v0 + j];
                        const uint32_t vslot = ert_get_vram_slot(ert.entry(L, e));
                        const float* ts      = reinterpret_cast<const float*>(gtt_base + vram_meta_gtt_off + (v0 + j) * 16ULL);
                        record_expert(cb_[0], e, arena.expert_slot_bda(vslot), false, ts);
                    }
                    run_st = record_submit(0u, &stats.moe_compute_ms, err);
                    if (!is_ok(run_st)) break;
                }
                if (!is_ok(run_st)) break;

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

                    const uint64_t bank_gtt_off = static_cast<uint64_t>(bank) * kGttStagingHalfBytes;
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
                if (!is_ok(run_st)) break;
            }

            // --- 5. Layer Close (if not already folded into final MoE submit) ---
            if (!layer_closed) {
                begin_cb(cb_[0]);
                record_layer_close(cb_[0]);
                run_st = record_submit(0u, &stats.dense_ms, err);
                if (!is_ok(run_st)) break;
            }
        } // end Layer 0..39
        if (!is_ok(run_st)) break;

        // 2d. After Layer 39 on the final macro-chunk: Final HC Collapse + LM Head + Argmax on last token (B - 1)
        if (is_final_chunk) {
            begin_cb(cb_[0]);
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
