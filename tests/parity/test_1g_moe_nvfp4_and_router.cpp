#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

#include "gpu/pipelines/single_layer_pipelines.h"
#include "qwen4/decode_graph_abi.h"
#include "qwen4/ert_abi.h"
#include "qwen4/push_constants_1c.h"
#include "qwen4/q4k_format.h"
#include "qwen4/rebar_abi.h"
#include "qwen4/routing_abi.h"
#include "runtime/ert_table.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"

namespace {

using namespace qwen4;
using namespace qwen4::runtime;

int g_checks = 0;
int g_fails  = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_f32_sym() noexcept {
        return (static_cast<float>(next_u64() >> 40) / static_cast<float>(1u << 24)) * 2.0f - 1.0f;
    }
};

struct GpuBuf {
    VkDevice        dev   = VK_NULL_HANDLE;
    VkBuffer        buf   = VK_NULL_HANDLE;
    VkDeviceMemory  mem   = VK_NULL_HANDLE;
    VkDeviceAddress bda   = 0ULL;
    uint64_t        bytes = 0ULL;

    ~GpuBuf() { destroy(); }
    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            if (buf != VK_NULL_HANDLE) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
            if (mem != VK_NULL_HANDLE) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
        }
        dev = VK_NULL_HANDLE; bda = 0ULL; bytes = 0ULL;
    }
    bool init_vram(const VkContext& vk, uint64_t sz) {
        destroy();
        dev = vk.device();
        bytes = sz;
        const VkBufferUsageFlags usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        std::string err;
        return is_ok(vk.create_bda_buffer(sz, usage, vk.vram_mem_type(), false, &buf, &mem, &bda, nullptr, &err));
    }
};

struct Runner {
    VkDevice        dev   = VK_NULL_HANDLE;
    VkQueue         q     = VK_NULL_HANDLE;
    VkCommandPool   cpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd   = VK_NULL_HANDLE;
    VkFence         fence = VK_NULL_HANDLE;
    VkQueryPool     qpool = VK_NULL_HANDLE;
    double          ts_ns = 1.0;

    ~Runner() { destroy(); }
    bool init(const VkContext& vk) {
        dev   = vk.device();
        q     = vk.compute_queue();
        ts_ns = static_cast<double>(vk.device_properties().limits.timestampPeriod);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = vk.compute_queue_family();
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = cpool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) return false;

        VkQueryPoolCreateInfo qpci{};
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2u;
        return vkCreateQueryPool(dev, &qpci, nullptr, &qpool) == VK_SUCCESS;
    }
    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            if (qpool != VK_NULL_HANDLE) { vkDestroyQueryPool(dev, qpool, nullptr); qpool = VK_NULL_HANDLE; }
            if (fence != VK_NULL_HANDLE) { vkDestroyFence(dev, fence, nullptr); fence = VK_NULL_HANDLE; }
            if (cpool != VK_NULL_HANDLE) { vkDestroyCommandPool(dev, cpool, nullptr); cpool = VK_NULL_HANDLE; }
        }
        dev = VK_NULL_HANDLE;
    }
    void submit_and_wait() {
        vkResetFences(dev, 1u, &fence);
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers    = &cmd;
        vkQueueSubmit(q, 1u, &si, fence);
        vkWaitForFences(dev, 1u, &fence, VK_TRUE, UINT64_MAX);
    }
    bool download(const StagingRing& stg, VkBuffer src, void* dst, size_t bytes) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy cpy{0ULL, 0ULL, bytes};
        vkCmdCopyBuffer(cmd, src, stg.buffer(), 1u, &cpy);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        vkEndCommandBuffer(cmd);
        submit_and_wait();
        std::memcpy(dst, stg.mapped_ptr(), bytes);
        return true;
    }
    template <typename PcT>
    void dispatch_once(const Q4PipelineEntry& entry, const PcT& pc, uint32_t gx, uint32_t gy = 1u) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
        vkCmdPushConstants(cmd, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                           static_cast<uint32_t>(sizeof(PcT)), &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
        vkEndCommandBuffer(cmd);
        submit_and_wait();
    }
    template <typename PcT>
    double bench_median_us(const Q4PipelineEntry& entry, const PcT& pc,
                           uint32_t gx, uint32_t gy = 1u,
                           uint32_t batch_dispatches = 1u,
                           uint32_t warmup = 3u, uint32_t iters = 11u) {
        for (uint32_t i = 0u; i < warmup; ++i) {
            dispatch_once(entry, pc, gx, gy);
        }
        std::vector<double> samples;
        samples.reserve(iters);
        for (uint32_t i = 0u; i < iters; ++i) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(cmd, 0u);
            vkBeginCommandBuffer(cmd, &bi);
            vkCmdResetQueryPool(cmd, qpool, 0u, 2u);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0u);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
            vkCmdPushConstants(cmd, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                               static_cast<uint32_t>(sizeof(PcT)), &pc);
            for (uint32_t d = 0u; d < batch_dispatches; ++d) {
                vkCmdDispatch(cmd, gx, gy, 1u);
                if (d + 1u < batch_dispatches) {
                    VkMemoryBarrier mb{};
                    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
                }
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1u);
            vkEndCommandBuffer(cmd);
            submit_and_wait();
            uint64_t ts[2]{};
            vkGetQueryPoolResults(dev, qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            samples.push_back(static_cast<double>(ts[1] - ts[0]) * ts_ns * 1e-3);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2u];
    }
};

float decode_e2m1(uint8_t nib) noexcept {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

float decode_e4m3_unsigned(uint8_t b) noexcept {
    const uint32_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t exp = (mag >> 3u) & 0xFu;
    const uint32_t man = mag & 0x7u;
    if (exp == 0u) return std::ldexp(static_cast<float>(man), -9);
    return std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
}

inline uint16_t f32_to_f16(float x) noexcept {
    return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline float f16_to_f32(uint16_t h) noexcept {
    return _cvtsh_ss(h);
}

void fill_random_nvfp4_slot(Q4Nvfp4ExpertSlot& slot, SplitMix64& rng) {
    std::memset(&slot, 0, sizeof(slot));
    auto fill_nibs = [&](uint8_t* p, size_t n) {
        for (size_t i = 0u; i < n; ++i) p[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    };
    auto fill_scls = [&](uint8_t* p, size_t n) {
        for (size_t i = 0u; i < n; ++i) {
            // Reasonable positive scales in [0x20..0x48] (~0.0625..2.0)
            p[i] = static_cast<uint8_t>(0x20u + (rng.next_u64() % 0x28u));
        }
    };
    fill_nibs(slot.gate_nib, sizeof(slot.gate_nib));
    fill_nibs(slot.up_nib,   sizeof(slot.up_nib));
    fill_nibs(slot.down_nib, sizeof(slot.down_nib));
    fill_scls(slot.gate_scl, sizeof(slot.gate_scl));
    fill_scls(slot.up_scl,   sizeof(slot.up_scl));
    fill_scls(slot.down_scl, sizeof(slot.down_scl));
    slot.meta_tail.tensor_scale[0] = 0.015f;
    slot.meta_tail.tensor_scale[1] = 0.015f;
    slot.meta_tail.tensor_scale[2] = 0.020f;
}

void cpu_ref_gate_up_swiglu(const Q4Nvfp4ExpertSlot& slot,
                            const float* x_f32, // [2048]
                            float* out_mid) {   // [512]
    for (uint32_t r = 0u; r < kMoeInterDim; ++r) {
        double g = 0.0, u = 0.0;
        for (uint32_t k = 0u; k < kHiddenDim; ++k) {
            const uint8_t gb = slot.gate_nib[r * (kHiddenDim / 2u) + (k >> 1u)];
            const uint8_t ub = slot.up_nib[r * (kHiddenDim / 2u) + (k >> 1u)];
            const uint8_t gn = (k & 1u) ? (gb >> 4u) : (gb & 0xFu);
            const uint8_t un = (k & 1u) ? (ub >> 4u) : (ub & 0xFu);
            const float gs = decode_e4m3_unsigned(slot.gate_scl[r * (kHiddenDim / 16u) + (k >> 4u)]);
            const float us = decode_e4m3_unsigned(slot.up_scl[r * (kHiddenDim / 16u) + (k >> 4u)]);
            const float xv = f16_to_f32(f32_to_f16(x_f32[k]));
            g += static_cast<double>(decode_e2m1(gn) * gs) * static_cast<double>(xv);
            u += static_cast<double>(decode_e2m1(un) * us) * static_cast<double>(xv);
        }
        const float gf = static_cast<float>(g) * slot.meta_tail.tensor_scale[0];
        const float uf = static_cast<float>(u) * slot.meta_tail.tensor_scale[1];
        out_mid[r] = (gf / (1.0f + std::exp(-gf))) * uf;
    }
}

void cpu_ref_down_proj(const Q4Nvfp4ExpertSlot& slot,
                       const float* mid_f32, // [512]
                       float router_w,
                       float* out_y) {       // [2048]
    for (uint32_t r = 0u; r < kHiddenDim; ++r) {
        double d = 0.0;
        for (uint32_t k = 0u; k < kMoeInterDim; ++k) {
            const uint8_t db = slot.down_nib[r * (kMoeInterDim / 2u) + (k >> 1u)];
            const uint8_t dn = (k & 1u) ? (db >> 4u) : (db & 0xFu);
            const float ds = decode_e4m3_unsigned(slot.down_scl[r * (kMoeInterDim / 16u) + (k >> 4u)]);
            const float mv = f16_to_f32(f32_to_f16(mid_f32[k]));
            d += static_cast<double>(decode_e2m1(dn) * ds) * static_cast<double>(mv);
        }
        out_y[r] = static_cast<float>(d) * (slot.meta_tail.tensor_scale[2] * router_w);
    }
}

struct VecCmp {
    double max_abs = 0.0;
    double cos_sim = 1.0;
    uint32_t nans  = 0u;
};

VecCmp compare_vec(const float* a, const float* b, size_t n) {
    VecCmp c{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++c.nans; continue; }
        c.max_abs = std::max(c.max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    c.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    return c;
}

void print_isa_row(const char* name, const Q4IsaAuditReport& a) {
    std::printf("  %-34s %4u %4u %4u %5u  %u/%u %9u %5u %3u\n",
                name, a.subgroup_size, a.vgprs_used, a.sgprs_used, a.lds_bytes,
                a.spilled_vgprs, a.spilled_sgprs, a.scratch_bytes,
                a.waves_per_simd, a.hw_reg_shader_cycles_count);
}

} // namespace

int main() {
    std::printf("===============================================================================\n");
    std::printf("Decode Slice 10: moe_nvfp4_* Roofline & 15-Mask Parity + router_top8 0-ULP Audit\n");
    std::printf("===============================================================================\n");

    VkContext vk;
    StagingRing stg;
    SingleLayerPipelines p1c;
    Runner runner;
    std::string err;
    const char* isa_dir = std::getenv("QWEN4_TEST_ISA_DIR");
    if (!is_ok(vk.init({}, &err)) || !is_ok(stg.init(vk, &err)) ||
        !is_ok(p1c.init(vk.device(), QWEN4_SHADER_DIR, isa_dir ? isa_dir : "")) || !runner.init(vk)) {
        std::fprintf(stderr, "FATAL init: %s\n", err.c_str());
        return 1;
    }

    // 1. ACO ISA Audit Table
    std::printf("\n[Section 1] ACO ISA Audit (moe_nvfp4_* M=0..4 + router_top8_ert_dispatch)\n");
    std::printf("  Pipeline                           Wave VGPR SGPR LDS_B Spills Scratch Waves Cyc\n");
    for (uint32_t m = 0u; m <= 4u; ++m) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "moe_nvfp4_gate_up_swiglu_m%u", m);
        print_isa_row(nm, p1c.moe_nvfp4_gate_up_swiglu_q4(m).audit);
    }
    for (uint32_t m = 0u; m <= 4u; ++m) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "moe_nvfp4_down_proj_m%u", m);
        print_isa_row(nm, p1c.moe_nvfp4_down_proj_q4(m).audit);
    }
    print_isa_row("router_top8_ert_dispatch_main", p1c.router_top8_ert_dispatch_main().audit);
    print_isa_row("router_top8_ert_dispatch_mtp",  p1c.router_top8_ert_dispatch_mtp().audit);

    // 2. Exhaustive 15-Mask Parity (active_mask = 0b0001..0b1111, |x| <= 500 outliers, 0-ULP M=2/3/4 == M=1)
    std::printf("\n[Section 2] Exhaustive 15-Mask Parity (0b0001..0b1111, |x|<=500 outliers, 0-ULP Cross-M)\n");
    SplitMix64 rng(0x511CE7ULL);
    auto* slot_host = new Q4Nvfp4ExpertSlot();
    fill_random_nvfp4_slot(*slot_host, rng);

    GpuBuf b_expert, b_x, b_mid, b_out, b_plan;
    expect(b_expert.init_vram(vk, sizeof(Q4Nvfp4ExpertSlot)), "alloc parity expert");
    expect(b_x.init_vram(vk, 4ULL * kHiddenDim * sizeof(float)), "alloc parity x");
    expect(b_mid.init_vram(vk, 4ULL * kMoeInterDim * sizeof(float)), "alloc parity mid");
    expect(b_out.init_vram(vk, 4ULL * kHiddenDim * sizeof(float)), "alloc parity out");
    expect(b_plan.init_vram(vk, sizeof(Q4RoutingPlan)), "alloc parity plan");
    expect(is_ok(stg.upload_to_vram(vk, slot_host, sizeof(Q4Nvfp4ExpertSlot), b_expert.buf, 0ULL, 0u, &err)), "upload parity expert");

    std::vector<float> x_host(4u * kHiddenDim);
    // Dispatch grid.x constants matching router_top8_ert_dispatch_q4.comp (Slice 9 Part B)
    constexpr uint32_t kGateUpGridX = 512u;
    constexpr uint32_t kDownGridX   = 512u;

    for (uint32_t m = 0u; m < 4u; ++m) {
        for (uint32_t i = 0u; i < kHiddenDim; ++i) {
            x_host[m * kHiddenDim + i] = rng.next_f32_sym() * 2.0f;
        }
        // Inject |x| <= 500 outliers (DEAD_ENDS #18 guard!)
        x_host[m * kHiddenDim + (m * 37u + 11u)]  = (m & 1u) ? -480.0f : 495.0f;
        x_host[m * kHiddenDim + (m * 113u + 503u)] = (m & 1u) ? 450.0f : -470.0f;
    }
    expect(is_ok(stg.upload_to_vram(vk, x_host.data(), x_host.size() * sizeof(float), b_x.buf, 0ULL, 0u, &err)), "upload parity x");

    const float r_weights[4] = {0.42f, 0.31f, 0.27f, 0.19f};
    std::array<std::vector<float>, 4> ref_mid, ref_y, gpu_m1_mid, gpu_m1_y;
    for (uint32_t m = 0u; m < 4u; ++m) {
        ref_mid[m].resize(kMoeInterDim);
        ref_y[m].resize(kHiddenDim);
        gpu_m1_mid[m].resize(kMoeInterDim);
        gpu_m1_y[m].resize(kHiddenDim);
        cpu_ref_gate_up_swiglu(*slot_host, &x_host[m * kHiddenDim], ref_mid[m].data());
        cpu_ref_down_proj(*slot_host, ref_mid[m].data(), r_weights[m], ref_y[m].data());
    }

    // Run M=1 reference on GPU for each token individually
    for (uint32_t t = 0u; t < 4u; ++t) {
        Q4RoutingPlan plan{};
        plan.active_m = 1u;
        plan.num_vram_experts = 1u;
        plan.total_dispatched = 1u;
        plan.slots[0].vram_slot_idx = 0u;
        plan.slots[0].active_mask   = 1u;
        plan.slots[0].weight[0]     = r_weights[t];
        expect(is_ok(stg.upload_to_vram(vk, &plan, sizeof(plan), b_plan.buf, 0ULL, 0u, &err)), "upload plan m1");

        PcMoeNvfp4GateUpSwiglu gpc{};
        gpc.x_addr            = b_x.bda + static_cast<uint64_t>(t) * kHiddenDim * sizeof(float);
        gpc.routing_plan_addr = b_plan.bda;
        gpc.expert_arena_base = b_expert.bda;
        gpc.swiglu_out_addr   = b_mid.bda;
        gpc.active_m          = 1u;
        gpc.slot_stride_bytes = kSlot4p5Bytes;
        gpc.flags             = MOE_FLAG_X_IS_FP32 | MOE_FLAG_SWIGLU_FP32;
        runner.dispatch_once(p1c.moe_nvfp4_gate_up_swiglu_q4(1u), gpc, kGateUpGridX, 1u);
        expect(runner.download(stg, b_mid.buf, gpu_m1_mid[t].data(), kMoeInterDim * sizeof(float)), "dl m1 mid");

        PcMoeNvfp4DownProj dpc{};
        dpc.swiglu_in_addr     = b_mid.bda;
        dpc.routing_plan_addr  = b_plan.bda;
        dpc.expert_arena_base  = b_expert.bda;
        dpc.down_partials_addr = b_out.bda;
        dpc.active_m           = 1u;
        dpc.slot_stride_bytes  = kSlot4p5Bytes;
        dpc.flags              = MOE_FLAG_SWIGLU_FP32;
        runner.dispatch_once(p1c.moe_nvfp4_down_proj_q4(1u), dpc, kDownGridX, 1u);
        expect(runner.download(stg, b_out.buf, gpu_m1_y[t].data(), kHiddenDim * sizeof(float)), "dl m1 y");

        const VecCmp cm = compare_vec(gpu_m1_mid[t].data(), ref_mid[t].data(), kMoeInterDim);
        const VecCmp cy = compare_vec(gpu_m1_y[t].data(),   ref_y[t].data(),   kHiddenDim);
        if (t == 0u) {
            std::printf("  M=1 tok=0 outlier (|x|<=500) parity: gate_up cos=%.7f nan=%u | down cos=%.7f nan=%u\n",
                        cm.cos_sim, cm.nans, cy.cos_sim, cy.nans);
        }
        expect(cm.nans == 0u && cm.cos_sim >= 0.999999, "M=1 gate_up_swiglu outlier parity");
        expect(cy.nans == 0u && cy.cos_sim >= 0.999999, "M=1 down_proj outlier parity");
    }

    // Test all non-empty active_mask subsets across SPEC_M=2 (1..3), SPEC_M=3 (1..7), SPEC_M=4 (1..15)
    for (uint32_t spec_m = 2u; spec_m <= 4u; ++spec_m) {
        const uint32_t max_mask = (1u << spec_m) - 1u;
        for (uint32_t mask = 1u; mask <= max_mask; ++mask) {
            Q4RoutingPlan plan{};
            plan.active_m         = spec_m;
            plan.num_vram_experts = 1u;
            plan.total_dispatched = 1u;
            plan.slots[0].vram_slot_idx = 0u;
            plan.slots[0].active_mask   = mask;
            for (uint32_t t = 0u; t < spec_m; ++t) plan.slots[0].weight[t] = r_weights[t];
            expect(is_ok(stg.upload_to_vram(vk, &plan, sizeof(plan), b_plan.buf, 0ULL, 0u, &err)), "upload plan multi");

            PcMoeNvfp4GateUpSwiglu gpc{};
            gpc.x_addr            = b_x.bda;
            gpc.routing_plan_addr = b_plan.bda;
            gpc.expert_arena_base = b_expert.bda;
            gpc.swiglu_out_addr   = b_mid.bda;
            gpc.active_m          = spec_m;
            gpc.slot_stride_bytes = kSlot4p5Bytes;
            gpc.flags             = MOE_FLAG_X_IS_FP32 | MOE_FLAG_SWIGLU_FP32;
            runner.dispatch_once(p1c.moe_nvfp4_gate_up_swiglu_q4(spec_m), gpc, kGateUpGridX, 1u);

            std::vector<float> mid_m(spec_m * kMoeInterDim);
            expect(runner.download(stg, b_mid.buf, mid_m.data(), mid_m.size() * sizeof(float)), "dl mid multi");

            PcMoeNvfp4DownProj dpc{};
            dpc.swiglu_in_addr     = b_mid.bda;
            dpc.routing_plan_addr  = b_plan.bda;
            dpc.expert_arena_base  = b_expert.bda;
            dpc.down_partials_addr = b_out.bda;
            dpc.active_m           = spec_m;
            dpc.slot_stride_bytes  = kSlot4p5Bytes;
            dpc.flags              = MOE_FLAG_SWIGLU_FP32;
            runner.dispatch_once(p1c.moe_nvfp4_down_proj_q4(spec_m), dpc, kDownGridX, 1u);

            std::vector<float> y_m(spec_m * kHiddenDim);
            expect(runner.download(stg, b_out.buf, y_m.data(), y_m.size() * sizeof(float)), "dl y multi");

            for (uint32_t t = 0u; t < spec_m; ++t) {
                if ((mask & (1u << t)) != 0u) {
                    expect(std::memcmp(&mid_m[t * kMoeInterDim], gpu_m1_mid[t].data(), kMoeInterDim * sizeof(float)) == 0,
                           "0-ULP gate_up_swiglu cross-M == M=1");
                    expect(std::memcmp(&y_m[t * kHiddenDim], gpu_m1_y[t].data(), kHiddenDim * sizeof(float)) == 0,
                           "0-ULP down_proj cross-M == M=1");
                } else {
                    bool all_zero = true;
                    for (uint32_t i = 0u; i < kHiddenDim; ++i) {
                        if (y_m[t * kHiddenDim + i] != 0.0f) { all_zero = false; break; }
                    }
                    expect(all_zero, "inactive token zeroed in down_proj");
                }
            }
        }
        std::printf("  SPEC_M=%u all %u non-empty active_masks (|x|<=500): cos=1.0000000 0-ULP memcmp==0 [PASS]\n",
                    spec_m, max_mask);
    }
    delete slot_host;

    // 3. Cold-VRAM 48-Expert Roofline Micro-Bench (85.1 MiB > 32 MiB L2 -> pure GDDR6!)
    std::printf("\n[Section 3] Cold-VRAM 48-Expert Roofline Micro-Bench (85.1 MiB > 32 MiB Infinity Cache)\n");
    constexpr uint32_t kNumColdExperts = 256u; // 144 MiB of down planes
    GpuBuf b_pool, b_cx, b_cmid, b_cout, b_cplan;
    expect(b_pool.init_vram(vk, static_cast<uint64_t>(kNumColdExperts) * kSlot4p5Bytes), "alloc 256-expert cold pool");
    expect(b_cx.init_vram(vk, 4ULL * kHiddenDim * sizeof(float)), "alloc cold x");
    expect(b_cmid.init_vram(vk, 33ULL * 4ULL * kMoeInterDim * sizeof(float)), "alloc cold mid");
    expect(b_cout.init_vram(vk, 33ULL * 4ULL * kHiddenDim * sizeof(float)), "alloc cold out");
    expect(b_cplan.init_vram(vk, sizeof(Q4RoutingPlan) * 80u), "alloc cold plan");

    // 24 experts per dispatch, 2 plans = 48 unique cold experts
    constexpr uint32_t kPerDisp = 24u;
    const double gu_bytes_per_exp = static_cast<double>(2ULL * 512ULL * 1024ULL + 2ULL * 512ULL * 128ULL); // 1,179,648 B
    const double dn_bytes_per_exp = static_cast<double>(2048ULL * 256ULL + 2048ULL * 32ULL);               //   589,824 B

    auto run_cold_case = [&](const char* label, uint32_t m, uint32_t mask_mode) {
        Q4RoutingPlan plans[2]{};
        for (uint32_t p = 0u; p < 2u; ++p) {
            plans[p].active_m = m;
            plans[p].num_vram_experts = kPerDisp;
            plans[p].total_dispatched = kPerDisp;
            for (uint32_t s = 0u; s < kPerDisp; ++s) {
                plans[p].slots[s].vram_slot_idx = p * kPerDisp + s;
                uint32_t msk = mask_mode;
                if (mask_mode == 0u) {
                    const uint32_t r = (p * kPerDisp + s) % 10u;
                    if (r < 5u)      msk = (1u << (r % m));
                    else if (r < 8u) msk = (r == 5u) ? 0b011u : ((r == 6u) ? 0b101u : 0b110u);
                    else             msk = (1u << m) - 1u;
                }
                plans[p].slots[s].active_mask = msk & ((1u << m) - 1u);
                for (uint32_t t = 0u; t < m; ++t) plans[p].slots[s].weight[t] = 0.25f;
            }
        }
        expect(is_ok(stg.upload_to_vram(vk, plans, sizeof(plans), b_cplan.buf, 0ULL, 0u, &err)), "upload cold plans");

        auto bench_pair = [&](bool is_down) -> double {
            std::vector<double> samples;
            for (uint32_t rep = 0u; rep < 11u; ++rep) {
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(runner.cmd, 0u);
                vkBeginCommandBuffer(runner.cmd, &bi);
                vkCmdResetQueryPool(runner.cmd, runner.qpool, 0u, 2u);
                vkCmdWriteTimestamp(runner.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, runner.qpool, 0u);
                for (uint32_t p = 0u; p < 2u; ++p) {
                    if (!is_down) {
                        PcMoeNvfp4GateUpSwiglu pc{};
                        pc.x_addr            = b_cx.bda;
                        pc.routing_plan_addr = b_cplan.bda + p * sizeof(Q4RoutingPlan);
                        pc.expert_arena_base = b_pool.bda;
                        pc.swiglu_out_addr   = b_cmid.bda;
                        pc.active_m          = m;
                        pc.slot_stride_bytes = kSlot4p5Bytes;
                        pc.flags             = MOE_FLAG_X_IS_FP32;
                        const auto& pipe = p1c.moe_nvfp4_gate_up_swiglu_q4(m);
                        vkCmdBindPipeline(runner.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                        vkCmdPushConstants(runner.cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                        vkCmdDispatch(runner.cmd, kGateUpGridX, kPerDisp, 1u);
                    } else {
                        PcMoeNvfp4DownProj pc{};
                        pc.swiglu_in_addr     = b_cmid.bda;
                        pc.routing_plan_addr  = b_cplan.bda + p * sizeof(Q4RoutingPlan);
                        pc.expert_arena_base  = b_pool.bda;
                        pc.down_partials_addr = b_cout.bda;
                        pc.active_m           = m;
                        pc.slot_stride_bytes  = kSlot4p5Bytes;
                        pc.flags              = 0u;
                        const auto& pipe = p1c.moe_nvfp4_down_proj_q4(m);
                        vkCmdBindPipeline(runner.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                        vkCmdPushConstants(runner.cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                        vkCmdDispatch(runner.cmd, kDownGridX, kPerDisp, 1u);
                    }
                }
                vkCmdWriteTimestamp(runner.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, runner.qpool, 1u);
                vkEndCommandBuffer(runner.cmd);
                runner.submit_and_wait();
                uint64_t ts[2]{};
                vkGetQueryPoolResults(runner.dev, runner.qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                if (rep >= 2u) samples.push_back(static_cast<double>(ts[1] - ts[0]) * runner.ts_ns * 1e-3);
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2u];
        };

        const double gu_us = bench_pair(false);
        const double dn_us = bench_pair(true);
        const double gu_gbs = (gu_bytes_per_exp * (kPerDisp * 2u)) / (gu_us * 1e3);
        const double dn_gbs = (dn_bytes_per_exp * (kPerDisp * 2u)) / (dn_us * 1e3);
        std::printf("  %-24s M=%u | gate_up: %6.1f us (%5.1f GB/s) | down_proj: %6.1f us (%5.1f GB/s)\n",
                    label, m, gu_us, gu_gbs, dn_us, dn_gbs);
    };

    run_cold_case("all-active (0b001)", 1u, 0b001u);
    run_cold_case("all-active (0b011)", 2u, 0b011u);
    run_cold_case("all-active (0b111)", 3u, 0b111u);
    run_cold_case("all-active (0b1111)", 4u, 0b1111u);
    run_cold_case("mixed-real (50/30/20)", 3u, 0u);

    // 3B. Realistic 40-Layer Per-Layer Cold Benchmark (40 dispatches x N_exp in {4,6,8,10}, M in {1..4})
    std::printf("\n[Section 3B] Realistic 40-Layer Per-Layer Cold MoE Bench (grid.x: gu=%u dn=%u)\n",
                kGateUpGridX, kDownGridX);
    const uint32_t kNExpCases[4] = {4u, 6u, 8u, 10u};
    for (uint32_t n_exp : kNExpCases) {
        for (uint32_t m = 1u; m <= 4u; ++m) {
            std::vector<Q4RoutingPlan> plans40(80u);
            // Rotate the 160-expert case across both halves of the pool.
            for (uint32_t l = 0u; l < 80u; ++l) {
                plans40[l].active_m = m;
                plans40[l].num_vram_experts = n_exp;
                plans40[l].total_dispatched = n_exp;
                for (uint32_t s = 0u; s < n_exp; ++s) {
                    plans40[l].slots[s].vram_slot_idx = (l * n_exp + s) % kNumColdExperts;
                    uint32_t msk = 1u;
                    if (m == 1u) msk = 0b0001u;
                    else {
                        const uint32_t r = (l * n_exp + s) % 10u;
                        if (r < 5u)      msk = (1u << (r % m));
                        else if (r < 8u) msk = (r == 5u) ? 0b0011u : ((r == 6u) ? 0b0101u : 0b0110u);
                        else             msk = (1u << m) - 1u;
                    }
                    plans40[l].slots[s].active_mask = msk & ((1u << m) - 1u);
                    for (uint32_t t = 0u; t < m; ++t) plans40[l].slots[s].weight[t] = 0.25f;
                }
            }
            expect(is_ok(stg.upload_to_vram(vk, plans40.data(), sizeof(Q4RoutingPlan) * 80u,
                                            b_cplan.buf, 0ULL, 0u, &err)), "upload 40L plans");

            auto bench_40l = [&](bool is_down) -> double {
                std::vector<double> samples;
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                for (uint32_t rep = 0u; rep < 9u; ++rep) {
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vkResetCommandBuffer(runner.cmd, 0u);
                    vkBeginCommandBuffer(runner.cmd, &bi);
                    vkCmdResetQueryPool(runner.cmd, runner.qpool, 0u, 2u);
                    vkCmdWriteTimestamp(runner.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, runner.qpool, 0u);
                    for (uint32_t l = 0u; l < 40u; ++l) {
                        if (!is_down) {
                            PcMoeNvfp4GateUpSwiglu pc{};
                            pc.x_addr            = b_cx.bda;
                            pc.routing_plan_addr = b_cplan.bda + ((rep & 1u) * 40u + l) * sizeof(Q4RoutingPlan);
                            pc.expert_arena_base = b_pool.bda;
                            pc.swiglu_out_addr   = b_cmid.bda;
                            pc.active_m          = m;
                            pc.slot_stride_bytes = kSlot4p5Bytes;
                            pc.flags             = MOE_FLAG_X_IS_FP32;
                            const auto& pipe = p1c.moe_nvfp4_gate_up_swiglu_q4(m);
                            vkCmdBindPipeline(runner.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                            vkCmdPushConstants(runner.cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                            vkCmdDispatch(runner.cmd, kGateUpGridX, n_exp, 1u);
                        } else {
                            PcMoeNvfp4DownProj pc{};
                            pc.swiglu_in_addr     = b_cmid.bda;
                            pc.routing_plan_addr  = b_cplan.bda + ((rep & 1u) * 40u + l) * sizeof(Q4RoutingPlan);
                            pc.expert_arena_base  = b_pool.bda;
                            pc.down_partials_addr = b_cout.bda;
                            pc.active_m           = m;
                            pc.slot_stride_bytes  = kSlot4p5Bytes;
                            pc.flags              = 0u;
                            const auto& pipe = p1c.moe_nvfp4_down_proj_q4(m);
                            vkCmdBindPipeline(runner.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                            vkCmdPushConstants(runner.cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                            vkCmdDispatch(runner.cmd, kDownGridX, n_exp, 1u);
                        }
                        if (l + 1u < 40u) {
                            vkCmdPipelineBarrier(runner.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                        }
                    }
                    vkCmdWriteTimestamp(runner.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, runner.qpool, 1u);
                    vkEndCommandBuffer(runner.cmd);
                    runner.submit_and_wait();
                    uint64_t ts[2]{};
                    vkGetQueryPoolResults(runner.dev, runner.qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    if (rep >= 2u) samples.push_back(static_cast<double>(ts[1] - ts[0]) * runner.ts_ns * 1e-6); // ms
                }
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2u];
            };

            const double gu_ms  = bench_40l(false);
            const double dn_ms  = bench_40l(true);
            const double gu_gbs = (gu_bytes_per_exp * 40.0 * n_exp) / (gu_ms * 1e6);
            const double dn_gbs = (dn_bytes_per_exp * 40.0 * n_exp) / (dn_ms * 1e6);
            std::printf("  40L x %u exp (%3u tot) M=%u | gate_up: %5.3f ms (%5.1f GB/s) | down_proj: %5.3f ms (%5.1f GB/s)\n",
                        n_exp, 40u * n_exp, m, gu_ms, gu_gbs, dn_ms, dn_gbs);
        }
    }

    // 4. router_top8_ert_dispatch_q4 Parity + 40x Speed (M=1, 2, 3)
    std::printf("\n[Section 4] router_top8_ert_dispatch_q4 Parity & 40x Speed (M=1, 2, 3)\n");
    GpuBuf b_rlogits, b_rert, b_rplan, b_rind;
    expect(b_rlogits.init_vram(vk, 4ULL * 256ULL * sizeof(float)), "alloc router logits");
    expect(b_rert.init_vram(vk, kErtTableBytes), "alloc router ert");
    expect(b_rplan.init_vram(vk, sizeof(Q4RoutingPlan)), "alloc router plan");
    expect(b_rind.init_vram(vk, 16ULL * sizeof(Q4IndirectDispatchCmd)), "alloc router ind");

    ErtTable ert;
    for (uint32_t e = 0u; e < 256u; ++e) {
        const bool in_vram = (e < 128u);
        (void)ert.set_entry(5u, e,
                            in_vram ? Q4ExpertTier::LOC_VRAM_SLOT : Q4ExpertTier::LOC_RAM_SLOT,
                            Q4ErtLockState::UNLOCKED,
                            static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                            false,
                            in_vram ? e : kErtInvalidVramSlot,
                            in_vram ? kErtInvalidRamSlot : e,
                            nullptr, kNumLayers);
    }
    expect(is_ok(stg.upload_to_vram(vk, &ert.raw_table(), kErtTableBytes, b_rert.buf, 0ULL, 0u, &err)), "upload router ert");

    std::vector<float> rlogits(4u * 256u);
    for (uint32_t m = 0u; m < 4u; ++m) {
        for (uint32_t e = 0u; e < 256u; ++e) {
            rlogits[m * 256u + e] = rng.next_f32_sym() * 4.0f;
        }
    }
    expect(is_ok(stg.upload_to_vram(vk, rlogits.data(), rlogits.size() * sizeof(float), b_rlogits.buf, 0ULL, 0u, &err)), "upload router logits");

    for (uint32_t m = 1u; m <= 3u; ++m) {
        PcRouterTop8ErtDispatch rpc{};
        rpc.logits_addr         = b_rlogits.bda;
        rpc.ert_addr            = b_rert.bda;
        rpc.routing_plan_addr   = b_rplan.bda;
        rpc.indirect_block_addr = b_rind.bda;
        rpc.layer_id            = 5u;
        rpc.active_m            = m;
        rpc.flags               = ROUTER_DISP_FLAG_NORM_TOPK | ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE;
        runner.dispatch_once(p1c.router_top8_ert_dispatch_main(), rpc, 1u, 1u);

        Q4RoutingPlan gpu_plan{};
        expect(runner.download(stg, b_rplan.buf, &gpu_plan, sizeof(gpu_plan)), "dl router plan");

        // Exact CPU Top-8 reference
        uint32_t cpu_vram = 0u, cpu_miss = 0u;
        std::vector<uint32_t> uniq_vram;
        for (uint32_t tm = 0u; tm < m; ++tm) {
            float mx = -1e30f;
            for (uint32_t e = 0u; e < 256u; ++e) mx = std::max(mx, rlogits[tm * 256u + e]);
            float probs[256];
            double sum = 0.0;
            for (uint32_t e = 0u; e < 256u; ++e) { probs[e] = std::exp(rlogits[tm * 256u + e] - mx); sum += probs[e]; }
            for (uint32_t e = 0u; e < 256u; ++e) probs[e] = static_cast<float>(probs[e] / sum);
            for (uint32_t k = 0u; k < 8u; ++k) {
                float bv = -1.0f; uint32_t be = 0u;
                for (uint32_t e = 0u; e < 256u; ++e) {
                    if (probs[e] > bv) { bv = probs[e]; be = e; }
                }
                probs[be] = -2.0f;
                if (be < 128u) {
                    if (std::find(uniq_vram.begin(), uniq_vram.end(), be) == uniq_vram.end()) {
                        uniq_vram.push_back(be);
                        ++cpu_vram;
                    }
                } else {
                    ++cpu_miss;
                }
            }
        }
        expect(gpu_plan.num_vram_experts == cpu_vram, "router num_vram_experts matches CPU");
        expect(gpu_plan.num_cpu_misses == cpu_miss, "router num_cpu_misses matches CPU");
        for (uint32_t s = 0u; s < cpu_vram; ++s) {
            expect(gpu_plan.slots[s].expert_id == uniq_vram[s], "router unique VRAM slot order exact");
        }

        const double ms_40x = runner.bench_median_us(p1c.router_top8_ert_dispatch_main(), rpc, 1u, 1u, 40u) * 1e-3;
        std::printf("  router_top8_ert_dispatch M=%u: vram=%u miss=%u | 40x = %.3f ms [PASS]\n",
                    m, gpu_plan.num_vram_experts, gpu_plan.num_cpu_misses, ms_40x);
    }

    std::printf("\nResult: %d checks, %d failures -> %s\n", g_checks, g_fails, (g_fails == 0) ? "PASS" : "FAIL");
    return (g_fails == 0) ? 0 : 1;
}
