#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "gpu/pipelines/single_layer_pipelines.h"
#include "parity_common.hpp"
#include "qwen4/ert_abi.h"
#include "qwen4/isa_audit_abi.h"
#include "qwen4/push_constants_1c.h"
#include "qwen4/q4k_format.h"
#include "qwen4/routing_abi.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"

using namespace qwen4;
using namespace qwen4::parity;
using namespace qwen4::runtime;

namespace {

// ============================================================================
// GPU Buffer RAII Wrapper
// ============================================================================

struct GpuBuf {
    VkDevice        dev   = VK_NULL_HANDLE;
    VkBuffer        buf   = VK_NULL_HANDLE;
    VkDeviceMemory  mem   = VK_NULL_HANDLE;
    VkDeviceAddress bda   = 0;
    uint64_t        bytes = 0;

    GpuBuf() = default;
    ~GpuBuf() { destroy(); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;

    bool init_vram(const VkContext& vk, uint64_t size_bytes, std::string* err = nullptr) {
        destroy();
        dev   = vk.device();
        bytes = size_bytes;
        const VkBufferUsageFlags usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        const Q4Status st = vk.create_bda_buffer(
            size_bytes, usage, vk.vram_mem_type(), false, &buf, &mem, &bda, nullptr, err);
        return is_ok(st);
    }

    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            if (buf != VK_NULL_HANDLE) {
                vkDestroyBuffer(dev, buf, nullptr);
                buf = VK_NULL_HANDLE;
            }
            if (mem != VK_NULL_HANDLE) {
                vkFreeMemory(dev, mem, nullptr);
                mem = VK_NULL_HANDLE;
            }
        }
        bda   = 0;
        bytes = 0;
    }
};

// ============================================================================
// Lightweight Vulkan Compute Runner + Timestamp Query Helper
// ============================================================================

struct GpuRunner {
    VkDevice        dev    = VK_NULL_HANDLE;
    VkQueue         queue  = VK_NULL_HANDLE;
    VkCommandPool   pool   = VK_NULL_HANDLE;
    VkCommandBuffer cmd    = VK_NULL_HANDLE;
    VkFence         fence  = VK_NULL_HANDLE;
    VkQueryPool     qpool  = VK_NULL_HANDLE;
    double          ts_ns  = 1.0;

    bool init(const VkContext& vk) {
        dev   = vk.device();
        queue = vk.compute_queue();
        pool  = vk.command_pool();
        ts_ns = static_cast<double>(vk.device_properties().limits.timestampPeriod);

        VkCommandBufferAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool        = pool;
        ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &ai, &cmd) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) return false;

        VkQueryPoolCreateInfo qci{};
        qci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = 256u;
        if (vkCreateQueryPool(dev, &qci, nullptr, &qpool) != VK_SUCCESS) return false;
        return true;
    }

    ~GpuRunner() {
        if (dev != VK_NULL_HANDLE) {
            if (qpool != VK_NULL_HANDLE) vkDestroyQueryPool(dev, qpool, nullptr);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(dev, fence, nullptr);
            if (cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(dev, pool, 1u, &cmd);
        }
    }

    bool submit_and_wait() {
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers    = &cmd;
        if (vkResetFences(dev, 1u, &fence) != VK_SUCCESS) return false;
        if (vkQueueSubmit(queue, 1u, &si, fence) != VK_SUCCESS) return false;
        return vkWaitForFences(dev, 1u, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool upload(const VkContext& vk, StagingRing& stg, const void* src, uint64_t bytes,
                VkBuffer dst, uint64_t dst_off = 0ULL) {
        uint64_t done = 0ULL;
        const uint64_t chunk_cap = kGttStagingHalfBytes;
        while (done < bytes) {
            const uint64_t chunk = std::min<uint64_t>(bytes - done, chunk_cap);
            if (!is_ok(stg.upload_to_vram(vk, static_cast<const uint8_t*>(src) + done,
                                          static_cast<size_t>(chunk), dst, dst_off + done, 0u))) {
                return false;
            }
            done += chunk;
        }
        return true;
    }

    bool download(const VkContext& vk, StagingRing& stg, VkBuffer src, uint64_t bytes,
                  void* dst, uint64_t src_off = 0ULL) {
        uint64_t done = 0ULL;
        const uint64_t chunk_cap = kGttStagingHalfBytes;
        while (done < bytes) {
            const uint64_t chunk = std::min<uint64_t>(bytes - done, chunk_cap);
            if (!is_ok(vk.copy_buffer_sync(src, src_off + done, stg.buffer(), 0ULL, chunk))) {
                return false;
            }
            std::memcpy(static_cast<uint8_t*>(dst) + done, stg.mapped_ptr(), static_cast<size_t>(chunk));
            done += chunk;
        }
        return true;
    }

    template <typename PcT>
    bool dispatch_once(const Q4PipelineEntry& entry, const PcT& pc, uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkResetCommandBuffer(cmd, 0u) != VK_SUCCESS) return false;
        if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return false;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
        vkCmdPushConstants(cmd, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                           static_cast<uint32_t>(sizeof(PcT)), &pc);
        vkCmdDispatch(cmd, gx, gy, gz);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;
        return submit_and_wait();
    }

    template <typename PcT>
    double bench_median_us(const Q4PipelineEntry& entry, const PcT& pc,
                           uint32_t gx, uint32_t warmup = 5u, uint32_t iters = 65u) {
        for (uint32_t i = 0u; i < warmup; ++i) {
            (void)dispatch_once(entry, pc, gx);
        }
        std::vector<double> samples;
        samples.reserve(iters);
        for (uint32_t i = 0u; i < iters; ++i) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(cmd, 0u);
            vkBeginCommandBuffer(cmd, &bi);
            // Cycle independent matrix planes through a >=128 MiB working set.
            auto sample = pc;
            if constexpr (requires { sample.w_nib_addr; sample.k_dim; sample.n_dim; }) {
                const uint64_t bytes = uint64_t(pc.k_dim) * pc.n_dim;
                const uint64_t offset = bytes * (i % ((160ull << 20) / bytes));
                sample.w_nib_addr += offset;
                sample.w_scl_addr += offset / 16;
                if constexpr (requires { sample.w_k_nib_addr; }) {
                    const uint64_t base = (i % 8u) * 2048ull;
                    sample.w_k_nib_addr += base * 512;
                    sample.w_v_nib_addr += base * 512;
                    sample.w_idx_nib_addr += base * 640;
                    sample.w_k_scl_addr += base * 32;
                    sample.w_v_scl_addr += base * 32;
                    sample.w_idx_scl_addr += base * 40;
                }
                if constexpr (requires { sample.w_z_nib_addr; }) {
                    sample.w_z_nib_addr += offset / 2;
                    sample.w_z_scl_addr += offset / 32;
                }
            }
            vkCmdResetQueryPool(cmd, qpool, 0u, 2u);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0u);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
            vkCmdPushConstants(cmd, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                               static_cast<uint32_t>(sizeof(PcT)), &sample);
            vkCmdDispatch(cmd, gx, 1u, 1u);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1u);
            vkEndCommandBuffer(cmd);
            submit_and_wait();
            uint64_t ts[2]{};
            vkGetQueryPoolResults(dev, qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            const double us = static_cast<double>(ts[1] - ts[0]) * ts_ns * 1e-3;
            samples.push_back(us);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2u];
    }
};

// ============================================================================
// Synthetic Planar Q8_0_BLK32 Generator & Exact FP64/FP32 CPU Reference
// ============================================================================

inline uint16_t f32_to_f16(float x) noexcept {
    return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

inline float f16_to_f32(uint16_t h) noexcept {
    return _cvtsh_ss(h);
}

struct HostQ8Matrix {
    uint32_t              n_dim = 0;
    uint32_t              k_dim = 0;
    std::vector<int8_t>   q8;    // [N, K]
    std::vector<uint16_t> scl;   // [N, K/32] FP16
};

HostQ8Matrix make_random_q8_matrix(uint32_t n_dim, uint32_t k_dim, float stddev, SplitMix64& rng) {
    HostQ8Matrix m{};
    m.n_dim = n_dim;
    m.k_dim = k_dim;
    m.q8.resize(static_cast<size_t>(n_dim) * k_dim);
    m.scl.resize(static_cast<size_t>(n_dim) * (k_dim / 32u));

    const uint32_t num_blk = k_dim / 32u;
    for (uint32_t r = 0u; r < n_dim; ++r) {
        int8_t*   qrow = m.q8.data() + static_cast<size_t>(r) * k_dim;
        uint16_t* srow = m.scl.data() + static_cast<size_t>(r) * num_blk;
        for (uint32_t b = 0u; b < num_blk; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                vals[i] = rng.next_f32_normal(stddev);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const float sc_f = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const uint16_t sc_h = f32_to_f16(sc_f);
            srow[b] = sc_h;
            const float sc_eff = f16_to_f32(sc_h);
            const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                int q = static_cast<int>(std::lrintf(vals[i] * inv_sc));
                q = std::clamp(q, -127, 127);
                qrow[b * 32u + i] = static_cast<int8_t>(q);
            }
        }
    }
    return m;
}

std::vector<float> make_outlier_activations(uint32_t m_count, uint32_t k_dim, SplitMix64& rng) {
    std::vector<float> x(static_cast<size_t>(m_count) * k_dim);
    for (size_t i = 0u; i < x.size(); ++i) {
        float v = rng.next_f32_normal(1.2f);
        // Inject large outliers (|x| up to 500) every 29 elements to test FP16-overflow immunity
        if ((i % 29u) == 0u) {
            const float sign = ((rng.next_u64() & 1ULL) != 0ULL) ? 1.0f : -1.0f;
            const float u01  = 0.5f * (rng.next_f32_signed(1.0f) + 1.0f);
            v = sign * (100.0f + 400.0f * u01);
        }
        x[i] = v;
    }
    return x;
}

float apply_act_cpu(float v, uint32_t act_mode) {
    if (act_mode == DENSE_ACT_SILU) return v / (1.0f + std::exp(-v));
    if (act_mode == DENSE_ACT_SIGMOID) return 1.0f / (1.0f + std::exp(-v));
    return v;
}

void cpu_ref_q8_gemv(const HostQ8Matrix& w,
                     const float* x,
                     uint32_t m_count,
                     float output_scale,
                     uint32_t act_mode,
                     float* y_out,
                     uint32_t y_stride = 0u) {
    const uint32_t stride = (y_stride == 0u) ? w.n_dim : y_stride;
    const uint32_t num_blk = w.k_dim / 32u;
    for (uint32_t m = 0u; m < m_count; ++m) {
        const float* xm = x + static_cast<size_t>(m) * w.k_dim;
        float* ym = y_out + static_cast<size_t>(m) * stride;
        for (uint32_t r = 0u; r < w.n_dim; ++r) {
            const int8_t*   qrow = w.q8.data() + static_cast<size_t>(r) * w.k_dim;
            const uint16_t* srow = w.scl.data() + static_cast<size_t>(r) * num_blk;
            double acc = 0.0;
            for (uint32_t b = 0u; b < num_blk; ++b) {
                double d = 0.0;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    d += static_cast<double>(qrow[b * 32u + i]) * static_cast<double>(xm[b * 32u + i]);
                }
                acc += d * static_cast<double>(f16_to_f32(srow[b]));
            }
            const float val = static_cast<float>(acc) * output_scale;
            ym[r] = apply_act_cpu(val, act_mode);
        }
    }
}

struct ParityMetrics {
    double   max_abs  = 0.0;
    double   max_rel  = 0.0;
    double   cos_sim  = 1.0;
    uint32_t nan_inf  = 0u;
};

ParityMetrics compare_vectors(const float* gpu, const float* ref, size_t n) {
    ParityMetrics pm{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    double ref_rms = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        ref_rms += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    ref_rms = std::sqrt(ref_rms / std::max<size_t>(n, 1u));
    const double rel_floor = std::max(1.0, ref_rms);

    for (size_t i = 0u; i < n; ++i) {
        const double g = static_cast<double>(gpu[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++pm.nan_inf;
            continue;
        }
        const double ad = std::fabs(g - r);
        pm.max_abs = std::max(pm.max_abs, ad);
        pm.max_rel = std::max(pm.max_rel, ad / std::max(std::fabs(r), rel_floor));
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
    }
    pm.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return pm;
}

uint32_t dense_q8_grid_x(uint32_t n_dim, uint32_t k_dim) noexcept {
    if (k_dim == 256u) return (n_dim + 15u) / 16u;
    if (k_dim == 512u) return (n_dim + 7u) / 8u;
    return (n_dim + 3u) / 4u;
}

void check_parity_gate(const char* label, uint32_t m, const ParityMetrics& pm, bool strict_abs = true) {
    std::printf("  %-36s M=%u | max_abs=%.3e  max_rel=%.3e  cos=%.7f  nan=%u\n",
                label, m, pm.max_abs, pm.max_rel, pm.cos_sim, pm.nan_inf);
    Q4_EXPECT_MSG(pm.nan_inf == 0u, "%s M=%u nan_inf=%u", label, m, pm.nan_inf);
    Q4_EXPECT_MSG(pm.cos_sim >= 0.99999, "%s M=%u cos=%.7f < 0.99999", label, m, pm.cos_sim);
    if (strict_abs) {
        Q4_EXPECT_MSG(pm.max_abs <= 2e-4 || pm.max_rel <= 1e-4,
                      "%s M=%u max_abs=%.3e max_rel=%.3e", label, m, pm.max_abs, pm.max_rel);
    } else {
        Q4_EXPECT_MSG(pm.max_rel <= 1e-4,
                      "%s M=%u max_rel=%.3e", label, m, pm.max_rel);
    }
}

} // namespace

int main() {
    std::printf("===============================================================================\n");
    std::printf("Milestone 1G Slice 2: Planar Q8_0_BLK32 Dense GPU Parity, ACO ISA & Roofline\n");
    std::printf("===============================================================================\n");

    VkContext vk{};
    VkContextConfig vk_cfg{};
    vk_cfg.run_startup_selftest = false;
    std::string err;
    if (!is_ok(vk.init(vk_cfg, &err))) {
        std::fprintf(stderr, "FATAL: VkContext::init failed: %s\n", err.c_str());
        return 1;
    }

    StagingRing stg{};
    if (!is_ok(stg.init(vk, &err))) {
        std::fprintf(stderr, "FATAL: StagingRing::init failed: %s\n", err.c_str());
        return 1;
    }

    GpuRunner runner{};
    if (!runner.init(vk)) {
        std::fprintf(stderr, "FATAL: GpuRunner::init failed\n");
        return 1;
    }

    SingleLayerPipelines p1c{};
    if (!is_ok(p1c.init(vk.device(), QWEN4_SHADER_DIR))) {
        std::fprintf(stderr, "FATAL: SingleLayerPipelines::init failed\n");
        return 1;
    }

    // ========================================================================
    // SECTION 1 — ACO ISA Audit (15 new SPEC_M in {1,2,3} Q8 + 2 Router)
    // ========================================================================
    std::printf("\n[Section 1] ACO ISA Audit (15 Q8 SPEC_M={1,2,3} + router_top8_ert_dispatch_{main,mtp})\n");
    std::printf("  %-38s %4s %4s %4s %5s %6s %7s %5s %3s\n",
                "Pipeline", "Wave", "VGPR", "SGPR", "LDS_B", "Spills", "Scratch", "Waves", "Cyc");

    auto audit_entry = [](const Q4PipelineEntry& e, bool is_q8, uint32_t /*spec_m*/) {
        const auto& r = e.audit;
        std::printf("  %-38s %4u %4u %4u %5u %2u/%-3u %7u %5u %3u\n",
                    r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used,
                    r.lds_bytes, r.spilled_vgprs, r.spilled_sgprs,
                    r.scratch_bytes, r.waves_per_simd, r.hw_reg_shader_cycles_count);
        Q4_EXPECT_MSG(r.passed != 0u && r.fail_flags == ISA_FAIL_NONE,
                      "%s ISA audit failed (flags=0x%x)", r.pipeline_name, r.fail_flags);
        Q4_EXPECT_MSG(r.subgroup_size == 32u, "%s subgroup_size=%u", r.pipeline_name, r.subgroup_size);
        Q4_EXPECT_MSG(r.spilled_vgprs == 0u && r.spilled_sgprs == 0u,
                      "%s spills=%u/%u", r.pipeline_name, r.spilled_vgprs, r.spilled_sgprs);
        Q4_EXPECT_MSG(r.scratch_bytes == 0u, "%s scratch=%u", r.pipeline_name, r.scratch_bytes);
        Q4_EXPECT_MSG(r.hw_reg_shader_cycles_count == 0u, "%s cyc=%u", r.pipeline_name, r.hw_reg_shader_cycles_count);
        if (is_q8) {
            const uint32_t lds_cap = (std::strstr(r.pipeline_name, "dense_q8_gemv") != nullptr ||
                                      std::strstr(r.pipeline_name, "hc_wup_combine_q8") != nullptr) ? 1024u : 0u;
            Q4_EXPECT_MSG(r.lds_bytes <= lds_cap, "%s lds=%u > %u", r.pipeline_name, r.lds_bytes, lds_cap);
            Q4_EXPECT_MSG(r.vgprs_used <= 64u, "%s vgpr=%u > 64", r.pipeline_name, r.vgprs_used);
            Q4_EXPECT_MSG(r.waves_per_simd >= 16u, "%s waves=%u < 16", r.pipeline_name, r.waves_per_simd);
        }
    };

    for (uint32_t sm = 1u; sm <= 4u; ++sm) audit_entry(p1c.dense_q8_gemv_spec(sm), true, sm);
    for (uint32_t sm = 0u; sm <= 4u; ++sm) {
        audit_entry(p1c.hc_wup_combine_q8(sm), true, (sm == 4u) ? 4u : 1u);
    }
    for (uint32_t sm = 1u; sm <= 4u; ++sm) audit_entry(p1c.gdn_inproj_q8_spec(sm), true, sm);
    for (uint32_t sm = 1u; sm <= 4u; ++sm) audit_entry(p1c.qsa_qkv_idx_q8_spec(sm), true, sm);
    for (uint32_t sm = 1u; sm <= 3u; ++sm) audit_entry(p1c.shared_expert_q8_gate_up_spec(sm), true, sm);
    for (uint32_t sm = 1u; sm <= 3u; ++sm) audit_entry(p1c.shared_expert_q8_down_spec(sm), true, sm);
    audit_entry(p1c.router_top8_ert_dispatch_main(), false, 0u);
    audit_entry(p1c.router_top8_ert_dispatch_mtp(), false, 0u);

    // ========================================================================
    // SECTION 2 — Exact GPU vs CPU Reference Parity (M in {1, 2, 3}, |x| <= 500)
    // ========================================================================
    std::printf("\n[Section 2] Exact GPU vs CPU Reference Parity (M in {1, 2, 3}, outliers |x| <= 500)\n");
    SplitMix64 rng(0x16520261216ULL);

    // 2.1 dense_q8_gemv across 4 Qwen4 shapes (+ FP16 input check on [2048, 4096])
    struct DenseCase {
        const char* name;
        uint32_t    n_dim;
        uint32_t    k_dim;
        float       out_scale;
        uint32_t    act_mode;
        bool        x_is_f16;
    };
    const DenseCase dense_cases[] = {
        {"dense_q8 [256,8192] SiLU s=0.25",   256u,  8192u, 0.25f, DENSE_ACT_SILU,    false},
        {"dense_q8 [8192,256] Sigmoid K=256", 8192u, 256u,  1.0f,  DENSE_ACT_SIGMOID, false},
        {"dense_q8 [2048,4096] NONE F32",     2048u, 4096u, 1.0f,  DENSE_ACT_NONE,    false},
        {"dense_q8 [2048,4096] NONE F16",     2048u, 4096u, 1.0f,  DENSE_ACT_NONE,    true},
        {"dense_q8 [10240,2048] PLE",         10240u,2048u, 1.0f,  DENSE_ACT_NONE,    false},
    };

    for (const auto& dc : dense_cases) {
        const float w_std = (dc.act_mode == DENSE_ACT_NONE) ? 0.02f : 0.005f;
        HostQ8Matrix w = make_random_q8_matrix(dc.n_dim, dc.k_dim, w_std, rng);
        GpuBuf b_wq, b_ws, b_x, b_y;
        Q4_EXPECT(b_wq.init_vram(vk, w.q8.size()));
        Q4_EXPECT(b_ws.init_vram(vk, w.scl.size() * sizeof(uint16_t)));
        Q4_EXPECT(runner.upload(vk, stg, w.q8.data(), w.q8.size(), b_wq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w.scl.data(), w.scl.size() * sizeof(uint16_t), b_ws.buf));

        for (uint32_t m = 1u; m <= 4u; ++m) {
            std::vector<float> x_f32 = make_outlier_activations(m, dc.k_dim, rng);
            std::vector<uint16_t> x_f16;
            if (dc.x_is_f16) {
                x_f16.resize(x_f32.size());
                for (size_t i = 0u; i < x_f32.size(); ++i) {
                    x_f16[i] = f32_to_f16(x_f32[i]);
                    x_f32[i] = f16_to_f32(x_f16[i]); // exact FP16-rounded input for CPU reference
                }
                Q4_EXPECT(b_x.init_vram(vk, x_f16.size() * sizeof(uint16_t)));
                Q4_EXPECT(runner.upload(vk, stg, x_f16.data(), x_f16.size() * sizeof(uint16_t), b_x.buf));
            } else {
                Q4_EXPECT(b_x.init_vram(vk, x_f32.size() * sizeof(float)));
                Q4_EXPECT(runner.upload(vk, stg, x_f32.data(), x_f32.size() * sizeof(float), b_x.buf));
            }
            const size_t y_elems = static_cast<size_t>(m) * dc.n_dim;
            Q4_EXPECT(b_y.init_vram(vk, y_elems * sizeof(float)));

            PcDenseNvfp4Gemv pc{};
            pc.x_addr       = b_x.bda;
            pc.w_nib_addr   = b_wq.bda;
            pc.w_scl_addr   = b_ws.bda;
            pc.y_addr       = b_y.bda;
            pc.bias_addr    = 0ULL;
            pc.m_count      = m;
            pc.n_dim        = dc.n_dim;
            pc.k_dim        = dc.k_dim;
            pc.tensor_scale = dc.out_scale;
            pc.act_mode     = dc.act_mode;
            const bool use_one_row = (dc.n_dim == 256u && dc.k_dim == 8192u);
            pc.flags        = (dc.x_is_f16 ? DENSE_FLAG_NONE : DENSE_FLAG_X_IS_FP32) |
                              (use_one_row ? DENSE_FLAG_ONE_ROW_PER_WG : 0u);

            const uint32_t gx = use_one_row ? dc.n_dim : dense_q8_grid_x(dc.n_dim, dc.k_dim);
            Q4_EXPECT(runner.dispatch_once(p1c.dense_q8_gemv_spec(m), pc, gx));

            std::vector<float> y_gpu(y_elems), y_ref(y_elems);
            Q4_EXPECT(runner.download(vk, stg, b_y.buf, y_elems * sizeof(float), y_gpu.data()));
            if (dc.n_dim == 10240u && dc.k_dim == 2048u) {
                // Reproduce the two production PLE dispatches into a fresh buffer.
                GpuBuf split;
                Q4_EXPECT(split.init_vram(vk, y_elems * sizeof(float)));
                auto part = pc;
                part.flags |= DENSE_FLAG_PLE_STRIDE_10240;
                part.y_addr = split.bda;
                part.n_dim = 8192u;
                Q4_EXPECT(runner.dispatch_once(p1c.dense_q8_gemv_spec(m), part,
                                               dense_q8_grid_x(part.n_dim, part.k_dim)));
                part.y_addr += 8192ULL * sizeof(float);
                part.w_nib_addr += 8192ULL * dc.k_dim;
                part.w_scl_addr += 8192ULL * (dc.k_dim / 32u) * sizeof(uint16_t);
                part.n_dim = 2048u;
                Q4_EXPECT(runner.dispatch_once(p1c.dense_q8_gemv_spec(m), part,
                                               dense_q8_grid_x(part.n_dim, part.k_dim)));
                std::vector<float> actual(y_elems);
                Q4_EXPECT(runner.download(vk, stg, split.buf, y_elems*sizeof(float), actual.data()));
                Q4_EXPECT_MSG(std::memcmp(actual.data(), y_gpu.data(), y_elems*sizeof(float)) == 0,
                              "Engram split key/value differs M=%u", m);
            }
            if (m > 1u) {
                auto single = pc;
                single.m_count = 1u;
                std::vector<float> one(dc.n_dim);
                for (uint32_t t = 0; t < m; ++t) {
                    single.x_addr = b_x.bda + t * dc.k_dim * (dc.x_is_f16 ? 2u : 4u);
                    Q4_EXPECT(runner.dispatch_once(p1c.dense_q8_gemv_spec(1), single, gx));
                    Q4_EXPECT(runner.download(vk, stg, b_y.buf, dc.n_dim * sizeof(float), one.data()));
                    Q4_EXPECT_MSG(std::memcmp(y_gpu.data() + t * dc.n_dim, one.data(),
                                              dc.n_dim * sizeof(float)) == 0, "%s M=%u t=%u", dc.name, m, t);
                }
            }
            cpu_ref_q8_gemv(w, x_f32.data(), m, dc.out_scale, dc.act_mode, y_ref.data());
            check_parity_gate(dc.name, m, compare_vectors(y_gpu.data(), y_ref.data(), y_elems));

            // Slice 6 Part C: verify DENSE_FLAG_X_STRIDE_PAD64 (4096 -> 4160 float stride) is bit-identical to unpadded
            if ((use_one_row || dc.k_dim == 4096u) && !dc.x_is_f16) {
                const uint32_t pad_stride = dc.k_dim + 64u;
                std::vector<float> x_pad(static_cast<size_t>(m) * pad_stride, -999.0f);
                for (uint32_t tm = 0u; tm < m; ++tm) {
                    std::memcpy(x_pad.data() + static_cast<size_t>(tm) * pad_stride,
                                x_f32.data() + static_cast<size_t>(tm) * dc.k_dim,
                                dc.k_dim * sizeof(float));
                }
                GpuBuf b_xpad, b_ypad;
                Q4_EXPECT(b_xpad.init_vram(vk, x_pad.size() * sizeof(float)));
                Q4_EXPECT(b_ypad.init_vram(vk, y_elems * sizeof(float)));
                Q4_EXPECT(runner.upload(vk, stg, x_pad.data(), x_pad.size() * sizeof(float), b_xpad.buf));
                PcDenseNvfp4Gemv pc_pad = pc;
                pc_pad.x_addr = b_xpad.bda;
                pc_pad.y_addr = b_ypad.bda;
                pc_pad.flags |= DENSE_FLAG_X_STRIDE_PAD64;
                Q4_EXPECT(runner.dispatch_once(p1c.dense_q8_gemv_spec(m), pc_pad, gx));
                std::vector<float> y_pad(y_elems);
                Q4_EXPECT(runner.download(vk, stg, b_ypad.buf, y_elems * sizeof(float), y_pad.data()));
                Q4_EXPECT(std::memcmp(y_gpu.data(), y_pad.data(), y_elems * sizeof(float)) == 0);
                check_parity_gate("dense_q8 [2048,4096] PAD64 F32", m,
                                  compare_vectors(y_pad.data(), y_ref.data(), y_elems));
            }
        }
    }

    // 2.1b hc_wup_combine_q8: Fused W_up [8192, 256] + Sigmoid + 4-Stream Combine (MIRROR_TO_REBAR OFF & ON)
    {
        HostQ8Matrix w_up = make_random_q8_matrix(8192u, 256u, 0.03f, rng);
        GpuBuf b_wq, b_ws;
        Q4_EXPECT(b_wq.init_vram(vk, w_up.q8.size()));
        Q4_EXPECT(b_ws.init_vram(vk, w_up.scl.size() * sizeof(uint16_t)));
        Q4_EXPECT(runner.upload(vk, stg, w_up.q8.data(), w_up.q8.size(), b_wq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_up.scl.data(), w_up.scl.size() * sizeof(uint16_t), b_ws.buf));

        for (int mirror_mode = 0; mirror_mode < 2; ++mirror_mode) {
            const bool mirror_on = (mirror_mode == 1);
            for (uint32_t m = 1u; m <= 4u; ++m) {
                std::vector<float> z256   = make_outlier_activations(m, 256u, rng);
                std::vector<float> h_norm = make_outlier_activations(m, 4u * 2048u, rng);
                // Keep z256 moderate so sigmoid isn't 100% saturated to 0/1
                for (float& v : z256) v *= 0.02f;
                for (float& v : h_norm) v *= 0.02f;

                GpuBuf b_z, b_hn, b_out, b_mir;
                Q4_EXPECT(b_z.init_vram(vk, z256.size() * sizeof(float)));
                Q4_EXPECT(b_hn.init_vram(vk, h_norm.size() * sizeof(float)));
                Q4_EXPECT(b_out.init_vram(vk, static_cast<size_t>(m) * 2048u * sizeof(float)));
                Q4_EXPECT(b_mir.init_vram(vk, static_cast<size_t>(m) * 2048u * sizeof(float)));
                Q4_EXPECT(runner.upload(vk, stg, z256.data(), z256.size() * sizeof(float), b_z.buf));
                Q4_EXPECT(runner.upload(vk, stg, h_norm.data(), h_norm.size() * sizeof(float), b_hn.buf));

                PcHcWupCombineNvfp4 pc{};
                pc.z256_addr         = b_z.bda;
                pc.w_nib_addr        = b_wq.bda;
                pc.w_scl_addr        = b_ws.bda;
                pc.h_norm_addr       = b_hn.bda;
                pc.mixed_out_addr    = b_out.bda;
                pc.rebar_mirror_addr = mirror_on ? b_mir.bda : 0ULL;
                pc.active_m          = m;
                pc.k_dim             = 256u;
                pc.hidden_dim        = 2048u;
                pc.tensor_scale      = 1.0f;
                pc.flags             = mirror_on ? HC_WUP_COMBINE_FLAG_MIRROR_TO_REBAR : HC_WUP_COMBINE_FLAG_NONE;

                Q4_EXPECT(runner.dispatch_once(p1c.hc_wup_combine_q8(m), pc, 2048u / 4u));

                std::vector<float> out_g(m * 2048u), mir_g(m * 2048u), wup_ref(m * 8192u), out_r(m * 2048u);
                Q4_EXPECT(runner.download(vk, stg, b_out.buf, out_g.size() * sizeof(float), out_g.data()));
                if (mirror_on) {
                    Q4_EXPECT(runner.download(vk, stg, b_mir.buf, mir_g.size() * sizeof(float), mir_g.data()));
                    Q4_EXPECT_MSG(std::memcmp(out_g.data(), mir_g.data(), out_g.size() * sizeof(float)) == 0,
                                  "hc_wup_combine_q8 M=%u MIRROR_TO_REBAR mismatch!", m);
                }

                // The GPU has a padded pitch. The CPU mirror must remain contiguous.
                std::vector<float> hn_pad(m * 8256u, -999.f), mixed_pad(m * 2112u);
                for (uint32_t t = 0; t < m; ++t)
                    std::copy_n(h_norm.data() + t * 8192u, 8192u, hn_pad.data() + t * 8256u);
                GpuBuf hn, mixed;
                Q4_EXPECT(hn.init_vram(vk, hn_pad.size() * sizeof(float)));
                Q4_EXPECT(mixed.init_vram(vk, mixed_pad.size() * sizeof(float)));
                Q4_EXPECT(runner.upload(vk, stg, hn_pad.data(), hn_pad.size() * sizeof(float), hn.buf));
                pc.h_norm_addr = hn.bda;
                pc.mixed_out_addr = mixed.bda;
                pc.flags |= 1u << 30;
                Q4_EXPECT(runner.dispatch_once(p1c.hc_wup_combine_q8(m), pc, 512u));
                Q4_EXPECT(runner.download(vk, stg, mixed.buf, mixed_pad.size() * sizeof(float), mixed_pad.data()));
                for (uint32_t t = 0; t < m; ++t)
                    Q4_EXPECT(std::memcmp(out_g.data() + t * 2048u, mixed_pad.data() + t * 2112u,
                                          2048u * sizeof(float)) == 0);
                if (mirror_on) {
                    Q4_EXPECT(runner.download(vk, stg, b_mir.buf, mir_g.size() * sizeof(float), mir_g.data()));
                    Q4_EXPECT(std::memcmp(out_g.data(), mir_g.data(), out_g.size() * sizeof(float)) == 0);
                }
                cpu_ref_q8_gemv(w_up, z256.data(), m, 1.0f, DENSE_ACT_SIGMOID, wup_ref.data());
                for (uint32_t mi = 0u; mi < m; ++mi) {
                    for (uint32_t d = 0u; d < 2048u; ++d) {
                        double c = 0.0;
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            c += static_cast<double>(wup_ref[mi * 8192u + s * 2048u + d]) *
                                 static_cast<double>(h_norm[mi * 8192u + s * 2048u + d]);
                        }
                        out_r[mi * 2048u + d] = static_cast<float>(c * 0.25);
                    }
                }
                const ParityMetrics pm = compare_vectors(out_g.data(), out_r.data(), out_g.size());
                const char* tag = mirror_on ? "hc_wup_combine_q8 (MIRROR=ON)" : "hc_wup_combine_q8 (MIRROR=OFF)";
                std::printf("  %-34s M=%u | max_abs=%.3e max_rel=%.3e cos=%.7f nan=%u\n",
                            tag, m, pm.max_abs, pm.max_rel, pm.cos_sim, pm.nan_inf);
                Q4_EXPECT_MSG(pm.nan_inf == 0u, "%s M=%u had NaNs", tag, m);
                Q4_EXPECT_MSG(pm.cos_sim >= 0.999999, "%s M=%u cos=%.7f < 0.999999", tag, m, pm.cos_sim);
                Q4_EXPECT_MSG(pm.max_abs <= 1e-5, "%s M=%u max_abs=%.3e > 1e-5", tag, m, pm.max_abs);
            }
        }
    }

    // 2.2 gdn_inproj_q8: fused QKV[8192,2048] + Z[4096,2048] + FP16 BA[64,2048]
    {
        HostQ8Matrix w_qkv = make_random_q8_matrix(8192u, 2048u, 0.02f, rng);
        HostQ8Matrix w_z   = make_random_q8_matrix(4096u, 2048u, 0.02f, rng);
        std::vector<uint16_t> w_ba(64u * 2048u);
        for (uint16_t& h : w_ba) h = f32_to_f16(rng.next_f32_normal(0.02f));

        GpuBuf b_qkv_q, b_qkv_s, b_z_q, b_z_s, b_ba_w;
        Q4_EXPECT(b_qkv_q.init_vram(vk, w_qkv.q8.size()));
        Q4_EXPECT(b_qkv_s.init_vram(vk, w_qkv.scl.size() * sizeof(uint16_t)));
        Q4_EXPECT(b_z_q.init_vram(vk, w_z.q8.size()));
        Q4_EXPECT(b_z_s.init_vram(vk, w_z.scl.size() * sizeof(uint16_t)));
        Q4_EXPECT(b_ba_w.init_vram(vk, w_ba.size() * sizeof(uint16_t)));
        Q4_EXPECT(runner.upload(vk, stg, w_qkv.q8.data(), w_qkv.q8.size(), b_qkv_q.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_qkv.scl.data(), w_qkv.scl.size() * sizeof(uint16_t), b_qkv_s.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_z.q8.data(), w_z.q8.size(), b_z_q.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_z.scl.data(), w_z.scl.size() * sizeof(uint16_t), b_z_s.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_ba.data(), w_ba.size() * sizeof(uint16_t), b_ba_w.buf));

        for (uint32_t m = 1u; m <= 4u; ++m) {
            std::vector<float> x = make_outlier_activations(m, 2048u, rng);
            GpuBuf b_x, b_out_qkv, b_out_z, b_out_ba;
            Q4_EXPECT(b_x.init_vram(vk, m * 2112u * sizeof(float)));
            Q4_EXPECT(b_out_qkv.init_vram(vk, static_cast<size_t>(m) * 8192u * sizeof(float)));
            Q4_EXPECT(b_out_z.init_vram(vk, static_cast<size_t>(m) * 4096u * sizeof(float)));
            Q4_EXPECT(b_out_ba.init_vram(vk, static_cast<size_t>(m) * 64u * sizeof(float)));
            std::vector<float> padded(m * 2112u, -999.f);
            for (uint32_t t = 0; t < m; ++t)
                std::copy_n(x.data() + t * 2048u, 2048u, padded.data() + t * 2112u);
            Q4_EXPECT(runner.upload(vk, stg, padded.data(), padded.size() * sizeof(float), b_x.buf));

            PcGdnInprojNvfp4 pc{};
            pc.x_addr         = b_x.bda;
            pc.w_nib_addr     = b_qkv_q.bda;
            pc.w_scl_addr     = b_qkv_s.bda;
            pc.out_addr       = b_out_qkv.bda;
            pc.ba_w_fp16_addr = b_ba_w.bda;
            pc.ba_out_addr    = b_out_ba.bda;
            pc.active_m       = m;
            pc.n_dim          = 8192u;
            pc.k_dim          = 2048u;
            pc.tensor_scale   = 1.0f;
            pc.flags          = (1u << 30) | GDN_INPROJ_FLAG_X_IS_FP32 | GDN_INPROJ_FLAG_SEPARATE_BA_F16 | GDN_INPROJ_FLAG_FUSE_Z;
            pc.w_z_nib_addr   = b_z_q.bda;
            pc.w_z_scl_addr   = b_z_s.bda;
            pc.z_out_addr     = b_out_z.bda;
            pc.z_n_dim        = 4096u;
            pc.tensor_scale_z = 1.0f;

            const uint32_t gx = 3088u;
            Q4_EXPECT(runner.dispatch_once(p1c.gdn_inproj_q8_spec(m), pc, gx));

            std::vector<float> qkv_g(m * 8192u), qkv_r(m * 8192u);
            std::vector<float> z_g(m * 4096u), z_r(m * 4096u);
            std::vector<float> ba_g(m * 64u), ba_r(m * 64u, 0.0f);
            Q4_EXPECT(runner.download(vk, stg, b_out_qkv.buf, qkv_g.size() * sizeof(float), qkv_g.data()));
            Q4_EXPECT(runner.download(vk, stg, b_out_z.buf, z_g.size() * sizeof(float), z_g.data()));
            Q4_EXPECT(runner.download(vk, stg, b_out_ba.buf, ba_g.size() * sizeof(float), ba_g.data()));
            if (m > 1) {
                pc.flags &= ~(1u << 30);
                pc.active_m = 1;
                for (uint32_t t = 0; t < m; ++t) {
                    pc.x_addr = b_x.bda + t * 2112u * sizeof(float);
                    Q4_EXPECT(runner.dispatch_once(p1c.gdn_inproj_q8_spec(1), pc, 3088u));
                    for (auto [buf, ref, len] : {std::tuple{b_out_qkv.buf, qkv_g.data(), 8192u},
                                                std::tuple{b_out_z.buf, z_g.data(), 4096u},
                                                std::tuple{b_out_ba.buf, ba_g.data(), 64u}}) {
                        std::vector<float> one(len);
                        Q4_EXPECT(runner.download(vk, stg, buf, len * sizeof(float), one.data()));
                        Q4_EXPECT_MSG(std::memcmp(one.data(), ref + t * len, len * sizeof(float)) == 0,
                                      "GDN M=%u slot=%u len=%u differs from M=1", m, t, len);
                    }
                }
            }

            cpu_ref_q8_gemv(w_qkv, x.data(), m, 1.0f, DENSE_ACT_NONE, qkv_r.data());
            cpu_ref_q8_gemv(w_z,   x.data(), m, 1.0f, DENSE_ACT_NONE, z_r.data());
            for (uint32_t mi = 0u; mi < m; ++mi) {
                for (uint32_t r = 0u; r < 64u; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < 2048u; ++k) {
                        acc += static_cast<double>(f16_to_f32(w_ba[r * 2048u + k])) *
                               static_cast<double>(x[mi * 2048u + k]);
                    }
                    ba_r[mi * 64u + r] = static_cast<float>(acc);
                }
            }
            check_parity_gate("gdn_inproj_q8 QKV[8192,2048]", m, compare_vectors(qkv_g.data(), qkv_r.data(), qkv_g.size()));
            check_parity_gate("gdn_inproj_q8 Z[4096,2048]",   m, compare_vectors(z_g.data(), z_r.data(), z_g.size()));
            check_parity_gate("gdn_inproj_q8 BA[64,2048] F16",m, compare_vectors(ba_g.data(), ba_r.data(), ba_g.size()));
        }
    }

    // 2.3 qsa_qkv_idx_q8: merged 4-proj (8192 + 512 + 512 + 640, K=2048, planar-M)
    {
        HostQ8Matrix w_q   = make_random_q8_matrix(8192u, 2048u, 0.02f, rng);
        HostQ8Matrix w_k   = make_random_q8_matrix(512u,  2048u, 0.02f, rng);
        HostQ8Matrix w_v   = make_random_q8_matrix(512u,  2048u, 0.02f, rng);
        HostQ8Matrix w_idx = make_random_q8_matrix(640u,  2048u, 0.02f, rng);

        GpuBuf b_qq, b_qs, b_kq, b_ks, b_vq, b_vs, b_iq, b_is;
        Q4_EXPECT(b_qq.init_vram(vk, w_q.q8.size()));   Q4_EXPECT(b_qs.init_vram(vk, w_q.scl.size() * 2u));
        Q4_EXPECT(b_kq.init_vram(vk, w_k.q8.size()));   Q4_EXPECT(b_ks.init_vram(vk, w_k.scl.size() * 2u));
        Q4_EXPECT(b_vq.init_vram(vk, w_v.q8.size()));   Q4_EXPECT(b_vs.init_vram(vk, w_v.scl.size() * 2u));
        Q4_EXPECT(b_iq.init_vram(vk, w_idx.q8.size())); Q4_EXPECT(b_is.init_vram(vk, w_idx.scl.size() * 2u));
        Q4_EXPECT(runner.upload(vk, stg, w_q.q8.data(),   w_q.q8.size(),   b_qq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_q.scl.data(),  w_q.scl.size()*2u, b_qs.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_k.q8.data(),   w_k.q8.size(),   b_kq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_k.scl.data(),  w_k.scl.size()*2u, b_ks.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_v.q8.data(),   w_v.q8.size(),   b_vq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_v.scl.data(),  w_v.scl.size()*2u, b_vs.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_idx.q8.data(), w_idx.q8.size(), b_iq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_idx.scl.data(),w_idx.scl.size()*2u, b_is.buf));

        for (uint32_t m = 1u; m <= 4u; ++m) {
            std::vector<float> x = make_outlier_activations(m, 2048u, rng);
            const size_t total_out = static_cast<size_t>(m) * 9856u;
            GpuBuf b_x, b_out;
            Q4_EXPECT(b_x.init_vram(vk, m * 2112u * sizeof(float)));
            Q4_EXPECT(b_out.init_vram(vk, total_out * sizeof(float)));
            std::vector<float> padded(m * 2112u, -999.f);
            for (uint32_t t = 0; t < m; ++t)
                std::copy_n(x.data() + t * 2048u, 2048u, padded.data() + t * 2112u);
            Q4_EXPECT(runner.upload(vk, stg, padded.data(), padded.size() * sizeof(float), b_x.buf));

            PcQsaQkvIdxNvfp4 pc{};
            pc.x_addr           = b_x.bda;
            pc.w_nib_addr       = b_qq.bda;
            pc.w_scl_addr       = b_qs.bda;
            pc.out_addr         = b_out.bda;
            pc.active_m         = m;
            pc.n_dim            = 9856u;
            pc.k_dim            = 2048u;
            pc.tensor_scale     = 1.0f;
            pc.flags            = (1u << 30) | QSA_QKVIDX_FLAG_X_IS_FP32 | QSA_QKVIDX_FLAG_MERGED_4PROJ;
            pc.w_k_nib_addr     = b_kq.bda;
            pc.w_k_scl_addr     = b_ks.bda;
            pc.w_v_nib_addr     = b_vq.bda;
            pc.w_v_scl_addr     = b_vs.bda;
            pc.w_idx_nib_addr   = b_iq.bda;
            pc.w_idx_scl_addr   = b_is.bda;
            pc.tensor_scale_k   = 1.0f;
            pc.tensor_scale_v   = 1.0f;
            pc.tensor_scale_idx = 1.0f;

            Q4_EXPECT(runner.dispatch_once(p1c.qsa_qkv_idx_q8_spec(m), pc, 2464u));

            std::vector<float> out_g(total_out), out_r(total_out, 0.0f);
            Q4_EXPECT(runner.download(vk, stg, b_out.buf, total_out * sizeof(float), out_g.data()));
            if (m > 1) {
                pc.flags &= ~(1u << 30);
                pc.active_m = 1;
                std::vector<float> one(9856);
                for (uint32_t t = 0; t < m; ++t) {
                    pc.x_addr = b_x.bda + t * 2112u * sizeof(float);
                    Q4_EXPECT(runner.dispatch_once(p1c.qsa_qkv_idx_q8_spec(1), pc, 2464u));
                    Q4_EXPECT(runner.download(vk, stg, b_out.buf, one.size() * sizeof(float), one.data()));
                    uint32_t off = 0;
                    for (uint32_t len : {8192u, 512u, 512u, 640u}) {
                        Q4_EXPECT_MSG(std::memcmp(one.data() + off, out_g.data() + off * m + t * len,
                                                  len * sizeof(float)) == 0,
                                      "QSA M=%u slot=%u off=%u differs from M=1", m, t, off);
                        off += len;
                    }
                }
            }
            cpu_ref_q8_gemv(w_q,   x.data(), m, 1.0f, DENSE_ACT_NONE, out_r.data() + static_cast<size_t>(m) * 0u);
            cpu_ref_q8_gemv(w_k,   x.data(), m, 1.0f, DENSE_ACT_NONE, out_r.data() + static_cast<size_t>(m) * 8192u);
            cpu_ref_q8_gemv(w_v,   x.data(), m, 1.0f, DENSE_ACT_NONE, out_r.data() + static_cast<size_t>(m) * 8704u);
            cpu_ref_q8_gemv(w_idx, x.data(), m, 1.0f, DENSE_ACT_NONE, out_r.data() + static_cast<size_t>(m) * 9216u);
            check_parity_gate("qsa_qkv_idx_q8 MERGED_4PROJ", m, compare_vectors(out_g.data(), out_r.data(), total_out));
        }
    }

    // 2.4 shared_expert_q8_gate_up_swiglu_q4 + shared_expert_q8_down_proj_q4 driven through
    //     real router_top8_ert_dispatch_main (ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE) for BOTH
    //     num_vram > 0 AND num_vram == 0!
    {
        HostQ8Matrix w_gate = make_random_q8_matrix(512u,  2048u, 0.01f, rng);
        HostQ8Matrix w_up   = make_random_q8_matrix(512u,  2048u, 0.01f, rng);
        HostQ8Matrix w_down = make_random_q8_matrix(2048u, 512u,  0.02f, rng);

        GpuBuf b_gq, b_gs, b_uq, b_us, b_dq, b_ds;
        Q4_EXPECT(b_gq.init_vram(vk, w_gate.q8.size())); Q4_EXPECT(b_gs.init_vram(vk, w_gate.scl.size() * 2u));
        Q4_EXPECT(b_uq.init_vram(vk, w_up.q8.size()));   Q4_EXPECT(b_us.init_vram(vk, w_up.scl.size() * 2u));
        Q4_EXPECT(b_dq.init_vram(vk, w_down.q8.size())); Q4_EXPECT(b_ds.init_vram(vk, w_down.scl.size() * 2u));
        Q4_EXPECT(runner.upload(vk, stg, w_gate.q8.data(),  w_gate.q8.size(),  b_gq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_gate.scl.data(), w_gate.scl.size()*2u, b_gs.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_up.q8.data(),    w_up.q8.size(),    b_uq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_up.scl.data(),   w_up.scl.size()*2u, b_us.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_down.q8.data(),  w_down.q8.size(),  b_dq.buf));
        Q4_EXPECT(runner.upload(vk, stg, w_down.scl.data(), w_down.scl.size()*2u, b_ds.buf));

        for (int vram_mode = 0; vram_mode < 2; ++vram_mode) {
            const bool all_in_vram = (vram_mode == 0);
            std::vector<Q4ErtEntry> ert(kTotalRoutedExperts);
            for (uint32_t i = 0u; i < kTotalRoutedExperts; ++i) {
                const uint32_t w0 = all_in_vram
                    ? ert_pack_word0(Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                     static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW), false,
                                     static_cast<uint32_t>(i & 255u), kErtInvalidRamSlot)
                    : ert_pack_word0(Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                     static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3), false,
                                     kErtInvalidVramSlot, static_cast<uint32_t>(i & 255u));
                ert[i] = Q4ErtEntry{w0, 0u};
            }
            GpuBuf b_ert, b_rplan, b_ind, b_logits, b_sgate, b_sw, b_down;
            Q4_EXPECT(b_ert.init_vram(vk, ert.size() * sizeof(Q4ErtEntry)));
            Q4_EXPECT(b_rplan.init_vram(vk, sizeof(Q4RoutingPlan)));
            Q4_EXPECT(b_ind.init_vram(vk, sizeof(Q4IndirectDispatchBlock)));
            Q4_EXPECT(b_sw.init_vram(vk, 33ULL * 4ULL * 512ULL * sizeof(float)));
            Q4_EXPECT(b_down.init_vram(vk, 33ULL * 4ULL * 2048ULL * sizeof(float)));
            Q4_EXPECT(runner.upload(vk, stg, ert.data(), ert.size() * sizeof(Q4ErtEntry), b_ert.buf));

            for (uint32_t m = 1u; m <= 4u; ++m) {
                std::vector<float> logits(m * 256u);
                for (float& v : logits) v = rng.next_f32_normal(1.0f);
                std::vector<float> sgate(m);
                for (float& v : sgate) v = rng.next_f32_normal(0.8f);
                std::vector<float> x = make_outlier_activations(m, 2048u, rng);
                // Keep x modest for shared expert SwiGLU so silu(g)*u stays finite & well-conditioned
                for (float& v : x) v *= 0.05f;

                GpuBuf b_x;
                Q4_EXPECT(b_x.init_vram(vk, x.size() * sizeof(float)));
                Q4_EXPECT(b_logits.init_vram(vk, logits.size() * sizeof(float)));
                Q4_EXPECT(b_sgate.init_vram(vk, sgate.size() * sizeof(float)));
                Q4_EXPECT(runner.upload(vk, stg, x.data(), x.size() * sizeof(float), b_x.buf));
                Q4_EXPECT(runner.upload(vk, stg, logits.data(), logits.size() * sizeof(float), b_logits.buf));
                Q4_EXPECT(runner.upload(vk, stg, sgate.data(), sgate.size() * sizeof(float), b_sgate.buf));

                // 1. router_top8_ert_dispatch_main with ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE
                PcRouterTop8ErtDispatch rd{};
                rd.logits_addr         = b_logits.bda;
                rd.shared_gate_addr    = b_sgate.bda;
                rd.ert_addr            = b_ert.bda;
                rd.routing_plan_addr   = b_rplan.bda;
                rd.indirect_block_addr = b_ind.bda;
                rd.rebar_bda           = 0ULL;
                rd.layer_id            = 0u;
                rd.active_m            = m;
                rd.token_seq           = 1u;
                rd.next_req_seq        = 1u;
                rd.resskip_enabled     = 0u;
                rd.resskip_thresh      = 0.0f;
                rd.flags               = ROUTER_DISP_FLAG_NORM_TOPK | ROUTER_DISP_FLAG_SHARED_EXPERT |
                                         ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE;
                Q4_EXPECT(runner.dispatch_once(p1c.router_top8_ert_dispatch_main(), rd, 1u));

                Q4RoutingPlan plan{};
                Q4IndirectDispatchBlock ind{};
                Q4_EXPECT(runner.download(vk, stg, b_rplan.buf, sizeof(plan), &plan));
                Q4_EXPECT(runner.download(vk, stg, b_ind.buf, sizeof(ind), &ind));

                if (all_in_vram) {
                    Q4_EXPECT_MSG(plan.num_vram_experts > 0u, "expected num_vram > 0");
                } else {
                    Q4_EXPECT_MSG(plan.num_vram_experts == 0u, "expected num_vram == 0, got %u", plan.num_vram_experts);
                }
                Q4_EXPECT_MSG(plan.shared_slot_idx == plan.num_vram_experts,
                              "shared_slot_idx=%u != num_vram=%u", plan.shared_slot_idx, plan.num_vram_experts);
                Q4_EXPECT_MSG(plan.total_dispatched == plan.num_vram_experts + 1u,
                              "total_dispatched=%u != num_vram+1", plan.total_dispatched);
                Q4_EXPECT_MSG(ind.cmds[0].y == plan.num_vram_experts && ind.cmds[1].y == plan.num_vram_experts,
                              "indirect cmds.y=(%u,%u) != num_vram=%u", ind.cmds[0].y, ind.cmds[1].y, plan.num_vram_experts);

                // 2. shared_expert_q8_gate_up_swiglu_q4 (FP32 SwiGLU for exact verification)
                PcSharedExpertQ8GateUpSwiglu gu{};
                gu.x_addr            = b_x.bda;
                gu.routing_plan_addr = b_rplan.bda;
                gu.w_gate_q8_addr    = b_gq.bda;
                gu.w_gate_scl_addr   = b_gs.bda;
                gu.w_up_q8_addr      = b_uq.bda;
                gu.w_up_scl_addr     = b_us.bda;
                gu.swiglu_out_addr   = b_sw.bda;
                gu.active_m          = m;
                gu.flags             = MOE_FLAG_X_IS_FP32 | MOE_FLAG_SWIGLU_FP32;
                Q4_EXPECT(runner.dispatch_once(p1c.shared_expert_q8_gate_up_spec(m), gu, 128u));

                // 3. shared_expert_q8_down_proj_q4
                PcSharedExpertQ8DownProj dp{};
                dp.swiglu_in_addr     = b_sw.bda;
                dp.routing_plan_addr  = b_rplan.bda;
                dp.w_down_q8_addr     = b_dq.bda;
                dp.w_down_scl_addr    = b_ds.bda;
                dp.down_partials_addr = b_down.bda;
                dp.active_m           = m;
                dp.flags              = MOE_FLAG_SWIGLU_FP32;
                Q4_EXPECT(runner.dispatch_once(p1c.shared_expert_q8_down_spec(m), dp, 256u));

                const uint32_t sidx = plan.shared_slot_idx;
                std::vector<float> down_g(m * 2048u);
                Q4_EXPECT(runner.download(vk, stg, b_down.buf, down_g.size() * sizeof(float), down_g.data(),
                                          static_cast<uint64_t>(sidx) * m * 2048ULL * sizeof(float)));

                // CPU reference: silu(W_gate @ x) * (W_up @ x) -> sigmoid(sgate[m]) * (W_down @ sw)
                std::vector<float> g_ref(m * 512u), u_ref(m * 512u), sw_ref(m * 512u), down_r(m * 2048u);
                cpu_ref_q8_gemv(w_gate, x.data(), m, 1.0f, DENSE_ACT_SILU, g_ref.data());
                cpu_ref_q8_gemv(w_up,   x.data(), m, 1.0f, DENSE_ACT_NONE, u_ref.data());
                for (size_t i = 0u; i < sw_ref.size(); ++i) sw_ref[i] = g_ref[i] * u_ref[i];
                cpu_ref_q8_gemv(w_down, sw_ref.data(), m, 1.0f, DENSE_ACT_NONE, down_r.data());
                for (uint32_t mi = 0u; mi < m; ++mi) {
                    const float sw = 1.0f / (1.0f + std::exp(-sgate[mi]));
                    for (uint32_t d = 0u; d < 2048u; ++d) down_r[mi * 2048u + d] *= sw;
                }

                const char* tag = all_in_vram ? "shared_q8 (num_vram>0)" : "shared_q8 (num_vram==0)";
                check_parity_gate(tag, m, compare_vectors(down_g.data(), down_r.data(), down_g.size()));
            }
        }
    }

    // ========================================================================
    // SECTION 3 — Live RX 7600 GDDR6 Roofline Micro-Bench (M in {1, 2, 3})
    // ========================================================================
    std::printf("\n[Section 3] Live RX 7600 GDDR6 Roofline Micro-Bench (M in {1, 2, 3})\n");
    std::printf("  %-34s %3s %9s %9s %9s %6s\n",
                "Shader / Shape", "M", "Bytes_MiB", "Time_us", "BW_GB/s", "Calls");

    // Pre-allocate reusable benchmark buffers (largest: 12288 * 2048 = 24 MiB Q8)
    GpuBuf b_bw_q, b_bw_s, b_bw_q2, b_bw_s2, b_bw_q3, b_bw_s3, b_bw_q4, b_bw_s4;
    GpuBuf b_bw_ba, b_bw_x, b_bw_y, b_bw_y2, b_bw_y3, b_bw_rp;
    Q4_EXPECT(b_bw_q.init_vram(vk,  160ULL << 20));
    Q4_EXPECT(b_bw_s.init_vram(vk,  10ULL << 20));
    Q4_EXPECT(b_bw_q2.init_vram(vk, 80ULL << 20));
    Q4_EXPECT(b_bw_s2.init_vram(vk, 5ULL << 20));
    Q4_EXPECT(b_bw_q3.init_vram(vk, 8ULL * 512ULL   * 2048ULL));
    Q4_EXPECT(b_bw_s3.init_vram(vk, 8ULL * 512ULL   * 64ULL * 2ULL));
    Q4_EXPECT(b_bw_q4.init_vram(vk, 8ULL * 640ULL   * 2048ULL));
    Q4_EXPECT(b_bw_s4.init_vram(vk, 8ULL * 640ULL   * 64ULL * 2ULL));
    Q4_EXPECT(b_bw_ba.init_vram(vk, 64ULL    * 2048ULL * 2ULL));
    Q4_EXPECT(b_bw_x.init_vram(vk,  4ULL     * 8256ULL * sizeof(float)));
    Q4_EXPECT(b_bw_y.init_vram(vk,  33ULL    * 4ULL * 9856ULL * sizeof(float)));
    Q4_EXPECT(b_bw_y2.init_vram(vk, 4ULL     * 4096ULL * sizeof(float)));
    Q4_EXPECT(b_bw_y3.init_vram(vk, 4ULL     * 64ULL * sizeof(float)));
    Q4_EXPECT(b_bw_rp.init_vram(vk, sizeof(Q4RoutingPlan)));
    {
        Q4RoutingPlan rp{};
        rp.num_vram_experts = 0u;
        rp.shared_slot_idx  = 0u;
        rp.total_dispatched = 1u;
        rp.slots[0].active_mask = 0xFu;
        rp.slots[0].weight[0] = rp.slots[0].weight[1] = rp.slots[0].weight[2] = rp.slots[0].weight[3] = 0.5f;
        Q4_EXPECT(runner.upload(vk, stg, &rp, sizeof(rp), b_bw_rp.buf));
    }

    auto q8_bytes = [](uint64_t n, uint64_t k) -> double {
        return static_cast<double>(n * k + n * (k / 32ULL) * 2ULL);
    };

    double proj_q8_ms[5]{};
    for (uint32_t m = 1u; m <= 4u; ++m) {
        auto report_bench = [&](const char* name, double bytes, double us, uint32_t calls_per_step) {
            const double gbs = (us > 0.0) ? (bytes / (us * 1e3)) : 0.0;
            std::printf("  %-34s %3u %9.2f %9.1f %9.1f %5ux\n",
                        name, m, bytes / (1024.0 * 1024.0), us, gbs, calls_per_step);
            proj_q8_ms[m] += (us * static_cast<double>(calls_per_step)) * 1e-3;
        };

        // 1. dense_q8 [2048, 4096] (GDN out_proj 30x + QSA o_proj 10x = 40x)
        {
            PcDenseNvfp4Gemv pc{};
            pc.x_addr = b_bw_x.bda; pc.w_nib_addr = b_bw_q.bda; pc.w_scl_addr = b_bw_s.bda;
            pc.y_addr = b_bw_y.bda; pc.m_count = m; pc.n_dim = 2048u; pc.k_dim = 4096u;
            pc.tensor_scale = 1.0f; pc.act_mode = DENSE_ACT_NONE; pc.flags = DENSE_FLAG_X_IS_FP32;
            const double us = runner.bench_median_us(p1c.dense_q8_gemv_spec(m), pc, dense_q8_grid_x(2048u, 4096u));
            report_bench("dense_q8 [2048,4096] out_proj", q8_bytes(2048, 4096), us, 40u);
        }
        // 1b. dense_q8 [2048, 4096] with DENSE_FLAG_X_STRIDE_PAD64 (stride=4160 floats, breaks L0 set aliasing!)
        {
            PcDenseNvfp4Gemv pc{};
            pc.x_addr = b_bw_x.bda; pc.w_nib_addr = b_bw_q.bda; pc.w_scl_addr = b_bw_s.bda;
            pc.y_addr = b_bw_y.bda; pc.m_count = m; pc.n_dim = 2048u; pc.k_dim = 4096u;
            pc.tensor_scale = 1.0f; pc.act_mode = DENSE_ACT_NONE;
            pc.flags = DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_X_STRIDE_PAD64;
            const double us = runner.bench_median_us(p1c.dense_q8_gemv_spec(m), pc, dense_q8_grid_x(2048u, 4096u));
            const double gbs = (us > 0.0) ? (q8_bytes(2048, 4096) / (us * 1e3)) : 0.0;
            std::printf("  %-34s %3u %9.2f %9.1f %9.1f %5ux\n",
                        "dense_q8 [2048,4096] pad64_L0", m, q8_bytes(2048, 4096) / (1024.0 * 1024.0), us, gbs, 30u);
        }
        // 2. dense_q8 [256, 8192] (HC W_down = 81x, 4-wave split-K ONE_ROW_PER_WG)
        {
            PcDenseNvfp4Gemv pc{};
            pc.x_addr = b_bw_x.bda; pc.w_nib_addr = b_bw_q.bda; pc.w_scl_addr = b_bw_s.bda;
            pc.y_addr = b_bw_y.bda; pc.m_count = m; pc.n_dim = 256u; pc.k_dim = 8192u;
            pc.tensor_scale = 0.25f; pc.act_mode = DENSE_ACT_SILU;
            pc.flags = DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_ONE_ROW_PER_WG;
            const double us = runner.bench_median_us(p1c.dense_q8_gemv_spec(m), pc, 256u);
            report_bench("dense_q8 [256,8192] HC W_down", q8_bytes(256, 8192), us, 81u);
            pc.flags |= uint32_t(DENSE_FLAG_X_STRIDE_PAD64);
            const double padded = runner.bench_median_us(p1c.dense_q8_gemv_spec(m), pc, 256u);
            report_bench("dense_q8 [256,8192] HC W_down" " pad", q8_bytes(256, 8192), padded, 0u);
        }
        // 3. hc_wup_combine_q8 [8192, 256] fused W_up + Sigmoid + Combine (81x)
        {
            PcHcWupCombineNvfp4 pc{};
            pc.z256_addr = b_bw_x.bda; pc.w_nib_addr = b_bw_q.bda; pc.w_scl_addr = b_bw_s.bda;
            pc.h_norm_addr = b_bw_y.bda; pc.mixed_out_addr = b_bw_y2.bda; pc.rebar_mirror_addr = 0ULL;
            pc.active_m = m; pc.k_dim = 256u; pc.hidden_dim = 2048u;
            pc.tensor_scale = 1.0f; pc.flags = HC_WUP_COMBINE_FLAG_NONE;
            const double us = runner.bench_median_us(p1c.hc_wup_combine_q8(m), pc, 2048u / 4u);
            report_bench("hc_wup_combine_q8 [8192,256]", q8_bytes(8192, 256), us, 81u);
        }
        // 4. gdn_inproj_q8 (30x)
        {
            PcGdnInprojNvfp4 pc{};
            pc.x_addr = b_bw_x.bda; pc.w_nib_addr = b_bw_q.bda; pc.w_scl_addr = b_bw_s.bda;
            pc.out_addr = b_bw_y.bda; pc.ba_w_fp16_addr = b_bw_ba.bda; pc.ba_out_addr = b_bw_y3.bda;
            pc.active_m = m; pc.n_dim = 8192u; pc.k_dim = 2048u; pc.tensor_scale = 1.0f;
            pc.flags = GDN_INPROJ_FLAG_X_IS_FP32 | GDN_INPROJ_FLAG_SEPARATE_BA_F16 | GDN_INPROJ_FLAG_FUSE_Z;
            pc.w_z_nib_addr = b_bw_q2.bda; pc.w_z_scl_addr = b_bw_s2.bda; pc.z_out_addr = b_bw_y2.bda;
            pc.z_n_dim = 4096u; pc.tensor_scale_z = 1.0f;
            const uint32_t gx = 3088u;
            const double us = runner.bench_median_us(p1c.gdn_inproj_q8_spec(m), pc, gx);
            report_bench("gdn_inproj_q8 [12288,2048]+BA", q8_bytes(12288, 2048) + 64.0 * 2048.0 * 2.0, us, 30u);
            pc.flags |= 1u << 30;
            const double padded = runner.bench_median_us(p1c.gdn_inproj_q8_spec(m), pc, gx);
            report_bench("gdn_inproj_q8 [12288,2048]+BA" " pad", q8_bytes(12288, 2048) + 64.0 * 2048.0 * 2.0, padded, 0u);
        }
        // 5. qsa_qkv_idx_q8 (10x)
        {
            PcQsaQkvIdxNvfp4 pc{};
            pc.x_addr = b_bw_x.bda; pc.w_nib_addr = b_bw_q.bda; pc.w_scl_addr = b_bw_s.bda;
            pc.out_addr = b_bw_y.bda; pc.active_m = m; pc.n_dim = 9856u; pc.k_dim = 2048u;
            pc.tensor_scale = 1.0f; pc.flags = QSA_QKVIDX_FLAG_X_IS_FP32 | QSA_QKVIDX_FLAG_MERGED_4PROJ;
            pc.w_k_nib_addr = b_bw_q2.bda; pc.w_k_scl_addr = b_bw_s2.bda;
            pc.w_v_nib_addr = b_bw_q3.bda; pc.w_v_scl_addr = b_bw_s3.bda;
            pc.w_idx_nib_addr = b_bw_q4.bda; pc.w_idx_scl_addr = b_bw_s4.bda;
            pc.tensor_scale_k = pc.tensor_scale_v = pc.tensor_scale_idx = 1.0f;
            const double us = runner.bench_median_us(p1c.qsa_qkv_idx_q8_spec(m), pc, 2464u);
            report_bench("qsa_qkv_idx_q8 [9856,2048]", q8_bytes(9856, 2048), us, 10u);
            pc.flags |= 1u << 30;
            const double padded = runner.bench_median_us(p1c.qsa_qkv_idx_q8_spec(m), pc, 2464u);
            report_bench("qsa_qkv_idx_q8 [9856,2048]" " pad", q8_bytes(9856, 2048), padded, 0u);
        }
        // 6. shared_expert_q8_gate_up_swiglu_q4 (40x)
        {
            PcSharedExpertQ8GateUpSwiglu pc{};
            pc.x_addr = b_bw_x.bda; pc.routing_plan_addr = b_bw_rp.bda;
            pc.w_gate_q8_addr = b_bw_q.bda; pc.w_gate_scl_addr = b_bw_s.bda;
            pc.w_up_q8_addr = b_bw_q2.bda; pc.w_up_scl_addr = b_bw_s2.bda;
            pc.swiglu_out_addr = b_bw_y.bda; pc.active_m = m; pc.flags = MOE_FLAG_X_IS_FP32;
            const double us = runner.bench_median_us(p1c.shared_expert_q8_gate_up_spec(m), pc, 128u);
            report_bench("shared_q8_gate_up [2x512,2048]", q8_bytes(1024, 2048), us, 40u);
        }
        // 7. shared_expert_q8_down_proj_q4 (40x)
        {
            PcSharedExpertQ8DownProj pc{};
            pc.swiglu_in_addr = b_bw_y.bda; pc.routing_plan_addr = b_bw_rp.bda;
            pc.w_down_q8_addr = b_bw_q.bda; pc.w_down_scl_addr = b_bw_s.bda;
            pc.down_partials_addr = b_bw_y2.bda; pc.active_m = m; pc.flags = MOE_FLAG_NONE;
            const double us = runner.bench_median_us(p1c.shared_expert_q8_down_spec(m), pc, 256u);
            report_bench("shared_q8_down [2048,512]", q8_bytes(2048, 512), us, 40u);
        }
    }

    // Total 40-layer Full Dense8 weight bytes vs NVFP4:
    // Full Dense8 = 1,720 MiB vs NVFP4 = 900 MiB (delta = +820 MiB -> ~+3.4 ms @ 240 GB/s)
    std::printf("\n  [Projection] 40-layer Full Dense8 GPU compute subtotal:\n");
    for (uint32_t m = 1u; m <= 4u; ++m) {
        // NVFP4 dense subtotal is ~0.53x of Q8 bytes at similar GDDR6 roofline
        const double est_nvfp4_ms = proj_q8_ms[m] * (900.0 / 1720.0);
        const double delta_ms     = proj_q8_ms[m] - est_nvfp4_ms;
        std::printf("    M=%u: Full Dense8 subtotal = %.2f ms  (est. NVFP4 = %.2f ms, delta_pure_gpu_ms = +%.2f ms)\n",
                    m, proj_q8_ms[m], est_nvfp4_ms, delta_ms);
    }

    std::printf("\n===============================================================================\n");
    std::printf("Result: %d checks, %d failures -> %s\n",
                g_checks, g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    std::printf("===============================================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
