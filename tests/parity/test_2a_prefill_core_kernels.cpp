#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "gpu/pipelines/pipeline_compiler.h"
#include "gpu/pipelines/prefill_pipelines.h"
#include "qwen4/isa_audit_abi.h"
#include "qwen4/push_constants_2a.h"
#include "runtime/vk_context.h"
#include "runtime/prefill_stream.h"

using namespace qwen4;
using namespace qwen4::runtime;

namespace {

// ---------------- FP16 / E2M1 / E4M3FN / Q3 CPU Helpers ----------------

uint16_t f32_to_f16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1u)) & 1u) half++;
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x00001000u) half++;
    return static_cast<uint16_t>(sign | half);
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x03FFu;
    uint32_t       x    = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            x = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x03FFu;
            x = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, 4);
    return f;
}

constexpr float kE2m1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
constexpr float kQ3Lut[4] = {0.0f, 0.25f, 0.5625f, 1.0f};

float e4m3fn_u8_to_f32(uint8_t b) noexcept {
    const uint8_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t e = (mag >> 3) & 0xFu;
    const uint32_t m = mag & 0x7u;
    if (e == 0u) return std::ldexp(static_cast<float>(m), -9);
    return std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
}

uint8_t f32_to_e4m3fn_u8(float v) noexcept {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint8_t b = 0u; b <= 0x7Eu; ++b) {
        const float err = std::fabs(e4m3fn_u8_to_f32(b) - v);
        if (err < best_err) { best_err = err; best = b; }
    }
    return best;
}

uint8_t quant_e2m1(float v) noexcept {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t mag = 0u;
    float best = std::fabs(a - kE2m1Lut[0]);
    for (uint8_t i = 1u; i < 8u; ++i) {
        const float d = std::fabs(a - kE2m1Lut[i]);
        if (d < best) { best = d; mag = i; }
    }
    return static_cast<uint8_t>(sign | mag);
}

float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
float silu_f32(float x) noexcept { return x * sigmoid_f32(x); }

// ---------------- RAII GPU Buffer & Runner ----------------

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

    bool init_vram(const VkContext& vk, uint64_t size_bytes) {
        destroy();
        dev   = vk.device();
        bytes = size_bytes;
        const VkBufferUsageFlags usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        std::string err;
        const Q4Status st = vk.create_bda_buffer(
            size_bytes, usage, vk.vram_mem_type(), false, &buf, &mem, &bda, nullptr, &err, true);
        if (!is_ok(st)) {
            std::fprintf(stderr, "init_vram(%.1f MiB) failed: %s\n",
                         static_cast<double>(size_bytes) / (1024.0 * 1024.0), err.c_str());
            return false;
        }
        return true;
    }

    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            if (buf != VK_NULL_HANDLE) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
            if (mem != VK_NULL_HANDLE) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
        }
        bda = 0; bytes = 0;
    }
};

struct GpuRunner {
    const VkContext* vk    = nullptr;
    VkDevice         dev   = VK_NULL_HANDLE;
    VkQueue          queue = VK_NULL_HANDLE;
    VkCommandPool    pool  = VK_NULL_HANDLE;
    VkCommandBuffer  cmd   = VK_NULL_HANDLE;
    VkFence          fence = VK_NULL_HANDLE;
    VkQueryPool      qpool = VK_NULL_HANDLE;
    double           ts_ns = 1.0;

    // Reusable 32 MiB host staging buffer
    VkBuffer         stg_buf  = VK_NULL_HANDLE;
    VkDeviceMemory   stg_mem  = VK_NULL_HANDLE;
    void*            stg_map  = nullptr;
    uint64_t         stg_size = 0;

    ~GpuRunner() { destroy(); }

    bool init(const VkContext& ctx, uint64_t staging_bytes = 32ull * 1024ull * 1024ull) {
        vk    = &ctx;
        dev   = ctx.device();
        queue = ctx.compute_queue();
        pool  = ctx.command_pool();
        ts_ns = static_cast<double>(ctx.device_properties().limits.timestampPeriod);

        VkCommandBufferAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool        = pool;
        ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &ai, &cmd) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) return false;

        VkQueryPoolCreateInfo qpci{};
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2u;
        if (vkCreateQueryPool(dev, &qpci, nullptr, &qpool) != VK_SUCCESS) return false;

        stg_size = staging_bytes;
        VkDeviceAddress dummy = 0;
        std::string err;
        const Q4Status st = ctx.create_bda_buffer(
            stg_size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            ctx.gtt_staging_mem_type(),
            true,
            &stg_buf,
            &stg_mem,
            &dummy,
            &stg_map,
            &err, true);
        return is_ok(st);
    }

    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            if (stg_map != nullptr && stg_mem != VK_NULL_HANDLE) {
                vkUnmapMemory(dev, stg_mem);
                stg_map = nullptr;
            }
            if (stg_buf != VK_NULL_HANDLE) { vkDestroyBuffer(dev, stg_buf, nullptr); stg_buf = VK_NULL_HANDLE; }
            if (stg_mem != VK_NULL_HANDLE) { vkFreeMemory(dev, stg_mem, nullptr); stg_mem = VK_NULL_HANDLE; }
            if (qpool != VK_NULL_HANDLE) { vkDestroyQueryPool(dev, qpool, nullptr); qpool = VK_NULL_HANDLE; }
            if (fence != VK_NULL_HANDLE) { vkDestroyFence(dev, fence, nullptr); fence = VK_NULL_HANDLE; }
            if (cmd != VK_NULL_HANDLE) { vkFreeCommandBuffers(dev, pool, 1u, &cmd); cmd = VK_NULL_HANDLE; }
        }
        dev = VK_NULL_HANDLE;
    }

    bool submit_wait() {
        vkResetFences(dev, 1u, &fence);
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers    = &cmd;
        if (vkQueueSubmit(queue, 1u, &si, fence) != VK_SUCCESS) return false;
        return vkWaitForFences(dev, 1u, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool h2d(const GpuBuf& dst, const void* src, uint64_t bytes, uint64_t dst_off = 0u) {
        const auto* p = static_cast<const uint8_t*>(src);
        uint64_t done = 0u;
        while (done < bytes) {
            const uint64_t chunk = std::min(bytes - done, stg_size);
            std::memcpy(stg_map, p + done, static_cast<size_t>(chunk));
            vkResetCommandBuffer(cmd, 0u);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(cmd, &bi);
            VkBufferCopy cp{0u, dst_off + done, chunk};
            vkCmdCopyBuffer(cmd, stg_buf, dst.buf, 1u, &cp);
            vkEndCommandBuffer(cmd);
            if (!submit_wait()) return false;
            done += chunk;
        }
        return true;
    }

    bool d2h(const GpuBuf& src, void* dst, uint64_t bytes, uint64_t src_off = 0u) {
        auto* p = static_cast<uint8_t*>(dst);
        uint64_t done = 0u;
        while (done < bytes) {
            const uint64_t chunk = std::min(bytes - done, stg_size);
            vkResetCommandBuffer(cmd, 0u);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(cmd, &bi);
            VkBufferCopy cp{src_off + done, 0u, chunk};
            vkCmdCopyBuffer(cmd, src.buf, stg_buf, 1u, &cp);
            vkEndCommandBuffer(cmd);
            if (!submit_wait()) return false;
            std::memcpy(p + done, stg_map, static_cast<size_t>(chunk));
            done += chunk;
        }
        return true;
    }

    template <typename PcT>
    bool dispatch_once(const Q4PipelineEntry& pe, const PcT& pc, uint32_t gx, uint32_t gy, uint32_t gz) {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pe.pipeline);
        vkCmdPushConstants(cmd, pe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PcT), &pc);
        vkCmdDispatch(cmd, gx, gy, gz);
        vkEndCommandBuffer(cmd);
        return submit_wait();
    }

    template <typename RecordFn>
    double time_recorded_us(int warmup, int iters, RecordFn&& fn) {
        for (int w = 0; w < warmup; ++w) {
            vkResetCommandBuffer(cmd, 0u);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(cmd, &bi);
            fn(cmd, 0);
            vkEndCommandBuffer(cmd);
            submit_wait();
        }
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdResetQueryPool(cmd, qpool, 0u, 2u);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0u);
        for (int it = 0; it < iters; ++it) {
            fn(cmd, it);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1u);
        vkEndCommandBuffer(cmd);
        submit_wait();
        uint64_t ts[2]{};
        vkGetQueryPoolResults(dev, qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        return static_cast<double>(ts[1] - ts[0]) * ts_ns / (1000.0 * static_cast<double>(iters));
    }
};

struct ParityStats {
    double max_abs  = 0.0;
    double rel_rmse = 0.0;
    double cos_sim  = 0.0;
    size_t nans     = 0u;
};

ParityStats compute_stats(const std::vector<float>& ref, const std::vector<float>& test) {
    ParityStats s{};
    double dot = 0.0, nr = 0.0, nt = 0.0, sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(test[i]) || std::isinf(test[i])) { s.nans++; continue; }
        const double r = ref[i];
        const double t = test[i];
        const double d = std::fabs(t - r);
        s.max_abs = std::max(s.max_abs, d);
        dot += r * t; nr += r * r; nt += t * t; sq += d * d;
    }
    s.rel_rmse = std::sqrt(sq / std::max(nr, 1e-18));
    s.cos_sim  = dot / std::max(std::sqrt(nr * nt), 1e-18);
    return s;
}

size_t count_substring(const std::string& text, const char* sub) {
    size_t cnt = 0u, pos = 0u;
    const size_t len = std::strlen(sub);
    while ((pos = text.find(sub, pos)) != std::string::npos) {
        cnt++;
        pos += len;
    }
    return cnt;
}

std::string read_file_str(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// SPIR-V Nontemporal (0x4) patcher for OpLoad (opcode 61) on physical storage buffer loads (Aligned >= 1)
// Used in Bench B to empirically test whether Mesa RADV ACO emits `slc`/`dlc` on gfx1102!
std::vector<uint32_t> patch_spirv_nontemporal_loads(const std::vector<uint32_t>& words) {
    std::vector<uint32_t> out;
    out.reserve(words.size() + 64u);
    if (words.size() < 5u) return words;
    for (size_t i = 0u; i < 5u; ++i) out.push_back(words[i]);
    size_t i = 5u;
    while (i < words.size()) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0u || i + wc > words.size()) break;
        // OpLoad = 61: [Op|wc, ResultType, ResultId, Pointer, (MemoryAccess), (Align?)]
        if (op == 61u && wc >= 5u) {
            uint32_t ma = words[i + 4u];
            // Only patch PhysicalStorageBuffer loads (Aligned bit 0x2 present with align <= 8, i.e. weight nib/scl loads, NOT X uvec4 align 16!)
            if ((ma & 0x2u) != 0u && wc >= 6u && words[i + 5u] <= 8u) {
                for (size_t k = 0u; k < wc; ++k) {
                    uint32_t w = words[i + k];
                    if (k == 4u) w |= 0x4u; // MemoryAccess::Nontemporal
                    out.push_back(w);
                }
                i += wc;
                continue;
            }
        }
        for (size_t k = 0u; k < wc; ++k) out.push_back(words[i + k]);
        i += wc;
    }
    return out;
}

// Exact sequential CPU reference for GDN conv1d + recurrent DeltaNet + RMSNormGated
void gdn_seq_cpu_ref(uint32_t T,
                     const std::vector<float>& qkv_in,     // [T, 8192]
                     const std::vector<float>& a_in,       // [T, 32]
                     const std::vector<float>& b_in,       // [T, 32]
                     const std::vector<float>& conv_w,     // [8192, 4]
                     const std::vector<float>& a_log,      // [32]
                     const std::vector<float>& dt_bias,    // [32]
                     const std::vector<float>& z_in,       // [T, 32, 128]
                     const std::vector<float>& norm_w,     // [128]
                     const std::vector<float>& st_in,      // [3, 8192]
                     const std::vector<float>& S_in,       // [32, 128, 128] ([H_v, d_v, d_k])
                     bool do_norm,
                     std::vector<float>& st_out,
                     std::vector<float>& S_out,
                     std::vector<float>& O_out) {
    constexpr uint32_t C = 8192u;
    st_out = st_in;
    S_out  = S_in;
    O_out.assign(static_cast<size_t>(T) * 32u * 128u, 0.0f);

    std::vector<float> q_t(2048u), k_t(2048u), v_t(4096u);
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);

    for (uint32_t t = 0u; t < T; ++t) {
        // 1. Depthwise causal conv1d + SiLU
        for (uint32_t ch = 0u; ch < C; ++ch) {
            const float x = qkv_in[static_cast<size_t>(t) * C + ch];
            const float s0 = st_out[0u * C + ch];
            const float s1 = st_out[1u * C + ch];
            const float s2 = st_out[2u * C + ch];
            const float cv = conv_w[ch * 4u + 0u] * s0 + conv_w[ch * 4u + 1u] * s1 +
                             conv_w[ch * 4u + 2u] * s2 + conv_w[ch * 4u + 3u] * x;
            st_out[0u * C + ch] = s1;
            st_out[1u * C + ch] = s2;
            st_out[2u * C + ch] = x;
            const float y = silu_f32(cv);
            if (ch < 2048u) q_t[ch] = y;
            else if (ch < 4096u) k_t[ch - 2048u] = y;
            else v_t[ch - 4096u] = y;
        }
        // 2. L2-norm Q, K + 1/sqrt(128) on Q
        for (uint32_t kh = 0u; kh < 16u; ++kh) {
            double sq_q = 0.0, sq_k = 0.0;
            for (uint32_t d = 0u; d < 128u; ++d) {
                sq_q += static_cast<double>(q_t[kh * 128u + d]) * q_t[kh * 128u + d];
                sq_k += static_cast<double>(k_t[kh * 128u + d]) * k_t[kh * 128u + d];
            }
            const float iq = 1.0f / std::sqrt(static_cast<float>(sq_q) + 1e-6f);
            const float ik = 1.0f / std::sqrt(static_cast<float>(sq_k) + 1e-6f);
            for (uint32_t d = 0u; d < 128u; ++d) {
                q_t[kh * 128u + d] = q_t[kh * 128u + d] * iq * inv_sqrt128;
                k_t[kh * 128u + d] = k_t[kh * 128u + d] * ik;
            }
        }
        // 3. Recurrent DeltaNet step per V-head (2:1 GQA)
        for (uint32_t vh = 0u; vh < 32u; ++vh) {
            const uint32_t kh = vh >> 1u;
            const float apd = a_in[static_cast<size_t>(t) * 32u + vh] + dt_bias[vh];
            const float sp  = (apd <= 20.0f) ? std::log(1.0f + std::exp(apd)) : apd;
            const float g   = -std::exp(a_log[vh]) * sp;
            const float alpha = std::exp(g);
            const float beta  = sigmoid_f32(b_in[static_cast<size_t>(t) * 32u + vh]);

            float o_head[128];
            for (uint32_t dv = 0u; dv < 128u; ++dv) {
                float* srow = &S_out[(static_cast<size_t>(vh) * 128u + dv) * 128u];
                double kv_mem = 0.0;
                for (uint32_t dk = 0u; dk < 128u; ++dk) {
                    srow[dk] *= alpha;
                    kv_mem += static_cast<double>(srow[dk]) * k_t[kh * 128u + dk];
                }
                const float delta = (v_t[vh * 128u + dv] - static_cast<float>(kv_mem)) * beta;
                double q_dot = 0.0;
                for (uint32_t dk = 0u; dk < 128u; ++dk) {
                    srow[dk] += k_t[kh * 128u + dk] * delta;
                    q_dot += static_cast<double>(srow[dk]) * q_t[kh * 128u + dk];
                }
                o_head[dv] = static_cast<float>(q_dot);
            }
            if (do_norm) {
                double sq = 0.0;
                for (uint32_t dv = 0u; dv < 128u; ++dv) sq += static_cast<double>(o_head[dv]) * o_head[dv];
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq) / 128.0f + 1e-6f);
                for (uint32_t dv = 0u; dv < 128u; ++dv) {
                    const float z = z_in[(static_cast<size_t>(t) * 32u + vh) * 128u + dv];
                    o_head[dv] = ((o_head[dv] * inv_rms) * norm_w[dv]) * sigmoid_f32(z);
                }
            }
            std::memcpy(&O_out[(static_cast<size_t>(t) * 32u + vh) * 128u], o_head, 128u * sizeof(float));
        }
    }
}

// Reduced cold stream: three Q8 planes per ring, eight different experts
// per layer. All 28 tokens hit every expert. Unit activations and exact
// power-of-two scales give a CPU oracle for every hidden element.
bool test_ring_wrap(VkContext& vk, PrefillPipelines& pipes, GpuRunner& runner) {
    constexpr unsigned B=28, N=2048, K=512, banks=4, slots=3;
    // Keep SDMA sources disjoint from runner.h2d/d2h staging at offset 0.
    constexpr size_t offset=16u<<20;
    constexpr size_t plane=N*K, stride=plane + plane/16;
    const auto dev = vk.device();
    GpuBuf ring, hidden, mix, activations, inject, logits;
    if (!ring.init_vram(vk, slots*stride) || !hidden.init_vram(vk, B*4*N*4) ||
        !mix.init_vram(vk, B*N*4) || !activations.init_vram(vk, B*K*4) ||
        !inject.init_vram(vk, B*4*4) || !logits.init_vram(vk, N*4)) return false;
    std::vector<float> ones(B*K, 1.f), state(B*4*N), head(N);
    std::vector<float> reference(6*state.size()), final_ref(N);
    if (!runner.h2d(inject, ones.data(), B*4*4) ||
        !runner.h2d(activations, ones.data(), B*K*4)) return false;
    PrefillStream uploads, compute;
    VkSemaphoreTypeCreateInfo type{};
    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &type;
    for (auto* stream : {&uploads, &compute})
        if (vkCreateSemaphore(dev, &sci, nullptr, &stream->sem) != VK_SUCCESS) return false;
    VkCommandBuffer tx[banks]{}, cb[banks]{};
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandBufferCount = banks;
    ai.commandPool = vk.command_pool();
    if (vkAllocateCommandBuffers(dev,&ai,cb) != VK_SUCCESS) return false;
    if (vk.transfer_command_pool()) ai.commandPool = vk.transfer_command_pool();
    if (vkAllocateCommandBuffers(dev,&ai,tx) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    uint64_t done[banks]{};
    auto dispatch = [](VkCommandBuffer cmd, const auto& pipe, const auto& pc, unsigned gx) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd,gx,1,1);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
    };
    for (unsigned pass=0; pass<5; ++pass) {
        std::fill(state.begin(),state.end(),0.f);
        if (!runner.h2d(hidden,state.data(),state.size()*4)) return false;
        float expected = 0;
        for (unsigned layer=0; layer<6; ++layer) {
            for (unsigned base=0; base<8; base+=slots) {
                const auto count = std::min(slots,8-base);
                for (unsigned j=0;j<count;++j) {
                    const unsigned bank=(base+j)%banks;
                    if (uploads.wait(dev,done[bank]) != VK_SUCCESS) return false;
                    auto* data=static_cast<unsigned char*>(runner.stg_map)+offset+bank*stride;
                    const unsigned weight=1+layer*8+base+j;
                    expected += weight;
                    std::memset(data,weight,plane);
                    std::fill_n(reinterpret_cast<uint16_t*>(data+plane),plane/32,f32_to_f16(1.f/K));
                    if (vkBeginCommandBuffer(tx[bank],&begin) != VK_SUCCESS) return false;
                    VkBufferCopy copy{offset+bank*stride,j*stride,stride};
                    vkCmdCopyBuffer(tx[bank],runner.stg_buf,ring.buf,1,&copy);
                    if (vkEndCommandBuffer(tx[bank]) != VK_SUCCESS ||
                        uploads.submit(vk.transfer_queue(),tx[bank]) != VK_SUCCESS) return false;
                    done[bank]=uploads.submitted;
                }
                auto cmd=cb[compute.submitted%banks];
                if (vkBeginCommandBuffer(cmd,&begin) != VK_SUCCESS) return false;
                VkMemoryBarrier acquire{};
                acquire.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                acquire.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                acquire.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0,1,&acquire,0,nullptr,0,nullptr);
                PcPrefillWmma pc{};
                pc.x_addr=activations.bda;
                pc.y_addr=mix.bda;
                pc.m_dim=B; pc.n_dim=N; pc.k_dim=K; pc.output_scale=1.f;
                for (unsigned j=0;j<count;++j) {
                    pc.w_quant_addr=ring.bda+j*stride;
                    pc.w_scl_addr=pc.w_quant_addr+plane;
                    pc.flags=PREFILL_WMMA_FLAG_X_IS_FP32 | ((base+j) ? PREFILL_WMMA_FLAG_ACCUM_ADD : 0u);
                    dispatch(cmd,pipes.prefill_q8_wmma(),pc,N/64);
                }
                if (base+count==8) {
                    PcHcPrefillOps hc{};
                    hc.x_addr=hidden.bda; hc.mixer_out_addr=mix.bda; hc.inj_addr=inject.bda;
                    hc.seq_len=B; hc.flags=HC_PREFILL_FLAG_ADD_MIXER;
                    dispatch(cmd,pipes.hc_prefill_ops(),hc,B);
                    if (layer==5) {
                        pc.x_addr=hidden.bda+(B-1)*4*N*sizeof(float);
                        pc.y_addr=logits.bda; pc.m_dim=1; pc.flags=PREFILL_WMMA_FLAG_X_IS_FP32;
                        dispatch(cmd,pipes.prefill_q8_wmma(),pc,N/64);
                    }
                }
                if (vkEndCommandBuffer(cmd) != VK_SUCCESS ||
                    compute.submit(vk.compute_queue(),cmd,uploads.sem,uploads.submitted) != VK_SUCCESS ||
                    compute.wait(dev,compute.submitted) != VK_SUCCESS) return false;
            }
            if (!runner.d2h(hidden,state.data(),state.size()*4)) return false;
            auto* ref=reference.data()+layer*state.size();
            if (!pass) std::fill_n(ref,state.size(),expected);
            if (std::memcmp(ref,state.data(),state.size()*4)) {
                std::fprintf(stderr,"sdma=%d middle=%g last=%g\n",vk.has_dedicated_transfer_queue(),state[state.size()/2],state.back());
                std::fprintf(stderr,"ring mismatch pass=%u layer=%u actual=%g expected=%g\n",pass,layer,state[0],expected);
                return false;
            }
        }
        if (!runner.d2h(logits,head.data(),N*4)) return false;
        if (!pass) std::fill(final_ref.begin(),final_ref.end(),expected*48.f);
        if (!std::isfinite(head.front()) || head.front()==0 || std::memcmp(head.data(),final_ref.data(),N*4)) return false;
    }
    vkFreeCommandBuffers(dev,ai.commandPool,banks,tx);
    vkFreeCommandBuffers(dev,vk.command_pool(),banks,cb);
    vkDestroySemaphore(dev,uploads.sem,nullptr);
    vkDestroySemaphore(dev,compute.sem,nullptr);
    std::printf("[ring-wrap] 5/5 full hidden + logits memcmp=0 dedicated_sdma=%d\n",vk.has_dedicated_transfer_queue());
    return true;
}

} // namespace

int main() {
    VkContext vk;
    std::string err;
    VkContextConfig vk_cfg{};
    vk_cfg.run_startup_selftest = false;
    if (!is_ok(vk.init(vk_cfg, &err))) {
        std::fprintf(stderr, "VkContext init failed: %s\n", err.c_str());
        return 1;
    }

    const std::string isa_dir = "/tmp/qwen4_2a_isa";
    std::filesystem::create_directories(isa_dir);

    PrefillPipelines pipes;
    const Q4Status pst = pipes.init(vk.device(), QWEN4_SHADER_DIR, isa_dir);
    if (!is_ok(pst)) {
        std::fprintf(stderr, "PrefillPipelines::init failed (%u)\n", static_cast<uint32_t>(pst));
        for (const auto& r : pipes.audit_reports()) {
            std::fprintf(stderr, "  %-24s wave=%u vgpr=%u sgpr=%u lds=%u spills=(%u,%u) scratch=%u waves=%u wmma=%u cyc=%u flags=0x%x pass=%u\n",
                         r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used, r.lds_bytes,
                         r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes, r.waves_per_simd,
                         r.wmma_count, r.hw_reg_shader_cycles_count, r.fail_flags, r.passed);
        }
        return 1;
    }

    // ========================================================================
    // SECTION 1: ACO ISA & Non-Temporal (SLC) Audit
    // ========================================================================
    std::printf("=== Section 1: Live ACO gfx1102 ISA & SLC Audit (All 7 Slice 1 Pipelines) ===\n");
    std::printf("| Pipeline                 | Wave | VGPR | SGPR | LDS (KiB) | Spills | Scratch | Waves | v_wmma | cyc | slc/dlc/glc | Gate |\n");
    std::printf("|--------------------------|------|------|------|-----------|--------|---------|-------|--------|-----|-------------|------|\n");
    for (const auto& r : pipes.audit_reports()) {
        const std::string isa = read_file_str(isa_dir + "/" + std::string(r.pipeline_name) + ".isa");
        const size_t slc = count_substring(isa, " slc");
        const size_t dlc = count_substring(isa, " dlc");
        const size_t glc = count_substring(isa, " glc");
        std::printf("| %-24s | %4u | %4u | %4u | %9.2f | (%u,%u)  | %5u B | %5u | %6u | %3u | %3zu/%3zu/%3zu | %s |\n",
                    r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used,
                    static_cast<double>(r.lds_bytes) / 1024.0,
                    r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes,
                    r.waves_per_simd, r.wmma_count, r.hw_reg_shader_cycles_count,
                    slc, dlc, glc, r.passed ? "PASS" : "FAIL");
    }
    if (!pipes.all_isa_audits_passed()) {
        std::fprintf(stderr, "SECTION 1 FAILED: ISA audit failure!\n");
        return 1;
    }

    // Also test SPIR-V MemoryAccess::Nontemporal (0x4) on prefill_nvfp4_wmma to audit RADV ACO `slc` emission!
    Q4PipelineEntry pipe_nvfp4_nt{};
    {
        PipelineCompiler compiler(vk.device());
        std::vector<uint32_t> spv_words;
        if (is_ok(PipelineCompiler::load_spirv_file(std::string(QWEN4_SHADER_DIR) + "/prefill_nvfp4_wmma.spv", &spv_words))) {
            auto nt_words = patch_spirv_nontemporal_loads(spv_words);
            Q4IsaAuditThresholds th{};
            th.max_vgprs = 120u; th.max_sgprs = 108u; th.max_lds_bytes = 16384u;
            th.min_waves_per_simd = 8u; th.min_wmma = 8u;
            if (is_ok(compiler.create_bda_pipeline_layout(sizeof(PcPrefillWmma), &pipe_nvfp4_nt.layout)) &&
                is_ok(compiler.create_compute_pipeline_wave32_words(
                    nt_words.data(), nt_words.size(), "prefill_nvfp4_wmma_nt", pipe_nvfp4_nt.layout, th,
                    &pipe_nvfp4_nt.pipeline, &pipe_nvfp4_nt.audit, nullptr, isa_dir + "/prefill_nvfp4_wmma_nt.isa"))) {
                const std::string isa = read_file_str(isa_dir + "/prefill_nvfp4_wmma_nt.isa");
                std::printf("  [SPIR-V Nontemporal A/B Audit] prefill_nvfp4_wmma_nt: vgpr=%u waves=%u slc=%zu dlc=%zu glc=%zu\n",
                            pipe_nvfp4_nt.audit.vgprs_used, pipe_nvfp4_nt.audit.waves_per_simd,
                            count_substring(isa, " slc"), count_substring(isa, " dlc"), count_substring(isa, " glc"));
            }
        }
    }

    GpuRunner runner;
    if (!runner.init(vk)) {
        std::fprintf(stderr, "GpuRunner init failed\n");
        return 1;
    }

    if (!test_ring_wrap(vk, pipes, runner)) return 1;

    // Allocate reusable VRAM buffers (total <= 185 MiB << 320 MiB limit!)
    GpuBuf buf_x, buf_w, buf_qhi, buf_scl, buf_y;
    const uint64_t kColdPoolBytes = 120ull * 1024ull * 1024ull; // 120 MiB (> 96 MiB >> 32 MiB IC!)
    if (!buf_x.init_vram(vk, 24ull * 1024ull * 1024ull) ||
        !buf_w.init_vram(vk, kColdPoolBytes) ||
        !buf_qhi.init_vram(vk, 16ull * 1024ull * 1024ull) ||
        !buf_scl.init_vram(vk, 16ull * 1024ull * 1024ull) ||
        !buf_y.init_vram(vk, 24ull * 1024ull * 1024ull)) {
        return 1;
    }

    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    // ========================================================================
    // SECTION 2: Mathematical Parity vs. Sequential Reference
    // ========================================================================
    std::printf("\n=== Section 2: Mathematical Parity vs. Sequential FP32 Reference ===\n");

    // --- 2A. prefill_q8_wmma ---
    auto test_q8 = [&](uint32_t M, uint32_t N, uint32_t K, uint32_t act_mode, float out_scale,
                       bool x_f32, bool out_f16, bool accum_add, const char* label) {
        std::vector<float> xf(static_cast<size_t>(M) * K);
        std::vector<uint16_t> xh(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < xf.size(); ++i) {
            float v = nd(rng);
            if (ud(rng) < 0.01f) v *= 100.0f;
            v = std::max(-400.0f, std::min(400.0f, v));
            xh[i] = f32_to_f16(v);
            xf[i] = x_f32 ? v : f16_to_f32(xh[i]);
        }
        std::vector<int8_t> wq(static_cast<size_t>(N) * K);
        std::vector<uint16_t> wscl(static_cast<size_t>(N) * (K / 32u));
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t b = 0u; b < K / 32u; ++b) {
                float blk[32], amax = 0.0f;
                for (uint32_t i = 0u; i < 32u; ++i) { blk[i] = nd(rng) * 0.02f; amax = std::max(amax, std::fabs(blk[i])); }
                const uint16_t sh = f32_to_f16(amax > 0.0f ? amax / 127.0f : 1.0f);
                const float sf = f16_to_f32(sh);
                wscl[static_cast<size_t>(n) * (K / 32u) + b] = sh;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(blk[i] / sf))));
                    wq[static_cast<size_t>(n) * K + b * 32u + i] = static_cast<int8_t>(q);
                    wf[static_cast<size_t>(n) * K + b * 32u + i] = static_cast<float>(q) * sf;
                }
            }
        }
        std::vector<float> y_init(static_cast<size_t>(M) * N, 0.0f);
        if (accum_add) {
            for (auto& v : y_init) v = nd(rng) * 0.5f;
            runner.h2d(buf_y, y_init.data(), y_init.size() * 4u);
        }
        std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(xf[static_cast<size_t>(m) * K + k]) * wf[static_cast<size_t>(n) * K + k];
                float v = static_cast<float>(acc * out_scale);
                if (act_mode == PREFILL_ACT_SILU) v = silu_f32(v);
                else if (act_mode == PREFILL_ACT_SIGMOID) v = sigmoid_f32(v);
                if (accum_add) v += y_init[static_cast<size_t>(m) * N + n];
                ref[static_cast<size_t>(m) * N + n] = v;
            }
        }
        if (x_f32) runner.h2d(buf_x, xf.data(), xf.size() * 4u);
        else       runner.h2d(buf_x, xh.data(), xh.size() * 2u);
        runner.h2d(buf_w, wq.data(), wq.size());
        runner.h2d(buf_scl, wscl.data(), wscl.size() * 2u);

        PcPrefillWmma pc{};
        pc.x_addr = buf_x.bda; pc.w_quant_addr = buf_w.bda; pc.w_scl_addr = buf_scl.bda; pc.y_addr = buf_y.bda;
        pc.m_dim = M; pc.n_dim = N; pc.k_dim = K; pc.output_scale = out_scale; pc.act_mode = act_mode;
        pc.flags = (x_f32 ? PREFILL_WMMA_FLAG_X_IS_FP32 : 0u) |
                   (out_f16 ? PREFILL_WMMA_FLAG_OUT_IS_FP16 : 0u) |
                   (accum_add ? PREFILL_WMMA_FLAG_ACCUM_ADD : 0u);
        runner.dispatch_once(pipes.prefill_q8_wmma(), pc, (N + 63u) / 64u, (M + 63u) / 64u, 1u);

        std::vector<float> gpu(static_cast<size_t>(M) * N);
        if (out_f16) {
            std::vector<uint16_t> gh(gpu.size());
            runner.d2h(buf_y, gh.data(), gh.size() * 2u);
            for (size_t i = 0; i < gpu.size(); ++i) gpu[i] = f16_to_f32(gh[i]);
        } else {
            runner.d2h(buf_y, gpu.data(), gpu.size() * 4u);
        }
        const auto st = compute_stats(ref, gpu);
        const bool ok = (st.nans == 0u && st.rel_rmse <= 5e-4 && st.cos_sim >= 0.99999);
        std::printf("  [%s] %-34s | rel_rmse=%.3e max_abs=%.3e cos=%.8f nan=%zu\n",
                    ok ? "PASS" : "FAIL", label, st.rel_rmse, st.max_abs, st.cos_sim, st.nans);
        if (!ok) std::exit(1);
    };
    test_q8(64, 256,  8192, PREFILL_ACT_SILU,    0.25f, false, false, false, "Q8 [256,8192] M=64 SiLU s=0.25");
    test_q8(64, 8192,  256, PREFILL_ACT_SIGMOID, 1.0f,  false, false, false, "Q8 [8192,256] M=64 Sigmoid");
    test_q8(73, 2048, 4096, PREFILL_ACT_NONE,    1.0f,  false, false, false, "Q8 [2048,4096] M=73 boundary");
    test_q8(73,  512,  512, PREFILL_ACT_NONE,    1.0f,  true,  true,  false, "Q8 [512,512] M=73 FP32->FP16");
    test_q8(73,  512,  512, PREFILL_ACT_NONE,    1.0f,  false, false, true,  "Q8 [512,512] M=73 ACCUM_ADD");

    // --- 2B. prefill_nvfp4_wmma (Exhaustive 2,048 pairs + shapes) ---
    {
        constexpr uint32_t M = 16u, N = 128u, K = 32u;
        std::vector<uint16_t> xh(M * K, 0u);
        for (uint32_t m = 0u; m < 16u; ++m) xh[m * K + m] = f32_to_f16(1.0f);
        std::vector<uint8_t> wnib(N * (K / 2u), 0u), wscl(N * (K / 16u), 0u);
        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t n = 0u; n < 127u; ++n) {
            wscl[n * (K / 16u)] = static_cast<uint8_t>(n);
            const float sf = e4m3fn_u8_to_f32(static_cast<uint8_t>(n));
            for (uint32_t m = 0u; m < 16u; ++m) {
                if ((m & 1u) == 0u) wnib[n * (K / 2u) + (m >> 1u)] |= static_cast<uint8_t>(m);
                else                wnib[n * (K / 2u) + (m >> 1u)] |= static_cast<uint8_t>(m << 4u);
                ref[m * N + n] = kE2m1Lut[m] * sf;
            }
        }
        wscl[127u * (K / 16u)] = 0x7Fu;
        for (uint32_t m = 0u; m < 16u; ++m) wnib[127u * (K / 2u) + (m >> 1u)] = 0x77u;

        runner.h2d(buf_x, xh.data(), xh.size() * 2u);
        runner.h2d(buf_w, wnib.data(), wnib.size());
        runner.h2d(buf_scl, wscl.data(), wscl.size());
        PcPrefillWmma pc{buf_x.bda, buf_w.bda, 0u, buf_scl.bda, buf_y.bda, M, N, K, 1.0f, 0u, 0u};
        runner.dispatch_once(pipes.prefill_nvfp4_wmma(), pc, (N + 63u) / 64u, (M + 63u) / 64u, 1u);
        std::vector<float> gpu(M * N);
        runner.d2h(buf_y, gpu.data(), gpu.size() * 4u);
        double max_rel = 0.0; size_t bad = 0u, nans = 0u;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (std::isnan(gpu[i]) || std::isinf(gpu[i])) { nans++; continue; }
            const double d = std::fabs(static_cast<double>(gpu[i]) - ref[i]);
            if (std::fabs(ref[i]) > 0.0) {
                const double rel = d / std::fabs(ref[i]);
                max_rel = std::max(max_rel, rel);
                if (rel > 1e-5) bad++;
            } else if (d > 0.0) bad++;
        }
        const bool ok = (bad == 0u && nans == 0u && max_rel <= 1e-5);
        std::printf("  [%s] %-34s | bad=%zu max_rel=%.3e nan=%zu\n",
                    ok ? "PASS" : "FAIL", "NVFP4 exhaustive 2048 (e2m1xe4m3)", bad, max_rel, nans);
        if (!ok) std::exit(1);
    }

    auto test_nvfp4 = [&](uint32_t M, uint32_t N, uint32_t K, const char* label) {
        std::vector<uint16_t> xh(static_cast<size_t>(M) * K);
        std::vector<float> xf(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < xh.size(); ++i) {
            const float v = std::max(-400.0f, std::min(400.0f, nd(rng) * (ud(rng) < 0.01f ? 100.0f : 1.0f)));
            xh[i] = f32_to_f16(v); xf[i] = f16_to_f32(xh[i]);
        }
        std::vector<float> wr(static_cast<size_t>(N) * K);
        float gamax = 0.0f;
        for (auto& v : wr) { v = nd(rng) * 0.02f; gamax = std::max(gamax, std::fabs(v)); }
        const float ts = gamax / (6.0f * 448.0f);
        std::vector<uint8_t> wnib(static_cast<size_t>(N) * (K / 2u), 0u), wscl(static_cast<size_t>(N) * (K / 16u), 0u);
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t b = 0u; b < K / 16u; ++b) {
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(wr[static_cast<size_t>(n) * K + b * 16u + i]));
                const uint8_t sb = f32_to_e4m3fn_u8(amax / (6.0f * ts));
                wscl[static_cast<size_t>(n) * (K / 16u) + b] = sb;
                const float sf = e4m3fn_u8_to_f32(sb);
                const float inv_s = sf > 0.0f ? 1.0f / (sf * ts) : 0.0f;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t nib = quant_e2m1(wr[static_cast<size_t>(n) * K + b * 16u + i] * inv_s);
                    if ((i & 1u) == 0u) wnib[static_cast<size_t>(n) * (K / 2u) + b * 8u + (i >> 1u)] = nib;
                    else                wnib[static_cast<size_t>(n) * (K / 2u) + b * 8u + (i >> 1u)] |= static_cast<uint8_t>(nib << 4u);
                    wf[static_cast<size_t>(n) * K + b * 16u + i] = kE2m1Lut[nib] * sf * ts;
                }
            }
        }
        std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(xf[static_cast<size_t>(m) * K + k]) * wf[static_cast<size_t>(n) * K + k];
                ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
            }
        runner.h2d(buf_x, xh.data(), xh.size() * 2u);
        runner.h2d(buf_w, wnib.data(), wnib.size());
        runner.h2d(buf_scl, wscl.data(), wscl.size());
        PcPrefillWmma pc{buf_x.bda, buf_w.bda, 0u, buf_scl.bda, buf_y.bda, M, N, K, ts, 0u, 0u};
        runner.dispatch_once(pipes.prefill_nvfp4_wmma(), pc, (N + 63u) / 64u, (M + 63u) / 64u, 1u);
        std::vector<float> gpu(static_cast<size_t>(M) * N);
        runner.d2h(buf_y, gpu.data(), gpu.size() * 4u);
        const auto st = compute_stats(ref, gpu);
        const bool ok = (st.nans == 0u && st.rel_rmse <= 5e-4 && st.cos_sim >= 0.99999);
        std::printf("  [%s] %-34s | rel_rmse=%.3e max_abs=%.3e cos=%.8f nan=%zu\n",
                    ok ? "PASS" : "FAIL", label, st.rel_rmse, st.max_abs, st.cos_sim, st.nans);
        if (!ok) std::exit(1);
    };
    test_nvfp4(12, 512,  2048, "NVFP4 [512,2048] M=12");
    test_nvfp4(73, 512,  2048, "NVFP4 [512,2048] M=73");
    test_nvfp4(64, 2048,  512, "NVFP4 [2048,512] M=64");

    // --- 2B-4A. Slice 4A: Fused GATHER_X + SCATTER_ADD + SPEC_M_TILE=32 parity ---
    {
        constexpr uint32_t B_POOL = 64u, M = 23u, N = 512u, K = 2048u;
        std::vector<uint16_t> x_pool_h(B_POOL * K);
        std::vector<float>    x_pool_f(B_POOL * K);
        for (size_t i = 0; i < x_pool_h.size(); ++i) {
            const float v = std::max(-200.0f, std::min(200.0f, nd(rng)));
            x_pool_h[i] = f32_to_f16(v); x_pool_f[i] = f16_to_f32(x_pool_h[i]);
        }
        std::vector<uint32_t> tok_ids(M);
        std::vector<float>    tok_wts(M);
        for (uint32_t r = 0; r < M; ++r) {
            tok_ids[r] = (r * 2u + 5u) % B_POOL; // strictly unique
            tok_wts[r] = 0.1f + 0.03f * static_cast<float>(r);
        }
        std::vector<uint8_t> wnib(N * (K / 2u));
        std::vector<uint8_t> wscl(N * (K / 16u));
        std::vector<float>   wf(N * K);
        const float ts = 0.75f;
        for (size_t i = 0; i < wscl.size(); ++i) {
            uint8_t sb = static_cast<uint8_t>(0x28u + (rng() % 0x30u));
            wscl[i] = sb;
            const float sc = e4m3fn_u8_to_f32(sb) * ts;
            for (uint32_t j = 0; j < 8u; ++j) {
                uint8_t lo = static_cast<uint8_t>(rng() & 0xFu);
                uint8_t hi = static_cast<uint8_t>(rng() & 0xFu);
                wnib[i * 8u + j] = static_cast<uint8_t>(lo | (hi << 4u));
                wf[i * 16u + j * 2u + 0u] = kE2m1Lut[lo] * sc;
                wf[i * 16u + j * 2u + 1u] = kE2m1Lut[hi] * sc;
            }
        }
        std::vector<float> y_init(B_POOL * N);
        for (float& v : y_init) v = nd(rng) * 0.5f;
        std::vector<float> y_ref = y_init;
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t tok = tok_ids[r];
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(x_pool_f[tok * K + k]) * wf[n * K + k];
                y_ref[tok * N + n] += tok_wts[r] * static_cast<float>(acc);
            }
        }
        GpuBuf buf_ids, buf_wts;
        buf_ids.init_vram(vk, M * 4u);
        buf_wts.init_vram(vk, M * 4u);
        runner.h2d(buf_x, x_pool_h.data(), x_pool_h.size() * 2u);
        runner.h2d(buf_w, wnib.data(), wnib.size());
        runner.h2d(buf_scl, wscl.data(), wscl.size());
        runner.h2d(buf_y, y_init.data(), y_init.size() * 4u);
        runner.h2d(buf_ids, tok_ids.data(), M * 4u);
        runner.h2d(buf_wts, tok_wts.data(), M * 4u);
        PcPrefillWmma pc{buf_x.bda, buf_w.bda, 0u, buf_scl.bda, buf_y.bda, M, N, K, ts, 0u,
                         PREFILL_WMMA_FLAG_GATHER_X | PREFILL_WMMA_FLAG_SCATTER_ADD,
                         buf_ids.bda, buf_wts.bda};
        runner.dispatch_once(pipes.prefill_nvfp4_wmma_m32(), pc, (N + 63u) / 64u, (M + 31u) / 32u, 1u);
        std::vector<float> y_gpu(B_POOL * N);
        runner.d2h(buf_y, y_gpu.data(), y_gpu.size() * 4u);
        const auto st = compute_stats(y_ref, y_gpu);
        const bool ok = (st.nans == 0u && st.rel_rmse <= 5e-4 && st.cos_sim >= 0.99999);
        std::printf("  [%s] %-34s | rel_rmse=%.3e max_abs=%.3e cos=%.8f nan=%zu\n",
                    ok ? "PASS" : "FAIL", "NVFP4 M32 GATHER+SCATTER_ADD M=23", st.rel_rmse, st.max_abs, st.cos_sim, st.nans);
        if (!ok) std::exit(1);
    }

    // --- 2C. prefill_q3_wmma (canonical zero-bin sign test + shapes) ---
    {
        constexpr uint32_t M = 16u, N = 64u, K = 32u;
        std::vector<uint16_t> xh(M * K, f32_to_f16(1.0f));
        std::vector<uint8_t> qlo(N * (K / 4u), 0x00u); // ALL zero-bin!
        std::vector<uint8_t> qhi(N * (K / 8u), 0xFFu); // ALL negative sign bits!
        std::vector<uint8_t> scl(N * (K / 16u), 0x7Eu);
        runner.h2d(buf_x, xh.data(), xh.size() * 2u);
        runner.h2d(buf_w, qlo.data(), qlo.size());
        runner.h2d(buf_qhi, qhi.data(), qhi.size());
        runner.h2d(buf_scl, scl.data(), scl.size());
        PcPrefillWmma pc{buf_x.bda, buf_w.bda, buf_qhi.bda, buf_scl.bda, buf_y.bda, M, N, K, 1.0f, 0u, 0u};
        runner.dispatch_once(pipes.prefill_q3_wmma(), pc, 1u, 1u, 1u);
        std::vector<float> gpu(M * N);
        runner.d2h(buf_y, gpu.data(), gpu.size() * 4u);
        size_t bad = 0u;
        for (float v : gpu) {
            uint32_t bits = 0; std::memcpy(&bits, &v, 4);
            if (bits != 0u) bad++; // strictly canonical +0.0!
        }
        std::printf("  [%s] %-34s | non_canonical_zeros=%zu\n",
                    bad == 0u ? "PASS" : "FAIL", "Q3_SYM_E4M3 canonical +0.0 test", bad);
        if (bad != 0u) std::exit(1);
    }

    auto test_q3 = [&](uint32_t M, uint32_t N, uint32_t K, const char* label) {
        std::vector<uint16_t> xh(static_cast<size_t>(M) * K);
        std::vector<float> xf(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < xh.size(); ++i) {
            const float v = std::max(-400.0f, std::min(400.0f, nd(rng) * (ud(rng) < 0.01f ? 100.0f : 1.0f)));
            xh[i] = f32_to_f16(v); xf[i] = f16_to_f32(xh[i]);
        }
        const float ts = 0.02f / 64.0f;
        std::vector<uint8_t> qlo(static_cast<size_t>(N) * (K / 4u), 0u);
        std::vector<uint8_t> qhi(static_cast<size_t>(N) * (K / 8u), 0u);
        std::vector<uint8_t> scl(static_cast<size_t>(N) * (K / 16u), 0u);
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t b = 0u; b < K / 16u; ++b) {
                const uint8_t sb = static_cast<uint8_t>(16u + (rng() % 90u));
                scl[static_cast<size_t>(n) * (K / 16u) + b] = sb;
                const float sf = e4m3fn_u8_to_f32(sb);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t c = static_cast<uint8_t>(rng() & 3u);
                    const uint8_t s = static_cast<uint8_t>(rng() & 1u);
                    qlo[static_cast<size_t>(n) * (K / 4u) + b * 4u + (i >> 2u)] |= static_cast<uint8_t>(c << ((i & 3u) * 2u));
                    qhi[static_cast<size_t>(n) * (K / 8u) + b * 2u + (i >> 3u)] |= static_cast<uint8_t>(s << (i & 7u));
                    const float mag = kQ3Lut[c];
                    wf[static_cast<size_t>(n) * K + b * 16u + i] = (c == 0u ? 0.0f : (s ? -mag : mag)) * sf * ts;
                }
            }
        }
        std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(xf[static_cast<size_t>(m) * K + k]) * wf[static_cast<size_t>(n) * K + k];
                ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
            }
        runner.h2d(buf_x, xh.data(), xh.size() * 2u);
        runner.h2d(buf_w, qlo.data(), qlo.size());
        runner.h2d(buf_qhi, qhi.data(), qhi.size());
        runner.h2d(buf_scl, scl.data(), scl.size());
        PcPrefillWmma pc{buf_x.bda, buf_w.bda, buf_qhi.bda, buf_scl.bda, buf_y.bda, M, N, K, ts, 0u, 0u};
        runner.dispatch_once(pipes.prefill_q3_wmma(), pc, (N + 63u) / 64u, (M + 63u) / 64u, 1u);
        std::vector<float> gpu(static_cast<size_t>(M) * N);
        runner.d2h(buf_y, gpu.data(), gpu.size() * 4u);
        const auto st = compute_stats(ref, gpu);
        const bool ok = (st.nans == 0u && st.rel_rmse <= 5e-4 && st.cos_sim >= 0.99999);
        std::printf("  [%s] %-34s | rel_rmse=%.3e max_abs=%.3e cos=%.8f nan=%zu\n",
                    ok ? "PASS" : "FAIL", label, st.rel_rmse, st.max_abs, st.cos_sim, st.nans);
        if (!ok) std::exit(1);
    };
    test_q3(12, 512,  2048, "Q3_SYM [512,2048] M=12");
    test_q3(73, 512,  2048, "Q3_SYM [512,2048] M=73");
    test_q3(64, 2048,  512, "Q3_SYM [2048,512] M=64");

    // --- 2D. gdn_conv1d_prefill + gdn_prefill_wy32 ---
    {
        // Dedicated compact buffers for GDN (max T=2048: qkv=64 MiB? No, keep <= 32 MiB by using buf_w/buf_x!)
        // Layout inside buf_w (120 MiB):
        //   0..64 MiB: qkv_in (2048*8192*4 = 64 MiB)
        //  64..96 MiB: z_in   (2048*4096*4 = 32 MiB)
        //  96..112 MiB: v_out (2048*4096*4 = 32 MiB -> wait: 64+32+32=128 > 120! Put z_in in buf_y (24 MiB -> use T<=512 for full norm or allocate small GDN bufs!)
        // Wait: 2048 * 4096 * 4 = 32 MiB; let's allocate dedicated GDN scratch buffers cleanly (~76 MiB, released at scope exit!)
        GpuBuf g_qkv, g_q, g_k, g_v, g_z, g_o, g_s0, g_s1, g_misc;
        const uint32_t MAX_T = 2048u;
        if (!g_qkv.init_vram(vk, uint64_t(MAX_T) * 8192u * 4u) || // 64 MiB -> wait: let's keep total VRAM <= 320 MiB (185 + 112 = 297 MiB <= 320!)
            !g_q.init_vram(vk,   uint64_t(MAX_T) * 2048u * 4u) || // 16 MiB
            !g_k.init_vram(vk,   uint64_t(MAX_T) * 2048u * 4u) || // 16 MiB
            !g_v.init_vram(vk,   uint64_t(MAX_T) * 4096u * 4u) || // 32 MiB
            !g_s0.init_vram(vk,  32ull * 128u * 128u * 4u)     || // 2 MiB
            !g_s1.init_vram(vk,  32ull * 128u * 128u * 4u)     || // 2 MiB
            !g_misc.init_vram(vk, 8ull * 1024u * 1024u)) {        // 8 MiB (a, b, conv_w, a_log, dt_bias, conv_st_in/out, g, beta, norm_w)
            return 1;
        }
        // Reuse buf_y (24 MiB) for z_in (at T=2048 use FP16 z = 16 MiB!) and buf_x (24 MiB) for o_out (at T=2048 use FP16 o = 16 MiB, or FP32 for T<=512!)
        // Wait: for T<=512, 512*4096*4 = 8 MiB fits easily in FP32 inside buf_y/buf_x! For T=2048, we test with do_norm=false and FP32 O in g_v? No, allocate g_o (32 MiB) AFTER freeing nothing? 185+140=325 -> slightly over 320!
        // Instead, reuse buf_w (120 MiB) for g_qkv (0..64 MiB) + g_o (64..96 MiB) + g_z (96..120 MiB FP16)! ZERO extra VRAM!!
        g_qkv.destroy();
        // Now extra VRAM is ONLY g_q(16)+g_k(16)+g_v(32)+g_s0(2)+g_s1(2)+g_misc(8) = 76 MiB -> total 261 MiB <= 320 MiB!

        const uint64_t off_a      = 0u;
        const uint64_t off_b      = off_a      + MAX_T * 32u * 4u;
        const uint64_t off_cw     = off_b      + MAX_T * 32u * 4u;
        const uint64_t off_alog   = off_cw     + 8192u * 4u * 4u;
        const uint64_t off_dt     = off_alog   + 32u * 4u;
        const uint64_t off_cst0   = off_dt     + 32u * 4u;
        const uint64_t off_cst1   = off_cst0   + 3u * 8192u * 4u;
        const uint64_t off_g      = off_cst1   + 3u * 8192u * 4u;
        const uint64_t off_beta   = off_g      + MAX_T * 32u * 4u;
        const uint64_t off_nw     = off_beta   + MAX_T * 32u * 4u;

        auto run_gdn_case = [&](uint32_t T, bool extreme_decay, bool do_norm, const char* label) {
            std::vector<float> qkv(static_cast<size_t>(T) * 8192u);
            std::vector<float> a(static_cast<size_t>(T) * 32u), b(static_cast<size_t>(T) * 32u);
            std::vector<float> cw(8192u * 4u), alog(32u), dt(32u), cst0(3u * 8192u), nw(128u);
            std::vector<float> S0(32u * 128u * 128u);
            std::vector<float> z(do_norm ? static_cast<size_t>(T) * 4096u : 1u, 0.0f);

            for (auto& v : qkv) v = nd(rng) * 0.5f;
            for (auto& v : cw)  v = nd(rng) * 0.25f;
            for (auto& v : cst0) v = nd(rng) * 0.5f;
            for (auto& v : S0)  v = nd(rng) * 0.1f;
            for (auto& v : nw)  v = 1.0f + nd(rng) * 0.1f;
            if (do_norm) for (auto& v : z) v = nd(rng) * 0.8f;

            for (uint32_t h = 0u; h < 32u; ++h) {
                alog[h] = extreme_decay ? 0.0f : (-2.5f + 0.1f * static_cast<float>(h));
                dt[h]   = extreme_decay ? 0.0f : (-0.8f + 0.05f * static_cast<float>(h));
            }
            for (size_t i = 0; i < a.size(); ++i) {
                b[i] = nd(rng) * 1.2f;
                if (extreme_decay) {
                    // Mix alpha ~ 1e-4 (g ~ -9.21 -> a ~ 9.21) and alpha ~ 0.99999 (g ~ -1e-5 -> a ~ -11.5) in same chunk!
                    a[i] = (ud(rng) < 0.35f) ? 9.2f : -11.5f;
                } else {
                    a[i] = nd(rng) * 0.8f;
                }
            }

            std::vector<float> ref_cst, ref_S, ref_O;
            gdn_seq_cpu_ref(T, qkv, a, b, cw, alog, dt, z, nw, cst0, S0, do_norm, ref_cst, ref_S, ref_O);

            runner.h2d(buf_w, qkv.data(), qkv.size() * 4u, 0u);
            runner.h2d(g_misc, a.data(), a.size() * 4u, off_a);
            runner.h2d(g_misc, b.data(), b.size() * 4u, off_b);
            runner.h2d(g_misc, cw.data(), cw.size() * 4u, off_cw);
            runner.h2d(g_misc, alog.data(), alog.size() * 4u, off_alog);
            runner.h2d(g_misc, dt.data(), dt.size() * 4u, off_dt);
            runner.h2d(g_misc, cst0.data(), cst0.size() * 4u, off_cst0);
            runner.h2d(g_misc, nw.data(), nw.size() * 4u, off_nw);
            runner.h2d(g_s0, S0.data(), S0.size() * 4u);
            if (do_norm) runner.h2d(buf_y, z.data(), z.size() * 4u);

            PcGdnConv1dPrefill pc_c{};
            pc_c.qkv_in_addr = buf_w.bda; pc_c.a_in_addr = g_misc.bda + off_a; pc_c.b_in_addr = g_misc.bda + off_b;
            pc_c.conv_w_addr = g_misc.bda + off_cw; pc_c.a_log_addr = g_misc.bda + off_alog; pc_c.dt_bias_addr = g_misc.bda + off_dt;
            pc_c.conv_state_in_addr = g_misc.bda + off_cst0; pc_c.conv_state_out_addr = g_misc.bda + off_cst1;
            pc_c.q_out_addr = g_q.bda; pc_c.k_out_addr = g_k.bda; pc_c.v_out_addr = g_v.bda;
            pc_c.g_out_addr = g_misc.bda + off_g; pc_c.beta_out_addr = g_misc.bda + off_beta;
            pc_c.seq_len = T; pc_c.flags = 0u;
            runner.dispatch_once(pipes.gdn_conv1d_prefill(), pc_c, 64u, 1u, 1u);

            const uint64_t o_off = 64ull * 1024u * 1024u;
            PcGdnPrefillWy32 pc_w{};
            pc_w.q_addr = g_q.bda; pc_w.k_addr = g_k.bda; pc_w.v_addr = g_v.bda;
            pc_w.g_addr = g_misc.bda + off_g; pc_w.beta_addr = g_misc.bda + off_beta;
            pc_w.z_addr = do_norm ? buf_y.bda : 0u; pc_w.norm_w_addr = g_misc.bda + off_nw;
            pc_w.s_in_addr = g_s0.bda; pc_w.s_out_addr = g_s1.bda; pc_w.o_out_addr = buf_w.bda + o_off;
            pc_w.seq_len = T; pc_w.norm_eps = 1e-6f;
            pc_w.flags = do_norm ? GDN_WY32_FLAG_APPLY_GATED_NORM : 0u;
            runner.dispatch_once(pipes.gdn_prefill_wy32(), pc_w, 1u, 32u, 1u);

            std::vector<float> gpu_O(ref_O.size()), gpu_S(ref_S.size()), gpu_cst(ref_cst.size());
            runner.d2h(buf_w, gpu_O.data(), gpu_O.size() * 4u, o_off);
            runner.d2h(g_s1, gpu_S.data(), gpu_S.size() * 4u);
            runner.d2h(g_misc, gpu_cst.data(), gpu_cst.size() * 4u, off_cst1);

            const auto so = compute_stats(ref_O, gpu_O);
            const auto ss = compute_stats(ref_S, gpu_S);
            const auto sc = compute_stats(ref_cst, gpu_cst);
            const bool ok = (so.nans == 0u && ss.nans == 0u && so.rel_rmse <= 5e-5 && ss.rel_rmse <= 5e-5 &&
                             sc.max_abs <= 1e-6 && so.cos_sim >= 0.999999 && ss.cos_sim >= 0.999999);
            std::printf("  [%s] %-34s | O_rrmse=%.2e S_rrmse=%.2e cst_max=%.2e cos=%.8f nan=%zu\n",
                        ok ? "PASS" : "FAIL", label, so.rel_rmse, ss.rel_rmse, sc.max_abs,
                        std::min(so.cos_sim, ss.cos_sim), so.nans + ss.nans);
            if (!ok) std::exit(1);
        };

        run_gdn_case(1,    false, true,  "GDN T=1 (conv<3, partial, norm)");
        run_gdn_case(31,   false, true,  "GDN T=31 (non-mult-32, norm)");
        run_gdn_case(32,   false, true,  "GDN T=32 (1 chunk, norm)");
        run_gdn_case(64,   true,  true,  "GDN T=64 EXTREME decay + norm");
        run_gdn_case(256,  false, true,  "GDN T=256 normal + norm");
        run_gdn_case(512,  true,  true,  "GDN T=512 EXTREME decay + norm");
        run_gdn_case(2048, false, false, "GDN T=2048 (64 chunks)");

        // Multi-chunk split parity: chunk(256) + chunk(256) vs sequential 512!
        {
            constexpr uint32_t T = 512u, H = 256u;
            std::vector<float> qkv(T * 8192u), a(T * 32u), b(T * 32u), cw(8192u * 4u), alog(32u), dt(32u), cst0(3u * 8192u), nw(128u), S0(32u * 128u * 128u), z(T * 4096u);
            for (auto& v : qkv) v = nd(rng) * 0.5f;
            for (auto& v : cw)  v = nd(rng) * 0.25f;
            for (auto& v : cst0) v = nd(rng) * 0.5f;
            for (auto& v : S0)  v = nd(rng) * 0.1f;
            for (auto& v : nw)  v = 1.0f + nd(rng) * 0.1f;
            for (auto& v : z)   v = nd(rng) * 0.8f;
            for (uint32_t h = 0u; h < 32u; ++h) { alog[h] = -2.0f + 0.08f * h; dt[h] = -0.5f; }
            for (size_t i = 0; i < a.size(); ++i) { a[i] = nd(rng) * 0.7f; b[i] = nd(rng) * 1.1f; }

            std::vector<float> ref_cst, ref_S, ref_O;
            gdn_seq_cpu_ref(T, qkv, a, b, cw, alog, dt, z, nw, cst0, S0, true, ref_cst, ref_S, ref_O);

            runner.h2d(g_misc, cw.data(), cw.size() * 4u, off_cw);
            runner.h2d(g_misc, alog.data(), alog.size() * 4u, off_alog);
            runner.h2d(g_misc, dt.data(), dt.size() * 4u, off_dt);
            runner.h2d(g_misc, nw.data(), nw.size() * 4u, off_nw);
            runner.h2d(g_misc, cst0.data(), cst0.size() * 4u, off_cst0);
            runner.h2d(g_s0, S0.data(), S0.size() * 4u);

            std::vector<float> split_O(T * 4096u);
            const uint64_t o_off = 64ull * 1024u * 1024u;
            for (uint32_t ch = 0u; ch < 2u; ++ch) {
                runner.h2d(buf_w, qkv.data() + ch * H * 8192u, H * 8192u * 4u, 0u);
                runner.h2d(g_misc, a.data() + ch * H * 32u, H * 32u * 4u, off_a);
                runner.h2d(g_misc, b.data() + ch * H * 32u, H * 32u * 4u, off_b);
                runner.h2d(buf_y, z.data() + ch * H * 4096u, H * 4096u * 4u);

                const uint64_t cst_in  = (ch == 0u) ? off_cst0 : off_cst1;
                const uint64_t cst_out = (ch == 0u) ? off_cst1 : off_cst0;
                const VkDeviceAddress s_in  = (ch == 0u) ? g_s0.bda : g_s1.bda;
                const VkDeviceAddress s_out = (ch == 0u) ? g_s1.bda : g_s0.bda;

                PcGdnConv1dPrefill pc_c{buf_w.bda, g_misc.bda + off_a, g_misc.bda + off_b,
                    g_misc.bda + off_cw, g_misc.bda + off_alog, g_misc.bda + off_dt,
                    g_misc.bda + cst_in, g_misc.bda + cst_out,
                    g_q.bda, g_k.bda, g_v.bda, g_misc.bda + off_g, g_misc.bda + off_beta, H, 0u};
                runner.dispatch_once(pipes.gdn_conv1d_prefill(), pc_c, 64u, 1u, 1u);

                PcGdnPrefillWy32 pc_w{g_q.bda, g_k.bda, g_v.bda, g_misc.bda + off_g, g_misc.bda + off_beta,
                    buf_y.bda, g_misc.bda + off_nw, s_in, s_out, buf_w.bda + o_off, H, 1e-6f, GDN_WY32_FLAG_APPLY_GATED_NORM, 0u};
                runner.dispatch_once(pipes.gdn_prefill_wy32(), pc_w, 1u, 32u, 1u);
                runner.d2h(buf_w, split_O.data() + ch * H * 4096u, H * 4096u * 4u, o_off);
            }
            std::vector<float> split_S(ref_S.size()), split_cst(ref_cst.size());
            runner.d2h(g_s0, split_S.data(), split_S.size() * 4u);
            runner.d2h(g_misc, split_cst.data(), split_cst.size() * 4u, off_cst0);

            const auto so = compute_stats(ref_O, split_O);
            const auto ss = compute_stats(ref_S, split_S);
            const auto sc = compute_stats(ref_cst, split_cst);
            const bool ok = (so.nans == 0u && ss.nans == 0u && so.rel_rmse <= 5e-5 && ss.rel_rmse <= 5e-5 && sc.max_abs <= 1e-6);
            std::printf("  [%s] %-34s | O_rrmse=%.2e S_rrmse=%.2e cst_max=%.2e cos=%.8f\n",
                        ok ? "PASS" : "FAIL", "GDN split 256+256 vs seq 512", so.rel_rmse, ss.rel_rmse, sc.max_abs, std::min(so.cos_sim, ss.cos_sim));
            if (!ok) std::exit(1);
        }

        // --- Bench C (GDN Throughput) while GDN buffers are still live! ---
        std::printf("\n=== Section 3C: GDN Prefill (gdn_conv1d_prefill + gdn_prefill_wy32) Throughput ===\n");
        std::printf("| Seq Len B | Conv1D (ms) | WY-32 (ms) | 1-Layer Total (ms) | 30-Layer Projected (ms) | Eff tok/s (30L) |\n");
        std::printf("|-----------|-------------|------------|--------------------|-------------------------|-----------------|\n");
        for (uint32_t B : {256u, 512u, 2048u}) {
            const uint64_t o_off = 64ull * 1024u * 1024u;
            PcGdnConv1dPrefill pc_c{buf_w.bda, g_misc.bda + off_a, g_misc.bda + off_b,
                g_misc.bda + off_cw, g_misc.bda + off_alog, g_misc.bda + off_dt,
                g_misc.bda + off_cst0, g_misc.bda + off_cst1,
                g_q.bda, g_k.bda, g_v.bda, g_misc.bda + off_g, g_misc.bda + off_beta, B, 0u};
            PcGdnPrefillWy32 pc_w{g_q.bda, g_k.bda, g_v.bda, g_misc.bda + off_g, g_misc.bda + off_beta,
                0u, g_misc.bda + off_nw, g_s0.bda, g_s1.bda, buf_w.bda + o_off, B, 1e-6f, 0u, 0u};

            const double conv_ms = runner.time_recorded_us(3, 15, [&](VkCommandBuffer c, int) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.gdn_conv1d_prefill().pipeline);
                vkCmdPushConstants(c, pipes.gdn_conv1d_prefill().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_c), &pc_c);
                vkCmdDispatch(c, 64u, 1u, 1u);
            }) / 1000.0;
            const double wy_ms = runner.time_recorded_us(3, 15, [&](VkCommandBuffer c, int) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.gdn_prefill_wy32().pipeline);
                vkCmdPushConstants(c, pipes.gdn_prefill_wy32().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_w), &pc_w);
                vkCmdDispatch(c, 1u, 32u, 1u);
            }) / 1000.0;
            const double tot1  = conv_ms + wy_ms;
            const double tot30 = tot1 * 30.0;
            std::printf("| %9u | %11.3f | %10.3f | %18.3f | %23.2f | %15.0f |\n",
                        B, conv_ms, wy_ms, tot1, tot30, static_cast<double>(B) / (tot30 / 1000.0));
        }
    } // GDN buffers freed here -> VRAM back to 184 MiB!

    // --- 2E. hc_prefill_ops (B=256 and B=73) ---
    std::printf("\n=== Section 2 (cont.): HC & PLE Prefill Parity ===\n");
    for (uint32_t B : {73u, 256u}) {
        std::vector<float> x(B * 8192u), mixer(B * 2048u), inj_in(B * 4u), nw(8192u), wup(B * 8192u);
        std::vector<uint16_t> winj_h(4u * 8192u);
        std::vector<float> winj_f(4u * 8192u);
        for (auto& v : x) v = nd(rng);
        for (auto& v : mixer) v = nd(rng) * 0.5f;
        for (auto& v : inj_in) v = 0.5f + ud(rng);
        for (auto& v : nw) v = nd(rng) * 0.2f;
        for (auto& v : wup) v = sigmoid_f32(nd(rng));
        for (size_t i = 0; i < winj_h.size(); ++i) { winj_h[i] = f32_to_f16(nd(rng) * 0.05f); winj_f[i] = f16_to_f32(winj_h[i]); }

        // CPU ref for ADD_MIXER | NORM_AND_INJ, then COMBINE_WUP
        std::vector<float> ref_x = x, ref_hn(B * 8192u), ref_inj(B * 4u), ref_mix(B * 2048u);
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                double sq = 0.0;
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    ref_x[t * 8192u + s * 2048u + d] += inj_in[t * 4u + s] * mixer[t * 2048u + d];
                    const float xv = ref_x[t * 8192u + s * 2048u + d];
                    sq += static_cast<double>(xv) * xv;
                }
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq) / 2048.0f + 1e-6f);
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    const uint32_t idx = s * 2048u + d;
                    ref_hn[t * 8192u + idx] = (ref_x[t * 8192u + idx] * inv_rms) * (1.0f + nw[idx]);
                }
            }
            for (uint32_t k = 0u; k < 4u; ++k) {
                double dot = 0.0;
                for (uint32_t i = 0u; i < 8192u; ++i) dot += static_cast<double>(ref_hn[t * 8192u + i]) * winj_f[k * 8192u + i];
                ref_inj[t * 4u + k] = 2.0f * sigmoid_f32(static_cast<float>(dot) * 0.25f);
            }
            for (uint32_t d = 0u; d < 2048u; ++d) {
                double acc = 0.0;
                for (uint32_t s = 0u; s < 4u; ++s) acc += static_cast<double>(wup[t * 8192u + s * 2048u + d]) * ref_hn[t * 8192u + s * 2048u + d];
                ref_mix[t * 2048u + d] = static_cast<float>(acc * 0.25);
            }
        }

        // Upload into reusable buffers
        runner.h2d(buf_x, x.data(), x.size() * 4u, 0u);
        runner.h2d(buf_y, mixer.data(), mixer.size() * 4u, 0u);
        runner.h2d(buf_qhi, inj_in.data(), inj_in.size() * 4u, 0u);
        runner.h2d(buf_qhi, nw.data(), nw.size() * 4u, 1024u * 1024u);
        runner.h2d(buf_qhi, winj_h.data(), winj_h.size() * 2u, 2u * 1024u * 1024u);
        runner.h2d(buf_w, wup.data(), wup.size() * 4u, 16u * 1024u * 1024u);

        PcHcPrefillOps pc1{};
        pc1.x_addr = buf_x.bda; pc1.h_norm_addr = buf_w.bda;
        pc1.norm_w_addr = buf_qhi.bda + 1024u * 1024u;
        pc1.w_inj_or_wup_addr = buf_qhi.bda + 2u * 1024u * 1024u;
        pc1.mixer_out_addr = buf_y.bda; pc1.inj_addr = buf_qhi.bda;
        pc1.seq_len = B; pc1.norm_eps = 1e-6f;
        pc1.flags = HC_PREFILL_FLAG_ADD_MIXER | HC_PREFILL_FLAG_NORM_AND_INJ;
        runner.dispatch_once(pipes.hc_prefill_ops(), pc1, B, 1u, 1u);

        PcHcPrefillOps pc2{};
        pc2.h_norm_addr = buf_w.bda;
        pc2.w_inj_or_wup_addr = buf_w.bda + 16u * 1024u * 1024u;
        pc2.mixed_out_addr = buf_scl.bda;
        pc2.seq_len = B; pc2.norm_eps = 1e-6f;
        pc2.flags = HC_PREFILL_FLAG_COMBINE_WUP;
        runner.dispatch_once(pipes.hc_prefill_ops(), pc2, B, 1u, 1u);

        std::vector<float> g_hn(ref_hn.size()), g_inj(ref_inj.size()), g_mix(ref_mix.size());
        runner.d2h(buf_w, g_hn.data(), g_hn.size() * 4u, 0u);
        runner.d2h(buf_qhi, g_inj.data(), g_inj.size() * 4u, 0u);
        runner.d2h(buf_scl, g_mix.data(), g_mix.size() * 4u, 0u);

        const double max_err = std::max({compute_stats(ref_hn, g_hn).max_abs,
                                         compute_stats(ref_inj, g_inj).max_abs,
                                         compute_stats(ref_mix, g_mix).max_abs});
        const bool ok = (max_err <= 2e-5);
        std::printf("  [%s] HC prefill ops (B=%3u)            | max_abs=%.3e\n", ok ? "PASS" : "FAIL", B, max_err);
        if (!ok) std::exit(1);
    }

    // --- 2F. ple_prefill_gate_conv (B in {3, 9, 64, 256} + split 17+47 == 64!) ---
    auto ple_cpu_ref = [](uint32_t B, const std::vector<float>& x_in, const std::vector<float>& pk,
                          const std::vector<float>& pv, const std::vector<float>& nk, const std::vector<float>& nq,
                          const std::vector<float>& nc, const std::vector<float>& cw, const std::vector<float>& st_in,
                          std::vector<float>& x_out, std::vector<float>& st_out) {
        x_out = x_in; st_out = st_in;
        const float inv_sq2048 = 1.0f / std::sqrt(2048.0f);
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                double sk = 0.0, sq = 0.0;
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    const float kv = pk[t * 8192u + s * 2048u + d];
                    const float qv = x_out[t * 8192u + s * 2048u + d];
                    sk += static_cast<double>(kv) * kv; sq += static_cast<double>(qv) * qv;
                }
                const float irk = 1.0f / std::sqrt(static_cast<float>(sk) / 2048.0f + 1e-6f);
                const float irq = 1.0f / std::sqrt(static_cast<float>(sq) / 2048.0f + 1e-6f);
                double dot = 0.0;
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    const uint32_t ch = s * 2048u + d;
                    const float kn = (pk[t * 8192u + ch] * irk) * (1.0f + nk[ch]);
                    const float qn = (x_out[t * 8192u + ch] * irq) * (1.0f + nq[ch]);
                    dot += static_cast<double>(kn) * qn;
                }
                const float gr = static_cast<float>(dot) * inv_sq2048;
                const float gs = std::sqrt(std::max(std::fabs(gr), 1e-6f)) * (gr > 0.0f ? 1.0f : (gr < 0.0f ? -1.0f : 0.0f));
                const float sg = sigmoid_f32(gs);
                double sgv = 0.0;
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    const float gv = sg * pv[t * 2048u + d];
                    sgv += static_cast<double>(gv) * gv;
                }
                const float irgv = 1.0f / std::sqrt(static_cast<float>(sgv) / 2048.0f + 1e-6f);
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    const uint32_t ch = s * 2048u + d;
                    const float gv  = sg * pv[t * 2048u + d];
                    const float gvn = (gv * irgv) * (1.0f + nc[ch]);
                    const float t0 = st_out[0u * 8192u + ch];
                    const float t1 = st_out[3u * 8192u + ch];
                    const float t2 = st_out[6u * 8192u + ch];
                    for (uint32_t k = 0u; k < 8u; ++k) st_out[k * 8192u + ch] = st_out[(k + 1u) * 8192u + ch];
                    st_out[8u * 8192u + ch] = gvn;
                    const float cs = cw[ch * 4u + 0u] * t0 + cw[ch * 4u + 1u] * t1 + cw[ch * 4u + 2u] * t2 + cw[ch * 4u + 3u] * gvn;
                    x_out[t * 8192u + ch] += gv + silu_f32(cs);
                }
            }
        }
    };

    for (uint32_t B : {3u, 9u, 64u, 256u}) {
        std::vector<float> x(B * 8192u), pk(B * 8192u), pv(B * 2048u);
        std::vector<float> nk(8192u), nq(8192u), nc(8192u), cw(8192u * 4u), st0(9u * 8192u);
        for (auto& v : x) v = nd(rng) * 0.5f;
        for (auto& v : pk) v = nd(rng) * 0.5f;
        for (auto& v : pv) v = nd(rng) * 0.5f;
        for (auto& v : nk) v = nd(rng) * 0.2f;
        for (auto& v : nq) v = nd(rng) * 0.2f;
        for (auto& v : nc) v = nd(rng) * 0.2f;
        for (auto& v : cw) v = nd(rng) * 0.25f;
        for (auto& v : st0) v = nd(rng) * 0.5f;

        std::vector<float> ref_x, ref_st;
        ple_cpu_ref(B, x, pk, pv, nk, nq, nc, cw, st0, ref_x, ref_st);

        runner.h2d(buf_x, x.data(), x.size() * 4u, 0u);
        runner.h2d(buf_w, pk.data(), pk.size() * 4u, 0u);
        runner.h2d(buf_y, pv.data(), pv.size() * 4u, 0u);
        runner.h2d(buf_qhi, nk.data(), nk.size() * 4u, 0u);
        runner.h2d(buf_qhi, nq.data(), nq.size() * 4u, 1u * 65536u);
        runner.h2d(buf_qhi, nc.data(), nc.size() * 4u, 2u * 65536u);
        runner.h2d(buf_qhi, cw.data(), cw.size() * 4u, 3u * 65536u);
        runner.h2d(buf_scl, st0.data(), st0.size() * 4u, 0u);

        PcPlePrefillGateConv pc{};
        pc.x_addr = buf_x.bda; pc.ple_key_addr = buf_w.bda; pc.ple_val_addr = buf_y.bda;
        pc.norm_key_w_addr = buf_qhi.bda; pc.norm_query_w_addr = buf_qhi.bda + 65536u;
        pc.norm_conv_w_addr = buf_qhi.bda + 2u * 65536u; pc.conv_w_addr = buf_qhi.bda + 3u * 65536u;
        pc.conv_state_in_addr = buf_scl.bda; pc.conv_state_out_addr = buf_scl.bda + 512u * 1024u;
        pc.seq_len = B; pc.norm_eps = 1e-6f; pc.flags = 0u;
        runner.dispatch_once(pipes.ple_prefill_gate_conv(), pc, 1u, 1u, 1u);

        std::vector<float> gx(ref_x.size()), gst(ref_st.size());
        runner.d2h(buf_x, gx.data(), gx.size() * 4u, 0u);
        runner.d2h(buf_scl, gst.data(), gst.size() * 4u, 512u * 1024u);
        const double mx = std::max(compute_stats(ref_x, gx).max_abs, compute_stats(ref_st, gst).max_abs);
        const bool ok = (mx <= 2e-5);
        std::printf("  [%s] PLE prefill gate+conv (B=%3u)     | max_abs=%.3e\n", ok ? "PASS" : "FAIL", B, mx);
        if (!ok) std::exit(1);

        // Multi-chunk 17 + 47 == 64 check!
        if (B == 64u) {
            runner.h2d(buf_x, x.data(), x.size() * 4u, 0u);
            runner.h2d(buf_scl, st0.data(), st0.size() * 4u, 0u);
            pc.seq_len = 17u;
            runner.dispatch_once(pipes.ple_prefill_gate_conv(), pc, 1u, 1u, 1u);
            pc.x_addr = buf_x.bda + 17ull * 8192u * 4u;
            pc.ple_key_addr = buf_w.bda + 17ull * 8192u * 4u;
            pc.ple_val_addr = buf_y.bda + 17ull * 2048u * 4u;
            pc.conv_state_in_addr = buf_scl.bda + 512u * 1024u;
            pc.conv_state_out_addr = buf_scl.bda;
            pc.seq_len = 47u;
            runner.dispatch_once(pipes.ple_prefill_gate_conv(), pc, 1u, 1u, 1u);
            runner.d2h(buf_x, gx.data(), gx.size() * 4u, 0u);
            runner.d2h(buf_scl, gst.data(), gst.size() * 4u, 0u);
            const double ms = std::max(compute_stats(ref_x, gx).max_abs, compute_stats(ref_st, gst).max_abs);
            const bool oks = (ms <= 2e-5);
            std::printf("  [%s] PLE split 17+47 == 64 handoff     | max_abs=%.3e\n", oks ? "PASS" : "FAIL", ms);
            if (!oks) std::exit(1);
        }
    }

    // ========================================================================
    // SECTION 3A: Cold-GDDR6 (> 96 MiB Pool Rotation) vs. Warm-IC (32 MiB MALL)
    // ========================================================================
    std::printf("\n=== Section 3A: Warm-IC vs. Cold-GDDR6 (> 96 MiB Rotation) WMMA Roofline ===\n");
    std::printf("| Kernel & Shape          |   M | Warm ms (TFLOPS)   | Cold ms (TFLOPS)   | Delta  |\n");
    std::printf("|-------------------------|-----|--------------------|--------------------|--------|\n");

    auto bench_warm_vs_cold = [&](const Q4PipelineEntry& pe, const char* name,
                                  uint32_t M, uint32_t N, uint32_t K,
                                  uint64_t w_stride, uint64_t qhi_stride, uint64_t scl_stride, uint32_t num_slots) {
        const double warm_us = runner.time_recorded_us(5, 32, [&](VkCommandBuffer c, int) {
            PcPrefillWmma pc{buf_x.bda, buf_w.bda, buf_qhi.bda, buf_scl.bda, buf_y.bda, M, N, K, 1.0f, 0u, 0u};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pe.pipeline);
            vkCmdPushConstants(c, pe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(c, (N + 63u) / 64u, (M + 63u) / 64u, 1u);
        });
        const int cold_iters = static_cast<int>(num_slots);
        const double cold_us = runner.time_recorded_us(2, cold_iters, [&](VkCommandBuffer c, int it) {
            const uint64_t slot = static_cast<uint64_t>(it) % num_slots;
            PcPrefillWmma pc{buf_x.bda, buf_w.bda + slot * w_stride,
                             qhi_stride ? (buf_qhi.bda + (slot % 32u) * qhi_stride) : 0u,
                             buf_scl.bda + (slot % 32u) * scl_stride, buf_y.bda, M, N, K, 1.0f, 0u, 0u};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pe.pipeline);
            vkCmdPushConstants(c, pe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(c, (N + 63u) / 64u, (M + 63u) / 64u, 1u);
        });
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const double w_tf = flops / (warm_us * 1e6);
        const double c_tf = flops / (cold_us * 1e6);
        const double pct  = 100.0 * (c_tf - w_tf) / std::max(w_tf, 1e-9);
        std::printf("| %-23s | %3u | %6.3f (%5.2f TF) | %6.3f (%5.2f TF) | %+5.1f%% |\n",
                    name, M, warm_us / 1000.0, w_tf, cold_us / 1000.0, c_tf, pct);
    };

    // Q8 [8192, 2048]: 16 MiB/slot x 7 slots = 112 MiB > 96 MiB
    for (uint32_t M : {256u, 512u}) {
        bench_warm_vs_cold(pipes.prefill_q8_wmma(), "Q8    [8192, 2048]", M, 8192u, 2048u, 16ull * 1024u * 1024u, 0u, 512u * 1024u, 7u);
    }
    // NVFP4 [512, 2048] & [2048, 512]: 0.5 MiB/slot x 224 slots = 112 MiB > 96 MiB
    for (uint32_t M : {16u, 32u, 64u, 128u}) {
        bench_warm_vs_cold(pipes.prefill_nvfp4_wmma(), "NVFP4 [ 512, 2048]", M, 512u, 2048u, 512u * 1024u, 0u, 64u * 1024u, 224u);
    }
    for (uint32_t M : {16u, 32u, 64u, 128u}) {
        bench_warm_vs_cold(pipes.prefill_nvfp4_wmma(), "NVFP4 [2048,  512]", M, 2048u, 512u, 512u * 1024u, 0u, 64u * 1024u, 224u);
    }
    // Q3 [512, 2048] & [2048, 512]: 0.25 MiB qlo + 0.125 MiB qhi + 0.0625 MiB scl; use 0.5 MiB aligned slot x 224 = 112 MiB > 96 MiB
    for (uint32_t M : {16u, 32u, 64u, 128u}) {
        bench_warm_vs_cold(pipes.prefill_q3_wmma(), "Q3    [ 512, 2048]", M, 512u, 2048u, 512u * 1024u, 128u * 1024u, 64u * 1024u, 224u);
    }
    for (uint32_t M : {16u, 32u, 64u, 128u}) {
        bench_warm_vs_cold(pipes.prefill_q3_wmma(), "Q3    [2048,  512]", M, 2048u, 512u, 512u * 1024u, 128u * 1024u, 64u * 1024u, 224u);
    }

    // ========================================================================
    // SECTION 3B: 24 MiB MoE Activation IC-Residency Under >= 96 MiB Cold Weight Streaming
    // ========================================================================
    std::printf("\n=== Section 3B: 24 MiB MoE Activation IC-Residency A/B (Default vs. SPIR-V Nontemporal) ===\n");
    {
        // Touch 8 MiB X (2048 x 2048 FP16) + 16 MiB Y (2048 x 2048 FP32) = 24 MiB activation working set
        // interleaved across 192 distinct cold NVFP4 expert weights (96 MiB of nibbles)!
        constexpr uint32_t M_EXP = 64u, N_EXP = 512u, K_EXP = 2048u, N_EXPERTS = 192u;
        auto run_ic_bench = [&](const Q4PipelineEntry& pe) {
            return runner.time_recorded_us(2, 1, [&](VkCommandBuffer c, int) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pe.pipeline);
                for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                    const uint64_t x_off = (static_cast<uint64_t>(e % 32u)) * M_EXP * K_EXP * 2u; // cycles across 8 MiB X
                    const uint64_t y_off = (static_cast<uint64_t>(e % 32u)) * M_EXP * 2048u * 4u; // cycles across 16 MiB Y
                    PcPrefillWmma pc{buf_x.bda + x_off,
                                     buf_w.bda + static_cast<uint64_t>(e) * 512u * 1024u,
                                     0u,
                                     buf_scl.bda + static_cast<uint64_t>(e % 192u) * 64u * 1024u,
                                     buf_y.bda + y_off,
                                     M_EXP, N_EXP, K_EXP, 1.0f, 0u, PREFILL_WMMA_FLAG_ACCUM_ADD};
                    vkCmdPushConstants(c, pe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                    vkCmdDispatch(c, (N_EXP + 63u) / 64u, (M_EXP + 63u) / 64u, 1u);
                }
            });
        };
        const double def_ms = run_ic_bench(pipes.prefill_nvfp4_wmma()) / 1000.0;
        const double flops_tot = static_cast<double>(N_EXPERTS) * 2.0 * M_EXP * N_EXP * K_EXP;
        std::printf("  Default cacheable loads : %.3f ms (%.2f TFLOPS across 192 cold experts + 24 MiB act)\n",
                    def_ms, flops_tot / (def_ms * 1e9));
        if (pipe_nvfp4_nt.pipeline != VK_NULL_HANDLE) {
            const double nt_ms = run_ic_bench(pipe_nvfp4_nt) / 1000.0;
            std::printf("  SPIR-V Nontemporal loads: %.3f ms (%.2f TFLOPS, delta=%+.1f%%)\n",
                        nt_ms, flops_tot / (nt_ms * 1e9), 100.0 * (def_ms - nt_ms) / def_ms);
            vkDestroyPipeline(vk.device(), pipe_nvfp4_nt.pipeline, nullptr);
            vkDestroyPipelineLayout(vk.device(), pipe_nvfp4_nt.layout, nullptr);
        }
    }

    std::printf("\nALL PHASE 2A SLICE 1 GATES PASSED!\n");
    return 0;
}
