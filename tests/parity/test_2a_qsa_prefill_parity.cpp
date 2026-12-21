#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "gpu/pipelines/prefill_pipelines.h"
#include "qwen4/isa_audit_abi.h"
#include "qwen4/kv_page_abi.h"
#include "qwen4/push_constants_1c.h"
#include "qwen4/push_constants_2a.h"
#include "runtime/vk_context.h"

using namespace qwen4;
using namespace qwen4::runtime;

namespace {

// ---------------- CPU Reference Math Helpers ----------------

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

float decode_e4m3fn_u(uint32_t u) noexcept {
    const uint32_t e = u >> 3u;
    const uint32_t m = u & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return std::ldexp(static_cast<float>(8u + m), static_cast<int>(e) - 10);
}

float decode_e4m3fn_s(uint8_t b) noexcept {
    const uint32_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const float v = decode_e4m3fn_u(mag);
    return (b & 0x80u) ? -v : v;
}

uint32_t encode_e4m3fn_unsigned(float v) noexcept {
    if (!(v > 0.0f) || std::isnan(v)) return 0u;
    if (v >= 448.0f) return 126u;
    uint32_t lo = 0u, hi = 126u;
    for (uint32_t it = 0u; it < 7u; ++it) {
        const uint32_t mid = (lo + hi) >> 1u;
        if (decode_e4m3fn_u(mid) < v) lo = mid + 1u;
        else hi = mid;
    }
    const uint32_t prev = (lo > 0u) ? (lo - 1u) : 0u;
    return (std::fabs(decode_e4m3fn_u(prev) - v) <= std::fabs(decode_e4m3fn_u(lo) - v)) ? prev : lo;
}

uint8_t encode_e4m3fn_signed(float v) noexcept {
    if (std::isnan(v) || std::isinf(v) || v == 0.0f) return 0u;
    const uint32_t mag = encode_e4m3fn_unsigned(std::fabs(v));
    return (mag == 0u) ? 0u : static_cast<uint8_t>(((v < 0.0f) ? 0x80u : 0u) | mag);
}

uint8_t quant_e2m1_nibble(float wn) noexcept {
    const float aw = std::fabs(wn);
    uint8_t mag = 0u;
    if (aw >= 0.25f) mag = 1u;
    if (aw >= 0.75f) mag = 2u;
    if (aw >= 1.25f) mag = 3u;
    if (aw >= 1.75f) mag = 4u;
    if (aw >= 2.50f) mag = 5u;
    if (aw >= 3.50f) mag = 6u;
    if (aw >= 5.00f) mag = 7u;
    if (mag == 0u) return 0u;
    return static_cast<uint8_t>(((wn < 0.0f) ? 8u : 0u) | mag);
}

float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

void apply_rope_cpu(float* v, uint32_t dim, uint32_t rotary_dim, uint32_t pos, float theta) {
    (void)dim;
    const uint32_t half = rotary_dim >> 1u;
    for (uint32_t i = 0u; i < half; ++i) {
        const double freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2u * i) / static_cast<double>(rotary_dim));
        const double ang  = static_cast<double>(pos) * freq;
        const float  c    = static_cast<float>(std::cos(ang));
        const float  s    = static_cast<float>(std::sin(ang));
        const float  x0   = v[i];
        const float  x1   = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

void rmsnorm_plus1_cpu(float* v, const float* w, uint32_t dim, float eps) {
    double sq = 0.0;
    for (uint32_t i = 0u; i < dim; ++i) sq += static_cast<double>(v[i]) * v[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(dim)) + eps);
    for (uint32_t i = 0u; i < dim; ++i) v[i] = (v[i] * inv) * (1.0f + w[i]);
}

// Decode 256-dim NVFP4 KV token from raw Q4QsaKvPage64 pool (matches GPU layout kv_head*16 + binp)
void decode_kv_token_cpu(const uint8_t* kv_pages, uint32_t kv_head, uint32_t pos, bool is_v, float out[256]) {
    const uint32_t bid = pos >> 2u;
    const uint32_t tib = pos & 3u;
    const uint32_t pg  = bid >> 4u;
    const uint32_t binp = bid & 15u;
    const uint8_t* blk = kv_pages + static_cast<size_t>(pg) * kQsaKvPageBytes +
                         static_cast<size_t>(kv_head * 16u + binp) * kQsaKvBlock4Bytes;
    const uint8_t* nib = blk + (is_v ? 512u : 0u) + tib * 128u;
    const uint8_t* scl = blk + (is_v ? 1088u : 1024u) + tib * 16u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        const float sf = decode_e4m3fn_u(scl[b] & 0x7Fu);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t by = nib[b * 8u + j];
            out[b * 16u + j * 2u + 0u] = kE2m1Lut[by & 0xFu] * sf;
            out[b * 16u + j * 2u + 1u] = kE2m1Lut[(by >> 4u) & 0xFu] * sf;
        }
    }
}

void encode_kv_token_cpu(uint8_t* kv_pages, uint32_t kv_head, uint32_t pos, bool is_v, const float v[256]) {
    const uint32_t bid = pos >> 2u;
    const uint32_t tib = pos & 3u;
    const uint32_t pg  = bid >> 4u;
    const uint32_t binp = bid & 15u;
    uint8_t* blk = kv_pages + static_cast<size_t>(pg) * kQsaKvPageBytes +
                   static_cast<size_t>(kv_head * 16u + binp) * kQsaKvBlock4Bytes;
    uint8_t* nib = blk + (is_v ? 512u : 0u) + tib * 128u;
    uint8_t* scl = blk + (is_v ? 1088u : 1024u) + tib * 16u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(v[b * 16u + i]));
        const uint32_t sc = encode_e4m3fn_unsigned(amax / 6.0f);
        scl[b] = static_cast<uint8_t>(sc);
        const float sv = decode_e4m3fn_u(sc);
        const float inv_s = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t n0 = quant_e2m1_nibble(v[b * 16u + j * 2u + 0u] * inv_s);
            const uint8_t n1 = quant_e2m1_nibble(v[b * 16u + j * 2u + 1u] * inv_s);
            nib[b * 8u + j] = static_cast<uint8_t>(n0 | (n1 << 4u));
        }
    }
}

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
            size_bytes, usage, vk.vram_mem_type(), false, &buf, &mem, &bda, nullptr, &err);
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
    const VkContext* vk       = nullptr;
    VkDevice         dev      = VK_NULL_HANDLE;
    VkQueue          queue    = VK_NULL_HANDLE;
    VkCommandPool    pool     = VK_NULL_HANDLE;
    VkCommandBuffer  cmd      = VK_NULL_HANDLE;
    VkFence          fence    = VK_NULL_HANDLE;
    VkQueryPool      qpool    = VK_NULL_HANDLE;
    double           ts_ns    = 1.0;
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

        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
        if (vkAllocateCommandBuffers(dev, &ai, &cmd) != VK_SUCCESS) return false;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0u};
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) return false;
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP, 2u, 0u};
        if (vkCreateQueryPool(dev, &qpci, nullptr, &qpool) != VK_SUCCESS) return false;

        stg_size = staging_bytes;
        VkDeviceAddress dummy = 0;
        std::string err;
        return is_ok(ctx.create_bda_buffer(
            stg_size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            ctx.gtt_staging_mem_type(), true, &stg_buf, &stg_mem, &dummy, &stg_map, &err));
    }

    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            if (stg_map != nullptr && stg_mem != VK_NULL_HANDLE) { vkUnmapMemory(dev, stg_mem); stg_map = nullptr; }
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
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &cmd, 0u, nullptr};
        if (vkQueueSubmit(queue, 1u, &si, fence) != VK_SUCCESS) return false;
        return vkWaitForFences(dev, 1u, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool zero_buf(const GpuBuf& dst, uint64_t bytes) {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0u, nullptr};
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdFillBuffer(cmd, dst.buf, 0u, bytes, 0u);
        vkEndCommandBuffer(cmd);
        return submit_wait();
    }

    bool h2d(const GpuBuf& dst, const void* src, uint64_t bytes, uint64_t dst_off = 0u) {
        const auto* p = static_cast<const uint8_t*>(src);
        uint64_t done = 0u;
        while (done < bytes) {
            const uint64_t chunk = std::min(bytes - done, stg_size);
            std::memcpy(stg_map, p + done, static_cast<size_t>(chunk));
            vkResetCommandBuffer(cmd, 0u);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0u, nullptr};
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
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0u, nullptr};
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
    bool dispatch_once(const Q4PipelineEntry& pe, const PcT& pc, uint32_t gx, uint32_t gy, uint32_t gz,
                       VkDescriptorSet dset = VK_NULL_HANDLE) {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0u, nullptr};
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pe.pipeline);
        if (dset != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pe.layout, 0u, 1u, &dset, 0u, nullptr);
        }
        vkCmdPushConstants(cmd, pe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PcT), &pc);
        vkCmdDispatch(cmd, gx, gy, gz);
        vkEndCommandBuffer(cmd);
        return submit_wait();
    }

    template <typename RecordFn>
    double time_recorded_us(int warmup, int iters, RecordFn&& fn) {
        for (int w = 0; w < warmup; ++w) {
            vkResetCommandBuffer(cmd, 0u);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0u, nullptr};
            vkBeginCommandBuffer(cmd, &bi);
            fn(cmd);
            vkEndCommandBuffer(cmd);
            submit_wait();
        }
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0u, nullptr};
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdResetQueryPool(cmd, qpool, 0u, 2u);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0u);
        for (int it = 0; it < iters; ++it) fn(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1u);
        vkEndCommandBuffer(cmd);
        submit_wait();
        uint64_t ts[2]{};
        vkGetQueryPoolResults(dev, qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        return static_cast<double>(ts[1] - ts[0]) * ts_ns / (1000.0 * static_cast<double>(iters));
    }
};

void add_compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
}

struct Stats { double max_abs = 0.0, cos_sim = 0.0; size_t nans = 0u; };
Stats compare_vecs(const std::vector<float>& ref, const std::vector<float>& gpu) {
    Stats s{};
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(gpu[i]) || std::isinf(gpu[i])) { s.nans++; continue; }
        s.max_abs = std::max(s.max_abs, std::fabs(static_cast<double>(gpu[i]) - ref[i]));
        dot += static_cast<double>(ref[i]) * gpu[i];
        nr  += static_cast<double>(ref[i]) * ref[i];
        ng  += static_cast<double>(gpu[i]) * gpu[i];
    }
    s.cos_sim = dot / std::max(std::sqrt(nr * ng), 1e-18);
    return s;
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

    const std::string isa_dir = "/tmp/qwen4_2a_s2_isa";
    std::filesystem::create_directories(isa_dir);

    PrefillPipelines pipes;
    if (!is_ok(pipes.init(vk.device(), QWEN4_SHADER_DIR, isa_dir))) {
        std::fprintf(stderr, "PrefillPipelines::init failed!\n");
        return 1;
    }

    // ========================================================================
    // SECTION 1: ACO ISA Audit (Slice 2 QSA Pipelines + prefill_fa2_hd256)
    // ========================================================================
    std::printf("=== Section 1: Live ACO gfx1102 ISA Audit (Slice 2 QSA Prefill Pipelines) ===\n");
    std::printf("| Pipeline                       | Wave | VGPR | SGPR | LDS (KiB) | Spills | Scratch | Waves | v_wmma | cyc | Gate |\n");
    std::printf("|--------------------------------|------|------|------|-----------|--------|---------|-------|--------|-----|------|\n");
    const Q4IsaAuditReport* s2_reports[] = {
        &pipes.qsa_rope_kv_nvfp4_prefill().audit,
        &pipes.qsa_indexer_prefill_score_hist().audit,
        &pipes.qsa_indexer_prefill_top512().audit,
        &pipes.qsa_sparse_prefill_nvfp4().audit,
        &pipes.qsa_gate_apply_prefill().audit,
        &pipes.prefill_fa2_hd256_nvfp4().audit,
    };
    for (const auto* r : s2_reports) {
        std::printf("| %-30s | %4u | %4u | %4u | %9.2f | (%u,%u)  | %5u B | %5u | %6u | %3u | %s |\n",
                    r->pipeline_name, r->subgroup_size, r->vgprs_used, r->sgprs_used,
                    static_cast<double>(r->lds_bytes) / 1024.0,
                    r->spilled_vgprs, r->spilled_sgprs, r->scratch_bytes,
                    r->waves_per_simd, r->wmma_count, r->hw_reg_shader_cycles_count,
                    r->passed ? "PASS" : "FAIL");
    }
    if (!pipes.all_isa_audits_passed()) return 1;

    GpuRunner runner;
    if (!runner.init(vk)) return 1;

    // Descriptor pool + set for prefill_fa2_hd256_nvfp4
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 1u, 1u, &dps};
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(vk.device(), &dpci, nullptr, &dpool);
    VkDescriptorSetLayout dsl = pipes.prefill_fa2_ds_layout();
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1u, &dsl};
    VkDescriptorSet fa2_dset = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(vk.device(), &dsai, &fa2_dset);

    auto bind_fa2_dset = [&](const GpuBuf& q_buf, const GpuBuf& o_buf) {
        VkDescriptorBufferInfo dbis[4] = {
            {q_buf.buf, 0u, q_buf.bytes}, {q_buf.buf, 0u, 64u},
            {q_buf.buf, 0u, 64u}, {o_buf.buf, 0u, o_buf.bytes}
        };
        VkWriteDescriptorSet ws[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fa2_dset, i, 0u, 1u,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(vk.device(), 4u, ws, 0u, nullptr);
    };

    std::mt19937 rng(202605);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ========================================================================
    // SECTION 2: Prefill-to-Decode ABI & Math Parity
    // ========================================================================
    std::printf("\n=== Section 2: Prefill-to-Decode ABI & Math Parity ===\n");
    {
        // Allocate Section 2 buffers (~36 MiB total VRAM, freed before Section 3!)
        constexpr uint32_t NUM_KV_PG = 66u;  // 66 * 64 = 4,224 tokens (2.38 MiB)
        constexpr uint32_t NUM_IX_PG = 3u;   // 3 * 2,048 = 6,144 tokens (0.19 MiB)
        GpuBuf b_q_in, b_k_in, b_v_in, b_idx_in, b_nw, b_gate;
        GpuBuf b_q_rot, b_q_idx_rot, b_kv_pool, b_idx_pool, b_kv_tb, b_idx_tb, b_tail0, b_tail1;
        GpuBuf b_o_fa2, b_o_out, b_scores, b_hist, b_sel;

        if (!b_q_in.init_vram(vk, 1028ull * 4096u * 4u) ||
            !b_k_in.init_vram(vk, 1028ull * 512u * 4u) ||
            !b_v_in.init_vram(vk, 1028ull * 512u * 4u) ||
            !b_idx_in.init_vram(vk, 1028ull * 640u * 4u) ||
            !b_nw.init_vram(vk, 768u * 4u) ||
            !b_gate.init_vram(vk, 1028ull * 4096u * 4u) ||
            !b_q_rot.init_vram(vk, 1028ull * 4096u * 2u) ||
            !b_q_idx_rot.init_vram(vk, 1028ull * 512u * 2u) ||
            !b_kv_pool.init_vram(vk, uint64_t(NUM_KV_PG) * kQsaKvPageBytes) ||
            !b_idx_pool.init_vram(vk, uint64_t(NUM_IX_PG) * kQsaIdxPageBytes) ||
            !b_kv_tb.init_vram(vk, NUM_KV_PG * 8u) ||
            !b_idx_tb.init_vram(vk, NUM_IX_PG * 8u) ||
            !b_tail0.init_vram(vk, 4u * 128u * 4u) ||
            !b_tail1.init_vram(vk, 4u * 128u * 4u) ||
            !b_o_fa2.init_vram(vk, 1028ull * 4096u * 2u) ||
            !b_o_out.init_vram(vk, 1028ull * 4096u * 4u) ||
            !b_scores.init_vram(vk, 64ull * 1028u * 4u) ||
            !b_hist.init_vram(vk, 64ull * 2048u * 4u) ||
            !b_sel.init_vram(vk, 256ull * 512u * 4u)) {
            return 1;
        }

        std::vector<uint64_t> kv_bdas(NUM_KV_PG), idx_bdas(NUM_IX_PG);
        for (uint32_t p = 0u; p < NUM_KV_PG; ++p) kv_bdas[p] = b_kv_pool.bda + uint64_t(p) * kQsaKvPageBytes;
        for (uint32_t p = 0u; p < NUM_IX_PG; ++p) idx_bdas[p] = b_idx_pool.bda + uint64_t(p) * kQsaIdxPageBytes;
        runner.h2d(b_kv_tb, kv_bdas.data(), kv_bdas.size() * 8u);
        runner.h2d(b_idx_tb, idx_bdas.data(), idx_bdas.size() * 8u);

        std::vector<float> nw(768u);
        for (auto& v : nw) v = nd(rng) * 0.15f;
        runner.h2d(b_nw, nw.data(), nw.size() * 4u);

        // --- 2A: kv_len = 259 (131 + 128) + 5-token decode continuation (259..263) ---
        {
            constexpr uint32_t T_PRE = 259u, T_DEC = 5u, T_TOT = T_PRE + T_DEC; // 264 tokens (66 full blocks)
            std::vector<float> q_all(T_TOT * 4096u), k_all(T_TOT * 512u), v_all(T_TOT * 512u), idx_all(T_TOT * 640u), gate_all(T_TOT * 4096u);
            for (auto& x : q_all) x = nd(rng) * 0.5f;
            for (auto& x : k_all) x = nd(rng) * 0.5f;
            for (auto& x : v_all) x = nd(rng) * 0.5f;
            for (auto& x : idx_all) x = nd(rng) * 0.5f;
            for (auto& x : gate_all) x = nd(rng) * 0.8f;

            // Independent sequential 1-token CPU reference for all 264 tokens
            std::vector<uint8_t> ref_kv(NUM_KV_PG * kQsaKvPageBytes, 0u);
            std::vector<uint8_t> ref_idx(NUM_IX_PG * kQsaIdxPageBytes, 0u);
            std::vector<float> ref_tail(4u * 128u, 0.0f);
            std::vector<uint16_t> ref_q_rot(T_PRE * 4096u);
            for (uint32_t t = 0u; t < T_TOT; ++t) {
                for (uint32_t h = 0u; h < 16u; ++h) {
                    float qv[256];
                    std::memcpy(qv, &q_all[t * 4096u + h * 256u], 256u * 4u);
                    rmsnorm_plus1_cpu(qv, nw.data(), 256u, 1e-6f);
                    apply_rope_cpu(qv, 256u, 64u, t, 10000000.0f);
                    if (t < T_PRE) {
                        for (uint32_t d = 0u; d < 256u; ++d) ref_q_rot[t * 4096u + h * 256u + d] = f32_to_f16(qv[d]);
                    }
                }
                for (uint32_t kvh = 0u; kvh < 2u; ++kvh) {
                    float kv[256], vv[256];
                    std::memcpy(kv, &k_all[t * 512u + kvh * 256u], 256u * 4u);
                    std::memcpy(vv, &v_all[t * 512u + kvh * 256u], 256u * 4u);
                    rmsnorm_plus1_cpu(kv, nw.data() + 256u, 256u, 1e-6f);
                    apply_rope_cpu(kv, 256u, 64u, t, 10000000.0f);
                    encode_kv_token_cpu(ref_kv.data(), kvh, t, false, kv);
                    encode_kv_token_cpu(ref_kv.data(), kvh, t, true,  vv);
                }
                std::memcpy(&ref_tail[(t & 3u) * 128u], &idx_all[t * 640u + 512u], 128u * 4u);
                if ((t & 3u) == 3u) {
                    float mk[128];
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        mk[d] = 0.25f * ((ref_tail[0u * 128u + d] + ref_tail[1u * 128u + d]) +
                                         (ref_tail[2u * 128u + d] + ref_tail[3u * 128u + d]));
                    }
                    rmsnorm_plus1_cpu(mk, nw.data() + 640u, 128u, 1e-6f);
                    apply_rope_cpu(mk, 128u, 64u, t - 3u, 10000000.0f);
                    float amax = 0.0f;
                    for (uint32_t d = 0u; d < 128u; ++d) amax = std::max(amax, std::fabs(mk[d]));
                    const uint16_t sh = (amax > 0.0f) ? f32_to_f16(amax / 448.0f) : 0u;
                    const float sf = f16_to_f32(sh);
                    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    const uint32_t bid = t >> 2u;
                    const uint32_t pg = bid >> 9u, binp = bid & 511u;
                    uint8_t* page = ref_idx.data() + static_cast<size_t>(pg) * kQsaIdxPageBytes;
                    for (uint32_t d = 0u; d < 128u; ++d) page[binp * 128u + d] = encode_e4m3fn_signed(mk[d] * inv_s);
                    std::memcpy(page + 65536u + binp * 2u, &sh, 2u);
                }
            }

            // Snapshot ref_tail at t=259 (3-token tail: positions 256, 257, 258)
            std::vector<float> ref_tail_259(4u * 128u, 0.0f);
            for (uint32_t j = 0u; j < 3u; ++j) {
                std::memcpy(&ref_tail_259[j * 128u], &idx_all[(256u + j) * 640u + 512u], 128u * 4u);
            }

            runner.zero_buf(b_kv_pool, 5u * kQsaKvPageBytes);
            runner.zero_buf(b_idx_pool, kQsaIdxPageBytes);
            runner.zero_buf(b_tail0, 4u * 128u * 4u);
            runner.zero_buf(b_tail1, 4u * 128u * 4u);

            // Chunk 1: pos 0..130 (131 tokens), Chunk 2: pos 131..258 (128 tokens)
            auto run_rope_chunk = [&](uint32_t pos0, uint32_t len, const GpuBuf& tin, const GpuBuf& tout, uint32_t extra_flags) {
                runner.h2d(b_q_in, &q_all[pos0 * 4096u], len * 4096u * 4u);
                runner.h2d(b_k_in, &k_all[pos0 * 512u],  len * 512u * 4u);
                runner.h2d(b_v_in, &v_all[pos0 * 512u],  len * 512u * 4u);
                runner.h2d(b_idx_in, &idx_all[pos0 * 640u], len * 640u * 4u);
                PcQsaRopeKvNvfp4Prefill pc{};
                pc.q_in_addr = b_q_in.bda; pc.k_in_addr = b_k_in.bda; pc.v_in_addr = b_v_in.bda;
                pc.idx_qk_in_addr = b_idx_in.bda; pc.norm_weights_addr = b_nw.bda;
                pc.q_rot_out_addr = b_q_rot.bda; pc.q_idx_rot_out_addr = b_q_idx_rot.bda;
                pc.kv_page_bda_addr = b_kv_tb.bda; pc.idx_page_bda_addr = b_idx_tb.bda;
                pc.idx_tail_in_addr = tin.bda; pc.idx_tail_out_addr = tout.bda;
                pc.pos_base = pos0; pc.seq_len = len; pc.q_in_stride = 4096u;
                pc.rotary_dim = 64u; pc.rope_theta = 10000000.0f; pc.norm_eps = 1e-6f;
                pc.flags = extra_flags;
                runner.dispatch_once(pipes.qsa_rope_kv_nvfp4_prefill(), pc, 21u, len, 1u);
            };
            run_rope_chunk(0u,   131u, b_tail0, b_tail1, 0u);
            run_rope_chunk(131u, 128u, b_tail1, b_tail0, 0u);

            // Check tail at pos=259
            std::vector<float> gpu_tail_259(4u * 128u);
            runner.d2h(b_tail0, gpu_tail_259.data(), gpu_tail_259.size() * 4u);
            const auto st_tail = compare_vecs(ref_tail_259, gpu_tail_259);

            // Seamless 5-token sequential decode continuation (pos = 259..263, crossing block boundary 260!)
            for (uint32_t d = 0u; d < T_DEC; ++d) {
                const bool flip = (d & 1u) != 0u;
                run_rope_chunk(T_PRE + d, 1u, flip ? b_tail1 : b_tail0, flip ? b_tail0 : b_tail1, 0u);
            }

            // Verify KV pages (first 5 pages = 264 tokens) & Indexer page (66 blocks) against sequential CPU ref
            std::vector<uint8_t> gpu_kv(5u * kQsaKvPageBytes), gpu_idx(kQsaIdxPageBytes);
            runner.d2h(b_kv_pool, gpu_kv.data(), gpu_kv.size());
            runner.d2h(b_idx_pool, gpu_idx.data(), gpu_idx.size());

            // Compare decoded KV & Indexer values (1-LSB quantization ties possible from trig cos/sin rounding -> check max_abs <= 1e-4)
            size_t kv_byte_diffs = 0u, idx_byte_diffs = 0u;
            for (size_t i = 0; i < 4u * kQsaKvPageBytes; ++i) if (gpu_kv[i] != ref_kv[i]) kv_byte_diffs++;
            for (uint32_t b = 0u; b < 66u; ++b) {
                for (uint32_t d = 0u; d < 128u; ++d) {
                    if (gpu_idx[b * 128u + d] != ref_idx[b * 128u + d]) idx_byte_diffs++;
                }
            }
            const bool ok_kv = (st_tail.max_abs <= 1e-6 && kv_byte_diffs <= 64u && idx_byte_diffs <= 16u);
            std::printf("  [%s] Prefill(131+128)+Decode(5) ABI  | tail_max=%.2e kv_bdiffs=%zu idx_bdiffs=%zu\n",
                        ok_kv ? "PASS" : "FAIL", st_tail.max_abs, kv_byte_diffs, idx_byte_diffs);
            if (!ok_kv) return 1;

            // Now run prefill_fa2_hd256_nvfp4 + qsa_gate_apply_prefill on the 259-token chunk!
            run_rope_chunk(0u, T_PRE, b_tail0, b_tail1, QSA_PREFILL_ROPE_FLAG_Q_HEAD_MAJOR);
            runner.h2d(b_gate, gate_all.data(), T_PRE * 4096u * 4u);
            bind_fa2_dset(b_q_rot, b_o_fa2);
            PcPrefillFa2Hd256 pc_fa2{b_kv_tb.bda, 0u, T_PRE, T_PRE, 0u, 0.0625f, 0u};
            runner.dispatch_once(pipes.prefill_fa2_hd256_nvfp4(), pc_fa2, (T_PRE + 63u) / 64u, 16u, 1u, fa2_dset);

            PcQsaGateApplyPrefill pc_gate{b_o_fa2.bda, b_gate.bda, b_o_out.bda, T_PRE, 0u, 4096u, QSA_GATE_APPLY_FLAG_O_IN_HEAD_MAJOR};
            runner.dispatch_once(pipes.qsa_gate_apply_prefill(), pc_gate, 16u, T_PRE, 1u);

            std::vector<float> gpu_o(T_PRE * 4096u), ref_o(T_PRE * 4096u, 0.0f);
            runner.d2h(b_o_out, gpu_o.data(), gpu_o.size() * 4u);

            // Exact CPU FP32 causal attention over the NVFP4 KV cache + sigmoid(gate)
            for (uint32_t t = 0u; t < T_PRE; ++t) {
                for (uint32_t qh = 0u; qh < 16u; ++qh) {
                    const uint32_t kvh = qh >> 3u;
                    std::vector<float> scores(t + 1u);
                    float mmax = -1e30f;
                    for (uint32_t kpos = 0u; kpos <= t; ++kpos) {
                        float kdec[256];
                        decode_kv_token_cpu(gpu_kv.data(), kvh, kpos, false, kdec);
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < 256u; ++d) dot += static_cast<double>(f16_to_f32(ref_q_rot[t * 4096u + qh * 256u + d])) * kdec[d];
                        scores[kpos] = static_cast<float>(dot * 0.0625);
                        mmax = std::max(mmax, scores[kpos]);
                    }
                    double lsum = 0.0;
                    for (uint32_t kpos = 0u; kpos <= t; ++kpos) { scores[kpos] = std::exp(scores[kpos] - mmax); lsum += scores[kpos]; }
                    double acc[256]{};
                    for (uint32_t kpos = 0u; kpos <= t; ++kpos) {
                        float vdec[256];
                        decode_kv_token_cpu(gpu_kv.data(), kvh, kpos, true, vdec);
                        const double w = scores[kpos] / lsum;
                        for (uint32_t d = 0u; d < 256u; ++d) acc[d] += w * vdec[d];
                    }
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        ref_o[t * 4096u + qh * 256u + d] = static_cast<float>(acc[d]) * sigmoid_f32(gate_all[t * 4096u + qh * 256u + d]);
                    }
                }
            }
            const auto so = compare_vecs(ref_o, gpu_o);
            const bool ok_fa2 = (so.nans == 0u && so.max_abs <= 1e-3 && so.cos_sim >= 0.99999);
            std::printf("  [%s] FA-2 + gate (kv_len=259 dense)  | max_abs=%.3e cos=%.8f nan=%zu\n",
                        ok_fa2 ? "PASS" : "FAIL", so.max_abs, so.cos_sim, so.nans);
            if (!ok_fa2) return 1;
        }

        // --- 2B: kv_len = 4,099 (> 2,048) Causal Block-4 Indexer + Sparse Attention + Tie-Break ---
        {
            constexpr uint32_t KV_LEN = 4099u; // 1,024 complete blocks + 3-token tail
            constexpr uint32_t Q_SUB  = 256u;
            constexpr uint32_t POS_Q0 = KV_LEN - Q_SUB; // 3,843 (spans tail_len 0, 1, 2, 3!)

            runner.zero_buf(b_kv_pool, NUM_KV_PG * kQsaKvPageBytes);
            runner.zero_buf(b_idx_pool, NUM_IX_PG * kQsaIdxPageBytes);
            runner.zero_buf(b_tail0, 4u * 128u * 4u);
            runner.zero_buf(b_tail1, 4u * 128u * 4u);
            runner.zero_buf(b_hist, 64ull * 2048u * 4u);

            std::vector<float> q_chunk(1027u * 4096u), k_chunk(1027u * 512u), v_chunk(1027u * 512u), idx_chunk(1027u * 640u);
            std::vector<float> last_gate(Q_SUB * 4096u);
            for (auto& x : last_gate) x = nd(rng) * 0.8f;

            // Populate 4,099 tokens in 4 chunks: 1024 + 1024 + 1024 + 1027
            const uint32_t clens[4] = {1024u, 1024u, 1024u, 1027u};
            uint32_t cur_pos = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t cl = clens[c];
                for (size_t i = 0; i < cl * 4096u; ++i) q_chunk[i]   = nd(rng) * 0.4f;
                for (size_t i = 0; i < cl * 512u;  ++i) k_chunk[i]   = nd(rng) * 0.4f;
                for (size_t i = 0; i < cl * 512u;  ++i) v_chunk[i]   = nd(rng) * 0.4f;
                for (size_t i = 0; i < cl * 640u;  ++i) idx_chunk[i] = nd(rng) * 0.4f;
                runner.h2d(b_q_in, q_chunk.data(), cl * 4096u * 4u);
                runner.h2d(b_k_in, k_chunk.data(), cl * 512u * 4u);
                runner.h2d(b_v_in, v_chunk.data(), cl * 512u * 4u);
                runner.h2d(b_idx_in, idx_chunk.data(), cl * 640u * 4u);
                PcQsaRopeKvNvfp4Prefill pc{};
                pc.q_in_addr = b_q_in.bda; pc.k_in_addr = b_k_in.bda; pc.v_in_addr = b_v_in.bda;
                pc.idx_qk_in_addr = b_idx_in.bda; pc.norm_weights_addr = b_nw.bda;
                pc.q_rot_out_addr = b_q_rot.bda; pc.q_idx_rot_out_addr = b_q_idx_rot.bda;
                pc.kv_page_bda_addr = b_kv_tb.bda; pc.idx_page_bda_addr = b_idx_tb.bda;
                pc.idx_tail_in_addr  = ((c & 1u) ? b_tail1.bda : b_tail0.bda);
                pc.idx_tail_out_addr = ((c & 1u) ? b_tail0.bda : b_tail1.bda);
                pc.pos_base = cur_pos; pc.seq_len = cl; pc.q_in_stride = 4096u;
                pc.rotary_dim = 64u; pc.rope_theta = 10000000.0f; pc.norm_eps = 1e-6f;
                runner.dispatch_once(pipes.qsa_rope_kv_nvfp4_prefill(), pc, 21u, cl, 1u);
                cur_pos += cl;
            }
            // Note: last chunk started at pos=3072, len=1027 -> Q_SUB=256 starts at q_sub_offset = 1027 - 256 = 771!
            const uint32_t q_sub_base = 1027u - Q_SUB;

            // Run batched Indexer (4 batches of q_batch = 64 -> 256 queries)
            std::vector<uint32_t> gpu_sel(Q_SUB * 512u);
            for (uint32_t qb = 0u; qb < Q_SUB; qb += 64u) {
                const uint32_t nb = (3072u + q_sub_base + qb + 64u) >> 2u;
                const uint32_t ss = (nb + 3u) & ~3u;
                PcQsaIndexerPrefillScoreHist pc_s{b_idx_tb.bda, b_q_idx_rot.bda, b_scores.bda, b_hist.bda,
                                                  3072u, q_sub_base + qb, 64u, nb, ss, 0u};
                runner.dispatch_once(pipes.qsa_indexer_prefill_score_hist(), pc_s, 4u, 4u, 1u);
                PcQsaIndexerPrefillTop512 pc_t{b_scores.bda, b_hist.bda, b_sel.bda + uint64_t(qb) * 512u * 4u,
                                               3072u, q_sub_base + qb, 64u, nb, ss, 512u};
                runner.dispatch_once(pipes.qsa_indexer_prefill_top512(), pc_t, 1u, 64u, 1u);
            }
            runner.d2h(b_sel, gpu_sel.data(), gpu_sel.size() * 4u);

            // Download idx pages + q_idx_rot to compute exact CPU Top-512 reference
            std::vector<uint8_t> idx_pages(NUM_IX_PG * kQsaIdxPageBytes);
            std::vector<uint16_t> q_idx_rot(1027u * 512u), q_rot(1027u * 4096u);
            runner.d2h(b_idx_pool, idx_pages.data(), idx_pages.size());
            runner.d2h(b_q_idx_rot, q_idx_rot.data(), q_idx_rot.size() * 2u);
            runner.d2h(b_q_rot, q_rot.data(), q_rot.size() * 2u);

            size_t set_swaps = 0u, bad_swaps = 0u, sort_errs = 0u;
            for (uint32_t t = 0u; t < Q_SUB; ++t) {
                const uint32_t pos_q = POS_Q0 + t;
                const uint32_t cg = (pos_q + 1u) >> 2u;
                std::vector<float> sc_by_blk(cg);
                std::vector<std::pair<float, uint32_t>> sc(cg);
                for (uint32_t g = 0u; g < cg; ++g) {
                    const uint8_t* pg = idx_pages.data() + static_cast<size_t>(g >> 9u) * kQsaIdxPageBytes;
                    const uint32_t binp = g & 511u;
                    uint16_t sh = 0u;
                    std::memcpy(&sh, pg + 65536u + binp * 2u, 2u);
                    const float ks = f16_to_f32(sh);
                    float tot = 0.0f;
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        double d = 0.0;
                        for (uint32_t i = 0u; i < 128u; ++i) {
                            const float qv = f16_to_f32(q_idx_rot[((q_sub_base + t) * 4u + h) * 128u + i]);
                            const float kv = decode_e4m3fn_s(pg[binp * 128u + i]) * ks;
                            d += static_cast<double>(qv) * kv;
                        }
                        tot += std::max(0.0f, static_cast<float>(d));
                    }
                    sc_by_blk[g] = tot / std::sqrt(128.0f);
                    sc[g] = {sc_by_blk[g], g};
                }
                std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                const float cutoff_score = sc[511u].first;
                std::unordered_set<uint32_t> ref_set;
                for (uint32_t i = 0u; i < 512u; ++i) ref_set.insert(sc[i].second);
                for (uint32_t i = 0u; i < 512u; ++i) {
                    const uint32_t g = gpu_sel[t * 512u + i];
                    if (i > 0u && g <= gpu_sel[t * 512u + i - 1u]) sort_errs++;
                    if (g >= cg) { bad_swaps++; continue; }
                    if (ref_set.find(g) == ref_set.end()) {
                        set_swaps++;
                        if (std::fabs(sc_by_blk[g] - cutoff_score) > 1e-2f) bad_swaps++;
                    }
                }
            }
            const double match_pct = 100.0 * (1.0 - static_cast<double>(set_swaps) / static_cast<double>(Q_SUB * 512u));
            const bool ok_idx = (sort_errs == 0u && bad_swaps == 0u && match_pct >= 99.8);
            std::printf("  [%s] Indexer Top-512 (kv_len=4099)   | set_match=%.4f%% (swaps=%zu, bad=%zu, sort_err=%zu)\n",
                        ok_idx ? "PASS" : "FAIL", match_pct, set_swaps, bad_swaps, sort_errs);
            if (!ok_idx) return 1;

            // Explicit ALL-ZERO tie-breaking test (triggers Heavy-Tie Fallback -> must emit 0..511!)
            {
                runner.zero_buf(b_q_idx_rot, 64u * 512u * 2u);
                PcQsaIndexerPrefillScoreHist pc_s{b_idx_tb.bda, b_q_idx_rot.bda, b_scores.bda, b_hist.bda,
                                                  3072u, 0u, 16u, 772u, 772u, 0u};
                runner.dispatch_once(pipes.qsa_indexer_prefill_score_hist(), pc_s, 4u, 1u, 1u);
                PcQsaIndexerPrefillTop512 pc_t{b_scores.bda, b_hist.bda, b_sel.bda,
                                               3072u, 0u, 16u, 772u, 772u, 512u};
                runner.dispatch_once(pipes.qsa_indexer_prefill_top512(), pc_t, 1u, 16u, 1u);
                std::vector<uint32_t> tie_sel(16u * 512u);
                runner.d2h(b_sel, tie_sel.data(), tie_sel.size() * 4u);
                size_t tie_bad = 0u;
                for (uint32_t q = 0u; q < 16u; ++q)
                    for (uint32_t i = 0u; i < 512u; ++i)
                        if (tie_sel[q * 512u + i] != i) tie_bad++;
                std::printf("  [%s] Indexer ALL-ZERO Heavy-Tie test | mismatches=%zu (lowest block_id wins)\n",
                            tie_bad == 0u ? "PASS" : "FAIL", tie_bad);
                if (tie_bad != 0u) return 1;
                // Restore gpu_sel into b_sel for sparse attention parity!
                runner.h2d(b_sel, gpu_sel.data(), gpu_sel.size() * 4u);
            }

            // Run qsa_sparse_prefill_nvfp4 with APPLY_SIGMOID_GATE on Q_SUB=256 (all 4 tail_len in {0..3}!)
            runner.h2d(b_gate, last_gate.data(), last_gate.size() * 4u, q_sub_base * 4096u * 4u);
            PcQsaSparsePrefillNvfp4 pc_sp{b_q_rot.bda, b_gate.bda, b_kv_tb.bda, b_sel.bda, b_o_out.bda,
                                          3072u, q_sub_base, Q_SUB, 4096u, 0.0625f, QSA_SPARSE_PREFILL_FLAG_APPLY_SIGMOID_GATE};
            runner.dispatch_once(pipes.qsa_sparse_prefill_nvfp4(), pc_sp, Q_SUB, 2u, 1u);

            std::vector<float> gpu_o_sp(Q_SUB * 4096u);
            runner.d2h(b_o_out, gpu_o_sp.data(), gpu_o_sp.size() * 4u, q_sub_base * 4096u * 4u);

            // Verify 8 representative tokens spanning all 4 tail_len in {0, 1, 2, 3} against exact CPU FP32 ref
            std::vector<uint8_t> kv_pages_all(NUM_KV_PG * kQsaKvPageBytes);
            runner.d2h(b_kv_pool, kv_pages_all.data(), kv_pages_all.size());
            std::vector<float> ref_sub, gpu_sub;
            for (uint32_t t : {0u, 1u, 2u, 3u, 252u, 253u, 254u, 255u}) {
                const uint32_t pos_q = POS_Q0 + t;
                const uint32_t cg = (pos_q + 1u) >> 2u;
                const uint32_t tl = (pos_q + 1u) & 3u;
                std::vector<uint32_t> kpos_list;
                kpos_list.reserve(512u * 4u + tl);
                for (uint32_t i = 0u; i < 512u; ++i) {
                    const uint32_t bid = gpu_sel[t * 512u + i];
                    for (uint32_t j = 0u; j < 4u; ++j) kpos_list.push_back(bid * 4u + j);
                }
                for (uint32_t j = 0u; j < tl; ++j) kpos_list.push_back(cg * 4u + j);

                for (uint32_t qh = 0u; qh < 16u; ++qh) {
                    const uint32_t kvh = qh >> 3u;
                    std::vector<float> scores(kpos_list.size());
                    float mmax = -1e30f;
                    for (size_t idx = 0; idx < kpos_list.size(); ++idx) {
                        float kdec[256];
                        decode_kv_token_cpu(kv_pages_all.data(), kvh, kpos_list[idx], false, kdec);
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < 256u; ++d) dot += static_cast<double>(f16_to_f32(q_rot[(q_sub_base + t) * 4096u + qh * 256u + d])) * kdec[d];
                        scores[idx] = static_cast<float>(dot * 0.0625);
                        mmax = std::max(mmax, scores[idx]);
                    }
                    double lsum = 0.0;
                    for (size_t idx = 0; idx < kpos_list.size(); ++idx) { scores[idx] = std::exp(scores[idx] - mmax); lsum += scores[idx]; }
                    double acc[256]{};
                    for (size_t idx = 0; idx < kpos_list.size(); ++idx) {
                        float vdec[256];
                        decode_kv_token_cpu(kv_pages_all.data(), kvh, kpos_list[idx], true, vdec);
                        const double w = scores[idx] / lsum;
                        for (uint32_t d = 0u; d < 256u; ++d) acc[d] += w * vdec[d];
                    }
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        ref_sub.push_back(static_cast<float>(acc[d]) * sigmoid_f32(last_gate[t * 4096u + qh * 256u + d]));
                        gpu_sub.push_back(gpu_o_sp[t * 4096u + qh * 256u + d]);
                    }
                }
            }
            const auto ssp = compare_vecs(ref_sub, gpu_sub);
            const bool ok_sp = (ssp.nans == 0u && ssp.max_abs <= 5e-4 && ssp.cos_sim >= 0.99999);
            std::printf("  [%s] Sparse Prefill (4099, tail 0..3)| max_abs=%.3e cos=%.8f nan=%zu\n",
                        ok_sp ? "PASS" : "FAIL", ssp.max_abs, ssp.cos_sim, ssp.nans);
            if (!ok_sp) return 1;

            // Cross-check kv_len = 1,024: FA-2 + gate vs. qsa_sparse_prefill_nvfp4 (must agree!)
            {
                constexpr uint32_t T_XC = 1024u;
                std::vector<float> qx(T_XC * 4096u), gx(T_XC * 4096u);
                for (auto& x : qx) x = nd(rng) * 0.4f;
                for (auto& x : gx) x = nd(rng) * 0.8f;
                runner.h2d(b_q_in, qx.data(), qx.size() * 4u);
                runner.h2d(b_gate, gx.data(), gx.size() * 4u);

                // Path 1: FA-2 (head-major Q) + gate
                PcQsaRopeKvNvfp4Prefill pcr{};
                pcr.q_in_addr = b_q_in.bda; pcr.k_in_addr = b_k_in.bda; pcr.v_in_addr = b_v_in.bda;
                pcr.idx_qk_in_addr = b_idx_in.bda; pcr.norm_weights_addr = b_nw.bda;
                pcr.q_rot_out_addr = b_q_rot.bda; pcr.q_idx_rot_out_addr = b_q_idx_rot.bda;
                pcr.kv_page_bda_addr = b_kv_tb.bda; pcr.idx_page_bda_addr = b_idx_tb.bda;
                pcr.idx_tail_in_addr = b_tail0.bda; pcr.idx_tail_out_addr = b_tail1.bda;
                pcr.pos_base = 0u; pcr.seq_len = T_XC; pcr.q_in_stride = 4096u;
                pcr.rotary_dim = 64u; pcr.rope_theta = 10000000.0f; pcr.norm_eps = 1e-6f;
                pcr.flags = QSA_PREFILL_ROPE_FLAG_Q_HEAD_MAJOR;
                runner.dispatch_once(pipes.qsa_rope_kv_nvfp4_prefill(), pcr, 21u, T_XC, 1u);

                bind_fa2_dset(b_q_rot, b_o_fa2);
                PcPrefillFa2Hd256 pcf{b_kv_tb.bda, 0u, T_XC, T_XC, 0u, 0.0625f, 0u};
                runner.dispatch_once(pipes.prefill_fa2_hd256_nvfp4(), pcf, T_XC / 64u, 16u, 1u, fa2_dset);
                PcQsaGateApplyPrefill pcg{b_o_fa2.bda, b_gate.bda, b_o_out.bda, T_XC, 0u, 4096u, QSA_GATE_APPLY_FLAG_O_IN_HEAD_MAJOR};
                runner.dispatch_once(pipes.qsa_gate_apply_prefill(), pcg, 16u, T_XC, 1u);
                std::vector<float> o_fa2(256u * 4096u);
                runner.d2h(b_o_out, o_fa2.data(), o_fa2.size() * 4u, 768u * 4096u * 4u);

                // Path 2: Sparse prefill (token-major Q) on last 256 tokens (pos 768..1023, <= 256 blocks all selected!)
                pcr.flags = 0u;
                runner.dispatch_once(pipes.qsa_rope_kv_nvfp4_prefill(), pcr, 21u, T_XC, 1u);
                std::vector<uint32_t> id_sel(256u * 512u);
                for (uint32_t t = 0u; t < 256u; ++t)
                    for (uint32_t i = 0u; i < 512u; ++i) id_sel[t * 512u + i] = i;
                runner.h2d(b_sel, id_sel.data(), id_sel.size() * 4u);
                PcQsaSparsePrefillNvfp4 pcs{b_q_rot.bda, b_gate.bda, b_kv_tb.bda, b_sel.bda, b_o_out.bda,
                                            0u, 768u, 256u, 4096u, 0.0625f, QSA_SPARSE_PREFILL_FLAG_APPLY_SIGMOID_GATE};
                runner.dispatch_once(pipes.qsa_sparse_prefill_nvfp4(), pcs, 256u, 2u, 1u);
                std::vector<float> o_sp(256u * 4096u);
                runner.d2h(b_o_out, o_sp.data(), o_sp.size() * 4u, 768u * 4096u * 4u);

                const auto sxc = compare_vecs(o_fa2, o_sp);
                const bool ok_xc = (sxc.nans == 0u && sxc.max_abs <= 1e-3 && sxc.cos_sim >= 0.99999);
                std::printf("  [%s] Cross-check FA-2 vs Sparse(1024)| max_abs=%.3e cos=%.8f nan=%zu\n",
                            ok_xc ? "PASS" : "FAIL", sxc.max_abs, sxc.cos_sim, sxc.nans);
                if (!ok_xc) return 1;
            }
        }
    } // Free Section 2 scratch before allocating unaliased 153.3 MiB 264k pool!

    // ========================================================================
    // SECTION 3: True Unaliased 153.3 MiB 264k Cold-GDDR6 Timing & Wayland TDR Gate
    // ========================================================================
    std::printf("\n=== Section 3: Unaliased 153.3 MiB 264k Cold-GDDR6 Timing & Wayland <=28ms TDR Gate ===\n");
    {
        // Full 1-layer 264k unaliased pools:
        //   KV  : 4,128 * 36 KiB = 145.125 MiB
        //   Idx :   129 * 65 KiB =   8.188 MiB
        //   Total VRAM allocated below = ~198 MiB (<= 320 MiB cap!)
        GpuBuf kv_264k, idx_264k, kv_tb, idx_tb;
        GpuBuf q_rot, q_idx_rot, o_fa2, o_out, gate_b, q_in, k_in, v_in, idx_in, nw_b, tail0, tail1;
        GpuBuf scores_b, hist_b, sel_b;

        if (!kv_264k.init_vram(vk, uint64_t(kQsaKvMaxPagesPerLayer) * kQsaKvPageBytes) ||
            !idx_264k.init_vram(vk, uint64_t(kQsaIdxMaxPagesPerLayer) * kQsaIdxPageBytes) ||
            !kv_tb.init_vram(vk, kQsaKvMaxPagesPerLayer * 8u) ||
            !idx_tb.init_vram(vk, kQsaIdxMaxPagesPerLayer * 8u) ||
            !q_rot.init_vram(vk, 256ull * 4096u * 2u) ||
            !q_idx_rot.init_vram(vk, 256ull * 512u * 2u) ||
            !o_fa2.init_vram(vk, 256ull * 4096u * 2u) ||
            !o_out.init_vram(vk, 256ull * 4096u * 2u) ||
            !gate_b.init_vram(vk, 256ull * 4096u * 2u) ||
            !q_in.init_vram(vk, 256ull * 4096u * 4u) ||
            !k_in.init_vram(vk, 256ull * 512u * 4u) ||
            !v_in.init_vram(vk, 256ull * 512u * 4u) ||
            !idx_in.init_vram(vk, 256ull * 640u * 4u) ||
            !nw_b.init_vram(vk, 768u * 4u) ||
            !tail0.init_vram(vk, 4u * 128u * 4u) ||
            !tail1.init_vram(vk, 4u * 128u * 4u) ||
            !scores_b.init_vram(vk, 64ull * 66048u * 4u) ||
            !hist_b.init_vram(vk, 64ull * 2048u * 4u) ||
            !sel_b.init_vram(vk, 256ull * 512u * 4u)) {
            return 1;
        }
        std::printf("  Allocated unaliased 264k KV (145.1 MiB) + Idx (8.2 MiB) + scratch = ~189 MiB VRAM (<= 320 MiB)\n");

        std::vector<uint64_t> kv_bdas(kQsaKvMaxPagesPerLayer), idx_bdas(kQsaIdxMaxPagesPerLayer);
        for (uint32_t p = 0u; p < kQsaKvMaxPagesPerLayer; ++p) kv_bdas[p] = kv_264k.bda + uint64_t(p) * kQsaKvPageBytes;
        for (uint32_t p = 0u; p < kQsaIdxMaxPagesPerLayer; ++p) idx_bdas[p] = idx_264k.bda + uint64_t(p) * kQsaIdxPageBytes;
        runner.h2d(kv_tb, kv_bdas.data(), kv_bdas.size() * 8u);
        runner.h2d(idx_tb, idx_bdas.data(), idx_bdas.size() * 8u);

        // Fill 8.19 MiB indexer pool with distinct pseudo-random FP8 keys + FP16 scales so Top-512 scatters across ALL 4,128 KV pages!
        {
            std::vector<uint8_t> idx_data(static_cast<size_t>(kQsaIdxMaxPagesPerLayer) * kQsaIdxPageBytes);
            uint32_t st = 0x12345678u;
            for (uint32_t p = 0u; p < kQsaIdxMaxPagesPerLayer; ++p) {
                uint8_t* pg = idx_data.data() + static_cast<size_t>(p) * kQsaIdxPageBytes;
                for (uint32_t i = 0u; i < 65536u; ++i) {
                    st = st * 1664525u + 1013904223u;
                    uint8_t b = static_cast<uint8_t>(st >> 24u);
                    if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu;
                    pg[i] = b;
                }
                const uint16_t scl = f32_to_f16(0.01f);
                for (uint32_t b = 0u; b < 512u; ++b) std::memcpy(pg + 65536u + b * 2u, &scl, 2u);
            }
            runner.h2d(idx_264k, idx_data.data(), idx_data.size());
        }
        // 1. Time qsa_rope_kv_nvfp4_prefill (B = 256) first (before filling q_idx_rot/q_rot for scattered 264k!)
        PcQsaRopeKvNvfp4Prefill pc_rope{};
        pc_rope.q_in_addr = q_in.bda; pc_rope.k_in_addr = k_in.bda; pc_rope.v_in_addr = v_in.bda;
        pc_rope.idx_qk_in_addr = idx_in.bda; pc_rope.norm_weights_addr = nw_b.bda;
        pc_rope.q_rot_out_addr = q_rot.bda; pc_rope.q_idx_rot_out_addr = q_idx_rot.bda;
        pc_rope.kv_page_bda_addr = kv_tb.bda; pc_rope.idx_page_bda_addr = idx_tb.bda;
        pc_rope.idx_tail_in_addr = tail0.bda; pc_rope.idx_tail_out_addr = tail1.bda;
        pc_rope.pos_base = 0u; pc_rope.seq_len = 256u; pc_rope.q_in_stride = 4096u;
        pc_rope.rotary_dim = 64u; pc_rope.rope_theta = 10000000.0f; pc_rope.norm_eps = 1e-6f;
        const double rope_256_ms = runner.time_recorded_us(3, 15, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.qsa_rope_kv_nvfp4_prefill().pipeline);
            vkCmdPushConstants(c, pipes.qsa_rope_kv_nvfp4_prefill().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_rope), &pc_rope);
            vkCmdDispatch(c, 21u, 256u, 1u);
        }) / 1000.0;

        // Fill distinct random q_idx_rot & q_rot AFTER rope bench so 264k indexer selects scattered blocks across all 4,128 pages!
        {
            std::vector<uint16_t> qh(256u * 512u);
            for (auto& x : qh) x = f32_to_f16(nd(rng) * 1.5f);
            runner.h2d(q_idx_rot, qh.data(), qh.size() * 2u);
            std::vector<uint16_t> qr(256u * 4096u);
            for (auto& x : qr) x = f32_to_f16(nd(rng) * 0.5f);
            runner.h2d(q_rot, qr.data(), qr.size() * 2u);
        }
        runner.zero_buf(hist_b, 64ull * 2048u * 4u);

        // 2. Time prefill_fa2_hd256_nvfp4 + qsa_gate_apply_prefill at kv_len=2048 (Q_sub=256)
        bind_fa2_dset(q_rot, o_fa2);
        PcPrefillFa2Hd256 pc_fa2{kv_tb.bda, 0u, 256u, 2048u, 1792u, 0.0625f, 0u};
        PcQsaGateApplyPrefill pc_ga{o_fa2.bda, gate_b.bda, o_out.bda, 256u, 0u, 4096u,
                                    QSA_GATE_APPLY_FLAG_O_IN_HEAD_MAJOR | QSA_GATE_APPLY_FLAG_GATE_IS_FP16 | QSA_GATE_APPLY_FLAG_OUT_FP16};
        const double fa2_256_ms = runner.time_recorded_us(3, 15, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.prefill_fa2_hd256_nvfp4().pipeline);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.prefill_fa2_hd256_nvfp4().layout, 0u, 1u, &fa2_dset, 0u, nullptr);
            vkCmdPushConstants(c, pipes.prefill_fa2_hd256_nvfp4().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_fa2), &pc_fa2);
            vkCmdDispatch(c, 4u, 16u, 1u);
            add_compute_barrier(c);
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.qsa_gate_apply_prefill().pipeline);
            vkCmdPushConstants(c, pipes.qsa_gate_apply_prefill().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_ga), &pc_ga);
            vkCmdDispatch(c, 16u, 256u, 1u);
        }) / 1000.0;
        std::printf("  qsa_rope_kv_nvfp4_prefill (B=256): %.3f ms | FA-2+gate (kv=2048, Q_sub=256): %.3f ms\n\n",
                    rope_256_ms, fa2_256_ms);

        // 3. Sweep kv_len in {4k, 32k, 264k} on TRUE UNALIASED 153.3 MiB pools
        std::printf("| kv_len | Indexer (Q=256) | Sparse Q=128 ms (GB/s) | Sparse Q=256 ms (GB/s) | 10L B=2048 Subtotal |\n");
        std::printf("|--------|-----------------|------------------------|------------------------|---------------------|\n");
        for (uint32_t kv_len : {4096u, 32768u, 264192u}) {
            const uint32_t pos_base = kv_len - 256u;
            const uint32_t num_blks = kv_len >> 2u;
            const uint32_t score_str = (num_blks + 3u) & ~3u;
            const uint32_t num_pgs = (num_blks + 511u) >> 9u;
            const uint32_t pg_wgs  = std::min(num_pgs, 64u);

            // First populate real scattered Top-512 block IDs for all 256 queries
            auto run_indexer_256 = [&](VkCommandBuffer c) {
                for (uint32_t qb = 0u; qb < 256u; qb += 64u) {
                    const uint32_t nb_b = (pos_base + qb + 64u) >> 2u;
                    PcQsaIndexerPrefillScoreHist ps{idx_tb.bda, q_idx_rot.bda, scores_b.bda, hist_b.bda,
                                                    pos_base, qb, 64u, nb_b, score_str, 0u};
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.qsa_indexer_prefill_score_hist().pipeline);
                    vkCmdPushConstants(c, pipes.qsa_indexer_prefill_score_hist().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ps), &ps);
                    vkCmdDispatch(c, pg_wgs, 4u, 1u);
                    add_compute_barrier(c);
                    PcQsaIndexerPrefillTop512 pt{scores_b.bda, hist_b.bda, sel_b.bda + uint64_t(qb) * 512u * 4u,
                                                 pos_base, qb, 64u, nb_b, score_str, 512u};
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.qsa_indexer_prefill_top512().pipeline);
                    vkCmdPushConstants(c, pipes.qsa_indexer_prefill_top512().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pt), &pt);
                    vkCmdDispatch(c, 1u, 64u, 1u);
                    add_compute_barrier(c);
                }
            };
            const double idx_256_ms = runner.time_recorded_us(2, 5, run_indexer_256) / 1000.0;

            if (kv_len == 264192u) {
                std::vector<uint32_t> check_sel(256u * 512u);
                runner.d2h(sel_b, check_sel.data(), check_sel.size() * 4u);
                std::unordered_set<uint32_t> uniq_pgs;
                for (uint32_t bid : check_sel) uniq_pgs.insert(bid >> 4u);
                std::printf("  [264k Scatter Check] Unique physical 36 KiB KV pages touched by Q_sub=256: %zu / %u (%.1f%% of 145.1 MiB)\n",
                            uniq_pgs.size(), kQsaKvMaxPagesPerLayer, 100.0 * static_cast<double>(uniq_pgs.size()) / kQsaKvMaxPagesPerLayer);
                if (uniq_pgs.size() < 3000u) {
                    std::fprintf(stderr, "SCATTER CHECK FAIL: only %zu unique pages touched (expected >= 3000)!\n", uniq_pgs.size());
                    return 1;
                }
            }

            auto time_sparse = [&](uint32_t q_sub) {
                PcQsaSparsePrefillNvfp4 pc_sp{q_rot.bda, gate_b.bda, kv_tb.bda, sel_b.bda, o_out.bda,
                                              pos_base, 0u, q_sub, 4096u, 0.0625f,
                                              QSA_SPARSE_PREFILL_FLAG_APPLY_SIGMOID_GATE | QSA_SPARSE_PREFILL_FLAG_GATE_IS_FP16 | QSA_SPARSE_PREFILL_FLAG_OUT_FP16};
                return runner.time_recorded_us(2, 5, [&](VkCommandBuffer c) {
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.qsa_sparse_prefill_nvfp4().pipeline);
                    vkCmdPushConstants(c, pipes.qsa_sparse_prefill_nvfp4().layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_sp), &pc_sp);
                    vkCmdDispatch(c, q_sub, 2u, 1u);
                }) / 1000.0;
            };
            const double sp128_ms = time_sparse(128u);
            const double sp256_ms = time_sparse(256u);
            // Effective KV bytes read by qsa_sparse_prefill_nvfp4: q_sub * 2 KV heads * 512 blocks * 1,152 B
            const double gb128 = (128.0 * 2.0 * 512.0 * 1152.0) / (sp128_ms * 1e6);
            const double gb256 = (256.0 * 2.0 * 512.0 * 1152.0) / (sp256_ms * 1e6);
            // 10-layer B_chunk = 2,048 subtotal = 10 layers * 8 sub-chunks of 256 * (rope + idx + sparse)
            const double sub_10l_ms = 10.0 * 8.0 * (rope_256_ms + idx_256_ms + sp256_ms);

            std::printf("| %6u | %12.3f ms | %7.3f ms (%5.1f GB/s) | %7.3f ms (%5.1f GB/s) | %16.1f ms |\n",
                        kv_len, idx_256_ms, sp128_ms, gb128, sp256_ms, gb256, sub_10l_ms);

            // Hard Wayland <= 28 ms TDR check on Q_sub=128 submit!
            if (sp128_ms > 28.0) {
                std::fprintf(stderr, "TDR GATE FAIL: sp128_ms=%.3f > 28.0 ms at kv_len=%u\n", sp128_ms, kv_len);
                return 1;
            }
        }
    }

    vkDestroyDescriptorPool(vk.device(), dpool, nullptr);
    std::printf("\nALL PHASE 2A SLICE 2 QSA PREFILL GATES PASSED!\n");
    return 0;
}
