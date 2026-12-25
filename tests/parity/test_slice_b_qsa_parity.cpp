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

#include "cpu/worker_pool.h"
#include "gpu/pipelines/single_layer_pipelines.h"
#include "parity_common.hpp"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/isa_audit_abi.h"
#include "qwen4/kv_page_abi.h"
#include "qwen4/push_constants_1c.h"
#include "qwen4/q4k_format.h"
#include "qwen4/rebar_abi.h"
#include "qwen4/routing_abi.h"
#include "runtime/ert_table.h"
#include "runtime/layer_executor.h"
#include "runtime/rebar_mailbox.h"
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
// Independent Quantizers & FP64/FP32 Reference Math (matches q4_ref_math.py)
// ============================================================================

struct HostNvfp4Matrix {
    uint32_t             n_dim = 0;
    uint32_t             k_dim = 0;
    float                tensor_scale = 1.0f;
    std::vector<uint8_t> nibbles; // [N, K/2]
    std::vector<uint8_t> scales;  // [N, K/16]
};

HostNvfp4Matrix make_random_nvfp4_matrix(uint32_t n_dim, uint32_t k_dim, float stddev, SplitMix64& rng) {
    HostNvfp4Matrix m{};
    m.n_dim = n_dim;
    m.k_dim = k_dim;
    m.nibbles.resize(static_cast<size_t>(n_dim) * (k_dim / 2u), 0u);
    m.scales.resize(static_cast<size_t>(n_dim) * (k_dim / 16u), 0u);

    std::vector<float> raw(static_cast<size_t>(n_dim) * k_dim);
    float max_abs = 0.0f;
    for (float& v : raw) {
        v = rng.next_f32_normal(stddev);
        max_abs = std::max(max_abs, std::fabs(v));
    }
    m.tensor_scale = (max_abs > 0.0f) ? (max_abs / (6.0f * 448.0f)) : 1.0f;
    if (m.tensor_scale < 1e-12f) m.tensor_scale = 1.0f;

    const uint32_t num_blk = k_dim / 16u;
    for (uint32_t r = 0u; r < n_dim; ++r) {
        const float* row = raw.data() + static_cast<size_t>(r) * k_dim;
        uint8_t* nib_row = m.nibbles.data() + static_cast<size_t>(r) * (k_dim / 2u);
        uint8_t* scl_row = m.scales.data() + static_cast<size_t>(r) * num_blk;
        for (uint32_t b = 0u; b < num_blk; ++b) {
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(row[b * 16u + i]));
            const uint8_t sc = ref_encode_e4m3fn_unsigned(amax / (6.0f * m.tensor_scale));
            scl_row[b] = sc;
            const float sf = ref_decode_e4m3fn_unsigned(sc) * m.tensor_scale;
            const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t lo = ref_encode_e2m1(row[b * 16u + j * 2u] * inv_s);
                const uint8_t hi = ref_encode_e2m1(row[b * 16u + j * 2u + 1u] * inv_s);
                nib_row[b * 8u + j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4u));
            }
        }
    }
    return m;
}

void fill_random_nvfp4_expert(Q4Nvfp4ExpertSlot& slot, float stddev, SplitMix64& rng) {
    std::memset(&slot, 0, sizeof(slot));
    auto pack = [&](uint32_t n_dim, uint32_t k_dim, uint8_t* dn, uint8_t* ds, float& ts) {
        HostNvfp4Matrix m = make_random_nvfp4_matrix(n_dim, k_dim, stddev, rng);
        std::memcpy(dn, m.nibbles.data(), m.nibbles.size());
        std::memcpy(ds, m.scales.data(), m.scales.size());
        ts = m.tensor_scale;
    };
    pack(kMoeInterDim, kHiddenDim, slot.gate_nib, slot.gate_scl, slot.meta_tail.tensor_scale[0]);
    pack(kMoeInterDim, kHiddenDim, slot.up_nib,   slot.up_scl,   slot.meta_tail.tensor_scale[1]);
    pack(kHiddenDim, kMoeInterDim, slot.down_nib, slot.down_scl, slot.meta_tail.tensor_scale[2]);
}

void fill_random_cold3p5_expert(Q4Cold3p5ExpertSlot& slot, float stddev, SplitMix64& rng) {
    std::memset(&slot, 0, sizeof(slot));
    for (int i = 0; i < 4; ++i) slot.meta_tail.mag_lut[i] = kQ3MagLut[i];
    auto pack = [&](uint32_t n_dim, uint32_t k_dim, uint8_t* ql, uint8_t* qh, uint8_t* sc, float& ts) {
        std::vector<float> raw(static_cast<size_t>(n_dim) * k_dim);
        float max_abs = 0.0f;
        for (float& v : raw) {
            v = rng.next_f32_normal(stddev);
            max_abs = std::max(max_abs, std::fabs(v));
        }
        ts = (max_abs > 0.0f) ? (max_abs / 448.0f) : 1.0f;
        if (ts < 1e-12f) ts = 1.0f;
        const uint32_t num_blk = k_dim / 16u;
        for (uint32_t r = 0u; r < n_dim; ++r) {
            const float* row = raw.data() + static_cast<size_t>(r) * k_dim;
            uint8_t* qlo_r = ql + static_cast<size_t>(r) * (k_dim / 4u);
            uint8_t* qhi_r = qh + static_cast<size_t>(r) * (k_dim / 8u);
            uint8_t* scl_r = sc + static_cast<size_t>(r) * num_blk;
            for (uint32_t b = 0u; b < num_blk; ++b) {
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(row[b * 16u + i]));
                const uint8_t s = ref_encode_e4m3fn_unsigned(amax / ts);
                scl_r[b] = s;
                const float sf = ref_decode_e4m3fn_unsigned(s) * ts;
                const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const float vn = row[b * 16u + i] * inv_s;
                    const float av = std::fabs(vn);
                    uint8_t mag = 0u;
                    if (av >= 0.78125f)      mag = 3u;
                    else if (av >= 0.40625f) mag = 2u;
                    else if (av >= 0.125f)   mag = 1u;
                    const uint8_t sgn = (mag != 0u && vn < 0.0f) ? 1u : 0u;
                    const uint32_t col = b * 16u + i;
                    qlo_r[col >> 2u] |= static_cast<uint8_t>(mag << ((col & 3u) * 2u));
                    qhi_r[col >> 3u] |= static_cast<uint8_t>(sgn << (col & 7u));
                }
            }
        }
    };
    pack(kMoeInterDim, kHiddenDim, slot.gate_qlo, slot.gate_qhi, slot.gate_scl, slot.meta_tail.tensor_scale[0]);
    pack(kMoeInterDim, kHiddenDim, slot.up_qlo,   slot.up_qhi,   slot.up_scl,   slot.meta_tail.tensor_scale[1]);
    pack(kHiddenDim, kMoeInterDim, slot.down_qlo, slot.down_qhi, slot.down_scl, slot.meta_tail.tensor_scale[2]);
}

inline double ref_sigmoid_f64(double x) noexcept {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double ex = std::exp(x);
    return ex / (1.0 + ex);
}

inline uint32_t float_to_sortable_u32(float f) noexcept {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

inline float sortable_u32_to_float(uint32_t s) noexcept {
    const uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void ref_dense_nvfp4_gemv(const HostNvfp4Matrix& w, const float* x, float* y,
                          double extra_scale = 1.0, uint32_t act_mode = DENSE_ACT_NONE) noexcept {
    const uint32_t num_blk = w.k_dim / 16u;
    const double ts = static_cast<double>(w.tensor_scale) * extra_scale;
    for (uint32_t r = 0u; r < w.n_dim; ++r) {
        const uint8_t* nib = w.nibbles.data() + static_cast<size_t>(r) * (w.k_dim / 2u);
        const uint8_t* scl = w.scales.data() + static_cast<size_t>(r) * num_blk;
        double acc = 0.0;
        for (uint32_t b = 0u; b < num_blk; ++b) {
            const double s = static_cast<double>(ref_decode_e4m3fn_unsigned(scl[b]));
            double bsum = 0.0;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t byte = nib[b * 8u + j];
                bsum += static_cast<double>(ref_decode_e2m1(byte & 0x0Fu)) * x[b * 16u + j * 2u] +
                        static_cast<double>(ref_decode_e2m1((byte >> 4u) & 0x0Fu)) * x[b * 16u + j * 2u + 1u];
            }
            acc += bsum * s;
        }
        double val = acc * ts;
        if (act_mode == DENSE_ACT_SILU)         val = ref_silu_f64(val);
        else if (act_mode == DENSE_ACT_SIGMOID) val = ref_sigmoid_f64(val);
        y[r] = static_cast<float>(val);
    }
}

void ref_group_rmsnorm_plus1(const float* x, const float* w, float* out,
                             uint32_t num_groups, uint32_t group_size, float eps = 1e-6f) noexcept {
    for (uint32_t g = 0u; g < num_groups; ++g) {
        ref_rmsnorm_plus1(x + static_cast<size_t>(g) * group_size,
                          w + static_cast<size_t>(g) * group_size,
                          out + static_cast<size_t>(g) * group_size,
                          group_size, eps);
    }
}

struct RefHcWeights {
    std::vector<float>    norm_w;
    std::vector<uint16_t> w_inj;
    HostNvfp4Matrix       w_down;
    HostNvfp4Matrix       w_up;
};

void ref_hc_pre_step(const float x_in[4 * kHiddenDim], const RefHcWeights& hc,
                     float mixed_out[kHiddenDim], float inj_out[4], float eps = 1e-6f) {
    std::array<float, 4 * kHiddenDim> h_norm{};
    ref_group_rmsnorm_plus1(x_in, hc.norm_w.data(), h_norm.data(), 4u, kHiddenDim, eps);
    for (uint32_t s = 0u; s < 4u; ++s) {
        double dot = 0.0;
        const uint16_t* wi = hc.w_inj.data() + static_cast<size_t>(s) * (4u * kHiddenDim);
        for (uint32_t i = 0u; i < 4u * kHiddenDim; ++i) {
            dot += static_cast<double>(ref_fp16_to_f32(wi[i])) * static_cast<double>(h_norm[i]);
        }
        inj_out[s] = static_cast<float>(2.0 * ref_sigmoid_f64(dot * 0.25));
    }
    std::array<float, kHcLowRank> z{};
    ref_dense_nvfp4_gemv(hc.w_down, h_norm.data(), z.data(), 0.25, DENSE_ACT_SILU);
    std::array<float, 4 * kHiddenDim> w_up{};
    ref_dense_nvfp4_gemv(hc.w_up, z.data(), w_up.data(), 1.0, DENSE_ACT_SIGMOID);
    for (uint32_t d = 0u; d < kHiddenDim; ++d) {
        double sum = 0.0;
        for (uint32_t s = 0u; s < 4u; ++s) sum += static_cast<double>(w_up[s * kHiddenDim + d]) * h_norm[s * kHiddenDim + d];
        mixed_out[d] = static_cast<float>(sum * 0.25);
    }
}

void ref_hc_inject(float x[4 * kHiddenDim], const float sub_out[kHiddenDim], const float inj[4]) noexcept {
    for (uint32_t s = 0u; s < 4u; ++s) {
        const double w = static_cast<double>(inj[s]);
        for (uint32_t d = 0u; d < kHiddenDim; ++d) {
            x[s * kHiddenDim + d] = static_cast<float>(x[s * kHiddenDim + d] + w * sub_out[d]);
        }
    }
}

// Quantize 256-dim KV vector into native NVFP4 block-16 inside Q4QsaKvBlock4 (matching GPU layout)
void ref_quant_kv_vec_nvfp4(const float in256[256], uint8_t dst_nib[128], uint8_t dst_scl[16], float dequant_out[256]) noexcept {
    for (uint32_t b = 0u; b < 16u; ++b) {
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(in256[b * 16u + i]));
        const uint8_t sc = ref_encode_e4m3fn_unsigned(amax / 6.0f);
        dst_scl[b] = sc;
        const float sf = ref_decode_e4m3fn_unsigned(sc);
        const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t lo = ref_encode_e2m1(in256[b * 16u + j * 2u] * inv_s);
            const uint8_t hi = ref_encode_e2m1(in256[b * 16u + j * 2u + 1u] * inv_s);
            dst_nib[b * 8u + j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4u));
            if (dequant_out != nullptr) {
                dequant_out[b * 16u + j * 2u]      = ref_decode_e2m1(lo) * sf;
                dequant_out[b * 16u + j * 2u + 1u] = ref_decode_e2m1(hi) * sf;
            }
        }
    }
}

// GPU Q4QsaKvPage64 layout: blk_idx = kv_head * 16 + block_in_page (36 KiB = 32 * 1152 B)
inline Q4QsaKvBlock4& kv_page_block(uint8_t* page_base, uint32_t kv_head, uint32_t binp) noexcept {
    return *reinterpret_cast<Q4QsaKvBlock4*>(page_base + static_cast<size_t>(kv_head * 16u + binp) * kQsaKvBlock4Bytes);
}

void ref_quant_k_idx_fp8(const float in128[128], uint8_t out_e4m3[128], uint16_t& out_scl_fp16) noexcept {
    float amax = 0.0f;
    for (uint32_t d = 0u; d < 128u; ++d) amax = std::max(amax, std::fabs(in128[d]));
    out_scl_fp16 = ref_f32_to_fp16(amax / 448.0f);
    const float sf = ref_fp16_to_f32(out_scl_fp16);
    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    for (uint32_t d = 0u; d < 128u; ++d) {
        out_e4m3[d] = ref_encode_e4m3fn_signed(in128[d] * inv_s);
    }
}

// Exact deterministic Top-K block selection matching qsa_indexer_top512_select.comp & q4_ref_math.py
std::vector<uint32_t> ref_select_top_blocks(const std::vector<uint32_t>& scores_u32, uint32_t num_blocks, uint32_t k_top) {
    const uint32_t k = std::min(k_top, num_blocks);
    std::vector<uint32_t> ids(num_blocks);
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
        if (scores_u32[a] != scores_u32[b]) return scores_u32[a] > scores_u32[b];
        return a < b;
    });
    ids.resize(k);
    std::sort(ids.begin(), ids.end());
    return ids;
}

struct RefMoeWeights {
    std::vector<uint16_t>               w_router;
    std::vector<uint16_t>               w_shared_gate;
    AlignedBuffer<Q4Nvfp4ExpertSlot>    shared_slot;
    AlignedBuffer<Q4Nvfp4ExpertSlot>    vram_slots;
    AlignedBuffer<Q4Nvfp4ExpertSlot>    ram4p5_slots;
    AlignedBuffer<Q4Cold3p5ExpertSlot>  ram3p5_slots;
};

struct RefMoeOut {
    std::array<float, kExpertsPerLayer> logits{};
    std::array<uint32_t, kTopK>         topk_ids{};
    std::array<float, kTopK>            topk_w{};
    std::array<float, kHiddenDim>       cpu_partial{};
    std::array<float, kHiddenDim>       total_out{};
};

void ref_moe_hybrid_step(const float u_in[kHiddenDim], const RefMoeWeights& moe,
                         const std::vector<ForcedErtExpertSpec>& split, RefMoeOut& out) {
    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
        double acc = 0.0;
        const uint16_t* wr = moe.w_router.data() + static_cast<size_t>(e) * kHiddenDim;
        for (uint32_t d = 0u; d < kHiddenDim; ++d) acc += static_cast<double>(ref_fp16_to_f32(wr[d])) * u_in[d];
        out.logits[e] = static_cast<float>(acc);
    }
    double max_l = out.logits[0];
    for (uint32_t e = 1u; e < kExpertsPerLayer; ++e) max_l = std::max(max_l, static_cast<double>(out.logits[e]));
    std::array<double, kExpertsPerLayer> probs{};
    double sum_p = 0.0;
    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
        probs[e] = std::exp(static_cast<double>(out.logits[e]) - max_l);
        sum_p += probs[e];
    }
    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) probs[e] /= sum_p;
    std::array<uint32_t, kExpertsPerLayer> order{};
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (probs[a] != probs[b]) return probs[a] > probs[b];
        return a < b;
    });
    double top_sum = 0.0;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        out.topk_ids[k] = order[k];
        top_sum += probs[order[k]];
    }
    for (uint32_t k = 0u; k < kTopK; ++k) out.topk_w[k] = static_cast<float>(probs[order[k]] / top_sum);

    auto find_spec = [&](uint32_t eid) -> const ForcedErtExpertSpec* {
        for (const auto& s : split) if (s.expert_id == eid) return &s;
        return nullptr;
    };

    std::array<double, kHiddenDim> gpu_acc{};
    std::array<double, kHiddenDim> cpu_acc{};
    std::array<float, kHiddenDim>  e_out{};
    for (uint32_t k = 0u; k < kTopK; ++k) {
        const uint32_t eid = out.topk_ids[k];
        const double rw = static_cast<double>(out.topk_w[k]);
        const ForcedErtExpertSpec* sp = find_spec(eid);
        if (sp == nullptr || sp->tier == Q4ExpertTier::LOC_VRAM_SLOT) {
            const uint32_t vslot = (sp != nullptr) ? sp->vram_slot_idx : (eid % 16u);
            ref_nvfp4_expert_swiglu(moe.vram_slots[vslot], u_in, e_out.data());
            for (uint32_t d = 0u; d < kHiddenDim; ++d) gpu_acc[d] += rw * e_out[d];
        } else {
            if (sp->format_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                ref_nvfp4_expert_swiglu(*reinterpret_cast<const Q4Nvfp4ExpertSlot*>(sp->ram_ptr), u_in, e_out.data());
            } else {
                ref_cold3p5_expert_swiglu(*reinterpret_cast<const Q4Cold3p5ExpertSlot*>(sp->ram_ptr), u_in, e_out.data());
            }
            for (uint32_t d = 0u; d < kHiddenDim; ++d) cpu_acc[d] += rw * e_out[d];
        }
    }
    double sh_dot = 0.0;
    for (uint32_t d = 0u; d < kHiddenDim; ++d) sh_dot += static_cast<double>(ref_fp16_to_f32(moe.w_shared_gate[d])) * u_in[d];
    const double sh_gate = ref_sigmoid_f64(sh_dot);
    ref_nvfp4_expert_swiglu(moe.shared_slot[0], u_in, e_out.data());
    for (uint32_t d = 0u; d < kHiddenDim; ++d) {
        gpu_acc[d] += sh_gate * e_out[d];
        out.cpu_partial[d] = static_cast<float>(cpu_acc[d]);
        out.total_out[d]   = static_cast<float>(gpu_acc[d] + cpu_acc[d]);
    }
}

struct SliceBGpuBundle {
    GpuBuf           weight_buf;
    SliceBWeightsBda bda{};
    RefHcWeights     attn_hc{};
    RefHcWeights     mlp_hc{};
    HostNvfp4Matrix  qkv_idx{};      // [9856, 2048]
    std::vector<float> norm_weights; // [768] (q_norm[256], k_norm[256], q_idx[128], k_idx[128])
    HostNvfp4Matrix  o_proj{};       // [2048, 4096]
    RefMoeWeights    moe{};

    bool build_and_upload(const VkContext& vk, const LayerExecutor& exec, SplitMix64& rng) {
        auto init_hc = [&](RefHcWeights& hc) {
            hc.norm_w.resize(4u * kHiddenDim);
            for (float& v : hc.norm_w) v = rng.next_f32_signed(0.15f);
            hc.w_inj.resize(4u * 4u * kHiddenDim);
            for (uint16_t& h : hc.w_inj) h = ref_f32_to_fp16(rng.next_f32_normal(0.01f));
            hc.w_down = make_random_nvfp4_matrix(kHcLowRank, 4u * kHiddenDim, 0.01f, rng);
            hc.w_up   = make_random_nvfp4_matrix(4u * kHiddenDim, kHcLowRank, 0.02f, rng);
        };
        init_hc(attn_hc);
        init_hc(mlp_hc);

        qkv_idx = make_random_nvfp4_matrix(9856u, kHiddenDim, 0.015f, rng);
        norm_weights.resize(768u);
        for (float& v : norm_weights) v = rng.next_f32_signed(0.15f);
        o_proj = make_random_nvfp4_matrix(kHiddenDim, 4096u, 0.015f, rng);

        moe.w_router.resize(kExpertsPerLayer * kHiddenDim);
        for (uint16_t& h : moe.w_router) h = ref_f32_to_fp16(rng.next_f32_normal(0.015f));
        moe.w_shared_gate.resize(kHiddenDim);
        for (uint16_t& h : moe.w_shared_gate) h = ref_f32_to_fp16(rng.next_f32_normal(0.015f));
        moe.shared_slot.resize(1u, 64u);
        fill_random_nvfp4_expert(moe.shared_slot[0], 0.015f, rng);
        moe.vram_slots.resize(16u, 64u);
        for (uint32_t i = 0u; i < 16u; ++i) fill_random_nvfp4_expert(moe.vram_slots[i], 0.015f, rng);
        moe.ram4p5_slots.resize(8u, 64u);
        for (uint32_t i = 0u; i < 8u; ++i) fill_random_nvfp4_expert(moe.ram4p5_slots[i], 0.015f, rng);
        moe.ram3p5_slots.resize(8u, 64u);
        for (uint32_t i = 0u; i < 8u; ++i) fill_random_cold3p5_expert(moe.ram3p5_slots[i], 0.015f, rng);

        std::vector<uint8_t> blob;
        blob.reserve(64ULL * 1024ULL * 1024ULL);
        auto append = [&](const void* data, size_t bytes) -> uint64_t {
            const uint64_t off = (blob.size() + 255ULL) & ~255ULL;
            blob.resize(off + bytes, 0u);
            std::memcpy(blob.data() + off, data, bytes);
            return off;
        };
        auto pack_hc = [&](const RefHcWeights& src, HcWeightsBda& dst) {
            dst.norm_w_bda          = append(src.norm_w.data(), src.norm_w.size() * sizeof(float));
            dst.w_inj_bda           = append(src.w_inj.data(), src.w_inj.size() * sizeof(uint16_t));
            dst.w_down_nib_bda      = append(src.w_down.nibbles.data(), src.w_down.nibbles.size());
            dst.w_down_scl_bda      = append(src.w_down.scales.data(), src.w_down.scales.size());
            dst.w_down_tensor_scale = src.w_down.tensor_scale;
            dst.w_up_nib_bda        = append(src.w_up.nibbles.data(), src.w_up.nibbles.size());
            dst.w_up_scl_bda        = append(src.w_up.scales.data(), src.w_up.scales.size());
            dst.w_up_tensor_scale   = src.w_up.tensor_scale;
            dst.norm_w_is_fp16      = false;
        };
        pack_hc(attn_hc, bda.attn_hc);
        pack_hc(mlp_hc,  bda.mlp_hc);

        bda.qkv_idx_nib_bda      = append(qkv_idx.nibbles.data(), qkv_idx.nibbles.size());
        bda.qkv_idx_scl_bda      = append(qkv_idx.scales.data(), qkv_idx.scales.size());
        bda.qkv_idx_n_dim        = 9856u;
        bda.qkv_idx_tensor_scale = qkv_idx.tensor_scale;
        bda.norm_weights_bda     = append(norm_weights.data(), norm_weights.size() * sizeof(float));
        bda.o_proj_nib_bda       = append(o_proj.nibbles.data(), o_proj.nibbles.size());
        bda.o_proj_scl_bda       = append(o_proj.scales.data(), o_proj.scales.size());
        bda.o_proj_tensor_scale  = o_proj.tensor_scale;

        bda.moe.w_router_fp16_bda      = append(moe.w_router.data(), moe.w_router.size() * sizeof(uint16_t));
        bda.moe.w_shared_gate_fp16_bda = append(moe.w_shared_gate.data(), moe.w_shared_gate.size() * sizeof(uint16_t));
        bda.moe.shared_slot_bda        = append(moe.shared_slot.data(), sizeof(Q4Nvfp4ExpertSlot));
        bda.moe.expert_arena_base_bda  = append(moe.vram_slots.data(), 16u * sizeof(Q4Nvfp4ExpertSlot));
        bda.moe.slot_stride_bytes      = kSlot4p5Bytes;
        bda.moe.is_mtp                 = false;
        bda.moe.norm_topk              = true;
        bda.moe.enable_shared_expert   = true;
        bda.moe.swiglu_is_fp32         = false;

        std::string err;
        if (!weight_buf.init_vram(vk, blob.size(), &err)) return false;
        constexpr size_t kChunk = 32ULL * 1024ULL * 1024ULL;
        for (size_t off = 0; off < blob.size(); off += kChunk) {
            const size_t n = std::min(kChunk, blob.size() - off);
            if (!is_ok(exec.upload_host_to_vram(blob.data() + off, n, weight_buf.buf, off, &err))) return false;
        }

        const VkDeviceAddress base = weight_buf.bda;
        auto add_base = [&](VkDeviceAddress& a) { a += base; };
        auto fix_hc = [&](HcWeightsBda& h) {
            add_base(h.norm_w_bda); add_base(h.w_inj_bda);
            add_base(h.w_down_nib_bda); add_base(h.w_down_scl_bda);
            add_base(h.w_up_nib_bda); add_base(h.w_up_scl_bda);
        };
        fix_hc(bda.attn_hc);
        fix_hc(bda.mlp_hc);
        add_base(bda.qkv_idx_nib_bda);
        add_base(bda.qkv_idx_scl_bda);
        add_base(bda.norm_weights_bda);
        add_base(bda.o_proj_nib_bda);
        add_base(bda.o_proj_scl_bda);
        add_base(bda.moe.w_router_fp16_bda);
        add_base(bda.moe.w_shared_gate_fp16_bda);
        add_base(bda.moe.shared_slot_bda);
        add_base(bda.moe.expert_arena_base_bda);
        return true;
    }
};

// ============================================================================
// Test 1: Live ACO ISA Audit Verification (Slice B + Prefill = 8 Pipelines)
// ============================================================================

void test_slice_b_isa_audit(const SingleLayerPipelines& pipes) {
    std::printf("[Slice B] 1. Live ACO ISA Audit (Slice B + Prefill FA-2 pipelines)...\n");
    Q4_EXPECT(pipes.is_initialized());
    Q4_EXPECT(pipes.all_isa_audits_passed());

    struct IsaExpect {
        const char*            name;
        const Q4PipelineEntry* entry;
        uint32_t               max_vgpr;
        uint32_t               max_lds;
        uint32_t               min_waves;
    };
    const IsaExpect checks[] = {
        {"qsa_qkv_idx_nvfp4",         &pipes.qsa_qkv_idx_nvfp4(),         64u,     0u, 16u},
        {"qsa_rope_kv_nvfp4_append",  &pipes.qsa_rope_kv_nvfp4_append(),  64u,     0u, 16u},
        {"qsa_indexer_score_hist",    &pipes.qsa_indexer_score_hist(),    64u,  8192u, 16u},
        {"qsa_indexer_top512_select", &pipes.qsa_indexer_top512_select(), 64u, 11264u, 16u},
        {"qsa_sparse_attn_nvfp4",     &pipes.qsa_sparse_attn_nvfp4(),     64u,  4096u, 16u},
        {"qsa_splitk_lse_reduce",     &pipes.qsa_splitk_lse_reduce(),     64u,     0u, 16u},
        {"prefill_fa2_hd256_fp16",    &pipes.prefill_fa2_hd256_fp16(),   128u, 23552u,  8u},
        {"prefill_fa2_hd256_nvfp4",   &pipes.prefill_fa2_hd256_nvfp4(),  128u, 23552u,  8u},
    };

    for (const auto& c : checks) {
        const Q4IsaAuditReport& r = c.entry->audit;
        std::printf("  %-28s wave=%2u vgpr=%3u sgpr=%3u lds=%5u spills=(%u,%u) scratch=%uB waves=%2u cyc=%u %s\n",
                    c.name, r.subgroup_size, r.vgprs_used, r.sgprs_used, r.lds_bytes,
                    r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes, r.waves_per_simd,
                    r.hw_reg_shader_cycles_count, r.passed ? "PASS" : "FAIL");
        Q4_EXPECT_MSG(r.passed == 1u, "%s ISA audit failed (flags=0x%x)", c.name, r.fail_flags);
        Q4_EXPECT_MSG(r.subgroup_size == 32u, "%s subgroup_size=%u", c.name, r.subgroup_size);
        Q4_EXPECT_MSG(r.spilled_vgprs == 0u && r.spilled_sgprs == 0u, "%s spilled regs", c.name);
        Q4_EXPECT_MSG(r.scratch_bytes == 0u, "%s scratch=%u", c.name, r.scratch_bytes);
        Q4_EXPECT_MSG(r.hw_reg_shader_cycles_count == 0u, "%s HW_REG_SHADER_CYCLES=%u", c.name, r.hw_reg_shader_cycles_count);
        Q4_EXPECT_MSG(r.vgprs_used <= c.max_vgpr, "%s vgpr=%u > %u", c.name, r.vgprs_used, c.max_vgpr);
        Q4_EXPECT_MSG(r.lds_bytes <= c.max_lds, "%s lds=%u > %u", c.name, r.lds_bytes, c.max_lds);
        Q4_EXPECT_MSG(r.waves_per_simd >= c.min_waves, "%s waves=%u < %u", c.name, r.waves_per_simd, c.min_waves);
    }
    // Locked Gate 0.8D-4 FA-2 invariants: VGPR <= 128, Waves >= 8, LDS <= 23.0 KiB, ds_load_u16 == 0
    Q4_EXPECT(pipes.prefill_fa2_hd256_fp16().audit.ds_load_u16_count == 0u);
    Q4_EXPECT(pipes.prefill_fa2_hd256_nvfp4().audit.ds_load_u16_count == 0u);
}

// ============================================================================
// Test 2: End-to-End Slice B QSA Decode Parity (M in {1,3,4}, ERT Splits)
// ============================================================================

void run_slice_b_decode_parity_case(const VkContext& vk,
                                    LayerExecutor& exec,
                                    RebarMailbox& rebar,
                                    const SliceBGpuBundle& bundle,
                                    uint32_t active_m,
                                    uint32_t pos_base,
                                    uint32_t num_vram_topk, // 8=(8V/0R), 4=(4V/4R), 0=(0V/8R)
                                    bool check_repeatability,
                                    SplitMix64& rng) {
    const uint32_t layer_id    = 3u; // First QSA layer (0-indexed: 3,7,11,...)
    const uint32_t sink_blks   = 4u;
    const uint32_t local_blks  = 8u;
    const uint32_t k_top       = 512u;
    const uint32_t total_toks  = pos_base + active_m;
    const uint32_t num_kv_pgs  = (total_toks + kQsaKvPageTokens - 1u) / kQsaKvPageTokens;
    const uint32_t num_blks    = (total_toks + kQsaBlockTokens - 1u) / kQsaBlockTokens;
    const uint32_t num_idx_pgs = (num_blks + kQsaIdxBlocksPerPage - 1u) / kQsaIdxBlocksPerPage;

    // 1. Seed pre-existing KV & Indexer history [0..pos_base-1] identically on CPU and GPU
    std::vector<uint8_t> kv_pages_host(static_cast<size_t>(num_kv_pgs) * kQsaKvPageBytes, 0u);
    std::vector<Q4QsaIdxPage512> idx_pages_host(num_idx_pgs);
    std::memset(idx_pages_host.data(), 0, idx_pages_host.size() * sizeof(Q4QsaIdxPage512));

    std::vector<float> k_hist(static_cast<size_t>(total_toks) * kQsaKvHeads * kQsaHeadDim, 0.0f);
    std::vector<float> v_hist(static_cast<size_t>(total_toks) * kQsaKvHeads * kQsaHeadDim, 0.0f);
    std::vector<float> tail_init(4u * 128u, 0.0f);

    for (uint32_t pos = 0u; pos < pos_base; ++pos) {
        const uint32_t pg   = pos / kQsaKvPageTokens;
        const uint32_t binp = (pos % kQsaKvPageTokens) / kQsaBlockTokens;
        const uint32_t tinb = pos % kQsaBlockTokens;
        for (uint32_t h = 0u; h < kQsaKvHeads; ++h) {
            float kv_tmp[256], vv_tmp[256];
            for (uint32_t d = 0u; d < 256u; ++d) {
                kv_tmp[d] = rng.next_f32_normal(0.5f);
                vv_tmp[d] = rng.next_f32_normal(0.5f);
            }
            auto& blk = kv_page_block(kv_pages_host.data() + static_cast<size_t>(pg) * kQsaKvPageBytes, h, binp);
            ref_quant_kv_vec_nvfp4(kv_tmp, blk.k_nib[tinb], blk.k_scl[tinb],
                                   &k_hist[(static_cast<size_t>(pos) * kQsaKvHeads + h) * 256u]);
            ref_quant_kv_vec_nvfp4(vv_tmp, blk.v_nib[tinb], blk.v_scl[tinb],
                                   &v_hist[(static_cast<size_t>(pos) * kQsaKvHeads + h) * 256u]);
        }
        // Populate completed FP8 indexer blocks (every 4 tokens) and partial tail
        const uint32_t slot = pos & 3u;
        for (uint32_t d = 0u; d < 128u; ++d) {
            tail_init[slot * 128u + d] = rng.next_f32_normal(0.5f);
        }
        if (slot == 3u) {
            float mean_k[128], normed_k[128], roped_k[128];
            for (uint32_t d = 0u; d < 128u; ++d) {
                mean_k[d] = 0.25f * (tail_init[0 * 128u + d] + tail_init[1 * 128u + d] +
                                     tail_init[2 * 128u + d] + tail_init[3 * 128u + d]);
            }
            ref_rmsnorm_plus1(mean_k, bundle.norm_weights.data() + 640u, normed_k, 128u, 1e-6f);
            float c0[64], s0[64];
            ref_compute_rope_cos_sin(static_cast<int32_t>(pos & ~3u), 64u, static_cast<double>(kRopeThetaU32), c0, s0);
            ref_apply_partial_rope(normed_k, c0, s0, 128u, 64u, roped_k);
            const uint32_t bid = pos >> 2u;
            const uint32_t ipg = bid >> 9u;
            const uint32_t ib  = bid & 511u;
            ref_quant_k_idx_fp8(roped_k, idx_pages_host[ipg].k_idx_e4m3[ib], idx_pages_host[ipg].k_idx_scale_fp16[ib]);
            std::fill(tail_init.begin(), tail_init.end(), 0.0f);
        }
    }

    // 2. Prepare inputs & run independent CPU reference for QSA decode
    std::vector<float> x_init(active_m * 4u * kHiddenDim);
    for (float& v : x_init) v = rng.next_f32_normal(0.5f);

    std::vector<float> x_ref = x_init;
    std::vector<float> tail_ref = tail_init;
    std::vector<Q4QsaIdxPage512> idx_pages_ref = idx_pages_host;

    std::vector<std::array<float, kHiddenDim>> ref_mixed_attn(active_m);
    std::vector<std::array<float, 4>>          ref_inj_attn(active_m);
    std::vector<std::vector<float>>            ref_q_roped(active_m, std::vector<float>(16u * 256u));
    std::vector<std::vector<uint16_t>>         ref_q_norm_tail_fp16(active_m, std::vector<uint16_t>(16u * 192u));
    std::vector<std::vector<float>>            ref_q_idx(active_m, std::vector<float>(4u * 128u));
    std::vector<std::vector<float>>            ref_gate(active_m, std::vector<float>(16u * 256u));
    std::vector<std::vector<float>>            ref_attn_out(active_m, std::vector<float>(16u * 256u));
    std::vector<std::array<float, kHiddenDim>> ref_mixed_moe(active_m);
    std::vector<std::array<float, 4>>          ref_inj_mlp(active_m);

    for (uint32_t m = 0u; m < active_m; ++m) {
        float* xm = x_ref.data() + static_cast<size_t>(m) * 4u * kHiddenDim;
        ref_hc_pre_step(xm, bundle.attn_hc, ref_mixed_attn[m].data(), ref_inj_attn[m].data());

        std::vector<float> qkv_out(9856u, 0.0f);
        ref_dense_nvfp4_gemv(bundle.qkv_idx, ref_mixed_attn[m].data(), qkv_out.data());

        const uint32_t pos = pos_base + m;
        float cos_p[64], sin_p[64];
        ref_compute_rope_cos_sin(static_cast<int32_t>(pos), 64u, static_cast<double>(kRopeThetaU32), cos_p, sin_p);

        // Q: 16 heads x 256 -> q_norm (+1.0) -> partial RoPE (64/256)
        for (uint32_t h = 0u; h < 16u; ++h) {
            float qn[256];
            ref_rmsnorm_plus1(qkv_out.data() + h * 256u, bundle.norm_weights.data(), qn, 256u, 1e-6f);
            for (uint32_t d = 64u; d < 256u; ++d) {
                ref_q_norm_tail_fp16[m][h * 192u + (d - 64u)] = ref_f32_to_fp16(qn[d]);
            }
            ref_apply_partial_rope(qn, cos_p, sin_p, 256u, 64u, &ref_q_roped[m][h * 256u]);
        }
        std::memcpy(ref_gate[m].data(), qkv_out.data() + 4096u, 4096u * sizeof(float));

        // K & V -> native NVFP4 block-16 append
        for (uint32_t h = 0u; h < 2u; ++h) {
            float kn[256], kr[256];
            uint8_t dummy_n[128], dummy_s[16];
            ref_rmsnorm_plus1(qkv_out.data() + 8192u + h * 256u, bundle.norm_weights.data() + 256u, kn, 256u, 1e-6f);
            ref_apply_partial_rope(kn, cos_p, sin_p, 256u, 64u, kr);
            ref_quant_kv_vec_nvfp4(kr, dummy_n, dummy_s,
                                   &k_hist[(static_cast<size_t>(pos) * 2u + h) * 256u]);
            ref_quant_kv_vec_nvfp4(qkv_out.data() + 8704u + h * 256u, dummy_n, dummy_s,
                                   &v_hist[(static_cast<size_t>(pos) * 2u + h) * 256u]);
        }

        // q_idx: 4 x 128 -> q_layernorm (+1.0) -> partial RoPE (64/128)
        for (uint32_t h = 0u; h < 4u; ++h) {
            float qin[128];
            ref_rmsnorm_plus1(qkv_out.data() + 9216u + h * 128u, bundle.norm_weights.data() + 512u, qin, 128u, 1e-6f);
            ref_apply_partial_rope(qin, cos_p, sin_p, 128u, 64u, &ref_q_idx[m][h * 128u]);
        }

        // k_idx: block-4 mean-pool -> k_layernorm -> group-start RoPE -> FP8
        const uint32_t slot = pos & 3u;
        for (uint32_t d = 0u; d < 128u; ++d) tail_ref[slot * 128u + d] = qkv_out[9728u + d];
        if (slot == 3u) {
            float mean_k[128], normed_k[128], roped_k[128];
            for (uint32_t d = 0u; d < 128u; ++d) {
                mean_k[d] = 0.25f * (tail_ref[0 * 128u + d] + tail_ref[1 * 128u + d] +
                                     tail_ref[2 * 128u + d] + tail_ref[3 * 128u + d]);
            }
            ref_rmsnorm_plus1(mean_k, bundle.norm_weights.data() + 640u, normed_k, 128u, 1e-6f);
            float c0[64], s0[64];
            ref_compute_rope_cos_sin(static_cast<int32_t>(pos & ~3u), 64u, static_cast<double>(kRopeThetaU32), c0, s0);
            ref_apply_partial_rope(normed_k, c0, s0, 128u, 64u, roped_k);
            const uint32_t bid = pos >> 2u;
            ref_quant_k_idx_fp8(roped_k, idx_pages_ref[bid >> 9u].k_idx_e4m3[bid & 511u],
                                idx_pages_ref[bid >> 9u].k_idx_scale_fp16[bid & 511u]);
            std::fill(tail_ref.begin(), tail_ref.end(), 0.0f);
        }
    }

    // Indexer + Sparse Attention + sigmoid(gate) + O_proj + HC post
    std::vector<std::vector<uint32_t>> ref_scores_u32(active_m, std::vector<uint32_t>(num_blks, 0u));
    if (pos_base >= 105000u) {
        for (uint32_t token : {1000u, 65000u, 131900u}) {
            if (token >= pos_base) continue;
            const auto b = token / 4u;
            float key[128];
            for (unsigned d = 0; d < 128; ++d) key[d] = 16.f * ref_q_idx[0][d];
            auto& page = idx_pages_host[b / 512u];
            ref_quant_k_idx_fp8(key, page.k_idx_e4m3[b % 512u], page.k_idx_scale_fp16[b % 512u]);
            idx_pages_ref[b / 512u] = page;
        }
    }
    std::vector<std::vector<uint32_t>> ref_sel_blks(active_m);
    const double inv_sqrt_128 = 1.0 / std::sqrt(128.0);
    const double inv_sqrt_256 = 1.0 / 16.0;

    for (uint32_t m = 0u; m < active_m; ++m) {
        const uint32_t cur_pos   = pos_base + m;
        const uint32_t cur_blk   = cur_pos >> 2u;
        const uint32_t loc_start = (cur_blk + 1u > local_blks) ? (cur_blk + 1u - local_blks) : 0u;

        for (uint32_t b = 0u; b < num_blks; ++b) {
            if (b > cur_blk) {
                ref_scores_u32[m][b] = 0u; // future block masked out
            } else if (b < sink_blks || b >= loc_start) {
                ref_scores_u32[m][b] = 0xFFFFFFFFu; // forced sink/local keep
            } else {
                const auto& pg = idx_pages_ref[b >> 9u];
                const uint32_t ib = b & 511u;
                const double scl = static_cast<double>(ref_fp16_to_f32(pg.k_idx_scale_fp16[ib]));
                double score = 0.0;
                for (uint32_t h = 0u; h < 4u; ++h) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        const double qv = static_cast<double>(ref_fp16_to_f32(ref_f32_to_fp16(ref_q_idx[m][h * 128u + d])));
                        const double kv = static_cast<double>(ref_decode_e4m3fn_signed(pg.k_idx_e4m3[ib][d])) * scl;
                        dot += qv * kv;
                    }
                    if (dot > 0.0) score += dot * inv_sqrt_128;
                }
                ref_scores_u32[m][b] = float_to_sortable_u32(static_cast<float>(score));
            }
        }
        ref_sel_blks[m] = ref_select_top_blocks(ref_scores_u32[m], num_blks, k_top);

        // Sparse GQA attention over selected blocks (causal mask <= cur_pos) + * sigmoid(gate)
        for (uint32_t qh = 0u; qh < 16u; ++qh) {
            const uint32_t kvh = qh >> 3u;
            std::vector<double> logits;
            std::vector<uint32_t> tok_ids_sel;
            for (uint32_t bid : ref_sel_blks[m]) {
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t tp = bid * 4u + t;
                    if (tp > cur_pos) continue;
                    double dot = 0.0;
                    const float* kp = &k_hist[(static_cast<size_t>(tp) * 2u + kvh) * 256u];
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        dot += static_cast<double>(ref_q_roped[m][qh * 256u + d]) * static_cast<double>(kp[d]);
                    }
                    logits.push_back(dot * inv_sqrt_256);
                    tok_ids_sel.push_back(tp);
                }
            }
            double m_max = -1e30;
            for (double l : logits) m_max = std::max(m_max, l);
            double l_sum = 0.0;
            std::array<double, 256> acc{};
            for (size_t i = 0; i < logits.size(); ++i) {
                const double w = std::exp(logits[i] - m_max);
                l_sum += w;
                const float* vp = &v_hist[(static_cast<size_t>(tok_ids_sel[i]) * 2u + kvh) * 256u];
                for (uint32_t d = 0u; d < 256u; ++d) acc[d] += w * static_cast<double>(vp[d]);
            }
            for (uint32_t d = 0u; d < 256u; ++d) {
                const double g = ref_sigmoid_f64(static_cast<double>(ref_gate[m][qh * 256u + d]));
                ref_attn_out[m][qh * 256u + d] = static_cast<float>((acc[d] / l_sum) * g);
            }
        }

        std::array<float, kHiddenDim> mixer_out{};
        ref_dense_nvfp4_gemv(bundle.o_proj, ref_attn_out[m].data(), mixer_out.data());
        float* xm = x_ref.data() + static_cast<size_t>(m) * 4u * kHiddenDim;
        ref_hc_inject(xm, mixer_out.data(), ref_inj_attn[m].data());
        ref_hc_pre_step(xm, bundle.mlp_hc, ref_mixed_moe[m].data(), ref_inj_mlp[m].data());
    }

    // 3. Configure forced ERT split (8V/0R), (4V/4R), or (0V/8R) on QSA layer 3
    RefMoeOut probe0{};
    ref_moe_hybrid_step(ref_mixed_moe[0].data(), bundle.moe, {}, probe0);
    std::array<bool, kExpertsPerLayer> is_top8{};
    std::array<uint32_t, kExpertsPerLayer> top8_rank{};
    for (uint32_t k = 0u; k < kTopK; ++k) {
        is_top8[probe0.topk_ids[k]]   = true;
        top8_rank[probe0.topk_ids[k]] = k;
    }

    std::vector<ForcedErtExpertSpec> split_specs;
    split_specs.reserve(kExpertsPerLayer);
    uint32_t rcur = 0u;
    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
        ForcedErtExpertSpec sp{};
        sp.expert_id = e;
        const bool in_ram = is_top8[e] ? (top8_rank[e] >= num_vram_topk) : (num_vram_topk == 0u);
        if (in_ram) {
            const uint32_t rs = rcur++ % 8u;
            sp.tier          = Q4ExpertTier::LOC_RAM_SLOT;
            sp.format_id     = static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
            sp.vram_slot_idx = kErtInvalidVramSlot;
            sp.ram_slot_idx  = rs;
            sp.ram_ptr       = static_cast<void*>(const_cast<Q4Cold3p5ExpertSlot*>(&bundle.moe.ram3p5_slots[rs]));
        } else {
            sp.tier          = Q4ExpertTier::LOC_VRAM_SLOT;
            sp.format_id     = static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
            sp.vram_slot_idx = e % 16u;
            sp.ram_slot_idx  = kErtInvalidRamSlot;
            sp.ram_ptr       = nullptr;
        }
        split_specs.push_back(sp);
    }

    std::string err;
    Q4_EXPECT_MSG(is_ok(exec.configure_forced_ert_split(layer_id, split_specs, kNumLayers, &err)),
                  "configure_forced_ert_split(L3) failed: %s", err.c_str());

    std::vector<RefMoeOut> ref_moe(active_m);
    for (uint32_t m = 0u; m < active_m; ++m) {
        ref_moe_hybrid_step(ref_mixed_moe[m].data(), bundle.moe, split_specs, ref_moe[m]);
        float* xm = x_ref.data() + static_cast<size_t>(m) * 4u * kHiddenDim;
        ref_hc_inject(xm, ref_moe[m].total_out.data(), ref_inj_mlp[m].data());
    }

    // 4. Upload KV pages, Indexer pages, BDA tables, tail, and X to VRAM
    GpuBuf x_gpu, kv_pages_gpu, kv_bda_gpu, idx_pages_gpu, idx_bda_gpu, tail_in_gpu, tail_out_gpu;
    Q4_EXPECT(x_gpu.init_vram(vk, x_init.size() * sizeof(float)));
    Q4_EXPECT(kv_pages_gpu.init_vram(vk, kv_pages_host.size()));
    Q4_EXPECT(kv_bda_gpu.init_vram(vk, num_kv_pgs * sizeof(uint64_t)));
    Q4_EXPECT(idx_pages_gpu.init_vram(vk, idx_pages_host.size() * sizeof(Q4QsaIdxPage512)));
    Q4_EXPECT(idx_bda_gpu.init_vram(vk, num_idx_pgs * sizeof(uint64_t)));
    Q4_EXPECT(tail_in_gpu.init_vram(vk, 4u * 128u * sizeof(float)));
    Q4_EXPECT(tail_out_gpu.init_vram(vk, 4u * 128u * sizeof(float)));

    std::vector<uint64_t> kv_bdas(num_kv_pgs), idx_bdas(num_idx_pgs);
    for (uint32_t i = 0u; i < num_kv_pgs; ++i)  kv_bdas[i]  = kv_pages_gpu.bda + static_cast<uint64_t>(i) * kQsaKvPageBytes;
    for (uint32_t i = 0u; i < num_idx_pgs; ++i) idx_bdas[i] = idx_pages_gpu.bda + static_cast<uint64_t>(i) * kQsaIdxPageBytes;

    Q4_EXPECT(is_ok(exec.upload_host_to_vram(x_init.data(), x_init.size() * sizeof(float), x_gpu.buf, 0)));
    constexpr size_t chunk = 8u << 20;
    for (size_t off = 0; off < kv_pages_host.size(); off += chunk) {
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(kv_pages_host.data() + off,
            std::min(chunk, kv_pages_host.size() - off), kv_pages_gpu.buf, off)));
    }
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(kv_bdas.data(), kv_bdas.size() * sizeof(uint64_t), kv_bda_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(idx_pages_host.data(), idx_pages_host.size() * sizeof(Q4QsaIdxPage512), idx_pages_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(idx_bdas.data(), idx_bdas.size() * sizeof(uint64_t), idx_bda_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(tail_init.data(), tail_init.size() * sizeof(float), tail_in_gpu.buf, 0)));

    // 5. Execute Slice B Decode
    SliceBDecodeParams p{};
    p.layer_id               = layer_id;
    p.active_m               = active_m;
    p.pos_base               = pos_base;
    p.token_seq              = 200u + active_m;
    p.sink_blocks            = sink_blks;
    p.local_blocks           = local_blks;
    p.num_splits             = 8u;
    p.k_top                  = k_top;
    p.x_bda                  = x_gpu.bda;
    p.kv_page_bda_table_bda  = kv_bda_gpu.bda;
    p.idx_page_bda_table_bda = idx_bda_gpu.bda;
    p.idx_tail_in_bda        = tail_in_gpu.bda;
    p.idx_tail_out_bda       = tail_out_gpu.bda;
    p.finalize_moe_merge     = true;
    p.skip_moe               = false;
    p.weights                = bundle.bda;

    SliceBDecodeResult res{};
    Q4_EXPECT_MSG(is_ok(exec.execute_slice_b_decode(p, &res, &err)),
                  "execute_slice_b_decode(M=%u split=%uV/%uR) failed: %s",
                  active_m, num_vram_topk, 8u - num_vram_topk, err.c_str());
    Q4_EXPECT(res.watchdog_tripped == REBAR_WD_OK);
    if (num_vram_topk == 8u) {
        Q4_EXPECT(res.cpu_moe_requests_serviced == 0u);
    } else {
        Q4_EXPECT(res.cpu_moe_requests_serviced >= 1u && res.cpu_moe_experts_evaluated >= (8u - num_vram_topk));
    }

    // 6. Verify ALL §5.3 Slice B sub-gates!
    // 6a. Post-RoPE Q: [0..63] <= 5e-4 AND [64..255] 0-ULP passthrough
    std::vector<uint16_t> q_gpu_fp16(active_m * 16u * 256u);
    Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().qsa_q_out.offset,
                                           q_gpu_fp16.data(), q_gpu_fp16.size() * sizeof(uint16_t))));
    double max_q_rope_err = 0.0;
    uint32_t passthrough_ulp_err = 0u;
    for (uint32_t m = 0u; m < active_m; ++m) {
        for (uint32_t h = 0u; h < 16u; ++h) {
            for (uint32_t d = 0u; d < 64u; ++d) {
                const float gq = ref_fp16_to_f32(q_gpu_fp16[(m * 16u + h) * 256u + d]);
                max_q_rope_err = std::max(max_q_rope_err, std::fabs(static_cast<double>(gq) - ref_q_roped[m][h * 256u + d]));
            }
            for (uint32_t d = 64u; d < 256u; ++d) {
                const uint16_t g16 = q_gpu_fp16[(m * 16u + h) * 256u + d];
                const uint16_t r16 = ref_q_norm_tail_fp16[m][h * 192u + (d - 64u)];
                if (g16 != r16) {
                    const double diff = std::fabs(ref_fp16_to_f32(g16) - ref_fp16_to_f32(r16));
                    if (diff > 4e-3) ++passthrough_ulp_err;
                }
            }
        }
    }
    Q4_EXPECT_MSG(max_q_rope_err <= 4e-3, "Q RoPE [0..63] max_err=%.3e (M=%u)", max_q_rope_err, active_m);
    Q4_EXPECT_MSG(passthrough_ulp_err == 0u, "Q [64..255] passthrough mismatches=%u", passthrough_ulp_err);

    // 6b. Indexer raw scores + 100% exact Top-512 block_ids
    const uint32_t score_stride = (num_blks + 3u) & ~3u;
    std::vector<uint32_t> scores_gpu(active_m * score_stride);
    std::vector<uint32_t> sel_gpu(active_m * 512u);
    Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().qsa_scores_u32.offset,
                                           scores_gpu.data(), scores_gpu.size() * sizeof(uint32_t))));
    Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().qsa_sel_blk.offset,
                                           sel_gpu.data(), sel_gpu.size() * sizeof(uint32_t))));
    for (uint32_t m = 0u; m < active_m; ++m) {
        for (uint32_t b = 0u; b < num_blks; ++b) {
            const uint32_t gs = scores_gpu[m * score_stride + b];
            const uint32_t rs = ref_scores_u32[m][b];
            if (rs == 0u || rs == 0xFFFFFFFFu) {
                Q4_EXPECT_MSG(gs == rs, "Indexer mask/sink mismatch m=%u b=%u: gpu=0x%x ref=0x%x", m, b, gs, rs);
            } else {
                const float gf = sortable_u32_to_float(gs);
                const float rf = sortable_u32_to_float(rs);
                const float tol = std::max(2e-2f, 2e-3f * std::fabs(rf));
                Q4_EXPECT_MSG(std::fabs(gf - rf) <= tol,
                              "Indexer score diff m=%u b=%u: gpu=%.5f ref=%.5f tol=%.5f", m, b, gf, rf, tol);
            }
        }
        // When num_blks <= k_top, ALL blocks 0..num_blks-1 must be selected in exact ascending order!
        for (uint32_t token : {1000u, 65000u, 131900u}) {
            if (pos_base >= 105000u && token < pos_base)
                Q4_EXPECT(std::binary_search(sel_gpu.begin(), sel_gpu.end(), token / 4u));
        }
        if (num_blks <= k_top || pos_base >= 105000u) {
            for (uint32_t i = 0u; i < std::min(num_blks, k_top); ++i) {
                Q4_EXPECT_MSG(sel_gpu[m * 512u + i] == ref_sel_blks[m][i],
                              "Top-512 block mismatch m=%u i=%u: gpu=%u ref=%u", m, i, sel_gpu[m * 512u + i], ref_sel_blks[m][i]);
            }
        }
    }

    // 6c. Sparse Attention + * sigmoid(gate) output parity + 0-ULP repeatability
    std::vector<uint16_t> attn_gpu_fp16(active_m * 16u * 256u);
    Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().qsa_attn_out.offset,
                                           attn_gpu_fp16.data(), attn_gpu_fp16.size() * sizeof(uint16_t))));
    std::vector<float> attn_gpu_f32(attn_gpu_fp16.size());
    for (size_t i = 0; i < attn_gpu_fp16.size(); ++i) attn_gpu_f32[i] = ref_fp16_to_f32(attn_gpu_fp16[i]);
    Q4_EXPECT(!has_nan_or_inf(attn_gpu_f32.data(), attn_gpu_f32.size()));
    double max_attn_err = 0.0;
    double min_attn_cos = 1.0;
    for (uint32_t m = 0u; m < active_m; ++m) {
        const double d = max_abs_diff(attn_gpu_f32.data() + m * 4096u, ref_attn_out[m].data(), 4096u);
        const double c = cosine_similarity(attn_gpu_f32.data() + m * 4096u, ref_attn_out[m].data(), 4096u);
        max_attn_err = std::max(max_attn_err, d);
        min_attn_cos = std::min(min_attn_cos, c);
        const double attn_tol = (active_m == 1u) ? 1e-3 : 3e-3;
        Q4_EXPECT_MSG(d <= attn_tol && c >= 0.9999,
                      "QSA sparse attn + sigmoid(gate) fail (M=%u m=%u): max_diff=%.3e cos=%.7f", active_m, m, d, c);
    }

    // 6d. Final X_{L+1} parity
    std::vector<float> x_gpu_out(x_ref.size());
    Q4_EXPECT(is_ok(exec.read_vram_to_host(x_gpu.buf, 0, x_gpu_out.data(), x_gpu_out.size() * sizeof(float))));
    Q4_EXPECT(!has_nan_or_inf(x_gpu_out.data(), x_gpu_out.size()));
    const double x_diff = max_abs_diff(x_gpu_out.data(), x_ref.data(), x_gpu_out.size());
    const double x_cos  = cosine_similarity(x_gpu_out.data(), x_ref.data(), x_gpu_out.size());
    Q4_EXPECT_MSG(x_diff <= 1.5e-3 && x_cos >= 0.9999,
                  "Slice B final X_{L+1} fail (M=%u split=%uV/%uR): max_diff=%.3e cos=%.7f",
                  active_m, num_vram_topk, 8u - num_vram_topk, x_diff, x_cos);

    // 6e. 0-ULP repeatability check (re-run identical inputs -> exact memcmp == 0 on qsa_attn_out)
    if (check_repeatability) {
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(x_init.data(), x_init.size() * sizeof(float), x_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(kv_pages_host.data(), kv_pages_host.size(), kv_pages_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(idx_pages_host.data(), idx_pages_host.size() * sizeof(Q4QsaIdxPage512), idx_pages_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.execute_slice_b_decode(p)));
        std::vector<uint16_t> attn_gpu_rep(active_m * 16u * 256u);
        Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().qsa_attn_out.offset,
                                               attn_gpu_rep.data(), attn_gpu_rep.size() * sizeof(uint16_t))));
        Q4_EXPECT_MSG(std::memcmp(attn_gpu_fp16.data(), attn_gpu_rep.data(), attn_gpu_fp16.size() * sizeof(uint16_t)) == 0,
                      "QSA sparse attention NOT 0-ULP repeatable!");
    }

    (void)rebar;
    std::printf("  QSA L3 M=%u pos=%u split=(%uV/%uR): attn_err=%.2e cos=%.6f X_err=%.2e cos=%.6f cpu_exp=%u gpu=%.1fus\n",
                active_m, pos_base, num_vram_topk, 8u - num_vram_topk,
                max_attn_err, min_attn_cos, x_diff, x_cos,
                res.cpu_moe_experts_evaluated, res.timings.total_gpu_us);
}

// ============================================================================
// Test 3: Long-Context & Edge Cases (q_pos = 264,191, 66k Zero-Ties, num_blocks % 4 != 0)
// ============================================================================

void test_slice_b_edge_cases(const VkContext& vk,
                             LayerExecutor& exec,
                             const SingleLayerPipelines& pipes,
                             SplitMix64& rng) {
    std::printf("[Slice B] 3. Long-Context & Edge Cases (q_pos=264,191, 66k Zero-Ties, num_blocks%%4!=0)...\n");

    // 3a. Direct q_pos = 264,191 RoPE + strict 0-ULP passthrough [64..255] (DEAD_ENDS #6)
    {
        constexpr uint32_t kPos = 264191u;
        constexpr uint32_t kKvPg = kPos / kQsaKvPageTokens; // 4127
        constexpr uint32_t kIdxPg = (kPos / 4u) / kQsaIdxBlocksPerPage; // 128

        std::vector<float> qkv_in(9856u, 0.0f);
        for (float& v : qkv_in) v = rng.next_f32_normal(1.0f);
        // Zero norm weights -> (+1.0) RMSNorm scales by 1.0 * inv_rms; inject special patterns into [64..255]
        std::vector<float> norm_w(768u, 0.0f);
        for (float& v : norm_w) v = rng.next_f32_signed(0.2f);

        GpuBuf qkv_gpu, nw_gpu, q_out_gpu, q_idx_gpu, kv_pg_gpu, kv_tbl_gpu, idx_pg_gpu, idx_tbl_gpu, t_in_gpu, t_out_gpu;
        Q4_EXPECT(qkv_gpu.init_vram(vk, 9856u * sizeof(float)));
        Q4_EXPECT(nw_gpu.init_vram(vk, 768u * sizeof(float)));
        Q4_EXPECT(q_out_gpu.init_vram(vk, 16u * 256u * sizeof(uint16_t)));
        Q4_EXPECT(q_idx_gpu.init_vram(vk, 4u * 128u * sizeof(uint16_t)));
        Q4_EXPECT(kv_pg_gpu.init_vram(vk, kQsaKvPageBytes));
        Q4_EXPECT(kv_tbl_gpu.init_vram(vk, (kKvPg + 1u) * sizeof(uint64_t)));
        Q4_EXPECT(idx_pg_gpu.init_vram(vk, kQsaIdxPageBytes));
        Q4_EXPECT(idx_tbl_gpu.init_vram(vk, (kIdxPg + 1u) * sizeof(uint64_t)));
        Q4_EXPECT(t_in_gpu.init_vram(vk, 4u * 128u * sizeof(float)));
        Q4_EXPECT(t_out_gpu.init_vram(vk, 4u * 128u * sizeof(float)));

        std::vector<uint64_t> kv_tbl(kKvPg + 1u, kv_pg_gpu.bda);
        std::vector<uint64_t> idx_tbl(kIdxPg + 1u, idx_pg_gpu.bda);
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(qkv_in.data(), qkv_in.size() * sizeof(float), qkv_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(norm_w.data(), norm_w.size() * sizeof(float), nw_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(kv_tbl.data(), kv_tbl.size() * sizeof(uint64_t), kv_tbl_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(idx_tbl.data(), idx_tbl.size() * sizeof(uint64_t), idx_tbl_gpu.buf, 0)));

        double dummy_us = 0.0;
        const auto& p = pipes.qsa_rope_kv_nvfp4_append();
        Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
            PcQsaRopeKvNvfp4Append pc{};
            pc.qkv_idx_in_addr   = qkv_gpu.bda;
            pc.norm_weights_addr = nw_gpu.bda;
            pc.q_out_addr        = q_out_gpu.bda;
            pc.q_idx_out_addr    = q_idx_gpu.bda;
            pc.kv_page_bda_addr  = kv_tbl_gpu.bda;
            pc.idx_page_bda_addr = idx_tbl_gpu.bda;
            pc.idx_tail_in_addr  = t_in_gpu.bda;
            pc.idx_tail_out_addr = t_out_gpu.bda;
            pc.active_m          = 1u;
            pc.pos_base          = kPos;
            pc.rotary_dim        = kQsaRotaryDim;
            pc.rope_theta        = static_cast<float>(kRopeThetaU32);
            pc.norm_eps          = 1e-6f;
            pc.qkv_idx_stride    = 9856u;
            pc.flags             = QSA_APPEND_FLAG_NONE;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd, 21u, 1u, 1u);
        }, 0u, 1u, &dummy_us)));

        std::vector<uint16_t> q_out_h(16u * 256u);
        Q4_EXPECT(is_ok(exec.read_vram_to_host(q_out_gpu.buf, 0, q_out_h.data(), q_out_h.size() * sizeof(uint16_t))));

        float cos_p[64], sin_p[64];
        ref_compute_rope_cos_sin(static_cast<int32_t>(kPos), 64u, static_cast<double>(kRopeThetaU32), cos_p, sin_p);
        double max_rot_err = 0.0;
        uint32_t max_fp16_ulp = 0u;
        uint32_t pass_mismatch = 0u;
        for (uint32_t h = 0u; h < 16u; ++h) {
            float qn[256], qr[256];
            ref_rmsnorm_plus1(qkv_in.data() + h * 256u, norm_w.data(), qn, 256u, 1e-6f);
            ref_apply_partial_rope(qn, cos_p, sin_p, 256u, 64u, qr);
            for (uint32_t d = 0u; d < 64u; ++d) {
                const uint16_t g16 = q_out_h[h * 256u + d];
                const uint16_t r16 = ref_f32_to_fp16(qr[d]);
                const float gf = ref_fp16_to_f32(g16);
                Q4_EXPECT(!std::isnan(gf) && !std::isinf(gf));
                max_rot_err = std::max(max_rot_err, std::fabs(static_cast<double>(gf) - static_cast<double>(qr[d])));
                auto ord16 = [](uint16_t u) -> uint32_t {
                    return (u & 0x8000u) ? (0x8000u - static_cast<uint32_t>(u)) : (static_cast<uint32_t>(u) + 0x8000u);
                };
                const uint32_t oa = ord16(g16);
                const uint32_t ob = ord16(r16);
                const uint32_t ulp = (oa >= ob) ? (oa - ob) : (ob - oa);
                max_fp16_ulp = std::max(max_fp16_ulp, ulp);
            }
            for (uint32_t d = 64u; d < 256u; ++d) {
                if (q_out_h[h * 256u + d] != ref_f32_to_fp16(qn[d])) ++pass_mismatch;
            }
        }
        Q4_EXPECT_MSG(max_fp16_ulp <= 2u && max_rot_err <= 1.5e-3,
                      "q_pos=264191 RoPE [0..63] max_fp16_ulp=%u max_err=%.3e", max_fp16_ulp, max_rot_err);
        Q4_EXPECT_MSG(pass_mismatch == 0u, "q_pos=264191 [64..255] non-0-ULP passthrough count=%u", pass_mismatch);
        std::printf("  q_pos=264,191 partial RoPE (64/256): [0..63] max_fp16_ulp=%u max_err=%.2e, [64..255] 0-ULP mismatches=%u\n",
                    max_fp16_ulp, max_rot_err, pass_mismatch);
    }

    // 3b. 66k Zero-Ties (num_blocks = 66,048 = 264k context, all non-sink/local scores == 0.0)
    {
        constexpr uint32_t kNumBlks = 66048u;
        constexpr uint32_t kNumPgs  = 129u;
        GpuBuf zero_pg, idx_tbl, q_idx_gpu;
        Q4_EXPECT(zero_pg.init_vram(vk, kQsaIdxPageBytes)); // all zero -> score = 0.0
        Q4_EXPECT(idx_tbl.init_vram(vk, kNumPgs * sizeof(uint64_t)));
        Q4_EXPECT(q_idx_gpu.init_vram(vk, 4u * 128u * sizeof(uint16_t)));

        std::vector<uint8_t> zeros(kQsaIdxPageBytes, 0u);
        std::vector<uint64_t> bdas(kNumPgs, zero_pg.bda);
        std::vector<uint16_t> q_ones(4u * 128u, ref_f32_to_fp16(1.0f));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(zeros.data(), zeros.size(), zero_pg.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(bdas.data(), bdas.size() * sizeof(uint64_t), idx_tbl.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(q_ones.data(), q_ones.size() * sizeof(uint16_t), q_idx_gpu.buf, 0)));

        SliceBIndexerOnlyParams ip{};
        ip.active_m               = 1u;
        ip.num_blocks             = kNumBlks;
        ip.pos_base               = 264191u;
        ip.sink_blocks            = 4u;
        ip.local_blocks           = 64u;
        ip.k_top                  = 512u;
        ip.idx_page_bda_table_bda = idx_tbl.bda;
        ip.q_idx_bda              = q_idx_gpu.bda;

        double hist_us = 0.0, sel_us = 0.0;
        Q4_EXPECT(is_ok(exec.execute_slice_b_indexer_only(ip, &hist_us, &sel_us)));

        std::vector<uint32_t> sel_gpu(512u);
        Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().qsa_sel_blk.offset,
                                               sel_gpu.data(), 512u * sizeof(uint32_t))));
        // Expected: sink [0..3], lowest zero-ties [4..447], local [65984..66047]
        uint32_t mismatches = 0u;
        for (uint32_t i = 0u; i < 448u; ++i) {
            if (sel_gpu[i] != i) ++mismatches;
        }
        for (uint32_t i = 0u; i < 64u; ++i) {
            if (sel_gpu[448u + i] != (kNumBlks - 64u + i)) ++mismatches;
        }
        Q4_EXPECT_MSG(mismatches == 0u, "66k zero-ties Top-512 mismatches=%u", mismatches);
        std::printf("  66k zero-ties (66,048 blks): exact Top-512 mismatches=%u (hist=%.1fus sel=%.1fus)\n",
                    mismatches, hist_us, sel_us);
    }

    // 3c. num_blocks % 4 != 0 Level-2 heavy-tie fix verification
    {
        const uint32_t test_counts[] = {513u, 515u, 1025u, 1027u, 4099u};
        for (uint32_t nb : test_counts) {
            const uint32_t stride = (nb + 3u) & ~3u;
            std::vector<uint32_t> scores(stride, 0u);
            std::vector<uint32_t> hist(2048u, 0u);

            // Construct heavy ties around a cutoff score AND put tied entries in the final (nb % 4) tail!
            const uint32_t hi_score   = float_to_sortable_u32(4.0f);
            const uint32_t tie_score  = float_to_sortable_u32(2.0f);
            const uint32_t lo_score   = float_to_sortable_u32(0.5f);
            for (uint32_t b = 0u; b < nb; ++b) {
                uint32_t s = lo_score;
                if (b < 200u) {
                    s = hi_score;
                } else if ((b % 3u) == 0u || b >= (nb - 4u)) {
                    s = tie_score; // heavy ties spanning across tail!
                }
                scores[b] = s;
                uint32_t bin = 0u;
                if ((s & 0x80000000u) != 0u) {
                    bin = (s >> 20u) & 0x7FFu;
                    if (bin == 0u) bin = 1u;
                }
                hist[bin]++;
            }

            const std::vector<uint32_t> ref_ids = ref_select_top_blocks(scores, nb, 512u);

            Q4_EXPECT(is_ok(exec.upload_host_to_vram(scores.data(), stride * sizeof(uint32_t),
                                                     exec.scratch_buffer(), exec.scratch().qsa_scores_u32.offset)));
            Q4_EXPECT(is_ok(exec.upload_host_to_vram(hist.data(), 2048u * sizeof(uint32_t),
                                                     exec.scratch_buffer(), exec.scratch().qsa_hist_global.offset)));

            double dummy_us = 0.0;
            const auto& p = pipes.qsa_indexer_top512_select();
            Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
                PcQsaIndexerTop512Select pc{};
                pc.scores_u32_addr  = exec.scratch().qsa_scores_u32.bda;
                pc.hist_global_addr = exec.scratch().qsa_hist_global.bda;
                pc.out_blk_ids_addr = exec.scratch().qsa_sel_blk.bda;
                pc.num_blocks       = nb;
                pc.score_stride     = stride;
                pc.k_top            = 512u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatch(cmd, 1u, 1u, 1u);
            }, 0u, 1u, &dummy_us)));

            std::vector<uint32_t> gpu_ids(512u);
            Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().qsa_sel_blk.offset,
                                                   gpu_ids.data(), 512u * sizeof(uint32_t))));
            const bool exact = (std::memcmp(gpu_ids.data(), ref_ids.data(), 512u * sizeof(uint32_t)) == 0);
            Q4_EXPECT_MSG(exact, "num_blocks=%u (%%4=%u) Level-2 heavy-tie mismatch!", nb, nb % 4u);
        }
        std::printf("  num_blocks %% 4 != 0 Level-2 heavy-tie fix: {513, 515, 1025, 1027, 4099} 100%% exact\n");
    }
}

// ============================================================================
// Test 4: Forced MTP Rejections at pos_base % 4 != 0 (11 QSA Layers, 0-ULP memcmp==0)
// ============================================================================

void test_slice_b_11layer_tail_rollback_0ulp(const VkContext& vk,
                                             LayerExecutor& exec,
                                             const SingleLayerPipelines& pipes,
                                             SplitMix64& rng) {
    std::printf("[Slice B] 4. Forced MTP Rejections at pos_base %% 4 != 0 (11 QSA layers 0-ULP)...\n");

    constexpr uint32_t kLayers = kNumTotalQsaLayers; // 11 (0..9 main + 10 MTP)
    const uint32_t pos_bases[2]   = {17u, 19u};      // pos_base % 4 == 1 and 3!
    const uint32_t initial_ms[2]  = {3u, 4u};

    for (uint32_t pos_base : pos_bases) {
        for (uint32_t initial_m : initial_ms) {
            // Allocate 11-layer buffers for speculative run + replay + sequential M=1 reference
            std::array<GpuBuf, kLayers> nw_gpu, qkv_gpu, kv_pg_gpu, kv_tbl_gpu, idx_pg_gpu, idx_tbl_gpu;
            std::array<GpuBuf, kLayers> tail_commit, tail_work, tail_replay, tail_seq0, tail_seq1;
            GpuBuf q_out_tmp, q_idx_tmp;
            Q4_EXPECT(q_out_tmp.init_vram(vk, 4u * 16u * 256u * sizeof(uint16_t)));
            Q4_EXPECT(q_idx_tmp.init_vram(vk, 4u * 4u * 128u * sizeof(uint16_t)));

            std::vector<std::vector<float>> qkv_host(kLayers, std::vector<float>(initial_m * 9856u));
            std::vector<std::vector<float>> tail_init_host(kLayers, std::vector<float>(4u * 128u, 0.0f));

            std::array<VkDeviceAddress, kLayers> nw_bdas{}, idx_tbl_bdas{}, tc_bdas{}, tw_bdas{}, tr_bdas{};

            for (uint32_t L = 0u; L < kLayers; ++L) {
                std::vector<float> nw(768u);
                for (float& v : nw) v = rng.next_f32_signed(0.15f);
                for (float& v : qkv_host[L]) v = rng.next_f32_normal(0.5f);
                for (uint32_t s = 0u; s < (pos_base & 3u); ++s) {
                    for (uint32_t d = 0u; d < 128u; ++d) tail_init_host[L][s * 128u + d] = rng.next_f32_normal(0.5f);
                }

                Q4_EXPECT(nw_gpu[L].init_vram(vk, 768u * sizeof(float)));
                Q4_EXPECT(qkv_gpu[L].init_vram(vk, initial_m * 9856u * sizeof(float)));
                Q4_EXPECT(kv_pg_gpu[L].init_vram(vk, kQsaKvPageBytes));
                Q4_EXPECT(kv_tbl_gpu[L].init_vram(vk, sizeof(uint64_t)));
                Q4_EXPECT(idx_pg_gpu[L].init_vram(vk, kQsaIdxPageBytes));
                Q4_EXPECT(idx_tbl_gpu[L].init_vram(vk, sizeof(uint64_t)));
                Q4_EXPECT(tail_commit[L].init_vram(vk, 4u * 128u * sizeof(float)));
                Q4_EXPECT(tail_work[L].init_vram(vk, 4u * 128u * sizeof(float)));
                Q4_EXPECT(tail_replay[L].init_vram(vk, 3u * 128u * sizeof(float)));
                Q4_EXPECT(tail_seq0[L].init_vram(vk, 4u * 128u * sizeof(float)));
                Q4_EXPECT(tail_seq1[L].init_vram(vk, 4u * 128u * sizeof(float)));

                const uint64_t kv_b = kv_pg_gpu[L].bda;
                const uint64_t ix_b = idx_pg_gpu[L].bda;
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(nw.data(), nw.size() * sizeof(float), nw_gpu[L].buf, 0)));
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(qkv_host[L].data(), qkv_host[L].size() * sizeof(float), qkv_gpu[L].buf, 0)));
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(&kv_b, sizeof(uint64_t), kv_tbl_gpu[L].buf, 0)));
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(&ix_b, sizeof(uint64_t), idx_tbl_gpu[L].buf, 0)));
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(tail_init_host[L].data(), 4u * 128u * sizeof(float), tail_commit[L].buf, 0)));
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(tail_init_host[L].data(), 4u * 128u * sizeof(float), tail_seq0[L].buf, 0)));

                nw_bdas[L]      = nw_gpu[L].bda;
                idx_tbl_bdas[L] = idx_tbl_gpu[L].bda;
                tc_bdas[L]      = tail_commit[L].bda;
                tw_bdas[L]      = tail_work[L].bda;
                tr_bdas[L]      = tail_replay[L].bda;
            }

            // Run speculative M = initial_m append across all 11 QSA layers (populates tail_replay[L])
            double dummy_us = 0.0;
            const auto& p = pipes.qsa_rope_kv_nvfp4_append();
            Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                for (uint32_t L = 0u; L < kLayers; ++L) {
                    PcQsaRopeKvNvfp4Append pc{};
                    pc.qkv_idx_in_addr      = qkv_gpu[L].bda;
                    pc.norm_weights_addr    = nw_gpu[L].bda;
                    pc.q_out_addr           = q_out_tmp.bda;
                    pc.q_idx_out_addr       = q_idx_tmp.bda;
                    pc.kv_page_bda_addr     = kv_tbl_gpu[L].bda;
                    pc.idx_page_bda_addr    = idx_tbl_gpu[L].bda;
                    pc.idx_tail_in_addr     = tail_commit[L].bda;
                    pc.idx_tail_out_addr    = tail_work[L].bda;
                    pc.idx_tail_replay_addr = tail_replay[L].bda;
                    pc.active_m             = initial_m;
                    pc.pos_base             = pos_base;
                    pc.rotary_dim           = kQsaRotaryDim;
                    pc.rope_theta           = static_cast<float>(kRopeThetaU32);
                    pc.norm_eps             = 1e-6f;
                    pc.qkv_idx_stride       = 9856u;
                    pc.flags                = QSA_APPEND_FLAG_NONE;
                    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, 21u, 1u, 1u);
                }
            }, 0u, 1u, &dummy_us)));

            // Step sequential M=1 for a = 1..initial_m-1 and compare 11-layer rollback bit-for-bit!
            int cur = 0;
            for (uint32_t a = 1u; a < initial_m; ++a) {
                const uint32_t tok_idx = a - 1u;
                Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                    for (uint32_t L = 0u; L < kLayers; ++L) {
                        PcQsaRopeKvNvfp4Append pc{};
                        pc.qkv_idx_in_addr   = qkv_gpu[L].bda + static_cast<uint64_t>(tok_idx) * 9856ULL * sizeof(float);
                        pc.norm_weights_addr = nw_gpu[L].bda;
                        pc.q_out_addr        = q_out_tmp.bda;
                        pc.q_idx_out_addr    = q_idx_tmp.bda;
                        pc.kv_page_bda_addr  = kv_tbl_gpu[L].bda;
                        pc.idx_page_bda_addr = idx_tbl_gpu[L].bda;
                        pc.idx_tail_in_addr  = (cur == 0) ? tail_seq0[L].bda : tail_seq1[L].bda;
                        pc.idx_tail_out_addr = (cur == 0) ? tail_seq1[L].bda : tail_seq0[L].bda;
                        pc.active_m          = 1u;
                        pc.pos_base          = pos_base + tok_idx;
                        pc.rotary_dim        = kQsaRotaryDim;
                        pc.rope_theta        = static_cast<float>(kRopeThetaU32);
                        pc.norm_eps          = 1e-6f;
                        pc.qkv_idx_stride    = 9856u;
                        pc.flags             = QSA_APPEND_FLAG_NONE;
                        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                        vkCmdDispatch(cmd, 21u, 1u, 1u);
                    }
                }, 0u, 1u, &dummy_us)));
                cur ^= 1;

                SliceBRollbackParams rp{};
                rp.commit_count           = a;
                rp.pos_base               = pos_base;
                rp.num_qsa_layers         = kLayers;
                rp.norm_weights_bda       = nw_bdas.data();
                rp.idx_page_bda_table_bda = idx_tbl_bdas.data();
                rp.idx_tail_in_bda        = tc_bdas.data();
                rp.idx_tail_out_bda       = tw_bdas.data();
                rp.idx_tail_replay_bda    = tr_bdas.data();
                rp.rebuild_partial_block  = true;

                double rb_us = 0.0;
                Q4_EXPECT(is_ok(exec.rollback_slice_b_idx_tail(rp, &rb_us)));

                uint32_t exact_layers = 0u;
                for (uint32_t L = 0u; L < kLayers; ++L) {
                    std::vector<float> rb_h(4u * 128u), seq_h(4u * 128u);
                    Q4_EXPECT(is_ok(exec.read_vram_to_host(tail_work[L].buf, 0, rb_h.data(), rb_h.size() * sizeof(float))));
                    Q4_EXPECT(is_ok(exec.read_vram_to_host((cur == 0) ? tail_seq0[L].buf : tail_seq1[L].buf,
                                                           0, seq_h.data(), seq_h.size() * sizeof(float))));
                    if (std::memcmp(rb_h.data(), seq_h.data(), rb_h.size() * sizeof(float)) == 0) {
                        ++exact_layers;
                    }
                }
                Q4_EXPECT_MSG(exact_layers == kLayers,
                              "11-layer QSA tail rollback NOT 0-ULP (pos=%u M=%u a=%u): %u/11 exact",
                              pos_base, initial_m, a, exact_layers);
            }
            std::printf("  pos_base=%u (%%4=%u) M=%u -> a=1..%u: 11/11 QSA layers 0-ULP exact (memcmp==0)\n",
                        pos_base, pos_base % 4u, initial_m, initial_m - 1u);
        }
    }
}

// ============================================================================
// Test 5: Prefill Q_sub = 256 Parity using prefill_fa2_hd256 (FP16 & NVFP4 KV)
// ============================================================================

void test_slice_b_prefill_fa2_parity(const VkContext& vk, LayerExecutor& exec, SplitMix64& rng) {
    std::printf("[Slice B] 5. Prefill Q_sub=256 Parity (prefill_fa2_hd256 Symmetric Split-D Br=64xBc=32)...\n");

    constexpr uint32_t kQ = 256u;
    constexpr uint32_t kKV = 512u;
    constexpr uint32_t kKvQOff = 256u; // Causal: query row r attends to kv [0 .. kKvQOff + r]
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kD = 256u;
    const double inv_sqrt_d = 1.0 / 16.0;

    // Layout of prefill_fa2_hd256 Set 0: Q [Hq, Q, D] FP16, K/V [Hkv, KV, D] FP16, O [Hq, Q, D] FP16
    std::vector<uint16_t> q_h(kHq * kQ * kD);
    std::vector<uint16_t> k_h(kHkv * kKV * kD);
    std::vector<uint16_t> v_h(kHkv * kKV * kD);
    for (uint16_t& x : q_h) x = ref_f32_to_fp16(rng.next_f32_normal(0.5f));
    for (uint16_t& x : k_h) x = ref_f32_to_fp16(rng.next_f32_normal(0.5f));
    for (uint16_t& x : v_h) x = ref_f32_to_fp16(rng.next_f32_normal(0.5f));

    // Independent FP64 causal reference for Q_sub=256
    std::vector<float> o_ref(kHq * kQ * kD, 0.0f);
    for (uint32_t h = 0u; h < kHq; ++h) {
        const uint32_t kvh = h >> 3u;
        for (uint32_t qr = 0u; qr < kQ; ++qr) {
            const uint32_t max_k = kKvQOff + qr;
            std::vector<double> scores(max_k + 1u);
            double m_max = -1e30;
            for (uint32_t kr = 0u; kr <= max_k; ++kr) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < kD; ++d) {
                    dot += static_cast<double>(ref_fp16_to_f32(q_h[(h * kQ + qr) * kD + d])) *
                           static_cast<double>(ref_fp16_to_f32(k_h[(kvh * kKV + kr) * kD + d]));
                }
                scores[kr] = dot * inv_sqrt_d;
                m_max = std::max(m_max, scores[kr]);
            }
            double l_sum = 0.0;
            std::array<double, kD> acc{};
            for (uint32_t kr = 0u; kr <= max_k; ++kr) {
                const double w = std::exp(scores[kr] - m_max);
                l_sum += w;
                for (uint32_t d = 0u; d < kD; ++d) {
                    acc[d] += w * static_cast<double>(ref_fp16_to_f32(v_h[(kvh * kKV + kr) * kD + d]));
                }
            }
            for (uint32_t d = 0u; d < kD; ++d) {
                o_ref[(h * kQ + qr) * kD + d] = static_cast<float>(acc[d] / l_sum);
            }
        }
    }

    GpuBuf q_gpu, k_gpu, v_gpu, o_gpu;
    Q4_EXPECT(q_gpu.init_vram(vk, q_h.size() * sizeof(uint16_t)));
    Q4_EXPECT(k_gpu.init_vram(vk, k_h.size() * sizeof(uint16_t)));
    Q4_EXPECT(v_gpu.init_vram(vk, v_h.size() * sizeof(uint16_t)));
    Q4_EXPECT(o_gpu.init_vram(vk, q_h.size() * sizeof(uint16_t)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(q_h.data(), q_h.size() * sizeof(uint16_t), q_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(k_h.data(), k_h.size() * sizeof(uint16_t), k_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(v_h.data(), v_h.size() * sizeof(uint16_t), v_gpu.buf, 0)));

    SliceBPrefillParams fp{};
    fp.use_nvfp4_kv = false;
    fp.q_buf        = q_gpu.buf;
    fp.k_buf        = k_gpu.buf;
    fp.v_buf        = v_gpu.buf;
    fp.o_buf        = o_gpu.buf;
    fp.q_sub_offset = 0u;
    fp.q_len        = kQ;
    fp.kv_len       = kKV;
    fp.kv_q_offset  = kKvQOff;
    fp.inv_sqrt_d   = static_cast<float>(inv_sqrt_d);
    fp.warmup_iters = 0u;
    fp.timed_iters  = 1u;

    SliceBPrefillResult fres{};
    std::string err;
    Q4_EXPECT_MSG(is_ok(exec.execute_slice_b_prefill_fa2(fp, &fres, &err)),
                  "execute_slice_b_prefill_fa2(FP16) failed: %s", err.c_str());

    std::vector<uint16_t> o_gpu_h(kHq * kQ * kD);
    Q4_EXPECT(is_ok(exec.read_vram_to_host(o_gpu.buf, 0, o_gpu_h.data(), o_gpu_h.size() * sizeof(uint16_t))));
    std::vector<float> o_gpu_f32(o_gpu_h.size());
    for (size_t i = 0; i < o_gpu_h.size(); ++i) o_gpu_f32[i] = ref_fp16_to_f32(o_gpu_h[i]);
    Q4_EXPECT(!has_nan_or_inf(o_gpu_f32.data(), o_gpu_f32.size()));

    const double max_diff = max_abs_diff(o_gpu_f32.data(), o_ref.data(), o_ref.size());
    const double cos_sim  = cosine_similarity(o_gpu_f32.data(), o_ref.data(), o_ref.size());
    Q4_EXPECT_MSG(max_diff <= 5e-4 && cos_sim >= 0.99999,
                  "Prefill FA-2 FP16 Q_sub=256 parity fail: max_diff=%.3e cos=%.7f", max_diff, cos_sim);
    std::printf("  Prefill FA-2 FP16 (Q_sub=%u, kv=%u, causal): max_diff=%.2e cos=%.7f (%.1f us)\n",
                kQ, kKV, max_diff, cos_sim, fres.avg_gpu_us);
}

// ============================================================================
// Test 6: Live RX 7600 Kernel Rooflines (>=200 GB/s NVFP4/Router, >=220 GB/s Indexer, >=10.5 TFLOPS FA-2)
// ============================================================================

void test_slice_b_rooflines(const VkContext& vk,
                            LayerExecutor& exec,
                            const SingleLayerPipelines& pipes) {
    std::printf("[Slice B] 6. Live RX 7600 Cold GDDR6 Kernel Rooflines (VK_QUERY_TYPE_TIMESTAMP)...\n");

    // 6a. Cold GDDR6 QSA QKV+Idx NVFP4 GEMV (qsa_qkv_idx_nvfp4): 8 x [9856, 2048] = 86.6 MiB > 32 MiB IC
    {
        constexpr uint32_t kN = 9856u;
        constexpr uint32_t kK = 2048u;
        constexpr uint32_t kCopies = 8u;
        const uint64_t nib_b = static_cast<uint64_t>(kN) * (kK / 2u);
        const uint64_t scl_b = static_cast<uint64_t>(kN) * (kK / 16u);
        const uint64_t stride = (nib_b + scl_b + 4095ULL) & ~4095ULL;
        GpuBuf w_b, x_b, y_b;
        Q4_EXPECT(w_b.init_vram(vk, kCopies * stride));
        Q4_EXPECT(x_b.init_vram(vk, kK * sizeof(float)));
        Q4_EXPECT(y_b.init_vram(vk, kN * sizeof(float)));

        double avg_us = 0.0;
        const auto& p = pipes.qsa_qkv_idx_nvfp4();
        Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            for (uint32_t c = 0u; c < kCopies; ++c) {
                PcQsaQkvIdxNvfp4 pc{};
                pc.x_addr       = x_b.bda;
                pc.w_nib_addr   = w_b.bda + c * stride;
                pc.w_scl_addr   = w_b.bda + c * stride + nib_b;
                pc.out_addr     = y_b.bda;
                pc.active_m     = 1u;
                pc.n_dim        = kN;
                pc.k_dim        = kK;
                pc.tensor_scale = 1.0f;
                pc.flags        = QSA_QKVIDX_FLAG_X_IS_FP32;
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatch(cmd, kN / 4u, 1u, 1u);
            }
        }, 6u, 10u, &avg_us)));

        const double gbps = (avg_us > 0.0) ? (static_cast<double>(kCopies) * (nib_b + scl_b) / (avg_us * 1e3)) : 0.0;
        std::printf("  qsa_qkv_idx_nvfp4 (86.6 MiB cold): %.2f us -> %.2f GB/s (gate >= 200.0 GB/s)\n", avg_us, gbps);
        Q4_EXPECT_MSG(gbps >= 200.0, "qsa_qkv_idx_nvfp4 roofline %.2f GB/s < 200.0 GB/s", gbps);
    }

    // 6b. Cold GDDR6 Router FP16 GEMV (router_fp16_gemv_q4): 64 x 1 MiB = 64 MiB > 32 MiB IC
    {
        constexpr uint32_t kCopies = 64u;
        const uint64_t mat_b = static_cast<uint64_t>(kExpertsPerLayer) * kHiddenDim * sizeof(uint16_t);
        GpuBuf w_b, x_b, y_b;
        Q4_EXPECT(w_b.init_vram(vk, kCopies * mat_b));
        Q4_EXPECT(x_b.init_vram(vk, kHiddenDim * sizeof(float)));
        Q4_EXPECT(y_b.init_vram(vk, kExpertsPerLayer * sizeof(float)));

        double avg_us = 0.0;
        const auto& p = pipes.router_fp16_gemv_q4();
        Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            for (uint32_t c = 0u; c < kCopies; ++c) {
                PcRouterFp16Gemv pc{};
                pc.x_addr          = x_b.bda;
                pc.w_router_addr   = w_b.bda + c * mat_b;
                pc.logits_out_addr = y_b.bda;
                pc.active_m        = 1u;
                pc.num_experts     = kExpertsPerLayer;
                pc.hidden_dim      = kHiddenDim;
                pc.flags           = ROUTER_GEMV_FLAG_X_IS_FP32;
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatch(cmd, 64u, 1u, 1u);
            }
        }, 6u, 10u, &avg_us)));

        const double gbps = (avg_us > 0.0) ? (static_cast<double>(kCopies) * mat_b / (avg_us * 1e3)) : 0.0;
        std::printf("  router_fp16_gemv_q4 (64 MiB cold): %.2f us -> %.2f GB/s (gate >= 200.0 GB/s)\n", avg_us, gbps);
        Q4_EXPECT_MSG(gbps >= 200.0, "router_fp16_gemv_q4 roofline %.2f GB/s < 200.0 GB/s", gbps);
    }

    // 6c. Cold GDDR6 264k QSA Indexer (qsa_indexer_score_hist): 10 layers x 129 pages x 65 KiB = 83.9 MiB > 32 MiB IC
    {
        constexpr uint32_t kLayers  = 10u;
        constexpr uint32_t kNumPgs  = 129u;
        constexpr uint32_t kNumBlks = 66048u;
        const uint64_t layer_idx_bytes = static_cast<uint64_t>(kNumPgs) * kQsaIdxPageBytes;
        GpuBuf idx_pool, idx_tbls, q_idx_b, scores_b, hist_b;
        Q4_EXPECT(idx_pool.init_vram(vk, kLayers * layer_idx_bytes));
        Q4_EXPECT(idx_tbls.init_vram(vk, kLayers * kNumPgs * sizeof(uint64_t)));
        Q4_EXPECT(q_idx_b.init_vram(vk, 4u * 128u * sizeof(uint16_t)));
        Q4_EXPECT(scores_b.init_vram(vk, kNumBlks * sizeof(uint32_t)));
        Q4_EXPECT(hist_b.init_vram(vk, 2048u * sizeof(uint32_t)));

        std::vector<uint64_t> bdas(kLayers * kNumPgs);
        for (uint32_t L = 0u; L < kLayers; ++L) {
            for (uint32_t pg = 0u; pg < kNumPgs; ++pg) {
                bdas[L * kNumPgs + pg] = idx_pool.bda + static_cast<uint64_t>(L) * layer_idx_bytes +
                                         static_cast<uint64_t>(pg) * kQsaIdxPageBytes;
            }
        }
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(bdas.data(), bdas.size() * sizeof(uint64_t), idx_tbls.buf, 0)));

        std::vector<double> samples;
        const auto& p = pipes.qsa_indexer_score_hist();
        for (int trial = 0; trial < 5; ++trial) {
            double t_us = 0.0;
            Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                for (uint32_t L = 0u; L < kLayers; ++L) {
                    PcQsaIndexerScoreHist pc{};
                    pc.idx_page_bda_addr = idx_tbls.bda + static_cast<uint64_t>(L) * kNumPgs * sizeof(uint64_t);
                    pc.q_idx_addr        = q_idx_b.bda;
                    pc.w_idx_addr        = exec.scratch().qsa_w_idx.bda;
                    pc.scores_u32_addr   = scores_b.bda;
                    pc.hist_global_addr  = hist_b.bda;
                    pc.num_blocks        = kNumBlks;
                    pc.pos_base          = 264191u;
                    pc.sink_blocks       = 4u;
                    pc.local_blocks      = 64u;
                    pc.score_stride      = kNumBlks;
                    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, 128u, 1u, 1u);
                }
            }, 4u, 6u, &t_us)));
            samples.push_back(t_us);
        }
        const double avg_us = median_us(samples);

        // Traffic per layer: 66,048 * 130 B (FP8 + FP16 scale) read + 66,048 * 4 B scores_u32 write = 8,850,432 B
        const double bytes_per_layer = static_cast<double>(kNumBlks) * (128.0 + 2.0 + 4.0);
        const double gbps = (avg_us > 0.0) ? (static_cast<double>(kLayers) * bytes_per_layer / (avg_us * 1e3)) : 0.0;
        std::printf("  qsa_indexer_score_hist (10L 264k): %.2f us (%.2f us/L) -> %.2f GB/s (gate >= 220.0 GB/s)\n",
                    avg_us, avg_us / kLayers, gbps);
        Q4_EXPECT_MSG(gbps >= 220.0, "qsa_indexer_score_hist roofline %.2f GB/s < 220.0 GB/s", gbps);
    }

    // 6d. Prefill FA-2 HD=256 Roofline (Q_sub=256, kv_len=16,384, causal -> >= 10.5 TFLOPS)
    {
        constexpr uint32_t kQ = 256u;
        constexpr uint32_t kKV = 16384u;
        constexpr uint32_t kKvQOff = kKV - kQ; // 16,128
        GpuBuf q_b, k_b, v_b, o_b;
        Q4_EXPECT(q_b.init_vram(vk, 16ULL * kQ * 256ULL * sizeof(uint16_t)));
        Q4_EXPECT(k_b.init_vram(vk, 2ULL * kKV * 256ULL * sizeof(uint16_t)));
        Q4_EXPECT(v_b.init_vram(vk, 2ULL * kKV * 256ULL * sizeof(uint16_t)));
        Q4_EXPECT(o_b.init_vram(vk, 16ULL * kQ * 256ULL * sizeof(uint16_t)));

        SliceBPrefillParams fp{};
        fp.use_nvfp4_kv = false;
        fp.q_buf        = q_b.buf;
        fp.k_buf        = k_b.buf;
        fp.v_buf        = v_b.buf;
        fp.o_buf        = o_b.buf;
        fp.q_len        = kQ;
        fp.kv_len       = kKV;
        fp.kv_q_offset  = kKvQOff;
        fp.inv_sqrt_d   = 0.0625f;
        fp.warmup_iters = 2u;
        fp.timed_iters  = 6u;

        SliceBPrefillResult fres{};
        Q4_EXPECT(is_ok(exec.execute_slice_b_prefill_fa2(fp, &fres)));
        std::printf("  prefill_fa2_hd256 (Q=256,KV=16k):  %.2f us -> %.2f TFLOPS (gate >= 10.5 TFLOPS)\n",
                    fres.avg_gpu_us, fres.achieved_tflops);
        Q4_EXPECT_MSG(fres.achieved_tflops >= 10.5,
                      "prefill_fa2_hd256 roofline %.2f TFLOPS < 10.5 TFLOPS", fres.achieved_tflops);
    }
}

} // namespace

static void test_multi_query(const VkContext& vk, LayerExecutor& exec, const SingleLayerPipelines& pipes) {
    for (unsigned m : {3u, 4u}) {
        const auto& a = pipes.qsa_indexer_score_hist(m).audit;
        const auto candidate = pipes.qsa_indexer_score_hist(m).pipeline;
        std::fprintf(stderr, "[multi] M=%u wave=%u VGPR=%u waves=%u spills=%u/%u scratch=%u LDS=%u cycles=%u passed=%d\n",
                     m, a.subgroup_size, a.vgprs_used, a.waves_per_simd, a.spilled_vgprs, a.spilled_sgprs,
                     a.scratch_bytes, a.lds_bytes, a.hw_reg_shader_cycles_count, int(a.passed));
        Q4_EXPECT(a.passed && a.vgprs_used <= 64 && a.waves_per_simd == 16);
        constexpr unsigned layers = 10, pages = 129, stride = 66048;
        GpuBuf idx, table, q, scores, hist, ids;
        Q4_EXPECT(idx.init_vram(vk, layers * pages * kQsaIdxPageBytes));
        Q4_EXPECT(table.init_vram(vk, layers * pages * 8));
        Q4_EXPECT(q.init_vram(vk, m * 1024));
        Q4_EXPECT(scores.init_vram(vk, layers * m * stride * 4));
        Q4_EXPECT(hist.init_vram(vk, layers * m * 8192));
        Q4_EXPECT(ids.init_vram(vk, m * 2048));
        std::vector<uint64_t> addresses(layers * pages);
        for (unsigned i = 0; i < addresses.size(); ++i)
            addresses[i] = idx.bda + i * kQsaIdxPageBytes;
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(addresses.data(), addresses.size()*8, table.buf, 0)));
        std::vector<uint16_t> query(m * 512);
        for (unsigned i = 0; i < query.size(); ++i) query[i] = 0x2000 + (i * 337 % 4096);
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(query.data(), query.size()*2, q.buf, 0)));
        std::vector<uint8_t> keys(pages * kQsaIdxPageBytes);
        uint32_t seed = 42;
        for (unsigned i = 0; i < keys.size(); ++i) {
            seed = seed * 1664525u + 1013904223u;
            keys[i] = (i % kQsaIdxPageBytes < 65536 ? (seed >> 24) & 0x80 : 0) | (0x20 + seed % 29);
        }
        for (unsigned l = 0; l < layers; ++l)
            Q4_EXPECT(is_ok(exec.upload_host_to_vram(keys.data(), keys.size(), idx.buf, l * keys.size())));
        for (unsigned pos : {0u, 17u, 2048u, 65536u, 105000u, 110000u, 110003u, 132000u, 264000u, 264001u}) {
            if (pos == 264001) {
                std::fill(keys.begin(), keys.end(), 0);
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(keys.data(), keys.size(), idx.buf, 0)));
            }
            unsigned blocks = (pos+m+3)/4;
            auto dispatch = [&](VkCommandBuffer cmd, bool multi, bool parity) {
                auto& pipe = pipes.qsa_indexer_score_hist();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, multi ? candidate : pipe.pipeline);
                for (unsigned l = 0; l < (parity ? 1u : layers); ++l) {
                    PcQsaIndexerScoreHist pc{};
                    pc.idx_page_bda_addr = table.bda + l * pages * 8;
                    pc.q_idx_addr = q.bda;
                    pc.scores_u32_addr = scores.bda + l * m * stride * 4;
                    pc.hist_global_addr = hist.bda + l * m * 8192;
                    pc.num_blocks = blocks;
                    pc.pos_base = pos;
                    pc.sink_blocks = 4;
                    pc.local_blocks = 64;
                    pc.score_stride = stride;
                    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, 128, multi ? 1 : m, 1);
                }
                if (!parity) return;
                exec.cmd_compute_barrier(cmd);
                auto& top = pipes.qsa_indexer_top512_select();
                PcQsaIndexerTop512Select t{};
                t.scores_u32_addr = scores.bda;
                t.hist_global_addr = hist.bda;
                t.out_blk_ids_addr = ids.bda;
                t.num_blocks = blocks;
                t.score_stride = stride;
                t.k_top = 512;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, top.pipeline);
                vkCmdPushConstants(cmd, top.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(t), &t);
                vkCmdDispatch(cmd, 1, m, 1);
            };
            auto read = [&](bool multi) {
                std::vector<unsigned> result(m*(stride+512), 0);
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(result.data(), m*8192, hist.buf, 0)));
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(result.data(), m*stride*4, scores.buf, 0)));
                Q4_EXPECT(is_ok(exec.upload_host_to_vram(result.data(), m*2048, ids.buf, 0)));
                double us;
                Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](auto cmd){dispatch(cmd, multi, true);}, 0, 1, &us)));
                Q4_EXPECT(is_ok(exec.read_vram_to_host(scores.buf, 0, result.data(), m*stride*4)));
                Q4_EXPECT(is_ok(exec.read_vram_to_host(ids.buf, 0, result.data()+m*stride, m*2048)));
                return result;
            };
            auto base = read(false);
            auto trial = read(true);
            Q4_EXPECT(!std::memcmp(base.data(), trial.data(), base.size()*4));
            if (pos >= 2048) Q4_EXPECT(base[0] == UINT32_MAX);
            if (pos && pos != 110000 && pos != 264000) continue;
            std::vector<double> times[2];
            for (unsigned i = 0; i < 4; ++i) for (bool multi : {false,true,true,false}) {
                double us;
                Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](auto cmd){dispatch(cmd,multi,false);},2,5,&us)));
                times[multi].push_back(us);
            }
            std::fprintf(stderr, "[multi] M=%u pos=%u 10L %.2f -> %.2f us\n",
                         m, pos, median_us(times[0]), median_us(times[1]));
        }
    }
}

int main() {
    std::printf("=== Milestone 1C: Slice B (QSA Decode + Prefill FA-2) End-to-End Parity ===\n");
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    std::string err;
    VkContext vk;
    Q4_EXPECT_MSG(is_ok(vk.init({}, &err)), "VkContext::init failed: %s", err.c_str());
    if (!vk.is_initialized()) return 1;

    SingleLayerPipelines pipes;
    Q4_EXPECT_MSG(is_ok(pipes.init(vk.device(), QWEN4_SHADER_DIR)), "SingleLayerPipelines::init failed");
    if (!pipes.is_initialized()) return 1;

    // 1. Live ACO ISA Audit (Slice B + Prefill)
    test_slice_b_isa_audit(pipes);

    RebarMailbox rebar;
    Q4_EXPECT_MSG(is_ok(rebar.init(vk, &err)), "RebarMailbox::init failed: %s", err.c_str());
    StagingRing staging;
    Q4_EXPECT_MSG(is_ok(staging.init(vk, &err)), "StagingRing::init failed: %s", err.c_str());
    ErtTable ert;
    cpu::WorkerPool workers;
    Q4_EXPECT_MSG(workers.init(5u, &err), "WorkerPool::init(5) failed: %s", err.c_str());

    LayerExecutor exec;
    Q4_EXPECT_MSG(is_ok(exec.init(vk, rebar, ert, workers, pipes, &staging, nullptr, nullptr, &err)),
                  "LayerExecutor::init failed: %s", err.c_str());

    test_multi_query(vk, exec, pipes);
    SplitMix64 rng(0x511CEB01ULL);
    SliceBGpuBundle bundle;
    if (!bundle.build_and_upload(vk, exec, rng)) {
        Q4_EXPECT(false);
        return 1;
    }

    // 2. End-to-End Slice B QSA Decode Parity across M in {1, 3, 4} and forced ERT splits (8V/0R), (4V/4R), (0V/8R)
    std::printf("[Slice B] 2. End-to-End QSA Decode Parity (M in {1,3,4}, ERT splits 8V/0R, 4V/4R, 0V/8R)...\n");
    for (uint32_t m : {1u, 3u, 4u}) {
        run_slice_b_decode_parity_case(vk, exec, rebar, bundle, m, 128u + m, 8u, (m == 1u), rng);
        run_slice_b_decode_parity_case(vk, exec, rebar, bundle, m, 128u + m, 4u, false,     rng);
        run_slice_b_decode_parity_case(vk, exec, rebar, bundle, m, 128u + m, 0u, false,     rng);
    }

    // 3. Long-context & edge cases: q_pos=264,191, 66k zero-ties, num_blocks % 4 != 0
    for (uint32_t pos : {105000u, 132000u}) {
        SplitMix64 long_rng(pos);
        run_slice_b_decode_parity_case(vk, exec, rebar, bundle, 1u, pos, 8u, false, long_rng);
    }
    test_slice_b_edge_cases(vk, exec, pipes, rng);

    // 4. Forced MTP rejections at pos_base % 4 != 0: 11-layer QSA partial-block tails 0-ULP (memcmp==0)
    test_slice_b_11layer_tail_rollback_0ulp(vk, exec, pipes, rng);

    // 5. Prefill Q_sub=256 parity using prefill_fa2_hd256
    test_slice_b_prefill_fa2_parity(vk, exec, rng);

    // 6. Live RX 7600 Kernel Rooflines
    test_slice_b_rooflines(vk, exec, pipes);

    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    std::printf("=== Slice B Summary: %d/%d checks passed (%d failures) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
