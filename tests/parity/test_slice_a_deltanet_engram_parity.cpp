#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <unistd.h>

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
#include "io/engram_io.h"
#include "io/uring_pool.h"
#include "parity_common.hpp"
#include "qwen4/engram_format.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/isa_audit_abi.h"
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
    VkDevice        dev    = VK_NULL_HANDLE;
    VkBuffer        buf    = VK_NULL_HANDLE;
    VkDeviceMemory  mem    = VK_NULL_HANDLE;
    VkDeviceAddress bda    = 0;
    uint64_t        bytes  = 0;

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
            for (uint32_t i = 0u; i < 16u; ++i) {
                amax = std::max(amax, std::fabs(row[b * 16u + i]));
            }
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
    auto pack_proj = [&](uint32_t n_dim, uint32_t k_dim, uint8_t* dst_nib, uint8_t* dst_scl, float& dst_ts) {
        HostNvfp4Matrix m = make_random_nvfp4_matrix(n_dim, k_dim, stddev, rng);
        std::memcpy(dst_nib, m.nibbles.data(), m.nibbles.size());
        std::memcpy(dst_scl, m.scales.data(), m.scales.size());
        dst_ts = m.tensor_scale;
    };
    pack_proj(kMoeInterDim, kHiddenDim, slot.gate_nib, slot.gate_scl, slot.meta_tail.tensor_scale[0]);
    pack_proj(kMoeInterDim, kHiddenDim, slot.up_nib,   slot.up_scl,   slot.meta_tail.tensor_scale[1]);
    pack_proj(kHiddenDim, kMoeInterDim, slot.down_nib, slot.down_scl, slot.meta_tail.tensor_scale[2]);
}

void fill_random_cold3p5_expert(Q4Cold3p5ExpertSlot& slot, float stddev, SplitMix64& rng) {
    std::memset(&slot, 0, sizeof(slot));
    slot.meta_tail.mag_lut[0] = kQ3MagLut[0];
    slot.meta_tail.mag_lut[1] = kQ3MagLut[1];
    slot.meta_tail.mag_lut[2] = kQ3MagLut[2];
    slot.meta_tail.mag_lut[3] = kQ3MagLut[3];

    auto pack_proj = [&](uint32_t n_dim, uint32_t k_dim,
                         uint8_t* dst_qlo, uint8_t* dst_qhi, uint8_t* dst_scl, float& dst_ts) {
        std::vector<float> raw(static_cast<size_t>(n_dim) * k_dim);
        float max_abs = 0.0f;
        for (float& v : raw) {
            v = rng.next_f32_normal(stddev);
            max_abs = std::max(max_abs, std::fabs(v));
        }
        dst_ts = (max_abs > 0.0f) ? (max_abs / 448.0f) : 1.0f;
        if (dst_ts < 1e-12f) dst_ts = 1.0f;
        const uint32_t num_blk = k_dim / 16u;
        for (uint32_t r = 0u; r < n_dim; ++r) {
            const float* row = raw.data() + static_cast<size_t>(r) * k_dim;
            uint8_t* qlo_r = dst_qlo + static_cast<size_t>(r) * (k_dim / 4u);
            uint8_t* qhi_r = dst_qhi + static_cast<size_t>(r) * (k_dim / 8u);
            uint8_t* scl_r = dst_scl + static_cast<size_t>(r) * num_blk;
            for (uint32_t b = 0u; b < num_blk; ++b) {
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(row[b * 16u + i]));
                const uint8_t sc = ref_encode_e4m3fn_unsigned(amax / dst_ts);
                scl_r[b] = sc;
                const float sf = ref_decode_e4m3fn_unsigned(sc) * dst_ts;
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
    pack_proj(kMoeInterDim, kHiddenDim, slot.gate_qlo, slot.gate_qhi, slot.gate_scl, slot.meta_tail.tensor_scale[0]);
    pack_proj(kMoeInterDim, kHiddenDim, slot.up_qlo,   slot.up_qhi,   slot.up_scl,   slot.meta_tail.tensor_scale[1]);
    pack_proj(kHiddenDim, kMoeInterDim, slot.down_qlo, slot.down_qhi, slot.down_scl, slot.meta_tail.tensor_scale[2]);
}

inline double ref_sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double ex = std::exp(x);
    return ex / (1.0 + ex);
}

inline double ref_softplus_f64(double x) noexcept {
    return (x <= 20.0) ? std::log1p(std::exp(x)) : x;
}

void ref_dense_nvfp4_gemv(const HostNvfp4Matrix& w,
                          const float* x,
                          float* y,
                          double extra_scale = 1.0,
                          uint32_t act_mode = DENSE_ACT_NONE) noexcept {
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
                const double x0 = static_cast<double>(x[b * 16u + j * 2u]);
                const double x1 = static_cast<double>(x[b * 16u + j * 2u + 1u]);
                bsum += static_cast<double>(ref_decode_e2m1(byte & 0x0Fu)) * x0 +
                        static_cast<double>(ref_decode_e2m1((byte >> 4u) & 0x0Fu)) * x1;
            }
            acc += bsum * s;
        }
        double val = acc * ts;
        if (act_mode == DENSE_ACT_SILU) {
            val = ref_silu_f64(val);
        } else if (act_mode == DENSE_ACT_SIGMOID) {
            val = ref_sigmoid_f64(val);
        }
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
    std::vector<float>    norm_w;   // [8192]
    std::vector<uint16_t> w_inj;    // [4, 8192] FP16
    HostNvfp4Matrix       w_down;   // [256, 8192]
    HostNvfp4Matrix       w_up;     // [8192, 256]
};

void ref_hc_pre_step(const float x_in[4 * kHiddenDim],
                     const RefHcWeights& hc,
                     float mixed_out[kHiddenDim],
                     float inj_out[4],
                     float eps = 1e-6f) {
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
        for (uint32_t s = 0u; s < 4u; ++s) {
            const size_t idx = static_cast<size_t>(s) * kHiddenDim + d;
            sum += static_cast<double>(w_up[idx]) * static_cast<double>(h_norm[idx]);
        }
        mixed_out[d] = static_cast<float>(sum * 0.25);
    }
}

void ref_hc_inject(float x[4 * kHiddenDim], const float sub_out[kHiddenDim], const float inj[4]) noexcept {
    for (uint32_t s = 0u; s < 4u; ++s) {
        const double w = static_cast<double>(inj[s]);
        for (uint32_t d = 0u; d < kHiddenDim; ++d) {
            x[s * kHiddenDim + d] = static_cast<float>(
                static_cast<double>(x[s * kHiddenDim + d]) + w * static_cast<double>(sub_out[d]));
        }
    }
}

struct RefEngramWeights {
    HostNvfp4Matrix    w_kv_eng;     // [10240, 2048]
    std::vector<float> norm_weights; // [3, 8192] (norm_key, norm_query, norm_conv)
    std::vector<float> conv_w;       // [8192, 4]
};

void ref_engram_l1_step(float x_in_out[4 * kHiddenDim],
                        const float engram_rows[16][128],
                        const RefEngramWeights& w,
                        std::vector<float>& conv_state, // [9, 8192]
                        float eps = 1e-6f) {
    std::array<float, 10240> kv_eng{};
    ref_dense_nvfp4_gemv(w.w_kv_eng, &engram_rows[0][0], kv_eng.data(), 1.0, DENSE_ACT_NONE);

    const float* key = kv_eng.data();          // [8192]
    const float* val = kv_eng.data() + 8192u;  // [2048]

    std::array<float, 8192> key_norm{};
    std::array<float, 8192> query_norm{};
    ref_group_rmsnorm_plus1(key,      w.norm_weights.data(),          key_norm.data(),   4u, kHiddenDim, eps);
    ref_group_rmsnorm_plus1(x_in_out, w.norm_weights.data() + 8192u,  query_norm.data(), 4u, kHiddenDim, eps);

    std::array<float, 8192> gated_val{};
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kHiddenDim));
    for (uint32_t s = 0u; s < 4u; ++s) {
        double dot = 0.0;
        for (uint32_t d = 0u; d < kHiddenDim; ++d) {
            const size_t idx = static_cast<size_t>(s) * kHiddenDim + d;
            dot += static_cast<double>(key_norm[idx]) * static_cast<double>(query_norm[idx]);
        }
        double g = dot * inv_sqrt_d;
        const double sgn = (g > 0.0) ? 1.0 : ((g < 0.0) ? -1.0 : 0.0);
        g = std::sqrt(std::max(std::fabs(g), 1e-6)) * sgn;
        const double sig_g = ref_sigmoid_f64(g);
        for (uint32_t d = 0u; d < kHiddenDim; ++d) {
            gated_val[s * kHiddenDim + d] = static_cast<float>(sig_g * static_cast<double>(val[d]));
        }
    }

    std::array<float, 8192> gated_norm{};
    ref_group_rmsnorm_plus1(gated_val.data(), w.norm_weights.data() + 16384u, gated_norm.data(), 4u, kHiddenDim, eps);

    // Dilated causal conv1d (K=4, dilation=3, state_len=9): taps at [0, 3, 6, 9(new)]
    std::vector<float> next_state(9u * 8192u, 0.0f);
    for (uint32_t ch = 0u; ch < 8192u; ++ch) {
        const float* cw = w.conv_w.data() + static_cast<size_t>(ch) * 4u;
        const double t0 = static_cast<double>(conv_state[0u * 8192u + ch]);
        const double t1 = static_cast<double>(conv_state[3u * 8192u + ch]);
        const double t2 = static_cast<double>(conv_state[6u * 8192u + ch]);
        const double t3 = static_cast<double>(gated_norm[ch]);
        const double sum = t0 * cw[0] + t1 * cw[1] + t2 * cw[2] + t3 * cw[3];
        const double conv_out = ref_silu_f64(sum);
        x_in_out[ch] = static_cast<float>(static_cast<double>(x_in_out[ch]) +
                                          static_cast<double>(gated_val[ch]) + conv_out);
        for (uint32_t k = 0u; k < 8u; ++k) {
            next_state[k * 8192u + ch] = conv_state[(k + 1u) * 8192u + ch];
        }
        next_state[8u * 8192u + ch] = gated_norm[ch];
    }
    conv_state.swap(next_state);
}

struct RefGdnWeights {
    HostNvfp4Matrix    inproj;        // [12352, 2048]
    std::vector<float> conv_w;        // [8192, 4]
    std::vector<float> a_log_dt_bias; // [64] (A_log[32], dt_bias[32])
    std::vector<float> norm_w;        // [128] plain RMSNorm weight (NO +1.0)
    HostNvfp4Matrix    o_proj;        // [2048, 4096]
};

void ref_gdn_step(const float u_in[kHiddenDim],
                  const RefGdnWeights& w,
                  std::vector<float>& S_state,    // [32, 128, 128]
                  std::vector<float>& conv_state, // [3, 8192]
                  float gdn_o_out[4096],
                  float mixer_out[kHiddenDim],
                  float eps = 1e-6f) {
    std::vector<float> inproj_out(12352u, 0.0f);
    ref_dense_nvfp4_gemv(w.inproj, u_in, inproj_out.data(), 1.0, DENSE_ACT_NONE);

    // Causal conv1d K=4 + SiLU
    std::array<float, 8192> qkv_conv{};
    for (uint32_t ch = 0u; ch < 8192u; ++ch) {
        const float* cw = w.conv_w.data() + static_cast<size_t>(ch) * 4u;
        const float s0 = conv_state[0u * 8192u + ch];
        const float s1 = conv_state[1u * 8192u + ch];
        const float s2 = conv_state[2u * 8192u + ch];
        const float x  = inproj_out[ch];
        const double acc = static_cast<double>(s0) * cw[0] + static_cast<double>(s1) * cw[1] +
                           static_cast<double>(s2) * cw[2] + static_cast<double>(x)  * cw[3];
        qkv_conv[ch] = static_cast<float>(ref_silu_f64(acc));
        conv_state[0u * 8192u + ch] = s1;
        conv_state[1u * 8192u + ch] = s2;
        conv_state[2u * 8192u + ch] = x;
    }

    // L2 norm on Q [16, 128] (* 1/sqrt(128)) and K [16, 128]
    std::array<float, 2048> q_norm{};
    std::array<float, 2048> k_norm{};
    const double inv_sqrt_dk = 1.0 / std::sqrt(128.0);
    for (uint32_t h = 0u; h < 16u; ++h) {
        double sq_q = 0.0;
        double sq_k = 0.0;
        for (uint32_t d = 0u; d < 128u; ++d) {
            const double qv = qkv_conv[h * 128u + d];
            const double kv = qkv_conv[2048u + h * 128u + d];
            sq_q += qv * qv;
            sq_k += kv * kv;
        }
        const double iq = 1.0 / std::sqrt(sq_q + static_cast<double>(eps));
        const double ik = 1.0 / std::sqrt(sq_k + static_cast<double>(eps));
        for (uint32_t d = 0u; d < 128u; ++d) {
            q_norm[h * 128u + d] = static_cast<float>(qkv_conv[h * 128u + d] * iq * inv_sqrt_dk);
            k_norm[h * 128u + d] = static_cast<float>(qkv_conv[2048u + h * 128u + d] * ik);
        }
    }

    // Recurrence per V head (32 heads; GQA 2:1 -> kh = vh / 2)
    for (uint32_t vh = 0u; vh < 32u; ++vh) {
        const uint32_t kh = vh >> 1u;
        const double a_raw = static_cast<double>(inproj_out[12288u + vh]);
        const double b_raw = static_cast<double>(inproj_out[12288u + 32u + vh]);
        const double a_log = static_cast<double>(w.a_log_dt_bias[vh]);
        const double dt_b  = static_cast<double>(w.a_log_dt_bias[32u + vh]);
        const double alpha = std::exp(-std::exp(a_log) * ref_softplus_f64(a_raw + dt_b));
        const double beta  = ref_sigmoid_f64(b_raw);

        float* S_h = S_state.data() + static_cast<size_t>(vh) * 128u * 128u;
        // Exact [H_v, d_v=128, d_k=128] state layout matching gated_deltanet_decode.comp
        for (uint32_t dv = 0u; dv < 128u; ++dv) {
            float* S_row = S_h + static_cast<size_t>(dv) * 128u;
            double v_pred = 0.0;
            for (uint32_t dk = 0u; dk < 128u; ++dk) {
                const double s_dec = static_cast<double>(S_row[dk]) * alpha;
                S_row[dk] = static_cast<float>(s_dec);
                v_pred += s_dec * static_cast<double>(k_norm[kh * 128u + dk]);
            }
            const double vt = static_cast<double>(qkv_conv[4096u + vh * 128u + dv]);
            const double delta = (vt - v_pred) * beta;
            double o_val = 0.0;
            for (uint32_t dk = 0u; dk < 128u; ++dk) {
                const double s_new = static_cast<double>(S_row[dk]) +
                                     static_cast<double>(k_norm[kh * 128u + dk]) * delta;
                S_row[dk] = static_cast<float>(s_new);
                o_val += s_new * static_cast<double>(q_norm[kh * 128u + dk]);
            }
            gdn_o_out[vh * 128u + dv] = static_cast<float>(o_val);
        }

        // Plain-weight RMSNormGated (NO +1.0) * sigmoid(z_t)
        double sq = 0.0;
        for (uint32_t dv = 0u; dv < 128u; ++dv) {
            const double ov = static_cast<double>(gdn_o_out[vh * 128u + dv]);
            sq += ov * ov;
        }
        const double inv_rms = 1.0 / std::sqrt(sq / 128.0 + static_cast<double>(eps));
        for (uint32_t dv = 0u; dv < 128u; ++dv) {
            const double z = static_cast<double>(inproj_out[8192u + vh * 128u + dv]);
            const double y = static_cast<double>(gdn_o_out[vh * 128u + dv]) * inv_rms *
                             static_cast<double>(w.norm_w[dv]) * ref_sigmoid_f64(z);
            gdn_o_out[vh * 128u + dv] = static_cast<float>(y);
        }
    }

    ref_dense_nvfp4_gemv(w.o_proj, gdn_o_out, mixer_out, 1.0, DENSE_ACT_NONE);
}

struct RefMoeWeights {
    std::vector<uint16_t>               w_router;      // [256, 2048] FP16
    std::vector<uint16_t>               w_shared_gate; // [2048] FP16
    AlignedBuffer<Q4Nvfp4ExpertSlot>    shared_slot;   // [1]
    AlignedBuffer<Q4Nvfp4ExpertSlot>    vram_slots;    // [16]
    AlignedBuffer<Q4Nvfp4ExpertSlot>    ram4p5_slots;  // [8]
    AlignedBuffer<Q4Cold3p5ExpertSlot>  ram3p5_slots;  // [8]
};

struct RefMoeOut {
    std::array<float, kExpertsPerLayer> logits{};
    std::array<uint32_t, kTopK>         topk_ids{};
    std::array<float, kTopK>            topk_w{};
    std::array<float, kHiddenDim>       cpu_partial{};
    std::array<float, kHiddenDim>       total_out{};
};

void ref_moe_hybrid_step(const float u_in[kHiddenDim],
                         const RefMoeWeights& moe,
                         const std::vector<ForcedErtExpertSpec>& split,
                         RefMoeOut& out) {
    // Router FP16 GEMV
    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
        double acc = 0.0;
        const uint16_t* wr = moe.w_router.data() + static_cast<size_t>(e) * kHiddenDim;
        for (uint32_t d = 0u; d < kHiddenDim; ++d) {
            acc += static_cast<double>(ref_fp16_to_f32(wr[d])) * static_cast<double>(u_in[d]);
        }
        out.logits[e] = static_cast<float>(acc);
    }

    // Softmax + exact Top-8 (lowest expert_id wins ties) + renorm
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
    for (uint32_t k = 0u; k < kTopK; ++k) {
        out.topk_w[k] = static_cast<float>(probs[order[k]] / top_sum);
    }

    // Lookup forced ERT spec per expert
    auto find_spec = [&](uint32_t eid) -> const ForcedErtExpertSpec* {
        for (const auto& s : split) {
            if (s.expert_id == eid) return &s;
        }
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
            for (uint32_t d = 0u; d < kHiddenDim; ++d) gpu_acc[d] += rw * static_cast<double>(e_out[d]);
        } else {
            if (sp->format_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                ref_nvfp4_expert_swiglu(*reinterpret_cast<const Q4Nvfp4ExpertSlot*>(sp->ram_ptr), u_in, e_out.data());
            } else {
                ref_cold3p5_expert_swiglu(*reinterpret_cast<const Q4Cold3p5ExpertSlot*>(sp->ram_ptr), u_in, e_out.data());
            }
            for (uint32_t d = 0u; d < kHiddenDim; ++d) cpu_acc[d] += rw * static_cast<double>(e_out[d]);
        }
    }

    // Folded shared expert
    double sh_dot = 0.0;
    for (uint32_t d = 0u; d < kHiddenDim; ++d) {
        sh_dot += static_cast<double>(ref_fp16_to_f32(moe.w_shared_gate[d])) * static_cast<double>(u_in[d]);
    }
    const double sh_gate = ref_sigmoid_f64(sh_dot);
    ref_nvfp4_expert_swiglu(moe.shared_slot[0], u_in, e_out.data());
    for (uint32_t d = 0u; d < kHiddenDim; ++d) {
        gpu_acc[d] += sh_gate * static_cast<double>(e_out[d]);
        out.cpu_partial[d] = static_cast<float>(cpu_acc[d]);
        out.total_out[d]   = static_cast<float>(gpu_acc[d] + cpu_acc[d]);
    }
}

// ============================================================================
// Synthetic NOCOW .engram v1 File Builder (for Live ring_engram + CLOCK Cache)
// ============================================================================

struct SyntheticEngramFile {
    std::string          path;
    EngramFileHeader     hdr{};
    std::vector<uint8_t> packed_rows; // [num_rows, 136]
    uint32_t             num_rows = 0;

    ~SyntheticEngramFile() {
        if (!path.empty()) {
            ::unlink(path.c_str());
        }
    }

    bool create(const std::string& file_path, uint32_t rows_per_head, SplitMix64& rng) {
        path = file_path;
        ::unlink(path.c_str());

        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;

        // Set FS_NOCOW_FL before byte 0 (Btrfs compliance, DEAD_ENDS #48)
        int attr = 0;
        if (::ioctl(fd, FS_IOC_GETFLAGS, &attr) == 0) {
            attr |= FS_NOCOW_FL;
            (void)::ioctl(fd, FS_IOC_SETFLAGS, &attr);
        }

        // Build valid EngramFileHeader with 16 small prime head vocab sizes
        static constexpr uint64_t kSmallPrimes[16] = {
            257, 263, 269, 271, 277, 281, 283, 293,
            307, 311, 313, 317, 331, 337, 347, 349
        };
        const auto defaults = io::EngramHashTables::make_upstream_default();

        std::memset(&hdr, 0, sizeof(hdr));
        std::memcpy(hdr.magic, kEngramMagic, sizeof(kEngramMagic));
        hdr.version            = kEngramVersion;
        hdr.header_size        = kEngramHeaderSize;
        hdr.eos_token_id       = kEosTokenId;
        hdr.ple_conv_dilation  = kPleConvDilation;
        hdr.layer_id           = kEngramLayerId;
        hdr.row_width          = kEngramRowWidth;
        hdr.num_bigram_hashes  = kEngramNumBigramHashes;
        hdr.num_trigram_hashes = kEngramNumTrigramHashes;
        hdr.vocab_size         = kVocabSize;
        hdr.row_dtype          = static_cast<uint32_t>(EngramRowDtype::Q8_0_BLK32);
        hdr.row_stride_bytes   = kEngramQ8RowStride;
        hdr.rows_per_4k_page   = kEngramQ8RowsPerPage;

        uint64_t total_rows = 0;
        for (uint32_t h = 0u; h < 16u; ++h) {
            const uint64_t sz = std::min<uint64_t>(rows_per_head, kSmallPrimes[h]);
            hdr.hash_base[h] = total_rows;
            hdr.hash_size[h] = sz;
            hdr.hash_p1[h]   = defaults.hash_p1[h];
            hdr.hash_p2[h]   = defaults.hash_p2[h];
            hdr.hash_salt[h] = 0ULL;
            if (h >= 8u) hdr.hash_p3[h - 8u] = defaults.hash_p3[h - 8u];
            total_rows += sz;
        }
        num_rows = static_cast<uint32_t>(total_rows);
        hdr.num_rows = total_rows;
        const uint64_t num_pages = (total_rows + kEngramQ8RowsPerPage - 1ULL) / kEngramQ8RowsPerPage;
        hdr.num_4k_pages = num_pages;
        hdr.header_crc32c = ref_crc32c(&hdr, offsetof(EngramFileHeader, header_crc32c));

        packed_rows.assign(static_cast<size_t>(num_rows) * kEngramQ8RowStride, 0u);
        for (uint32_t r = 0u; r < num_rows; ++r) {
            uint8_t* dst = packed_rows.data() + static_cast<size_t>(r) * kEngramQ8RowStride;
            auto* q = reinterpret_cast<int8_t*>(dst);
            uint16_t scales[4]{};
            for (uint32_t b = 0u; b < 4u; ++b) {
                float blk[32];
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    blk[i] = rng.next_f32_normal(0.5f);
                    amax = std::max(amax, std::fabs(blk[i]));
                }
                const uint16_t sh = ref_f32_to_fp16(amax / 127.0f);
                scales[b] = sh;
                const float sf = ref_fp16_to_f32(sh);
                const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const int v = static_cast<int>(std::lrint(blk[i] * inv_s));
                    q[b * 32u + i] = static_cast<int8_t>(std::clamp(v, -127, 127));
                }
            }
            std::memcpy(dst + 128u, scales, sizeof(scales));
        }

        // Write 4 KiB header + 4 KiB-paged table (30 rows/page)
        std::vector<uint8_t> page_buf(kPageAlignBytes, 0u);
        std::memcpy(page_buf.data(), &hdr, sizeof(hdr));
        if (::write(fd, page_buf.data(), kPageAlignBytes) != static_cast<ssize_t>(kPageAlignBytes)) {
            ::close(fd);
            return false;
        }
        for (uint64_t pg = 0u; pg < num_pages; ++pg) {
            std::memset(page_buf.data(), 0, kPageAlignBytes);
            for (uint32_t slot = 0u; slot < kEngramQ8RowsPerPage; ++slot) {
                const uint64_t r = pg * kEngramQ8RowsPerPage + slot;
                if (r >= total_rows) break;
                std::memcpy(page_buf.data() + static_cast<size_t>(slot) * kEngramQ8RowStride,
                            packed_rows.data() + static_cast<size_t>(r) * kEngramQ8RowStride,
                            kEngramQ8RowStride);
            }
            if (::write(fd, page_buf.data(), kPageAlignBytes) != static_cast<ssize_t>(kPageAlignBytes)) {
                ::close(fd);
                return false;
            }
        }
        ::fsync(fd);
        ::close(fd);
        return true;
    }

    void ref_fetch_rows(const uint32_t* tok_ids, uint32_t m_count, const uint32_t prev_ctx[2],
                        float out_rows[kRebarMaxM][16][128]) const noexcept {
        uint32_t t_m2 = prev_ctx[0];
        uint32_t t_m1 = prev_ctx[1];
        for (uint32_t m = 0u; m < m_count; ++m) {
            uint32_t row_ids[16]{};
            ref_engram_hash_token(tok_ids[m], t_m1, t_m2, hdr, row_ids);
            for (uint32_t h = 0u; h < 16u; ++h) {
                const uint8_t* src = packed_rows.data() + static_cast<size_t>(row_ids[h]) * kEngramQ8RowStride;
                ref_dequant_q8_0_blk32_row(src, out_rows[m][h]);
            }
            t_m2 = t_m1;
            t_m1 = tok_ids[m];
        }
    }
};

// ============================================================================
// Upload Helper for Slice A Weights Bundle
// ============================================================================

struct SliceAGpuBundle {
    GpuBuf           weight_buf;
    SliceAWeightsBda bda{};
    RefHcWeights     attn_hc{};
    RefHcWeights     mlp_hc{};
    RefEngramWeights engram{};
    RefGdnWeights    gdn{};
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

        engram.w_kv_eng = make_random_nvfp4_matrix(10240u, kHiddenDim, 0.035f, rng);
        engram.norm_weights.resize(3u * 8192u);
        for (float& v : engram.norm_weights) v = rng.next_f32_signed(0.15f);
        engram.conv_w.resize(8192u * 4u);
        for (float& v : engram.conv_w) v = rng.next_f32_normal(0.20f);

        gdn.inproj = make_random_nvfp4_matrix(12352u, kHiddenDim, 0.015f, rng);
        gdn.conv_w.resize(8192u * 4u);
        for (float& v : gdn.conv_w) v = rng.next_f32_normal(0.20f);
        gdn.a_log_dt_bias.resize(64u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            gdn.a_log_dt_bias[i]       = rng.next_f32_signed(0.5f) - 1.0f; // A_log
            gdn.a_log_dt_bias[32u + i] = rng.next_f32_signed(0.5f);        // dt_bias
        }
        gdn.norm_w.resize(128u);
        for (float& v : gdn.norm_w) v = 0.8f + rng.next_f32_signed(0.2f); // plain weight (NO +1.0!)
        gdn.o_proj = make_random_nvfp4_matrix(kHiddenDim, 4096u, 0.015f, rng);

        // Router + 16 VRAM experts + 1 shared + 8 RAM 4.5-bpw + 8 RAM 3.5-bpw
        moe.w_router.resize(kExpertsPerLayer * kHiddenDim);
        for (uint16_t& h : moe.w_router) h = ref_f32_to_fp16(rng.next_f32_normal(0.025f));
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

        // Pack all GPU weights into a single VRAM buffer (256 B aligned slices)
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

        bda.engram_l1.w_kv_eng_nib_bda      = append(engram.w_kv_eng.nibbles.data(), engram.w_kv_eng.nibbles.size());
        bda.engram_l1.w_kv_eng_scl_bda      = append(engram.w_kv_eng.scales.data(), engram.w_kv_eng.scales.size());
        bda.engram_l1.w_kv_eng_tensor_scale = engram.w_kv_eng.tensor_scale;
        bda.engram_l1.norm_weights_bda      = append(engram.norm_weights.data(), engram.norm_weights.size() * sizeof(float));
        bda.engram_l1.conv_w_bda            = append(engram.conv_w.data(), engram.conv_w.size() * sizeof(float));
        bda.engram_l1.norm_w_is_fp16        = false;
        bda.engram_l1.conv_dilation         = kPleConvDilation;

        bda.inproj_nib_bda      = append(gdn.inproj.nibbles.data(), gdn.inproj.nibbles.size());
        bda.inproj_scl_bda      = append(gdn.inproj.scales.data(), gdn.inproj.scales.size());
        bda.inproj_n_dim        = 12352u;
        bda.inproj_tensor_scale = gdn.inproj.tensor_scale;
        bda.separate_ba_f16     = false;

        bda.conv_w_bda          = append(gdn.conv_w.data(), gdn.conv_w.size() * sizeof(float));
        bda.a_log_dt_bias_bda   = append(gdn.a_log_dt_bias.data(), gdn.a_log_dt_bias.size() * sizeof(float));
        bda.gdn_norm_weight_bda = append(gdn.norm_w.data(), gdn.norm_w.size() * sizeof(float));

        bda.o_proj_nib_bda      = append(gdn.o_proj.nibbles.data(), gdn.o_proj.nibbles.size());
        bda.o_proj_scl_bda      = append(gdn.o_proj.scales.data(), gdn.o_proj.scales.size());
        bda.o_proj_tensor_scale = gdn.o_proj.tensor_scale;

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
        if (!weight_buf.init_vram(vk, blob.size(), &err)) {
            std::fprintf(stderr, "SliceAGpuBundle init_vram failed: %s\n", err.c_str());
            return false;
        }
        constexpr size_t kChunk = 32ULL * 1024ULL * 1024ULL;
        for (size_t off = 0; off < blob.size(); off += kChunk) {
            const size_t n = std::min(kChunk, blob.size() - off);
            if (!is_ok(exec.upload_host_to_vram(blob.data() + off, n, weight_buf.buf, off, &err))) {
                std::fprintf(stderr, "SliceAGpuBundle upload failed at off=%zu: %s\n", off, err.c_str());
                return false;
            }
        }

        // Convert relative offsets to absolute BDA addresses
        const VkDeviceAddress base = weight_buf.bda;
        auto add_base = [&](VkDeviceAddress& a) { a += base; };
        auto fix_hc = [&](HcWeightsBda& h) {
            add_base(h.norm_w_bda); add_base(h.w_inj_bda);
            add_base(h.w_down_nib_bda); add_base(h.w_down_scl_bda);
            add_base(h.w_up_nib_bda); add_base(h.w_up_scl_bda);
        };
        fix_hc(bda.attn_hc);
        fix_hc(bda.mlp_hc);
        add_base(bda.engram_l1.w_kv_eng_nib_bda);
        add_base(bda.engram_l1.w_kv_eng_scl_bda);
        add_base(bda.engram_l1.norm_weights_bda);
        add_base(bda.engram_l1.conv_w_bda);
        add_base(bda.inproj_nib_bda);
        add_base(bda.inproj_scl_bda);
        add_base(bda.conv_w_bda);
        add_base(bda.a_log_dt_bias_bda);
        add_base(bda.gdn_norm_weight_bda);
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
// Test 1: Live ACO ISA Audit Verification (Shared + Slice A = 14 Pipelines)
// ============================================================================

void test_slice_a_isa_audit(const SingleLayerPipelines& pipes) {
    std::printf("[Slice A] 1. Live ACO ISA Audit (Shared + Slice A pipelines)...\n");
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
        {"hc_pre_mix_rebar_merge",         &pipes.hc_pre_mix_rebar_merge(),         64u, 1024u, 16u},
        {"hc_post_mixer_pre_moe",          &pipes.hc_post_mixer_pre_moe(),          64u, 1024u, 16u},
        {"dense_nvfp4_gemv",               &pipes.dense_nvfp4_gemv(),               64u, 1024u, 16u},
        {"router_fp16_gemv_q4",            &pipes.router_fp16_gemv_q4(),            64u, 1024u, 16u},
        {"router_top8_ert_dispatch_main",  &pipes.router_top8_ert_dispatch_main(),  64u, 2048u, 16u},
        {"router_top8_ert_dispatch_mtp",   &pipes.router_top8_ert_dispatch_mtp(),   64u, 2048u, 16u},
        {"moe_nvfp4_gate_up_swiglu_q4",    &pipes.moe_nvfp4_gate_up_swiglu_q4(),    80u,    0u, 12u},
        {"moe_nvfp4_down_proj_q4",         &pipes.moe_nvfp4_down_proj_q4(),         64u,    0u, 16u},
        {"gdn_inproj_nvfp4",               &pipes.gdn_inproj_nvfp4(),               80u,    0u, 12u},
        {"gdn_conv1d_silu_l2norm",         &pipes.gdn_conv1d_silu_l2norm(),         64u, 1024u, 16u},
        {"gated_deltanet_decode",          &pipes.gated_deltanet_decode(),          64u, 1024u, 16u},
        {"gated_deltanet_rollback_commit", &pipes.gated_deltanet_rollback_commit(), 64u,    0u, 16u},
        {"engram_l1_poll_wait",            &pipes.engram_l1_poll_wait(),            32u,    0u, 16u},
        {"engram_l1_gate_conv_fuse",       &pipes.engram_l1_gate_conv_fuse(),       80u, 1024u, 12u},
    };

    for (const auto& c : checks) {
        const Q4IsaAuditReport& r = c.entry->audit;
        std::printf("  %-32s wave=%2u vgpr=%3u sgpr=%3u lds=%5u spills=(%u,%u) scratch=%uB waves=%2u cyc=%u %s\n",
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
    // Verify moe_nvfp4_down_proj_q4 has zero global atomics
    Q4_EXPECT_MSG(pipes.moe_nvfp4_down_proj_q4().audit.global_atomic_count == 0u,
                  "moe_nvfp4_down_proj_q4 global_atomic_count=%u",
                  pipes.moe_nvfp4_down_proj_q4().audit.global_atomic_count);
}

// ============================================================================
// Test 2 & 3: End-to-End Slice A Parity (L0 GDN, L1 GDN + Entry-L1 PLE,
//             M in {1, 3, 4}, Forced ERT Splits (8V/0R), (4V/4R), (0V/8R))
// ============================================================================

void run_slice_a_parity_case(const VkContext& vk,
                             LayerExecutor& exec,
                             RebarMailbox& rebar,
                             const SliceAGpuBundle& bundle,
                             const SyntheticEngramFile& eng_file,
                             uint32_t layer_id,
                             uint32_t active_m,
                             bool enable_engram,
                             uint32_t num_vram_topk, // 8 -> (8V/0R), 4 -> (4V/4R), 0 -> (0V/8R)
                             bool use_3p5_ram,
                             SplitMix64& rng) {
    // 1. Prepare deterministic inputs & initial states
    std::vector<float> x_init(active_m * 4u * kHiddenDim);
    for (float& v : x_init) v = rng.next_f32_normal(0.5f);

    std::vector<float> s_init(32u * 128u * 128u);
    for (float& v : s_init) v = rng.next_f32_normal(0.05f);

    std::vector<float> gdn_conv_init(3u * 8192u);
    for (float& v : gdn_conv_init) v = rng.next_f32_normal(0.2f);

    std::vector<float> eng_conv_init(9u * 8192u);
    for (float& v : eng_conv_init) v = rng.next_f32_normal(0.2f);

    // Token sequence including eos=248044 segment reset when Entry-L1 PLE is active
    std::array<uint32_t, 4> tok_ids = {1042u, kEosTokenId, 7731u, 1042u};
    std::array<uint32_t, 2> prev_ctx = {511u, 998u};
    float ref_eng_rows[kRebarMaxM][16][128]{};
    if (enable_engram) {
        eng_file.ref_fetch_rows(tok_ids.data(), active_m, prev_ctx.data(), ref_eng_rows);
    }

    // 2. Run independent CPU reference through HC pre -> (PLE) -> GDN -> HC post -> Router
    //    so we know the exact Top-8 experts for token 0..M-1 and can configure forced ERT split!
    std::vector<float> x_ref = x_init;
    std::vector<float> s_ref = s_init;
    std::vector<float> gdn_conv_ref = gdn_conv_init;
    std::vector<float> eng_conv_ref = eng_conv_init;

    std::vector<std::array<float, kHiddenDim>> ref_mixed_attn(active_m);
    std::vector<std::array<float, 4>>          ref_inj_attn(active_m);
    std::vector<std::array<float, 4096>>       ref_gdn_o(active_m);
    std::vector<std::array<float, kHiddenDim>> ref_mixer_out(active_m);
    std::vector<std::array<float, kHiddenDim>> ref_mixed_moe(active_m);
    std::vector<std::array<float, 4>>          ref_inj_mlp(active_m);
    std::vector<float>                         ref_x_after_engram;

    for (uint32_t m = 0u; m < active_m; ++m) {
        float* xm = x_ref.data() + static_cast<size_t>(m) * 4u * kHiddenDim;
        if (enable_engram) {
            ref_engram_l1_step(xm, ref_eng_rows[m], bundle.engram, eng_conv_ref);
        }
    }
    if (enable_engram) {
        ref_x_after_engram = x_ref;
    }
    for (uint32_t m = 0u; m < active_m; ++m) {
        float* xm = x_ref.data() + static_cast<size_t>(m) * 4u * kHiddenDim;
        ref_hc_pre_step(xm, bundle.attn_hc, ref_mixed_attn[m].data(), ref_inj_attn[m].data());
        ref_gdn_step(ref_mixed_attn[m].data(), bundle.gdn, s_ref, gdn_conv_ref,
                     ref_gdn_o[m].data(), ref_mixer_out[m].data());
        ref_hc_inject(xm, ref_mixer_out[m].data(), ref_inj_attn[m].data());
        ref_hc_pre_step(xm, bundle.mlp_hc, ref_mixed_moe[m].data(), ref_inj_mlp[m].data());
    }

    // Determine Top-8 experts for token 0 to build the exact forced (8V/0R), (4V/4R), or (0V/8R) ERT split
    std::vector<ForcedErtExpertSpec> split_specs;
    split_specs.reserve(kExpertsPerLayer);
    RefMoeOut probe0{};
    ref_moe_hybrid_step(ref_mixed_moe[0].data(), bundle.moe, {}, probe0);

    std::array<bool, kExpertsPerLayer> is_in_top8{};
    std::array<uint32_t, kExpertsPerLayer> top8_rank{};
    for (uint32_t k = 0u; k < kTopK; ++k) {
        is_in_top8[probe0.topk_ids[k]] = true;
        top8_rank[probe0.topk_ids[k]]  = k;
    }

    const uint8_t ram_fmt = use_3p5_ram
                                ? static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3)
                                : static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
    uint32_t ram_slot_cursor = 0u;
    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
        ForcedErtExpertSpec sp{};
        sp.expert_id = e;
        bool place_in_ram = false;
        if (is_in_top8[e]) {
            place_in_ram = (top8_rank[e] >= num_vram_topk);
        } else {
            // For M > 1, other tokens may route to experts outside token 0's Top-8:
            // keep (8V/0R) 100% VRAM and (0V/8R) 100% RAM; for (4V/4R) keep non-top8 in VRAM
            place_in_ram = (num_vram_topk == 0u);
        }
        if (place_in_ram) {
            const uint32_t rslot = ram_slot_cursor++ % 8u;
            sp.tier          = Q4ExpertTier::LOC_RAM_SLOT;
            sp.format_id     = ram_fmt;
            sp.vram_slot_idx = kErtInvalidVramSlot;
            sp.ram_slot_idx  = rslot;
            sp.ram_ptr       = use_3p5_ram
                                   ? static_cast<void*>(const_cast<Q4Cold3p5ExpertSlot*>(&bundle.moe.ram3p5_slots[rslot]))
                                   : static_cast<void*>(const_cast<Q4Nvfp4ExpertSlot*>(&bundle.moe.ram4p5_slots[rslot]));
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
                  "configure_forced_ert_split(L%u) failed: %s", layer_id, err.c_str());

    // Finish CPU reference MoE + final HC inject using the exact same ERT split
    std::vector<RefMoeOut> ref_moe(active_m);
    for (uint32_t m = 0u; m < active_m; ++m) {
        ref_moe_hybrid_step(ref_mixed_moe[m].data(), bundle.moe, split_specs, ref_moe[m]);
        float* xm = x_ref.data() + static_cast<size_t>(m) * 4u * kHiddenDim;
        ref_hc_inject(xm, ref_moe[m].total_out.data(), ref_inj_mlp[m].data());
    }

    // 3. Allocate GPU state buffers & upload initial inputs
    GpuBuf x_gpu, s_in_gpu, s_out_gpu, conv_in_gpu, conv_out_gpu, eng_in_gpu, eng_out_gpu;
    Q4_EXPECT(x_gpu.init_vram(vk, x_init.size() * sizeof(float)));
    Q4_EXPECT(s_in_gpu.init_vram(vk, s_init.size() * sizeof(float)));
    Q4_EXPECT(s_out_gpu.init_vram(vk, s_init.size() * sizeof(float)));
    Q4_EXPECT(conv_in_gpu.init_vram(vk, gdn_conv_init.size() * sizeof(float)));
    Q4_EXPECT(conv_out_gpu.init_vram(vk, gdn_conv_init.size() * sizeof(float)));
    Q4_EXPECT(eng_in_gpu.init_vram(vk, eng_conv_init.size() * sizeof(float)));
    Q4_EXPECT(eng_out_gpu.init_vram(vk, eng_conv_init.size() * sizeof(float)));

    Q4_EXPECT(is_ok(exec.upload_host_to_vram(x_init.data(), x_init.size() * sizeof(float), x_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(s_init.data(), s_init.size() * sizeof(float), s_in_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(gdn_conv_init.data(), gdn_conv_init.size() * sizeof(float), conv_in_gpu.buf, 0)));
    Q4_EXPECT(is_ok(exec.upload_host_to_vram(eng_conv_init.data(), eng_conv_init.size() * sizeof(float), eng_in_gpu.buf, 0)));

    // 4. Execute live GPU + CPU-hybrid Slice A
    SliceARunParams p{};
    p.layer_id              = layer_id;
    p.active_m              = active_m;
    p.token_seq             = 100u + active_m;
    p.x_bda                 = x_gpu.bda;
    p.gdn_s_in_bda          = s_in_gpu.bda;
    p.gdn_s_out_bda         = s_out_gpu.bda;
    p.gdn_conv_in_bda       = conv_in_gpu.bda;
    p.gdn_conv_out_bda      = conv_out_gpu.bda;
    p.enable_engram_l1      = enable_engram;
    GpuBuf cached;
    if (enable_engram) {
        Q4_EXPECT(cached.init_vram(vk, 4u*kHiddenDim*sizeof(float)));
        p.ple_x_cached_bda = cached.bda;
    }
    p.engram_conv_in_bda    = eng_in_gpu.bda;
    p.engram_conv_out_bda   = eng_out_gpu.bda;
    p.engram_token_ids      = enable_engram ? tok_ids.data() : nullptr;
    p.engram_prev_ctx       = enable_engram ? prev_ctx.data() : nullptr;
    p.finalize_moe_merge    = true;
    p.skip_moe              = false;
    p.record_timestamps     = true;
    p.weights               = bundle.bda;

    SliceARunResult res{};
    Q4_EXPECT_MSG(is_ok(exec.execute_slice_a(p, &res, &err)),
                  "execute_slice_a(L%u M=%u split=%uV/%uR) failed: %s",
                  layer_id, active_m, num_vram_topk, 8u - num_vram_topk, err.c_str());
    Q4_EXPECT(res.watchdog_tripped == REBAR_WD_OK);

    // Verify CPU MoE actually ran when RAM experts were scheduled (non-tautological!)
    if (num_vram_topk == 8u) {
        Q4_EXPECT_MSG(res.cpu_moe_requests_serviced == 0u,
                      "Expected 0 CPU MoE requests for (8V/0R), got %u", res.cpu_moe_requests_serviced);
    } else {
        Q4_EXPECT_MSG(res.cpu_moe_requests_serviced >= 1u && res.cpu_moe_experts_evaluated >= (8u - num_vram_topk),
                      "Expected CPU MoE execution for (%uV/%uR), got reqs=%u experts=%u",
                      num_vram_topk, 8u - num_vram_topk, res.cpu_moe_requests_serviced, res.cpu_moe_experts_evaluated);
    }

    // 5. Read back intermediates & verify ALL §5.3 sub-gates!
    // 5a. Entry-L1 Engram 0-bit row match + dilated conv state
    if (enable_engram) {
        const size_t rows_bytes = static_cast<size_t>(active_m) * 16u * 128u * sizeof(float);
        std::vector<float> staged(active_m*kHiddenDim);
        Q4_EXPECT(is_ok(exec.read_vram_to_host(cached.buf, 0, staged.data(), rows_bytes)));
        Q4_EXPECT_MSG(std::memcmp(staged.data(), ref_eng_rows, rows_bytes) == 0,
                      "Cached x_ple mismatch M=%u", active_m);
        Q4_EXPECT_MSG(std::memcmp(rebar.mailbox()->engram_l1_rows, ref_eng_rows, rows_bytes) == 0,
                      "Entry-L1 engram_l1_rows NOT 0-bit exact (M=%u)!", active_m);

        std::vector<float> eng_conv_gpu(9u * 8192u);
        Q4_EXPECT(is_ok(exec.read_vram_to_host(eng_out_gpu.buf, 0, eng_conv_gpu.data(), eng_conv_gpu.size() * sizeof(float))));
        Q4_EXPECT(!has_nan_or_inf(eng_conv_gpu.data(), eng_conv_gpu.size()));
        const double eng_diff = max_abs_diff(eng_conv_gpu.data(), eng_conv_ref.data(), eng_conv_gpu.size());
        const double eng_cos  = cosine_similarity(eng_conv_gpu.data(), eng_conv_ref.data(), eng_conv_gpu.size());
        Q4_EXPECT_MSG(eng_diff <= 2.5e-3 && eng_cos >= 0.99995,
                      "PLE conv state parity fail (M=%u): max_diff=%.3e cos=%.7f", active_m, eng_diff, eng_cos);
    }

    // 5b. HC mixed_attn parity
    std::vector<float> mixed_attn_gpu(active_m * kHiddenDim);
    Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().mixed_attn.offset,
                                           mixed_attn_gpu.data(), mixed_attn_gpu.size() * sizeof(float))));
    Q4_EXPECT(!has_nan_or_inf(mixed_attn_gpu.data(), mixed_attn_gpu.size()));
    for (uint32_t m = 0u; m < active_m; ++m) {
        const double d = max_abs_diff(mixed_attn_gpu.data() + m * kHiddenDim, ref_mixed_attn[m].data(), kHiddenDim);
        const double c = cosine_similarity(mixed_attn_gpu.data() + m * kHiddenDim, ref_mixed_attn[m].data(), kHiddenDim);
        const double tol = enable_engram ? 1e-3 : 1.5e-4;
        Q4_EXPECT_MSG(d <= tol && c >= 0.99999,
                      "HC mixed_attn fail (L%u M=%u m=%u): max_diff=%.3e cos=%.7f", layer_id, active_m, m, d, c);
    }

    // 5c. GDN S_out and o_t parity
    std::vector<float> s_gpu(s_ref.size());
    std::vector<float> gdn_o_gpu(active_m * 4096u);
    Q4_EXPECT(is_ok(exec.read_vram_to_host(s_out_gpu.buf, 0, s_gpu.data(), s_gpu.size() * sizeof(float))));
    Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().gdn_o_out.offset,
                                           gdn_o_gpu.data(), gdn_o_gpu.size() * sizeof(float))));
    Q4_EXPECT(!has_nan_or_inf(s_gpu.data(), s_gpu.size()));
    Q4_EXPECT(!has_nan_or_inf(gdn_o_gpu.data(), gdn_o_gpu.size()));
    const double s_diff = max_abs_diff(s_gpu.data(), s_ref.data(), s_gpu.size());
    Q4_EXPECT_MSG(s_diff <= 1e-4, "GDN S_out fail (L%u M=%u): max_diff=%.3e", layer_id, active_m, s_diff);
    for (uint32_t m = 0u; m < active_m; ++m) {
        const double d = max_abs_diff(gdn_o_gpu.data() + m * 4096u, ref_gdn_o[m].data(), 4096u);
        const double c = cosine_similarity(gdn_o_gpu.data() + m * 4096u, ref_gdn_o[m].data(), 4096u);
        Q4_EXPECT_MSG(d <= 1.2e-3 && c >= 0.99995,
                      "GDN o_t fail (L%u M=%u m=%u): max_diff=%.3e cos=%.7f", layer_id, active_m, m, d, c);
    }

    // 5d. Router logits & 100% Top-8 exact match
    std::vector<float> rtr_gpu(active_m * kExpertsPerLayer);
    Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().router_logits.offset,
                                           rtr_gpu.data(), rtr_gpu.size() * sizeof(float))));
    for (uint32_t m = 0u; m < active_m; ++m) {
        const float* gr = rtr_gpu.data() + m * kExpertsPerLayer;
        const double rd = max_abs_diff(gr, ref_moe[m].logits.data(), kExpertsPerLayer);
        const double rc = cosine_similarity(gr, ref_moe[m].logits.data(), kExpertsPerLayer);
        Q4_EXPECT_MSG(rd <= 1.5e-3 && rc >= 0.99999,
                      "Router logits fail (L%u M=%u m=%u): max_diff=%.3e cos=%.7f", layer_id, active_m, m, rd, rc);
        // Verify 100% exact Top-8 expert set match
        std::array<uint32_t, kExpertsPerLayer> g_order{};
        std::iota(g_order.begin(), g_order.end(), 0u);
        std::stable_sort(g_order.begin(), g_order.end(), [&](uint32_t a, uint32_t b) {
            if (gr[a] != gr[b]) return gr[a] > gr[b];
            return a < b;
        });
        std::array<uint32_t, kTopK> g_top8{};
        std::array<uint32_t, kTopK> r_top8 = ref_moe[m].topk_ids;
        for (uint32_t k = 0u; k < kTopK; ++k) g_top8[k] = g_order[k];
        std::sort(g_top8.begin(), g_top8.end());
        std::sort(r_top8.begin(), r_top8.end());
        for (uint32_t k = 0u; k < kTopK; ++k) {
            Q4_EXPECT_MSG(g_top8[k] == r_top8[k],
                          "Top-8 set mismatch (L%u M=%u m=%u k=%u): gpu=%u ref=%u",
                          layer_id, active_m, m, k, g_top8[k], r_top8[k]);
        }
    }

    // 5e. CPU ReBAR partial check when RAM experts ran
    if (num_vram_topk < 8u) {
        for (uint32_t m = 0u; m < active_m; ++m) {
            const double cd = max_abs_diff(rebar.mailbox()->cpu_summed_partial[m], ref_moe[m].cpu_partial.data(), kHiddenDim);
            Q4_EXPECT_MSG(cd <= 1e-4, "ReBAR cpu_summed_partial fail (L%u M=%u m=%u): max_diff=%.3e",
                          layer_id, active_m, m, cd);
        }
    }

    // 5f. Final X_{L+1} parity
    std::vector<float> x_gpu_out(x_ref.size());
    Q4_EXPECT(is_ok(exec.read_vram_to_host(x_gpu.buf, 0, x_gpu_out.data(), x_gpu_out.size() * sizeof(float))));
    Q4_EXPECT(!has_nan_or_inf(x_gpu_out.data(), x_gpu_out.size()));
    const double x_diff = max_abs_diff(x_gpu_out.data(), x_ref.data(), x_gpu_out.size());
    const double x_cos  = cosine_similarity(x_gpu_out.data(), x_ref.data(), x_gpu_out.size());
    Q4_EXPECT_MSG((x_diff <= 1.5e-3 || x_cos >= 0.99999) && x_cos >= 0.9999,
                  "Final X_{L+1} fail (L%u M=%u split=%uV/%uR): max_diff=%.3e cos=%.7f",
                  layer_id, active_m, num_vram_topk, 8u - num_vram_topk, x_diff, x_cos);

    std::printf("  L%u M=%u PLE=%d split=(%uV/%uR %s): S_err=%.2e X_err=%.2e cos=%.6f cpu_exp=%u gpu=%.1fus\n",
                layer_id, active_m, enable_engram ? 1 : 0, num_vram_topk, 8u - num_vram_topk,
                use_3p5_ram ? "3.5b" : "4.5b", s_diff, x_diff, x_cos,
                res.cpu_moe_experts_evaluated, res.timings.total_gpu_us);
}

// ============================================================================
// Test 4: Forced MTP Rejections — 0-ULP Rollback (GDN S + GDN conv + 288 KiB PLE conv)
// ============================================================================

void test_slice_a_mtp_rollback_0ulp(const VkContext& vk,
                                    LayerExecutor& exec,
                                    const SliceAGpuBundle& bundle,
                                    const SyntheticEngramFile& eng_file,
                                    SplitMix64& rng) {
    std::printf("[Slice A] 4. Forced MTP Rejections (0-ULP GDN S + GDN conv + 288 KiB PLE conv)...\n");

    const uint32_t kInitialMs[2] = {3u, 4u};
    std::array<uint32_t, 4> tok_ids = {2011u, 3309u, kEosTokenId, 4412u};
    std::array<uint32_t, 2> prev_ctx = {100u, 200u};

    // Configure L1 (8V/0R) for rollback test
    std::vector<ForcedErtExpertSpec> specs(kExpertsPerLayer);
    for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
        specs[e].expert_id     = e;
        specs[e].tier          = Q4ExpertTier::LOC_VRAM_SLOT;
        specs[e].format_id     = static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
        specs[e].vram_slot_idx = e % 16u;
        specs[e].ram_slot_idx  = kErtInvalidRamSlot;
    }
    Q4_EXPECT(is_ok(exec.configure_forced_ert_split(1u, specs, kNumLayers)));

    for (uint32_t initial_m : kInitialMs) {
        std::vector<float> x_init(initial_m * 4u * kHiddenDim);
        for (float& v : x_init) v = rng.next_f32_normal(0.5f);
        std::vector<float> s_init(32u * 128u * 128u);
        for (float& v : s_init) v = rng.next_f32_normal(0.05f);
        std::vector<float> gdn_conv_init(3u * 8192u);
        for (float& v : gdn_conv_init) v = rng.next_f32_normal(0.2f);
        std::vector<float> eng_conv_init(9u * 8192u);
        for (float& v : eng_conv_init) v = rng.next_f32_normal(0.2f);

        // Pre-fetch Engram rows once (0-bit verified above) so M=initial_m and sequential M=1 see identical inputs
        float eng_rows[kRebarMaxM][16][128]{};
        eng_file.ref_fetch_rows(tok_ids.data(), initial_m, prev_ctx.data(), eng_rows);

        // Allocate GPU buffers for speculative run + replay + rollback
        GpuBuf x_spec, s_commit, s_work, c_commit, c_work, c_replay, e_commit, e_work, e_replay;
        Q4_EXPECT(x_spec.init_vram(vk, x_init.size() * sizeof(float)));
        Q4_EXPECT(s_commit.init_vram(vk, s_init.size() * sizeof(float)));
        Q4_EXPECT(s_work.init_vram(vk, s_init.size() * sizeof(float)));
        Q4_EXPECT(c_commit.init_vram(vk, gdn_conv_init.size() * sizeof(float)));
        Q4_EXPECT(c_work.init_vram(vk, gdn_conv_init.size() * sizeof(float)));
        Q4_EXPECT(c_replay.init_vram(vk, 3u * 8192u * sizeof(float)));
        Q4_EXPECT(e_commit.init_vram(vk, eng_conv_init.size() * sizeof(float)));
        Q4_EXPECT(e_work.init_vram(vk, eng_conv_init.size() * sizeof(float)));
        Q4_EXPECT(e_replay.init_vram(vk, 3u * 8192u * sizeof(float)));

        Q4_EXPECT(is_ok(exec.upload_host_to_vram(x_init.data(), x_init.size() * sizeof(float), x_spec.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(s_init.data(), s_init.size() * sizeof(float), s_commit.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(gdn_conv_init.data(), gdn_conv_init.size() * sizeof(float), c_commit.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(eng_conv_init.data(), eng_conv_init.size() * sizeof(float), e_commit.buf, 0)));

        // Run speculative M = initial_m (with skip_moe=true to isolate GDN + PLE state)
        SliceARunParams sp{};
        sp.layer_id               = 1u;
        sp.active_m               = initial_m;
        sp.x_bda                  = x_spec.bda;
        sp.gdn_s_in_bda           = s_commit.bda;
        sp.gdn_s_out_bda          = s_work.bda;
        sp.gdn_conv_in_bda        = c_commit.bda;
        sp.gdn_conv_out_bda       = c_work.bda;
        sp.gdn_conv_replay_bda    = c_replay.bda;
        sp.enable_engram_l1       = true;
        sp.engram_conv_in_bda     = e_commit.bda;
        sp.engram_conv_out_bda    = e_work.bda;
        sp.engram_conv_replay_bda = e_replay.bda;
        sp.engram_token_ids       = tok_ids.data();
        sp.engram_prev_ctx        = prev_ctx.data();
        sp.skip_moe               = true;
        sp.weights                = bundle.bda;
        Q4_EXPECT(is_ok(exec.execute_slice_a(sp)));

        // Save replay buffers from scratch before sequential M=1 overwrites scratch!
        std::vector<float> k_rep(initial_m * 16u * 128u);
        std::vector<float> v_rep(initial_m * 32u * 128u);
        std::vector<float> a_rep(initial_m * 32u);
        std::vector<float> b_rep(initial_m * 32u);
        Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().gdn_k.offset, k_rep.data(), k_rep.size() * sizeof(float))));
        Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().gdn_v.offset, v_rep.data(), v_rep.size() * sizeof(float))));
        Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().gdn_alpha.offset, a_rep.data(), a_rep.size() * sizeof(float))));
        Q4_EXPECT(is_ok(exec.read_vram_to_host(exec.scratch_buffer(), exec.scratch().gdn_beta.offset, b_rep.data(), b_rep.size() * sizeof(float))));

        GpuBuf k_rep_gpu, v_rep_gpu, a_rep_gpu, b_rep_gpu;
        Q4_EXPECT(k_rep_gpu.init_vram(vk, k_rep.size() * sizeof(float)));
        Q4_EXPECT(v_rep_gpu.init_vram(vk, v_rep.size() * sizeof(float)));
        Q4_EXPECT(a_rep_gpu.init_vram(vk, a_rep.size() * sizeof(float)));
        Q4_EXPECT(b_rep_gpu.init_vram(vk, b_rep.size() * sizeof(float)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(k_rep.data(), k_rep.size() * sizeof(float), k_rep_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(v_rep.data(), v_rep.size() * sizeof(float), v_rep_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(a_rep.data(), a_rep.size() * sizeof(float), a_rep_gpu.buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(b_rep.data(), b_rep.size() * sizeof(float), b_rep_gpu.buf, 0)));

        // Now run sequential M=1 step-by-step and verify 0-ULP rollback for EVERY a in {1..initial_m-1}
        GpuBuf x_m1, s_seq[2], c_seq[2], e_seq[2];
        Q4_EXPECT(x_m1.init_vram(vk, 4u * kHiddenDim * sizeof(float)));
        for (int b = 0; b < 2; ++b) {
            Q4_EXPECT(s_seq[b].init_vram(vk, s_init.size() * sizeof(float)));
            Q4_EXPECT(c_seq[b].init_vram(vk, gdn_conv_init.size() * sizeof(float)));
            Q4_EXPECT(e_seq[b].init_vram(vk, eng_conv_init.size() * sizeof(float)));
        }
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(s_init.data(), s_init.size() * sizeof(float), s_seq[0].buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(gdn_conv_init.data(), gdn_conv_init.size() * sizeof(float), c_seq[0].buf, 0)));
        Q4_EXPECT(is_ok(exec.upload_host_to_vram(eng_conv_init.data(), eng_conv_init.size() * sizeof(float), e_seq[0].buf, 0)));

        uint32_t seq_ctx[2] = {prev_ctx[0], prev_ctx[1]};
        int cur = 0;
        for (uint32_t a = 1u; a < initial_m; ++a) {
            // Advance sequential M=1 by 1 token (index a-1)
            const uint32_t tok = tok_ids[a - 1u];
            uint32_t next_ctx[2]{};
            Q4_EXPECT(is_ok(exec.upload_host_to_vram(x_init.data() + (a - 1u) * 4u * kHiddenDim,
                                                     4u * kHiddenDim * sizeof(float), x_m1.buf, 0)));
            SliceARunParams m1p = sp;
            m1p.active_m               = 1u;
            m1p.x_bda                  = x_m1.bda;
            m1p.gdn_s_in_bda           = s_seq[cur].bda;
            m1p.gdn_s_out_bda          = s_seq[cur ^ 1].bda;
            m1p.gdn_conv_in_bda        = c_seq[cur].bda;
            m1p.gdn_conv_out_bda       = c_seq[cur ^ 1].bda;
            m1p.gdn_conv_replay_bda    = 0;
            m1p.engram_conv_in_bda     = e_seq[cur].bda;
            m1p.engram_conv_out_bda    = e_seq[cur ^ 1].bda;
            m1p.engram_conv_replay_bda = 0;
            m1p.engram_token_ids       = &tok;
            m1p.engram_prev_ctx        = seq_ctx;
            m1p.engram_next_ctx_out    = next_ctx;
            Q4_EXPECT(is_ok(exec.execute_slice_a(m1p)));
            cur ^= 1;
            seq_ctx[0] = next_ctx[0];
            seq_ctx[1] = next_ctx[1];

            // Rollback speculative run to commit_count = a
            SliceARollbackParams rp{};
            rp.commit_count           = a;
            rp.replay_stride_m        = initial_m;
            rp.num_gdn_layers         = 1u;
            rp.gdn_s_commit_bda       = s_commit.bda;
            rp.gdn_s_work_bda         = s_work.bda;
            rp.gdn_k_replay_bda       = k_rep_gpu.bda;
            rp.gdn_v_replay_bda       = v_rep_gpu.bda;
            rp.gdn_a_replay_bda       = a_rep_gpu.bda;
            rp.gdn_b_replay_bda       = b_rep_gpu.bda;
            rp.rollback_gdn_conv      = true;
            rp.gdn_conv_w_bda         = bundle.bda.conv_w_bda;
            rp.gdn_conv_in_bda        = c_commit.bda;
            rp.gdn_conv_out_bda       = c_work.bda;
            rp.gdn_conv_replay_bda    = c_replay.bda;
            rp.rollback_engram_conv   = true;
            rp.engram_conv_w_bda      = bundle.bda.engram_l1.conv_w_bda;
            rp.engram_conv_in_bda     = e_commit.bda;
            rp.engram_conv_out_bda    = e_work.bda;
            rp.engram_conv_replay_bda = e_replay.bda;
            rp.engram_conv_dilation   = kPleConvDilation;

            double rb_us = 0.0;
            Q4_EXPECT(is_ok(exec.rollback_slice_a(rp, &rb_us)));

            // Compare ALL THREE states bit-for-bit (memcmp == 0)!
            std::vector<float> s_rb(s_init.size()), s_m1(s_init.size());
            std::vector<float> c_rb(gdn_conv_init.size()), c_m1(gdn_conv_init.size());
            std::vector<float> e_rb(eng_conv_init.size()), e_m1(eng_conv_init.size());
            Q4_EXPECT(is_ok(exec.read_vram_to_host(s_work.buf, 0, s_rb.data(), s_rb.size() * sizeof(float))));
            Q4_EXPECT(is_ok(exec.read_vram_to_host(s_seq[cur].buf, 0, s_m1.data(), s_m1.size() * sizeof(float))));
            Q4_EXPECT(is_ok(exec.read_vram_to_host(c_work.buf, 0, c_rb.data(), c_rb.size() * sizeof(float))));
            Q4_EXPECT(is_ok(exec.read_vram_to_host(c_seq[cur].buf, 0, c_m1.data(), c_m1.size() * sizeof(float))));
            Q4_EXPECT(is_ok(exec.read_vram_to_host(e_work.buf, 0, e_rb.data(), e_rb.size() * sizeof(float))));
            Q4_EXPECT(is_ok(exec.read_vram_to_host(e_seq[cur].buf, 0, e_m1.data(), e_m1.size() * sizeof(float))));

            const bool s_exact = (std::memcmp(s_rb.data(), s_m1.data(), s_rb.size() * sizeof(float)) == 0);
            const bool c_exact = (std::memcmp(c_rb.data(), c_m1.data(), c_rb.size() * sizeof(float)) == 0);
            const bool e_exact = (std::memcmp(e_rb.data(), e_m1.data(), e_rb.size() * sizeof(float)) == 0);

            Q4_EXPECT_MSG(s_exact, "GDN S_commit rollback NOT 0-ULP (M=%u, a=%u)", initial_m, a);
            Q4_EXPECT_MSG(c_exact, "GDN conv rollback NOT 0-ULP (M=%u, a=%u)", initial_m, a);
            Q4_EXPECT_MSG(e_exact, "PLE 288 KiB conv rollback NOT 0-ULP (M=%u, a=%u)", initial_m, a);

            std::printf("  M=%u -> a=%u rollback: S_0ULP=%d gdn_conv_0ULP=%d ple288K_0ULP=%d (%.1f us)\n",
                        initial_m, a, s_exact ? 1 : 0, c_exact ? 1 : 0, e_exact ? 1 : 0, rb_us);
        }
    }
}

// ============================================================================
// Test 5: Live RX 7600 Kernel Roofline Checks (>=200 GB/s NVFP4/Router, >=220 GB/s GDN)
// ============================================================================

void test_slice_a_rooflines(const VkContext& vk,
                            LayerExecutor& exec,
                            const SingleLayerPipelines& pipes) {
    std::printf("[Slice A] 5. Live RX 7600 Cold GDDR6 Kernel Rooflines (VK_QUERY_TYPE_TIMESTAMP)...\n");

    // 5a. Cold GDDR6 NVFP4 GEMV (dense_nvfp4_gemv): 8 x [10240, 2048] = 90 MiB > 32 MiB IC
    {
        constexpr uint32_t kN = 10240u;
        constexpr uint32_t kK = 2048u;
        constexpr uint32_t kCopies = 8u; // 8 * 11.25 MiB = 90 MiB > 32 MiB IC
        const uint64_t nib_bytes = static_cast<uint64_t>(kN) * (kK / 2u);
        const uint64_t scl_bytes = static_cast<uint64_t>(kN) * (kK / 16u);
        const uint64_t stride = ((nib_bytes + scl_bytes + 4095ULL) & ~4095ULL);

        GpuBuf w_buf, x_buf, y_buf;
        Q4_EXPECT(w_buf.init_vram(vk, kCopies * stride));
        Q4_EXPECT(x_buf.init_vram(vk, kK * sizeof(float)));
        Q4_EXPECT(y_buf.init_vram(vk, kN * sizeof(float)));

        double avg_us = 0.0;
        const auto& p = pipes.dense_nvfp4_gemv();
        Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            for (uint32_t c = 0u; c < kCopies; ++c) {
                PcDenseNvfp4Gemv pc{};
                pc.x_addr       = x_buf.bda;
                pc.w_nib_addr   = w_buf.bda + c * stride;
                pc.w_scl_addr   = w_buf.bda + c * stride + nib_bytes;
                pc.y_addr       = y_buf.bda;
                pc.m_count      = 1u;
                pc.n_dim        = kN;
                pc.k_dim        = kK;
                pc.tensor_scale = 1.0f;
                pc.act_mode     = DENSE_ACT_NONE;
                pc.flags        = DENSE_FLAG_X_IS_FP32;
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatch(cmd, kN / 4u, 1u, 1u);
            }
        }, 6u, 10u, &avg_us)));

        const double bytes_moved = static_cast<double>(kCopies) * static_cast<double>(nib_bytes + scl_bytes);
        const double gbps = (avg_us > 0.0) ? (bytes_moved / (avg_us * 1e3)) : 0.0;
        std::printf("  dense_nvfp4_gemv (90 MiB cold):   %.2f us -> %.2f GB/s (gate >= 200.0 GB/s)\n", avg_us, gbps);
        Q4_EXPECT_MSG(gbps >= 200.0, "dense_nvfp4_gemv roofline %.2f GB/s < 200.0 GB/s", gbps);
    }

    // 5b. Cold GDDR6 Router FP16 GEMV (router_fp16_gemv_q4): 64 x [256, 2048] FP16 = 64 MiB > 32 MiB IC
    {
        constexpr uint32_t kCopies = 64u;
        const uint64_t mat_bytes = static_cast<uint64_t>(kExpertsPerLayer) * kHiddenDim * sizeof(uint16_t); // 1 MiB
        GpuBuf w_buf, x_buf, y_buf;
        Q4_EXPECT(w_buf.init_vram(vk, kCopies * mat_bytes));
        Q4_EXPECT(x_buf.init_vram(vk, kHiddenDim * sizeof(float)));
        Q4_EXPECT(y_buf.init_vram(vk, kExpertsPerLayer * sizeof(float)));

        double avg_us = 0.0;
        const auto& p = pipes.router_fp16_gemv_q4();
        Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            for (uint32_t c = 0u; c < kCopies; ++c) {
                PcRouterFp16Gemv pc{};
                pc.x_addr          = x_buf.bda;
                pc.w_router_addr   = w_buf.bda + c * mat_bytes;
                pc.logits_out_addr = y_buf.bda;
                pc.active_m        = 1u;
                pc.num_experts     = kExpertsPerLayer;
                pc.hidden_dim      = kHiddenDim;
                pc.flags           = ROUTER_GEMV_FLAG_X_IS_FP32;
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatch(cmd, 64u, 1u, 1u);
            }
        }, 6u, 10u, &avg_us)));

        const double bytes_moved = static_cast<double>(kCopies) * static_cast<double>(mat_bytes);
        const double gbps = (avg_us > 0.0) ? (bytes_moved / (avg_us * 1e3)) : 0.0;
        std::printf("  router_fp16_gemv_q4 (64 MiB cold): %.2f us -> %.2f GB/s (gate >= 200.0 GB/s)\n", avg_us, gbps);
        Q4_EXPECT_MSG(gbps >= 200.0, "router_fp16_gemv_q4 roofline %.2f GB/s < 200.0 GB/s", gbps);
    }

    // 5c. Cold GDDR6 GDN Decode (gated_deltanet_decode): 30 layers x 2 MiB R + 2 MiB W = 120 MiB > 32 MiB IC
    {
        constexpr uint32_t kLayers = 30u;
        const uint64_t s_layer_bytes = 32ULL * 128ULL * 128ULL * sizeof(float); // 2 MiB
        GpuBuf s_in, s_out, q_b, k_b, v_b, a_b, b_b, o_b, z_b, nw_b;
        Q4_EXPECT(s_in.init_vram(vk, kLayers * s_layer_bytes));
        Q4_EXPECT(s_out.init_vram(vk, kLayers * s_layer_bytes));
        Q4_EXPECT(q_b.init_vram(vk, kLayers * 16u * 128u * sizeof(float)));
        Q4_EXPECT(k_b.init_vram(vk, kLayers * 16u * 128u * sizeof(float)));
        Q4_EXPECT(v_b.init_vram(vk, kLayers * 32u * 128u * sizeof(float)));
        Q4_EXPECT(a_b.init_vram(vk, kLayers * 32u * sizeof(float)));
        Q4_EXPECT(b_b.init_vram(vk, kLayers * 32u * sizeof(float)));
        Q4_EXPECT(o_b.init_vram(vk, kLayers * 32u * 128u * sizeof(float)));
        Q4_EXPECT(z_b.init_vram(vk, kLayers * 32u * 128u * sizeof(float)));
        Q4_EXPECT(nw_b.init_vram(vk, 128u * sizeof(float)));

        double avg_us = 0.0;
        const auto& p = pipes.gated_deltanet_decode();
        Q4_EXPECT(is_ok(exec.benchmark_kernel_us([&](VkCommandBuffer cmd) {
            PcGatedDeltanetDecode pc{};
            pc.s_in_addr        = s_in.bda;
            pc.s_out_addr       = s_out.bda;
            pc.q_addr           = q_b.bda;
            pc.k_addr           = k_b.bda;
            pc.v_addr           = v_b.bda;
            pc.alpha_addr       = a_b.bda;
            pc.beta_addr        = b_b.bda;
            pc.o_out_addr       = o_b.bda;
            pc.active_m         = 1u;
            pc.layer_stride_m   = 1u;
            pc.z_addr           = z_b.bda;
            pc.norm_weight_addr = nw_b.bda;
            pc.norm_eps         = 1e-6f;
            pc.flags            = GDN_DECODE_FLAG_APPLY_GATED_NORM;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd, 1u, kGdnVHeads, kLayers);
        }, 2u, 8u, &avg_us)));

        const double bytes_moved = static_cast<double>(kLayers) * static_cast<double>(2ULL * s_layer_bytes);
        const double gbps = (avg_us > 0.0) ? (bytes_moved / (avg_us * 1e3)) : 0.0;
        std::printf("  gated_deltanet_decode (30L=120MB): %.2f us -> %.2f GB/s (gate >= 220.0 GB/s)\n", avg_us, gbps);
        Q4_EXPECT_MSG(gbps >= 220.0, "gated_deltanet_decode roofline %.2f GB/s < 220.0 GB/s", gbps);
    }
}

} // namespace

int main() {
    std::printf("=== Milestone 1C: Slice A (GDN + Entry-L1 PLE/Engram) End-to-End Parity ===\n");
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    std::string err;
    VkContext vk;
    Q4_EXPECT_MSG(is_ok(vk.init({}, &err)), "VkContext::init failed: %s", err.c_str());
    if (!vk.is_initialized()) return 1;

    SingleLayerPipelines pipes;
    Q4_EXPECT_MSG(is_ok(pipes.init(vk.device(), QWEN4_SHADER_DIR)), "SingleLayerPipelines::init failed");
    if (!pipes.is_initialized()) return 1;

    // 1. Live ACO ISA Audit (Shared + Slice A)
    test_slice_a_isa_audit(pipes);

    // Runtime infrastructure: RebarMailbox + StagingRing + ErtTable + 5c WorkerPool + UringPool + EngramReader
    RebarMailbox rebar;
    Q4_EXPECT_MSG(is_ok(rebar.init(vk, &err)), "RebarMailbox::init failed: %s", err.c_str());
    StagingRing staging;
    Q4_EXPECT_MSG(is_ok(staging.init(vk, &err)), "StagingRing::init failed: %s", err.c_str());
    ErtTable ert;
    cpu::WorkerPool workers;
    Q4_EXPECT_MSG(workers.init(5u, &err), "WorkerPool::init(5) failed: %s", err.c_str());

    SplitMix64 rng(0x511CEA01ULL);
    SyntheticEngramFile eng_file;
    const std::string eng_path = "tmp_slice_a_engram_1c.engram";
    Q4_EXPECT_MSG(eng_file.create(eng_path, 349u, rng), "Failed to create synthetic NOCOW .engram file");

    io::UringPool uring_pool;
    io::UringPoolConfig ucfg{};
    ucfg.num_slices  = 1u;
    ucfg.slice_bytes = 4ULL * 1024ULL * 1024ULL;
    ucfg.init_rings  = true;
    Q4_EXPECT_MSG(is_ok(uring_pool.init(ucfg, &err)), "UringPool::init failed: %s", err.c_str());

    io::EngramReader eng_reader;
    // Use full 140.25 MiB Headless CLOCK row cache (2^17 sets x 8 ways)
    Q4_EXPECT_MSG(is_ok(eng_reader.open(eng_path, io::EngramRowCache::kHeadlessSetsLog2, true, &err)),
                  "EngramReader::open failed: %s", err.c_str());
    Q4_EXPECT(eng_reader.row_cache().total_bytes() == io::EngramRowCache::kHeadlessCacheBytes);

    LayerExecutor exec;
    Q4_EXPECT_MSG(is_ok(exec.init(vk, rebar, ert, workers, pipes, &staging, &uring_pool, &eng_reader, &err)),
                  "LayerExecutor::init failed: %s", err.c_str());

    SliceAGpuBundle bundle;
    if (!bundle.build_and_upload(vk, exec, rng)) {
        Q4_EXPECT(false);
        return 1;
    }

    // 2. End-to-End Slice A L0 GDN & L1 GDN + Entry-L1 PLE across M in {1, 3, 4}
    std::printf("[Slice A] 2. End-to-End L0 GDN & L1 GDN+PLE Parity (M in {1, 3, 4})...\n");
    for (uint32_t m : {1u, 3u, 4u}) {
        run_slice_a_parity_case(vk, exec, rebar, bundle, eng_file, 0u, m, false, 8u, false, rng);
        run_slice_a_parity_case(vk, exec, rebar, bundle, eng_file, 1u, m, true,  8u, false, rng);
    }

    // 3. Forced ERT Splits: (8V/0R), (4V/4R), (0V/8R) on interior GDN L2 with M_REBAR + 5c AVX2 CPU MoE
    std::printf("[Slice A] 3. Forced ERT Splits (8V/0R), (4V/4R), (0V/8R) w/ 5c AVX2 + M_REBAR...\n");
    for (uint32_t m : {1u, 3u, 4u}) {
        run_slice_a_parity_case(vk, exec, rebar, bundle, eng_file, 2u, m, false, 8u, false, rng);
        run_slice_a_parity_case(vk, exec, rebar, bundle, eng_file, 2u, m, false, 4u, true,  rng);
        run_slice_a_parity_case(vk, exec, rebar, bundle, eng_file, 2u, m, false, 0u, true,  rng);
    }
    // Also verify 4.5-bpw RAM path on (4V/4R)
    run_slice_a_parity_case(vk, exec, rebar, bundle, eng_file, 2u, 3u, false, 4u, false, rng);

    // 4. Forced MTP Rejections: 0-ULP Rollback (GDN S + GDN conv + 288 KiB dilated PLE conv)
    test_slice_a_mtp_rollback_0ulp(vk, exec, bundle, eng_file, rng);

    // 5. Live RX 7600 Kernel Rooflines
    test_slice_a_rooflines(vk, exec, pipes);

    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    std::printf("=== Slice A Summary: %d/%d checks passed (%d failures) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
