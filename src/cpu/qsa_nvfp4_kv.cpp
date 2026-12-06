#include "qsa_nvfp4_kv.h"
#include "avx2_nvfp4_q4.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace qwen4::cpu {

namespace {

constexpr float kE2m1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constexpr float kE2m1Mids[7] = {
    0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f
};

} // namespace

uint16_t f32_to_fp16_scalar(float v) noexcept {
    const __m128 vf = _mm_set_ss(v);
    const __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(vh) & 0xFFFF);
}

float fp16_to_f32_scalar(uint16_t h) noexcept {
    const __m128i vh = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(vh));
}

uint8_t encode_e4m3fn_unsigned_scalar(float v) noexcept {
    if (!(v > 0.0f) || !std::isfinite(v)) {
        return 0x00u;
    }
    if (v >= 448.0f) {
        return 0x7Eu;
    }
    const float* lut = e4m3_unsigned_lut();
    // Binary search over monotonic valid unsigned E4M3FN codes [0..126] (code 127 is NaN)
    int lo = 0;
    int hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (lut[mid] < v) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int idx = lo;
    const int prev = (idx > 0) ? (idx - 1) : 0;
    const float d_cur  = std::fabs(lut[idx] - v);
    const float d_prev = std::fabs(lut[prev] - v);
    return static_cast<uint8_t>((d_prev <= d_cur) ? prev : idx);
}

uint8_t encode_e4m3fn_signed_scalar(float v) noexcept {
    if (!std::isfinite(v) || v == 0.0f) {
        return 0x00u;
    }
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    const uint8_t mag = encode_e4m3fn_unsigned_scalar(std::fabs(v));
    // Canonicalize -0.0 -> 0x00
    return (mag == 0u) ? 0x00u : static_cast<uint8_t>(sign | mag);
}

float decode_e4m3fn_signed_scalar(uint8_t b) noexcept {
    if ((b & 0x7Fu) == 0x7Fu) {
        return 0.0f;
    }
    const float mag = decode_e4m3fn_unsigned(static_cast<uint8_t>(b & 0x7Fu));
    return (b & 0x80u) ? -mag : mag;
}

void compute_partial_rope_cos_sin(int32_t pos,
                                  float* cos_out,
                                  float* sin_out,
                                  uint32_t rotary_dim,
                                  double rope_theta) noexcept {
    const uint32_t half = rotary_dim / 2u;
    const double p = static_cast<double>(pos);
    for (uint32_t i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(rope_theta, static_cast<double>(2u * i) / static_cast<double>(rotary_dim));
        const double angle = p * inv_freq;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        cos_out[i]        = c;
        cos_out[i + half] = c;
        sin_out[i]        = s;
        sin_out[i + half] = s;
    }
}

void apply_partial_rope_f32(const float* x_in,
                            float* x_out,
                            uint32_t head_dim,
                            const float* cos_vec,
                            const float* sin_vec,
                            uint32_t rotary_dim) noexcept {
    const uint32_t half = rotary_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const float x0 = x_in[i];
        const float x1 = x_in[i + half];
        const float c0 = cos_vec[i];
        const float s0 = sin_vec[i];
        const float c1 = cos_vec[i + half];
        const float s1 = sin_vec[i + half];
        // Matches _rotate_half(x) = [-x[half:], x[:half]]
        x_out[i]        = x0 * c0 + (-x1) * s0;
        x_out[i + half] = x1 * c1 +   x0  * s1;
    }
    // Strict 0-ULP passthrough for [rotary_dim .. head_dim-1]
    if (x_out != x_in && head_dim > rotary_dim) {
        std::memcpy(x_out + rotary_dim, x_in + rotary_dim,
                    static_cast<size_t>(head_dim - rotary_dim) * sizeof(float));
    }
}

void rmsnorm_plus_one_f32(const float* x_in,
                          const float* weight,
                          float* x_out,
                          uint32_t dim,
                          float eps) noexcept {
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        sum_sq += x_in[i] * x_in[i];
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
        x_out[i] = (x_in[i] * inv_rms) * (1.0f + weight[i]);
    }
}

void encode_kv_nvfp4_head(const float* src,
                          uint32_t dim,
                          uint8_t* nib_out,
                          uint8_t* scl_out) noexcept {
    const uint32_t num_blocks = dim / 16u;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float* blk = src + b * 16u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
            amax = std::max(amax, std::fabs(blk[i]));
        }
        const uint8_t s_code = encode_e4m3fn_unsigned_scalar(amax / 6.0f);
        scl_out[b] = s_code;
        const float s_val = decode_e4m3fn_unsigned(s_code);
        const float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

        uint8_t codes[16];
        for (uint32_t i = 0; i < 16u; ++i) {
            const float wn = blk[i] * inv_s;
            const float aw = std::fabs(wn);
            uint8_t mag_idx = 0u;
            for (uint8_t m = 0; m < 7u; ++m) {
                if (aw >= kE2m1Mids[m]) {
                    mag_idx = static_cast<uint8_t>(m + 1u);
                }
            }
            if (mag_idx == 0u) {
                codes[i] = 0u; // canonical +0.0
            } else {
                const uint8_t sgn = (wn < 0.0f) ? 8u : 0u;
                codes[i] = static_cast<uint8_t>(sgn | mag_idx);
            }
        }
        uint8_t* dst = nib_out + b * 8u;
        for (uint32_t i = 0; i < 8u; ++i) {
            dst[i] = static_cast<uint8_t>(codes[2u * i] | (codes[2u * i + 1u] << 4));
        }
    }
}

void decode_kv_nvfp4_head(const uint8_t* nib_in,
                          const uint8_t* scl_in,
                          uint32_t dim,
                          float* dst) noexcept {
    const uint32_t num_blocks = dim / 16u;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float s_val = decode_e4m3fn_unsigned(scl_in[b]);
        const uint8_t* src = nib_in + b * 8u;
        float* out = dst + b * 16u;
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint8_t byte = src[i];
            out[2u * i]      = kE2m1Lut[byte & 0x0Fu] * s_val;
            out[2u * i + 1u] = kE2m1Lut[(byte >> 4) & 0x0Fu] * s_val;
        }
    }
}

void compress_k_idx_block4_f32(const float raw_k_idx[4][128],
                               const float k_layernorm_w[128],
                               int32_t group_start_pos,
                               float out_k_blk[128],
                               float eps,
                               double rope_theta) noexcept {
    float mean_k[128];
    for (uint32_t d = 0; d < 128u; ++d) {
        mean_k[d] = 0.25f * (raw_k_idx[0][d] + raw_k_idx[1][d] + raw_k_idx[2][d] + raw_k_idx[3][d]);
    }
    float normed_k[128];
    rmsnorm_plus_one_f32(mean_k, k_layernorm_w, normed_k, 128u, eps);

    float cos0[kQsaRotaryDim];
    float sin0[kQsaRotaryDim];
    compute_partial_rope_cos_sin(group_start_pos, cos0, sin0, kQsaRotaryDim, rope_theta);
    apply_partial_rope_f32(normed_k, out_k_blk, 128u, cos0, sin0, kQsaRotaryDim);
}

void encode_k_idx_fp8_block(const float k_blk[128],
                            uint8_t fp8_out[128],
                            uint16_t* scale_fp16_out) noexcept {
    float amax = 0.0f;
    for (uint32_t d = 0; d < 128u; ++d) {
        amax = std::max(amax, std::fabs(k_blk[d]));
    }
    const uint16_t scl_h = (amax > 0.0f) ? f32_to_fp16_scalar(amax / 448.0f) : 0u;
    *scale_fp16_out = scl_h;
    const float scl_f32 = fp16_to_f32_scalar(scl_h);
    if (scl_f32 == 0.0f) {
        std::memset(fp8_out, 0, 128u);
        return;
    }
    const float inv_s = 1.0f / scl_f32;
    for (uint32_t d = 0; d < 128u; ++d) {
        fp8_out[d] = encode_e4m3fn_signed_scalar(k_blk[d] * inv_s);
    }
}

void decode_k_idx_fp8_block(const uint8_t fp8_in[128],
                            uint16_t scale_fp16,
                            float k_blk_out[128]) noexcept {
    const float scl_f32 = fp16_to_f32_scalar(scale_fp16);
    if (scl_f32 == 0.0f) {
        std::memset(k_blk_out, 0, 128u * sizeof(float));
        return;
    }
    for (uint32_t d = 0; d < 128u; ++d) {
        k_blk_out[d] = decode_e4m3fn_signed_scalar(fp8_in[d]) * scl_f32;
    }
}

float compute_indexer_block_score(const float q_idx[4][128],
                                  const float k_blk[128]) noexcept {
    float acc = 0.0f;
    for (uint32_t h = 0; h < 4u; ++h) {
        float dot = 0.0f;
        for (uint32_t d = 0; d < 128u; ++d) {
            dot += q_idx[h][d] * k_blk[d];
        }
        if (dot > 0.0f) {
            acc += dot;
        }
    }
    const float score = acc / std::sqrt(128.0f);
    // Canonicalize -0.0f -> +0.0f
    return (score == 0.0f) ? 0.0f : score;
}

} // namespace qwen4::cpu
