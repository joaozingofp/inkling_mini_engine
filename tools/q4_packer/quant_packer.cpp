#include "quant_packer.h"

#include "checksum.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace qwen4::packer {

namespace {

// Compile-time / once-initialized 256-entry unsigned E4M3FN lookup table.
struct E4m3Lut {
    float u[256];
    E4m3Lut() noexcept {
        for (int b = 0; b < 256; ++b) {
            int mag = b & 0x7F;
            if (mag == 0x7F) {
                u[b] = 0.0f;
            } else {
                int e = (mag >> 3) & 0xF;
                int m = mag & 0x7;
                u[b] = (e == 0)
                    ? (static_cast<float>(m) * std::ldexp(1.0f, -9))
                    : ((1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7));
            }
        }
    }
};

const E4m3Lut& e4m3_lut() noexcept {
    static const E4m3Lut kLut;
    return kLut;
}

inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

}  // namespace

uint16_t f32_to_fp16(float x) noexcept {
    __m128 v = _mm_set_ss(x);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(h) & 0xFFFF);
}

float fp16_to_f32(uint16_t h) noexcept {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // NaN preservation
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    // Round-to-nearest-even
    uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

float decode_e4m3fn_unsigned(uint8_t b) noexcept {
    return e4m3_lut().u[b];
}

float decode_e4m3fn_signed(uint8_t b) noexcept {
    float v = e4m3_lut().u[b];
    return (b & 0x80u) ? -v : v;
}

uint8_t quantize_e4m3fn_unsigned(float val) noexcept {
    if (!(val > 0.0f) || !std::isfinite(val)) return 0x00;
    if (val >= 448.0f) return 0x7E;
    const auto& lut = e4m3_lut().u;
    uint8_t best = 0x00;
    float best_err = val;
    for (int b = 1; b <= 0x7E; ++b) {
        float d = std::fabs(val - lut[b]);
        if (d < best_err) {
            best_err = d;
            best = static_cast<uint8_t>(b);
        }
    }
    return best;
}

float decode_e2m1_nibble(uint8_t nibble) noexcept {
    float m = kNvfp4E2m1MagLut[nibble & 7u];
    return (nibble & 8u) ? -m : m;
}

uint8_t quantize_e2m1_nibble(float normalized_val) noexcept {
    float a = std::fabs(normalized_val);
    uint8_t mag = 0;
    // '>=' matches np.searchsorted([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], abs_w, side='right').
    if      (a >= 5.0f)  mag = 7;  // 6.0
    else if (a >= 3.5f)  mag = 6;  // 4.0
    else if (a >= 2.5f)  mag = 5;  // 3.0
    else if (a >= 1.75f) mag = 4;  // 2.0
    else if (a >= 1.25f) mag = 3;  // 1.5
    else if (a >= 0.75f) mag = 2;  // 1.0
    else if (a >= 0.25f) mag = 1;  // 0.5
    else                 mag = 0;  // 0.0

    // Canonical +0.0f when magnitude is 0.
    uint8_t sgn = (mag == 0 || normalized_val >= 0.0f) ? 0u : 8u;
    return static_cast<uint8_t>(sgn | mag);
}

void dequant_fp8_block128(const uint8_t* fp8_data,
                          const float* scale_inv,
                          int rows,
                          int cols,
                          float* out_f32) noexcept {
    const int sc_cols = (cols + 127) / 128;
    const auto& lut = e4m3_lut().u;
    for (int r = 0; r < rows; ++r) {
        const int br = r / 128;
        const uint8_t* src_row = fp8_data + static_cast<size_t>(r) * cols;
        float* dst_row = out_f32 + static_cast<size_t>(r) * cols;
        const float* sc_row = scale_inv + static_cast<size_t>(br) * sc_cols;
        for (int c = 0; c < cols; ++c) {
            uint8_t b = src_row[c];
            float v = lut[b];
            if (b & 0x80u) v = -v;
            dst_row[c] = v * sc_row[c / 128];
        }
    }
}

float quantize_matrix_nvfp4(const float* src,
                            int rows,
                            int cols,
                            uint8_t* nib_out,
                            uint8_t* scl_out,
                            bool use_tensor_scale,
                            bool mse_clip) noexcept {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    float global_amax = 0.0f;
    for (size_t i = 0; i < total; ++i) {
        float a = std::fabs(src[i]);
        if (std::isfinite(a) && a > global_amax) global_amax = a;
    }
    const bool do_mse = use_tensor_scale && mse_clip;
    const float kMaxNvfp4 = do_mse ? (4.0f * 448.0f) : (6.0f * 448.0f);
    float tensor_scale = 1.0f;
    if (use_tensor_scale && global_amax > 0.0f) {
        tensor_scale = global_amax / kMaxNvfp4;
        if (tensor_scale < 1e-12f) tensor_scale = 1.0f;
    }

    const int blocks_per_row = cols / 16;
    const auto& lut = e4m3_lut().u;
    constexpr int kBimodalGrid[9] = {-2, -1, 0, 1, 3, 4, 5, 6, 7};

    for (int r = 0; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        uint8_t* r_nib = nib_out + static_cast<size_t>(r) * (cols / 2);
        uint8_t* r_scl = scl_out + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            float w_blk[16];
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                float w = std::isfinite(row[b * 16 + i]) ? row[b * 16 + i] : 0.0f;
                w_blk[i] = w;
                float a = std::fabs(w);
                if (a > amax) amax = a;
            }
            uint8_t s_code = 0x00;
            if (amax > 0.0f) {
                float ideal_s = amax / (6.0f * tensor_scale);
                uint8_t base_idx = quantize_e4m3fn_unsigned(ideal_s);
                if (!do_mse) {
                    s_code = base_idx;
                } else {
                    uint8_t best_idx = static_cast<uint8_t>(std::clamp(static_cast<int>(base_idx), 1, 126));
                    float best_sse = 1e38f;
                    for (int g = 0; g < 9; ++g) {
                        int cand = std::clamp(static_cast<int>(base_idx) + kBimodalGrid[g], 1, 126);
                        float s_val = lut[cand] * tensor_scale;
                        float inv_s = 1.0f / s_val;
                        float sse = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            float a = std::fabs(w_blk[i]);
                            float ra = a * inv_s;
                            uint8_t mag = 0;
                            if      (ra >= 5.0f)  mag = 7;
                            else if (ra >= 3.5f)  mag = 6;
                            else if (ra >= 2.5f)  mag = 5;
                            else if (ra >= 1.75f) mag = 4;
                            else if (ra >= 1.25f) mag = 3;
                            else if (ra >= 0.75f) mag = 2;
                            else if (ra >= 0.25f) mag = 1;
                            float diff = a - kNvfp4E2m1MagLut[mag] * s_val;
                            sse += diff * diff;
                        }
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_idx = static_cast<uint8_t>(cand);
                        }
                    }
                    s_code = best_idx;
                }
            }
            r_scl[b] = s_code;
            float s_val = lut[s_code] * tensor_scale;
            float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

            for (int i = 0; i < 16; i += 2) {
                uint8_t n0 = quantize_e2m1_nibble(w_blk[i] * inv_s);
                uint8_t n1 = quantize_e2m1_nibble(w_blk[i + 1] * inv_s);
                r_nib[b * 8 + (i / 2)] = static_cast<uint8_t>((n1 << 4) | (n0 & 0x0Fu));
            }
        }
    }
    return tensor_scale;
}

void dequantize_matrix_nvfp4(const uint8_t* nib,
                             const uint8_t* scl,
                             float tensor_scale,
                             int rows,
                             int cols,
                             float* dst) noexcept {
    const int blocks_per_row = cols / 16;
    const auto& lut = e4m3_lut().u;

    for (int r = 0; r < rows; ++r) {
        const uint8_t* r_nib = nib + static_cast<size_t>(r) * (cols / 2);
        const uint8_t* r_scl = scl + static_cast<size_t>(r) * blocks_per_row;
        float* r_dst = dst + static_cast<size_t>(r) * cols;
        for (int b = 0; b < blocks_per_row; ++b) {
            float s_val = lut[r_scl[b]] * tensor_scale;
            for (int i = 0; i < 16; i += 2) {
                uint8_t packed = r_nib[b * 8 + (i / 2)];
                r_dst[b * 16 + i]     = decode_e2m1_nibble(packed & 0x0Fu) * s_val;
                r_dst[b * 16 + i + 1] = decode_e2m1_nibble((packed >> 4) & 0x0Fu) * s_val;
            }
        }
    }
}

float quantize_matrix_q3_sym_e4m3(const float* src,
                                  int rows,
                                  int cols,
                                  uint8_t* qlo_out,
                                  uint8_t* qhi_out,
                                  uint8_t* scl_out,
                                  bool use_tensor_scale,
                                  bool mse_clip) noexcept {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    float global_amax = 0.0f;
    for (size_t i = 0; i < total; ++i) {
        float a = std::fabs(src[i]);
        if (std::isfinite(a) && a > global_amax) global_amax = a;
    }
    const bool do_mse = use_tensor_scale && mse_clip;
    float tensor_scale = 1.0f;
    if (use_tensor_scale && global_amax > 0.0f) {
        tensor_scale = global_amax / 448.0f;
        if (tensor_scale < 1e-12f) tensor_scale = 1.0f;
    }

    const int blocks_per_row = cols / 16;
    const auto& lut = e4m3_lut().u;
    constexpr int kQ3Grid[7] = {-4, -3, -2, -1, 0, 1, 2};

    for (int r = 0; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        uint8_t* r_qlo = qlo_out + static_cast<size_t>(r) * (cols / 4);
        uint8_t* r_qhi = qhi_out + static_cast<size_t>(r) * (cols / 8);
        uint8_t* r_scl = scl_out + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            float w_blk[16];
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                float w = std::isfinite(row[b * 16 + i]) ? row[b * 16 + i] : 0.0f;
                w_blk[i] = w;
                float a = std::fabs(w);
                if (a > amax) amax = a;
            }
            uint8_t s_code = 0x00;
            if (amax > 0.0f) {
                uint8_t base_idx = quantize_e4m3fn_unsigned(amax / tensor_scale);
                if (!do_mse) {
                    s_code = base_idx;
                } else {
                    uint8_t best_idx = static_cast<uint8_t>(std::clamp(static_cast<int>(base_idx), 1, 126));
                    float best_sse = 1e38f;
                    for (int g = 0; g < 7; ++g) {
                        int cand = std::clamp(static_cast<int>(base_idx) + kQ3Grid[g], 1, 126);
                        float s_val = lut[cand] * tensor_scale;
                        float inv_s = 1.0f / s_val;
                        float sse = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            float a = std::fabs(w_blk[i]);
                            float ra = a * inv_s;
                            uint32_t c = 0;
                            if      (ra >= kQ3QuantThresholds[2]) c = 3;
                            else if (ra >= kQ3QuantThresholds[1]) c = 2;
                            else if (ra >= kQ3QuantThresholds[0]) c = 1;
                            float diff = a - kQ3MagLut[c] * s_val;
                            sse += diff * diff;
                        }
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_idx = static_cast<uint8_t>(cand);
                        }
                    }
                    s_code = best_idx;
                }
            }
            r_scl[b] = s_code;
            float s_val = lut[s_code] * tensor_scale;
            float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

            uint32_t packed_lo = 0;
            uint16_t packed_hi = 0;
            for (int i = 0; i < 16; ++i) {
                float w = w_blk[i];
                float r_abs = std::fabs(w) * inv_s;
                uint32_t c = 0;
                if      (r_abs >= kQ3QuantThresholds[2]) c = 3;
                else if (r_abs >= kQ3QuantThresholds[1]) c = 2;
                else if (r_abs >= kQ3QuantThresholds[0]) c = 1;
                else                                     c = 0;
                // Canonical +0.0f for zero-bin weights (§1.1 #2)
                uint16_t sgn = (c == 0 || w >= 0.0f) ? 0u : 1u;
                packed_lo |= (c << (2 * i));
                packed_hi |= static_cast<uint16_t>(sgn << i);
            }
            std::memcpy(r_qlo + b * 4, &packed_lo, 4);
            std::memcpy(r_qhi + b * 2, &packed_hi, 2);
        }
    }
    return tensor_scale;
}

void dequantize_matrix_q3_sym_e4m3(const uint8_t* qlo,
                                   const uint8_t* qhi,
                                   const uint8_t* scl,
                                   float tensor_scale,
                                   int rows,
                                   int cols,
                                   float* dst) noexcept {
    const int blocks_per_row = cols / 16;
    const auto& lut = e4m3_lut().u;

    for (int r = 0; r < rows; ++r) {
        const uint8_t* r_qlo = qlo + static_cast<size_t>(r) * (cols / 4);
        const uint8_t* r_qhi = qhi + static_cast<size_t>(r) * (cols / 8);
        const uint8_t* r_scl = scl + static_cast<size_t>(r) * blocks_per_row;
        float* r_dst = dst + static_cast<size_t>(r) * cols;
        for (int b = 0; b < blocks_per_row; ++b) {
            float s_val = lut[r_scl[b]] * tensor_scale;
            uint32_t packed_lo = 0;
            uint16_t packed_hi = 0;
            std::memcpy(&packed_lo, r_qlo + b * 4, 4);
            std::memcpy(&packed_hi, r_qhi + b * 2, 2);
            for (int i = 0; i < 16; ++i) {
                uint32_t c = (packed_lo >> (2 * i)) & 3u;
                bool neg = ((packed_hi >> i) & 1u) != 0;
                float m = kQ3MagLut[c];
                r_dst[b * 16 + i] = (neg ? -m : m) * s_val;
            }
        }
    }
}

void quantize_engram_row_q8_0_blk32(const float src128[128], uint8_t dst136[136]) noexcept {
    auto* q = reinterpret_cast<int8_t*>(dst136);
    uint16_t scl_h[4] = {};

    for (int blk = 0; blk < 4; ++blk) {
        const float* x = src128 + blk * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(x[i]);
            if (std::isfinite(a) && a > amax) amax = a;
        }
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        uint16_t sh = f32_to_fp16(scale);
        scl_h[blk] = sh;
        float sq = fp16_to_f32(sh);
        float inv_sq = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            float v = std::isfinite(x[i]) ? x[i] : 0.0f;
            int qi = static_cast<int>(std::lrintf(v * inv_sq));
            qi = std::clamp(qi, -127, 127);
            q[blk * 32 + i] = static_cast<int8_t>(qi);
        }
    }
    std::memcpy(dst136 + 128, scl_h, 8);
}

void dequantize_engram_row_q8_0_blk32(const uint8_t src136[136], float dst128[128]) noexcept {
    const auto* q = reinterpret_cast<const int8_t*>(src136);
    uint16_t scl_h[4];
    std::memcpy(scl_h, src136 + 128, 8);
    for (int blk = 0; blk < 4; ++blk) {
        float sc = fp16_to_f32(scl_h[blk]);
        for (int i = 0; i < 32; ++i) {
            dst128[blk * 32 + i] = static_cast<float>(q[blk * 32 + i]) * sc;
        }
    }
}

void quantize_engram_row_nvfp4(const float src128[128], uint8_t dst72[72]) noexcept {
    // 64 B nibbles followed by 8 B unsigned e4m3fn scales (8 blocks of 16, no tensor_scale field).
    (void)quantize_matrix_nvfp4(src128, 1, 128, dst72, dst72 + 64, /*use_tensor_scale=*/false);
}

void dequantize_engram_row_nvfp4(const uint8_t src72[72], float dst128[128]) noexcept {
    dequantize_matrix_nvfp4(src72, src72 + 64, 1.0f, 1, 128, dst128);
}

void quantize_matrix_q8_0_blk32_planar(const float* src,
                                       int rows,
                                       int cols,
                                       int8_t* q_out,
                                       uint16_t* scl_fp16_out) noexcept {
    const int blocks_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        int8_t* r_q = q_out + static_cast<size_t>(r) * cols;
        uint16_t* r_s = scl_fp16_out + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float a = std::fabs(row[b * 32 + i]);
                if (std::isfinite(a) && a > amax) amax = a;
            }
            float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            uint16_t sh = f32_to_fp16(scale);
            r_s[b] = sh;
            float sq = fp16_to_f32(sh);
            float inv_sq = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = std::isfinite(row[b * 32 + i]) ? row[b * 32 + i] : 0.0f;
                int qi = static_cast<int>(std::lrintf(v * inv_sq));
                qi = std::clamp(qi, -127, 127);
                r_q[b * 32 + i] = static_cast<int8_t>(qi);
            }
        }
    }
}

void dequantize_matrix_q8_0_blk32_planar(const int8_t* q,
                                         const uint16_t* scl_fp16,
                                         int rows,
                                         int cols,
                                         float* dst) noexcept {
    const int blocks_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const int8_t* r_q = q + static_cast<size_t>(r) * cols;
        const uint16_t* r_s = scl_fp16 + static_cast<size_t>(r) * blocks_per_row;
        float* r_dst = dst + static_cast<size_t>(r) * cols;
        for (int b = 0; b < blocks_per_row; ++b) {
            float sc = fp16_to_f32(r_s[b]);
            for (int i = 0; i < 32; ++i) {
                r_dst[b * 32 + i] = static_cast<float>(r_q[b * 32 + i]) * sc;
            }
        }
    }
}

Q4Error pack_nvfp4_expert_slot(const float* gate_f32,
                               const float* up_f32,
                               const float* down_f32,
                               Q4Nvfp4ExpertSlot& out_slot,
                               uint32_t* out_full_slot_crc32c,
                               bool mse_clip) noexcept {
    std::memset(&out_slot.meta_tail, 0, sizeof(out_slot.meta_tail));
    out_slot.meta_tail.tensor_scale[0] = quantize_matrix_nvfp4(
        gate_f32, static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim),
        out_slot.gate_nib, out_slot.gate_scl, true, mse_clip);
    out_slot.meta_tail.tensor_scale[1] = quantize_matrix_nvfp4(
        up_f32, static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim),
        out_slot.up_nib, out_slot.up_scl, true, mse_clip);
    out_slot.meta_tail.tensor_scale[2] = quantize_matrix_nvfp4(
        down_f32, static_cast<int>(kHiddenDim), static_cast<int>(kMoeInterDim),
        out_slot.down_nib, out_slot.down_scl, true, mse_clip);

    out_slot.meta_tail.fmt_id = static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
    out_slot.meta_tail.crc32c = crc32c_bytes(&out_slot, offsetof(Q4Nvfp4ExpertSlot, meta_tail));
    if (out_full_slot_crc32c != nullptr) {
        *out_full_slot_crc32c = crc32c_bytes(&out_slot, sizeof(Q4Nvfp4ExpertSlot));
    }
    return Q4Error::OK;
}

Q4Error pack_cold3p5_expert_slot(const float* gate_f32,
                                 const float* up_f32,
                                 const float* down_f32,
                                 uint32_t layer_id,
                                 uint32_t num_layers,
                                 Q4Cold3p5ExpertSlot& out_slot,
                                 uint32_t* out_full_slot_crc32c,
                                 bool mse_clip) noexcept {
    // HQ-1 / HQ-3: Boundary layers (L0, L1, L38, L39) are hard-forbidden from Q3_SYM_E4M3.
    if (is_boundary_layer(layer_id, num_layers)) {
        return Q4Error::BOUNDARY_FORMAT_VIOLATION;
    }

    std::memset(&out_slot.meta_tail, 0, sizeof(out_slot.meta_tail));
    out_slot.meta_tail.tensor_scale[0] = quantize_matrix_q3_sym_e4m3(
        gate_f32, static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim),
        out_slot.gate_qlo, out_slot.gate_qhi, out_slot.gate_scl, true, mse_clip);
    out_slot.meta_tail.tensor_scale[1] = quantize_matrix_q3_sym_e4m3(
        up_f32, static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim),
        out_slot.up_qlo, out_slot.up_qhi, out_slot.up_scl, true, mse_clip);
    out_slot.meta_tail.tensor_scale[2] = quantize_matrix_q3_sym_e4m3(
        down_f32, static_cast<int>(kHiddenDim), static_cast<int>(kMoeInterDim),
        out_slot.down_qlo, out_slot.down_qhi, out_slot.down_scl, true, mse_clip);

    for (int i = 0; i < 4; ++i) {
        out_slot.meta_tail.mag_lut[i] = kQ3MagLut[i];
    }
    Q4Error cb_err = validate_q3_mag_lut(out_slot.meta_tail.mag_lut);
    if (cb_err != Q4Error::OK) return cb_err;

    out_slot.meta_tail.fmt_id = static_cast<uint32_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
    out_slot.meta_tail.crc32c = crc32c_bytes(&out_slot, offsetof(Q4Cold3p5ExpertSlot, meta_tail));
    if (out_full_slot_crc32c != nullptr) {
        *out_full_slot_crc32c = crc32c_bytes(&out_slot, sizeof(Q4Cold3p5ExpertSlot));
    }
    return Q4Error::OK;
}

void fill_synthetic_weights(float* dst, size_t count, uint64_t seed, float scale) noexcept {
    uint64_t s = seed ^ 0xA5A55A5AF0F00F0FULL;
    for (size_t i = 0; i < count; ++i) {
        uint64_t r = splitmix64(s);
        // Zero-centered pseudo-Gaussian via sum of 3 uniform [-1, 1] draws.
        float u0 = (static_cast<float>(r & 0xFFFFFu) / 524288.0f) - 1.0f;
        float u1 = (static_cast<float>((r >> 20) & 0xFFFFFu) / 524288.0f) - 1.0f;
        float u2 = (static_cast<float>((r >> 40) & 0xFFFFFu) / 524288.0f) - 1.0f;
        dst[i] = ((u0 + u1 + u2) * (1.0f / 3.0f)) * scale;
    }
}

}  // namespace qwen4::packer
