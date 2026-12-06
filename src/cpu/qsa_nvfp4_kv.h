#pragma once

#include <cstdint>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4::cpu {

// ============================================================================
// CPU Reference for QSA Native NVFP4 KV & FP8 Block-4 Indexer Compression
// Matches upstream modeling_qwen4_moe.py & tools/oracle/q4_ref_math.py (§1.1 #7)
// ============================================================================

// Computes partial M-RoPE (text-only: T==H==W) cos/sin vectors in FP64 -> FP32.
// Uses int32_t position + FP64 trig to avoid FP16 precision collapse past 2,048 tokens (DEAD_ENDS #6).
void compute_partial_rope_cos_sin(int32_t pos,
                                  float* cos_out,
                                  float* sin_out,
                                  uint32_t rotary_dim = kQsaRotaryDim,
                                  double rope_theta = static_cast<double>(kRopeThetaU32)) noexcept;

// Applies partial RoPE to x_in[0..rotary_dim-1] and strictly 0-ULP passthrough to [rotary_dim..head_dim-1].
// Supports in-place (x_in == x_out) and out-of-place execution.
void apply_partial_rope_f32(const float* x_in,
                            float* x_out,
                            uint32_t head_dim,
                            const float* cos_vec,
                            const float* sin_vec,
                            uint32_t rotary_dim = kQsaRotaryDim) noexcept;

// Qwen4MoeTextRMSNorm (+1.0 zero-centered): out = x * rsqrt(mean(x^2) + eps) * (1.0f + weight).
void rmsnorm_plus_one_f32(const float* x_in,
                          const float* weight,
                          float* x_out,
                          uint32_t dim,
                          float eps = 1e-6f) noexcept;

// Native NVFP4 block-16 KV quantize/dequantize (use_tensor_scale=false, 0.5 B nib + 1 B e4m3fn / 16 elems).
// dim must be a multiple of 16 (256 for QSA KV head).
void encode_kv_nvfp4_head(const float* src,
                          uint32_t dim,
                          uint8_t* nib_out,
                          uint8_t* scl_out) noexcept;

void decode_kv_nvfp4_head(const uint8_t* nib_in,
                          const uint8_t* scl_in,
                          uint32_t dim,
                          float* dst) noexcept;

// Upstream QSA index_qk_proj k_idx block-4 compression:
//   1. FP32 mean-pool 4 raw k_idx vectors [4][128]
//   2. k_layernorm (+1.0)
//   3. Partial RoPE (64/128 rotated, [64..127] 0-ULP passthrough) using group-start (cos_0, sin_0)
//      at group_start_pos = (pos_base >> 2) << 2.
void compress_k_idx_block4_f32(const float raw_k_idx[4][128],
                               const float k_layernorm_w[128],
                               int32_t group_start_pos,
                               float out_k_blk[128],
                               float eps = 1e-6f,
                               double rope_theta = static_cast<double>(kRopeThetaU32)) noexcept;

// Signed FP8 E4M3FN + FP16 block scale encode/decode for compressed k_idx [128].
void encode_k_idx_fp8_block(const float k_blk[128],
                            uint8_t fp8_out[128],
                            uint16_t* scale_fp16_out) noexcept;

void decode_k_idx_fp8_block(const uint8_t fp8_in[128],
                            uint16_t scale_fp16,
                            float k_blk_out[128]) noexcept;

// Exact QSA indexer score: sum_{h=0..3} relu(dot(q_idx[h], k_blk)) / sqrt(128.0f),
// with canonical -0.0f -> +0.0f.
float compute_indexer_block_score(const float q_idx[4][128],
                                  const float k_blk[128]) noexcept;

// FP16 / E4M3FN scalar helpers (F16C hardware conversion, 0x7F/0xFF -> 0.0f).
uint16_t f32_to_fp16_scalar(float v) noexcept;
float fp16_to_f32_scalar(uint16_t h) noexcept;
uint8_t encode_e4m3fn_unsigned_scalar(float v) noexcept;
uint8_t encode_e4m3fn_signed_scalar(float v) noexcept;
float decode_e4m3fn_signed_scalar(uint8_t b) noexcept;

} // namespace qwen4::cpu
