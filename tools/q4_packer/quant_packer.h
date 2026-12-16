#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/q4k_format.h"

namespace qwen4::packer {

// Locked NVFP4 magnitude table (Q3_SYM_E4M3 constants come from qwen4/hybrid_quant_guard.h)
inline constexpr float kNvfp4E2m1MagLut[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

// Scalar numeric conversions (F16C + exact IEEE-safe E4M3FN).
uint16_t f32_to_fp16(float x) noexcept;
float    fp16_to_f32(uint16_t h) noexcept;
float    bf16_to_f32(uint16_t b) noexcept;
uint16_t f32_to_bf16(float x) noexcept;

// E4M3FN unsigned & signed conversions (0x7F/0xFF -> 0.0f, never NaN).
float   decode_e4m3fn_unsigned(uint8_t b) noexcept;
float   decode_e4m3fn_signed(uint8_t b) noexcept;
uint8_t quantize_e4m3fn_unsigned(float val) noexcept;

// E2M1 nibble decode/encode (bit3 = sign, bits[2:0] = mag idx).
float   decode_e2m1_nibble(uint8_t nibble) noexcept;
uint8_t quantize_e2m1_nibble(float normalized_val) noexcept;

// FP8 E4M3 128x128 block dequantization:
//   out[r, c] = decode_e4m3fn_signed(fp8[r, c]) * scale_inv[r/128, c/128]
void dequant_fp8_block128(const uint8_t* fp8_data,
                          const float* scale_inv,
                          int rows,
                          int cols,
                          float* out_f32) noexcept;

// NVFP4 4.5-bpw (e2m1 nibble + 1B unsigned e4m3fn per 16 weights).
// `cols` must be divisible by 16.
// `nib_out`: rows * (cols / 2) bytes.
// `scl_out`: rows * (cols / 16) bytes.
// Returns tensor_scale (>= 1.0f for normal weights; scales down if global_amax > 6*448).
float quantize_matrix_nvfp4(const float* src,
                            int rows,
                            int cols,
                            uint8_t* nib_out,
                            uint8_t* scl_out,
                            bool use_tensor_scale = true,
                            bool mse_clip = false) noexcept;

void dequantize_matrix_nvfp4(const uint8_t* nib,
                             const uint8_t* scl,
                             float tensor_scale,
                             int rows,
                             int cols,
                             float* dst) noexcept;

// Q3_SYM_E4M3 3.5-bpw zero-preserving dyadic codebook ({0, 0.25, 0.5625, 1.0}).
// `cols` must be divisible by 16.
// `qlo_out`: rows * (cols / 4) bytes.
// `qhi_out`: rows * (cols / 8) bytes.
// `scl_out`: rows * (cols / 16) bytes.
// Returns tensor_scale.
float quantize_matrix_q3_sym_e4m3(const float* src,
                                  int rows,
                                  int cols,
                                  uint8_t* qlo_out,
                                  uint8_t* qhi_out,
                                  uint8_t* scl_out,
                                  bool use_tensor_scale = true,
                                  bool mse_clip = false) noexcept;

void dequantize_matrix_q3_sym_e4m3(const uint8_t* qlo,
                                   const uint8_t* qhi,
                                   const uint8_t* scl,
                                   float tensor_scale,
                                   int rows,
                                   int cols,
                                   float* dst) noexcept;

// Engram Q8_0_BLK32 row (136 B = 128 B int8 [4x32] + 4 x FP16 scales, 0 B dead pad).
void quantize_engram_row_q8_0_blk32(const float src128[128], uint8_t dst136[136]) noexcept;
void dequantize_engram_row_q8_0_blk32(const uint8_t src136[136], float dst128[128]) noexcept;

// Engram NVFP4 row (72 B = 64 B e2m1 nibbles + 8 B e4m3fn scales for 128 elements).
void quantize_engram_row_nvfp4(const float src128[128], uint8_t dst72[72]) noexcept;
void dequantize_engram_row_nvfp4(const uint8_t src72[72], float dst128[128]) noexcept;

// Planar Q8_0_BLK32 matrix (e.g. lm_head [vocab, hidden], cols % 32 == 0).
// `q_out`: rows * cols int8_t; `scl_fp16_out`: rows * (cols / 32) uint16_t FP16 scales.
void quantize_matrix_q8_0_blk32_planar(const float* src,
                                       int rows,
                                       int cols,
                                       int8_t* q_out,
                                       uint16_t* scl_fp16_out) noexcept;

void dequantize_matrix_q8_0_blk32_planar(const int8_t* q,
                                         const uint16_t* scl_fp16,
                                         int rows,
                                         int cols,
                                         float* dst) noexcept;

// Planar expert slot packers enforcing HQ-1..HQ-3 & DEAD_ENDS #66.
// gate_f32: [512, 2048], up_f32: [512, 2048], down_f32: [2048, 512].
Q4Error pack_nvfp4_expert_slot(const float* gate_f32,
                               const float* up_f32,
                               const float* down_f32,
                               Q4Nvfp4ExpertSlot& out_slot,
                               uint32_t* out_full_slot_crc32c = nullptr,
                               bool mse_clip = false) noexcept;

Q4Error pack_cold3p5_expert_slot(const float* gate_f32,
                                 const float* up_f32,
                                 const float* down_f32,
                                 uint32_t layer_id,
                                 uint32_t num_layers,
                                 Q4Cold3p5ExpertSlot& out_slot,
                                 uint32_t* out_full_slot_crc32c = nullptr,
                                 bool mse_clip = false) noexcept;

// Deterministic synthetic matrix generator (reproducible across packer & tests).
void fill_synthetic_weights(float* dst, size_t count, uint64_t seed, float scale = 0.05f) noexcept;

}  // namespace qwen4::packer
