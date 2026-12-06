#pragma once

#include <cstdint>

#include "qwen4/q4k_format.h"
#include "worker_pool.h"

namespace qwen4::cpu {

// Returns a pointer to the 256-entry L1d-resident unsigned E4M3FN normal-FP32 LUT
// (0x7F and 0xFF strictly mapped to 0.0f; zero FP32 subnormal traps per DEAD_ENDS #28).
const float* e4m3_unsigned_lut() noexcept;
float decode_e4m3fn_unsigned(uint8_t b) noexcept;

// Generic single-threaded NVFP4 (4.5-bpw) block-16 GEMV across M in [1..4] vectors.
// nib: [N, K/2], scl: [N, K/16], x_in: [M, K], y_out: [M, N]. K must be a multiple of 16.
void avx2_nvfp4_gemv_rows(const uint8_t* nib,
                          const uint8_t* scl,
                          float tensor_scale,
                          const float* x_in,
                          int M,
                          int N,
                          int K,
                          float* y_out) noexcept;

// Single-threaded SwiGLU expert evaluation on Q4Nvfp4ExpertSlot (1,773,568 B).
// x_in: [M, 2048], y_out: [M, 2048]. M in [1..4].
void avx2_nvfp4_expert_swiglu_st(const Q4Nvfp4ExpertSlot& expert,
                                 const float* x_in,
                                 int M,
                                 float* y_out) noexcept;

// 5-core No-SMT AVX2 SwiGLU expert evaluation (<= 125 us across M=1..4, 0 inner-loop spills).
// mid_act_scratch: optional [M, 512] 64B-aligned scratch buffer (if nullptr, uses internal aligned buffer).
void avx2_nvfp4_expert_swiglu(WorkerPool& pool,
                              const Q4Nvfp4ExpertSlot& expert,
                              const float* x_in,
                              int M,
                              float* mid_act_scratch,
                              float* y_out) noexcept;

// 5-core No-SMT AVX2 SwiGLU expert evaluation accumulating router_weights[m] * out[m] into y_accum[m, 2048].
void avx2_nvfp4_expert_swiglu_accum(WorkerPool& pool,
                                    const Q4Nvfp4ExpertSlot& expert,
                                    const float* x_in,
                                    const float* router_weights,
                                    int M,
                                    float* mid_act_scratch,
                                    float* y_accum) noexcept;

} // namespace qwen4::cpu
