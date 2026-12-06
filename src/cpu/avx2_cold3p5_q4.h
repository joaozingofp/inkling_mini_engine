#pragma once

#include <cstdint>

#include "qwen4/q4k_format.h"
#include "worker_pool.h"

namespace qwen4::cpu {

// Generic single-threaded zero-preserving Q3_SYM_E4M3 (3.5-bpw) block-16 GEMV across M in [1..4].
// qlo: [N, K/4], qhi: [N, K/8], scl: [N, K/16], x_in: [M, K], y_out: [M, N]. K must be a multiple of 32.
void avx2_cold3p5_gemv_rows(const uint8_t* qlo,
                            const uint8_t* qhi,
                            const uint8_t* scl,
                            float tensor_scale,
                            const float* x_in,
                            int M,
                            int N,
                            int K,
                            float* y_out) noexcept;

// Single-threaded SwiGLU expert evaluation on Q4Cold3p5ExpertSlot (1,384,448 B).
// x_in: [M, 2048], y_out: [M, 2048]. M in [1..4].
void avx2_cold3p5_expert_swiglu_st(const Q4Cold3p5ExpertSlot& expert,
                                   const float* x_in,
                                   int M,
                                   float* y_out) noexcept;

// 5-core No-SMT AVX2 SwiGLU expert evaluation (<= 105-120 us across M=1..4, 0 inner-loop spills).
void avx2_cold3p5_expert_swiglu(WorkerPool& pool,
                                const Q4Cold3p5ExpertSlot& expert,
                                const float* x_in,
                                int M,
                                float* mid_act_scratch,
                                float* y_out) noexcept;

// 5-core No-SMT AVX2 SwiGLU expert evaluation accumulating router_weights[m] * out[m] into y_accum[m, 2048].
void avx2_cold3p5_expert_swiglu_accum(WorkerPool& pool,
                                      const Q4Cold3p5ExpertSlot& expert,
                                      const float* x_in,
                                      const float* router_weights,
                                      int M,
                                      float* mid_act_scratch,
                                      float* y_accum) noexcept;

} // namespace qwen4::cpu
