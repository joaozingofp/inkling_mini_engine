#pragma once

#include <cstdint>

#include "avx2_act_q8_q4.h"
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
                                float* y_out,
                                bool caller_participates = false) noexcept;

// 5-core/6-core No-SMT AVX2 SwiGLU expert evaluation accumulating router_weights[m] * out[m] into y_accum[m, 2048].
void avx2_cold3p5_expert_swiglu_accum(WorkerPool& pool,
                                      const Q4Cold3p5ExpertSlot& expert,
                                      const float* x_in,
                                      const float* router_weights,
                                      int M,
                                      float* mid_act_scratch,
                                      float* y_accum,
                                      bool caller_participates = false) noexcept;

// ---------------------------------------------------------------------------
// Milestone 1G: vpmaddubsw (Q8_0_BLK16) INT8 Activation Kernels (MC in 1..3;
// MC == 4 automatically falls back to existing FP32 kernel for bit-exactness)
// ---------------------------------------------------------------------------

// Single-threaded Q8_0_BLK16 Q3_SYM_E4M3 GEMV across M in [1..3].
// x_q: [M, K] int8 [-127, 127], x_s: [M, K/16] FP32 block scales. K must be a multiple of 32.
void avx2_cold3p5_gemv_rows_i8(const uint8_t* qlo,
                               const uint8_t* qhi,
                               const uint8_t* scl,
                               float tensor_scale,
                               const int8_t* x_q,
                               const float* x_s,
                               int M,
                               int N,
                               int K,
                               float* y_out) noexcept;

// Single-threaded vpmaddubsw SwiGLU expert evaluation (MC in 1..3; MC==4 -> FP32 fallback).
void avx2_cold3p5_expert_swiglu_i8_st(const Q4Cold3p5ExpertSlot& expert,
                                      const float* x_in_f32,
                                      const int8_t* const x_q_ptrs[4],
                                      const float* const x_s_ptrs[4],
                                      int M,
                                      float* y_out) noexcept;

// 5-core No-SMT vpmaddubsw SwiGLU expert evaluation using pre-quantized per-layer x_in pointers.
// For M == 4 (or M > 3), dispatches automatically to FP32 `avx2_cold3p5_expert_swiglu`.
void avx2_cold3p5_expert_swiglu_i8(WorkerPool& pool,
                                   const Q4Cold3p5ExpertSlot& expert,
                                   const float* x_in_f32,
                                   const int8_t* const x_q_ptrs[4],
                                   const float* const x_s_ptrs[4],
                                   int M,
                                   Q8ActInterScratch* scratch,
                                   float* y_out,
                                   bool caller_participates = false) noexcept;

// Convenience overload for contiguous Q8ActHiddenBuf (tokens 0..M-1).
inline void avx2_cold3p5_expert_swiglu_i8(WorkerPool& pool,
                                          const Q4Cold3p5ExpertSlot& expert,
                                          const float* x_in_f32,
                                          const Q8ActHiddenBuf& x_q8,
                                          int M,
                                          Q8ActInterScratch* scratch,
                                          float* y_out,
                                          bool caller_participates = false) noexcept {
    const int8_t* xq[4] = {
        x_q8.q[0],
        x_q8.q[M > 1 ? 1 : 0],
        x_q8.q[M > 2 ? 2 : 0],
        x_q8.q[M > 3 ? 3 : 0],
    };
    const float* xs[4] = {
        x_q8.s[0],
        x_q8.s[M > 1 ? 1 : 0],
        x_q8.s[M > 2 ? 2 : 0],
        x_q8.s[M > 3 ? 3 : 0],
    };
    avx2_cold3p5_expert_swiglu_i8(pool, expert, x_in_f32, xq, xs, M, scratch, y_out, caller_participates);
}

} // namespace qwen4::cpu
