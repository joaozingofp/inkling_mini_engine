#pragma once

#include <cstdint>

#include "avx2_act_q8_q4.h"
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
                              float* y_out,
                              bool caller_participates = false) noexcept;

// 5-core/6-core No-SMT AVX2 SwiGLU expert evaluation accumulating router_weights[m] * out[m] into y_accum[m, 2048].
void avx2_nvfp4_expert_swiglu_accum(WorkerPool& pool,
                                    const Q4Nvfp4ExpertSlot& expert,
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

// Single-threaded Q8_0_BLK16 NVFP4 GEMV across M in [1..3].
// x_q: [M, K] int8 [-127, 127], x_s: [M, K/16] FP32 block scales. K must be a multiple of 32.
void avx2_nvfp4_gemv_rows_i8(const uint8_t* nib,
                             const uint8_t* scl,
                             float tensor_scale,
                             const int8_t* x_q,
                             const float* x_s,
                             int M,
                             int N,
                             int K,
                             float* y_out) noexcept;

// Single-threaded vpmaddubsw SwiGLU expert evaluation (MC in 1..3; MC==4 -> FP32 fallback).
void avx2_nvfp4_expert_swiglu_i8_st(const Q4Nvfp4ExpertSlot& expert,
                                    const float* x_in_f32,
                                    const int8_t* const x_q_ptrs[4],
                                    const float* const x_s_ptrs[4],
                                    int M,
                                    float* y_out) noexcept;

// 5-core No-SMT vpmaddubsw SwiGLU expert evaluation using pre-quantized per-layer x_in pointers.
// For M == 4 (or M > 3), dispatches automatically to FP32 `avx2_nvfp4_expert_swiglu`.
void avx2_nvfp4_expert_swiglu_i8(WorkerPool& pool,
                                 const Q4Nvfp4ExpertSlot& expert,
                                 const float* x_in_f32,
                                 const int8_t* const x_q_ptrs[4],
                                 const float* const x_s_ptrs[4],
                                 int M,
                                 Q8ActInterScratch* scratch,
                                 float* y_out,
                                 bool caller_participates = false) noexcept;

// Convenience overload for contiguous Q8ActHiddenBuf (tokens 0..M-1).
inline void avx2_nvfp4_expert_swiglu_i8(WorkerPool& pool,
                                        const Q4Nvfp4ExpertSlot& expert,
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
    avx2_nvfp4_expert_swiglu_i8(pool, expert, x_in_f32, xq, xs, M, scratch, y_out, caller_participates);
}

} // namespace qwen4::cpu
