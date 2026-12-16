#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

#include "qwen4/q4k_format.h"
#include "qwen4/rebar_abi.h"

namespace qwen4::cpu {

// ============================================================================
// Milestone 1G: Shared Q8_0_BLK16 Activation Quantizer for AVX2 vpmaddubsw MoE
// - Symmetric int8 in [-127, 127] (never -128 -> safe for vpsignb negation)
// - Block-16 FP32 scales matching NVFP4_4_5BPW and Q3_SYM_E4M3 block layout
// - Zero dynamic allocations; fits in L1d (< 11 KiB per buffer)
// - Safe zero-block handling: amax == 0.0f -> q[0..15] = 0, scale = 0.0f
// ============================================================================

inline constexpr int kActQ8BlkSize    = 16;
inline constexpr int kActQ8MaxM       = static_cast<int>(kRebarMaxM); // 4
inline constexpr int kActQ8HiddenBlks = static_cast<int>(kHiddenDim) / kActQ8BlkSize;   // 128
inline constexpr int kActQ8InterBlks  = static_cast<int>(kMoeInterDim) / kActQ8BlkSize; // 32

struct alignas(64) Q8ActHiddenBuf {
    alignas(64) int8_t q[kActQ8MaxM][kHiddenDim];
    alignas(64) float  s[kActQ8MaxM][kActQ8HiddenBlks];
};

struct alignas(64) Q8ActInterScratch {
    alignas(64) float  mid_f32[kActQ8MaxM][kMoeInterDim];
    alignas(64) int8_t mid_q[kActQ8MaxM][kMoeInterDim];
    alignas(64) float  mid_s[kActQ8MaxM][kActQ8InterBlks];
};

// Partition `total` rows (multiple of 16) across `num_workers` on exact 16-row boundaries
// so each worker can quantize its own post-SiLU mid_f32 slice without cross-thread races.
static inline void row_range_blk16(int total, int tid, int num_workers, int& r0, int& r1) noexcept {
    const int blks = total / kActQ8BlkSize;
    const int base = blks / num_workers;
    const int rem  = blks % num_workers;
    const int b0   = tid * base + std::min(tid, rem);
    const int b1   = b0 + base + (tid < rem ? 1 : 0);
    r0 = b0 * kActQ8BlkSize;
    r1 = b1 * kActQ8BlkSize;
}

// Quantizes FP32 vector `src[0..K)` (K must be a multiple of 16) into symmetric Q8_0_BLK16.
// Shared across BOTH NVFP4_4_5BPW (half-LUT) and Q3_SYM_E4M3 (div16-LUT) kernels.
static inline void quantize_act_q8_blk16(const float* __restrict__ src,
                                         int K,
                                         int8_t* __restrict__ dst_q,
                                         float* __restrict__ dst_scales) noexcept {
    const int nblk = K >> 4;
    const __m256  amask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m128i m127  = _mm_set1_epi8(-127);

    for (int b = 0; b < nblk; ++b) {
        const __m256 v0 = _mm256_loadu_ps(src + (b << 4));
        const __m256 v1 = _mm256_loadu_ps(src + (b << 4) + 8);
        const __m256 mx = _mm256_max_ps(_mm256_and_ps(v0, amask), _mm256_and_ps(v1, amask));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);

        if (!(amax > 0.0f)) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + (b << 4)), _mm_setzero_si128());
            dst_scales[b] = 0.0f;
            continue;
        }

        dst_scales[b] = amax * (1.0f / 127.0f);
        const __m256  vinv = _mm256_set1_ps(127.0f / amax);
        const __m256i q0   = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
        const __m256i q1   = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
        const __m128i p0   = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        const __m128i p1   = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + (b << 4)),
                         _mm_max_epi8(_mm_packs_epi16(p0, p1), m127));
    }
}

} // namespace qwen4::cpu
