#include "avx2_cold3p5_q4.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace qwen4::cpu {

namespace {

constexpr int kHidden = static_cast<int>(kHiddenDim);   // 2048
constexpr int kInter  = static_cast<int>(kMoeInterDim); // 512

struct E4M3Div16Lut {
    alignas(64) float  div16[256];
    alignas(32) int8_t ones8[32];

    E4M3Div16Lut() noexcept {
        for (int b = 0; b < 256; ++b) {
            const int mag = b & 0x7F;
            if (mag == 0x7F) {
                div16[b] = 0.0f;
            } else {
                const int e = (mag >> 3) & 0xF;
                const int m = mag & 0x7;
                const float v = (e == 0)
                    ? (static_cast<float>(m) * std::ldexp(1.0f, -9))
                    : ((1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7));
                // Exact power-of-2 scale so {0, 0.25, 0.5625, 1.0} = {0, 4, 9, 16} / 16
                div16[b] = v * 0.0625f;
            }
        }
        for (int i = 0; i < 32; ++i) {
            ones8[i] = 1;
        }
    }
};

const E4M3Div16Lut& get_e4m3_div16_struct() noexcept {
    static const E4M3Div16Lut kLut;
    return kLut;
}

const float* get_e4m3_div16_lut() noexcept {
    return get_e4m3_div16_struct().div16;
}

static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Branchless Zen 3 AVX2 Q3_SYM_E4M3 dot product (M_reg in 1..4, 0 inner-loop spills).
// Zero-preserving dyadic codebook {0.0, 0.25, 0.5625, 1.0} = {0, 4, 9, 16} / 16 via vpshufb + vpsignb.
template <int MC>
static inline void dot_row_q3_mc_inline(const uint8_t* __restrict__ qlo,
                                        const uint8_t* __restrict__ qhi,
                                        const uint8_t* __restrict__ scl,
                                        const float* __restrict__ div16_lut,
                                        const float* const x_ptrs[4],
                                        int K,
                                        float tensor_scale,
                                        float out[4]) noexcept {
    const __m128i lut_even = _mm_setr_epi8(0, 4, 9, 16,  0, 4, 9, 16,  0, 4, 9, 16,  0, 4, 9, 16);
    const __m128i lut_odd  = _mm_setr_epi8(0, 0, 0,  0,  4, 4, 4,  4,  9, 9, 9,  9, 16,16,16, 16);
    const __m128i mask_0f  = _mm_set1_epi8(0x0F);
    const __m256i shuf_qhi32 = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_mask32 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128));
    const __m256i ones32 = _mm256_set1_epi8(1);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    const float* x0 = x_ptrs[0];
    const float* x1 = (MC > 1) ? x_ptrs[1] : x_ptrs[0];
    const float* x2 = (MC > 2) ? x_ptrs[2] : x_ptrs[0];
    const float* x3 = (MC > 3) ? x_ptrs[3] : x_ptrs[0];

    const int blocks = K >> 4;
    for (int b = 0; b < blocks; b += 2) {
        const __m128i q8     = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qlo + (b << 2)));
        const __m128i q_lo   = _mm_and_si128(q8, mask_0f);
        const __m128i q_hi   = _mm_and_si128(_mm_srli_epi16(q8, 4), mask_0f);
        const __m128i nibs16 = _mm_unpacklo_epi8(q_lo, q_hi);
        const __m128i w_even = _mm_shuffle_epi8(lut_even, nibs16);
        const __m128i w_odd  = _mm_shuffle_epi8(lut_odd,  nibs16);
        const __m128i mag0   = _mm_unpacklo_epi8(w_even, w_odd);
        const __m128i mag1   = _mm_unpackhi_epi8(w_even, w_odd);

        uint32_t qhi32 = 0;
        std::memcpy(&qhi32, qhi + (b << 1), 4);
        const __m256i qh32  = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qhi32)), shuf_qhi32);
        const __m256i sgn32 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, bit_mask32), bit_mask32), ones32);

        // Block b (weights [0..15])
        {
            const __m128i s16 = _mm_sign_epi8(mag0, _mm256_castsi256_si128(sgn32));
            const __m256  sc  = _mm256_broadcast_ss(&div16_lut[scl[b]]);
            const int     off = b << 4;

            const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s16)), sc);
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + off), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + off), acc3);

            const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s16, 8))), sc);
            acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + off + 8), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + off + 8), acc3);
        }

        // Block b + 1 (weights [16..31])
        {
            const __m128i s16 = _mm_sign_epi8(mag1, _mm256_extracti128_si256(sgn32, 1));
            const __m256  sc  = _mm256_broadcast_ss(&div16_lut[scl[b + 1]]);
            const int     off = (b + 1) << 4;

            const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s16)), sc);
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + off), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + off), acc3);

            const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s16, 8))), sc);
            acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + off + 8), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + off + 8), acc3);
        }
    }

    out[0] = hsum256_ps(acc0) * tensor_scale;
    if constexpr (MC > 1) out[1] = hsum256_ps(acc1) * tensor_scale;
    if constexpr (MC > 2) out[2] = hsum256_ps(acc2) * tensor_scale;
    if constexpr (MC > 3) out[3] = hsum256_ps(acc3) * tensor_scale;
}

template <int MC>
__attribute__((noinline))
void run_gate_up_rows_q3(const Q4Cold3p5ExpertSlot* __restrict__ e,
                         const float* __restrict__ div16_lut,
                         const float* const xp[4],
                         int m0,
                         int g_beg,
                         int g_end,
                         float* __restrict__ mid_act) noexcept {
    const float g_ts = e->meta_tail.tensor_scale[0];
    const float u_ts = e->meta_tail.tensor_scale[1];
    for (int r = g_beg; r < g_end; ++r) {
        float gv[4], uv[4];
        dot_row_q3_mc_inline<MC>(e->gate_qlo + static_cast<size_t>(r) * (kHidden / 4),
                                 e->gate_qhi + static_cast<size_t>(r) * (kHidden / 8),
                                 e->gate_scl + static_cast<size_t>(r) * (kHidden / 16),
                                 div16_lut, xp, kHidden, g_ts, gv);
        dot_row_q3_mc_inline<MC>(e->up_qlo + static_cast<size_t>(r) * (kHidden / 4),
                                 e->up_qhi + static_cast<size_t>(r) * (kHidden / 8),
                                 e->up_scl + static_cast<size_t>(r) * (kHidden / 16),
                                 div16_lut, xp, kHidden, u_ts, uv);
        for (int k = 0; k < MC; ++k) {
            const float sig = 1.0f / (1.0f + std::exp(-gv[k]));
            mid_act[static_cast<size_t>(m0 + k) * kInter + r] = (gv[k] * sig) * uv[k];
        }
    }
}

template <int MC>
__attribute__((noinline))
void run_down_rows_q3(const Q4Cold3p5ExpertSlot* __restrict__ e,
                      const float* __restrict__ div16_lut,
                      const float* const mp[4],
                      int m0,
                      int d_beg,
                      int d_end,
                      const float* router_weights,
                      bool accumulate,
                      float* __restrict__ y_out) noexcept {
    const float d_ts = e->meta_tail.tensor_scale[2];
    for (int r = d_beg; r < d_end; ++r) {
        float dv[4];
        dot_row_q3_mc_inline<MC>(e->down_qlo + static_cast<size_t>(r) * (kInter / 4),
                                 e->down_qhi + static_cast<size_t>(r) * (kInter / 8),
                                 e->down_scl + static_cast<size_t>(r) * (kInter / 16),
                                 div16_lut, mp, kInter, d_ts, dv);
        if (accumulate) {
            for (int k = 0; k < MC; ++k) {
                y_out[static_cast<size_t>(m0 + k) * kHidden + r] += router_weights[m0 + k] * dv[k];
            }
        } else {
            for (int k = 0; k < MC; ++k) {
                y_out[static_cast<size_t>(m0 + k) * kHidden + r] = dv[k];
            }
        }
    }
}

struct Cold3p5JobCtx {
    const Q4Cold3p5ExpertSlot* expert;
    const float* div16_lut;
    const float* x_in;
    const float* router_weights;
    float* mid_act;
    float* y_out;
    int M;
    bool accumulate;
};

void cold3p5_phase1_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Cold3p5JobCtx*>(raw_ctx);
    const int g_beg = (kInter * tid) / num_workers;
    const int g_end = (kInter * (tid + 1)) / num_workers;
    for (int m0 = 0; m0 < ctx->M; m0 += 4) {
        const int mc = std::min(4, ctx->M - m0);
        const float* xp[4] = {
            ctx->x_in + static_cast<size_t>(m0 + 0) * kHidden,
            ctx->x_in + static_cast<size_t>(m0 + (mc > 1 ? 1 : 0)) * kHidden,
            ctx->x_in + static_cast<size_t>(m0 + (mc > 2 ? 2 : 0)) * kHidden,
            ctx->x_in + static_cast<size_t>(m0 + (mc > 3 ? 3 : 0)) * kHidden
        };
        switch (mc) {
            case 1: run_gate_up_rows_q3<1>(ctx->expert, ctx->div16_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
            case 2: run_gate_up_rows_q3<2>(ctx->expert, ctx->div16_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
            case 3: run_gate_up_rows_q3<3>(ctx->expert, ctx->div16_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
            default: run_gate_up_rows_q3<4>(ctx->expert, ctx->div16_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
        }
    }
}

void cold3p5_phase2_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Cold3p5JobCtx*>(raw_ctx);
    const int d_beg = (kHidden * tid) / num_workers;
    const int d_end = (kHidden * (tid + 1)) / num_workers;
    for (int m0 = 0; m0 < ctx->M; m0 += 4) {
        const int mc = std::min(4, ctx->M - m0);
        const float* mp[4] = {
            ctx->mid_act + static_cast<size_t>(m0 + 0) * kInter,
            ctx->mid_act + static_cast<size_t>(m0 + (mc > 1 ? 1 : 0)) * kInter,
            ctx->mid_act + static_cast<size_t>(m0 + (mc > 2 ? 2 : 0)) * kInter,
            ctx->mid_act + static_cast<size_t>(m0 + (mc > 3 ? 3 : 0)) * kInter
        };
        switch (mc) {
            case 1: run_down_rows_q3<1>(ctx->expert, ctx->div16_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
            case 2: run_down_rows_q3<2>(ctx->expert, ctx->div16_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
            case 3: run_down_rows_q3<3>(ctx->expert, ctx->div16_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
            default: run_down_rows_q3<4>(ctx->expert, ctx->div16_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
        }
    }
}

// Exact 0-ULP equivalent of vhaddps(vhaddps(lo + hi)):
// Computes ((lo0+hi0) + (lo1+hi1)) + ((lo2+hi2) + (lo3+hi3)) without 2-uop vhaddps.
static inline float hsum256_ps_i8(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 s  = _mm_add_ps(lo, hi);
    const __m128 p  = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
    const __m128 r  = _mm_add_ss(p, _mm_movehl_ps(p, p));
    return _mm_cvtss_f32(r);
}

static inline void pack_act_scales_pairs(const float* __restrict__ xs,
                                         int nblk,
                                         __m256* __restrict__ out_pairs) noexcept {
    for (int b = 0; b < nblk; b += 2) {
        out_pairs[b >> 1] = _mm256_set_m128(_mm_set1_ps(xs[b + 1]), _mm_set1_ps(xs[b]));
    }
}

// ---------------------------------------------------------------------------
// Milestone 1G / Step 2: 0-ULP vpmaddubsw (Q8_0_BLK16) INT8 Activation Kernels
// - Pre-packed v_xs scale pairs (1 vmulps/token vs 5 ops in K-loop)
// - Fused 2-row K-loop for MC=1..2 (gate+up & down r,r+1); 1-row for MC=3 (0 spills)
// - Hoisted SiLU expf epilogue (0 vzeroupper / YMM reloads inside row loop)
// - Rodata LUT constants + LUT-adjacent ones8 guarantee 0 inner-loop (%rsp) spills
// ---------------------------------------------------------------------------

alignas(32) constexpr int8_t kQ3LutEven[32] = {
    0, 4, 9, 16, 0, 4, 9, 16, 0, 4, 9, 16, 0, 4, 9, 16,
    0, 4, 9, 16, 0, 4, 9, 16, 0, 4, 9, 16, 0, 4, 9, 16,
};
alignas(32) constexpr int8_t kQ3LutOdd[32] = {
    0, 0, 0, 0, 4, 4, 4, 4, 9, 9, 9, 9, 16, 16, 16, 16,
    0, 0, 0, 0, 4, 4, 4, 4, 9, 9, 9, 9, 16, 16, 16, 16,
};
alignas(32) constexpr int8_t kQ3ShufQhi[32] = {
    0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
};
alignas(32) constexpr int8_t kQ3BitMask[32] = {
    1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
};
alignas(32) constexpr int8_t kQ3Ones8[32] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
};

template <int MC>
static inline void dot_1row_q3_i8_vxs(const uint8_t* __restrict__ qlo,
                                      const uint8_t* __restrict__ qhi,
                                      const uint8_t* __restrict__ scl,
                                      const float* __restrict__ div16_lut,
                                      const int8_t* const xq[4],
                                      const __m256* const vxs[4],
                                      int K,
                                      float out[4]) noexcept {
    static_assert(MC >= 1 && MC <= 4, "vpmaddubsw Q3 kernel is specialized for MC in 1..4");
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    const int8_t* xq0  = xq[0];
    const int8_t* xq1  = (MC > 1) ? xq[1] : xq[0];
    const int8_t* xq2  = (MC > 2) ? xq[2] : xq[0];
    const int8_t* xq3  = (MC > 3) ? xq[3] : xq[0];
    const __m256* vxs0 = vxs[0];
    const __m256* vxs1 = (MC > 1) ? vxs[1] : vxs[0];
    const __m256* vxs2 = (MC > 2) ? vxs[2] : vxs[0];
    const __m256* vxs3 = (MC > 3) ? vxs[3] : vxs[0];

    const int nblk = K >> 4;
    for (int b = 0; b < nblk; b += 2) {
        uint32_t u0 = 0, u1 = 0, qh32 = 0;
        std::memcpy(&u0,   qlo + (b << 2),     4);
        std::memcpy(&u1,   qlo + (b << 2) + 4, 4);
        std::memcpy(&qh32, qhi + (b << 1),     4);

        const __m256i q        = _mm256_set_m128i(_mm_cvtsi32_si128(static_cast<int>(u1)),
                                                  _mm_cvtsi32_si128(static_cast<int>(u0)));
        const __m256i nib16    = _mm256_unpacklo_epi8(_mm256_and_si256(q, mask0f),
                                                      _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f));
        const __m256i lut_even = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3LutEven));
        const __m256i lut_odd  = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3LutOdd));
        const __m256i mag32    = _mm256_unpacklo_epi8(_mm256_shuffle_epi8(lut_even, nib16),
                                                      _mm256_shuffle_epi8(lut_odd,  nib16));
        const __m256i qs       = _mm256_broadcastd_epi32(_mm_cvtsi32_si128(static_cast<int>(qh32)));
        const __m256i rep_s    = _mm256_shuffle_epi8(qs, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3ShufQhi)));
        const __m256i bmask    = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3BitMask));
        const __m256i sgn32    = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(rep_s, bmask), bmask),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3Ones8)));

        const __m256 v_ws = _mm256_set_m128(_mm_set1_ps(div16_lut[scl[b + 1]]),
                                            _mm_set1_ps(div16_lut[scl[b]]));
        const int off  = b << 4;
        const int pidx = b >> 1;

        {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + off));
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs0[pidx]), a0);
        }
        if constexpr (MC > 1) {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + off));
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs1[pidx]), a1);
        }
        if constexpr (MC > 2) {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2 + off));
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs2[pidx]), a2);
        }
        if constexpr (MC > 3) {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq3 + off));
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs3[pidx]), a3);
        }
    }

    out[0] = hsum256_ps_i8(a0);
    if constexpr (MC > 1) out[1] = hsum256_ps_i8(a1);
    if constexpr (MC > 2) out[2] = hsum256_ps_i8(a2);
    if constexpr (MC > 3) out[3] = hsum256_ps_i8(a3);
}

template <int MC>
static inline void dot_2rows_q3_i8_vxs(const uint8_t* __restrict__ qlo0,
                                       const uint8_t* __restrict__ qhi0,
                                       const uint8_t* __restrict__ scl0,
                                       const uint8_t* __restrict__ qlo1,
                                       const uint8_t* __restrict__ qhi1,
                                       const uint8_t* __restrict__ scl1,
                                       const E4M3Div16Lut* __restrict__ lut,
                                       const int8_t* const xq[4],
                                       const __m256* const vxs[4],
                                       int K,
                                       float out0[4],
                                       float out1[4]) noexcept {
    static_assert(MC >= 1 && MC <= 2, "vpmaddubsw Q3 2-row kernel is specialized for MC in 1..2 (0 spills)");
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();

    const float*  div16_lut = lut->div16;
    const int8_t* xq0  = xq[0];
    const int8_t* xq1  = (MC > 1) ? xq[1] : xq[0];
    const __m256* vxs0 = vxs[0];
    const __m256* vxs1 = (MC > 1) ? vxs[1] : vxs[0];

    const int nblk = K >> 4;
    for (int b = 0; b < nblk; b += 2) {
        const int off  = b << 4;
        const int pidx = b >> 1;

        const __m256i lut_even = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3LutEven));
        const __m256i lut_odd  = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3LutOdd));
        const __m256i shuf_qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3ShufQhi));
        const __m256i bmask    = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3BitMask));

        {
            uint32_t u0 = 0, u1 = 0, qh32 = 0;
            std::memcpy(&u0,   qlo0 + (b << 2),     4);
            std::memcpy(&u1,   qlo0 + (b << 2) + 4, 4);
            std::memcpy(&qh32, qhi0 + (b << 1),     4);

            const __m256i q     = _mm256_set_m128i(_mm_cvtsi32_si128(static_cast<int>(u1)),
                                                   _mm_cvtsi32_si128(static_cast<int>(u0)));
            const __m256i nib16 = _mm256_unpacklo_epi8(_mm256_and_si256(q, mask0f),
                                                       _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f));
            const __m256i mag32 = _mm256_unpacklo_epi8(_mm256_shuffle_epi8(lut_even, nib16),
                                                       _mm256_shuffle_epi8(lut_odd,  nib16));
            const __m256i qs    = _mm256_broadcastd_epi32(_mm_cvtsi32_si128(static_cast<int>(qh32)));
            const __m256i rep_s = _mm256_shuffle_epi8(qs, shuf_qhi);
            const __m256i ones8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lut->ones8));
            const __m256i sgn32 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep_s, bmask), bmask), ones8);
            const __m256  v_ws  = _mm256_set_m128(_mm_set1_ps(div16_lut[scl0[b + 1]]),
                                                  _mm_set1_ps(div16_lut[scl0[b]]));

            {
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + off));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs0[pidx]), a0);
            }
            if constexpr (MC > 1) {
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + off));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs1[pidx]), a1);
            }
        }
        {
            uint32_t u0 = 0, u1 = 0, qh32 = 0;
            std::memcpy(&u0,   qlo1 + (b << 2),     4);
            std::memcpy(&u1,   qlo1 + (b << 2) + 4, 4);
            std::memcpy(&qh32, qhi1 + (b << 1),     4);

            const __m256i q     = _mm256_set_m128i(_mm_cvtsi32_si128(static_cast<int>(u1)),
                                                   _mm_cvtsi32_si128(static_cast<int>(u0)));
            const __m256i nib16 = _mm256_unpacklo_epi8(_mm256_and_si256(q, mask0f),
                                                       _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f));
            const __m256i mag32 = _mm256_unpacklo_epi8(_mm256_shuffle_epi8(lut_even, nib16),
                                                       _mm256_shuffle_epi8(lut_odd,  nib16));
            const __m256i qs    = _mm256_broadcastd_epi32(_mm_cvtsi32_si128(static_cast<int>(qh32)));
            const __m256i rep_s = _mm256_shuffle_epi8(qs, shuf_qhi);
            const __m256i ones8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lut->ones8));
            const __m256i sgn32 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep_s, bmask), bmask), ones8);
            const __m256  v_ws  = _mm256_set_m128(_mm_set1_ps(div16_lut[scl1[b + 1]]),
                                                  _mm_set1_ps(div16_lut[scl1[b]]));

            {
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + off));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
                b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs0[pidx]), b0);
            }
            if constexpr (MC > 1) {
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + off));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, _mm256_sign_epi8(xv, sgn32)), ones16);
                b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(v_ws, vxs1[pidx]), b1);
            }
        }
    }

    out0[0] = hsum256_ps_i8(a0);
    out1[0] = hsum256_ps_i8(b0);
    if constexpr (MC > 1) {
        out0[1] = hsum256_ps_i8(a1);
        out1[1] = hsum256_ps_i8(b1);
    }
}

template <int MC>
static inline void dot_row_q3_i8_mc_inline(const uint8_t* __restrict__ qlo,
                                           const uint8_t* __restrict__ qhi,
                                           const uint8_t* __restrict__ scl,
                                           const float* __restrict__ div16_lut,
                                           const int8_t* const xq[4],
                                           const float* const xs[4],
                                           int K,
                                           float tensor_scale,
                                           float out[4]) noexcept {
    static_assert(MC >= 1 && MC <= 4, "vpmaddubsw Q3 kernel is specialized for MC in 1..4");
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    const int8_t* xq0 = xq[0];
    const int8_t* xq1 = (MC > 1) ? xq[1] : xq[0];
    const int8_t* xq2 = (MC > 2) ? xq[2] : xq[0];
    const int8_t* xq3 = (MC > 3) ? xq[3] : xq[0];
    const float*  xs0 = xs[0];
    const float*  xs1 = (MC > 1) ? xs[1] : xs[0];
    const float*  xs2 = (MC > 2) ? xs[2] : xs[0];
    const float*  xs3 = (MC > 3) ? xs[3] : xs[0];

    const int nblk = K >> 4;
    for (int b = 0; b < nblk; b += 2) {
        uint32_t u0 = 0, u1 = 0, qh32 = 0;
        std::memcpy(&u0,   qlo + (b << 2),     4);
        std::memcpy(&u1,   qlo + (b << 2) + 4, 4);
        std::memcpy(&qh32, qhi + (b << 1),     4);

        const __m256i q        = _mm256_set_m128i(_mm_cvtsi32_si128(static_cast<int>(u1)),
                                                  _mm_cvtsi32_si128(static_cast<int>(u0)));
        const __m256i nib16    = _mm256_unpacklo_epi8(_mm256_and_si256(q, mask0f),
                                                      _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f));
        const __m256i lut_even = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3LutEven));
        const __m256i lut_odd  = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3LutOdd));
        const __m256i mag32    = _mm256_unpacklo_epi8(_mm256_shuffle_epi8(lut_even, nib16),
                                                      _mm256_shuffle_epi8(lut_odd,  nib16));
        const __m256i qs       = _mm256_broadcastd_epi32(_mm_cvtsi32_si128(static_cast<int>(qh32)));
        const __m256i rep_s    = _mm256_shuffle_epi8(qs, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3ShufQhi)));
        const __m256i bmask    = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3BitMask));
        const __m256i sgn32    = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(rep_s, bmask), bmask),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ3Ones8)));

        const float ws0 = div16_lut[scl[b]];
        const float ws1 = div16_lut[scl[b + 1]];
        const int   off = b << 4;

        {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + off));
            const __m256i xsv = _mm256_sign_epi8(xv, sgn32);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, xsv), ones16);
            const __m256  vs  = _mm256_set_m128(_mm_set1_ps(ws1 * xs0[b + 1]), _mm_set1_ps(ws0 * xs0[b]));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vs, a0);
        }
        if constexpr (MC > 1) {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + off));
            const __m256i xsv = _mm256_sign_epi8(xv, sgn32);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, xsv), ones16);
            const __m256  vs  = _mm256_set_m128(_mm_set1_ps(ws1 * xs1[b + 1]), _mm_set1_ps(ws0 * xs1[b]));
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vs, a1);
        }
        if constexpr (MC > 2) {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2 + off));
            const __m256i xsv = _mm256_sign_epi8(xv, sgn32);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, xsv), ones16);
            const __m256  vs  = _mm256_set_m128(_mm_set1_ps(ws1 * xs2[b + 1]), _mm_set1_ps(ws0 * xs2[b]));
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vs, a2);
        }
        if constexpr (MC > 3) {
            const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq3 + off));
            const __m256i xsv = _mm256_sign_epi8(xv, sgn32);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag32, xsv), ones16);
            const __m256  vs  = _mm256_set_m128(_mm_set1_ps(ws1 * xs3[b + 1]), _mm_set1_ps(ws0 * xs3[b]));
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vs, a3);
        }
    }

    out[0] = hsum256_ps_i8(a0) * tensor_scale;
    if constexpr (MC > 1) out[1] = hsum256_ps_i8(a1) * tensor_scale;
    if constexpr (MC > 2) out[2] = hsum256_ps_i8(a2) * tensor_scale;
    if constexpr (MC > 3) out[3] = hsum256_ps_i8(a3) * tensor_scale;
}

struct Cold3p5I8JobCtx {
    const Q4Cold3p5ExpertSlot* expert;
    const E4M3Div16Lut*        lut;
    const int8_t*              x_q[4];
    const float*               x_s[4];
    Q8ActInterScratch*         scratch;
    float*                     y_out;
    int                        M;
};

template <int MC>
__attribute__((noinline))
void run_gate_up_rows_q3_i8(const Cold3p5I8JobCtx* __restrict__ ctx,
                            int g_beg,
                            int g_end) noexcept {
    const Q4Cold3p5ExpertSlot* e = ctx->expert;

    alignas(32) __m256 vxs_buf[MC][kHidden / 32];
    const __m256* vxs[4] = {vxs_buf[0], vxs_buf[0], vxs_buf[0], vxs_buf[0]};
    for (int k = 0; k < MC; ++k) {
        pack_act_scales_pairs(ctx->x_s[k], kHidden / 16, vxs_buf[k]);
        vxs[k] = vxs_buf[k];
    }

    constexpr int kChunk = 128;
    alignas(64) float uv_buf[MC][kChunk];
    for (int rb = g_beg; rb < g_end; rb += kChunk) {
        const int re = std::min(g_end, rb + kChunk);
        const int n  = re - rb;
        for (int i = 0; i < n; ++i) {
            const int r = rb + i;
            float gv[4], uv[4];
            if constexpr (MC <= 2) {
                dot_2rows_q3_i8_vxs<MC>(
                    e->gate_qlo + static_cast<size_t>(r) * (kHidden / 4),
                    e->gate_qhi + static_cast<size_t>(r) * (kHidden / 8),
                    e->gate_scl + static_cast<size_t>(r) * (kHidden / 16),
                    e->up_qlo   + static_cast<size_t>(r) * (kHidden / 4),
                    e->up_qhi   + static_cast<size_t>(r) * (kHidden / 8),
                    e->up_scl   + static_cast<size_t>(r) * (kHidden / 16),
                    ctx->lut, ctx->x_q, vxs, kHidden, gv, uv);
            } else {
                dot_1row_q3_i8_vxs<MC>(
                    e->gate_qlo + static_cast<size_t>(r) * (kHidden / 4),
                    e->gate_qhi + static_cast<size_t>(r) * (kHidden / 8),
                    e->gate_scl + static_cast<size_t>(r) * (kHidden / 16),
                    ctx->lut->div16, ctx->x_q, vxs, kHidden, gv);
                dot_1row_q3_i8_vxs<MC>(
                    e->up_qlo   + static_cast<size_t>(r) * (kHidden / 4),
                    e->up_qhi   + static_cast<size_t>(r) * (kHidden / 8),
                    e->up_scl   + static_cast<size_t>(r) * (kHidden / 16),
                    ctx->lut->div16, ctx->x_q, vxs, kHidden, uv);
            }
            for (int k = 0; k < MC; ++k) {
                ctx->scratch->mid_f32[k][r] = gv[k];
                uv_buf[k][i]                = uv[k];
            }
        }
        const float g_ts = e->meta_tail.tensor_scale[0];
        const float u_ts = e->meta_tail.tensor_scale[1];
        for (int k = 0; k < MC; ++k) {
            float* __restrict__ mf = &ctx->scratch->mid_f32[k][rb];
            for (int i = 0; i < n; ++i) {
                const float g   = mf[i] * g_ts;
                const float u   = uv_buf[k][i] * u_ts;
                const float sig = 1.0f / (1.0f + std::exp(-g));
                mf[i]           = (g * sig) * u;
            }
        }
    }
    for (int k = 0; k < MC; ++k) {
        quantize_act_q8_blk16(&ctx->scratch->mid_f32[k][g_beg],
                              g_end - g_beg,
                              &ctx->scratch->mid_q[k][g_beg],
                              &ctx->scratch->mid_s[k][g_beg / kActQ8BlkSize]);
    }
}

template <int MC>
__attribute__((noinline))
void run_down_rows_q3_i8(const Cold3p5I8JobCtx* __restrict__ ctx,
                         int d_beg,
                         int d_end) noexcept {
    const Q4Cold3p5ExpertSlot* e = ctx->expert;
    const int8_t* mq[4] = {
        ctx->scratch->mid_q[0],
        ctx->scratch->mid_q[MC > 1 ? 1 : 0],
        ctx->scratch->mid_q[MC > 2 ? 2 : 0],
        ctx->scratch->mid_q[MC > 3 ? 3 : 0],
    };
    alignas(32) __m256 vms_buf[MC][kInter / 32];
    const __m256* vms[4] = {vms_buf[0], vms_buf[0], vms_buf[0], vms_buf[0]};
    for (int k = 0; k < MC; ++k) {
        pack_act_scales_pairs(ctx->scratch->mid_s[k], kInter / 16, vms_buf[k]);
        vms[k] = vms_buf[k];
    }

    if constexpr (MC <= 2) {
        // d_beg and d_end are 16-row aligned via row_range_blk16 -> always even (0 odd tail).
        for (int r = d_beg; r + 1 < d_end; r += 2) {
            float dv0[4], dv1[4];
            dot_2rows_q3_i8_vxs<MC>(
                e->down_qlo + static_cast<size_t>(r) * (kInter / 4),
                e->down_qhi + static_cast<size_t>(r) * (kInter / 8),
                e->down_scl + static_cast<size_t>(r) * (kInter / 16),
                e->down_qlo + static_cast<size_t>(r + 1) * (kInter / 4),
                e->down_qhi + static_cast<size_t>(r + 1) * (kInter / 8),
                e->down_scl + static_cast<size_t>(r + 1) * (kInter / 16),
                ctx->lut, mq, vms, kInter, dv0, dv1);
            const float d_ts = e->meta_tail.tensor_scale[2];
            for (int k = 0; k < MC; ++k) {
                ctx->y_out[static_cast<size_t>(k) * kHidden + r]     = dv0[k] * d_ts;
                ctx->y_out[static_cast<size_t>(k) * kHidden + r + 1] = dv1[k] * d_ts;
            }
        }
    } else {
        for (int r = d_beg; r < d_end; ++r) {
            float dv[4];
            dot_1row_q3_i8_vxs<MC>(
                e->down_qlo + static_cast<size_t>(r) * (kInter / 4),
                e->down_qhi + static_cast<size_t>(r) * (kInter / 8),
                e->down_scl + static_cast<size_t>(r) * (kInter / 16),
                ctx->lut->div16, mq, vms, kInter, dv);
            const float d_ts = e->meta_tail.tensor_scale[2];
            for (int k = 0; k < MC; ++k) {
                ctx->y_out[static_cast<size_t>(k) * kHidden + r] = dv[k] * d_ts;
            }
        }
    }
}

void cold3p5_i8_phase1_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Cold3p5I8JobCtx*>(raw_ctx);
    int g_beg = 0, g_end = 0;
    row_range_blk16(kInter, tid, num_workers, g_beg, g_end);
    switch (ctx->M) {
        case 1: run_gate_up_rows_q3_i8<1>(ctx, g_beg, g_end); break;
        case 2: run_gate_up_rows_q3_i8<2>(ctx, g_beg, g_end); break;
        case 3: run_gate_up_rows_q3_i8<3>(ctx, g_beg, g_end); break;
        default: run_gate_up_rows_q3_i8<4>(ctx, g_beg, g_end); break;
    }
}

void cold3p5_i8_phase2_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Cold3p5I8JobCtx*>(raw_ctx);
    int d_beg = 0, d_end = 0;
    row_range_blk16(kHidden, tid, num_workers, d_beg, d_end);
    switch (ctx->M) {
        case 1: run_down_rows_q3_i8<1>(ctx, d_beg, d_end); break;
        case 2: run_down_rows_q3_i8<2>(ctx, d_beg, d_end); break;
        case 3: run_down_rows_q3_i8<3>(ctx, d_beg, d_end); break;
        default: run_down_rows_q3_i8<4>(ctx, d_beg, d_end); break;
    }
}

} // namespace

void avx2_cold3p5_gemv_rows(const uint8_t* qlo,
                            const uint8_t* qhi,
                            const uint8_t* scl,
                            float tensor_scale,
                            const float* x_in,
                            int M,
                            int N,
                            int K,
                            float* y_out) noexcept {
    const float* div16_lut = get_e4m3_div16_lut();
    const size_t qlo_stride = static_cast<size_t>(K / 4);
    const size_t qhi_stride = static_cast<size_t>(K / 8);
    const size_t scl_stride = static_cast<size_t>(K / 16);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        const float* xp[4] = {
            x_in + static_cast<size_t>(m0 + 0) * K,
            x_in + static_cast<size_t>(m0 + (mc > 1 ? 1 : 0)) * K,
            x_in + static_cast<size_t>(m0 + (mc > 2 ? 2 : 0)) * K,
            x_in + static_cast<size_t>(m0 + (mc > 3 ? 3 : 0)) * K
        };
        for (int r = 0; r < N; ++r) {
            float out[4];
            const uint8_t* r_qlo = qlo + static_cast<size_t>(r) * qlo_stride;
            const uint8_t* r_qhi = qhi + static_cast<size_t>(r) * qhi_stride;
            const uint8_t* r_scl = scl + static_cast<size_t>(r) * scl_stride;
            switch (mc) {
                case 1: dot_row_q3_mc_inline<1>(r_qlo, r_qhi, r_scl, div16_lut, xp, K, tensor_scale, out); break;
                case 2: dot_row_q3_mc_inline<2>(r_qlo, r_qhi, r_scl, div16_lut, xp, K, tensor_scale, out); break;
                case 3: dot_row_q3_mc_inline<3>(r_qlo, r_qhi, r_scl, div16_lut, xp, K, tensor_scale, out); break;
                default: dot_row_q3_mc_inline<4>(r_qlo, r_qhi, r_scl, div16_lut, xp, K, tensor_scale, out); break;
            }
            for (int k = 0; k < mc; ++k) {
                y_out[static_cast<size_t>(m0 + k) * N + r] = out[k];
            }
        }
    }
}

void avx2_cold3p5_expert_swiglu_st(const Q4Cold3p5ExpertSlot& expert,
                                   const float* x_in,
                                   int M,
                                   float* y_out) noexcept {
    alignas(64) float local_mid[4 * kInter];
    Cold3p5JobCtx ctx{&expert, get_e4m3_div16_lut(), x_in, nullptr, local_mid, y_out, M, false};
    cold3p5_phase1_worker(0, 1, &ctx);
    cold3p5_phase2_worker(0, 1, &ctx);
}

void avx2_cold3p5_expert_swiglu(WorkerPool& pool,
                                const Q4Cold3p5ExpertSlot& expert,
                                const float* x_in,
                                int M,
                                float* mid_act_scratch,
                                float* y_out,
                                bool caller_participates) noexcept {
    alignas(64) float fallback_mid[4 * kInter];
    float* mid = (mid_act_scratch != nullptr) ? mid_act_scratch : fallback_mid;
    Cold3p5JobCtx ctx{&expert, get_e4m3_div16_lut(), x_in, nullptr, mid, y_out, M, false};
    pool.run_two_phase(&cold3p5_phase1_worker, &cold3p5_phase2_worker, &ctx, caller_participates);
}

void avx2_cold3p5_expert_swiglu_accum(WorkerPool& pool,
                                      const Q4Cold3p5ExpertSlot& expert,
                                      const float* x_in,
                                      const float* router_weights,
                                      int M,
                                      float* mid_act_scratch,
                                      float* y_accum,
                                      bool caller_participates) noexcept {
    alignas(64) float fallback_mid[4 * kInter];
    float* mid = (mid_act_scratch != nullptr) ? mid_act_scratch : fallback_mid;
    Cold3p5JobCtx ctx{&expert, get_e4m3_div16_lut(), x_in, router_weights, mid, y_accum, M, true};
    pool.run_two_phase(&cold3p5_phase1_worker, &cold3p5_phase2_worker, &ctx, caller_participates);
}

void avx2_cold3p5_gemv_rows_i8(const uint8_t* qlo,
                               const uint8_t* qhi,
                               const uint8_t* scl,
                               float tensor_scale,
                               const int8_t* x_q,
                               const float* x_s,
                               int M,
                               int N,
                               int K,
                               float* y_out) noexcept {
    const float* div16_lut  = get_e4m3_div16_lut();
    const size_t qlo_stride = static_cast<size_t>(K / 4);
    const size_t qhi_stride = static_cast<size_t>(K / 8);
    const size_t scl_stride = static_cast<size_t>(K / 16);
    const int    nblk       = K / 16;

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        const int8_t* xq[4] = {
            x_q + static_cast<size_t>(m0 + 0) * K,
            x_q + static_cast<size_t>(m0 + (mc > 1 ? 1 : 0)) * K,
            x_q + static_cast<size_t>(m0 + (mc > 2 ? 2 : 0)) * K,
            x_q + static_cast<size_t>(m0 + (mc > 3 ? 3 : 0)) * K,
        };
        const float* xs[4] = {
            x_s + static_cast<size_t>(m0 + 0) * nblk,
            x_s + static_cast<size_t>(m0 + (mc > 1 ? 1 : 0)) * nblk,
            x_s + static_cast<size_t>(m0 + (mc > 2 ? 2 : 0)) * nblk,
            x_s + static_cast<size_t>(m0 + (mc > 3 ? 3 : 0)) * nblk,
        };
        for (int r = 0; r < N; ++r) {
            float out[4];
            const uint8_t* r_qlo = qlo + static_cast<size_t>(r) * qlo_stride;
            const uint8_t* r_qhi = qhi + static_cast<size_t>(r) * qhi_stride;
            const uint8_t* r_scl = scl + static_cast<size_t>(r) * scl_stride;
            switch (mc) {
                case 1: dot_row_q3_i8_mc_inline<1>(r_qlo, r_qhi, r_scl, div16_lut, xq, xs, K, tensor_scale, out); break;
                case 2: dot_row_q3_i8_mc_inline<2>(r_qlo, r_qhi, r_scl, div16_lut, xq, xs, K, tensor_scale, out); break;
                case 3: dot_row_q3_i8_mc_inline<3>(r_qlo, r_qhi, r_scl, div16_lut, xq, xs, K, tensor_scale, out); break;
                default: dot_row_q3_i8_mc_inline<4>(r_qlo, r_qhi, r_scl, div16_lut, xq, xs, K, tensor_scale, out); break;
            }
            for (int k = 0; k < mc; ++k) {
                y_out[static_cast<size_t>(m0 + k) * N + r] = out[k];
            }
        }
    }
}

void avx2_cold3p5_expert_swiglu_i8_st(const Q4Cold3p5ExpertSlot& expert,
                                      const float* x_in_f32,
                                      const int8_t* const x_q_ptrs[4],
                                      const float* const x_s_ptrs[4],
                                      int M,
                                      float* y_out) noexcept {
    if (M <= 0) return;
    if (M > 4) {
        avx2_cold3p5_expert_swiglu_st(expert, x_in_f32, M, y_out);
        return;
    }
    Q8ActInterScratch local_scratch;
    Cold3p5I8JobCtx ctx{};
    ctx.expert  = &expert;
    ctx.lut     = &get_e4m3_div16_struct();
    for (int i = 0; i < 4; ++i) {
        ctx.x_q[i] = x_q_ptrs[i < M ? i : 0];
        ctx.x_s[i] = x_s_ptrs[i < M ? i : 0];
    }
    ctx.scratch = &local_scratch;
    ctx.y_out   = y_out;
    ctx.M       = M;
    cold3p5_i8_phase1_worker(0, 1, &ctx);
    cold3p5_i8_phase2_worker(0, 1, &ctx);
}

namespace {
__attribute__((noinline))
void avx2_cold3p5_expert_swiglu_i8_with_fallback(WorkerPool& pool,
                                                 const Q4Cold3p5ExpertSlot& expert,
                                                 const int8_t* const x_q_ptrs[4],
                                                 const float* const x_s_ptrs[4],
                                                 int M,
                                                 float* y_out,
                                                 bool caller_participates) noexcept {
    Q8ActInterScratch fallback_scratch;
    Cold3p5I8JobCtx ctx{};
    ctx.expert  = &expert;
    ctx.lut     = &get_e4m3_div16_struct();
    for (int i = 0; i < 4; ++i) {
        ctx.x_q[i] = x_q_ptrs[i < M ? i : 0];
        ctx.x_s[i] = x_s_ptrs[i < M ? i : 0];
    }
    ctx.scratch = &fallback_scratch;
    ctx.y_out   = y_out;
    ctx.M       = M;
    pool.run_two_phase(&cold3p5_i8_phase1_worker, &cold3p5_i8_phase2_worker, &ctx, caller_participates);
}
} // namespace

void avx2_cold3p5_expert_swiglu_i8(WorkerPool& pool,
                                   const Q4Cold3p5ExpertSlot& expert,
                                   const float* x_in_f32,
                                   const int8_t* const x_q_ptrs[4],
                                   const float* const x_s_ptrs[4],
                                   int M,
                                   Q8ActInterScratch* scratch,
                                   float* y_out,
                                   bool caller_participates) noexcept {
    if (M <= 0) return;
    if (M > 4) {
        avx2_cold3p5_expert_swiglu(pool, expert, x_in_f32, M,
                                   (scratch != nullptr) ? &scratch->mid_f32[0][0] : nullptr,
                                   y_out, caller_participates);
        return;
    }
    if (scratch == nullptr) {
        avx2_cold3p5_expert_swiglu_i8_with_fallback(pool, expert, x_q_ptrs, x_s_ptrs, M, y_out, caller_participates);
        return;
    }
    Cold3p5I8JobCtx ctx{};
    ctx.expert  = &expert;
    ctx.lut     = &get_e4m3_div16_struct();
    for (int i = 0; i < 4; ++i) {
        ctx.x_q[i] = x_q_ptrs[i < M ? i : 0];
        ctx.x_s[i] = x_s_ptrs[i < M ? i : 0];
    }
    ctx.scratch = scratch;
    ctx.y_out   = y_out;
    ctx.M       = M;
    pool.run_two_phase(&cold3p5_i8_phase1_worker, &cold3p5_i8_phase2_worker, &ctx, caller_participates);
}

} // namespace qwen4::cpu
