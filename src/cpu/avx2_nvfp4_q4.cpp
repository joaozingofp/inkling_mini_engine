#include "avx2_nvfp4_q4.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace qwen4::cpu {

namespace {

constexpr int kHidden = static_cast<int>(kHiddenDim);   // 2048
constexpr int kInter  = static_cast<int>(kMoeInterDim); // 512

struct E4M3Luts {
    alignas(64) float unsigned_lut[256];
    alignas(64) float half_lut[256];

    E4M3Luts() noexcept {
        for (int b = 0; b < 256; ++b) {
            const int mag = b & 0x7F;
            if (mag == 0x7F) {
                unsigned_lut[b] = 0.0f;
                half_lut[b]     = 0.0f;
            } else {
                const int e = (mag >> 3) & 0xF;
                const int m = mag & 0x7;
                const float v = (e == 0)
                    ? (static_cast<float>(m) * std::ldexp(1.0f, -9))
                    : ((1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7));
                unsigned_lut[b] = v;
                half_lut[b]     = v * 0.5f;
            }
        }
    }
};

const E4M3Luts& get_e4m3_luts() noexcept {
    static const E4M3Luts kLuts;
    return kLuts;
}

static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Branchless Zen 3 AVX2 block-16 NVFP4 dot product (M_reg in 1..4, 0 inner-loop spills).
// Uses 2x e2m1 signed int8 LUT via vpshufb + 1 KiB normal-FP32 half-scale LUT (0x7F/0xFF -> 0.0f).
template <int MC>
static inline void dot_row_nvfp4_mc_inline(const uint8_t* __restrict__ nib,
                                           const uint8_t* __restrict__ scl,
                                           const float* __restrict__ half_lut,
                                           const float* const x_ptrs[4],
                                           int K,
                                           float tensor_scale,
                                           float out[4]) noexcept {
    const __m128i lut_2x_e2m1 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    const float* x0 = x_ptrs[0];
    const float* x1 = (MC > 1) ? x_ptrs[1] : x_ptrs[0];
    const float* x2 = (MC > 2) ? x_ptrs[2] : x_ptrs[0];
    const float* x3 = (MC > 3) ? x_ptrs[3] : x_ptrs[0];

    const int blocks = K >> 4;
    for (int b = 0; b < blocks; ++b) {
        const __m128i raw8   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib + (b << 3)));
        const __m128i lo_n   = _mm_and_si128(raw8, mask_0f);
        const __m128i hi_n   = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f);
        const __m128i sh_lo  = _mm_shuffle_epi8(lut_2x_e2m1, lo_n);
        const __m128i sh_hi  = _mm_shuffle_epi8(lut_2x_e2m1, hi_n);
        const __m128i pack16 = _mm_unpacklo_epi8(sh_lo, sh_hi);

        const __m256 sc  = _mm256_broadcast_ss(&half_lut[scl[b]]);
        const int    off = b << 4;

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(pack16)), sc);
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off), acc0);
        if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off), acc1);
        if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + off), acc2);
        if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + off), acc3);

        const __m256 w1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(pack16, 8))), sc);
        acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), acc0);
        if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), acc1);
        if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + off + 8), acc2);
        if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + off + 8), acc3);
    }

    out[0] = hsum256_ps(acc0) * tensor_scale;
    if constexpr (MC > 1) out[1] = hsum256_ps(acc1) * tensor_scale;
    if constexpr (MC > 2) out[2] = hsum256_ps(acc2) * tensor_scale;
    if constexpr (MC > 3) out[3] = hsum256_ps(acc3) * tensor_scale;
}

template <int MC>
__attribute__((noinline))
void run_gate_up_rows_nvfp4(const Q4Nvfp4ExpertSlot* __restrict__ e,
                            const float* __restrict__ half_lut,
                            const float* const xp[4],
                            int m0,
                            int g_beg,
                            int g_end,
                            float* __restrict__ mid_act) noexcept {
    const float g_ts = e->meta_tail.tensor_scale[0];
    const float u_ts = e->meta_tail.tensor_scale[1];
    for (int r = g_beg; r < g_end; ++r) {
        float gv[4], uv[4];
        dot_row_nvfp4_mc_inline<MC>(e->gate_nib + static_cast<size_t>(r) * (kHidden / 2),
                                    e->gate_scl + static_cast<size_t>(r) * (kHidden / 16),
                                    half_lut, xp, kHidden, g_ts, gv);
        dot_row_nvfp4_mc_inline<MC>(e->up_nib + static_cast<size_t>(r) * (kHidden / 2),
                                    e->up_scl + static_cast<size_t>(r) * (kHidden / 16),
                                    half_lut, xp, kHidden, u_ts, uv);
        for (int k = 0; k < MC; ++k) {
            const float sig = 1.0f / (1.0f + std::exp(-gv[k]));
            mid_act[static_cast<size_t>(m0 + k) * kInter + r] = (gv[k] * sig) * uv[k];
        }
    }
}

template <int MC>
__attribute__((noinline))
void run_down_rows_nvfp4(const Q4Nvfp4ExpertSlot* __restrict__ e,
                         const float* __restrict__ half_lut,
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
        dot_row_nvfp4_mc_inline<MC>(e->down_nib + static_cast<size_t>(r) * (kInter / 2),
                                    e->down_scl + static_cast<size_t>(r) * (kInter / 16),
                                    half_lut, mp, kInter, d_ts, dv);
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

struct Nvfp4JobCtx {
    const Q4Nvfp4ExpertSlot* expert;
    const float* half_lut;
    const float* x_in;
    const float* router_weights;
    float* mid_act;
    float* y_out;
    int M;
    bool accumulate;
};

void nvfp4_phase1_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Nvfp4JobCtx*>(raw_ctx);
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
            case 1: run_gate_up_rows_nvfp4<1>(ctx->expert, ctx->half_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
            case 2: run_gate_up_rows_nvfp4<2>(ctx->expert, ctx->half_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
            case 3: run_gate_up_rows_nvfp4<3>(ctx->expert, ctx->half_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
            default: run_gate_up_rows_nvfp4<4>(ctx->expert, ctx->half_lut, xp, m0, g_beg, g_end, ctx->mid_act); break;
        }
    }
}

void nvfp4_phase2_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Nvfp4JobCtx*>(raw_ctx);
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
            case 1: run_down_rows_nvfp4<1>(ctx->expert, ctx->half_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
            case 2: run_down_rows_nvfp4<2>(ctx->expert, ctx->half_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
            case 3: run_down_rows_nvfp4<3>(ctx->expert, ctx->half_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
            default: run_down_rows_nvfp4<4>(ctx->expert, ctx->half_lut, mp, m0, d_beg, d_end, ctx->router_weights, ctx->accumulate, ctx->y_out); break;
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
// - Fused 2-row K-loop (gate+up for MC=1..2; down r,r+1 for MC=1..3)
// - Hoisted SiLU expf epilogue (0 vzeroupper / YMM reloads inside row loop)
// - Verified 0 inner-loop (%rsp) spills & strict memcmp == 0 vs M1G baseline
// ---------------------------------------------------------------------------

template <int MC>
static inline void dot_1row_nvfp4_i8_vxs(const uint8_t* __restrict__ nib,
                                         const uint8_t* __restrict__ scl,
                                         const float* __restrict__ half_lut,
                                         const int8_t* const xq[4],
                                         const __m256* const vxs[4],
                                         int K,
                                         float out[4]) noexcept {
    static_assert(MC >= 1 && MC <= 4, "vpmaddubsw NVFP4 kernel is specialized for MC in 1..4");
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lmag   = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12);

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
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib + (b << 3)));
        const __m256i q     = _mm256_permute4x64_epi64(_mm256_castsi128_si256(raw16), 0x50);
        const __m256i nib32 = _mm256_unpacklo_epi8(_mm256_and_si256(q, mask0f),
                                                   _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f));
        const __m256i mag32 = _mm256_shuffle_epi8(lmag, nib32);
        const __m256i sgn32 = _mm256_slli_epi16(nib32, 4);
        const __m256  v_ws  = _mm256_set_m128(_mm_set1_ps(half_lut[scl[b + 1]]),
                                              _mm_set1_ps(half_lut[scl[b]]));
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
static inline void dot_2rows_nvfp4_i8_vxs(const uint8_t* __restrict__ nib0,
                                          const uint8_t* __restrict__ scl0,
                                          const uint8_t* __restrict__ nib1,
                                          const uint8_t* __restrict__ scl1,
                                          const float* __restrict__ half_lut,
                                          const int8_t* const xq[4],
                                          const __m256* const vxs[4],
                                          int K,
                                          float out0[4],
                                          float out1[4]) noexcept {
    static_assert(MC >= 1 && MC <= 3, "vpmaddubsw NVFP4 2-row kernel is specialized for MC in 1..3");
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lmag   = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12);

    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();

    const int8_t* xq0  = xq[0];
    const int8_t* xq1  = (MC > 1) ? xq[1] : xq[0];
    const int8_t* xq2  = (MC > 2) ? xq[2] : xq[0];
    const __m256* vxs0 = vxs[0];
    const __m256* vxs1 = (MC > 1) ? vxs[1] : vxs[0];
    const __m256* vxs2 = (MC > 2) ? vxs[2] : vxs[0];

    const int nblk = K >> 4;
    for (int b = 0; b < nblk; b += 2) {
        const int off  = b << 4;
        const int pidx = b >> 1;

        if constexpr (MC <= 2) {
            const __m128i r0_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib0 + (b << 3)));
            const __m256i r0_q   = _mm256_permute4x64_epi64(_mm256_castsi128_si256(r0_raw), 0x50);
            const __m256i r0_nib = _mm256_unpacklo_epi8(_mm256_and_si256(r0_q, mask0f),
                                                        _mm256_and_si256(_mm256_srli_epi16(r0_q, 4), mask0f));
            const __m256i r0_mag = _mm256_shuffle_epi8(lmag, r0_nib);
            const __m256i r0_sgn = _mm256_slli_epi16(r0_nib, 4);
            const __m256  r0_ws  = _mm256_set_m128(_mm_set1_ps(half_lut[scl0[b + 1]]),
                                                   _mm_set1_ps(half_lut[scl0[b]]));

            const __m128i r1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib1 + (b << 3)));
            const __m256i r1_q   = _mm256_permute4x64_epi64(_mm256_castsi128_si256(r1_raw), 0x50);
            const __m256i r1_nib = _mm256_unpacklo_epi8(_mm256_and_si256(r1_q, mask0f),
                                                        _mm256_and_si256(_mm256_srli_epi16(r1_q, 4), mask0f));
            const __m256i r1_mag = _mm256_shuffle_epi8(lmag, r1_nib);
            const __m256i r1_sgn = _mm256_slli_epi16(r1_nib, 4);
            const __m256  r1_ws  = _mm256_set_m128(_mm_set1_ps(half_lut[scl1[b + 1]]),
                                                   _mm_set1_ps(half_lut[scl1[b]]));

            {
                const __m256i xv    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + off));
                const __m256  vxs_t = vxs0[pidx];
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(r0_mag, _mm256_sign_epi8(xv, r0_sgn)), ones16);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(r0_ws, vxs_t), a0);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(r1_mag, _mm256_sign_epi8(xv, r1_sgn)), ones16);
                b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(r1_ws, vxs_t), b0);
            }
            if constexpr (MC > 1) {
                const __m256i xv    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + off));
                const __m256  vxs_t = vxs1[pidx];
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(r0_mag, _mm256_sign_epi8(xv, r0_sgn)), ones16);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(r0_ws, vxs_t), a1);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(r1_mag, _mm256_sign_epi8(xv, r1_sgn)), ones16);
                b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(r1_ws, vxs_t), b1);
            }
        } else {
            {
                const __m128i r0_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib0 + (b << 3)));
                const __m256i r0_q   = _mm256_permute4x64_epi64(_mm256_castsi128_si256(r0_raw), 0x50);
                const __m256i r0_nib = _mm256_unpacklo_epi8(_mm256_and_si256(r0_q, mask0f),
                                                            _mm256_and_si256(_mm256_srli_epi16(r0_q, 4), mask0f));
                const __m256i r0_mag = _mm256_shuffle_epi8(lmag, r0_nib);
                const __m256i r0_sgn = _mm256_slli_epi16(r0_nib, 4);
                const __m256  r0_ws  = _mm256_set_m128(_mm_set1_ps(half_lut[scl0[b + 1]]),
                                                       _mm_set1_ps(half_lut[scl0[b]]));
                {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + off));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(r0_mag, _mm256_sign_epi8(xv, r0_sgn)), ones16);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(r0_ws, vxs0[pidx]), a0);
                }
                {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + off));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(r0_mag, _mm256_sign_epi8(xv, r0_sgn)), ones16);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(r0_ws, vxs1[pidx]), a1);
                }
                {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2 + off));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(r0_mag, _mm256_sign_epi8(xv, r0_sgn)), ones16);
                    a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(r0_ws, vxs2[pidx]), a2);
                }
            }
            {
                const __m128i r1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib1 + (b << 3)));
                const __m256i r1_q   = _mm256_permute4x64_epi64(_mm256_castsi128_si256(r1_raw), 0x50);
                const __m256i r1_nib = _mm256_unpacklo_epi8(_mm256_and_si256(r1_q, mask0f),
                                                            _mm256_and_si256(_mm256_srli_epi16(r1_q, 4), mask0f));
                const __m256i r1_mag = _mm256_shuffle_epi8(lmag, r1_nib);
                const __m256i r1_sgn = _mm256_slli_epi16(r1_nib, 4);
                const __m256  r1_ws  = _mm256_set_m128(_mm_set1_ps(half_lut[scl1[b + 1]]),
                                                       _mm_set1_ps(half_lut[scl1[b]]));
                {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + off));
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(r1_mag, _mm256_sign_epi8(xv, r1_sgn)), ones16);
                    b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(r1_ws, vxs0[pidx]), b0);
                }
                {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + off));
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(r1_mag, _mm256_sign_epi8(xv, r1_sgn)), ones16);
                    b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(r1_ws, vxs1[pidx]), b1);
                }
                {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2 + off));
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(r1_mag, _mm256_sign_epi8(xv, r1_sgn)), ones16);
                    b2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(r1_ws, vxs2[pidx]), b2);
                }
            }
        }
    }

    out0[0] = hsum256_ps_i8(a0);
    out1[0] = hsum256_ps_i8(b0);
    if constexpr (MC > 1) {
        out0[1] = hsum256_ps_i8(a1);
        out1[1] = hsum256_ps_i8(b1);
    }
    if constexpr (MC > 2) {
        out0[2] = hsum256_ps_i8(a2);
        out1[2] = hsum256_ps_i8(b2);
    }
}

template <int MC>
static inline void dot_row_nvfp4_i8_mc_inline(const uint8_t* __restrict__ nib,
                                              const uint8_t* __restrict__ scl,
                                              const float* __restrict__ half_lut,
                                              const int8_t* const xq[4],
                                              const float* const xs[4],
                                              int K,
                                              float tensor_scale,
                                              float out[4]) noexcept {
    static_assert(MC >= 1 && MC <= 4, "vpmaddubsw NVFP4 kernel is specialized for MC in 1..4");
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lmag   = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12);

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
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib + (b << 3)));
        const __m256i q     = _mm256_permute4x64_epi64(_mm256_castsi128_si256(raw16), 0x50);
        const __m256i lo    = _mm256_and_si256(q, mask0f);
        const __m256i hi    = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f);
        const __m256i nib32 = _mm256_unpacklo_epi8(lo, hi);
        const __m256i mag32 = _mm256_shuffle_epi8(lmag, nib32);
        const __m256i sgn32 = _mm256_slli_epi16(nib32, 4);

        const float ws0 = half_lut[scl[b]];
        const float ws1 = half_lut[scl[b + 1]];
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

struct Nvfp4I8JobCtx {
    const Q4Nvfp4ExpertSlot* expert;
    const float*             half_lut;
    const int8_t*            x_q[4];
    const float*             x_s[4];
    Q8ActInterScratch*       scratch;
    float*                   y_out;
    int                      M;
};

template <int MC>
__attribute__((noinline))
void run_gate_up_rows_nvfp4_i8(const Nvfp4I8JobCtx* __restrict__ ctx,
                               int g_beg,
                               int g_end) noexcept {
    const Q4Nvfp4ExpertSlot* e = ctx->expert;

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
                dot_2rows_nvfp4_i8_vxs<MC>(
                    e->gate_nib + static_cast<size_t>(r) * (kHidden / 2),
                    e->gate_scl + static_cast<size_t>(r) * (kHidden / 16),
                    e->up_nib   + static_cast<size_t>(r) * (kHidden / 2),
                    e->up_scl   + static_cast<size_t>(r) * (kHidden / 16),
                    ctx->half_lut, ctx->x_q, vxs, kHidden, gv, uv);
            } else {
                dot_1row_nvfp4_i8_vxs<MC>(
                    e->gate_nib + static_cast<size_t>(r) * (kHidden / 2),
                    e->gate_scl + static_cast<size_t>(r) * (kHidden / 16),
                    ctx->half_lut, ctx->x_q, vxs, kHidden, gv);
                dot_1row_nvfp4_i8_vxs<MC>(
                    e->up_nib   + static_cast<size_t>(r) * (kHidden / 2),
                    e->up_scl   + static_cast<size_t>(r) * (kHidden / 16),
                    ctx->half_lut, ctx->x_q, vxs, kHidden, uv);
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
void run_down_rows_nvfp4_i8(const Nvfp4I8JobCtx* __restrict__ ctx,
                            int d_beg,
                            int d_end) noexcept {
    const Q4Nvfp4ExpertSlot* e = ctx->expert;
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

    const float d_ts = e->meta_tail.tensor_scale[2];
    if constexpr (MC <= 3) {
        // d_beg and d_end are 16-row aligned via row_range_blk16 -> always even (0 odd tail).
        for (int r = d_beg; r + 1 < d_end; r += 2) {
            float dv0[4], dv1[4];
            dot_2rows_nvfp4_i8_vxs<MC>(
                e->down_nib + static_cast<size_t>(r) * (kInter / 2),
                e->down_scl + static_cast<size_t>(r) * (kInter / 16),
                e->down_nib + static_cast<size_t>(r + 1) * (kInter / 2),
                e->down_scl + static_cast<size_t>(r + 1) * (kInter / 16),
                ctx->half_lut, mq, vms, kInter, dv0, dv1);
            for (int k = 0; k < MC; ++k) {
                ctx->y_out[static_cast<size_t>(k) * kHidden + r]     = dv0[k] * d_ts;
                ctx->y_out[static_cast<size_t>(k) * kHidden + r + 1] = dv1[k] * d_ts;
            }
        }
    } else {
        // MC == 4: 1-row unroll keeps all 4 token accumulators in YMM with 0 (%rsp) spills.
        for (int r = d_beg; r < d_end; ++r) {
            float dv[4];
            dot_1row_nvfp4_i8_vxs<MC>(
                e->down_nib + static_cast<size_t>(r) * (kInter / 2),
                e->down_scl + static_cast<size_t>(r) * (kInter / 16),
                ctx->half_lut, mq, vms, kInter, dv);
            for (int k = 0; k < MC; ++k) {
                ctx->y_out[static_cast<size_t>(k) * kHidden + r] = dv[k] * d_ts;
            }
        }
    }
}

void nvfp4_i8_phase1_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Nvfp4I8JobCtx*>(raw_ctx);
    int g_beg = 0, g_end = 0;
    row_range_blk16(kInter, tid, num_workers, g_beg, g_end);
    switch (ctx->M) {
        case 1: run_gate_up_rows_nvfp4_i8<1>(ctx, g_beg, g_end); break;
        case 2: run_gate_up_rows_nvfp4_i8<2>(ctx, g_beg, g_end); break;
        case 3: run_gate_up_rows_nvfp4_i8<3>(ctx, g_beg, g_end); break;
        default: run_gate_up_rows_nvfp4_i8<4>(ctx, g_beg, g_end); break;
    }
}

void nvfp4_i8_phase2_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Nvfp4I8JobCtx*>(raw_ctx);
    int d_beg = 0, d_end = 0;
    row_range_blk16(kHidden, tid, num_workers, d_beg, d_end);
    switch (ctx->M) {
        case 1: run_down_rows_nvfp4_i8<1>(ctx, d_beg, d_end); break;
        case 2: run_down_rows_nvfp4_i8<2>(ctx, d_beg, d_end); break;
        case 3: run_down_rows_nvfp4_i8<3>(ctx, d_beg, d_end); break;
        default: run_down_rows_nvfp4_i8<4>(ctx, d_beg, d_end); break;
    }
}

} // namespace

const float* e4m3_unsigned_lut() noexcept {
    return get_e4m3_luts().unsigned_lut;
}

float decode_e4m3fn_unsigned(uint8_t b) noexcept {
    return get_e4m3_luts().unsigned_lut[b];
}

void avx2_nvfp4_gemv_rows(const uint8_t* nib,
                          const uint8_t* scl,
                          float tensor_scale,
                          const float* x_in,
                          int M,
                          int N,
                          int K,
                          float* y_out) noexcept {
    const float* half_lut = get_e4m3_luts().half_lut;
    const size_t nib_stride = static_cast<size_t>(K / 2);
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
            const uint8_t* r_nib = nib + static_cast<size_t>(r) * nib_stride;
            const uint8_t* r_scl = scl + static_cast<size_t>(r) * scl_stride;
            switch (mc) {
                case 1: dot_row_nvfp4_mc_inline<1>(r_nib, r_scl, half_lut, xp, K, tensor_scale, out); break;
                case 2: dot_row_nvfp4_mc_inline<2>(r_nib, r_scl, half_lut, xp, K, tensor_scale, out); break;
                case 3: dot_row_nvfp4_mc_inline<3>(r_nib, r_scl, half_lut, xp, K, tensor_scale, out); break;
                default: dot_row_nvfp4_mc_inline<4>(r_nib, r_scl, half_lut, xp, K, tensor_scale, out); break;
            }
            for (int k = 0; k < mc; ++k) {
                y_out[static_cast<size_t>(m0 + k) * N + r] = out[k];
            }
        }
    }
}

void avx2_nvfp4_expert_swiglu_st(const Q4Nvfp4ExpertSlot& expert,
                                 const float* x_in,
                                 int M,
                                 float* y_out) noexcept {
    alignas(64) float local_mid[4 * kInter];
    Nvfp4JobCtx ctx{&expert, get_e4m3_luts().half_lut, x_in, nullptr, local_mid, y_out, M, false};
    nvfp4_phase1_worker(0, 1, &ctx);
    nvfp4_phase2_worker(0, 1, &ctx);
}

void avx2_nvfp4_expert_swiglu(WorkerPool& pool,
                              const Q4Nvfp4ExpertSlot& expert,
                              const float* x_in,
                              int M,
                              float* mid_act_scratch,
                              float* y_out,
                              bool caller_participates) noexcept {
    alignas(64) float fallback_mid[4 * kInter];
    float* mid = (mid_act_scratch != nullptr) ? mid_act_scratch : fallback_mid;
    Nvfp4JobCtx ctx{&expert, get_e4m3_luts().half_lut, x_in, nullptr, mid, y_out, M, false};
    pool.run_two_phase(&nvfp4_phase1_worker, &nvfp4_phase2_worker, &ctx, caller_participates);
}

void avx2_nvfp4_expert_swiglu_accum(WorkerPool& pool,
                                    const Q4Nvfp4ExpertSlot& expert,
                                    const float* x_in,
                                    const float* router_weights,
                                    int M,
                                    float* mid_act_scratch,
                                    float* y_accum,
                                    bool caller_participates) noexcept {
    alignas(64) float fallback_mid[4 * kInter];
    float* mid = (mid_act_scratch != nullptr) ? mid_act_scratch : fallback_mid;
    Nvfp4JobCtx ctx{&expert, get_e4m3_luts().half_lut, x_in, router_weights, mid, y_accum, M, true};
    pool.run_two_phase(&nvfp4_phase1_worker, &nvfp4_phase2_worker, &ctx, caller_participates);
}

void avx2_nvfp4_gemv_rows_i8(const uint8_t* nib,
                             const uint8_t* scl,
                             float tensor_scale,
                             const int8_t* x_q,
                             const float* x_s,
                             int M,
                             int N,
                             int K,
                             float* y_out) noexcept {
    const float* half_lut   = get_e4m3_luts().half_lut;
    const size_t nib_stride = static_cast<size_t>(K / 2);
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
            const uint8_t* r_nib = nib + static_cast<size_t>(r) * nib_stride;
            const uint8_t* r_scl = scl + static_cast<size_t>(r) * scl_stride;
            switch (mc) {
                case 1: dot_row_nvfp4_i8_mc_inline<1>(r_nib, r_scl, half_lut, xq, xs, K, tensor_scale, out); break;
                case 2: dot_row_nvfp4_i8_mc_inline<2>(r_nib, r_scl, half_lut, xq, xs, K, tensor_scale, out); break;
                case 3: dot_row_nvfp4_i8_mc_inline<3>(r_nib, r_scl, half_lut, xq, xs, K, tensor_scale, out); break;
                default: dot_row_nvfp4_i8_mc_inline<4>(r_nib, r_scl, half_lut, xq, xs, K, tensor_scale, out); break;
            }
            for (int k = 0; k < mc; ++k) {
                y_out[static_cast<size_t>(m0 + k) * N + r] = out[k];
            }
        }
    }
}

void avx2_nvfp4_expert_swiglu_i8_st(const Q4Nvfp4ExpertSlot& expert,
                                    const float* x_in_f32,
                                    const int8_t* const x_q_ptrs[4],
                                    const float* const x_s_ptrs[4],
                                    int M,
                                    float* y_out) noexcept {
    if (M <= 0) return;
    if (M > 4) {
        avx2_nvfp4_expert_swiglu_st(expert, x_in_f32, M, y_out);
        return;
    }
    Q8ActInterScratch local_scratch;
    Nvfp4I8JobCtx ctx{};
    ctx.expert   = &expert;
    ctx.half_lut = get_e4m3_luts().half_lut;
    for (int i = 0; i < 4; ++i) {
        ctx.x_q[i] = x_q_ptrs[i < M ? i : 0];
        ctx.x_s[i] = x_s_ptrs[i < M ? i : 0];
    }
    ctx.scratch = &local_scratch;
    ctx.y_out   = y_out;
    ctx.M       = M;
    nvfp4_i8_phase1_worker(0, 1, &ctx);
    nvfp4_i8_phase2_worker(0, 1, &ctx);
}

namespace {
__attribute__((noinline))
void avx2_nvfp4_expert_swiglu_i8_with_fallback(WorkerPool& pool,
                                               const Q4Nvfp4ExpertSlot& expert,
                                               const int8_t* const x_q_ptrs[4],
                                               const float* const x_s_ptrs[4],
                                               int M,
                                               float* y_out,
                                               bool caller_participates) noexcept {
    Q8ActInterScratch fallback_scratch;
    Nvfp4I8JobCtx ctx{};
    ctx.expert   = &expert;
    ctx.half_lut = get_e4m3_luts().half_lut;
    for (int i = 0; i < 4; ++i) {
        ctx.x_q[i] = x_q_ptrs[i < M ? i : 0];
        ctx.x_s[i] = x_s_ptrs[i < M ? i : 0];
    }
    ctx.scratch = &fallback_scratch;
    ctx.y_out   = y_out;
    ctx.M       = M;
    pool.run_two_phase(&nvfp4_i8_phase1_worker, &nvfp4_i8_phase2_worker, &ctx, caller_participates);
}
} // namespace

void avx2_nvfp4_expert_swiglu_i8(WorkerPool& pool,
                                 const Q4Nvfp4ExpertSlot& expert,
                                 const float* x_in_f32,
                                 const int8_t* const x_q_ptrs[4],
                                 const float* const x_s_ptrs[4],
                                 int M,
                                 Q8ActInterScratch* scratch,
                                 float* y_out,
                                 bool caller_participates) noexcept {
    if (M <= 0) return;
    if (M > 4) {
        avx2_nvfp4_expert_swiglu(pool, expert, x_in_f32, M,
                                 (scratch != nullptr) ? &scratch->mid_f32[0][0] : nullptr,
                                 y_out, caller_participates);
        return;
    }
    if (scratch == nullptr) {
        avx2_nvfp4_expert_swiglu_i8_with_fallback(pool, expert, x_q_ptrs, x_s_ptrs, M, y_out, caller_participates);
        return;
    }
    Nvfp4I8JobCtx ctx{};
    ctx.expert   = &expert;
    ctx.half_lut = get_e4m3_luts().half_lut;
    for (int i = 0; i < 4; ++i) {
        ctx.x_q[i] = x_q_ptrs[i < M ? i : 0];
        ctx.x_s[i] = x_s_ptrs[i < M ? i : 0];
    }
    ctx.scratch = scratch;
    ctx.y_out   = y_out;
    ctx.M       = M;
    pool.run_two_phase(&nvfp4_i8_phase1_worker, &nvfp4_i8_phase2_worker, &ctx, caller_participates);
}

} // namespace qwen4::cpu
