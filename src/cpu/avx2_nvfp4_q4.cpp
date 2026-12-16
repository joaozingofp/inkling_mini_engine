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

// ---------------------------------------------------------------------------
// Milestone 1G: vpmaddubsw (Q8_0_BLK16) INT8 Activation Kernels (MC in 1..3)
// ---------------------------------------------------------------------------

template <int MC>
static inline void dot_row_nvfp4_i8_mc_inline(const uint8_t* __restrict__ nib,
                                              const uint8_t* __restrict__ scl,
                                              const float* __restrict__ half_lut,
                                              const int8_t* const xq[4],
                                              const float* const xs[4],
                                              int K,
                                              float tensor_scale,
                                              float out[4]) noexcept {
    static_assert(MC >= 1 && MC <= 3, "vpmaddubsw NVFP4 kernel is specialized for MC in 1..3");
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lmag   = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12,  0, 1, 2, 3, 4, 6, 8, 12);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();

    const int8_t* xq0 = xq[0];
    const int8_t* xq1 = (MC > 1) ? xq[1] : xq[0];
    const int8_t* xq2 = (MC > 2) ? xq[2] : xq[0];
    const float*  xs0 = xs[0];
    const float*  xs1 = (MC > 1) ? xs[1] : xs[0];
    const float*  xs2 = (MC > 2) ? xs[2] : xs[0];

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
    }

    out[0] = hsum256_ps(a0) * tensor_scale;
    if constexpr (MC > 1) out[1] = hsum256_ps(a1) * tensor_scale;
    if constexpr (MC > 2) out[2] = hsum256_ps(a2) * tensor_scale;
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
    const float g_ts = e->meta_tail.tensor_scale[0];
    const float u_ts = e->meta_tail.tensor_scale[1];
    for (int r = g_beg; r < g_end; ++r) {
        float gv[4], uv[4];
        dot_row_nvfp4_i8_mc_inline<MC>(e->gate_nib + static_cast<size_t>(r) * (kHidden / 2),
                                       e->gate_scl + static_cast<size_t>(r) * (kHidden / 16),
                                       ctx->half_lut, ctx->x_q, ctx->x_s, kHidden, g_ts, gv);
        dot_row_nvfp4_i8_mc_inline<MC>(e->up_nib + static_cast<size_t>(r) * (kHidden / 2),
                                       e->up_scl + static_cast<size_t>(r) * (kHidden / 16),
                                       ctx->half_lut, ctx->x_q, ctx->x_s, kHidden, u_ts, uv);
        for (int k = 0; k < MC; ++k) {
            const float sig = 1.0f / (1.0f + std::exp(-gv[k]));
            ctx->scratch->mid_f32[k][r] = (gv[k] * sig) * uv[k];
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
    const float d_ts = e->meta_tail.tensor_scale[2];
    const int8_t* mq[4] = {
        ctx->scratch->mid_q[0],
        ctx->scratch->mid_q[MC > 1 ? 1 : 0],
        ctx->scratch->mid_q[MC > 2 ? 2 : 0],
        ctx->scratch->mid_q[0],
    };
    const float* ms[4] = {
        ctx->scratch->mid_s[0],
        ctx->scratch->mid_s[MC > 1 ? 1 : 0],
        ctx->scratch->mid_s[MC > 2 ? 2 : 0],
        ctx->scratch->mid_s[0],
    };
    for (int r = d_beg; r < d_end; ++r) {
        float dv[4];
        dot_row_nvfp4_i8_mc_inline<MC>(e->down_nib + static_cast<size_t>(r) * (kInter / 2),
                                       e->down_scl + static_cast<size_t>(r) * (kInter / 16),
                                       ctx->half_lut, mq, ms, kInter, d_ts, dv);
        for (int k = 0; k < MC; ++k) {
            ctx->y_out[static_cast<size_t>(k) * kHidden + r] = dv[k];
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
        default: run_gate_up_rows_nvfp4_i8<3>(ctx, g_beg, g_end); break;
    }
}

void nvfp4_i8_phase2_worker(int tid, int num_workers, void* raw_ctx) noexcept {
    auto* ctx = static_cast<Nvfp4I8JobCtx*>(raw_ctx);
    int d_beg = 0, d_end = 0;
    row_range_blk16(kHidden, tid, num_workers, d_beg, d_end);
    switch (ctx->M) {
        case 1: run_down_rows_nvfp4_i8<1>(ctx, d_beg, d_end); break;
        case 2: run_down_rows_nvfp4_i8<2>(ctx, d_beg, d_end); break;
        default: run_down_rows_nvfp4_i8<3>(ctx, d_beg, d_end); break;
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
                              float* y_out) noexcept {
    alignas(64) float fallback_mid[4 * kInter];
    float* mid = (mid_act_scratch != nullptr) ? mid_act_scratch : fallback_mid;
    Nvfp4JobCtx ctx{&expert, get_e4m3_luts().half_lut, x_in, nullptr, mid, y_out, M, false};
    pool.run_two_phase(&nvfp4_phase1_worker, &nvfp4_phase2_worker, &ctx);
}

void avx2_nvfp4_expert_swiglu_accum(WorkerPool& pool,
                                    const Q4Nvfp4ExpertSlot& expert,
                                    const float* x_in,
                                    const float* router_weights,
                                    int M,
                                    float* mid_act_scratch,
                                    float* y_accum) noexcept {
    alignas(64) float fallback_mid[4 * kInter];
    float* mid = (mid_act_scratch != nullptr) ? mid_act_scratch : fallback_mid;
    Nvfp4JobCtx ctx{&expert, get_e4m3_luts().half_lut, x_in, router_weights, mid, y_accum, M, true};
    pool.run_two_phase(&nvfp4_phase1_worker, &nvfp4_phase2_worker, &ctx);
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

    for (int m0 = 0; m0 < M; m0 += 3) {
        const int mc = std::min(3, M - m0);
        const int8_t* xq[4] = {
            x_q + static_cast<size_t>(m0 + 0) * K,
            x_q + static_cast<size_t>(m0 + (mc > 1 ? 1 : 0)) * K,
            x_q + static_cast<size_t>(m0 + (mc > 2 ? 2 : 0)) * K,
            x_q + static_cast<size_t>(m0 + 0) * K,
        };
        const float* xs[4] = {
            x_s + static_cast<size_t>(m0 + 0) * nblk,
            x_s + static_cast<size_t>(m0 + (mc > 1 ? 1 : 0)) * nblk,
            x_s + static_cast<size_t>(m0 + (mc > 2 ? 2 : 0)) * nblk,
            x_s + static_cast<size_t>(m0 + 0) * nblk,
        };
        for (int r = 0; r < N; ++r) {
            float out[4];
            const uint8_t* r_nib = nib + static_cast<size_t>(r) * nib_stride;
            const uint8_t* r_scl = scl + static_cast<size_t>(r) * scl_stride;
            switch (mc) {
                case 1: dot_row_nvfp4_i8_mc_inline<1>(r_nib, r_scl, half_lut, xq, xs, K, tensor_scale, out); break;
                case 2: dot_row_nvfp4_i8_mc_inline<2>(r_nib, r_scl, half_lut, xq, xs, K, tensor_scale, out); break;
                default: dot_row_nvfp4_i8_mc_inline<3>(r_nib, r_scl, half_lut, xq, xs, K, tensor_scale, out); break;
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
    if (M > 3) {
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

void avx2_nvfp4_expert_swiglu_i8(WorkerPool& pool,
                                 const Q4Nvfp4ExpertSlot& expert,
                                 const float* x_in_f32,
                                 const int8_t* const x_q_ptrs[4],
                                 const float* const x_s_ptrs[4],
                                 int M,
                                 Q8ActInterScratch* scratch,
                                 float* y_out) noexcept {
    if (M <= 0) return;
    if (M > 3) {
        avx2_nvfp4_expert_swiglu(pool, expert, x_in_f32, M,
                                 (scratch != nullptr) ? &scratch->mid_f32[0][0] : nullptr,
                                 y_out);
        return;
    }
    Q8ActInterScratch fallback_scratch;
    Nvfp4I8JobCtx ctx{};
    ctx.expert   = &expert;
    ctx.half_lut = get_e4m3_luts().half_lut;
    for (int i = 0; i < 4; ++i) {
        ctx.x_q[i] = x_q_ptrs[i < M ? i : 0];
        ctx.x_s[i] = x_s_ptrs[i < M ? i : 0];
    }
    ctx.scratch = (scratch != nullptr) ? scratch : &fallback_scratch;
    ctx.y_out   = y_out;
    ctx.M       = M;
    pool.run_two_phase(&nvfp4_i8_phase1_worker, &nvfp4_i8_phase2_worker, &ctx);
}

} // namespace qwen4::cpu
