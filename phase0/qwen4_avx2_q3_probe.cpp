// Gate 0.8D-CPU: Qwen4-35B-A3B Zero-Preserving Q3_SYM_E4M3 (1,384,448 B = 338 x 4 KiB)
// 5-Core No-SMT Zen 3 AVX2 Probe (Cores 1..5 workers, Core 0 coordinator).
//
// Build (STRICT flags per IMPLEMENTATION_PLAN_QWEN4.md §0.4 & §2.3 — NO -ffast-math/-Ofast/-mdaz-ftz):
//   g++ -Wall -Wextra -Werror -O3 -std=c++20 -march=znver3 -mavx2 -mfma -mf16c -msse4.2 phase0/qwen4_avx2_q3_probe.cpp -lpthread -o phase0/build/qwen4_avx2_q3_probe
// Run:
//   ./phase0/build/qwen4_avx2_q3_probe

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr int HIDDEN      = 2048;
static constexpr int INTER       = 512;
static constexpr int NUM_CORES   = 5;    // Physical Cores 1..5 No-SMT (Core 0 = coordinator)
static constexpr int NUM_EXPERTS = 48;   // 48 * 1,384,448 B = 63.38 MiB >> 32 MiB Zen 3 L3
static constexpr int MAX_M       = 6;

// Zero-preserving dyadic codebook (§1.1 #2)
static constexpr float Q3_MAG_LUT[4] = {0.0f, 0.25f, 0.5625f, 1.0f};
static constexpr float Q3_THRESH[3]  = {0.125f, 0.40625f, 0.78125f};

// Exact planar Q4Cold3p5ExpertSlot (§1.2 Section 7: 1,384,448 B = 0x152000 = 338 * 4 KiB)
struct alignas(4096) Q4Cold3p5ExpertSlot {
    uint8_t gate_qlo[INTER  * (HIDDEN / 4)];   // +0x000000: 262,144 B (64 KiB aligned)
    uint8_t up_qlo  [INTER  * (HIDDEN / 4)];   // +0x040000: 262,144 B
    uint8_t down_qlo[HIDDEN * (INTER  / 4)];   // +0x080000: 262,144 B
    uint8_t gate_qhi[INTER  * (HIDDEN / 8)];   // +0x0C0000: 131,072 B
    uint8_t up_qhi  [INTER  * (HIDDEN / 8)];   // +0x0E0000: 131,072 B
    uint8_t down_qhi[HIDDEN * (INTER  / 8)];   // +0x100000: 131,072 B
    uint8_t gate_scl[INTER  * (HIDDEN / 16)];  // +0x120000:  65,536 B
    uint8_t up_scl  [INTER  * (HIDDEN / 16)];  // +0x130000:  65,536 B
    uint8_t down_scl[HIDDEN * (INTER  / 16)];  // +0x140000:  65,536 B
    float    tensor_scale[3];                  // +0x150000:      12 B
    float    mag_lut[4];                       // +0x15000C:      16 B
    uint32_t fmt_id;                           // +0x15001C:       4 B (1 = Q3_SYM_E4M3)
    uint32_t crc32c;                           // +0x150020:       4 B
    uint8_t  pad[8156];                        // +0x150024..+0x151FFF
};

static_assert(sizeof(Q4Cold3p5ExpertSlot) == 1384448);
static_assert(offsetof(Q4Cold3p5ExpertSlot, gate_qlo)     == 0x000000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, up_qlo)       == 0x040000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, down_qlo)     == 0x080000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, gate_qhi)     == 0x0C0000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, up_qhi)       == 0x0E0000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, down_qhi)     == 0x100000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, gate_scl)     == 0x120000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, up_scl)       == 0x130000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, down_scl)     == 0x140000);
static_assert(offsetof(Q4Cold3p5ExpertSlot, tensor_scale) == 0x150000);

// 1 KiB L1d-resident normal-FP32 e4m3fn unsigned scale LUT (0x7F/0xFF -> 0.0f, zero subnormal traps #28)
alignas(64) static float E4M3_UNSIGNED_LUT[256];
// Pre-multiplied by 1/16 = 0.0625f (exact power-of-2) so {0, 0.25, 0.5625, 1.0} = {0, 4, 9, 16} / 16
alignas(64) static float E4M3_DIV16_LUT[256];

static void init_e4m3_unsigned_lut() {
    for (int b = 0; b < 256; ++b) {
        int mag = b & 0x7F;
        if (mag == 0x7F) {
            E4M3_UNSIGNED_LUT[b] = 0.0f;
            E4M3_DIV16_LUT[b]    = 0.0f;
        } else {
            int e = (mag >> 3) & 0xF;
            int m = mag & 0x7;
            float v = (e == 0)
                ? (static_cast<float>(m) * std::ldexp(1.0f, -9))
                : ((1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7));
            E4M3_UNSIGNED_LUT[b] = v;
            E4M3_DIV16_LUT[b]    = v * 0.0625f;
        }
    }
}

static uint8_t quantize_e4m3fn_unsigned(float val) {
    if (!(val > 0.0f) || !std::isfinite(val)) return 0x00;
    if (val >= 448.0f) return 0x7E;
    uint8_t best = 0x00;
    float best_err = std::fabs(val);
    for (int b = 1; b <= 0x7E; ++b) {
        float d = std::fabs(val - E4M3_UNSIGNED_LUT[b]);
        if (d < best_err) {
            best_err = d;
            best = static_cast<uint8_t>(b);
        }
    }
    return best;
}

static void quantize_matrix_q3_sym_e4m3(const float* src, int rows, int cols,
                                        uint8_t* qlo, uint8_t* qhi, uint8_t* scl) {
    const int blocks_per_row = cols / 16;
    for (int r = 0; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        uint8_t* r_qlo = qlo + static_cast<size_t>(r) * (cols / 4);
        uint8_t* r_qhi = qhi + static_cast<size_t>(r) * (cols / 8);
        uint8_t* r_scl = scl + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                amax = std::max(amax, std::fabs(row[b * 16 + i]));
            }
            uint8_t s_code = quantize_e4m3fn_unsigned(amax);
            r_scl[b] = s_code;
            float s_val = E4M3_UNSIGNED_LUT[s_code];
            uint32_t packed_lo = 0;
            uint16_t packed_hi = 0;
            for (int i = 0; i < 16; ++i) {
                float w = row[b * 16 + i];
                float r_abs = (s_code == 0) ? 0.0f : (std::fabs(w) / s_val);
                uint32_t c = 0;
                if (r_abs >= Q3_THRESH[2])      c = 3;
                else if (r_abs >= Q3_THRESH[1]) c = 2;
                else if (r_abs >= Q3_THRESH[0]) c = 1;
                else                            c = 0;
                // Canonical +0.0f for zero-bin weights (§1.1 #2)
                uint16_t sgn = (c == 0 || w >= 0.0f) ? 0u : 1u;
                packed_lo |= (c << (2 * i));
                packed_hi |= static_cast<uint16_t>(sgn << i);
            }
            std::memcpy(r_qlo + b * 4, &packed_lo, 4);
            std::memcpy(r_qhi + b * 2, &packed_hi, 2);
        }
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Branchless Zen 3 AVX2 Q3_SYM_E4M3 dot product (M_reg in 1..4, 1x vmovq -> 32 weights, 0 spills)
// Exploits exact dyadic identity {0, 0.25, 0.5625, 1.0} = {0, 4, 9, 16} / 16 via vpshufb + vpsignb!
template <int MC>
static inline void dot_row_q3_mc_inline(const uint8_t* __restrict__ qlo,
                                        const uint8_t* __restrict__ qhi,
                                        const uint8_t* __restrict__ scl,
                                        const float* const x_ptrs[4],
                                        int K, float tensor_scale, float out[4]) {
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
        // 1 memory load (8 B) -> ALL 32 weights' 2-bit magnitudes in 6 XMM instructions!
        __m128i q8     = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qlo + b * 4));
        __m128i q_lo   = _mm_and_si128(q8, mask_0f);
        __m128i q_hi   = _mm_and_si128(_mm_srli_epi16(q8, 4), mask_0f);
        __m128i nibs16 = _mm_unpacklo_epi8(q_lo, q_hi);
        __m128i w_even = _mm_shuffle_epi8(lut_even, nibs16);
        __m128i w_odd  = _mm_shuffle_epi8(lut_odd,  nibs16);
        __m128i mag0   = _mm_unpacklo_epi8(w_even, w_odd);
        __m128i mag1   = _mm_unpackhi_epi8(w_even, w_odd);

        // 1 memory load (4 B) -> ALL 32 sign bits expanded in pure 256-bit AVX2 (zero LUT loads!)
        uint32_t qhi32;
        std::memcpy(&qhi32, qhi + b * 2, 4);
        __m256i qh32  = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qhi32)), shuf_qhi32);
        __m256i sgn32 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, bit_mask32), bit_mask32), ones32);

        // Block b (weights [0..15])
        {
            const __m128i s16 = _mm_sign_epi8(mag0, _mm256_castsi256_si128(sgn32));
            const __m256  sc  = _mm256_broadcast_ss(&E4M3_DIV16_LUT[scl[b]]);
            const int     off = b << 4;

            __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s16)), sc);
            acc0 = _mm256_fmadd_ps(w0, _mm256_load_ps(x0 + off), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w0, _mm256_load_ps(x1 + off), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w0, _mm256_load_ps(x2 + off), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w0, _mm256_load_ps(x3 + off), acc3);

            __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s16, 8))), sc);
            acc0 = _mm256_fmadd_ps(w1, _mm256_load_ps(x0 + off + 8), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w1, _mm256_load_ps(x1 + off + 8), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w1, _mm256_load_ps(x2 + off + 8), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w1, _mm256_load_ps(x3 + off + 8), acc3);
        }

        // Block b + 1 (weights [16..31])
        {
            const __m128i s16 = _mm_sign_epi8(mag1, _mm256_extracti128_si256(sgn32, 1));
            const __m256  sc  = _mm256_broadcast_ss(&E4M3_DIV16_LUT[scl[b + 1]]);
            const int     off = (b + 1) << 4;

            __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s16)), sc);
            acc0 = _mm256_fmadd_ps(w0, _mm256_load_ps(x0 + off), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w0, _mm256_load_ps(x1 + off), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w0, _mm256_load_ps(x2 + off), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w0, _mm256_load_ps(x3 + off), acc3);

            __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s16, 8))), sc);
            acc0 = _mm256_fmadd_ps(w1, _mm256_load_ps(x0 + off + 8), acc0);
            if constexpr (MC > 1) acc1 = _mm256_fmadd_ps(w1, _mm256_load_ps(x1 + off + 8), acc1);
            if constexpr (MC > 2) acc2 = _mm256_fmadd_ps(w1, _mm256_load_ps(x2 + off + 8), acc2);
            if constexpr (MC > 3) acc3 = _mm256_fmadd_ps(w1, _mm256_load_ps(x3 + off + 8), acc3);
        }
    }

    out[0] = hsum256_ps(acc0) * tensor_scale;
    if constexpr (MC > 1) out[1] = hsum256_ps(acc1) * tensor_scale;
    if constexpr (MC > 2) out[2] = hsum256_ps(acc2) * tensor_scale;
    if constexpr (MC > 3) out[3] = hsum256_ps(acc3) * tensor_scale;
}

template <int MC>
__attribute__((noinline))
static void run_gate_up_rows_q3(const Q4Cold3p5ExpertSlot* __restrict__ e,
                                const float* const xp[4], int m0,
                                int g_beg, int g_end, float* __restrict__ mid_act) {
    for (int r = g_beg; r < g_end; ++r) {
        float gv[4], uv[4];
        dot_row_q3_mc_inline<MC>(e->gate_qlo + r * (HIDDEN / 4),
                                 e->gate_qhi + r * (HIDDEN / 8),
                                 e->gate_scl + r * (HIDDEN / 16),
                                 xp, HIDDEN, e->tensor_scale[0], gv);
        dot_row_q3_mc_inline<MC>(e->up_qlo + r * (HIDDEN / 4),
                                 e->up_qhi + r * (HIDDEN / 8),
                                 e->up_scl + r * (HIDDEN / 16),
                                 xp, HIDDEN, e->tensor_scale[1], uv);
        for (int k = 0; k < MC; ++k) {
            float sig = 1.0f / (1.0f + std::exp(-gv[k]));
            mid_act[(m0 + k) * INTER + r] = (gv[k] * sig) * uv[k];
        }
    }
}

template <int MC>
__attribute__((noinline))
static void run_down_rows_q3(const Q4Cold3p5ExpertSlot* __restrict__ e,
                             const float* const mp[4], int m0,
                             int d_beg, int d_end, float* __restrict__ y_out) {
    for (int r = d_beg; r < d_end; ++r) {
        float dv[4];
        dot_row_q3_mc_inline<MC>(e->down_qlo + r * (INTER / 4),
                                 e->down_qhi + r * (INTER / 8),
                                 e->down_scl + r * (INTER / 16),
                                 mp, INTER, e->tensor_scale[2], dv);
        for (int k = 0; k < MC; ++k) {
            y_out[(m0 + k) * HIDDEN + r] = dv[k];
        }
    }
}

struct alignas(64) JobState {
    const Q4Cold3p5ExpertSlot* expert = nullptr;
    const float* x_in   = nullptr;
    float* mid_act      = nullptr;
    float* y_out        = nullptr;
    int M               = 1;
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int>      done_phase1{0};
    alignas(64) std::atomic<int>      done_phase2{0};
    alignas(64) std::atomic<bool>     quit{false};
};

// Discover distinct physical core IDs from Linux topology (No-SMT #29)
static std::vector<int> discover_physical_cores() {
    std::vector<int> cores;
    for (int cpu = 0; cpu < 64; ++cpu) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
        if (!f.is_open()) continue;
        std::string s;
        if (!std::getline(f, s) || s.empty()) continue;
        // Take first CPU listed in each sibling group
        int primary = std::stoi(s);
        if (primary == cpu) cores.push_back(cpu);
    }
    if (cores.size() < 6) {
        cores = {0, 1, 2, 3, 4, 5};
    }
    return cores;
}

static bool pin_to_core_verified(int core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) return false;
    cpu_set_t check;
    CPU_ZERO(&check);
    if (sched_getaffinity(0, sizeof(check), &check) != 0) return false;
    return CPU_ISSET(core_id, &check) && (CPU_COUNT(&check) == 1);
}

static void worker_fn(int tid, int phys_core, JobState* st, std::atomic<int>* pin_ok_cnt) {
    if (pin_to_core_verified(phys_core)) pin_ok_cnt->fetch_add(1, std::memory_order_relaxed);
    uint64_t seen = 0;

    const int g_beg = (INTER  * tid) / NUM_CORES;
    const int g_end = (INTER  * (tid + 1)) / NUM_CORES;
    const int d_beg = (HIDDEN * tid) / NUM_CORES;
    const int d_end = (HIDDEN * (tid + 1)) / NUM_CORES;

    while (true) {
        while (st->epoch.load(std::memory_order_acquire) == seen) {
            if (st->quit.load(std::memory_order_relaxed)) return;
            _mm_pause();
        }
        seen = st->epoch.load(std::memory_order_relaxed);
        if (st->quit.load(std::memory_order_relaxed)) return;

        const auto* e = st->expert;
        const int M = st->M;

        // Phase 1: Gate + Up + SiLU (tiled in M_reg = 4 chunks)
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mc = std::min(4, M - m0);
            const float* xp[4] = {
                st->x_in + (m0 + 0) * HIDDEN,
                st->x_in + (m0 + (mc > 1 ? 1 : 0)) * HIDDEN,
                st->x_in + (m0 + (mc > 2 ? 2 : 0)) * HIDDEN,
                st->x_in + (m0 + (mc > 3 ? 3 : 0)) * HIDDEN
            };
            switch (mc) {
                case 1: run_gate_up_rows_q3<1>(e, xp, m0, g_beg, g_end, st->mid_act); break;
                case 2: run_gate_up_rows_q3<2>(e, xp, m0, g_beg, g_end, st->mid_act); break;
                case 3: run_gate_up_rows_q3<3>(e, xp, m0, g_beg, g_end, st->mid_act); break;
                default: run_gate_up_rows_q3<4>(e, xp, m0, g_beg, g_end, st->mid_act); break;
            }
        }
        st->done_phase1.fetch_add(1, std::memory_order_release);
        while (st->done_phase1.load(std::memory_order_acquire) < NUM_CORES) _mm_pause();

        // Phase 2: Down projection
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mc = std::min(4, M - m0);
            const float* mp[4] = {
                st->mid_act + (m0 + 0) * INTER,
                st->mid_act + (m0 + (mc > 1 ? 1 : 0)) * INTER,
                st->mid_act + (m0 + (mc > 2 ? 2 : 0)) * INTER,
                st->mid_act + (m0 + (mc > 3 ? 3 : 0)) * INTER
            };
            switch (mc) {
                case 1: run_down_rows_q3<1>(e, mp, m0, d_beg, d_end, st->y_out); break;
                case 2: run_down_rows_q3<2>(e, mp, m0, d_beg, d_end, st->y_out); break;
                case 3: run_down_rows_q3<3>(e, mp, m0, d_beg, d_end, st->y_out); break;
                default: run_down_rows_q3<4>(e, mp, m0, d_beg, d_end, st->y_out); break;
            }
        }
        st->done_phase2.fetch_add(1, std::memory_order_release);
    }
}

static void scalar_fp64_swiglu_ref(const Q4Cold3p5ExpertSlot& e, const float* x_in, int M,
                                   std::vector<double>& y_ref) {
    auto dot_row_f64 = [](const uint8_t* qlo, const uint8_t* qhi, const uint8_t* scl,
                          const double* x, int K, double t_scl) -> double {
        double sum = 0.0;
        const int blocks = K / 16;
        for (int b = 0; b < blocks; ++b) {
            uint32_t lo;
            uint16_t hi;
            std::memcpy(&lo, qlo + b * 4, 4);
            std::memcpy(&hi, qhi + b * 2, 2);
            double s = static_cast<double>(E4M3_UNSIGNED_LUT[scl[b]]);
            for (int i = 0; i < 16; ++i) {
                uint32_t c = (lo >> (2 * i)) & 3u;
                double w = static_cast<double>(Q3_MAG_LUT[c]) * s;
                if ((hi >> i) & 1u) w = -w;
                sum += w * x[b * 16 + i];
            }
        }
        return sum * t_scl;
    };

    y_ref.assign(static_cast<size_t>(M) * HIDDEN, 0.0);
    std::vector<double> x_f64(HIDDEN), mid_f64(INTER);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < HIDDEN; ++i) x_f64[i] = static_cast<double>(x_in[m * HIDDEN + i]);
        for (int r = 0; r < INTER; ++r) {
            double g = dot_row_f64(e.gate_qlo + r * (HIDDEN / 4), e.gate_qhi + r * (HIDDEN / 8),
                                   e.gate_scl + r * (HIDDEN / 16), x_f64.data(), HIDDEN, e.tensor_scale[0]);
            double u = dot_row_f64(e.up_qlo + r * (HIDDEN / 4), e.up_qhi + r * (HIDDEN / 8),
                                   e.up_scl + r * (HIDDEN / 16), x_f64.data(), HIDDEN, e.tensor_scale[1]);
            double sig = 1.0 / (1.0 + std::exp(-g));
            mid_f64[r] = (g * sig) * u;
        }
        for (int r = 0; r < HIDDEN; ++r) {
            y_ref[m * HIDDEN + r] = dot_row_f64(e.down_qlo + r * (INTER / 4), e.down_qhi + r * (INTER / 8),
                                                e.down_scl + r * (INTER / 16), mid_f64.data(), INTER, e.tensor_scale[2]);
        }
    }
}

int main() {
    init_e4m3_unsigned_lut();
    auto phys_cores = discover_physical_cores();
    bool coord_pinned = pin_to_core_verified(phys_cores[0]);

    // Check MXCSR DAZ/FTZ bits (MUST be 0 per §0.4 / §2.3)
    const unsigned int mxcsr = _mm_getcsr();
    const bool daz_or_ftz = ((mxcsr & (1u << 6)) != 0) || ((mxcsr & (1u << 15)) != 0);

    std::printf("=== Gate 0.8D-CPU: Qwen4 Q3_SYM_E4M3 (1,384,448 B = 338 x 4 KiB) 5-Core No-SMT AVX2 Probe ===\n");
    std::printf("Physical cores: coord=%d (pinned=%s), workers={%d,%d,%d,%d,%d} | MXCSR=0x%04x (DAZ/FTZ=%s)\n",
                phys_cores[0], coord_pinned ? "OK" : "FAIL",
                phys_cores[1], phys_cores[2], phys_cores[3], phys_cores[4], phys_cores[5],
                mxcsr, daz_or_ftz ? "FAIL" : "0 (PASS)");

    // Allocate 48 cold Q4Cold3p5ExpertSlot (63.38 MiB >> 32 MiB Zen 3 L3)
    const size_t pool_bytes = static_cast<size_t>(NUM_EXPERTS) * sizeof(Q4Cold3p5ExpertSlot);
    auto* pool = static_cast<Q4Cold3p5ExpertSlot*>(std::aligned_alloc(4096, pool_bytes));
    if (!pool) { std::perror("aligned_alloc pool"); return 1; }
    std::memset(pool, 0, pool_bytes);

    auto* x_in    = static_cast<float*>(std::aligned_alloc(64, MAX_M * HIDDEN * sizeof(float)));
    auto* mid_act = static_cast<float*>(std::aligned_alloc(64, MAX_M * INTER  * sizeof(float)));
    auto* y_out   = static_cast<float*>(std::aligned_alloc(64, MAX_M * HIDDEN * sizeof(float)));

    std::mt19937 rng(20261204);
    std::normal_distribution<float> norm_dist(0.0f, 0.04f);
    std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);

    // Populate Expert 0 with NVFP4-quantized Gaussian weights (~7-20% zeros, matching Qwen4 native source)
    static constexpr float E2M1_MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto nvfp4_roundtrip = [&](std::vector<float>& w, int rows, int cols) {
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < cols / 16; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(w[r * cols + b * 16 + i]));
                uint8_t sc = quantize_e4m3fn_unsigned(amax / 6.0f);
                float sv = E4M3_UNSIGNED_LUT[sc];
                for (int i = 0; i < 16; ++i) {
                    float v = w[r * cols + b * 16 + i];
                    if (sv == 0.0f) { w[r * cols + b * 16 + i] = 0.0f; continue; }
                    float av = std::fabs(v) / sv;
                    float best = 0.0f, berr = 1e9f;
                    for (int k = 0; k < 8; ++k) {
                        float d = std::fabs(av - E2M1_MAG[k]);
                        if (d < berr) { berr = d; best = E2M1_MAG[k]; }
                    }
                    w[r * cols + b * 16 + i] = (v < 0.0f ? -best : best) * sv;
                }
            }
        }
    };
    std::vector<float> w_gate(INTER * HIDDEN), w_up(INTER * HIDDEN), w_down(HIDDEN * INTER);
    for (float& v : w_gate) v = norm_dist(rng);
    for (float& v : w_up)   v = norm_dist(rng);
    for (float& v : w_down) v = norm_dist(rng);
    nvfp4_roundtrip(w_gate, INTER, HIDDEN);
    nvfp4_roundtrip(w_up,   INTER, HIDDEN);
    nvfp4_roundtrip(w_down, HIDDEN, INTER);

    quantize_matrix_q3_sym_e4m3(w_gate.data(), INTER, HIDDEN, pool[0].gate_qlo, pool[0].gate_qhi, pool[0].gate_scl);
    quantize_matrix_q3_sym_e4m3(w_up.data(),   INTER, HIDDEN, pool[0].up_qlo,   pool[0].up_qhi,   pool[0].up_scl);
    quantize_matrix_q3_sym_e4m3(w_down.data(), HIDDEN, INTER, pool[0].down_qlo, pool[0].down_qhi, pool[0].down_scl);
    // Inject explicit stress scales (0x7F NaN mask, 0x01..0x07 subnormals, 0x7E max=448.0 -> rescaled via tensor_scale)
    pool[0].gate_scl[0] = 0x7F; // must map cleanly to 0.0f (no NaN)
    pool[0].gate_scl[1] = 0xFF; // must map cleanly to 0.0f (no NaN)
    pool[0].gate_scl[2] = 0x01; // e4m3 subnormal 2^-9
    pool[0].gate_scl[3] = 0x07; // e4m3 subnormal 7*2^-9
    pool[0].tensor_scale[0] = 1.0f;
    pool[0].tensor_scale[1] = 1.0f;
    pool[0].tensor_scale[2] = 1.0f;
    for (int i = 0; i < 4; ++i) pool[0].mag_lut[i] = Q3_MAG_LUT[i];
    pool[0].fmt_id = 1;

    // Populate remaining 47 experts deterministically (normal e4m3 scales)
    for (int e = 1; e < NUM_EXPERTS; ++e) {
        std::memcpy(&pool[e], &pool[0], sizeof(Q4Cold3p5ExpertSlot));
        std::memset(pool[e].gate_scl, 0x38, sizeof(pool[e].gate_scl)); // 1.0f
        std::memset(pool[e].up_scl,   0x38, sizeof(pool[e].up_scl));
        std::memset(pool[e].down_scl, 0x38, sizeof(pool[e].down_scl));
    }
    for (int i = 0; i < MAX_M * HIDDEN; ++i) x_in[i] = act_dist(rng);

    // 1. Zero-preserving quantization bias & SiLU down_proj cosine check (§2.3 & BLOCKING-1)
    double w_err_sum = 0.0;
    for (int r = 0; r < HIDDEN; ++r) {
        for (int b = 0; b < INTER / 16; ++b) {
            uint32_t lo; uint16_t hi;
            std::memcpy(&lo, pool[0].down_qlo + r * (INTER / 4) + b * 4, 4);
            std::memcpy(&hi, pool[0].down_qhi + r * (INTER / 8) + b * 2, 2);
            double s = E4M3_UNSIGNED_LUT[pool[0].down_scl[r * (INTER / 16) + b]];
            for (int i = 0; i < 16; ++i) {
                uint32_t c = (lo >> (2 * i)) & 3u;
                double wq = static_cast<double>(Q3_MAG_LUT[c]) * s * (((hi >> i) & 1u) ? -1.0 : 1.0);
                w_err_sum += (wq - static_cast<double>(w_down[r * INTER + b * 16 + i]));
            }
        }
    }
    double mean_bias = w_err_sum / static_cast<double>(HIDDEN * INTER);

    // Non-zero-mean SiLU(N(0,1)) activation test on down_proj (matching §3.3 & BLOCKING-1)
    std::normal_distribution<double> g_silu(0.0, 1.0);
    std::vector<double> silu_in(INTER);
    for (int i = 0; i < INTER; ++i) {
        double g = g_silu(rng);
        silu_in[i] = g / (1.0 + std::exp(-g)); // true SiLU(N(0,1)) non-zero-mean activation
    }
    double dot_xy = 0.0, norm_x = 0.0, norm_y = 0.0;
    for (int r = 0; r < HIDDEN; ++r) {
        double y_fp = 0.0, y_q3 = 0.0;
        for (int b = 0; b < INTER / 16; ++b) {
            uint32_t lo; uint16_t hi;
            std::memcpy(&lo, pool[0].down_qlo + r * (INTER / 4) + b * 4, 4);
            std::memcpy(&hi, pool[0].down_qhi + r * (INTER / 8) + b * 2, 2);
            double s = E4M3_UNSIGNED_LUT[pool[0].down_scl[r * (INTER / 16) + b]];
            for (int i = 0; i < 16; ++i) {
                int k = b * 16 + i;
                uint32_t c = (lo >> (2 * i)) & 3u;
                double wq = static_cast<double>(Q3_MAG_LUT[c]) * s * (((hi >> i) & 1u) ? -1.0 : 1.0);
                y_fp += static_cast<double>(w_down[r * INTER + k]) * silu_in[k];
                y_q3 += wq * silu_in[k];
            }
        }
        dot_xy += y_fp * y_q3;
        norm_x += y_fp * y_fp;
        norm_y += y_q3 * y_q3;
    }
    double silu_cos = dot_xy / (std::sqrt(norm_x) * std::sqrt(norm_y));
    std::printf("NVFP4-source down_proj: mean_bias = %+.6f (gate |bias|<1e-3) | SiLU cos = %.6f (gate >=0.985)\n",
                mean_bias, silu_cos);

    // Spawn 5-core No-SMT worker pool
    JobState st{};
    st.x_in = x_in; st.mid_act = mid_act; st.y_out = y_out;
    std::atomic<int> pin_ok_cnt{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < NUM_CORES; ++i) {
        workers.emplace_back(worker_fn, i, phys_cores[i + 1], &st, &pin_ok_cnt);
    }

    auto run_expert = [&](const Q4Cold3p5ExpertSlot* exp, int M) {
        st.expert = exp;
        st.M = M;
        st.done_phase1.store(0, std::memory_order_relaxed);
        st.done_phase2.store(0, std::memory_order_relaxed);
        st.epoch.fetch_add(1, std::memory_order_release);
        while (st.done_phase2.load(std::memory_order_acquire) < NUM_CORES) _mm_pause();
    };

    // 2. Exact FP64 parity check across M = 1..4 on stress Expert 0
    double max_abs_diff = 0.0;
    int nan_inf_cnt = 0;
    for (int M : {1, 2, 3, 4}) {
        run_expert(&pool[0], M);
        std::vector<double> y_ref;
        scalar_fp64_swiglu_ref(pool[0], x_in, M, y_ref);
        for (int i = 0; i < M * HIDDEN; ++i) {
            if (!std::isfinite(y_out[i])) ++nan_inf_cnt;
            max_abs_diff = std::max(max_abs_diff, std::fabs(static_cast<double>(y_out[i]) - y_ref[i]));
        }
    }
    std::printf("FP64 Parity (M=1..4 incl. 0x7F/0xFF/subnormals): max_abs_diff = %.3e (gate <=1e-4) | NaN/INF = %d\n\n",
                max_abs_diff, nan_inf_cnt);

    // 3. M = 1..6 Cold Sweep (48 experts = 63.38 MiB >> 32 MiB L3, 3 repeats -> median)
    const double pcie_ref_us = (1773568.0 / 14.21e9) * 1e6 + 35.0; // 159.8 us (4.5-bpw H2D ref)
    std::printf("Reference PCIe 4.0 x8 H2D (4.5-bpw 1.691 MiB @ 14.21 GB/s + 35 us) = %.1f us | Gate M=1..4 <= 120.0 us\n",
                pcie_ref_us);

    bool m1_4_pass = true;
    double normal_m4_us = 0.0;
    for (int M : {1, 2, 3, 4, 5, 6}) {
        // Warmup 1 pass
        for (int e = 0; e < NUM_EXPERTS; ++e) run_expert(&pool[e], M);
        double trials[5];
        for (int t = 0; t < 5; ++t) {
            auto t0 = std::chrono::steady_clock::now();
            for (int e = 0; e < NUM_EXPERTS; ++e) run_expert(&pool[e], M);
            auto t1 = std::chrono::steady_clock::now();
            trials[t] = std::chrono::duration<double, std::micro>(t1 - t0).count() / NUM_EXPERTS;
        }
        std::sort(trials, trials + 5);
        double med_us = trials[2];
        double gflops = (6.0 * M * HIDDEN * INTER) / (med_us * 1e3);
        if (M <= 4 && med_us > 120.0) m1_4_pass = false;
        if (M == 4) normal_m4_us = med_us;
        std::printf("M = %d : %6.1f us/expert (min=%5.1f, max=%5.1f) | %6.1f GFLOPs/s | vs PCIe (%.1f us): %s\n",
                    M, med_us, trials[0], trials[4], gflops, pcie_ref_us,
                    (med_us < pcie_ref_us) ? "CPU WINS" : "GPU/PCIe WINS");
    }

    // 4. Subnormal e4m3 scale timing trap test (DEAD_ENDS #28: ratio <= 1.05)
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        for (size_t i = 0; i < sizeof(pool[e].gate_scl); ++i) pool[e].gate_scl[i] = static_cast<uint8_t>((i % 7) + 1);
        for (size_t i = 0; i < sizeof(pool[e].up_scl);   ++i) pool[e].up_scl[i]   = static_cast<uint8_t>((i % 7) + 1);
        for (size_t i = 0; i < sizeof(pool[e].down_scl); ++i) pool[e].down_scl[i] = static_cast<uint8_t>((i % 7) + 1);
    }
    for (int e = 0; e < NUM_EXPERTS; ++e) run_expert(&pool[e], 4);
    double sub_trials[5];
    for (int t = 0; t < 5; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int e = 0; e < NUM_EXPERTS; ++e) run_expert(&pool[e], 4);
        auto t1 = std::chrono::steady_clock::now();
        sub_trials[t] = std::chrono::duration<double, std::micro>(t1 - t0).count() / NUM_EXPERTS;
    }
    std::sort(sub_trials, sub_trials + 5);
    double sub_ratio = sub_trials[2] / normal_m4_us;
    std::printf("\nSubnormal e4m3 (0x01..0x07) M=4: %.1f us vs normal %.1f us -> ratio = %.3f (gate <= 1.050)\n",
                sub_trials[2], normal_m4_us, sub_ratio);

    st.quit.store(true, std::memory_order_release);
    st.epoch.fetch_add(1, std::memory_order_release);
    for (auto& w : workers) w.join();

    bool all_pass = coord_pinned && (pin_ok_cnt.load() == NUM_CORES) && !daz_or_ftz &&
                    (nan_inf_cnt == 0) && (max_abs_diff <= 1e-4) &&
                    (std::fabs(mean_bias) < 1e-3) && (silu_cos >= 0.985) &&
                    m1_4_pass && (sub_ratio <= 1.05);

    std::printf("Worker Pin Verification: %d/%d physical cores | OVERALL GATE 0.8D-CPU: %s\n",
                pin_ok_cnt.load(), NUM_CORES, all_pass ? "PASS" : "FAIL");

    std::free(pool);
    std::free(x_in);
    std::free(mid_act);
    std::free(y_out);
    return all_pass ? 0 : 1;
}
