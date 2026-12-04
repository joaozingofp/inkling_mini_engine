// Build: g++ -O3 -std=c++20 -march=znver3 -mavx2 -mfma -mf16c phase0/qwen4_avx2_probe.cpp -lpthread -o phase0/qwen4_avx2_probe
// Run:   ./phase0/qwen4_avx2_probe

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static constexpr int HIDDEN      = 2048;
static constexpr int INTER       = 512;
static constexpr int NUM_CORES   = 5;   // Cores 1..5 No-SMT (Core 0 = coordinator)
static constexpr int NUM_EXPERTS = 48;  // 48 * 1.691 MiB = 81.2 MiB >> 32 MiB Zen 3 L3
static constexpr int MAX_M       = 6;

struct alignas(64) Qwen4ExpertSlot {
    uint8_t gate_nib[INTER * (HIDDEN / 2)];
    uint8_t up_nib  [INTER * (HIDDEN / 2)];
    uint8_t down_nib[HIDDEN * (INTER / 2)];
    uint8_t gate_scl[INTER * (HIDDEN / 16)];
    uint8_t up_scl  [INTER * (HIDDEN / 16)];
    uint8_t down_scl[HIDDEN * (INTER / 16)];
    uint8_t meta_tail[4096];
};
static_assert(sizeof(Qwen4ExpertSlot) == 1773568);

alignas(64) static float E4M3_LUT[256];
alignas(64) static float E2M1_F32[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

static void init_e4m3_lut() {
    for (int b = 0; b < 256; ++b) {
        int mag = b & 0x7F;
        if (mag == 0x7F) { E4M3_LUT[b] = 0.0f; continue; }
        int e = (mag >> 3) & 0xF;
        int m = mag & 0x7;
        float v = (e == 0) ? (float(m) * std::ldexp(1.0f, -9))
                           : ((1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7));
        E4M3_LUT[b] = (b & 0x80) ? -v : v;
    }
}

// Fast block-16 NVFP4 dot product over m_cnt in [1..4] vectors held in YMM accumulators
static inline void dot_row_m4(const uint8_t* nib, const uint8_t* scl,
                              const float* const x_ptrs[4], int m_cnt, int K, float out[4]) {
    const __m128i lut_lo_bytes = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    int blocks = K / 16;
    for (int b = 0; b < blocks; ++b) {
        // Unpack 8 bytes -> 16 signed half-steps (exact 2x e2m1) via vpshufb, then widen to 2x8 FP32
        __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib + b * 8));
        __m128i lo_n = _mm_and_si128(raw8, mask_lo);
        __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_lo);
        __m128i sh_lo = _mm_shuffle_epi8(lut_lo_bytes, lo_n);
        __m128i sh_hi = _mm_shuffle_epi8(lut_lo_bytes, hi_n);
        __m128i packed16 = _mm_unpacklo_epi8(sh_lo, sh_hi); // 16 interleaved int8 = 2 * e2m1

        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed16));
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(packed16, 8)));

        __m256 sc = _mm256_set1_ps(0.5f * E4M3_LUT[scl[b]]); // 0.5x compensates 2x e2m1 LUT
        w0 = _mm256_mul_ps(w0, sc);
        w1 = _mm256_mul_ps(w1, sc);

        int off = b * 16;
        acc0 = _mm256_fmadd_ps(w0, _mm256_load_ps(x_ptrs[0] + off), acc0);
        acc0 = _mm256_fmadd_ps(w1, _mm256_load_ps(x_ptrs[0] + off + 8), acc0);
        if (m_cnt > 1) {
            acc1 = _mm256_fmadd_ps(w0, _mm256_load_ps(x_ptrs[1] + off), acc1);
            acc1 = _mm256_fmadd_ps(w1, _mm256_load_ps(x_ptrs[1] + off + 8), acc1);
        }
        if (m_cnt > 2) {
            acc2 = _mm256_fmadd_ps(w0, _mm256_load_ps(x_ptrs[2] + off), acc2);
            acc2 = _mm256_fmadd_ps(w1, _mm256_load_ps(x_ptrs[2] + off + 8), acc2);
        }
        if (m_cnt > 3) {
            acc3 = _mm256_fmadd_ps(w0, _mm256_load_ps(x_ptrs[3] + off), acc3);
            acc3 = _mm256_fmadd_ps(w1, _mm256_load_ps(x_ptrs[3] + off + 8), acc3);
        }
    }

    auto hsum = [](__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    out[0] = hsum(acc0);
    if (m_cnt > 1) out[1] = hsum(acc1);
    if (m_cnt > 2) out[2] = hsum(acc2);
    if (m_cnt > 3) out[3] = hsum(acc3);
}

struct JobState {
    const Qwen4ExpertSlot* expert = nullptr;
    const float* x_in = nullptr;
    float* mid_act = nullptr;
    float* y_out = nullptr;
    int M = 1;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done_phase1{0};
    std::atomic<int> done_phase2{0};
    std::atomic<bool> quit{false};
};

static void pin_to_core(int core_id) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(core_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void worker_fn(int tid, JobState* st) {
    pin_to_core(tid + 1); // Cores 1..5 No-SMT
    uint64_t seen = 0;

    int g_beg = (INTER * tid) / NUM_CORES;
    int g_end = (INTER * (tid + 1)) / NUM_CORES;
    int d_beg = (HIDDEN * tid) / NUM_CORES;
    int d_end = (HIDDEN * (tid + 1)) / NUM_CORES;

    while (true) {
        while (st->epoch.load(std::memory_order_acquire) == seen) {
            if (st->quit.load(std::memory_order_relaxed)) return;
            _mm_pause();
        }
        seen = st->epoch.load(std::memory_order_relaxed);
        if (st->quit.load(std::memory_order_relaxed)) return;

        const auto* e = st->expert;
        int M = st->M;

        // Phase 1: Gate + Up + SiLU (tiled in M_reg = 4 chunks)
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mc = std::min(4, M - m0);
            const float* xp[4] = {
                st->x_in + (m0 + 0) * HIDDEN,
                st->x_in + (m0 + (mc > 1 ? 1 : 0)) * HIDDEN,
                st->x_in + (m0 + (mc > 2 ? 2 : 0)) * HIDDEN,
                st->x_in + (m0 + (mc > 3 ? 3 : 0)) * HIDDEN
            };
            for (int r = g_beg; r < g_end; ++r) {
                float gv[4], uv[4];
                dot_row_m4(e->gate_nib + r * (HIDDEN / 2), e->gate_scl + r * (HIDDEN / 16), xp, mc, HIDDEN, gv);
                dot_row_m4(e->up_nib   + r * (HIDDEN / 2), e->up_scl   + r * (HIDDEN / 16), xp, mc, HIDDEN, uv);
                for (int k = 0; k < mc; ++k) {
                    float sig = 1.0f / (1.0f + std::exp(-gv[k]));
                    st->mid_act[(m0 + k) * INTER + r] = (gv[k] * sig) * uv[k];
                }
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
            for (int r = d_beg; r < d_end; ++r) {
                float dv[4];
                dot_row_m4(e->down_nib + r * (INTER / 2), e->down_scl + r * (INTER / 16), mp, mc, INTER, dv);
                for (int k = 0; k < mc; ++k) st->y_out[(m0 + k) * HIDDEN + r] = dv[k];
            }
        }
        st->done_phase2.fetch_add(1, std::memory_order_release);
    }
}

int main() {
    pin_to_core(0);
    init_e4m3_lut();

    auto* pool = static_cast<Qwen4ExpertSlot*>(
        std::aligned_alloc(64, NUM_EXPERTS * sizeof(Qwen4ExpertSlot)));
    std::memset(pool, 0x35, NUM_EXPERTS * sizeof(Qwen4ExpertSlot));
    for (int i = 0; i < NUM_EXPERTS; ++i) {
        std::memset(pool[i].gate_scl, 0x38, sizeof(pool[i].gate_scl)); // 1.0 in e4m3
        std::memset(pool[i].up_scl,   0x38, sizeof(pool[i].up_scl));
        std::memset(pool[i].down_scl, 0x38, sizeof(pool[i].down_scl));
    }

    auto* x_in    = static_cast<float*>(std::aligned_alloc(64, MAX_M * HIDDEN * sizeof(float)));
    auto* mid_act = static_cast<float*>(std::aligned_alloc(64, MAX_M * INTER  * sizeof(float)));
    auto* y_out   = static_cast<float*>(std::aligned_alloc(64, MAX_M * HIDDEN * sizeof(float)));
    for (int i = 0; i < MAX_M * HIDDEN; ++i) x_in[i] = 0.01f * float((i % 17) - 8);

    JobState st{};
    st.x_in = x_in; st.mid_act = mid_act; st.y_out = y_out;
    std::vector<std::thread> workers;
    for (int i = 0; i < NUM_CORES; ++i) workers.emplace_back(worker_fn, i, &st);

    const double pcie_ref_us = (double(sizeof(Qwen4ExpertSlot)) / 14.21e9) * 1e6 + 35.0;
    std::printf("=== Phase 0.8B: Qwen4 2048x512 (1.691 MiB) 5-Core No-SMT AVX2 M-Sweep ===\n");
    std::printf("Reference PCIe 4.0 x8 H2D @ 14.21 GB/s + 35 us launch = %.1f us\n\n", pcie_ref_us);

    for (int M : {1, 2, 3, 4, 5, 6}) {
        st.M = M;
        auto t0 = std::chrono::steady_clock::now();
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            st.expert = &pool[e];
            st.done_phase1.store(0, std::memory_order_relaxed);
            st.done_phase2.store(0, std::memory_order_relaxed);
            st.epoch.fetch_add(1, std::memory_order_release);
            while (st.done_phase2.load(std::memory_order_acquire) < NUM_CORES) _mm_pause();
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / NUM_EXPERTS;
        double gflops = (6.0 * M * HIDDEN * INTER) / (us * 1e3);
        std::printf("M = %d : %6.1f us/expert | %6.1f GFLOPs/s | vs PCIe (%.1f us): %s\n",
                    M, us, gflops, pcie_ref_us, (us < pcie_ref_us) ? "CPU WINS" : "GPU/PCIe WINS");
    }

    st.quit.store(true, std::memory_order_release);
    st.epoch.fetch_add(1, std::memory_order_release);
    for (auto& w : workers) w.join();
    free(pool); free(x_in); free(mid_act); free(y_out);
    return 0;
}
