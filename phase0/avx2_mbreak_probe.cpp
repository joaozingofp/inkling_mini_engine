#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <thread>
#include <vector>

static double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

// Single-ymm vpshufb LUT for signed 2*e2m1 -> int8 -> int32 -> float32 (exact Battle #3 kernel!)
// e2m1 values * 2 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
alignas(32) static const int8_t E2M1_2X_LUT[32] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// Benchmark 1 full SwiGLU NVFP4 expert (3 matrices: Gate 1152x2304, Up 1152x2304, Down 2304x1152 = 7,962,624 weights = 4.273 MiB)
// across M tokens on 5 physical Zen 3 cores (Cores 1..5, NO SMT) vs 10 SMT threads!
static void gemv_nvfp4_slice(const uint8_t* w_nib, const float* w_scl, const float* x, float* y,
                             int row_start, int row_end, int K, int M) {
    const __m256i lut = _mm256_load_si256((const __m256i*)E2M1_2X_LUT);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const int k_bytes = K / 2;   // 2 nibbles/byte
    const int k_blks  = K / 16;  // 1 scale per 16 weights

    // Register-tile up to M_reg=4 tokens at a time (16-ymm AVX2 limit [Battle #3])
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mb = std::min(4, M - m0);
        for (int r = row_start; r < row_end; ++r) {
            const uint8_t* wr = w_nib + (size_t)r * k_bytes;
            const float*   sr = w_scl + (size_t)r * k_blks;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            // Process 16 weights (8 bytes -> 2 x 8 fp32) per step
            for (int k = 0; k < K; k += 16) {
                // Load 8 bytes = 16 nibbles
                uint64_t raw8;
                memcpy(&raw8, wr + (k >> 1), 8);
                __m128i lo8 = _mm_and_si128(_mm_cvtsi64_si128((long long)raw8), _mm_set1_epi8(0x0F));
                __m128i hi8 = _mm_and_si128(_mm_srli_epi16(_mm_cvtsi64_si128((long long)raw8), 4), _mm_set1_epi8(0x0F));
                __m128i i16 = _mm_unpacklo_epi8(lo8, hi8); // 16 nibbles in order
                __m128i v16 = _mm_shuffle_epi8(_mm256_castsi256_si128(lut), i16);

                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
                __m256 sc = _mm256_set1_ps(sr[k >> 4]);
                w0 = _mm256_mul_ps(w0, sc);
                w1 = _mm256_mul_ps(w1, sc);

                const float* x0 = x + (size_t)(m0 + 0) * K + k;
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0), acc0);
                acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + 8), acc0);
                if (mb > 1) {
                    const float* x1 = x + (size_t)(m0 + 1) * K + k;
                    acc1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1), acc1);
                    acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + 8), acc1);
                }
                if (mb > 2) {
                    const float* x2 = x + (size_t)(m0 + 2) * K + k;
                    acc2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2), acc2);
                    acc2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + 8), acc2);
                }
                if (mb > 3) {
                    const float* x3 = x + (size_t)(m0 + 3) * K + k;
                    acc3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3), acc3);
                    acc3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + 8), acc3);
                }
            }
            auto hsum = [](__m256 v) {
                __m128 l = _mm256_castps256_ps128(v);
                __m128 h = _mm256_extractf128_ps(v, 1);
                __m128 s = _mm_add_ps(l, h);
                s = _mm_hadd_ps(s, s);
                s = _mm_hadd_ps(s, s);
                return _mm_cvtss_f32(s);
            };
            y[(size_t)(m0 + 0) * (row_end) + r] = hsum(acc0);
            if (mb > 1) y[(size_t)(m0 + 1) * (row_end) + r] = hsum(acc1);
            if (mb > 2) y[(size_t)(m0 + 2) * (row_end) + r] = hsum(acc2);
            if (mb > 3) y[(size_t)(m0 + 3) * (row_end) + r] = hsum(acc3);
        }
    }
    (void)mask_lo;
}

int main() {
    // 1. Measure 5-core No-SMT DDR4 streaming read bandwidth on 128 MiB buffer (exceeds 32 MB L3!)
    const size_t ddr_sz = 128ull * 1024 * 1024;
    uint8_t* ddr_buf = nullptr;
    if (posix_memalign((void**)&ddr_buf, 2 * 1024 * 1024, ddr_sz) != 0) return 1;
    memset(ddr_buf, 0x33, ddr_sz);

    auto measure_ddr4 = [&](int nthreads, bool no_smt) {
        std::vector<std::thread> ts;
        size_t chunk = ddr_sz / nthreads;
        volatile uint64_t sink = 0;
        auto run = [&]() {
            ts.clear();
            for (int t = 0; t < nthreads; ++t) {
                ts.emplace_back([&, t]() {
                    cpu_set_t cs; CPU_ZERO(&cs);
                    CPU_SET(no_smt ? (t + 1) : (t % 12), &cs);
                    sched_setaffinity(0, sizeof(cs), &cs);
                    const __m256i* p = (const __m256i*)(ddr_buf + t * chunk);
                    size_t n = chunk / 32;
                    __m256i acc = _mm256_setzero_si256();
                    for (int rep = 0; rep < 8; ++rep) {
                        for (size_t i = 0; i < n; ++i) acc = _mm256_xor_si256(acc, _mm256_load_si256(p + i));
                    }
                    sink ^= (uint64_t)_mm256_extract_epi64(acc, 0);
                });
            }
            for (auto& th : ts) th.join();
        };
        run(); // warmup
        double t0 = now_us();
        run();
        double dt = now_us() - t0;
        double gbps = ((double)ddr_sz * 8.0) / (dt * 1e3);
        printf("  5600X DDR4 Read (%2d threads, %-6s): %6.2f ms -> %5.2f GB/s\n",
               nthreads, no_smt ? "No-SMT" : "SMT", dt / 1e3, gbps);
    };

    printf("==========================================================\n");
    printf("TEST 5: RYZEN 5 5600X DDR4 ROOF & COLD NVFP4 EXPERT M-SWEEP\n");
    printf("==========================================================\n");
    measure_ddr4(5, true);
    measure_ddr4(6, false);
    measure_ddr4(10, false);

    // 2. Cold NVFP4 SwiGLU expert (16 distinct cold copies = 68.4 MiB > 32 MiB L3!)
    // Gate+Up: N=2304, K=2304 (5.308M wts); Down: N=2304, K=1152 (2.654M wts) -> total 7.962M wts
    const int n_cold = 16;
    const size_t gu_nib_sz = 2304ull * (2304 / 2);
    const size_t gu_scl_sz = 2304ull * (2304 / 16) * 4;
    const size_t dn_nib_sz = 2304ull * (1152 / 2);
    const size_t dn_scl_sz = 2304ull * (1152 / 16) * 4;
    std::vector<uint8_t> gu_nib(n_cold * gu_nib_sz, 0x35), dn_nib(n_cold * dn_nib_sz, 0x24);
    std::vector<float> gu_scl(n_cold * (gu_scl_sz / 4), 0.125f), dn_scl(n_cold * (dn_scl_sz / 4), 0.125f);
    std::vector<float> x_in(20 * 2304, 0.5f), mid(20 * 2304, 0.0f), y_out(20 * 2304, 0.0f);

    // Measured PCIe 4.0 x8 H2D transfer for 4.273 MiB expert @ 14.21 GB/s = 315 us + ~35 us submit/launch = ~350 us
    const double pcie_h2d_us = (4481024.0 / (14.21 * 1e9)) * 1e6 + 35.0;
    printf("  Reference: 4.273 MiB NVFP4 PCIe H2D @ measured 14.21 GB/s (+35 us launch) = %.1f us\n", pcie_h2d_us);

    int Ms[] = {1, 2, 3, 4, 6, 8, 10, 12, 16};
    for (int M : Ms) {
        double t0 = now_us();
        std::thread ts[5];
        for (int t = 0; t < 5; ++t) {
            int r0 = (2304 * t) / 5;
            int r1 = (2304 * (t + 1)) / 5;
            ts[t] = std::thread([&, t, r0, r1]() {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t + 1, &cs);
                sched_setaffinity(0, sizeof(cs), &cs);
                for (int e = 0; e < n_cold; ++e) {
                    const uint8_t* gn = gu_nib.data() + e * gu_nib_sz;
                    const float*   gs = gu_scl.data() + e * (gu_scl_sz / 4);
                    const uint8_t* dn = dn_nib.data() + e * dn_nib_sz;
                    const float*   ds = dn_scl.data() + e * (dn_scl_sz / 4);
                    gemv_nvfp4_slice(gn, gs, x_in.data(), (float*)mid.data(), r0, r1, 2304, M);
                    gemv_nvfp4_slice(dn, ds, mid.data(), (float*)y_out.data(), r0, r1, 1152, M);
                }
            });
        }
        for (int t = 0; t < 5; ++t) ts[t].join();
        double per_exp_us = (now_us() - t0) / n_cold;
        double gflops = (2.0 * 7962624.0 * M) / (per_exp_us * 1e3);
        printf("  M=%2d (5c No-SMT AVX2 cold NVFP4): %6.1f us/expert (%5.1f GFLOPs/s) | vs PCIe H2D: %s\n",
               M, per_exp_us, gflops, per_exp_us < pcie_h2d_us ? "CPU WINS" : "GPU/PCIe WINS");
    }

    free(ddr_buf);
    return 0;
}
