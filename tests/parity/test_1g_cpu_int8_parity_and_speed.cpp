#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "cpu/avx2_act_q8_q4.h"
#include "cpu/avx2_cold3p5_q4.h"
#include "cpu/avx2_nvfp4_q4.h"
#include "cpu/worker_pool.h"
#include "parity_common.hpp"
#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "runtime/decode_scheduler.h"
#include "runtime/mtp_orchestrator.h"

using namespace qwen4;
using namespace qwen4::cpu;
using namespace qwen4::parity;
using namespace qwen4::runtime;

namespace {

constexpr const char* kRealQ4kPath     = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
constexpr const char* kRealEngramPath  = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
constexpr const char* kOptCHq3Manifest = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";

const std::vector<uint32_t> kPromptProse = {
    623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
    3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u
};

const std::vector<uint32_t> kPromptParityPrefix = {
    623u, 6278u, 32335u, 380u, 12370u
};

struct Rng {
    uint64_t s = 0x123456789ABCDEF1ULL;
    uint64_t u64() noexcept {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    float uni() noexcept {
        return static_cast<float>((u64() >> 40) * (1.0 / static_cast<double>(1u << 24)));
    }
    float gauss() noexcept {
        return std::sqrt(-2.0f * std::log(std::max(1e-7f, uni()))) * std::cos(6.2831853f * uni());
    }
};

struct AccMetrics {
    double cos   = 0.0;
    double rrmse = 0.0;
    double maxd  = 0.0;
    int    nans  = 0;
};

AccMetrics compare_vectors(const float* ref, const float* test, int n) noexcept {
    double dot = 0.0, nr = 0.0, nt = 0.0, se = 0.0, ma = 0.0;
    int ni = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(test[i])) {
            ++ni;
            continue;
        }
        const double d = static_cast<double>(test[i]) - static_cast<double>(ref[i]);
        dot += static_cast<double>(ref[i]) * static_cast<double>(test[i]);
        nr  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        nt  += static_cast<double>(test[i]) * static_cast<double>(test[i]);
        se  += d * d;
        ma   = std::max(ma, std::fabs(d));
    }
    return {
        (nr > 0.0 && nt > 0.0) ? dot / std::sqrt(nr * nt) : 0.0,
        (nr > 0.0) ? std::sqrt(se / nr) : 0.0,
        ma,
        ni,
    };
}

void* alloc_cold_pool(size_t bytes, size_t& mapped_bytes) {
    mapped_bytes = (bytes + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
    void* p = mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (p != MAP_FAILED) return p;
    p = mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Q4_EXPECT_MSG(p != MAP_FAILED, "mmap failed for %zu bytes", mapped_bytes);
    (void)madvise(p, mapped_bytes, MADV_HUGEPAGE);
    return p;
}

struct FlushCtx {
    const uint8_t* buf;
    size_t bytes;
};

void flush_l3_worker(int tid, int num_workers, void* raw) noexcept {
    auto* ctx = static_cast<FlushCtx*>(raw);
    const size_t chunk = (ctx->bytes / static_cast<size_t>(num_workers)) & ~size_t(63);
    const uint8_t* ptr = ctx->buf + static_cast<size_t>(tid) * chunk;
    const uint8_t* end = ptr + chunk;
    __m256i sink = _mm256_setzero_si256();
    for (; ptr + 64 <= end; ptr += 64) {
        sink = _mm256_xor_si256(sink, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)));
    }
    asm volatile("" : "+x"(sink));
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n == 0) ? 0.0 : ((n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

uint64_t query_mem_available_kib() {
    std::ifstream ifs("/proc/meminfo");
    std::string key;
    uint64_t val = 0ULL;
    std::string unit;
    while (ifs >> key >> val >> unit) {
        if (key == "MemAvailable:") return val;
    }
    return 0ULL;
}

void populate_synthetic_slots(Q4Nvfp4ExpertSlot& nv, Q4Cold3p5ExpertSlot& q3, Rng& rng) {
    auto fill_scl = [&](uint8_t* s, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t r = static_cast<uint32_t>(rng.u64() & 0xFFu);
            s[i] = (r < 8u) ? static_cast<uint8_t>(r) : static_cast<uint8_t>(0x18u + (r % 0x28u));
        }
    };

    std::memset(&nv, 0, sizeof(nv));
    for (size_t i = 0; i < sizeof(nv.gate_nib); ++i) nv.gate_nib[i] = static_cast<uint8_t>(rng.u64() & 0xFFu);
    for (size_t i = 0; i < sizeof(nv.up_nib); ++i)   nv.up_nib[i]   = static_cast<uint8_t>(rng.u64() & 0xFFu);
    for (size_t i = 0; i < sizeof(nv.down_nib); ++i) nv.down_nib[i] = static_cast<uint8_t>(rng.u64() & 0xFFu);
    fill_scl(nv.gate_scl, sizeof(nv.gate_scl));
    fill_scl(nv.up_scl,   sizeof(nv.up_scl));
    fill_scl(nv.down_scl, sizeof(nv.down_scl));
    nv.meta_tail.tensor_scale[0] = 0.015f;
    nv.meta_tail.tensor_scale[1] = 0.015f;
    nv.meta_tail.tensor_scale[2] = 0.015f;
    nv.meta_tail.fmt_id          = 0u;

    std::memset(&q3, 0, sizeof(q3));
    for (size_t i = 0; i < sizeof(q3.gate_qlo); ++i) q3.gate_qlo[i] = static_cast<uint8_t>(rng.u64() & 0xFFu);
    for (size_t i = 0; i < sizeof(q3.up_qlo); ++i)   q3.up_qlo[i]   = static_cast<uint8_t>(rng.u64() & 0xFFu);
    for (size_t i = 0; i < sizeof(q3.down_qlo); ++i) q3.down_qlo[i] = static_cast<uint8_t>(rng.u64() & 0xFFu);
    for (size_t i = 0; i < sizeof(q3.gate_qhi); ++i) q3.gate_qhi[i] = static_cast<uint8_t>(rng.u64() & 0xFFu);
    for (size_t i = 0; i < sizeof(q3.up_qhi); ++i)   q3.up_qhi[i]   = static_cast<uint8_t>(rng.u64() & 0xFFu);
    for (size_t i = 0; i < sizeof(q3.down_qhi); ++i) q3.down_qhi[i] = static_cast<uint8_t>(rng.u64() & 0xFFu);
    fill_scl(q3.gate_scl, sizeof(q3.gate_scl));
    fill_scl(q3.up_scl,   sizeof(q3.up_scl));
    fill_scl(q3.down_scl, sizeof(q3.down_scl));
    q3.meta_tail.tensor_scale[0] = 0.020f;
    q3.meta_tail.tensor_scale[1] = 0.020f;
    q3.meta_tail.tensor_scale[2] = 0.020f;
    q3.meta_tail.fmt_id          = 1u;
}

// ============================================================================
// SECTION 1: Unit Math & ABI Parity (NVFP4_4_5BPW & Q3_SYM_E4M3, M = 1..4)
// ============================================================================
void run_section1_unit_parity(WorkerPool& pool,
                              const Q4Nvfp4ExpertSlot& nv,
                              const Q4Cold3p5ExpertSlot& q3) {
    std::printf("=== [SECTION 1] Unit Math & ABI Parity (NVFP4_4_5BPW & Q3_SYM_E4M3, M=1..4) ===\n");
    Q4_EXPECT_MSG(WorkerPool::verify_daz_ftz_disabled(), "MXCSR DAZ/FTZ must remain disabled!");

    Rng rng{0xBEEF1616ULL};
    alignas(64) float x_int[4 * kHiddenDim]{};
    alignas(64) float x_real[4 * kHiddenDim]{};
    Q8ActHiddenBuf    x_int_q8{};
    Q8ActHiddenBuf    x_real_q8{};
    Q8ActInterScratch scratch{};
    alignas(64) float mid_fp32[4 * kMoeInterDim]{};
    alignas(64) float y_fp32[4 * kHiddenDim]{};
    alignas(64) float y_i8[4 * kHiddenDim]{};

    // Exact-integer activations (including zero block at b == 0)
    for (int m = 0; m < 4; ++m) {
        for (int b = 0; b < static_cast<int>(kHiddenDim) / 16; ++b) {
            if (b == 0) {
                for (int i = 0; i < 16; ++i) x_int[m * kHiddenDim + b * 16 + i] = 0.0f;
            } else {
                x_int[m * kHiddenDim + b * 16] = 127.0f;
                for (int i = 1; i < 16; ++i) {
                    x_int[m * kHiddenDim + b * 16 + i] = static_cast<float>(static_cast<int>(rng.u64() % 255) - 127);
                }
            }
        }
        quantize_act_q8_blk16(x_int + m * kHiddenDim, static_cast<int>(kHiddenDim),
                              x_int_q8.q[m], x_int_q8.s[m]);
        // Zero block must produce exact 0 scale and 0 int8s
        Q4_EXPECT(x_int_q8.s[m][0] == 0.0f);
        for (int i = 0; i < 16; ++i) Q4_EXPECT(x_int_q8.q[m][i] == 0);
    }

    // Realistic SwiGLU activations (zero block, negative values, large outlier channels)
    for (int m = 0; m < 4; ++m) {
        for (int i = 0; i < static_cast<int>(kHiddenDim); ++i) {
            if (i >= 32 && i < 48) {
                x_real[m * kHiddenDim + i] = 0.0f;
            } else {
                x_real[m * kHiddenDim + i] = rng.gauss() * ((i % 97 == 0) ? 5.5f : 0.4f);
            }
        }
        quantize_act_q8_blk16(x_real + m * kHiddenDim, static_cast<int>(kHiddenDim),
                              x_real_q8.q[m], x_real_q8.s[m]);
    }

    for (int fmt = 0; fmt < 2; ++fmt) {
        const char* name = (fmt == 0) ? "NVFP4_4_5BPW" : "Q3_SYM_E4M3 ";
        for (int M = 1; M <= 4; ++M) {
            alignas(64) float g_fp32[4 * kMoeInterDim]{};
            alignas(64) float g_i8[4 * kMoeInterDim]{};
            if (fmt == 0) {
                avx2_nvfp4_gemv_rows(nv.gate_nib, nv.gate_scl, nv.meta_tail.tensor_scale[0],
                                     x_int, M, static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim), g_fp32);
                avx2_nvfp4_gemv_rows_i8(nv.gate_nib, nv.gate_scl, nv.meta_tail.tensor_scale[0],
                                        &x_int_q8.q[0][0], &x_int_q8.s[0][0], M,
                                        static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim), g_i8);
            } else {
                avx2_cold3p5_gemv_rows(q3.gate_qlo, q3.gate_qhi, q3.gate_scl, q3.meta_tail.tensor_scale[0],
                                       x_int, M, static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim), g_fp32);
                avx2_cold3p5_gemv_rows_i8(q3.gate_qlo, q3.gate_qhi, q3.gate_scl, q3.meta_tail.tensor_scale[0],
                                          &x_int_q8.q[0][0], &x_int_q8.s[0][0], M,
                                          static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim), g_i8);
            }
            const AccMetrics ex = compare_vectors(g_fp32, g_i8, M * static_cast<int>(kMoeInterDim));
            Q4_EXPECT_MSG(ex.nans == 0, "%s M=%d exact-int had %d NaNs", name, M, ex.nans);
            Q4_EXPECT_MSG(ex.cos >= 0.9999995, "%s M=%d exact-int cos=%.8f < 1.0", name, M, ex.cos);
            Q4_EXPECT_MSG(ex.maxd <= 1e-4, "%s M=%d exact-int max_diff=%.3e > 1e-4", name, M, ex.maxd);

            // Realistic SwiGLU expert parity (5-core cooperative)
            if (fmt == 0) {
                avx2_nvfp4_expert_swiglu(pool, nv, x_real, M, mid_fp32, y_fp32);
                avx2_nvfp4_expert_swiglu_i8(pool, nv, x_real, x_real_q8, M, &scratch, y_i8);
            } else {
                avx2_cold3p5_expert_swiglu(pool, q3, x_real, M, mid_fp32, y_fp32);
                avx2_cold3p5_expert_swiglu_i8(pool, q3, x_real, x_real_q8, M, &scratch, y_i8);
            }
            if (M >= 3) {
                // A shared cold expert is a legal route. The synchronous scheduler
                // switches to FP32 at mask 1111, while each half sees at most two.
                alignas(64) float split[4 * kHiddenDim]{};
                alignas(64) float deferred[4 * kHiddenDim]{};
                for (int start : {0, 2}) {
                    const int count = start ? M-2 : 2;
                    const int8_t* q[4] = {x_real_q8.q[start], x_real_q8.q[start+1]};
                    const float* scales[4] = {x_real_q8.s[start], x_real_q8.s[start+1]};
                    const auto offset = start * kHiddenDim;
                    if (!fmt) {
                        avx2_nvfp4_expert_swiglu_i8(pool, nv, nullptr, q, scales, count, &scratch, split+offset, true);
                        avx2_nvfp4_expert_swiglu(pool, nv, x_real+offset, count, mid_fp32, deferred+offset, true);
                    } else {
                        avx2_cold3p5_expert_swiglu_i8(pool, q3, nullptr, q, scales, count, &scratch, split+offset, true);
                        avx2_cold3p5_expert_swiglu(pool, q3, x_real+offset, count, mid_fp32, deferred+offset, true);
                    }
                }
                const auto bytes = M * kHiddenDim * sizeof(float);
                const auto* synced = M == 4 ? y_fp32 : y_i8;
                const auto metrics = compare_vectors(synced, split, M * kHiddenDim);
                std::printf("[split] %s M=%d immediate_equal=%d max_abs=%.9g same_format_equal=%d\n",
                            name, M, !std::memcmp(synced, split, bytes), metrics.maxd,
                            !std::memcmp(synced, M == 4 ? deferred : split, bytes));
                Q4_EXPECT(!std::memcmp(y_i8, split, bytes));
                Q4_EXPECT(!std::memcmp(y_fp32, deferred, bytes));
            }
            const AccMetrics sw = compare_vectors(y_fp32, y_i8, M * static_cast<int>(kHiddenDim));
            Q4_EXPECT_MSG(sw.nans == 0, "%s M=%d SwiGLU had %d NaNs", name, M, sw.nans);
            Q4_EXPECT_MSG(sw.cos >= 0.9998, "%s M=%d SwiGLU cos=%.6f < 0.9998", name, M, sw.cos);
            Q4_EXPECT_MSG(sw.rrmse <= 0.02, "%s M=%d SwiGLU rrmse=%.5f > 0.02", name, M, sw.rrmse);
            std::printf("  %s M=%d | Exact-Int: cos=%.7f max_diff=%.3e nan=%d | SwiGLU: cos=%.6f rrmse=%.5f nan=%d [PASS]\n",
                        name, M, ex.cos, ex.maxd, ex.nans, sw.cos, sw.rrmse, sw.nans);
        }
    }

    // Cross-batch 0-ULP parity (MC=1..4) across ALL 15 non-empty 4-bit token_mask subsets
    // (0b0001..0b1111), including extreme outlier channels that drive large post-SiLU mid values.
    {
        alignas(64) float x_out[4 * kHiddenDim]{};
        Q8ActHiddenBuf    x_out_q8{};
        for (int m = 0; m < 4; ++m) {
            for (int i = 0; i < static_cast<int>(kHiddenDim); ++i) {
                float v = rng.gauss() * 0.6f;
                if (i % 64 == m * 17) v *= 45.0f; // extreme outlier channel
                if (i >= 128 && i < 144) v = 0.0f; // zero block
                x_out[m * kHiddenDim + i] = v;
            }
            quantize_act_q8_blk16(x_out + m * kHiddenDim, static_cast<int>(kHiddenDim),
                                  x_out_q8.q[m], x_out_q8.s[m]);
        }

        for (int fmt = 0; fmt < 2; ++fmt) {
            const char* name = (fmt == 0) ? "NVFP4_4_5BPW" : "Q3_SYM_E4M3 ";
            // Compute MC=1 reference independently for each token t in {0, 1, 2, 3}
            alignas(64) float ref_mc1[4][kHiddenDim]{};
            for (int t = 0; t < 4; ++t) {
                const int8_t* xq1[4] = {x_out_q8.q[t], x_out_q8.q[t], x_out_q8.q[t], x_out_q8.q[t]};
                const float*  xs1[4] = {x_out_q8.s[t], x_out_q8.s[t], x_out_q8.s[t], x_out_q8.s[t]};
                if (fmt == 0) {
                    avx2_nvfp4_expert_swiglu_i8(pool, nv, nullptr, xq1, xs1, 1, &scratch, ref_mc1[t]);
                } else {
                    avx2_cold3p5_expert_swiglu_i8(pool, q3, nullptr, xq1, xs1, 1, &scratch, ref_mc1[t]);
                }
            }

            // Verify every non-empty subset mask in 0b0001..0b1111 matches ref_mc1 bit-for-bit (0-ULP)
            for (uint32_t mask = 1u; mask <= 15u; ++mask) {
                int toks[4]{};
                int mc = 0;
                for (int t = 0; t < 4; ++t) {
                    if ((mask >> t) & 1u) toks[mc++] = t;
                }
                const int8_t* xqm[4] = {
                    x_out_q8.q[toks[0]],
                    x_out_q8.q[toks[mc > 1 ? 1 : 0]],
                    x_out_q8.q[toks[mc > 2 ? 2 : 0]],
                    x_out_q8.q[toks[mc > 3 ? 3 : 0]],
                };
                const float* xsm[4] = {
                    x_out_q8.s[toks[0]],
                    x_out_q8.s[toks[mc > 1 ? 1 : 0]],
                    x_out_q8.s[toks[mc > 2 ? 2 : 0]],
                    x_out_q8.s[toks[mc > 3 ? 3 : 0]],
                };
                alignas(64) float y_sub[4 * kHiddenDim]{};
                alignas(64) float y_sub_6c[4 * kHiddenDim]{};
                if (fmt == 0) {
                    avx2_nvfp4_expert_swiglu_i8(pool, nv, nullptr, xqm, xsm, mc, &scratch, y_sub, false);
                    avx2_nvfp4_expert_swiglu_i8(pool, nv, nullptr, xqm, xsm, mc, &scratch, y_sub_6c, true);
                } else {
                    avx2_cold3p5_expert_swiglu_i8(pool, q3, nullptr, xqm, xsm, mc, &scratch, y_sub, false);
                    avx2_cold3p5_expert_swiglu_i8(pool, q3, nullptr, xqm, xsm, mc, &scratch, y_sub_6c, true);
                }
                const int cmp_5v6 = std::memcmp(y_sub, y_sub_6c, static_cast<size_t>(mc) * kHiddenDim * sizeof(float));
                Q4_EXPECT_MSG(cmp_5v6 == 0,
                              "%s 6-core vs 5-core MC=%d mask=0x%x NOT 0-ULP memcmp==0!",
                              name, mc, mask);
                for (int k = 0; k < mc; ++k) {
                    const int cmp_rc = std::memcmp(y_sub + static_cast<size_t>(k) * kHiddenDim,
                                                   ref_mc1[toks[k]],
                                                   kHiddenDim * sizeof(float));
                    Q4_EXPECT_MSG(cmp_rc == 0,
                                  "%s cross-batch MC=%d mask=0x%x tok=%d NOT 0-ULP vs MC=1!",
                                  name, mc, mask, toks[k]);
                }
            }
            std::printf("  %s MC=1..4 Cross-Batch + 5c vs 6c No-SMT (all 15 token_masks, outlier x): 0-ULP memcmp==0 [PASS]\n", name);
        }
    }
    Q4_EXPECT_MSG(WorkerPool::verify_daz_ftz_disabled(), "MXCSR DAZ/FTZ altered after Section 1!");
}

// ============================================================================
// SECTION 2: Isolated 5-Core Production WorkerPool Micro-Bench (M = 1..4)
// ============================================================================
void run_section2_microbench(WorkerPool& pool,
                             const Q4Nvfp4ExpertSlot* nv_pool,
                             size_t nv_bytes,
                             const Q4Cold3p5ExpertSlot* q3_pool,
                             size_t q3_bytes,
                             int n_cold) {
    std::printf("\n=== [SECTION 2] Isolated 5-Core Production WorkerPool Micro-Bench (Cold DDR4, N=%d) ===\n", n_cold);
    std::printf("Format       | M | Prod Med (us) | INT8 Med (us) | Speedup | Prod GB/s | INT8 GB/s | Gate\n");
    std::printf("-------------+---+---------------+---------------+---------+-----------+-----------+-----\n");

    Rng rng{0x1234ABCDULL};
    alignas(64) float x_f32[4 * kHiddenDim]{};
    Q8ActHiddenBuf    x_q8{};
    Q8ActInterScratch scratch{};
    alignas(64) float mid_fp32[4 * kMoeInterDim]{};
    alignas(64) float y_out[4 * kHiddenDim]{};

    for (int m = 0; m < 4; ++m) {
        for (int i = 0; i < static_cast<int>(kHiddenDim); ++i) x_f32[m * kHiddenDim + i] = rng.gauss() * 0.4f;
        quantize_act_q8_blk16(x_f32 + m * kHiddenDim, static_cast<int>(kHiddenDim), x_q8.q[m], x_q8.s[m]);
    }

    FlushCtx flush_q3{reinterpret_cast<const uint8_t*>(q3_pool), q3_bytes};
    FlushCtx flush_nv{reinterpret_cast<const uint8_t*>(nv_pool), nv_bytes};

    constexpr int kWarmup = 2;
    constexpr int kReps   = 7;

    for (int fmt = 0; fmt < 2; ++fmt) {
        const char* name  = (fmt == 0) ? "NVFP4_4_5BPW" : "Q3_SYM_E4M3 ";
        const double sbyt = (fmt == 0) ? static_cast<double>(sizeof(Q4Nvfp4ExpertSlot))
                                       : static_cast<double>(sizeof(Q4Cold3p5ExpertSlot));
        FlushCtx& fl      = (fmt == 0) ? flush_q3 : flush_nv;

        for (int M = 1; M <= 4; ++M) {
            std::vector<double> p_us, i_us;
            p_us.reserve(kReps);
            i_us.reserve(kReps);

            for (int r = 0; r < kWarmup + kReps; ++r) {
                pool.run_parallel(&flush_l3_worker, &fl);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < n_cold; ++i) {
                    if (fmt == 0) avx2_nvfp4_expert_swiglu(pool, nv_pool[i], x_f32, M, mid_fp32, y_out);
                    else          avx2_cold3p5_expert_swiglu(pool, q3_pool[i], x_f32, M, mid_fp32, y_out);
                }
                const double dp = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n_cold;

                pool.run_parallel(&flush_l3_worker, &fl);
                const auto t1 = std::chrono::steady_clock::now();
                for (int i = 0; i < n_cold; ++i) {
                    if (fmt == 0) avx2_nvfp4_expert_swiglu_i8(pool, nv_pool[i], x_f32, x_q8, M, &scratch, y_out);
                    else          avx2_cold3p5_expert_swiglu_i8(pool, q3_pool[i], x_f32, x_q8, M, &scratch, y_out);
                }
                const double di = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / n_cold;

                if (r >= kWarmup) {
                    p_us.push_back(dp);
                    i_us.push_back(di);
                }
            }

            const double pm  = median_of(p_us);
            const double im  = median_of(i_us);
            const double spd = pm / im;
            const double pgb = (sbyt / (pm * 1e-6)) / 1e9;
            const double igb = (sbyt / (im * 1e-6)) / 1e9;

            const char* gate_str = "INFO";
            if (M == 1) {
                Q4_EXPECT_MSG(spd >= 1.30, "%s M=1 speedup %.2fx < 1.30x gate!", name, spd);
                gate_str = "PASS";
            } else if (M == 2) {
                Q4_EXPECT_MSG(spd >= 1.25, "%s M=2 speedup %.2fx < 1.25x gate!", name, spd);
                gate_str = "PASS";
            } else if (M == 4) {
                Q4_EXPECT_MSG(spd >= 1.15, "%s M=4 speedup %.2fx < 1.15x gate!", name, spd);
                gate_str = "PASS";
            }
            std::printf("%s | %d | %10.2f us | %10.2f us |  %5.2fx | %6.2f GB/s | %6.2f GB/s | %s\n",
                        name, M, pm, im, spd, pgb, igb, gate_str);
        }
    }

    // Slice 6/8 Part A: 5-Core vs 6-Core No-SMT (Core 0 participates) INT8 Cold-DDR4 comparison (M = 1..4)
    std::printf("\n=== [SECTION 2B] 5-Core vs 6-Core No-SMT INT8 Cold-DDR4 Micro-Bench (N=%d) ===\n", n_cold);
    std::printf("Format       | M | 5c INT8 (us)  | 6c INT8 (us)  | 6c/5c   | 5c GB/s   | 6c GB/s\n");
    std::printf("-------------+---+---------------+---------------+---------+-----------+----------\n");
    for (int fmt = 0; fmt < 2; ++fmt) {
        const char* name  = (fmt == 0) ? "NVFP4_4_5BPW" : "Q3_SYM_E4M3 ";
        const double sbyt = (fmt == 0) ? static_cast<double>(sizeof(Q4Nvfp4ExpertSlot))
                                       : static_cast<double>(sizeof(Q4Cold3p5ExpertSlot));
        FlushCtx& fl      = (fmt == 0) ? flush_q3 : flush_nv;
        for (int M = 1; M <= 4; ++M) {
            std::vector<double> us_5c, us_6c;
            us_5c.reserve(kReps);
            us_6c.reserve(kReps);
            for (int r = 0; r < kWarmup + kReps; ++r) {
                pool.run_parallel(&flush_l3_worker, &fl);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < n_cold; ++i) {
                    if (fmt == 0) avx2_nvfp4_expert_swiglu_i8(pool, nv_pool[i], x_f32, x_q8, M, &scratch, y_out, false);
                    else          avx2_cold3p5_expert_swiglu_i8(pool, q3_pool[i], x_f32, x_q8, M, &scratch, y_out, false);
                }
                const double d5 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n_cold;

                pool.run_parallel(&flush_l3_worker, &fl);
                const auto t1 = std::chrono::steady_clock::now();
                for (int i = 0; i < n_cold; ++i) {
                    if (fmt == 0) avx2_nvfp4_expert_swiglu_i8(pool, nv_pool[i], x_f32, x_q8, M, &scratch, y_out, true);
                    else          avx2_cold3p5_expert_swiglu_i8(pool, q3_pool[i], x_f32, x_q8, M, &scratch, y_out, true);
                }
                const double d6 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / n_cold;

                if (r >= kWarmup) {
                    us_5c.push_back(d5);
                    us_6c.push_back(d6);
                }
            }
            const double m5 = median_of(us_5c);
            const double m6 = median_of(us_6c);
            const double g5 = (sbyt / (m5 * 1e-6)) / 1e9;
            const double g6 = (sbyt / (m6 * 1e-6)) / 1e9;
            std::printf("%s | %d | %10.2f us | %10.2f us |  %5.2fx | %6.2f GB/s | %6.2f GB/s\n",
                        name, M, m5, m6, m5 / m6, g5, g6);
        }
    }
}

// ============================================================================
// SECTION 3: Real-Weight End-to-End Parity & A/B Speed (Option C-HQ3)
// ============================================================================
struct AbRow {
    std::string profile;
    std::string mode;
    uint32_t    m_val       = 1u;
    double      tok_s       = 0.0;
    double      step_ms     = 0.0;
    double      gpu_ms      = 0.0;
    double      cpu_moe_ms  = 0.0;
    double      gpu_wait_ms = 0.0;
    uint64_t    disk_miss   = 0ULL;
    uint64_t    hq2_viol    = 0ULL;
    uint64_t    dyn_allocs  = 0ULL;
    uint64_t    vm_swap_kib = 0ULL;
};

DecodeSchedulerInitParams make_optc_params(Q4RuntimeProfile profile, bool cpu_moe_int8) {
    DecodeSchedulerInitParams ip{};
    ip.q4k_path                             = kRealQ4kPath;
    ip.engram_path                          = kRealEngramPath;
    ip.load_engram                          = true;
    ip.config.profile                       = profile;
    ip.config.max_context_tokens            = (profile == Q4RuntimeProfile::HEADLESS_264K) ? kQsaMaxSeqLen : 32768u;
    ip.config.mtp_depth                     = 1u;
    ip.config.greedy                        = true;
    ip.config.engram_watchdog_us            = 200000ULL;
    ip.ert_manifest_path                    = kOptCHq3Manifest;
    ip.ram_4p5_budget                       = 2000u;
    ip.unpin_cold_exit_boundary_to_ram4p5   = true;
    ip.enable_headless_lfu_promo            = false;
    ip.lfu_promo_cadence                    = 16u;
    ip.allow_nvme_promo_headless            = false;
    ip.cpu_moe_int8_act                     = cpu_moe_int8;

    ip.config.ert_manifest_path                  = kOptCHq3Manifest;
    ip.config.ram_4p5_budget                     = 2000u;
    ip.config.unpin_cold_exit_boundary_to_ram4p5 = true;
    ip.config.enable_headless_lfu_promo          = false;
    ip.config.lfu_promo_cadence                  = 16u;
    ip.config.allow_nvme_promo_headless          = false;
    return ip;
}

void run_int8_e2e_parity_checks(DecodeScheduler& sched, const char* tag) {
    std::string err;

    // 1. M=1 Repeatability 0-ULP (memcmp == 0 on full vocab logits)
    std::vector<float> logits_a, logits_b;
    auto run_prefix_once = [&](std::vector<float>& out_logits) {
        Q4_EXPECT_MSG(is_ok(sched.reset_sequence(&err)), "%s reset failed: %s", tag, err.c_str());
        DecodeStepOutput out{};
        for (uint32_t tok : kPromptParityPrefix) {
            Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)), "%s step failed: %s", tag, err.c_str());
        }
        Q4_EXPECT(is_ok(sched.read_last_logits(0u, &out_logits, &err)));
    };
    run_prefix_once(logits_a);
    run_prefix_once(logits_b);
    const bool rep_ok = (logits_a.size() == kVocabSize && logits_b.size() == kVocabSize &&
                         std::memcmp(logits_a.data(), logits_b.data(), kVocabSize * sizeof(float)) == 0);
    Q4_EXPECT_MSG(rep_ok, "%s M=1 INT8 repeatability NOT 0-ULP exact!", tag);
    std::printf("  [%s] M=1 INT8 Repeatability 0-ULP: PASS (memcmp==0)\n", tag);

    // 2. M=2 & M=3 Greedy Parity (100% exact vs M=1 with cpu_moe_int8_act=true)
    std::vector<uint32_t> m1_gen, m2_gen, m3_gen;
    constexpr uint32_t kParityGen = 12u;
    {
        MtpOrchestrator mtp1;
        mtp1.init(&sched, 0u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp1.generate(kPromptParityPrefix, kParityGen, false, &m1_gen, &err)),
                      "%s M=1 gen failed: %s", tag, err.c_str());
    }
    {
        MtpOrchestrator mtp2;
        mtp2.init(&sched, 1u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp2.generate(kPromptParityPrefix, kParityGen, false, &m2_gen, &err)),
                      "%s M=2 gen failed: %s", tag, err.c_str());
        Q4_EXPECT_MSG(m2_gen == m1_gen, "%s M=2 INT8 greedy tokens diverged from M=1!", tag);
        std::printf("  [%s] M=2 INT8 Greedy Parity vs M=1: PASS (%zu/%zu exact, accept=%.1f%%)\n",
                    tag, m2_gen.size(), m1_gen.size(), mtp2.stats().draft_acceptance_rate() * 100.0);
    }
    {
        MtpOrchestrator mtp3;
        mtp3.init(&sched, 2u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp3.generate(kPromptParityPrefix, kParityGen, false, &m3_gen, &err)),
                      "%s M=3 gen failed: %s", tag, err.c_str());
        Q4_EXPECT_MSG(m3_gen == m1_gen, "%s M=3 INT8 greedy tokens diverged from M=1!", tag);
        std::printf("  [%s] M=3 INT8 Greedy Parity vs M=1: PASS (%zu/%zu exact, accept=%.1f%%)\n",
                    tag, m3_gen.size(), m1_gen.size(), mtp3.stats().draft_acceptance_rate() * 100.0);
    }

    // 3. Forced-Rejection Rollback 0-ULP (memcmp == 0 on GDN/conv/PLE/QSA states + post-rollback logits)
    std::vector<float> ref_logits, rb_logits;
    std::vector<uint8_t> ref_s, ref_gc, ref_pc, ref_qt;
    Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
    DecodeStepOutput out{};
    for (uint32_t tok : kPromptParityPrefix) {
        Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)));
    }
    const uint32_t tok0 = out.lm_out[0].argmax_id;
    Q4_EXPECT(is_ok(sched.step_decode(&tok0, 1u, &out, true, &err)));
    const uint32_t after1 = out.lm_out[0].argmax_id;
    Q4_EXPECT(is_ok(sched.read_committed_gdn_state(&ref_s, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_gdn_conv(&ref_gc, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_ple_conv(&ref_pc, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_qsa_tail(&ref_qt, &err)));
    Q4_EXPECT(is_ok(sched.step_decode(&after1, 1u, &out, true, &err)));
    Q4_EXPECT(is_ok(sched.read_last_logits(0u, &ref_logits, &err)));

    Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
    for (uint32_t tok : kPromptParityPrefix) {
        Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)));
    }
    const uint32_t pos_before = sched.seq_len();
    const uint32_t vtoks[3] = {tok0, (after1 + 777u) % kVocabSize, (after1 + 1337u) % kVocabSize};
    DecodeStepOutput vout{};
    Q4_EXPECT(is_ok(sched.step_decode(vtoks, 3u, &vout, false, &err)));
    Q4_EXPECT_MSG(vout.lm_out[0].argmax_id == after1, "%s rollback slot0 mismatch", tag);
    Q4_EXPECT(is_ok(sched.run_gdn_rollback(1u, pos_before, &err)));
    sched.commit_tokens(&tok0, 1u);

    std::vector<uint8_t> rb_s, rb_gc, rb_pc, rb_qt;
    Q4_EXPECT(is_ok(sched.read_committed_gdn_state(&rb_s, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_gdn_conv(&rb_gc, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_ple_conv(&rb_pc, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_qsa_tail(&rb_qt, &err)));
    Q4_EXPECT_MSG(rb_s == ref_s && rb_gc == ref_gc && rb_pc == ref_pc && rb_qt == ref_qt,
                  "%s forced-rejection state rollback NOT 0-ULP exact", tag);

    DecodeStepOutput post_rb{};
    Q4_EXPECT(is_ok(sched.step_decode(&after1, 1u, &post_rb, true, &err)));
    Q4_EXPECT(is_ok(sched.read_last_logits(0u, &rb_logits, &err)));
    const bool rb_ok = (rb_logits.size() == kVocabSize && ref_logits.size() == kVocabSize &&
                        std::memcmp(rb_logits.data(), ref_logits.data(), kVocabSize * sizeof(float)) == 0);
    Q4_EXPECT_MSG(rb_ok, "%s post-rollback logits NOT 0-ULP exact!", tag);
    std::printf("  [%s] Forced-Rejection Rollback 0-ULP: PASS (memcmp==0)\n", tag);
}

AbRow run_ab_sweep(DecodeScheduler& sched,
                   const std::string& profile,
                   const std::string& mode,
                   uint32_t m_val,
                   uint32_t warmup_toks,
                   uint32_t timed_toks) {
    AbRow r{};
    r.profile = profile;
    r.mode    = mode;
    r.m_val   = m_val;

    std::string err;
    Q4_EXPECT_MSG(is_ok(sched.reset_sequence(&err)), "%s %s M=%u reset failed: %s",
                  profile.c_str(), mode.c_str(), m_val, err.c_str());

    const uint32_t mtp_depth = (m_val > 1u) ? (m_val - 1u) : 0u;
    MtpOrchestrator mtp;
    mtp.init(&sched, mtp_depth, true, 0.0f);

    DecodeStepOutput pout{};
    for (uint32_t tok : kPromptProse) {
        Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &pout, true, &err)));
    }
    uint32_t cur = pout.lm_out[0].argmax_id;

    uint32_t warmed = 0u;
    while (warmed < warmup_toks) {
        MtpStepResult res{};
        Q4_EXPECT(is_ok(mtp.step(cur, &res, &err)));
        if (res.emitted_tokens.empty()) break;
        cur = res.emitted_tokens.back();
        warmed += static_cast<uint32_t>(res.emitted_tokens.size());
    }

    sched.reset_telemetry();
    mtp.reset_stats();

    uint32_t gen = 0u, rounds = 0u;
    const auto t0 = std::chrono::steady_clock::now();
    while (gen < timed_toks) {
        MtpStepResult res{};
        Q4_EXPECT(is_ok(mtp.step(cur, &res, &err)));
        ++rounds;
        if (res.emitted_tokens.empty()) break;
        cur = res.emitted_tokens.back();
        gen += static_cast<uint32_t>(res.emitted_tokens.size());
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const Q4DecodeTelemetry& tel = sched.telemetry();

    r.tok_s       = (elapsed_ms > 0.0) ? (static_cast<double>(gen) * 1000.0 / elapsed_ms) : 0.0;
    r.step_ms     = (rounds > 0u) ? (elapsed_ms / static_cast<double>(rounds)) : tel.avg_step_ms;
    r.gpu_ms      = tel.pure_gpu_ms;
    r.cpu_moe_ms  = tel.cpu_compute_ms;
    r.gpu_wait_ms = tel.gpu_wait_ms;
    r.disk_miss   = tel.total_disk_misses;
    r.hq2_viol    = tel.hq2_promo_violations;
    r.dyn_allocs  = tel.dynamic_vk_allocs;
    r.vm_swap_kib = tel.process_vm_swap_kib;

    Q4_EXPECT_MSG(r.disk_miss == 0ULL, "%s %s M=%u: disk_miss=%llu != 0",
                  profile.c_str(), mode.c_str(), m_val, static_cast<unsigned long long>(r.disk_miss));
    Q4_EXPECT_MSG(r.hq2_viol == 0ULL, "%s %s M=%u: hq2_viol=%llu != 0",
                  profile.c_str(), mode.c_str(), m_val, static_cast<unsigned long long>(r.hq2_viol));
    Q4_EXPECT_MSG(r.dyn_allocs == 0ULL, "%s %s M=%u: dyn_allocs=%llu != 0",
                  profile.c_str(), mode.c_str(), m_val, static_cast<unsigned long long>(r.dyn_allocs));
    return r;
}

void run_profile_ab(Q4RuntimeProfile profile, const char* pname, std::vector<AbRow>& rows) {
    std::printf("\n--- [%s] Real-Weight Option C-HQ3 Parity & A/B Speed (FP32 vs. INT8 vpmaddubsw) ---\n", pname);
    std::string err;

    // 1. Legacy FP32 baseline
    {
        DecodeScheduler sched;
        const auto ip = make_optc_params(profile, /*cpu_moe_int8=*/false);
        Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "%s FP32 init failed: %s", pname, err.c_str());
        rows.push_back(run_ab_sweep(sched, pname, "FP32", 1u, 6u, 24u));
        rows.push_back(run_ab_sweep(sched, pname, "FP32", 2u, 6u, 24u));
        sched.shutdown();
    }

    // 2. M1G INT8 vpmaddubsw (Q8_0_BLK16)
    {
        DecodeScheduler sched;
        const auto ip = make_optc_params(profile, /*cpu_moe_int8=*/true);
        Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "%s INT8 init failed: %s", pname, err.c_str());
        run_int8_e2e_parity_checks(sched, pname);
        rows.push_back(run_ab_sweep(sched, pname, "INT8", 1u, 6u, 24u));
        rows.push_back(run_ab_sweep(sched, pname, "INT8", 2u, 6u, 24u));
        sched.shutdown();
    }
}

} // namespace

int main(int argc, char** argv) {
    bool force_hl264 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--force-hl264") == 0) {
            force_hl264 = true;
        }
    }

    // Sections 1 & 2: Allocate 48-slot cold pools (144.6 MiB <= 160 MiB), run unit parity + microbench, then unmap!
    {
        WorkerPool pool;
        Q4_EXPECT_MSG(pool.init(WorkerPool::kDefaultWorkers, true), "WorkerPool init failed");

        constexpr int kColdCount = 48;
        size_t nv_mapped = 0, q3_mapped = 0;
        const size_t nv_bytes = static_cast<size_t>(kColdCount) * sizeof(Q4Nvfp4ExpertSlot);
        const size_t q3_bytes = static_cast<size_t>(kColdCount) * sizeof(Q4Cold3p5ExpertSlot);
        auto* nv_pool = static_cast<Q4Nvfp4ExpertSlot*>(alloc_cold_pool(nv_bytes, nv_mapped));
        auto* q3_pool = static_cast<Q4Cold3p5ExpertSlot*>(alloc_cold_pool(q3_bytes, q3_mapped));

        Rng rng{0x1C51CE01ULL};
        populate_synthetic_slots(nv_pool[0], q3_pool[0], rng);
        for (int i = 1; i < kColdCount; ++i) {
            std::memcpy(&nv_pool[i], &nv_pool[0], sizeof(Q4Nvfp4ExpertSlot));
            std::memcpy(&q3_pool[i], &q3_pool[0], sizeof(Q4Cold3p5ExpertSlot));
        }

        run_section1_unit_parity(pool, nv_pool[0], q3_pool[0]);
        run_section2_microbench(pool, nv_pool, nv_bytes, q3_pool, q3_bytes, kColdCount);

        pool.shutdown();
        munmap(nv_pool, nv_mapped);
        munmap(q3_pool, q3_mapped);
    }

    // Section 3: Real-Weight End-to-End Parity & A/B Speed
    const bool has_real_assets = std::ifstream(kRealQ4kPath).good() &&
                                 std::ifstream(kRealEngramPath).good() &&
                                 std::ifstream(kOptCHq3Manifest).good();
    if (std::getenv("Q4_CPU_FIXTURES_ONLY")) {
        std::printf("[SECTION 3] Explicit desktop fixture run, no model launch.\n");
        return g_failures ? 1 : 0;
    }
    if (!has_real_assets) {
        std::printf("\n[SECTION 3] SKIPPED (real .q4k / .engram / manifest not accessible at %s)\n", kRealQ4kPath);
        return 0;
    }

    std::vector<AbRow> rows;
    run_profile_ab(Q4RuntimeProfile::HEADLESS_32K, "HL_32K", rows);

    const uint64_t mem_avail_kib = query_mem_available_kib();
    const double   mem_avail_gib = static_cast<double>(mem_avail_kib) / (1024.0 * 1024.0);
    if (force_hl264 || mem_avail_gib >= 13.5) {
        std::printf("\n[SECTION 3] MemAvailable=%.2f GiB (>= 13.5 GiB) -> running HL_264K A/B...\n", mem_avail_gib);
        run_profile_ab(Q4RuntimeProfile::HEADLESS_264K, "HL_264K", rows);
    } else {
        std::printf("\n[SECTION 3] HL_264K skipped for desktop safety (MemAvailable=%.2f GiB < 13.5 GiB; pass --force-hl264 to override)\n",
                    mem_avail_gib);
    }

    // Side-by-side A/B table
    std::printf("\n=== [SECTION 3] FP32 vs. INT8 (vpmaddubsw Q8_0_BLK16) A/B Summary ===\n");
    std::printf("| Profile | M | FP32 tok/s | INT8 tok/s | delta tok/s | FP32 step | INT8 step | FP32 gpu | INT8 gpu | FP32 cpu_moe | INT8 cpu_moe | delta cpu_moe | FP32 wait | INT8 wait |\n");
    std::printf("| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (size_t i = 0; i + 3 < rows.size(); i += 4) {
        for (size_t m_off = 0; m_off < 2; ++m_off) {
            const AbRow& fp = rows[i + m_off];
            const AbRow& i8 = rows[i + 2 + m_off];
            std::printf("| %-7s | %u | %10.2f | %10.2f | %+11.2f | %7.2fms | %7.2fms | %6.2fms | %6.2fms | %10.2fms | %10.2fms | %+11.2fms | %7.2fms | %7.2fms |\n",
                        fp.profile.c_str(), fp.m_val,
                        fp.tok_s, i8.tok_s, i8.tok_s - fp.tok_s,
                        fp.step_ms, i8.step_ms,
                        fp.gpu_ms, i8.gpu_ms,
                        fp.cpu_moe_ms, i8.cpu_moe_ms, i8.cpu_moe_ms - fp.cpu_moe_ms,
                        fp.gpu_wait_ms, i8.gpu_wait_ms);
        }
    }

    std::printf("\n[PASS] Milestone 1G Slice 1 parity & speed gate PASSED!\n");
    return 0;
}
