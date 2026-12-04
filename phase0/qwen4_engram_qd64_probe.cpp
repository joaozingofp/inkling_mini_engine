// Gate 0.8D-IO: Qwen4-35B-A3B QD=48 (M=3 Default) & QD=64 (M=4 A/B) Idle Engram O_DIRECT Probe
// + Q8_0_BLK32 (136 B/row, 30 rows / 4 KiB page) Deduped Gather/Dequant under stock ulimit -l = 8,192 KiB.
//
// Build (STRICT flags per IMPLEMENTATION_PLAN_QWEN4.md §0.4 & §2.1):
//   g++ -Wall -Wextra -Werror -O3 -std=c++20 -march=znver3 -mavx2 -mfma -mf16c -msse4.2 phase0/qwen4_engram_qd64_probe.cpp -luring -lpthread -o phase0/build/qwen4_engram_qd64_probe
// Run:
//   ./phase0/build/qwen4_engram_qd64_probe ./phase0_scratch_q4/engram.bin

#include <fcntl.h>
#include <immintrin.h>
#include <liburing.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static constexpr size_t PAGE_4K          = 4096;
static constexpr size_t MAX_QD           = 64;             // 4 tokens * 16 hashes
static constexpr size_t BUF_BYTES        = MAX_QD * PAGE_4K; // 256 KiB << 8,192 KiB stock ulimit -l
static constexpr size_t ROW_WIDTH        = 128;
static constexpr size_t ROW_STRIDE_Q8_0  = 136;            // 128 B int8 [4x32] + 4 x FP16 (8 B)
static constexpr size_t ROWS_PER_4K_Q8_0 = 30;             // 30 * 136 = 4,080 B + 16 B tail
static constexpr int    WARMUP_TRIALS    = 50;
static constexpr int    BENCH_TRIALS     = 500;

struct MemSnapshot {
    long long cached_kib    = -1;
    long long swap_free_kib = -1;
    long      majflt        = 0;
};

static MemSnapshot sample_mem_stats() {
    MemSnapshot s{};
    std::ifstream f("/proc/meminfo");
    std::string key;
    long long val = 0;
    std::string unit;
    while (f >> key >> val >> unit) {
        if (key == "Cached:")   s.cached_kib    = val;
        if (key == "SwapFree:") s.swap_free_kib = val;
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) s.majflt = ru.ru_majflt;
    return s;
}

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static bool is_safe_file_path(const std::string& p) {
    return !p.empty() && p.rfind("/dev/", 0) != 0;
}

static double fp16_to_fp32_scalar(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
    return static_cast<double>(_mm_cvtss_f32(_mm_cvtph_ps(v)));
}

// Fast AVX2+F16C Q8_0_BLK32 (136 B: 128 B int8 + 4 x FP16) row unpack into float[128]
static inline void unpack_q8_0_blk32_row(const uint8_t* __restrict__ src136,
                                         float* __restrict__ dst128) {
    const int8_t* q = reinterpret_cast<const int8_t*>(src136);
    uint16_t scl_h[4];
    std::memcpy(scl_h, src136 + 128, 8);
    __m128i h4 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scl_h));
    alignas(16) float scl_f[4];
    _mm_store_ps(scl_f, _mm_cvtph_ps(h4));

    for (int blk = 0; blk < 4; ++blk) {
        const __m256 sc = _mm256_broadcast_ss(&scl_f[blk]);
        const int8_t* qb = q + blk * 32;
        float* db = dst128 + blk * 32;
        for (int c = 0; c < 4; ++c) {
            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qb + c * 8));
            __m256 f8  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
            _mm256_storeu_ps(db + c * 8, _mm256_mul_ps(f8, sc));
        }
    }
}

struct Percentiles {
    double p50 = 0, p95 = 0, p99 = 0, mean = 0;
};

static Percentiles compute_percentiles(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) {
        size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())));
        return v[idx];
    };
    double sum = 0.0;
    for (double x : v) sum += x;
    return Percentiles{pct(0.50), pct(0.95), pct(0.99), sum / static_cast<double>(v.size())};
}

// Deterministic 8 bigram + 8 trigram hash params (§1.1 #6)
struct EngramHashParams {
    uint64_t hash_base[16];
    uint64_t hash_size[16];
    uint64_t hash_p1[16];
    uint64_t hash_p2[16];
    uint64_t hash_p3[8];
    uint64_t hash_salt[16];

    explicit EngramHashParams(uint64_t total_rows) {
        uint64_t s = 0x517CC1B727220A95ULL;
        uint64_t base_chunk = total_rows / 16;
        uint64_t acc = 0;
        for (int k = 0; k < 16; ++k) {
            hash_base[k] = acc;
            hash_size[k] = (k == 15) ? (total_rows - acc) : base_chunk;
            acc += hash_size[k];
            hash_p1[k]   = splitmix64(s) | 1ULL;
            hash_p2[k]   = splitmix64(s) | 1ULL;
            hash_salt[k] = splitmix64(s);
            if (k < 8) hash_p3[k] = splitmix64(s) | 1ULL;
        }
    }

    void hash_token(uint32_t c_m2, uint32_t c_m1, uint32_t c_0, uint64_t out_rows[16]) const {
        for (int k = 0; k < 8; ++k) {
            uint64_t h = (static_cast<uint64_t>(c_m1) * hash_p1[k]) ^
                         (static_cast<uint64_t>(c_0)  * hash_p2[k]) ^ hash_salt[k];
            out_rows[k] = hash_base[k] + (h % hash_size[k]);
        }
        for (int k = 0; k < 8; ++k) {
            uint64_t h = (static_cast<uint64_t>(c_m2) * hash_p1[8 + k]) ^
                         (static_cast<uint64_t>(c_m1) * hash_p2[8 + k]) ^
                         (static_cast<uint64_t>(c_0)  * hash_p3[k]) ^ hash_salt[8 + k];
            out_rows[8 + k] = hash_base[8 + k] + (h % hash_size[8 + k]);
        }
    }
};

static Percentiles run_uniform_qd(io_uring& ring, int fd, void* buf, size_t max_pages,
                                  size_t qd, uint64_t seed) {
    std::vector<double> lat_us;
    lat_us.reserve(BENCH_TRIALS);
    uint64_t pages[MAX_QD];

    for (int t = -WARMUP_TRIALS; t < BENCH_TRIALS; ++t) {
        // Generate qd unique random 4 KiB page offsets
        for (size_t i = 0; i < qd; ++i) {
            uint64_t p = 0;
            bool dup = true;
            while (dup) {
                p = splitmix64(seed) % max_pages;
                dup = false;
                for (size_t j = 0; j < i; ++j) {
                    if (pages[j] == p) { dup = true; break; }
                }
            }
            pages[i] = p;
        }

        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < qd; ++i) {
            io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            io_uring_prep_read_fixed(sqe, fd, static_cast<char*>(buf) + i * PAGE_4K,
                                     PAGE_4K, pages[i] * PAGE_4K, 0);
        }
        int sub = io_uring_submit_and_wait(&ring, static_cast<unsigned>(qd));
        if (sub < 0) {
            std::fprintf(stderr, "io_uring_submit_and_wait failed: %d\n", sub);
            std::exit(2);
        }
        for (size_t i = 0; i < qd; ++i) {
            io_uring_cqe* cqe = nullptr;
            int wr = io_uring_wait_cqe(&ring, &cqe);
            if (wr < 0 || cqe->res != static_cast<int>(PAGE_4K)) {
                std::fprintf(stderr, "READ_FIXED CQE error: wr=%d res=%d\n", wr, cqe ? cqe->res : -1);
                std::exit(2);
            }
            io_uring_cqe_seen(&ring, cqe);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (t >= 0) {
            lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    return compute_percentiles(lat_us);
}

struct DedupBenchResult {
    Percentiles total_us;
    Percentiles gather_only_us;
    double avg_unique_pages = 0.0;
};

static DedupBenchResult run_dedup_q8_gather(io_uring& ring, int fd, void* buf, size_t max_pages,
                                            int batch_m, const EngramHashParams& hp, uint64_t seed) {
    alignas(64) static float engram_l1_rows[4][16][ROW_WIDTH];
    std::vector<double> total_lat, gather_lat;
    total_lat.reserve(BENCH_TRIALS);
    gather_lat.reserve(BENCH_TRIALS);
    uint64_t sum_unique = 0;

    // Small Zipfian-like hot token pool + tail tokens to simulate realistic overlapping N-grams
    auto sample_tok = [&]() -> uint32_t {
        uint64_t r = splitmix64(seed);
        if ((r & 3ULL) != 0) return static_cast<uint32_t>(1 + (r % 256));       // common function words
        return static_cast<uint32_t>(257 + ((r >> 8) % 248000));
    };

    for (int t = -WARMUP_TRIALS; t < BENCH_TRIALS; ++t) {
        uint32_t toks[6];
        for (int i = 0; i < 6; ++i) toks[i] = sample_tok();

        auto t0 = std::chrono::steady_clock::now();

        // 1. Hash + Deduplicate by 4 KiB page_idx
        uint64_t unique_pages[MAX_QD];
        uint8_t  gather_u_slot[4][16];
        uint8_t  gather_in_page[4][16];
        size_t   num_unique = 0;

        for (int m = 0; m < batch_m; ++m) {
            uint64_t rows[16];
            hp.hash_token(toks[m], toks[m + 1], toks[m + 2], rows);
            for (int h = 0; h < 16; ++h) {
                uint64_t pg   = (rows[h] / ROWS_PER_4K_Q8_0) % max_pages;
                uint8_t  slot = static_cast<uint8_t>(rows[h] % ROWS_PER_4K_Q8_0);
                size_t found = num_unique;
                for (size_t u = 0; u < num_unique; ++u) {
                    if (unique_pages[u] == pg) { found = u; break; }
                }
                if (found == num_unique) {
                    unique_pages[num_unique++] = pg;
                }
                gather_u_slot[m][h]  = static_cast<uint8_t>(found);
                gather_in_page[m][h] = slot;
            }
        }

        // 2. Submit deduplicated O_DIRECT READ_FIXED batch
        for (size_t u = 0; u < num_unique; ++u) {
            io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            io_uring_prep_read_fixed(sqe, fd, static_cast<char*>(buf) + u * PAGE_4K,
                                     PAGE_4K, unique_pages[u] * PAGE_4K, 0);
        }
        int sub = io_uring_submit_and_wait(&ring, static_cast<unsigned>(num_unique));
        if (sub < 0) { std::fprintf(stderr, "submit error %d\n", sub); std::exit(2); }
        for (size_t u = 0; u < num_unique; ++u) {
            io_uring_cqe* cqe = nullptr;
            io_uring_wait_cqe(&ring, &cqe);
            if (cqe->res != static_cast<int>(PAGE_4K)) {
                std::fprintf(stderr, "dedup CQE error %d\n", cqe->res); std::exit(2);
            }
            io_uring_cqe_seen(&ring, cqe);
        }

        // 3. Gather & unpack Q8_0_BLK32 (136 B/row) into FP32 engram_l1_rows[4][16][128]
        auto tg0 = std::chrono::steady_clock::now();
        for (int m = 0; m < batch_m; ++m) {
            for (int h = 0; h < 16; ++h) {
                const uint8_t* page_ptr = static_cast<const uint8_t*>(buf) +
                                          static_cast<size_t>(gather_u_slot[m][h]) * PAGE_4K;
                const uint8_t* row_ptr  = page_ptr +
                                          static_cast<size_t>(gather_in_page[m][h]) * ROW_STRIDE_Q8_0;
                unpack_q8_0_blk32_row(row_ptr, engram_l1_rows[m][h]);
            }
        }
        _mm_sfence();
        auto t1 = std::chrono::steady_clock::now();

        if (t >= 0) {
            sum_unique += num_unique;
            total_lat.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            gather_lat.push_back(std::chrono::duration<double, std::micro>(t1 - tg0).count());
        }
    }

    // Prevent dead-store elimination
    volatile float sink = engram_l1_rows[0][0][0];
    (void)sink;

    DedupBenchResult res{};
    res.total_us       = compute_percentiles(total_lat);
    res.gather_only_us = compute_percentiles(gather_lat);
    res.avg_unique_pages = static_cast<double>(sum_unique) / static_cast<double>(BENCH_TRIALS);
    return res;
}

static bool verify_q8_0_blk32_unpack_parity() {
    alignas(64) uint8_t raw[ROW_STRIDE_Q8_0];
    alignas(64) float dst[ROW_WIDTH];
    uint64_t s = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < 128; ++i) {
        int v = static_cast<int>(splitmix64(s) % 255) - 127;
        raw[i] = static_cast<uint8_t>(static_cast<int8_t>(v));
    }
    // 4 FP16 block-32 scales: 0.0078125 (0x2000), 0.125 (0x3000), 1.0 (0x3C00), 2^-15 subnormal (0x0200)
    const uint16_t test_scales[4] = {0x2000, 0x3000, 0x3C00, 0x0200};
    std::memcpy(raw + 128, test_scales, 8);
    unpack_q8_0_blk32_row(raw, dst);

    double max_diff = 0.0;
    for (int blk = 0; blk < 4; ++blk) {
        double sc = fp16_to_fp32_scalar(test_scales[blk]);
        for (int i = 0; i < 32; ++i) {
            int idx = blk * 32 + i;
            double ref = static_cast<double>(static_cast<int8_t>(raw[idx])) * sc;
            if (!std::isfinite(dst[idx])) return false;
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(dst[idx]) - ref));
        }
    }
    std::printf("Q8_0_BLK32 AVX2+F16C Unpack Parity (incl. FP16 subnormal 0x0200): max_abs_diff = %.3e (PASS == 0)\n",
                max_diff);
    return max_diff == 0.0;
}

int main(int argc, char** argv) {
    std::string path = (argc >= 2) ? argv[1] : "./phase0_scratch_q4/engram.bin";
    if (!is_safe_file_path(path)) {
        std::fprintf(stderr, "SAFETY ABORT: refusing /dev/ path.\n");
        return 1;
    }

    struct rlimit rl{};
    getrlimit(RLIMIT_MEMLOCK, &rl);
    std::printf("=== Gate 0.8D-IO: Qwen4 Idle Engram QD=48 (M=3) & QD=64 (M=4) + Q8_0_BLK32 Probe ===\n");
    std::printf("File: %s | RLIMIT_MEMLOCK soft = %llu KiB\n",
                path.c_str(), static_cast<unsigned long long>(rl.rlim_cur / 1024ULL));

    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) { std::perror("open(O_RDONLY | O_DIRECT)"); return 1; }

    // Hard-fail if Btrfs chattr +C (FS_NOCOW_FL) is missing (§2.1)
    int fs_flags = 0;
    if (ioctl(fd, FS_IOC_GETFLAGS, &fs_flags) != 0 || !(fs_flags & FS_NOCOW_FL)) {
        std::fprintf(stderr, "[FAIL] FS_NOCOW_FL (chattr +C) is NOT set on %s (flags=0x%x)\n", path.c_str(), fs_flags);
        close(fd);
        return 1;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(1ULL << 30)) {
        std::fprintf(stderr, "[FAIL] Backing file too small (%lld B)\n", static_cast<long long>(st.st_size));
        close(fd);
        return 1;
    }
    const size_t file_bytes = static_cast<size_t>(st.st_size);
    const size_t max_pages  = file_bytes / PAGE_4K;
    std::printf("Verified FS_NOCOW_FL=1 | Size = %.2f GiB (%zu x 4 KiB pages)\n",
                static_cast<double>(file_bytes) / double(1ULL << 30), max_pages);

    if (!verify_q8_0_blk32_unpack_parity()) { close(fd); return 1; }

    void* buf = std::aligned_alloc(PAGE_4K, BUF_BYTES);
    if (!buf) { std::perror("aligned_alloc 256 KiB"); close(fd); return 1; }
    std::memset(buf, 0, BUF_BYTES);

    io_uring ring{};
    io_uring_params params{};
    params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    int ret = io_uring_queue_init_params(128, &ring, &params);
    if (ret < 0) {
        std::fprintf(stderr, "[FAIL] io_uring_queue_init_params failed: %d (%s)\n", ret, std::strerror(-ret));
        std::free(buf);
        close(fd);
        return 1;
    }
    iovec iov{buf, BUF_BYTES};
    ret = io_uring_register_buffers(&ring, &iov, 1);
    if (ret != 0) {
        std::fprintf(stderr, "[FAIL] io_uring_register_buffers(256 KiB) failed: %d (%s) under ulimit -l=%llu KiB\n",
                     ret, std::strerror(-ret), static_cast<unsigned long long>(rl.rlim_cur / 1024ULL));
        io_uring_queue_exit(&ring);
        std::free(buf);
        close(fd);
        return 1;
    }
    std::printf("io_uring SINGLE_ISSUER|DEFER_TASKRUN (SQPOLL=off): READ_FIXED registered 256 KiB (PASS)\n\n");

    MemSnapshot mem_before = sample_mem_stats();

    auto p_qd16 = run_uniform_qd(ring, fd, buf, max_pages, 16, 0x1111222233334444ULL);
    auto p_qd48 = run_uniform_qd(ring, fd, buf, max_pages, 48, 0x5555666677778888ULL);
    auto p_qd64 = run_uniform_qd(ring, fd, buf, max_pages, 64, 0x9999AAAABBBBCCCCULL);

    EngramHashParams hp(max_pages * ROWS_PER_4K_Q8_0);
    auto d_m3 = run_dedup_q8_gather(ring, fd, buf, max_pages, 3, hp, 0xCAFEBABE11112222ULL);
    auto d_m4 = run_dedup_q8_gather(ring, fd, buf, max_pages, 4, hp, 0xDEADBEEF33334444ULL);

    MemSnapshot mem_after = sample_mem_stats();

    io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    std::free(buf);
    close(fd);

    std::printf("Case 0.8D-3  (Control QD=16 IDLE)                : p50 = %7.1f us | p95 = %7.1f us | p99 = %7.1f us\n",
                p_qd16.p50, p_qd16.p95, p_qd16.p99);
    std::printf("Case 0.8D-1a (Default M=3 Uniform QD=48 IDLE)    : p50 = %7.1f us | p95 = %7.1f us | p99 = %7.1f us\n",
                p_qd48.p50, p_qd48.p95, p_qd48.p99);
    std::printf("Case 0.8D-1b (A/B M=4 Uniform QD=64 IDLE)        : p50 = %7.1f us | p95 = %7.1f us | p99 = %7.1f us\n",
                p_qd64.p50, p_qd64.p95, p_qd64.p99);
    std::printf("Case 0.8D-2a (Dedup M=3 avg=%.1f pg + Q8_0 gather): p50 = %7.1f us | p95 = %7.1f us | p99 = %7.1f us (gather p50=%.1f us)\n",
                d_m3.avg_unique_pages, d_m3.total_us.p50, d_m3.total_us.p95, d_m3.total_us.p99, d_m3.gather_only_us.p50);
    std::printf("Case 0.8D-2b (Dedup M=4 avg=%.1f pg + Q8_0 gather): p50 = %7.1f us | p95 = %7.1f us | p99 = %7.1f us (gather p50=%.1f us)\n",
                d_m4.avg_unique_pages, d_m4.total_us.p50, d_m4.total_us.p95, d_m4.total_us.p99, d_m4.gather_only_us.p50);

    const long long cached_delta_kib   = mem_after.cached_kib - mem_before.cached_kib;
    const long long swap_delta_kib     = mem_after.swap_free_kib - mem_before.swap_free_kib;
    const long      majflt_delta       = mem_after.majflt - mem_before.majflt;
    std::printf("\nMemory Audit: Cached delta = %+lld KiB (<16384 KiB) | SwapFree delta = %+lld KiB (==0) | majflt = %ld (==0)\n",
                cached_delta_kib, swap_delta_kib, majflt_delta);

    bool mem_ok   = (cached_delta_kib < 16384) && (swap_delta_kib == 0) && (majflt_delta == 0);
    bool ctrl_ok  = (p_qd16.p50 <= 350.0);
    bool hard_48  = (p_qd48.p50 <= 600.0) && (p_qd48.p95 <= 900.0) && (p_qd48.p99 <= 1250.0);
    bool hard_64  = (p_qd64.p50 <= 750.0) && (p_qd64.p95 <= 1100.0) && (p_qd64.p99 <= 1500.0);
    bool soft_ok  = (p_qd48.p50 <= 1500.0) && (p_qd64.p50 <= 1500.0) && (p_qd64.p99 <= 4000.0);

    const char* verdict = "HARD FAIL";
    int rc = 1;
    if (mem_ok && hard_48 && hard_64) {
        verdict = "HARD PASS";
        rc = 0;
    } else if (mem_ok && soft_ok) {
        verdict = "SOFT PASS (Mitigable w/ 128-256 MiB RAM hot-Ngram LRU)";
        rc = 0;
    }
    std::printf("Control QD=16 <=350us: %s | 0.8D-1a (QD=48) HARD: %s | 0.8D-1b (QD=64) HARD: %s\n",
                ctrl_ok ? "PASS" : "WARN", hard_48 ? "PASS" : "MISS", hard_64 ? "PASS" : "MISS");
    std::printf("OVERALL GATE 0.8D-IO: %s\n", verdict);
    return rc;
}
