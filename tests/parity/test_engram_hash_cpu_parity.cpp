#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "engram_packer.h"
#include "io/engram_io.h"
#include "io/uring_pool.h"
#include "parity_common.hpp"
#include "qwen4/engram_format.h"
#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/rebar_abi.h"

using namespace qwen4;
using namespace qwen4::io;
using namespace qwen4::parity;

namespace fs = std::filesystem;

namespace {

void test_shift_right_ignore_eos() {
    // Sequence with EOS=248044 at start, middle, consecutive, end, plus token 0 (NOT EOS!)
    const uint32_t eos = kEosTokenId;
    const std::vector<uint32_t> seq = {
        10u, 0u, 20u, eos, 30u, 40u, 50u, eos, eos, 60u, 0u, 70u
    };
    const size_t n = seq.size();

    for (uint32_t shift = 0; shift <= 2u; ++shift) {
        std::vector<uint32_t> dut(n, 0u);
        engram_shift_right_ignore_eos(seq.data(), n, shift, dut.data(), eos);

        // Independent exact reference matching modeling_qwen4_moe.py:_shift_right_ignore_eos
        std::vector<uint32_t> ref(n, eos);
        int64_t prev_eos = -1;
        for (size_t i = 0; i < n; ++i) {
            const int64_t seg_start = prev_eos + 1;
            const int64_t pos_in_seg = static_cast<int64_t>(i) - seg_start;
            if (shift == 0u) {
                ref[i] = seq[i];
            } else if (pos_in_seg >= static_cast<int64_t>(shift) &&
                       static_cast<int64_t>(i) >= static_cast<int64_t>(shift)) {
                ref[i] = seq[i - shift];
            } else {
                ref[i] = eos;
            }
            if (seq[i] == eos) {
                prev_eos = static_cast<int64_t>(i);
            }
        }

        for (size_t i = 0; i < n; ++i) {
            Q4_EXPECT_MSG(dut[i] == ref[i],
                          "shift=%u idx=%zu: dut=%u ref=%u", shift, i, dut[i], ref[i]);
        }
    }

    // Explicitly verify token 0 did NOT trigger a reset at index 2 (shift=1 sees 0, shift=2 sees 10)
    std::vector<uint32_t> s1(n), s2(n);
    engram_shift_right_ignore_eos(seq.data(), n, 1u, s1.data(), eos);
    engram_shift_right_ignore_eos(seq.data(), n, 2u, s2.data(), eos);
    Q4_EXPECT(s1[2] == 0u);
    Q4_EXPECT(s2[2] == 10u);
    // Right after EOS at index 3: index 4 has shift=1 -> EOS, shift=2 -> EOS
    Q4_EXPECT(s1[4] == eos);
    Q4_EXPECT(s2[4] == eos);
    // Index 5 has shift=1 -> 30, shift=2 -> EOS
    Q4_EXPECT(s1[5] == 30u);
    Q4_EXPECT(s2[5] == eos);
    // Index 6 has shift=1 -> 40, shift=2 -> 30
    Q4_EXPECT(s1[6] == 40u);
    Q4_EXPECT(s2[6] == 30u);
}

void test_upstream_prime_mod_hash_parity() {
    const EngramHashTables tbl = EngramHashTables::make_upstream_default(kEngramDefaultNumRows);

    // Cross-check tables against Milestone 1A packer defaults
    EngramFileHeader hdr{};
    hdr.eos_token_id = kEosTokenId;
    hdr.num_rows = kEngramDefaultNumRows;
    packer::fill_default_engram_hash_tables(kEngramDefaultNumRows,
                                            hdr.hash_base, hdr.hash_size,
                                            hdr.hash_p1, hdr.hash_p2,
                                            hdr.hash_p3, hdr.hash_salt);

    for (uint32_t h = 0; h < 16u; ++h) {
        Q4_EXPECT(tbl.hash_base[h] == hdr.hash_base[h]);
        Q4_EXPECT(tbl.hash_size[h] == hdr.hash_size[h]);
        Q4_EXPECT(tbl.hash_p1[h] == hdr.hash_p1[h]);
        Q4_EXPECT(tbl.hash_p2[h] == hdr.hash_p2[h]);
        Q4_EXPECT(tbl.hash_salt[h] == hdr.hash_salt[h]);
        if (h < 8u) {
            Q4_EXPECT(tbl.hash_p3[h] == hdr.hash_p3[h]);
        }
    }
    Q4_EXPECT(tbl.hash_size[15] == 10000339ULL);

    // Test multi-segment sequence with EOS=248044, token 0, and max vocab token 248319
    const std::vector<uint32_t> tokens = {
        42u, 0u, 248319u, 1001u, kEosTokenId, 7u, 8u, 9u, kEosTokenId, kEosTokenId, 12345u, 67890u
    };
    const size_t T = tokens.size();

    std::vector<uint64_t> rows_full(T * 16u, 0ULL);
    uint32_t final_ctx_full[2] = {0u, 0u};
    tbl.hash_sequence(tokens.data(), T, nullptr, rows_full.data(), final_ctx_full);

    // Verify against independent ref_engram_hash_token
    uint32_t t_m2 = kEosTokenId;
    uint32_t t_m1 = kEosTokenId;
    for (size_t i = 0; i < T; ++i) {
        uint32_t ref_rows[16];
        ref_engram_hash_token(tokens[i], t_m1, t_m2, hdr, ref_rows);
        for (uint32_t h = 0; h < 16u; ++h) {
            Q4_EXPECT_MSG(rows_full[i * 16u + h] == static_cast<uint64_t>(ref_rows[h]),
                          "Hash mismatch at tok_idx=%zu head=%u: dut=%llu ref=%u",
                          i, h, static_cast<unsigned long long>(rows_full[i * 16u + h]), ref_rows[h]);
            Q4_EXPECT(rows_full[i * 16u + h] < kEngramDefaultNumRows);
        }
        t_m2 = t_m1;
        t_m1 = tokens[i];
    }

    // Verify chunked streaming (prev_ctx -> out_next_ctx) produces 0-bit identical rows
    uint32_t ctx[2] = {kEosTokenId, kEosTokenId};
    std::vector<uint64_t> rows_chunked(T * 16u, 0ULL);
    size_t pos = 0;
    const size_t chunks[] = {1u, 3u, 2u, 4u, 2u};
    for (size_t c : chunks) {
        uint32_t next_ctx[2] = {0u, 0u};
        tbl.hash_sequence(tokens.data() + pos, c, ctx, rows_chunked.data() + pos * 16u, next_ctx);
        ctx[0] = next_ctx[0];
        ctx[1] = next_ctx[1];
        pos += c;
    }
    Q4_EXPECT(pos == T);
    Q4_EXPECT(std::memcmp(rows_full.data(), rows_chunked.data(), rows_full.size() * sizeof(uint64_t)) == 0);
    Q4_EXPECT(ctx[0] == final_ctx_full[0] && ctx[1] == final_ctx_full[1]);
}

void test_clock_row_cache_hit_evict() {
    // Verify exact sizing constants (140.25 MiB HL / 35.0625 MiB WL)
    Q4_EXPECT(EngramRowCache::kHeadlessCacheBytes == 147062784ULL);
    Q4_EXPECT(EngramRowCache::kWaylandCacheBytes == 36765696ULL);

    // Small 16-set (sets_log2 = 4) cache to deterministically test 8-way collision + CLOCK eviction
    constexpr uint32_t kLog2 = 4u;
    EngramRowCache cache;
    Q4_EXPECT(cache.init(kLog2));
    Q4_EXPECT(cache.num_sets() == 16u);
    Q4_EXPECT(cache.total_bytes() == EngramRowCache::bytes_for_sets(16u));

    // Find 10 distinct row_ids that all map to set 5
    auto set_of = [](uint32_t r) noexcept -> uint32_t {
        return (r * 0x9E3779B1u) >> (32u - kLog2);
    };
    std::vector<uint32_t> colliding;
    for (uint32_t r = 0u; colliding.size() < 10u; ++r) {
        if (set_of(r) == 5u) {
            colliding.push_back(r);
        }
    }

    auto make_payload = [](uint32_t r) {
        std::array<uint8_t, kEngramQ8RowStride> buf{};
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>((r * 31u + i * 7u + 0xA5u) & 0xFFu);
        }
        return buf;
    };

    // Insert first 8 colliding rows -> all 8 must fit without eviction
    for (size_t i = 0; i < 8u; ++i) {
        auto p = make_payload(colliding[i]);
        Q4_EXPECT(cache.lookup(colliding[i]) == nullptr);
        Q4_EXPECT(cache.insert(colliding[i], p.data()) != nullptr);
    }
    Q4_EXPECT(cache.evictions() == 0ULL);

    // Verify all 8 hit with 0-bit diff
    for (size_t i = 0; i < 8u; ++i) {
        auto expected = make_payload(colliding[i]);
        const uint8_t* got = cache.lookup(colliding[i]);
        Q4_EXPECT(got != nullptr);
        if (got != nullptr) {
            Q4_EXPECT(std::memcmp(got, expected.data(), kEngramQ8RowStride) == 0);
        }
    }
    Q4_EXPECT(cache.hits() == 8ULL);

    // Insert 9th colliding row -> CLOCK sweeps ref bits and evicts 1 victim
    {
        auto p8 = make_payload(colliding[8]);
        Q4_EXPECT(cache.insert(colliding[8], p8.data()) != nullptr);
        Q4_EXPECT(cache.evictions() == 1ULL);
        const uint8_t* got8 = cache.lookup(colliding[8]);
        Q4_EXPECT(got8 != nullptr && std::memcmp(got8, p8.data(), kEngramQ8RowStride) == 0);

        // Exactly 7 of the original 8 should remain resident
        uint32_t survivors = 0u;
        for (size_t i = 0; i < 8u; ++i) {
            const uint8_t* g = cache.lookup(colliding[i]);
            if (g != nullptr) {
                auto exp = make_payload(colliding[i]);
                Q4_EXPECT(std::memcmp(g, exp.data(), kEngramQ8RowStride) == 0);
                ++survivors;
            }
        }
        Q4_EXPECT(survivors == 7u);
    }

    // Stress test 2,000 rows across all sets -> every hit must return exact payload
    cache.clear();
    std::unordered_map<uint32_t, std::array<uint8_t, kEngramQ8RowStride>> oracle_map;
    SplitMix64 rng(0xC10C4CACE001ULL);
    for (uint32_t step = 0; step < 2000u; ++step) {
        const uint32_t row_id = rng.next_u32() % 512u;
        const uint8_t* hit = cache.lookup(row_id);
        if (hit != nullptr) {
            auto it = oracle_map.find(row_id);
            Q4_EXPECT(it != oracle_map.end());
            if (it != oracle_map.end()) {
                Q4_EXPECT(std::memcmp(hit, it->second.data(), kEngramQ8RowStride) == 0);
            }
        } else {
            auto payload = make_payload(row_id);
            oracle_map[row_id] = payload;
            Q4_EXPECT(cache.insert(row_id, payload.data()) != nullptr);
        }
    }
    Q4_EXPECT(cache.hits() > 0ULL);
    Q4_EXPECT(cache.evictions() > 0ULL);
    cache.shutdown();

    // Verify full Wayland (35.0625 MiB) and Headless (140.25 MiB) init & sizing
    {
        EngramRowCache wl;
        Q4_EXPECT(wl.init(EngramRowCache::kWaylandSetsLog2));
        Q4_EXPECT(wl.total_bytes() == EngramRowCache::kWaylandCacheBytes);
        wl.shutdown();

        EngramRowCache hl;
        Q4_EXPECT(hl.init(EngramRowCache::kHeadlessSetsLog2));
        Q4_EXPECT(hl.total_bytes() == EngramRowCache::kHeadlessCacheBytes);
        hl.shutdown();
    }
}

void test_q8_0_blk32_unpack_0bit_match() {
    SplitMix64 rng(0x080B1C32ULL);
    const uint16_t edge_fp16[] = {
        0x0000u, // +0.0
        0x8000u, // -0.0
        0x0001u, // smallest FP16 subnormal
        0x03FFu, // largest FP16 subnormal
        0x0400u, // smallest FP16 normal
        0x3C00u, // 1.0
        0xBC00u, // -1.0
        0x7BFFu, // 65504.0
    };

    for (uint32_t trial = 0; trial < 256u; ++trial) {
        uint8_t row136[kEngramQ8RowStride];
        for (uint32_t i = 0; i < 128u; ++i) {
            row136[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        }
        uint16_t scls[4];
        for (uint32_t b = 0; b < 4u; ++b) {
            if (trial < 16u) {
                scls[b] = edge_fp16[(trial * 4u + b) % (sizeof(edge_fp16) / sizeof(edge_fp16[0]))];
            } else {
                scls[b] = ref_f32_to_fp16(rng.next_f32_signed(4.0f));
            }
        }
        std::memcpy(row136 + 128u, scls, sizeof(scls));

        float dut[128];
        float ref[128];
        unpack_q8_0_blk32_row(row136, dut);
        ref_dequant_q8_0_blk32_row(row136, ref);

        Q4_EXPECT(!has_nan_or_inf(dut, 128u));
        Q4_EXPECT_MSG(std::memcmp(dut, ref, sizeof(dut)) == 0,
                      "Q8_0_BLK32 unpack non-0-bit match at trial=%u (max_diff=%.3e)",
                      trial, max_abs_diff(dut, ref, 128u));
    }
}

void test_engram_reader_end_to_end() {
    const std::string scratch_dir =
        std::string(QWEN4_SOURCE_DIR) + "/phase0_scratch_q4/test_engram_parity_" +
        std::to_string(static_cast<unsigned long>(::getpid()));
    std::error_code ec;
    fs::create_directories(scratch_dir, ec);
    Q4_EXPECT(!ec);

    const std::string engr_path = scratch_dir + "/syn_q8.engram";
    packer::EngramPackOptions opts{};
    opts.output_path = engr_path;
    opts.row_dtype = EngramRowDtype::Q8_0_BLK32;
    opts.allow_cow_dev = false;
    opts.overwrite = true;
    opts.seed = 0xE46A1B01ULL;
    opts.synthetic_rows = 4096ULL;

    packer::EngramPackResult pack_res{};
    std::string err;
    Q4_EXPECT(packer::pack_engram_synthetic(opts, &pack_res, &err));
    Q4_EXPECT(pack_res.nocow_verified);

    // Open with EngramReader (strict FS_NOCOW_FL)
    EngramReader reader;
    const Q4Status open_st = reader.open(engr_path, /*cache_sets_log2=*/10u, /*allow_cow_dev=*/false, &err);
    Q4_EXPECT_MSG(is_ok(open_st), "EngramReader::open failed: %s (%s)",
                  q4_status_name(open_st), err.c_str());

    UringPool pool;
    UringPoolConfig pcfg{};
    pcfg.num_slices = 1u;
    pcfg.slice_bytes = 4ULL * 1024ULL * 1024ULL;
    pcfg.prefer_hugetlb = false;
    pcfg.init_rings = true;
    Q4_EXPECT(is_ok(pool.init(pcfg, &err)));

    if (is_ok(open_st) && pool.is_initialized()) {
        // Read entire .engram file into memory as independent oracle
        std::ifstream ifs(engr_path, std::ios::binary);
        std::vector<uint8_t> file_bytes((std::istreambuf_iterator<char>(ifs)),
                                        std::istreambuf_iterator<char>());
        Q4_EXPECT(file_bytes.size() == pack_res.file_bytes);

        const uint32_t batch_tokens[4] = {101u, kEosTokenId, 202u, 303u};
        const uint32_t init_ctx[2] = {kEosTokenId, 55u};

        alignas(64) float out_m4_cold[kRebarMaxM][16u][128u]{};
        alignas(64) float out_m4_warm[kRebarMaxM][16u][128u]{};
        uint32_t next_ctx_m4[2] = {0u, 0u};
        EngramFetchStats stats_cold{};
        EngramFetchStats stats_warm{};

        // Cold M=4 fetch (READ_FIXED + page dedup)
        Q4_EXPECT(is_ok(reader.fetch_batch(pool, batch_tokens, 4u, init_ctx,
                                           out_m4_cold, next_ctx_m4, &stats_cold, &err)));
        Q4_EXPECT(stats_cold.total_rows_requested == 64u);
        Q4_EXPECT(stats_cold.unique_pages_read <= 64u);
        Q4_EXPECT(stats_cold.cache_misses > 0u);

        // Warm M=4 fetch (100% CLOCK cache hit, 0 NVMe pages read, 0-bit identical)
        Q4_EXPECT(is_ok(reader.fetch_batch(pool, batch_tokens, 4u, init_ctx,
                                           out_m4_warm, nullptr, &stats_warm, &err)));
        Q4_EXPECT(stats_warm.cache_hits == 64u);
        Q4_EXPECT(stats_warm.cache_misses == 0u);
        Q4_EXPECT(stats_warm.unique_pages_read == 0u);
        Q4_EXPECT(std::memcmp(out_m4_cold, out_m4_warm, sizeof(out_m4_cold)) == 0);

        // Verify 0-bit diff vs independent file-byte + ref_dequant_q8_0_blk32_row oracle
        uint64_t expected_row_ids[4u * 16u];
        reader.hash_tables().hash_sequence(batch_tokens, 4u, init_ctx, expected_row_ids, nullptr);
        const EngramFileHeader& hdr = reader.header();
        for (uint32_t m = 0; m < 4u; ++m) {
            for (uint32_t h = 0; h < 16u; ++h) {
                const uint64_t ridx = expected_row_ids[m * 16u + h];
                const uint64_t foff = engram_page_file_offset(ridx, hdr.rows_per_4k_page) +
                                      engram_byte_in_page(ridx, hdr.rows_per_4k_page, hdr.row_stride_bytes);
                Q4_EXPECT(foff + kEngramQ8RowStride <= file_bytes.size());
                float ref128[128];
                ref_dequant_q8_0_blk32_row(file_bytes.data() + foff, ref128);
                Q4_EXPECT(std::memcmp(out_m4_cold[m][h], ref128, sizeof(ref128)) == 0);
            }
        }

        // Verify M=4 deduped batch matches 4 sequential M=1 calls 0-bit identical
        reader.row_cache().clear();
        uint32_t seq_ctx[2] = {init_ctx[0], init_ctx[1]};
        for (uint32_t m = 0; m < 4u; ++m) {
            alignas(64) float out_m1[kRebarMaxM][16u][128u]{};
            uint32_t nctx[2] = {0u, 0u};
            Q4_EXPECT(is_ok(reader.fetch_batch(pool, &batch_tokens[m], 1u, seq_ctx,
                                               out_m1, nctx, nullptr, &err)));
            Q4_EXPECT(std::memcmp(out_m1[0], out_m4_cold[m], sizeof(out_m1[0])) == 0);
            seq_ctx[0] = nctx[0];
            seq_ctx[1] = nctx[1];
        }
        Q4_EXPECT(seq_ctx[0] == next_ctx_m4[0] && seq_ctx[1] == next_ctx_m4[1]);
    }

    pool.shutdown();
    reader.close();
    fs::remove_all(scratch_dir, ec);
}

}  // namespace

int main() {
    test_shift_right_ignore_eos();
    test_upstream_prime_mod_hash_parity();
    test_clock_row_cache_hit_evict();
    test_q8_0_blk32_unpack_0bit_match();
    test_engram_reader_end_to_end();

    if (g_failures == 0) {
        std::printf("[PASS] test_engram_hash_cpu_parity (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_engram_hash_cpu_parity (%d/%d checks failed)\n",
                 g_failures, g_checks);
    return 1;
}
