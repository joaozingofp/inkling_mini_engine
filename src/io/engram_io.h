#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/engram_format.h"
#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/rebar_abi.h"
#include "uring_pool.h"

namespace qwen4::io {

// ============================================================================
// Upstream _shift_right_ignore_eos(248044) & Prime-Mod 8-Bigram + 8-Trigram Hasher
// ============================================================================

// Exact match to modeling_qwen4_moe.py:Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.
// Resets shifted tokens across any `eos_token_id` (248044) boundary to `eos_token_id`.
void engram_shift_right_ignore_eos(const uint32_t* token_ids,
                                   size_t seq_len,
                                   uint32_t shift,
                                   uint32_t* out_shifted,
                                   uint32_t eos_token_id = kEosTokenId) noexcept;

struct EngramHashTables {
    uint64_t hash_base[kEngramTotalHashes];   // ngram_heads_offsets
    uint64_t hash_size[kEngramTotalHashes];   // ngram_heads_vocab_sizes
    uint64_t hash_p1[kEngramTotalHashes];     // m_0
    uint64_t hash_p2[kEngramTotalHashes];     // m_1
    uint64_t hash_p3[kEngramNumTrigramHashes];// m_2 (heads 8..15)
    uint64_t hash_salt[kEngramTotalHashes];   // 0 for upstream Qwen4
    uint32_t eos_token_id = kEosTokenId;
    uint64_t num_rows     = kEngramDefaultNumRows;

    // Initializes upstream Qwen4-35B-A3B default prime-mod tables (160,003,584 rows).
    static EngramHashTables make_upstream_default(uint64_t num_rows_override = kEngramDefaultNumRows) noexcept;
    // Loads tables verbatim from an EngramFileHeader.
    static EngramHashTables from_header(const EngramFileHeader& hdr) noexcept;

    // Computes 16 row indices for a single token given (t_{-2}, t_{-1}, t_0) AFTER eos segment reset.
    void hash_single(uint32_t t_m2, uint32_t t_m1, uint32_t t_0, uint64_t out_rows[16]) const noexcept;

    // Computes [seq_len][16] row indices for a token sequence with optional 2-token history context
    // (`prev_ctx[0]=t_{-2}, prev_ctx[1]=t_{-1}`, initialized to eos_token_id if nullptr).
    // Updates `out_next_ctx` if non-null.
    void hash_sequence(const uint32_t* input_ids,
                       size_t seq_len,
                       const uint32_t* prev_ctx,
                       uint64_t* out_rows_flat,
                       uint32_t* out_next_ctx = nullptr) const noexcept;
};

// ============================================================================
// Fast AVX2+F16C Q8_0_BLK32 (136 B/row) -> FP32[128] Unpack (0-bit diff vs FP64)
// ============================================================================
void unpack_q8_0_blk32_row(const uint8_t src136[kEngramQ8RowStride], float dst128[kEngramRowWidth]) noexcept;

// ============================================================================
// 8-Way Set-Associative AVX2 CLOCK Row Cache for 136 B Q8_0_BLK32 Rows
// Headless: S = 131,072 (2^17) sets x 8 ways = 1,048,576 rows = 140.250 MiB (147,062,784 B)
// Wayland:  S =  32,768 (2^15) sets x 8 ways =   262,144 rows =  35.0625 MiB ( 36,765,696 B)
// ============================================================================
class EngramRowCache {
public:
    static constexpr uint32_t kWays              = 8u;
    static constexpr uint32_t kEmptyTag          = 0xFFFFFFFFu;
    static constexpr uint32_t kHeadlessSetsLog2  = 17u; // 131,072 sets
    static constexpr uint32_t kWaylandSetsLog2   = 15u; //  32,768 sets
    static constexpr uint32_t kHeadlessSets      = 1u << kHeadlessSetsLog2;
    static constexpr uint32_t kWaylandSets       = 1u << kWaylandSetsLog2;

    static constexpr size_t kBytesPerSet =
        kWays * sizeof(uint32_t) + sizeof(uint16_t) + kWays * kEngramQ8RowStride;

    static constexpr size_t bytes_for_sets(uint32_t num_sets) noexcept {
        return static_cast<size_t>(num_sets) * kBytesPerSet;
    }

    static constexpr size_t kHeadlessCacheBytes = static_cast<size_t>(kHeadlessSets) * kBytesPerSet;
    static constexpr size_t kWaylandCacheBytes  = static_cast<size_t>(kWaylandSets) * kBytesPerSet;

    static_assert(kHeadlessCacheBytes == 147062784ULL); // exact 140.250 MiB
    static_assert(kWaylandCacheBytes  ==  36765696ULL); // exact  35.0625 MiB

    EngramRowCache() noexcept = default;
    ~EngramRowCache();

    EngramRowCache(const EngramRowCache&) = delete;
    EngramRowCache& operator=(const EngramRowCache&) = delete;

    // Allocates 64 B-aligned SoA arrays for `1 << sets_log2` sets (sets_log2 in [1..20]).
    bool init(uint32_t sets_log2);
    void clear() noexcept;
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return num_sets_ > 0u; }
    uint32_t num_sets() const noexcept { return num_sets_; }
    uint32_t sets_log2() const noexcept { return sets_log2_; }
    size_t total_bytes() const noexcept { return bytes_for_sets(num_sets_); }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t evictions() const noexcept { return evictions_; }

    // 1-instruction AVX2 _mm256_cmpeq_epi32 tag probe across all 8 ways.
    // On hit, sets ref_bit for the matching way and copies 136 B into `dst136` (if non-null) or returns pointer.
    const uint8_t* lookup(uint32_t row_idx) noexcept;

    // Inserts `row_idx` -> `src136` using CLOCK replacement (clears ref bits as clock_hand sweeps).
    // Returns pointer to stored 136 B slot.
    uint8_t* insert(uint32_t row_idx, const uint8_t src136[kEngramQ8RowStride]) noexcept;

private:
    uint32_t set_index(uint32_t row_idx) const noexcept {
        return (row_idx * 0x9E3779B1u) >> (32u - sets_log2_);
    }

    uint32_t  sets_log2_  = 0u;
    uint32_t  num_sets_   = 0u;
    uint32_t* tags_       = nullptr; // [num_sets][8], 64 B aligned
    uint16_t* clock_meta_ = nullptr; // [num_sets], 64 B aligned ([7:0] ref_bits, [10:8] clock_hand)
    uint8_t*  row_data_   = nullptr; // [num_sets][8][136], 64 B aligned

    uint64_t  hits_       = 0u;
    uint64_t  misses_     = 0u;
    uint64_t  evictions_  = 0u;
};

// ============================================================================
// Engram O_DIRECT Reader + CLOCK Row Cache + 4 KiB Page Deduplicator
// ============================================================================
struct EngramFetchStats {
    uint32_t total_rows_requested = 0;
    uint32_t cache_hits           = 0;
    uint32_t cache_misses         = 0;
    uint32_t unique_pages_read    = 0; // <= 16 (M=1), <= 48 (M=3), <= 64 (M=4)
};

// M1E Slice 2: Non-blocking async Engram fetch state (overlapped with Layer 0 GPU compute)
struct EngramAsyncFetchState {
    struct MissRef {
        uint8_t  m;
        uint8_t  h;
        uint8_t  unique_page_slot;
        uint8_t  in_page_row_idx;
        uint32_t row_idx;
    };

    MissRef  misses[64]{};
    uint32_t num_misses       = 0u;
    uint32_t num_unique_pages = 0u;
    uint32_t pages_completed  = 0u;
    uint32_t cache_hits       = 0u;
    uint32_t batch_m          = 0u;
    bool     in_flight        = false;
    float    (*out_rows)[16u][128u] = nullptr;
};

class EngramReader {
public:
    EngramReader() noexcept = default;
    ~EngramReader();

    EngramReader(const EngramReader&) = delete;
    EngramReader& operator=(const EngramReader&) = delete;

    // Opens `.engram` v1 with O_RDONLY | O_DIRECT, checks FS_NOCOW_FL (unless allow_cow_dev),
    // validates EngramFileHeader magic/version/CRC32C, and initializes the CLOCK row cache.
    Q4Status open(const std::string& path,
                  uint32_t cache_sets_log2 = EngramRowCache::kHeadlessSetsLog2,
                  bool allow_cow_dev = false,
                  std::string* err = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return fd_ >= 0; }
    int fd() const noexcept { return fd_; }
    const EngramFileHeader& header() const noexcept { return header_; }
    const EngramHashTables& hash_tables() const noexcept { return tables_; }
    EngramRowCache& row_cache() noexcept { return cache_; }
    const EngramRowCache& row_cache() const noexcept { return cache_; }

    // Fetches `batch_m` (1..4) tokens' 16 Engram rows via CLOCK cache + deduped O_DIRECT READ_FIXED
    // on `pool`'s 256 KiB `ring_engram`, unpacking directly into `out_rows[4][16][128]` (e.g. m_rebar.engram_l1_rows).
    Q4Status fetch_batch(UringPool& pool,
                         const uint32_t* token_ids,
                         uint32_t batch_m,
                         const uint32_t prev_ctx[2],
                         float out_rows[kRebarMaxM][16u][128u],
                         uint32_t out_next_ctx[2] = nullptr,
                         EngramFetchStats* out_stats = nullptr,
                         std::string* err = nullptr);

    // M1E Slice 2: Non-blocking split of fetch_batch() for Core-0 GPU Layer-0 overlap.
    // begin_fetch_batch() serves all CLOCK hits immediately and submits READ_FIXED SQEs without blocking.
    // If state->in_flight == false on return, all rows are already unpacked in out_rows!
    Q4Status begin_fetch_batch(UringPool& pool,
                               const uint32_t* token_ids,
                               uint32_t batch_m,
                               const uint32_t prev_ctx[2],
                               float out_rows[kRebarMaxM][16u][128u],
                               EngramAsyncFetchState* state,
                               uint32_t out_next_ctx[2] = nullptr,
                               EngramFetchStats* out_stats = nullptr,
                               std::string* err = nullptr);

    // Non-blocking poll of in-flight READ_FIXED pages; unpacks & inserts into CLOCK cache once complete.
    Q4Status poll_fetch_batch(UringPool& pool,
                              EngramAsyncFetchState* state,
                              bool* out_done,
                              EngramFetchStats* out_stats = nullptr,
                              std::string* err = nullptr);

    // Phase 2A Slice 3: Batched chunk fetch for arbitrary `count` tokens (dedupes 4 KiB pages across
    // the chunk and reads in <= 64-page READ_FIXED batches, with O_DIRECT pread fallback if needed).
    Q4Status fetch_chunk(UringPool& pool,
                         const uint32_t* token_ids,
                         uint32_t count,
                         const uint32_t prev_ctx[2],
                         float* out_rows_f32, // [count, 2048] FP32
                         uint32_t out_next_ctx[2] = nullptr,
                         EngramFetchStats* out_stats = nullptr,
                         std::string* err = nullptr);

private:
    int fd_ = -1;
    uint64_t file_size_ = 0;
    EngramFileHeader header_{};
    EngramHashTables tables_{};
    EngramRowCache cache_{};
};

} // namespace qwen4::io
