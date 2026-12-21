#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4::runtime {

// ============================================================================
// Zero-VRAM, Zero-Allocation Core-0 Prompt-Lookup Decoder (PLD)
//
// Incrementally indexes committed token history with rolling 4-gram and 3-gram
// 4-way MRU hash tables (~1.0 MiB fixed host RAM, 0 heap allocs after init).
//
// - O(1) incremental sync per newly committed token.
// - < 15 us lookup for a 4-gram (fallback 3-gram) suffix ending at `t_anchor`.
// - Excludes overlapping self-matches and verifies exact token equality so
//   hash collisions never produce spurious drafts.
// ============================================================================

struct PromptLookupResult {
    uint32_t count      = 0u; // 0 = miss, 1..3 = proposed continuation tokens
    uint32_t matched_n  = 0u; // 4 or 3 on hit, 0 on miss
    uint32_t tokens[3]  = {0u, 0u, 0u};
};

class PromptLookup {
public:
    static constexpr uint32_t kNumBuckets = 1u << 15; // 32,768 buckets
    static constexpr uint32_t kBucketMask = kNumBuckets - 1u;
    static constexpr uint32_t kWays       = 4u;       // 4-way MRU per bucket
    // Total fixed table memory: 2 * 32768 * 4 * 4 B = 1.0 MiB.

    PromptLookup();

    // Clears all indexed n-grams without releasing memory.
    void reset() noexcept;

    // Incrementally indexes newly committed tokens in `history[0..len)`.
    // Automatically resets if `len < indexed_len_` (e.g. after sequence reset).
    void sync(const uint32_t* history, size_t len) noexcept;

    // Looks up the most recent prior occurrence of the 4-gram (fallback 3-gram)
    // ending with `anchor_token` right after `history[0..len)`.
    // Proposes up to `max_draft` (clamped to 1..2; 2 tokens only on 4-gram match)
    // continuation tokens.
    PromptLookupResult lookup(const uint32_t* history,
                              size_t len,
                              uint32_t anchor_token,
                              uint32_t max_draft) const noexcept;

    size_t indexed_len() const noexcept { return indexed_len_; }

private:
    static uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) noexcept;
    static uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) noexcept;

    void insert_bucket(std::vector<uint32_t>& table, uint32_t bucket, uint32_t pos_plus_1) noexcept;

    // Each table has kNumBuckets * kWays entries storing (end_pos + 1), 0 = empty.
    std::vector<uint32_t> table4_;
    std::vector<uint32_t> table3_;
    size_t                indexed_len_ = 0u;
};

} // namespace qwen4::runtime
