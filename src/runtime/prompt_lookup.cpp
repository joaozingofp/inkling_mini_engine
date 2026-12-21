#include "qwen4/prompt_lookup.h"

#include <algorithm>

namespace qwen4::runtime {

namespace {

inline uint32_t mix32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

} // namespace

PromptLookup::PromptLookup()
    : table4_(static_cast<size_t>(kNumBuckets) * kWays, 0u),
      table3_(static_cast<size_t>(kNumBuckets) * kWays, 0u),
      indexed_len_(0u) {}

void PromptLookup::reset() noexcept {
    std::fill(table4_.begin(), table4_.end(), 0u);
    std::fill(table3_.begin(), table3_.end(), 0u);
    indexed_len_ = 0u;
}

uint32_t PromptLookup::hash3(uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint32_t h = mix32(a ^ 0x9E3779B9u);
    h = mix32(h ^ (b * 0x85EBCA6Bu));
    h = mix32(h ^ (c * 0xC2B2AE35u));
    return h & kBucketMask;
}

uint32_t PromptLookup::hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) noexcept {
    uint32_t h = mix32(a ^ 0x9E3779B9u);
    h = mix32(h ^ (b * 0x85EBCA6Bu));
    h = mix32(h ^ (c * 0xC2B2AE35u));
    h = mix32(h ^ (d * 0x27D4EB2Fu));
    return h & kBucketMask;
}

void PromptLookup::insert_bucket(std::vector<uint32_t>& table,
                                 uint32_t bucket,
                                 uint32_t pos_plus_1) noexcept {
    const size_t base = static_cast<size_t>(bucket) * kWays;
    table[base + 3u] = table[base + 2u];
    table[base + 2u] = table[base + 1u];
    table[base + 1u] = table[base + 0u];
    table[base + 0u] = pos_plus_1;
}

void PromptLookup::sync(const uint32_t* history, size_t len) noexcept {
    if (history == nullptr || len == 0u) {
        if (indexed_len_ > 0u) reset();
        return;
    }
    if (len < indexed_len_) {
        reset();
    }
    for (size_t pos = indexed_len_; pos < len; ++pos) {
        if (pos >= 2u) {
            const uint32_t b3 = hash3(history[pos - 2u], history[pos - 1u], history[pos]);
            insert_bucket(table3_, b3, static_cast<uint32_t>(pos + 1u));
        }
        if (pos >= 3u) {
            const uint32_t b4 = hash4(history[pos - 3u], history[pos - 2u],
                                      history[pos - 1u], history[pos]);
            insert_bucket(table4_, b4, static_cast<uint32_t>(pos + 1u));
        }
    }
    indexed_len_ = len;
}

PromptLookupResult PromptLookup::lookup(const uint32_t* history,
                                        size_t len,
                                        uint32_t anchor_token,
                                        uint32_t max_draft) const noexcept {
    PromptLookupResult out{};
    if (history == nullptr || len < 3u || max_draft == 0u) {
        return out;
    }
    const uint32_t capped = std::min(max_draft, 3u);

    // 1. Try 4-gram match: [history[len-3], history[len-2], history[len-1], anchor_token]
    if (len >= 4u) {
        const uint32_t t0 = history[len - 3u];
        const uint32_t t1 = history[len - 2u];
        const uint32_t t2 = history[len - 1u];
        const uint32_t t3 = anchor_token;
        const size_t base = static_cast<size_t>(hash4(t0, t1, t2, t3)) * kWays;
        for (uint32_t w = 0u; w < kWays; ++w) {
            const uint32_t entry = table4_[base + w];
            if (entry == 0u) break;
            const size_t pos = static_cast<size_t>(entry - 1u);
            // Must have >= 1 prior continuation token and not overlap the current suffix end.
            if (pos < 3u || pos + 1u >= len) continue;
            if (history[pos - 3u] == t0 &&
                history[pos - 2u] == t1 &&
                history[pos - 1u] == t2 &&
                history[pos]      == t3) {
                out.matched_n = 4u;
                out.tokens[0] = history[pos + 1u];
                out.count     = 1u;
                if (capped >= 2u && (pos + 2u) < len) {
                    out.tokens[1] = history[pos + 2u];
                    out.count     = 2u;
                }
                if (capped >= 3u && (pos + 3u) < len) {
                    out.tokens[2] = history[pos + 3u];
                    out.count     = 3u;
                }
                return out;
            }
        }
    }

    // 2. Fallback 3-gram match: [history[len-2], history[len-1], anchor_token]
    {
        const uint32_t t0 = history[len - 2u];
        const uint32_t t1 = history[len - 1u];
        const uint32_t t2 = anchor_token;
        const size_t base = static_cast<size_t>(hash3(t0, t1, t2)) * kWays;
        for (uint32_t w = 0u; w < kWays; ++w) {
            const uint32_t entry = table3_[base + w];
            if (entry == 0u) break;
            const size_t pos = static_cast<size_t>(entry - 1u);
            if (pos < 2u || pos + 1u >= len) continue;
            if (history[pos - 2u] == t0 &&
                history[pos - 1u] == t1 &&
                history[pos]      == t2) {
                out.matched_n = 3u;
                out.tokens[0] = history[pos + 1u];
                out.count     = 1u; // 3-gram proposes 1 draft (M=2)
                return out;
            }
        }
    }

    return out;
}

} // namespace qwen4::runtime
