#include <cstdio>
#include "qwen4/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace qwen4 {

void DepthPolicy::report() const noexcept {
    if (!rounds) return;
    for (unsigned source = 0; source < 2; ++source) {
        for (unsigned i = 0; i < 3; ++i) {
            const auto& a = arms[source][i];
            if (!a.rounds) continue;
            std::fprintf(stderr, "[depth] arm=M%u_%s rounds=%u gated=%u accepted_drafts=%u "
                "ema_tokens=%.2f draft_ms=%.3f verify_ms=%.3f rollback_ms=%.3f "
                "total_round_ms=%.3f ms_per_token=%.3f m3_probes=%u\n",
                i+2, source ? "PLD" : "MTP", a.rounds, a.gated, a.accepted, a.tokens,
                a.draft_ms, a.verify_ms, a.rollback_ms, a.ms, a.cost(), explorations);
        }
    }
}

namespace {

constexpr uint32_t kPhiloxMul0 = 0xD2511F53u;
constexpr uint32_t kPhiloxMul1 = 0xCD9E8D57u;
constexpr uint32_t kPhiloxW0   = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1   = 0xBB67AE85u;

void philox_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                  uint32_t k0, uint32_t k1) noexcept {
    const uint64_t p0 = static_cast<uint64_t>(kPhiloxMul0) * static_cast<uint64_t>(c0);
    const uint64_t p1 = static_cast<uint64_t>(kPhiloxMul1) * static_cast<uint64_t>(c2);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

inline bool better_candidate(uint32_t a_id, float a_logit,
                             uint32_t b_id, float b_logit) noexcept {
    if (a_logit > b_logit) return true;
    if (a_logit < b_logit) return false;
    return a_id < b_id;
}

// L1 insertion into a descending (logit, -id) sorted fixed array.
inline void insert_topk(uint32_t* ids, float* logits, uint32_t& count,
                        uint32_t capacity, uint32_t id, float logit) noexcept {
    if (capacity == 0u) return;
    if (!(logit > -std::numeric_limits<float>::infinity())) return; // -INF / NaN
    if (std::isnan(logit)) return;

    if (count == capacity) {
        const uint32_t last_id = ids[capacity - 1u];
        const float last_l = logits[capacity - 1u];
        if (!better_candidate(id, logit, last_id, last_l)) return;
    }

    uint32_t pos = (count < capacity) ? count : (capacity - 1u);
    while (pos > 0u) {
        const uint32_t prev_id = ids[pos - 1u];
        const float prev_l = logits[pos - 1u];
        if (!better_candidate(id, logit, prev_id, prev_l)) break;
        ids[pos] = prev_id;
        logits[pos] = prev_l;
        --pos;
    }
    ids[pos] = id;
    logits[pos] = logit;
    if (count < capacity) ++count;
}

struct GenHistoryView {
    const uint32_t* ids = nullptr;
    uint32_t count = 0u;
};

GenHistoryView resolve_generated(const SamplingParams& params,
                                 const SamplerScratch& scratch) noexcept {
    // An explicitly supplied pointer is authoritative even when its count is 0
    // (this lets callers suppress stale scratch history for a fresh turn).
    if (params.generated_ids != nullptr) {
        return {params.generated_ids, params.generated_count};
    }
    if (params.generated_tokens != nullptr) {
        return {params.generated_tokens, params.num_generated_tokens};
    }
    if (!scratch.generated_tokens.empty()) {
        return {scratch.generated_tokens.data(),
                static_cast<uint32_t>(scratch.generated_tokens.size())};
    }
    return {};
}

// Rebuilds per-token generated counts in scratch.gen_counts using touched_tokens
// so that no full-vocab clear is required. Zero heap allocations when prepared.
void rebuild_generated_counts(const SamplingParams& params,
                              SamplerScratch& scratch,
                              GenHistoryView* out_view) noexcept {
    if (can_use_gpu_topk64(params)) {
        *out_view = {};
        return;
    }
    for (uint32_t tid : scratch.touched_tokens) {
        if (tid < scratch.gen_counts.size()) scratch.gen_counts[tid] = 0u;
    }
    scratch.touched_tokens.clear();

    const GenHistoryView view = resolve_generated(params, scratch);
    if (out_view != nullptr) *out_view = view;
    const size_t map_n = scratch.gen_counts.size();
    if (map_n == 0u) return;

    auto bump_tid = [&](uint32_t tid) noexcept {
        if (static_cast<size_t>(tid) >= map_n) return;
        if (scratch.gen_counts[tid] == 0u) {
            if (scratch.touched_tokens.size() < scratch.touched_tokens.capacity()) {
                scratch.touched_tokens.push_back(tid);
            }
        }
        if (scratch.gen_counts[tid] != 0xFFFFFFFFu) ++scratch.gen_counts[tid];
    };

    if (view.ids != nullptr && view.count > 0u) {
        for (uint32_t i = 0u; i < view.count; ++i) {
            bump_tid(view.ids[i]);
        }
    }
    const uint32_t extra_n = std::min<uint32_t>(params.extra_generated_count, 3u);
    for (uint32_t i = 0u; i < extra_n; ++i) {
        bump_tid(params.extra_generated_ids[i]);
    }
}

inline float adjusted_logit(uint32_t token_id,
                            float raw,
                            const SamplingParams& params,
                            const SamplerScratch& scratch,
                            const GenHistoryView& view) noexcept {
    if (std::isnan(raw)) return -std::numeric_limits<float>::infinity();
    if (raw == -std::numeric_limits<float>::infinity()) {
        return raw;
    }
    if (params.guard_eot_in_think && params.in_think &&
        token_id == params.eot_token_id) {
        return -std::numeric_limits<float>::infinity();
    }

    uint32_t occ = 0u;
    if (token_id < scratch.gen_counts.size()) {
        occ = scratch.gen_counts[token_id];
    } else {
        if (view.ids != nullptr) {
            for (uint32_t i = 0u; i < view.count; ++i) {
                if (view.ids[i] == token_id) ++occ;
            }
        }
        const uint32_t extra_n = std::min<uint32_t>(params.extra_generated_count, 3u);
        for (uint32_t i = 0u; i < extra_n; ++i) {
            if (params.extra_generated_ids[i] == token_id) ++occ;
        }
    }
    if (occ == 0u) return raw;

    float l = raw;
    const float rp = params.repetition_penalty;
    if (std::isfinite(rp) && rp > 0.0f && rp != 1.0f) {
        if (l > 0.0f) l /= rp;
        else l *= rp;
    }
    const float pp = std::max(0.0f, std::isfinite(params.presence_penalty)
                                      ? params.presence_penalty : 0.0f);
    const float fp = std::max(0.0f, std::isfinite(params.frequency_penalty)
                                      ? params.frequency_penalty : 0.0f);
    l -= pp;
    l -= fp * static_cast<float>(occ);
    return l;
}

// Full rows arrive in ascending token ID order, so ties cannot displace
// the last retained ID. Only a repetition penalty below one can boost a
// raw score. Indexed shortlists have arbitrary order and use their own scan.
uint32_t select_full_topk(const float* logits, uint32_t size, uint32_t cap,
                          const SamplingParams& params, const SamplerScratch& scratch,
                          const GenHistoryView& view, uint32_t* ids, float* ls) noexcept {
    const bool bounded = params.repetition_penalty >= 1.0f;
    float cutoff = -std::numeric_limits<float>::infinity();
    uint32_t n = 0;
    for (uint32_t id = 0; id < size; ++id) {
        if (!(logits[id] > cutoff)) continue;
        const float l = adjusted_logit(id, logits[id], params, scratch, view);
        if (!(l > cutoff)) continue;
        insert_topk(ids, ls, n, cap, id, l);
        if (bounded && n == cap) cutoff = ls[cap - 1];
    }
    return n;
}

// Computes the processed candidate weights into scratch.weights[0..usable)
// after temperature scaling, min_p and top_p truncation. Returns the final
// candidate count and writes the sum of the kept weights. Mirrors the
// historical sample_sorted_candidates arithmetic exactly.
uint32_t compute_processed_weights(const float* logits,
                                   uint32_t n,
                                   const SamplingParams& params,
                                   SamplerScratch& scratch,
                                   double* out_sum_final) noexcept {
    if (out_sum_final != nullptr) *out_sum_final = 0.0;
    if (n == 0u) return 0u;

    const double temp = static_cast<double>(params.temperature);
    double* w = scratch.weights.data();
    const uint32_t wcap = static_cast<uint32_t>(scratch.weights.size());
    const float max_l = logits[0];
    double sum_all = 0.0;
    if (std::isinf(max_l) && max_l > 0.0f) {
        for (uint32_t i = 0u; i < n && i < wcap; ++i) {
            const float l = logits[i];
            w[i] = (std::isinf(l) && l > 0.0f) ? 1.0 : 0.0;
            sum_all += w[i];
        }
    } else {
        for (uint32_t i = 0u; i < n && i < wcap; ++i) {
            const double e = (static_cast<double>(logits[i]) - static_cast<double>(max_l)) / temp;
            w[i] = std::exp(e);
            sum_all += w[i];
        }
    }
    const uint32_t usable = std::min(n, wcap);
    if (usable == 0u || !(sum_all > 0.0)) return 0u;

    // min_p filtering (relative to the highest-probability candidate).
    const float min_p = std::clamp(std::isfinite(params.min_p) ? params.min_p : 0.0f,
                                   0.0f, 1.0f);
    uint32_t kept = 0u;
    const double max_w = w[0];
    for (uint32_t i = 0u; i < usable; ++i) {
        if (!(w[i] > 0.0)) break;
        if (min_p > 0.0f && w[i] < max_w * static_cast<double>(min_p)) break;
        ++kept;
    }
    if (kept == 0u) kept = 1u;

    double sum_kept = 0.0;
    for (uint32_t i = 0u; i < kept; ++i) sum_kept += w[i];
    if (!(sum_kept > 0.0)) return 0u;

    // top_p nucleus truncation via normalized CDF.
    float top_p = params.top_p;
    if (!std::isfinite(top_p)) top_p = 1.0f;
    top_p = std::clamp(top_p, 0.0f, 1.0f);

    uint32_t final_count = kept;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        final_count = 0u;
        for (uint32_t i = 0u; i < kept; ++i) {
            cum += w[i] / sum_kept;
            ++final_count;
            if (cum >= static_cast<double>(top_p)) break;
        }
        if (final_count == 0u) final_count = 1u;
    } else if (top_p <= 0.0f) {
        final_count = 1u;
    }

    double sum_final = 0.0;
    for (uint32_t i = 0u; i < final_count; ++i) sum_final += w[i];
    if (!(sum_final > 0.0)) return 0u;
    if (out_sum_final != nullptr) *out_sum_final = sum_final;
    return final_count;
}

uint32_t sample_sorted_candidates(const uint32_t* ids,
                                  const float* logits,
                                  uint32_t n,
                                  const SamplingParams& params,
                                  SamplerScratch& scratch,
                                  float* out_prob) noexcept {
    if (n == 0u) {
        if (out_prob != nullptr) *out_prob = 0.0f;
        return 0u;
    }

    const bool greedy = !(params.temperature > 0.0f) ||
                        !std::isfinite(params.temperature);
    if (greedy) {
        if (out_prob != nullptr) *out_prob = 1.0f;
        return ids[0];
    }

    double sum_final = 0.0;
    const uint32_t final_count = compute_processed_weights(
        logits, n, params, scratch, &sum_final);
    if (final_count == 0u || !(sum_final > 0.0)) {
        if (out_prob != nullptr) *out_prob = 1.0f;
        return ids[0];
    }

    if (scratch.observe_direct) {
        scratch.targets[scratch.target_rows++ % scratch.targets.size()] = {
            params.seq_pos, ids[0], final_count, logits[0],
            n > 1 ? logits[0] - logits[1] : 0.0f,
            static_cast<float>(scratch.weights[0] / sum_final)};
    }
    const double u = static_cast<double>(philox_uniform_f32(params.seed,
                                                           params.seq_pos,
                                                           params.stream_id));
    double cdf = 0.0;
    for (uint32_t i = 0u; i < final_count; ++i) {
        const double p = scratch.weights[i] / sum_final;
        cdf += p;
        if (u < cdf || i + 1u == final_count) {
            if (out_prob != nullptr) *out_prob = static_cast<float>(p);
            return ids[i];
        }
    }
    if (out_prob != nullptr) *out_prob = 1.0f;
    return ids[0];
}

void heapsort_parallel(uint32_t* ids, float* ls, uint32_t n) noexcept {
    if (n < 2u) return;
    auto swap_cand = [&](uint32_t i, uint32_t j) {
        std::swap(ids[i], ids[j]);
        std::swap(ls[i], ls[j]);
    };
    auto sift = [&](uint32_t start, uint32_t end) {
        uint32_t root = start;
        while (true) {
            const uint32_t child = root * 2u + 1u;
            if (child >= end) break;
            uint32_t sw = child; // worst (lowest-priority) child goes up
            if (child + 1u < end &&
                better_candidate(ids[sw], ls[sw], ids[child + 1u], ls[child + 1u])) {
                sw = child + 1u;
            }
            // Parent must be worse-or-equal to children (min-heap by pair).
            if (!better_candidate(ids[root], ls[root], ids[sw], ls[sw])) break;
            swap_cand(root, sw);
            root = sw;
        }
    };
    for (uint32_t start = n / 2u; start > 0u; --start) sift(start - 1u, n);
    for (uint32_t end = n; end > 1u; --end) {
        swap_cand(0u, end - 1u);
        sift(0u, end - 1u);
    }
}

uint32_t sample_full_logits(const float* logits,
                            uint32_t vocab_size,
                            const SamplingParams& params,
                            SamplerScratch& scratch,
                            float* out_prob) noexcept {
    GenHistoryView view{};
    rebuild_generated_counts(params, scratch, &view);

    const bool greedy = !(params.temperature > 0.0f) ||
                        !std::isfinite(params.temperature);
    if (greedy) {
        uint32_t best_id = 0u;
        float best_l = -std::numeric_limits<float>::infinity();
        bool found = false;
        for (uint32_t id = 0u; id < vocab_size; ++id) {
            const float l = adjusted_logit(id, logits[id], params, scratch, view);
            if (!(l > -std::numeric_limits<float>::infinity())) continue;
            if (std::isnan(l)) continue;
            if (!found || better_candidate(id, l, best_id, best_l)) {
                best_id = id;
                best_l = l;
                found = true;
            }
        }
        if (out_prob != nullptr) *out_prob = found ? 1.0f : 0.0f;
        return found ? best_id : 0u;
    }

    uint32_t wanted_k = params.top_k;
    if (wanted_k == 0u || wanted_k > vocab_size) wanted_k = vocab_size;

    const bool use_fast = (wanted_k <= kSamplerFastTopK);
    if (use_fast) {
        uint32_t n = 0u;
        const uint32_t cap = std::min<uint32_t>(wanted_k, kSamplerFastTopK);
        uint32_t* ids = scratch.top_ids.data();
        float* ls = scratch.top_logits.data();
        n = select_full_topk(logits, vocab_size, cap, params, scratch, view, ids, ls);
        return sample_sorted_candidates(ids, ls, n, params, scratch, out_prob);
    }

    if (scratch.cand_ids.size() < vocab_size ||
        scratch.cand_logits.size() < vocab_size) {
        // Prepared scratch is required for zero-allocation vocab-wide paths.
        // Fall back to the allocation-free top-64 scan if caller under-sized it.
        const uint32_t cap = std::min<uint32_t>(wanted_k, kSamplerFastTopK);
        uint32_t n = 0u;
        uint32_t* ids = scratch.top_ids.data();
        float* ls = scratch.top_logits.data();
        n = select_full_topk(logits, vocab_size, cap, params, scratch, view, ids, ls);
        return sample_sorted_candidates(ids, ls, n, params, scratch, out_prob);
    }

    uint32_t n = 0u;
    uint32_t* ids = scratch.cand_ids.data();
    float* ls = scratch.cand_logits.data();
    for (uint32_t id = 0u; id < vocab_size; ++id) {
        const float l = adjusted_logit(id, logits[id], params, scratch, view);
        if (!(l > -std::numeric_limits<float>::infinity())) continue;
        if (std::isnan(l)) continue;
        ids[n] = id;
        ls[n] = l;
        ++n;
    }
    heapsort_parallel(ids, ls, n);
    const uint32_t final_n = std::min(n, wanted_k);
    return sample_sorted_candidates(ids, ls, final_n, params, scratch, out_prob);
}

} // namespace

SamplerScratch::SamplerScratch() {
    prepare(kVocabSize);
}

SamplerScratch::SamplerScratch(uint32_t vocab_size) {
    prepare(vocab_size);
}

void SamplerScratch::prepare(uint32_t vocab_size) {
    for (uint32_t tid : touched_tokens) {
        if (static_cast<size_t>(tid) < gen_counts.size()) gen_counts[tid] = 0u;
    }
    touched_tokens.clear();
    const size_t n = std::max<size_t>(static_cast<size_t>(vocab_size),
                                      static_cast<size_t>(kSamplerFastTopK));
    cand_ids.resize(n);
    cand_logits.resize(n);
    weights.assign(n, 0.0);
    gen_counts.assign(n, 0u);
    touched_tokens.reserve(n);
    generated_tokens.reserve(std::min<size_t>(n, 4096u));
    spec_draft_logits.assign(n, -std::numeric_limits<float>::infinity());
    spec_verify_logits.assign(n, 0.0f);
    for (auto& proposal : proposals) proposal = {};
    spec_q.assign(n, 0.0f);
    spec_q1.assign(n, 0.0f);
    spec_q2.assign(n, 0.0f);
    spec_p.assign(n, 0.0f);
    previous_count = 0;
    dense_target = false;
    spec_residual.assign(n, 0.0f);
}

void SamplerScratch::note_generated_token(uint32_t token_id) {
    generated_tokens.push_back(token_id);
}

std::array<uint32_t, 4> philox4x32_10(uint64_t seed,
                                      uint32_t seq_pos,
                                      uint32_t stream_id) noexcept {
    uint32_t c0 = seq_pos;
    uint32_t c1 = stream_id;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    for (uint32_t r = 0u; r < 10u; ++r) {
        philox_round(c0, c1, c2, c3, k0, k1);
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    return {c0, c1, c2, c3};
}

float philox_uniform_f32(uint64_t seed,
                         uint32_t seq_pos,
                         uint32_t stream_id) noexcept {
    const auto r = philox4x32_10(seed, seq_pos, stream_id);
    return static_cast<float>(r[0] >> 8u) * (1.0f / 16777216.0f);
}

uint32_t sample_from_logits(const float* logits,
                            uint32_t vocab_size,
                            const SamplingParams& params,
                            SamplerScratch& scratch,
                            float* out_prob) noexcept {
    if (logits == nullptr || vocab_size == 0u) {
        if (out_prob != nullptr) *out_prob = 0.0f;
        return 0u;
    }
    if (const auto* ids = params.compact_ids(logits))
        return sample_from_topk(ids, logits, 64, params, scratch, out_prob);
    // Ensure the small candidate workspace exists even if caller constructed
    // a deliberately tiny scratch; all real work for K<=64 is allocation-free.
    return sample_full_logits(logits, vocab_size, params, scratch, out_prob);
}

uint32_t sample_from_topk(const uint32_t* ids,
                          const float* logits,
                          uint32_t count,
                          const SamplingParams& params,
                          SamplerScratch& scratch,
                          float* out_prob) noexcept {
    if (ids == nullptr || logits == nullptr || count == 0u) {
        if (out_prob != nullptr) *out_prob = 0.0f;
        return 0u;
    }

    GenHistoryView view{};
    rebuild_generated_counts(params, scratch, &view);

    uint32_t wanted_k = params.top_k;
    if (wanted_k == 0u || wanted_k > count) wanted_k = count;

    if (count <= kSamplerFastTopK && wanted_k <= kSamplerFastTopK) {
        uint32_t n = 0u;
        uint32_t* out_ids = scratch.top_ids.data();
        float* out_ls = scratch.top_logits.data();
        for (uint32_t i = 0u; i < count; ++i) {
            const float l = adjusted_logit(ids[i], logits[i], params, scratch, view);
            if (!(l > -std::numeric_limits<float>::infinity())) continue;
            insert_topk(out_ids, out_ls, n, wanted_k, ids[i], l);
        }
        return sample_sorted_candidates(out_ids, out_ls, n, params, scratch, out_prob);
    }

    if (scratch.cand_ids.size() < count || scratch.cand_logits.size() < count) {
        // Under-sized scratch fallback: scan top-64 slots only.
        const uint32_t fallback_cap = std::min<uint32_t>(wanted_k, kSamplerFastTopK);
        uint32_t n = 0u;
        uint32_t* out_ids = scratch.top_ids.data();
        float* out_ls = scratch.top_logits.data();
        for (uint32_t i = 0u; i < count; ++i) {
            const float l = adjusted_logit(ids[i], logits[i], params, scratch, view);
            if (!(l > -std::numeric_limits<float>::infinity())) continue;
            insert_topk(out_ids, out_ls, n, fallback_cap, ids[i], l);
        }
        return sample_sorted_candidates(out_ids, out_ls, n, params, scratch, out_prob);
    }

    uint32_t n = 0u;
    uint32_t* out_ids = scratch.cand_ids.data();
    float* out_ls = scratch.cand_logits.data();
    for (uint32_t i = 0u; i < count; ++i) {
        const float l = adjusted_logit(ids[i], logits[i], params, scratch, view);
        if (!(l > -std::numeric_limits<float>::infinity())) continue;
        if (std::isnan(l)) continue;
        out_ids[n] = ids[i];
        out_ls[n] = l;
        ++n;
    }
    heapsort_parallel(out_ids, out_ls, n);
    const uint32_t final_n = std::min(n, wanted_k);
    return sample_sorted_candidates(out_ids, out_ls, final_n, params, scratch, out_prob);
}

namespace {

void fill_dense_from_sorted(const uint32_t* ids,
                            const float* logits,
                            uint32_t n,
                            const SamplingParams& params,
                            SamplerScratch& scratch,
                            float* out_probs,
                            uint32_t vocab_size) noexcept {
    double sum_final = 0.0;
    const uint32_t final_count = compute_processed_weights(
        logits, n, params, scratch, &sum_final);
    if (final_count == 0u || !(sum_final > 0.0)) {
        out_probs[0] = 1.0f;
        return;
    }
    const double inv = 1.0 / sum_final;
    for (uint32_t i = 0u; i < final_count; ++i) {
        const uint32_t id = ids[i];
        if (id < vocab_size) {
            out_probs[id] = static_cast<float>(scratch.weights[i] * inv);
        }
    }
    if (scratch.observe_targets && out_probs == scratch.spec_p.data() && ids[0] < vocab_size) {
        scratch.targets[scratch.target_rows++ % scratch.targets.size()] = {
            params.seq_pos, ids[0], final_count, logits[0],
            n > 1 ? logits[0] - logits[1] : 0.0f, out_probs[ids[0]]};
    }
}

} // namespace

void build_processed_distribution(const float* logits,
                                  uint32_t vocab_size,
                                  const SamplingParams& params,
                                  SamplerScratch& scratch,
                                  float* out_probs) noexcept {
    scratch.target_candidates = 0;
    if (out_probs == nullptr || vocab_size == 0u) return;
    const auto* compact = params.compact_ids(logits);
    if (!compact || scratch.dense_target) {
        std::fill(out_probs, out_probs + vocab_size, 0.0f);
    } else {
        for (unsigned i = 0; i < scratch.previous_count; ++i)
            out_probs[scratch.previous_target[i]] = 0;
    }
    scratch.dense_target = true;
    if (logits == nullptr) {
        out_probs[0] = 1.0f;
        return;
    }
    const size_t need = std::max<size_t>(static_cast<size_t>(vocab_size),
                                         static_cast<size_t>(kSamplerFastTopK));
    if (scratch.weights.size() < need ||
        scratch.gen_counts.size() < need) {
        scratch.prepare(vocab_size);
    }

    GenHistoryView view{};
    rebuild_generated_counts(params, scratch, &view);

    const bool greedy = !(params.temperature > 0.0f) ||
                        !std::isfinite(params.temperature);
    if (greedy) {
        uint32_t best_id = 0u;
        float best_l = -std::numeric_limits<float>::infinity();
        bool found = false;
        for (uint32_t id = 0u; id < vocab_size; ++id) {
            const float l = adjusted_logit(id, logits[id], params, scratch, view);
            if (!(l > -std::numeric_limits<float>::infinity())) continue;
            if (std::isnan(l)) continue;
            if (!found || better_candidate(id, l, best_id, best_l)) {
                best_id = id;
                best_l = l;
                found = true;
            }
        }
        out_probs[found ? best_id : 0u] = 1.0f;
        return;
    }

    uint32_t wanted_k = params.top_k;
    if (wanted_k == 0u || wanted_k > vocab_size) wanted_k = vocab_size;

    if (wanted_k <= kSamplerFastTopK) {
        uint32_t n = 0u;
        const uint32_t cap = std::min<uint32_t>(wanted_k, kSamplerFastTopK);
        uint32_t* ids = scratch.top_ids.data();
        float* ls = scratch.top_logits.data();
        if (!compact) {
            n = select_full_topk(logits, vocab_size, cap, params, scratch, view, ids, ls);
        } else {
            for (uint32_t i = 0; i < 64u; ++i) {
                const uint32_t id = compact[i];
                if (id >= vocab_size) continue;
                const float l = adjusted_logit(id, logits[i], params, scratch, view);
                if (!(l > -std::numeric_limits<float>::infinity())) continue;
                insert_topk(ids, ls, n, cap, id, l);
            }
        }
        fill_dense_from_sorted(ids, ls, n, params, scratch, out_probs, vocab_size);
        if (out_probs == scratch.spec_p.data() && n && out_probs[ids[0]] > 0) {
            scratch.target_candidates = n;
            scratch.previous_count = n;
            std::copy_n(ids, n, scratch.previous_target.data());
            scratch.dense_target = false;
        }
        return;
    }

    if (scratch.cand_ids.size() < vocab_size ||
        scratch.cand_logits.size() < vocab_size) {
        const uint32_t cap = std::min<uint32_t>(wanted_k, kSamplerFastTopK);
        uint32_t n = 0u;
        uint32_t* ids = scratch.top_ids.data();
        float* ls = scratch.top_logits.data();
        n = select_full_topk(logits, vocab_size, cap, params, scratch, view, ids, ls);
        fill_dense_from_sorted(ids, ls, n, params, scratch, out_probs, vocab_size);
        return;
    }

    uint32_t n = 0u;
    uint32_t* ids = scratch.cand_ids.data();
    float* ls = scratch.cand_logits.data();
    for (uint32_t id = 0u; id < vocab_size; ++id) {
        const float l = adjusted_logit(id, logits[id], params, scratch, view);
        if (!(l > -std::numeric_limits<float>::infinity())) continue;
        if (std::isnan(l)) continue;
        ids[n] = id;
        ls[n] = l;
        ++n;
    }
    heapsort_parallel(ids, ls, n);
    const uint32_t final_n = std::min(n, wanted_k);
    fill_dense_from_sorted(ids, ls, final_n, params, scratch, out_probs, vocab_size);
}

uint32_t speculative_verify_1draft(const float* verify_logits,
                                   uint32_t vocab_size,
                                   const float* draft_probs,
                                   uint32_t draft_token,
                                   const SamplingParams& params,
                                   SamplerScratch& scratch,
                                   bool* out_accepted,
                                   float* out_prob) noexcept {
    if (out_accepted != nullptr) *out_accepted = false;
    if (out_prob != nullptr) *out_prob = 0.0f;
    if (vocab_size == 0u || verify_logits == nullptr) return draft_token;

    if (scratch.spec_verify_logits.size() < vocab_size ||
        scratch.spec_p.size() < vocab_size ||
        scratch.spec_residual.size() < vocab_size) {
        // Prepared scratch is allocation-free; this is only for an
        // under-sized caller and keeps the operation correct.
        scratch.prepare(vocab_size);
    }
    build_processed_distribution(verify_logits,
                                 vocab_size, params, scratch,
                                 scratch.spec_p.data());

    const bool greedy = !(params.temperature > 0.0f) ||
                        !std::isfinite(params.temperature);
    if (greedy) {
        uint32_t best_id = 0u;
        float best_p = scratch.spec_p[0];
        for (uint32_t id = 1u; id < vocab_size; ++id) {
            const float p = scratch.spec_p[id];
            if (p > best_p) {
                best_p = p;
                best_id = id;
            }
        }
        const bool accept = (draft_token == best_id);
        if (out_accepted != nullptr) *out_accepted = accept;
        if (out_prob != nullptr) *out_prob = (best_p > 0.0f) ? 1.0f : 0.0f;
        return accept ? draft_token : best_id;
    }

    const float q_d = (draft_probs != nullptr && draft_token < vocab_size)
                          ? draft_probs[draft_token] : 0.0f;
    const float p_d = (draft_token < vocab_size)
                          ? scratch.spec_p[draft_token] : 0.0f;

    bool accept = false;
    if (q_d > 0.0f && std::isfinite(q_d) && p_d > 0.0f) {
        const float u = philox_uniform_f32(params.seed, params.seq_pos,
                                           params.stream_id);
        accept = (u * q_d <= p_d);
    }
    if (accept) {
        if (out_accepted != nullptr) *out_accepted = true;
        if (out_prob != nullptr) *out_prob = p_d;
        return draft_token;
    }

    const uint32_t residual_stream = params.stream_id ^ 0x9E3779B9u;
    const float u_res = philox_uniform_f32(params.seed, params.seq_pos,
                                           residual_stream);

    double sum_r = 0.0;
    float* residue = scratch.spec_residual.data();
    // Outside target support max(p-q,0) vanishes. Retain ascending vocabulary
    // order for bit-identical normalization and inverse-CDF sampling.
    const unsigned n = scratch.target_candidates;
    if (n) std::sort(scratch.top_ids.begin(), scratch.top_ids.begin()+n);
    const unsigned limit = n ? n : vocab_size;
    for (uint32_t i = 0; i < limit; ++i) {
        const unsigned id = n ? scratch.top_ids[i] : i;
        float pv = scratch.spec_p[id];
        float qv = (draft_probs != nullptr) ? draft_probs[id] : 0.0f;
        if (!std::isfinite(pv) || pv < 0.0f) pv = 0.0f;
        if (!std::isfinite(qv) || qv < 0.0f) qv = 0.0f;
        const float r = std::max(0.0f, pv - qv);
        residue[id] = r;
        sum_r += static_cast<double>(r);
    }

    uint32_t chosen = 0u;
    if (sum_r > 1e-12) {
        const double u = static_cast<double>(u_res);
        double cdf = 0.0;
        uint32_t last = 0u;
        bool have_last = false;
        for (uint32_t i = 0; i < limit; ++i) {
            const unsigned id = n ? scratch.top_ids[i] : i;
            const double pr = static_cast<double>(residue[id]) / sum_r;
            if (pr > 0.0) {
                last = id;
                have_last = true;
            }
            cdf += pr;
            if (u < cdf) {
                chosen = id;
                if (out_prob != nullptr) {
                    *out_prob = static_cast<float>(pr);
                }
                return chosen;
            }
        }
        chosen = have_last ? last : 0u;
        if (out_prob != nullptr) {
            *out_prob = have_last
                            ? static_cast<float>(static_cast<double>(residue[chosen]) / sum_r)
                            : 0.0f;
        }
        return chosen;
    }

    // Residual mass below threshold (e.g. q == p): fall back to p_0.
    double sum_p = 0.0;
    for (uint32_t id = 0u; id < vocab_size; ++id) {
        const float pv = scratch.spec_p[id];
        if (std::isfinite(pv) && pv > 0.0f) sum_p += static_cast<double>(pv);
    }
    if (!(sum_p > 0.0)) {
        if (out_prob != nullptr) *out_prob = 0.0f;
        return 0u;
    }
    const double u = static_cast<double>(u_res);
    double cdf = 0.0;
    uint32_t last = 0u;
    bool have_last = false;
    for (uint32_t id = 0u; id < vocab_size; ++id) {
        const float pv = scratch.spec_p[id];
        const double pr = (std::isfinite(pv) && pv > 0.0f)
                              ? static_cast<double>(pv) / sum_p
                              : 0.0;
        if (pr > 0.0) {
            last = id;
            have_last = true;
        }
        cdf += pr;
        if (u < cdf) {
            chosen = id;
            if (out_prob != nullptr) *out_prob = static_cast<float>(pr);
            return chosen;
        }
    }
    chosen = have_last ? last : 0u;
    if (out_prob != nullptr) {
        const float pv = scratch.spec_p[chosen];
        *out_prob = (have_last && std::isfinite(pv) && pv > 0.0f)
                        ? static_cast<float>(static_cast<double>(pv) / sum_p)
                        : 0.0f;
    }
    return chosen;
}

uint32_t speculative_verify_1draft_dirac(const float* verify_logits,
                                         uint32_t vocab_size,
                                         uint32_t draft_token,
                                         const SamplingParams& params,
                                         SamplerScratch& scratch,
                                         bool* out_accepted,
                                         float* out_prob) noexcept {
    if (out_accepted != nullptr) *out_accepted = false;
    if (out_prob != nullptr) *out_prob = 0.0f;
    if (vocab_size == 0u || verify_logits == nullptr) return draft_token;

    if (scratch.spec_verify_logits.size() < vocab_size ||
        scratch.spec_p.size() < vocab_size) {
        scratch.prepare(vocab_size);
    }
    build_processed_distribution(verify_logits,
                                 vocab_size, params, scratch,
                                 scratch.spec_p.data());

    const bool greedy = !(params.temperature > 0.0f) ||
                        !std::isfinite(params.temperature);
    if (greedy) {
        uint32_t best_id = 0u;
        float best_p = scratch.spec_p[0];
        for (uint32_t id = 1u; id < vocab_size; ++id) {
            const float p = scratch.spec_p[id];
            if (p > best_p) {
                best_p = p;
                best_id = id;
            }
        }
        const bool accept = (draft_token == best_id);
        if (out_accepted != nullptr) *out_accepted = accept;
        if (out_prob != nullptr) *out_prob = (best_p > 0.0f) ? 1.0f : 0.0f;
        return accept ? draft_token : best_id;
    }

    const float p_d = (draft_token < vocab_size && std::isfinite(scratch.spec_p[draft_token]) &&
                       scratch.spec_p[draft_token] > 0.0f)
                          ? scratch.spec_p[draft_token]
                          : 0.0f;

    if (p_d > 0.0f) {
        const float u = philox_uniform_f32(params.seed, params.seq_pos,
                                           params.stream_id);
        if (u < p_d) {
            if (out_accepted != nullptr) *out_accepted = true;
            if (out_prob != nullptr) *out_prob = p_d;
            return draft_token;
        }
    }

    // Rejected: zero p(draft_token), renormalize over x != draft_token, and sample.
    const auto n = scratch.target_candidates;
    if (n) std::sort(scratch.top_ids.begin(), scratch.top_ids.begin() + n);
    double sum_rem = 0.0;
    for (uint32_t i = 0; i < (n ? n : vocab_size); ++i) {
        const uint32_t id = n ? scratch.top_ids[i] : i;
        if (id == draft_token) continue;
        const float pv = scratch.spec_p[id];
        if (std::isfinite(pv) && pv > 0.0f) sum_rem += static_cast<double>(pv);
    }

    if (!(sum_rem > 1e-12)) {
        // p_0 was concentrated at draft_token (e.g. p_d == 1.0).
        if (out_accepted != nullptr) *out_accepted = (p_d > 0.0f);
        if (out_prob != nullptr) *out_prob = p_d;
        return (p_d > 0.0f) ? draft_token : 0u;
    }

    const uint32_t residual_stream = params.stream_id ^ 0x9E3779B9u;
    const double u_res = static_cast<double>(
        philox_uniform_f32(params.seed, params.seq_pos, residual_stream));
    double cdf = 0.0;
    uint32_t last = 0u;
    bool have_last = false;
    for (uint32_t i = 0; i < (n ? n : vocab_size); ++i) {
        const uint32_t id = n ? scratch.top_ids[i] : i;
        if (id == draft_token) continue;
        const float pv = scratch.spec_p[id];
        if (!std::isfinite(pv) || pv <= 0.0f) continue;
        const double pr = static_cast<double>(pv) / sum_rem;
        last = id;
        have_last = true;
        cdf += pr;
        if (u_res < cdf) {
            if (out_prob != nullptr) *out_prob = static_cast<float>(pr);
            return id;
        }
    }
    const uint32_t chosen = have_last ? last : 0u;
    if (out_prob != nullptr) {
        const float pv = scratch.spec_p[chosen];
        *out_prob = (have_last && std::isfinite(pv) && pv > 0.0f)
                        ? static_cast<float>(static_cast<double>(pv) / sum_rem)
                        : 0.0f;
    }
    return chosen;
}

uint32_t sample_and_build_processed_distribution(const float* shortlist_logits,
                                const uint32_t* shortlist_ids,
                                uint32_t shortlist_k,
                                uint32_t vocab_size,
                                const SamplingParams& params,
                                SamplerScratch& scratch,
                                float* out_q_full,
                                float* max_prob, float prefix, float threshold,
                                SparseProposal& sparse) noexcept {
    if (!shortlist_logits || !shortlist_k || !vocab_size || !max_prob || !out_q_full ||
        (!shortlist_ids && shortlist_k != vocab_size) || shortlist_k > vocab_size ||
        scratch.cand_ids.size() < vocab_size) return UINT32_MAX;
    // Keep the verification lookup indexed by vocab ID, touching only previous
    // support on sparse turns. The three proposal slots have independent backing.
    if (sparse.indexed) {
        for (uint32_t i = 0; i < sparse.count; ++i) out_q_full[sparse.ids[i]] = 0;
    } else {
        std::fill_n(out_q_full, vocab_size, 0.0f);
    }
    sparse.count = 0;
    sparse.indexed = params.top_k > 0 && params.top_k <= 64;
    GenHistoryView view{};
    rebuild_generated_counts(params, scratch, &view);

    const uint32_t k = params.top_k ? std::min(params.top_k, shortlist_k) : shortlist_k;
    auto* ids = scratch.cand_ids.data();
    auto* ls = scratch.cand_logits.data();
    uint32_t n = 0;
    if (!shortlist_ids && k <= 64) {
        n = select_full_topk(shortlist_logits, vocab_size, k, params, scratch, view, ids, ls);
    } else {
        for (uint32_t i = 0; i < shortlist_k; ++i) {
            const uint32_t id = shortlist_ids ? shortlist_ids[i] : i;
            if (id >= vocab_size) continue;
            const float v = adjusted_logit(id, shortlist_logits[i], params, scratch, view);
            if (!(v > -std::numeric_limits<float>::infinity())) continue;
            if (k <= 64) insert_topk(ids, ls, n, k, id, v);
            else { ids[n] = id; ls[n++] = v; }
        }
    }
    if (k > 64) heapsort_parallel(ids, ls, n);
    double sum = 0;
    uint32_t count = n && params.temperature > 0 && std::isfinite(params.temperature)
        ? compute_processed_weights(ls, std::min(n, k), params, scratch, &sum) : 0;
    if (!count) {
        if (!n) ids[0] = 0;
        count = 1;
        scratch.weights[0] = sum = 1;
    }
    *max_prob = static_cast<float>(scratch.weights[0] / sum);
    if (prefix * *max_prob < threshold) return UINT32_MAX;
    const double u = philox_uniform_f32(params.seed, params.seq_pos, params.stream_id);
    const double inv = 1.0 / sum;
    double cdf = 0;
    uint32_t chosen = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) {
        const float prob = static_cast<float>(scratch.weights[i] * inv);
        out_q_full[ids[i]] = prob;
        if (sparse.indexed) {
            sparse.ids[i] = ids[i];
            sparse.probs[i] = prob;
            ++sparse.count;
        }
        cdf += scratch.weights[i] / sum;
        if (chosen == UINT32_MAX && u < cdf) chosen = ids[i];
    }
    return chosen == UINT32_MAX ? ids[count - 1] : chosen;
}

uint32_t sample_draft_shortlist(const float* shortlist_logits,
                                const uint32_t* shortlist_ids,
                                uint32_t shortlist_k,
                                uint32_t vocab_size,
                                const SamplingParams& params,
                                SamplerScratch& scratch,
                                float* out_q_full,
                                float* out_prob) noexcept {
    if (out_q_full != nullptr && vocab_size > 0u) {
        std::fill(out_q_full, out_q_full + vocab_size, 0.0f);
    }
    if (shortlist_logits == nullptr || shortlist_ids == nullptr ||
        shortlist_k == 0u || vocab_size == 0u) {
        if (out_q_full != nullptr && vocab_size > 0u) out_q_full[0] = 1.0f;
        if (out_prob != nullptr) *out_prob = 0.0f;
        return 0u;
    }

    const size_t need = std::max<size_t>(static_cast<size_t>(vocab_size),
                                         static_cast<size_t>(kSamplerFastTopK));
    if (scratch.weights.size() < need || scratch.gen_counts.size() < need) {
        scratch.prepare(vocab_size);
    }

    GenHistoryView view{};
    rebuild_generated_counts(params, scratch, &view);

    const bool greedy = !(params.temperature > 0.0f) ||
                        !std::isfinite(params.temperature);
    if (greedy) {
        uint32_t best_id = 0u;
        float best_l = -std::numeric_limits<float>::infinity();
        bool found = false;
        for (uint32_t i = 0u; i < shortlist_k; ++i) {
            const uint32_t id = shortlist_ids[i];
            if (id >= vocab_size) continue;
            const float l = adjusted_logit(id, shortlist_logits[i], params, scratch, view);
            if (!(l > -std::numeric_limits<float>::infinity()) || std::isnan(l)) continue;
            if (!found || better_candidate(id, l, best_id, best_l)) {
                best_id = id;
                best_l = l;
                found = true;
            }
        }
        const uint32_t chosen = found ? best_id : 0u;
        if (out_q_full != nullptr) out_q_full[chosen] = 1.0f;
        if (out_prob != nullptr) *out_prob = found ? 1.0f : 0.0f;
        return chosen;
    }

    uint32_t wanted_k = params.top_k;
    if (wanted_k == 0u || wanted_k > shortlist_k) wanted_k = shortlist_k;

    if (wanted_k <= kSamplerFastTopK) {
        const uint32_t cap = std::min<uint32_t>(wanted_k, kSamplerFastTopK);
        uint32_t n = 0u;
        uint32_t* ids = scratch.top_ids.data();
        float* ls = scratch.top_logits.data();
        for (uint32_t i = 0u; i < shortlist_k; ++i) {
            const uint32_t id = shortlist_ids[i];
            if (id >= vocab_size) continue;
            const float l = adjusted_logit(id, shortlist_logits[i], params, scratch, view);
            if (!(l > -std::numeric_limits<float>::infinity()) || std::isnan(l)) continue;
            insert_topk(ids, ls, n, cap, id, l);
        }
        if (out_q_full != nullptr) {
            fill_dense_from_sorted(ids, ls, n, params, scratch, out_q_full, vocab_size);
        }
        return sample_sorted_candidates(ids, ls, n, params, scratch, out_prob);
    }

    const uint32_t limit = std::min<uint32_t>(shortlist_k, static_cast<uint32_t>(scratch.cand_ids.size()));
    uint32_t n = 0u;
    uint32_t* ids = scratch.cand_ids.data();
    float* ls = scratch.cand_logits.data();
    for (uint32_t i = 0u; i < limit; ++i) {
        const uint32_t id = shortlist_ids[i];
        if (id >= vocab_size) continue;
        const float l = adjusted_logit(id, shortlist_logits[i], params, scratch, view);
        if (!(l > -std::numeric_limits<float>::infinity()) || std::isnan(l)) continue;
        ids[n] = id;
        ls[n] = l;
        ++n;
    }
    heapsort_parallel(ids, ls, n);
    const uint32_t final_n = std::min(n, wanted_k);
    if (out_q_full != nullptr) {
        fill_dense_from_sorted(ids, ls, final_n, params, scratch, out_q_full, vocab_size);
    }
    return sample_sorted_candidates(ids, ls, final_n, params, scratch, out_prob);
}

SpeculativeVerify2Result speculative_verify_2draft(const float* verify_logits_0,
                                                   const float* verify_logits_1,
                                                   const float* verify_logits_2,
                                                   uint32_t vocab_size,
                                                   const float* draft_probs_0,
                                                   const float* draft_probs_1,
                                                   uint32_t d0,
                                                   uint32_t d1,
                                                   const SamplingParams& params,
                                                   SamplerScratch& scratch) noexcept {
    SpeculativeVerify2Result res{};
    res.in_think_after = params.in_think;
    if (vocab_size == 0u || verify_logits_0 == nullptr) {
        res.accepted_count = 1u;
        res.accepted_drafts = 0u;
        res.tokens[0] = d0;
        return res;
    }

    auto advance_think = [&](bool cur, uint32_t tok) noexcept -> bool {
        if (sampler_token_opens_think(tok, params)) return true;
        if (sampler_token_closes_think(tok, params)) return false;
        return cur;
    };

    // Step 0: Verify d0 against p0 (verify_logits_0) with exact rejection sampling.
    bool acc0 = false;
    const uint32_t t0 = speculative_verify_1draft(
        verify_logits_0, vocab_size, draft_probs_0, d0, params, scratch, &acc0, nullptr);
    if (!acc0) {
        res.accepted_count  = 1u;
        res.accepted_drafts = 0u;
        res.tokens[0]       = t0;
        res.in_think_after  = advance_think(params.in_think, t0);
        return res;
    }

    // d0 accepted! Advance think state and temporarily include d0 in generated-token penalty counts.
    const bool in_think_1 = advance_think(params.in_think, d0);
    SamplingParams p1 = params;
    p1.seq_pos  = params.seq_pos + 1u;
    p1.in_think = in_think_1;
    if (p1.extra_generated_count < 2u) {
        p1.extra_generated_ids[p1.extra_generated_count++] = d0;
    }

    if (verify_logits_1 == nullptr) {
        res.accepted_count  = 1u;
        res.accepted_drafts = 1u;
        res.tokens[0]       = d0;
        res.in_think_after  = in_think_1;
        return res;
    }

    // Step 1: Verify d1 against p1 (verify_logits_1) with exact rejection sampling.
    bool acc1 = false;
    const uint32_t t1 = speculative_verify_1draft(
        verify_logits_1, vocab_size, draft_probs_1, d1, p1, scratch, &acc1, nullptr);
    if (!acc1) {
        res.accepted_count  = 2u;
        res.accepted_drafts = 1u;
        res.tokens[0]       = d0;
        res.tokens[1]       = t1;
        res.in_think_after  = advance_think(in_think_1, t1);
        return res;
    }

    // Both d0 and d1 accepted! Advance think state, include {d0, d1} in penalty counts,
    // and sample bonus token t2 from p2 (verify_logits_2).
    const bool in_think_2 = advance_think(in_think_1, d1);
    SamplingParams p2 = p1;
    p2.seq_pos  = params.seq_pos + 2u;
    p2.in_think = in_think_2;
    if (p2.extra_generated_count < 2u) {
        p2.extra_generated_ids[p2.extra_generated_count++] = d1;
    }

    if (verify_logits_2 == nullptr) {
        res.accepted_count  = 2u;
        res.accepted_drafts = 2u;
        res.tokens[0]       = d0;
        res.tokens[1]       = d1;
        res.in_think_after  = in_think_2;
        return res;
    }

    const uint32_t t2 = sample_from_logits(verify_logits_2, vocab_size, p2, scratch, nullptr);
    res.accepted_count  = 3u;
    res.accepted_drafts = 2u;
    res.tokens[0]       = d0;
    res.tokens[1]       = d1;
    res.tokens[2]       = t2;
    res.in_think_after  = advance_think(in_think_2, t2);
    return res;
}

SpeculativeVerify3Result speculative_verify_3draft_dirac(
    const float* p0, const float* p1, const float* p2, const float* p3,
    uint32_t vocab, uint32_t d0, uint32_t d1, uint32_t d2,
    const SamplingParams& params, SamplerScratch& scratch) noexcept {
    SpeculativeVerify3Result result{};
    SamplingParams step = params;
    const float* logits[] = {p0, p1, p2, p3};
    const uint32_t drafts[] = {d0, d1, d2};
    for (uint32_t i = 0; i < 4; ++i) {
        bool accepted = false;
        const auto token = i == 3 ? sample_from_logits(logits[i], vocab, step, scratch)
            : speculative_verify_1draft_dirac(logits[i], vocab, drafts[i], step, scratch, &accepted);
        result.tokens[i] = token;
        result.accepted_count = i + 1;
        if (sampler_token_opens_think(token, step)) step.in_think = true;
        if (sampler_token_closes_think(token, step)) step.in_think = false;
        result.in_think_after = step.in_think;
        if (!accepted) break;
        ++result.accepted_drafts;
        ++step.seq_pos;
        if (step.extra_generated_count < 3)
            step.extra_generated_ids[step.extra_generated_count++] = token;
    }
    return result;
}

SpeculativeVerify3Result speculative_verify_3draft(const float* verify_logits_0,
                                                   const float* verify_logits_1,
                                                   const float* verify_logits_2,
                                                   const float* verify_logits_3,
                                                   uint32_t vocab_size,
                                                   const float* draft_probs_0,
                                                   const float* draft_probs_1,
                                                   const float* draft_probs_2,
                                                   uint32_t d0,
                                                   uint32_t d1,
                                                   uint32_t d2,
                                                   const SamplingParams& params,
                                                   SamplerScratch& scratch) noexcept {
    SpeculativeVerify3Result res{};
    res.in_think_after = params.in_think;
    if (vocab_size == 0u || verify_logits_0 == nullptr) {
        res.accepted_count  = 1u;
        res.accepted_drafts = 0u;
        res.tokens[0]       = d0;
        return res;
    }

    auto advance_think = [&](bool cur, uint32_t tok) noexcept -> bool {
        if (sampler_token_opens_think(tok, params)) return true;
        if (sampler_token_closes_think(tok, params)) return false;
        return cur;
    };

    // Step 0: Verify d0 against p0
    bool acc0 = false;
    const uint32_t t0 = speculative_verify_1draft(
        verify_logits_0, vocab_size, draft_probs_0, d0, params, scratch, &acc0, nullptr);
    if (!acc0) {
        res.accepted_count  = 1u;
        res.accepted_drafts = 0u;
        res.tokens[0]       = t0;
        res.in_think_after  = advance_think(params.in_think, t0);
        return res;
    }

    const bool in_think_1 = advance_think(params.in_think, d0);
    SamplingParams p1 = params;
    p1.seq_pos  = params.seq_pos + 1u;
    p1.in_think = in_think_1;
    if (p1.extra_generated_count < 3u) {
        p1.extra_generated_ids[p1.extra_generated_count++] = d0;
    }
    if (verify_logits_1 == nullptr) {
        res.accepted_count  = 1u;
        res.accepted_drafts = 1u;
        res.tokens[0]       = d0;
        res.in_think_after  = in_think_1;
        return res;
    }

    // Step 1: Verify d1 against p1
    bool acc1 = false;
    const uint32_t t1 = speculative_verify_1draft(
        verify_logits_1, vocab_size, draft_probs_1, d1, p1, scratch, &acc1, nullptr);
    if (!acc1) {
        res.accepted_count  = 2u;
        res.accepted_drafts = 1u;
        res.tokens[0]       = d0;
        res.tokens[1]       = t1;
        res.in_think_after  = advance_think(in_think_1, t1);
        return res;
    }

    const bool in_think_2 = advance_think(in_think_1, d1);
    SamplingParams p2 = p1;
    p2.seq_pos  = params.seq_pos + 2u;
    p2.in_think = in_think_2;
    if (p2.extra_generated_count < 3u) {
        p2.extra_generated_ids[p2.extra_generated_count++] = d1;
    }
    if (verify_logits_2 == nullptr) {
        res.accepted_count  = 2u;
        res.accepted_drafts = 2u;
        res.tokens[0]       = d0;
        res.tokens[1]       = d1;
        res.in_think_after  = in_think_2;
        return res;
    }

    // Step 2: Verify d2 against p2
    bool acc2 = false;
    const uint32_t t2 = speculative_verify_1draft(
        verify_logits_2, vocab_size, draft_probs_2, d2, p2, scratch, &acc2, nullptr);
    if (!acc2) {
        res.accepted_count  = 3u;
        res.accepted_drafts = 2u;
        res.tokens[0]       = d0;
        res.tokens[1]       = d1;
        res.tokens[2]       = t2;
        res.in_think_after  = advance_think(in_think_2, t2);
        return res;
    }

    // All three drafts d0, d1, d2 accepted! Sample bonus token t3 from p3.
    const bool in_think_3 = advance_think(in_think_2, d2);
    SamplingParams p3 = p2;
    p3.seq_pos  = params.seq_pos + 3u;
    p3.in_think = in_think_3;
    if (p3.extra_generated_count < 3u) {
        p3.extra_generated_ids[p3.extra_generated_count++] = d2;
    }
    if (verify_logits_3 == nullptr) {
        res.accepted_count  = 3u;
        res.accepted_drafts = 3u;
        res.tokens[0]       = d0;
        res.tokens[1]       = d1;
        res.tokens[2]       = d2;
        res.in_think_after  = in_think_3;
        return res;
    }

    const uint32_t t3 = sample_from_logits(verify_logits_3, vocab_size, p3, scratch, nullptr);
    res.accepted_count  = 4u;
    res.accepted_drafts = 3u;
    res.tokens[0]       = d0;
    res.tokens[1]       = d1;
    res.tokens[2]       = d2;
    res.tokens[3]       = t3;
    res.in_think_after  = advance_think(in_think_3, t3);
    return res;
}

SpeculativeVerify2Result speculative_verify_2draft_dirac(const float* verify_logits_0,
                                                         const float* verify_logits_1,
                                                         const float* verify_logits_2,
                                                         uint32_t vocab_size,
                                                         uint32_t d0,
                                                         uint32_t d1,
                                                         const SamplingParams& params,
                                                         SamplerScratch& scratch) noexcept {
    SpeculativeVerify2Result res{};
    bool cur_think = params.in_think;

    auto update_think = [&](uint32_t tok) noexcept {
        if (sampler_token_opens_think(tok, params))  cur_think = true;
        if (sampler_token_closes_think(tok, params)) cur_think = false;
    };

    // Step 0: verify d0 against p0 (Dirac draft)
    SamplingParams p0 = params;
    p0.in_think = cur_think;
    bool acc0 = false;
    const uint32_t t0 = speculative_verify_1draft_dirac(
        verify_logits_0, vocab_size, d0, p0, scratch, &acc0, nullptr);
    update_think(t0);
    if (!acc0) {
        res.accepted_count  = 1u;
        res.accepted_drafts = 0u;
        res.tokens[0]       = t0;
        res.in_think_after  = cur_think;
        return res;
    }

    // Step 1: d0 accepted; include d0 in penalty counts and verify d1 against p1
    SamplingParams p1 = params;
    p1.seq_pos  = params.seq_pos + 1u;
    p1.in_think = cur_think;
    if (p1.extra_generated_count < 3u) {
        p1.extra_generated_ids[p1.extra_generated_count++] = d0;
    }
    bool acc1 = false;
    const uint32_t t1 = speculative_verify_1draft_dirac(
        verify_logits_1, vocab_size, d1, p1, scratch, &acc1, nullptr);
    update_think(t1);
    if (!acc1) {
        res.accepted_count  = 2u;
        res.accepted_drafts = 1u;
        res.tokens[0]       = d0;
        res.tokens[1]       = t1;
        res.in_think_after  = cur_think;
        return res;
    }

    // Step 2: both d0 and d1 accepted; include {d0, d1} in penalties and sample bonus t2 from p2
    SamplingParams p2 = params;
    p2.seq_pos  = params.seq_pos + 2u;
    p2.in_think = cur_think;
    if (p2.extra_generated_count < 3u) {
        p2.extra_generated_ids[p2.extra_generated_count++] = d0;
    }
    if (p2.extra_generated_count < 3u) {
        p2.extra_generated_ids[p2.extra_generated_count++] = d1;
    }
    const uint32_t t2 = sample_from_logits(verify_logits_2, vocab_size, p2, scratch, nullptr);
    update_think(t2);

    res.accepted_count  = 3u;
    res.accepted_drafts = 2u;
    res.tokens[0]       = d0;
    res.tokens[1]       = d1;
    res.tokens[2]       = t2;
    res.in_think_after  = cur_think;
    return res;
}

bool sampler_token_opens_think(uint32_t token_id,
                               const SamplingParams& params) noexcept {
    return token_id == params.think_open_token_id;
}

bool sampler_token_closes_think(uint32_t token_id,
                                const SamplingParams& params) noexcept {
    return token_id == params.think_close_token_id;
}

} // namespace qwen4
