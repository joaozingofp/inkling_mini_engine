#include <cstring>
#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <utility>
#include <vector>

#include "qwen4/prompt_lookup.h"
#include "qwen4/sampler.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

// ---------------------------------------------------------------------------
// Heap allocation counter for the zero-allocation gate.
// ---------------------------------------------------------------------------
namespace {
bool     g_count_allocations = false;
uint64_t g_alloc_count       = 0ULL;
} // namespace

void* operator new(std::size_t sz) {
    if (g_count_allocations) ++g_alloc_count;
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t sz) {
    if (g_count_allocations) ++g_alloc_count;
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void* operator new(std::size_t sz, std::align_val_t al) {
    if (g_count_allocations) ++g_alloc_count;
    const std::size_t a = static_cast<std::size_t>(al);
    const std::size_t rounded = ((sz + a - 1u) / a) * a;
    void* p = std::aligned_alloc(a, rounded == 0u ? a : rounded);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t sz, std::align_val_t al) {
    if (g_count_allocations) ++g_alloc_count;
    const std::size_t a = static_cast<std::size_t>(al);
    const std::size_t rounded = ((sz + a - 1u) / a) * a;
    void* p = std::aligned_alloc(a, rounded == 0u ? a : rounded);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#pragma GCC diagnostic pop

namespace {

using namespace qwen4;

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

std::array<uint32_t, 4> ref_philox4x32_10(uint64_t seed,
                                          uint32_t seq_pos,
                                          uint32_t stream_id) noexcept {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    uint32_t c0 = seq_pos, c1 = stream_id, c2 = 0u, c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return {c0, c1, c2, c3};
}

float ref_uniform(uint64_t seed, uint32_t seq_pos, uint32_t stream_id = 0u) {
    const auto r = ref_philox4x32_10(seed, seq_pos, stream_id);
    return static_cast<float>(r[0] >> 8u) * (1.0f / 16777216.0f);
}

// Independent full-sort reference for top_k <= 64 stochastic sampling.
uint32_t reference_sample_topk(const float* logits,
                               uint32_t vocab_size,
                               const SamplingParams& p) {
    std::vector<std::pair<float, uint32_t>> cand;
    cand.reserve(vocab_size);
    for (uint32_t id = 0u; id < vocab_size; ++id) {
        float l = logits[id];
        if (std::isnan(l) || l == -std::numeric_limits<float>::infinity()) continue;
        cand.emplace_back(l, id);
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const uint32_t k = std::min<uint32_t>(
        p.top_k == 0u ? vocab_size : p.top_k,
        static_cast<uint32_t>(cand.size()));
    if (k == 0u) return 0u;
    if (!(p.temperature > 0.0f)) return cand[0].second;

    const double temp = static_cast<double>(p.temperature);
    const float max_l = cand[0].first;
    std::vector<double> w(k);
    double sum_all = 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        w[i] = std::exp((static_cast<double>(cand[i].first) - static_cast<double>(max_l)) / temp);
        sum_all += w[i];
    }
    if (!(sum_all > 0.0)) return cand[0].second;

    uint32_t kept = k;
    const float min_p = std::clamp(std::isfinite(p.min_p) ? p.min_p : 0.0f, 0.0f, 1.0f);
    if (min_p > 0.0f) {
        kept = 0u;
        const double max_w = w[0];
        for (uint32_t i = 0u; i < k; ++i) {
            if (!(w[i] > 0.0)) break;
            if (w[i] < max_w * static_cast<double>(min_p)) break;
            ++kept;
        }
        if (kept == 0u) kept = 1u;
    }
    double sum_kept = 0.0;
    for (uint32_t i = 0u; i < kept; ++i) sum_kept += w[i];

    float top_p = std::isfinite(p.top_p) ? p.top_p : 1.0f;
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
    } else if (top_p <= 0.0f) {
        final_count = 1u;
    }
    double sum_final = 0.0;
    for (uint32_t i = 0u; i < final_count; ++i) sum_final += w[i];
    if (!(sum_final > 0.0)) return cand[0].second;

    const double u = static_cast<double>(ref_uniform(p.seed, p.seq_pos, p.stream_id));
    double cdf = 0.0;
    for (uint32_t i = 0u; i < final_count; ++i) {
        const double prob = w[i] / sum_final;
        cdf += prob;
        if (u < cdf || i + 1u == final_count) return cand[i].second;
    }
    return cand[0].second;
}

// Independent processed probability distribution reference (top_k<=64).
std::vector<double> reference_processed_distribution(const float* logits,
                                                     uint32_t vocab_size,
                                                     const SamplingParams& p) {
    std::vector<double> out(vocab_size, 0.0);
    if (vocab_size == 0u) return out;
    auto adjusted = [&](uint32_t id, float raw) -> float {
        if (std::isnan(raw)) return -std::numeric_limits<float>::infinity();
        if (raw == -std::numeric_limits<float>::infinity()) return raw;
        if (p.guard_eot_in_think && p.in_think && id == p.eot_token_id) {
            return -std::numeric_limits<float>::infinity();
        }
        uint32_t occ = 0u;
        if (p.generated_ids != nullptr) {
            for (uint32_t i = 0u; i < p.generated_count; ++i) {
                if (p.generated_ids[i] == id) ++occ;
            }
        } else if (p.generated_tokens != nullptr) {
            for (uint32_t i = 0u; i < p.num_generated_tokens; ++i) {
                if (p.generated_tokens[i] == id) ++occ;
            }
        }
        if (occ == 0u) return raw;
        float l = raw;
        const float rp = p.repetition_penalty;
        if (std::isfinite(rp) && rp > 0.0f && rp != 1.0f) {
            if (l > 0.0f) l /= rp;
            else l *= rp;
        }
        const float pp = std::max(0.0f, std::isfinite(p.presence_penalty)
                                          ? p.presence_penalty : 0.0f);
        const float fp = std::max(0.0f, std::isfinite(p.frequency_penalty)
                                          ? p.frequency_penalty : 0.0f);
        l -= pp;
        l -= fp * static_cast<float>(occ);
        return l;
    };

    std::vector<std::pair<float, uint32_t>> cand;
    cand.reserve(vocab_size);
    for (uint32_t id = 0u; id < vocab_size; ++id) {
        const float l = adjusted(id, logits[id]);
        if (!(l > -std::numeric_limits<float>::infinity())) continue;
        if (std::isnan(l)) continue;
        cand.emplace_back(l, id);
    }
    if (cand.empty()) {
        out[0] = 1.0;
        return out;
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    if (!(p.temperature > 0.0f) || !std::isfinite(p.temperature)) {
        out[cand[0].second] = 1.0;
        return out;
    }
    const uint32_t k = std::min<uint32_t>(
        p.top_k == 0u ? vocab_size : p.top_k,
        static_cast<uint32_t>(cand.size()));
    const double temp = static_cast<double>(p.temperature);
    const float max_l = cand[0].first;
    std::vector<double> w(k);
    double sum_all = 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        w[i] = std::exp((static_cast<double>(cand[i].first) -
                         static_cast<double>(max_l)) / temp);
        sum_all += w[i];
    }
    if (!(sum_all > 0.0)) {
        out[cand[0].second] = 1.0;
        return out;
    }
    uint32_t kept = k;
    const float min_p = std::clamp(std::isfinite(p.min_p) ? p.min_p : 0.0f,
                                   0.0f, 1.0f);
    if (min_p > 0.0f) {
        kept = 0u;
        const double max_w = w[0];
        for (uint32_t i = 0u; i < k; ++i) {
            if (!(w[i] > 0.0)) break;
            if (w[i] < max_w * static_cast<double>(min_p)) break;
            ++kept;
        }
        if (kept == 0u) kept = 1u;
    }
    double sum_kept = 0.0;
    for (uint32_t i = 0u; i < kept; ++i) sum_kept += w[i];
    if (!(sum_kept > 0.0)) {
        out[cand[0].second] = 1.0;
        return out;
    }
    float top_p = std::isfinite(p.top_p) ? p.top_p : 1.0f;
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
    if (!(sum_final > 0.0)) {
        out[cand[0].second] = 1.0;
        return out;
    }
    for (uint32_t i = 0u; i < final_count; ++i) {
        out[cand[i].second] = w[i] / sum_final;
    }
    return out;
}

void test_greedy_and_nan() {
    constexpr uint32_t V = 32u;
    std::vector<float> logits(V, -std::numeric_limits<float>::infinity());
    logits[9]  = 5.0f;
    logits[3]  = 5.0f;
    logits[12] = 5.0f;
    logits[7]  = 4.999f;
    logits[1]  = std::numeric_limits<float>::quiet_NaN();
    logits[2]  = 4.5f;
    // +INF should win over finite values, and the lowest tied +INF id wins.
    logits[20] = std::numeric_limits<float>::infinity();
    logits[10] = std::numeric_limits<float>::infinity();
    logits[11] = std::numeric_limits<float>::infinity();

    SamplerScratch scratch;
    SamplingParams p{};
    p.temperature = 0.0f;
    p.top_k = 64u;
    p.top_p = 1.0f;
    uint32_t tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 10u, "greedy +INF tie picks lowest token id (10)");

    logits[20] = -std::numeric_limits<float>::infinity();
    logits[10] = -std::numeric_limits<float>::infinity();
    logits[11] = -std::numeric_limits<float>::infinity();
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 3u, "greedy finite tie picks lowest token id (3), NaN ignored");

    // temperature <= 0 is greedy even for negative values.
    p.temperature = -2.0f;
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 3u, "negative temperature is deterministic greedy");

    // All -INF/NaN must not crash; returns fallback 0.
    std::vector<float> dead(V, std::numeric_limits<float>::quiet_NaN());
    tok = sample_from_logits(dead.data(), V, p, scratch);
    check(tok == 0u, "all-NaN logits fall back safely to token 0");
}

void test_guard_and_default_eot() {
    constexpr uint32_t V = 64u;
    std::vector<float> logits(V, -std::numeric_limits<float>::infinity());
    logits[5] = 100.0f;
    logits[2] = 7.0f;
    logits[8] = 6.0f;
    SamplerScratch scratch;

    SamplingParams p{};
    p.temperature = 0.0f;
    p.guard_eot_in_think = true;
    p.in_think = true;
    p.eot_token_id = 5u;
    uint32_t tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 2u, "guard_eot_in_think masks EOT while inside think");

    p.in_think = false;
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 5u, "EOT allowed when not inside think");

    p.in_think = true;
    p.guard_eot_in_think = false;
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 5u, "guard disabled permits EOT inside think");

    // Default EOT id 248044 with the true Qwen4 vocab.
    std::vector<float> vlogits(kVocabSize, -std::numeric_limits<float>::infinity());
    vlogits[kEosTokenId] = 50.0f;
    vlogits[1234u] = 25.0f;
    SamplingParams q{};
    q.temperature = 0.0f;
    q.guard_eot_in_think = true;
    q.in_think = true;
    tok = sample_from_logits(vlogits.data(), kVocabSize, q, scratch);
    check(tok == 1234u, "default EOT guard masks token 248044 inside think");
    q.in_think = false;
    tok = sample_from_logits(vlogits.data(), kVocabSize, q, scratch);
    check(tok == kEosTokenId, "default EOT token 248044 selected outside think");
}

void test_topk_insertion_vs_full_sort_1000() {
    std::mt19937_64 rng(0xC0FFEE1234567890ULL);
    std::uniform_real_distribution<float> dist(-6.0f, 6.0f);
    SamplerScratch scratch;
    int mismatches = 0;

    for (uint32_t trial = 0u; trial < 1000u; ++trial) {
        const uint32_t V = 64u + (trial % 193u); // 64..256
        std::vector<float> logits(V);
        for (uint32_t i = 0u; i < V; ++i) logits[i] = dist(rng);
        // Periodic ties / NaN / -INF stress.
        if ((trial % 17u) == 0u) {
            logits[3] = logits[1];
            logits[10] = logits[1];
        }
        if ((trial % 23u) == 0u) {
            logits[5] = std::numeric_limits<float>::quiet_NaN();
            logits[6] = -std::numeric_limits<float>::infinity();
        }

        SamplingParams p{};
        p.temperature = 0.35f + static_cast<float>(trial % 15u) * 0.1f;
        p.top_k = 20u;
        p.top_p = 0.75f + static_cast<float>(trial % 6u) * 0.05f;
        p.min_p = 0.0f;
        p.seed = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(trial) << 17u);
        p.seq_pos = trial + 11u;
        p.stream_id = trial % 3u;

        const uint32_t got = sample_from_logits(logits.data(), V, p, scratch);
        const uint32_t ref = reference_sample_topk(logits.data(), V, p);
        if (got != ref) {
            ++mismatches;
            if (mismatches <= 5) {
                std::fprintf(stderr,
                             "topk mismatch trial=%u got=%u ref=%u V=%u temp=%.3f top_p=%.3f\n",
                             trial, got, ref, V, p.temperature, p.top_p);
            }
        }
    }
    check(mismatches == 0, "1000-vector top_k=20 insertion scan matches full sort");
    std::fprintf(stderr, "  [topk] 1000 vectors, mismatches=%d\n", mismatches);
}

void test_full_topk_cutoff() {
    constexpr float logits[] = {3.f, 3.f, 2.f, std::numeric_limits<float>::quiet_NaN()};
    SamplerScratch scratch(4);
    scratch.note_generated_token(2);
    SamplingParams p{};
    p.temperature = 1.f;
    p.top_k = 1;
    for (float penalty : {1.f, 0.5f, 2.f}) {
        p.repetition_penalty = penalty;
        const uint32_t expected = penalty < 1.f ? 2u : 0u;
        check(sample_from_logits(logits, 4, p, scratch) == expected, "cutoff respects ties and boosts");
        float probs[4]{};
        build_processed_distribution(logits, 4, p, scratch, probs);
        check(probs[expected] == 1.f, "target respects cutoff");
        float confidence;
        const auto draft = sample_and_build_processed_distribution(logits, nullptr, 4, 4,
            p, scratch, scratch.spec_q.data(), &confidence, 1, 0, scratch.proposals[0]);
        check(draft == expected && scratch.spec_q[expected] == 1.f, "draft respects cutoff");
    }
}

void test_generated_only_penalties() {
    constexpr uint32_t V = 32u;
    std::vector<float> logits(V, 0.0f);
    logits[4] = 2.00f;
    logits[5] = 3.00f;
    SamplerScratch scratch;

    SamplingParams p{};
    p.temperature = 0.0f;
    p.top_k = 64u;

    uint32_t tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 5u, "baseline greedy picks token 5");

    const uint32_t gen[1] = {5u};
    p.generated_ids = gen;
    p.generated_count = 1u;
    p.presence_penalty = 2.0f;
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 4u, "presence penalty applies only to generated token 5");

    // Prompt/prefilled token 4 is NOT in generated_ids: even a huge penalty on
    // a different generated token doesn't touch it. Verify an unpenalized top.
    logits[4] = 10.0f;
    p.presence_penalty = 1.0f;
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 4u, "non-generated token is never penalized");

    // Frequency penalty scales with generated count.
    const uint32_t gen_many[3] = {5u, 5u, 5u};
    p.generated_ids = gen_many;
    p.generated_count = 3u;
    p.presence_penalty = 0.0f;
    p.frequency_penalty = 0.5f;
    logits[4] = 2.0f;
    logits[5] = 3.0f; // 3 - 3*0.5 = 1.5 < 2.0
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 4u, "frequency penalty uses generated occurrence count only");

    // Repetition penalty (multiplicative) also generated-only.
    p.frequency_penalty = 0.0f;
    p.repetition_penalty = 2.0f;
    p.generated_ids = gen; // {5}
    p.generated_count = 1u;
    logits[5] = 3.0f; // 3/2 = 1.5 < 2.0
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 4u, "repetition penalty applies to generated token only");

    // Legacy generated_tokens alias and SamplerScratch history path.
    p.repetition_penalty = 1.0f;
    p.presence_penalty = 2.0f;
    p.generated_ids = nullptr;
    p.generated_count = 0u;
    p.generated_tokens = gen;
    p.num_generated_tokens = 1u;
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 4u, "generated_tokens alias path matches generated_ids");

    p.generated_tokens = nullptr;
    p.num_generated_tokens = 0u;
    scratch.clear_generated_tokens();
    scratch.note_generated_token(5u);
    tok = sample_from_logits(logits.data(), V, p, scratch);
    check(tok == 4u, "SamplerScratch::note_generated_token history path applies penalty");
}

void test_min_p_top_p_cdf() {
    constexpr uint32_t V = 8u;
    std::vector<float> logits(V, -std::numeric_limits<float>::infinity());
    logits[2] = std::log(0.60f);
    logits[3] = std::log(0.30f);
    logits[4] = std::log(0.10f);
    SamplerScratch scratch;

    SamplingParams p{};
    p.temperature = 1.0f;
    p.top_k = 64u;
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.seed = 0x5EEDULL;
    uint64_t seed = 0x5EEDULL;
    bool saw2 = false, saw3 = false, saw4 = false;
    for (uint32_t i = 0u; i < 400u; ++i) {
        p.seed = seed + i;
        p.seq_pos = i;
        const uint32_t tok = sample_from_logits(logits.data(), V, p, scratch);
        saw2 |= (tok == 2u);
        saw3 |= (tok == 3u);
        saw4 |= (tok == 4u);
    }
    check(saw2 && saw3 && saw4, "unfiltered warm sampling covers all three candidates");

    // top_p=0.5 keeps only the 0.60-probability candidate.
    p.top_p = 0.5f;
    bool only2 = true;
    for (uint32_t i = 0u; i < 200u; ++i) {
        p.seed = seed + 1000u + i;
        p.seq_pos = i;
        const float prob = -1.0f;
        float out_prob = prob;
        const uint32_t tok = sample_from_logits(logits.data(), V, p, scratch, &out_prob);
        only2 &= (tok == 2u);
        only2 &= (out_prob > 0.99f && out_prob <= 1.0f);
    }
    check(only2, "top_p=0.5 CDF truncation keeps only top candidate");

    // top_p=0.8 includes 0.60 + 0.30 (cumulative 0.90/1.00), never 0.10.
    p.top_p = 0.8f;
    bool saw_only_23 = true;
    saw2 = false;
    saw3 = false;
    for (uint32_t i = 0u; i < 400u; ++i) {
        p.seed = seed + 2000u + i;
        p.seq_pos = i;
        const uint32_t tok = sample_from_logits(logits.data(), V, p, scratch);
        saw_only_23 &= (tok == 2u || tok == 3u);
        saw2 |= (tok == 2u);
        saw3 |= (tok == 3u);
    }
    check(saw_only_23 && saw2 && saw3, "top_p=0.8 includes 2 and 3, excludes 4");

    // min_p=0.25 drops token 4 (w=1/6 < 0.25*max) but keeps token 3 (w=0.5).
    p.top_p = 1.0f;
    p.min_p = 0.25f;
    saw2 = saw3 = saw4 = false;
    for (uint32_t i = 0u; i < 400u; ++i) {
        p.seed = seed + 3000u + i;
        p.seq_pos = i;
        const uint32_t tok = sample_from_logits(logits.data(), V, p, scratch);
        saw2 |= (tok == 2u);
        saw3 |= (tok == 3u);
        saw4 |= (tok == 4u);
    }
    check(saw2 && saw3 && !saw4, "min_p=0.25 drops tail candidate 4 and keeps 2,3");

    // min_p=0.60 drops token 3 (w=0.5 < 0.60*max) and token 4 -> only token 2.
    p.min_p = 0.60f;
    bool only2_minp = true;
    for (uint32_t i = 0u; i < 200u; ++i) {
        p.seed = seed + 4000u + i;
        p.seq_pos = i;
        only2_minp &= (sample_from_logits(logits.data(), V, p, scratch) == 2u);
    }
    check(only2_minp, "min_p=0.60 keeps only top candidate");

    // top_k=2 also restricts candidate set to {2,3}.
    p.min_p = 0.0f;
    p.top_k = 2u;
    bool tk_ok = true;
    saw2 = saw3 = false;
    for (uint32_t i = 0u; i < 400u; ++i) {
        p.seed = seed + 5000u + i;
        p.seq_pos = i;
        const uint32_t tok = sample_from_logits(logits.data(), V, p, scratch);
        tk_ok &= (tok == 2u || tok == 3u);
        saw2 |= (tok == 2u);
        saw3 |= (tok == 3u);
    }
    check(tk_ok && saw2 && saw3, "top_k=2 limits sampling to two candidates");
}

void test_philox_determinism() {
    const uint64_t seeds[] = {0ULL, 1ULL, 0x20261207ULL, 0xDEADBEEFCAFEBABEULL};
    for (uint64_t sd : seeds) {
        for (uint32_t pos = 0u; pos < 32u; ++pos) {
            const auto a = philox4x32_10(sd, pos, 0u);
            const auto b = ref_philox4x32_10(sd, pos, 0u);
            check(a == b, "philox4x32_10 matches independent reference");
            const auto c = philox4x32_10(sd, pos, 0u);
            check(a == c, "philox4x32_10 deterministic for same key/counter");
            const auto d = philox4x32_10(sd, pos, 1u);
            check(a != d, "philox stream_id changes output");
            const auto e = philox4x32_10(sd ^ 1ULL, pos, 0u);
            check(a != e, "philox seed changes output");
            const float u1 = philox_uniform_f32(sd, pos, 0u);
            const float u2 = philox_uniform_f32(sd, pos, 0u);
            check(u1 == u2 && u1 >= 0.0f && u1 < 1.0f, "philox uniform in [0,1) deterministic");
        }
    }
    // Known-vector anchor from Random123 Philox4x32-10 (counter=0, key=0).
    const auto z = philox4x32_10(0ULL, 0u, 0u);
    check(z[0] == 0x6627E8D5u && z[1] == 0xE169C58Du &&
          z[2] == 0xBC57AC4Cu && z[3] == 0x9B00DBD8u,
          "Philox4x32-10 known vector (key=0,counter=0)");
}

void test_zero_heap_allocations() {
    constexpr uint32_t V = 256u;
    std::vector<float> logits(V);
    for (uint32_t i = 0u; i < V; ++i) {
        logits[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
    }
    SamplerScratch scratch; // prepared once outside the gate
    scratch.clear_generated_tokens();
    SamplingParams p{};
    p.temperature = 0.8f;
    p.top_k = 20u;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    p.presence_penalty = 0.3f;
    p.frequency_penalty = 0.1f;
    p.repetition_penalty = 1.05f;
    p.seed = 0xABCDEF1234567890ULL;
    p.guard_eot_in_think = true;
    p.in_think = true;
    p.eot_token_id = 37u;
    const uint32_t gen[2] = {11u, 12u};
    p.generated_ids = gen;
    p.generated_count = 2u;

    // Warm-up (also touches gen_counts bookkeeping vectors).
    (void)sample_from_logits(logits.data(), V, p, scratch);
    (void)sample_from_logits(logits.data(), V, p, scratch);

    g_alloc_count = 0ULL;
    g_count_allocations = true;
    uint32_t tok = 0u;
    for (uint32_t i = 0u; i < 32u; ++i) {
        p.seq_pos = i;
        tok ^= sample_from_logits(logits.data(), V, p, scratch);
    }
    // Greedy path with penalties too.
    p.temperature = 0.0f;
    p.seq_pos = 99u;
    tok ^= sample_from_logits(logits.data(), V, p, scratch);
    g_count_allocations = false;
    (void)tok;
    check(g_alloc_count == 0ULL, "sample_from_logits makes zero heap allocations");
    if (g_alloc_count != 0ULL) {
        std::fprintf(stderr, "  [alloc] unexpected allocations=%llu\n",
                     static_cast<unsigned long long>(g_alloc_count));
    }
    std::fprintf(stderr, "  [alloc] heap allocations during 33 sampling calls = %llu\n",
                 static_cast<unsigned long long>(g_alloc_count));
}

void test_full_vocab_topk_zero_and_alloc() {
    // top_k=0 selects the full-vocabulary path (no 64-candidate truncation).
    std::mt19937_64 rng(0xF00DCAFEBABE1234ULL);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    SamplerScratch scratch; // default-prepared for the Qwen4 vocab
    int mismatches = 0;
    for (uint32_t trial = 0u; trial < 60u; ++trial) {
        const uint32_t V = 96u + (trial % 31u);
        std::vector<float> logits(V);
        for (uint32_t i = 0u; i < V; ++i) logits[i] = dist(rng);
        if ((trial % 13u) == 0u) logits[7] = logits[3];
        SamplingParams p{};
        p.temperature = 0.7f;
        p.top_k = 0u;
        p.top_p = 0.92f;
        p.min_p = 0.02f;
        p.seed = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(trial) << 9u);
        p.seq_pos = trial + 7u;
        const uint32_t got = sample_from_logits(logits.data(), V, p, scratch);
        const uint32_t ref = reference_sample_topk(logits.data(), V, p);
        if (got != ref) ++mismatches;
    }
    check(mismatches == 0, "top_k=0 full-vocab path matches full-sort reference");

    // Zero-allocation gate on the >64 / top_k=0 vocab-wide path.
    constexpr uint32_t V = 192u;
    std::vector<float> logits(V);
    for (uint32_t i = 0u; i < V; ++i) {
        logits[i] = std::sin(static_cast<float>(i) * 0.21f) * 2.5f;
    }
    SamplingParams p{};
    p.temperature = 0.8f;
    p.top_k = 0u;
    p.top_p = 0.95f;
    p.min_p = 0.01f;
    p.seed = 0x1122334455667788ULL;
    (void)sample_from_logits(logits.data(), V, p, scratch); // warm-up
    g_alloc_count = 0ULL;
    g_count_allocations = true;
    uint32_t acc = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        p.seq_pos = i;
        p.top_k = (i & 1u) ? 0u : 128u;
        acc ^= sample_from_logits(logits.data(), V, p, scratch);
    }
    g_count_allocations = false;
    (void)acc;
    check(g_alloc_count == 0ULL, "full-vocab top_k=0/top_k=128 path makes zero heap allocations");
    if (g_alloc_count != 0ULL) {
        std::fprintf(stderr, "  [alloc] full-vocab unexpected allocations=%llu\n",
                     static_cast<unsigned long long>(g_alloc_count));
    }
}

void test_build_processed_distribution_matches_reference() {
    constexpr uint32_t V = 64u;
    std::vector<float> logits(V);
    for (uint32_t i = 0u; i < V; ++i) {
        logits[i] = std::sin(static_cast<float>(i) * 0.41f) * 2.4f;
    }
    logits[11] = 3.3f;
    logits[19] = -std::numeric_limits<float>::infinity();
    logits[23] = std::numeric_limits<float>::quiet_NaN();
    const uint32_t gen[] = {4u, 4u, 11u, 27u};
    SamplingParams p{};
    p.temperature = 1.0f;
    p.top_k = 20u;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    p.presence_penalty = 0.35f;
    p.frequency_penalty = 0.15f;
    p.repetition_penalty = 1.1f;
    p.generated_ids = gen;
    p.generated_count = 4u;
    p.guard_eot_in_think = true;
    p.in_think = true;
    p.eot_token_id = 9u;

    SamplerScratch scratch(V);
    std::vector<float> got(V, 0.0f);
    build_processed_distribution(logits.data(), V, p, scratch, got.data());
    const std::vector<double> ref = reference_processed_distribution(logits.data(), V, p);
    double max_err = 0.0;
    double sum = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
        sum += static_cast<double>(got[i]);
    }
    check(max_err < 1e-5, "build_processed_distribution matches independent reference");
    check(std::fabs(sum - 1.0) < 1e-5, "build_processed_distribution sums to 1");

    scratch.observe_targets = true;
    for (unsigned i = 0; i <= scratch.targets.size(); ++i) {
        p.seq_pos = i;
        build_processed_distribution(logits.data(), V, p, scratch, scratch.spec_p.data());
    }
    const auto& row = scratch.targets.front();
    check(row.pos == scratch.targets.size() && row.support > 0 &&
          row.best == static_cast<uint32_t>(std::max_element(got.begin(), got.end()) - got.begin()) &&
          row.probability == got[row.best] && row.gap >= 0, "target diagnostics preserve top probability across wrap");
    check(scratch.spec_p == got, "target diagnostics leave distribution bitwise unchanged");
    scratch.observe_targets = false;

    // Distribution build itself must be allocation-free once scratch is prepared.
    g_alloc_count = 0ULL;
    g_count_allocations = true;
    for (uint32_t i = 0u; i < 32u; ++i) {
        p.seq_pos = i + 1u;
        build_processed_distribution(logits.data(), V, p, scratch, got.data());
    }
    g_count_allocations = false;
    check(g_alloc_count == 0ULL,
          "build_processed_distribution makes zero heap allocations");

    // Greedy distribution: one-hot lowest-id argmax.
    p.temperature = 0.0f;
    p.generated_ids = nullptr;
    p.generated_count = 0u;
    p.guard_eot_in_think = false;
    logits[31] = 9.0f;
    logits[6] = 9.0f;
    build_processed_distribution(logits.data(), V, p, scratch, got.data());
    check(got[6] == 1.0f && got[31] == 0.0f,
          "greedy processed distribution is one-hot lowest-id argmax");
}

void test_speculative_verify_greedy() {
    constexpr uint32_t V = 64u;
    std::vector<float> logits(V, -std::numeric_limits<float>::infinity());
    logits[17] = 4.0f;
    logits[9] = 4.0f;
    logits[3] = 3.0f;
    std::vector<float> draft_probs(V, 0.0f);
    draft_probs[17] = 0.5f;
    draft_probs[9] = 0.3f;
    draft_probs[3] = 0.2f;
    SamplingParams gp{};
    gp.temperature = 0.0f;
    gp.top_k = 20u;
    gp.top_p = 0.95f;
    gp.min_p = 0.05f;
    gp.seed = 0x20261207ULL;
    SamplerScratch scratch(V);
    bool accepted = false;
    float prob = 0.0f;

    uint32_t tok = speculative_verify_1draft(
        logits.data(), V, draft_probs.data(), 9u, gp, scratch, &accepted, &prob);
    check(accepted && tok == 9u && prob == 1.0f,
          "greedy verify accepts draft matching argmax p_0 (tie lowest id)");

    tok = speculative_verify_1draft(
        logits.data(), V, draft_probs.data(), 17u, gp, scratch, &accepted, &prob);
    check(!accepted && tok == 9u && prob == 1.0f,
          "greedy verify rejects non-argmax draft and returns target argmax");

    logits[12] = 7.0f;
    tok = speculative_verify_1draft(
        logits.data(), V, draft_probs.data(), 12u, gp, scratch, &accepted, &prob);
    check(accepted && tok == 12u, "greedy verify accepts unique argmax draft");
    tok = speculative_verify_1draft(
        logits.data(), V, draft_probs.data(), 9u, gp, scratch, &accepted, &prob);
    check(!accepted && tok == 12u,
          "greedy verify rejects stale argmax draft and returns new argmax");
}

void test_speculative_verify_monte_carlo_and_zero_alloc() {
    constexpr uint32_t V = 64u;
    constexpr uint32_t N = 200000u;
    std::vector<float> logits(V);
    std::vector<float> q_logits(V);
    for (uint32_t i = 0u; i < V; ++i) {
        const float fi = static_cast<float>(i);
        logits[i]   = std::sin(fi * 0.37f) * 2.2f + std::cos(fi * 0.11f) * 0.6f;
        q_logits[i] = std::sin(fi * 0.19f + 0.4f) * 2.0f - std::cos(fi * 0.31f) * 0.5f;
    }
    logits[4] = 2.9f;
    logits[10] = 2.4f;
    q_logits[4] = 2.1f;
    q_logits[22] = 2.7f;
    const uint32_t gen[] = {4u, 4u, 10u, 27u, 4u, 33u};
    SamplingParams p{};
    p.temperature = 1.0f;
    p.top_k = 20u;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    p.presence_penalty = 0.35f;
    p.frequency_penalty = 0.15f;
    p.repetition_penalty = 1.1f;
    p.seed = 0x61C8864680B583EBULL;
    p.stream_id = 1u;
    p.generated_ids = gen;
    p.generated_count = 6u;
    p.guard_eot_in_think = true;
    p.in_think = true;
    p.eot_token_id = 9u;

    SamplingParams qp = p; // deliberately mismatched proposal distribution
    qp.temperature = 0.85f;
    qp.top_k = 16u;
    qp.top_p = 0.90f;
    qp.min_p = 0.02f;
    qp.presence_penalty = 0.1f;
    qp.frequency_penalty = 0.0f;
    qp.repetition_penalty = 1.03f;
    qp.stream_id = 0u;

    SamplerScratch scratch(V);
    std::vector<float> q_probs(V, 0.0f);
    build_processed_distribution(q_logits.data(), V, qp, scratch, q_probs.data());
    const std::vector<double> q_ref =
        reference_processed_distribution(q_logits.data(), V, qp);
    double q_max_err = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        q_max_err = std::max(q_max_err,
                             std::fabs(static_cast<double>(q_probs[i]) - q_ref[i]));
    }
    check(q_max_err < 1e-5, "draft processed q matches independent reference");

    const std::vector<double> target =
        reference_processed_distribution(logits.data(), V, p);
    std::vector<uint64_t> counts(V, 0u);
    uint64_t accepted_draws = 0u;

    // Warm-up outside the allocation gate.
    qp.seq_pos = 0u;
    p.seq_pos = 0u;
    uint32_t warm_draft = sample_from_logits(q_logits.data(), V, qp, scratch);
    bool warm_acc = false;
    float warm_prob = 0.0f;
    (void)speculative_verify_1draft(
        logits.data(), V, q_probs.data(), warm_draft, p, scratch,
        &warm_acc, &warm_prob);

    g_alloc_count = 0ULL;
    g_count_allocations = true;
    for (uint32_t i = 0u; i < N; ++i) {
        qp.seq_pos = i + 1u;
        const uint32_t d0 = sample_from_logits(q_logits.data(), V, qp, scratch);
        p.seq_pos = i + 1u;
        bool accepted = false;
        float prob = 0.0f;
        const uint32_t out = speculative_verify_1draft(
            logits.data(), V, q_probs.data(), d0, p, scratch, &accepted, &prob);
        if (accepted) ++accepted_draws;
        if (out < V) ++counts[out];
    }
    g_count_allocations = false;
    check(g_alloc_count == 0ULL,
          "200k speculative verify draws make zero heap allocations");
    if (g_alloc_count != 0ULL) {
        std::fprintf(stderr, "  [alloc] speculative unexpected allocations=%llu\n",
                     static_cast<unsigned long long>(g_alloc_count));
    }

    double max_err = 0.0;
    double chi2 = 0.0;
    uint32_t bins = 0u;
    for (uint32_t i = 0u; i < V; ++i) {
        const double expected = static_cast<double>(N) * target[i];
        if (expected < 5.0) {
            const double obs = static_cast<double>(counts[i]);
            if (obs > 0.0) chi2 += obs * obs / 5.0;
            continue;
        }
        const double obs = static_cast<double>(counts[i]);
        max_err = std::max(max_err, std::fabs(obs / static_cast<double>(N) - target[i]));
        chi2 += (obs - expected) * (obs - expected) / expected;
        ++bins;
    }
    check(max_err < 0.004 || chi2 < 60.0,
          "speculative verify residual output matches target p_0 distribution");
    check(accepted_draws > 0u && accepted_draws < N,
          "mismatched q/p exercises both acceptance and residual rejection");
    std::fprintf(stderr,
                 "  [spec-mc] N=%u max_abs_err=%.5f chi2=%.2f bins=%u accepted=%llu/%u allocs=%llu\n",
                 N, max_err, chi2, bins,
                 static_cast<unsigned long long>(accepted_draws), N,
                 static_cast<unsigned long long>(g_alloc_count));
}

void test_speculative_verify_1draft_dirac_monte_carlo_and_zero_alloc() {
    constexpr uint32_t V = 64u;
    constexpr uint32_t N = 200000u;
    std::vector<float> logits(V);
    for (uint32_t i = 0u; i < V; ++i) {
        const float fi = static_cast<float>(i);
        logits[i] = std::sin(fi * 0.37f) * 2.2f + std::cos(fi * 0.11f) * 0.6f;
    }
    logits[4] = 2.9f;
    logits[10] = 2.4f;
    const uint32_t gen[] = {4u, 4u, 10u, 27u, 4u, 33u};

    SamplingParams p{};
    p.temperature = 1.0f;
    p.top_k = 20u;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    p.presence_penalty = 0.35f;
    p.frequency_penalty = 0.15f;
    p.repetition_penalty = 1.1f;
    p.seed = 0x517CC1B727220A95ULL;
    p.stream_id = 1u;
    p.generated_ids = gen;
    p.generated_count = 6u;
    p.guard_eot_in_think = true;
    p.in_think = true;
    p.eot_token_id = 9u;

    const std::vector<double> target =
        reference_processed_distribution(logits.data(), V, p);
    SamplerScratch scratch(V);

    // Pick a high-probability in-support draft token d0 = argmax(target).
    uint32_t d0 = 0u;
    for (uint32_t i = 1u; i < V; ++i) {
        if (target[i] > target[d0]) d0 = i;
    }

    // Warm-up outside allocation gate.
    p.seq_pos = 0u;
    bool warm_acc = false;
    float warm_prob = 0.0f;
    (void)speculative_verify_1draft_dirac(logits.data(), V, d0, p, scratch, &warm_acc, &warm_prob);

    std::vector<uint64_t> counts(V, 0u);
    uint64_t accepted_draws = 0u;

    g_alloc_count = 0ULL;
    g_count_allocations = true;
    for (uint32_t i = 0u; i < N; ++i) {
        p.seq_pos = i + 1u;
        bool accepted = false;
        float prob = 0.0f;
        const uint32_t out = speculative_verify_1draft_dirac(
            logits.data(), V, d0, p, scratch, &accepted, &prob);
        if (accepted) ++accepted_draws;
        if (out < V) ++counts[out];
    }
    g_count_allocations = false;
    check(g_alloc_count == 0ULL,
          "200k Dirac-delta PLD speculative verify draws make zero heap allocations");

    double max_err = 0.0;
    double chi2 = 0.0;
    uint32_t bins = 0u;
    for (uint32_t i = 0u; i < V; ++i) {
        const double expected = static_cast<double>(N) * target[i];
        if (expected < 5.0) {
            const double obs = static_cast<double>(counts[i]);
            if (obs > 0.0) chi2 += obs * obs / 5.0;
            continue;
        }
        const double obs = static_cast<double>(counts[i]);
        max_err = std::max(max_err, std::fabs(obs / static_cast<double>(N) - target[i]));
        chi2 += (obs - expected) * (obs - expected) / expected;
        ++bins;
    }
    const double emp_accept = static_cast<double>(accepted_draws) / static_cast<double>(N);
    check(std::fabs(emp_accept - target[d0]) < 0.005,
          "Dirac-delta PLD accept rate matches exact p_0(d0)");
    check(max_err < 0.004 || chi2 < 60.0,
          "Dirac-delta PLD marginal output matches target p_0 distribution (0-KLD)");
    std::fprintf(stderr,
                 "  [pld-dirac-mc] N=%u d0=%u p(d0)=%.4f emp_acc=%.4f max_abs_err=%.5f chi2=%.2f bins=%u allocs=%llu\n",
                 N, d0, target[d0], emp_accept, max_err, chi2, bins,
                 static_cast<unsigned long long>(g_alloc_count));

    // Also verify out-of-support draft (p_0(d_oob) == 0) never accepts and stays 0-alloc.
    uint32_t d_zero = 9u; // masked EOT in think -> p_0(9) == 0
    bool acc_zero = true;
    p.seq_pos = 777u;
    const uint32_t tok_zero = speculative_verify_1draft_dirac(
        logits.data(), V, d_zero, p, scratch, &acc_zero, nullptr);
    check(!acc_zero && tok_zero != d_zero,
          "Dirac-delta PLD rejects zero-probability draft and samples from p_0");
}

void test_prompt_lookup_incremental_and_zero_alloc() {
    qwen4::runtime::PromptLookup pld;
    // History: [10, 20, 30, 40, 50, 60, 10, 20, 30] + anchor 40 -> 4-gram [10,20,30,40] matches -> proposes [50, 60]
    const std::vector<uint32_t> hist = {10u, 20u, 30u, 40u, 50u, 60u, 10u, 20u, 30u};
    const std::vector<uint32_t> hist3 = {10u, 20u, 30u, 40u, 50u, 60u, 99u, 20u, 30u};
    const std::vector<uint32_t> short_h = {1u, 2u, 3u, 4u};
    pld.sync(hist.data(), hist.size());

    g_alloc_count = 0ULL;
    g_count_allocations = true;

    const auto r4 = pld.lookup(hist.data(), hist.size(), 40u, 2u);
    check(r4.count == 2u && r4.matched_n == 4u && r4.tokens[0] == 50u && r4.tokens[1] == 60u,
          "PromptLookup 4-gram proposes 2 continuation tokens");

    const auto r4_m1 = pld.lookup(hist.data(), hist.size(), 40u, 1u);
    check(r4_m1.count == 1u && r4_m1.matched_n == 4u && r4_m1.tokens[0] == 50u,
          "PromptLookup respects max_draft=1");

    // 3-gram fallback: [99, 20, 30] + anchor 40 -> 4-gram misses, 3-gram [20,30,40] hits -> proposes [50]
    pld.reset();
    pld.sync(hist3.data(), hist3.size());
    const auto r3 = pld.lookup(hist3.data(), hist3.size(), 40u, 2u);
    check(r3.count == 1u && r3.matched_n == 3u && r3.tokens[0] == 50u,
          "PromptLookup 3-gram fallback proposes 1 continuation token");

    // Miss when suffix never occurred earlier
    const auto r_miss = pld.lookup(hist3.data(), hist3.size(), 777u, 2u);
    check(r_miss.count == 0u && r_miss.matched_n == 0u,
          "PromptLookup returns miss on unseen suffix");

    // No overlapping self-match on short history without prior occurrence
    pld.sync(short_h.data(), short_h.size()); // len < indexed_len_ triggers auto-reset
    const auto r_self = pld.lookup(short_h.data(), short_h.size(), 5u, 2u);
    check(r_self.count == 0u, "PromptLookup auto-resets on shorter history and avoids self-match");

    g_count_allocations = false;
    check(g_alloc_count == 0ULL,
          "PromptLookup sync/lookup/reset makes zero heap allocations");
    std::fprintf(stderr, "  [pld-unit] 4-gram/3-gram/miss/reset PASS, allocs=%llu\n",
                 static_cast<unsigned long long>(g_alloc_count));
}

void test_shortlist_draft_monte_carlo_and_zero_alloc() {
    constexpr uint32_t V = 128u;
    constexpr uint32_t K_SL = 48u;
    constexpr uint32_t N = 200000u;

    std::vector<float> target_logits(V);
    std::vector<float> draft_full_logits(V);
    for (uint32_t i = 0u; i < V; ++i) {
        const float fi = static_cast<float>(i);
        target_logits[i]     = std::sin(fi * 0.29f) * 2.1f + std::cos(fi * 0.13f) * 0.7f;
        draft_full_logits[i] = std::sin(fi * 0.23f + 0.3f) * 1.9f;
    }
    // Place high-prob tokens BOTH inside shortlist (e.g. id=4, 12) and OUTSIDE shortlist (id=91, 105)!
    target_logits[4]   = 2.8f;
    target_logits[91]  = 3.1f; // strictly OUTSIDE shortlist!
    target_logits[105] = 2.6f; // strictly OUTSIDE shortlist!
    draft_full_logits[4] = 2.7f;

    std::vector<uint32_t> sl_ids(K_SL);
    std::vector<float> sl_logits(K_SL);
    for (uint32_t i = 0u; i < K_SL; ++i) {
        sl_ids[i] = i; // [0..47], omitting [48..127] including 91 and 105
        sl_logits[i] = draft_full_logits[sl_ids[i]];
    }

    const uint32_t gen[] = {4u, 91u, 12u};
    SamplingParams p{};
    p.temperature = 1.0f;
    p.top_k = 24u;
    p.top_p = 0.95f;
    p.min_p = 0.02f;
    p.presence_penalty = 0.25f;
    p.frequency_penalty = 0.1f;
    p.repetition_penalty = 1.05f;
    p.seed = 0x9E3779B97F4A7C15ULL;
    p.stream_id = 1u;
    p.generated_ids = gen;
    p.generated_count = 3u;
    p.guard_eot_in_think = true;
    p.in_think = true;
    p.eot_token_id = 9u;

    SamplingParams qp = p;
    qp.stream_id = 0u;

    const std::vector<double> target = reference_processed_distribution(target_logits.data(), V, p);
    check(target[91] > 0.05 && target[105] > 0.03,
          "shortlist MC test has significant target mass outside shortlist");

    SamplerScratch scratch(V);
    std::vector<float> q_full(V, 0.0f);
    std::vector<uint64_t> counts(V, 0u);
    uint64_t accepted_draws = 0u;

    // Warm-up outside allocation gate
    qp.seq_pos = 0u;
    p.seq_pos = 0u;
    const uint32_t wd = sample_draft_shortlist(sl_logits.data(), sl_ids.data(), K_SL, V, qp, scratch, q_full.data());
    (void)speculative_verify_1draft(target_logits.data(), V, q_full.data(), wd, p, scratch);

    g_alloc_count = 0ULL;
    g_count_allocations = true;
    for (uint32_t i = 0u; i < N; ++i) {
        qp.seq_pos = i + 1u;
        p.seq_pos = i + 1u;
        const uint32_t d0 = sample_draft_shortlist(
            sl_logits.data(), sl_ids.data(), K_SL, V, qp, scratch, q_full.data());
        bool accepted = false;
        const uint32_t out = speculative_verify_1draft(
            target_logits.data(), V, q_full.data(), d0, p, scratch, &accepted);
        if (accepted) ++accepted_draws;
        if (out < V) ++counts[out];
    }
    g_count_allocations = false;
    check(g_alloc_count == 0ULL,
          "200k shortlist draft + full-vocab verify draws make zero heap allocations");

    double max_err = 0.0;
    double chi2 = 0.0;
    uint32_t bins = 0u;
    for (uint32_t i = 0u; i < V; ++i) {
        const double expected = static_cast<double>(N) * target[i];
        if (expected < 5.0) {
            const double obs = static_cast<double>(counts[i]);
            if (obs > 0.0) chi2 += obs * obs / 5.0;
            continue;
        }
        const double obs = static_cast<double>(counts[i]);
        max_err = std::max(max_err, std::fabs(obs / static_cast<double>(N) - target[i]));
        chi2 += (obs - expected) * (obs - expected) / expected;
        ++bins;
    }
    const double emp_oob_91  = static_cast<double>(counts[91]) / static_cast<double>(N);
    const double emp_oob_105 = static_cast<double>(counts[105]) / static_cast<double>(N);
    check(max_err < 0.004 || chi2 < 70.0,
          "shortlist draft + full-vocab verify reproduces exact full-vocab target p_0");
    check(std::fabs(emp_oob_91 - target[91]) < 0.004 && std::fabs(emp_oob_105 - target[105]) < 0.004,
          "out-of-shortlist target tokens sampled at exact full-vocab probability");
    std::fprintf(stderr,
                 "  [shortlist-mc] N=%u K=%u/%u max_abs_err=%.5f chi2=%.2f bins=%u "
                 "oob91=%.4f(ref=%.4f) oob105=%.4f(ref=%.4f) acc=%llu/%u allocs=%llu\n",
                 N, K_SL, V, max_err, chi2, bins,
                 emp_oob_91, target[91], emp_oob_105, target[105],
                 static_cast<unsigned long long>(accepted_draws), N,
                 static_cast<unsigned long long>(g_alloc_count));
}

void test_speculative_verify_2draft_monte_carlo_and_zero_alloc() {
    constexpr uint32_t V = 32u;
    constexpr uint32_t K_SL = 20u;
    constexpr uint32_t N = 250000u;

    std::vector<float> target0(V);
    std::vector<float> draft0_full(V);
    std::vector<std::vector<float>> target1_by_t0(V, std::vector<float>(V));
    std::vector<std::vector<float>> draft1_by_t0(V, std::vector<float>(V));
    std::vector<float> target2(V);

    for (uint32_t i = 0u; i < V; ++i) {
        const float fi = static_cast<float>(i);
        target0[i]     = std::sin(fi * 0.43f) * 1.8f;
        draft0_full[i] = std::sin(fi * 0.43f + 0.25f) * 1.6f;
        target2[i]     = std::cos(fi * 0.31f) * 1.5f;
    }
    target0[3] = 2.6f;   // </think> closes think -> unmasks EOT(7) at pos 1!
    target0[5] = 2.4f;
    target0[22] = 2.5f;  // Out-of-shortlist token with significant mass!
    draft0_full[3] = 2.3f;
    draft0_full[5] = 2.2f;

    for (uint32_t prev = 0u; prev < V; ++prev) {
        for (uint32_t j = 0u; j < V; ++j) {
            const float fp = static_cast<float>(prev);
            const float fj = static_cast<float>(j);
            target1_by_t0[prev][j] = std::cos(fj * 0.37f + fp * 0.19f) * 1.7f;
            draft1_by_t0[prev][j]  = std::cos(fj * 0.37f + fp * 0.19f - 0.2f) * 1.5f;
        }
        target1_by_t0[prev][7]  = 2.3f; // EOT: masked if in_think==true, unmasked if prev==3 (</think>)!
        target1_by_t0[prev][22] = 2.2f; // Out-of-shortlist token!
        draft1_by_t0[prev][7]   = 2.0f;
    }

    std::vector<uint32_t> sl_ids(K_SL);
    std::vector<float> sl0_logits(K_SL);
    std::vector<std::vector<float>> sl1_by_t0(V, std::vector<float>(K_SL));
    for (uint32_t i = 0u; i < K_SL; ++i) {
        sl_ids[i] = i;
        sl0_logits[i] = draft0_full[i];
        for (uint32_t prev = 0u; prev < V; ++prev) {
            sl1_by_t0[prev][i] = draft1_by_t0[prev][i];
        }
    }

    const uint32_t base_gen[] = {5u, 11u};
    SamplingParams p{};
    p.temperature          = 1.0f;
    p.top_k                = 16u;
    p.top_p                = 0.95f;
    p.min_p                = 0.02f;
    p.presence_penalty     = 0.45f;
    p.frequency_penalty    = 0.10f;
    p.repetition_penalty   = 1.05f;
    p.seed                 = 0x7A5E1337C0FFEE42ULL;
    p.stream_id            = 1u;
    p.generated_ids        = base_gen;
    p.generated_count      = 2u;
    p.guard_eot_in_think   = true;
    p.in_think             = true;
    p.eot_token_id         = 7u;
    p.think_open_token_id  = 2u;
    p.think_close_token_id = 3u;

    // Exact analytical reference joint distribution p(t0, t1) = p0(t0) * p1(t1 | t0)
    const std::vector<double> ref_p0 = reference_processed_distribution(target0.data(), V, p);
    std::vector<double> ref_joint(V * V, 0.0);
    for (uint32_t t0 = 0u; t0 < V; ++t0) {
        if (!(ref_p0[t0] > 0.0)) continue;
        const uint32_t gen1[] = {5u, 11u, t0};
        SamplingParams p1 = p;
        p1.generated_ids = gen1;
        p1.generated_count = 3u;
        if (t0 == p.think_close_token_id) p1.in_think = false;
        const std::vector<double> ref_p1 = reference_processed_distribution(target1_by_t0[t0].data(), V, p1);
        for (uint32_t t1 = 0u; t1 < V; ++t1) {
            ref_joint[t0 * V + t1] = ref_p0[t0] * ref_p1[t1];
        }
    }
    check(ref_joint[3u * V + 7u] > 0.01,
          "spec2-mc test exercises think_close(3) -> unmasked EOT(7) transition");
    check(ref_joint[5u * V + 7u] == 0.0,
          "spec2-mc test masks EOT(7) when still in_think");
    check(ref_p0[22] > 0.05,
          "spec2-mc test has significant out-of-shortlist target mass");

    SamplerScratch scratch(V);
    std::vector<uint64_t> joint_counts(V * V, 0ULL);
    uint64_t acc0_cnt = 0ULL;
    uint64_t acc1_cnt = 0ULL;

    // Warm-up outside allocation gate
    {
        SamplingParams qp0 = p;
        qp0.stream_id = 0u;
        qp0.seq_pos = 0u;
        const uint32_t wd0 = sample_draft_shortlist(
            sl0_logits.data(), sl_ids.data(), K_SL, V, qp0, scratch, scratch.spec_q.data());
        SamplingParams qp1 = qp0;
        qp1.seq_pos = 1u;
        if (wd0 == p.think_close_token_id) qp1.in_think = false;
        qp1.extra_generated_ids[0] = wd0;
        qp1.extra_generated_count  = 1u;
        const uint32_t wd1 = sample_draft_shortlist(
            sl1_by_t0[wd0].data(), sl_ids.data(), K_SL, V, qp1, scratch, scratch.spec_q1.data());
        p.seq_pos = 0u;
        (void)speculative_verify_2draft(
            target0.data(), target1_by_t0[wd0].data(), target2.data(), V,
            scratch.spec_q.data(), scratch.spec_q1.data(), wd0, wd1, p, scratch);
    }

    g_alloc_count = 0ULL;
    g_count_allocations = true;
    for (uint32_t i = 0u; i < N; ++i) {
        const uint32_t base_pos = (i + 1u) * 4u;
        SamplingParams qp0 = p;
        qp0.stream_id = 0u;
        qp0.seq_pos   = base_pos;
        const uint32_t d0 = sample_draft_shortlist(
            sl0_logits.data(), sl_ids.data(), K_SL, V, qp0, scratch, scratch.spec_q.data());

        SamplingParams qp1 = qp0;
        qp1.seq_pos = base_pos + 1u;
        if (d0 == p.think_close_token_id) qp1.in_think = false;
        qp1.extra_generated_ids[0] = d0;
        qp1.extra_generated_count  = 1u;
        const uint32_t d1 = sample_draft_shortlist(
            sl1_by_t0[d0].data(), sl_ids.data(), K_SL, V, qp1, scratch, scratch.spec_q1.data());

        p.seq_pos = base_pos;
        const SpeculativeVerify2Result sv = speculative_verify_2draft(
            target0.data(), target1_by_t0[d0].data(), target2.data(), V,
            scratch.spec_q.data(), scratch.spec_q1.data(), d0, d1, p, scratch);

        uint32_t t0 = sv.tokens[0];
        uint32_t t1 = 0u;
        if (sv.accepted_count == 1u) {
            SamplingParams seq_p1 = p;
            seq_p1.seq_pos = base_pos + 1u;
            seq_p1.stream_id = 3u;
            seq_p1.in_think = sv.in_think_after;
            seq_p1.extra_generated_ids[0] = t0;
            seq_p1.extra_generated_count  = 1u;
            t1 = sample_from_logits(target1_by_t0[t0].data(), V, seq_p1, scratch);
        } else {
            ++acc0_cnt;
            if (sv.accepted_count == 3u) ++acc1_cnt;
            t1 = sv.tokens[1];
        }
        if (t0 < V && t1 < V) {
            ++joint_counts[t0 * V + t1];
        }
    }
    g_count_allocations = false;
    check(g_alloc_count == 0ULL,
          "250k speculative_verify_2draft (shortlist + penalties + guard) draws make zero heap allocations");

    double max_joint_err = 0.0;
    for (uint32_t idx = 0u; idx < V * V; ++idx) {
        const double emp = static_cast<double>(joint_counts[idx]) / static_cast<double>(N);
        max_joint_err = std::max(max_joint_err, std::fabs(emp - ref_joint[idx]));
    }
    check(max_joint_err < 0.003,
          "speculative_verify_2draft reproduces exact joint (t0, t1) distribution (< 0.003 max_abs_err)");
    check(joint_counts[5u * V + 7u] == 0ULL,
          "speculative_verify_2draft never emits EOT(7) while in_think");
    check(joint_counts[3u * V + 7u] > 0ULL,
          "speculative_verify_2draft unmasks EOT(7) immediately after </think>(3)");

    // Full-vocab (non-shortlisted) zero-alloc & 3-token bonus check
    std::vector<float> q0_fv(V, 0.0f);
    std::vector<float> q1_fv(V, 0.0f);
    SamplingParams fv_p = p;
    fv_p.seq_pos = 999999u;
    build_processed_distribution(draft0_full.data(), V, fv_p, scratch, q0_fv.data());
    build_processed_distribution(draft1_by_t0[3].data(), V, fv_p, scratch, q1_fv.data());
    g_alloc_count = 0ULL;
    g_count_allocations = true;
    const SpeculativeVerify2Result fv_res = speculative_verify_2draft(
        target0.data(), target1_by_t0[3].data(), target2.data(), V,
        q0_fv.data(), q1_fv.data(), 3u, 7u, fv_p, scratch);
    g_count_allocations = false;
    check(g_alloc_count == 0ULL && fv_res.accepted_count >= 1u && fv_res.accepted_count <= 3u,
          "speculative_verify_2draft full-vocab path makes zero heap allocations");

    std::fprintf(stderr,
                 "  [spec2-mc] N=%u V=%u K_SL=%u max_joint_abs_err=%.5f acc0=%.1f%% acc1=%.1f%% "
                 "think_close_eot=%llu masked_eot=%llu allocs=%llu\n",
                 N, V, K_SL, max_joint_err,
                 100.0 * static_cast<double>(acc0_cnt) / static_cast<double>(N),
                 100.0 * static_cast<double>(acc1_cnt) / static_cast<double>(N),
                 static_cast<unsigned long long>(joint_counts[3u * V + 7u]),
                 static_cast<unsigned long long>(joint_counts[5u * V + 7u]),
                 static_cast<unsigned long long>(g_alloc_count));
}

void test_depth_recovery() {
    DepthPolicy policy;
    check(policy.choose() == 2, "M3 starting prior");
    policy.observe(1, 1, 30, false, 0, 4, 25, 1);
    check(policy.arms[0][0].gated == 1 && policy.arms[0][1].rounds == 0 &&
          policy.arms[0][0].draft_ms == 4, "gated work charged to effective round");
    for (unsigned i = 0; i < 256; ++i) {
        unsigned d = policy.choose();
        policy.observe(d, 1, d == 1 ? 20 : 32);
        check(policy.consecutive_m2 <= 24, "M3 exploration bound");
    }
    check(policy.explorations && policy.best == 1, "profitable M2 with bounded probes");
    for (unsigned i = 0; i < 400; ++i) {
        unsigned d = policy.choose();
        policy.observe(d, d == 2 ? 3 : 1, d == 1 ? 35 : 32);
    }
    check(policy.best == 2 && policy.arms[0][2].rounds, "acceptance shift recovers M3 and explores M4");
    policy.context(940, .4);
    policy.context(870, .41);
    check(policy.arms[0][1].confidence <= 2.5, "capacity change softens confidence");
    policy.context(870, .47);
    check(policy.arms[0][1].confidence <= .625, "hit gain softens confidence");
    policy.soften();
    check(policy.arms[0][1].confidence <= .16, "new turn softens confidence");
    policy.observe(3, 4, 25, true, 3);
    check(policy.choose(3, 3) == 3 && policy.lookup, "profitable lookup independent of neural M4");

    // Negative control. With q=p, discarding low-probability draws and
    // independently redrawing from p shifts P(0) from .8 to .96.
    SamplerScratch scratch(2);
    SamplingParams params{};
    params.temperature = params.top_p = 1;
    params.top_k = 2;
    const float logits[] = {std::log(4.f), 0};
    unsigned unbiased = 0, biased = 0;
    constexpr unsigned N = 200000;
    for (unsigned i = 0; i < N; ++i) {
        params.seq_pos = i;
        params.stream_id = 0;
        float confidence;
        const auto t = sample_and_build_processed_distribution(logits, nullptr, 2, 2, params, scratch,
            scratch.spec_q.data(), &confidence, 1, .7999f, scratch.proposals[0]);
        if (t >= 2) { check(false, "pre-draw gate uses maximum"); return; }
        unbiased += t == 0;
        params.stream_id = 1;
        biased += scratch.spec_q[t] >= .7999f || sample_from_logits(logits, 2, params, scratch) == 0;
    }
    std::fprintf(stderr, "[negative-control] pre=%.6f post=%.6f\n", double(unbiased)/N, double(biased)/N);
    check(std::abs(double(unbiased)/N - .8) < .003 && double(biased)/N > .94, "post-draw bias detected");
}

void benchmark_fused_proposal() {
    constexpr unsigned V = 248320;
    SamplerScratch scratch(V);
    SamplingParams params{};
    params.temperature = 1;
    params.top_k = 20;
    params.top_p = .95f;
    std::vector<float> logits(V), ref(V);
    for (unsigned i=0; i<V; ++i) logits[i] = float((i*7919u)%10007u)*.001f;
    auto bench = [&](bool fused) {
        const auto start = std::chrono::steady_clock::now();
        unsigned checksum = 0;
        for (unsigned i=0;i<32;++i) {
            params.seq_pos = i;
            float confidence;
            if (fused) checksum += sample_and_build_processed_distribution(logits.data(), nullptr, V, V,
                params, scratch, scratch.spec_q.data(), &confidence, 1, 0, scratch.proposals[0]);
            else {
                build_processed_distribution(logits.data(),V,params,scratch,ref.data());
                checksum += sample_from_logits(logits.data(),V,params,scratch,nullptr);
            }
        }
        const double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/32;
        std::fprintf(stderr,"[proposal] fused=%d us=%.2f checksum=%u\n",fused,us,checksum);
        return checksum;
    };
    const auto expected = bench(false);
    check(bench(true) == expected && ref == scratch.spec_q, "fused distribution and draw equivalence");
    std::vector<uint32_t> order(V);
    for (unsigned i = 0; i < V; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin()+64, order.end(), [&](auto a, auto b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    Q4LmHeadOut row{};
    for (unsigned i = 0; i < 64; ++i) {
        row.top64_ids[i] = order[i];
        row.top64_logits[i] = logits[order[i]];
    }
    SamplerScratch fast(V);
    for (unsigned k : {1u, 20u, 63u}) {
        params.top_k = k;
        params.temperature = .8f;
        params.min_p = .05f;
        params.guard_eot_in_think = params.in_think = true;
        params.eot_token_id = order[0];
        auto compact = params;
        compact.compact_rows = &row;
        compact.compact_count = 1;
        check(can_use_gpu_topk64(compact), "exact Top-64 eligibility");
        float a = 0, b = 0;
        const auto ref_id = sample_and_build_processed_distribution(logits.data(), nullptr, V, V,
            params, scratch, scratch.spec_q.data(), &a, 1, 0, scratch.proposals[0]);
        const auto fast_id = sample_and_build_processed_distribution(row.top64_logits, row.top64_ids, 64, V,
            compact, fast, fast.spec_q.data(), &b, 1, 0, fast.proposals[0]);
        check(a == b && ref_id == fast_id && scratch.spec_q == fast.spec_q &&
              fast.proposals[0].count == scratch.proposals[0].count &&
              !std::memcmp(scratch.proposals[0].ids, fast.proposals[0].ids, fast.proposals[0].count * sizeof(uint32_t)) &&
              !std::memcmp(scratch.proposals[0].probs, fast.proposals[0].probs, fast.proposals[0].count * sizeof(float)),
              "Top-64 proposal full-vocab equivalence");
        bool ra, rb;
        const auto x = speculative_verify_1draft(logits.data(), V, scratch.spec_q.data(), order[0], params, scratch, &ra, &a);
        const auto y = speculative_verify_1draft(row.top64_logits, V, fast.spec_q.data(), order[0], compact, fast, &rb, &b);
        check(x == y && a == b && ra == rb && scratch.spec_p == fast.spec_p, "Top-64 residual and probability");
        if (k == 20) {
            auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < 5000; ++i)
                sample_and_build_processed_distribution(row.top64_logits, row.top64_ids, 64, V,
                    compact, fast, fast.spec_q.data(), &b, 1, 0, fast.proposals[0]);
            std::fprintf(stderr, "[top64] proposal_us=%.3f\n",
                std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/5000);
        }
    }
    params.top_k = 64;
    check(!can_use_gpu_topk64(params), "reserve an EOT ban");
    params.top_k = 20;
    params.frequency_penalty = .1f;
    check(!can_use_gpu_topk64(params), "non-neutral penalty uses full vocab");

}

void test_speculative_verify_3draft_monte_carlo_and_zero_alloc(bool dirac = false, bool gated = false, bool compact = false) {
    constexpr uint32_t V = 6u;
    constexpr uint32_t N = 200000u;
    const std::array<float, V> target0 = {1.3f, 0.8f, 0.5f, 0.2f, -0.1f, -0.4f};
    const std::array<float, V> draft0  = {1.1f, 0.9f, 0.3f, 0.4f,  0.0f, -0.6f};
    const std::array<float, V> target1 = {0.5f, 1.2f, 0.9f, 0.1f,  0.3f, -0.2f};
    const std::array<float, V> draft1  = {0.6f, 1.0f, 0.8f, 0.3f,  0.1f, -0.1f};
    const std::array<float, V> target2 = {0.2f, 0.7f, 1.4f, 0.6f, -0.2f,  0.1f};
    const std::array<float, V> draft2  = {0.4f, 0.6f, 1.2f, 0.5f,  0.0f,  0.0f};
    const std::array<float, V> target3 = {0.8f, 0.3f, 0.4f, 1.1f,  0.2f,  0.0f};

    SamplingParams p{};
    p.temperature      = 0.9f;
    p.top_k            = 6u;
    p.top_p            = 0.95f;
    p.presence_penalty = compact ? 0.f : 0.5f;
    p.guard_eot_in_think = dirac;
    p.in_think = dirac;
    p.eot_token_id = 5u;
    p.seed             = 0x511CE803ULL;
    p.stream_id        = 0u;

    SamplerScratch scratch(V);
    std::vector<float> p0_ref(V, 0.0f);
    build_processed_distribution(target0.data(), V, p, scratch, p0_ref.data());

    // Compute exact theoretical joint p(t0, t1, t2) under sequential target sampling with presence penalty.
    std::vector<double> exact_joint(V * V * V, 0.0);
    std::vector<float> p1_tmp(V, 0.0f);
    std::vector<float> p2_tmp(V, 0.0f);
    for (uint32_t t0 = 0u; t0 < V; ++t0) {
        if (p0_ref[t0] <= 0.0f) continue;
        SamplingParams p1 = p;
        p1.extra_generated_ids[0] = t0;
        p1.extra_generated_count  = 1u;
        build_processed_distribution(target1.data(), V, p1, scratch, p1_tmp.data());
        for (uint32_t t1 = 0u; t1 < V; ++t1) {
            if (p1_tmp[t1] <= 0.0f) continue;
            SamplingParams p2 = p1;
            p2.extra_generated_ids[1] = t1;
            p2.extra_generated_count  = 2u;
            build_processed_distribution(target2.data(), V, p2, scratch, p2_tmp.data());
            for (uint32_t t2 = 0u; t2 < V; ++t2) {
                exact_joint[(t0 * V + t1) * V + t2] =
                    static_cast<double>(p0_ref[t0]) *
                    static_cast<double>(p1_tmp[t1]) *
                    static_cast<double>(p2_tmp[t2]);
            }
        }
    }

    std::vector<uint64_t> emp_joint(V * V * V, 0ULL);
    uint64_t acc0_cnt = 0ULL, acc1_cnt = 0ULL, acc2_cnt = 0ULL;

    Q4LmHeadOut rows[4]{};
    const float* targets[] = {target0.data(), target1.data(), target2.data(), target3.data()};
    if (compact) {
        for (unsigned m = 0; m < 4; ++m) {
            for (unsigned j = 0; j < 64; ++j) {
                rows[m].top64_ids[j] = j;
                rows[m].top64_logits[j] = j < V ? targets[m][j] : -INFINITY;
            }
            targets[m] = rows[m].top64_logits;
        }
        p.compact_rows = rows;
        p.compact_count = 4;
    }
    DepthPolicy policy;
    unsigned visits[4]{};
    g_alloc_count = 0ULL;
    g_count_allocations = true;
    for (uint32_t i = 0u; i < N; ++i) {
        const bool lookup = gated && dirac && i%4 == 3;
        const unsigned cap = gated && !lookup ? policy.choose() : 3;
        SamplingParams dp0 = p;
        dp0.seq_pos = i * 4u;
        dp0.stream_id = 1u;
        float c0 = 0;
        const uint32_t d0 = lookup ? 0 : sample_and_build_processed_distribution(draft0.data(), nullptr, V, V,
            dp0, scratch, scratch.spec_q.data(), &c0, 1.f, 0.f, scratch.proposals[0]);

        SamplingParams dp1 = dp0;
        dp1.seq_pos = i * 4u + 1u;
        dp1.extra_generated_ids[0] = d0;
        dp1.extra_generated_count  = 1u;
        float c1 = 0;
        const uint32_t d1 = lookup ? 1 : cap < 2 ? UINT32_MAX : sample_and_build_processed_distribution(draft1.data(), nullptr, V, V,
            dp1, scratch, scratch.spec_q1.data(), &c1, c0, gated ? (i%4 == 0 ? 1.f : 0.08f) : 0.f, scratch.proposals[1]);

        SamplingParams dp2 = dp1;
        dp2.seq_pos = i * 4u + 2u;
        dp2.extra_generated_ids[1] = d1 == UINT32_MAX ? 0 : d1;
        dp2.extra_generated_count  = 2u;
        float c2 = 0;
        const uint32_t d2 = lookup ? 2 : cap < 3 || d1 == UINT32_MAX ? UINT32_MAX : sample_and_build_processed_distribution(draft2.data(), nullptr, V, V,
            dp2, scratch, scratch.spec_q2.data(), &c2, c0*c1, gated ? (i%4 == 1 ? 1.f : 0.01f) : 0.f, scratch.proposals[2]);

        SamplingParams vp = p;
        vp.seq_pos   = i * 4u;
        vp.stream_id = 2u;
        SpeculativeVerify3Result sv{};
        if (lookup) {
            sv = speculative_verify_3draft_dirac(targets[0], targets[1], targets[2],
                targets[3], V, 0, 1, 2, vp, scratch);
        } else if (d1 == UINT32_MAX) {
            bool accepted = false;
            sv.tokens[0] = speculative_verify_1draft(targets[0], V, scratch.spec_q.data(), d0, vp, scratch, &accepted);
            sv.accepted_count = 1;
            sv.accepted_drafts = accepted;
        } else if (d2 == UINT32_MAX) {
            auto two = speculative_verify_2draft(targets[0], targets[1], targets[2], V,
                scratch.spec_q.data(), scratch.spec_q1.data(), d0, d1, vp, scratch);
            sv.accepted_count = two.accepted_count;
            sv.accepted_drafts = two.accepted_drafts;
            std::copy_n(two.tokens, two.accepted_count, sv.tokens);
        } else sv = dirac && !gated ? speculative_verify_3draft_dirac(
            targets[0], targets[1], targets[2], targets[3], V, 0, 1, 2, vp, scratch)
            : speculative_verify_3draft(
            targets[0], targets[1], targets[2], targets[3], V,
            scratch.spec_q.data(), scratch.spec_q1.data(), scratch.spec_q2.data(),
            d0, d1, d2, vp, scratch);

        if (gated) {
            const unsigned depth = lookup ? 0 : d1 == UINT32_MAX ? 1 : d2 == UINT32_MAX ? 2 : 3;
            ++visits[depth];
            policy.observe(lookup ? 3 : depth, sv.accepted_count + (depth==1 && sv.accepted_drafts),
                           20.0 + 8.0*depth, lookup, sv.accepted_drafts);
        }
        uint32_t t0 = sv.tokens[0];
        uint32_t t1 = 0u;
        uint32_t t2 = 0u;
        if (sv.accepted_drafts >= 1u) ++acc0_cnt;
        if (sv.accepted_drafts >= 2u) ++acc1_cnt;
        if (sv.accepted_drafts >= 3u) ++acc2_cnt;

        if (sv.accepted_count >= 2u) {
            t1 = sv.tokens[1];
        } else {
            SamplingParams r1 = vp;
            r1.seq_pos = i * 4u + 1u;
            r1.stream_id = 3u;
            r1.extra_generated_ids[0] = t0;
            r1.extra_generated_count  = 1u;
            t1 = sample_from_logits(targets[1], V, r1, scratch, nullptr);
        }
        if (sv.accepted_count >= 3u) {
            t2 = sv.tokens[2];
        } else {
            SamplingParams r2 = vp;
            r2.seq_pos = i * 4u + 2u;
            r2.stream_id = 4u;
            r2.extra_generated_ids[0] = t0;
            r2.extra_generated_ids[1] = t1;
            r2.extra_generated_count  = 2u;
            t2 = sample_from_logits(targets[2], V, r2, scratch, nullptr);
        }
        ++emp_joint[(t0 * V + t1) * V + t2];
    }
    g_count_allocations = false;

    if (gated) {
        check((!dirac || visits[0]) && visits[1] && visits[2] && visits[3], "PLD and all gated verify depths reached");
        std::fprintf(stderr, "[gated] PLD=%u M2=%u M3=%u M4=%u\n",visits[0],visits[1],visits[2],visits[3]);
    }
    double max_err = 0.0;
    for (size_t idx = 0u; idx < exact_joint.size(); ++idx) {
        const double emp = static_cast<double>(emp_joint[idx]) / static_cast<double>(N);
        max_err = std::max(max_err, std::abs(emp - exact_joint[idx]));
    }
    check(g_alloc_count == 0ULL, "200k speculative_verify_3draft draws make zero heap allocations");
    check(max_err < 0.003, "speculative_verify_3draft reproduces exact joint (t0, t1, t2) distribution (< 0.003)");
    std::fprintf(stderr,
                 "  [%s] N=%u V=%u max_joint_abs_err=%.5f acc0=%.1f%% acc1=%.1f%% acc2=%.1f%% allocs=%llu\n",
                 gated ? (dirac ? "mixed-gated-mc" : "neural-gated-mc") : dirac ? "pld-dirac3-mc" : "spec3-mc", N, V, max_err,
                 100.0 * static_cast<double>(acc0_cnt) / static_cast<double>(N),
                 100.0 * static_cast<double>(acc1_cnt) / static_cast<double>(N),
                 100.0 * static_cast<double>(acc2_cnt) / static_cast<double>(N),
                 static_cast<unsigned long long>(g_alloc_count));

    // Also verify 3-token PromptLookup on 4-gram match
    qwen4::runtime::PromptLookup pld;
    const std::vector<uint32_t> hist = {10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u, 10u, 20u, 30u};
    pld.sync(hist.data(), hist.size());
    const auto r3 = pld.lookup(hist.data(), hist.size(), 40u, 3u);
    check(r3.matched_n == 4u && r3.count == 3u &&
          r3.tokens[0] == 50u && r3.tokens[1] == 60u && r3.tokens[2] == 70u,
          "PromptLookup proposes 3 draft tokens on 4-gram match when max_draft == 3");
}

void test_pld_dirac2_monte_carlo_and_zero_alloc() {
    constexpr uint32_t V = 8u;
    constexpr uint32_t N = 200000u;
    const std::vector<float> l0 = {1.8f, 1.2f, 0.7f, 0.2f, -0.3f, -0.8f, -1.1f, -1.5f};
    const std::vector<float> l1 = {0.5f, 1.6f, 1.1f, 0.4f, -0.2f, -0.6f, -0.9f, -1.3f};
    const std::vector<float> l2 = {0.3f, 0.9f, 1.7f, 0.8f, -0.1f, -0.5f, -0.8f, -1.2f};
    const uint32_t d0 = 0u;
    const uint32_t d1 = 1u;

    SamplerScratch scratch(V);
    SamplingParams vp{};
    vp.temperature      = 0.9f;
    vp.top_p            = 0.95f;
    vp.top_k            = 8u;
    vp.presence_penalty = 0.6f;
    vp.seed             = 0x20261221ULL;

    // Exact reference joint distribution over (t0, t1)
    std::vector<float> p0(V, 0.0f);
    build_processed_distribution(l0.data(), V, vp, scratch, p0.data());
    std::vector<double> exact_joint(V * V, 0.0);
    for (uint32_t a = 0u; a < V; ++a) {
        SamplingParams p1p = vp;
        p1p.extra_generated_ids[0] = a;
        p1p.extra_generated_count  = 1u;
        std::vector<float> p1(V, 0.0f);
        build_processed_distribution(l1.data(), V, p1p, scratch, p1.data());
        for (uint32_t b = 0u; b < V; ++b) {
            exact_joint[a * V + b] = static_cast<double>(p0[a]) * static_cast<double>(p1[b]);
        }
    }

    std::vector<uint64_t> emp_joint(V * V, 0ULL);
    uint64_t acc0_cnt = 0ULL;
    uint64_t acc1_cnt = 0ULL;

    g_alloc_count = 0ULL;
    g_count_allocations = true;
    for (uint32_t i = 0u; i < N; ++i) {
        SamplingParams cur = vp;
        cur.seq_pos   = i * 3u;
        cur.stream_id = 1u;
        const SpeculativeVerify2Result sv = speculative_verify_2draft_dirac(
            l0.data(), l1.data(), l2.data(), V, d0, d1, cur, scratch);
        if (sv.accepted_drafts >= 1u) ++acc0_cnt;
        if (sv.accepted_drafts >= 2u) ++acc1_cnt;

        const uint32_t t0 = sv.tokens[0];
        uint32_t t1 = 0u;
        if (sv.accepted_count >= 2u) {
            t1 = sv.tokens[1];
        } else {
            SamplingParams r1 = cur;
            r1.seq_pos                = i * 3u + 1u;
            r1.stream_id              = 5u;
            r1.extra_generated_ids[0] = t0;
            r1.extra_generated_count  = 1u;
            t1 = sample_from_logits(l1.data(), V, r1, scratch, nullptr);
        }
        ++emp_joint[t0 * V + t1];
    }
    g_count_allocations = false;

    double max_err = 0.0;
    for (size_t idx = 0u; idx < exact_joint.size(); ++idx) {
        const double emp = static_cast<double>(emp_joint[idx]) / static_cast<double>(N);
        max_err = std::max(max_err, std::abs(emp - exact_joint[idx]));
    }
    check(g_alloc_count == 0ULL, "200k speculative_verify_2draft_dirac draws make zero heap allocations");
    check(max_err < 0.003, "speculative_verify_2draft_dirac reproduces exact joint (t0, t1) distribution (< 0.003)");
    std::fprintf(stderr,
                 "  [pld-dirac2-mc] N=%u V=%u max_joint_abs_err=%.5f acc0=%.1f%% acc1=%.1f%% allocs=%llu\n",
                 N, V, max_err,
                 100.0 * static_cast<double>(acc0_cnt) / static_cast<double>(N),
                 100.0 * static_cast<double>(acc1_cnt) / static_cast<double>(N),
                 static_cast<unsigned long long>(g_alloc_count));
}

} // namespace

int main() {
    std::fprintf(stderr, "=== test_sampler_math (2B_CPU) ===\n");
    test_depth_recovery();
    test_greedy_and_nan();
    test_guard_and_default_eot();
    test_topk_insertion_vs_full_sort_1000();
    test_full_topk_cutoff();
    test_generated_only_penalties();
    test_min_p_top_p_cdf();
    test_philox_determinism();
    test_zero_heap_allocations();
    test_full_vocab_topk_zero_and_alloc();
    test_build_processed_distribution_matches_reference();
    test_speculative_verify_greedy();
    test_speculative_verify_monte_carlo_and_zero_alloc();
    test_speculative_verify_1draft_dirac_monte_carlo_and_zero_alloc();
    test_prompt_lookup_incremental_and_zero_alloc();
    test_shortlist_draft_monte_carlo_and_zero_alloc();
    test_speculative_verify_2draft_monte_carlo_and_zero_alloc();
    benchmark_fused_proposal();
    test_speculative_verify_3draft_monte_carlo_and_zero_alloc(true, true, true);
    test_speculative_verify_3draft_monte_carlo_and_zero_alloc();
    test_speculative_verify_3draft_monte_carlo_and_zero_alloc(true);
    test_speculative_verify_3draft_monte_carlo_and_zero_alloc(false, true);
    test_speculative_verify_3draft_monte_carlo_and_zero_alloc(true, true);
    test_pld_dirac2_monte_carlo_and_zero_alloc();
    if (g_failures == 0) {
        std::fprintf(stderr, "PASS: all sampler math, guard, penalties, PRNG and zero-alloc checks\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
    return 1;
}
