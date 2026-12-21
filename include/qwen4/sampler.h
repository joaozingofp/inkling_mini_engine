#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// Phase 2B: Zero-Allocation C++20 Posterior Sampler
//
// - Deterministic greedy (temperature <= 0): max logit, lowest token_id tie.
// - Philox-4x32-10 counter-based PRNG keyed by (seed, seq_pos, stream_id).
// - Penalties apply ONLY to generated token IDs of the current turn
//   (never to prompt/prefilled tokens).
// - min_p / top_p CDF truncation; L1 insertion top-K scan for K <= 64.
// - guard_eot_in_think masks EOT (default 248044) while inside an open think.
// - NaN is treated as -INFINITY; -INFINITY entries are masked out.
// - sample_from_logits() performs ZERO heap allocations once scratch is
//   prepared (the default SamplerScratch pre-sizes for the Qwen4 vocab).
// ============================================================================

inline constexpr uint32_t kSamplerFastTopK = 64u;
inline constexpr uint64_t kSamplerDefaultSeed = 0x20261207ULL;

struct SamplingParams {
    float    temperature          = 1.0f;
    uint32_t top_k                = 0u;   // 0 = disabled (all candidates)
    float    top_p                = 1.0f; // [0,1], 1 = disabled
    float    min_p                = 0.0f; // [0,1), relative to max prob
    float    presence_penalty     = 0.0f;
    float    frequency_penalty    = 0.0f;
    float    repetition_penalty   = 1.0f; // 1.0 = disabled
    uint64_t seed                 = kSamplerDefaultSeed;
    uint32_t seq_pos              = 0u;
    uint32_t stream_id            = 0u;
    bool     guard_eot_in_think   = false;
    bool     in_think             = false;
    uint32_t eot_token_id         = kEosTokenId; // 248044
    uint32_t think_open_token_id  = 248068u;     //  thinking
    uint32_t think_close_token_id = 248069u;     // </think>

    // Optional generated-token history (generated-only penalties). Either
    // (generated_ids, generated_count) or the legacy alias
    // (generated_tokens, num_generated_tokens) may be supplied. If both are
    // null, SamplerScratch::generated_tokens is used.
    const uint32_t* generated_ids      = nullptr;
    uint32_t        generated_count    = 0u;
    const uint32_t* generated_tokens   = nullptr;
    uint32_t        num_generated_tokens = 0u;

    // Optional inline speculative prefix tokens (0..3) included in generated-token
    // penalty counts without mutating or allocating the caller's history buffer.
    uint32_t        extra_generated_ids[3] = {0u, 0u, 0u};
    uint32_t        extra_generated_count  = 0u;
};

struct SamplerScratch {
    // Fast L1 insertion top-K workspace (K <= 64).
    std::array<uint32_t, kSamplerFastTopK> top_ids{};
    std::array<float,    kSamplerFastTopK> top_logits{};

    // Vocab-sized workspaces pre-sized by the constructor/prepare() so that
    // sample_from_logits() never allocates.
    std::vector<uint32_t> cand_ids;
    std::vector<float>    cand_logits;
    std::vector<double>   weights;
    std::vector<uint32_t> gen_counts;
    std::vector<uint32_t> touched_tokens;

    // Optional history maintained through note_generated_token().
    std::vector<uint32_t> generated_tokens;

    // Phase 2B speculative verification workspaces (dense vocab-sized).
    // Pre-allocated in prepare() so build_processed_distribution() and
    // speculative_verify_1draft() perform ZERO heap allocations.
    std::vector<float> spec_draft_logits;
    std::vector<float> spec_verify_logits;
    std::vector<float> spec_q;
    std::vector<float> spec_q1;
    std::vector<float> spec_q2;
    std::vector<float> spec_p;
    std::vector<float> spec_residual;

    SamplerScratch();
    explicit SamplerScratch(uint32_t vocab_size);

    // Pre-size all workspaces for a vocabulary of `vocab_size` tokens.
    // The default constructor prepares for the full Qwen4 vocab (248320).
    // For allocation-free top_k=0 / top_k>64 full-vocab sampling, call this
    // with the actual vocab size before entering a real-time loop. If the
    // scratch is under-sized, those paths fall back to an allocation-free
    // top-64 scan (correct for any fixed K<=64, approximate for K>64/0).
    void prepare(uint32_t vocab_size);
    void clear_generated_tokens() noexcept { generated_tokens.clear(); }
    void note_generated_token(uint32_t token_id);
};

// Deterministic 10-round Philox-4x32 PRNG.
std::array<uint32_t, 4> philox4x32_10(uint64_t seed,
                                      uint32_t seq_pos,
                                      uint32_t stream_id = 0u) noexcept;
float philox_uniform_f32(uint64_t seed,
                         uint32_t seq_pos,
                         uint32_t stream_id = 0u) noexcept;

// Full-vocabulary sampler. Returns the selected token ID. Optionally writes
// the selected candidate's normalized probability to out_prob.
uint32_t sample_from_logits(const float* logits,
                            uint32_t vocab_size,
                            const SamplingParams& params,
                            SamplerScratch& scratch,
                            float* out_prob = nullptr) noexcept;

// Sampler over an already-truncated candidate list (e.g. GPU top-64 mailbox).
uint32_t sample_from_topk(const uint32_t* ids,
                          const float* logits,
                          uint32_t count,
                          const SamplingParams& params,
                          SamplerScratch& scratch,
                          float* out_prob = nullptr) noexcept;

// Builds the complete processed probability distribution over `vocab_size`
// tokens into `out_probs[0..vocab_size)`. The distribution mirrors
// sample_from_logits() exactly: generated-only penalties, repetition penalty,
// temperature, top-K truncation, min_p and top_p nucleus truncation, plus the
// think-mode EOT guard. Greedy (temperature <= 0) yields a one-hot argmax
// distribution with lowest-token-id tie breaking. Zero heap allocations once
// scratch is prepared for `vocab_size` (out_probs is caller-owned).
void build_processed_distribution(const float* logits,
                                  uint32_t vocab_size,
                                  const SamplingParams& params,
                                  SamplerScratch& scratch,
                                  float* out_probs) noexcept;

// One-draft speculative verification (M=2 MTP path).
// `verify_logits` are the target model's full-vocab logits for the drafted
// position; `draft_probs` is the dense processed draft distribution q over
// [0, vocab_size) used to propose `draft_token` d0 (typically sampled with
// Philox). The verification uniform is
//   u = philox_uniform_f32(params.seed, params.seq_pos, params.stream_id),
// accepting d0 iff u * q(d0) <= p_0(d0). On rejection, returns an exact
// residual sample r(x) ∝ max(0, p_0(x) - q(x)) over the support union, falling
// back to p_0 if the residual mass is <= 1e-12. Greedy temperature <= 0 is
// special-cased: d0 is accepted iff d0 == argmax(p_0), otherwise argmax(p_0)
// is returned (exact greedy M=1 equivalence). Zero heap allocations once
// scratch is prepared for `vocab_size`.
uint32_t speculative_verify_1draft(const float* verify_logits,
                                   uint32_t vocab_size,
                                   const float* draft_probs,
                                   uint32_t draft_token,
                                   const SamplingParams& params,
                                   SamplerScratch& scratch,
                                   bool* out_accepted = nullptr,
                                   float* out_prob = nullptr) noexcept;

// One-draft speculative verification for a Dirac-delta deterministic draft d0
// (e.g. Prompt-Lookup Decoding): q(x) = 1[x == d0].
// - Greedy (temperature <= 0): accepts iff d0 == argmax(p_0), else returns argmax(p_0).
// - Stochastic (temperature > 0): accepts d0 with exact probability p_0(d0)
//   (using u = philox_uniform_f32(seed, seq_pos, stream_id) < p_0(d0)); on reject,
//   zeros p_0(d0), renormalizes p_0 over x != d0, and samples from the exact
//   residual distribution r(x) = p_0(x) / (1 - p_0(d0)). Mathematically 0-KLD!
// - Zero heap allocations once scratch is prepared for `vocab_size`.
uint32_t speculative_verify_1draft_dirac(const float* verify_logits,
                                         uint32_t vocab_size,
                                         uint32_t draft_token,
                                         const SamplingParams& params,
                                         SamplerScratch& scratch,
                                         bool* out_accepted = nullptr,
                                         float* out_prob = nullptr) noexcept;

// Draft-only shortlist sampler (Slice 4A): scans `shortlist_k` logits mapped by
// `shortlist_ids[0..shortlist_k)` into real vocab IDs, applies exact penalties &
// think-mode EOT guard by real vocab_id, writes the sparse full-vocab draft
// distribution `out_q_full[0..vocab_size)` (0.0f outside the shortlist), and
// returns the sampled real vocab_id. Paired with full-vocab speculative_verify_1draft(),
// this preserves exact 0-KLD target distribution over all `vocab_size` tokens.
// Zero heap allocations once `scratch` is prepared for `vocab_size`.
uint32_t sample_draft_shortlist(const float* shortlist_logits,
                                const uint32_t* shortlist_ids,
                                uint32_t shortlist_k,
                                uint32_t vocab_size,
                                const SamplingParams& params,
                                SamplerScratch& scratch,
                                float* out_q_full,
                                float* out_prob = nullptr) noexcept;

struct SpeculativeVerify2Result {
    uint32_t accepted_count  = 0u; // 1 ([t0]), 2 ([d0, t1]), or 3 ([d0, d1, t2])
    uint32_t accepted_drafts = 0u; // 0, 1, or 2
    uint32_t tokens[3]       = {0u, 0u, 0u};
    bool     in_think_after  = false;
};

// Exact two-draft speculative verification (M=3 MTP path, 0 heap allocations).
// Supports BOTH full-vocab and shortlisted dense draft distributions q0, q1
// (0.0f outside shortlist), and updates presence/frequency/repetition penalties
// plus guard_eot_in_think accurately across positions 0 -> 1 -> 2:
// - Step 0: verify d0 against p0 (verify_logits_0) with accept prob min(1, p0(d0)/q0(d0)).
//   On reject, resample t0 from norm(max(0, p0 - q0)) and return accepted_count = 1 ([t0]).
// - Step 1 (if d0 accepted): temporarily include d0 in generated-token penalty counts and
//   update in_think from d0, then verify d1 against p1 (verify_logits_1) with min(1, p1(d1)/q1(d1)).
//   On reject, resample t1 from norm(max(0, p1 - q1)) and return accepted_count = 2 ([d0, t1]).
// - Step 2 (if both d0 and d1 accepted): temporarily include {d0, d1} in penalty counts and
//   update in_think from d1, sample bonus token t2 from p2 (verify_logits_2), and return
//   accepted_count = 3 ([d0, d1, t2]).
SpeculativeVerify2Result speculative_verify_2draft(const float* verify_logits_0,
                                                   const float* verify_logits_1,
                                                   const float* verify_logits_2,
                                                   uint32_t vocab_size,
                                                   const float* draft_probs_0,
                                                   const float* draft_probs_1,
                                                   uint32_t d0,
                                                   uint32_t d1,
                                                   const SamplingParams& params,
                                                   SamplerScratch& scratch) noexcept;

struct SpeculativeVerify3Result {
    uint32_t accepted_count  = 0u; // 1 ([t0]), 2 ([d0, t1]), 3 ([d0, d1, t2]), or 4 ([d0, d1, d2, t3])
    uint32_t accepted_drafts = 0u; // 0, 1, 2, or 3
    uint32_t tokens[4]       = {0u, 0u, 0u, 0u};
    bool     in_think_after  = false;
};

// Exact three-draft speculative verification (M=4 MTP path, 0 heap allocations).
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
                                                   SamplerScratch& scratch) noexcept;

// Convenience helpers for REPL / MTP state tracking.
bool sampler_token_opens_think(uint32_t token_id,
                               const SamplingParams& params) noexcept;
bool sampler_token_closes_think(uint32_t token_id,
                                const SamplingParams& params) noexcept;

} // namespace qwen4
