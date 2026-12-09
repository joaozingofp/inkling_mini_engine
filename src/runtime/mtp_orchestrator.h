#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/rebar_abi.h"
#include "runtime/decode_scheduler.h"

namespace qwen4::runtime {

// ============================================================================
// Parameterized 1-Layer QSA MTP Orchestrator (M = 1..4, Default Depth-2 M=3)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §1.1 #8, §6.1, §6.3
//
// - Supports mtp_depth in {0, 1, 2, 3} -> initial_m in {1, 2, 3, 4}.
// - Greedy: deterministic lowest-vocab_id tie-break (100% bit-exact vs M=1).
// - Stochastic: deterministic per-position Philox-4x32-10 sampling & acceptance.
// - 0-ULP Rollback: a == M -> 0 us ping-pong flip; a < M -> CB_TMPL_GDN_ROLLBACK
//   replaying m = 0..a-1 across 30 GDN S + 30 GDN conv + 1 PLE conv + 11 QSA tails.
// ============================================================================

struct MtpStepResult {
    uint32_t              initial_m        = 1u;
    uint32_t              accepted_count   = 1u; // a in [1..initial_m]
    bool                  rolled_back      = false;
    std::vector<uint32_t> emitted_tokens;        // length == accepted_count
    double                step_ms          = 0.0;
};

struct MtpStats {
    uint64_t verify_steps     = 0ULL;
    uint64_t draft_tokens     = 0ULL;
    uint64_t accepted_drafts  = 0ULL;
    uint64_t total_emitted    = 0ULL;
    uint64_t rollbacks        = 0ULL;
    uint64_t full_accepts     = 0ULL;

    double mean_accepted_tokens_per_step() const noexcept {
        return (verify_steps > 0ULL)
                   ? (static_cast<double>(total_emitted) / static_cast<double>(verify_steps))
                   : 0.0;
    }
    double draft_acceptance_rate() const noexcept {
        return (draft_tokens > 0ULL)
                   ? (static_cast<double>(accepted_drafts) / static_cast<double>(draft_tokens))
                   : 0.0;
    }
};

// Deterministic 10-round Philox-4x32 PRNG keyed by (seed, seq_pos, stream_id).
std::array<uint32_t, 4> philox4x32_10(uint64_t seed, uint32_t seq_pos, uint32_t stream_id = 0u) noexcept;
float philox_uniform_f32(uint64_t seed, uint32_t seq_pos, uint32_t stream_id = 0u) noexcept;

// Deterministic token sampling from Q4LmHeadOut (greedy argmax or Philox-4x32-10 top-64 softmax).
uint32_t sample_token_from_lm_out(const Q4LmHeadOut& lm_out,
                                  bool greedy,
                                  float temperature,
                                  uint32_t top_k,
                                  uint64_t philox_seed,
                                  uint32_t seq_pos,
                                  float* out_prob = nullptr) noexcept;

class MtpOrchestrator {
public:
    MtpOrchestrator() noexcept = default;

    void init(DecodeScheduler* scheduler,
              uint32_t mtp_depth = kMtpDepthDefault,
              bool greedy = true,
              float temperature = 0.0f,
              uint32_t top_k = kRebarTopKLogits,
              uint64_t philox_seed = 0x20261207ULL) noexcept;

    void reset_stats() noexcept { stats_ = {}; }
    const MtpStats& stats() const noexcept { return stats_; }
    uint32_t mtp_depth() const noexcept { return mtp_depth_; }

    // Runs one parameterized MTP step (M = 1 + mtp_depth) starting from `current_token_id`.
    Q4Status step(uint32_t current_token_id,
                  MtpStepResult* out_result,
                  std::string* err = nullptr);

    // Generates up to `max_new_tokens` starting from `prompt_tokens`, stopping early on EOS if requested.
    Q4Status generate(const std::vector<uint32_t>& prompt_tokens,
                      uint32_t max_new_tokens,
                      bool stop_on_eos,
                      std::vector<uint32_t>* out_generated,
                      std::string* err = nullptr);

private:
    DecodeScheduler* scheduler_   = nullptr;
    uint32_t         mtp_depth_   = kMtpDepthDefault; // 0..3
    bool             greedy_      = true;
    float            temperature_ = 0.0f;
    uint32_t         top_k_       = kRebarTopKLogits;
    uint64_t         philox_seed_ = 0x20261207ULL;
    uint32_t         anchor_slot_ = 0u;               // Batch slot (a-1) of last accepted token's hidden state
    MtpStats         stats_{};
};

} // namespace qwen4::runtime
