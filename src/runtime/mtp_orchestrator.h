#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/prompt_lookup.h"
#include "qwen4/rebar_abi.h"
#include "qwen4/sampler.h"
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
    uint64_t verify_steps       = 0ULL;
    uint64_t draft_tokens       = 0ULL;
    uint64_t accepted_drafts    = 0ULL;
    uint64_t total_emitted      = 0ULL;
    uint64_t rollbacks          = 0ULL;
    uint64_t full_accepts       = 0ULL;
    uint64_t mtp_m2_rounds      = 0ULL;
    uint64_t mtp_m3_rounds      = 0ULL;
    uint64_t mtp_m4_rounds      = 0ULL;
    uint64_t mtp_d1_skipped     = 0ULL;
    uint64_t mtp_d1_dropped     = 0ULL;
    uint64_t mtp_d2_dropped     = 0ULL;
    uint64_t pld_hits           = 0ULL;
    uint64_t pld_accepted       = 0ULL;
    double   pld_draft_ms_saved = 0.0;
    double   gen_wall_ms        = 0.0; // True decode wall-clock ms (excluding prompt prefill)

    double mean_accepted_tokens_per_step() const noexcept {
        return (verify_steps > 0ULL)
                   ? (static_cast<double>(total_emitted) / static_cast<double>(verify_steps))
                   : 0.0;
    }
    double avg_round_ms() const noexcept {
        return (verify_steps > 0ULL)
                   ? (gen_wall_ms / static_cast<double>(verify_steps))
                   : 0.0;
    }
    double committed_tok_s(uint64_t committed_tokens) const noexcept {
        return (gen_wall_ms > 0.0)
                   ? (static_cast<double>(committed_tokens) / (gen_wall_ms * 1e-3))
                   : 0.0;
    }
    double draft_acceptance_rate() const noexcept {
        return (draft_tokens > 0ULL)
                   ? (static_cast<double>(accepted_drafts) / static_cast<double>(draft_tokens))
                   : 0.0;
    }
};

// Deterministic token sampling from Q4LmHeadOut (greedy argmax or Philox-4x32-10 top-K/top-P softmax).
uint32_t sample_token_from_lm_out(const Q4LmHeadOut& lm_out,
                                  bool greedy,
                                  float temperature,
                                  uint32_t top_k,
                                  uint64_t philox_seed,
                                  uint32_t seq_pos,
                                  float* out_prob = nullptr,
                                  float top_p = 1.0f,
                                  float presence_penalty = 0.0f,
                                  const std::vector<uint8_t>* seen_bits = nullptr) noexcept;

class MtpOrchestrator {
public:
    MtpOrchestrator() noexcept = default;

    void init(DecodeScheduler* scheduler,
              uint32_t mtp_depth = kMtpDepthDefault,
              bool greedy = true,
              float temperature = 0.0f,
              uint32_t top_k = kRebarTopKLogits,
              uint64_t philox_seed = 0x20261207ULL,
              float top_p = 1.0f,
              float presence_penalty = 0.0f) noexcept;

    void set_sampling(bool greedy,
                      float temperature,
                      uint32_t top_k,
                      float top_p,
                      float presence_penalty) noexcept;
    bool auto_depth = false;
    DepthPolicy policy{};
    void set_mtp_depth(uint32_t depth) noexcept { mtp_depth_ = std::min(depth, 3u); }
    void set_mtp_p_min(float p_min) noexcept { mtp_p_min_ = std::clamp(p_min, 0.0f, 1.0f); }
    float mtp_p_min() const noexcept { return mtp_p_min_; }
    void set_mtp_joint_p_min(float jp_min) noexcept { mtp_joint_p_min_ = std::clamp(jp_min, 0.0f, 1.0f); }
    float mtp_joint_p_min() const noexcept { return mtp_joint_p_min_; }
    void set_mtp_d2_joint_p_min(float d2_jp_min) noexcept { mtp_d2_joint_p_min_ = std::clamp(d2_jp_min, 0.0f, 1.0f); }
    float mtp_d2_joint_p_min() const noexcept { return mtp_d2_joint_p_min_; }
    void record_mtp_d1_skipped() noexcept { ++stats_.mtp_d1_skipped; }
    void record_mtp_d1_dropped() noexcept { ++stats_.mtp_d1_dropped; }
    void record_mtp_d2_dropped() noexcept { ++stats_.mtp_d2_dropped; }
    void set_gen_wall_ms(double ms) noexcept { stats_.gen_wall_ms = ms; }
    void set_pld_enabled(bool enabled) noexcept { pld_enabled_ = enabled; }
    bool pld_enabled() const noexcept { return pld_enabled_; }
    void reset_pld() noexcept { pld_.reset(); }
    void reset_anchor() noexcept { anchor_slot_ = 0u; }
    void reset_stats() noexcept { stats_ = {}; }
    const MtpStats& stats() const noexcept { return stats_; }
    uint32_t mtp_depth() const noexcept { return mtp_depth_; }

    // Records one REPL-driven stochastic M=2 speculative verification round.
    void record_speculative_step(uint32_t drafted,
                                 uint32_t accepted_drafts,
                                 uint32_t emitted_tokens,
                                 bool full_accept,
                                 bool rolled_back,
                                 bool used_pld = false) noexcept {
        ++stats_.verify_steps;
        stats_.draft_tokens += drafted;
        stats_.accepted_drafts += accepted_drafts;
        stats_.total_emitted += emitted_tokens;
        if (drafted == 1u) ++stats_.mtp_m2_rounds;
        else if (drafted == 2u) ++stats_.mtp_m3_rounds;
        else if (drafted == 3u) ++stats_.mtp_m4_rounds;
        if (used_pld) {
            ++stats_.pld_hits;
            stats_.pld_accepted += accepted_drafts;
            stats_.pld_draft_ms_saved += static_cast<double>(drafted) * avg_mtp_draft_ms_;
        }
        if (full_accept) ++stats_.full_accepts;
        if (rolled_back) ++stats_.rollbacks;
    }

    // Runs one parameterized MTP step (M = 1 + mtp_depth) starting from `current_token_id`.
    Q4Status step(uint32_t current_token_id,
                  MtpStepResult* out_result,
                  std::string* err = nullptr,
                  bool stop_at_eos = false);

    // Phase 2B advanced greedy step used by the --repl server:
    // - clamps MTP depth so at most `max_emit` fresh tokens are emitted,
    // - stops on <|endoftext|>/<|im_end|> when stop_on_turn_end is true,
    // - masks EOT (guard_params.eot_token_id) while *in_think is true and
    //   guard_params.guard_eot_in_think is set, falling back to full logits
    //   readback + qwen4::sample_from_logits for that single step,
    // - updates *in_think from emitted  thinking / </think> tokens.
    Q4Status step_advanced_greedy(uint32_t current_token_id,
                                  uint32_t max_emit,
                                  bool stop_on_turn_end,
                                  const SamplingParams& guard_params,
                                  bool* in_think,
                                  MtpStepResult* out_result,
                                  std::string* err = nullptr);

    // Generates up to `max_new_tokens` starting from `prompt_tokens`, stopping early on EOS if requested.
    // When `use_fast_prefill` is true and `prompt_tokens.size() > 16`, uses DecodeScheduler::prefill_tokens().
    Q4Status generate(const std::vector<uint32_t>& prompt_tokens,
                      uint32_t max_new_tokens,
                      bool stop_on_eos,
                      std::vector<uint32_t>* out_generated,
                      std::string* err = nullptr,
                      bool use_fast_prefill = false,
                      PrefillStats* out_prefill_stats = nullptr);

private:
    DecodeScheduler* scheduler_        = nullptr;
    uint32_t         mtp_depth_        = kMtpDepthDefault; // 0..3
    float            mtp_p_min_         = 0.0f;            // Stage-1: >0 gates d=1 on draft0 conf0
    float            mtp_joint_p_min_   = 0.0f;            // Stage-2: >0 drops d=1 before M=3 verify if conf0*conf1 < joint_p_min
    float            mtp_d2_joint_p_min_= 0.0f;            // Stage-3: >0 drops d=2 before M=4 verify if conf0*conf1*conf2 < d2_joint_p_min
    bool             pld_enabled_      = false;            // Zero-VRAM Core-0 Prompt-Lookup
    double           avg_mtp_draft_ms_ = 2.63;             // Rolling 1-draft ms for pld_draft_ms_saved
    bool             greedy_           = true;
    float            temperature_      = 0.0f;
    uint32_t         top_k_            = kRebarTopKLogits;
    float            top_p_            = 1.0f;
    float            presence_penalty_ = 0.0f;
    uint64_t         philox_seed_      = 0x20261207ULL;
    uint32_t         anchor_slot_      = 0u; // Batch slot (a-1) of last accepted token's hidden state
    std::vector<uint8_t> seen_bits_{};
    PromptLookup     pld_{};
    MtpStats         stats_{};
    std::unique_ptr<SamplerScratch> adv_scratch_;
    std::vector<float>              adv_logits_;
};

} // namespace qwen4::runtime
