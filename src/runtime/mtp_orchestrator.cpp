#include "runtime/mtp_orchestrator.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace qwen4::runtime {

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

float lookup_top64_prob(const Q4LmHeadOut& lm_out,
                        uint32_t token_id,
                        float temperature,
                        uint32_t top_k) noexcept {
    const uint32_t k = std::clamp(top_k, 1u, kRebarTopKLogits);
    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;

    float max_l = lm_out.top64_logits[0];
    for (uint32_t i = 1u; i < k; ++i) {
        if (lm_out.top64_logits[i] > max_l) max_l = lm_out.top64_logits[i];
    }

    double sum_exp = 0.0;
    double tok_exp = 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        const double e = std::exp(static_cast<double>(lm_out.top64_logits[i] - max_l) * static_cast<double>(inv_t));
        sum_exp += e;
        if (lm_out.top64_ids[i] == token_id) {
            tok_exp = e;
        }
    }
    return (sum_exp > 0.0) ? static_cast<float>(tok_exp / sum_exp) : 0.0f;
}

} // namespace

std::array<uint32_t, 4> philox4x32_10(uint64_t seed, uint32_t seq_pos, uint32_t stream_id) noexcept {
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

float philox_uniform_f32(uint64_t seed, uint32_t seq_pos, uint32_t stream_id) noexcept {
    const auto r = philox4x32_10(seed, seq_pos, stream_id);
    // 24-bit uniform mantissa in [0, 1)
    return static_cast<float>(r[0] >> 8u) * (1.0f / 16777216.0f);
}

uint32_t sample_token_from_lm_out(const Q4LmHeadOut& lm_out,
                                  bool greedy,
                                  float temperature,
                                  uint32_t top_k,
                                  uint64_t philox_seed,
                                  uint32_t seq_pos,
                                  float* out_prob) noexcept {
    if (greedy || temperature <= 1e-6f) {
        if (out_prob != nullptr) *out_prob = 1.0f;
        return lm_out.argmax_id;
    }

    const uint32_t k = std::clamp(top_k, 1u, kRebarTopKLogits);
    const float inv_t = 1.0f / temperature;

    float max_l = lm_out.top64_logits[0];
    for (uint32_t i = 1u; i < k; ++i) {
        if (lm_out.top64_logits[i] > max_l) max_l = lm_out.top64_logits[i];
    }

    double probs[kRebarTopKLogits]{};
    double sum_exp = 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        probs[i] = std::exp(static_cast<double>(lm_out.top64_logits[i] - max_l) * static_cast<double>(inv_t));
        sum_exp += probs[i];
    }
    if (sum_exp <= 0.0) {
        if (out_prob != nullptr) *out_prob = 1.0f;
        return lm_out.argmax_id;
    }

    const double u = static_cast<double>(philox_uniform_f32(philox_seed, seq_pos, 0u));
    double cdf = 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        const double p = probs[i] / sum_exp;
        cdf += p;
        if (u <= cdf || i + 1u == k) {
            if (out_prob != nullptr) *out_prob = static_cast<float>(p);
            return lm_out.top64_ids[i];
        }
    }
    if (out_prob != nullptr) *out_prob = 1.0f;
    return lm_out.argmax_id;
}

void MtpOrchestrator::init(DecodeScheduler* scheduler,
                           uint32_t mtp_depth,
                           bool greedy,
                           float temperature,
                           uint32_t top_k,
                           uint64_t philox_seed) noexcept {
    scheduler_   = scheduler;
    mtp_depth_   = std::min(mtp_depth, 3u); // M = 1 + depth in {1, 2, 3, 4}
    greedy_      = greedy;
    temperature_ = temperature;
    top_k_       = std::clamp(top_k, 1u, kRebarTopKLogits);
    philox_seed_ = philox_seed;
    reset_stats();
}

Q4Status MtpOrchestrator::step(uint32_t current_token_id,
                               MtpStepResult* out_result,
                               std::string* err) {
    if (scheduler_ == nullptr || !scheduler_->is_initialized() || out_result == nullptr) {
        if (err) *err = "MtpOrchestrator::step: uninitialized scheduler or null output";
        return Q4Status::INVALID_ARGUMENT;
    }

    const auto t0 = std::chrono::steady_clock::now();
    *out_result = {};

    const uint32_t pos_base = scheduler_->seq_len();
    uint32_t eff_depth      = mtp_depth_;
    // Under Headless TinyLFU, clamp eff_depth so a verify step never straddles a swap cadence
    // boundary — every token sees the exact same ERT as M=1 (guarantees 100% M=2/M=3 == M=1 parity).
    if (eff_depth > 0u && scheduler_->promo_controller().headless_lfu_active()) {
        const uint32_t rem = scheduler_->promo_controller().tokens_until_next_headless_swap();
        if (rem > 0u && (1u + eff_depth) > rem) {
            eff_depth = rem - 1u;
        }
    }
    const uint32_t initial_m = 1u + eff_depth;
    out_result->initial_m    = initial_m;

    // Fast path: eff_depth == 0 (M = 1)
    if (eff_depth == 0u) {
        const auto v_t0 = std::chrono::steady_clock::now();
        DecodeStepOutput step_out{};
        const Q4Status st = scheduler_->step_decode(&current_token_id, 1u, &step_out, true, err);
        if (!is_ok(st)) return st;
        const auto v_t1 = std::chrono::steady_clock::now();
        const double verify_ms = std::chrono::duration<double, std::milli>(v_t1 - v_t0).count();
        scheduler_->record_mtp_round_timing(0.0, verify_ms, 0.0);

        const uint32_t next_tok = sample_token_from_lm_out(
            step_out.lm_out[0], greedy_, temperature_, top_k_, philox_seed_, pos_base);
        out_result->accepted_count = 1u;
        out_result->rolled_back    = false;
        out_result->emitted_tokens = {next_tok};
        anchor_slot_               = 0u;

        const auto t1 = std::chrono::steady_clock::now();
        out_result->step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++stats_.verify_steps;
        ++stats_.total_emitted;
        ++stats_.full_accepts;
        return Q4Status::OK;
    }

    // 1. Draft `eff_depth` speculative tokens using 1-layer QSA MTP head (layer 40)
    const auto d_t0 = std::chrono::steady_clock::now();
    uint32_t verify_tokens[kRebarMaxM]{};
    verify_tokens[0] = current_token_id;
    float draft_probs[kRebarMaxM]{};

    uint32_t draft_in_tok = current_token_id;
    for (uint32_t d = 0u; d < eff_depth; ++d) {
        Q4LmHeadOut draft_lm{};
        const Q4Status dst = scheduler_->run_mtp_draft_step(
            draft_in_tok, pos_base + d, &draft_lm, err, d, anchor_slot_);
        if (!is_ok(dst)) return dst;

        float p_draft = 1.0f;
        const uint32_t draft_tok = sample_token_from_lm_out(
            draft_lm, greedy_, temperature_, top_k_, philox_seed_, pos_base + d + 1u, &p_draft);
        verify_tokens[d + 1u] = draft_tok;
        draft_probs[d]        = p_draft;
        draft_in_tok          = draft_tok;
    }
    const auto d_t1 = std::chrono::steady_clock::now();
    const double draft_ms = std::chrono::duration<double, std::milli>(d_t1 - d_t0).count();

    // 2. Parallel 40-layer verification for M = 1 + eff_depth tokens (auto_commit_state = false)
    const auto v_t0 = std::chrono::steady_clock::now();
    DecodeStepOutput verify_out{};
    const Q4Status vst = scheduler_->step_decode(verify_tokens, initial_m, &verify_out, false, err);
    if (!is_ok(vst)) return vst;
    const auto v_t1 = std::chrono::steady_clock::now();
    const double verify_ms = std::chrono::duration<double, std::milli>(v_t1 - v_t0).count();

    // 3. Exact greedy or Philox-4x32-10 speculative acceptance
    uint32_t accepted_drafts = 0u;
    std::vector<uint32_t> emitted;
    emitted.reserve(initial_m);

    for (uint32_t d = 0u; d < eff_depth; ++d) {
        const uint32_t proposed = verify_tokens[d + 1u];
        if (greedy_ || temperature_ <= 1e-6f) {
            const uint32_t target = verify_out.lm_out[d].argmax_id;
            if (target == proposed) {
                emitted.push_back(proposed);
                ++accepted_drafts;
            } else {
                emitted.push_back(target);
                break;
            }
        } else {
            const float p_target = lookup_top64_prob(verify_out.lm_out[d], proposed, temperature_, top_k_);
            const float p_draft  = std::max(draft_probs[d], 1e-9f);
            const float accept_p = std::min(1.0f, p_target / p_draft);
            const float u        = philox_uniform_f32(philox_seed_, pos_base + d, 1u);
            if (u < accept_p) {
                emitted.push_back(proposed);
                ++accepted_drafts;
            } else {
                const uint32_t resampled = sample_token_from_lm_out(
                    verify_out.lm_out[d], false, temperature_, top_k_, philox_seed_, pos_base + d);
                emitted.push_back(resampled);
                break;
            }
        }
    }

    // If all drafts accepted, emit bonus token from the last verified position
    if (accepted_drafts == eff_depth) {
        const uint32_t bonus = sample_token_from_lm_out(
            verify_out.lm_out[eff_depth], greedy_, temperature_, top_k_,
            philox_seed_, pos_base + eff_depth);
        emitted.push_back(bonus);
    }

    const uint32_t accepted_count = static_cast<uint32_t>(emitted.size()); // a in [1..initial_m]

    // 4. 0-ULP State Commit: a == M -> 0 us flip; a < M -> CB_TMPL_GDN_ROLLBACK replay (cur -> cur^1) + flip
    bool rolled_back = false;
    double rollback_ms = 0.0;
    if (accepted_count == initial_m) {
        scheduler_->flip_state_buf_idx();
        ++stats_.full_accepts;
    } else {
        const auto rb_t0 = std::chrono::steady_clock::now();
        const Q4Status rst = scheduler_->run_gdn_rollback(accepted_count, pos_base, err);
        if (!is_ok(rst)) return rst;
        const auto rb_t1 = std::chrono::steady_clock::now();
        rollback_ms = std::chrono::duration<double, std::milli>(rb_t1 - rb_t0).count();
        rolled_back = true;
        ++stats_.rollbacks;
    }
    scheduler_->record_mtp_round_timing(draft_ms, verify_ms, rollback_ms);

    // Commit exact accepted input tokens to sequence history & Engram context
    scheduler_->commit_tokens(verify_tokens, accepted_count);
    anchor_slot_ = (accepted_count > 0u) ? (accepted_count - 1u) : 0u;

    const auto t1 = std::chrono::steady_clock::now();

    ++stats_.verify_steps;
    stats_.draft_tokens    += eff_depth;
    stats_.accepted_drafts += accepted_drafts;
    stats_.total_emitted   += accepted_count;

    out_result->accepted_count = accepted_count;
    out_result->rolled_back    = rolled_back;
    out_result->emitted_tokens = std::move(emitted);
    out_result->step_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Q4Status::OK;
}

Q4Status MtpOrchestrator::generate(const std::vector<uint32_t>& prompt_tokens,
                                   uint32_t max_new_tokens,
                                   bool stop_on_eos,
                                   std::vector<uint32_t>* out_generated,
                                   std::string* err) {
    if (scheduler_ == nullptr || !scheduler_->is_initialized() || prompt_tokens.empty() || out_generated == nullptr) {
        if (err) *err = "MtpOrchestrator::generate: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    // Always start from clean sequence state (prevents dirty KV/GDN/tail across calls)
    Q4Status st = scheduler_->reset_sequence(err);
    if (!is_ok(st)) return st;

    anchor_slot_ = 0u;
    out_generated->clear();
    out_generated->reserve(max_new_tokens);
    if (max_new_tokens == 0u) return Q4Status::OK;

    // Feed ALL prompt tokens sequentially (M=1) so the final prompt token's exact 40-layer
    // hidden state is materialized in slot 0 and yields the first generated token t_N.
    DecodeStepOutput last_prompt_out{};
    for (size_t i = 0u; i < prompt_tokens.size(); ++i) {
        const uint32_t tok = prompt_tokens[i];
        st = scheduler_->step_decode(&tok, 1u, &last_prompt_out, true, err);
        if (!is_ok(st)) return st;
    }

    const uint32_t first_pos = static_cast<uint32_t>(prompt_tokens.size() - 1u);
    uint32_t cur_tok = sample_token_from_lm_out(
        last_prompt_out.lm_out[0], greedy_, temperature_, top_k_, philox_seed_, first_pos);
    out_generated->push_back(cur_tok);
    anchor_slot_ = 0u;
    if (stop_on_eos && cur_tok == kEosTokenId) {
        return Q4Status::OK;
    }

    while (out_generated->size() < max_new_tokens) {
        MtpStepResult res{};
        st = step(cur_tok, &res, err);
        if (!is_ok(st)) return st;

        bool hit_eos = false;
        for (uint32_t tok : res.emitted_tokens) {
            if (out_generated->size() >= max_new_tokens) break;
            out_generated->push_back(tok);
            cur_tok = tok;
            if (stop_on_eos && tok == kEosTokenId) {
                hit_eos = true;
                break;
            }
        }
        if (hit_eos) break;
    }

    return Q4Status::OK;
}

} // namespace qwen4::runtime
