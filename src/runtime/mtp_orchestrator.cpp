#include "runtime/mtp_orchestrator.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace qwen4::runtime {

namespace {

inline bool is_seen_bit(const std::vector<uint8_t>* bits, uint32_t tok_id) noexcept {
    if (bits == nullptr || tok_id >= kVocabSize) return false;
    const size_t idx = static_cast<size_t>(tok_id >> 3u);
    if (idx >= bits->size()) return false;
    return (((*bits)[idx] >> (tok_id & 7u)) & 1u) != 0u;
}

inline void set_seen_bit(std::vector<uint8_t>& bits, uint32_t tok_id) noexcept {
    if (tok_id < kVocabSize) {
        const size_t idx = static_cast<size_t>(tok_id >> 3u);
        if (idx < bits.size()) bits[idx] |= static_cast<uint8_t>(1u << (tok_id & 7u));
    }
}

float lookup_top64_prob(const Q4LmHeadOut& lm_out,
                        uint32_t token_id,
                        float temperature,
                        uint32_t top_k,
                        float presence_penalty = 0.0f,
                        const std::vector<uint8_t>* seen_bits = nullptr) noexcept {
    const uint32_t k = std::clamp(top_k, 1u, kRebarTopKLogits);
    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;

    float adj_logits[kRebarTopKLogits]{};
    float max_l = -1e38f;
    for (uint32_t i = 0u; i < k; ++i) {
        float l = lm_out.top64_logits[i];
        if (presence_penalty > 0.0f && is_seen_bit(seen_bits, lm_out.top64_ids[i])) {
            l -= presence_penalty;
        }
        adj_logits[i] = l;
        if (i == 0u || l > max_l) max_l = l;
    }

    double sum_exp = 0.0;
    double tok_exp = 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        const double e = std::exp(static_cast<double>(adj_logits[i] - max_l) * static_cast<double>(inv_t));
        sum_exp += e;
        if (lm_out.top64_ids[i] == token_id) {
            tok_exp = e;
        }
    }
    return (sum_exp > 0.0) ? static_cast<float>(tok_exp / sum_exp) : 0.0f;
}

// Core-0 confidence score from GPU top-64 mailbox: p_hat = 1 / (1 + sum_{j>0} exp(l_j - l_0)).
// Zero extra PCIe bytes; on sharp distributions (p >= 0.85), top-64 softmax matches full-vocab softmax closely.
float compute_top64_top1_prob(const Q4LmHeadOut& lm_out) noexcept {
    const float l0 = lm_out.top64_logits[0];
    if (!std::isfinite(l0)) return 0.0f;
    double denom = 1.0;
    for (uint32_t i = 1u; i < kRebarTopKLogits; ++i) {
        const float li = lm_out.top64_logits[i];
        if (!std::isfinite(li)) continue;
        const double d = static_cast<double>(li - l0);
        if (d > -40.0) denom += std::exp(d);
    }
    return static_cast<float>(1.0 / denom);
}

// Sample from top-64 excluding `excluded_token_id` (used for exact Dirac-delta PLD rejection residual).
uint32_t sample_top64_excluding(const Q4LmHeadOut& lm_out,
                                uint32_t excluded_token_id,
                                float temperature,
                                uint32_t top_k,
                                uint64_t philox_seed,
                                uint32_t seq_pos,
                                float top_p,
                                float presence_penalty,
                                const std::vector<uint8_t>* seen_bits) noexcept {
    const bool apply_pen = (presence_penalty > 0.0f) && (seen_bits != nullptr);
    const uint32_t k = std::clamp(top_k, 1u, kRebarTopKLogits);
    uint32_t ord[kRebarTopKLogits]{};
    float adj_logits[kRebarTopKLogits]{};
    for (uint32_t i = 0u; i < k; ++i) {
        ord[i] = i;
        float l = lm_out.top64_logits[i];
        if (apply_pen && is_seen_bit(seen_bits, lm_out.top64_ids[i])) {
            l -= presence_penalty;
        }
        adj_logits[i] = l;
    }
    if (apply_pen) {
        std::stable_sort(ord, ord + k, [&](uint32_t a, uint32_t b) {
            return adj_logits[a] > adj_logits[b];
        });
    }
    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
    const float max_l = adj_logits[ord[0]];
    double probs[kRebarTopKLogits]{};
    double sum_exp = 0.0;
    for (uint32_t idx = 0u; idx < k; ++idx) {
        probs[idx] = std::exp(static_cast<double>(adj_logits[ord[idx]] - max_l) * static_cast<double>(inv_t));
        sum_exp += probs[idx];
    }
    uint32_t eff_k = k;
    if (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0) {
        double cum = 0.0;
        eff_k = 0u;
        for (uint32_t idx = 0u; idx < k; ++idx) {
            cum += probs[idx] / sum_exp;
            ++eff_k;
            if (cum >= static_cast<double>(top_p)) break;
        }
        if (eff_k == 0u) eff_k = 1u;
    }
    double rem_sum = 0.0;
    for (uint32_t idx = 0u; idx < eff_k; ++idx) {
        if (lm_out.top64_ids[ord[idx]] == excluded_token_id) {
            probs[idx] = 0.0;
        } else {
            rem_sum += probs[idx];
        }
    }
    if (!(rem_sum > 1e-12)) {
        return excluded_token_id;
    }
    const double u = static_cast<double>(philox_uniform_f32(philox_seed, seq_pos, 2u));
    double cdf = 0.0;
    uint32_t last_id = lm_out.top64_ids[ord[0]];
    for (uint32_t idx = 0u; idx < eff_k; ++idx) {
        if (probs[idx] <= 0.0) continue;
        last_id = lm_out.top64_ids[ord[idx]];
        cdf += probs[idx] / rem_sum;
        if (u < cdf) return last_id;
    }
    return last_id;
}

} // namespace

uint32_t sample_token_from_lm_out(const Q4LmHeadOut& lm_out,
                                  bool greedy,
                                  float temperature,
                                  uint32_t top_k,
                                  uint64_t philox_seed,
                                  uint32_t seq_pos,
                                  float* out_prob,
                                  float top_p,
                                  float presence_penalty,
                                  const std::vector<uint8_t>* seen_bits) noexcept {
    const bool apply_pen = (presence_penalty > 0.0f) && (seen_bits != nullptr);
    if ((greedy || temperature <= 1e-6f) && !apply_pen) {
        if (out_prob != nullptr) *out_prob = 1.0f;
        return lm_out.argmax_id;
    }

    const uint32_t k = std::clamp(top_k, 1u, kRebarTopKLogits);
    uint32_t ord[kRebarTopKLogits]{};
    float adj_logits[kRebarTopKLogits]{};
    for (uint32_t i = 0u; i < k; ++i) {
        ord[i] = i;
        float l = lm_out.top64_logits[i];
        if (apply_pen && is_seen_bit(seen_bits, lm_out.top64_ids[i])) {
            l -= presence_penalty;
        }
        adj_logits[i] = l;
    }
    if (apply_pen) {
        std::stable_sort(ord, ord + k, [&](uint32_t a, uint32_t b) {
            return adj_logits[a] > adj_logits[b];
        });
    }
    if (greedy || temperature <= 1e-6f) {
        if (out_prob != nullptr) *out_prob = 1.0f;
        return lm_out.top64_ids[ord[0]];
    }

    const float inv_t = 1.0f / temperature;
    const float max_l = adj_logits[ord[0]];

    double probs[kRebarTopKLogits]{};
    double sum_exp = 0.0;
    for (uint32_t idx = 0u; idx < k; ++idx) {
        probs[idx] = std::exp(static_cast<double>(adj_logits[ord[idx]] - max_l) * static_cast<double>(inv_t));
        sum_exp += probs[idx];
    }
    if (sum_exp <= 0.0) {
        if (out_prob != nullptr) *out_prob = 1.0f;
        return lm_out.top64_ids[ord[0]];
    }

    // Optional nucleus (top-p) truncation on descending top-K candidates
    uint32_t eff_k = k;
    double eff_sum = sum_exp;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        eff_sum = 0.0;
        eff_k = 0u;
        for (uint32_t idx = 0u; idx < k; ++idx) {
            eff_sum += probs[idx];
            cum += probs[idx] / sum_exp;
            ++eff_k;
            if (cum >= static_cast<double>(top_p)) break;
        }
        if (eff_k == 0u || eff_sum <= 0.0) {
            eff_k = 1u;
            eff_sum = probs[0];
        }
    }

    const double u = static_cast<double>(philox_uniform_f32(philox_seed, seq_pos, 0u));
    double cdf = 0.0;
    for (uint32_t idx = 0u; idx < eff_k; ++idx) {
        const double p = probs[idx] / eff_sum;
        cdf += p;
        if (u <= cdf || idx + 1u == eff_k) {
            if (out_prob != nullptr) *out_prob = static_cast<float>(p);
            return lm_out.top64_ids[ord[idx]];
        }
    }
    if (out_prob != nullptr) *out_prob = 1.0f;
    return lm_out.top64_ids[ord[0]];
}

void MtpOrchestrator::init(DecodeScheduler* scheduler,
                           uint32_t mtp_depth,
                           bool greedy,
                           float temperature,
                           uint32_t top_k,
                           uint64_t philox_seed,
                           float top_p,
                           float presence_penalty) noexcept {
    scheduler_   = scheduler;
    mtp_depth_   = std::min(mtp_depth, 3u); // M = 1 + depth in {1, 2, 3, 4}
    set_sampling(greedy, temperature, top_k, top_p, presence_penalty);
    philox_seed_ = philox_seed;
    anchor_slot_ = 0u;
    reset_stats();
}

void MtpOrchestrator::set_sampling(bool greedy,
                                   float temperature,
                                   uint32_t top_k,
                                   float top_p,
                                   float presence_penalty) noexcept {
    greedy_           = greedy || (temperature <= 1e-6f);
    temperature_      = temperature;
    top_k_            = std::clamp(top_k, 1u, kRebarTopKLogits);
    top_p_            = std::clamp(top_p, 0.01f, 1.0f);
    presence_penalty_ = std::max(0.0f, presence_penalty);
}

Q4Status MtpOrchestrator::step(uint32_t current_token_id,
                               MtpStepResult* out_result,
                               std::string* err,
                               bool stop_at_eos) {
    if (scheduler_ == nullptr || !scheduler_->is_initialized() || out_result == nullptr) {
        if (err) *err = "MtpOrchestrator::step: uninitialized scheduler or null output";
        return Q4Status::INVALID_ARGUMENT;
    }

    auto is_stop_tok = [](uint32_t t) noexcept {
        return (t == kEosTokenId || t == 248046u);
    };

    const bool use_pen = (presence_penalty_ > 0.0f);
    const std::vector<uint8_t>* seen_ptr = nullptr;
    if (use_pen) {
        if (seen_bits_.size() != (kVocabSize + 7u) / 8u) {
            seen_bits_.resize((kVocabSize + 7u) / 8u, 0u);
        } else {
            std::fill(seen_bits_.begin(), seen_bits_.end(), 0u);
        }
        for (uint32_t t : scheduler_->token_history()) {
            set_seen_bit(seen_bits_, t);
        }
        set_seen_bit(seen_bits_, current_token_id);
        seen_ptr = &seen_bits_;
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
        scheduler_->record_mtp_round_timing(0.0, verify_ms, 0.0, 1u, 1u);

        const uint32_t next_tok = sample_token_from_lm_out(
            step_out.lm_out[0], greedy_, temperature_, top_k_, philox_seed_, pos_base,
            nullptr, top_p_, presence_penalty_, seen_ptr);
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

    // 1. Draft `eff_depth` speculative tokens (Core-0 PLD first, fallback to 1-layer QSA MTP head)
    uint32_t verify_tokens[kRebarMaxM]{};
    verify_tokens[0] = current_token_id;
    float draft_probs[kRebarMaxM]{};
    bool used_pld = false;
    double draft_ms = 0.0;

    const unsigned available = eff_depth;
    unsigned matched = 0;
    if (pld_enabled_) {
        const auto& hist = scheduler_->token_history();
        pld_.sync(hist.data(), hist.size());
        const uint32_t pld_max = (greedy_ || temperature_ <= 1e-6f) ? eff_depth : 1u;
        const PromptLookupResult pld_res = pld_.lookup(hist.data(), hist.size(), current_token_id, pld_max);
        if (pld_res.count > 0u) {
            used_pld = true;
            matched = pld_res.matched_n >= 4 ? pld_res.count : 1;
            eff_depth = pld_res.count;
            out_result->initial_m = 1u + eff_depth;
            for (uint32_t d = 0u; d < eff_depth; ++d) {
                verify_tokens[d + 1u] = pld_res.tokens[d];
                draft_probs[d] = 1.0f; // Dirac-delta draft
            }
        }
    }

    if (auto_depth) {
        policy.refresh(*scheduler_);
        eff_depth = policy.choose(available, matched);
        used_pld = policy.lookup;
    }
    if (!used_pld) {
        const auto d_t0 = std::chrono::steady_clock::now();
        uint32_t draft_in_tok = current_token_id;
        float conf0 = 1.0f;
        float conf1 = 1.0f;
        uint32_t drafts_run = 0u;
        for (uint32_t d = 0u; d < eff_depth; ++d) {
            Q4LmHeadOut draft_lm{};
            const Q4Status dst = scheduler_->run_mtp_draft_step(
                draft_in_tok, pos_base + d, &draft_lm, err, d, anchor_slot_);
            if (!is_ok(dst)) {
                if (err) *err = "[mtp_draft d=" + std::to_string(d) + " pos=" + std::to_string(pos_base + d) + "] " + *err;
                return dst;
            }
            ++drafts_run;

            float p_draft = 1.0f;
            const uint32_t draft_tok = sample_token_from_lm_out(
                draft_lm, greedy_, temperature_, top_k_, philox_seed_, pos_base + d + 1u,
                &p_draft, top_p_, presence_penalty_, seen_ptr);
            verify_tokens[d + 1u] = draft_tok;
            draft_probs[d]        = p_draft;
            draft_in_tok          = draft_tok;
            if (use_pen) set_seen_bit(seen_bits_, draft_tok);

            // Three-stage confidence-gated adaptive M=2 <-> M=3 <-> M=4:
            // Stage 1 (after d=0): skip d=1 if p0 < mtp_p_min.
            if (d == 0u && eff_depth >= 2u && (mtp_p_min_ > 0.0f || mtp_joint_p_min_ > 0.0f || mtp_d2_joint_p_min_ > 0.0f)) {
                conf0 = compute_top64_top1_prob(draft_lm);
                const uint32_t max_ctx = scheduler_->config().max_context_tokens;
                if ((mtp_p_min_ > 0.0f && conf0 < mtp_p_min_) || (pos_base + 3u) > max_ctx) {
                    eff_depth = 1u;
                    out_result->initial_m = 2u;
                    ++stats_.mtp_d1_skipped;
                    break;
                }
            }
            // Stage 2 (after d=1): drop d=1 if (p0 * p1) < mtp_joint_p_min; for depth==3 only fire d=2 if p0*p1 >= 0.72.
            if (d == 1u && eff_depth >= 2u && (mtp_joint_p_min_ > 0.0f || eff_depth == 3u)) {
                conf1 = compute_top64_top1_prob(draft_lm);
                const float joint01 = conf0 * conf1;
                if (mtp_joint_p_min_ > 0.0f && joint01 < mtp_joint_p_min_) {
                    eff_depth = 1u;
                    out_result->initial_m = 2u;
                    ++stats_.mtp_d1_dropped;
                    break;
                }
                if (eff_depth == 3u) {
                    const uint32_t max_ctx = scheduler_->config().max_context_tokens;
                    if (joint01 < 0.72f || (pos_base + 4u) > max_ctx) {
                        eff_depth = 2u;
                        out_result->initial_m = 3u;
                        break;
                    }
                }
            }
            // Stage 3 (after d=2): drop d=2 before paying M=4 verify if (p0 * p1 * p2) < mtp_d2_joint_p_min.
            if (d == 2u && eff_depth == 3u && mtp_d2_joint_p_min_ > 0.0f) {
                const float conf2 = compute_top64_top1_prob(draft_lm);
                if ((conf0 * conf1 * conf2) < mtp_d2_joint_p_min_) {
                    eff_depth = 2u;
                    out_result->initial_m = 3u;
                    ++stats_.mtp_d2_dropped;
                }
            }
        }
        if (use_pen) {
            // Restore exact committed + current_token_id seen set for target verification
            std::fill(seen_bits_.begin(), seen_bits_.end(), 0u);
            for (uint32_t t : scheduler_->token_history()) set_seen_bit(seen_bits_, t);
            set_seen_bit(seen_bits_, current_token_id);
        }
        const auto d_t1 = std::chrono::steady_clock::now();
        draft_ms = std::chrono::duration<double, std::milli>(d_t1 - d_t0).count();
        if (drafts_run > 0u && draft_ms > 0.0) {
            avg_mtp_draft_ms_ = 0.8 * avg_mtp_draft_ms_ + 0.2 * (draft_ms / static_cast<double>(drafts_run));
        }
    }

    const uint32_t eff_m = 1u + eff_depth;
    out_result->initial_m = eff_m;

    // 2. Parallel 40-layer verification for M = 1 + eff_depth tokens (auto_commit_state = false)
    const auto v_t0 = std::chrono::steady_clock::now();
    DecodeStepOutput verify_out{};
    const Q4Status vst = scheduler_->step_decode(verify_tokens, eff_m, &verify_out, false, err);
    if (!is_ok(vst)) {
        if (err) *err = "[verify_m M=" + std::to_string(eff_m) + " pos=" + std::to_string(pos_base) + "] " + *err;
        return vst;
    }
    const auto v_t1 = std::chrono::steady_clock::now();
    const double verify_ms = std::chrono::duration<double, std::milli>(v_t1 - v_t0).count();

    // 3. Exact greedy or Philox-4x32-10 speculative acceptance
    uint32_t accepted_drafts = 0u;
    bool hit_stop = false;
    std::vector<uint32_t> emitted;
    emitted.reserve(eff_m);

    for (uint32_t d = 0u; d < eff_depth; ++d) {
        const uint32_t proposed = verify_tokens[d + 1u];
        if ((greedy_ || temperature_ <= 1e-6f) && !use_pen) {
            const uint32_t target = verify_out.lm_out[d].argmax_id;
            if (target == proposed) {
                emitted.push_back(proposed);
                ++accepted_drafts;
                if (stop_at_eos && is_stop_tok(proposed)) { hit_stop = true; break; }
            } else {
                emitted.push_back(target);
                break;
            }
        } else if (greedy_ || temperature_ <= 1e-6f) {
            const uint32_t target = sample_token_from_lm_out(
                verify_out.lm_out[d], true, 0.0f, top_k_, philox_seed_, pos_base + d,
                nullptr, top_p_, presence_penalty_, seen_ptr);
            if (target == proposed) {
                emitted.push_back(proposed);
                ++accepted_drafts;
                if (use_pen) set_seen_bit(seen_bits_, proposed);
                if (stop_at_eos && is_stop_tok(proposed)) { hit_stop = true; break; }
            } else {
                emitted.push_back(target);
                break;
            }
        } else {
            const float p_target = lookup_top64_prob(
                verify_out.lm_out[d], proposed, temperature_, top_k_, presence_penalty_, seen_ptr);
            const float p_draft  = std::max(draft_probs[d], 1e-9f);
            const float accept_p = std::min(1.0f, p_target / p_draft);
            const float u        = philox_uniform_f32(philox_seed_, pos_base + d, 1u);
            if (u < accept_p) {
                emitted.push_back(proposed);
                ++accepted_drafts;
                if (use_pen) set_seen_bit(seen_bits_, proposed);
                if (stop_at_eos && is_stop_tok(proposed)) { hit_stop = true; break; }
            } else {
                const uint32_t resampled = used_pld
                    ? sample_top64_excluding(verify_out.lm_out[d], proposed, temperature_, top_k_,
                                             philox_seed_, pos_base + d, top_p_, presence_penalty_, seen_ptr)
                    : sample_token_from_lm_out(verify_out.lm_out[d], false, temperature_, top_k_,
                                               philox_seed_, pos_base + d, nullptr, top_p_, presence_penalty_, seen_ptr);
                emitted.push_back(resampled);
                break;
            }
        }
    }

    // If all drafts accepted (and didn't already stop at EOS), emit bonus token from the last verified position
    if (accepted_drafts == eff_depth && !hit_stop) {
        const uint32_t bonus = sample_token_from_lm_out(
            verify_out.lm_out[eff_depth], greedy_, temperature_, top_k_,
            philox_seed_, pos_base + eff_depth, nullptr, top_p_, presence_penalty_, seen_ptr);
        emitted.push_back(bonus);
    }

    const uint32_t accepted_count = static_cast<uint32_t>(emitted.size()); // a in [1..eff_m]

    // 4. 0-ULP State Commit: a == M -> 0 us flip; a < M -> CB_TMPL_GDN_ROLLBACK replay (cur -> cur^1) + flip
    bool rolled_back = false;
    double rollback_ms = 0.0;
    if (accepted_count == eff_m) {
        scheduler_->flip_state_buf_idx();
        ++stats_.full_accepts;
    } else {
        const auto rb_t0 = std::chrono::steady_clock::now();
        const Q4Status rst = scheduler_->run_gdn_rollback(accepted_count, pos_base, err);
        if (!is_ok(rst)) {
            if (err) *err = "[rollback a=" + std::to_string(accepted_count) + " pos=" + std::to_string(pos_base) + "] " + *err;
            return rst;
        }
        const auto rb_t1 = std::chrono::steady_clock::now();
        rollback_ms = std::chrono::duration<double, std::milli>(rb_t1 - rb_t0).count();
        rolled_back = true;
        ++stats_.rollbacks;
    }
    scheduler_->record_mtp_round_timing(draft_ms, verify_ms, rollback_ms, accepted_count, eff_m);

    // Commit exact accepted input tokens to sequence history & Engram context
    scheduler_->commit_tokens(verify_tokens, accepted_count);
    if (auto_depth) policy.observe(eff_depth, accepted_count,
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count(),
        used_pld, accepted_drafts, draft_ms, verify_ms, rollback_ms);
    anchor_slot_ = (accepted_count > 0u) ? (accepted_count - 1u) : 0u;

    const auto t1 = std::chrono::steady_clock::now();

    ++stats_.verify_steps;
    if (eff_m == 2u) ++stats_.mtp_m2_rounds;
    else if (eff_m == 3u) ++stats_.mtp_m3_rounds;
    else if (eff_m == 4u) ++stats_.mtp_m4_rounds;
    if (used_pld) {
        ++stats_.pld_hits;
        stats_.pld_accepted += accepted_drafts;
        stats_.pld_draft_ms_saved += static_cast<double>(eff_depth) * avg_mtp_draft_ms_;
    }
    stats_.draft_tokens    += eff_depth;
    stats_.accepted_drafts += accepted_drafts;
    stats_.total_emitted   += accepted_count;

    out_result->accepted_count = accepted_count;
    out_result->rolled_back    = rolled_back;
    out_result->emitted_tokens = std::move(emitted);
    out_result->step_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Q4Status::OK;
}

Q4Status MtpOrchestrator::step_advanced_greedy(uint32_t current_token_id,
                                               uint32_t max_emit,
                                               bool stop_on_turn_end,
                                               const SamplingParams& guard_params,
                                               bool* in_think,
                                               MtpStepResult* out_result,
                                               std::string* err) {
    if (scheduler_ == nullptr || !scheduler_->is_initialized() || out_result == nullptr) {
        if (err) *err = "MtpOrchestrator::step_advanced_greedy: uninitialized scheduler or null output";
        return Q4Status::INVALID_ARGUMENT;
    }

    auto is_stop_tok = [&](uint32_t t) noexcept {
        return t == guard_params.eot_token_id || t == 248046u;
    };

    const auto t0 = std::chrono::steady_clock::now();
    *out_result = {};

    bool cur_in_think = (in_think != nullptr) ? *in_think : guard_params.in_think;
    auto note_think_token = [&](uint32_t tok) {
        if (tok == guard_params.think_open_token_id) cur_in_think = true;
        else if (tok == guard_params.think_close_token_id) cur_in_think = false;
    };

    const uint32_t pos_base = scheduler_->seq_len();
    if (max_emit == 0u) {
        *out_result = {};
        out_result->accepted_count = 0u;
        anchor_slot_ = 0u;
        return Q4Status::OK;
    }
    uint32_t eff_depth = mtp_depth_;
    if (eff_depth > (max_emit - 1u)) {
        eff_depth = max_emit - 1u;
    }
    const uint32_t max_ctx = scheduler_->config().max_context_tokens;
    if (pos_base >= max_ctx) {
        if (err) *err = "MtpOrchestrator::step_advanced_greedy: context capacity exceeded";
        return Q4Status::INVALID_ARGUMENT;
    }
    const uint32_t avail = max_ctx - pos_base;
    if (eff_depth > (avail - 1u)) {
        eff_depth = avail - 1u;
    }
    if (eff_depth > 0u && scheduler_->promo_controller().headless_lfu_active()) {
        const uint32_t rem = scheduler_->promo_controller().tokens_until_next_headless_swap();
        if (rem > 0u && (1u + eff_depth) > rem) {
            eff_depth = (rem > 0u) ? (rem - 1u) : 0u;
        }
    }

    auto guard_fallback = [&](uint32_t row,
                              uint32_t* out_tok) -> Q4Status {
        if (!adv_scratch_) adv_scratch_ = std::make_unique<SamplerScratch>();
        if (adv_logits_.size() != static_cast<size_t>(kVocabSize)) {
            adv_logits_.resize(kVocabSize);
        }
        std::string lerr;
        const Q4Status lst = scheduler_->read_last_logits(row, &adv_logits_, &lerr);
        if (!is_ok(lst)) {
            if (err) *err = lerr.empty() ? "read_last_logits failed in EOT guard fallback" : lerr;
            return lst;
        }
        SamplingParams gp = guard_params;
        gp.temperature = 0.0f;
        gp.guard_eot_in_think = true;
        gp.in_think = true;
        gp.seed = philox_seed_;
        *out_tok = sample_from_logits(adv_logits_.data(), kVocabSize, gp, *adv_scratch_);
        return Q4Status::OK;
    };

    const uint32_t initial_m = 1u + eff_depth;
    out_result->initial_m = initial_m;

    if (eff_depth == 0u) {
        const auto v_t0 = std::chrono::steady_clock::now();
        DecodeStepOutput step_out{};
        const Q4Status st = scheduler_->step_decode(&current_token_id, 1u, &step_out, true, err);
        if (!is_ok(st)) return st;
        const auto v_t1 = std::chrono::steady_clock::now();
        const double verify_ms = std::chrono::duration<double, std::milli>(v_t1 - v_t0).count();
        scheduler_->record_mtp_round_timing(0.0, verify_ms, 0.0, 1u, 1u);

        uint32_t next_tok = step_out.lm_out[0].argmax_id;
        if (guard_params.guard_eot_in_think && cur_in_think &&
            next_tok == guard_params.eot_token_id) {
            const Q4Status gst = guard_fallback(0u, &next_tok);
            if (!is_ok(gst)) return gst;
        }
        note_think_token(next_tok);
        if (in_think != nullptr) *in_think = cur_in_think;

        out_result->accepted_count = 1u;
        out_result->rolled_back = false;
        out_result->emitted_tokens = {next_tok};
        anchor_slot_ = 0u;

        const auto t1 = std::chrono::steady_clock::now();
        out_result->step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++stats_.verify_steps;
        ++stats_.total_emitted;
        ++stats_.full_accepts;
        return Q4Status::OK;
    }

    // 1. Draft `eff_depth` speculative tokens (Core-0 PLD first, fallback to 1-layer QSA MTP head)
    uint32_t verify_tokens[kRebarMaxM]{};
    verify_tokens[0] = current_token_id;
    bool used_pld = false;
    double draft_ms = 0.0;

    const unsigned available = eff_depth;
    unsigned matched = 0;
    if (pld_enabled_) {
        const auto& hist = scheduler_->token_history();
        pld_.sync(hist.data(), hist.size());
        const PromptLookupResult pld_res = pld_.lookup(hist.data(), hist.size(), current_token_id, eff_depth);
        if (pld_res.count > 0u) {
            used_pld = true;
            matched = pld_res.matched_n >= 4 ? pld_res.count : 1;
            eff_depth = pld_res.count;
            for (uint32_t d = 0u; d < eff_depth; ++d) {
                verify_tokens[d + 1u] = pld_res.tokens[d];
            }
        }
    }

    if (auto_depth) {
        policy.refresh(*scheduler_);
        eff_depth = policy.choose(available, matched);
        used_pld = policy.lookup;
    }
    if (!used_pld) {
        const auto d_t0 = std::chrono::steady_clock::now();
        uint32_t draft_in_tok = current_token_id;
        float conf0 = 1.0f;
        float conf1 = 1.0f;
        uint32_t drafts_run = 0u;
        for (uint32_t d = 0u; d < eff_depth; ++d) {
            Q4LmHeadOut draft_lm{};
            const Q4Status dst = scheduler_->run_mtp_draft_step(
                draft_in_tok, pos_base + d, &draft_lm, err, d, anchor_slot_);
            if (!is_ok(dst)) {
                if (err) *err = "[mtp_draft d=" + std::to_string(d) + " pos=" + std::to_string(pos_base + d) + "] " + *err;
                return dst;
            }
            ++drafts_run;
            const uint32_t draft_tok = draft_lm.argmax_id;
            verify_tokens[d + 1u] = draft_tok;
            draft_in_tok = draft_tok;

            // Three-stage confidence-gated adaptive M=2 <-> M=3 <-> M=4:
            if (d == 0u && eff_depth >= 2u && (mtp_p_min_ > 0.0f || mtp_joint_p_min_ > 0.0f || mtp_d2_joint_p_min_ > 0.0f)) {
                conf0 = compute_top64_top1_prob(draft_lm);
                if ((mtp_p_min_ > 0.0f && conf0 < mtp_p_min_) || (pos_base + 3u) > max_ctx) {
                    eff_depth = 1u;
                    ++stats_.mtp_d1_skipped;
                    break;
                }
            }
            if (d == 1u && eff_depth >= 2u && (mtp_joint_p_min_ > 0.0f || eff_depth == 3u)) {
                conf1 = compute_top64_top1_prob(draft_lm);
                const float joint01 = conf0 * conf1;
                if (mtp_joint_p_min_ > 0.0f && joint01 < mtp_joint_p_min_) {
                    eff_depth = 1u;
                    ++stats_.mtp_d1_dropped;
                    break;
                }
                if (eff_depth == 3u && (joint01 < 0.72f || (pos_base + 4u) > max_ctx)) {
                    eff_depth = 2u;
                    break;
                }
            }
            if (d == 2u && eff_depth == 3u && mtp_d2_joint_p_min_ > 0.0f) {
                const float conf2 = compute_top64_top1_prob(draft_lm);
                if ((conf0 * conf1 * conf2) < mtp_d2_joint_p_min_) {
                    eff_depth = 2u;
                    ++stats_.mtp_d2_dropped;
                }
            }
        }
        const auto d_t1 = std::chrono::steady_clock::now();
        draft_ms = std::chrono::duration<double, std::milli>(d_t1 - d_t0).count();
        if (drafts_run > 0u && draft_ms > 0.0) {
            avg_mtp_draft_ms_ = 0.8 * avg_mtp_draft_ms_ + 0.2 * (draft_ms / static_cast<double>(drafts_run));
        }
    }

    const uint32_t eff_m = 1u + eff_depth;
    out_result->initial_m = eff_m;

    // 2. Parallel verification (auto_commit_state = false)
    const auto v_t0 = std::chrono::steady_clock::now();
    DecodeStepOutput verify_out{};
    const Q4Status vst = scheduler_->step_decode(verify_tokens, eff_m, &verify_out, false, err);
    if (!is_ok(vst)) {
        if (err) *err = "[verify_m M=" + std::to_string(eff_m) + " pos=" + std::to_string(pos_base) + "] " + *err;
        return vst;
    }
    const auto v_t1 = std::chrono::steady_clock::now();
    const double verify_ms = std::chrono::duration<double, std::milli>(v_t1 - v_t0).count();

    // 3. Greedy speculative acceptance with optional EOT-in-think guard fallback.
    uint32_t accepted_drafts = 0u;
    bool hit_stop = false;
    bool guard_hit = false;
    uint32_t guard_row = 0u;
    std::vector<uint32_t> emitted;
    emitted.reserve(eff_m);

    for (uint32_t d = 0u; d < eff_depth; ++d) {
        const uint32_t proposed = verify_tokens[d + 1u];
        const uint32_t target = verify_out.lm_out[d].argmax_id;
        if (target == proposed) {
            emitted.push_back(proposed);
            ++accepted_drafts;
            if (proposed == guard_params.eot_token_id &&
                guard_params.guard_eot_in_think && cur_in_think) {
                guard_hit = true;
                guard_row = d;
                break;
            }
            note_think_token(proposed);
            if (stop_on_turn_end && is_stop_tok(proposed)) {
                hit_stop = true;
                break;
            }
        } else {
            emitted.push_back(target);
            if (target == guard_params.eot_token_id &&
                guard_params.guard_eot_in_think && cur_in_think) {
                guard_hit = true;
                guard_row = d;
                break;
            }
            note_think_token(target);
            break;
        }
    }

    if (accepted_drafts == eff_depth && !hit_stop && !guard_hit) {
        const uint32_t bonus = verify_out.lm_out[eff_depth].argmax_id;
        if (bonus == guard_params.eot_token_id &&
            guard_params.guard_eot_in_think && cur_in_think) {
            emitted.push_back(bonus);
            guard_hit = true;
            guard_row = eff_depth;
        } else {
            emitted.push_back(bonus);
            note_think_token(bonus);
            if (stop_on_turn_end && is_stop_tok(bonus)) hit_stop = true;
        }
    }

    if (guard_hit && !emitted.empty()) {
        uint32_t alt = 0u;
        const Q4Status gst = guard_fallback(guard_row, &alt);
        if (!is_ok(gst)) return gst;
        emitted.back() = alt;
        note_think_token(alt);
        hit_stop = false;
    }
    (void)hit_stop;

    const uint32_t accepted_count = static_cast<uint32_t>(emitted.size());

    // 4. 0-ULP state commit / rollback
    bool rolled_back = false;
    double rollback_ms = 0.0;
    if (accepted_count == eff_m) {
        scheduler_->flip_state_buf_idx();
        ++stats_.full_accepts;
    } else {
        const auto rb_t0 = std::chrono::steady_clock::now();
        const Q4Status rst = scheduler_->run_gdn_rollback(accepted_count, pos_base, err);
        if (!is_ok(rst)) {
            if (err) *err = "[rollback a=" + std::to_string(accepted_count) + " pos=" + std::to_string(pos_base) + "] " + *err;
            return rst;
        }
        const auto rb_t1 = std::chrono::steady_clock::now();
        rollback_ms = std::chrono::duration<double, std::milli>(rb_t1 - rb_t0).count();
        rolled_back = true;
        ++stats_.rollbacks;
    }
    scheduler_->record_mtp_round_timing(draft_ms, verify_ms, rollback_ms, accepted_count, eff_m);
    scheduler_->commit_tokens(verify_tokens, accepted_count);
    if (auto_depth) policy.observe(eff_depth, accepted_count,
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count(),
        used_pld, accepted_drafts, draft_ms, verify_ms, rollback_ms);
    anchor_slot_ = (accepted_count > 0u) ? (accepted_count - 1u) : 0u;

    if (in_think != nullptr) *in_think = cur_in_think;

    const auto t1 = std::chrono::steady_clock::now();
    ++stats_.verify_steps;
    if (eff_m == 2u) ++stats_.mtp_m2_rounds;
    else if (eff_m == 3u) ++stats_.mtp_m3_rounds;
    else if (eff_m == 4u) ++stats_.mtp_m4_rounds;
    if (used_pld) {
        ++stats_.pld_hits;
        stats_.pld_accepted += accepted_drafts;
        stats_.pld_draft_ms_saved += static_cast<double>(eff_depth) * avg_mtp_draft_ms_;
    }
    stats_.draft_tokens += eff_depth;
    stats_.accepted_drafts += accepted_drafts;
    stats_.total_emitted += accepted_count;

    out_result->accepted_count = accepted_count;
    out_result->rolled_back = rolled_back;
    out_result->emitted_tokens = std::move(emitted);
    out_result->step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Q4Status::OK;
}

Q4Status MtpOrchestrator::generate(const std::vector<uint32_t>& prompt_tokens,
                                   uint32_t max_new_tokens,
                                   bool stop_on_eos,
                                   std::vector<uint32_t>* out_generated,
                                   std::string* err,
                                   bool use_fast_prefill,
                                   PrefillStats* out_prefill_stats) {
    if (scheduler_ == nullptr || !scheduler_->is_initialized() || prompt_tokens.empty() || out_generated == nullptr) {
        if (err) *err = "MtpOrchestrator::generate: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    // Always start from clean sequence state (prevents dirty KV/GDN/tail across calls)
    Q4Status st = scheduler_->reset_sequence(err);
    if (!is_ok(st)) return st;

    pld_.reset();
    anchor_slot_ = 0u;
    out_generated->clear();
    out_generated->reserve(max_new_tokens);

    Q4LmHeadOut last_lm_out{};
    if (use_fast_prefill && prompt_tokens.size() > 16u) {
        PrefillStats pstats{};
        st = scheduler_->prefill_tokens(prompt_tokens.data(),
                                        static_cast<uint32_t>(prompt_tokens.size()),
                                        &pstats,
                                        err);
        if (!is_ok(st)) return st;
        last_lm_out = pstats.last_lm_out;
        if (out_prefill_stats) *out_prefill_stats = pstats;
    } else {
        // Feed ALL prompt tokens sequentially (M=1) so the final prompt token's exact 40-layer
        // hidden state is materialized in slot 0 and yields the first generated token t_N.
        DecodeStepOutput last_prompt_out{};
        for (size_t i = 0u; i < prompt_tokens.size(); ++i) {
            const uint32_t tok = prompt_tokens[i];
            st = scheduler_->step_decode(&tok, 1u, &last_prompt_out, true, err, false, true);
            if (!is_ok(st)) return st;
        }
        last_lm_out = last_prompt_out.lm_out[0];
    }

    if (max_new_tokens == 0u) return Q4Status::OK;

    const uint32_t first_pos = static_cast<uint32_t>(prompt_tokens.size() - 1u);
    uint32_t cur_tok = sample_token_from_lm_out(
        last_lm_out, greedy_, temperature_, top_k_, philox_seed_, first_pos);
    out_generated->push_back(cur_tok);
    anchor_slot_ = 0u;
    if (stop_on_eos && cur_tok == kEosTokenId) {
        return Q4Status::OK;
    }

    const auto gen_t0 = std::chrono::steady_clock::now();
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
    const auto gen_t1 = std::chrono::steady_clock::now();
    stats_.gen_wall_ms += std::chrono::duration<double, std::milli>(gen_t1 - gen_t0).count();

    return Q4Status::OK;
}

} // namespace qwen4::runtime
