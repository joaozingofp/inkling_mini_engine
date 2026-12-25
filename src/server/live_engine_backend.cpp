#include "server/live_engine_backend.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>

namespace qwen4 {

LiveEngineBackend::~LiveEngineBackend() {
    shutdown();
}

void LiveEngineBackend::engine_thread_loop() {
    std::unique_lock<std::mutex> lk(task_mu_);
    for (;;) {
        task_cv_.wait(lk, [&]() { return thread_stop_ || static_cast<bool>(pending_task_); });
        if (thread_stop_ && !pending_task_) break;
        auto fn = std::move(pending_task_);
        pending_task_ = nullptr;
        lk.unlock();
        if (fn) fn();
        lk.lock();
        task_done_ = true;
        done_cv_.notify_one();
    }
}

void LiveEngineBackend::run_on_engine_thread(std::function<void()> fn) {
    if (std::this_thread::get_id() == engine_thread_.get_id()) {
        fn();
        return;
    }
    std::unique_lock<std::mutex> lk(task_mu_);
    pending_task_ = std::move(fn);
    task_done_    = false;
    task_cv_.notify_one();
    done_cv_.wait(lk, [&]() { return task_done_; });
}

bool LiveEngineBackend::init(const runtime::DecodeSchedulerInitParams& init_params,
                             const std::string& model_id,
                             const std::string& model_alias,
                             const std::string& profile_name,
                             const std::string& kvc_dir,
                             uint32_t initial_mtp_depth,
                             std::string* err) {
    shutdown();

    thread_stop_  = false;
    pending_task_ = nullptr;
    task_done_    = false;
    engine_thread_ = std::thread(&LiveEngineBackend::engine_thread_loop, this);

    bool ok = false;
    run_on_engine_thread([&]() {
        const Q4Status st = sched_.init(init_params, err);
        if (!is_ok(st)) {
            ok = false;
            return;
        }

        const auto& hdr = sched_.q4k_reader().header();
        const auto& cfg = sched_.config();

        cap_.model_id           = model_id.empty() ? "qwen4-35b-a3b" : model_id;
        cap_.model_alias        = model_alias;
        cap_.profile_name       = profile_name;
        cap_.vocab_size         = hdr.vocab_size > 0u ? hdr.vocab_size : kVocabSize;
        cap_.max_context_tokens = cfg.max_context_tokens;
        cap_.eos_token_id       = kEosTokenId;
        cap_.has_mtp            = (hdr.mtp_head_bytes > 0u);
        cap_.max_mtp_depth      = cap_.has_mtp ? 3u : 0u;
        cap_.dedicated_sdma     = sched_.vk().has_dedicated_transfer_queue();
        cap_.supports_resskip   = (cfg.profile == Q4RuntimeProfile::WAYLAND_32K);
        cap_.kvc_dir            = kvc_dir;
        std::memcpy(cap_.model_sha256.data(), hdr.model_sha256, 32u);
        if (sched_.engram_reader().is_open()) {
            std::memcpy(cap_.engram_sha256.data(), sched_.engram_reader().header().engram_sha256, 32u);
        } else {
            cap_.engram_sha256.fill(0u);
        }
        cap_.adapter_sha256.fill(0u);

        rt_.mtp_depth            = std::min(initial_mtp_depth, cap_.max_mtp_depth);
        rt_.mtp_p_min            = 0.80f;
        rt_.mtp_joint_p_min      = 0.60f;
        rt_.mtp_d2_joint_p_min   = 0.55f;
        rt_.pld_enabled          = true;
        rt_.draft_shortlist      = sched_.draft_shortlist_k();
        rt_.enable_headless_lfu  = init_params.enable_headless_lfu_promo;
        rt_.prefill_fast         = true;
        rt_.resskip_enabled      = cfg.resskip_enabled;
        rt_.resskip_thresh       = cfg.resskip_thresh;
        rt_.record_routing_trace = cfg.record_routing_trace;

        mtp_.init(&sched_, rt_.mtp_depth, /*greedy=*/true, 0.0f, 20u, kSamplerDefaultSeed);
        mtp_.set_mtp_p_min(rt_.mtp_p_min);
        mtp_.set_mtp_joint_p_min(rt_.mtp_joint_p_min);
        mtp_.set_mtp_d2_joint_p_min(rt_.mtp_d2_joint_p_min);
        mtp_.set_pld_enabled(rt_.pld_enabled);
        pld_.reset();
        committed_tokens_.clear();
        last_anchor_slot_ = 0u;
        initialized_      = true;
        ok                = true;
    });

    if (!ok) {
        shutdown();
    }
    return ok;
}

void LiveEngineBackend::shutdown() noexcept {
    if (engine_thread_.joinable()) {
        if (initialized_) {
            run_on_engine_thread([&]() {
                sched_.shutdown();
                committed_tokens_.clear();
                initialized_ = false;
            });
        }
        {
            std::lock_guard<std::mutex> lk(task_mu_);
            thread_stop_ = true;
        }
        task_cv_.notify_one();
        engine_thread_.join();
    }
}

bool LiveEngineBackend::apply_runtime_settings(const EngineRuntimeSettings& settings,
                                               std::string* /*err*/) {
    run_on_engine_thread([&]() {
        rt_ = settings;
        rt_.mtp_depth = std::min(rt_.mtp_depth, cap_.max_mtp_depth);
        mtp_.set_mtp_depth(rt_.mtp_depth);
        mtp_.set_mtp_p_min(rt_.mtp_p_min);
        mtp_.set_mtp_joint_p_min(rt_.mtp_joint_p_min);
        mtp_.set_mtp_d2_joint_p_min(rt_.mtp_d2_joint_p_min);
        mtp_.set_pld_enabled(rt_.pld_enabled);
    });
    return true;
}

bool LiveEngineBackend::reset_sequence(std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        const Q4Status st = sched_.reset_sequence(err);
        if (!is_ok(st)) return;
        committed_tokens_.clear();
        mtp_.reset_anchor();
        mtp_.reset_pld();
        pld_.reset();
        last_anchor_slot_ = 0u;
        ok = true;
    });
    return ok;
}

bool LiveEngineBackend::prefill_tokens(const uint32_t* tokens,
                                       uint32_t count,
                                       PrefillBackendStats* out,
                                       std::string* err) {
    if (count == 0u) {
        if (out) *out = PrefillBackendStats{};
        return true;
    }

    bool ok = false;
    run_on_engine_thread([&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t final_anchor = 0u;
        if (sched_.seq_len() > 0u && count <= 32u) {
            // Fast-path short suffix extension (count <= 32): ensure KV capacity first,
            // then feed directly via M<=3 batched step_decode() (never M=4 when mtp_depth<=2!).
            const Q4Status cap_st = sched_.ensure_kv_capacity(sched_.seq_len() + count, err);
            if (!is_ok(cap_st)) return;
            const uint32_t max_m = std::min<uint32_t>(3u, 1u + rt_.mtp_depth);
            uint32_t pos = 0u;
            while (pos < count) {
                const uint32_t m = std::min<uint32_t>(max_m, count - pos);
                const bool is_last = (pos + m == count);
                runtime::DecodeStepOutput sout{};
                const Q4Status st = sched_.step_decode(&tokens[pos], m, &sout,
                                                       /*auto_commit_state=*/true, err,
                                                       /*copy_logits_to_host=*/is_last, /*feeding_prompt=*/true);
                if (!is_ok(st)) return;
                if (is_last) final_anchor = m - 1u;
                pos += m;
            }
        } else if (rt_.prefill_fast && count > 16u) {
            runtime::PrefillStats pstats{};
            const Q4Status st = sched_.prefill_tokens(tokens, count, &pstats, err);
            if (!is_ok(st)) return;
        } else {
            for (uint32_t i = 0u; i < count; ++i) {
                runtime::DecodeStepOutput sout{};
                const bool copy_host = (i + 1u == count);
                const Q4Status st = sched_.step_decode(&tokens[i], 1u, &sout, true, err, copy_host, true);
                if (!is_ok(st)) return;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();

        committed_tokens_.insert(committed_tokens_.end(), tokens, tokens + count);
        pld_.sync(committed_tokens_.data(), committed_tokens_.size());
        last_anchor_slot_ = final_anchor;
        mtp_.reset_anchor();

        if (out) {
            out->tokens_prefilled = count;
            out->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        ok = true;
    });
    return ok;
}

bool LiveEngineBackend::read_last_logits(float* out_logits, std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        // Always read directly from GPU VRAM lm_logits (prefill_tokens() does NOT
        // populate the MemType[5] mapped_last_logits() staging buffer, so reading
        // mapped_last_logits() after prefill would return stale/zero logits).
        std::vector<float> tmp;
        const Q4Status st = sched_.read_last_logits(last_anchor_slot_, &tmp, err);
        if (!is_ok(st)) return;
        if (tmp.size() < cap_.vocab_size) {
            if (err) *err = "read_last_logits returned truncated buffer";
            return;
        }
        std::memcpy(out_logits, tmp.data(), static_cast<size_t>(cap_.vocab_size) * sizeof(float));
        ok = true;
    });
    return ok;
}

bool LiveEngineBackend::step_greedy_mtp(uint32_t input_token,
                                        uint32_t max_tokens_hint,
                                        GreedyMtpStepResult* out,
                                        std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        SamplingParams guard{};
        guard.temperature        = 0.0f;
        guard.guard_eot_in_think = false;
        bool in_think = false;

        mtp_.auto_depth = rt_.auto_depth && rt_.mtp_depth == 3;
        mtp_.set_mtp_depth(rt_.mtp_depth);
        runtime::MtpStepResult mres{};
        const Q4Status st = mtp_.step_advanced_greedy(
            input_token,
            std::max(1u, max_tokens_hint),
            /*stop_on_turn_end=*/true,
            guard,
            &in_think,
            &mres,
            err);
        if (!is_ok(st)) return;

        committed_tokens_.push_back(input_token);
        const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(mres.emitted_tokens.size()), 4u);
        out->accepted_count  = n;
        out->accepted_drafts = (n > 0u) ? (n - 1u) : 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            out->tokens[i] = mres.emitted_tokens[i];
            if (i + 1u < n) {
                committed_tokens_.push_back(mres.emitted_tokens[i]);
            }
        }
        last_anchor_slot_ = (n > 0u) ? (n - 1u) : 0u;
        ok = true;
    });
    return ok;
}

bool LiveEngineBackend::step_decode_m1_logits(uint32_t input_token,
                                              float* out_logits,
                                              std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        runtime::DecodeStepOutput sout{};
        const Q4Status st = sched_.step_decode(&input_token, 1u, &sout, true, err,
                                               /*copy_logits_to_host=*/true);
        if (!is_ok(st)) return;

        committed_tokens_.push_back(input_token);
        last_anchor_slot_ = 0u;

        if (const float* mapped = sched_.mapped_last_logits(0u)) {
            std::memcpy(out_logits, mapped, static_cast<size_t>(cap_.vocab_size) * sizeof(float));
            ok = true;
            return;
        }
        std::vector<float> tmp;
        const Q4Status lst = sched_.read_last_logits(0u, &tmp, err);
        if (!is_ok(lst) || tmp.size() < cap_.vocab_size) return;
        std::memcpy(out_logits, tmp.data(), static_cast<size_t>(cap_.vocab_size) * sizeof(float));
        ok = true;
    });
    return ok;
}

bool LiveEngineBackend::step_stochastic_mtp(uint32_t input_token,
                                            const ResolvedSamplingParams& params,
                                            const SamplerStepContext& ctx,
                                            SamplerScratch& scratch,
                                            StochasticMtpStepResult* out,
                                            std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        const uint32_t vocab_size = cap_.vocab_size;
        const uint32_t pos_base   = sched_.seq_len();

        const bool compact = can_use_gpu_topk64(params.sampling) && !std::getenv("Q4_FORCE_FULL_LOGITS");
        if (compact) ++compact_rounds_; else ++full_rounds_;
        // Fall back cleanly to M=1 when MTP disabled or < 2 tokens of context headroom remain.
        if (!cap_.has_mtp || rt_.mtp_depth == 0u || pos_base + 2u > cap_.max_context_tokens) {
            runtime::DecodeStepOutput sout{};
            const Q4Status st = sched_.step_decode(&input_token, 1u, &sout, true, err,
                                                   !compact, false, compact);
            if (!is_ok(st)) return;
            committed_tokens_.push_back(input_token);
            last_anchor_slot_ = 0u;
            const float* mlogits = compact ? sout.lm_out[0].top64_logits : sched_.mapped_last_logits(0u);
            if (!mlogits) {
                if (err) *err = "M=1 logits not mapped";
                return;
            }
            SamplingParams sp = params.sampling;
            if (compact) { sp.compact_rows = sout.lm_out; sp.compact_count = 1; }
            sp.seq_pos         = ctx.seq_pos;
            sp.stream_id       = ctx.stream_id;
            sp.in_think        = ctx.in_think;
            sp.generated_ids   = ctx.generated_ids;
            sp.generated_count = ctx.generated_count;
            const uint32_t tok = sample_from_logits(mlogits, vocab_size, sp, scratch);
            out->accepted_count  = 1u;
            out->accepted_drafts = 0u;
            out->tokens[0]       = tok;
            out->in_think_after  = ctx.in_think;
            if (sampler_token_opens_think(tok, sp))  out->in_think_after = true;
            if (sampler_token_closes_think(tok, sp)) out->in_think_after = false;
            ok = true;
            return;
        }

        // Ensure KV page capacity covers [0 .. pos_base + 2) before MTP draft + M=2 verify.
        Q4Status cap_st = sched_.ensure_kv_capacity(pos_base + 2u, err);
        if (!is_ok(cap_st)) return;

        const auto round_start = std::chrono::steady_clock::now();
        // Lossless stochastic M=2 MTP: try zero-VRAM Core-0 Prompt-Lookup Decoding first.
        SamplingParams sp_draft = params.sampling;
        sp_draft.seq_pos         = ctx.seq_pos;
        sp_draft.stream_id       = ctx.stream_id;
        sp_draft.in_think        = ctx.in_think;
        sp_draft.generated_ids   = ctx.generated_ids;
        sp_draft.generated_count = ctx.generated_count;

        bool used_pld = false;
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u;
        float prob0 = 0.0f, prob1 = 0.0f;
        uint32_t eff_drafts = 1u;

        if (rt_.pld_enabled) {
            const auto& hist = sched_.token_history();
            pld_.sync(hist.data(), hist.size());
            const uint32_t pld_max = (rt_.mtp_depth >= 3u && pos_base + 4u <= cap_.max_context_tokens) ? 3u :
                (rt_.mtp_depth >= 2u && pos_base + 3u <= cap_.max_context_tokens) ? 2u : 1u;
            const runtime::PromptLookupResult pld_res = pld_.lookup(hist.data(), hist.size(), input_token, pld_max);
            if (pld_res.count >= 2u && pld_res.matched_n >= 4u && pld_max >= 2u) {
                d0 = pld_res.tokens[0];
                d1 = pld_res.tokens[1];
                eff_drafts = std::min(pld_max, pld_res.count);
                if (eff_drafts == 3u) d2 = pld_res.tokens[2];
                used_pld = true;
            } else if (pld_res.count >= 1u) {
                d0 = pld_res.tokens[0];
                eff_drafts = 1u;
                used_pld = true;
            }
        }

        auto& policy = depth_policy_;
        const bool adaptive = rt_.auto_depth && rt_.mtp_depth == 3;
        if (adaptive) policy.refresh(sched_);
        const auto limit = adaptive ? policy.choose(std::min(3u, cap_.max_context_tokens-pos_base-1),
            used_pld ? eff_drafts : 0u) : rt_.mtp_depth;
        if (adaptive && !policy.lookup) {
            used_pld = false;
            eff_drafts = 1;
        }
        eff_drafts = std::min(eff_drafts, limit);
        auto sample_draft_from_mapped = [&](const float* dlogits, const Q4LmHeadOut& lm, const SamplingParams& dp,
                                            float* out_q, float* confidence, unsigned slot,
                                            float prefix, float threshold) {
            const bool shortlist = sched_.draft_shortlist_k() && sched_.draft_shortlist_ids();
            return sample_and_build_processed_distribution(dlogits,
                compact ? lm.top64_ids : shortlist ? sched_.draft_shortlist_ids() : nullptr,
                compact ? 64u : shortlist ? sched_.draft_shortlist_k() : vocab_size, vocab_size, dp, scratch,
                out_q, confidence, prefix, threshold, scratch.proposals[slot]);
        };

        Q4Status st = Q4Status::OK;
        const auto draft_start = std::chrono::steady_clock::now();
        if (!used_pld) {
            // Stage 0 draft: d0
            Q4LmHeadOut draft_lm0{};
            st = sched_.run_mtp_draft_step(
                input_token, pos_base, &draft_lm0, err,
                /*draft_step_idx=*/0u, last_anchor_slot_, !compact, compact);
            if (!is_ok(st)) return;
            const float* dlogits0 = compact ? draft_lm0.top64_logits : sched_.mapped_last_logits(0u);
            if (!dlogits0) {
                if (err) *err = "MTP draft0 logits not mapped";
                return;
            }
            d0 = sample_draft_from_mapped(dlogits0, draft_lm0, sp_draft, scratch.spec_q.data(), &prob0, 0, 1.f, 0.f);

            // Stage 1 confidence gate for M=3 (d1)
            const bool allow_d1 = (limit >= 2u) &&
                                  (pos_base + 3u <= cap_.max_context_tokens) &&
                                  (rt_.mtp_p_min <= 0.0f || prob0 >= rt_.mtp_p_min);
            if (allow_d1) {
                st = sched_.ensure_kv_capacity(pos_base + 3u, err);
                if (!is_ok(st)) return;
                Q4LmHeadOut draft_lm1{};
                st = sched_.run_mtp_draft_step(
                    d0, pos_base + 1u, &draft_lm1, err,
                    /*draft_step_idx=*/1u, last_anchor_slot_, !compact, compact);
                if (!is_ok(st)) return;
                const float* dlogits1 = compact ? draft_lm1.top64_logits : sched_.mapped_last_logits(0u);
                if (!dlogits1) {
                    if (err) *err = "MTP draft1 logits not mapped";
                    return;
                }
                SamplingParams sp_d1 = sp_draft;
                if (sampler_token_opens_think(d0, sp_d1)) sp_d1.in_think = true;
                if (sampler_token_closes_think(d0, sp_d1)) sp_d1.in_think = false;
                sp_d1.seq_pos = ctx.seq_pos + 1u;
                sp_d1.extra_generated_ids[0] = d0;
                sp_d1.extra_generated_count  = 1u;
                d1 = sample_draft_from_mapped(dlogits1, draft_lm1, sp_d1, scratch.spec_q1.data(), &prob1, 1, prob0, rt_.mtp_joint_p_min);

                const float joint01 = prob0 * prob1;
                if (d1 != UINT32_MAX) {
                    eff_drafts = 2u;

                    // Stage 2 confidence gate for M=4 (d2)
                    const bool allow_d2 = (limit >= 3u) &&
                                          (pos_base + 4u <= cap_.max_context_tokens) &&
                                          (rt_.mtp_d2_joint_p_min <= 0.0f || joint01 >= rt_.mtp_d2_joint_p_min);
                    if (allow_d2) {
                        st = sched_.ensure_kv_capacity(pos_base + 4u, err);
                        if (!is_ok(st)) return;
                        Q4LmHeadOut draft_lm2{};
                        st = sched_.run_mtp_draft_step(
                            d1, pos_base + 2u, &draft_lm2, err,
                            /*draft_step_idx=*/2u, last_anchor_slot_, !compact, compact);
                        if (!is_ok(st)) return;
                        const float* dlogits2 = compact ? draft_lm2.top64_logits : sched_.mapped_last_logits(0u);
                        if (!dlogits2) {
                            if (err) *err = "MTP draft2 logits not mapped";
                            return;
                        }
                        SamplingParams sp_d2 = sp_d1;
                        if (sampler_token_opens_think(d1, sp_d2)) sp_d2.in_think = true;
                        if (sampler_token_closes_think(d1, sp_d2)) sp_d2.in_think = false;
                        sp_d2.seq_pos = ctx.seq_pos + 2u;
                        sp_d2.extra_generated_ids[0] = d0;
                        sp_d2.extra_generated_ids[1] = d1;
                        sp_d2.extra_generated_count  = 2u;
                        float prob2 = 0.0f;
                        d2 = sample_draft_from_mapped(dlogits2, draft_lm2, sp_d2, scratch.spec_q2.data(), &prob2, 2, joint01, rt_.mtp_d2_joint_p_min);
                        if (d2 != UINT32_MAX) eff_drafts = 3u;
                    }
                } else {
                    mtp_.record_mtp_d1_dropped();
                }
            } else if (rt_.mtp_depth >= 2u) {
                mtp_.record_mtp_d1_skipped();
            }
        }

        const auto verify_start = std::chrono::steady_clock::now();
        const double draft_ms = std::chrono::duration<double,std::milli>(verify_start-draft_start).count();
        if (!used_pld) stochastic_draft_ms_ += draft_ms;
        const uint32_t active_m = 1u + eff_drafts;
        if (!is_ok(sched_.ensure_kv_capacity(pos_base + active_m, err))) return;
        const uint32_t verify_toks[4] = {input_token, d0, d1, d2};
        runtime::DecodeStepOutput vout{};
        st = sched_.step_decode(verify_toks, active_m, &vout, /*auto_commit_state=*/false, err,
                                !compact, false, compact);
        if (!is_ok(st)) return;

        double rollback_ms = 0;
        auto rollback = [&](uint32_t n) {
            auto start = std::chrono::steady_clock::now();
            auto result = sched_.run_gdn_rollback(n, pos_base, err);
            rollback_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            return result;
        };
        const double verify_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-verify_start).count();
        SamplingParams sp0 = sp_draft;
        if (compact) { sp0.compact_rows = vout.lm_out; sp0.compact_count = active_m; }
        sp0.stream_id = ctx.stream_id + 1u;

        if (eff_drafts == 3u) {
            const float* vl0 = compact ? vout.lm_out[0].top64_logits : sched_.mapped_last_logits(0u);
            const float* vl1 = compact ? vout.lm_out[1].top64_logits : sched_.mapped_last_logits(1u);
            const float* vl2 = compact ? vout.lm_out[2].top64_logits : sched_.mapped_last_logits(2u);
            const float* vl3 = compact ? vout.lm_out[3].top64_logits : sched_.mapped_last_logits(3u);
            if (!vl0 || !vl1 || !vl2 || !vl3) {
                if (err) *err = "M=4 verify logits not mapped";
                return;
            }
            const SpeculativeVerify3Result v3 = used_pld
                ? speculative_verify_3draft_dirac(vl0, vl1, vl2, vl3, vocab_size, d0, d1, d2, sp0, scratch)
                : speculative_verify_3draft(
                vl0, vl1, vl2, vl3, vocab_size,
                scratch.spec_q.data(), scratch.spec_q1.data(), scratch.spec_q2.data(),
                d0, d1, d2, sp0, scratch);
            const bool full_acc = (v3.accepted_drafts == 3u);
            if (full_acc) {
                sched_.flip_state_buf_idx();
            } else {
                st = rollback(v3.accepted_count);
                if (!is_ok(st)) return;
            }
            sched_.commit_tokens(verify_toks, v3.accepted_count);
            for (uint32_t k = 0u; k < v3.accepted_count; ++k) {
                committed_tokens_.push_back(verify_toks[k]);
                out->tokens[k] = v3.tokens[k];
            }
            last_anchor_slot_    = v3.accepted_count - 1u;
            out->accepted_count  = v3.accepted_count;
            out->accepted_drafts = v3.accepted_drafts;
            out->in_think_after  = v3.in_think_after;
            if (adaptive) policy.observe(eff_drafts, out->accepted_count, std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-round_start).count(), used_pld, out->accepted_drafts, draft_ms, verify_ms, rollback_ms);
            mtp_.record_speculative_step(3u, v3.accepted_drafts, v3.accepted_count, full_acc, !full_acc, used_pld);
            ok = true;
            return;
        }

        if (eff_drafts == 2u) {
            const float* vl0 = compact ? vout.lm_out[0].top64_logits : sched_.mapped_last_logits(0u);
            const float* vl1 = compact ? vout.lm_out[1].top64_logits : sched_.mapped_last_logits(1u);
            const float* vl2 = compact ? vout.lm_out[2].top64_logits : sched_.mapped_last_logits(2u);
            if (!vl0 || !vl1 || !vl2) {
                if (err) *err = "M=3 verify logits not mapped";
                return;
            }
            const SpeculativeVerify2Result v2 = used_pld
                ? speculative_verify_2draft_dirac(vl0, vl1, vl2, vocab_size, d0, d1, sp0, scratch)
                : speculative_verify_2draft(vl0, vl1, vl2, vocab_size,
                                            scratch.spec_q.data(), scratch.spec_q1.data(),
                                            d0, d1, sp0, scratch);
            const bool full_acc = (v2.accepted_drafts == 2u);
            if (full_acc) {
                sched_.flip_state_buf_idx();
            } else {
                st = rollback(v2.accepted_count);
                if (!is_ok(st)) return;
            }
            sched_.commit_tokens(verify_toks, v2.accepted_count);
            for (uint32_t k = 0u; k < v2.accepted_count; ++k) {
                committed_tokens_.push_back(verify_toks[k]);
                out->tokens[k] = v2.tokens[k];
            }
            last_anchor_slot_    = v2.accepted_count - 1u;
            out->accepted_count  = v2.accepted_count;
            out->accepted_drafts = v2.accepted_drafts;
            out->in_think_after  = v2.in_think_after;
            if (adaptive) policy.observe(eff_drafts, out->accepted_count, std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-round_start).count(), used_pld, out->accepted_drafts, draft_ms, verify_ms, rollback_ms);
            mtp_.record_speculative_step(2u, v2.accepted_drafts, v2.accepted_count, full_acc, !full_acc, used_pld);
            ok = true;
            return;
        }

        // M=2 verify (1 draft: PLD Dirac or MTP d0)
        const float* vlogits0 = compact ? vout.lm_out[0].top64_logits : sched_.mapped_last_logits(0u);
        const float* vlogits1 = compact ? vout.lm_out[1].top64_logits : sched_.mapped_last_logits(1u);
        if (!vlogits0 || !vlogits1) {
            if (err) *err = "M=2 verify logits not mapped";
            return;
        }

        bool accepted = false;
        const uint32_t t0 = used_pld
            ? speculative_verify_1draft_dirac(vlogits0, vocab_size, d0, sp0, scratch, &accepted)
            : speculative_verify_1draft(vlogits0, vocab_size, scratch.spec_q.data(), d0, sp0, scratch, &accepted);

        bool in_think_after = ctx.in_think;
        if (sampler_token_opens_think(t0, sp0))  in_think_after = true;
        if (sampler_token_closes_think(t0, sp0)) in_think_after = false;

        if (accepted) {
            sched_.flip_state_buf_idx();
            sched_.commit_tokens(verify_toks, 2u);
            committed_tokens_.push_back(input_token);
            committed_tokens_.push_back(d0);
            last_anchor_slot_ = 1u;

            SamplingParams sp1 = sp0;
            sp1.seq_pos                = ctx.seq_pos + 1u;
            sp1.stream_id              = ctx.stream_id;
            sp1.in_think               = in_think_after;
            sp1.generated_ids          = ctx.generated_ids;
            sp1.generated_count        = ctx.generated_count;
            sp1.extra_generated_ids[0] = d0;
            sp1.extra_generated_count  = 1u;

            const uint32_t t1 = sample_from_logits(vlogits1, vocab_size, sp1, scratch);
            if (sampler_token_opens_think(t1, sp1))  in_think_after = true;
            if (sampler_token_closes_think(t1, sp1)) in_think_after = false;

            out->accepted_count  = 2u;
            out->accepted_drafts = 1u;
            out->tokens[0]       = d0;
            out->tokens[1]       = t1;
            out->in_think_after  = in_think_after;
            if (adaptive) policy.observe(eff_drafts, out->accepted_count, std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-round_start).count(), used_pld, out->accepted_drafts, draft_ms, verify_ms, rollback_ms);
            mtp_.record_speculative_step(1u, 1u, 2u, true, false, used_pld);
        } else {
            st = rollback(1u);
            if (!is_ok(st)) return;
            sched_.commit_tokens(verify_toks, 1u);
            committed_tokens_.push_back(input_token);
            last_anchor_slot_ = 0u;

            out->accepted_count  = 1u;
            out->accepted_drafts = 0u;
            out->tokens[0]       = t0;
            out->in_think_after  = in_think_after;
            if (adaptive) policy.observe(eff_drafts, out->accepted_count, std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-round_start).count(), used_pld, out->accepted_drafts, draft_ms, verify_ms, rollback_ms);
            mtp_.record_speculative_step(1u, 0u, 1u, false, true, used_pld);
        }
        ok = true;
    });
    return ok;
}

bool LiveEngineBackend::save_kvc_v2(const std::string& path, std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        io::KvcIoStats stats{};
        const Q4Status st = sched_.save_kvc_v2(path, &stats, err);
        ok = is_ok(st);
    });
    return ok;
}

bool LiveEngineBackend::load_kvc_v2(const std::string& path,
                                    KvcLoadResult* out,
                                    std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        io::KvcIoStats stats{};
        const Q4Status st = sched_.load_kvc_v2(path, &stats, err);
        if (!is_ok(st)) return;

        const auto& hist = sched_.token_history();
        committed_tokens_.assign(hist.begin(), hist.end());
        pld_.reset();
        pld_.sync(committed_tokens_.data(), committed_tokens_.size());
        last_anchor_slot_ = 0u;
        mtp_.reset_anchor();

        if (out) {
            out->restored_seq_len = stats.seq_len;
            out->elapsed_ms       = stats.elapsed_ms;
        }
        ok = true;
    });
    return ok;
}

bool LiveEngineBackend::load_ert_state(const std::string& path, uint32_t* out_warmed, std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        ok = is_ok(sched_.load_ert_state(path, out_warmed, err));
    });
    return ok;
}

bool LiveEngineBackend::save_ert_state(const std::string& path, std::string* err) {
    bool ok = false;
    run_on_engine_thread([&]() {
        ok = is_ok(sched_.save_ert_state(path, err));
    });
    return ok;
}

void LiveEngineBackend::begin_turn_telemetry() {
    compact_rounds_ = full_rounds_ = 0;
    stochastic_draft_ms_ = 0.0;
    depth_policy_.soften();
    mtp_.policy.soften();
    turn_start_mtp_ = mtp_.stats();
    turn_base_ = sched_.turn_counters();
    turn_start_tel_ = sched_.telemetry();
    last_tb_stats_  = {};
}

bool LiveEngineBackend::read_m1_head_input(std::span<float> out) {
    bool ok = false;
    run_on_engine_thread([&]() { ok = is_ok(sched_.read_m1_head_input(out, nullptr)); });
    return ok;
}

void LiveEngineBackend::on_turn_aborted() {
    // A client retry can reset the sequence before shutdown. Drain the
    // partial diagnostic shard without promoting from the failed turn.
    sched_.flush_committed_trace();
}

void LiveEngineBackend::on_turn_complete() {
    sched_.flush_committed_trace();
    if (tb_promo_max_ == 0u) return;
    const uint64_t turn_toks = mtp_.stats().total_emitted - turn_start_mtp_.total_emitted;
    const uint32_t scaled = std::min<uint32_t>(
        tb_promo_max_,
        std::max<uint32_t>(16u, static_cast<uint32_t>(turn_toks / 8ULL)));
    run_on_engine_thread([&]() {
        (void)sched_.run_turn_boundary_slab4p5_promo(scaled, &last_tb_stats_, nullptr);
    });
}

std::string LiveEngineBackend::format_turn_telemetry(double turn_wall_ms) const {
    const auto& ms = mtp_.stats();
    sched_.report_residency();
    std::fprintf(stderr, "[sampling] gpu_top64_rounds=%u full_logits_rounds=%u\n",
                 compact_rounds_, full_rounds_);
    if (rt_.auto_depth) {
        depth_policy_.report();
        mtp_.policy.report();
    }
    const auto& tl = sched_.telemetry();
    const uint64_t d_rounds  = ms.verify_steps    - turn_start_mtp_.verify_steps;
    const uint64_t d_emit    = ms.total_emitted   - turn_start_mtp_.total_emitted;
    const uint64_t d_m2      = ms.mtp_m2_rounds   - turn_start_mtp_.mtp_m2_rounds;
    const uint64_t d_m3      = ms.mtp_m3_rounds   - turn_start_mtp_.mtp_m3_rounds;
    const uint64_t d_m4      = ms.mtp_m4_rounds   - turn_start_mtp_.mtp_m4_rounds;
    const uint64_t d_pld_hit = ms.pld_hits        - turn_start_mtp_.pld_hits;
    const uint64_t d_pld_acc = ms.pld_accepted    - turn_start_mtp_.pld_accepted;
    const uint64_t d_disk    = tl.total_disk_misses - turn_start_tel_.total_disk_misses;
    const double mean_acc = (d_rounds > 0ULL)
        ? (static_cast<double>(d_emit) / static_cast<double>(d_rounds))
        : 1.0;
    const auto end = sched_.turn_counters();
    const auto hits = end.hits - turn_base_.hits;
    const auto total = hits + (end.misses - turn_base_.misses);
    const double hit_pct = d_rounds && total ? 100.0 * double(hits) / double(total) : 0.0;
    const double scale = d_rounds ? 1.0 / double(d_rounds) : 0.0;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "rounds=%llu acc=%.2f m2/3/4=%llu/%llu/%llu pld=%llu/%llu l2_l39_hit=%.1f%% avg_rnd=%.2fms (gpu=%.2f wait=%.2f draft=%.2f) elastic=%u tb_promo=%u+%u (%.1fms) disk_miss=%llu swap=%lluKiB wait_ms_per_token=%.4f",
                  static_cast<unsigned long long>(d_rounds),
                  mean_acc,
                  static_cast<unsigned long long>(d_m2),
                  static_cast<unsigned long long>(d_m3),
                  static_cast<unsigned long long>(d_m4),
                  static_cast<unsigned long long>(d_pld_hit),
                  static_cast<unsigned long long>(d_pld_acc),
                  hit_pct, turn_wall_ms * scale,
                  (end.gpu - turn_base_.gpu) * scale, (end.wait - turn_base_.wait) * scale,
                  (end.draft - turn_base_.draft + stochastic_draft_ms_) * scale, tl.elastic_vram_slots,
                  last_tb_stats_.nvme_promoted,
                  last_tb_stats_.ram_promoted,
                  last_tb_stats_.elapsed_ms,
                  static_cast<unsigned long long>(d_disk),
                  static_cast<unsigned long long>(runtime::DecodeScheduler::query_process_vm_swap_kib()),
                  d_emit ? (end.wait - turn_base_.wait) / d_emit : 0.0);
    return std::string(buf);
}

} // namespace qwen4
