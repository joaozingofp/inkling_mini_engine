#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "qwen4/engine_backend.h"
#include "qwen4/prompt_lookup.h"
#include "qwen4/sampler.h"
#include "runtime/decode_scheduler.h"
#include "runtime/mtp_orchestrator.h"

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 3: Live RX 7600 Vulkan Engine Backend
// Wraps DecodeScheduler + MtpOrchestrator behind IEngineBackend with 0 B extra
// VRAM (reuses MemType[5] HOST_CACHED staging for logit readback).
// ============================================================================

class LiveEngineBackend final : public IEngineBackend {
public:
    bool device_lost() const noexcept override { return sched_.device_lost(); }
    runtime::DecodeScheduler::TurnCounters turn_base_{};
    LiveEngineBackend() = default;
    ~LiveEngineBackend() override;

    LiveEngineBackend(const LiveEngineBackend&) = delete;
    LiveEngineBackend& operator=(const LiveEngineBackend&) = delete;

    bool init(const runtime::DecodeSchedulerInitParams& init_params,
              const std::string& model_id,
              const std::string& model_alias,
              const std::string& profile_name,
              const std::string& kvc_dir,
              uint32_t initial_mtp_depth,
              std::string* err = nullptr);

    void shutdown() noexcept;

    const EngineCapabilities& capabilities() const noexcept override { return cap_; }
    const EngineRuntimeSettings& runtime_settings() const noexcept override { return rt_; }
    bool apply_runtime_settings(const EngineRuntimeSettings& settings,
                                std::string* err = nullptr) override;

    uint32_t seq_len() const noexcept override { return static_cast<uint32_t>(committed_tokens_.size()); }
    std::span<const uint32_t> committed_tokens() const noexcept override { return committed_tokens_; }
    bool reset_sequence(std::string* err = nullptr) override;

    bool prefill_tokens(const uint32_t* tokens,
                        uint32_t count,
                        PrefillBackendStats* out = nullptr,
                        std::string* err = nullptr) override;

    bool read_last_logits(float* out_logits,
                          std::string* err = nullptr) override;

    bool step_greedy_mtp(uint32_t input_token,
                         uint32_t max_tokens_hint,
                         GreedyMtpStepResult* out,
                         std::string* err = nullptr) override;

    bool step_decode_m1_logits(uint32_t input_token,
                               float* out_logits,
                               std::string* err = nullptr) override;

    bool step_stochastic_mtp(uint32_t input_token,
                             const ResolvedSamplingParams& params,
                             const SamplerStepContext& ctx,
                             SamplerScratch& scratch,
                             StochasticMtpStepResult* out,
                             std::string* err = nullptr) override;

    bool save_kvc_v2(const std::string& path,
                     std::string* err = nullptr) override;
    bool load_kvc_v2(const std::string& path,
                     KvcLoadResult* out = nullptr,
                     std::string* err = nullptr) override;

    bool load_ert_state(const std::string& path, uint32_t* out_warmed = nullptr, std::string* err = nullptr);
    bool save_ert_state(const std::string& path, std::string* err = nullptr);

    void set_turn_boundary_nvme_promo(uint32_t max_promos) noexcept { tb_promo_max_ = max_promos; }

    void begin_turn_telemetry() override;
    void on_turn_complete() override;
    bool read_m1_head_input(std::span<float> out) override;
    void on_turn_aborted() override;
    std::string format_turn_telemetry(double turn_wall_ms) const override;

    const runtime::DecodeScheduler& scheduler() const noexcept { return sched_; }
    const runtime::MtpStats& mtp_stats() const noexcept { return mtp_.stats(); }

private:
    // Executes `fn` synchronously on the dedicated engine_thread_ so that
    // io_uring (IORING_SETUP_SINGLE_ISSUER) and Vulkan calls always run on
    // the exact thread that initialized DecodeScheduler.
    void run_on_engine_thread(std::function<void()> fn);
    void engine_thread_loop();

    runtime::DecodeScheduler sched_;
    runtime::MtpOrchestrator mtp_;
    runtime::PromptLookup    pld_;
    EngineCapabilities       cap_{};
    DepthPolicy depth_policy_{};
    EngineRuntimeSettings    rt_{};
    std::vector<uint32_t>    committed_tokens_;
    uint32_t                 last_anchor_slot_ = 0u;
    bool                     initialized_      = false;
    unsigned compact_rounds_ = 0, full_rounds_ = 0;
    double stochastic_draft_ms_ = 0.0;
    runtime::MtpStats             turn_start_mtp_{};
    Q4DecodeTelemetry             turn_start_tel_{};
    uint32_t                      tb_promo_max_  = 0u;
    runtime::TurnBoundaryPromoStats last_tb_stats_{};

    std::thread              engine_thread_;
    std::mutex               task_mu_;
    std::condition_variable  task_cv_;
    std::condition_variable  done_cv_;
    std::function<void()>    pending_task_;
    bool                     task_done_        = false;
    bool                     thread_stop_      = false;
};

} // namespace qwen4
