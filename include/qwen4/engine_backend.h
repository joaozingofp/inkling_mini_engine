#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "qwen4/sampler.h"
#include "qwen4/server_settings.h"

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 1: Pure Virtual IEngineBackend
// Decouples HTTP/Session/Scheduler layers (Slices 2 & 3) from Vulkan/GPU.
// ============================================================================

struct PrefillBackendStats {
    uint32_t tokens_prefilled = 0u;
    double   elapsed_ms       = 0.0;
};

struct GreedyMtpStepResult {
    uint32_t tokens[4]       = {0u, 0u, 0u, 0u};
    uint32_t accepted_count  = 0u; // 1..4
    uint32_t accepted_drafts = 0u; // 0..3
};

struct SamplerStepContext {
    uint32_t        seq_pos              = 0u;
    uint32_t        stream_id            = 0u;
    bool            in_think             = false;
    const uint32_t* generated_ids        = nullptr;
    uint32_t        generated_count      = 0u;
};

struct StochasticMtpStepResult {
    uint32_t tokens[4]       = {0u, 0u, 0u, 0u};
    uint32_t accepted_count  = 0u; // 1..4
    uint32_t accepted_drafts = 0u; // 0..3
    bool     in_think_after  = false;
};

struct KvcLoadResult {
    uint32_t restored_seq_len = 0u;
    double   elapsed_ms       = 0.0;
};

class IEngineBackend {
public:
    virtual bool device_lost() const noexcept { return false; }
    virtual ~IEngineBackend() = default;

    virtual const EngineCapabilities& capabilities() const noexcept = 0;
    virtual const EngineRuntimeSettings& runtime_settings() const noexcept = 0;
    virtual bool apply_runtime_settings(const EngineRuntimeSettings& settings,
                                        std::string* err = nullptr) = 0;

    virtual uint32_t seq_len() const noexcept = 0;
    virtual std::span<const uint32_t> committed_tokens() const noexcept = 0;
    virtual bool reset_sequence(std::string* err = nullptr) = 0;

    virtual bool prefill_tokens(const uint32_t* tokens,
                                uint32_t count,
                                PrefillBackendStats* out = nullptr,
                                std::string* err = nullptr) = 0;

    // Reads the logits from the last committed token (Case A exact-prefix reuse).
    virtual bool read_last_logits(float* out_logits,
                                  std::string* err = nullptr) = 0;

    // Zero-logit-DMA greedy MTP fast path.
    virtual bool step_greedy_mtp(uint32_t input_token,
                                 uint32_t max_tokens_hint,
                                 GreedyMtpStepResult* out,
                                 std::string* err = nullptr) = 0;

    // Standard M=1 decode returning full-vocab logits.
    virtual bool step_decode_m1_logits(uint32_t input_token,
                                       float* out_logits,
                                       std::string* err = nullptr) = 0;

    // Full-speed lossless stochastic MTP (M=2..4) directly in the backend.
    virtual bool step_stochastic_mtp(uint32_t input_token,
                                     const ResolvedSamplingParams& params,
                                     const SamplerStepContext& ctx,
                                     SamplerScratch& scratch,
                                     StochasticMtpStepResult* out,
                                     std::string* err = nullptr) = 0;

    virtual bool save_kvc_v2(const std::string& path,
                             std::string* err = nullptr) = 0;
    virtual bool load_kvc_v2(const std::string& path,
                             KvcLoadResult* out = nullptr,
                             std::string* err = nullptr) = 0;

    // Optional per-turn telemetry & quiescent turn-boundary hooks.
    virtual void begin_turn_telemetry() {}
    virtual void on_turn_complete() {}
    virtual bool read_m1_head_input(std::span<float>) { return false; }
    virtual void on_turn_aborted() {}
    virtual std::string format_turn_telemetry(double /*turn_wall_ms*/) const { return {}; }
};

} // namespace qwen4
