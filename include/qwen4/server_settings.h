#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/sampler.h"

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 1: Harness-Mutable Server Settings & 3-Level Resolution
// ============================================================================

enum class ReasoningEffort : uint8_t {
    OFF   = 0,
    LOW   = 1,
    HIGH  = 2,
    XHIGH = 3,
};

const char* reasoning_effort_to_string(ReasoningEffort effort) noexcept;
std::optional<ReasoningEffort> parse_reasoning_effort(std::string_view raw) noexcept;

// Read-only hardware & model capabilities (populated at startup).
struct EngineCapabilities {
    std::string model_id          = "Qwen4-35B-A3B";
    std::string model_alias       = "qwen4";
    std::string profile_name      = "default";
    uint32_t    vocab_size        = kVocabSize;
    uint32_t    max_context_tokens = 262144u;
    uint32_t    eos_token_id      = kEosTokenId;
    bool        has_mtp           = true;
    uint32_t    max_mtp_depth     = 3u;
    bool        dedicated_sdma    = false;
    bool        supports_resskip  = true;
    std::string kvc_dir;
    std::array<uint8_t, 32> model_sha256{};
    std::array<uint8_t, 32> engram_sha256{};
    std::array<uint8_t, 32> adapter_sha256{};
};

struct SamplingPreset {
    float    temperature        = 1.0f;
    float    top_p              = 0.95f;
    uint32_t top_k              = 20u;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    uint32_t rep_last_n         = 0u;
};

struct SamplingPresetPatch {
    std::optional<float>    temperature;
    std::optional<float>    top_p;
    std::optional<uint32_t> top_k;
    std::optional<float>    min_p;
    std::optional<float>    presence_penalty;
    std::optional<float>    frequency_penalty;
    std::optional<float>    repetition_penalty;
    std::optional<uint32_t> rep_last_n;

    bool empty() const noexcept {
        return !temperature && !top_p && !top_k && !min_p &&
               !presence_penalty && !frequency_penalty &&
               !repetition_penalty && !rep_last_n;
    }
};

// Mutable anytime for subsequent requests.
struct GenerationDefaults {
    bool            enable_thinking    = true;
    ReasoningEffort reasoning_effort   = ReasoningEffort::HIGH;
    bool            preserve_thinking  = true;
    bool            guard_eot_in_think = true;
    uint32_t        default_max_tokens = 65536u;

    SamplingPreset thinking_sampling{
        1.0f,   // temperature
        0.95f,  // top_p
        20u,    // top_k
        0.0f,   // min_p
        0.0f,   // presence_penalty
        0.0f,   // frequency_penalty
        1.0f,   // repetition_penalty
        0u      // rep_last_n
    };

    SamplingPreset non_thinking_sampling{
        0.7f,   // temperature
        0.80f,  // top_p
        20u,    // top_k
        0.0f,   // min_p
        1.5f,   // presence_penalty
        0.0f,   // frequency_penalty
        1.0f,   // repetition_penalty
        0u      // rep_last_n
    };
};

// Mutable only when engine_busy == false (returns BUSY -> HTTP 429 if active).
struct EngineRuntimeSettings {
    bool auto_depth = false;
    uint32_t    mtp_depth                      = kMtpDepthDefault;
    float       mtp_p_min                      = 0.80f;
    float       mtp_joint_p_min                = 0.60f;
    float       mtp_d2_joint_p_min             = 0.55f;
    bool        pld_enabled                    = true;
    uint32_t    draft_shortlist                = 49152u;
    bool        enable_headless_lfu            = true;
    bool        prefill_fast                   = true;
    bool        resskip_enabled                = false;
    float       resskip_thresh                 = 0.0f;
    bool        kvc_auto_checkpoint            = true;
    uint32_t    kvc_min_prefix_tokens          = 4096u;
    uint32_t    kvc_checkpoint_interval_tokens = 4096u;
    uint32_t    kvc_checkpoint_interval_sec    = 60u;
    bool        record_routing_trace           = false;
    std::string trace_out_path;
};

struct ServerRuntimeSettings {
    EngineCapabilities    capabilities;
    GenerationDefaults    generation;
    EngineRuntimeSettings engine_runtime;

    // Saved startup CLI / model-card baseline for reset_to_startup().
    GenerationDefaults    startup_generation;
    EngineRuntimeSettings startup_engine_runtime;

    ServerRuntimeSettings() = default;

    void snapshot_startup_baseline() {
        startup_generation     = generation;
        startup_engine_runtime = engine_runtime;
    }

    void reset_to_startup() {
        generation     = startup_generation;
        engine_runtime = startup_engine_runtime;
    }
};

struct SettingsPatch {
    // GenerationDefaults fields
    std::optional<bool>            enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<std::string>     reasoning_effort_str;
    std::optional<bool>            preserve_thinking;
    std::optional<bool>            guard_eot_in_think;
    std::optional<uint32_t>        default_max_tokens;
    SamplingPresetPatch            thinking_sampling;
    SamplingPresetPatch            non_thinking_sampling;

    // EngineRuntimeSettings fields (require !engine_busy)
    std::optional<uint32_t>    mtp_depth;
    std::optional<float>       mtp_p_min;
    std::optional<float>       mtp_joint_p_min;
    std::optional<float>       mtp_d2_joint_p_min;
    std::optional<bool>        pld_enabled;
    std::optional<uint32_t>    draft_shortlist;
    std::optional<bool>        enable_headless_lfu;
    std::optional<bool>        prefill_fast;
    std::optional<bool>        resskip_enabled;
    std::optional<float>       resskip_thresh;
    std::optional<bool>        kvc_auto_checkpoint;
    std::optional<uint32_t>    kvc_min_prefix_tokens;
    std::optional<uint32_t>    kvc_checkpoint_interval_tokens;
    std::optional<uint32_t>    kvc_checkpoint_interval_sec;
    std::optional<bool>        record_routing_trace;
    std::optional<std::string> trace_out_path;

    bool has_engine_runtime_patch() const noexcept {
        return mtp_depth.has_value() ||
               mtp_p_min.has_value() ||
               mtp_joint_p_min.has_value() ||
               mtp_d2_joint_p_min.has_value() ||
               pld_enabled.has_value() ||
               draft_shortlist.has_value() ||
               enable_headless_lfu.has_value() ||
               prefill_fast.has_value() ||
               resskip_enabled.has_value() ||
               resskip_thresh.has_value() ||
               kvc_auto_checkpoint.has_value() ||
               kvc_min_prefix_tokens.has_value() ||
               kvc_checkpoint_interval_tokens.has_value() ||
               kvc_checkpoint_interval_sec.has_value() ||
               record_routing_trace.has_value() ||
               trace_out_path.has_value();
    }
};

enum class SettingsPatchStatus : uint8_t {
    OK               = 0,
    INVALID_ARGUMENT = 1,
    BUSY             = 2, // HTTP 429
};

// Validates all bounds atomically before mutating `cur`.
// Invalid patches or BUSY leave `cur` completely untouched.
SettingsPatchStatus apply_settings_patch(ServerRuntimeSettings& cur,
                                         const SettingsPatch& patch,
                                         bool engine_busy,
                                         std::string* err = nullptr);

// Per-request overrides (highest precedence in 3-level resolution).
struct RequestOverrides {
    std::optional<bool>            enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<std::string>     reasoning_effort_str;
    std::optional<bool>            preserve_thinking;
    std::optional<bool>            guard_eot_in_think;
    std::optional<uint32_t>        max_tokens;
    std::optional<float>           temperature;
    std::optional<float>           top_p;
    std::optional<uint32_t>        top_k;
    std::optional<float>           min_p;
    std::optional<float>           presence_penalty;
    std::optional<float>           frequency_penalty;
    std::optional<float>           repetition_penalty;
    std::optional<uint32_t>        rep_last_n;
    std::optional<uint64_t>        seed;
};

struct ResolvedSamplingParams {
    SamplingParams  sampling;
    uint32_t        rep_last_n                   = 0u;
    bool            thinking_on                  = true;
    ReasoningEffort reasoning_effort             = ReasoningEffort::HIGH;
    bool            preserve_thinking            = true;
    uint32_t        max_tokens                   = 0u;
    bool            eligible_greedy_mtp_fastpath = false;
};

// 3-level resolution: per-request > live server setting > startup/model-card default.
// Clamps max_tokens to min(resolved_max_tokens, max_context_tokens - prompt_tokens).
ResolvedSamplingParams resolve_request_params(const ServerRuntimeSettings& settings,
                                              const RequestOverrides& req_overrides,
                                              uint32_t prompt_tokens);

// Path-traversal check helper (rejects `..` path components).
bool is_safe_trace_path(std::string_view path) noexcept;

} // namespace qwen4
