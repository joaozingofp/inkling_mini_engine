#include "qwen4/server_settings.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>

namespace qwen4 {

namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool validate_sampling_preset(const SamplingPreset& p, std::string_view label, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = std::string(label) + ": " + msg;
        return false;
    };
    if (!std::isfinite(p.temperature) || p.temperature < 0.0f) {
        return fail("temperature must be finite and >= 0");
    }
    if (!std::isfinite(p.top_p) || p.top_p <= 0.0f || p.top_p > 1.0f) {
        return fail("top_p must be finite and in (0, 1]");
    }
    if (!std::isfinite(p.min_p) || p.min_p < 0.0f || p.min_p > 1.0f) {
        return fail("min_p must be finite and in [0, 1]");
    }
    if (!std::isfinite(p.presence_penalty) ||
        p.presence_penalty < -2.0f || p.presence_penalty > 2.0f) {
        return fail("presence_penalty must be finite and in [-2, 2]");
    }
    if (!std::isfinite(p.frequency_penalty) ||
        p.frequency_penalty < -2.0f || p.frequency_penalty > 2.0f) {
        return fail("frequency_penalty must be finite and in [-2, 2]");
    }
    if (!std::isfinite(p.repetition_penalty) ||
        p.repetition_penalty < 0.5f || p.repetition_penalty > 2.0f) {
        return fail("repetition_penalty must be finite and in [0.5, 2.0]");
    }
    return true;
}

void apply_preset_patch(SamplingPreset& dst, const SamplingPresetPatch& patch) {
    if (patch.temperature)        dst.temperature        = *patch.temperature;
    if (patch.top_p)              dst.top_p              = *patch.top_p;
    if (patch.top_k)              dst.top_k              = *patch.top_k;
    if (patch.min_p)              dst.min_p              = *patch.min_p;
    if (patch.presence_penalty)   dst.presence_penalty   = *patch.presence_penalty;
    if (patch.frequency_penalty)  dst.frequency_penalty  = *patch.frequency_penalty;
    if (patch.repetition_penalty) dst.repetition_penalty = *patch.repetition_penalty;
    if (patch.rep_last_n)         dst.rep_last_n         = *patch.rep_last_n;
}

} // namespace

const char* reasoning_effort_to_string(ReasoningEffort effort) noexcept {
    switch (effort) {
        case ReasoningEffort::OFF:   return "off";
        case ReasoningEffort::LOW:   return "low";
        case ReasoningEffort::HIGH:  return "high";
        case ReasoningEffort::XHIGH: return "xhigh";
    }
    return "high";
}

std::optional<ReasoningEffort> parse_reasoning_effort(std::string_view raw) noexcept {
    const std::string lower = to_lower_ascii(raw);
    if (lower == "off" || lower == "none") return ReasoningEffort::OFF;
    if (lower == "low")                    return ReasoningEffort::LOW;
    if (lower == "high")                   return ReasoningEffort::HIGH;
    if (lower == "xhigh")                  return ReasoningEffort::XHIGH;
    return std::nullopt;
}

bool is_safe_trace_path(std::string_view path) noexcept {
    if (path.empty()) return true;
    // Reject NUL bytes
    if (path.find('\0') != std::string_view::npos) return false;
    // Reject any ".." path component (separated by '/' or '\\')
    size_t i = 0;
    while (i < path.size()) {
        size_t j = i;
        while (j < path.size() && path[j] != '/' && path[j] != '\\') {
            ++j;
        }
        const std::string_view comp = path.substr(i, j - i);
        if (comp == "..") return false;
        i = j + 1;
    }
    return true;
}

SettingsPatchStatus apply_settings_patch(ServerRuntimeSettings& cur,
                                         const SettingsPatch& patch,
                                         bool engine_busy,
                                         std::string* err) {
    if (engine_busy && patch.has_engine_runtime_patch()) {
        if (err) *err = "engine_runtime settings cannot be modified while engine is busy";
        return SettingsPatchStatus::BUSY;
    }

    // Work on a full staging copy so validation is 100% atomic.
    ServerRuntimeSettings next = cur;

    // 1. GenerationDefaults
    if (patch.enable_thinking.has_value()) {
        next.generation.enable_thinking = *patch.enable_thinking;
    }

    std::optional<ReasoningEffort> parsed_effort = patch.reasoning_effort;
    if (patch.reasoning_effort_str.has_value()) {
        auto e = parse_reasoning_effort(*patch.reasoning_effort_str);
        if (!e.has_value()) {
            if (err) *err = "invalid reasoning_effort: '" + *patch.reasoning_effort_str + "'";
            return SettingsPatchStatus::INVALID_ARGUMENT;
        }
        parsed_effort = *e;
    }
    if (parsed_effort.has_value()) {
        next.generation.reasoning_effort = *parsed_effort;
    }

    // enable_thinking == false forces reasoning_effort = OFF
    if (!next.generation.enable_thinking) {
        next.generation.reasoning_effort = ReasoningEffort::OFF;
    } else if (patch.enable_thinking.has_value() && *patch.enable_thinking &&
               !parsed_effort.has_value() &&
               next.generation.reasoning_effort == ReasoningEffort::OFF) {
        // Re-enabling thinking without specifying an effort restores HIGH.
        next.generation.reasoning_effort = ReasoningEffort::HIGH;
    }

    if (patch.preserve_thinking.has_value()) {
        next.generation.preserve_thinking = *patch.preserve_thinking;
    }
    if (patch.guard_eot_in_think.has_value()) {
        next.generation.guard_eot_in_think = *patch.guard_eot_in_think;
    }
    if (patch.default_max_tokens.has_value()) {
        if (*patch.default_max_tokens == 0u ||
            *patch.default_max_tokens > next.capabilities.max_context_tokens) {
            if (err) *err = "default_max_tokens must be in [1, max_context_tokens]";
            return SettingsPatchStatus::INVALID_ARGUMENT;
        }
        next.generation.default_max_tokens = *patch.default_max_tokens;
    }

    apply_preset_patch(next.generation.thinking_sampling, patch.thinking_sampling);
    apply_preset_patch(next.generation.non_thinking_sampling, patch.non_thinking_sampling);

    if (!validate_sampling_preset(next.generation.thinking_sampling, "thinking_sampling", err)) {
        return SettingsPatchStatus::INVALID_ARGUMENT;
    }
    if (!validate_sampling_preset(next.generation.non_thinking_sampling, "non_thinking_sampling", err)) {
        return SettingsPatchStatus::INVALID_ARGUMENT;
    }

    // 2. EngineRuntimeSettings
    if (patch.mtp_depth.has_value()) {
        const uint32_t max_d = next.capabilities.has_mtp ? next.capabilities.max_mtp_depth : 0u;
        if (*patch.mtp_depth > max_d) {
            if (err) *err = "mtp_depth exceeds max_mtp_depth";
            return SettingsPatchStatus::INVALID_ARGUMENT;
        }
        next.engine_runtime.auto_depth = false;
        next.engine_runtime.mtp_depth = *patch.mtp_depth;
    }
    auto check_prob01 = [&](const std::optional<float>& v, float& dst, const char* name) -> bool {
        if (!v.has_value()) return true;
        if (!std::isfinite(*v) || *v < 0.0f || *v > 1.0f) {
            if (err) *err = std::string(name) + " must be finite and in [0.0, 1.0]";
            return false;
        }
        dst = *v;
        return true;
    };
    if (!check_prob01(patch.mtp_p_min, next.engine_runtime.mtp_p_min, "mtp_p_min") ||
        !check_prob01(patch.mtp_joint_p_min, next.engine_runtime.mtp_joint_p_min, "mtp_joint_p_min") ||
        !check_prob01(patch.mtp_d2_joint_p_min, next.engine_runtime.mtp_d2_joint_p_min, "mtp_d2_joint_p_min")) {
        return SettingsPatchStatus::INVALID_ARGUMENT;
    }
    if (patch.pld_enabled.has_value()) {
        next.engine_runtime.pld_enabled = *patch.pld_enabled;
    }
    if (patch.draft_shortlist.has_value()) {
        if (*patch.draft_shortlist > next.capabilities.vocab_size) {
            if (err) *err = "draft_shortlist exceeds vocab_size";
            return SettingsPatchStatus::INVALID_ARGUMENT;
        }
        next.engine_runtime.draft_shortlist = *patch.draft_shortlist;
    }
    if (patch.enable_headless_lfu.has_value()) {
        next.engine_runtime.enable_headless_lfu = *patch.enable_headless_lfu;
    }
    if (patch.prefill_fast.has_value()) {
        next.engine_runtime.prefill_fast = *patch.prefill_fast;
    }
    if (patch.resskip_enabled.has_value()) {
        if (*patch.resskip_enabled && !next.capabilities.supports_resskip) {
            if (err) *err = "resskip is not supported by this engine";
            return SettingsPatchStatus::INVALID_ARGUMENT;
        }
        next.engine_runtime.resskip_enabled = *patch.resskip_enabled;
    }
    if (patch.resskip_thresh.has_value()) {
        const float t = *patch.resskip_thresh;
        if (!std::isfinite(t) || t < 0.0f || t > 0.25f) {
            if (err) *err = "resskip_thresh must be finite and in [0.0, 0.25]";
            return SettingsPatchStatus::INVALID_ARGUMENT;
        }
        next.engine_runtime.resskip_thresh = t;
    }
    if (patch.kvc_auto_checkpoint.has_value()) {
        next.engine_runtime.kvc_auto_checkpoint = *patch.kvc_auto_checkpoint;
    }
    if (patch.kvc_min_prefix_tokens.has_value()) {
        next.engine_runtime.kvc_min_prefix_tokens = *patch.kvc_min_prefix_tokens;
    }
    if (patch.kvc_checkpoint_interval_tokens.has_value()) {
        next.engine_runtime.kvc_checkpoint_interval_tokens = *patch.kvc_checkpoint_interval_tokens;
    }
    if (patch.kvc_checkpoint_interval_sec.has_value()) {
        next.engine_runtime.kvc_checkpoint_interval_sec = *patch.kvc_checkpoint_interval_sec;
    }
    if (patch.record_routing_trace.has_value()) {
        next.engine_runtime.record_routing_trace = *patch.record_routing_trace;
    }
    if (patch.trace_out_path.has_value()) {
        if (!is_safe_trace_path(*patch.trace_out_path)) {
            if (err) *err = "trace_out_path contains disallowed '..' traversal";
            return SettingsPatchStatus::INVALID_ARGUMENT;
        }
        next.engine_runtime.trace_out_path = *patch.trace_out_path;
    }

    // Atomic commit.
    cur = std::move(next);
    return SettingsPatchStatus::OK;
}

ResolvedSamplingParams resolve_request_params(const ServerRuntimeSettings& settings,
                                              const RequestOverrides& req,
                                              uint32_t prompt_tokens) {
    ResolvedSamplingParams out{};

    // 1. Resolve thinking_on & reasoning_effort
    bool enable_thinking = req.enable_thinking.value_or(settings.generation.enable_thinking);
    ReasoningEffort effort = settings.generation.reasoning_effort;

    if (req.reasoning_effort_str.has_value()) {
        if (auto parsed = parse_reasoning_effort(*req.reasoning_effort_str)) {
            effort = *parsed;
        }
    } else if (req.reasoning_effort.has_value()) {
        effort = *req.reasoning_effort;
    }

    if (!enable_thinking) {
        effort = ReasoningEffort::OFF;
    } else if (effort == ReasoningEffort::OFF) {
        enable_thinking = false;
    }

    out.thinking_on       = enable_thinking && (effort != ReasoningEffort::OFF);
    out.reasoning_effort  = out.thinking_on ? effort : ReasoningEffort::OFF;
    out.preserve_thinking = req.preserve_thinking.value_or(settings.generation.preserve_thinking);

    // 2. Select base preset (thinking vs non-thinking) from live server settings
    const SamplingPreset& base = out.thinking_on
        ? settings.generation.thinking_sampling
        : settings.generation.non_thinking_sampling;

    SamplingParams sp{};
    sp.temperature        = req.temperature.value_or(base.temperature);
    sp.top_p              = req.top_p.value_or(base.top_p);
    sp.top_k              = req.top_k.value_or(base.top_k);
    sp.min_p              = req.min_p.value_or(base.min_p);
    sp.presence_penalty   = req.presence_penalty.value_or(base.presence_penalty);
    sp.frequency_penalty  = req.frequency_penalty.value_or(base.frequency_penalty);
    sp.repetition_penalty = req.repetition_penalty.value_or(base.repetition_penalty);
    sp.seed               = req.seed.value_or(kSamplerDefaultSeed);
    sp.guard_eot_in_think = req.guard_eot_in_think.value_or(settings.generation.guard_eot_in_think);
    sp.in_think           = out.thinking_on;
    sp.eot_token_id       = settings.capabilities.eos_token_id;

    out.sampling   = sp;
    out.rep_last_n = req.rep_last_n.value_or(base.rep_last_n);

    // 3. Clamp max_tokens to [0, max_context_tokens - prompt_tokens]
    const uint32_t requested_max = req.max_tokens.value_or(settings.generation.default_max_tokens);
    const uint32_t remaining = (prompt_tokens < settings.capabilities.max_context_tokens)
        ? (settings.capabilities.max_context_tokens - prompt_tokens)
        : 0u;
    out.max_tokens = std::min(requested_max, remaining);

    // 4. Greedy MTP zero-logit-DMA fastpath eligibility:
    //    - greedy (temperature <= 0)
    //    - no active penalties (presence == 0, frequency == 0, repetition == 1)
    //    - no EOT-in-think masking needed while thinking is active
    //    - MTP enabled in capabilities & runtime settings
    const bool greedy = (sp.temperature <= 0.0f);
    const bool no_penalties = (sp.presence_penalty == 0.0f) &&
                              (sp.frequency_penalty == 0.0f) &&
                              (sp.repetition_penalty == 1.0f);
    const bool no_eot_mask_conflict = !(sp.guard_eot_in_think && out.thinking_on);
    const bool mtp_active = settings.capabilities.has_mtp &&
                            (settings.engine_runtime.mtp_depth > 0u);

    out.eligible_greedy_mtp_fastpath = greedy && no_penalties && no_eot_mask_conflict && mtp_active;
    return out;
}

} // namespace qwen4
