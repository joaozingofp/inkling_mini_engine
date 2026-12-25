#include "qwen4/server_settings.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace qwen4;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static bool approx(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps;
}

static void test_defaults_and_thinking_vs_non_thinking() {
    ServerRuntimeSettings s;
    s.snapshot_startup_baseline();

    // Thinking default
    {
        RequestOverrides req;
        auto res = resolve_request_params(s, req, 100u);
        CHECK(res.thinking_on == true);
        CHECK(res.reasoning_effort == ReasoningEffort::HIGH);
        CHECK(res.preserve_thinking == true);
        CHECK(approx(res.sampling.temperature, 1.0f));
        CHECK(approx(res.sampling.top_p, 0.95f));
        CHECK(res.sampling.top_k == 20u);
        CHECK(approx(res.sampling.min_p, 0.0f));
        CHECK(approx(res.sampling.presence_penalty, 0.0f));
        CHECK(approx(res.sampling.frequency_penalty, 0.0f));
        CHECK(approx(res.sampling.repetition_penalty, 1.0f));
        CHECK(res.rep_last_n == 0u);
        CHECK(res.max_tokens == 65536u);
    }

    // Non-thinking via enable_thinking = false
    {
        RequestOverrides req;
        req.enable_thinking = false;
        req.reasoning_effort = ReasoningEffort::XHIGH; // must be forced to OFF
        auto res = resolve_request_params(s, req, 100u);
        CHECK(res.thinking_on == false);
        CHECK(res.reasoning_effort == ReasoningEffort::OFF);
        CHECK(approx(res.sampling.temperature, 0.7f));
        CHECK(approx(res.sampling.top_p, 0.80f));
        CHECK(res.sampling.top_k == 20u);
        CHECK(approx(res.sampling.presence_penalty, 1.5f));
    }

    // Non-thinking via reasoning_effort_str = "none" -> "off"
    {
        auto parsed = parse_reasoning_effort("none");
        CHECK(parsed.has_value() && *parsed == ReasoningEffort::OFF);
        auto parsed_upper = parse_reasoning_effort("NONE");
        CHECK(parsed_upper.has_value() && *parsed_upper == ReasoningEffort::OFF);

        RequestOverrides req;
        req.reasoning_effort_str = "none";
        auto res = resolve_request_params(s, req, 100u);
        CHECK(res.thinking_on == false);
        CHECK(res.reasoning_effort == ReasoningEffort::OFF);
        CHECK(approx(res.sampling.temperature, 0.7f));
        CHECK(approx(res.sampling.presence_penalty, 1.5f));
    }
}

static void test_three_level_precedence_and_clamping() {
    ServerRuntimeSettings s;
    s.capabilities.max_context_tokens = 10000u;
    s.snapshot_startup_baseline();

    // Level 2: mutate live server setting
    SettingsPatch p;
    p.thinking_sampling.temperature = 0.85f;
    p.default_max_tokens = 8000u;
    std::string err;
    CHECK(apply_settings_patch(s, p, false, &err) == SettingsPatchStatus::OK);

    // Without request override -> picks live server setting (0.85)
    {
        RequestOverrides req;
        auto res = resolve_request_params(s, req, 3000u);
        CHECK(approx(res.sampling.temperature, 0.85f));
        // Clamped to max_context_tokens - prompt_tokens = 10000 - 3000 = 7000
        CHECK(res.max_tokens == 7000u);
    }

    // Level 3: per-request override beats live server setting
    {
        RequestOverrides req;
        req.temperature = 0.33f;
        req.max_tokens  = 500u;
        auto res = resolve_request_params(s, req, 3000u);
        CHECK(approx(res.sampling.temperature, 0.33f));
        CHECK(res.max_tokens == 500u);
    }

    // reset_to_startup() restores Level 1 baseline
    s.reset_to_startup();
    {
        RequestOverrides req;
        auto res = resolve_request_params(s, req, 100u);
        CHECK(approx(res.sampling.temperature, 1.0f));
        CHECK(res.max_tokens == 9900u);
    }
}

static void test_atomic_invalid_patch_and_busy_rejection() {
    ServerRuntimeSettings s;
    s.capabilities.max_mtp_depth = 3u;
    s.snapshot_startup_baseline();

    // Atomic rejection: valid temperature + invalid top_p -> neither applied
    {
        SettingsPatch bad;
        bad.thinking_sampling.temperature = 0.42f;
        bad.thinking_sampling.top_p       = 0.0f; // invalid (must be > 0)
        std::string err;
        CHECK(apply_settings_patch(s, bad, false, &err) == SettingsPatchStatus::INVALID_ARGUMENT);
        CHECK(approx(s.generation.thinking_sampling.temperature, 1.0f));
        CHECK(approx(s.generation.thinking_sampling.top_p, 0.95f));
    }

    // Invalid path traversal in trace_out_path
    {
        SettingsPatch bad;
        bad.trace_out_path = "/tmp/../etc/passwd";
        std::string err;
        CHECK(apply_settings_patch(s, bad, false, &err) == SettingsPatchStatus::INVALID_ARGUMENT);
        CHECK(s.engine_runtime.trace_out_path.empty());
    }

    // Invalid mtp_depth > max_mtp_depth
    {
        SettingsPatch bad;
        bad.mtp_depth = 4u;
        std::string err;
        CHECK(apply_settings_patch(s, bad, false, &err) == SettingsPatchStatus::INVALID_ARGUMENT);
        CHECK(s.engine_runtime.mtp_depth == kMtpDepthDefault);
    }

    // Invalid resskip_thresh > 0.25
    {
        SettingsPatch bad;
        bad.resskip_thresh = 0.30f;
        std::string err;
        CHECK(apply_settings_patch(s, bad, false, &err) == SettingsPatchStatus::INVALID_ARGUMENT);
        CHECK(approx(s.engine_runtime.resskip_thresh, 0.0f));
    }

    // BUSY rejection on engine_runtime patch (HTTP 429)
    {
        SettingsPatch rt;
        rt.enable_thinking = false; // generation patch
        rt.mtp_depth       = 1u;    // engine_runtime patch
        std::string err;
        CHECK(apply_settings_patch(s, rt, /*engine_busy=*/true, &err) == SettingsPatchStatus::BUSY);
        // Must leave BOTH untouched!
        CHECK(s.generation.enable_thinking == true);
        CHECK(s.engine_runtime.mtp_depth == kMtpDepthDefault);
    }

    // Generation-only patch succeeds even when engine_busy == true
    {
        SettingsPatch gen_only;
        gen_only.enable_thinking = false;
        std::string err;
        CHECK(apply_settings_patch(s, gen_only, /*engine_busy=*/true, &err) == SettingsPatchStatus::OK);
        CHECK(s.generation.enable_thinking == false);
        CHECK(s.generation.reasoning_effort == ReasoningEffort::OFF);
    }
}

static void test_greedy_mtp_fastpath_truth_table() {
    ServerRuntimeSettings s;
    s.capabilities.has_mtp = true;
    s.engine_runtime.mtp_depth = 2u;

    // 1. Greedy + no penalties + non-thinking -> ELIGIBLE
    {
        RequestOverrides req;
        req.enable_thinking  = false;
        req.temperature      = 0.0f;
        req.presence_penalty = 0.0f;
        auto res = resolve_request_params(s, req, 16u);
        CHECK(res.eligible_greedy_mtp_fastpath == true);
    }

    // 2. Greedy + non-thinking + active presence_penalty -> NOT eligible
    {
        RequestOverrides req;
        req.enable_thinking  = false;
        req.temperature      = 0.0f;
        req.presence_penalty = 1.5f;
        auto res = resolve_request_params(s, req, 16u);
        CHECK(res.eligible_greedy_mtp_fastpath == false);
    }

    // 3. Stochastic (temperature > 0) -> NOT eligible
    {
        RequestOverrides req;
        req.enable_thinking  = false;
        req.temperature      = 0.7f;
        req.presence_penalty = 0.0f;
        auto res = resolve_request_params(s, req, 16u);
        CHECK(res.eligible_greedy_mtp_fastpath == false);
    }

    // 4. Greedy + thinking + guard_eot_in_think=true -> NOT eligible
    {
        RequestOverrides req;
        req.enable_thinking    = true;
        req.temperature        = 0.0f;
        req.guard_eot_in_think = true;
        auto res = resolve_request_params(s, req, 16u);
        CHECK(res.eligible_greedy_mtp_fastpath == false);
    }

    // 5. Greedy + thinking + guard_eot_in_think=false -> ELIGIBLE
    {
        RequestOverrides req;
        req.enable_thinking    = true;
        req.temperature        = 0.0f;
        req.guard_eot_in_think = false;
        auto res = resolve_request_params(s, req, 16u);
        CHECK(res.eligible_greedy_mtp_fastpath == true);
    }

    // 6. mtp_depth == 0 -> NOT eligible
    {
        s.engine_runtime.mtp_depth = 0u;
        RequestOverrides req;
        req.enable_thinking  = false;
        req.temperature      = 0.0f;
        req.presence_penalty = 0.0f;
        auto res = resolve_request_params(s, req, 16u);
        CHECK(res.eligible_greedy_mtp_fastpath == false);
    }
}

int main() {
    test_defaults_and_thinking_vs_non_thinking();
    test_three_level_precedence_and_clamping();
    test_atomic_invalid_patch_and_busy_rejection();
    test_greedy_mtp_fastpath_truth_table();
    std::printf("[PASS] test_server_settings (all assertions passed)\n");
    return 0;
}
