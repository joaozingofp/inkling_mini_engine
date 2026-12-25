#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "parity_common.hpp"
#include "qwen4/decode_graph_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/isa_audit_abi.h"
#include "runtime/decode_scheduler.h"
#include "runtime/mtp_orchestrator.h"

using namespace qwen4;
using namespace qwen4::parity;
using namespace qwen4::runtime;

namespace {

constexpr const char* kRealQ4kPath    = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
constexpr const char* kRealEngramPath = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";

// Real Qwen4 tiktoken prompt: "The capital of France is"
const std::vector<uint32_t> kPromptProse = {760u, 6511u, 314u, 9338u, 369u};

uint64_t fnv1a_64(const void* data, size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

GpuDpmStatus query_live_gpu_dpm() {
    for (const char* card : {"/sys/class/drm/card1/device", "/sys/class/drm/card0/device", "/sys/class/drm/card2/device"}) {
        GpuDpmStatus st = DecodeScheduler::query_gpu_dpm_status(card);
        if (st.perf_level != "unavailable") {
            return st;
        }
    }
    return DecodeScheduler::query_gpu_dpm_status("/sys/class/drm/card1/device");
}

uint64_t query_mem_available_kib() {
    std::ifstream ifs("/proc/meminfo");
    std::string key;
    uint64_t val = 0ULL;
    std::string unit;
    while (ifs >> key >> val >> unit) {
        if (key == "MemAvailable:") return val;
    }
    return 0ULL;
}

struct BenchRow {
    std::string profile_name;
    uint32_t    m_val          = 1u;
    double      tok_s          = 0.0;
    double      step_ms        = 0.0;
    double      gpu_ms         = 0.0;
    double      cb_rec_ms      = 0.0;
    double      cpu_moe_ms     = 0.0;
    double      gpu_wait_ms    = 0.0;
    double      engram_ms      = 0.0;
    double      mtp_draft_ms   = 0.0;
    double      mtp_ver_ms     = 0.0;
    double      mtp_rb_ms      = 0.0;
    uint32_t    dispatches     = 0u;
    double      lm_gb_s        = 0.0;
    uint64_t    disk_miss      = 0ULL;
    uint64_t    boundary_miss  = 0ULL;
    uint64_t    hq2_viol        = 0ULL;
    uint64_t    vm_swap_kib     = 0ULL;
    uint64_t    delta_vm_swap   = 0ULL;
    uint64_t    wd_moe          = 0ULL;
    uint64_t    wd_engram       = 0ULL;
    uint64_t    logit_hash      = 0ULL;
};

// Section A: Live ACO ISA Audit for ALL 11 M1E Target Shaders
void run_section_a_aco_audit(const DecodeScheduler& sched) {
    std::printf("\n=== Section A: Live ACO ISA Audit (All 11 M1E Target Shaders x SPEC_M in {1,2,3}) ===\n");
    const auto& p1c = sched.pipelines_1c();
    const auto& p1d = sched.pipelines_1d();

    struct NamedAudit {
        std::string             label;
        const Q4IsaAuditReport* report;
    };

    std::vector<NamedAudit> targets;
    targets.reserve(27u);
    for (uint32_t sm = 1u; sm <= 3u; ++sm) {
        const std::string sfx = " [M=" + std::to_string(sm) + "]";
        targets.push_back({"lm_head_q8_gemv_q4" + sfx,          &p1d.lm_head_q8_gemv_q4(sm).audit});
        targets.push_back({"dense_nvfp4_gemv" + sfx,            &p1c.dense_nvfp4_gemv(sm).audit});
        targets.push_back({"gdn_inproj_nvfp4" + sfx,            &p1c.gdn_inproj_nvfp4(sm).audit});
        targets.push_back({"qsa_qkv_idx_nvfp4" + sfx,           &p1c.qsa_qkv_idx_nvfp4(sm).audit});
        targets.push_back({"hc_wup_combine_nvfp4" + sfx,        &p1c.hc_wup_combine_nvfp4(sm).audit});
        targets.push_back({"router_fp16_gemv_q4" + sfx,         &p1c.router_fp16_gemv_q4(sm).audit});
        targets.push_back({"moe_nvfp4_gate_up_swiglu_q4" + sfx, &p1c.moe_nvfp4_gate_up_swiglu_q4(sm).audit});
        targets.push_back({"moe_nvfp4_down_proj_q4" + sfx,      &p1c.moe_nvfp4_down_proj_q4(sm).audit});
    }
    targets.push_back({"hc_pre_mix_rebar_merge", &p1c.hc_pre_mix_rebar_merge().audit});
    targets.push_back({"hc_post_mixer_pre_moe",  &p1c.hc_post_mixer_pre_moe().audit});
    targets.push_back({"final_hc_collapse_q4",   &p1d.final_hc_collapse_q4().audit});

    std::printf("| %-34s | wave | vgpr | sgpr |  lds  | spills | scratch | waves | cyc |\n", "Shader");
    std::printf("|------------------------------------|------|------|------|-------|--------|---------|-------|-----|\n");
    for (const auto& t : targets) {
        const auto& r = *t.report;
        std::printf("| %-34s | %4u | %4u | %4u | %5u |  (%u,%u) | %6uB | %5u | %3u |\n",
                    t.label.c_str(),
                    r.subgroup_size,
                    r.vgprs_used,
                    r.sgprs_used,
                    r.lds_bytes,
                    r.spilled_vgprs,
                    r.spilled_sgprs,
                    r.scratch_bytes,
                    r.waves_per_simd,
                    r.hw_reg_shader_cycles_count);

        Q4_EXPECT_MSG(r.subgroup_size == 32u, "%s: expected wave32, got %u", t.label.c_str(), r.subgroup_size);
        Q4_EXPECT_MSG(r.spilled_vgprs == 0u, "%s: spilled_vgprs=%u != 0", t.label.c_str(), r.spilled_vgprs);
        Q4_EXPECT_MSG(r.spilled_sgprs == 0u, "%s: spilled_sgprs=%u != 0", t.label.c_str(), r.spilled_sgprs);
        Q4_EXPECT_MSG(r.scratch_bytes == 0u, "%s: scratch_bytes=%u != 0", t.label.c_str(), r.scratch_bytes);
        Q4_EXPECT_MSG(r.hw_reg_shader_cycles_count == 0u,
                      "%s: hw_reg_shader_cycles_count=%u != 0", t.label.c_str(), r.hw_reg_shader_cycles_count);
    }
}

// Helper: Run steady-state sweep for a given M (1, 2, or 3) on an initialized DecodeScheduler
BenchRow run_steady_state_sweep(DecodeScheduler& sched,
                                const std::string& profile_name,
                                uint32_t m_val,
                                uint32_t warmup_tokens,
                                uint32_t timed_tokens,
                                double lm_gb_s,
                                uint64_t ref_logit_hash) {
    BenchRow row{};
    row.profile_name = profile_name;
    row.m_val        = m_val;
    row.lm_gb_s      = lm_gb_s;
    row.logit_hash   = ref_logit_hash;

    std::string err;
    Q4_EXPECT_MSG(is_ok(sched.reset_sequence(&err)), "%s M=%u reset_sequence failed: %s",
                  profile_name.c_str(), m_val, err.c_str());

    const uint32_t mtp_depth = (m_val > 1u) ? (m_val - 1u) : 0u;
    MtpOrchestrator mtp;
    mtp.init(&sched, mtp_depth, /*greedy=*/true, /*temperature=*/0.0f);

    // Feed prompt tokens sequentially at M=1
    DecodeStepOutput prompt_out{};
    for (uint32_t tok : kPromptProse) {
        Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &prompt_out, true, &err)),
                      "%s M=%u prompt step failed: %s", profile_name.c_str(), m_val, err.c_str());
    }
    uint32_t cur_tok = prompt_out.lm_out[0].argmax_id;

    // Brief warmup
    uint32_t warmed = 0u;
    while (warmed < warmup_tokens) {
        MtpStepResult res{};
        Q4_EXPECT_MSG(is_ok(mtp.step(cur_tok, &res, &err)),
                      "%s M=%u warmup step failed: %s", profile_name.c_str(), m_val, err.c_str());
        if (!res.emitted_tokens.empty()) {
            cur_tok = res.emitted_tokens.back();
            warmed += static_cast<uint32_t>(res.emitted_tokens.size());
        } else {
            break;
        }
    }

    // Reset telemetry & MTP stats after warmup for clean steady-state measurement
    sched.reset_telemetry();
    mtp.reset_stats();
    const uint64_t pre_vm_swap_kib = DecodeScheduler::query_process_vm_swap_kib();

    uint32_t generated = 0u;
    uint32_t rounds = 0u;
    const auto t0 = std::chrono::steady_clock::now();
    while (generated < timed_tokens) {
        MtpStepResult res{};
        Q4_EXPECT_MSG(is_ok(mtp.step(cur_tok, &res, &err)),
                      "%s M=%u timed step failed: %s", profile_name.c_str(), m_val, err.c_str());
        ++rounds;
        if (!res.emitted_tokens.empty()) {
            cur_tok = res.emitted_tokens.back();
            generated += static_cast<uint32_t>(res.emitted_tokens.size());
        } else {
            break;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const Q4DecodeTelemetry& tel = sched.telemetry();

    row.tok_s         = (elapsed_ms > 0.0) ? (static_cast<double>(generated) * 1000.0 / elapsed_ms) : 0.0;
    row.step_ms       = (rounds > 0u) ? (elapsed_ms / static_cast<double>(rounds)) : tel.avg_step_ms;
    row.gpu_ms        = tel.pure_gpu_ms;
    row.cb_rec_ms     = tel.cb_record_ms;
    row.cpu_moe_ms    = tel.cpu_compute_ms;
    row.gpu_wait_ms   = tel.gpu_wait_ms;
    row.engram_ms     = tel.engram_wait_ms;
    row.mtp_draft_ms  = tel.mtp_draft_ms;
    row.mtp_ver_ms    = tel.mtp_verify_ms;
    row.mtp_rb_ms     = tel.mtp_rollback_ms;
    row.dispatches    = tel.dispatches_per_step;
    row.disk_miss     = tel.total_disk_misses;
    row.boundary_miss = tel.boundary_cpu_misses;
    row.hq2_viol      = tel.hq2_promo_violations;
    row.vm_swap_kib   = tel.process_vm_swap_kib;
    row.delta_vm_swap = (tel.process_vm_swap_kib > pre_vm_swap_kib)
                            ? (tel.process_vm_swap_kib - pre_vm_swap_kib)
                            : 0ULL;
    row.wd_moe        = tel.moe_watchdog_trips;
    row.wd_engram     = tel.engram_watchdog_trips;

    return row;
}

} // namespace

int main(int argc, char** argv) {
    bool quick_mode = false;
    bool uniform_4p5 = false;
    bool force_hl264_mtp = false;
    bool profile_kernels = false;
    std::string profile_filter = "all";
    uint32_t timed_tokens_override = 0u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick_mode = true;
        } else if (std::strcmp(argv[i], "--uniform-4p5") == 0) {
            uniform_4p5 = true;
        } else if (std::strcmp(argv[i], "--force-hl264-mtp") == 0) {
            force_hl264_mtp = true;
        } else if (std::strcmp(argv[i], "--profile-kernels") == 0) {
            profile_kernels = true;
        } else if (std::strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            profile_filter = argv[++i];
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            timed_tokens_override = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    const uint32_t warmup_tokens = quick_mode ? 2u : 4u;
    const uint32_t timed_tokens  = (timed_tokens_override > 0u) ? timed_tokens_override
                                                                : (quick_mode ? 16u : 64u);
    const uint32_t parity_gen_tokens = quick_mode ? 12u : 24u;

    std::printf("=== Milestone 1E: Decode Speed, ACO ISA Audit & 0-ULP Parity Harness ===\n");
    std::printf("  Config: timed_tokens=%u warmup_tokens=%u profile=%s uniform_4p5=%s\n",
                timed_tokens, warmup_tokens, profile_filter.c_str(), uniform_4p5 ? "true" : "false");
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    // Live environment inspection
    const GpuDpmStatus dpm = query_live_gpu_dpm();
    const char* wayland_env = std::getenv("WAYLAND_DISPLAY");
    const bool wayland_active = (wayland_env != nullptr && wayland_env[0] != '\0');
    const bool perf_locked = (dpm.perf_level == "high" || dpm.perf_level == "profile_peak");
    const bool strict_perf_env = (!wayland_active && perf_locked);
    constexpr uint64_t kHeadlessTtyMemAvailThreshKib = 13500ULL * 1024ULL; // 13.5 GiB
    const uint64_t host_mem_avail_kib = query_mem_available_kib();
    const bool has_headless_ram_headroom = (host_mem_avail_kib >= kHeadlessTtyMemAvailThreshKib);

    std::printf("  Environment: DRM=%s perf=%s sclk=[%s] mclk=[%s] WAYLAND_DISPLAY=%s MemAvail=%.2fGiB (strict_perf_env=%s)\n",
                dpm.drm_device_path.c_str(),
                dpm.perf_level.c_str(),
                dpm.sclk_active.c_str(),
                dpm.mclk_active.c_str(),
                wayland_active ? wayland_env : "<unset>",
                static_cast<double>(host_mem_avail_kib) / (1024.0 * 1024.0),
                strict_perf_env ? "YES" : "NO");
    std::fflush(stdout);

    std::vector<BenchRow> bench_rows;
    uint64_t m1_logit_hash = 0ULL;
    std::vector<uint32_t> m1_greedy_ref;
    uint32_t prompt_first_tok = 0u;

    const bool run_hl32  = (profile_filter == "all" || profile_filter == "hl32" || profile_filter == "HEADLESS_32K");
    const bool run_hl264 = (profile_filter == "all" || profile_filter == "hl264" || profile_filter == "HEADLESS_264K");

    // ------------------------------------------------------------------------
    // Phase 1: Headless 32k (mtp_depth=0) -> Section A + Section B (M=1) + Section C (hl32 M=1)
    // ------------------------------------------------------------------------
    {
        std::string err;
        DecodeScheduler sched;
        DecodeSchedulerInitParams ip{};
        ip.q4k_path                  = kRealQ4kPath;
        ip.engram_path               = kRealEngramPath;
        ip.config.profile            = Q4RuntimeProfile::HEADLESS_32K;
        ip.config.max_context_tokens = 32768u;
        ip.config.mtp_depth          = 0u;
        ip.config.greedy             = true;
        if (!strict_perf_env) {
            ip.config.engram_watchdog_us = 200000ULL; // Tolerate live-desktop NVMe/swap contention
        }
        ip.load_engram               = true;
        ip.force_uniform_4p5_cpu     = uniform_4p5;

        Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "DecodeScheduler::init(HEADLESS_32K M=1) failed: %s", err.c_str());
        if (!sched.is_initialized()) return 1;

        // Section A: Live ACO ISA Audit (all 11 M1E shaders)
        run_section_a_aco_audit(sched);

        if (profile_kernels) {
            std::printf("\n=== Kernel-Family GPU Timestamp Profile (Headless 32k, M=1,2,3) ===\n");
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            DecodeStepOutput pout{};
            for (uint32_t tok : kPromptProse) {
                Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &pout, true, &err)),
                              "profile prompt step failed: %s", err.c_str());
            }
            uint32_t cur_tok = pout.lm_out[0].argmax_id;
            for (uint32_t w = 0u; w < 4u; ++w) {
                Q4_EXPECT_MSG(is_ok(sched.step_decode(&cur_tok, 1u, &pout, true, &err)),
                              "profile warmup step failed: %s", err.c_str());
                cur_tok = pout.lm_out[0].argmax_id;
            }

            const uint32_t prof_toks[3] = {cur_tok, 314u, 9338u};
            std::array<KernelProfileResult, 3> res{};
            for (uint32_t m = 1u; m <= 3u; ++m) {
                constexpr int kSamples = 3;
                std::vector<KernelProfileResult> samples(kSamples);
                for (int s = 0; s < kSamples; ++s) {
                    Q4_EXPECT_MSG(is_ok(sched.profile_decode_step(prof_toks, m, &samples[s], false, &err)),
                                  "profile_decode_step M=%u sample %d failed: %s", m, s, err.c_str());
                }
                KernelProfileResult med{};
                med.active_m = m;
                med.total_dispatches = samples[0].total_dispatches;
                med.bucket_count = samples[0].bucket_count;
                std::vector<double> vals(kSamples);
                auto take_med = [&](auto getter) {
                    for (int s = 0; s < kSamples; ++s) vals[s] = getter(samples[s]);
                    std::sort(vals.begin(), vals.end());
                    return vals[kSamples / 2];
                };
                med.cb_gpu_ms   = take_med([](const KernelProfileResult& r) { return r.cb_gpu_ms; });
                med.gpu_spin_ms = take_med([](const KernelProfileResult& r) { return r.gpu_spin_ms; });
                med.pure_gpu_ms = take_med([](const KernelProfileResult& r) { return r.pure_gpu_ms; });
                for (size_t b = 0u; b < static_cast<size_t>(Q4KernelBucket::COUNT); ++b) {
                    med.bucket_ms[b] = take_med([b](const KernelProfileResult& r) { return r.bucket_ms[b]; });
                }
                res[m - 1u] = med;
            }

            struct RowDef {
                Q4KernelBucket bucket;
                const char*    name;
                double         bytes_mib; // >0 to print GB/s
            };
            const RowDef rows[] = {
                {Q4KernelBucket::PREAMBLE,          "preamble (setup + embed_hc)",       0.0},
                {Q4KernelBucket::HC_PRE_MIX,        "hc_pre_mix_rebar_merge (raw)",      0.0},
                {Q4KernelBucket::HC_POST_MIXER,     "hc_post_mixer_pre_moe",             0.0},
                {Q4KernelBucket::HC_WDOWN,          "hc_wdown (81x, 91.1 MiB)",         91.125},
                {Q4KernelBucket::HC_WUP_COMBINE,    "hc_wup_combine_nvfp4 (81x)",       91.125},
                {Q4KernelBucket::GDN_INPROJ,        "gdn_inproj_nvfp4 (30x)",          425.156},
                {Q4KernelBucket::GDN_CONV1D,        "gdn_conv1d_silu_l2norm (30x)",      0.0},
                {Q4KernelBucket::GDN_DECODE,        "gated_deltanet_decode (30x)",       0.0},
                {Q4KernelBucket::GDN_OUT_PROJ,      "gdn_out_proj (30x)",              135.0},
                {Q4KernelBucket::QSA_QKV_IDX,       "qsa_qkv_idx_nvfp4 (10x)",         108.25},
                {Q4KernelBucket::QSA_ATTN_CHAIN,    "qsa_rope+idx+attn+splitk (10x)",    0.0},
                {Q4KernelBucket::QSA_O_PROJ,        "qsa_o_proj (10x)",                 45.0},
                {Q4KernelBucket::ROUTER_GEMV,       "router_fp16_gemv_q4 (40x, 40MiB)", 40.0},
                {Q4KernelBucket::ROUTER_TOP8,       "router_top8_ert_dispatch (40x)",    0.0},
                {Q4KernelBucket::MOE_GATE_UP,        "moe_nvfp4_gate_up_swiglu (40x)",    0.0},
                {Q4KernelBucket::MOE_DOWN_PROJ,      "moe_nvfp4_down_proj (40x)",         0.0},
                {Q4KernelBucket::SHARED_Q8_GATE_UP,  "shared_q8_gate_up_swiglu (40x)",   85.0},
                {Q4KernelBucket::SHARED_Q8_DOWN_PROJ,"shared_q8_down_proj (40x)",        42.5},
                {Q4KernelBucket::ENGRAM_L1_POLL, "engram_l1_poll", 0.0},
                {Q4KernelBucket::ENGRAM_L1_KEY_GEMV, "engram_l1_key_gemv", 0.0},
                {Q4KernelBucket::ENGRAM_L1_VAL_GEMV, "engram_l1_val_gemv", 0.0},
                {Q4KernelBucket::ENGRAM_L1_GATE_CONV, "engram_l1_gate_conv", 0.0},
                {Q4KernelBucket::FINAL_HC_COLLAPSE, "final_hc_collapse_q4 (raw)",        0.0},
                {Q4KernelBucket::LM_HEAD_Q8,        "lm_head_q8_gemv_q4 (515 MiB)",    515.0},
                {Q4KernelBucket::LM_HEAD_ARGMAX,    "lm_head_argmax_topk (2x)",          0.0},
            };

            std::printf("| %-33s | cnt | M=1 ms | M=2 ms | M=3 ms | M=1 GB/s | M=2 GB/s |\n", "Kernel Family");
            std::printf("|-----------------------------------|-----|--------|--------|--------|----------|----------|\n");
            double sum_raw[3] = {0.0, 0.0, 0.0};
            for (const auto& rd : rows) {
                const size_t idx = static_cast<size_t>(rd.bucket);
                const double m1 = res[0].bucket_ms[idx];
                const double m2 = res[1].bucket_ms[idx];
                const double m3 = res[2].bucket_ms[idx];
                sum_raw[0] += m1;
                sum_raw[1] += m2;
                sum_raw[2] += m3;
                if (rd.bytes_mib > 0.0) {
                    const double bytes_gb = rd.bytes_mib * (1024.0 * 1024.0) / 1e9;
                    const double g1 = (m1 > 0.0) ? (bytes_gb / (m1 * 1e-3)) : 0.0;
                    const double g2 = (m2 > 0.0) ? (bytes_gb / (m2 * 1e-3)) : 0.0;
                    std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f | %8.1f | %8.1f |\n",
                                rd.name, res[0].bucket_count[idx], m1, m2, m3, g1, g2);
                } else {
                    std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f |        - |        - |\n",
                                rd.name, res[0].bucket_count[idx], m1, m2, m3);
                }
            }
            const double hc_pre_net[3] = {
                std::max(0.0, res[0].bucket_ms[static_cast<size_t>(Q4KernelBucket::HC_PRE_MIX)] +
                              res[0].bucket_ms[static_cast<size_t>(Q4KernelBucket::FINAL_HC_COLLAPSE)] - res[0].gpu_spin_ms),
                std::max(0.0, res[1].bucket_ms[static_cast<size_t>(Q4KernelBucket::HC_PRE_MIX)] +
                              res[1].bucket_ms[static_cast<size_t>(Q4KernelBucket::FINAL_HC_COLLAPSE)] - res[1].gpu_spin_ms),
                std::max(0.0, res[2].bucket_ms[static_cast<size_t>(Q4KernelBucket::HC_PRE_MIX)] +
                              res[2].bucket_ms[static_cast<size_t>(Q4KernelBucket::FINAL_HC_COLLAPSE)] - res[2].gpu_spin_ms),
            };
            std::printf("|-----------------------------------|-----|--------|--------|--------|----------|----------|\n");
            std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f |        - |        - |\n",
                        "hc_pre_mix + final_hc (NET spin)", 41u, hc_pre_net[0], hc_pre_net[1], hc_pre_net[2]);
            std::printf("| %-33s |   - | %6.3f | %6.3f | %6.3f |        - |        - |\n",
                        "gpu_moe_spin_ms (subtracted)", res[0].gpu_spin_ms, res[1].gpu_spin_ms, res[2].gpu_spin_ms);
            std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f |        - |        - |\n",
                        "BUCKET SUM (net of spin)", res[0].total_dispatches,
                        sum_raw[0] - res[0].gpu_spin_ms,
                        sum_raw[1] - res[1].gpu_spin_ms,
                        sum_raw[2] - res[2].gpu_spin_ms);
            std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f |        - |        - |\n",
                        "WHOLE-CB pure_gpu_ms", res[0].total_dispatches,
                        res[0].pure_gpu_ms, res[1].pure_gpu_ms, res[2].pure_gpu_ms);
            std::printf("  Dispatches: M=1 -> %u, M=2 -> %u, M=3 -> %u\n",
                        res[0].total_dispatches, res[1].total_dispatches, res[2].total_dispatches);
            sched.shutdown();
            return (g_failures == 0) ? 0 : 1;
        }

        // Benchmark standalone lm_head_q8_gemv_q4 GB/s
        double lm_gb_s = 0.0;
        {
            std::vector<double> samples;
            for (int i = 0; i < 3; ++i) {
                double gbps = 0.0;
                Q4_EXPECT_MSG(is_ok(sched.benchmark_lm_head_gbps(2u, 4u, &gbps, nullptr, &err)),
                              "benchmark_lm_head_gbps failed: %s", err.c_str());
                samples.push_back(gbps);
            }
            lm_gb_s = median_us(samples);
        }

        // Section B.1: M=1 0-ULP Repeatability across 2 reset runs + locked logit fingerprint
        std::printf("\n=== Section B: 0-ULP Parity & Rollback Gate (Real .q4k + .engram) ===\n");
        std::vector<float> logits_r0, logits_r1;
        Q4LmHeadOut lm_r0{}, lm_r1{};
        for (int run = 0; run < 2; ++run) {
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            DecodeStepOutput out{};
            for (uint32_t tok : kPromptProse) {
                Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)),
                              "M=1 repeatability run %d failed: %s", run, err.c_str());
            }
            if (run == 0) {
                Q4_EXPECT(is_ok(sched.read_last_logits(0u, &logits_r0, &err)));
                lm_r0 = out.lm_out[0];
            } else {
                Q4_EXPECT(is_ok(sched.read_last_logits(0u, &logits_r1, &err)));
                lm_r1 = out.lm_out[0];
            }
        }
        Q4_EXPECT(logits_r0.size() == kVocabSize && logits_r1.size() == kVocabSize);
        Q4_EXPECT(!has_nan_or_inf(logits_r0.data(), logits_r0.size()));
        const bool rep_logits_eq = (std::memcmp(logits_r0.data(), logits_r1.data(),
                                                logits_r0.size() * sizeof(float)) == 0);
        const bool rep_lm_eq     = (std::memcmp(&lm_r0, &lm_r1, sizeof(Q4LmHeadOut)) == 0);
        Q4_EXPECT_MSG(rep_logits_eq, "M=1 repeatability logits NOT 0-ULP exact (memcmp != 0)!");
        Q4_EXPECT_MSG(rep_lm_eq, "M=1 repeatability Q4LmHeadOut NOT 0-ULP exact!");

        m1_logit_hash    = fnv1a_64(logits_r0.data(), logits_r0.size() * sizeof(float));
        prompt_first_tok = lm_r0.argmax_id;
        std::printf("  [B.1] M=1 Repeatability (2 reset runs): %s (0-ULP memcmp==%d, argmax=%u, logit_fnv1a64=0x%016llx)\n",
                    (rep_logits_eq && rep_lm_eq) ? "PASS" : "FAIL",
                    rep_logits_eq ? 0 : 1,
                    prompt_first_tok, static_cast<unsigned long long>(m1_logit_hash));

        // Capture M=1 greedy token reference sequence (from current state right after prompt)
        {
            m1_greedy_ref.clear();
            m1_greedy_ref.reserve(parity_gen_tokens);
            uint32_t tok = prompt_first_tok;
            m1_greedy_ref.push_back(tok);
            for (uint32_t i = 1u; i < parity_gen_tokens; ++i) {
                DecodeStepOutput sout{};
                Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &sout, true, &err)));
                tok = sout.lm_out[0].argmax_id;
                m1_greedy_ref.push_back(tok);
            }
        }

        // Section C (hl32 M=1)
        if (run_hl32) {
            bench_rows.push_back(run_steady_state_sweep(
                sched, "Headless 32k", 1u, warmup_tokens, timed_tokens, lm_gb_s, m1_logit_hash));
        }
        sched.shutdown();
        std::fflush(stdout);
    }

    // ------------------------------------------------------------------------
    // Phase 2: Headless 32k (mtp_depth=2) -> Section B (M=2, M=3, Forced Rollback) + Section C (hl32 M=2, M=3)
    // ------------------------------------------------------------------------
    {
        std::string err;
        DecodeScheduler sched;
        DecodeSchedulerInitParams ip{};
        ip.q4k_path                  = kRealQ4kPath;
        ip.engram_path               = kRealEngramPath;
        ip.config.profile            = Q4RuntimeProfile::HEADLESS_32K;
        ip.config.max_context_tokens = 32768u;
        ip.config.mtp_depth          = 2u;
        ip.config.greedy             = true;
        if (!strict_perf_env) {
            ip.config.engram_watchdog_us = 200000ULL;
        }
        ip.load_engram               = true;
        ip.force_uniform_4p5_cpu     = uniform_4p5;

        Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "DecodeScheduler::init(HEADLESS_32K MTP) failed: %s", err.c_str());
        if (!sched.is_initialized()) return 1;

        double lm_gb_s = 0.0;
        Q4_EXPECT_MSG(is_ok(sched.benchmark_lm_head_gbps(2u, 4u, &lm_gb_s, nullptr, &err)),
                      "benchmark_lm_head_gbps(hl32 MTP) failed: %s", err.c_str());

        // Section B.2: Clean M=1 reference under MTP scheduler (same VRAM hot-slot layout for exact M=2/M=3 & rollback parity)
        std::vector<uint32_t> mtp_m1_ref;
        {
            MtpOrchestrator mtp1;
            mtp1.init(&sched, /*mtp_depth=*/0u, /*greedy=*/true, 0.0f);
            Q4_EXPECT_MSG(is_ok(mtp1.generate(kPromptProse, parity_gen_tokens, false, &mtp_m1_ref, &err)),
                          "M=1 reference generate failed: %s", err.c_str());
        }

        // Section B.2a: M=2 (mtp_depth=1) 100% greedy token exact match vs M=1
        {
            std::vector<uint32_t> m2_gen;
            MtpOrchestrator mtp2;
            mtp2.init(&sched, /*mtp_depth=*/1u, /*greedy=*/true, 0.0f);
            Q4_EXPECT_MSG(is_ok(mtp2.generate(kPromptProse, parity_gen_tokens, false, &m2_gen, &err)),
                          "M=2 generate failed: %s", err.c_str());
            Q4_EXPECT_MSG(m2_gen == mtp_m1_ref, "M=2 greedy tokens diverged from M=1 reference!");
            std::printf("  [B.2] M=2 (mtp_depth=1) Greedy Parity: PASS (%zu/%zu tokens exact, accept=%.1f%%, rollbacks=%llu)\n",
                        m2_gen.size(), mtp_m1_ref.size(),
                        mtp2.stats().draft_acceptance_rate() * 100.0,
                        static_cast<unsigned long long>(mtp2.stats().rollbacks));
        }

        // Section B.2b: M=3 (mtp_depth=2) 100% greedy token exact match vs M=1
        {
            std::vector<uint32_t> m3_gen;
            MtpOrchestrator mtp3;
            mtp3.init(&sched, /*mtp_depth=*/2u, /*greedy=*/true, 0.0f);
            Q4_EXPECT_MSG(is_ok(mtp3.generate(kPromptProse, parity_gen_tokens, false, &m3_gen, &err)),
                          "M=3 generate failed: %s", err.c_str());
            Q4_EXPECT_MSG(m3_gen == mtp_m1_ref, "M=3 greedy tokens diverged from M=1 reference!");
            std::printf("  [B.3] M=3 (mtp_depth=2) Greedy Parity: PASS (%zu/%zu tokens exact, accept=%.1f%%, rollbacks=%llu)\n",
                        m3_gen.size(), mtp_m1_ref.size(),
                        mtp3.stats().draft_acceptance_rate() * 100.0,
                        static_cast<unsigned long long>(mtp3.stats().rollbacks));
        }

        // Section B.4: Forced-Rejection Rollback Parity (memcmp == 0 vs clean M=1 after rollback)
        {
            std::vector<float> ref_after1_logits;
            std::vector<uint8_t> ref_after1_gdn_s;
            std::vector<uint8_t> ref_after1_gdn_conv;
            std::vector<uint8_t> ref_after1_ple_conv;
            std::vector<uint8_t> ref_after1_qsa_tail;

            // Clean M=1 run: prompt + token_0 + token_1
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            DecodeStepOutput out{};
            for (uint32_t tok : kPromptProse) {
                Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)));
            }
            const uint32_t tok0 = out.lm_out[0].argmax_id;
            Q4_EXPECT(is_ok(sched.step_decode(&tok0, 1u, &out, true, &err)));
            const uint32_t after1_next_tok = out.lm_out[0].argmax_id;
            Q4_EXPECT(is_ok(sched.read_committed_gdn_state(&ref_after1_gdn_s, &err)));
            Q4_EXPECT(is_ok(sched.read_committed_gdn_conv(&ref_after1_gdn_conv, &err)));
            Q4_EXPECT(is_ok(sched.read_committed_ple_conv(&ref_after1_ple_conv, &err)));
            Q4_EXPECT(is_ok(sched.read_committed_qsa_tail(&ref_after1_qsa_tail, &err)));
            Q4_EXPECT(is_ok(sched.step_decode(&after1_next_tok, 1u, &out, true, &err)));
            Q4_EXPECT(is_ok(sched.read_last_logits(0u, &ref_after1_logits, &err)));

            // Forced-rejection M=3 verify + rollback(commit_count=1) + token_1
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            for (uint32_t tok : kPromptProse) {
                Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)));
            }
            const uint32_t pos_before = sched.seq_len();
            const uint32_t bogus_d1 = (after1_next_tok + 777u) % kVocabSize;
            const uint32_t bogus_d2 = (after1_next_tok + 1337u) % kVocabSize;
            const uint32_t verify_toks[3] = {tok0, bogus_d1, bogus_d2};

            DecodeStepOutput vout{};
            Q4_EXPECT(is_ok(sched.step_decode(verify_toks, 3u, &vout, /*auto_commit_state=*/false, &err)));
            Q4_EXPECT_MSG(vout.lm_out[0].argmax_id == after1_next_tok,
                          "Forced-rejection verify slot 0 argmax mismatch: %u vs %u",
                          vout.lm_out[0].argmax_id, after1_next_tok);

            // Roll back to commit_count = 1 (rejecting bogus_d1 and bogus_d2)
            Q4_EXPECT(is_ok(sched.run_gdn_rollback(1u, pos_before, &err)));
            sched.commit_tokens(&tok0, 1u);

            std::vector<uint8_t> rb_gdn_s, rb_gdn_conv, rb_ple_conv, rb_qsa_tail;
            Q4_EXPECT(is_ok(sched.read_committed_gdn_state(&rb_gdn_s, &err)));
            Q4_EXPECT(is_ok(sched.read_committed_gdn_conv(&rb_gdn_conv, &err)));
            Q4_EXPECT(is_ok(sched.read_committed_ple_conv(&rb_ple_conv, &err)));
            Q4_EXPECT(is_ok(sched.read_committed_qsa_tail(&rb_qsa_tail, &err)));

            const bool eq_s    = (rb_gdn_s == ref_after1_gdn_s);
            const bool eq_conv = (rb_gdn_conv == ref_after1_gdn_conv);
            const bool eq_ple  = (rb_ple_conv == ref_after1_ple_conv);
            const bool eq_tail = (rb_qsa_tail == ref_after1_qsa_tail);
            Q4_EXPECT_MSG(eq_s,    "Forced rollback GDN S-state NOT 0-ULP exact!");
            Q4_EXPECT_MSG(eq_conv, "Forced rollback GDN conv1d NOT 0-ULP exact!");
            Q4_EXPECT_MSG(eq_ple,  "Forced rollback PLE conv1d NOT 0-ULP exact!");
            Q4_EXPECT_MSG(eq_tail, "Forced rollback QSA tail NOT 0-ULP exact!");

            DecodeStepOutput post_rb_out{};
            Q4_EXPECT(is_ok(sched.step_decode(&after1_next_tok, 1u, &post_rb_out, true, &err)));
            std::vector<float> post_rb_logits;
            Q4_EXPECT(is_ok(sched.read_last_logits(0u, &post_rb_logits, &err)));

            const bool eq_logits = (post_rb_logits.size() == ref_after1_logits.size()) &&
                                   (std::memcmp(post_rb_logits.data(), ref_after1_logits.data(),
                                                post_rb_logits.size() * sizeof(float)) == 0);
            Q4_EXPECT_MSG(eq_logits, "Post-rollback logits NOT 0-ULP exact vs clean M=1 (memcmp != 0)!");
            std::printf("  [B.4] Forced-Rejection Rollback Parity: PASS (GDN S/conv, PLE conv, QSA tail & post-rollback logits memcmp==0)\n");
        }

        // Section C (hl32 M=2 & M=3)
        if (run_hl32) {
            bench_rows.push_back(run_steady_state_sweep(
                sched, "Headless 32k", 2u, warmup_tokens, timed_tokens, lm_gb_s, m1_logit_hash));
            bench_rows.push_back(run_steady_state_sweep(
                sched, "Headless 32k", 3u, warmup_tokens, timed_tokens, lm_gb_s, m1_logit_hash));
        }
        sched.shutdown();
        std::fflush(stdout);
    }

    // ------------------------------------------------------------------------
    // Phase 3: Headless 264k (M=1, and M=2/M=3 when host RAM headroom allows) -> Section C
    // ------------------------------------------------------------------------
    if (run_hl264) {
        // M=1 (mtp_depth=0)
        {
            std::string err;
            DecodeScheduler sched;
            DecodeSchedulerInitParams ip{};
            ip.q4k_path                  = kRealQ4kPath;
            ip.engram_path               = kRealEngramPath;
            ip.config.profile            = Q4RuntimeProfile::HEADLESS_264K;
            ip.config.max_context_tokens = 264192u;
            ip.config.mtp_depth          = 0u;
            ip.config.greedy             = true;
            if (!strict_perf_env) {
                ip.config.engram_watchdog_us = 200000ULL;
            }
            ip.load_engram               = true;
            ip.force_uniform_4p5_cpu     = uniform_4p5;

            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "DecodeScheduler::init(HEADLESS_264K M=1) failed: %s", err.c_str());
            if (sched.is_initialized()) {
                double lm_gb_s = 0.0;
                Q4_EXPECT(is_ok(sched.benchmark_lm_head_gbps(2u, 4u, &lm_gb_s, nullptr, &err)));
                bench_rows.push_back(run_steady_state_sweep(
                    sched, "Headless 264k", 1u, warmup_tokens, timed_tokens, lm_gb_s, m1_logit_hash));
                sched.shutdown();
            }
            std::fflush(stdout);
        }
        // M=2 & M=3 (mtp_depth=2): requires >= 13.5 GiB MemAvailable (Headless TTY) to avoid desktop OOM
        if (has_headless_ram_headroom || force_hl264_mtp) {
            std::string err;
            DecodeScheduler sched;
            DecodeSchedulerInitParams ip{};
            ip.q4k_path                  = kRealQ4kPath;
            ip.engram_path               = kRealEngramPath;
            ip.config.profile            = Q4RuntimeProfile::HEADLESS_264K;
            ip.config.max_context_tokens = 264192u;
            ip.config.mtp_depth          = 2u;
            ip.config.greedy             = true;
            ip.load_engram               = true;
            ip.force_uniform_4p5_cpu     = uniform_4p5;

            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "DecodeScheduler::init(HEADLESS_264K MTP) failed: %s", err.c_str());
            if (sched.is_initialized()) {
                double lm_gb_s = 0.0;
                Q4_EXPECT(is_ok(sched.benchmark_lm_head_gbps(2u, 4u, &lm_gb_s, nullptr, &err)));
                bench_rows.push_back(run_steady_state_sweep(
                    sched, "Headless 264k", 2u, warmup_tokens, timed_tokens, lm_gb_s, m1_logit_hash));
                bench_rows.push_back(run_steady_state_sweep(
                    sched, "Headless 264k", 3u, warmup_tokens, timed_tokens, lm_gb_s, m1_logit_hash));
                sched.shutdown();
            }
            std::fflush(stdout);
        } else {
            std::printf("  [WARN] Skipping Headless 264k M=2/M=3 on live desktop (MemAvail=%.2f GiB < 13.5 GiB; run in Headless TTY or pass --force-hl264-mtp)\n",
                        static_cast<double>(host_mem_avail_kib) / (1024.0 * 1024.0));
            std::fflush(stdout);
        }
    }

    // ------------------------------------------------------------------------
    // Section C Summary Table
    // ------------------------------------------------------------------------
    std::printf("\n=== Section C: Steady-State Speed & Timing Breakdown Sweep (tokens=%u) ===\n", timed_tokens);
    std::printf("| profile       | M | tok/s  | step_ms | pure_gpu_ms | cb_rec_ms | cpu_moe_ms | gpu_wait_ms | engram_ms | mtp_draft_ms | mtp_ver_ms | mtp_rb_ms | disp | lm_gb_s | disk_miss | vm_swap_kib | wd    | logit_hash         |\n");
    std::printf("|---------------|---|--------|---------|-------------|-----------|------------|-------------|-----------|--------------|------------|-----------|------|---------|-----------|-------------|-------|--------------------|\n");
    for (const auto& r : bench_rows) {
        std::printf("| %-13s | %u | %6.2f | %7.2f | %11.2f | %9.3f | %10.2f | %11.2f | %9.3f | %12.3f | %10.2f | %9.3f | %4u | %7.2f | %9llu | %11llu | (%llu,%llu) | 0x%016llx |\n",
                    r.profile_name.c_str(),
                    r.m_val,
                    r.tok_s,
                    r.step_ms,
                    r.gpu_ms,
                    r.cb_rec_ms,
                    r.cpu_moe_ms,
                    r.gpu_wait_ms,
                    r.engram_ms,
                    r.mtp_draft_ms,
                    r.mtp_ver_ms,
                    r.mtp_rb_ms,
                    r.dispatches,
                    r.lm_gb_s,
                    static_cast<unsigned long long>(r.disk_miss),
                    static_cast<unsigned long long>(r.vm_swap_kib),
                    static_cast<unsigned long long>(r.wd_moe),
                    static_cast<unsigned long long>(r.wd_engram),
                    static_cast<unsigned long long>(r.logit_hash));
    }

    // ------------------------------------------------------------------------
    // Section D: Environment-Aware Gate Assertions
    // ------------------------------------------------------------------------
    std::printf("\n=== Section D: Environment-Aware Gate Assertions ===\n");
    for (const auto& r : bench_rows) {
        // Always hard-fatal correctness & memory-hierarchy invariants
        if (!uniform_4p5) {
            Q4_EXPECT_MSG(r.disk_miss == 0ULL, "%s M=%u: disk_miss=%llu != 0",
                          r.profile_name.c_str(), r.m_val, static_cast<unsigned long long>(r.disk_miss));
        }
        Q4_EXPECT_MSG(r.boundary_miss == 0ULL, "%s M=%u: boundary_cpu_misses=%llu != 0",
                      r.profile_name.c_str(), r.m_val, static_cast<unsigned long long>(r.boundary_miss));
        Q4_EXPECT_MSG(r.wd_moe == 0ULL && r.wd_engram == 0ULL,
                      "%s M=%u: watchdog trips (%llu,%llu) != (0,0)",
                      r.profile_name.c_str(), r.m_val,
                      static_cast<unsigned long long>(r.wd_moe),
                      static_cast<unsigned long long>(r.wd_engram));
        Q4_EXPECT_MSG(r.hq2_viol == 0ULL, "%s M=%u: hq2_promo_violations=%llu != 0",
                      r.profile_name.c_str(), r.m_val, static_cast<unsigned long long>(r.hq2_viol));

        // Environment-gated checks: hard-fatal ONLY in Headless TTY with perf=high/profile_peak
        if (r.delta_vm_swap > 0ULL) {
            if (strict_perf_env) {
                Q4_EXPECT_MSG(r.delta_vm_swap == 0ULL,
                              "%s M=%u: steady-state decode delta_vm_swap=%llu KiB != 0 in Headless perf=%s (total=%llu KiB)",
                              r.profile_name.c_str(), r.m_val,
                              static_cast<unsigned long long>(r.delta_vm_swap),
                              dpm.perf_level.c_str(),
                              static_cast<unsigned long long>(r.vm_swap_kib));
            } else {
                std::printf("  [WARN] %s M=%u: delta_vm_swap=%llu KiB (total=%llu KiB, non-fatal: WAYLAND_DISPLAY=%s perf=%s)\n",
                            r.profile_name.c_str(), r.m_val,
                            static_cast<unsigned long long>(r.delta_vm_swap),
                            static_cast<unsigned long long>(r.vm_swap_kib),
                            wayland_active ? "set" : "unset", dpm.perf_level.c_str());
            }
        } else if (r.vm_swap_kib > 0ULL) {
            std::printf("  [INFO] %s M=%u: cumulative VmSwap=%llu KiB (steady-state delta=0 KiB)\n",
                        r.profile_name.c_str(), r.m_val,
                        static_cast<unsigned long long>(r.vm_swap_kib));
        }

        // Informational Slice 4 target comparison (never hard-fails Slice 1)
        if (r.m_val == 1u) {
            std::printf("  [INFO] %s M=1: actual gpu_ms=%.2f ms (Slice 4 target <= 13.50 ms), disp=%u (Slice 3 target = 601), lm_gb_s=%.2f (gate >= 200.0)\n",
                        r.profile_name.c_str(), r.gpu_ms, r.dispatches, r.lm_gb_s);
        } else if (r.m_val == 2u) {
            std::printf("  [INFO] %s M=2: actual tok/s=%.2f (Slice 4 target >= 40.0 tok/s), disp=%u\n",
                        r.profile_name.c_str(), r.tok_s, r.dispatches);
        } else if (r.m_val == 3u) {
            std::printf("  [INFO] %s M=3: actual tok/s=%.2f, disp=%u\n",
                        r.profile_name.c_str(), r.tok_s, r.dispatches);
        }
    }

    if (g_failures != 0) {
        std::printf("\n[FAIL] Milestone 1E Harness finished with %d failure(s) out of %d checks.\n",
                    g_failures, g_checks);
        return 1;
    }
    std::printf("\n[PASS] Milestone 1E Harness PASSED (%d checks, 0 failures).\n", g_checks);
    return 0;
}
