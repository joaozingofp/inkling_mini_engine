#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "parity_common.hpp"
#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "runtime/decode_scheduler.h"
#include "runtime/mtp_orchestrator.h"

using namespace qwen4;
using namespace qwen4::parity;
using namespace qwen4::runtime;

namespace {

constexpr const char* kRealQ4kPath      = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
constexpr const char* kRealEngramPath   = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
constexpr const char* kOptCHq3Manifest  = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";

// Canonical 16-token Qwen4 prose prompt (from kld_bench/bundle/eval_bundle.json)
const std::vector<uint32_t> kPromptProse = {
    623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
    3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u
};

// 5-token prefix for <16-cadence pre-swap rollback & M=1/M=2/M=3 greedy parity checks
const std::vector<uint32_t> kPromptParityPrefix = {
    623u, 6278u, 32335u, 380u, 12370u
};

// Domain-shifted 16-token Qwen4 code slice prompt (from kld_bench/bundle/eval_bundle.json)
const std::vector<uint32_t> kPromptDomainShift = {
    71093u, 10504u, 198u, 1032u, 361u, 93631u, 29u, 198u,
    1032u, 361u, 3112u, 29u, 198u, 1032u, 361u, 19086u
};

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

struct GateRow {
    std::string profile;
    std::string config;
    uint32_t    m_val          = 1u;
    double      tok_s          = 0.0;
    double      step_ms        = 0.0;
    double      gpu_ms         = 0.0;
    double      cpu_moe_ms     = 0.0;
    double      gpu_wait_ms    = 0.0;
    double      engram_ms      = 0.0;
    double      promo_ms       = 0.0;
    double      l2_l39_hit_pct = 0.0;
    uint64_t    promo_dma      = 0ULL;
    uint64_t    promo_nvme     = 0ULL;
    uint64_t    disk_miss      = 0ULL;
    uint64_t    total_routes   = 0ULL;
    uint64_t    entry_bnd_miss = 0ULL;
    uint64_t    exit_ram45     = 0ULL;
    uint64_t    hq2_viol       = 0ULL;
    uint64_t    dyn_allocs     = 0ULL;
    uint64_t    wd_moe         = 0ULL;
    uint64_t    wd_engram      = 0ULL;
    uint64_t    vm_swap_kib    = 0ULL;
    double      max_wl_blk_ms  = 0.0;
    uint32_t    ram_4p5_slots  = 0u;
};

DecodeSchedulerInitParams make_init_params(Q4RuntimeProfile profile,
                                           uint32_t mtp_depth,
                                           bool use_manifest,
                                           bool enable_lfu,
                                           bool strict_perf_env) {
    DecodeSchedulerInitParams ip{};
    ip.q4k_path                  = kRealQ4kPath;
    ip.engram_path               = kRealEngramPath;
    ip.load_engram               = true;
    ip.config.profile            = profile;
    ip.config.max_context_tokens = (profile == Q4RuntimeProfile::HEADLESS_264K) ? kQsaMaxSeqLen : 32768u;
    ip.config.mtp_depth          = mtp_depth;
    ip.config.greedy             = true;
    if (!strict_perf_env) {
        ip.config.engram_watchdog_us = 200000ULL;
    } else if (profile == Q4RuntimeProfile::WAYLAND_32K) {
        ip.config.engram_watchdog_us = 20000ULL;
    } else {
        ip.config.engram_watchdog_us = 50000ULL;
    }

    if (use_manifest) {
        ip.ert_manifest_path                         = kOptCHq3Manifest;
        ip.ram_4p5_budget                            = 2000u;
        ip.unpin_cold_exit_boundary_to_ram4p5        = true;
        ip.enable_headless_lfu_promo                 = enable_lfu;
        ip.lfu_promo_cadence                         = 16u;
        ip.allow_nvme_promo_headless                 = false;

        ip.config.ert_manifest_path                  = kOptCHq3Manifest;
        ip.config.ram_4p5_budget                     = 2000u;
        ip.config.unpin_cold_exit_boundary_to_ram4p5 = true;
        ip.config.enable_headless_lfu_promo          = enable_lfu;
        ip.config.lfu_promo_cadence                  = 16u;
        ip.config.allow_nvme_promo_headless          = false;
    } else {
        ip.ert_manifest_path                         = "";
        ip.enable_headless_lfu_promo                 = false;
        ip.config.ert_manifest_path                  = "";
        ip.config.enable_headless_lfu_promo          = false;
    }
    return ip;
}

// Scoped 0-ULP forced-rejection rollback check (frees 60 MiB host buffers before returning)
void run_forced_rejection_rollback_check(DecodeScheduler& sched, const char* tag) {
    std::string err;
    std::vector<float> ref_logits;
    std::vector<uint8_t> ref_gdn_s, ref_gdn_conv, ref_ple_conv, ref_qsa_tail;

    Q4_EXPECT_MSG(is_ok(sched.reset_sequence(&err)), "%s rollback ref reset failed: %s", tag, err.c_str());
    DecodeStepOutput out{};
    for (uint32_t tok : kPromptParityPrefix) {
        Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)), "%s rollback ref prompt failed: %s", tag, err.c_str());
    }
    const uint32_t tok0 = out.lm_out[0].argmax_id;
    Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok0, 1u, &out, true, &err)), "%s rollback ref tok0 failed: %s", tag, err.c_str());
    const uint32_t after1_next = out.lm_out[0].argmax_id;

    Q4_EXPECT(is_ok(sched.read_committed_gdn_state(&ref_gdn_s, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_gdn_conv(&ref_gdn_conv, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_ple_conv(&ref_ple_conv, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_qsa_tail(&ref_qsa_tail, &err)));

    Q4_EXPECT_MSG(is_ok(sched.step_decode(&after1_next, 1u, &out, true, &err)), "%s rollback ref next failed: %s", tag, err.c_str());
    Q4_EXPECT(is_ok(sched.read_last_logits(0u, &ref_logits, &err)));

    // Forced-rejection M=3 verify with 2 bogus drafts -> rollback(commit_count=1)
    Q4_EXPECT_MSG(is_ok(sched.reset_sequence(&err)), "%s rollback cand reset failed: %s", tag, err.c_str());
    for (uint32_t tok : kPromptParityPrefix) {
        Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)), "%s rollback cand prompt failed: %s", tag, err.c_str());
    }
    const uint32_t pos_before = sched.seq_len();
    const uint32_t verify_toks[3] = {
        tok0,
        (after1_next + 777u) % kVocabSize,
        (after1_next + 1337u) % kVocabSize
    };
    DecodeStepOutput vout{};
    Q4_EXPECT_MSG(is_ok(sched.step_decode(verify_toks, 3u, &vout, /*auto_commit_state=*/false, &err)),
                  "%s rollback cand M=3 verify failed: %s", tag, err.c_str());
    Q4_EXPECT_MSG(vout.lm_out[0].argmax_id == after1_next,
                  "%s rollback verify slot0 argmax mismatch: %u vs %u", tag, vout.lm_out[0].argmax_id, after1_next);

    Q4_EXPECT_MSG(is_ok(sched.run_gdn_rollback(1u, pos_before, &err)), "%s run_gdn_rollback failed: %s", tag, err.c_str());
    sched.commit_tokens(&tok0, 1u);

    std::vector<uint8_t> rb_gdn_s, rb_gdn_conv, rb_ple_conv, rb_qsa_tail;
    Q4_EXPECT(is_ok(sched.read_committed_gdn_state(&rb_gdn_s, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_gdn_conv(&rb_gdn_conv, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_ple_conv(&rb_ple_conv, &err)));
    Q4_EXPECT(is_ok(sched.read_committed_qsa_tail(&rb_qsa_tail, &err)));

    Q4_EXPECT_MSG(rb_gdn_s == ref_gdn_s,       "%s forced rollback GDN S-state NOT 0-ULP exact", tag);
    Q4_EXPECT_MSG(rb_gdn_conv == ref_gdn_conv, "%s forced rollback GDN conv1d NOT 0-ULP exact", tag);
    Q4_EXPECT_MSG(rb_ple_conv == ref_ple_conv, "%s forced rollback PLE conv1d NOT 0-ULP exact", tag);
    Q4_EXPECT_MSG(rb_qsa_tail == ref_qsa_tail, "%s forced rollback QSA tail NOT 0-ULP exact", tag);

    DecodeStepOutput post_rb{};
    Q4_EXPECT_MSG(is_ok(sched.step_decode(&after1_next, 1u, &post_rb, true, &err)),
                  "%s post-rollback step failed: %s", tag, err.c_str());
    std::vector<float> rb_logits;
    Q4_EXPECT(is_ok(sched.read_last_logits(0u, &rb_logits, &err)));

    const bool eq_logits = (rb_logits.size() == kVocabSize && ref_logits.size() == kVocabSize &&
                            std::memcmp(rb_logits.data(), ref_logits.data(), kVocabSize * sizeof(float)) == 0);
    Q4_EXPECT_MSG(eq_logits, "%s post-rollback logits NOT 0-ULP exact (memcmp != 0)", tag);
    std::printf("  [%s] Forced-Rejection Rollback 0-ULP: %s (memcmp==%d)\n",
                tag, eq_logits ? "PASS" : "FAIL", eq_logits ? 0 : 1);
}

void run_greedy_parity_check(DecodeScheduler& sched,
                             const char* tag,
                             uint32_t gen_tokens,
                             bool check_m3) {
    std::string err;
    std::vector<uint32_t> m1_ref, m2_gen, m3_gen;
    {
        MtpOrchestrator mtp1;
        mtp1.init(&sched, 0u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp1.generate(kPromptParityPrefix, gen_tokens, false, &m1_ref, &err)),
                      "%s M=1 parity generate failed: %s", tag, err.c_str());
    }
    {
        MtpOrchestrator mtp2;
        mtp2.init(&sched, 1u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp2.generate(kPromptParityPrefix, gen_tokens, false, &m2_gen, &err)),
                      "%s M=2 parity generate failed: %s", tag, err.c_str());
        Q4_EXPECT_MSG(m2_gen == m1_ref, "%s M=2 greedy tokens diverged from M=1!", tag);
        std::printf("  [%s] M=2 Greedy Parity vs M=1: %s (%zu/%zu exact, accept=%.1f%%)\n",
                    tag, (m2_gen == m1_ref) ? "PASS" : "FAIL",
                    m2_gen.size(), m1_ref.size(), mtp2.stats().draft_acceptance_rate() * 100.0);
    }
    if (check_m3) {
        MtpOrchestrator mtp3;
        mtp3.init(&sched, 2u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp3.generate(kPromptParityPrefix, gen_tokens, false, &m3_gen, &err)),
                      "%s M=3 parity generate failed: %s", tag, err.c_str());
        Q4_EXPECT_MSG(m3_gen == m1_ref, "%s M=3 greedy tokens diverged from M=1!", tag);
        std::printf("  [%s] M=3 Greedy Parity vs M=1: %s (%zu/%zu exact, accept=%.1f%%)\n",
                    tag, (m3_gen == m1_ref) ? "PASS" : "FAIL",
                    m3_gen.size(), m1_ref.size(), mtp3.stats().draft_acceptance_rate() * 100.0);
    }
}

GateRow run_steady_state_sweep(DecodeScheduler& sched,
                               const std::string& profile,
                               const std::string& config,
                               const std::vector<uint32_t>& prompt,
                               uint32_t m_val,
                               uint32_t warmup_tokens,
                               uint32_t timed_tokens) {
    GateRow row{};
    row.profile = profile;
    row.config  = config;
    row.m_val   = m_val;

    std::string err;
    Q4_EXPECT_MSG(is_ok(sched.reset_sequence(&err)), "%s %s M=%u reset_sequence failed: %s",
                  profile.c_str(), config.c_str(), m_val, err.c_str());

    const uint32_t mtp_depth = (m_val > 1u) ? (m_val - 1u) : 0u;
    MtpOrchestrator mtp;
    mtp.init(&sched, mtp_depth, /*greedy=*/true, /*temperature=*/0.0f);

    DecodeStepOutput prompt_out{};
    for (uint32_t tok : prompt) {
        Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &prompt_out, true, &err)),
                      "%s %s M=%u prompt step failed: %s",
                      profile.c_str(), config.c_str(), m_val, err.c_str());
    }
    uint32_t cur_tok = prompt_out.lm_out[0].argmax_id;

    uint32_t warmed = 0u;
    while (warmed < warmup_tokens) {
        MtpStepResult res{};
        Q4_EXPECT_MSG(is_ok(mtp.step(cur_tok, &res, &err)),
                      "%s %s M=%u warmup step failed: %s",
                      profile.c_str(), config.c_str(), m_val, err.c_str());
        if (!res.emitted_tokens.empty()) {
            cur_tok = res.emitted_tokens.back();
            warmed += static_cast<uint32_t>(res.emitted_tokens.size());
        } else {
            break;
        }
    }

    sched.reset_telemetry();
    mtp.reset_stats();

    uint32_t generated = 0u;
    uint32_t rounds = 0u;
    const auto t0 = std::chrono::steady_clock::now();
    while (generated < timed_tokens) {
        MtpStepResult res{};
        Q4_EXPECT_MSG(is_ok(mtp.step(cur_tok, &res, &err)),
                      "%s %s M=%u timed step failed: %s",
                      profile.c_str(), config.c_str(), m_val, err.c_str());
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

    row.tok_s          = (elapsed_ms > 0.0) ? (static_cast<double>(generated) * 1000.0 / elapsed_ms) : 0.0;
    row.step_ms        = (rounds > 0u) ? (elapsed_ms / static_cast<double>(rounds)) : tel.avg_step_ms;
    row.gpu_ms         = tel.pure_gpu_ms;
    row.cpu_moe_ms     = tel.cpu_compute_ms;
    row.gpu_wait_ms    = tel.gpu_wait_ms;
    row.engram_ms      = tel.engram_wait_ms;
    row.promo_ms       = tel.promo_ms;
    row.l2_l39_hit_pct = 100.0 * tel.l2_l39_vram_hit_rate;
    row.promo_dma      = tel.promo_ram_dma_count;
    row.promo_nvme     = tel.promo_nvme_count;
    row.disk_miss      = tel.total_disk_misses;
    row.total_routes   = tel.total_vram_hits + tel.total_cpu_misses + tel.total_disk_misses;
    row.entry_bnd_miss = tel.entry_boundary_cpu_misses;
    row.exit_ram45     = tel.exit_boundary_ram4p5_hits;
    row.hq2_viol       = tel.hq2_promo_violations;
    row.dyn_allocs     = tel.dynamic_vk_allocs;
    row.wd_moe         = tel.moe_watchdog_trips;
    row.wd_engram      = tel.engram_watchdog_trips;
    row.vm_swap_kib    = tel.process_vm_swap_kib;
    row.max_wl_blk_ms  = tel.max_wayland_block_ms;
    row.ram_4p5_slots  = tel.ram_4p5_active_slots;
    return row;
}

void assert_optc_headless_row(const GateRow& r, bool strict_perf_env, bool require_lfu_swaps) {
    Q4_EXPECT_MSG(r.ram_4p5_slots == 2000u,
                  "%s %s M=%u: ram_4p5_active_slots=%u != 2000",
                  r.profile.c_str(), r.config.c_str(), r.m_val, r.ram_4p5_slots);
    Q4_EXPECT_MSG(r.entry_bnd_miss == 0ULL,
                  "%s %s M=%u: entry_boundary_cpu_misses=%llu != 0",
                  r.profile.c_str(), r.config.c_str(), r.m_val, static_cast<unsigned long long>(r.entry_bnd_miss));
    Q4_EXPECT_MSG(r.disk_miss == 0ULL,
                  "%s %s M=%u: total_disk_misses=%llu != 0",
                  r.profile.c_str(), r.config.c_str(), r.m_val, static_cast<unsigned long long>(r.disk_miss));
    Q4_EXPECT_MSG(r.promo_nvme == 0ULL,
                  "%s %s M=%u: promo_nvme_count=%llu != 0",
                  r.profile.c_str(), r.config.c_str(), r.m_val, static_cast<unsigned long long>(r.promo_nvme));
    Q4_EXPECT_MSG(r.hq2_viol == 0ULL,
                  "%s %s M=%u: hq2_promo_violations=%llu != 0",
                  r.profile.c_str(), r.config.c_str(), r.m_val, static_cast<unsigned long long>(r.hq2_viol));
    Q4_EXPECT_MSG(r.dyn_allocs == 0ULL,
                  "%s %s M=%u: dynamic_vk_allocs=%llu != 0",
                  r.profile.c_str(), r.config.c_str(), r.m_val, static_cast<unsigned long long>(r.dyn_allocs));
    Q4_EXPECT_MSG(r.wd_moe == 0ULL && r.wd_engram == 0ULL,
                  "%s %s M=%u: watchdog trips (%llu,%llu) != (0,0)",
                  r.profile.c_str(), r.config.c_str(), r.m_val,
                  static_cast<unsigned long long>(r.wd_moe),
                  static_cast<unsigned long long>(r.wd_engram));
    const double min_hit_pct = require_lfu_swaps ? 35.0 : 48.0;
    Q4_EXPECT_MSG(r.l2_l39_hit_pct >= min_hit_pct,
                  "%s %s M=%u: l2_l39_vram_hit_rate=%.2f%% < %.2f%%",
                  r.profile.c_str(), r.config.c_str(), r.m_val, r.l2_l39_hit_pct, min_hit_pct);
    if (require_lfu_swaps) {
        Q4_EXPECT_MSG(r.promo_dma > 0ULL,
                      "%s %s M=%u: expected promo_ram_dma_count > 0 on domain-shifted prompt, got 0",
                      r.profile.c_str(), r.config.c_str(), r.m_val);
    }
    if (r.vm_swap_kib > 0ULL) {
        if (strict_perf_env) {
            Q4_EXPECT_MSG(r.vm_swap_kib == 0ULL,
                          "%s %s M=%u: process_vm_swap_kib=%llu != 0 in strict Headless TTY",
                          r.profile.c_str(), r.config.c_str(), r.m_val, static_cast<unsigned long long>(r.vm_swap_kib));
        } else {
            std::printf("  [WARN] %s %s M=%u: process_vm_swap_kib=%llu KiB (warn-only on desktop)\n",
                        r.profile.c_str(), r.config.c_str(), r.m_val, static_cast<unsigned long long>(r.vm_swap_kib));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool quick_mode = false;
    bool force_hl264 = false;
    uint32_t lfu_tokens_override = 0u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick_mode = true;
        } else if (std::strcmp(argv[i], "--force-hl264") == 0) {
            force_hl264 = true;
        } else if (std::strcmp(argv[i], "--lfu-tokens") == 0 && i + 1 < argc) {
            lfu_tokens_override = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    const uint32_t warmup_tokens = quick_mode ? 2u : 4u;
    const uint32_t ab_tokens     = quick_mode ? 16u : 64u;
    const uint32_t lfu_tokens    = (lfu_tokens_override > 0u) ? lfu_tokens_override
                                                              : (quick_mode ? 64u : 128u);

    std::printf("=== Milestone 1F: Isolated Allocator A/B & 50 tok/s Gate ===\n");
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    // Check required real-weight model & manifest files
    {
        std::ifstream fq(kRealQ4kPath, std::ios::binary);
        std::ifstream fm(kOptCHq3Manifest, std::ios::binary);
        if (!fq.good() || !fm.good()) {
            std::fprintf(stderr, "[ERROR] Missing required model (%s) or manifest (%s)\n",
                         kRealQ4kPath, kOptCHq3Manifest);
            return 1;
        }
    }

    const GpuDpmStatus dpm = query_live_gpu_dpm();
    const char* wayland_env = std::getenv("WAYLAND_DISPLAY");
    const char* x11_env     = std::getenv("DISPLAY");
    const bool wayland_active = (wayland_env != nullptr && wayland_env[0] != '\0');
    const bool x11_active     = (x11_env != nullptr && x11_env[0] != '\0');
    constexpr uint64_t kHeadlessTtyMemAvailThreshKib = 13500ULL * 1024ULL; // 13.5 GiB
    const uint64_t host_mem_avail_kib = query_mem_available_kib();
    const bool has_headless_ram_headroom = (host_mem_avail_kib >= kHeadlessTtyMemAvailThreshKib);
    const bool strict_perf_env = (!wayland_active && !x11_active && has_headless_ram_headroom);

    std::printf("  Environment: DRM=%s perf=%s sclk=[%s] mclk=[%s] WAYLAND=%s DISPLAY=%s MemAvail=%.2fGiB (strict_perf_env=%s)\n",
                dpm.drm_device_path.c_str(),
                dpm.perf_level.c_str(),
                dpm.sclk_active.c_str(),
                dpm.mclk_active.c_str(),
                wayland_active ? wayland_env : "<unset>",
                x11_active ? x11_env : "<unset>",
                static_cast<double>(host_mem_avail_kib) / (1024.0 * 1024.0),
                strict_perf_env ? "YES" : "NO");
    std::printf("  Config: ab_tokens=%u lfu_tokens=%u warmup=%u quick=%s force_hl264=%s\n",
                ab_tokens, lfu_tokens, warmup_tokens,
                quick_mode ? "true" : "false",
                force_hl264 ? "true" : "false");
    std::fflush(stdout);

    std::vector<GateRow> rows;

    // ========================================================================
    // Phase 1 — Headless 32k Isolated A/B (manifest OFF vs OptC-HQ3 LFU OFF vs LFU ON)
    // ========================================================================
    std::printf("\n--- Phase 1: Headless 32k Isolated A/B ---\n");
    std::fflush(stdout);
    {
        // 1A: manifest OFF
        {
            DecodeScheduler sched;
            std::string err;
            auto ip = make_init_params(Q4RuntimeProfile::HEADLESS_32K, 2u, false, false, strict_perf_env);
            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL32 manifest OFF init failed: %s", err.c_str());
            if (sched.is_initialized()) {
                rows.push_back(run_steady_state_sweep(sched, "HL 32k", "manifest OFF", kPromptProse, 1u, warmup_tokens, ab_tokens));
                rows.push_back(run_steady_state_sweep(sched, "HL 32k", "manifest OFF", kPromptProse, 2u, warmup_tokens, ab_tokens));
                sched.shutdown();
            }
            std::fflush(stdout);
        }
        // 1B: Option C-HQ3 LFU OFF
        {
            DecodeScheduler sched;
            std::string err;
            auto ip = make_init_params(Q4RuntimeProfile::HEADLESS_32K, 2u, true, false, strict_perf_env);
            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL32 OptC-HQ3 LFU OFF init failed: %s", err.c_str());
            if (sched.is_initialized()) {
                Q4_EXPECT_MSG(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                              "HL32 LFU OFF: verify_ert_hybrid_invariants failed");
                Q4_EXPECT_MSG(sched.telemetry().ram_4p5_active_slots == 2000u,
                              "HL32 LFU OFF: ram_4p5_active_slots=%u != 2000", sched.telemetry().ram_4p5_active_slots);
                GateRow r1 = run_steady_state_sweep(sched, "HL 32k", "OptC-HQ3 LFU OFF", kPromptProse, 1u, warmup_tokens, ab_tokens);
                GateRow r2 = run_steady_state_sweep(sched, "HL 32k", "OptC-HQ3 LFU OFF", kPromptProse, 2u, warmup_tokens, ab_tokens);
                assert_optc_headless_row(r1, strict_perf_env, false);
                assert_optc_headless_row(r2, strict_perf_env, false);
                rows.push_back(r1);
                rows.push_back(r2);
                sched.shutdown();
            }
            std::fflush(stdout);
        }
        // 1C: Option C-HQ3 LFU ON
        {
            DecodeScheduler sched;
            std::string err;
            auto ip = make_init_params(Q4RuntimeProfile::HEADLESS_32K, 2u, true, true, strict_perf_env);
            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL32 OptC-HQ3 LFU ON init failed: %s", err.c_str());
            if (sched.is_initialized()) {
                Q4_EXPECT_MSG(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                              "HL32 LFU ON: verify_ert_hybrid_invariants failed at boot");
                Q4_EXPECT_MSG(sched.telemetry().ram_4p5_active_slots == 2000u,
                              "HL32 LFU ON: ram_4p5_active_slots=%u != 2000", sched.telemetry().ram_4p5_active_slots);

                // Forced-rejection rollback 0-ULP & M=2 greedy parity vs M=1 (pre-swap untouched boot ERT)
                run_forced_rejection_rollback_check(sched, "HL32 LFU ON");
                run_greedy_parity_check(sched, "HL32 LFU ON", 10u, /*check_m3=*/false);

                GateRow r1 = run_steady_state_sweep(sched, "HL 32k", "OptC-HQ3 LFU ON", kPromptProse, 1u, warmup_tokens, ab_tokens);
                GateRow r2 = run_steady_state_sweep(sched, "HL 32k", "OptC-HQ3 LFU ON", kPromptProse, 2u, warmup_tokens, ab_tokens);
                GateRow r2_ds = run_steady_state_sweep(sched, "HL 32k", "OptC-HQ3 LFU(DS)", kPromptDomainShift, 2u, warmup_tokens, lfu_tokens);

                Q4_EXPECT_MSG(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                              "HL32 LFU ON: verify_ert_hybrid_invariants failed after swaps");
                assert_optc_headless_row(r1, strict_perf_env, false);
                assert_optc_headless_row(r2, strict_perf_env, false);
                assert_optc_headless_row(r2_ds, strict_perf_env, /*require_lfu_swaps=*/true);
                rows.push_back(r1);
                rows.push_back(r2);
                rows.push_back(r2_ds);
                sched.shutdown();
            }
            std::fflush(stdout);
        }
    }

    // ========================================================================
    // Phase 2 — Headless 264k Isolated A/B & >= 50.0 tok/s Milestone Gate
    // ========================================================================
    std::printf("\n--- Phase 2: Headless 264k Isolated A/B & >= 50.0 tok/s Gate ---\n");
    std::fflush(stdout);
    if (strict_perf_env || force_hl264) {
        GateRow hl264_off_m1{}, hl264_off_m2{};
        GateRow hl264_lfu_off_m1{}, hl264_lfu_off_m2{};
        GateRow hl264_lfu_on_m1{}, hl264_lfu_on_m2{};

        // 2A: manifest OFF
        {
            DecodeScheduler sched;
            std::string err;
            auto ip = make_init_params(Q4RuntimeProfile::HEADLESS_264K, 2u, false, false, strict_perf_env);
            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL264 manifest OFF init failed: %s", err.c_str());
            if (sched.is_initialized()) {
                hl264_off_m1 = run_steady_state_sweep(sched, "HL 264k", "manifest OFF", kPromptProse, 1u, warmup_tokens, ab_tokens);
                hl264_off_m2 = run_steady_state_sweep(sched, "HL 264k", "manifest OFF", kPromptProse, 2u, warmup_tokens, ab_tokens);
                GateRow r3   = run_steady_state_sweep(sched, "HL 264k", "manifest OFF", kPromptProse, 3u, warmup_tokens, ab_tokens);
                rows.push_back(hl264_off_m1);
                rows.push_back(hl264_off_m2);
                rows.push_back(r3);
                sched.shutdown();
            }
            std::fflush(stdout);
        }

        // 2B: Option C-HQ3 LFU OFF
        {
            DecodeScheduler sched;
            std::string err;
            auto ip = make_init_params(Q4RuntimeProfile::HEADLESS_264K, 2u, true, false, strict_perf_env);
            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL264 OptC-HQ3 LFU OFF init failed: %s", err.c_str());
            if (sched.is_initialized()) {
                Q4_EXPECT_MSG(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                              "HL264 LFU OFF: verify_ert_hybrid_invariants failed");
                Q4_EXPECT_MSG(sched.telemetry().ram_4p5_active_slots == 2000u,
                              "HL264 LFU OFF: ram_4p5_active_slots=%u != 2000", sched.telemetry().ram_4p5_active_slots);

                run_forced_rejection_rollback_check(sched, "HL264 LFU OFF");
                run_greedy_parity_check(sched, "HL264 LFU OFF", quick_mode ? 12u : 24u, /*check_m3=*/true);

                hl264_lfu_off_m1 = run_steady_state_sweep(sched, "HL 264k", "OptC-HQ3 LFU OFF", kPromptProse, 1u, warmup_tokens, ab_tokens);
                hl264_lfu_off_m2 = run_steady_state_sweep(sched, "HL 264k", "OptC-HQ3 LFU OFF", kPromptProse, 2u, warmup_tokens, ab_tokens);
                GateRow r3       = run_steady_state_sweep(sched, "HL 264k", "OptC-HQ3 LFU OFF", kPromptProse, 3u, warmup_tokens, ab_tokens);
                assert_optc_headless_row(hl264_lfu_off_m1, strict_perf_env, false);
                assert_optc_headless_row(hl264_lfu_off_m2, strict_perf_env, false);
                assert_optc_headless_row(r3, strict_perf_env, false);
                rows.push_back(hl264_lfu_off_m1);
                rows.push_back(hl264_lfu_off_m2);
                rows.push_back(r3);
                sched.shutdown();
            }
            std::fflush(stdout);
        }

        // 2C: Option C-HQ3 LFU ON
        {
            DecodeScheduler sched;
            std::string err;
            auto ip = make_init_params(Q4RuntimeProfile::HEADLESS_264K, 2u, true, true, strict_perf_env);
            Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL264 OptC-HQ3 LFU ON init failed: %s", err.c_str());
            if (sched.is_initialized()) {
                Q4_EXPECT_MSG(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                              "HL264 LFU ON: verify_ert_hybrid_invariants failed at boot");
                Q4_EXPECT_MSG(sched.telemetry().ram_4p5_active_slots == 2000u,
                              "HL264 LFU ON: ram_4p5_active_slots=%u != 2000", sched.telemetry().ram_4p5_active_slots);

                run_forced_rejection_rollback_check(sched, "HL264 LFU ON");
                run_greedy_parity_check(sched, "HL264 LFU ON", 10u, /*check_m3=*/true);

                hl264_lfu_on_m1 = run_steady_state_sweep(sched, "HL 264k", "OptC-HQ3 LFU ON", kPromptProse, 1u, warmup_tokens, ab_tokens);
                hl264_lfu_on_m2 = run_steady_state_sweep(sched, "HL 264k", "OptC-HQ3 LFU ON", kPromptProse, 2u, warmup_tokens, ab_tokens);
                GateRow r3      = run_steady_state_sweep(sched, "HL 264k", "OptC-HQ3 LFU ON", kPromptProse, 3u, warmup_tokens, ab_tokens);
                GateRow r2_ds   = run_steady_state_sweep(sched, "HL 264k", "OptC-HQ3 LFU(DS)", kPromptDomainShift, 2u, warmup_tokens, lfu_tokens);

                Q4_EXPECT_MSG(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                              "HL264 LFU ON: verify_ert_hybrid_invariants failed after swaps");
                assert_optc_headless_row(hl264_lfu_on_m1, strict_perf_env, false);
                assert_optc_headless_row(hl264_lfu_on_m2, strict_perf_env, false);
                assert_optc_headless_row(r3, strict_perf_env, false);
                assert_optc_headless_row(r2_ds, strict_perf_env, /*require_lfu_swaps=*/true);
                rows.push_back(hl264_lfu_on_m1);
                rows.push_back(hl264_lfu_on_m2);
                rows.push_back(r3);
                rows.push_back(r2_ds);
                sched.shutdown();
            }
            std::fflush(stdout);
        }

        // Phase 2 A/B & >= 50.0 tok/s Milestone Gate
        const bool lfu_off_beats_hit = (hl264_lfu_off_m2.l2_l39_hit_pct > hl264_off_m2.l2_l39_hit_pct);
        const bool lfu_off_beats_tps = (hl264_lfu_off_m2.tok_s > hl264_off_m2.tok_s);
        const bool lfu_on_beats_hit  = (hl264_lfu_on_m2.l2_l39_hit_pct > hl264_off_m2.l2_l39_hit_pct);
        const bool lfu_on_beats_tps  = (hl264_lfu_on_m2.tok_s > hl264_off_m2.tok_s);

        Q4_EXPECT_MSG(lfu_off_beats_hit, "HL264 OptC-HQ3 LFU OFF hit%% (%.2f) did not beat manifest OFF (%.2f)",
                      hl264_lfu_off_m2.l2_l39_hit_pct, hl264_off_m2.l2_l39_hit_pct);
        Q4_EXPECT_MSG(lfu_on_beats_hit, "HL264 OptC-HQ3 LFU ON hit%% (%.2f) did not beat manifest OFF (%.2f)",
                      hl264_lfu_on_m2.l2_l39_hit_pct, hl264_off_m2.l2_l39_hit_pct);

        if (strict_perf_env) {
            Q4_EXPECT_MSG(lfu_off_beats_tps, "HL264 OptC-HQ3 LFU OFF M=2 tok/s (%.2f) <= manifest OFF (%.2f)",
                          hl264_lfu_off_m2.tok_s, hl264_off_m2.tok_s);
            Q4_EXPECT_MSG(lfu_on_beats_tps, "HL264 OptC-HQ3 LFU ON M=2 tok/s (%.2f) <= manifest OFF (%.2f)",
                          hl264_lfu_on_m2.tok_s, hl264_off_m2.tok_s);
            Q4_EXPECT_MSG(hl264_lfu_off_m1.tok_s >= 40.0,
                          "HL 264k LFU OFF M=1 tok/s=%.2f < 40.0 gate", hl264_lfu_off_m1.tok_s);
            Q4_EXPECT_MSG(hl264_lfu_off_m2.tok_s >= 50.0,
                          "HL 264k LFU OFF M=2 tok/s=%.2f < 50.0 gate", hl264_lfu_off_m2.tok_s);
            Q4_EXPECT_MSG(hl264_lfu_on_m1.tok_s >= 40.0,
                          "HL 264k LFU ON M=1 tok/s=%.2f < 40.0 gate", hl264_lfu_on_m1.tok_s);
            Q4_EXPECT_MSG(hl264_lfu_on_m2.tok_s >= 50.0,
                          "HL 264k LFU ON M=2 tok/s=%.2f < 50.0 gate", hl264_lfu_on_m2.tok_s);
        } else {
            std::printf("  [WARN] Non-strict desktop env: HL 264k speed gates are warn-only "
                        "(LFU OFF M=1 %.2f / M=2 %.2f tok/s; LFU ON M=1 %.2f / M=2 %.2f tok/s; manifest OFF M=2 %.2f tok/s)\n",
                        hl264_lfu_off_m1.tok_s, hl264_lfu_off_m2.tok_s,
                        hl264_lfu_on_m1.tok_s, hl264_lfu_on_m2.tok_s,
                        hl264_off_m2.tok_s);
        }
    } else {
        std::printf("  [WARN] Skipping Phase 2 (HEADLESS_264K) under live desktop "
                    "(WAYLAND=%s DISPLAY=%s MemAvail=%.2f GiB < 13.5 GiB; run in Headless TTY or pass --force-hl264)\n",
                    wayland_active ? "set" : "unset",
                    x11_active ? "set" : "unset",
                    static_cast<double>(host_mem_avail_kib) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }

    // ========================================================================
    // Phase 3 — Wayland 32k Ranked RAM & TDR Budget Gate (Option C-HQ3)
    // ========================================================================
    std::printf("\n--- Phase 3: Wayland 32k Ranked RAM & TDR Budget Gate ---\n");
    std::fflush(stdout);
    {
        DecodeScheduler sched;
        std::string err;
        auto ip = make_init_params(Q4RuntimeProfile::WAYLAND_32K, 0u, true, false, strict_perf_env);
        Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "WL32 OptC-HQ3 init failed: %s", err.c_str());
        if (sched.is_initialized()) {
            Q4_EXPECT_MSG(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                          "WL32 OptC-HQ3: verify_ert_hybrid_invariants failed");

            // Verify 512/512 L38-L39 resident at 4.5-bpw (0 LOC_DISK_ONLY on L38-L39)
            uint32_t exit_bnd_4p5_resident = 0u;
            for (uint32_t l = 38u; l <= 39u; ++l) {
                for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                    const Q4ErtEntry& ent = sched.ert_table().entry(l, e);
                    if (ert_get_tier(ent) != Q4ExpertTier::LOC_DISK_ONLY && ert_get_format_id(ent) == 0u) {
                        ++exit_bnd_4p5_resident;
                    }
                }
            }
            Q4_EXPECT_MSG(exit_bnd_4p5_resident == 512u,
                          "WL32 OptC-HQ3: expected 512/512 L38-L39 resident at 4.5-bpw, got %u/512",
                          exit_bnd_4p5_resident);

            GateRow wl = run_steady_state_sweep(sched, "WL 32k", "OptC-HQ3", kPromptProse, 1u, warmup_tokens, ab_tokens);
            const double disk_miss_rate_pct =
                (wl.total_routes > 0ULL) ? (100.0 * static_cast<double>(wl.disk_miss) / static_cast<double>(wl.total_routes)) : 0.0;

            Q4_EXPECT_MSG(wl.entry_bnd_miss == 0ULL,
                          "WL32 OptC-HQ3: entry_boundary_cpu_misses=%llu != 0",
                          static_cast<unsigned long long>(wl.entry_bnd_miss));
            Q4_EXPECT_MSG(disk_miss_rate_pct <= 12.0,
                          "WL32 OptC-HQ3: LOC_DISK_ONLY miss rate=%.2f%% > 12.0%% (%llu / %llu)",
                          disk_miss_rate_pct,
                          static_cast<unsigned long long>(wl.disk_miss),
                          static_cast<unsigned long long>(wl.total_routes));
            Q4_EXPECT_MSG(wl.hq2_viol == 0ULL,
                          "WL32 OptC-HQ3: hq2_promo_violations=%llu != 0",
                          static_cast<unsigned long long>(wl.hq2_viol));
            Q4_EXPECT_MSG(wl.dyn_allocs == 0ULL,
                          "WL32 OptC-HQ3: dynamic_vk_allocs=%llu != 0",
                          static_cast<unsigned long long>(wl.dyn_allocs));
            Q4_EXPECT_MSG(wl.wd_moe == 0ULL && wl.wd_engram == 0ULL,
                          "WL32 OptC-HQ3: watchdog trips (%llu,%llu) != (0,0)",
                          static_cast<unsigned long long>(wl.wd_moe),
                          static_cast<unsigned long long>(wl.wd_engram));

            if (strict_perf_env) {
                Q4_EXPECT_MSG(wl.max_wl_blk_ms <= 12.0,
                              "WL32 OptC-HQ3: max_wayland_block_ms=%.2f ms > 12.0 ms TDR gate",
                              wl.max_wl_blk_ms);
            } else if (wl.max_wl_blk_ms > 12.0) {
                std::printf("  [WARN] WL32 OptC-HQ3: max_wayland_block_ms=%.2f ms > 12.0 ms (warn-only under active desktop compositor)\n",
                            wl.max_wl_blk_ms);
            }

            std::printf("  [WL 32k OptC-HQ3] L38-L39 4.5-bpw resident=%u/512 | disk_miss_rate=%.2f%% (%llu/%llu <= 12.0%%) | max_block_ms=%.2f ms\n",
                        exit_bnd_4p5_resident,
                        disk_miss_rate_pct,
                        static_cast<unsigned long long>(wl.disk_miss),
                        static_cast<unsigned long long>(wl.total_routes),
                        wl.max_wl_blk_ms);
            rows.push_back(wl);
            sched.shutdown();
        }
        std::fflush(stdout);
    }

    // ========================================================================
    // Aligned Summary Table
    // ========================================================================
    std::printf("\n=== Milestone 1F Isolated A/B Summary Table ===\n");
    std::printf("| %-7s | %-16s | M |  tok/s | step_ms | gpu_ms | cpu_moe_ms | gpu_wait_ms | engram_ms | promo_ms | L2..39_hit%% | promo_dma | promo_nvme | disk_miss | entry_bnd_miss | exit_ram45 | vm_swap_KiB |\n",
                "Profile", "Config");
    std::printf("|---------|------------------|---|--------|---------|--------|------------|-------------|-----------|----------|-------------|-----------|------------|-----------|----------------|------------|-------------|\n");
    for (const auto& r : rows) {
        std::printf("| %-7s | %-16s | %u | %6.2f | %7.2f | %6.2f | %10.2f | %11.2f | %9.3f | %8.3f | %10.2f%% | %9llu | %10llu | %9llu | %14llu | %10llu | %11llu |\n",
                    r.profile.c_str(),
                    r.config.c_str(),
                    r.m_val,
                    r.tok_s,
                    r.step_ms,
                    r.gpu_ms,
                    r.cpu_moe_ms,
                    r.gpu_wait_ms,
                    r.engram_ms,
                    r.promo_ms,
                    r.l2_l39_hit_pct,
                    static_cast<unsigned long long>(r.promo_dma),
                    static_cast<unsigned long long>(r.promo_nvme),
                    static_cast<unsigned long long>(r.disk_miss),
                    static_cast<unsigned long long>(r.entry_bnd_miss),
                    static_cast<unsigned long long>(r.exit_ram45),
                    static_cast<unsigned long long>(r.vm_swap_kib));
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "\n[1F GATE] FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    std::printf("\n[1F GATE] ALL Milestone 1F Isolated A/B & Gate Assertions PASSED (strict_perf_env=%s)\n",
                strict_perf_env ? "YES" : "NO");
    return 0;
}
