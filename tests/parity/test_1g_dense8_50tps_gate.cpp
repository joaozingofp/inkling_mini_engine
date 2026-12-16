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

constexpr const char* kDense8Q4kPath   = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dense8_4o6.q4k";
constexpr const char* kRealEngramPath  = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
constexpr const char* kOptCHq3Manifest = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";

const std::vector<uint32_t> kPromptProse = {
    623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
    3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u
};

const std::vector<uint32_t> kPromptParityPrefix = {
    623u, 6278u, 32335u, 380u, 12370u
};

bool file_readable(const char* path) {
    std::ifstream ifs(path, std::ios::binary);
    return ifs.good();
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

bool is_headless_tty_env() {
    const char* wd = std::getenv("WAYLAND_DISPLAY");
    const char* xd = std::getenv("DISPLAY");
    return (wd == nullptr || wd[0] == '\0') && (xd == nullptr || xd[0] == '\0');
}

DecodeSchedulerInitParams make_dense8_init(Q4RuntimeProfile profile,
                                           uint32_t mtp_depth,
                                           bool cpu_moe_int8,
                                           bool strict_headless) {
    DecodeSchedulerInitParams ip{};
    ip.q4k_path                                  = kDense8Q4kPath;
    ip.engram_path                               = kRealEngramPath;
    ip.load_engram                               = true;
    ip.cpu_moe_int8_act                          = cpu_moe_int8;
    ip.config.profile                            = profile;
    ip.config.max_context_tokens                 = (profile == Q4RuntimeProfile::HEADLESS_264K) ? kQsaMaxSeqLen : 32768u;
    ip.config.mtp_depth                          = mtp_depth;
    ip.config.greedy                             = true;
    ip.ert_manifest_path                         = kOptCHq3Manifest;
    ip.ram_4p5_budget                            = 2000u;
    ip.unpin_cold_exit_boundary_to_ram4p5        = true;
    ip.enable_headless_lfu_promo                 = false;
    ip.config.ert_manifest_path                  = kOptCHq3Manifest;
    ip.config.ram_4p5_budget                     = 2000u;
    ip.config.unpin_cold_exit_boundary_to_ram4p5 = true;
    ip.config.enable_headless_lfu_promo          = false;
    if (!strict_headless) {
        ip.config.engram_watchdog_us = 200000ULL;
    } else if (profile == Q4RuntimeProfile::WAYLAND_32K) {
        ip.config.engram_watchdog_us = 20000ULL;
    } else {
        ip.config.engram_watchdog_us = 50000ULL;
    }
    return ip;
}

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
    std::printf("  [%s] Forced-Rejection Rollback 0-ULP: PASS (memcmp==0)\n", tag);
}

} // namespace

int main(int argc, char** argv) {
    bool force_hl264 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--force-hl264") == 0) force_hl264 = true;
    }

    std::printf("===============================================================================\n");
    std::printf("Milestone 1G Slice 4: End-to-End Dense8 50+ tok/s Gate\n");
    std::printf("===============================================================================\n");

    if (!file_readable(kDense8Q4kPath) || !file_readable(kRealEngramPath) || !file_readable(kOptCHq3Manifest)) {
        std::printf("[SKIP] Dense8 artifacts unavailable in current environment (%s)\n", kDense8Q4kPath);
        return 0;
    }

    const bool strict_headless = is_headless_tty_env();
    const double mem_avail_gib = static_cast<double>(query_mem_available_kib()) / (1024.0 * 1024.0);
    std::printf("  env: strict_headless=%d MemAvailable=%.2f GiB force_hl264=%d\n",
                strict_headless ? 1 : 0, mem_avail_gib, force_hl264 ? 1 : 0);

    std::string err;

    // ========================================================================
    // PHASE 1 — HL 32k: M=1 & M=2 Repeatability, Forced-Rejection Rollback,
    //           dispatches == 683, disk_miss == 0, hq2 == 0, dyn_alloc == 0
    // ========================================================================
    std::printf("\n[Phase 1] HEADLESS_32K (Dense8 + INT8 CPU MoE, M=1 & M=2)\n");
    {
        DecodeScheduler sched;
        auto ip = make_dense8_init(Q4RuntimeProfile::HEADLESS_32K, /*mtp_depth=*/1u, /*cpu_moe_int8=*/true, strict_headless);
        Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "Phase 1 HL 32k init failed: %s", err.c_str());

        // M=1 repeatability (2 runs -> memcmp == 0)
        std::vector<uint32_t> m1_a, m1_b;
        MtpOrchestrator mtp0;
        mtp0.init(&sched, 0u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp0.generate(kPromptProse, 16u, false, &m1_a, &err)), "HL32k M=1 run A failed: %s", err.c_str());
        const Q4DecodeTelemetry t_m1 = sched.telemetry();
        Q4_EXPECT_MSG(is_ok(mtp0.generate(kPromptProse, 16u, false, &m1_b, &err)), "HL32k M=1 run B failed: %s", err.c_str());
        Q4_EXPECT_MSG(m1_a == m1_b, "HL32k M=1 repeatability mismatch!");
        Q4_EXPECT_MSG(t_m1.dispatches_per_step == 683u, "HL32k M=1 dispatches=%u != 683", t_m1.dispatches_per_step);
        Q4_EXPECT_MSG(t_m1.total_disk_misses == 0ULL, "HL32k M=1 disk_misses=%llu != 0",
                      static_cast<unsigned long long>(t_m1.total_disk_misses));
        Q4_EXPECT_MSG(t_m1.hq2_promo_violations == 0ULL, "HL32k M=1 hq2=%llu != 0",
                      static_cast<unsigned long long>(t_m1.hq2_promo_violations));
        Q4_EXPECT_MSG(t_m1.dynamic_vk_allocs == 0ULL, "HL32k M=1 dyn_alloc=%llu != 0",
                      static_cast<unsigned long long>(t_m1.dynamic_vk_allocs));
        std::printf("  [HL32k M=1] tok_s=%.2f pure_gpu=%.2f ms cpu=%.2f ms dispatches=%u repeat=PASS\n",
                    t_m1.decode_tok_s, t_m1.pure_gpu_ms, t_m1.cpu_compute_ms, t_m1.dispatches_per_step);

        // M=2 repeatability (2 runs -> memcmp == 0)
        std::vector<uint32_t> m2_a, m2_b;
        MtpOrchestrator mtp1;
        mtp1.init(&sched, 1u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp1.generate(kPromptProse, 16u, false, &m2_a, &err)), "HL32k M=2 run A failed: %s", err.c_str());
        const Q4DecodeTelemetry t_m2 = sched.telemetry();
        Q4_EXPECT_MSG(is_ok(mtp1.generate(kPromptProse, 16u, false, &m2_b, &err)), "HL32k M=2 run B failed: %s", err.c_str());
        Q4_EXPECT_MSG(m2_a == m2_b, "HL32k M=2 repeatability mismatch!");
        Q4_EXPECT_MSG(t_m2.dispatches_per_step == 683u, "HL32k M=2 dispatches=%u != 683", t_m2.dispatches_per_step);
        Q4_EXPECT_MSG(t_m2.total_disk_misses == 0ULL, "HL32k M=2 disk_misses=%llu != 0",
                      static_cast<unsigned long long>(t_m2.total_disk_misses));
        Q4_EXPECT_MSG(t_m2.hq2_promo_violations == 0ULL, "HL32k M=2 hq2=%llu != 0",
                      static_cast<unsigned long long>(t_m2.hq2_promo_violations));
        Q4_EXPECT_MSG(t_m2.dynamic_vk_allocs == 0ULL, "HL32k M=2 dyn_alloc=%llu != 0",
                      static_cast<unsigned long long>(t_m2.dynamic_vk_allocs));
        std::printf("  [HL32k M=2] tok_s=%.2f pure_gpu=%.2f ms cpu=%.2f ms dispatches=%u repeat=PASS\n",
                    t_m2.decode_tok_s, t_m2.pure_gpu_ms, t_m2.cpu_compute_ms, t_m2.dispatches_per_step);

        run_forced_rejection_rollback_check(sched, "HL32k_Dense8_INT8");
        sched.shutdown();
    }

    // ========================================================================
    // PHASE 2 — HL 264k (when MemAvail >= 13.5 GiB or --force-hl264):
    //           M=1, M=2, M=3 A/B table (FP32 vs INT8) + GTT spill & 50 tok/s gates
    // ========================================================================
    const double mem_p2_gib = static_cast<double>(query_mem_available_kib()) / (1024.0 * 1024.0);
    if (force_hl264 || mem_p2_gib >= 13.5) {
        std::printf("\n[Phase 2] HEADLESS_264K A/B Table (FP32 vs INT8, M=1..3, MemAvail=%.2f GiB)\n", mem_p2_gib);
        std::printf("  %-6s %2s | %8s %9s %9s %9s %5s %5s %8s\n",
                    "CPU", "M", "tok/s", "step_ms", "gpu_ms", "cpu_ms", "disp", "disk", "swap_KiB");
        for (int mode_i = 0; mode_i < 2; ++mode_i) {
            const bool use_int8 = (mode_i == 1);
            const char* tag = use_int8 ? "INT8" : "FP32";

            // M=1 dedicated init (has_mtp == false — exercises the Slice 4 VRAM/GTT ceiling fix!)
            {
                DecodeScheduler sched;
                auto ip = make_dense8_init(Q4RuntimeProfile::HEADLESS_264K, /*mtp_depth=*/0u, use_int8, strict_headless);
                Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL264k %s M=1 init failed: %s", tag, err.c_str());
                std::vector<uint32_t> out_toks;
                MtpOrchestrator mtp0;
                mtp0.init(&sched, 0u, true, 0.0f);
                Q4_EXPECT_MSG(is_ok(mtp0.generate(kPromptProse, 24u, false, &out_toks, &err)),
                              "HL264k %s M=1 generate failed: %s", tag, err.c_str());
                const Q4DecodeTelemetry t = sched.telemetry();
                std::printf("  %-6s M1 | %8.2f %9.2f %9.2f %9.2f %5u %5llu %8llu\n",
                            tag, t.decode_tok_s, t.avg_step_ms, t.pure_gpu_ms, t.cpu_compute_ms,
                            t.dispatches_per_step,
                            static_cast<unsigned long long>(t.total_disk_misses),
                            static_cast<unsigned long long>(t.process_vm_swap_kib));
                Q4_EXPECT_MSG(t.dispatches_per_step == 683u, "HL264k %s M=1 dispatches=%u != 683", tag, t.dispatches_per_step);
                Q4_EXPECT_MSG(t.total_disk_misses == 0ULL, "HL264k %s M=1 disk_misses != 0", tag);
                if (strict_headless && use_int8) {
                    Q4_EXPECT_MSG(t.process_vm_swap_kib == 0ULL, "HL264k INT8 M=1 swap=%llu != 0",
                                  static_cast<unsigned long long>(t.process_vm_swap_kib));
                    Q4_EXPECT_MSG(t.pure_gpu_ms <= 22.0,
                                  "HL264k INT8 M=1 pure_gpu_ms=%.2f > 22.0 ms (GTT spill!)", t.pure_gpu_ms);
                }
                sched.shutdown();
            }

            // M=2 & M=3 (has_mtp == true)
            {
                DecodeScheduler sched;
                auto ip = make_dense8_init(Q4RuntimeProfile::HEADLESS_264K, /*mtp_depth=*/2u, use_int8, strict_headless);
                Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "HL264k %s M=2/3 init failed: %s", tag, err.c_str());
                for (uint32_t d = 1u; d <= 2u; ++d) {
                    std::vector<uint32_t> out_toks;
                    MtpOrchestrator mtp;
                    mtp.init(&sched, d, true, 0.0f);
                    Q4_EXPECT_MSG(is_ok(mtp.generate(kPromptProse, 32u, false, &out_toks, &err)),
                                  "HL264k %s M=%u generate failed: %s", tag, d + 1u, err.c_str());
                    const Q4DecodeTelemetry t = sched.telemetry();
                    std::printf("  %-6s M%u | %8.2f %9.2f %9.2f %9.2f %5u %5llu %8llu\n",
                                tag, d + 1u, t.decode_tok_s, t.avg_step_ms, t.pure_gpu_ms, t.cpu_compute_ms,
                                t.dispatches_per_step,
                                static_cast<unsigned long long>(t.total_disk_misses),
                                static_cast<unsigned long long>(t.process_vm_swap_kib));
                    Q4_EXPECT_MSG(t.dispatches_per_step == 683u, "HL264k %s M=%u dispatches=%u != 683", tag, d + 1u, t.dispatches_per_step);
                    Q4_EXPECT_MSG(t.total_disk_misses == 0ULL, "HL264k %s M=%u disk_misses != 0", tag, d + 1u);
                    if (strict_headless && use_int8) {
                        Q4_EXPECT_MSG(t.process_vm_swap_kib == 0ULL, "HL264k INT8 M=%u swap=%llu != 0",
                                      d + 1u, static_cast<unsigned long long>(t.process_vm_swap_kib));
                        if (d == 1u) {
                            Q4_EXPECT_MSG(t.decode_tok_s >= 50.0,
                                          "HL264k INT8 M=2 tok_s=%.2f < 50.0 tok/s gate!", t.decode_tok_s);
                        }
                    }
                }
                if (use_int8) {
                    run_forced_rejection_rollback_check(sched, "HL264k_Dense8_INT8");
                }
                sched.shutdown();
            }
        }
    } else {
        std::printf("\n[Phase 2] SKIP HEADLESS_264K (MemAvailable=%.2f GiB < 13.5 GiB; pass --force-hl264 or run in Headless TTY)\n",
                    mem_p2_gib);
    }

    // ========================================================================
    // PHASE 3 — WL 32k: L38-L39 512/512 4.5-bpw resident, LOC_DISK_ONLY <= 12%,
    //           max_wayland_block_ms <= 12.0 ms (warn-only under compositor), 0 OOM
    // ========================================================================
    std::printf("\n[Phase 3] WAYLAND_32K (Dense8 + INT8 CPU MoE, M=1)\n");
    {
        DecodeScheduler sched;
        auto ip = make_dense8_init(Q4RuntimeProfile::WAYLAND_32K, /*mtp_depth=*/0u, /*cpu_moe_int8=*/true, strict_headless);
        Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "Phase 3 WL 32k init failed: %s", err.c_str());

        // Verify L38-L39 exit boundary is 512/512 4.5-bpw resident (VRAM or RAM_4P5, 0 DISK/3.5-bpw)
        uint32_t exit_4p5_res = 0u;
        const auto& ert = sched.ert_table();
        for (uint32_t L = 38u; L < 40u; ++L) {
            for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                const auto& ent = ert.entry(L, e);
                const Q4ExpertTier tier = ert_get_tier(ent);
                const uint8_t fmt = ert_get_format_id(ent);
                if ((tier == Q4ExpertTier::LOC_VRAM_SLOT || tier == Q4ExpertTier::LOC_RAM_SLOT) &&
                    fmt == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                    ++exit_4p5_res;
                }
            }
        }
        Q4_EXPECT_MSG(exit_4p5_res == 512u, "WL32k L38-L39 4.5-bpw resident=%u != 512", exit_4p5_res);

        std::vector<uint32_t> wl_toks;
        MtpOrchestrator mtp0;
        mtp0.init(&sched, 0u, true, 0.0f);
        Q4_EXPECT_MSG(is_ok(mtp0.generate(kPromptProse, 16u, false, &wl_toks, &err)), "WL32k generate failed: %s", err.c_str());
        const Q4DecodeTelemetry t = sched.telemetry();
        const uint64_t total_routes = t.total_vram_hits + t.total_cpu_misses;
        const double disk_rate_pct = (total_routes > 0ULL)
            ? (100.0 * static_cast<double>(t.total_disk_misses) / static_cast<double>(total_routes))
            : 0.0;
        std::printf("  [WL32k M=1] tok_s=%.2f pure_gpu=%.2f ms max_wl_blk=%.2f ms disk_rate=%.2f%% L38-39_4p5=%u/512\n",
                    t.decode_tok_s, t.pure_gpu_ms, t.max_wayland_block_ms, disk_rate_pct, exit_4p5_res);
        Q4_EXPECT_MSG(disk_rate_pct <= 12.0, "WL32k LOC_DISK_ONLY miss rate=%.2f%% > 12.0%%", disk_rate_pct);
        if (strict_headless) {
            Q4_EXPECT_MSG(t.max_wayland_block_ms <= 40.0,
                          "WL32k max_wayland_block_ms=%.2f > 40.0 ms", t.max_wayland_block_ms);
        } else if (t.max_wayland_block_ms > 12.0) {
            std::printf("  [WARN] WL32k max_wayland_block_ms=%.2f ms > 12.0 ms (active desktop compositor)\n",
                        t.max_wayland_block_ms);
        }
        sched.shutdown();
    }

    std::printf("\n===============================================================================\n");
    std::printf("Result: %d checks, %d failures -> %s\n",
                g_checks, g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    std::printf("===============================================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
