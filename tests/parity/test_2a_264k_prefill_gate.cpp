#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "runtime/decode_scheduler.h"
#include "runtime/mtp_orchestrator.h"

using namespace qwen4;
using namespace qwen4::runtime;

namespace {

constexpr const char* kDense8Q4kPath   = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dense8_4o6.q4k";
constexpr const char* kRealEngramPath  = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
constexpr const char* kOptCHq3Manifest = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";

bool file_readable(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

bool is_headless_tty_env() {
    const char* wd = std::getenv("WAYLAND_DISPLAY");
    const char* xd = std::getenv("DISPLAY");
    return (wd == nullptr || wd[0] == '\0') && (xd == nullptr || xd[0] == '\0');
}

uint64_t query_mem_available_kib() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            uint64_t kib = 0u;
            std::sscanf(line.c_str(), "MemAvailable: %llu kB",
                        reinterpret_cast<unsigned long long*>(&kib));
            return kib;
        }
    }
    return 0u;
}

// Deterministic varied prompt tokens (no artificial 8-token repeat, never EOS 248044)
std::vector<uint32_t> make_varied_prompt(uint32_t n) {
    std::vector<uint32_t> out(n);
    uint64_t s = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(n);
    for (uint32_t i = 0u; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t v = s * 0x2545F4914F6CDD1DULL;
        uint32_t tid = 256u + static_cast<uint32_t>(v % 150000ULL);
        if (tid == kEosTokenId) tid = 1024u;
        out[i] = tid;
    }
    return out;
}

DecodeSchedulerInitParams make_init_params(Q4RuntimeProfile profile, uint32_t mtp_depth) {
    DecodeSchedulerInitParams ip{};
    ip.q4k_path                                  = kDense8Q4kPath;
    ip.engram_path                               = kRealEngramPath;
    ip.load_engram                               = file_readable(kRealEngramPath);
    ip.allow_cow_dev                             = true;
    ip.cpu_moe_int8_act                          = true;
    ip.ert_manifest_path                         = file_readable(kOptCHq3Manifest) ? kOptCHq3Manifest : "";
    ip.ram_4p5_budget                            = (profile == Q4RuntimeProfile::WAYLAND_32K) ? 0u : 2000u;
    ip.unpin_cold_exit_boundary_to_ram4p5        = (profile != Q4RuntimeProfile::WAYLAND_32K);

    ip.config.profile                            = profile;
    ip.config.max_context_tokens                 = (profile == Q4RuntimeProfile::HEADLESS_264K) ? kQsaMaxSeqLen : 32768u;
    ip.config.mtp_depth                          = mtp_depth;
    ip.config.greedy                             = true;
    ip.config.temperature                        = 0.0f;
    ip.config.ert_manifest_path                  = ip.ert_manifest_path;
    ip.config.ram_4p5_budget                     = ip.ram_4p5_budget;
    ip.config.unpin_cold_exit_boundary_to_ram4p5 = ip.unpin_cold_exit_boundary_to_ram4p5;
    if (profile == Q4RuntimeProfile::WAYLAND_32K) {
        ip.config.moe_watchdog_us    = 500000ULL;
        ip.config.engram_watchdog_us = 100000ULL;
    }
    return ip;
}

std::vector<uint32_t> parse_lengths(const char* arg) {
    std::vector<uint32_t> res;
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            const unsigned long v = std::strtoul(tok.c_str(), nullptr, 10);
            if (v > 0ul) res.push_back(static_cast<uint32_t>(v));
        }
    }
    return res;
}

bool run_case(Q4RuntimeProfile prof,
              const char* label,
              uint32_t seq_len,
              const std::string& kvc_dir,
              bool strict_tdr) {
    std::printf("\n--- Case [%s] seq_len = %u ---\n", label, seq_len);
    std::fflush(stdout);

    const bool is_wayland = (prof == Q4RuntimeProfile::WAYLAND_32K);
    const uint32_t mtp_d  = is_wayland ? 0u : 1u;
    const auto prompt     = make_varied_prompt(seq_len);

    DecodeScheduler sched;
    std::string err;
    auto ip = make_init_params(prof, mtp_d);
    Q4Status st = sched.init(ip, &err);
    if (!is_ok(st)) {
        std::fprintf(stderr, "[%s] init failed (%s): %s\n", label, q4_status_name(st), err.c_str());
        return false;
    }

    PrefillStats ps{};
    st = sched.prefill_tokens(prompt.data(), seq_len, &ps, &err);
    if (!is_ok(st)) {
        std::fprintf(stderr, "[%s] prefill_tokens(%u) failed (%s): %s\n",
                     label, seq_len, q4_status_name(st), err.c_str());
        sched.shutdown();
        return false;
    }

    const uint64_t swap_kib = DecodeScheduler::query_process_vm_swap_kib();
    const auto& tel0        = sched.telemetry();
    std::printf("[%s] tokens=%u total=%.2f ms (%.2f tok/s) | dense=%.1f gdn=%.1f qsa=%.1f moe_gpu=%.1f "
                "moe_h2d=%.1f engram=%.1f engram_wait_ms=%.2f restore=%.1f | max_submit=%.2f ms submits=%u "
                "borrowed_slots=%u prefetch_ring_mib=%.1f dedicated_sdma=%d swap=%llu KiB hq2=%llu dyn_alloc=%llu\n",
                label, ps.tokens_prefilled, ps.total_ms, ps.prefill_tok_s,
                ps.dense_ms, ps.gdn_ms, ps.qsa_ms, ps.moe_compute_ms,
                ps.moe_h2d_ms, ps.engram_ms, ps.engram_wait_ms, ps.restore_ms,
                ps.max_submit_ms, ps.total_submits, ps.borrowed_vram_slots,
                ps.prefetch_ring_mib, ps.dedicated_sdma ? 1 : 0,
                static_cast<unsigned long long>(swap_kib),
                static_cast<unsigned long long>(tel0.hq2_promo_violations),
                static_cast<unsigned long long>(tel0.dynamic_vk_allocs));
    std::fflush(stdout);

    // 2. .kvc v2 save -> 8-tok decode -> reset -> load -> 8-tok decode -> assert 0-ULP memcmp == 0
    const uint32_t first_tok = ps.last_lm_out.argmax_id;
    const std::string kvc_path = kvc_dir + "/test_2a_gate_" + std::to_string(seq_len) + ".kvc";
    io::KvcIoStats ksave{}, kload{};
    st = sched.save_kvc_v2(kvc_path, &ksave, &err);
    if (!is_ok(st)) {
        std::fprintf(stderr, "[%s] save_kvc_v2 failed: %s\n", label, err.c_str());
        sched.shutdown();
        return false;
    }

    std::vector<float> logits_pre;
    std::vector<uint32_t> gen_pre;
    uint32_t cur = first_tok;
    for (uint32_t k = 0u; k < 8u; ++k) {
        gen_pre.push_back(cur);
        DecodeStepOutput so{};
        st = sched.step_decode(&cur, 1u, &so, true, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "[%s] post-prefill decode failed: %s\n", label, err.c_str());
            std::remove(kvc_path.c_str());
            sched.shutdown();
            return false;
        }
        if (k == 0u) {
            st = sched.read_last_logits(0u, &logits_pre, &err);
            if (!is_ok(st)) { std::remove(kvc_path.c_str()); sched.shutdown(); return false; }
        }
        cur = so.lm_out[0].argmax_id;
    }

    st = sched.reset_sequence(&err);
    if (!is_ok(st)) { std::remove(kvc_path.c_str()); sched.shutdown(); return false; }
    st = sched.load_kvc_v2(kvc_path, &kload, &err);
    if (!is_ok(st)) {
        std::fprintf(stderr, "[%s] load_kvc_v2 failed: %s\n", label, err.c_str());
        std::remove(kvc_path.c_str());
        sched.shutdown();
        return false;
    }

    std::vector<float> logits_kvc;
    std::vector<uint32_t> gen_kvc;
    cur = first_tok;
    for (uint32_t k = 0u; k < 8u; ++k) {
        gen_kvc.push_back(cur);
        DecodeStepOutput so{};
        st = sched.step_decode(&cur, 1u, &so, true, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "[%s] post-kvc decode failed: %s\n", label, err.c_str());
            std::remove(kvc_path.c_str());
            sched.shutdown();
            return false;
        }
        if (k == 0u) {
            st = sched.read_last_logits(0u, &logits_kvc, &err);
            if (!is_ok(st)) { std::remove(kvc_path.c_str()); sched.shutdown(); return false; }
        }
        cur = so.lm_out[0].argmax_id;
    }
    std::remove(kvc_path.c_str());

    const bool zero_ulp = (logits_pre.size() == logits_kvc.size()) &&
                          (std::memcmp(logits_pre.data(), logits_kvc.data(), logits_pre.size() * sizeof(float)) == 0);
    const bool seq_eq   = (gen_pre == gen_kvc);

    // 3. Steady-state 16-step M=2 decode after prefill (Headless profiles)
    uint32_t m2_steps_done = 0u;
    if (!is_wayland) {
        MtpOrchestrator mtp;
        mtp.init(&sched, 1u, true, 0.0f, 64u, 0x20261217ULL);
        for (uint32_t step = 0u; step < 16u; ++step) {
            MtpStepResult mr{};
            st = mtp.step(cur, &mr, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "[%s] M=2 steady-state step %u failed: %s\n", label, step, err.c_str());
                sched.shutdown();
                return false;
            }
            for (uint32_t t : mr.emitted_tokens) cur = t;
            ++m2_steps_done;
        }
    }

    // 4. ERT & Wayland L38-L39 / TDR checks
    const Q4Error inv = sched.ert_table().verify_ert_hybrid_invariants(
        kNumLayers, sched.ert_table().allow_exit_boundary_ram4p5());
    uint32_t exit_4p5_intact = 0u;
    for (uint32_t l = 38u; l <= 39u; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            if (ert_get_format_id(sched.ert_table().entry(l, e)) ==
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                ++exit_4p5_intact;
            }
        }
    }

    const auto& tel = sched.telemetry();
    const uint64_t final_swap_kib = DecodeScheduler::query_process_vm_swap_kib();
    const bool tdr_ok = (!is_wayland) || (ps.max_submit_ms <= 28.0);
    const bool disk_ok = is_wayland || (tel.total_disk_misses == 0u);
    const bool swap_ok = (!strict_tdr) || (final_swap_kib == 0u);

    // 5. Negative fail-closed context-cap bounds guard check (no GPU fault!)
    bool bounds_guard_ok = true;
    {
        const uint32_t rem = (sched.config().max_context_tokens > sched.seq_len())
                                 ? (sched.config().max_context_tokens - sched.seq_len())
                                 : 0u;
        std::string berr;
        const uint32_t dummy_tok = 1024u;
        const Q4Status bst_pf = sched.prefill_tokens(&dummy_tok, rem + 1u, nullptr, &berr);
        if (bst_pf != Q4Status::INVALID_ARGUMENT) {
            std::fprintf(stderr, "[%s] FAIL: prefill_tokens bounds guard expected INVALID_ARGUMENT, got %s\n",
                         label, q4_status_name(bst_pf));
            bounds_guard_ok = false;
        }
        if (!is_wayland && sched.config().mtp_depth > 0u) {
            Q4LmHeadOut dummy_lm{};
            const Q4Status bst_mtp = sched.run_mtp_draft_step(dummy_tok, sched.config().max_context_tokens, &dummy_lm, &berr);
            if (bst_mtp != Q4Status::INVALID_ARGUMENT) {
                std::fprintf(stderr, "[%s] FAIL: run_mtp_draft_step bounds guard expected INVALID_ARGUMENT, got %s\n",
                             label, q4_status_name(bst_mtp));
                bounds_guard_ok = false;
            }
        }
    }

    std::printf("[%s VERIFY] .kvc v2: 0-ULP=%s gen_8tok=%s (load=%.2f ms, %.2f GB/s) | "
                "M2_steps=%u/16 | ERT_inv=%s L38-39=%u/512 | bounds_guard=%s | disk_misses=%llu hq2=%llu dyn_alloc=%llu swap=%llu KiB | "
                "tdr=%s\n",
                label, zero_ulp ? "PASS" : "FAIL", seq_eq ? "MATCH" : "DIFF",
                kload.elapsed_ms, kload.throughput_gbps,
                m2_steps_done, (inv == Q4Error::OK) ? "PASS" : "FAIL", exit_4p5_intact,
                bounds_guard_ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(tel.total_disk_misses),
                static_cast<unsigned long long>(tel.hq2_promo_violations),
                static_cast<unsigned long long>(tel.dynamic_vk_allocs),
                static_cast<unsigned long long>(final_swap_kib),
                tdr_ok ? "PASS" : (strict_tdr ? "FAIL" : "WARN_COMPOSITOR"));
    std::fflush(stdout);

    sched.shutdown();
    return zero_ulp && seq_eq && (inv == Q4Error::OK) && (exit_4p5_intact == 512u) &&
           bounds_guard_ok && (tel.hq2_promo_violations == 0u) && (tel.dynamic_vk_allocs == 0u) &&
           disk_ok && swap_ok && (!strict_tdr || tdr_ok);
}

} // namespace

int main(int argc, char** argv) {
    bool full_264k    = false;
    bool quick_32k_m2 = false;
    bool strict_tdr   = is_headless_tty_env();
    std::string kvc_dir = "/home/marcos/Downloads/qwen4_store";
    // Leave 128 tokens of headroom below the 32k context cap for the
    // post-prefill .kvc gen_8tok + 16 x M=2 steady-state decode + MTP draft.
    std::vector<uint32_t> lengths = {4096u, 32768u - 128u};

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full-264k") == 0) {
            full_264k = true;
        } else if (std::strcmp(argv[i], "--quick-32k-m2") == 0) {
            quick_32k_m2 = true;
        } else if (std::strcmp(argv[i], "--strict-tdr") == 0) {
            strict_tdr = true;
        } else if (std::strcmp(argv[i], "--lengths") == 0 && i + 1 < argc) {
            lengths = parse_lengths(argv[++i]);
        } else if (std::strcmp(argv[i], "--kvc-dir") == 0 && i + 1 < argc) {
            kvc_dir = argv[++i];
        }
    }

    if (!file_readable(kDense8Q4kPath)) {
        std::printf("[SKIP] Real Dense8 model not readable at %s\n", kDense8Q4kPath);
        return 0;
    }

    const double mem_avail_gib = static_cast<double>(query_mem_available_kib()) / (1024.0 * 1024.0);
    std::printf("=== Phase 2A Slice 4B: 4k / 32k / 264k Prefill & .kvc v2 Exit Gate ===\n");
    std::printf("Env: %s | MemAvailable=%.2f GiB | full_264k=%d | kvc_dir=%s\n",
                is_headless_tty_env() ? "HEADLESS_TTY" : "DESKTOP_COMPOSITOR",
                mem_avail_gib, full_264k ? 1 : 0, kvc_dir.c_str());

    if (quick_32k_m2) {
        std::printf("\n--- Quick 32k M=1 -> MTP Draft -> M=2 Verify Diagnostic (HL264k Elastic VRAM, desktop RAM-safe) ---\n");
        std::fflush(stdout);
        DecodeScheduler sched;
        std::string err;
        auto ip = make_init_params(Q4RuntimeProfile::HEADLESS_264K, 1u);
        ip.force_uniform_4p5_cpu = true;
        ip.ram_4p5_budget = 0u; // < 1 GiB RAM -> desktop safe!
        Q4Status st = sched.init(ip, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "[quick-32k-m2] init failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }
        // Jump to exact seq_len = 32,768 boundary (same as post-prefill HL264k_32k!)
        st = sched.ensure_kv_capacity(32768u, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "[quick-32k-m2] ensure_kv_capacity(32768) FAILED: %s\n", err.c_str());
            sched.shutdown();
            return 1;
        }
        sched.set_seq_len(32768u);

        uint32_t cur = 1024u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            DecodeStepOutput so{};
            st = sched.step_decode(&cur, 1u, &so, true, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "[quick-32k-m2] M=1 step %u (pos=%u) FAILED: %s\n",
                             k, sched.seq_len(), err.c_str());
                sched.shutdown();
                return 1;
            }
            cur = so.lm_out[0].argmax_id;
        }
        std::printf("[quick-32k-m2] 8x M=1 (32768..32775) OK -> seq_len=%u elastic_slots=%u\n",
                    sched.seq_len(), sched.telemetry().elastic_vram_slots);
        std::fflush(stdout);

        MtpOrchestrator mtp;
        mtp.init(&sched, 1u, true, 0.0f, 64u, 0x20261217ULL);
        for (uint32_t step = 0u; step < 4u; ++step) {
            MtpStepResult mr{};
            st = mtp.step(cur, &mr, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "[quick-32k-m2] M=2 step %u (pos=%u) FAILED: %s\n",
                             step, sched.seq_len(), err.c_str());
                sched.shutdown();
                return 1;
            }
            for (uint32_t t : mr.emitted_tokens) cur = t;
            std::printf("[quick-32k-m2] M=2 step %u OK -> seq_len=%u (emitted=%zu)\n",
                        step, sched.seq_len(), mr.emitted_tokens.size());
            std::fflush(stdout);
        }

        // Also test exact 264,064 boundary
        st = sched.ensure_kv_capacity(kQsaMaxSeqLen - 128u, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "[quick-32k-m2] ensure_kv_capacity(264064) FAILED: %s\n", err.c_str());
            sched.shutdown();
            return 1;
        }
        sched.set_seq_len(kQsaMaxSeqLen - 128u);
        for (uint32_t step = 0u; step < 2u; ++step) {
            MtpStepResult mr{};
            st = mtp.step(cur, &mr, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "[quick-32k-m2] 264k M=2 step %u (pos=%u) FAILED: %s\n",
                             step, sched.seq_len(), err.c_str());
                sched.shutdown();
                return 1;
            }
            for (uint32_t t : mr.emitted_tokens) cur = t;
            std::printf("[quick-32k-m2] 264k M=2 step %u OK -> seq_len=%u\n", step, sched.seq_len());
            std::fflush(stdout);
        }
        sched.shutdown();
        std::printf("[quick-32k-m2] ALL PASS\n");
        return 0;
    }

    if (full_264k) {
        // 264,064 = 4,126 KV pages + all 129 indexer pages, leaving 128 tokens of headroom
        // for post-prefill .kvc v2 gen_8tok + 16 x M=2 steady-state decode + MTP draft.
        const uint32_t hl_lens[3] = {4096u, 32768u, kQsaMaxSeqLen - 128u};
        const char* hl_tags[3]    = {"HL264k_4k", "HL264k_32k", "HL264k_264k"};
        for (int i = 0; i < 3; ++i) {
            if (!run_case(Q4RuntimeProfile::HEADLESS_264K, hl_tags[i], hl_lens[i], kvc_dir, strict_tdr)) {
                return 1;
            }
        }
        if (!run_case(Q4RuntimeProfile::WAYLAND_32K, "WL32k_4k", 4096u, kvc_dir, strict_tdr)) {
            return 1;
        }
    } else {
        const bool use_wl = (mem_avail_gib < 12.2);
        const Q4RuntimeProfile prof = use_wl ? Q4RuntimeProfile::WAYLAND_32K : Q4RuntimeProfile::HEADLESS_32K;
        for (uint32_t len : lengths) {
            const std::string tag = std::string(use_wl ? "WL32k_" : "HL32k_") + std::to_string(len);
            if (!run_case(prof, tag.c_str(), len, kvc_dir, strict_tdr)) {
                return 1;
            }
        }
    }

    std::printf("\nALL PHASE 2A LONG-PREFILL & .KVC V2 EXIT GATES PASSED!\n");
    return 0;
}
