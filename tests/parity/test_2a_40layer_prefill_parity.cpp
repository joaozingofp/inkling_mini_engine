#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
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

const std::vector<uint32_t> kBaseTokens = {
    623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
    3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u,
    198u, 785u, 4226u, 311u, 279u, 3405u, 374u, 264u,
    4609u, 1274u, 323u, 315u, 279u, 2326u, 13u, 220u
};

std::vector<uint32_t> make_prompt(uint32_t len) {
    std::vector<uint32_t> out(len);
    for (uint32_t i = 0u; i < len; ++i) {
        out[i] = kBaseTokens[i % kBaseTokens.size()];
    }
    return out;
}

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

struct VecMetrics {
    double   max_abs  = 0.0;
    double   rel_rmse = 0.0;
    double   cos      = 0.0;
    uint32_t nan_cnt  = 0u;
};

VecMetrics compute_vec_metrics(const float* a, const float* b, size_t n) {
    VecMetrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0, sq_err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const float fa = a[i];
        const float fb = b[i];
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++m.nan_cnt;
            continue;
        }
        const double da = static_cast<double>(fa);
        const double db = static_cast<double>(fb);
        const double diff = std::abs(da - db);
        if (diff > m.max_abs) m.max_abs = diff;
        sq_err += diff * diff;
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    m.rel_rmse = (nb > 0.0) ? std::sqrt(sq_err / nb) : std::sqrt(sq_err);
    m.cos      = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    return m;
}

// Forward KL divergence D_KL(softmax(ref) || softmax(cand))
double compute_logit_kld(const std::vector<float>& ref, const std::vector<float>& cand) {
    const size_t n = ref.size();
    double max_r = -1e38, max_c = -1e38;
    for (size_t i = 0u; i < n; ++i) {
        if (ref[i] > max_r) max_r = ref[i];
        if (cand[i] > max_c) max_c = cand[i];
    }
    double sum_r = 0.0, sum_c = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum_r += std::exp(static_cast<double>(ref[i]) - max_r);
        sum_c += std::exp(static_cast<double>(cand[i]) - max_c);
    }
    const double lse_r = max_r + std::log(sum_r);
    const double lse_c = max_c + std::log(sum_c);
    double kld = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double log_p = static_cast<double>(ref[i]) - lse_r;
        const double log_q = static_cast<double>(cand[i]) - lse_c;
        const double p = std::exp(log_p);
        if (p > 1e-30) {
            kld += p * (log_p - log_q);
        }
    }
    return kld;
}

uint32_t greedy_argmax(const std::vector<float>& logits) {
    uint32_t best_id = 0u;
    float best_v = logits[0];
    for (uint32_t i = 1u; i < static_cast<uint32_t>(logits.size()); ++i) {
        if (logits[i] > best_v) {
            best_v  = logits[i];
            best_id = i;
        }
    }
    return best_id;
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

void print_slice3_isa_table(const DecodeScheduler& sched) {
    std::printf("=== Slice 3 Prefill Utility ACO ISA Audit ===\n");
    std::printf("| Pipeline                       | Wave | VGPR | SGPR | LDS (KiB) | Spills | Scratch | Waves | v_wmma | cyc | Gate |\n");
    std::printf("|--------------------------------|------|------|------|-----------|--------|---------|-------|--------|-----|------|\n");
    for (const auto& r : sched.prefill_orchestrator().pipelines().audit_reports()) {
        if (std::strcmp(r.pipeline_name, "prefill_fp16_gemm") == 0 ||
            std::strcmp(r.pipeline_name, "prefill_moe_aux") == 0) {
            std::printf("| %-30s | %4u | %4u | %4u | %9.2f | (%u,%u)  | %5u B | %5u | %6u | %3u | %s |\n",
                        r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used,
                        static_cast<double>(r.lds_bytes) / 1024.0,
                        r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes,
                        r.waves_per_simd, r.wmma_count, r.hw_reg_shader_cycles_count,
                        r.passed ? "PASS" : "FAIL");
        }
    }
    std::fflush(stdout);
}

void print_prefill_stats(const char* tag, const PrefillStats& ps) {
    std::printf("[%s] tokens=%u B_chunk=%u borrowed_slots=%u prefetch_ring_mib=%.1f submits=%u sdma=%d dedicated_sdma=%d "
                "total=%.2f ms (%.2f tok/s) max_submit=%.2f ms restore=%.2f ms engram_wait_ms=%.2f | "
                "dense=%.1f gdn=%.1f qsa=%.1f moe_gpu=%.1f moe_h2d=%.1f engram=%.1f\n",
                tag, ps.tokens_prefilled, ps.macro_chunk_size, ps.borrowed_vram_slots, ps.prefetch_ring_mib,
                ps.total_submits, ps.used_async_sdma ? 1 : 0, ps.dedicated_sdma ? 1 : 0,
                ps.total_ms, ps.prefill_tok_s, ps.max_submit_ms, ps.restore_ms, ps.engram_wait_ms,
                ps.dense_ms, ps.gdn_ms, ps.qsa_ms, ps.moe_compute_ms, ps.moe_h2d_ms, ps.engram_ms);
    std::fflush(stdout);
}

// Phase 2A Slice 4B: Verify bit-exact (memcmp == 0) Engram row parity between synchronous full-sequence
// fetch_chunk and multi-chunk async background thread (local QD=64 io_uring) across chunk boundaries
// with EOS segment-reset tokens (eos_token_id = 248044) at boundaries!
bool verify_async_engram_multichunk_parity() {
    if (!file_readable(kRealEngramPath)) {
        std::printf("[AsyncEngram] Skipped (engram file not readable)\n");
        return true;
    }
    io::EngramReader reader_sync;
    io::EngramReader reader_async;
    std::string err;
    if (!is_ok(reader_sync.open(kRealEngramPath, io::EngramRowCache::kWaylandSetsLog2, true, &err)) ||
        !is_ok(reader_async.open(kRealEngramPath, io::EngramRowCache::kWaylandSetsLog2, true, &err))) {
        std::fprintf(stderr, "[AsyncEngram] FAIL: open failed: %s\n", err.c_str());
        return false;
    }

    const uint32_t test_lens[2] = {2307u, 4096u};
    for (uint32_t seq_len : test_lens) {
        std::vector<uint32_t> toks = make_prompt(seq_len);
        // Inject EOS segment-boundary resets near and across the 2048 chunk boundary
        if (seq_len > 2050u) {
            toks[2046u] = kEosTokenId;
            toks[2048u] = kEosTokenId;
        }
        std::vector<float> rows_sync(static_cast<size_t>(seq_len) * kHiddenDim, 0.0f);
        std::vector<float> rows_async(static_cast<size_t>(seq_len) * kHiddenDim, 0.0f);
        const uint32_t init_ctx[2] = {kEosTokenId, kEosTokenId};
        uint32_t sync_next_ctx[2]{};
        {
            io::UringPool sync_pool{};
            if (!is_ok(reader_sync.fetch_chunk(sync_pool, toks.data(), seq_len, init_ctx,
                                               rows_sync.data(), sync_next_ctx, nullptr, &err))) {
                std::fprintf(stderr, "[AsyncEngram] FAIL: sync fetch_chunk(%u) failed: %s\n", seq_len, err.c_str());
                return false;
            }
        }
        uint32_t cur_ctx[2] = {init_ctx[0], init_ctx[1]};
        constexpr uint32_t kChunk = 2048u;
        for (uint32_t c0 = 0u; c0 < seq_len; c0 += kChunk) {
            const uint32_t cn = std::min(kChunk, seq_len - c0);
            uint32_t next_ctx[2]{};
            Q4Status bg_st = Q4Status::OK;
            std::string bg_err;
            std::thread t([&]() {
                io::UringPool bg_pool{};
                bg_st = reader_async.fetch_chunk(bg_pool, toks.data() + c0, cn, cur_ctx,
                                                 rows_async.data() + static_cast<size_t>(c0) * kHiddenDim,
                                                 next_ctx, nullptr, &bg_err);
            });
            t.join();
            if (!is_ok(bg_st)) {
                std::fprintf(stderr, "[AsyncEngram] FAIL: async fetch_chunk(%u @ %u) failed: %s\n",
                             seq_len, c0, bg_err.c_str());
                return false;
            }
            cur_ctx[0] = next_ctx[0];
            cur_ctx[1] = next_ctx[1];
        }
        const bool rows_eq = (std::memcmp(rows_sync.data(), rows_async.data(),
                                          rows_sync.size() * sizeof(float)) == 0);
        const bool ctx_eq  = (cur_ctx[0] == sync_next_ctx[0] && cur_ctx[1] == sync_next_ctx[1]);
        std::printf("[AsyncEngram Parity seq_len=%u] memcmp=%s ctx=%s\n",
                    seq_len, rows_eq ? "0 (PASS)" : "DIFF (FAIL)", ctx_eq ? "MATCH" : "DIFF");
        if (!rows_eq || !ctx_eq) return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool force_hl264 = false;
    bool strict_tdr  = is_headless_tty_env();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--force-hl264") == 0) force_hl264 = true;
        if (std::strcmp(argv[i], "--strict-tdr") == 0)  strict_tdr  = true;
    }

    if (!file_readable(kDense8Q4kPath)) {
        std::printf("[SKIP] Real Dense8 model not readable at %s\n", kDense8Q4kPath);
        return 0;
    }

    const uint64_t mem_avail_kib = query_mem_available_kib();
    const double mem_avail_gib   = static_cast<double>(mem_avail_kib) / (1024.0 * 1024.0);
    const bool use_wl_fallback   = (mem_avail_gib < 12.2);
    const Q4RuntimeProfile p12_prof =
        use_wl_fallback ? Q4RuntimeProfile::WAYLAND_32K : Q4RuntimeProfile::HEADLESS_32K;
    const char* p12_tag = use_wl_fallback ? "WL32k" : "HL32k";
    std::printf("=== Phase 2A Slice 4A: 40-Layer Chunked Prefill Parity & .kvc v2 Gate ===\n");
    std::printf("Env: %s | MemAvailable=%.2f GiB | force_hl264=%d | Phase1/2=%s\n",
                is_headless_tty_env() ? "HEADLESS_TTY" : "DESKTOP_COMPOSITOR",
                mem_avail_gib, force_hl264 ? 1 : 0, p12_tag);
    if (use_wl_fallback) {
        std::printf("[MEM-GUARD] MemAvailable=%.2f GiB < 12.20 GiB -> using WAYLAND_32K (~5.8 GiB RSS) for Phase 1 & 2 (run on Headless TTY for full HL32k/HL264k).\n",
                    mem_avail_gib);
    }

    if (!verify_async_engram_multichunk_parity()) {
        std::fprintf(stderr, "FAIL: Async multi-chunk Engram parity check failed!\n");
        return 1;
    }

    // ========================================================================
    // PHASE 1: HL 32k (or WL 32k under desktop MEM-GUARD), seq_len = 259
    // ========================================================================
    {
        std::printf("\n--- Phase 1: %s, seq_len = 259 (vs. 259 serial step_decode) ---\n", p12_tag);
        const auto prompt = make_prompt(259u);
        std::string err;
        DecodeScheduler sched;
        // Enable mtp_depth = 1 so we can verify both M=1 and M=2 continuation!
        auto ip = make_init_params(p12_prof, 1u);
        Q4Status st = sched.init(ip, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 1 init failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }

        // 1a. Serial M=1 reference (259 tokens)
        DecodeStepOutput serial_last{};
        for (uint32_t i = 0u; i < prompt.size(); ++i) {
            st = sched.step_decode(&prompt[i], 1u, &serial_last, true, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "Phase 1 serial step_decode failed at i=%u: %s\n", i, err.c_str());
                sched.shutdown();
                return 1;
            }
        }
        std::vector<float> logits_ref;
        std::vector<uint8_t> gdn_s_ref_bytes;
        st = sched.read_last_logits(0u, &logits_ref, &err);
        if (!is_ok(st)) { std::fprintf(stderr, "read_last_logits ref failed\n"); sched.shutdown(); return 1; }
        st = sched.read_committed_gdn_state(&gdn_s_ref_bytes, &err);
        if (!is_ok(st)) { std::fprintf(stderr, "read_committed_gdn_state ref failed\n"); sched.shutdown(); return 1; }
        const uint32_t tok_ref = greedy_argmax(logits_ref);

        // 16 greedy M=1 continuation tokens from serial state
        std::vector<uint32_t> gen_ref;
        uint32_t cur = tok_ref;
        for (uint32_t k = 0u; k < 16u; ++k) {
            gen_ref.push_back(cur);
            DecodeStepOutput so{};
            st = sched.step_decode(&cur, 1u, &so, true, &err);
            if (!is_ok(st)) { std::fprintf(stderr, "serial cont failed\n"); sched.shutdown(); return 1; }
            cur = so.lm_out[0].argmax_id;
        }

        // 1b. Chunked prefill_tokens(259)
        st = sched.reset_sequence(&err);
        if (!is_ok(st)) { std::fprintf(stderr, "reset_sequence failed\n"); sched.shutdown(); return 1; }

        PrefillStats ps1{};
        st = sched.prefill_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), &ps1, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 1 prefill_tokens failed (%s): %s\n", q4_status_name(st), err.c_str());
            sched.shutdown();
            return 1;
        }
        print_slice3_isa_table(sched);
        print_prefill_stats("Phase1 HL32k 259", ps1);

        std::vector<float> logits_fast;
        std::vector<uint8_t> gdn_s_fast_bytes;
        st = sched.read_last_logits(0u, &logits_fast, &err);
        if (!is_ok(st)) { std::fprintf(stderr, "read_last_logits fast failed\n"); sched.shutdown(); return 1; }
        st = sched.read_committed_gdn_state(&gdn_s_fast_bytes, &err);
        if (!is_ok(st)) { std::fprintf(stderr, "read_committed_gdn_state fast failed\n"); sched.shutdown(); return 1; }

        const uint32_t tok_fast = greedy_argmax(logits_fast);
        const VecMetrics lm_m   = compute_vec_metrics(logits_fast.data(), logits_ref.data(), logits_ref.size());
        const double kld        = compute_logit_kld(logits_ref, logits_fast);
        const VecMetrics s_m    = compute_vec_metrics(
            reinterpret_cast<const float*>(gdn_s_fast_bytes.data()),
            reinterpret_cast<const float*>(gdn_s_ref_bytes.data()),
            gdn_s_ref_bytes.size() / sizeof(float));

        std::printf("[Phase1 Parity] logits: cos=%.6f KLD=%.3e max_abs=%.4f nan=%u argmax=%u vs ref=%u (%s)\n",
                    lm_m.cos, kld, lm_m.max_abs, lm_m.nan_cnt, tok_fast, tok_ref,
                    (tok_fast == tok_ref) ? "MATCH" : "DIFF");
        std::printf("[Phase1 Parity] GDN S_final (60 MiB): rel_rmse=%.3e cos=%.7f max_abs=%.3e nan=%u\n",
                    s_m.rel_rmse, s_m.cos, s_m.max_abs, s_m.nan_cnt);
        if (s_m.rel_rmse > 5e-4) {
            const float* sf = reinterpret_cast<const float*>(gdn_s_fast_bytes.data());
            const float* sr = reinterpret_cast<const float*>(gdn_s_ref_bytes.data());
            const size_t layer_elems = 32u * 128u * 128u;
            for (uint32_t gl = 0u; gl < 4u; ++gl) {
                const VecMetrics lm = compute_vec_metrics(sf + gl * layer_elems, sr + gl * layer_elems, layer_elems);
                const uint32_t orig_l = (gl / 3u) * 4u + (gl % 3u);
                std::printf("  [GDN L%02u (gl=%02u)] rel_rmse=%.3e cos=%.6f max_abs=%.3e\n",
                            orig_l, gl, lm.rel_rmse, lm.cos, lm.max_abs);
            }
        }

        if (lm_m.nan_cnt > 0u || s_m.nan_cnt > 0u || kld > 1e-2 || tok_fast != tok_ref) {
            std::fprintf(stderr, "FAIL: Phase 1 hard parity gate violated!\n");
            sched.shutdown();
            return 1;
        }

        // 1c. Continue 16 greedy tokens with M=1
        std::vector<uint32_t> gen_m1;
        cur = tok_fast;
        for (uint32_t k = 0u; k < 16u; ++k) {
            gen_m1.push_back(cur);
            DecodeStepOutput so{};
            st = sched.step_decode(&cur, 1u, &so, true, &err);
            if (!is_ok(st)) { std::fprintf(stderr, "M=1 cont failed: %s\n", err.c_str()); sched.shutdown(); return 1; }
            cur = so.lm_out[0].argmax_id;
        }
        uint32_t m1_matches = 0u;
        for (size_t i = 0u; i < gen_m1.size(); ++i) {
            if (gen_m1[i] == gen_ref[i]) ++m1_matches;
        }

        // 1d. Re-prefill(259) and continue 16 greedy tokens with M=2 (MtpOrchestrator depth=1)
        st = sched.reset_sequence(&err);
        if (!is_ok(st)) { sched.shutdown(); return 1; }
        st = sched.prefill_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), &ps1, &err);
        if (!is_ok(st)) { sched.shutdown(); return 1; }

        MtpOrchestrator mtp;
        mtp.init(&sched, 1u, true, 0.0f, 64u, 0x20261207ULL);
        std::vector<uint32_t> gen_m2;
        gen_m2.push_back(ps1.last_lm_out.argmax_id);
        cur = ps1.last_lm_out.argmax_id;
        while (gen_m2.size() < 16u) {
            MtpStepResult mr{};
            st = mtp.step(cur, &mr, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "Phase 1 M=2 MTP continuation failed: %s\n", err.c_str());
                sched.shutdown();
                return 1;
            }
            for (uint32_t t : mr.emitted_tokens) {
                if (gen_m2.size() < 16u) gen_m2.push_back(t);
                cur = t;
            }
        }
        uint32_t m2_matches = 0u;
        for (size_t i = 0u; i < gen_m2.size(); ++i) {
            if (gen_m2[i] == gen_m1[i]) ++m2_matches;
        }

        const auto& tel = sched.telemetry();
        std::printf("[Phase1 Cont] M=1 vs serial: %u/16 match | M=2 vs M=1: %u/16 match | "
                    "watchdogs=(%llu,%llu) hq2=%llu dyn_alloc=%llu swap=%llu KiB\n",
                    m1_matches, m2_matches,
                    static_cast<unsigned long long>(tel.moe_watchdog_trips),
                    static_cast<unsigned long long>(tel.engram_watchdog_trips),
                    static_cast<unsigned long long>(tel.hq2_promo_violations),
                    static_cast<unsigned long long>(tel.dynamic_vk_allocs),
                    static_cast<unsigned long long>(tel.process_vm_swap_kib));
        if (tel.moe_watchdog_trips > 0u || tel.engram_watchdog_trips > 0u ||
            tel.hq2_promo_violations > 0u || tel.dynamic_vk_allocs > 0u || m2_matches < 16u) {
            std::fprintf(stderr, "FAIL: Phase 1 continuation gate violated!\n");
            sched.shutdown();
            return 1;
        }
        sched.shutdown();
    }

    // ========================================================================
    // PHASE 2: HL 32k (and HL 264k if MemAvail >= 13.5 GiB), seq_len = 2,307
    // Multi-Chunk (2048 + 259) + >2,048 Sparse QSA + .kvc v2 0-ULP Restore
    // ========================================================================
    auto run_phase2_profile = [&](Q4RuntimeProfile prof, const char* label) -> bool {
        std::printf("\n--- Phase 2 (%s): seq_len = 2,307 (2048 + 259) + .kvc v2 0-ULP Restore ---\n", label);
        const auto prompt = make_prompt(2307u);
        std::string err;
        DecodeScheduler sched;
        auto ip = make_init_params(prof, 0u);
        Q4Status st = sched.init(ip, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 2 (%s) init failed (%s): %s\n", label, q4_status_name(st), err.c_str());
            return false;
        }

        PrefillStats ps2{};
        st = sched.prefill_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), &ps2, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 2 (%s) prefill_tokens failed (%s): %s\n", label, q4_status_name(st), err.c_str());
            sched.shutdown();
            return false;
        }
        print_prefill_stats(label, ps2);

        const uint32_t first_tok = ps2.last_lm_out.argmax_id;
        const std::string kvc_path = "/home/marcos/Downloads/qwen4_store/test_2a_2307.kvc";
        io::KvcIoStats ksave{}, kload{};
        st = sched.save_kvc_v2(kvc_path, &ksave, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 2 (%s) save_kvc_v2 failed: %s\n", label, err.c_str());
            sched.shutdown();
            return false;
        }

        // Decode 8 tokens directly after prefill
        std::vector<float> logits_pre;
        std::vector<uint32_t> gen_pre;
        uint32_t cur = first_tok;
        for (uint32_t k = 0u; k < 8u; ++k) {
            gen_pre.push_back(cur);
            DecodeStepOutput so{};
            st = sched.step_decode(&cur, 1u, &so, true, &err);
            if (!is_ok(st)) { std::fprintf(stderr, "Phase 2 post-prefill decode failed\n"); sched.shutdown(); return false; }
            if (k == 0u) {
                st = sched.read_last_logits(0u, &logits_pre, &err);
                if (!is_ok(st)) { sched.shutdown(); return false; }
            }
            cur = so.lm_out[0].argmax_id;
        }

        // Reset -> load_kvc_v2 -> decode same 8 tokens -> assert 0-ULP memcmp == 0
        st = sched.reset_sequence(&err);
        if (!is_ok(st)) { sched.shutdown(); return false; }
        st = sched.load_kvc_v2(kvc_path, &kload, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 2 (%s) load_kvc_v2 failed: %s\n", label, err.c_str());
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
            if (!is_ok(st)) { std::fprintf(stderr, "Phase 2 post-kvc decode failed\n"); sched.shutdown(); return false; }
            if (k == 0u) {
                st = sched.read_last_logits(0u, &logits_kvc, &err);
                if (!is_ok(st)) { sched.shutdown(); return false; }
            }
            cur = so.lm_out[0].argmax_id;
        }

        const bool zero_ulp = (logits_pre.size() == logits_kvc.size()) &&
                              (std::memcmp(logits_pre.data(), logits_kvc.data(), logits_pre.size() * sizeof(float)) == 0);
        const bool seq_eq   = (gen_pre == gen_kvc);
        const Q4Error inv   = sched.ert_table().verify_ert_hybrid_invariants(
            kNumLayers, sched.ert_table().allow_exit_boundary_ram4p5());
        const uint64_t swap_kib = DecodeScheduler::query_process_vm_swap_kib();
        const auto& tel = sched.telemetry();

        std::printf("[Phase2 %s] .kvc v2 restore: 0-ULP=%s gen_8tok=%s (load=%.2f GB/s) | "
                    "ERT_inv=%s hq2=%llu dyn_alloc=%llu swap=%llu KiB\n",
                    label, zero_ulp ? "PASS" : "FAIL", seq_eq ? "MATCH" : "DIFF", kload.throughput_gbps,
                    (inv == Q4Error::OK) ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(tel.hq2_promo_violations),
                    static_cast<unsigned long long>(tel.dynamic_vk_allocs),
                    static_cast<unsigned long long>(swap_kib));

        std::remove(kvc_path.c_str());
        sched.shutdown();
        const bool swap_ok = (!strict_tdr) || (swap_kib == 0u);
        return zero_ulp && seq_eq && (inv == Q4Error::OK) &&
               (tel.hq2_promo_violations == 0u) && (tel.dynamic_vk_allocs == 0u) && swap_ok;
    };

    if (!run_phase2_profile(p12_prof, use_wl_fallback ? "Phase2 WL32k 2307" : "Phase2 HL32k 2307")) {
        return 1;
    }
    if (mem_avail_gib >= 13.5 || force_hl264) {
        if (!run_phase2_profile(Q4RuntimeProfile::HEADLESS_264K, "Phase2 HL264k 2307")) {
            return 1;
        }
    } else {
        std::printf("[Phase2 HL264k] Skipped on desktop RAM (MemAvailable=%.2f GiB < 13.5 GiB; pass --force-hl264 on TTY)\n",
                    mem_avail_gib);
    }

    // ========================================================================
    // PHASE 3: WL 32k, seq_len = 512 (Wayland <= 28 ms TDR Slicing & L38-L39 Integrity)
    // ========================================================================
    {
        std::printf("\n--- Phase 3: WL 32k, seq_len = 512 (Wayland TDR & L38-L39 4.5-bpw Integrity) ---\n");
        const auto prompt = make_prompt(512u);
        std::string err;
        DecodeScheduler sched;
        auto ip = make_init_params(Q4RuntimeProfile::WAYLAND_32K, 0u);
        Q4Status st = sched.init(ip, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 3 WL32k init failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }

        PrefillStats ps3{};
        st = sched.prefill_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), &ps3, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "Phase 3 WL32k prefill_tokens failed (%s): %s\n", q4_status_name(st), err.c_str());
            sched.shutdown();
            return 1;
        }
        print_prefill_stats("Phase3 WL32k 512", ps3);

        uint32_t exit_4p5_intact = 0u;
        for (uint32_t l = 38u; l <= 39u; ++l) {
            for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                const Q4ErtEntry& ent = sched.ert_table().entry(l, e);
                if (ert_get_format_id(ent) == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                    ++exit_4p5_intact;
                }
            }
        }
        const Q4Error inv = sched.ert_table().verify_ert_hybrid_invariants(
            kNumLayers, sched.ert_table().allow_exit_boundary_ram4p5());
        const bool tdr_ok = (ps3.max_submit_ms <= 28.0);
        std::printf("[Phase3 WL32k] L38-L39 4.5-bpw intact=%u/512 | ERT_inv=%s | max_submit=%.2f ms vs 28.0 ms (%s)\n",
                    exit_4p5_intact, (inv == Q4Error::OK) ? "PASS" : "FAIL",
                    ps3.max_submit_ms, tdr_ok ? "PASS" : (strict_tdr ? "FAIL" : "WARN_COMPOSITOR"));

        sched.shutdown();
        if (exit_4p5_intact != 512u || inv != Q4Error::OK) {
            std::fprintf(stderr, "FAIL: Phase 3 L38-L39 / ERT integrity violated!\n");
            return 1;
        }
        if (strict_tdr && !tdr_ok) {
            std::fprintf(stderr, "FAIL: Phase 3 Wayland TDR cap (28.0 ms) exceeded under strict TTY!\n");
            return 1;
        }
    }

    std::printf("\nALL PHASE 2A SLICE 3 40-LAYER PREFILL PARITY GATES PASSED!\n");
    return 0;
}
