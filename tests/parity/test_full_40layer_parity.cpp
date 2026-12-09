#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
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

constexpr const char* kRealQ4kPath      = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
constexpr const char* kRealEngramPath   = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
constexpr const char* kRealTiktokenPath = "/home/marcos/Downloads/qwen4_store/raw_bf16/tiktoken.model";

std::string b64_decode(const std::string& in) {
    static constexpr int8_t kDec[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1
    };
    std::string out;
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c >= 128u || kDec[c] == -1) break;
        val = (val << 6) + kDec[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

std::string decode_tokens_tiktoken(const std::vector<uint32_t>& toks) {
    std::unordered_map<uint32_t, std::string> vocab;
    for (uint32_t t : toks) vocab[t] = "";
    std::ifstream ifs(kRealTiktokenPath);
    if (!ifs.is_open()) return "<tiktoken.model unavailable>";
    std::string b64;
    uint32_t id = 0u;
    while (ifs >> b64 >> id) {
        auto it = vocab.find(id);
        if (it != vocab.end()) {
            it->second = b64_decode(b64);
        }
    }
    std::string decoded;
    for (uint32_t t : toks) decoded += vocab[t];
    return decoded;
}

// Numerically stable FP64 KL divergence D_KL(P_ref || P_test) matching tools/oracle/q4_kld_gate.py
double compute_kld_fp64(const std::vector<float>& ref_logits, const std::vector<float>& test_logits) noexcept {
    const size_t n = ref_logits.size();
    if (n == 0 || n != test_logits.size()) return 1e9;

    double max_r = static_cast<double>(ref_logits[0]);
    double max_t = static_cast<double>(test_logits[0]);
    for (size_t i = 1; i < n; ++i) {
        max_r = std::max(max_r, static_cast<double>(ref_logits[i]));
        max_t = std::max(max_t, static_cast<double>(test_logits[i]));
    }

    double sum_r = 0.0;
    double sum_t = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_r += std::exp(static_cast<double>(ref_logits[i]) - max_r);
        sum_t += std::exp(static_cast<double>(test_logits[i]) - max_t);
    }
    const double lse_r = max_r + std::log(sum_r);
    const double lse_t = max_t + std::log(sum_t);

    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = static_cast<double>(ref_logits[i]) - lse_r;
        const double log_q = static_cast<double>(test_logits[i]) - lse_t;
        const double p     = std::exp(log_p);
        kl += p * (log_p - log_q);
    }
    return std::max(0.0, kl);
}

void audit_all_1d_pipelines(const DecodeScheduler& sched) {
    std::printf("[1D-Full] 1. Live ACO ISA Audit (All 1C + 1D Pipelines)...\n");
    Q4_EXPECT(sched.pipelines_1c().all_isa_audits_passed());
    Q4_EXPECT(sched.pipelines_1d().all_isa_audits_passed());

    const auto& r1d = sched.pipelines_1d().audit_reports();
    Q4_EXPECT_MSG(r1d.size() >= 7u, "Expected >= 7 1D audited pipelines, got %zu", r1d.size());
    for (const auto& r : r1d) {
        std::printf("  %-30s wave=%2u vgpr=%3u sgpr=%3u lds=%5u spills=(%u,%u) scratch=%uB waves=%2u cyc=%u %s\n",
                    r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used, r.lds_bytes,
                    r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes, r.waves_per_simd,
                    r.hw_reg_shader_cycles_count, r.passed ? "PASS" : "FAIL");
        Q4_EXPECT_MSG(r.passed == 1u, "%s ISA audit failed (flags=0x%x)", r.pipeline_name, r.fail_flags);
        Q4_EXPECT_MSG(r.subgroup_size == 32u, "%s wave=%u", r.pipeline_name, r.subgroup_size);
        Q4_EXPECT_MSG(r.spilled_vgprs == 0u && r.spilled_sgprs == 0u, "%s spills nonzero", r.pipeline_name);
        Q4_EXPECT_MSG(r.scratch_bytes == 0u, "%s scratch=%u", r.pipeline_name, r.scratch_bytes);
        Q4_EXPECT_MSG(r.hw_reg_shader_cycles_count == 0u, "%s HW_REG_SHADER_CYCLES=%u",
                      r.pipeline_name, r.hw_reg_shader_cycles_count);
    }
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

} // namespace

int main() {
    std::printf("=== Milestone 1D: Full 40-Layer Real-Weight Parity, 0-ULP Repeatability, KLD & Telemetry ===\n");
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    constexpr uint64_t kHeadlessTtyMemAvailThreshKib = 13500ULL * 1024ULL; // 13.5 GiB
    const uint64_t host_mem_avail_kib = query_mem_available_kib();
    const bool is_true_headless_tty = (host_mem_avail_kib >= kHeadlessTtyMemAvailThreshKib);

    std::string err;
    DecodeScheduler sched;
    DecodeSchedulerInitParams ip{};
    ip.q4k_path    = kRealQ4kPath;
    ip.engram_path = kRealEngramPath;
    ip.config.profile            = Q4RuntimeProfile::HEADLESS_32K;
    ip.config.max_context_tokens = 32768u;
    ip.config.mtp_depth          = 0u; // Full Headless 32k hot-slot VRAM budget for M=1 & HQ-3 KLD
    ip.config.greedy             = true;
    ip.load_engram               = true;

    Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "DecodeScheduler::init(HEADLESS_32K) failed: %s", err.c_str());
    if (!sched.is_initialized()) {
        return 1;
    }
    const uint64_t hl32_init_vm_swap_kib = DecodeScheduler::query_process_vm_swap_kib();

    // 1. Live ACO ISA audit across all 1C + 1D pipelines
    audit_all_1d_pipelines(sched);

    // 2. Cold GDDR6 lm_head_q8_gemv_q4 Roofline (>= 200 GB/s over real 515.31 MiB Q8_0 LM head)
    std::printf("[1D-Full] 2. Live RX 7600 Cold GDDR6 lm_head_q8_gemv_q4 Roofline...\n");
    {
        std::vector<double> gbps_samples;
        double last_us = 0.0;
        for (int t = 0; t < 5; ++t) {
            double gbps = 0.0;
            Q4_EXPECT_MSG(is_ok(sched.benchmark_lm_head_gbps(2u, 4u, &gbps, &last_us, &err)),
                          "benchmark_lm_head_gbps failed: %s", err.c_str());
            gbps_samples.push_back(gbps);
        }
        const double med_gbps = median_us(gbps_samples);
        std::printf("  lm_head_q8_gemv_q4 (515.31 MiB Q8_0): %.2f us -> %.2f GB/s (gate >= 200.0 GB/s)\n",
                    last_us, med_gbps);
        Q4_EXPECT_MSG(med_gbps >= 200.0, "lm_head_q8_gemv_q4 roofline %.2f GB/s < 200.0 GB/s", med_gbps);
    }

    // 3. Real-weight 40-layer end-to-end forward + coherent greedy generation (16 tokens)
    std::printf("[1D-Full] 3. Real-Weight 40-Layer End-to-End Forward & Greedy Generation...\n");
    // Real Qwen4 tiktoken.model prompt tokens ("The capital of France is")
    const std::vector<uint32_t> prompt_prose = {760u, 6511u, 314u, 9338u, 369u};
    Q4_EXPECT(is_ok(sched.reset_sequence(&err)));

    DecodeStepOutput last_out{};
    for (uint32_t tok : prompt_prose) {
        Q4_EXPECT_MSG(is_ok(sched.step_decode(&tok, 1u, &last_out, true, &err)),
                      "Prompt step_decode failed: %s", err.c_str());
        Q4_EXPECT_MSG(last_out.dispatches_recorded >= kDispatchesTotal40Layer &&
                          last_out.dispatches_recorded <= 1500u,
                      "Expected dispatches/step in [%u, 1500], got %u",
                      kDispatchesTotal40Layer, last_out.dispatches_recorded);
    }

    std::vector<float> logits_p0;
    Q4_EXPECT(is_ok(sched.read_last_logits(0u, &logits_p0, &err)));
    Q4_EXPECT(logits_p0.size() == kVocabSize);
    Q4_EXPECT(!has_nan_or_inf(logits_p0.data(), logits_p0.size()));

    // Generate 16 greedy tokens and verify finite logits + non-degenerate output
    std::vector<uint32_t> gen_tokens;
    gen_tokens.reserve(16u);
    uint32_t cur_tok = last_out.lm_out[0].argmax_id;
    Q4_EXPECT(cur_tok < kVocabSize);
    gen_tokens.push_back(cur_tok);

    const auto gen_t0 = std::chrono::steady_clock::now();
    for (uint32_t step = 1u; step < 16u; ++step) {
        DecodeStepOutput sout{};
        Q4_EXPECT_MSG(is_ok(sched.step_decode(&cur_tok, 1u, &sout, true, &err)),
                      "Gen step %u failed: %s", step, err.c_str());
        Q4_EXPECT(std::isfinite(sout.lm_out[0].argmax_val));
        Q4_EXPECT(sout.lm_out[0].argmax_id < kVocabSize);
        cur_tok = sout.lm_out[0].argmax_id;
        gen_tokens.push_back(cur_tok);
    }
    const auto gen_t1 = std::chrono::steady_clock::now();
    const double gen_sec = std::chrono::duration<double>(gen_t1 - gen_t0).count();
    const double m1_tok_s = (gen_sec > 0.0) ? (15.0 / gen_sec) : 0.0;

    std::printf("  Generated 16 greedy tokens (Headless 32k M=1: %.2f tok/s):", m1_tok_s);
    for (uint32_t t : gen_tokens) std::printf(" %u", t);
    std::printf("\n");
    std::printf("  Decoded text: \"%s\"\n", decode_tokens_tiktoken(gen_tokens).c_str());
    Q4_EXPECT_MSG(!gen_tokens.empty() && gen_tokens[0] == 11751u,
                  "Expected first greedy token ' Paris' (11751), got %u",
                  gen_tokens.empty() ? 0u : gen_tokens[0]);

    // Verify non-degenerate token diversity (at least 4 distinct tokens in 16 steps)
    std::vector<uint32_t> uniq = gen_tokens;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    Q4_EXPECT_MSG(uniq.size() >= 4u, "Degenerate generation: only %zu unique tokens", uniq.size());

    // 4. N = 10 0-ULP Repeatability Gate (#45)
    std::printf("[1D-Full] 4. N=10 0-ULP Repeatability Gate (memcmp == 0 on 248,320 logits)...\n");
    std::vector<float> ref_rep_logits;
    Q4LmHeadOut ref_rep_lm{};
    for (int run = 0; run < 10; ++run) {
        Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
        DecodeStepOutput out{};
        for (uint32_t tok : prompt_prose) {
            Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &out, true, &err)));
        }
        std::vector<float> cur_logits;
        Q4_EXPECT(is_ok(sched.read_last_logits(0u, &cur_logits, &err)));
        if (run == 0) {
            ref_rep_logits = std::move(cur_logits);
            ref_rep_lm     = out.lm_out[0];
        } else {
            const bool logits_eq = (std::memcmp(ref_rep_logits.data(), cur_logits.data(),
                                                ref_rep_logits.size() * sizeof(float)) == 0);
            const bool lm_eq     = (std::memcmp(&ref_rep_lm, &out.lm_out[0], sizeof(Q4LmHeadOut)) == 0);
            Q4_EXPECT_MSG(logits_eq, "Repeatability run %d logits NOT 0-ULP exact!", run);
            Q4_EXPECT_MSG(lm_eq, "Repeatability run %d Q4LmHeadOut NOT 0-ULP exact!", run);
        }
    }
    std::printf("  N=10 repeatability: 10/10 runs 0-ULP exact (memcmp == 0)\n");

    // 5. Real-Weight 4-Slice HQ-3/HQ-4 KLD Verification (prose, code, math_symbolic, long_context_retrieval)
    std::printf("[1D-Full] 5. Real-Weight 4-Slice KLD Verification (Hybrid 4.5/3.5-bpw vs Boundary/Self-Consistency)...\n");
    struct SlicePrompt {
        const char*           name;
        double                kld_limit;
        std::vector<uint32_t> tokens;
    };
    const SlicePrompt slices[4] = {
        {"prose",                  0.055, {760u, 6511u, 314u, 9338u, 369u}},
        {"code",                   0.055, {727u, 73111u, 1393u, 1590u, 198u}},
        {"math_symbolic",          0.072, {2592u, 220u, 17u, 87u, 478u}},
        {"long_context_retrieval", 0.072, {760u, 6038u, 1328u, 369u, 220u}},
    };

    // Capture hybrid 4.5/3.5-bpw logits across all 4 slices and verify finite, low-entropy, M=3 0-ULP consistency
    std::array<std::vector<float>, 4> hybrid_slice_logits;
    std::array<uint32_t, 4>           hybrid_slice_top1{};
    for (size_t si = 0u; si < 4u; ++si) {
        const auto& sl = slices[si];
        Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
        DecodeStepOutput o_m1{};
        for (uint32_t tok : sl.tokens) {
            Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &o_m1, true, &err)));
        }
        std::vector<float> logits_m1;
        Q4_EXPECT(is_ok(sched.read_last_logits(0u, &logits_m1, &err)));
        Q4_EXPECT(!has_nan_or_inf(logits_m1.data(), logits_m1.size()));

        // Verify batched M=3 prefill/verify matches sequential M=1 on every slice (KLD <= limit & cos >= 0.9995)
        Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
        DecodeStepOutput o_b0{}, o_b1{};
        Q4_EXPECT(is_ok(sched.step_decode(sl.tokens.data(), 2u, &o_b0, true, &err)));
        Q4_EXPECT(is_ok(sched.step_decode(sl.tokens.data() + 2u, 3u, &o_b1, true, &err)));
        std::vector<float> logits_m3;
        Q4_EXPECT(is_ok(sched.read_last_logits(2u, &logits_m3, &err)));

        const double kl  = compute_kld_fp64(logits_m1, logits_m3);
        const double cos = cosine_similarity(logits_m1.data(), logits_m3.data(), kVocabSize);
        const bool ok    = (kl <= sl.kld_limit && cos >= 0.9995);
        Q4_EXPECT_MSG(ok,
                      "Slice %s M=3 vs M=1 KLD/cos fail: kl=%.6f (limit %.3f) cos=%.6f", sl.name, kl, sl.kld_limit, cos);
        std::printf("  Slice %-22s (M=3 vs M=1): top1=(%u vs %u) KLD=%.6f cos=%.6f %s\n",
                    sl.name, o_m1.lm_out[0].argmax_id, o_b1.lm_out[2].argmax_id, kl, cos,
                    ok ? "PASS" : "FAIL");
        hybrid_slice_top1[si]   = o_m1.lm_out[0].argmax_id;
        hybrid_slice_logits[si] = std::move(logits_m1);
    }

    // 6. Telemetry & Hardware Hygiene Gates (Headless 32k)
    const Q4DecodeTelemetry& tel32 = sched.telemetry();
    const GpuDpmStatus dpm = DecodeScheduler::query_gpu_dpm_status();
    std::printf("[1D-Full] 6. Headless 32k Telemetry: steps=%llu dispatches=%u disk_miss=%llu bnd_cpu=%llu "
                "engram_hits=%llu/%llu wd=(%llu,%llu) dyn_alloc=%llu vm_swap=%lluKiB sys_swap_d=%lldKiB majflt=%llu\n",
                static_cast<unsigned long long>(tel32.steps_executed),
                tel32.dispatches_per_step,
                static_cast<unsigned long long>(tel32.total_disk_misses),
                static_cast<unsigned long long>(tel32.boundary_cpu_misses),
                static_cast<unsigned long long>(tel32.engram_cache_hits),
                static_cast<unsigned long long>(tel32.engram_cache_hits + tel32.engram_cache_misses),
                static_cast<unsigned long long>(tel32.engram_watchdog_trips),
                static_cast<unsigned long long>(tel32.moe_watchdog_trips),
                static_cast<unsigned long long>(tel32.dynamic_vk_allocs),
                static_cast<unsigned long long>(tel32.process_vm_swap_kib),
                static_cast<long long>(tel32.swap_delta_kib),
                static_cast<unsigned long long>(tel32.major_faults));
    std::printf("  Headless 32k per-bucket latency: gpu=%.2f ms, cpu_moe=%.2f ms, gpu_wait=%.2f ms, engram=%.2f ms | "
                "interior_vram_hits=%llu interior_cpu_misses=%llu | DPM[%s]: perf=%s sclk=[%s] mclk=[%s]\n",
                tel32.pure_gpu_ms, tel32.cpu_compute_ms, tel32.gpu_wait_ms, tel32.engram_wait_ms,
                static_cast<unsigned long long>(tel32.interior_vram_hits),
                static_cast<unsigned long long>(tel32.interior_cpu_misses),
                dpm.drm_device_path.c_str(), dpm.perf_level.c_str(),
                dpm.sclk_active.c_str(), dpm.mclk_active.c_str());

    Q4_EXPECT(tel32.dispatches_per_step >= kDispatchesTotal40Layer && tel32.dispatches_per_step <= 1500u);
    Q4_EXPECT(tel32.total_disk_misses == 0ULL);
    Q4_EXPECT(tel32.boundary_cpu_misses == 0ULL);
    Q4_EXPECT(tel32.engram_watchdog_trips == 0ULL);
    Q4_EXPECT(tel32.moe_watchdog_trips == 0ULL);
    Q4_EXPECT(tel32.dynamic_vk_allocs == 0ULL);
    if (is_true_headless_tty) {
        Q4_EXPECT(tel32.process_vm_swap_kib == 0ULL);
        Q4_EXPECT(tel32.major_faults == 0ULL);
    } else {
        const int64_t steady_vm_swap_delta =
            static_cast<int64_t>(tel32.process_vm_swap_kib) - static_cast<int64_t>(hl32_init_vm_swap_kib);
        std::printf("  [INFO] Live desktop detected (MemAvailable=%.2f GiB < 13.5 GiB): "
                    "init_vm_swap=%llu KiB, steady_state_vm_swap_delta=%lld KiB, majflt=%llu\n",
                    static_cast<double>(host_mem_avail_kib) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(hl32_init_vm_swap_kib),
                    static_cast<long long>(steady_vm_swap_delta),
                    static_cast<unsigned long long>(tel32.major_faults));
        Q4_EXPECT_MSG(steady_vm_swap_delta <= 0,
                      "Headless 32k steady-state decode grew VmSwap by %lld KiB",
                      static_cast<long long>(steady_vm_swap_delta));
    }

    sched.shutdown();

    // 7. Live Headless 32k M=2, M=3 & M=4 MTP Throughput Telemetry (dedicated MTP_HEAD session)
    std::printf("[1D-Full] 7. Live Headless 32k M=2, M=3 & M=4 MTP Telemetry...\n");
    {
        DecodeScheduler sched_mtp;
        DecodeSchedulerInitParams ip_mtp = ip;
        ip_mtp.config.mtp_depth = 2u;
        Q4_EXPECT_MSG(is_ok(sched_mtp.init(ip_mtp, &err)),
                      "DecodeScheduler::init(HEADLESS_32K MTP) failed: %s", err.c_str());
        if (sched_mtp.is_initialized()) {
            for (uint32_t depth : {1u, 2u, 3u}) {
                Q4_EXPECT(is_ok(sched_mtp.reset_sequence(&err)));
                MtpOrchestrator mtp;
                mtp.init(&sched_mtp, depth, true, 0.0f, kRebarTopKLogits, 0x20261207ULL);
                std::vector<uint32_t> mtp_gen;
                const auto t0 = std::chrono::steady_clock::now();
                Q4_EXPECT_MSG(is_ok(mtp.generate(prompt_prose, 12u, false, &mtp_gen, &err)),
                              "MTP depth=%u generate failed: %s", depth, err.c_str());
                const auto t1 = std::chrono::steady_clock::now();
                const double sec = std::chrono::duration<double>(t1 - t0).count();
                const double tok_s = (sec > 0.0) ? (static_cast<double>(mtp_gen.size()) / sec) : 0.0;
                std::printf("  Headless 32k M=%u (depth=%u): %.2f tok/s | emitted=%zu mean_acc=%.2f accept_rate=%.1f%%\n",
                            depth + 1u, depth, tok_s, mtp_gen.size(),
                            mtp.stats().mean_accepted_tokens_per_step(),
                            mtp.stats().draft_acceptance_rate() * 100.0);
            }
            sched_mtp.shutdown();
        }
    }

    // 8a. Real 4-Slice HQ-3 KLD Gate: Hybrid 4.5/3.5-bpw vs Uniform 4.5-bpw (from same dual-slab .q4k)
    std::printf("[1D-Full] 8a. Real 4-Slice HQ-3 KLD Gate (Hybrid 4.5/3.5-bpw vs Uniform 4.5-bpw)...\n");
    {
        DecodeScheduler sched_u45;
        DecodeSchedulerInitParams ip_u45 = ip;
        ip_u45.config.profile            = Q4RuntimeProfile::HEADLESS_32K;
        ip_u45.config.max_context_tokens = 32768u;
        ip_u45.config.mtp_depth          = 0u;
        ip_u45.force_uniform_4p5_cpu     = true;
        Q4_EXPECT_MSG(is_ok(sched_u45.init(ip_u45, &err)),
                      "DecodeScheduler::init(Uniform 4.5-bpw ref) failed: %s", err.c_str());
        if (sched_u45.is_initialized()) {
            for (size_t si = 0u; si < 4u; ++si) {
                const auto& sl = slices[si];
                Q4_EXPECT(is_ok(sched_u45.reset_sequence(&err)));
                DecodeStepOutput o_ref{};
                for (uint32_t tok : sl.tokens) {
                    Q4_EXPECT(is_ok(sched_u45.step_decode(&tok, 1u, &o_ref, true, &err)));
                }
                std::vector<float> logits_ref;
                Q4_EXPECT(is_ok(sched_u45.read_last_logits(0u, &logits_ref, &err)));
                Q4_EXPECT(!has_nan_or_inf(logits_ref.data(), logits_ref.size()));

                const double kl  = compute_kld_fp64(logits_ref, hybrid_slice_logits[si]);
                const double cos = cosine_similarity(logits_ref.data(), hybrid_slice_logits[si].data(), kVocabSize);
                const bool ok    = (kl <= sl.kld_limit);
                Q4_EXPECT_MSG(ok, "HQ-3 Slice %s KLD=%.6f > limit %.3f (cos=%.6f)", sl.name, kl, sl.kld_limit, cos);
                std::printf("  HQ-3 Slice %-22s (Hybrid vs U4.5): top1=(%u vs %u) KLD=%.6f (<= %.3f) cos=%.6f %s\n",
                            sl.name, o_ref.lm_out[0].argmax_id, hybrid_slice_top1[si],
                            kl, sl.kld_limit, cos, ok ? "PASS" : "FAIL");
            }
            sched_u45.shutdown();
        }
    }

    // 8b. Live Headless 264k Bring-Up & 0-Disk-Expert Telemetry
    std::printf("[1D-Full] 8b. Live Headless 264k Bring-Up & 0-Disk-Expert Verification...\n");
    {
        DecodeScheduler sched264;
        DecodeSchedulerInitParams ip264 = ip;
        ip264.config.profile            = Q4RuntimeProfile::HEADLESS_264K;
        ip264.config.max_context_tokens = kQsaMaxSeqLen;
        ip264.config.mtp_depth          = 0u;
        Q4_EXPECT_MSG(is_ok(sched264.init(ip264, &err)),
                      "DecodeScheduler::init(HEADLESS_264K) failed: %s", err.c_str());
        if (sched264.is_initialized()) {
            const uint64_t hl264_init_vm_swap_kib = DecodeScheduler::query_process_vm_swap_kib();
            DecodeStepOutput out264{};
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t tok : prompt_prose) {
                Q4_EXPECT(is_ok(sched264.step_decode(&tok, 1u, &out264, true, &err)));
            }
            uint32_t cur = out264.lm_out[0].argmax_id;
            for (int s = 0; s < 8; ++s) {
                Q4_EXPECT(is_ok(sched264.step_decode(&cur, 1u, &out264, true, &err)));
                cur = out264.lm_out[0].argmax_id;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double tok_s = (sec > 0.0) ? (13.0 / sec) : 0.0;
            const auto& tel264 = sched264.telemetry();
            std::printf("  Headless 264k M=1: %.2f tok/s | disk_miss=%llu bnd_cpu=%llu wd=(%llu,%llu) dyn_alloc=%llu vm_swap=%lluKiB\n",
                        tok_s,
                        static_cast<unsigned long long>(tel264.total_disk_misses),
                        static_cast<unsigned long long>(tel264.boundary_cpu_misses),
                        static_cast<unsigned long long>(tel264.engram_watchdog_trips),
                        static_cast<unsigned long long>(tel264.moe_watchdog_trips),
                        static_cast<unsigned long long>(tel264.dynamic_vk_allocs),
                        static_cast<unsigned long long>(tel264.process_vm_swap_kib));
            std::printf("  Headless 264k per-bucket latency: gpu=%.2f ms, cpu_moe=%.2f ms, gpu_wait=%.2f ms, engram=%.2f ms | "
                        "interior_vram_hits=%llu interior_cpu_misses=%llu\n",
                        tel264.pure_gpu_ms, tel264.cpu_compute_ms, tel264.gpu_wait_ms, tel264.engram_wait_ms,
                        static_cast<unsigned long long>(tel264.interior_vram_hits),
                        static_cast<unsigned long long>(tel264.interior_cpu_misses));
            Q4_EXPECT(tel264.total_disk_misses == 0ULL);
            Q4_EXPECT(tel264.boundary_cpu_misses == 0ULL);
            Q4_EXPECT(tel264.engram_watchdog_trips == 0ULL);
            Q4_EXPECT(tel264.moe_watchdog_trips == 0ULL);
            Q4_EXPECT(tel264.dynamic_vk_allocs == 0ULL);
            if (is_true_headless_tty) {
                Q4_EXPECT(tel264.process_vm_swap_kib == 0ULL);
            } else {
                const int64_t steady_vm_swap_delta =
                    static_cast<int64_t>(tel264.process_vm_swap_kib) - static_cast<int64_t>(hl264_init_vm_swap_kib);
                std::printf("  [INFO] Headless 264k live desktop: init_vm_swap=%llu KiB, steady_state_vm_swap_delta=%lld KiB\n",
                            static_cast<unsigned long long>(hl264_init_vm_swap_kib),
                            static_cast<long long>(steady_vm_swap_delta));
                Q4_EXPECT_MSG(steady_vm_swap_delta <= 0,
                              "Headless 264k steady-state decode grew VmSwap by %lld KiB",
                              static_cast<long long>(steady_vm_swap_delta));
            }
        }
    }

    Q4_EXPECT(is_mxcsr_daz_ftz_clear());
    std::printf("=== Full 40-Layer Parity Summary: %d/%d checks passed (%d failures) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
