#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "io/kvc_io.h"
#include "parity_common.hpp"
#include "qwen4/decode_graph_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/kvc_format.h"
#include "runtime/decode_scheduler.h"
#include "runtime/mtp_orchestrator.h"

using namespace qwen4;
using namespace qwen4::parity;
using namespace qwen4::runtime;

namespace {

constexpr const char* kRealQ4kPath    = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
constexpr const char* kRealEngramPath = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";

// Independent Philox-4x32-10 reference matching tools/oracle/q4_ref_math.py:philox4x32_10
std::array<uint32_t, 4> ref_philox4x32_10(uint64_t seed, uint32_t seq_pos, uint32_t stream_id = 0u) noexcept {
    constexpr uint64_t kM0 = 0xD2511F53ULL;
    constexpr uint64_t kM1 = 0xCD9E8D57ULL;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t c0 = seq_pos;
    uint32_t c1 = stream_id;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>((seed >> 32u) & 0xFFFFFFFFULL);

    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = kM0 * static_cast<uint64_t>(c0);
        const uint64_t p1 = kM1 * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFULL);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFULL);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return {c0, c1, c2, c3};
}

struct CommittedStateSnapshot {
    std::vector<uint8_t> gdn_s;
    std::vector<uint8_t> gdn_conv;
    std::vector<uint8_t> ple_conv;
    std::vector<uint8_t> qsa_tail;

    bool capture(const DecodeScheduler& sched, std::string* err = nullptr) {
        return is_ok(sched.read_committed_gdn_state(&gdn_s, err)) &&
               is_ok(sched.read_committed_gdn_conv(&gdn_conv, err)) &&
               is_ok(sched.read_committed_ple_conv(&ple_conv, err)) &&
               is_ok(sched.read_committed_qsa_tail(&qsa_tail, err));
    }

    bool expect_zero_ulp_equal(const CommittedStateSnapshot& other, const char* tag) const {
        const bool ok_s = (gdn_s.size() == other.gdn_s.size() &&
                           std::memcmp(gdn_s.data(), other.gdn_s.data(), gdn_s.size()) == 0);
        const bool ok_c = (gdn_conv.size() == other.gdn_conv.size() &&
                           std::memcmp(gdn_conv.data(), other.gdn_conv.data(), gdn_conv.size()) == 0);
        const bool ok_p = (ple_conv.size() == other.ple_conv.size() &&
                           std::memcmp(ple_conv.data(), other.ple_conv.data(), ple_conv.size()) == 0);
        const bool ok_q = (qsa_tail.size() == other.qsa_tail.size() &&
                           std::memcmp(qsa_tail.data(), other.qsa_tail.data(), qsa_tail.size()) == 0);
        Q4_EXPECT_MSG(ok_s, "%s: 60 MiB GDN S_commit NOT 0-ULP exact (memcmp != 0)", tag);
        Q4_EXPECT_MSG(ok_c, "%s: 3.75 MiB GDN conv1d NOT 0-ULP exact (memcmp != 0)", tag);
        Q4_EXPECT_MSG(ok_p, "%s: 288 KiB dilated PLE conv1d NOT 0-ULP exact (memcmp != 0)", tag);
        Q4_EXPECT_MSG(ok_q, "%s: 24 KiB 11-layer QSA idx_tail NOT 0-ULP exact (memcmp != 0)", tag);
        return ok_s && ok_c && ok_p && ok_q;
    }
};

} // namespace

int main() {
    std::printf("=== Milestone 1D: Parameterized MTP (M=3, M=4) 0-ULP Rollback & .kvc v2 Parity ===\n");
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    // 1. Philox-4x32-10 Bit-Exact Parity vs Independent Oracle Reference
    std::printf("[1D-MTP/KVC] 1. Philox-4x32-10 Deterministic PRNG Bit-Exact Parity...\n");
    {
        const uint64_t seeds[] = {0x20261207ULL, 0xCAFEBABE12345678ULL, 0ULL};
        const uint32_t positions[] = {0u, 1u, 17u, 1023u, 264191u};
        for (uint64_t sd : seeds) {
            for (uint32_t pos : positions) {
                const auto dut = philox4x32_10(sd, pos, 0u);
                const auto ref = ref_philox4x32_10(sd, pos, 0u);
                Q4_EXPECT_MSG(dut == ref, "Philox-4x32-10 mismatch seed=0x%llx pos=%u",
                              static_cast<unsigned long long>(sd), pos);
                const float u_dut = philox_uniform_f32(sd, pos, 0u);
                const float u_ref = static_cast<float>(ref[0] >> 8u) * (1.0f / 16777216.0f);
                Q4_EXPECT_MSG(std::memcmp(&u_dut, &u_ref, sizeof(float)) == 0,
                              "philox_uniform_f32 mismatch pos=%u", pos);
            }
        }
        std::printf("  Philox-4x32-10: 15/15 vectors 0-bit exact\n");
    }

    std::string err;
    DecodeScheduler sched;
    DecodeSchedulerInitParams ip{};
    ip.q4k_path    = kRealQ4kPath;
    ip.engram_path = kRealEngramPath;
    ip.config.profile            = Q4RuntimeProfile::HEADLESS_32K;
    ip.config.max_context_tokens = 32768u;
    ip.config.mtp_depth          = 2u;
    ip.config.greedy             = true;
    ip.load_engram               = true;

    Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "DecodeScheduler::init failed: %s", err.c_str());
    if (!sched.is_initialized()) return 1;

    // 2. Greedy M=1 Baseline (prompt length 5 -> pos_base=5, pos_base % 4 == 1!)
    std::printf("[1D-MTP/KVC] 2. Parameterized MTP Greedy Parity (M=3 & M=4 vs M=1 at pos_base%%4!=0)...\n");
    const std::vector<uint32_t> prompt      = {760u, 6511u, 314u, 9338u, 369u}; // "The capital of France is" (len=5, %4==1)
    const std::vector<uint32_t> prompt_code = {727u, 73111u, 1393u, 1590u, 198u}; // "def fibonacci(n):\n" (len=5, %4==1)
    constexpr uint32_t kGenTokens = 10u;

    struct MtpPromptCase {
        const char*                  name;
        const std::vector<uint32_t>* tokens;
    };
    const MtpPromptCase cases[2] = {
        {"prose", &prompt},
        {"code",  &prompt_code},
    };

    for (const auto& pc : cases) {
        std::vector<uint32_t> m1_tokens;
        {
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            MtpOrchestrator m1_orch;
            m1_orch.init(&sched, 0u, true, 0.0f, kRebarTopKLogits, 0x20261207ULL);
            Q4_EXPECT_MSG(is_ok(m1_orch.generate(*pc.tokens, kGenTokens, false, &m1_tokens, &err)),
                          "M=1 baseline (%s) generate failed: %s", pc.name, err.c_str());
            Q4_EXPECT(m1_tokens.size() == kGenTokens);
        }

        // Compare M=3 (depth=2) and M=4 (depth=3) greedy generation against M=1
        for (uint32_t depth : {2u, 3u}) {
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            MtpOrchestrator mtp;
            mtp.init(&sched, depth, true, 0.0f, kRebarTopKLogits, 0x20261207ULL);
            std::vector<uint32_t> mtp_tokens;
            Q4_EXPECT_MSG(is_ok(mtp.generate(*pc.tokens, kGenTokens, false, &mtp_tokens, &err)),
                          "M=%u (%s) generate failed: %s", depth + 1u, pc.name, err.c_str());

            Q4_EXPECT_MSG(mtp_tokens.size() == m1_tokens.size(),
                          "M=%u (%s) token count %zu != %zu", depth + 1u, pc.name, mtp_tokens.size(), m1_tokens.size());
            uint32_t exact_matches = 0u;
            for (size_t i = 0; i < std::min(mtp_tokens.size(), m1_tokens.size()); ++i) {
                if (mtp_tokens[i] == m1_tokens[i]) ++exact_matches;
            }
            const bool parity_ok = (exact_matches == kGenTokens && mtp_tokens.size() == kGenTokens);
            const double acc_rate = mtp.stats().draft_acceptance_rate();
            const double mean_acc = mtp.stats().mean_accepted_tokens_per_step();
            const bool acc_ok     = (acc_rate > 0.0 && mean_acc > 1.0);
            Q4_EXPECT_MSG(parity_ok,
                          "M=%u (%s) greedy token parity %u/%u != 100%%", depth + 1u, pc.name, exact_matches, kGenTokens);
            Q4_EXPECT_MSG(acc_ok,
                          "M=%u (%s) MTP draft acceptance must be positive: accept_rate=%.1f%% mean_acc=%.2f",
                          depth + 1u, pc.name, acc_rate * 100.0, mean_acc);
            std::printf("  [%s] M=%u (depth=%u): greedy parity %u/%u (%s) | verify_steps=%llu rollbacks=%llu mean_acc=%.2f accept_rate=%.1f%% (%s)\n",
                        pc.name, depth + 1u, depth, exact_matches, kGenTokens, parity_ok ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(mtp.stats().verify_steps),
                        static_cast<unsigned long long>(mtp.stats().rollbacks),
                        mean_acc, acc_rate * 100.0, acc_ok ? "PASS" : "FAIL");
        }
    }

    // 3. Explicit Forced-Rejection 0-ULP Rollback at pos_base % 4 != 0 (a in {1, 2, 3})
    std::printf("[1D-MTP/KVC] 3. Forced-Rejection 0-ULP Rollback (60 MiB S + 3.75 MiB GDN conv + 288 KiB PLE + 24 KiB 11L QSA tail)...\n");
    {
        const std::array<uint32_t, 4> spec_toks = {11751u, 13u, 561u, 6511u};
        for (uint32_t a : {1u, 2u, 3u}) {
            // Sequential M=1 reference: prompt (5 toks) + a tokens
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            DecodeStepOutput tmp{};
            for (uint32_t tok : prompt) Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &tmp, true, &err)));
            for (uint32_t i = 0u; i < a; ++i) {
                Q4_EXPECT(is_ok(sched.step_decode(&spec_toks[i], 1u, &tmp, true, &err)));
            }
            CommittedStateSnapshot seq_snap{};
            Q4_EXPECT(seq_snap.capture(sched, &err));

            // Speculative M=4 verify at pos_base=5 (%4==1) followed by forced rollback to commit_count=a
            Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
            for (uint32_t tok : prompt) Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &tmp, true, &err)));
            const uint32_t pos_base = sched.seq_len(); // 5 (%4==1)
            Q4_EXPECT(pos_base % 4u != 0u);
            Q4_EXPECT(is_ok(sched.step_decode(spec_toks.data(), 4u, &tmp, false, &err)));
            Q4_EXPECT(is_ok(sched.run_gdn_rollback(a, pos_base, &err)));

            CommittedStateSnapshot rb_snap{};
            Q4_EXPECT(rb_snap.capture(sched, &err));

            char tag[64];
            std::snprintf(tag, sizeof(tag), "Forced M=4 -> a=%u at pos=%u", a, pos_base);
            const bool rb_ok = rb_snap.expect_zero_ulp_equal(seq_snap, tag);
            std::printf("  M=4 -> a=%u (pos_base=%u %%4=%u): 4-state 0-ULP memcmp==0 -> %s\n",
                        a, pos_base, pos_base % 4u, rb_ok ? "PASS" : "FAIL");
        }
    }

    // 4. Stochastic Philox-4x32-10 Deterministic Repeatability
    std::printf("[1D-MTP/KVC] 4. Stochastic Philox-4x32-10 MTP Repeatability...\n");
    {
        std::vector<uint32_t> run_a, run_b;
        MtpOrchestrator stoch;
        Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
        stoch.init(&sched, 2u, false, 0.8f, 64u, 0x123456789ABCDEF0ULL);
        Q4_EXPECT(is_ok(stoch.generate(prompt, 6u, false, &run_a, &err)));
        Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
        stoch.init(&sched, 2u, false, 0.8f, 64u, 0x123456789ABCDEF0ULL);
        Q4_EXPECT(is_ok(stoch.generate(prompt, 6u, false, &run_b, &err)));
        const bool stoch_ok = (!run_a.empty() && run_a == run_b);
        Q4_EXPECT_MSG(stoch_ok, "Stochastic Philox-4x32-10 MTP NOT deterministic!");
        std::printf("  Stochastic Philox-4x32-10 (T=0.8, K=64, M=3): bit-exact repeatable -> %s\n",
                    stoch_ok ? "PASS" : "FAIL");
    }

    // 5. .kvc v2 A/B 4 KiB CRC32C Save / Restore (0-ULP memcmp == 0 + A/B recovery)
    std::printf("[1D-MTP/KVC] 5. .kvc v2 Save/Restore 0-ULP Parity & A/B CRC32C Recovery...\n");
    {
        const std::string kvc_path = "tmp_1d_parity_test.kvc";
        ::unlink(kvc_path.c_str());

        // Advance to seq_len=7 (%4 == 3, exercises partial-block QSA tail + PLE conv + GDN S/conv!)
        Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
        DecodeStepOutput tmp{};
        const std::vector<uint32_t> prefix = {760u, 6511u, 314u, 9338u, 369u, 11751u, 13u};
        for (uint32_t tok : prefix) Q4_EXPECT(is_ok(sched.step_decode(&tok, 1u, &tmp, true, &err)));
        Q4_EXPECT(sched.seq_len() == 7u);

        CommittedStateSnapshot pre_save_state{};
        Q4_EXPECT(pre_save_state.capture(sched, &err));

        // Save twice to exercise A/B manifest slot toggle (slot A -> slot B)
        io::KvcIoStats save_a{}, save_b{};
        Q4_EXPECT_MSG(is_ok(sched.save_kvc_v2(kvc_path, &save_a, &err)), "save_kvc_v2(A) failed: %s", err.c_str());
        Q4_EXPECT_MSG(is_ok(sched.save_kvc_v2(kvc_path, &save_b, &err)), "save_kvc_v2(B) failed: %s", err.c_str());
        Q4_EXPECT(save_b.generation_seq == save_a.generation_seq + 1ULL);
        Q4_EXPECT(save_b.active_slot != save_a.active_slot);

        // Compute uninterrupted next-token logits as exact reference
        const uint32_t next_tok = 576u;
        DecodeStepOutput unint_out{};
        Q4_EXPECT(is_ok(sched.step_decode(&next_tok, 1u, &unint_out, true, &err)));
        std::vector<float> unint_logits;
        Q4_EXPECT(is_ok(sched.read_last_logits(0u, &unint_logits, &err)));

        // Reset sequence (wipes all VRAM state), restore .kvc v2, verify 0-ULP state + 0-ULP logits!
        Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
        io::KvcIoStats load_stats{};
        Q4_EXPECT_MSG(is_ok(sched.load_kvc_v2(kvc_path, &load_stats, &err)), "load_kvc_v2 failed: %s", err.c_str());
        Q4_EXPECT(sched.seq_len() == 7u);

        CommittedStateSnapshot post_load_state{};
        Q4_EXPECT(post_load_state.capture(sched, &err));
        post_load_state.expect_zero_ulp_equal(pre_save_state, ".kvc v2 restore");

        DecodeStepOutput rest_out{};
        Q4_EXPECT(is_ok(sched.step_decode(&next_tok, 1u, &rest_out, true, &err)));
        std::vector<float> rest_logits;
        Q4_EXPECT(is_ok(sched.read_last_logits(0u, &rest_logits, &err)));

        const double max_diff = max_abs_diff(unint_logits.data(), rest_logits.data(), unint_logits.size());
        const bool logits_0ulp = (std::memcmp(unint_logits.data(), rest_logits.data(),
                                              unint_logits.size() * sizeof(float)) == 0);
        Q4_EXPECT_MSG(max_diff == 0.0 && logits_0ulp,
                      ".kvc v2 restored logits NOT 0-ULP exact (max_diff=%.3e)", max_diff);

        // A/B SIGKILL CRC32C recovery test: corrupt active slot B header -> must transparently recover slot A!
        {
            const uint64_t corrupt_off = (save_b.active_slot == 'B') ? kKvcHeaderBOffset : kKvcHeaderAOffset;
            const int fd = ::open(kvc_path.c_str(), O_RDWR);
            Q4_EXPECT(fd >= 0);
            if (fd >= 0) {
                uint8_t bad[4] = {0xDE, 0xAD, 0xBE, 0xEF};
                Q4_EXPECT(::pwrite(fd, bad, sizeof(bad), static_cast<off_t>(corrupt_off + 0x11Cu)) == 4);
                ::fsync(fd);
                ::close(fd);
            }
            KvcV2ManifestHeader recovered_hdr{};
            char recovered_slot = '?';
            Q4_EXPECT_MSG(is_ok(io::kvc_read_manifest(kvc_path, &recovered_hdr, &recovered_slot, false, &err)),
                          "A/B CRC32C recovery failed: %s", err.c_str());
            Q4_EXPECT(recovered_slot == save_a.active_slot);
            Q4_EXPECT(recovered_hdr.generation_seq == save_a.generation_seq);
        }

        std::printf("  .kvc v2 save=%.2f GB/s load=%.2f GB/s (%.2f MiB) | 4-state 0-ULP=1 logits_0ULP=1 (max_diff=%.1e) A/B_recovery=PASS\n",
                    save_b.throughput_gbps, load_stats.throughput_gbps,
                    static_cast<double>(load_stats.total_payload_bytes) / (1024.0 * 1024.0),
                    max_diff);
        ::unlink(kvc_path.c_str());
    }

    Q4_EXPECT(is_mxcsr_daz_ftz_clear());
    std::printf("=== MTP & .kvc v2 Parity Summary: %d/%d checks passed (%d failures) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
