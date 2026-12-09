#include <unistd.h>

#include <algorithm>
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
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/oracle_abi.h"
#include "runtime/decode_scheduler.h"
#include "runtime/promo_prefetch.h"

using namespace qwen4;
using namespace qwen4::parity;
using namespace qwen4::runtime;

namespace {

constexpr const char* kRealQ4kPath    = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
constexpr const char* kRealEngramPath = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";

} // namespace

int main() {
    std::printf("=== Milestone 1D: Wayland 32k Cadence, HQ-2 Guard, ResSkip & .q4rtr Trace ===\n");
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());

    std::string err;
    DecodeScheduler sched;
    DecodeSchedulerInitParams ip{};
    ip.q4k_path    = kRealQ4kPath;
    ip.engram_path = kRealEngramPath;
    ip.config.profile              = Q4RuntimeProfile::WAYLAND_32K;
    ip.config.max_context_tokens   = 32768u;
    ip.config.mtp_depth            = 0u;
    ip.config.resskip_enabled      = true;
    ip.config.resskip_thresh       = 0.04f; // Coding threshold (#32)
    ip.config.moe_watchdog_us      = 100000ULL;
    ip.config.engram_watchdog_us   = 20000ULL;
    ip.config.record_routing_trace = true;
    ip.load_engram                 = true;

    Q4_EXPECT_MSG(is_ok(sched.init(ip, &err)), "DecodeScheduler::init(WAYLAND_32K) failed: %s", err.c_str());
    if (!sched.is_initialized()) return 1;

    // 1. Verify Wayland 35.06 MiB CLOCK row cache size
    Q4_EXPECT(sched.engram_reader().row_cache().total_bytes() == io::EngramRowCache::kWaylandCacheBytes);

    // 2. Explicit HQ-2 Negative Guard & B0 Engram Pause Verification
    std::printf("[1D-Wayland] 1. HQ-2 Strict Promotion Guard & B0 Engram Window Pause...\n");
    {
        // Find an interior (L2..37) expert currently in RAM with Q3_SYM_E4M3 (format_id=1)
        uint32_t q3_layer = UINT32_MAX;
        uint32_t q3_exp   = UINT32_MAX;
        for (uint32_t L = 2u; L < 38u && q3_layer == UINT32_MAX; ++L) {
            for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
                const Q4ErtEntry& entry = sched.ert_table().entry(L, e);
                if (ert_get_tier(entry) == Q4ExpertTier::LOC_RAM_SLOT &&
                    ert_get_format_id(entry) == static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3)) {
                    q3_layer = L;
                    q3_exp   = e;
                    break;
                }
            }
        }
        Q4_EXPECT_MSG(q3_layer != UINT32_MAX, "Expected at least one interior Q3_SYM_E4M3 RAM expert");
        if (q3_layer != UINT32_MAX) {
            const uint64_t before_blocked = sched.promo_controller().stats().hq2_violations_blocked;
            const Q4Status st = sched.promo_controller().try_promote_from_ram_slot_guarded(
                q3_layer, q3_exp, 0u, sched.ert_table_mut());
            Q4_EXPECT_MSG(st == Q4Status::INVALID_PROMO_FORMAT,
                          "HQ-2 guard must reject Q3_SYM_E4M3 RAM->VRAM promo, got status=%d",
                          static_cast<int>(st));
            Q4_EXPECT(sched.promo_controller().stats().hq2_violations_blocked == before_blocked + 1ULL);
        }

        // Verify B0 Engram pause: enqueue a real pending promo (heat >= 2), then block_idx=0
        // with engram_done_posted=false MUST pause (0 promos) and increment promotions_paused_b0.
        if (q3_layer != UINT32_MAX) {
            const uint8_t eid = static_cast<uint8_t>(q3_exp);
            sched.promo_controller().observe_layer_routing(q3_layer, &eid, 1u, sched.ert_table());
            sched.promo_controller().observe_layer_routing(q3_layer, &eid, 1u, sched.ert_table());
        }
        uint32_t b0_promoted = 99u;
        const uint64_t before_paused = sched.promo_controller().stats().promotions_paused_b0;
        Q4_EXPECT(is_ok(sched.promo_controller().execute_submit_boundary_promos(
            0u, false, sched.vk(), StagingRing{}, sched.vram_arena(), sched.q4k_reader(),
            sched.ert_table_mut(), &b0_promoted, &err)));
        Q4_EXPECT(b0_promoted == 0u);
        Q4_EXPECT(sched.promo_controller().stats().promotions_paused_b0 == before_paused + 1ULL);
        std::printf("  HQ-2 Q3->VRAM promo rejected (INVALID_PROMO_FORMAT) & B0 Engram pause=PASS\n");
    }

    // 3. Run 48 Wayland 32k decode steps (32 warmup + 16 steady-state ResSkip-active steps, 4x10-layer submits/step)
    constexpr uint32_t kTotalWaylandSteps = 48u;
    std::printf("[1D-Wayland] 2. Wayland 32k 4x10-Layer Block Cadence & 32-Token ResSkip Warmup (%u steps)...\n",
                kTotalWaylandSteps);
    sched.promo_controller().reset_stats();
    Q4_EXPECT(is_ok(sched.reset_sequence(&err)));
    const std::vector<uint32_t> seed_prompt = {760u, 6511u, 314u, 9338u, 369u};

    std::vector<double> warmup_block_ms;
    std::vector<double> active_block_ms;
    warmup_block_ms.reserve(kResSkipWarmupTokens);
    active_block_ms.reserve(kTotalWaylandSteps - kResSkipWarmupTokens);
    uint32_t cur_tok = seed_prompt[0];
    uint32_t first_gen_tok = UINT32_MAX;

    for (uint32_t step = 0u; step < kTotalWaylandSteps; ++step) {
        if (step < seed_prompt.size()) {
            cur_tok = seed_prompt[step];
        }
        // Before 32 tokens, ResSkip must NOT be active yet (#32)
        if (step < kResSkipWarmupTokens) {
            Q4_EXPECT(!sched.promo_controller().resskip_active());
        } else {
            Q4_EXPECT(sched.promo_controller().resskip_active());
        }
        DecodeStepOutput out{};
        Q4_EXPECT_MSG(is_ok(sched.step_decode(&cur_tok, 1u, &out, true, &err)),
                      "Wayland step %u failed: %s", step, err.c_str());
        Q4_EXPECT(std::isfinite(out.lm_out[0].argmax_val));
        Q4_EXPECT(out.lm_out[0].argmax_id < kVocabSize);
        if (step + 1u == seed_prompt.size()) {
            first_gen_tok = out.lm_out[0].argmax_id;
        }
        if (step < kResSkipWarmupTokens) {
            warmup_block_ms.push_back(out.max_block_ms);
        } else {
            active_block_ms.push_back(out.max_block_ms);
        }
        cur_tok = out.lm_out[0].argmax_id;
    }

    // Honest zero-silent-skip check: Wayland must still predict coherent " Paris" (11751)
    Q4_EXPECT_MSG(first_gen_tok == 11751u,
                  "Wayland honest LOC_DISK_ONLY check failed: expected ' Paris' (11751), got %u",
                  first_gen_tok);

    // After 48 tokens >= 32, ResSkip must now be armed with thresh == 0.04f!
    Q4_EXPECT(sched.promo_controller().stats().warmup_tokens_seen >= kResSkipWarmupTokens);
    Q4_EXPECT(sched.promo_controller().resskip_active());
    Q4_EXPECT(std::fabs(sched.promo_controller().active_resskip_thresh() - 0.04f) < 1e-6f);

    const Q4DecodeTelemetry& tel = sched.telemetry();
    const double warmup_med_ms = median_us(warmup_block_ms);
    const double active_med_ms = median_us(active_block_ms);
    double active_peak_ms = 0.0;
    for (double v : active_block_ms) active_peak_ms = std::max(active_peak_ms, v);
    std::printf("  Wayland 32k (%u steps): steady_med_block=%.2f ms, steady_peak_block=%.2f ms (gate <= 12.0 ms) | "
                "warmup_med_block=%.2f ms [INFO] | tok/s=%.2f, first_tok=%u, promos=%llu, hq2_viol=%llu, "
                "disk_miss=%llu, resskip_skipped=%llu, wd=(%llu,%llu), vm_swap=%lluKiB\n",
                kTotalWaylandSteps, active_med_ms, active_peak_ms, warmup_med_ms, tel.decode_tok_s, first_gen_tok,
                static_cast<unsigned long long>(sched.promo_controller().stats().promotions_completed),
                static_cast<unsigned long long>(tel.hq2_promo_violations),
                static_cast<unsigned long long>(tel.total_disk_misses),
                static_cast<unsigned long long>(tel.skipped_disk_count),
                static_cast<unsigned long long>(tel.engram_watchdog_trips),
                static_cast<unsigned long long>(tel.moe_watchdog_trips),
                static_cast<unsigned long long>(tel.process_vm_swap_kib));
    std::printf("  Wayland per-bucket latency: gpu=%.2f ms, cpu_moe=%.2f ms, gpu_wait=%.2f ms, engram=%.2f ms | "
                "interior_vram_hits=%llu interior_cpu_misses=%llu\n",
                tel.pure_gpu_ms, tel.cpu_compute_ms, tel.gpu_wait_ms, tel.engram_wait_ms,
                static_cast<unsigned long long>(tel.interior_vram_hits),
                static_cast<unsigned long long>(tel.interior_cpu_misses));

    Q4_EXPECT_MSG(active_med_ms <= 12.0, "Wayland steady-state median max block %.2f ms > 12.0 ms", active_med_ms);
    Q4_EXPECT(tel.skipped_disk_count > 0ULL);
    Q4_EXPECT(tel.hq2_promo_violations == 0ULL);
    Q4_EXPECT(tel.engram_watchdog_trips == 0ULL);
    Q4_EXPECT(tel.moe_watchdog_trips == 0ULL);
    Q4_EXPECT(tel.dynamic_vk_allocs == 0ULL);
    Q4_EXPECT(tel.process_vm_swap_kib == 0ULL);

    // 4. Export & Validate Real .q4rtr v1 Routing Trace
    std::printf("[1D-Wayland] 3. Real .q4rtr v1 Routing Trace Export & Binary ABI Validation...\n");
    {
        const std::string trace_path = "tmp_1d_wayland_trace.q4rtr";
        ::unlink(trace_path.c_str());
        Q4_EXPECT_MSG(is_ok(sched.export_q4rtr_trace(trace_path, &err)),
                      "export_q4rtr_trace failed: %s", err.c_str());

        std::ifstream ifs(trace_path, std::ios::binary | std::ios::ate);
        Q4_EXPECT(ifs.is_open());
        if (ifs.is_open()) {
            const auto file_size = static_cast<size_t>(ifs.tellg());
            ifs.seekg(0, std::ios::beg);
            std::vector<uint8_t> bytes(file_size);
            ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(file_size));
            ifs.close();

            Q4_EXPECT(file_size >= sizeof(Q4rtrHeader));
            Q4rtrHeader hdr{};
            std::memcpy(&hdr, bytes.data(), sizeof(hdr));
            Q4_EXPECT(has_valid_q4rtr_magic(hdr));
            Q4_EXPECT(hdr.version == kQ4rtrVersion);
            Q4_EXPECT(hdr.num_tokens == kTotalWaylandSteps);
            Q4_EXPECT(hdr.num_layers == kNumLayers);
            Q4_EXPECT(hdr.top_k == kTopK);
            Q4_EXPECT(hdr.experts_per_layer == kExpertsPerLayer);
            Q4_EXPECT(hdr.record_bytes == sizeof(Q4rtrLayerRecord));
            Q4_EXPECT(hdr.token_meta_bytes == sizeof(Q4rtrTokenMeta));
            const uint32_t expected_crc = ref_crc32c(&hdr, offsetof(Q4rtrHeader, header_crc32c));
            Q4_EXPECT_MSG(hdr.header_crc32c == expected_crc,
                          ".q4rtr header CRC32C mismatch: got=0x%08x exp=0x%08x", hdr.header_crc32c, expected_crc);
            Q4_EXPECT(std::memcmp(hdr.model_sha256, sched.q4k_reader().header().model_sha256, 32u) == 0);

            // Validate every layer record and token meta record
            const size_t total_recs = static_cast<size_t>(hdr.num_tokens) * hdr.num_layers;
            Q4_EXPECT(hdr.records_offset + total_recs * sizeof(Q4rtrLayerRecord) <= file_size);
            Q4_EXPECT(hdr.token_meta_offset + hdr.num_tokens * sizeof(Q4rtrTokenMeta) <= file_size);

            for (size_t i = 0; i < total_recs; ++i) {
                Q4rtrLayerRecord rec{};
                std::memcpy(&rec, bytes.data() + hdr.records_offset + i * sizeof(rec), sizeof(rec));
                const uint8_t exp_layer = static_cast<uint8_t>(i % kNumLayers);
                Q4_EXPECT(rec.layer_id == exp_layer);
                Q4_EXPECT(rec.layer_type == (((exp_layer % 4u) == 3u) ? 1u : 0u));
                Q4_EXPECT(std::isfinite(rec.router_entropy) && rec.router_entropy >= 0.0f);
            }
            for (uint32_t t = 0u; t < hdr.num_tokens; ++t) {
                Q4rtrTokenMeta meta{};
                std::memcpy(&meta, bytes.data() + hdr.token_meta_offset + t * sizeof(meta), sizeof(meta));
                Q4_EXPECT(meta.seq_pos == t);
                Q4_EXPECT(meta.token_id < kVocabSize);
                for (uint32_t h = 0u; h < 16u; ++h) {
                    Q4_EXPECT(meta.engram_rows[h] < kEngramDefaultNumRows);
                }
            }
            std::printf("  .q4rtr trace validated: %u tokens x %u layers (%zu bytes, CRC32C=0x%08x)\n",
                        hdr.num_tokens, hdr.num_layers, file_size, hdr.header_crc32c);
        }
        ::unlink(trace_path.c_str());
    }

    Q4_EXPECT(is_mxcsr_daz_ftz_clear());
    std::printf("=== Wayland, ResSkip & Trace Summary: %d/%d checks passed (%d failures) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
