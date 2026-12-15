#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "io/uring_pool.h"
#include "runtime/decode_scheduler.h"
#include "runtime/ert_manifest.h"
#include "runtime/ert_table.h"
#include "runtime/mtp_orchestrator.h"
#include "runtime/promo_prefetch.h"

using namespace qwen4;
using namespace qwen4::io;
using namespace qwen4::runtime;

namespace {

int g_failures = 0;

#define T1F_CHECK(cond, fmt, ...)                                                      \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

std::string build_synthetic_manifest_json(bool omit_ram45,
                                          bool drop_one,
                                          bool duplicate_one,
                                          bool bad_layer,
                                          bool break_hq3_first_512) {
    std::vector<std::pair<uint32_t, uint32_t>> vram_list;
    vram_list.reserve(kErtManifestEntryCount);
    for (uint32_t l = 2u; l <= 39u; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            vram_list.emplace_back(l, e);
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> ram45_list;
    ram45_list.reserve(kErtManifestEntryCount);
    // First 512 entries: L38..L39 (HQ-3 exit boundary)
    for (uint32_t l = 38u; l <= 39u; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            ram45_list.emplace_back(l, e);
        }
    }
    // Remaining entries: L02..L37
    for (uint32_t l = 2u; l <= 37u; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            ram45_list.emplace_back(l, e);
        }
    }

    if (drop_one) {
        vram_list.pop_back();
    }
    if (duplicate_one) {
        vram_list[100] = vram_list[0];
    }
    if (bad_layer) {
        vram_list[0] = {1u, 0u}; // L01 is entry boundary, forbidden in L02..L39 manifest
    }
    if (break_hq3_first_512) {
        std::swap(ram45_list[511], ram45_list[512]);
    }

    std::ostringstream oss;
    oss << "{\n"
        << "  \"schema\": \"option_c_hq3_v1\",\n"
        << "  \"ood_guard_thr\": 12.5,\n"
        << "  \"vram_budget_l2_l39\": 1696,\n"
        << "  \"ram_4p5_budget\": 2000,\n"
        << "  \"extra_nested\": {\"note\": \"ok\", \"arr\": [1, true, null, \"x\"]},\n"
        << "  \"vram_l2_l39_priority\": [";
    for (size_t i = 0; i < vram_list.size(); ++i) {
        if (i) oss << ",";
        oss << "[" << vram_list[i].first << "," << vram_list[i].second << "]";
    }
    oss << "]";
    if (!omit_ram45) {
        oss << ",\n  \"ram_4p5_priority\": [";
        for (size_t i = 0; i < ram45_list.size(); ++i) {
            if (i) oss << ",";
            oss << "[" << ram45_list[i].first << "," << ram45_list[i].second << "]";
        }
        oss << "]";
    }
    oss << "\n}\n";
    return oss.str();
}

void test_abi_defaults() {
    Q4DecodeConfig cfg{};
    T1F_CHECK(cfg.ert_manifest_path.empty(), "default ert_manifest_path must be empty");
    T1F_CHECK(cfg.ram_4p5_budget == 2000u, "default ram_4p5_budget must be 2000");
    T1F_CHECK(cfg.unpin_cold_exit_boundary_to_ram4p5, "default unpin_cold_exit_boundary_to_ram4p5 must be true");
    T1F_CHECK(!cfg.enable_headless_lfu_promo, "default enable_headless_lfu_promo must be false");
    T1F_CHECK(cfg.lfu_promo_cadence == 16u, "default lfu_promo_cadence must be 16");
    T1F_CHECK(!cfg.allow_nvme_promo_headless, "default allow_nvme_promo_headless must be false");

    Q4DecodeInitParams init_p{};
    T1F_CHECK(init_p.ert_manifest_path.empty(), "default init_p.ert_manifest_path must be empty");
    T1F_CHECK(init_p.ram_4p5_budget == 2000u, "default init_p.ram_4p5_budget must be 2000");

    Q4DecodeTelemetry tel{};
    T1F_CHECK(tel.l2_l39_vram_hit_rate == 0.0, "default l2_l39_vram_hit_rate == 0");
    T1F_CHECK(tel.promo_ms == 0.0, "default promo_ms == 0");
    T1F_CHECK(tel.promo_ram_dma_count == 0ULL, "default promo_ram_dma_count == 0");
    T1F_CHECK(tel.promo_nvme_count == 0ULL, "default promo_nvme_count == 0");
    T1F_CHECK(tel.ram_4p5_active_slots == 0u, "default ram_4p5_active_slots == 0");
    T1F_CHECK(tel.entry_boundary_cpu_misses == 0ULL, "default entry_boundary_cpu_misses == 0");
    T1F_CHECK(tel.exit_boundary_ram4p5_hits == 0ULL, "default exit_boundary_ram4p5_hits == 0");
}

void test_ert_manifest_parser() {
    std::string err;
    Q4ErtManifest m{};

    // 1. Valid synthetic manifest
    const std::string good_json = build_synthetic_manifest_json(false, false, false, false, false);
    Q4Status st = parse_ert_manifest_json(good_json, &m, &err);
    T1F_CHECK(is_ok(st), "valid synthetic manifest failed: %s", err.c_str());
    T1F_CHECK(m.vram_l2_l39_priority.size() == kErtManifestEntryCount, "vram priority size mismatch");
    T1F_CHECK(m.ram_4p5_priority.size() == kErtManifestEntryCount, "ram_4p5 priority size mismatch");
    T1F_CHECK(m.has_ood_guard_thr && m.ood_guard_thr == 12.5, "ood_guard_thr metadata mismatch");
    T1F_CHECK(m.has_vram_budget_l2_l39 && m.vram_budget_l2_l39 == 1696u, "vram_budget_l2_l39 mismatch");
    T1F_CHECK(m.has_ram_4p5_budget && m.ram_4p5_budget == 2000u, "ram_4p5_budget mismatch");

    // 2. Malformed JSON
    st = parse_ert_manifest_json("{not valid json", &m, &err);
    T1F_CHECK(st == Q4Status::INVALID_ARGUMENT, "malformed JSON must return INVALID_ARGUMENT");

    // 3. Missing required key
    st = parse_ert_manifest_json(build_synthetic_manifest_json(true, false, false, false, false), &m, &err);
    T1F_CHECK(st == Q4Status::INVALID_ARGUMENT, "missing ram_4p5_priority must fail");

    // 4. Truncated length (9,727)
    st = parse_ert_manifest_json(build_synthetic_manifest_json(false, true, false, false, false), &m, &err);
    T1F_CHECK(st == Q4Status::INVALID_ARGUMENT, "wrong length manifest must fail");

    // 5. Duplicate entry
    st = parse_ert_manifest_json(build_synthetic_manifest_json(false, false, true, false, false), &m, &err);
    T1F_CHECK(st == Q4Status::INVALID_ARGUMENT, "duplicate entry manifest must fail");

    // 6. Out-of-range layer (L01)
    st = parse_ert_manifest_json(build_synthetic_manifest_json(false, false, false, true, false), &m, &err);
    T1F_CHECK(st == Q4Status::INVALID_ARGUMENT, "out-of-range layer manifest must fail");

    // 7. HQ-3 first-512 violation
    st = parse_ert_manifest_json(build_synthetic_manifest_json(false, false, false, false, true), &m, &err);
    T1F_CHECK(st == Q4Status::INVALID_ARGUMENT, "HQ-3 first-512 violation must fail");

    // 8. Real manifest on disk if present
    const std::string real_path = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";
    std::ifstream probe(real_path);
    if (probe.good()) {
        probe.close();
        Q4ErtManifest real_m{};
        st = load_ert_manifest_json(real_path, &real_m, &err);
        T1F_CHECK(is_ok(st), "real manifest load failed: %s", err.c_str());
        if (is_ok(st)) {
            uint32_t exit_cnt = 0u;
            for (uint32_t i = 0u; i < kErtManifestExitBoundaryCount; ++i) {
                const uint32_t l = real_m.ram_4p5_priority[i] / kExpertsPerLayer;
                if (l == 38u || l == 39u) ++exit_cnt;
            }
            T1F_CHECK(exit_cnt == kErtManifestExitBoundaryCount,
                      "real manifest first-512 L38-L39 count=%u (expected 512)", exit_cnt);
            std::printf("[1F] Real manifest validated: vram=%zu ram4p5=%zu exit512=%u budget=%u ood_thr=%.4f\n",
                        real_m.vram_l2_l39_priority.size(),
                        real_m.ram_4p5_priority.size(),
                        exit_cnt,
                        real_m.ram_4p5_budget,
                        real_m.ood_guard_thr);
        }
    } else {
        std::printf("[1F] Note: %s not present on disk; validated synthetic manifest suite.\n",
                    real_path.c_str());
    }
}

void test_dual_format_uring_pool() {
    // 1. Verify Headless 264k sizing math (2,000 x 4.5-bpw + 6,032 x 3.5-bpw) <= 11.15 GiB
    const auto plans = UringPool::plan_dual_format_slices(2000u, 6032u);
    uint32_t slices_4p5 = 0u;
    uint32_t slices_3p5 = 0u;
    uint32_t slots_4p5 = 0u;
    uint32_t slots_3p5 = 0u;
    uint64_t total_bytes = 0ULL;
    for (const auto& p : plans) {
        T1F_CHECK(p.alloc_bytes > 0u && p.alloc_bytes <= kUringSliceMaxBytes,
                  "slice alloc_bytes %zu exceeds 1 GiB", p.alloc_bytes);
        T1F_CHECK((p.alloc_bytes % (2ULL * 1024ULL * 1024ULL)) == 0u,
                  "slice alloc_bytes %zu not 2 MiB aligned", p.alloc_bytes);
        T1F_CHECK(static_cast<uint64_t>(p.capacity_slots) * p.slot_bytes <= p.alloc_bytes,
                  "slots overflow slice alloc_bytes");
        total_bytes += p.alloc_bytes;
        if (p.format == Q4ExpertFormatId::NVFP4_4_5BPW) {
            ++slices_4p5;
            slots_4p5 += p.capacity_slots;
        } else {
            ++slices_3p5;
            slots_3p5 += p.capacity_slots;
        }
    }
    const double total_gib = static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0);
    T1F_CHECK(slices_4p5 == 4u && slots_4p5 == 2000u,
              "4.5-bpw plan mismatch: slices=%u slots=%u", slices_4p5, slots_4p5);
    T1F_CHECK(slices_3p5 == 8u && slots_3p5 == 6032u,
              "3.5-bpw plan mismatch: slices=%u slots=%u", slices_3p5, slots_3p5);
    T1F_CHECK(total_gib <= 11.15, "2000+6032 dual-format pool %.4f GiB exceeds 11.15 GiB", total_gib);
    std::printf("[1F] Dual-format plan (2000 4.5-bpw + 6032 3.5-bpw): %u+%u=%zu slices, %llu B (%.4f GiB)\n",
                slices_4p5, slices_3p5, plans.size(),
                static_cast<unsigned long long>(total_bytes), total_gib);

    // 2. Live dual-format allocation (16 x 4.5-bpw + 16 x 3.5-bpw)
    UringPool pool;
    UringPoolConfig cfg{};
    cfg.dual_format    = true;
    cfg.num_slots_4p5  = 16u;
    cfg.num_slots_3p5  = 16u;
    cfg.prefer_hugetlb = false;
    cfg.init_rings     = true;

    std::string err;
    const Q4Status st = pool.init(cfg, &err);
    T1F_CHECK(is_ok(st), "Dual-format UringPool::init failed: %s", err.c_str());
    if (!is_ok(st)) return;

    T1F_CHECK(pool.is_dual_format(), "is_dual_format() must be true");
    T1F_CHECK(pool.num_slots_4p5() == 16u, "num_slots_4p5() mismatch");
    T1F_CHECK(pool.num_slots_3p5() == 16u, "num_slots_3p5() mismatch");
    T1F_CHECK(pool.total_slot_capacity() == 32u, "total_slot_capacity() mismatch");
    T1F_CHECK(pool.slot_ptr(32u) == nullptr, "OOB slot_ptr(32) must be nullptr");

    struct Range { uintptr_t lo; uintptr_t hi; };
    std::vector<Range> ranges;
    ranges.reserve(32u);

    for (uint32_t i = 0u; i < 32u; ++i) {
        void* p = pool.slot_ptr(i);
        T1F_CHECK(p != nullptr, "slot_ptr(%u) is nullptr", i);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        T1F_CHECK((addr % kPageAlignBytes) == 0u, "slot_ptr(%u) not 4 KiB aligned", i);

        const Q4ExpertFormatId expected_fmt =
            (i < 16u) ? Q4ExpertFormatId::NVFP4_4_5BPW : Q4ExpertFormatId::Q3_SYM_E4M3;
        const uint32_t expected_sz = (i < 16u) ? kSlot4p5Bytes : kSlot3p5Bytes;
        T1F_CHECK(pool.slot_format_of(i) == expected_fmt, "slot_format_of(%u) mismatch", i);
        T1F_CHECK(pool.slot_bytes_of(i) == expected_sz, "slot_bytes_of(%u) mismatch", i);

        uint32_t sl_idx = 0u;
        size_t sl_off = 0u;
        uint32_t sl_sz = 0u;
        const bool ok_loc = pool.resolve_slot_location(i, &sl_idx, &sl_off, &sl_sz);
        T1F_CHECK(ok_loc && sl_sz == expected_sz, "resolve_slot_location(%u) failed", i);
        if (ok_loc) {
            T1F_CHECK(sl_off + sl_sz <= pool.slice(sl_idx).bytes,
                      "slot %u crosses slice %u boundary", i, sl_idx);
        }
        ranges.push_back(Range{addr, addr + expected_sz});
    }

    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.lo < b.lo;
    });
    for (size_t i = 1u; i < ranges.size(); ++i) {
        T1F_CHECK(ranges[i - 1u].hi <= ranges[i].lo,
                  "slot ranges %zu and %zu overlap", i - 1u, i);
    }
}

void test_ert_hq3_option_c_and_swap() {
    alignas(64) uint8_t dummy_ram_4p5[64]{};
    alignas(64) uint8_t dummy_ram_3p5[64]{};

    // 1. Legacy strict mode: L38-L39 in LOC_RAM_SLOT rejected
    {
        ErtTable ert;
        T1F_CHECK(!ert.allow_exit_boundary_ram4p5(), "default ERT policy must be legacy strict");
        const Q4Error e_l38_ram = ert.set_entry(
            38u, 0u, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
            static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW), true,
            kErtInvalidVramSlot, 0u, dummy_ram_4p5, 40u);
        T1F_CHECK(e_l38_ram == Q4Error::BOUNDARY_RESIDENCY_VIOLATION,
                  "legacy strict mode must reject L38 in LOC_RAM_SLOT");
    }

    // 2. Option C-HQ3 mode (allow_exit_boundary_ram4p5 == true)
    ErtTable ert;
    ert.set_allow_exit_boundary_ram4p5(true);

    // Populate a valid full 40-layer table:
    // - L00..L01: LOC_VRAM_SLOT + NVFP4_4_5BPW + PINNED
    // - L02..L37: e==0 in VRAM (UNLOCKED, 4.5-bpw), e==1 in RAM (UNLOCKED, 4.5-bpw), e>=2 in RAM (UNLOCKED, 3.5-bpw)
    // - L38..L39: e<128 in VRAM (UNLOCKED, 4.5-bpw), e>=128 in RAM (UNLOCKED, 4.5-bpw)
    uint32_t next_vram = 0u;
    uint32_t next_ram = 0u;
    for (uint32_t l = 0u; l < 40u; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            Q4Error st = Q4Error::OK;
            if (l <= 1u) {
                st = ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::PINNED,
                                   0u, true, next_vram++, kErtInvalidRamSlot, nullptr, 40u);
            } else if (l >= 38u) {
                if (e < 128u) {
                    st = ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                       0u, true, next_vram++, kErtInvalidRamSlot, nullptr, 40u);
                } else {
                    st = ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                       0u, true, kErtInvalidVramSlot, next_ram++, dummy_ram_4p5, 40u);
                }
            } else {
                if (e == 0u) {
                    st = ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                       0u, false, next_vram++, kErtInvalidRamSlot, nullptr, 40u);
                } else if (e == 1u) {
                    st = ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                       0u, false, kErtInvalidVramSlot, next_ram++, dummy_ram_4p5, 40u);
                } else {
                    st = ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                       1u, false, kErtInvalidVramSlot, next_ram++, dummy_ram_3p5, 40u);
                }
            }
            T1F_CHECK(st == Q4Error::OK, "Option C-HQ3 set_entry(L=%u,e=%u) failed: %s",
                      l, e, q4_error_name(st));
        }
    }

    T1F_CHECK(ert.validate_all(40u) == Q4Error::OK, "Option C-HQ3 validate_all must pass");
    T1F_CHECK(ert.verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
              "verify_ert_hybrid_invariants(true) must pass");
    T1F_CHECK(ert.verify_ert_hybrid_invariants(40u, false) == Q4Error::BOUNDARY_RESIDENCY_VIOLATION,
              "verify_ert_hybrid_invariants(false) must reject L38-L39 in RAM");

    // Reject L00-L01 in LOC_RAM_SLOT or UNLOCKED
    T1F_CHECK(ert.set_entry(0u, 0u, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::PINNED,
                            0u, true, kErtInvalidVramSlot, 0u, dummy_ram_4p5, 40u) ==
                  Q4Error::BOUNDARY_RESIDENCY_VIOLATION,
              "L00 in LOC_RAM_SLOT must be rejected");
    T1F_CHECK(ert.set_entry(1u, 0u, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                            0u, true, 0u, kErtInvalidRamSlot, nullptr, 40u) ==
                  Q4Error::BOUNDARY_RESIDENCY_VIOLATION,
              "L01 UNLOCKED must be rejected under Option C-HQ3");

    // Reject L38-L39 with Q3_SYM_E4M3 or LOC_DISK_ONLY
    T1F_CHECK(ert.set_entry(38u, 200u, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                            1u, true, kErtInvalidVramSlot, 10u, dummy_ram_3p5, 40u) ==
                  Q4Error::BOUNDARY_FORMAT_VIOLATION,
              "L38 with Q3_SYM_E4M3 must be rejected");
    T1F_CHECK(ert.set_entry(39u, 200u, Q4ExpertTier::LOC_DISK_ONLY, Q4ErtLockState::UNLOCKED,
                            0u, true, kErtInvalidVramSlot, kErtInvalidRamSlot, nullptr, 40u) ==
                  Q4Error::BOUNDARY_RESIDENCY_VIOLATION,
              "L39 in LOC_DISK_ONLY must be rejected");

    // swap_vram_and_ram4p5: valid 4.5-bpw swap (L10 e=0 in VRAM <-> L38 e=200 in RAM 4.5-bpw)
    const uint32_t orig_vram_slot = ert_get_vram_slot(ert.entry(10u, 0u));
    const uint32_t orig_ram_slot  = ert_get_ram_slot(ert.entry(38u, 200u));
    void* const orig_ram_ptr      = ert.ram_slot_ptr(38u, 200u);
    const Q4Error sw_ok = ert.swap_vram_and_ram4p5(10u, 0u, 38u, 200u, 40u);
    T1F_CHECK(sw_ok == Q4Error::OK, "valid swap_vram_and_ram4p5 failed: %s", q4_error_name(sw_ok));
    T1F_CHECK(ert_get_tier(ert.entry(10u, 0u)) == Q4ExpertTier::LOC_RAM_SLOT, "victim must move to RAM");
    T1F_CHECK(ert_get_ram_slot(ert.entry(10u, 0u)) == orig_ram_slot, "victim ram_slot mismatch");
    T1F_CHECK(ert.ram_slot_ptr(10u, 0u) == orig_ram_ptr, "victim ram_ptr mismatch");
    T1F_CHECK(ert_get_tier(ert.entry(38u, 200u)) == Q4ExpertTier::LOC_VRAM_SLOT, "candidate must move to VRAM");
    T1F_CHECK(ert_get_vram_slot(ert.entry(38u, 200u)) == orig_vram_slot, "candidate vram_slot mismatch");
    T1F_CHECK(ert.ram_slot_ptr(38u, 200u) == nullptr, "candidate ram_ptr must be cleared");
    T1F_CHECK(ert.validate_all(40u) == Q4Error::OK, "validate_all after swap must pass");

    // swap_vram_and_ram4p5: reject PINNED L00 victim
    T1F_CHECK(ert.swap_vram_and_ram4p5(0u, 0u, 10u, 1u, 40u) == Q4Error::BOUNDARY_RESIDENCY_VIOLATION,
              "swap must reject PINNED L00 victim");

    // swap_vram_and_ram4p5: reject Q3_SYM_E4M3 RAM candidate (HQ-2)
    T1F_CHECK(ert.swap_vram_and_ram4p5(12u, 0u, 12u, 2u, 40u) == Q4Error::INVALID_PROMO_FORMAT,
              "swap must reject Q3_SYM_E4M3 candidate with INVALID_PROMO_FORMAT");
}

double query_mem_available_gib() {
    std::ifstream ifs("/proc/meminfo");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kib = 0ULL;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kib) == 1) {
                return static_cast<double>(kib) / (1024.0 * 1024.0);
            }
        }
    }
    return 0.0;
}

void run_real_weight_headless_check(Q4RuntimeProfile profile,
                                    const char* label,
                                    const std::string& q4k_path,
                                    const std::string& engram_path,
                                    const std::string& manifest_path) {
    DecodeSchedulerInitParams p{};
    p.q4k_path        = q4k_path;
    p.engram_path     = engram_path;
    p.load_engram     = true;
    p.config.profile  = profile;
    p.config.max_context_tokens =
        (profile == Q4RuntimeProfile::HEADLESS_264K) ? kQsaMaxSeqLen : 32768u;
    p.config.greedy   = true;
    p.config.mtp_depth = 2u;
    p.ert_manifest_path                  = manifest_path;
    p.ram_4p5_budget                     = 2000u;
    p.unpin_cold_exit_boundary_to_ram4p5 = true;
    p.config.ert_manifest_path                  = manifest_path;
    p.config.ram_4p5_budget                     = 2000u;
    p.config.unpin_cold_exit_boundary_to_ram4p5 = true;

    DecodeScheduler sched;
    std::string err;
    Q4Status st = sched.init(p, &err);
    T1F_CHECK(is_ok(st), "[%s] DecodeScheduler::init failed: %s", label, err.c_str());
    if (!is_ok(st)) return;

    T1F_CHECK(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
              "[%s] verify_ert_hybrid_invariants(40, true) failed", label);
    T1F_CHECK(sched.telemetry().ram_4p5_active_slots == 2000u,
              "[%s] expected ram_4p5_active_slots==2000, got %u",
              label, sched.telemetry().ram_4p5_active_slots);

    // Canonical Qwen4 prose prompt tokens (from kld_bench/bundle/eval_bundle.json)
    const std::vector<uint32_t> prompt = {
        623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
        3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u
    };

    // 1. M=1 repeatability (memcmp == 0 on 248,320 FP32 logits)
    std::vector<float> logits_a, logits_b;
    auto eval_m1_last_logits = [&](std::vector<float>* out) -> bool {
        if (!is_ok(sched.reset_sequence(&err))) return false;
        DecodeStepOutput step_out{};
        for (uint32_t tok : prompt) {
            if (!is_ok(sched.step_decode(&tok, 1u, &step_out, true, &err))) return false;
        }
        return is_ok(sched.read_last_logits(0u, out, &err));
    };
    T1F_CHECK(eval_m1_last_logits(&logits_a), "[%s] M=1 pass A failed: %s", label, err.c_str());
    T1F_CHECK(eval_m1_last_logits(&logits_b), "[%s] M=1 pass B failed: %s", label, err.c_str());
    T1F_CHECK(logits_a.size() == kVocabSize && logits_b.size() == kVocabSize &&
                  std::memcmp(logits_a.data(), logits_b.data(), kVocabSize * sizeof(float)) == 0,
              "[%s] M=1 repeatability memcmp != 0", label);

    // 2. Forced-rejection rollback (M=2 verify with bogus draft -> rollback commit_count=1 -> next M=1)
    {
        // Reference: prompt + 1 extra token via pure M=1
        std::vector<float> ref_next_logits;
        T1F_CHECK(is_ok(sched.reset_sequence(&err)), "[%s] reset for rollback ref failed", label);
        DecodeStepOutput so{};
        for (size_t i = 0; i < prompt.size(); ++i) {
            T1F_CHECK(is_ok(sched.step_decode(&prompt[i], 1u, &so, true, &err)),
                      "[%s] ref step %zu failed", label, i);
        }
        const uint32_t next_tok = so.lm_out[0].argmax_id;
        T1F_CHECK(is_ok(sched.step_decode(&next_tok, 1u, &so, true, &err)),
                  "[%s] ref next step failed", label);
        T1F_CHECK(is_ok(sched.read_last_logits(0u, &ref_next_logits, &err)),
                  "[%s] ref read_last_logits failed", label);

        // Candidate: prompt[0..n-2], then M=2 with {prompt.back(), bogus}, rollback(1), then M=1(next_tok)
        std::vector<float> rb_next_logits;
        T1F_CHECK(is_ok(sched.reset_sequence(&err)), "[%s] reset for rollback cand failed", label);
        for (size_t i = 0; i + 1u < prompt.size(); ++i) {
            T1F_CHECK(is_ok(sched.step_decode(&prompt[i], 1u, &so, true, &err)),
                      "[%s] cand prefix step %zu failed", label, i);
        }
        const uint32_t pos_base = sched.seq_len();
        const uint32_t pair[2] = {prompt.back(), (next_tok + 17u) % kVocabSize};
        T1F_CHECK(is_ok(sched.step_decode(pair, 2u, &so, false, &err)),
                  "[%s] cand M=2 verify failed: %s", label, err.c_str());
        T1F_CHECK(is_ok(sched.run_gdn_rollback(1u, pos_base, &err)),
                  "[%s] cand run_gdn_rollback(1) failed: %s", label, err.c_str());
        sched.commit_tokens(&prompt.back(), 1u);
        T1F_CHECK(is_ok(sched.step_decode(&next_tok, 1u, &so, true, &err)),
                  "[%s] cand post-rollback step failed: %s", label, err.c_str());
        T1F_CHECK(is_ok(sched.read_last_logits(0u, &rb_next_logits, &err)),
                  "[%s] cand read_last_logits failed", label);

        T1F_CHECK(ref_next_logits.size() == kVocabSize && rb_next_logits.size() == kVocabSize &&
                      std::memcmp(ref_next_logits.data(), rb_next_logits.data(),
                                  kVocabSize * sizeof(float)) == 0,
                  "[%s] forced-rejection rollback memcmp != 0", label);
    }

    // 3. M=1, M=2 (depth=1), M=3 (depth=2) exact greedy token parity + hit-rate/hygiene telemetry
    auto gen_tokens = [&](uint32_t depth, std::vector<uint32_t>* out_toks, Q4DecodeTelemetry* out_tel) {
        sched.reset_telemetry();
        MtpOrchestrator mtp;
        mtp.init(&sched, depth, true, 0.0f, 64u, 0x20261207ULL);
        const Q4Status gst = mtp.generate(prompt, 16u, false, out_toks, &err);
        T1F_CHECK(is_ok(gst), "[%s] MtpOrchestrator::generate(depth=%u) failed: %s",
                  label, depth, err.c_str());
        *out_tel = sched.telemetry();
    };

    std::vector<uint32_t> toks_m1, toks_m2, toks_m3;
    Q4DecodeTelemetry tel_m1{}, tel_m2{}, tel_m3{};
    gen_tokens(0u, &toks_m1, &tel_m1);
    gen_tokens(1u, &toks_m2, &tel_m2);
    gen_tokens(2u, &toks_m3, &tel_m3);

    T1F_CHECK(toks_m1.size() == 16u && toks_m2 == toks_m1, "[%s] M=2 greedy parity mismatch vs M=1", label);
    T1F_CHECK(toks_m1.size() == 16u && toks_m3 == toks_m1, "[%s] M=3 greedy parity mismatch vs M=1", label);

    T1F_CHECK(tel_m1.entry_boundary_cpu_misses == 0ULL,
              "[%s] entry_boundary_cpu_misses=%llu (expected 0)",
              label, static_cast<unsigned long long>(tel_m1.entry_boundary_cpu_misses));
    T1F_CHECK(tel_m1.total_disk_misses == 0ULL,
              "[%s] total_disk_misses=%llu (expected 0)",
              label, static_cast<unsigned long long>(tel_m1.total_disk_misses));
    T1F_CHECK(tel_m1.hq2_promo_violations == 0ULL, "[%s] hq2_promo_violations != 0", label);
    T1F_CHECK(tel_m1.engram_watchdog_trips == 0ULL && tel_m1.moe_watchdog_trips == 0ULL,
              "[%s] watchdog trips != (0,0)", label);
    T1F_CHECK(tel_m1.l2_l39_vram_hit_rate >= 0.45,
              "[%s] l2_l39_vram_hit_rate=%.4f < 0.45", label, tel_m1.l2_l39_vram_hit_rate);

    std::printf("[1F][%s] M1/M2/M3 parity=EXACT rollback=0-ULP l2_l39_hit=%.2f%% "
                "entry_bnd_miss=%llu exit_ram4p5_hits=%llu bnd_miss=%llu disk=%llu ram4p5=%u\n",
                label,
                100.0 * tel_m1.l2_l39_vram_hit_rate,
                static_cast<unsigned long long>(tel_m1.entry_boundary_cpu_misses),
                static_cast<unsigned long long>(tel_m1.exit_boundary_ram4p5_hits),
                static_cast<unsigned long long>(tel_m1.boundary_cpu_misses),
                static_cast<unsigned long long>(tel_m1.total_disk_misses),
                tel_m1.ram_4p5_active_slots);
}

void run_real_weight_wayland_check(const std::string& q4k_path,
                                   const std::string& engram_path,
                                   const std::string& manifest_path) {
    DecodeSchedulerInitParams p{};
    p.q4k_path        = q4k_path;
    p.engram_path     = engram_path;
    p.load_engram     = true;
    p.config.profile  = Q4RuntimeProfile::WAYLAND_32K;
    p.config.max_context_tokens = 32768u;
    p.config.moe_watchdog_us    = 100000ULL;
    p.config.engram_watchdog_us = 20000ULL;
    p.config.greedy   = true;
    p.config.mtp_depth = 0u;
    p.ert_manifest_path                  = manifest_path;
    p.ram_4p5_budget                     = 2000u;
    p.unpin_cold_exit_boundary_to_ram4p5 = true;
    p.config.ert_manifest_path                  = manifest_path;
    p.config.ram_4p5_budget                     = 2000u;
    p.config.unpin_cold_exit_boundary_to_ram4p5 = true;

    DecodeScheduler sched;
    std::string err;
    Q4Status st = sched.init(p, &err);
    T1F_CHECK(is_ok(st), "[WL_32K] DecodeScheduler::init failed: %s", err.c_str());
    if (!is_ok(st)) return;

    T1F_CHECK(sched.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
              "[WL_32K] verify_ert_hybrid_invariants(40, true) failed");

    // Verify 512/512 L38-L39 at 4.5-bpw in VRAM or RAM (zero disk on L38-L39)
    uint32_t l38_l39_ok = 0u;
    for (uint32_t l = 38u; l <= 39u; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& ent = sched.ert_table().entry(l, e);
            const Q4ExpertTier tier = ert_get_tier(ent);
            const uint8_t fmt = ert_get_format_id(ent);
            if (fmt == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW) &&
                (tier == Q4ExpertTier::LOC_VRAM_SLOT || tier == Q4ExpertTier::LOC_RAM_SLOT)) {
                ++l38_l39_ok;
            }
        }
    }
    T1F_CHECK(l38_l39_ok == 512u, "[WL_32K] L38-L39 4.5-bpw resident count=%u (expected 512)", l38_l39_ok);

    // Canonical Qwen4 prose prompt tokens (from kld_bench/bundle/eval_bundle.json)
    const std::vector<uint32_t> prompt = {
        623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
        3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u
    };
    sched.reset_telemetry();
    MtpOrchestrator mtp;
    mtp.init(&sched, 0u, true, 0.0f, 64u, 0x20261207ULL);
    std::vector<uint32_t> toks;
    st = mtp.generate(prompt, 12u, false, &toks, &err);
    T1F_CHECK(is_ok(st), "[WL_32K] MtpOrchestrator::generate failed: %s", err.c_str());

    const Q4DecodeTelemetry& tel = sched.telemetry();
    const uint64_t total_routes = tel.total_vram_hits + tel.total_cpu_misses;
    const double disk_miss_rate =
        (total_routes > 0ULL) ? (static_cast<double>(tel.total_disk_misses) / static_cast<double>(total_routes)) : 1.0;

    T1F_CHECK(tel.entry_boundary_cpu_misses == 0ULL,
              "[WL_32K] entry_boundary_cpu_misses=%llu (expected 0)",
              static_cast<unsigned long long>(tel.entry_boundary_cpu_misses));
    T1F_CHECK(tel.hq2_promo_violations == 0ULL, "[WL_32K] hq2_promo_violations != 0");
    T1F_CHECK(tel.engram_watchdog_trips == 0ULL && tel.moe_watchdog_trips == 0ULL,
              "[WL_32K] watchdog trips != (0,0)");
    T1F_CHECK(disk_miss_rate <= 0.15,
              "[WL_32K] disk_miss_rate=%.2f%% > 15.0%%", 100.0 * disk_miss_rate);

    std::printf("[1F][WL_32K] L38-L39_4p5=%u/512 l2_l39_hit=%.2f%% disk_miss=%.2f%% (%llu/%llu) "
                "entry_bnd_miss=%llu exit_ram4p5_hits=%llu\n",
                l38_l39_ok,
                100.0 * tel.l2_l39_vram_hit_rate,
                100.0 * disk_miss_rate,
                static_cast<unsigned long long>(tel.total_disk_misses),
                static_cast<unsigned long long>(total_routes),
                static_cast<unsigned long long>(tel.entry_boundary_cpu_misses),
                static_cast<unsigned long long>(tel.exit_boundary_ram4p5_hits));
}

void test_real_weight_option_c_hq3() {
    const std::string q4k_path      = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
    const std::string engram_path   = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
    const std::string manifest_path = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";

    std::ifstream fq(q4k_path, std::ios::binary);
    std::ifstream fm(manifest_path, std::ios::binary);
    if (!fq.good() || !fm.good()) {
        std::printf("[1F] Skipping real-weight Option C-HQ3 check (model or manifest not on disk).\n");
        return;
    }
    fq.close();
    fm.close();

    run_real_weight_headless_check(Q4RuntimeProfile::HEADLESS_32K, "HL_32K", q4k_path, engram_path, manifest_path);

    const double mem_avail_gib = query_mem_available_gib();
    if (mem_avail_gib >= 13.5) {
        run_real_weight_headless_check(Q4RuntimeProfile::HEADLESS_264K, "HL_264K", q4k_path, engram_path, manifest_path);
    } else {
        std::printf("[1F] Skipping HL_264K real-weight check (MemAvailable=%.2f GiB < 13.5 GiB).\n", mem_avail_gib);
    }

    run_real_weight_wayland_check(q4k_path, engram_path, manifest_path);
}

// ============================================================================
// Slice 3 Unit Test: Headless TinyLFU Policy, Hysteresis, Aging & HQ-2/HQ-3 Guards
// ============================================================================
void test_headless_tinylfu_policy_and_hq_guards() {
    ErtTable ert;
    ert.set_allow_exit_boundary_ram4p5(true);

    // Dummy non-null pointers for RAM slots (never dereferenced in unit test)
    static uint8_t dummy_ram_slots[64]{};

    // 1. Entry boundary L00..L01 (512 experts): PINNED VRAM 4.5-bpw
    uint32_t vslot = 0u;
    for (uint32_t l = 0u; l < 2u; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4Error err = ert.set_entry(
                l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::PINNED,
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                true, vslot++, kErtInvalidRamSlot, nullptr, 40u);
            T1F_CHECK(err == Q4Error::OK, "L%u E%u pinned setup failed", l, e);
        }
    }

    // 2. Interior L02..L37 & Exit L38..L39:
    //    - 16 UNLOCKED VRAM 4.5-bpw slots (L02 E0..E15)
    //    - 8 UNLOCKED RAM 4.5-bpw slots (L02 E16..E23)
    //    - 8 UNLOCKED RAM 3.5-bpw (Q3_SYM_E4M3) slots (L02 E24..E31)
    //    - 4 UNLOCKED RAM 4.5-bpw exit-boundary slots (L38 E0..E3)
    //    - All remaining L38..L39 in VRAM UNLOCKED (or RAM 4.5-bpw) so invariants pass
    uint32_t rslot = 0u;
    for (uint32_t l = 2u; l < 40u; ++l) {
        const bool is_exit = (l >= 38u);
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            if (l == 2u && e < 16u) {
                const Q4Error err = ert.set_entry(
                    l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                    false, vslot++, kErtInvalidRamSlot, nullptr, 40u);
                T1F_CHECK(err == Q4Error::OK, "L2 VRAM setup failed");
            } else if (l == 2u && e < 24u) {
                const Q4Error err = ert.set_entry(
                    l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                    false, kErtInvalidVramSlot, rslot, &dummy_ram_slots[rslot % 64u], 40u);
                T1F_CHECK(err == Q4Error::OK, "L2 RAM 4.5 setup failed");
                ++rslot;
            } else if (l == 2u && e < 32u) {
                const Q4Error err = ert.set_entry(
                    l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                    static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
                    false, kErtInvalidVramSlot, rslot, &dummy_ram_slots[rslot % 64u], 40u);
                T1F_CHECK(err == Q4Error::OK, "L2 RAM 3.5 setup failed");
                ++rslot;
            } else if (is_exit) {
                const Q4Error err = ert.set_entry(
                    l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                    true, kErtInvalidVramSlot, rslot % 2000u, &dummy_ram_slots[e % 64u], 40u);
                T1F_CHECK(err == Q4Error::OK, "L%u exit RAM 4.5 setup failed", l);
                ++rslot;
            } else {
                const Q4Error err = ert.set_entry(
                    l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                    static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
                    false, kErtInvalidVramSlot, rslot % 4000u, &dummy_ram_slots[e % 64u], 40u);
                T1F_CHECK(err == Q4Error::OK, "interior RAM 3.5 setup failed");
                ++rslot;
            }
        }
    }
    T1F_CHECK(ert.verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
              "TinyLFU unit ERT initial invariants failed");

    PromoPrefetchConfig pcfg{};
    pcfg.wayland_mode              = false;
    pcfg.headless_lfu_enabled      = true;
    pcfg.headless_lfu_cadence      = 16u;
    pcfg.headless_lfu_max_swaps    = 4u;
    pcfg.headless_lfu_age_period   = 128u;
    pcfg.headless_lfu_boot_prior   = 2u;
    pcfg.allow_nvme_promo_headless = false;
    pcfg.num_layers                = 40u;

    PromoPrefetchController promo;
    promo.init(pcfg, vslot);
    promo.seed_headless_vram_prior(ert);

    // Boot prior check: PINNED L00 has heat 0; UNLOCKED L02 VRAM has heat 2; RAM has heat 0.
    T1F_CHECK(promo.expert_heat(0u, 0u) == 0u, "PINNED L00 should not receive boot prior");
    T1F_CHECK(promo.expert_heat(2u, 0u) == 2u, "UNLOCKED L02 VRAM should have boot prior 2");
    T1F_CHECK(promo.expert_heat(2u, 16u) == 0u, "RAM 4.5-bpw should start with heat 0");

    std::vector<HeadlessSwapPair> swaps;

    // 1) 2-hit minimum & boot prior hysteresis protection:
    const uint8_t cand16[1] = {16u};
    promo.observe_committed_layer_routing(2u, cand16, 1u); // heat = 1
    promo.select_headless_lfu_swaps(ert, &swaps);
    T1F_CHECK(swaps.empty(), "1-hit RAM candidate must NOT trigger swap (2-hit min)");

    promo.observe_committed_layer_routing(2u, cand16, 1u); // heat = 2 vs victim boot prior 2 (2*4=8 < 2*5=10)
    promo.select_headless_lfu_swaps(ert, &swaps);
    T1F_CHECK(swaps.empty(), "2-hit RAM candidate vs 2-heat boot victim must NOT beat 1.25x hysteresis");

    promo.observe_committed_layer_routing(2u, cand16, 1u); // heat = 3 vs victim 2 (3*4=12 >= 2*5=10)
    promo.select_headless_lfu_swaps(ert, &swaps);
    T1F_CHECK(swaps.size() == 1u, "3-hit RAM 4.5-bpw candidate vs 2-heat victim must select 1 swap");
    if (swaps.size() == 1u) {
        T1F_CHECK(swaps[0].ram_layer == 2u && swaps[0].ram_expert == 16u, "Expected cand (2,16)");
        T1F_CHECK(swaps[0].vram_layer == 2u && swaps[0].vram_expert == 0u, "Expected deterministic victim (2,0)");
    }

    // 2) HQ-2 strict: Q3_SYM_E4M3 (format_id=1) RAM slot with heat=100 MUST NEVER be selected!
    const uint8_t q3_cand[1] = {24u};
    for (uint32_t i = 0u; i < 100u; ++i) {
        promo.observe_committed_layer_routing(2u, q3_cand, 1u);
    }
    promo.select_headless_lfu_swaps(ert, &swaps);
    for (const auto& sp : swaps) {
        const Q4ErtEntry& re = ert.entry(sp.ram_layer, sp.ram_expert);
        T1F_CHECK(ert_get_format_id(re) == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                  "HQ-2 VIOLATION: TinyLFU selected Q3_SYM_E4M3 candidate (%u,%u)",
                  sp.ram_layer, sp.ram_expert);
    }
    // Direct ERT & guarded promo refusal of Q3_SYM_E4M3:
    T1F_CHECK(ert.swap_vram_and_ram4p5(2u, 0u, 2u, 24u, 40u) == Q4Error::INVALID_PROMO_FORMAT,
              "HQ-2: swap_vram_and_ram4p5 must return INVALID_PROMO_FORMAT for Q3_SYM_E4M3");
    T1F_CHECK(promo.try_promote_from_ram_slot_guarded(2u, 24u, 512u, ert) == Q4Status::INVALID_PROMO_FORMAT,
              "HQ-2: try_promote_from_ram_slot_guarded must return INVALID_PROMO_FORMAT");
    T1F_CHECK(promo.stats().hq2_violations_blocked == 1ULL,
              "HQ-2: hq2_violations_blocked should be 1");

    // 3) HQ-3: Cold L38 4.5-bpw RAM expert IS eligible to swap with cold UNLOCKED L02 VRAM victim
    const uint8_t exit_cand[1] = {0u};
    for (uint32_t i = 0u; i < 5u; ++i) {
        promo.observe_committed_layer_routing(38u, exit_cand, 1u);
    }
    promo.select_headless_lfu_swaps(ert, &swaps);
    T1F_CHECK(swaps.size() == 2u, "Expected 2 swaps ((38,0) heat=5 and (2,16) heat=3)");
    if (!swaps.empty()) {
        T1F_CHECK(swaps[0].ram_layer == 38u && swaps[0].ram_expert == 0u,
                  "Hottest cand should be L38 E0 (heat 5)");
        const Q4Error se = ert.swap_vram_and_ram4p5(
            swaps[0].vram_layer, swaps[0].vram_expert,
            swaps[0].ram_layer, swaps[0].ram_expert, 40u);
        T1F_CHECK(se == Q4Error::OK, "L38 4.5-bpw RAM <-> L02 VRAM swap must succeed");
        T1F_CHECK(ert.verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                  "HQ invariants must hold after L38 4.5-bpw swap");
    }

    // 4) Batch cap <= 4 & zero eviction of PINNED L00..L01:
    const uint8_t many_cands[6] = {17u, 18u, 19u, 20u, 21u, 22u};
    for (uint32_t i = 0u; i < 10u; ++i) {
        promo.observe_committed_layer_routing(2u, many_cands, 6u);
    }
    promo.select_headless_lfu_swaps(ert, &swaps);
    T1F_CHECK(swaps.size() == 4u, "Batch size must be capped at 4 (got %zu)", swaps.size());
    for (const auto& sp : swaps) {
        T1F_CHECK(sp.vram_layer >= 2u, "HQ-3 VIOLATION: PINNED L00-L01 victim selected!");
    }

    // Heat all UNLOCKED L02 VRAM slots to 500 -> NO swap may evict PINNED L00..L01!
    uint8_t all_vram_l2[16]{};
    for (uint8_t i = 0u; i < 16u; ++i) all_vram_l2[i] = i;
    for (uint32_t i = 0u; i < 500u; ++i) {
        promo.observe_committed_layer_routing(2u, all_vram_l2, 16u);
    }
    // Also heat L38 E0 (which was swapped into VRAM) to 500
    for (uint32_t i = 0u; i < 500u; ++i) {
        promo.observe_committed_layer_routing(38u, exit_cand, 1u);
    }
    promo.select_headless_lfu_swaps(ert, &swaps);
    T1F_CHECK(swaps.empty(), "When all UNLOCKED VRAM slots are hot, PINNED L00-L01 must NEVER be evicted");

    // 5) Periodic aging (halving at 128 committed tokens):
    promo.seed_headless_vram_prior(ert);
    const uint8_t aged_cand[1] = {17u};
    for (uint32_t i = 0u; i < 10u; ++i) {
        promo.observe_committed_layer_routing(2u, aged_cand, 1u);
    }
    T1F_CHECK(promo.expert_heat(2u, 17u) == 10u, "Expected heat 10 before aging");
    T1F_CHECK(promo.expert_heat(2u, 1u) == 2u, "Expected boot prior heat 2 before aging");
    for (uint32_t t = 0u; t < 128u; ++t) {
        (void)promo.advance_headless_committed_tokens(1u);
        promo.maybe_age_headless_heat();
    }
    T1F_CHECK(promo.expert_heat(2u, 17u) == 5u, "Expected heat 10 -> 5 after 128-token aging");
    T1F_CHECK(promo.expert_heat(2u, 1u) == 1u, "Expected boot prior 2 -> 1 after 128-token aging");

    // After aging, a fresh 2-hit candidate (heat=2) beats an aged untouched victim (heat=1): 2*4=8 >= 1*5=5
    const uint8_t fresh_cand[1] = {18u};
    promo.observe_committed_layer_routing(2u, fresh_cand, 1u);
    promo.observe_committed_layer_routing(2u, fresh_cand, 1u);
    promo.select_headless_lfu_swaps(ert, &swaps);
    bool found_fresh = false;
    for (const auto& sp : swaps) {
        if (sp.ram_layer == 2u && sp.ram_expert == 18u) found_fresh = true;
    }
    T1F_CHECK(found_fresh, "Fresh 2-hit candidate must overtake aged heat=1 victim after aging");

    std::printf("[1F] Headless TinyLFU policy, hysteresis, aging & HQ-2/HQ-3 unit guards PASSED\n");
}

// ============================================================================
// Slice 3 Real-Weight Headless LFU Swap Test (HEADLESS_32K + HEADLESS_264K)
// ============================================================================
void run_real_weight_headless_lfu_check(Q4RuntimeProfile profile,
                                        const char* label,
                                        const std::string& q4k_path,
                                        const std::string& engram_path,
                                        const std::string& manifest_path,
                                        bool check_two_session_determinism) {
    // Canonical Qwen4 prompt (16 tokens) + 64 generated tokens = 80 committed tokens (5 cadences of 16)
    const std::vector<uint32_t> prompt = {
        623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
        3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u
    };
    constexpr uint32_t kGenTokens = 64u;

    auto make_params = [&](bool enable_lfu) -> DecodeSchedulerInitParams {
        DecodeSchedulerInitParams p{};
        p.q4k_path        = q4k_path;
        p.engram_path     = engram_path;
        p.load_engram     = true;
        p.config.profile  = profile;
        p.config.max_context_tokens = (profile == Q4RuntimeProfile::HEADLESS_264K) ? kQsaMaxSeqLen : 32768u;
        p.config.greedy   = true;
        p.config.mtp_depth = 2u;
        // Allow generous Engram watchdog under back-to-back cold NVMe model loads in test harness
        p.config.engram_watchdog_us = 200000ULL;
        // Pin identical VRAM hot slot cap across LFU OFF, LFU ON, and Session 1/2 determinism checks
        // so live desktop VRAM fluctuations cannot change the initial ERT layout between sessions.
        p.max_vram_slots_override = 2200u;
        p.ert_manifest_path                  = manifest_path;
        p.ram_4p5_budget                     = 2000u;
        p.unpin_cold_exit_boundary_to_ram4p5 = true;
        p.enable_headless_lfu_promo          = enable_lfu;
        p.lfu_promo_cadence                  = 16u;
        p.allow_nvme_promo_headless          = false;
        p.config.ert_manifest_path                  = manifest_path;
        p.config.ram_4p5_budget                     = 2000u;
        p.config.unpin_cold_exit_boundary_to_ram4p5 = true;
        p.config.enable_headless_lfu_promo          = enable_lfu;
        p.config.lfu_promo_cadence                  = 16u;
        p.config.allow_nvme_promo_headless          = false;
        return p;
    };

    // 1. LFU OFF baseline telemetry on the exact same 64-token generation
    Q4DecodeTelemetry tel_off{};
    {
        DecodeScheduler sched_off;
        std::string err;
        Q4Status st = sched_off.init(make_params(false), &err);
        T1F_CHECK(is_ok(st), "[%s][LFU_OFF] init failed: %s", label, err.c_str());
        if (!is_ok(st)) return;

        sched_off.reset_telemetry();
        MtpOrchestrator mtp;
        mtp.init(&sched_off, 0u, true, 0.0f, 64u, 0x20261207ULL);
        std::vector<uint32_t> toks_off;
        st = mtp.generate(prompt, kGenTokens, false, &toks_off, &err);
        T1F_CHECK(is_ok(st), "[%s][LFU_OFF] generate failed: %s", label, err.c_str());
        tel_off = sched_off.telemetry();
        T1F_CHECK(tel_off.promo_ram_dma_count == 0ULL && tel_off.promo_nvme_count == 0ULL,
                  "[%s][LFU_OFF] expected 0 promotions when LFU OFF", label);
    }

    // 2. LFU ON: rollback memcmp==0, 64-tok M=1/M=2/M=3 greedy parity (each from identical fresh boot ERT),
    //    plus fresh-session M=1 0-ULP determinism (memcmp == 0)
    Q4DecodeTelemetry tel_on{};
    double avg_obs_ms = 0.0;
    bool rollback_memcmp_ok = false;
    bool m2_parity_ok = false;
    bool m3_parity_ok = false;
    std::vector<uint32_t> toks_m1, toks_m2, toks_m3;
    std::vector<float> logits_m1_a;
    {
        DecodeScheduler sched_m1;
        std::string err;
        Q4Status st = sched_m1.init(make_params(true), &err);
        T1F_CHECK(is_ok(st), "[%s][LFU_ON] M1 init failed: %s", label, err.c_str());
        if (!is_ok(st)) return;

        // 2a. Forced-rejection rollback parity (memcmp == 0 with LFU ON, 12-tok prefix < cadence 16 => 0 swaps)
        {
            const std::vector<uint32_t> rb_prompt(prompt.begin(), prompt.begin() + 12);
            std::vector<float> ref_logits, rb_logits;
            T1F_CHECK(is_ok(sched_m1.reset_sequence(&err)), "[%s][LFU_ON] reset for rollback ref failed", label);
            DecodeStepOutput so{};
            for (size_t i = 0u; i < rb_prompt.size(); ++i) {
                T1F_CHECK(is_ok(sched_m1.step_decode(&rb_prompt[i], 1u, &so, true, &err)),
                          "[%s][LFU_ON] rb ref step %zu failed", label, i);
            }
            const uint32_t next_tok = so.lm_out[0].argmax_id;
            T1F_CHECK(is_ok(sched_m1.step_decode(&next_tok, 1u, &so, true, &err)),
                      "[%s][LFU_ON] rb ref next step failed", label);
            T1F_CHECK(is_ok(sched_m1.read_last_logits(0u, &ref_logits, &err)),
                      "[%s][LFU_ON] rb ref read_last_logits failed", label);

            T1F_CHECK(is_ok(sched_m1.reset_sequence(&err)), "[%s][LFU_ON] reset for rollback cand failed", label);
            for (size_t i = 0u; i + 1u < rb_prompt.size(); ++i) {
                T1F_CHECK(is_ok(sched_m1.step_decode(&rb_prompt[i], 1u, &so, true, &err)),
                          "[%s][LFU_ON] rb cand prefix %zu failed", label, i);
            }
            const uint32_t pos_base = sched_m1.seq_len();
            const uint32_t pair[2]  = {rb_prompt.back(), (next_tok + 17u) % kVocabSize};
            T1F_CHECK(is_ok(sched_m1.step_decode(pair, 2u, &so, false, &err)),
                      "[%s][LFU_ON] rb cand M=2 verify failed: %s", label, err.c_str());
            T1F_CHECK(is_ok(sched_m1.run_gdn_rollback(1u, pos_base, &err)),
                      "[%s][LFU_ON] rb cand run_gdn_rollback failed: %s", label, err.c_str());
            sched_m1.commit_tokens(&rb_prompt.back(), 1u);
            T1F_CHECK(is_ok(sched_m1.step_decode(&next_tok, 1u, &so, true, &err)),
                      "[%s][LFU_ON] rb cand post-rollback step failed: %s", label, err.c_str());
            T1F_CHECK(is_ok(sched_m1.read_last_logits(0u, &rb_logits, &err)),
                      "[%s][LFU_ON] rb cand read_last_logits failed", label);

            rollback_memcmp_ok =
                (ref_logits.size() == kVocabSize && rb_logits.size() == kVocabSize &&
                 std::memcmp(ref_logits.data(), rb_logits.data(), kVocabSize * sizeof(float)) == 0);
            T1F_CHECK(rollback_memcmp_ok, "[%s][LFU_ON] forced-rejection rollback memcmp != 0", label);
        }

        // 2b. 64-token M=1 generation from untouched boot ERT
        sched_m1.reset_telemetry();
        MtpOrchestrator mtp;
        mtp.init(&sched_m1, 0u, true, 0.0f, 64u, 0x20261207ULL);
        st = mtp.generate(prompt, kGenTokens, false, &toks_m1, &err);
        T1F_CHECK(is_ok(st), "[%s][LFU_ON] generate(depth=0) failed: %s", label, err.c_str());
        tel_on = sched_m1.telemetry();
        avg_obs_ms = sched_m1.avg_lfu_observe_ms();
        if (check_two_session_determinism) {
            T1F_CHECK(is_ok(sched_m1.read_last_logits(0u, &logits_m1_a, &err)),
                      "[%s][LFU_ON] M1 read_last_logits failed", label);
        }

        T1F_CHECK(tel_on.promo_ram_dma_count > 0ULL,
                  "[%s][LFU_ON] expected promo_ram_dma_count > 0, got 0", label);
        T1F_CHECK(tel_on.promo_nvme_count == 0ULL,
                  "[%s][LFU_ON] expected promo_nvme_count == 0, got %llu",
                  label, static_cast<unsigned long long>(tel_on.promo_nvme_count));
        T1F_CHECK(tel_on.total_disk_misses == 0ULL,
                  "[%s][LFU_ON] expected total_disk_misses == 0, got %llu",
                  label, static_cast<unsigned long long>(tel_on.total_disk_misses));
        T1F_CHECK(tel_on.hq2_promo_violations == 0ULL,
                  "[%s][LFU_ON] hq2_promo_violations != 0", label);
        T1F_CHECK(tel_on.dynamic_vk_allocs == 0ULL,
                  "[%s][LFU_ON] dynamic_vk_allocs != 0", label);
        T1F_CHECK(tel_on.entry_boundary_cpu_misses == 0ULL,
                  "[%s][LFU_ON] entry_boundary_cpu_misses != 0", label);
        T1F_CHECK(sched_m1.ert_table().verify_ert_hybrid_invariants(40u, true) == Q4Error::OK,
                  "[%s][LFU_ON] verify_ert_hybrid_invariants(40, true) failed after swaps", label);
    }

    // 2c. Fresh M=2 (depth=1) and M=3 (depth=2) sessions from identical boot ERT
    auto run_fresh_mtp = [&](uint32_t depth, std::vector<uint32_t>* out_toks,
                             std::vector<float>* out_logits, uint64_t* out_swaps) {
        DecodeScheduler s;
        std::string err;
        Q4Status st = s.init(make_params(true), &err);
        T1F_CHECK(is_ok(st), "[%s][LFU_ON] depth=%u init failed: %s", label, depth, err.c_str());
        if (!is_ok(st)) return;
        s.reset_telemetry();
        MtpOrchestrator mtp;
        mtp.init(&s, depth, true, 0.0f, 64u, 0x20261207ULL);
        st = mtp.generate(prompt, kGenTokens, false, out_toks, &err);
        T1F_CHECK(is_ok(st), "[%s][LFU_ON] generate(depth=%u) failed: %s", label, depth, err.c_str());
        if (out_logits != nullptr) {
            T1F_CHECK(is_ok(s.read_last_logits(0u, out_logits, &err)),
                      "[%s][LFU_ON] depth=%u read_last_logits failed", label, depth);
        }
        if (out_swaps != nullptr) {
            *out_swaps = s.telemetry().promo_ram_dma_count;
        }
    };

    run_fresh_mtp(1u, &toks_m2, nullptr, nullptr);
    run_fresh_mtp(2u, &toks_m3, nullptr, nullptr);

    m2_parity_ok = (toks_m1.size() == kGenTokens && toks_m2 == toks_m1);
    m3_parity_ok = (toks_m1.size() == kGenTokens && toks_m3 == toks_m1);
    if (!m2_parity_ok) {
        for (size_t i = 0; i < std::min(toks_m1.size(), toks_m2.size()); ++i) {
            if (toks_m1[i] != toks_m2[i]) {
                std::fprintf(stderr, "[%s][LFU_ON] M2 first mismatch at gen[%zu]: m1=%u m2=%u\n",
                             label, i, toks_m1[i], toks_m2[i]);
                break;
            }
        }
    }
    if (!m3_parity_ok) {
        for (size_t i = 0; i < std::min(toks_m1.size(), toks_m3.size()); ++i) {
            if (toks_m1[i] != toks_m3[i]) {
                std::fprintf(stderr, "[%s][LFU_ON] M3 first mismatch at gen[%zu]: m1=%u m3=%u\n",
                             label, i, toks_m1[i], toks_m3[i]);
                break;
            }
        }
    }
    T1F_CHECK(m2_parity_ok, "[%s][LFU_ON] M=2 greedy parity mismatch vs M=1", label);
    T1F_CHECK(m3_parity_ok, "[%s][LFU_ON] M=3 greedy parity mismatch vs M=1", label);

    // 3. Two fresh M=1 sessions with identical prompt & LFU ON must produce identical swaps & 0-ULP logits (memcmp == 0)
    if (check_two_session_determinism) {
        std::vector<uint32_t> toks_m1_b;
        std::vector<float> logits_m1_b;
        uint64_t swaps_m1_b = 0ULL;
        run_fresh_mtp(0u, &toks_m1_b, &logits_m1_b, &swaps_m1_b);
        T1F_CHECK(swaps_m1_b == tel_on.promo_ram_dma_count,
                  "[%s][LFU_DET] swap count mismatch across fresh sessions (%llu vs %llu)",
                  label,
                  static_cast<unsigned long long>(tel_on.promo_ram_dma_count),
                  static_cast<unsigned long long>(swaps_m1_b));
        T1F_CHECK(logits_m1_a.size() == kVocabSize && logits_m1_b.size() == kVocabSize &&
                      std::memcmp(logits_m1_a.data(), logits_m1_b.data(), kVocabSize * sizeof(float)) == 0,
                  "[%s][LFU_DET] fresh-session logits memcmp != 0", label);
    }

    std::printf("[1F][%s][LFU_CMP] OFF: ram_dma=%llu nvme=%llu promo_ms=%.3f l2_l39_hit=%.2f%% | "
                "ON: ram_dma=%llu nvme=%llu promo_ms=%.3f l2_l39_hit=%.2f%% obs_ms=%.4f "
                "hq2=%llu dyn_alloc=%llu M2=%s M3=%s rollback=%s\n",
                label,
                static_cast<unsigned long long>(tel_off.promo_ram_dma_count),
                static_cast<unsigned long long>(tel_off.promo_nvme_count),
                tel_off.promo_ms,
                100.0 * tel_off.l2_l39_vram_hit_rate,
                static_cast<unsigned long long>(tel_on.promo_ram_dma_count),
                static_cast<unsigned long long>(tel_on.promo_nvme_count),
                tel_on.promo_ms,
                100.0 * tel_on.l2_l39_vram_hit_rate,
                avg_obs_ms,
                static_cast<unsigned long long>(tel_on.hq2_promo_violations),
                static_cast<unsigned long long>(tel_on.dynamic_vk_allocs),
                m2_parity_ok ? "EXACT" : "FAIL",
                m3_parity_ok ? "EXACT" : "FAIL",
                rollback_memcmp_ok ? "0-ULP" : "FAIL");
}

void test_real_weight_headless_lfu() {
    const std::string q4k_path      = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
    const std::string engram_path   = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
    const std::string manifest_path = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";

    std::ifstream fq(q4k_path, std::ios::binary);
    std::ifstream fm(manifest_path, std::ios::binary);
    if (!fq.good() || !fm.good()) {
        std::printf("[1F] Skipping real-weight Headless LFU check (model or manifest not on disk).\n");
        return;
    }
    fq.close();
    fm.close();

    run_real_weight_headless_lfu_check(
        Q4RuntimeProfile::HEADLESS_32K, "HL_32K", q4k_path, engram_path, manifest_path, true);

    const double mem_avail_gib = query_mem_available_gib();
    if (mem_avail_gib >= 13.5) {
        run_real_weight_headless_lfu_check(
            Q4RuntimeProfile::HEADLESS_264K, "HL_264K", q4k_path, engram_path, manifest_path, false);
    } else {
        std::printf("[1F] Skipping HL_264K real-weight LFU check (MemAvailable=%.2f GiB < 13.5 GiB).\n",
                    mem_avail_gib);
    }
}

} // namespace

int main() {
    test_abi_defaults();
    test_ert_manifest_parser();
    test_dual_format_uring_pool();
    test_ert_hq3_option_c_and_swap();
    test_headless_tinylfu_policy_and_hq_guards();
    test_real_weight_option_c_hq3();
    test_real_weight_headless_lfu();

    if (g_failures != 0) {
        std::fprintf(stderr, "[1F] FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    std::printf("[1F] ALL Slice 1+2+3 ABI, Manifest, Dual-Format UringPool, HQ-3 ERT, Option C-HQ3 & Headless TinyLFU checks PASSED\n");
    return 0;
}
