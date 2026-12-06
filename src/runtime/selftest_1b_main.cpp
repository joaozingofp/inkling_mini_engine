#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "cpu/avx2_cold3p5_q4.h"
#include "cpu/avx2_nvfp4_q4.h"
#include "cpu/worker_pool.h"
#include "gpu/pipelines/startup_selftest.h"
#include "io/engram_io.h"
#include "io/uring_pool.h"
#include "qwen4/ert_abi.h"
#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/isa_audit_abi.h"
#include "qwen4/kv_page_abi.h"
#include "qwen4/rebar_abi.h"
#include "runtime/ert_table.h"
#include "runtime/preflight.h"
#include "runtime/rebar_mailbox.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"
#include "runtime/vram_arena.h"

using namespace qwen4;
using namespace qwen4::runtime;
using namespace qwen4::io;
using namespace qwen4::cpu;

namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failures = 0;

#define ST_CHECK(cond, fmt, ...)                                                      \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_failures;                                                             \
            std::fprintf(stderr, "  [FAIL] line %d: " fmt "\n", __LINE__, ##__VA_ARGS__); \
        }                                                                             \
    } while (0)

std::string get_exe_dir() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf).parent_path().string();
    }
    return fs::current_path().string();
}

void* alloc_aligned(size_t align, size_t bytes) noexcept {
    void* p = nullptr;
    if (posix_memalign(&p, align, bytes) != 0) {
        return nullptr;
    }
    return p;
}

bool write_pattern_file(const std::string& path, size_t bytes, bool set_nocow, std::string* err) {
    ::unlink(path.c_str());
    const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0644);
    if (fd < 0) {
        if (err) *err = "open(O_CREAT) failed";
        return false;
    }
    if (set_nocow) {
        int flags = 0;
        if (ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0) {
            flags |= FS_NOCOW_FL;
            (void)ioctl(fd, FS_IOC_SETFLAGS, &flags);
        }
    }
    uint8_t* buf = static_cast<uint8_t*>(alloc_aligned(4096u, bytes));
    if (!buf) {
        ::close(fd);
        if (err) *err = "posix_memalign failed";
        return false;
    }
    for (size_t i = 0; i < bytes; i += 4u) {
        const uint32_t v = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);
        std::memcpy(buf + i, &v, 4u);
    }
    size_t written = 0;
    while (written < bytes) {
        const ssize_t n = ::write(fd, buf + written, bytes - written);
        if (n <= 0) {
            std::free(buf);
            ::close(fd);
            if (err) *err = "write failed";
            return false;
        }
        written += static_cast<size_t>(n);
    }
    (void)::fsync(fd);
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
    std::free(buf);
    ::close(fd);
    return true;
}

double median_of(std::vector<double>& v) noexcept {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

} // namespace

int main() {
    std::printf("========================================================================\n");
    std::printf("Qwen4-35B-A3B Milestone 1B Runtime Self-Test (selftest_1b)\n");
    std::printf("========================================================================\n");

    const std::string btrfs_work_dir = get_exe_dir();
    const std::string pid_str = std::to_string(static_cast<unsigned long>(::getpid()));
    const MeminfoSnapshot mem_start = sample_meminfo();

    // =========================================================================
    // 1. Live sysfs VRAM / GTT Preflight & RLIMIT_MEMLOCK Auto-Mode
    // =========================================================================
    PreflightReport pf{};
    std::string err;
    const Q4Status pf_st = run_preflight(&pf, "", false, &err);
    ST_CHECK(is_ok(pf_st), "run_preflight failed: %s (%s)", q4_status_name(pf_st), err.c_str());
    if (is_ok(pf_st)) {
        std::printf("[1] Sysfs Preflight (%s): VRAM=%.3f GiB (%llu MiB), GTT=%.3f GiB (%llu MiB), "
                    "profile=%s, RLIMIT_MEMLOCK=%llu KiB (%s)\n",
                    pf.drm_card_path.c_str(),
                    pf.vram_total_gib(),
                    static_cast<unsigned long long>(pf.vram_total_bytes / (1024ULL * 1024ULL)),
                    pf.gtt_total_gib(),
                    static_cast<unsigned long long>(pf.gtt_total_bytes / (1024ULL * 1024ULL)),
                    pf.display_profile == DisplayProfile::WAYLAND ? "WAYLAND" : "HEADLESS",
                    static_cast<unsigned long long>(pf.rlimit_memlock_bytes / 1024ULL),
                    pf.memlock_mode == MemlockMode::FULL_SLICES ? "FULL_SLICES" : "STOCK_8MIB");
        ST_CHECK(pf.vram_total_gib() >= 7.5 && pf.vram_total_gib() <= 8.5,
                 "Expected ~7.984 GiB VRAM, got %.3f GiB", pf.vram_total_gib());
        ST_CHECK(pf.gtt_total_gib() >= 7.0 && pf.gtt_total_gib() <= 9.0,
                 "Expected ~7.775 GiB GTT, got %.3f GiB", pf.gtt_total_gib());
    }

    // =========================================================================
    // 2. Vulkan Context + Unconditional <= 5.0 ms Startup ACO Self-Test
    // =========================================================================
    VkContext vk;
    VkContextConfig vk_cfg{};
    vk_cfg.run_startup_selftest = true;
    const Q4Status vk_st = vk.init(vk_cfg, &err);
    ST_CHECK(is_ok(vk_st), "VkContext::init failed: %s (%s)", q4_status_name(vk_st), err.c_str());

    if (is_ok(vk_st)) {
        const auto& rep = vk.startup_selftest_report();
        const VkMemoryPropertyFlags gtt_flags =
            vk.memory_properties().memoryTypes[vk.gtt_staging_mem_type()].propertyFlags;
        const VkMemoryPropertyFlags rebar_flags =
            vk.memory_properties().memoryTypes[vk.rebar_mailbox_mem_type()].propertyFlags;

        std::printf("[2] Vulkan Context: %s (API %u.%u.%u, DenormPreserveF16=%d, "
                    "VRAM=MT[%u], GTT_STAGING=MT[%u] flags=0x%x, M_REBAR=MT[%u] flags=0x%x)\n",
                    vk.device_properties().deviceName,
                    VK_API_VERSION_MAJOR(vk.device_properties().apiVersion),
                    VK_API_VERSION_MINOR(vk.device_properties().apiVersion),
                    VK_API_VERSION_PATCH(vk.device_properties().apiVersion),
                    vk.denorm_preserve_fp16() ? 1 : 0,
                    vk.vram_mem_type(),
                    vk.gtt_staging_mem_type(), gtt_flags,
                    vk.rebar_mailbox_mem_type(), rebar_flags);
        std::printf("    Startup ACO Selftest: elapsed=%.3f ms (<= 5.0 ms), ISA=%u/%u, "
                    "coopmat=(%u,%u)/256, e2m1=%u/4096, fp8=%u/256, nan_inf=%u, fault_abort=%u\n",
                    rep.elapsed_ms, rep.isa_all_passed, rep.isa_pipelines_audited,
                    rep.coopmat_test1_exact, rep.coopmat_test2_exact,
                    rep.e2m1_nvfp4_checked, rep.e2m1_fp8_checked,
                    rep.e2m1_nan_inf_count, rep.fault_inject_aborted);

        ST_CHECK(vk.denorm_preserve_fp16(), "shaderDenormPreserveFloat16 must be VK_TRUE");
        ST_CHECK((gtt_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u &&
                 (gtt_flags & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) == 0u,
                 "GTT_STAGING must be HOST_CACHED && !AMD_UC (flags=0x%x)", gtt_flags);
        ST_CHECK((rebar_flags & (VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                                 VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD)) ==
                 (VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                  VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD),
                 "M_REBAR must have AMD_COHERENT | AMD_UC (flags=0x%x)", rebar_flags);

        ST_CHECK(rep.isa_all_passed == 1u && rep.isa_pipelines_audited == 2u,
                 "Startup ISA audit failed");
        ST_CHECK(rep.coopmat_test1_exact == kCoopmatSelftestExactLanes &&
                 rep.coopmat_test2_exact == kCoopmatSelftestExactLanes,
                 "CoopMat selftest exactness failed");
        ST_CHECK(rep.e2m1_nvfp4_checked == kE2m1SelftestNvfp4Pairs &&
                 rep.e2m1_fp8_checked == kE2m1SelftestFp8Pairs &&
                 rep.e2m1_nan_inf_count == 0u,
                 "E2M1/FP8 numeric selftest failed");
        ST_CHECK(rep.fault_inject_aborted == 1u, "Fault-injection abort was not triggered");
        ST_CHECK(rep.elapsed_ms <= kStartupSelftestMaxMs,
                 "Startup selftest exceeded 5.0 ms: %.3f ms", rep.elapsed_ms);

        // =====================================================================
        // 3. Vulkan GTT == 130 MiB (<= 2.0%) + Bidirectional VRAM Arena
        // =====================================================================
        StagingRing staging;
        RebarMailbox rebar;
        VramArena arena;

        ST_CHECK(is_ok(staging.init(vk, &err)), "StagingRing::init failed: %s", err.c_str());
        ST_CHECK(is_ok(rebar.init(vk, &err)), "RebarMailbox::init failed: %s", err.c_str());

        const uint64_t gtt_alloc = staging.allocated_gtt_bytes() + rebar.allocated_gtt_bytes();
        const double gtt_pct = (pf.gtt_total_bytes > 0ULL)
            ? (100.0 * static_cast<double>(gtt_alloc) / static_cast<double>(pf.gtt_total_bytes))
            : 100.0;
        std::printf("[3] Vulkan GTT Budget: %llu MiB (128 MiB staging + 2 MiB M_REBAR) = %.3f%% (<= 2.0%%)\n",
                    static_cast<unsigned long long>(gtt_alloc / (1024ULL * 1024ULL)), gtt_pct);
        ST_CHECK(gtt_alloc == 130ULL * 1024ULL * 1024ULL,
                 "Expected 130 MiB Vulkan GTT, got %llu B", static_cast<unsigned long long>(gtt_alloc));
        ST_CHECK(gtt_pct <= 2.0, "Vulkan GTT %.3f%% exceeds 2.0%% cap", gtt_pct);

        VramArenaConfig acfg{};
        acfg.arena_bytes         = 256ULL * 1024ULL * 1024ULL;
        acfg.qsa_idx_slabs       = kQsaIdxSlabsMain32k;
        acfg.qsa_kv_slabs        = kQsaKvSlabsMain32k;
        acfg.promo_staging_slots = 8u;
        ST_CHECK(is_ok(arena.init(vk, acfg, &err)), "VramArena::init failed: %s", err.c_str());
        if (arena.is_initialized()) {
            ST_CHECK(arena.bottom_up_end_offset() <= arena.top_down_frontier_offset(),
                     "VramArena bottom-up/top-down overlap");
            ST_CHECK(arena.hot_expert_slot_count() > 0u, "VramArena hot_expert_slot_count == 0");
            ST_CHECK(arena.idx_slab_bda(0u) != 0u && arena.kv_slab_bda(0u) != 0u &&
                     arena.expert_slot_bda(0u) != 0u && arena.promo_slot_bda(0u) != 0u,
                     "VramArena BDA resolution returned 0");
        }

        // =====================================================================
        // 4. M_REBAR < 2 us GPU Wakeup (1,000 trials, 0 stale-L2) + Watchdog Trip
        // =====================================================================
        if (rebar.is_initialized()) {
            StartupSelftestVkHandles sh{};
            sh.phys = vk.physical_device();
            sh.device = vk.device();
            sh.compute_queue = vk.compute_queue();
            sh.compute_qfam = vk.compute_queue_family();

            RebarWakeupSelftestReport wrep{};
            const Q4Status wst = run_rebar_wakeup_selftest(sh, rebar.bda(), rebar.mailbox(), 1000u, &wrep);
            std::printf("[4] M_REBAR Wakeup (1000 trials): p50=%.3f us (< 2.0 us), p99=%.3f us, max=%.3f us, "
                        "stale_l2_hangs=%u, watchdog_tripped=%d (%.3f ms), ISA=%u\n",
                        wrep.p50_us, wrep.p99_us, wrep.max_us, wrep.stale_l2_hangs,
                        wrep.watchdog_tripped ? 1 : 0, wrep.watchdog_elapsed_ms, wrep.isa_report.passed);
            ST_CHECK(is_ok(wst), "run_rebar_wakeup_selftest failed: %s", q4_status_name(wst));
            ST_CHECK(wrep.p50_us < 2.0, "M_REBAR p50=%.3f us >= 2.0 us", wrep.p50_us);
            ST_CHECK(wrep.stale_l2_hangs == 0u, "M_REBAR stale_l2_hangs=%u", wrep.stale_l2_hangs);
            ST_CHECK(wrep.watchdog_tripped, "M_REBAR watchdog did not trip under fault injection");
            ST_CHECK(wrep.isa_report.passed == 1u, "rebar_wakeup_selftest ISA audit failed");
        }

        // =====================================================================
        // 5. Btrfs COW Rejection (on Btrfs ./build/ path) & io_uring READ_FIXED
        // =====================================================================
        const std::string cow_file = btrfs_work_dir + "/selftest_1b_cow_" + pid_str + ".tmp";
        const std::string nocow_file = btrfs_work_dir + "/selftest_1b_nocow_" + pid_str + ".tmp";
        const size_t io_test_bytes = 8ULL * 1024ULL * 1024ULL;

        ST_CHECK(write_pattern_file(cow_file, 4096u, /*set_nocow=*/false, &err),
                 "Failed creating COW test file in %s: %s", btrfs_work_dir.c_str(), err.c_str());
        ST_CHECK(write_pattern_file(nocow_file, io_test_bytes, /*set_nocow=*/true, &err),
                 "Failed creating NoCOW test file in %s: %s", btrfs_work_dir.c_str(), err.c_str());

        const Q4Status cow_st = check_path_nocow(cow_file, /*allow_cow_dev=*/false, &err);
        const Q4Status cow_dev_st = check_path_nocow(cow_file, /*allow_cow_dev=*/true, &err);
        const Q4Status nocow_st = check_path_nocow(nocow_file, /*allow_cow_dev=*/false, &err);
        std::printf("[5] Btrfs NoCOW Guard (%s): cow_reject=%s, allow_cow_dev=%s, nocow_ok=%s\n",
                    btrfs_work_dir.c_str(),
                    q4_status_name(cow_st), q4_status_name(cow_dev_st), q4_status_name(nocow_st));
        ST_CHECK(cow_st == Q4Status::BTRFS_COW_FORBIDDEN,
                 "Expected BTRFS_COW_FORBIDDEN on %s, got %s", cow_file.c_str(), q4_status_name(cow_st));
        ST_CHECK(is_ok(cow_dev_st), "allow_cow_dev=true failed");
        ST_CHECK(is_ok(nocow_st), "FS_NOCOW_FL file rejected: %s", q4_status_name(nocow_st));

        // io_uring READ_FIXED + StagingRing -> VRAM + Cached/SwapFree delta
        const MeminfoSnapshot mem_io_before = sample_meminfo();
        UringPool pool;
        UringPoolConfig pcfg{};
        pcfg.num_slices = 1u;
        pcfg.slice_bytes = 8ULL * 1024ULL * 1024ULL;
        pcfg.slot_format = Q4ExpertFormatId::Q3_SYM_E4M3;
        pcfg.prefer_hugetlb = false;
        pcfg.init_rings = true;
        const Q4Status pst = pool.init(pcfg, &err);
        ST_CHECK(is_ok(pst), "UringPool::init failed: %s (%s)", q4_status_name(pst), err.c_str());
        if (is_ok(pst)) {
            ST_CHECK(pool.rings_initialized() && !pool.sqpoll_enabled(), "UringPool rings/SQPOLL invariant");
            const int direct_fd = ::open(nocow_file.c_str(), O_RDONLY | O_DIRECT);
            ST_CHECK(direct_fd >= 0, "open(O_DIRECT) failed on %s", nocow_file.c_str());
            if (direct_fd >= 0) {
                const size_t chunk = pool.bulk_stage_bytes();
                const Q4Status rb_st = pool.read_fixed_bulk(direct_fd, 0ULL, chunk, 0u, &err);
                ST_CHECK(is_ok(rb_st), "read_fixed_bulk failed: %s (%s)", q4_status_name(rb_st), err.c_str());
                if (is_ok(rb_st)) {
                    uint32_t first_word = 0;
                    std::memcpy(&first_word, pool.bulk_stage_ptr(0u), 4u);
                    ST_CHECK(first_word == 0xA5A55A5Au, "read_fixed_bulk data mismatch: 0x%x", first_word);
                    if (staging.is_initialized() && arena.is_initialized()) {
                        const Q4Status up_st = staging.upload_to_vram(
                            vk, pool.bulk_stage_ptr(0u), chunk, arena.buffer(), 0ULL, 0u, &err);
                        ST_CHECK(is_ok(up_st), "StagingRing::upload_to_vram failed: %s", err.c_str());
                    }
                }

                uint64_t page_offs[48];
                for (uint32_t i = 0u; i < 48u; ++i) {
                    page_offs[i] = static_cast<uint64_t>(i * 7u) * 4096ULL;
                }
                const Q4Status re_st = pool.read_fixed_engram_pages(direct_fd, page_offs, 48u, &err);
                ST_CHECK(is_ok(re_st), "read_fixed_engram_pages(QD=48) failed: %s (%s)",
                         q4_status_name(re_st), err.c_str());
                if (is_ok(re_st)) {
                    const auto* ebuf = static_cast<const uint8_t*>(pool.engram_buf_ptr());
                    bool pages_ok = true;
                    for (uint32_t i = 0u; i < 48u; ++i) {
                        uint32_t got = 0;
                        std::memcpy(&got, ebuf + static_cast<size_t>(i) * 4096u, 4u);
                        const uint32_t exp = static_cast<uint32_t>(page_offs[i] * 2654435761u ^ 0xA5A55A5Au);
                        if (got != exp) {
                            pages_ok = false;
                            break;
                        }
                    }
                    ST_CHECK(pages_ok, "read_fixed_engram_pages(QD=48) payload mismatch");
                }
                ::close(direct_fd);
            }
            pool.shutdown();
        }
        const MeminfoSnapshot mem_io_after = sample_meminfo();
        const int64_t cached_delta_kib =
            static_cast<int64_t>(mem_io_after.cached_kib) - static_cast<int64_t>(mem_io_before.cached_kib);
        const int64_t swap_delta_kib =
            static_cast<int64_t>(mem_io_after.swap_free_kib) - static_cast<int64_t>(mem_io_before.swap_free_kib);
        std::printf("[6] io_uring READ_FIXED (%s): Cached delta=%.2f MiB (< 16 MiB), SwapFree delta=%lld KiB (>= 0, 0 swap consumed)\n",
                    pf.memlock_mode == MemlockMode::FULL_SLICES ? "FULL_SLICES" : "STOCK_8MIB",
                    static_cast<double>(cached_delta_kib) / 1024.0,
                    static_cast<long long>(swap_delta_kib));
        ST_CHECK(cached_delta_kib < 16LL * 1024LL,
                 "Cached delta %.2f MiB >= 16 MiB", static_cast<double>(cached_delta_kib) / 1024.0);
        ST_CHECK(swap_delta_kib >= 0LL, "SwapFree decreased by %lld KiB (expected >= 0, 0 swap consumed)",
                 static_cast<long long>(swap_delta_kib));

        ::unlink(cow_file.c_str());
        ::unlink(nocow_file.c_str());

        arena.shutdown();
        rebar.shutdown();
        staging.shutdown();
        vk.shutdown();
    }

    // =========================================================================
    // 7. HQ-1 / HQ-2 / HQ-3 ERT Promotion Guard Checks
    // =========================================================================
    {
        ErtTable ert;
        ST_CHECK(ert.set_entry(2u, 0u, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                               static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3), false,
                               kErtInvalidVramSlot, 42u, nullptr) == Q4Error::OK,
                 "Setting interior L2 E0 Q3_SYM_E4M3 RAM slot failed");

        const Q4Error hq2_ram = ert.promote_from_ram_to_vram(2u, 0u, 10u);
        const Q4Error hq2_exp = ert.promote_to_vram(
            2u, 0u, static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3), 10u);
        const Q4Error hq2_ok = ert.promote_to_vram(
            2u, 0u, static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW), 10u);
        const Q4Error hq1_bnd = ert.set_entry(
            0u, 0u, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::PINNED,
            static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3), true, 0u, kErtInvalidRamSlot);
        const Q4Error hq3_bnd = ert.set_entry(
            39u, 0u, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
            static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW), true, kErtInvalidVramSlot, 5u);

        std::printf("[7] ERT HQ-1..HQ-3 Guards: Q3->VRAM(ram)=%s, Q3->VRAM(explicit)=%s, "
                    "4.5->VRAM=%s, L0_Q3=%s, L39_RAM=%s\n",
                    q4_error_name(hq2_ram), q4_error_name(hq2_exp), q4_error_name(hq2_ok),
                    q4_error_name(hq1_bnd), q4_error_name(hq3_bnd));

        ST_CHECK(hq2_ram == Q4Error::INVALID_PROMO_FORMAT, "HQ-2 RAM promo did not return INVALID_PROMO_FORMAT");
        ST_CHECK(hq2_exp == Q4Error::INVALID_PROMO_FORMAT, "HQ-2 explicit promo did not return INVALID_PROMO_FORMAT");
        ST_CHECK(hq2_ok == Q4Error::OK, "Valid 4.5-bpw promo failed");
        ST_CHECK(hq1_bnd == Q4Error::BOUNDARY_FORMAT_VIOLATION, "HQ-1 boundary Q3 not rejected");
        ST_CHECK(hq3_bnd == Q4Error::BOUNDARY_RESIDENCY_VIOLATION, "HQ-3 boundary RAM residency not rejected");
    }

    // =========================================================================
    // 8. 5-Core No-SMT AVX2 Cold-L3 Timing (4.5-bpw <= 125 us, 3.5-bpw <= 120 us)
    // =========================================================================
    {
        WorkerPool wpool;
        ST_CHECK(wpool.init(5u, /*pin_coordinator_core0=*/true), "WorkerPool::init(5) failed");
        ST_CHECK(WorkerPool::verify_daz_ftz_disabled(), "MXCSR DAZ/FTZ must be disabled (0x%x)",
                 WorkerPool::read_mxcsr());

        constexpr size_t kSlots4p5 = 24u; // 40.6 MiB > 32 MiB L3
        constexpr size_t kSlots3p5 = 30u; // 39.6 MiB > 32 MiB L3
        auto* slots4 = static_cast<Q4Nvfp4ExpertSlot*>(alloc_aligned(64u, kSlots4p5 * sizeof(Q4Nvfp4ExpertSlot)));
        auto* slots3 = static_cast<Q4Cold3p5ExpertSlot*>(alloc_aligned(64u, kSlots3p5 * sizeof(Q4Cold3p5ExpertSlot)));
        ST_CHECK(slots4 != nullptr && slots3 != nullptr, "Failed allocating cold-L3 AVX2 slot rings");

        if (slots4 && slots3) {
            std::memset(slots4, 0x35, kSlots4p5 * sizeof(Q4Nvfp4ExpertSlot));
            std::memset(slots3, 0x2A, kSlots3p5 * sizeof(Q4Cold3p5ExpertSlot));
            for (size_t i = 0; i < kSlots4p5; ++i) {
                slots4[i].meta_tail.tensor_scale[0] = 0.05f;
                slots4[i].meta_tail.tensor_scale[1] = 0.05f;
                slots4[i].meta_tail.tensor_scale[2] = 0.05f;
                slots4[i].meta_tail.fmt_id = static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
            }
            for (size_t i = 0; i < kSlots3p5; ++i) {
                slots3[i].meta_tail.tensor_scale[0] = 0.05f;
                slots3[i].meta_tail.tensor_scale[1] = 0.05f;
                slots3[i].meta_tail.tensor_scale[2] = 0.05f;
                for (int k = 0; k < 4; ++k) slots3[i].meta_tail.mag_lut[k] = kQ3MagLut[k];
                slots3[i].meta_tail.fmt_id = static_cast<uint32_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
            }

            alignas(64) float x_in[4 * kHiddenDim];
            alignas(64) float mid_buf[4 * kMoeInterDim];
            alignas(64) float y_out[4 * kHiddenDim];
            for (size_t i = 0; i < 4 * kHiddenDim; ++i) {
                x_in[i] = 0.01f * static_cast<float>((i % 19u) - 9.0f);
            }

            std::printf("[8] 5-Core No-SMT AVX2 Cold-L3 Timing (pinned=%d, MXCSR=0x%x):\n",
                        wpool.all_pinned_verified() ? 1 : 0, WorkerPool::read_mxcsr());
            for (int M = 1; M <= 4; ++M) {
                // Warmup
                avx2_nvfp4_expert_swiglu(wpool, slots4[0], x_in, M, mid_buf, y_out);
                avx2_cold3p5_expert_swiglu(wpool, slots3[0], x_in, M, mid_buf, y_out);

                std::vector<double> t4, t3;
                t4.reserve(kSlots4p5);
                t3.reserve(kSlots3p5);
                for (size_t i = 0; i < kSlots4p5; ++i) {
                    const auto a = std::chrono::steady_clock::now();
                    avx2_nvfp4_expert_swiglu(wpool, slots4[i], x_in, M, mid_buf, y_out);
                    const auto b = std::chrono::steady_clock::now();
                    t4.push_back(std::chrono::duration<double, std::micro>(b - a).count());
                }
                for (size_t i = 0; i < kSlots3p5; ++i) {
                    const auto a = std::chrono::steady_clock::now();
                    avx2_cold3p5_expert_swiglu(wpool, slots3[i], x_in, M, mid_buf, y_out);
                    const auto b = std::chrono::steady_clock::now();
                    t3.push_back(std::chrono::duration<double, std::micro>(b - a).count());
                }
                const double med4 = median_of(t4);
                const double med3 = median_of(t3);
                std::printf("    M=%d: 4.5-bpw=%.2f us (<= 125 us) | 3.5-bpw=%.2f us (<= 120 us)\n",
                            M, med4, med3);
                ST_CHECK(med4 <= 125.0, "M=%d 4.5-bpw median %.2f us > 125 us", M, med4);
                ST_CHECK(med3 <= 120.0, "M=%d 3.5-bpw median %.2f us > 120 us", M, med3);
                ST_CHECK(std::isfinite(y_out[0]), "AVX2 output non-finite");
            }
            std::free(slots4);
            std::free(slots3);
        }
        wpool.shutdown();
    }

    // =========================================================================
    // 9. 140.25 MiB (HL) / 35.06 MiB (WL) 8-Way AVX2 CLOCK Row Cache Checks
    // =========================================================================
    {
        EngramRowCache hl_cache;
        ST_CHECK(hl_cache.init(EngramRowCache::kHeadlessSetsLog2), "HL EngramRowCache::init failed");
        ST_CHECK(hl_cache.total_bytes() == 147062784ULL, "HL cache size != 140.250 MiB");
        hl_cache.shutdown();

        EngramRowCache wl_cache;
        ST_CHECK(wl_cache.init(EngramRowCache::kWaylandSetsLog2), "WL EngramRowCache::init failed");
        ST_CHECK(wl_cache.total_bytes() == 36765696ULL, "WL cache size != 35.0625 MiB");

        // Find 10 distinct row_ids that hash to the same set in WL cache to exercise 8-way CLOCK eviction.
        std::vector<uint32_t> same_set_rows;
        const uint32_t target_set = 7u;
        for (uint32_t r = 1u; same_set_rows.size() < 10u && r < 2000000u; ++r) {
            if (((r * 0x9E3779B1u) >> (32u - EngramRowCache::kWaylandSetsLog2)) == target_set) {
                same_set_rows.push_back(r);
            }
        }
        ST_CHECK(same_set_rows.size() == 10u, "Could not generate 10 colliding row_ids");
        if (same_set_rows.size() == 10u) {
            uint8_t row_buf[kEngramQ8RowStride];
            for (size_t i = 0; i < 8u; ++i) {
                std::memset(row_buf, static_cast<int>(0x10u + i), sizeof(row_buf));
                ST_CHECK(wl_cache.insert(same_set_rows[i], row_buf) != nullptr, "CLOCK insert failed");
            }
            // Probe all 8 -> 8 hits, 0 evictions
            for (size_t i = 0; i < 8u; ++i) {
                const uint8_t* p = wl_cache.lookup(same_set_rows[i]);
                ST_CHECK(p != nullptr && p[0] == static_cast<uint8_t>(0x10u + i),
                         "CLOCK hit mismatch for way %zu", i);
            }
            ST_CHECK(wl_cache.evictions() == 0u, "Unexpected eviction before set full");
            // Insert 2 more into same set -> must trigger exactly 2 CLOCK evictions
            for (size_t i = 8u; i < 10u; ++i) {
                std::memset(row_buf, static_cast<int>(0x10u + i), sizeof(row_buf));
                wl_cache.insert(same_set_rows[i], row_buf);
            }
            ST_CHECK(wl_cache.evictions() == 2u, "Expected 2 CLOCK evictions, got %llu",
                     static_cast<unsigned long long>(wl_cache.evictions()));
            const uint8_t* p9 = wl_cache.lookup(same_set_rows[9]);
            ST_CHECK(p9 != nullptr && p9[0] == static_cast<uint8_t>(0x10u + 9u),
                     "CLOCK lookup failed for newly inserted row");
        }
        std::printf("[9] 8-Way AVX2 CLOCK Row Cache: HL=%.2f MiB (147062784 B), WL=%.2f MiB (36765696 B), "
                    "hits=%llu, evictions=%llu\n",
                    static_cast<double>(EngramRowCache::kHeadlessCacheBytes) / (1024.0 * 1024.0),
                    static_cast<double>(EngramRowCache::kWaylandCacheBytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(wl_cache.hits()),
                    static_cast<unsigned long long>(wl_cache.evictions()));
        wl_cache.shutdown();
    }

    const MeminfoSnapshot mem_end = sample_meminfo();
    const int64_t total_swap_delta =
        static_cast<int64_t>(mem_end.swap_free_kib) - static_cast<int64_t>(mem_start.swap_free_kib);
    ST_CHECK(total_swap_delta >= 0LL, "End-to-end SwapFree decreased by %lld KiB (expected >= 0, 0 swap consumed)",
             static_cast<long long>(total_swap_delta));

    std::printf("========================================================================\n");
    if (g_failures == 0) {
        std::printf("[PASS] selftest_1b (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] selftest_1b (%d/%d checks failed)\n", g_failures, g_checks);
    return 1;
}
