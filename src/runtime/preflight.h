#pragma once

#include <cstdint>
#include <string>

#include "qwen4/error.h"
#include "io/uring_pool.h"

namespace qwen4::runtime {

enum class DisplayProfile : uint8_t {
    HEADLESS = 0,
    WAYLAND  = 1,
};

struct MeminfoSnapshot {
    uint64_t mem_total_kib      = 0;
    uint64_t mem_available_kib  = 0;
    uint64_t cached_kib         = 0;
    uint64_t swap_free_kib      = 0;
    uint64_t hugepages_total    = 0;
    uint64_t hugepages_free     = 0;
    uint64_t hugepagesize_kib   = 2048;
    uint64_t mem_free_kib       = 0;
};

struct PreflightReport {
    std::string    drm_card_path;
    uint64_t       vram_total_bytes      = 0;
    uint64_t       vram_used_bytes       = 0;
    uint64_t       gtt_total_bytes       = 0;
    uint64_t       gtt_used_bytes        = 0;
    DisplayProfile display_profile       = DisplayProfile::HEADLESS;
    uint64_t       rlimit_memlock_bytes  = 0;
    io::MemlockMode memlock_mode         = io::MemlockMode::STOCK_8MIB;
    MeminfoSnapshot meminfo{};
    bool           nocow_checked         = false;
    bool           nocow_ok              = false;

    double vram_total_gib() const noexcept {
        return static_cast<double>(vram_total_bytes) / static_cast<double>(1ULL << 30);
    }
    double gtt_total_gib() const noexcept {
        return static_cast<double>(gtt_total_bytes) / static_cast<double>(1ULL << 30);
    }
};

// Samples /proc/meminfo for Cached, SwapFree, MemTotal, MemFree, MemAvailable, HugePages_Free.
MeminfoSnapshot sample_meminfo() noexcept;

// Checks FS_NOCOW_FL (chattr +C) on a file or directory path.
Q4Status check_path_nocow(const std::string& path, bool allow_cow_dev = false, std::string* err = nullptr);

// Probes live sysfs VRAM/GTT, Wayland/Headless, RLIMIT_MEMLOCK, /proc/meminfo, and optional path NoCOW.
Q4Status run_preflight(PreflightReport* out,
                       const std::string& storage_check_path = "",
                       bool allow_cow_dev = false,
                       std::string* err = nullptr);

} // namespace qwen4::runtime
