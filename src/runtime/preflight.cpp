#include "preflight.h"
#include "io/q4k_reader.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace qwen4::runtime {

namespace {

bool read_u64_file(const std::string& path, uint64_t* out) noexcept {
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    uint64_t v = 0;
    if (!(f >> v)) {
        return false;
    }
    *out = v;
    return true;
}

DisplayProfile detect_display_profile() noexcept {
    const char* wl = std::getenv("WAYLAND_DISPLAY");
    if (wl != nullptr && wl[0] != '\0') {
        return DisplayProfile::WAYLAND;
    }
    const char* xdg = std::getenv("XDG_SESSION_TYPE");
    if (xdg != nullptr && std::strcmp(xdg, "wayland") == 0) {
        return DisplayProfile::WAYLAND;
    }
    return DisplayProfile::HEADLESS;
}

} // namespace

MeminfoSnapshot sample_meminfo() noexcept {
    MeminfoSnapshot s{};
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) {
        return s;
    }
    std::string line;
    while (std::getline(f, line)) {
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = line.substr(0, colon);
        const char* p = line.c_str() + colon + 1;
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const unsigned long long val = std::strtoull(p, &end, 10);
        if (end == p) continue;

        if (key == "MemTotal")        s.mem_total_kib     = val;
        else if (key == "MemFree")      s.mem_free_kib = val;
        else if (key == "MemAvailable") s.mem_available_kib = val;
        else if (key == "Cached")     s.cached_kib        = val;
        else if (key == "SwapFree")   s.swap_free_kib     = val;
        else if (key == "HugePages_Total") s.hugepages_total = val;
        else if (key == "HugePages_Free")  s.hugepages_free  = val;
        else if (key == "Hugepagesize")    s.hugepagesize_kib = val;
    }
    return s;
}

Q4Status check_path_nocow(const std::string& path, bool allow_cow_dev, std::string* err) {
    if (path.empty()) {
        return Q4Status::INVALID_ARGUMENT;
    }
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err) *err = std::string("open failed for NoCOW check on ") + path + ": " + std::strerror(errno);
        return Q4Status::IO_OPEN_FAILED;
    }
    const Q4Status st = io::verify_fd_nocow(fd, allow_cow_dev, err);
    ::close(fd);
    return st;
}

Q4Status run_preflight(PreflightReport* out,
                       const std::string& storage_check_path,
                       bool allow_cow_dev,
                       std::string* err) {
    if (!out) {
        return Q4Status::INVALID_ARGUMENT;
    }
    *out = PreflightReport{};

    // Probe AMD GPU sysfs DRM card (mem_info_vram_total & mem_info_gtt_total)
    bool found_gpu = false;
    for (int card = 0; card < 8; ++card) {
        const std::string dev_dir = "/sys/class/drm/card" + std::to_string(card) + "/device";
        uint64_t vram_tot = 0, gtt_tot = 0;
        if (read_u64_file(dev_dir + "/mem_info_vram_total", &vram_tot) &&
            read_u64_file(dev_dir + "/mem_info_gtt_total", &gtt_tot)) {
            out->drm_card_path    = dev_dir;
            out->vram_total_bytes = vram_tot;
            out->gtt_total_bytes  = gtt_tot;
            (void)read_u64_file(dev_dir + "/mem_info_vram_used", &out->vram_used_bytes);
            (void)read_u64_file(dev_dir + "/mem_info_gtt_used",  &out->gtt_used_bytes);
            found_gpu = true;
            break;
        }
    }
    if (!found_gpu) {
        if (err) *err = "Failed to locate /sys/class/drm/card*/device/mem_info_{vram,gtt}_total";
        return Q4Status::SYSFS_PROBE_FAILED;
    }

    out->display_profile      = detect_display_profile();
    out->rlimit_memlock_bytes = io::UringPool::query_rlimit_memlock_bytes();
    out->memlock_mode         = (out->rlimit_memlock_bytes >= 12ULL * 1024ULL * 1024ULL * 1024ULL)
                                    ? io::MemlockMode::FULL_SLICES
                                    : io::MemlockMode::STOCK_8MIB;
    out->meminfo              = sample_meminfo();

    if (!storage_check_path.empty()) {
        out->nocow_checked = true;
        const Q4Status nst = check_path_nocow(storage_check_path, allow_cow_dev, err);
        out->nocow_ok = is_ok(nst);
        if (!is_ok(nst)) {
            return nst;
        }
    }

    return Q4Status::OK;
}

} // namespace qwen4::runtime
