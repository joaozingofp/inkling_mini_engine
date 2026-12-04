// Build: g++ -O3 -std=c++20 -march=znver3 phase0/qwen4_engram_nvme_probe.cpp -luring -lpthread -o phase0/qwen4_engram_probe
// Smoke (same drive):    ./phase0/qwen4_engram_probe ./phase0_scratch_q4/engram.bin ./phase0_scratch_q4/experts.bin
// Full 12 GiB Engram:    ./phase0/qwen4_engram_probe ./phase0_scratch_q4/engram.bin ./phase0_scratch_q4/experts.bin --engram-gib 12
// Dual-NVMe split test:  ./phase0/qwen4_engram_probe /mnt/nvme0_nocow/engram.bin /mnt/nvme1_nocow/experts.bin

#include <liburing.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static constexpr size_t PAGE_4K         = 4096;
static constexpr size_t ENGRAM_QD       = 16;          // 8 bigram + 8 trigram hashes
static constexpr size_t Q4_EXPERT_BYTES = 1773568ULL;  // 0x1B1000 = 433 * 4 KiB (2048x512 NVFP4)
static constexpr size_t BG_RING_SLOTS   = 4;
static constexpr int    ENGRAM_TRIALS   = 400;

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static bool is_safe_file_path(const std::string& p) {
    return !p.empty() && p.rfind("/dev/", 0) != 0;
}

static void check_nocow(int fd, const std::string& path) {
    int flags = 0;
    if (ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0 && !(flags & FS_NOCOW_FL)) {
        std::cout << "[WARN] " << path << " does NOT have chattr +C (FS_NOCOW_FL) set.\n";
    }
}

static int open_or_init_direct(const std::string& path, size_t target_bytes) {
    int fd = open(path.c_str(), O_CREAT | O_RDWR | O_DIRECT, 0644);
    if (fd < 0) { std::perror(("open(O_DIRECT) " + path).c_str()); return -1; }
    check_nocow(fd, path);

    struct stat st{};
    if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= target_bytes) return fd;

    std::cout << "Initializing " << (target_bytes >> 20) << " MiB O_DIRECT scratch file: " << path << " ...\n";
    if (ftruncate(fd, static_cast<off_t>(target_bytes)) != 0) {
        std::perror("ftruncate"); close(fd); return -1;
    }
    constexpr size_t WBUF = 4ULL * 1024 * 1024;
    void* buf = std::aligned_alloc(PAGE_4K, WBUF);
    std::memset(buf, 0x5A, WBUF);
    for (size_t off = 0; off < target_bytes; off += WBUF) {
        size_t chunk = std::min(WBUF, target_bytes - off);
        if (pwrite(fd, buf, chunk, static_cast<off_t>(off)) != static_cast<ssize_t>(chunk)) {
            std::perror("pwrite(O_DIRECT)"); free(buf); close(fd); return -1;
        }
    }
    fsync(fd);
    free(buf);
    return fd;
}

static void* alloc_pinned_buf(size_t bytes, bool& used_hugetlb) {
    size_t aligned = (bytes + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    void* p = mmap(nullptr, aligned, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (p != MAP_FAILED) { used_hugetlb = true; return p; }
    used_hugetlb = false;
    p = std::aligned_alloc(PAGE_4K, bytes);
    if (p) std::memset(p, 0, bytes);
    return p;
}

static void free_pinned_buf(void* p, size_t bytes, bool used_hugetlb) {
    if (!p) return;
    if (used_hugetlb) {
        size_t aligned = (bytes + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
        munmap(p, aligned);
    } else {
        free(p);
    }
}

static void print_percentiles(const std::string& label, std::vector<double>& us) {
    std::sort(us.begin(), us.end());
    auto pct = [&](double p) { return us[std::min(us.size() - 1, static_cast<size_t>(p * us.size()))]; };
    std::printf("%-48s  p50 = %7.1f us | p95 = %7.1f us | p99 = %7.1f us\n",
                label.c_str(), pct(0.50), pct(0.95), pct(0.99));
}

static void init_ring(io_uring& ring, unsigned entries, void* buf, size_t bytes, bool& registered) {
    io_uring_params params{};
    params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    if (io_uring_queue_init_params(entries, &ring, &params) < 0) {
        std::perror("io_uring_queue_init_params"); std::exit(1);
    }
    iovec iov{buf, bytes};
    if (io_uring_register_buffers(&ring, &iov, 1) == 0) {
        registered = true;
    } else {
        registered = false;
        std::cout << "[INFO] io_uring_register_buffers skipped (raise ulimit -l for READ_FIXED); using prep_read.\n";
    }
}

static std::vector<double> run_engram_qd16(int fd, size_t file_bytes, uint64_t seed) {
    bool ht = false, reg = false;
    const size_t buf_bytes = ENGRAM_QD * PAGE_4K;
    void* buf = alloc_pinned_buf(buf_bytes, ht);
    io_uring ring{};
    init_ring(ring, 64, buf, buf_bytes, reg);

    size_t max_pages = file_bytes / PAGE_4K;
    std::vector<double> lat_us;
    lat_us.reserve(ENGRAM_TRIALS);

    for (int t = 0; t < ENGRAM_TRIALS; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ENGRAM_QD; ++i) {
            uint64_t off = (splitmix64(seed) % max_pages) * PAGE_4K;
            void* dst = static_cast<char*>(buf) + i * PAGE_4K;
            io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            if (reg) io_uring_prep_read_fixed(sqe, fd, dst, PAGE_4K, off, 0);
            else     io_uring_prep_read(sqe, fd, dst, PAGE_4K, off);
        }
        io_uring_submit_and_wait(&ring, ENGRAM_QD);
        for (size_t i = 0; i < ENGRAM_QD; ++i) {
            io_uring_cqe* cqe = nullptr;
            io_uring_wait_cqe(&ring, &cqe);
            if (cqe->res != static_cast<int>(PAGE_4K)) {
                std::cerr << "Engram read error: " << cqe->res << "\n";
            }
            io_uring_cqe_seen(&ring, cqe);
        }
        auto t1 = std::chrono::steady_clock::now();
        lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    if (reg) io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    free_pinned_buf(buf, buf_bytes, ht);
    return lat_us;
}

static std::vector<double> run_single_expert_bench(int fd, size_t file_bytes, uint64_t seed) {
    bool ht = false, reg = false;
    void* buf = alloc_pinned_buf(Q4_EXPERT_BYTES, ht);
    io_uring ring{};
    init_ring(ring, 16, buf, Q4_EXPERT_BYTES, reg);

    size_t max_slots = file_bytes / Q4_EXPERT_BYTES;
    std::vector<double> lat_us;
    for (int t = 0; t < 120; ++t) {
        uint64_t off = (splitmix64(seed) % max_slots) * Q4_EXPERT_BYTES;
        auto t0 = std::chrono::steady_clock::now();
        io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (reg) io_uring_prep_read_fixed(sqe, fd, buf, Q4_EXPERT_BYTES, off, 0);
        else     io_uring_prep_read(sqe, fd, buf, Q4_EXPERT_BYTES, off);
        io_uring_submit_and_wait(&ring, 1);
        io_uring_cqe* cqe = nullptr;
        io_uring_wait_cqe(&ring, &cqe);
        io_uring_cqe_seen(&ring, cqe);
        auto t1 = std::chrono::steady_clock::now();
        lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    if (reg) io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    free_pinned_buf(buf, Q4_EXPERT_BYTES, ht);
    return lat_us;
}

static void bg_expert_streamer(int fd, size_t file_bytes, size_t qd,
                               std::atomic<bool>& stop, std::atomic<bool>& ready) {
    bool ht = false, reg = false;
    size_t buf_bytes = qd * Q4_EXPERT_BYTES;
    void* buf = alloc_pinned_buf(buf_bytes, ht);
    io_uring ring{};
    init_ring(ring, 32, buf, buf_bytes, reg);

    size_t max_slots = file_bytes / Q4_EXPERT_BYTES;
    uint64_t seed = 0xDEADBEEFCAFE1234ULL;

    auto submit_one = [&](size_t slot) {
        uint64_t off = (splitmix64(seed) % max_slots) * Q4_EXPERT_BYTES;
        void* dst = static_cast<char*>(buf) + slot * Q4_EXPERT_BYTES;
        io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (reg) io_uring_prep_read_fixed(sqe, fd, dst, Q4_EXPERT_BYTES, off, 0);
        else     io_uring_prep_read(sqe, fd, dst, Q4_EXPERT_BYTES, off);
        io_uring_sqe_set_data64(sqe, slot);
    };

    for (size_t i = 0; i < qd; ++i) submit_one(i);
    io_uring_submit(&ring);
    ready.store(true, std::memory_order_release);

    size_t inflight = qd;
    while (inflight > 0) {
        io_uring_cqe* cqe = nullptr;
        io_uring_wait_cqe(&ring, &cqe);
        size_t slot = io_uring_cqe_get_data64(cqe);
        io_uring_cqe_seen(&ring, cqe);
        --inflight;
        if (!stop.load(std::memory_order_acquire)) {
            submit_one(slot);
            io_uring_submit(&ring);
            ++inflight;
        }
    }
    if (reg) io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    free_pinned_buf(buf, buf_bytes, ht);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <engram_file> <expert_file> [--engram-gib N] [--expert-gib N]\n";
        return 1;
    }
    std::string engram_path = argv[1];
    std::string expert_path = argv[2];
    if (!is_safe_file_path(engram_path) || !is_safe_file_path(expert_path)) {
        std::cerr << "SAFETY ABORT: Refusing /dev/ path.\n";
        return 1;
    }
    size_t engram_gib = 2, expert_gib = 1;
    for (int i = 3; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--engram-gib") engram_gib = std::stoull(argv[++i]);
        else if (std::string(argv[i]) == "--expert-gib") expert_gib = std::stoull(argv[++i]);
    }
    size_t engram_bytes = engram_gib * (1ULL << 30);
    size_t expert_bytes = expert_gib * (1ULL << 30);

    int fd_eng = open_or_init_direct(engram_path, engram_bytes);
    int fd_exp = open_or_init_direct(expert_path, expert_bytes);
    if (fd_eng < 0 || fd_exp < 0) return 1;

    std::cout << "\n=== Phase 0.8A: Qwen4-35B-A3B Layer-1 Engram (QD=16 x 4 KiB) & 1.691 MiB Expert NVMe Probe ===\n";
    auto exp_solo = run_single_expert_bench(fd_exp, expert_bytes, 0x1111ULL);
    print_percentiles("Single 1.691 MiB Qwen4 Expert Read (IDLE)", exp_solo);

    auto eng_idle = run_engram_qd16(fd_eng, engram_bytes, 0x2222ULL);
    print_percentiles("Engram QD=16 x 4 KiB Batch (IDLE)", eng_idle);

    for (size_t bg_qd : {2UL, 4UL}) {
        std::atomic<bool> stop{false}, ready{false};
        std::thread bg(bg_expert_streamer, fd_exp, expert_bytes, bg_qd, std::ref(stop), std::ref(ready));
        while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
        auto eng_cont = run_engram_qd16(fd_eng, engram_bytes, 0x3333ULL + bg_qd);
        stop.store(true, std::memory_order_release);
        bg.join();
        print_percentiles("Engram QD=16 || BG Experts (QD=" + std::to_string(bg_qd) + " x 1.691 MiB)", eng_cont);
    }

    close(fd_eng);
    close(fd_exp);
    return 0;
}
