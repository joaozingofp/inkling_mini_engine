#include "uring_pool.h"

#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/uio.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace qwen4::io {

namespace {

constexpr size_t kHugePage2MiB = 2ULL * 1024ULL * 1024ULL;
constexpr uint64_t kFullMemlockThreshold = 12ULL * 1024ULL * 1024ULL * 1024ULL; // 12 GiB

bool allocate_slice_mem(size_t bytes, bool prefer_hugetlb, UringPoolSlice* out) noexcept {
    const size_t aligned_bytes = static_cast<size_t>(align_up(bytes, kHugePage2MiB));
    if (prefer_hugetlb) {
        void* p = mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (p != MAP_FAILED) {
            out->base = p;
            out->bytes = aligned_bytes;
            out->is_hugetlb = true;
            return true;
        }
    }
    // Non-mlock posix_memalign(2 MiB) + MADV_HUGEPAGE fallback (NEVER mlock under stock ulimit -l!)
    void* p = nullptr;
    if (posix_memalign(&p, kHugePage2MiB, aligned_bytes) != 0 || p == nullptr) {
        return false;
    }
    (void)madvise(p, aligned_bytes, MADV_HUGEPAGE);
    out->base = p;
    out->bytes = aligned_bytes;
    out->is_hugetlb = false;
    return true;
}

void free_slice_mem(UringPoolSlice& s) noexcept {
    if (!s.base) return;
    if (s.is_hugetlb) {
        munmap(s.base, s.bytes);
    } else {
        std::free(s.base);
    }
    s.base = nullptr;
    s.bytes = 0;
    s.capacity_slots = 0;
}

} // namespace

uint64_t UringPool::query_rlimit_memlock_bytes() noexcept {
    struct rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        return 8ULL * 1024ULL * 1024ULL;
    }
    if (rl.rlim_cur == RLIM_INFINITY) {
        return UINT64_MAX;
    }
    return static_cast<uint64_t>(rl.rlim_cur);
}

UringPool::~UringPool() {
    shutdown();
}

void UringPool::shutdown() noexcept {
    if (ring_engram_registered_) {
        io_uring_unregister_buffers(&ring_engram_);
        ring_engram_registered_ = false;
    }
    if (ring_engram_open_) {
        io_uring_queue_exit(&ring_engram_);
        ring_engram_open_ = false;
    }
    if (ring_bulk_registered_) {
        io_uring_unregister_buffers(&ring_bulk_);
        ring_bulk_registered_ = false;
    }
    if (ring_bulk_open_) {
        io_uring_queue_exit(&ring_bulk_);
        ring_bulk_open_ = false;
    }
    if (engram_buf_) {
        std::free(engram_buf_);
        engram_buf_ = nullptr;
    }
    if (bulk_buf_) {
        std::free(bulk_buf_);
        bulk_buf_ = nullptr;
    }
    for (auto& s : slices_) {
        free_slice_mem(s);
    }
    slices_.clear();
    total_slots_ = 0;
    rings_ready_ = false;
    initialized_ = false;
}

Q4Status UringPool::init(const UringPoolConfig& cfg, std::string* err) {
    shutdown();

    if (cfg.slice_bytes == 0 || cfg.slice_bytes > kUringSliceMaxBytes) {
        if (err) *err = "UringPool slice_bytes must be in (0, 1 GiB] (DEAD_ENDS #27)";
        return Q4Status::INVALID_ARGUMENT;
    }

    rlimit_memlock_bytes_ = query_rlimit_memlock_bytes();
    memlock_mode_ = (rlimit_memlock_bytes_ >= kFullMemlockThreshold)
                        ? MemlockMode::FULL_SLICES
                        : MemlockMode::STOCK_8MIB;

    slot_format_ = cfg.slot_format;
    slot_bytes_ = (slot_format_ == Q4ExpertFormatId::NVFP4_4_5BPW) ? kSlot4p5Bytes : kSlot3p5Bytes;

    slices_.reserve(cfg.num_slices);
    total_slots_ = 0;
    for (uint32_t i = 0; i < cfg.num_slices; ++i) {
        UringPoolSlice s{};
        if (!allocate_slice_mem(cfg.slice_bytes, cfg.prefer_hugetlb, &s)) {
            if (err) *err = "Failed to allocate UringPool slice";
            shutdown();
            return Q4Status::OUT_OF_MEMORY;
        }
        s.capacity_slots = static_cast<uint32_t>(s.bytes / slot_bytes_);
        total_slots_ += s.capacity_slots;
        slices_.push_back(s);
    }

    if (cfg.init_rings) {
        // Select bulk bounce stage size respecting RLIMIT_MEMLOCK
        // Stock 8,192 KiB: 256 KiB engram + 3x2 MiB (6,144 KiB) bulk = 6,400 KiB < 8,192 KiB
        // Configured (>= 12 GiB): 256 KiB engram + 3x8 MiB (24 MiB) bulk
        bulk_stage_bytes_ = (memlock_mode_ == MemlockMode::FULL_SLICES)
                                ? kCfgBulkStageBytes
                                : kStockBulkStageBytes;
        bulk_total_bytes_ = kBulkBounceStages * bulk_stage_bytes_;

        if (posix_memalign(&engram_buf_, kPageAlignBytes, kEngramRingBufBytes) != 0 || !engram_buf_) {
            if (err) *err = "Failed to allocate 256 KiB ring_engram buffer";
            shutdown();
            return Q4Status::OUT_OF_MEMORY;
        }
        std::memset(engram_buf_, 0, kEngramRingBufBytes);

        if (posix_memalign(&bulk_buf_, kPageAlignBytes, bulk_total_bytes_) != 0 || !bulk_buf_) {
            if (err) *err = "Failed to allocate ring_bulk bounce buffer";
            shutdown();
            return Q4Status::OUT_OF_MEMORY;
        }
        std::memset(bulk_buf_, 0, bulk_total_bytes_);

        // Strictly SQPOLL=off (DEAD_ENDS #27): SINGLE_ISSUER | DEFER_TASKRUN
        io_uring_params ep{};
        ep.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        int ret = io_uring_queue_init_params(128, &ring_engram_, &ep);
        if (ret < 0) {
            if (err) *err = std::string("io_uring_queue_init_params(engram) failed: ") + std::strerror(-ret);
            shutdown();
            return Q4Status::IO_URING_INIT_FAILED;
        }
        ring_engram_open_ = true;

        iovec e_iov{engram_buf_, kEngramRingBufBytes};
        ret = io_uring_register_buffers(&ring_engram_, &e_iov, 1);
        if (ret != 0) {
            if (err) *err = std::string("io_uring_register_buffers(engram 256 KiB) failed: ") + std::strerror(-ret);
            shutdown();
            return Q4Status::IO_URING_REGISTER_FAILED;
        }
        ring_engram_registered_ = true;

        io_uring_params bp{};
        bp.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        ret = io_uring_queue_init_params(64, &ring_bulk_, &bp);
        if (ret < 0) {
            if (err) *err = std::string("io_uring_queue_init_params(bulk) failed: ") + std::strerror(-ret);
            shutdown();
            return Q4Status::IO_URING_INIT_FAILED;
        }
        ring_bulk_open_ = true;

        std::vector<iovec> bulk_iovs;
        bulk_iovs.reserve(kBulkBounceStages + (memlock_mode_ == MemlockMode::FULL_SLICES ? slices_.size() : 0u));
        for (uint32_t s = 0; s < kBulkBounceStages; ++s) {
            bulk_iovs.push_back(iovec{
                static_cast<uint8_t*>(bulk_buf_) + static_cast<size_t>(s) * bulk_stage_bytes_,
                bulk_stage_bytes_
            });
        }
        if (memlock_mode_ == MemlockMode::FULL_SLICES) {
            for (const auto& sl : slices_) {
                bulk_iovs.push_back(iovec{sl.base, sl.bytes});
            }
        }
        ret = io_uring_register_buffers(&ring_bulk_, bulk_iovs.data(), static_cast<unsigned>(bulk_iovs.size()));
        if (ret != 0) {
            if (err) *err = std::string("io_uring_register_buffers(bulk) failed: ") + std::strerror(-ret);
            shutdown();
            return Q4Status::IO_URING_REGISTER_FAILED;
        }
        ring_bulk_registered_ = true;
        rings_ready_ = true;
    }

    initialized_ = true;
    return Q4Status::OK;
}

void* UringPool::slot_ptr(uint32_t global_slot_idx) const noexcept {
    uint32_t rem = global_slot_idx;
    for (const auto& s : slices_) {
        if (rem < s.capacity_slots) {
            return static_cast<uint8_t*>(s.base) + static_cast<size_t>(rem) * slot_bytes_;
        }
        rem -= s.capacity_slots;
    }
    return nullptr;
}

void* UringPool::bulk_stage_ptr(uint32_t stage_idx) const noexcept {
    if (!bulk_buf_ || stage_idx >= kBulkBounceStages) {
        return nullptr;
    }
    return static_cast<uint8_t*>(bulk_buf_) + static_cast<size_t>(stage_idx) * bulk_stage_bytes_;
}

Q4Status UringPool::read_fixed_bulk(int fd,
                                    uint64_t file_offset,
                                    size_t len,
                                    uint32_t stage_idx,
                                    std::string* err) {
    if (!rings_ready_ || fd < 0 || stage_idx >= kBulkBounceStages || len == 0 || len > bulk_stage_bytes_) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (!is_aligned(file_offset, kPageAlignBytes) || !is_aligned(len, kPageAlignBytes)) {
        return Q4Status::ALIGNMENT_VIOLATION;
    }
    void* dst = bulk_stage_ptr(stage_idx);
    io_uring_sqe* sqe = io_uring_get_sqe(&ring_bulk_);
    if (!sqe) {
        if (err) *err = "io_uring_get_sqe(bulk) returned nullptr";
        return Q4Status::IO_URING_SUBMIT_FAILED;
    }
    io_uring_prep_read_fixed(sqe, fd, dst, static_cast<unsigned>(len), file_offset, static_cast<int>(stage_idx));
    const int sub = io_uring_submit_and_wait(&ring_bulk_, 1);
    if (sub < 0) {
        if (err) *err = std::string("io_uring_submit_and_wait(bulk) failed: ") + std::strerror(-sub);
        return Q4Status::IO_URING_SUBMIT_FAILED;
    }
    io_uring_cqe* cqe = nullptr;
    const int wr = io_uring_wait_cqe(&ring_bulk_, &cqe);
    if (wr < 0 || !cqe) {
        if (err) *err = "io_uring_wait_cqe(bulk) failed";
        return Q4Status::IO_READ_FAILED;
    }
    const int res = cqe->res;
    io_uring_cqe_seen(&ring_bulk_, cqe);
    if (res != static_cast<int>(len)) {
        if (err) *err = "READ_FIXED(bulk) short read or error: " + std::to_string(res);
        return Q4Status::IO_READ_FAILED;
    }
    return Q4Status::OK;
}

Q4Status UringPool::read_fixed_engram_pages(int fd,
                                            const uint64_t* page_file_offsets,
                                            uint32_t count,
                                            std::string* err) {
    if (!rings_ready_ || fd < 0 || count > 64u) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return Q4Status::OK;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!is_aligned(page_file_offsets[i], kPageAlignBytes)) {
            return Q4Status::ALIGNMENT_VIOLATION;
        }
        io_uring_sqe* sqe = io_uring_get_sqe(&ring_engram_);
        if (!sqe) {
            if (err) *err = "io_uring_get_sqe(engram) returned nullptr";
            return Q4Status::IO_URING_SUBMIT_FAILED;
        }
        void* dst = static_cast<uint8_t*>(engram_buf_) + static_cast<size_t>(i) * kPageAlignBytes;
        io_uring_prep_read_fixed(sqe, fd, dst, kPageAlignBytes, page_file_offsets[i], 0);
    }
    const int sub = io_uring_submit_and_wait(&ring_engram_, count);
    if (sub < 0) {
        if (err) *err = std::string("io_uring_submit_and_wait(engram) failed: ") + std::strerror(-sub);
        return Q4Status::IO_URING_SUBMIT_FAILED;
    }
    for (uint32_t i = 0; i < count; ++i) {
        io_uring_cqe* cqe = nullptr;
        const int wr = io_uring_wait_cqe(&ring_engram_, &cqe);
        if (wr < 0 || !cqe) {
            if (err) *err = "io_uring_wait_cqe(engram) failed";
            return Q4Status::IO_READ_FAILED;
        }
        const int res = cqe->res;
        io_uring_cqe_seen(&ring_engram_, cqe);
        if (res != static_cast<int>(kPageAlignBytes)) {
            if (err) *err = "READ_FIXED(engram) CQE error: " + std::to_string(res);
            return Q4Status::IO_READ_FAILED;
        }
    }
    return Q4Status::OK;
}

Q4Status UringPool::submit_engram_pages_async(int fd,
                                              const uint64_t* page_file_offsets,
                                              uint32_t count,
                                              std::string* err) {
    if (!rings_ready_ || fd < 0 || count > 64u) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return Q4Status::OK;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!is_aligned(page_file_offsets[i], kPageAlignBytes)) {
            return Q4Status::ALIGNMENT_VIOLATION;
        }
        io_uring_sqe* sqe = io_uring_get_sqe(&ring_engram_);
        if (!sqe) {
            if (err) *err = "io_uring_get_sqe(engram async) returned nullptr";
            return Q4Status::IO_URING_SUBMIT_FAILED;
        }
        void* dst = static_cast<uint8_t*>(engram_buf_) + static_cast<size_t>(i) * kPageAlignBytes;
        io_uring_prep_read_fixed(sqe, fd, dst, kPageAlignBytes, page_file_offsets[i], 0);
    }
    const int sub = io_uring_submit(&ring_engram_);
    if (sub < 0) {
        if (err) *err = std::string("io_uring_submit(engram async) failed: ") + std::strerror(-sub);
        return Q4Status::IO_URING_SUBMIT_FAILED;
    }
    return Q4Status::OK;
}

Q4Status UringPool::poll_engram_pages_async(uint32_t expected_count,
                                            uint32_t* io_completed,
                                            bool* out_all_done,
                                            std::string* err) {
    if (!rings_ready_ || io_completed == nullptr || out_all_done == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (*io_completed >= expected_count) {
        *out_all_done = true;
        return Q4Status::OK;
    }

    // Under IORING_SETUP_DEFER_TASKRUN, flush pending kernel task_work without blocking
    // when no CQEs are visible yet.
    if (io_uring_cq_ready(&ring_engram_) == 0u) {
        const int gr = io_uring_get_events(&ring_engram_);
        if (gr < 0 && gr != -EAGAIN && gr != -EINTR) {
            if (err) *err = std::string("io_uring_get_events(engram async) failed: ") + std::strerror(-gr);
            return Q4Status::IO_READ_FAILED;
        }
    }

    Q4Status status = Q4Status::OK;
    io_uring_cqe* cqe = nullptr;
    while (*io_completed < expected_count && io_uring_peek_cqe(&ring_engram_, &cqe) == 0 && cqe != nullptr) {
        const int res = cqe->res;
        io_uring_cqe_seen(&ring_engram_, cqe);
        ++(*io_completed);
        if (res != static_cast<int>(kPageAlignBytes) && is_ok(status)) {
            if (err) *err = "READ_FIXED(engram async) short read or error: " + std::to_string(res);
            status = Q4Status::IO_READ_FAILED;
        }
    }

    *out_all_done = (*io_completed >= expected_count);
    return status;
}

} // namespace qwen4::io
