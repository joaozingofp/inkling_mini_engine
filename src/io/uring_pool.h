#pragma once

#include <liburing.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"

namespace qwen4::io {

inline constexpr uint64_t kUringSliceMaxBytes   = 1ULL << 30;            // 1 GiB max iovec (#27)
inline constexpr uint32_t kSlots4p5Per1GiBSlice = 605u;                  // floor(1 GiB / 1,773,568)
inline constexpr uint32_t kSlots3p5Per1GiBSlice = 775u;                  // floor(1 GiB / 1,384,448)
inline constexpr size_t   kEngramRingBufBytes   = 64u * kPageAlignBytes; // 256 KiB (QD <= 64)
inline constexpr size_t   kStockBulkStageBytes  = 2ULL * 1024ULL * 1024ULL; // 2 MiB (3x = 6 MiB)
inline constexpr size_t   kCfgBulkStageBytes    = 8ULL * 1024ULL * 1024ULL; // 8 MiB (3x = 24 MiB)
inline constexpr uint32_t kBulkBounceStages     = 3u;

static_assert(kUringSliceMaxBytes / kSlot4p5Bytes == kSlots4p5Per1GiBSlice);
static_assert(kUringSliceMaxBytes / kSlot3p5Bytes == kSlots3p5Per1GiBSlice);

enum class MemlockMode : uint8_t {
    STOCK_8MIB = 0, // RLIMIT_MEMLOCK < 12 GiB: 256 KiB engram + 3x2 MiB bulk READ_FIXED, non-mlock THP fallback
    FULL_SLICES = 1 // RLIMIT_MEMLOCK >= 12 GiB (or unlimited): full 1 GiB iovecs + 3x8 MiB bulk READ_FIXED
};

struct UringPoolConfig {
    uint32_t num_slices = 1u;
    size_t   slice_bytes = 64ULL * 1024ULL * 1024ULL; // <= 1 GiB each
    Q4ExpertFormatId slot_format = Q4ExpertFormatId::Q3_SYM_E4M3;
    bool     prefer_hugetlb = true;
    bool     init_rings = true;
};

struct UringPoolSlice {
    void*  base = nullptr;
    size_t bytes = 0;
    bool   is_hugetlb = false; // true = mmap(MAP_HUGETLB), false = posix_memalign(2 MiB)+MADV_HUGEPAGE
    uint32_t capacity_slots = 0;
};

// 1 GiB-sliced MAP_HUGETLB (with non-mlock THP fallback) + dual SQPOLL=off io_uring rings.
// Auto-scales IORING_OP_READ_FIXED registration to RLIMIT_MEMLOCK (0 -ENOMEM/-EFAULT under stock 8 MiB).
class UringPool {
public:
    UringPool() noexcept = default;
    ~UringPool();

    UringPool(const UringPool&) = delete;
    UringPool& operator=(const UringPool&) = delete;

    Q4Status init(const UringPoolConfig& cfg, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    MemlockMode memlock_mode() const noexcept { return memlock_mode_; }
    uint64_t rlimit_memlock_bytes() const noexcept { return rlimit_memlock_bytes_; }
    uint32_t num_slices() const noexcept { return static_cast<uint32_t>(slices_.size()); }
    uint32_t total_slot_capacity() const noexcept { return total_slots_; }
    uint32_t slots_per_full_slice() const noexcept {
        return (slot_format_ == Q4ExpertFormatId::NVFP4_4_5BPW) ? kSlots4p5Per1GiBSlice : kSlots3p5Per1GiBSlice;
    }

    // O(1) slot pointer resolution across 1 GiB slices (returns nullptr if out of bounds).
    void* slot_ptr(uint32_t global_slot_idx) const noexcept;
    const UringPoolSlice& slice(uint32_t idx) const noexcept { return slices_[idx]; }

    // Dual io_uring rings (SQPOLL=off, SINGLE_ISSUER | DEFER_TASKRUN per DEAD_ENDS #27).
    bool rings_initialized() const noexcept { return rings_ready_; }
    bool sqpoll_enabled() const noexcept { return false; } // Hard law (#27)
    size_t bulk_stage_bytes() const noexcept { return bulk_stage_bytes_; }
    void* bulk_stage_ptr(uint32_t stage_idx) const noexcept;
    void* engram_buf_ptr() const noexcept { return engram_buf_; }

    // Synchronous READ_FIXED helper on ring_bulk into bulk bounce stage `stage_idx` (0..2).
    // `file_offset` and `len` must be 4 KiB-aligned, `len <= bulk_stage_bytes()`.
    Q4Status read_fixed_bulk(int fd,
                             uint64_t file_offset,
                             size_t len,
                             uint32_t stage_idx,
                             std::string* err = nullptr);

    // Synchronous batched 4 KiB READ_FIXED helper on ring_engram (count <= 64).
    Q4Status read_fixed_engram_pages(int fd,
                                     const uint64_t* page_file_offsets,
                                     uint32_t count,
                                     std::string* err = nullptr);

    // M1E Slice 2: Non-blocking async READ_FIXED submit & poll on ring_engram (DEFER_TASKRUN-safe).
    Q4Status submit_engram_pages_async(int fd,
                                       const uint64_t* page_file_offsets,
                                       uint32_t count,
                                       std::string* err = nullptr);
    Q4Status poll_engram_pages_async(uint32_t expected_count,
                                     uint32_t* io_completed,
                                     bool* out_all_done,
                                     std::string* err = nullptr);

    // Helper: detect RLIMIT_MEMLOCK soft limit in bytes (UINT64_MAX for RLIM_INFINITY).
    static uint64_t query_rlimit_memlock_bytes() noexcept;

private:
    bool initialized_ = false;
    bool rings_ready_ = false;
    MemlockMode memlock_mode_ = MemlockMode::STOCK_8MIB;
    uint64_t rlimit_memlock_bytes_ = 0;
    Q4ExpertFormatId slot_format_ = Q4ExpertFormatId::Q3_SYM_E4M3;
    uint32_t slot_bytes_ = kSlot3p5Bytes;
    uint32_t total_slots_ = 0;

    std::vector<UringPoolSlice> slices_;

    io_uring ring_engram_{};
    io_uring ring_bulk_{};
    bool ring_engram_open_ = false;
    bool ring_bulk_open_ = false;
    bool ring_engram_registered_ = false;
    bool ring_bulk_registered_ = false;

    void*  engram_buf_ = nullptr;
    void*  bulk_buf_ = nullptr;
    size_t bulk_stage_bytes_ = kStockBulkStageBytes;
    size_t bulk_total_bytes_ = kBulkBounceStages * kStockBulkStageBytes;
};

} // namespace qwen4::io
