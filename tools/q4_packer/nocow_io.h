#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace qwen4::packer {

constexpr size_t kPage4K            = 4096;
constexpr size_t kStreamFlushBytes  = 64ULL * 1024ULL * 1024ULL;  // 64 MiB

inline uint64_t align_up_4k(uint64_t v) noexcept {
    return (v + 4095ULL) & ~4095ULL;
}

inline uint64_t align_up_64k(uint64_t v) noexcept {
    return (v + 65535ULL) & ~65535ULL;
}

struct MemorySnapshot {
    uint64_t vm_hwm_kib     = 0;
    uint64_t vm_rss_kib     = 0;
    uint64_t vm_swap_kib    = 0;
    int64_t  swap_free_kib  = -1;
    int64_t  cached_kib     = -1;
};

MemorySnapshot sample_memory_snapshot() noexcept;

// Checks whether FS_NOCOW_FL is currently set on an open file descriptor.
// Returns true if ioctl succeeded and FS_NOCOW_FL is set; sets *ioctl_supported=false
// if the filesystem does not support FS_IOC_GETFLAGS (e.g. tmpfs).
bool check_fd_nocow(int fd, bool* ioctl_supported = nullptr, std::string* err = nullptr);

// Streaming writer enforcing FS_NOCOW_FL before byte 0 and periodic fadvise DONTNEED.
class NoCowFileWriter {
public:
    NoCowFileWriter() noexcept = default;
    ~NoCowFileWriter();

    NoCowFileWriter(const NoCowFileWriter&) = delete;
    NoCowFileWriter& operator=(const NoCowFileWriter&) = delete;

    // Creates an empty file (unlinking existing if overwrite==true), sets FS_NOCOW_FL
    // BEFORE writing byte 0, and verifies FS_NOCOW_FL. Hard-fails if FS_NOCOW_FL
    // cannot be set unless allow_cow_dev==true.
    bool open_empty(const std::string& path,
                    bool allow_cow_dev,
                    bool overwrite,
                    std::string* err);

    bool write_all(const void* data, size_t len, std::string* err);
    bool write_zeros(size_t len, std::string* err);
    bool pad_to_4k(std::string* err);
    bool pwrite_all(uint64_t offset, const void* data, size_t len, std::string* err);
    bool flush_and_evict_cache(std::string* err);
    bool close(std::string* err);

    int      fd() const noexcept { return fd_; }
    uint64_t offset() const noexcept { return offset_; }
    bool     nocow_verified() const noexcept { return nocow_verified_; }

private:
    int      fd_              = -1;
    uint64_t offset_          = 0;
    uint64_t last_flush_off_  = 0;
    bool     nocow_verified_  = false;
};

// 4 KiB-aligned O_DIRECT reader for bit-exact storage verification.
class DirectFileReader {
public:
    DirectFileReader() noexcept = default;
    ~DirectFileReader();

    DirectFileReader(const DirectFileReader&) = delete;
    DirectFileReader& operator=(const DirectFileReader&) = delete;

    bool open(const std::string& path, std::string* err);
    void close() noexcept;

    // Reads exactly `len` bytes starting at `offset` via pread(O_DIRECT).
    // `offset`, `len`, and `aligned_buf` MUST be 4 KiB aligned.
    bool pread_aligned(uint64_t offset, void* aligned_buf, size_t len, std::string* err) const;

    // Reads arbitrary `len` bytes at 4 KiB-aligned `offset` into `dst` (handles tail < 4 KiB
    // via an internal 4 KiB-aligned bounce buffer).
    bool pread_exact(uint64_t offset, void* dst, size_t len, std::string* err) const;

    int      fd() const noexcept { return fd_; }
    uint64_t file_size() const noexcept { return file_size_; }

private:
    int      fd_        = -1;
    uint64_t file_size_ = 0;
};

// RAII 4 KiB-aligned buffer for O_DIRECT I/O.
class AlignedBuffer {
public:
    AlignedBuffer() noexcept = default;
    ~AlignedBuffer();

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    bool allocate(size_t bytes, size_t alignment = kPage4K);
    void reset() noexcept;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }

private:
    uint8_t* ptr_  = nullptr;
    size_t   size_ = 0;
};

}  // namespace qwen4::packer
