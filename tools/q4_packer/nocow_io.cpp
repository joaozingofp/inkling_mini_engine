#include "nocow_io.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace qwen4::packer {

namespace {

std::string errno_str(const char* prefix, int errnum) {
    std::ostringstream oss;
    oss << prefix << ": " << std::strerror(errnum) << " (errno=" << errnum << ")";
    return oss.str();
}

}  // namespace

MemorySnapshot sample_memory_snapshot() noexcept {
    MemorySnapshot snap{};
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmHWM:", 0) == 0) {
                std::istringstream iss(line.substr(6));
                iss >> snap.vm_hwm_kib;
            } else if (line.rfind("VmRSS:", 0) == 0) {
                std::istringstream iss(line.substr(6));
                iss >> snap.vm_rss_kib;
            } else if (line.rfind("VmSwap:", 0) == 0) {
                std::istringstream iss(line.substr(7));
                iss >> snap.vm_swap_kib;
            }
        }
    }
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        int64_t val = 0;
        std::string unit;
        while (f >> key >> val >> unit) {
            if (key == "SwapFree:") {
                snap.swap_free_kib = val;
            } else if (key == "Cached:") {
                snap.cached_kib = val;
            }
        }
    }
    return snap;
}

bool check_fd_nocow(int fd, bool* ioctl_supported, std::string* err) {
    int flags = 0;
    if (ioctl(fd, FS_IOC_GETFLAGS, &flags) != 0) {
        int e = errno;
        if (ioctl_supported) {
            *ioctl_supported = (e != ENOTTY && e != EOPNOTSUPP && e != EINVAL);
        }
        if (err) *err = errno_str("FS_IOC_GETFLAGS failed", e);
        return false;
    }
    if (ioctl_supported) *ioctl_supported = true;
    return (flags & FS_NOCOW_FL) != 0;
}

NoCowFileWriter::~NoCowFileWriter() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool NoCowFileWriter::open_empty(const std::string& path,
                                 bool allow_cow_dev,
                                 bool overwrite,
                                 std::string* err) {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    offset_ = 0;
    last_flush_off_ = 0;
    nocow_verified_ = false;

    if (overwrite) {
        if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
            if (err) *err = errno_str("unlink existing output failed", errno);
            return false;
        }
    }

    // Create strictly empty file before setting FS_NOCOW_FL (Btrfs requirement).
    fd_ = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0644);
    if (fd_ < 0) {
        if (err) *err = errno_str("open(O_CREAT|O_EXCL|O_RDWR) failed", errno);
        return false;
    }

    // Verify file size == 0 before FS_NOCOW_FL.
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size != 0) {
        if (err) *err = "Output file is not empty before FS_NOCOW_FL ioctl";
        ::close(fd_);
        fd_ = -1;
        return false;
    }

    int flags = 0;
    bool set_ok = false;
    std::string ioctl_err;
    if (ioctl(fd_, FS_IOC_GETFLAGS, &flags) == 0) {
        int new_flags = flags | FS_NOCOW_FL;
        if (ioctl(fd_, FS_IOC_SETFLAGS, &new_flags) == 0) {
            int verify_flags = 0;
            if (ioctl(fd_, FS_IOC_GETFLAGS, &verify_flags) == 0 &&
                (verify_flags & FS_NOCOW_FL) != 0) {
                set_ok = true;
            } else {
                ioctl_err = "FS_NOCOW_FL did not stick after FS_IOC_SETFLAGS";
            }
        } else {
            ioctl_err = errno_str("FS_IOC_SETFLAGS(FS_NOCOW_FL) failed", errno);
        }
    } else {
        ioctl_err = errno_str("FS_IOC_GETFLAGS failed", errno);
    }

    nocow_verified_ = set_ok;
    if (!set_ok && !allow_cow_dev) {
        if (err) {
            *err = ioctl_err + " (pass --allow-cow-dev to override on non-Btrfs/COW filesystems)";
        }
        ::close(fd_);
        fd_ = -1;
        ::unlink(path.c_str());
        return false;
    }
    return true;
}

bool NoCowFileWriter::write_all(const void* data, size_t len, std::string* err) {
    if (fd_ < 0) {
        if (err) *err = "NoCowFileWriter: file not open";
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    size_t remaining = len;
    while (remaining > 0) {
        ssize_t n = ::pwrite(fd_, p, remaining, static_cast<off_t>(offset_));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = errno_str("pwrite failed", errno);
            return false;
        }
        p += n;
        offset_ += static_cast<uint64_t>(n);
        remaining -= static_cast<size_t>(n);
    }

    if (offset_ - last_flush_off_ >= kStreamFlushBytes) {
        if (!flush_and_evict_cache(err)) return false;
    }
    return true;
}

bool NoCowFileWriter::write_zeros(size_t len, std::string* err) {
    alignas(64) static const uint8_t kZeroBuf[65536] = {};
    while (len > 0) {
        size_t chunk = std::min(len, sizeof(kZeroBuf));
        if (!write_all(kZeroBuf, chunk, err)) return false;
        len -= chunk;
    }
    return true;
}

bool NoCowFileWriter::pad_to_4k(std::string* err) {
    uint64_t aligned = align_up_4k(offset_);
    if (aligned > offset_) {
        return write_zeros(static_cast<size_t>(aligned - offset_), err);
    }
    return true;
}

bool NoCowFileWriter::pwrite_all(uint64_t offset, const void* data, size_t len, std::string* err) {
    if (fd_ < 0) {
        if (err) *err = "NoCowFileWriter: file not open";
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    size_t remaining = len;
    uint64_t cur = offset;
    while (remaining > 0) {
        ssize_t n = ::pwrite(fd_, p, remaining, static_cast<off_t>(cur));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = errno_str("pwrite_all failed", errno);
            return false;
        }
        p += n;
        cur += static_cast<uint64_t>(n);
        remaining -= static_cast<size_t>(n);
    }
    if (cur > offset_) {
        offset_ = cur;
    }
    return true;
}

bool NoCowFileWriter::flush_and_evict_cache(std::string* err) {
    if (fd_ < 0) return true;
    uint64_t span = offset_ - last_flush_off_;
    if (span == 0) return true;

    // Initiate writeback and drop clean page cache so RSS/Cached stays flat (#26).
    (void)::sync_file_range(fd_,
                            static_cast<off64_t>(last_flush_off_),
                            static_cast<off64_t>(span),
                            SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
    int rc = ::posix_fadvise(fd_, 0, static_cast<off_t>(offset_), POSIX_FADV_DONTNEED);
    if (rc != 0) {
        if (err) *err = errno_str("posix_fadvise(POSIX_FADV_DONTNEED) failed", rc);
        return false;
    }
    last_flush_off_ = offset_;
    return true;
}

bool NoCowFileWriter::close(std::string* err) {
    if (fd_ < 0) return true;
    if (::fsync(fd_) != 0) {
        if (err) *err = errno_str("fsync failed", errno);
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    int rc = ::close(fd_);
    fd_ = -1;
    if (rc != 0) {
        if (err) *err = errno_str("close failed", errno);
        return false;
    }
    return true;
}

DirectFileReader::~DirectFileReader() {
    close();
}

bool DirectFileReader::open(const std::string& path, std::string* err) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) {
        if (err) *err = errno_str("open(O_RDONLY|O_DIRECT) failed", errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        if (err) *err = errno_str("fstat failed", errno);
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    return true;
}

void DirectFileReader::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
}

bool DirectFileReader::pread_aligned(uint64_t offset,
                                     void* aligned_buf,
                                     size_t len,
                                     std::string* err) const {
    if (fd_ < 0) {
        if (err) *err = "DirectFileReader: file not open";
        return false;
    }
    if ((offset & (kPage4K - 1)) != 0 ||
        (len & (kPage4K - 1)) != 0 ||
        (reinterpret_cast<uintptr_t>(aligned_buf) & (kPage4K - 1)) != 0) {
        if (err) *err = "DirectFileReader::pread_aligned requires 4 KiB alignment";
        return false;
    }

    auto* p = static_cast<uint8_t*>(aligned_buf);
    size_t remaining = len;
    uint64_t cur = offset;
    while (remaining > 0) {
        ssize_t n = ::pread(fd_, p, remaining, static_cast<off_t>(cur));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = errno_str("pread(O_DIRECT) failed", errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "pread(O_DIRECT) unexpected EOF";
            return false;
        }
        p += n;
        cur += static_cast<uint64_t>(n);
        remaining -= static_cast<size_t>(n);
    }
    return true;
}

bool DirectFileReader::pread_exact(uint64_t offset,
                                   void* dst,
                                   size_t len,
                                   std::string* err) const {
    if (len == 0) return true;
    if (offset + len > file_size_) {
        if (err) *err = "DirectFileReader::pread_exact out of range";
        return false;
    }
    uint64_t aligned_off = offset & ~(static_cast<uint64_t>(kPage4K) - 1ULL);
    size_t prefix = static_cast<size_t>(offset - aligned_off);
    size_t total_aligned = static_cast<size_t>(align_up_4k(prefix + len));

    AlignedBuffer tmp;
    if (!tmp.allocate(total_aligned, kPage4K)) {
        if (err) *err = "AlignedBuffer allocation failed";
        return false;
    }
    if (!pread_aligned(aligned_off, tmp.data(), total_aligned, err)) {
        return false;
    }
    std::memcpy(dst, tmp.data() + prefix, len);
    return true;
}

AlignedBuffer::~AlignedBuffer() {
    reset();
}

bool AlignedBuffer::allocate(size_t bytes, size_t alignment) {
    reset();
    if (bytes == 0) return true;
    void* p = nullptr;
    if (::posix_memalign(&p, alignment, bytes) != 0 || p == nullptr) {
        return false;
    }
    ptr_ = static_cast<uint8_t*>(p);
    size_ = bytes;
    return true;
}

void AlignedBuffer::reset() noexcept {
    if (ptr_ != nullptr) {
        std::free(ptr_);
        ptr_ = nullptr;
    }
    size_ = 0;
}

}  // namespace qwen4::packer
