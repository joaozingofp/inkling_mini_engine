#include "q4k_reader.h"

#include <fcntl.h>
#include <linux/fs.h>
#include <nmmintrin.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace qwen4::io {

namespace {

struct AlignedDeleter {
    void operator()(uint8_t* p) const noexcept { std::free(p); }
};

uint8_t* alloc_aligned_4k(size_t bytes) noexcept {
    void* p = nullptr;
    const size_t rounded = static_cast<size_t>(align_up(bytes, kPageAlignBytes));
    if (posix_memalign(&p, kPageAlignBytes, rounded == 0 ? kPageAlignBytes : rounded) != 0) {
        return nullptr;
    }
    return static_cast<uint8_t*>(p);
}

} // namespace

uint32_t crc32c_hw(const void* data, size_t len) noexcept {
    uint64_t crc = 0xFFFFFFFFULL;
    const auto* p = static_cast<const uint8_t*>(data);
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8u);
        crc = _mm_crc32_u64(crc, v);
        p += 8u;
        len -= 8u;
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    while (len >= 4u) {
        uint32_t v = 0;
        std::memcpy(&v, p, 4u);
        crc32 = _mm_crc32_u32(crc32, v);
        p += 4u;
        len -= 4u;
    }
    while (len > 0u) {
        crc32 = _mm_crc32_u8(crc32, *p++);
        --len;
    }
    return ~crc32;
}

Q4Status verify_fd_nocow(int fd, bool allow_cow_dev, std::string* err) {
    int flags = 0;
    if (ioctl(fd, FS_IOC_GETFLAGS, &flags) != 0) {
        if (allow_cow_dev) {
            return Q4Status::OK;
        }
        if (err) {
            *err = std::string("FS_IOC_GETFLAGS failed: ") + std::strerror(errno);
        }
        return Q4Status::BTRFS_COW_FORBIDDEN;
    }
    if ((flags & FS_NOCOW_FL) == 0) {
        if (allow_cow_dev) {
            return Q4Status::OK;
        }
        if (err) {
            *err = "FS_NOCOW_FL (chattr +C) is not set on target file";
        }
        return Q4Status::BTRFS_COW_FORBIDDEN;
    }
    return Q4Status::OK;
}

Q4kReader::~Q4kReader() {
    close();
}

void Q4kReader::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    std::memset(&header_, 0, sizeof(header_));
    slot_index_.clear();
    dense_manifest_.clear();
}

Q4Status Q4kReader::pread_direct_aligned(uint64_t offset, void* aligned_buf, size_t len, std::string* err) const {
    if (fd_ < 0) {
        if (err) *err = "Q4kReader not open";
        return Q4Status::IO_OPEN_FAILED;
    }
    if (!is_aligned(offset, kPageAlignBytes) ||
        !is_aligned(reinterpret_cast<uintptr_t>(aligned_buf), kPageAlignBytes) ||
        !is_aligned(len, kPageAlignBytes)) {
        if (err) *err = "O_DIRECT read requires 4 KiB-aligned offset, buffer, and length";
        return Q4Status::ALIGNMENT_VIOLATION;
    }
    if (offset + len > file_size_) {
        if (err) *err = "Read exceeds file size";
        return Q4Status::IO_ENOSPC_OR_TRUNCATED;
    }

    auto* dst = static_cast<uint8_t*>(aligned_buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd_, dst + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("pread(O_DIRECT) failed: ") + std::strerror(errno);
            return Q4Status::IO_READ_FAILED;
        }
        if (n == 0) {
            if (err) *err = "Unexpected EOF during O_DIRECT pread";
            return Q4Status::IO_ENOSPC_OR_TRUNCATED;
        }
        done += static_cast<size_t>(n);
    }
    return Q4Status::OK;
}

Q4Status Q4kReader::open(const std::string& path, bool allow_cow_dev, std::string* err) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) {
        if (err) *err = std::string("open(O_DIRECT) failed for ") + path + ": " + std::strerror(errno);
        return Q4Status::IO_OPEN_FAILED;
    }

    const Q4Status nocow_st = verify_fd_nocow(fd_, allow_cow_dev, err);
    if (!is_ok(nocow_st)) {
        close();
        return nocow_st;
    }

    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kQ4kHeaderSize)) {
        if (err) *err = "fstat failed or .q4k file smaller than 4096 B header";
        close();
        return Q4Status::IO_ENOSPC_OR_TRUNCATED;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);

    uint8_t* hdr_buf = alloc_aligned_4k(kQ4kHeaderSize);
    if (!hdr_buf) {
        close();
        return Q4Status::OUT_OF_MEMORY;
    }
    const Q4Status hdr_rd = pread_direct_aligned(0ULL, hdr_buf, kQ4kHeaderSize, err);
    if (!is_ok(hdr_rd)) {
        std::free(hdr_buf);
        close();
        return hdr_rd;
    }
    std::memcpy(&header_, hdr_buf, sizeof(Q4kFileHeader));
    std::free(hdr_buf);

    if (!has_valid_q4k_magic(header_)) {
        if (err) *err = "Invalid .q4k magic";
        close();
        return Q4Status::IO_MAGIC_MISMATCH;
    }
    if (header_.version_major != kQ4kVersionMajor || header_.version_minor != kQ4kVersionMinor) {
        if (err) *err = "Unsupported .q4k version (expected v1.2)";
        close();
        return Q4Status::IO_VERSION_MISMATCH;
    }
    if (header_.header_size != kQ4kHeaderSize) {
        if (err) *err = "Invalid .q4k header_size";
        close();
        return Q4Status::IO_VERSION_MISMATCH;
    }

    const uint32_t expected_crc = crc32c_hw(&header_, offsetof(Q4kFileHeader, header_crc32c));
    if (expected_crc != header_.header_crc32c) {
        if (err) *err = "Header CRC32C mismatch in .q4k";
        close();
        return Q4Status::IO_CRC_MISMATCH;
    }

    // Load Section 1: Q4kExpertSlotEntry[]
    if (header_.slot_index_bytes > 0ULL) {
        const size_t aligned_sz = static_cast<size_t>(align_up(header_.slot_index_bytes, kPageAlignBytes));
        uint8_t* buf = alloc_aligned_4k(aligned_sz);
        if (!buf) {
            close();
            return Q4Status::OUT_OF_MEMORY;
        }
        const Q4Status st_rd = pread_direct_aligned(header_.slot_index_offset, buf, aligned_sz, err);
        if (!is_ok(st_rd)) {
            std::free(buf);
            close();
            return st_rd;
        }
        const size_t count = static_cast<size_t>(header_.total_routed_experts);
        if (count * sizeof(Q4kExpertSlotEntry) > header_.slot_index_bytes) {
            std::free(buf);
            close();
            return Q4Status::IO_ENOSPC_OR_TRUNCATED;
        }
        slot_index_.resize(count);
        std::memcpy(slot_index_.data(), buf, count * sizeof(Q4kExpertSlotEntry));
        std::free(buf);

        for (size_t i = 0; i < count; ++i) {
            const Q4Error hq = validate_q4k_slot_entry(slot_index_[i], header_.num_layers);
            if (!is_ok(hq)) {
                if (err) *err = "HQ-1 validation failed on .q4k slot index entry";
                close();
                return to_q4_status(hq);
            }
        }
    }

    // Load Section 2: Q4kDenseTensorDesc[]
    if (header_.dense_manifest_bytes > 0ULL) {
        const size_t aligned_sz = static_cast<size_t>(align_up(header_.dense_manifest_bytes, kPageAlignBytes));
        uint8_t* buf = alloc_aligned_4k(aligned_sz);
        if (!buf) {
            close();
            return Q4Status::OUT_OF_MEMORY;
        }
        const Q4Status st_rd = pread_direct_aligned(header_.dense_manifest_offset, buf, aligned_sz, err);
        if (!is_ok(st_rd)) {
            std::free(buf);
            close();
            return st_rd;
        }
        const size_t total_desc = static_cast<size_t>(header_.dense_tensor_count) +
                                  static_cast<size_t>(header_.mtp_tensor_count);
        const size_t max_desc = static_cast<size_t>(header_.dense_manifest_bytes / sizeof(Q4kDenseTensorDesc));
        const size_t actual_desc = (total_desc <= max_desc && total_desc > 0u) ? total_desc : max_desc;
        dense_manifest_.resize(actual_desc);
        std::memcpy(dense_manifest_.data(), buf, actual_desc * sizeof(Q4kDenseTensorDesc));
        std::free(buf);
    }

    return Q4Status::OK;
}

Q4Status Q4kReader::read_slot_4p5(uint32_t flat_expert_idx,
                                  Q4Nvfp4ExpertSlot* dst,
                                  bool verify_crc,
                                  std::string* err) const {
    if (!dst || flat_expert_idx >= slot_index_.size()) {
        return Q4Status::INVALID_ARGUMENT;
    }
    const Q4kExpertSlotEntry& entry = slot_index_[flat_expert_idx];
    if (entry.file_offset_4p5 == 0ULL) {
        return Q4Status::IO_READ_FAILED;
    }
    const Q4Status rd = pread_direct_aligned(entry.file_offset_4p5, dst, sizeof(Q4Nvfp4ExpertSlot), err);
    if (!is_ok(rd)) {
        return rd;
    }
    if (dst->meta_tail.fmt_id != static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
        if (err) *err = "Slot 4.5-bpw fmt_id mismatch";
        return Q4Status::SILENT_REQUANT_FORBIDDEN;
    }
    if (verify_crc) {
        const uint32_t payload_crc = crc32c_hw(dst, offsetof(Q4Nvfp4ExpertSlot, meta_tail));
        const uint32_t full_crc    = crc32c_hw(dst, sizeof(Q4Nvfp4ExpertSlot));
        if (payload_crc != dst->meta_tail.crc32c || full_crc != entry.crc32c_4p5) {
            if (err) *err = "Slot 4.5-bpw CRC32C mismatch";
            return Q4Status::IO_CRC_MISMATCH;
        }
    }
    return Q4Status::OK;
}

Q4Status Q4kReader::read_slot_3p5(uint32_t flat_expert_idx,
                                  Q4Cold3p5ExpertSlot* dst,
                                  bool verify_crc,
                                  std::string* err) const {
    if (!dst || flat_expert_idx >= slot_index_.size()) {
        return Q4Status::INVALID_ARGUMENT;
    }
    const Q4kExpertSlotEntry& entry = slot_index_[flat_expert_idx];
    if ((entry.flags & Q4K_SLOT_BOUNDARY_4P5_SEALED) != 0u || entry.file_offset_3p5 == 0ULL) {
        if (err) *err = "Cannot read 3.5-bpw slot for boundary-sealed 4.5-bpw expert (HQ-1/HQ-3)";
        return Q4Status::BOUNDARY_FORMAT_VIOLATION;
    }
    const Q4Status rd = pread_direct_aligned(entry.file_offset_3p5, dst, sizeof(Q4Cold3p5ExpertSlot), err);
    if (!is_ok(rd)) {
        return rd;
    }
    if (dst->meta_tail.fmt_id != static_cast<uint32_t>(Q4ExpertFormatId::Q3_SYM_E4M3)) {
        if (err) *err = "Slot 3.5-bpw fmt_id mismatch";
        return Q4Status::SILENT_REQUANT_FORBIDDEN;
    }
    const Q4Error cb_err = validate_q3_mag_lut(dst->meta_tail.mag_lut);
    if (!is_ok(cb_err)) {
        if (err) *err = "Slot 3.5-bpw Q3 codebook mismatch (DEAD_ENDS #66)";
        return to_q4_status(cb_err);
    }
    if (verify_crc) {
        const uint32_t payload_crc = crc32c_hw(dst, offsetof(Q4Cold3p5ExpertSlot, meta_tail));
        const uint32_t full_crc    = crc32c_hw(dst, sizeof(Q4Cold3p5ExpertSlot));
        if (payload_crc != dst->meta_tail.crc32c || full_crc != entry.crc32c_3p5) {
            if (err) *err = "Slot 3.5-bpw CRC32C mismatch";
            return Q4Status::IO_CRC_MISMATCH;
        }
    }
    return Q4Status::OK;
}

Q4Status Q4kReader::read_pinned_static(void* dst, size_t dst_bytes, std::string* err) const {
    if (!dst || dst_bytes < header_.pinned_static_bytes) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (header_.pinned_static_bytes == 0ULL) {
        return Q4Status::OK;
    }
    return pread_direct_aligned(header_.pinned_static_offset, dst, static_cast<size_t>(header_.pinned_static_bytes), err);
}

Q4Status Q4kReader::read_mtp_head(void* dst, size_t dst_bytes, std::string* err) const {
    if (!dst || dst_bytes < header_.mtp_head_bytes) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (header_.mtp_head_bytes == 0ULL) {
        return Q4Status::OK;
    }
    return pread_direct_aligned(header_.mtp_head_offset, dst, static_cast<size_t>(header_.mtp_head_bytes), err);
}

Q4Status Q4kReader::read_embed_table(void* dst, size_t dst_bytes, std::string* err) const {
    if (!dst || dst_bytes < header_.embed_table_bytes) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (header_.embed_table_bytes == 0ULL) {
        return Q4Status::OK;
    }
    return pread_direct_aligned(header_.embed_table_offset, dst, static_cast<size_t>(header_.embed_table_bytes), err);
}

Q4Status Q4kReader::section_base_offset(Q4kDenseResidency res, uint64_t* base_off, uint64_t* sec_bytes) const noexcept {
    switch (res) {
        case Q4kDenseResidency::PINNED_STATIC:
            *base_off  = header_.pinned_static_offset;
            *sec_bytes = header_.pinned_static_bytes;
            return Q4Status::OK;
        case Q4kDenseResidency::MTP_HEAD:
            *base_off  = header_.mtp_head_offset;
            *sec_bytes = header_.mtp_head_bytes;
            return Q4Status::OK;
        case Q4kDenseResidency::HOST_RAM_EMBED:
            *base_off  = header_.embed_table_offset;
            *sec_bytes = header_.embed_table_bytes;
            return Q4Status::OK;
    }
    return Q4Status::INVALID_ARGUMENT;
}

Q4Status Q4kReader::read_dense_tensor(const Q4kDenseTensorDesc& desc,
                                      void* dst,
                                      size_t dst_bytes,
                                      bool verify_crc,
                                      std::string* err) const {
    if (!dst || dst_bytes < desc.byte_size) {
        return Q4Status::INVALID_ARGUMENT;
    }
    uint64_t base_off = 0;
    uint64_t sec_bytes = 0;
    const Q4Status sst = section_base_offset(static_cast<Q4kDenseResidency>(desc.residency), &base_off, &sec_bytes);
    if (!is_ok(sst)) {
        return sst;
    }
    if (desc.section_rel_offset + desc.byte_size > sec_bytes) {
        if (err) *err = "Dense tensor descriptor exceeds section bounds";
        return Q4Status::IO_ENOSPC_OR_TRUNCATED;
    }

    const uint64_t abs_off = base_off + desc.section_rel_offset;
    const uint64_t aligned_off = abs_off & ~static_cast<uint64_t>(kPageAlignBytes - 1u);
    const size_t head_pad = static_cast<size_t>(abs_off - aligned_off);
    const size_t aligned_len = static_cast<size_t>(align_up(head_pad + desc.byte_size, kPageAlignBytes));

    uint8_t* tmp = alloc_aligned_4k(aligned_len);
    if (!tmp) {
        return Q4Status::OUT_OF_MEMORY;
    }
    const Q4Status rd = pread_direct_aligned(aligned_off, tmp, aligned_len, err);
    if (!is_ok(rd)) {
        std::free(tmp);
        return rd;
    }
    std::memcpy(dst, tmp + head_pad, static_cast<size_t>(desc.byte_size));
    std::free(tmp);

    if (verify_crc) {
        const uint32_t computed = crc32c_hw(dst, static_cast<size_t>(desc.byte_size));
        if (computed != desc.crc32c) {
            if (err) *err = "Dense tensor CRC32C mismatch";
            return Q4Status::IO_CRC_MISMATCH;
        }
    }
    return Q4Status::OK;
}

} // namespace qwen4::io
