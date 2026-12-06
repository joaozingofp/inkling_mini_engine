#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/q4k_format.h"

namespace qwen4::io {

// Hardware SSE4.2 Castagnoli CRC32C (init=0xFFFFFFFF, final XOR=0xFFFFFFFF).
uint32_t crc32c_hw(const void* data, size_t len) noexcept;

// Checks FS_NOCOW_FL (chattr +C) on an open file descriptor.
// Returns Q4Status::OK if FS_NOCOW_FL is set (or if allow_cow_dev is true),
// otherwise returns Q4Status::BTRFS_COW_FORBIDDEN.
Q4Status verify_fd_nocow(int fd, bool allow_cow_dev = false, std::string* err = nullptr);

// O_DIRECT .q4k v1.2 dual-slab reader (PINNED_STATIC, MTP_HEAD, FP16 embed, slab_4p5, interior slab_3p5).
class Q4kReader {
public:
    Q4kReader() noexcept = default;
    ~Q4kReader();

    Q4kReader(const Q4kReader&) = delete;
    Q4kReader& operator=(const Q4kReader&) = delete;

    // Opens a .q4k v1.2 file with O_RDONLY | O_DIRECT, checks FS_NOCOW_FL (unless allow_cow_dev),
    // validates header magic/version/CRC32C, and loads slot_index + dense_manifest.
    Q4Status open(const std::string& path, bool allow_cow_dev = false, std::string* err = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return fd_ >= 0; }
    int fd() const noexcept { return fd_; }
    uint64_t file_size() const noexcept { return file_size_; }

    const Q4kFileHeader& header() const noexcept { return header_; }
    const std::vector<Q4kExpertSlotEntry>& slot_index() const noexcept { return slot_index_; }
    const std::vector<Q4kDenseTensorDesc>& dense_manifest() const noexcept { return dense_manifest_; }

    // Reads a single 4.5-bpw expert slot (1,773,568 B) via O_DIRECT into 4 KiB-aligned `dst`.
    Q4Status read_slot_4p5(uint32_t flat_expert_idx,
                           Q4Nvfp4ExpertSlot* dst,
                           bool verify_crc = true,
                           std::string* err = nullptr) const;

    // Reads a single interior 3.5-bpw expert slot (1,384,448 B) via O_DIRECT into 4 KiB-aligned `dst`.
    // Rejects boundary-sealed layers (L0, L1, L38, L39) with Q4Status::BOUNDARY_FORMAT_VIOLATION.
    Q4Status read_slot_3p5(uint32_t flat_expert_idx,
                           Q4Cold3p5ExpertSlot* dst,
                           bool verify_crc = true,
                           std::string* err = nullptr) const;

    // Reads entire PINNED_STATIC, MTP_HEAD, or HOST_RAM_EMBED sections via O_DIRECT.
    // `dst` must be 4 KiB-aligned and `dst_bytes >= section_bytes`.
    Q4Status read_pinned_static(void* dst, size_t dst_bytes, std::string* err = nullptr) const;
    Q4Status read_mtp_head(void* dst, size_t dst_bytes, std::string* err = nullptr) const;
    Q4Status read_embed_table(void* dst, size_t dst_bytes, std::string* err = nullptr) const;

    // Reads a single dense tensor described by `desc` into `dst` (arbitrary alignment supported via bounce).
    Q4Status read_dense_tensor(const Q4kDenseTensorDesc& desc,
                               void* dst,
                               size_t dst_bytes,
                               bool verify_crc = true,
                               std::string* err = nullptr) const;

    // Low-level 4 KiB-aligned O_DIRECT pread helper.
    Q4Status pread_direct_aligned(uint64_t offset, void* aligned_buf, size_t len, std::string* err = nullptr) const;

private:
    Q4Status section_base_offset(Q4kDenseResidency res, uint64_t* base_off, uint64_t* sec_bytes) const noexcept;

    int fd_ = -1;
    uint64_t file_size_ = 0;
    Q4kFileHeader header_{};
    std::vector<Q4kExpertSlotEntry> slot_index_;
    std::vector<Q4kDenseTensorDesc> dense_manifest_;
};

} // namespace qwen4::io
