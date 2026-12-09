#include "io/kvc_io.h"

#include <fcntl.h>
#include <linux/fs.h>
#include <nmmintrin.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "io/q4k_reader.h"

namespace qwen4::io {

namespace {

constexpr uint64_t kKvcPayloadStartOffset = 2ULL * kKvcHeaderSize; // 0x2000 (8,192 B)

uint64_t align4k(uint64_t v) noexcept {
    return (v + kPageAlignBytes - 1ULL) & ~(static_cast<uint64_t>(kPageAlignBytes) - 1ULL);
}

uint64_t sum_span_bytes(const std::vector<KvcBufferSpan>& spans) noexcept {
    uint64_t total = 0ULL;
    for (const auto& s : spans) {
        total += s.bytes;
    }
    return total;
}

bool validate_header_crc(const KvcV2ManifestHeader& h) noexcept {
    if (!has_valid_kvc_magic(h)) return false;
    const uint32_t calc = crc32c_hw(&h, offsetof(KvcV2ManifestHeader, header_crc32c));
    return calc == h.header_crc32c;
}

Q4Status pwrite_all_direct(int fd, uint64_t offset, const void* aligned_buf, size_t len, std::string* err) {
    const auto* ptr = static_cast<const uint8_t*>(aligned_buf);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, ptr + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("kvc pwrite(O_DIRECT) failed: ") + std::strerror(errno);
            return (errno == ENOSPC) ? Q4Status::IO_ENOSPC_OR_TRUNCATED : Q4Status::IO_WRITE_FAILED;
        }
        if (n == 0) {
            if (err) *err = "kvc pwrite(O_DIRECT) returned 0";
            return Q4Status::IO_ENOSPC_OR_TRUNCATED;
        }
        done += static_cast<size_t>(n);
    }
    return Q4Status::OK;
}

Q4Status pread_all_direct(int fd, uint64_t offset, void* aligned_buf, size_t len, std::string* err) {
    auto* ptr = static_cast<uint8_t*>(aligned_buf);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::pread(fd, ptr + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("kvc pread(O_DIRECT) failed: ") + std::strerror(errno);
            return Q4Status::IO_READ_FAILED;
        }
        if (n == 0) {
            if (err) *err = "kvc pread(O_DIRECT) unexpected EOF";
            return Q4Status::IO_ENOSPC_OR_TRUNCATED;
        }
        done += static_cast<size_t>(n);
    }
    return Q4Status::OK;
}

Q4Status read_best_header_from_fd(int fd,
                                  uint64_t file_size,
                                  KvcV2ManifestHeader* out_hdr,
                                  char* out_slot,
                                  bool* out_found,
                                  std::string* err) {
    *out_found = false;
    if (file_size < kKvcPayloadStartOffset) {
        return Q4Status::OK;
    }

    void* raw = nullptr;
    if (posix_memalign(&raw, kPageAlignBytes, kKvcPayloadStartOffset) != 0 || raw == nullptr) {
        if (err) *err = "posix_memalign failed for kvc A/B headers";
        return Q4Status::OUT_OF_MEMORY;
    }

    const Q4Status st = pread_all_direct(fd, 0ULL, raw, kKvcPayloadStartOffset, err);
    if (!is_ok(st)) {
        std::free(raw);
        return st;
    }

    KvcV2ManifestHeader hdr_a{};
    KvcV2ManifestHeader hdr_b{};
    std::memcpy(&hdr_a, raw, sizeof(KvcV2ManifestHeader));
    std::memcpy(&hdr_b, static_cast<const uint8_t*>(raw) + kKvcHeaderSize, sizeof(KvcV2ManifestHeader));
    std::free(raw);

    const bool ok_a = validate_header_crc(hdr_a);
    const bool ok_b = validate_header_crc(hdr_b);
    if (!ok_a && !ok_b) {
        return Q4Status::OK;
    }

    if (ok_a && (!ok_b || hdr_a.generation_seq >= hdr_b.generation_seq)) {
        *out_hdr   = hdr_a;
        *out_slot  = 'A';
        *out_found = true;
    } else {
        *out_hdr   = hdr_b;
        *out_slot  = 'B';
        *out_found = true;
    }
    return Q4Status::OK;
}

Q4Status save_vram_spans_section(int fd,
                                 uint64_t file_offset,
                                 const runtime::VkContext& vk,
                                 const runtime::StagingRing& staging,
                                 UringPool& pool,
                                 const std::vector<KvcBufferSpan>& spans,
                                 uint32_t* out_crc,
                                 uint64_t* out_aligned_bytes,
                                 std::string* err) {
    const size_t stage_cap = std::min(pool.bulk_stage_bytes(), static_cast<size_t>(runtime::kGttStagingHalfBytes));
    auto* bounce = static_cast<uint8_t*>(pool.bulk_stage_ptr(0u));
    auto* stg_ptr = static_cast<uint8_t*>(staging.mapped_ptr());
    if (bounce == nullptr || stg_ptr == nullptr || stage_cap < kPageAlignBytes) {
        if (err) *err = "kvc_save_v2: staging/bounce buffers not initialized";
        return Q4Status::INVALID_ARGUMENT;
    }

    uint32_t crc = crc32c_init_state();
    uint64_t written_total = 0ULL;
    size_t buffered = 0u;

    auto flush_bounce = [&](bool pad_tail) -> Q4Status {
        if (buffered == 0u) return Q4Status::OK;
        size_t write_len = buffered;
        if (pad_tail) {
            const size_t aligned = static_cast<size_t>(align4k(buffered));
            if (aligned > buffered) {
                std::memset(bounce + buffered, 0, aligned - buffered);
            }
            write_len = aligned;
        }
        crc = crc32c_update_hw(crc, bounce, write_len);
        const Q4Status wst = pwrite_all_direct(fd, file_offset + written_total, bounce, write_len, err);
        if (!is_ok(wst)) return wst;
        written_total += write_len;
        buffered = 0u;
        return Q4Status::OK;
    };

    for (const auto& sp : spans) {
        if (sp.bytes == 0ULL) continue;
        if (sp.buffer == VK_NULL_HANDLE) {
            if (err) *err = "kvc_save_v2: null VkBuffer in non-empty span";
            return Q4Status::INVALID_ARGUMENT;
        }
        uint64_t done = 0ULL;
        while (done < sp.bytes) {
            const size_t room  = stage_cap - buffered;
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(sp.bytes - done, room));
            const Q4Status cst = vk.copy_buffer_sync(
                sp.buffer, sp.offset + done, staging.buffer(), 0ULL, chunk, err);
            if (!is_ok(cst)) return cst;

            std::memcpy(bounce + buffered, stg_ptr, chunk);
            buffered += chunk;
            done += chunk;

            if (buffered == stage_cap) {
                const Q4Status fst = flush_bounce(false);
                if (!is_ok(fst)) return fst;
            }
        }
    }

    const Q4Status fst = flush_bounce(true);
    if (!is_ok(fst)) return fst;

    *out_crc = crc32c_finalize_state(crc);
    *out_aligned_bytes = written_total;
    return Q4Status::OK;
}

Q4Status load_vram_spans_section(int fd,
                                 uint64_t file_offset,
                                 uint64_t section_bytes,
                                 const runtime::VkContext& vk,
                                 const runtime::StagingRing& staging,
                                 UringPool& pool,
                                 const std::vector<KvcBufferSpan>& spans,
                                 uint32_t expected_crc,
                                 bool verify_crc,
                                 std::string* err) {
    const uint64_t span_total = sum_span_bytes(spans);
    if (section_bytes == 0ULL) {
        if (verify_crc && expected_crc != crc32c_hw(nullptr, 0u)) {
            if (err) *err = "kvc_load_v2: empty section CRC mismatch";
            return Q4Status::IO_CRC_MISMATCH;
        }
        return Q4Status::OK;
    }
    if (span_total > section_bytes) {
        if (err) *err = "kvc_load_v2: destination VRAM spans exceed file section_bytes";
        return Q4Status::INVALID_ARGUMENT;
    }
    if ((section_bytes % kPageAlignBytes) != 0ULL) {
        if (err) *err = "kvc_load_v2: section_bytes is not 4 KiB aligned";
        return Q4Status::ALIGNMENT_VIOLATION;
    }

    const size_t stage_cap = std::min(pool.bulk_stage_bytes(), static_cast<size_t>(runtime::kGttStagingHalfBytes));
    auto* stg_ptr = static_cast<uint8_t*>(staging.mapped_ptr());
    if (stg_ptr == nullptr || stage_cap < kPageAlignBytes) {
        if (err) *err = "kvc_load_v2: staging/bounce buffers not initialized";
        return Q4Status::INVALID_ARGUMENT;
    }

    uint32_t crc = crc32c_init_state();
    uint64_t read_total = 0ULL;
    size_t   span_idx = 0u;
    uint64_t span_off = 0ULL;
    uint32_t stage_idx = 0u;

    while (read_total < section_bytes) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(section_bytes - read_total, stage_cap));
        const Q4Status rst = pool.read_fixed_bulk(fd, file_offset + read_total, chunk, stage_idx, err);
        if (!is_ok(rst)) return rst;

        const auto* bounce = static_cast<const uint8_t*>(pool.bulk_stage_ptr(stage_idx));
        if (verify_crc) {
            crc = crc32c_update_hw(crc, bounce, chunk);
        }

        // Distribute chunk bytes across destination VRAM spans via GTT StagingRing
        size_t chunk_off = 0u;
        while (chunk_off < chunk && span_idx < spans.size()) {
            const auto& sp = spans[span_idx];
            if (sp.bytes == 0ULL) {
                ++span_idx;
                span_off = 0ULL;
                continue;
            }
            if (sp.buffer == VK_NULL_HANDLE) {
                if (err) *err = "kvc_load_v2: null VkBuffer in destination span";
                return Q4Status::INVALID_ARGUMENT;
            }
            const size_t copy_len = static_cast<size_t>(
                std::min<uint64_t>(chunk - chunk_off, sp.bytes - span_off));
            std::memcpy(stg_ptr, bounce + chunk_off, copy_len);
            const Q4Status cst = vk.copy_buffer_sync(
                staging.buffer(), 0ULL, sp.buffer, sp.offset + span_off, copy_len, err);
            if (!is_ok(cst)) return cst;

            chunk_off += copy_len;
            span_off  += copy_len;
            if (span_off == sp.bytes) {
                ++span_idx;
                span_off = 0ULL;
            }
        }

        read_total += chunk;
        stage_idx = (stage_idx + 1u) % kBulkBounceStages;
    }

    if (verify_crc) {
        const uint32_t actual_crc = crc32c_finalize_state(crc);
        if (actual_crc != expected_crc) {
            if (err) *err = "kvc_load_v2: section CRC32C mismatch";
            return Q4Status::IO_CRC_MISMATCH;
        }
    }
    return Q4Status::OK;
}

} // namespace

uint32_t crc32c_update_hw(uint32_t crc_state, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t crc = crc_state;
    while (len >= 8u) {
        uint64_t v = 0ULL;
        std::memcpy(&v, p, sizeof(v));
        crc = _mm_crc32_u64(crc, v);
        p += 8u;
        len -= 8u;
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    while (len >= 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        crc32 = _mm_crc32_u32(crc32, v);
        p += 4u;
        len -= 4u;
    }
    while (len > 0u) {
        crc32 = _mm_crc32_u8(crc32, *p++);
        --len;
    }
    return crc32;
}

Q4Status kvc_read_manifest(const std::string& path,
                           KvcV2ManifestHeader* out_header,
                           char* out_active_slot,
                           bool allow_cow_dev,
                           std::string* err) {
    if (path.empty() || out_header == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }

    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        if (err) *err = "kvc_read_manifest: open(O_DIRECT) failed for " + path + ": " + std::strerror(errno);
        return Q4Status::IO_OPEN_FAILED;
    }

    const Q4Status nst = verify_fd_nocow(fd, allow_cow_dev, err);
    if (!is_ok(nst)) {
        ::close(fd);
        return nst;
    }

    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0) {
        ::close(fd);
        if (err) *err = "kvc_read_manifest: fstat failed";
        return Q4Status::IO_READ_FAILED;
    }

    char slot = 'A';
    bool found = false;
    const Q4Status hst = read_best_header_from_fd(
        fd, static_cast<uint64_t>(st_buf.st_size), out_header, &slot, &found, err);
    ::close(fd);
    if (!is_ok(hst)) return hst;
    if (!found) {
        if (err) *err = "kvc_read_manifest: neither A nor B header has valid magic/version/CRC32C";
        return Q4Status::IO_CRC_MISMATCH;
    }
    if (out_active_slot != nullptr) {
        *out_active_slot = slot;
    }
    return Q4Status::OK;
}

Q4Status kvc_save_v2(const runtime::VkContext& vk,
                     const runtime::StagingRing& staging,
                     UringPool& pool,
                     const KvcSaveParams& params,
                     KvcIoStats* out_stats,
                     std::string* err) {
    if (!vk.is_initialized() || !staging.is_initialized() || !pool.rings_initialized() || params.path.empty()) {
        if (err) *err = "kvc_save_v2: invalid arguments or uninitialized runtime";
        return Q4Status::INVALID_ARGUMENT;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Open or create with O_DIRECT; set FS_NOCOW_FL before writing byte 0 on new files
    const int fd = ::open(params.path.c_str(), O_CREAT | O_RDWR | O_DIRECT, 0644);
    if (fd < 0) {
        if (err) *err = "kvc_save_v2: open(O_CREAT|O_RDWR|O_DIRECT) failed: " + std::string(std::strerror(errno));
        return Q4Status::IO_OPEN_FAILED;
    }

    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0) {
        ::close(fd);
        return Q4Status::IO_OPEN_FAILED;
    }

    if (st_buf.st_size == 0) {
        int flags = 0;
        if (::ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0) {
            flags |= FS_NOCOW_FL;
            (void)::ioctl(fd, FS_IOC_SETFLAGS, &flags);
        }
    }

    const Q4Status nst = verify_fd_nocow(fd, params.allow_cow_dev, err);
    if (!is_ok(nst)) {
        ::close(fd);
        return nst;
    }

    KvcV2ManifestHeader prev_hdr{};
    char prev_slot = 'B';
    bool has_prev = false;
    const Q4Status phst = read_best_header_from_fd(
        fd, static_cast<uint64_t>(st_buf.st_size), &prev_hdr, &prev_slot, &has_prev, err);
    if (!is_ok(phst)) {
        ::close(fd);
        return phst;
    }

    const uint64_t next_gen = has_prev ? (prev_hdr.generation_seq + 1ULL) : 1ULL;
    const char target_slot  = (has_prev && prev_slot == 'A') ? 'B' : 'A';
    const uint64_t target_hdr_off = (target_slot == 'A') ? kKvcHeaderAOffset : kKvcHeaderBOffset;

    // On brand new file, zero-initialize the 8 KiB A/B header region first
    if (st_buf.st_size < static_cast<off_t>(kKvcPayloadStartOffset)) {
        void* zeros = nullptr;
        if (posix_memalign(&zeros, kPageAlignBytes, kKvcPayloadStartOffset) != 0 || zeros == nullptr) {
            ::close(fd);
            return Q4Status::OUT_OF_MEMORY;
        }
        std::memset(zeros, 0, kKvcPayloadStartOffset);
        const Q4Status zst = pwrite_all_direct(fd, 0ULL, zeros, kKvcPayloadStartOffset, err);
        std::free(zeros);
        if (!is_ok(zst)) {
            ::close(fd);
            return zst;
        }
    }

    KvcV2ManifestHeader hdr{};
    std::memcpy(hdr.magic, kKvcMagic, sizeof(kKvcMagic));
    hdr.version         = kKvcVersion;
    hdr.flags           = 0u;
    hdr.generation_seq  = next_gen;
    std::memcpy(hdr.model_sha256, params.model_sha256, 32u);
    std::memcpy(hdr.engram_sha256, params.engram_sha256, 32u);
    std::memcpy(hdr.adapter_sha256, params.adapter_sha256, 32u);
    hdr.seq_len         = params.seq_len;
    hdr.num_gdn_layers  = params.num_gdn_layers;
    hdr.num_qsa_layers  = params.num_qsa_layers;
    hdr.qsa_block_size  = kQsaBlockTokens;
    hdr.qsa_page_tokens = kQsaKvPageTokens;

    uint64_t cursor = kKvcPayloadStartOffset;

    auto write_single_vram = [&](KvcSectionIndex sec, const KvcBufferSpan& sp,
                                 uint64_t* out_off, uint64_t* out_bytes) -> Q4Status {
        *out_off = cursor;
        uint32_t crc = 0u;
        uint64_t written = 0ULL;
        std::vector<KvcBufferSpan> vec;
        if (sp.bytes > 0ULL) vec.push_back(sp);
        const Q4Status st = save_vram_spans_section(
            fd, cursor, vk, staging, pool, vec, &crc, &written, err);
        if (!is_ok(st)) return st;
        *out_bytes = written;
        hdr.payload_crc32c[static_cast<size_t>(sec)] = crc;
        cursor += written;
        return Q4Status::OK;
    };

    // Section 0: GDN FP32 State
    Q4Status st = write_single_vram(KvcSectionIndex::GDN_FP32_STATE, params.gdn_fp32_state,
                                    &hdr.gdn_fp32_state_offset, &hdr.gdn_fp32_state_bytes);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 1: GDN Conv1D
    st = write_single_vram(KvcSectionIndex::GDN_CONV1D, params.gdn_conv1d,
                           &hdr.gdn_conv1d_offset, &hdr.gdn_conv1d_bytes);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 2: Engram Dilated Conv1D (288 KiB)
    st = write_single_vram(KvcSectionIndex::ENGRAM_CONV1D, params.engram_conv1d,
                           &hdr.engram_conv1d_offset, &hdr.engram_conv1d_bytes);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 3: Token IDs (host memory -> 4 KiB-aligned bounce -> pwrite O_DIRECT)
    {
        hdr.token_ids_offset = cursor;
        const uint64_t raw_bytes     = static_cast<uint64_t>(params.seq_len) * sizeof(uint32_t);
        const uint64_t aligned_bytes = align4k(raw_bytes);
        hdr.token_ids_bytes          = aligned_bytes;

        if (aligned_bytes == 0ULL) {
            hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::TOKEN_IDS)] = crc32c_hw(nullptr, 0u);
        } else {
            if (params.token_ids == nullptr) {
                ::close(fd);
                if (err) *err = "kvc_save_v2: seq_len > 0 but token_ids == nullptr";
                return Q4Status::INVALID_ARGUMENT;
            }
            const size_t stage_cap = pool.bulk_stage_bytes();
            auto* bounce = static_cast<uint8_t*>(pool.bulk_stage_ptr(0u));
            uint32_t crc = crc32c_init_state();
            uint64_t done = 0ULL;
            const auto* src_bytes = reinterpret_cast<const uint8_t*>(params.token_ids);
            while (done < aligned_bytes) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(aligned_bytes - done, stage_cap));
                const size_t copy_n = (done < raw_bytes)
                                          ? static_cast<size_t>(std::min<uint64_t>(raw_bytes - done, chunk))
                                          : 0u;
                if (copy_n > 0u) {
                    std::memcpy(bounce, src_bytes + done, copy_n);
                }
                if (copy_n < chunk) {
                    std::memset(bounce + copy_n, 0, chunk - copy_n);
                }
                crc = crc32c_update_hw(crc, bounce, chunk);
                st = pwrite_all_direct(fd, cursor + done, bounce, chunk, err);
                if (!is_ok(st)) { ::close(fd); return st; }
                done += chunk;
            }
            hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::TOKEN_IDS)] = crc32c_finalize_state(crc);
            cursor += aligned_bytes;
        }
    }

    // Section 4: QSA Indexer (10 or 11 QSA layers)
    {
        hdr.qsa_indexer_offset = cursor;
        uint32_t crc = 0u;
        uint64_t written = 0ULL;
        st = save_vram_spans_section(fd, cursor, vk, staging, pool, params.qsa_indexer_spans, &crc, &written, err);
        if (!is_ok(st)) { ::close(fd); return st; }
        hdr.qsa_indexer_bytes = written;
        hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::QSA_INDEXER)] = crc;
        cursor += written;
    }

    // Section 5: QSA KV (10 or 11 QSA layers)
    {
        hdr.qsa_kv_offset = cursor;
        uint32_t crc = 0u;
        uint64_t written = 0ULL;
        st = save_vram_spans_section(fd, cursor, vk, staging, pool, params.qsa_kv_spans, &crc, &written, err);
        if (!is_ok(st)) { ::close(fd); return st; }
        hdr.qsa_kv_bytes = written;
        hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::QSA_KV)] = crc;
        cursor += written;
    }

    // Section 6: QSA Partial-Block Indexer Tail (24 KiB)
    st = write_single_vram(KvcSectionIndex::QSA_IDX_TAIL, params.qsa_idx_tail,
                           &hdr.qsa_idx_tail_offset, &hdr.qsa_idx_tail_bytes);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Barrier 1: persist all 7 payload sections before toggling A/B manifest header (#46)
    if (::fdatasync(fd) != 0) {
        ::close(fd);
        if (err) *err = "kvc_save_v2: fdatasync(payload) failed";
        return Q4Status::IO_WRITE_FAILED;
    }

    hdr.header_crc32c = crc32c_hw(&hdr, offsetof(KvcV2ManifestHeader, header_crc32c));

    void* hdr_buf = nullptr;
    if (posix_memalign(&hdr_buf, kPageAlignBytes, kKvcHeaderSize) != 0 || hdr_buf == nullptr) {
        ::close(fd);
        return Q4Status::OUT_OF_MEMORY;
    }
    std::memcpy(hdr_buf, &hdr, sizeof(hdr));
    st = pwrite_all_direct(fd, target_hdr_off, hdr_buf, kKvcHeaderSize, err);
    std::free(hdr_buf);
    if (!is_ok(st)) {
        ::close(fd);
        return st;
    }

    // Barrier 2: persist atomic A/B manifest toggle
    if (::fdatasync(fd) != 0) {
        ::close(fd);
        if (err) *err = "kvc_save_v2: fdatasync(header) failed";
        return Q4Status::IO_WRITE_FAILED;
    }

    ::close(fd);

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const uint64_t total_payload = cursor - kKvcPayloadStartOffset;

    if (out_stats != nullptr) {
        out_stats->total_payload_bytes = total_payload;
        out_stats->elapsed_ms          = elapsed_ms;
        out_stats->throughput_gbps     = (elapsed_ms > 0.0)
                                             ? (static_cast<double>(total_payload) / (elapsed_ms * 1e6))
                                             : 0.0;
        out_stats->generation_seq      = next_gen;
        out_stats->active_slot         = target_slot;
        out_stats->seq_len             = params.seq_len;
        out_stats->num_qsa_layers      = params.num_qsa_layers;
        out_stats->memlock_mode        = pool.memlock_mode();
        out_stats->bounce_stage_bytes  = pool.bulk_stage_bytes();
    }
    return Q4Status::OK;
}

Q4Status kvc_load_v2(const runtime::VkContext& vk,
                     const runtime::StagingRing& staging,
                     UringPool& pool,
                     const KvcLoadParams& params,
                     KvcIoStats* out_stats,
                     std::string* err) {
    if (!vk.is_initialized() || !staging.is_initialized() || !pool.rings_initialized() || params.path.empty()) {
        if (err) *err = "kvc_load_v2: invalid arguments or uninitialized runtime";
        return Q4Status::INVALID_ARGUMENT;
    }

    const auto t0 = std::chrono::steady_clock::now();

    const int fd = ::open(params.path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        if (err) *err = "kvc_load_v2: open(O_RDONLY|O_DIRECT) failed: " + std::string(std::strerror(errno));
        return Q4Status::IO_OPEN_FAILED;
    }

    const Q4Status nst = verify_fd_nocow(fd, params.allow_cow_dev, err);
    if (!is_ok(nst)) {
        ::close(fd);
        return nst;
    }

    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0) {
        ::close(fd);
        return Q4Status::IO_READ_FAILED;
    }

    KvcV2ManifestHeader hdr{};
    char active_slot = 'A';
    bool found = false;
    Q4Status st = read_best_header_from_fd(
        fd, static_cast<uint64_t>(st_buf.st_size), &hdr, &active_slot, &found, err);
    if (!is_ok(st) || !found) {
        ::close(fd);
        if (is_ok(st)) {
            if (err) *err = "kvc_load_v2: no valid A/B manifest header found";
            return Q4Status::IO_CRC_MISMATCH;
        }
        return st;
    }

    if (params.verify_hashes) {
        if (std::memcmp(hdr.model_sha256, params.expected_model_sha256, 32u) != 0 ||
            std::memcmp(hdr.engram_sha256, params.expected_engram_sha256, 32u) != 0 ||
            std::memcmp(hdr.adapter_sha256, params.expected_adapter_sha256, 32u) != 0) {
            ::close(fd);
            if (err) *err = "kvc_load_v2: model/engram/adapter SHA-256 mismatch (#47)";
            return Q4Status::IO_CRC_MISMATCH;
        }
    }

    auto read_single_vram = [&](KvcSectionIndex sec, uint64_t off, uint64_t bytes,
                                const KvcBufferSpan& sp) -> Q4Status {
        std::vector<KvcBufferSpan> vec;
        if (sp.bytes > 0ULL) vec.push_back(sp);
        return load_vram_spans_section(
            fd, off, bytes, vk, staging, pool, vec,
            hdr.payload_crc32c[static_cast<size_t>(sec)], params.verify_crcs, err);
    };

    // Section 0: GDN FP32 State
    st = read_single_vram(KvcSectionIndex::GDN_FP32_STATE, hdr.gdn_fp32_state_offset,
                          hdr.gdn_fp32_state_bytes, params.gdn_fp32_state);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 1: GDN Conv1D
    st = read_single_vram(KvcSectionIndex::GDN_CONV1D, hdr.gdn_conv1d_offset,
                          hdr.gdn_conv1d_bytes, params.gdn_conv1d);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 2: Engram Dilated Conv1D
    st = read_single_vram(KvcSectionIndex::ENGRAM_CONV1D, hdr.engram_conv1d_offset,
                          hdr.engram_conv1d_bytes, params.engram_conv1d);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 3: Token IDs
    {
        if (params.out_token_ids != nullptr) {
            params.out_token_ids->resize(hdr.seq_len);
        }
        const uint64_t raw_bytes = static_cast<uint64_t>(hdr.seq_len) * sizeof(uint32_t);
        if (hdr.token_ids_bytes == 0ULL) {
            if (params.verify_crcs &&
                hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::TOKEN_IDS)] != crc32c_hw(nullptr, 0u)) {
                ::close(fd);
                if (err) *err = "kvc_load_v2: token_ids empty section CRC mismatch";
                return Q4Status::IO_CRC_MISMATCH;
            }
        } else {
            const size_t stage_cap = pool.bulk_stage_bytes();
            uint32_t crc = crc32c_init_state();
            uint64_t done = 0ULL;
            uint32_t stage_idx = 0u;
            uint8_t* dst_bytes = (params.out_token_ids != nullptr && hdr.seq_len > 0u)
                                     ? reinterpret_cast<uint8_t*>(params.out_token_ids->data())
                                     : nullptr;
            while (done < hdr.token_ids_bytes) {
                const size_t chunk = static_cast<size_t>(
                    std::min<uint64_t>(hdr.token_ids_bytes - done, stage_cap));
                st = pool.read_fixed_bulk(fd, hdr.token_ids_offset + done, chunk, stage_idx, err);
                if (!is_ok(st)) { ::close(fd); return st; }
                const auto* bounce = static_cast<const uint8_t*>(pool.bulk_stage_ptr(stage_idx));
                if (params.verify_crcs) {
                    crc = crc32c_update_hw(crc, bounce, chunk);
                }
                if (dst_bytes != nullptr && done < raw_bytes) {
                    const size_t copy_n = static_cast<size_t>(std::min<uint64_t>(raw_bytes - done, chunk));
                    std::memcpy(dst_bytes + done, bounce, copy_n);
                }
                done += chunk;
                stage_idx = (stage_idx + 1u) % kBulkBounceStages;
            }
            if (params.verify_crcs) {
                const uint32_t actual_crc = crc32c_finalize_state(crc);
                if (actual_crc != hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::TOKEN_IDS)]) {
                    ::close(fd);
                    if (err) *err = "kvc_load_v2: token_ids CRC32C mismatch";
                    return Q4Status::IO_CRC_MISMATCH;
                }
            }
        }
    }

    // Section 4: QSA Indexer
    st = load_vram_spans_section(fd, hdr.qsa_indexer_offset, hdr.qsa_indexer_bytes,
                                 vk, staging, pool, params.qsa_indexer_spans,
                                 hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::QSA_INDEXER)],
                                 params.verify_crcs, err);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 5: QSA KV
    st = load_vram_spans_section(fd, hdr.qsa_kv_offset, hdr.qsa_kv_bytes,
                                 vk, staging, pool, params.qsa_kv_spans,
                                 hdr.payload_crc32c[static_cast<size_t>(KvcSectionIndex::QSA_KV)],
                                 params.verify_crcs, err);
    if (!is_ok(st)) { ::close(fd); return st; }

    // Section 6: QSA Partial-Block Indexer Tail
    st = read_single_vram(KvcSectionIndex::QSA_IDX_TAIL, hdr.qsa_idx_tail_offset,
                          hdr.qsa_idx_tail_bytes, params.qsa_idx_tail);
    if (!is_ok(st)) { ::close(fd); return st; }

    ::close(fd);

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const uint64_t total_payload = hdr.gdn_fp32_state_bytes + hdr.gdn_conv1d_bytes +
                                   hdr.engram_conv1d_bytes + hdr.token_ids_bytes +
                                   hdr.qsa_indexer_bytes + hdr.qsa_kv_bytes +
                                   hdr.qsa_idx_tail_bytes;

    if (out_stats != nullptr) {
        out_stats->total_payload_bytes = total_payload;
        out_stats->elapsed_ms          = elapsed_ms;
        out_stats->throughput_gbps     = (elapsed_ms > 0.0)
                                             ? (static_cast<double>(total_payload) / (elapsed_ms * 1e6))
                                             : 0.0;
        out_stats->generation_seq      = hdr.generation_seq;
        out_stats->active_slot         = active_slot;
        out_stats->seq_len             = hdr.seq_len;
        out_stats->num_qsa_layers      = hdr.num_qsa_layers;
        out_stats->memlock_mode        = pool.memlock_mode();
        out_stats->bounce_stage_bytes  = pool.bulk_stage_bytes();
    }
    return Q4Status::OK;
}

} // namespace qwen4::io
