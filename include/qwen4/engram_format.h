#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// .engram v1 O_DIRECT File Format & Q8_0_BLK32 Row Layout
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.3 & UPSTREAM_DELTAS_PRE_1A.md §5
// ============================================================================

inline constexpr char     kEngramMagic[8]           = {'E', 'N', 'G', 'R', '0', '0', '0', '1'};
inline constexpr uint32_t kEngramVersion            = 1u;
inline constexpr uint32_t kEngramHeaderSize         = 4096u;
inline constexpr uint64_t kEngramDefaultNumRows     = 160003584ULL;
inline constexpr uint32_t kEngramRowWidth           = 128u;
inline constexpr uint32_t kEngramLayerId            = 1u; // 0-indexed layers.1 entry PLE
inline constexpr uint32_t kEngramNumBigramHashes    = 8u;
inline constexpr uint32_t kEngramNumTrigramHashes   = 8u;
inline constexpr uint32_t kEngramTotalHashes        = 16u;
inline constexpr uint32_t kEngramShardCount         = 128u; // shard_0..127

enum class EngramRowDtype : uint32_t {
    BF16            = 0, // 256 B/row, 16 rows/4 KiB page
    FP16            = 1, // 256 B/row, 16 rows/4 KiB page
    Q8_0_BLK32      = 2, // DEFAULT: 136 B/row (128 B int8 + 4x FP16 scales), 30 rows/4 KiB page
    NVFP4_E2M1_E4M3 = 3, // Fallback: 72 B/row (64 B e2m1 + 8 B e4m3 scales), 56 rows/4 KiB page
};

inline constexpr uint32_t kEngramBf16RowStride      = 256u;
inline constexpr uint32_t kEngramBf16RowsPerPage    = 16u;
inline constexpr uint32_t kEngramQ8RowStride        = 136u;
inline constexpr uint32_t kEngramQ8RowsPerPage      = 30u;
inline constexpr uint32_t kEngramNvfp4RowStride     = 72u;
inline constexpr uint32_t kEngramNvfp4RowsPerPage   = 56u;

inline constexpr uint64_t kEngramQ8DefaultPages     = 5333453ULL; // ceil(160003584 / 30)

// Zero-cross-page-split invariant checks
static_assert(kEngramBf16RowStride * kEngramBf16RowsPerPage <= kPageAlignBytes);
static_assert(kEngramQ8RowStride * kEngramQ8RowsPerPage <= kPageAlignBytes);
static_assert(kEngramQ8RowStride * kEngramQ8RowsPerPage == 4080u);
static_assert(kEngramNvfp4RowStride * kEngramNvfp4RowsPerPage <= kPageAlignBytes);
static_assert((kEngramDefaultNumRows + kEngramQ8RowsPerPage - 1ULL) / kEngramQ8RowsPerPage == kEngramQ8DefaultPages);

// Q8_0_BLK32 row: 128 B signed int8 + 4 x FP16 block-32 scales = 136 B (0 B dead pad)
struct EngramQ8Row {
    int8_t   q[128];         // +0x00: 4 blocks x 32 signed int8 weights
    uint16_t scales_fp16[4]; // +0x80: 4 IEEE-754 binary16 block scales
};

static_assert(sizeof(EngramQ8Row) == kEngramQ8RowStride);
static_assert(offsetof(EngramQ8Row, q) == 0u);
static_assert(offsetof(EngramQ8Row, scales_fp16) == 128u);

// NVFP4_E2M1_E4M3 fallback row: 64 B e2m1 nibbles + 8 B e4m3fn scales = 72 B
struct EngramNvfp4Row {
    uint8_t nib[64];         // +0x00: 128 e2m1 nibbles
    uint8_t scales_e4m3[8];  // +0x40: 8 block-16 e4m3fn scales
};

static_assert(sizeof(EngramNvfp4Row) == kEngramNvfp4RowStride);
static_assert(offsetof(EngramNvfp4Row, nib) == 0u);
static_assert(offsetof(EngramNvfp4Row, scales_e4m3) == 64u);

// EngramFileHeader (Offset 0x0000, exact 4,096 B)
struct alignas(64) EngramFileHeader {
    char     magic[8];            // +0x000: "ENGR0001"
    uint32_t version;             // +0x008: 1
    uint32_t header_size;         // +0x00C: 4096
    uint64_t num_rows;            // +0x010: 160003584ULL
    uint32_t row_width;           // +0x018: 128
    uint32_t layer_id;            // +0x01C: 1 (0-indexed)
    uint32_t num_bigram_hashes;   // +0x020: 8
    uint32_t num_trigram_hashes;  // +0x024: 8
    uint32_t vocab_size;          // +0x028: 248320
    uint32_t row_dtype;           // +0x02C: EngramRowDtype (2=Q8_0_BLK32 DEFAULT)
    uint32_t row_stride_bytes;    // +0x030: 256 | 256 | 136 (DEFAULT) | 72
    uint32_t rows_per_4k_page;    // +0x034: 16  | 16  | 30  (DEFAULT) | 56
    uint64_t num_4k_pages;        // +0x038: 5333453ULL for Q8_0_BLK32 default
    uint64_t hash_seed_u64;       // +0x040
    uint64_t hash_base[16];       // +0x048..+0x0C7 (upstream ngram_heads_offsets)
    uint64_t hash_size[16];       // +0x0C8..+0x147 (upstream ngram_heads_vocab_sizes)
    uint64_t hash_p1[16];         // +0x148..+0x1C7 (upstream layer_multipliers m_0)
    uint64_t hash_p2[16];         // +0x1C8..+0x247 (upstream layer_multipliers m_1)
    uint64_t hash_p3[8];          // +0x248..+0x287 (trigram m_2 for heads 8..15)
    uint64_t hash_salt[16];       // +0x288..+0x307 (0 for upstream Qwen4)
    uint8_t  model_sha256[32];    // +0x308..+0x327
    uint8_t  engram_sha256[32];   // +0x328..+0x347
    uint32_t eos_token_id;        // +0x348: 248044 (_shift_right_ignore_eos pad/reset)
    uint32_t ple_conv_dilation;   // +0x34C: 3 (short_conv_state_len = 9)
    uint32_t header_crc32c;       // +0x350: CRC32C of [0x000..0x350)
    uint8_t  reserved[3244];      // +0x354..+0xFFF
};

static_assert(sizeof(EngramFileHeader) == 4096u);
static_assert(alignof(EngramFileHeader) == 64u);
static_assert(offsetof(EngramFileHeader, num_rows) == 0x010u);
static_assert(offsetof(EngramFileHeader, row_dtype) == 0x02Cu);
static_assert(offsetof(EngramFileHeader, row_stride_bytes) == 0x030u);
static_assert(offsetof(EngramFileHeader, rows_per_4k_page) == 0x034u);
static_assert(offsetof(EngramFileHeader, num_4k_pages) == 0x038u);
static_assert(offsetof(EngramFileHeader, hash_base) == 0x048u);
static_assert(offsetof(EngramFileHeader, hash_size) == 0x0C8u);
static_assert(offsetof(EngramFileHeader, hash_p1) == 0x148u);
static_assert(offsetof(EngramFileHeader, hash_p2) == 0x1C8u);
static_assert(offsetof(EngramFileHeader, hash_p3) == 0x248u);
static_assert(offsetof(EngramFileHeader, hash_salt) == 0x288u);
static_assert(offsetof(EngramFileHeader, model_sha256) == 0x308u);
static_assert(offsetof(EngramFileHeader, engram_sha256) == 0x328u);
static_assert(offsetof(EngramFileHeader, eos_token_id) == 0x348u);
static_assert(offsetof(EngramFileHeader, ple_conv_dilation) == 0x34Cu);
static_assert(offsetof(EngramFileHeader, header_crc32c) == 0x350u);
static_assert(offsetof(EngramFileHeader, reserved) == 0x354u);

constexpr uint32_t engram_row_stride(EngramRowDtype dtype) noexcept {
    switch (dtype) {
        case EngramRowDtype::BF16:
        case EngramRowDtype::FP16:
            return kEngramBf16RowStride;
        case EngramRowDtype::Q8_0_BLK32:
            return kEngramQ8RowStride;
        case EngramRowDtype::NVFP4_E2M1_E4M3:
            return kEngramNvfp4RowStride;
    }
    return 0u;
}

constexpr uint32_t engram_rows_per_page(EngramRowDtype dtype) noexcept {
    switch (dtype) {
        case EngramRowDtype::BF16:
        case EngramRowDtype::FP16:
            return kEngramBf16RowsPerPage;
        case EngramRowDtype::Q8_0_BLK32:
            return kEngramQ8RowsPerPage;
        case EngramRowDtype::NVFP4_E2M1_E4M3:
            return kEngramNvfp4RowsPerPage;
    }
    return 0u;
}

constexpr uint64_t engram_page_idx(uint64_t row_idx, uint32_t rows_per_4k_page) noexcept {
    return row_idx / static_cast<uint64_t>(rows_per_4k_page);
}

constexpr uint64_t engram_page_file_offset(uint64_t row_idx, uint32_t rows_per_4k_page) noexcept {
    return static_cast<uint64_t>(kEngramHeaderSize) +
           engram_page_idx(row_idx, rows_per_4k_page) * static_cast<uint64_t>(kPageAlignBytes);
}

constexpr uint32_t engram_byte_in_page(uint64_t row_idx,
                                       uint32_t rows_per_4k_page,
                                       uint32_t row_stride_bytes) noexcept {
    return static_cast<uint32_t>(row_idx % static_cast<uint64_t>(rows_per_4k_page)) * row_stride_bytes;
}

inline bool has_valid_engram_magic(const EngramFileHeader& hdr) noexcept {
    return std::memcmp(hdr.magic, kEngramMagic, sizeof(kEngramMagic)) == 0;
}

} // namespace qwen4
