#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/kv_page_abi.h"

namespace qwen4 {

// ============================================================================
// .kvc v2 Cartridge A/B Manifest ABI (chattr +C / FS_NOCOW_FL)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.4 & DEAD_ENDS.md #46, #47
// ============================================================================

inline constexpr char     kKvcMagic[8]           = {'K', 'V', 'C', '0', '0', '0', '0', '2'};
inline constexpr uint32_t kKvcVersion            = 2u;
inline constexpr uint32_t kKvcHeaderSize         = 4096u;
inline constexpr uint64_t kKvcHeaderAOffset      = 0x0000ULL;
inline constexpr uint64_t kKvcHeaderBOffset      = 0x1000ULL;

inline constexpr uint64_t kKvcGdnFp32StateBytes  = 62914560ULL; // 60.000 MiB (30 * 32 * 128 * 128 * 4 B)
inline constexpr uint64_t kKvcGdnConv1dBytes     = 3932160ULL;  // 3.750 MiB committed 30L conv1d
inline constexpr uint64_t kKvcEngramConv1dBytes  = 294912ULL;   // 288 KiB (9 * 8192 * 4 B = 72 * 4 KiB)
inline constexpr uint64_t kKvcQsaIdxTailBytes    = kQsaIdxTailAlignedBytes; // 24,576 B (6 * 4 KiB)
inline constexpr uint32_t kKvcNumPayloadSections = 7u;

static_assert(kKvcGdnFp32StateBytes == uint64_t(kNumGdnLayers) * kGdnVHeads * kGdnHeadDim * kGdnHeadDim * 4ULL);
static_assert(kKvcEngramConv1dBytes == uint64_t(kPleShortConvStateLen) * 8192ULL * 4ULL);
static_assert((kKvcEngramConv1dBytes % kPageAlignBytes) == 0ULL);
static_assert((kKvcQsaIdxTailBytes % kPageAlignBytes) == 0ULL);

enum class KvcSectionIndex : uint32_t {
    GDN_FP32_STATE = 0u,
    GDN_CONV1D     = 1u,
    ENGRAM_CONV1D  = 2u,
    TOKEN_IDS      = 3u,
    QSA_INDEXER    = 4u,
    QSA_KV         = 5u,
    QSA_IDX_TAIL   = 6u,
};

// Exact 4,096 B A/B Manifest Header written at 0x0000 (A) and 0x1000 (B)
struct alignas(64) KvcV2ManifestHeader {
    char     magic[8];                                // +0x000: "KVC00002"
    uint32_t version;                                 // +0x008: 2
    uint32_t flags;                                   // +0x00C: 0
    uint64_t generation_seq;                          // +0x010: monotonic A/B toggle
    uint8_t  model_sha256[32];                        // +0x018: must match Q4kFileHeader.model_sha256
    uint8_t  engram_sha256[32];                       // +0x038: must match EngramFileHeader.engram_sha256
    uint8_t  adapter_sha256[32];                      // +0x058: 0 for base; prevents adapter/KV mismatch (#47)
    uint32_t seq_len;                                 // +0x078: 0..264192
    uint32_t num_gdn_layers;                          // +0x07C: 30
    uint32_t num_qsa_layers;                          // +0x080: 11 (10 main + 1 MTP; or 10 if MTP disabled)
    uint32_t qsa_block_size;                          // +0x084: 4
    uint32_t qsa_page_tokens;                         // +0x088: 64
    uint32_t pad0;                                    // +0x08C: 0
    uint64_t gdn_fp32_state_offset;                   // +0x090: 4 KiB-aligned (60.000 MiB committed S_commit)
    uint64_t gdn_fp32_state_bytes;                    // +0x098: 62,914,560
    uint64_t gdn_conv1d_offset;                       // +0x0A0: 4 KiB-aligned (3.750 MiB committed 30L conv1d)
    uint64_t gdn_conv1d_bytes;                        // +0x0A8: 3,932,160
    uint64_t engram_conv1d_offset;                    // +0x0B0: 4 KiB-aligned (288 KiB L1 PLE K=4 d=3 conv1d)
    uint64_t engram_conv1d_bytes;                     // +0x0B8: 294,912 (72 * 4 KiB)
    uint64_t token_ids_offset;                        // +0x0C0: 4 KiB-aligned (uint32_t[seq_len])
    uint64_t token_ids_bytes;                         // +0x0C8: align4k(seq_len * 4)
    uint64_t qsa_indexer_offset;                      // +0x0D0: 4 KiB-aligned (11 QSA layers)
    uint64_t qsa_indexer_bytes;                       // +0x0D8
    uint64_t qsa_kv_offset;                           // +0x0E0: 4 KiB-aligned (11 QSA layers)
    uint64_t qsa_kv_bytes;                            // +0x0E8
    uint64_t qsa_idx_tail_offset;                     // +0x0F0: 4 KiB-aligned (24 KiB 11-layer partial-block tail)
    uint64_t qsa_idx_tail_bytes;                      // +0x0F8: 24,576 (6 * 4 KiB)
    uint32_t payload_crc32c[kKvcNumPayloadSections];  // +0x100..+0x11B: per-section CRC32C
    uint32_t header_crc32c;                           // +0x11C: CRC32C of [0x000..0x11C)
    uint8_t  reserved[3808];                          // +0x120..+0xFFF
};

static_assert(sizeof(KvcV2ManifestHeader) == kKvcHeaderSize);
static_assert(alignof(KvcV2ManifestHeader) == 64u);
static_assert(offsetof(KvcV2ManifestHeader, version) == 0x008u);
static_assert(offsetof(KvcV2ManifestHeader, generation_seq) == 0x010u);
static_assert(offsetof(KvcV2ManifestHeader, model_sha256) == 0x018u);
static_assert(offsetof(KvcV2ManifestHeader, engram_sha256) == 0x038u);
static_assert(offsetof(KvcV2ManifestHeader, adapter_sha256) == 0x058u);
static_assert(offsetof(KvcV2ManifestHeader, seq_len) == 0x078u);
static_assert(offsetof(KvcV2ManifestHeader, num_qsa_layers) == 0x080u);
static_assert(offsetof(KvcV2ManifestHeader, gdn_fp32_state_offset) == 0x090u);
static_assert(offsetof(KvcV2ManifestHeader, engram_conv1d_offset) == 0x0B0u);
static_assert(offsetof(KvcV2ManifestHeader, qsa_idx_tail_offset) == 0x0F0u);
static_assert(offsetof(KvcV2ManifestHeader, payload_crc32c) == 0x100u);
static_assert(offsetof(KvcV2ManifestHeader, header_crc32c) == 0x11Cu);
static_assert(offsetof(KvcV2ManifestHeader, reserved) == 0x120u);

inline bool has_valid_kvc_magic(const KvcV2ManifestHeader& h) noexcept {
    return std::memcmp(h.magic, kKvcMagic, sizeof(kKvcMagic)) == 0 && h.version == kKvcVersion;
}

} // namespace qwen4
