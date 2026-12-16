#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// .q4k v1.2 Future-Proof Dual-Slab Binary Format
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.2 (4 KiB O_DIRECT + 64 KiB Planes)
// ============================================================================

inline constexpr char     kQ4kMagic[8]        = {'Q', '4', 'K', '0', '0', '0', '0', '1'};
inline constexpr uint16_t kQ4kVersionMajor    = 1u;
inline constexpr uint16_t kQ4kVersionMinor    = 2u;
inline constexpr uint32_t kQ4kHeaderSize      = 4096u;

// Q4kFileHeader.flags bit definitions
enum Q4kHeaderFlags : uint32_t {
    Q4K_FLAG_HAS_3P5           = 1u << 0,
    Q4K_FLAG_HAS_4P5           = 1u << 1,
    Q4K_FLAG_HAS_MTP           = 1u << 2,
    Q4K_FLAG_SYNTHETIC         = 1u << 3,
    Q4K_FLAG_HAS_SHA256        = 1u << 4,
    Q4K_FLAG_FP16_DENSE_SCL    = 1u << 5,
    Q4K_FLAG_SRC_BF16          = 1u << 6,
    Q4K_FLAG_SRC_FP8_BLOCK128  = 1u << 7,
};

// Q4kExpertSlotEntry.flags bit definitions
enum Q4kExpertSlotFlags : uint8_t {
    Q4K_SLOT_IS_QSA_LAYER          = 1u << 0,
    Q4K_SLOT_IMATRIX_PIN_CANDIDATE = 1u << 1,
    Q4K_SLOT_BOUNDARY_4P5_SEALED   = 1u << 2,
};

// Q4kDenseTensorDesc.dtype
enum class Q4kDenseDtype : uint8_t {
    FP32               = 0,
    FP16               = 1,
    NVFP4_NIB          = 2,
    E4M3_U8            = 3,
    FP16_PRESCALED_X16 = 4,
    Q8_0_INT8          = 5,
    Q8_0_FP16SCL       = 6,
};

// Q4kDenseTensorDesc.residency
enum class Q4kDenseResidency : uint8_t {
    PINNED_STATIC  = 0,
    MTP_HEAD       = 1,
    HOST_RAM_EMBED = 2,
};

// Section 0 — Q4kFileHeader (Offset 0x0000, exact 4,096 B)
struct alignas(64) Q4kFileHeader {
    char     magic[8];               // +0x000: "Q4K00001"
    uint16_t version_major;          // +0x008: 1
    uint16_t version_minor;          // +0x00A: 2
    uint32_t header_size;            // +0x00C: 4096
    uint32_t flags;                  // +0x010: Q4kHeaderFlags
    uint32_t vocab_size;             // +0x014: 248320
    uint32_t eos_token_id;           // +0x018: 248044 (PLE pad / segment reset)
    uint32_t hidden_dim;             // +0x01C: 2048
    uint32_t moe_inter;              // +0x020: 512
    uint32_t num_layers;             // +0x024: 40 (up to 64 for Qwen 4.x)
    uint32_t qsa_q_heads;            // +0x028: 16
    uint32_t qsa_kv_heads;           // +0x02C: 2
    uint32_t qsa_head_dim;           // +0x030: 256
    uint32_t qsa_rotary_dim;         // +0x034: 64 (partial M-RoPE [0..63], passthrough [64..255])
    uint32_t indexer_n_heads;        // +0x038: 4
    uint32_t indexer_head_dim;       // +0x03C: 128
    uint32_t indexer_budget;         // +0x040: 2048 tokens (= 512 blocks)
    uint32_t indexer_compress_ratio; // +0x044: 4
    uint32_t gdn_k_heads;            // +0x048: 16
    uint32_t gdn_v_heads;            // +0x04C: 32
    uint32_t gdn_head_dim;           // +0x050: 128
    uint32_t hyperconn_streams;      // +0x054: 4
    uint32_t hc_lowrank;             // +0x058: 256
    uint32_t ple_conv_dilation;      // +0x05C: 3 (short_conv_state_len = (4-1)*3 = 9)
    uint32_t experts_per_layer;      // +0x060: 256
    uint32_t top_k;                  // +0x064: 8
    uint32_t mtp_depth_default;      // +0x068: 2 (M=3 default; runtime A/B supports 1..3 -> M=2..4)
    uint32_t slot_4p5_bytes;         // +0x06C: 1773568 (0x1B1000 = 433 * 4096)
    uint32_t slot_3p5_bytes;         // +0x070: 1384448 (0x152000 = 338 * 4096)
    uint32_t total_routed_experts;   // +0x074: 10240 (or 256 for 1L)
    uint32_t slab_3p5_expert_count;  // +0x078: 9216 (L2..37 only; L0,L1,L38,L39 sealed 4.5-bpw HQ-3)
    uint32_t dense_tensor_count;     // +0x07C
    uint32_t mtp_tensor_count;       // +0x080
    uint32_t rope_theta_u32;         // +0x084: 10000000
    uint64_t layer_types_mask;       // +0x088: bit L: 0=linear_attn, 1=full_attn (0x0000008888888888ULL)
    uint64_t ple_layer_mask;         // +0x090: 0-indexed bit L: 1=has PLE (0x0000000000000002ULL for L1)
    uint64_t slot_index_offset;      // +0x098: 4096 (8 B-aligned, zero implicit padding)
    uint64_t slot_index_bytes;       // +0x0A0: 655360 (10240 * 64)
    uint64_t dense_manifest_offset;  // +0x0A8: 659456
    uint64_t dense_manifest_bytes;   // +0x0B0: 4 KiB-padded (N * 64)
    uint64_t pinned_static_offset;   // +0x0B8: 4 KiB-aligned
    uint64_t pinned_static_bytes;    // +0x0C0: <= 2,684,354,560 (2,560 MiB; NVFP4 ~1,440 MiB, Full Dense8 ~2,377 MiB)
    uint64_t mtp_head_offset;        // +0x0C8: 4 KiB-aligned
    uint64_t mtp_head_bytes;         // +0x0D0: <= 524,288,000 (500 MiB weights; 650 MiB VRAM incl. L10 QSA)
    uint64_t embed_table_offset;     // +0x0D8: 4 KiB-aligned
    uint64_t embed_table_bytes;      // +0x0E0: <= 1,017,118,720 (970 MiB FP16 host RAM)
    uint64_t slab_4p5_offset;        // +0x0E8: 4 KiB-aligned
    uint64_t slab_4p5_bytes;         // +0x0F0: 10240 * 1773568 = 18,161,336,320 (16.914 GiB)
    uint64_t slab_3p5_offset;        // +0x0F8: 4 KiB-aligned
    uint64_t slab_3p5_bytes;         // +0x100: 9216 * 1384448 = 12,759,072,768 (11.883 GiB)
    uint8_t  model_sha256[32];       // +0x108: SHA-256 over Sections 3..7
    uint8_t  engram_sha256[32];      // +0x128: binds .q4k to .engram
    uint32_t header_crc32c;          // +0x148: CRC32C of bytes [0x000..0x148)
    uint8_t  reserved[3764];         // +0x14C..0xFFF: zero-padded to exact 4,096 B
};

static_assert(sizeof(Q4kFileHeader) == 4096u);
static_assert(alignof(Q4kFileHeader) == 64u);
static_assert(offsetof(Q4kFileHeader, version_major) == 0x008u);
static_assert(offsetof(Q4kFileHeader, version_minor) == 0x00Au);
static_assert(offsetof(Q4kFileHeader, eos_token_id) == 0x018u);
static_assert(offsetof(Q4kFileHeader, qsa_rotary_dim) == 0x034u);
static_assert(offsetof(Q4kFileHeader, hc_lowrank) == 0x058u);
static_assert(offsetof(Q4kFileHeader, ple_conv_dilation) == 0x05Cu);
static_assert(offsetof(Q4kFileHeader, slot_4p5_bytes) == 0x06Cu);
static_assert(offsetof(Q4kFileHeader, slot_3p5_bytes) == 0x070u);
static_assert(offsetof(Q4kFileHeader, slab_3p5_expert_count) == 0x078u);
static_assert(offsetof(Q4kFileHeader, rope_theta_u32) == 0x084u);
static_assert(offsetof(Q4kFileHeader, layer_types_mask) == 0x088u);
static_assert(offsetof(Q4kFileHeader, ple_layer_mask) == 0x090u);
static_assert(offsetof(Q4kFileHeader, slot_index_offset) == 0x098u);
static_assert(offsetof(Q4kFileHeader, model_sha256) == 0x108u);
static_assert(offsetof(Q4kFileHeader, engram_sha256) == 0x128u);
static_assert(offsetof(Q4kFileHeader, header_crc32c) == 0x148u);
static_assert(offsetof(Q4kFileHeader, reserved) == 0x14Cu);

// Section 1 — Q4kExpertSlotEntry (exact 64 B; 10,240 entries = 655,360 B = 160 * 4 KiB)
struct alignas(64) Q4kExpertSlotEntry {
    uint64_t file_offset_4p5;   // +0x00: 4 KiB-aligned offset in .q4k
    uint64_t file_offset_3p5;   // +0x08: 4 KiB-aligned offset (0 if BOUNDARY_4P5_SEALED)
    uint32_t crc32c_4p5;        // +0x10
    uint32_t crc32c_3p5;        // +0x14: 0 if BOUNDARY_4P5_SEALED
    uint16_t layer_id;          // +0x18: 0..39
    uint16_t expert_id;         // +0x1A: 0..255
    uint16_t imatrix_priority;  // +0x1C
    uint8_t  flags;             // +0x1E: Q4kExpertSlotFlags
    uint8_t  sealed_format_id;  // +0x1F: immutable HQ-1 (0=NVFP4_4_5BPW, 1=Q3_SYM_E4M3)
    uint64_t reserved[4];       // +0x20..+0x3F
};

static_assert(sizeof(Q4kExpertSlotEntry) == 64u);
static_assert(alignof(Q4kExpertSlotEntry) == 64u);
static_assert(offsetof(Q4kExpertSlotEntry, file_offset_4p5) == 0x00u);
static_assert(offsetof(Q4kExpertSlotEntry, file_offset_3p5) == 0x08u);
static_assert(offsetof(Q4kExpertSlotEntry, crc32c_4p5) == 0x10u);
static_assert(offsetof(Q4kExpertSlotEntry, crc32c_3p5) == 0x14u);
static_assert(offsetof(Q4kExpertSlotEntry, layer_id) == 0x18u);
static_assert(offsetof(Q4kExpertSlotEntry, expert_id) == 0x1Au);
static_assert(offsetof(Q4kExpertSlotEntry, imatrix_priority) == 0x1Cu);
static_assert(offsetof(Q4kExpertSlotEntry, flags) == 0x1Eu);
static_assert(offsetof(Q4kExpertSlotEntry, sealed_format_id) == 0x1Fu);
static_assert(offsetof(Q4kExpertSlotEntry, reserved) == 0x20u);

// Section 2 — Q4kDenseTensorDesc (exact 64 B, 4 KiB-padded section)
struct alignas(64) Q4kDenseTensorDesc {
    uint32_t tensor_id;          // +0x00
    uint16_t layer_id;           // +0x04
    uint16_t sub_idx;            // +0x06
    uint8_t  dtype;              // +0x08: Q4kDenseDtype
    uint8_t  residency;          // +0x09: Q4kDenseResidency
    uint16_t pad0;               // +0x0A
    uint32_t dim0;               // +0x0C
    uint32_t dim1;               // +0x10
    uint32_t dim2;               // +0x14
    uint32_t pad1[2];            // +0x18..+0x1F
    uint64_t section_rel_offset; // +0x20
    uint64_t byte_size;          // +0x28
    uint32_t crc32c;             // +0x30
    float    tensor_scale;       // +0x34: two-level NVFP4 tensor_scale (0.0f = legacy 1.0f)
    uint64_t reserved;           // +0x38
};

static_assert(sizeof(Q4kDenseTensorDesc) == 64u);
static_assert(alignof(Q4kDenseTensorDesc) == 64u);
static_assert(offsetof(Q4kDenseTensorDesc, dtype) == 0x08u);
static_assert(offsetof(Q4kDenseTensorDesc, residency) == 0x09u);
static_assert(offsetof(Q4kDenseTensorDesc, dim0) == 0x0Cu);
static_assert(offsetof(Q4kDenseTensorDesc, section_rel_offset) == 0x20u);
static_assert(offsetof(Q4kDenseTensorDesc, byte_size) == 0x28u);
static_assert(offsetof(Q4kDenseTensorDesc, crc32c) == 0x30u);
static_assert(offsetof(Q4kDenseTensorDesc, tensor_scale) == 0x34u);
static_assert(offsetof(Q4kDenseTensorDesc, reserved) == 0x38u);

inline float q4k_effective_tensor_scale(float ts) noexcept {
    return (ts == 0.0f) ? 1.0f : ts;
}

// Section 6 — Planar 4.5-bpw NVFP4 Expert Slot (exact 1,773,568 B = 0x1B1000 = 433 * 4 KiB)
struct alignas(64) Q4Nvfp4MetaTail {
    float    tensor_scale[3]; // +0x000: [gate, up, down]
    uint32_t fmt_id;          // +0x00C: 0 (NVFP4_4_5BPW)
    uint32_t crc32c;          // +0x010: CRC32C of weight+scale planes
    uint8_t  pad[4076];       // +0x014..+0xFFF
};

static_assert(sizeof(Q4Nvfp4MetaTail) == 4096u);
static_assert(offsetof(Q4Nvfp4MetaTail, fmt_id) == 0x00Cu);
static_assert(offsetof(Q4Nvfp4MetaTail, crc32c) == 0x010u);

struct alignas(4096) Q4Nvfp4ExpertSlot {
    uint8_t         gate_nib[524288]; // +0x000000: [512, 2048/2] e2m1 (64 KiB aligned)
    uint8_t         up_nib[524288];   // +0x080000: [512, 2048/2] e2m1 (contiguous gate_up)
    uint8_t         down_nib[524288]; // +0x100000: [2048, 512/2] e2m1
    uint8_t         gate_scl[65536];  // +0x180000: [512, 2048/16] planar 1 B e4m3fn
    uint8_t         up_scl[65536];    // +0x190000: [512, 2048/16] contiguous gate_up_scl
    uint8_t         down_scl[65536];  // +0x1A0000: [2048, 512/16] planar 1 B e4m3fn
    Q4Nvfp4MetaTail meta_tail;        // +0x1B0000: 4,096 B metadata tail
};

static_assert(sizeof(Q4Nvfp4ExpertSlot) == kSlot4p5Bytes);
static_assert(alignof(Q4Nvfp4ExpertSlot) == kPageAlignBytes);
static_assert(offsetof(Q4Nvfp4ExpertSlot, gate_nib) == 0x000000u);
static_assert(offsetof(Q4Nvfp4ExpertSlot, up_nib)   == 0x080000u);
static_assert(offsetof(Q4Nvfp4ExpertSlot, down_nib) == 0x100000u);
static_assert(offsetof(Q4Nvfp4ExpertSlot, gate_scl) == 0x180000u);
static_assert(offsetof(Q4Nvfp4ExpertSlot, up_scl)   == 0x190000u);
static_assert(offsetof(Q4Nvfp4ExpertSlot, down_scl) == 0x1A0000u);
static_assert(offsetof(Q4Nvfp4ExpertSlot, meta_tail) == 0x1B0000u);
static_assert((offsetof(Q4Nvfp4ExpertSlot, up_nib)   % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Nvfp4ExpertSlot, down_nib) % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Nvfp4ExpertSlot, gate_scl) % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Nvfp4ExpertSlot, up_scl)   % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Nvfp4ExpertSlot, down_scl) % kPlaneAlignBytes) == 0u);

// Section 7 — Planar 3.5-bpw Q3_SYM_E4M3 Cold Expert Slot (exact 1,384,448 B = 0x152000 = 338 * 4 KiB)
struct alignas(64) Q4Cold3p5MetaTail {
    float    tensor_scale[3]; // +0x000: [gate, up, down]
    float    mag_lut[4];      // +0x00C: {0.0f, 0.25f, 0.5625f, 1.0f} (DEAD_ENDS #66)
    uint32_t fmt_id;          // +0x01C: 1 (Q3_SYM_E4M3)
    uint32_t crc32c;          // +0x020: CRC32C of weight+scale planes
    uint8_t  pad[8156];       // +0x024..+0x1FFF
};

static_assert(sizeof(Q4Cold3p5MetaTail) == 8192u);
static_assert(offsetof(Q4Cold3p5MetaTail, mag_lut) == 0x00Cu);
static_assert(offsetof(Q4Cold3p5MetaTail, fmt_id) == 0x01Cu);
static_assert(offsetof(Q4Cold3p5MetaTail, crc32c) == 0x020u);

struct alignas(4096) Q4Cold3p5ExpertSlot {
    uint8_t           gate_qlo[262144]; // +0x000000: [512, 2048/4] 2-bit mag (4 w/B)
    uint8_t           up_qlo[262144];   // +0x040000: [512, 2048/4] contiguous gate_up_qlo
    uint8_t           down_qlo[262144]; // +0x080000: [2048, 512/4] 2-bit mag
    uint8_t           gate_qhi[131072]; // +0x0C0000: [512, 2048/8] 1-bit sign (8 w/B)
    uint8_t           up_qhi[131072];   // +0x0E0000: [512, 2048/8] contiguous gate_up_qhi
    uint8_t           down_qhi[131072]; // +0x100000: [2048, 512/8] 1-bit sign
    uint8_t           gate_scl[65536];  // +0x120000: [512, 2048/16] planar 1 B e4m3fn
    uint8_t           up_scl[65536];    // +0x130000: [512, 2048/16] contiguous gate_up_scl
    uint8_t           down_scl[65536];  // +0x140000: [2048, 512/16] planar 1 B e4m3fn
    Q4Cold3p5MetaTail meta_tail;        // +0x150000: 8,192 B metadata tail
};

static_assert(sizeof(Q4Cold3p5ExpertSlot) == kSlot3p5Bytes);
static_assert(alignof(Q4Cold3p5ExpertSlot) == kPageAlignBytes);
static_assert(offsetof(Q4Cold3p5ExpertSlot, gate_qlo)  == 0x000000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, up_qlo)    == 0x040000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, down_qlo)  == 0x080000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, gate_qhi)  == 0x0C0000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, up_qhi)    == 0x0E0000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, down_qhi)  == 0x100000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, gate_scl)  == 0x120000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, up_scl)    == 0x130000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, down_scl)  == 0x140000u);
static_assert(offsetof(Q4Cold3p5ExpertSlot, meta_tail) == 0x150000u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, up_qlo)   % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, down_qlo) % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, gate_qhi) % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, up_qhi)   % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, down_qhi) % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, gate_scl) % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, up_scl)   % kPlaneAlignBytes) == 0u);
static_assert((offsetof(Q4Cold3p5ExpertSlot, down_scl) % kPlaneAlignBytes) == 0u);

inline bool has_valid_q4k_magic(const Q4kFileHeader& hdr) noexcept {
    return std::memcmp(hdr.magic, kQ4kMagic, sizeof(kQ4kMagic)) == 0;
}

inline Q4Error validate_q4k_slot_entry(const Q4kExpertSlotEntry& entry,
                                       uint32_t num_layers = kNumLayers) noexcept {
    const bool is_sealed_bnd = (entry.flags & Q4K_SLOT_BOUNDARY_4P5_SEALED) != 0u;
    const Q4Error hq1 = validate_hq1_seal(entry.layer_id, entry.sealed_format_id, is_sealed_bnd, num_layers);
    if (hq1 != Q4Error::OK) {
        return hq1;
    }
    if (is_sealed_bnd && (entry.file_offset_3p5 != 0ULL || entry.crc32c_3p5 != 0u)) {
        return Q4Error::BOUNDARY_FORMAT_VIOLATION;
    }
    return Q4Error::OK;
}

} // namespace qwen4
