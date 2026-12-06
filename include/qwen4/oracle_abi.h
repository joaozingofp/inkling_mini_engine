#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// Golden Fixture (.q4fx v1) & Routing Trace (.q4rtr v1) Binary ABI
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.5
// ============================================================================

inline constexpr char     kQ4fxMagic[8]      = {'Q', '4', 'F', 'X', '0', '0', '0', '1'};
inline constexpr uint32_t kQ4fxVersion       = 1u;
inline constexpr uint64_t kQ4fxHeaderBytes   = 128ULL;

inline constexpr char     kQ4rtrMagic[8]     = {'Q', '4', 'R', 'T', '0', '0', '0', '1'};
inline constexpr uint32_t kQ4rtrVersion      = 1u;
inline constexpr uint64_t kQ4rtrHeaderBytes  = 128ULL;

enum class Q4fxDtype : uint32_t {
    FP32   = 0,
    FP16   = 1,
    BF16   = 2,
    INT32  = 3,
    UINT32 = 4,
    UINT8  = 5,
    INT8   = 6,
    FP64   = 7,
};

enum Q4fxFlags : uint32_t {
    Q4FX_FLAG_SYNTHETIC  = 1u << 0,
    Q4FX_FLAG_HYBRID_Q3  = 1u << 1,
    Q4FX_FLAG_HAS_MTP    = 1u << 2,
    Q4FX_FLAG_HAS_ENGRAM = 1u << 3,
};

// .q4fx v1 File Header (exact 128 B)
struct alignas(64) Q4fxHeader {
    char     magic[8];          // +0x00: "Q4FX0001"
    uint32_t version;           // +0x08: 1
    uint32_t flags;             // +0x0C: Q4fxFlags
    uint8_t  model_sha256[32];  // +0x10
    uint8_t  engram_sha256[32]; // +0x30
    uint64_t rng_seed_u64;      // +0x50
    uint64_t manifest_offset;   // +0x58: 128
    uint32_t num_tensors;       // +0x60
    uint32_t seq_len;           // +0x64
    uint32_t decode_steps;      // +0x68
    uint32_t vocab_size;        // +0x6C: 248320
    uint32_t num_layers;        // +0x70: 40 (or 1 for 1L fixture)
    uint32_t mtp_depth;         // +0x74
    uint32_t header_crc32c;     // +0x78: CRC32C of [0x00..0x78)
    uint32_t reserved;          // +0x7C: 0
};

static_assert(sizeof(Q4fxHeader) == 128u);
static_assert(alignof(Q4fxHeader) == 64u);
static_assert(offsetof(Q4fxHeader, version) == 0x08u);
static_assert(offsetof(Q4fxHeader, model_sha256) == 0x10u);
static_assert(offsetof(Q4fxHeader, engram_sha256) == 0x30u);
static_assert(offsetof(Q4fxHeader, rng_seed_u64) == 0x50u);
static_assert(offsetof(Q4fxHeader, manifest_offset) == 0x58u);
static_assert(offsetof(Q4fxHeader, num_tensors) == 0x60u);
static_assert(offsetof(Q4fxHeader, vocab_size) == 0x6Cu);
static_assert(offsetof(Q4fxHeader, num_layers) == 0x70u);
static_assert(offsetof(Q4fxHeader, mtp_depth) == 0x74u);
static_assert(offsetof(Q4fxHeader, header_crc32c) == 0x78u);
static_assert(offsetof(Q4fxHeader, reserved) == 0x7Cu);

// .q4fx v1 Tensor Manifest Entry (exact 128 B; payloads 64 B-aligned)
struct alignas(64) Q4fxTensorEntry {
    char     name[64];          // +0x00: null-terminated UTF-8 tensor name
    uint64_t data_offset;       // +0x40: 64 B-aligned file offset
    uint64_t data_bytes;        // +0x48: exact payload bytes
    uint32_t dtype;             // +0x50: Q4fxDtype
    uint32_t ndim;              // +0x54: 1..4
    uint32_t shape[4];          // +0x58..+0x67
    uint32_t layer_id;          // +0x68: 0..39, 40=MTP, 0xFFFFFFFF=global
    uint32_t step_idx;          // +0x6C: decode step index
    uint32_t payload_crc32c;    // +0x70: CRC32C of [data_offset .. data_offset + data_bytes)
    uint32_t reserved[3];       // +0x74..+0x7F
};

static_assert(sizeof(Q4fxTensorEntry) == 128u);
static_assert(alignof(Q4fxTensorEntry) == 64u);
static_assert(offsetof(Q4fxTensorEntry, data_offset) == 0x40u);
static_assert(offsetof(Q4fxTensorEntry, data_bytes) == 0x48u);
static_assert(offsetof(Q4fxTensorEntry, dtype) == 0x50u);
static_assert(offsetof(Q4fxTensorEntry, ndim) == 0x54u);
static_assert(offsetof(Q4fxTensorEntry, shape) == 0x58u);
static_assert(offsetof(Q4fxTensorEntry, layer_id) == 0x68u);
static_assert(offsetof(Q4fxTensorEntry, step_idx) == 0x6Cu);
static_assert(offsetof(Q4fxTensorEntry, payload_crc32c) == 0x70u);
static_assert(offsetof(Q4fxTensorEntry, reserved) == 0x74u);

// .q4rtr v1 Routing Trace Header (exact 128 B)
struct alignas(64) Q4rtrHeader {
    char     magic[8];          // +0x00: "Q4RT0001"
    uint32_t version;           // +0x08: 1
    uint32_t flags;             // +0x0C
    uint8_t  model_sha256[32];  // +0x10
    uint32_t num_tokens;        // +0x30
    uint32_t num_layers;        // +0x34: 40
    uint32_t top_k;             // +0x38: 8
    uint32_t experts_per_layer; // +0x3C: 256
    uint32_t record_bytes;      // +0x40: 32
    uint32_t token_meta_bytes;  // +0x44: 80
    uint64_t records_offset;    // +0x48: 128
    uint64_t token_meta_offset; // +0x50: align64(128 + N * num_layers * 32)
    uint64_t engram_num_rows;   // +0x58: 160003584ULL
    uint32_t header_crc32c;     // +0x60: CRC32C of [0x00..0x60)
    uint8_t  reserved[28];      // +0x64..+0x7F
};

static_assert(sizeof(Q4rtrHeader) == 128u);
static_assert(alignof(Q4rtrHeader) == 64u);
static_assert(offsetof(Q4rtrHeader, model_sha256) == 0x10u);
static_assert(offsetof(Q4rtrHeader, num_tokens) == 0x30u);
static_assert(offsetof(Q4rtrHeader, num_layers) == 0x34u);
static_assert(offsetof(Q4rtrHeader, top_k) == 0x38u);
static_assert(offsetof(Q4rtrHeader, experts_per_layer) == 0x3Cu);
static_assert(offsetof(Q4rtrHeader, record_bytes) == 0x40u);
static_assert(offsetof(Q4rtrHeader, token_meta_bytes) == 0x44u);
static_assert(offsetof(Q4rtrHeader, records_offset) == 0x48u);
static_assert(offsetof(Q4rtrHeader, token_meta_offset) == 0x50u);
static_assert(offsetof(Q4rtrHeader, engram_num_rows) == 0x58u);
static_assert(offsetof(Q4rtrHeader, header_crc32c) == 0x60u);
static_assert(offsetof(Q4rtrHeader, reserved) == 0x64u);

// .q4rtr v1 Per-Layer Routing Record (exact 32 B)
struct alignas(4) Q4rtrLayerRecord {
    uint8_t  expert_id[8];      // +0x00: Top-8 routed expert IDs (0..255)
    uint16_t weight_fp16[8];    // +0x08: Top-8 normalized FP16 router weights
    uint8_t  layer_id;          // +0x18: 0..39
    uint8_t  layer_type;        // +0x19: 0=linear_attn (GDN), 1=full_attn (QSA)
    uint16_t flags;             // +0x1A
    float    router_entropy;    // +0x1C
};

static_assert(sizeof(Q4rtrLayerRecord) == 32u);
static_assert(offsetof(Q4rtrLayerRecord, expert_id) == 0x00u);
static_assert(offsetof(Q4rtrLayerRecord, weight_fp16) == 0x08u);
static_assert(offsetof(Q4rtrLayerRecord, layer_id) == 0x18u);
static_assert(offsetof(Q4rtrLayerRecord, layer_type) == 0x19u);
static_assert(offsetof(Q4rtrLayerRecord, flags) == 0x1Au);
static_assert(offsetof(Q4rtrLayerRecord, router_entropy) == 0x1Cu);

// .q4rtr v1 Per-Token Metadata Record (exact 80 B)
struct alignas(4) Q4rtrTokenMeta {
    uint32_t token_id;          // +0x00
    uint32_t seq_pos;           // +0x04
    uint16_t domain_id;         // +0x08
    uint8_t  phase;             // +0x0A: 0=prefill, 1=decode
    uint8_t  mtp_accepted_len;  // +0x0B
    uint32_t pad0;              // +0x0C
    uint32_t engram_rows[16];   // +0x10..+0x4F: 8 bigram + 8 trigram row indices
};

static_assert(sizeof(Q4rtrTokenMeta) == 80u);
static_assert(offsetof(Q4rtrTokenMeta, token_id) == 0x00u);
static_assert(offsetof(Q4rtrTokenMeta, seq_pos) == 0x04u);
static_assert(offsetof(Q4rtrTokenMeta, domain_id) == 0x08u);
static_assert(offsetof(Q4rtrTokenMeta, phase) == 0x0Au);
static_assert(offsetof(Q4rtrTokenMeta, mtp_accepted_len) == 0x0Bu);
static_assert(offsetof(Q4rtrTokenMeta, pad0) == 0x0Cu);
static_assert(offsetof(Q4rtrTokenMeta, engram_rows) == 0x10u);

inline bool has_valid_q4fx_magic(const Q4fxHeader& hdr) noexcept {
    return std::memcmp(hdr.magic, kQ4fxMagic, sizeof(kQ4fxMagic)) == 0;
}

inline bool has_valid_q4rtr_magic(const Q4rtrHeader& hdr) noexcept {
    return std::memcmp(hdr.magic, kQ4rtrMagic, sizeof(kQ4rtrMagic)) == 0;
}

} // namespace qwen4
