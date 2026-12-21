#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// QSA Native NVFP4 KV Page & FP8 Block-4 Indexer Page ABI (11 QSA Layers)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.6 (0..9 Main + 10 MTP)
// ZERO TurboQuant / ZERO FWHT
// ============================================================================

inline constexpr uint32_t kQsaSlabBytes              = 2u * 1024u * 1024u; // 2 MiB slabs
inline constexpr uint32_t kQsaBlockTokens            = 4u;                 // 4 tokens per KV/indexer block
inline constexpr uint32_t kQsaKvPageTokens           = 64u;                // 16 blocks * 4 tokens
inline constexpr uint32_t kQsaKvBlocksPerPage        = kQsaKvPageTokens / kQsaBlockTokens; // 16
inline constexpr uint32_t kQsaKvBlock4Bytes          = 1152u;              // 9 * 128 B
inline constexpr uint32_t kQsaKvPageBytes            = 36864u;             // 16 * 2 * 1152 = 36.0 KiB
inline constexpr uint32_t kQsaKvPagesPerSlab         = 56u;                // floor(2 MiB / 36 KiB) = 56
inline constexpr uint32_t kQsaMaxSeqLen              = 264192u;            // 4,128 * 64 tokens
inline constexpr uint32_t kQsaKvMaxPagesPerLayer     = 4128u;              // 264,192 / 64

// QSA NVFP4 KV slab budgets
inline constexpr uint32_t kQsaKvSlabsMain32k         = 92u;  // 184 MiB (10 main QSA layers @ 32k)
inline constexpr uint32_t kQsaKvSlabsMain264k        = 738u; // 1,476 MiB (10 main QSA layers @ 264k)
inline constexpr uint32_t kQsaKvSlabsMtp264k         = 74u;  // 148 MiB (1 MTP QSA layer 10 @ 264k)
inline constexpr uint32_t kQsaKvSlabsAll32k          = 101u; // 202 MiB (11 QSA layers 0..9+MTP @ 32k: ceil(11*512/56))
inline constexpr uint32_t kQsaKvSlabsAll264k         = 811u; // 1,622 MiB (11 QSA layers 0..9+MTP @ 264k: ceil(11*4128/56))

// QSA FP8 Block-4 Indexer page constants (512 blocks = 2,048 tokens/page, 65 KiB/page)
inline constexpr uint32_t kQsaIdxBlocksPerPage       = 512u;
inline constexpr uint32_t kQsaIdxTokensPerPage       = kQsaIdxBlocksPerPage * kQsaBlockTokens; // 2,048
inline constexpr uint32_t kQsaIdxPageBytes           = 66560u; // 65 KiB = 512*128 B FP8 + 512*2 B FP16 scales
inline constexpr uint32_t kQsaIdxPagesPerSlab        = 31u;    // floor(2 MiB / 65 KiB) = 31
inline constexpr uint32_t kQsaIdxMaxPagesPerLayer    = 129u;   // ceil(264,192 / 2,048) = 129

// QSA FP8 Indexer slab budgets
inline constexpr uint32_t kQsaIdxSlabsMain32k        = 6u;   // 12 MiB
inline constexpr uint32_t kQsaIdxSlabsMain264k       = 42u;  // 84 MiB (42 * 31 = 1,302 >= 1,290 pages)
inline constexpr uint32_t kQsaIdxSlabsMtp264k        = 5u;   // 10 MiB (5 * 31 = 155 >= 129 pages)
inline constexpr uint32_t kQsaIdxSlabsAll32k         = 6u;   // 12 MiB (6 * 31 = 186 >= 176 pages)
inline constexpr uint32_t kQsaIdxSlabsAll264k        = 46u;  // 92 MiB (46 * 31 = 1,426 >= 1,419 pages)

// Partial-block FP32 k_idx tail (11 layers * 4 tokens * 128 dims * 4 B = 22,528 B -> 24 KiB aligned)
inline constexpr uint32_t kQsaIdxTailRawBytes        = kNumTotalQsaLayers * kQsaBlockTokens * kIndexerHeadDim * 4u; // 22,528
inline constexpr uint32_t kQsaIdxTailAlignedBytes    = 24576u; // 6 * 4 KiB

static_assert(kQsaKvPageBytes == kQsaKvBlocksPerPage * kQsaKvHeads * kQsaKvBlock4Bytes);
static_assert(kQsaKvPagesPerSlab * kQsaKvPageBytes <= kQsaSlabBytes);
static_assert((kQsaKvPagesPerSlab + 1u) * kQsaKvPageBytes > kQsaSlabBytes);
static_assert(kQsaKvMaxPagesPerLayer * kQsaKvPageTokens == kQsaMaxSeqLen);
static_assert(kQsaIdxPagesPerSlab * kQsaIdxPageBytes <= kQsaSlabBytes);
static_assert((kQsaIdxPagesPerSlab + 1u) * kQsaIdxPageBytes > kQsaSlabBytes);
static_assert(kQsaIdxSlabsMain264k * kQsaIdxPagesPerSlab >= kNumMainQsaLayers * kQsaIdxMaxPagesPerLayer);
static_assert(kQsaIdxSlabsMtp264k * kQsaIdxPagesPerSlab >= kQsaIdxMaxPagesPerLayer);
static_assert(kQsaKvSlabsAll264k * kQsaKvPagesPerSlab >= kNumTotalQsaLayers * kQsaKvMaxPagesPerLayer);
static_assert(kQsaIdxSlabsAll264k * kQsaIdxPagesPerSlab >= kNumTotalQsaLayers * kQsaIdxMaxPagesPerLayer);
static_assert(kQsaKvSlabsAll32k * kQsaKvPagesPerSlab >= kNumTotalQsaLayers * 512u);
static_assert(kQsaIdxSlabsAll32k * kQsaIdxPagesPerSlab >= kNumTotalQsaLayers * 16u);
static_assert(kQsaIdxTailRawBytes == 22528u);
static_assert(align_up(kQsaIdxTailRawBytes, kPageAlignBytes) == kQsaIdxTailAlignedBytes);

// Native NVFP4 KV Block-4 (1,152 B = 9 * 128 B per 4-token block x 1 KV head)
struct alignas(64) Q4QsaKvBlock4 {
    uint8_t k_nib[kQsaBlockTokens][128u]; // +0x000 (512 B): 4 tokens x 256 nibbles (8 uvec4/token)
    uint8_t v_nib[kQsaBlockTokens][128u]; // +0x200 (512 B): 4 tokens x 256 nibbles (8 uvec4/token)
    uint8_t k_scl[kQsaBlockTokens][16u];  // +0x400 (64 B):  4 tokens x 16 e4m3fn block-16 scales
    uint8_t v_scl[kQsaBlockTokens][16u];  // +0x440 (64 B):  4 tokens x 16 e4m3fn block-16 scales
};

static_assert(sizeof(Q4QsaKvBlock4) == kQsaKvBlock4Bytes);
static_assert(offsetof(Q4QsaKvBlock4, k_nib) == 0x000u);
static_assert(offsetof(Q4QsaKvBlock4, v_nib) == 0x200u);
static_assert(offsetof(Q4QsaKvBlock4, k_scl) == 0x400u);
static_assert(offsetof(Q4QsaKvBlock4, v_scl) == 0x440u);

// 64-Token QSA KV Page (36,864 B = 36.0 KiB: 16 blocks x 2 KV heads)
struct alignas(64) Q4QsaKvPage64 {
    Q4QsaKvBlock4 blocks[kQsaKvBlocksPerPage][kQsaKvHeads];
};

static_assert(sizeof(Q4QsaKvPage64) == kQsaKvPageBytes);

// 512-Block (2,048-Token) QSA FP8 Indexer Page (66,560 B = 65 KiB)
struct alignas(64) Q4QsaIdxPage512 {
    uint8_t  k_idx_e4m3[kQsaIdxBlocksPerPage][kIndexerHeadDim]; // +0x00000 (64 KiB): 512 x 128 FP8 e4m3fn
    uint16_t k_idx_scale_fp16[kQsaIdxBlocksPerPage];            // +0x10000 (1 KiB):  512 x FP16 block scale
};

static_assert(sizeof(Q4QsaIdxPage512) == kQsaIdxPageBytes);
static_assert(offsetof(Q4QsaIdxPage512, k_idx_e4m3) == 0x00000u);
static_assert(offsetof(Q4QsaIdxPage512, k_idx_scale_fp16) == 0x10000u);

// Unified per-page BDA tables in RUNTIME_SCRATCH_AND_IB (11 QSA layers: 0..9 main + 10 MTP)
struct alignas(64) Q4QsaKvPageBdaTable {
    uint64_t bda[kNumTotalQsaLayers][kQsaKvMaxPagesPerLayer]; // 363,264 B = 354.75 KiB
};

static_assert(sizeof(Q4QsaKvPageBdaTable) == 363264u);

struct alignas(64) Q4QsaIdxPageBdaTable {
    uint64_t bda[kNumTotalQsaLayers][kQsaIdxMaxPagesPerLayer]; // 11,352 B (~11.09 KiB), padded to 64 B -> 11,392 B
};

static_assert(sizeof(Q4QsaIdxPageBdaTable) >= 11352u && sizeof(Q4QsaIdxPageBdaTable) <= 11456u);

// 11-layer partial-block FP32 k_idx tail for block-4 mean-pool accumulation & MTP rollback
struct alignas(64) Q4QsaIdxTailBuffer {
    float partial_k_idx[kNumTotalQsaLayers][kQsaBlockTokens][kIndexerHeadDim]; // 22,528 B
    uint8_t pad[kQsaIdxTailAlignedBytes - kQsaIdxTailRawBytes];                // 2,048 B
};

static_assert(sizeof(Q4QsaIdxTailBuffer) == kQsaIdxTailAlignedBytes);

} // namespace qwen4
