#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace qwen4 {

// ============================================================================
// Hybrid Quantization Invariants (HQ-1 .. HQ-5) — Qwen4-35B-A3B Milestone 1A
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §0.2, §1.1 #9, §1.2, §1.7 &
// DEAD_ENDS.md #66.
// ============================================================================

inline constexpr uint32_t kNumLayers              = 40u;
inline constexpr uint32_t kNumGdnLayers           = 30u;
inline constexpr uint32_t kNumMainQsaLayers       = 10u;
inline constexpr uint32_t kNumTotalQsaLayers      = 11u; // 0..9 main + 10 MTP
inline constexpr uint32_t kExpertsPerLayer        = 256u;
inline constexpr uint32_t kTopK                   = 8u;
inline constexpr uint32_t kTotalRoutedExperts     = kNumLayers * kExpertsPerLayer; // 10,240
inline constexpr uint32_t kBoundaryLayerCount     = 4u;  // L0, L1, L38, L39
inline constexpr uint32_t kBoundaryExpertCount    = kBoundaryLayerCount * kExpertsPerLayer; // 1,024
inline constexpr uint32_t kInteriorExpertCount    = kTotalRoutedExperts - kBoundaryExpertCount; // 9,216

inline constexpr uint32_t kHiddenDim              = 2048u;
inline constexpr uint32_t kMoeInterDim            = 512u;
inline constexpr uint32_t kVocabSize              = 248320u;
inline constexpr uint32_t kEosTokenId             = 248044u;
inline constexpr uint32_t kBosTokenId             = 248044u;
inline constexpr uint32_t kHyperConnStreams       = 4u;
inline constexpr uint32_t kHcLowRank              = 256u;
inline constexpr uint32_t kPleConvKernelSize      = 4u;
inline constexpr uint32_t kPleConvDilation        = 3u;
inline constexpr uint32_t kPleShortConvStateLen   = (kPleConvKernelSize - 1u) * kPleConvDilation; // 9
inline constexpr uint32_t kQsaQHeads              = 16u;
inline constexpr uint32_t kQsaKvHeads             = 2u;
inline constexpr uint32_t kQsaHeadDim             = 256u;
inline constexpr uint32_t kQsaRotaryDim           = 64u;
inline constexpr uint32_t kIndexerNHeads          = 4u;
inline constexpr uint32_t kIndexerHeadDim         = 128u;
inline constexpr uint32_t kIndexerBudgetTokens    = 2048u; // 512 blocks of 4
inline constexpr uint32_t kIndexerCompressRatio   = 4u;
inline constexpr uint32_t kGdnKHeads              = 16u;
inline constexpr uint32_t kGdnVHeads              = 32u;
inline constexpr uint32_t kGdnHeadDim             = 128u;
inline constexpr uint32_t kRopeThetaU32           = 10000000u;
inline constexpr uint32_t kMtpDepthDefault        = 2u; // M = 3 default (QD <= 48 Engram)

inline constexpr uint64_t kLayerTypesMask40       = 0x0000008888888888ULL; // bit L: 1 = QSA (L % 4 == 3)
inline constexpr uint64_t kPleLayerMask40         = 0x0000000000000002ULL; // bit 1 = layers.1 entry PLE

inline constexpr uint32_t kPageAlignBytes         = 4096u;
inline constexpr uint32_t kPlaneAlignBytes        = 65536u;
inline constexpr uint32_t kCacheLineBytes         = 64u;
inline constexpr uint32_t kSlot4p5Bytes           = 1773568u; // 0x1B1000 = 433 * 4096
inline constexpr uint32_t kSlot3p5Bytes           = 1384448u; // 0x152000 = 338 * 4096

inline constexpr uint64_t kPinnedStaticMaxBytes   = 2560ULL * 1024ULL * 1024ULL; // 2,684,354,560 B (Full Dense8 ~2,377 MiB)
inline constexpr uint64_t kMtpHeadMaxWeightBytes  = 500ULL * 1024ULL * 1024ULL;  // 524,288,000 B
inline constexpr uint64_t kEmbedTableMaxBytes     = 970ULL * 1024ULL * 1024ULL;  // 1,017,118,720 B

// Zero-preserving dyadic Q3_SYM_E4M3 codebook (DEAD_ENDS #66)
inline constexpr float kQ3MagLut[4]               = {0.0f, 0.25f, 0.5625f, 1.0f};
inline constexpr float kQ3QuantThresholds[3]      = {0.125f, 0.40625f, 0.78125f};

// HQ-4 4-slice KLD/OOD shift gate ceilings
inline constexpr double kHq4MaxKldInDist          = 0.055;
inline constexpr double kHq4MaxKldOod             = 0.072;

static_assert(kSlot4p5Bytes == 0x1B1000u && (kSlot4p5Bytes % kPageAlignBytes) == 0u);
static_assert(kSlot3p5Bytes == 0x152000u && (kSlot3p5Bytes % kPageAlignBytes) == 0u);
static_assert(kPleShortConvStateLen == 9u);
static_assert(kTotalRoutedExperts == 10240u);
static_assert(kBoundaryExpertCount == 1024u);
static_assert(kInteriorExpertCount == 9216u);
static_assert(kPinnedStaticMaxBytes == 2684354560ULL);

enum class Q4ExpertFormatId : uint8_t {
    NVFP4_4_5BPW = 0, // Hot VRAM / Boundary layers (1,773,568 B)
    Q3_SYM_E4M3  = 1, // Cold RAM interior L2..L37 ONLY (1,384,448 B)
};

enum class Q4ExpertTier : uint8_t {
    LOC_VRAM_SLOT = 0,
    LOC_RAM_SLOT  = 1,
    LOC_DISK_ONLY = 2,
    LOC_UNMAPPED  = 3,
};

enum class Q4Error : uint32_t {
    OK                           = 0,
    INVALID_FORMAT_ID            = 1,
    INVALID_PROMO_FORMAT         = 2, // HQ-2: Q3_SYM_E4M3 -> VRAM hard-forbidden
    BOUNDARY_FORMAT_VIOLATION    = 3, // HQ-1/HQ-3: L0/L1/L38/L39 not sealed NVFP4_4_5BPW
    BOUNDARY_RESIDENCY_VIOLATION = 4, // HQ-3: boundary layer not LOC_VRAM_SLOT
    SILENT_REQUANT_FORBIDDEN     = 5, // HQ-5: silent re-quantization mismatch
    KLD_INDIST_EXCEEDED          = 6, // HQ-4: in-dist KLD > 0.055
    KLD_OOD_EXCEEDED             = 7, // HQ-4: OOD KLD > 0.072
    INVALID_Q3_CODEBOOK          = 8, // DEAD_ENDS #66: non-zero-preserving Q3 codebook
};

constexpr bool is_valid_format_id(uint8_t fmt) noexcept {
    return fmt == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW) ||
           fmt == static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
}

// Boundary layers are L0, L1, L38, L39 for the 40-layer Qwen4-35B-A3B model.
// For synthetic models with num_layers <= 4, all layers are boundary-sealed.
constexpr bool is_entry_boundary_layer(uint32_t layer_id, uint32_t num_layers = kNumLayers) noexcept {
    if (num_layers <= 4u) {
        return layer_id < num_layers;
    }
    return layer_id < 2u;
}

constexpr bool is_exit_boundary_layer(uint32_t layer_id, uint32_t num_layers = kNumLayers) noexcept {
    if (num_layers <= 4u) {
        return false;
    }
    return layer_id >= (num_layers - 2u) && layer_id < num_layers;
}

constexpr bool is_boundary_layer(uint32_t layer_id, uint32_t num_layers = kNumLayers) noexcept {
    return is_entry_boundary_layer(layer_id, num_layers) ||
           is_exit_boundary_layer(layer_id, num_layers);
}

constexpr uint32_t expected_slab_3p5_expert_count(uint32_t num_layers = kNumLayers,
                                                  uint32_t experts_per_layer = kExpertsPerLayer) noexcept {
    if (num_layers <= 4u) {
        return 0u;
    }
    return (num_layers - 4u) * experts_per_layer;
}

static_assert(is_boundary_layer(0u, 40u));
static_assert(is_boundary_layer(1u, 40u));
static_assert(!is_boundary_layer(2u, 40u));
static_assert(!is_boundary_layer(37u, 40u));
static_assert(is_boundary_layer(38u, 40u));
static_assert(is_boundary_layer(39u, 40u));
static_assert(expected_slab_3p5_expert_count(40u, 256u) == 9216u);
static_assert(expected_slab_3p5_expert_count(1u, 256u) == 0u);

// HQ-1: Immutable format_id & boundary sealing validation
constexpr Q4Error validate_hq1_seal(uint32_t layer_id,
                                    uint8_t sealed_format_id,
                                    bool boundary_4p5_sealed,
                                    uint32_t num_layers = kNumLayers) noexcept {
    if (!is_valid_format_id(sealed_format_id)) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    const bool is_bnd = is_boundary_layer(layer_id, num_layers);
    if (is_bnd) {
        if (!boundary_4p5_sealed ||
            sealed_format_id != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
            return Q4Error::BOUNDARY_FORMAT_VIOLATION;
        }
    } else if (boundary_4p5_sealed &&
               sealed_format_id != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
        return Q4Error::BOUNDARY_FORMAT_VIOLATION;
    }
    return Q4Error::OK;
}

// HQ-2: tier == LOC_VRAM_SLOT => format_id == NVFP4_4_5BPW ALWAYS
constexpr Q4Error validate_hq2_vram_residency(Q4ExpertTier tier, uint8_t format_id) noexcept {
    if (!is_valid_format_id(format_id)) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    if (tier == Q4ExpertTier::LOC_VRAM_SLOT &&
        format_id != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
        return Q4Error::INVALID_PROMO_FORMAT;
    }
    return Q4Error::OK;
}

// HQ-2: Promoting a Q3_SYM_E4M3 RAM slot into VRAM is hard-forbidden
constexpr Q4Error validate_hq2_vram_promotion(uint8_t src_format_id) noexcept {
    if (!is_valid_format_id(src_format_id)) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    if (src_format_id != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
        return Q4Error::INVALID_PROMO_FORMAT;
    }
    return Q4Error::OK;
}

// HQ-3: Boundary layers (L0, L1, L38, L39) must be LOC_VRAM_SLOT + NVFP4_4_5BPW.
// Under Option C-HQ3 (allow_exit_boundary_ram4p5 == true), cold exit-boundary
// layers L38-L39 are also legal in LOC_RAM_SLOT strictly with NVFP4_4_5BPW (0).
constexpr Q4Error validate_hq3_boundary_residency(uint32_t layer_id,
                                                  Q4ExpertTier tier,
                                                  uint8_t format_id,
                                                  uint32_t num_layers = kNumLayers,
                                                  bool allow_exit_boundary_ram4p5 = false) noexcept {
    const Q4Error hq2 = validate_hq2_vram_residency(tier, format_id);
    if (hq2 != Q4Error::OK) {
        return hq2;
    }
    if (is_boundary_layer(layer_id, num_layers)) {
        if (format_id != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
            return Q4Error::BOUNDARY_FORMAT_VIOLATION;
        }
        const bool exit_ram4p5_ok =
            allow_exit_boundary_ram4p5 &&
            is_exit_boundary_layer(layer_id, num_layers) &&
            tier == Q4ExpertTier::LOC_RAM_SLOT;
        if (tier != Q4ExpertTier::LOC_VRAM_SLOT && !exit_ram4p5_ok) {
            return Q4Error::BOUNDARY_RESIDENCY_VIOLATION;
        }
    }
    return Q4Error::OK;
}

// HQ-4: Milestone 1A 4-slice KLD/OOD shift gate
inline Q4Error validate_hq4_kld(double kld_indist, double kld_ood) noexcept {
    if (std::isnan(kld_indist) || std::isinf(kld_indist) || kld_indist < 0.0 ||
        kld_indist > kHq4MaxKldInDist) {
        return Q4Error::KLD_INDIST_EXCEEDED;
    }
    if (std::isnan(kld_ood) || std::isinf(kld_ood) || kld_ood < 0.0 ||
        kld_ood > kHq4MaxKldOod) {
        return Q4Error::KLD_OOD_EXCEEDED;
    }
    return Q4Error::OK;
}

// HQ-5: Zero silent re-quantization across packer, runtime, or oracle
constexpr Q4Error validate_hq5_no_silent_requant(uint8_t expected_format_id,
                                                 uint8_t actual_format_id) noexcept {
    if (!is_valid_format_id(expected_format_id) || !is_valid_format_id(actual_format_id)) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    if (expected_format_id != actual_format_id) {
        return Q4Error::SILENT_REQUANT_FORBIDDEN;
    }
    return Q4Error::OK;
}

// DEAD_ENDS #66: Verify zero-preserving dyadic Q3_SYM_E4M3 codebook
constexpr Q4Error validate_q3_mag_lut(const float lut[4]) noexcept {
    if (lut[0] != kQ3MagLut[0] || lut[1] != kQ3MagLut[1] ||
        lut[2] != kQ3MagLut[2] || lut[3] != kQ3MagLut[3]) {
        return Q4Error::INVALID_Q3_CODEBOOK;
    }
    return Q4Error::OK;
}

// Compile-time HQ-2 guard for template-parameterized slot/promotion paths
template <Q4ExpertTier Tier, Q4ExpertFormatId FormatId>
struct Hq2StaticGuard {
    static constexpr bool kAllowed =
        (Tier != Q4ExpertTier::LOC_VRAM_SLOT) ||
        (FormatId == Q4ExpertFormatId::NVFP4_4_5BPW);
    static_assert(kAllowed,
                  "HQ-2 VIOLATION: Q3_SYM_E4M3 cold RAM experts are hard-forbidden in VRAM");
};

// Verify compile-time instantiations of legal paths
static_assert(Hq2StaticGuard<Q4ExpertTier::LOC_VRAM_SLOT, Q4ExpertFormatId::NVFP4_4_5BPW>::kAllowed);
static_assert(Hq2StaticGuard<Q4ExpertTier::LOC_RAM_SLOT, Q4ExpertFormatId::NVFP4_4_5BPW>::kAllowed);
static_assert(Hq2StaticGuard<Q4ExpertTier::LOC_RAM_SLOT, Q4ExpertFormatId::Q3_SYM_E4M3>::kAllowed);
static_assert(Hq2StaticGuard<Q4ExpertTier::LOC_DISK_ONLY, Q4ExpertFormatId::Q3_SYM_E4M3>::kAllowed);

// Alignment helpers
constexpr uint64_t align_up(uint64_t value, uint64_t alignment) noexcept {
    return (value + (alignment - 1ULL)) & ~(alignment - 1ULL);
}

constexpr bool is_aligned(uint64_t value, uint64_t alignment) noexcept {
    return (value & (alignment - 1ULL)) == 0ULL;
}

} // namespace qwen4
