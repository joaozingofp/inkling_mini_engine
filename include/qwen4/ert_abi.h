#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// 80 KiB Expert Residency Table (ERT) ABI — Zen 3 L2 + GPU L2 Mirror
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.7 (1) & HQ-1..HQ-3
// ============================================================================

inline constexpr uint32_t kErtEntryCount       = kTotalRoutedExperts; // 10,240 (L0..L39; MTP L40 bypasses ERT)
inline constexpr uint32_t kErtTableBytes       = 81920u;              // 80.000 KiB exact
inline constexpr uint32_t kErtInvalidVramSlot  = 0xFFFu;              // 12-bit sentinel (0..4094 valid)
inline constexpr uint32_t kErtInvalidRamSlot   = 0x3FFFu;             // 14-bit sentinel (0..16382 valid)
inline constexpr uint32_t kErtMaxValidVramSlot = 4094u;
inline constexpr uint32_t kErtMaxValidRamSlot  = 16382u;

enum class Q4ErtLockState : uint8_t {
    UNLOCKED  = 0u,
    PINNED    = 1u,
    PROMOTING = 2u,
    EVICTING  = 3u,
};

// word0 exact 32-bit bit-field layout: 2 + 2 + 1 + 1 + 12 + 14 = 32 bits
inline constexpr uint32_t kErtTierShift          = 0u;
inline constexpr uint32_t kErtTierMask           = 0x3u;
inline constexpr uint32_t kErtLockShift          = 2u;
inline constexpr uint32_t kErtLockMask           = 0x3u;
inline constexpr uint32_t kErtFormatShift        = 4u;
inline constexpr uint32_t kErtFormatMask         = 0x1u;
inline constexpr uint32_t kErtBoundaryShift      = 5u;
inline constexpr uint32_t kErtBoundaryMask       = 0x1u;
inline constexpr uint32_t kErtVramSlotShift      = 6u;
inline constexpr uint32_t kErtVramSlotMask       = 0xFFFu;
inline constexpr uint32_t kErtRamSlotShift       = 18u;
inline constexpr uint32_t kErtRamSlotMask        = 0x3FFFu;

// word1 exact 32-bit bit-field layout: 16 + 8 + 8 = 32 bits
inline constexpr uint32_t kErtHeatShift          = 0u;
inline constexpr uint32_t kErtHeatMask           = 0xFFFFu;
inline constexpr uint32_t kErtHitStreakShift     = 16u;
inline constexpr uint32_t kErtHitStreakMask      = 0xFFu;
inline constexpr uint32_t kErtLastEpochShift     = 24u;
inline constexpr uint32_t kErtLastEpochMask      = 0xFFu;

static_assert((kErtRamSlotShift + 14u) == 32u);
static_assert((kErtVramSlotShift + 12u) == kErtRamSlotShift);

struct alignas(8) Q4ErtEntry {
    uint32_t word0; // [1:0] tier, [3:2] lock_state, [4] format_id, [5] boundary_4p5_sealed, [17:6] vram_slot_idx, [31:18] ram_slot_idx
    uint32_t word1; // [15:0] tinylfu_heat, [23:16] hit_streak, [31:24] last_epoch
};

static_assert(sizeof(Q4ErtEntry) == 8u);
static_assert(alignof(Q4ErtEntry) == 8u);
static_assert(offsetof(Q4ErtEntry, word0) == 0u);
static_assert(offsetof(Q4ErtEntry, word1) == 4u);
static_assert(sizeof(Q4ErtEntry) * kErtEntryCount == kErtTableBytes);

struct alignas(64) Q4ErtTable {
    Q4ErtEntry entries[kErtEntryCount];
};

static_assert(sizeof(Q4ErtTable) == kErtTableBytes);
static_assert(alignof(Q4ErtTable) == 64u);

constexpr uint32_t ert_flat_index(uint32_t layer_id, uint32_t expert_id) noexcept {
    return layer_id * kExpertsPerLayer + expert_id;
}

constexpr uint32_t ert_pack_word0(Q4ExpertTier tier,
                                  Q4ErtLockState lock_state,
                                  uint8_t format_id,
                                  bool boundary_4p5_sealed,
                                  uint32_t vram_slot_idx,
                                  uint32_t ram_slot_idx) noexcept {
    return ((static_cast<uint32_t>(tier) & kErtTierMask) << kErtTierShift) |
           ((static_cast<uint32_t>(lock_state) & kErtLockMask) << kErtLockShift) |
           ((static_cast<uint32_t>(format_id) & kErtFormatMask) << kErtFormatShift) |
           ((boundary_4p5_sealed ? 1u : 0u) << kErtBoundaryShift) |
           ((vram_slot_idx & kErtVramSlotMask) << kErtVramSlotShift) |
           ((ram_slot_idx & kErtRamSlotMask) << kErtRamSlotShift);
}

constexpr uint32_t ert_pack_word1(uint16_t tinylfu_heat,
                                  uint8_t hit_streak,
                                  uint8_t last_epoch) noexcept {
    return (static_cast<uint32_t>(tinylfu_heat) << kErtHeatShift) |
           (static_cast<uint32_t>(hit_streak) << kErtHitStreakShift) |
           (static_cast<uint32_t>(last_epoch) << kErtLastEpochShift);
}

constexpr Q4ExpertTier ert_get_tier(const Q4ErtEntry& e) noexcept {
    return static_cast<Q4ExpertTier>((e.word0 >> kErtTierShift) & kErtTierMask);
}

constexpr Q4ErtLockState ert_get_lock_state(const Q4ErtEntry& e) noexcept {
    return static_cast<Q4ErtLockState>((e.word0 >> kErtLockShift) & kErtLockMask);
}

constexpr uint8_t ert_get_format_id(const Q4ErtEntry& e) noexcept {
    return static_cast<uint8_t>((e.word0 >> kErtFormatShift) & kErtFormatMask);
}

constexpr bool ert_is_boundary_sealed(const Q4ErtEntry& e) noexcept {
    return ((e.word0 >> kErtBoundaryShift) & kErtBoundaryMask) != 0u;
}

constexpr uint32_t ert_get_vram_slot(const Q4ErtEntry& e) noexcept {
    return (e.word0 >> kErtVramSlotShift) & kErtVramSlotMask;
}

constexpr uint32_t ert_get_ram_slot(const Q4ErtEntry& e) noexcept {
    return (e.word0 >> kErtRamSlotShift) & kErtRamSlotMask;
}

constexpr uint16_t ert_get_heat(const Q4ErtEntry& e) noexcept {
    return static_cast<uint16_t>((e.word1 >> kErtHeatShift) & kErtHeatMask);
}

constexpr uint8_t ert_get_hit_streak(const Q4ErtEntry& e) noexcept {
    return static_cast<uint8_t>((e.word1 >> kErtHitStreakShift) & kErtHitStreakMask);
}

constexpr uint8_t ert_get_last_epoch(const Q4ErtEntry& e) noexcept {
    return static_cast<uint8_t>((e.word1 >> kErtLastEpochShift) & kErtLastEpochMask);
}

// Validates HQ-1, HQ-2, and HQ-3 invariants on an ERT entry
constexpr Q4Error validate_ert_entry(uint32_t layer_id,
                                     const Q4ErtEntry& e,
                                     uint32_t num_layers = kNumLayers,
                                     bool allow_exit_boundary_ram4p5 = false) noexcept {
    const Q4ExpertTier tier = ert_get_tier(e);
    const uint8_t fmt       = ert_get_format_id(e);
    const bool sealed       = ert_is_boundary_sealed(e);

    const Q4Error hq1 = validate_hq1_seal(layer_id, fmt, sealed, num_layers);
    if (hq1 != Q4Error::OK) {
        return hq1;
    }
    const Q4Error hq3 = validate_hq3_boundary_residency(
        layer_id, tier, fmt, num_layers, allow_exit_boundary_ram4p5);
    if (hq3 != Q4Error::OK) {
        return hq3;
    }
    if (allow_exit_boundary_ram4p5 &&
        is_entry_boundary_layer(layer_id, num_layers) &&
        ert_get_lock_state(e) != Q4ErtLockState::PINNED) {
        return Q4Error::BOUNDARY_RESIDENCY_VIOLATION;
    }
    return Q4Error::OK;
}

// Compile-time bit-packing roundtrip verification
namespace detail {
inline constexpr Q4ErtEntry kTestErt = {
    ert_pack_word0(Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::PINNED, 0u, true, 1023u, kErtInvalidRamSlot),
    ert_pack_word1(4321u, 12u, 77u)
};
static_assert(ert_get_tier(kTestErt) == Q4ExpertTier::LOC_VRAM_SLOT);
static_assert(ert_get_lock_state(kTestErt) == Q4ErtLockState::PINNED);
static_assert(ert_get_format_id(kTestErt) == 0u);
static_assert(ert_is_boundary_sealed(kTestErt));
static_assert(ert_get_vram_slot(kTestErt) == 1023u);
static_assert(ert_get_ram_slot(kTestErt) == kErtInvalidRamSlot);
static_assert(ert_get_heat(kTestErt) == 4321u);
static_assert(ert_get_hit_streak(kTestErt) == 12u);
static_assert(ert_get_last_epoch(kTestErt) == 77u);
static_assert(validate_ert_entry(0u, kTestErt) == Q4Error::OK);
} // namespace detail

} // namespace qwen4
