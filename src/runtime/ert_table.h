#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/q4k_format.h"

namespace qwen4::runtime {

// 80 KiB Expert Residency Table (ERT) + 80 KiB O(1) Core 0 RAM pointer LUT.
// Strictly enforces HQ-1..HQ-3 (returns Q4Error::INVALID_PROMO_FORMAT on Q3_SYM_E4M3 -> VRAM promo).
class ErtTable {
public:
    ErtTable() noexcept;

    void reset() noexcept;

    // Option C-HQ3 policy toggle (default false = legacy strict mode where L0/L1/L38/L39 must be VRAM).
    // When true, cold L38-L39 exit-boundary experts are legal in LOC_RAM_SLOT strictly with NVFP4_4_5BPW.
    void set_allow_exit_boundary_ram4p5(bool allow) noexcept { allow_exit_boundary_ram4p5_ = allow; }
    bool allow_exit_boundary_ram4p5() const noexcept { return allow_exit_boundary_ram4p5_; }

    // Initializes ERT seals and initial tiers from .q4k slot index (boundary layers sealed 4.5-bpw).
    Q4Error init_from_q4k_index(const std::vector<Q4kExpertSlotEntry>& index,
                                uint32_t num_layers = kNumLayers) noexcept;

    // Sets a single entry after enforcing HQ-1, HQ-2, and HQ-3.
    Q4Error set_entry(uint32_t layer_id,
                      uint32_t expert_id,
                      Q4ExpertTier tier,
                      Q4ErtLockState lock_state,
                      uint8_t format_id,
                      bool boundary_4p5_sealed,
                      uint32_t vram_slot_idx,
                      uint32_t ram_slot_idx,
                      void* ram_ptr = nullptr,
                      uint32_t num_layers = kNumLayers) noexcept;

    // Promotes an expert into a hot VRAM slot using an explicit source format.
    // HQ-2: Returns Q4Error::INVALID_PROMO_FORMAT if src_format_id != NVFP4_4_5BPW (0).
    Q4Error promote_to_vram(uint32_t layer_id,
                            uint32_t expert_id,
                            uint8_t src_format_id,
                            uint32_t new_vram_slot_idx,
                            uint32_t num_layers = kNumLayers) noexcept;

    // Attempts to promote an expert directly from its current RAM slot into VRAM.
    // HQ-2: Returns Q4Error::INVALID_PROMO_FORMAT if the current RAM slot holds Q3_SYM_E4M3 (1).
    Q4Error promote_from_ram_to_vram(uint32_t layer_id,
                                     uint32_t expert_id,
                                     uint32_t new_vram_slot_idx,
                                     uint32_t num_layers = kNumLayers) noexcept;

    // Atomically (host-side, at submit boundary) exchanges vram_slot_idx and (ram_slot_idx, ram_ptr)
    // between an UNLOCKED 4.5-bpw VRAM victim (forbidding PINNED / L00-L01 eviction) and a
    // LOC_RAM_SLOT 4.5-bpw candidate (rejecting Q3_SYM_E4M3 with Q4Error::INVALID_PROMO_FORMAT).
    Q4Error swap_vram_and_ram4p5(uint32_t vram_layer,
                                 uint32_t vram_expert,
                                 uint32_t ram_layer,
                                 uint32_t ram_expert,
                                 uint32_t num_layers = kNumLayers) noexcept;

    // Validates HQ-1..HQ-3 across all active entries (num_layers * 256) using current table policy.
    Q4Error validate_all(uint32_t num_layers = kNumLayers) const noexcept;

    // Validates HQ-1..HQ-3 across all active entries with an explicit exit-boundary RAM 4.5-bpw policy.
    Q4Error verify_ert_hybrid_invariants(uint32_t num_layers,
                                         bool allow_exit_boundary_ram4p5) const noexcept;

    const Q4ErtTable& raw_table() const noexcept { return table_; }
    const Q4ErtEntry& entry(uint32_t layer_id, uint32_t expert_id) const noexcept {
        return table_.entries[ert_flat_index(layer_id, expert_id)];
    }
    void* ram_slot_ptr(uint32_t layer_id, uint32_t expert_id) const noexcept {
        return ram_ptrs_[ert_flat_index(layer_id, expert_id)];
    }

private:
    bool allow_exit_boundary_ram4p5_ = false;
    Q4ErtTable table_{};
    alignas(64) std::array<void*, kErtEntryCount> ram_ptrs_{};
};

} // namespace qwen4::runtime
