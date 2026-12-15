#include "ert_table.h"

#include <cstring>

namespace qwen4::runtime {

ErtTable::ErtTable() noexcept {
    reset();
}

void ErtTable::reset() noexcept {
    for (uint32_t i = 0; i < kErtEntryCount; ++i) {
        table_.entries[i].word0 = ert_pack_word0(
            Q4ExpertTier::LOC_UNMAPPED,
            Q4ErtLockState::UNLOCKED,
            static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
            false,
            kErtInvalidVramSlot,
            kErtInvalidRamSlot);
        table_.entries[i].word1 = 0u;
        ram_ptrs_[i] = nullptr;
    }
}

Q4Error ErtTable::init_from_q4k_index(const std::vector<Q4kExpertSlotEntry>& index,
                                      uint32_t num_layers) noexcept {
    reset();
    for (const auto& slot : index) {
        const uint32_t flat = ert_flat_index(slot.layer_id, slot.expert_id);
        if (flat >= kErtEntryCount) {
            return Q4Error::INVALID_FORMAT_ID;
        }
        const bool is_bnd = (slot.flags & Q4K_SLOT_BOUNDARY_4P5_SEALED) != 0u;
        const Q4Error hq1 = validate_hq1_seal(slot.layer_id, slot.sealed_format_id, is_bnd, num_layers);
        if (hq1 != Q4Error::OK) {
            return hq1;
        }
        table_.entries[flat].word0 = ert_pack_word0(
            Q4ExpertTier::LOC_DISK_ONLY,
            is_bnd ? Q4ErtLockState::PINNED : Q4ErtLockState::UNLOCKED,
            slot.sealed_format_id,
            is_bnd,
            kErtInvalidVramSlot,
            kErtInvalidRamSlot);
        table_.entries[flat].word1 = ert_pack_word1(slot.imatrix_priority, 0u, 0u);
    }
    return Q4Error::OK;
}

Q4Error ErtTable::set_entry(uint32_t layer_id,
                            uint32_t expert_id,
                            Q4ExpertTier tier,
                            Q4ErtLockState lock_state,
                            uint8_t format_id,
                            bool boundary_4p5_sealed,
                            uint32_t vram_slot_idx,
                            uint32_t ram_slot_idx,
                            void* ram_ptr,
                            uint32_t num_layers) noexcept {
    const uint32_t flat = ert_flat_index(layer_id, expert_id);
    if (flat >= kErtEntryCount) {
        return Q4Error::INVALID_FORMAT_ID;
    }

    const Q4Error hq1 = validate_hq1_seal(layer_id, format_id, boundary_4p5_sealed, num_layers);
    if (hq1 != Q4Error::OK) {
        return hq1;
    }
    const Q4Error hq2 = validate_hq2_vram_residency(tier, format_id);
    if (hq2 != Q4Error::OK) {
        return hq2;
    }
    const Q4Error hq3 = validate_hq3_boundary_residency(
        layer_id, tier, format_id, num_layers, allow_exit_boundary_ram4p5_);
    if (hq3 != Q4Error::OK) {
        return hq3;
    }
    if (allow_exit_boundary_ram4p5_ &&
        is_entry_boundary_layer(layer_id, num_layers) &&
        lock_state != Q4ErtLockState::PINNED) {
        return Q4Error::BOUNDARY_RESIDENCY_VIOLATION;
    }

    table_.entries[flat].word0 = ert_pack_word0(
        tier, lock_state, format_id, boundary_4p5_sealed, vram_slot_idx, ram_slot_idx);
    ram_ptrs_[flat] = (tier == Q4ExpertTier::LOC_RAM_SLOT) ? ram_ptr : nullptr;
    return Q4Error::OK;
}

Q4Error ErtTable::promote_to_vram(uint32_t layer_id,
                                  uint32_t expert_id,
                                  uint8_t src_format_id,
                                  uint32_t new_vram_slot_idx,
                                  uint32_t num_layers) noexcept {
    // HQ-2: Hard-forbid Q3_SYM_E4M3 -> VRAM promotion
    const Q4Error hq2 = validate_hq2_vram_promotion(src_format_id);
    if (hq2 != Q4Error::OK) {
        return hq2;
    }
    const uint32_t flat = ert_flat_index(layer_id, expert_id);
    if (flat >= kErtEntryCount || new_vram_slot_idx > kErtMaxValidVramSlot) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    const Q4ErtEntry& cur = table_.entries[flat];
    const bool is_bnd = is_boundary_layer(layer_id, num_layers) || ert_is_boundary_sealed(cur);
    const Q4ErtLockState lock = is_bnd ? Q4ErtLockState::PINNED : ert_get_lock_state(cur);
    const uint32_t ram_slot = ert_get_ram_slot(cur);

    table_.entries[flat].word0 = ert_pack_word0(
        Q4ExpertTier::LOC_VRAM_SLOT,
        lock,
        static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
        is_bnd,
        new_vram_slot_idx,
        ram_slot);
    return Q4Error::OK;
}

Q4Error ErtTable::promote_from_ram_to_vram(uint32_t layer_id,
                                           uint32_t expert_id,
                                           uint32_t new_vram_slot_idx,
                                           uint32_t num_layers) noexcept {
    const uint32_t flat = ert_flat_index(layer_id, expert_id);
    if (flat >= kErtEntryCount) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    const uint8_t cur_fmt = ert_get_format_id(table_.entries[flat]);
    return promote_to_vram(layer_id, expert_id, cur_fmt, new_vram_slot_idx, num_layers);
}

Q4Error ErtTable::swap_vram_and_ram4p5(uint32_t vram_layer,
                                       uint32_t vram_expert,
                                       uint32_t ram_layer,
                                       uint32_t ram_expert,
                                       uint32_t num_layers) noexcept {
    if (vram_layer >= num_layers || ram_layer >= num_layers ||
        vram_expert >= kExpertsPerLayer || ram_expert >= kExpertsPerLayer) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    const uint32_t v_flat = ert_flat_index(vram_layer, vram_expert);
    const uint32_t r_flat = ert_flat_index(ram_layer, ram_expert);
    if (v_flat >= kErtEntryCount || r_flat >= kErtEntryCount || v_flat == r_flat) {
        return Q4Error::INVALID_FORMAT_ID;
    }

    const Q4ErtEntry& v_cur = table_.entries[v_flat];
    const Q4ErtEntry& r_cur = table_.entries[r_flat];

    // HQ-2: Hard-reject Q3_SYM_E4M3 RAM candidate before anything else.
    const uint8_t r_fmt = ert_get_format_id(r_cur);
    const Q4Error hq2 = validate_hq2_vram_promotion(r_fmt);
    if (hq2 != Q4Error::OK) {
        return hq2;
    }

    // Victim must be UNLOCKED LOC_VRAM_SLOT + NVFP4_4_5BPW and never an entry boundary (L00-L01).
    if (is_entry_boundary_layer(vram_layer, num_layers)) {
        return Q4Error::BOUNDARY_RESIDENCY_VIOLATION;
    }
    if (ert_get_lock_state(v_cur) != Q4ErtLockState::UNLOCKED) {
        return Q4Error::BOUNDARY_RESIDENCY_VIOLATION;
    }
    if (is_exit_boundary_layer(vram_layer, num_layers) && !allow_exit_boundary_ram4p5_) {
        return Q4Error::BOUNDARY_RESIDENCY_VIOLATION;
    }
    if (ert_get_tier(v_cur) != Q4ExpertTier::LOC_VRAM_SLOT ||
        ert_get_format_id(v_cur) != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
        return Q4Error::INVALID_FORMAT_ID;
    }

    // Candidate must be UNLOCKED LOC_RAM_SLOT + NVFP4_4_5BPW.
    if (ert_get_tier(r_cur) != Q4ExpertTier::LOC_RAM_SLOT ||
        ert_get_lock_state(r_cur) != Q4ErtLockState::UNLOCKED) {
        return Q4Error::INVALID_FORMAT_ID;
    }

    const uint32_t victim_vram_slot = ert_get_vram_slot(v_cur);
    const uint32_t cand_ram_slot    = ert_get_ram_slot(r_cur);
    if (victim_vram_slot > kErtMaxValidVramSlot || cand_ram_slot > kErtMaxValidRamSlot) {
        return Q4Error::INVALID_FORMAT_ID;
    }

    const bool v_sealed = ert_is_boundary_sealed(v_cur) || is_boundary_layer(vram_layer, num_layers);
    const bool r_sealed = ert_is_boundary_sealed(r_cur) || is_boundary_layer(ram_layer, num_layers);
    void* const cand_ram_ptr = ram_ptrs_[r_flat];

    const Q4ErtEntry new_v = {
        ert_pack_word0(Q4ExpertTier::LOC_RAM_SLOT,
                       Q4ErtLockState::UNLOCKED,
                       static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                       v_sealed,
                       kErtInvalidVramSlot,
                       cand_ram_slot),
        v_cur.word1
    };
    const Q4ErtEntry new_r = {
        ert_pack_word0(Q4ExpertTier::LOC_VRAM_SLOT,
                       is_entry_boundary_layer(ram_layer, num_layers)
                           ? Q4ErtLockState::PINNED
                           : Q4ErtLockState::UNLOCKED,
                       static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                       r_sealed,
                       victim_vram_slot,
                       kErtInvalidRamSlot),
        r_cur.word1
    };

    const Q4Error ev = validate_ert_entry(vram_layer, new_v, num_layers, allow_exit_boundary_ram4p5_);
    if (ev != Q4Error::OK) {
        return ev;
    }
    const Q4Error er = validate_ert_entry(ram_layer, new_r, num_layers, allow_exit_boundary_ram4p5_);
    if (er != Q4Error::OK) {
        return er;
    }

    table_.entries[v_flat] = new_v;
    table_.entries[r_flat] = new_r;
    ram_ptrs_[v_flat] = cand_ram_ptr;
    ram_ptrs_[r_flat] = nullptr;
    return Q4Error::OK;
}

Q4Error ErtTable::validate_all(uint32_t num_layers) const noexcept {
    return verify_ert_hybrid_invariants(num_layers, allow_exit_boundary_ram4p5_);
}

Q4Error ErtTable::verify_ert_hybrid_invariants(uint32_t num_layers,
                                               bool allow_exit_boundary_ram4p5) const noexcept {
    const uint32_t total = num_layers * kExpertsPerLayer;
    if (total > kErtEntryCount) {
        return Q4Error::INVALID_FORMAT_ID;
    }
    for (uint32_t l = 0; l < num_layers; ++l) {
        for (uint32_t e = 0; e < kExpertsPerLayer; ++e) {
            const Q4Error err = validate_ert_entry(
                l, table_.entries[ert_flat_index(l, e)], num_layers, allow_exit_boundary_ram4p5);
            if (err != Q4Error::OK) {
                return err;
            }
        }
    }
    return Q4Error::OK;
}

} // namespace qwen4::runtime
