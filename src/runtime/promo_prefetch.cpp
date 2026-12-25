#include "runtime/promo_prefetch.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace qwen4::runtime {

void PromoPrefetchController::init(const PromoPrefetchConfig& cfg, uint32_t total_vram_hot_slots) noexcept {
    cfg_                  = cfg;
    if (cfg_.headless_lfu_cadence == 0u) {
        cfg_.headless_lfu_cadence = kHeadlessLfuDefaultCadence;
    }
    if (cfg_.headless_lfu_max_swaps == 0u) {
        cfg_.headless_lfu_max_swaps = kHeadlessLfuMaxSwapsPerStep;
    }
    if (cfg_.headless_lfu_age_period == 0u) {
        cfg_.headless_lfu_age_period = kHeadlessLfuDefaultAgePeriod;
    }
    has_elastic_ = false;
    base_vram_hot_slots_  = total_vram_hot_slots;
    total_vram_hot_slots_ = total_vram_hot_slots;
    reset_all();
}

void PromoPrefetchController::reset_all() noexcept {
    epoch_                     = 0u;
    headless_committed_tokens_ = 0ULL;
    headless_next_swap_token_  = cfg_.headless_lfu_adaptive_cadence
                                     ? std::min<uint64_t>(cfg_.headless_lfu_cadence, 8ULL)
                                     : cfg_.headless_lfu_cadence;
    headless_next_age_token_   = cfg_.headless_lfu_age_period;
    pressure = {};
    protected_until_.fill(0);
    blocked_exit_cap = blocked_asym_shadow = mid_decode_slab_evictions = 0;
    heat_.fill(0u);
    pending_promos_.clear();
    quarantine_ring_.fill(UINT32_MAX);
    quarantine_head_ = 0u;
    reset_stats();
}

void PromoPrefetchController::reset_stats() noexcept {
    stats_ = {};
    stats_.ewma_prefetch_accuracy = 1.0f;
}

void PromoPrefetchController::seed_headless_vram_prior(const ErtTable& ert) noexcept {
    heat_.fill(0u);
    headless_committed_tokens_ = 0ULL;
    headless_next_swap_token_  = cfg_.headless_lfu_adaptive_cadence
                                     ? std::min<uint64_t>(cfg_.headless_lfu_cadence, 8ULL)
                                     : cfg_.headless_lfu_cadence;
    headless_next_age_token_   = cfg_.headless_lfu_age_period;
    if (cfg_.headless_lfu_boot_prior == 0u) return;

    for (uint32_t l = 2u; l < cfg_.num_layers; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& ent = ert.entry(l, e);
            if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT &&
                ert_get_lock_state(ent) == Q4ErtLockState::UNLOCKED) {
                heat_[ert_flat_index(l, e)] = cfg_.headless_lfu_boot_prior;
            }
        }
    }
}

void PromoPrefetchController::observe_committed_layer_routing(uint32_t layer_id,
                                                              const uint8_t* topk_experts,
                                                              uint32_t count) noexcept {
    if (topk_experts == nullptr || layer_id < 2u || layer_id >= cfg_.num_layers) return;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t eid = topk_experts[i];
        if (eid >= kExpertsPerLayer) continue;
        const uint32_t flat = ert_flat_index(layer_id, eid);
        if (heat_[flat] < 0xFFFFu) {
            ++heat_[flat];
        }
    }
}

bool PromoPrefetchController::advance_headless_committed_tokens(uint32_t count) noexcept {
    if (!headless_lfu_active() || count == 0u) return false;
    headless_committed_tokens_ += count;
    if (headless_committed_tokens_ >= headless_next_swap_token_) {
        uint64_t cadence = std::max<uint64_t>(1ULL, cfg_.headless_lfu_cadence);
        if (cfg_.headless_lfu_adaptive_cadence) {
            if (headless_committed_tokens_ < 128ULL) {
                cadence = std::min<uint64_t>(cadence, 8ULL);
            } else if (headless_committed_tokens_ < 256ULL) {
                cadence = std::max<uint64_t>(cadence, 24ULL);
            } else {
                cadence = std::max<uint64_t>(cadence, 32ULL);
            }
        }
        while (headless_next_swap_token_ <= headless_committed_tokens_) {
            headless_next_swap_token_ += cadence;
        }
        return true;
    }
    return false;
}

void PromoPrefetchController::note_headless_swap_batch_result(uint32_t swaps_done) noexcept {
    if (!headless_lfu_active() || !cfg_.headless_lfu_adaptive_cadence) return;
    if (swaps_done == 0u) {
        const uint64_t backoff = (headless_committed_tokens_ >= 256ULL)
                                     ? std::max<uint64_t>(cfg_.headless_lfu_cadence, 32ULL)
                                     : std::max<uint64_t>(cfg_.headless_lfu_cadence, 24ULL);
        const uint64_t target = headless_committed_tokens_ + backoff;
        if (headless_next_swap_token_ < target) {
            headless_next_swap_token_ = target;
        }
    }
}

void PromoPrefetchController::seed_expert_heat(uint32_t layer_id,
                                               uint32_t expert_id,
                                               uint16_t min_heat) noexcept {
    if (layer_id < 2u || layer_id >= cfg_.num_layers || expert_id >= kExpertsPerLayer) return;
    const uint32_t flat = ert_flat_index(layer_id, expert_id);
    if (heat_[flat] < min_heat) {
        heat_[flat] = min_heat;
    }
}

void PromoPrefetchController::maybe_age_headless_heat() noexcept {
    if (!headless_lfu_active()) return;
    if (headless_committed_tokens_ >= headless_next_age_token_) {
        const uint64_t period = std::max<uint64_t>(1ULL, cfg_.headless_lfu_age_period);
        while (headless_next_age_token_ <= headless_committed_tokens_) {
            for (uint16_t& h : heat_) {
                h = static_cast<uint16_t>(h >> 1u);
            }
            headless_next_age_token_ += period;
        }
    }
}

void PromoPrefetchController::select_headless_lfu_swaps(const ErtTable& ert,
                                                        std::vector<HeadlessSwapPair>* out_swaps,
                                                        uint32_t native_slots) noexcept {
    if (out_swaps == nullptr) return;
    out_swaps->clear();
    if (!headless_lfu_active()) return;

    const uint32_t max_k = std::min<uint32_t>(cfg_.headless_lfu_max_swaps, kHeadlessLfuMaxSwapsCap);
    if (max_k == 0u) return;

    struct RankedSlot {
        uint32_t layer  = 0u;
        uint32_t expert = 0u;
        double heat = 0;
    };

    // Keep independent shortlists so a blocked exit or Q3 pair cannot
    // hide a legal interior or native swap.
    struct Queue {
        RankedSlot slots[kHeadlessLfuMaxSwapsCap]{};
        uint32_t count = 0, next = 0;
        void add(RankedSlot slot, uint32_t limit, bool candidate) {
            for (uint32_t i = 0; i < count; ++i) {
                const auto& x = slots[i];
                if (slot.heat == x.heat ? ert_flat_index(slot.layer, slot.expert) < ert_flat_index(x.layer, x.expert)
                                        : (candidate ? slot.heat > x.heat : slot.heat < x.heat))
                    std::swap(slots[i], slot);
            }
            if (count < limit) slots[count++] = slot;
        }
    };
    Queue candidates[2], victims[4];
    uint32_t exits = 0, capacity = 0;

    auto cand_better = [](const RankedSlot& a, const RankedSlot& b) noexcept -> bool {
        if (a.heat != b.heat) return a.heat > b.heat;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    };
    auto victim_better = [](const RankedSlot& a, const RankedSlot& b) noexcept -> bool {
        if (a.heat != b.heat) return a.heat < b.heat;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    };

    const bool allow_exit_ram4p5 = ert.allow_exit_boundary_ram4p5();
    const bool elastic_only_victims = has_elastic_ || total_vram_hot_slots_ > base_vram_hot_slots_;
    for (uint32_t l = 2u; l < cfg_.num_layers; ++l) {
        const bool is_exit_bnd = is_exit_boundary_layer(l, cfg_.num_layers);
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& ent = ert.entry(l, e);
            const Q4ExpertTier tier = ert_get_tier(ent);
            const Q4ErtLockState lock = ert_get_lock_state(ent);
            const uint8_t fmt = ert_get_format_id(ent);
            const uint16_t h = heat_[ert_flat_index(l, e)];

            if (tier == Q4ExpertTier::LOC_RAM_SLOT) {
                // HQ-2 strict: ONLY NVFP4_4_5BPW (0) RAM slots are eligible for zero-NVMe swap.
                // 2-hit TinyLFU minimum: cand_heat >= 2.
                if (lock != Q4ErtLockState::UNLOCKED ||
                    fmt != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW) ||
                    h < 2u ||
                    ert.ram_slot_ptr(l, e) == nullptr) {
                    continue;
                }
                const RankedSlot s{l, e, score(l, e)};
                candidates[is_exit_bnd].add(s, max_k, true);
            } else if (tier == Q4ExpertTier::LOC_VRAM_SLOT) {
                if (ert_get_vram_slot(ent) >= base_vram_hot_slots_ &&
                    ert_get_vram_slot(ent) < total_vram_hot_slots_) {
                    ++capacity;
                    exits += is_exit_bnd;
                }
                // HQ-3 strict: NEVER evict PINNED slots (L00-L01) or L38-L39 when exit unpin is disabled.
                if (lock != Q4ErtLockState::UNLOCKED ||
                    fmt != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW) ||
                    (is_exit_bnd && !allow_exit_ram4p5)) {
                    continue;
                }
                const uint32_t vslot = ert_get_vram_slot(ent);
                if (vslot >= total_vram_hot_slots_ || protected_hot(l, e)) {
                    continue;
                }
                // Slice 6 Part B: When elastic shadow slots are active, restrict fast LFU victims
                // strictly to elastic shadow slots (preserved ram_slot_idx -> ZERO D2H copy!).
                if (elastic_only_victims) {
                    if (vslot < base_vram_hot_slots_ ||
                        ert_get_ram_slot(ent) > kErtMaxValidRamSlot) {
                        continue;
                    }
                }
                const RankedSlot s{l, e, score(l, e)};
                const bool slab = elastic_only_victims && ert_get_ram_slot(ent) >= native_slots;
                if (slab && (headless_committed_tokens_ < protected_until_[ert_flat_index(l, e)] + 96u || headless_committed_tokens_ < 128u)) {
                    ++blocked_asym_shadow;
                    continue;
                }
                victims[2 * slab + is_exit_bnd].add(s, max_k, false);
            }
        }
    }

    while (out_swaps->size() < max_k) {
        Queue* best_c = nullptr;
        Queue* best_v = nullptr;
        for (unsigned ci = 0; ci < 2; ++ci) {
            auto& cq = candidates[ci];
            if (cq.next == cq.count) continue;
            const auto& c = cq.slots[cq.next];
            for (unsigned vi = 0; vi < 4; ++vi) {
                auto& vq = victims[vi];
                if (vq.next == vq.count) continue;
                const auto& v = vq.slots[vq.next];
                const bool slab = (vi & 2u) != 0;
                const bool grows_exit = capacity && ci == 1 && !(vi & 1u);
                if (!allow_mid_swap(c.heat, v.heat, slab,
                                    protected_until_[ert_flat_index(v.layer, v.expert)],
                                    grows_exit, exits, capacity)) continue;
                if (!best_c || cand_better(c, best_c->slots[best_c->next]) ||
                    (best_c == &cq && victim_better(v, best_v->slots[best_v->next]))) {
                    best_c = &cq;
                    best_v = &vq;
                }
            }
        }
        if (!best_c) break;
        const auto c = best_c->slots[best_c->next++];
        const auto v = best_v->slots[best_v->next++];
        if (capacity) {
            exits -= is_exit_boundary_layer(v.layer, cfg_.num_layers);
            exits += is_exit_boundary_layer(c.layer, cfg_.num_layers);
        }
        out_swaps->push_back({v.layer, v.expert, c.layer, c.expert,
                              expert_heat(c.layer, c.expert), expert_heat(v.layer, v.expert)});
    }
}

void PromoPrefetchController::observe_layer_routing(uint32_t layer_id,
                                                    const uint8_t* topk_experts,
                                                    uint32_t count,
                                                    const ErtTable& ert) noexcept {
    if (topk_experts == nullptr || layer_id >= cfg_.num_layers) return;
    ++epoch_;

    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t eid  = topk_experts[i];
        if (eid >= kExpertsPerLayer) continue;
        const uint32_t flat = ert_flat_index(layer_id, eid);
        heat_[flat] = static_cast<uint16_t>(std::min<uint32_t>(static_cast<uint32_t>(heat_[flat]) + 1u, 0xFFFFu));

        // Check quarantine ring hit for EWMA prefetch accuracy (#55)
        for (uint32_t q = 0u; q < kQuarantineRingSlots; ++q) {
            if (quarantine_ring_[q] == flat) {
                quarantine_ring_[q] = UINT32_MAX;
                ++stats_.prefetches_hit;
                stats_.ewma_prefetch_accuracy =
                    (1.0f - kEwmaAlpha) * stats_.ewma_prefetch_accuracy + kEwmaAlpha * 1.0f;
                break;
            }
        }

        // Enqueue hot non-VRAM interior experts as Wayland slab_4p5 promotion candidates
        if (cfg_.wayland_mode && !is_boundary_layer(layer_id, cfg_.num_layers)) {
            const Q4ErtEntry& e = ert.entry(layer_id, eid);
            if (ert_get_tier(e) != Q4ExpertTier::LOC_VRAM_SLOT && heat_[flat] >= 2u) {
                bool exists = false;
                for (auto& c : pending_promos_) {
                    if (c.layer_id == layer_id && c.expert_id == eid) {
                        c.score = heat_[flat];
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    pending_promos_.push_back({layer_id, eid, heat_[flat]});
                }
            }
        }
    }
}

void PromoPrefetchController::on_token_complete() noexcept {
    ++stats_.warmup_tokens_seen;
}

bool PromoPrefetchController::resskip_active() const noexcept {
    return cfg_.wayland_mode &&
           cfg_.resskip_enabled &&
           (stats_.warmup_tokens_seen >= cfg_.resskip_warmup_tokens);
}

Q4Status PromoPrefetchController::try_promote_from_ram_slot_guarded(uint32_t layer_id,
                                                                    uint32_t expert_id,
                                                                    uint32_t dst_vram_slot,
                                                                    ErtTable& ert) noexcept {
    const Q4Error e = ert.promote_from_ram_to_vram(layer_id, expert_id, dst_vram_slot, cfg_.num_layers);
    if (e == Q4Error::INVALID_PROMO_FORMAT) {
        ++stats_.hq2_violations_blocked;
    }
    return to_q4_status(e);
}

bool PromoPrefetchController::record_quarantine_prefetch(uint32_t layer_id, uint32_t expert_id) noexcept {
    if (!prefetch_admitted() || layer_id >= cfg_.num_layers || expert_id >= kExpertsPerLayer) {
        return false;
    }
    const uint32_t flat = ert_flat_index(layer_id, expert_id);
    // If evicting an unused prior prefetch from the ring, decay EWMA accuracy
    if (quarantine_ring_[quarantine_head_] != UINT32_MAX) {
        stats_.ewma_prefetch_accuracy =
            (1.0f - kEwmaAlpha) * stats_.ewma_prefetch_accuracy + kEwmaAlpha * 0.0f;
    }
    quarantine_ring_[quarantine_head_] = flat;
    quarantine_head_ = (quarantine_head_ + 1u) % kQuarantineRingSlots;
    ++stats_.prefetches_issued;
    return true;
}

uint32_t PromoPrefetchController::select_eviction_victim_slot(const ErtTable& ert,
                                                              uint32_t* out_victim_layer,
                                                              uint32_t* out_victim_expert) const noexcept {
    *out_victim_layer  = UINT32_MAX;
    *out_victim_expert = UINT32_MAX;

    uint32_t best_slot = kErtInvalidVramSlot;
    uint32_t min_heat  = UINT32_MAX;

    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        // HQ-3: NEVER evict boundary-pinned layers (L0, L1, L38, L39)
        if (is_boundary_layer(l, cfg_.num_layers)) continue;
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& entry = ert.entry(l, e);
            if (ert_get_tier(entry) != Q4ExpertTier::LOC_VRAM_SLOT) continue;
            if (ert_get_lock_state(entry) == Q4ErtLockState::PINNED) continue;
            const uint32_t vslot = ert_get_vram_slot(entry);
            if (vslot >= total_vram_hot_slots_) continue;
            const uint32_t h = heat_[ert_flat_index(l, e)];
            if (h < min_heat) {
                min_heat           = h;
                best_slot          = vslot;
                *out_victim_layer  = l;
                *out_victim_expert = e;
            }
        }
    }
    return best_slot;
}

Q4Status PromoPrefetchController::execute_submit_boundary_promos(uint32_t block_idx,
                                                                 bool engram_done_posted,
                                                                 const VkContext& vk,
                                                                 const StagingRing& staging,
                                                                 const VramArena& arena,
                                                                 const io::Q4kReader& q4k,
                                                                 ErtTable& ert,
                                                                 uint32_t* out_promoted,
                                                                 std::string* err) {
    if (out_promoted != nullptr) *out_promoted = 0u;

    if (!cfg_.wayland_mode || pending_promos_.empty()) {
        return Q4Status::OK;
    }

    // Hard Law: pause NVMe promotions during B0 (L0..9) until engram_done_seq posts
    if (block_idx == 0u && !engram_done_posted) {
        ++stats_.promotions_paused_b0;
        return Q4Status::OK;
    }

    // Sort candidates by descending heat
    std::sort(pending_promos_.begin(), pending_promos_.end(),
              [](const PromoCandidate& a, const PromoCandidate& b) {
                  return a.score > b.score;
              });

    const uint32_t limit = std::min<uint32_t>(cfg_.max_promos_per_block,
                                              static_cast<uint32_t>(pending_promos_.size()));

    void* slot_raw = nullptr;
    if (posix_memalign(&slot_raw, kPageAlignBytes, kSlot4p5Bytes) != 0 || slot_raw == nullptr) {
        if (err) *err = "promo_prefetch: posix_memalign(kSlot4p5Bytes) failed";
        return Q4Status::OUT_OF_MEMORY;
    }
    auto* slot_buf = reinterpret_cast<Q4Nvfp4ExpertSlot*>(slot_raw);

    uint32_t promoted = 0u;
    size_t   consumed = 0u;

    for (size_t i = 0u; i < pending_promos_.size() && promoted < limit; ++i) {
        const PromoCandidate cand = pending_promos_[i];
        consumed = i + 1u;

        // Skip if already in VRAM
        const Q4ErtEntry& cur = ert.entry(cand.layer_id, cand.expert_id);
        if (ert_get_tier(cur) == Q4ExpertTier::LOC_VRAM_SLOT) continue;

        uint32_t victim_l = UINT32_MAX;
        uint32_t victim_e = UINT32_MAX;
        const uint32_t dst_vslot = select_eviction_victim_slot(ert, &victim_l, &victim_e);
        if (dst_vslot == kErtInvalidVramSlot) {
            break; // No evictable interior VRAM slot available
        }

        // HQ-2 STRICT: Source native 4.5-bpw NVFP4 strictly from .q4k slab_4p5 (NEVER from 3.5-bpw RAM!)
        const uint32_t flat_idx = ert_flat_index(cand.layer_id, cand.expert_id);
        Q4Status st = q4k.read_slot_4p5(flat_idx, slot_buf, true, err);
        if (!is_ok(st)) {
            std::free(slot_raw);
            return st;
        }

        const uint64_t dst_off = arena.expert_slot_offset(dst_vslot);
        st = staging.upload_to_vram(vk, slot_buf, kSlot4p5Bytes, arena.buffer(), dst_off, 1u, err);
        if (!is_ok(st)) {
            std::free(slot_raw);
            return st;
        }

        // Submit-boundary atomic ERT update (#21): demote victim (preserving its RAM slot if present),
        // then promote candidate with explicit NVFP4_4_5BPW format_id = 0.
        if (victim_l != UINT32_MAX && victim_e != UINT32_MAX) {
            const Q4ErtEntry& ve = ert.entry(victim_l, victim_e);
            const uint32_t v_ram = ert_get_ram_slot(ve);
            const Q4ExpertTier demoted_tier =
                (v_ram != kErtInvalidRamSlot) ? Q4ExpertTier::LOC_RAM_SLOT : Q4ExpertTier::LOC_DISK_ONLY;
            const uint8_t demoted_fmt =
                (v_ram != kErtInvalidRamSlot)
                    ? static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3)
                    : static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
            (void)ert.set_entry(victim_l, victim_e, demoted_tier, Q4ErtLockState::UNLOCKED,
                                demoted_fmt, false, kErtInvalidVramSlot, v_ram,
                                ert.ram_slot_ptr(victim_l, victim_e), cfg_.num_layers);
        }

        const Q4Error pe = ert.promote_to_vram(
            cand.layer_id,
            cand.expert_id,
            static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
            dst_vslot,
            cfg_.num_layers);
        if (pe != Q4Error::OK) {
            std::free(slot_raw);
            if (err) *err = "promo_prefetch: ErtTable::promote_to_vram failed";
            return to_q4_status(pe);
        }

        ++promoted;
        ++stats_.promotions_completed;
        ++stats_.submit_boundary_commits;
    }

    std::free(slot_raw);

    if (consumed > 0u) {
        pending_promos_.erase(pending_promos_.begin(),
                              pending_promos_.begin() + static_cast<std::ptrdiff_t>(consumed));
    }

    if (out_promoted != nullptr) *out_promoted = promoted;
    return Q4Status::OK;
}

} // namespace qwen4::runtime
