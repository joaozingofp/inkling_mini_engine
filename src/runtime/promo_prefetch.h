#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "io/q4k_reader.h"
#include "runtime/ert_table.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"
#include "runtime/vram_arena.h"

namespace qwen4::runtime {

// ============================================================================
// Wayland HQ-2-Strict Native 4.5-bpw Promotion, EWMA >= 85% Prefetch & ResSkip
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §6.1–§6.3 & DEAD_ENDS #21, #32, #55
//
// HARD INVARIANTS:
// 1. HQ-2: NEVER promote Q3_SYM_E4M3 (format_id=1) RAM slots into VRAM.
//    Every VRAM promotion reads native 4.5-bpw (1,773,568 B) strictly from
//    .q4k slab_4p5 -> StagingRing -> VramArena hot slot.
// 2. Submit-Boundary Atomicity (#21): ERT mutations happen ONLY between
//    Wayland 10-layer block submits (zero mid-submit mutation, zero UAF).
// 3. B0 Engram Pause: NVMe promos/prefetch are hard-paused during B0 (L0..9)
//    until engram_done_seq posts; max <= 2 promos/block on B1..B3.
// 4. Opt-in ResSkip (#32): 32-token k=8 warmup before disk-miss skipping.
// ============================================================================

inline constexpr uint32_t kMaxPromosPerWaylandBlock  = 2u;
inline constexpr uint32_t kQuarantineRingSlots       = 24u;   // 32 MiB Slice-0 quarantine ring (24 * 1.32 MiB)
inline constexpr uint32_t kResSkipWarmupTokens       = 32u;   // #32: 32-tok k=8 warmup
inline constexpr float    kEwmaPrefetchMinAccuracy   = 0.85f; // #55: EWMA >= 85% gate
inline constexpr float    kEwmaAlpha                 = 0.125f;

struct PromoPrefetchConfig {
    bool     wayland_mode          = false; // Promotions & ResSkip are Wayland-only (Headless has 0 disk experts)
    bool     resskip_enabled       = false; // Opt-in (#32)
    float    resskip_thresh        = 0.04f; // 0.04 Coding / 0.07 Prose
    uint32_t max_promos_per_block  = kMaxPromosPerWaylandBlock;
    uint32_t resskip_warmup_tokens = kResSkipWarmupTokens;
    uint32_t num_layers            = kNumLayers;
};

struct PromoPrefetchStats {
    uint64_t promotions_completed   = 0;
    uint64_t promotions_paused_b0   = 0;
    uint64_t hq2_violations_blocked = 0;
    uint64_t prefetches_issued      = 0;
    uint64_t prefetches_hit         = 0;
    uint64_t skipped_disk_count     = 0;
    uint64_t warmup_tokens_seen     = 0;
    uint64_t submit_boundary_commits = 0;
    float    ewma_prefetch_accuracy = 1.0f;
};

struct PromoCandidate {
    uint32_t layer_id  = 0;
    uint32_t expert_id = 0;
    uint32_t score     = 0;
};

class PromoPrefetchController {
public:
    PromoPrefetchController() noexcept = default;

    void init(const PromoPrefetchConfig& cfg, uint32_t total_vram_hot_slots) noexcept;
    void reset_stats() noexcept;
    void clear_pending_promos() noexcept { pending_promos_.clear(); }
    void reset_all() noexcept {
        pending_promos_.clear();
        reset_stats();
    }

    const PromoPrefetchConfig& config() const noexcept { return cfg_; }
    const PromoPrefetchStats& stats() const noexcept { return stats_; }

    // Records observed routing hits/misses for a layer (updates heat & EWMA prefetch tracking).
    void observe_layer_routing(uint32_t layer_id,
                               const uint8_t* topk_experts,
                               uint32_t count,
                               const ErtTable& ert) noexcept;

    // Advances token counter for ResSkip 32-token k=8 warmup (#32).
    void on_token_complete() noexcept;

    // Returns true if ResSkip is armed (opt-in enabled, Wayland mode, warmup >= 32 tokens).
    bool resskip_active() const noexcept;
    float active_resskip_thresh() const noexcept { return resskip_active() ? cfg_.resskip_thresh : 0.0f; }

    // Records disk experts skipped by GPU ResSkip for telemetry.
    void record_resskip_skipped(uint32_t count) noexcept { stats_.skipped_disk_count += count; }

    // Submit-boundary native 4.5-bpw promotion (HQ-2 strict, #21 safe).
    // - block_idx == 0 (B0 L0..9): hard-paused if !engram_done_posted (returns OK with 0 promos).
    // - block_idx in 1..3 (B1..B3): promotes up to max_promos_per_block hot interior experts
    //   strictly from `q4k.read_slot_4p5()` -> StagingRing -> VramArena hot slot,
    //   updating `ert` atomically before the next block submit.
    // Returns number of promotions committed in `*out_promoted` (<= 2).
    Q4Status execute_submit_boundary_promos(uint32_t block_idx,
                                            bool engram_done_posted,
                                            const VkContext& vk,
                                            const StagingRing& staging,
                                            const VramArena& arena,
                                            const io::Q4kReader& q4k,
                                            ErtTable& ert,
                                            uint32_t* out_promoted = nullptr,
                                            std::string* err = nullptr);

    // Explicit HQ-2 guard test helper: attempts to promote directly from a RAM slot into VRAM.
    // Always refuses Q3_SYM_E4M3 with Q4Status::INVALID_PROMO_FORMAT and increments hq2_violations_blocked.
    Q4Status try_promote_from_ram_slot_guarded(uint32_t layer_id,
                                               uint32_t expert_id,
                                               uint32_t dst_vram_slot,
                                               ErtTable& ert) noexcept;

    // EWMA >= 85% prefetch admission check (#55) for interior 3.5-bpw quarantine ring.
    bool prefetch_admitted() const noexcept {
        return stats_.ewma_prefetch_accuracy >= kEwmaPrefetchMinAccuracy;
    }

    // Registers a prefetched expert into the 24-slot quarantine ring and updates EWMA on future observation.
    bool record_quarantine_prefetch(uint32_t layer_id, uint32_t expert_id) noexcept;

private:
    uint32_t select_eviction_victim_slot(const ErtTable& ert,
                                         uint32_t* out_victim_layer,
                                         uint32_t* out_victim_expert) const noexcept;

    PromoPrefetchConfig cfg_{};
    PromoPrefetchStats  stats_{};
    uint32_t            total_vram_hot_slots_ = 0u;
    uint32_t            epoch_                = 0u;

    std::array<uint32_t, kErtEntryCount> heat_{};
    std::vector<PromoCandidate>          pending_promos_;

    // 24-slot Slice-0 quarantine ring tracking prefetched flat expert indices
    std::array<uint32_t, kQuarantineRingSlots> quarantine_ring_{};
    uint32_t                                   quarantine_head_ = 0u;
};

} // namespace qwen4::runtime
