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

// Milestone 1F Slice 3 / Slice 5: Headless Submit-Boundary HQ-2 TinyLFU (Zero-NVMe RAM<->VRAM 4.5-bpw Swap)
inline constexpr uint32_t kHeadlessLfuDefaultCadence   = 16u;
inline constexpr uint32_t kHeadlessLfuMaxSwapsPerStep  = 4u;
inline constexpr uint32_t kHeadlessLfuMaxSwapsCap      = 8u;
inline constexpr uint32_t kHeadlessLfuDefaultAgePeriod = 128u;
inline constexpr uint16_t kHeadlessLfuDefaultBootPrior = 2u;

struct PromoPrefetchConfig {
    bool     wayland_mode              = false; // Wayland block-boundary NVMe promo & ResSkip
    bool     resskip_enabled           = false; // Opt-in (#32)
    float    resskip_thresh            = 0.04f; // 0.04 Coding / 0.07 Prose
    uint32_t max_promos_per_block      = kMaxPromosPerWaylandBlock;
    uint32_t resskip_warmup_tokens     = kResSkipWarmupTokens;
    uint32_t num_layers                = kNumLayers;
    // Milestone 1F Slice 3 / Slice 6: Headless TinyLFU RAM<->VRAM 4.5-bpw Swap Policy
    bool     headless_lfu_enabled          = false;
    uint32_t headless_lfu_cadence          = kHeadlessLfuDefaultCadence;
    uint32_t headless_lfu_max_swaps        = kHeadlessLfuMaxSwapsPerStep;
    uint32_t headless_lfu_age_period       = kHeadlessLfuDefaultAgePeriod;
    uint16_t headless_lfu_boot_prior       = kHeadlessLfuDefaultBootPrior;
    bool     headless_lfu_adaptive_cadence = true;  // Slice 6: 8 tok (<128) -> 24 tok (128..255) -> 32 tok (256+)
    bool     allow_nvme_promo_headless     = false;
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

struct HeadlessSwapPair {
    uint32_t vram_layer  = 0u;
    uint32_t vram_expert = 0u;
    uint32_t ram_layer   = 0u;
    uint32_t ram_expert  = 0u;
    uint16_t cand_heat   = 0u;
    uint16_t victim_heat = 0u;
};

class PromoPrefetchController {
public:
    PromoPrefetchController() noexcept = default;

    void init(const PromoPrefetchConfig& cfg, uint32_t total_vram_hot_slots) noexcept;
    void set_base_vram_hot_slots(uint32_t base_vram_hot_slots) noexcept {
        base_vram_hot_slots_ = base_vram_hot_slots;
        has_elastic_ = total_vram_hot_slots_ > base_vram_hot_slots_;
    }
    void set_total_vram_hot_slots(uint32_t total_vram_hot_slots) noexcept {
        total_vram_hot_slots_ = total_vram_hot_slots;
    }
    uint32_t base_vram_hot_slots() const noexcept { return base_vram_hot_slots_; }
    uint32_t total_vram_hot_slots() const noexcept { return total_vram_hot_slots_; }
    void reset_stats() noexcept;
    void clear_pending_promos() noexcept { pending_promos_.clear(); }
    void reset_all() noexcept;

    const PromoPrefetchConfig& config() const noexcept { return cfg_; }
    const PromoPrefetchStats& stats() const noexcept { return stats_; }

    // Headless TinyLFU (M1F Slice 3): active only in Headless mode when explicitly enabled.
    bool headless_lfu_active() const noexcept {
        return !cfg_.wayland_mode && cfg_.headless_lfu_enabled;
    }

    // Seeds boot-ranked UNLOCKED L02..L39 VRAM slots with a gentle initial prior so cold
    // boot-ranked experts are not prematurely churned before real traffic accumulates.
    void seed_headless_vram_prior(const ErtTable& ert) noexcept;

    // Feeds committed-token routed experts (L02..L39) into the TinyLFU frequency table.
    // MUST be called strictly for committed tokens (never speculative rejected drafts).
    void observe_committed_layer_routing(uint32_t layer_id,
                                         const uint8_t* topk_experts,
                                         uint32_t count) noexcept;

    // Advances committed token count and returns true if a cadence window has elapsed.
    bool advance_headless_committed_tokens(uint32_t count) noexcept;

    // Notifies adaptive cadence backoff of how many swaps were executed at the cadence boundary.
    void note_headless_swap_batch_result(uint32_t swaps_done) noexcept;

    // Seeds minimum heat for a prefill-warmed elastic expert so LFU respects prompt warmup.
    void seed_expert_heat(uint32_t layer_id, uint32_t expert_id, uint16_t min_heat) noexcept;

    // Selects up to cfg_.headless_lfu_max_swaps deterministic RAM(4.5-bpw) -> VRAM(4.5-bpw)
    // swap pairs satisfying HQ-2 (NVFP4_4_5BPW only), HQ-3 (never PINNED / L00-L01),
    // 2-hit minimum (cand_heat >= 2), and >= 1.5x hysteresis (cand_heat * 2 >= victim_heat * 3,
    // cand_heat >= victim_heat + 2). When elastic shadow slots are active, restricts fast victims
    // to elastic shadow slots (ZERO D2H copies!).
    void select_headless_lfu_swaps(const ErtTable& ert,
                                   std::vector<HeadlessSwapPair>* out_swaps,
                                   uint32_t native_slots = UINT32_MAX) noexcept;

    uint64_t blocked_exit_cap = 0, blocked_asym_shadow = 0, mid_decode_slab_evictions = 0;
    bool allow_mid_swap(double candidate, double victim, bool slab, uint64_t until,
                        bool grows_exit, uint32_t exits, uint32_t capacity) noexcept {
        if (grows_exit && exits >= capacity / 5u) {
            ++blocked_exit_cap;
            return false;
        }
        // protected_until stores promotion time + 32, including for turn-boundary fills.
        if (slab && (candidate < 2.25 * victim ||
                     headless_committed_tokens_ < until + 96u || headless_committed_tokens_ < 128u)) {
            ++blocked_asym_shadow;
            return false;
        }
        return candidate >= victim * 1.5 && candidate >= victim + 2;
    }

    // Applies periodic TinyLFU halving/aging once committed tokens cross headless_lfu_age_period.
    void maybe_age_headless_heat() noexcept;

    void record_hq2_violation() noexcept { ++stats_.hq2_violations_blocked; }
    struct Pressure {
        double wait_us{};
        uint64_t promotions{}, evictions{}, relocations{};
        double multiplier() const noexcept { return 1.0 + 2.0 * wait_us / (wait_us + 250.0); }
    };
    std::array<Pressure, 40> pressure{};
    bool weighted = true;
    void promoted(uint32_t layer, uint32_t expert) noexcept {
        ++pressure[layer].promotions;
        protected_until_[ert_flat_index(layer, expert)] = headless_committed_tokens_ + 32;
    }
    bool protected_hot(uint32_t layer, uint32_t expert) const noexcept {
        return weighted && headless_committed_tokens_ < protected_until_[ert_flat_index(layer, expert)];
    }
    double score(uint32_t l, uint32_t e) const noexcept {
        return expert_heat(l, e) * (weighted ? pressure[l].multiplier() : 1.0);
    }
    void observe_wait(uint32_t l, double us) noexcept {
        pressure[l].wait_us += 0.08 * (us - pressure[l].wait_us);
    }

    uint16_t expert_heat(uint32_t layer_id, uint32_t expert_id) const noexcept {
        if (layer_id >= cfg_.num_layers || expert_id >= kExpertsPerLayer) return 0u;
        return heat_[ert_flat_index(layer_id, expert_id)];
    }
    uint64_t headless_committed_tokens() const noexcept { return headless_committed_tokens_; }

    // Returns committed tokens remaining until the next Headless TinyLFU swap cadence boundary
    // (0 when Headless TinyLFU is inactive). Used by MtpOrchestrator so no verify batch straddles
    // a cadence swap boundary, guaranteeing 100% 0-ULP M=2/M=3 == M=1 parity under LFU ON.
    uint32_t tokens_until_next_headless_swap() const noexcept {
        if (!headless_lfu_active()) return 0u;
        if (headless_next_swap_token_ <= headless_committed_tokens_) return 1u;
        const uint64_t diff = headless_next_swap_token_ - headless_committed_tokens_;
        return (diff > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(diff);
    }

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
    bool has_elastic_ = false;
    uint32_t            base_vram_hot_slots_       = 0u;
    uint32_t            total_vram_hot_slots_      = 0u;
    uint32_t            epoch_                     = 0u;
    uint64_t            headless_committed_tokens_ = 0ULL;
    uint64_t            headless_next_swap_token_  = kHeadlessLfuDefaultCadence;
    uint64_t            headless_next_age_token_   = kHeadlessLfuDefaultAgePeriod;

    std::array<uint64_t, kErtEntryCount> protected_until_{};
    std::array<uint16_t, kErtEntryCount> heat_{};
    std::vector<PromoCandidate>          pending_promos_;

    // 24-slot Slice-0 quarantine ring tracking prefetched flat expert indices
    std::array<uint32_t, kQuarantineRingSlots> quarantine_ring_{};
    uint32_t                                   quarantine_head_ = 0u;
};

} // namespace qwen4::runtime
