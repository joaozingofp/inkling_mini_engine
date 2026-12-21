#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/kv_page_abi.h"
#include "vk_context.h"

namespace qwen4::runtime {

struct VramArenaConfig {
    uint64_t arena_bytes         = 256ULL * 1024ULL * 1024ULL; // Multiple of 2 MiB (e.g. 6,172 / 5,462 / 4,280 MiB)
    uint32_t qsa_layer_count     = kNumMainQsaLayers;          // 10 (main only) or 11 (main + elastic MTP L10)
    uint32_t qsa_idx_slabs       = kQsaIdxSlabsMain32k;        // 6 (32k), 42 (264k 10L), or 46 (264k 11L)
    uint32_t qsa_kv_slabs        = kQsaKvSlabsMain32k;         // 92/101 (32k) or 738/811 (264k)
    uint32_t promo_staging_slots = 0u;                         // 0 (Headless) or 8 (Wayland)
    bool     elastic_vram        = false;                      // Slice 4A/6: grow KV top-down & lend unused middle to ram_4p5 shadow slots
    uint32_t initial_kv_slabs    = 16u;                        // Initial active KV slabs when elastic_vram==true
};

// Single-allocation Bidirectional 2 MiB Unified BDA VRAM Arena:
//   - Top-down:  QSA FP8 indexer slabs (6/42 x 2 MiB) + QSA NVFP4 KV slabs (92/738 x 2 MiB)
//   - Bottom-up: Native 4.5-bpw NVFP4 expert slots (1,773,568 B each) + optional Wayland promo_staging
class VramArena {
public:
    VramArena() noexcept = default;
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    Q4Status init(const VkContext& vk, const VramArenaConfig& cfg, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return buffer_ != VK_NULL_HANDLE; }
    VkBuffer buffer() const noexcept { return buffer_; }
    VkDeviceMemory memory() const noexcept { return memory_; }
    VkDeviceAddress base_bda() const noexcept { return base_bda_; }
    uint64_t arena_bytes() const noexcept { return arena_bytes_; }

    uint32_t qsa_layer_count() const noexcept { return qsa_layer_count_; }
    uint32_t qsa_idx_slab_count() const noexcept { return qsa_idx_slabs_; }
    uint32_t qsa_kv_slab_count() const noexcept { return qsa_kv_slabs_; }
    uint32_t active_kv_slab_count() const noexcept { return active_kv_slabs_; }
    uint32_t base_hot_expert_slot_count() const noexcept { return base_hot_expert_slots_; }
    uint32_t hot_expert_slot_count() const noexcept { return hot_expert_slots_; }
    uint32_t elastic_slot_count() const noexcept {
        return (hot_expert_slots_ > base_hot_expert_slots_)
                   ? (hot_expert_slots_ - base_hot_expert_slots_)
                   : 0u;
    }
    bool     elastic_vram_enabled() const noexcept { return elastic_vram_; }
    uint32_t promo_staging_slot_count() const noexcept { return promo_staging_slots_; }
    uint64_t top_down_frontier_offset() const noexcept { return top_frontier_off_; }
    uint64_t bottom_up_end_offset() const noexcept { return bottom_end_off_; }

    // Computes required top-down KV slabs for `target_seq_len` (page-major across `num_qsa_layers` QSA layers)
    // including `safety_margin_slabs` (>= 4 slabs = 8 MiB headroom).
    static uint32_t required_kv_slabs_for_seq_len(uint32_t target_seq_len,
                                                  uint32_t max_kv_slabs,
                                                  uint32_t safety_margin_slabs = 4u,
                                                  uint32_t min_slabs = 16u,
                                                  uint32_t num_qsa_layers = kNumMainQsaLayers) noexcept;

    uint32_t required_kv_slabs(uint32_t target_seq_len,
                               uint32_t safety_margin_slabs = 4u,
                               uint32_t min_slabs = 16u) const noexcept {
        return required_kv_slabs_for_seq_len(
            target_seq_len, qsa_kv_slabs_, safety_margin_slabs, min_slabs, qsa_layer_count_);
    }

    // Adjusts the active top-down KV slab watermark (clamped to [min, qsa_kv_slabs_]) and
    // recomputes `top_frontier_off_` and `hot_expert_slots_`. Returns new `hot_expert_slots_`.
    uint32_t set_active_kv_slabs(uint32_t new_active_kv_slabs) noexcept;

    // Top-down 2 MiB slab offsets & BDA addresses (returns 0 if out of range).
    uint64_t idx_slab_offset(uint32_t slab_idx) const noexcept;
    VkDeviceAddress idx_slab_bda(uint32_t slab_idx) const noexcept;
    uint64_t kv_slab_offset(uint32_t slab_idx) const noexcept;
    VkDeviceAddress kv_slab_bda(uint32_t slab_idx) const noexcept;

    // Bottom-up native 4.5-bpw expert slot offsets & BDA addresses.
    uint64_t expert_slot_offset(uint32_t slot_idx) const noexcept;
    VkDeviceAddress expert_slot_bda(uint32_t slot_idx) const noexcept;
    uint64_t promo_slot_offset(uint32_t promo_idx) const noexcept;
    VkDeviceAddress promo_slot_bda(uint32_t promo_idx) const noexcept;

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceAddress base_bda_ = 0;

    uint64_t arena_bytes_ = 0;
    uint32_t qsa_layer_count_ = kNumMainQsaLayers;
    uint32_t qsa_idx_slabs_ = 0;
    uint32_t qsa_kv_slabs_ = 0;
    uint32_t active_kv_slabs_ = 0;
    uint32_t base_hot_expert_slots_ = 0;
    uint32_t hot_expert_slots_ = 0;
    uint32_t promo_staging_slots_ = 0;
    bool     elastic_vram_ = false;
    uint64_t top_frontier_off_ = 0;
    uint64_t bottom_end_off_ = 0;
};

} // namespace qwen4::runtime
