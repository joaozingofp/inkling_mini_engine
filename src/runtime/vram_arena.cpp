#include "vram_arena.h"

namespace qwen4::runtime {

VramArena::~VramArena() {
    shutdown();
}

void VramArena::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (buffer_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, buffer_, nullptr);
            buffer_ = VK_NULL_HANDLE;
        }
        if (memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(device_, memory_, nullptr);
            memory_ = VK_NULL_HANDLE;
        }
    }
    device_ = VK_NULL_HANDLE;
    base_bda_ = 0;
    arena_bytes_ = 0;
    qsa_layer_count_ = kNumMainQsaLayers;
    qsa_idx_slabs_ = 0;
    qsa_kv_slabs_ = 0;
    active_kv_slabs_ = 0;
    base_hot_expert_slots_ = 0;
    hot_expert_slots_ = 0;
    promo_staging_slots_ = 0;
    elastic_vram_ = false;
    top_frontier_off_ = 0;
    bottom_end_off_ = 0;
}

uint32_t VramArena::required_kv_slabs_for_seq_len(uint32_t target_seq_len,
                                                  uint32_t max_kv_slabs,
                                                  uint32_t safety_margin_slabs,
                                                  uint32_t min_slabs,
                                                  uint32_t num_qsa_layers) noexcept {
    if (max_kv_slabs == 0u) return 0u;
    const uint32_t layers = (num_qsa_layers == 0u) ? kNumMainQsaLayers : num_qsa_layers;
    const uint32_t pages_per_layer = (target_seq_len == 0u)
                                         ? 1u
                                         : ((target_seq_len + kQsaKvPageTokens - 1u) / kQsaKvPageTokens);
    const uint64_t total_pages = static_cast<uint64_t>(pages_per_layer) * layers;
    const uint32_t needed = static_cast<uint32_t>(
        (total_pages + kQsaKvPagesPerSlab - 1ULL) / kQsaKvPagesPerSlab);
    const uint32_t with_margin = needed + safety_margin_slabs;
    const uint32_t floor_slabs = (min_slabs < max_kv_slabs) ? min_slabs : max_kv_slabs;
    const uint32_t clamped = (with_margin < floor_slabs) ? floor_slabs : with_margin;
    return (clamped > max_kv_slabs) ? max_kv_slabs : clamped;
}

uint32_t VramArena::set_active_kv_slabs(uint32_t new_active_kv_slabs) noexcept {
    if (qsa_kv_slabs_ == 0u || arena_bytes_ == 0ULL) return hot_expert_slots_;
    const uint32_t clamped = (new_active_kv_slabs > qsa_kv_slabs_)
                                 ? qsa_kv_slabs_
                                 : new_active_kv_slabs;
    active_kv_slabs_ = elastic_vram_ ? clamped : qsa_kv_slabs_;
    const uint64_t active_top_bytes =
        static_cast<uint64_t>(qsa_idx_slabs_ + active_kv_slabs_) * static_cast<uint64_t>(kQsaSlabBytes);
    top_frontier_off_ = arena_bytes_ - active_top_bytes;
    const uint32_t total_4p5_slots = static_cast<uint32_t>(top_frontier_off_ / kSlot4p5Bytes);
    hot_expert_slots_ = (total_4p5_slots > promo_staging_slots_)
                            ? (total_4p5_slots - promo_staging_slots_)
                            : 0u;
    bottom_end_off_ = static_cast<uint64_t>(total_4p5_slots) * static_cast<uint64_t>(kSlot4p5Bytes);
    return hot_expert_slots_;
}

Q4Status VramArena::init(const VkContext& vk, const VramArenaConfig& cfg, std::string* err) {
    shutdown();

    if (!vk.is_initialized() || cfg.arena_bytes == 0 || !is_aligned(cfg.arena_bytes, kQsaSlabBytes)) {
        if (err) *err = "VramArena requires initialized VkContext and 2 MiB-aligned arena_bytes";
        return Q4Status::ALIGNMENT_VIOLATION;
    }

    const uint64_t top_bytes =
        static_cast<uint64_t>(cfg.qsa_idx_slabs + cfg.qsa_kv_slabs) * static_cast<uint64_t>(kQsaSlabBytes);
    if (top_bytes > cfg.arena_bytes) {
        if (err) *err = "Top-down QSA slabs exceed VramArena capacity";
        return Q4Status::VK_VRAM_BUDGET_EXCEEDED;
    }

    const uint64_t top_frontier = cfg.arena_bytes - top_bytes;
    const uint32_t total_4p5_slots = static_cast<uint32_t>(top_frontier / kSlot4p5Bytes);
    if (total_4p5_slots < cfg.promo_staging_slots) {
        if (err) *err = "Insufficient bottom-up VRAM space for promo_staging_slots";
        return Q4Status::VK_VRAM_BUDGET_EXCEEDED;
    }

    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    const Q4Status st = vk.create_bda_buffer(
        cfg.arena_bytes, usage, vk.vram_mem_type(), false,
        &buffer_, &memory_, &base_bda_, nullptr, err, /*share_transfer=*/true);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    device_                = vk.device();
    arena_bytes_           = cfg.arena_bytes;
    qsa_layer_count_       = (cfg.qsa_layer_count == 0u) ? kNumMainQsaLayers : cfg.qsa_layer_count;
    qsa_idx_slabs_         = cfg.qsa_idx_slabs;
    qsa_kv_slabs_          = cfg.qsa_kv_slabs;
    promo_staging_slots_   = cfg.promo_staging_slots;
    elastic_vram_          = cfg.elastic_vram;
    base_hot_expert_slots_ = total_4p5_slots - cfg.promo_staging_slots;

    const uint32_t init_kv = cfg.elastic_vram
                                 ? ((cfg.initial_kv_slabs > 0u && cfg.initial_kv_slabs < cfg.qsa_kv_slabs)
                                        ? cfg.initial_kv_slabs
                                        : cfg.qsa_kv_slabs)
                                 : cfg.qsa_kv_slabs;
    set_active_kv_slabs(init_kv);

    return Q4Status::OK;
}

uint64_t VramArena::idx_slab_offset(uint32_t slab_idx) const noexcept {
    if (slab_idx >= qsa_idx_slabs_) return 0;
    return arena_bytes_ - static_cast<uint64_t>(slab_idx + 1u) * static_cast<uint64_t>(kQsaSlabBytes);
}

VkDeviceAddress VramArena::idx_slab_bda(uint32_t slab_idx) const noexcept {
    if (slab_idx >= qsa_idx_slabs_) return 0;
    return base_bda_ + idx_slab_offset(slab_idx);
}

uint64_t VramArena::kv_slab_offset(uint32_t slab_idx) const noexcept {
    if (slab_idx >= qsa_kv_slabs_) return 0;
    return arena_bytes_ - static_cast<uint64_t>(qsa_idx_slabs_ + slab_idx + 1u) * static_cast<uint64_t>(kQsaSlabBytes);
}

VkDeviceAddress VramArena::kv_slab_bda(uint32_t slab_idx) const noexcept {
    if (slab_idx >= qsa_kv_slabs_) return 0;
    return base_bda_ + kv_slab_offset(slab_idx);
}

uint64_t VramArena::expert_slot_offset(uint32_t slot_idx) const noexcept {
    if (slot_idx >= hot_expert_slots_) return 0;
    return static_cast<uint64_t>(slot_idx) * static_cast<uint64_t>(kSlot4p5Bytes);
}

VkDeviceAddress VramArena::expert_slot_bda(uint32_t slot_idx) const noexcept {
    if (slot_idx >= hot_expert_slots_) return 0;
    return base_bda_ + expert_slot_offset(slot_idx);
}

uint64_t VramArena::promo_slot_offset(uint32_t promo_idx) const noexcept {
    if (promo_idx >= promo_staging_slots_) return 0;
    return static_cast<uint64_t>(hot_expert_slots_ + promo_idx) * static_cast<uint64_t>(kSlot4p5Bytes);
}

VkDeviceAddress VramArena::promo_slot_bda(uint32_t promo_idx) const noexcept {
    if (promo_idx >= promo_staging_slots_) return 0;
    return base_bda_ + promo_slot_offset(promo_idx);
}

} // namespace qwen4::runtime
