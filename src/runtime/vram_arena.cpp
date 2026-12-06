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
    qsa_idx_slabs_ = 0;
    qsa_kv_slabs_ = 0;
    hot_expert_slots_ = 0;
    promo_staging_slots_ = 0;
    top_frontier_off_ = 0;
    bottom_end_off_ = 0;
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
        &buffer_, &memory_, &base_bda_, nullptr, err);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    device_              = vk.device();
    arena_bytes_         = cfg.arena_bytes;
    qsa_idx_slabs_       = cfg.qsa_idx_slabs;
    qsa_kv_slabs_        = cfg.qsa_kv_slabs;
    promo_staging_slots_ = cfg.promo_staging_slots;
    hot_expert_slots_    = total_4p5_slots - cfg.promo_staging_slots;
    top_frontier_off_    = top_frontier;
    bottom_end_off_      = static_cast<uint64_t>(total_4p5_slots) * static_cast<uint64_t>(kSlot4p5Bytes);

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
