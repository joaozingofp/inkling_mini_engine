#include "staging_ring.h"

#include <algorithm>
#include <cstring>

namespace qwen4::runtime {

StagingRing::~StagingRing() {
    shutdown();
}

void StagingRing::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (mapped_ != nullptr && memory_ != VK_NULL_HANDLE) {
            vkUnmapMemory(device_, memory_);
            mapped_ = nullptr;
        }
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
    bda_ = 0;
    mem_type_idx_ = UINT32_MAX;
}

Q4Status StagingRing::init(const VkContext& vk, std::string* err) {
    shutdown();
    if (!vk.is_initialized()) {
        return Q4Status::VK_INIT_FAILED;
    }

    const uint32_t mt = vk.gtt_staging_mem_type();
    if (mt >= vk.memory_properties().memoryTypeCount) {
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }
    // Enforce DEAD_ENDS #59: NEVER AMD_UC on 128 MiB GTT_STAGING!
    const VkMemoryPropertyFlags props = vk.memory_properties().memoryTypes[mt].propertyFlags;
    if ((props & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) != 0u) {
        if (err) *err = "DEAD_ENDS #59 violation: GTT_STAGING must NOT use DEVICE_UNCACHED_BIT_AMD";
        return Q4Status::VK_AMD_UC_FORBIDDEN;
    }

    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    const Q4Status st = vk.create_bda_buffer(
        kGttStagingTotalBytes, usage, mt, true,
        &buffer_, &memory_, &bda_, &mapped_, err, /*share_transfer=*/true);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    device_ = vk.device();
    mem_type_idx_ = mt;
    return Q4Status::OK;
}

Q4Status StagingRing::upload_to_vram(const VkContext& vk,
                                     const void* cpu_src,
                                     size_t bytes,
                                     VkBuffer dst_vram_buf,
                                     uint64_t dst_vram_offset,
                                     uint32_t half_idx,
                                     std::string* err) const {
    if (!is_initialized() || !cpu_src || bytes == 0 || bytes > kGttStagingHalfBytes || half_idx > 1u) {
        return Q4Status::INVALID_ARGUMENT;
    }
    const uint64_t gtt_off = static_cast<uint64_t>(half_idx) * kGttStagingHalfBytes;
    std::memcpy(static_cast<uint8_t*>(mapped_) + gtt_off, cpu_src, bytes);
    return vk.copy_buffer_sync(buffer_, gtt_off, dst_vram_buf, dst_vram_offset, bytes, err);
}

Q4Status StagingRing::stream_file_to_vram(const VkContext& vk,
                                          io::UringPool& pool,
                                          int fd,
                                          uint64_t file_offset,
                                          size_t total_bytes,
                                          VkBuffer dst_vram_buf,
                                          uint64_t dst_vram_offset,
                                          std::string* err) const {
    if (!is_initialized() || !pool.rings_initialized() || fd < 0 || total_bytes == 0) {
        return Q4Status::INVALID_ARGUMENT;
    }
    const size_t chunk_max = pool.bulk_stage_bytes();
    size_t done = 0;
    uint32_t stage = 0;
    while (done < total_bytes) {
        const size_t chunk = std::min(chunk_max, total_bytes - done);
        const Q4Status rd = pool.read_fixed_bulk(fd, file_offset + done, chunk, stage, err);
        if (!is_ok(rd)) {
            return rd;
        }
        const Q4Status up = upload_to_vram(
            vk, pool.bulk_stage_ptr(stage), chunk, dst_vram_buf, dst_vram_offset + done, stage & 1u, err);
        if (!is_ok(up)) {
            return up;
        }
        done += chunk;
        stage = (stage + 1u) % io::kBulkBounceStages;
    }
    return Q4Status::OK;
}

} // namespace qwen4::runtime
