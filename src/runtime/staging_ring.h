#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "qwen4/error.h"
#include "io/uring_pool.h"
#include "vk_context.h"

namespace qwen4::runtime {

inline constexpr uint64_t kGttStagingTotalBytes = 128ULL * 1024ULL * 1024ULL; // 128 MiB (2 x 64 MiB)
inline constexpr uint64_t kGttStagingHalfBytes  =  64ULL * 1024ULL * 1024ULL;

// 128 MiB MemType[5] GTT_STAGING (strictly HOST_CACHED && !AMD_UC per DEAD_ENDS #59)
// + pipelined bounce -> GTT -> VRAM copy (3x2 MiB stock / 3x8 MiB configured per DEAD_ENDS #46).
class StagingRing {
public:
    StagingRing() noexcept = default;
    ~StagingRing();

    StagingRing(const StagingRing&) = delete;
    StagingRing& operator=(const StagingRing&) = delete;

    Q4Status init(const VkContext& vk, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return buffer_ != VK_NULL_HANDLE; }
    VkBuffer buffer() const noexcept { return buffer_; }
    VkDeviceMemory memory() const noexcept { return memory_; }
    VkDeviceAddress bda() const noexcept { return bda_; }
    void* mapped_ptr() const noexcept { return mapped_; }
    uint64_t allocated_gtt_bytes() const noexcept { return is_initialized() ? kGttStagingTotalBytes : 0ULL; }
    uint32_t mem_type_idx() const noexcept { return mem_type_idx_; }

    // Copies from CPU memory (e.g., UringPool bounce slice) -> GTT_STAGING -> VRAM VkBuffer.
    Q4Status upload_to_vram(const VkContext& vk,
                            const void* cpu_src,
                            size_t bytes,
                            VkBuffer dst_vram_buf,
                            uint64_t dst_vram_offset,
                            uint32_t half_idx = 0u,
                            std::string* err = nullptr) const;

    // Pipelined O_DIRECT READ_FIXED (UringPool 3x2 MiB stock / 3x8 MiB cfg) -> GTT_STAGING -> VRAM.
    // Never registers vkMapMemory pointers with io_uring (DEAD_ENDS #46).
    Q4Status stream_file_to_vram(const VkContext& vk,
                                 io::UringPool& pool,
                                 int fd,
                                 uint64_t file_offset,
                                 size_t total_bytes,
                                 VkBuffer dst_vram_buf,
                                 uint64_t dst_vram_offset,
                                 std::string* err = nullptr) const;

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceAddress bda_ = 0;
    void* mapped_ = nullptr;
    uint32_t mem_type_idx_ = UINT32_MAX;
};

} // namespace qwen4::runtime
