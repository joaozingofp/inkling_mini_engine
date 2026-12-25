#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "qwen4/error.h"
#include "qwen4/isa_audit_abi.h"

namespace qwen4::runtime {

struct VkContextConfig {
    std::string spv_dir; // Empty => defaults to QWEN4_SHADER_DIR
    bool run_startup_selftest = true; // Unconditional in production; selftest_1b also tests fault-injection
};

// Vulkan 1.4 Compute Context for RX 7600 (gfx1102) RADV ACO.
// Enforces:
// - shaderDenormPreserveFloat16 == VK_TRUE
// - MemType[5] GTT_STAGING forbidding VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD (#59)
// - MemType[10] -> [8] -> [9] M_REBAR requiring DEVICE_COHERENT_AMD | DEVICE_UNCACHED_AMD (#59)
// - Unconditional <= 5.0 ms startup ACO selftest hook inside init()
class VkContext {
public:
    VkContext() noexcept = default;
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    Q4Status init(const VkContextConfig& cfg = {}, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return device_ != VK_NULL_HANDLE; }
    VkInstance instance() const noexcept { return instance_; }
    VkPhysicalDevice physical_device() const noexcept { return phys_; }
    VkDevice device() const noexcept { return device_; }
    VkQueue compute_queue() const noexcept { return compute_queue_; }
    uint32_t compute_queue_family() const noexcept { return compute_qfam_; }
    VkCommandPool command_pool() const noexcept { return cmd_pool_; }
    // Phase 2A Slice 4A: Optional dedicated SDMA / async transfer queue + timeline semaphores
    VkQueue transfer_queue() const noexcept { return transfer_queue_; }
    uint32_t transfer_queue_family() const noexcept { return transfer_qfam_; }
    VkCommandPool transfer_command_pool() const noexcept { return transfer_cmd_pool_; }
    bool has_async_transfer_queue() const noexcept { return has_async_transfer_; }
    bool has_dedicated_sdma_queue() const noexcept { return has_dedicated_sdma_; }
    bool has_dedicated_transfer_queue() const noexcept { return has_dedicated_sdma_; }
    bool has_timeline_semaphore() const noexcept { return has_timeline_semaphore_; }
    const VkPhysicalDeviceMemoryProperties& memory_properties() const noexcept { return mem_props_; }
    const VkPhysicalDeviceProperties& device_properties() const noexcept { return dev_props_; }

    uint32_t vram_mem_type() const noexcept { return vram_mem_type_; }
    uint32_t gtt_staging_mem_type() const noexcept { return gtt_staging_mem_type_; }
    uint32_t rebar_mailbox_mem_type() const noexcept { return rebar_mailbox_mem_type_; }
    bool denorm_preserve_fp16() const noexcept { return denorm_preserve_fp16_; }
    const Q4StartupSelftestReport& startup_selftest_report() const noexcept { return selftest_report_; }

    // Helper: creates a BDA-enabled VkBuffer + VkDeviceMemory on a specific memory type.
    Q4Status create_bda_buffer(uint64_t size_bytes,
                               VkBufferUsageFlags usage,
                               uint32_t mem_type_idx,
                               bool map_host,
                               VkBuffer* out_buf,
                               VkDeviceMemory* out_mem,
                               VkDeviceAddress* out_bda,
                               void** out_mapped = nullptr,
                               std::string* err = nullptr, bool share_transfer = false) const;

    // Helper: submits a one-shot buffer copy command and waits for fence completion.
    Q4Status copy_buffer_sync(VkBuffer src,
                              uint64_t src_offset,
                              VkBuffer dst,
                              uint64_t dst_offset,
                              uint64_t bytes,
                              std::string* err = nullptr) const;

private:
    Q4Status resolve_memory_types(std::string* err);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    uint32_t compute_qfam_ = UINT32_MAX;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;

    VkQueue transfer_queue_ = VK_NULL_HANDLE;
    uint32_t transfer_qfam_ = UINT32_MAX;
    VkCommandPool transfer_cmd_pool_ = VK_NULL_HANDLE;
    bool has_async_transfer_ = false;
    bool has_dedicated_sdma_ = false;
    bool has_timeline_semaphore_ = false;

    VkPhysicalDeviceProperties dev_props_{};
    VkPhysicalDeviceMemoryProperties mem_props_{};

    uint32_t vram_mem_type_ = UINT32_MAX;
    uint32_t gtt_staging_mem_type_ = UINT32_MAX;
    uint32_t rebar_mailbox_mem_type_ = UINT32_MAX;
    bool denorm_preserve_fp16_ = false;
    Q4StartupSelftestReport selftest_report_{};
};

} // namespace qwen4::runtime
