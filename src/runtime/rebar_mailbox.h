#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "qwen4/error.h"
#include "qwen4/rebar_abi.h"
#include "vk_context.h"

namespace qwen4::runtime {

// 2 MiB M_REBAR Mailbox (MemType[10] -> [8] -> [9], AMD Device-Coherent + Uncached per DEAD_ENDS #59).
// Maintains strictly monotonic doorbells across the session (never reset per token).
class RebarMailbox {
public:
    RebarMailbox() noexcept = default;
    ~RebarMailbox();

    RebarMailbox(const RebarMailbox&) = delete;
    RebarMailbox& operator=(const RebarMailbox&) = delete;

    Q4Status init(const VkContext& vk, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return buffer_ != VK_NULL_HANDLE; }
    VkBuffer buffer() const noexcept { return buffer_; }
    VkDeviceAddress bda() const noexcept { return bda_; }
    Q4RebarMailbox* mailbox() noexcept { return mailbox_; }
    const Q4RebarMailbox* mailbox() const noexcept { return mailbox_; }
    uint64_t allocated_gtt_bytes() const noexcept { return is_initialized() ? kRebarMailboxBytes : 0ULL; }
    uint32_t mem_type_idx() const noexcept { return mem_type_idx_; }

    // Monotonic doorbell signaling (CPU -> GPU) with store fence.
    void set_watchdog_timeout_us(uint64_t timeout_us) noexcept;
    void signal_cpu_done(uint32_t seq, uint32_t experts_done = 0u, uint32_t status = 0u) noexcept;
    void signal_engram_done(uint32_t seq, uint32_t unique_pages, uint32_t cache_hits, uint32_t status = 0u) noexcept;

    // Volatile reads for GPU -> CPU polling.
    uint32_t read_gpu_req_seq() const noexcept;
    uint32_t read_watchdog_tripped() const noexcept;

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceAddress bda_ = 0;
    Q4RebarMailbox* mailbox_ = nullptr;
    uint32_t mem_type_idx_ = UINT32_MAX;
    uint32_t last_cpu_done_seq_ = 0u;
    uint32_t last_engram_done_seq_ = 0u;
};

} // namespace qwen4::runtime
