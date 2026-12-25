#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>

namespace qwen4::runtime {

// One producer per timeline. Publish a ticket only after a successful submit,
// so error cleanup never waits for a signal that was not queued.
struct PrefillStream {
    VkSemaphore sem{};
    uint64_t submitted{};

    VkResult submit(VkQueue queue, VkCommandBuffer cmd, VkSemaphore dependency = VK_NULL_HANDLE,
                    uint64_t value = 0) noexcept {
        const uint64_t next = submitted + 1;
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkTimelineSemaphoreSubmitInfo timeline{};
        timeline.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        timeline.waitSemaphoreValueCount = value ? 1u : 0u;
        timeline.pWaitSemaphoreValues = &value;
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = &next;
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.pNext = &timeline;
        info.waitSemaphoreCount = timeline.waitSemaphoreValueCount;
        info.pWaitSemaphores = &dependency;
        info.pWaitDstStageMask = &stage;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd;
        info.signalSemaphoreCount = 1;
        info.pSignalSemaphores = &sem;
        const VkResult result = vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE);
        if (result == VK_SUCCESS) submitted = next;
        return result;
    }

    VkResult wait(VkDevice device, uint64_t value) const noexcept {
        if (!value) return VK_SUCCESS;
        VkSemaphoreWaitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        info.semaphoreCount = 1;
        info.pSemaphores = &sem;
        info.pValues = &value;
        return vkWaitSemaphores(device, &info, UINT64_MAX);
    }
};
} // namespace qwen4::runtime
