#include "rebar_mailbox.h"

#include <immintrin.h>

#include <cstring>

namespace qwen4::runtime {

RebarMailbox::~RebarMailbox() {
    shutdown();
}

void RebarMailbox::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (mailbox_ != nullptr && memory_ != VK_NULL_HANDLE) {
            vkUnmapMemory(device_, memory_);
            mailbox_ = nullptr;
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
    last_cpu_done_seq_ = 0u;
    last_engram_done_seq_ = 0u;
}

Q4Status RebarMailbox::init(const VkContext& vk, std::string* err) {
    shutdown();
    if (!vk.is_initialized()) {
        return Q4Status::VK_INIT_FAILED;
    }

    const uint32_t mt = vk.rebar_mailbox_mem_type();
    if (mt >= vk.memory_properties().memoryTypeCount) {
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }
    const VkMemoryPropertyFlags props = vk.memory_properties().memoryTypes[mt].propertyFlags;
    constexpr VkMemoryPropertyFlags kRequiredAmdFlags =
        VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    if ((props & kRequiredAmdFlags) != kRequiredAmdFlags) {
        if (err) *err = "DEAD_ENDS #59: M_REBAR requires DEVICE_COHERENT_BIT_AMD | DEVICE_UNCACHED_BIT_AMD";
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }

    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    void* mapped = nullptr;
    const Q4Status st = vk.create_bda_buffer(
        kRebarMailboxBytes, usage, mt, true,
        &buffer_, &memory_, &bda_, &mapped, err);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    device_ = vk.device();
    mem_type_idx_ = mt;
    mailbox_ = static_cast<Q4RebarMailbox*>(mapped);
    std::memset(mailbox_, 0, kRebarMailboxBytes);
    mailbox_->ctrl.clock_mhz = kRebarClockMhz;
    mailbox_->ctrl.watchdog_timeout_ticks = kRebarDefaultWatchdogTicks;
    mailbox_->ctrl.initial_m = 1u;
    _mm_sfence();
    return Q4Status::OK;
}

void RebarMailbox::set_watchdog_timeout_us(uint64_t timeout_us) noexcept {
    if (!mailbox_) return;
    volatile uint64_t* dst = &mailbox_->ctrl.watchdog_timeout_ticks;
    *dst = timeout_us * kRebarTicksPerUs;
    _mm_sfence();
}

void RebarMailbox::signal_cpu_done(uint32_t seq, uint32_t experts_done, uint32_t status) noexcept {
    if (!mailbox_) return;
    // Monotonic invariant: never regress cpu_done_flag
    if (seq < last_cpu_done_seq_) {
        seq = last_cpu_done_seq_;
    }
    last_cpu_done_seq_ = seq;
    volatile uint32_t* st_ptr = &mailbox_->ctrl.cpu_status;
    volatile uint32_t* ex_ptr = &mailbox_->ctrl.cpu_experts_done;
    volatile uint32_t* fl_ptr = &mailbox_->ctrl.cpu_done_flag;
    *st_ptr = status;
    *ex_ptr = experts_done;
    _mm_sfence();
    *fl_ptr = seq;
    _mm_sfence();
}

void RebarMailbox::signal_engram_done(uint32_t seq, uint32_t unique_pages, uint32_t cache_hits, uint32_t status) noexcept {
    if (!mailbox_) return;
    if (seq < last_engram_done_seq_) {
        seq = last_engram_done_seq_;
    }
    last_engram_done_seq_ = seq;
    volatile uint32_t* pg_ptr = &mailbox_->ctrl.engram_unique_pages;
    volatile uint32_t* ht_ptr = &mailbox_->ctrl.engram_cache_hits;
    volatile uint32_t* st_ptr = &mailbox_->ctrl.engram_status;
    volatile uint32_t* sq_ptr = &mailbox_->ctrl.engram_done_seq;
    *pg_ptr = unique_pages;
    *ht_ptr = cache_hits;
    *st_ptr = status;
    _mm_sfence();
    *sq_ptr = seq;
    _mm_sfence();
}

uint32_t RebarMailbox::read_gpu_req_seq() const noexcept {
    if (!mailbox_) return 0u;
    const volatile uint32_t* p = &mailbox_->ctrl.gpu_req_seq;
    return *p;
}

uint32_t RebarMailbox::read_watchdog_tripped() const noexcept {
    if (!mailbox_) return REBAR_WD_OK;
    const volatile uint32_t* p = &mailbox_->ctrl.watchdog_tripped;
    return *p;
}

} // namespace qwen4::runtime
