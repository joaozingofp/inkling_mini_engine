#include "startup_selftest.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include "pipeline_compiler.h"
#include "qwen4/rebar_abi.h"

namespace qwen4 {

namespace {

struct SelftestPC {
    uint64_t out_addr;
    uint32_t fault_inject;
    uint32_t pad0;
};

struct RebarWakeupPC {
    uint64_t rebar_bda;
    uint64_t out_result_addr;
    uint32_t target_seq;
    uint32_t poll_backoff_ticks;
    uint32_t timeout_ticks_lo;
    uint32_t timeout_ticks_hi;
    uint32_t mode;
    uint32_t pad0;
};

struct MappedBdaBuf {
    VkBuffer       buf    = VK_NULL_HANDLE;
    VkDeviceMemory mem    = VK_NULL_HANDLE;
    void*          mapped = nullptr;
    uint64_t       bda    = 0u;
    VkDeviceSize   size   = 0u;
};

uint32_t find_host_cached_memtype(VkPhysicalDevice phys, uint32_t type_bits) noexcept {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mp.memoryTypes[i].propertyFlags & want) == want &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) == 0u) {
            return i;
        }
    }
    const VkMemoryPropertyFlags fallback =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mp.memoryTypes[i].propertyFlags & fallback) == fallback) {
            return i;
        }
    }
    return UINT32_MAX;
}

Q4Status create_mapped_bda_buf(VkPhysicalDevice phys,
                               VkDevice device,
                               VkDeviceSize sz,
                               MappedBdaBuf* out) {
    *out = {};
    out->size = sz;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &out->buf) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device, out->buf, &mr);
    const uint32_t mtype = find_host_cached_memtype(phys, mr.memoryTypeBits);
    if (mtype == UINT32_MAX) {
        vkDestroyBuffer(device, out->buf, nullptr);
        out->buf = VK_NULL_HANDLE;
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }

    VkMemoryAllocateFlagsInfo afi{};
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &afi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mtype;
    if (vkAllocateMemory(device, &mai, nullptr, &out->mem) != VK_SUCCESS) {
        vkDestroyBuffer(device, out->buf, nullptr);
        out->buf = VK_NULL_HANDLE;
        return Q4Status::OUT_OF_MEMORY;
    }

    if (vkBindBufferMemory(device, out->buf, out->mem, 0u) != VK_SUCCESS ||
        vkMapMemory(device, out->mem, 0u, sz, 0u, &out->mapped) != VK_SUCCESS) {
        vkDestroyBuffer(device, out->buf, nullptr);
        vkFreeMemory(device, out->mem, nullptr);
        *out = {};
        return Q4Status::VK_COMMAND_FAILED;
    }

    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = out->buf;
    out->bda = vkGetBufferDeviceAddress(device, &bdai);
    return Q4Status::OK;
}

void destroy_mapped_bda_buf(VkDevice device, MappedBdaBuf* b) noexcept {
    if (b->mapped != nullptr) vkUnmapMemory(device, b->mem);
    if (b->buf != VK_NULL_HANDLE) vkDestroyBuffer(device, b->buf, nullptr);
    if (b->mem != VK_NULL_HANDLE) vkFreeMemory(device, b->mem, nullptr);
    *b = {};
}

std::string resolve_spv_dir(const StartupSelftestVkHandles& vk) {
    if (!vk.spv_dir.empty()) {
        return vk.spv_dir;
    }
#ifdef QWEN4_SHADER_DIR
    return std::string(QWEN4_SHADER_DIR);
#else
    return std::string("build/shaders");
#endif
}

} // namespace

Q4Status run_startup_selftest(const StartupSelftestVkHandles& vk,
                              Q4StartupSelftestReport* out_report,
                              std::vector<Q4IsaAuditReport>* out_isa_reports) {
    Q4StartupSelftestReport rep{};
    rep.status = Q4Status::STARTUP_SELFTEST_FAILED;

    if (vk.phys == VK_NULL_HANDLE || vk.device == VK_NULL_HANDLE || vk.compute_queue == VK_NULL_HANDLE) {
        rep.status = Q4Status::INVALID_ARGUMENT;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    const std::string spv_dir = resolve_spv_dir(vk);

    PipelineCompiler compiler(vk.device);
    if (!compiler.has_executable_properties()) {
        rep.status = Q4Status::VK_EXTENSION_MISSING;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline p_coopmat = VK_NULL_HANDLE;
    VkPipeline p_e2m1 = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    MappedBdaBuf out_buf{};

    auto cleanup = [&]() {
        destroy_mapped_bda_buf(vk.device, &out_buf);
        if (fence != VK_NULL_HANDLE) vkDestroyFence(vk.device, fence, nullptr);
        if (cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(vk.device, cmd_pool, nullptr);
        if (p_e2m1 != VK_NULL_HANDLE) vkDestroyPipeline(vk.device, p_e2m1, nullptr);
        if (p_coopmat != VK_NULL_HANDLE) vkDestroyPipeline(vk.device, p_coopmat, nullptr);
        if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk.device, layout, nullptr);
    };

    Q4Status st = compiler.create_bda_pipeline_layout(sizeof(SelftestPC), &layout);
    if (!is_ok(st)) {
        cleanup();
        rep.status = st;
        if (out_report != nullptr) *out_report = rep;
        return st;
    }

    Q4IsaAuditThresholds coop_thresh{};
    coop_thresh.min_wmma = 1u;
    coop_thresh.require_wave32 = true;
    coop_thresh.forbid_shader_cycles = true;
    coop_thresh.max_spilled_vgprs = 0u;
    coop_thresh.max_spilled_sgprs = 0u;
    coop_thresh.max_scratch_bytes = 0u;

    Q4IsaAuditThresholds e2m1_thresh{};
    e2m1_thresh.require_wave32 = true;
    e2m1_thresh.forbid_shader_cycles = true;
    e2m1_thresh.max_spilled_vgprs = 0u;
    e2m1_thresh.max_spilled_sgprs = 0u;
    e2m1_thresh.max_scratch_bytes = 0u;

    Q4IsaAuditReport isa_coop{};
    Q4IsaAuditReport isa_e2m1{};
    st = compiler.create_compute_pipeline_wave32(
        spv_dir + "/coopmat_lanemap_selftest.spv",
        "coopmat_lanemap_selftest",
        layout,
        coop_thresh,
        &p_coopmat,
        &isa_coop);
    rep.isa_pipelines_audited = 1u;
    if (out_isa_reports != nullptr) out_isa_reports->push_back(isa_coop);
    if (!is_ok(st)) {
        cleanup();
        rep.isa_all_passed = 0u;
        rep.status = st;
        if (out_report != nullptr) *out_report = rep;
        return st;
    }

    st = compiler.create_compute_pipeline_wave32(
        spv_dir + "/e2m1_numeric_selftest.spv",
        "e2m1_numeric_selftest",
        layout,
        e2m1_thresh,
        &p_e2m1,
        &isa_e2m1);
    rep.isa_pipelines_audited = 2u;
    if (out_isa_reports != nullptr) out_isa_reports->push_back(isa_e2m1);
    if (!is_ok(st)) {
        cleanup();
        rep.isa_all_passed = 0u;
        rep.status = st;
        if (out_report != nullptr) *out_report = rep;
        return st;
    }
    rep.isa_all_passed = (isa_coop.passed != 0u && isa_e2m1.passed != 0u) ? 1u : 0u;

    // Measure unconditional startup self-test execution (alloc + record + GPU execute + verify)
    // separately from one-time cold RADV SPIR-V -> ACO shader compilation.
    const auto t_start = std::chrono::steady_clock::now();

    // 4 x 16 B result slots in one 64 B mapped BDA buffer:
    //   [0..3]:   coopmat normal (t1_exact, t2_reg_exact, t2_store_exact, len)
    //   [4..7]:   e2m1 normal    (nvfp4_ok, fp8_ok, nan_inf_cnt, first_fail_id)
    //   [8..11]:  coopmat fault-injected
    //   [12..15]: e2m1 fault-injected
    st = create_mapped_bda_buf(vk.phys, vk.device, 64u, &out_buf);
    if (!is_ok(st)) {
        cleanup();
        rep.status = st;
        if (out_report != nullptr) *out_report = rep;
        return st;
    }

    auto* words = static_cast<uint32_t*>(out_buf.mapped);
    std::memset(words, 0, 64u);
    words[7]  = 0xFFFFFFFFu;
    words[15] = 0xFFFFFFFFu;

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = vk.compute_qfam;
    if (vkCreateCommandPool(vk.device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(vk.device, &cbai, &cmd) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(vk.device, &fci, nullptr, &fence) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    // 1) CoopMat normal
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_coopmat);
    SelftestPC pc_coop_ok{out_buf.bda + 0u, 0u, 0u};
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_coop_ok), &pc_coop_ok);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    // 2) CoopMat fault-injected (must fail exactness check!)
    SelftestPC pc_coop_fault{out_buf.bda + 32u, 1u, 0u};
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_coop_fault), &pc_coop_fault);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    // 3) E2M1 + FP8 normal (4,096 + 256 pairs)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_e2m1);
    SelftestPC pc_e2m1_ok{out_buf.bda + 16u, 0u, 0u};
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_e2m1_ok), &pc_e2m1_ok);
    vkCmdDispatch(cmd, 128u, 1u, 1u);

    // 4) E2M1 fault-injected (must fail exactness check!)
    SelftestPC pc_e2m1_fault{out_buf.bda + 48u, 1u, 0u};
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_e2m1_fault), &pc_e2m1_fault);
    vkCmdDispatch(cmd, 128u, 1u, 1u);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    if (vkQueueSubmit(vk.compute_queue, 1u, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(vk.device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    const uint32_t coop_t1       = words[0];
    const uint32_t coop_t2_reg   = words[1];
    const uint32_t coop_t2_store = words[2];
    const uint32_t e2m1_nvfp4    = words[4];
    const uint32_t e2m1_fp8      = words[5];
    const uint32_t e2m1_nan_inf  = words[6];

    const uint32_t fault_coop_t1 = words[8];
    const uint32_t fault_e2m1_ok = words[12];

    const auto t_end = std::chrono::steady_clock::now();
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    rep.coopmat_test1_exact = coop_t1;
    rep.coopmat_test2_exact = std::min(coop_t2_reg, coop_t2_store);
    rep.e2m1_nvfp4_checked  = e2m1_nvfp4;
    rep.e2m1_fp8_checked    = e2m1_fp8;
    rep.e2m1_nan_inf_count  = e2m1_nan_inf;

    const bool fault_caught =
        (fault_coop_t1 < kCoopmatSelftestExactLanes) &&
        (fault_e2m1_ok < kE2m1SelftestNvfp4Pairs);
    rep.fault_inject_aborted = fault_caught ? 1u : 0u;

    const bool numeric_ok =
        (rep.coopmat_test1_exact == kCoopmatSelftestExactLanes) &&
        (rep.coopmat_test2_exact == kCoopmatSelftestExactLanes) &&
        (rep.e2m1_nvfp4_checked == kE2m1SelftestNvfp4Pairs) &&
        (rep.e2m1_fp8_checked == kE2m1SelftestFp8Pairs) &&
        (rep.e2m1_nan_inf_count == 0u) &&
        fault_caught &&
        (rep.isa_all_passed == 1u);

    cleanup();

    if (!numeric_ok) {
        rep.status = Q4Status::STARTUP_SELFTEST_FAILED;
    } else if (rep.elapsed_ms > kStartupSelftestMaxMs) {
        rep.status = Q4Status::STARTUP_SELFTEST_TIMEOUT;
    } else {
        rep.status = Q4Status::OK;
    }

    if (out_report != nullptr) *out_report = rep;
    return rep.status;
}

Q4Status run_rebar_wakeup_selftest(const StartupSelftestVkHandles& vk,
                                   uint64_t rebar_bda,
                                   void* rebar_mapped,
                                   uint32_t trials,
                                   RebarWakeupSelftestReport* out_report) {
    RebarWakeupSelftestReport rep{};
    rep.trials = trials;
    rep.status = Q4Status::STARTUP_SELFTEST_FAILED;

    if (vk.phys == VK_NULL_HANDLE || vk.device == VK_NULL_HANDLE ||
        vk.compute_queue == VK_NULL_HANDLE || rebar_bda == 0u ||
        rebar_mapped == nullptr || trials == 0u) {
        rep.status = Q4Status::INVALID_ARGUMENT;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    const std::string spv_dir = resolve_spv_dir(vk);
    PipelineCompiler compiler(vk.device);
    if (!compiler.has_executable_properties()) {
        rep.status = Q4Status::VK_EXTENSION_MISSING;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    MappedBdaBuf res_buf{};

    auto cleanup = [&]() {
        destroy_mapped_bda_buf(vk.device, &res_buf);
        if (fence != VK_NULL_HANDLE) vkDestroyFence(vk.device, fence, nullptr);
        if (cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(vk.device, cmd_pool, nullptr);
        if (pipe != VK_NULL_HANDLE) vkDestroyPipeline(vk.device, pipe, nullptr);
        if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk.device, layout, nullptr);
    };

    Q4Status st = compiler.create_bda_pipeline_layout(sizeof(RebarWakeupPC), &layout);
    if (!is_ok(st)) {
        cleanup();
        rep.status = st;
        if (out_report != nullptr) *out_report = rep;
        return st;
    }

    Q4IsaAuditThresholds thresh{};
    thresh.require_wave32 = true;
    thresh.forbid_shader_cycles = true;
    thresh.max_spilled_vgprs = 0u;
    thresh.max_spilled_sgprs = 0u;
    thresh.max_scratch_bytes = 0u;

    st = compiler.create_compute_pipeline_wave32(
        spv_dir + "/rebar_wakeup_selftest.spv",
        "rebar_wakeup_selftest",
        layout,
        thresh,
        &pipe,
        &rep.isa_report);
    if (!is_ok(st)) {
        cleanup();
        rep.status = st;
        if (out_report != nullptr) *out_report = rep;
        return st;
    }

    // (trials + 1) slots x 16 B each (last slot is for watchdog trip test)
    const VkDeviceSize res_bytes = static_cast<VkDeviceSize>(trials + 1u) * 16u;
    st = create_mapped_bda_buf(vk.phys, vk.device, res_bytes, &res_buf);
    if (!is_ok(st)) {
        cleanup();
        rep.status = st;
        if (out_report != nullptr) *out_report = rep;
        return st;
    }
    std::memset(res_buf.mapped, 0, static_cast<size_t>(res_bytes));

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = vk.compute_qfam;
    if (vkCreateCommandPool(vk.device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(vk.device, &cbai, &cmd) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(vk.device, &fci, nullptr, &fence) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    auto* mb = static_cast<Q4RebarMailbox*>(rebar_mapped);
    const uint32_t base_seq = std::max(mb->ctrl.gpu_req_seq, mb->ctrl.cpu_done_flag);
    mb->ctrl.watchdog_tripped = REBAR_WD_OK;
    _mm_sfence();

    // ---- Phase 1: N consecutive GPU->CPU->GPU ReBAR doorbells in one CB ----
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    const uint64_t trial_timeout_ticks = 5000000ULL; // 50 ms generous safety ceiling per trial
    for (uint32_t i = 0u; i < trials; ++i) {
        RebarWakeupPC pc{};
        pc.rebar_bda          = rebar_bda;
        pc.out_result_addr    = res_buf.bda + static_cast<uint64_t>(i) * 16u;
        pc.target_seq         = base_seq + 1u + i;
        pc.poll_backoff_ticks = 0u; // tight poll for < 2 us wakeup measurement
        pc.timeout_ticks_lo   = static_cast<uint32_t>(trial_timeout_ticks & 0xFFFFFFFFULL);
        pc.timeout_ticks_hi   = static_cast<uint32_t>(trial_timeout_ticks >> 32u);
        pc.mode               = 0u;
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);

        if (i + 1u < trials) {
            VkMemoryBarrier mb_bar{};
            mb_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0u, 1u, &mb_bar, 0u, nullptr, 0u, nullptr);
        }
    }
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    std::atomic<bool> stop_responder{false};
    const uint32_t final_seq = base_seq + trials;
    std::thread responder([&]() {
        auto* req_ptr  = reinterpret_cast<volatile uint32_t*>(&mb->ctrl.gpu_req_seq);
        auto* done_ptr = reinterpret_cast<volatile uint32_t*>(&mb->ctrl.cpu_done_flag);
        uint32_t last_done = base_seq;
        while (!stop_responder.load(std::memory_order_relaxed) && last_done < final_seq) {
            const uint32_t req = *req_ptr;
            if (req > last_done) {
                *done_ptr = req;
                _mm_sfence();
                last_done = req;
            } else {
                _mm_pause();
            }
        }
    });

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    const VkResult sub_res = vkQueueSubmit(vk.compute_queue, 1u, &si, fence);
    const VkResult wait_res = (sub_res == VK_SUCCESS)
        ? vkWaitForFences(vk.device, 1u, &fence, VK_TRUE, 10000000000ULL)
        : sub_res;

    stop_responder.store(true, std::memory_order_release);
    responder.join();

    if (wait_res != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    std::vector<double> us_samples;
    us_samples.reserve(trials);
    const auto* res_u32 = static_cast<const uint32_t*>(res_buf.mapped);
    for (uint32_t i = 0u; i < trials; ++i) {
        const uint32_t woke = res_u32[i * 4u + 0u];
        const uint64_t ticks = static_cast<uint64_t>(res_u32[i * 4u + 2u]) |
                               (static_cast<uint64_t>(res_u32[i * 4u + 3u]) << 32u);
        const double us = static_cast<double>(ticks) / static_cast<double>(kRebarTicksPerUs);
        us_samples.push_back(us);
        if (woke == 0u || us > 100.0) {
            rep.stale_l2_hangs += 1u;
        }
    }
    std::sort(us_samples.begin(), us_samples.end());
    rep.p50_us = us_samples[us_samples.size() / 2u];
    rep.p99_us = us_samples[(us_samples.size() * 99u) / 100u];
    rep.max_us = us_samples.back();

    // ---- Phase 2: Bounded Watchdog Trip Verification (mode = 1, 1.0 ms timeout) ----
    vkResetFences(vk.device, 1u, &fence);
    vkResetCommandBuffer(cmd, 0u);
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    const uint64_t wd_timeout_ticks = 100000ULL; // 1.0 ms @ 100 MHz
    RebarWakeupPC pc_wd{};
    pc_wd.rebar_bda          = rebar_bda;
    pc_wd.out_result_addr    = res_buf.bda + static_cast<uint64_t>(trials) * 16u;
    pc_wd.target_seq         = final_seq + 1000u; // CPU intentionally never satisfies this
    pc_wd.poll_backoff_ticks = 100u;              // 1.0 us backoff
    pc_wd.timeout_ticks_lo   = static_cast<uint32_t>(wd_timeout_ticks & 0xFFFFFFFFULL);
    pc_wd.timeout_ticks_hi   = static_cast<uint32_t>(wd_timeout_ticks >> 32u);
    pc_wd.mode               = 1u;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_wd), &pc_wd);
    vkCmdDispatch(cmd, 1u, 1u, 1u);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS ||
        vkQueueSubmit(vk.compute_queue, 1u, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(vk.device, 1u, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
        cleanup();
        rep.status = Q4Status::VK_COMMAND_FAILED;
        if (out_report != nullptr) *out_report = rep;
        return rep.status;
    }

    const uint32_t wd_woke = res_u32[trials * 4u + 0u];
    const uint64_t wd_ticks = static_cast<uint64_t>(res_u32[trials * 4u + 2u]) |
                              (static_cast<uint64_t>(res_u32[trials * 4u + 3u]) << 32u);
    rep.watchdog_elapsed_ms = static_cast<double>(wd_ticks) / (static_cast<double>(kRebarTicksPerUs) * 1000.0);
    rep.watchdog_tripped = (wd_woke == 0u && mb->ctrl.watchdog_tripped == REBAR_WD_MOE_TIMEOUT);

    // Clear watchdog_tripped so mailbox stays clean for subsequent callers
    mb->ctrl.watchdog_tripped = REBAR_WD_OK;
    _mm_sfence();

    cleanup();

    if (rep.stale_l2_hangs == 0u && rep.p50_us < 2.0 && rep.watchdog_tripped) {
        rep.status = Q4Status::OK;
    } else if (!rep.watchdog_tripped) {
        rep.status = Q4Status::REBAR_WATCHDOG_TIMEOUT;
    } else {
        rep.status = Q4Status::STARTUP_SELFTEST_FAILED;
    }

    if (out_report != nullptr) *out_report = rep;
    return rep.status;
}

} // namespace qwen4
