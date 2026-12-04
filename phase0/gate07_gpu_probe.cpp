#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#define VK_CHECK(x) do { \
    VkResult err__ = (x); \
    if (err__ != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK failed at line %d: err=%d\n", __LINE__, (int)err__); \
        std::exit(1); \
    } \
} while (0)

static double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

static std::vector<uint32_t> read_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceProperties dev_props{};
    float timestamp_period_ns = 1.0f;
    bool has_exec_props = false;
    PFN_vkGetPipelineExecutablePropertiesKHR pfnGetExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pfnGetExecStats = nullptr;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfnGetExecIR = nullptr;
};

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

static uint32_t find_mem(const VkCtx& ctx, uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid = 0) {
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i) {
        if (!(bits & (1u << i))) continue;
        auto f = ctx.mem_props.memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & avoid) == 0) return i;
    }
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i) {
        if (!(bits & (1u << i))) continue;
        if ((ctx.mem_props.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    fprintf(stderr, "No memory type!\n"); std::exit(1);
}

static Buffer make_buf(const VkCtx& ctx, VkDeviceSize sz, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid = 0, bool map = false) {
    Buffer b{}; b.size = sz;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz;
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &b.buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(ctx.device, b.buf, &mr);
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &afi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem(ctx, mr.memoryTypeBits, req, avoid);
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, b.buf, b.mem, 0));

    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdai.buffer = b.buf;
    b.addr = vkGetBufferDeviceAddress(ctx.device, &bdai);
    if (map) VK_CHECK(vkMapMemory(ctx.device, b.mem, 0, sz, 0, &b.mapped));
    return b;
}

static void free_buf(const VkCtx& ctx, Buffer& b) {
    if (b.mapped) vkUnmapMemory(ctx.device, b.mem);
    if (b.buf) vkDestroyBuffer(ctx.device, b.buf, nullptr);
    if (b.mem) vkFreeMemory(ctx.device, b.mem, nullptr);
    b = {};
}

static VkCtx init_vk() {
    VkCtx ctx{};
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "gate07_gpu";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &ctx.instance));

    uint32_t dc = 0; VK_CHECK(vkEnumeratePhysicalDevices(ctx.instance, &dc, nullptr));
    std::vector<VkPhysicalDevice> devs(dc);
    VK_CHECK(vkEnumeratePhysicalDevices(ctx.instance, &dc, devs.data()));
    ctx.phys = devs[0];
    vkGetPhysicalDeviceProperties(ctx.phys, &ctx.dev_props);
    vkGetPhysicalDeviceMemoryProperties(ctx.phys, &ctx.mem_props);
    ctx.timestamp_period_ns = ctx.dev_props.limits.timestampPeriod;

    uint32_t qc = 0; vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qc);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qc, qfs.data());
    for (uint32_t i = 0; i < qc; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx.qfam = i; break; }
    }

    std::vector<const char*> exts = {
        VK_KHR_SHADER_CLOCK_EXTENSION_NAME,
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    };
    ctx.has_exec_props = true;

    VkPhysicalDeviceShaderClockFeaturesKHR clk_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    clk_feat.shaderSubgroupClock = VK_TRUE;
    clk_feat.shaderDeviceClock = VK_TRUE;

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    exec_feat.pNext = &clk_feat;
    exec_feat.pipelineExecutableInfo = VK_TRUE;

    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.pNext = &exec_feat;
    v12.bufferDeviceAddress = VK_TRUE;
    v12.shaderFloat16 = VK_TRUE;
    v12.shaderInt8 = VK_TRUE;
    v12.storageBuffer8BitAccess = VK_TRUE;
    v12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    v12.vulkanMemoryModel = VK_TRUE;
    v12.vulkanMemoryModelDeviceScope = VK_TRUE;

    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    v11.pNext = &v12;
    v11.storageBuffer16BitAccess = VK_TRUE;
    v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &v11;
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.shaderInt16 = VK_TRUE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = ctx.qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)exts.size();
    dci.ppEnabledExtensionNames = exts.data();
    VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &ctx.device));

    vkGetDeviceQueue(ctx.device, ctx.qfam, 0, &ctx.queue);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = ctx.qfam;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(ctx.device, &cpci, nullptr, &ctx.pool));

    ctx.pfnGetExecProps = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(ctx.device, "vkGetPipelineExecutablePropertiesKHR");
    ctx.pfnGetExecStats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(ctx.device, "vkGetPipelineExecutableStatisticsKHR");
    ctx.pfnGetExecIR = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(ctx.device, "vkGetPipelineExecutableInternalRepresentationsKHR");
    return ctx;
}

static VkPipeline make_pipe(const VkCtx& ctx, const std::string& spv, VkPipelineLayout pl) {
    auto code = read_spv(spv);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size() * 4; smci.pCode = code.data();
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smci, nullptr, &m));
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
    pci.layout = pl;
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    vkDestroyShaderModule(ctx.device, m, nullptr);
    return p;
}

static void inspect_isa(const VkCtx& ctx, const std::string& name, VkPipeline pipe, const std::string& dump) {
    printf("\n--- Live ACO gfx1102 ISA Audit: %s ---\n", name.c_str());
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
    uint32_t ec = 0; VK_CHECK(ctx.pfnGetExecProps(ctx.device, &pi, &ec, nullptr));
    std::vector<VkPipelineExecutablePropertiesKHR> props(ec, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    VK_CHECK(ctx.pfnGetExecProps(ctx.device, &pi, &ec, props.data()));
    for (uint32_t i = 0; i < ec; ++i) {
        printf("  Exec[%u] subgroupSize=%u\n", i, props[i].subgroupSize);
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, i};
        uint32_t sc = 0; VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &sc, nullptr));
        std::vector<VkPipelineExecutableStatisticKHR> stats(sc, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &sc, stats.data()));
        for (auto& s : stats) {
            if (strcmp(s.name, "SGPRs") == 0 || strcmp(s.name, "VGPRs") == 0 ||
                strcmp(s.name, "Spilled VGPRs") == 0 || strcmp(s.name, "LDS size") == 0 ||
                strcmp(s.name, "Scratch size") == 0 || strcmp(s.name, "Subgroups per SIMD") == 0 ||
                strcmp(s.name, "Pre-Sched VGPRs") == 0 || strcmp(s.name, "VALU") == 0 ||
                strcmp(s.name, "VMEM") == 0 || strcmp(s.name, "SMEM") == 0 || strcmp(s.name, "VOPD") == 0) {
                printf("    %-24s = %llu\n", s.name, (unsigned long long)s.value.u64);
            }
        }
        uint32_t ic = 0; VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, nullptr));
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(ic, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, irs.data()));
        for (auto& ir : irs) {
            if (ir.isText && ir.dataSize > 0 && strstr(ir.name, "Assembly") != nullptr) {
                std::string text(ir.dataSize, '\0');
                ir.pData = text.data();
                VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, irs.data()));
                std::ofstream(dump) << text;
                auto cnt = [&](const char* sub) {
                    size_t c = 0, p = 0;
                    while ((p = text.find(sub, p)) != std::string::npos) { ++c; p += strlen(sub); }
                    return c;
                };
                printf("    ISA Counts: s_clause=%zu global_load_b128=%zu v_pk_fma_f16=%zu v_pk_mul_f16=%zu v_dot2=%zu glc=%zu scratch=%zu\n",
                       cnt("s_clause"), cnt("global_load_b128"), cnt("v_pk_fma_f16"),
                       cnt("v_pk_mul_f16"), cnt("v_dot2"), cnt("glc"), cnt("scratch_"));
                break;
            }
        }
    }
}

int main() {
    VkCtx ctx = init_vk();
    printf("Device: %s | timestampPeriod=%.2f ns\n", ctx.dev_props.deviceName, ctx.timestamp_period_ns);

    auto make_pl = [&](uint32_t sz) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sz};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pl));
        return pl;
    };

    VkPipelineLayout pl_qkv = make_pl(64);
    VkPipeline pipe_qkv = make_pipe(ctx, "phase0/build/fused_qkv_lora16_v2.spv", pl_qkv);
    inspect_isa(ctx, "fused_qkv_lora16_v2.comp", pipe_qkv, "phase0/build/fused_qkv_lora16_v2.isa.txt");

    VkPipelineLayout pl_pw = make_pl(48);
    VkPipeline pipe_pw = make_pipe(ctx, "phase0/build/prewarm_ic.spv", pl_pw);
    inspect_isa(ctx, "prewarm_ic.comp", pipe_pw, "phase0/build/prewarm_ic.isa.txt");

    VkPipelineLayout pl_roof = make_pl(24);
    VkPipeline pipe_roof = make_pipe(ctx, "phase0/build/gddr6_roofline.spv", pl_roof);

    VkQueryPool qp = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 16, 0};
    VK_CHECK(vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp));

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ctx.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cbai, &cmd));

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &fence));

    auto submit_wait = [&]() {
        VK_CHECK(vkResetFences(ctx.device, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX));
    };

    // =========================================================================
    // GATE 0.7 PART A: fused_qkv_lora16_v2 (v_pk_fma_f16 + 4 rows/wave)
    // =========================================================================
    printf("\n==========================================================\n");
    printf("GATE 0.7A: fused_qkv_lora16_v2 (N=5120, K=2304, M=1..4)\n");
    printf("==========================================================\n");
    // Use 4 distinct QKV layer weight sets (4 x 7.54 MiB = 30.1 MiB -> allocate 8 sets = 60.3 MiB > 32 MiB IC for true cold GDDR6!)
    const uint32_t N = 5120, K = 2304;
    const size_t w_nib_sz = (size_t)N * (K / 2);      // 5.898 MB
    const size_t w_scl_sz = (size_t)N * (K / 16) * 2; // 1.475 MB
    const size_t b_lora_sz = (size_t)N * 16 * 2;      // 163.8 KB
    const size_t layer_stride = ((w_nib_sz + w_scl_sz + b_lora_sz + 4095) & ~4095ull); // ~7.54 MB
    const int n_sets = 12; // 90.5 MB >> 32 MB IC -> guaranteed cold GDDR6 streaming!

    Buffer w_pool = make_buf(ctx, layer_stride * n_sets, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer x_buf  = make_buf(ctx, 4 * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer z_buf  = make_buf(ctx, 4 * 3 * 16 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer o_buf  = make_buf(ctx, 4 * N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    struct QkvPC { uint64_t wn, ws, x, b, z, out; uint32_t N, K, M; float sc; };
    for (uint32_t M : {1u, 2u, 3u, 4u}) {
        auto run_bench = [&](uint64_t& gpu_ns) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qkv);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            for (int r = 0; r < 48; ++r) {
                uint64_t base = w_pool.addr + (size_t)(r % n_sets) * layer_stride;
                QkvPC pc{base, base + w_nib_sz, x_buf.addr, base + w_nib_sz + w_scl_sz, z_buf.addr, o_buf.addr, N, K, M, 1.0f};
                vkCmdPushConstants(cmd, pl_qkv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, N / 4, 1, 1);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            submit_wait();
            uint64_t ts[2];
            VK_CHECK(vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            gpu_ns = (uint64_t)((double)(ts[1] - ts[0]) * ctx.timestamp_period_ns);
        };
        uint64_t ns = 0;
        run_bench(ns); // warmup
        run_bench(ns);
        double ms = ns / 1e6;
        double per_layer_us = (ns / 1e3) / 48.0;
        double bytes_per_layer = (double)(w_nib_sz + w_scl_sz + b_lora_sz);
        double eff_gbps = (bytes_per_layer * 48.0) / (double)ns;
        printf("  COLD GDDR6 M=%u (48 layers): %6.3f ms (%5.1f us/layer) | eff BW: %6.1f GB/s\n",
               M, ms, per_layer_us, eff_gbps);
    }

    // =========================================================================
    // GATE 0.7 PART B: Path A1 (prewarm_ic.comp) LIVE PROMOTION / FALSIFICATION
    // =========================================================================
    printf("\n==========================================================\n");
    printf("GATE 0.7B: PATH A1 (prewarm_ic.comp) LIVE IC SURVIVAL TEST\n");
    printf("==========================================================\n");
    // Simulate L+1 guaranteed 15.08 MB payload = 2 distinct QKV weight sets (sets 0 and 1 = 15.08 MB inside 24 MiB IC cap)
    // Thrash IC with 128 MiB buffer before EVERY trial so sets 0 & 1 are 100% cold in GDDR6!
    const size_t thrash_sz = 128ull * 1024 * 1024;
    Buffer thrash_buf = make_buf(ctx, thrash_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer dummy_buf  = make_buf(ctx, 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer l2_flag    = make_buf(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    // ReBAR coherent flag in DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (MemType[3] ReBAR!)
    Buffer rebar_flag = make_buf(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true);

    struct RoofPC { uint64_t s, d; uint32_t n16, iters; };
    struct PwPC { uint64_t w, rf, lf, dum; uint32_t n16, target, poll_cyc, max_polls; };

    auto record_thrash = [&]() {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_roof);
        RoofPC rpc{thrash_buf.addr, dummy_buf.addr, (uint32_t)(thrash_sz / 16), 2};
        vkCmdPushConstants(cmd, pl_roof, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDispatch(cmd, 512, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    auto record_L1_payload = [&]() {
        // 2 back-to-back QKV dispatches (sets 0 & 1 = 15.08 MB, matching L+1 guaranteed 15.40 MB dense+localKV!)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qkv);
        for (int s = 0; s < 2; ++s) {
            uint64_t base = w_pool.addr + (size_t)s * layer_stride;
            QkvPC pc{base, base + w_nib_sz, x_buf.addr, base + w_nib_sz + w_scl_sz, z_buf.addr, o_buf.addr, N, K, 1u, 1.0f};
            vkCmdPushConstants(cmd, pl_qkv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, N / 4, 1, 1);
        }
    };

    // 1. Measure COLD L+1 (15.08 MB) baseline (median of 15 runs)
    auto measure_cold_L1 = [&]() {
        std::vector<double> vals;
        for (int it = 0; it < 15; ++it) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            record_thrash();
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            record_L1_payload();
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            submit_wait();
            uint64_t ts[2];
            VK_CHECK(vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            vals.push_back((double)(ts[1] - ts[0]) * ctx.timestamp_period_ns / 1e3);
        }
        std::sort(vals.begin(), vals.end());
        return vals[vals.size() / 2];
    };

    double cold_L1_us = measure_cold_L1();
    printf("  COLD L+1 Baseline (15.08 MB, post-128 MiB IC flush): %6.1f us (%.1f GB/s)\n",
           cold_L1_us, (15.08e6) / (cold_L1_us * 1e3));

    // 2. Measure HOT L+1 (back-to-back without thrash -> upper bound of 938 GB/s IC!)
    {
        std::vector<double> vals;
        for (int it = 0; it < 15; ++it) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            record_L1_payload(); // warm
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            record_L1_payload(); // hot!
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            submit_wait();
            uint64_t ts[2];
            VK_CHECK(vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            vals.push_back((double)(ts[1] - ts[0]) * ctx.timestamp_period_ns / 1e3);
        }
        std::sort(vals.begin(), vals.end());
        printf("  HOT  L+1 Ceiling  (15.08 MB, already in 32 MiB IC) : %6.1f us (%.1f GB/s) | Max Possible Save = +%.1f us\n",
               vals[7], (15.08e6) / (vals[7] * 1e3), cold_L1_us - vals[7]);
    }

    // 3. Test prewarm_ic.comp (15.08 MB and 23.95 MB) with BOTH barrier modes across T_bubble in {25, 80, 150, 220, 1900} us!
    uint32_t epoch = 1;
    for (int barrier_mode = 0; barrier_mode < 2; ++barrier_mode) {
        printf("\n  --- Barrier Mode %d: %s ---\n", barrier_mode,
               barrier_mode == 0 ? "Execution-Only (0 access flags -> ZERO ACQUIRE_MEM flush)"
                                 : "SHADER_WRITE -> SHADER_READ (tests RADV ACQUIRE_MEM flush!)");
        int bubbles[] = {25, 80, 150, 220, 1900};
        for (int b_us : bubbles) {
            std::vector<double> l1_us_v, pw_us_v, tail_us_v;
            for (int it = 0; it < 9; ++it) {
                ++epoch;
                volatile uint32_t* rptr = (volatile uint32_t*)rebar_flag.mapped;
                *rptr = 0;

                // First thrash IC synchronously in its own submit so bubble timer starts cleanly at prewarm launch!
                {
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    VK_CHECK(vkResetCommandBuffer(cmd, 0));
                    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                    vkCmdFillBuffer(cmd, l2_flag.buf, 0, 4, 0);
                    record_thrash();
                    VK_CHECK(vkEndCommandBuffer(cmd));
                    submit_wait();
                }

                // Record: [ts0] prewarm_ic -> [ts1] barrier -> [ts2] L+1 QKV -> [ts3]
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                VK_CHECK(vkResetCommandBuffer(cmd, 0));
                VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                vkCmdResetQueryPool(cmd, qp, 0, 4);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pw);
                // Warm exact 2*layer_stride (15.08 MB guaranteed L+1 payload); poll_cycles=400 = 4.0 us @ 100 MHz realtime clock!
                PwPC ppc{w_pool.addr, rebar_flag.addr, l2_flag.addr, dummy_buf.addr,
                         (uint32_t)((2 * layer_stride) / 16), epoch, 400u /*4 us @ 100MHz*/, 2500u /*10 ms cap*/};
                vkCmdPushConstants(cmd, pl_pw, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
                vkCmdDispatch(cmd, 65, 1, 1); // WG0 watchdog + 64 worker WGs

                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                if (barrier_mode == 0) {
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 0, nullptr);
                } else {
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &mb, 0, nullptr, 0, nullptr);
                }
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 2);
                record_L1_payload();
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 3);
                VK_CHECK(vkEndCommandBuffer(cmd));

                VK_CHECK(vkResetFences(ctx.device, 1, &fence));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1; si.pCommandBuffers = &cmd;

                double t_sub = now_us();
                VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, fence));
                // Busy-wait exact b_us simulated CPU cold-miss bubble, then flip ReBAR flag!
                while (now_us() - t_sub < (double)b_us) { __builtin_ia32_pause(); }
                *rptr = epoch;
                std::atomic_thread_fence(std::memory_order_release);
                double t_flag = now_us();

                VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX));
                double t_done = now_us();

                uint64_t ts[4];
                VK_CHECK(vkGetQueryPoolResults(ctx.device, qp, 0, 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                double pw_us = (double)(ts[1] - ts[0]) * ctx.timestamp_period_ns / 1e3;
                double l1_us = (double)(ts[3] - ts[2]) * ctx.timestamp_period_ns / 1e3;
                // Critical-path tail after CPU sets flag = total wall time after t_flag minus L1 GPU time (approx)
                double post_flag_us = (t_done - t_flag) - l1_us;
                pw_us_v.push_back(pw_us);
                l1_us_v.push_back(l1_us);
                tail_us_v.push_back(post_flag_us);
            }
            std::sort(pw_us_v.begin(), pw_us_v.end());
            std::sort(l1_us_v.begin(), l1_us_v.end());
            std::sort(tail_us_v.begin(), tail_us_v.end());
            double pw_m = pw_us_v[4], l1_m = l1_us_v[4], tail_m = tail_us_v[4];
            double raw_save = cold_L1_us - l1_m;
            printf("  T_bubble=%4d us | prewarm=%6.1f us | L+1=%5.1f us (vs cold %5.1f us -> raw save %+5.1f us) | post-flag overhead ~%5.1f us\n",
                   b_us, pw_m, l1_m, cold_L1_us, raw_save, tail_m);
        }
    }

    free_buf(ctx, thrash_buf); free_buf(ctx, dummy_buf); free_buf(ctx, l2_flag); free_buf(ctx, rebar_flag);
    free_buf(ctx, w_pool); free_buf(ctx, x_buf); free_buf(ctx, z_buf); free_buf(ctx, o_buf);
    vkDestroyFence(ctx.device, fence, nullptr);
    vkDestroyQueryPool(ctx.device, qp, nullptr);
    vkDestroyPipeline(ctx.device, pipe_qkv, nullptr); vkDestroyPipelineLayout(ctx.device, pl_qkv, nullptr);
    vkDestroyPipeline(ctx.device, pipe_pw, nullptr);  vkDestroyPipelineLayout(ctx.device, pl_pw, nullptr);
    vkDestroyPipeline(ctx.device, pipe_roof, nullptr); vkDestroyPipelineLayout(ctx.device, pl_roof, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    return 0;
}
