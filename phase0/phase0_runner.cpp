#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <liburing.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define VK_CHECK(x) do { \
    VkResult err__ = (x); \
    if (err__ != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK failed at line %d: err=%d\n", __LINE__, (int)err__); \
        std::exit(1); \
    } \
} while (0)

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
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

struct MemInfo {
    long cached_kb = 0;
    long dirty_kb = 0;
    long swap_free_kb = 0;
};

static MemInfo read_meminfo() {
    MemInfo m{};
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Cached:", 0) == 0) sscanf(line.c_str(), "Cached: %ld", &m.cached_kb);
        else if (line.rfind("Dirty:", 0) == 0) sscanf(line.c_str(), "Dirty: %ld", &m.dirty_kb);
        else if (line.rfind("SwapFree:", 0) == 0) sscanf(line.c_str(), "SwapFree: %ld", &m.swap_free_kb);
    }
    return m;
}

struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue compute_queue = VK_NULL_HANDLE;
    uint32_t compute_family = 0;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceProperties dev_props{};
    bool has_exec_props = false;
    PFN_vkGetPipelineExecutablePropertiesKHR pfnGetExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pfnGetExecStats = nullptr;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfnGetExecIR = nullptr;
};

static uint32_t find_mem_type(const VkCtx& ctx, uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid = 0) {
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) continue;
        auto flags = ctx.mem_props.memoryTypes[i].propertyFlags;
        if ((flags & req) == req && (flags & avoid) == 0) return i;
    }
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) continue;
        auto flags = ctx.mem_props.memoryTypes[i].propertyFlags;
        if ((flags & req) == req) return i;
    }
    fprintf(stderr, "No matching Vulkan memory type!\n");
    std::exit(1);
}

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

static Buffer create_buffer(const VkCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid = 0, bool map = false) {
    Buffer b{};
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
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
    mai.memoryTypeIndex = find_mem_type(ctx, mr.memoryTypeBits, req, avoid);
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, b.buf, b.mem, 0));

    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdai.buffer = b.buf;
    b.addr = vkGetBufferDeviceAddress(ctx.device, &bdai);

    if (map) {
        VK_CHECK(vkMapMemory(ctx.device, b.mem, 0, size, 0, &b.mapped));
    }
    return b;
}

static void destroy_buffer(const VkCtx& ctx, Buffer& b) {
    if (b.mapped) vkUnmapMemory(ctx.device, b.mem);
    if (b.buf) vkDestroyBuffer(ctx.device, b.buf, nullptr);
    if (b.mem) vkFreeMemory(ctx.device, b.mem, nullptr);
    b = {};
}

static VkCtx init_vulkan() {
    VkCtx ctx{};
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "phase0_probe";
    ai.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &ctx.instance));

    uint32_t dev_cnt = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(ctx.instance, &dev_cnt, nullptr));
    std::vector<VkPhysicalDevice> devs(dev_cnt);
    VK_CHECK(vkEnumeratePhysicalDevices(ctx.instance, &dev_cnt, devs.data()));
    ctx.phys = devs[0];
    vkGetPhysicalDeviceProperties(ctx.phys, &ctx.dev_props);
    vkGetPhysicalDeviceMemoryProperties(ctx.phys, &ctx.mem_props);

    printf("==========================================================\n");
    printf("Vulkan Device: %s (API %u.%u.%u)\n", ctx.dev_props.deviceName,
           VK_VERSION_MAJOR(ctx.dev_props.apiVersion),
           VK_VERSION_MINOR(ctx.dev_props.apiVersion),
           VK_VERSION_PATCH(ctx.dev_props.apiVersion));
    for (uint32_t i = 0; i < ctx.mem_props.memoryHeapCount; ++i) {
        printf("  Heap[%u]: %.3f GiB (flags=0x%x)\n", i,
               (double)ctx.mem_props.memoryHeaps[i].size / (1024.0 * 1024.0 * 1024.0),
               ctx.mem_props.memoryHeaps[i].flags);
    }
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i) {
        auto mt = ctx.mem_props.memoryTypes[i];
        printf("  MemType[%u]: heap=%u flags=0x%x (DL=%d HV=%d HC=%d CACHED=%d)\n", i, mt.heapIndex, mt.propertyFlags,
               !!(mt.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
               !!(mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
               !!(mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
               !!(mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
    }

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qf_cnt, qfs.data());
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx.compute_family = i; break; }
    }

    // Check extensions
    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &ext_cnt, nullptr);
    std::vector<VkExtensionProperties> exts(ext_cnt);
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &ext_cnt, exts.data());
    std::vector<const char*> req_exts;
    for (auto& e : exts) {
        if (strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) {
            ctx.has_exec_props = true;
            req_exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        }
    }

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    exec_feat.pipelineExecutableInfo = ctx.has_exec_props ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.pNext = ctx.has_exec_props ? &exec_feat : nullptr;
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
    qci.queueFamilyIndex = ctx.compute_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)req_exts.size();
    dci.ppEnabledExtensionNames = req_exts.data();
    VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &ctx.device));

    vkGetDeviceQueue(ctx.device, ctx.compute_family, 0, &ctx.compute_queue);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = ctx.compute_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(ctx.device, &cpci, nullptr, &ctx.cmd_pool));

    if (ctx.has_exec_props) {
        ctx.pfnGetExecProps = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(
            ctx.device, "vkGetPipelineExecutablePropertiesKHR");
        ctx.pfnGetExecStats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(
            ctx.device, "vkGetPipelineExecutableStatisticsKHR");
        ctx.pfnGetExecIR = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(
            ctx.device, "vkGetPipelineExecutableInternalRepresentationsKHR");
    }
    return ctx;
}

static void inspect_pipeline_isa(const VkCtx& ctx, const std::string& name, VkPipeline pipe, const std::string& dump_path) {
    printf("\n--- ACO Live gfx1102 ISA Audit: %s ---\n", name.c_str());
    if (!ctx.has_exec_props) { printf("  (pipeline_executable_properties unavailable)\n"); return; }

    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pi.pipeline = pipe;
    uint32_t exec_cnt = 0;
    VK_CHECK(ctx.pfnGetExecProps(ctx.device, &pi, &exec_cnt, nullptr));
    std::vector<VkPipelineExecutablePropertiesKHR> props(exec_cnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    VK_CHECK(ctx.pfnGetExecProps(ctx.device, &pi, &exec_cnt, props.data()));

    for (uint32_t i = 0; i < exec_cnt; ++i) {
        printf("  Executable[%u]: %s | subgroupSize=%u\n", i, props[i].name, props[i].subgroupSize);
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = pipe;
        ei.executableIndex = i;

        uint32_t stat_cnt = 0;
        VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &stat_cnt, nullptr));
        std::vector<VkPipelineExecutableStatisticKHR> stats(stat_cnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &stat_cnt, stats.data()));
        for (auto& s : stats) {
            if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
                printf("    %-28s = %llu\n", s.name, (unsigned long long)s.value.u64);
            else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR)
                printf("    %-28s = %lld\n", s.name, (long long)s.value.i64);
            else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR)
                printf("    %-28s = %.3f\n", s.name, s.value.f64);
            else
                printf("    %-28s = %s\n", s.name, s.value.b32 ? "true" : "false");
        }

        uint32_t ir_cnt = 0;
        VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ir_cnt, nullptr));
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(ir_cnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ir_cnt, irs.data()));
        for (auto& ir : irs) {
            if (ir.isText && ir.dataSize > 0 && strstr(ir.name, "Assembly") != nullptr) {
                std::string text(ir.dataSize, '\0');
                ir.pData = text.data();
                VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ir_cnt, irs.data()));
                std::ofstream out(dump_path);
                out << text;
                // Count key gfx1102 instructions
                auto count_sub = [&](const char* sub) {
                    size_t cnt = 0, pos = 0;
                    while ((pos = text.find(sub, pos)) != std::string::npos) { ++cnt; pos += strlen(sub); }
                    return cnt;
                };
                printf("    ISA Dump -> %s (%zu bytes)\n", dump_path.c_str(), ir.dataSize);
                printf("    Inst Counts: s_clause=%zu global_load_b128=%zu v_dot2=%zu v_pk_mul_f16=%zu scratch=%zu\n",
                       count_sub("s_clause"), count_sub("global_load_b128"),
                       count_sub("v_dot2"), count_sub("v_pk_mul_f16"), count_sub("scratch_"));
                break;
            }
        }
    }
}

static VkPipeline make_compute_pipeline(const VkCtx& ctx, const std::string& spv_path,
                                        VkPipelineLayout layout) {
    auto code = read_spv(spv_path);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smci, nullptr, &mod));

    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.flags = ctx.has_exec_props
        ? (VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR)
        : 0;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = mod;
    pci.stage.pName = "main";
    pci.layout = layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));
    vkDestroyShaderModule(ctx.device, mod, nullptr);
    return pipe;
}

static void submit_and_wait(const VkCtx& ctx, VkCommandBuffer cmd) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &fence));
    VK_CHECK(vkQueueSubmit(ctx.compute_queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(ctx.device, fence, nullptr);
}

int main() {
    VkCtx ctx = init_vulkan();

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = ctx.cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cbai, &cmd));

    // =========================================================================
    // TEST 1: LIVE ACO ISA AUDIT (lora_down_a, fused_qkv_lora16, gddr6_roofline)
    // =========================================================================
    printf("\n==========================================================\n");
    printf("TEST 1: LIVE MESA RADV ACO gfx1102 ISA & REGISTER GATE\n");
    printf("==========================================================\n");

    auto make_pc_layout = [&](uint32_t pc_size) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pl));
        return pl;
    };

    VkPipelineLayout pl_lora = make_pc_layout(28);
    VkPipeline pipe_lora = make_compute_pipeline(ctx, "phase0/build/lora_down_a.spv", pl_lora);
    inspect_pipeline_isa(ctx, "lora_down_a.comp", pipe_lora, "phase0/build/lora_down_a.isa.txt");

    VkPipelineLayout pl_qkv = make_pc_layout(64);
    VkPipeline pipe_qkv = make_compute_pipeline(ctx, "phase0/build/fused_qkv_lora16.spv", pl_qkv);
    inspect_pipeline_isa(ctx, "fused_qkv_lora16.comp", pipe_qkv, "phase0/build/fused_qkv_lora16.isa.txt");

    VkPipelineLayout pl_roof = make_pc_layout(24);
    VkPipeline pipe_roof = make_compute_pipeline(ctx, "phase0/build/gddr6_roofline.spv", pl_roof);
    inspect_pipeline_isa(ctx, "gddr6_roofline.comp", pipe_roof, "phase0/build/gddr6_roofline.isa.txt");

    // =========================================================================
    // TEST 2: EXHAUSTIVE 16 x 256 (e2m1 x e4m3) HARDWARE NUMERIC CHECK
    // =========================================================================
    printf("\n==========================================================\n");
    printf("TEST 2: LIVE RX 7600 EXHAUSTIVE 16x256 (e2m1 x e4m3) CHECK\n");
    printf("==========================================================\n");
    {
        VkDescriptorSetLayoutBinding bind{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 1;
        dslci.pBindings = &bind;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &dsl));

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        VkPipelineLayout pl_e2m1 = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pl_e2m1));
        VkPipeline pipe_e2m1 = make_compute_pipeline(ctx, "phase0/build/e2m1_exhaustive_test.spv", pl_e2m1);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dp));

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dsai, &ds));

        Buffer res_buf = create_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true);
        memset(res_buf.mapped, 0, 64);

        VkDescriptorBufferInfo dbi{res_buf.buf, 0, 64};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wds.dstSet = ds;
        wds.dstBinding = 0;
        wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(ctx.device, 1, &wds, 0, nullptr);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_e2m1);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_e2m1, 0, 1, &ds, 0, nullptr);
        vkCmdDispatch(cmd, 64, 1, 1); // 4096 threads
        VK_CHECK(vkEndCommandBuffer(cmd));
        submit_and_wait(ctx, cmd);

        uint32_t* r = (uint32_t*)res_buf.mapped;
        printf("  BANNED (FP16 e4m3 * 2^14) NaN/INF count : %u / 4096\n", r[0]);
        printf("  SPLIT  (2^7 * 2^7 FP16)   NaN/INF count : %u | FTZ/err count: %u\n", r[1], r[2]);
        printf("  FP32   (float(h)*2^14*s)  NaN/INF count : %u | FTZ/err count: %u\n", r[4], r[5]);
        printf("  0x0200 * 128.0 raw FP16 bits            : 0x%04x (expected 0x1e00 = 2^-8 = 0.00390625)\n", r[6] & 0xFFFFu);

        destroy_buffer(ctx, res_buf);
        vkDestroyDescriptorPool(ctx.device, dp, nullptr);
        vkDestroyPipeline(ctx.device, pipe_e2m1, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl_e2m1, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    }

    // =========================================================================
    // TEST 3: RX 7600 MEMORY HIERARCHY ROOFLINE (64 KB -> 256 MB) + QKV GEMV
    // =========================================================================
    printf("\n==========================================================\n");
    printf("TEST 3: RX 7600 MEMORY HIERARCHY ROOFLINE & QKV+LoRA GEMV\n");
    printf("==========================================================\n");
    {
        const size_t max_bytes = 256ull * 1024 * 1024;
        Buffer vram_src = create_buffer(ctx, max_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer vram_dst = create_buffer(ctx, 1024 * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        uint32_t sizes_kb[] = {64, 512, 2048, 8192, 16384, 32768, 65536, 131072, 262144};
        struct RoofPC { uint64_t s; uint64_t d; uint32_t n16; uint32_t iters; };
        for (uint32_t skb : sizes_kb) {
            uint64_t bytes = (uint64_t)skb * 1024ull;
            uint32_t n16 = (uint32_t)(bytes / 16ull);
            // Target ~2 GiB total traffic per measurement
            uint32_t iters = std::max(4u, (uint32_t)((2048ull * 1024 * 1024) / bytes));
            uint32_t wgs = std::min(512u, std::max(32u, n16 / 512u));
            RoofPC pc{vram_src.addr, vram_dst.addr, n16, iters};

            auto run_once = [&]() {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                VK_CHECK(vkResetCommandBuffer(cmd, 0));
                VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_roof);
                vkCmdPushConstants(cmd, pl_roof, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, wgs, 1, 1);
                VK_CHECK(vkEndCommandBuffer(cmd));
                submit_and_wait(ctx, cmd);
            };
            run_once(); // warmup
            double t0 = now_ms();
            run_once();
            double dt = now_ms() - t0;
            double total_gb = ((double)bytes * iters) / 1e9;
            double gbps = total_gb / (dt / 1e3);
            printf("  Working Set %7u KiB (%6.1f MiB): %7.2f ms -> %7.1f GB/s\n",
                   skb, skb / 1024.0, dt, gbps);
        }

        // Benchmark fused_qkv_lora16 on N=5120, K=2304 (48 dispatches = 1 full token worth of QKV!)
        const uint32_t N = 5120, K = 2304;
        size_t w_nib_sz = (size_t)N * (K / 2); // 5.898 MB
        size_t w_scl_sz = (size_t)N * (K / 16) * 2; // 1.475 MB
        size_t b_lora_sz = (size_t)N * 16 * 2; // 163 KB
        Buffer w_nib = create_buffer(ctx, w_nib_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer w_scl = create_buffer(ctx, w_scl_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer x_buf = create_buffer(ctx, 4 * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer b_buf = create_buffer(ctx, b_lora_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer z_buf = create_buffer(ctx, 4 * 3 * 16 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer o_buf = create_buffer(ctx, 4 * N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        struct QkvPC {
            uint64_t w_nib, w_scl, x, b, z, out;
            uint32_t N, K, M;
            float scale;
        };
        for (uint32_t M : {1u, 3u}) {
            QkvPC pc{w_nib.addr, w_scl.addr, x_buf.addr, b_buf.addr, z_buf.addr, o_buf.addr, N, K, M, 1.0f};
            const int reps = 48;
            auto run_qkv = [&]() {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                VK_CHECK(vkResetCommandBuffer(cmd, 0));
                VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qkv);
                vkCmdPushConstants(cmd, pl_qkv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                for (int r = 0; r < reps; ++r) {
                    vkCmdDispatch(cmd, N, 1, 1);
                }
                VK_CHECK(vkEndCommandBuffer(cmd));
                submit_and_wait(ctx, cmd);
            };
            run_qkv(); // warmup
            double t0 = now_ms();
            run_qkv();
            double dt = now_ms() - t0;
            double bytes_per_disp = (double)(w_nib_sz + w_scl_sz + b_lora_sz);
            double eff_gbps = (bytes_per_disp * reps) / (dt * 1e6);
            printf("  fused_qkv_lora16 (N=5120,K=2304,M=%u, 48 layers): %.3f ms (%.1f us/layer) | eff BW: %.1f GB/s\n",
                   M, dt, (dt * 1000.0) / reps, eff_gbps);
        }

        destroy_buffer(ctx, w_nib); destroy_buffer(ctx, w_scl); destroy_buffer(ctx, x_buf);
        destroy_buffer(ctx, b_buf); destroy_buffer(ctx, z_buf); destroy_buffer(ctx, o_buf);
        destroy_buffer(ctx, vram_src); destroy_buffer(ctx, vram_dst);
    }

    // =========================================================================
    // TEST 4: O_DIRECT -> vkMapMemory -EFAULT PROOF, PIPELINED BOUNCE-PIPE & PCIe H2D
    // =========================================================================
    printf("\n==========================================================\n");
    printf("TEST 4: O_DIRECT BOUNCE-PIPE, PCIe H2D & SINGLE-NVMe HoL\n");
    printf("==========================================================\n");
    {
        const std::string tmp_path = "/home/marcos/Downloads/inkling_mini_engine/phase0/build/test_1gb.bin";
        const size_t file_sz = 1024ull * 1024 * 1024; // 1.0 GiB
        const size_t bounce_sz = 64ull * 1024 * 1024; // 64 MiB
        const size_t stage_sz = 128ull * 1024 * 1024; // 128 MiB

        // Allocate 64 MiB 2 MiB-aligned hugepage-advised bounce buffer
        void* bounce_ptr = nullptr;
        if (posix_memalign(&bounce_ptr, 2 * 1024 * 1024, bounce_sz) != 0) { perror("posix_memalign"); return 1; }
        madvise(bounce_ptr, bounce_sz, MADV_HUGEPAGE);
        memset(bounce_ptr, 0x5A, bounce_sz);

        // Allocate 128 MiB HOST_VISIBLE | HOST_COHERENT | HOST_CACHED GTT staging ring (avoid DEVICE_LOCAL)
        Buffer stage_gtt = create_buffer(ctx, stage_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        // Allocate 128 MiB VRAM target arena slice
        Buffer vram_arena = create_buffer(ctx, stage_sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        // Create 1.0 GiB file with O_DIRECT writes (so zero Dirty/Cached pollution!)
        int fd_w = open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_DIRECT, 0644);
        if (fd_w < 0) { perror("open O_DIRECT write"); return 1; }
        double tw0 = now_ms();
        for (size_t off = 0; off < file_sz; off += bounce_sz) {
            ssize_t w = pwrite(fd_w, bounce_ptr, bounce_sz, (off_t)off);
            if (w != (ssize_t)bounce_sz) { perror("pwrite O_DIRECT"); return 1; }
        }
        fsync(fd_w);
        close(fd_w);
        printf("  Created 1.0 GiB O_DIRECT test file in %.1f ms (%.2f GB/s write)\n",
               now_ms() - tw0, 1.07374 / ((now_ms() - tw0) / 1e3));

        int fd_r = open(tmp_path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_r < 0) { perror("open O_DIRECT read"); return 1; }

        // 4a. Confirm DEAD_ENDS #46: O_DIRECT directly into vkMapMemory pointer
        ssize_t direct_vk = pread(fd_r, stage_gtt.mapped, 4096, 0);
        int saved_errno = errno;
        printf("  [DEAD_ENDS #46 Check] pread(O_DIRECT -> vkMapMemory GTT ptr): ret=%zd errno=%d (%s)\n",
               direct_vk, saved_errno, strerror(saved_errno));

        // Also test ReBAR DEVICE_LOCAL | HOST_VISIBLE if available
        Buffer stage_rebar = create_buffer(ctx, 4 * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true);
        ssize_t direct_rebar = pread(fd_r, stage_rebar.mapped, 4096, 0);
        int rebar_errno = errno;
        printf("  [DEAD_ENDS #46 Check] pread(O_DIRECT -> vkMapMemory ReBAR ptr): ret=%zd errno=%d (%s)\n",
               direct_rebar, rebar_errno, strerror(rebar_errno));
        destroy_buffer(ctx, stage_rebar);

        // 4b. Pure PCIe 4.0 x8 H2D Throughput (128 MiB x 8 = 1.0 GiB, 4-region scatter copy)
        {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            auto do_h2d = [&]() {
                VK_CHECK(vkResetCommandBuffer(cmd, 0));
                VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                VkBufferCopy regs[4];
                for (int r = 0; r < 4; ++r) {
                    regs[r].srcOffset = (VkDeviceSize)r * (32ull * 1024 * 1024);
                    regs[r].dstOffset = (VkDeviceSize)((3 - r) * (32ull * 1024 * 1024)); // scattered
                    regs[r].size = 32ull * 1024 * 1024;
                }
                for (int k = 0; k < 8; ++k) vkCmdCopyBuffer(cmd, stage_gtt.buf, vram_arena.buf, 4, regs);
                VK_CHECK(vkEndCommandBuffer(cmd));
                submit_and_wait(ctx, cmd);
            };
            do_h2d(); // warmup
            double t0 = now_ms();
            do_h2d();
            double dt = now_ms() - t0;
            printf("  PCIe 4.0 x8 H2D (1.0 GiB GTT HOST_CACHED -> VRAM 4-region scatter): %.1f ms -> %.2f GB/s\n",
                   dt, 1.07374 / (dt / 1e3));
        }

        // 4c. Setup io_uring with SINGLE_ISSUER | DEFER_TASKRUN, SQPOLL=off
        struct io_uring ring{};
        struct io_uring_params params{};
        params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        int rret = io_uring_queue_init_params(64, &ring, &params);
        if (rret < 0) {
            fprintf(stderr, "io_uring_queue_init_params failed: %s\n", strerror(-rret));
            return 1;
        }

        // Test DEAD_ENDS #46 via IORING_REGISTER_BUFFERS (4 KiB so under 8 MiB RLIMIT_MEMLOCK!)
        {
            struct iovec gtt_iov{stage_gtt.mapped, 4096};
            int rg = io_uring_register_buffers(&ring, &gtt_iov, 1);
            printf("  [DEAD_ENDS #46 Check] io_uring_register_buffers(4KiB vkMapMemory GTT)  : ret=%d (%s)\n",
                   rg, rg < 0 ? strerror(-rg) : "OK");
            if (rg == 0) io_uring_unregister_buffers(&ring);

            Buffer tmp_rebar = create_buffer(ctx, 65536, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true);
            struct iovec rb_iov{tmp_rebar.mapped, 4096};
            int rr = io_uring_register_buffers(&ring, &rb_iov, 1);
            printf("  [DEAD_ENDS #46 Check] io_uring_register_buffers(4KiB vkMapMemory ReBAR): ret=%d (%s)\n",
                   rr, rr < 0 ? strerror(-rr) : "OK");
            if (rr == 0) io_uring_unregister_buffers(&ring);
            destroy_buffer(ctx, tmp_rebar);
        }

        struct iovec iov{bounce_ptr, bounce_sz};
        int reg_ret = io_uring_register_buffers(&ring, &iov, 1);
        bool use_fixed = (reg_ret == 0);
        printf("  io_uring_register_buffers(64 MiB bounce): %s (%s) -> using %s\n",
               use_fixed ? "OK" : "FAILED", use_fixed ? "registered" : strerror(-reg_ret),
               use_fixed ? "IORING_OP_READ_FIXED" : "IORING_OP_READ (needs RLIMIT_MEMLOCK >= 64 MiB for FIXED)");
        auto prep_rd = [&](struct io_uring_sqe* sqe, void* dst, unsigned len, uint64_t off) {
            if (use_fixed) io_uring_prep_read_fixed(sqe, fd_r, dst, len, off, 0);
            else           io_uring_prep_read(sqe, fd_r, dst, len, off);
        };

        // Create 2 command buffers + 2 fences for overlapping Vulkan scatter copies
        VkCommandBuffer cbs[2];
        VkCommandBufferAllocateInfo cb2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cb2.commandPool = ctx.cmd_pool;
        cb2.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb2.commandBufferCount = 2;
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cb2, cbs));
        VkFence fences[2];
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &fences[0]));
        VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &fences[1]));

        // Helper: 5-core parallel memcpy (Cores 1-5)
        auto parallel_memcpy = [](void* dst, const void* src, size_t bytes) {
            const int nthreads = 5;
            size_t chunk = (bytes / nthreads) & ~63ull;
            std::thread ts[nthreads - 1];
            for (int t = 0; t < nthreads - 1; ++t) {
                ts[t] = std::thread([=, &chunk]() {
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t + 1, &cs);
                    sched_setaffinity(0, sizeof(cs), &cs);
                    memcpy((char*)dst + t * chunk, (const char*)src + t * chunk, chunk);
                });
            }
            size_t off = (nthreads - 1) * chunk;
            memcpy((char*)dst + off, (const char*)src + off, bytes - off);
            for (int t = 0; t < nthreads - 1; ++t) ts[t].join();
        };

        // Benchmark Serial 64 MiB vs Pipelined 8 MiB vs Pipelined 4 MiB sub-chunks
        size_t sub_sizes[] = {64ull * 1024 * 1024, 8ull * 1024 * 1024, 4ull * 1024 * 1024};
        for (size_t sub_sz : sub_sizes) {
            MemInfo m0 = read_meminfo();
            size_t n_chunks = file_sz / sub_sz;
            bool pipelined = (sub_sz < bounce_sz);
            size_t n_slots = pipelined ? 4 : 1; // 4 slots inside 64 MiB bounce

            double t0 = now_ms();
            if (!pipelined) {
                for (size_t i = 0; i < n_chunks; ++i) {
                    auto* sqe = io_uring_get_sqe(&ring);
                    prep_rd(sqe, bounce_ptr, (unsigned)sub_sz, (uint64_t)i * sub_sz);
                    io_uring_submit_and_wait(&ring, 1);
                    struct io_uring_cqe* cqe = nullptr;
                    io_uring_peek_cqe(&ring, &cqe);
                    if (cqe->res != (int)sub_sz) { fprintf(stderr, "read err %d\n", cqe->res); return 1; }
                    io_uring_cqe_seen(&ring, cqe);

                    parallel_memcpy(stage_gtt.mapped, bounce_ptr, sub_sz);

                    VK_CHECK(vkWaitForFences(ctx.device, 1, &fences[0], VK_TRUE, UINT64_MAX));
                    VK_CHECK(vkResetFences(ctx.device, 1, &fences[0]));
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    VK_CHECK(vkResetCommandBuffer(cbs[0], 0));
                    VK_CHECK(vkBeginCommandBuffer(cbs[0], &bi));
                    VkBufferCopy regs[4];
                    size_t q = sub_sz / 4;
                    for (int r = 0; r < 4; ++r) {
                        regs[r] = { (VkDeviceSize)(r * q), (VkDeviceSize)(((3 - r) * q)), (VkDeviceSize)q };
                    }
                    vkCmdCopyBuffer(cbs[0], stage_gtt.buf, vram_arena.buf, 4, regs);
                    VK_CHECK(vkEndCommandBuffer(cbs[0]));
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1; si.pCommandBuffers = &cbs[0];
                    VK_CHECK(vkQueueSubmit(ctx.compute_queue, 1, &si, fences[0]));
                }
                VK_CHECK(vkWaitForFences(ctx.device, 1, &fences[0], VK_TRUE, UINT64_MAX));
            } else {
                // Overlapped 3-stage pipeline: io_uring read(i+1) || memcpy(i) || vkCmdCopyBuffer(i-1)
                auto submit_read = [&](size_t idx) {
                    size_t slot = idx % n_slots;
                    auto* sqe = io_uring_get_sqe(&ring);
                    prep_rd(sqe, (char*)bounce_ptr + slot * sub_sz, (unsigned)sub_sz, (uint64_t)idx * sub_sz);
                    sqe->user_data = idx;
                };
                submit_read(0);
                if (n_chunks > 1) submit_read(1);
                io_uring_submit(&ring);

                for (size_t i = 0; i < n_chunks; ++i) {
                    struct io_uring_cqe* cqe = nullptr;
                    io_uring_wait_cqe(&ring, &cqe);
                    if (cqe->res != (int)sub_sz) { fprintf(stderr, "pipe read err %d\n", cqe->res); return 1; }
                    io_uring_cqe_seen(&ring, cqe);

                    if (i + 2 < n_chunks) {
                        submit_read(i + 2);
                        io_uring_submit(&ring);
                    }

                    size_t slot = i % n_slots;
                    size_t vk_slot = i & 1;
                    size_t gtt_off = vk_slot * (64ull * 1024 * 1024);

                    // Wait for previous use of vk_slot staging half
                    VK_CHECK(vkWaitForFences(ctx.device, 1, &fences[vk_slot], VK_TRUE, UINT64_MAX));
                    memcpy((char*)stage_gtt.mapped + gtt_off, (char*)bounce_ptr + slot * sub_sz, sub_sz);

                    VK_CHECK(vkResetFences(ctx.device, 1, &fences[vk_slot]));
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    VK_CHECK(vkResetCommandBuffer(cbs[vk_slot], 0));
                    VK_CHECK(vkBeginCommandBuffer(cbs[vk_slot], &bi));
                    VkBufferCopy regs[4];
                    size_t q = sub_sz / 4;
                    for (int r = 0; r < 4; ++r) {
                        regs[r] = { (VkDeviceSize)(gtt_off + r * q), (VkDeviceSize)(gtt_off + (3 - r) * q), (VkDeviceSize)q };
                    }
                    vkCmdCopyBuffer(cbs[vk_slot], stage_gtt.buf, vram_arena.buf, 4, regs);
                    VK_CHECK(vkEndCommandBuffer(cbs[vk_slot]));
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1; si.pCommandBuffers = &cbs[vk_slot];
                    VK_CHECK(vkQueueSubmit(ctx.compute_queue, 1, &si, fences[vk_slot]));
                }
                VK_CHECK(vkWaitForFences(ctx.device, 2, fences, VK_TRUE, UINT64_MAX));
            }
            double dt = now_ms() - t0;
            MemInfo m1 = read_meminfo();
            double gbps = 1.07374 / (dt / 1e3);
            double proj_2gb_s = (1.95 * 1.07374) / gbps;
            printf("  %s %2zu MiB sub-chunks (1.0 GiB): %6.1f ms -> %5.2f GB/s | Proj 1.95 GiB .kvc: %.3f s | Cached d=%+ld KiB Dirty d=%+ld KiB Swap d=%+ld KiB\n",
                   pipelined ? "Pipelined" : "Serial   ", sub_sz / (1024 * 1024),
                   dt, gbps, proj_2gb_s,
                   m1.cached_kb - m0.cached_kb, m1.dirty_kb - m0.dirty_kb, m1.swap_free_kb - m0.swap_free_kb);
        }

        // 4d. Single-NVMe Contention Falsification: 10-hop random 4 KiB DiskANN proxy
        //     (Idle vs. Concurrent with 4.273 MiB Cold-Expert O_DIRECT io_uring stream!)
        {
            const size_t expert_sz = 4481024; // exact 4.273 MiB 4 KiB-aligned NVFP4 expert
            const int n_queries = 60;
            const int hops = 10;
            std::mt19937_64 rng(42);
            const uint64_t max_4k_page = (file_sz / 4096) - 1;
            const uint64_t max_exp_off = ((file_sz - expert_sz) / 4096);

            auto run_10hop = [&](bool with_experts) {
                std::atomic<bool> stop_bg{false};
                std::thread bg;
                if (with_experts) {
                    bg = std::thread([&]() {
                        int fd_bg = open(tmp_path.c_str(), O_RDONLY | O_DIRECT);
                        void* bg_buf = nullptr;
                        if (posix_memalign(&bg_buf, 4096, expert_sz * 4) != 0) return;
                        struct io_uring bgring{};
                        struct io_uring_params bp{};
                        bp.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
                        io_uring_queue_init_params(16, &bgring, &bp);
                        std::mt19937_64 brng(123);
                        while (!stop_bg.load(std::memory_order_relaxed)) {
                            // Keep QD=4 cold-expert reads in flight (Wayland decode miss burst)
                            for (int q = 0; q < 4; ++q) {
                                uint64_t off = (brng() % max_exp_off) * 4096ull;
                                auto* sqe = io_uring_get_sqe(&bgring);
                                io_uring_prep_read(sqe, fd_bg, (char*)bg_buf + q * expert_sz, expert_sz, off);
                            }
                            io_uring_submit_and_wait(&bgring, 4);
                            for (int q = 0; q < 4; ++q) {
                                struct io_uring_cqe* cqe = nullptr;
                                io_uring_wait_cqe(&bgring, &cqe);
                                io_uring_cqe_seen(&bgring, cqe);
                            }
                        }
                        io_uring_queue_exit(&bgring);
                        free(bg_buf);
                        close(fd_bg);
                    });
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }

                std::vector<double> lat_ms;
                lat_ms.reserve(n_queries);
                for (int q = 0; q < n_queries; ++q) {
                    double t0 = now_ms();
                    for (int h = 0; h < hops; ++h) {
                        uint64_t off = (rng() % max_4k_page) * 4096ull;
                        auto* sqe = io_uring_get_sqe(&ring);
                        prep_rd(sqe, bounce_ptr, 4096, off);
                        io_uring_submit_and_wait(&ring, 1);
                        struct io_uring_cqe* cqe = nullptr;
                        io_uring_peek_cqe(&ring, &cqe);
                        io_uring_cqe_seen(&ring, cqe);
                    }
                    lat_ms.push_back(now_ms() - t0);
                }

                if (with_experts) {
                    stop_bg.store(true);
                    bg.join();
                }
                std::sort(lat_ms.begin(), lat_ms.end());
                double p50 = lat_ms[n_queries / 2];
                double p95 = lat_ms[(int)(n_queries * 0.95)];
                double p99 = lat_ms[std::min(n_queries - 1, (int)(n_queries * 0.99))];
                printf("  DiskANN 10-hop 4KiB proxy (%-24s): p50=%.2f ms | p95=%.2f ms | p99=%.2f ms\n",
                       with_experts ? "CONCURRENT QD=4 4.273MiB" : "IDLE NVMe", p50, p95, p99);
            };

            // Measure single 4.273 MiB expert cold read latency first
            std::vector<double> exp_ms;
            for (int i = 0; i < 64; ++i) {
                uint64_t off = (rng() % max_exp_off) * 4096ull;
                double t0 = now_ms();
                auto* sqe = io_uring_get_sqe(&ring);
                prep_rd(sqe, bounce_ptr, expert_sz, off);
                io_uring_submit_and_wait(&ring, 1);
                struct io_uring_cqe* cqe = nullptr;
                io_uring_peek_cqe(&ring, &cqe);
                io_uring_cqe_seen(&ring, cqe);
                exp_ms.push_back(now_ms() - t0);
            }
            std::sort(exp_ms.begin(), exp_ms.end());
            printf("  Single 4.273 MiB NVFP4 expert O_DIRECT read         : p50=%.2f ms | p95=%.2f ms | p99=%.2f ms\n",
                   exp_ms[32], exp_ms[60], exp_ms[63]);

            run_10hop(false);
            run_10hop(true);
        }

        vkDestroyFence(ctx.device, fences[0], nullptr);
        vkDestroyFence(ctx.device, fences[1], nullptr);
        io_uring_queue_exit(&ring);
        close(fd_r);
        unlink(tmp_path.c_str());
        free(bounce_ptr);
        destroy_buffer(ctx, stage_gtt);
        destroy_buffer(ctx, vram_arena);
    }

    vkDestroyPipeline(ctx.device, pipe_lora, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl_lora, nullptr);
    vkDestroyPipeline(ctx.device, pipe_qkv, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl_qkv, nullptr);
    vkDestroyPipeline(ctx.device, pipe_roof, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl_roof, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.cmd_pool, nullptr);
    vkDestroyDevice(ctx.device, ctx.device ? nullptr : nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    return 0;
}
