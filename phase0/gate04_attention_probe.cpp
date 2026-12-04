#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VK_CHECK(x) do { \
    VkResult err__ = (x); \
    if (err__ != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK failed at line %d: err=%d\n", __LINE__, (int)err__); \
        std::exit(1); \
    } \
} while (0)

static std::vector<uint32_t> read_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

static uint16_t f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (uint32_t(exp) << 10) | mant);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float v = ldexpf((float)mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &u, 4);
    return out;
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
    PFN_vkGetPipelineExecutablePropertiesKHR pfnGetExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pfnGetExecStats = nullptr;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfnGetExecIR = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR pfnGetCoopProps = nullptr;
};

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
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
    fprintf(stderr, "No memory type for req=0x%x!\n", req);
    std::exit(1);
}

static Buffer make_buf(const VkCtx& ctx, VkDeviceSize sz, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid = 0, bool map = false) {
    Buffer b{}; b.size = sz;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &b.buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(ctx.device, b.buf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem(ctx, mr.memoryTypeBits, req, avoid);
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, b.buf, b.mem, 0));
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
    ai.pApplicationName = "gate04_attention";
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

    printf("Device: %s | maxComputeSharedMemorySize=%u B (%.1f KiB) | timestampPeriod=%.2f ns\n",
           ctx.dev_props.deviceName,
           ctx.dev_props.limits.maxComputeSharedMemorySize,
           ctx.dev_props.limits.maxComputeSharedMemorySize / 1024.0,
           ctx.timestamp_period_ns);

    uint32_t qc = 0; vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qc);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qc, qfs.data());
    for (uint32_t i = 0; i < qc; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx.qfam = i; break; }
    }

    std::vector<const char*> exts = {
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    };

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    coop_feat.cooperativeMatrix = VK_TRUE;

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    exec_feat.pNext = &coop_feat;
    exec_feat.pipelineExecutableInfo = VK_TRUE;

    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.pNext = &exec_feat;
    v13.subgroupSizeControl = VK_TRUE;
    v13.computeFullSubgroups = VK_TRUE;

    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.pNext = &v13;
    v12.shaderFloat16 = VK_TRUE;
    v12.shaderInt8 = VK_TRUE;
    v12.storageBuffer8BitAccess = VK_TRUE;
    v12.vulkanMemoryModel = VK_TRUE;
    v12.vulkanMemoryModelDeviceScope = VK_TRUE;

    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    v11.pNext = &v12;
    v11.storageBuffer16BitAccess = VK_TRUE;
    v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &v11;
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

static VkPipeline make_pipe_wave32(const VkCtx& ctx, const std::string& spv, VkPipelineLayout pl) {
    auto code = read_spv(spv);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size() * 4; smci.pCode = code.data();
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smci, nullptr, &m));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    req_sg.requiredSubgroupSize = 32;

    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.pNext = &req_sg;
    pci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = m;
    pci.stage.pName = "main";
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
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, i};
        uint32_t sc = 0; VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &sc, nullptr));
        std::vector<VkPipelineExecutableStatisticKHR> stats(sc, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &sc, stats.data()));
        auto get_stat = [&](const char* k) -> uint64_t {
            for (auto& s : stats) if (strcmp(s.name, k) == 0) return s.value.u64;
            return 0;
        };
        printf("  Wave%u | VGPRs=%llu (Pre=%llu) SGPRs=%llu | Waves/SIMD=%llu | SpillV=%llu Scratch=%llu B | LDS=%llu B (%.1f KiB) | VALU=%llu VOPD=%llu VMEM=%llu SMEM=%llu\n",
               props[i].subgroupSize,
               (unsigned long long)get_stat("VGPRs"),
               (unsigned long long)get_stat("Pre-Sched VGPRs"),
               (unsigned long long)get_stat("SGPRs"),
               (unsigned long long)get_stat("Subgroups per SIMD"),
               (unsigned long long)get_stat("Spilled VGPRs"),
               (unsigned long long)get_stat("Scratch size"),
               (unsigned long long)get_stat("LDS size"),
               get_stat("LDS size") / 1024.0,
               (unsigned long long)get_stat("VALU"),
               (unsigned long long)get_stat("VOPD"),
               (unsigned long long)get_stat("VMEM"),
               (unsigned long long)get_stat("SMEM"));
        uint32_t ic = 0; VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, nullptr));
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(ic, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, irs.data()));
        for (auto& ir : irs) {
            if (ir.isText && ir.dataSize > 0 && strstr(ir.name, "Assembly") != nullptr) {
                std::string text(ir.dataSize, '\0');
                ir.pData = text.data();
                VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, irs.data()));
                while (!text.empty() && text.back() == '\0') text.pop_back();
                std::ofstream(dump) << text;
                auto cnt = [&](const char* sub) {
                    size_t c = 0, p = 0;
                    while ((p = text.find(sub, p)) != std::string::npos) { ++c; p += strlen(sub); }
                    return c;
                };
                printf("  ISA: wmma=%zu dot2_f16=%zu b128_ld=%zu bpermute=%zu readfirstlane=%zu readlane=%zu cndmask=%zu ds_ld=%zu ds_st=%zu s_clause=%zu\n",
                       cnt("v_wmma_f32_16x16x16_f16"), cnt("v_dot2_f32_f16"),
                       cnt("load_b128"), cnt("ds_bpermute"),
                       cnt("v_readfirstlane"), cnt("v_readlane"), cnt("v_cndmask"),
                       cnt("ds_load"), cnt("ds_store"), cnt("s_clause"));
                break;
            }
        }
    }
}

static void copy_h2d_off(const VkCtx& ctx, VkCommandBuffer cmd, VkFence fence,
                         Buffer& dst, VkDeviceSize dst_off, const void* src_data, size_t sz) {
    Buffer stg = make_buf(ctx, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                          0, true);
    memcpy(stg.mapped, src_data, sz);
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkBufferCopy c{0, dst_off, sz};
    vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &c);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkResetFences(ctx.device, 1, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX));
    free_buf(ctx, stg);
}

static void copy_d2h_off(const VkCtx& ctx, VkCommandBuffer cmd, VkFence fence,
                         const Buffer& src, VkDeviceSize src_off, void* dst_data, size_t sz) {
    Buffer stg = make_buf(ctx, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                          0, true);
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkBufferCopy c{src_off, 0, sz};
    vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &c);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkResetFences(ctx.device, 1, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX));
    memcpy(dst_data, stg.mapped, sz);
    free_buf(ctx, stg);
}

int main() {
    VkCtx ctx = init_vk();

    VkQueryPool qp = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 32, 0};
    VK_CHECK(vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp));

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ctx.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cbai, &cmd));

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &fence));

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    auto submit_wait = [&]() {
        VK_CHECK(vkResetFences(ctx.device, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX));
    };

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 16, 1, &dps};
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dpool));

    // =========================================================================
    // GATE 0.4A: flash_decode_splitk_tq3 (v1 baseline vs. v2 pair-packed)
    // =========================================================================
    printf("\n====================================================================\n");
    printf("GATE 0.4A: flash_decode_splitk_tq3 (S=64, seq_len=264,192, 8 visits)\n");
    printf("====================================================================\n");

    VkDescriptorSetLayoutBinding dec_b[7]{};
    for (uint32_t i = 0; i < 7; ++i)
        dec_b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dec_dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 7, dec_b};
    VkDescriptorSetLayout dec_dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dec_dslci, nullptr, &dec_dsl));

    struct DecPush { uint32_t seq_len, q_pos, num_splits; float inv_sqrt_d, alibi_slope; };
    VkPushConstantRange dec_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DecPush)};
    VkPipelineLayoutCreateInfo dec_plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dec_dsl, 1, &dec_pcr};
    VkPipelineLayout dec_pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &dec_plci, nullptr, &dec_pl));

    VkPipeline pipe_dec1 = make_pipe_wave32(ctx, "phase0/build/flash_decode_splitk_tq3.spv", dec_pl);
    inspect_isa(ctx, "flash_decode_splitk_tq3 (v1 bit-planed)", pipe_dec1, "phase0/build/flash_decode_splitk_tq3.isa.txt");

    VkPipeline pipe_dec2 = make_pipe_wave32(ctx, "phase0/build/flash_decode_splitk_tq3_v2.spv", dec_pl);
    inspect_isa(ctx, "flash_decode_splitk_tq3_v2 (K-tok + pair-LUT)", pipe_dec2, "phase0/build/flash_decode_splitk_tq3_v2.isa.txt");

    const uint32_t seq_len = 264192, num_splits = 64;
    const uint32_t total_pages = (seq_len + 63u) / 64u;
    const size_t q_sz       = 24ull * 128ull * 2ull;
    const size_t kv_code_sz = (size_t)total_pages * 8ull * 2ull * 96ull * 16ull;
    const size_t kv_norm_sz = (size_t)total_pages * 8ull * 64ull * 2ull;
    const size_t o_part_sz  = 24ull * num_splits * 128ull * 4ull;
    const size_t ml_part_sz = 24ull * num_splits * 8ull;

    Buffer q_buf = make_buf(ctx, q_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer k_code[2], v_code[2], k_norm[2], v_norm[2];
    for (int s = 0; s < 2; ++s) {
        k_code[s] = make_buf(ctx, kv_code_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        v_code[s] = make_buf(ctx, kv_code_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        k_norm[s] = make_buf(ctx, kv_norm_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        v_norm[s] = make_buf(ctx, kv_norm_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    Buffer o_part  = make_buf(ctx, o_part_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer ml_part = make_buf(ctx, ml_part_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // Fix: signed int(i % 7) - 3!
    std::vector<uint16_t> q_init(q_sz / 2);
    for (size_t i = 0; i < q_init.size(); ++i) q_init[i] = f32_to_f16(0.15f * float(int(i % 7) - 3));
    copy_h2d_off(ctx, cmd, fence, q_buf, 0, q_init.data(), q_sz);

    uint32_t norm_pair = (uint32_t(f32_to_f16(1.13f)) << 16) | uint32_t(f32_to_f16(1.13f));
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    for (int s = 0; s < 2; ++s) {
        vkCmdFillBuffer(cmd, k_code[s].buf, 0, kv_code_sz, 0x5A3C96A5u ^ (s * 0x11111111u));
        vkCmdFillBuffer(cmd, v_code[s].buf, 0, kv_code_sz, 0xA5C3695Au ^ (s * 0x22222222u));
        vkCmdFillBuffer(cmd, k_norm[s].buf, 0, kv_norm_sz, norm_pair);
        vkCmdFillBuffer(cmd, v_norm[s].buf, 0, kv_norm_sz, norm_pair);
    }
    VK_CHECK(vkEndCommandBuffer(cmd));
    submit_wait();

    VkDescriptorSet dec_ds[2]{};
    VkDescriptorSetLayout dsls[2] = {dec_dsl, dec_dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 2, dsls};
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dsai, dec_ds));
    for (int s = 0; s < 2; ++s) {
        VkDescriptorBufferInfo bis[7] = {
            {q_buf.buf, 0, q_sz}, {k_code[s].buf, 0, kv_code_sz}, {v_code[s].buf, 0, kv_code_sz},
            {k_norm[s].buf, 0, kv_norm_sz}, {v_norm[s].buf, 0, kv_norm_sz},
            {o_part.buf, 0, o_part_sz}, {ml_part.buf, 0, ml_part_sz}
        };
        VkWriteDescriptorSet w[7]{};
        for (uint32_t i = 0; i < 7; ++i)
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dec_ds[s], i, 0, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bis[i], nullptr};
        vkUpdateDescriptorSets(ctx.device, 7, w, 0, nullptr);
    }

    DecPush dpc{seq_len, seq_len - 1, num_splits, 1.0f / std::sqrt(128.0f), 0.0001f};
    const double bytes_8_visits = 8.0 * double(2 * kv_code_sz + 2 * kv_norm_sz);

    auto bench_dec = [&](const char* label, VkPipeline pipe) {
        std::vector<double> ms_8v;
        for (int it = 0; it < 6; ++it) {
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdPushConstants(cmd, dec_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DecPush), &dpc);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            for (int v = 0; v < 8; ++v) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dec_pl, 0, 1, &dec_ds[v & 1], 0, nullptr);
                vkCmdDispatch(cmd, num_splits, 8, 1);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            submit_wait();
            uint64_t ts[2]{};
            VK_CHECK(vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            double dt_ms = double(ts[1] - ts[0]) * ctx.timestamp_period_ns * 1e-6;
            if (it > 0) ms_8v.push_back(dt_ms);
        }
        std::sort(ms_8v.begin(), ms_8v.end());
        double med = ms_8v[ms_8v.size() / 2];
        double gbs = (bytes_8_visits / 1e9) / (med * 1e-3);

        std::vector<float> o_chk(o_part_sz / 4), ml_chk(ml_part_sz / 4);
        copy_d2h_off(ctx, cmd, fence, o_part, 0, o_chk.data(), o_part_sz);
        copy_d2h_off(ctx, cmd, fence, ml_part, 0, ml_chk.data(), ml_part_sz);
        size_t bad = 0; double sum_abs = 0.0;
        for (float x : o_chk) { if (!std::isfinite(x)) ++bad; sum_abs += std::fabs(x); }
        for (float x : ml_chk) { if (!std::isfinite(x)) ++bad; }
        printf("  %-34s | 8v=%.3f ms (%.3f ms/v) | %.2f GB/s (%.1f%% of 252) | NaN=%zu mean|O|=%.4f ML0=(%.3f,%.3f)\n",
               label, med, med / 8.0, gbs, gbs / 252.0 * 100.0, bad, sum_abs / o_chk.size(), ml_chk[0], ml_chk[1]);
    };

    bench_dec("v1 (bit-planed)", pipe_dec1);
    bench_dec("v2 (K-tok + pair-LUT)", pipe_dec2);

    free_buf(ctx, q_buf); free_buf(ctx, o_part); free_buf(ctx, ml_part);
    for (int s = 0; s < 2; ++s) {
        free_buf(ctx, k_code[s]); free_buf(ctx, v_code[s]);
        free_buf(ctx, k_norm[s]); free_buf(ctx, v_norm[s]);
    }
    vkDestroyPipeline(ctx.device, pipe_dec1, nullptr);
    vkDestroyPipeline(ctx.device, pipe_dec2, nullptr);
    vkDestroyPipelineLayout(ctx.device, dec_pl, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dec_dsl, nullptr);

    // =========================================================================
    // GATE 0.4B: Bc=32 Prefill FA-2 (v1 baseline, ml_lds, 64x32 inreg, 128x32 inreg)
    // =========================================================================
    printf("\n====================================================================\n");
    printf("GATE 0.4B: Bc=32 Prefill FA-2 A/B (Q_sub=256, kv_len=16,384, 24 heads)\n");
    printf("====================================================================\n");
    printf("  [NOTE] v1 prefill_fa2_128x32.spv skipped (66.5 KiB LDS > 64.0 KiB max -> RADV ACO SIGFPE)\n");

    VkDescriptorSetLayoutBinding pf_b[4]{};
    for (uint32_t i = 0; i < 4; ++i)
        pf_b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo pf_dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, pf_b};
    VkDescriptorSetLayout pf_dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &pf_dslci, nullptr, &pf_dsl));

    struct PfPush { uint32_t q_sub_offset, q_len, kv_len; float inv_sqrt_d, alibi_slope; };
    VkPushConstantRange pf_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PfPush)};
    VkPipelineLayoutCreateInfo pf_plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &pf_dsl, 1, &pf_pcr};
    VkPipelineLayout pf_pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pf_plci, nullptr, &pf_pl));

    VkPipeline pipe_64_v1    = make_pipe_wave32(ctx, "phase0/build/prefill_fa2_64x32.spv", pf_pl);
    inspect_isa(ctx, "prefill_fa2_64x32 (v1 portable)", pipe_64_v1, "phase0/build/prefill_fa2_64x32.isa.txt");

    VkPipeline pipe_64_ml    = make_pipe_wave32(ctx, "phase0/build/prefill_fa2_64x32_mllds.spv", pf_pl);
    inspect_isa(ctx, "prefill_fa2_64x32_mllds (portable s_lds + ml_lds + vec128)", pipe_64_ml, "phase0/build/prefill_fa2_64x32_mllds.isa.txt");

    VkPipeline pipe_64_inreg = make_pipe_wave32(ctx, "phase0/build/prefill_fa2_64x32_inreg.spv", pf_pl);
    inspect_isa(ctx, "prefill_fa2_64x32_inreg (L0-Q, in-reg softmax + O-rescale)", pipe_64_inreg, "phase0/build/prefill_fa2_64x32_inreg.isa.txt");

    VkPipeline pipe_128_inreg = make_pipe_wave32(ctx, "phase0/build/prefill_fa2_128x32_inreg.spv", pf_pl);
    inspect_isa(ctx, "prefill_fa2_128x32_inreg (LDS-Q, in-reg softmax + O-rescale)", pipe_128_inreg, "phase0/build/prefill_fa2_128x32_inreg.isa.txt");

    // 1) First run a strict non-uniform numerical parity check at small size (q_len=256, kv_len=256, varying Q/K/V!)
    {
        const uint32_t pq = 256, pkv = 256;
        const size_t pq_sz = 24ull * pq * 128ull * 2ull;
        const size_t pkv_sz = 8ull * pkv * 128ull * 2ull;
        Buffer bq = make_buf(ctx, pq_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer bk = make_buf(ctx, pkv_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer bv = make_buf(ctx, pkv_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer bo[4];
        for (int i = 0; i < 4; ++i)
            bo[i] = make_buf(ctx, pq_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        std::vector<uint16_t> hq(pq_sz / 2), hk(pkv_sz / 2), hv(pkv_sz / 2);
        auto rng = [](uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return float(int(x & 255) - 128) / 512.0f; };
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_f16(rng((uint32_t)i + 1u));
        for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_f16(rng((uint32_t)i + 99991u));
        for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_f16(rng((uint32_t)i + 555551u));
        copy_h2d_off(ctx, cmd, fence, bq, 0, hq.data(), pq_sz);
        copy_h2d_off(ctx, cmd, fence, bk, 0, hk.data(), pkv_sz);
        copy_h2d_off(ctx, cmd, fence, bv, 0, hv.data(), pkv_sz);

        VkDescriptorSet pds[4]{};
        VkDescriptorSetLayout dsl4[4] = {pf_dsl, pf_dsl, pf_dsl, pf_dsl};
        VkDescriptorSetAllocateInfo pdsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 4, dsl4};
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &pdsai, pds));
        for (int s = 0; s < 4; ++s) {
            VkDescriptorBufferInfo bis[4] = {{bq.buf, 0, pq_sz}, {bk.buf, 0, pkv_sz}, {bv.buf, 0, pkv_sz}, {bo[s].buf, 0, pq_sz}};
            VkWriteDescriptorSet w[4]{};
            for (uint32_t i = 0; i < 4; ++i)
                w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pds[s], i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bis[i], nullptr};
            vkUpdateDescriptorSets(ctx.device, 4, w, 0, nullptr);
        }
        PfPush pp{0, pq, pkv, 1.0f / std::sqrt(128.0f), 0.01f};
        VkPipeline pipes[4] = {pipe_64_v1, pipe_64_ml, pipe_64_inreg, pipe_128_inreg};
        uint32_t brs[4] = {64, 64, 64, 128};
        for (int s = 0; s < 4; ++s) {
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[s]);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pf_pl, 0, 1, &pds[s], 0, nullptr);
            vkCmdPushConstants(cmd, pf_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PfPush), &pp);
            vkCmdDispatch(cmd, pq / brs[s], 24, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            submit_wait();
        }
        std::vector<uint16_t> ho[4];
        for (int s = 0; s < 4; ++s) {
            ho[s].resize(pq_sz / 2);
            copy_d2h_off(ctx, cmd, fence, bo[s], 0, ho[s].data(), pq_sz);
        }
        const char* names[4] = {"v1_64", "mllds_64", "inreg_64", "inreg_128"};
        printf("\n  Non-Uniform Random Parity Audit (256x256x128, 24 heads, causal+bias vs. v1_64):\n");
        for (int s = 1; s < 4; ++s) {
            float maxd = 0.0f; size_t nans = 0;
            for (size_t i = 0; i < ho[0].size(); ++i) {
                float a = f16_to_f32(ho[0][i]), b = f16_to_f32(ho[s][i]);
                if (!std::isfinite(b)) ++nans;
                maxd = std::max(maxd, std::fabs(a - b));
            }
            printf("    %-10s vs v1_64: max_abs_diff = %.6f | NaN/INF = %zu (%s)\n",
                   names[s], maxd, nans, (nans == 0 && maxd <= 0.002f) ? "EXACT PASS" : "MISMATCH");
        }
        free_buf(ctx, bq); free_buf(ctx, bk); free_buf(ctx, bv);
        for (int s = 0; s < 4; ++s) free_buf(ctx, bo[s]);
    }

    // 2) Full Q_sub=256, kv_len=16,384 worst-case tail benchmark
    const uint32_t q_len = 16384, kv_len = 16384, q_sub = 256, q_sub_off = 16128;
    const size_t pf_q_sz  = 24ull * q_len * 128ull * 2ull;
    const size_t pf_kv_sz =  8ull * kv_len * 128ull * 2ull;
    Buffer pf_q = make_buf(ctx, pf_q_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer pf_k = make_buf(ctx, pf_kv_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer pf_v = make_buf(ctx, pf_kv_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer pf_o = make_buf(ctx, pf_q_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    uint32_t pat_q = (uint32_t(f32_to_f16(0.12f)) << 16) | uint32_t(f32_to_f16(-0.08f));
    uint32_t pat_k = (uint32_t(f32_to_f16(0.09f)) << 16) | uint32_t(f32_to_f16(0.11f));
    uint32_t pat_v = (uint32_t(f32_to_f16(0.25f)) << 16) | uint32_t(f32_to_f16(-0.15f));
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdFillBuffer(cmd, pf_q.buf, 0, pf_q_sz, pat_q);
    vkCmdFillBuffer(cmd, pf_k.buf, 0, pf_kv_sz, pat_k);
    vkCmdFillBuffer(cmd, pf_v.buf, 0, pf_kv_sz, pat_v);
    VK_CHECK(vkEndCommandBuffer(cmd));
    submit_wait();

    VkDescriptorSet pf_ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo pf_dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &pf_dsl};
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &pf_dsai, &pf_ds));
    VkDescriptorBufferInfo bis[4] = {{pf_q.buf, 0, pf_q_sz}, {pf_k.buf, 0, pf_kv_sz}, {pf_v.buf, 0, pf_kv_sz}, {pf_o.buf, 0, pf_q_sz}};
    VkWriteDescriptorSet w[4]{};
    for (uint32_t i = 0; i < 4; ++i)
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pf_ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bis[i], nullptr};
    vkUpdateDescriptorSets(ctx.device, 4, w, 0, nullptr);

    PfPush ppc{q_sub_off, q_len, kv_len, 1.0f / std::sqrt(128.0f), 0.0001f};
    const double flops_full   = 4.0 * 24.0 * double(q_sub) * double(kv_len) * 128.0;
    const double flops_causal = 4.0 * 24.0 * double(q_sub) * (double(q_sub_off) + 0.5 * double(q_sub) + 0.5) * 128.0;

    printf("\n  Benchmark (Q_sub=%u, kv_len=%u, q_sub_off=%u, 24 Q heads, %.2f GFLOPs):\n",
           q_sub, kv_len, q_sub_off, flops_full / 1e9);
    auto bench_pf = [&](const char* label, VkPipeline pipe, uint32_t br) {
        uint32_t gx = q_sub / br;
        std::vector<double> times;
        for (int it = 0; it < 9; ++it) {
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pf_pl, 0, 1, &pf_ds, 0, nullptr);
            vkCmdPushConstants(cmd, pf_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PfPush), &ppc);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            vkCmdDispatch(cmd, gx, 24, 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            submit_wait();
            uint64_t ts[2]{};
            VK_CHECK(vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            double dt_ms = double(ts[1] - ts[0]) * ctx.timestamp_period_ns * 1e-6;
            if (it >= 2) times.push_back(dt_ms);
        }
        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];
        printf("    %-32s (%ux24 WGs) | %.3f ms/sub | %.2f TFLOPS (causal %.2f) | WL<=28ms: %s\n",
               label, gx, med,
               (flops_full / 1e12) / (med * 1e-3),
               (flops_causal / 1e12) / (med * 1e-3),
               med <= 28.0 ? "PASS" : "FAIL");
        return med;
    };

    double t_v1    = bench_pf("v1 64x32 (portable, scalar KV)", pipe_64_v1, 64);
    double t_ml    = bench_pf("v2 64x32_mllds (portable s_lds)", pipe_64_ml, 64);
    double t_in64  = bench_pf("v2 64x32_inreg (L0-Q, in-reg)", pipe_64_inreg, 64);
    double t_in128 = bench_pf("v2 128x32_inreg (LDS-Q, in-reg)", pipe_128_inreg, 128);
    printf("  -> s_lds O-rescale overhead (64x32_mllds vs 64x32_inreg): %.3f ms vs %.3f ms = +%.1f%% slower (%.2fx speedup!)\n",
           t_ml, t_in64, (t_ml - t_in64) / t_in64 * 100.0, t_ml / t_in64);
    printf("  -> Total v1 -> best v2 speedup: %.3f ms -> %.3f ms = %.2fx!\n",
           t_v1, std::min(t_in64, t_in128), t_v1 / std::min(t_in64, t_in128));

    free_buf(ctx, pf_q); free_buf(ctx, pf_k); free_buf(ctx, pf_v); free_buf(ctx, pf_o);
    vkDestroyPipeline(ctx.device, pipe_64_v1, nullptr);
    vkDestroyPipeline(ctx.device, pipe_64_ml, nullptr);
    vkDestroyPipeline(ctx.device, pipe_64_inreg, nullptr);
    vkDestroyPipeline(ctx.device, pipe_128_inreg, nullptr);
    vkDestroyPipelineLayout(ctx.device, pf_pl, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, pf_dsl, nullptr);
    vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
    vkDestroyQueryPool(ctx.device, qp, nullptr);
    vkDestroyFence(ctx.device, fence, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    return 0;
}
