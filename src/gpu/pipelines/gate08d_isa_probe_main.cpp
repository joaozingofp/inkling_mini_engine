// Gate 0.8D-GPU: Live RX 7600 (gfx1102) Mesa RADV ACO ISA, Roofline & Parity Probe
// Build: g++ -O3 -std=c++20 -Wall -Wextra -Werror -Wno-missing-field-initializers -march=znver3 -mavx2 -mfma -mf16c -msse4.2 src/gpu/pipelines/gate08d_isa_probe_main.cpp -lvulkan -o gate08d_isa_probe
// Run:   ./gate08d_isa_probe --spv-dir <dir> --isa-dir <dir>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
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
    if (!f) { fprintf(stderr, "Failed to open SPIR-V: %s\n", path.c_str()); std::exit(1); }
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rng_f32(uint64_t& s, float lo = -0.5f, float hi = 0.5f) {
    double u = static_cast<double>(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

static uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else { float v = std::ldexp(static_cast<float>(mant), -24); return sign ? -v : v; }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

static float decode_e4m3fn(uint8_t b, bool is_signed) {
    uint8_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    uint32_t e = (mag >> 3) & 0xFu;
    uint32_t m = mag & 0x7u;
    float v = (e == 0u) ? (static_cast<float>(m) * std::ldexp(1.0f, -9))
                        : ((1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, static_cast<int>(e) - 7));
    return (is_signed && (b & 0x80u)) ? -v : v;
}

static float decode_e2m1(uint8_t n) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = LUT[n & 7u];
    return (n & 8u) ? -v : v;
}

struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceProperties dev_props{};
    float timestamp_period_ns = 1.0f;
    PFN_vkGetPipelineExecutablePropertiesKHR pfnGetExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pfnGetExecStats = nullptr;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfnGetExecIR = nullptr;
};

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    uint64_t bda = 0;
};

static uint32_t find_mem(const VkCtx& ctx, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (ctx.mem_props.memoryTypes[i].propertyFlags & req) == req) return i;
    fprintf(stderr, "No memory type matching req=0x%x\n", req);
    std::exit(1);
}

static Buffer make_buf(const VkCtx& ctx, VkDeviceSize sz, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags req, bool map = false) {
    Buffer b{};
    b.size = sz;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage,
                           VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &b.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(ctx.device, b.buf, &mr);
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                  (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
                                      ? VkMemoryAllocateFlags(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
                                      : VkMemoryAllocateFlags(0), 0};
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size,
                             find_mem(ctx, mr.memoryTypeBits, req)};
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, b.buf, b.mem, 0));
    if (map) VK_CHECK(vkMapMemory(ctx.device, b.mem, 0, sz, 0, &b.mapped));
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b.buf};
        b.bda = vkGetBufferDeviceAddress(ctx.device, &bdai);
    }
    return b;
}

static void free_buf(const VkCtx& ctx, Buffer& b) {
    if (b.mapped) vkUnmapMemory(ctx.device, b.mem);
    if (b.buf) vkDestroyBuffer(ctx.device, b.buf, nullptr);
    if (b.mem) vkFreeMemory(ctx.device, b.mem, nullptr);
    b = {};
}

static void copy_h2d(const VkCtx& ctx, Buffer& dst, const void* src, size_t sz, VkDeviceSize dst_off = 0) {
    Buffer stg = make_buf(ctx, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
    std::memcpy(stg.mapped, src, sz);
    VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &bi));
    VkBufferCopy c{0, dst_off, sz};
    vkCmdCopyBuffer(ctx.cmd, stg.buf, dst.buf, 1, &c);
    VK_CHECK(vkEndCommandBuffer(ctx.cmd));
    VK_CHECK(vkResetFences(ctx.device, 1, &ctx.fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &ctx.cmd, 0, nullptr};
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, ctx.fence));
    VK_CHECK(vkWaitForFences(ctx.device, 1, &ctx.fence, VK_TRUE, UINT64_MAX));
    free_buf(ctx, stg);
}

static void copy_d2h(const VkCtx& ctx, void* dst, const Buffer& src, size_t sz, VkDeviceSize src_off = 0) {
    Buffer stg = make_buf(ctx, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
    VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &bi));
    VkBufferCopy c{src_off, 0, sz};
    vkCmdCopyBuffer(ctx.cmd, src.buf, stg.buf, 1, &c);
    VK_CHECK(vkEndCommandBuffer(ctx.cmd));
    VK_CHECK(vkResetFences(ctx.device, 1, &ctx.fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &ctx.cmd, 0, nullptr};
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, ctx.fence));
    VK_CHECK(vkWaitForFences(ctx.device, 1, &ctx.fence, VK_TRUE, UINT64_MAX));
    std::memcpy(dst, stg.mapped, sz);
    free_buf(ctx, stg);
}

static VkCtx init_vk() {
    VkCtx ctx{};
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "gate08d_isa_probe", 1,
                         nullptr, 0, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VK_CHECK(vkCreateInstance(&ici, nullptr, &ctx.instance));
    uint32_t dc = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(ctx.instance, &dc, nullptr));
    if (dc == 0) { fprintf(stderr, "ERROR: 0 Vulkan physical devices found!\n"); std::exit(2); }
    std::vector<VkPhysicalDevice> devs(dc);
    VK_CHECK(vkEnumeratePhysicalDevices(ctx.instance, &dc, devs.data()));
    ctx.phys = devs[0];
    vkGetPhysicalDeviceProperties(ctx.phys, &ctx.dev_props);
    vkGetPhysicalDeviceMemoryProperties(ctx.phys, &ctx.mem_props);
    ctx.timestamp_period_ns = ctx.dev_props.limits.timestampPeriod;

    VkPhysicalDeviceFloatControlsProperties fcp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &fcp};
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    printf("Device: %s (API %u.%u.%u, DenormPreserveF16=%u, maxSharedMem=%u B)\n",
           ctx.dev_props.deviceName,
           VK_API_VERSION_MAJOR(ctx.dev_props.apiVersion),
           VK_API_VERSION_MINOR(ctx.dev_props.apiVersion),
           VK_API_VERSION_PATCH(ctx.dev_props.apiVersion),
           (unsigned)fcp.shaderDenormPreserveFloat16,
           ctx.dev_props.limits.maxComputeSharedMemorySize);

    uint32_t qc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qc);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qc, qfs.data());
    for (uint32_t i = 0; i < qc; ++i)
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx.qfam = i; break; }

    std::vector<const char*> exts = {
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    coop.cooperativeMatrix = VK_TRUE;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, &coop, VK_TRUE};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &exec};
    v13.subgroupSizeControl = VK_TRUE;
    v13.computeFullSubgroups = VK_TRUE;
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    v12.shaderFloat16 = VK_TRUE;
    v12.shaderInt8 = VK_TRUE;
    v12.storageBuffer8BitAccess = VK_TRUE;
    v12.bufferDeviceAddress = VK_TRUE;
    v12.vulkanMemoryModel = VK_TRUE;
    v12.vulkanMemoryModelDeviceScope = VK_TRUE;
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    v11.storageBuffer16BitAccess = VK_TRUE;
    v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    f2.features.shaderInt16 = VK_TRUE;
    f2.features.shaderInt64 = VK_TRUE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, ctx.qfam, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr,
                           static_cast<uint32_t>(exts.size()), exts.data(), nullptr};
    VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &ctx.device));
    vkGetDeviceQueue(ctx.device, ctx.qfam, 0, &ctx.queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, ctx.qfam};
    VK_CHECK(vkCreateCommandPool(ctx.device, &cpci, nullptr, &ctx.pool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ctx.pool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cbai, &ctx.cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &ctx.fence));
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                               VK_QUERY_TYPE_TIMESTAMP, 4, 0};
    VK_CHECK(vkCreateQueryPool(ctx.device, &qpci, nullptr, &ctx.qpool));

    ctx.pfnGetExecProps = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(ctx.device, "vkGetPipelineExecutablePropertiesKHR"));
    ctx.pfnGetExecStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(ctx.device, "vkGetPipelineExecutableStatisticsKHR"));
    ctx.pfnGetExecIR = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
        vkGetDeviceProcAddr(ctx.device, "vkGetPipelineExecutableInternalRepresentationsKHR"));
    return ctx;
}

static VkPipelineLayout make_bda_layout(const VkCtx& ctx, uint32_t pc_bytes) {
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                    0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pl));
    return pl;
}

static VkPipeline make_pipe_wave32(const VkCtx& ctx, const std::string& spv, VkPipelineLayout pl,
                                   const VkSpecializationInfo* spec = nullptr) {
    auto code = read_spv(spv);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  code.size() * 4, code.data()};
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smci, nullptr, &m));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &req_sg,
                 VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                 VK_SHADER_STAGE_COMPUTE_BIT, m, "main", spec};
    pci.layout = pl;
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    vkDestroyShaderModule(ctx.device, m, nullptr);
    return p;
}

struct IsaGateSpec {
    uint64_t max_vgpr = 64;
    uint64_t max_sgpr = 64;
    uint64_t max_lds = 0;
    uint64_t min_waves = 16;
    size_t max_readfirstlane = 0;
    size_t min_load_b128 = 0;
    size_t min_store_b128 = 0;
    size_t min_fma_f32 = 0;
    size_t min_pk_fma_f16 = 0;
    size_t min_s_clause = 0;
    size_t min_wmma = 0;
    size_t min_ds_load_b64 = 0;
    size_t min_mul_f32 = 0;
    bool forbid_global_atomic = false;
    bool forbid_ds_load_u16 = false;
};

static bool audit_isa(const VkCtx& ctx, const std::string& name, VkPipeline pipe,
                      const std::string& dump_path, const IsaGateSpec& g, bool enforce = true) {
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
    uint32_t ec = 0;
    VK_CHECK(ctx.pfnGetExecProps(ctx.device, &pi, &ec, nullptr));
    std::vector<VkPipelineExecutablePropertiesKHR> props(ec, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    VK_CHECK(ctx.pfnGetExecProps(ctx.device, &pi, &ec, props.data()));

    bool pass = true;
    for (uint32_t i = 0; i < ec; ++i) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, i};
        uint32_t sc = 0;
        VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &sc, nullptr));
        std::vector<VkPipelineExecutableStatisticKHR> stats(sc, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        VK_CHECK(ctx.pfnGetExecStats(ctx.device, &ei, &sc, stats.data()));
        auto gs = [&](const char* k) -> uint64_t {
            for (const auto& s : stats) if (std::strcmp(s.name, k) == 0) return s.value.u64;
            return 0;
        };

        uint64_t sg_sz   = props[i].subgroupSize;
        uint64_t vgprs   = gs("VGPRs");
        uint64_t pre_v   = gs("Pre-Sched VGPRs");
        uint64_t sgprs   = gs("SGPRs");
        uint64_t pre_s   = gs("Pre-Sched SGPRs");
        uint64_t waves   = gs("Subgroups per SIMD");
        uint64_t spill_v = gs("Spilled VGPRs");
        uint64_t spill_s = gs("Spilled SGPRs");
        uint64_t scratch = gs("Scratch size");
        uint64_t lds     = gs("LDS size");
        uint64_t valu    = gs("VALU");
        uint64_t vopd    = gs("VOPD");
        uint64_t vmem    = gs("VMEM");
        uint64_t smem    = gs("SMEM");

        uint32_t ic = 0;
        VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, nullptr));
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(
            ic, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, irs.data()));
        std::string asm_txt;
        for (auto& ir : irs) {
            if (ir.isText && ir.dataSize > 0 && std::strstr(ir.name, "Assembly") != nullptr) {
                asm_txt.assign(ir.dataSize, '\0');
                ir.pData = asm_txt.data();
                VK_CHECK(ctx.pfnGetExecIR(ctx.device, &ei, &ic, irs.data()));
                while (!asm_txt.empty() && asm_txt.back() == '\0') asm_txt.pop_back();
                std::ofstream(dump_path) << asm_txt;
                break;
            }
        }
        auto cnt = [&](const char* sub) {
            size_t c = 0, p = 0;
            while ((p = asm_txt.find(sub, p)) != std::string::npos) { ++c; p += std::strlen(sub); }
            return c;
        };

        size_t n_wmma   = cnt("v_wmma_f32_16x16x16_f16");
        size_t n_pkfma  = cnt("v_pk_fma_f16") + cnt("v_pk_fmac_f16");
        size_t n_fma32  = cnt("v_fma_f32") + cnt("v_fmac_f32") + cnt("v_dual_fmac_f32") +
                          cnt("v_dual_fmaak_f32") + cnt("v_fma_mix_f32");
        size_t n_mul32  = cnt("v_mul_f32") + cnt("v_dual_mul_f32");
        size_t n_ld128  = cnt("global_load_b128") + cnt("buffer_load_b128");
        size_t n_st128  = cnt("global_store_b128") + cnt("buffer_store_b128");
        size_t n_clause = cnt("s_clause");
        size_t n_rfl    = cnt("v_readfirstlane");
        size_t n_cyc    = cnt("HW_REG_SHADER_CYCLES");
        size_t n_gatom  = cnt("global_atomic");
        size_t n_ds64   = cnt("ds_load_b64");
        size_t n_dsu16  = cnt("ds_load_u16");

        // On gfx1102, RADV always allocates the fixed 108-SGPR file; Pre-Sched SGPRs is live SGPR pressure.
        uint64_t live_sgpr = (pre_s > 0) ? pre_s : sgprs;
        if (enforce) {
            if (sg_sz != 32) pass = false;
            if (spill_v != 0 || spill_s != 0 || scratch != 0) pass = false;
            if (n_cyc != 0) pass = false;
            if (vgprs > g.max_vgpr || live_sgpr > g.max_sgpr || lds > g.max_lds || waves < g.min_waves) pass = false;
            if (n_rfl > g.max_readfirstlane) pass = false;
            if (n_ld128 < g.min_load_b128 || n_st128 < g.min_store_b128) pass = false;
            if (n_fma32 < g.min_fma_f32 || n_pkfma < g.min_pk_fma_f16) pass = false;
            if (n_clause < g.min_s_clause || n_wmma < g.min_wmma) pass = false;
            if (n_ds64 < g.min_ds_load_b64 || n_mul32 < g.min_mul_f32) pass = false;
            if (g.forbid_global_atomic && n_gatom != 0) pass = false;
            if (g.forbid_ds_load_u16 && n_dsu16 != 0) pass = false;
        }

        printf("[ISA %s] %-32s | Wave%llu VGPR=%llu(Pre=%llu) SGPR=%llu(Pre=%llu) Waves=%llu SpillV=%llu SpillS=%llu Scratch=%lluB LDS=%lluB(%.1fK) | VALU=%llu VOPD=%llu VMEM=%llu SMEM=%llu | ld128=%zu st128=%zu fma32=%zu pkfma16=%zu mul32=%zu wmma=%zu ds64=%zu dsu16=%zu clause=%zu rfl=%zu gatom=%zu cyc=%zu\n",
               enforce ? (pass ? "PASS" : "FAIL") : "INFO", name.c_str(),
               (unsigned long long)sg_sz, (unsigned long long)vgprs, (unsigned long long)pre_v,
               (unsigned long long)sgprs, (unsigned long long)pre_s, (unsigned long long)waves,
               (unsigned long long)spill_v, (unsigned long long)spill_s, (unsigned long long)scratch,
               (unsigned long long)lds, static_cast<double>(lds) / 1024.0,
               (unsigned long long)valu, (unsigned long long)vopd, (unsigned long long)vmem, (unsigned long long)smem,
               n_ld128, n_st128, n_fma32, n_pkfma, n_mul32, n_wmma, n_ds64, n_dsu16, n_clause, n_rfl, n_gatom, n_cyc);
    }
    return pass;
}

template <typename RecordFn>
static double time_gpu_ms(const VkCtx& ctx, RecordFn&& rec) {
    VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &bi));
    vkCmdResetQueryPool(ctx.cmd, ctx.qpool, 0, 2);
    vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx.qpool, 0);
    rec(ctx.cmd);
    vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx.qpool, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cmd));
    VK_CHECK(vkResetFences(ctx.device, 1, &ctx.fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &ctx.cmd, 0, nullptr};
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, ctx.fence));
    VK_CHECK(vkWaitForFences(ctx.device, 1, &ctx.fence, VK_TRUE, UINT64_MAX));
    uint64_t ts[2] = {0, 0};
    VK_CHECK(vkGetQueryPoolResults(ctx.device, ctx.qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx.timestamp_period_ns) * 1e-6;
}

static void mem_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

// ============================================================================
// GATE 1: Gated DeltaNet FP32 Decode (30L = 60 MiB) + 0-ULP Rollback Commit
// ============================================================================
struct GdnDecodePC {
    uint64_t s_in_addr, s_out_addr, q_addr, k_addr, v_addr, alpha_addr, beta_addr, o_out_addr;
    uint32_t active_m, layer_stride_m, pad0, pad1;
};
struct GdnRollbackPC {
    uint64_t s_commit_addr, s_work_addr, k_replay_addr, v_replay_addr, a_replay_addr, b_replay_addr;
    uint32_t commit_count, replay_stride_m;
};

static bool run_gate1_deltanet(const VkCtx& ctx, const std::string& spv_dir, const std::string& isa_dir) {
    printf("\n==================== GATE 0.8D-1: Gated DeltaNet FP32 + 0-ULP Rollback ====================\n");
    VkPipelineLayout pl_dec = make_bda_layout(ctx, sizeof(GdnDecodePC));
    VkPipelineLayout pl_rb  = make_bda_layout(ctx, sizeof(GdnRollbackPC));
    VkPipeline p_dec = make_pipe_wave32(ctx, spv_dir + "/gated_deltanet_decode.spv", pl_dec);
    VkPipeline p_rb  = make_pipe_wave32(ctx, spv_dir + "/gated_deltanet_rollback_commit.spv", pl_rb);

    IsaGateSpec g_dec{};
    g_dec.max_vgpr = 64; g_dec.max_sgpr = 64; g_dec.max_lds = 0; g_dec.min_waves = 16;
    g_dec.min_load_b128 = 4; g_dec.min_store_b128 = 4; g_dec.min_fma_f32 = 32; g_dec.min_s_clause = 2;
    g_dec.forbid_global_atomic = true;
    IsaGateSpec g_rb = g_dec;
    g_rb.min_fma_f32 = 28; // 28 fmac/dual_fmac + 4 initial mul = 32 exact mul-add ops (no q dot in rollback)
    bool ok = true;
    ok &= audit_isa(ctx, "gated_deltanet_decode", p_dec, isa_dir + "/gated_deltanet_decode.isa.txt", g_dec);
    ok &= audit_isa(ctx, "gated_deltanet_rollback_commit", p_rb, isa_dir + "/gated_deltanet_rollback_commit.isa.txt", g_rb);

    // 30 layers x 32 heads x 128 x 128 FP32 = 60.000 MiB (double-buffered = 120 MiB > 32 MiB IC)
    constexpr uint32_t L = 30, VH = 32, KH = 16, D = 128, M_MAX = 4;
    const size_t state_floats = size_t(L) * VH * D * D;
    const size_t state_bytes  = state_floats * sizeof(float); // 62,914,560 B = 60 MiB
    const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    Buffer s_commit = make_buf(ctx, state_bytes, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer s_work   = make_buf(ctx, state_bytes, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer q_buf    = make_buf(ctx, size_t(L) * M_MAX * KH * D * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer k_buf    = make_buf(ctx, size_t(L) * M_MAX * KH * D * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer v_buf    = make_buf(ctx, size_t(L) * M_MAX * VH * D * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer a_buf    = make_buf(ctx, size_t(L) * M_MAX * VH * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer b_buf    = make_buf(ctx, size_t(L) * M_MAX * VH * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer o_buf    = make_buf(ctx, size_t(L) * M_MAX * VH * D * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // Seed inputs for 1-layer parity + 30-layer roofline
    uint64_t seed = 0x44454C5441ULL;
    const size_t l0_state_f = size_t(VH) * D * D;
    std::vector<float> h_s0(l0_state_f), h_q(M_MAX * KH * D), h_k(M_MAX * KH * D),
                       h_v(M_MAX * VH * D), h_a(M_MAX * VH), h_b(M_MAX * VH);
    for (auto& x : h_s0) x = rng_f32(seed, -0.2f, 0.2f);
    for (auto& x : h_q)  x = rng_f32(seed, -0.1f, 0.1f);
    for (auto& x : h_k)  x = rng_f32(seed, -0.1f, 0.1f);
    for (auto& x : h_v)  x = rng_f32(seed, -0.5f, 0.5f);
    for (auto& x : h_a)  x = rng_f32(seed, 0.85f, 0.99f);
    for (auto& x : h_b)  x = rng_f32(seed, 0.05f, 0.50f);
    // Normalize k per head
    for (uint32_t m = 0; m < M_MAX; ++m) {
        for (uint32_t h = 0; h < KH; ++h) {
            double ss = 1e-6;
            for (uint32_t d = 0; d < D; ++d) { double v = h_k[(m * KH + h) * D + d]; ss += v * v; }
            float inv = static_cast<float>(1.0 / std::sqrt(ss));
            for (uint32_t d = 0; d < D; ++d) h_k[(m * KH + h) * D + d] *= inv;
        }
    }
    copy_h2d(ctx, s_commit, h_s0.data(), h_s0.size() * 4, 0);
    copy_h2d(ctx, q_buf, h_q.data(), h_q.size() * 4, 0);
    copy_h2d(ctx, k_buf, h_k.data(), h_k.size() * 4, 0);
    copy_h2d(ctx, v_buf, h_v.data(), h_v.size() * 4, 0);
    copy_h2d(ctx, a_buf, h_a.data(), h_a.size() * 4, 0);
    copy_h2d(ctx, b_buf, h_b.data(), h_b.size() * 4, 0);

    // 1. Sequential M=1 GPU baseline for m=0..3 on Layer 0 -> saves exact S_seq[0..3]
    std::vector<std::vector<float>> s_seq(4, std::vector<float>(l0_state_f));
    std::vector<float> o_seq(4 * VH * D);
    Buffer s_tmp0 = make_buf(ctx, l0_state_f * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer s_tmp1 = make_buf(ctx, l0_state_f * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    copy_h2d(ctx, s_tmp0, h_s0.data(), l0_state_f * 4);
    for (uint32_t m = 0; m < 4; ++m) {
        GdnDecodePC pc{};
        pc.s_in_addr  = (m % 2 == 0) ? s_tmp0.bda : s_tmp1.bda;
        pc.s_out_addr = (m % 2 == 0) ? s_tmp1.bda : s_tmp0.bda;
        pc.q_addr     = q_buf.bda + uint64_t(m * KH * D) * 4;
        pc.k_addr     = k_buf.bda + uint64_t(m * KH * D) * 4;
        pc.v_addr     = v_buf.bda + uint64_t(m * VH * D) * 4;
        pc.alpha_addr = a_buf.bda + uint64_t(m * VH) * 4;
        pc.beta_addr  = b_buf.bda + uint64_t(m * VH) * 4;
        pc.o_out_addr = o_buf.bda + uint64_t(m * VH * D) * 4;
        pc.active_m = 1; pc.layer_stride_m = 4;
        time_gpu_ms(ctx, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_dec);
            vkCmdPushConstants(c, pl_dec, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(c, 32, VH, 1);
        });
        copy_d2h(ctx, s_seq[m].data(), (m % 2 == 0) ? s_tmp1 : s_tmp0, l0_state_f * 4);
    }
    copy_d2h(ctx, o_seq.data(), o_buf, o_seq.size() * 4);

    // 2. FP64 CPU reference for Layer 0 (4 steps)
    std::vector<double> ref_s(l0_state_f);
    for (size_t i = 0; i < l0_state_f; ++i) ref_s[i] = h_s0[i];
    double max_o_diff = 0.0, max_s_diff = 0.0;
    for (uint32_t m = 0; m < 4; ++m) {
        for (uint32_t vh = 0; vh < VH; ++vh) {
            uint32_t kh = vh / (VH / KH);
            double al = h_a[m * VH + vh], be = h_b[m * VH + vh];
            for (uint32_t dv = 0; dv < D; ++dv) {
                double* row = &ref_s[(vh * D + dv) * D];
                double vp = 0.0;
                for (uint32_t dk = 0; dk < D; ++dk) { row[dk] *= al; vp += row[dk] * h_k[(m * KH + kh) * D + dk]; }
                double dl = be * (h_v[(m * VH + vh) * D + dv] - vp);
                double oo = 0.0;
                for (uint32_t dk = 0; dk < D; ++dk) {
                    row[dk] += dl * h_k[(m * KH + kh) * D + dk];
                    oo += row[dk] * h_q[(m * KH + kh) * D + dk];
                }
                max_o_diff = std::max(max_o_diff, std::abs(oo - o_seq[(m * VH + vh) * D + dv]));
            }
        }
    }
    for (size_t i = 0; i < l0_state_f; ++i) max_s_diff = std::max(max_s_diff, std::abs(ref_s[i] - s_seq[3][i]));

    // 3. M=4 fused decode + 0-ULP rollback commit verification for a in {1, 2, 3, 4}
    GdnDecodePC pc4{s_commit.bda, s_work.bda, q_buf.bda, k_buf.bda, v_buf.bda, a_buf.bda, b_buf.bda, o_buf.bda, 4, 4, 0, 0};
    time_gpu_ms(ctx, [&](VkCommandBuffer c) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_dec);
        vkCmdPushConstants(c, pl_dec, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc4), &pc4);
        vkCmdDispatch(c, 32, VH, 1);
    });
    std::vector<float> s_m4(l0_state_f);
    copy_d2h(ctx, s_m4.data(), s_work, l0_state_f * 4);
    bool ulp0_a4 = (std::memcmp(s_m4.data(), s_seq[3].data(), l0_state_f * 4) == 0);
    bool ulp0_rb = true;
    for (uint32_t a = 1; a <= 3; ++a) {
        GdnRollbackPC pcr{s_commit.bda, s_work.bda, k_buf.bda, v_buf.bda, a_buf.bda, b_buf.bda, a, 4};
        time_gpu_ms(ctx, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_rb);
            vkCmdPushConstants(c, pl_rb, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcr), &pcr);
            vkCmdDispatch(c, 32, VH, 1);
        });
        copy_d2h(ctx, s_m4.data(), s_work, l0_state_f * 4);
        if (std::memcmp(s_m4.data(), s_seq[a - 1].data(), l0_state_f * 4) != 0) ulp0_rb = false;
    }

    // 4. Cold 30-layer (60 MiB state -> 120 MiB RW) roofline benchmark for M=1, M=4, Rollback(a=2)
    auto bench_30l = [&](uint32_t m_cnt, bool rollback) {
        std::vector<double> ts;
        for (int it = 0; it < 15; ++it) {
            uint64_t src = (it & 1) ? s_work.bda : s_commit.bda;
            uint64_t dst = (it & 1) ? s_commit.bda : s_work.bda;
            double ms = time_gpu_ms(ctx, [&](VkCommandBuffer c) {
                if (!rollback) {
                    GdnDecodePC pc{src, dst, q_buf.bda, k_buf.bda, v_buf.bda, a_buf.bda, b_buf.bda, o_buf.bda, m_cnt, 4, 0, 0};
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_dec);
                    vkCmdPushConstants(c, pl_dec, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(c, 32, VH, L);
                } else {
                    GdnRollbackPC pc{src, dst, k_buf.bda, v_buf.bda, a_buf.bda, b_buf.bda, m_cnt, 4};
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_rb);
                    vkCmdPushConstants(c, pl_rb, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(c, 32, VH, L);
                }
            });
            if (it >= 3) ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    double ms_m1 = bench_30l(1, false);
    double ms_m4 = bench_30l(4, false);
    double ms_rb = bench_30l(2, true);
    double rw_gb = (2.0 * static_cast<double>(state_bytes)) * 1e-9; // 125.829 MB
    double gbps_m1 = rw_gb / (ms_m1 * 1e-3);
    double gbps_m4 = rw_gb / (ms_m4 * 1e-3);
    double gbps_rb = rw_gb / (ms_rb * 1e-3);

    bool perf_ok = (gbps_m1 >= 200.0) && (max_o_diff <= 1e-4) && (max_s_diff <= 1e-4) && ulp0_a4 && ulp0_rb;
    printf("  Cold 30L (120 MiB RW): M=1 %.3f ms (%.1f us/L, %.1f GB/s) | M=4 %.3f ms (%.1f us/L, %.1f GB/s) | Rollback(a=2) %.3f ms (%.1f GB/s)\n",
           ms_m1, ms_m1 * 1000.0 / L, gbps_m1, ms_m4, ms_m4 * 1000.0 / L, gbps_m4, ms_rb, gbps_rb);
    printf("  Parity: max_o_diff=%.2e max_s_diff=%.2e | 0-ULP M=4=%s Rollback(a=1..3)=%s => %s\n",
           max_o_diff, max_s_diff, ulp0_a4 ? "EXACT" : "FAIL", ulp0_rb ? "EXACT" : "FAIL",
           (ok && perf_ok) ? "PASS" : "FAIL");

    free_buf(ctx, s_tmp0); free_buf(ctx, s_tmp1);
    free_buf(ctx, s_commit); free_buf(ctx, s_work); free_buf(ctx, q_buf); free_buf(ctx, k_buf);
    free_buf(ctx, v_buf); free_buf(ctx, a_buf); free_buf(ctx, b_buf); free_buf(ctx, o_buf);
    vkDestroyPipeline(ctx.device, p_dec, nullptr); vkDestroyPipeline(ctx.device, p_rb, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl_dec, nullptr); vkDestroyPipelineLayout(ctx.device, pl_rb, nullptr);
    return ok && perf_ok;
}

// ============================================================================
// GATE 2: QSA FP8 Block-4 Lightning Indexer + Top-512 (264k = 66,048 blocks)
// ============================================================================
struct IdxScorePC {
    uint64_t idx_page_bda_addr, q_idx_addr, w_idx_addr, scores_u32_addr, hist_global_addr;
    uint32_t num_blocks, pos_base, sink_blocks, local_blocks, score_stride, pad0;
};
struct IdxSelectPC {
    uint64_t scores_u32_addr, hist_global_addr, out_blk_ids_addr;
    uint32_t num_blocks, score_stride, k_top, pad0;
};

static bool run_gate2_indexer(const VkCtx& ctx, const std::string& spv_dir, const std::string& isa_dir) {
    printf("\n==================== GATE 0.8D-2: QSA FP8 Block-4 Indexer + Top-512 (264k) ====================\n");
    VkPipelineLayout pl_sc  = make_bda_layout(ctx, sizeof(IdxScorePC));
    VkPipelineLayout pl_sel = make_bda_layout(ctx, sizeof(IdxSelectPC));
    VkPipeline p_sc1 = make_pipe_wave32(ctx, spv_dir + "/qsa_indexer_score_hist.spv", pl_sc);
    uint32_t spec_tok4 = 4u;
    VkSpecializationMapEntry sme{1, 0, sizeof(uint32_t)};
    VkSpecializationInfo si4{1, &sme, sizeof(uint32_t), &spec_tok4};
    VkPipeline p_sc4 = make_pipe_wave32(ctx, spv_dir + "/qsa_indexer_score_hist.spv", pl_sc, &si4);
    VkPipeline p_sel = make_pipe_wave32(ctx, spv_dir + "/qsa_indexer_top512_select.spv", pl_sel);

    IsaGateSpec g_sc{};
    g_sc.max_vgpr = 64; g_sc.max_sgpr = 64; g_sc.max_lds = 8192; g_sc.min_waves = 16;
    g_sc.min_pk_fma_f16 = 8; g_sc.min_s_clause = 2;
    IsaGateSpec g_sel{};
    g_sel.max_vgpr = 64; g_sel.max_sgpr = 64; g_sel.max_lds = 12288; g_sel.min_waves = 16;
    g_sel.max_readfirstlane = 16; // ACO scalar-promotes uniform LDS s_meta loads (wf==0 waterfall loops!)
    g_sel.forbid_global_atomic = true;

    bool ok = true;
    ok &= audit_isa(ctx, "qsa_indexer_score_hist(1x128)", p_sc1, isa_dir + "/qsa_indexer_score_hist.isa.txt", g_sc);
    ok &= audit_isa(ctx, "qsa_indexer_score_hist(4x32)",  p_sc4, isa_dir + "/qsa_indexer_score_hist_4x32.isa.txt", g_sc);
    ok &= audit_isa(ctx, "qsa_indexer_top512_select",     p_sel, isa_dir + "/qsa_indexer_top512_select.isa.txt", g_sel);

    // Allocate 10 cold QSA layers x 129 pages x 66,560 B = 85.86 MiB (>> 32 MiB IC!)
    constexpr uint32_t N_LAYERS = 10, N_BLK = 66048, N_PG = 129, PG_BYTES = 66560, K_TOP = 512;
    const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    Buffer k_pool   = make_buf(ctx, uint64_t(N_LAYERS) * N_PG * PG_BYTES, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer pg_tbl   = make_buf(ctx, uint64_t(N_LAYERS) * N_PG * 8, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer q_buf    = make_buf(ctx, 4 * 4 * 128 * 2, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer w_buf    = make_buf(ctx, 4 * 4 * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer sc_buf   = make_buf(ctx, 4 * N_BLK * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer hist_buf = make_buf(ctx, 4 * 2048 * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer out_buf  = make_buf(ctx, 4 * K_TOP * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // Populate page BDA table for all 10 layers
    std::vector<uint64_t> h_pg(N_LAYERS * N_PG);
    for (uint32_t l = 0; l < N_LAYERS; ++l)
        for (uint32_t p = 0; p < N_PG; ++p)
            h_pg[l * N_PG + p] = k_pool.bda + (uint64_t(l) * N_PG + p) * PG_BYTES;
    copy_h2d(ctx, pg_tbl, h_pg.data(), h_pg.size() * 8);

    std::vector<uint32_t> zeros(4 * 2048, 0u);
    copy_h2d(ctx, hist_buf, zeros.data(), zeros.size() * 4);

    // Populate Layer 0 with seeded random FP8 keys + FP16 scales for exact CPU FP64 parity
    uint64_t seed = 0x1D38E8ULL;
    std::vector<uint8_t> h_l0(N_PG * PG_BYTES, 0);
    for (uint32_t b = 0; b < N_BLK; ++b) {
        uint32_t pg = b >> 9, bl = b & 511u;
        uint8_t* kp = &h_l0[pg * PG_BYTES + bl * 128];
        for (uint32_t d = 0; d < 128; ++d) {
            uint8_t v = static_cast<uint8_t>(splitmix64(seed) & 0xFFu);
            if ((v & 0x7Fu) > 0x58u) v = (v & 0x80u) | 0x38u; // keep moderate FP8 values
            kp[d] = v;
        }
        uint16_t sc16 = f32_to_f16(rng_f32(seed, 0.25f, 2.0f));
        std::memcpy(&h_l0[pg * PG_BYTES + 65536 + bl * 2], &sc16, 2);
    }
    copy_h2d(ctx, k_pool, h_l0.data(), h_l0.size(), 0);

    std::vector<uint16_t> h_q(4 * 128);
    std::vector<float> h_w(4);
    for (auto& x : h_q) x = f32_to_f16(rng_f32(seed, -0.5f, 0.5f));
    for (auto& x : h_w) x = rng_f32(seed, 0.2f, 1.0f);
    copy_h2d(ctx, q_buf, h_q.data(), h_q.size() * 2, 0);
    copy_h2d(ctx, w_buf, h_w.data(), h_w.size() * 4, 0);

    // Test 2a: Random 66,048-block parity + hist auto-clear check
    uint32_t sink = 4, loc = 16, pos = N_BLK * 4 - 1;
    IdxScorePC pcs{pg_tbl.bda, q_buf.bda, w_buf.bda, sc_buf.bda, hist_buf.bda, N_BLK, pos, sink, loc, N_BLK, 0};
    IdxSelectPC pcel{sc_buf.bda, hist_buf.bda, out_buf.bda, N_BLK, N_BLK, K_TOP, 0};
    time_gpu_ms(ctx, [&](VkCommandBuffer c) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_sc1);
        vkCmdPushConstants(c, pl_sc, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcs), &pcs);
        vkCmdDispatch(c, 128, 1, 1);
        mem_barrier(c);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_sel);
        vkCmdPushConstants(c, pl_sel, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcel), &pcel);
        vkCmdDispatch(c, 1, 1, 1);
    });

    std::vector<uint32_t> gpu_scores(N_BLK), gpu_sel(K_TOP), post_hist(2048);
    copy_d2h(ctx, gpu_scores.data(), sc_buf, N_BLK * 4);
    copy_d2h(ctx, gpu_sel.data(), out_buf, K_TOP * 4);
    copy_d2h(ctx, post_hist.data(), hist_buf, 2048 * 4);

    // Verify hist_global auto-cleared to 0!
    bool hist_cleared = std::all_of(post_hist.begin(), post_hist.end(), [](uint32_t v) { return v == 0u; });

    // Reference Top-512 on exact GPU scores_u32 (checks Stage 2 exactness) AND FP64 score parity (checks Stage 1)
    std::vector<uint32_t> ref_order(N_BLK);
    std::iota(ref_order.begin(), ref_order.end(), 0u);
    std::nth_element(ref_order.begin(), ref_order.begin() + K_TOP, ref_order.end(), [&](uint32_t a, uint32_t b) {
        if (gpu_scores[a] != gpu_scores[b]) return gpu_scores[a] > gpu_scores[b];
        return a < b;
    });
    std::vector<uint32_t> ref_top(ref_order.begin(), ref_order.begin() + K_TOP);
    std::sort(ref_top.begin(), ref_top.end());
    bool top512_exact = (gpu_sel == ref_top);

    // Check Stage 1 FP64 score accuracy on 256 sample blocks
    double max_sc_diff = 0.0;
    for (uint32_t b = 100; b < 356; ++b) {
        uint32_t pg = b >> 9, bl = b & 511u;
        const uint8_t* kp = &h_l0[pg * PG_BYTES + bl * 128];
        uint16_t sc16 = 0; std::memcpy(&sc16, &h_l0[pg * PG_BYTES + 65536 + bl * 2], 2);
        double ks = f16_to_f32(sc16);
        double tot = 0.0;
        for (uint32_t h = 0; h < 4; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0; d < 128; ++d)
                dot += static_cast<double>(f16_to_f32(h_q[h * 128 + d])) * static_cast<double>(decode_e4m3fn(kp[d], true));
            double v = std::max(0.0, dot * ks);
            tot += static_cast<double>(h_w[h]) * v;
        }
        uint32_t u = gpu_scores[b];
        uint32_t fu = u ^ ((u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
        float gf = 0.0f; std::memcpy(&gf, &fu, 4);
        max_sc_diff = std::max(max_sc_diff, std::abs(tot - gf));
    }

    // Test 2b: Adversarial 66,048 ALL-ZERO ReLU Ties (+ -0.0f canonicalization) -> ZERO LDS overflow!
    std::vector<uint32_t> all_zero_scores(N_BLK, 0x80000000u); // ordered(+0.0f) -> coarse_bin_11 == 1
    std::vector<uint32_t> tie_hist(2048, 0u);
    tie_hist[1u] = N_BLK;
    copy_h2d(ctx, sc_buf, all_zero_scores.data(), N_BLK * 4);
    copy_h2d(ctx, hist_buf, tie_hist.data(), 2048 * 4);
    time_gpu_ms(ctx, [&](VkCommandBuffer c) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_sel);
        vkCmdPushConstants(c, pl_sel, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcel), &pcel);
        vkCmdDispatch(c, 1, 1, 1);
    });
    copy_d2h(ctx, gpu_sel.data(), out_buf, K_TOP * 4);
    bool tie66k_exact = true;
    for (uint32_t i = 0; i < K_TOP; ++i) if (gpu_sel[i] != i) tie66k_exact = false;

    // Accurate isolated Stage 1 (10 cold layers) & isolated Stage 2 (fresh hist, 3 timestamps)
    std::vector<double> t_s1, t_s2_iso;
    for (int it = 0; it < 12; ++it) {
        double ms1 = time_gpu_ms(ctx, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_sc1);
            for (uint32_t l = 0; l < N_LAYERS; ++l) {
                IdxScorePC p = pcs;
                p.idx_page_bda_addr = pg_tbl.bda + uint64_t(l) * N_PG * 8;
                vkCmdPushConstants(c, pl_sc, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
                vkCmdDispatch(c, 128, 1, 1);
            }
        });
        copy_h2d(ctx, hist_buf, zeros.data(), 2048 * 4);

        // Measure Stage 2 in isolation right after Stage 1 populates hist_buf cleanly
        VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &bi));
        vkCmdResetQueryPool(ctx.cmd, ctx.qpool, 0, 3);
        vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx.qpool, 0);
        vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_sc1);
        vkCmdPushConstants(ctx.cmd, pl_sc, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcs), &pcs);
        vkCmdDispatch(ctx.cmd, 128, 1, 1);
        mem_barrier(ctx.cmd);
        vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx.qpool, 1);
        vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_sel);
        vkCmdPushConstants(ctx.cmd, pl_sel, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcel), &pcel);
        vkCmdDispatch(ctx.cmd, 1, 1, 1);
        vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx.qpool, 2);
        VK_CHECK(vkEndCommandBuffer(ctx.cmd));
        VK_CHECK(vkResetFences(ctx.device, 1, &ctx.fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &ctx.cmd, 0, nullptr};
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, ctx.fence));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &ctx.fence, VK_TRUE, UINT64_MAX));
        uint64_t ts[3] = {0, 0, 0};
        VK_CHECK(vkGetQueryPoolResults(ctx.device, ctx.qpool, 0, 3, sizeof(ts), ts, sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double s2_us = static_cast<double>(ts[2] - ts[1]) * static_cast<double>(ctx.timestamp_period_ns) * 1e-3;
        if (it >= 3) { t_s1.push_back(ms1); t_s2_iso.push_back(s2_us); }
    }
    std::sort(t_s1.begin(), t_s1.end());
    std::sort(t_s2_iso.begin(), t_s2_iso.end());
    double s1_us_per_l = (t_s1[t_s1.size() / 2] * 1000.0) / N_LAYERS;
    double bytes_per_l = double(N_BLK) * (128.0 + 2.0 + 4.0); // 8.850 MB
    double s1_gbps = (bytes_per_l * 1e-9) / (s1_us_per_l * 1e-6);
    double s2_us_est = t_s2_iso[t_s2_iso.size() / 2];
    double combined_us = s1_us_per_l + s2_us_est;

    bool perf_ok = (s1_gbps >= 190.0) && (s1_us_per_l <= 45.0) && (s2_us_est <= 20.0) &&
                   top512_exact && tie66k_exact && hist_cleared && (max_sc_diff <= 5e-2);
    printf("  Cold 10L (85.9 MiB @ 264k): Stage1=%.1f us/L (%.1f GB/s) | Stage2=%.1f us/L | Combined=%.1f us/L\n",
           s1_us_per_l, s1_gbps, s2_us_est, combined_us);
    printf("  Parity: max_score_diff=%.2e | Top512=%s | 66kZeroTies=%s | HistAutoClear=%s => %s\n",
           max_sc_diff, top512_exact ? "EXACT" : "FAIL", tie66k_exact ? "EXACT" : "FAIL",
           hist_cleared ? "OK" : "FAIL", (ok && perf_ok) ? "PASS" : "FAIL");

    free_buf(ctx, k_pool); free_buf(ctx, pg_tbl); free_buf(ctx, q_buf); free_buf(ctx, w_buf);
    free_buf(ctx, sc_buf); free_buf(ctx, hist_buf); free_buf(ctx, out_buf);
    vkDestroyPipeline(ctx.device, p_sc1, nullptr); vkDestroyPipeline(ctx.device, p_sc4, nullptr);
    vkDestroyPipeline(ctx.device, p_sel, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl_sc, nullptr); vkDestroyPipelineLayout(ctx.device, pl_sel, nullptr);
    return ok && perf_ok;
}

// ============================================================================
// GATE 3: QSA Sparse Decode Attention (16Q/2KV, HD=256, Top-512 NVFP4 Blocks)
// ============================================================================
struct QsaAttnPC {
    uint64_t q_addr, kv_page_bda_addr, sel_blk_addr, o_part_addr, ml_part_addr;
    uint32_t num_sel_blocks, num_splits, pos_base;
    float inv_sqrt_d;
};
struct QsaReducePC {
    uint64_t o_part_addr, ml_part_addr, o_out_addr;
    uint32_t num_splits, pad0;
};

static bool run_gate3_sparse_attn(const VkCtx& ctx, const std::string& spv_dir, const std::string& isa_dir) {
    printf("\n==================== GATE 0.8D-3: QSA Sparse Attn NVFP4 (16Q/2KV, HD=256) ====================\n");
    VkPipelineLayout pl_a = make_bda_layout(ctx, sizeof(QsaAttnPC));
    VkPipelineLayout pl_r = make_bda_layout(ctx, sizeof(QsaReducePC));
    VkPipeline p_lds = make_pipe_wave32(ctx, spv_dir + "/qsa_sparse_attn_nvfp4.spv", pl_a);
    VkPipeline p_l0  = make_pipe_wave32(ctx, spv_dir + "/qsa_sparse_attn_nvfp4_l0.spv", pl_a);
    VkPipeline p_red = make_pipe_wave32(ctx, spv_dir + "/qsa_splitk_lse_reduce.spv", pl_r);

    IsaGateSpec g_a{};
    g_a.max_vgpr = 64; g_a.max_sgpr = 64; g_a.max_lds = 5120; g_a.min_waves = 16;
    g_a.max_readfirstlane = 2; g_a.min_pk_fma_f16 = 16; g_a.min_fma_f32 = 8; g_a.forbid_global_atomic = true;
    IsaGateSpec g_a_l0 = g_a; g_a_l0.max_lds = 0;
    IsaGateSpec g_r{};
    g_r.max_vgpr = 48; g_r.max_sgpr = 64; g_r.max_lds = 0; g_r.min_waves = 16; g_r.forbid_global_atomic = true;

    bool ok = true;
    ok &= audit_isa(ctx, "qsa_sparse_attn_nvfp4(LDS)", p_lds, isa_dir + "/qsa_sparse_attn_nvfp4.isa.txt", g_a);
    audit_isa(ctx, "qsa_sparse_attn_nvfp4(L0 A/B)", p_l0,  isa_dir + "/qsa_sparse_attn_nvfp4_l0.isa.txt", g_a_l0, false);
    ok &= audit_isa(ctx, "qsa_splitk_lse_reduce",      p_red, isa_dir + "/qsa_splitk_lse_reduce.isa.txt", g_r);

    // Allocate 64 cold layer-views x 32 pages x 36,864 B = 75.50 MiB (>> 32 MiB IC!) for honest cold GDDR6 BW
    constexpr uint32_t COLD_VIEWS = 64, PGS_PER_VIEW = 32, PG_BYTES = 36864, SEL_BLKS = 512;
    const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    Buffer kv_pool = make_buf(ctx, uint64_t(COLD_VIEWS) * PGS_PER_VIEW * PG_BYTES, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer pg_tbl  = make_buf(ctx, uint64_t(COLD_VIEWS) * PGS_PER_VIEW * 8, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer q_buf   = make_buf(ctx, 4 * 16 * 256 * 2, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer sel_buf = make_buf(ctx, 4 * 512 * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer op_buf  = make_buf(ctx, 4 * 16 * 64 * 256 * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer mlp_buf = make_buf(ctx, 4 * 16 * 64 * 8, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer oo_buf  = make_buf(ctx, 4 * 16 * 256 * 2, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    std::vector<uint64_t> h_pg(COLD_VIEWS * PGS_PER_VIEW);
    for (uint32_t v = 0; v < COLD_VIEWS; ++v)
        for (uint32_t p = 0; p < PGS_PER_VIEW; ++p)
            h_pg[v * PGS_PER_VIEW + p] = kv_pool.bda + (uint64_t(v) * PGS_PER_VIEW + p) * PG_BYTES;
    copy_h2d(ctx, pg_tbl, h_pg.data(), h_pg.size() * 8);

    std::vector<uint32_t> h_sel(4 * 512);
    for (uint32_t m = 0; m < 4; ++m)
        for (uint32_t i = 0; i < 512; ++i) h_sel[m * 512 + i] = i;
    copy_h2d(ctx, sel_buf, h_sel.data(), h_sel.size() * 4);

    // Seed View 0 for exact FP64 CPU parity
    uint64_t seed = 0x95A256ULL;
    std::vector<uint16_t> h_q(4 * 16 * 256);
    for (auto& x : h_q) x = f32_to_f16(rng_f32(seed, -0.5f, 0.5f));
    copy_h2d(ctx, q_buf, h_q.data(), h_q.size() * 2);

    std::vector<uint8_t> h_v0(PGS_PER_VIEW * PG_BYTES, 0);
    for (uint32_t pg = 0; pg < PGS_PER_VIEW; ++pg) {
        for (uint32_t kh = 0; kh < 2; ++kh) {
            for (uint32_t bi = 0; bi < 16; ++bi) {
                uint8_t* blk = &h_v0[pg * PG_BYTES + (kh * 16 + bi) * 1152];
                for (uint32_t i = 0; i < 1024; ++i) blk[i] = static_cast<uint8_t>(splitmix64(seed) & 0xFFu);
                for (uint32_t i = 0; i < 128; ++i) {
                    uint8_t s = static_cast<uint8_t>(0x28u + (splitmix64(seed) % 24u)); // [0.25 .. 1.75]
                    blk[1024 + i] = s;
                }
            }
        }
    }
    copy_h2d(ctx, kv_pool, h_v0.data(), h_v0.size(), 0);

    auto run_and_check_parity = [&](VkPipeline pipe, const char* label) {
        uint32_t q_pos = 2046; // tests causal masking of token 2047!
        QsaAttnPC pa{q_buf.bda, pg_tbl.bda, sel_buf.bda, op_buf.bda, mlp_buf.bda, SEL_BLKS, 32, q_pos, 0.0625f};
        QsaReducePC pr{op_buf.bda, mlp_buf.bda, oo_buf.bda, 32, 0};
        auto exec_once = [&]() {
            time_gpu_ms(ctx, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdPushConstants(c, pl_a, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pa), &pa);
                vkCmdDispatch(c, 32, 2, 1);
                mem_barrier(c);
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_red);
                vkCmdPushConstants(c, pl_r, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pr), &pr);
                vkCmdDispatch(c, 16, 1, 1);
            });
        };
        exec_once();
        std::vector<uint16_t> out1(16 * 256), out2(16 * 256);
        copy_d2h(ctx, out1.data(), oo_buf, out1.size() * 2);
        exec_once();
        copy_d2h(ctx, out2.data(), oo_buf, out2.size() * 2);
        bool rep0 = (std::memcmp(out1.data(), out2.data(), out1.size() * 2) == 0);

        // Exact FP64 reference on 2 heads (q_head 0 and q_head 9)
        double max_diff = 0.0;
        for (uint32_t qh : {0u, 9u}) {
            uint32_t kh = qh >> 3;
            std::vector<double> scores(2048, -1e30);
            double smax = -1e30;
            for (uint32_t b = 0; b < SEL_BLKS; ++b) {
                const uint8_t* blk = &h_v0[(b >> 4) * PG_BYTES + (kh * 16 + (b & 15)) * 1152];
                for (uint32_t t = 0; t < 4; ++t) {
                    uint32_t kpos = b * 4 + t;
                    if (kpos > q_pos) continue;
                    double dot = 0.0;
                    for (uint32_t g = 0; g < 16; ++g) {
                        double sc = decode_e4m3fn(blk[1024 + t * 16 + g], false);
                        double gdot = 0.0;
                        for (uint32_t d = 0; d < 16; ++d) {
                            uint32_t dim = g * 16 + d;
                            uint8_t byte = blk[t * 128 + (dim >> 1)];
                            uint8_t nib = (dim & 1) ? (byte >> 4) : (byte & 0xFu);
                            gdot += static_cast<double>(f16_to_f32(h_q[qh * 256 + dim])) * decode_e2m1(nib);
                        }
                        dot += gdot * sc;
                    }
                    scores[kpos] = dot * 0.0625;
                    smax = std::max(smax, scores[kpos]);
                }
            }
            double lsum = 0.0;
            std::vector<double> acc(256, 0.0);
            for (uint32_t b = 0; b < SEL_BLKS; ++b) {
                const uint8_t* blk = &h_v0[(b >> 4) * PG_BYTES + (kh * 16 + (b & 15)) * 1152];
                for (uint32_t t = 0; t < 4; ++t) {
                    uint32_t kpos = b * 4 + t;
                    if (kpos > q_pos) continue;
                    double p = std::exp(scores[kpos] - smax);
                    lsum += p;
                    for (uint32_t g = 0; g < 16; ++g) {
                        double sc = decode_e4m3fn(blk[1088 + t * 16 + g], false);
                        for (uint32_t d = 0; d < 16; ++d) {
                            uint32_t dim = g * 16 + d;
                            uint8_t byte = blk[512 + t * 128 + (dim >> 1)];
                            uint8_t nib = (dim & 1) ? (byte >> 4) : (byte & 0xFu);
                            acc[dim] += p * decode_e2m1(nib) * sc;
                        }
                    }
                }
            }
            for (uint32_t d = 0; d < 256; ++d)
                max_diff = std::max(max_diff, std::abs(acc[d] / lsum - f16_to_f32(out1[qh * 256 + d])));
        }
        printf("  Parity %-8s: max_abs_diff=%.2e | 0-ULP repeat=%s\n", label, max_diff, rep0 ? "EXACT" : "FAIL");
        return (max_diff <= 1e-3) && rep0;
    };
    bool par_lds = run_and_check_parity(p_lds, "(LDS)");
    bool par_l0  = run_and_check_parity(p_l0,  "(L0)");

    // Cold 64-view GDDR6 benchmark (75.50 MiB >> 32 MiB IC)
    auto bench_attn = [&](VkPipeline pipe, uint32_t m_cnt, uint32_t splits) {
        std::vector<double> ts;
        for (int it = 0; it < 12; ++it) {
            double ms = time_gpu_ms(ctx, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                for (uint32_t v = 0; v < COLD_VIEWS; ++v) {
                    QsaAttnPC pa{q_buf.bda, pg_tbl.bda + uint64_t(v) * PGS_PER_VIEW * 8,
                                 sel_buf.bda, op_buf.bda, mlp_buf.bda, SEL_BLKS, splits, 2047, 0.0625f};
                    vkCmdPushConstants(c, pl_a, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pa), &pa);
                    vkCmdDispatch(c, splits, 2, m_cnt);
                }
            });
            if (it >= 3) ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        return (ts[ts.size() / 2] * 1000.0) / COLD_VIEWS; // us per layer
    };
    double us_lds_m1 = bench_attn(p_lds, 1, 64);
    double us_l0_m1  = bench_attn(p_l0,  1, 64);
    double us_lds_m4 = bench_attn(p_lds, 4, 16);
    double us_l0_m4  = bench_attn(p_l0,  4, 16);

    // Benchmark splitk_lse_reduce
    std::vector<double> t_red;
    for (int it = 0; it < 15; ++it) {
        double ms = time_gpu_ms(ctx, [&](VkCommandBuffer c) {
            QsaReducePC pr{op_buf.bda, mlp_buf.bda, oo_buf.bda, 32, 0};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_red);
            vkCmdPushConstants(c, pl_r, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pr), &pr);
            for (int r = 0; r < 10; ++r) vkCmdDispatch(c, 16, 1, 1);
        });
        if (it >= 3) t_red.push_back((ms * 1000.0) / 10.0);
    }
    std::sort(t_red.begin(), t_red.end());
    double us_red = t_red[t_red.size() / 2];

    double bytes_l = 512.0 * 2.0 * 1152.0; // 1.1796 MB read/layer
    double best_m1 = std::min(us_lds_m1, us_l0_m1);
    double gbps_lds = (bytes_l * 1e-9) / (us_lds_m1 * 1e-6);
    double gbps_l0  = (bytes_l * 1e-9) / (us_l0_m1 * 1e-6);
    double best_gbps = std::max(gbps_lds, gbps_l0);

    bool perf_ok = (best_m1 <= 25.0) && (us_red <= 6.0) && par_lds && par_l0;
    printf("  Cold 64-View (75.5 MiB): LDS M=1 %.1f us/L (%.1f GB/s) M=4 %.1f us/L | L0 M=1 %.1f us/L (%.1f GB/s) M=4 %.1f us/L | Reduce=%.1f us/L => %s (best %.1f GB/s)\n",
           us_lds_m1, gbps_lds, us_lds_m4, us_l0_m1, gbps_l0, us_l0_m4, us_red,
           (ok && perf_ok) ? "PASS" : "FAIL", best_gbps);

    free_buf(ctx, kv_pool); free_buf(ctx, pg_tbl); free_buf(ctx, q_buf); free_buf(ctx, sel_buf);
    free_buf(ctx, op_buf); free_buf(ctx, mlp_buf); free_buf(ctx, oo_buf);
    vkDestroyPipeline(ctx.device, p_lds, nullptr); vkDestroyPipeline(ctx.device, p_l0, nullptr);
    vkDestroyPipeline(ctx.device, p_red, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl_a, nullptr); vkDestroyPipelineLayout(ctx.device, pl_r, nullptr);
    return ok && perf_ok;
}

// ============================================================================
// GATE 4: Prefill FA-2 head_dim = 256 (Split-D 32x32 vs Non-Split 64x16 A/B)
// ============================================================================
struct Fa2PC {
    uint64_t kv_page_bda_addr;
    uint32_t q_sub_offset, q_len, kv_len, kv_q_offset;
    float inv_sqrt_d;
    uint32_t pad0;
};

static bool run_gate4_prefill_fa2(const VkCtx& ctx, const std::string& spv_dir, const std::string& isa_dir) {
    printf("\n==================== GATE 0.8D-4: Prefill FA-2 head_dim=256 (Split-D 32x32 vs 64x16) ====================\n");
    VkDescriptorSetLayoutBinding b[4]{};
    for (uint32_t i = 0; i < 4; ++i)
        b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Fa2PC)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pl));

    uint32_t kv_nvfp4 = 1u;
    VkSpecializationMapEntry sme{0, 0, sizeof(uint32_t)};
    VkSpecializationInfo si_nv{1, &sme, sizeof(uint32_t), &kv_nvfp4};

    VkPipeline p_sd64_fp16 = make_pipe_wave32(ctx, spv_dir + "/prefill_fa2_hd256.spv", pl);
    VkPipeline p_sd64_nv4  = make_pipe_wave32(ctx, spv_dir + "/prefill_fa2_hd256.spv", pl, &si_nv);
    VkPipeline p_sd32_fp16 = make_pipe_wave32(ctx, spv_dir + "/prefill_fa2_hd256_32x32.spv", pl);
    VkPipeline p_ns_fp16   = make_pipe_wave32(ctx, spv_dir + "/prefill_fa2_hd256_64x16.spv", pl);

    IsaGateSpec g_sd{};
    g_sd.max_vgpr = 160; g_sd.max_sgpr = 80; g_sd.max_lds = 25600; g_sd.min_waves = 5;
    g_sd.min_wmma = 16; g_sd.min_ds_load_b64 = 1; g_sd.min_mul_f32 = 1; g_sd.forbid_ds_load_u16 = true;
    IsaGateSpec g_ns{};
    g_ns.max_vgpr = 256; g_ns.max_sgpr = 80; g_ns.max_lds = 25600; g_ns.min_waves = 4;

    bool ok = true;
    ok &= audit_isa(ctx, "prefill_fa2_hd256(64x32,FP16)",  p_sd64_fp16, isa_dir + "/prefill_fa2_hd256_64x32_fp16.isa.txt", g_sd);
    ok &= audit_isa(ctx, "prefill_fa2_hd256(64x32,NVFP4)", p_sd64_nv4,  isa_dir + "/prefill_fa2_hd256_64x32_nvfp4.isa.txt", g_sd);
    audit_isa(ctx, "prefill_fa2_hd256(32x32 A/B)",         p_sd32_fp16, isa_dir + "/prefill_fa2_hd256_32x32_fp16.isa.txt", g_sd, false);
    audit_isa(ctx, "prefill_fa2_hd256(64x16 A/B)",         p_ns_fp16,   isa_dir + "/prefill_fa2_hd256_64x16.isa.txt", g_ns, false);

    // Descriptor pool & set
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl};
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dsai, &dset));

    constexpr uint32_t QH = 16, KVH = 2, HD = 256, Q_SUB = 256, KV_LEN = 16384;
    const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    Buffer q_buf = make_buf(ctx, size_t(QH) * Q_SUB * HD * 2, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer k_buf = make_buf(ctx, size_t(KVH) * KV_LEN * HD * 2, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer v_buf = make_buf(ctx, size_t(KVH) * KV_LEN * HD * 2, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer o_buf = make_buf(ctx, size_t(QH) * Q_SUB * HD * 2, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VkDescriptorBufferInfo dbis[4] = {
        {q_buf.buf, 0, q_buf.size}, {k_buf.buf, 0, k_buf.size},
        {v_buf.buf, 0, v_buf.size}, {o_buf.buf, 0, o_buf.size}
    };
    VkWriteDescriptorSet wds[4]{};
    for (uint32_t i = 0; i < 4; ++i)
        wds[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, i, 0, 1,
                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
    vkUpdateDescriptorSets(ctx.device, 4, wds, 0, nullptr);

    // 1. Exact 256x256 random causal FP64 parity test
    uint64_t seed = 0xFA2256ULL;
    std::vector<uint16_t> h_q(QH * Q_SUB * HD), h_k(KVH * 256 * HD), h_v(KVH * 256 * HD);
    for (auto& x : h_q) x = f32_to_f16(rng_f32(seed, -0.25f, 0.25f));
    for (auto& x : h_k) x = f32_to_f16(rng_f32(seed, -0.25f, 0.25f));
    for (auto& x : h_v) x = f32_to_f16(rng_f32(seed, -0.25f, 0.25f));
    copy_h2d(ctx, q_buf, h_q.data(), h_q.size() * 2);
    // Copy 256 rows for each KV head at stride 256 for the 256x256 parity test
    copy_h2d(ctx, k_buf, h_k.data(), h_k.size() * 2);
    copy_h2d(ctx, v_buf, h_v.data(), h_v.size() * 2);

    Fa2PC pc_par{0, 0, 256, 256, 0, 0.0625f, 0};
    time_gpu_ms(ctx, [&](VkCommandBuffer c) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_sd64_fp16);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_par), &pc_par);
        vkCmdDispatch(c, 256 / 64, QH, 1);
    });
    std::vector<uint16_t> h_o(QH * 256 * HD);
    copy_d2h(ctx, h_o.data(), o_buf, h_o.size() * 2);

    double max_fa_diff = 0.0;
    for (uint32_t qh : {0u, 8u}) {
        uint32_t kh = qh >> 3;
        for (uint32_t qr = 0; qr < 256; qr += 17) {
            std::vector<double> sc(qr + 1);
            double smax = -1e30;
            for (uint32_t kr = 0; kr <= qr; ++kr) {
                double dot = 0.0;
                for (uint32_t d = 0; d < HD; ++d)
                    dot += static_cast<double>(f16_to_f32(h_q[(qh * 256 + qr) * HD + d])) *
                           static_cast<double>(f16_to_f32(h_k[(kh * 256 + kr) * HD + d]));
                sc[kr] = dot * 0.0625;
                smax = std::max(smax, sc[kr]);
            }
            double lsum = 0.0;
            std::vector<double> acc(HD, 0.0);
            for (uint32_t kr = 0; kr <= qr; ++kr) {
                double p = std::exp(sc[kr] - smax);
                lsum += p;
                for (uint32_t d = 0; d < HD; ++d)
                    acc[d] += p * static_cast<double>(f16_to_f32(h_v[(kh * 256 + kr) * HD + d]));
            }
            for (uint32_t d = 0; d < HD; ++d)
                max_fa_diff = std::max(max_fa_diff, std::abs(acc[d] / lsum - f16_to_f32(h_o[(qh * 256 + qr) * HD + d])));
        }
    }

    // 2. Benchmark Q_sub=256, kv_len=16,384 (worst-case tail kv_q_offset=16,128 -> 68.183 GFLOPs)
    auto bench_fa = [&](VkPipeline pipe, uint32_t br) {
        Fa2PC pc{0, 0, Q_SUB, KV_LEN, KV_LEN - Q_SUB, 0.0625f, 0};
        std::vector<double> ts;
        for (int it = 0; it < 12; ++it) {
            double ms = time_gpu_ms(ctx, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
                vkCmdPushConstants(c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, Q_SUB / br, QH, 1);
            });
            if (it >= 3) ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    double ms_sd32 = bench_fa(p_sd32_fp16, 32);
    double ms_sd64 = bench_fa(p_sd64_fp16, 64);
    double ms_ns   = bench_fa(p_ns_fp16, 64);
    double gflops = 4.0 * double(QH) * double(Q_SUB) * double(KV_LEN - Q_SUB / 2) * double(HD) * 1e-9;
    double tf_sd32 = gflops / ms_sd32;
    double tf_sd64 = gflops / ms_sd64;
    double tf_ns   = gflops / ms_ns;

    double best_ms = std::min(ms_sd32, ms_sd64);
    double best_tf = std::max(tf_sd32, tf_sd64);
    bool perf_ok = (best_tf >= 10.5) && (best_ms <= 7.0) && (max_fa_diff <= 1e-4);
    printf("  Q_sub=256 kv=16,384 (%.2f GFLOPs): Split-D 32x32 = %.3f ms (%.2f TFLOPS) | Split-D 64x32 = %.3f ms (%.2f TFLOPS) | 64x16 A/B = %.3f ms (%.2f TFLOPS)\n",
           gflops, ms_sd32, tf_sd32, ms_sd64, tf_sd64, ms_ns, tf_ns);
    printf("  Parity (256x256 random causal): max_abs_diff=%.2e => %s\n",
           max_fa_diff, (ok && perf_ok) ? "PASS" : "FAIL");

    free_buf(ctx, q_buf); free_buf(ctx, k_buf); free_buf(ctx, v_buf); free_buf(ctx, o_buf);
    vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
    vkDestroyPipeline(ctx.device, p_sd64_fp16, nullptr); vkDestroyPipeline(ctx.device, p_sd64_nv4, nullptr);
    vkDestroyPipeline(ctx.device, p_sd32_fp16, nullptr); vkDestroyPipeline(ctx.device, p_ns_fp16, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    return ok && perf_ok;
}

int main(int argc, char** argv) {
    std::string spv_dir = ".";
    std::string isa_dir = ".";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--spv-dir") == 0) spv_dir = argv[++i];
        else if (std::strcmp(argv[i], "--isa-dir") == 0) isa_dir = argv[++i];
    }
    VkCtx ctx = init_vk();
    bool g1 = run_gate1_deltanet(ctx, spv_dir, isa_dir);
    bool g2 = run_gate2_indexer(ctx, spv_dir, isa_dir);
    bool g3 = run_gate3_sparse_attn(ctx, spv_dir, isa_dir);
    bool g4 = run_gate4_prefill_fa2(ctx, spv_dir, isa_dir);

    printf("\n==================== GATE 0.8D-GPU SUMMARY ====================\n");
    printf("  Gate 1 (Gated DeltaNet + 0-ULP Rollback): %s\n", g1 ? "PASS" : "FAIL");
    printf("  Gate 2 (QSA FP8 Indexer + Top-512 264k) : %s\n", g2 ? "PASS" : "FAIL");
    printf("  Gate 3 (QSA Sparse Attn NVFP4 HD=256)   : %s\n", g3 ? "PASS" : "FAIL");
    printf("  Gate 4 (Prefill FA-2 HD=256 Split-D)    : %s\n", g4 ? "PASS" : "FAIL");
    printf("  OVERALL VERDICT                         : %s\n", (g1 && g2 && g3 && g4) ? "ALL PASS" : "FAIL");

    vkDestroyQueryPool(ctx.device, ctx.qpool, nullptr);
    vkDestroyFence(ctx.device, ctx.fence, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    return (g1 && g2 && g3 && g4) ? 0 : 1;
}
