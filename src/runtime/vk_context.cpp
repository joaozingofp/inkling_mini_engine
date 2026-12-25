#include "vk_context.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "gpu/pipelines/startup_selftest.h"

namespace qwen4::runtime {

namespace {

bool has_extension(const std::vector<VkExtensionProperties>& avail, const char* name) noexcept {
    for (const auto& e : avail) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

uint32_t choose_api_version() noexcept {
    uint32_t ver = VK_API_VERSION_1_3;
    auto pfn_enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
    if (pfn_enum_ver != nullptr) {
        uint32_t loader_ver = 0;
        if (pfn_enum_ver(&loader_ver) == VK_SUCCESS) {
#ifdef VK_API_VERSION_1_4
            if (loader_ver >= VK_API_VERSION_1_4) {
                ver = VK_API_VERSION_1_4;
            } else
#endif
            if (loader_ver >= VK_API_VERSION_1_3) {
                ver = VK_API_VERSION_1_3;
            }
        }
    }
    return ver;
}

} // namespace

VkContext::~VkContext() {
    shutdown();
}

void VkContext::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (transfer_cmd_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, transfer_cmd_pool_, nullptr);
            transfer_cmd_pool_ = VK_NULL_HANDLE;
        }
        if (cmd_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            cmd_pool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    phys_ = VK_NULL_HANDLE;
    compute_queue_ = VK_NULL_HANDLE;
    compute_qfam_ = UINT32_MAX;
    transfer_queue_ = VK_NULL_HANDLE;
    transfer_qfam_ = UINT32_MAX;
    has_async_transfer_ = false;
    has_dedicated_sdma_ = false;
    has_timeline_semaphore_ = false;
    vram_mem_type_ = UINT32_MAX;
    gtt_staging_mem_type_ = UINT32_MAX;
    rebar_mailbox_mem_type_ = UINT32_MAX;
    denorm_preserve_fp16_ = false;
    std::memset(&dev_props_, 0, sizeof(dev_props_));
    std::memset(&mem_props_, 0, sizeof(mem_props_));
}

Q4Status VkContext::resolve_memory_types(std::string* err) {
    vram_mem_type_ = UINT32_MAX;
    gtt_staging_mem_type_ = UINT32_MAX;
    rebar_mailbox_mem_type_ = UINT32_MAX;

    // 1) Pure VRAM: DEVICE_LOCAL && !HOST_VISIBLE && !DEVICE_UNCACHED_AMD (MemType[0] on RX 7600)
    for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u &&
            (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0u &&
            (f & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) == 0u) {
            vram_mem_type_ = i;
            break;
        }
    }
    if (vram_mem_type_ == UINT32_MAX) {
        for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u &&
                (f & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) == 0u) {
                vram_mem_type_ = i;
                break;
            }
        }
    }
    if (vram_mem_type_ == UINT32_MAX) {
        if (err) *err = "Failed to resolve DEVICE_LOCAL VRAM memory type";
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }

    // 2) GTT_STAGING: MemType[5] (0x0e = HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, !DEVICE_LOCAL, !AMD_UC)
    // Enforces DEAD_ENDS #59: NEVER AMD_UC on 128 MiB GTT_STAGING!
    constexpr VkMemoryPropertyFlags kWantGtt =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    bool saw_amd_uc_only = false;
    for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & kWantGtt) == kWantGtt && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0u) {
            if ((f & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) == 0u) {
                gtt_staging_mem_type_ = i;
                break;
            } else {
                saw_amd_uc_only = true;
            }
        }
    }
    if (gtt_staging_mem_type_ == UINT32_MAX) {
        for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if ((f & kWantGtt) == kWantGtt &&
                (f & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) == 0u) {
                gtt_staging_mem_type_ = i;
                break;
            }
        }
    }
    if (gtt_staging_mem_type_ == UINT32_MAX) {
        if (err) {
            *err = saw_amd_uc_only
                ? "DEAD_ENDS #59: only DEVICE_UNCACHED_BIT_AMD host-cached memory type found for GTT_STAGING"
                : "Failed to resolve HOST_CACHED (!AMD_UC) GTT_STAGING memory type";
        }
        return saw_amd_uc_only ? Q4Status::VK_AMD_UC_FORBIDDEN : Q4Status::VK_MEMTYPE_NOT_FOUND;
    }

    // 3) M_REBAR Mailbox: MemType[10] (0xce) -> MemType[8] (0xc6) -> MemType[9] (0xc7)
    // Strictly requires DEVICE_COHERENT_BIT_AMD | DEVICE_UNCACHED_BIT_AMD (DEAD_ENDS #58, #59).
    constexpr VkMemoryPropertyFlags kRebarBase =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
        VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;

    // Priority 1: MemType[10] (0xce: HOST_CACHED && !DEVICE_LOCAL && AMD_COHERENT | AMD_UC)
    for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & (kRebarBase | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                (kRebarBase | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) &&
            (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0u) {
            rebar_mailbox_mem_type_ = i;
            break;
        }
    }
    // Priority 2: MemType[8] (0xc6: !DEVICE_LOCAL && AMD_COHERENT | AMD_UC)
    if (rebar_mailbox_mem_type_ == UINT32_MAX) {
        for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if ((f & kRebarBase) == kRebarBase &&
                (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0u) {
                rebar_mailbox_mem_type_ = i;
                break;
            }
        }
    }
    // Priority 3: MemType[9] (0xc7: DEVICE_LOCAL && AMD_COHERENT | AMD_UC)
    if (rebar_mailbox_mem_type_ == UINT32_MAX) {
        for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if ((f & (kRebarBase | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ==
                (kRebarBase | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                rebar_mailbox_mem_type_ = i;
                break;
            }
        }
    }
    if (rebar_mailbox_mem_type_ == UINT32_MAX) {
        if (err) *err = "Failed to resolve M_REBAR memory type (DEVICE_COHERENT_AMD | DEVICE_UNCACHED_AMD)";
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }

    return Q4Status::OK;
}

Q4Status VkContext::init(const VkContextConfig& cfg, std::string* err) {
    shutdown();
    selftest_report_ = Q4StartupSelftestReport{};

    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "qwen4_mini_engine";
    ai.applicationVersion = VK_MAKE_VERSION(1, 2, 0);
    ai.pEngineName = "qwen4_radv_aco";
    ai.engineVersion = VK_MAKE_VERSION(1, 2, 0);
    ai.apiVersion = choose_api_version();

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        if (err) *err = "vkCreateInstance failed";
        return Q4Status::VK_INIT_FAILED;
    }

    uint32_t dev_count = 0u;
    if (vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr) != VK_SUCCESS || dev_count == 0u) {
        if (err) *err = "No Vulkan physical devices found";
        shutdown();
        return Q4Status::VK_INIT_FAILED;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    if (vkEnumeratePhysicalDevices(instance_, &dev_count, devs.data()) != VK_SUCCESS) {
        if (err) *err = "vkEnumeratePhysicalDevices failed";
        shutdown();
        return Q4Status::VK_INIT_FAILED;
    }

    // Prefer discrete AMD GPU (vendorID 0x1002), else first discrete GPU, else devs[0].
    phys_ = devs[0];
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && p.vendorID == 0x1002u) {
            phys_ = d;
            break;
        }
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys_ = d;
        }
    }

    vkGetPhysicalDeviceProperties(phys_, &dev_props_);
    vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

    // Mandatory FloatControls check: shaderDenormPreserveFloat16 == VK_TRUE (DEAD_ENDS #18, #28)
    VkPhysicalDeviceFloatControlsProperties fcp{};
    fcp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &fcp;
    vkGetPhysicalDeviceProperties2(phys_, &p2);

    denorm_preserve_fp16_ = (fcp.shaderDenormPreserveFloat16 == VK_TRUE);
    if (!denorm_preserve_fp16_) {
        if (err) *err = "shaderDenormPreserveFloat16 != VK_TRUE on selected GPU";
        shutdown();
        return Q4Status::VK_DENORM_PRESERVE_MISSING;
    }

    // Verify required device extensions
    uint32_t ext_count = 0u;
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, avail_exts.data());

    const std::vector<const char*> req_exts = {
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME,
        VK_KHR_SHADER_CLOCK_EXTENSION_NAME,
        VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME,
    };
    for (const char* ext : req_exts) {
        if (!has_extension(avail_exts, ext)) {
            if (err) *err = std::string("Missing required Vulkan device extension: ") + ext;
            shutdown();
            return Q4Status::VK_EXTENSION_MISSING;
        }
    }

    // Resolve compute queue family (prefer compute-capable family; pure compute if available, else first compute)
    uint32_t qf_count = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, qfs.data());
    compute_qfam_ = UINT32_MAX;
    for (uint32_t i = 0u; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
            compute_qfam_ = i;
            break;
        }
    }
    if (compute_qfam_ == UINT32_MAX) {
        if (err) *err = "No compute-capable Vulkan queue family found";
        shutdown();
        return Q4Status::VK_INIT_FAILED;
    }

    // Phase 2A Slice 4A: Probe for dedicated SDMA transfer queue family (TRANSFER && !GRAPHICS && !COMPUTE),
    // else secondary pure-compute family, else fallback to compute_qfam_.
    transfer_qfam_      = compute_qfam_;
    has_async_transfer_ = false;
    has_dedicated_sdma_ = false;
    for (uint32_t i = 0u; i < qf_count; ++i) {
        const VkQueueFlags fl = qfs[i].queueFlags;
        if ((fl & VK_QUEUE_TRANSFER_BIT) != 0u &&
            (fl & VK_QUEUE_GRAPHICS_BIT) == 0u &&
            (fl & VK_QUEUE_COMPUTE_BIT) == 0u &&
            qfs[i].queueCount > 0u) {
            transfer_qfam_      = i;
            has_async_transfer_ = true;
            has_dedicated_sdma_ = true;
            break;
        }
    }
    if (!has_async_transfer_) {
        for (uint32_t i = 0u; i < qf_count; ++i) {
            const VkQueueFlags fl = qfs[i].queueFlags;
            if (i != compute_qfam_ &&
                (fl & VK_QUEUE_TRANSFER_BIT) != 0u &&
                (fl & VK_QUEUE_GRAPHICS_BIT) == 0u &&
                qfs[i].queueCount > 0u) {
                transfer_qfam_      = i;
                has_async_transfer_ = true;
                break;
            }
        }
    }

    // Resolve VRAM / GTT_STAGING (!AMD_UC) / M_REBAR (AMD_COHERENT | AMD_UC) memory types
    const Q4Status mt_st = resolve_memory_types(err);
    if (!is_ok(mt_st)) {
        shutdown();
        return mt_st;
    }

    // Feature chain for Vulkan 1.3/1.4 + CoopMat + ExecProps + ShaderClock + AMD Coherent Memory
    VkPhysicalDeviceCoherentMemoryFeaturesAMD amd_coh{};
    amd_coh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD;
    amd_coh.deviceCoherentMemory = VK_TRUE;

    VkPhysicalDeviceShaderClockFeaturesKHR clock_feat{};
    clock_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
    clock_feat.pNext = &amd_coh;
    clock_feat.shaderSubgroupClock = VK_TRUE;
    clock_feat.shaderDeviceClock = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
    coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coop_feat.pNext = &clock_feat;
    coop_feat.cooperativeMatrix = VK_TRUE;

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat{};
    exec_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    exec_feat.pNext = &coop_feat;
    exec_feat.pipelineExecutableInfo = VK_TRUE;

    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    v13.pNext = &exec_feat;
    v13.synchronization2 = VK_TRUE;
    v13.subgroupSizeControl = VK_TRUE;
    v13.computeFullSubgroups = VK_TRUE;

    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.pNext = &v13;
    v12.shaderFloat16 = VK_TRUE;
    v12.shaderInt8 = VK_TRUE;
    v12.storageBuffer8BitAccess = VK_TRUE;
    v12.bufferDeviceAddress = VK_TRUE;
    v12.vulkanMemoryModel = VK_TRUE;
    v12.vulkanMemoryModelDeviceScope = VK_TRUE;
    v12.timelineSemaphore = VK_TRUE;

    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    v11.pNext = &v12;
    v11.storageBuffer16BitAccess = VK_TRUE;
    v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &v11;
    f2.features.shaderInt16 = VK_TRUE;
    f2.features.shaderInt64 = VK_TRUE;

    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qcis[2]{};
    uint32_t qci_count = 1u;
    qcis[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qcis[0].queueFamilyIndex = compute_qfam_;
    qcis[0].queueCount = 1u;
    qcis[0].pQueuePriorities = &q_prio;
    if (has_async_transfer_ && transfer_qfam_ != compute_qfam_) {
        qcis[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qcis[1].queueFamilyIndex = transfer_qfam_;
        qcis[1].queueCount = 1u;
        qcis[1].pQueuePriorities = &q_prio;
        qci_count = 2u;
    }

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f2;
    dci.queueCreateInfoCount = qci_count;
    dci.pQueueCreateInfos = qcis;
    dci.enabledExtensionCount = static_cast<uint32_t>(req_exts.size());
    dci.ppEnabledExtensionNames = req_exts.data();

    if (vkCreateDevice(phys_, &dci, nullptr, &device_) != VK_SUCCESS) {
        if (err) *err = "vkCreateDevice failed";
        shutdown();
        return Q4Status::VK_INIT_FAILED;
    }

    has_timeline_semaphore_ = true;
    vkGetDeviceQueue(device_, compute_qfam_, 0u, &compute_queue_);
    if (has_async_transfer_ && transfer_qfam_ != compute_qfam_) {
        vkGetDeviceQueue(device_, transfer_qfam_, 0u, &transfer_queue_);
    } else {
        transfer_queue_ = compute_queue_;
    }

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = compute_qfam_;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        if (err) *err = "vkCreateCommandPool failed";
        shutdown();
        return Q4Status::VK_INIT_FAILED;
    }
    if (has_async_transfer_ && transfer_qfam_ != compute_qfam_) {
        VkCommandPoolCreateInfo tcpci{};
        tcpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        tcpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        tcpci.queueFamilyIndex = transfer_qfam_;
        if (vkCreateCommandPool(device_, &tcpci, nullptr, &transfer_cmd_pool_) != VK_SUCCESS) {
            if (err) *err = "vkCreateCommandPool (transfer) failed";
            shutdown();
            return Q4Status::VK_INIT_FAILED;
        }
    }

    // Unconditional <= 5.0 ms startup ACO self-test hook (§4.2)
    if (cfg.run_startup_selftest) {
        StartupSelftestVkHandles sh{};
        sh.phys = phys_;
        sh.device = device_;
        sh.compute_queue = compute_queue_;
        sh.compute_qfam = compute_qfam_;
        sh.spv_dir = cfg.spv_dir;

        const Q4Status st = qwen4::run_startup_selftest(sh, &selftest_report_, nullptr);
        if (!is_ok(st)) {
            if (err) {
                *err = std::string("Startup ACO selftest failed: ") + q4_status_name(st);
            }
            shutdown();
            return st;
        }
    }

    return Q4Status::OK;
}

Q4Status VkContext::create_bda_buffer(uint64_t size_bytes,
                                      VkBufferUsageFlags usage,
                                      uint32_t mem_type_idx,
                                      bool map_host,
                                      VkBuffer* out_buf,
                                      VkDeviceMemory* out_mem,
                                      VkDeviceAddress* out_bda,
                                      void** out_mapped,
                                      std::string* err, bool share_transfer) const {
    if (!is_initialized() || size_bytes == 0ULL || !out_buf || !out_mem || !out_bda) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (mem_type_idx >= mem_props_.memoryTypeCount) {
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }

    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    *out_bda = 0u;
    if (out_mapped) *out_mapped = nullptr;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = static_cast<VkDeviceSize>(size_bytes);
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const uint32_t families[] = {compute_qfam_, transfer_qfam_};
    if (share_transfer && has_async_transfer_ && compute_qfam_ != transfer_qfam_) {
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices = families;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device_, &bci, nullptr, &buf) != VK_SUCCESS) {
        if (err) *err = "vkCreateBuffer failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device_, buf, &mr);
    if ((mr.memoryTypeBits & (1u << mem_type_idx)) == 0u) {
        vkDestroyBuffer(device_, buf, nullptr);
        if (err) *err = "Requested memoryTypeIndex is not compatible with VkBuffer requirements";
        return Q4Status::VK_MEMTYPE_NOT_FOUND;
    }

    VkMemoryAllocateFlagsInfo afi{};
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &afi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mem_type_idx;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(device_, &mai, nullptr, &mem) != VK_SUCCESS) {
        vkDestroyBuffer(device_, buf, nullptr);
        if (err) *err = "vkAllocateMemory failed";
        return Q4Status::OUT_OF_MEMORY;
    }

    if (vkBindBufferMemory(device_, buf, mem, 0u) != VK_SUCCESS) {
        vkDestroyBuffer(device_, buf, nullptr);
        vkFreeMemory(device_, mem, nullptr);
        if (err) *err = "vkBindBufferMemory failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    void* mapped = nullptr;
    if (map_host) {
        if (vkMapMemory(device_, mem, 0u, static_cast<VkDeviceSize>(size_bytes), 0u, &mapped) != VK_SUCCESS) {
            vkDestroyBuffer(device_, buf, nullptr);
            vkFreeMemory(device_, mem, nullptr);
            if (err) *err = "vkMapMemory failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
    }

    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = buf;
    const VkDeviceAddress bda = vkGetBufferDeviceAddress(device_, &bdai);

    *out_buf = buf;
    *out_mem = mem;
    *out_bda = bda;
    if (out_mapped) *out_mapped = mapped;
    return Q4Status::OK;
}

Q4Status VkContext::copy_buffer_sync(VkBuffer src,
                                     uint64_t src_offset,
                                     VkBuffer dst,
                                     uint64_t dst_offset,
                                     uint64_t bytes,
                                     std::string* err) const {
    if (!is_initialized() || src == VK_NULL_HANDLE || dst == VK_NULL_HANDLE || bytes == 0ULL) {
        return Q4Status::INVALID_ARGUMENT;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &cbai, &cmd) != VK_SUCCESS) {
        if (err) *err = "vkAllocateCommandBuffers failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(device_, &fci, nullptr, &fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(device_, cmd_pool_, 1u, &cmd);
        if (err) *err = "vkCreateFence failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    VkBufferCopy region{};
    region.srcOffset = static_cast<VkDeviceSize>(src_offset);
    region.dstOffset = static_cast<VkDeviceSize>(dst_offset);
    region.size = static_cast<VkDeviceSize>(bytes);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;

    Q4Status res = Q4Status::OK;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        res = Q4Status::VK_COMMAND_FAILED;
    } else {
        vkCmdCopyBuffer(cmd, src, dst, 1u, &region);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS ||
            vkQueueSubmit(compute_queue_, 1u, &si, fence) != VK_SUCCESS ||
            vkWaitForFences(device_, 1u, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) {
            res = Q4Status::VK_COMMAND_FAILED;
        }
    }

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, cmd_pool_, 1u, &cmd);
    if (!is_ok(res) && err) {
        *err = "copy_buffer_sync failed";
    }
    return res;
}

} // namespace qwen4::runtime
