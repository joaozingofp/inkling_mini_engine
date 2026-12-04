#include <immintrin.h>
#include <vulkan/vulkan.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#define VK_CHECK(x) do { VkResult e=(x); if(e!=VK_SUCCESS){fprintf(stderr,"VK %d line %d\n",(int)e,__LINE__);exit(1);} } while(0)
static double now_us() { return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<uint32_t> read_spv(const char* p) {
    std::ifstream f(p, std::ios::binary|std::ios::ate); size_t s=f.tellg(); f.seekg(0);
    std::vector<uint32_t> b(s/4); f.read((char*)b.data(), s); return b;
}

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO,nullptr,"rebar",0,nullptr,0,VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,nullptr,0,&ai};
    VkInstance inst; VK_CHECK(vkCreateInstance(&ici,nullptr,&inst));
    uint32_t dc=1; VkPhysicalDevice phys; VK_CHECK(vkEnumeratePhysicalDevices(inst,&dc,&phys));
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys,&mp);
    uint32_t qc=0; vkGetPhysicalDeviceQueueFamilyProperties(phys,&qc,nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qc); vkGetPhysicalDeviceQueueFamilyProperties(phys,&qc,qfs.data());
    uint32_t qf=0; for(uint32_t i=0;i<qc;++i) if(qfs[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qf=i;break;}

    const char* exts[] = {
        VK_KHR_SHADER_CLOCK_EXTENSION_NAME,
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME,
        VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME
    };
    VkPhysicalDeviceCoherentMemoryFeaturesAMD coh_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD,nullptr,VK_TRUE};
    VkPhysicalDeviceShaderClockFeaturesKHR cf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,&coh_feat,VK_TRUE,VK_TRUE};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR ef{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,&cf,VK_TRUE};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,&ef};
    v12.bufferDeviceAddress=VK_TRUE; v12.vulkanMemoryModel=VK_TRUE; v12.vulkanMemoryModelDeviceScope=VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v12};
    f2.features.shaderInt64=VK_TRUE;
    float pr=1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,nullptr,0,qf,1,&pr};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&f2,0,1,&qci,0,nullptr,3,exts};
    VkDevice dev; VK_CHECK(vkCreateDevice(phys,&dci,nullptr,&dev));
    VkQueue q; vkGetDeviceQueue(dev,qf,0,&q);
    VkCommandPool cp; VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,nullptr,VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,qf};
    VK_CHECK(vkCreateCommandPool(dev,&cpci,nullptr,&cp));
    VkCommandBuffer cmd; VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,nullptr,cp,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1};
    VK_CHECK(vkAllocateCommandBuffers(dev,&cbai,&cmd));
    VkFence fence; VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VK_CHECK(vkCreateFence(dev,&fci,nullptr,&fence));

    auto code = read_spv("phase0/build/rebar_poll_test.spv");
    VkShaderModule sm; VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,nullptr,0,code.size()*4,code.data()};
    VK_CHECK(vkCreateShaderModule(dev,&smci,nullptr,&sm));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT,0,32};
    VkPipelineLayout pl; VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,nullptr,0,0,nullptr,1,&pcr};
    VK_CHECK(vkCreatePipelineLayout(dev,&plci,nullptr,&pl));
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_COMPUTE_BIT,sm,"main",nullptr};
    pci.layout = pl;
    VkPipeline pipe; VK_CHECK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pci,nullptr,&pipe));
    vkDestroyShaderModule(dev,sm,nullptr);

    // Dump ISA to check glc / dlc / slc!
    auto pfnIR = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(dev,"vkGetPipelineExecutableInternalRepresentationsKHR");
    VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,nullptr,pipe,0};
    uint32_t ic=0; pfnIR(dev,&ei,&ic,nullptr);
    std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(ic,{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
    pfnIR(dev,&ei,&ic,irs.data());
    for (auto& ir : irs) {
        if (ir.isText && strstr(ir.name,"Assembly")) {
            std::string s(ir.dataSize,'\0'); ir.pData=s.data(); pfnIR(dev,&ei,&ic,irs.data());
            printf("=== rebar_poll_test.comp LIVE ACO ISA ===\n%s\n", s.c_str());
        }
    }

    auto make_b = [&](uint32_t mem_idx) {
        VkBuffer b; VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,nullptr,0,4096,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,VK_SHARING_MODE_EXCLUSIVE};
        VK_CHECK(vkCreateBuffer(dev,&bci,nullptr,&b));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,b,&mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,nullptr,VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,0};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,&afi,mr.size,mem_idx};
        VkDeviceMemory m; VK_CHECK(vkAllocateMemory(dev,&mai,nullptr,&m));
        VK_CHECK(vkBindBufferMemory(dev,b,m,0));
        void* p=nullptr; VK_CHECK(vkMapMemory(dev,m,0,4096,0,&p));
        VkBufferDeviceAddressInfo ai2{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,nullptr,b};
        VkDeviceAddress a = vkGetBufferDeviceAddress(dev,&ai2);
        return std::tuple<VkBuffer,VkDeviceMemory,void*,VkDeviceAddress>{b,m,p,a};
    };

    auto [ob, om, op, oa] = make_b(5); // GTT HOST_CACHED for result readback
    struct PC { uint64_t fa, oa; uint32_t target, ticks, maxp, mode; };

    // Test standard MemTypes (2,3,5) vs AMD DEVICE_COHERENT | DEVICE_UNCACHED MemTypes (8,9,10)!
    struct Case { uint32_t mt; const char* name; };
    Case cases[] = {
        {2,  "MemType[2]  GTT WC"},
        {3,  "MemType[3]  ReBAR DL+HV+HC"},
        {5,  "MemType[5]  GTT CACHED"},
        {8,  "MemType[8]  GTT WC + AMD_UC"},
        {9,  "MemType[9]  ReBAR  + AMD_UC"},
        {10, "MemType[10] GTT CA + AMD_UC"}
    };
    for (auto& c : cases) {
        auto [fb, fm, fp, fa] = make_b(c.mt);
        for (uint32_t mode : {0u, 1u}) {
            volatile uint32_t* fptr = (volatile uint32_t*)fp;
            *fptr = 0; _mm_sfence();
            memset(op, 0, 64);
            PC pc{fa, oa, 77u, 100u /*1 us @ 100MHz*/, 5000u /*5 ms cap*/, mode};
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkResetCommandBuffer(cmd,0));
            VK_CHECK(vkBeginCommandBuffer(cmd,&bi));
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
            vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
            vkCmdDispatch(cmd,1,1,1);
            VK_CHECK(vkEndCommandBuffer(cmd));

            VK_CHECK(vkResetFences(dev,1,&fence));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO,nullptr,0,nullptr,nullptr,1,&cmd};
            double t_sub = now_us();
            VK_CHECK(vkQueueSubmit(q,1,&si,fence));
            while (now_us() - t_sub < 500.0) { __builtin_ia32_pause(); } // wait 500 us so GPU is ALREADY spinning!
            *fptr = 77u;
            _mm_sfence();
            double t_set = now_us();
            VK_CHECK(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX));
            double t_end = now_us();
            uint32_t* out = (uint32_t*)op;
            printf("  %-26s mode=%u | seen=%2u polls=%4u gpu_us=%4u | wakeup_after_set=%.1f us -> %s\n",
                   c.name, mode, out[1], out[0], out[2], t_end - t_set,
                   (out[1] == 77u && out[0] < 4999u) ? "COHERENT PASS!" : "STALE L2 HANG!");
        }
        vkUnmapMemory(dev,fm); vkDestroyBuffer(dev,fb,nullptr); vkFreeMemory(dev,fm,nullptr);
    }

    vkUnmapMemory(dev,om); vkDestroyBuffer(dev,ob,nullptr); vkFreeMemory(dev,om,nullptr);
    vkDestroyFence(dev,fence,nullptr); vkDestroyPipeline(dev,pipe,nullptr); vkDestroyPipelineLayout(dev,pl,nullptr);
    vkDestroyCommandPool(dev,cp,nullptr); vkDestroyDevice(dev,nullptr); vkDestroyInstance(inst,nullptr);
    return 0;
}
