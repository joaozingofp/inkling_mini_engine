#include "pipeline_compiler.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace qwen4 {

namespace {

uint64_t find_stat_u64(const std::vector<VkPipelineExecutableStatisticKHR>& stats,
                       const char* name) noexcept {
    for (const auto& s : stats) {
        if (std::strcmp(s.name, name) == 0) {
            if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
                return s.value.u64;
            }
            if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
                return s.value.i64 > 0 ? static_cast<uint64_t>(s.value.i64) : 0u;
            }
            if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR) {
                return s.value.b32 ? 1u : 0u;
            }
        }
    }
    return 0u;
}

uint32_t count_substr(const std::string& haystack, const char* needle) noexcept {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0u) return 0u;
    uint32_t count = 0u;
    size_t pos = 0u;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += nlen;
    }
    return count;
}

} // namespace

PipelineCompiler::PipelineCompiler(VkDevice device) : device_(device) {
    if (device_ != VK_NULL_HANDLE) {
        pfn_get_exec_props_ = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
            vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
        pfn_get_exec_stats_ = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
            vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
        pfn_get_exec_ir_ = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
            vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
    }
}

bool PipelineCompiler::has_executable_properties() const noexcept {
    return device_ != VK_NULL_HANDLE &&
           pfn_get_exec_props_ != nullptr &&
           pfn_get_exec_stats_ != nullptr &&
           pfn_get_exec_ir_ != nullptr;
}

Q4Status PipelineCompiler::load_spirv_file(const std::string& spv_path,
                                           std::vector<uint32_t>* out_words) {
    if (out_words == nullptr || spv_path.empty()) {
        return Q4Status::INVALID_ARGUMENT;
    }
    std::ifstream f(spv_path, std::ios::binary | std::ios::ate);
    if (!f) {
        return Q4Status::VK_SHADER_LOAD_FAILED;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        return Q4Status::VK_SHADER_LOAD_FAILED;
    }
    f.seekg(0);
    out_words->resize(static_cast<size_t>(sz) / 4u);
    if (!f.read(reinterpret_cast<char*>(out_words->data()), sz)) {
        out_words->clear();
        return Q4Status::VK_SHADER_LOAD_FAILED;
    }
    return Q4Status::OK;
}

Q4Status PipelineCompiler::create_bda_pipeline_layout(uint32_t push_constant_bytes,
                                                      VkPipelineLayout* out_layout) const {
    if (device_ == VK_NULL_HANDLE || out_layout == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }
    *out_layout = VK_NULL_HANDLE;
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0u;
    pcr.size = push_constant_bytes;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 0u;
    plci.pSetLayouts = nullptr;
    plci.pushConstantRangeCount = push_constant_bytes > 0u ? 1u : 0u;
    plci.pPushConstantRanges = push_constant_bytes > 0u ? &pcr : nullptr;

    if (vkCreatePipelineLayout(device_, &plci, nullptr, out_layout) != VK_SUCCESS) {
        return Q4Status::VK_PIPELINE_CREATE_FAILED;
    }
    return Q4Status::OK;
}

Q4Status PipelineCompiler::create_compute_pipeline_wave32(
    const std::string& spv_path,
    const std::string& pipeline_name,
    VkPipelineLayout layout,
    const Q4IsaAuditThresholds& thresholds,
    VkPipeline* out_pipeline,
    Q4IsaAuditReport* out_report,
    const VkSpecializationInfo* spec_info,
    const std::string& isa_dump_path) const {
    std::vector<uint32_t> words;
    Q4Status st = load_spirv_file(spv_path, &words);
    if (!is_ok(st)) {
        return st;
    }
    return create_compute_pipeline_wave32_words(words.data(),
                                                words.size(),
                                                pipeline_name,
                                                layout,
                                                thresholds,
                                                out_pipeline,
                                                out_report,
                                                spec_info,
                                                isa_dump_path);
}

Q4Status PipelineCompiler::create_compute_pipeline_wave32_words(
    const uint32_t* spv_words,
    size_t word_count,
    const std::string& pipeline_name,
    VkPipelineLayout layout,
    const Q4IsaAuditThresholds& thresholds,
    VkPipeline* out_pipeline,
    Q4IsaAuditReport* out_report,
    const VkSpecializationInfo* spec_info,
    const std::string& isa_dump_path) const {
    if (device_ == VK_NULL_HANDLE || spv_words == nullptr || word_count == 0u ||
        layout == VK_NULL_HANDLE || out_pipeline == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }
    *out_pipeline = VK_NULL_HANDLE;

    if (!has_executable_properties()) {
        return Q4Status::VK_EXTENSION_MISSING;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = word_count * sizeof(uint32_t);
    smci.pCode = spv_words;

    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &module) != VK_SUCCESS) {
        return Q4Status::VK_SHADER_LOAD_FAILED;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
    req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req_sg.requiredSubgroupSize = kAcoRequiredWaveSize;

    VkComputePipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.pNext = &req_sg;
    pci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = module;
    pci.stage.pName = "main";
    pci.stage.pSpecializationInfo = spec_info;
    pci.layout = layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1u, &pci, nullptr, &pipeline);
    vkDestroyShaderModule(device_, module, nullptr);
    if (res != VK_SUCCESS || pipeline == VK_NULL_HANDLE) {
        return Q4Status::VK_PIPELINE_CREATE_FAILED;
    }

    Q4IsaAuditReport local_report{};
    Q4IsaAuditReport* rep = (out_report != nullptr) ? out_report : &local_report;
    const Q4Status audit_st = audit_pipeline_isa(pipeline, pipeline_name, thresholds, rep, isa_dump_path);
    if (!is_ok(audit_st)) {
        vkDestroyPipeline(device_, pipeline, nullptr);
        return audit_st;
    }

    *out_pipeline = pipeline;
    return Q4Status::OK;
}

Q4Status PipelineCompiler::audit_pipeline_isa(VkPipeline pipeline,
                                              const std::string& pipeline_name,
                                              const Q4IsaAuditThresholds& thresholds,
                                              Q4IsaAuditReport* out_report,
                                              const std::string& isa_dump_path) const {
    if (device_ == VK_NULL_HANDLE || pipeline == VK_NULL_HANDLE || out_report == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (!has_executable_properties()) {
        return Q4Status::VK_EXTENSION_MISSING;
    }

    std::memset(out_report, 0, sizeof(*out_report));
    std::snprintf(out_report->pipeline_name, sizeof(out_report->pipeline_name), "%s", pipeline_name.c_str());

    VkPipelineInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pi.pipeline = pipeline;

    uint32_t exec_count = 0u;
    if (pfn_get_exec_props_(device_, &pi, &exec_count, nullptr) != VK_SUCCESS || exec_count == 0u) {
        return Q4Status::ISA_AUDIT_FAILED;
    }
    std::vector<VkPipelineExecutablePropertiesKHR> props(exec_count);
    for (auto& p : props) {
        p.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    }
    if (pfn_get_exec_props_(device_, &pi, &exec_count, props.data()) != VK_SUCCESS) {
        return Q4Status::ISA_AUDIT_FAILED;
    }

    // Aggregate across executables (compute pipelines have 1 executable)
    uint32_t combined_fail_flags = ISA_FAIL_NONE;
    for (uint32_t i = 0u; i < exec_count; ++i) {
        VkPipelineExecutableInfoKHR ei{};
        ei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        ei.pipeline = pipeline;
        ei.executableIndex = i;

        uint32_t stat_count = 0u;
        if (pfn_get_exec_stats_(device_, &ei, &stat_count, nullptr) != VK_SUCCESS) {
            return Q4Status::ISA_AUDIT_FAILED;
        }
        std::vector<VkPipelineExecutableStatisticKHR> stats(stat_count);
        for (auto& s : stats) {
            s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        }
        if (stat_count > 0u && pfn_get_exec_stats_(device_, &ei, &stat_count, stats.data()) != VK_SUCCESS) {
            return Q4Status::ISA_AUDIT_FAILED;
        }

        const uint64_t vgprs   = find_stat_u64(stats, "VGPRs");
        const uint64_t sgprs   = find_stat_u64(stats, "SGPRs");
        const uint64_t pre_s   = find_stat_u64(stats, "Pre-Sched SGPRs");
        const uint64_t spill_v = find_stat_u64(stats, "Spilled VGPRs");
        const uint64_t spill_s = find_stat_u64(stats, "Spilled SGPRs");
        const uint64_t scratch = find_stat_u64(stats, "Scratch size");
        const uint64_t lds     = find_stat_u64(stats, "LDS size");
        const uint64_t waves   = find_stat_u64(stats, "Subgroups per SIMD");
        const uint64_t code_sz = find_stat_u64(stats, "Code size");

        // On gfx1102, RADV always allocates the fixed 108-SGPR file; Pre-Sched SGPRs is live SGPR pressure.
        const uint64_t live_sgpr = (pre_s > 0u) ? pre_s : sgprs;

        uint32_t ir_count = 0u;
        if (pfn_get_exec_ir_(device_, &ei, &ir_count, nullptr) != VK_SUCCESS) {
            return Q4Status::ISA_AUDIT_FAILED;
        }
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(ir_count);
        for (auto& ir : irs) {
            ir.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        }
        if (ir_count > 0u && pfn_get_exec_ir_(device_, &ei, &ir_count, irs.data()) != VK_SUCCESS) {
            return Q4Status::ISA_AUDIT_FAILED;
        }

        std::string asm_txt;
        for (auto& ir : irs) {
            if (ir.isText && ir.dataSize > 0u && std::strstr(ir.name, "Assembly") != nullptr) {
                asm_txt.assign(ir.dataSize, '\0');
                ir.pData = asm_txt.data();
                if (pfn_get_exec_ir_(device_, &ei, &ir_count, irs.data()) == VK_SUCCESS) {
                    while (!asm_txt.empty() && asm_txt.back() == '\0') {
                        asm_txt.pop_back();
                    }
                    if (!isa_dump_path.empty()) {
                        std::ofstream out(isa_dump_path);
                        out << asm_txt;
                    }
                }
                break;
            }
        }

        Q4IsaAuditReport exec_rep{};
        std::snprintf(exec_rep.pipeline_name, sizeof(exec_rep.pipeline_name), "%s", pipeline_name.c_str());
        exec_rep.subgroup_size = props[i].subgroupSize;
        exec_rep.vgprs_used    = static_cast<uint32_t>(vgprs);
        exec_rep.sgprs_used    = static_cast<uint32_t>(live_sgpr);
        exec_rep.spilled_vgprs = static_cast<uint32_t>(spill_v);
        exec_rep.spilled_sgprs = static_cast<uint32_t>(spill_s);
        exec_rep.scratch_bytes = static_cast<uint32_t>(scratch);
        exec_rep.lds_bytes     = static_cast<uint32_t>(lds);
        exec_rep.waves_per_simd = static_cast<uint32_t>(waves);
        exec_rep.code_bytes    = static_cast<uint32_t>(code_sz);

        exec_rep.hw_reg_shader_cycles_count = count_substr(asm_txt, "HW_REG_SHADER_CYCLES");
        exec_rep.wmma_count                 = count_substr(asm_txt, "v_wmma_f32_16x16x16_f16");
        exec_rep.pk_fma_f16_count           = count_substr(asm_txt, "v_pk_fma_f16") +
                                              count_substr(asm_txt, "v_pk_fmac_f16");
        exec_rep.fma_f32_count              = count_substr(asm_txt, "v_fma_f32") +
                                              count_substr(asm_txt, "v_fmac_f32") +
                                              count_substr(asm_txt, "v_dual_fmac_f32") +
                                              count_substr(asm_txt, "v_dual_fmaak_f32") +
                                              count_substr(asm_txt, "v_fma_mix_f32");
        exec_rep.load_b128_count            = count_substr(asm_txt, "global_load_b128") +
                                              count_substr(asm_txt, "buffer_load_b128");
        exec_rep.store_b128_count           = count_substr(asm_txt, "global_store_b128") +
                                              count_substr(asm_txt, "buffer_store_b128");
        exec_rep.global_atomic_count        = count_substr(asm_txt, "global_atomic");
        exec_rep.ds_load_u16_count          = count_substr(asm_txt, "ds_load_u16");

        exec_rep.fail_flags = evaluate_isa_audit(exec_rep, thresholds);
        exec_rep.passed     = (exec_rep.fail_flags == ISA_FAIL_NONE) ? 1u : 0u;
        combined_fail_flags |= exec_rep.fail_flags;

        if (i == 0u) {
            *out_report = exec_rep;
        }
    }

    out_report->fail_flags = combined_fail_flags;
    out_report->passed     = (combined_fail_flags == ISA_FAIL_NONE) ? 1u : 0u;
    return (combined_fail_flags == ISA_FAIL_NONE) ? Q4Status::OK : Q4Status::ISA_AUDIT_FAILED;
}

} // namespace qwen4
