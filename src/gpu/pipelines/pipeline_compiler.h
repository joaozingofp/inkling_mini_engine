#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/isa_audit_abi.h"

namespace qwen4 {

// ============================================================================
// Forced-Wave32 Compute Pipeline Compiler & Live ACO ISA Auditor
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §0.1, §4.1, §4.2
// Enforces: Wave32 full subgroups, Spills==0, Scratch==0, HW_REG_SHADER_CYCLES==0
// ============================================================================

class PipelineCompiler {
public:
    explicit PipelineCompiler(VkDevice device);

    bool has_executable_properties() const noexcept;

    Q4Status create_bda_pipeline_layout(uint32_t push_constant_bytes,
                                        VkPipelineLayout* out_layout) const;

    Q4Status create_compute_pipeline_wave32(const std::string& spv_path,
                                            const std::string& pipeline_name,
                                            VkPipelineLayout layout,
                                            const Q4IsaAuditThresholds& thresholds,
                                            VkPipeline* out_pipeline,
                                            Q4IsaAuditReport* out_report = nullptr,
                                            const VkSpecializationInfo* spec_info = nullptr,
                                            const std::string& isa_dump_path = {}) const;

    Q4Status create_compute_pipeline_wave32_words(const uint32_t* spv_words,
                                                  size_t word_count,
                                                  const std::string& pipeline_name,
                                                  VkPipelineLayout layout,
                                                  const Q4IsaAuditThresholds& thresholds,
                                                  VkPipeline* out_pipeline,
                                                  Q4IsaAuditReport* out_report = nullptr,
                                                  const VkSpecializationInfo* spec_info = nullptr,
                                                  const std::string& isa_dump_path = {}) const;

    Q4Status audit_pipeline_isa(VkPipeline pipeline,
                                const std::string& pipeline_name,
                                const Q4IsaAuditThresholds& thresholds,
                                Q4IsaAuditReport* out_report,
                                const std::string& isa_dump_path = {}) const;

    static Q4Status load_spirv_file(const std::string& spv_path,
                                    std::vector<uint32_t>* out_words);

private:
    VkDevice device_ = VK_NULL_HANDLE;
    PFN_vkGetPipelineExecutablePropertiesKHR pfn_get_exec_props_ = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pfn_get_exec_stats_ = nullptr;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfn_get_exec_ir_ = nullptr;
};

} // namespace qwen4
