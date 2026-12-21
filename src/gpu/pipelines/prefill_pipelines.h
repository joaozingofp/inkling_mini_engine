#pragma once

#include <vulkan/vulkan.h>

#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/isa_audit_abi.h"
#include "qwen4/push_constants_2a.h"
#include "gpu/pipelines/pipeline_compiler.h"
#include "gpu/pipelines/single_layer_pipelines.h"

namespace qwen4 {

// ============================================================================
// Phase 2A Slice 1: Standalone Prefill Compute Pipelines
// Completely decoupled from SingleLayerPipelines / DecodeGraphPipelines to
// guarantee 0-ULP decode preservation.
// ============================================================================

class PrefillPipelines {
public:
    PrefillPipelines() = default;
    ~PrefillPipelines();

    PrefillPipelines(const PrefillPipelines&) = delete;
    PrefillPipelines& operator=(const PrefillPipelines&) = delete;

    Q4Status init(VkDevice device,
                  const std::string& shader_dir = QWEN4_SHADER_DIR,
                  const std::string& isa_dump_dir = {});

    void shutdown() noexcept;
    void destroy() noexcept { shutdown(); }

    bool is_initialized() const noexcept { return initialized_; }

    const Q4PipelineEntry& prefill_q8_wmma()       const noexcept { return prefill_q8_wmma_; }
    const Q4PipelineEntry& prefill_q8_wmma_m32()   const noexcept { return prefill_q8_wmma_m32_; }
    const Q4PipelineEntry& prefill_nvfp4_wmma()    const noexcept { return prefill_nvfp4_wmma_; }
    const Q4PipelineEntry& prefill_q3_wmma()       const noexcept { return prefill_q3_wmma_; }
    const Q4PipelineEntry& prefill_nvfp4_wmma_m32() const noexcept { return prefill_nvfp4_wmma_m32_; }
    const Q4PipelineEntry& prefill_q3_wmma_m32()    const noexcept { return prefill_q3_wmma_m32_; }
    const Q4PipelineEntry& gdn_conv1d_prefill()    const noexcept { return gdn_conv1d_prefill_; }
    const Q4PipelineEntry& gdn_prefill_wy32()      const noexcept { return gdn_prefill_wy32_; }
    const Q4PipelineEntry& hc_prefill_ops()        const noexcept { return hc_prefill_ops_; }
    const Q4PipelineEntry& ple_prefill_gate_conv() const noexcept { return ple_prefill_gate_conv_; }

    // --- Slice 2: QSA Long-Prefill Pipelines ---
    const Q4PipelineEntry& qsa_rope_kv_nvfp4_prefill()      const noexcept { return qsa_rope_kv_nvfp4_prefill_; }
    const Q4PipelineEntry& qsa_indexer_prefill_score_hist() const noexcept { return qsa_indexer_prefill_score_hist_; }
    const Q4PipelineEntry& qsa_indexer_prefill_top512()     const noexcept { return qsa_indexer_prefill_top512_; }
    const Q4PipelineEntry& qsa_sparse_prefill_nvfp4()       const noexcept { return qsa_sparse_prefill_nvfp4_; }
    const Q4PipelineEntry& qsa_gate_apply_prefill()         const noexcept { return qsa_gate_apply_prefill_; }
    const Q4PipelineEntry& prefill_fa2_hd256_nvfp4()        const noexcept { return prefill_fa2_hd256_nvfp4_; }
    VkDescriptorSetLayout  prefill_fa2_ds_layout()          const noexcept { return prefill_fa2_ds_layout_; }

    // --- Slice 3: Utility & MoE Aux Pipelines ---
    const Q4PipelineEntry& prefill_fp16_gemm()              const noexcept { return prefill_fp16_gemm_; }
    const Q4PipelineEntry& prefill_moe_aux()                const noexcept { return prefill_moe_aux_; }

    const std::vector<Q4IsaAuditReport>& audit_reports() const noexcept { return audit_reports_; }
    bool all_isa_audits_passed() const noexcept;

private:
    Q4Status build_bda_entry(const PipelineCompiler& compiler,
                             const std::string& spv_path,
                             const std::string& name,
                             uint32_t pc_bytes,
                             const Q4IsaAuditThresholds& thresholds,
                             Q4PipelineEntry* out_entry,
                             const std::string& isa_dump_dir = {},
                             const VkSpecializationInfo* spec_info = nullptr);

    VkDevice device_ = VK_NULL_HANDLE;
    bool initialized_ = false;

    Q4PipelineEntry prefill_q8_wmma_{};
    Q4PipelineEntry prefill_q8_wmma_m32_{};
    Q4PipelineEntry prefill_nvfp4_wmma_{};
    Q4PipelineEntry prefill_q3_wmma_{};
    Q4PipelineEntry prefill_nvfp4_wmma_m32_{};
    Q4PipelineEntry prefill_q3_wmma_m32_{};
    Q4PipelineEntry gdn_conv1d_prefill_{};
    Q4PipelineEntry gdn_prefill_wy32_{};
    Q4PipelineEntry hc_prefill_ops_{};
    Q4PipelineEntry ple_prefill_gate_conv_{};

    // Slice 2: QSA Prefill
    Q4PipelineEntry qsa_rope_kv_nvfp4_prefill_{};
    Q4PipelineEntry qsa_indexer_prefill_score_hist_{};
    Q4PipelineEntry qsa_indexer_prefill_top512_{};
    Q4PipelineEntry qsa_sparse_prefill_nvfp4_{};
    Q4PipelineEntry qsa_gate_apply_prefill_{};
    Q4PipelineEntry prefill_fa2_hd256_nvfp4_{};
    VkDescriptorSetLayout prefill_fa2_ds_layout_ = VK_NULL_HANDLE;

    // Slice 3: Utility & MoE Aux
    Q4PipelineEntry prefill_fp16_gemm_{};
    Q4PipelineEntry prefill_moe_aux_{};

    std::vector<Q4IsaAuditReport> audit_reports_{};
};

} // namespace qwen4
