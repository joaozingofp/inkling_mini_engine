#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/isa_audit_abi.h"
#include "qwen4/push_constants_1c.h"
#include "gpu/pipelines/pipeline_compiler.h"

namespace qwen4 {

// ============================================================================
// Milestone 1C Single-Layer Compute Pipelines (Shared + Slice A + Slice B + Prefill)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §5.1–§5.3 & EMPIRICAL_BASELINE.md §8.5
//
// All pipelines are compiled with forced Wave32 and live ACO ISA audit assertions:
//   Spills == 0, Scratch == 0 B, HW_REG_SHADER_CYCLES == 0, exact VGPR/LDS/wave caps.
// ============================================================================

struct Q4PipelineEntry {
    VkPipelineLayout layout   = VK_NULL_HANDLE;
    VkPipeline       pipeline = VK_NULL_HANDLE;
    Q4IsaAuditReport audit{};
};

class SingleLayerPipelines {
public:
    SingleLayerPipelines() = default;
    ~SingleLayerPipelines();

    SingleLayerPipelines(const SingleLayerPipelines&) = delete;
    SingleLayerPipelines& operator=(const SingleLayerPipelines&) = delete;

    // Compile, validate, and live-audit all Milestone 1C compute pipelines from shader_dir.
    // If isa_dump_dir is non-empty, writes per-pipeline AMDGCN ACO assembly dumps there.
    Q4Status init(VkDevice device,
                  const std::string& shader_dir = QWEN4_SHADER_DIR,
                  const std::string& isa_dump_dir = {});

    void destroy() noexcept;

    bool is_initialized() const noexcept { return initialized_; }

    // --- Shared (8 shaders; SPEC_M in {0=dynamic, 1, 2, 3} for GEMV/MoE + SPEC_IS_MTP {0, 1}) ---
    const Q4PipelineEntry& hc_pre_mix_rebar_merge() const noexcept { return hc_pre_mix_rebar_merge_; }
    const Q4PipelineEntry& hc_post_mixer_pre_moe() const noexcept { return hc_post_mixer_pre_moe_; }
    const Q4PipelineEntry& hc_wup_combine_nvfp4(uint32_t spec_m = 0u) const noexcept {
        return hc_wup_combine_nvfp4_[spec_m <= 3u ? spec_m : 0u];
    }
    const Q4PipelineEntry& dense_nvfp4_gemv(uint32_t spec_m = 0u) const noexcept {
        return dense_nvfp4_gemv_[spec_m <= 3u ? spec_m : 0u];
    }
    const Q4PipelineEntry& router_fp16_gemv_q4(uint32_t spec_m = 0u) const noexcept {
        return router_fp16_gemv_q4_[spec_m <= 3u ? spec_m : 0u];
    }
    const Q4PipelineEntry& router_top8_ert_dispatch_main() const noexcept { return router_top8_ert_dispatch_main_; }
    const Q4PipelineEntry& router_top8_ert_dispatch_mtp() const noexcept { return router_top8_ert_dispatch_mtp_; }
    const Q4PipelineEntry& moe_nvfp4_gate_up_swiglu_q4(uint32_t spec_m = 0u) const noexcept {
        return moe_nvfp4_gate_up_swiglu_q4_[spec_m <= 4u ? spec_m : 0u];
    }
    const Q4PipelineEntry& moe_nvfp4_down_proj_q4(uint32_t spec_m = 0u) const noexcept {
        return moe_nvfp4_down_proj_q4_[spec_m <= 4u ? spec_m : 0u];
    }

    // --- Slice A: Gated DeltaNet + Entry-L1 PLE/Engram (6 shaders) ---
    const Q4PipelineEntry& gdn_inproj_nvfp4(uint32_t spec_m = 0u) const noexcept {
        return gdn_inproj_nvfp4_[spec_m <= 3u ? spec_m : 0u];
    }
    const Q4PipelineEntry& gdn_conv1d_silu_l2norm() const noexcept { return gdn_conv1d_silu_l2norm_; }
    const Q4PipelineEntry& gated_deltanet_decode() const noexcept { return gated_deltanet_decode_; }
    const Q4PipelineEntry& gated_deltanet_rollback_commit() const noexcept { return gated_deltanet_rollback_commit_; }
    const Q4PipelineEntry& engram_l1_poll_wait() const noexcept { return engram_l1_poll_wait_; }
    const Q4PipelineEntry& engram_l1_gate_conv_fuse() const noexcept { return engram_l1_gate_conv_fuse_; }

    // --- Slice B: QSA Decode + Prefill FA-2 HD=256 (7 shaders, 8 pipelines incl. FA-2 FP16/NVFP4) ---
    const Q4PipelineEntry& qsa_qkv_idx_nvfp4(uint32_t spec_m = 0u) const noexcept {
        return qsa_qkv_idx_nvfp4_[spec_m <= 3u ? spec_m : 0u];
    }
    const Q4PipelineEntry& qsa_rope_kv_nvfp4_append() const noexcept { return qsa_rope_kv_nvfp4_append_; }
    const Q4PipelineEntry& qsa_indexer_score_hist(unsigned m = 1) const noexcept {
        return m == 3 || m == 4 ? qsa_multi_[m - 3] : qsa_indexer_score_hist_;
    }
    const Q4PipelineEntry& qsa_indexer_top512_select() const noexcept { return qsa_indexer_top512_select_; }
    const Q4PipelineEntry& qsa_sparse_attn_nvfp4() const noexcept { return qsa_sparse_attn_nvfp4_; }
    const Q4PipelineEntry& qsa_splitk_lse_reduce() const noexcept { return qsa_splitk_lse_reduce_; }
    const Q4PipelineEntry& prefill_fa2_hd256_fp16() const noexcept { return prefill_fa2_hd256_fp16_; }
    const Q4PipelineEntry& prefill_fa2_hd256_nvfp4() const noexcept { return prefill_fa2_hd256_nvfp4_; }

    // --- Milestone 1G Slice 2 & 4 / Slice 8: Planar Q8_0_BLK32 Dense, Fused HC W_up & Shared Expert Pipelines (SPEC_M in {0..4}) ---
    const Q4PipelineEntry& dense_q8_gemv(uint32_t spec_m = 0u) const noexcept {
        return dense_q8_gemv_[spec_m <= 4u ? spec_m : 0u];
    }
    const Q4PipelineEntry& dense_q8_gemv_spec(uint32_t spec_m) const noexcept { return dense_q8_gemv(spec_m); }

    const Q4PipelineEntry& hc_wup_combine_q8(uint32_t spec_m = 0u) const noexcept {
        return hc_wup_combine_q8_[spec_m <= 4u ? spec_m : 0u];
    }
    const Q4PipelineEntry& hc_wup_combine_q8_spec(uint32_t spec_m) const noexcept { return hc_wup_combine_q8(spec_m); }

    const Q4PipelineEntry& gdn_inproj_q8(uint32_t spec_m = 0u) const noexcept {
        return gdn_inproj_q8_[spec_m <= 4u ? spec_m : 0u];
    }
    const Q4PipelineEntry& gdn_inproj_q8_spec(uint32_t spec_m) const noexcept { return gdn_inproj_q8(spec_m); }

    const Q4PipelineEntry& qsa_qkv_idx_q8(uint32_t spec_m = 0u) const noexcept {
        return qsa_qkv_idx_q8_[spec_m <= 4u ? spec_m : 0u];
    }
    const Q4PipelineEntry& qsa_qkv_idx_q8_spec(uint32_t spec_m) const noexcept { return qsa_qkv_idx_q8(spec_m); }

    const Q4PipelineEntry& shared_expert_q8_gate_up_swiglu_q4(uint32_t spec_m = 0u) const noexcept {
        return shared_expert_q8_gate_up_swiglu_q4_[spec_m <= 3u ? spec_m : 0u];
    }
    const Q4PipelineEntry& shared_expert_q8_gate_up_spec(uint32_t spec_m) const noexcept {
        return shared_expert_q8_gate_up_swiglu_q4(spec_m);
    }

    const Q4PipelineEntry& shared_expert_q8_down_proj_q4(uint32_t spec_m = 0u) const noexcept {
        return shared_expert_q8_down_proj_q4_[spec_m <= 3u ? spec_m : 0u];
    }
    const Q4PipelineEntry& shared_expert_q8_down_spec(uint32_t spec_m) const noexcept {
        return shared_expert_q8_down_proj_q4(spec_m);
    }

    // Set 0 descriptor set layout for prefill_fa2_hd256 (bindings 0..3: Q, K, V, O storage buffers)
    VkDescriptorSetLayout prefill_fa2_ds_layout() const noexcept { return prefill_fa2_ds_layout_; }

    // Collected live ACO ISA audit reports across all compiled 1C pipelines
    const std::vector<Q4IsaAuditReport>& audit_reports() const noexcept { return audit_reports_; }
    bool all_isa_audits_passed() const noexcept;

private:
    Q4Status build_bda_entry(const PipelineCompiler& compiler,
                             const std::string& spv_path,
                             const std::string& name,
                             uint32_t pc_bytes,
                             const Q4IsaAuditThresholds& thresholds,
                             Q4PipelineEntry* out_entry,
                             const VkSpecializationInfo* spec_info = nullptr,
                             const std::string& isa_dump_dir = {});

    VkDevice device_ = VK_NULL_HANDLE;
    bool initialized_ = false;
    VkDescriptorSetLayout prefill_fa2_ds_layout_ = VK_NULL_HANDLE;

    // Shared (array[4]: [0]=dynamic SPEC_M=0, [1..3]=SPEC_M=1..3)
    Q4PipelineEntry hc_pre_mix_rebar_merge_{};
    Q4PipelineEntry hc_post_mixer_pre_moe_{};
    std::array<Q4PipelineEntry, 4u> hc_wup_combine_nvfp4_{};
    std::array<Q4PipelineEntry, 4u> dense_nvfp4_gemv_{};
    std::array<Q4PipelineEntry, 4u> router_fp16_gemv_q4_{};
    Q4PipelineEntry router_top8_ert_dispatch_main_{};
    Q4PipelineEntry router_top8_ert_dispatch_mtp_{};
    std::array<Q4PipelineEntry, 5u> moe_nvfp4_gate_up_swiglu_q4_{};
    std::array<Q4PipelineEntry, 5u> moe_nvfp4_down_proj_q4_{};

    // Slice A
    std::array<Q4PipelineEntry, 4u> gdn_inproj_nvfp4_{};
    Q4PipelineEntry gdn_conv1d_silu_l2norm_{};
    Q4PipelineEntry gated_deltanet_decode_{};
    Q4PipelineEntry gated_deltanet_rollback_commit_{};
    Q4PipelineEntry engram_l1_poll_wait_{};
    Q4PipelineEntry engram_l1_gate_conv_fuse_{};

    // Slice B + Prefill
    std::array<Q4PipelineEntry, 4u> qsa_qkv_idx_nvfp4_{};
    Q4PipelineEntry qsa_rope_kv_nvfp4_append_{};
    Q4PipelineEntry qsa_indexer_score_hist_{};
    Q4PipelineEntry qsa_multi_[2]{};
    Q4PipelineEntry qsa_indexer_top512_select_{};
    Q4PipelineEntry qsa_sparse_attn_nvfp4_{};
    Q4PipelineEntry qsa_splitk_lse_reduce_{};
    Q4PipelineEntry prefill_fa2_hd256_fp16_{};
    Q4PipelineEntry prefill_fa2_hd256_nvfp4_{};

    // Milestone 1G Slice 2 & 4: Planar Q8_0_BLK32 Dense, Fused HC W_up & Shared Expert families
    std::array<Q4PipelineEntry, 5u> dense_q8_gemv_{};
    std::array<Q4PipelineEntry, 5u> hc_wup_combine_q8_{};
    std::array<Q4PipelineEntry, 5u> gdn_inproj_q8_{};
    std::array<Q4PipelineEntry, 5u> qsa_qkv_idx_q8_{};
    std::array<Q4PipelineEntry, 4u> shared_expert_q8_gate_up_swiglu_q4_{};
    std::array<Q4PipelineEntry, 4u> shared_expert_q8_down_proj_q4_{};

    std::vector<Q4IsaAuditReport> audit_reports_;
};

} // namespace qwen4
