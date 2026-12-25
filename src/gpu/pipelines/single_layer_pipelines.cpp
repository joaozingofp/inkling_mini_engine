#include "gpu/pipelines/single_layer_pipelines.h"

#include <cstdio>
#include <utility>

namespace qwen4 {

namespace {

std::string join_path(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    if (dir.back() == '/') return dir + file;
    return dir + "/" + file;
}

std::string dump_file(const std::string& isa_dump_dir, const std::string& name) {
    if (isa_dump_dir.empty()) return {};
    return join_path(isa_dump_dir, name + ".isa");
}

Q4IsaAuditThresholds make_base_thresholds(uint32_t max_vgprs,
                                          uint32_t max_lds_bytes,
                                          uint32_t min_waves_per_simd) {
    Q4IsaAuditThresholds t{};
    t.max_vgprs            = max_vgprs;
    t.max_sgprs            = 106u;
    t.max_lds_bytes        = max_lds_bytes;
    t.min_waves_per_simd   = min_waves_per_simd;
    t.max_spilled_vgprs    = 0u;
    t.max_spilled_sgprs    = 0u;
    t.max_scratch_bytes    = 0u;
    t.require_wave32       = true;
    t.forbid_shader_cycles = true;
    return t;
}

void destroy_entry(VkDevice device, Q4PipelineEntry& e) noexcept {
    if (e.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, e.pipeline, nullptr);
        e.pipeline = VK_NULL_HANDLE;
    }
    if (e.layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, e.layout, nullptr);
        e.layout = VK_NULL_HANDLE;
    }
    e.audit = {};
}

} // namespace

SingleLayerPipelines::~SingleLayerPipelines() {
    destroy();
}

void SingleLayerPipelines::destroy() noexcept {
    if (device_ == VK_NULL_HANDLE) {
        initialized_ = false;
        audit_reports_.clear();
        return;
    }

    auto destroy_family = [&](auto& arr) {
        for (auto& e : arr) destroy_entry(device_, e);
    };

    // Shared
    destroy_entry(device_, hc_pre_mix_rebar_merge_);
    destroy_entry(device_, hc_post_mixer_pre_moe_);
    destroy_family(hc_wup_combine_nvfp4_);
    destroy_family(dense_nvfp4_gemv_);
    destroy_family(router_fp16_gemv_q4_);
    destroy_entry(device_, router_top8_ert_dispatch_main_);
    destroy_entry(device_, router_top8_ert_dispatch_mtp_);
    destroy_family(moe_nvfp4_gate_up_swiglu_q4_);
    destroy_family(moe_nvfp4_down_proj_q4_);

    // Slice A
    destroy_family(gdn_inproj_nvfp4_);
    destroy_entry(device_, gdn_conv1d_silu_l2norm_);
    destroy_entry(device_, gated_deltanet_decode_);
    destroy_entry(device_, gated_deltanet_rollback_commit_);
    destroy_entry(device_, engram_l1_poll_wait_);
    destroy_entry(device_, engram_l1_gate_conv_fuse_);

    // Slice B + Prefill
    destroy_family(qsa_qkv_idx_nvfp4_);
    destroy_entry(device_, qsa_rope_kv_nvfp4_append_);
    destroy_entry(device_, qsa_indexer_score_hist_);
    for (auto& entry : qsa_multi_) destroy_entry(device_, entry);
    destroy_entry(device_, qsa_indexer_top512_select_);
    destroy_entry(device_, qsa_sparse_attn_nvfp4_);
    destroy_entry(device_, qsa_splitk_lse_reduce_);
    destroy_entry(device_, prefill_fa2_hd256_fp16_);
    destroy_entry(device_, prefill_fa2_hd256_nvfp4_);

    // Milestone 1G Slice 2 & 4: Planar Q8_0_BLK32 Dense, Fused HC W_up & Shared Expert families
    destroy_family(dense_q8_gemv_);
    destroy_family(hc_wup_combine_q8_);
    destroy_family(gdn_inproj_q8_);
    destroy_family(qsa_qkv_idx_q8_);
    destroy_family(shared_expert_q8_gate_up_swiglu_q4_);
    destroy_family(shared_expert_q8_down_proj_q4_);

    if (prefill_fa2_ds_layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, prefill_fa2_ds_layout_, nullptr);
        prefill_fa2_ds_layout_ = VK_NULL_HANDLE;
    }

    audit_reports_.clear();
    device_ = VK_NULL_HANDLE;
    initialized_ = false;
}

bool SingleLayerPipelines::all_isa_audits_passed() const noexcept {
    if (!initialized_ || audit_reports_.empty()) return false;
    for (const auto& r : audit_reports_) {
        if (r.passed == 0u || r.fail_flags != ISA_FAIL_NONE) {
            return false;
        }
    }
    return true;
}

Q4Status SingleLayerPipelines::build_bda_entry(const PipelineCompiler& compiler,
                                               const std::string& spv_path,
                                               const std::string& name,
                                               uint32_t pc_bytes,
                                               const Q4IsaAuditThresholds& thresholds,
                                               Q4PipelineEntry* out_entry,
                                               const VkSpecializationInfo* spec_info,
                                               const std::string& isa_dump_dir) {
    Q4Status st = compiler.create_bda_pipeline_layout(pc_bytes, &out_entry->layout);
    if (!is_ok(st)) {
        return st;
    }
    st = compiler.create_compute_pipeline_wave32(spv_path,
                                                 name,
                                                 out_entry->layout,
                                                 thresholds,
                                                 &out_entry->pipeline,
                                                 &out_entry->audit,
                                                 spec_info,
                                                 dump_file(isa_dump_dir, name));
    audit_reports_.push_back(out_entry->audit);
    if (!is_ok(st)) {
        std::fprintf(stderr,
                     "[SingleLayerPipelines] ISA audit FAILED for %s: VGPR=%u SGPR=%u SpillV=%u SpillS=%u Scratch=%u LDS=%u Waves=%u Cycles=%u FailFlags=0x%x\n",
                     name.c_str(),
                     out_entry->audit.vgprs_used,
                     out_entry->audit.sgprs_used,
                     out_entry->audit.spilled_vgprs,
                     out_entry->audit.spilled_sgprs,
                     out_entry->audit.scratch_bytes,
                     out_entry->audit.lds_bytes,
                     out_entry->audit.waves_per_simd,
                     out_entry->audit.hw_reg_shader_cycles_count,
                     out_entry->audit.fail_flags);
        return st;
    }
    return Q4Status::OK;
}

Q4Status SingleLayerPipelines::init(VkDevice device,
                                    const std::string& shader_dir,
                                    const std::string& isa_dump_dir) {
    if (device == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }
    destroy();
    device_ = device;
    audit_reports_.clear();
    audit_reports_.reserve(22u);

    PipelineCompiler compiler(device_);
    if (!compiler.has_executable_properties()) {
        destroy();
        return Q4Status::VK_EXTENSION_MISSING;
    }

    auto spv = [&](const char* filename) {
        return join_path(shader_dir, filename);
    };

    // Helper: compile SPEC_M in {0=dynamic, 1..N-1} family for a GEMV/MoE shader
    auto build_spec_m_family = [&](const char* spv_file,
                                   const char* base_name,
                                   uint32_t pc_bytes,
                                   const Q4IsaAuditThresholds& thresh_m012,
                                   const Q4IsaAuditThresholds& thresh_m3,
                                   auto& out_arr) -> Q4Status {
        const uint32_t max_sm = static_cast<uint32_t>(out_arr.size() - 1u);
        VkSpecializationMapEntry map_entry{};
        map_entry.constantID = 0u;
        map_entry.offset     = 0u;
        map_entry.size       = sizeof(uint32_t);
        for (uint32_t sm = 0u; sm <= max_sm; ++sm) {
            VkSpecializationInfo si{};
            si.mapEntryCount = 1u;
            si.pMapEntries   = &map_entry;
            si.dataSize      = sizeof(uint32_t);
            si.pData         = &sm;
            const std::string label = (sm == 0u) ? std::string(base_name)
                                                 : (std::string(base_name) + "_m" + std::to_string(sm));
            const Q4IsaAuditThresholds& th = (sm >= 3u) ? thresh_m3 : thresh_m012;
            const Q4Status rc = build_bda_entry(
                compiler, spv(spv_file), label, pc_bytes, th, &out_arr[sm], &si, isa_dump_dir);
            if (!is_ok(rc)) return rc;
        }
        return Q4Status::OK;
    };

    Q4Status st = Q4Status::OK;

    // ------------------------------------------------------------------------
    // 1. SHARED PIPELINES (8 shaders; SPEC_M in {0,1,2,3} for GEMV/MoE)
    // ------------------------------------------------------------------------
    {
        auto t = make_base_thresholds(64u, 1024u, 8u);
        st = build_bda_entry(compiler, spv("hc_pre_mix_rebar_merge.spv"),
                             "hc_pre_mix_rebar_merge", sizeof(PcHcPreMixRebarMerge),
                             t, &hc_pre_mix_rebar_merge_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 1024u, 8u);
        st = build_bda_entry(compiler, spv("hc_post_mixer_pre_moe.spv"),
                             "hc_post_mixer_pre_moe", sizeof(PcHcPostMixerPreMoe),
                             t, &hc_post_mixer_pre_moe_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 0u, 16u);
        t.min_pk_fma_f16 = 1u;
        t.min_load_b128  = 1u;
        auto t3 = make_base_thresholds(96u, 0u, 8u);
        t3.min_pk_fma_f16 = 1u;
        t3.min_load_b128  = 1u;
        st = build_spec_m_family("hc_wup_combine_nvfp4.spv", "hc_wup_combine_nvfp4",
                                 sizeof(PcHcWupCombineNvfp4), t, t3, hc_wup_combine_nvfp4_);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 1024u, 16u);
        t.min_pk_fma_f16 = 1u;
        t.min_load_b128  = 1u;
        auto t3 = make_base_thresholds(96u, 1024u, 8u);
        t3.min_pk_fma_f16 = 1u;
        t3.min_load_b128  = 1u;
        st = build_spec_m_family("dense_nvfp4_gemv.spv", "dense_nvfp4_gemv",
                                 sizeof(PcDenseNvfp4Gemv), t, t3, dense_nvfp4_gemv_);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 1024u, 16u);
        t.min_pk_fma_f16 = 1u;
        t.min_load_b128  = 1u;
        auto t3 = make_base_thresholds(96u, 1024u, 8u);
        t3.min_pk_fma_f16 = 1u;
        t3.min_load_b128  = 1u;
        st = build_spec_m_family("router_fp16_gemv_q4.spv", "router_fp16_gemv_q4",
                                 sizeof(PcRouterFp16Gemv), t, t3, router_fp16_gemv_q4_);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 2048u, 8u);
        VkSpecializationMapEntry map_entry{};
        map_entry.constantID = 0u;
        map_entry.offset     = 0u;
        map_entry.size       = sizeof(uint32_t);

        const uint32_t spec_main = 0u;
        VkSpecializationInfo si_main{};
        si_main.mapEntryCount = 1u;
        si_main.pMapEntries   = &map_entry;
        si_main.dataSize      = sizeof(uint32_t);
        si_main.pData         = &spec_main;
        st = build_bda_entry(compiler, spv("router_top8_ert_dispatch_q4.spv"),
                             "router_top8_ert_dispatch_main", sizeof(PcRouterTop8ErtDispatch),
                             t, &router_top8_ert_dispatch_main_, &si_main, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }

        const uint32_t spec_mtp = 1u;
        VkSpecializationInfo si_mtp{};
        si_mtp.mapEntryCount = 1u;
        si_mtp.pMapEntries   = &map_entry;
        si_mtp.dataSize      = sizeof(uint32_t);
        si_mtp.pData         = &spec_mtp;
        st = build_bda_entry(compiler, spv("router_top8_ert_dispatch_q4.spv"),
                             "router_top8_ert_dispatch_mtp", sizeof(PcRouterTop8ErtDispatch),
                             t, &router_top8_ert_dispatch_mtp_, &si_mtp, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 0u, 16u);
        t.min_pk_fma_f16 = 1u;
        t.min_load_b128  = 1u;
        st = build_spec_m_family("moe_nvfp4_gate_up_swiglu_q4.spv", "moe_nvfp4_gate_up_swiglu_q4",
                                 sizeof(PcMoeNvfp4GateUpSwiglu), t, t, moe_nvfp4_gate_up_swiglu_q4_);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 0u, 16u);
        t.min_pk_fma_f16       = 1u;
        t.min_load_b128        = 1u;
        t.forbid_global_atomic = true;
        st = build_spec_m_family("moe_nvfp4_down_proj_q4.spv", "moe_nvfp4_down_proj_q4",
                                 sizeof(PcMoeNvfp4DownProj), t, t, moe_nvfp4_down_proj_q4_);
        if (!is_ok(st)) { destroy(); return st; }
    }

    // ------------------------------------------------------------------------
    // 2. SLICE A PIPELINES — Gated DeltaNet + Entry-L1 PLE/Engram (6 shaders)
    // ------------------------------------------------------------------------
    {
        auto t = make_base_thresholds(96u, 0u, 8u);
        t.min_pk_fma_f16 = 1u;
        t.min_load_b128  = 1u;
        st = build_spec_m_family("gdn_inproj_nvfp4.spv", "gdn_inproj_nvfp4",
                                 sizeof(PcGdnInprojNvfp4), t, t, gdn_inproj_nvfp4_);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 1024u, 8u);
        st = build_bda_entry(compiler, spv("gdn_conv1d_silu_l2norm.spv"),
                             "gdn_conv1d_silu_l2norm", sizeof(PcGdnConv1dSiluL2norm),
                             t, &gdn_conv1d_silu_l2norm_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 1024u, 16u);
        t.min_load_b128  = 1u;
        t.min_store_b128 = 1u;
        t.min_fma_f32    = 1u;
        st = build_bda_entry(compiler, spv("gated_deltanet_decode.spv"),
                             "gated_deltanet_decode", sizeof(PcGatedDeltanetDecode),
                             t, &gated_deltanet_decode_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 0u, 16u);
        t.min_load_b128  = 1u;
        t.min_store_b128 = 1u;
        t.min_fma_f32    = 1u;
        st = build_bda_entry(compiler, spv("gated_deltanet_rollback_commit.spv"),
                             "gated_deltanet_rollback_commit", sizeof(PcGatedDeltanetRollbackCommit),
                             t, &gated_deltanet_rollback_commit_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(32u, 0u, 16u);
        st = build_bda_entry(compiler, spv("engram_l1_poll_wait.spv"),
                             "engram_l1_poll_wait", sizeof(PcEngramL1PollWait),
                             t, &engram_l1_poll_wait_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(80u, 1024u, 8u);
        st = build_bda_entry(compiler, spv("engram_l1_gate_conv_fuse.spv"),
                             "engram_l1_gate_conv_fuse", sizeof(PcEngramL1GateConvFuse),
                             t, &engram_l1_gate_conv_fuse_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }

    // ------------------------------------------------------------------------
    // 3. SLICE B PIPELINES — QSA Decode + Prefill FA-2 HD=256 (7 shaders, 8 pipelines)
    // ------------------------------------------------------------------------
    {
        auto t = make_base_thresholds(64u, 0u, 16u);
        t.min_pk_fma_f16 = 1u;
        t.min_load_b128  = 1u;
        auto t3 = make_base_thresholds(96u, 0u, 8u);
        t3.min_pk_fma_f16 = 1u;
        t3.min_load_b128  = 1u;
        st = build_spec_m_family("qsa_qkv_idx_nvfp4.spv", "qsa_qkv_idx_nvfp4",
                                 sizeof(PcQsaQkvIdxNvfp4), t, t3, qsa_qkv_idx_nvfp4_);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(96u, 1024u, 8u);
        st = build_bda_entry(compiler, spv("qsa_rope_kv_nvfp4_append.spv"),
                             "qsa_rope_kv_nvfp4_append", sizeof(PcQsaRopeKvNvfp4Append),
                             t, &qsa_rope_kv_nvfp4_append_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 8192u, 16u);
        t.min_load_b128 = 1u;
        st = build_bda_entry(compiler, spv("qsa_indexer_score_hist.spv"),
                             "qsa_indexer_score_hist", sizeof(PcQsaIndexerScoreHist),
                             t, &qsa_indexer_score_hist_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
        t.max_lds_bytes = 16384;
        for (uint32_t m : {3u, 4u}) {
            const VkSpecializationMapEntry map{3, 0, sizeof(m)};
            const VkSpecializationInfo spec{1, &map, sizeof(m), &m};
            st = build_bda_entry(compiler, spv("qsa_indexer_score_hist.spv"),
                                 "qsa_indexer_score_hist_m" + std::to_string(m),
                                 sizeof(PcQsaIndexerScoreHist), t, &qsa_multi_[m - 3], &spec, isa_dump_dir);
            if (!is_ok(st)) { destroy(); return st; }
        }
    }
    {
        auto t = make_base_thresholds(64u, 12288u, 16u);
        t.forbid_global_atomic = true;
        st = build_bda_entry(compiler, spv("qsa_indexer_top512_select.spv"),
                             "qsa_indexer_top512_select", sizeof(PcQsaIndexerTop512Select),
                             t, &qsa_indexer_top512_select_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(64u, 5120u, 16u);
        st = build_bda_entry(compiler, spv("qsa_sparse_attn_nvfp4.spv"),
                             "qsa_sparse_attn_nvfp4", sizeof(PcQsaSparseAttnNvfp4),
                             t, &qsa_sparse_attn_nvfp4_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }
    {
        auto t = make_base_thresholds(48u, 0u, 16u);
        t.forbid_global_atomic = true;
        st = build_bda_entry(compiler, spv("qsa_splitk_lse_reduce.spv"),
                             "qsa_splitk_lse_reduce", sizeof(PcQsaSplitkLseReduce),
                             t, &qsa_splitk_lse_reduce_, nullptr, isa_dump_dir);
        if (!is_ok(st)) { destroy(); return st; }
    }

    // Prefill FA-2 HD=256 (Set 0 bindings 0..3: Q, K, V, O + 32 B push constants; locked Br=64xBc=32, VGPR=128, Waves=8, LDS=23.0 KiB)
    {
        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            bindings[i].binding         = i;
            bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1u;
            bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 4u;
        dslci.pBindings    = bindings;
        if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &prefill_fa2_ds_layout_) != VK_SUCCESS) {
            destroy();
            return Q4Status::VK_PIPELINE_CREATE_FAILED;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset     = 0u;
        pcr.size       = sizeof(PcPrefillFa2Hd256);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1u;
        plci.pSetLayouts            = &prefill_fa2_ds_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges    = &pcr;

        if (vkCreatePipelineLayout(device_, &plci, nullptr, &prefill_fa2_hd256_fp16_.layout) != VK_SUCCESS ||
            vkCreatePipelineLayout(device_, &plci, nullptr, &prefill_fa2_hd256_nvfp4_.layout) != VK_SUCCESS) {
            destroy();
            return Q4Status::VK_PIPELINE_CREATE_FAILED;
        }

        auto t = make_base_thresholds(128u, 24576u, 8u);
        t.min_wmma          = 1u;
        t.forbid_ds_load_u16 = true;

        VkSpecializationMapEntry map_entry{};
        map_entry.constantID = 0u;
        map_entry.offset     = 0u;
        map_entry.size       = sizeof(uint32_t);

        const uint32_t kv_fp16 = 0u;
        VkSpecializationInfo si_fp16{};
        si_fp16.mapEntryCount = 1u;
        si_fp16.pMapEntries   = &map_entry;
        si_fp16.dataSize      = sizeof(uint32_t);
        si_fp16.pData         = &kv_fp16;
        st = compiler.create_compute_pipeline_wave32(spv("prefill_fa2_hd256.spv"),
                                                     "prefill_fa2_hd256_fp16",
                                                     prefill_fa2_hd256_fp16_.layout,
                                                     t,
                                                     &prefill_fa2_hd256_fp16_.pipeline,
                                                     &prefill_fa2_hd256_fp16_.audit,
                                                     &si_fp16,
                                                     dump_file(isa_dump_dir, "prefill_fa2_hd256_fp16"));
        audit_reports_.push_back(prefill_fa2_hd256_fp16_.audit);
        if (!is_ok(st)) { destroy(); return st; }

        const uint32_t kv_nvfp4 = 1u;
        VkSpecializationInfo si_nvfp4{};
        si_nvfp4.mapEntryCount = 1u;
        si_nvfp4.pMapEntries   = &map_entry;
        si_nvfp4.dataSize      = sizeof(uint32_t);
        si_nvfp4.pData         = &kv_nvfp4;
        st = compiler.create_compute_pipeline_wave32(spv("prefill_fa2_hd256.spv"),
                                                     "prefill_fa2_hd256_nvfp4",
                                                     prefill_fa2_hd256_nvfp4_.layout,
                                                     t,
                                                     &prefill_fa2_hd256_nvfp4_.pipeline,
                                                     &prefill_fa2_hd256_nvfp4_.audit,
                                                     &si_nvfp4,
                                                     dump_file(isa_dump_dir, "prefill_fa2_hd256_nvfp4"));
        audit_reports_.push_back(prefill_fa2_hd256_nvfp4_.audit);
        if (!is_ok(st)) { destroy(); return st; }
    }

    // ------------------------------------------------------------------------
    // 4. MILESTONE 1G SLICE 2 — Planar Q8_0_BLK32 Dense & Shared Expert (5 shaders x 4 SPEC_M)
    //    Strict RDNA 3 / ACO ISA gates:
    //      SPEC_M=1: <= 64 VGPR (>= 16 waves/SIMD32), 0 B LDS, 0 spills, 0 scratch, 0 cyc
    //      SPEC_M=2,3: <= 72 VGPR (>= 14 waves/SIMD32), 0 B LDS, 0 spills, 0 scratch, 0 cyc
    // ------------------------------------------------------------------------
    {
        auto build_q8_spec_m_family = [&](const char* spv_file,
                                          const char* base_name,
                                          uint32_t pc_bytes,
                                          bool forbid_atomic,
                                          auto& out_arr,
                                          uint32_t max_lds = 0u) -> Q4Status {
            const uint32_t max_sm = static_cast<uint32_t>(out_arr.size() - 1u);
            VkSpecializationMapEntry map_entry{};
            map_entry.constantID = 0u;
            map_entry.offset     = 0u;
            map_entry.size       = sizeof(uint32_t);
            for (uint32_t sm = 0u; sm <= max_sm; ++sm) {
                VkSpecializationInfo si{};
                si.mapEntryCount = 1u;
                si.pMapEntries   = &map_entry;
                si.dataSize      = sizeof(uint32_t);
                si.pData         = &sm;
                const std::string label = (sm == 0u) ? std::string(base_name)
                                                     : (std::string(base_name) + "_m" + std::to_string(sm));
                Q4IsaAuditThresholds th = (sm >= 1u && sm <= 4u)
                    ? make_base_thresholds(/*max_vgprs=*/64u, /*max_lds=*/max_lds, /*min_waves=*/16u)
                    : make_base_thresholds(/*max_vgprs=*/80u, /*max_lds=*/max_lds, /*min_waves=*/12u);
                th.min_load_b128        = 1u;
                th.forbid_global_atomic = forbid_atomic;
                const Q4Status rc = build_bda_entry(
                    compiler, spv(spv_file), label, pc_bytes, th, &out_arr[sm], &si, isa_dump_dir);
                if (!is_ok(rc)) return rc;
            }
            return Q4Status::OK;
        };

        st = build_q8_spec_m_family("dense_q8_gemv.spv", "dense_q8_gemv",
                                    sizeof(PcDenseNvfp4Gemv), false, dense_q8_gemv_, /*max_lds=*/1024u);
        if (!is_ok(st)) { destroy(); return st; }

        // Milestone 1G Slice 4 / Slice 8: Fused HC W_up [8192, 256] Q8_0_BLK32 + Sigmoid + 4-Stream Combine
        // Strict ACO gate across SPEC_M in {0..3}: <= 64 VGPR / 16 waves; SPEC_M=4: <= 80 VGPR / >= 12 waves.
        {
            VkSpecializationMapEntry map_entry{};
            map_entry.constantID = 0u;
            map_entry.offset     = 0u;
            map_entry.size       = sizeof(uint32_t);
            for (uint32_t sm = 0u; sm <= 4u; ++sm) {
                VkSpecializationInfo si{};
                si.mapEntryCount = 1u;
                si.pMapEntries   = &map_entry;
                si.dataSize      = sizeof(uint32_t);
                si.pData         = &sm;
                const std::string label = (sm == 0u) ? std::string("hc_wup_combine_q8")
                                                     : ("hc_wup_combine_q8_m" + std::to_string(sm));
                auto th = make_base_thresholds(/*max_vgprs=*/64u, /*max_lds=*/1024u, /*min_waves=*/16u);
                th.min_load_b128 = 1u;
                st = build_bda_entry(compiler, spv("hc_wup_combine_q8.spv"), label,
                                     sizeof(PcHcWupCombineNvfp4), th, &hc_wup_combine_q8_[sm], &si, isa_dump_dir);
                if (!is_ok(st)) { destroy(); return st; }
            }
        }

        st = build_q8_spec_m_family("gdn_inproj_q8.spv", "gdn_inproj_q8",
                                    sizeof(PcGdnInprojNvfp4), false, gdn_inproj_q8_);
        if (!is_ok(st)) { destroy(); return st; }

        st = build_q8_spec_m_family("qsa_qkv_idx_q8.spv", "qsa_qkv_idx_q8",
                                    sizeof(PcQsaQkvIdxNvfp4), false, qsa_qkv_idx_q8_);
        if (!is_ok(st)) { destroy(); return st; }

        st = build_q8_spec_m_family("shared_expert_q8_gate_up_swiglu_q4.spv", "shared_expert_q8_gate_up_swiglu_q4",
                                    sizeof(PcSharedExpertQ8GateUpSwiglu), false, shared_expert_q8_gate_up_swiglu_q4_);
        if (!is_ok(st)) { destroy(); return st; }

        st = build_q8_spec_m_family("shared_expert_q8_down_proj_q4.spv", "shared_expert_q8_down_proj_q4",
                                    sizeof(PcSharedExpertQ8DownProj), true, shared_expert_q8_down_proj_q4_);
        if (!is_ok(st)) { destroy(); return st; }
    }

    initialized_ = true;
    return Q4Status::OK;
}

} // namespace qwen4
