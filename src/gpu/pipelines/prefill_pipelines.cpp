#include "gpu/pipelines/prefill_pipelines.h"

#include <cstdio>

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

Q4IsaAuditThresholds make_prefill_thresholds(uint32_t max_vgprs,
                                             uint32_t max_lds_bytes,
                                             uint32_t min_waves_per_simd,
                                             uint32_t min_wmma = 0u) {
    Q4IsaAuditThresholds t{};
    t.max_vgprs            = max_vgprs;
    t.max_sgprs            = 108u;
    t.max_lds_bytes        = max_lds_bytes;
    t.min_waves_per_simd   = min_waves_per_simd;
    t.max_spilled_vgprs    = 0u;
    t.max_spilled_sgprs    = 0u;
    t.max_scratch_bytes    = 0u;
    t.min_wmma             = min_wmma;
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

PrefillPipelines::~PrefillPipelines() {
    shutdown();
}

void PrefillPipelines::shutdown() noexcept {
    if (device_ == VK_NULL_HANDLE) {
        initialized_ = false;
        audit_reports_.clear();
        return;
    }

    destroy_entry(device_, prefill_q8_wmma_);
    destroy_entry(device_, prefill_q8_wmma_m32_);
    destroy_entry(device_, prefill_nvfp4_wmma_);
    destroy_entry(device_, prefill_q3_wmma_);
    destroy_entry(device_, prefill_nvfp4_wmma_m32_);
    destroy_entry(device_, prefill_q3_wmma_m32_);
    destroy_entry(device_, gdn_conv1d_prefill_);
    destroy_entry(device_, gdn_prefill_wy32_);
    destroy_entry(device_, hc_prefill_ops_);
    destroy_entry(device_, ple_prefill_gate_conv_);

    // Slice 2: QSA Prefill
    destroy_entry(device_, qsa_rope_kv_nvfp4_prefill_);
    destroy_entry(device_, qsa_indexer_prefill_score_hist_);
    destroy_entry(device_, qsa_indexer_prefill_top512_);
    destroy_entry(device_, qsa_sparse_prefill_nvfp4_);
    destroy_entry(device_, qsa_gate_apply_prefill_);
    destroy_entry(device_, prefill_fa2_hd256_nvfp4_);
    if (prefill_fa2_ds_layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, prefill_fa2_ds_layout_, nullptr);
        prefill_fa2_ds_layout_ = VK_NULL_HANDLE;
    }

    // Slice 3: Utility & MoE Aux
    destroy_entry(device_, prefill_fp16_gemm_);
    destroy_entry(device_, prefill_moe_aux_);

    audit_reports_.clear();
    initialized_ = false;
    device_      = VK_NULL_HANDLE;
}

bool PrefillPipelines::all_isa_audits_passed() const noexcept {
    if (audit_reports_.empty()) return false;
    for (const auto& r : audit_reports_) {
        if (r.passed == 0u) return false;
    }
    return true;
}

Q4Status PrefillPipelines::build_bda_entry(const PipelineCompiler& compiler,
                                           const std::string& spv_path,
                                           const std::string& name,
                                           uint32_t pc_bytes,
                                           const Q4IsaAuditThresholds& thresholds,
                                           Q4PipelineEntry* out_entry,
                                           const std::string& isa_dump_dir,
                                           const VkSpecializationInfo* spec_info) {
    Q4Status st = compiler.create_bda_pipeline_layout(pc_bytes, &out_entry->layout);
    if (!is_ok(st)) return st;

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
        const auto& r = out_entry->audit;
        std::fprintf(stderr,
                     "[PrefillPipelines] ISA/build fail on %s: wave=%u vgpr=%u sgpr=%u lds=%u spills=(%u,%u) scratch=%u waves=%u wmma=%u cyc=%u fail_flags=0x%x\n",
                     r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used, r.lds_bytes,
                     r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes, r.waves_per_simd,
                     r.wmma_count, r.hw_reg_shader_cycles_count, r.fail_flags);
    }
    return st;
}

Q4Status PrefillPipelines::init(VkDevice device,
                                const std::string& shader_dir,
                                const std::string& isa_dump_dir) {
    if (device == VK_NULL_HANDLE) return Q4Status::INVALID_ARGUMENT;
    shutdown();
    device_ = device;
    audit_reports_.reserve(8u);

    PipelineCompiler compiler(device_);
    auto spv = [&](const char* fname) { return join_path(shader_dir, fname); };

    const auto th_wmma     = make_prefill_thresholds(128u, 32768u, 8u, 8u);
    const auto th_wmma_m32 = make_prefill_thresholds(128u, 24576u, 8u, 4u);
    const auto th_wy32     = make_prefill_thresholds(120u, 24576u, 8u, 0u);
    const auto th_aux      = make_prefill_thresholds(64u,  1024u,  16u, 0u);

    Q4Status st = Q4Status::OK;

    st = build_bda_entry(compiler, spv("prefill_q8_wmma.spv"), "prefill_q8_wmma",
                         sizeof(PcPrefillWmma), th_wmma, &prefill_q8_wmma_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("prefill_nvfp4_wmma.spv"), "prefill_nvfp4_wmma",
                         sizeof(PcPrefillWmma), th_wmma, &prefill_nvfp4_wmma_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("prefill_q3_wmma.spv"), "prefill_q3_wmma",
                         sizeof(PcPrefillWmma), th_wmma, &prefill_q3_wmma_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    // Slice 4A: SPEC_M_TILE = 32 specializations for Zipfian MoE small-M experts (M_e <= 32)
    {
        VkSpecializationMapEntry me{};
        me.constantID = 0u;
        me.offset     = 0u;
        me.size       = sizeof(uint32_t);
        const uint32_t m_tile_32 = 32u;
        VkSpecializationInfo si{};
        si.mapEntryCount = 1u;
        si.pMapEntries   = &me;
        si.dataSize      = sizeof(uint32_t);
        si.pData         = &m_tile_32;

        st = build_bda_entry(compiler, spv("prefill_q8_wmma.spv"), "prefill_q8_wmma_m32",
                             sizeof(PcPrefillWmma), th_wmma_m32, &prefill_q8_wmma_m32_, isa_dump_dir, &si);
        if (!is_ok(st)) { shutdown(); return st; }

        st = build_bda_entry(compiler, spv("prefill_nvfp4_wmma.spv"), "prefill_nvfp4_wmma_m32",
                             sizeof(PcPrefillWmma), th_wmma_m32, &prefill_nvfp4_wmma_m32_, isa_dump_dir, &si);
        if (!is_ok(st)) { shutdown(); return st; }

        st = build_bda_entry(compiler, spv("prefill_q3_wmma.spv"), "prefill_q3_wmma_m32",
                             sizeof(PcPrefillWmma), th_wmma_m32, &prefill_q3_wmma_m32_, isa_dump_dir, &si);
        if (!is_ok(st)) { shutdown(); return st; }
    }

    st = build_bda_entry(compiler, spv("gdn_conv1d_prefill.spv"), "gdn_conv1d_prefill",
                         sizeof(PcGdnConv1dPrefill), th_aux, &gdn_conv1d_prefill_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("gdn_prefill_wy32.spv"), "gdn_prefill_wy32",
                         sizeof(PcGdnPrefillWy32), th_wy32, &gdn_prefill_wy32_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("hc_prefill_ops.spv"), "hc_prefill_ops",
                         sizeof(PcHcPrefillOps), th_aux, &hc_prefill_ops_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("ple_prefill_gate_conv.spv"), "ple_prefill_gate_conv",
                         sizeof(PcPlePrefillGateConv), th_aux, &ple_prefill_gate_conv_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    // --- Slice 2: QSA Prefill Pipelines ---
    const auto th_qsa_aux    = make_prefill_thresholds(80u, 1024u,  12u, 0u);
    const auto th_qsa_idx_s1 = make_prefill_thresholds(80u, 16384u, 12u, 0u);
    const auto th_qsa_idx_s2 = make_prefill_thresholds(80u, 12288u, 12u, 0u);
    const auto th_qsa_sparse = make_prefill_thresholds(80u, 8192u,  12u, 0u);

    st = build_bda_entry(compiler, spv("qsa_rope_kv_nvfp4_prefill.spv"), "qsa_rope_kv_nvfp4_prefill",
                         sizeof(PcQsaRopeKvNvfp4Prefill), th_qsa_aux, &qsa_rope_kv_nvfp4_prefill_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("qsa_indexer_prefill_score_hist.spv"), "qsa_indexer_prefill_score_hist",
                         sizeof(PcQsaIndexerPrefillScoreHist), th_qsa_idx_s1, &qsa_indexer_prefill_score_hist_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("qsa_indexer_prefill_top512.spv"), "qsa_indexer_prefill_top512",
                         sizeof(PcQsaIndexerPrefillTop512), th_qsa_idx_s2, &qsa_indexer_prefill_top512_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("qsa_sparse_prefill_nvfp4.spv"), "qsa_sparse_prefill_nvfp4",
                         sizeof(PcQsaSparsePrefillNvfp4), th_qsa_sparse, &qsa_sparse_prefill_nvfp4_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("qsa_gate_apply_prefill.spv"), "qsa_gate_apply_prefill",
                         sizeof(PcQsaGateApplyPrefill), th_qsa_aux, &qsa_gate_apply_prefill_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    // Reuse existing prefill_fa2_hd256.spv (SPEC_KV_MODE = 1, native NVFP4 KV) verbatim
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
            shutdown();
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
        if (vkCreatePipelineLayout(device_, &plci, nullptr, &prefill_fa2_hd256_nvfp4_.layout) != VK_SUCCESS) {
            shutdown();
            return Q4Status::VK_PIPELINE_CREATE_FAILED;
        }

        auto th_fa2 = make_prefill_thresholds(128u, 24576u, 8u, 1u);
        th_fa2.forbid_ds_load_u16 = true;

        VkSpecializationMapEntry map_entry{};
        map_entry.constantID = 0u;
        map_entry.offset     = 0u;
        map_entry.size       = sizeof(uint32_t);
        const uint32_t kv_nvfp4 = 1u;
        VkSpecializationInfo si{};
        si.mapEntryCount = 1u;
        si.pMapEntries   = &map_entry;
        si.dataSize      = sizeof(uint32_t);
        si.pData         = &kv_nvfp4;

        st = compiler.create_compute_pipeline_wave32(spv("prefill_fa2_hd256.spv"),
                                                     "prefill_fa2_hd256_nvfp4",
                                                     prefill_fa2_hd256_nvfp4_.layout,
                                                     th_fa2,
                                                     &prefill_fa2_hd256_nvfp4_.pipeline,
                                                     &prefill_fa2_hd256_nvfp4_.audit,
                                                     &si,
                                                     dump_file(isa_dump_dir, "prefill_fa2_hd256_nvfp4"));
        audit_reports_.push_back(prefill_fa2_hd256_nvfp4_.audit);
        if (!is_ok(st)) {
            const auto& r = prefill_fa2_hd256_nvfp4_.audit;
            std::fprintf(stderr,
                         "[PrefillPipelines] ISA/build fail on %s: wave=%u vgpr=%u sgpr=%u lds=%u spills=(%u,%u) scratch=%u waves=%u wmma=%u cyc=%u fail_flags=0x%x\n",
                         r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used, r.lds_bytes,
                         r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes, r.waves_per_simd,
                         r.wmma_count, r.hw_reg_shader_cycles_count, r.fail_flags);
            shutdown();
            return st;
        }
    }

    // --- Slice 3/4B: Utility & MoE Aux Pipelines ---
    const auto th_fp16_wmma = make_prefill_thresholds(112u, 16384u, 8u, 4u);
    st = build_bda_entry(compiler, spv("prefill_fp16_gemm.spv"), "prefill_fp16_gemm",
                         sizeof(PcPrefillFp16Gemm), th_fp16_wmma, &prefill_fp16_gemm_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    st = build_bda_entry(compiler, spv("prefill_moe_aux.spv"), "prefill_moe_aux",
                         sizeof(PcPrefillMoeAux), th_aux, &prefill_moe_aux_, isa_dump_dir);
    if (!is_ok(st)) { shutdown(); return st; }

    initialized_ = true;
    return Q4Status::OK;
}

} // namespace qwen4
