#include "gpu/pipelines/decode_graph_pipelines.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "qwen4/routing_abi.h"

namespace qwen4 {

namespace {
constexpr uint32_t kStridePad64 = 1u << 30;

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

void cmd_compute_barrier(VkCommandBuffer cmd, bool include_indirect = false) {
    VkMemoryBarrier2 barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            (include_indirect ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : 0ULL);
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                            (include_indirect ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : 0ULL);

    VkDependencyInfo dep{};
    dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers    = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

template <typename PcT>
void cmd_dispatch(VkCommandBuffer cmd,
                  const Q4PipelineEntry& entry,
                  const PcT& pc,
                  uint32_t gx, uint32_t gy, uint32_t gz,
                  uint32_t& counter,
                  Q4DispatchProfileHook* prof = nullptr,
                  Q4KernelBucket bucket = Q4KernelBucket::OTHER) {
    const bool do_prof = (prof != nullptr && prof->query_pool != VK_NULL_HANDLE &&
                          prof->next_query + 2u <= prof->max_queries);
    uint32_t q0 = 0u;
    if (do_prof) {
        q0 = prof->next_query;
        prof->next_query += 2u;
        prof->buckets.push_back(bucket);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, prof->query_pool, q0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
    vkCmdPushConstants(cmd, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                       static_cast<uint32_t>(sizeof(PcT)), &pc);
    vkCmdDispatch(cmd, gx, gy, gz);
    if (do_prof) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, prof->query_pool, q0 + 1u);
    }
    ++counter;
}

template <typename PcT>
void cmd_dispatch_indirect(VkCommandBuffer cmd,
                           const Q4PipelineEntry& entry,
                           const PcT& pc,
                           VkBuffer indirect_buf,
                           VkDeviceSize indirect_base_offset,
                           Q4IndirectCmdSlot slot,
                           uint32_t& counter,
                           Q4DispatchProfileHook* prof = nullptr,
                           Q4KernelBucket bucket = Q4KernelBucket::OTHER) {
    const bool do_prof = (prof != nullptr && prof->query_pool != VK_NULL_HANDLE &&
                          prof->next_query + 2u <= prof->max_queries);
    uint32_t q0 = 0u;
    if (do_prof) {
        q0 = prof->next_query;
        prof->next_query += 2u;
        prof->buckets.push_back(bucket);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, prof->query_pool, q0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
    vkCmdPushConstants(cmd, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                       static_cast<uint32_t>(sizeof(PcT)), &pc);
    vkCmdDispatchIndirect(cmd, indirect_buf,
                          indirect_base_offset + static_cast<VkDeviceSize>(slot) * sizeof(Q4IndirectDispatchCmd));
    if (do_prof) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, prof->query_pool, q0 + 1u);
    }
    ++counter;
}

uint32_t gdn_layer_index(uint32_t layer_id) noexcept {
    // 3 GDN layers per 4-layer group: 0,1,2 -> 0,1,2; 4,5,6 -> 3,4,5; ...
    return (layer_id / 4u) * 3u + (layer_id % 4u);
}

uint32_t qsa_layer_index(uint32_t layer_id) noexcept {
    // QSA layers are L % 4 == 3: 3->0, 7->1, ..., 39->9
    return layer_id / 4u;
}

uint32_t dense_q8_grid_x(uint32_t n_dim, uint32_t k_dim) noexcept {
    if (k_dim == 256u) return (n_dim + 15u) / 16u;
    if (k_dim == 512u) return (n_dim + 7u) / 8u;
    return (n_dim + 3u) / 4u;
}

} // namespace

DecodeGraphPipelines::~DecodeGraphPipelines() {
    destroy();
}

void DecodeGraphPipelines::destroy() noexcept {
    if (device_ == VK_NULL_HANDLE) {
        initialized_ = false;
        audit_reports_.clear();
        return;
    }

    destroy_entry(device_, decode_indirect_setup_q4_);
    destroy_entry(device_, embed_hc_init_q4_);
    destroy_entry(device_, final_hc_collapse_q4_);
    for (auto& e : lm_head_q8_gemv_q4_) destroy_entry(device_, e);
    destroy_entry(device_, lm_head_argmax_topk_q4_);
    destroy_entry(device_, mtp_fusion_norm_q4_);
    destroy_entry(device_, gdn_conv_rollback_commit_);

    audit_reports_.clear();
    device_ = VK_NULL_HANDLE;
    initialized_ = false;
}

bool DecodeGraphPipelines::all_isa_audits_passed() const noexcept {
    if (!initialized_ || audit_reports_.empty()) return false;
    for (const auto& r : audit_reports_) {
        if (r.passed == 0u || r.fail_flags != ISA_FAIL_NONE) return false;
    }
    return true;
}

Q4Status DecodeGraphPipelines::build_bda_entry(const PipelineCompiler& compiler,
                                               const std::string& spv_path,
                                               const std::string& name,
                                               uint32_t pc_bytes,
                                               const Q4IsaAuditThresholds& thresholds,
                                               Q4PipelineEntry* out_entry,
                                               const std::string& isa_dump_dir,
                                               const VkSpecializationInfo* spec_info) {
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
                     "[DecodeGraphPipelines] ISA audit FAILED for %s: VGPR=%u SGPR=%u SpillV=%u SpillS=%u Scratch=%u LDS=%u Waves=%u Cycles=%u FailFlags=0x%x\n",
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

Q4Status DecodeGraphPipelines::init(VkDevice device,
                                    const std::string& shader_dir,
                                    const std::string& isa_dump_dir) {
    if (device == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }
    destroy();
    device_ = device;
    audit_reports_.clear();
    audit_reports_.reserve(7u);

    PipelineCompiler compiler(device_);
    if (!compiler.has_executable_properties()) {
        destroy();
        return Q4Status::VK_EXTENSION_MISSING;
    }

    auto spv = [&](const char* filename) {
        return join_path(shader_dir, filename);
    };

    auto fail = [&](Q4Status st) -> Q4Status {
        destroy();
        return st;
    };

    // 1. decode_indirect_setup_q4 (WG=32, grid=(1,1,1), <= 32 VGPR, 0 B LDS)
    {
        Q4Status st = build_bda_entry(
            compiler,
            spv("decode_indirect_setup_q4.spv"),
            "decode_indirect_setup_q4",
            sizeof(PcDecodeIndirectSetup),
            make_base_thresholds(/*max_vgprs=*/32u, /*max_lds=*/0u, /*min_waves=*/16u),
            &decode_indirect_setup_q4_, isa_dump_dir);
        if (!is_ok(st)) return fail(st);
    }

    // 2. embed_hc_init_q4 (WG=32, Ind (64,M,1), <= 24 VGPR, 0 B LDS)
    {
        Q4Status st = build_bda_entry(
            compiler,
            spv("embed_hc_init_q4.spv"),
            "embed_hc_init_q4",
            sizeof(PcEmbedHcInit),
            make_base_thresholds(/*max_vgprs=*/24u, /*max_lds=*/0u, /*min_waves=*/16u),
            &embed_hc_init_q4_, isa_dump_dir);
        if (!is_ok(st)) return fail(st);
    }

    // 3. final_hc_collapse_q4 (WG=256, grid=(1,1,1), <= 64 VGPR, <= 1024 B LDS)
    {
        Q4Status st = build_bda_entry(
            compiler,
            spv("final_hc_collapse_q4.spv"),
            "final_hc_collapse_q4",
            sizeof(PcFinalHcCollapse),
            make_base_thresholds(/*max_vgprs=*/64u, /*max_lds=*/1024u, /*min_waves=*/16u),
            &final_hc_collapse_q4_, isa_dump_dir);
        if (!is_ok(st)) return fail(st);
    }

    // 4. lm_head_q8_gemv_q4 (SPEC_M in {0=dynamic, 1, 2, 3}, WG=128, <= 64 VGPR, 0 B LDS, >= 16 waves)
    {
        VkSpecializationMapEntry map_entry{};
        map_entry.constantID = kSpecConstMId;
        map_entry.offset     = 0u;
        map_entry.size       = sizeof(uint32_t);
        for (uint32_t sm = 0u; sm <= kSpecMCount; ++sm) {
            VkSpecializationInfo si{};
            si.mapEntryCount = 1u;
            si.pMapEntries   = &map_entry;
            si.dataSize      = sizeof(uint32_t);
            si.pData         = &sm;
            const std::string label = (sm == 0u) ? "lm_head_q8_gemv_q4"
                                                 : ("lm_head_q8_gemv_q4_m" + std::to_string(sm));
            const Q4IsaAuditThresholds th = (sm == 4u)
                                                ? make_base_thresholds(/*max_vgprs=*/80u, /*max_lds=*/0u, /*min_waves=*/12u)
                                                : (sm == 3u)
                                                      ? make_base_thresholds(/*max_vgprs=*/96u, /*max_lds=*/0u, /*min_waves=*/8u)
                                                      : make_base_thresholds(/*max_vgprs=*/64u, /*max_lds=*/0u, /*min_waves=*/16u);
            Q4Status st = build_bda_entry(
                compiler,
                spv("lm_head_q8_gemv_q4.spv"),
                label,
                sizeof(PcLmHeadQ8Gemv),
                th,
                &lm_head_q8_gemv_q4_[sm], isa_dump_dir, &si);
            if (!is_ok(st)) return fail(st);
        }
    }

    // 5. lm_head_argmax_topk_q4 (WG=256, <= 32 VGPR, <= 4096 B LDS)
    {
        Q4Status st = build_bda_entry(
            compiler,
            spv("lm_head_argmax_topk_q4.spv"),
            "lm_head_argmax_topk_q4",
            sizeof(PcLmHeadArgmaxTopk),
            make_base_thresholds(/*max_vgprs=*/32u, /*max_lds=*/4096u, /*min_waves=*/16u),
            &lm_head_argmax_topk_q4_, isa_dump_dir);
        if (!is_ok(st)) return fail(st);
    }

    // 6. mtp_fusion_norm_q4 (WG=256, grid=(1,1,1), <= 64 VGPR, <= 1024 B LDS, 16 waves)
    {
        Q4Status st = build_bda_entry(
            compiler,
            spv("mtp_fusion_norm_q4.spv"),
            "mtp_fusion_norm_q4",
            sizeof(PcMtpFusionNorm),
            make_base_thresholds(/*max_vgprs=*/64u, /*max_lds=*/1024u, /*min_waves=*/16u),
            &mtp_fusion_norm_q4_, isa_dump_dir);
        if (!is_ok(st)) return fail(st);
    }

    // 7. gdn_conv_rollback_commit (WG=256, grid=(42,1,1), <= 32 VGPR, 0 B LDS)
    {
        Q4Status st = build_bda_entry(
            compiler,
            spv("gdn_conv_rollback_commit.spv"),
            "gdn_conv_rollback_commit",
            sizeof(PcGdnConvRollbackCommit),
            make_base_thresholds(/*max_vgprs=*/32u, /*max_lds=*/0u, /*min_waves=*/16u),
            &gdn_conv_rollback_commit_, isa_dump_dir);
        if (!is_ok(st)) return fail(st);
    }

    initialized_ = true;
    return Q4Status::OK;
}

// ============================================================================
// Pre-Recorded Command Buffer Template Builders (§6.2)
// ============================================================================

Q4Status DecodeGraphPipelines::record_preamble(VkCommandBuffer cmd,
                                               const Q4DecodeRuntimeBdas& rt,
                                               const Q4CbRecordParams& params,
                                               uint32_t* out_dispatches_recorded) const {
    if (!initialized_ || cmd == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }

    uint32_t dispatches = 0u;

    // 1. decode_indirect_setup_q4
    {
        PcDecodeIndirectSetup pc{};
        pc.rebar_bda           = rt.rebar_bda;
        pc.runtime_state_addr  = rt.runtime_state_bda;
        pc.indirect_block_addr = rt.indirect_block_bda;
        pc.vocab_size          = params.vocab_size;
        pc.qsa_num_splits      = params.qsa_num_splits;
        pc.lm_rows_per_wg      = 4u;
        pc.flags               = 0u;
        cmd_dispatch(cmd, decode_indirect_setup_q4_, pc, 1u, 1u, 1u, dispatches,
                     params.profile_hook, Q4KernelBucket::PREAMBLE);
        cmd_compute_barrier(cmd, /*include_indirect=*/true);
    }

    // 2. embed_hc_init_q4
    {
        PcEmbedHcInit pc{};
        pc.embed_in_addr      = rt.rebar_bda + 0x58F40ULL; // Q4RebarMailbox::host_embed_in
        pc.x_out_addr         = rt.x_stream_bda;
        pc.runtime_state_addr = params.use_indirect_m ? rt.runtime_state_bda : 0ULL;
        pc.active_m           = params.active_m;
        pc.hidden_dim         = kHiddenDim;
        pc.hc_streams         = 4u;
        pc.flags              = 0u;

        if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
            cmd_dispatch_indirect(cmd, embed_hc_init_q4_, pc,
                                  rt.indirect_block_buffer, rt.indirect_block_offset,
                                  IND_CMD_EMBED_HC_INIT, dispatches,
                                  params.profile_hook, Q4KernelBucket::PREAMBLE);
        } else {
            cmd_dispatch(cmd, embed_hc_init_q4_, pc, 64u, params.active_m, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::PREAMBLE);
        }
        cmd_compute_barrier(cmd);
    }

    if (out_dispatches_recorded != nullptr) {
        *out_dispatches_recorded = dispatches;
    }
    return Q4Status::OK;
}

Q4Status DecodeGraphPipelines::record_layer_range(VkCommandBuffer cmd,
                                                  const SingleLayerPipelines& p1c,
                                                  const Q4ModelWeightBdas& weights,
                                                  const Q4DecodeRuntimeBdas& rt,
                                                  const Q4CbRecordParams& params,
                                                  uint32_t layer_begin,
                                                  uint32_t layer_end,
                                                  uint32_t* out_dispatches_recorded) const {
    if (!initialized_ || !p1c.is_initialized() || cmd == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (layer_begin >= layer_end || layer_end > kNumLayers) {
        return Q4Status::INVALID_ARGUMENT;
    }

    uint32_t dispatches = 0u;
    const uint32_t m = std::clamp(params.active_m, 1u, 4u);
    const uint32_t spec_m = (m <= kSpecMCount) ? m : 0u;
    const uint32_t cur_buf = params.gdn_state_buf_idx & 1u;
    const uint32_t nxt_buf = cur_buf ^ 1u;
    const uint32_t active_kv = params.pos_base + m;
    const uint32_t num_blocks = (active_kv + 3u) >> 2;
    const bool     dyn_cb = params.use_static_cb_runtime_state;
    const uint64_t host_in_bda = dyn_cb ? (rt.rebar_bda + 0x58F00ULL) : 0ULL;

    for (uint32_t L = layer_begin; L < layer_end; ++L) {
        const Q4LayerWeightBdas& lw = weights.layers[L];
        const uint32_t plan_cur = L & 1u;
        const uint32_t plan_prv = plan_cur ^ 1u;
        const bool is_qsa = ((L % 4u) == 3u);

        // Only opt in when every HC producer and consumer supports padding.
        const bool q8_input = is_qsa
            ? lw.qsa_q_proj_is_q8 && lw.qsa_k_proj_is_q8 && lw.qsa_v_proj_is_q8 && lw.qsa_idx_qk_is_q8
            : lw.gdn_inproj_qkv_is_q8 && lw.gdn_inproj_z_is_q8;
        const uint32_t attn_pad = lw.attn_hc_wdown_is_q8 && lw.attn_hc_wup_is_q8 && q8_input ? kStridePad64 : 0u;
        const uint32_t mlp_pad = lw.mlp_hc_wdown_is_q8 && lw.mlp_hc_wup_is_q8 ? kStridePad64 : 0u;

        const bool do_l1_ple = (L == 1u && params.ple_enabled && lw.ple_key_proj_nib != 0ULL);

        // --- Entry-L1 PLE: close L0 MoE -> X_1 FIRST, then run PLE on X_1 ---
        if (do_l1_ple) {
            // 0. Close Layer 0 MoE into X_1 before Entry-L1 PLE (IMPLEMENTATION_PLAN §5.2 item 1a/5c)
            {
                PcHcPreMixRebarMerge pc{};
                pc.x_addr                  = rt.x_stream_bda;
                pc.prev_down_partials_addr = rt.moe_down_partials_bda;
                pc.prev_routing_plan_addr  = rt.routing_plan_bda[plan_prv];
                pc.prev_inj_addr           = rt.hc_inj_mlp_bda[plan_prv];
                pc.rebar_bda               = rt.rebar_bda;
                pc.watchdog_timeout_ticks  = params.moe_watchdog_ticks;
                pc.active_m                = m;
                pc.target_req_seq          = dyn_cb ? 0u : (params.base_moe_req_seq + 0u);
                pc.poll_backoff_ticks      = params.poll_backoff_ticks;
                pc.flags                   = HC_PRE_FLAG_MERGE_MOE | HC_PRE_FLAG_POLL_REBAR |
                                             (dyn_cb ? HC_PRE_FLAG_DYNAMIC_REQ_SEQ : 0u);
                pc.norm_eps                = 1e-6f;
                cmd_dispatch(cmd, p1c.hc_pre_mix_rebar_merge(), pc, 1u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::HC_PRE_MIX);
                cmd_compute_barrier(cmd);
            }
            // 1. engram_l1_poll_wait
            {
                PcEngramL1PollWait pc{};
                pc.cached_x = rt.ple_x_cached_bda;
                pc.active_m = m;
                pc.rebar_bda              = rt.rebar_bda;
                pc.watchdog_timeout_ticks = params.engram_watchdog_ticks;
                pc.target_engram_seq      = dyn_cb ? 0u : params.engram_target_seq;
                pc.poll_backoff_ticks     = params.poll_backoff_ticks;
                pc.layer_id               = 1u;
                pc.flags                  = dyn_cb ? ENGRAM_POLL_FLAG_DYNAMIC_STEP : ENGRAM_POLL_FLAG_NONE;
                cmd_dispatch(cmd, p1c.engram_l1_poll_wait(), pc, 1u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::ENGRAM_L1_POLL);
                cmd_compute_barrier(cmd);
            }
            {
                // 2. Separate L1 PLE key_proj [8192, 2048] and value_proj [2048, 2048]
                //    (2 dispatches uniform across M=1..4 via DENSE_FLAG_PLE_STRIDE_10240!)
                const uint64_t x_ple = rt.ple_x_cached_bda ? rt.ple_x_cached_bda : rt.rebar_bda + 0x10400ULL;
                {
                    PcDenseNvfp4Gemv pc{};
                    pc.x_addr       = x_ple;
                    pc.w_nib_addr   = lw.ple_key_proj_nib;
                    pc.w_scl_addr   = lw.ple_key_proj_scl;
                    pc.y_addr       = rt.ple_key_bda;
                    pc.bias_addr    = 0ULL;
                    pc.m_count      = m;
                    pc.n_dim        = 8192u;
                    pc.k_dim        = kHiddenDim;
                    pc.tensor_scale = lw.ple_key_proj_is_q8 ? 1.0f : lw.ple_key_proj_tensor_scale;
                    pc.act_mode     = DENSE_ACT_NONE;
                    pc.flags        = DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_PLE_STRIDE_10240;
                    const auto& pipe = lw.ple_key_proj_is_q8 ? p1c.dense_q8_gemv(spec_m) : p1c.dense_nvfp4_gemv(spec_m);
                    const uint32_t gx = lw.ple_key_proj_is_q8 ? dense_q8_grid_x(8192u, kHiddenDim) : (8192u / 4u);
                    cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                                 params.profile_hook, Q4KernelBucket::ENGRAM_L1_KEY_GEMV);
                }
                {
                    PcDenseNvfp4Gemv pc{};
                    pc.x_addr       = x_ple;
                    pc.w_nib_addr   = lw.ple_val_proj_nib;
                    pc.w_scl_addr   = lw.ple_val_proj_scl;
                    pc.y_addr       = rt.ple_key_bda + 8192ULL * sizeof(float);
                    pc.bias_addr    = 0ULL;
                    pc.m_count      = m;
                    pc.n_dim        = 2048u;
                    pc.k_dim        = kHiddenDim;
                    pc.tensor_scale = lw.ple_val_proj_is_q8 ? 1.0f : lw.ple_val_proj_tensor_scale;
                    pc.act_mode     = DENSE_ACT_NONE;
                    pc.flags        = DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_PLE_STRIDE_10240;
                    const auto& pipe = lw.ple_val_proj_is_q8 ? p1c.dense_q8_gemv(spec_m) : p1c.dense_nvfp4_gemv(spec_m);
                    const uint32_t gx = lw.ple_val_proj_is_q8 ? dense_q8_grid_x(2048u, kHiddenDim) : (2048u / 4u);
                    cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                                 params.profile_hook, Q4KernelBucket::ENGRAM_L1_VAL_GEMV);
                }
                cmd_compute_barrier(cmd);
            }
            // 3. engram_l1_gate_conv_fuse (adds ple_out into X_1)
            {
                PcEngramL1GateConvFuse pc{};
                pc.x_addr              = rt.x_stream_bda;
                pc.kv_eng_addr         = rt.ple_key_bda;
                pc.norm_weights_addr   = lw.ple_norm_key_fp32;
                pc.conv_w_addr         = lw.ple_conv1d_fp32;
                pc.conv_state_in_addr  = rt.ple_conv_state_bda[cur_buf];
                pc.conv_state_out_addr = rt.ple_conv_state_bda[nxt_buf];
                pc.conv_replay_addr    = rt.ple_conv_replay_bda;
                pc.active_m            = m;
                pc.conv_dilation       = 3u;
                pc.norm_eps            = 1e-6f;
                pc.flags               = ENGRAM_FUSE_FLAG_NONE;
                cmd_dispatch(cmd, p1c.engram_l1_gate_conv_fuse(), pc, 1u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::ENGRAM_L1_GATE_CONV);
                cmd_compute_barrier(cmd);
            }
        }

        // --- 1. Pre-Mixer HC Stage 0: Poll/Merge L-1 MoE (unless already closed by L1 PLE) + hc_norm(X) + inj_attn ---
        {
            const bool merge_prev = (L > 0u) && !do_l1_ple;
            PcHcPreMixRebarMerge pc{};
            pc.x_addr                  = rt.x_stream_bda;
            pc.h_norm_addr             = rt.h_norm_bda;
            pc.norm_w_addr             = lw.attn_hc_norm_fp32;
            pc.w_inj_or_wup_addr       = lw.attn_hc_inject_fp16;
            pc.inj_or_mixed_out_addr   = rt.hc_inj_attn_bda;
            pc.prev_down_partials_addr = merge_prev ? rt.moe_down_partials_bda : 0ULL;
            pc.prev_routing_plan_addr  = merge_prev ? rt.routing_plan_bda[plan_prv] : 0ULL;
            pc.prev_inj_addr           = merge_prev ? rt.hc_inj_mlp_bda[plan_prv] : 0ULL;
            pc.rebar_bda               = rt.rebar_bda;
            pc.watchdog_timeout_ticks  = params.moe_watchdog_ticks;
            pc.active_m                = m;
            pc.target_req_seq          = dyn_cb ? (L > 0u ? (L - 1u) : 0u)
                                                : (params.base_moe_req_seq + (L > 0u ? (L - 1u) : 0u));
            pc.poll_backoff_ticks      = params.poll_backoff_ticks;
            pc.flags                   = attn_pad | HC_PRE_FLAG_NORM_AND_INJ |
                                         (merge_prev ? (HC_PRE_FLAG_MERGE_MOE | HC_PRE_FLAG_POLL_REBAR |
                                                        (dyn_cb ? HC_PRE_FLAG_DYNAMIC_REQ_SEQ : 0u)) : 0u);
            pc.norm_eps                = 1e-6f;
            cmd_dispatch(cmd, p1c.hc_pre_mix_rebar_merge(), pc, 1u, merge_prev ? 1u : m, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::HC_PRE_MIX);
            cmd_compute_barrier(cmd);
        }

        // --- 2 & 3. Pre-Mixer HC W_down (256x8192, SiLU) + W_up & COMBINE_WUP -> hc_mixed_bda [M, 2048] ---
        {
            PcDenseNvfp4Gemv pc{};
            pc.x_addr       = rt.h_norm_bda;
            pc.w_nib_addr   = lw.attn_hc_wdown_nib;
            pc.w_scl_addr   = lw.attn_hc_wdown_scl;
            pc.y_addr       = rt.hc_z256_bda;
            pc.m_count      = m;
            pc.n_dim        = 256u;
            pc.k_dim        = 8192u;
            pc.tensor_scale = lw.attn_hc_wdown_is_q8 ? 0.25f : (lw.attn_hc_wdown_tensor_scale * 0.25f);
            pc.act_mode     = DENSE_ACT_SILU;
            pc.flags        = (attn_pad ? DENSE_FLAG_X_STRIDE_PAD64 : 0u) | DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_ONE_ROW_PER_WG;
            const auto& pipe = lw.attn_hc_wdown_is_q8 ? p1c.dense_q8_gemv(spec_m) : p1c.dense_nvfp4_gemv(spec_m);
            const uint32_t gx = 256u;
            cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::HC_WDOWN);
            cmd_compute_barrier(cmd);
        }
        {
            PcHcWupCombineNvfp4 pc{};
            pc.z256_addr         = rt.hc_z256_bda;
            pc.w_nib_addr        = lw.attn_hc_wup_nib;
            pc.w_scl_addr        = lw.attn_hc_wup_scl;
            pc.h_norm_addr       = rt.h_norm_bda;
            pc.mixed_out_addr    = rt.hc_mixed_bda;
            pc.rebar_mirror_addr = 0ULL;
            pc.active_m          = m;
            pc.k_dim             = 256u;
            pc.hidden_dim        = kHiddenDim;
            pc.tensor_scale      = lw.attn_hc_wup_is_q8 ? 1.0f : lw.attn_hc_wup_tensor_scale;
            pc.flags             = attn_pad | HC_WUP_COMBINE_FLAG_NONE;
            const auto& pipe     = lw.attn_hc_wup_is_q8 ? p1c.hc_wup_combine_q8(spec_m)
                                                        : p1c.hc_wup_combine_nvfp4(spec_m);
            const uint32_t gx    = lw.attn_hc_wup_is_q8 ? (kHiddenDim / 4u) : (kHiddenDim / 8u);
            cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::HC_WUP_COMBINE);
            cmd_compute_barrier(cmd);
        }

        // --- 4. Token Mixer: GDN (30 layers) or QSA (10 layers) ---
        if (!is_qsa) {
            const uint32_t gdn_l = gdn_layer_index(L);
            const uint64_t s_layer_bytes    = 32ULL * 128ULL * 128ULL * sizeof(float); // 2.000 MiB/layer FP32
            const uint64_t conv_layer_bytes = 3ULL * 8192ULL * sizeof(float);

            // 4a. Fused gdn_inproj (qkv[8192] + z[4096] + separate ba[64]) in 1 dispatch (Q8 or NVFP4)!
            {
                const bool use_q8 = lw.gdn_inproj_qkv_is_q8 && lw.gdn_inproj_z_is_q8;
                PcGdnInprojNvfp4 pc{};
                pc.x_addr         = rt.hc_mixed_bda;
                pc.w_nib_addr     = lw.gdn_inproj_qkv_nib;
                pc.w_scl_addr     = lw.gdn_inproj_qkv_scl;
                pc.out_addr       = rt.gdn_qkv_bda;
                pc.ba_w_fp16_addr = lw.gdn_inproj_a_fp16;
                pc.ba_out_addr    = rt.gdn_a_bda;
                pc.active_m       = m;
                pc.n_dim          = 8192u;
                pc.k_dim          = kHiddenDim;
                pc.tensor_scale   = use_q8 ? 1.0f : lw.gdn_inproj_qkv_tensor_scale;
                pc.flags          = attn_pad | GDN_INPROJ_FLAG_X_IS_FP32 | GDN_INPROJ_FLAG_SEPARATE_BA_F16 | GDN_INPROJ_FLAG_FUSE_Z;
                pc.w_z_nib_addr   = lw.gdn_inproj_z_nib;
                pc.w_z_scl_addr   = lw.gdn_inproj_z_scl;
                pc.z_out_addr     = rt.gdn_z_bda;
                pc.z_n_dim        = 4096u;
                pc.tensor_scale_z = use_q8 ? 1.0f : lw.gdn_inproj_z_tensor_scale;
                const auto& pipe  = use_q8 ? p1c.gdn_inproj_q8(spec_m) : p1c.gdn_inproj_nvfp4(spec_m);
                cmd_dispatch(cmd, pipe, pc, (8192u + 3u) / 4u + (4096u + 3u) / 4u + 16u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::GDN_INPROJ);
            }
            cmd_compute_barrier(cmd);

            // 4b. gdn_conv1d_silu_l2norm (writes k/v/alpha/beta directly into per-layer replay buffers, stride=4 -> 0 aliasing & 0-ULP rollback!)
            const uint64_t k_rep_layer = rt.gdn_k_replay_bda     + gdn_l * (4ULL * 16ULL * 128ULL * sizeof(float));
            const uint64_t v_rep_layer = rt.gdn_v_replay_bda     + gdn_l * (4ULL * 32ULL * 128ULL * sizeof(float));
            const uint64_t a_rep_layer = rt.gdn_decay_replay_bda + gdn_l * (4ULL * 32ULL * sizeof(float));
            const uint64_t b_rep_layer = rt.gdn_beta_replay_bda  + gdn_l * (4ULL * 32ULL * sizeof(float));
            {
                PcGdnConv1dSiluL2norm pc{};
                pc.inproj_addr         = rt.gdn_qkv_bda;
                pc.ba_in_addr          = rt.gdn_a_bda;
                pc.conv_w_addr         = lw.gdn_conv1d_fp32;
                pc.conv_state_in_addr  = rt.gdn_conv_state_bda[cur_buf] + gdn_l * conv_layer_bytes;
                pc.conv_state_out_addr = rt.gdn_conv_state_bda[nxt_buf] + gdn_l * conv_layer_bytes;
                pc.a_log_dt_bias_addr  = lw.gdn_a_log_fp32;
                pc.q_out_addr          = rt.gdn_conv_out_bda;
                pc.k_out_addr          = (rt.gdn_k_replay_bda != 0ULL) ? k_rep_layer : (rt.gdn_conv_out_bda + 4ULL * 2048ULL * sizeof(float));
                pc.v_out_addr          = (rt.gdn_v_replay_bda != 0ULL) ? v_rep_layer : (rt.gdn_conv_out_bda + 4ULL * 4096ULL * sizeof(float));
                pc.alpha_out_addr      = (rt.gdn_decay_replay_bda != 0ULL) ? a_rep_layer : rt.gdn_b_bda;
                pc.beta_out_addr       = (rt.gdn_beta_replay_bda != 0ULL) ? b_rep_layer : (rt.gdn_b_bda + 4ULL * 32ULL * sizeof(float));
                pc.conv_replay_addr    = rt.gdn_conv_replay_bda + gdn_l * conv_layer_bytes;
                pc.active_m            = m;
                pc.inproj_stride       = 8192u;
                pc.l2_eps              = 1e-6f;
                pc.flags               = GDN_CONV_FLAG_NONE;
                cmd_dispatch(cmd, p1c.gdn_conv1d_silu_l2norm(), pc, 64u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::GDN_CONV1D);
                cmd_compute_barrier(cmd);
            }
            // 4c. gated_deltanet_decode (WG=(32,32,1), grid=(1, 32, 1))
            {
                PcGatedDeltanetDecode pc{};
                pc.s_in_addr        = rt.gdn_s_state_bda[cur_buf] + gdn_l * s_layer_bytes;
                pc.s_out_addr       = rt.gdn_s_state_bda[nxt_buf] + gdn_l * s_layer_bytes;
                pc.q_addr           = rt.gdn_conv_out_bda;
                pc.k_addr           = (rt.gdn_k_replay_bda != 0ULL) ? k_rep_layer : (rt.gdn_conv_out_bda + 4ULL * 2048ULL * sizeof(float));
                pc.v_addr           = (rt.gdn_v_replay_bda != 0ULL) ? v_rep_layer : (rt.gdn_conv_out_bda + 4ULL * 4096ULL * sizeof(float));
                pc.alpha_addr       = (rt.gdn_decay_replay_bda != 0ULL) ? a_rep_layer : rt.gdn_b_bda;
                pc.beta_addr        = (rt.gdn_beta_replay_bda != 0ULL) ? b_rep_layer : (rt.gdn_b_bda + 4ULL * 32ULL * sizeof(float));
                pc.o_out_addr       = rt.gdn_o_bda;
                pc.active_m         = m;
                pc.layer_stride_m   = m;
                pc.z_addr           = rt.gdn_z_bda;
                pc.norm_weight_addr = lw.gdn_norm_fp32;
                pc.norm_eps         = 1e-6f;
                const bool gdn_o_f16 = lw.gdn_out_proj_is_q8 && params.gdn_o_fp16;
                pc.flags            = GDN_DECODE_FLAG_APPLY_GATED_NORM |
                                      (gdn_o_f16 ? GDN_DECODE_FLAG_OUT_FP16
                                                 : (lw.gdn_out_proj_is_q8 ? GDN_DECODE_FLAG_OUT_STRIDE_PAD64 : 0u));
                cmd_dispatch(cmd, p1c.gated_deltanet_decode(), pc, 1u, 32u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::GDN_DECODE);
                cmd_compute_barrier(cmd);
            }
            // 4d. GDN out_proj (2048 x 4096 Q8 or NVFP4; opt-in FP16 gdn_o or +64-float FP32 stride)
            {
                const bool gdn_o_f16 = lw.gdn_out_proj_is_q8 && params.gdn_o_fp16;
                PcDenseNvfp4Gemv pc{};
                pc.x_addr       = rt.gdn_o_bda;
                pc.w_nib_addr   = lw.gdn_out_proj_nib;
                pc.w_scl_addr   = lw.gdn_out_proj_scl;
                pc.y_addr       = rt.mixer_out_bda;
                pc.m_count      = m;
                pc.n_dim        = kHiddenDim;
                pc.k_dim        = 4096u;
                pc.tensor_scale = lw.gdn_out_proj_is_q8 ? 1.0f : lw.gdn_out_proj_tensor_scale;
                pc.act_mode     = DENSE_ACT_NONE;
                pc.flags        = gdn_o_f16 ? DENSE_FLAG_NONE
                                            : (DENSE_FLAG_X_IS_FP32 |
                                               (lw.gdn_out_proj_is_q8 ? DENSE_FLAG_X_STRIDE_PAD64 : 0u));
                const auto& pipe = lw.gdn_out_proj_is_q8 ? p1c.dense_q8_gemv(spec_m) : p1c.dense_nvfp4_gemv(spec_m);
                const uint32_t gx = lw.gdn_out_proj_is_q8 ? dense_q8_grid_x(kHiddenDim, 4096u) : (kHiddenDim / 4u);
                cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::GDN_OUT_PROJ);
                cmd_compute_barrier(cmd);
            }
        } else {
            const uint32_t qsa_l = qsa_layer_index(L);
            const uint64_t kv_pt_addr  = rt.qsa_kv_page_table_bda +
                                         static_cast<uint64_t>(qsa_l) * rt.qsa_kv_page_table_stride * sizeof(uint64_t);
            const uint64_t idx_pt_addr = rt.qsa_idx_page_table_bda +
                                         static_cast<uint64_t>(qsa_l) * rt.qsa_idx_page_table_stride * sizeof(uint64_t);
            const uint64_t tail_layer_bytes   = 4ULL * 128ULL * sizeof(float);
            const uint64_t replay_layer_bytes = 3ULL * 128ULL * sizeof(float);

            // 4a. Merged 4-proj QSA QKV+Idx GEMV (1 dispatch for ALL M=1..4; Q8 or NVFP4!)
            //     Planar-M layout inside rt.qsa_q_gate_bda: Q+gate[M,8192], K[M,512], V[M,512], idx_qk[M,640]
            {
                const bool use_q8 = lw.qsa_q_proj_is_q8 && lw.qsa_k_proj_is_q8 &&
                                    lw.qsa_v_proj_is_q8 && lw.qsa_idx_qk_is_q8;
                PcQsaQkvIdxNvfp4 pc{};
                pc.x_addr           = rt.hc_mixed_bda;
                pc.w_nib_addr       = lw.qsa_q_proj_nib;
                pc.w_scl_addr       = lw.qsa_q_proj_scl;
                pc.out_addr         = rt.qsa_q_gate_bda;
                pc.active_m         = m;
                pc.n_dim            = 9856u;
                pc.k_dim            = kHiddenDim;
                pc.tensor_scale     = use_q8 ? 1.0f : lw.qsa_q_proj_tensor_scale;
                pc.flags            = attn_pad | QSA_QKVIDX_FLAG_X_IS_FP32 | QSA_QKVIDX_FLAG_MERGED_4PROJ;
                pc.w_k_nib_addr     = lw.qsa_k_proj_nib;
                pc.w_k_scl_addr     = lw.qsa_k_proj_scl;
                pc.w_v_nib_addr     = lw.qsa_v_proj_nib;
                pc.w_v_scl_addr     = lw.qsa_v_proj_scl;
                pc.w_idx_nib_addr   = lw.qsa_idx_qk_nib;
                pc.w_idx_scl_addr   = lw.qsa_idx_qk_scl;
                pc.tensor_scale_k   = use_q8 ? 1.0f : lw.qsa_k_proj_tensor_scale;
                pc.tensor_scale_v   = use_q8 ? 1.0f : lw.qsa_v_proj_tensor_scale;
                pc.tensor_scale_idx = use_q8 ? 1.0f : lw.qsa_idx_qk_tensor_scale;
                const auto& pipe    = use_q8 ? p1c.qsa_qkv_idx_q8(spec_m) : p1c.qsa_qkv_idx_nvfp4(spec_m);
                cmd_dispatch(cmd, pipe, pc, (9856u + 3u) / 4u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::QSA_QKV_IDX);
            }
            cmd_compute_barrier(cmd);
            // 4b. qsa_rope_kv_nvfp4_append (QSA_APPEND_FLAG_PLANAR_M = 1<<2)
            {
                PcQsaRopeKvNvfp4Append pc{};
                pc.qkv_idx_in_addr      = rt.qsa_q_gate_bda;
                pc.norm_weights_addr    = lw.qsa_q_norm_fp32;
                pc.q_out_addr           = rt.qsa_q_rot_bda;
                pc.q_idx_out_addr       = rt.qsa_idx_q_rot_bda;
                pc.kv_page_bda_addr     = kv_pt_addr;
                pc.idx_page_bda_addr    = idx_pt_addr;
                pc.idx_tail_in_addr     = rt.qsa_tail_state_bda[cur_buf] + qsa_l * tail_layer_bytes;
                pc.idx_tail_out_addr    = rt.qsa_tail_state_bda[nxt_buf] + qsa_l * tail_layer_bytes;
                pc.idx_tail_replay_addr = rt.qsa_tail_replay_bda + qsa_l * replay_layer_bytes;
                pc.active_m             = m;
                pc.pos_base             = params.pos_base;
                pc.rotary_dim           = 64u;
                pc.rope_theta           = 10000000.0f;
                pc.norm_eps             = 1e-6f;
                pc.qkv_idx_stride       = 9856u;
                pc.flags                = (1u << 2); // QSA_APPEND_FLAG_PLANAR_M
                pc.runtime_state_addr   = host_in_bda;
                cmd_dispatch(cmd, p1c.qsa_rope_kv_nvfp4_append(), pc, 21u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                cmd_compute_barrier(cmd);
            }
            // 4c. qsa_indexer_score_hist
            {
                PcQsaIndexerScoreHist pc{};
                pc.idx_page_bda_addr = idx_pt_addr;
                pc.q_idx_addr        = rt.qsa_idx_q_rot_bda;
                pc.w_idx_addr        = 0ULL;
                pc.scores_u32_addr   = rt.qsa_idx_scores_bda;
                pc.hist_global_addr  = rt.qsa_idx_hist_bda;
                pc.num_blocks        = num_blocks;
                pc.pos_base          = params.pos_base;
                pc.sink_blocks       = params.qsa_sink_blocks;
                pc.local_blocks      = params.qsa_local_blocks;
                pc.score_stride      = (num_blocks + 3u) & ~3u;
                pc.runtime_state_addr = host_in_bda;
                if (m >= 3 && !std::getenv("Q4_SINGLE_QUERY_INDEXER")) {
                    cmd_dispatch(cmd, p1c.qsa_indexer_score_hist(m), pc, 128u, 1u, 1u, dispatches,
                                 params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                } else if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
                    cmd_dispatch_indirect(cmd, p1c.qsa_indexer_score_hist(), pc,
                                          rt.indirect_block_buffer, rt.indirect_block_offset,
                                          IND_CMD_QSA_IDX_HIST, dispatches,
                                          params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                } else {
                    cmd_dispatch(cmd, p1c.qsa_indexer_score_hist(), pc, 128u, m, 1u, dispatches,
                                 params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                }
                cmd_compute_barrier(cmd);
            }
            // 4d. qsa_indexer_top512_select
            {
                PcQsaIndexerTop512Select pc{};
                pc.scores_u32_addr  = rt.qsa_idx_scores_bda;
                pc.hist_global_addr = rt.qsa_idx_hist_bda;
                pc.out_blk_ids_addr = rt.qsa_top512_bda;
                pc.num_blocks       = num_blocks;
                pc.score_stride     = (num_blocks + 3u) & ~3u;
                pc.k_top            = 512u;
                pc.runtime_state_addr = host_in_bda;
                if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
                    cmd_dispatch_indirect(cmd, p1c.qsa_indexer_top512_select(), pc,
                                          rt.indirect_block_buffer, rt.indirect_block_offset,
                                          IND_CMD_QSA_IDX_TOP512, dispatches,
                                          params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                } else {
                    cmd_dispatch(cmd, p1c.qsa_indexer_top512_select(), pc, 1u, m, 1u, dispatches,
                                 params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                }
                cmd_compute_barrier(cmd);
            }
            // 4e. qsa_sparse_attn_nvfp4
            {
                PcQsaSparseAttnNvfp4 pc{};
                pc.q_addr           = rt.qsa_q_rot_bda;
                pc.kv_page_bda_addr = kv_pt_addr;
                pc.sel_blk_addr     = rt.qsa_top512_bda;
                pc.o_part_addr      = rt.qsa_splitk_out_bda;
                pc.ml_part_addr     = rt.qsa_splitk_lse_bda;
                pc.num_sel_blocks   = std::min(num_blocks, 512u);
                pc.num_splits       = params.qsa_num_splits;
                pc.pos_base         = params.pos_base;
                pc.inv_sqrt_d       = 0.0625f;
                pc.runtime_state_addr = host_in_bda;
                if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
                    cmd_dispatch_indirect(cmd, p1c.qsa_sparse_attn_nvfp4(), pc,
                                          rt.indirect_block_buffer, rt.indirect_block_offset,
                                          IND_CMD_QSA_SPARSE_ATTN, dispatches,
                                          params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                } else {
                    cmd_dispatch(cmd, p1c.qsa_sparse_attn_nvfp4(), pc, params.qsa_num_splits, 2u, m, dispatches,
                                 params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                }
                cmd_compute_barrier(cmd);
            }
            // 4f. qsa_splitk_lse_reduce (with sigmoid(gate) applied; planar-M gate_stride = 8192)
            {
                PcQsaSplitkLseReduce pc{};
                pc.o_part_addr = rt.qsa_splitk_out_bda;
                pc.ml_part_addr = rt.qsa_splitk_lse_bda;
                pc.o_out_addr  = rt.qsa_attn_out_bda;
                pc.num_splits  = params.qsa_num_splits;
                pc.gate_addr   = rt.qsa_q_gate_bda + 4096ULL * sizeof(float);
                pc.gate_stride = 8192u;
                pc.flags       = QSA_REDUCE_FLAG_APPLY_SIGMOID_GATE;
                if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
                    cmd_dispatch_indirect(cmd, p1c.qsa_splitk_lse_reduce(), pc,
                                          rt.indirect_block_buffer, rt.indirect_block_offset,
                                          IND_CMD_QSA_SPLITK_REDUCE, dispatches,
                                          params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                } else {
                    cmd_dispatch(cmd, p1c.qsa_splitk_lse_reduce(), pc, 16u, m, 1u, dispatches,
                                 params.profile_hook, Q4KernelBucket::QSA_ATTN_CHAIN);
                }
                cmd_compute_barrier(cmd);
            }
            // 4g. QSA O_proj (2048 x 4096 Q8 or NVFP4)
            {
                PcDenseNvfp4Gemv pc{};
                pc.x_addr       = rt.qsa_attn_out_bda;
                pc.w_nib_addr   = lw.qsa_o_proj_nib;
                pc.w_scl_addr   = lw.qsa_o_proj_scl;
                pc.y_addr       = rt.mixer_out_bda;
                pc.m_count      = m;
                pc.n_dim        = kHiddenDim;
                pc.k_dim        = 4096u;
                pc.tensor_scale = lw.qsa_o_proj_is_q8 ? 1.0f : lw.qsa_o_proj_tensor_scale;
                pc.act_mode     = DENSE_ACT_NONE;
                pc.flags        = DENSE_FLAG_NONE; // qsa_splitk_lse_reduce writes FP16
                const auto& pipe = lw.qsa_o_proj_is_q8 ? p1c.dense_q8_gemv(spec_m) : p1c.dense_nvfp4_gemv(spec_m);
                const uint32_t gx = lw.qsa_o_proj_is_q8 ? dense_q8_grid_x(kHiddenDim, 4096u) : (kHiddenDim / 4u);
                cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::QSA_O_PROJ);
                cmd_compute_barrier(cmd);
            }
        }

        // --- 5. Post-Mixer / Pre-MoE HC Stage 0: ADD_MIXER | NORM_AND_INJ ---
        {
            PcHcPostMixerPreMoe pc{};
            pc.x_addr                = rt.x_stream_bda;
            pc.mixer_out_addr        = rt.mixer_out_bda;
            pc.inj_in_addr           = rt.hc_inj_attn_bda;
            pc.h_norm_addr           = rt.h_norm_bda;
            pc.norm_w_addr           = lw.mlp_hc_norm_fp32;
            pc.w_inj_or_wup_addr     = lw.mlp_hc_inject_fp16;
            pc.inj_or_mixed_out_addr = rt.hc_inj_mlp_bda[plan_cur];
            pc.active_m              = m;
            pc.flags                 = mlp_pad | HC_POST_FLAG_ADD_MIXER | HC_POST_FLAG_NORM_AND_INJ;
            pc.norm_eps              = 1e-6f;
            cmd_dispatch(cmd, p1c.hc_post_mixer_pre_moe(), pc, 1u, m, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::HC_POST_MIXER);
            cmd_compute_barrier(cmd);
        }

        // --- 6 & 7. Pre-MoE HC W_down + W_up & COMBINE_WUP | MIRROR_TO_REBAR ---
        {
            PcDenseNvfp4Gemv pc{};
            pc.x_addr       = rt.h_norm_bda;
            pc.w_nib_addr   = lw.mlp_hc_wdown_nib;
            pc.w_scl_addr   = lw.mlp_hc_wdown_scl;
            pc.y_addr       = rt.hc_z256_bda;
            pc.m_count      = m;
            pc.n_dim        = 256u;
            pc.k_dim        = 8192u;
            pc.tensor_scale = lw.mlp_hc_wdown_is_q8 ? 0.25f : (lw.mlp_hc_wdown_tensor_scale * 0.25f);
            pc.act_mode     = DENSE_ACT_SILU;
            pc.flags        = (mlp_pad ? DENSE_FLAG_X_STRIDE_PAD64 : 0u) | DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_ONE_ROW_PER_WG;
            const auto& pipe = lw.mlp_hc_wdown_is_q8 ? p1c.dense_q8_gemv(spec_m) : p1c.dense_nvfp4_gemv(spec_m);
            const uint32_t gx = 256u;
            cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::HC_WDOWN);
            cmd_compute_barrier(cmd);
        }
        {
            PcHcWupCombineNvfp4 pc{};
            pc.z256_addr         = rt.hc_z256_bda;
            pc.w_nib_addr        = lw.mlp_hc_wup_nib;
            pc.w_scl_addr        = lw.mlp_hc_wup_scl;
            pc.h_norm_addr       = rt.h_norm_bda;
            pc.mixed_out_addr    = rt.hc_mixed_bda;
            pc.rebar_mirror_addr = rt.rebar_bda + 0x00400ULL; // Q4RebarMailbox::gpu_to_cpu_x
            pc.active_m          = m;
            pc.k_dim             = 256u;
            pc.hidden_dim        = kHiddenDim;
            pc.tensor_scale      = lw.mlp_hc_wup_is_q8 ? 1.0f : lw.mlp_hc_wup_tensor_scale;
            pc.flags             = mlp_pad | HC_WUP_COMBINE_FLAG_MIRROR_TO_REBAR;
            const auto& pipe     = lw.mlp_hc_wup_is_q8 ? p1c.hc_wup_combine_q8(spec_m)
                                                       : p1c.hc_wup_combine_nvfp4(spec_m);
            const uint32_t gx    = lw.mlp_hc_wup_is_q8 ? (kHiddenDim / 4u) : (kHiddenDim / 8u);
            cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::HC_WUP_COMBINE);
            cmd_compute_barrier(cmd);
        }

        // --- 8. Router GEMV + Top-8 ERT Dispatch + Indirect MoE Gate/Up & Down ---
        {
            PcRouterFp16Gemv pc{};
            pc.x_addr               = rt.hc_mixed_bda;
            pc.w_router_addr        = lw.router_gate_fp16;
            pc.w_shared_gate_addr   = lw.shared_expert_gate;
            pc.logits_out_addr      = rt.router_logits_bda;
            pc.shared_gate_out_addr = rt.shared_gate_bda;
            pc.active_m             = m;
            pc.num_experts          = kExpertsPerLayer;
            pc.hidden_dim           = kHiddenDim;
            pc.flags                = mlp_pad | ROUTER_GEMV_FLAG_X_IS_FP32 | ROUTER_GEMV_FLAG_ONE_ROW_PER_WG |
                                      (params.shared_gate_is_fp32 ? ROUTER_GEMV_FLAG_SHARED_GATE_FP32 : 0u);
            cmd_dispatch(cmd, p1c.router_fp16_gemv_q4(spec_m), pc, 256u, 1u, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::ROUTER_GEMV);
            cmd_compute_barrier(cmd);
        }
        {
            PcRouterTop8ErtDispatch pc{};
            pc.logits_addr         = rt.router_logits_bda;
            pc.shared_gate_addr    = rt.shared_gate_bda;
            pc.ert_addr            = rt.ert_bda;
            pc.routing_plan_addr   = rt.routing_plan_bda[plan_cur];
            pc.indirect_block_addr = rt.indirect_block_bda;
            pc.rebar_bda           = rt.rebar_bda;
            pc.layer_id            = L;
            pc.active_m            = m;
            pc.token_seq           = dyn_cb ? 0u : params.token_seq;
            pc.next_req_seq        = dyn_cb ? L : (params.base_moe_req_seq + L);
            pc.resskip_enabled     = params.resskip_enabled ? 1u : 0u;
            pc.resskip_thresh      = params.resskip_thresh;
            pc.flags               = ROUTER_DISP_FLAG_NORM_TOPK | ROUTER_DISP_FLAG_SHARED_EXPERT |
                                     (dyn_cb ? ROUTER_DISP_FLAG_DYNAMIC_STEP : 0u) |
                                     (lw.shared_expert_is_q8 ? ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE : 0u);
            cmd_dispatch(cmd, p1c.router_top8_ert_dispatch_main(), pc, 1u, 1u, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::ROUTER_TOP8);
            cmd_compute_barrier(cmd, /*include_indirect=*/true);
        }
        {
            PcMoeNvfp4GateUpSwiglu pc{};
            pc.x_addr            = rt.hc_mixed_bda;
            pc.routing_plan_addr = rt.routing_plan_bda[plan_cur];
            pc.expert_arena_base = weights.vram_expert_pool_base_bda;
            pc.shared_slot_bda   = lw.shared_expert_slot_bda;
            pc.swiglu_out_addr   = rt.moe_gate_up_bda;
            pc.active_m          = m;
            pc.slot_stride_bytes = kSlot4p5Bytes;
            pc.flags             = mlp_pad | MOE_FLAG_X_IS_FP32;
            if (rt.indirect_block_buffer != VK_NULL_HANDLE) {
                cmd_dispatch_indirect(cmd, p1c.moe_nvfp4_gate_up_swiglu_q4(spec_m), pc,
                                      rt.indirect_block_buffer, rt.indirect_block_offset,
                                      IND_CMD_MOE_GATE_UP, dispatches,
                                      params.profile_hook, Q4KernelBucket::MOE_GATE_UP);
            } else {
                cmd_dispatch(cmd, p1c.moe_nvfp4_gate_up_swiglu_q4(spec_m), pc, 512u, 9u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::MOE_GATE_UP);
            }
            if (lw.shared_expert_is_q8) {
                PcSharedExpertQ8GateUpSwiglu spc{};
                spc.x_addr            = rt.hc_mixed_bda;
                spc.routing_plan_addr = rt.routing_plan_bda[plan_cur];
                spc.w_gate_q8_addr    = lw.shared_gate_nib;
                spc.w_gate_scl_addr   = lw.shared_gate_scl;
                spc.w_up_q8_addr      = lw.shared_up_nib;
                spc.w_up_scl_addr     = lw.shared_up_scl;
                spc.swiglu_out_addr   = rt.moe_gate_up_bda;
                spc.active_m          = m;
                spc.flags             = mlp_pad | MOE_FLAG_X_IS_FP32;
                cmd_dispatch(cmd, p1c.shared_expert_q8_gate_up_swiglu_q4(spec_m), spc, 128u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::SHARED_Q8_GATE_UP);
            }
            cmd_compute_barrier(cmd);
        }
        {
            PcMoeNvfp4DownProj pc{};
            pc.swiglu_in_addr     = rt.moe_gate_up_bda;
            pc.routing_plan_addr  = rt.routing_plan_bda[plan_cur];
            pc.expert_arena_base  = weights.vram_expert_pool_base_bda;
            pc.shared_slot_bda    = lw.shared_expert_slot_bda;
            pc.down_partials_addr = rt.moe_down_partials_bda;
            pc.active_m           = m;
            pc.slot_stride_bytes  = kSlot4p5Bytes;
            pc.flags              = MOE_FLAG_NONE;
            if (rt.indirect_block_buffer != VK_NULL_HANDLE) {
                cmd_dispatch_indirect(cmd, p1c.moe_nvfp4_down_proj_q4(spec_m), pc,
                                      rt.indirect_block_buffer, rt.indirect_block_offset,
                                      IND_CMD_MOE_DOWN_PROJ, dispatches,
                                      params.profile_hook, Q4KernelBucket::MOE_DOWN_PROJ);
            } else {
                cmd_dispatch(cmd, p1c.moe_nvfp4_down_proj_q4(spec_m), pc, 512u, 9u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::MOE_DOWN_PROJ);
            }
            if (lw.shared_expert_is_q8) {
                PcSharedExpertQ8DownProj spc{};
                spc.swiglu_in_addr     = rt.moe_gate_up_bda;
                spc.routing_plan_addr  = rt.routing_plan_bda[plan_cur];
                spc.w_down_q8_addr     = lw.shared_down_nib;
                spc.w_down_scl_addr    = lw.shared_down_scl;
                spc.down_partials_addr = rt.moe_down_partials_bda;
                spc.active_m           = m;
                spc.flags              = MOE_FLAG_NONE;
                cmd_dispatch(cmd, p1c.shared_expert_q8_down_proj_q4(spec_m), spc, 256u, 1u, 1u, dispatches,
                             params.profile_hook, Q4KernelBucket::SHARED_Q8_DOWN_PROJ);
            }
            cmd_compute_barrier(cmd);
        }
    }

    if (out_dispatches_recorded != nullptr) {
        *out_dispatches_recorded = dispatches;
    }
    return Q4Status::OK;
}

Q4Status DecodeGraphPipelines::record_final_head(VkCommandBuffer cmd,
                                                 const SingleLayerPipelines& p1c,
                                                 const Q4ModelWeightBdas& weights,
                                                 const Q4DecodeRuntimeBdas& rt,
                                                 const Q4CbRecordParams& params,
                                                 uint32_t* out_dispatches_recorded) const {
    if (!initialized_ || !p1c.is_initialized() || cmd == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }

    uint32_t dispatches = 0u;
    const uint32_t m = std::clamp(params.active_m, 1u, 4u);
    const uint32_t spec_m = (m <= kSpecMCount) ? m : 0u;
    const uint32_t final_pad = weights.global.final_hc_wdown_is_q8 &&
                               weights.global.final_hc_wup_is_q8 ? kStridePad64 : 0u;
    const uint32_t l39_plan_idx = 39u & 1u;

    // 1. Final HC Stage 0: Poll L39 CPU MoE + Merge L39 partials + hc_norm(X_40)
    {
        PcFinalHcCollapse pc{};
        pc.x_addr                  = rt.x_stream_bda;
        pc.h_norm_addr             = rt.h_norm_bda;
        pc.norm_w_addr             = weights.global.final_hc_norm_fp32;
        pc.prev_down_partials_addr = rt.moe_down_partials_bda;
        pc.prev_routing_plan_addr  = rt.routing_plan_bda[l39_plan_idx];
        pc.prev_inj_addr           = rt.hc_inj_mlp_bda[l39_plan_idx];
        pc.rebar_bda               = rt.rebar_bda;
        pc.watchdog_timeout_ticks  = params.moe_watchdog_ticks;
        const bool dyn_cb = params.use_static_cb_runtime_state;
        pc.active_m                = m;
        pc.target_req_seq          = dyn_cb ? 39u : (params.base_moe_req_seq + 39u);
        pc.poll_backoff_ticks      = params.poll_backoff_ticks;
        pc.flags                   = final_pad | FINAL_HC_FLAG_POLL_REBAR | FINAL_HC_FLAG_MERGE_MOE | FINAL_HC_FLAG_NORM_ONLY |
                                     (dyn_cb ? FINAL_HC_FLAG_DYNAMIC_REQ_SEQ : 0u);
        pc.norm_eps                = 1e-6f;
        cmd_dispatch(cmd, final_hc_collapse_q4_, pc, 1u, 1u, 1u, dispatches,
                     params.profile_hook, Q4KernelBucket::FINAL_HC_COLLAPSE);
        cmd_compute_barrier(cmd);
    }

    // 2 & 3. Final HC W_down + W_up & COMBINE_WUP -> h_final directly into lm_head (NO extra RMSNorm!)
    {
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = rt.h_norm_bda;
        pc.w_nib_addr   = weights.global.final_hc_wdown_nib;
        pc.w_scl_addr   = weights.global.final_hc_wdown_scl;
        pc.y_addr       = rt.hc_z256_bda;
        pc.m_count      = m;
        pc.n_dim        = 256u;
        pc.k_dim        = 8192u;
        pc.tensor_scale = weights.global.final_hc_wdown_is_q8 ? 0.25f
                                                              : (weights.global.final_hc_wdown_tensor_scale * 0.25f);
        pc.act_mode     = DENSE_ACT_SILU;
        pc.flags        = (final_pad ? DENSE_FLAG_X_STRIDE_PAD64 : 0u) | DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_ONE_ROW_PER_WG;
        const auto& pipe = weights.global.final_hc_wdown_is_q8 ? p1c.dense_q8_gemv(spec_m)
                                                               : p1c.dense_nvfp4_gemv(spec_m);
        const uint32_t gx = 256u;
        cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                     params.profile_hook, Q4KernelBucket::HC_WDOWN);
        cmd_compute_barrier(cmd);
    }
    {
        PcHcWupCombineNvfp4 pc{};
        pc.z256_addr         = rt.hc_z256_bda;
        pc.w_nib_addr        = weights.global.final_hc_wup_nib;
        pc.w_scl_addr        = weights.global.final_hc_wup_scl;
        pc.h_norm_addr       = rt.h_norm_bda;
        pc.mixed_out_addr    = rt.h_final_bda;
        pc.rebar_mirror_addr = 0ULL;
        pc.active_m          = m;
        pc.k_dim             = 256u;
        pc.hidden_dim        = kHiddenDim;
        pc.tensor_scale      = weights.global.final_hc_wup_is_q8 ? 1.0f : weights.global.final_hc_wup_tensor_scale;
        // Bit 29 pads only the norm input. LM and MTP consume packed h_final.
        pc.flags             = final_pad ? (1u << 29) : 0u;
        const auto& pipe     = weights.global.final_hc_wup_is_q8 ? p1c.hc_wup_combine_q8(spec_m)
                                                                 : p1c.hc_wup_combine_nvfp4(spec_m);
        const uint32_t gx    = weights.global.final_hc_wup_is_q8 ? (kHiddenDim / 4u) : (kHiddenDim / 8u);
        cmd_dispatch(cmd, pipe, pc, gx, 1u, 1u, dispatches,
                     params.profile_hook, Q4KernelBucket::HC_WUP_COMBINE);
        cmd_compute_barrier(cmd);
    }

    // 4. LM Head Planar Q8_0_BLK32 GEMV (V=248,320, 4 rows/WG; SPEC_M=1..3 reads 515 MiB matrix ONCE!)
    {
        PcLmHeadQ8Gemv pc{};
        pc.x_addr          = rt.h_final_bda;
        pc.w_q8_addr       = weights.global.lm_head_q8_int8;
        pc.w_scl_fp16_addr = weights.global.lm_head_q8_fp16scl;
        pc.logits_out_addr = rt.lm_logits_bda;
        pc.active_m        = m;
        pc.vocab_size      = params.vocab_size;
        pc.hidden_dim      = kHiddenDim;
        pc.flags           = LM_HEAD_FLAG_NONE;
        if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
            cmd_dispatch_indirect(cmd, lm_head_q8_gemv_q4_[spec_m], pc,
                                  rt.indirect_block_buffer, rt.indirect_block_offset,
                                  IND_CMD_LM_HEAD_Q8, dispatches,
                                  params.profile_hook, Q4KernelBucket::LM_HEAD_Q8);
        } else {
            const uint32_t gy = (spec_m >= 1u) ? 1u : m;
            cmd_dispatch(cmd, lm_head_q8_gemv_q4_[spec_m], pc, (params.vocab_size + 3u) / 4u, gy, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::LM_HEAD_Q8);
        }
        cmd_compute_barrier(cmd);
    }

    // 5. LM Head Deterministic Argmax + Top-64 (Stage 0 -> Stage 1 -> m_rebar.lm_out[m])
    {
        PcLmHeadArgmaxTopk pc{};
        pc.logits_addr       = rt.lm_logits_bda;
        pc.partial_vals_addr = rt.lm_partial_vals_bda;
        pc.partial_ids_addr  = rt.lm_partial_ids_bda;
        pc.lm_out_addr       = rt.rebar_bda + 0x5CF40ULL; // Q4RebarMailbox::lm_out
        pc.active_m          = m;
        pc.vocab_size        = params.vocab_size;
        pc.num_stage1_wgs    = kLmHeadStage1Wgs;
        pc.stage             = params.exact_top64 ? 2u : 0u;
        if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
            cmd_dispatch_indirect(cmd, lm_head_argmax_topk_q4_, pc,
                                  rt.indirect_block_buffer, rt.indirect_block_offset,
                                  IND_CMD_LM_ARGMAX_S1, dispatches,
                                  params.profile_hook, Q4KernelBucket::LM_HEAD_ARGMAX);
        } else {
            cmd_dispatch(cmd, lm_head_argmax_topk_q4_, pc, kLmHeadStage1Wgs, m, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::LM_HEAD_ARGMAX);
        }
        cmd_compute_barrier(cmd);

        pc.stage = params.exact_top64 ? 3u : 1u;
        if (params.use_indirect_m && rt.indirect_block_buffer != VK_NULL_HANDLE) {
            cmd_dispatch_indirect(cmd, lm_head_argmax_topk_q4_, pc,
                                  rt.indirect_block_buffer, rt.indirect_block_offset,
                                  IND_CMD_LM_ARGMAX_FINAL, dispatches,
                                  params.profile_hook, Q4KernelBucket::LM_HEAD_ARGMAX);
        } else {
            cmd_dispatch(cmd, lm_head_argmax_topk_q4_, pc, 1u, m, 1u, dispatches,
                         params.profile_hook, Q4KernelBucket::LM_HEAD_ARGMAX);
        }
    }

    if (out_dispatches_recorded != nullptr) {
        *out_dispatches_recorded = dispatches;
    }
    return Q4Status::OK;
}

Q4Status DecodeGraphPipelines::record_mtp_draft(VkCommandBuffer cmd,
                                                const SingleLayerPipelines& p1c,
                                                const Q4ModelWeightBdas& weights,
                                                const Q4DecodeRuntimeBdas& rt,
                                                const Q4CbRecordParams& params,
                                                uint32_t* out_dispatches_recorded) const {
    if (!initialized_ || !p1c.is_initialized() || cmd == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }

    uint32_t dispatches = 0u;
    const uint32_t m = 1u;
    const uint32_t cur_buf = params.gdn_state_buf_idx & 1u;
    const uint32_t nxt_buf = cur_buf ^ 1u;
    const uint32_t active_kv = params.pos_base + 1u;
    const uint32_t num_blocks = (active_kv + 3u) >> 2;
    const Q4MtpWeightBdas& mw = weights.mtp;
    const bool     dyn_cb = params.use_static_cb_runtime_state;
    const uint64_t host_in_bda = dyn_cb ? (rt.rebar_bda + 0x58F00ULL) : 0ULL;

    // 1. MTP Fusion Stage 0: pre_fc_norm_embedding & pre_fc_norm_hidden
    //    d=0 reads X_40[mtp_src_token_idx] (last accepted token a-1); d>=1 chains from rt.mtp_x_stream_bda.
    const uint32_t src_tok = std::min(params.mtp_src_token_idx, 3u);
    const uint64_t hidden_src_bda =
        params.mtp_chain_from_draft
            ? (params.mtp_hidden_is_4stream ? rt.mtp_x_stream_bda : rt.h_final_bda)
            : (params.mtp_hidden_is_4stream
                   ? (rt.x_stream_bda + static_cast<uint64_t>(src_tok) * 8192ULL * sizeof(float))
                   : (rt.h_final_bda + static_cast<uint64_t>(src_tok) * kHiddenDim * sizeof(float)));
    {
        PcMtpFusionNorm pc{};
        pc.embed_in_addr        = rt.rebar_bda + 0x58F40ULL; // host_embed_in[0]
        pc.hidden_in_addr       = hidden_src_bda;
        pc.norm_embed_w_addr    = mw.pre_fc_norm_embed_fp32;
        pc.norm_hidden_w_addr   = mw.pre_fc_norm_hidden_fp32;
        pc.norm_embed_out_addr  = rt.mtp_norm_embed_bda;
        pc.norm_hidden_out_addr = rt.mtp_norm_hidden_bda;
        pc.active_m             = m;
        pc.hidden_norm_dim      = params.mtp_hidden_is_4stream ? 8192u : kHiddenDim;
        pc.stage                = MTP_FUSION_STAGE_NORM_PAIR;
        pc.norm_eps             = 1e-6f;
        cmd_dispatch(cmd, mtp_fusion_norm_q4_, pc, 1u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);
    }

    // 2. fc_embed ([2048,2048] x 1) & fc_hidden ([2048,2048] x 4 streams when 4-stream!)
    {
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = rt.mtp_norm_embed_bda;
        pc.w_nib_addr   = mw.fc_embed_nib;
        pc.w_scl_addr   = mw.fc_embed_scl;
        pc.y_addr       = rt.mtp_fc_embed_bda;
        pc.m_count      = m;
        pc.n_dim        = kHiddenDim;
        pc.k_dim        = kHiddenDim;
        pc.tensor_scale = mw.fc_embed_is_q8 ? 1.0f : mw.fc_embed_tensor_scale;
        pc.act_mode     = DENSE_ACT_NONE;
        pc.flags        = DENSE_FLAG_X_IS_FP32;
        const auto& pipe = mw.fc_embed_is_q8 ? p1c.dense_q8_gemv(1u) : p1c.dense_nvfp4_gemv(1u);
        cmd_dispatch(cmd, pipe, pc, kHiddenDim / 4u, 1u, 1u, dispatches);
    }
    {
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = rt.mtp_norm_hidden_bda;
        pc.w_nib_addr   = mw.fc_hidden_nib;
        pc.w_scl_addr   = mw.fc_hidden_scl;
        pc.y_addr       = rt.mtp_fc_hidden_bda;
        pc.m_count      = params.mtp_hidden_is_4stream ? 4u : m;
        pc.n_dim        = kHiddenDim;
        pc.k_dim        = kHiddenDim;
        pc.tensor_scale = mw.fc_hidden_is_q8 ? 1.0f : mw.fc_hidden_tensor_scale;
        pc.act_mode     = DENSE_ACT_NONE;
        pc.flags        = DENSE_FLAG_X_IS_FP32;
        const uint32_t sm_h = params.mtp_hidden_is_4stream ? 0u : 1u;
        const auto& pipe = mw.fc_hidden_is_q8 ? p1c.dense_q8_gemv(sm_h) : p1c.dense_nvfp4_gemv(sm_h);
        cmd_dispatch(cmd, pipe, pc, kHiddenDim / 4u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);
    }

    // 3. MTP Fusion Stage 1: SUM_AND_REPEAT -> mtp_x_stream_bda [1, 4, 2048]
    {
        PcMtpFusionNorm pc{};
        pc.fc_embed_out_addr  = rt.mtp_fc_embed_bda;
        pc.fc_hidden_out_addr = rt.mtp_fc_hidden_bda;
        pc.x_mtp_out_addr     = rt.mtp_x_stream_bda;
        pc.active_m           = m;
        pc.hidden_norm_dim    = params.mtp_hidden_is_4stream ? 8192u : kHiddenDim;
        pc.stage              = MTP_FUSION_STAGE_SUM_AND_REPEAT;
        cmd_dispatch(cmd, mtp_fusion_norm_q4_, pc, 1u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);
    }

    // 4. MTP QSA Layer (mtp.layer_types == ["full_attention"] strictly, QSA layer 10)
    {
        // Pre-attn HC
        PcHcPreMixRebarMerge pre{};
        pre.x_addr                = rt.mtp_x_stream_bda;
        pre.h_norm_addr           = rt.h_norm_bda;
        pre.norm_w_addr           = mw.attn_hc_norm_fp32;
        pre.w_inj_or_wup_addr     = mw.attn_hc_inject_fp16;
        pre.inj_or_mixed_out_addr = rt.hc_inj_attn_bda;
        pre.active_m              = m;
        pre.flags                 = HC_PRE_FLAG_NORM_AND_INJ;
        pre.norm_eps              = 1e-6f;
        cmd_dispatch(cmd, p1c.hc_pre_mix_rebar_merge(), pre, 1u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcDenseNvfp4Gemv wd{};
        wd.x_addr = rt.h_norm_bda; wd.w_nib_addr = mw.attn_hc_wdown_nib; wd.w_scl_addr = mw.attn_hc_wdown_scl;
        wd.y_addr = rt.hc_z256_bda; wd.m_count = m; wd.n_dim = 256u; wd.k_dim = 8192u;
        wd.tensor_scale = mw.attn_hc_wdown_is_q8 ? 0.25f : (mw.attn_hc_wdown_tensor_scale * 0.25f);
        wd.act_mode = DENSE_ACT_SILU; wd.flags = DENSE_FLAG_X_IS_FP32 | DENSE_FLAG_ONE_ROW_PER_WG;
        cmd_dispatch(cmd, mw.attn_hc_wdown_is_q8 ? p1c.dense_q8_gemv(1u) : p1c.dense_nvfp4_gemv(1u),
                     wd, 256u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcHcWupCombineNvfp4 wuc{};
        wuc.z256_addr = rt.hc_z256_bda; wuc.w_nib_addr = mw.attn_hc_wup_nib; wuc.w_scl_addr = mw.attn_hc_wup_scl;
        wuc.h_norm_addr = rt.h_norm_bda; wuc.mixed_out_addr = rt.hc_mixed_bda; wuc.rebar_mirror_addr = 0ULL;
        wuc.active_m = m; wuc.k_dim = 256u; wuc.hidden_dim = kHiddenDim;
        wuc.tensor_scale = mw.attn_hc_wup_is_q8 ? 1.0f : mw.attn_hc_wup_tensor_scale;
        wuc.flags = HC_WUP_COMBINE_FLAG_NONE;
        cmd_dispatch(cmd, mw.attn_hc_wup_is_q8 ? p1c.hc_wup_combine_q8(1u) : p1c.hc_wup_combine_nvfp4(1u),
                     wuc, mw.attn_hc_wup_is_q8 ? (kHiddenDim / 4u) : (kHiddenDim / 8u), 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        // MTP QSA layer 10
        const uint32_t qsa_l = 10u;
        const uint64_t kv_pt_addr  = rt.qsa_kv_page_table_bda +
                                     static_cast<uint64_t>(qsa_l) * rt.qsa_kv_page_table_stride * sizeof(uint64_t);
        const uint64_t idx_pt_addr = rt.qsa_idx_page_table_bda +
                                     static_cast<uint64_t>(qsa_l) * rt.qsa_idx_page_table_stride * sizeof(uint64_t);

        // Merged 4-proj MTP QSA QKV+Idx GEMV (1 dispatch -> [1, 9856]; Q8 or NVFP4)
        {
            const bool use_q8 = mw.qsa_q_proj_is_q8 && mw.qsa_k_proj_is_q8 &&
                                mw.qsa_v_proj_is_q8 && mw.qsa_idx_qk_is_q8;
            PcQsaQkvIdxNvfp4 pc{};
            pc.x_addr           = rt.hc_mixed_bda;
            pc.w_nib_addr       = mw.qsa_q_proj_nib;
            pc.w_scl_addr       = mw.qsa_q_proj_scl;
            pc.out_addr         = rt.qsa_q_gate_bda;
            pc.active_m         = 1u;
            pc.n_dim            = 9856u;
            pc.k_dim            = kHiddenDim;
            pc.tensor_scale     = use_q8 ? 1.0f : mw.qsa_q_proj_tensor_scale;
            pc.flags            = QSA_QKVIDX_FLAG_X_IS_FP32 | QSA_QKVIDX_FLAG_MERGED_4PROJ;
            pc.w_k_nib_addr     = mw.qsa_k_proj_nib;
            pc.w_k_scl_addr     = mw.qsa_k_proj_scl;
            pc.w_v_nib_addr     = mw.qsa_v_proj_nib;
            pc.w_v_scl_addr     = mw.qsa_v_proj_scl;
            pc.w_idx_nib_addr   = mw.qsa_idx_qk_nib;
            pc.w_idx_scl_addr   = mw.qsa_idx_qk_scl;
            pc.tensor_scale_k   = use_q8 ? 1.0f : mw.qsa_k_proj_tensor_scale;
            pc.tensor_scale_v   = use_q8 ? 1.0f : mw.qsa_v_proj_tensor_scale;
            pc.tensor_scale_idx = use_q8 ? 1.0f : mw.qsa_idx_qk_tensor_scale;
            cmd_dispatch(cmd, use_q8 ? p1c.qsa_qkv_idx_q8(1u) : p1c.qsa_qkv_idx_nvfp4(1u),
                         pc, (9856u + 3u) / 4u, 1u, 1u, dispatches);
            cmd_compute_barrier(cmd);
        }

        PcQsaRopeKvNvfp4Append app{};
        app.qkv_idx_in_addr      = rt.qsa_q_gate_bda;
        app.norm_weights_addr    = mw.qsa_q_norm_fp32;
        app.q_out_addr           = rt.qsa_q_rot_bda;
        app.q_idx_out_addr       = rt.qsa_idx_q_rot_bda;
        app.kv_page_bda_addr     = kv_pt_addr;
        app.idx_page_bda_addr    = idx_pt_addr;
        app.idx_tail_in_addr     = rt.qsa_tail_state_bda[cur_buf] + qsa_l * (4ULL * 128ULL * sizeof(float));
        app.idx_tail_out_addr    = rt.qsa_tail_state_bda[nxt_buf] + qsa_l * (4ULL * 128ULL * sizeof(float));
        app.idx_tail_replay_addr = rt.qsa_tail_replay_bda + qsa_l * (3ULL * 128ULL * sizeof(float));
        app.active_m = m; app.pos_base = params.pos_base; app.rotary_dim = 64u;
        app.rope_theta = 10000000.0f; app.norm_eps = 1e-6f; app.qkv_idx_stride = 9856u;
        app.runtime_state_addr = host_in_bda;
        cmd_dispatch(cmd, p1c.qsa_rope_kv_nvfp4_append(), app, 21u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcQsaIndexerScoreHist sh{};
        sh.idx_page_bda_addr = idx_pt_addr; sh.q_idx_addr = rt.qsa_idx_q_rot_bda;
        sh.scores_u32_addr = rt.qsa_idx_scores_bda; sh.hist_global_addr = rt.qsa_idx_hist_bda;
        sh.num_blocks = num_blocks; sh.pos_base = params.pos_base;
        sh.sink_blocks = params.qsa_sink_blocks; sh.local_blocks = params.qsa_local_blocks;
        sh.score_stride = (num_blocks + 3u) & ~3u;
        sh.runtime_state_addr = host_in_bda;
        cmd_dispatch(cmd, p1c.qsa_indexer_score_hist(), sh, 128u, m, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcQsaIndexerTop512Select t5{};
        t5.scores_u32_addr = rt.qsa_idx_scores_bda; t5.hist_global_addr = rt.qsa_idx_hist_bda;
        t5.out_blk_ids_addr = rt.qsa_top512_bda; t5.num_blocks = num_blocks;
        t5.score_stride = sh.score_stride; t5.k_top = 512u;
        t5.runtime_state_addr = host_in_bda;
        cmd_dispatch(cmd, p1c.qsa_indexer_top512_select(), t5, 1u, m, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcQsaSparseAttnNvfp4 sa{};
        sa.q_addr = rt.qsa_q_rot_bda; sa.kv_page_bda_addr = kv_pt_addr; sa.sel_blk_addr = rt.qsa_top512_bda;
        sa.o_part_addr = rt.qsa_splitk_out_bda; sa.ml_part_addr = rt.qsa_splitk_lse_bda;
        sa.num_sel_blocks = std::min(num_blocks, 512u); sa.num_splits = params.qsa_num_splits;
        sa.pos_base = params.pos_base; sa.inv_sqrt_d = 0.0625f;
        sa.runtime_state_addr = host_in_bda;
        cmd_dispatch(cmd, p1c.qsa_sparse_attn_nvfp4(), sa, params.qsa_num_splits, 2u, m, dispatches);
        cmd_compute_barrier(cmd);

        PcQsaSplitkLseReduce sr{};
        sr.o_part_addr = rt.qsa_splitk_out_bda; sr.ml_part_addr = rt.qsa_splitk_lse_bda;
        sr.o_out_addr = rt.qsa_attn_out_bda; sr.num_splits = params.qsa_num_splits;
        sr.gate_addr = rt.qsa_q_gate_bda + 4096ULL * sizeof(float); sr.gate_stride = 9856u;
        sr.flags = QSA_REDUCE_FLAG_APPLY_SIGMOID_GATE;
        cmd_dispatch(cmd, p1c.qsa_splitk_lse_reduce(), sr, 16u, m, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcDenseNvfp4Gemv op{};
        op.x_addr = rt.qsa_attn_out_bda; op.w_nib_addr = mw.qsa_o_proj_nib; op.w_scl_addr = mw.qsa_o_proj_scl;
        op.y_addr = rt.mixer_out_bda; op.m_count = m; op.n_dim = kHiddenDim; op.k_dim = 4096u;
        op.tensor_scale = mw.qsa_o_proj_is_q8 ? 1.0f : mw.qsa_o_proj_tensor_scale;
        op.act_mode = DENSE_ACT_NONE; op.flags = DENSE_FLAG_NONE;
        cmd_dispatch(cmd, mw.qsa_o_proj_is_q8 ? p1c.dense_q8_gemv(1u) : p1c.dense_nvfp4_gemv(1u),
                     op, kHiddenDim / 4u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        // Post-attn HC + MTP 100%-VRAM MoE (SPEC_IS_MTP == 1 -> ZERO M_REBAR traffic!)
        PcHcPostMixerPreMoe post{};
        post.x_addr = rt.mtp_x_stream_bda; post.mixer_out_addr = rt.mixer_out_bda;
        post.inj_in_addr = rt.hc_inj_attn_bda; post.h_norm_addr = rt.h_norm_bda;
        post.norm_w_addr = mw.mlp_hc_norm_fp32; post.w_inj_or_wup_addr = mw.mlp_hc_inject_fp16;
        post.inj_or_mixed_out_addr = rt.hc_inj_mlp_bda[0]; post.active_m = m;
        post.flags = HC_POST_FLAG_ADD_MIXER | HC_POST_FLAG_NORM_AND_INJ; post.norm_eps = 1e-6f;
        cmd_dispatch(cmd, p1c.hc_post_mixer_pre_moe(), post, 1u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        wd.w_nib_addr = mw.mlp_hc_wdown_nib; wd.w_scl_addr = mw.mlp_hc_wdown_scl;
        wd.tensor_scale = mw.mlp_hc_wdown_is_q8 ? 0.25f : (mw.mlp_hc_wdown_tensor_scale * 0.25f);
        cmd_dispatch(cmd, mw.mlp_hc_wdown_is_q8 ? p1c.dense_q8_gemv(1u) : p1c.dense_nvfp4_gemv(1u),
                     wd, 256u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        wuc.w_nib_addr = mw.mlp_hc_wup_nib; wuc.w_scl_addr = mw.mlp_hc_wup_scl;
        wuc.mixed_out_addr = rt.hc_mixed_bda;
        wuc.tensor_scale = mw.mlp_hc_wup_is_q8 ? 1.0f : mw.mlp_hc_wup_tensor_scale;
        cmd_dispatch(cmd, mw.mlp_hc_wup_is_q8 ? p1c.hc_wup_combine_q8(1u) : p1c.hc_wup_combine_nvfp4(1u),
                     wuc, mw.mlp_hc_wup_is_q8 ? (kHiddenDim / 4u) : (kHiddenDim / 8u), 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcRouterFp16Gemv rg{};
        rg.x_addr = rt.hc_mixed_bda; rg.w_router_addr = mw.router_gate_fp16;
        rg.w_shared_gate_addr = mw.shared_expert_gate;
        rg.logits_out_addr = rt.router_logits_bda; rg.shared_gate_out_addr = rt.shared_gate_bda;
        rg.active_m = m; rg.num_experts = kExpertsPerLayer; rg.hidden_dim = kHiddenDim;
        rg.flags = ROUTER_GEMV_FLAG_X_IS_FP32 |
                   (params.shared_gate_is_fp32 ? ROUTER_GEMV_FLAG_SHARED_GATE_FP32 : 0u);
        cmd_dispatch(cmd, p1c.router_fp16_gemv_q4(1u), rg, 64u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcRouterTop8ErtDispatch rd{};
        rd.logits_addr = rt.router_logits_bda; rd.shared_gate_addr = rt.shared_gate_bda;
        rd.ert_addr = 0ULL; rd.routing_plan_addr = rt.routing_plan_bda[0];
        rd.indirect_block_addr = rt.indirect_block_bda; rd.rebar_bda = 0ULL;
        rd.layer_id = kQ4kMtpLayerId; rd.active_m = m; rd.token_seq = params.token_seq;
        rd.flags = ROUTER_DISP_FLAG_NORM_TOPK | ROUTER_DISP_FLAG_SHARED_EXPERT |
                   (mw.shared_expert_is_q8 ? ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE : 0u);
        cmd_dispatch(cmd, p1c.router_top8_ert_dispatch_mtp(), rd, 1u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd, /*include_indirect=*/true);

        PcMoeNvfp4GateUpSwiglu mg{};
        mg.x_addr = rt.hc_mixed_bda; mg.routing_plan_addr = rt.routing_plan_bda[0];
        mg.expert_arena_base = mw.routed_experts_base_bda; mg.shared_slot_bda = mw.shared_expert_slot_bda;
        mg.swiglu_out_addr = rt.moe_gate_up_bda; mg.active_m = m;
        mg.slot_stride_bytes = kSlot4p5Bytes; mg.flags = MOE_FLAG_X_IS_FP32;
        if (rt.indirect_block_buffer != VK_NULL_HANDLE) {
            cmd_dispatch_indirect(cmd, p1c.moe_nvfp4_gate_up_swiglu_q4(1u), mg,
                                  rt.indirect_block_buffer, rt.indirect_block_offset,
                                  IND_CMD_MOE_GATE_UP, dispatches);
        } else {
            cmd_dispatch(cmd, p1c.moe_nvfp4_gate_up_swiglu_q4(1u), mg, 512u, 9u, 1u, dispatches);
        }
        if (mw.shared_expert_is_q8) {
            PcSharedExpertQ8GateUpSwiglu spc{};
            spc.x_addr = rt.hc_mixed_bda; spc.routing_plan_addr = rt.routing_plan_bda[0];
            spc.w_gate_q8_addr = mw.shared_gate_nib; spc.w_gate_scl_addr = mw.shared_gate_scl;
            spc.w_up_q8_addr = mw.shared_up_nib; spc.w_up_scl_addr = mw.shared_up_scl;
            spc.swiglu_out_addr = rt.moe_gate_up_bda; spc.active_m = m; spc.flags = MOE_FLAG_X_IS_FP32;
            cmd_dispatch(cmd, p1c.shared_expert_q8_gate_up_swiglu_q4(1u), spc, 128u, 1u, 1u, dispatches);
        }
        cmd_compute_barrier(cmd);

        PcMoeNvfp4DownProj md{};
        md.swiglu_in_addr = rt.moe_gate_up_bda; md.routing_plan_addr = rt.routing_plan_bda[0];
        md.expert_arena_base = mw.routed_experts_base_bda; md.shared_slot_bda = mw.shared_expert_slot_bda;
        md.down_partials_addr = rt.moe_down_partials_bda; md.active_m = m;
        md.slot_stride_bytes = kSlot4p5Bytes; md.flags = MOE_FLAG_NONE;
        if (rt.indirect_block_buffer != VK_NULL_HANDLE) {
            cmd_dispatch_indirect(cmd, p1c.moe_nvfp4_down_proj_q4(1u), md,
                                  rt.indirect_block_buffer, rt.indirect_block_offset,
                                  IND_CMD_MOE_DOWN_PROJ, dispatches);
        } else {
            cmd_dispatch(cmd, p1c.moe_nvfp4_down_proj_q4(1u), md, 512u, 9u, 1u, dispatches);
        }
        if (mw.shared_expert_is_q8) {
            PcSharedExpertQ8DownProj spc{};
            spc.swiglu_in_addr = rt.moe_gate_up_bda; spc.routing_plan_addr = rt.routing_plan_bda[0];
            spc.w_down_q8_addr = mw.shared_down_nib; spc.w_down_scl_addr = mw.shared_down_scl;
            spc.down_partials_addr = rt.moe_down_partials_bda; spc.active_m = m; spc.flags = MOE_FLAG_NONE;
            cmd_dispatch(cmd, p1c.shared_expert_q8_down_proj_q4(1u), spc, 256u, 1u, 1u, dispatches);
        }
        cmd_compute_barrier(cmd);

        // MTP Final HC Collapse -> Shared LM Head Q8_0 GEMV -> Argmax
        PcFinalHcCollapse fc{};
        fc.x_addr = rt.mtp_x_stream_bda; fc.h_norm_addr = rt.h_norm_bda;
        fc.norm_w_addr = mw.final_hc_norm_fp32; fc.prev_down_partials_addr = rt.moe_down_partials_bda;
        fc.prev_routing_plan_addr = rt.routing_plan_bda[0]; fc.prev_inj_addr = rt.hc_inj_mlp_bda[0];
        fc.active_m = m; fc.flags = FINAL_HC_FLAG_MERGE_MOE | FINAL_HC_FLAG_NORM_ONLY; fc.norm_eps = 1e-6f;
        cmd_dispatch(cmd, final_hc_collapse_q4_, fc, 1u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        wd.w_nib_addr = mw.final_hc_wdown_nib; wd.w_scl_addr = mw.final_hc_wdown_scl;
        wd.tensor_scale = mw.final_hc_wdown_is_q8 ? 0.25f : (mw.final_hc_wdown_tensor_scale * 0.25f);
        cmd_dispatch(cmd, mw.final_hc_wdown_is_q8 ? p1c.dense_q8_gemv(1u) : p1c.dense_nvfp4_gemv(1u),
                     wd, 256u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        wuc.w_nib_addr = mw.final_hc_wup_nib; wuc.w_scl_addr = mw.final_hc_wup_scl;
        wuc.mixed_out_addr = rt.h_final_bda;
        wuc.tensor_scale = mw.final_hc_wup_is_q8 ? 1.0f : mw.final_hc_wup_tensor_scale;
        cmd_dispatch(cmd, mw.final_hc_wup_is_q8 ? p1c.hc_wup_combine_q8(1u) : p1c.hc_wup_combine_nvfp4(1u),
                     wuc, mw.final_hc_wup_is_q8 ? (kHiddenDim / 4u) : (kHiddenDim / 8u), 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        const bool use_shortlist = (params.draft_shortlist_ids_bda != 0ULL &&
                                    params.draft_shortlist_k > 0u &&
                                    params.draft_shortlist_k < params.vocab_size);
        const uint32_t lm_v = use_shortlist ? params.draft_shortlist_k : params.vocab_size;

        PcLmHeadQ8Gemv lm{};
        lm.x_addr = rt.h_final_bda; lm.w_q8_addr = weights.global.lm_head_q8_int8;
        lm.w_scl_fp16_addr = weights.global.lm_head_q8_fp16scl; lm.logits_out_addr = rt.lm_logits_bda;
        lm.active_m = m; lm.vocab_size = lm_v; lm.hidden_dim = kHiddenDim;
        lm.flags = use_shortlist ? LM_HEAD_FLAG_SHORTLIST : LM_HEAD_FLAG_NONE;
        lm.shortlist_ids_addr = use_shortlist ? params.draft_shortlist_ids_bda : 0ULL;
        cmd_dispatch(cmd, lm_head_q8_gemv_q4_[1u], lm, (lm_v + 3u) / 4u, 1u, 1u, dispatches);
        cmd_compute_barrier(cmd);

        PcLmHeadArgmaxTopk am{};
        am.logits_addr = rt.lm_logits_bda; am.partial_vals_addr = rt.lm_partial_vals_bda;
        am.partial_ids_addr = rt.lm_partial_ids_bda; am.lm_out_addr = rt.rebar_bda + 0x5CF40ULL;
        am.active_m = m; am.vocab_size = lm_v; am.num_stage1_wgs = kLmHeadStage1Wgs;
        am.stage = params.exact_top64 ? 2u : 0u;
        am.shortlist_ids_addr = use_shortlist ? params.draft_shortlist_ids_bda : 0ULL;
        cmd_dispatch(cmd, lm_head_argmax_topk_q4_, am, kLmHeadStage1Wgs, m, 1u, dispatches);
        cmd_compute_barrier(cmd);
        am.stage = params.exact_top64 ? 3u : 1u;
        cmd_dispatch(cmd, lm_head_argmax_topk_q4_, am, 1u, m, 1u, dispatches);
    }

    if (out_dispatches_recorded != nullptr) {
        *out_dispatches_recorded = dispatches;
    }
    return Q4Status::OK;
}

Q4Status DecodeGraphPipelines::record_gdn_rollback(VkCommandBuffer cmd,
                                                   const SingleLayerPipelines& p1c,
                                                   const Q4DecodeRuntimeBdas& rt,
                                                   const Q4CbRecordParams& params,
                                                   uint32_t* out_dispatches_recorded) const {
    if (!initialized_ || !p1c.is_initialized() || cmd == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }

    uint32_t dispatches = 0u;
    const uint32_t cur_buf = params.gdn_state_buf_idx & 1u;
    const uint32_t nxt_buf = cur_buf ^ 1u;
    const uint32_t a = std::clamp(params.mtp_commit_count, 1u, 3u);

    // 1. 30-layer GDN S-state 0-ULP rollback commit (cur -> cur^1)
    {
        PcGatedDeltanetRollbackCommit pc{};
        pc.s_commit_addr   = rt.gdn_s_state_bda[cur_buf];
        pc.s_work_addr     = rt.gdn_s_state_bda[nxt_buf];
        pc.k_replay_addr   = rt.gdn_k_replay_bda;
        pc.v_replay_addr   = rt.gdn_v_replay_bda;
        pc.a_replay_addr   = rt.gdn_decay_replay_bda;
        pc.b_replay_addr   = rt.gdn_beta_replay_bda;
        pc.commit_count    = a;
        pc.replay_stride_m = 4u;
        cmd_dispatch(cmd, p1c.gated_deltanet_rollback_commit(), pc, 32u, 32u, kNumGdnLayers, dispatches);
    }

    // 2. 42-WG unified Conv1d (30 GDN) + Dilated PLE (288 KiB) + 11L QSA partial-block tail rollback
    {
        PcGdnConvRollbackCommit pc{};
        pc.gdn_conv_in_addr     = rt.gdn_conv_state_bda[cur_buf];
        pc.gdn_conv_out_addr    = rt.gdn_conv_state_bda[nxt_buf];
        pc.gdn_conv_replay_addr = rt.gdn_conv_replay_bda;
        pc.ple_conv_in_addr     = rt.ple_conv_state_bda[cur_buf];
        pc.ple_conv_out_addr    = rt.ple_conv_state_bda[nxt_buf];
        pc.ple_conv_replay_addr = rt.ple_conv_replay_bda;
        pc.qsa_tail_in_addr     = rt.qsa_tail_state_bda[cur_buf];
        pc.qsa_tail_out_addr    = rt.qsa_tail_state_bda[nxt_buf];
        pc.qsa_tail_replay_addr = rt.qsa_tail_replay_bda;
        pc.commit_count         = a;
        pc.pos_base             = params.pos_base;
        pc.num_gdn_layers       = kNumGdnLayers;
        pc.num_qsa_layers       = std::min(params.rollback_num_qsa_layers, kNumMainQsaLayers + 1u);
        pc.ple_conv_dilation    = 3u;
        pc.flags                = 0u;
        pc.runtime_state_addr   = params.use_static_cb_runtime_state ? (rt.rebar_bda + 0x58F00ULL) : 0ULL;
        cmd_dispatch(cmd, gdn_conv_rollback_commit_, pc, kConvRollbackGridWgs, 1u, 1u, dispatches);
    }

    if (out_dispatches_recorded != nullptr) {
        *out_dispatches_recorded = dispatches;
    }
    return Q4Status::OK;
}

Q4Status DecodeGraphPipelines::record_cb_template(VkCommandBuffer cmd,
                                                  const SingleLayerPipelines& p1c,
                                                  const Q4ModelWeightBdas& weights,
                                                  const Q4DecodeRuntimeBdas& rt,
                                                  const Q4CbRecordParams& params,
                                                  uint32_t* out_dispatches_recorded) const {
    uint32_t total = 0u;
    uint32_t sub = 0u;
    Q4Status st = Q4Status::OK;

    switch (params.template_id) {
    case CB_TMPL_HEADLESS_M1:
    case CB_TMPL_HEADLESS_M_VERIFY:
        st = record_preamble(cmd, rt, params, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        st = record_layer_range(cmd, p1c, weights, rt, params, 0u, kNumLayers, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        st = record_final_head(cmd, p1c, weights, rt, params, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        break;

    case CB_TMPL_WAYLAND_B0:
        st = record_preamble(cmd, rt, params, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        st = record_layer_range(cmd, p1c, weights, rt, params, 0u, 10u, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        break;

    case CB_TMPL_WAYLAND_B1:
        st = record_layer_range(cmd, p1c, weights, rt, params, 10u, 20u, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        break;

    case CB_TMPL_WAYLAND_B2:
        st = record_layer_range(cmd, p1c, weights, rt, params, 20u, 30u, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        break;

    case CB_TMPL_WAYLAND_B3:
        st = record_layer_range(cmd, p1c, weights, rt, params, 30u, 40u, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        st = record_final_head(cmd, p1c, weights, rt, params, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        break;

    case CB_TMPL_MTP_DRAFT:
        st = record_mtp_draft(cmd, p1c, weights, rt, params, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        break;

    case CB_TMPL_GDN_ROLLBACK:
        st = record_gdn_rollback(cmd, p1c, rt, params, &sub);
        if (!is_ok(st)) return st;
        total += sub;
        break;

    default:
        return Q4Status::INVALID_ARGUMENT;
    }

    if (out_dispatches_recorded != nullptr) {
        *out_dispatches_recorded = total;
    }
    return Q4Status::OK;
}

} // namespace qwen4
