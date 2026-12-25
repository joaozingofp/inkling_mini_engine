#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/kv_page_abi.h"
#include "qwen4/push_constants_1c.h"
#include "qwen4/rebar_abi.h"
#include "qwen4/routing_abi.h"
#include "cpu/worker_pool.h"
#include "gpu/pipelines/single_layer_pipelines.h"
#include "io/engram_io.h"
#include "io/uring_pool.h"
#include "runtime/ert_table.h"
#include "runtime/rebar_mailbox.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"

namespace qwen4::runtime {

// ============================================================================
// Milestone 1C Single-Layer Executor (Slice A GDN+Engram & Slice B QSA+Prefill)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §5.1–§5.3
// ============================================================================

struct LayerScratchSlice {
    uint64_t        offset = 0;
    uint64_t        bytes  = 0;
    VkDeviceAddress bda    = 0;
};

// Unaliased VRAM scratch buffer layout owned by LayerExecutor.
// All offsets are 256 B aligned; tests may inspect or read back any slice.
struct LayerScratchLayout {
    LayerScratchSlice indirect_block;    // 256 B: Q4IndirectDispatchBlock
    LayerScratchSlice ert_mirror;        // 81,920 B: 80 KiB GPU ERT mirror
    LayerScratchSlice routing_plan;      // 1,280 B: Q4RoutingPlan (1,216 B)
    LayerScratchSlice h_norm;            // [4, 4, 2048] FP32
    LayerScratchSlice hc_z;              // [4, 256] FP32
    LayerScratchSlice hc_wup_out;        // [4, 4, 2048] FP32
    LayerScratchSlice mixed_attn;        // [4, 2048] FP32
    LayerScratchSlice mixed_moe;         // [4, 2048] FP32
    LayerScratchSlice inj_attn;          // [4, 4] FP32
    LayerScratchSlice inj_mlp;           // [4, 4] FP32
    LayerScratchSlice mixer_out;         // [4, 2048] FP32 (O_proj output)
    LayerScratchSlice router_logits;     // [4, 256] FP32
    LayerScratchSlice shared_gate_logit; // [4] FP32
    LayerScratchSlice swiglu_buf;        // [33, 4, 512] FP32/FP16
    LayerScratchSlice down_partials;     // [33, 4, 2048] FP32

    // Slice A (GDN + Entry-L1 PLE)
    LayerScratchSlice gdn_inproj_out;    // [4, 12352] FP32
    LayerScratchSlice gdn_ba_out;        // [4, 64] FP32
    LayerScratchSlice gdn_z;             // [4, 32, 128] FP32 contiguous z_t slice
    LayerScratchSlice gdn_q;             // [4, 16, 128] FP32
    LayerScratchSlice gdn_k;             // [4, 16, 128] FP32
    LayerScratchSlice gdn_v;             // [4, 32, 128] FP32
    LayerScratchSlice gdn_alpha;         // [4, 32] FP32
    LayerScratchSlice gdn_beta;          // [4, 32] FP32
    LayerScratchSlice gdn_o_out;         // [4, 32, 128] FP32
    LayerScratchSlice engram_kv_out;     // [4, 10240] FP32

    // Slice B (QSA Decode)
    LayerScratchSlice qsa_qkv_idx_out;   // [4, 9856] FP32
    LayerScratchSlice qsa_q_out;         // [4, 16, 256] FP16
    LayerScratchSlice qsa_q_idx_out;     // [4, 4, 128] FP16
    LayerScratchSlice qsa_w_idx;         // [4, 4] FP32 (initialized to 1/sqrt(128))
    LayerScratchSlice qsa_scores_u32;    // [4, 66048] uint32_t (up to 264k context)
    LayerScratchSlice qsa_hist_global;   // [4, 2048] uint32_t (auto-cleared by top512_select)
    LayerScratchSlice qsa_sel_blk;       // [4, 512] uint32_t
    LayerScratchSlice qsa_o_part;        // [4, 16, 64, 256] FP32
    LayerScratchSlice qsa_ml_part;       // [4, 16, 64] vec2
    LayerScratchSlice qsa_attn_out;      // [4, 16, 256] FP16

    uint64_t total_bytes = 0;
};

struct HcWeightsBda {
    VkDeviceAddress norm_w_bda          = 0; // [8192] FP32 or FP16 (+1.0)
    VkDeviceAddress w_inj_bda           = 0; // [4, 8192] FP16
    VkDeviceAddress w_down_nib_bda      = 0; // [256, 8192/2] NVFP4 nibbles
    VkDeviceAddress w_down_scl_bda      = 0; // [256, 8192/16] E4M3FN scales
    float           w_down_tensor_scale = 1.0f;
    VkDeviceAddress w_up_nib_bda        = 0; // [8192, 256/2] NVFP4 nibbles
    VkDeviceAddress w_up_scl_bda        = 0; // [8192, 256/16] E4M3FN scales
    float           w_up_tensor_scale   = 1.0f;
    bool            norm_w_is_fp16      = false;
};

struct MoeWeightsBda {
    VkDeviceAddress w_router_fp16_bda      = 0; // [256, 2048] FP16
    VkDeviceAddress w_shared_gate_fp16_bda = 0; // [1, 2048] FP16 (0 = disabled)
    VkDeviceAddress expert_arena_base_bda  = 0; // Base BDA of 1,773,568 B VRAM expert slots
    VkDeviceAddress shared_slot_bda        = 0; // BDA of folded shared expert Q4Nvfp4ExpertSlot
    uint32_t        slot_stride_bytes      = kSlot4p5Bytes;
    bool            is_mtp                 = false;
    bool            norm_topk              = true;
    bool            enable_shared_expert   = true;
    bool            swiglu_is_fp32         = false;
};

struct EngramL1WeightsBda {
    VkDeviceAddress w_kv_eng_nib_bda      = 0; // [10240, 2048/2] NVFP4 nibbles
    VkDeviceAddress w_kv_eng_scl_bda      = 0; // [10240, 2048/16] E4M3FN scales
    float           w_kv_eng_tensor_scale = 1.0f;
    VkDeviceAddress norm_weights_bda      = 0; // [3, 8192] FP32/FP16 (norm_key, norm_query, norm_conv; +1.0)
    VkDeviceAddress conv_w_bda            = 0; // [8192, 4] FP32 dilated conv1d weights
    bool            norm_w_is_fp16        = false;
    uint32_t        conv_dilation         = kPleConvDilation; // 3
};

struct SliceAWeightsBda {
    HcWeightsBda       attn_hc{};
    HcWeightsBda       mlp_hc{};
    MoeWeightsBda      moe{};
    EngramL1WeightsBda engram_l1{};

    VkDeviceAddress inproj_nib_bda      = 0; // [N, 2048/2] NVFP4 nibbles
    VkDeviceAddress inproj_scl_bda      = 0; // [N, 2048/16] E4M3FN scales
    uint32_t        inproj_n_dim        = 12288u; // 12288 (with separate ba) or 12352
    float           inproj_tensor_scale = 1.0f;
    VkDeviceAddress ba_w_fp16_bda       = 0; // optional [64, 2048] FP16
    bool            separate_ba_f16     = false;

    VkDeviceAddress conv_w_bda          = 0; // [8192, 4] FP32
    VkDeviceAddress a_log_dt_bias_bda   = 0; // [64] FP32 (A_log[32], dt_bias[32])
    VkDeviceAddress gdn_norm_weight_bda = 0; // [128] FP32 plain RMSNorm weight (NO +1.0)

    VkDeviceAddress o_proj_nib_bda      = 0; // [2048, 4096/2] NVFP4 nibbles
    VkDeviceAddress o_proj_scl_bda      = 0; // [2048, 4096/16] E4M3FN scales
    float           o_proj_tensor_scale = 1.0f;
};

struct SliceBWeightsBda {
    HcWeightsBda  attn_hc{};
    HcWeightsBda  mlp_hc{};
    MoeWeightsBda moe{};

    VkDeviceAddress qkv_idx_nib_bda      = 0; // [9856, 2048/2] NVFP4 nibbles
    VkDeviceAddress qkv_idx_scl_bda      = 0; // [9856, 2048/16] E4M3FN scales
    uint32_t        qkv_idx_n_dim        = 9856u; // Q(4096)+gate(4096)+K(512)+V(512)+q_idx(512)+k_idx(128)
    float           qkv_idx_tensor_scale = 1.0f;

    VkDeviceAddress norm_weights_bda     = 0; // [768] FP32 (q_norm[256], k_norm[256], q_idx_norm[128], k_idx_norm[128])

    VkDeviceAddress o_proj_nib_bda       = 0; // [2048, 4096/2] NVFP4 nibbles
    VkDeviceAddress o_proj_scl_bda       = 0; // [2048, 4096/16] E4M3FN scales
    float           o_proj_tensor_scale  = 1.0f;
};

struct LayerStageTimings {
    double engram_poll_us     = 0.0;
    double engram_kv_us       = 0.0;
    double engram_fuse_us     = 0.0;
    double hc_pre_us          = 0.0;
    double gdn_inproj_us      = 0.0;
    double gdn_conv_us        = 0.0;
    double gdn_decode_us      = 0.0;
    double qsa_qkv_us         = 0.0;
    double qsa_append_us      = 0.0;
    double qsa_idx_hist_us    = 0.0;
    double qsa_idx_select_us  = 0.0;
    double qsa_sparse_attn_us = 0.0;
    double qsa_reduce_us      = 0.0;
    double o_proj_us          = 0.0;
    double hc_post_us         = 0.0;
    double router_gemv_us     = 0.0;
    double router_dispatch_us = 0.0;
    double moe_gate_up_us     = 0.0;
    double moe_down_us        = 0.0;
    double moe_merge_us       = 0.0;
    double total_gpu_us       = 0.0;
    double wall_us            = 0.0;
};

struct ForcedErtExpertSpec {
    uint32_t     expert_id     = 0u;
    Q4ExpertTier tier          = Q4ExpertTier::LOC_VRAM_SLOT;
    uint8_t      format_id     = static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
    uint32_t     vram_slot_idx = kErtInvalidVramSlot;
    uint32_t     ram_slot_idx  = kErtInvalidRamSlot;
    void*        ram_ptr       = nullptr;
};

struct SliceARunParams {
    uint32_t        layer_id            = 0u;
    uint32_t        active_m            = 1u; // 1..4
    uint32_t        token_seq           = 1u;
    VkDeviceAddress x_bda               = 0;  // [M, 4, 2048] FP32 residual stream (in/out)
    VkDeviceAddress gdn_s_in_bda        = 0;  // [32, 128, 128] FP32 S_commit (read-only)
    VkDeviceAddress gdn_s_out_bda       = 0;  // [32, 128, 128] FP32 S_work
    VkDeviceAddress gdn_conv_in_bda     = 0;  // [3, 8192] FP32 conv_buf[cur] (read-only)
    VkDeviceAddress gdn_conv_out_bda    = 0;  // [3, 8192] FP32 conv_buf[cur^1]
    VkDeviceAddress gdn_conv_replay_bda = 0;  // optional [3, 8192] FP32 conv replay

    // Entry-L1 PLE / Engram (runs before Layer-1 attn HC when enabled)
    bool            enable_engram_l1         = false;
    VkDeviceAddress ple_x_cached_bda = 0; // Optional cached staging, [4, 2048]
    VkDeviceAddress engram_conv_in_bda       = 0; // [9, 8192] FP32 (288 KiB, read-only)
    VkDeviceAddress engram_conv_out_bda      = 0; // [9, 8192] FP32 (288 KiB)
    VkDeviceAddress engram_conv_replay_bda   = 0; // optional [3, 8192] FP32 replay
    const uint32_t* engram_token_ids         = nullptr; // [active_m] token IDs for EngramReader
    const uint32_t* engram_prev_ctx          = nullptr; // optional [2] (t_{-2}, t_{-1})
    uint32_t*       engram_next_ctx_out      = nullptr; // optional [2] updated context
    bool            engram_rows_prepopulated = false;   // true if caller already filled m_rebar.engram_l1_rows

    bool            finalize_moe_merge  = true;
    bool            skip_moe            = false;
    bool            record_timestamps   = true;
    uint64_t        watchdog_timeout_us = 200000ULL;
    uint32_t        poll_backoff_ticks  = 100u; // 1 us at 100 MHz clockRealtimeEXT()
    float           norm_eps            = 1e-6f;
    bool            w_up_apply_sigmoid  = true;

    SliceAWeightsBda weights{};
};

struct SliceARunResult {
    LayerStageTimings    timings{};
    io::EngramFetchStats engram_stats{};
    uint32_t             cpu_moe_requests_serviced = 0u;
    uint32_t             cpu_moe_experts_evaluated = 0u;
    uint32_t             watchdog_tripped          = REBAR_WD_OK;
};

struct SliceARollbackParams {
    uint32_t        commit_count        = 1u; // a in {1, 2, 3}
    uint32_t        replay_stride_m     = 4u;
    uint32_t        num_gdn_layers      = 1u;
    VkDeviceAddress gdn_s_commit_bda    = 0;
    VkDeviceAddress gdn_s_work_bda      = 0;
    VkDeviceAddress gdn_k_replay_bda    = 0; // 0 => executor scratch gdn_k
    VkDeviceAddress gdn_v_replay_bda    = 0; // 0 => executor scratch gdn_v
    VkDeviceAddress gdn_a_replay_bda    = 0; // 0 => executor scratch gdn_alpha
    VkDeviceAddress gdn_b_replay_bda    = 0; // 0 => executor scratch gdn_beta

    bool            rollback_gdn_conv   = true;
    VkDeviceAddress gdn_conv_w_bda      = 0;
    VkDeviceAddress gdn_conv_in_bda     = 0;
    VkDeviceAddress gdn_conv_out_bda    = 0;
    VkDeviceAddress gdn_conv_replay_bda = 0;

    bool            rollback_engram_conv   = false;
    VkDeviceAddress engram_conv_w_bda      = 0;
    VkDeviceAddress engram_conv_in_bda     = 0;
    VkDeviceAddress engram_conv_out_bda    = 0;
    VkDeviceAddress engram_conv_replay_bda = 0;
    uint32_t        engram_conv_dilation   = kPleConvDilation;
};

struct SliceBDecodeParams {
    uint32_t        layer_id               = 3u;
    uint32_t        active_m               = 1u; // 1..4
    uint32_t        pos_base               = 0u; // 0..264,191
    uint32_t        token_seq              = 1u;
    uint32_t        sink_blocks            = 4u;
    uint32_t        local_blocks           = 64u;
    uint32_t        num_splits             = 8u; // 1..64
    uint32_t        k_top                  = 512u;
    uint32_t        rotary_dim             = kQsaRotaryDim; // 64
    float           rope_theta             = static_cast<float>(kRopeThetaU32);
    float           inv_sqrt_d             = 0.0625f; // 1 / sqrt(256)
    float           norm_eps               = 1e-6f;

    VkDeviceAddress x_bda                  = 0; // [M, 4, 2048] FP32 residual stream (in/out)
    VkDeviceAddress kv_page_bda_table_bda  = 0; // [num_kv_pages] uint64_t
    VkDeviceAddress idx_page_bda_table_bda = 0; // [num_idx_pages] uint64_t
    VkDeviceAddress idx_tail_in_bda        = 0; // [4, 128] FP32 (read-only)
    VkDeviceAddress idx_tail_out_bda       = 0; // [4, 128] FP32
    VkDeviceAddress idx_tail_replay_bda    = 0; // optional [3, 128] FP32
    VkDeviceAddress w_idx_bda              = 0; // optional [M, 4] FP32 (0 => 1/sqrt(128))

    bool            finalize_moe_merge     = true;
    bool            skip_moe               = false;
    bool            record_timestamps      = true;
    uint64_t        watchdog_timeout_us    = 200000ULL;
    uint32_t        poll_backoff_ticks     = 100u;
    bool            w_up_apply_sigmoid     = true;

    SliceBWeightsBda weights{};
};

struct SliceBDecodeResult {
    LayerStageTimings timings{};
    uint32_t          num_blocks                = 0u;
    uint32_t          num_sel_blocks            = 0u;
    uint32_t          cpu_moe_requests_serviced = 0u;
    uint32_t          cpu_moe_experts_evaluated = 0u;
    uint32_t          watchdog_tripped          = REBAR_WD_OK;
};

struct SliceBIndexerOnlyParams {
    uint32_t        active_m               = 1u; // 1..4
    uint32_t        num_blocks             = 1u; // up to 66,048
    uint32_t        pos_base               = 0u;
    uint32_t        sink_blocks            = 4u;
    uint32_t        local_blocks           = 64u;
    uint32_t        k_top                  = 512u;
    VkDeviceAddress idx_page_bda_table_bda = 0;
    VkDeviceAddress q_idx_bda              = 0; // [M, 4, 128] FP16
    VkDeviceAddress w_idx_bda              = 0; // 0 => executor default 1/sqrt(128)
    VkDeviceAddress scores_u32_out_bda     = 0; // 0 => scratch().qsa_scores_u32.bda
    VkDeviceAddress out_blk_ids_bda        = 0; // 0 => scratch().qsa_sel_blk.bda
};

struct SliceBRollbackParams {
    uint32_t               commit_count           = 1u; // a in {1, 2, 3}
    uint32_t               pos_base               = 0u;
    uint32_t               num_qsa_layers         = 1u; // 1 or 11 (10 main + 1 MTP)
    const VkDeviceAddress* norm_weights_bda       = nullptr; // [num_qsa_layers]
    const VkDeviceAddress* idx_page_bda_table_bda = nullptr; // [num_qsa_layers]
    const VkDeviceAddress* idx_tail_in_bda        = nullptr; // [num_qsa_layers]
    const VkDeviceAddress* idx_tail_out_bda       = nullptr; // [num_qsa_layers]
    const VkDeviceAddress* idx_tail_replay_bda    = nullptr; // [num_qsa_layers]
    bool                   rebuild_partial_block  = false;
    uint32_t               rotary_dim             = kQsaRotaryDim;
    float                  rope_theta             = static_cast<float>(kRopeThetaU32);
    float                  norm_eps               = 1e-6f;
};

struct SliceBPrefillParams {
    bool            use_nvfp4_kv          = false; // false = FP16 (SPEC_KV_MODE=0), true = NVFP4 (SPEC_KV_MODE=1)
    VkBuffer        q_buf                 = VK_NULL_HANDLE;
    uint64_t        q_offset              = 0;
    uint64_t        q_range               = VK_WHOLE_SIZE;
    VkBuffer        k_buf                 = VK_NULL_HANDLE;
    uint64_t        k_offset              = 0;
    uint64_t        k_range               = VK_WHOLE_SIZE;
    VkBuffer        v_buf                 = VK_NULL_HANDLE;
    uint64_t        v_offset              = 0;
    uint64_t        v_range               = VK_WHOLE_SIZE;
    VkBuffer        o_buf                 = VK_NULL_HANDLE;
    uint64_t        o_offset              = 0;
    uint64_t        o_range               = VK_WHOLE_SIZE;
    VkDeviceAddress kv_page_bda_table_bda = 0; // Required when use_nvfp4_kv == true
    uint32_t        q_sub_offset          = 0u;
    uint32_t        q_len                 = 256u;
    uint32_t        kv_len                = 256u;
    uint32_t        kv_q_offset           = 0u;
    float           inv_sqrt_d            = 0.0625f;
    uint32_t        warmup_iters          = 0u;
    uint32_t        timed_iters           = 1u;
};

struct SliceBPrefillResult {
    double avg_gpu_us      = 0.0;
    double achieved_tflops = 0.0;
};

class LayerExecutor {
public:
    LayerExecutor() noexcept = default;
    ~LayerExecutor();

    LayerExecutor(const LayerExecutor&) = delete;
    LayerExecutor& operator=(const LayerExecutor&) = delete;

    // Initializes scratch VRAM, timestamp query pool, command buffer, fence, and FA-2 descriptor pool.
    // Reuses `staging` (if non-null) to stay strictly within the 130 MiB Vulkan GTT budget.
    Q4Status init(const VkContext& vk,
                  RebarMailbox& rebar,
                  ErtTable& ert,
                  cpu::WorkerPool& workers,
                  const SingleLayerPipelines& pipelines,
                  StagingRing* staging = nullptr,
                  io::UringPool* uring_pool = nullptr,
                  io::EngramReader* engram_reader = nullptr,
                  std::string* err = nullptr);

    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    VkBuffer scratch_buffer() const noexcept { return scratch_buf_; }
    const LayerScratchLayout& scratch() const noexcept { return scratch_; }
    double timestamp_period_ns() const noexcept { return timestamp_period_ns_; }

    // Synchronizes host ErtTable (80 KiB) -> GPU ERT mirror in VRAM.
    Q4Status upload_ert_to_gpu(std::string* err = nullptr);

    // Configures a forced ERT split for `layer_id` (e.g. (8V/0R), (4V/4R), (0V/8R)),
    // enforces HQ-1..HQ-3 via ErtTable::set_entry, and syncs the 80 KiB ERT mirror to GPU.
    Q4Status configure_forced_ert_split(uint32_t layer_id,
                                        const std::vector<ForcedErtExpertSpec>& specs,
                                        uint32_t num_layers = kNumLayers,
                                        std::string* err = nullptr);

    // Synchronous VRAM <-> Host helpers for test setup & non-tautological intermediate readback.
    Q4Status upload_host_to_vram(const void* src_host,
                                 size_t bytes,
                                 VkBuffer dst_vram_buf,
                                 uint64_t dst_vram_offset,
                                 std::string* err = nullptr) const;

    Q4Status read_vram_to_host(VkBuffer src_vram_buf,
                               uint64_t src_vram_offset,
                               void* dst_host,
                               size_t bytes,
                               std::string* err = nullptr) const;

    // Slice A: Gated DeltaNet + optional Entry-L1 PLE/Engram + HC + Hybrid MoE.
    Q4Status execute_slice_a(const SliceARunParams& params,
                             SliceARunResult* out_result = nullptr,
                             std::string* err = nullptr);

    // Slice A: 0-ULP MTP rollback commit for GDN S_commit, GDN conv1d, and 288 KiB dilated PLE conv1d.
    Q4Status rollback_slice_a(const SliceARollbackParams& params,
                              double* out_gpu_us = nullptr,
                              std::string* err = nullptr);

    // Slice B: QSA Decode (up to 264k context, M in {1,3,4}, partial RoPE 64/256, native NVFP4 KV) + HC + Hybrid MoE.
    Q4Status execute_slice_b_decode(const SliceBDecodeParams& params,
                                    SliceBDecodeResult* out_result = nullptr,
                                    std::string* err = nullptr);

    // Slice B: Standalone QSA indexer score_hist -> top512_select (for 264k / 66k zero-ties / num_blocks % 4 != 0).
    Q4Status execute_slice_b_indexer_only(const SliceBIndexerOnlyParams& params,
                                          double* out_hist_us = nullptr,
                                          double* out_select_us = nullptr,
                                          std::string* err = nullptr);

    // Slice B: 0-ULP partial-block tail rollback across 1 or 11 QSA layers (pos_base % 4 != 0 safe).
    Q4Status rollback_slice_b_idx_tail(const SliceBRollbackParams& params,
                                       double* out_gpu_us = nullptr,
                                       std::string* err = nullptr);

    // Slice B: Prefill Q_sub=256 FlashAttention-2 HD=256 (Symmetric Split-D Br=64 x Bc=32, FP16 or NVFP4).
    Q4Status execute_slice_b_prefill_fa2(const SliceBPrefillParams& params,
                                         SliceBPrefillResult* out_result = nullptr,
                                         std::string* err = nullptr);

    // Generic GPU timestamp roofline benchmark helper (records warmup + timed iterations in 1 CB).
    Q4Status benchmark_kernel_us(const std::function<void(VkCommandBuffer)>& record_dispatch_fn,
                                 uint32_t warmup_iters,
                                 uint32_t timed_iters,
                                 double* out_avg_us,
                                 std::string* err = nullptr);

    // Barrier helper exposed for custom benchmark lambdas.
    static void cmd_compute_barrier(VkCommandBuffer cmd) noexcept;
    static void cmd_compute_to_indirect_barrier(VkCommandBuffer cmd) noexcept;

private:
    static constexpr uint32_t kMaxTimestampQueries = 64u;

    Q4Status allocate_scratch_and_sync(std::string* err);
    Q4Status submit_and_serve_rebar(VkCommandBuffer cmd,
                                    bool run_engram_async,
                                    const SliceARunParams* engram_params,
                                    uint32_t engram_target_seq,
                                    io::EngramFetchStats* out_engram_stats,
                                    uint32_t* out_reqs_serviced,
                                    uint32_t* out_experts_evaluated,
                                    std::string* err);

    void service_cpu_moe_request(uint32_t req_seq, uint32_t* out_experts_evaluated) noexcept;

    void record_hc_pre(VkCommandBuffer cmd,
                       const HcWeightsBda& hc,
                       VkDeviceAddress x_bda,
                       uint32_t active_m,
                       float norm_eps,
                       bool w_up_apply_sigmoid) const noexcept;

    void record_hc_post_and_moe(VkCommandBuffer cmd,
                                const HcWeightsBda& hc,
                                const MoeWeightsBda& moe,
                                VkDeviceAddress x_bda,
                                VkDeviceAddress mixer_out_bda,
                                uint32_t layer_id,
                                uint32_t active_m,
                                uint32_t token_seq,
                                uint32_t next_req_seq,
                                float norm_eps,
                                bool w_up_apply_sigmoid,
                                bool finalize_moe_merge,
                                uint64_t watchdog_timeout_ticks,
                                uint32_t poll_backoff_ticks,
                                bool record_timestamps,
                                uint32_t* q_idx,
                                uint32_t* q_hc_post_start,
                                uint32_t* q_hc_post_end,
                                uint32_t* q_rtr_gemv_end,
                                uint32_t* q_rtr_disp_end,
                                uint32_t* q_moe_gu_end,
                                uint32_t* q_moe_dn_end,
                                uint32_t* q_moe_merge_end) const noexcept;

    Q4Status read_timestamps(uint32_t count, std::vector<uint64_t>* out_ticks, std::string* err) const;
    double ticks_to_us(uint64_t t0, uint64_t t1) const noexcept;

    const VkContext*            vk_            = nullptr;
    RebarMailbox*               rebar_         = nullptr;
    ErtTable*                   ert_           = nullptr;
    cpu::WorkerPool*            workers_       = nullptr;
    const SingleLayerPipelines* pipelines_     = nullptr;
    StagingRing*                staging_       = nullptr;
    io::UringPool*              uring_pool_    = nullptr;
    io::EngramReader*           engram_reader_ = nullptr;

    bool initialized_ = false;
    double timestamp_period_ns_ = 1.0;

    VkBuffer        scratch_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory  scratch_mem_ = VK_NULL_HANDLE;
    VkDeviceAddress scratch_bda_ = 0;
    LayerScratchLayout scratch_{};

    // Optional fallback staging buffer ONLY if caller passed staging == nullptr
    VkBuffer        fallback_stg_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory  fallback_stg_mem_ = VK_NULL_HANDLE;
    VkDeviceAddress fallback_stg_bda_ = 0;
    void*           fallback_stg_map_ = nullptr;
    uint64_t        fallback_stg_bytes_ = 0;

    VkCommandBuffer cmd_       = VK_NULL_HANDLE;
    VkFence         fence_     = VK_NULL_HANDLE;
    VkQueryPool     ts_pool_   = VK_NULL_HANDLE;
    VkDescriptorPool fa2_dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet  fa2_dset_  = VK_NULL_HANDLE;

    uint32_t next_engram_seq_ = 1u;

    // 64 B-aligned host scratch for 5-core AVX2 CPU MoE execution (avoids uncached ReBAR reads in hot loop)
    alignas(64) float cpu_x_cache_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_x_sub_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_y_sub_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_accum_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_mid_scratch_[kRebarMaxM][kMoeInterDim]{};
};

} // namespace qwen4::runtime
