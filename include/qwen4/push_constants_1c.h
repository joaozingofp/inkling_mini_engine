#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// Milestone 1C Push-Constant ABI Contracts (ALL 20 Shaders)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §5.1–§5.2, EMPIRICAL_BASELINE.md §8.5,
// and existing Gate 0.8D shaders in shaders/decode/ and shaders/prefill/.
//
// HARD RULES:
// 1. Every PC struct MUST satisfy sizeof(PC) <= 128 B (Vulkan minimum push-constant limit).
// 2. Little-endian, natural 8 B alignment for uint64_t BDA pointers, ZERO implicit padding.
// 3. Exact byte-for-byte parity with GLSL `layout(push_constant) uniform PC { ... } pc;`.
// ============================================================================

inline constexpr uint32_t kMaxPushConstantBytes = 128u;

// ----------------------------------------------------------------------------
// Shared Bitflags & Modes
// ----------------------------------------------------------------------------

// PcHcPreMixRebarMerge::flags
enum Q4HcPreFlags : uint32_t {
    HC_PRE_FLAG_NONE        = 0u,
    HC_PRE_FLAG_MERGE_MOE   = 1u << 0, // Merge prev GPU down_partials + M_REBAR CPU partial into X
    HC_PRE_FLAG_NORM_AND_INJ= 1u << 1, // Compute h_norm = hc_norm(X) (+1.0) & inj = 2*sigmoid((W_inj@h_norm)/4)
    HC_PRE_FLAG_COMBINE_WUP = 1u << 2, // Combine w_up_out [M,4,2048] with h_norm -> mixed_out [M,2048]
    HC_PRE_FLAG_OUT_FP16    = 1u << 3, // Write mixed_out as FP16 instead of FP32
    HC_PRE_FLAG_NORM_W_FP16     = 1u << 4, // norm_w_addr stores FP16 weights instead of FP32
    HC_PRE_FLAG_POLL_REBAR      = 1u << 5, // Wave-0 Lane-0 ONLY rebar_poll_cpu_moe() when prev_routing_plan.num_cpu_misses > 0
    HC_PRE_FLAG_DYNAMIC_REQ_SEQ = 1u << 6, // M1E Slice 2: target_req_seq = host_in.base_moe_req_seq + pc.target_req_seq
};

// PcHcPostMixerPreMoe::flags
enum Q4HcPostFlags : uint32_t {
    HC_POST_FLAG_NONE            = 0u,
    HC_POST_FLAG_ADD_MIXER       = 1u << 0, // X[s] += inj_in[s] * mixer_out
    HC_POST_FLAG_NORM_AND_INJ    = 1u << 1, // Compute h_norm = hc_norm(X) (+1.0) & inj_out
    HC_POST_FLAG_COMBINE_WUP     = 1u << 2, // Combine w_up_out [M,4,2048] with h_norm -> mixed_out [M,2048]
    HC_POST_FLAG_MIXER_FP16      = 1u << 3, // mixer_out_addr stores FP16 instead of FP32
    HC_POST_FLAG_OUT_FP16        = 1u << 4, // Write mixed_out as FP16 instead of FP32
    HC_POST_FLAG_MIRROR_TO_REBAR = 1u << 5, // Mirror FP32 mixed_out to rebar_gpu_to_cpu_x_addr for CPU MoE
    HC_POST_FLAG_NORM_W_FP16     = 1u << 6, // norm_w_addr stores FP16 weights instead of FP32
};

// PcHcWupCombineNvfp4::flags
enum Q4HcWupCombineFlags : uint32_t {
    HC_WUP_COMBINE_FLAG_NONE            = 0u,
    HC_WUP_COMBINE_FLAG_OUT_FP16        = 1u << 0, // Write mixed_out as FP16 instead of FP32
    HC_WUP_COMBINE_FLAG_MIRROR_TO_REBAR = 1u << 1, // Mirror FP32 mixed_out to rebar_mirror_addr (m_rebar.gpu_to_cpu_x)
};

// PcDenseNvfp4Gemv::act_mode
enum Q4DenseActMode : uint32_t {
    DENSE_ACT_NONE    = 0u,
    DENSE_ACT_SILU    = 1u,
    DENSE_ACT_SIGMOID = 2u,
};

// PcDenseNvfp4Gemv::flags
enum Q4DenseGemvFlags : uint32_t {
    DENSE_FLAG_NONE             = 0u,
    DENSE_FLAG_X_IS_FP32        = 1u << 0,
    DENSE_FLAG_Y_IS_FP16        = 1u << 1,
    DENSE_FLAG_ACCUMULATE_Y     = 1u << 2, // y = y + out
    DENSE_FLAG_ONE_ROW_PER_WG   = 1u << 3, // M1E Slice 4.5: 1 row/WG, 4-wave split-K (grid.x = n_dim)
    DENSE_FLAG_PLE_STRIDE_10240 = 1u << 4, // M1E Slice 4.5: output stride = 10240 floats (L1 PLE [M, 10240])
    DENSE_FLAG_X_STRIDE_PAD64   = 1u << 5, // Slice 6 Part C: input X per-token stride = k_dim + 64 (breaks L0 set aliasing)
};

// PcRouterFp16Gemv::flags
enum Q4RouterGemvFlags : uint32_t {
    ROUTER_GEMV_FLAG_NONE            = 0u,
    ROUTER_GEMV_FLAG_X_IS_FP32       = 1u << 0,
    ROUTER_GEMV_FLAG_SHARED_GATE_FP32 = 1u << 1, // w_shared_gate_addr stores FP32 (.q4k sub_idx 36/67)
    ROUTER_GEMV_FLAG_ONE_ROW_PER_WG  = 1u << 2,  // M1E Slice 4.5: 1 expert/WG, 4-wave split-K (grid.x = 256)
};

// PcRouterTop8ErtDispatch::flags
enum Q4RouterDispatchFlags : uint32_t {
    ROUTER_DISP_FLAG_NONE                = 0u,
    ROUTER_DISP_FLAG_NORM_TOPK           = 1u << 0, // Renormalize Top-8 softmax probabilities
    ROUTER_DISP_FLAG_SHARED_EXPERT       = 1u << 1, // Append folded shared expert into Q4RoutingPlan
    ROUTER_DISP_FLAG_DYNAMIC_STEP        = 1u << 2, // M1E Slice 2: read token_seq, base_moe_req_seq, resskip from M_REBAR host_in
    ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE  = 1u << 3, // M1G Slice 2: shared expert runs via separate Q8_0_BLK32 shaders (cmds[0..1].y = num_vram)
};

// PcMoeNvfp4GateUpSwiglu::flags & PcMoeNvfp4DownProj::flags
enum Q4MoeFlags : uint32_t {
    MOE_FLAG_NONE          = 0u,
    MOE_FLAG_X_IS_FP32     = 1u << 0, // Input X is FP32 (gate_up)
    MOE_FLAG_SWIGLU_FP32   = 1u << 1, // Intermediate swiglu_buf is FP32 (default FP16)
};

// PcGdnInprojNvfp4::flags
enum Q4GdnInprojFlags : uint32_t {
    GDN_INPROJ_FLAG_NONE            = 0u,
    GDN_INPROJ_FLAG_X_IS_FP32       = 1u << 0,
    GDN_INPROJ_FLAG_SEPARATE_BA_F16 = 1u << 1,
    GDN_INPROJ_FLAG_FUSE_Z          = 1u << 2, // M1E Slice 3: fuse in_proj_z [z_n_dim, K] with independent tensor_scale_z
};

// PcGdnConv1dSiluL2norm::flags
enum Q4GdnConvFlags : uint32_t {
    GDN_CONV_FLAG_NONE                 = 0u,
    GDN_CONV_FLAG_ROLLBACK_COMMIT_ONLY = 1u << 0, // Replay active_m (commit_count) from conv_replay_addr (0-ULP)
};

// PcGatedDeltanetDecode::flags
enum Q4GdnDecodeFlags : uint32_t {
    GDN_DECODE_FLAG_NONE              = 0u,
    GDN_DECODE_FLAG_APPLY_GATED_NORM  = 1u << 0, // Apply Qwen4MoeTextRMSNormGated (plain weight, NO +1.0, * sigmoid(z_t))
    GDN_DECODE_FLAG_OUT_FP16          = 1u << 1,
    GDN_DECODE_FLAG_OUT_STRIDE_PAD64  = 1u << 2, // Slice 6 Part C: o_out per-token stride = 4160 floats (+64 pad)
};

// PcEngramL1GateConvFuse::flags
enum Q4EngramFuseFlags : uint32_t {
    ENGRAM_FUSE_FLAG_NONE                 = 0u,
    ENGRAM_FUSE_FLAG_ROLLBACK_COMMIT_ONLY = 1u << 0, // Replay active_m (commit_count) from conv_replay_addr (0-ULP)
    ENGRAM_FUSE_FLAG_NORM_W_FP16          = 1u << 1,
};

// PcQsaQkvIdxNvfp4::flags
enum Q4QsaQkvIdxFlags : uint32_t {
    QSA_QKVIDX_FLAG_NONE         = 0u,
    QSA_QKVIDX_FLAG_X_IS_FP32    = 1u << 0,
    QSA_QKVIDX_FLAG_MERGED_4PROJ = 1u << 1, // M1E Slice 3: merged 4-proj (Q+gate[8192], K[512], V[512], idx_qk[640]) planar-M
};

// PcQsaRopeKvNvfp4Append::flags
enum Q4QsaAppendFlags : uint32_t {
    QSA_APPEND_FLAG_NONE                 = 0u,
    QSA_APPEND_FLAG_ROLLBACK_TAIL_ONLY   = 1u << 0, // Replay active_m (commit_count) raw k_idx into idx_tail_out (0-ULP)
    QSA_APPEND_FLAG_REBUILD_PARTIAL_BLK  = 1u << 1, // Re-emit partial FP8 indexer block after tail replay
};

// PcQsaSplitkLseReduce::flags
enum Q4QsaReduceFlags : uint32_t {
    QSA_REDUCE_FLAG_NONE               = 0u,
    QSA_REDUCE_FLAG_APPLY_SIGMOID_GATE = 1u << 0, // Multiply attn_out by sigmoid(gate) before O_proj
    QSA_REDUCE_FLAG_GATE_IS_FP16       = 1u << 1, // gate_addr stores FP16 instead of FP32
};

// ============================================================================
// 1. SHARED SHADERS (7)
// ============================================================================

// 1.1 hc_pre_mix_rebar_merge.comp (WG=(256,1,1), grid=(1,1,1) — #56, #58, #59)
struct alignas(8) PcHcPreMixRebarMerge {
    uint64_t x_addr;                  // +0x00: [M, 4, 2048] FP32 residual stream X (in/out)
    uint64_t h_norm_addr;             // +0x08: [M, 4, 2048] FP32 hc_norm(X)
    uint64_t norm_w_addr;             // +0x10: [8192] FP32/FP16 hc_norm weight (+1.0)
    uint64_t w_inj_or_wup_addr;       // +0x18: [4, 8192] FP16 W_inj (NORM_AND_INJ) OR [M, 4, 2048] FP32 w_up_out (COMBINE_WUP)
    uint64_t inj_or_mixed_out_addr;   // +0x20: [M, 4] FP32 inj_out (NORM_AND_INJ) OR [M, 2048] FP32/FP16 mixed_out (COMBINE_WUP)
    uint64_t prev_down_partials_addr; // +0x28: [33, M, 2048] FP32 prev GPU MoE down partials
    uint64_t prev_routing_plan_addr;  // +0x30: Q4RoutingPlan BDA of prev layer
    uint64_t prev_inj_addr;           // +0x38: [M, 4] FP32 prev inj_mlp
    uint64_t rebar_bda;               // +0x40: 2 MiB M_REBAR BDA (rebar_poll_cpu_moe + cpu_summed_partial)
    uint64_t watchdog_timeout_ticks;  // +0x48: 100 MHz clockRealtimeEXT() watchdog ticks
    uint32_t active_m;                // +0x50: 1..4
    uint32_t target_req_seq;          // +0x54: expected monotonic cpu_done_flag >= target_req_seq
    uint32_t poll_backoff_ticks;      // +0x58: Wave-0 Lane-0 backoff ticks (e.g. 100 = 1 us)
    uint32_t flags;                   // +0x5C: Q4HcPreFlags
    float    norm_eps;                // +0x60: 1e-6f
    uint32_t pad0;                    // +0x64: 0
};
static_assert(sizeof(PcHcPreMixRebarMerge) == 104u);
static_assert(sizeof(PcHcPreMixRebarMerge) <= kMaxPushConstantBytes);
static_assert(alignof(PcHcPreMixRebarMerge) == 8u);
static_assert(offsetof(PcHcPreMixRebarMerge, rebar_bda) == 0x40u);
static_assert(offsetof(PcHcPreMixRebarMerge, active_m) == 0x50u);
static_assert(offsetof(PcHcPreMixRebarMerge, norm_eps) == 0x60u);

// 1.2 hc_post_mixer_pre_moe.comp (WG=(256,1,1), grid=(1,1,1))
struct alignas(8) PcHcPostMixerPreMoe {
    uint64_t x_addr;                  // +0x00: [M, 4, 2048] FP32 residual stream X (in/out)
    uint64_t mixer_out_addr;          // +0x08: [M, 2048] FP32/FP16 mixer output (O_proj)
    uint64_t inj_in_addr;             // +0x10: [M, 4] FP32 inj_attn
    uint64_t h_norm_addr;             // +0x18: [M, 4, 2048] FP32 hc_norm(X)
    uint64_t norm_w_addr;             // +0x20: [8192] FP32/FP16 hc_norm weight (+1.0)
    uint64_t w_inj_or_wup_addr;       // +0x28: [4, 8192] FP16 W_inj (NORM_AND_INJ) OR [M, 4, 2048] FP32 w_up_out (COMBINE_WUP)
    uint64_t inj_or_mixed_out_addr;   // +0x30: [M, 4] FP32 inj_mlp (NORM_AND_INJ) OR [M, 2048] FP32/FP16 mixed_moe (COMBINE_WUP)
    uint64_t rebar_gpu_to_cpu_x_addr; // +0x38: optional m_rebar.gpu_to_cpu_x BDA (MIRROR_TO_REBAR)
    uint32_t active_m;                // +0x40: 1..4
    uint32_t flags;                   // +0x44: Q4HcPostFlags
    float    norm_eps;                // +0x48: 1e-6f
    uint32_t pad0;                    // +0x4C: 0
};
static_assert(sizeof(PcHcPostMixerPreMoe) == 80u);
static_assert(sizeof(PcHcPostMixerPreMoe) <= kMaxPushConstantBytes);
static_assert(alignof(PcHcPostMixerPreMoe) == 8u);
static_assert(offsetof(PcHcPostMixerPreMoe, rebar_gpu_to_cpu_x_addr) == 0x38u);
static_assert(offsetof(PcHcPostMixerPreMoe, active_m) == 0x40u);

// 1.2b hc_wup_combine_nvfp4.comp (M1E Slice 3: Fused full-GPU HC W_up [8192,256] NVFP4 + Sigmoid + 4-stream COMBINE_WUP)
// WG=(128,1,1) = 4 Wave32s/WG, grid=(512,1,1) = 1 Wave32 per hidden dim d in [0..2047], all 32 lanes active (4 streams x 8 k_blks).
struct alignas(8) PcHcWupCombineNvfp4 {
    uint64_t z256_addr;         // +0x00: [M, 256] FP32 hc_z256
    uint64_t w_nib_addr;        // +0x08: [8192, 128] planar NVFP4 e2m1 nibbles (W_up)
    uint64_t w_scl_addr;        // +0x10: [8192, 16] planar e4m3fn uint8 scales (W_up)
    uint64_t h_norm_addr;       // +0x18: [M, 4, 2048] FP32 hc_norm(X)
    uint64_t mixed_out_addr;    // +0x20: [M, 2048] FP32 (or FP16 if OUT_FP16)
    uint64_t rebar_mirror_addr; // +0x28: optional m_rebar.gpu_to_cpu_x BDA (MIRROR_TO_REBAR)
    uint32_t active_m;          // +0x30: 1..4
    uint32_t k_dim;             // +0x34: 256
    uint32_t hidden_dim;        // +0x38: 2048
    float    tensor_scale;      // +0x3C: W_up Tier-1 per-tensor FP32 scale
    uint32_t flags;             // +0x40: Q4HcWupCombineFlags
    uint32_t pad0;              // +0x44: 0
};
static_assert(sizeof(PcHcWupCombineNvfp4) == 72u);
static_assert(sizeof(PcHcWupCombineNvfp4) <= kMaxPushConstantBytes);
static_assert(alignof(PcHcWupCombineNvfp4) == 8u);
static_assert(offsetof(PcHcWupCombineNvfp4, active_m) == 0x30u);
static_assert(offsetof(PcHcWupCombineNvfp4, tensor_scale) == 0x3Cu);

// 1.3 dense_nvfp4_gemv.comp (full-32-CU NVFP4 GEMV: HC W_down/W_up, O_proj, W_KV_eng, W_eh)
struct alignas(8) PcDenseNvfp4Gemv {
    uint64_t x_addr;       // +0x00: [M, K] FP16 or FP32 input activations
    uint64_t w_nib_addr;   // +0x08: [N, K/2] planar NVFP4 e2m1 nibbles
    uint64_t w_scl_addr;   // +0x10: [N, K/16] planar e4m3fn uint8 scales
    uint64_t y_addr;       // +0x18: [M, N] FP32 or FP16 output
    uint64_t bias_addr;    // +0x20: optional [N] FP32 bias (0 = none)
    uint32_t m_count;      // +0x28: 1..4
    uint32_t n_dim;        // +0x2C: output rows (256, 2048, 8192, 10240, ...)
    uint32_t k_dim;        // +0x30: input cols (256, 2048, 4096, 8192; multiple of 64)
    float    tensor_scale; // +0x34: per-tensor FP32 scale (includes e.g. 0.25f for W_down/4.0)
    uint32_t act_mode;     // +0x38: Q4DenseActMode (0=NONE, 1=SILU, 2=SIGMOID)
    uint32_t flags;        // +0x3C: Q4DenseGemvFlags
};
static_assert(sizeof(PcDenseNvfp4Gemv) == 64u);
static_assert(sizeof(PcDenseNvfp4Gemv) <= kMaxPushConstantBytes);
static_assert(alignof(PcDenseNvfp4Gemv) == 8u);
static_assert(offsetof(PcDenseNvfp4Gemv, m_count) == 0x28u);
static_assert(offsetof(PcDenseNvfp4Gemv, tensor_scale) == 0x34u);

// 1.4 router_fp16_gemv_q4.comp (WG=(32,1,1), grid=(64,1,1), >= 200 GB/s)
struct alignas(8) PcRouterFp16Gemv {
    uint64_t x_addr;               // +0x00: [M, 2048] FP32/FP16 input
    uint64_t w_router_addr;        // +0x08: [256, 2048] FP16 router weights
    uint64_t w_shared_gate_addr;   // +0x10: [1, 2048] FP16 shared_expert_gate weight (0 = skip)
    uint64_t logits_out_addr;      // +0x18: [M, 256] FP32 router logits
    uint64_t shared_gate_out_addr; // +0x20: [M] FP32 shared-expert gate logit
    uint32_t active_m;             // +0x28: 1..4
    uint32_t num_experts;          // +0x2C: 256
    uint32_t hidden_dim;           // +0x30: 2048
    uint32_t flags;                // +0x34: Q4RouterGemvFlags
};
static_assert(sizeof(PcRouterFp16Gemv) == 56u);
static_assert(sizeof(PcRouterFp16Gemv) <= kMaxPushConstantBytes);
static_assert(alignof(PcRouterFp16Gemv) == 8u);
static_assert(offsetof(PcRouterFp16Gemv, active_m) == 0x28u);

// 1.5 router_top8_ert_dispatch_q4.comp (SPEC_IS_MTP {0,1}, WG=(256,1,1), grid=(1,1,1))
struct alignas(8) PcRouterTop8ErtDispatch {
    uint64_t logits_addr;         // +0x00: [M, 256] FP32 router logits
    uint64_t shared_gate_addr;    // +0x08: [M] FP32 shared-expert gate logit (0 = no shared)
    uint64_t ert_addr;            // +0x10: 80 KiB Q4ErtEntry[10240] BDA (ignored if SPEC_IS_MTP==1)
    uint64_t routing_plan_addr;   // +0x18: Q4RoutingPlan BDA (1,216 B)
    uint64_t indirect_block_addr; // +0x20: Q4IndirectDispatchBlock BDA (256 B)
    uint64_t rebar_bda;           // +0x28: 2 MiB M_REBAR BDA (misses[32] + doorbell)
    uint32_t layer_id;            // +0x30: 0..39 (40 for MTP)
    uint32_t active_m;            // +0x34: 1..4
    uint32_t token_seq;           // +0x38: token sequence number
    uint32_t next_req_seq;        // +0x3C: monotonic gpu_req_seq to ring if num_cpu_misses > 0
    uint32_t resskip_enabled;     // +0x40: 0 or 1
    float    resskip_thresh;      // +0x44: Wayland ResSkip threshold
    uint32_t flags;               // +0x48: Q4RouterDispatchFlags
    uint32_t pad0;                // +0x4C: 0
};
static_assert(sizeof(PcRouterTop8ErtDispatch) == 80u);
static_assert(sizeof(PcRouterTop8ErtDispatch) <= kMaxPushConstantBytes);
static_assert(alignof(PcRouterTop8ErtDispatch) == 8u);
static_assert(offsetof(PcRouterTop8ErtDispatch, layer_id) == 0x30u);
static_assert(offsetof(PcRouterTop8ErtDispatch, resskip_thresh) == 0x44u);

// 1.6 moe_nvfp4_gate_up_swiglu_q4.comp (WG=(32,1,1), Ind (32|128, U+1, 1), >= 200 GB/s)
struct alignas(8) PcMoeNvfp4GateUpSwiglu {
    uint64_t x_addr;            // +0x00: [M, 2048] FP32/FP16 input
    uint64_t routing_plan_addr; // +0x08: Q4RoutingPlan BDA
    uint64_t expert_arena_base; // +0x10: base BDA of 1,773,568 B NVFP4 VRAM slots (or mtp_experts_base)
    uint64_t shared_slot_bda;   // +0x18: BDA of layer's folded shared expert Q4Nvfp4ExpertSlot
    uint64_t swiglu_out_addr;   // +0x20: [33, M, 512] FP16 (or FP32) SwiGLU intermediate
    uint32_t active_m;          // +0x28: 1..4
    uint32_t slot_stride_bytes; // +0x2C: 1,773,568 (0x1B1000)
    uint32_t flags;             // +0x30: Q4MoeFlags
    uint32_t pad0;              // +0x34: 0
};
static_assert(sizeof(PcMoeNvfp4GateUpSwiglu) == 56u);
static_assert(sizeof(PcMoeNvfp4GateUpSwiglu) <= kMaxPushConstantBytes);
static_assert(alignof(PcMoeNvfp4GateUpSwiglu) == 8u);
static_assert(offsetof(PcMoeNvfp4GateUpSwiglu, active_m) == 0x28u);

// 1.7 moe_nvfp4_down_proj_q4.comp (WG=(32,1,1), Ind (32|128, U+1, 1), >= 200 GB/s)
struct alignas(8) PcMoeNvfp4DownProj {
    uint64_t swiglu_in_addr;     // +0x00: [33, M, 512] FP16 (or FP32) SwiGLU input
    uint64_t routing_plan_addr;  // +0x08: Q4RoutingPlan BDA
    uint64_t expert_arena_base;  // +0x10: base BDA of 1,773,568 B NVFP4 VRAM slots
    uint64_t shared_slot_bda;    // +0x18: BDA of layer's folded shared expert Q4Nvfp4ExpertSlot
    uint64_t down_partials_addr; // +0x20: [33, M, 2048] FP32 router-weighted partials (0 atomics)
    uint32_t active_m;           // +0x28: 1..4
    uint32_t slot_stride_bytes;  // +0x2C: 1,773,568 (0x1B1000)
    uint32_t flags;              // +0x30: Q4MoeFlags
    uint32_t pad0;               // +0x34: 0
};
static_assert(sizeof(PcMoeNvfp4DownProj) == 56u);
static_assert(sizeof(PcMoeNvfp4DownProj) <= kMaxPushConstantBytes);
static_assert(alignof(PcMoeNvfp4DownProj) == 8u);
static_assert(offsetof(PcMoeNvfp4DownProj, active_m) == 0x28u);

// 1.8 shared_expert_q8_gate_up_swiglu_q4.comp (M1G Slice 2: Planar Q8_0_BLK32 Shared Expert Gate+Up+SwiGLU)
// WG=(128,1,1), grid=(128,1,1) (4 rows/WG = 512 inter), 0 B LDS.
struct alignas(8) PcSharedExpertQ8GateUpSwiglu {
    uint64_t x_addr;            // +0x00: [M, 2048] FP32/FP16 input
    uint64_t routing_plan_addr; // +0x08: Q4RoutingPlan BDA (reads num_vram_experts as slot_idx)
    uint64_t w_gate_q8_addr;    // +0x10: [512, 2048] int8_t planar Q8_0 gate weights
    uint64_t w_gate_scl_addr;   // +0x18: [512, 64] uint16_t FP16 block-32 scales
    uint64_t w_up_q8_addr;      // +0x20: [512, 2048] int8_t planar Q8_0 up weights
    uint64_t w_up_scl_addr;     // +0x28: [512, 64] uint16_t FP16 block-32 scales
    uint64_t swiglu_out_addr;   // +0x30: [33, M, 512] FP16 or FP32 SwiGLU intermediate
    uint32_t active_m;          // +0x38: 1..4
    uint32_t flags;             // +0x3C: Q4MoeFlags (MOE_FLAG_X_IS_FP32, MOE_FLAG_SWIGLU_FP32)
};
static_assert(sizeof(PcSharedExpertQ8GateUpSwiglu) == 64u);
static_assert(sizeof(PcSharedExpertQ8GateUpSwiglu) <= kMaxPushConstantBytes);
static_assert(alignof(PcSharedExpertQ8GateUpSwiglu) == 8u);
static_assert(offsetof(PcSharedExpertQ8GateUpSwiglu, active_m) == 0x38u);

// 1.9 shared_expert_q8_down_proj_q4.comp (M1G Slice 2: Planar Q8_0_BLK32 Shared Expert Down Proj)
// WG=(128,1,1), grid=(256,1,1) (8 rows/WG = 2048 hidden), 0 B LDS.
struct alignas(8) PcSharedExpertQ8DownProj {
    uint64_t swiglu_in_addr;     // +0x00: [33, M, 512] FP16 or FP32 SwiGLU input
    uint64_t routing_plan_addr;  // +0x08: Q4RoutingPlan BDA (reads num_vram_experts & slot.weight[m])
    uint64_t w_down_q8_addr;     // +0x10: [2048, 512] int8_t planar Q8_0 down weights
    uint64_t w_down_scl_addr;    // +0x18: [2048, 16] uint16_t FP16 block-32 scales
    uint64_t down_partials_addr; // +0x20: [33, M, 2048] FP32 router-weighted partials
    uint32_t active_m;           // +0x28: 1..4
    uint32_t flags;              // +0x2C: Q4MoeFlags (MOE_FLAG_SWIGLU_FP32)
};
static_assert(sizeof(PcSharedExpertQ8DownProj) == 48u);
static_assert(sizeof(PcSharedExpertQ8DownProj) <= kMaxPushConstantBytes);
static_assert(alignof(PcSharedExpertQ8DownProj) == 8u);
static_assert(offsetof(PcSharedExpertQ8DownProj, active_m) == 0x28u);

// ============================================================================
// 2. SLICE A SHADERS — Gated DeltaNet + Entry-L1 PLE/Engram (6)
// ============================================================================

// 2.1 gdn_inproj_nvfp4.comp (WG=(32,1,1), full-32-CU NVFP4 GEMV, >= 200 GB/s)
struct alignas(8) PcGdnInprojNvfp4 {
    uint64_t x_addr;                  // +0x00: [M, 2048] FP32/FP16 input
    uint64_t w_nib_addr;              // +0x08: [N, K/2] planar NVFP4 e2m1 nibbles
    uint64_t w_scl_addr;              // +0x10: [N, K/16] planar e4m3fn uint8 scales
    uint64_t out_addr;                // +0x18: [M, N] FP32 (q[2048], k[2048], v[4096], z[4096], optional a[32], b[32])
    uint64_t ba_w_fp16_addr;          // +0x20: optional [64, 2048] FP16 in_proj_ba weights (0 = packed in w_nib)
    uint64_t ba_out_addr;             // +0x28: optional [M, 64] FP32 (a_t[32], b_t[32])
    uint32_t active_m;                // +0x30: 1..4
    uint32_t n_dim;                   // +0x34: 8192, 12288, or 12352
    uint32_t k_dim;                   // +0x38: 2048
    float    tensor_scale;            // +0x3C: per-tensor FP32 scale for QKV
    uint32_t flags;                   // +0x40: Q4GdnInprojFlags
    uint32_t pad0;                    // +0x44: 0
    uint64_t w_z_nib_addr   = 0ULL;   // +0x48: optional [z_n_dim, K/2] in_proj_z NVFP4 nibbles (FUSE_Z)
    uint64_t w_z_scl_addr   = 0ULL;   // +0x50: optional [z_n_dim, K/16] in_proj_z e4m3fn scales (FUSE_Z)
    uint64_t z_out_addr     = 0ULL;   // +0x58: optional [M, z_n_dim] FP32 z_t output (FUSE_Z)
    uint32_t z_n_dim        = 0u;     // +0x60: 4096 when fused, 0 = disabled
    float    tensor_scale_z = 1.0f;   // +0x64: Tier-1 independent per-submatrix FP32 scale for in_proj_z
};
static_assert(sizeof(PcGdnInprojNvfp4) == 104u);
static_assert(sizeof(PcGdnInprojNvfp4) <= kMaxPushConstantBytes);
static_assert(alignof(PcGdnInprojNvfp4) == 8u);
static_assert(offsetof(PcGdnInprojNvfp4, active_m) == 0x30u);
static_assert(offsetof(PcGdnInprojNvfp4, w_z_nib_addr) == 0x48u);
static_assert(offsetof(PcGdnInprojNvfp4, w_z_scl_addr) == 0x50u);
static_assert(offsetof(PcGdnInprojNvfp4, z_out_addr) == 0x58u);
static_assert(offsetof(PcGdnInprojNvfp4, z_n_dim) == 0x60u);
static_assert(offsetof(PcGdnInprojNvfp4, tensor_scale_z) == 0x64u);

// 2.2 gdn_conv1d_silu_l2norm.comp (WG=(32,1,1), grid=(256,1,1) for 8,192 conv channels)
struct alignas(8) PcGdnConv1dSiluL2norm {
    uint64_t inproj_addr;         // +0x00: [M, inproj_stride] FP32 raw (q[2048], k[2048], v[4096], z[4096], ...)
    uint64_t ba_in_addr;          // +0x08: [M, 64] FP32 (a_t[32], b_t[32])
    uint64_t conv_w_addr;         // +0x10: [8192, 4] FP32 depthwise conv1d weights (K=4)
    uint64_t conv_state_in_addr;  // +0x18: [3, 8192] FP32 conv_buf[cur] (read-only)
    uint64_t conv_state_out_addr; // +0x20: [3, 8192] FP32 conv_buf[cur^1]
    uint64_t a_log_dt_bias_addr;  // +0x28: [64] FP32 (A_log[0..31], dt_bias[0..31])
    uint64_t q_out_addr;          // +0x30: [M, 16, 128] FP32 L2-normed & 1/sqrt(128)-scaled Q
    uint64_t k_out_addr;          // +0x38: [M, 16, 128] FP32 L2-normed K (also k_replay)
    uint64_t v_out_addr;          // +0x40: [M, 32, 128] FP32 SiLU(conv(v)) (also v_replay)
    uint64_t alpha_out_addr;      // +0x48: [M, 32] FP32 alpha_t (also a_replay)
    uint64_t beta_out_addr;       // +0x50: [M, 32] FP32 beta_t (also b_replay)
    uint64_t conv_replay_addr;    // +0x58: [3, 8192] FP32 saved raw (q,k,v) for 0-ULP conv1d rollback
    uint32_t active_m;            // +0x60: 1..4 (or commit_count when ROLLBACK_COMMIT_ONLY)
    uint32_t inproj_stride;       // +0x64: floats per token in inproj_addr (12288 or 12352)
    float    l2_eps;              // +0x68: 1e-6f
    uint32_t flags;               // +0x6C: Q4GdnConvFlags
};
static_assert(sizeof(PcGdnConv1dSiluL2norm) == 112u);
static_assert(sizeof(PcGdnConv1dSiluL2norm) <= kMaxPushConstantBytes);
static_assert(alignof(PcGdnConv1dSiluL2norm) == 8u);
static_assert(offsetof(PcGdnConv1dSiluL2norm, conv_replay_addr) == 0x58u);
static_assert(offsetof(PcGdnConv1dSiluL2norm, active_m) == 0x60u);

// 2.3 gated_deltanet_decode.comp (Gate 0.8D-1 + 1C plain-weight RMSNormGated * sigmoid(z_t))
// Preserves exact Gate 0.8D offsets 0x00..0x47; extends cleanly with z_addr/norm_weight_addr at +0x48..+0x5F.
struct alignas(8) PcGatedDeltanetDecode {
    uint64_t s_in_addr;        // +0x00: [L, H_v, 128, 32] vec4 (S_commit, read-only)
    uint64_t s_out_addr;       // +0x08: [L, H_v, 128, 32] vec4 (S_work)
    uint64_t q_addr;           // +0x10: [L, M, H_k, 32] vec4
    uint64_t k_addr;           // +0x18: [L, M, H_k, 32] vec4
    uint64_t v_addr;           // +0x20: [L, M, H_v, 32] vec4
    uint64_t alpha_addr;       // +0x28: [L, M, H_v] float
    uint64_t beta_addr;        // +0x30: [L, M, H_v] float
    uint64_t o_out_addr;       // +0x38: [L, M, H_v, 32] vec4 (or FP16 when OUT_FP16)
    uint32_t active_m;         // +0x40: 1..4
    uint32_t layer_stride_m;   // +0x44: M stride in q/k/v/alpha/beta/o/z buffers
    uint64_t z_addr;           // +0x48: [L, M, H_v, 32] vec4 (z_t for sigmoid(z_t); 0 = skip gated norm)
    uint64_t norm_weight_addr; // +0x50: [L, 128] or [128] FP32 plain RMSNorm weight (NO +1.0!)
    float    norm_eps;         // +0x58: 1e-6f
    uint32_t flags;            // +0x5C: Q4GdnDecodeFlags
};
static_assert(sizeof(PcGatedDeltanetDecode) == 96u);
static_assert(sizeof(PcGatedDeltanetDecode) <= kMaxPushConstantBytes);
static_assert(alignof(PcGatedDeltanetDecode) == 8u);
static_assert(offsetof(PcGatedDeltanetDecode, active_m) == 0x40u);
static_assert(offsetof(PcGatedDeltanetDecode, z_addr) == 0x48u);
static_assert(offsetof(PcGatedDeltanetDecode, norm_weight_addr) == 0x50u);
static_assert(offsetof(PcGatedDeltanetDecode, flags) == 0x5Cu);

// 2.4 gated_deltanet_rollback_commit.comp (Exact Gate 0.8D-1 0-ULP rollback commit)
struct alignas(8) PcGatedDeltanetRollbackCommit {
    uint64_t s_commit_addr;   // +0x00: [L, H_v, 128, 32] vec4 (untouched pre-step state)
    uint64_t s_work_addr;     // +0x08: [L, H_v, 128, 32] vec4 (destination before cur ^= 1)
    uint64_t k_replay_addr;   // +0x10: [L, replay_stride_m, H_k, 32] vec4
    uint64_t v_replay_addr;   // +0x18: [L, replay_stride_m, H_v, 32] vec4
    uint64_t a_replay_addr;   // +0x20: [L, replay_stride_m, H_v] float
    uint64_t b_replay_addr;   // +0x28: [L, replay_stride_m, H_v] float
    uint32_t commit_count;    // +0x30: a in {1, 2, 3}
    uint32_t replay_stride_m; // +0x34: 3 or 4
};
static_assert(sizeof(PcGatedDeltanetRollbackCommit) == 56u);
static_assert(sizeof(PcGatedDeltanetRollbackCommit) <= kMaxPushConstantBytes);
static_assert(alignof(PcGatedDeltanetRollbackCommit) == 8u);
static_assert(offsetof(PcGatedDeltanetRollbackCommit, commit_count) == 0x30u);

// 2.5 engram_l1_poll_wait.comp (WG=(32,1,1), grid=(1,1,1) at L1 entry — #56, #58, #59)
enum Q4EngramPollFlags : uint32_t {
    ENGRAM_POLL_FLAG_NONE         = 0u,
    ENGRAM_POLL_FLAG_DYNAMIC_STEP = 1u << 0, // M1E Slice 2: read target_engram_seq from M_REBAR host_in
};

struct alignas(8) PcEngramL1PollWait {
    uint64_t rebar_bda;              // +0x00: 2 MiB M_REBAR BDA
    uint64_t watchdog_timeout_ticks; // +0x08: 100 MHz clockRealtimeEXT() watchdog ticks
    uint32_t target_engram_seq;      // +0x10: expected engram_done_seq >= target_engram_seq
    uint32_t poll_backoff_ticks;     // +0x14: Wave-0 Lane-0 backoff ticks
    uint32_t layer_id;               // +0x18: 1
    uint32_t flags;                  // +0x1C: Q4EngramPollFlags
    uint64_t cached_x;
    uint32_t active_m;
    uint32_t reserved;
};
static_assert(sizeof(PcEngramL1PollWait) == 48u);
static_assert(sizeof(PcEngramL1PollWait) <= kMaxPushConstantBytes);
static_assert(alignof(PcEngramL1PollWait) == 8u);
static_assert(offsetof(PcEngramL1PollWait, target_engram_seq) == 0x10u);

// 2.6 engram_l1_gate_conv_fuse.comp (WG=(256,1,1), grid=(1,1,1), 8,192 ch, conv_dilation=3, 288 KiB ping-pong)
struct alignas(8) PcEngramL1GateConvFuse {
    uint64_t x_addr;              // +0x00: [M, 4, 2048] FP32 X_1 in/out (X_1 += ple_out)
    uint64_t kv_eng_addr;         // +0x08: [M, 10240] FP32 output of W_KV_eng (key[8192], val[2048])
    uint64_t norm_weights_addr;   // +0x10: [3, 8192] FP32/FP16 packed (norm_key, norm_query, norm_conv; all +1.0)
    uint64_t conv_w_addr;         // +0x18: [8192, 4] FP32 depthwise dilated conv1d weights (K=4, d=3)
    uint64_t conv_state_in_addr;  // +0x20: [9, 8192] FP32 engram_conv_buf[cur] (288 KiB, read-only)
    uint64_t conv_state_out_addr; // +0x28: [9, 8192] FP32 engram_conv_buf[cur^1] (288 KiB)
    uint64_t conv_replay_addr;    // +0x30: [3, 8192] FP32 saved gated_val_normed for 0-ULP rollback
    uint32_t active_m;            // +0x38: 1..4 (or commit_count when ROLLBACK_COMMIT_ONLY)
    uint32_t conv_dilation;       // +0x3C: 3 (short_conv_state_len = (4-1)*3 = 9)
    float    norm_eps;            // +0x40: 1e-6f
    uint32_t flags;               // +0x44: Q4EngramFuseFlags
};
static_assert(sizeof(PcEngramL1GateConvFuse) == 72u);
static_assert(sizeof(PcEngramL1GateConvFuse) <= kMaxPushConstantBytes);
static_assert(alignof(PcEngramL1GateConvFuse) == 8u);
static_assert(offsetof(PcEngramL1GateConvFuse, active_m) == 0x38u);
static_assert(offsetof(PcEngramL1GateConvFuse, conv_dilation) == 0x3Cu);

// ============================================================================
// 3. SLICE B SHADERS — QSA Decode + Prefill FA-2 HD=256 (7)
// ============================================================================

// 3.1 qsa_qkv_idx_nvfp4.comp (WG=(128,1,1), full-32-CU NVFP4 GEMV, >= 200 GB/s)
// Output per token: [Q(4096), gate(4096), K(512), V(512), q_idx(512), k_idx(128)] = 9,856 floats.
// Legacy mode (MERGED_4PROJ unset): single packed (w_nib_addr, w_scl_addr, tensor_scale) matrix.
// Merged 4-proj mode (MERGED_4PROJ set, M1E Slice 3): w_nib_addr/w_scl_addr/tensor_scale = q_proj [8192],
//   w_k_* = k_proj [512], w_v_* = v_proj [512], w_idx_* = idx_qk [640] (planar-M layout in out_addr).
struct alignas(8) PcQsaQkvIdxNvfp4 {
    uint64_t x_addr;                    // +0x00: [M, 2048] FP32/FP16 input
    uint64_t w_nib_addr;                // +0x08: [N, K/2] (or q_proj [8192, K/2] when MERGED_4PROJ)
    uint64_t w_scl_addr;                // +0x10: [N, K/16] (or q_proj [8192, K/16] when MERGED_4PROJ)
    uint64_t out_addr;                  // +0x18: [M, N] FP32 output (N = 9856; planar-M when MERGED_4PROJ)
    uint32_t active_m;                  // +0x20: 1..4
    uint32_t n_dim;                     // +0x24: 9856
    uint32_t k_dim;                     // +0x28: 2048
    float    tensor_scale;              // +0x2C: per-tensor FP32 scale (or q_proj scale when MERGED_4PROJ)
    uint32_t flags;                     // +0x30: Q4QsaQkvIdxFlags
    uint32_t pad0;                      // +0x34: 0
    uint64_t w_k_nib_addr     = 0ULL;   // +0x38: k_proj [512, K/2] NVFP4 nibbles (MERGED_4PROJ)
    uint64_t w_k_scl_addr     = 0ULL;   // +0x40: k_proj [512, K/16] e4m3fn scales (MERGED_4PROJ)
    uint64_t w_v_nib_addr     = 0ULL;   // +0x48: v_proj [512, K/2] NVFP4 nibbles (MERGED_4PROJ)
    uint64_t w_v_scl_addr     = 0ULL;   // +0x50: v_proj [512, K/16] e4m3fn scales (MERGED_4PROJ)
    uint64_t w_idx_nib_addr   = 0ULL;   // +0x58: idx_qk [640, K/2] NVFP4 nibbles (MERGED_4PROJ)
    uint64_t w_idx_scl_addr   = 0ULL;   // +0x60: idx_qk [640, K/16] e4m3fn scales (MERGED_4PROJ)
    float    tensor_scale_k   = 1.0f;   // +0x68: Tier-1 independent FP32 scale for k_proj
    float    tensor_scale_v   = 1.0f;   // +0x6C: Tier-1 independent FP32 scale for v_proj
    float    tensor_scale_idx = 1.0f;   // +0x70: Tier-1 independent FP32 scale for idx_qk
    uint32_t pad1             = 0u;     // +0x74: 0
};
static_assert(sizeof(PcQsaQkvIdxNvfp4) == 120u);
static_assert(sizeof(PcQsaQkvIdxNvfp4) <= kMaxPushConstantBytes);
static_assert(alignof(PcQsaQkvIdxNvfp4) == 8u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, active_m) == 0x20u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, w_k_nib_addr) == 0x38u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, w_k_scl_addr) == 0x40u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, w_v_nib_addr) == 0x48u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, w_v_scl_addr) == 0x50u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, w_idx_nib_addr) == 0x58u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, w_idx_scl_addr) == 0x60u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, tensor_scale_k) == 0x68u);
static_assert(offsetof(PcQsaQkvIdxNvfp4, tensor_scale_v) == 0x6Cu);
static_assert(offsetof(PcQsaQkvIdxNvfp4, tensor_scale_idx) == 0x70u);

// 3.2 qsa_rope_kv_nvfp4_append.comp (WG=(32,1,1), grid=(21,1,1))
// WGs 0..15: Q norm+partial RoPE(64/256); 16..17: K norm+RoPE+NVFP4; 18..19: V NVFP4;
// WG 20: q_idx norm+RoPE(64/128) + k_idx mean-pool-4 -> k_layernorm -> group-start RoPE -> FP8 + ping-pong tail.
struct alignas(8) PcQsaRopeKvNvfp4Append {
    uint64_t qkv_idx_in_addr;      // +0x00: [M, qkv_idx_stride] FP32 raw output of qsa_qkv_idx_nvfp4
    uint64_t norm_weights_addr;    // +0x08: [768] FP32 packed (q_norm[256], k_norm[256], q_idx_norm[128], k_idx_norm[128]; all +1.0)
    uint64_t q_out_addr;           // +0x10: [M, 16, 256] FP16 normed + partial-RoPEd Q
    uint64_t q_idx_out_addr;       // +0x18: [M, 4, 128] FP16 normed + partial-RoPEd q_idx
    uint64_t kv_page_bda_addr;     // +0x20: [num_kv_pages] uint64_t BDA table of Q4QsaKvPage64
    uint64_t idx_page_bda_addr;    // +0x28: [num_idx_pages] uint64_t BDA table of Q4QsaIdxPage512
    uint64_t idx_tail_in_addr;     // +0x30: [4, 128] FP32 qsa_idx_tail_buf[cur][qsa_layer] (read-only)
    uint64_t idx_tail_out_addr;    // +0x38: [4, 128] FP32 qsa_idx_tail_buf[cur^1][qsa_layer]
    uint64_t idx_tail_replay_addr; // +0x40: [3, 128] FP32 saved raw k_idx for 0-ULP rollback
    uint32_t active_m;             // +0x48: 1..4 (or commit_count when ROLLBACK_TAIL_ONLY)
    uint32_t pos_base;             // +0x4C: starting token position (0..264191)
    uint32_t rotary_dim;           // +0x50: 64
    float    rope_theta;           // +0x54: 10000000.0f
    float    norm_eps;             // +0x58: 1e-6f
    uint32_t qkv_idx_stride;       // +0x5C: 9856
    uint32_t flags;                         // +0x60: Q4QsaAppendFlags
    uint32_t pad0;                          // +0x64: 0
    uint64_t runtime_state_addr = 0ULL;     // +0x68: M1E Slice 2 optional Q4HostTokenInput BDA (0 = use pc.pos_base)
};
static_assert(sizeof(PcQsaRopeKvNvfp4Append) == 112u);
static_assert(sizeof(PcQsaRopeKvNvfp4Append) <= kMaxPushConstantBytes);
static_assert(alignof(PcQsaRopeKvNvfp4Append) == 8u);
static_assert(offsetof(PcQsaRopeKvNvfp4Append, active_m) == 0x48u);
static_assert(offsetof(PcQsaRopeKvNvfp4Append, rope_theta) == 0x54u);
static_assert(offsetof(PcQsaRopeKvNvfp4Append, runtime_state_addr) == 0x68u);

// 3.3 qsa_indexer_score_hist.comp (Exact Gate 0.8D-2 layout, >= 220 GB/s)
struct alignas(8) PcQsaIndexerScoreHist {
    uint64_t idx_page_bda_addr;             // +0x00: [num_pages] uint64_t BDA of 65 KiB indexer pages
    uint64_t q_idx_addr;                    // +0x08: [M, H_IDX, 64] f16vec2
    uint64_t w_idx_addr;                    // +0x10: [M, H_IDX] float (1/sqrt(128) or per-head weights)
    uint64_t scores_u32_addr;               // +0x18: [M, score_stride] uint32_t monotonic sortable scores
    uint64_t hist_global_addr;              // +0x20: [M, 2048] uint32_t (auto-cleared by Stage 2)
    uint32_t num_blocks;                    // +0x28: ceil(seq_len / 4), up to 66,048
    uint32_t pos_base;                      // +0x2C: starting token position
    uint32_t sink_blocks;                   // +0x30: mandatory always-keep leading blocks
    uint32_t local_blocks;                  // +0x34: mandatory always-keep trailing blocks
    uint32_t score_stride;                  // +0x38: >= num_blocks
    uint32_t pad0;                          // +0x3C: 0
    uint64_t runtime_state_addr = 0ULL;     // +0x40: M1E Slice 2 optional Q4HostTokenInput BDA (0 = use push constants)
};
static_assert(sizeof(PcQsaIndexerScoreHist) == 72u);
static_assert(sizeof(PcQsaIndexerScoreHist) <= kMaxPushConstantBytes);
static_assert(alignof(PcQsaIndexerScoreHist) == 8u);
static_assert(offsetof(PcQsaIndexerScoreHist, num_blocks) == 0x28u);
static_assert(offsetof(PcQsaIndexerScoreHist, runtime_state_addr) == 0x40u);

// 3.4 qsa_indexer_top512_select.comp (Exact Gate 0.8D-2 layout + num_blocks % 4 != 0 fix)
struct alignas(8) PcQsaIndexerTop512Select {
    uint64_t scores_u32_addr;               // +0x00: [M, score_stride] uint32_t (16 B-aligned)
    uint64_t hist_global_addr;              // +0x08: [M, 2048] uint32_t (read & zero-cleared)
    uint64_t out_blk_ids_addr;              // +0x10: [M, 512] uint32_t ascending block IDs
    uint32_t num_blocks;                    // +0x18: up to 66,048
    uint32_t score_stride;                  // +0x1C: >= num_blocks
    uint32_t k_top;                         // +0x20: 512
    uint32_t pad0;                          // +0x24: 0
    uint64_t runtime_state_addr = 0ULL;     // +0x28: M1E Slice 2 optional Q4HostTokenInput BDA (0 = use push constants)
};
static_assert(sizeof(PcQsaIndexerTop512Select) == 48u);
static_assert(sizeof(PcQsaIndexerTop512Select) <= kMaxPushConstantBytes);
static_assert(alignof(PcQsaIndexerTop512Select) == 8u);
static_assert(offsetof(PcQsaIndexerTop512Select, num_blocks) == 0x18u);
static_assert(offsetof(PcQsaIndexerTop512Select, runtime_state_addr) == 0x28u);

// 3.5 qsa_sparse_attn_nvfp4.comp (Exact Gate 0.8D-3 layout)
struct alignas(8) PcQsaSparseAttnNvfp4 {
    uint64_t q_addr;                        // +0x00: [M, 16, 128] f16vec2 (head_dim=256)
    uint64_t kv_page_bda_addr;              // +0x08: [num_pages] uint64_t BDA of 36 KiB KV pages
    uint64_t sel_blk_addr;                  // +0x10: [M, 512] uint32_t ascending selected block IDs
    uint64_t o_part_addr;                   // +0x18: [M, 16, S, 256] float
    uint64_t ml_part_addr;                  // +0x20: [M, 16, S] vec2 (m_i, l_i)
    uint32_t num_sel_blocks;                // +0x28: min(ceil(seq_len/4), 512)
    uint32_t num_splits;                    // +0x2C: S (1..64)
    uint32_t pos_base;                      // +0x30: starting token position
    float    inv_sqrt_d;                    // +0x34: 1 / sqrt(256) = 0.0625f
    uint64_t runtime_state_addr = 0ULL;     // +0x38: M1E Slice 2 optional Q4HostTokenInput BDA (0 = use push constants)
};
static_assert(sizeof(PcQsaSparseAttnNvfp4) == 64u);
static_assert(sizeof(PcQsaSparseAttnNvfp4) <= kMaxPushConstantBytes);
static_assert(alignof(PcQsaSparseAttnNvfp4) == 8u);
static_assert(offsetof(PcQsaSparseAttnNvfp4, num_sel_blocks) == 0x28u);
static_assert(offsetof(PcQsaSparseAttnNvfp4, runtime_state_addr) == 0x38u);

// 3.6 qsa_splitk_lse_reduce.comp (Gate 0.8D-3 + 1C fused * sigmoid(gate) before O_proj)
// Preserves exact Gate 0.8D offsets 0x00..0x1F; extends cleanly with gate_addr at +0x20..+0x2F.
struct alignas(8) PcQsaSplitkLseReduce {
    uint64_t o_part_addr;  // +0x00: [M, 16, S, 256] float
    uint64_t ml_part_addr; // +0x08: [M, 16, S] vec2
    uint64_t o_out_addr;   // +0x10: [M, 16, 128] f16vec2
    uint32_t num_splits;   // +0x18: S (1..64)
    uint32_t pad0;         // +0x1C: 0
    uint64_t gate_addr;    // +0x20: optional [M, gate_stride] FP32/FP16 gate slice (0 = skip sigmoid gate)
    uint32_t gate_stride;  // +0x28: elements per token (e.g. 9856 inside qkv_idx_out, or 4096 contiguous)
    uint32_t flags;        // +0x2C: Q4QsaReduceFlags
};
static_assert(sizeof(PcQsaSplitkLseReduce) == 48u);
static_assert(sizeof(PcQsaSplitkLseReduce) <= kMaxPushConstantBytes);
static_assert(alignof(PcQsaSplitkLseReduce) == 8u);
static_assert(offsetof(PcQsaSplitkLseReduce, num_splits) == 0x18u);
static_assert(offsetof(PcQsaSplitkLseReduce, gate_addr) == 0x20u);
static_assert(offsetof(PcQsaSplitkLseReduce, flags) == 0x2Cu);

// 3.7 prefill_fa2_hd256.comp (Exact Gate 0.8D-4 Symmetric Split-D Br=64 x Bc=32 layout, Set 0 b0..b3)
struct alignas(8) PcPrefillFa2Hd256 {
    uint64_t kv_page_bda_addr; // +0x00: [num_pages] uint64_t BDA of 36 KiB KV pages (SPEC_KV_MODE==1)
    uint32_t q_sub_offset;     // +0x08: starting Q row in Q_sub
    uint32_t q_len;            // +0x0C: Q_sub rows (e.g. 256)
    uint32_t kv_len;           // +0x10: total KV tokens
    uint32_t kv_q_offset;      // +0x14: causal offset (kv_pos of q row 0)
    float    inv_sqrt_d;       // +0x18: 0.0625f
    uint32_t pad0;             // +0x1C: 0
};
static_assert(sizeof(PcPrefillFa2Hd256) == 32u);
static_assert(sizeof(PcPrefillFa2Hd256) <= kMaxPushConstantBytes);
static_assert(alignof(PcPrefillFa2Hd256) == 8u);
static_assert(offsetof(PcPrefillFa2Hd256, q_sub_offset) == 0x08u);

} // namespace qwen4
