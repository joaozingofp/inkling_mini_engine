#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/push_constants_1c.h"

namespace qwen4 {

// ============================================================================
// Milestone 1D Decode Graph, Real .q4k Sub-Index Binding, Push-Constant,
// Configuration & Telemetry ABI
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §6.1–§6.3 &
// tools/q4_packer/q4_packer_main.cpp (1,315 PINNED_STATIC + 46 MTP + 1 EMBED).
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Exact .q4k Dense/MTP/Embed Manifest Binding Constants
//    Matches tools/q4_packer/q4_packer_main.cpp 1:1.
//    NOTE: All dense NVFP4 matrices in PINNED_STATIC & MTP_HEAD are packed with
//    use_tensor_scale = false -> tensor_scale == 1.0f!
// ----------------------------------------------------------------------------

inline constexpr uint16_t kQ4kGlobalLayerId = 0xFFFFu;
inline constexpr uint16_t kQ4kMtpLayerId    = 40u;

// Per-layer PINNED_STATIC sub_idx (layer_id in 0..39, residency = PINNED_STATIC)
enum Q4kLayerSubIdx : uint16_t {
    // Router
    Q4K_SUB_ROUTER_GATE_FP16        = 0u,  // FP16 [256, 2048]

    // attn_hyper_connection (base 10: +0..+5)
    Q4K_SUB_ATTN_HC_WDOWN_NIB       = 10u, // NVFP4_NIB [256, 4096]
    Q4K_SUB_ATTN_HC_WDOWN_SCL       = 11u, // E4M3_U8   [256, 512]
    Q4K_SUB_ATTN_HC_WUP_NIB         = 12u, // NVFP4_NIB [8192, 128]
    Q4K_SUB_ATTN_HC_WUP_SCL         = 13u, // E4M3_U8   [8192, 16]
    Q4K_SUB_ATTN_HC_NORM_FP32       = 14u, // FP32      [8192]
    Q4K_SUB_ATTN_HC_INJECT_FP16     = 15u, // FP16      [4, 8192]

    // mlp_hyper_connection (base 20: +0..+5)
    Q4K_SUB_MLP_HC_WDOWN_NIB        = 20u, // NVFP4_NIB [256, 4096]
    Q4K_SUB_MLP_HC_WDOWN_SCL        = 21u, // E4M3_U8   [256, 512]
    Q4K_SUB_MLP_HC_WUP_NIB          = 22u, // NVFP4_NIB [8192, 128]
    Q4K_SUB_MLP_HC_WUP_SCL          = 23u, // E4M3_U8   [8192, 16]
    Q4K_SUB_MLP_HC_NORM_FP32        = 24u, // FP32      [8192]
    Q4K_SUB_MLP_HC_INJECT_FP16      = 25u, // FP16      [4, 8192]

    // Shared Expert & Gate (base 30: +0..+6)
    Q4K_SUB_SHARED_GATE_NIB         = 30u, // NVFP4_NIB [512, 1024]
    Q4K_SUB_SHARED_GATE_SCL         = 31u, // E4M3_U8   [512, 128]
    Q4K_SUB_SHARED_UP_NIB           = 32u, // NVFP4_NIB [512, 1024]
    Q4K_SUB_SHARED_UP_SCL           = 33u, // E4M3_U8   [512, 128]
    Q4K_SUB_SHARED_DOWN_NIB         = 34u, // NVFP4_NIB [2048, 256]
    Q4K_SUB_SHARED_DOWN_SCL         = 35u, // E4M3_U8   [2048, 32]
    Q4K_SUB_SHARED_EXPERT_GATE_FP32 = 36u, // FP32      [1, 2048]

    // GDN linear_attn (L % 4 != 3, base 40: +0..+11)
    Q4K_SUB_GDN_INPROJ_QKV_NIB      = 40u, // NVFP4_NIB [8192, 1024]
    Q4K_SUB_GDN_INPROJ_QKV_SCL      = 41u, // E4M3_U8   [8192, 128]
    Q4K_SUB_GDN_INPROJ_Z_NIB        = 42u, // NVFP4_NIB [4096, 1024]
    Q4K_SUB_GDN_INPROJ_Z_SCL        = 43u, // E4M3_U8   [4096, 128]
    Q4K_SUB_GDN_OUT_PROJ_NIB        = 44u, // NVFP4_NIB [2048, 2048]
    Q4K_SUB_GDN_OUT_PROJ_SCL        = 45u, // E4M3_U8   [2048, 256]
    Q4K_SUB_GDN_INPROJ_A_FP16       = 46u, // FP16      [32, 2048]
    Q4K_SUB_GDN_INPROJ_B_FP16       = 47u, // FP16      [32, 2048]
    Q4K_SUB_GDN_CONV1D_FP32         = 48u, // FP32      [8192, 1, 4]
    Q4K_SUB_GDN_A_LOG_FP32          = 49u, // FP32      [32]
    Q4K_SUB_GDN_DT_BIAS_FP32        = 50u, // FP32      [32]
    Q4K_SUB_GDN_NORM_FP32           = 51u, // FP32      [128] (plain weight, NO +1.0!)

    // QSA self_attn (L % 4 == 3, base 60: +0..+13)
    Q4K_SUB_QSA_Q_PROJ_NIB          = 60u, // NVFP4_NIB [8192, 1024] (2x: Q[4096] + gate[4096])
    Q4K_SUB_QSA_Q_PROJ_SCL          = 61u, // E4M3_U8   [8192, 128]
    Q4K_SUB_QSA_K_PROJ_NIB          = 62u, // NVFP4_NIB [512, 1024]
    Q4K_SUB_QSA_K_PROJ_SCL          = 63u, // E4M3_U8   [512, 128]
    Q4K_SUB_QSA_V_PROJ_NIB          = 64u, // NVFP4_NIB [512, 1024]
    Q4K_SUB_QSA_V_PROJ_SCL          = 65u, // E4M3_U8   [512, 128]
    Q4K_SUB_QSA_O_PROJ_NIB          = 66u, // NVFP4_NIB [2048, 2048]
    Q4K_SUB_QSA_O_PROJ_SCL          = 67u, // E4M3_U8   [2048, 256]
    Q4K_SUB_QSA_IDX_QK_NIB          = 68u, // NVFP4_NIB [640, 1024] (q_idx[512] + k_idx[128])
    Q4K_SUB_QSA_IDX_QK_SCL          = 69u, // E4M3_U8   [640, 128]
    Q4K_SUB_QSA_Q_NORM_FP32         = 70u, // FP32      [256] (+1.0)
    Q4K_SUB_QSA_K_NORM_FP32         = 71u, // FP32      [256] (+1.0)
    Q4K_SUB_QSA_IDX_QNORM_FP32      = 72u, // FP32      [128] (+1.0)
    Q4K_SUB_QSA_IDX_KNORM_FP32      = 73u, // FP32      [128] (+1.0)

    // Entry-L1 PLE (layer_id == 1 only, base 80: +0..+7)
    Q4K_SUB_PLE_KEY_PROJ_NIB        = 80u, // NVFP4_NIB [8192, 1024]
    Q4K_SUB_PLE_KEY_PROJ_SCL        = 81u, // E4M3_U8   [8192, 128]
    Q4K_SUB_PLE_VAL_PROJ_NIB        = 82u, // NVFP4_NIB [2048, 1024]
    Q4K_SUB_PLE_VAL_PROJ_SCL        = 83u, // E4M3_U8   [2048, 128]
    Q4K_SUB_PLE_CONV1D_FP32         = 84u, // FP32      [8192, 1, 4] (K=4, d=3)
    Q4K_SUB_PLE_NORM_KEY_FP32       = 85u, // FP32      [8192] (+1.0)
    Q4K_SUB_PLE_NORM_QUERY_FP32     = 86u, // FP32      [8192] (+1.0)
    Q4K_SUB_PLE_NORM_CONV_FP32      = 87u, // FP32      [8192] (+1.0)
};

// Global sub_idx (layer_id = 0xFFFF)
enum Q4kGlobalSubIdx : uint16_t {
    Q4K_GLOBAL_LM_HEAD_Q8_INT8      = 0u,  // PINNED_STATIC, Q8_0_INT8    [248320, 2048]
    Q4K_GLOBAL_LM_HEAD_Q8_FP16SCL   = 1u,  // PINNED_STATIC, Q8_0_FP16SCL [248320, 64]
    Q4K_GLOBAL_EMBED_TOKENS_FP16    = 2u,  // HOST_RAM_EMBED, FP16        [248320, 2048]
    Q4K_GLOBAL_FINAL_HC_WDOWN_NIB   = 10u, // PINNED_STATIC, NVFP4_NIB    [256, 4096]
    Q4K_GLOBAL_FINAL_HC_WDOWN_SCL   = 11u, // PINNED_STATIC, E4M3_U8      [256, 512]
    Q4K_GLOBAL_FINAL_HC_WUP_NIB     = 12u, // PINNED_STATIC, NVFP4_NIB    [8192, 128]
    Q4K_GLOBAL_FINAL_HC_WUP_SCL     = 13u, // PINNED_STATIC, E4M3_U8      [8192, 16]
    Q4K_GLOBAL_FINAL_HC_NORM_FP32   = 14u, // PINNED_STATIC, FP32         [8192]
};

// MTP_HEAD sub_idx (layer_id = 40, residency = MTP_HEAD, 46 tensors total)
enum Q4kMtpSubIdx : uint16_t {
    Q4K_MTP_PRE_FC_NORM_EMBED_FP32  = 0u,  // FP32      [2048] (+1.0)
    Q4K_MTP_PRE_FC_NORM_HIDDEN_FP32 = 1u,  // FP32      [8192] (+1.0)
    Q4K_MTP_FC_EMBED_NIB            = 2u,  // NVFP4_NIB [2048, 1024]
    Q4K_MTP_FC_EMBED_SCL            = 3u,  // E4M3_U8   [2048, 128]
    Q4K_MTP_FC_HIDDEN_NIB           = 4u,  // NVFP4_NIB [2048, 1024]
    Q4K_MTP_FC_HIDDEN_SCL           = 5u,  // E4M3_U8   [2048, 128]

    Q4K_MTP_FINAL_HC_WDOWN_NIB      = 10u, // NVFP4_NIB [256, 4096]
    Q4K_MTP_FINAL_HC_WDOWN_SCL      = 11u, // E4M3_U8   [256, 512]
    Q4K_MTP_FINAL_HC_WUP_NIB        = 12u, // NVFP4_NIB [8192, 128]
    Q4K_MTP_FINAL_HC_WUP_SCL        = 13u, // E4M3_U8   [8192, 16]
    Q4K_MTP_FINAL_HC_NORM_FP32      = 14u, // FP32      [8192]

    Q4K_MTP_ATTN_HC_WDOWN_NIB       = 20u,
    Q4K_MTP_ATTN_HC_WDOWN_SCL       = 21u,
    Q4K_MTP_ATTN_HC_WUP_NIB         = 22u,
    Q4K_MTP_ATTN_HC_WUP_SCL         = 23u,
    Q4K_MTP_ATTN_HC_NORM_FP32       = 24u,
    Q4K_MTP_ATTN_HC_INJECT_FP16     = 25u,

    Q4K_MTP_MLP_HC_WDOWN_NIB        = 30u,
    Q4K_MTP_MLP_HC_WDOWN_SCL        = 31u,
    Q4K_MTP_MLP_HC_WUP_NIB          = 32u,
    Q4K_MTP_MLP_HC_WUP_SCL          = 33u,
    Q4K_MTP_MLP_HC_NORM_FP32        = 34u,
    Q4K_MTP_MLP_HC_INJECT_FP16      = 35u,

    Q4K_MTP_QSA_Q_PROJ_NIB          = 40u,
    Q4K_MTP_QSA_Q_PROJ_SCL          = 41u,
    Q4K_MTP_QSA_K_PROJ_NIB          = 42u,
    Q4K_MTP_QSA_K_PROJ_SCL          = 43u,
    Q4K_MTP_QSA_V_PROJ_NIB          = 44u,
    Q4K_MTP_QSA_V_PROJ_SCL          = 45u,
    Q4K_MTP_QSA_O_PROJ_NIB          = 46u,
    Q4K_MTP_QSA_O_PROJ_SCL          = 47u,
    Q4K_MTP_QSA_IDX_QK_NIB          = 48u,
    Q4K_MTP_QSA_IDX_QK_SCL          = 49u,
    Q4K_MTP_QSA_Q_NORM_FP32         = 50u,
    Q4K_MTP_QSA_K_NORM_FP32         = 51u,
    Q4K_MTP_QSA_IDX_QNORM_FP32      = 52u,
    Q4K_MTP_QSA_IDX_KNORM_FP32      = 53u,

    Q4K_MTP_ROUTER_GATE_FP16        = 60u, // FP16      [256, 2048]
    Q4K_MTP_SHARED_GATE_NIB         = 61u,
    Q4K_MTP_SHARED_GATE_SCL         = 62u,
    Q4K_MTP_SHARED_UP_NIB           = 63u,
    Q4K_MTP_SHARED_UP_SCL           = 64u,
    Q4K_MTP_SHARED_DOWN_NIB         = 65u,
    Q4K_MTP_SHARED_DOWN_SCL         = 66u,
    Q4K_MTP_SHARED_EXPERT_GATE_FP32 = 67u, // FP32      [1, 2048]
    Q4K_MTP_ROUTED_EXPERTS_SLOTS    = 70u, // 256 contiguous Q4Nvfp4ExpertSlots (4 KiB-aligned)
};

// ----------------------------------------------------------------------------
// 2. 40-Layer Dispatch Schedule & Command Buffer Template Constants (§6.2)
// ----------------------------------------------------------------------------

inline constexpr uint32_t kDispatchesPerGdnLayer    = 14u;
inline constexpr uint32_t kDispatchesPerQsaLayer    = 17u;
inline constexpr uint32_t kDispatchesPleEntryL1     = 3u;
inline constexpr uint32_t kDispatchesPreambleHead   = 8u;
inline constexpr uint32_t kDispatchesTotal40Layer   =
    kNumGdnLayers * kDispatchesPerGdnLayer +
    kNumMainQsaLayers * kDispatchesPerQsaLayer +
    kDispatchesPleEntryL1 + kDispatchesPreambleHead; // 420 + 170 + 3 + 8 = 601

static_assert(kDispatchesTotal40Layer == 601u);

inline constexpr uint32_t kWaylandNumBlocks         = 4u;  // 4 x 10-layer submits
inline constexpr uint32_t kWaylandLayersPerBlock    = 10u; // B0:0..9, B1:10..19, B2:20..29, B3:30..39
inline constexpr uint32_t kConvRollbackGridWgs      = 42u; // 30 GDN + 1 PLE + 10 main QSA + 1 MTP QSA
inline constexpr uint32_t kLmHeadStage1Wgs          = 256u;

enum Q4CbTemplateId : uint32_t {
    CB_TMPL_HEADLESS_M1       = 0u,
    CB_TMPL_HEADLESS_M_VERIFY = 1u, // M in {2, 3, 4} via indirect setup
    CB_TMPL_WAYLAND_B0        = 2u, // Preamble + L0..9 + L1 PLE
    CB_TMPL_WAYLAND_B1        = 3u, // L10..19
    CB_TMPL_WAYLAND_B2        = 4u, // L20..29
    CB_TMPL_WAYLAND_B3        = 5u, // L30..39 + Final HC + LM Head + Argmax
    CB_TMPL_MTP_DRAFT         = 6u, // 1-layer QSA MTP draft step
    CB_TMPL_GDN_ROLLBACK      = 7u, // 30 GDN S + 42-WG conv/PLE/11L-QSA-tail rollback
    CB_TMPL_COUNT             = 8u,
};

// Milestone 1E: SPEC_M Specialization Constant Convention (Slices 2-4)
// Valid SPEC_M in {1, 2, 3}, variant array index = (SPEC_M - 1u), default = 1u.
inline constexpr uint32_t kSpecConstMId = 0u;
inline constexpr uint32_t kSpecMCount   = 4u;
inline constexpr uint32_t kSpecMDefault = 1u;

// Milestone 1E: Static Command Buffer Replay Slot Conventions (Slice 2)
inline constexpr uint32_t kStaticCbPingPongCount = 2u; // gdn_state_buf_idx in {0, 1}
inline constexpr uint32_t kStaticCbVerifyMCount  = 3u; // M in {2, 3, 4} -> idx = M - 2
inline constexpr uint32_t kStaticCbMtpDraftMax   = 3u; // MTP draft depth d in {0, 1, 2}

enum Q4StaticCbSlotKind : uint32_t {
    STATIC_CB_HEADLESS_M1       = 0u, // [ping_pong 0..1]
    STATIC_CB_HEADLESS_M_VERIFY = 1u, // [M_idx 0..2][ping_pong 0..1]
    STATIC_CB_MTP_DRAFT         = 2u, // [depth 0..2][ping_pong 0..1]
    STATIC_CB_GDN_ROLLBACK      = 3u, // [commit_idx 0..2][ping_pong 0..1]
    STATIC_CB_SLOT_KIND_COUNT   = 4u,
};

// Indirect command indices inside Q4IndirectDispatchBlock (16 x 16 B = 256 B)
enum Q4IndirectCmdSlot : uint32_t {
    IND_CMD_MOE_GATE_UP       = 0u,  // (128, U+1, 1) — written by router_top8_ert_dispatch_q4
    IND_CMD_MOE_DOWN_PROJ     = 1u,  // (128, U+1, 1) — written by router_top8_ert_dispatch_q4
    IND_CMD_EMBED_HC_INIT     = 2u,  // (64, M, 1)    — written by decode_indirect_setup_q4
    IND_CMD_LM_HEAD_Q8        = 3u,  // (ceil(V/4), M, 1)
    IND_CMD_LM_ARGMAX_S1      = 4u,  // (256, M, 1)
    IND_CMD_LM_ARGMAX_FINAL   = 5u,  // (1, M, 1)
    IND_CMD_QSA_IDX_HIST      = 6u,  // (128, M, 1)
    IND_CMD_QSA_IDX_TOP512    = 7u,  // (1, M, 1)
    IND_CMD_QSA_SPARSE_ATTN   = 8u,  // (S, 2, M)
    IND_CMD_QSA_SPLITK_REDUCE = 9u,  // (16, M, 1)
};

// ----------------------------------------------------------------------------
// 3. Milestone 1D Shader Push-Constant Structs (ALL <= 128 B, alignas(8))
// ----------------------------------------------------------------------------

// 3.1 decode_indirect_setup_q4.comp (WG=(32,1,1), grid=(1,1,1))
// Reads m_rebar.host_in -> populates Q4TokenRuntimeState & Q4IndirectDispatchBlock.
// Resets ONLY transient per-step flags; NEVER resets monotonic doorbells or #32 counters.
struct alignas(8) PcDecodeIndirectSetup {
    uint64_t rebar_bda;           // +0x00: 2 MiB M_REBAR BDA (reads host_in at +0x58F00)
    uint64_t runtime_state_addr;  // +0x08: Q4TokenRuntimeState BDA (128 B)
    uint64_t indirect_block_addr; // +0x10: Q4IndirectDispatchBlock BDA (256 B)
    uint32_t vocab_size;          // +0x18: 248320
    uint32_t qsa_num_splits;      // +0x1C: S (1..64)
    uint32_t lm_rows_per_wg;      // +0x20: 4 (or 16 for 4-wave WG)
    uint32_t flags;               // +0x24: 0
};
static_assert(sizeof(PcDecodeIndirectSetup) == 40u);
static_assert(sizeof(PcDecodeIndirectSetup) <= kMaxPushConstantBytes);
static_assert(alignof(PcDecodeIndirectSetup) == 8u);
static_assert(offsetof(PcDecodeIndirectSetup, vocab_size) == 0x18u);

// 3.2 embed_hc_init_q4.comp (WG=(32,1,1), Ind (64, M, 1))
// Expands FP16 host_embed_in[m][2048] -> 4-stream FP32 X_0[m][4][2048] (.repeat(1,1,4)).
struct alignas(8) PcEmbedHcInit {
    uint64_t embed_in_addr;      // +0x00: [M, 2048] FP16 (m_rebar + 0x58F40)
    uint64_t x_out_addr;         // +0x08: [M, 4, 2048] FP32 X_0
    uint64_t runtime_state_addr; // +0x10: optional Q4TokenRuntimeState BDA (0 = use active_m)
    uint32_t active_m;           // +0x18: 1..4
    uint32_t hidden_dim;         // +0x1C: 2048
    uint32_t hc_streams;         // +0x20: 4
    uint32_t flags;              // +0x24: bit0=EMBED_IN_FP32
};
static_assert(sizeof(PcEmbedHcInit) == 40u);
static_assert(sizeof(PcEmbedHcInit) <= kMaxPushConstantBytes);
static_assert(alignof(PcEmbedHcInit) == 8u);
static_assert(offsetof(PcEmbedHcInit, active_m) == 0x18u);

// 3.3 final_hc_collapse_q4.comp (WG=(256,1,1), grid=(1,1,1) — #56, #58, #59 safe!)
// Stage 0 (MERGE_MOE | NORM_ONLY): Wave-0 Lane-0 polls L39 CPU MoE, merges into X_40, computes hc_norm(X_40).
// Stage 1 (COMBINE_WUP): collapses w_up_out [M,4,2048] * h_norm -> h_final [M,2048] directly for lm_head (NO extra RMSNorm!).
enum Q4FinalHcFlags : uint32_t {
    FINAL_HC_FLAG_NONE            = 0u,
    FINAL_HC_FLAG_MERGE_MOE       = 1u << 0,
    FINAL_HC_FLAG_NORM_ONLY       = 1u << 1,
    FINAL_HC_FLAG_COMBINE_WUP     = 1u << 2,
    FINAL_HC_FLAG_POLL_REBAR      = 1u << 3,
    FINAL_HC_FLAG_OUT_FP16        = 1u << 4,
    FINAL_HC_FLAG_DYNAMIC_REQ_SEQ = 1u << 5, // M1E Slice 2: target_req_seq = host_in.base_moe_req_seq + pc.target_req_seq
};

struct alignas(8) PcFinalHcCollapse {
    uint64_t x_addr;                  // +0x00: [M, 4, 2048] FP32 X_40 (in/out)
    uint64_t h_norm_addr;             // +0x08: [M, 4, 2048] FP32 hc_norm(X_40)
    uint64_t norm_w_addr;             // +0x10: [8192] FP32 hyper_connection_mixer.hc_norm.weight (+1.0)
    uint64_t w_up_out_addr;           // +0x18: [M, 4, 2048] FP32 sigmoid(W_up @ z_256) (COMBINE_WUP)
    uint64_t h_final_out_addr;        // +0x20: [M, 2048] FP32/FP16 h_final -> directly into lm_head!
    uint64_t prev_down_partials_addr; // +0x28: [33, M, 2048] FP32 L39 GPU MoE partials
    uint64_t prev_routing_plan_addr;  // +0x30: Q4RoutingPlan BDA of L39
    uint64_t prev_inj_addr;           // +0x38: [M, 4] FP32 L39 inj_mlp
    uint64_t rebar_bda;               // +0x40: 2 MiB M_REBAR BDA
    uint64_t watchdog_timeout_ticks;  // +0x48: 100 MHz clockRealtimeEXT() watchdog ticks
    uint32_t active_m;                // +0x50: 1..4
    uint32_t target_req_seq;          // +0x54: expected monotonic cpu_done_flag >= target_req_seq
    uint32_t poll_backoff_ticks;      // +0x58: Wave-0 Lane-0 backoff ticks
    uint32_t flags;                   // +0x5C: Q4FinalHcFlags
    float    norm_eps;                // +0x60: 1e-6f
    uint32_t pad0;                    // +0x64: 0
};
static_assert(sizeof(PcFinalHcCollapse) == 104u);
static_assert(sizeof(PcFinalHcCollapse) <= kMaxPushConstantBytes);
static_assert(alignof(PcFinalHcCollapse) == 8u);
static_assert(offsetof(PcFinalHcCollapse, rebar_bda) == 0x40u);
static_assert(offsetof(PcFinalHcCollapse, active_m) == 0x50u);

// 3.4 lm_head_q8_gemv_q4.comp (Planar Q8_0_BLK32, V=248,320, >= 200 GB/s cold GDDR6)
enum Q4LmHeadFlags : uint32_t {
    LM_HEAD_FLAG_NONE      = 0u,
    LM_HEAD_FLAG_X_IS_FP16 = 1u << 0,
    LM_HEAD_FLAG_SHORTLIST = 1u << 2, // Draft-only: gather vocab_row = shortlist_ids[out_row]
};

struct alignas(8) PcLmHeadQ8Gemv {
    uint64_t x_addr;                // +0x00: [M, 2048] FP32 (or FP16 if X_IS_FP16) h_final
    uint64_t w_q8_addr;             // +0x08: [V, 2048] int8_t planar Q8_0 weights
    uint64_t w_scl_fp16_addr;       // +0x10: [V, 64] uint16_t FP16 block-32 scales
    uint64_t logits_out_addr;       // +0x18: [M, V_out] FP32 logits (V_out = vocab_size or K_shortlist)
    uint32_t active_m;              // +0x20: 1..4
    uint32_t vocab_size;            // +0x24: 248320 (or K_shortlist when LM_HEAD_FLAG_SHORTLIST)
    uint32_t hidden_dim;            // +0x28: 2048
    uint32_t flags;                 // +0x2C: Q4LmHeadFlags
    uint64_t shortlist_ids_addr = 0ULL; // +0x30: optional [K_shortlist] uint32_t vocab IDs (0 = full vocab)
};
static_assert(sizeof(PcLmHeadQ8Gemv) == 56u);
static_assert(sizeof(PcLmHeadQ8Gemv) <= kMaxPushConstantBytes);
static_assert(alignof(PcLmHeadQ8Gemv) == 8u);
static_assert(offsetof(PcLmHeadQ8Gemv, active_m) == 0x20u);
static_assert(offsetof(PcLmHeadQ8Gemv, shortlist_ids_addr) == 0x30u);

// 3.5 lm_head_argmax_topk_q4.comp (WG=(256,1,1), Stage 0: (256,M,1), Stage 1: (1,M,1))
// Deterministic lowest-vocab_id tie-break -> writes m_rebar.lm_out[m] (Q4LmHeadOut).
struct alignas(8) PcLmHeadArgmaxTopk {
    uint64_t logits_addr;           // +0x00: [M, V] FP32 logits
    uint64_t partial_vals_addr;     // +0x08: [M, num_stage1_wgs] FP32 stage-1 max values (or top-K partials)
    uint64_t partial_ids_addr;      // +0x10: [M, num_stage1_wgs] uint32_t stage-1 argmax vocab IDs
    uint64_t lm_out_addr;           // +0x18: Q4LmHeadOut[4] BDA (m_rebar + 0x5CF40)
    uint32_t active_m;              // +0x20: 1..4
    uint32_t vocab_size;            // +0x24: 248320 (or K_shortlist when shortlist_ids_addr != 0)
    uint32_t num_stage1_wgs;        // +0x28: 256
    uint32_t stage;                 // +0x2C: 0=STAGE1_REDUCE, 1=STAGE2_FINAL
    uint64_t shortlist_ids_addr = 0ULL; // +0x30: optional [K_shortlist] uint32_t vocab IDs (maps argmax & top64_ids!)
};
static_assert(sizeof(PcLmHeadArgmaxTopk) == 56u);
static_assert(sizeof(PcLmHeadArgmaxTopk) <= kMaxPushConstantBytes);
static_assert(alignof(PcLmHeadArgmaxTopk) == 8u);
static_assert(offsetof(PcLmHeadArgmaxTopk, active_m) == 0x20u);
static_assert(offsetof(PcLmHeadArgmaxTopk, shortlist_ids_addr) == 0x30u);

// 3.6 mtp_fusion_norm_q4.comp (WG=(256,1,1), grid=(1,1,1))
// Stage 0 (NORM_PAIR): pre_fc_norm_embedding(embed) (+1.0, 2048) & pre_fc_norm_hidden(h_prev) (+1.0, hidden_norm_dim).
// Stage 1 (SUM_AND_REPEAT): X_mtp[m][s] = fc_embed_out[m] + fc_hidden_out[m] (.repeat(1,1,4)).
enum Q4MtpFusionStage : uint32_t {
    MTP_FUSION_STAGE_NORM_PAIR      = 0u,
    MTP_FUSION_STAGE_SUM_AND_REPEAT = 1u,
};

struct alignas(8) PcMtpFusionNorm {
    uint64_t embed_in_addr;        // +0x00: [M, 2048] FP16 (or FP32 if bit0) token embedding
    uint64_t hidden_in_addr;       // +0x08: [M, hidden_norm_dim] FP32 previous hidden state
    uint64_t norm_embed_w_addr;    // +0x10: [2048] FP32 mtp.pre_fc_norm_embedding.weight (+1.0)
    uint64_t norm_hidden_w_addr;   // +0x18: [hidden_norm_dim] FP32 mtp.pre_fc_norm_hidden.weight (+1.0)
    uint64_t norm_embed_out_addr;  // +0x20: [M, 2048] FP32 normalized embedding
    uint64_t norm_hidden_out_addr; // +0x28: [M, hidden_norm_dim] FP32 normalized hidden
    uint64_t fc_embed_out_addr;    // +0x30: [M, 2048] FP32 mtp.fc_embedding output
    uint64_t fc_hidden_out_addr;   // +0x38: [M, 2048] FP32 mtp.fc_hidden output
    uint64_t x_mtp_out_addr;       // +0x40: [M, 4, 2048] FP32 expanded MTP X_0
    uint32_t active_m;             // +0x48: 1..4
    uint32_t hidden_norm_dim;      // +0x4C: 8192 (4-stream) or 2048
    uint32_t stage;                // +0x50: Q4MtpFusionStage
    float    norm_eps;             // +0x54: 1e-6f
    uint32_t flags;                // +0x58: bit0=EMBED_IN_FP32
    uint32_t pad0;                 // +0x5C: 0
};
static_assert(sizeof(PcMtpFusionNorm) == 96u);
static_assert(sizeof(PcMtpFusionNorm) <= kMaxPushConstantBytes);
static_assert(alignof(PcMtpFusionNorm) == 8u);
static_assert(offsetof(PcMtpFusionNorm, x_mtp_out_addr) == 0x40u);
static_assert(offsetof(PcMtpFusionNorm, active_m) == 0x48u);

// 3.7 gdn_conv_rollback_commit.comp (WG=(256,1,1), grid=(42,1,1))
// WGs 0..29: 30 GDN conv1d ([3, 8192] FP32/layer); WG 30: 288 KiB dilated PLE conv1d ([9, 8192]);
// WGs 31..40: 10 main QSA qsa_idx_tail ([4, 128]); WG 41: MTP QSA layer 10 qsa_idx_tail ([4, 128]).
// Replays m = 0..commit_count-1 from untouched cur state into cur^1 (0-ULP exact!).
struct alignas(8) PcGdnConvRollbackCommit {
    uint64_t gdn_conv_in_addr;     // +0x00: [30, 3, 8192] FP32 cur (read-only)
    uint64_t gdn_conv_out_addr;    // +0x08: [30, 3, 8192] FP32 cur^1
    uint64_t gdn_conv_replay_addr; // +0x10: [30, 3, 8192] FP32 saved raw (q,k,v) for m=0..2
    uint64_t ple_conv_in_addr;     // +0x18: [9, 8192] FP32 cur (288 KiB, read-only)
    uint64_t ple_conv_out_addr;    // +0x20: [9, 8192] FP32 cur^1 (288 KiB)
    uint64_t ple_conv_replay_addr; // +0x28: [3, 8192] FP32 saved gated_val_normed for m=0..2
    uint64_t qsa_tail_in_addr;     // +0x30: [11, 4, 128] FP32 cur (read-only)
    uint64_t qsa_tail_out_addr;    // +0x38: [11, 4, 128] FP32 cur^1
    uint64_t qsa_tail_replay_addr; // +0x40: [11, 3, 128] FP32 saved raw k_idx for m=0..2
    uint32_t commit_count;         // +0x48: a in {1, 2, 3}
    uint32_t pos_base;             // +0x4C: token position of m=0
    uint32_t num_gdn_layers;       // +0x50: 30
    uint32_t num_qsa_layers;       // +0x54: 11 (10 main + 1 MTP)
    uint32_t ple_conv_dilation;             // +0x58: 3 (state_len = 9)
    uint32_t flags;                         // +0x5C: 0
    uint64_t runtime_state_addr = 0ULL;     // +0x60: M1E Slice 2 optional Q4HostTokenInput BDA (0 = use pc.pos_base)
};
static_assert(sizeof(PcGdnConvRollbackCommit) == 104u);
static_assert(sizeof(PcGdnConvRollbackCommit) <= kMaxPushConstantBytes);
static_assert(alignof(PcGdnConvRollbackCommit) == 8u);
static_assert(offsetof(PcGdnConvRollbackCommit, commit_count) == 0x48u);
static_assert(offsetof(PcGdnConvRollbackCommit, runtime_state_addr) == 0x60u);

// ----------------------------------------------------------------------------
// 4. Runtime Decode Configuration & Telemetry Structs (§6.1, §6.3)
// ----------------------------------------------------------------------------

enum class Q4RuntimeProfile : uint32_t {
    HEADLESS_32K  = 0u,
    HEADLESS_264K = 1u,
    WAYLAND_32K   = 2u,
};

struct Q4DecodeConfig {
    Q4RuntimeProfile profile            = Q4RuntimeProfile::HEADLESS_32K;
    uint32_t         max_context_tokens = 32768u;    // 32768 or 264192
    uint32_t         mtp_depth          = 0u;        // 0=M1, 1=M2, 2=M3 (default MTP), 3=M4 (A/B)
    uint32_t         qsa_sink_blocks    = 4u;
    uint32_t         qsa_local_blocks   = 64u;
    uint32_t         qsa_num_splits     = 16u;
    bool             resskip_enabled    = false;     // Opt-in Wayland ResSkip (#32)
    float            resskip_thresh     = 0.04f;     // Coding=0.04, Prose=0.07
    bool             greedy             = true;      // Greedy lowest-vocab_id vs Philox-4x32-10
    float            temperature        = 0.0f;
    uint32_t         top_k              = 64u;
    uint64_t         philox_seed        = 0x20261207ULL;
    uint64_t         moe_watchdog_us    = 200000ULL; // 200 ms Headless / 100 ms Wayland
    uint64_t         engram_watchdog_us = 50000ULL;  // 50 ms Headless / 20 ms Wayland
    bool             record_routing_trace = false;
    // Milestone 1F: Option C-HQ3 ERT manifest & dual-format RAM / TinyLFU policy
    std::string      ert_manifest_path;                          // Empty = unranked legacy mode
    uint32_t         ram_4p5_budget                     = 2000u; // Headless default when manifest supplied
    bool             unpin_cold_exit_boundary_to_ram4p5 = true;  // Effective only when !ert_manifest_path.empty()
    bool             enable_headless_lfu_promo          = false;
    uint32_t         lfu_promo_cadence                  = 16u;   // Committed-token cadence for Slice 3
    uint32_t         lfu_max_swaps                      = 4u;    // Max RAM<->VRAM 4.5-bpw swaps per boundary (1..8)
    uint32_t         lfu_age_period                     = 128u;  // TinyLFU heat-halving period in committed tokens
    bool             allow_nvme_promo_headless          = false; // Headless defaults to zero-NVMe RAM-DMA swap only
    // Slice 4A: Elastic bidirectional VRAM arena (+800 ram_4p5 shadow slots) & draft-only lm_head shortlist
    bool             elastic_vram                       = true;  // Default ON in headless-264k
    uint32_t         draft_shortlist_k                  = 49152u;// Draft-only lm_head shortlist capacity (0 = full 248,320)
};

struct Q4DecodeTelemetry {
    uint64_t steps_executed         = 0ULL;
    uint64_t tokens_generated       = 0ULL;  // Committed/emitted tokens (excludes rejected MTP drafts)
    uint64_t tokens_verified        = 0ULL;  // Raw verified slots (sum of active_m across verify steps)
    uint32_t dispatches_per_step    = 0u;    // Target: 601
    double   decode_tok_s           = 0.0;   // True effective committed tok/s (includes draft + verify + rollback)
    double   raw_verify_tok_s       = 0.0;   // Raw verify-only slots/s (excludes draft/rollback & rejections)
    double   prefill_tok_s          = 0.0;
    double   avg_step_ms            = 0.0;   // Per-step verify time (step_decode only)
    double   avg_round_ms           = 0.0;   // Full MTP round wall time (draft + verify + rollback)
    double   avg_idle_gap_ms        = 0.0;   // Gate: <= 0.50 ms Headless 1-submit
    double   max_wayland_block_ms   = 0.0;   // Gate: <= 12.0 ms/block
    double   lm_head_gb_s           = 0.0;   // Gate: >= 200 GB/s
    double   kvc_restore_gb_s       = 0.0;   // Gate: >= 2.0 GB/s
    uint64_t total_vram_hits        = 0ULL;
    uint64_t total_cpu_misses       = 0ULL;
    uint64_t total_disk_misses      = 0ULL;  // Gate: 0 Headless 264k
    uint64_t boundary_cpu_misses    = 0ULL;  // Gate: 0 (HQ-3 L0/L1/L38/L39 pinned)
    uint64_t skipped_disk_count     = 0ULL;  // Wayland ResSkip (#32)
    uint64_t resskip_warmup_triggers= 0ULL;  // > 30% 32-tok k=8 warmup (#32)
    uint64_t hq2_promo_violations   = 0ULL;  // Gate: 0 (HQ-2 strict)
    uint64_t engram_cache_hits      = 0ULL;
    uint64_t engram_cache_misses    = 0ULL;
    uint64_t engram_watchdog_trips  = 0ULL;  // Gate: 0
    uint64_t moe_watchdog_trips     = 0ULL;  // Gate: 0
    uint64_t mtp_draft_tokens       = 0ULL;
    uint64_t mtp_accepted_tokens    = 0ULL;
    uint64_t mtp_rollbacks          = 0ULL;
    uint64_t dynamic_vk_allocs      = 0ULL;  // Gate: 0
    double   cached_delta_mib       = 0.0;   // Gate: < 16 MiB
    int64_t  swap_delta_kib         = 0;     // Informational system-wide /proc/meminfo SwapFree delta
    uint64_t process_vm_swap_kib    = 0ULL;  // Gate: == 0 KiB (process-local /proc/self/status VmSwap)
    uint64_t major_faults           = 0ULL;  // Gate: == 0
    double   pure_gpu_ms            = 0.0;   // Per-step GPU compute time excluding CPU/Engram stalls
    double   cpu_compute_ms         = 0.0;   // Per-step 5c AVX2 CPU MoE compute time
    double   gpu_wait_ms            = 0.0;   // Per-step GPU stall waiting on CPU MoE via M_REBAR
    double   engram_wait_ms         = 0.0;   // Per-step GPU/CPU stall waiting on Entry-L1 Engram I/O
    uint64_t interior_vram_hits     = 0ULL;  // Interior layers (L2..L37) VRAM hits
    uint64_t interior_cpu_misses    = 0ULL;  // Interior layers (L2..L37) CPU RAM misses
    double   cb_record_ms           = 0.0;   // Per-step host CB reset/begin/record/end time
    double   mtp_draft_ms           = 0.0;   // Per-round MTP draft phase
    double   mtp_verify_ms          = 0.0;   // Per-round MTP verify phase
    double   mtp_rollback_ms        = 0.0;   // Per-round MTP rollback phase
    // Milestone 1F: ERT hit-rate, promotion & Option C-HQ3 boundary telemetry
    double   l2_l39_vram_hit_rate       = 0.0;  // VRAM hit ratio across L02..L39
    double   promo_ms                   = 0.0;  // Cumulative or per-step average promotion time
    uint64_t promo_ram_dma_count        = 0ULL;
    uint64_t promo_nvme_count           = 0ULL;
    uint32_t ram_4p5_active_slots       = 0u;
    uint64_t entry_boundary_cpu_misses  = 0ULL; // Strict L00..L01 CPU misses (gate == 0)
    uint64_t exit_boundary_ram4p5_hits  = 0ULL; // Cold L38..L39 4.5-bpw RAM hits under Option C-HQ3
    // Slice 4A: Elastic VRAM shadow slots telemetry
    uint32_t elastic_vram_slots         = 0u;   // Active elastic ram_4p5 shadow slots in VRAM
    uint64_t elastic_evictions          = 0ULL; // Zero-DMA watermark evictions back to LOC_RAM_SLOT
    double   elastic_boot_dma_ms        = 0.0;  // Boot DMA time uploading elastic shadow slots from RAM
};

} // namespace qwen4
