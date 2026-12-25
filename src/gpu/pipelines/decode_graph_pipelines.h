#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/isa_audit_abi.h"
#include "gpu/pipelines/pipeline_compiler.h"
#include "gpu/pipelines/single_layer_pipelines.h"

namespace qwen4 {

// ============================================================================
// Milestone 1D Full-Graph Decode Pipelines & Pre-Recorded CB Template Builder
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §6.1–§6.2 &
// include/qwen4/decode_graph_abi.h.
//
// All 7 Milestone 1D pipelines are compiled with forced Wave32 and live RX 7600
// ACO ISA audit assertions (Spills==0, Scratch==0 B, HW_REG_SHADER_CYCLES==0,
// exact VGPR/LDS/wave caps per §6.1).
// ============================================================================

// Milestone 1E: SPEC_M Vulkan Specialization Helper (constant_id = kSpecConstMId = 0)
struct Q4SpecMInfo {
    VkSpecializationMapEntry map_entry{};
    uint32_t                 spec_m = kSpecMDefault;

    VkSpecializationInfo vk_info() const noexcept {
        VkSpecializationInfo si{};
        si.mapEntryCount = 1u;
        si.pMapEntries   = &map_entry;
        si.dataSize      = sizeof(uint32_t);
        si.pData         = &spec_m;
        return si;
    }
};

inline Q4SpecMInfo make_spec_m_info(uint32_t spec_m) noexcept {
    Q4SpecMInfo out{};
    out.spec_m = (spec_m >= 1u && spec_m <= kSpecMCount) ? spec_m : kSpecMDefault;
    out.map_entry.constantID = kSpecConstMId;
    out.map_entry.offset     = 0u;
    out.map_entry.size       = sizeof(uint32_t);
    return out;
}

// Per-layer PINNED_STATIC weight BDAs (layer_id in 0..39, Q4kLayerSubIdx 1:1)
struct Q4LayerWeightBdas {
    // Router
    uint64_t router_gate_fp16 = 0ULL;        // Q4K_SUB_ROUTER_GATE_FP16        (0)

    // attn_hyper_connection
    uint64_t attn_hc_wdown_nib = 0ULL;       // Q4K_SUB_ATTN_HC_WDOWN_NIB       (10)
    uint64_t attn_hc_wdown_scl = 0ULL;       // Q4K_SUB_ATTN_HC_WDOWN_SCL       (11)
    uint64_t attn_hc_wup_nib = 0ULL;         // Q4K_SUB_ATTN_HC_WUP_NIB         (12)
    uint64_t attn_hc_wup_scl = 0ULL;         // Q4K_SUB_ATTN_HC_WUP_SCL         (13)
    uint64_t attn_hc_norm_fp32 = 0ULL;       // Q4K_SUB_ATTN_HC_NORM_FP32       (14)
    uint64_t attn_hc_inject_fp16 = 0ULL;     // Q4K_SUB_ATTN_HC_INJECT_FP16     (15)

    // mlp_hyper_connection
    uint64_t mlp_hc_wdown_nib = 0ULL;        // Q4K_SUB_MLP_HC_WDOWN_NIB        (20)
    uint64_t mlp_hc_wdown_scl = 0ULL;        // Q4K_SUB_MLP_HC_WDOWN_SCL        (21)
    uint64_t mlp_hc_wup_nib = 0ULL;          // Q4K_SUB_MLP_HC_WUP_NIB          (22)
    uint64_t mlp_hc_wup_scl = 0ULL;          // Q4K_SUB_MLP_HC_WUP_SCL          (23)
    uint64_t mlp_hc_norm_fp32 = 0ULL;        // Q4K_SUB_MLP_HC_NORM_FP32        (24)
    uint64_t mlp_hc_inject_fp16 = 0ULL;      // Q4K_SUB_MLP_HC_INJECT_FP16      (25)

    // Shared Expert & Gate (6 separate NVFP4 tensors + FP32/FP16 gate)
    uint64_t shared_gate_nib = 0ULL;         // Q4K_SUB_SHARED_GATE_NIB         (30)
    uint64_t shared_gate_scl = 0ULL;         // Q4K_SUB_SHARED_GATE_SCL         (31)
    uint64_t shared_up_nib = 0ULL;           // Q4K_SUB_SHARED_UP_NIB           (32)
    uint64_t shared_up_scl = 0ULL;           // Q4K_SUB_SHARED_UP_SCL           (33)
    uint64_t shared_down_nib = 0ULL;         // Q4K_SUB_SHARED_DOWN_NIB         (34)
    uint64_t shared_down_scl = 0ULL;         // Q4K_SUB_SHARED_DOWN_SCL         (35)
    uint64_t shared_expert_gate = 0ULL;      // Q4K_SUB_SHARED_EXPERT_GATE_FP32 (36)
    uint64_t shared_expert_slot_bda = 0ULL;  // Optional packed Q4Nvfp4ExpertSlot BDA for folded MoE

    // GDN linear_attn (L % 4 != 3)
    uint64_t gdn_inproj_qkv_nib = 0ULL;      // Q4K_SUB_GDN_INPROJ_QKV_NIB      (40)
    uint64_t gdn_inproj_qkv_scl = 0ULL;      // Q4K_SUB_GDN_INPROJ_QKV_SCL      (41)
    uint64_t gdn_inproj_z_nib = 0ULL;        // Q4K_SUB_GDN_INPROJ_Z_NIB        (42)
    uint64_t gdn_inproj_z_scl = 0ULL;        // Q4K_SUB_GDN_INPROJ_Z_SCL        (43)
    uint64_t gdn_out_proj_nib = 0ULL;        // Q4K_SUB_GDN_OUT_PROJ_NIB        (44)
    uint64_t gdn_out_proj_scl = 0ULL;        // Q4K_SUB_GDN_OUT_PROJ_SCL        (45)
    uint64_t gdn_inproj_a_fp16 = 0ULL;       // Q4K_SUB_GDN_INPROJ_A_FP16       (46)
    uint64_t gdn_inproj_b_fp16 = 0ULL;       // Q4K_SUB_GDN_INPROJ_B_FP16       (47)
    uint64_t gdn_conv1d_fp32 = 0ULL;         // Q4K_SUB_GDN_CONV1D_FP32         (48)
    uint64_t gdn_a_log_fp32 = 0ULL;          // Q4K_SUB_GDN_A_LOG_FP32          (49)
    uint64_t gdn_dt_bias_fp32 = 0ULL;        // Q4K_SUB_GDN_DT_BIAS_FP32        (50)
    uint64_t gdn_norm_fp32 = 0ULL;           // Q4K_SUB_GDN_NORM_FP32           (51)

    // QSA self_attn (L % 4 == 3)
    uint64_t qsa_q_proj_nib = 0ULL;          // Q4K_SUB_QSA_Q_PROJ_NIB          (60)
    uint64_t qsa_q_proj_scl = 0ULL;          // Q4K_SUB_QSA_Q_PROJ_SCL          (61)
    uint64_t qsa_k_proj_nib = 0ULL;          // Q4K_SUB_QSA_K_PROJ_NIB          (62)
    uint64_t qsa_k_proj_scl = 0ULL;          // Q4K_SUB_QSA_K_PROJ_SCL          (63)
    uint64_t qsa_v_proj_nib = 0ULL;          // Q4K_SUB_QSA_V_PROJ_NIB          (64)
    uint64_t qsa_v_proj_scl = 0ULL;          // Q4K_SUB_QSA_V_PROJ_SCL          (65)
    uint64_t qsa_o_proj_nib = 0ULL;          // Q4K_SUB_QSA_O_PROJ_NIB          (66)
    uint64_t qsa_o_proj_scl = 0ULL;          // Q4K_SUB_QSA_O_PROJ_SCL          (67)
    uint64_t qsa_idx_qk_nib = 0ULL;          // Q4K_SUB_QSA_IDX_QK_NIB          (68)
    uint64_t qsa_idx_qk_scl = 0ULL;          // Q4K_SUB_QSA_IDX_QK_SCL          (69)
    uint64_t qsa_q_norm_fp32 = 0ULL;         // Q4K_SUB_QSA_Q_NORM_FP32         (70)
    uint64_t qsa_k_norm_fp32 = 0ULL;         // Q4K_SUB_QSA_K_NORM_FP32         (71)
    uint64_t qsa_idx_qnorm_fp32 = 0ULL;      // Q4K_SUB_QSA_IDX_QNORM_FP32      (72)
    uint64_t qsa_idx_knorm_fp32 = 0ULL;      // Q4K_SUB_QSA_IDX_KNORM_FP32      (73)

    // Entry-L1 PLE (layer_id == 1 only)
    uint64_t ple_key_proj_nib = 0ULL;        // Q4K_SUB_PLE_KEY_PROJ_NIB        (80)
    uint64_t ple_key_proj_scl = 0ULL;        // Q4K_SUB_PLE_KEY_PROJ_SCL        (81)
    uint64_t ple_val_proj_nib = 0ULL;        // Q4K_SUB_PLE_VAL_PROJ_NIB        (82)
    uint64_t ple_val_proj_scl = 0ULL;        // Q4K_SUB_PLE_VAL_PROJ_SCL        (83)
    uint64_t ple_conv1d_fp32 = 0ULL;         // Q4K_SUB_PLE_CONV1D_FP32         (84)
    uint64_t ple_norm_key_fp32 = 0ULL;       // Q4K_SUB_PLE_NORM_KEY_FP32       (85)
    uint64_t ple_norm_query_fp32 = 0ULL;     // Q4K_SUB_PLE_NORM_QUERY_FP32     (86)
    uint64_t ple_norm_conv_fp32 = 0ULL;      // Q4K_SUB_PLE_NORM_CONV_FP32      (87)

    // Per-matrix two-level NVFP4 tensor_scales (default 1.0f for legacy .q4k)
    float attn_hc_wdown_tensor_scale = 1.0f;
    float attn_hc_wup_tensor_scale   = 1.0f;
    float mlp_hc_wdown_tensor_scale  = 1.0f;
    float mlp_hc_wup_tensor_scale    = 1.0f;
    float shared_gate_tensor_scale   = 1.0f;
    float shared_up_tensor_scale     = 1.0f;
    float shared_down_tensor_scale   = 1.0f;
    float gdn_inproj_qkv_tensor_scale = 1.0f;
    float gdn_inproj_z_tensor_scale   = 1.0f;
    float gdn_out_proj_tensor_scale   = 1.0f;
    float qsa_q_proj_tensor_scale     = 1.0f;
    float qsa_k_proj_tensor_scale     = 1.0f;
    float qsa_v_proj_tensor_scale     = 1.0f;
    float qsa_o_proj_tensor_scale     = 1.0f;
    float qsa_idx_qk_tensor_scale     = 1.0f;
    float ple_key_proj_tensor_scale   = 1.0f;
    float ple_val_proj_tensor_scale   = 1.0f;

    // Milestone 1G Slice 2: per-matrix planar Q8_0_BLK32 flags (default false = 0-ULP legacy NVFP4)
    bool attn_hc_wdown_is_q8          = false;
    bool attn_hc_wup_is_q8            = false;
    bool mlp_hc_wdown_is_q8           = false;
    bool mlp_hc_wup_is_q8             = false;
    bool shared_expert_is_q8          = false;
    bool gdn_inproj_qkv_is_q8         = false;
    bool gdn_inproj_z_is_q8           = false;
    bool gdn_out_proj_is_q8           = false;
    bool qsa_q_proj_is_q8             = false;
    bool qsa_k_proj_is_q8             = false;
    bool qsa_v_proj_is_q8             = false;
    bool qsa_o_proj_is_q8             = false;
    bool qsa_idx_qk_is_q8             = false;
    bool ple_key_proj_is_q8           = false;
    bool ple_val_proj_is_q8           = false;
};

// Global PINNED_STATIC weight BDAs (layer_id = 0xFFFF, Q4kGlobalSubIdx 1:1)
struct Q4GlobalWeightBdas {
    uint64_t lm_head_q8_int8 = 0ULL;         // Q4K_GLOBAL_LM_HEAD_Q8_INT8      (0)
    uint64_t lm_head_q8_fp16scl = 0ULL;      // Q4K_GLOBAL_LM_HEAD_Q8_FP16SCL   (1)
    uint64_t final_hc_wdown_nib = 0ULL;      // Q4K_GLOBAL_FINAL_HC_WDOWN_NIB   (10)
    uint64_t final_hc_wdown_scl = 0ULL;      // Q4K_GLOBAL_FINAL_HC_WDOWN_SCL   (11)
    uint64_t final_hc_wup_nib = 0ULL;        // Q4K_GLOBAL_FINAL_HC_WUP_NIB     (12)
    uint64_t final_hc_wup_scl = 0ULL;        // Q4K_GLOBAL_FINAL_HC_WUP_SCL     (13)
    uint64_t final_hc_norm_fp32 = 0ULL;      // Q4K_GLOBAL_FINAL_HC_NORM_FP32   (14)

    float final_hc_wdown_tensor_scale = 1.0f;
    float final_hc_wup_tensor_scale   = 1.0f;

    bool final_hc_wdown_is_q8         = false;
    bool final_hc_wup_is_q8           = false;
};

// MTP_HEAD weight BDAs (layer_id = 40, Q4kMtpSubIdx 1:1)
struct Q4MtpWeightBdas {
    uint64_t pre_fc_norm_embed_fp32 = 0ULL;  // Q4K_MTP_PRE_FC_NORM_EMBED_FP32  (0)
    uint64_t pre_fc_norm_hidden_fp32 = 0ULL; // Q4K_MTP_PRE_FC_NORM_HIDDEN_FP32 (1)
    uint64_t fc_embed_nib = 0ULL;            // Q4K_MTP_FC_EMBED_NIB            (2)
    uint64_t fc_embed_scl = 0ULL;            // Q4K_MTP_FC_EMBED_SCL            (3)
    uint64_t fc_hidden_nib = 0ULL;           // Q4K_MTP_FC_HIDDEN_NIB           (4)
    uint64_t fc_hidden_scl = 0ULL;           // Q4K_MTP_FC_HIDDEN_SCL           (5)

    uint64_t final_hc_wdown_nib = 0ULL;      // Q4K_MTP_FINAL_HC_WDOWN_NIB      (10)
    uint64_t final_hc_wdown_scl = 0ULL;      // Q4K_MTP_FINAL_HC_WDOWN_SCL      (11)
    uint64_t final_hc_wup_nib = 0ULL;        // Q4K_MTP_FINAL_HC_WUP_NIB        (12)
    uint64_t final_hc_wup_scl = 0ULL;        // Q4K_MTP_FINAL_HC_WUP_SCL        (13)
    uint64_t final_hc_norm_fp32 = 0ULL;      // Q4K_MTP_FINAL_HC_NORM_FP32      (14)

    uint64_t attn_hc_wdown_nib = 0ULL;       // Q4K_MTP_ATTN_HC_WDOWN_NIB       (20)
    uint64_t attn_hc_wdown_scl = 0ULL;       // Q4K_MTP_ATTN_HC_WDOWN_SCL       (21)
    uint64_t attn_hc_wup_nib = 0ULL;         // Q4K_MTP_ATTN_HC_WUP_NIB         (22)
    uint64_t attn_hc_wup_scl = 0ULL;         // Q4K_MTP_ATTN_HC_WUP_SCL         (23)
    uint64_t attn_hc_norm_fp32 = 0ULL;       // Q4K_MTP_ATTN_HC_NORM_FP32       (24)
    uint64_t attn_hc_inject_fp16 = 0ULL;     // Q4K_MTP_ATTN_HC_INJECT_FP16     (25)

    uint64_t mlp_hc_wdown_nib = 0ULL;        // Q4K_MTP_MLP_HC_WDOWN_NIB        (30)
    uint64_t mlp_hc_wdown_scl = 0ULL;        // Q4K_MTP_MLP_HC_WDOWN_SCL        (31)
    uint64_t mlp_hc_wup_nib = 0ULL;          // Q4K_MTP_MLP_HC_WUP_NIB          (32)
    uint64_t mlp_hc_wup_scl = 0ULL;          // Q4K_MTP_MLP_HC_WUP_SCL          (33)
    uint64_t mlp_hc_norm_fp32 = 0ULL;        // Q4K_MTP_MLP_HC_NORM_FP32        (34)
    uint64_t mlp_hc_inject_fp16 = 0ULL;      // Q4K_MTP_MLP_HC_INJECT_FP16      (35)

    uint64_t qsa_q_proj_nib = 0ULL;          // Q4K_MTP_QSA_Q_PROJ_NIB          (40)
    uint64_t qsa_q_proj_scl = 0ULL;          // Q4K_MTP_QSA_Q_PROJ_SCL          (41)
    uint64_t qsa_k_proj_nib = 0ULL;          // Q4K_MTP_QSA_K_PROJ_NIB          (42)
    uint64_t qsa_k_proj_scl = 0ULL;          // Q4K_MTP_QSA_K_PROJ_SCL          (43)
    uint64_t qsa_v_proj_nib = 0ULL;          // Q4K_MTP_QSA_V_PROJ_NIB          (44)
    uint64_t qsa_v_proj_scl = 0ULL;          // Q4K_MTP_QSA_V_PROJ_SCL          (45)
    uint64_t qsa_o_proj_nib = 0ULL;          // Q4K_MTP_QSA_O_PROJ_NIB          (46)
    uint64_t qsa_o_proj_scl = 0ULL;          // Q4K_MTP_QSA_O_PROJ_SCL          (47)
    uint64_t qsa_idx_qk_nib = 0ULL;          // Q4K_MTP_QSA_IDX_QK_NIB          (48)
    uint64_t qsa_idx_qk_scl = 0ULL;          // Q4K_MTP_QSA_IDX_QK_SCL          (49)
    uint64_t qsa_q_norm_fp32 = 0ULL;         // Q4K_MTP_QSA_Q_NORM_FP32         (50)
    uint64_t qsa_k_norm_fp32 = 0ULL;         // Q4K_MTP_QSA_K_NORM_FP32         (51)
    uint64_t qsa_idx_qnorm_fp32 = 0ULL;      // Q4K_MTP_QSA_IDX_QNORM_FP32      (52)
    uint64_t qsa_idx_knorm_fp32 = 0ULL;      // Q4K_MTP_QSA_IDX_KNORM_FP32      (53)

    uint64_t router_gate_fp16 = 0ULL;        // Q4K_MTP_ROUTER_GATE_FP16        (60)
    uint64_t shared_gate_nib = 0ULL;         // Q4K_MTP_SHARED_GATE_NIB         (61)
    uint64_t shared_gate_scl = 0ULL;         // Q4K_MTP_SHARED_GATE_SCL         (62)
    uint64_t shared_up_nib = 0ULL;           // Q4K_MTP_SHARED_UP_NIB           (63)
    uint64_t shared_up_scl = 0ULL;           // Q4K_MTP_SHARED_UP_SCL           (64)
    uint64_t shared_down_nib = 0ULL;         // Q4K_MTP_SHARED_DOWN_NIB         (65)
    uint64_t shared_down_scl = 0ULL;         // Q4K_MTP_SHARED_DOWN_SCL         (66)
    uint64_t shared_expert_gate = 0ULL;      // Q4K_MTP_SHARED_EXPERT_GATE_FP32 (67)
    uint64_t shared_expert_slot_bda = 0ULL;  // Optional packed Q4Nvfp4ExpertSlot BDA for folded MoE
    uint64_t routed_experts_base_bda = 0ULL; // Q4K_MTP_ROUTED_EXPERTS_SLOTS    (70)

    // Per-matrix two-level NVFP4 tensor_scales (default 1.0f for legacy .q4k)
    float fc_embed_tensor_scale       = 1.0f;
    float fc_hidden_tensor_scale      = 1.0f;
    float final_hc_wdown_tensor_scale = 1.0f;
    float final_hc_wup_tensor_scale   = 1.0f;
    float attn_hc_wdown_tensor_scale  = 1.0f;
    float attn_hc_wup_tensor_scale    = 1.0f;
    float mlp_hc_wdown_tensor_scale   = 1.0f;
    float mlp_hc_wup_tensor_scale     = 1.0f;
    float qsa_q_proj_tensor_scale     = 1.0f;
    float qsa_k_proj_tensor_scale     = 1.0f;
    float qsa_v_proj_tensor_scale     = 1.0f;
    float qsa_o_proj_tensor_scale     = 1.0f;
    float qsa_idx_qk_tensor_scale     = 1.0f;
    float shared_gate_tensor_scale    = 1.0f;
    float shared_up_tensor_scale      = 1.0f;
    float shared_down_tensor_scale    = 1.0f;

    // Milestone 1G Slice 2: per-matrix planar Q8_0_BLK32 flags
    bool fc_embed_is_q8               = false;
    bool fc_hidden_is_q8              = false;
    bool final_hc_wdown_is_q8         = false;
    bool final_hc_wup_is_q8           = false;
    bool attn_hc_wdown_is_q8          = false;
    bool attn_hc_wup_is_q8            = false;
    bool mlp_hc_wdown_is_q8           = false;
    bool mlp_hc_wup_is_q8             = false;
    bool qsa_q_proj_is_q8             = false;
    bool qsa_k_proj_is_q8             = false;
    bool qsa_v_proj_is_q8             = false;
    bool qsa_o_proj_is_q8             = false;
    bool qsa_idx_qk_is_q8             = false;
    bool shared_expert_is_q8          = false;
};

// Complete resolved model weight BDA table
struct Q4ModelWeightBdas {
    std::array<Q4LayerWeightBdas, kNumLayers> layers{};
    Q4GlobalWeightBdas                        global{};
    Q4MtpWeightBdas                           mtp{};
    uint64_t                                  vram_expert_pool_base_bda = 0ULL;
};

// Pre-allocated runtime state & scratchpad BDAs for CB template recording
struct Q4DecodeRuntimeBdas {
    // M_REBAR + ERT + Indirect Dispatch Block
    uint64_t rebar_bda = 0ULL;
    uint64_t ert_bda = 0ULL;
    uint64_t runtime_state_bda = 0ULL;
    uint64_t indirect_block_bda = 0ULL;
    VkBuffer indirect_block_buffer = VK_NULL_HANDLE;
    VkDeviceSize indirect_block_offset = 0ULL;

    // Persistent Ping-Pong Recurrent / Conv / QSA-Tail States (buf 0 & buf 1)
    uint64_t gdn_s_state_bda[2] = {0ULL, 0ULL};      // [30, 32, 128, 128] FP16 (30 MiB each)
    uint64_t gdn_conv_state_bda[2] = {0ULL, 0ULL};   // [30, 3, 8192] FP32
    uint64_t gdn_conv_replay_bda = 0ULL;             // [30, 3, 8192] FP32
    uint64_t gdn_q_replay_bda = 0ULL;                // [30, 3, 32, 128] FP32 (for S rollback)
    uint64_t gdn_k_replay_bda = 0ULL;                // [30, 3, 32, 128] FP32
    uint64_t gdn_v_replay_bda = 0ULL;                // [30, 3, 32, 128] FP32
    uint64_t gdn_decay_replay_bda = 0ULL;            // [30, 3, 32] FP32
    uint64_t gdn_beta_replay_bda = 0ULL;             // [30, 3, 32] FP32

    uint64_t ple_conv_state_bda[2] = {0ULL, 0ULL};   // [9, 8192] FP32 (288 KiB each)
    uint64_t ple_conv_replay_bda = 0ULL;             // [3, 8192] FP32

    // QSA KV & Indexer Paged Pools (11 layers: 0..9 main + 10 MTP)
    uint64_t qsa_kv_pool_bda = 0ULL;
    uint64_t qsa_idx_pool_bda = 0ULL;
    uint64_t qsa_kv_page_table_bda = 0ULL;           // [11, max_pages] uint32_t
    uint64_t qsa_idx_page_table_bda = 0ULL;          // [11, max_idx_pages] uint32_t
    uint32_t qsa_kv_page_table_stride = 0u;          // pages per layer
    uint32_t qsa_idx_page_table_stride = 0u;         // idx pages per layer
    uint64_t qsa_tail_state_bda[2] = {0ULL, 0ULL};   // [11, 4, 128] FP32
    uint64_t qsa_tail_replay_bda = 0ULL;             // [11, 3, 128] FP32

    // Per-step Activation & Scratchpad Buffers (all pre-allocated, 0 dynamic allocs)
    uint64_t x_stream_bda = 0ULL;                    // [4, 4, 2048] FP32 X_L
    uint64_t h_norm_bda = 0ULL;                      // [4, 4, 2048] FP32 hc_norm(X_L)
    uint64_t hc_z256_bda = 0ULL;                     // [4, 256] FP32
    uint64_t hc_wup_out_bda = 0ULL;                  // [4, 4, 2048] FP32
    uint64_t hc_inj_attn_bda = 0ULL;                 // [4, 4] FP32
    uint64_t hc_inj_mlp_bda[2] = {0ULL, 0ULL};       // [4, 4] FP32 ping-pong (even/odd layers)
    uint64_t hc_mixed_bda = 0ULL;                    // [4, 2048] FP32
    uint64_t mixer_out_bda = 0ULL;                   // [4, 2048] FP32

    // GDN scratch
    uint64_t gdn_qkv_bda = 0ULL;                     // [4, 8192] FP32
    uint64_t gdn_z_bda = 0ULL;                       // [4, 4096] FP32
    uint64_t gdn_a_bda = 0ULL;                       // [4, 32] FP32
    uint64_t gdn_b_bda = 0ULL;                       // [4, 32] FP32
    uint64_t gdn_conv_out_bda = 0ULL;                // [4, 8192] FP32 (q,k,v post-conv1d+silu+l2norm)
    uint64_t gdn_o_bda = 0ULL;                       // [4, 4096] FP32

    // QSA scratch
    uint64_t qsa_q_gate_bda = 0ULL;                  // [4, 8192] FP32
    uint64_t qsa_k_bda = 0ULL;                       // [4, 512] FP32
    uint64_t qsa_v_bda = 0ULL;                       // [4, 512] FP32
    uint64_t qsa_idx_qk_bda = 0ULL;                  // [4, 640] FP32
    uint64_t qsa_q_rot_bda = 0ULL;                   // [4, 16, 256] FP32
    uint64_t qsa_idx_q_rot_bda = 0ULL;               // [4, 4, 128] FP32
    uint64_t qsa_idx_scores_bda = 0ULL;              // [4, max_blocks] FP32
    uint64_t qsa_idx_hist_bda = 0ULL;                // [4, 256] uint32_t
    uint64_t qsa_top512_bda = 0ULL;                  // [4, 512] uint32_t
    uint64_t qsa_splitk_out_bda = 0ULL;              // [4, 64, 16, 256] FP32
    uint64_t qsa_splitk_lse_bda = 0ULL;              // [4, 64, 16] FP32
    uint64_t qsa_attn_out_bda = 0ULL;                // [4, 4096] FP32

    // Entry-L1 PLE scratch
    uint64_t ple_x_cached_bda = 0ULL;
    uint64_t ple_key_bda = 0ULL;                     // [4, 8192] FP32
    uint64_t ple_val_bda = 0ULL;                     // [4, 2048] FP32

    // Router & MoE scratch
    uint64_t router_logits_bda = 0ULL;               // [4, 256] FP32
    uint64_t shared_gate_bda = 0ULL;                 // [4] FP32
    uint64_t routing_plan_bda[2] = {0ULL, 0ULL};     // Q4RoutingPlan ping-pong (even/odd layers)
    uint64_t moe_gate_up_bda = 0ULL;                 // [33, 4, 512] FP16
    uint64_t moe_down_partials_bda = 0ULL;           // [33, 4, 2048] FP32

    // Final HC + LM Head + Argmax scratch
    uint64_t h_final_bda = 0ULL;                     // [4, 2048] FP32
    uint64_t lm_logits_bda = 0ULL;                   // [4, 248320] FP32
    uint64_t lm_partial_vals_bda = 0ULL;             // [4, 256] FP32
    uint64_t lm_partial_ids_bda = 0ULL;              // [4, 256] uint32_t

    // MTP scratch
    uint64_t mtp_norm_embed_bda = 0ULL;              // [4, 2048] FP32
    uint64_t mtp_norm_hidden_bda = 0ULL;             // [4, 8192] FP32
    uint64_t mtp_fc_embed_bda = 0ULL;                // [4, 2048] FP32
    uint64_t mtp_fc_hidden_bda = 0ULL;               // [4, 2048] FP32
    uint64_t mtp_x_stream_bda = 0ULL;                // [4, 4, 2048] FP32
};

// Opt-in per-dispatch GPU timestamp profiling (OFF by default; zero static CB overhead)
enum class Q4KernelBucket : uint32_t {
    PREAMBLE = 0u,             // decode_indirect_setup + embed_hc_init
    HC_PRE_MIX,                // hc_pre_mix_rebar_merge (40x, raw incl. spin)
    HC_POST_MIXER,             // hc_post_mixer_pre_moe (40x)
    HC_WDOWN,                  // dense_nvfp4_gemv N=256 K=8192 (81x, 91.1 MiB)
    HC_WUP_COMBINE,            // hc_wup_combine_nvfp4 (81x, 91.1 MiB)
    GDN_INPROJ,                // gdn_inproj_nvfp4 (30x)
    GDN_CONV1D,                // gdn_conv1d_silu_l2norm (30x)
    GDN_DECODE,                // gated_deltanet_decode (30x)
    GDN_OUT_PROJ,              // dense_nvfp4_gemv GDN out_proj (30x)
    QSA_QKV_IDX,               // qsa_qkv_idx_nvfp4 (10x)
    QSA_ATTN_CHAIN,            // qsa_rope + indexer + sparse_attn + splitk (10x)
    QSA_O_PROJ,                // dense_nvfp4_gemv QSA o_proj (10x)
    ROUTER_GEMV,               // router_fp16_gemv_q4 (40x, 40 MiB)
    ROUTER_TOP8,               // router_top8_ert_dispatch_q4 (40x)
    MOE_GATE_UP,               // moe_nvfp4_gate_up_swiglu_q4 (40x)
    MOE_DOWN_PROJ,             // moe_nvfp4_down_proj_q4 (40x)
    SHARED_Q8_GATE_UP,         // shared_expert_q8_gate_up_swiglu_q4 (40x, Dense8 Q8)
    SHARED_Q8_DOWN_PROJ,       // shared_expert_q8_down_proj_q4 (40x, Dense8 Q8)
    ENGRAM_L1_POLL,
    ENGRAM_L1_KEY_GEMV,
    ENGRAM_L1_VAL_GEMV,
    ENGRAM_L1_GATE_CONV,
    FINAL_HC_COLLAPSE,         // final_hc_collapse_q4 (1x, raw incl. spin)
    LM_HEAD_Q8,                // lm_head_q8_gemv_q4 (1x, 515 MiB)
    LM_HEAD_ARGMAX,            // lm_head_argmax_topk_q4 (2x)
    OTHER,                     // fallback (MTP / rollback)
    COUNT
};

struct Q4DispatchProfileHook {
    VkQueryPool                 query_pool  = VK_NULL_HANDLE;
    uint32_t                    max_queries = 0u;
    uint32_t                    next_query  = 0u;
    std::vector<Q4KernelBucket> buckets;
};

// Recording parameters for pre-recorded CB templates
struct Q4CbRecordParams {
    bool exact_top64 = false;
    Q4CbTemplateId template_id           = CB_TMPL_HEADLESS_M1;
    uint32_t       active_m              = 1u;          // 1..4
    uint32_t       pos_base              = 0u;
    uint32_t       seq_len               = 1u;
    uint32_t       token_seq             = 1u;
    uint32_t       engram_target_seq     = 1u;
    uint32_t       gdn_state_buf_idx     = 0u;          // 0 or 1
    uint32_t       mtp_commit_count      = 1u;          // 1..3 for rollback
    uint32_t       qsa_sink_blocks       = 4u;
    uint32_t       qsa_local_blocks      = 64u;
    uint32_t       qsa_num_splits        = 16u;
    uint32_t       vocab_size            = kVocabSize;
    uint64_t       moe_watchdog_ticks    = 20000000ULL; // 200 ms @ 100 MHz
    uint64_t       engram_watchdog_ticks = 5000000ULL;  // 50 ms @ 100 MHz
    uint32_t       poll_backoff_ticks    = 50u;         // 500 ns
    uint32_t       base_moe_req_seq      = 1u;          // monotonic doorbell base
    bool           use_indirect_m        = true;        // vkCmdDispatchIndirect for M-scaled shaders
    bool           shared_gate_is_fp32   = true;        // real .q4k sub_idx=36/67 is FP32
    bool           ple_enabled           = true;        // true for L1 PLE unless B0 Wayland paused
    bool           mtp_hidden_is_4stream = true;        // true for real .q4k [8192] pre_fc_norm_hidden
    bool           resskip_enabled       = false;       // Wayland opt-in ResSkip (#32)
    float          resskip_thresh        = 0.04f;       // Wayland ResSkip router weight threshold
    uint32_t       mtp_src_token_idx     = 0u;          // 0..3: token slot in x_stream_bda feeding MTP draft d=0 (a-1)
    bool           mtp_chain_from_draft       = false;       // false for d=0 (from x_stream_bda[mtp_src_token_idx]), true for d>=1 (from mtp_x_stream_bda)
    uint32_t       rollback_num_qsa_layers    = 11u;         // 10 when MTP inactive, 11 when MTP active
    bool           use_static_cb_runtime_state = false;      // M1E Slice 2: read per-step dynamic fields from M_REBAR host_in
    Q4DispatchProfileHook* profile_hook        = nullptr;    // M1E Slice 4.5: opt-in per-dispatch timestamp profiler
    uint64_t       draft_shortlist_ids_bda     = 0ULL;       // Slice 4A: draft-only [K] uint32 vocab IDs (0 = full vocab)
    uint32_t       draft_shortlist_k           = 0u;         // Slice 4A: shortlist count K (e.g. 49152)
    bool           gdn_o_fp16                  = false;      // Slice 7C: opt-in FP16 gdn_o (24 KiB @ M=3, gated on zero KLD)
};

class DecodeGraphPipelines {
public:
    DecodeGraphPipelines() = default;
    ~DecodeGraphPipelines();

    DecodeGraphPipelines(const DecodeGraphPipelines&) = delete;
    DecodeGraphPipelines& operator=(const DecodeGraphPipelines&) = delete;

    // Compile, validate, and live-audit all 7 Milestone 1D compute pipelines from shader_dir.
    Q4Status init(VkDevice device,
                  const std::string& shader_dir = QWEN4_SHADER_DIR,
                  const std::string& isa_dump_dir = {});

    void destroy() noexcept;

    bool is_initialized() const noexcept { return initialized_; }

    // --- 7 Milestone 1D Compute Pipelines ---
    const Q4PipelineEntry& decode_indirect_setup_q4() const noexcept { return decode_indirect_setup_q4_; }
    const Q4PipelineEntry& embed_hc_init_q4() const noexcept { return embed_hc_init_q4_; }
    const Q4PipelineEntry& final_hc_collapse_q4() const noexcept { return final_hc_collapse_q4_; }
    const Q4PipelineEntry& lm_head_q8_gemv_q4(uint32_t spec_m = 0u) const noexcept {
        return lm_head_q8_gemv_q4_[spec_m <= 4u ? spec_m : 0u];
    }
    const Q4PipelineEntry& lm_head_argmax_topk_q4() const noexcept { return lm_head_argmax_topk_q4_; }
    const Q4PipelineEntry& mtp_fusion_norm_q4() const noexcept { return mtp_fusion_norm_q4_; }
    const Q4PipelineEntry& gdn_conv_rollback_commit() const noexcept { return gdn_conv_rollback_commit_; }

    const std::vector<Q4IsaAuditReport>& audit_reports() const noexcept { return audit_reports_; }
    bool all_isa_audits_passed() const noexcept;

    // --- Pre-Recorded Command Buffer Template Builders (§6.2) ---
    // Records the complete command stream for params.template_id into an already-begun VkCommandBuffer.
    // Returns exact dispatch count in *out_dispatches_recorded (target: 601 for full 40-layer step).
    Q4Status record_cb_template(VkCommandBuffer cmd,
                                const SingleLayerPipelines& p1c,
                                const Q4ModelWeightBdas& weights,
                                const Q4DecodeRuntimeBdas& rt,
                                const Q4CbRecordParams& params,
                                uint32_t* out_dispatches_recorded = nullptr) const;

    // Records preamble (decode_indirect_setup + embed_hc_init).
    Q4Status record_preamble(VkCommandBuffer cmd,
                             const Q4DecodeRuntimeBdas& rt,
                             const Q4CbRecordParams& params,
                             uint32_t* out_dispatches_recorded = nullptr) const;

    // Records layers [layer_begin, layer_end) (e.g., 0..40 headless or 10-layer Wayland blocks B0..B3).
    Q4Status record_layer_range(VkCommandBuffer cmd,
                                const SingleLayerPipelines& p1c,
                                const Q4ModelWeightBdas& weights,
                                const Q4DecodeRuntimeBdas& rt,
                                const Q4CbRecordParams& params,
                                uint32_t layer_begin,
                                uint32_t layer_end,
                                uint32_t* out_dispatches_recorded = nullptr) const;

    // Records Final HC collapse + LM Head Q8_0 GEMV + 2-stage Argmax/Top64.
    Q4Status record_final_head(VkCommandBuffer cmd,
                               const SingleLayerPipelines& p1c,
                               const Q4ModelWeightBdas& weights,
                               const Q4DecodeRuntimeBdas& rt,
                               const Q4CbRecordParams& params,
                               uint32_t* out_dispatches_recorded = nullptr) const;

    // Records 1-layer QSA MTP draft step (mtp_fusion_norm -> fc_embed/fc_hidden -> MTP QSA+MoE -> Final HC -> LM Head).
    Q4Status record_mtp_draft(VkCommandBuffer cmd,
                              const SingleLayerPipelines& p1c,
                              const Q4ModelWeightBdas& weights,
                              const Q4DecodeRuntimeBdas& rt,
                              const Q4CbRecordParams& params,
                              uint32_t* out_dispatches_recorded = nullptr) const;

    // Records 0-ULP GDN S-state + 42-WG Conv/PLE/11L-QSA-tail rollback commit (cur -> cur^1).
    Q4Status record_gdn_rollback(VkCommandBuffer cmd,
                                 const SingleLayerPipelines& p1c,
                                 const Q4DecodeRuntimeBdas& rt,
                                 const Q4CbRecordParams& params,
                                 uint32_t* out_dispatches_recorded = nullptr) const;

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

    Q4PipelineEntry decode_indirect_setup_q4_{};
    Q4PipelineEntry embed_hc_init_q4_{};
    Q4PipelineEntry final_hc_collapse_q4_{};
    std::array<Q4PipelineEntry, 5u> lm_head_q8_gemv_q4_{};
    Q4PipelineEntry lm_head_argmax_topk_q4_{};
    Q4PipelineEntry mtp_fusion_norm_q4_{};
    Q4PipelineEntry gdn_conv_rollback_commit_{};

    std::vector<Q4IsaAuditReport> audit_reports_;
};

} // namespace qwen4
