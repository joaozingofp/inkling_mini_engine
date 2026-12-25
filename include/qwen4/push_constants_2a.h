#pragma once

#include <cstddef>
#include <cstdint>

namespace qwen4 {

// ============================================================================
// Phase 2A — Slice 1 Prefill Push-Constant ABI (all structs alignas(8), <= 128 B)
// Strictly standalone from push_constants_1c.h to guarantee 0-ULP decode preservation.
// ============================================================================

// Shared activation modes for PcPrefillWmma
enum Q4PrefillActMode : uint32_t {
    PREFILL_ACT_NONE    = 0u,
    PREFILL_ACT_SILU    = 1u,
    PREFILL_ACT_SIGMOID = 2u,
};

// Flags for PcPrefillWmma
enum Q4PrefillWmmaFlags : uint32_t {
    PREFILL_WMMA_FLAG_NONE        = 0u,
    PREFILL_WMMA_FLAG_X_IS_FP32   = 1u << 0,
    PREFILL_WMMA_FLAG_OUT_IS_FP16 = 1u << 1,
    PREFILL_WMMA_FLAG_ACCUM_ADD   = 1u << 2,
    PREFILL_WMMA_FLAG_GATHER_X    = 1u << 3, // Indirect row gather: X[tok_ids[m], :]
    PREFILL_WMMA_FLAG_SCATTER_ADD = 1u << 4, // Weighted scatter-add: Y[tok_ids[m], :] += weights[m] * out[m, :]
};

// Unified push constants for prefill_q8_wmma.comp, prefill_nvfp4_wmma.comp, prefill_q3_wmma.comp
struct alignas(8) PcPrefillWmma {
    uint64_t x_addr;       // +0x00: [M, K] FP16 (default) or FP32 (X_IS_FP32)
    uint64_t w_quant_addr; // +0x08: Q8 [N,K] i8 | NVFP4 [N,K/2] u8 | Q3 [N,K/4] qlo u8
    uint64_t w_qhi_addr;   // +0x10: Q3 [N,K/8] sign u8 (0 for Q8 / NVFP4)
    uint64_t w_scl_addr;   // +0x18: Q8 [N,K/32] f16 | NVFP4/Q3 [N,K/16] e4m3fn u8
    uint64_t y_addr;       // +0x20: [M, N] FP32 (default) or FP16 (OUT_IS_FP16)
    uint32_t m_dim;        // +0x28: M (arbitrary >= 1)
    uint32_t n_dim;        // +0x2C: N (arbitrary >= 1)
    uint32_t k_dim;        // +0x30: K (multiple of 32)
    float    output_scale; // +0x34: FP32 tensor_scale or 0.25f for HC W_down
    uint32_t act_mode;     // +0x38: Q4PrefillActMode
    uint32_t flags;        // +0x3C: Q4PrefillWmmaFlags
    uint64_t tok_ids_addr; // +0x40: optional [M] uint32_t for GATHER_X / SCATTER_ADD (0 = unused)
    uint64_t weights_addr; // +0x48: optional [M] float for SCATTER_ADD (0 = unused)
};
static_assert(sizeof(PcPrefillWmma) == 80u, "PcPrefillWmma size mismatch");
static_assert(sizeof(PcPrefillWmma) <= 128u, "PcPrefillWmma exceeds 128 B");
static_assert(alignof(PcPrefillWmma) == 8u, "PcPrefillWmma align mismatch");
static_assert(offsetof(PcPrefillWmma, w_scl_addr) == 0x18u, "PcPrefillWmma w_scl_addr offset");
static_assert(offsetof(PcPrefillWmma, m_dim) == 0x28u, "PcPrefillWmma m_dim offset");
static_assert(offsetof(PcPrefillWmma, output_scale) == 0x34u, "PcPrefillWmma output_scale offset");
static_assert(offsetof(PcPrefillWmma, flags) == 0x3Cu, "PcPrefillWmma flags offset");
static_assert(offsetof(PcPrefillWmma, tok_ids_addr) == 0x40u, "PcPrefillWmma tok_ids_addr offset");
static_assert(offsetof(PcPrefillWmma, weights_addr) == 0x48u, "PcPrefillWmma weights_addr offset");

// Flags for PcGdnConv1dPrefill
enum Q4GdnConvPrefillFlags : uint32_t {
    GDN_CONV_PREFILL_FLAG_NONE       = 0u,
    GDN_CONV_PREFILL_FLAG_QKV_IS_F16 = 1u << 0,
    GDN_CONV_PREFILL_FLAG_AB_IS_F16  = 1u << 1,
};

// Push constants for gdn_conv1d_prefill.comp
struct alignas(8) PcGdnConv1dPrefill {
    uint64_t qkv_in_addr;         // +0x00: [seq_len, 8192] FP32 (or FP16)
    uint64_t a_in_addr;           // +0x08: [seq_len, 32] FP32 (or FP16)
    uint64_t b_in_addr;           // +0x10: [seq_len, 32] FP32 (or FP16)
    uint64_t conv_w_addr;         // +0x18: [8192, 4] FP32 depthwise conv1d weights (K=4)
    uint64_t a_log_addr;          // +0x20: [32] FP32
    uint64_t dt_bias_addr;        // +0x28: [32] FP32
    uint64_t conv_state_in_addr;  // +0x30: [3, 8192] FP32 (read-only)
    uint64_t conv_state_out_addr; // +0x38: [3, 8192] FP32
    uint64_t q_out_addr;          // +0x40: [seq_len, 16, 128] FP32 L2-normed & 1/sqrt(128)-scaled
    uint64_t k_out_addr;          // +0x48: [seq_len, 16, 128] FP32 L2-normed
    uint64_t v_out_addr;          // +0x50: [seq_len, 32, 128] FP32 SiLU(conv(v))
    uint64_t g_out_addr;          // +0x58: [seq_len, 32] FP32 log-decay g <= 0
    uint64_t beta_out_addr;       // +0x60: [seq_len, 32] FP32 sigmoid(b)
    uint32_t seq_len;             // +0x68: number of tokens in chunk
    uint32_t flags;               // +0x6C: Q4GdnConvPrefillFlags
};
static_assert(sizeof(PcGdnConv1dPrefill) == 112u, "PcGdnConv1dPrefill size mismatch");
static_assert(sizeof(PcGdnConv1dPrefill) <= 128u, "PcGdnConv1dPrefill exceeds 128 B");
static_assert(alignof(PcGdnConv1dPrefill) == 8u, "PcGdnConv1dPrefill align mismatch");
static_assert(offsetof(PcGdnConv1dPrefill, conv_state_in_addr) == 0x30u, "conv_state_in_addr offset");
static_assert(offsetof(PcGdnConv1dPrefill, g_out_addr) == 0x58u, "g_out_addr offset");
static_assert(offsetof(PcGdnConv1dPrefill, seq_len) == 0x68u, "seq_len offset");

// Flags for PcGdnPrefillWy32
enum Q4GdnWy32Flags : uint32_t {
    GDN_WY32_FLAG_NONE             = 0u,
    GDN_WY32_FLAG_APPLY_GATED_NORM = 1u << 0,
    GDN_WY32_FLAG_OUT_FP16         = 1u << 1,
    GDN_WY32_FLAG_Z_IS_FP16        = 1u << 2,
};

// Push constants for gdn_prefill_wy32.comp
struct alignas(8) PcGdnPrefillWy32 {
    uint64_t q_addr;      // +0x00: [seq_len, 16, 128] FP32
    uint64_t k_addr;      // +0x08: [seq_len, 16, 128] FP32
    uint64_t v_addr;      // +0x10: [seq_len, 32, 128] FP32
    uint64_t g_addr;      // +0x18: [seq_len, 32] FP32 log-decay (<= 0)
    uint64_t beta_addr;   // +0x20: [seq_len, 32] FP32
    uint64_t z_addr;      // +0x28: [seq_len, 32, 128] FP32/FP16 (0 = skip gated norm)
    uint64_t norm_w_addr; // +0x30: [128] FP32 plain RMSNorm weight (NO +1.0!)
    uint64_t s_in_addr;   // +0x38: [32, 128, 128] FP32 ([H_v, d_v, d_k], matches decode!)
    uint64_t s_out_addr;  // +0x40: [32, 128, 128] FP32
    uint64_t o_out_addr;  // +0x48: [seq_len, 32, 128] FP32 or FP16
    uint32_t seq_len;     // +0x50: number of tokens in chunk
    float    norm_eps;    // +0x54: 1e-6f
    uint32_t flags;       // +0x58: Q4GdnWy32Flags
    uint32_t pad0;        // +0x5C
};
static_assert(sizeof(PcGdnPrefillWy32) == 96u, "PcGdnPrefillWy32 size mismatch");
static_assert(sizeof(PcGdnPrefillWy32) <= 128u, "PcGdnPrefillWy32 exceeds 128 B");
static_assert(alignof(PcGdnPrefillWy32) == 8u, "PcGdnPrefillWy32 align mismatch");
static_assert(offsetof(PcGdnPrefillWy32, s_in_addr) == 0x38u, "s_in_addr offset");
static_assert(offsetof(PcGdnPrefillWy32, seq_len) == 0x50u, "seq_len offset");

// Flags for PcHcPrefillOps
enum Q4HcPrefillFlags : uint32_t {
    HC_PREFILL_FLAG_NONE         = 0u,
    HC_PREFILL_FLAG_ADD_MIXER    = 1u << 0,
    HC_PREFILL_FLAG_NORM_AND_INJ = 1u << 1,
    HC_PREFILL_FLAG_COMBINE_WUP  = 1u << 2,
    HC_PREFILL_FLAG_OUT_FP16     = 1u << 3,
    HC_PREFILL_FLAG_MIXER_FP16   = 1u << 4,
    HC_PREFILL_FLAG_NORM_W_FP16  = 1u << 5,
};

// Push constants for hc_prefill_ops.comp
struct alignas(8) PcHcPrefillOps {
    uint64_t x_addr;            // +0x00: [seq_len, 4, 2048] FP32
    uint64_t h_norm_addr;       // +0x08: [seq_len, 4, 2048] FP32
    uint64_t norm_w_addr;       // +0x10: [8192] FP32 or FP16 (+1.0)
    uint64_t w_inj_or_wup_addr; // +0x18: [4, 8192] FP16 W_inj OR [seq_len, 4, 2048] FP32 w_up
    uint64_t mixer_out_addr;    // +0x20: [seq_len, 2048] FP32/FP16 sublayer output
    uint64_t inj_addr;          // +0x28: [seq_len, 4] FP32 (in for ADD_MIXER; out for NORM_AND_INJ if inj_out_addr==0)
    uint64_t mixed_out_addr;    // +0x30: [seq_len, 2048] FP32/FP16 (out for COMBINE_WUP)
    uint32_t seq_len;           // +0x38
    float    norm_eps;          // +0x3C
    uint32_t flags;             // +0x40: Q4HcPrefillFlags
    uint32_t pad0;              // +0x44
    uint64_t inj_out_addr;      // +0x48: [seq_len, 4] FP32 optional separate out for fused ADD_MIXER|NORM_AND_INJ
};
static_assert(sizeof(PcHcPrefillOps) == 80u, "PcHcPrefillOps size mismatch");
static_assert(sizeof(PcHcPrefillOps) <= 128u, "PcHcPrefillOps exceeds 128 B");
static_assert(alignof(PcHcPrefillOps) == 8u, "PcHcPrefillOps align mismatch");
static_assert(offsetof(PcHcPrefillOps, mixer_out_addr) == 0x20u, "mixer_out_addr offset");
static_assert(offsetof(PcHcPrefillOps, seq_len) == 0x38u, "seq_len offset");
static_assert(offsetof(PcHcPrefillOps, inj_out_addr) == 0x48u, "inj_out_addr offset");

// Flags for PcPlePrefillGateConv
enum Q4PlePrefillFlags : uint32_t {
    PLE_PREFILL_FLAG_NONE        = 0u,
    PLE_PREFILL_FLAG_NORM_W_FP16 = 1u << 0,
    PLE_PREFILL_FLAG_KV_IS_FP16  = 1u << 1,
};

// Push constants for ple_prefill_gate_conv.comp
struct alignas(8) PcPlePrefillGateConv {
    uint64_t x_addr;              // +0x00: [seq_len, 4, 2048] FP32 in/out (X += ple_out)
    uint64_t ple_key_addr;        // +0x08: [seq_len, 4, 2048] FP32/FP16
    uint64_t ple_val_addr;        // +0x10: [seq_len, 2048] FP32/FP16
    uint64_t norm_key_w_addr;     // +0x18: [8192] FP32/FP16 (+1.0)
    uint64_t norm_query_w_addr;   // +0x20: [8192] FP32/FP16 (+1.0)
    uint64_t norm_conv_w_addr;    // +0x28: [8192] FP32/FP16 (+1.0)
    uint64_t conv_w_addr;         // +0x30: [8192, 4] FP32 (K=4, dilation=3)
    uint64_t conv_state_in_addr;  // +0x38: [9, 8192] FP32 (read-only)
    uint64_t conv_state_out_addr; // +0x40: [9, 8192] FP32
    uint32_t seq_len;             // +0x48
    float    norm_eps;            // +0x4C
    uint32_t flags;               // +0x50: Q4PlePrefillFlags
    uint32_t pad0;                // +0x54
};
static_assert(sizeof(PcPlePrefillGateConv) == 88u, "PcPlePrefillGateConv size mismatch");
static_assert(sizeof(PcPlePrefillGateConv) <= 128u, "PcPlePrefillGateConv exceeds 128 B");
static_assert(alignof(PcPlePrefillGateConv) == 8u, "PcPlePrefillGateConv align mismatch");
static_assert(offsetof(PcPlePrefillGateConv, conv_state_in_addr) == 0x38u, "conv_state_in_addr offset");
static_assert(offsetof(PcPlePrefillGateConv, seq_len) == 0x48u, "seq_len offset");

// ============================================================================
// Phase 2A — Slice 2 QSA Prefill Push-Constant ABI (all alignas(8), <= 128 B)
// ============================================================================

enum Q4QsaPrefillRopeFlags : uint32_t {
    QSA_PREFILL_ROPE_FLAG_NONE             = 0u,
    QSA_PREFILL_ROPE_FLAG_Q_HEAD_MAJOR     = 1u << 0, // [16, B, 256] FP16 for prefill_fa2_hd256
    QSA_PREFILL_ROPE_FLAG_QKV_IS_FP16      = 1u << 1, // q/k/v/idx_qk inputs are FP16
    QSA_PREFILL_ROPE_FLAG_Q_GATE_INTERLEAVED = 1u << 2, // q_in has [B, 16, 512] (q[256], gate[256])
};

// Push constants for qsa_rope_kv_nvfp4_prefill.comp (120 B <= 128 B)
struct alignas(8) PcQsaRopeKvNvfp4Prefill {
    uint64_t q_in_addr;          // +0x00: [B, q_in_stride] FP32 (or FP16)
    uint64_t k_in_addr;          // +0x08: [B, 512] FP32 (or FP16)
    uint64_t v_in_addr;          // +0x10: [B, 512] FP32 (or FP16)
    uint64_t idx_qk_in_addr;     // +0x18: [B, 640] FP32 (or FP16): q_idx[512], k_idx[128]
    uint64_t norm_weights_addr;  // +0x20: [768] FP32: q_norm[256], k_norm[256], q_idx[128], k_idx[128]
    uint64_t q_rot_out_addr;     // +0x28: [B, 16, 256] or [16, B, 256] FP16
    uint64_t q_idx_rot_out_addr; // +0x30: [B, 4, 128] FP16
    uint64_t kv_page_bda_addr;   // +0x38: [num_kv_pages] uint64_t BDA of Q4QsaKvPage64
    uint64_t idx_page_bda_addr;  // +0x40: [num_idx_pages] uint64_t BDA of Q4QsaIdxPage512
    uint64_t idx_tail_in_addr;   // +0x48: [4, 128] FP32 (read-only)
    uint64_t idx_tail_out_addr;  // +0x50: [4, 128] FP32
    uint32_t pos_base;           // +0x58: global start position
    uint32_t seq_len;            // +0x5C: B tokens
    uint32_t q_in_stride;        // +0x60: 4096 (planar Q) or 8192 (interleaved Q+gate)
    uint32_t rotary_dim;         // +0x64: 64
    float    rope_theta;         // +0x68: 10000000.0f
    float    norm_eps;           // +0x6C: 1e-6f
    uint32_t flags;              // +0x70: Q4QsaPrefillRopeFlags
    uint32_t pad0;               // +0x74
};
static_assert(sizeof(PcQsaRopeKvNvfp4Prefill) == 120u, "PcQsaRopeKvNvfp4Prefill size mismatch");
static_assert(sizeof(PcQsaRopeKvNvfp4Prefill) <= 128u, "PcQsaRopeKvNvfp4Prefill exceeds 128 B");
static_assert(alignof(PcQsaRopeKvNvfp4Prefill) == 8u, "PcQsaRopeKvNvfp4Prefill align mismatch");
static_assert(offsetof(PcQsaRopeKvNvfp4Prefill, kv_page_bda_addr) == 0x38u, "kv_page_bda_addr offset");
static_assert(offsetof(PcQsaRopeKvNvfp4Prefill, pos_base) == 0x58u, "pos_base offset");
static_assert(offsetof(PcQsaRopeKvNvfp4Prefill, flags) == 0x70u, "flags offset");

// Push constants for qsa_indexer_prefill_score_hist.comp (64 B <= 128 B)
struct alignas(8) PcQsaIndexerPrefillScoreHist {
    uint64_t idx_page_bda_addr; // +0x00: [num_idx_pages] uint64_t BDA of Q4QsaIdxPage512
    uint64_t q_idx_rot_addr;    // +0x08: [B, 4, 128] FP16 (starts at token 0 of chunk)
    uint64_t scores_u32_addr;   // +0x10: [q_batch, score_stride] uint32_t
    uint64_t hist_global_addr;  // +0x18: [q_batch, 2048] uint32_t
    uint32_t pos_base;          // +0x20: global chunk start pos
    uint32_t q_sub_offset;      // +0x24: token offset within chunk
    uint32_t q_batch;           // +0x28: number of queries in this batch (<= 64)
    uint32_t num_blocks;        // +0x2C: max complete_groups = (pos_base + q_sub_offset + q_batch) >> 2
    uint32_t score_stride;      // +0x30: 4-aligned >= num_blocks
    uint32_t pad0;              // +0x34
};
static_assert(sizeof(PcQsaIndexerPrefillScoreHist) == 56u, "PcQsaIndexerPrefillScoreHist size mismatch");
static_assert(sizeof(PcQsaIndexerPrefillScoreHist) <= 128u, "PcQsaIndexerPrefillScoreHist exceeds 128 B");
static_assert(alignof(PcQsaIndexerPrefillScoreHist) == 8u, "PcQsaIndexerPrefillScoreHist align mismatch");
static_assert(offsetof(PcQsaIndexerPrefillScoreHist, pos_base) == 0x20u, "pos_base offset");

// Push constants for qsa_indexer_prefill_top512.comp (48 B <= 128 B)
struct alignas(8) PcQsaIndexerPrefillTop512 {
    uint64_t scores_u32_addr;   // +0x00: [q_batch, score_stride] uint32_t
    uint64_t hist_global_addr;  // +0x08: [q_batch, 2048] uint32_t (read & auto-cleared!)
    uint64_t out_blk_ids_addr;  // +0x10: [q_batch, 512] uint32_t ascending block IDs
    uint32_t pos_base;          // +0x18
    uint32_t q_sub_offset;      // +0x1C
    uint32_t q_batch;           // +0x20
    uint32_t num_blocks;        // +0x24
    uint32_t score_stride;      // +0x28
    uint32_t k_top;             // +0x2C: 512
};
static_assert(sizeof(PcQsaIndexerPrefillTop512) == 48u, "PcQsaIndexerPrefillTop512 size mismatch");
static_assert(sizeof(PcQsaIndexerPrefillTop512) <= 128u, "PcQsaIndexerPrefillTop512 exceeds 128 B");
static_assert(alignof(PcQsaIndexerPrefillTop512) == 8u, "PcQsaIndexerPrefillTop512 align mismatch");
static_assert(offsetof(PcQsaIndexerPrefillTop512, pos_base) == 0x18u, "pos_base offset");

enum Q4QsaSparsePrefillFlags : uint32_t {
    QSA_SPARSE_PREFILL_FLAG_NONE              = 0u,
    QSA_SPARSE_PREFILL_FLAG_APPLY_SIGMOID_GATE = 1u << 0,
    QSA_SPARSE_PREFILL_FLAG_GATE_IS_FP16      = 1u << 1,
    QSA_SPARSE_PREFILL_FLAG_OUT_FP16          = 1u << 2,
    QSA_SPARSE_PREFILL_FLAG_GATE_INTERLEAVED  = 1u << 3, // gate at t*8192 + h*512 + 256
};

// Push constants for qsa_sparse_prefill_nvfp4.comp (64 B <= 128 B)
struct alignas(8) PcQsaSparsePrefillNvfp4 {
    uint64_t q_rot_addr;       // +0x00: [B, 16, 256] FP16
    uint64_t gate_addr;        // +0x08: optional [B, gate_stride] FP32/FP16 (0 = skip)
    uint64_t kv_page_bda_addr; // +0x10: [num_kv_pages] uint64_t BDA of Q4QsaKvPage64
    uint64_t sel_blk_addr;     // +0x18: [q_sub_len, 512] uint32_t ascending
    uint64_t o_out_addr;       // +0x20: [B, 16, 256] FP32 or FP16
    uint32_t pos_base;         // +0x28: global chunk start pos
    uint32_t q_sub_offset;     // +0x2C: sub-batch token offset within chunk
    uint32_t q_sub_len;        // +0x30: number of queries in this submit (e.g. 128 or 256)
    uint32_t gate_stride;      // +0x34: 4096 (planar) or 8192 (interleaved Q+gate)
    float    inv_sqrt_d;       // +0x38: 0.0625f
    uint32_t flags;            // +0x3C: Q4QsaSparsePrefillFlags
};
static_assert(sizeof(PcQsaSparsePrefillNvfp4) == 64u, "PcQsaSparsePrefillNvfp4 size mismatch");
static_assert(sizeof(PcQsaSparsePrefillNvfp4) <= 128u, "PcQsaSparsePrefillNvfp4 exceeds 128 B");
static_assert(alignof(PcQsaSparsePrefillNvfp4) == 8u, "PcQsaSparsePrefillNvfp4 align mismatch");
static_assert(offsetof(PcQsaSparsePrefillNvfp4, pos_base) == 0x28u, "pos_base offset");

enum Q4QsaGateApplyFlags : uint32_t {
    QSA_GATE_APPLY_FLAG_NONE             = 0u,
    QSA_GATE_APPLY_FLAG_O_IN_HEAD_MAJOR  = 1u << 0, // [16, seq_len, 256] FP16 from prefill_fa2_hd256
    QSA_GATE_APPLY_FLAG_O_IN_FP32        = 1u << 1, // o_in is FP32 (default FP16)
    QSA_GATE_APPLY_FLAG_GATE_IS_FP16     = 1u << 2,
    QSA_GATE_APPLY_FLAG_OUT_FP16         = 1u << 3,
    QSA_GATE_APPLY_FLAG_GATE_INTERLEAVED = 1u << 4, // gate at t*8192 + h*512 + 256
};

// Push constants for qsa_gate_apply_prefill.comp (40 B <= 128 B)
struct alignas(8) PcQsaGateApplyPrefill {
    uint64_t o_in_addr;    // +0x00: [16, seq_len, 256] or [seq_len, 16, 256] FP16/FP32
    uint64_t gate_addr;    // +0x08: [seq_len, gate_stride] FP32/FP16
    uint64_t o_out_addr;   // +0x10: [seq_len, 16, 256] FP32 or FP16
    uint32_t seq_len;      // +0x18: total chunk seq_len (used for head-major stride)
    uint32_t q_sub_offset; // +0x1C: starting token offset
    uint32_t gate_stride;  // +0x20: 4096 or 8192
    uint32_t flags;        // +0x24: Q4QsaGateApplyFlags
};
static_assert(sizeof(PcQsaGateApplyPrefill) == 40u, "PcQsaGateApplyPrefill size mismatch");
static_assert(sizeof(PcQsaGateApplyPrefill) <= 128u, "PcQsaGateApplyPrefill exceeds 128 B");
static_assert(alignof(PcQsaGateApplyPrefill) == 8u, "PcQsaGateApplyPrefill align mismatch");
static_assert(offsetof(PcQsaGateApplyPrefill, seq_len) == 0x18u, "seq_len offset");

// ============================================================================
// Phase 2A — Slice 3 Prefill Utility Push-Constant ABI (all alignas(8), <= 128 B)
// ============================================================================

enum Q4PrefillFp16GemmFlags : uint32_t {
    PREFILL_FP16_GEMM_FLAG_NONE        = 0u,
    PREFILL_FP16_GEMM_FLAG_X_IS_FP32   = 1u << 0,
    PREFILL_FP16_GEMM_FLAG_W_IS_FP32   = 1u << 1, // e.g., W_shared_gate [1, 2048] FP32
    PREFILL_FP16_GEMM_FLAG_OUT_IS_FP16 = 1u << 2,
};

// Push constants for prefill_fp16_gemm.comp (40 B <= 128 B)
struct alignas(8) PcPrefillFp16Gemm {
    uint64_t x_addr; // +0x00: [M, K] FP16 (default) or FP32 (X_IS_FP32)
    uint64_t w_addr; // +0x08: [N, K] FP16 (default) or FP32 (W_IS_FP32)
    uint64_t y_addr; // +0x10: [M, N] FP32 (default) or FP16 (OUT_IS_FP16)
    uint32_t m_dim;  // +0x18: M >= 1
    uint32_t n_dim;  // +0x1C: N >= 1 (e.g., 256 router, 32 gdn_a/b, 1 shared_gate)
    uint32_t k_dim;  // +0x20: K (multiple of 16, e.g. 2048)
    uint32_t flags;  // +0x24: Q4PrefillFp16GemmFlags
};
static_assert(sizeof(PcPrefillFp16Gemm) == 40u, "PcPrefillFp16Gemm size mismatch");
static_assert(sizeof(PcPrefillFp16Gemm) <= 128u, "PcPrefillFp16Gemm exceeds 128 B");
static_assert(alignof(PcPrefillFp16Gemm) == 8u, "PcPrefillFp16Gemm align mismatch");
static_assert(offsetof(PcPrefillFp16Gemm, m_dim) == 0x18u, "PcPrefillFp16Gemm m_dim offset");

enum Q4PrefillMoeAuxOp : uint32_t {
    PREFILL_MOE_AUX_GATHER_X          = 0u, // dst[r, d] = src_a[indices[r], d] (FP16 out)
    PREFILL_MOE_AUX_SWIGLU_FUSE       = 1u, // dst[r, i] = f16(silu(src_a[r, i]) * src_b[r, i])
    PREFILL_MOE_AUX_SCATTER_ADD       = 2u, // dst[indices[r], d] += weights[r] * src_a[r, d] (0 atomics!)
    PREFILL_MOE_AUX_INIT_X_FROM_EMBED = 3u, // dst[r, s=0..3, d] = f32(src_a[r, d])
    PREFILL_MOE_AUX_SHARED_GATE_SCALE = 4u, // dst[r, d] = sigmoid(weights[r]) * src_a[r, d]
};

enum Q4PrefillMoeAuxFlags : uint32_t {
    PREFILL_MOE_AUX_FLAG_NONE        = 0u,
    PREFILL_MOE_AUX_FLAG_SRC_IS_FP16 = 1u << 0,
    PREFILL_MOE_AUX_FLAG_ACCUM_ADD   = 1u << 1,
};

// Push constants for prefill_moe_aux.comp (56 B <= 128 B)
struct alignas(8) PcPrefillMoeAux {
    uint64_t src_a_addr;   // +0x00
    uint64_t src_b_addr;   // +0x08 (used by SWIGLU_FUSE)
    uint64_t dst_addr;     // +0x10
    uint64_t indices_addr; // +0x18: uint32_t[rows] (GATHER_X / SCATTER_ADD)
    uint64_t weights_addr; // +0x20: float[rows] (SCATTER_ADD / SHARED_GATE_SCALE)
    uint32_t rows;         // +0x28: M_e or B
    uint32_t dim;          // +0x2C: 2048 or 512
    uint32_t op_mode;      // +0x30: Q4PrefillMoeAuxOp
    uint32_t flags;        // +0x34: Q4PrefillMoeAuxFlags
};
static_assert(sizeof(PcPrefillMoeAux) == 56u, "PcPrefillMoeAux size mismatch");
static_assert(sizeof(PcPrefillMoeAux) <= 128u, "PcPrefillMoeAux exceeds 128 B");
static_assert(alignof(PcPrefillMoeAux) == 8u, "PcPrefillMoeAux align mismatch");
static_assert(offsetof(PcPrefillMoeAux, rows) == 0x28u, "PcPrefillMoeAux rows offset");

} // namespace qwen4
