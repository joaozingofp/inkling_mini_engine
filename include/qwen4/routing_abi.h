#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// GPU TokenRuntimeState, RoutingPlan & IndirectDispatchBlock ABI
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.7 (3)
// ============================================================================

inline constexpr uint32_t kRoutingMaxVramExperts  = 32u; // up to 4 * top_k(8) unique VRAM experts
inline constexpr uint32_t kRoutingSharedSlotIndex = 32u; // folded Shared Expert slot (saves -80 dispatches/step)
inline constexpr uint32_t kRoutingTotalSlots      = 33u; // 32 routed + 1 folded shared expert
inline constexpr uint32_t kIndirectCmdCount       = 16u;

enum Q4RoutingSlotFlags : uint32_t {
    ROUTING_SLOT_IS_SHARED_EXPERT = 1u << 0,
    ROUTING_SLOT_IS_MTP_EXPERT    = 1u << 1,
};

// 128 B GPU-side step state populated once per step by decode_indirect_setup_q4.comp
struct alignas(64) Q4TokenRuntimeState {
    uint32_t seq_len;              // +0x00
    uint32_t pos_base;             // +0x04
    uint32_t initial_m;            // +0x08: 1..4
    uint32_t token_seq;            // +0x0C
    uint32_t engram_target_seq;    // +0x10
    uint32_t gdn_state_buf_idx;    // +0x14: 0 or 1
    uint32_t mtp_commit_count;     // +0x18: 1..initial_m
    uint32_t resskip_enabled;      // +0x1C
    float    resskip_thresh;       // +0x20
    uint32_t vocab_size;           // +0x24: 248320
    uint32_t debug_flags;          // +0x28
    uint32_t qsa_sink_blocks;      // +0x2C
    uint32_t qsa_local_blocks;     // +0x30
    uint32_t qsa_num_blocks;       // +0x34: ceil((pos_base + initial_m) / 4)
    uint32_t qsa_num_pages;        // +0x38: ceil((pos_base + initial_m) / 64)
    uint32_t qsa_active_kv_tokens; // +0x3C: pos_base + initial_m
    uint32_t reserved[16];         // +0x40..+0x7F
};

static_assert(sizeof(Q4TokenRuntimeState) == 128u);
static_assert(alignof(Q4TokenRuntimeState) == 64u);

// 32 B per-expert dispatch descriptor (routed VRAM expert or folded shared expert)
struct alignas(16) Q4RoutedExpertSlot {
    uint32_t expert_id;      // +0x00: 0..255 (or 0xFFFFFFFF for folded shared expert)
    uint32_t vram_slot_idx;  // +0x04: 0..4094 (or shared expert BDA index)
    uint32_t active_mask;    // +0x08: bit m in [0..3] indicates token m routes to this expert
    uint32_t flags;          // +0x0C: Q4RoutingSlotFlags
    float    weight[4];      // +0x10..+0x1F: router weight[m] (or sigmoid(gate[m]) for shared expert)
};

static_assert(sizeof(Q4RoutedExpertSlot) == 32u);
static_assert(alignof(Q4RoutedExpertSlot) == 16u);

// 1,216 B per-layer routing plan written by router_top8_ert_dispatch_q4.comp
struct alignas(64) Q4RoutingPlan {
    // Header (+0x000..+0x03F: 64 B)
    uint32_t layer_id;         // +0x000
    uint32_t active_m;         // +0x004: 1..4
    uint32_t num_vram_experts; // +0x008: 0..32 unique routed VRAM experts
    uint32_t num_cpu_misses;   // +0x00C: 0..32 routed CPU misses
    uint32_t total_dispatched; // +0x010: num_vram_experts + 1 (includes folded shared expert)
    uint32_t shared_slot_idx;  // +0x014: kRoutingSharedSlotIndex (32) or num_vram_experts
    uint32_t flags;            // +0x018
    uint32_t pad0[9];          // +0x01C..+0x03F

    // Slots (+0x040..+0x45F: 33 * 32 B = 1,056 B)
    Q4RoutedExpertSlot slots[kRoutingTotalSlots];

    // Per-token stats & tail (+0x460..+0x4BF: 96 B)
    uint32_t vram_hit_count[4];      // +0x460
    uint32_t cpu_miss_count[4];      // +0x470
    uint8_t  token_slot_order[4][8]; // +0x480..+0x49F (32 B): canonical k=0..7 VRAM slot index (0xFF = none/CPU)
    uint8_t  token_slot_count[4];    // +0x4A0..+0x4A3 (4 B):  valid entries in token_slot_order[m] (0..8)
    uint32_t pad1[7];                // +0x4A4..+0x4BF (28 B)
};

static_assert(sizeof(Q4RoutingPlan) == 1216u);
static_assert(alignof(Q4RoutingPlan) == 64u);
static_assert(offsetof(Q4RoutingPlan, slots) == 0x040u);
static_assert(offsetof(Q4RoutingPlan, vram_hit_count) == 0x460u);
static_assert(offsetof(Q4RoutingPlan, token_slot_order) == 0x480u);
static_assert(offsetof(Q4RoutingPlan, token_slot_count) == 0x4A0u);
static_assert(offsetof(Q4RoutingPlan, pad1) == 0x4A4u);

// 16 B VkDispatchIndirectCommand (padded to 16 B for coalesced BDA loads)
struct alignas(16) Q4IndirectDispatchCmd {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t pad;
};

static_assert(sizeof(Q4IndirectDispatchCmd) == 16u);

// 256 B Indirect Dispatch Block populated by decode_indirect_setup_q4 & router_top8_ert_dispatch_q4
struct alignas(64) Q4IndirectDispatchBlock {
    Q4IndirectDispatchCmd cmds[kIndirectCmdCount];
};

static_assert(sizeof(Q4IndirectDispatchBlock) == 256u);
static_assert(alignof(Q4IndirectDispatchBlock) == 64u);

} // namespace qwen4
