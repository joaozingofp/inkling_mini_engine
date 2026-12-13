#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// 2 MiB M_REBAR Mailbox ABI (MemType[10] -> [8] -> [9], AMD Device-Coherent)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §1.7 (2) & DEAD_ENDS.md #56, #58, #59
// ============================================================================

inline constexpr uint32_t kRebarMailboxBytes       = 2u * 1024u * 1024u; // 2,097,152 B exact
inline constexpr uint32_t kRebarMaxM               = 4u;                 // initial_m in {1, 2, 3, 4}
inline constexpr uint32_t kRebarMaxMisses          = 32u;                // 4 * top_k(8)
inline constexpr uint32_t kRebarLayerLogEntries    = 44u;                // 40 main + 1 MTP + 3 headroom
inline constexpr uint32_t kRebarTopKLogits         = 64u;
inline constexpr uint32_t kRebarClockMhz           = 100u;               // clockRealtimeEXT() 100 MHz (10 ns/tick)
inline constexpr uint64_t kRebarTicksPerUs         = 100ULL;
inline constexpr uint64_t kRebarDefaultWatchdogUs  = 5000ULL;            // 5.0 ms default watchdog
inline constexpr uint64_t kRebarDefaultWatchdogTicks = kRebarDefaultWatchdogUs * kRebarTicksPerUs;

// Watchdog trip codes (Q4RebarControl.watchdog_tripped)
enum Q4RebarWatchdogState : uint32_t {
    REBAR_WD_OK             = 0u,
    REBAR_WD_MOE_TIMEOUT    = 1u,
    REBAR_WD_ENGRAM_TIMEOUT = 2u,
};

// 256 B (4 x 64 B cachelines) — strictly monotonic doorbells across session
struct alignas(64) Q4RebarControl {
    // CL0 (+0x00..+0x3F): GPU -> CPU MoE doorbell
    uint32_t gpu_req_seq;           // +0x00: strictly monotonic, NEVER reset per token
    uint32_t layer_id;              // +0x04
    uint32_t token_seq;             // +0x08
    uint32_t num_misses;            // +0x0C: 0..32
    uint32_t active_m;              // +0x10: 1..4
    uint32_t gpu_flags;             // +0x14
    uint64_t gpu_req_clock_ticks;   // +0x18: Wave-0 Lane-0 clockRealtimeEXT()
    uint32_t cl0_pad[8];            // +0x20..+0x3F

    // CL1 (+0x40..+0x7F): CPU -> GPU MoE completion
    uint32_t cpu_done_flag;         // +0x40: strictly monotonic, matches gpu_req_seq
    uint32_t cpu_status;            // +0x44: 0 = OK
    uint32_t cpu_experts_done;      // +0x48
    uint32_t cpu_flags;             // +0x4C
    uint64_t cpu_exec_ns;           // +0x50
    uint32_t cl1_pad[10];           // +0x58..+0x7F

    // CL2 (+0x80..+0xBF): Isolated CPU -> GPU Engram completion
    uint32_t engram_done_seq;       // +0x80: strictly monotonic, matches host_in.engram_target_seq
    uint32_t engram_unique_pages;   // +0x84: <= 16 (M=1), <= 48 (M=3), <= 64 (M=4)
    uint32_t engram_cache_hits;     // +0x88
    uint32_t engram_status;         // +0x8C: 0 = OK
    uint64_t engram_io_ns;          // +0x90
    uint32_t cl2_pad[10];           // +0x98..+0xBF

    // CL3 (+0xC0..+0xFF): clockRealtimeEXT() watchdogs + initial_m in {1,2,3,4}
    uint64_t watchdog_timeout_ticks; // +0xC0: 100 MHz ticks (10 ns/tick)
    uint64_t watchdog_start_ticks;   // +0xC8: captured by Wave-0 Lane-0
    uint64_t watchdog_last_ticks;    // +0xD0: captured on exit/trip
    uint32_t watchdog_tripped;       // +0xD8: Q4RebarWatchdogState
    uint32_t initial_m;              // +0xDC: 1..4
    uint32_t clock_mhz;              // +0xE0: 100
    uint32_t session_flags;          // +0xE4
    uint64_t gpu_moe_spin_ticks;     // +0xE8: accumulated 100 MHz clockRealtimeEXT() ticks in rebar_poll_cpu_moe
    uint32_t cl3_pad[4];             // +0xF0..+0xFF
};

static_assert(sizeof(Q4RebarControl) == 256u);
static_assert(alignof(Q4RebarControl) == 64u);
static_assert(offsetof(Q4RebarControl, gpu_req_seq) == 0x00u);
static_assert(offsetof(Q4RebarControl, cpu_done_flag) == 0x40u);
static_assert(offsetof(Q4RebarControl, engram_done_seq) == 0x80u);
static_assert(offsetof(Q4RebarControl, watchdog_timeout_ticks) == 0xC0u);
static_assert(offsetof(Q4RebarControl, watchdog_tripped) == 0xD8u);
static_assert(offsetof(Q4RebarControl, initial_m) == 0xDCu);
static_assert(offsetof(Q4RebarControl, gpu_moe_spin_ticks) == 0xE8u);

// 16 B CPU miss descriptor written by router_top8_ert_dispatch_q4.comp
struct alignas(16) Q4RebarMissDesc {
    uint32_t packed_meta;      // +0x00: [7:0] expert_id, [15:8] layer_id, [19:16] token_m, [23:20] topk_slot, [31:24] flags
    float    router_weight;    // +0x04
    uint32_t ert_tier;         // +0x08: Q4ExpertTier
    uint32_t ram_slot_and_fmt; // +0x0C: [13:0] ram_slot_idx, [14] format_id {0=4.5, 1=3.5}, [31:15] reserved
};

static_assert(sizeof(Q4RebarMissDesc) == 16u);
static_assert(alignof(Q4RebarMissDesc) == 16u);

constexpr uint32_t rebar_pack_miss_meta(uint8_t expert_id,
                                        uint8_t layer_id,
                                        uint8_t token_m,
                                        uint8_t topk_slot,
                                        uint8_t flags = 0u) noexcept {
    return static_cast<uint32_t>(expert_id) |
           (static_cast<uint32_t>(layer_id) << 8u) |
           ((static_cast<uint32_t>(token_m) & 0xFu) << 16u) |
           ((static_cast<uint32_t>(topk_slot) & 0xFu) << 20u) |
           (static_cast<uint32_t>(flags) << 24u);
}

constexpr uint32_t rebar_pack_ram_slot_and_fmt(uint32_t ram_slot_idx, uint8_t format_id) noexcept {
    return (ram_slot_idx & 0x3FFFu) | ((static_cast<uint32_t>(format_id) & 1u) << 14u);
}

constexpr uint32_t rebar_miss_ram_slot(uint32_t ram_slot_and_fmt) noexcept {
    return ram_slot_and_fmt & 0x3FFFu;
}

constexpr uint8_t rebar_miss_format_id(uint32_t ram_slot_and_fmt) noexcept {
    return static_cast<uint8_t>((ram_slot_and_fmt >> 14u) & 1u);
}

// 64 B per-layer telemetry log entry (44 * 64 B = 2,816 B = 0xB00)
struct alignas(64) Q4RebarLayerLog {
    uint32_t layer_id;         // +0x00
    uint32_t vram_hits;        // +0x04
    uint32_t cpu_misses;       // +0x08
    uint32_t resskip_skipped;  // +0x0C
    uint64_t gpu_start_ticks;  // +0x10
    uint64_t gpu_end_ticks;    // +0x18
    uint64_t cpu_wait_ticks;   // +0x20
    uint32_t qsa_selected_blks;// +0x28
    uint32_t flags;            // +0x2C
    uint32_t reserved[4];      // +0x30..+0x3F
};

static_assert(sizeof(Q4RebarLayerLog) == 64u);
static_assert(alignof(Q4RebarLayerLog) == 64u);

// 64 B per-step host input written by Core 0 before GPU kick
struct alignas(64) Q4HostTokenInput {
    uint32_t seq_len;           // +0x00
    uint32_t pos_base;          // +0x04
    uint32_t initial_m;         // +0x08: 1..4
    uint32_t token_seq;         // +0x0C
    uint32_t engram_target_seq; // +0x10
    uint32_t gdn_state_buf_idx; // +0x14: 0 or 1 (ping-pong)
    uint32_t mtp_commit_count;  // +0x18: 1..initial_m
    uint32_t resskip_enabled;   // +0x1C: 0 or 1
    float    resskip_thresh;    // +0x20
    uint32_t vocab_size;        // +0x24: 248320
    uint32_t debug_flags;       // +0x28
    uint32_t qsa_sink_blocks;   // +0x2C
    uint32_t qsa_local_blocks;  // +0x30
    uint32_t base_moe_req_seq;  // +0x34: M1E Slice 2 monotonic base MoE req_seq for static CB replay
    uint32_t pad[2];            // +0x38..+0x3F
};

static_assert(sizeof(Q4HostTokenInput) == 64u);
static_assert(alignof(Q4HostTokenInput) == 64u);
static_assert(offsetof(Q4HostTokenInput, initial_m) == 0x08u);
static_assert(offsetof(Q4HostTokenInput, engram_target_seq) == 0x10u);
static_assert(offsetof(Q4HostTokenInput, vocab_size) == 0x24u);
static_assert(offsetof(Q4HostTokenInput, base_moe_req_seq) == 0x34u);

// 576 B LM head output per token in M=1..4 (4 * 576 = 2,304 B)
struct alignas(64) Q4LmHeadOut {
    uint32_t argmax_id;                     // +0x000
    float    argmax_val;                    // +0x004
    uint32_t top64_ids[kRebarTopKLogits];   // +0x008..+0x107
    float    top64_logits[kRebarTopKLogits];// +0x108..+0x207
    uint32_t pad[14];                       // +0x208..+0x23F
};

static_assert(sizeof(Q4LmHeadOut) == 576u);
static_assert(alignof(Q4LmHeadOut) == 64u);
static_assert(offsetof(Q4LmHeadOut, top64_ids) == 0x008u);
static_assert(offsetof(Q4LmHeadOut, top64_logits) == 0x108u);

// 32 B per-(layer, m) routing trace record written by router_top8_ert_dispatch_q4.comp
struct alignas(4) Q4RebarRouteTrace {
    uint8_t  expert_id[8];      // +0x00: Top-8 routed expert IDs (0..255)
    uint16_t weight_fp16[8];    // +0x08: Top-8 normalized FP16 router weights
    float    router_entropy;    // +0x18: Full-256 softmax entropy -sum(p ln p)
    uint32_t valid_flags;       // +0x1C: 1 = written by GPU router
};

static_assert(sizeof(Q4RebarRouteTrace) == 32u);

// Exact 2 MiB (2,097,152 B) M_REBAR Mailbox Layout (IMPLEMENTATION_PLAN_QWEN4.md §1.7 (2))
struct alignas(64) Q4RebarMailbox {
    Q4RebarControl    ctrl;                                             // +0x00000 (256 B)
    Q4RebarMissDesc   misses[kRebarMaxMisses];                          // +0x00100 (512 B)
    uint8_t           pad_hdr[256];                                     // +0x00300 (256 B)
    float             gpu_to_cpu_x[kRebarMaxM][kHiddenDim];             // +0x00400 (32 KiB)
    float             cpu_summed_partial[kRebarMaxM][kHiddenDim];       // +0x08400 (32 KiB)
    float             engram_l1_rows[kRebarMaxM][16u][128u];            // +0x10400 (32 KiB FP32)
    float             cpu_expert_partials[kRebarMaxMisses][kHiddenDim]; // +0x18400 (256 KiB)
    Q4RebarLayerLog   layer_log[kRebarLayerLogEntries];                 // +0x58400 (2,816 B)
    Q4HostTokenInput  host_in;                                          // +0x58F00 (64 B)
    uint16_t          host_embed_in[kRebarMaxM][kHiddenDim];            // +0x58F40 (16 KiB FP16)
    Q4LmHeadOut       lm_out[kRebarMaxM];                               // +0x5CF40 (2,304 B)
    Q4RebarRouteTrace route_trace[kNumLayers][kRebarMaxM];              // +0x5D840 (5,120 B)
    uint8_t           reserved[1708992];                                // +0x5EC40..+0x1FFFFF
};

static_assert(sizeof(Q4RebarMailbox) == kRebarMailboxBytes);
static_assert(alignof(Q4RebarMailbox) == 64u);
static_assert(offsetof(Q4RebarMailbox, ctrl) == 0x00000u);
static_assert(offsetof(Q4RebarMailbox, misses) == 0x00100u);
static_assert(offsetof(Q4RebarMailbox, pad_hdr) == 0x00300u);
static_assert(offsetof(Q4RebarMailbox, gpu_to_cpu_x) == 0x00400u);
static_assert(offsetof(Q4RebarMailbox, cpu_summed_partial) == 0x08400u);
static_assert(offsetof(Q4RebarMailbox, engram_l1_rows) == 0x10400u);
static_assert(offsetof(Q4RebarMailbox, cpu_expert_partials) == 0x18400u);
static_assert(offsetof(Q4RebarMailbox, layer_log) == 0x58400u);
static_assert(offsetof(Q4RebarMailbox, host_in) == 0x58F00u);
static_assert(offsetof(Q4RebarMailbox, host_embed_in) == 0x58F40u);
static_assert(offsetof(Q4RebarMailbox, lm_out) == 0x5CF40u);
static_assert(offsetof(Q4RebarMailbox, route_trace) == 0x5D840u);
static_assert(offsetof(Q4RebarMailbox, reserved) == 0x5EC40u);

} // namespace qwen4
