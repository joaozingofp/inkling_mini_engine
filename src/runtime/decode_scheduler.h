#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/kv_page_abi.h"
#include "qwen4/oracle_abi.h"
#include "qwen4/rebar_abi.h"
#include "cpu/worker_pool.h"
#include "gpu/pipelines/decode_graph_pipelines.h"
#include "gpu/pipelines/single_layer_pipelines.h"
#include "io/engram_io.h"
#include "io/kvc_io.h"
#include "io/q4k_reader.h"
#include "io/uring_pool.h"
#include "runtime/ert_table.h"
#include "runtime/preflight.h"
#include "runtime/promo_prefetch.h"
#include "runtime/rebar_mailbox.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"
#include "runtime/vram_arena.h"

namespace qwen4::runtime {

// ============================================================================
// Milestone 1D Full 40-Layer Decode Scheduler (Headless 32k/264k & Wayland 32k)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §6.1–§6.3
//
// - Headless 32k/264k: 1 submit/step (601 dispatches), 0 disk experts,
//   140.25 MiB 8-way AVX2 CLOCK Engram row cache, 0 L0/L1 CPU misses (HQ-3).
// - Wayland 32k: 4 x 10-layer block submits (<= 12.0 ms/block), 35.06 MiB
//   CLOCK cache, HQ-2-strict submit-boundary native slab_4p5 promos (paused
//   during B0 Engram window), opt-in ResSkip (#32).
// - Core-0 deadlock-free dual-event loop: ring_engram + M_REBAR 5c AVX2 MoE
//   interleaved with vkGetFenceStatus == VK_NOT_READY + trailing drain check.
// ============================================================================

struct DecodeSchedulerInitParams {
    std::string    q4k_path;
    std::string    engram_path;          // Optional if engram_enabled == false
    std::string    shader_dir;           // Empty => QWEN4_SHADER_DIR
    std::string    isa_dump_dir;         // Optional ACO ISA dump dir
    Q4DecodeConfig config{};
    bool           allow_cow_dev          = false;
    bool           load_engram            = true;
    bool           force_uniform_4p5_cpu  = false; // HQ-3 KLD ref: eval non-VRAM interior experts via slab_4p5 bounce
    uint32_t       max_vram_slots_override = 0u;   // 0 = auto from VRAM arena budget
};

struct GpuDpmStatus {
    std::string drm_device_path;
    std::string perf_level;
    std::string sclk_active;
    std::string mclk_active;
};

struct DecodeStepOutput {
    uint32_t    active_m            = 1u;
    uint32_t    pos_base            = 0u;
    uint32_t    dispatches_recorded = 0u;
    double      step_ms             = 0.0;
    double      max_block_ms        = 0.0;
    Q4LmHeadOut lm_out[kRebarMaxM]{};
    io::EngramFetchStats engram_stats{};
};

class DecodeScheduler {
public:
    DecodeScheduler() noexcept = default;
    ~DecodeScheduler();

    DecodeScheduler(const DecodeScheduler&) = delete;
    DecodeScheduler& operator=(const DecodeScheduler&) = delete;

    Q4Status init(const DecodeSchedulerInitParams& params, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    const Q4DecodeConfig& config() const noexcept { return cfg_; }
    const Q4DecodeTelemetry& telemetry() const noexcept { return telemetry_; }
    const PreflightReport& preflight() const noexcept { return preflight_; }

    const VkContext& vk() const noexcept { return vk_; }
    const SingleLayerPipelines& pipelines_1c() const noexcept { return pipelines_1c_; }
    const DecodeGraphPipelines& pipelines_1d() const noexcept { return pipelines_1d_; }
    const io::Q4kReader& q4k_reader() const noexcept { return q4k_; }
    const io::EngramReader& engram_reader() const noexcept { return engram_; }
    const VramArena& vram_arena() const noexcept { return arena_; }
    const ErtTable& ert_table() const noexcept { return ert_; }
    ErtTable& ert_table_mut() noexcept { return ert_; }
    RebarMailbox& rebar_mailbox() noexcept { return rebar_; }
    PromoPrefetchController& promo_controller() noexcept { return promo_; }
    const Q4ModelWeightBdas& weight_bdas() const noexcept { return weights_; }
    const Q4DecodeRuntimeBdas& runtime_bdas() const noexcept { return rt_bdas_; }

    uint32_t seq_len() const noexcept { return seq_len_; }
    uint32_t gdn_state_buf_idx() const noexcept { return gdn_state_buf_idx_; }
    const std::vector<uint32_t>& token_history() const noexcept { return token_history_; }
    void flip_state_buf_idx() noexcept { gdn_state_buf_idx_ ^= 1u; }
    void set_seq_len(uint32_t new_len) noexcept {
        seq_len_ = new_len;
        if (token_history_.size() > new_len) {
            token_history_.resize(new_len);
        }
    }

    // Resets KV/GDN/PLE/QSA-tail states & sequence position to 0 (0 dynamic vkAllocateMemory).
    Q4Status reset_sequence(std::string* err = nullptr);

    // Executes one 40-layer decode/verify step for `active_m` tokens (1..4) at current `seq_len_`.
    // Note: if `auto_commit_state == true` (M=1 default), flips `gdn_state_buf_idx_ ^= 1` and
    // advances `seq_len_ += active_m`; for MTP verify, pass `auto_commit_state = false` so
    // MtpOrchestrator can decide between 0-us flip (a == M) or 0-ULP rollback (a < M).
    Q4Status step_decode(const uint32_t* token_ids,
                         uint32_t active_m,
                         DecodeStepOutput* out,
                         bool auto_commit_state = true,
                         std::string* err = nullptr);

    // Executes one 1-layer QSA MTP draft step (layer 40) from `draft_token_id` + hidden state.
    // `draft_step_idx == 0` reads `anchor_slot` (a-1) from main X_40/h_final; `draft_step_idx >= 1`
    // chains from the previous MTP draft hidden state.
    Q4Status run_mtp_draft_step(uint32_t draft_token_id,
                                uint32_t draft_pos,
                                Q4LmHeadOut* out_lm,
                                std::string* err = nullptr,
                                uint32_t draft_step_idx = 0u,
                                uint32_t anchor_slot = 0u);

    // Live sysfs GPU DPM clock/power-level query (pp_dpm_sclk, pp_dpm_mclk, power_dpm_force_performance_level).
    static GpuDpmStatus query_gpu_dpm_status(const std::string& drm_card_path = "/sys/class/drm/card1/device");
    // Process-local VmSwap in KiB parsed from /proc/self/status.
    static uint64_t query_process_vm_swap_kib() noexcept;

    // Executes 0-ULP GDN S-state + 42-WG Conv/PLE/11L-QSA-tail rollback commit (cur -> cur^1) for
    // `commit_count` in {1, 2, 3} accepted tokens starting at `pos_base`, then flips `cur ^= 1`.
    Q4Status run_gdn_rollback(uint32_t commit_count,
                              uint32_t pos_base,
                              std::string* err = nullptr);

    // Reads back full [M, vocab_size] FP32 logits from the most recent step_decode().
    Q4Status read_last_logits(uint32_t m_idx, std::vector<float>* out_logits, std::string* err = nullptr) const;

    // Reads back committed GDN S_state (60 MiB), GDN conv1d (3.75 MiB), PLE conv1d (288 KiB),
    // or 11L QSA tail (24 KiB) for 0-ULP rollback & .kvc v2 memcmp parity verification.
    Q4Status read_committed_gdn_state(std::vector<uint8_t>* out_bytes, std::string* err = nullptr) const;
    Q4Status read_committed_gdn_conv(std::vector<uint8_t>* out_bytes, std::string* err = nullptr) const;
    Q4Status read_committed_ple_conv(std::vector<uint8_t>* out_bytes, std::string* err = nullptr) const;
    Q4Status read_committed_qsa_tail(std::vector<uint8_t>* out_bytes, std::string* err = nullptr) const;

    // Benchmarks standalone lm_head_q8_gemv_q4 on GPU via VK_QUERY_TYPE_TIMESTAMP (GB/s gate >= 200 GB/s).
    Q4Status benchmark_lm_head_gbps(uint32_t warmup_iters,
                                    uint32_t timed_iters,
                                    double* out_gb_s,
                                    double* out_avg_us = nullptr,
                                    std::string* err = nullptr);

    // .kvc v2 Cartridge Save / Restore (all 7 sections, A/B CRC32C, O_DIRECT READ_FIXED).
    Q4Status save_kvc_v2(const std::string& path,
                         io::KvcIoStats* out_stats = nullptr,
                         std::string* err = nullptr);
    Q4Status load_kvc_v2(const std::string& path,
                         io::KvcIoStats* out_stats = nullptr,
                         std::string* err = nullptr);

    // Exports recorded routing decisions to a valid .q4rtr v1 trace file (when record_routing_trace=true).
    Q4Status export_q4rtr_trace(const std::string& path, std::string* err = nullptr) const;

    // Appends committed token IDs to token_history_ and updates Engram 2-token context.
    void commit_tokens(const uint32_t* token_ids, uint32_t count) noexcept;

private:
    struct VramBuf {
        VkBuffer        buf   = VK_NULL_HANDLE;
        VkDeviceMemory  mem   = VK_NULL_HANDLE;
        VkDeviceAddress bda   = 0ULL;
        uint64_t        bytes = 0ULL;
    };

    Q4Status create_vram_buf(uint64_t bytes, VkBufferUsageFlags extra_usage, VramBuf* out, std::string* err);
    void destroy_vram_buf(VramBuf& b) noexcept;
    Q4Status zero_vram_buf(const VramBuf& b, std::string* err);
    Q4Status upload_to_vram(const void* src, size_t bytes, VkBuffer dst, uint64_t dst_off, std::string* err) const;
    Q4Status read_from_vram(VkBuffer src, uint64_t src_off, void* dst, size_t bytes, std::string* err) const;

    Q4Status load_weights_and_bind_bdas(const DecodeSchedulerInitParams& params, std::string* err);
    Q4Status allocate_runtime_state_and_scratch(std::string* err);
    Q4Status load_experts_into_vram_and_ram(const DecodeSchedulerInitParams& params, std::string* err);
    Q4Status sync_ert_to_gpu(std::string* err);

    Q4Status submit_cb_and_serve_rebar(VkCommandBuffer cmd,
                                       bool run_engram_async,
                                       const uint32_t* engram_tokens,
                                       uint32_t active_m,
                                       uint32_t engram_target_seq,
                                       io::EngramFetchStats* out_engram_stats,
                                       bool* out_engram_done,
                                       std::string* err,
                                       double* out_engram_ms = nullptr,
                                       double* out_cpu_ms = nullptr,
                                       double* out_gpu_wait_ms = nullptr);
    void service_cpu_moe_request(uint32_t req_seq) noexcept;
    void update_telemetry_after_step(double step_ms,
                                     double max_block_ms,
                                     double engram_ms,
                                     double cpu_ms,
                                     double gpu_wait_ms,
                                     uint32_t active_m) noexcept;

    bool                initialized_           = false;
    bool                force_uniform_4p5_cpu_ = false;
    bool                mtp_used_since_reset_  = false;
    Q4DecodeConfig      cfg_{};
    Q4DecodeTelemetry   telemetry_{};
    PreflightReport     preflight_{};
    MeminfoSnapshot     init_meminfo_{};
    uint64_t            init_majflt_ = 0ULL;

    VkContext               vk_{};
    SingleLayerPipelines    pipelines_1c_{};
    DecodeGraphPipelines    pipelines_1d_{};
    StagingRing             staging_{};
    RebarMailbox            rebar_{};
    VramArena               arena_{};
    ErtTable                ert_{};
    cpu::WorkerPool         workers_{};
    io::Q4kReader           q4k_{};
    io::EngramReader        engram_{};
    io::UringPool           uring_pool_{};
    PromoPrefetchController promo_{};

    // Host FP16 token embedding table (970 MiB, 4 KiB-aligned)
    uint16_t* embed_table_       = nullptr;
    size_t    embed_table_bytes_ = 0u;

    // Fixed VRAM allocations (zero dynamic allocs after init())
    VramBuf pinned_static_buf_{};
    VramBuf shared_experts_buf_{}; // 40 main + 1 MTP packed Q4Nvfp4ExpertSlots
    VramBuf packed_fused_buf_{};   // Packed contiguous small/PLE weights (<19 MiB)
    VramBuf mtp_head_buf_{};
    VramBuf mtp_qsa_kv_buf_{};     // Layer 10 QSA KV slabs
    VramBuf mtp_qsa_idx_buf_{};    // Layer 10 QSA FP8 indexer slabs
    VramBuf gdn_s_buf_[2]{};       // Ping-pong 60 MiB FP32 S_commit / S_work
    VramBuf scratch_buf_{};        // <= 24 MiB unaliased RUNTIME_SCRATCH_AND_IB

    // Exact offsets inside scratch_buf_ for readback, reset_sequence, & .kvc v2
    uint64_t off_ert_mirror_       = 0ULL;
    uint64_t off_indirect_block_   = 0ULL;
    uint64_t off_gdn_conv_[2]{};
    uint64_t off_gdn_conv_rep_     = 0ULL;
    uint64_t off_ple_conv_[2]{};
    uint64_t off_ple_conv_rep_     = 0ULL;
    uint64_t off_qsa_tail_[2]{};
    uint64_t off_qsa_tail_rep_     = 0ULL;
    uint64_t off_lm_logits_        = 0ULL;
    uint64_t off_kv_page_table_    = 0ULL;
    uint64_t off_idx_page_table_   = 0ULL;

    Q4ModelWeightBdas   weights_{};
    Q4DecodeRuntimeBdas rt_bdas_{};

    VkCommandBuffer cmd_                = VK_NULL_HANDLE;
    VkCommandBuffer cb_headless_m1_[2]  = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence         fence_              = VK_NULL_HANDLE;
    VkQueryPool     ts_pool_            = VK_NULL_HANDLE;

    // Pre-allocated per-worker 4 KiB-aligned bounce slots for parallel honest LOC_DISK_ONLY / uniform-4.5 evaluation
    static constexpr uint32_t kDiskBounceWorkers = 5u;
    Q4Nvfp4ExpertSlot*   disk_bounce_4p5_[kDiskBounceWorkers]{};
    Q4Cold3p5ExpertSlot* disk_bounce_3p5_[kDiskBounceWorkers]{};

    // Sequence & monotonic doorbell tracking
    uint32_t seq_len_           = 0u;
    uint32_t gdn_state_buf_idx_ = 0u;
    uint32_t token_seq_         = 1u;
    uint32_t next_engram_seq_   = 1u;
    uint32_t engram_ctx_[2]     = {kEosTokenId, kEosTokenId};
    std::vector<uint32_t> token_history_;

    // Optional .q4rtr trace buffers
    std::vector<Q4rtrLayerRecord> trace_records_;
    std::vector<Q4rtrTokenMeta>   trace_token_meta_;

    // 64 B-aligned host scratch for 5c AVX2 CPU MoE (canonical k=0..7 summation order)
    alignas(64) float cpu_x_cache_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_x_sub_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_y_sub_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_miss_out_[kRebarMaxMisses][kHiddenDim]{};
    alignas(64) float cpu_accum_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_mid_scratch_[kRebarMaxM][kMoeInterDim]{};
};

} // namespace qwen4::runtime
