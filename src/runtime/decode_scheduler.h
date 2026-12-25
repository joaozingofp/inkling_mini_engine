#pragma once
#include <atomic>
#include <span>
#include <future>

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
#include "cpu/avx2_act_q8_q4.h"
#include "cpu/worker_pool.h"
#include "gpu/pipelines/decode_graph_pipelines.h"
#include "gpu/pipelines/single_layer_pipelines.h"
#include "io/engram_io.h"
#include "io/kvc_io.h"
#include "io/q4k_reader.h"
#include "io/uring_pool.h"
#include "runtime/ert_table.h"
#include "runtime/prefill_orchestrator.h"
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
    std::string    committed_trace_path;
    std::string    q4k_path;
    std::string    engram_path;          // Optional if engram_enabled == false
    std::string    shader_dir;           // Empty => QWEN4_SHADER_DIR
    std::string    isa_dump_dir;         // Optional ACO ISA dump dir
    Q4DecodeConfig config{};
    bool           allow_cow_dev          = false;
    bool           load_engram            = true;
    bool           force_uniform_4p5_cpu  = false; // HQ-3 KLD ref: eval non-VRAM interior experts via slab_4p5 bounce
    uint32_t       max_vram_slots_override = 0u;   // 0 = auto from VRAM arena budget
    // Milestone 1F boot-time mirror of Option C-HQ3 ERT & TinyLFU policy
    std::string    ert_manifest_path;
    bool           stall_weighted_lfu = true;
    uint32_t       ram_4p5_budget                     = 2000u;
    bool           unpin_cold_exit_boundary_to_ram4p5 = true;
    bool           enable_headless_lfu_promo          = false;
    uint32_t       lfu_promo_cadence                  = 16u;
    uint32_t       lfu_max_swaps                      = 4u;
    uint32_t       lfu_age_period                     = 128u;
    bool           allow_nvme_promo_headless          = false;
    // Milestone 1G Slice 1: opt-in vpmaddubsw (Q8_0_BLK16) CPU MoE activations for MC in 1..3
    // (default false preserves 0-ULP identity for all legacy 1A..1F suites)
    bool           cpu_moe_int8_act                   = false;
    // Slice 4A / Slice 6: Elastic bidirectional VRAM arena, prefill-guided warmup & draft-only lm_head shortlist
    bool           elastic_vram                       = true;
    bool           enable_prefill_warmup              = true;
    uint32_t       draft_shortlist_k                  = 49152u;
    // Slice 7C: opt-in FP16 gdn_o path for gdn_out_proj_q8 (default false; gated on zero KLD)
    bool           gdn_o_fp16                         = false;
};
using Q4DecodeInitParams = DecodeSchedulerInitParams;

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
    double      cb_record_ms        = 0.0;
    double      max_block_ms        = 0.0;
    Q4LmHeadOut lm_out[kRebarMaxM]{};
    io::EngramFetchStats engram_stats{};
};

struct KernelProfileResult {
    uint32_t active_m            = 1u;
    uint32_t total_dispatches    = 0u;
    uint32_t unique_vram_experts = 0u; // Sum of unique VRAM experts dispatched across all 40 layers
    double   cb_gpu_ms           = 0.0;
    double   gpu_spin_ms         = 0.0;
    double   pure_gpu_ms         = 0.0;
    std::array<double, static_cast<size_t>(Q4KernelBucket::COUNT)>   bucket_ms{};
    std::array<uint32_t, static_cast<size_t>(Q4KernelBucket::COUNT)> bucket_count{};
};

struct TurnBoundaryPromoStats {
    uint32_t nvme_promoted = 0u;
    uint32_t ram_promoted  = 0u;
    double   elapsed_ms    = 0.0;
};

class DecodeScheduler {
public:
    DecodeScheduler() noexcept = default;
    ~DecodeScheduler();
    bool device_lost() const noexcept { return device_lost_.load(); }
    struct TurnCounters {
        uint64_t hits{}, misses{};
        double gpu{}, wait{}, draft{}, round{};
    };
    TurnCounters turn_counters() const noexcept {
        return {l2_l39_vram_hits_, l2_l39_cpu_misses_, gpu_sum_, wait_sum_, draft_sum_, round_sum_};
    }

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
    // Slice 4A: Draft-only shortlist accessors (0 = full vocab)
    uint32_t        draft_shortlist_k() const noexcept { return draft_shortlist_k_; }
    const uint32_t* draft_shortlist_ids() const noexcept {
        return (draft_shortlist_k_ > 0u && !draft_shortlist_ids_.empty())
                   ? draft_shortlist_ids_.data()
                   : nullptr;
    }
    VkDeviceAddress draft_shortlist_bda() const noexcept { return draft_shortlist_bda_; }
    // Slice 4A: Elastic VRAM shadow slots accessors & explicit watermark advance (also called automatically)
    uint32_t elastic_vram_slot_count() const noexcept { return elastic_active_count_; }
    Q4Status ensure_kv_capacity(uint32_t target_seq_len, std::string* err = nullptr);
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
                         std::string* err = nullptr,
                         bool copy_logits_to_host = false,
                         bool feeding_prompt = false, bool exact_top64 = false);
    void report_residency() const;
    void flush_committed_trace();

    // Phase 2A Slice 3: 40-layer chunked prefill (B_chunk <= 2,048, B_sub = 256, transient VRAM tail
    // borrow/restore, double-buffered cold MoE streaming). For `count <= 16`, bypasses borrow/restore
    // and delegates directly to step_decode(M=1).
    Q4Status prefill_tokens(const uint32_t* token_ids,
                            uint32_t count,
                            PrefillStats* out_stats = nullptr,
                            std::string* err = nullptr);

    const PrefillOrchestrator& prefill_orchestrator() const noexcept { return prefill_orch_; }

    // Opt-in single-step non-static CB kernel-family GPU profiler (zero overhead when unused).
    struct LayerCost {
        unsigned native_assignments{}, unique{}, assignments{}, fmt45{}, masks[4]{};
        double service_us{}, wait_us{}, kernels_us{};
    };
    using LayerCosts = std::array<LayerCost, 40>;
    bool diag_first = false;
    bool profile_i8_m4 = false;
    LayerCosts* layer_costs = nullptr;
    Q4Status profile_decode_step(const uint32_t* token_ids,
                                 uint32_t active_m,
                                 KernelProfileResult* out,
                                 bool auto_commit_state = false,
                                 std::string* err = nullptr);

    // Slice 8C: Persistent warm ERT heat snapshot (~20.6 KiB, magic + model_sha256 + CRC32C).
    // Saves learned L2..L39 4.5-bpw heat on exit; reloads and warms elastic_vram on next boot.
    Q4Status save_ert_state(const std::string& path, std::string* err = nullptr) const;
    Q4Status load_ert_state(const std::string& path, uint32_t* out_warmed = nullptr, std::string* err = nullptr);

    // Quiescent turn-boundary slab_4p5 NVMe + ram_4p5 promotion into elastic VRAM (0 B extra DDR4).
    // Must ONLY be called when GPU/CPU/Engram are completely idle between turns.
    Q4Status run_turn_boundary_slab4p5_promo(uint32_t max_promos,
                                             TurnBoundaryPromoStats* out = nullptr,
                                             std::string* err = nullptr);

    // Shadow-format invariant: ram_slot < num_slots_4p5 -> NVFP4_4_5BPW (0), else Q3_SYM_E4M3 (1).
    uint8_t ram_shadow_format(uint32_t ram_slot) const noexcept {
        return (ram_slot < uring_pool_.num_slots_4p5())
            ? static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)
            : static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
    }

    // Executes one 1-layer QSA MTP draft step (layer 40) from `draft_token_id` + hidden state.
    // `draft_step_idx == 0` reads `anchor_slot` (a-1) from main X_40/h_final; `draft_step_idx >= 1`
    // chains from the previous MTP draft hidden state.
    Q4Status run_mtp_draft_step(uint32_t draft_token_id,
                                uint32_t draft_pos,
                                Q4LmHeadOut* out_lm,
                                std::string* err = nullptr,
                                uint32_t draft_step_idx = 0u,
                                uint32_t anchor_slot = 0u,
                                bool copy_logits_to_host = false, bool exact_top64 = false);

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
    Q4Status read_m1_head_input(std::span<float> out, std::string* err) const;
    Q4Status read_last_logits(uint32_t m_idx, std::vector<float>* out_logits, std::string* err = nullptr) const;

    // Zero-fence pointer into persistent HOST_CACHED MemType[5] staging buffer when the most
    // recent step_decode() or run_mtp_draft_step() ran with copy_logits_to_host == true.
    // Returns nullptr if logits were not piggybacked or m_idx is out of range.
    const float* mapped_last_logits(uint32_t m_idx) const noexcept;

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
    // When Headless TinyLFU is enabled, feeds committed-prefix routing into TinyLFU and executes
    // batched zero-NVMe RAM(4.5-bpw) <-> VRAM(4.5-bpw) swaps at the quiescent submit boundary (#21, #53, #64).
    void commit_tokens(const uint32_t* token_ids, uint32_t count) noexcept;

    using SwapPair = HeadlessSwapPair;

    // Batched Zero-NVMe VRAM[v] <-> RAM[r] 4.5-bpw PCIe DMA swap (K <= 4, 0 dynamic Vulkan allocs).
    // Strictly enforces HQ-2 (blocks Q3_SYM_E4M3 with INVALID_PROMO_FORMAT) and HQ-3 (never evicts PINNED).
    Q4Status execute_ram4p5_vram_swaps(const std::vector<SwapPair>& swaps,
                                       std::string* err = nullptr);

    double avg_lfu_observe_ms() const noexcept {
        return (lfu_observe_calls_ > 0ULL)
                   ? (lfu_observe_ms_total_ / static_cast<double>(lfu_observe_calls_))
                   : 0.0;
    }

    // Resets accumulated telemetry counters/averages (for post-warmup steady-state sweeps).
    void reset_telemetry() noexcept;

    // Accumulates per-round MTP phase timings (draft/verify/rollback) and true accepted token counts
    // into telemetry_, updating effective decode_tok_s, avg_round_ms, and tokens_generated.
    void record_mtp_round_timing(double draft_ms,
                                 double verify_ms,
                                 double rollback_ms,
                                 uint32_t accepted_count = 0u,
                                 uint32_t verified_m = 0u) noexcept;

private:
    friend struct ElasticResetTest;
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
    Q4Status apply_prefill_elastic_warmup(const uint32_t* prompt_expert_hits,
                                          std::string* err,
                                          uint32_t max_upload = 256u,
                                          uint32_t* out_uploaded = nullptr,
                                          bool force_when_disabled = false,
                                          uint32_t min_hits = 1u);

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
                                       double* out_gpu_wait_ms = nullptr,
                                       double* out_gpu_cb_ms = nullptr);
    void service_cpu_moe_request(uint32_t req_seq) noexcept;
    void update_telemetry_after_step(double step_ms,
                                     double cb_record_ms,
                                     double gpu_cb_ms,
                                     double max_block_ms,
                                     double engram_ms,
                                     double cpu_ms,
                                     double gpu_wait_ms,
                                     uint32_t active_m) noexcept;

    bool                initialized_           = false;
    bool                force_uniform_4p5_cpu_ = false;
    bool                cpu_moe_int8_act_      = false;
    bool                session_lfu_warmed_ = false;
    bool                enable_prefill_warmup_ = true;
    bool                mtp_used_since_reset_  = false;
    Q4DecodeConfig      cfg_{};
    Q4DecodeTelemetry   telemetry_{};
    double gpu_sum_{}, wait_sum_{}, draft_sum_{}, round_sum_{};
    std::atomic<bool> device_lost_{false};
    VkResult checked(VkResult result) noexcept {
        if (result == VK_ERROR_DEVICE_LOST) device_lost_.store(true);
        return result;
    }
    uint64_t            l2_l39_vram_hits_      = 0ULL;
    uint64_t            l2_l39_cpu_misses_     = 0ULL;
    uint64_t            mtp_rounds_timed_      = 0ULL;
    double              pending_aux_cb_rec_ms_ = 0.0;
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
    bool collect_pressure_ = false;

    Q4Status record_tail_placement(uint32_t cap, VkBuffer temp, VkDeviceSize offset);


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
    uint64_t off_x_stream_         = 0ULL;
    uint64_t off_draft_shortlist_  = 0ULL;

    // Slice 4A: Elastic bidirectional VRAM shadow slots (NVFP4_4_5BPW only, always RAM-backed)
    struct ElasticSlotInfo {
        uint16_t layer_id      = 0u;
        uint16_t expert_id     = 0u;
        uint32_t vram_slot     = kErtInvalidVramSlot;
        uint32_t ram_slot      = kErtInvalidRamSlot;
        void*    ram_ptr       = nullptr;
        uint8_t  ram_format_id = static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
        bool     is_bnd        = false;
        bool     active        = false;
    };
    std::vector<ElasticSlotInfo> elastic_slots_;
    uint32_t                     elastic_active_count_       = 0u;
    bool                         unpin_exit_bnd_cached_      = false;
    Q4Status repopulate_elastic_slots_for_seq_len(uint32_t target_seq_len, std::string* err = nullptr);

    // Slice 4A: Prompt-adaptive draft-only lm_head shortlist (192 KiB VRAM + 192 KiB host mirror)
    static constexpr uint32_t kDraftShortlistMaxK         = 49152u;
    static constexpr uint32_t kDraftShortlistBaseFreq     = 48000u;
    static constexpr uint32_t kDraftShortlistSpecialStart = 248044u;
    static constexpr uint32_t kDraftShortlistSpecialCount = 64u;
    uint32_t              draft_shortlist_k_          = 0u;
    VkDeviceAddress       draft_shortlist_bda_        = 0ULL;
    std::vector<uint32_t> draft_shortlist_ids_;
    std::vector<uint8_t>  draft_shortlist_bitmap_; // (kVocabSize + 7) / 8 = 31 KiB, 0 heap allocs in hot path
    uint32_t              draft_shortlist_dyn_start_  = 0u;
    uint32_t              draft_shortlist_dyn_cursor_ = 0u;
    bool                  draft_shortlist_dirty_      = false;
    bool                  gdn_o_fp16_                 = false;
    void     init_draft_shortlist() noexcept;
    void     note_shortlist_tokens(const uint32_t* toks, uint32_t count) noexcept;
    Q4Status sync_draft_shortlist_if_dirty(std::string* err = nullptr);

    PrefillOrchestrator prefill_orch_{};
    std::string         shader_dir_;
    std::string         isa_dump_dir_;

    Q4ModelWeightBdas   weights_{};
    Q4DecodeRuntimeBdas rt_bdas_{};

    VkCommandBuffer cmd_                = VK_NULL_HANDLE;
    struct StaticCbSlot {
        VkCommandBuffer cb                  = VK_NULL_HANDLE;
        uint32_t        dispatches          = 0u;
        bool            recorded            = false;
        bool            exact_top64         = false;
        bool            copy_logits_to_host = false;
    };
    StaticCbSlot    cb_headless_m1_[kStaticCbPingPongCount]{};
    StaticCbSlot    cb_headless_verify_[kStaticCbVerifyMCount][kStaticCbPingPongCount]{};
    StaticCbSlot    cb_wayland_blocks_[kRebarMaxM][kWaylandNumBlocks][kStaticCbPingPongCount]{};
    StaticCbSlot    cb_mtp_draft_[5u][kStaticCbPingPongCount]{}; // 0..3: d=0 anchor_slot, 4: d>=1 chain
    StaticCbSlot    cb_gdn_rollback_[3u][2u][kStaticCbPingPongCount]{}; // [a-1][mtp_used][cur_buf]
    VkFence         fence_              = VK_NULL_HANDLE;
    VkQueryPool     ts_pool_            = VK_NULL_HANDLE;

    Q4Status ensure_static_cb_recorded(StaticCbSlot& slot,
                                       const Q4CbRecordParams& rp,
                                       bool record_gpu_timestamps,
                                       double* out_cb_record_ms,
                                       uint32_t* out_dispatches,
                                       bool copy_logits_to_host = false,
                                       uint32_t copy_logits_m = 0u);
    void invalidate_piggybacked_logits(uint32_t active_m) noexcept;

    bool     staging_host_coherent_     = false;
    bool     ert_state_loaded_          = false;
    uint32_t last_logits_piggybacked_m_ = 0u;

    // Pre-allocated per-worker 4 KiB-aligned bounce slots for parallel honest LOC_DISK_ONLY / uniform-4.5 evaluation
    static constexpr uint32_t kDiskBounceWorkers = 5u;
    Q4Nvfp4ExpertSlot*   disk_bounce_4p5_[kDiskBounceWorkers]{};
    Q4Cold3p5ExpertSlot* disk_bounce_3p5_[kDiskBounceWorkers]{};

    // Sequence & monotonic doorbell tracking
    uint32_t seq_len_               = 0u;
    uint32_t gdn_state_buf_idx_     = 0u;
    uint32_t token_seq_             = 1u;
    uint32_t next_engram_seq_       = 1u;
    uint32_t staged_route_active_m_ = 0u;
    uint32_t engram_ctx_[2]         = {kEosTokenId, kEosTokenId};
    std::vector<uint32_t>         token_history_;
    std::vector<HeadlessSwapPair> headless_lfu_swaps_;
    double                        lfu_observe_ms_total_ = 0.0;
    uint64_t                      lfu_observe_calls_    = 0ULL;

    // Optional .q4rtr trace buffers
    void queue_trace_shard() noexcept;
    void finish_trace_write() noexcept;
    Q4Status write_trace(const std::string& path, const std::vector<Q4rtrLayerRecord>& records,
                         const std::vector<Q4rtrTokenMeta>& tokens, bool exclusive, std::string* err) const;
    std::future<bool> trace_write_;
    std::vector<Q4rtrLayerRecord> pending_records_;
    std::vector<Q4rtrTokenMeta> pending_tokens_;
    std::string committed_trace_path_;
    uint64_t trace_part_ = 0;
    std::vector<Q4rtrLayerRecord> trace_records_;
    std::vector<Q4rtrTokenMeta>   trace_token_meta_;

    // 64 B-aligned host scratch for 5c AVX2 CPU MoE (canonical k=0..7 summation order)
    alignas(64) float cpu_x_cache_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_x_sub_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_y_sub_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_miss_out_[kRebarMaxMisses][kHiddenDim]{};
    alignas(64) float cpu_accum_[kRebarMaxM][kHiddenDim]{};
    alignas(64) float cpu_mid_scratch_[kRebarMaxM][kMoeInterDim]{};
    // Pre-allocated L1-resident Q8_0_BLK16 activation buffers for M1G vpmaddubsw CPU MoE (0 heap allocs)
    cpu::Q8ActHiddenBuf    cpu_x_q8_{};
    cpu::Q8ActInterScratch cpu_mid_q8_scratch_{};
};

} // namespace qwen4::runtime
