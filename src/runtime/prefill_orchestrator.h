#pragma once
#include "runtime/prefill_stream.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/rebar_abi.h"
#include "cpu/worker_pool.h"
#include "gpu/pipelines/decode_graph_pipelines.h"
#include "gpu/pipelines/prefill_pipelines.h"
#include "gpu/pipelines/single_layer_pipelines.h"
#include "io/engram_io.h"
#include "io/q4k_reader.h"
#include "io/uring_pool.h"
#include "runtime/ert_table.h"
#include "runtime/rebar_mailbox.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"
#include "runtime/vram_arena.h"

namespace qwen4::runtime {

// ============================================================================
// Phase 2A — Slice 3: 40-Layer Chunked Prefill Orchestrator
//
// - B_chunk = 2,048 macro-chunks (scaled cleanly if unlocked VRAM tail is tight)
// - B_sub   = 256 dense / GDN / QSA sub-batches
// - Transient VRAM tail-slot borrow from VramArena + sequential restore from
//   .q4k slab_4p5 via existing 128 MiB StagingRing (0 B extra host DDR4,
//   0 dynamic vkAllocateMemory).
// - Double-buffered expert-major PCIe H2D streaming for RAM / Disk / borrowed
//   cold experts (NVFP4_4_5BPW & Q3_SYM_E4M3; HQ-2 strict — never enters ERT).
// ============================================================================

struct PrefillStats {
    uint32_t    tokens_prefilled    = 0u;
    uint32_t    restore_slab_reads = 0;
    uint32_t    restore_ram_slots = 0;
    uint32_t    borrowed_vram_slots = 0u;
    uint32_t    prefetch_ring_slots = 0u;
    double      prefetch_ring_mib   = 0.0;
    uint32_t    macro_chunk_size    = 0u;
    uint32_t    total_submits       = 0u;
    bool        used_async_sdma     = false;
    bool        dedicated_sdma      = false;
    double      total_ms            = 0.0;
    double      prefill_tok_s       = 0.0;
    double      dense_ms            = 0.0;
    double      gdn_ms              = 0.0;
    double      qsa_ms              = 0.0;
    double      moe_compute_ms      = 0.0;
    double      moe_h2d_ms          = 0.0;
    double      engram_ms           = 0.0;
    double      engram_wait_ms      = 0.0;
    double      restore_ms          = 0.0;
    double      max_submit_ms       = 0.0;
    Q4LmHeadOut last_lm_out{};
};

struct PrefillExecContext {
    const VkContext*            vk           = nullptr;
    const SingleLayerPipelines* pipelines_1c = nullptr;
    const DecodeGraphPipelines* pipelines_1d = nullptr;
    const Q4ModelWeightBdas*    weights      = nullptr;
    const Q4DecodeRuntimeBdas*  rt_bdas      = nullptr;
    const Q4DecodeConfig*       cfg          = nullptr;
    const VramArena*            arena        = nullptr;
    const StagingRing*          staging      = nullptr;
    const ErtTable*             ert          = nullptr;
    const io::Q4kReader*        q4k          = nullptr;
    io::EngramReader*           engram       = nullptr;
    io::UringPool*              uring_pool   = nullptr;
    cpu::WorkerPool*            workers      = nullptr;
    RebarMailbox*               rebar        = nullptr;
    const uint16_t*             embed_table  = nullptr;
    VkBuffer                    scratch_buf  = VK_NULL_HANDLE;
    uint64_t                    off_gdn_conv_cur = 0ULL;
    uint64_t                    off_ple_conv_cur = 0ULL;
    uint64_t                    off_qsa_tail_cur = 0ULL;
    uint64_t                    off_x_stream     = 0ULL;
    uint32_t                    gdn_state_buf_idx = 0u;
    uint32_t                    pos_base          = 0u;
    uint32_t                    engram_ctx[2]     = {kEosTokenId, kEosTokenId};
    bool                        ple_enabled       = true;
    // Slice 6 Part B: optional [kNumLayers * kExpertsPerLayer] counter accumulated during router pass
    bool diag_first = false;
    uint32_t*                   out_prompt_expert_hits = nullptr;
};

class PrefillOrchestrator {
public:
    PrefillOrchestrator() noexcept = default;
    ~PrefillOrchestrator();

    PrefillOrchestrator(const PrefillOrchestrator&) = delete;
    PrefillOrchestrator& operator=(const PrefillOrchestrator&) = delete;

    // Allocates command buffers, fences, descriptor pool/set, and compiles PrefillPipelines once.
    // Zero dynamic vkAllocateMemory during prefill_tokens()!
    Q4Status init(const VkContext& vk,
                  const std::string& shader_dir = QWEN4_SHADER_DIR,
                  const std::string& isa_dump_dir = {},
                  std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    const PrefillPipelines& pipelines() const noexcept { return pipes_; }

    // Runs full 40-layer chunked prefill for `count` tokens starting at `ctx.pos_base`.
    // Updates `out_next_engram_ctx[2]` and populates `out_stats` (including `last_lm_out`).
    Q4Status run_prefill(const PrefillExecContext& ctx,
                         const uint32_t* token_ids,
                         uint32_t count,
                         uint32_t out_next_engram_ctx[2],
                         PrefillStats* out_stats,
                         std::string* err = nullptr);

private:
    Q4Status submit_and_wait(const VkContext& vk,
                             uint32_t bank,
                             double* out_submit_ms,
                             std::string* err);
    Q4Status wait_bank(const VkContext& vk, uint32_t bank, double* out_wait_ms, std::string* err);

    static constexpr uint32_t kNumCmdBanks = 4u;

    VkDevice         device_       = VK_NULL_HANDLE;
    bool             initialized_  = false;
    PrefillPipelines pipes_{};

    VkCommandBuffer  cb_[kNumCmdBanks]        = {};
    VkCommandBuffer  xfer_cb_[kNumCmdBanks]   = {};
    VkFence          fence_[kNumCmdBanks]     = {};
    PrefillStream uploads_{}, compute_{};
    bool             in_flight_[kNumCmdBanks] = {};
    bool             use_async_xfer_ = false;

    VkDescriptorPool fa2_dpool_    = VK_NULL_HANDLE;
    VkDescriptorSet  fa2_dset_     = VK_NULL_HANDLE;
    VkQueryPool      prof_qpool_   = VK_NULL_HANDLE;
};

} // namespace qwen4::runtime
