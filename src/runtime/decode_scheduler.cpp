#include "runtime/elastic_policy.h"
#include "runtime/decode_scheduler.h"
#include "runtime/ert_manifest.h"

#include <immintrin.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <thread>

#include "qwen4/routing_abi.h"
#include "cpu/avx2_cold3p5_q4.h"
#include "cpu/avx2_nvfp4_q4.h"
#include "io/q4k_reader.h"

namespace qwen4::runtime {

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kAlign256 = 256ULL;

uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

uint64_t floor_2mib(uint64_t v) noexcept {
    constexpr uint64_t k2MiB = 2ULL * kMiB;
    return (v / k2MiB) * k2MiB;
}

uint64_t query_major_faults() noexcept {
    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<uint64_t>(ru.ru_majflt);
    }
    return 0ULL;
}

} // namespace

DecodeScheduler::~DecodeScheduler() {
    shutdown();
}

void DecodeScheduler::destroy_vram_buf(VramBuf& b) noexcept {
    if (vk_.is_initialized()) {
        VkDevice dev = vk_.device();
        if (b.buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(dev, b.buf, nullptr);
        }
        if (b.mem != VK_NULL_HANDLE) {
            vkFreeMemory(dev, b.mem, nullptr);
        }
    }
    b = {};
}

void DecodeScheduler::shutdown() noexcept {
    flush_committed_trace();
    committed_trace_path_.clear();
    session_lfu_warmed_ = false;
    if (vk_.is_initialized()) {
        VkDevice dev = vk_.device();
        vkDeviceWaitIdle(dev);

        if (ts_pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(dev, ts_pool_, nullptr);
            ts_pool_ = VK_NULL_HANDLE;
        }
        if (fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(dev, fence_, nullptr);
            fence_ = VK_NULL_HANDLE;
        }
        auto free_slot = [&](StaticCbSlot& s) {
            if (s.cb != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(dev, vk_.command_pool(), 1u, &s.cb);
                s = {};
            }
        };
        if (cmd_ != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(dev, vk_.command_pool(), 1u, &cmd_);
            cmd_ = VK_NULL_HANDLE;
        }
        for (uint32_t p = 0u; p < kStaticCbPingPongCount; ++p) {
            free_slot(cb_headless_m1_[p]);
            for (uint32_t m = 0u; m < kStaticCbVerifyMCount; ++m) {
                free_slot(cb_headless_verify_[m][p]);
            }
            for (uint32_t m = 0u; m < kRebarMaxM; ++m) {
                for (uint32_t b = 0u; b < kWaylandNumBlocks; ++b) {
                    free_slot(cb_wayland_blocks_[m][b][p]);
                }
            }
            for (uint32_t d = 0u; d < 5u; ++d) {
                free_slot(cb_mtp_draft_[d][p]);
            }
            for (uint32_t a = 0u; a < 3u; ++a) {
                for (uint32_t mu = 0u; mu < 2u; ++mu) {
                    free_slot(cb_gdn_rollback_[a][mu][p]);
                }
            }
        }

        destroy_vram_buf(scratch_buf_);
        if (gdn_s_buf_[1].buf != gdn_s_buf_[0].buf) {
            destroy_vram_buf(gdn_s_buf_[1]);
        } else {
            gdn_s_buf_[1] = {};
        }
        destroy_vram_buf(gdn_s_buf_[0]);
        destroy_vram_buf(mtp_qsa_idx_buf_);
        destroy_vram_buf(mtp_qsa_kv_buf_);
        destroy_vram_buf(mtp_head_buf_);
        destroy_vram_buf(packed_fused_buf_);
        destroy_vram_buf(shared_experts_buf_);
        destroy_vram_buf(pinned_static_buf_);
    }

    if (embed_table_ != nullptr) {
        std::free(embed_table_);
        embed_table_       = nullptr;
        embed_table_bytes_ = 0u;
    }
    for (uint32_t i = 0u; i < kDiskBounceWorkers; ++i) {
        if (disk_bounce_4p5_[i] != nullptr) {
            std::free(disk_bounce_4p5_[i]);
            disk_bounce_4p5_[i] = nullptr;
        }
        if (disk_bounce_3p5_[i] != nullptr) {
            std::free(disk_bounce_3p5_[i]);
            disk_bounce_3p5_[i] = nullptr;
        }
    }

    prefill_orch_.shutdown();
    arena_.shutdown();
    rebar_.shutdown();
    staging_.shutdown();
    pipelines_1d_.destroy();
    pipelines_1c_.destroy();
    vk_.shutdown();
    workers_.shutdown();
    uring_pool_.shutdown();
    engram_.close();
    q4k_.close();

    weights_               = {};
    rt_bdas_               = {};
    telemetry_             = {};
    l2_l39_vram_hits_      = 0ULL;
    l2_l39_cpu_misses_     = 0ULL;
    mtp_rounds_timed_      = 0ULL;
    pending_aux_cb_rec_ms_ = 0.0;
    seq_len_               = 0u;
    gdn_state_buf_idx_  = 0u;
    token_seq_          = 1u;
    next_engram_seq_    = 1u;
    engram_ctx_[0]      = kEosTokenId;
    engram_ctx_[1]      = kEosTokenId;
    token_history_.clear();
    trace_records_.clear();
    trace_token_meta_.clear();
    initialized_        = false;
}

Q4Status DecodeScheduler::create_vram_buf(uint64_t bytes,
                                          VkBufferUsageFlags extra_usage,
                                          VramBuf* out,
                                          std::string* err) {
    *out = {};
    const uint64_t alloc_bytes = align_up_u64(std::max<uint64_t>(bytes, 4096ULL), 4096ULL);
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        extra_usage;

    const Q4Status st = vk_.create_bda_buffer(
        alloc_bytes, usage, vk_.vram_mem_type(), false,
        &out->buf, &out->mem, &out->bda, nullptr, err);
    if (is_ok(st)) {
        out->bytes = alloc_bytes;
    }
    return st;
}

Q4Status DecodeScheduler::zero_vram_buf(const VramBuf& b, std::string* err) {
    if (b.buf == VK_NULL_HANDLE || b.bytes == 0ULL) return Q4Status::OK;
    VkDevice dev = vk_.device();
    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        if (err) *err = "zero_vram_buf: vkBeginCommandBuffer failed";
        return Q4Status::VK_COMMAND_FAILED;
    }
    vkCmdFillBuffer(cmd_, b.buf, 0ULL, b.bytes, 0u);
    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }
    vkResetFences(dev, 1u, &fence_);
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd_;
    if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS ||
        checked(vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
        if (err) *err = "zero_vram_buf: submit/wait failed";
        return Q4Status::VK_COMMAND_FAILED;
    }
    return Q4Status::OK;
}

Q4Status DecodeScheduler::upload_to_vram(const void* src,
                                         size_t bytes,
                                         VkBuffer dst,
                                         uint64_t dst_off,
                                         std::string* err) const {
    if (bytes == 0u) return Q4Status::OK;
    const auto* src_bytes = static_cast<const uint8_t*>(src);
    const size_t cap = static_cast<size_t>(kGttStagingHalfBytes);
    size_t done = 0u;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, cap);
        const Q4Status st = staging_.upload_to_vram(vk_, src_bytes + done, chunk, dst, dst_off + done, 0u, err);
        if (!is_ok(st)) return st;
        done += chunk;
    }
    return Q4Status::OK;
}

Q4Status DecodeScheduler::read_from_vram(VkBuffer src,
                                         uint64_t src_off,
                                         void* dst,
                                         size_t bytes,
                                         std::string* err) const {
    if (bytes == 0u) return Q4Status::OK;
    auto* dst_bytes = static_cast<uint8_t*>(dst);
    const size_t cap = static_cast<size_t>(kGttStagingHalfBytes);
    size_t done = 0u;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, cap);
        const Q4Status st = vk_.copy_buffer_sync(src, src_off + done, staging_.buffer(), 0ULL, chunk, err);
        if (!is_ok(st)) return st;
        std::memcpy(dst_bytes + done, staging_.mapped_ptr(), chunk);
        done += chunk;
    }
    return Q4Status::OK;
}

Q4Status DecodeScheduler::init(const DecodeSchedulerInitParams& params, std::string* err) {
    shutdown();

    cfg_                   = params.config;
    committed_trace_path_ = params.committed_trace_path;
    trace_part_ = 0;
    if (!committed_trace_path_.empty()) {
        cfg_.record_routing_trace = false;
        trace_records_.reserve(512 * kNumLayers);
        trace_token_meta_.reserve(512);
        pending_tokens_.reserve(512);
        pending_records_.reserve(512 * kNumLayers);
    }
    if (!params.ert_manifest_path.empty()) {
        cfg_.ert_manifest_path                  = params.ert_manifest_path;
        cfg_.ram_4p5_budget                     = params.ram_4p5_budget;
        cfg_.unpin_cold_exit_boundary_to_ram4p5 = params.unpin_cold_exit_boundary_to_ram4p5;
    }
    if (params.enable_headless_lfu_promo) {
        cfg_.enable_headless_lfu_promo = true;
    }
    if (params.lfu_promo_cadence != 16u && cfg_.lfu_promo_cadence == 16u) {
        cfg_.lfu_promo_cadence = params.lfu_promo_cadence;
    }
    if (params.lfu_max_swaps != 4u && cfg_.lfu_max_swaps == 4u) {
        cfg_.lfu_max_swaps = params.lfu_max_swaps;
    }
    if (params.lfu_age_period != 128u && cfg_.lfu_age_period == 128u) {
        cfg_.lfu_age_period = params.lfu_age_period;
    }
    if (params.allow_nvme_promo_headless) {
        cfg_.allow_nvme_promo_headless = true;
    }
    if (cfg_.lfu_promo_cadence == 0u) {
        cfg_.lfu_promo_cadence = 16u;
    }
    if (cfg_.lfu_max_swaps == 0u) {
        cfg_.lfu_max_swaps = kHeadlessLfuMaxSwapsPerStep;
    }
    if (cfg_.lfu_max_swaps > kHeadlessLfuMaxSwapsCap) {
        cfg_.lfu_max_swaps = kHeadlessLfuMaxSwapsCap;
    }
    if (cfg_.lfu_age_period == 0u) {
        cfg_.lfu_age_period = kHeadlessLfuDefaultAgePeriod;
    }
    force_uniform_4p5_cpu_ = params.force_uniform_4p5_cpu;
    cpu_moe_int8_act_      = params.cpu_moe_int8_act;
    cfg_.elastic_vram      = params.config.elastic_vram && params.elastic_vram;
    enable_prefill_warmup_ = params.enable_prefill_warmup;
    gdn_o_fp16_            = params.gdn_o_fp16;
    cfg_.draft_shortlist_k = (params.draft_shortlist_k != kDraftShortlistMaxK)
                                 ? params.draft_shortlist_k
                                 : params.config.draft_shortlist_k;
    if (cfg_.draft_shortlist_k > kDraftShortlistMaxK) {
        cfg_.draft_shortlist_k = kDraftShortlistMaxK;
    }
    if (cfg_.draft_shortlist_k > 0u) {
        cfg_.draft_shortlist_k = (cfg_.draft_shortlist_k + 3u) & ~3u;
        if (cfg_.draft_shortlist_k > kDraftShortlistMaxK) cfg_.draft_shortlist_k = kDraftShortlistMaxK;
    }
    elastic_slots_.clear();
    elastic_active_count_ = 0u;
    unpin_exit_bnd_cached_ = false;
    if (force_uniform_4p5_cpu_) {
        // Honest NVMe O_DIRECT reads under --uniform-4p5: 400 ms/layer ceiling keeps any 10-layer block <= 4.0s
        // (strictly below AMDGPU's 10s gfx_0.0.0 ring timeout!).
        cfg_.moe_watchdog_us = std::max<uint64_t>(cfg_.moe_watchdog_us, 400000ULL);
    }
    init_meminfo_          = sample_meminfo();
    init_majflt_           = query_major_faults();

    Q4Status st = run_preflight(&preflight_, params.q4k_path, params.allow_cow_dev, err);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    st = q4k_.open(params.q4k_path, params.allow_cow_dev, err);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    const bool is_wayland = (cfg_.profile == Q4RuntimeProfile::WAYLAND_32K);
    const bool is_264k    = (cfg_.profile == Q4RuntimeProfile::HEADLESS_264K) || (cfg_.max_context_tokens > 32768u);
    const bool has_mtp    = (cfg_.mtp_depth > 0u) && (q4k_.header().mtp_head_bytes > 0ULL);

    if (params.load_engram && !params.engram_path.empty()) {
        const uint32_t cache_log2 = is_wayland ? io::EngramRowCache::kWaylandSetsLog2
                                               : io::EngramRowCache::kHeadlessSetsLog2;
        st = engram_.open(params.engram_path, cache_log2, params.allow_cow_dev, err);
        if (!is_ok(st)) {
            shutdown();
            return st;
        }
    }

    VkContextConfig vk_cfg{};
    vk_cfg.spv_dir              = params.shader_dir;
    vk_cfg.run_startup_selftest = true;
    st = vk_.init(vk_cfg, err);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    const std::string spv_dir = params.shader_dir.empty() ? std::string(QWEN4_SHADER_DIR) : params.shader_dir;
    st = pipelines_1c_.init(vk_.device(), spv_dir, params.isa_dump_dir);
    if (!is_ok(st)) {
        if (err) *err = "SingleLayerPipelines::init failed";
        shutdown();
        return st;
    }
    st = pipelines_1d_.init(vk_.device(), spv_dir, params.isa_dump_dir);
    if (!is_ok(st)) {
        if (err) *err = "DecodeGraphPipelines::init failed";
        shutdown();
        return st;
    }

    st = staging_.init(vk_, err);
    if (!is_ok(st)) { shutdown(); return st; }
    staging_host_coherent_ =
        (staging_.mem_type_idx() < vk_.memory_properties().memoryTypeCount) &&
        ((vk_.memory_properties().memoryTypes[staging_.mem_type_idx()].propertyFlags &
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u);
    last_logits_piggybacked_m_ = 0u;

    st = rebar_.init(vk_, err);
    if (!is_ok(st)) { shutdown(); return st; }

    if (!workers_.init(cpu::WorkerPool::kDefaultWorkers, true)) {
        if (err) *err = "WorkerPool::init(5 cores No-SMT) failed";
        shutdown();
        return Q4Status::OUT_OF_MEMORY;
    }

    // Allocate command buffers (utility + static ping-pong cache: 1 + 2 + 6 + 32 + 10 + 12 = 63),
    // fence, and timestamp query pool
    {
        VkDevice dev = vk_.device();
        constexpr uint32_t kTotalCbs = 1u + 2u + 6u + 32u + 10u + 12u;
        std::array<VkCommandBuffer, kTotalCbs> cbs{};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = vk_.command_pool();
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = kTotalCbs;
        if (vkAllocateCommandBuffers(dev, &cbai, cbs.data()) != VK_SUCCESS) {
            shutdown();
            return Q4Status::OUT_OF_MEMORY;
        }
        uint32_t ci = 0u;
        cmd_ = cbs[ci++];
        for (uint32_t p = 0u; p < kStaticCbPingPongCount; ++p) {
            cb_headless_m1_[p] = {cbs[ci++], 0u, false};
        }
        for (uint32_t m = 0u; m < kStaticCbVerifyMCount; ++m) {
            for (uint32_t p = 0u; p < kStaticCbPingPongCount; ++p) {
                cb_headless_verify_[m][p] = {cbs[ci++], 0u, false};
            }
        }
        for (uint32_t m = 0u; m < kRebarMaxM; ++m) {
            for (uint32_t b = 0u; b < kWaylandNumBlocks; ++b) {
                for (uint32_t p = 0u; p < kStaticCbPingPongCount; ++p) {
                    cb_wayland_blocks_[m][b][p] = {cbs[ci++], 0u, false};
                }
            }
        }
        for (uint32_t d = 0u; d < 5u; ++d) {
            for (uint32_t p = 0u; p < kStaticCbPingPongCount; ++p) {
                cb_mtp_draft_[d][p] = {cbs[ci++], 0u, false};
            }
        }
        for (uint32_t a = 0u; a < 3u; ++a) {
            for (uint32_t mu = 0u; mu < 2u; ++mu) {
                for (uint32_t p = 0u; p < kStaticCbPingPongCount; ++p) {
                    cb_gdn_rollback_[a][mu][p] = {cbs[ci++], 0u, false};
                }
            }
        }

        // Pre-allocate 5 per-worker 4 KiB-aligned bounce slots for parallel honest LOC_DISK_ONLY / uniform-4.5 eval
        for (uint32_t i = 0u; i < kDiskBounceWorkers; ++i) {
            void* b4 = nullptr;
            void* b3 = nullptr;
            if (posix_memalign(&b4, kPageAlignBytes, kSlot4p5Bytes) != 0 || b4 == nullptr ||
                posix_memalign(&b3, kPageAlignBytes, kSlot3p5Bytes) != 0 || b3 == nullptr) {
                if (b4) std::free(b4);
                if (b3) std::free(b3);
                shutdown();
                return Q4Status::OUT_OF_MEMORY;
            }
            disk_bounce_4p5_[i] = reinterpret_cast<Q4Nvfp4ExpertSlot*>(b4);
            disk_bounce_3p5_[i] = reinterpret_cast<Q4Cold3p5ExpertSlot*>(b3);
        }

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(dev, &fci, nullptr, &fence_) != VK_SUCCESS) {
            shutdown();
            return Q4Status::VK_INIT_FAILED;
        }

        VkQueryPoolCreateInfo qpci{};
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 16u;
        if (vkCreateQueryPool(dev, &qpci, nullptr, &ts_pool_) != VK_SUCCESS) {
            shutdown();
            return Q4Status::VK_INIT_FAILED;
        }
    }

    // Compute exact VRAM Arena budget per IMPLEMENTATION_PLAN_QWEN4.md §0.1 & §1.8,
    // dynamically accounting for PINNED_STATIC size (NVFP4 ~1,440 MiB vs Full Dense8 ~2,377 MiB)
    // and actual NVFP4 shared expert count (0 MiB for Q8 shared experts!), while preserving
    // identical legacy NVFP4 .q4k arena sizing.
    uint32_t q8_shared_layers = 0u;
    for (const auto& d : q4k_.dense_manifest()) {
        if (d.residency == static_cast<uint8_t>(Q4kDenseResidency::PINNED_STATIC) &&
            d.layer_id < kNumLayers &&
            d.sub_idx == Q4K_SUB_SHARED_GATE_NIB &&
            d.dtype == static_cast<uint8_t>(Q4kDenseDtype::Q8_0_INT8)) {
            ++q8_shared_layers;
        }
    }
    const bool is_dense_q8_model = (q4k_.header().pinned_static_bytes > 1560ULL * kMiB) || (q8_shared_layers > 0u);
    const uint64_t pinned_vram_budget = is_dense_q8_model
        ? align_up_u64(q4k_.header().pinned_static_bytes + 16ULL * kMiB, 2ULL * kMiB)
        : (1560ULL * kMiB);
    const uint32_t nvfp4_shared_est = (q4k_.header().num_layers > q8_shared_layers)
        ? (q4k_.header().num_layers - q8_shared_layers + (has_mtp ? 1u : 0u))
        : (has_mtp ? 1u : 0u);
    const uint64_t shared_vram_budget = is_dense_q8_model
        ? align_up_u64(static_cast<uint64_t>(nvfp4_shared_est) * kSlot4p5Bytes, 2ULL * kMiB)
        : (72ULL * kMiB);
    // Slice 6 Part B: Layer-10 MTP QSA KV & FP8 indexer live inside the bidirectional VramArena
    // alongside main QSA layers 0..9 (11 QSA layers total), reclaiming ~158 MiB from static `mtp`
    // into `arena` (+81..+88 elastic VRAM expert slots at < 32k, 0 total VRAM increase).
    const uint64_t mtp_vram_budget = has_mtp
        ? (is_dense_q8_model
               ? align_up_u64(q4k_.header().mtp_head_bytes + 16ULL * kMiB, 2ULL * kMiB)
               : (492ULL * kMiB))
        : 0ULL;

    const uint64_t sysfs_vram     = (preflight_.vram_total_bytes > 0ULL)
                                        ? preflight_.vram_total_bytes
                                        : (8176ULL * kMiB);
    // Dense8 carries two multi-GiB BOs (PINNED_STATIC ~2.38 GiB + VramArena ~4.4-5.0 GiB).
    // Reserve >= 640 MiB on Headless TTY (AMDGPU TTM page tables + RADV shader/CS BOs + kernel fbcon)
    // so neither BO is ever silently evicted to GTT when has_mtp == false (no idle MTP BOs to absorb spikes).
    // Legacy NVFP4 .q4k keeps its exact M1F reserves (360 MiB / 384 MiB) for 0-ULP slot-count parity.
    const uint64_t os_reserve     = is_wayland
                                        ? (2252ULL * kMiB)
                                        : (is_dense_q8_model ? (640ULL * kMiB) : (360ULL * kMiB));
    const uint64_t live_headroom  = is_dense_q8_model ? (640ULL * kMiB) : (384ULL * kMiB);
    const uint64_t scratch_budget = is_dense_q8_model ? (32ULL * kMiB) : (24ULL * kMiB);
    const uint64_t fixed_non_arena =
        pinned_vram_budget +                  // PINNED_STATIC (1,560 MiB legacy; dynamic for Full Dense8)
        shared_vram_budget +                  // Packed NVFP4 shared experts (0..72 MiB)
        20ULL * kMiB +                        // Packed fused small/PLE weights
        scratch_budget +                      // RUNTIME_SCRATCH_AND_IB (~27 MiB actual)
        16ULL * kMiB +                        // M_REBAR 16 MiB device-local coherent mailbox
        (has_mtp ? 120ULL : 60ULL) * kMiB +   // GDN FP32 state (ping-pong for MTP)
        mtp_vram_budget;                      // 1-Layer MTP_HEAD + L10 QSA KV/idx

    const uint32_t arena_qsa_layers    = has_mtp ? kNumTotalQsaLayers : kNumMainQsaLayers;
    const uint32_t arena_qsa_idx_slabs = is_264k
        ? (has_mtp ? kQsaIdxSlabsAll264k : kQsaIdxSlabsMain264k)
        : (has_mtp ? kQsaIdxSlabsAll32k  : kQsaIdxSlabsMain32k);
    const uint32_t arena_qsa_kv_slabs  = is_264k
        ? (has_mtp ? kQsaKvSlabsAll264k  : kQsaKvSlabsMain264k)
        : (has_mtp ? kQsaKvSlabsAll32k   : kQsaKvSlabsMain32k);

    const uint64_t kv_idx_slabs_bytes =
        static_cast<uint64_t>(arena_qsa_idx_slabs + arena_qsa_kv_slabs) *
        static_cast<uint64_t>(kQsaSlabBytes);
    const uint64_t min_hq3_arena_bytes = align_up_u64(
        kv_idx_slabs_bytes + static_cast<uint64_t>(kBoundaryExpertCount + (is_wayland ? 8u : 0u)) * kSlot4p5Bytes,
        2ULL * kMiB);

    uint64_t effective_vram_budget = 0ULL;
    auto compute_arena_bytes = [&]() -> uint64_t {
        uint64_t effective_budget = (sysfs_vram > os_reserve) ? (sysfs_vram - os_reserve) : 0ULL;
        if (preflight_.vram_total_bytes > preflight_.vram_used_bytes) {
            const uint64_t live_free = preflight_.vram_total_bytes - preflight_.vram_used_bytes;
            const uint64_t live_cap  = (live_free > live_headroom) ? (live_free - live_headroom) : 0ULL;
            effective_budget = std::min(effective_budget, live_cap);
        }
        effective_vram_budget = effective_budget;
        return (effective_budget > fixed_non_arena)
                   ? floor_2mib(effective_budget - fixed_non_arena)
                   : (2048ULL * kMiB);
    };

    // Guard against stale sysfs vram_used right after a prior DecodeScheduler::shutdown() (AMDGPU TTM delayed-delete)
    uint64_t arena_bytes = compute_arena_bytes();
    for (uint32_t wait_i = 0u; arena_bytes < min_hq3_arena_bytes && wait_i < 5u; ++wait_i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        PreflightReport fresh{};
        if (is_ok(run_preflight(&fresh, params.q4k_path, params.allow_cow_dev, nullptr))) {
            preflight_.vram_used_bytes = fresh.vram_used_bytes;
            arena_bytes = compute_arena_bytes();
        }
    }
    if (arena_bytes < min_hq3_arena_bytes && (sysfs_vram > os_reserve + fixed_non_arena + min_hq3_arena_bytes)) {
        arena_bytes = min_hq3_arena_bytes;
    }

    if (params.max_vram_slots_override > 0u) {
        const uint64_t wanted = align_up_u64(
            kv_idx_slabs_bytes + static_cast<uint64_t>(params.max_vram_slots_override) * kSlot4p5Bytes + 16ULL * kMiB,
            2ULL * kMiB);
        arena_bytes = std::min(arena_bytes, wanted);
    }

    VramArenaConfig acfg{};
    acfg.arena_bytes         = arena_bytes;
    acfg.qsa_layer_count     = arena_qsa_layers;
    acfg.qsa_idx_slabs       = arena_qsa_idx_slabs;
    acfg.qsa_kv_slabs        = arena_qsa_kv_slabs;
    acfg.promo_staging_slots = is_wayland ? 8u : 0u;
    const bool enable_elastic =
        (cfg_.profile == Q4RuntimeProfile::HEADLESS_264K && cfg_.elastic_vram &&
         is_264k && params.max_vram_slots_override == 0u && !force_uniform_4p5_cpu_);
    acfg.elastic_vram     = enable_elastic;
    acfg.initial_kv_slabs = enable_elastic
                                ? VramArena::required_kv_slabs_for_seq_len(
                                      0u, acfg.qsa_kv_slabs, 4u, 16u, acfg.qsa_layer_count)
                                : acfg.qsa_kv_slabs;
    st = arena_.init(vk_, acfg, err);
    // Guard against transient AMDGPU TTM delayed-delete right after a prior scheduler shutdown()
    for (uint32_t retry = 0u; !is_ok(st) && retry < 4u; ++retry) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (acfg.arena_bytes > min_hq3_arena_bytes + 64ULL * kMiB) {
            acfg.arena_bytes = floor_2mib(acfg.arena_bytes - 64ULL * kMiB);
        }
        st = arena_.init(vk_, acfg, err);
    }
    if (!is_ok(st)) { shutdown(); return st; }

    // 1. Load PINNED_STATIC, MTP_HEAD, shared experts, host FP16 embed table & resolve BDAs
    st = load_weights_and_bind_bdas(params, err);
    if (!is_ok(st)) { shutdown(); return st; }

    // 2. Allocate GDN FP32 ping-pong states + unaliased RUNTIME_SCRATCH_AND_IB + QSA page tables
    st = allocate_runtime_state_and_scratch(err);
    if (!is_ok(st)) { shutdown(); return st; }

    {
        const double inv_mib = 1.0 / static_cast<double>(kMiB);
        const uint64_t pinned_b = pinned_static_buf_.bytes;
        const uint64_t mtp_b    = mtp_head_buf_.bytes + mtp_qsa_kv_buf_.bytes + mtp_qsa_idx_buf_.bytes;
        const uint64_t shared_b = shared_experts_buf_.bytes;
        const uint64_t gdn_b    = gdn_s_buf_[0].bytes + (has_mtp ? gdn_s_buf_[1].bytes : 0ULL);
        const uint64_t scr_b    = scratch_buf_.bytes + packed_fused_buf_.bytes;
        const uint64_t arena_b  = arena_.arena_bytes();
        const uint64_t total_b  = pinned_b + mtp_b + shared_b + gdn_b + scr_b + arena_b;
        std::fprintf(stderr,
                     "[qwen4_vram] pinned=%.1f mtp=%.1f shared=%.1f gdn=%.1f scratch+fused=%.1f arena=%.1f "
                     "total_vram_mib=%.1f (budget=%.1f, vram_total=%.1f)\n",
                     pinned_b * inv_mib, mtp_b * inv_mib, shared_b * inv_mib,
                     gdn_b * inv_mib, scr_b * inv_mib, arena_b * inv_mib,
                     total_b * inv_mib, effective_vram_budget * inv_mib, sysfs_vram * inv_mib);
    }

    // 3. Load Hot 4.5-bpw VRAM experts (HQ-3 boundary + imatrix interior) & Cold 3.5-bpw RAM experts
    st = load_experts_into_vram_and_ram(params, err);
    if (!is_ok(st)) { shutdown(); return st; }

    // 4. Initialize Wayland PromoPrefetchController & Headless TinyLFU Controller
    PromoPrefetchConfig pcfg{};
    pcfg.wayland_mode              = is_wayland;
    pcfg.resskip_enabled           = cfg_.resskip_enabled;
    pcfg.resskip_thresh            = cfg_.resskip_thresh;
    pcfg.num_layers                = q4k_.header().num_layers;
    pcfg.headless_lfu_enabled      = !is_wayland && cfg_.enable_headless_lfu_promo && !force_uniform_4p5_cpu_;
    pcfg.headless_lfu_cadence      = cfg_.lfu_promo_cadence;
    pcfg.headless_lfu_max_swaps    = cfg_.lfu_max_swaps;
    pcfg.headless_lfu_age_period   = cfg_.lfu_age_period;
    pcfg.headless_lfu_boot_prior   = kHeadlessLfuDefaultBootPrior;
    pcfg.allow_nvme_promo_headless = cfg_.allow_nvme_promo_headless;
    // Slice 5 / Slice 6: Include active elastic VRAM slots in the LFU hot-slot pool,
    // and inform PromoPrefetchController of base_hot_expert_slot_count so elastic-mode LFU
    // restricts fast victims to elastic shadow slots (ZERO D2H copy!).
    promo_.weighted = params.stall_weighted_lfu;
    promo_.init(pcfg, arena_.hot_expert_slot_count());
    promo_.set_base_vram_hot_slots(arena_.base_hot_expert_slot_count());
    headless_lfu_swaps_.clear();
    headless_lfu_swaps_.reserve(kHeadlessLfuMaxSwapsCap);
    staged_route_active_m_ = 0u;
    lfu_observe_ms_total_  = 0.0;
    lfu_observe_calls_     = 0ULL;

    rebar_.set_watchdog_timeout_us(cfg_.moe_watchdog_us);
    initialized_ = true;
    st = reset_sequence(err);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    // Snapshot steady-state baseline AFTER all weights & cold RAM pools are loaded (#33 #4)
    shader_dir_   = params.shader_dir.empty() ? std::string(QWEN4_SHADER_DIR) : params.shader_dir;
    isa_dump_dir_ = params.isa_dump_dir;
    init_meminfo_ = sample_meminfo();
    init_majflt_  = query_major_faults();
    return Q4Status::OK;
}

Q4Status DecodeScheduler::load_weights_and_bind_bdas(const DecodeSchedulerInitParams& params, std::string* err) {
    const auto& hdr = q4k_.header();
    const bool has_mtp = (cfg_.mtp_depth > 0u) && (hdr.mtp_head_bytes > 0ULL);

    // Helper: upstream modeling_qwen4_moe.py:1439-1441 stores q_proj [8192, K] as per-head
    // interleaved [Q_h0(256), gate_h0(256), ..., Q_h15(256), gate_h15(256)]. De-interleave
    // rows in-place into [Q_h0..15(4096), gate_h0..15(4096)] before VRAM upload (0 B extra VRAM).
    auto deinterleave_q_proj = [](uint8_t* mat, size_t row_bytes) {
        std::vector<uint8_t> tmp(8192u * row_bytes);
        for (uint32_t h = 0u; h < kQsaQHeads; ++h) {
            const uint8_t* src_q = mat + (static_cast<size_t>(h) * 512u) * row_bytes;
            const uint8_t* src_g = mat + (static_cast<size_t>(h) * 512u + 256u) * row_bytes;
            uint8_t* dst_q       = tmp.data() + (static_cast<size_t>(h) * 256u) * row_bytes;
            uint8_t* dst_g       = tmp.data() + (4096u + static_cast<size_t>(h) * 256u) * row_bytes;
            std::memcpy(dst_q, src_q, 256u * row_bytes);
            std::memcpy(dst_g, src_g, 256u * row_bytes);
        }
        std::memcpy(mat, tmp.data(), tmp.size());
    };

    // Helper: stream a 4 KiB-aligned .q4k section to VRAM in <= 64 MiB chunks (zero 1.5 GiB RSS spike!).
    auto stream_section_to_vram = [&](uint64_t file_off, uint64_t section_bytes, VkBuffer dst_buf) -> Q4Status {
        const size_t chunk_cap = static_cast<size_t>(kGttStagingHalfBytes); // 64 MiB
        void* chunk_raw = nullptr;
        if (posix_memalign(&chunk_raw, kPageAlignBytes, chunk_cap) != 0 || chunk_raw == nullptr) {
            if (err) *err = "posix_memalign(64 MiB) failed for section streaming";
            return Q4Status::OUT_OF_MEMORY;
        }
        uint64_t done = 0ULL;
        while (done < section_bytes) {
            const size_t raw_chunk = static_cast<size_t>(std::min<uint64_t>(section_bytes - done, chunk_cap));
            const size_t aligned_chunk = static_cast<size_t>(align_up_u64(raw_chunk, kPageAlignBytes));
            Q4Status rst = q4k_.pread_direct_aligned(file_off + done, chunk_raw, aligned_chunk, err);
            if (!is_ok(rst)) {
                std::free(chunk_raw);
                return rst;
            }
            rst = upload_to_vram(chunk_raw, raw_chunk, dst_buf, done, err);
            if (!is_ok(rst)) {
                std::free(chunk_raw);
                return rst;
            }
            done += raw_chunk;
        }
        std::free(chunk_raw);
        return Q4Status::OK;
    };

    // Helper: de-interleave one q_proj (nib or scl) directly from .q4k and overwrite its VRAM range (<= 8 MiB temp).
    auto patch_q_proj_deinterleaved = [&](const Q4kDenseTensorDesc& d, size_t row_bytes, VkBuffer dst_buf) -> Q4Status {
        std::vector<uint8_t> buf(static_cast<size_t>(d.byte_size));
        Q4Status rst = q4k_.read_dense_tensor(d, buf.data(), buf.size(), false, err);
        if (!is_ok(rst)) return rst;
        deinterleave_q_proj(buf.data(), row_bytes);
        return upload_to_vram(buf.data(), buf.size(), dst_buf, d.section_rel_offset, err);
    };

    // Allocate & stream PINNED_STATIC in 64 MiB chunks
    Q4Status st = create_vram_buf(hdr.pinned_static_bytes, 0u, &pinned_static_buf_, err);
    if (!is_ok(st)) return st;

    st = stream_section_to_vram(hdr.pinned_static_offset, hdr.pinned_static_bytes, pinned_static_buf_.buf);
    if (!is_ok(st)) return st;

    for (const auto& d : q4k_.dense_manifest()) {
        if (d.residency == static_cast<uint8_t>(Q4kDenseResidency::PINNED_STATIC) &&
            d.layer_id < kNumLayers) {
            if (d.sub_idx == Q4K_SUB_QSA_Q_PROJ_NIB && d.byte_size == 8192ULL * 1024ULL) {
                st = patch_q_proj_deinterleaved(d, 1024u, pinned_static_buf_.buf);
                if (!is_ok(st)) return st;
            } else if (d.sub_idx == Q4K_SUB_QSA_Q_PROJ_NIB && d.byte_size == 8192ULL * 2048ULL) {
                st = patch_q_proj_deinterleaved(d, 2048u, pinned_static_buf_.buf);
                if (!is_ok(st)) return st;
            } else if (d.sub_idx == Q4K_SUB_QSA_Q_PROJ_SCL && d.byte_size == 8192ULL * 128ULL) {
                st = patch_q_proj_deinterleaved(d, 128u, pinned_static_buf_.buf);
                if (!is_ok(st)) return st;
            }
        }
    }

    // Allocate & stream MTP_HEAD in 64 MiB chunks if enabled
    if (has_mtp) {
        st = create_vram_buf(hdr.mtp_head_bytes, 0u, &mtp_head_buf_, err);
        if (!is_ok(st)) return st;

        st = stream_section_to_vram(hdr.mtp_head_offset, hdr.mtp_head_bytes, mtp_head_buf_.buf);
        if (!is_ok(st)) return st;

        for (const auto& d : q4k_.dense_manifest()) {
            if (d.residency == static_cast<uint8_t>(Q4kDenseResidency::MTP_HEAD) &&
                d.layer_id == kQ4kMtpLayerId) {
                if (d.sub_idx == Q4K_MTP_QSA_Q_PROJ_NIB && d.byte_size == 8192ULL * 1024ULL) {
                    st = patch_q_proj_deinterleaved(d, 1024u, mtp_head_buf_.buf);
                    if (!is_ok(st)) return st;
                } else if (d.sub_idx == Q4K_MTP_QSA_Q_PROJ_NIB && d.byte_size == 8192ULL * 2048ULL) {
                    st = patch_q_proj_deinterleaved(d, 2048u, mtp_head_buf_.buf);
                    if (!is_ok(st)) return st;
                } else if (d.sub_idx == Q4K_MTP_QSA_Q_PROJ_SCL && d.byte_size == 8192ULL * 128ULL) {
                    st = patch_q_proj_deinterleaved(d, 128u, mtp_head_buf_.buf);
                    if (!is_ok(st)) return st;
                }
            }
        }

        // Slice 6 Part B: Layer-10 MTP QSA KV & FP8 indexer slabs now reside inside the unified
        // bidirectional VramArena (11 QSA layers page-major), so mtp_qsa_kv_buf_ / mtp_qsa_idx_buf_
        // remain unused (0 extra static VRAM).
    }

    // Load host FP16 token embedding table (970 MiB)
    if (hdr.embed_table_bytes > 0ULL) {
        const size_t aligned_sz = static_cast<size_t>(align_up_u64(hdr.embed_table_bytes, kPageAlignBytes));
        void* raw_emb = nullptr;
        if (posix_memalign(&raw_emb, kPageAlignBytes, aligned_sz) != 0 || raw_emb == nullptr) {
            if (err) *err = "posix_memalign failed for HOST_RAM_EMBED";
            return Q4Status::OUT_OF_MEMORY;
        }
        st = q4k_.read_embed_table(raw_emb, aligned_sz, err);
        if (!is_ok(st)) {
            std::free(raw_emb);
            return st;
        }
        embed_table_       = static_cast<uint16_t*>(raw_emb);
        embed_table_bytes_ = hdr.embed_table_bytes;
    }

    // Bind all Q4kDenseTensorDesc entries 1:1 into Q4ModelWeightBdas
    weights_ = {};
    weights_.vram_expert_pool_base_bda = arena_.base_bda();

    const uint64_t p_base = pinned_static_buf_.bda;
    const uint64_t m_base = mtp_head_buf_.bda;

    // Collect shared expert descriptors so we can pack them into contiguous Q4Nvfp4ExpertSlots
    struct SharedDescs {
        const Q4kDenseTensorDesc* gate_nib = nullptr;
        const Q4kDenseTensorDesc* gate_scl = nullptr;
        const Q4kDenseTensorDesc* up_nib   = nullptr;
        const Q4kDenseTensorDesc* up_scl   = nullptr;
        const Q4kDenseTensorDesc* down_nib = nullptr;
        const Q4kDenseTensorDesc* down_scl = nullptr;
    };
    std::array<SharedDescs, kNumLayers + 1u> shared_descs{};

    for (const auto& d : q4k_.dense_manifest()) {
        const float ts    = q4k_effective_tensor_scale(d.tensor_scale);
        const bool  is_q8 = (d.dtype == static_cast<uint8_t>(Q4kDenseDtype::Q8_0_INT8));
        if (d.residency == static_cast<uint8_t>(Q4kDenseResidency::PINNED_STATIC)) {
            const uint64_t addr = p_base + d.section_rel_offset;
            if (d.layer_id == kQ4kGlobalLayerId) {
                switch (d.sub_idx) {
                    case Q4K_GLOBAL_LM_HEAD_Q8_INT8:    weights_.global.lm_head_q8_int8    = addr; break;
                    case Q4K_GLOBAL_LM_HEAD_Q8_FP16SCL: weights_.global.lm_head_q8_fp16scl = addr; break;
                    case Q4K_GLOBAL_FINAL_HC_WDOWN_NIB: weights_.global.final_hc_wdown_nib = addr; weights_.global.final_hc_wdown_tensor_scale = ts; weights_.global.final_hc_wdown_is_q8 = is_q8; break;
                    case Q4K_GLOBAL_FINAL_HC_WDOWN_SCL: weights_.global.final_hc_wdown_scl = addr; break;
                    case Q4K_GLOBAL_FINAL_HC_WUP_NIB:   weights_.global.final_hc_wup_nib   = addr; weights_.global.final_hc_wup_tensor_scale   = ts; weights_.global.final_hc_wup_is_q8   = is_q8; break;
                    case Q4K_GLOBAL_FINAL_HC_WUP_SCL:   weights_.global.final_hc_wup_scl   = addr; break;
                    case Q4K_GLOBAL_FINAL_HC_NORM_FP32: weights_.global.final_hc_norm_fp32 = addr; break;
                    default: break;
                }
            } else if (d.layer_id < kNumLayers) {
                auto& lw = weights_.layers[d.layer_id];
                auto& sd = shared_descs[d.layer_id];
                switch (d.sub_idx) {
                    case Q4K_SUB_ROUTER_GATE_FP16:        lw.router_gate_fp16     = addr; break;
                    case Q4K_SUB_ATTN_HC_WDOWN_NIB:       lw.attn_hc_wdown_nib    = addr; lw.attn_hc_wdown_tensor_scale = ts; lw.attn_hc_wdown_is_q8 = is_q8; break;
                    case Q4K_SUB_ATTN_HC_WDOWN_SCL:       lw.attn_hc_wdown_scl    = addr; break;
                    case Q4K_SUB_ATTN_HC_WUP_NIB:         lw.attn_hc_wup_nib      = addr; lw.attn_hc_wup_tensor_scale   = ts; lw.attn_hc_wup_is_q8   = is_q8; break;
                    case Q4K_SUB_ATTN_HC_WUP_SCL:         lw.attn_hc_wup_scl      = addr; break;
                    case Q4K_SUB_ATTN_HC_NORM_FP32:       lw.attn_hc_norm_fp32    = addr; break;
                    case Q4K_SUB_ATTN_HC_INJECT_FP16:     lw.attn_hc_inject_fp16  = addr; break;
                    case Q4K_SUB_MLP_HC_WDOWN_NIB:        lw.mlp_hc_wdown_nib     = addr; lw.mlp_hc_wdown_tensor_scale  = ts; lw.mlp_hc_wdown_is_q8  = is_q8; break;
                    case Q4K_SUB_MLP_HC_WDOWN_SCL:        lw.mlp_hc_wdown_scl     = addr; break;
                    case Q4K_SUB_MLP_HC_WUP_NIB:          lw.mlp_hc_wup_nib       = addr; lw.mlp_hc_wup_tensor_scale    = ts; lw.mlp_hc_wup_is_q8    = is_q8; break;
                    case Q4K_SUB_MLP_HC_WUP_SCL:          lw.mlp_hc_wup_scl       = addr; break;
                    case Q4K_SUB_MLP_HC_NORM_FP32:        lw.mlp_hc_norm_fp32     = addr; break;
                    case Q4K_SUB_MLP_HC_INJECT_FP16:      lw.mlp_hc_inject_fp16   = addr; break;
                    case Q4K_SUB_SHARED_GATE_NIB:         lw.shared_gate_nib = addr; lw.shared_gate_tensor_scale = ts; lw.shared_expert_is_q8 = is_q8; sd.gate_nib = &d; break;
                    case Q4K_SUB_SHARED_GATE_SCL:         lw.shared_gate_scl = addr; sd.gate_scl = &d; break;
                    case Q4K_SUB_SHARED_UP_NIB:           lw.shared_up_nib   = addr; lw.shared_up_tensor_scale   = ts; sd.up_nib   = &d; break;
                    case Q4K_SUB_SHARED_UP_SCL:           lw.shared_up_scl   = addr; sd.up_scl   = &d; break;
                    case Q4K_SUB_SHARED_DOWN_NIB:         lw.shared_down_nib = addr; lw.shared_down_tensor_scale = ts; sd.down_nib = &d; break;
                    case Q4K_SUB_SHARED_DOWN_SCL:         lw.shared_down_scl = addr; sd.down_scl = &d; break;
                    case Q4K_SUB_SHARED_EXPERT_GATE_FP32: lw.shared_expert_gate   = addr; break;
                    case Q4K_SUB_GDN_INPROJ_QKV_NIB:      lw.gdn_inproj_qkv_nib   = addr; lw.gdn_inproj_qkv_tensor_scale = ts; lw.gdn_inproj_qkv_is_q8 = is_q8; break;
                    case Q4K_SUB_GDN_INPROJ_QKV_SCL:      lw.gdn_inproj_qkv_scl   = addr; break;
                    case Q4K_SUB_GDN_INPROJ_Z_NIB:        lw.gdn_inproj_z_nib     = addr; lw.gdn_inproj_z_tensor_scale   = ts; lw.gdn_inproj_z_is_q8   = is_q8; break;
                    case Q4K_SUB_GDN_INPROJ_Z_SCL:        lw.gdn_inproj_z_scl     = addr; break;
                    case Q4K_SUB_GDN_OUT_PROJ_NIB:        lw.gdn_out_proj_nib     = addr; lw.gdn_out_proj_tensor_scale   = ts; lw.gdn_out_proj_is_q8   = is_q8; break;
                    case Q4K_SUB_GDN_OUT_PROJ_SCL:        lw.gdn_out_proj_scl     = addr; break;
                    case Q4K_SUB_GDN_INPROJ_A_FP16:       lw.gdn_inproj_a_fp16    = addr; break;
                    case Q4K_SUB_GDN_INPROJ_B_FP16:       lw.gdn_inproj_b_fp16    = addr; break;
                    case Q4K_SUB_GDN_CONV1D_FP32:         lw.gdn_conv1d_fp32      = addr; break;
                    case Q4K_SUB_GDN_A_LOG_FP32:          lw.gdn_a_log_fp32       = addr; break;
                    case Q4K_SUB_GDN_DT_BIAS_FP32:        lw.gdn_dt_bias_fp32     = addr; break;
                    case Q4K_SUB_GDN_NORM_FP32:           lw.gdn_norm_fp32        = addr; break;
                    case Q4K_SUB_QSA_Q_PROJ_NIB:          lw.qsa_q_proj_nib       = addr; lw.qsa_q_proj_tensor_scale     = ts; lw.qsa_q_proj_is_q8     = is_q8; break;
                    case Q4K_SUB_QSA_Q_PROJ_SCL:          lw.qsa_q_proj_scl       = addr; break;
                    case Q4K_SUB_QSA_K_PROJ_NIB:          lw.qsa_k_proj_nib       = addr; lw.qsa_k_proj_tensor_scale     = ts; lw.qsa_k_proj_is_q8     = is_q8; break;
                    case Q4K_SUB_QSA_K_PROJ_SCL:          lw.qsa_k_proj_scl       = addr; break;
                    case Q4K_SUB_QSA_V_PROJ_NIB:          lw.qsa_v_proj_nib       = addr; lw.qsa_v_proj_tensor_scale     = ts; lw.qsa_v_proj_is_q8     = is_q8; break;
                    case Q4K_SUB_QSA_V_PROJ_SCL:          lw.qsa_v_proj_scl       = addr; break;
                    case Q4K_SUB_QSA_O_PROJ_NIB:          lw.qsa_o_proj_nib       = addr; lw.qsa_o_proj_tensor_scale     = ts; lw.qsa_o_proj_is_q8     = is_q8; break;
                    case Q4K_SUB_QSA_O_PROJ_SCL:          lw.qsa_o_proj_scl       = addr; break;
                    case Q4K_SUB_QSA_IDX_QK_NIB:          lw.qsa_idx_qk_nib       = addr; lw.qsa_idx_qk_tensor_scale     = ts; lw.qsa_idx_qk_is_q8     = is_q8; break;
                    case Q4K_SUB_QSA_IDX_QK_SCL:          lw.qsa_idx_qk_scl       = addr; break;
                    case Q4K_SUB_QSA_Q_NORM_FP32:         lw.qsa_q_norm_fp32      = addr; break;
                    case Q4K_SUB_QSA_K_NORM_FP32:         lw.qsa_k_norm_fp32      = addr; break;
                    case Q4K_SUB_QSA_IDX_QNORM_FP32:      lw.qsa_idx_qnorm_fp32   = addr; break;
                    case Q4K_SUB_QSA_IDX_KNORM_FP32:      lw.qsa_idx_knorm_fp32   = addr; break;
                    case Q4K_SUB_PLE_KEY_PROJ_NIB:        lw.ple_key_proj_nib     = addr; lw.ple_key_proj_tensor_scale   = ts; lw.ple_key_proj_is_q8   = is_q8; break;
                    case Q4K_SUB_PLE_KEY_PROJ_SCL:        lw.ple_key_proj_scl     = addr; break;
                    case Q4K_SUB_PLE_VAL_PROJ_NIB:        lw.ple_val_proj_nib     = addr; lw.ple_val_proj_tensor_scale   = ts; lw.ple_val_proj_is_q8   = is_q8; break;
                    case Q4K_SUB_PLE_VAL_PROJ_SCL:        lw.ple_val_proj_scl     = addr; break;
                    case Q4K_SUB_PLE_CONV1D_FP32:         lw.ple_conv1d_fp32      = addr; break;
                    case Q4K_SUB_PLE_NORM_KEY_FP32:       lw.ple_norm_key_fp32    = addr; break;
                    case Q4K_SUB_PLE_NORM_QUERY_FP32:     lw.ple_norm_query_fp32  = addr; break;
                    case Q4K_SUB_PLE_NORM_CONV_FP32:      lw.ple_norm_conv_fp32   = addr; break;
                    default: break;
                }
            }
        } else if (has_mtp && d.residency == static_cast<uint8_t>(Q4kDenseResidency::MTP_HEAD) &&
                   d.layer_id == kQ4kMtpLayerId) {
            const uint64_t addr = m_base + d.section_rel_offset;
            auto& mw = weights_.mtp;
            auto& sd = shared_descs[kNumLayers];
            switch (d.sub_idx) {
                case Q4K_MTP_PRE_FC_NORM_EMBED_FP32:  mw.pre_fc_norm_embed_fp32  = addr; break;
                case Q4K_MTP_PRE_FC_NORM_HIDDEN_FP32: mw.pre_fc_norm_hidden_fp32 = addr; break;
                case Q4K_MTP_FC_EMBED_NIB:            mw.fc_embed_nib            = addr; mw.fc_embed_tensor_scale       = ts; mw.fc_embed_is_q8       = is_q8; break;
                case Q4K_MTP_FC_EMBED_SCL:            mw.fc_embed_scl            = addr; break;
                case Q4K_MTP_FC_HIDDEN_NIB:           mw.fc_hidden_nib           = addr; mw.fc_hidden_tensor_scale      = ts; mw.fc_hidden_is_q8      = is_q8; break;
                case Q4K_MTP_FC_HIDDEN_SCL:           mw.fc_hidden_scl           = addr; break;
                case Q4K_MTP_FINAL_HC_WDOWN_NIB:      mw.final_hc_wdown_nib      = addr; mw.final_hc_wdown_tensor_scale = ts; mw.final_hc_wdown_is_q8 = is_q8; break;
                case Q4K_MTP_FINAL_HC_WDOWN_SCL:      mw.final_hc_wdown_scl      = addr; break;
                case Q4K_MTP_FINAL_HC_WUP_NIB:        mw.final_hc_wup_nib        = addr; mw.final_hc_wup_tensor_scale   = ts; mw.final_hc_wup_is_q8   = is_q8; break;
                case Q4K_MTP_FINAL_HC_WUP_SCL:        mw.final_hc_wup_scl        = addr; break;
                case Q4K_MTP_FINAL_HC_NORM_FP32:      mw.final_hc_norm_fp32      = addr; break;
                case Q4K_MTP_ATTN_HC_WDOWN_NIB:       mw.attn_hc_wdown_nib       = addr; mw.attn_hc_wdown_tensor_scale  = ts; mw.attn_hc_wdown_is_q8  = is_q8; break;
                case Q4K_MTP_ATTN_HC_WDOWN_SCL:       mw.attn_hc_wdown_scl       = addr; break;
                case Q4K_MTP_ATTN_HC_WUP_NIB:         mw.attn_hc_wup_nib         = addr; mw.attn_hc_wup_tensor_scale    = ts; mw.attn_hc_wup_is_q8    = is_q8; break;
                case Q4K_MTP_ATTN_HC_WUP_SCL:         mw.attn_hc_wup_scl         = addr; break;
                case Q4K_MTP_ATTN_HC_NORM_FP32:       mw.attn_hc_norm_fp32       = addr; break;
                case Q4K_MTP_ATTN_HC_INJECT_FP16:     mw.attn_hc_inject_fp16     = addr; break;
                case Q4K_MTP_MLP_HC_WDOWN_NIB:        mw.mlp_hc_wdown_nib        = addr; mw.mlp_hc_wdown_tensor_scale   = ts; mw.mlp_hc_wdown_is_q8   = is_q8; break;
                case Q4K_MTP_MLP_HC_WDOWN_SCL:        mw.mlp_hc_wdown_scl        = addr; break;
                case Q4K_MTP_MLP_HC_WUP_NIB:          mw.mlp_hc_wup_nib          = addr; mw.mlp_hc_wup_tensor_scale     = ts; mw.mlp_hc_wup_is_q8     = is_q8; break;
                case Q4K_MTP_MLP_HC_WUP_SCL:          mw.mlp_hc_wup_scl          = addr; break;
                case Q4K_MTP_MLP_HC_NORM_FP32:        mw.mlp_hc_norm_fp32        = addr; break;
                case Q4K_MTP_MLP_HC_INJECT_FP16:      mw.mlp_hc_inject_fp16      = addr; break;
                case Q4K_MTP_QSA_Q_PROJ_NIB:          mw.qsa_q_proj_nib          = addr; mw.qsa_q_proj_tensor_scale     = ts; mw.qsa_q_proj_is_q8     = is_q8; break;
                case Q4K_MTP_QSA_Q_PROJ_SCL:          mw.qsa_q_proj_scl          = addr; break;
                case Q4K_MTP_QSA_K_PROJ_NIB:          mw.qsa_k_proj_nib          = addr; mw.qsa_k_proj_tensor_scale     = ts; mw.qsa_k_proj_is_q8     = is_q8; break;
                case Q4K_MTP_QSA_K_PROJ_SCL:          mw.qsa_k_proj_scl          = addr; break;
                case Q4K_MTP_QSA_V_PROJ_NIB:          mw.qsa_v_proj_nib          = addr; mw.qsa_v_proj_tensor_scale     = ts; mw.qsa_v_proj_is_q8     = is_q8; break;
                case Q4K_MTP_QSA_V_PROJ_SCL:          mw.qsa_v_proj_scl          = addr; break;
                case Q4K_MTP_QSA_O_PROJ_NIB:          mw.qsa_o_proj_nib          = addr; mw.qsa_o_proj_tensor_scale     = ts; mw.qsa_o_proj_is_q8     = is_q8; break;
                case Q4K_MTP_QSA_O_PROJ_SCL:          mw.qsa_o_proj_scl          = addr; break;
                case Q4K_MTP_QSA_IDX_QK_NIB:          mw.qsa_idx_qk_nib          = addr; mw.qsa_idx_qk_tensor_scale     = ts; mw.qsa_idx_qk_is_q8     = is_q8; break;
                case Q4K_MTP_QSA_IDX_QK_SCL:          mw.qsa_idx_qk_scl          = addr; break;
                case Q4K_MTP_QSA_Q_NORM_FP32:         mw.qsa_q_norm_fp32         = addr; break;
                case Q4K_MTP_QSA_K_NORM_FP32:         mw.qsa_k_norm_fp32         = addr; break;
                case Q4K_MTP_QSA_IDX_QNORM_FP32:      mw.qsa_idx_qnorm_fp32      = addr; break;
                case Q4K_MTP_QSA_IDX_KNORM_FP32:      mw.qsa_idx_knorm_fp32      = addr; break;
                case Q4K_MTP_ROUTER_GATE_FP16:        mw.router_gate_fp16        = addr; break;
                case Q4K_MTP_SHARED_GATE_NIB:         mw.shared_gate_nib = addr; mw.shared_gate_tensor_scale = ts; mw.shared_expert_is_q8 = is_q8; sd.gate_nib = &d; break;
                case Q4K_MTP_SHARED_GATE_SCL:         mw.shared_gate_scl = addr; sd.gate_scl = &d; break;
                case Q4K_MTP_SHARED_UP_NIB:           mw.shared_up_nib   = addr; mw.shared_up_tensor_scale   = ts; sd.up_nib   = &d; break;
                case Q4K_MTP_SHARED_UP_SCL:           mw.shared_up_scl   = addr; sd.up_scl   = &d; break;
                case Q4K_MTP_SHARED_DOWN_NIB:         mw.shared_down_nib = addr; mw.shared_down_tensor_scale = ts; sd.down_nib = &d; break;
                case Q4K_MTP_SHARED_DOWN_SCL:         mw.shared_down_scl = addr; sd.down_scl = &d; break;
                case Q4K_MTP_SHARED_EXPERT_GATE_FP32: mw.shared_expert_gate      = addr; break;
                case Q4K_MTP_ROUTED_EXPERTS_SLOTS:    mw.routed_experts_base_bda = addr; break;
                default: break;
            }
        }
    }

    // Pack only NVFP4 shared experts into contiguous Q4Nvfp4ExpertSlots.
    // Q8_0_BLK32 shared experts read directly from PINNED_STATIC / MTP_HEAD with zero copy!
    const uint32_t total_shared = hdr.num_layers + (has_mtp ? 1u : 0u);
    uint32_t nvfp4_shared_count = 0u;
    for (uint32_t idx = 0u; idx < total_shared; ++idx) {
        const bool is_mtp_slot = (idx == hdr.num_layers);
        const bool is_q8_shared = is_mtp_slot ? weights_.mtp.shared_expert_is_q8
                                              : weights_.layers[idx].shared_expert_is_q8;
        if (!is_q8_shared) {
            ++nvfp4_shared_count;
        }
    }
    if (nvfp4_shared_count > 0u) {
        st = create_vram_buf(static_cast<uint64_t>(nvfp4_shared_count) * kSlot4p5Bytes, 0u, &shared_experts_buf_, err);
        if (!is_ok(st)) return st;

        auto* packed_slot = new Q4Nvfp4ExpertSlot();
        uint32_t packed_idx = 0u;
        for (uint32_t idx = 0u; idx < total_shared; ++idx) {
            const bool is_mtp_slot = (idx == hdr.num_layers);
            const bool is_q8_shared = is_mtp_slot ? weights_.mtp.shared_expert_is_q8
                                                  : weights_.layers[idx].shared_expert_is_q8;
            if (is_q8_shared) continue;

            const auto& sd = shared_descs[is_mtp_slot ? kNumLayers : idx];
            std::memset(packed_slot, 0, sizeof(Q4Nvfp4ExpertSlot));
            packed_slot->meta_tail.tensor_scale[0] = q4k_effective_tensor_scale(sd.gate_nib ? sd.gate_nib->tensor_scale : 0.0f);
            packed_slot->meta_tail.tensor_scale[1] = q4k_effective_tensor_scale(sd.up_nib   ? sd.up_nib->tensor_scale   : 0.0f);
            packed_slot->meta_tail.tensor_scale[2] = q4k_effective_tensor_scale(sd.down_nib ? sd.down_nib->tensor_scale : 0.0f);
            packed_slot->meta_tail.fmt_id          = static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW);

            if (sd.gate_nib && sd.gate_scl && sd.up_nib && sd.up_scl && sd.down_nib && sd.down_scl) {
                (void)q4k_.read_dense_tensor(*sd.gate_nib, packed_slot->gate_nib, sizeof(packed_slot->gate_nib), false);
                (void)q4k_.read_dense_tensor(*sd.up_nib,   packed_slot->up_nib,   sizeof(packed_slot->up_nib),   false);
                (void)q4k_.read_dense_tensor(*sd.down_nib, packed_slot->down_nib, sizeof(packed_slot->down_nib), false);
                (void)q4k_.read_dense_tensor(*sd.gate_scl, packed_slot->gate_scl, sizeof(packed_slot->gate_scl), false);
                (void)q4k_.read_dense_tensor(*sd.up_scl,   packed_slot->up_scl,   sizeof(packed_slot->up_scl),   false);
                (void)q4k_.read_dense_tensor(*sd.down_scl, packed_slot->down_scl, sizeof(packed_slot->down_scl), false);
            }

            const uint64_t dst_off = static_cast<uint64_t>(packed_idx) * kSlot4p5Bytes;
            st = upload_to_vram(packed_slot, sizeof(Q4Nvfp4ExpertSlot), shared_experts_buf_.buf, dst_off, err);
            if (!is_ok(st)) {
                delete packed_slot;
                return st;
            }
            if (is_mtp_slot) {
                weights_.mtp.shared_expert_slot_bda = shared_experts_buf_.bda + dst_off;
            } else {
                weights_.layers[idx].shared_expert_slot_bda = shared_experts_buf_.bda + dst_off;
            }
            ++packed_idx;
        }
        delete packed_slot;
    }

    // Pack small/fused contiguous tensors expected by 1C/1D shaders (< 19 MiB total):
    // - 30 GDN layers: in_proj_{a,b} [64, 2048] FP16 + {A_log, dt_bias} [64] FP32
    // - 11 QSA layers (0..9 + MTP): {q_norm[256], k_norm[256], q_idx_norm[128], k_idx_norm[128]} [768] FP32
    // - Entry-L1 PLE: {norm_key, norm_query, norm_conv} [3, 8192] FP32 + {key_proj, val_proj} nib/scl
    {
        auto find_desc = [&](uint8_t res, uint16_t lid, uint16_t sub) -> const Q4kDenseTensorDesc* {
            for (const auto& d : q4k_.dense_manifest()) {
                if (d.residency == res && d.layer_id == lid && d.sub_idx == sub) return &d;
            }
            return nullptr;
        };

        std::vector<uint8_t> host_fused;
        host_fused.reserve(20u * 1024u * 1024u);
        auto append_aligned = [&](size_t align) -> uint64_t {
            size_t aligned = (host_fused.size() + align - 1u) & ~(align - 1u);
            if (aligned > host_fused.size()) host_fused.resize(aligned, 0u);
            return static_cast<uint64_t>(host_fused.size());
        };
        auto append_desc = [&](const Q4kDenseTensorDesc* d, size_t expected_bytes) {
            const size_t pos = host_fused.size();
            host_fused.resize(pos + expected_bytes, 0u);
            if (d != nullptr && d->byte_size >= expected_bytes) {
                (void)q4k_.read_dense_tensor(*d, host_fused.data() + pos, expected_bytes, false);
            }
        };

        const uint8_t kPin = static_cast<uint8_t>(Q4kDenseResidency::PINNED_STATIC);
        const uint8_t kMtp = static_cast<uint8_t>(Q4kDenseResidency::MTP_HEAD);

        struct PatchRef { uint64_t* field; uint64_t off; };
        std::vector<PatchRef> patches;

        for (uint32_t l = 0u; l < hdr.num_layers; ++l) {
            const bool is_qsa = ((hdr.layer_types_mask >> l) & 1ULL) != 0ULL;
            if (!is_qsa) {
                const uint64_t ba_off = append_aligned(64u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_GDN_INPROJ_A_FP16), 32u * kHiddenDim * 2u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_GDN_INPROJ_B_FP16), 32u * kHiddenDim * 2u);
                patches.push_back({&weights_.layers[l].gdn_inproj_a_fp16, ba_off});

                const uint64_t alog_off = append_aligned(64u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_GDN_A_LOG_FP32), 32u * 4u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_GDN_DT_BIAS_FP32), 32u * 4u);
                patches.push_back({&weights_.layers[l].gdn_a_log_fp32, alog_off});
            } else {
                const uint64_t qn_off = append_aligned(64u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_QSA_Q_NORM_FP32), 256u * 4u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_QSA_K_NORM_FP32), 256u * 4u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_QSA_IDX_QNORM_FP32), 128u * 4u);
                append_desc(find_desc(kPin, static_cast<uint16_t>(l), Q4K_SUB_QSA_IDX_KNORM_FP32), 128u * 4u);
                patches.push_back({&weights_.layers[l].qsa_q_norm_fp32, qn_off});
            }
        }

        // Entry-L1 PLE packed norms [3, 8192] + fused W_KV_eng nib [10240, 1024] & scl [10240, 128]
        if (hdr.num_layers > 1u && ((hdr.ple_layer_mask >> 1u) & 1ULL) != 0ULL) {
            const uint64_t ple_n_off = append_aligned(64u);
            append_desc(find_desc(kPin, 1u, Q4K_SUB_PLE_NORM_KEY_FP32),   8192u * 4u);
            append_desc(find_desc(kPin, 1u, Q4K_SUB_PLE_NORM_QUERY_FP32), 8192u * 4u);
            append_desc(find_desc(kPin, 1u, Q4K_SUB_PLE_NORM_CONV_FP32),  8192u * 4u);
            patches.push_back({&weights_.layers[1].ple_norm_key_fp32, ple_n_off});

            if (!weights_.layers[1].ple_key_proj_is_q8 && !weights_.layers[1].ple_val_proj_is_q8) {
                const uint64_t ple_nib_off = append_aligned(256u);
                append_desc(find_desc(kPin, 1u, Q4K_SUB_PLE_KEY_PROJ_NIB), 8192u * 1024u);
                append_desc(find_desc(kPin, 1u, Q4K_SUB_PLE_VAL_PROJ_NIB), 2048u * 1024u);
                patches.push_back({&weights_.layers[1].ple_key_proj_nib, ple_nib_off});

                const uint64_t ple_scl_off = append_aligned(256u);
                append_desc(find_desc(kPin, 1u, Q4K_SUB_PLE_KEY_PROJ_SCL), 8192u * 128u);
                append_desc(find_desc(kPin, 1u, Q4K_SUB_PLE_VAL_PROJ_SCL), 2048u * 128u);
                patches.push_back({&weights_.layers[1].ple_key_proj_scl, ple_scl_off});
            }
        }

        if (has_mtp) {
            const uint64_t mqn_off = append_aligned(64u);
            append_desc(find_desc(kMtp, kQ4kMtpLayerId, Q4K_MTP_QSA_Q_NORM_FP32), 256u * 4u);
            append_desc(find_desc(kMtp, kQ4kMtpLayerId, Q4K_MTP_QSA_K_NORM_FP32), 256u * 4u);
            append_desc(find_desc(kMtp, kQ4kMtpLayerId, Q4K_MTP_QSA_IDX_QNORM_FP32), 128u * 4u);
            append_desc(find_desc(kMtp, kQ4kMtpLayerId, Q4K_MTP_QSA_IDX_KNORM_FP32), 128u * 4u);
            patches.push_back({&weights_.mtp.qsa_q_norm_fp32, mqn_off});
        }

        if (!host_fused.empty()) {
            st = create_vram_buf(host_fused.size(), 0u, &packed_fused_buf_, err);
            if (!is_ok(st)) return st;
            st = upload_to_vram(host_fused.data(), host_fused.size(), packed_fused_buf_.buf, 0ULL, err);
            if (!is_ok(st)) return st;
            for (const auto& pr : patches) {
                *pr.field = packed_fused_buf_.bda + pr.off;
            }
        }
    }

    (void)params;
    return Q4Status::OK;
}

Q4Status DecodeScheduler::allocate_runtime_state_and_scratch(std::string* err) {
    const bool has_mtp = (cfg_.mtp_depth > 0u);

    // 1. GDN FP32 State (60.000 MiB; ping-pong 2x60 MiB for MTP)
    Q4Status st = create_vram_buf(kKvcGdnFp32StateBytes, 0u, &gdn_s_buf_[0], err);
    if (!is_ok(st)) return st;
    if (has_mtp) {
        st = create_vram_buf(kKvcGdnFp32StateBytes, 0u, &gdn_s_buf_[1], err);
        if (!is_ok(st)) return st;
    } else {
        gdn_s_buf_[1] = gdn_s_buf_[0];
    }

    // 2. Unaliased RUNTIME_SCRATCH_AND_IB (<= 24 MiB, with INDIRECT_BUFFER_BIT)
    uint64_t cur = 0ULL;
    auto alloc = [&](uint64_t sz) -> uint64_t {
        cur = align_up_u64(cur, kAlign256);
        uint64_t off = cur;
        cur += align_up_u64(sz, kAlign256);
        return off;
    };

    const uint64_t off_rt_state        = alloc(sizeof(Q4TokenRuntimeState));
    off_indirect_block_                = alloc(sizeof(Q4IndirectDispatchBlock));
    off_ert_mirror_                    = alloc(kErtTableBytes);

    // Persistent conv/PLE/QSA-tail ping-pong + replay buffers
    off_gdn_conv_[0]                   = alloc(kKvcGdnConv1dBytes);
    off_gdn_conv_[1]                   = alloc(kKvcGdnConv1dBytes);
    off_gdn_conv_rep_                  = alloc(kKvcGdnConv1dBytes);
    const uint64_t off_gdn_q_rep       = alloc(30ULL * 4ULL * kGdnVHeads * kGdnHeadDim * sizeof(float));
    const uint64_t off_gdn_k_rep       = alloc(30ULL * 4ULL * kGdnVHeads * kGdnHeadDim * sizeof(float));
    const uint64_t off_gdn_v_rep       = alloc(30ULL * 4ULL * kGdnVHeads * kGdnHeadDim * sizeof(float));
    const uint64_t off_gdn_dec_rep     = alloc(30ULL * 4ULL * kGdnVHeads * sizeof(float));
    const uint64_t off_gdn_bet_rep     = alloc(30ULL * 4ULL * kGdnVHeads * sizeof(float));

    off_ple_conv_[0]                   = alloc(kKvcEngramConv1dBytes);
    off_ple_conv_[1]                   = alloc(kKvcEngramConv1dBytes);
    off_ple_conv_rep_                  = alloc(3ULL * 8192ULL * sizeof(float));

    off_kv_page_table_                 = alloc(sizeof(Q4QsaKvPageBdaTable));
    off_idx_page_table_                = alloc(sizeof(Q4QsaIdxPageBdaTable));
    off_qsa_tail_[0]                   = alloc(kKvcQsaIdxTailBytes);
    off_qsa_tail_[1]                   = alloc(kKvcQsaIdxTailBytes);
    off_qsa_tail_rep_                  = alloc(kNumTotalQsaLayers * 3ULL * kIndexerHeadDim * sizeof(float));

    // Per-step activations & scratch
    const uint64_t off_x_stream        = alloc(4ULL * 4ULL * kHiddenDim * sizeof(float));
    off_x_stream_                      = off_x_stream;
    const uint64_t off_h_norm          = alloc((4ULL * 4ULL * kHiddenDim + 4ULL * 64ULL) * sizeof(float));
    const uint64_t off_hc_z256         = alloc(4ULL * kHcLowRank * sizeof(float));
    const uint64_t off_hc_wup_out      = alloc(4ULL * 4ULL * kHiddenDim * sizeof(float));
    const uint64_t off_hc_inj_attn     = alloc(4ULL * 4ULL * sizeof(float));
    const uint64_t off_hc_inj_mlp0     = alloc(4ULL * 4ULL * sizeof(float));
    const uint64_t off_hc_inj_mlp1     = alloc(4ULL * 4ULL * sizeof(float));
    const uint64_t off_hc_mixed        = alloc((4ULL * kHiddenDim + 4ULL * 64ULL) * sizeof(float));
    const uint64_t off_mixer_out       = alloc(4ULL * kHiddenDim * sizeof(float));

    const uint64_t off_gdn_qkv         = alloc(4ULL * 12288ULL * sizeof(float));
    const uint64_t off_gdn_z           = alloc(4ULL * 4096ULL * sizeof(float));
    const uint64_t off_gdn_a           = alloc(4ULL * 64ULL * sizeof(float));
    const uint64_t off_gdn_b           = alloc(4ULL * 32ULL * sizeof(float));
    const uint64_t off_gdn_conv_out    = alloc(4ULL * 8192ULL * sizeof(float));
    const uint64_t off_gdn_o           = alloc(4ULL * 4160ULL * sizeof(float)); // +64-float pad/tok breaks L0 aliasing

    const uint64_t off_qsa_q_gate      = alloc(4ULL * 9856ULL * sizeof(float));
    const uint64_t off_qsa_k           = alloc(4ULL * 512ULL * sizeof(float));
    const uint64_t off_qsa_v           = alloc(4ULL * 512ULL * sizeof(float));
    const uint64_t off_qsa_idx_qk      = alloc(4ULL * 640ULL * sizeof(float));
    const uint64_t off_qsa_q_rot       = alloc(4ULL * 16ULL * 256ULL * sizeof(float));
    const uint64_t off_qsa_idx_q_rot   = alloc(4ULL * 4ULL * 128ULL * sizeof(float));
    const uint64_t off_qsa_idx_scores  = alloc(4ULL * 66048ULL * sizeof(uint32_t));
    const uint64_t off_qsa_idx_hist    = alloc(4ULL * 2048ULL * sizeof(uint32_t));
    const uint64_t off_qsa_top512      = alloc(4ULL * 512ULL * sizeof(uint32_t));
    const uint64_t off_qsa_splitk_out  = alloc(4ULL * 16ULL * 64ULL * 256ULL * sizeof(float));
    const uint64_t off_qsa_splitk_lse  = alloc(4ULL * 16ULL * 64ULL * 2ULL * sizeof(float));
    const uint64_t off_qsa_attn_out    = alloc(4ULL * 4096ULL * sizeof(float));

    const uint64_t off_ple_x = alloc(4ULL * kHiddenDim * sizeof(float));
    const uint64_t off_ple_key         = alloc(4ULL * 10240ULL * sizeof(float));
    const uint64_t off_ple_val         = alloc(4ULL * 2048ULL * sizeof(float));

    const uint64_t off_rtr_logits      = alloc(4ULL * kExpertsPerLayer * sizeof(float));
    const uint64_t off_shared_gate     = alloc(4ULL * sizeof(float));
    const uint64_t off_rplan0          = alloc(sizeof(Q4RoutingPlan));
    const uint64_t off_rplan1          = alloc(sizeof(Q4RoutingPlan));
    const uint64_t off_moe_gu          = alloc(kRoutingTotalSlots * 4ULL * kMoeInterDim * sizeof(float));
    const uint64_t off_moe_down        = alloc(kRoutingTotalSlots * 4ULL * kHiddenDim * sizeof(float));

    const uint64_t off_h_final         = alloc((4ULL * kHiddenDim + 4ULL * 64ULL) * sizeof(float));
    off_lm_logits_                     = alloc(4ULL * kVocabSize * sizeof(float));
    const uint64_t off_lm_pvals        = alloc(8ULL * kLmHeadStage1Wgs * sizeof(float));
    const uint64_t off_lm_pids         = alloc(4ULL * kLmHeadStage1Wgs * sizeof(uint32_t));

    const uint64_t off_mtp_n_emb       = alloc(4ULL * kHiddenDim * sizeof(float));
    const uint64_t off_mtp_n_hid       = alloc(4ULL * 4ULL * kHiddenDim * sizeof(float));
    const uint64_t off_mtp_fc_emb      = alloc(4ULL * kHiddenDim * sizeof(float));
    const uint64_t off_mtp_fc_hid      = alloc(4ULL * kHiddenDim * sizeof(float));
    const uint64_t off_mtp_x           = alloc(4ULL * 4ULL * kHiddenDim * sizeof(float));
    off_draft_shortlist_               = alloc(static_cast<uint64_t>(kDraftShortlistMaxK) * sizeof(uint32_t));

    st = create_vram_buf(cur, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &scratch_buf_, err);
    if (!is_ok(st)) return st;

    const uint64_t sb = scratch_buf_.bda;
    draft_shortlist_bda_ = sb + off_draft_shortlist_;
    rt_bdas_ = {};
    rt_bdas_.rebar_bda              = rebar_.bda();
    rt_bdas_.ert_bda                = sb + off_ert_mirror_;
    rt_bdas_.runtime_state_bda      = sb + off_rt_state;
    rt_bdas_.indirect_block_bda     = sb + off_indirect_block_;
    rt_bdas_.indirect_block_buffer  = scratch_buf_.buf;
    rt_bdas_.indirect_block_offset  = off_indirect_block_;

    rt_bdas_.gdn_s_state_bda[0]     = gdn_s_buf_[0].bda;
    rt_bdas_.gdn_s_state_bda[1]     = gdn_s_buf_[1].bda;
    rt_bdas_.gdn_conv_state_bda[0]  = sb + off_gdn_conv_[0];
    rt_bdas_.gdn_conv_state_bda[1]  = sb + off_gdn_conv_[1];
    rt_bdas_.gdn_conv_replay_bda    = sb + off_gdn_conv_rep_;
    rt_bdas_.gdn_q_replay_bda       = sb + off_gdn_q_rep;
    rt_bdas_.gdn_k_replay_bda       = sb + off_gdn_k_rep;
    rt_bdas_.gdn_v_replay_bda       = sb + off_gdn_v_rep;
    rt_bdas_.gdn_decay_replay_bda   = sb + off_gdn_dec_rep;
    rt_bdas_.gdn_beta_replay_bda    = sb + off_gdn_bet_rep;

    rt_bdas_.ple_conv_state_bda[0]  = sb + off_ple_conv_[0];
    rt_bdas_.ple_conv_state_bda[1]  = sb + off_ple_conv_[1];
    rt_bdas_.ple_conv_replay_bda    = sb + off_ple_conv_rep_;

    rt_bdas_.qsa_kv_pool_bda        = arena_.kv_slab_bda(0u);
    rt_bdas_.qsa_idx_pool_bda       = arena_.idx_slab_bda(0u);
    rt_bdas_.qsa_kv_page_table_bda  = sb + off_kv_page_table_;
    rt_bdas_.qsa_idx_page_table_bda = sb + off_idx_page_table_;
    rt_bdas_.qsa_kv_page_table_stride  = kQsaKvMaxPagesPerLayer;
    rt_bdas_.qsa_idx_page_table_stride = kQsaIdxMaxPagesPerLayer;
    rt_bdas_.qsa_tail_state_bda[0]  = sb + off_qsa_tail_[0];
    rt_bdas_.qsa_tail_state_bda[1]  = sb + off_qsa_tail_[1];
    rt_bdas_.qsa_tail_replay_bda    = sb + off_qsa_tail_rep_;

    rt_bdas_.x_stream_bda           = sb + off_x_stream;
    rt_bdas_.h_norm_bda             = sb + off_h_norm;
    rt_bdas_.hc_z256_bda            = sb + off_hc_z256;
    rt_bdas_.hc_wup_out_bda         = sb + off_hc_wup_out;
    rt_bdas_.hc_inj_attn_bda        = sb + off_hc_inj_attn;
    rt_bdas_.hc_inj_mlp_bda[0]      = sb + off_hc_inj_mlp0;
    rt_bdas_.hc_inj_mlp_bda[1]      = sb + off_hc_inj_mlp1;
    rt_bdas_.hc_mixed_bda           = sb + off_hc_mixed;
    rt_bdas_.mixer_out_bda          = sb + off_mixer_out;

    rt_bdas_.gdn_qkv_bda            = sb + off_gdn_qkv;
    rt_bdas_.gdn_z_bda              = sb + off_gdn_z;
    rt_bdas_.gdn_a_bda              = sb + off_gdn_a;
    rt_bdas_.gdn_b_bda              = sb + off_gdn_b;
    rt_bdas_.gdn_conv_out_bda       = sb + off_gdn_conv_out;
    rt_bdas_.gdn_o_bda              = sb + off_gdn_o;

    rt_bdas_.qsa_q_gate_bda         = sb + off_qsa_q_gate;
    rt_bdas_.qsa_k_bda              = sb + off_qsa_k;
    rt_bdas_.qsa_v_bda              = sb + off_qsa_v;
    rt_bdas_.qsa_idx_qk_bda         = sb + off_qsa_idx_qk;
    rt_bdas_.qsa_q_rot_bda          = sb + off_qsa_q_rot;
    rt_bdas_.qsa_idx_q_rot_bda      = sb + off_qsa_idx_q_rot;
    rt_bdas_.qsa_idx_scores_bda     = sb + off_qsa_idx_scores;
    rt_bdas_.qsa_idx_hist_bda       = sb + off_qsa_idx_hist;
    rt_bdas_.qsa_top512_bda         = sb + off_qsa_top512;
    rt_bdas_.qsa_splitk_out_bda     = sb + off_qsa_splitk_out;
    rt_bdas_.qsa_splitk_lse_bda     = sb + off_qsa_splitk_lse;
    rt_bdas_.qsa_attn_out_bda       = sb + off_qsa_attn_out;

    rt_bdas_.ple_x_cached_bda = sb + off_ple_x;
    rt_bdas_.ple_key_bda            = sb + off_ple_key;
    rt_bdas_.ple_val_bda            = sb + off_ple_val;

    rt_bdas_.router_logits_bda      = sb + off_rtr_logits;
    rt_bdas_.shared_gate_bda        = sb + off_shared_gate;
    rt_bdas_.routing_plan_bda[0]    = sb + off_rplan0;
    rt_bdas_.routing_plan_bda[1]    = sb + off_rplan1;
    rt_bdas_.moe_gate_up_bda        = sb + off_moe_gu;
    rt_bdas_.moe_down_partials_bda  = sb + off_moe_down;

    rt_bdas_.h_final_bda            = sb + off_h_final;
    rt_bdas_.lm_logits_bda          = sb + off_lm_logits_;
    rt_bdas_.lm_partial_vals_bda    = sb + off_lm_pvals;
    rt_bdas_.lm_partial_ids_bda     = sb + off_lm_pids;

    rt_bdas_.mtp_norm_embed_bda     = sb + off_mtp_n_emb;
    rt_bdas_.mtp_norm_hidden_bda    = sb + off_mtp_n_hid;
    rt_bdas_.mtp_fc_embed_bda       = sb + off_mtp_fc_emb;
    rt_bdas_.mtp_fc_hidden_bda      = sb + off_mtp_fc_hid;
    rt_bdas_.mtp_x_stream_bda       = sb + off_mtp_x;

    // Populate 11-layer QSA KV & FP8 indexer BDA page tables
    auto* kv_tbl  = new Q4QsaKvPageBdaTable();
    auto* idx_tbl = new Q4QsaIdxPageBdaTable();
    std::memset(kv_tbl, 0, sizeof(*kv_tbl));
    std::memset(idx_tbl, 0, sizeof(*idx_tbl));

    // Page-major KV & FP8 indexer layout across all active QSA layers (10 main or 11 main+MTP)
    // so tokens [0..seq_len) strictly occupy top-down KV slabs [0..arena_.required_kv_slabs(seq_len)-1]
    // with 0 overlap against bottom-up elastic VRAM expert slots!
    const uint32_t num_qsa_layers      = arena_.qsa_layer_count();
    const uint32_t kv_pages_per_layer  = (arena_.qsa_kv_slab_count() * kQsaKvPagesPerSlab) / num_qsa_layers;
    const uint32_t idx_pages_per_layer = (arena_.qsa_idx_slab_count() * kQsaIdxPagesPerSlab) / num_qsa_layers;
    const uint32_t kv_cnt  = std::min(kv_pages_per_layer, kQsaKvMaxPagesPerLayer);
    const uint32_t idx_cnt = std::min(idx_pages_per_layer, kQsaIdxMaxPagesPerLayer);
    uint32_t global_kv_page = 0u;
    for (uint32_t p = 0u; p < kv_cnt; ++p) {
        for (uint32_t ql = 0u; ql < num_qsa_layers; ++ql) {
            const uint32_t slab = global_kv_page / kQsaKvPagesPerSlab;
            const uint32_t in_s = global_kv_page % kQsaKvPagesPerSlab;
            kv_tbl->bda[ql][p]  = arena_.kv_slab_bda(slab) + static_cast<uint64_t>(in_s) * kQsaKvPageBytes;
            ++global_kv_page;
        }
    }
    uint32_t global_idx_page = 0u;
    for (uint32_t p = 0u; p < idx_cnt; ++p) {
        for (uint32_t ql = 0u; ql < num_qsa_layers; ++ql) {
            const uint32_t slab = global_idx_page / kQsaIdxPagesPerSlab;
            const uint32_t in_s = global_idx_page % kQsaIdxPagesPerSlab;
            idx_tbl->bda[ql][p] = arena_.idx_slab_bda(slab) + static_cast<uint64_t>(in_s) * kQsaIdxPageBytes;
            ++global_idx_page;
        }
    }

    st = zero_vram_buf(scratch_buf_, err);
    if (is_ok(st) && arena_.qsa_idx_slab_count() > 0u) {
        // Zero all top-down QSA FP8 indexer slabs (~92 MiB, ~0.3 ms) so MTP Layer 10 (never written
        // during prefill) never reads recycled/uninitialized VRAM from prior scheduler instances!
        const uint64_t idx_bytes = static_cast<uint64_t>(arena_.qsa_idx_slab_count()) * kQsaSlabBytes;
        const uint64_t idx_off   = arena_.arena_bytes() - idx_bytes;
        VkDevice dev = vk_.device();
        vkResetCommandBuffer(cmd_, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
            st = Q4Status::VK_COMMAND_FAILED;
        } else {
            vkCmdFillBuffer(cmd_, arena_.buffer(), idx_off, idx_bytes, 0u);
            if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
                st = Q4Status::VK_COMMAND_FAILED;
            } else {
                vkResetFences(dev, 1u, &fence_);
                VkSubmitInfo si{};
                si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1u;
                si.pCommandBuffers    = &cmd_;
                if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS ||
                    checked(vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
                    st = Q4Status::VK_COMMAND_FAILED;
                }
            }
        }
    }
    if (is_ok(st)) {
        st = upload_to_vram(kv_tbl, sizeof(*kv_tbl), scratch_buf_.buf, off_kv_page_table_, err);
    }
    if (is_ok(st)) {
        st = upload_to_vram(idx_tbl, sizeof(*idx_tbl), scratch_buf_.buf, off_idx_page_table_, err);
    }
    delete kv_tbl;
    delete idx_tbl;
    return st;
}

Q4Status DecodeScheduler::load_experts_into_vram_and_ram(const DecodeSchedulerInitParams& params, std::string* err) {
    const auto& hdr      = q4k_.header();
    const auto& sindex   = q4k_.slot_index();
    const uint32_t num_l = hdr.num_layers;
    const uint32_t hot_cap = arena_.base_hot_expert_slot_count();

    const Q4Error einit = ert_.init_from_q4k_index(sindex, num_l);
    if (einit != Q4Error::OK) {
        if (err) *err = "ErtTable::init_from_q4k_index failed";
        return to_q4_status(einit);
    }

    const std::string& manifest_path =
        !params.ert_manifest_path.empty() ? params.ert_manifest_path : cfg_.ert_manifest_path;
    uint32_t req_ram_4p5_budget =
        !params.ert_manifest_path.empty() ? params.ram_4p5_budget : cfg_.ram_4p5_budget;

    const auto requested_budget = req_ram_4p5_budget;
    // OOM safety clamp: inspect /proc/meminfo MemAvailable and clamp ram_4p5_budget down
    // (preserving mandatory L38-L39 exit-boundary slots) if the pool would consume the profile reserve.
    {
        const auto before_pool = sample_meminfo();
        const uint64_t mem_avail_bytes = before_pool.mem_available_kib * 1024ULL;
        const uint64_t reserve_bytes = expert_pool_reserve_bytes(cfg_.profile);
        // Elastic experts retain RAM shadows. Only the base slots remove a
        // RAM allocation, including the two entry layers.
        const uint32_t total = num_l * kExpertsPerLayer;
        const uint32_t non_vram = total - std::min(total, arena_.base_hot_expert_slot_count());
        if (mem_avail_bytes > 0ULL && non_vram > 0u) {
            const uint32_t eff_4p5 = std::min(req_ram_4p5_budget, non_vram);
            const uint64_t est_pool_bytes =
                static_cast<uint64_t>(eff_4p5) * kSlot4p5Bytes +
                static_cast<uint64_t>(non_vram - eff_4p5) * kSlot3p5Bytes;
            std::fprintf(stderr,
                         "[qwen4_oom_guard] MiB startup(MemAvailable=%.1f MemFree=%.1f Cached=%.1f) "
                         "before_pool(MemAvailable=%.1f MemFree=%.1f Cached=%.1f) "
                         "embed=%.1f requested_pool_est=%.1f reserve_target=%.1f required_est=%.1f\n",
                         init_meminfo_.mem_available_kib / 1024., init_meminfo_.mem_free_kib / 1024.,
                         init_meminfo_.cached_kib / 1024., before_pool.mem_available_kib / 1024.,
                         before_pool.mem_free_kib / 1024., before_pool.cached_kib / 1024.,
                         embed_table_bytes_ / 1048576., est_pool_bytes / 1048576.,
                         reserve_bytes / 1048576., (est_pool_bytes + reserve_bytes) / 1048576.);
            if (est_pool_bytes + reserve_bytes > mem_avail_bytes) {
                const uint32_t max_safe_4p5 = expert_pool_slot_limit(mem_avail_bytes, reserve_bytes, non_vram);
                const uint64_t base_3p5_bytes = static_cast<uint64_t>(non_vram) * kSlot3p5Bytes;
                const uint64_t delta_per_slot = kSlot4p5Bytes - kSlot3p5Bytes;
                // The slot floor can leave less than the reserve target.
                const auto chosen = std::min(eff_4p5, max_safe_4p5);
                const double remaining_mib = (static_cast<double>(mem_avail_bytes) -
                    static_cast<double>(base_3p5_bytes + chosen * delta_per_slot)) / 1048576.;
                if (remaining_mib < reserve_bytes / 1048576.) {
                    std::fprintf(stderr, "[qwen4_oom_guard] Reserve target unmet at %u slots "
                                 "(floor=%u estimated_remaining_mib=%.1f)\n",
                                 chosen, kMinExitBoundarySlots, remaining_mib);
                }
                if (req_ram_4p5_budget > max_safe_4p5) {
                    std::fprintf(stderr,
                                 "[qwen4_oom_guard] Clamping ram_4p5_budget %u -> %u (MemAvailable=%.2f GiB, reserve target=%.0f MiB)\n",
                                 req_ram_4p5_budget, max_safe_4p5,
                                 static_cast<double>(mem_avail_bytes) / (1024.0 * 1024.0 * 1024.0),
                                 reserve_bytes / 1048576.);
                    req_ram_4p5_budget = max_safe_4p5;
                }
            }
        }
    }
    const bool unpin_exit_bnd =
        !params.ert_manifest_path.empty() ? params.unpin_cold_exit_boundary_to_ram4p5
                                          : cfg_.unpin_cold_exit_boundary_to_ram4p5;

    // Milestone 1F Slice 2: Option C-HQ3 Ranked Boot Placement (only when manifest supplied & not uniform-4.5)
    if (!manifest_path.empty() && !force_uniform_4p5_cpu_) {
        Q4ErtManifest manifest{};
        Q4Status st = load_ert_manifest_json(manifest_path, &manifest, err);
        if (!is_ok(st)) return st;

        ert_.set_allow_exit_boundary_ram4p5(unpin_exit_bnd);

        std::array<bool, kTotalRoutedExperts> in_vram{};
        std::array<bool, kTotalRoutedExperts> in_ram4p5{};

        struct VramAssign {
            uint32_t       flat_idx;
            Q4ErtLockState lock_state;
            bool           is_bnd;
        };
        std::vector<VramAssign> vram_list;
        vram_list.reserve(hot_cap);

        // 1. Entry boundary L00..L01 (512 experts): ALWAYS VRAM PINNED (HQ-3 / Engram window).
        uint32_t entry_bnd_count = 0u;
        for (uint32_t i = 0u; i < static_cast<uint32_t>(sindex.size()); ++i) {
            if (is_entry_boundary_layer(sindex[i].layer_id, num_l)) {
                vram_list.push_back(VramAssign{i, Q4ErtLockState::PINNED, true});
                in_vram[i] = true;
                ++entry_bnd_count;
            }
        }
        if (entry_bnd_count > hot_cap) {
            if (err) *err = "HQ-3 violation: VramArena hot slots < L00-L01 entry boundary count";
            return Q4Status::BOUNDARY_RESIDENCY_VIOLATION;
        }

        // 2. Exit boundary L38..L39 pinning (if !unpin_exit_bnd) + L02..L39 priority VRAM fill.
        if (!unpin_exit_bnd) {
            for (uint32_t i = 0u; i < static_cast<uint32_t>(sindex.size()); ++i) {
                if (is_exit_boundary_layer(sindex[i].layer_id, num_l)) {
                    vram_list.push_back(VramAssign{i, Q4ErtLockState::PINNED, true});
                    in_vram[i] = true;
                }
            }
            if (vram_list.size() > hot_cap) {
                if (err) *err = "HQ-3 violation: VramArena hot slots < full boundary expert count";
                return Q4Status::BOUNDARY_RESIDENCY_VIOLATION;
            }
        }

        for (uint32_t flat : manifest.vram_l2_l39_priority) {
            if (vram_list.size() >= hot_cap) break;
            if (flat >= sindex.size() || in_vram[flat]) continue;
            const bool is_bnd = is_boundary_layer(sindex[flat].layer_id, num_l);
            vram_list.push_back(VramAssign{flat, Q4ErtLockState::UNLOCKED, is_bnd});
            in_vram[flat] = true;
        }

        const uint32_t vram_l2_l39_count = static_cast<uint32_t>(vram_list.size()) - entry_bnd_count;

        // Count cold exit-boundary (L38..L39) experts not placed in VRAM (must ALL go to RAM 4.5-bpw!).
        uint32_t cold_exit_bnd_count = 0u;
        for (uint32_t i = 0u; i < static_cast<uint32_t>(sindex.size()); ++i) {
            if (is_exit_boundary_layer(sindex[i].layer_id, num_l) && !in_vram[i]) {
                ++cold_exit_bnd_count;
            }
        }

        const uint32_t remaining_experts = static_cast<uint32_t>(sindex.size()) - static_cast<uint32_t>(vram_list.size());
        const bool is_wayland = (cfg_.profile == Q4RuntimeProfile::WAYLAND_32K);

        std::vector<uint32_t> ram_4p5_list;
        std::vector<uint32_t> ram_3p5_list;

        // Slice 5: 3-stage ram_4p5 selection helper:
        //   1) Mandatory L38..L39 exit-boundary experts not already in base VRAM (first 512 of ram_4p5_priority)
        //   2) Top sensitivity / OOD outliers from ram_4p5_priority up to HQ-3 baseline budget (2000)
        //   3) All remaining budget (2001..target_budget) strictly in descending vram_l2_l39_priority
        //      (pure routing frequency!) so top-frequency interior experts live in ram_4p5 for
        //      Elastic VRAM & zero-NVMe LFU promotion.
        const uint32_t hq3_retention_base =
            (manifest.has_ram_4p5_budget && manifest.ram_4p5_budget > 0u)
                ? manifest.ram_4p5_budget
                : 2000u;
        // Preserve the reference budget's original selection and logits.
        if (!is_wayland && req_ram_4p5_budget < cold_exit_bnd_count) {
            if (err) *err = "RAM budget below mandatory exit-boundary allocation";
            return Q4Status::OUT_OF_MEMORY;
        }
        const bool compact = !is_wayland && arena_.elastic_vram_enabled() && req_ram_4p5_budget < 2000;
        const auto reserve = compact ? std::min({kPrefillReserve, arena_.elastic_slot_count(),
            req_ram_4p5_budget - std::min(req_ram_4p5_budget, cold_exit_bnd_count)}) : 0u;
        auto fill_ram_4p5_3stage = [&](uint32_t target_budget) {
            ram_4p5_list.reserve(target_budget);
            if (compact) {
                uint32_t rank = 0;
                for (auto flat : manifest.vram_l2_l39_priority) {
                    if (flat >= sindex.size() || in_vram[flat]) continue;
                    if (rank >= arena_.elastic_slot_count()) break;
                    if (++rank > arena_.elastic_slot_count() - reserve) {
                        ram_4p5_list.push_back(flat);
                        in_ram4p5[flat] = true;
                    }
                }
            }
            const uint32_t sensitivity_cap =
                std::min<uint32_t>(target_budget, std::max<uint32_t>(hq3_retention_base, cold_exit_bnd_count));
            for (uint32_t flat : manifest.ram_4p5_priority) {
                if (ram_4p5_list.size() >= sensitivity_cap) break;
                if (flat < sindex.size() && in_ram4p5[flat]) continue;
                if (flat >= sindex.size() || in_vram[flat]) continue;
                ram_4p5_list.push_back(flat);
                in_ram4p5[flat] = true;
            }
            for (uint32_t flat : manifest.vram_l2_l39_priority) {
                if (ram_4p5_list.size() >= target_budget) break;
                if (flat >= sindex.size() || in_vram[flat] || in_ram4p5[flat]) continue;
                ram_4p5_list.push_back(flat);
                in_ram4p5[flat] = true;
            }
        };

        if (!is_wayland) {
            // Headless (32k / 264k): 0 disk experts!
            // Guarantee HQ-3 safety floor: all non-VRAM L38..L39 experts MUST be in ram_4p5_list.
            const uint32_t eff_4p5_budget =
                std::min<uint32_t>(std::max<uint32_t>(req_ram_4p5_budget, cold_exit_bnd_count),
                                   remaining_experts);
            fill_ram_4p5_3stage(eff_4p5_budget);
            ram_3p5_list.reserve(remaining_experts - ram_4p5_list.size());
            for (uint32_t flat : manifest.vram_l2_l39_priority) {
                if (flat >= sindex.size() || in_vram[flat] || in_ram4p5[flat]) continue;
                ram_3p5_list.push_back(flat);
            }
        } else {
            // Wayland 32k: respect live MemAvailable minus >= 2.5 GiB desktop headroom (capped at 7,200 * 3.5-bpw bytes).
            const MeminfoSnapshot live_mi = sample_meminfo();
            const uint64_t avail_bytes    = live_mi.mem_available_kib * 1024ULL;
            const uint64_t reserve_bytes  = 2560ULL * kMiB;
            uint64_t wl_ram_budget_bytes  = 4189ULL * static_cast<uint64_t>(kSlot3p5Bytes);
            if (avail_bytes > reserve_bytes) {
                wl_ram_budget_bytes = std::min<uint64_t>(
                    avail_bytes - reserve_bytes,
                    7200ULL * static_cast<uint64_t>(kSlot3p5Bytes));
            }
            const uint32_t max_4p5_by_ram = static_cast<uint32_t>(wl_ram_budget_bytes / kSlot4p5Bytes);
            if (max_4p5_by_ram < cold_exit_bnd_count) {
                if (err) *err = "HQ-3 violation: Wayland RAM budget cannot fit cold L38-L39 4.5-bpw experts";
                return Q4Status::OUT_OF_MEMORY;
            }
            const uint32_t target_4p5 = std::min<uint32_t>(
                std::max<uint32_t>(req_ram_4p5_budget, cold_exit_bnd_count),
                std::min<uint32_t>(max_4p5_by_ram, remaining_experts));

            fill_ram_4p5_3stage(target_4p5);

            const uint64_t used_4p5_bytes = static_cast<uint64_t>(ram_4p5_list.size()) * kSlot4p5Bytes;
            const uint64_t rem_bytes_for_3p5 =
                (wl_ram_budget_bytes > used_4p5_bytes) ? (wl_ram_budget_bytes - used_4p5_bytes) : 0ULL;
            const uint32_t max_3p5 = static_cast<uint32_t>(rem_bytes_for_3p5 / kSlot3p5Bytes);

            ram_3p5_list.reserve(std::min<uint32_t>(max_3p5, remaining_experts - static_cast<uint32_t>(ram_4p5_list.size())));
            for (uint32_t flat : manifest.vram_l2_l39_priority) {
                if (ram_3p5_list.size() >= max_3p5) break;
                if (flat >= sindex.size() || in_vram[flat] || in_ram4p5[flat]) continue;
                ram_3p5_list.push_back(flat);
            }
        }

        // Strict HQ-3 safety check: zero non-VRAM L38..L39 experts may escape ram_4p5_list.
        for (uint32_t i = 0u; i < static_cast<uint32_t>(sindex.size()); ++i) {
            if (is_exit_boundary_layer(sindex[i].layer_id, num_l) && !in_vram[i] && !in_ram4p5[i]) {
                if (err) *err = "HQ-3 violation: cold L38-L39 expert missing from ram_4p5_list";
                return Q4Status::BOUNDARY_RESIDENCY_VIOLATION;
            }
        }

        // Initialize dual-format UringPool (4.5-bpw region [0..num_4p5), 3.5-bpw region [num_4p5..total)).
        io::UringPoolConfig ucfg{};
        ucfg.dual_format    = true;
        ucfg.num_slots_4p5  = static_cast<uint32_t>(ram_4p5_list.size());
        ucfg.num_slots_3p5  = static_cast<uint32_t>(ram_3p5_list.size());
        ucfg.prefer_hugetlb = true;
        ucfg.init_rings     = true;
        st = uring_pool_.init(ucfg, err);
        if (!is_ok(st)) return st;

        // Upload Hot 4.5-bpw VRAM experts
        void* raw_4p5 = nullptr;
        if (posix_memalign(&raw_4p5, kPageAlignBytes, kSlot4p5Bytes) != 0 || raw_4p5 == nullptr) {
            return Q4Status::OUT_OF_MEMORY;
        }
        auto* slot_4p5 = reinterpret_cast<Q4Nvfp4ExpertSlot*>(raw_4p5);

        uint32_t next_vram_slot = 0u;
        for (const auto& va : vram_list) {
            const auto& se = sindex[va.flat_idx];
            st = q4k_.read_slot_4p5(va.flat_idx, slot_4p5, false, err);
            if (!is_ok(st)) { std::free(raw_4p5); return st; }
            const uint64_t dst_off = arena_.expert_slot_offset(next_vram_slot);
            st = upload_to_vram(slot_4p5, kSlot4p5Bytes, arena_.buffer(), dst_off, err);
            if (!is_ok(st)) { std::free(raw_4p5); return st; }

            const Q4Error ee = ert_.set_entry(
                se.layer_id, se.expert_id,
                Q4ExpertTier::LOC_VRAM_SLOT,
                va.lock_state,
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                va.is_bnd,
                next_vram_slot,
                kErtInvalidRamSlot,
                nullptr,
                num_l);
            if (ee != Q4Error::OK) { std::free(raw_4p5); return to_q4_status(ee); }
            ++next_vram_slot;
        }
        std::free(raw_4p5);

        // Load Tier-2A RAM 4.5-bpw experts into UringPool [0 .. num_slots_4p5)
        for (uint32_t i = 0u; i < static_cast<uint32_t>(ram_4p5_list.size()); ++i) {
            const uint32_t flat = ram_4p5_list[i];
            const auto& se = sindex[flat];
            void* ram_ptr = uring_pool_.slot_ptr(i);
            if (ram_ptr == nullptr) {
                if (err) *err = "Dual-format UringPool returned null ptr for 4.5-bpw slot";
                return Q4Status::OUT_OF_MEMORY;
            }
            st = q4k_.read_slot_4p5(flat, reinterpret_cast<Q4Nvfp4ExpertSlot*>(ram_ptr), false, err);
            if (!is_ok(st)) return st;

            const bool is_bnd = is_boundary_layer(se.layer_id, num_l);
            const Q4Error ee = ert_.set_entry(
                se.layer_id, se.expert_id,
                Q4ExpertTier::LOC_RAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                is_bnd,
                kErtInvalidVramSlot,
                i,
                ram_ptr,
                num_l);
            if (ee != Q4Error::OK) return to_q4_status(ee);
        }

        // Load Tier-2B RAM 3.5-bpw experts into UringPool [num_slots_4p5 .. total)
        const uint32_t base_3p5 = static_cast<uint32_t>(ram_4p5_list.size());
        for (uint32_t j = 0u; j < static_cast<uint32_t>(ram_3p5_list.size()); ++j) {
            const uint32_t flat = ram_3p5_list[j];
            const auto& se = sindex[flat];
            const uint32_t ram_slot = base_3p5 + j;
            void* ram_ptr = uring_pool_.slot_ptr(ram_slot);
            if (ram_ptr == nullptr) {
                if (err) *err = "Dual-format UringPool returned null ptr for 3.5-bpw slot";
                return Q4Status::OUT_OF_MEMORY;
            }
            st = q4k_.read_slot_3p5(flat, reinterpret_cast<Q4Cold3p5ExpertSlot*>(ram_ptr), false, err);
            if (!is_ok(st)) return st;

            const Q4Error ee = ert_.set_entry(
                se.layer_id, se.expert_id,
                Q4ExpertTier::LOC_RAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
                false,
                kErtInvalidVramSlot,
                ram_slot,
                ram_ptr,
                num_l);
            if (ee != Q4Error::OK) return to_q4_status(ee);
        }

        // Reference boot filters routing priority to native RAM. Reduced
        // budgets preserve full elastic capacity via native slab reads.
        unpin_exit_bnd_cached_ = unpin_exit_bnd;
        elastic_slots_.clear();
        elastic_active_count_ = 0u;
        double elastic_dma_ms = 0.0;
        uint32_t boot_slab_reads = 0;
        uint32_t elastic_exit_bnd_count = 0u;
        if (arena_.elastic_vram_enabled() && arena_.elastic_slot_count() > 0u && !ram_4p5_list.empty()) {
            std::array<uint32_t, kTotalRoutedExperts> shadow_slot_of;
            shadow_slot_of.fill(kErtInvalidRamSlot);
            for (uint32_t i = 0u; i < static_cast<uint32_t>(ram_4p5_list.size()); ++i) {
                shadow_slot_of[ram_4p5_list[i]] = i;
            }

            if (compact) {
                for (uint32_t i = 0; i < ram_3p5_list.size(); ++i)
                    shadow_slot_of[ram_3p5_list[i]] = base_3p5 + i;
            }
            void* bounce = nullptr;
            if (compact && posix_memalign(&bounce, kPageAlignBytes, kSlot4p5Bytes))
                return Q4Status::OUT_OF_MEMORY;
            std::unique_ptr<void, decltype(&std::free)> guard(bounce, &std::free);

            const auto ed_t0 = std::chrono::steady_clock::now();
            const uint32_t n_elastic = std::min<uint32_t>(
                arena_.elastic_slot_count(), compact ? remaining_experts : base_3p5);
            elastic_slots_.reserve(n_elastic);
            for (uint32_t flat : manifest.vram_l2_l39_priority) {
                if (elastic_slots_.size() >= n_elastic) break;
                if (flat >= sindex.size()) continue;
                const uint32_t rslot = shadow_slot_of[flat];
                if (rslot == kErtInvalidRamSlot) continue;

                const auto& se = sindex[flat];
                void* ram_ptr = uring_pool_.slot_ptr(rslot);
                const uint32_t vslot = hot_cap + static_cast<uint32_t>(elastic_slots_.size());
                const uint64_t dst_off = arena_.expert_slot_offset(vslot);
                if (rslot >= base_3p5) {
                    st = q4k_.read_slot_4p5(flat, static_cast<Q4Nvfp4ExpertSlot*>(bounce), false, err);
                    if (!is_ok(st)) return st;
                    ++boot_slab_reads;
                }
                st = upload_to_vram(rslot >= base_3p5 ? bounce : ram_ptr, sizeof(Q4Nvfp4ExpertSlot), arena_.buffer(), dst_off, err);
                if (!is_ok(st)) return st;

                const bool is_bnd = is_boundary_layer(se.layer_id, num_l);
                const Q4Error ee = ert_.set_entry(
                    se.layer_id, se.expert_id,
                    Q4ExpertTier::LOC_VRAM_SLOT,
                    Q4ErtLockState::UNLOCKED,
                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                    is_bnd,
                    vslot,
                    rslot,
                    ram_ptr,
                    num_l);
                if (ee != Q4Error::OK) return to_q4_status(ee);

                ElasticSlotInfo info{};
                info.layer_id  = se.layer_id;
                info.expert_id = se.expert_id;
                info.vram_slot = vslot;
                info.ram_slot  = rslot;
                info.ram_ptr   = ram_ptr;
                info.is_bnd    = is_bnd;
                info.ram_format_id = ram_shadow_format(rslot);
                info.active    = true;
                elastic_slots_.push_back(info);
                ++elastic_active_count_;
                if (is_exit_boundary_layer(se.layer_id, num_l)) {
                    ++elastic_exit_bnd_count;
                }
            }
            const auto ed_t1 = std::chrono::steady_clock::now();
            elastic_dma_ms = std::chrono::duration<double, std::milli>(ed_t1 - ed_t0).count();
        }

        // Verify HQ-1..HQ-3 across all 10,240 entries BEFORE syncing ERT mirror to GPU!
        const Q4Error inv_err = ert_.verify_ert_hybrid_invariants(num_l, unpin_exit_bnd);
        if (inv_err != Q4Error::OK) {
            if (err) {
                *err = std::string("verify_ert_hybrid_invariants failed after Option C-HQ3 boot: ") +
                       q4_error_name(inv_err);
            }
            return to_q4_status(inv_err);
        }

        uint32_t tail = 0, suffix = 0;
        for (auto it = elastic_slots_.rbegin(); it != elastic_slots_.rend() && suffix < kPrefillReserve && !it->ram_format_id; ++it) {
            ++suffix;
            if (it->layer_id < 38) ++tail;
        }
        std::fprintf(stderr, "[residency] boot_slab_reads=%u ram_4p5_budget_requested=%u ram_4p5_budget_effective=%u "
                     "ram_4p5_exit=%u ram_4p5_tail=%u ram_4p5_flexible=%u ram_pool_mib=%.3f ram_pool_metadata_bytes=%zu mem_available_mib=%.1f\n",
                     boot_slab_reads, requested_budget, base_3p5, cold_exit_bnd_count, tail,
                     base_3p5 - cold_exit_bnd_count - tail, uring_pool_.total_pool_bytes()/1048576., size_t(uring_pool_.metadata_bytes()),
                     sample_meminfo().mem_available_kib / 1024.);
        telemetry_.ram_4p5_active_slots = static_cast<uint32_t>(ram_4p5_list.size());
        telemetry_.elastic_vram_slots   = elastic_active_count_;
        telemetry_.elastic_boot_dma_ms  = elastic_dma_ms;
        const uint32_t disk_count = remaining_experts -
                                    static_cast<uint32_t>(ram_4p5_list.size()) -
                                    static_cast<uint32_t>(ram_3p5_list.size());
        const double ram_gib = static_cast<double>(uring_pool_.total_pool_bytes()) /
                               (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr,
                     "[qwen4_ert] Option C-HQ3 boot: vram_l0_l1=%u vram_l2_l39=%u "
                     "elastic_vram=%u (exit_l38_l39=%u total_l2_l39_vram=%u) elastic_dma=%.1fms "
                     "ram_4p5=%zu (exit_l38_l39=%u) ram_3p5=%zu disk=%u ram_pool=%.4f GiB\n",
                     entry_bnd_count,
                     vram_l2_l39_count,
                     elastic_active_count_,
                     elastic_exit_bnd_count,
                     vram_l2_l39_count + elastic_active_count_,
                     elastic_dma_ms,
                     ram_4p5_list.size(),
                     cold_exit_bnd_count,
                     ram_3p5_list.size(),
                     disk_count,
                     ram_gib);

        return sync_ert_to_gpu(err);
    }

    // Partition experts: boundary (L0,L1,L38,L39) MUST be VRAM PINNED (HQ-3);
    // interior experts sorted by imatrix_priority fill remaining VRAM hot slots,
    // then remaining interior experts go to 3.5-bpw Cold RAM (0 disk experts in Headless!).
    std::vector<uint32_t> boundary_flats;
    std::vector<uint32_t> interior_flats;
    boundary_flats.reserve(kBoundaryExpertCount);
    interior_flats.reserve(kInteriorExpertCount);

    for (uint32_t i = 0u; i < static_cast<uint32_t>(sindex.size()); ++i) {
        if (is_boundary_layer(sindex[i].layer_id, num_l)) {
            boundary_flats.push_back(i);
        } else {
            interior_flats.push_back(i);
        }
    }

    std::stable_sort(interior_flats.begin(), interior_flats.end(),
                     [&](uint32_t a, uint32_t b) {
                         return sindex[a].imatrix_priority > sindex[b].imatrix_priority;
                     });

    if (boundary_flats.size() > hot_cap) {
        if (err) *err = "HQ-3 violation: VramArena hot slots < boundary expert count";
        return Q4Status::BOUNDARY_RESIDENCY_VIOLATION;
    }

    const uint32_t interior_vram_count =
        std::min<uint32_t>(static_cast<uint32_t>(interior_flats.size()),
                           hot_cap - static_cast<uint32_t>(boundary_flats.size()));
    const uint32_t interior_rem_count =
        static_cast<uint32_t>(interior_flats.size()) - interior_vram_count;

    // Determine Cold 3.5-bpw RAM pool size (zero VRAM/RAM duplication: only non-VRAM interior experts):
    // - Headless holds ALL remaining interior experts (0 disk experts).
    // - Wayland dynamically sizes from live MemAvailable minus 2.5 GiB desktop headroom (capped at 7,200
    //   non-VRAM slots so vm_swap == 0 KiB while still genuinely exercising LOC_DISK_ONLY!).
    const bool is_wayland = (cfg_.profile == Q4RuntimeProfile::WAYLAND_32K);
    uint32_t max_ram_slots = interior_rem_count;
    if (force_uniform_4p5_cpu_) {
        max_ram_slots = 0u;
    } else if (is_wayland) {
        const MeminfoSnapshot live_mi = sample_meminfo();
        const uint64_t avail_bytes    = live_mi.mem_available_kib * 1024ULL;
        const uint64_t reserve_bytes  = 2560ULL * kMiB; // >= 2.5 GiB desktop headroom
        uint32_t dyn_wl_slots = 4189u;
        if (avail_bytes > reserve_bytes) {
            dyn_wl_slots = static_cast<uint32_t>((avail_bytes - reserve_bytes) / kSlot3p5Bytes);
        }
        max_ram_slots = std::min(dyn_wl_slots, 7200u);
    }
    const uint32_t ram_slot_count = std::min(interior_rem_count, max_ram_slots);

    const uint32_t num_slices = (ram_slot_count > 0u)
                                    ? ((ram_slot_count + io::kSlots3p5Per1GiBSlice - 1u) / io::kSlots3p5Per1GiBSlice)
                                    : 1u;
    io::UringPoolConfig ucfg{};
    ucfg.num_slices     = num_slices;
    ucfg.slice_bytes    = (ram_slot_count > 0u) ? io::kUringSliceMaxBytes : (16ULL * kMiB);
    ucfg.slot_format    = Q4ExpertFormatId::Q3_SYM_E4M3;
    ucfg.prefer_hugetlb = true;
    ucfg.init_rings     = true;
    Q4Status st = uring_pool_.init(ucfg, err);
    if (!is_ok(st)) return st;

    // Upload Hot 4.5-bpw VRAM experts (boundary + top imatrix interior)
    void* raw_4p5 = nullptr;
    if (posix_memalign(&raw_4p5, kPageAlignBytes, kSlot4p5Bytes) != 0 || raw_4p5 == nullptr) {
        return Q4Status::OUT_OF_MEMORY;
    }
    auto* slot_4p5 = reinterpret_cast<Q4Nvfp4ExpertSlot*>(raw_4p5);

    uint32_t next_vram_slot = 0u;
    auto load_vram_expert = [&](uint32_t flat_idx, bool is_bnd) -> Q4Status {
        const auto& se = sindex[flat_idx];
        const Q4Status rst = q4k_.read_slot_4p5(flat_idx, slot_4p5, false, err);
        if (!is_ok(rst)) return rst;
        const uint64_t dst_off = arena_.expert_slot_offset(next_vram_slot);
        const Q4Status ust = upload_to_vram(slot_4p5, kSlot4p5Bytes, arena_.buffer(), dst_off, err);
        if (!is_ok(ust)) return ust;

        const Q4Error ee = ert_.set_entry(
            se.layer_id, se.expert_id,
            Q4ExpertTier::LOC_VRAM_SLOT,
            is_bnd ? Q4ErtLockState::PINNED : Q4ErtLockState::UNLOCKED,
            static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
            is_bnd,
            next_vram_slot,
            kErtInvalidRamSlot,
            nullptr,
            num_l);
        if (ee != Q4Error::OK) return to_q4_status(ee);
        ++next_vram_slot;
        return Q4Status::OK;
    };

    for (uint32_t flat : boundary_flats) {
        st = load_vram_expert(flat, true);
        if (!is_ok(st)) { std::free(raw_4p5); return st; }
    }
    for (uint32_t i = 0u; i < interior_vram_count; ++i) {
        st = load_vram_expert(interior_flats[i], false);
        if (!is_ok(st)) { std::free(raw_4p5); return st; }
    }
    std::free(raw_4p5);

    // Load Cold 3.5-bpw interior experts directly into UringPool slices
    uint32_t next_ram_slot = 0u;
    for (uint32_t i = interior_vram_count; i < interior_vram_count + ram_slot_count; ++i) {
        const uint32_t flat = interior_flats[i];
        const auto& se = sindex[flat];
        void* ram_ptr = uring_pool_.slot_ptr(next_ram_slot);
        if (ram_ptr == nullptr) break;

        st = q4k_.read_slot_3p5(flat, reinterpret_cast<Q4Cold3p5ExpertSlot*>(ram_ptr), false, err);
        if (!is_ok(st)) return st;

        const Q4Error ee = ert_.set_entry(
            se.layer_id, se.expert_id,
            Q4ExpertTier::LOC_RAM_SLOT,
            Q4ErtLockState::UNLOCKED,
            static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
            false,
            kErtInvalidVramSlot,
            next_ram_slot,
            ram_ptr,
            num_l);
        if (ee != Q4Error::OK) return to_q4_status(ee);
        ++next_ram_slot;
    }

    (void)params;
    return sync_ert_to_gpu(err);
}

Q4Status DecodeScheduler::sync_ert_to_gpu(std::string* err) {
    return upload_to_vram(&ert_.raw_table(), kErtTableBytes, scratch_buf_.buf, off_ert_mirror_, err);
}

Q4Status DecodeScheduler::execute_ram4p5_vram_swaps(const std::vector<SwapPair>& swaps,
                                                    std::string* err) {
    if (!initialized_) {
        if (err) *err = "execute_ram4p5_vram_swaps: scheduler not initialized";
        return Q4Status::INVALID_ARGUMENT;
    }
    if (swaps.empty()) return Q4Status::OK;

    const uint32_t num_l         = q4k_.header().num_layers;
    const uint32_t base_hot_cap  = arena_.base_hot_expert_slot_count();
    const uint32_t total_hot_cap = arena_.hot_expert_slot_count();

    struct ValidatedSwap {
        SwapPair pair{};
        uint32_t vram_flat         = 0u;
        uint32_t ram_flat          = 0u;
        uint32_t vram_slot         = 0u;
        uint32_t cand_ram_slot     = kErtInvalidRamSlot;
        void*    ram_ptr           = nullptr;
        bool     is_elastic_victim = false;
        uint32_t elastic_idx       = UINT32_MAX;
    };

    ValidatedSwap batch[kHeadlessLfuMaxSwapsCap]{};
    uint32_t batch_count = 0u;
    uint32_t base_d2h_count = 0u;
    bool saw_hq2_violation = false;

    for (const SwapPair& sp : swaps) {
        if (batch_count >= kHeadlessLfuMaxSwapsCap) break;
        if (sp.vram_layer >= num_l || sp.ram_layer >= num_l ||
            sp.vram_expert >= kExpertsPerLayer || sp.ram_expert >= kExpertsPerLayer) {
            continue;
        }
        const uint32_t v_flat = ert_flat_index(sp.vram_layer, sp.vram_expert);
        const uint32_t r_flat = ert_flat_index(sp.ram_layer, sp.ram_expert);
        if (v_flat == r_flat) continue;

        const Q4ErtEntry& v_ent = ert_.entry(sp.vram_layer, sp.vram_expert);
        const Q4ErtEntry& r_ent = ert_.entry(sp.ram_layer, sp.ram_expert);

        // HQ-2 strict: NEVER promote Q3_SYM_E4M3 (format_id == 1) RAM slots into VRAM!
        if (ert_get_format_id(r_ent) != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
            promo_.record_hq2_violation();
            telemetry_.hq2_promo_violations = promo_.stats().hq2_violations_blocked;
            saw_hq2_violation = true;
            continue;
        }

        // HQ-3 strict: victim must be UNLOCKED LOC_VRAM_SLOT + NVFP4_4_5BPW, never L00-L01 PINNED.
        if (is_entry_boundary_layer(sp.vram_layer, num_l) ||
            (is_exit_boundary_layer(sp.vram_layer, num_l) && !ert_.allow_exit_boundary_ram4p5()) ||
            ert_get_tier(v_ent) != Q4ExpertTier::LOC_VRAM_SLOT ||
            ert_get_lock_state(v_ent) != Q4ErtLockState::UNLOCKED ||
            ert_get_format_id(v_ent) != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
            continue;
        }

        // Candidate must be UNLOCKED LOC_RAM_SLOT + NVFP4_4_5BPW with valid CPU pointer.
        void* const r_ptr = ert_.ram_slot_ptr(sp.ram_layer, sp.ram_expert);
        const uint32_t r_slot = ert_get_ram_slot(r_ent);
        if (ert_get_tier(r_ent) != Q4ExpertTier::LOC_RAM_SLOT ||
            ert_get_lock_state(r_ent) != Q4ErtLockState::UNLOCKED ||
            r_slot > kErtMaxValidRamSlot ||
            r_ptr == nullptr) {
            continue;
        }

        const uint32_t v_slot = ert_get_vram_slot(v_ent);
        if (v_slot >= total_hot_cap) continue;

        bool is_elastic = false;
        uint32_t e_idx = UINT32_MAX;
        if (v_slot >= base_hot_cap) {
            for (uint32_t ei = 0u; ei < static_cast<uint32_t>(elastic_slots_.size()); ++ei) {
                const auto& es = elastic_slots_[ei];
                if (es.active && es.vram_slot == v_slot &&
                    es.layer_id == sp.vram_layer && es.expert_id == sp.vram_expert &&
                    es.ram_ptr != nullptr && es.ram_slot <= kErtMaxValidRamSlot) {
                    is_elastic = true;
                    e_idx = ei;
                    break;
                }
            }
            if (!is_elastic) continue;
        }

        // Reject duplicate victim or candidate inside the same batch
        bool dup = false;
        for (uint32_t i = 0u; i < batch_count; ++i) {
            if (batch[i].vram_flat == v_flat || batch[i].ram_flat == r_flat ||
                batch[i].vram_flat == r_flat || batch[i].ram_flat == v_flat ||
                batch[i].vram_slot == v_slot || batch[i].ram_ptr == r_ptr ||
                batch[i].cand_ram_slot == r_slot) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        batch[batch_count++] = ValidatedSwap{sp, v_flat, r_flat, v_slot, r_slot, r_ptr, is_elastic, e_idx};
        if (!is_elastic) ++base_d2h_count;
    }

    if (batch_count == 0u) {
        if (saw_hq2_violation) {
            if (err) *err = "HQ-2 violation: refused Q3_SYM_E4M3 RAM slot promotion into VRAM";
            return Q4Status::INVALID_PROMO_FORMAT;
        }
        return Q4Status::OK;
    }

    // Verify staging capacity (2 * K * 1.69 MiB + 80 KiB <= 27.1 MiB << 64 MiB first half of GTT_STAGING)
    const uint64_t k_u64         = static_cast<uint64_t>(batch_count);
    const uint64_t d2h_base_off  = 0ULL;
    const uint64_t h2d_base_off  = static_cast<uint64_t>(base_d2h_count) * kSlot4p5Bytes;
    const uint64_t ert_stage_off = h2d_base_off + k_u64 * kSlot4p5Bytes;
    if (ert_stage_off + kErtTableBytes > kGttStagingHalfBytes) {
        if (err) *err = "execute_ram4p5_vram_swaps: staging capacity exceeded";
        return Q4Status::INVALID_ARGUMENT;
    }

    const auto t0 = std::chrono::steady_clock::now();
    VkDevice dev = vk_.device();
    auto* const staging_bytes = static_cast<uint8_t*>(staging_.mapped_ptr());

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd_;

    // Step A (D2H victim backup): ONLY for base VRAM victims (elastic victims already have exact
    // 4.5-bpw weights mirrored in RAM[es.ram_slot], saving 50% PCIe DMA!).
    if (base_d2h_count > 0u) {
        vkResetCommandBuffer(cmd_, 0u);
        if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
            if (err) *err = "execute_ram4p5_vram_swaps: vkBeginCommandBuffer (Step A) failed";
            return Q4Status::VK_COMMAND_FAILED;
        }

        uint32_t d2h_idx = 0u;
        for (uint32_t i = 0u; i < batch_count; ++i) {
            if (batch[i].is_elastic_victim) continue;
            VkBufferCopy region{};
            region.srcOffset = arena_.expert_slot_offset(batch[i].vram_slot);
            region.dstOffset = d2h_base_off + static_cast<uint64_t>(d2h_idx++) * kSlot4p5Bytes;
            region.size      = kSlot4p5Bytes;
            vkCmdCopyBuffer(cmd_, arena_.buffer(), staging_.buffer(), 1u, &region);
        }

        VkMemoryBarrier d2h_mb{};
        d2h_mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        d2h_mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        d2h_mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd_,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0u, 1u, &d2h_mb, 0u, nullptr, 0u, nullptr);

        if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
            if (err) *err = "execute_ram4p5_vram_swaps: vkEndCommandBuffer (Step A) failed";
            return Q4Status::VK_COMMAND_FAILED;
        }

        vkResetFences(dev, 1u, &fence_);
        if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS) {
            if (err) *err = "execute_ram4p5_vram_swaps: vkQueueSubmit (Step A) failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
    }

    // Step B (H2D candidate stage — overlapped while Step A D2H DMA is in flight on PCIe!)
    // Parallelize across physical cores to saturate dual-channel DDR4 -> GTT_STAGING!
    if (batch_count > 1u && workers_.is_initialized()) {
        struct StageCopyCtx {
            uint8_t* dst_base;
            const ValidatedSwap* items;
            uint32_t count;
        };
        StageCopyCtx sctx{staging_bytes + h2d_base_off, batch, batch_count};
        auto stage_worker = [](int tid, int n_workers, void* raw) noexcept {
            auto* c = static_cast<StageCopyCtx*>(raw);
            constexpr uint64_t kChunk = 65536ULL; // 64 KiB stripes
            const uint64_t total_chunks = (static_cast<uint64_t>(c->count) * kSlot4p5Bytes + kChunk - 1ULL) / kChunk;
            for (uint64_t ci = static_cast<uint64_t>(tid); ci < total_chunks; ci += static_cast<uint64_t>(n_workers)) {
                const uint64_t global_off = ci * kChunk;
                const uint32_t slot_i     = static_cast<uint32_t>(global_off / kSlot4p5Bytes);
                if (slot_i >= c->count) break;
                const uint64_t in_slot    = global_off % kSlot4p5Bytes;
                const uint64_t len        = std::min<uint64_t>(kChunk, kSlot4p5Bytes - in_slot);
                std::memcpy(c->dst_base + global_off,
                            static_cast<const uint8_t*>(c->items[slot_i].ram_ptr) + in_slot,
                            static_cast<size_t>(len));
            }
        };
        const bool is_wayland = (cfg_.profile == Q4RuntimeProfile::WAYLAND_32K);
        workers_.run_parallel(stage_worker, &sctx, !is_wayland);
    } else {
        for (uint32_t i = 0u; i < batch_count; ++i) {
            std::memcpy(staging_bytes + h2d_base_off + static_cast<uint64_t>(i) * kSlot4p5Bytes,
                        batch[i].ram_ptr,
                        kSlot4p5Bytes);
        }
    }

    // Wait for Step A D2H fence (if any base victims), then copy victims into the freed CPU 4.5-bpw RAM slots
    if (base_d2h_count > 0u) {
        if (checked(vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
            if (err) *err = "execute_ram4p5_vram_swaps: vkWaitForFences (Step A) failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
        uint32_t d2h_idx = 0u;
        for (uint32_t i = 0u; i < batch_count; ++i) {
            if (batch[i].is_elastic_victim) continue;
            std::memcpy(batch[i].ram_ptr,
                        staging_bytes + d2h_base_off + static_cast<uint64_t>(d2h_idx++) * kSlot4p5Bytes,
                        kSlot4p5Bytes);
        }
    }

    // Update host ERT + elastic_slots_ shadow invariants atomically and verify HQ-1..HQ-3 BEFORE GPU upload
    for (uint32_t i = 0u; i < batch_count; ++i) {
        const auto& b = batch[i];
        if (!b.is_elastic_victim) {
            const Q4Error sw_err = ert_.swap_vram_and_ram4p5(
                b.pair.vram_layer, b.pair.vram_expert,
                b.pair.ram_layer, b.pair.ram_expert,
                num_l);
            if (sw_err != Q4Error::OK) {
                if (err) *err = std::string("execute_ram4p5_vram_swaps: swap_vram_and_ram4p5 failed: ") + q4_error_name(sw_err);
                return to_q4_status(sw_err);
            }
            // Keep any inactive elastic shadow pointing at cand_ram_slot synchronized with the new RAM occupant (victim).
            for (auto& es : elastic_slots_) {
                if (!es.active && es.ram_slot == b.cand_ram_slot) {
                    es.layer_id  = static_cast<uint16_t>(b.pair.vram_layer);
                    es.expert_id = static_cast<uint16_t>(b.pair.vram_expert);
                    es.is_bnd    = is_boundary_layer(b.pair.vram_layer, num_l);
                    break;
                }
            }
        } else {
            ElasticSlotInfo& es = elastic_slots_[b.elastic_idx];
            const uint32_t old_rslot = es.ram_slot;
            void* const old_rptr     = es.ram_ptr;
            const bool old_is_bnd    = es.is_bnd;
            const bool r_is_bnd      = is_boundary_layer(b.pair.ram_layer, num_l);

            // If an inactive elastic slot was tracking cand_ram_slot, redirect it to the demoted victim's RAM slot.
            for (uint32_t mi = 0u; mi < static_cast<uint32_t>(elastic_slots_.size()); ++mi) {
                if (mi != b.elastic_idx && !elastic_slots_[mi].active &&
                    elastic_slots_[mi].ram_slot == b.cand_ram_slot) {
                    elastic_slots_[mi].layer_id  = static_cast<uint16_t>(b.pair.vram_layer);
                    elastic_slots_[mi].expert_id = static_cast<uint16_t>(b.pair.vram_expert);
                    elastic_slots_[mi].ram_slot  = old_rslot;
                    elastic_slots_[mi].ram_ptr   = old_rptr;
                    elastic_slots_[mi].ram_format_id = ram_shadow_format(old_rslot);
                    elastic_slots_[mi].is_bnd    = old_is_bnd;
                    break;
                }
            }

            // Demote elastic victim to its own pre-existing RAM shadow with exact shadow format (0 D2H DMA).
            const Q4Error e_dem = ert_.set_entry(
                b.pair.vram_layer, b.pair.vram_expert,
                Q4ExpertTier::LOC_RAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                ram_shadow_format(old_rslot),
                old_is_bnd,
                kErtInvalidVramSlot,
                old_rslot,
                old_rptr,
                num_l);
            if (e_dem != Q4Error::OK) {
                if (err) *err = std::string("execute_ram4p5_vram_swaps: elastic demote failed: ") + q4_error_name(e_dem);
                return to_q4_status(e_dem);
            }

            // Promote candidate into the elastic VRAM slot, preserving its own RAM 4.5-bpw shadow.
            const Q4Error e_pro = ert_.set_entry(
                b.pair.ram_layer, b.pair.ram_expert,
                Q4ExpertTier::LOC_VRAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                r_is_bnd,
                es.vram_slot,
                b.cand_ram_slot,
                b.ram_ptr,
                num_l);
            if (e_pro != Q4Error::OK) {
                if (err) *err = std::string("execute_ram4p5_vram_swaps: elastic promote failed: ") + q4_error_name(e_pro);
                return to_q4_status(e_pro);
            }

            ++promo_.pressure[es.layer_id].evictions;
            if (ram_shadow_format(old_rslot)) ++promo_.mid_decode_slab_evictions;
            promo_.promoted(b.pair.ram_layer, b.pair.ram_expert);
            es.layer_id  = static_cast<uint16_t>(b.pair.ram_layer);
            es.expert_id = static_cast<uint16_t>(b.pair.ram_expert);
            es.ram_format_id = ram_shadow_format(b.cand_ram_slot);
            es.ram_slot  = b.cand_ram_slot;
            es.ram_ptr   = b.ram_ptr;
            es.is_bnd    = r_is_bnd;
            es.active    = true;
        }
    }
    const Q4Error inv_err = ert_.verify_ert_hybrid_invariants(num_l, ert_.allow_exit_boundary_ram4p5());
    if (inv_err != Q4Error::OK) {
        if (err) *err = std::string("execute_ram4p5_vram_swaps: ERT invariant violation: ") + q4_error_name(inv_err);
        return to_q4_status(inv_err);
    }

    // Step C (H2D VRAM candidate write + ERT mirror upload + transfer->compute barrier in ONE submit)
    vkResetCommandBuffer(cmd_, 0u);
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        if (err) *err = "execute_ram4p5_vram_swaps: vkBeginCommandBuffer (Step C) failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    VkBufferCopy h2d_regions[kHeadlessLfuMaxSwapsCap]{};
    for (uint32_t i = 0u; i < batch_count; ++i) {
        h2d_regions[i].srcOffset = h2d_base_off + static_cast<uint64_t>(i) * kSlot4p5Bytes;
        h2d_regions[i].dstOffset = arena_.expert_slot_offset(batch[i].vram_slot);
        h2d_regions[i].size      = kSlot4p5Bytes;
    }
    vkCmdCopyBuffer(cmd_, staging_.buffer(), arena_.buffer(), batch_count, h2d_regions);
    if (arena_.elastic_vram_enabled()) {
        auto status = record_tail_placement(arena_.hot_expert_slot_count(), staging_.buffer(), 0);
        if (!is_ok(status)) return status;
    }
    // The final placement and the H2D data share this submit.
    std::memcpy(staging_bytes + ert_stage_off, &ert_.raw_table(), kErtTableBytes);

    VkBufferCopy ert_region{};
    ert_region.srcOffset = ert_stage_off;
    ert_region.dstOffset = off_ert_mirror_;
    ert_region.size      = kErtTableBytes;
    vkCmdCopyBuffer(cmd_, staging_.buffer(), scratch_buf_.buf, 1u, &ert_region);

    VkMemoryBarrier h2d_mb{};
    h2d_mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    h2d_mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    h2d_mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd_,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0u, 1u, &h2d_mb, 0u, nullptr, 0u, nullptr);

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        if (err) *err = "execute_ram4p5_vram_swaps: vkEndCommandBuffer (Step C) failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    vkResetFences(dev, 1u, &fence_);
    if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS ||
        checked(vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
        if (err) *err = "execute_ram4p5_vram_swaps: submit/wait (Step C) failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    const auto t1 = std::chrono::steady_clock::now();
    telemetry_.promo_ms            += std::chrono::duration<double, std::milli>(t1 - t0).count();
    telemetry_.promo_ram_dma_count += batch_count;
    return Q4Status::OK;
}

Q4Status DecodeScheduler::reset_sequence(std::string* err) {
    if (!initialized_) return Q4Status::INVALID_ARGUMENT;
    last_logits_piggybacked_m_ = 0u;

    Q4Status st = zero_vram_buf(gdn_s_buf_[0], err);
    if (!is_ok(st)) return st;
    if (gdn_s_buf_[1].buf != gdn_s_buf_[0].buf) {
        st = zero_vram_buf(gdn_s_buf_[1], err);
        if (!is_ok(st)) return st;
    }

    // Zero persistent conv/PLE/QSA-tail ping-pong + replay regions inside scratch_buf_
    VkDevice dev = vk_.device();
    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) return Q4Status::VK_COMMAND_FAILED;

    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_gdn_conv_[0], kKvcGdnConv1dBytes, 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_gdn_conv_[1], kKvcGdnConv1dBytes, 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_gdn_conv_rep_, kKvcGdnConv1dBytes, 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_ple_conv_[0], kKvcEngramConv1dBytes, 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_ple_conv_[1], kKvcEngramConv1dBytes, 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_ple_conv_rep_, 3ULL * 8192ULL * sizeof(float), 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_qsa_tail_[0], kKvcQsaIdxTailBytes, 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_qsa_tail_[1], kKvcQsaIdxTailBytes, 0u);
    vkCmdFillBuffer(cmd_, scratch_buf_.buf, off_qsa_tail_rep_,
                    kNumTotalQsaLayers * 3ULL * kIndexerHeadDim * sizeof(float), 0u);
    if (arena_.qsa_idx_slab_count() > 0u) {
        const uint64_t idx_bytes = static_cast<uint64_t>(arena_.qsa_idx_slab_count()) * kQsaSlabBytes;
        const uint64_t idx_off   = arena_.arena_bytes() - idx_bytes;
        vkCmdFillBuffer(cmd_, arena_.buffer(), idx_off, idx_bytes, 0u);
    }

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) return Q4Status::VK_COMMAND_FAILED;
    vkResetFences(dev, 1u, &fence_);
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd_;
    if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS ||
        checked(vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    seq_len_               = 0u;
    gdn_state_buf_idx_     = 0u;
    mtp_used_since_reset_  = false;
    staged_route_active_m_ = 0u;
    engram_ctx_[0]         = kEosTokenId;
    engram_ctx_[1]         = kEosTokenId;
    token_history_.clear();
    if (!session_lfu_warmed_) {
        promo_.reset_all();
        if (promo_.headless_lfu_active()) promo_.seed_headless_vram_prior(ert_);
    }
    init_draft_shortlist();
    if (arena_.elastic_vram_enabled() && elastic_active_count_ < elastic_slots_.size()) {
        st = repopulate_elastic_slots_for_seq_len(0u, err);
        if (!is_ok(st)) return st;
    }
    return Q4Status::OK;
}

void DecodeScheduler::init_draft_shortlist() noexcept {
    draft_shortlist_k_ = (cfg_.draft_shortlist_k > 0u && cfg_.draft_shortlist_k < kVocabSize)
                             ? std::min(cfg_.draft_shortlist_k, kDraftShortlistMaxK)
                             : 0u;
    if (draft_shortlist_k_ == 0u) {
        draft_shortlist_ids_.clear();
        draft_shortlist_bitmap_.clear();
        draft_shortlist_dirty_ = false;
        return;
    }
    draft_shortlist_ids_.resize(draft_shortlist_k_);
    draft_shortlist_bitmap_.assign((kVocabSize + 7u) / 8u, 0u);
    auto set_bit = [&](uint32_t id) noexcept {
        if (id < kVocabSize) {
            draft_shortlist_bitmap_[id >> 3u] |= static_cast<uint8_t>(1u << (id & 7u));
        }
    };

    const uint32_t n_freq = std::min(kDraftShortlistBaseFreq, draft_shortlist_k_);
    uint32_t idx = 0u;
    for (uint32_t id = 0u; id < n_freq; ++id) {
        draft_shortlist_ids_[idx++] = id;
        set_bit(id);
    }
    for (uint32_t s = 0u; s < kDraftShortlistSpecialCount && idx < draft_shortlist_k_; ++s) {
        const uint32_t sid = kDraftShortlistSpecialStart + s;
        if (sid < kVocabSize) {
            draft_shortlist_ids_[idx++] = sid;
            set_bit(sid);
        }
    }
    draft_shortlist_dyn_start_  = idx;
    draft_shortlist_dyn_cursor_ = idx;
    uint32_t fill_id = n_freq;
    while (idx < draft_shortlist_k_ && fill_id < kVocabSize) {
        if ((draft_shortlist_bitmap_[fill_id >> 3u] & (1u << (fill_id & 7u))) == 0u) {
            draft_shortlist_ids_[idx++] = fill_id;
            set_bit(fill_id);
        }
        ++fill_id;
    }
    draft_shortlist_dirty_ = true;
}

void DecodeScheduler::note_shortlist_tokens(const uint32_t* toks, uint32_t count) noexcept {
    if (draft_shortlist_k_ == 0u || toks == nullptr || count == 0u ||
        draft_shortlist_dyn_start_ >= draft_shortlist_k_) {
        return;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t tid = toks[i];
        if (tid >= kVocabSize) continue;
        if ((draft_shortlist_bitmap_[tid >> 3u] & (1u << (tid & 7u))) != 0u) continue;
        const uint32_t old_id = draft_shortlist_ids_[draft_shortlist_dyn_cursor_];
        if (old_id < kVocabSize) {
            draft_shortlist_bitmap_[old_id >> 3u] &= static_cast<uint8_t>(~(1u << (old_id & 7u)));
        }
        draft_shortlist_ids_[draft_shortlist_dyn_cursor_] = tid;
        draft_shortlist_bitmap_[tid >> 3u] |= static_cast<uint8_t>(1u << (tid & 7u));
        ++draft_shortlist_dyn_cursor_;
        if (draft_shortlist_dyn_cursor_ >= draft_shortlist_k_) {
            draft_shortlist_dyn_cursor_ = draft_shortlist_dyn_start_;
        }
        draft_shortlist_dirty_ = true;
    }
}

Q4Status DecodeScheduler::sync_draft_shortlist_if_dirty(std::string* err) {
    if (!draft_shortlist_dirty_ || draft_shortlist_k_ == 0u || scratch_buf_.buf == VK_NULL_HANDLE) {
        return Q4Status::OK;
    }
    const Q4Status st = upload_to_vram(
        draft_shortlist_ids_.data(),
        static_cast<size_t>(draft_shortlist_k_) * sizeof(uint32_t),
        scratch_buf_.buf, off_draft_shortlist_, err);
    if (!is_ok(st)) return st;
    draft_shortlist_dirty_ = false;
    return Q4Status::OK;
}

// Called inside a quiescent transfer CB. Scratch is one newly reclaimed slot
// before KV zeroing, or an already consumed upload region after promotion.
Q4Status DecodeScheduler::record_tail_placement(uint32_t cap, VkBuffer temp, VkDeviceSize offset) {
    const auto first = arena_.base_hot_expert_slot_count();
    if (cap <= first) return Q4Status::OK;
    auto move = [&](VkBuffer from, uint64_t a, VkBuffer to, uint64_t b) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy region{a, b, kSlot4p5Bytes};
        vkCmdCopyBuffer(cmd_, from, to, 1, &region);
    };
    auto status = pack_native_tail(elastic_slots_, cap, [&](auto& source, auto& dst) {
        auto* src = &source;
        const auto a = arena_.expert_slot_offset(src->vram_slot);
        const auto b = arena_.expert_slot_offset(dst.vram_slot);
        move(arena_.buffer(), a, temp, offset);
        move(arena_.buffer(), b, arena_.buffer(), a);
        move(temp, offset, arena_.buffer(), b);
        std::swap(*src, dst);
        std::swap(src->vram_slot, dst.vram_slot);
        for (auto* x : {&*src, &dst}) {
            const auto status = ert_.set_entry(x->layer_id, x->expert_id, Q4ExpertTier::LOC_VRAM_SLOT,
                Q4ErtLockState::UNLOCKED, 0, x->is_bnd, x->vram_slot, x->ram_slot, x->ram_ptr,
                q4k_.header().num_layers);
            if (status != Q4Error::OK) return status;
        }
        return Q4Error::OK;
    });
    return to_q4_status(status);
}

void DecodeScheduler::report_residency() const {
    std::fprintf(stderr, "[residency] blocked_exit_cap=%llu blocked_asym_shadow=%llu mid_decode_slab_evictions=%llu\n",
                 (unsigned long long)promo_.blocked_exit_cap, (unsigned long long)promo_.blocked_asym_shadow,
                 (unsigned long long)promo_.mid_decode_slab_evictions);
    uint32_t tail = 0;
    for (auto it = elastic_slots_.rbegin(); it != elastic_slots_.rend(); ++it) {
        if (!it->active) continue;
        if (ram_shadow_format(it->ram_slot) || tail == kPrefillReserve) break;
        ++tail;
    }
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.starts_with("VmRSS:")) {
            std::fprintf(stderr, "[memory] rss_mib=%.1f swap_kib=%llu mem_available_mib=%.1f\n",
                std::strtoull(line.c_str()+6, nullptr, 10)/1024.,
                static_cast<unsigned long long>(query_process_vm_swap_kib()),
                sample_meminfo().mem_available_kib/1024.);
            break;
        }
    }
    unsigned protected_count = 0, active = 0, exits = 0;
    for (const auto& slot : elastic_slots_) {
        if (!slot.active) continue;
        ++active;
        exits += is_exit_boundary_layer(slot.layer_id, kNumLayers);
        protected_count += promo_.protected_hot(slot.layer_id, slot.expert_id);
    }
    std::fprintf(stderr, "[residency] elastic_exits=%u elastic_active=%u mid_exit_cap=%u\n",
                 exits, active, active / 5u);
    std::fprintf(stderr, "[residency] protected_hot=%u ram4p5_promos=%llu promo_ms=%.3f\n",
        protected_count, static_cast<unsigned long long>(telemetry_.promo_ram_dma_count), telemetry_.promo_ms);
    const bool layers = std::getenv("Q4_RESIDENCY_LAYERS") != nullptr;
    uint64_t promos = 0, evictions = 0, moves = 0;
    for (unsigned l = 2; l < 40; ++l) {
        const auto& p = promo_.pressure[l];
        promos += p.promotions;
        evictions += p.evictions;
        moves += p.relocations;
        if (!layers) continue;
        unsigned residents = 0;
        for (unsigned e = 0; e < kExpertsPerLayer; ++e)
            residents += ert_get_tier(ert_.entry(l, e)) == Q4ExpertTier::LOC_VRAM_SLOT;
        std::fprintf(stderr, "[layer] L%02u wait_ema_us=%.2f pressure=%.3f score_multiplier=%.3f "
            "resident_experts=%u promotions=%lu evictions=%lu kv_relocations=%lu\n", l, p.wait_us,
            (p.multiplier()-1)/2, promo_.weighted ? p.multiplier() : 1., residents,
            p.promotions, p.evictions, p.relocations);
    }
    std::fprintf(stderr, "[residency] weighted_promos=%lu weighted_evictions=%lu kv_relocations=%lu "
        "borrowable_ram4p5_slots=%u decode_disk_misses=%llu hq2_promo_violations=%llu\n",
        promo_.weighted ? promos : 0ul, promo_.weighted ? evictions : 0ul, moves, tail,
        (unsigned long long)telemetry_.total_disk_misses, (unsigned long long)telemetry_.hq2_promo_violations);
}

Q4Status DecodeScheduler::ensure_kv_capacity(uint32_t target_seq_len, std::string* err) {
    if (!initialized_ || !arena_.elastic_vram_enabled()) {
        return Q4Status::OK;
    }
    const uint32_t old_slabs = arena_.active_kv_slab_count();
    const uint32_t req_slabs = arena_.required_kv_slabs(target_seq_len, 4u, 16u);
    if (req_slabs <= old_slabs) {
        return Q4Status::OK;
    }
    const uint32_t old_cap = arena_.hot_expert_slot_count();
    const uint32_t new_hot_cap = arena_.set_active_kv_slabs(req_slabs);
    promo_.set_total_vram_hot_slots(new_hot_cap);

    // Zero newly reclaimed top-down KV slabs (previously occupied by NVFP4 elastic
    // expert weights) so unprefilled Layer-10 MTP QSA pages never contain raw weight
    // bytes / NaNs when MTP drafts at pos >= 2048.
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd_, 0u);
        if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
            if (err) *err = "ensure_kv_capacity: vkBeginCommandBuffer failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
        // Sources and surviving destinations are pairwise disjoint.
        auto barrier = [&] {
            VkMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        };
        auto heat = [&](const ElasticSlotInfo& x) { return promo_.score(x.layer_id, x.expert_id); };
        std::array<VkBufferCopy, 64> copies;
        uint32_t count = 0;
        barrier();
        auto flush = [&] {
            if (count) vkCmdCopyBuffer(cmd_, arena_.buffer(), arena_.buffer(), count, copies.data());
            count = 0;
        };
        const auto result = retain_survivors(elastic_slots_, new_hot_cap, heat, [&](auto& hi, auto& lo) {
            auto* cold = &lo;
            copies[count++] = {uint64_t(hi.vram_slot) * kSlot4p5Bytes,
                               arena_.expert_slot_offset(cold->vram_slot), kSlot4p5Bytes};
            if (count == copies.size()) flush();
            ++promo_.pressure[hi.layer_id].relocations;
            std::swap(hi, *cold);
            std::swap(hi.vram_slot, cold->vram_slot);
            const auto status = ert_.set_entry(cold->layer_id, cold->expert_id,
                Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED, 0, cold->is_bnd,
                cold->vram_slot, cold->ram_slot, cold->ram_ptr, q4k_.header().num_layers);
            return status;
        });
        if (result != Q4Error::OK) return to_q4_status(result);
        flush();
        if (old_cap > new_hot_cap) {
            auto st = record_tail_placement(new_hot_cap, arena_.buffer(), uint64_t(new_hot_cap) * kSlot4p5Bytes);
            if (!is_ok(st)) return st;
        }
        barrier();
        for (uint32_t s = old_slabs; s < req_slabs; ++s) {
            const uint64_t off = arena_.kv_slab_offset(s);
            if (off > 0ULL) {
                vkCmdFillBuffer(cmd_, arena_.buffer(), off, kQsaSlabBytes, 0u);
            }
        }
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
            if (err) *err = "ensure_kv_capacity: vkEndCommandBuffer failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers    = &cmd_;
        vkResetFences(vk_.device(), 1u, &fence_);
        if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS ||
            checked(vkWaitForFences(vk_.device(), 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
            if (err) *err = "ensure_kv_capacity: zero reclaimed KV slabs failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
    }
    const uint32_t num_l = q4k_.header().num_layers;
    uint32_t evicted_now = 0u;
    for (auto& slot : elastic_slots_) {
        if (slot.active && slot.vram_slot >= new_hot_cap) {
            const uint8_t restored_fmt = ram_shadow_format(slot.ram_slot);
            const Q4Error ee = ert_.set_entry(
                slot.layer_id, slot.expert_id,
                Q4ExpertTier::LOC_RAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                restored_fmt,
                slot.is_bnd,
                kErtInvalidVramSlot,
                slot.ram_slot,
                slot.ram_ptr,
                num_l);
            if (ee != Q4Error::OK) {
                if (err) *err = std::string("Elastic VRAM eviction ERT update failed: ") + q4_error_name(ee);
                return to_q4_status(ee);
            }
            slot.active = false;
            --elastic_active_count_;
            ++evicted_now;
            ++promo_.pressure[slot.layer_id].evictions;
            ++telemetry_.elastic_evictions;
        }
    }
    telemetry_.elastic_vram_slots = elastic_active_count_;
    if (evicted_now > 0u) {
        const Q4Error inv = ert_.verify_ert_hybrid_invariants(num_l, unpin_exit_bnd_cached_);
        if (inv != Q4Error::OK) {
            if (err) *err = std::string("HQ invariant violation after elastic eviction: ") + q4_error_name(inv);
            return to_q4_status(inv);
        }
        return sync_ert_to_gpu(err);
    }
    return Q4Status::OK;
}

Q4Status DecodeScheduler::repopulate_elastic_slots_for_seq_len(uint32_t target_seq_len, std::string* err) {
    if (!initialized_ || !arena_.elastic_vram_enabled() || elastic_slots_.empty()) {
        return Q4Status::OK;
    }
    const uint32_t req_slabs = arena_.required_kv_slabs(target_seq_len, 4u, 16u);
    const uint32_t new_hot_cap = arena_.set_active_kv_slabs(req_slabs);
    promo_.set_total_vram_hot_slots(new_hot_cap);
    const uint32_t num_l = q4k_.header().num_layers;
    bool changed = false;
    uint32_t next = 2u * kExpertsPerLayer;
    // Reassign inactive identities before uploading. This also handles partial
    // re-expansion where only the lower part of the old tail fits.
    auto donor = elastic_slots_.begin();
    for (auto it = elastic_slots_.rbegin(); it != elastic_slots_.rend(); ++it) {
        if (it->active || it->vram_slot >= new_hot_cap || !ram_shadow_format(it->ram_slot)) continue;
        if (it->vram_slot + kPrefillReserve < new_hot_cap) break;
        while (donor != elastic_slots_.end() && donor->vram_slot < it->vram_slot &&
               (donor->active || ram_shadow_format(donor->ram_slot))) ++donor;
        if (donor == elastic_slots_.end() || donor->vram_slot >= it->vram_slot) break;
        std::swap(*donor, *it);
        std::swap(donor->vram_slot, it->vram_slot);
    }
    uint32_t reads = 0;
    std::unique_ptr<void, decltype(&std::free)> bounce(nullptr, &std::free);
    for (auto& slot : elastic_slots_) {
        if (!slot.active && slot.vram_slot < new_hot_cap && slot.ram_ptr != nullptr) {
            // Restore the same identity when its shadow is still available. Refill
            // Compact shadows require an intentional native slab read on reset.
            const auto usable = [&](uint32_t l, uint32_t e) {
                const auto& ent = ert_.entry(l, e);
                const auto r = ert_get_ram_slot(ent);
                return ert_get_tier(ent) == Q4ExpertTier::LOC_RAM_SLOT &&
                       ert_get_lock_state(ent) == Q4ErtLockState::UNLOCKED &&
                       r <= kErtMaxValidRamSlot && ert_.ram_slot_ptr(l, e);
            };
            if (!usable(slot.layer_id, slot.expert_id)) {
                while (next < num_l * kExpertsPerLayer &&
                       !usable(next / kExpertsPerLayer, next % kExpertsPerLayer)) ++next;
                if (next == num_l * kExpertsPerLayer) continue;
                slot.layer_id = static_cast<uint16_t>(next / kExpertsPerLayer);
                slot.expert_id = static_cast<uint16_t>(next % kExpertsPerLayer);
                slot.is_bnd = is_exit_boundary_layer(slot.layer_id, num_l);
                ++next;
            }
            slot.ram_slot = ert_get_ram_slot(ert_.entry(slot.layer_id, slot.expert_id));
            slot.ram_ptr = ert_.ram_slot_ptr(slot.layer_id, slot.expert_id);
            slot.ram_format_id = ram_shadow_format(slot.ram_slot);
            const uint64_t dst_off = arena_.expert_slot_offset(slot.vram_slot);
            if (slot.ram_format_id) {
                if (!bounce) {
                    void* ptr = nullptr;
                    if (posix_memalign(&ptr, kPageAlignBytes, kSlot4p5Bytes)) return Q4Status::OUT_OF_MEMORY;
                    bounce.reset(ptr);
                }
                auto status = q4k_.read_slot_4p5(ert_flat_index(slot.layer_id, slot.expert_id),
                    static_cast<Q4Nvfp4ExpertSlot*>(bounce.get()), false, err);
                if (!is_ok(status)) return status;
                ++reads;
            }
            Q4Status st = upload_to_vram(slot.ram_format_id ? bounce.get() : slot.ram_ptr, sizeof(Q4Nvfp4ExpertSlot), arena_.buffer(), dst_off, err);
            if (!is_ok(st)) return st;
            const Q4Error ee = ert_.set_entry(
                slot.layer_id, slot.expert_id,
                Q4ExpertTier::LOC_VRAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                slot.is_bnd,
                slot.vram_slot,
                slot.ram_slot,
                slot.ram_ptr,
                num_l);
            if (ee != Q4Error::OK) return to_q4_status(ee);
            slot.active = true;
            ++elastic_active_count_;
            changed = true;
        }
    }
    telemetry_.elastic_vram_slots = elastic_active_count_;
    if (changed) {
        std::fprintf(stderr, "[residency] reset_slab_reads=%u\n", reads);
        const Q4Error inv = ert_.verify_ert_hybrid_invariants(num_l, unpin_exit_bnd_cached_);
        if (inv != Q4Error::OK) return to_q4_status(inv);
        return sync_ert_to_gpu(err);
    }
    return Q4Status::OK;
}

void DecodeScheduler::commit_tokens(const uint32_t* token_ids, uint32_t count) noexcept {
    if (token_ids == nullptr || count == 0u) return;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t tid = token_ids[i];
        token_history_.push_back(tid);
        if (tid == kEosTokenId) {
            engram_ctx_[0] = kEosTokenId;
            engram_ctx_[1] = kEosTokenId;
        } else {
            engram_ctx_[0] = engram_ctx_[1];
            engram_ctx_[1] = tid;
        }
    }
    if (!committed_trace_path_.empty() && staged_route_active_m_) {
        const auto obs_m = std::min(count, staged_route_active_m_);
        _mm_lfence();
        const Q4RebarMailbox* rmb = rebar_.mailbox();
        for (uint32_t m = 0u; m < obs_m; ++m) {
            if (trace_token_meta_.size() == 512) queue_trace_shard();
            if (committed_trace_path_.empty()) break;
            Q4rtrTokenMeta tm{};
            tm.token_id         = token_ids[m];
            tm.seq_pos          = seq_len_ + m;
            tm.domain_id        = 0u;
            tm.phase            = 1u;
            tm.mtp_accepted_len = static_cast<uint8_t>(obs_m);
            trace_token_meta_.push_back(tm);

            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                Q4rtrLayerRecord rec{};
                const Q4RebarRouteTrace& rt = rmb->route_trace[l][m];
                std::memcpy(rec.expert_id, rt.expert_id, sizeof(rec.expert_id));
                std::memcpy(rec.weight_fp16, rt.weight_fp16, sizeof(rec.weight_fp16));
                rec.layer_id       = static_cast<uint8_t>(l);
                rec.layer_type     = ((q4k_.header().layer_types_mask >> l) & 1ULL) ? 1u : 0u;
                rec.flags          = static_cast<uint16_t>(rt.valid_flags & 0xFFFFu);
                rec.router_entropy = rt.router_entropy;
                trace_records_.push_back(rec);
            }
        }
        if (!promo_.headless_lfu_active()) staged_route_active_m_ = 0;
    }
    seq_len_ += count;
    note_shortlist_tokens(token_ids, count);
    for (uint32_t i = 0u; i < count; ++i) {
        promo_.on_token_complete();
    }

    // Milestone 1F Slice 3: Headless Submit-Boundary TinyLFU (Zero-NVMe RAM<->VRAM 4.5-bpw Swap).
    // Strictly fed token-by-token over committed prefix [0..obs_m-1] so rejected MTP drafts never
    // perturb TinyLFU state AND M=2/M=3 always evaluate cadence swaps at the exact same committed
    // token boundaries (16, 32, 48, ...) with the exact same heat table as M=1.
    if (promo_.headless_lfu_active() && staged_route_active_m_ > 0u) {
        const uint32_t obs_m = std::min(count, staged_route_active_m_);
        staged_route_active_m_ = 0u;

        _mm_lfence();
        const Q4RebarMailbox* rmb = rebar_.mailbox();
        const uint32_t num_l = q4k_.header().num_layers;
        for (uint32_t m = 0u; m < obs_m; ++m) {
            const auto obs_t0 = std::chrono::steady_clock::now();
            for (uint32_t l = 2u; l < num_l; ++l) {
                uint64_t packed_eids = 0ULL;
                std::memcpy(&packed_eids, rmb->route_trace[l][m].expert_id, sizeof(packed_eids));
                uint8_t eids[kTopK];
                std::memcpy(eids, &packed_eids, sizeof(eids));
                promo_.observe_committed_layer_routing(l, eids, kTopK);
            }
            const auto obs_t1 = std::chrono::steady_clock::now();
            lfu_observe_ms_total_ += std::chrono::duration<double, std::milli>(obs_t1 - obs_t0).count();
            ++lfu_observe_calls_;

            const bool swap_due = promo_.advance_headless_committed_tokens(1u);
            if (swap_due) {
                promo_.select_headless_lfu_swaps(ert_, &headless_lfu_swaps_, uring_pool_.num_slots_4p5());
                if (!headless_lfu_swaps_.empty()) {
                    std::string swap_err;
                    const Q4Status sst = execute_ram4p5_vram_swaps(headless_lfu_swaps_, &swap_err);
                    if (is_ok(sst)) session_lfu_warmed_ = true;
                    if (!is_ok(sst)) {
                        std::fprintf(stderr, "[qwen4_lfu] execute_ram4p5_vram_swaps failed (%s): %s\n",
                                     q4_status_name(sst), swap_err.c_str());
                    }
                }
                promo_.note_headless_swap_batch_result(static_cast<uint32_t>(headless_lfu_swaps_.size()));
            }
            promo_.maybe_age_headless_heat();
        }
    }
}

uint64_t DecodeScheduler::query_process_vm_swap_kib() noexcept {
    std::ifstream ifs("/proc/self/status");
    if (!ifs) return 0ULL;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmSwap:", 0u) == 0u) {
            const char* p = line.c_str() + 7u;
            while (*p == ' ' || *p == '\t') ++p;
            return static_cast<uint64_t>(std::strtoull(p, nullptr, 10));
        }
    }
    return 0ULL;
}

GpuDpmStatus DecodeScheduler::query_gpu_dpm_status(const std::string& drm_card_path) {
    GpuDpmStatus out{};
    out.drm_device_path = drm_card_path;
    auto read_trimmed = [](const std::string& p) -> std::string {
        std::ifstream f(p);
        if (!f) return "unavailable";
        std::string s;
        std::getline(f, s);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        return s;
    };
    auto read_active_dpm = [](const std::string& p) -> std::string {
        std::ifstream f(p);
        if (!f) return "unavailable";
        std::string line;
        while (std::getline(f, line)) {
            if (line.find('*') != std::string::npos) {
                while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
                    line.pop_back();
                }
                return line;
            }
        }
        return "unknown";
    };
    out.perf_level  = read_trimmed(drm_card_path + "/power_dpm_force_performance_level");
    out.sclk_active = read_active_dpm(drm_card_path + "/pp_dpm_sclk");
    out.mclk_active = read_active_dpm(drm_card_path + "/pp_dpm_mclk");
    return out;
}

void DecodeScheduler::service_cpu_moe_request(uint32_t req_seq) noexcept {
    _mm_lfence();
    Q4RebarMailbox* mb = rebar_.mailbox();
    const uint32_t raw_misses = static_cast<const volatile uint32_t&>(mb->ctrl.num_misses);
    const uint32_t raw_m      = static_cast<const volatile uint32_t&>(mb->ctrl.active_m);
    const uint32_t num_misses = std::min(raw_misses, kRebarMaxMisses);
    const uint32_t active_m   = std::clamp(raw_m, 1u, kRebarMaxM);
    const uint32_t num_layers = q4k_.header().num_layers;

    for (uint32_t m = 0u; m < active_m; ++m) {
        std::memcpy(cpu_x_cache_[m], mb->gpu_to_cpu_x[m], kHiddenDim * sizeof(float));
        std::memset(cpu_accum_[m], 0, kHiddenDim * sizeof(float));
    }
    if (cpu_moe_int8_act_) {
        for (uint32_t m = 0u; m < active_m; ++m) {
            cpu::quantize_act_q8_blk16(cpu_x_cache_[m],
                                       static_cast<int>(kHiddenDim),
                                       cpu_x_q8_.q[m],
                                       cpu_x_q8_.s[m]);
        }
    }

    struct GroupedMiss {
        uint32_t layer_id  = 0u;
        uint32_t expert_id = 0u;
        uint8_t  format_id = 0u;
        uint32_t m_count   = 0u;
        uint32_t m_idx[kRebarMaxM]{};
        uint32_t miss_idx[kRebarMaxM]{};
    };

    // Per-(token_m, topk_slot) lookup for canonical k=0..7 FP32 summation order (0-ULP vs M=1!)
    uint32_t canonical_miss_idx[kRebarMaxM][kTopK];
    float    canonical_weight[kRebarMaxM][kTopK]{};
    for (uint32_t m = 0u; m < kRebarMaxM; ++m) {
        for (uint32_t k = 0u; k < kTopK; ++k) {
            canonical_miss_idx[m][k] = UINT32_MAX;
        }
    }

    GroupedMiss groups[kRebarMaxMisses]{};
    uint32_t num_groups = 0u;

    for (uint32_t i = 0u; i < num_misses; ++i) {
        const Q4RebarMissDesc desc = mb->misses[i];
        const uint32_t expert_id   = desc.packed_meta & 0xFFu;
        const uint32_t layer_id    = (desc.packed_meta >> 8u) & 0xFFu;
        const uint32_t token_m     = (desc.packed_meta >> 16u) & 0xFu;
        const uint32_t topk_slot   = (desc.packed_meta >> 20u) & 0xFu;
        const uint8_t  fmt_id      = rebar_miss_format_id(desc.ram_slot_and_fmt);
        if (token_m >= active_m) continue;

        if (is_boundary_layer(layer_id, num_layers)) {
            ++telemetry_.boundary_cpu_misses;
            if (is_entry_boundary_layer(layer_id, num_layers)) {
                ++telemetry_.entry_boundary_cpu_misses;
            } else if (is_exit_boundary_layer(layer_id, num_layers)) {
                ++l2_l39_cpu_misses_;
                if (ert_get_tier(ert_.entry(layer_id, expert_id)) == Q4ExpertTier::LOC_RAM_SLOT &&
                    fmt_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                    ++telemetry_.exit_boundary_ram4p5_hits;
                }
            }
        } else {
            ++telemetry_.interior_cpu_misses;
            ++l2_l39_cpu_misses_;
        }
        ++telemetry_.total_cpu_misses;

        if (topk_slot < kTopK) {
            canonical_miss_idx[token_m][topk_slot] = i;
            canonical_weight[token_m][topk_slot]   = desc.router_weight;
        }

        uint32_t g_idx = num_groups;
        for (uint32_t g = 0u; g < num_groups; ++g) {
            if (groups[g].layer_id == layer_id && groups[g].expert_id == expert_id) {
                g_idx = g;
                break;
            }
        }
        if (g_idx == num_groups) {
            groups[g_idx].layer_id  = layer_id;
            groups[g_idx].expert_id = expert_id;
            groups[g_idx].format_id = fmt_id;
            groups[g_idx].m_count   = 0u;
            ++num_groups;
        }
        if (groups[g_idx].m_count < kRebarMaxM) {
            const uint32_t s = groups[g_idx].m_count++;
            groups[g_idx].m_idx[s]    = token_m;
            groups[g_idx].miss_idx[s] = i;
        }
    }

    uint32_t status = 0u;
    uint32_t eval_count = 0u;

    // Partition misses into RAM-resident (5-core cooperative AVX2) vs LOC_DISK_ONLY (5-worker parallel pread+AVX2)
    uint32_t disk_group_indices[kRebarMaxMisses]{};
    uint32_t num_disk_groups = 0u;

    const bool is_wayland = (cfg_.profile == Q4RuntimeProfile::WAYLAND_32K);

    for (uint32_t g = 0u; g < num_groups; ++g) {
        const auto& grp = groups[g];
        void* slot_ptr = ert_.ram_slot_ptr(grp.layer_id, grp.expert_id);
        if (slot_ptr == nullptr) {
            disk_group_indices[num_disk_groups++] = g;
            continue;
        }

        // Slice 6 Part A: Headless Layers L2..L39 participate Core 0 (6 physical cores No-SMT).
        // Wayland and L0..L1 (Engram io_uring in flight) stay strictly at 5 workers (Cores 1..5).
        const bool caller_participates = !is_wayland && (grp.layer_id >= 2u);
        const int m_eff = static_cast<int>(grp.m_count);
        auto* cost = layer_costs && grp.layer_id < 40 ? &(*layer_costs)[grp.layer_id] : nullptr;
        auto start = cost ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cpu_moe_int8_act_ && (m_eff <= 3 || (cost && profile_i8_m4 && m_eff == 4))) {
            const int8_t* xq_ptrs[4] = {
                cpu_x_q8_.q[grp.m_idx[0]],
                cpu_x_q8_.q[grp.m_idx[m_eff > 1 ? 1 : 0]],
                cpu_x_q8_.q[grp.m_idx[m_eff > 2 ? 2 : 0]],
                cpu_x_q8_.q[grp.m_idx[m_eff > 3 ? 3 : 0]],
            };
            const float* xs_ptrs[4] = {
                cpu_x_q8_.s[grp.m_idx[0]],
                cpu_x_q8_.s[grp.m_idx[m_eff > 1 ? 1 : 0]],
                cpu_x_q8_.s[grp.m_idx[m_eff > 2 ? 2 : 0]],
                cpu_x_q8_.s[grp.m_idx[m_eff > 3 ? 3 : 0]],
            };
            if (grp.format_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                cpu::avx2_nvfp4_expert_swiglu_i8(
                    workers_, *reinterpret_cast<const Q4Nvfp4ExpertSlot*>(slot_ptr),
                    nullptr, xq_ptrs, xs_ptrs, m_eff, &cpu_mid_q8_scratch_, &cpu_y_sub_[0][0],
                    caller_participates);
            } else {
                cpu::avx2_cold3p5_expert_swiglu_i8(
                    workers_, *reinterpret_cast<const Q4Cold3p5ExpertSlot*>(slot_ptr),
                    nullptr, xq_ptrs, xs_ptrs, m_eff, &cpu_mid_q8_scratch_, &cpu_y_sub_[0][0],
                    caller_participates);
            }
        } else {
            for (uint32_t k = 0u; k < grp.m_count; ++k) {
                std::memcpy(cpu_x_sub_[k], cpu_x_cache_[grp.m_idx[k]], kHiddenDim * sizeof(float));
            }

            if (grp.format_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                cpu::avx2_nvfp4_expert_swiglu(
                    workers_, *reinterpret_cast<const Q4Nvfp4ExpertSlot*>(slot_ptr),
                    &cpu_x_sub_[0][0], m_eff, &cpu_mid_scratch_[0][0], &cpu_y_sub_[0][0],
                    caller_participates);
            } else {
                cpu::avx2_cold3p5_expert_swiglu(
                    workers_, *reinterpret_cast<const Q4Cold3p5ExpertSlot*>(slot_ptr),
                    &cpu_x_sub_[0][0], m_eff, &cpu_mid_scratch_[0][0], &cpu_y_sub_[0][0],
                    caller_participates);
            }
        }

        if (cost) {
            cost->kernels_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
            if (!grp.format_id) cost->native_assignments += grp.m_count;
            ++cost->unique;
            cost->assignments += grp.m_count;
            cost->fmt45 += grp.format_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
            ++cost->masks[grp.m_count - 1];
        }
        for (uint32_t k = 0u; k < grp.m_count; ++k) {
            std::memcpy(cpu_miss_out_[grp.miss_idx[k]], cpu_y_sub_[k], kHiddenDim * sizeof(float));
        }
        ++eval_count;
    }

    // Honest parallel LOC_DISK_ONLY / uniform-4.5 evaluation across all 5 pinned workers (ZERO silent skips!)
    if (num_disk_groups > 0u) {
        telemetry_.total_disk_misses += num_disk_groups;

        struct DiskEvalCtx {
            DecodeScheduler* self;
            const GroupedMiss* groups;
            const uint32_t* disk_indices;
            uint32_t num_disk;
            uint32_t num_layers;
            std::atomic<uint32_t> err_flag{0u};
        };

        DiskEvalCtx dctx{this, groups, disk_group_indices, num_disk_groups, num_layers, {0u}};
        auto disk_worker = [](int tid, int num_workers, void* raw) {
            auto* ctx = static_cast<DiskEvalCtx*>(raw);
            auto* self = ctx->self;
            const uint32_t widx = static_cast<uint32_t>(tid) % kDiskBounceWorkers;
            alignas(64) float local_x[kRebarMaxM][kHiddenDim];
            alignas(64) float local_y[kRebarMaxM][kHiddenDim];

            for (uint32_t idx = static_cast<uint32_t>(tid); idx < ctx->num_disk; idx += static_cast<uint32_t>(num_workers)) {
                const auto& grp = ctx->groups[ctx->disk_indices[idx]];
                const int m_eff = static_cast<int>(grp.m_count);
                for (uint32_t k = 0u; k < grp.m_count; ++k) {
                    std::memcpy(local_x[k], self->cpu_x_cache_[grp.m_idx[k]], kHiddenDim * sizeof(float));
                }

                const uint32_t flat_idx = ert_flat_index(grp.layer_id, grp.expert_id);
                const bool use_4p5 = self->force_uniform_4p5_cpu_ ||
                                     is_boundary_layer(grp.layer_id, ctx->num_layers) ||
                                     (grp.format_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW));
                bool ok = false;
                if (use_4p5 && self->disk_bounce_4p5_[widx] != nullptr &&
                    is_ok(self->q4k_.read_slot_4p5(flat_idx, self->disk_bounce_4p5_[widx], false))) {
                    if (self->cpu_moe_int8_act_ && m_eff <= 3) {
                        const int8_t* xq_ptrs[4] = {
                            self->cpu_x_q8_.q[grp.m_idx[0]],
                            self->cpu_x_q8_.q[grp.m_idx[m_eff > 1 ? 1 : 0]],
                            self->cpu_x_q8_.q[grp.m_idx[m_eff > 2 ? 2 : 0]],
                            self->cpu_x_q8_.q[grp.m_idx[0]],
                        };
                        const float* xs_ptrs[4] = {
                            self->cpu_x_q8_.s[grp.m_idx[0]],
                            self->cpu_x_q8_.s[grp.m_idx[m_eff > 1 ? 1 : 0]],
                            self->cpu_x_q8_.s[grp.m_idx[m_eff > 2 ? 2 : 0]],
                            self->cpu_x_q8_.s[grp.m_idx[0]],
                        };
                        cpu::avx2_nvfp4_expert_swiglu_i8_st(*self->disk_bounce_4p5_[widx], &local_x[0][0], xq_ptrs, xs_ptrs, m_eff, &local_y[0][0]);
                    } else {
                        cpu::avx2_nvfp4_expert_swiglu_st(*self->disk_bounce_4p5_[widx], &local_x[0][0], m_eff, &local_y[0][0]);
                    }
                    ok = true;
                } else if (!use_4p5 && self->disk_bounce_3p5_[widx] != nullptr &&
                           is_ok(self->q4k_.read_slot_3p5(flat_idx, self->disk_bounce_3p5_[widx], false))) {
                    if (self->cpu_moe_int8_act_ && m_eff <= 3) {
                        const int8_t* xq_ptrs[4] = {
                            self->cpu_x_q8_.q[grp.m_idx[0]],
                            self->cpu_x_q8_.q[grp.m_idx[m_eff > 1 ? 1 : 0]],
                            self->cpu_x_q8_.q[grp.m_idx[m_eff > 2 ? 2 : 0]],
                            self->cpu_x_q8_.q[grp.m_idx[0]],
                        };
                        const float* xs_ptrs[4] = {
                            self->cpu_x_q8_.s[grp.m_idx[0]],
                            self->cpu_x_q8_.s[grp.m_idx[m_eff > 1 ? 1 : 0]],
                            self->cpu_x_q8_.s[grp.m_idx[m_eff > 2 ? 2 : 0]],
                            self->cpu_x_q8_.s[grp.m_idx[0]],
                        };
                        cpu::avx2_cold3p5_expert_swiglu_i8_st(*self->disk_bounce_3p5_[widx], &local_x[0][0], xq_ptrs, xs_ptrs, m_eff, &local_y[0][0]);
                    } else {
                        cpu::avx2_cold3p5_expert_swiglu_st(*self->disk_bounce_3p5_[widx], &local_x[0][0], m_eff, &local_y[0][0]);
                    }
                    ok = true;
                }

                if (ok) {
                    for (uint32_t k = 0u; k < grp.m_count; ++k) {
                        std::memcpy(self->cpu_miss_out_[grp.miss_idx[k]], local_y[k], kHiddenDim * sizeof(float));
                    }
                } else {
                    ctx->err_flag.store(1u, std::memory_order_relaxed);
                    for (uint32_t k = 0u; k < grp.m_count; ++k) {
                        std::memset(self->cpu_miss_out_[grp.miss_idx[k]], 0, kHiddenDim * sizeof(float));
                    }
                }
            }
        };

        workers_.run_parallel(disk_worker, &dctx);
        if (dctx.err_flag.load(std::memory_order_relaxed) != 0u) {
            status = 1u;
        }
        eval_count += num_disk_groups;
    }

    // Canonical k=0..7 FP32 accumulation per token m -> 0-ULP identical to sequential M=1!
    for (uint32_t m = 0u; m < active_m; ++m) {
        float* dst = cpu_accum_[m];
        for (uint32_t k = 0u; k < kTopK; ++k) {
            const uint32_t mi = canonical_miss_idx[m][k];
            if (mi == UINT32_MAX) continue;
            const float w = canonical_weight[m][k];
            const float* src = cpu_miss_out_[mi];
            for (uint32_t d = 0u; d < kHiddenDim; ++d) {
                dst[d] += w * src[d];
            }
        }
        std::memcpy(mb->cpu_summed_partial[m], dst, kHiddenDim * sizeof(float));
    }
    _mm_sfence();
    rebar_.signal_cpu_done(req_seq, eval_count, status);
}

Q4Status DecodeScheduler::submit_cb_and_serve_rebar(VkCommandBuffer cmd,
                                                    bool run_engram_async,
                                                    const uint32_t* engram_tokens,
                                                    uint32_t active_m,
                                                    uint32_t engram_target_seq,
                                                    io::EngramFetchStats* out_engram_stats,
                                                    bool* out_engram_done,
                                                    std::string* err,
                                                    double* out_engram_ms,
                                                    double* out_cpu_ms,
                                                    double* out_gpu_wait_ms,
                                                    double* out_gpu_cb_ms) {
    const auto sub_t0 = std::chrono::steady_clock::now();
    VkDevice dev = vk_.device();
    vkResetFences(dev, 1u, &fence_);
    rebar_.mailbox()->ctrl.watchdog_tripped   = REBAR_WD_OK;
    rebar_.mailbox()->ctrl.gpu_moe_spin_ticks = 0ULL;
    _mm_sfence();

    uint32_t last_req_seq = rebar_.read_gpu_req_seq();
    uint32_t previous_layer = 40;
    uint64_t previous_ticks = 0;
    std::array<double, 40> waits{};
    // The next router publication follows the previous layer's merge poll.
    auto flush_wait = [&](uint64_t ticks) {
        if (previous_layer < 40 && ticks >= previous_ticks) {
            const double delta = (ticks - previous_ticks) * 0.01;
            waits[previous_layer] += delta;
            if (layer_costs) (*layer_costs)[previous_layer].wait_us += delta;
        }
        previous_ticks = ticks;
    };

    double engram_ms = 0.0;
    double cpu_ms    = 0.0;

    // M1E Slice 2: Non-blocking Core-0 Engram begin BEFORE vkQueueSubmit.
    // - 100% CLOCK cache hit: publish engram_done_seq immediately (0 GPU L1 stall!).
    // - NVMe miss: io_uring_submit() starts DMA right before GPU kick and overlaps with Layer 0!
    io::EngramAsyncFetchState engram_state{};
    io::EngramFetchStats engram_stats{};
    Q4Status engram_err_status = Q4Status::OK;
    if (run_engram_async) {
        const auto et0 = std::chrono::steady_clock::now();
        if (engram_.is_open() && uring_pool_.rings_initialized() && engram_tokens != nullptr) {
            const Q4Status bst = engram_.begin_fetch_batch(
                uring_pool_, engram_tokens, active_m, engram_ctx_,
                rebar_.mailbox()->engram_l1_rows, &engram_state, nullptr, &engram_stats, err);
            if (!is_ok(bst)) {
                rebar_.signal_engram_done(engram_target_seq, 0u, engram_stats.cache_hits, 1u);
                return bst;
            }
            if (!engram_state.in_flight) {
                _mm_sfence();
                rebar_.signal_engram_done(engram_target_seq, 0u, engram_stats.cache_hits, 0u);
                telemetry_.engram_cache_hits   += engram_stats.cache_hits;
                telemetry_.engram_cache_misses += engram_stats.cache_misses;
                if (out_engram_stats != nullptr) *out_engram_stats = engram_stats;
                if (out_engram_done != nullptr)  *out_engram_done  = true;
            }
        } else {
            std::memset(rebar_.mailbox()->engram_l1_rows, 0, sizeof(rebar_.mailbox()->engram_l1_rows));
            _mm_sfence();
            rebar_.signal_engram_done(engram_target_seq, 0u, 0u, 0u);
            if (out_engram_done != nullptr) *out_engram_done = true;
        }
        const auto et1 = std::chrono::steady_clock::now();
        engram_ms += std::chrono::duration<double, std::milli>(et1 - et0).count();
    }

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd;
    if (VkResult qres = checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)); qres != VK_SUCCESS) {
        // Drain any in-flight async Engram I/O before returning error
        while (engram_state.in_flight) {
            bool done = false;
            (void)engram_.poll_fetch_batch(uring_pool_, &engram_state, &done, nullptr, nullptr);
            if (!done) _mm_pause();
        }
        if (err) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "DecodeScheduler: vkQueueSubmit failed (VkResult=%d, active_m=%u, seq_len=%u)",
                          static_cast<int>(qres), active_m, seq_len_);
            *err = buf;
        }
        return Q4Status::VK_COMMAND_FAILED;
    }

    // Core-0 non-blocking dual-event loop: M_REBAR 5c AVX2 MoE + async ring_engram poll interleaved with vkGetFenceStatus
    VkResult fence_res = VK_NOT_READY;
    uint32_t idle_spins = 0u;
    while ((fence_res = checked(vkGetFenceStatus(dev, fence_))) == VK_NOT_READY) {
        bool did_work = false;

        if (engram_state.in_flight) {
            const auto pt0 = std::chrono::steady_clock::now();
            bool done = false;
            const Q4Status pst = engram_.poll_fetch_batch(
                uring_pool_, &engram_state, &done, &engram_stats, err);
            const auto pt1 = std::chrono::steady_clock::now();
            if (done || !is_ok(pst)) {
                engram_ms += std::chrono::duration<double, std::milli>(pt1 - pt0).count();
            }
            if (done) {
                did_work = true;
                _mm_sfence();
                rebar_.signal_engram_done(engram_target_seq, engram_stats.unique_pages_read,
                                          engram_stats.cache_hits, is_ok(pst) ? 0u : 1u);
                telemetry_.engram_cache_hits   += engram_stats.cache_hits;
                telemetry_.engram_cache_misses += engram_stats.cache_misses;
                if (out_engram_stats != nullptr) *out_engram_stats = engram_stats;
                if (out_engram_done != nullptr)  *out_engram_done  = true;
                if (!is_ok(pst) && is_ok(engram_err_status)) {
                    engram_err_status = pst;
                }
            }
        }

        const uint32_t req = rebar_.read_gpu_req_seq();
        if (req > last_req_seq) {
            did_work = true;
            const auto ct0 = std::chrono::steady_clock::now();
            if (layer_costs || collect_pressure_) {
                _mm_lfence();
                const volatile auto& ctrl = rebar_.mailbox()->ctrl;
                flush_wait(ctrl.gpu_moe_spin_ticks);
                previous_layer = ctrl.layer_id;
            }
            service_cpu_moe_request(req);
            const auto ct1 = std::chrono::steady_clock::now();
            cpu_ms += std::chrono::duration<double, std::milli>(ct1 - ct0).count();
            if (layer_costs && previous_layer < 40)
                (*layer_costs)[previous_layer].service_us += std::chrono::duration<double, std::micro>(ct1 - ct0).count();
            last_req_seq = req;
        }

        if (!did_work) {
            _mm_pause();
            if ((++idle_spins & 0xFFFFFu) == 0u) {
                const double waited_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - sub_t0).count();
                if (waited_ms > 15000.0) {
                    if (err) *err = "DecodeScheduler: host fence timeout (>15s, possible AMDGPU ring reset)";
                    return Q4Status::VK_COMMAND_FAILED;
                }
            }
        } else {
            idle_spins = 0u;
        }
    }

    // Trailing drain check for any in-flight Engram I/O (keeps ring_engram clean even on watchdog trip)
    while (engram_state.in_flight) {
        bool done = false;
        const Q4Status pst = engram_.poll_fetch_batch(uring_pool_, &engram_state, &done, &engram_stats, err);
        if (done) {
            _mm_sfence();
            rebar_.signal_engram_done(engram_target_seq, engram_stats.unique_pages_read,
                                      engram_stats.cache_hits, is_ok(pst) ? 0u : 1u);
            if (out_engram_done != nullptr) *out_engram_done = true;
            if (!is_ok(pst) && is_ok(engram_err_status)) engram_err_status = pst;
        } else {
            _mm_pause();
        }
    }

    // Trailing drain check for MoE
    const uint32_t trailing = rebar_.read_gpu_req_seq();
    if (trailing > last_req_seq) {
        const auto ct0 = std::chrono::steady_clock::now();
        service_cpu_moe_request(trailing);
        const auto ct1 = std::chrono::steady_clock::now();
        cpu_ms += std::chrono::duration<double, std::milli>(ct1 - ct0).count();
    }

    if (fence_res != VK_SUCCESS) {
        if (err) *err = "DecodeScheduler: vkGetFenceStatus failed (VK_ERROR_DEVICE_LOST)";
        return Q4Status::VK_COMMAND_FAILED;
    }

    const auto sub_t1 = std::chrono::steady_clock::now();
    const double total_sub_ms = std::chrono::duration<double, std::milli>(sub_t1 - sub_t0).count();
    _mm_lfence();
    const uint64_t spin_ticks = static_cast<const volatile uint64_t&>(rebar_.mailbox()->ctrl.gpu_moe_spin_ticks);
    // clockRealtimeEXT() is 100 MHz (10 ns/tick = 1e-5 ms/tick)
    if (layer_costs || collect_pressure_) flush_wait(spin_ticks);
    if (collect_pressure_)
        for (unsigned l = 2; l < waits.size(); ++l) promo_.observe_wait(l, waits[l]);
    const double gpu_spin_ms  = static_cast<double>(spin_ticks) * 1e-5;

    double cb_gpu_ms = 0.0;
    if (ts_pool_ != VK_NULL_HANDLE) {
        uint64_t ts[2]{};
        if (vkGetQueryPoolResults(dev, ts_pool_, 2u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0]) {
            const double period_ns = static_cast<double>(vk_.device_properties().limits.timestampPeriod);
            cb_gpu_ms = static_cast<double>(ts[1] - ts[0]) * period_ns * 1e-6;
        }
    }
    const double pure_gpu_ms = (cb_gpu_ms > 0.0)
                                   ? std::max(0.0, cb_gpu_ms - gpu_spin_ms)
                                   : std::max(0.0, total_sub_ms - cpu_ms - engram_ms);
    if (out_engram_ms != nullptr)   *out_engram_ms   += engram_ms;
    if (out_cpu_ms != nullptr)      *out_cpu_ms      += cpu_ms;
    if (out_gpu_wait_ms != nullptr) *out_gpu_wait_ms += gpu_spin_ms;
    if (out_gpu_cb_ms != nullptr)   *out_gpu_cb_ms   += pure_gpu_ms;

    if (!is_ok(engram_err_status)) {
        return engram_err_status;
    }

    const uint32_t wd = rebar_.read_watchdog_tripped();
    if (wd != REBAR_WD_OK) {
        if (wd == REBAR_WD_ENGRAM_TIMEOUT) {
            ++telemetry_.engram_watchdog_trips;
            if (err) *err = "DecodeScheduler: REBAR_WD_ENGRAM_TIMEOUT";
        } else {
            ++telemetry_.moe_watchdog_trips;
            if (err) *err = "DecodeScheduler: REBAR_WD_MOE_TIMEOUT";
        }
        return Q4Status::REBAR_WATCHDOG_TIMEOUT;
    }
    return Q4Status::OK;
}

void DecodeScheduler::reset_telemetry() noexcept {
    const double saved_lm_gbps       = telemetry_.lm_head_gb_s;
    const double saved_kvc_gbps      = telemetry_.kvc_restore_gb_s;
    const uint32_t saved_ram45_slots = telemetry_.ram_4p5_active_slots;
    const uint32_t saved_elastic     = telemetry_.elastic_vram_slots;
    const double   saved_elastic_dma = telemetry_.elastic_boot_dma_ms;
    telemetry_                       = {};
    telemetry_.lm_head_gb_s          = saved_lm_gbps;
    telemetry_.kvc_restore_gb_s      = saved_kvc_gbps;
    telemetry_.ram_4p5_active_slots  = saved_ram45_slots;
    telemetry_.elastic_vram_slots    = saved_elastic;
    telemetry_.elastic_boot_dma_ms   = saved_elastic_dma;
    l2_l39_vram_hits_                = 0ULL;
    l2_l39_cpu_misses_               = 0ULL;
    mtp_rounds_timed_                = 0ULL;
    pending_aux_cb_rec_ms_           = 0.0;
    lfu_observe_ms_total_            = 0.0;
    lfu_observe_calls_               = 0ULL;
    init_meminfo_                    = sample_meminfo();
    init_majflt_                     = query_major_faults();
}

void DecodeScheduler::record_mtp_round_timing(double draft_ms,
                                              double verify_ms,
                                              double rollback_ms,
                                              uint32_t accepted_count,
                                              uint32_t verified_m) noexcept {
    draft_sum_ += draft_ms;
    round_sum_ += draft_ms + verify_ms + rollback_ms;
    ++mtp_rounds_timed_;
    const double n = static_cast<double>(mtp_rounds_timed_);
    telemetry_.mtp_draft_ms    += (draft_ms    - telemetry_.mtp_draft_ms)    / n;
    telemetry_.mtp_verify_ms   += (verify_ms   - telemetry_.mtp_verify_ms)   / n;
    telemetry_.mtp_rollback_ms += (rollback_ms - telemetry_.mtp_rollback_ms) / n;
    telemetry_.avg_round_ms     = telemetry_.mtp_draft_ms + telemetry_.mtp_verify_ms + telemetry_.mtp_rollback_ms;
    if (verified_m > 0u) {
        const uint32_t rejected = (verified_m > accepted_count) ? (verified_m - accepted_count) : 0u;
        if (telemetry_.tokens_generated >= rejected) {
            telemetry_.tokens_generated -= rejected;
        } else {
            telemetry_.tokens_generated = 0ULL;
        }
        telemetry_.mtp_draft_tokens    += (verified_m > 1u) ? static_cast<uint64_t>(verified_m - 1u) : 0ULL;
        telemetry_.mtp_accepted_tokens += static_cast<uint64_t>(accepted_count);
        if (rejected > 0u) {
            ++telemetry_.mtp_rollbacks;
        }
        if (telemetry_.avg_round_ms > 0.0) {
            telemetry_.decode_tok_s = (static_cast<double>(telemetry_.mtp_accepted_tokens) /
                                       (telemetry_.avg_round_ms * n)) * 1000.0;
        }
    }
}

void DecodeScheduler::update_telemetry_after_step(double step_ms,
                                                  double cb_record_ms,
                                                  double gpu_cb_ms,
                                                  double max_block_ms,
                                                  double engram_ms,
                                                  double cpu_ms,
                                                  double gpu_wait_ms,
                                                  uint32_t active_m) noexcept {
    wait_sum_ += gpu_wait_ms;
    ++telemetry_.steps_executed;
    telemetry_.tokens_verified  += active_m;
    telemetry_.tokens_generated += active_m;
    const double n = static_cast<double>(telemetry_.steps_executed);
    const double total_cb_rec_ms = cb_record_ms + pending_aux_cb_rec_ms_;
    pending_aux_cb_rec_ms_ = 0.0;
    telemetry_.avg_step_ms    = telemetry_.avg_step_ms    + (step_ms - telemetry_.avg_step_ms) / n;
    telemetry_.cb_record_ms   = telemetry_.cb_record_ms   + (total_cb_rec_ms - telemetry_.cb_record_ms) / n;
    telemetry_.engram_wait_ms = telemetry_.engram_wait_ms + (engram_ms - telemetry_.engram_wait_ms) / n;
    telemetry_.cpu_compute_ms = telemetry_.cpu_compute_ms + (cpu_ms - telemetry_.cpu_compute_ms) / n;
    telemetry_.gpu_wait_ms    = telemetry_.gpu_wait_ms    + (gpu_wait_ms - telemetry_.gpu_wait_ms) / n;
    // Hardware GPU CB elapsed time (TOP_OF_PIPE -> BOTTOM_OF_PIPE via VK_QUERY_TYPE_TIMESTAMP)
    const double gpu_hw_ms    = (gpu_cb_ms > 0.0) ? gpu_cb_ms : std::max(0.0, step_ms - cpu_ms);
    gpu_sum_ += gpu_hw_ms;
    telemetry_.pure_gpu_ms    = telemetry_.pure_gpu_ms    + (gpu_hw_ms - telemetry_.pure_gpu_ms) / n;
    if (telemetry_.avg_step_ms > 0.0) {
        telemetry_.raw_verify_tok_s = (static_cast<double>(telemetry_.tokens_verified) /
                                       (telemetry_.avg_step_ms * n)) * 1000.0;
        if (mtp_rounds_timed_ == 0ULL) {
            telemetry_.avg_round_ms = telemetry_.avg_step_ms;
            telemetry_.decode_tok_s = telemetry_.raw_verify_tok_s;
        }
    }
    if (max_block_ms > telemetry_.max_wayland_block_ms) {
        telemetry_.max_wayland_block_ms = max_block_ms;
    }

    // Pull per-layer VRAM hit / ResSkip counts from M_REBAR layer_log
    const Q4RebarMailbox* mb = rebar_.mailbox();
    const uint32_t nl = q4k_.header().num_layers;
    for (uint32_t l = 0u; l < nl; ++l) {
        telemetry_.total_vram_hits += mb->layer_log[l].vram_hits;
        if (!is_boundary_layer(l, nl)) {
            telemetry_.interior_vram_hits += mb->layer_log[l].vram_hits;
        }
        if (!is_entry_boundary_layer(l, nl)) {
            l2_l39_vram_hits_ += mb->layer_log[l].vram_hits;
        }
        if (mb->layer_log[l].resskip_skipped > 0u) {
            promo_.record_resskip_skipped(mb->layer_log[l].resskip_skipped);
        }
    }
    const uint64_t l2_l39_total = l2_l39_vram_hits_ + l2_l39_cpu_misses_;
    telemetry_.l2_l39_vram_hit_rate =
        (l2_l39_total > 0ULL) ? (static_cast<double>(l2_l39_vram_hits_) / static_cast<double>(l2_l39_total)) : 0.0;
    telemetry_.skipped_disk_count   = promo_.stats().skipped_disk_count;
    telemetry_.hq2_promo_violations = promo_.stats().hq2_violations_blocked;

    const MeminfoSnapshot cur_mem = sample_meminfo();
    telemetry_.cached_delta_mib =
        static_cast<double>(static_cast<int64_t>(cur_mem.cached_kib) - static_cast<int64_t>(init_meminfo_.cached_kib)) /
        1024.0;
    telemetry_.swap_delta_kib =
        static_cast<int64_t>(init_meminfo_.swap_free_kib) - static_cast<int64_t>(cur_mem.swap_free_kib);
    telemetry_.process_vm_swap_kib = query_process_vm_swap_kib();
    telemetry_.major_faults = query_major_faults() - init_majflt_;
}

Q4Status DecodeScheduler::ensure_static_cb_recorded(StaticCbSlot& slot,
                                                    const Q4CbRecordParams& rp,
                                                    bool record_gpu_timestamps,
                                                    double* out_cb_record_ms,
                                                    uint32_t* out_dispatches,
                                                    bool copy_logits_to_host,
                                                    uint32_t copy_logits_m) {
    if (!slot.recorded || slot.copy_logits_to_host != copy_logits_to_host || slot.exact_top64 != rp.exact_top64) {
        const auto cb_t0 = std::chrono::steady_clock::now();
        vkResetCommandBuffer(slot.cb, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = 0u; // Reusable static CB: NO ONE_TIME_SUBMIT_BIT, NO SIMULTANEOUS_USE_BIT
        if (vkBeginCommandBuffer(slot.cb, &cbbi) != VK_SUCCESS) {
            return Q4Status::VK_COMMAND_FAILED;
        }
        if (record_gpu_timestamps && ts_pool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(slot.cb, ts_pool_, 2u, 2u);
            vkCmdWriteTimestamp(slot.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts_pool_, 2u);
        }
        uint32_t disp = 0u;
        Q4Status st = pipelines_1d_.record_cb_template(
            slot.cb, pipelines_1c_, weights_, rt_bdas_, rp, &disp);
        if (!is_ok(st)) return st;
        if (copy_logits_to_host && copy_logits_m > 0u) {
            // Zero-extra-fence piggybacked copy of [copy_logits_m, kVocabSize] FP32 logits into
            // the dedicated second 64 MiB half of the persistent HOST_CACHED MemType[5] staging ring.
            VkMemoryBarrier2 mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo dep{};
            dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers    = &mb;
            vkCmdPipelineBarrier2(slot.cb, &dep);

            VkBufferCopy region{};
            region.srcOffset = off_lm_logits_;
            region.dstOffset = kGttStagingHalfBytes;
            const uint32_t copy_vocab = (rp.draft_shortlist_ids_bda != 0ULL && rp.draft_shortlist_k > 0u)
                                            ? rp.draft_shortlist_k
                                            : kVocabSize;
            region.size      = static_cast<VkDeviceSize>(copy_logits_m) * copy_vocab * sizeof(float);
            vkCmdCopyBuffer(slot.cb, scratch_buf_.buf, staging_.buffer(), 1u, &region);
        }
        if (record_gpu_timestamps && ts_pool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(slot.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts_pool_, 3u);
        }
        if (vkEndCommandBuffer(slot.cb) != VK_SUCCESS) {
            return Q4Status::VK_COMMAND_FAILED;
        }
        const auto cb_t1 = std::chrono::steady_clock::now();
        if (out_cb_record_ms != nullptr) {
            *out_cb_record_ms += std::chrono::duration<double, std::milli>(cb_t1 - cb_t0).count();
        }
        slot.dispatches          = disp;
        slot.recorded            = true;
        slot.copy_logits_to_host = copy_logits_to_host;
        slot.exact_top64 = rp.exact_top64;
    }
    if (out_dispatches != nullptr) {
        *out_dispatches += slot.dispatches;
    }
    return Q4Status::OK;
}

void DecodeScheduler::invalidate_piggybacked_logits(uint32_t active_m) noexcept {
    if (!staging_.is_initialized() || active_m == 0u) {
        last_logits_piggybacked_m_ = 0u;
        return;
    }
    if (!staging_host_coherent_) {
        VkMappedMemoryRange rng{};
        rng.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = staging_.memory();
        rng.offset = kGttStagingHalfBytes;
        rng.size   = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(vk_.device(), 1u, &rng);
    }
    last_logits_piggybacked_m_ = active_m;
}

Q4Status DecodeScheduler::step_decode(const uint32_t* token_ids,
                                      uint32_t active_m,
                                      DecodeStepOutput* out,
                                      bool auto_commit_state,
                                      std::string* err,
                                      bool copy_logits_to_host,
                                      bool feeding_prompt, bool exact_top64) {
    if (!initialized_ || token_ids == nullptr || active_m < 1u || active_m > kRebarMaxM || out == nullptr) {
        if (err) *err = "DecodeScheduler::step_decode: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }
    if (static_cast<uint64_t>(seq_len_) + static_cast<uint64_t>(active_m) >
        static_cast<uint64_t>(cfg_.max_context_tokens)) {
        if (err) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "DecodeScheduler::step_decode: context capacity exceeded: seq_len=%u + active_m=%u > max_context_tokens=%u",
                          seq_len_, active_m, cfg_.max_context_tokens);
            *err = buf;
        }
        return Q4Status::INVALID_ARGUMENT;
    }

    // Slice 4A: Zero-DMA elastic VRAM watermark check before writing KV pages for [seq_len_..seq_len_+active_m).
    if (arena_.elastic_vram_enabled()) {
        Q4Status est = ensure_kv_capacity(seq_len_ + active_m, err);
        if (!is_ok(est)) return est;
    }

    const auto step_t0 = std::chrono::steady_clock::now();
    *out = {};
    out->active_m = active_m;
    out->pos_base = seq_len_;

    // 1. Copy FP16 embeddings for active_m tokens into M_REBAR host_embed_in
    Q4RebarMailbox* mb = rebar_.mailbox();
    for (uint32_t m = 0u; m < active_m; ++m) {
        const uint32_t tid = std::min(token_ids[m], kVocabSize - 1u);
        if (embed_table_ != nullptr) {
            std::memcpy(mb->host_embed_in[m],
                        embed_table_ + static_cast<size_t>(tid) * kHiddenDim,
                        kHiddenDim * sizeof(uint16_t));
        } else {
            std::memset(mb->host_embed_in[m], 0, kHiddenDim * sizeof(uint16_t));
        }
    }

    const uint32_t cur_tok_seq       = token_seq_++;
    const uint32_t cur_engram_seq    = next_engram_seq_++;
    const uint32_t base_moe_req_seq  = rebar_.read_gpu_req_seq() + 1u;

    // 2. Populate M_REBAR host_in
    mb->host_in.seq_len           = seq_len_ + active_m;
    mb->host_in.pos_base          = seq_len_;
    mb->host_in.initial_m         = active_m;
    mb->host_in.token_seq         = cur_tok_seq;
    mb->host_in.engram_target_seq = cur_engram_seq;
    mb->host_in.gdn_state_buf_idx = gdn_state_buf_idx_;
    mb->host_in.mtp_commit_count  = active_m;
    mb->host_in.resskip_enabled   = promo_.resskip_active() ? 1u : 0u;
    mb->host_in.resskip_thresh    = promo_.active_resskip_thresh();
    mb->host_in.vocab_size        = kVocabSize;
    mb->host_in.debug_flags       = 0u;
    mb->host_in.qsa_sink_blocks   = cfg_.qsa_sink_blocks;
    mb->host_in.qsa_local_blocks  = cfg_.qsa_local_blocks;
    mb->host_in.base_moe_req_seq  = base_moe_req_seq;
    _mm_sfence();

    Q4CbRecordParams rp{};
    rp.exact_top64 = exact_top64;
    rp.active_m                    = active_m;
    rp.pos_base                    = seq_len_;
    rp.seq_len                     = seq_len_ + active_m;
    rp.token_seq                   = cur_tok_seq;
    rp.engram_target_seq           = cur_engram_seq;
    rp.gdn_state_buf_idx           = gdn_state_buf_idx_;
    rp.mtp_commit_count            = active_m;
    rp.qsa_sink_blocks             = cfg_.qsa_sink_blocks;
    rp.qsa_local_blocks            = cfg_.qsa_local_blocks;
    rp.qsa_num_splits              = cfg_.qsa_num_splits;
    rp.vocab_size                  = kVocabSize;
    rp.moe_watchdog_ticks          = cfg_.moe_watchdog_us * kRebarTicksPerUs;
    rp.engram_watchdog_ticks       = cfg_.engram_watchdog_us * kRebarTicksPerUs;
    rp.base_moe_req_seq            = base_moe_req_seq;
    rp.use_indirect_m              = true;
    rp.shared_gate_is_fp32         = true;
    rp.ple_enabled                 = true;
    rp.resskip_enabled             = promo_.resskip_active();
    rp.resskip_thresh              = promo_.active_resskip_thresh();
    rp.use_static_cb_runtime_state = true;
    rp.gdn_o_fp16                  = gdn_o_fp16_;

    const bool is_wayland = (cfg_.profile == Q4RuntimeProfile::WAYLAND_32K);
    // In --uniform-4p5 (disk-only), split into 4x 10-layer submits so no single CB approaches AMDGPU's 10s ring timeout
    const bool use_4block_submit = is_wayland || force_uniform_4p5_cpu_;
    uint32_t total_dispatches = 0u;
    double max_block_ms = 0.0;
    double step_cb_record_ms = 0.0;
    double step_gpu_cb_ms = 0.0;
    double step_engram_ms = 0.0;
    double step_cpu_ms = 0.0;
    double step_gpu_wait_ms = 0.0;

    if (!use_4block_submit) {
        // Headless 32k/264k: Single 40-layer submit via static ping-pong CB cache
        rp.template_id = (active_m == 1u) ? CB_TMPL_HEADLESS_M1 : CB_TMPL_HEADLESS_M_VERIFY;
        StaticCbSlot& slot = (active_m == 1u)
                                 ? cb_headless_m1_[gdn_state_buf_idx_ & 1u]
                                 : cb_headless_verify_[active_m - 2u][gdn_state_buf_idx_ & 1u];
        Q4Status st = ensure_static_cb_recorded(slot, rp, /*record_gpu_timestamps=*/true,
                                                &step_cb_record_ms, &total_dispatches,
                                                copy_logits_to_host, active_m);
        if (!is_ok(st)) return st;

        bool engram_done = false;
        collect_pressure_ = !feeding_prompt && ((promo_.weighted && cfg_.enable_headless_lfu_promo) || !committed_trace_path_.empty());
        st = submit_cb_and_serve_rebar(
            slot.cb, true, token_ids, active_m, cur_engram_seq, &out->engram_stats, &engram_done, err,
            &step_engram_ms, &step_cpu_ms, &step_gpu_wait_ms, &step_gpu_cb_ms);
        collect_pressure_ = false;
        if (!is_ok(st)) return st;
    } else {
        // Wayland 32k (or --uniform-4p5 M>=2): 4 x 10-layer block submits via static ping-pong CB cache
        const Q4CbTemplateId blocks[kWaylandNumBlocks] = {
            CB_TMPL_WAYLAND_B0, CB_TMPL_WAYLAND_B1, CB_TMPL_WAYLAND_B2, CB_TMPL_WAYLAND_B3
        };
        bool engram_done = false;
        for (uint32_t b = 0u; b < kWaylandNumBlocks; ++b) {
            const auto bt0 = std::chrono::steady_clock::now();
            rp.template_id = blocks[b];

            StaticCbSlot& slot = cb_wayland_blocks_[active_m - 1u][b][gdn_state_buf_idx_ & 1u];
            const bool copy_this_block = copy_logits_to_host && (b + 1u == kWaylandNumBlocks);
            Q4Status st = ensure_static_cb_recorded(slot, rp, /*record_gpu_timestamps=*/true,
                                                    &step_cb_record_ms, &total_dispatches,
                                                    copy_this_block, active_m);
            if (!is_ok(st)) return st;

            st = submit_cb_and_serve_rebar(
                slot.cb, (b == 0u), token_ids, active_m, cur_engram_seq,
                (b == 0u) ? &out->engram_stats : nullptr, &engram_done, err,
                &step_engram_ms, &step_cpu_ms, &step_gpu_wait_ms, &step_gpu_cb_ms);
            if (!is_ok(st)) return st;

            const auto bt1 = std::chrono::steady_clock::now();
            const double b_ms = std::chrono::duration<double, std::milli>(bt1 - bt0).count();
            if (b_ms > max_block_ms) max_block_ms = b_ms;

            // Submit-boundary HQ-2 native 4.5-bpw promotions (Wayland only; paused during B0 until engram_done)
            if (is_wayland) {
                uint32_t promoted = 0u;
                st = promo_.execute_submit_boundary_promos(
                    b, engram_done, vk_, staging_, arena_, q4k_, ert_, &promoted, err);
                if (!is_ok(st)) return st;
                if (promoted > 0u) {
                    st = sync_ert_to_gpu(err);
                    if (!is_ok(st)) return st;
                }
            }
        }
    }

    _mm_lfence();
    if (copy_logits_to_host) {
        invalidate_piggybacked_logits(active_m);
    } else {
        last_logits_piggybacked_m_ = 0u;
    }
    for (uint32_t m = 0u; m < active_m; ++m) {
        out->lm_out[m] = mb->lm_out[m];
    }

    staged_route_active_m_ = (promo_.headless_lfu_active() || !committed_trace_path_.empty()) ? active_m : 0u;

    if (auto_commit_state) {
        gdn_state_buf_idx_ ^= 1u;
        commit_tokens(token_ids, active_m);
    }

    // Optional .q4rtr routing trace capture
    if (cfg_.record_routing_trace) {
        const Q4RebarMailbox* rmb = rebar_.mailbox();
        for (uint32_t m = 0u; m < active_m; ++m) {
            Q4rtrTokenMeta tm{};
            tm.token_id         = token_ids[m];
            tm.seq_pos          = out->pos_base + m;
            tm.domain_id        = 0u;
            tm.phase            = 1u;
            tm.mtp_accepted_len = static_cast<uint8_t>(active_m);
            trace_token_meta_.push_back(tm);

            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                Q4rtrLayerRecord rec{};
                const Q4RebarRouteTrace& rt = rmb->route_trace[l][m];
                std::memcpy(rec.expert_id, rt.expert_id, sizeof(rec.expert_id));
                std::memcpy(rec.weight_fp16, rt.weight_fp16, sizeof(rec.weight_fp16));
                rec.layer_id       = static_cast<uint8_t>(l);
                rec.layer_type     = ((q4k_.header().layer_types_mask >> l) & 1ULL) ? 1u : 0u;
                rec.flags          = static_cast<uint16_t>(rt.valid_flags & 0xFFFFu);
                rec.router_entropy = rt.router_entropy;
                trace_records_.push_back(rec);
            }
        }
    }

    const auto step_t1 = std::chrono::steady_clock::now();
    const double step_ms = std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();

    out->dispatches_recorded       = total_dispatches;
    out->step_ms                   = step_ms;
    out->cb_record_ms              = step_cb_record_ms;
    out->max_block_ms              = max_block_ms;
    telemetry_.dispatches_per_step = total_dispatches;
    update_telemetry_after_step(step_ms, step_cb_record_ms, step_gpu_cb_ms, max_block_ms,
                                step_engram_ms, step_cpu_ms, step_gpu_wait_ms, active_m);
    return Q4Status::OK;
}

Q4Status DecodeScheduler::profile_decode_step(const uint32_t* token_ids,
                                              uint32_t active_m,
                                              KernelProfileResult* out,
                                              bool auto_commit_state,
                                              std::string* err) {
    if (!initialized_ || token_ids == nullptr || active_m < 1u || active_m > kRebarMaxM || out == nullptr) {
        if (err) *err = "DecodeScheduler::profile_decode_step: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    *out = {};
    out->active_m = active_m;

    // 1. Copy FP16 embeddings for active_m tokens into M_REBAR host_embed_in
    Q4RebarMailbox* mb = rebar_.mailbox();
    for (uint32_t m = 0u; m < active_m; ++m) {
        const uint32_t tid = std::min(token_ids[m], kVocabSize - 1u);
        if (embed_table_ != nullptr) {
            std::memcpy(mb->host_embed_in[m],
                        embed_table_ + static_cast<size_t>(tid) * kHiddenDim,
                        kHiddenDim * sizeof(uint16_t));
        } else {
            std::memset(mb->host_embed_in[m], 0, kHiddenDim * sizeof(uint16_t));
        }
    }

    const uint32_t cur_tok_seq      = token_seq_++;
    const uint32_t cur_engram_seq   = next_engram_seq_++;
    const uint32_t base_moe_req_seq = rebar_.read_gpu_req_seq() + 1u;

    mb->host_in.seq_len           = seq_len_ + active_m;
    mb->host_in.pos_base          = seq_len_;
    mb->host_in.initial_m         = active_m;
    mb->host_in.token_seq         = cur_tok_seq;
    mb->host_in.engram_target_seq = cur_engram_seq;
    mb->host_in.gdn_state_buf_idx = gdn_state_buf_idx_;
    mb->host_in.mtp_commit_count  = active_m;
    mb->host_in.resskip_enabled   = promo_.resskip_active() ? 1u : 0u;
    mb->host_in.resskip_thresh    = promo_.active_resskip_thresh();
    mb->host_in.vocab_size        = kVocabSize;
    mb->host_in.debug_flags       = 0u;
    mb->host_in.qsa_sink_blocks   = cfg_.qsa_sink_blocks;
    mb->host_in.qsa_local_blocks  = cfg_.qsa_local_blocks;
    mb->host_in.base_moe_req_seq  = base_moe_req_seq;
    _mm_sfence();

    // 2. Create temporary per-dispatch timestamp query pool (2 * 1024 = 2048 queries; covers 681+ Dense8 Q8 dispatches)
    constexpr uint32_t kMaxProfQueries = 2048u;
    VkDevice dev = vk_.device();
    VkQueryPool prof_pool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qpci{};
    qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = kMaxProfQueries;
    if (vkCreateQueryPool(dev, &qpci, nullptr, &prof_pool) != VK_SUCCESS) {
        if (err) *err = "profile_decode_step: vkCreateQueryPool failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    Q4DispatchProfileHook hook{};
    hook.query_pool  = prof_pool;
    hook.max_queries = kMaxProfQueries;
    hook.next_query  = 0u;
    hook.buckets.reserve(1024u);

    Q4CbRecordParams rp{};
    rp.template_id                 = (active_m == 1u) ? CB_TMPL_HEADLESS_M1 : CB_TMPL_HEADLESS_M_VERIFY;
    rp.active_m                    = active_m;
    rp.pos_base                    = seq_len_;
    rp.seq_len                     = seq_len_ + active_m;
    rp.token_seq                   = cur_tok_seq;
    rp.engram_target_seq           = cur_engram_seq;
    rp.gdn_state_buf_idx           = gdn_state_buf_idx_;
    rp.mtp_commit_count            = active_m;
    rp.qsa_sink_blocks             = cfg_.qsa_sink_blocks;
    rp.qsa_local_blocks            = cfg_.qsa_local_blocks;
    rp.qsa_num_splits              = cfg_.qsa_num_splits;
    rp.vocab_size                  = kVocabSize;
    rp.moe_watchdog_ticks          = cfg_.moe_watchdog_us * kRebarTicksPerUs;
    rp.engram_watchdog_ticks       = cfg_.engram_watchdog_us * kRebarTicksPerUs;
    rp.base_moe_req_seq            = base_moe_req_seq;
    rp.use_indirect_m              = true;
    rp.shared_gate_is_fp32         = true;
    rp.ple_enabled                 = true;
    rp.resskip_enabled             = promo_.resskip_active();
    rp.resskip_thresh              = promo_.active_resskip_thresh();
    rp.use_static_cb_runtime_state = true;
    rp.gdn_o_fp16                  = gdn_o_fp16_;
    rp.profile_hook                = &hook;

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        vkDestroyQueryPool(dev, prof_pool, nullptr);
        if (err) *err = "profile_decode_step: vkBeginCommandBuffer failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    if (ts_pool_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd_, ts_pool_, 2u, 2u);
        vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts_pool_, 2u);
    }
    vkCmdResetQueryPool(cmd_, prof_pool, 0u, kMaxProfQueries);

    uint32_t disp = 0u;
    Q4Status st = pipelines_1d_.record_cb_template(
        cmd_, pipelines_1c_, weights_, rt_bdas_, rp, &disp);
    if (!is_ok(st)) {
        vkDestroyQueryPool(dev, prof_pool, nullptr);
        return st;
    }

    if (ts_pool_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts_pool_, 3u);
    }
    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        vkDestroyQueryPool(dev, prof_pool, nullptr);
        if (err) *err = "profile_decode_step: vkEndCommandBuffer failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    io::EngramFetchStats engram_stats{};
    bool engram_done = false;
    double gpu_spin_ms = 0.0;
    double pure_gpu_ms = 0.0;
    st = submit_cb_and_serve_rebar(
        cmd_, true, token_ids, active_m, cur_engram_seq, &engram_stats, &engram_done, err,
        nullptr, nullptr, &gpu_spin_ms, &pure_gpu_ms);
    if (!is_ok(st)) {
        vkDestroyQueryPool(dev, prof_pool, nullptr);
        return st;
    }

    out->total_dispatches = disp;
    out->gpu_spin_ms      = gpu_spin_ms;
    out->pure_gpu_ms      = pure_gpu_ms;
    out->cb_gpu_ms        = pure_gpu_ms + gpu_spin_ms;

    // Count exact unique VRAM experts dispatched across all 40 layers from M_REBAR route_trace
    {
        _mm_lfence();
        const Q4RebarMailbox* rmb = rebar_.mailbox();
        const uint32_t num_l = std::min<uint32_t>(q4k_.header().num_layers, kNumLayers);
        uint32_t uniq_total = 0u;
        for (uint32_t l = 0u; l < num_l; ++l) {
            uint64_t seen_mask[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            for (uint32_t m = 0u; m < active_m; ++m) {
                uint64_t packed = 0ULL;
                std::memcpy(&packed, rmb->route_trace[l][m].expert_id, sizeof(packed));
                uint8_t eids[kTopK];
                std::memcpy(eids, &packed, sizeof(eids));
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    const uint32_t eid = eids[k];
                    if (ert_get_tier(ert_.entry(l, eid)) == Q4ExpertTier::LOC_VRAM_SLOT) {
                        const uint64_t bit = 1ULL << (eid & 63u);
                        if ((seen_mask[eid >> 6u] & bit) == 0ULL) {
                            seen_mask[eid >> 6u] |= bit;
                            ++uniq_total;
                        }
                    }
                }
            }
        }
        out->unique_vram_experts = uniq_total;
    }

    if (hook.next_query > 0u) {
        std::vector<uint64_t> ts(hook.next_query, 0ULL);
        if (vkGetQueryPoolResults(dev, prof_pool, 0u, hook.next_query,
                                  ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            const double period_ns = static_cast<double>(vk_.device_properties().limits.timestampPeriod);
            const size_t n_disp = hook.buckets.size();
            for (size_t i = 0u; i < n_disp; ++i) {
                const uint64_t t0 = ts[2u * i];
                const uint64_t t1 = ts[2u * i + 1u];
                const double dt_ms = (t1 >= t0) ? (static_cast<double>(t1 - t0) * period_ns * 1e-6) : 0.0;
                const size_t b = static_cast<size_t>(hook.buckets[i]);
                if (b < static_cast<size_t>(Q4KernelBucket::COUNT)) {
                    out->bucket_ms[b] += dt_ms;
                    out->bucket_count[b] += 1u;
                }
            }
        }
    }

    vkDestroyQueryPool(dev, prof_pool, nullptr);

    if (auto_commit_state) {
        gdn_state_buf_idx_ ^= 1u;
        commit_tokens(token_ids, active_m);
    }
    return Q4Status::OK;
}

Q4Status DecodeScheduler::run_mtp_draft_step(uint32_t draft_token_id,
                                             uint32_t draft_pos,
                                             Q4LmHeadOut* out_lm,
                                             std::string* err,
                                             uint32_t draft_step_idx,
                                             uint32_t anchor_slot,
                                             bool copy_logits_to_host, bool exact_top64) {
    if (!initialized_ || out_lm == nullptr || mtp_head_buf_.bda == 0ULL) {
        if (err) *err = "run_mtp_draft_step: MTP_HEAD not initialized";
        return Q4Status::INVALID_ARGUMENT;
    }
    if (draft_pos >= cfg_.max_context_tokens) {
        if (err) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "DecodeScheduler::run_mtp_draft_step: context capacity exceeded: draft_pos=%u >= max_context_tokens=%u",
                          draft_pos, cfg_.max_context_tokens);
            *err = buf;
        }
        return Q4Status::INVALID_ARGUMENT;
    }

    // Ensure top-down Elastic KV watermark covers MTP Layer-10 KV write at draft_pos before submit!
    if (arena_.elastic_vram_enabled()) {
        Q4Status est = ensure_kv_capacity(draft_pos + 1u, err);
        if (!is_ok(est)) return est;
    }

    Q4RebarMailbox* mb = rebar_.mailbox();
    const uint32_t tid = std::min(draft_token_id, kVocabSize - 1u);
    if (embed_table_ != nullptr) {
        std::memcpy(mb->host_embed_in[0],
                    embed_table_ + static_cast<size_t>(tid) * kHiddenDim,
                    kHiddenDim * sizeof(uint16_t));
    }
    mb->host_in.seq_len           = draft_pos + 1u;
    mb->host_in.pos_base          = draft_pos;
    mb->host_in.initial_m         = 1u;
    mb->host_in.gdn_state_buf_idx = gdn_state_buf_idx_ ^ (draft_step_idx & 1u);
    mb->host_in.mtp_commit_count  = 1u;
    mb->host_in.vocab_size        = kVocabSize;
    mb->host_in.debug_flags       = 0u;
    mb->host_in.qsa_sink_blocks   = cfg_.qsa_sink_blocks;
    mb->host_in.qsa_local_blocks  = cfg_.qsa_local_blocks;
    _mm_sfence();

    // Slice 4A: Upload prompt-adaptive draft-only lm_head shortlist if any new rare token entered history.
    if (draft_shortlist_k_ > 0u) {
        note_shortlist_tokens(&draft_token_id, 1u);
        Q4Status sst = sync_draft_shortlist_if_dirty(err);
        if (!is_ok(sst)) return sst;
    }

    Q4CbRecordParams rp{};
    rp.exact_top64 = exact_top64;
    rp.template_id           = CB_TMPL_MTP_DRAFT;
    rp.active_m              = 1u;
    rp.pos_base              = draft_pos;
    rp.seq_len               = draft_pos + 1u;
    rp.gdn_state_buf_idx     = gdn_state_buf_idx_ ^ (draft_step_idx & 1u);
    rp.qsa_sink_blocks       = cfg_.qsa_sink_blocks;
    rp.qsa_local_blocks      = cfg_.qsa_local_blocks;
    rp.qsa_num_splits        = cfg_.qsa_num_splits;
    rp.vocab_size            = kVocabSize;
    rp.shared_gate_is_fp32   = true;
    rp.mtp_hidden_is_4stream = true;
    rp.mtp_chain_from_draft        = (draft_step_idx > 0u);
    rp.mtp_src_token_idx           = (draft_step_idx == 0u) ? anchor_slot : 0u;
    rp.use_static_cb_runtime_state = true;
    if (draft_shortlist_k_ > 0u && draft_shortlist_bda_ != 0ULL) {
        rp.draft_shortlist_ids_bda = draft_shortlist_bda_;
        rp.draft_shortlist_k       = draft_shortlist_k_;
    }

    const uint32_t slot_idx = (draft_step_idx > 0u) ? 4u : std::min(anchor_slot, 3u);
    StaticCbSlot& slot = cb_mtp_draft_[slot_idx][rp.gdn_state_buf_idx & 1u];
    Q4Status st = ensure_static_cb_recorded(slot, rp, /*record_gpu_timestamps=*/false,
                                            &pending_aux_cb_rec_ms_, nullptr,
                                            copy_logits_to_host, 1u);
    if (!is_ok(st)) return st;

    st = submit_cb_and_serve_rebar(slot.cb, false, nullptr, 1u, 0u, nullptr, nullptr, err);
    if (!is_ok(st)) return st;

    _mm_lfence();
    if (copy_logits_to_host) {
        invalidate_piggybacked_logits(1u);
    } else {
        last_logits_piggybacked_m_ = 0u;
    }
    *out_lm = mb->lm_out[0];
    mtp_used_since_reset_ = true;
    ++telemetry_.mtp_draft_tokens;
    return Q4Status::OK;
}

Q4Status DecodeScheduler::run_gdn_rollback(uint32_t commit_count,
                                           uint32_t pos_base,
                                           std::string* err) {
    if (!initialized_ || commit_count < 1u || commit_count > 3u) {
        if (err) *err = "run_gdn_rollback: commit_count must be in 1..3";
        return Q4Status::INVALID_ARGUMENT;
    }

    Q4RebarMailbox* mb = rebar_.mailbox();
    mb->host_in.pos_base         = pos_base;
    mb->host_in.mtp_commit_count = commit_count;
    _mm_sfence();

    Q4CbRecordParams rp{};
    rp.template_id                 = CB_TMPL_GDN_ROLLBACK;
    rp.mtp_commit_count            = commit_count;
    rp.pos_base                    = pos_base;
    rp.gdn_state_buf_idx           = gdn_state_buf_idx_;
    rp.rollback_num_qsa_layers     = mtp_used_since_reset_ ? kNumTotalQsaLayers : kNumMainQsaLayers;
    rp.use_static_cb_runtime_state = true;

    StaticCbSlot& slot = cb_gdn_rollback_[commit_count - 1u][mtp_used_since_reset_ ? 1u : 0u][gdn_state_buf_idx_ & 1u];
    Q4Status st = ensure_static_cb_recorded(slot, rp, /*record_gpu_timestamps=*/false,
                                            &pending_aux_cb_rec_ms_, nullptr);
    if (!is_ok(st)) return st;

    st = submit_cb_and_serve_rebar(slot.cb, false, nullptr, 1u, 0u, nullptr, nullptr, err);
    if (!is_ok(st)) return st;

    gdn_state_buf_idx_ ^= 1u;
    ++telemetry_.mtp_rollbacks;
    return Q4Status::OK;
}

Q4Status DecodeScheduler::read_m1_head_input(std::span<float> out, std::string* err) const {
    if (!initialized_ || out.size() != kHiddenDim || last_logits_piggybacked_m_ != 1u ||
        rt_bdas_.h_final_bda < scratch_buf_.bda) return Q4Status::INVALID_ARGUMENT;
    return read_from_vram(scratch_buf_.buf, rt_bdas_.h_final_bda - scratch_buf_.bda,
                          out.data(), out.size_bytes(), err);
}

Q4Status DecodeScheduler::read_last_logits(uint32_t m_idx,
                                           std::vector<float>* out_logits,
                                           std::string* err) const {
    if (!initialized_ || m_idx >= kRebarMaxM || out_logits == nullptr) return Q4Status::INVALID_ARGUMENT;
    out_logits->resize(kVocabSize);
    if (m_idx < last_logits_piggybacked_m_ && staging_.mapped_ptr() != nullptr) {
        const float* src = mapped_last_logits(m_idx);
        std::memcpy(out_logits->data(), src, kVocabSize * sizeof(float));
        return Q4Status::OK;
    }
    const uint64_t off = off_lm_logits_ + static_cast<uint64_t>(m_idx) * kVocabSize * sizeof(float);
    return read_from_vram(scratch_buf_.buf, off, out_logits->data(), kVocabSize * sizeof(float), err);
}

const float* DecodeScheduler::mapped_last_logits(uint32_t m_idx) const noexcept {
    if (!initialized_ || m_idx >= last_logits_piggybacked_m_ || staging_.mapped_ptr() == nullptr) {
        return nullptr;
    }
    const auto* base = static_cast<const uint8_t*>(staging_.mapped_ptr()) + kGttStagingHalfBytes;
    return reinterpret_cast<const float*>(base) + static_cast<size_t>(m_idx) * kVocabSize;
}

Q4Status DecodeScheduler::read_committed_gdn_state(std::vector<uint8_t>* out_bytes, std::string* err) const {
    if (!initialized_ || out_bytes == nullptr) return Q4Status::INVALID_ARGUMENT;
    out_bytes->resize(kKvcGdnFp32StateBytes);
    return read_from_vram(gdn_s_buf_[gdn_state_buf_idx_].buf, 0ULL, out_bytes->data(), kKvcGdnFp32StateBytes, err);
}

Q4Status DecodeScheduler::read_committed_gdn_conv(std::vector<uint8_t>* out_bytes, std::string* err) const {
    if (!initialized_ || out_bytes == nullptr) return Q4Status::INVALID_ARGUMENT;
    out_bytes->resize(kKvcGdnConv1dBytes);
    return read_from_vram(scratch_buf_.buf, off_gdn_conv_[gdn_state_buf_idx_],
                          out_bytes->data(), kKvcGdnConv1dBytes, err);
}

Q4Status DecodeScheduler::read_committed_ple_conv(std::vector<uint8_t>* out_bytes, std::string* err) const {
    if (!initialized_ || out_bytes == nullptr) return Q4Status::INVALID_ARGUMENT;
    out_bytes->resize(kKvcEngramConv1dBytes);
    return read_from_vram(scratch_buf_.buf, off_ple_conv_[gdn_state_buf_idx_],
                          out_bytes->data(), kKvcEngramConv1dBytes, err);
}

Q4Status DecodeScheduler::read_committed_qsa_tail(std::vector<uint8_t>* out_bytes, std::string* err) const {
    if (!initialized_ || out_bytes == nullptr) return Q4Status::INVALID_ARGUMENT;
    out_bytes->resize(kKvcQsaIdxTailBytes);
    return read_from_vram(scratch_buf_.buf, off_qsa_tail_[gdn_state_buf_idx_],
                          out_bytes->data(), kKvcQsaIdxTailBytes, err);
}

Q4Status DecodeScheduler::benchmark_lm_head_gbps(uint32_t warmup_iters,
                                                 uint32_t timed_iters,
                                                 double* out_gb_s,
                                                 double* out_avg_us,
                                                 std::string* err) {
    if (!initialized_ || timed_iters == 0u || out_gb_s == nullptr) return Q4Status::INVALID_ARGUMENT;

    const auto& p = pipelines_1d_.lm_head_q8_gemv_q4();
    PcLmHeadQ8Gemv pc{};
    pc.x_addr          = rt_bdas_.h_final_bda;
    pc.w_q8_addr       = weights_.global.lm_head_q8_int8;
    pc.w_scl_fp16_addr = weights_.global.lm_head_q8_fp16scl;
    pc.logits_out_addr = rt_bdas_.lm_logits_bda;
    pc.active_m        = 1u;
    pc.vocab_size      = kVocabSize;
    pc.hidden_dim      = kHiddenDim;
    pc.flags           = LM_HEAD_FLAG_NONE;

    const uint32_t gx = (kVocabSize + 3u) / 4u;

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) return Q4Status::VK_COMMAND_FAILED;

    vkCmdResetQueryPool(cmd_, ts_pool_, 0u, 2u);
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);

    VkMemoryBarrier2 mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo dep{};
    dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers    = &mb;

    for (uint32_t i = 0u; i < warmup_iters; ++i) {
        vkCmdDispatch(cmd_, gx, 1u, 1u);
        vkCmdPipelineBarrier2(cmd_, &dep);
    }
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 0u);
    for (uint32_t i = 0u; i < timed_iters; ++i) {
        vkCmdDispatch(cmd_, gx, 1u, 1u);
        vkCmdPipelineBarrier2(cmd_, &dep);
    }
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 1u);
    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) return Q4Status::VK_COMMAND_FAILED;

    const Q4Status st = submit_cb_and_serve_rebar(cmd_, false, nullptr, 1u, 0u, nullptr, nullptr, err);
    if (!is_ok(st)) return st;

    uint64_t ts[2]{};
    if (vkGetQueryPoolResults(vk_.device(), ts_pool_, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    const double period_ns = static_cast<double>(vk_.device_properties().limits.timestampPeriod);
    const double avg_us    = static_cast<double>(ts[1] - ts[0]) * period_ns * 1e-3 / static_cast<double>(timed_iters);
    // Exact bytes read+written: V*2048 int8 + V*64*2 fp16 scales + V*4 fp32 logits
    const double bytes     = static_cast<double>(kVocabSize) * (2048.0 + 128.0 + 4.0);
    const double gb_s      = (avg_us > 0.0) ? (bytes / (avg_us * 1e3)) : 0.0;

    *out_gb_s = gb_s;
    if (out_avg_us != nullptr) *out_avg_us = avg_us;
    telemetry_.lm_head_gb_s = gb_s;
    return Q4Status::OK;
}

Q4Status DecodeScheduler::save_kvc_v2(const std::string& path,
                                      io::KvcIoStats* out_stats,
                                      std::string* err) {
    if (!initialized_) return Q4Status::INVALID_ARGUMENT;

    const bool has_separate_mtp = (mtp_qsa_kv_buf_.buf != VK_NULL_HANDLE);
    io::KvcSaveParams sp{};
    sp.path           = path;
    std::memcpy(sp.model_sha256, q4k_.header().model_sha256, 32u);
    if (engram_.is_open()) {
        std::memcpy(sp.engram_sha256, engram_.header().engram_sha256, 32u);
    } else {
        std::memcpy(sp.engram_sha256, q4k_.header().engram_sha256, 32u);
    }
    sp.seq_len        = seq_len_;
    sp.num_gdn_layers = kNumGdnLayers;
    sp.num_qsa_layers = arena_.qsa_layer_count();
    sp.allow_cow_dev  = false;

    const uint32_t cur = gdn_state_buf_idx_;
    sp.gdn_fp32_state  = {gdn_s_buf_[cur].buf, 0ULL, kKvcGdnFp32StateBytes};
    sp.gdn_conv1d      = {scratch_buf_.buf, off_gdn_conv_[cur], kKvcGdnConv1dBytes};
    sp.engram_conv1d   = {scratch_buf_.buf, off_ple_conv_[cur], kKvcEngramConv1dBytes};
    sp.token_ids       = token_history_.empty() ? nullptr : token_history_.data();
    sp.qsa_idx_tail    = {scratch_buf_.buf, off_qsa_tail_[cur], kKvcQsaIdxTailBytes};

    // All active QSA layers (10 main or 11 main+MTP) reside in top-down VramArena slabs
    for (uint32_t s = 0u; s < arena_.qsa_idx_slab_count(); ++s) {
        sp.qsa_indexer_spans.push_back({arena_.buffer(), arena_.idx_slab_offset(s), kQsaSlabBytes});
    }
    if (has_separate_mtp) {
        sp.qsa_indexer_spans.push_back({mtp_qsa_idx_buf_.buf, 0ULL, mtp_qsa_idx_buf_.bytes});
    }

    for (uint32_t s = 0u; s < arena_.qsa_kv_slab_count(); ++s) {
        sp.qsa_kv_spans.push_back({arena_.buffer(), arena_.kv_slab_offset(s), kQsaSlabBytes});
    }
    if (has_separate_mtp) {
        sp.qsa_kv_spans.push_back({mtp_qsa_kv_buf_.buf, 0ULL, mtp_qsa_kv_buf_.bytes});
    }

    return io::kvc_save_v2(vk_, staging_, uring_pool_, sp, out_stats, err);
}

Q4Status DecodeScheduler::load_kvc_v2(const std::string& path,
                                      io::KvcIoStats* out_stats,
                                      std::string* err) {
    if (!initialized_) return Q4Status::INVALID_ARGUMENT;

    // Slice 4A/6: Evict all elastic slots before restoring .kvc v2 KV slabs so full-context cartridges
    // never overlap active elastic slots; re-populate below for the restored seq_len_.
    if (arena_.elastic_vram_enabled()) {
        Q4Status est = ensure_kv_capacity(cfg_.max_context_tokens, err);
        if (!is_ok(est)) return est;
    }

    const bool has_separate_mtp = (mtp_qsa_kv_buf_.buf != VK_NULL_HANDLE);
    io::KvcLoadParams lp{};
    lp.path = path;
    std::memcpy(lp.expected_model_sha256, q4k_.header().model_sha256, 32u);
    if (engram_.is_open()) {
        std::memcpy(lp.expected_engram_sha256, engram_.header().engram_sha256, 32u);
    } else {
        std::memcpy(lp.expected_engram_sha256, q4k_.header().engram_sha256, 32u);
    }
    lp.verify_hashes = true;
    lp.verify_crcs   = true;

    const uint32_t cur = gdn_state_buf_idx_;
    lp.gdn_fp32_state  = {gdn_s_buf_[cur].buf, 0ULL, kKvcGdnFp32StateBytes};
    lp.gdn_conv1d      = {scratch_buf_.buf, off_gdn_conv_[cur], kKvcGdnConv1dBytes};
    lp.engram_conv1d   = {scratch_buf_.buf, off_ple_conv_[cur], kKvcEngramConv1dBytes};
    lp.out_token_ids   = &token_history_;
    lp.qsa_idx_tail    = {scratch_buf_.buf, off_qsa_tail_[cur], kKvcQsaIdxTailBytes};

    for (uint32_t s = 0u; s < arena_.qsa_idx_slab_count(); ++s) {
        lp.qsa_indexer_spans.push_back({arena_.buffer(), arena_.idx_slab_offset(s), kQsaSlabBytes});
    }
    if (has_separate_mtp) {
        lp.qsa_indexer_spans.push_back({mtp_qsa_idx_buf_.buf, 0ULL, mtp_qsa_idx_buf_.bytes});
    }
    for (uint32_t s = 0u; s < arena_.qsa_kv_slab_count(); ++s) {
        lp.qsa_kv_spans.push_back({arena_.buffer(), arena_.kv_slab_offset(s), kQsaSlabBytes});
    }
    if (has_separate_mtp) {
        lp.qsa_kv_spans.push_back({mtp_qsa_kv_buf_.buf, 0ULL, mtp_qsa_kv_buf_.bytes});
    }

    io::KvcIoStats local_stats{};
    const Q4Status st = io::kvc_load_v2(vk_, staging_, uring_pool_, lp, &local_stats, err);
    if (!is_ok(st)) return st;

    seq_len_ = local_stats.seq_len;
    init_draft_shortlist();
    if (!token_history_.empty()) {
        note_shortlist_tokens(token_history_.data(), static_cast<uint32_t>(token_history_.size()));
    }
    if (arena_.elastic_vram_enabled()) {
        Q4Status rst = repopulate_elastic_slots_for_seq_len(seq_len_, err);
        if (!is_ok(rst)) return rst;
    }
    // Rebuild 2-token Engram context from restored token_history_
    engram_ctx_[0] = kEosTokenId;
    engram_ctx_[1] = kEosTokenId;
    for (uint32_t tid : token_history_) {
        if (tid == kEosTokenId) {
            engram_ctx_[0] = kEosTokenId;
            engram_ctx_[1] = kEosTokenId;
        } else {
            engram_ctx_[0] = engram_ctx_[1];
            engram_ctx_[1] = tid;
        }
    }

    telemetry_.kvc_restore_gb_s = local_stats.throughput_gbps;
    if (out_stats != nullptr) *out_stats = local_stats;
    return Q4Status::OK;
}

void DecodeScheduler::finish_trace_write() noexcept {
    if (!trace_write_.valid()) return;
    try {
        if (trace_write_.get()) return;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[trace] %s\n", e.what());
    }
    std::fprintf(stderr, "[trace] disabled after output failure at part %llu\n",
                 static_cast<unsigned long long>(trace_part_));
    committed_trace_path_.clear();
}

void DecodeScheduler::queue_trace_shard() noexcept {
    finish_trace_write();
    if (committed_trace_path_.empty() || trace_token_meta_.empty()) return;
    pending_tokens_.swap(trace_token_meta_);
    pending_records_.swap(trace_records_);
    trace_token_meta_.clear();
    trace_records_.clear();
    try {
        const auto path = trace_part_ == 0 ? committed_trace_path_ :
            committed_trace_path_ + "." + std::to_string(trace_part_) + ".q4rtr";
        ++trace_part_;
        // At most one outstanding write. The next shard reuses the other
        // allocation. Shutdown drains the writer before closing model headers.
        trace_write_ = std::async(std::launch::async, [this, path, pressure = promo_.pressure] {
            if (!is_ok(write_trace(path, pending_records_, pending_tokens_, true, nullptr))) return false;
            auto* out = std::fopen((path + ".wait_us").c_str(), "wx");
            if (!out) return false;
            bool ok = true;
            for (const auto& layer : pressure)
                ok &= std::fprintf(out, "%.17g\n", layer.wait_us) > 0;
            return std::fclose(out) == 0 && ok;
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[trace] disabled %s\n", e.what());
        committed_trace_path_.clear();
    }
}

void DecodeScheduler::flush_committed_trace() {
    if (committed_trace_path_.empty()) return;
    queue_trace_shard();
    finish_trace_write();
}

Q4Status DecodeScheduler::export_q4rtr_trace(const std::string& path, std::string* err) const {
    return write_trace(path, trace_records_, trace_token_meta_, false, err);
}

Q4Status DecodeScheduler::write_trace(const std::string& path, const std::vector<Q4rtrLayerRecord>& records,
                                      const std::vector<Q4rtrTokenMeta>& tokens, bool exclusive, std::string* err) const {
    if (path.empty()) return Q4Status::INVALID_ARGUMENT;

    const uint32_t num_tokens = static_cast<uint32_t>(tokens.size());
    const uint64_t rec_off    = sizeof(Q4rtrHeader);
    const uint64_t rec_bytes  = static_cast<uint64_t>(records.size()) * sizeof(Q4rtrLayerRecord);
    const uint64_t meta_off   = align_up_u64(rec_off + rec_bytes, 64ULL);

    Q4rtrHeader hdr{};
    std::memcpy(hdr.magic, kQ4rtrMagic, sizeof(kQ4rtrMagic));
    hdr.version           = kQ4rtrVersion;
    hdr.flags             = 0u;
    std::memcpy(hdr.model_sha256, q4k_.header().model_sha256, 32u);
    hdr.num_tokens        = num_tokens;
    hdr.num_layers        = kNumLayers;
    hdr.top_k             = kTopK;
    hdr.experts_per_layer = kExpertsPerLayer;
    hdr.record_bytes      = sizeof(Q4rtrLayerRecord);
    hdr.token_meta_bytes  = sizeof(Q4rtrTokenMeta);
    hdr.records_offset    = rec_off;
    hdr.token_meta_offset = meta_off;
    hdr.engram_num_rows   = engram_.is_open() ? engram_.header().num_rows : kEngramDefaultNumRows;
    hdr.header_crc32c     = io::crc32c_hw(&hdr, offsetof(Q4rtrHeader, header_crc32c));

    auto* out = std::fopen(path.c_str(), exclusive ? "wbx" : "wb");
    if (!out) {
        if (err) *err = "export_q4rtr_trace: failed to open " + path;
        return Q4Status::IO_OPEN_FAILED;
    }
    const char zeros[64]{};
    const auto pad = meta_off - rec_off - rec_bytes;
    const bool ok = std::fwrite(&hdr, sizeof(hdr), 1, out) == 1 &&
        (records.empty() || std::fwrite(records.data(), 1, rec_bytes, out) == rec_bytes) &&
        std::fwrite(zeros, 1, pad, out) == pad &&
        (tokens.empty() || std::fwrite(tokens.data(), sizeof(Q4rtrTokenMeta), tokens.size(), out) == tokens.size());
    if (std::fclose(out) || !ok) {
        if (err) *err = "export_q4rtr_trace: write failed";
        return Q4Status::IO_WRITE_FAILED;
    }
    return Q4Status::OK;
}

Q4Status DecodeScheduler::apply_prefill_elastic_warmup(const uint32_t* prompt_expert_hits,
                                                       std::string* err,
                                                       uint32_t max_upload,
                                                       uint32_t* out_uploaded,
                                                       bool force_when_disabled,
                                                       uint32_t min_hits) {
    if (out_uploaded != nullptr) *out_uploaded = 0u;
    if (!initialized_ || !arena_.elastic_vram_enabled() ||
        (!enable_prefill_warmup_ && !force_when_disabled) ||
        elastic_active_count_ == 0u || prompt_expert_hits == nullptr || max_upload == 0u) {
        return Q4Status::OK;
    }

    const uint32_t num_l         = q4k_.header().num_layers;
    const uint32_t total_hot_cap = arena_.hot_expert_slot_count();
    const bool allow_exit        = ert_.allow_exit_boundary_ram4p5();

    struct WarmCand {
        uint32_t layer    = 0u;
        uint32_t expert   = 0u;
        uint32_t hits     = 0u;
        uint32_t ram_slot = kErtInvalidRamSlot;
        void*    ram_ptr  = nullptr;
    };
    std::vector<WarmCand> cands;
    cands.reserve(512u);

    for (uint32_t l = 2u; l < num_l; ++l) {
        if (is_exit_boundary_layer(l, num_l) && !allow_exit) continue;
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const uint32_t hits = prompt_expert_hits[ert_flat_index(l, e)];
            if (hits < min_hits) continue;
            const Q4ErtEntry& ent = ert_.entry(l, e);
            if (ert_get_tier(ent) != Q4ExpertTier::LOC_RAM_SLOT ||
                ert_get_lock_state(ent) != Q4ErtLockState::UNLOCKED) {
                continue;
            }
            const uint32_t rslot = ert_get_ram_slot(ent);
            void* const rptr     = ert_.ram_slot_ptr(l, e);
            if (rslot > kErtMaxValidRamSlot || rptr == nullptr) continue;
            cands.push_back(WarmCand{l, e, hits, rslot, rptr});
        }
    }
    if (cands.empty()) return Q4Status::OK;

    std::sort(cands.begin(), cands.end(), [](const WarmCand& a, const WarmCand& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    struct WarmVictim {
        uint32_t elastic_idx = 0u;
        uint32_t hits        = 0u;
        uint32_t vram_slot   = 0u;
    };
    std::vector<WarmVictim> victims;
    victims.reserve(elastic_active_count_);
    for (uint32_t ei = 0u; ei < static_cast<uint32_t>(elastic_slots_.size()); ++ei) {
        const auto& es = elastic_slots_[ei];
        if (!es.active || es.vram_slot >= total_hot_cap ||
            es.ram_ptr == nullptr || es.ram_slot > kErtMaxValidRamSlot) {
            continue;
        }
        const uint32_t vhits = prompt_expert_hits[ert_flat_index(es.layer_id, es.expert_id)];
        victims.push_back(WarmVictim{ei, vhits, es.vram_slot});
    }
    if (victims.empty()) return Q4Status::OK;

    // Evict lowest prompt-hit elastic slots first (tie-break: highest vram_slot = coldest boot rank).
    std::sort(victims.begin(), victims.end(), [](const WarmVictim& a, const WarmVictim& b) {
        if (a.hits != b.hits) return a.hits < b.hits;
        return a.vram_slot > b.vram_slot;
    });

    const uint32_t max_pairs = std::min<uint32_t>(
        max_upload, std::min<uint32_t>(static_cast<uint32_t>(cands.size()),
                                       static_cast<uint32_t>(victims.size())));
    uint32_t num_pairs = 0u;
    while (num_pairs < max_pairs && cands[num_pairs].hits > victims[num_pairs].hits) {
        ++num_pairs;
    }
    if (num_pairs == 0u) return Q4Status::OK;

    const auto t0 = std::chrono::steady_clock::now();
    VkDevice dev = vk_.device();
    auto* const staging_bytes = static_cast<uint8_t*>(staging_.mapped_ptr());
    constexpr uint32_t kChunkMax = 32u; // 32 * 1.69 MiB = 54.1 MiB < 64 MiB kGttStagingHalfBytes

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd_;

    void* bounce_4p5 = nullptr;
    if (::posix_memalign(&bounce_4p5, kPageAlignBytes, kSlot4p5Bytes) != 0 || bounce_4p5 == nullptr) {
        if (err) *err = "apply_prefill_elastic_warmup: posix_memalign failed";
        return Q4Status::OUT_OF_MEMORY;
    }

    for (uint32_t off = 0u; off < num_pairs; off += kChunkMax) {
        const uint32_t cnt = std::min<uint32_t>(kChunkMax, num_pairs - off);
        VkBufferCopy regions[kChunkMax]{};

        for (uint32_t j = 0u; j < cnt; ++j) {
            const WarmCand& c   = cands[off + j];
            const WarmVictim& v = victims[off + j];
            ElasticSlotInfo& es = elastic_slots_[v.elastic_idx];

            uint8_t* const stg_dst = staging_bytes + static_cast<uint64_t>(j) * kSlot4p5Bytes;
            if (ram_shadow_format(c.ram_slot) == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
                std::memcpy(stg_dst, c.ram_ptr, kSlot4p5Bytes);
            } else {
                const uint32_t flat_idx = c.layer * kExpertsPerLayer + c.expert;
                const Q4Status rst = q4k_.read_slot_4p5(
                    flat_idx, static_cast<Q4Nvfp4ExpertSlot*>(bounce_4p5), /*verify_crc=*/false, err);
                if (!is_ok(rst)) {
                    std::free(bounce_4p5);
                    return rst;
                }
                std::memcpy(stg_dst, bounce_4p5, kSlot4p5Bytes);
            }

            regions[j].srcOffset = static_cast<uint64_t>(j) * kSlot4p5Bytes;
            regions[j].dstOffset = arena_.expert_slot_offset(es.vram_slot);
            regions[j].size      = kSlot4p5Bytes;

            const uint32_t old_rslot = es.ram_slot;
            void* const old_rptr     = es.ram_ptr;
            const bool old_is_bnd    = es.is_bnd;
            const bool r_is_bnd      = is_boundary_layer(c.layer, num_l);

            for (uint32_t mi = 0u; mi < static_cast<uint32_t>(elastic_slots_.size()); ++mi) {
                if (mi != v.elastic_idx && !elastic_slots_[mi].active &&
                    elastic_slots_[mi].ram_slot == c.ram_slot) {
                    elastic_slots_[mi].layer_id      = es.layer_id;
                    elastic_slots_[mi].expert_id     = es.expert_id;
                    elastic_slots_[mi].ram_slot      = old_rslot;
                    elastic_slots_[mi].ram_ptr       = old_rptr;
                    elastic_slots_[mi].ram_format_id = ram_shadow_format(old_rslot);
                    elastic_slots_[mi].is_bnd        = old_is_bnd;
                    break;
                }
            }

            const Q4Error e_dem = ert_.set_entry(
                es.layer_id, es.expert_id,
                Q4ExpertTier::LOC_RAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                ram_shadow_format(old_rslot),
                old_is_bnd,
                kErtInvalidVramSlot,
                old_rslot,
                old_rptr,
                num_l);
            if (e_dem != Q4Error::OK) { std::free(bounce_4p5); return to_q4_status(e_dem); }

            const Q4Error e_pro = ert_.set_entry(
                c.layer, c.expert,
                Q4ExpertTier::LOC_VRAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                r_is_bnd,
                es.vram_slot,
                c.ram_slot,
                c.ram_ptr,
                num_l);
            if (e_pro != Q4Error::OK) { std::free(bounce_4p5); return to_q4_status(e_pro); }

            es.layer_id      = static_cast<uint16_t>(c.layer);
            es.expert_id     = static_cast<uint16_t>(c.expert);
            es.ram_slot      = c.ram_slot;
            es.ram_ptr       = c.ram_ptr;
            es.ram_format_id = ram_shadow_format(c.ram_slot);
            es.is_bnd        = r_is_bnd;
            es.active        = true;

            const uint16_t seeded_h = static_cast<uint16_t>(std::min<uint32_t>(
                std::max<uint32_t>(kHeadlessLfuDefaultBootPrior + 1u, c.hits), 8u));
            promo_.seed_expert_heat(c.layer, c.expert, seeded_h);
        }

        vkResetCommandBuffer(cmd_, 0u);
        if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
            if (err) *err = "apply_prefill_elastic_warmup: vkBeginCommandBuffer failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
        vkCmdCopyBuffer(cmd_, staging_.buffer(), arena_.buffer(), cnt, regions);
        if (off + cnt == num_pairs) {
            auto status = record_tail_placement(total_hot_cap, staging_.buffer(), 0);
            if (!is_ok(status)) {
                std::free(bounce_4p5);
                return status;
            }
        }

        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd_,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
            if (err) *err = "apply_prefill_elastic_warmup: vkEndCommandBuffer failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
        vkResetFences(dev, 1u, &fence_);
        if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS ||
            checked(vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
            std::free(bounce_4p5);
            if (err) *err = "apply_prefill_elastic_warmup: submit/wait failed";
            return Q4Status::VK_COMMAND_FAILED;
        }
    }
    std::free(bounce_4p5);

    const Q4Error inv_err = ert_.verify_ert_hybrid_invariants(num_l, allow_exit);
    if (inv_err != Q4Error::OK) {
        if (err) *err = std::string("apply_prefill_elastic_warmup: ERT invariant violation: ") + q4_error_name(inv_err);
        return to_q4_status(inv_err);
    }
    Q4Status st = sync_ert_to_gpu(err);
    if (!is_ok(st)) return st;

    if (out_uploaded != nullptr) *out_uploaded = num_pairs;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[qwen4_prefill_warmup] warmed=%u/%zu elastic_slots=%u h2d_ms=%.2f hq2=0\n",
                 num_pairs, cands.size(), elastic_active_count_, ms);
    return Q4Status::OK;
}

Q4Status DecodeScheduler::run_turn_boundary_slab4p5_promo(uint32_t max_promos,
                                                          TurnBoundaryPromoStats* out,
                                                          std::string* err) {
    if (out) *out = TurnBoundaryPromoStats{};
    if (!initialized_ || max_promos == 0u || !arena_.elastic_vram_enabled() ||
        elastic_active_count_ == 0u || staging_.mapped_ptr() == nullptr) {
        return Q4Status::OK;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t num_l         = q4k_.header().num_layers;
    const uint32_t total_hot_cap = arena_.hot_expert_slot_count();
    const bool allow_exit        = ert_.allow_exit_boundary_ram4p5();

    // 1. Collect coldest active elastic VRAM victims.
    struct Victim {
        size_t   es_idx;
        double heat;
    };
    std::vector<Victim> victims;
    victims.reserve(elastic_active_count_);
    for (size_t i = 0; i < elastic_slots_.size(); ++i) {
        const auto& es = elastic_slots_[i];
        if (!es.active || es.vram_slot >= total_hot_cap) continue;
        if (promo_.protected_hot(es.layer_id, es.expert_id)) continue;
        victims.push_back(Victim{i, promo_.score(es.layer_id, es.expert_id)});
    }
    if (victims.empty()) return Q4Status::OK;
    std::sort(victims.begin(), victims.end(), [](const Victim& a, const Victim& b) {
        return a.heat == b.heat ? a.es_idx < b.es_idx : a.heat < b.heat;
    });

    // 2. Collect hottest LOC_RAM_SLOT candidates across L02..L39 (BOTH ram_4p5 and ram_3p5).
    struct Cand {
        uint16_t layer;
        uint16_t expert;
        double heat;
        uint32_t ram_slot;
        void*    ram_ptr;
        bool     is_ram_3p5;
    };
    std::vector<Cand> cands;
    const double coldest_victim_heat = victims[0].heat;
    for (uint32_t l = 2u; l < num_l; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const Q4ErtEntry& ent = ert_.entry(l, e);
            if (ert_get_tier(ent) != Q4ExpertTier::LOC_RAM_SLOT ||
                ert_get_lock_state(ent) != Q4ErtLockState::UNLOCKED) {
                continue;
            }
            const uint32_t rslot = ert_get_ram_slot(ent);
            void* const rptr     = ert_.ram_slot_ptr(l, e);
            if (rslot > kErtMaxValidRamSlot || rptr == nullptr) continue;
            const double h = promo_.score(l, e);
            if (h < coldest_victim_heat + 3u) continue;
            if (h * 2u < coldest_victim_heat * 3u) continue;
            const bool is_3p5 = (ram_shadow_format(rslot) != static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW));
            cands.push_back(Cand{
                static_cast<uint16_t>(l),
                static_cast<uint16_t>(e),
                h,
                rslot,
                rptr,
                is_3p5,
            });
        }
    }
    if (cands.empty()) return Q4Status::OK;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.heat != b.heat) return a.heat > b.heat;
        return a.ram_slot < b.ram_slot;
    });

    // Pair candidates with victims enforcing >= 1.5x hysteresis and +3 heat margin.
    const size_t limit = std::min<size_t>({static_cast<size_t>(max_promos), cands.size(), victims.size()});
    size_t num_pairs = 0u;
    while (num_pairs < limit) {
        const double ch = cands[num_pairs].heat;
        const double vh = victims[num_pairs].heat;
        if (ch * 2u < vh * 3u || ch < vh + 3u) break;
        ++num_pairs;
    }
    if (num_pairs == 0u) return Q4Status::OK;

    // 3. Process in <= 8-expert waves inside GTT_STAGING (0 dynamic VkAlloc, #46 aligned bounce).
    constexpr size_t kWaveMax = 8u;
    void* bounce_4p5 = nullptr;
    if (::posix_memalign(&bounce_4p5, kPageAlignBytes, kSlot4p5Bytes) != 0 || bounce_4p5 == nullptr) {
        if (err) *err = "run_turn_boundary_slab4p5_promo: posix_memalign failed";
        return Q4Status::OUT_OF_MEMORY;
    }

    uint32_t nvme_cnt = 0u;
    uint32_t ram_cnt  = 0u;
    Q4Status wave_st  = Q4Status::OK;
    VkDevice dev      = vk_.device();

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd_;

    for (size_t base = 0u; base < num_pairs; base += kWaveMax) {
        const size_t wcnt = std::min(kWaveMax, num_pairs - base);
        VkBufferCopy regions[kWaveMax]{};
        uint32_t rcnt = 0u;

        for (size_t k = 0u; k < wcnt; ++k) {
            const Cand& c = cands[base + k];
            ElasticSlotInfo& es = elastic_slots_[victims[base + k].es_idx];

            const uint64_t stg_off = static_cast<uint64_t>(rcnt) * kSlot4p5Bytes;
            uint8_t* stg_dst = static_cast<uint8_t*>(staging_.mapped_ptr()) + stg_off;

            if (c.is_ram_3p5) {
                const uint32_t flat_idx = static_cast<uint32_t>(c.layer) * kExpertsPerLayer + c.expert;
                wave_st = q4k_.read_slot_4p5(flat_idx,
                                             static_cast<Q4Nvfp4ExpertSlot*>(bounce_4p5),
                                             /*verify_crc=*/false,
                                             err);
                if (!is_ok(wave_st)) break;
                std::memcpy(stg_dst, bounce_4p5, kSlot4p5Bytes);
                ++nvme_cnt;
            } else {
                if (c.ram_ptr == nullptr) continue;
                std::memcpy(stg_dst, c.ram_ptr, kSlot4p5Bytes);
                ++ram_cnt;
            }

            regions[rcnt].srcOffset = stg_off;
            regions[rcnt].dstOffset = arena_.expert_slot_offset(es.vram_slot);
            regions[rcnt].size      = kSlot4p5Bytes;
            ++rcnt;

            for (auto& inactive : elastic_slots_) {
                if (!inactive.active && inactive.ram_slot == c.ram_slot) {
                    const auto physical = inactive.vram_slot;
                    inactive = es;
                    inactive.active = false;
                    inactive.vram_slot = physical;
                    break;
                }
            }
            // Evict victim back to LOC_RAM_SLOT with its exact underlying shadow format (0 D2H copy!).
            ++promo_.pressure[es.layer_id].evictions;
            promo_.promoted(c.layer, c.expert);
            const uint8_t victim_fmt = ram_shadow_format(es.ram_slot);
            const Q4Error ee_ev = ert_.set_entry(
                es.layer_id, es.expert_id,
                Q4ExpertTier::LOC_RAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                victim_fmt,
                es.is_bnd,
                kErtInvalidVramSlot,
                es.ram_slot,
                es.ram_ptr,
                num_l);
            if (ee_ev != Q4Error::OK) {
                if (err) *err = std::string("tb_promo victim evict failed: ") + q4_error_name(ee_ev);
                wave_st = to_q4_status(ee_ev);
                break;
            }

            // Promote candidate into elastic VRAM slot with native NVFP4_4_5BPW (0).
            const bool c_is_bnd = (c.layer >= 38u);
            const Q4Error ee_pr = ert_.set_entry(
                c.layer, c.expert,
                Q4ExpertTier::LOC_VRAM_SLOT,
                Q4ErtLockState::UNLOCKED,
                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                c_is_bnd,
                es.vram_slot,
                c.ram_slot,
                c.ram_ptr,
                num_l);
            if (ee_pr != Q4Error::OK) {
                if (err) *err = std::string("tb_promo promote failed: ") + q4_error_name(ee_pr);
                wave_st = to_q4_status(ee_pr);
                break;
            }

            es.layer_id      = c.layer;
            es.expert_id     = c.expert;
            es.ram_slot      = c.ram_slot;
            es.ram_ptr       = c.ram_ptr;
            es.ram_format_id = ram_shadow_format(c.ram_slot);
            es.is_bnd        = c_is_bnd;
            es.active        = true;
        }
        if (!is_ok(wave_st) || rcnt == 0u) break;

        vkResetCommandBuffer(cmd_, 0u);
        if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
            wave_st = Q4Status::VK_COMMAND_FAILED;
            break;
        }
        vkCmdCopyBuffer(cmd_, staging_.buffer(), arena_.buffer(), rcnt, regions);
        if (base + wcnt == num_pairs) {
            auto status = record_tail_placement(total_hot_cap, staging_.buffer(), 0);
            if (!is_ok(status)) {
                std::free(bounce_4p5);
                return status;
            }
        }
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd_,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
            wave_st = Q4Status::VK_COMMAND_FAILED;
            break;
        }
        vkResetFences(dev, 1u, &fence_);
        if (checked(vkQueueSubmit(vk_.compute_queue(), 1u, &si, fence_)) != VK_SUCCESS ||
            checked(vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX)) != VK_SUCCESS) {
            wave_st = Q4Status::VK_COMMAND_FAILED;
            break;
        }
    }

    std::free(bounce_4p5);
    if (!is_ok(wave_st)) return wave_st;

    const Q4Error inv_err = ert_.verify_ert_hybrid_invariants(num_l, allow_exit);
    if (inv_err != Q4Error::OK) {
        if (err) *err = std::string("tb_promo ERT invariant violation: ") + q4_error_name(inv_err);
        return to_q4_status(inv_err);
    }
    Q4Status st = sync_ert_to_gpu(err);
    if (!is_ok(st)) return st;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[residency] tb_promo_slab_reads=%u slab4p5_promos=%u ram4p5_promos=%u\n",
                 nvme_cnt, nvme_cnt, ram_cnt);
    if (nvme_cnt || ram_cnt) session_lfu_warmed_ = true;
    if (out) {
        out->nvme_promoted = nvme_cnt;
        out->ram_promoted  = ram_cnt;
        out->elapsed_ms    = ms;
    }
    return Q4Status::OK;
}

namespace {
struct alignas(8) Q4ErtStateBlob {
    char     magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t experts_per_layer;
    uint32_t crc32c;
    uint8_t  model_sha256[32];
    uint16_t heat[kErtEntryCount];
};
} // namespace

Q4Status DecodeScheduler::save_ert_state(const std::string& path, std::string* err) const {
    if (!initialized_ || path.empty()) return Q4Status::OK;

    Q4ErtStateBlob blob{};
    std::memcpy(blob.magic, "Q4ERTS01", 8u);
    blob.version           = 1u;
    blob.num_layers        = q4k_.header().num_layers;
    blob.experts_per_layer = kExpertsPerLayer;
    std::memcpy(blob.model_sha256, q4k_.header().model_sha256, sizeof(blob.model_sha256));

    const uint32_t num_l = std::min<uint32_t>(q4k_.header().num_layers, kNumLayers);
    for (uint32_t l = 2u; l < num_l; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            blob.heat[ert_flat_index(l, e)] = promo_.expert_heat(l, e);
        }
    }
    // Preserve currently active elastic VRAM residents with at least boot_prior + 2 heat.
    for (const auto& es : elastic_slots_) {
        if (!es.active || es.layer_id < 2u || es.layer_id >= num_l || es.expert_id >= kExpertsPerLayer) continue;
        const size_t idx = ert_flat_index(es.layer_id, es.expert_id);
        const uint16_t floor_h = static_cast<uint16_t>(kHeadlessLfuDefaultBootPrior + 2u);
        if (blob.heat[idx] < floor_h) blob.heat[idx] = floor_h;
    }

    const size_t crc_off = offsetof(Q4ErtStateBlob, model_sha256);
    blob.crc32c = io::crc32c_hw(reinterpret_cast<const uint8_t*>(&blob) + crc_off,
                                sizeof(Q4ErtStateBlob) - crc_off);

    const std::string tmp_path = path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) {
        if (err) *err = "save_ert_state: failed to open " + tmp_path;
        return Q4Status::IO_WRITE_FAILED;
    }
    const size_t nw = std::fwrite(&blob, 1u, sizeof(blob), f);
    const int rc = std::fclose(f);
    if (nw != sizeof(blob) || rc != 0) {
        std::remove(tmp_path.c_str());
        if (err) *err = "save_ert_state: write failed for " + tmp_path;
        return Q4Status::IO_WRITE_FAILED;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        if (err) *err = "save_ert_state: rename failed for " + path;
        return Q4Status::IO_WRITE_FAILED;
    }
    return Q4Status::OK;
}

Q4Status DecodeScheduler::load_ert_state(const std::string& path,
                                         uint32_t* out_warmed,
                                         std::string* err) {
    if (out_warmed != nullptr) *out_warmed = 0u;
    if (!initialized_ || path.empty()) return Q4Status::OK;

    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        // First run: state file doesn't exist yet -> graceful cold start.
        return Q4Status::OK;
    }
    Q4ErtStateBlob blob{};
    const size_t nr = std::fread(&blob, 1u, sizeof(blob), f);
    std::fclose(f);
    if (nr != sizeof(blob) ||
        std::memcmp(blob.magic, "Q4ERTS01", 8u) != 0 ||
        blob.version != 1u ||
        blob.num_layers != q4k_.header().num_layers ||
        blob.experts_per_layer != kExpertsPerLayer) {
        std::fprintf(stderr, "[qwen4_ert_state] ignoring incompatible/truncated state file: %s\n", path.c_str());
        return Q4Status::OK;
    }
    const size_t crc_off = offsetof(Q4ErtStateBlob, model_sha256);
    const uint32_t calc_crc = io::crc32c_hw(reinterpret_cast<const uint8_t*>(&blob) + crc_off,
                                            sizeof(Q4ErtStateBlob) - crc_off);
    if (calc_crc != blob.crc32c) {
        std::fprintf(stderr, "[qwen4_ert_state] ignoring CRC32C mismatch in state file: %s\n", path.c_str());
        return Q4Status::OK;
    }
    if (std::memcmp(blob.model_sha256, q4k_.header().model_sha256, sizeof(blob.model_sha256)) != 0) {
        std::fprintf(stderr, "[qwen4_ert_state] ignoring model_sha256 mismatch in state file: %s\n", path.c_str());
        return Q4Status::OK;
    }

    std::vector<uint32_t> warm_hits(kErtEntryCount, 0u);
    const uint32_t num_l = std::min<uint32_t>(q4k_.header().num_layers, kNumLayers);
    for (uint32_t l = 2u; l < num_l; ++l) {
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            const size_t idx = ert_flat_index(l, e);
            if (blob.heat[idx] > 0u) {
                promo_.seed_expert_heat(l, e, blob.heat[idx]);
                warm_hits[idx] = static_cast<uint32_t>(blob.heat[idx]);
            }
        }
    }

    uint32_t uploaded = 0u;
    const uint32_t cap = std::max<uint32_t>(elastic_active_count_, 1u);
    Q4Status st = apply_prefill_elastic_warmup(warm_hits.data(), err, cap, &uploaded, /*force_when_disabled=*/true, /*min_hits=*/1u);
    if (!is_ok(st)) return st;
    if (uploaded > 0u) {
        ert_state_loaded_ = true;
        session_lfu_warmed_ = true;
    }
    if (out_warmed != nullptr) *out_warmed = uploaded;
    std::fprintf(stderr, "[qwen4_ert_state] loaded warm ERT state from %s (warmed=%u elastic_slots=%u hq2=0)\n",
                 path.c_str(), uploaded, elastic_active_count_);
    return Q4Status::OK;
}

Q4Status DecodeScheduler::prefill_tokens(const uint32_t* token_ids,
                                         uint32_t count,
                                         PrefillStats* out_stats,
                                         std::string* err) {
    if (!initialized_ || token_ids == nullptr || count == 0u) {
        if (err) *err = "DecodeScheduler::prefill_tokens: invalid arguments or uninitialized";
        return Q4Status::INVALID_ARGUMENT;
    }
    last_logits_piggybacked_m_ = 0u;
    if (static_cast<uint64_t>(seq_len_) + static_cast<uint64_t>(count) >
        static_cast<uint64_t>(cfg_.max_context_tokens)) {
        if (err) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "DecodeScheduler::prefill_tokens: context capacity exceeded: seq_len=%u + count=%u > max_context_tokens=%u",
                          seq_len_, count, cfg_.max_context_tokens);
            *err = buf;
        }
        return Q4Status::INVALID_ARGUMENT;
    }

    // Slice 4A: Evict any elastic VRAM slots colliding with KV slabs needed for [seq_len_..seq_len_+count),
    // and ingest prompt tokens into the draft-only shortlist.
    note_shortlist_tokens(token_ids, count);
    if (arena_.elastic_vram_enabled()) {
        Q4Status est = ensure_kv_capacity(seq_len_ + count, err);
        report_residency();
        if (!is_ok(est)) return est;
    }

    // Short-prompt bypass (seq_len < 16): feed via step_decode(M=1) so very short turns
    // pay 0 ms transient VRAM borrow/restore overhead. Prompts >= 16 run chunked prefill + warmup.
    if (count < 16u) {
        const auto t0 = std::chrono::steady_clock::now();
        DecodeStepOutput last_out{};
        for (uint32_t i = 0u; i < count; ++i) {
            Q4Status st = step_decode(&token_ids[i], 1u, &last_out, true, err, false, true);
            if (!is_ok(st)) return st;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        PrefillStats ps{};
        ps.tokens_prefilled = count;
        ps.total_ms         = ms;
        ps.prefill_tok_s    = (ms > 0.0) ? (static_cast<double>(count) * 1000.0 / ms) : 0.0;
        ps.last_lm_out      = last_out.lm_out[0];
        telemetry_.prefill_tok_s       = ps.prefill_tok_s;
        telemetry_.process_vm_swap_kib = query_process_vm_swap_kib();
        if (out_stats) *out_stats = ps;
        return Q4Status::OK;
    }

    // Lazy-init PrefillOrchestrator (0 extra cost for pure decode callers)
    if (!prefill_orch_.is_initialized()) {
        Q4Status ist = prefill_orch_.init(vk_, shader_dir_, isa_dump_dir_, err);
        if (!is_ok(ist)) return ist;
    }

    // Only run prefill_warmup on cold prompts (seq_len == 0, count >= 256).
    // Never clobber session LFU slots on extend_live_suffix follow-up turns!
    // The session's LFU history survives cold resets and ERT restores.
    const bool do_prefill_warmup = !diag_first && arena_.elastic_vram_enabled() && enable_prefill_warmup_ &&
                                   elastic_active_count_ > 0u &&
                                   seq_len_ == 0u && count >= 256u &&
                                   !session_lfu_warmed_;
    std::vector<uint32_t> prompt_expert_hits;
    if (do_prefill_warmup) {
        prompt_expert_hits.assign(kErtEntryCount, 0u);
    }

    PrefillExecContext ctx{};
    ctx.vk                = &vk_;
    ctx.pipelines_1c      = &pipelines_1c_;
    ctx.pipelines_1d      = &pipelines_1d_;
    ctx.weights           = &weights_;
    ctx.rt_bdas           = &rt_bdas_;
    ctx.cfg               = &cfg_;
    ctx.arena             = &arena_;
    ctx.staging           = &staging_;
    ctx.diag_first = diag_first;
    ctx.ert               = &ert_;
    ctx.q4k               = &q4k_;
    ctx.engram            = &engram_;
    ctx.uring_pool        = &uring_pool_;
    ctx.workers           = &workers_;
    ctx.rebar             = &rebar_;
    ctx.embed_table       = embed_table_;
    ctx.scratch_buf       = scratch_buf_.buf;
    ctx.off_gdn_conv_cur  = off_gdn_conv_[gdn_state_buf_idx_];
    ctx.off_ple_conv_cur  = off_ple_conv_[gdn_state_buf_idx_];
    ctx.off_qsa_tail_cur  = off_qsa_tail_[gdn_state_buf_idx_];
    ctx.off_x_stream      = off_x_stream_;
    ctx.gdn_state_buf_idx = gdn_state_buf_idx_;
    ctx.pos_base          = seq_len_;
    ctx.engram_ctx[0]     = engram_ctx_[0];
    ctx.engram_ctx[1]     = engram_ctx_[1];
    ctx.ple_enabled       = engram_.is_open();
    ctx.out_prompt_expert_hits = do_prefill_warmup ? prompt_expert_hits.data() : nullptr;

    uint32_t next_engram_ctx[2]{};
    PrefillStats ps{};
    Q4Status st = prefill_orch_.run_prefill(ctx, token_ids, count, next_engram_ctx, &ps, err);
    if (!is_ok(st)) return st;

    // Slice 6 Part B + Slice 9 Part C: Prefill-guided elastic VRAM warmup right after borrowed slots are restored!
    // When warm --ert-state was already loaded at boot, cap to <= 64 strong prompt hits (>= 3) so short prompts
    // don't overwrite 256 warm domain slots or add unnecessary startup TTFT.
    if (do_prefill_warmup) {
        const uint32_t warm_cap = std::min<uint32_t>(384u, std::max<uint32_t>(64u, count / 16u));
        const uint32_t warm_min = (count >= 2048u) ? 2u : 1u;
        Q4Status wst = apply_prefill_elastic_warmup(
            prompt_expert_hits.data(), err, warm_cap, nullptr, /*force_when_disabled=*/false, warm_min);
        if (!is_ok(wst)) return wst;
    }

    seq_len_ += count;
    token_history_.insert(token_history_.end(), token_ids, token_ids + count);
    engram_ctx_[0] = next_engram_ctx[0];
    engram_ctx_[1] = next_engram_ctx[1];
    telemetry_.prefill_tok_s       = ps.prefill_tok_s;
    telemetry_.process_vm_swap_kib = query_process_vm_swap_kib();
    if (out_stats) *out_stats = ps;
    return Q4Status::OK;
}

} // namespace qwen4::runtime
