#include "runtime/layer_executor.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>

#include "cpu/avx2_cold3p5_q4.h"
#include "cpu/avx2_nvfp4_q4.h"

namespace qwen4::runtime {

namespace {

constexpr uint64_t kScratchAlign = 256ULL;

uint64_t align_up_u64(uint64_t val, uint64_t align) noexcept {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

LayerScratchSlice alloc_slice(uint64_t& cursor, uint64_t bytes) noexcept {
    cursor = align_up_u64(cursor, kScratchAlign);
    LayerScratchSlice s{};
    s.offset = cursor;
    s.bytes  = bytes;
    s.bda    = 0;
    cursor += align_up_u64(bytes, kScratchAlign);
    return s;
}

void bind_slice_bda(LayerScratchSlice& s, VkDeviceAddress base) noexcept {
    s.bda = base + s.offset;
}

void cmd_ts(VkCommandBuffer cmd, VkQueryPool pool, bool enable, uint32_t& q_idx, uint32_t& out_slot) noexcept {
    if (!enable) {
        out_slot = UINT32_MAX;
        return;
    }
    out_slot = q_idx++;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, pool, out_slot);
}

} // namespace

LayerExecutor::~LayerExecutor() {
    shutdown();
}

void LayerExecutor::shutdown() noexcept {
    if (vk_ != nullptr && vk_->is_initialized()) {
        VkDevice dev = vk_->device();
        vkDeviceWaitIdle(dev);

        if (fa2_dpool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(dev, fa2_dpool_, nullptr);
            fa2_dpool_ = VK_NULL_HANDLE;
            fa2_dset_  = VK_NULL_HANDLE;
        }
        if (ts_pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(dev, ts_pool_, nullptr);
            ts_pool_ = VK_NULL_HANDLE;
        }
        if (fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(dev, fence_, nullptr);
            fence_ = VK_NULL_HANDLE;
        }
        if (cmd_ != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(dev, vk_->command_pool(), 1u, &cmd_);
            cmd_ = VK_NULL_HANDLE;
        }
        if (fallback_stg_map_ != nullptr && fallback_stg_mem_ != VK_NULL_HANDLE) {
            vkUnmapMemory(dev, fallback_stg_mem_);
            fallback_stg_map_ = nullptr;
        }
        if (fallback_stg_buf_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(dev, fallback_stg_buf_, nullptr);
            fallback_stg_buf_ = VK_NULL_HANDLE;
        }
        if (fallback_stg_mem_ != VK_NULL_HANDLE) {
            vkFreeMemory(dev, fallback_stg_mem_, nullptr);
            fallback_stg_mem_ = VK_NULL_HANDLE;
        }
        if (scratch_buf_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(dev, scratch_buf_, nullptr);
            scratch_buf_ = VK_NULL_HANDLE;
        }
        if (scratch_mem_ != VK_NULL_HANDLE) {
            vkFreeMemory(dev, scratch_mem_, nullptr);
            scratch_mem_ = VK_NULL_HANDLE;
        }
    }

    scratch_bda_        = 0;
    fallback_stg_bda_   = 0;
    fallback_stg_bytes_ = 0;
    scratch_            = {};
    vk_                 = nullptr;
    rebar_              = nullptr;
    ert_                = nullptr;
    workers_            = nullptr;
    pipelines_          = nullptr;
    staging_            = nullptr;
    uring_pool_         = nullptr;
    engram_reader_      = nullptr;
    initialized_        = false;
    next_engram_seq_    = 1u;
}

Q4Status LayerExecutor::init(const VkContext& vk,
                             RebarMailbox& rebar,
                             ErtTable& ert,
                             cpu::WorkerPool& workers,
                             const SingleLayerPipelines& pipelines,
                             StagingRing* staging,
                             io::UringPool* uring_pool,
                             io::EngramReader* engram_reader,
                             std::string* err) {
    shutdown();

    if (!vk.is_initialized() || !rebar.is_initialized() || !workers.is_initialized() || !pipelines.is_initialized()) {
        if (err) *err = "LayerExecutor::init: VkContext, RebarMailbox, WorkerPool, and SingleLayerPipelines must be initialized";
        return Q4Status::INVALID_ARGUMENT;
    }

    vk_            = &vk;
    rebar_         = &rebar;
    ert_           = &ert;
    workers_       = &workers;
    pipelines_     = &pipelines;
    staging_       = (staging != nullptr && staging->is_initialized()) ? staging : nullptr;
    uring_pool_    = uring_pool;
    engram_reader_ = engram_reader;
    timestamp_period_ns_ = static_cast<double>(vk.device_properties().limits.timestampPeriod);
    if (timestamp_period_ns_ <= 0.0) {
        timestamp_period_ns_ = 1.0;
    }

    const Q4Status st = allocate_scratch_and_sync(err);
    if (!is_ok(st)) {
        shutdown();
        return st;
    }

    initialized_ = true;

    // Initialize default qsa_w_idx = 1/sqrt(128.0f) and zero qsa_hist_global
    std::array<float, 16> default_w_idx{};
    const float inv_sqrt_128 = 1.0f / std::sqrt(128.0f);
    default_w_idx.fill(inv_sqrt_128);
    if (!is_ok(upload_host_to_vram(default_w_idx.data(),
                                   default_w_idx.size() * sizeof(float),
                                   scratch_buf_,
                                   scratch_.qsa_w_idx.offset,
                                   err))) {
        shutdown();
        return Q4Status::VK_COMMAND_FAILED;
    }

    std::vector<uint32_t> zero_hist(4u * 2048u, 0u);
    if (!is_ok(upload_host_to_vram(zero_hist.data(),
                                   zero_hist.size() * sizeof(uint32_t),
                                   scratch_buf_,
                                   scratch_.qsa_hist_global.offset,
                                   err))) {
        shutdown();
        return Q4Status::VK_COMMAND_FAILED;
    }

    if (!is_ok(upload_ert_to_gpu(err))) {
        shutdown();
        return Q4Status::VK_COMMAND_FAILED;
    }

    return Q4Status::OK;
}

Q4Status LayerExecutor::allocate_scratch_and_sync(std::string* err) {
    uint64_t cur = 0ULL;
    scratch_.indirect_block    = alloc_slice(cur, sizeof(Q4IndirectDispatchBlock));
    scratch_.ert_mirror        = alloc_slice(cur, kErtTableBytes);
    scratch_.routing_plan      = alloc_slice(cur, sizeof(Q4RoutingPlan));
    scratch_.h_norm            = alloc_slice(cur, 4ULL * 4ULL * kHiddenDim * sizeof(float));
    scratch_.hc_z              = alloc_slice(cur, 4ULL * kHcLowRank * sizeof(float));
    scratch_.hc_wup_out        = alloc_slice(cur, 4ULL * 4ULL * kHiddenDim * sizeof(float));
    scratch_.mixed_attn        = alloc_slice(cur, 4ULL * kHiddenDim * sizeof(float));
    scratch_.mixed_moe         = alloc_slice(cur, 4ULL * kHiddenDim * sizeof(float));
    scratch_.inj_attn          = alloc_slice(cur, 4ULL * 4ULL * sizeof(float));
    scratch_.inj_mlp           = alloc_slice(cur, 4ULL * 4ULL * sizeof(float));
    scratch_.mixer_out         = alloc_slice(cur, 4ULL * kHiddenDim * sizeof(float));
    scratch_.router_logits     = alloc_slice(cur, 4ULL * kExpertsPerLayer * sizeof(float));
    scratch_.shared_gate_logit = alloc_slice(cur, 4ULL * sizeof(float));
    scratch_.swiglu_buf        = alloc_slice(cur, kRoutingTotalSlots * 4ULL * kMoeInterDim * sizeof(float));
    scratch_.down_partials     = alloc_slice(cur, kRoutingTotalSlots * 4ULL * kHiddenDim * sizeof(float));

    // Slice A
    scratch_.gdn_inproj_out    = alloc_slice(cur, 4ULL * 12352ULL * sizeof(float));
    scratch_.gdn_ba_out        = alloc_slice(cur, 4ULL * 64ULL * sizeof(float));
    scratch_.gdn_z             = alloc_slice(cur, 4ULL * kGdnVHeads * kGdnHeadDim * sizeof(float));
    scratch_.gdn_q             = alloc_slice(cur, 4ULL * kGdnKHeads * kGdnHeadDim * sizeof(float));
    scratch_.gdn_k             = alloc_slice(cur, 4ULL * kGdnKHeads * kGdnHeadDim * sizeof(float));
    scratch_.gdn_v             = alloc_slice(cur, 4ULL * kGdnVHeads * kGdnHeadDim * sizeof(float));
    scratch_.gdn_alpha         = alloc_slice(cur, 4ULL * kGdnVHeads * sizeof(float));
    scratch_.gdn_beta          = alloc_slice(cur, 4ULL * kGdnVHeads * sizeof(float));
    scratch_.gdn_o_out         = alloc_slice(cur, 4ULL * kGdnVHeads * kGdnHeadDim * sizeof(float));
    scratch_.engram_kv_out     = alloc_slice(cur, 4ULL * 10240ULL * sizeof(float));

    // Slice B
    scratch_.qsa_qkv_idx_out   = alloc_slice(cur, 4ULL * 9856ULL * sizeof(float));
    scratch_.qsa_q_out         = alloc_slice(cur, 4ULL * kQsaQHeads * kQsaHeadDim * sizeof(uint16_t));
    scratch_.qsa_q_idx_out     = alloc_slice(cur, 4ULL * kIndexerNHeads * kIndexerHeadDim * sizeof(uint16_t));
    scratch_.qsa_w_idx         = alloc_slice(cur, 4ULL * kIndexerNHeads * sizeof(float));
    scratch_.qsa_scores_u32    = alloc_slice(cur, 4ULL * 66048ULL * sizeof(uint32_t));
    scratch_.qsa_hist_global   = alloc_slice(cur, 4ULL * 2048ULL * sizeof(uint32_t));
    scratch_.qsa_sel_blk       = alloc_slice(cur, 4ULL * 512ULL * sizeof(uint32_t));
    scratch_.qsa_o_part        = alloc_slice(cur, 4ULL * kQsaQHeads * 64ULL * kQsaHeadDim * sizeof(float));
    scratch_.qsa_ml_part       = alloc_slice(cur, 4ULL * kQsaQHeads * 64ULL * 2ULL * sizeof(float));
    scratch_.qsa_attn_out      = alloc_slice(cur, 4ULL * kQsaQHeads * kQsaHeadDim * sizeof(uint16_t));

    scratch_.total_bytes = align_up_u64(cur, 4096ULL);

    const VkBufferUsageFlags scratch_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    Q4Status st = vk_->create_bda_buffer(scratch_.total_bytes,
                                         scratch_usage,
                                         vk_->vram_mem_type(),
                                         false,
                                         &scratch_buf_,
                                         &scratch_mem_,
                                         &scratch_bda_,
                                         nullptr,
                                         err);
    if (!is_ok(st)) {
        return st;
    }

    bind_slice_bda(scratch_.indirect_block,    scratch_bda_);
    bind_slice_bda(scratch_.ert_mirror,        scratch_bda_);
    bind_slice_bda(scratch_.routing_plan,      scratch_bda_);
    bind_slice_bda(scratch_.h_norm,            scratch_bda_);
    bind_slice_bda(scratch_.hc_z,              scratch_bda_);
    bind_slice_bda(scratch_.hc_wup_out,        scratch_bda_);
    bind_slice_bda(scratch_.mixed_attn,        scratch_bda_);
    bind_slice_bda(scratch_.mixed_moe,         scratch_bda_);
    bind_slice_bda(scratch_.inj_attn,          scratch_bda_);
    bind_slice_bda(scratch_.inj_mlp,           scratch_bda_);
    bind_slice_bda(scratch_.mixer_out,         scratch_bda_);
    bind_slice_bda(scratch_.router_logits,     scratch_bda_);
    bind_slice_bda(scratch_.shared_gate_logit, scratch_bda_);
    bind_slice_bda(scratch_.swiglu_buf,        scratch_bda_);
    bind_slice_bda(scratch_.down_partials,     scratch_bda_);

    bind_slice_bda(scratch_.gdn_inproj_out,    scratch_bda_);
    bind_slice_bda(scratch_.gdn_ba_out,        scratch_bda_);
    bind_slice_bda(scratch_.gdn_z,             scratch_bda_);
    bind_slice_bda(scratch_.gdn_q,             scratch_bda_);
    bind_slice_bda(scratch_.gdn_k,             scratch_bda_);
    bind_slice_bda(scratch_.gdn_v,             scratch_bda_);
    bind_slice_bda(scratch_.gdn_alpha,         scratch_bda_);
    bind_slice_bda(scratch_.gdn_beta,          scratch_bda_);
    bind_slice_bda(scratch_.gdn_o_out,         scratch_bda_);
    bind_slice_bda(scratch_.engram_kv_out,     scratch_bda_);

    bind_slice_bda(scratch_.qsa_qkv_idx_out,   scratch_bda_);
    bind_slice_bda(scratch_.qsa_q_out,         scratch_bda_);
    bind_slice_bda(scratch_.qsa_q_idx_out,     scratch_bda_);
    bind_slice_bda(scratch_.qsa_w_idx,         scratch_bda_);
    bind_slice_bda(scratch_.qsa_scores_u32,    scratch_bda_);
    bind_slice_bda(scratch_.qsa_hist_global,   scratch_bda_);
    bind_slice_bda(scratch_.qsa_sel_blk,       scratch_bda_);
    bind_slice_bda(scratch_.qsa_o_part,        scratch_bda_);
    bind_slice_bda(scratch_.qsa_ml_part,       scratch_bda_);
    bind_slice_bda(scratch_.qsa_attn_out,      scratch_bda_);

    if (staging_ == nullptr) {
        fallback_stg_bytes_ = 8ULL * 1024ULL * 1024ULL;
        const VkBufferUsageFlags stg_usage =
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        st = vk_->create_bda_buffer(fallback_stg_bytes_,
                                    stg_usage,
                                    vk_->gtt_staging_mem_type(),
                                    true,
                                    &fallback_stg_buf_,
                                    &fallback_stg_mem_,
                                    &fallback_stg_bda_,
                                    &fallback_stg_map_,
                                    err);
        if (!is_ok(st)) {
            return st;
        }
    }

    VkDevice dev = vk_->device();

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = vk_->command_pool();
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(dev, &cbai, &cmd_) != VK_SUCCESS) {
        if (err) *err = "vkAllocateCommandBuffers failed";
        return Q4Status::OUT_OF_MEMORY;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(dev, &fci, nullptr, &fence_) != VK_SUCCESS) {
        if (err) *err = "vkCreateFence failed";
        return Q4Status::VK_INIT_FAILED;
    }

    VkQueryPoolCreateInfo qpci{};
    qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = kMaxTimestampQueries;
    if (vkCreateQueryPool(dev, &qpci, nullptr, &ts_pool_) != VK_SUCCESS) {
        if (err) *err = "vkCreateQueryPool(TIMESTAMP) failed";
        return Q4Status::VK_INIT_FAILED;
    }

    if (pipelines_->prefill_fa2_ds_layout() != VK_NULL_HANDLE) {
        VkDescriptorPoolSize pool_size{};
        pool_size.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = 4u;

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = 1u;
        dpci.poolSizeCount = 1u;
        dpci.pPoolSizes    = &pool_size;
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &fa2_dpool_) != VK_SUCCESS) {
            if (err) *err = "vkCreateDescriptorPool(FA2) failed";
            return Q4Status::VK_INIT_FAILED;
        }

        VkDescriptorSetLayout dsl = pipelines_->prefill_fa2_ds_layout();
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = fa2_dpool_;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts        = &dsl;
        if (vkAllocateDescriptorSets(dev, &dsai, &fa2_dset_) != VK_SUCCESS) {
            if (err) *err = "vkAllocateDescriptorSets(FA2) failed";
            return Q4Status::OUT_OF_MEMORY;
        }
    }

    return Q4Status::OK;
}

void LayerExecutor::cmd_compute_barrier(VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier2 mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

    VkDependencyInfo dep{};
    dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers    = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void LayerExecutor::cmd_compute_to_indirect_barrier(VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier2 mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask  = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo dep{};
    dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers    = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

Q4Status LayerExecutor::upload_host_to_vram(const void* src_host,
                                            size_t bytes,
                                            VkBuffer dst_vram_buf,
                                            uint64_t dst_vram_offset,
                                            std::string* err) const {
    if (!initialized_ || src_host == nullptr || dst_vram_buf == VK_NULL_HANDLE) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (bytes == 0u) return Q4Status::OK;

    if (staging_ != nullptr) {
        return staging_->upload_to_vram(*vk_, src_host, bytes, dst_vram_buf, dst_vram_offset, 0u, err);
    }

    const auto* src_bytes = static_cast<const uint8_t*>(src_host);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, static_cast<size_t>(fallback_stg_bytes_));
        std::memcpy(fallback_stg_map_, src_bytes + done, chunk);
        const Q4Status st = vk_->copy_buffer_sync(
            fallback_stg_buf_, 0ULL, dst_vram_buf, dst_vram_offset + done, chunk, err);
        if (!is_ok(st)) return st;
        done += chunk;
    }
    return Q4Status::OK;
}

Q4Status LayerExecutor::read_vram_to_host(VkBuffer src_vram_buf,
                                          uint64_t src_vram_offset,
                                          void* dst_host,
                                          size_t bytes,
                                          std::string* err) const {
    if (!initialized_ || src_vram_buf == VK_NULL_HANDLE || dst_host == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (bytes == 0u) return Q4Status::OK;

    VkBuffer stg_buf   = (staging_ != nullptr) ? staging_->buffer() : fallback_stg_buf_;
    void*    stg_map   = (staging_ != nullptr) ? staging_->mapped_ptr() : fallback_stg_map_;
    size_t   stg_cap   = (staging_ != nullptr) ? static_cast<size_t>(kGttStagingHalfBytes) : static_cast<size_t>(fallback_stg_bytes_);

    auto* dst_bytes = static_cast<uint8_t*>(dst_host);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, stg_cap);
        const Q4Status st = vk_->copy_buffer_sync(
            src_vram_buf, src_vram_offset + done, stg_buf, 0ULL, chunk, err);
        if (!is_ok(st)) return st;
        std::memcpy(dst_bytes + done, stg_map, chunk);
        done += chunk;
    }
    return Q4Status::OK;
}

Q4Status LayerExecutor::upload_ert_to_gpu(std::string* err) {
    if (!initialized_) return Q4Status::INVALID_ARGUMENT;
    return upload_host_to_vram(&ert_->raw_table(),
                               kErtTableBytes,
                               scratch_buf_,
                               scratch_.ert_mirror.offset,
                               err);
}

Q4Status LayerExecutor::configure_forced_ert_split(uint32_t layer_id,
                                                   const std::vector<ForcedErtExpertSpec>& specs,
                                                   uint32_t num_layers,
                                                   std::string* err) {
    if (!initialized_) return Q4Status::INVALID_ARGUMENT;
    const bool is_bnd = is_boundary_layer(layer_id, num_layers);
    for (const auto& sp : specs) {
        const Q4ErtLockState lock = is_bnd ? Q4ErtLockState::PINNED : Q4ErtLockState::UNLOCKED;
        const Q4Error e = ert_->set_entry(layer_id,
                                          sp.expert_id,
                                          sp.tier,
                                          lock,
                                          sp.format_id,
                                          is_bnd,
                                          sp.vram_slot_idx,
                                          sp.ram_slot_idx,
                                          sp.ram_ptr,
                                          num_layers);
        if (e != Q4Error::OK) {
            if (err) {
                *err = "configure_forced_ert_split rejected by HQ guard (Q4Error=" +
                       std::to_string(static_cast<uint32_t>(e)) + ")";
            }
            return to_q4_status(e);
        }
    }
    return upload_ert_to_gpu(err);
}

double LayerExecutor::ticks_to_us(uint64_t t0, uint64_t t1) const noexcept {
    if (t1 <= t0) return 0.0;
    return static_cast<double>(t1 - t0) * timestamp_period_ns_ * 1e-3;
}

Q4Status LayerExecutor::read_timestamps(uint32_t count,
                                        std::vector<uint64_t>* out_ticks,
                                        std::string* err) const {
    out_ticks->assign(count, 0ULL);
    if (count == 0u) return Q4Status::OK;
    const VkResult vr = vkGetQueryPoolResults(
        vk_->device(),
        ts_pool_,
        0u,
        count,
        count * sizeof(uint64_t),
        out_ticks->data(),
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (vr != VK_SUCCESS) {
        if (err) *err = "vkGetQueryPoolResults(TIMESTAMP) failed";
        return Q4Status::VK_COMMAND_FAILED;
    }
    return Q4Status::OK;
}

void LayerExecutor::service_cpu_moe_request(uint32_t req_seq, uint32_t* out_experts_evaluated) noexcept {
    _mm_lfence();
    Q4RebarMailbox* mb = rebar_->mailbox();
    const uint32_t raw_misses = static_cast<const volatile uint32_t&>(mb->ctrl.num_misses);
    const uint32_t raw_m      = static_cast<const volatile uint32_t&>(mb->ctrl.active_m);
    const uint32_t num_misses = std::min(raw_misses, kRebarMaxMisses);
    const uint32_t active_m   = std::clamp(raw_m, 1u, kRebarMaxM);

    // Copy input activations from uncached ReBAR into cached 64B-aligned DDR4 once
    for (uint32_t m = 0u; m < active_m; ++m) {
        std::memcpy(cpu_x_cache_[m], mb->gpu_to_cpu_x[m], kHiddenDim * sizeof(float));
        std::memset(cpu_accum_[m], 0, kHiddenDim * sizeof(float));
    }

    struct GroupedMiss {
        uint32_t layer_id = 0u;
        uint32_t expert_id = 0u;
        uint8_t  format_id = 0u;
        uint32_t m_count = 0u;
        uint32_t m_idx[kRebarMaxM]{};
        float    weights[kRebarMaxM]{};
    };

    GroupedMiss groups[kRebarMaxMisses]{};
    uint32_t num_groups = 0u;

    for (uint32_t i = 0u; i < num_misses; ++i) {
        const Q4RebarMissDesc desc = mb->misses[i];
        const uint32_t expert_id   = desc.packed_meta & 0xFFu;
        const uint32_t layer_id    = (desc.packed_meta >> 8u) & 0xFFu;
        const uint32_t token_m     = (desc.packed_meta >> 16u) & 0xFu;
        const uint8_t  fmt_id      = rebar_miss_format_id(desc.ram_slot_and_fmt);
        if (token_m >= active_m) continue;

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
            const uint32_t slot = groups[g_idx].m_count++;
            groups[g_idx].m_idx[slot]   = token_m;
            groups[g_idx].weights[slot] = desc.router_weight;
        }
    }

    uint32_t status = 0u;
    uint32_t eval_count = 0u;

    for (uint32_t g = 0u; g < num_groups; ++g) {
        const GroupedMiss& grp = groups[g];
        void* slot_ptr = ert_->ram_slot_ptr(grp.layer_id, grp.expert_id);
        if (slot_ptr == nullptr) {
            status = 1u;
            continue;
        }

        const int m_eff = static_cast<int>(grp.m_count);
        for (uint32_t k = 0u; k < grp.m_count; ++k) {
            std::memcpy(cpu_x_sub_[k], cpu_x_cache_[grp.m_idx[k]], kHiddenDim * sizeof(float));
        }

        if (grp.format_id == static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW)) {
            const auto& slot = *reinterpret_cast<const Q4Nvfp4ExpertSlot*>(slot_ptr);
            cpu::avx2_nvfp4_expert_swiglu(*workers_,
                                          slot,
                                          &cpu_x_sub_[0][0],
                                          m_eff,
                                          &cpu_mid_scratch_[0][0],
                                          &cpu_y_sub_[0][0]);
        } else {
            const auto& slot = *reinterpret_cast<const Q4Cold3p5ExpertSlot*>(slot_ptr);
            cpu::avx2_cold3p5_expert_swiglu(*workers_,
                                            slot,
                                            &cpu_x_sub_[0][0],
                                            m_eff,
                                            &cpu_mid_scratch_[0][0],
                                            &cpu_y_sub_[0][0]);
        }

        for (uint32_t k = 0u; k < grp.m_count; ++k) {
            const float w = grp.weights[k];
            float* dst = cpu_accum_[grp.m_idx[k]];
            const float* src = cpu_y_sub_[k];
            for (uint32_t d = 0u; d < kHiddenDim; ++d) {
                dst[d] += w * src[d];
            }
        }
        ++eval_count;
    }

    for (uint32_t m = 0u; m < active_m; ++m) {
        std::memcpy(mb->cpu_summed_partial[m], cpu_accum_[m], kHiddenDim * sizeof(float));
    }
    _mm_sfence();
    rebar_->signal_cpu_done(req_seq, eval_count, status);

    if (out_experts_evaluated != nullptr) {
        *out_experts_evaluated += eval_count;
    }
}

Q4Status LayerExecutor::submit_and_serve_rebar(VkCommandBuffer cmd,
                                               bool run_engram_async,
                                               const SliceARunParams* engram_params,
                                               uint32_t engram_target_seq,
                                               io::EngramFetchStats* out_engram_stats,
                                               uint32_t* out_reqs_serviced,
                                               uint32_t* out_experts_evaluated,
                                               std::string* err) {
    VkDevice dev = vk_->device();
    vkResetFences(dev, 1u, &fence_);

    // Clear watchdog state before submit (monotonic doorbells are NEVER reset!)
    rebar_->mailbox()->ctrl.watchdog_tripped = REBAR_WD_OK;
    _mm_sfence();

    uint32_t last_req_seq = rebar_->read_gpu_req_seq();

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd;
    if (vkQueueSubmit(vk_->compute_queue(), 1u, &si, fence_) != VK_SUCCESS) {
        if (err) *err = "vkQueueSubmit failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    // Core-0 concurrent Engram fetch (hides behind GPU preamble / Layer-0 execution!)
    if (run_engram_async && engram_params != nullptr) {
        if (engram_params->engram_rows_prepopulated) {
            rebar_->signal_engram_done(engram_target_seq, 0u, 0u, 0u);
        } else if (engram_reader_ != nullptr && uring_pool_ != nullptr && engram_params->engram_token_ids != nullptr) {
            io::EngramFetchStats stats{};
            const Q4Status est = engram_reader_->fetch_batch(*uring_pool_,
                                                             engram_params->engram_token_ids,
                                                             engram_params->active_m,
                                                             engram_params->engram_prev_ctx,
                                                             rebar_->mailbox()->engram_l1_rows,
                                                             engram_params->engram_next_ctx_out,
                                                             &stats,
                                                             err);
            const uint32_t status = is_ok(est) ? 0u : 1u;
            rebar_->signal_engram_done(engram_target_seq, stats.unique_pages_read, stats.cache_hits, status);
            if (out_engram_stats != nullptr) {
                *out_engram_stats = stats;
            }
            if (!is_ok(est)) {
                vkWaitForFences(dev, 1u, &fence_, VK_TRUE, UINT64_MAX);
                return est;
            }
        } else {
            // No EngramReader/tokens configured: signal ready immediately so GPU does not stall
            rebar_->signal_engram_done(engram_target_seq, 0u, 0u, 0u);
        }
    }

    uint32_t reqs_serviced = 0u;
    uint32_t experts_eval  = 0u;

    // Core-0 deadlock-free M_REBAR polling loop interleaved with vkGetFenceStatus
    while (vkGetFenceStatus(dev, fence_) == VK_NOT_READY) {
        const uint32_t req = rebar_->read_gpu_req_seq();
        if (req > last_req_seq) {
            service_cpu_moe_request(req, &experts_eval);
            last_req_seq = req;
            ++reqs_serviced;
        } else {
            _mm_pause();
        }
    }

    // Trailing drain check in case a request arrived right as fence signaled
    const uint32_t trailing_req = rebar_->read_gpu_req_seq();
    if (trailing_req > last_req_seq) {
        service_cpu_moe_request(trailing_req, &experts_eval);
        ++reqs_serviced;
    }

    if (out_reqs_serviced != nullptr)     *out_reqs_serviced     = reqs_serviced;
    if (out_experts_evaluated != nullptr) *out_experts_evaluated = experts_eval;

    const uint32_t wd = rebar_->read_watchdog_tripped();
    if (wd != REBAR_WD_OK) {
        if (err) {
            *err = (wd == REBAR_WD_MOE_TIMEOUT)
                       ? "M_REBAR GPU watchdog tripped (REBAR_WD_MOE_TIMEOUT)"
                       : "M_REBAR GPU watchdog tripped (REBAR_WD_ENGRAM_TIMEOUT)";
        }
        return Q4Status::REBAR_WATCHDOG_TIMEOUT;
    }
    return Q4Status::OK;
}

void LayerExecutor::record_hc_pre(VkCommandBuffer cmd,
                                  const HcWeightsBda& hc,
                                  VkDeviceAddress x_bda,
                                  uint32_t active_m,
                                  float norm_eps,
                                  bool w_up_apply_sigmoid) const noexcept {
    // 1a. hc_pre_mix_rebar_merge: hc_norm(X) + inj_attn
    {
        const auto& p = pipelines_->hc_pre_mix_rebar_merge();
        PcHcPreMixRebarMerge pc{};
        pc.x_addr                = x_bda;
        pc.h_norm_addr           = scratch_.h_norm.bda;
        pc.norm_w_addr           = hc.norm_w_bda;
        pc.w_inj_or_wup_addr     = hc.w_inj_bda;
        pc.inj_or_mixed_out_addr = scratch_.inj_attn.bda;
        pc.rebar_bda             = rebar_->bda();
        pc.active_m              = active_m;
        pc.flags                 = HC_PRE_FLAG_NORM_AND_INJ | (hc.norm_w_is_fp16 ? HC_PRE_FLAG_NORM_W_FP16 : 0u);
        pc.norm_eps              = norm_eps;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }

    // 1b. dense_nvfp4_gemv: z_256 = silu((W_down @ h_norm) / 4.0f)
    {
        const auto& p = pipelines_->dense_nvfp4_gemv();
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = scratch_.h_norm.bda;
        pc.w_nib_addr   = hc.w_down_nib_bda;
        pc.w_scl_addr   = hc.w_down_scl_bda;
        pc.y_addr       = scratch_.hc_z.bda;
        pc.m_count      = active_m;
        pc.n_dim        = kHcLowRank;
        pc.k_dim        = 4u * kHiddenDim;
        pc.tensor_scale = hc.w_down_tensor_scale * 0.25f;
        pc.act_mode     = DENSE_ACT_SILU;
        pc.flags        = DENSE_FLAG_X_IS_FP32;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (pc.n_dim + 3u) / 4u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }

    // 1c. dense_nvfp4_gemv: w_up_out = (sigmoid?)(W_up @ z_256)
    {
        const auto& p = pipelines_->dense_nvfp4_gemv();
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = scratch_.hc_z.bda;
        pc.w_nib_addr   = hc.w_up_nib_bda;
        pc.w_scl_addr   = hc.w_up_scl_bda;
        pc.y_addr       = scratch_.hc_wup_out.bda;
        pc.m_count      = active_m;
        pc.n_dim        = 4u * kHiddenDim;
        pc.k_dim        = kHcLowRank;
        pc.tensor_scale = hc.w_up_tensor_scale;
        pc.act_mode     = w_up_apply_sigmoid ? DENSE_ACT_SIGMOID : DENSE_ACT_NONE;
        pc.flags        = DENSE_FLAG_X_IS_FP32;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (pc.n_dim + 3u) / 4u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }

    // 1d. hc_pre_mix_rebar_merge: combine w_up_out with h_norm -> mixed_attn
    {
        const auto& p = pipelines_->hc_pre_mix_rebar_merge();
        PcHcPreMixRebarMerge pc{};
        pc.x_addr                = x_bda;
        pc.h_norm_addr           = scratch_.h_norm.bda;
        pc.w_inj_or_wup_addr     = scratch_.hc_wup_out.bda;
        pc.inj_or_mixed_out_addr = scratch_.mixed_attn.bda;
        pc.active_m              = active_m;
        pc.flags                 = HC_PRE_FLAG_COMBINE_WUP;
        pc.norm_eps              = norm_eps;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }
}

void LayerExecutor::record_hc_post_and_moe(VkCommandBuffer cmd,
                                           const HcWeightsBda& hc,
                                           const MoeWeightsBda& moe,
                                           VkDeviceAddress x_bda,
                                           VkDeviceAddress mixer_out_bda,
                                           uint32_t layer_id,
                                           uint32_t active_m,
                                           uint32_t token_seq,
                                           uint32_t next_req_seq,
                                           float norm_eps,
                                           bool w_up_apply_sigmoid,
                                           bool finalize_moe_merge,
                                           uint64_t watchdog_timeout_ticks,
                                           uint32_t poll_backoff_ticks,
                                           bool record_timestamps,
                                           uint32_t* q_idx,
                                           uint32_t* q_hc_post_start,
                                           uint32_t* q_hc_post_end,
                                           uint32_t* q_rtr_gemv_end,
                                           uint32_t* q_rtr_disp_end,
                                           uint32_t* q_moe_gu_end,
                                           uint32_t* q_moe_dn_end,
                                           uint32_t* q_moe_merge_end) const noexcept {
    cmd_ts(cmd, ts_pool_, record_timestamps, *q_idx, *q_hc_post_start);

    // 11a. hc_post_mixer_pre_moe: X += inj_attn * mixer_out; h_norm = hc_norm(X); inj_mlp
    {
        const auto& p = pipelines_->hc_post_mixer_pre_moe();
        PcHcPostMixerPreMoe pc{};
        pc.x_addr                = x_bda;
        pc.mixer_out_addr        = mixer_out_bda;
        pc.inj_in_addr           = scratch_.inj_attn.bda;
        pc.h_norm_addr           = scratch_.h_norm.bda;
        pc.norm_w_addr           = hc.norm_w_bda;
        pc.w_inj_or_wup_addr     = hc.w_inj_bda;
        pc.inj_or_mixed_out_addr = scratch_.inj_mlp.bda;
        pc.active_m              = active_m;
        pc.flags                 = HC_POST_FLAG_ADD_MIXER | HC_POST_FLAG_NORM_AND_INJ |
                                   (hc.norm_w_is_fp16 ? HC_POST_FLAG_NORM_W_FP16 : 0u);
        pc.norm_eps              = norm_eps;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }

    // 11b. dense_nvfp4_gemv: mlp W_down
    {
        const auto& p = pipelines_->dense_nvfp4_gemv();
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = scratch_.h_norm.bda;
        pc.w_nib_addr   = hc.w_down_nib_bda;
        pc.w_scl_addr   = hc.w_down_scl_bda;
        pc.y_addr       = scratch_.hc_z.bda;
        pc.m_count      = active_m;
        pc.n_dim        = kHcLowRank;
        pc.k_dim        = 4u * kHiddenDim;
        pc.tensor_scale = hc.w_down_tensor_scale * 0.25f;
        pc.act_mode     = DENSE_ACT_SILU;
        pc.flags        = DENSE_FLAG_X_IS_FP32;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (pc.n_dim + 3u) / 4u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }

    // 11c. dense_nvfp4_gemv: mlp W_up
    {
        const auto& p = pipelines_->dense_nvfp4_gemv();
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = scratch_.hc_z.bda;
        pc.w_nib_addr   = hc.w_up_nib_bda;
        pc.w_scl_addr   = hc.w_up_scl_bda;
        pc.y_addr       = scratch_.hc_wup_out.bda;
        pc.m_count      = active_m;
        pc.n_dim        = 4u * kHiddenDim;
        pc.k_dim        = kHcLowRank;
        pc.tensor_scale = hc.w_up_tensor_scale;
        pc.act_mode     = w_up_apply_sigmoid ? DENSE_ACT_SIGMOID : DENSE_ACT_NONE;
        pc.flags        = DENSE_FLAG_X_IS_FP32;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (pc.n_dim + 3u) / 4u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }

    // 11d. hc_post_mixer_pre_moe: combine -> mixed_moe + mirror to M_REBAR gpu_to_cpu_x
    {
        const auto& p = pipelines_->hc_post_mixer_pre_moe();
        PcHcPostMixerPreMoe pc{};
        pc.x_addr                  = x_bda;
        pc.h_norm_addr             = scratch_.h_norm.bda;
        pc.w_inj_or_wup_addr       = scratch_.hc_wup_out.bda;
        pc.inj_or_mixed_out_addr   = scratch_.mixed_moe.bda;
        pc.rebar_gpu_to_cpu_x_addr = rebar_->bda() + offsetof(Q4RebarMailbox, gpu_to_cpu_x);
        pc.active_m                = active_m;
        pc.flags                   = HC_POST_FLAG_COMBINE_WUP | HC_POST_FLAG_MIRROR_TO_REBAR;
        pc.norm_eps                = norm_eps;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }
    cmd_ts(cmd, ts_pool_, record_timestamps, *q_idx, *q_hc_post_end);

    // 11e. router_fp16_gemv_q4 (64 WGs)
    {
        const auto& p = pipelines_->router_fp16_gemv_q4();
        PcRouterFp16Gemv pc{};
        pc.x_addr               = scratch_.mixed_moe.bda;
        pc.w_router_addr        = moe.w_router_fp16_bda;
        pc.w_shared_gate_addr   = moe.w_shared_gate_fp16_bda;
        pc.logits_out_addr      = scratch_.router_logits.bda;
        pc.shared_gate_out_addr = scratch_.shared_gate_logit.bda;
        pc.active_m             = active_m;
        pc.num_experts          = kExpertsPerLayer;
        pc.hidden_dim           = kHiddenDim;
        pc.flags                = ROUTER_GEMV_FLAG_X_IS_FP32;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 64u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }
    cmd_ts(cmd, ts_pool_, record_timestamps, *q_idx, *q_rtr_gemv_end);

    // 11f. router_top8_ert_dispatch_q4 (SPEC_IS_MTP {0,1})
    {
        const auto& p = moe.is_mtp ? pipelines_->router_top8_ert_dispatch_mtp()
                                   : pipelines_->router_top8_ert_dispatch_main();
        PcRouterTop8ErtDispatch pc{};
        pc.logits_addr         = scratch_.router_logits.bda;
        pc.shared_gate_addr    = (moe.enable_shared_expert && moe.w_shared_gate_fp16_bda != 0)
                                     ? scratch_.shared_gate_logit.bda
                                     : 0ULL;
        pc.ert_addr            = scratch_.ert_mirror.bda;
        pc.routing_plan_addr   = scratch_.routing_plan.bda;
        pc.indirect_block_addr = scratch_.indirect_block.bda;
        pc.rebar_bda           = rebar_->bda();
        pc.layer_id            = layer_id;
        pc.active_m            = active_m;
        pc.token_seq           = token_seq;
        pc.next_req_seq        = next_req_seq;
        pc.resskip_enabled     = 0u;
        pc.resskip_thresh      = 0.0f;
        pc.flags               = (moe.norm_topk ? ROUTER_DISP_FLAG_NORM_TOPK : 0u) |
                                 (moe.enable_shared_expert ? ROUTER_DISP_FLAG_SHARED_EXPERT : 0u);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        cmd_compute_to_indirect_barrier(cmd);
    }
    cmd_ts(cmd, ts_pool_, record_timestamps, *q_idx, *q_rtr_disp_end);

    const uint32_t moe_flags = MOE_FLAG_X_IS_FP32 | (moe.swiglu_is_fp32 ? MOE_FLAG_SWIGLU_FP32 : 0u);

    // 12a. moe_nvfp4_gate_up_swiglu_q4 (Indirect cmds[0] @ offset 0)
    {
        const auto& p = pipelines_->moe_nvfp4_gate_up_swiglu_q4();
        PcMoeNvfp4GateUpSwiglu pc{};
        pc.x_addr            = scratch_.mixed_moe.bda;
        pc.routing_plan_addr = scratch_.routing_plan.bda;
        pc.expert_arena_base = moe.expert_arena_base_bda;
        pc.shared_slot_bda   = moe.shared_slot_bda;
        pc.swiglu_out_addr   = scratch_.swiglu_buf.bda;
        pc.active_m          = active_m;
        pc.slot_stride_bytes = moe.slot_stride_bytes;
        pc.flags             = moe_flags;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatchIndirect(cmd, scratch_buf_, scratch_.indirect_block.offset + 0ULL);
        cmd_compute_barrier(cmd);
    }
    cmd_ts(cmd, ts_pool_, record_timestamps, *q_idx, *q_moe_gu_end);

    // 12b. moe_nvfp4_down_proj_q4 (Indirect cmds[1] @ offset 16)
    {
        const auto& p = pipelines_->moe_nvfp4_down_proj_q4();
        PcMoeNvfp4DownProj pc{};
        pc.swiglu_in_addr     = scratch_.swiglu_buf.bda;
        pc.routing_plan_addr  = scratch_.routing_plan.bda;
        pc.expert_arena_base  = moe.expert_arena_base_bda;
        pc.shared_slot_bda    = moe.shared_slot_bda;
        pc.down_partials_addr = scratch_.down_partials.bda;
        pc.active_m           = active_m;
        pc.slot_stride_bytes  = moe.slot_stride_bytes;
        pc.flags              = moe_flags;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatchIndirect(cmd, scratch_buf_, scratch_.indirect_block.offset + sizeof(Q4IndirectDispatchCmd));
        cmd_compute_barrier(cmd);
    }
    cmd_ts(cmd, ts_pool_, record_timestamps, *q_idx, *q_moe_dn_end);

    // 12c. Finalize MoE merge (polls M_REBAR if num_cpu_misses > 0, merges GPU+CPU partials into X)
    if (finalize_moe_merge) {
        const auto& p = pipelines_->hc_pre_mix_rebar_merge();
        PcHcPreMixRebarMerge pc{};
        pc.x_addr                  = x_bda;
        pc.prev_down_partials_addr = scratch_.down_partials.bda;
        pc.prev_routing_plan_addr  = scratch_.routing_plan.bda;
        pc.prev_inj_addr           = scratch_.inj_mlp.bda;
        pc.rebar_bda               = rebar_->bda();
        pc.watchdog_timeout_ticks  = watchdog_timeout_ticks;
        pc.active_m                = active_m;
        pc.target_req_seq          = next_req_seq;
        pc.poll_backoff_ticks      = poll_backoff_ticks;
        pc.flags                   = HC_PRE_FLAG_MERGE_MOE | HC_PRE_FLAG_POLL_REBAR;
        pc.norm_eps                = norm_eps;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        cmd_compute_barrier(cmd);
    }
    cmd_ts(cmd, ts_pool_, record_timestamps, *q_idx, *q_moe_merge_end);
}

Q4Status LayerExecutor::execute_slice_a(const SliceARunParams& params,
                                        SliceARunResult* out_result,
                                        std::string* err) {
    if (!initialized_ || params.active_m < 1u || params.active_m > kRebarMaxM || params.x_bda == 0) {
        if (err) *err = "execute_slice_a: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    const auto wall_t0 = std::chrono::steady_clock::now();

    const uint32_t next_req_seq      = rebar_->read_gpu_req_seq() + 1u;
    const uint32_t engram_target_seq = params.enable_engram_l1 ? next_engram_seq_++ : 0u;
    const uint64_t wd_ticks          = params.watchdog_timeout_us * kRebarTicksPerUs;

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        if (err) *err = "vkBeginCommandBuffer failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    if (params.record_timestamps) {
        vkCmdResetQueryPool(cmd_, ts_pool_, 0u, kMaxTimestampQueries);
    }

    uint32_t q_idx = 0u;
    uint32_t q_start = UINT32_MAX;
    uint32_t q_eng_poll_end = UINT32_MAX, q_eng_kv_end = UINT32_MAX, q_eng_fuse_end = UINT32_MAX;
    uint32_t q_hc_pre_start = UINT32_MAX, q_hc_pre_end = UINT32_MAX;
    uint32_t q_inproj_end = UINT32_MAX, q_conv_end = UINT32_MAX, q_gdn_end = UINT32_MAX, q_oproj_end = UINT32_MAX;
    uint32_t q_hc_post_start = UINT32_MAX, q_hc_post_end = UINT32_MAX;
    uint32_t q_rtr_gemv_end = UINT32_MAX, q_rtr_disp_end = UINT32_MAX;
    uint32_t q_moe_gu_end = UINT32_MAX, q_moe_dn_end = UINT32_MAX, q_moe_merge_end = UINT32_MAX;

    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_start);

    // Optional Entry-L1 PLE / Engram (runs BEFORE Layer-1 attn HC & DeltaNet)
    if (params.enable_engram_l1) {
        // 5a. engram_l1_poll_wait (grid=(1,1,1), Wave-0 Lane-0 clockRealtimeEXT() watchdog)
        {
            const auto& p = pipelines_->engram_l1_poll_wait();
            PcEngramL1PollWait pc{};
            pc.cached_x = params.ple_x_cached_bda;
            pc.active_m = params.active_m;
            pc.rebar_bda              = rebar_->bda();
            pc.watchdog_timeout_ticks = wd_ticks;
            pc.target_engram_seq      = engram_target_seq;
            pc.poll_backoff_ticks     = params.poll_backoff_ticks;
            pc.layer_id               = params.layer_id;
            pc.flags                  = 0u;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, 1u, 1u, 1u);
            cmd_compute_barrier(cmd_);
        }
        cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_eng_poll_end);

        // 5b. dense_nvfp4_gemv: W_KV_eng [10240, 2048] reading m_rebar.engram_l1_rows[M][2048]
        {
            const auto& p = pipelines_->dense_nvfp4_gemv();
            PcDenseNvfp4Gemv pc{};
            pc.x_addr       = params.ple_x_cached_bda ? params.ple_x_cached_bda :
                              rebar_->bda() + offsetof(Q4RebarMailbox, engram_l1_rows);
            pc.w_nib_addr   = params.weights.engram_l1.w_kv_eng_nib_bda;
            pc.w_scl_addr   = params.weights.engram_l1.w_kv_eng_scl_bda;
            pc.y_addr       = scratch_.engram_kv_out.bda;
            pc.m_count      = params.active_m;
            pc.n_dim        = 10240u;
            pc.k_dim        = kHiddenDim;
            pc.tensor_scale = params.weights.engram_l1.w_kv_eng_tensor_scale;
            pc.act_mode     = DENSE_ACT_NONE;
            pc.flags        = DENSE_FLAG_X_IS_FP32;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, (pc.n_dim + 3u) / 4u, 1u, 1u);
            cmd_compute_barrier(cmd_);
        }
        cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_eng_kv_end);

        // 5c. engram_l1_gate_conv_fuse (grid=(1,1,1), 8,192 ch, conv_dilation=3, 288 KiB ping-pong)
        {
            const auto& p = pipelines_->engram_l1_gate_conv_fuse();
            PcEngramL1GateConvFuse pc{};
            pc.x_addr              = params.x_bda;
            pc.kv_eng_addr         = scratch_.engram_kv_out.bda;
            pc.norm_weights_addr   = params.weights.engram_l1.norm_weights_bda;
            pc.conv_w_addr         = params.weights.engram_l1.conv_w_bda;
            pc.conv_state_in_addr  = params.engram_conv_in_bda;
            pc.conv_state_out_addr = params.engram_conv_out_bda;
            pc.conv_replay_addr    = params.engram_conv_replay_bda;
            pc.active_m            = params.active_m;
            pc.conv_dilation       = params.weights.engram_l1.conv_dilation;
            pc.norm_eps            = params.norm_eps;
            pc.flags               = params.weights.engram_l1.norm_w_is_fp16 ? ENGRAM_FUSE_FLAG_NORM_W_FP16 : 0u;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, 1u, 1u, 1u);
            cmd_compute_barrier(cmd_);
        }
        cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_eng_fuse_end);
    }

    // 1. Pre-Attn HC (norm + inj + W_down + W_up + combine -> mixed_attn)
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_hc_pre_start);
    record_hc_pre(cmd_, params.weights.attn_hc, params.x_bda, params.active_m,
                  params.norm_eps, params.w_up_apply_sigmoid);
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_hc_pre_end);

    // 2. gdn_inproj_nvfp4
    {
        const auto& p = pipelines_->gdn_inproj_nvfp4();
        PcGdnInprojNvfp4 pc{};
        pc.x_addr         = scratch_.mixed_attn.bda;
        pc.w_nib_addr     = params.weights.inproj_nib_bda;
        pc.w_scl_addr     = params.weights.inproj_scl_bda;
        pc.out_addr       = scratch_.gdn_inproj_out.bda;
        pc.ba_w_fp16_addr = params.weights.separate_ba_f16 ? params.weights.ba_w_fp16_bda : 0ULL;
        pc.ba_out_addr    = params.weights.separate_ba_f16 ? scratch_.gdn_ba_out.bda : 0ULL;
        pc.active_m       = params.active_m;
        pc.n_dim          = params.weights.inproj_n_dim;
        pc.k_dim          = kHiddenDim;
        pc.tensor_scale   = params.weights.inproj_tensor_scale;
        pc.flags          = GDN_INPROJ_FLAG_X_IS_FP32 |
                            (params.weights.separate_ba_f16 ? GDN_INPROJ_FLAG_SEPARATE_BA_F16 : 0u);

        const uint32_t gx = (pc.n_dim + 3u) / 4u + (params.weights.separate_ba_f16 ? 16u : 0u);
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, gx, 1u, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_inproj_end);

    // Pack contiguous z_t [M, 4096] from gdn_inproj_out[m * inproj_n_dim + 8192]
    {
        VkBufferCopy regions[kRebarMaxM]{};
        for (uint32_t m = 0u; m < params.active_m; ++m) {
            regions[m].srcOffset = scratch_.gdn_inproj_out.offset +
                                   (static_cast<uint64_t>(m) * params.weights.inproj_n_dim + 8192ULL) * sizeof(float);
            regions[m].dstOffset = scratch_.gdn_z.offset +
                                   static_cast<uint64_t>(m) * 4096ULL * sizeof(float);
            regions[m].size      = 4096ULL * sizeof(float);
        }
        vkCmdCopyBuffer(cmd_, scratch_buf_, scratch_buf_, params.active_m, regions);
    }

    // 3. gdn_conv1d_silu_l2norm (WG=(128,1,1), grid=(64,1,1))
    {
        const auto& p = pipelines_->gdn_conv1d_silu_l2norm();
        PcGdnConv1dSiluL2norm pc{};
        pc.inproj_addr         = scratch_.gdn_inproj_out.bda;
        pc.ba_in_addr          = params.weights.separate_ba_f16 ? scratch_.gdn_ba_out.bda : 0ULL;
        pc.conv_w_addr         = params.weights.conv_w_bda;
        pc.conv_state_in_addr  = params.gdn_conv_in_bda;
        pc.conv_state_out_addr = params.gdn_conv_out_bda;
        pc.a_log_dt_bias_addr  = params.weights.a_log_dt_bias_bda;
        pc.q_out_addr          = scratch_.gdn_q.bda;
        pc.k_out_addr          = scratch_.gdn_k.bda;
        pc.v_out_addr          = scratch_.gdn_v.bda;
        pc.alpha_out_addr      = scratch_.gdn_alpha.bda;
        pc.beta_out_addr       = scratch_.gdn_beta.bda;
        pc.conv_replay_addr    = params.gdn_conv_replay_bda;
        pc.active_m            = params.active_m;
        pc.inproj_stride       = params.weights.inproj_n_dim;
        pc.l2_eps              = params.norm_eps;
        pc.flags               = GDN_CONV_FLAG_NONE;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 64u, 1u, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_conv_end);

    // 4. gated_deltanet_decode (WG=(32,32,1), grid=(1, 32, 1), plain RMSNorm + sigmoid(z_t))
    {
        const auto& p = pipelines_->gated_deltanet_decode();
        PcGatedDeltanetDecode pc{};
        pc.s_in_addr        = params.gdn_s_in_bda;
        pc.s_out_addr       = params.gdn_s_out_bda;
        pc.q_addr           = scratch_.gdn_q.bda;
        pc.k_addr           = scratch_.gdn_k.bda;
        pc.v_addr           = scratch_.gdn_v.bda;
        pc.alpha_addr       = scratch_.gdn_alpha.bda;
        pc.beta_addr        = scratch_.gdn_beta.bda;
        pc.o_out_addr       = scratch_.gdn_o_out.bda;
        pc.active_m         = params.active_m;
        pc.layer_stride_m   = params.active_m;
        pc.z_addr           = scratch_.gdn_z.bda;
        pc.norm_weight_addr = params.weights.gdn_norm_weight_bda;
        pc.norm_eps         = params.norm_eps;
        pc.flags            = (params.weights.gdn_norm_weight_bda != 0)
                                  ? GDN_DECODE_FLAG_APPLY_GATED_NORM
                                  : GDN_DECODE_FLAG_NONE;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 1u, kGdnVHeads, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_gdn_end);

    // 10. dense_nvfp4_gemv: O_proj [2048, 4096]
    {
        const auto& p = pipelines_->dense_nvfp4_gemv();
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = scratch_.gdn_o_out.bda;
        pc.w_nib_addr   = params.weights.o_proj_nib_bda;
        pc.w_scl_addr   = params.weights.o_proj_scl_bda;
        pc.y_addr       = scratch_.mixer_out.bda;
        pc.m_count      = params.active_m;
        pc.n_dim        = kHiddenDim;
        pc.k_dim        = kGdnVHeads * kGdnHeadDim; // 4096
        pc.tensor_scale = params.weights.o_proj_tensor_scale;
        pc.act_mode     = DENSE_ACT_NONE;
        pc.flags        = DENSE_FLAG_X_IS_FP32;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, (pc.n_dim + 3u) / 4u, 1u, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_oproj_end);

    // 11-12. Post-Mixer HC + Router + Hybrid MoE + Final Merge
    if (!params.skip_moe) {
        record_hc_post_and_moe(cmd_,
                               params.weights.mlp_hc,
                               params.weights.moe,
                               params.x_bda,
                               scratch_.mixer_out.bda,
                               params.layer_id,
                               params.active_m,
                               params.token_seq,
                               next_req_seq,
                               params.norm_eps,
                               params.w_up_apply_sigmoid,
                               params.finalize_moe_merge,
                               wd_ticks,
                               params.poll_backoff_ticks,
                               params.record_timestamps,
                               &q_idx,
                               &q_hc_post_start,
                               &q_hc_post_end,
                               &q_rtr_gemv_end,
                               &q_rtr_disp_end,
                               &q_moe_gu_end,
                               &q_moe_dn_end,
                               &q_moe_merge_end);
    }

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        if (err) *err = "vkEndCommandBuffer failed";
        return Q4Status::VK_COMMAND_FAILED;
    }

    io::EngramFetchStats engram_stats{};
    uint32_t reqs_serviced = 0u;
    uint32_t experts_eval  = 0u;
    const Q4Status st = submit_and_serve_rebar(cmd_,
                                               params.enable_engram_l1,
                                               &params,
                                               engram_target_seq,
                                               &engram_stats,
                                               &reqs_serviced,
                                               &experts_eval,
                                               err);

    const auto wall_t1 = std::chrono::steady_clock::now();

    if (out_result != nullptr) {
        *out_result = {};
        out_result->engram_stats              = engram_stats;
        out_result->cpu_moe_requests_serviced = reqs_serviced;
        out_result->cpu_moe_experts_evaluated = experts_eval;
        out_result->watchdog_tripped          = rebar_->read_watchdog_tripped();
        out_result->timings.wall_us           = std::chrono::duration<double, std::micro>(wall_t1 - wall_t0).count();

        if (is_ok(st) && params.record_timestamps && q_idx > 0u) {
            std::vector<uint64_t> ts;
            if (is_ok(read_timestamps(q_idx, &ts, err))) {
                auto dt = [&](uint32_t a, uint32_t b) -> double {
                    return (a < ts.size() && b < ts.size()) ? ticks_to_us(ts[a], ts[b]) : 0.0;
                };
                if (params.enable_engram_l1) {
                    out_result->timings.engram_poll_us = dt(q_start, q_eng_poll_end);
                    out_result->timings.engram_kv_us   = dt(q_eng_poll_end, q_eng_kv_end);
                    out_result->timings.engram_fuse_us = dt(q_eng_kv_end, q_eng_fuse_end);
                }
                out_result->timings.hc_pre_us     = dt(q_hc_pre_start, q_hc_pre_end);
                out_result->timings.gdn_inproj_us = dt(q_hc_pre_end, q_inproj_end);
                out_result->timings.gdn_conv_us   = dt(q_inproj_end, q_conv_end);
                out_result->timings.gdn_decode_us = dt(q_conv_end, q_gdn_end);
                out_result->timings.o_proj_us     = dt(q_gdn_end, q_oproj_end);
                if (!params.skip_moe) {
                    out_result->timings.hc_post_us         = dt(q_hc_post_start, q_hc_post_end);
                    out_result->timings.router_gemv_us     = dt(q_hc_post_end, q_rtr_gemv_end);
                    out_result->timings.router_dispatch_us = dt(q_rtr_gemv_end, q_rtr_disp_end);
                    out_result->timings.moe_gate_up_us     = dt(q_rtr_disp_end, q_moe_gu_end);
                    out_result->timings.moe_down_us        = dt(q_moe_gu_end, q_moe_dn_end);
                    out_result->timings.moe_merge_us       = dt(q_moe_dn_end, q_moe_merge_end);
                }
                out_result->timings.total_gpu_us = dt(q_start, q_idx - 1u);
            }
        }
    }

    return st;
}

Q4Status LayerExecutor::rollback_slice_a(const SliceARollbackParams& params,
                                         double* out_gpu_us,
                                         std::string* err) {
    if (!initialized_ || params.commit_count < 1u || params.commit_count > 3u) {
        if (err) *err = "rollback_slice_a: invalid commit_count (must be 1..3)";
        return Q4Status::INVALID_ARGUMENT;
    }

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    vkCmdResetQueryPool(cmd_, ts_pool_, 0u, 2u);
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 0u);

    // 1. GDN S_commit -> S_work replay (0-ULP)
    if (params.gdn_s_commit_bda != 0 && params.gdn_s_work_bda != 0) {
        const auto& p = pipelines_->gated_deltanet_rollback_commit();
        PcGatedDeltanetRollbackCommit pc{};
        pc.s_commit_addr   = params.gdn_s_commit_bda;
        pc.s_work_addr     = params.gdn_s_work_bda;
        pc.k_replay_addr   = (params.gdn_k_replay_bda != 0) ? params.gdn_k_replay_bda : scratch_.gdn_k.bda;
        pc.v_replay_addr   = (params.gdn_v_replay_bda != 0) ? params.gdn_v_replay_bda : scratch_.gdn_v.bda;
        pc.a_replay_addr   = (params.gdn_a_replay_bda != 0) ? params.gdn_a_replay_bda : scratch_.gdn_alpha.bda;
        pc.b_replay_addr   = (params.gdn_b_replay_bda != 0) ? params.gdn_b_replay_bda : scratch_.gdn_beta.bda;
        pc.commit_count    = params.commit_count;
        pc.replay_stride_m = params.replay_stride_m;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 32u, kGdnVHeads, params.num_gdn_layers);
    }

    // 2. GDN conv1d state replay (0-ULP)
    if (params.rollback_gdn_conv && params.gdn_conv_in_bda != 0 && params.gdn_conv_out_bda != 0 && params.gdn_conv_replay_bda != 0) {
        const auto& p = pipelines_->gdn_conv1d_silu_l2norm();
        PcGdnConv1dSiluL2norm pc{};
        pc.conv_w_addr         = params.gdn_conv_w_bda;
        pc.conv_state_in_addr  = params.gdn_conv_in_bda;
        pc.conv_state_out_addr = params.gdn_conv_out_bda;
        pc.conv_replay_addr    = params.gdn_conv_replay_bda;
        pc.active_m            = params.commit_count;
        pc.inproj_stride       = 8192u;
        pc.l2_eps              = 1e-6f;
        pc.flags               = GDN_CONV_FLAG_ROLLBACK_COMMIT_ONLY;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 64u, 1u, 1u);
    }

    // 3. Entry-L1 dilated PLE conv1d (288 KiB, conv_dilation=3) state replay (0-ULP)
    if (params.rollback_engram_conv && params.engram_conv_in_bda != 0 && params.engram_conv_out_bda != 0 && params.engram_conv_replay_bda != 0) {
        const auto& p = pipelines_->engram_l1_gate_conv_fuse();
        PcEngramL1GateConvFuse pc{};
        pc.conv_w_addr         = params.engram_conv_w_bda;
        pc.conv_state_in_addr  = params.engram_conv_in_bda;
        pc.conv_state_out_addr = params.engram_conv_out_bda;
        pc.conv_replay_addr    = params.engram_conv_replay_bda;
        pc.active_m            = params.commit_count;
        pc.conv_dilation       = params.engram_conv_dilation;
        pc.norm_eps            = 1e-6f;
        pc.flags               = ENGRAM_FUSE_FLAG_ROLLBACK_COMMIT_ONLY;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 1u, 1u, 1u);
    }

    cmd_compute_barrier(cmd_);
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 1u);

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    const Q4Status st = submit_and_serve_rebar(cmd_, false, nullptr, 0u, nullptr, nullptr, nullptr, err);
    if (is_ok(st) && out_gpu_us != nullptr) {
        std::vector<uint64_t> ts;
        if (is_ok(read_timestamps(2u, &ts, err))) {
            *out_gpu_us = ticks_to_us(ts[0], ts[1]);
        }
    }
    return st;
}

Q4Status LayerExecutor::execute_slice_b_decode(const SliceBDecodeParams& params,
                                               SliceBDecodeResult* out_result,
                                               std::string* err) {
    if (!initialized_ || params.active_m < 1u || params.active_m > kRebarMaxM || params.x_bda == 0) {
        if (err) *err = "execute_slice_b_decode: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    const auto wall_t0 = std::chrono::steady_clock::now();

    const uint32_t active_kv_tokens = params.pos_base + params.active_m;
    const uint32_t num_blocks       = (active_kv_tokens + kQsaBlockTokens - 1u) / kQsaBlockTokens;
    const uint32_t num_sel_blocks   = std::min(num_blocks, params.k_top);
    const uint32_t score_stride     = static_cast<uint32_t>(align_up_u64(num_blocks, 4ULL));
    const uint32_t num_splits       = std::clamp(params.num_splits, 1u, 64u);
    const uint32_t next_req_seq     = rebar_->read_gpu_req_seq() + 1u;
    const uint64_t wd_ticks         = params.watchdog_timeout_us * kRebarTicksPerUs;

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    if (params.record_timestamps) {
        vkCmdResetQueryPool(cmd_, ts_pool_, 0u, kMaxTimestampQueries);
    }

    uint32_t q_idx = 0u;
    uint32_t q_start = UINT32_MAX, q_hc_pre_end = UINT32_MAX;
    uint32_t q_qkv_end = UINT32_MAX, q_append_end = UINT32_MAX;
    uint32_t q_hist_end = UINT32_MAX, q_sel_end = UINT32_MAX;
    uint32_t q_attn_end = UINT32_MAX, q_red_end = UINT32_MAX, q_oproj_end = UINT32_MAX;
    uint32_t q_hc_post_start = UINT32_MAX, q_hc_post_end = UINT32_MAX;
    uint32_t q_rtr_gemv_end = UINT32_MAX, q_rtr_disp_end = UINT32_MAX;
    uint32_t q_moe_gu_end = UINT32_MAX, q_moe_dn_end = UINT32_MAX, q_moe_merge_end = UINT32_MAX;

    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_start);

    // 1. Pre-Attn HC
    record_hc_pre(cmd_, params.weights.attn_hc, params.x_bda, params.active_m,
                  params.norm_eps, params.w_up_apply_sigmoid);
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_hc_pre_end);

    // 6. qsa_qkv_idx_nvfp4 ([Q(4096), gate(4096), K(512), V(512), q_idx(512), k_idx(128)] = 9856)
    {
        const auto& p = pipelines_->qsa_qkv_idx_nvfp4();
        PcQsaQkvIdxNvfp4 pc{};
        pc.x_addr       = scratch_.mixed_attn.bda;
        pc.w_nib_addr   = params.weights.qkv_idx_nib_bda;
        pc.w_scl_addr   = params.weights.qkv_idx_scl_bda;
        pc.out_addr     = scratch_.qsa_qkv_idx_out.bda;
        pc.active_m     = params.active_m;
        pc.n_dim        = params.weights.qkv_idx_n_dim;
        pc.k_dim        = kHiddenDim;
        pc.tensor_scale = params.weights.qkv_idx_tensor_scale;
        pc.flags        = QSA_QKVIDX_FLAG_X_IS_FP32;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, (pc.n_dim + 3u) / 4u, 1u, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_qkv_end);

    // 7. qsa_rope_kv_nvfp4_append (grid=(21, 1, 1))
    {
        const auto& p = pipelines_->qsa_rope_kv_nvfp4_append();
        PcQsaRopeKvNvfp4Append pc{};
        pc.qkv_idx_in_addr      = scratch_.qsa_qkv_idx_out.bda;
        pc.norm_weights_addr    = params.weights.norm_weights_bda;
        pc.q_out_addr           = scratch_.qsa_q_out.bda;
        pc.q_idx_out_addr       = scratch_.qsa_q_idx_out.bda;
        pc.kv_page_bda_addr     = params.kv_page_bda_table_bda;
        pc.idx_page_bda_addr    = params.idx_page_bda_table_bda;
        pc.idx_tail_in_addr     = params.idx_tail_in_bda;
        pc.idx_tail_out_addr    = params.idx_tail_out_bda;
        pc.idx_tail_replay_addr = params.idx_tail_replay_bda;
        pc.active_m             = params.active_m;
        pc.pos_base             = params.pos_base;
        pc.rotary_dim           = params.rotary_dim;
        pc.rope_theta           = params.rope_theta;
        pc.norm_eps             = params.norm_eps;
        pc.qkv_idx_stride       = params.weights.qkv_idx_n_dim;
        pc.flags                = QSA_APPEND_FLAG_NONE;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 21u, 1u, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_append_end);

    // 8a. qsa_indexer_score_hist (grid=(128, M, 1))
    {
        const auto& p = pipelines_->qsa_indexer_score_hist();
        PcQsaIndexerScoreHist pc{};
        pc.idx_page_bda_addr = params.idx_page_bda_table_bda;
        pc.q_idx_addr        = scratch_.qsa_q_idx_out.bda;
        pc.w_idx_addr        = (params.w_idx_bda != 0) ? params.w_idx_bda : scratch_.qsa_w_idx.bda;
        pc.scores_u32_addr   = scratch_.qsa_scores_u32.bda;
        pc.hist_global_addr  = scratch_.qsa_hist_global.bda;
        pc.num_blocks        = num_blocks;
        pc.pos_base          = params.pos_base;
        pc.sink_blocks       = params.sink_blocks;
        pc.local_blocks      = params.local_blocks;
        pc.score_stride      = score_stride;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 128u, params.active_m, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_hist_end);

    // 8b. qsa_indexer_top512_select (grid=(1, M, 1))
    {
        const auto& p = pipelines_->qsa_indexer_top512_select();
        PcQsaIndexerTop512Select pc{};
        pc.scores_u32_addr  = scratch_.qsa_scores_u32.bda;
        pc.hist_global_addr = scratch_.qsa_hist_global.bda;
        pc.out_blk_ids_addr = scratch_.qsa_sel_blk.bda;
        pc.num_blocks       = num_blocks;
        pc.score_stride     = score_stride;
        pc.k_top            = params.k_top;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 1u, params.active_m, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_sel_end);

    // 9a. qsa_sparse_attn_nvfp4 (grid=(S, 2, M))
    {
        const auto& p = pipelines_->qsa_sparse_attn_nvfp4();
        PcQsaSparseAttnNvfp4 pc{};
        pc.q_addr           = scratch_.qsa_q_out.bda;
        pc.kv_page_bda_addr = params.kv_page_bda_table_bda;
        pc.sel_blk_addr     = scratch_.qsa_sel_blk.bda;
        pc.o_part_addr      = scratch_.qsa_o_part.bda;
        pc.ml_part_addr     = scratch_.qsa_ml_part.bda;
        pc.num_sel_blocks   = num_sel_blocks;
        pc.num_splits       = num_splits;
        pc.pos_base         = params.pos_base;
        pc.inv_sqrt_d       = params.inv_sqrt_d;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, num_splits, kQsaKvHeads, params.active_m);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_attn_end);

    // 9b. qsa_splitk_lse_reduce (grid=(16, M, 1), folds * sigmoid(gate) before O_proj)
    {
        const auto& p = pipelines_->qsa_splitk_lse_reduce();
        PcQsaSplitkLseReduce pc{};
        pc.o_part_addr = scratch_.qsa_o_part.bda;
        pc.ml_part_addr = scratch_.qsa_ml_part.bda;
        pc.o_out_addr  = scratch_.qsa_attn_out.bda;
        pc.num_splits  = num_splits;
        pc.gate_addr   = scratch_.qsa_qkv_idx_out.bda + 4096ULL * sizeof(float);
        pc.gate_stride = params.weights.qkv_idx_n_dim;
        pc.flags       = QSA_REDUCE_FLAG_APPLY_SIGMOID_GATE;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, kQsaQHeads, params.active_m, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_red_end);

    // 10. dense_nvfp4_gemv: O_proj [2048, 4096] (reads FP16 qsa_attn_out -> writes FP32 mixer_out)
    {
        const auto& p = pipelines_->dense_nvfp4_gemv();
        PcDenseNvfp4Gemv pc{};
        pc.x_addr       = scratch_.qsa_attn_out.bda;
        pc.w_nib_addr   = params.weights.o_proj_nib_bda;
        pc.w_scl_addr   = params.weights.o_proj_scl_bda;
        pc.y_addr       = scratch_.mixer_out.bda;
        pc.m_count      = params.active_m;
        pc.n_dim        = kHiddenDim;
        pc.k_dim        = kQsaQHeads * kQsaHeadDim; // 4096
        pc.tensor_scale = params.weights.o_proj_tensor_scale;
        pc.act_mode     = DENSE_ACT_NONE;
        pc.flags        = DENSE_FLAG_NONE; // x is FP16, y is FP32

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, (pc.n_dim + 3u) / 4u, 1u, 1u);
        cmd_compute_barrier(cmd_);
    }
    cmd_ts(cmd_, ts_pool_, params.record_timestamps, q_idx, q_oproj_end);

    // 11-12. Post-Mixer HC + Router + Hybrid MoE + Final Merge
    if (!params.skip_moe) {
        record_hc_post_and_moe(cmd_,
                               params.weights.mlp_hc,
                               params.weights.moe,
                               params.x_bda,
                               scratch_.mixer_out.bda,
                               params.layer_id,
                               params.active_m,
                               params.token_seq,
                               next_req_seq,
                               params.norm_eps,
                               params.w_up_apply_sigmoid,
                               params.finalize_moe_merge,
                               wd_ticks,
                               params.poll_backoff_ticks,
                               params.record_timestamps,
                               &q_idx,
                               &q_hc_post_start,
                               &q_hc_post_end,
                               &q_rtr_gemv_end,
                               &q_rtr_disp_end,
                               &q_moe_gu_end,
                               &q_moe_dn_end,
                               &q_moe_merge_end);
    }

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    uint32_t reqs_serviced = 0u;
    uint32_t experts_eval  = 0u;
    const Q4Status st = submit_and_serve_rebar(cmd_, false, nullptr, 0u, nullptr,
                                               &reqs_serviced, &experts_eval, err);

    const auto wall_t1 = std::chrono::steady_clock::now();

    if (out_result != nullptr) {
        *out_result = {};
        out_result->num_blocks                = num_blocks;
        out_result->num_sel_blocks            = num_sel_blocks;
        out_result->cpu_moe_requests_serviced = reqs_serviced;
        out_result->cpu_moe_experts_evaluated = experts_eval;
        out_result->watchdog_tripped          = rebar_->read_watchdog_tripped();
        out_result->timings.wall_us           = std::chrono::duration<double, std::micro>(wall_t1 - wall_t0).count();

        if (is_ok(st) && params.record_timestamps && q_idx > 0u) {
            std::vector<uint64_t> ts;
            if (is_ok(read_timestamps(q_idx, &ts, err))) {
                auto dt = [&](uint32_t a, uint32_t b) -> double {
                    return (a < ts.size() && b < ts.size()) ? ticks_to_us(ts[a], ts[b]) : 0.0;
                };
                out_result->timings.hc_pre_us          = dt(q_start, q_hc_pre_end);
                out_result->timings.qsa_qkv_us         = dt(q_hc_pre_end, q_qkv_end);
                out_result->timings.qsa_append_us      = dt(q_qkv_end, q_append_end);
                out_result->timings.qsa_idx_hist_us    = dt(q_append_end, q_hist_end);
                out_result->timings.qsa_idx_select_us  = dt(q_hist_end, q_sel_end);
                out_result->timings.qsa_sparse_attn_us = dt(q_sel_end, q_attn_end);
                out_result->timings.qsa_reduce_us      = dt(q_attn_end, q_red_end);
                out_result->timings.o_proj_us          = dt(q_red_end, q_oproj_end);
                if (!params.skip_moe) {
                    out_result->timings.hc_post_us         = dt(q_hc_post_start, q_hc_post_end);
                    out_result->timings.router_gemv_us     = dt(q_hc_post_end, q_rtr_gemv_end);
                    out_result->timings.router_dispatch_us = dt(q_rtr_gemv_end, q_rtr_disp_end);
                    out_result->timings.moe_gate_up_us     = dt(q_rtr_disp_end, q_moe_gu_end);
                    out_result->timings.moe_down_us        = dt(q_moe_gu_end, q_moe_dn_end);
                    out_result->timings.moe_merge_us       = dt(q_moe_dn_end, q_moe_merge_end);
                }
                out_result->timings.total_gpu_us = dt(q_start, q_idx - 1u);
            }
        }
    }

    return st;
}

Q4Status LayerExecutor::execute_slice_b_indexer_only(const SliceBIndexerOnlyParams& params,
                                                     double* out_hist_us,
                                                     double* out_select_us,
                                                     std::string* err) {
    if (!initialized_ || params.active_m < 1u || params.active_m > kRebarMaxM || params.num_blocks == 0u) {
        return Q4Status::INVALID_ARGUMENT;
    }

    const uint32_t score_stride = static_cast<uint32_t>(align_up_u64(params.num_blocks, 4ULL));
    const VkDeviceAddress scores_bda = (params.scores_u32_out_bda != 0)
                                           ? params.scores_u32_out_bda
                                           : scratch_.qsa_scores_u32.bda;
    const VkDeviceAddress blks_bda   = (params.out_blk_ids_bda != 0)
                                           ? params.out_blk_ids_bda
                                           : scratch_.qsa_sel_blk.bda;
    const VkDeviceAddress w_idx_bda  = (params.w_idx_bda != 0)
                                           ? params.w_idx_bda
                                           : scratch_.qsa_w_idx.bda;

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    vkCmdResetQueryPool(cmd_, ts_pool_, 0u, 3u);
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 0u);

    {
        const auto& p = pipelines_->qsa_indexer_score_hist();
        PcQsaIndexerScoreHist pc{};
        pc.idx_page_bda_addr = params.idx_page_bda_table_bda;
        pc.q_idx_addr        = params.q_idx_bda;
        pc.w_idx_addr        = w_idx_bda;
        pc.scores_u32_addr   = scores_bda;
        pc.hist_global_addr  = scratch_.qsa_hist_global.bda;
        pc.num_blocks        = params.num_blocks;
        pc.pos_base          = params.pos_base;
        pc.sink_blocks       = params.sink_blocks;
        pc.local_blocks      = params.local_blocks;
        pc.score_stride      = score_stride;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 128u, params.active_m, 1u);
        cmd_compute_barrier(cmd_);
    }
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 1u);

    {
        const auto& p = pipelines_->qsa_indexer_top512_select();
        PcQsaIndexerTop512Select pc{};
        pc.scores_u32_addr  = scores_bda;
        pc.hist_global_addr = scratch_.qsa_hist_global.bda;
        pc.out_blk_ids_addr = blks_bda;
        pc.num_blocks       = params.num_blocks;
        pc.score_stride     = score_stride;
        pc.k_top            = params.k_top;

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 1u, params.active_m, 1u);
        cmd_compute_barrier(cmd_);
    }
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 2u);

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    const Q4Status st = submit_and_serve_rebar(cmd_, false, nullptr, 0u, nullptr, nullptr, nullptr, err);
    if (is_ok(st) && (out_hist_us != nullptr || out_select_us != nullptr)) {
        std::vector<uint64_t> ts;
        if (is_ok(read_timestamps(3u, &ts, err))) {
            if (out_hist_us != nullptr)   *out_hist_us   = ticks_to_us(ts[0], ts[1]);
            if (out_select_us != nullptr) *out_select_us = ticks_to_us(ts[1], ts[2]);
        }
    }
    return st;
}

Q4Status LayerExecutor::rollback_slice_b_idx_tail(const SliceBRollbackParams& params,
                                                  double* out_gpu_us,
                                                  std::string* err) {
    if (!initialized_ || params.commit_count < 1u || params.commit_count > 3u ||
        params.num_qsa_layers == 0u || params.idx_tail_in_bda == nullptr ||
        params.idx_tail_out_bda == nullptr || params.idx_tail_replay_bda == nullptr) {
        if (err) *err = "rollback_slice_b_idx_tail: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    vkCmdResetQueryPool(cmd_, ts_pool_, 0u, 2u);
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 0u);

    const auto& p = pipelines_->qsa_rope_kv_nvfp4_append();
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);

    const uint32_t flags = QSA_APPEND_FLAG_ROLLBACK_TAIL_ONLY |
                           (params.rebuild_partial_block ? QSA_APPEND_FLAG_REBUILD_PARTIAL_BLK : 0u);

    for (uint32_t l = 0u; l < params.num_qsa_layers; ++l) {
        PcQsaRopeKvNvfp4Append pc{};
        pc.norm_weights_addr    = (params.norm_weights_bda != nullptr) ? params.norm_weights_bda[l] : 0ULL;
        pc.idx_page_bda_addr    = (params.idx_page_bda_table_bda != nullptr) ? params.idx_page_bda_table_bda[l] : 0ULL;
        pc.idx_tail_in_addr     = params.idx_tail_in_bda[l];
        pc.idx_tail_out_addr    = params.idx_tail_out_bda[l];
        pc.idx_tail_replay_addr = params.idx_tail_replay_bda[l];
        pc.active_m             = params.commit_count;
        pc.pos_base             = params.pos_base;
        pc.rotary_dim           = params.rotary_dim;
        pc.rope_theta           = params.rope_theta;
        pc.norm_eps             = params.norm_eps;
        pc.qkv_idx_stride       = 9856u;
        pc.flags                = flags;

        vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, 21u, 1u, 1u);
    }

    cmd_compute_barrier(cmd_);
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 1u);

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    const Q4Status st = submit_and_serve_rebar(cmd_, false, nullptr, 0u, nullptr, nullptr, nullptr, err);
    if (is_ok(st) && out_gpu_us != nullptr) {
        std::vector<uint64_t> ts;
        if (is_ok(read_timestamps(2u, &ts, err))) {
            *out_gpu_us = ticks_to_us(ts[0], ts[1]);
        }
    }
    return st;
}

Q4Status LayerExecutor::execute_slice_b_prefill_fa2(const SliceBPrefillParams& params,
                                                    SliceBPrefillResult* out_result,
                                                    std::string* err) {
    if (!initialized_ || fa2_dset_ == VK_NULL_HANDLE ||
        params.q_buf == VK_NULL_HANDLE || params.k_buf == VK_NULL_HANDLE ||
        params.v_buf == VK_NULL_HANDLE || params.o_buf == VK_NULL_HANDLE ||
        params.q_len == 0u || params.kv_len == 0u || params.timed_iters == 0u) {
        if (err) *err = "execute_slice_b_prefill_fa2: invalid arguments";
        return Q4Status::INVALID_ARGUMENT;
    }

    // Bind Set 0 b0..b3 (Q, K, V, O storage buffers)
    VkDescriptorBufferInfo dbis[4]{};
    dbis[0] = {params.q_buf, params.q_offset, params.q_range};
    dbis[1] = {params.k_buf, params.k_offset, params.k_range};
    dbis[2] = {params.v_buf, params.v_offset, params.v_range};
    dbis[3] = {params.o_buf, params.o_offset, params.o_range};

    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = fa2_dset_;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &dbis[i];
    }
    vkUpdateDescriptorSets(vk_->device(), 4u, writes, 0u, nullptr);

    const auto& p = params.use_nvfp4_kv ? pipelines_->prefill_fa2_hd256_nvfp4()
                                        : pipelines_->prefill_fa2_hd256_fp16();
    PcPrefillFa2Hd256 pc{};
    pc.kv_page_bda_addr = params.kv_page_bda_table_bda;
    pc.q_sub_offset     = params.q_sub_offset;
    pc.q_len            = params.q_len;
    pc.kv_len           = params.kv_len;
    pc.kv_q_offset      = params.kv_q_offset;
    pc.inv_sqrt_d       = params.inv_sqrt_d;

    const uint32_t gx = (params.q_len + 63u) / 64u;

    double avg_us = 0.0;
    const Q4Status st = benchmark_kernel_us(
        [&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0u, 1u, &fa2_dset_, 0u, nullptr);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd, gx, kQsaQHeads, 1u);
        },
        params.warmup_iters,
        params.timed_iters,
        &avg_us,
        err);

    if (is_ok(st) && out_result != nullptr) {
        out_result->avg_gpu_us = avg_us;
        // Exact causal FLOPs for 16 Q heads, HD=256: 2 * 2 (QK^T + PV) * HD * sum_{r=0..q_len-1} min(kv_len, kv_q_offset + r + 1)
        double valid_pairs = 0.0;
        for (uint32_t r = 0u; r < params.q_len; ++r) {
            const uint32_t causal_len = std::min(params.kv_len, params.kv_q_offset + r + 1u);
            valid_pairs += static_cast<double>(causal_len);
        }
        const double total_flops = 4.0 * static_cast<double>(kQsaQHeads) * static_cast<double>(kQsaHeadDim) * valid_pairs;
        out_result->achieved_tflops = (avg_us > 0.0) ? (total_flops / (avg_us * 1e6)) : 0.0;
    }
    return st;
}

Q4Status LayerExecutor::benchmark_kernel_us(const std::function<void(VkCommandBuffer)>& record_dispatch_fn,
                                            uint32_t warmup_iters,
                                            uint32_t timed_iters,
                                            double* out_avg_us,
                                            std::string* err) {
    if (!initialized_ || !record_dispatch_fn || timed_iters == 0u || out_avg_us == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }

    vkResetCommandBuffer(cmd_, 0u);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    vkCmdResetQueryPool(cmd_, ts_pool_, 0u, 2u);

    for (uint32_t i = 0u; i < warmup_iters; ++i) {
        record_dispatch_fn(cmd_);
        cmd_compute_barrier(cmd_);
    }

    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 0u);
    for (uint32_t i = 0u; i < timed_iters; ++i) {
        record_dispatch_fn(cmd_);
        cmd_compute_barrier(cmd_);
    }
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool_, 1u);

    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        return Q4Status::VK_COMMAND_FAILED;
    }

    const Q4Status st = submit_and_serve_rebar(cmd_, false, nullptr, 0u, nullptr, nullptr, nullptr, err);
    if (!is_ok(st)) return st;

    std::vector<uint64_t> ts;
    const Q4Status tst = read_timestamps(2u, &ts, err);
    if (!is_ok(tst)) return tst;

    *out_avg_us = ticks_to_us(ts[0], ts[1]) / static_cast<double>(timed_iters);
    return Q4Status::OK;
}

} // namespace qwen4::runtime
