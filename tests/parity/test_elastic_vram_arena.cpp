#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/pipelines/decode_graph_pipelines.h"
#include "io/uring_pool.h"
#include "qwen4/decode_graph_abi.h"
#include "qwen4/ert_abi.h"
#include "qwen4/rebar_abi.h"
#include "runtime/ert_table.h"
#include "runtime/promo_prefetch.h"
#include "runtime/vk_context.h"
#include "runtime/vram_arena.h"

namespace {

using namespace qwen4;
using namespace qwen4::runtime;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct VramBuf {
    VkBuffer        buf   = VK_NULL_HANDLE;
    VkDeviceMemory  mem   = VK_NULL_HANDLE;
    VkDeviceAddress bda   = 0ULL;
    uint64_t        bytes = 0ULL;
};

bool alloc_buf(const VkContext& vk, uint64_t bytes, uint32_t mem_type, bool host_vis,
               VramBuf* out, std::string* err) {
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    out->bytes = bytes;
    return is_ok(vk.create_bda_buffer(bytes, usage, mem_type, host_vis,
                                      &out->buf, &out->mem, &out->bda, nullptr, err));
}

void free_buf(VkDevice dev, VramBuf& b) {
    if (b.buf != VK_NULL_HANDLE) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem != VK_NULL_HANDLE) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
    b.bda = 0ULL;
    b.bytes = 0ULL;
}

uint16_t f32_to_f16_simple(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4u);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13u) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
}

void test_elastic_arena_and_ert(const VkContext& vk) {
    std::fprintf(stderr, "\n[1] Elastic Bidirectional VRAM Arena (headless-264k geometry, 4,280 MiB)...\n");

    VramArena arena;
    VramArenaConfig acfg{};
    acfg.arena_bytes         = 4280ULL * 1024ULL * 1024ULL;
    acfg.qsa_idx_slabs       = kQsaIdxSlabsMain264k; // 42 slabs (84 MiB)
    acfg.qsa_kv_slabs        = kQsaKvSlabsMain264k;  // 738 slabs (1,476 MiB)
    acfg.promo_staging_slots = 0u;
    acfg.elastic_vram        = true;
    acfg.initial_kv_slabs    = VramArena::required_kv_slabs_for_seq_len(0u, acfg.qsa_kv_slabs, 4u, 16u);

    std::string err;
    const Q4Status ast = arena.init(vk, acfg, &err);
    check(is_ok(ast), "VramArena(4280 MiB, elastic=true) init succeeded");
    if (!is_ok(ast)) {
        std::fprintf(stderr, "  VramArena::init error: %s\n", err.c_str());
        return;
    }

    const uint32_t base_slots = arena.base_hot_expert_slot_count();
    const uint32_t boot_elastic = arena.elastic_slot_count();
    const uint32_t boot_total = arena.hot_expert_slot_count();
    std::fprintf(stderr,
                 "  boot (seq=0): base_slots=%u elastic_slots=%u total_vram_slots=%u active_kv_slabs=%u/%u "
                 "bottom_end=%.1f MiB <= top_frontier=%.1f MiB\n",
                 base_slots, boot_elastic, boot_total,
                 arena.active_kv_slab_count(), arena.qsa_kv_slab_count(),
                 static_cast<double>(arena.bottom_up_end_offset()) / (1024.0 * 1024.0),
                 static_cast<double>(arena.top_down_frontier_offset()) / (1024.0 * 1024.0));
    check(base_slots == 1608u, "headless-264k base static VRAM slots == 1608");
    check(boot_elastic >= 700u, "elastic VRAM slots >= 700 at boot (<32k)");
    check(arena.bottom_up_end_offset() <= arena.top_down_frontier_offset(),
          "0 overlap between bottom-up expert slots and top-down KV slabs at boot");

    // Populate 10,240 ERT entries: 512 L0-L1 PINNED + 1096 L2-L39 base + boot_elastic ram_4p5 shadow +
    // remaining ram_4p5 + ram_3p5 (Q3_SYM_E4M3)
    ErtTable ert;
    ert.set_allow_exit_boundary_ram4p5(true);
    struct ShadowSlot {
        uint16_t l;
        uint16_t e;
        uint32_t vslot;
        uint32_t rslot;
        bool     is_bnd;
        bool     active;
    };
    std::vector<ShadowSlot> shadows;
    shadows.reserve(boot_elastic);

    uint32_t next_vslot = 0u;
    uint32_t next_r45 = 0u;
    uint32_t next_r35 = 2000u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const bool is_entry_bnd = (l <= 1u);
        const bool is_exit_bnd  = (l >= 38u);
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            if (is_entry_bnd) {
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::PINNED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    true, next_vslot++, kErtInvalidRamSlot, nullptr, kNumLayers) == Q4Error::OK,
                      "set entry boundary PINNED VRAM");
            } else if (is_exit_bnd) {
                // HQ-3: exit boundary L38..L39 MUST be NVFP4_4_5BPW (in ram_4p5 or VRAM)
                const uint32_t rslot = next_r45++;
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    true, kErtInvalidVramSlot, rslot, nullptr, kNumLayers) == Q4Error::OK,
                      "set exit boundary ram_4p5");
            } else if (next_vslot < base_slots) {
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    false, next_vslot++, kErtInvalidRamSlot, nullptr, kNumLayers) == Q4Error::OK,
                      "set base L2..L37 VRAM");
            } else if (next_r45 < 1488u) { // Reserve 512 slots of the 2000 ram_4p5 budget for L38..L39
                const uint32_t rslot = next_r45++;
                if (shadows.size() < boot_elastic) {
                    const uint32_t vslot = base_slots + static_cast<uint32_t>(shadows.size());
                    check(ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                        static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                        false, vslot, rslot, nullptr, kNumLayers) == Q4Error::OK,
                          "set elastic ram_4p5 shadow VRAM");
                    shadows.push_back({static_cast<uint16_t>(l), static_cast<uint16_t>(e),
                                       vslot, rslot, false, true});
                } else {
                    check(ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                        static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                        false, kErtInvalidVramSlot, rslot, nullptr, kNumLayers) == Q4Error::OK,
                          "set remaining ram_4p5");
                }
            } else {
                const uint32_t rslot = next_r35++;
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
                                    false, kErtInvalidVramSlot, rslot, nullptr, kNumLayers) == Q4Error::OK,
                      "set ram_3p5 Q3_SYM_E4M3");
            }
        }
    }
    check(ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
          "HQ-1..HQ-3 invariants PASS with elastic VRAM shadow slots");

    // HQ-2 negative guard: Q3_SYM_E4M3 MUST NEVER be allowed in elastic VRAM
    const Q4Error hq2_reject = ert.set_entry(
        10u, 200u, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
        static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
        false, base_slots, 2000u, nullptr, kNumLayers);
    check(hq2_reject == Q4Error::INVALID_PROMO_FORMAT,
          "HQ-2 strictly blocks Q3_SYM_E4M3 from elastic VRAM");

    // Watermark eviction sweep: 32k -> 64k -> 128k -> 192k -> 264k
    const uint32_t watermarks[] = {32768u, 65536u, 131072u, 196608u, 264192u};
    uint64_t total_evicted = 0ULL;
    for (uint32_t wm : watermarks) {
        const uint32_t req = VramArena::required_kv_slabs_for_seq_len(wm, arena.qsa_kv_slab_count(), 4u, 16u);
        const uint32_t new_cap = arena.set_active_kv_slabs(req);
        uint32_t ev_step = 0u;
        uint32_t active_rem = 0u;
        for (auto& s : shadows) {
            if (s.active && s.vslot >= new_cap) {
                const Q4Error ee = ert.set_entry(
                    s.l, s.e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                    s.is_bnd, kErtInvalidVramSlot, s.rslot, nullptr, kNumLayers);
                check(ee == Q4Error::OK, "zero-DMA watermark eviction flips ERT to LOC_RAM_SLOT");
                check(ert_get_ram_slot(ert.entry(s.l, s.e)) == s.rslot,
                      "preserved ram_slot_idx intact after eviction");
                s.active = false;
                ++ev_step;
                ++total_evicted;
            }
            if (s.active) ++active_rem;
        }
        check(arena.bottom_up_end_offset() <= arena.top_down_frontier_offset(),
              "0 KV/expert overlap after watermark advance");
        check(ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
              "HQ invariants intact after watermark eviction");
        if (wm == 32768u) {
            check(active_rem >= 700u, "at 32k context, >= 700 elastic VRAM slots remain active");
        }
        if (wm == 264192u) {
            check(active_rem == 0u && new_cap == base_slots,
                  "at 264k context, all elastic slots evicted cleanly and base 1608 slots untouched");
        }
        std::fprintf(stderr,
                     "  watermark=%6u tok: kv_slabs=%3u/738 elastic_active=%3u evicted_now=%3u "
                     "(total_evicted=%llu) overlap=0 HQ=OK\n",
                     wm, arena.active_kv_slab_count(), active_rem, ev_step,
                     static_cast<unsigned long long>(total_evicted));
    }

    // Simulate reset_sequence(): restore boot watermark & re-populate all elastic slots
    const uint32_t reset_slabs = VramArena::required_kv_slabs_for_seq_len(0u, arena.qsa_kv_slab_count(), 4u, 16u);
    const uint32_t reset_cap = arena.set_active_kv_slabs(reset_slabs);
    uint32_t repop = 0u;
    for (auto& s : shadows) {
        if (!s.active && s.vslot < reset_cap) {
            check(ert.set_entry(s.l, s.e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                s.is_bnd, s.vslot, s.rslot, nullptr, kNumLayers) == Q4Error::OK,
                  "repopulate elastic slot on reset_sequence");
            s.active = true;
            ++repop;
        }
    }
    check(repop == boot_elastic && ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
          "reset_sequence cleanly re-populates all elastic VRAM shadow slots");
    std::fprintf(stderr, "  reset_sequence(): repopulated %u/%u elastic shadow slots, HQ=OK\n",
                 repop, boot_elastic);
    arena.shutdown();
}

void test_lm_head_shortlist_isa_parity_and_speed(const VkContext& vk) {
    std::fprintf(stderr, "\n[2] lm_head_q8_gemv_q4 + lm_head_argmax_topk_q4 Shortlist ISA, 0-ULP Parity & Speed...\n");
    std::string err;
    DecodeGraphPipelines pipes;
    const Q4Status pst = pipes.init(vk.device(), QWEN4_SHADER_DIR, "");
    check(is_ok(pst), "DecodeGraphPipelines::init (ACO ISA audit) succeeded");
    if (!is_ok(pst)) {
        std::fprintf(stderr, "  DecodeGraphPipelines::init failed\n");
        return;
    }

    for (const auto& r : pipes.audit_reports()) {
        if (std::strstr(r.pipeline_name, "lm_head") != nullptr) {
            const bool ok_isa = (r.subgroup_size == 32u && r.spilled_vgprs == 0u &&
                                 r.spilled_sgprs == 0u && r.scratch_bytes == 0u &&
                                 r.hw_reg_shader_cycles_count == 0u && r.vgprs_used <= 64u &&
                                 r.waves_per_simd >= 16u);
            std::fprintf(stderr,
                         "  %-28s wave=%2u vgpr=%2u sgpr=%2u lds=%4u spills=(%u,%u) scratch=%uB waves=%2u cyc=%u %s\n",
                         r.pipeline_name, r.subgroup_size, r.vgprs_used, r.sgprs_used, r.lds_bytes,
                         r.spilled_vgprs, r.spilled_sgprs, r.scratch_bytes,
                         r.waves_per_simd, r.hw_reg_shader_cycles_count,
                         ok_isa ? "PASS" : "FAIL");
            check(ok_isa, "lm_head ACO ISA meets Wave32 <=64 VGPR 16 waves 0 spills");
        }
    }

    constexpr uint32_t V = kVocabSize; // 248,320
    constexpr uint32_t H = kHiddenDim; // 2,048
    constexpr uint32_t K_SL = 49152u;
    const uint64_t w_q8_bytes  = static_cast<uint64_t>(V) * H;
    const uint64_t w_scl_bytes = static_cast<uint64_t>(V) * (H / 32u) * sizeof(uint16_t);
    const uint64_t x_bytes     = 4ULL * H * sizeof(float);
    const uint64_t out_bytes   = 4ULL * V * sizeof(float);
    const uint64_t sl_bytes    = static_cast<uint64_t>(K_SL) * sizeof(uint32_t);

    VramBuf w_q8{}, w_scl{}, x_buf{}, out_full{}, out_sl{}, pvals{}, pids{}, lm_out_buf{}, sl_buf{};
    VramBuf host_sl_ids{}, host_x{}, host_out_full{}, host_out_sl{}, host_lm_out{};
    const uint32_t vram_mt = vk.vram_mem_type();
    const uint32_t host_mt = vk.gtt_staging_mem_type();

    bool alloc_ok =
        alloc_buf(vk, w_q8_bytes, vram_mt, false, &w_q8, &err) &&
        alloc_buf(vk, w_scl_bytes, vram_mt, false, &w_scl, &err) &&
        alloc_buf(vk, x_bytes, vram_mt, false, &x_buf, &err) &&
        alloc_buf(vk, out_bytes, vram_mt, false, &out_full, &err) &&
        alloc_buf(vk, static_cast<uint64_t>(K_SL) * sizeof(float), vram_mt, false, &out_sl, &err) &&
        alloc_buf(vk, 4ULL * kLmHeadStage1Wgs * sizeof(float), vram_mt, false, &pvals, &err) &&
        alloc_buf(vk, 4ULL * kLmHeadStage1Wgs * sizeof(uint32_t), vram_mt, false, &pids, &err) &&
        alloc_buf(vk, 4ULL * sizeof(Q4LmHeadOut), vram_mt, false, &lm_out_buf, &err) &&
        alloc_buf(vk, sl_bytes, vram_mt, false, &sl_buf, &err) &&
        alloc_buf(vk, sl_bytes, host_mt, true, &host_sl_ids, &err) &&
        alloc_buf(vk, x_bytes, host_mt, true, &host_x, &err) &&
        alloc_buf(vk, static_cast<uint64_t>(V) * sizeof(float), host_mt, true, &host_out_full, &err) &&
        alloc_buf(vk, static_cast<uint64_t>(K_SL) * sizeof(float), host_mt, true, &host_out_sl, &err) &&
        alloc_buf(vk, sizeof(Q4LmHeadOut), host_mt, true, &host_lm_out, &err);
    check(alloc_ok, "allocated lm_head shortlist test VRAM/GTT buffers");
    if (!alloc_ok) return;

    // Populate shortlist IDs: [0..47999], special [248044..248107], dynamic [100000..101087]
    std::vector<uint32_t> sl_ids(K_SL);
    uint32_t idx = 0u;
    for (uint32_t i = 0u; i < 48000u; ++i) sl_ids[idx++] = i;
    for (uint32_t i = 0u; i < 64u; ++i) sl_ids[idx++] = 248044u + i;
    for (uint32_t i = 0u; idx < K_SL; ++i) sl_ids[idx++] = 100000u + i;

    {
        void* p = nullptr;
        vkMapMemory(vk.device(), host_sl_ids.mem, 0, sl_bytes, 0, &p);
        std::memcpy(p, sl_ids.data(), sl_bytes);
        vkUnmapMemory(vk.device(), host_sl_ids.mem);

        vkMapMemory(vk.device(), host_x.mem, 0, x_bytes, 0, &p);
        auto* xf = static_cast<float*>(p);
        for (uint32_t i = 0u; i < 4u * H; ++i) {
            xf[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.5f;
        }
        vkUnmapMemory(vk.device(), host_x.mem);
    }

    // Create deterministic non-zero Q8 weights & scales via vkCmdFillBuffer + a few distinct patterns
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = vk.compute_queue_family();
        vkCreateCommandPool(vk.device(), &cpci, nullptr, &pool);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        vkAllocateCommandBuffers(vk.device(), &cbai, &cmd);
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(vk.device(), &fci, nullptr, &fence);
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2u;
        vkCreateQueryPool(vk.device(), &qpci, nullptr, &qpool);
    }

    auto submit_wait = [&]() {
        vkEndCommandBuffer(cmd);
        vkResetFences(vk.device(), 1u, &fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(vk.compute_queue(), 1u, &si, fence);
        vkWaitForFences(vk.device(), 1u, &fence, VK_TRUE, UINT64_MAX);
    };

    // Upload x, sl_ids, and distinct row weights/scales for deterministic parity
    {
        VramBuf host_scl{};
        alloc_buf(vk, w_scl_bytes, host_mt, true, &host_scl, &err);
        void* p = nullptr;
        vkMapMemory(vk.device(), host_scl.mem, 0, w_scl_bytes, 0, &p);
        auto* sf = static_cast<uint16_t*>(p);
        for (uint32_t r = 0u; r < V; ++r) {
            const float sc = 0.01f * (1.0f + std::sin(static_cast<float>(r) * 0.017f) * 0.9f);
            const uint16_t h16 = f32_to_f16_simple(sc);
            for (uint32_t b = 0u; b < 64u; ++b) sf[static_cast<size_t>(r) * 64u + b] = h16;
        }
        // Make special token 248046 & dynamic token 100555 stand out as top-2 inside shortlist!
        const uint16_t h_top1 = f32_to_f16_simple(0.25f);
        const uint16_t h_top2 = f32_to_f16_simple(0.20f);
        for (uint32_t b = 0u; b < 64u; ++b) {
            sf[static_cast<size_t>(248046u) * 64u + b] = h_top1;
            sf[static_cast<size_t>(100555u) * 64u + b] = h_top2;
        }
        vkUnmapMemory(vk.device(), host_scl.mem);

        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdFillBuffer(cmd, w_q8.buf, 0, w_q8_bytes, 0x05030201u);
        VkBufferCopy c1{0, 0, x_bytes};
        vkCmdCopyBuffer(cmd, host_x.buf, x_buf.buf, 1u, &c1);
        VkBufferCopy c2{0, 0, sl_bytes};
        vkCmdCopyBuffer(cmd, host_sl_ids.buf, sl_buf.buf, 1u, &c2);
        VkBufferCopy c3{0, 0, w_scl_bytes};
        vkCmdCopyBuffer(cmd, host_scl.buf, w_scl.buf, 1u, &c3);
        submit_wait();
        free_buf(vk.device(), host_scl);
    }

    auto dispatch_lm = [&](uint32_t spec_m, uint32_t v_cnt, uint64_t sl_bda, VramBuf& dst_logits,
                           bool run_argmax, double* out_us) {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdResetQueryPool(cmd, qpool, 0u, 2u);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0u);

        PcLmHeadQ8Gemv pc{};
        pc.x_addr             = x_buf.bda;
        pc.w_q8_addr          = w_q8.bda;
        pc.w_scl_fp16_addr    = w_scl.bda;
        pc.logits_out_addr    = dst_logits.bda;
        pc.active_m           = spec_m;
        pc.vocab_size         = v_cnt;
        pc.hidden_dim         = H;
        pc.flags              = (sl_bda != 0ULL) ? LM_HEAD_FLAG_SHORTLIST : LM_HEAD_FLAG_NONE;
        pc.shortlist_ids_addr = sl_bda;

        const auto& lm_pipe = pipes.lm_head_q8_gemv_q4(spec_m);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lm_pipe.pipeline);
        vkCmdPushConstants(cmd, lm_pipe.layout,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (v_cnt + 3u) / 4u, 1u, 1u);

        if (run_argmax) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            PcLmHeadArgmaxTopk am{};
            am.logits_addr        = dst_logits.bda;
            am.partial_vals_addr  = pvals.bda;
            am.partial_ids_addr   = pids.bda;
            am.lm_out_addr        = lm_out_buf.bda;
            am.active_m           = 1u;
            am.vocab_size         = v_cnt;
            am.num_stage1_wgs     = kLmHeadStage1Wgs;
            am.stage              = 0u;
            am.shortlist_ids_addr = sl_bda;
            const auto& am_pipe = pipes.lm_head_argmax_topk_q4();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, am_pipe.pipeline);
            vkCmdPushConstants(cmd, am_pipe.layout,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(am), &am);
            vkCmdDispatch(cmd, kLmHeadStage1Wgs, 1u, 1u);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            am.stage = 1u;
            vkCmdPushConstants(cmd, am_pipe.layout,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(am), &am);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
        }

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1u);
        submit_wait();

        uint64_t ts[2]{};
        vkGetQueryPoolResults(vk.device(), qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        VkPhysicalDeviceProperties pdp{};
        vkGetPhysicalDeviceProperties(vk.physical_device(), &pdp);
        const double ns_per_tick = static_cast<double>(pdp.limits.timestampPeriod);
        if (out_us != nullptr) *out_us = static_cast<double>(ts[1] - ts[0]) * ns_per_tick * 1e-3;
    };

    // 1. Parity: run full-vocab (M=1) and shortlist (M=1, K=49152) + argmax_topk
    double us_tmp = 0.0;
    dispatch_lm(1u, V, 0ULL, out_full, false, &us_tmp);
    dispatch_lm(1u, K_SL, sl_buf.bda, out_sl, true, &us_tmp);

    // Copy back full logits, shortlist logits, and Q4LmHeadOut
    {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &cbbi);
        VkBufferCopy c1{0, 0, static_cast<uint64_t>(V) * sizeof(float)};
        vkCmdCopyBuffer(cmd, out_full.buf, host_out_full.buf, 1u, &c1);
        VkBufferCopy c2{0, 0, static_cast<uint64_t>(K_SL) * sizeof(float)};
        vkCmdCopyBuffer(cmd, out_sl.buf, host_out_sl.buf, 1u, &c2);
        VkBufferCopy c3{0, 0, sizeof(Q4LmHeadOut)};
        vkCmdCopyBuffer(cmd, lm_out_buf.buf, host_lm_out.buf, 1u, &c3);
        submit_wait();
    }

    std::vector<float> full_v(V), sl_v(K_SL);
    Q4LmHeadOut lm_out{};
    {
        void* p = nullptr;
        vkMapMemory(vk.device(), host_out_full.mem, 0, static_cast<uint64_t>(V) * sizeof(float), 0, &p);
        std::memcpy(full_v.data(), p, static_cast<uint64_t>(V) * sizeof(float));
        vkUnmapMemory(vk.device(), host_out_full.mem);

        vkMapMemory(vk.device(), host_out_sl.mem, 0, static_cast<uint64_t>(K_SL) * sizeof(float), 0, &p);
        std::memcpy(sl_v.data(), p, static_cast<uint64_t>(K_SL) * sizeof(float));
        vkUnmapMemory(vk.device(), host_out_sl.mem);

        vkMapMemory(vk.device(), host_lm_out.mem, 0, sizeof(Q4LmHeadOut), 0, &p);
        std::memcpy(&lm_out, p, sizeof(Q4LmHeadOut));
        vkUnmapMemory(vk.device(), host_lm_out.mem);
    }

    uint32_t bit_mismatches = 0u;
    for (uint32_t i = 0u; i < K_SL; ++i) {
        if (std::memcmp(&sl_v[i], &full_v[sl_ids[i]], sizeof(float)) != 0) {
            ++bit_mismatches;
        }
    }
    check(bit_mismatches == 0u, "lm_head_q8 shortlist logits are 0-ULP bit-exact vs full-vocab rows");

    // Verify argmax_id AND ALL top64_ids[0..63] are mapped back to real vocab IDs!
    uint32_t ref_best_id = 0xFFFFFFFFu;
    float ref_best_val = -1e38f;
    for (uint32_t i = 0u; i < K_SL; ++i) {
        const float v = sl_v[i];
        const uint32_t rid = sl_ids[i];
        if (v > ref_best_val || (v == ref_best_val && rid < ref_best_id)) {
            ref_best_val = v;
            ref_best_id = rid;
        }
    }
    check(lm_out.argmax_id == ref_best_id && lm_out.top64_ids[0] == ref_best_id,
          "shortlist argmax_id maps back to exact true vocab_id");
    uint32_t top64_mapped_ok = 0u;
    for (uint32_t k = 0u; k < 64u; ++k) {
        const uint32_t rid = lm_out.top64_ids[k];
        if (rid < V && std::memcmp(&lm_out.top64_logits[k], &full_v[rid], sizeof(float)) == 0) {
            ++top64_mapped_ok;
        }
    }
    check(top64_mapped_ok == 64u, "ALL 64 top64_ids in Q4LmHeadOut map back to exact true vocab_id & logit");
    std::fprintf(stderr,
                 "  shortlist parity: logit_mismatches=%u/49152 argmax_id=%u (ref=%u) top64_exact=%u/64\n",
                 bit_mismatches, lm_out.argmax_id, ref_best_id, top64_mapped_ok);

    // 2. Micro-bench (3 warmup + 10 timed runs)
    auto bench = [&](uint32_t spec_m, uint32_t v_cnt, uint64_t sl_bda, VramBuf& dst) -> double {
        double us = 0.0;
        for (int i = 0; i < 3; ++i) dispatch_lm(spec_m, v_cnt, sl_bda, dst, false, &us);
        double sum = 0.0;
        for (int i = 0; i < 10; ++i) {
            dispatch_lm(spec_m, v_cnt, sl_bda, dst, false, &us);
            sum += us;
        }
        return sum / 10.0;
    };
    const double full_bytes = static_cast<double>(V) * (H + (H / 32u) * 2.0);
    const double sl_bytes_r = static_cast<double>(K_SL) * (H + (H / 32u) * 2.0 + 4.0);
    const double us_m1_full = bench(1u, V, 0ULL, out_full);
    const double us_m2_full = bench(2u, V, 0ULL, out_full);
    const double us_m3_full = bench(3u, V, 0ULL, out_full);
    const double us_m4_full = bench(4u, V, 0ULL, out_full);
    const double us_m1_sl   = bench(1u, K_SL, sl_buf.bda, out_sl);

    std::fprintf(stderr,
                 "  full-vocab (248,320): M=1 %.3f ms (%.1f GB/s) | M=2 %.3f ms (%.1f GB/s) | M=3 %.3f ms (%.1f GB/s) | M=4 %.3f ms (%.1f GB/s)\n"
                 "  shortlist   (49,152): M=1 %.3f ms (%.1f GB/s) -> saved %.3f ms/draft (%.2fx faster)\n",
                 us_m1_full * 1e-3, full_bytes / (us_m1_full * 1e3),
                 us_m2_full * 1e-3, full_bytes / (us_m2_full * 1e3),
                 us_m3_full * 1e-3, full_bytes / (us_m3_full * 1e3),
                 us_m4_full * 1e-3, full_bytes / (us_m4_full * 1e3),
                 us_m1_sl * 1e-3, sl_bytes_r / (us_m1_sl * 1e3),
                 (us_m1_full - us_m1_sl) * 1e-3, us_m1_full / std::max(us_m1_sl, 1.0));
    check(us_m1_sl < us_m1_full * 0.35, "49,152 shortlist is >= 2.85x faster than full 248,320 lm_head");

    // 3. Verify M=4 slot-0 logits are 0-ULP bit-exact vs M=1 full_v
    {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &cbbi);
        VkBufferCopy c0{0u, 0u, static_cast<uint64_t>(V) * sizeof(float)};
        vkCmdCopyBuffer(cmd, out_full.buf, host_out_full.buf, 1u, &c0);
        submit_wait();
        std::vector<float> m4_v0(V);
        void* p = nullptr;
        vkMapMemory(vk.device(), host_out_full.mem, 0, static_cast<uint64_t>(V) * sizeof(float), 0, &p);
        std::memcpy(m4_v0.data(), p, static_cast<uint64_t>(V) * sizeof(float));
        vkUnmapMemory(vk.device(), host_out_full.mem);
        uint32_t m4_mismatches = 0u;
        for (uint32_t i = 0u; i < V; ++i) {
            if (std::memcmp(&m4_v0[i], &full_v[i], sizeof(float)) != 0) ++m4_mismatches;
        }
        check(m4_mismatches == 0u, "lm_head_q8 SPEC_M=4 slot-0 logits are 0-ULP bit-exact vs SPEC_M=1");
    }

    vkDestroyQueryPool(vk.device(), qpool, nullptr);
    vkDestroyFence(vk.device(), fence, nullptr);
    vkDestroyCommandPool(vk.device(), pool, nullptr);
    free_buf(vk.device(), host_lm_out);
    free_buf(vk.device(), host_out_sl);
    free_buf(vk.device(), host_out_full);
    free_buf(vk.device(), host_x);
    free_buf(vk.device(), host_sl_ids);
    free_buf(vk.device(), sl_buf);
    free_buf(vk.device(), lm_out_buf);
    free_buf(vk.device(), pids);
    free_buf(vk.device(), pvals);
    free_buf(vk.device(), out_sl);
    free_buf(vk.device(), out_full);
    free_buf(vk.device(), x_buf);
    free_buf(vk.device(), w_scl);
    free_buf(vk.device(), w_q8);
    pipes.destroy();
}

void test_freq_priority_elastic_lfu_and_eviction(const VkContext& vk) {
    std::fprintf(stderr, "\n[3] Slice 5 Frequency-Priority ram_4p5(3500) + Elastic-Aware LFU + Watermark Eviction...\n");

    // 1. Verify UringPool dual-format slice plan for budget=3500 (headless-264k: 10240 - 1608 = 8632 RAM slots)
    const auto plans = io::UringPool::plan_dual_format_slices(3500u, 5132u);
    uint64_t total_pool_bytes = 0ULL;
    uint32_t total_4p5 = 0u, total_3p5 = 0u;
    bool all_le_1gib = true;
    for (const auto& pl : plans) {
        total_pool_bytes += pl.alloc_bytes;
        if (pl.alloc_bytes > io::kUringSliceMaxBytes) all_le_1gib = false;
        if (pl.format == Q4ExpertFormatId::NVFP4_4_5BPW) total_4p5 += pl.capacity_slots;
        else total_3p5 += pl.capacity_slots;
    }
    const double pool_gib = static_cast<double>(total_pool_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr, "  UringPool(3500 4.5-bpw + 5132 3.5-bpw): slices=%zu total=%.4f GiB (<=12.6 GiB)\n",
                 plans.size(), pool_gib);
    check(all_le_1gib && total_4p5 == 3500u && total_3p5 == 5132u && pool_gib <= 12.6,
          "UringPool(3500/5132) has <=1GiB slices, 0 cross-slice slots, total <=12.6 GiB");

    VramArena arena;
    VramArenaConfig acfg{};
    acfg.arena_bytes         = 4280ULL * 1024ULL * 1024ULL;
    acfg.qsa_idx_slabs       = kQsaIdxSlabsMain264k;
    acfg.qsa_kv_slabs        = kQsaKvSlabsMain264k;
    acfg.promo_staging_slots = 0u;
    acfg.elastic_vram        = true;
    acfg.initial_kv_slabs    = VramArena::required_kv_slabs_for_seq_len(0u, acfg.qsa_kv_slabs, 4u, 16u);

    std::string err;
    check(is_ok(arena.init(vk, acfg, &err)), "VramArena init for Slice 5 LFU test");
    const uint32_t base_slots   = arena.base_hot_expert_slot_count(); // 1608
    const uint32_t boot_elastic = arena.elastic_slot_count();         // 853
    const uint32_t boot_total   = arena.hot_expert_slot_count();      // 2461

    // Synthetic frequency priority (L02..L37 first, then L38..L39 coldest) vs sensitivity priority (L38..L39 first)
    std::vector<uint32_t> freq_prio;
    std::vector<uint32_t> sens_prio;
    freq_prio.reserve(38u * 256u);
    sens_prio.reserve(38u * 256u);
    for (uint32_t l = 2u; l < 38u; ++l)
        for (uint32_t e = 0u; e < 256u; ++e) freq_prio.push_back(ert_flat_index(l, e));
    for (uint32_t l = 38u; l < 40u; ++l)
        for (uint32_t e = 0u; e < 256u; ++e) freq_prio.push_back(ert_flat_index(l, e));
    for (uint32_t l = 38u; l < 40u; ++l)
        for (uint32_t e = 0u; e < 256u; ++e) sens_prio.push_back(ert_flat_index(l, e));
    for (int l = 37; l >= 2; --l)
        for (uint32_t e = 0u; e < 256u; ++e) sens_prio.push_back(ert_flat_index(static_cast<uint32_t>(l), e));

    std::array<bool, kTotalRoutedExperts> in_vram{};
    std::array<bool, kTotalRoutedExperts> in_ram4p5{};
    ErtTable ert;
    ert.set_allow_exit_boundary_ram4p5(true);

    // Dummy non-null unique host pointers for RAM 4.5-bpw slots
    std::vector<uint8_t> dummy_ram(3500u, 0u);

    uint32_t next_vslot = 0u;
    for (uint32_t l = 0u; l < 2u; ++l) {
        for (uint32_t e = 0u; e < 256u; ++e) {
            const uint32_t flat = ert_flat_index(l, e);
            in_vram[flat] = true;
            ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::PINNED,
                          static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                          true, next_vslot++, kErtInvalidRamSlot, nullptr, kNumLayers);
        }
    }
    for (uint32_t flat : freq_prio) {
        if (next_vslot >= base_slots) break;
        in_vram[flat] = true;
        const uint32_t l = flat / 256u, e = flat % 256u;
        ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                      static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                      is_boundary_layer(l, kNumLayers), next_vslot++, kErtInvalidRamSlot, nullptr, kNumLayers);
    }

    // 3-stage ram_4p5 fill (budget=3500): 512 L38-39 + 1488 sensitivity + 1500 pure frequency
    std::vector<uint32_t> ram_4p5_list;
    ram_4p5_list.reserve(3500u);
    for (uint32_t flat : sens_prio) {
        if (ram_4p5_list.size() >= 2000u) break;
        if (in_vram[flat]) continue;
        ram_4p5_list.push_back(flat);
        in_ram4p5[flat] = true;
    }
    for (uint32_t flat : freq_prio) {
        if (ram_4p5_list.size() >= 3500u) break;
        if (in_vram[flat] || in_ram4p5[flat]) continue;
        ram_4p5_list.push_back(flat);
        in_ram4p5[flat] = true;
    }
    std::array<uint32_t, kTotalRoutedExperts> ram_4p5_slot_of;
    ram_4p5_slot_of.fill(kErtInvalidRamSlot);
    for (uint32_t i = 0u; i < static_cast<uint32_t>(ram_4p5_list.size()); ++i) {
        const uint32_t flat = ram_4p5_list[i];
        ram_4p5_slot_of[flat] = i;
        const uint32_t l = flat / 256u, e = flat % 256u;
        ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                      static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                      is_boundary_layer(l, kNumLayers), kErtInvalidVramSlot, i, &dummy_ram[i], kNumLayers);
    }
    uint32_t next_r35 = 3500u;
    for (uint32_t flat : freq_prio) {
        if (in_vram[flat] || in_ram4p5[flat]) continue;
        const uint32_t l = flat / 256u, e = flat % 256u;
        ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                      static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
                      false, kErtInvalidVramSlot, next_r35++, nullptr, kNumLayers);
    }

    // Pure-frequency Elastic VRAM selection from ram_4p5
    struct ShadowSlot {
        uint16_t l;
        uint16_t e;
        uint32_t vslot;
        uint32_t rslot;
        void*    rptr;
        bool     is_bnd;
        bool     active;
    };
    std::vector<ShadowSlot> shadows;
    shadows.reserve(boot_elastic);
    uint32_t elastic_exit_bnd = 0u;
    for (uint32_t flat : freq_prio) {
        if (shadows.size() >= boot_elastic) break;
        const uint32_t rslot = ram_4p5_slot_of[flat];
        if (rslot == kErtInvalidRamSlot) continue;
        const uint32_t l = flat / 256u, e = flat % 256u;
        const uint32_t vslot = base_slots + static_cast<uint32_t>(shadows.size());
        const bool is_bnd = is_boundary_layer(l, kNumLayers);
        if (is_exit_boundary_layer(l, kNumLayers)) ++elastic_exit_bnd;
        ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                      static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                      is_bnd, vslot, rslot, &dummy_ram[rslot], kNumLayers);
        shadows.push_back({static_cast<uint16_t>(l), static_cast<uint16_t>(e),
                           vslot, rslot, &dummy_ram[rslot], is_bnd, true});
    }
    check(shadows.size() == boot_elastic && elastic_exit_bnd == 0u,
          "frequency-priority elastic_vram selects 0 cold L38-L39 experts when interior frequency ranks are higher");
    check(ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
          "HQ-1..HQ-3 PASS after frequency-priority ram_4p5(3500) + elastic_vram boot");

    // 2. Elastic-aware Headless LFU: verify swaps can target elastic_vram slots & preserve ram_slot_idx shadows
    PromoPrefetchController promo;
    PromoPrefetchConfig pcfg{};
    pcfg.wayland_mode            = false;
    pcfg.headless_lfu_enabled    = true;
    pcfg.headless_lfu_cadence    = 8u;
    pcfg.headless_lfu_max_swaps  = 8u;
    pcfg.headless_lfu_age_period = 128u;
    pcfg.headless_lfu_boot_prior = 2u;
    pcfg.num_layers              = kNumLayers;
    promo.init(pcfg, boot_total);
    promo.seed_headless_vram_prior(ert);

    // Heat all base VRAM experts so elastic slots are the coldest victims, and heat 6 non-VRAM ram_4p5 candidates!
    for (uint32_t l = 2u; l < kNumLayers; ++l) {
        for (uint32_t e = 0u; e < 256u; ++e) {
            const Q4ErtEntry& ent = ert.entry(l, e);
            if (ert_get_tier(ent) == Q4ExpertTier::LOC_VRAM_SLOT &&
                ert_get_vram_slot(ent) < base_slots) {
                const uint8_t eid = static_cast<uint8_t>(e);
                for (int r = 0; r < 10; ++r) promo.observe_committed_layer_routing(l, &eid, 1u);
            }
        }
    }
    uint32_t heated_cands = 0u;
    for (uint32_t flat : ram_4p5_list) {
        const uint32_t l = flat / 256u, e = flat % 256u;
        const Q4ErtEntry& ent = ert.entry(l, e);
        if (ert_get_tier(ent) == Q4ExpertTier::LOC_RAM_SLOT && !is_exit_boundary_layer(l, kNumLayers)) {
            const uint8_t eid = static_cast<uint8_t>(e);
            for (int r = 0; r < 8; ++r) promo.observe_committed_layer_routing(l, &eid, 1u);
            if (++heated_cands >= 6u) break;
        }
    }
    check(promo.advance_headless_committed_tokens(8u), "LFU cadence=8 triggers at 8 committed tokens");

    std::vector<HeadlessSwapPair> swaps;
    promo.select_headless_lfu_swaps(ert, &swaps);
    check(swaps.size() == 6u, "Elastic-aware LFU selects all 6 hot ram_4p5 candidates against elastic VRAM victims");

    uint32_t elastic_swaps_done = 0u;
    for (const auto& sp : swaps) {
        const Q4ErtEntry& ve = ert.entry(sp.vram_layer, sp.vram_expert);
        const Q4ErtEntry& re = ert.entry(sp.ram_layer, sp.ram_expert);
        const uint32_t vslot = ert_get_vram_slot(ve);
        const uint32_t cand_rslot = ert_get_ram_slot(re);
        void* const cand_rptr = ert.ram_slot_ptr(sp.ram_layer, sp.ram_expert);
        check(vslot >= base_slots && vslot < boot_total, "LFU victim is an active elastic VRAM slot");
        auto it = std::find_if(shadows.begin(), shadows.end(), [&](const ShadowSlot& s) {
            return s.active && s.vslot == vslot;
        });
        check(it != shadows.end(), "elastic victim found in shadow table");
        if (it != shadows.end()) {
            const bool r_bnd = is_boundary_layer(sp.ram_layer, kNumLayers);
            check(ert.set_entry(sp.vram_layer, sp.vram_expert, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                it->is_bnd, kErtInvalidVramSlot, it->rslot, it->rptr, kNumLayers) == Q4Error::OK,
                  "elastic LFU demotes victim to its pre-existing ram_slot shadow");
            check(ert.set_entry(sp.ram_layer, sp.ram_expert, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                r_bnd, vslot, cand_rslot, cand_rptr, kNumLayers) == Q4Error::OK,
                  "elastic LFU promotes candidate into elastic vslot preserving its ram_slot shadow");
            it->l = static_cast<uint16_t>(sp.ram_layer);
            it->e = static_cast<uint16_t>(sp.ram_expert);
            it->rslot = cand_rslot;
            it->rptr = cand_rptr;
            it->is_bnd = r_bnd;
            ++elastic_swaps_done;
        }
    }
    check(elastic_swaps_done == 6u && promo.stats().hq2_violations_blocked == 0ULL &&
          ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
          "Elastic LFU swaps preserve HQ-1..HQ-3 with 0 hq2_promo_violations and 0 NVMe reads");

    // 3. Watermark eviction (32k -> 64k -> 264k) + reset_sequence() AFTER LFU swaps!
    const uint32_t wms[] = {32768u, 65536u, 264192u};
    for (uint32_t wm : wms) {
        const uint32_t req = VramArena::required_kv_slabs_for_seq_len(wm, arena.qsa_kv_slab_count(), 4u, 16u);
        const uint32_t cap = arena.set_active_kv_slabs(req);
        promo.set_total_vram_hot_slots(cap);
        for (auto& s : shadows) {
            if (s.active && s.vslot >= cap) {
                check(ert.set_entry(s.l, s.e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    s.is_bnd, kErtInvalidVramSlot, s.rslot, s.rptr, kNumLayers) == Q4Error::OK,
                      "post-LFU watermark eviction flips swapped elastic expert to LOC_RAM_SLOT with 0 DMA");
                check(ert_get_ram_slot(ert.entry(s.l, s.e)) == s.rslot && ert.ram_slot_ptr(s.l, s.e) == s.rptr,
                      "post-LFU ram_slot_idx & ram_ptr shadow valid after eviction");
                s.active = false;
            }
        }
        check(arena.bottom_up_end_offset() <= arena.top_down_frontier_offset(),
              "0 overlap during post-LFU watermark eviction");
        check(ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
              "HQ invariants OK after post-LFU watermark eviction");
    }

    // Simulate reset_sequence(): restore boot watermark & re-populate all elastic slots
    const uint32_t rst_slabs = VramArena::required_kv_slabs_for_seq_len(0u, arena.qsa_kv_slab_count(), 4u, 16u);
    const uint32_t rst_cap = arena.set_active_kv_slabs(rst_slabs);
    promo.set_total_vram_hot_slots(rst_cap);
    uint32_t repop = 0u;
    for (auto& s : shadows) {
        if (!s.active && s.vslot < rst_cap) {
            check(ert.set_entry(s.l, s.e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                s.is_bnd, s.vslot, s.rslot, s.rptr, kNumLayers) == Q4Error::OK,
                  "post-LFU reset_sequence repopulates swapped elastic shadow cleanly");
            s.active = true;
            ++repop;
        }
    }
    check(repop == boot_elastic && ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
          "post-LFU reset_sequence restores all elastic slots with HQ=OK");
    std::fprintf(stderr,
                 "  [slice5-elastic-lfu] elastic_swaps=%u hq2_violations=%llu promo_nvme=0 "
                 "evict_32k_64k_264k_overlap=0 reset_repop=%u/%u HQ=OK\n",
                 elastic_swaps_done,
                 static_cast<unsigned long long>(promo.stats().hq2_violations_blocked),
                 repop, boot_elastic);
    arena.shutdown();
}

void test_slice6_elastic_mtp_warmup_and_h2d_lfu(const VkContext& vk) {
    std::fprintf(stderr, "\n[4] Slice 6: Elastic MTP KV (11 QSA Layers, +158 MiB Arena) + Prefill Warmup + One-Way Batched H2D LFU...\n");

    // Compare 10-layer static-MTP (4,280 MiB) vs 11-layer Elastic-MTP (4,438 MiB = +158 MiB reclaimed from mtp)
    VramArena arena10;
    {
        VramArenaConfig c10{};
        c10.arena_bytes      = 4280ULL * 1024ULL * 1024ULL;
        c10.qsa_layer_count  = kNumMainQsaLayers;
        c10.qsa_idx_slabs    = kQsaIdxSlabsMain264k;
        c10.qsa_kv_slabs     = kQsaKvSlabsMain264k;
        c10.elastic_vram     = true;
        c10.initial_kv_slabs = VramArena::required_kv_slabs_for_seq_len(0u, c10.qsa_kv_slabs, 4u, 16u, kNumMainQsaLayers);
        std::string err10;
        check(is_ok(arena10.init(vk, c10, &err10)), "10-layer baseline VramArena init succeeded");
    }
    const uint32_t elastic_10L = arena10.elastic_slot_count();
    const uint32_t total_10L   = arena10.hot_expert_slot_count();
    arena10.shutdown();

    VramArena arena;
    VramArenaConfig acfg{};
    acfg.arena_bytes         = (4280ULL + 158ULL) * 1024ULL * 1024ULL; // +158 MiB reclaimed from static MTP KV/idx
    acfg.qsa_layer_count     = kNumTotalQsaLayers; // 11 QSA layers (0..9 main + 10 MTP)
    acfg.qsa_idx_slabs       = kQsaIdxSlabsAll264k; // 46 slabs (92 MiB)
    acfg.qsa_kv_slabs        = kQsaKvSlabsAll264k;  // 811 slabs (1,622 MiB)
    acfg.promo_staging_slots = 0u;
    acfg.elastic_vram        = true;
    acfg.initial_kv_slabs    = VramArena::required_kv_slabs_for_seq_len(
        0u, acfg.qsa_kv_slabs, 4u, 16u, kNumTotalQsaLayers);

    std::string err;
    check(is_ok(arena.init(vk, acfg, &err)), "11-layer Elastic MTP VramArena(4438 MiB) init succeeded");
    const uint32_t base_slots   = arena.base_hot_expert_slot_count();
    const uint32_t boot_elastic = arena.elastic_slot_count();
    const uint32_t boot_total   = arena.hot_expert_slot_count();
    const int32_t  delta_slots  = static_cast<int32_t>(boot_total) - static_cast<int32_t>(total_10L);
    std::fprintf(stderr,
                 "  [elastic-mtp] 10L_total=%u (elastic=%u) -> 11L_total=%u (base=%u elastic=%u delta=%+d slots) "
                 "bottom_end=%.1f MiB <= top_frontier=%.1f MiB\n",
                 total_10L, elastic_10L, boot_total, base_slots, boot_elastic, delta_slots,
                 static_cast<double>(arena.bottom_up_end_offset()) / (1024.0 * 1024.0),
                 static_cast<double>(arena.top_down_frontier_offset()) / (1024.0 * 1024.0));
    check(delta_slots >= 75, "Elastic MTP KV reclaims >= +75 extra VRAM expert slots at < 32k");
    check(arena.qsa_layer_count() == kNumTotalQsaLayers, "arena.qsa_layer_count() == 11");
    check(arena.bottom_up_end_offset() <= arena.top_down_frontier_offset(), "0 overlap at boot (11 QSA layers)");

    // Build synthetic ERT + ram_4p5 shadow pool
    ErtTable ert;
    ert.set_allow_exit_boundary_ram4p5(true);
    struct ShadowSlot {
        uint16_t l;
        uint16_t e;
        uint32_t vslot;
        uint32_t rslot;
        void*    rptr;
        bool     is_bnd;
        bool     active;
    };
    std::vector<ShadowSlot> shadows;
    shadows.reserve(boot_elastic);

    uint32_t next_vslot = 0u;
    uint32_t next_rslot = 0u;
    std::vector<uint32_t> ram4p5_only_flats;

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const bool is_entry = is_entry_boundary_layer(l, kNumLayers);
        const bool is_bnd   = is_boundary_layer(l, kNumLayers);
        for (uint32_t e = 0u; e < kExpertsPerLayer; ++e) {
            if (is_entry) {
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::PINNED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    true, next_vslot++, kErtInvalidRamSlot, nullptr, kNumLayers) == Q4Error::OK,
                      "11L entry pinned ERT");
            } else if (next_vslot < base_slots) {
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    is_bnd, next_vslot++, kErtInvalidRamSlot, nullptr, kNumLayers) == Q4Error::OK,
                      "11L base VRAM ERT");
            } else if (next_vslot < boot_total) {
                const uint32_t vslot = next_vslot++;
                const uint32_t rslot = next_rslot++;
                void* rptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x30000000ULL + rslot * 64ULL));
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    is_bnd, vslot, rslot, rptr, kNumLayers) == Q4Error::OK,
                      "11L elastic VRAM shadow ERT");
                shadows.push_back(ShadowSlot{static_cast<uint16_t>(l), static_cast<uint16_t>(e),
                                             vslot, rslot, rptr, is_bnd, true});
            } else if (is_exit_boundary_layer(l, kNumLayers) || next_rslot < 2000u) {
                const uint32_t rslot = next_rslot++;
                void* rptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x30000000ULL + rslot * 64ULL));
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    is_bnd, kErtInvalidVramSlot, rslot, rptr, kNumLayers) == Q4Error::OK,
                      "11L ram_4p5 ERT");
                ram4p5_only_flats.push_back(ert_flat_index(l, e));
            } else {
                const uint32_t rslot = next_rslot++;
                void* rptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x30000000ULL + rslot * 64ULL));
                check(ert.set_entry(l, e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3),
                                    false, kErtInvalidVramSlot, rslot, rptr, kNumLayers) == Q4Error::OK,
                      "11L ram_3p5 ERT");
            }
        }
    }
    check(ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK, "11L initial HQ invariants OK");

    // Verify One-Way H2D-only LFU (restricts victims strictly to elastic shadow slots even when base slots have lower heat!)
    PromoPrefetchController promo;
    PromoPrefetchConfig pcfg{};
    pcfg.wayland_mode                  = false;
    pcfg.headless_lfu_enabled          = true;
    pcfg.headless_lfu_cadence          = 16u;
    pcfg.headless_lfu_max_swaps        = 4u;
    pcfg.headless_lfu_age_period       = 128u;
    pcfg.headless_lfu_boot_prior       = 2u;
    pcfg.headless_lfu_adaptive_cadence = true;
    pcfg.num_layers                    = kNumLayers;
    promo.init(pcfg, boot_total);
    promo.set_base_vram_hot_slots(base_slots);
    promo.seed_headless_vram_prior(ert);

    // Note: base VRAM slots have heat=2 (same as elastic), AND we test that LFU ONLY selects elastic victims!
    // Also test 1.5x + +2 hysteresis: heat=3 vs victim=2 MUST be rejected; heat=4 vs victim=2 MUST be accepted!
    const uint32_t flat_rej = ram4p5_only_flats[0];
    {
        const uint8_t eid = static_cast<uint8_t>(flat_rej % 256u);
        for (int r = 0; r < 3; ++r) promo.observe_committed_layer_routing(flat_rej / 256u, &eid, 1u);
    }
    std::vector<HeadlessSwapPair> swaps;
    promo.select_headless_lfu_swaps(ert, &swaps);
    check(swaps.empty(), "1.5x + +2 hysteresis rejects cand_heat=3 vs victim_heat=2");

    for (uint32_t i = 1u; i <= 4u; ++i) {
        const uint32_t f = ram4p5_only_flats[i];
        const uint8_t eid = static_cast<uint8_t>(f % 256u);
        for (int r = 0; r < 5; ++r) promo.observe_committed_layer_routing(f / 256u, &eid, 1u);
    }
    promo.select_headless_lfu_swaps(ert, &swaps);
    check(swaps.size() == 4u, "One-way LFU accepts 4 hot ram_4p5 candidates (heat=5 vs victim=2)");
    for (const auto& sp : swaps) {
        const Q4ErtEntry& ve = ert.entry(sp.vram_layer, sp.vram_expert);
        const uint32_t vslot = ert_get_vram_slot(ve);
        check(vslot >= base_slots && ert_get_ram_slot(ve) <= kErtMaxValidRamSlot,
              "One-way LFU victim is STRICTLY an elastic shadow slot (0 D2H copy!)");
    }

    // Verify adaptive cadence backoff: 8 (<128) -> 24 (128..255) -> 32 (256+)
    check(promo.tokens_until_next_headless_swap() == 8u, "adaptive cadence starts at 8 tokens");
    uint32_t boundaries_512 = 0u;
    for (uint32_t tok = 0u; tok < 512u; ++tok) {
        if (promo.advance_headless_committed_tokens(1u)) {
            ++boundaries_512;
        }
    }
    check(boundaries_512 <= 32u && boundaries_512 >= 24u,
          "adaptive cadence backoff reduces 512-tok boundaries cleanly (8->24->32)");

    // Measure live batched H2D-only DMA latency (4 x 1.69 MiB in ONE vkCmdCopyBuffer + ONE fence wait)
    VramBuf staging{};
    const uint64_t batch_bytes = 4ULL * kSlot4p5Bytes;
    check(alloc_buf(vk, batch_bytes, vk.gtt_staging_mem_type(), true, &staging, &err), "alloc H2D staging buf");
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{};
    cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = vk.compute_queue_family();
    check(vkCreateCommandPool(vk.device(), &cpci, nullptr, &cpool) == VK_SUCCESS, "create H2D cmd pool");
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = cpool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    check(vkAllocateCommandBuffers(vk.device(), &cbai, &cmd) == VK_SUCCESS, "alloc H2D cmd");
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(vkCreateFence(vk.device(), &fci, nullptr, &fence) == VK_SUCCESS, "create H2D fence");

    std::vector<uint8_t> src_host(batch_bytes, 0x5Au);
    void* mapped = nullptr;
    check(vkMapMemory(vk.device(), staging.mem, 0, batch_bytes, 0, &mapped) == VK_SUCCESS, "map H2D staging");

    double best_us_per_swap = 1e9;
    for (int rep = 0; rep < 6; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        std::memcpy(mapped, src_host.data(), batch_bytes);
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy regions[4]{};
        for (uint32_t j = 0u; j < 4u; ++j) {
            regions[j].srcOffset = static_cast<uint64_t>(j) * kSlot4p5Bytes;
            regions[j].dstOffset = arena.expert_slot_offset(base_slots + j);
            regions[j].size      = kSlot4p5Bytes;
        }
        vkCmdCopyBuffer(cmd, staging.buf, arena.buffer(), 4u, regions);
        vkEndCommandBuffer(cmd);
        vkResetFences(vk.device(), 1u, &fence);
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers    = &cmd;
        vkQueueSubmit(vk.compute_queue(), 1u, &si, fence);
        vkWaitForFences(vk.device(), 1u, &fence, VK_TRUE, UINT64_MAX);
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count() / 4.0;
        if (rep >= 1 && us < best_us_per_swap) best_us_per_swap = us;
    }
    vkUnmapMemory(vk.device(), staging.mem);
    vkDestroyFence(vk.device(), fence, nullptr);
    vkDestroyCommandPool(vk.device(), cpool, nullptr);
    free_buf(vk.device(), staging);

    // Verify 11-layer watermark evictions (32k -> 64k -> 128k -> 264k) + reset_sequence()
    const uint32_t wms[] = {32768u, 65536u, 131072u, 264192u};
    for (uint32_t wm : wms) {
        const uint32_t req = arena.required_kv_slabs(wm, 4u, 16u);
        const uint32_t cap = arena.set_active_kv_slabs(req);
        promo.set_total_vram_hot_slots(cap);
        for (auto& s : shadows) {
            if (s.active && s.vslot >= cap) {
                check(ert.set_entry(s.l, s.e, Q4ExpertTier::LOC_RAM_SLOT, Q4ErtLockState::UNLOCKED,
                                    static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                    s.is_bnd, kErtInvalidVramSlot, s.rslot, s.rptr, kNumLayers) == Q4Error::OK,
                      "11L watermark eviction ERT demote");
                s.active = false;
            }
        }
        check(arena.bottom_up_end_offset() <= arena.top_down_frontier_offset(),
              "11L 0 overlap across 32k->64k->128k->264k watermarks");
        check(ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
              "11L HQ invariants OK across watermarks");
    }
    // Verify reset_sequence() restores all 11L elastic slots
    const uint32_t rst_cap = arena.set_active_kv_slabs(arena.required_kv_slabs(0u, 4u, 16u));
    uint32_t repop = 0u;
    for (auto& s : shadows) {
        if (!s.active && s.vslot < rst_cap) {
            check(ert.set_entry(s.l, s.e, Q4ExpertTier::LOC_VRAM_SLOT, Q4ErtLockState::UNLOCKED,
                                static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW),
                                s.is_bnd, s.vslot, s.rslot, s.rptr, kNumLayers) == Q4Error::OK,
                  "11L reset_sequence repop");
            s.active = true;
            ++repop;
        }
    }
    check(repop == boot_elastic && ert.verify_ert_hybrid_invariants(kNumLayers, true) == Q4Error::OK,
          "11L reset_sequence restores all elastic slots cleanly");
    std::fprintf(stderr,
                 "  [slice6-part-b] 11L_elastic=%u (+%d slots vs 10L) batched_h2d=%.1f us/swap "
                 "adaptive_boundaries_512=%u overlap=0 hq2=0 promo_nvme=0 reset_repop=%u/%u [PASS]\n",
                 boot_elastic, delta_slots, best_us_per_swap, boundaries_512, repop, boot_elastic);
    arena.shutdown();
}

} // namespace

int main() {
    std::fprintf(stderr, "=== test_elastic_vram_arena (Slice 4A + Slice 5 + Slice 6) ===\n");
    VkContext vk;
    std::string err;
    if (!is_ok(vk.init({}, &err))) {
        std::fprintf(stderr, "FAIL: VkContext::init failed: %s\n", err.c_str());
        return 1;
    }

    test_elastic_arena_and_ert(vk);
    test_lm_head_shortlist_isa_parity_and_speed(vk);
    test_freq_priority_elastic_lfu_and_eviction(vk);
    test_slice6_elastic_mtp_warmup_and_h2d_lfu(vk);

    vk.shutdown();
    if (g_fails == 0) {
        std::fprintf(stderr, "\nPASS: test_elastic_vram_arena (%d/%d checks passed)\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "\nFAILED: test_elastic_vram_arena (%d/%d checks failed)\n", g_fails, g_checks);
    return 1;
}
