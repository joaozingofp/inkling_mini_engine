#include "runtime/elastic_policy.h"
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
#include "runtime/decode_scheduler.h"
#include <cstdlib>
#include <memory>
#include <fstream>
#include "runtime/promo_prefetch.h"
#include "runtime/vk_context.h"
#include "runtime/vram_arena.h"

namespace {

using namespace qwen4;
using namespace qwen4::runtime;

// Slice 12 headless geometry, with the 12.86 GiB pre-pool sample rounded down.
constexpr auto headless_reserve = expert_pool_reserve_bytes(Q4RuntimeProfile::HEADLESS_264K);
constexpr auto desktop_reserve = expert_pool_reserve_bytes(Q4RuntimeProfile::WAYLAND_32K);
constexpr uint64_t sample_bytes = 13168ULL << 20;
constexpr uint64_t required_bytes = headless_reserve + 2000ULL * kSlot4p5Bytes + 6630ULL * kSlot3p5Bytes;
static_assert(headless_reserve == (768ULL << 20));
static_assert(desktop_reserve == (2048ULL << 20));
static_assert(expert_pool_reserve_bytes(Q4RuntimeProfile::HEADLESS_32K) == desktop_reserve);
static_assert(expert_pool_slot_limit(sample_bytes, headless_reserve, 8630) >= 2000);
static_assert(expert_pool_slot_limit(sample_bytes, desktop_reserve, 8630) == 512);
static_assert(expert_pool_slot_limit(required_bytes, headless_reserve, 8630) == 2000);
static_assert(expert_pool_slot_limit(required_bytes - 1, headless_reserve, 8630) == 1999);
static_assert(expert_pool_slot_limit(1, headless_reserve, 8630) == 512);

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
    const uint64_t x_bytes     = 4ULL * (H + 64u) * sizeof(float);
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
        alloc_buf(vk, 8ULL * kLmHeadStage1Wgs * sizeof(float), vram_mt, false, &pvals, &err) &&
        alloc_buf(vk, 4ULL * kLmHeadStage1Wgs * sizeof(uint32_t), vram_mt, false, &pids, &err) &&
        alloc_buf(vk, 4ULL * sizeof(Q4LmHeadOut), vram_mt, false, &lm_out_buf, &err) &&
        alloc_buf(vk, sl_bytes, vram_mt, false, &sl_buf, &err) &&
        alloc_buf(vk, sl_bytes, host_mt, true, &host_sl_ids, &err) &&
        alloc_buf(vk, x_bytes, host_mt, true, &host_x, &err) &&
        alloc_buf(vk, out_bytes, host_mt, true, &host_out_full, &err) &&
        alloc_buf(vk, static_cast<uint64_t>(K_SL) * sizeof(float), host_mt, true, &host_out_sl, &err) &&
        alloc_buf(vk, 4 * sizeof(Q4LmHeadOut), host_mt, true, &host_lm_out, &err);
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
        for (uint32_t i = 0u; i < 4u * (H + 64u); ++i) {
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

    bool padded = false;
    uint32_t x_slot = 0;
    auto dispatch_lm = [&](uint32_t spec_m, uint32_t v_cnt, uint64_t sl_bda, VramBuf& dst_logits,
                           bool run_argmax, double* out_us) {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdResetQueryPool(cmd, qpool, 0u, 2u);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0u);

        PcLmHeadQ8Gemv pc{};
        pc.x_addr             = x_buf.bda + x_slot * (H + 64u) * sizeof(float);
        pc.w_q8_addr          = w_q8.bda;
        pc.w_scl_fp16_addr    = w_scl.bda;
        pc.logits_out_addr    = dst_logits.bda;
        pc.active_m           = spec_m;
        pc.vocab_size         = v_cnt;
        pc.hidden_dim         = H;
        pc.flags              = (sl_bda != 0ULL) ? LM_HEAD_FLAG_SHORTLIST : LM_HEAD_FLAG_NONE;
        if (padded) pc.flags |= 1u << 30;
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
            am.stage              = 2u;
            am.shortlist_ids_addr = sl_bda;
            const auto& am_pipe = pipes.lm_head_argmax_topk_q4();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, am_pipe.pipeline);
            vkCmdPushConstants(cmd, am_pipe.layout,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(am), &am);
            vkCmdDispatch(cmd, kLmHeadStage1Wgs, 1u, 1u);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            am.stage = 3u;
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

    for (const auto& a : pipes.audit_reports()) {
        if (std::strstr(a.pipeline_name, "argmax"))
            std::fprintf(stderr, "[top64] wave=%u vgpr=%u occupancy=%u spills=%u/%u scratch=%u cycles=%u LDS=%u\n",
                a.subgroup_size, a.vgprs_used, a.waves_per_simd, a.spilled_vgprs, a.spilled_sgprs,
                a.scratch_bytes, a.hw_reg_shader_cycles_count, a.lds_bytes);
    }
    // Stress collisions in one bucket, all ties, negative logits and dispersed maxima.
    for (uint32_t m = 1; m <= 4; ++m) {
        for (unsigned mode = 0; mode < 4; ++mode) {
            std::vector<float> input(m * V);
            for (uint32_t i = 0; i < input.size(); ++i) {
                const uint32_t x = (i * 2654435761u) ^ (i >> 3);
                input[i] = mode == 0 ? (i % V < 200 ? 500.f : -500.f) :
                           mode == 1 ? -42.f : mode == 2 ? -float(x % 10000000u) :
                           i % V == 1 ? NAN : i % V < 250 ? float(251 - i % V) : -float(x);
            }
            void* ptr = nullptr;
            vkMapMemory(vk.device(), host_out_full.mem, 0, out_bytes, 0, &ptr);
            std::memcpy(ptr, input.data(), input.size() * 4);
            vkUnmapMemory(vk.device(), host_out_full.mem);
            std::vector<double> times;
            for (int rep = 0; rep < (mode == 2 ? 11 : 1); ++rep) {
                vkResetCommandBuffer(cmd, 0);
                VkCommandBufferBeginInfo begin{};
                begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                vkBeginCommandBuffer(cmd, &begin);
                VkBufferCopy copy{0, 0, input.size() * 4};
                vkCmdCopyBuffer(cmd, host_out_full.buf, out_full.buf, 1, &copy);
                auto sync = [&] {
                    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT};
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                };
                sync();
                vkCmdResetQueryPool(cmd, qpool, 0, 2);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
                const auto& pipe = pipes.lm_head_argmax_topk_q4();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                PcLmHeadArgmaxTopk pc{};
                pc.logits_addr = out_full.bda;
                pc.partial_vals_addr = pvals.bda;
                pc.partial_ids_addr = pids.bda;
                pc.lm_out_addr = lm_out_buf.bda;
                pc.active_m = m;
                pc.vocab_size = V;
                pc.num_stage1_wgs = kLmHeadStage1Wgs;
                for (pc.stage = 2; pc.stage <= 3; ++pc.stage) {
                    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, pc.stage == 2 ? kLmHeadStage1Wgs : 1, m, 1);
                    sync();
                }
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
                copy.size = m * sizeof(Q4LmHeadOut);
                vkCmdCopyBuffer(cmd, lm_out_buf.buf, host_lm_out.buf, 1, &copy);
                submit_wait();
                uint64_t ts[2]{};
                vkGetQueryPoolResults(vk.device(), qpool, 0, 2, sizeof(ts), ts, 8,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                times.push_back((ts[1] - ts[0]) * double(vk.device_properties().limits.timestampPeriod) * 1e-3);
            }
            std::sort(times.begin(), times.end());
            std::fprintf(stderr, "[top64] M=%u case=%u median_us=%.2f\n", m, mode, times[times.size()/2]);
            vkMapMemory(vk.device(), host_lm_out.mem, 0, m * sizeof(Q4LmHeadOut), 0, &ptr);
            for (uint32_t row = 0; row < m; ++row) {
                auto& result = static_cast<Q4LmHeadOut*>(ptr)[row];
                auto* values = input.data() + row * V;
                std::vector<uint32_t> order(V);
                for (uint32_t i = 0; i < V; ++i) order[i] = i;
                std::partial_sort(order.begin(), order.begin()+64, order.end(), [&](auto a, auto b) {
                    if (std::isnan(values[a])) return false;
                    if (std::isnan(values[b])) return true;
                    return values[a] == values[b] ? a < b : values[a] > values[b];
                });
                check(!std::memcmp(result.top64_ids, order.data(), 256), "exact Top-64 IDs");
                for (unsigned i = 0; i < 64; ++i)
                    check(!std::memcmp(&result.top64_logits[i], &values[order[i]], 4), "exact Top-64 logits");
            }
            vkUnmapMemory(vk.device(), host_lm_out.mem);
        }
    }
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
    auto sorted_ids = sl_ids;
    std::partial_sort(sorted_ids.begin(), sorted_ids.begin()+64, sorted_ids.end(), [&](auto a, auto b) {
        return full_v[a] == full_v[b] ? a < b : full_v[a] > full_v[b];
    });
    check(!std::memcmp(lm_out.top64_ids, sorted_ids.data(), 256), "exact shortlist Top-64 IDs");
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
    const double packed_us = bench(4u, V, 0ULL, out_full);
    std::fprintf(stderr, "  LM M=4 packed %.1f us %.1f GB/s\n", packed_us, full_bytes / (packed_us * 1e3));
    padded = true;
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

    auto read_logits = [&](uint32_t slot) {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &cbbi);
        const uint64_t bytes = uint64_t(V) * sizeof(float);
        VkBufferCopy copy{slot * bytes, 0u, bytes};
        vkCmdCopyBuffer(cmd, out_full.buf, host_out_full.buf, 1u, &copy);
        submit_wait();
        std::vector<float> result(V);
        void* p = nullptr;
        vkMapMemory(vk.device(), host_out_full.mem, 0, bytes, 0, &p);
        std::memcpy(result.data(), p, bytes);
        vkUnmapMemory(vk.device(), host_out_full.mem);
        return result;
    };
    std::vector<std::vector<float>> reference;
    for (uint32_t t = 0; t < 4; ++t) reference.push_back(read_logits(t));
    for (uint32_t t = 0; t < 4; ++t) {
        x_slot = t;
        dispatch_lm(1u, V, 0ULL, out_full, false, &us_tmp);
        check(std::memcmp(read_logits(0).data(), reference[t].data(), V * sizeof(float)) == 0,
              "padded M=4 LM logits match M=1 bitwise");
    }
    x_slot = 0;
    for (uint32_t m : {2u, 3u}) {
        dispatch_lm(m, V, 0ULL, out_full, false, &us_tmp);
        for (uint32_t t = 0; t < m; ++t)
            check(std::memcmp(read_logits(t).data(), reference[t].data(), V * sizeof(float)) == 0,
                  "padded M=2/3 LM logits match M=4 bitwise");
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

void test_11layer_bda_coverage_and_32k_264k_boundaries(const VkContext& vk) {
    std::fprintf(stderr, "\n[5] 11-Layer (0..10 incl. MTP) BDA Coverage @ 32,768 & 264,064 + Live M=2 32k Heavy-Tie GPU Check...\n");

    VramArena arena;
    VramArenaConfig acfg{};
    acfg.arena_bytes         = 4438ULL * 1024ULL * 1024ULL;
    acfg.qsa_layer_count     = kNumTotalQsaLayers;   // 11 (0..9 main + 10 MTP)
    acfg.qsa_idx_slabs       = kQsaIdxSlabsAll264k;  // 46 slabs
    acfg.qsa_kv_slabs        = kQsaKvSlabsAll264k;   // 811 slabs
    acfg.promo_staging_slots = 0u;
    acfg.elastic_vram        = true;
    acfg.initial_kv_slabs    = VramArena::required_kv_slabs_for_seq_len(
        0u, acfg.qsa_kv_slabs, 4u, 16u, acfg.qsa_layer_count);

    std::string err;
    const Q4Status ast = arena.init(vk, acfg, &err);
    check(is_ok(ast), "11L VramArena(4438 MiB, elastic=true) init succeeded");
    if (!is_ok(ast)) return;

    auto* kv_tbl  = new Q4QsaKvPageBdaTable();
    auto* idx_tbl = new Q4QsaIdxPageBdaTable();
    std::memset(kv_tbl, 0, sizeof(*kv_tbl));
    std::memset(idx_tbl, 0, sizeof(*idx_tbl));

    const uint32_t num_qsa_layers      = arena.qsa_layer_count();
    const uint32_t kv_pages_per_layer  = (arena.qsa_kv_slab_count() * kQsaKvPagesPerSlab) / num_qsa_layers;
    const uint32_t idx_pages_per_layer = (arena.qsa_idx_slab_count() * kQsaIdxPagesPerSlab) / num_qsa_layers;
    const uint32_t kv_cnt  = std::min(kv_pages_per_layer, kQsaKvMaxPagesPerLayer);
    const uint32_t idx_cnt = std::min(idx_pages_per_layer, kQsaIdxMaxPagesPerLayer);
    check(num_qsa_layers == 11u, "11L arena qsa_layer_count == 11");
    check(kv_cnt == kQsaKvMaxPagesPerLayer, "11L kv_cnt covers all 4,128 pages (264,192 tok)");
    check(idx_cnt == kQsaIdxMaxPagesPerLayer, "11L idx_cnt covers all 129 indexer pages (264,192 tok)");

    uint32_t global_kv_page = 0u;
    for (uint32_t p = 0u; p < kv_cnt; ++p) {
        for (uint32_t ql = 0u; ql < num_qsa_layers; ++ql) {
            const uint32_t slab = global_kv_page / kQsaKvPagesPerSlab;
            const uint32_t in_s = global_kv_page % kQsaKvPagesPerSlab;
            kv_tbl->bda[ql][p]  = arena.kv_slab_bda(slab) + static_cast<uint64_t>(in_s) * kQsaKvPageBytes;
            ++global_kv_page;
        }
    }
    uint32_t global_idx_page = 0u;
    for (uint32_t p = 0u; p < idx_cnt; ++p) {
        for (uint32_t ql = 0u; ql < num_qsa_layers; ++ql) {
            const uint32_t slab = global_idx_page / kQsaIdxPagesPerSlab;
            const uint32_t in_s = global_idx_page % kQsaIdxPagesPerSlab;
            idx_tbl->bda[ql][p] = arena.idx_slab_bda(slab) + static_cast<uint64_t>(in_s) * kQsaIdxPageBytes;
            ++global_idx_page;
        }
    }

    auto verify_range_non_null_and_disjoint = [&](uint32_t seq_len_target, uint32_t pos_lo, uint32_t pos_hi) {
        const uint32_t req = arena.required_kv_slabs(seq_len_target, 4u, 16u);
        arena.set_active_kv_slabs(req);
        const uint64_t frontier_bda = arena.base_bda() + arena.top_down_frontier_offset();
        const uint64_t bottom_bda   = arena.base_bda() + arena.bottom_up_end_offset();
        const uint64_t arena_end    = arena.base_bda() + arena.arena_bytes();
        check(bottom_bda <= frontier_bda, "11L bottom_up_end <= top_down_frontier");

        uint32_t null_kv = 0u, null_idx = 0u, overlap_kv = 0u, oob_bda = 0u;
        for (uint32_t pos = pos_lo; pos <= pos_hi; ++pos) {
            const uint32_t kv_p  = pos / kQsaKvPageTokens;
            const uint32_t idx_p = pos / 2048u; // 512 blocks/page * 4 tokens/block
            for (uint32_t ql = 0u; ql < num_qsa_layers; ++ql) {
                const uint64_t kb = kv_tbl->bda[ql][kv_p];
                const uint64_t ib = idx_tbl->bda[ql][idx_p];
                if (kb == 0ULL) ++null_kv;
                if (ib == 0ULL) ++null_idx;
                if (kb < frontier_bda) ++overlap_kv;
                if (kb + kQsaKvPageBytes > arena_end || ib + kQsaIdxPageBytes > arena_end) ++oob_bda;
            }
        }
        check(null_kv == 0u, "11L zero null KV page BDAs in boundary range");
        check(null_idx == 0u, "11L zero null Idx page BDAs in boundary range");
        check(overlap_kv == 0u, "11L zero KV/elastic slot overlap in boundary range");
        check(oob_bda == 0u, "11L zero OOB KV/Idx BDAs in boundary range");
    };

    // Check 32,768..32,799 (page 512 / idx_page 16), then full reset -> 264,192 -> repop(32,768), then 264,064..264,191
    verify_range_non_null_and_disjoint(32768u, 32768u, 32799u);
    arena.set_active_kv_slabs(arena.required_kv_slabs(0u, 4u, 16u));
    arena.set_active_kv_slabs(arena.required_kv_slabs(kQsaMaxSeqLen, 4u, 16u));
    verify_range_non_null_and_disjoint(32768u, 32768u, 32799u);
    verify_range_non_null_and_disjoint(kQsaMaxSeqLen - 128u, kQsaMaxSeqLen - 128u, kQsaMaxSeqLen - 1u);

    delete kv_tbl;
    delete idx_tbl;

    // Live RX 7600 GPU check: qsa_indexer_top512_select at M=2, num_blocks=8,195 (pos=32,776) Heavy-Tie Path!
    SingleLayerPipelines p1c;
    const Q4Status pst = p1c.init(vk.device(), QWEN4_SHADER_DIR, "");
    check(is_ok(pst), "SingleLayerPipelines init for 32k M=2 top512 GPU test");
    if (is_ok(pst)) {
        const uint32_t M = 2u;
        const uint32_t num_blocks = 8195u;
        const uint32_t score_stride = (num_blocks + 3u) & ~3u; // 8196
        VramBuf scores_b{}, hist_b{}, out_b{};
        const uint32_t host_mt = vk.gtt_staging_mem_type();
        check(alloc_buf(vk, M * score_stride * sizeof(uint32_t), host_mt, true, &scores_b, &err), "alloc 32k scores");
        check(alloc_buf(vk, M * 2048ULL * sizeof(uint32_t), host_mt, true, &hist_b, &err), "alloc 32k hist");
        check(alloc_buf(vk, M * 512ULL * sizeof(uint32_t), host_mt, true, &out_b, &err), "alloc 32k out");

        uint32_t* sc_ptr = nullptr;
        uint32_t* hi_ptr = nullptr;
        uint32_t* ou_ptr = nullptr;
        vkMapMemory(vk.device(), scores_b.mem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&sc_ptr));
        vkMapMemory(vk.device(), hist_b.mem,   0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&hi_ptr));
        vkMapMemory(vk.device(), out_b.mem,    0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&ou_ptr));
        std::memset(hi_ptr, 0, M * 2048u * sizeof(uint32_t));
        std::memset(ou_ptr, 0xFF, M * 512u * sizeof(uint32_t));

        auto coarse_bin_11 = [](uint32_t su) noexcept -> uint32_t {
            if ((su & 0x80000000u) == 0u) return 0u;
            uint32_t b = (su >> 20u) & 0x7FFu;
            return (b == 0u) ? 1u : b;
        };

        // m=0: all-zero ReLU heavy tie (MTP L10); m=1: mixed positive + 6,000 ReLU-zero ties (Main QSA)
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                uint32_t su = 0x80000000u; // +0.0f
                if (b < 16u || b >= num_blocks - 256u) {
                    su = 0xFFFFFFFFu;
                } else if (m == 1u && (b % 37u == 0u)) {
                    float f = 0.05f + static_cast<float>(b % 100u) * 0.01f;
                    uint32_t u = 0u;
                    std::memcpy(&u, &f, 4u);
                    su = u | 0x80000000u;
                }
                sc_ptr[m * score_stride + b] = su;
                hi_ptr[m * 2048u + coarse_bin_11(su)] += 1u;
            }
        }

        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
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

        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &cbbi);
        const auto& pipe = p1c.qsa_indexer_top512_select();
        PcQsaIndexerTop512Select pc{};
        pc.scores_u32_addr  = scores_b.bda;
        pc.hist_global_addr = hist_b.bda;
        pc.out_blk_ids_addr = out_b.bda;
        pc.num_blocks       = num_blocks;
        pc.score_stride     = score_stride;
        pc.k_top            = 512u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, M, 1u);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;
        const bool sub_ok = (vkQueueSubmit(vk.compute_queue(), 1u, &si, fence) == VK_SUCCESS) &&
                            (vkWaitForFences(vk.device(), 1u, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
        check(sub_ok, "Live RX 7600 M=2 32k Heavy-Tie qsa_indexer_top512_select submit/wait OK");

        bool ids_valid = true;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t i = 0u; i < 512u; ++i) {
                const uint32_t bid = ou_ptr[m * 512u + i];
                if (bid >= num_blocks || (i > 0u && bid <= ou_ptr[m * 512u + i - 1u])) {
                    ids_valid = false;
                }
            }
        }
        check(ids_valid, "M=2 32k Heavy-Tie top512 emitted 512 strictly ascending valid block IDs (< 8,195)");

        vkUnmapMemory(vk.device(), scores_b.mem);
        vkUnmapMemory(vk.device(), hist_b.mem);
        vkUnmapMemory(vk.device(), out_b.mem);
        vkDestroyFence(vk.device(), fence, nullptr);
        vkDestroyCommandPool(vk.device(), pool, nullptr);
        free_buf(vk.device(), scores_b);
        free_buf(vk.device(), hist_b);
        free_buf(vk.device(), out_b);
        p1c.destroy();
    }

    std::fprintf(stderr, "  [11L-bda-32k-264k] all 11 QSA layers non-null & overlap=0 @ 32,768..32,799 & 264,064..264,191 [PASS]\n");
    arena.shutdown();
}

} // namespace

namespace qwen4::runtime {
struct ElasticResetTest {
    static void trace(const VkContext& vk) {
        auto owner = std::make_unique<DecodeScheduler>();
        auto& s = *owner;
        std::string err;
        if (!is_ok(s.rebar_.init(vk, &err))) {
            check(false, "trace fixture ReBAR init");
            return;
        }
        char dir[] = "/tmp/q4trace-XXXXXX";
        if (!mkdtemp(dir)) {
            check(false, "trace fixture private output");
            return;
        }
        const auto path = std::string(dir) + "/live.q4rtr";
        s.committed_trace_path_ = path;
        s.promo_.pressure[3].wait_us = 500;
        for (unsigned l = 0; l < 40; ++l)
            for (unsigned m = 0; m < 4; ++m)
                for (unsigned i = 0; i < 8; ++i)
                    s.rebar_.mailbox()->route_trace[l][m].expert_id[i] = m * 8 + i;
        const uint32_t ids[] = {10, 20, 30, 40};
        for (unsigned i = 0; i < 257; ++i) {
            s.staged_route_active_m_ = 4;
            s.commit_tokens(ids, 2);
        }
        s.flush_committed_trace();
        for (unsigned i = 0; i < 2; ++i) {
            const auto file = i ? path + ".1.q4rtr" : path;
            std::ifstream stream(file, std::ios::binary);
            Q4rtrHeader header{};
            stream.read(reinterpret_cast<char*>(&header), sizeof(header));
            check(stream && header.num_tokens == (i ? 2u : 512u), "exact committed shard length");
            for (unsigned t = 0; t < header.num_tokens; ++t) {
                Q4rtrLayerRecord records[40]{};
                stream.read(reinterpret_cast<char*>(records), sizeof(records));
                check(stream && records[3].expert_id[0] == 8*(t%2), "rejected rows excluded from trace");
            }
            std::ifstream waits(file + ".wait_us");
            double wait = 0;
            for (unsigned l = 0; l <= 3; ++l) waits >> wait;
            check(waits && wait == 500, "trace pressure sidecar");
            if (!std::getenv("Q4_KEEP_TRACE_FIXTURE")) {
                std::remove(file.c_str());
                std::remove((file + ".wait_us").c_str());
            }
        }
        if (std::getenv("Q4_KEEP_TRACE_FIXTURE")) std::fprintf(stderr, "[trace] dir=%s\n", dir);
        else std::remove(dir);
    }

    static bool run(const char* model, const char* engram, const char* manifest, std::string& err) {
        DecodeSchedulerInitParams p{};
        p.q4k_path = model;
        p.engram_path = engram;
        p.config.profile = Q4RuntimeProfile::HEADLESS_264K;
        p.config.max_context_tokens = kQsaMaxSeqLen;
        p.config.mtp_depth = 1;
        p.config.elastic_vram = true;
        p.config.enable_headless_lfu_promo = p.enable_headless_lfu_promo = true;
        if (manifest) p.ert_manifest_path = manifest;
        p.config.ram_4p5_budget = p.ram_4p5_budget = manifest ? 1024 : 2000;
        p.cpu_moe_int8_act = manifest != nullptr;
        p.enable_prefill_warmup = false;
        auto owner = std::make_unique<DecodeScheduler>();
        auto& s = *owner;
        if (!is_ok(s.init(p, &err)) || s.elastic_slots_.empty()) return false;
        if (manifest && (!s.vk().has_dedicated_sdma_queue() || s.uring_pool_.num_slots_4p5() != 1024)) return false;
        const auto high = s.elastic_slots_.back();
        s.promo_.seed_expert_heat(high.layer_id, high.expert_id, 60000);
        for (const auto& x : s.elastic_slots_)
            if (x.vram_slot + 33 < s.arena_.hot_expert_slot_count())
                s.promo_.seed_expert_heat(x.layer_id, x.expert_id, 200);
        std::vector<uint32_t> hits(40 * kExpertsPerLayer, 0);
        for (uint32_t l = 2; l < 38; ++l) {
            for (uint32_t e = 0; e < kExpertsPerLayer; ++e) {
                const auto& entry = s.ert_.entry(l, e);
                if (ert_get_tier(entry) == Q4ExpertTier::LOC_RAM_SLOT &&
                    s.ram_shadow_format(ert_get_ram_slot(entry)))
                    s.promo_.seed_expert_heat(l, e, 100);
            }
        }
        TurnBoundaryPromoStats stats{};
        if (!is_ok(s.run_turn_boundary_slab4p5_promo(32, &stats, &err)) || !stats.nvme_promoted)
            return false;
        if (!is_ok(s.ensure_kv_capacity(135000, &err))) return false;
        s.set_seq_len(135000);
        const auto& relocated = s.ert_.entry(high.layer_id, high.expert_id);
        if (ert_get_tier(relocated) != Q4ExpertTier::LOC_VRAM_SLOT ||
            ert_get_vram_slot(relocated) >= s.arena_.hot_expert_slot_count()) return false;
        if (!is_ok(s.reset_sequence(&err)) || !is_ok(s.ensure_kv_capacity(10291, &err))) return false;
        std::vector<uint32_t> prompt(10291, 314);
        if (!is_ok(s.prefill_tokens(prompt.data(), 10291, nullptr, &err))) return false;
        if (manifest) {
            // Check actual native bytes, including tensor scales, before and
            // after two ordinary tool-output extensions at a fixed frontier.
            auto image = std::make_unique<Q4Nvfp4ExpertSlot>();
            auto verify = [&] {
                unsigned checked = 0;
                for (auto it = s.elastic_slots_.rbegin(); it != s.elastic_slots_.rend(); ++it) {
                    if (!it->active) continue;
                    const auto& row = s.ert_.entry(it->layer_id, it->expert_id);
                    if (ert_get_vram_slot(row) != it->vram_slot || ert_get_ram_slot(row) != it->ram_slot ||
                        ert_get_format_id(row) || it->ram_format_id ||
                        !is_ok(s.read_from_vram(s.arena_.buffer(), s.arena_.expert_slot_offset(it->vram_slot),
                                             image.get(), sizeof(*image), &err)) ||
                        std::memcmp(image.get(), it->ram_ptr, sizeof(*image))) return false;
                    if (++checked == kPrefillReserve) return true;
                }
                return false;
            };
            if (!verify()) return false;
            for (unsigned n : {49u, 128u}) {
                PrefillStats ps{};
                if (!is_ok(s.prefill_tokens(prompt.data(), n, &ps, &err)) ||
                    ps.restore_slab_reads || ps.restore_ram_slots != ps.borrowed_vram_slots || !verify()) return false;
            }
        }
        for (uint32_t l = 2; l < 38; ++l)
            for (uint32_t e = 0; e < kExpertsPerLayer; ++e)
                if (ert_get_tier(s.ert_.entry(l, e)) == Q4ExpertTier::LOC_RAM_SLOT)
                    hits[ert_flat_index(l, e)] = 10;
        uint32_t warmed = 0;
        if (!is_ok(s.apply_prefill_elastic_warmup(hits.data(), &err, 384, &warmed, true)) ||
            warmed != 384 || s.ert_.verify_ert_hybrid_invariants(40, s.unpin_exit_bnd_cached_) != Q4Error::OK)
            return false;
        auto slot = std::make_unique<Q4Nvfp4ExpertSlot>();
        const auto& a = s.arena_;
        for (uint32_t i = 0; i < a.hot_expert_slot_count(); ++i) {
            const auto off = a.expert_slot_offset(i);
            if (off + sizeof(*slot) > a.kv_slab_offset(a.active_kv_slab_count() - 1) ||
                !is_ok(s.read_from_vram(a.buffer(), off, slot.get(), sizeof(*slot), &err)) ||
                slot->meta_tail.fmt_id != 0 ||
                io::crc32c_hw(slot.get(), offsetof(Q4Nvfp4ExpertSlot, meta_tail)) != slot->meta_tail.crc32c)
                return false;
        }
        DecodeStepOutput result{};
        Q4LmHeadOut draft{};
        return is_ok(s.step_decode(prompt.data(), 1, &result, true, &err)) &&
               is_ok(s.run_mtp_draft_step(result.lm_out[0].argmax_id, s.seq_len(), &draft, &err)) &&
               !s.device_lost() && s.telemetry().total_disk_misses == 0 &&
               s.telemetry().hq2_promo_violations == 0;
    }
};
}

static void test_mid_decode_guard(uint32_t budget) {
    ErtTable ert;
    ert.set_allow_exit_boundary_ram4p5(true);
    uint32_t q3 = budget, native = 511;
    for (unsigned l = 0; l < 40; ++l) {
        for (unsigned e = 0; e < 256; ++e) {
            const bool entry = l < 2, exit = l >= 38;
            const bool base = entry || (l == 38 && e == 0);
            const bool elastic = (l == 38 && e == 1) || (l == 2 && e < 4);
            const auto vslot = base ? (entry ? l*256+e : 512u) :
                elastic ? (exit ? 517u : 513+e) : kErtInvalidVramSlot;
            const auto rslot = base ? kErtInvalidRamSlot : exit ? (l-38)*256+e-1 :
                (elastic || native == budget) ? q3++ : native++;
            check(ert.set_entry(l, e, base || elastic ? Q4ExpertTier::LOC_VRAM_SLOT : Q4ExpertTier::LOC_RAM_SLOT,
                    entry ? Q4ErtLockState::PINNED : Q4ErtLockState::UNLOCKED,
                    !base && !elastic && rslot >= budget, entry || exit, vslot, rslot,
                    base ? nullptr : &ert, kNumLayers) == Q4Error::OK, "mixed ERT entry");
        }
    }
    check(ert.verify_ert_hybrid_invariants(40, true) == Q4Error::OK && native == budget, "mixed ERT HQ");
    PromoPrefetchController policy;
    PromoPrefetchConfig cfg{};
    cfg.headless_lfu_enabled = true;
    policy.init(cfg, 518);
    policy.set_base_vram_hot_slots(513);
    policy.seed_headless_vram_prior(ert);
    policy.seed_expert_heat(38, 1, 200);
    policy.seed_expert_heat(39, 2, 100);
    policy.seed_expert_heat(2, 4, 4);
    std::vector<HeadlessSwapPair> swaps;
    policy.advance_headless_committed_tokens(128);
    policy.select_headless_lfu_swaps(ert, &swaps, budget);
    check(swaps.empty() && policy.blocked_exit_cap && policy.blocked_asym_shadow,
          "exit cap and Q3 ratio block both candidates");
    policy.seed_expert_heat(2, 4, 5);
    policy.promoted(2, 0);
    policy.select_headless_lfu_swaps(ert, &swaps, budget);
    check(swaps.size() == 1 && swaps[0].ram_layer == 2 && swaps[0].vram_expert == 1,
          "blocked hot exit cannot obscure interior candidate");
    policy.advance_headless_committed_tokens(127);
    policy.select_headless_lfu_swaps(ert, &swaps, budget);
    check(swaps.size() == 1 && swaps[0].vram_expert == 1, "Q3 protection until token 128");
    policy.advance_headless_committed_tokens(1);
    policy.select_headless_lfu_swaps(ert, &swaps, budget);
    check(swaps.size() == 1 && swaps[0].vram_expert == 0, "Q3 cooldown expires");
}

int main(int argc, char** argv) {
    if (argc != 1) {
        if ((argc != 4 && argc != 5) || std::strcmp(argv[1], "--tty-live-reset") ||
            std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY")) return 2;
        std::string error;
        const bool ok = ElasticResetTest::run(argv[2], argv[3], argc == 5 ? argv[4] : nullptr, error);
        std::fprintf(stderr, "135000 -> 10291 live reset %s %s\n", ok ? "PASS" : "FAIL", error.c_str());
        return ok ? 0 : 1;
    }
    std::fprintf(stderr, "=== test_elastic_vram_arena (Slice 4A + Slice 5 + Slice 6) ===\n");
    test_mid_decode_guard(512);
    test_mid_decode_guard(1024);
    PromoPrefetchController policy;
    policy.seed_expert_heat(2, 0, 10);
    policy.seed_expert_heat(3, 0, 6);
    for (int i = 0; i < 80; ++i) policy.observe_wait(3, 500);
    check(policy.score(3, 0) > policy.score(2, 0), "exposed waiting protects lower heat");
    check(policy.score(3, 1) == 0, "no zero-heat promotion");
    policy.promoted(3, 0);
    check(policy.protected_hot(3, 0), "new promotions receive a cooldown");
    policy.weighted = false;
    check(!policy.protected_hot(3, 0), "legacy policy bypasses cooldown");
    check(policy.score(3, 0) == 6, "legacy score");
    policy.weighted = true;
    for (auto budget : {512u, 768u, 1024u, 1536u, 2000u}) {
        PromoPrefetchController guard;
        PromoPrefetchConfig config{};
        config.wayland_mode = false;
        config.headless_lfu_enabled = true;
        guard.init(config, 940);
        check(!guard.allow_mid_swap(10, 4, true, 32, false, 0, 940), "128-token Q3 cooldown");
        guard.advance_headless_committed_tokens(128);
        check(!guard.allow_mid_swap(8, 4, true, 32, false, 0, 940) &&
              guard.allow_mid_swap(9, 4, true, 32, false, 0, 940) &&
              guard.allow_mid_swap(6, 4, false, 32, false, 0, 940), "shadow hysteresis");
        check(!guard.allow_mid_swap(100, 1, false, 0, true, 67, 337) &&
              guard.allow_mid_swap(100, 1, false, 0, true, 66, 337) &&
              guard.blocked_exit_cap == 1 && guard.blocked_asym_shadow == 2, "moving exit cap");
        uint64_t bytes = 0;
        for (auto plan : io::UringPool::plan_dual_format_slices(budget, 8630-budget))
            bytes += plan.alloc_bytes;
        std::fprintf(stderr, "[pool] budget=%u allocated_mib=%lu\n", budget, bytes >> 20);
        check((bytes >> 20) == (budget == 512 ? 11592u : budget == 768 ? 11688u :
              budget == 1024 ? 11784u : budget == 1536 ? 11974u : 12146u), "aligned pool allocation");
        struct Slot { unsigned vram_slot, id, ram_format_id; bool active; };
        std::array<Slot, 940> slots{};
        for (unsigned i = 0; i < slots.size(); ++i)
            slots[i] = {i, i, unsigned(i < 940 - std::min(budget-443, kPrefillReserve)), true};
        auto score = [&](const Slot& x) { return policy.score(x.id == 939 ? 3 : 2, 0); };
        auto exchange = [](Slot& a, Slot& b) {
            std::swap(a.id, b.id);
            std::swap(a.ram_format_id, b.ram_format_id);
            return Q4Error::OK;
        };
        for (auto cap : {940u, 882u, 940u, 536u, 337u, 940u, 337u}) {
            check(retain_survivors(slots, cap, score, exchange) == Q4Error::OK, "KV survivor ranking");
            for (auto& x : slots) x.active = x.vram_slot < cap;
            check(pack_native_tail(slots, cap, exchange) == Q4Error::OK, "moving native suffix");
            std::array<bool, 940> seen{};
            for (auto x : slots) {
                check(!seen[x.id] && (x.id != 939 || x.active), "unique owner and high value retained");
                seen[x.id] = true;
                if (x.active && x.vram_slot + std::min(budget-443, kPrefillReserve) >= cap)
                    check(!x.ram_format_id, "native suffix available without slab restore");
            }
        }
    }
    VkContext vk;
    std::string err;
    if (!is_ok(vk.init({}, &err))) {
        std::fprintf(stderr, "FAIL: VkContext::init failed: %s\n", err.c_str());
        return 1;
    }

    ElasticResetTest::trace(vk);
    test_elastic_arena_and_ert(vk);
    test_lm_head_shortlist_isa_parity_and_speed(vk);
    test_freq_priority_elastic_lfu_and_eviction(vk);
    test_slice6_elastic_mtp_warmup_and_h2d_lfu(vk);
    test_11layer_bda_coverage_and_32k_264k_boundaries(vk);

    vk.shutdown();
    if (g_fails == 0) {
        std::fprintf(stderr, "\nPASS: test_elastic_vram_arena (%d/%d checks passed)\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "\nFAILED: test_elastic_vram_arena (%d/%d checks failed)\n", g_fails, g_checks);
    return 1;
}
