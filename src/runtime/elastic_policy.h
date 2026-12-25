#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include "qwen4/decode_graph_abi.h"
#include "qwen4/ert_abi.h"
#include "qwen4/hybrid_quant_guard.h"

namespace qwen4::runtime {

// MemAvailable is sampled after the embedding table and Vulkan setup.
constexpr uint64_t expert_pool_reserve_bytes(Q4RuntimeProfile profile) {
    return (profile == Q4RuntimeProfile::HEADLESS_264K ? 768ULL : 2048ULL) * 1024 * 1024;
}

inline constexpr uint32_t kMinExitBoundarySlots = 512u;

constexpr uint32_t expert_pool_slot_limit(uint64_t available, uint64_t reserve, uint32_t slots) {
    const uint64_t base = static_cast<uint64_t>(slots) * kSlot3p5Bytes;
    if (available <= reserve + base) return kMinExitBoundarySlots;
    const uint64_t extra = (available - reserve - base) / (kSlot4p5Bytes - kSlot3p5Bytes);
    return std::max<uint64_t>(kMinExitBoundarySlots, std::min<uint64_t>(extra, slots));
}

// Physical slots stay ordered, even as logical owners change.
inline constexpr uint32_t kPrefillReserve = 212;

template<class Slots, class Score, class Replace>
Q4Error retain_survivors(Slots& slots, uint32_t cap, Score score, Replace replace) {
    std::array<uint16_t, kErtEntryCount> order;
    unsigned n = 0, end = order.size();
    for (unsigned i = 0; i < slots.size(); ++i) {
        if (!slots[i].active) continue;
        order[slots[i].vram_slot < cap ? n++ : --end] = i;
    }
    if (!n || end == order.size()) return Q4Error::OK;
    auto better = [&](unsigned i, unsigned j) {
        const auto& a = slots[i];
        const auto& b = slots[j];
        if (score(a) != score(b)) return score(a) > score(b);
        if (a.ram_format_id != b.ram_format_id) return a.ram_format_id < b.ram_format_id;
        return i < j;
    };
    std::sort(order.begin(), order.begin()+n, better);
    std::sort(order.begin()+end, order.end(), better);
    while (n && end < order.size() && better(order[end], order[n-1])) {
        auto result = replace(slots[order[end++]], slots[order[--n]]);
        if (result != Q4Error::OK) return result;
    }
    return Q4Error::OK;
}

// Pack from the highest address downward so even a partial reserve covers
// the smallest borrows. The caller moves the native bytes and both owners.
template<class Slots, class Swap>
Q4Error pack_native_tail(Slots& slots, uint32_t cap, Swap exchange) {
    auto src = slots.begin();
    for (auto it = slots.rbegin(); it != slots.rend(); ++it) {
        if (it->vram_slot + kPrefillReserve < cap) break;
        if (!it->active || it->vram_slot >= cap || !it->ram_format_id) continue;
        while (src != slots.end() && src->vram_slot < it->vram_slot &&
               (!src->active || src->ram_format_id)) ++src;
        if (src == slots.end() || src->vram_slot >= it->vram_slot) break;
        auto result = exchange(*src++, *it);
        if (result != Q4Error::OK) return result;
    }
    return Q4Error::OK;
}

} // namespace qwen4::runtime
