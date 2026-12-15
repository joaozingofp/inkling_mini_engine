#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"

namespace qwen4::runtime {

inline constexpr uint32_t kErtManifestLayerStart        = 2u;
inline constexpr uint32_t kErtManifestLayerEnd          = 39u; // inclusive
inline constexpr uint32_t kErtManifestNumLayers         = 38u; // L02..L39
inline constexpr uint32_t kErtManifestEntryCount        = kErtManifestNumLayers * kExpertsPerLayer; // 9,728
inline constexpr uint32_t kErtManifestExitBoundaryCount = 2u * kExpertsPerLayer;                    // 512 (L38..L39)

static_assert(kErtManifestEntryCount == 9728u);
static_assert(kErtManifestExitBoundaryCount == 512u);

struct Q4ErtManifest {
    // Flat indices (L * 256 + e), each a complete permutation of L02..L39 (length 9,728).
    std::vector<uint32_t> vram_l2_l39_priority;
    std::vector<uint32_t> ram_4p5_priority;

    // Optional parsed metadata fields.
    bool     has_ood_guard_thr      = false;
    double   ood_guard_thr          = 0.0;
    bool     has_vram_budget_l2_l39 = false;
    uint32_t vram_budget_l2_l39     = 0u;
    bool     has_ram_4p5_budget     = false;
    uint32_t ram_4p5_budget         = 0u;
};

// Parses and validates an Option C-HQ3 ERT manifest from an in-memory JSON string.
Q4Status parse_ert_manifest_json(const std::string& json_text,
                                 Q4ErtManifest* out,
                                 std::string* err = nullptr);

// Reads, parses, and validates an Option C-HQ3 ERT manifest JSON file from disk.
Q4Status load_ert_manifest_json(const std::string& path,
                                Q4ErtManifest* out,
                                std::string* err = nullptr);

} // namespace qwen4::runtime
