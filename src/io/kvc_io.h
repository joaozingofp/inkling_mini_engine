#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/kvc_format.h"
#include "io/uring_pool.h"
#include "runtime/staging_ring.h"
#include "runtime/vk_context.h"

namespace qwen4::io {

// ============================================================================
// .kvc v2 Cartridge A/B Manifest I/O (7 Sections, O_DIRECT + READ_FIXED)
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §1.4, §6.1, §6.3 & #46, #47
//
// - A/B 4 KiB CRC32C headers at 0x0000 (A) and 0x1000 (B); highest valid
//   generation_seq wins on SIGKILL recovery.
// - Never registers vkMapMemory pointers with io_uring (#46): always streams
//   through UringPool's 3-stage READ_FIXED bounce buffers (3x8 MiB under
//   unlimited memlock, 3x2 MiB under stock 8 MiB ulimit -l) <-> StagingRing.
// ============================================================================

struct KvcBufferSpan {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0;
    uint64_t bytes  = 0;
};

struct KvcSaveParams {
    std::string path;
    uint8_t     model_sha256[32]{};
    uint8_t     engram_sha256[32]{};
    uint8_t     adapter_sha256[32]{};
    uint32_t    seq_len        = 0u;
    uint32_t    num_gdn_layers = kNumGdnLayers;
    uint32_t    num_qsa_layers = kNumTotalQsaLayers; // 11 (10 main + 1 MTP) or 10
    bool        allow_cow_dev  = false;

    // 7 Payload sections (VRAM spans + host token_ids)
    KvcBufferSpan              gdn_fp32_state{};  // 60.000 MiB committed S_commit
    KvcBufferSpan              gdn_conv1d{};      // 3.750 MiB committed 30L conv1d
    KvcBufferSpan              engram_conv1d{};   // 288 KiB committed L1 PLE conv1d
    const uint32_t*            token_ids = nullptr; // [seq_len]
    std::vector<KvcBufferSpan> qsa_indexer_spans; // 10 or 11 QSA layers active indexer pages
    std::vector<KvcBufferSpan> qsa_kv_spans;      // 10 or 11 QSA layers active KV pages
    KvcBufferSpan              qsa_idx_tail{};    // 24 KiB committed 11L partial-block tail
};

struct KvcLoadParams {
    std::string path;
    uint8_t     expected_model_sha256[32]{};
    uint8_t     expected_engram_sha256[32]{};
    uint8_t     expected_adapter_sha256[32]{};
    bool        verify_hashes = true;
    bool        verify_crcs   = true;
    bool        allow_cow_dev = false;

    // Destination VRAM spans & host token_ids output
    KvcBufferSpan              gdn_fp32_state{};
    KvcBufferSpan              gdn_conv1d{};
    KvcBufferSpan              engram_conv1d{};
    std::vector<uint32_t>*     out_token_ids = nullptr;
    std::vector<KvcBufferSpan> qsa_indexer_spans;
    std::vector<KvcBufferSpan> qsa_kv_spans;
    KvcBufferSpan              qsa_idx_tail{};
};

struct KvcIoStats {
    uint64_t    total_payload_bytes = 0;
    double      elapsed_ms          = 0.0;
    double      throughput_gbps     = 0.0;
    uint64_t    generation_seq      = 0;
    char        active_slot         = 'A';
    uint32_t    seq_len             = 0;
    uint32_t    num_qsa_layers      = 0;
    MemlockMode memlock_mode        = MemlockMode::STOCK_8MIB;
    size_t      bounce_stage_bytes  = 0;
};

// Streaming SSE4.2 Castagnoli CRC32C helpers (exact match to crc32c_hw).
uint32_t crc32c_update_hw(uint32_t crc_state, const void* data, size_t len) noexcept;
inline uint32_t crc32c_init_state() noexcept { return 0xFFFFFFFFu; }
inline uint32_t crc32c_finalize_state(uint32_t crc_state) noexcept { return crc_state ^ 0xFFFFFFFFu; }

// Inspects A/B manifest headers (0x0000 and 0x1000) via O_DIRECT and returns the highest valid generation.
Q4Status kvc_read_manifest(const std::string& path,
                           KvcV2ManifestHeader* out_header,
                           char* out_active_slot = nullptr,
                           bool allow_cow_dev = false,
                           std::string* err = nullptr);

// Saves all 7 sections via VRAM -> StagingRing -> UringPool bounce -> O_DIRECT pwrite,
// fdatasyncs payload, then atomically toggles A/B 4 KiB CRC32C header and fdatasyncs again.
Q4Status kvc_save_v2(const runtime::VkContext& vk,
                     const runtime::StagingRing& staging,
                     UringPool& pool,
                     const KvcSaveParams& params,
                     KvcIoStats* out_stats = nullptr,
                     std::string* err = nullptr);

// Restores all 7 sections via O_DIRECT READ_FIXED (UringPool 3x8 MiB / 3x2 MiB) -> StagingRing -> VRAM,
// verifying model/engram/adapter SHA-256 and all 7 per-section CRC32Cs.
Q4Status kvc_load_v2(const runtime::VkContext& vk,
                     const runtime::StagingRing& staging,
                     UringPool& pool,
                     const KvcLoadParams& params,
                     KvcIoStats* out_stats = nullptr,
                     std::string* err = nullptr);

} // namespace qwen4::io
