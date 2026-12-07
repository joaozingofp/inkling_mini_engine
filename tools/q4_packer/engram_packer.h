#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "qwen4/engram_format.h"
#include "safetensors_reader.h"

namespace qwen4::packer {

struct EngramPackOptions {
    std::string    output_path;
    EngramRowDtype row_dtype      = EngramRowDtype::Q8_0_BLK32;
    bool           allow_cow_dev  = false;
    bool           overwrite      = true;
    uint64_t       seed           = 0x20261206ULL;
    uint64_t       synthetic_rows = 4096ULL;  // used only in synthetic mode
    uint32_t       threads        = 1u;
    std::array<uint8_t, 32> model_sha256{};
};

struct EngramPackResult {
    uint64_t num_rows          = 0;
    uint64_t num_4k_pages      = 0;
    uint64_t file_bytes        = 0;
    bool     nocow_verified    = false;
    std::array<uint8_t, 32> engram_sha256{};
    uint32_t header_crc32c     = 0;
};

// Computes the 16 upstream Qwen4 prime-mod head vocab sizes (> 9,999,999) and offsets.
void fill_default_engram_hash_tables(uint64_t num_rows,
                                     uint64_t hash_base[16],
                                     uint64_t hash_size[16],
                                     uint64_t hash_p1[16],
                                     uint64_t hash_p2[16],
                                     uint64_t hash_p3[8],
                                     uint64_t hash_salt[16]) noexcept;

// Packs layers.1.ple.ple_embedding.ngram_embedding.shard_0..127 from HF safetensors
// into .engram v1 (streaming <= 64 MiB RSS, FS_NOCOW_FL before byte 0).
bool pack_engram_from_safetensors(const SafeTensorsReader& reader,
                                  const EngramPackOptions& opts,
                                  EngramPackResult* out_result,
                                  std::string* err);

// Packs a deterministic synthetic .engram v1 file (FS_NOCOW_FL before byte 0).
bool pack_engram_synthetic(const EngramPackOptions& opts,
                           EngramPackResult* out_result,
                           std::string* err);

}  // namespace qwen4::packer
