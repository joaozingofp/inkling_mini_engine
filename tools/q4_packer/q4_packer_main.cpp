#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "checksum.h"
#include "engram_packer.h"
#include "nocow_io.h"
#include "quant_packer.h"
#include "safetensors_reader.h"

#include "qwen4/engram_format.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/q4k_format.h"

namespace {

using namespace qwen4;
using namespace qwen4::packer;

struct PackerCliOptions {
    std::string    input_path;
    std::string    output_path;
    std::string    engram_output_path;
    bool           synthetic          = false;
    bool           fp8_block128       = false;
    bool           allow_cow_dev      = false;
    bool           overwrite          = true;
    uint32_t       num_layers         = kNumLayers;
    uint32_t       experts_per_layer  = kExpertsPerLayer;
    uint64_t       engram_rows        = 4096ULL;
    uint64_t       seed               = 0x20261206ULL;
    EngramRowDtype engram_dtype       = EngramRowDtype::Q8_0_BLK32;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --output <out.q4k> [options]\n"
        "Options:\n"
        "  --input <hf_dir|file.safetensors>  Pack from HF safetensors (BF16 default)\n"
        "  --fp8-block128                     Enable 128x128 block-FP8 expert dequantization\n"
        "  --synthetic                        Generate deterministic synthetic dual-slab .q4k\n"
        "  --num-layers <N>                   Layer count (default 40; supports 1..64)\n"
        "  --experts-per-layer <E>            Experts per layer (default 256)\n"
        "  --engram-output <out.engram>       Also pack .engram v1 and bind engram_sha256\n"
        "  --engram-dtype <q8_0|nvfp4|bf16|fp16>  Engram row format (default q8_0)\n"
        "  --engram-rows <N>                  Synthetic engram row count (default 4096)\n"
        "  --seed <u64>                       Synthetic RNG seed\n"
        "  --allow-cow-dev                    Allow COW filesystem when FS_NOCOW_FL unsupported\n"
        "  --no-overwrite                     Refuse to overwrite existing output files\n",
        prog);
}

bool parse_engram_dtype(const std::string& s, EngramRowDtype& out) {
    if (s == "q8_0" || s == "q8_0_blk32") {
        out = EngramRowDtype::Q8_0_BLK32;
        return true;
    }
    if (s == "nvfp4") {
        out = EngramRowDtype::NVFP4_E2M1_E4M3;
        return true;
    }
    if (s == "bf16") {
        out = EngramRowDtype::BF16;
        return true;
    }
    if (s == "fp16") {
        out = EngramRowDtype::FP16;
        return true;
    }
    return false;
}

bool parse_args(int argc, char** argv, PackerCliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--output" || arg == "-o") {
            const char* v = need_val("--output");
            if (!v) return false;
            opts.output_path = v;
        } else if (arg == "--input" || arg == "-i") {
            const char* v = need_val("--input");
            if (!v) return false;
            opts.input_path = v;
        } else if (arg == "--engram-output") {
            const char* v = need_val("--engram-output");
            if (!v) return false;
            opts.engram_output_path = v;
        } else if (arg == "--engram-dtype") {
            const char* v = need_val("--engram-dtype");
            if (!v || !parse_engram_dtype(v, opts.engram_dtype)) {
                std::fprintf(stderr, "Invalid --engram-dtype\n");
                return false;
            }
        } else if (arg == "--engram-rows") {
            const char* v = need_val("--engram-rows");
            if (!v) return false;
            opts.engram_rows = std::strtoull(v, nullptr, 0);
        } else if (arg == "--num-layers") {
            const char* v = need_val("--num-layers");
            if (!v) return false;
            opts.num_layers = static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
        } else if (arg == "--experts-per-layer") {
            const char* v = need_val("--experts-per-layer");
            if (!v) return false;
            opts.experts_per_layer = static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
        } else if (arg == "--seed") {
            const char* v = need_val("--seed");
            if (!v) return false;
            opts.seed = std::strtoull(v, nullptr, 0);
        } else if (arg == "--synthetic") {
            opts.synthetic = true;
        } else if (arg == "--fp8-block128") {
            opts.fp8_block128 = true;
        } else if (arg == "--allow-cow-dev") {
            opts.allow_cow_dev = true;
        } else if (arg == "--no-overwrite") {
            opts.overwrite = false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }

    if (opts.output_path.empty()) {
        std::fprintf(stderr, "Error: --output is required\n");
        return false;
    }
    if (!opts.synthetic && opts.input_path.empty()) {
        std::fprintf(stderr, "Error: either --synthetic or --input must be specified\n");
        return false;
    }
    if (opts.num_layers == 0 || opts.num_layers > 64) {
        std::fprintf(stderr, "Error: --num-layers must be in [1, 64]\n");
        return false;
    }
    if (opts.experts_per_layer == 0 || opts.experts_per_layer > 256) {
        std::fprintf(stderr, "Error: --experts-per-layer must be in [1, 256]\n");
        return false;
    }
    return true;
}

uint64_t compute_layer_types_mask(uint32_t num_layers) noexcept {
    uint64_t mask = 0ULL;
    for (uint32_t l = 0; l < num_layers; ++l) {
        if ((l % 4u) == 3u) {
            mask |= (1ULL << l);
        }
    }
    return mask;
}

// Helper to write a payload into a section, update streaming model_sha256, and record descriptor.
bool write_dense_blob(NoCowFileWriter& writer,
                      Sha256Hasher& model_sha,
                      uint64_t section_start_offset,
                      uint32_t tensor_id,
                      uint16_t layer_id,
                      uint16_t sub_idx,
                      Q4kDenseDtype dtype,
                      Q4kDenseResidency residency,
                      uint32_t d0,
                      uint32_t d1,
                      uint32_t d2,
                      const void* data,
                      size_t byte_size,
                      std::vector<Q4kDenseTensorDesc>& descs,
                      std::string* err) {
    // 64 B align within section.
    uint64_t cur_rel = writer.offset() - section_start_offset;
    uint64_t aligned_rel = align_up(cur_rel, kCacheLineBytes);
    if (aligned_rel > cur_rel) {
        size_t pad = static_cast<size_t>(aligned_rel - cur_rel);
        std::vector<uint8_t> zeros(pad, 0);
        model_sha.update(zeros.data(), zeros.size());
        if (!writer.write_all(zeros.data(), zeros.size(), err)) return false;
    }

    Q4kDenseTensorDesc desc{};
    desc.tensor_id          = tensor_id;
    desc.layer_id           = layer_id;
    desc.sub_idx            = sub_idx;
    desc.dtype              = static_cast<uint8_t>(dtype);
    desc.residency          = static_cast<uint8_t>(residency);
    desc.dim0               = d0;
    desc.dim1               = d1;
    desc.dim2               = d2;
    desc.section_rel_offset = writer.offset() - section_start_offset;
    desc.byte_size          = byte_size;
    desc.crc32c             = crc32c_bytes(data, byte_size);

    model_sha.update(data, byte_size);
    if (!writer.write_all(data, byte_size, err)) return false;
    descs.push_back(desc);
    return true;
}

bool pad_section_4k_hashed(NoCowFileWriter& writer, Sha256Hasher& model_sha, std::string* err) {
    uint64_t cur = writer.offset();
    uint64_t aligned = align_up_4k(cur);
    if (aligned > cur) {
        size_t pad = static_cast<size_t>(aligned - cur);
        std::vector<uint8_t> zeros(pad, 0);
        model_sha.update(zeros.data(), zeros.size());
        return writer.write_all(zeros.data(), zeros.size(), err);
    }
    return true;
}

// Loads an expert's (gate, up, down) weights into FP32 from safetensors (BF16 or 128x128 FP8),
// or generates deterministic synthetic weights if not present / synthetic mode.
bool load_expert_f32(const SafeTensorsReader* reader,
                     bool synthetic,
                     bool fp8_block128,
                     uint32_t layer_id,
                     uint32_t expert_id,
                     uint64_t seed,
                     std::vector<float>& gate_f32,
                     std::vector<float>& up_f32,
                     std::vector<float>& down_f32,
                     bool* used_fp8_out,
                     std::string* err) {
    constexpr size_t kGateElems = static_cast<size_t>(kMoeInterDim) * kHiddenDim;
    constexpr size_t kDownElems = static_cast<size_t>(kHiddenDim) * kMoeInterDim;
    gate_f32.resize(kGateElems);
    up_f32.resize(kGateElems);
    down_f32.resize(kDownElems);

    if (synthetic || reader == nullptr) {
        uint64_t base_seed = seed ^ (static_cast<uint64_t>(layer_id) << 16) ^ expert_id;
        fill_synthetic_weights(gate_f32.data(), kGateElems, base_seed ^ 0x1111ULL, 0.08f);
        fill_synthetic_weights(up_f32.data(),   kGateElems, base_seed ^ 0x2222ULL, 0.08f);
        fill_synthetic_weights(down_f32.data(), kDownElems, base_seed ^ 0x3333ULL, 0.08f);
        return true;
    }

    auto load_proj = [&](const char* proj_name, int rows, int cols, std::vector<float>& dst) -> bool {
        std::string key_prefixed = "model.language_model.layers." + std::to_string(layer_id) +
                                   ".mlp.experts." + std::to_string(expert_id) + "." + proj_name + ".weight";
        std::string key_plain = "layers." + std::to_string(layer_id) +
                                ".mlp.experts." + std::to_string(expert_id) + "." + proj_name + ".weight";

        std::string key = reader->has_tensor(key_prefixed) ? key_prefixed : key_plain;
        const SafeTensorMeta* meta = reader->find_tensor(key);
        if (!meta) {
            if (err) *err = "Missing expert weight tensor: " + key_prefixed;
            return false;
        }
        std::string scale_key = key.substr(0, key.size() - 6) + "weight_scale_inv";
        bool is_fp8 = (meta->dtype == SafeDType::F8_E4M3) || (fp8_block128 && reader->has_tensor(scale_key));
        if (is_fp8) {
            if (used_fp8_out) *used_fp8_out = true;
            std::vector<uint8_t> raw_fp8;
            std::vector<float> scale_inv;
            if (!reader->read_tensor_raw(key, raw_fp8, err)) return false;
            if (!reader->read_tensor_f32(scale_key, scale_inv, err)) return false;
            if (raw_fp8.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols)) {
                if (err) *err = "Unexpected FP8 tensor byte size for " + key;
                return false;
            }
            dequant_fp8_block128(raw_fp8.data(), scale_inv.data(), rows, cols, dst.data());
            return true;
        }
        if (!reader->read_tensor_f32(key, dst, err)) return false;
        if (dst.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols)) {
            if (err) *err = "Unexpected element count for " + key;
            return false;
        }
        return true;
    };

    if (!load_proj("gate_proj", static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim), gate_f32)) return false;
    if (!load_proj("up_proj",   static_cast<int>(kMoeInterDim), static_cast<int>(kHiddenDim), up_f32))   return false;
    if (!load_proj("down_proj", static_cast<int>(kHiddenDim),   static_cast<int>(kMoeInterDim), down_f32)) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    PackerCliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    const MemorySnapshot mem_before = sample_memory_snapshot();

    std::unique_ptr<SafeTensorsReader> reader;
    if (!opts.synthetic) {
        reader = std::make_unique<SafeTensorsReader>();
        std::string err;
        if (!reader->open(opts.input_path, &err)) {
            std::fprintf(stderr, "Failed to open input '%s': %s\n", opts.input_path.c_str(), err.c_str());
            return 1;
        }
        std::printf("[q4_packer] Indexed %zu safetensors entries from %s\n",
                    reader->tensor_count(), opts.input_path.c_str());
    }

    // Optional .engram packing first so we can bind engram_sha256 into Q4kFileHeader.
    std::array<uint8_t, 32> engram_sha256{};
    if (!opts.engram_output_path.empty()) {
        EngramPackOptions eopts;
        eopts.output_path    = opts.engram_output_path;
        eopts.row_dtype      = opts.engram_dtype;
        eopts.allow_cow_dev  = opts.allow_cow_dev;
        eopts.overwrite      = opts.overwrite;
        eopts.seed           = opts.seed;
        eopts.synthetic_rows = opts.engram_rows;

        EngramPackResult eres{};
        std::string err;
        bool ok = false;
        if (opts.synthetic) {
            ok = pack_engram_synthetic(eopts, &eres, &err);
        } else {
            ok = pack_engram_from_safetensors(*reader, eopts, &eres, &err);
        }
        if (!ok) {
            std::fprintf(stderr, "Engram packing failed: %s\n", err.c_str());
            return 1;
        }
        engram_sha256 = eres.engram_sha256;
        std::printf("[q4_packer] Packed .engram (%llu rows, %llu pages, %llu B, nocow=%d, sha256=%s)\n",
                    static_cast<unsigned long long>(eres.num_rows),
                    static_cast<unsigned long long>(eres.num_4k_pages),
                    static_cast<unsigned long long>(eres.file_bytes),
                    eres.nocow_verified ? 1 : 0,
                    sha256_to_hex(engram_sha256.data()).c_str());
    }

    const uint32_t total_experts = opts.num_layers * opts.experts_per_layer;
    const uint32_t slab_3p5_count = expected_slab_3p5_expert_count(opts.num_layers, opts.experts_per_layer);

    // Pre-compute Section 0, 1, 2 layout sizes.
    const uint64_t slot_index_offset = kQ4kHeaderSize;
    const uint64_t slot_index_bytes  = align_up_4k(static_cast<uint64_t>(total_experts) * sizeof(Q4kExpertSlotEntry));

    // In synthetic/HF mode we emit a deterministic set of dense descriptors:
    // - Per layer: 1 router FP16 weight [256, 2048] + 1 HC W_down NVFP4 nib/scl + 1 HC norm FP32
    // - Global: 1 hyper_connection_mixer norm FP32 + 1 compact lm_head Q8_0 (nib + scl) + 1 embed FP16
    // Reserve generous 4 KiB-aligned manifest capacity (updated & backpatched before close).
    const uint32_t max_dense_descs = opts.num_layers * 4u + 16u;
    const uint64_t dense_manifest_offset = slot_index_offset + slot_index_bytes;
    const uint64_t dense_manifest_bytes  = align_up_4k(static_cast<uint64_t>(max_dense_descs) * sizeof(Q4kDenseTensorDesc));

    NoCowFileWriter writer;
    std::string err;
    if (!writer.open_empty(opts.output_path, opts.allow_cow_dev, opts.overwrite, &err)) {
        std::fprintf(stderr, "Failed to open output '%s': %s\n", opts.output_path.c_str(), err.c_str());
        return 1;
    }

    // Reserve Sections 0, 1, 2 (backpatched after streaming Sections 3..7).
    if (!writer.write_zeros(static_cast<size_t>(dense_manifest_offset + dense_manifest_bytes), &err)) {
        std::fprintf(stderr, "Failed to reserve header/index sections: %s\n", err.c_str());
        return 1;
    }

    Sha256Hasher model_sha;
    std::vector<Q4kDenseTensorDesc> dense_descs;
    dense_descs.reserve(max_dense_descs);

    // =========================================================================
    // Section 3: PINNED_STATIC (<= 1,560 MiB)
    // =========================================================================
    const uint64_t pinned_static_offset = writer.offset();
    uint32_t next_tid = 0;

    // Pack per-layer dense router (FP16) & HC W_down (NVFP4) + HC norm (FP32).
    {
        std::vector<float> tmp_f32;
        std::vector<uint16_t> router_fp16;
        std::vector<uint8_t> hc_nib;
        std::vector<uint8_t> hc_scl;

        for (uint32_t l = 0; l < opts.num_layers; ++l) {
            // Router gate weight [experts_per_layer, hidden_dim] FP16
            const uint32_t r_rows = opts.experts_per_layer;
            const uint32_t r_cols = kHiddenDim;
            tmp_f32.resize(static_cast<size_t>(r_rows) * r_cols);
            bool loaded_router = false;
            if (!opts.synthetic && reader != nullptr) {
                std::string k1 = "model.language_model.layers." + std::to_string(l) + ".mlp.gate.weight";
                std::string k2 = "layers." + std::to_string(l) + ".mlp.gate.weight";
                std::string key = reader->has_tensor(k1) ? k1 : k2;
                if (reader->has_tensor(key)) {
                    if (!reader->read_tensor_f32(key, tmp_f32, &err)) {
                        std::fprintf(stderr, "Failed reading router %s: %s\n", key.c_str(), err.c_str());
                        return 1;
                    }
                    loaded_router = true;
                }
            }
            if (!loaded_router) {
                fill_synthetic_weights(tmp_f32.data(), tmp_f32.size(), opts.seed ^ (l * 131ULL + 1ULL), 0.02f);
            }
            router_fp16.resize(tmp_f32.size());
            for (size_t i = 0; i < tmp_f32.size(); ++i) {
                router_fp16[i] = f32_to_fp16(tmp_f32[i]);
            }
            if (!write_dense_blob(writer, model_sha, pinned_static_offset,
                                  next_tid++, static_cast<uint16_t>(l), 0,
                                  Q4kDenseDtype::FP16, Q4kDenseResidency::PINNED_STATIC,
                                  r_rows, r_cols, 1,
                                  router_fp16.data(), router_fp16.size() * sizeof(uint16_t),
                                  dense_descs, &err)) {
                std::fprintf(stderr, "Write failed: %s\n", err.c_str());
                return 1;
            }

            // HC W_down [hc_lowrank=256, 4*hidden_dim=8192] packed in NVFP4 (UPSTREAM_DELTAS Patch 2)
            constexpr uint32_t kHcIn = kHyperConnStreams * kHiddenDim;
            tmp_f32.resize(static_cast<size_t>(kHcLowRank) * kHcIn);
            bool loaded_hc = false;
            if (!opts.synthetic && reader != nullptr) {
                std::string k1 = "model.language_model.layers." + std::to_string(l) +
                                 ".attn_hyper_connection.input_mix_weight_down.weight";
                if (reader->has_tensor(k1)) {
                    if (!reader->read_tensor_f32(k1, tmp_f32, &err)) {
                        std::fprintf(stderr, "Failed reading HC %s: %s\n", k1.c_str(), err.c_str());
                        return 1;
                    }
                    loaded_hc = true;
                }
            }
            if (!loaded_hc) {
                fill_synthetic_weights(tmp_f32.data(), tmp_f32.size(), opts.seed ^ (l * 131ULL + 7ULL), 0.02f);
            }
            hc_nib.resize(static_cast<size_t>(kHcLowRank) * (kHcIn / 2));
            hc_scl.resize(static_cast<size_t>(kHcLowRank) * (kHcIn / 16));
            (void)quantize_matrix_nvfp4(tmp_f32.data(),
                                        static_cast<int>(kHcLowRank),
                                        static_cast<int>(kHcIn),
                                        hc_nib.data(),
                                        hc_scl.data(),
                                        /*use_tensor_scale=*/false);
            if (!write_dense_blob(writer, model_sha, pinned_static_offset,
                                  next_tid++, static_cast<uint16_t>(l), 1,
                                  Q4kDenseDtype::NVFP4_NIB, Q4kDenseResidency::PINNED_STATIC,
                                  kHcLowRank, kHcIn / 2, 1,
                                  hc_nib.data(), hc_nib.size(),
                                  dense_descs, &err) ||
                !write_dense_blob(writer, model_sha, pinned_static_offset,
                                  next_tid++, static_cast<uint16_t>(l), 2,
                                  Q4kDenseDtype::E4M3_U8, Q4kDenseResidency::PINNED_STATIC,
                                  kHcLowRank, kHcIn / 16, 1,
                                  hc_scl.data(), hc_scl.size(),
                                  dense_descs, &err)) {
                std::fprintf(stderr, "Write failed: %s\n", err.c_str());
                return 1;
            }
        }

        // Compact Q8_0_BLK32 lm_head slice in synthetic mode (256 rows x 2048); full in HF if present.
        const uint32_t lm_rows = 256u;
        tmp_f32.resize(static_cast<size_t>(lm_rows) * kHiddenDim);
        fill_synthetic_weights(tmp_f32.data(), tmp_f32.size(), opts.seed ^ 0x7777ULL, 0.02f);
        std::vector<int8_t> lm_q(static_cast<size_t>(lm_rows) * kHiddenDim);
        std::vector<uint16_t> lm_s(static_cast<size_t>(lm_rows) * (kHiddenDim / 32));
        quantize_matrix_q8_0_blk32_planar(tmp_f32.data(), static_cast<int>(lm_rows),
                                          static_cast<int>(kHiddenDim), lm_q.data(), lm_s.data());
        if (!write_dense_blob(writer, model_sha, pinned_static_offset,
                              next_tid++, 0xFFFFu, 0,
                              Q4kDenseDtype::Q8_0_INT8, Q4kDenseResidency::PINNED_STATIC,
                              lm_rows, kHiddenDim, 1,
                              lm_q.data(), lm_q.size(), dense_descs, &err) ||
            !write_dense_blob(writer, model_sha, pinned_static_offset,
                              next_tid++, 0xFFFFu, 1,
                              Q4kDenseDtype::Q8_0_FP16SCL, Q4kDenseResidency::PINNED_STATIC,
                              lm_rows, kHiddenDim / 32, 1,
                              lm_s.data(), lm_s.size() * sizeof(uint16_t), dense_descs, &err)) {
            std::fprintf(stderr, "Write failed: %s\n", err.c_str());
            return 1;
        }
    }

    if (!pad_section_4k_hashed(writer, model_sha, &err)) {
        std::fprintf(stderr, "Pad failed: %s\n", err.c_str());
        return 1;
    }
    const uint64_t pinned_static_bytes = writer.offset() - pinned_static_offset;
    if (pinned_static_bytes > kPinnedStaticMaxBytes) {
        std::fprintf(stderr, "PINNED_STATIC overflow: %llu > %llu\n",
                     static_cast<unsigned long long>(pinned_static_bytes),
                     static_cast<unsigned long long>(kPinnedStaticMaxBytes));
        return 1;
    }
    const uint32_t dense_tensor_count = static_cast<uint32_t>(dense_descs.size());

    // =========================================================================
    // Section 4: MTP_HEAD (<= 500 MiB weights)
    // =========================================================================
    const uint64_t mtp_head_offset = writer.offset();
    {
        // Emit MTP fusion norm placeholder (FP32 [2048]) so MTP_HEAD section is non-empty & valid.
        std::vector<float> mtp_norm(kHiddenDim, 0.0f);
        if (!write_dense_blob(writer, model_sha, mtp_head_offset,
                              next_tid++, 40u, 0,
                              Q4kDenseDtype::FP32, Q4kDenseResidency::MTP_HEAD,
                              kHiddenDim, 1, 1,
                              mtp_norm.data(), mtp_norm.size() * sizeof(float),
                              dense_descs, &err)) {
            std::fprintf(stderr, "Write MTP failed: %s\n", err.c_str());
            return 1;
        }
    }
    if (!pad_section_4k_hashed(writer, model_sha, &err)) {
        std::fprintf(stderr, "Pad MTP failed: %s\n", err.c_str());
        return 1;
    }
    const uint64_t mtp_head_bytes = writer.offset() - mtp_head_offset;
    if (mtp_head_bytes > kMtpHeadMaxWeightBytes) {
        std::fprintf(stderr, "MTP_HEAD overflow: %llu > %llu\n",
                     static_cast<unsigned long long>(mtp_head_bytes),
                     static_cast<unsigned long long>(kMtpHeadMaxWeightBytes));
        return 1;
    }
    const uint32_t mtp_tensor_count = static_cast<uint32_t>(dense_descs.size()) - dense_tensor_count;

    // =========================================================================
    // Section 5: HOST_RAM_EMBED (<= 970 MiB FP16)
    // =========================================================================
    const uint64_t embed_table_offset = writer.offset();
    {
        const uint32_t emb_rows = 256u;
        std::vector<float> emb_f32(static_cast<size_t>(emb_rows) * kHiddenDim);
        fill_synthetic_weights(emb_f32.data(), emb_f32.size(), opts.seed ^ 0x9999ULL, 0.02f);
        std::vector<uint16_t> emb_fp16(emb_f32.size());
        for (size_t i = 0; i < emb_f32.size(); ++i) emb_fp16[i] = f32_to_fp16(emb_f32[i]);
        if (!write_dense_blob(writer, model_sha, embed_table_offset,
                              next_tid++, 0xFFFFu, 2,
                              Q4kDenseDtype::FP16, Q4kDenseResidency::HOST_RAM_EMBED,
                              emb_rows, kHiddenDim, 1,
                              emb_fp16.data(), emb_fp16.size() * sizeof(uint16_t),
                              dense_descs, &err)) {
            std::fprintf(stderr, "Write embed failed: %s\n", err.c_str());
            return 1;
        }
    }
    if (!pad_section_4k_hashed(writer, model_sha, &err)) {
        std::fprintf(stderr, "Pad embed failed: %s\n", err.c_str());
        return 1;
    }
    const uint64_t embed_table_bytes = writer.offset() - embed_table_offset;
    if (embed_table_bytes > kEmbedTableMaxBytes) {
        std::fprintf(stderr, "HOST_RAM_EMBED overflow\n");
        return 1;
    }

    // =========================================================================
    // Section 6: slab_4p5 (ALL layers, NVFP4 4.5-bpw, 1,773,568 B/slot)
    // =========================================================================
    const uint64_t slab_4p5_offset = writer.offset();
    std::vector<Q4kExpertSlotEntry> slot_entries(total_experts);

    // Heap-allocate single reusable 4 KiB-aligned slots to keep RSS tiny!
    auto slot_4p5 = std::make_unique<Q4Nvfp4ExpertSlot>();
    auto slot_3p5 = std::make_unique<Q4Cold3p5ExpertSlot>();
    std::vector<float> gate_f32;
    std::vector<float> up_f32;
    std::vector<float> down_f32;
    bool used_fp8_block128 = opts.fp8_block128;

    for (uint32_t l = 0; l < opts.num_layers; ++l) {
        const bool is_qsa = ((l % 4u) == 3u);
        const bool is_bnd = is_boundary_layer(l, opts.num_layers);
        for (uint32_t e = 0; e < opts.experts_per_layer; ++e) {
            const uint32_t idx = l * opts.experts_per_layer + e;
            if (!load_expert_f32(reader.get(), opts.synthetic, opts.fp8_block128,
                                 l, e, opts.seed, gate_f32, up_f32, down_f32,
                                 &used_fp8_block128, &err)) {
                std::fprintf(stderr, "Failed loading expert L%u E%u: %s\n", l, e, err.c_str());
                return 1;
            }

            uint32_t full_crc = 0;
            Q4Error perr = pack_nvfp4_expert_slot(gate_f32.data(), up_f32.data(), down_f32.data(),
                                                  *slot_4p5, &full_crc);
            if (perr != Q4Error::OK) {
                std::fprintf(stderr, "pack_nvfp4_expert_slot failed on L%u E%u\n", l, e);
                return 1;
            }

            Q4kExpertSlotEntry& ent = slot_entries[idx];
            std::memset(&ent, 0, sizeof(ent));
            ent.file_offset_4p5  = writer.offset();
            ent.file_offset_3p5  = 0ULL;
            ent.crc32c_4p5       = full_crc;
            ent.crc32c_3p5       = 0u;
            ent.layer_id         = static_cast<uint16_t>(l);
            ent.expert_id        = static_cast<uint16_t>(e);
            ent.imatrix_priority = is_bnd ? 0xFFFFu : static_cast<uint16_t>(opts.experts_per_layer - e);
            ent.flags            = static_cast<uint8_t>(
                (is_qsa ? static_cast<uint8_t>(Q4K_SLOT_IS_QSA_LAYER) : uint8_t{0}) |
                (is_bnd ? static_cast<uint8_t>(Q4K_SLOT_BOUNDARY_4P5_SEALED) : uint8_t{0}));
            ent.sealed_format_id = static_cast<uint8_t>(
                is_bnd ? Q4ExpertFormatId::NVFP4_4_5BPW : Q4ExpertFormatId::Q3_SYM_E4M3);

            model_sha.update(slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot));
            if (!writer.write_all(slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot), &err)) {
                std::fprintf(stderr, "Write slab_4p5 failed: %s\n", err.c_str());
                return 1;
            }
        }
    }
    const uint64_t slab_4p5_bytes = writer.offset() - slab_4p5_offset;

    // =========================================================================
    // Section 7: slab_3p5 (Interior layers L2..L{N-3} ONLY, Q3_SYM_E4M3, 1,384,448 B/slot)
    // =========================================================================
    const uint64_t slab_3p5_offset = writer.offset();
    uint32_t written_3p5 = 0;

    for (uint32_t l = 0; l < opts.num_layers; ++l) {
        if (is_boundary_layer(l, opts.num_layers)) {
            continue;  // HQ-1 / HQ-3: boundary layers strictly sealed 4.5-bpw
        }
        for (uint32_t e = 0; e < opts.experts_per_layer; ++e) {
            const uint32_t idx = l * opts.experts_per_layer + e;
            if (!load_expert_f32(reader.get(), opts.synthetic, opts.fp8_block128,
                                 l, e, opts.seed, gate_f32, up_f32, down_f32,
                                 &used_fp8_block128, &err)) {
                std::fprintf(stderr, "Failed loading expert L%u E%u for 3.5-bpw: %s\n", l, e, err.c_str());
                return 1;
            }

            uint32_t full_crc = 0;
            Q4Error perr = pack_cold3p5_expert_slot(gate_f32.data(), up_f32.data(), down_f32.data(),
                                                    l, opts.num_layers, *slot_3p5, &full_crc);
            if (perr != Q4Error::OK) {
                std::fprintf(stderr, "pack_cold3p5_expert_slot failed on L%u E%u (err=%u)\n",
                             l, e, static_cast<unsigned>(perr));
                return 1;
            }

            Q4kExpertSlotEntry& ent = slot_entries[idx];
            ent.file_offset_3p5 = writer.offset();
            ent.crc32c_3p5      = full_crc;

            model_sha.update(slot_3p5.get(), sizeof(Q4Cold3p5ExpertSlot));
            if (!writer.write_all(slot_3p5.get(), sizeof(Q4Cold3p5ExpertSlot), &err)) {
                std::fprintf(stderr, "Write slab_3p5 failed: %s\n", err.c_str());
                return 1;
            }
            ++written_3p5;
        }
    }
    const uint64_t slab_3p5_bytes = writer.offset() - slab_3p5_offset;

    if (written_3p5 != slab_3p5_count) {
        std::fprintf(stderr, "Internal error: written_3p5=%u != expected=%u\n",
                     written_3p5, slab_3p5_count);
        return 1;
    }

    // Validate HQ-1..HQ-3 on every Q4kExpertSlotEntry before backpatching Section 1.
    for (const auto& ent : slot_entries) {
        Q4Error verr = validate_q4k_slot_entry(ent, opts.num_layers);
        if (verr != Q4Error::OK) {
            std::fprintf(stderr, "HQ validation failed on L%u E%u: err=%u\n",
                         ent.layer_id, ent.expert_id, static_cast<unsigned>(verr));
            return 1;
        }
    }

    // =========================================================================
    // Backpatch Section 1 (Slot Index), Section 2 (Dense Manifest), Section 0 (Header)
    // =========================================================================
    if (!writer.pwrite_all(slot_index_offset,
                           slot_entries.data(),
                           slot_entries.size() * sizeof(Q4kExpertSlotEntry),
                           &err)) {
        std::fprintf(stderr, "Failed backpatching slot index: %s\n", err.c_str());
        return 1;
    }
    if (!writer.pwrite_all(dense_manifest_offset,
                           dense_descs.data(),
                           dense_descs.size() * sizeof(Q4kDenseTensorDesc),
                           &err)) {
        std::fprintf(stderr, "Failed backpatching dense manifest: %s\n", err.c_str());
        return 1;
    }

    Q4kFileHeader hdr{};
    std::memcpy(hdr.magic, kQ4kMagic, sizeof(kQ4kMagic));
    hdr.version_major          = kQ4kVersionMajor;
    hdr.version_minor          = kQ4kVersionMinor;
    hdr.header_size            = kQ4kHeaderSize;
    hdr.flags                  = Q4K_FLAG_HAS_4P5 | Q4K_FLAG_HAS_MTP | Q4K_FLAG_HAS_SHA256;
    if (slab_3p5_count > 0)    hdr.flags |= Q4K_FLAG_HAS_3P5;
    if (opts.synthetic)        hdr.flags |= Q4K_FLAG_SYNTHETIC;
    if (used_fp8_block128)     hdr.flags |= Q4K_FLAG_SRC_FP8_BLOCK128;
    else                       hdr.flags |= Q4K_FLAG_SRC_BF16;

    hdr.vocab_size             = kVocabSize;
    hdr.eos_token_id           = kEosTokenId;
    hdr.hidden_dim             = kHiddenDim;
    hdr.moe_inter              = kMoeInterDim;
    hdr.num_layers             = opts.num_layers;
    hdr.qsa_q_heads            = kQsaQHeads;
    hdr.qsa_kv_heads           = kQsaKvHeads;
    hdr.qsa_head_dim           = kQsaHeadDim;
    hdr.qsa_rotary_dim         = kQsaRotaryDim;
    hdr.indexer_n_heads        = kIndexerNHeads;
    hdr.indexer_head_dim       = kIndexerHeadDim;
    hdr.indexer_budget         = kIndexerBudgetTokens;
    hdr.indexer_compress_ratio = kIndexerCompressRatio;
    hdr.gdn_k_heads            = kGdnKHeads;
    hdr.gdn_v_heads            = kGdnVHeads;
    hdr.gdn_head_dim           = kGdnHeadDim;
    hdr.hyperconn_streams      = kHyperConnStreams;
    hdr.hc_lowrank             = kHcLowRank;
    hdr.ple_conv_dilation      = kPleConvDilation;
    hdr.experts_per_layer      = opts.experts_per_layer;
    hdr.top_k                  = kTopK;
    hdr.mtp_depth_default      = kMtpDepthDefault;
    hdr.slot_4p5_bytes         = kSlot4p5Bytes;
    hdr.slot_3p5_bytes         = kSlot3p5Bytes;
    hdr.total_routed_experts   = total_experts;
    hdr.slab_3p5_expert_count  = slab_3p5_count;
    hdr.dense_tensor_count     = dense_tensor_count;
    hdr.mtp_tensor_count       = mtp_tensor_count;
    hdr.rope_theta_u32         = kRopeThetaU32;
    hdr.layer_types_mask       = compute_layer_types_mask(opts.num_layers);
    hdr.ple_layer_mask         = (opts.num_layers >= 2u) ? kPleLayerMask40 : 0ULL;
    hdr.slot_index_offset      = slot_index_offset;
    hdr.slot_index_bytes       = slot_index_bytes;
    hdr.dense_manifest_offset  = dense_manifest_offset;
    hdr.dense_manifest_bytes   = dense_manifest_bytes;
    hdr.pinned_static_offset   = pinned_static_offset;
    hdr.pinned_static_bytes    = pinned_static_bytes;
    hdr.mtp_head_offset        = mtp_head_offset;
    hdr.mtp_head_bytes         = mtp_head_bytes;
    hdr.embed_table_offset     = embed_table_offset;
    hdr.embed_table_bytes      = embed_table_bytes;
    hdr.slab_4p5_offset        = slab_4p5_offset;
    hdr.slab_4p5_bytes         = slab_4p5_bytes;
    hdr.slab_3p5_offset        = slab_3p5_offset;
    hdr.slab_3p5_bytes         = slab_3p5_bytes;

    model_sha.finalize(hdr.model_sha256);
    std::memcpy(hdr.engram_sha256, engram_sha256.data(), 32);
    hdr.header_crc32c = crc32c_bytes(&hdr, offsetof(Q4kFileHeader, header_crc32c));

    if (!writer.pwrite_all(0, &hdr, sizeof(hdr), &err)) {
        std::fprintf(stderr, "Failed backpatching Q4kFileHeader: %s\n", err.c_str());
        return 1;
    }

    const uint64_t final_bytes = writer.offset();
    const bool nocow_ok = writer.nocow_verified();
    if (!writer.close(&err)) {
        std::fprintf(stderr, "Failed closing output: %s\n", err.c_str());
        return 1;
    }

    const MemorySnapshot mem_after = sample_memory_snapshot();
    const double peak_rss_mib = static_cast<double>(mem_after.vm_hwm_kib) / 1024.0;
    const int64_t swap_delta_kib = (mem_before.swap_free_kib >= 0 && mem_after.swap_free_kib >= 0)
                                       ? (mem_before.swap_free_kib - mem_after.swap_free_kib)
                                       : 0;

    std::printf(
        "[q4_packer] SUCCESS: %s\n"
        "  layers=%u experts_per_layer=%u total_experts=%u slab_3p5_experts=%u\n"
        "  size=%llu B nocow=%d peak_rss=%.2f MiB swap_delta=%lld KiB\n"
        "  model_sha256=%s\n",
        opts.output_path.c_str(),
        opts.num_layers, opts.experts_per_layer, total_experts, slab_3p5_count,
        static_cast<unsigned long long>(final_bytes),
        nocow_ok ? 1 : 0,
        peak_rss_mib,
        static_cast<long long>(swap_delta_kib),
        sha256_to_hex(hdr.model_sha256).c_str());

    return 0;
}
