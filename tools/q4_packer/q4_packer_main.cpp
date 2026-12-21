#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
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
    std::string    existing_engram_path;
    std::string    graft_mtp_dir;
    std::string    restore_mtp_path;
    std::string    target_q4k_path;
    std::string    backup_out_path;
    bool           force_backup          = false;
    bool           synthetic             = false;
    bool           fp8_block128          = false;
    bool           dense_q8              = false;
    bool           slab_mse_clip         = false;
    bool           slab_mse_clip_set     = false;
    bool           allow_cow_dev         = false;
    bool           overwrite             = true;
    uint32_t       num_layers            = kNumLayers;
    uint32_t       experts_per_layer     = kExpertsPerLayer;
    uint32_t       threads               = 1u;
    bool           threads_set           = false;
    uint64_t       engram_rows           = 4096ULL;
    uint64_t       seed                  = 0x20261206ULL;
    EngramRowDtype engram_dtype          = EngramRowDtype::Q8_0_BLK32;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --output <out.q4k> [options]\n"
        "   or: %s --graft-mtp <mtp_shards_dir> --target-q4k <path.q4k> --backup-out <mtp_orig.bak> [--force-backup]\n"
        "   or: %s --restore-mtp <mtp_orig.bak> --target-q4k <path.q4k>\n"
        "Options:\n"
        "  --input <hf_dir|file.safetensors>  Pack from HF safetensors (BF16 default)\n"
        "  --fp8-block128                     Enable 128x128 block-FP8 expert dequantization\n"
        "  --dense-q8                         Pack all PINNED_STATIC 2D dense matrices as planar Q8_0_BLK32\n"
        "  --slab-mse-clip / --4o6-mse        Enable 4/6+MSE (slab_4p5 + MTP) & 7-pt MSE (slab_3p5) scale search\n"
        "  --no-slab-mse-clip                 Disable 4/6+MSE search (for --graft-mtp override)\n"
        "  --graft-mtp <dir>                  In-place reversible graft of Section 4 MTP_HEAD only\n"
        "  --restore-mtp <bak>                Restore original header + dense_manifest + MTP_HEAD from backup\n"
        "  --target-q4k <path.q4k>            Target .q4k file for --graft-mtp / --restore-mtp\n"
        "  --backup-out <bak>                 Compact (~464 MiB) backup output for --graft-mtp\n"
        "  --force-backup                     Allow overwriting an existing --backup-out file\n"
        "  --synthetic                        Generate deterministic synthetic dual-slab .q4k\n"
        "  --num-layers <N>                   Layer count (default 40; supports 1..64)\n"
        "  --experts-per-layer <E>            Experts per layer (default 256)\n"
        "  --engram-output <out.engram>       Also pack .engram v1 and bind engram_sha256\n"
        "  --existing-engram <in.engram>      Bind engram_sha256 from existing .engram without repacking\n"
        "  --engram-dtype <q8_0|nvfp4|bf16|fp16>  Engram row format (default q8_0)\n"
        "  --engram-rows <N>                  Synthetic engram row count (default 4096)\n"
        "  --threads <N>                      Worker threads for packing (default 1, max 16)\n"
        "  --seed <u64>                       Synthetic RNG seed\n"
        "  --allow-cow-dev                    Allow COW filesystem when FS_NOCOW_FL unsupported\n"
        "  --no-overwrite                     Refuse to overwrite existing output files\n",
        prog, prog, prog);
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
        } else if (arg == "--existing-engram") {
            const char* v = need_val("--existing-engram");
            if (!v) return false;
            opts.existing_engram_path = v;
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
        } else if (arg == "--threads" || arg == "-j") {
            const char* v = need_val("--threads");
            if (!v) return false;
            opts.threads = static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
            if (opts.threads < 1u) opts.threads = 1u;
            if (opts.threads > 16u) opts.threads = 16u;
            opts.threads_set = true;
        } else if (arg == "--seed") {
            const char* v = need_val("--seed");
            if (!v) return false;
            opts.seed = std::strtoull(v, nullptr, 0);
        } else if (arg == "--graft-mtp") {
            const char* v = need_val("--graft-mtp");
            if (!v) return false;
            opts.graft_mtp_dir = v;
        } else if (arg == "--restore-mtp") {
            const char* v = need_val("--restore-mtp");
            if (!v) return false;
            opts.restore_mtp_path = v;
        } else if (arg == "--target-q4k") {
            const char* v = need_val("--target-q4k");
            if (!v) return false;
            opts.target_q4k_path = v;
        } else if (arg == "--backup-out") {
            const char* v = need_val("--backup-out");
            if (!v) return false;
            opts.backup_out_path = v;
        } else if (arg == "--force-backup") {
            opts.force_backup = true;
        } else if (arg == "--synthetic") {
            opts.synthetic = true;
        } else if (arg == "--fp8-block128") {
            opts.fp8_block128 = true;
        } else if (arg == "--dense-q8") {
            opts.dense_q8 = true;
        } else if (arg == "--slab-mse-clip" || arg == "--4o6-mse") {
            opts.slab_mse_clip = true;
            opts.slab_mse_clip_set = true;
        } else if (arg == "--no-slab-mse-clip") {
            opts.slab_mse_clip = false;
            opts.slab_mse_clip_set = true;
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

    const bool is_graft = !opts.graft_mtp_dir.empty();
    const bool is_restore = !opts.restore_mtp_path.empty();
    if (is_graft && is_restore) {
        std::fprintf(stderr, "Error: --graft-mtp and --restore-mtp are mutually exclusive\n");
        return false;
    }
    if (is_graft) {
        if (opts.target_q4k_path.empty()) {
            std::fprintf(stderr, "Error: --graft-mtp requires --target-q4k <path.q4k>\n");
            return false;
        }
        if (opts.backup_out_path.empty()) {
            std::fprintf(stderr, "Error: --graft-mtp requires --backup-out <mtp_orig.bak>\n");
            return false;
        }
        if (!opts.slab_mse_clip_set) {
            opts.slab_mse_clip = true; // Default 4/6+MSE for Dense8_4o6 MTP grafts
        }
        if (!opts.threads_set) {
            const uint32_t hw = std::thread::hardware_concurrency();
            opts.threads = std::max(1u, std::min(hw > 0u ? hw : 4u, 6u));
        }
        return true;
    }
    if (is_restore) {
        if (opts.target_q4k_path.empty()) {
            std::fprintf(stderr, "Error: --restore-mtp requires --target-q4k <path.q4k>\n");
            return false;
        }
        return true;
    }

    if (opts.output_path.empty()) {
        std::fprintf(stderr, "Error: --output is required\n");
        return false;
    }
    if (!opts.synthetic && opts.input_path.empty()) {
        std::fprintf(stderr, "Error: either --synthetic or --input must be specified\n");
        return false;
    }
    if (!opts.engram_output_path.empty() && !opts.existing_engram_path.empty()) {
        std::fprintf(stderr, "Error: --engram-output and --existing-engram are mutually exclusive\n");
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

bool decode_raw_to_f32(SafeDType dt, const uint8_t* raw, size_t n, float* dst) noexcept {
    if (dt == SafeDType::F32) {
        std::memcpy(dst, raw, n * sizeof(float));
        return true;
    }
    if (dt == SafeDType::BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + i * 2, 2);
            dst[i] = bf16_to_f32(b);
        }
        return true;
    }
    if (dt == SafeDType::F16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw + i * 2, 2);
            dst[i] = fp16_to_f32(h);
        }
        return true;
    }
    return false;
}

bool read_existing_engram_sha256(const std::string& path,
                                 std::array<uint8_t, 32>& out_sha,
                                 std::string* err) {
    DirectFileReader ereader;
    if (!ereader.open(path, err)) return false;
    AlignedBuffer hdr_buf;
    if (!hdr_buf.allocate(kPage4K, kPage4K)) {
        if (err) *err = "Failed allocating 4 KiB buffer for existing engram header";
        return false;
    }
    if (!ereader.pread_aligned(0, hdr_buf.data(), kPage4K, err)) return false;
    const auto* ehdr = reinterpret_cast<const EngramFileHeader*>(hdr_buf.data());
    if (!has_valid_engram_magic(*ehdr)) {
        if (err) *err = "Invalid .engram magic in " + path;
        return false;
    }
    if (ehdr->version != kEngramVersion || ehdr->header_size != kEngramHeaderSize) {
        if (err) *err = "Invalid .engram version/header_size in " + path;
        return false;
    }
    const uint32_t calc_crc = crc32c_bytes(ehdr, offsetof(EngramFileHeader, header_crc32c));
    if (calc_crc != ehdr->header_crc32c) {
        if (err) *err = "Existing .engram header_crc32c mismatch in " + path;
        return false;
    }
    std::memcpy(out_sha.data(), ehdr->engram_sha256, 32);
    return true;
}

template <typename Writer>
bool align_section_offset(Writer& writer,
                          Sha256Hasher& model_sha,
                          uint64_t section_start_offset,
                          uint64_t alignment,
                          std::string* err) {
    uint64_t cur_rel = writer.offset() - section_start_offset;
    uint64_t aligned_rel = align_up(cur_rel, alignment);
    if (aligned_rel > cur_rel) {
        size_t pad = static_cast<size_t>(aligned_rel - cur_rel);
        std::vector<uint8_t> zeros(pad, 0);
        model_sha.update(zeros.data(), zeros.size());
        if (!writer.write_all(zeros.data(), zeros.size(), err)) return false;
    }
    return true;
}

template <typename Writer>
bool write_dense_blob(Writer& writer,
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
                      std::string* err,
                      float tensor_scale = 1.0f) {
    if (!align_section_offset(writer, model_sha, section_start_offset, kCacheLineBytes, err)) {
        return false;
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
    desc.tensor_scale       = tensor_scale;

    model_sha.update(data, byte_size);
    if (!writer.write_all(data, byte_size, err)) return false;
    descs.push_back(desc);
    return true;
}

template <typename Writer>
bool pad_section_4k_hashed(Writer& writer, Sha256Hasher& model_sha, std::string* err) {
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

class KeyTracker {
public:
    void mark(const std::string& key) {
        std::lock_guard<std::mutex> lk(mu_);
        matched_.insert(key);
    }
    bool contains(const std::string& key) const {
        std::lock_guard<std::mutex> lk(mu_);
        return matched_.find(key) != matched_.end();
    }
    size_t count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return matched_.size();
    }

private:
    mutable std::mutex              mu_;
    std::unordered_set<std::string> matched_;
};

// Resolves a key with optional "model.language_model." prefix fallback.
const SafeTensorMeta* find_key_flex(const SafeTensorsReader* reader,
                                    const std::string& primary,
                                    const std::string& fallback = "") {
    if (!reader) return nullptr;
    if (const SafeTensorMeta* m = reader->find_tensor(primary)) return m;
    if (!fallback.empty()) {
        if (const SafeTensorMeta* m = reader->find_tensor(fallback)) return m;
    }
    return nullptr;
}

// Loads a dense tensor into FP32 from safetensors, or fails if mandatory, or fills synthetic.
// Returns 1 if loaded/synthesized, 0 if skipped (optional non-40L), -1 on hard error.
int load_dense_f32(const SafeTensorsReader* reader,
                   KeyTracker* tracker,
                   bool synthetic,
                   bool strict_real,
                   const std::string& primary_key,
                   const std::string& fallback_key,
                   size_t expected_elems,
                   uint64_t synth_seed,
                   float synth_std,
                   std::vector<float>& dst,
                   std::string* err) {
    if (!synthetic && reader != nullptr) {
        const SafeTensorMeta* meta = find_key_flex(reader, primary_key, fallback_key);
        if (meta != nullptr) {
            if (!reader->read_tensor_f32(meta->name, dst, err)) return -1;
            if (dst.size() != expected_elems) {
                if (err) {
                    *err = "Element count mismatch for " + meta->name + ": got " +
                           std::to_string(dst.size()) + ", expected " + std::to_string(expected_elems);
                }
                return -1;
            }
            if (tracker) tracker->mark(meta->name);
            return 1;
        }
        if (strict_real) {
            if (err) *err = "Missing mandatory tensor in real 40L checkpoint: " + primary_key;
            return -1;
        }
        return 0;  // optional in small 1L safetensors tests
    }
    dst.resize(expected_elems);
    fill_synthetic_weights(dst.data(), expected_elems, synth_seed, synth_std);
    return 1;
}

template <typename Writer>
bool emit_fp32_tensor(const SafeTensorsReader* reader,
                      KeyTracker* tracker,
                      bool synthetic,
                      bool strict_real,
                      bool emit_in_synthetic,
                      Writer& writer,
                      Sha256Hasher& model_sha,
                      uint64_t section_start_offset,
                      uint32_t& next_tid,
                      uint16_t layer_id,
                      uint16_t sub_idx,
                      Q4kDenseResidency residency,
                      const std::string& primary_key,
                      const std::string& fallback_key,
                      uint32_t d0,
                      uint32_t d1,
                      uint32_t d2,
                      uint64_t synth_seed,
                      std::vector<Q4kDenseTensorDesc>& descs,
                      std::string* err) {
    if (synthetic && !emit_in_synthetic) return true;
    const size_t elems = static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2);
    std::vector<float> f32;
    int rc = load_dense_f32(reader, tracker, synthetic, strict_real,
                            primary_key, fallback_key, elems, synth_seed, 0.02f, f32, err);
    if (rc < 0) return false;
    if (rc == 0) return true;
    return write_dense_blob(writer, model_sha, section_start_offset,
                            next_tid++, layer_id, sub_idx,
                            Q4kDenseDtype::FP32, residency,
                            d0, d1, d2,
                            f32.data(), f32.size() * sizeof(float),
                            descs, err);
}

template <typename Writer>
bool emit_fp16_tensor(const SafeTensorsReader* reader,
                      KeyTracker* tracker,
                      bool synthetic,
                      bool strict_real,
                      bool emit_in_synthetic,
                      Writer& writer,
                      Sha256Hasher& model_sha,
                      uint64_t section_start_offset,
                      uint32_t& next_tid,
                      uint16_t layer_id,
                      uint16_t sub_idx,
                      Q4kDenseResidency residency,
                      const std::string& primary_key,
                      const std::string& fallback_key,
                      uint32_t d0,
                      uint32_t d1,
                      uint32_t d2,
                      uint64_t synth_seed,
                      std::vector<Q4kDenseTensorDesc>& descs,
                      std::string* err) {
    if (synthetic && !emit_in_synthetic) return true;
    const size_t elems = static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2);
    std::vector<float> f32;
    int rc = load_dense_f32(reader, tracker, synthetic, strict_real,
                            primary_key, fallback_key, elems, synth_seed, 0.02f, f32, err);
    if (rc < 0) return false;
    if (rc == 0) return true;
    std::vector<uint16_t> fp16(elems);
    for (size_t i = 0; i < elems; ++i) fp16[i] = f32_to_fp16(f32[i]);
    return write_dense_blob(writer, model_sha, section_start_offset,
                            next_tid++, layer_id, sub_idx,
                            Q4kDenseDtype::FP16, residency,
                            d0, d1, d2,
                            fp16.data(), fp16.size() * sizeof(uint16_t),
                            descs, err);
}

template <typename Writer>
bool emit_nvfp4_matrix(const SafeTensorsReader* reader,
                       KeyTracker* tracker,
                       bool synthetic,
                       bool strict_real,
                       bool emit_in_synthetic,
                       Writer& writer,
                       Sha256Hasher& model_sha,
                       uint64_t section_start_offset,
                       uint32_t& next_tid,
                       uint16_t layer_id,
                       uint16_t sub_idx_nib,
                       uint16_t sub_idx_scl,
                       Q4kDenseResidency residency,
                       const std::string& primary_key,
                       const std::string& fallback_key,
                       uint32_t rows,
                       uint32_t cols,
                       uint64_t synth_seed,
                       std::vector<Q4kDenseTensorDesc>& descs,
                       std::string* err) {
    if (synthetic && !emit_in_synthetic) return true;
    const size_t elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<float> f32;
    int rc = load_dense_f32(reader, tracker, synthetic, strict_real,
                            primary_key, fallback_key, elems, synth_seed, 0.02f, f32, err);
    if (rc < 0) return false;
    if (rc == 0) return true;

    std::vector<uint8_t> nib(static_cast<size_t>(rows) * (cols / 2u));
    std::vector<uint8_t> scl(static_cast<size_t>(rows) * (cols / 16u));
    const float tscale = quantize_matrix_nvfp4(f32.data(), static_cast<int>(rows), static_cast<int>(cols),
                                               nib.data(), scl.data(), /*use_tensor_scale=*/true);
    if (!write_dense_blob(writer, model_sha, section_start_offset,
                          next_tid++, layer_id, sub_idx_nib,
                          Q4kDenseDtype::NVFP4_NIB, residency,
                          rows, cols / 2u, 1u,
                          nib.data(), nib.size(), descs, err, tscale)) {
        return false;
    }
    return write_dense_blob(writer, model_sha, section_start_offset,
                            next_tid++, layer_id, sub_idx_scl,
                            Q4kDenseDtype::E4M3_U8, residency,
                            rows, cols / 16u, 1u,
                            scl.data(), scl.size(), descs, err, tscale);
}

template <typename Writer>
bool emit_q8_0_blk32_matrix(const SafeTensorsReader* reader,
                            KeyTracker* tracker,
                            bool synthetic,
                            bool strict_real,
                            bool emit_in_synthetic,
                            Writer& writer,
                            Sha256Hasher& model_sha,
                            uint64_t section_start_offset,
                            uint32_t& next_tid,
                            uint16_t layer_id,
                            uint16_t sub_idx_q8,
                            uint16_t sub_idx_scl,
                            Q4kDenseResidency residency,
                            const std::string& primary_key,
                            const std::string& fallback_key,
                            uint32_t rows,
                            uint32_t cols,
                            uint64_t synth_seed,
                            std::vector<Q4kDenseTensorDesc>& descs,
                            std::string* err) {
    if (synthetic && !emit_in_synthetic) return true;
    const size_t elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<float> f32;
    int rc = load_dense_f32(reader, tracker, synthetic, strict_real,
                            primary_key, fallback_key, elems, synth_seed, 0.02f, f32, err);
    if (rc < 0) return false;
    if (rc == 0) return true;

    std::vector<int8_t> q8(elems);
    std::vector<uint16_t> scl(static_cast<size_t>(rows) * (cols / 32u));
    quantize_matrix_q8_0_blk32_planar(f32.data(), static_cast<int>(rows), static_cast<int>(cols),
                                      q8.data(), scl.data());
    if (!write_dense_blob(writer, model_sha, section_start_offset,
                          next_tid++, layer_id, sub_idx_q8,
                          Q4kDenseDtype::Q8_0_INT8, residency,
                          rows, cols, 1u,
                          q8.data(), q8.size(), descs, err, 1.0f)) {
        return false;
    }
    return write_dense_blob(writer, model_sha, section_start_offset,
                            next_tid++, layer_id, sub_idx_scl,
                            Q4kDenseDtype::Q8_0_FP16SCL, residency,
                            rows, cols / 32u, 1u,
                            scl.data(), scl.size() * sizeof(uint16_t), descs, err, 1.0f);
}

template <typename Writer>
bool emit_dense_2d_matrix(const SafeTensorsReader* reader,
                          KeyTracker* tracker,
                          bool synthetic,
                          bool strict_real,
                          bool emit_in_synthetic,
                          bool use_q8,
                          Writer& writer,
                          Sha256Hasher& model_sha,
                          uint64_t section_start_offset,
                          uint32_t& next_tid,
                          uint16_t layer_id,
                          uint16_t sub_idx_w,
                          uint16_t sub_idx_scl,
                          Q4kDenseResidency residency,
                          const std::string& primary_key,
                          const std::string& fallback_key,
                          uint32_t rows,
                          uint32_t cols,
                          uint64_t synth_seed,
                          std::vector<Q4kDenseTensorDesc>& descs,
                          std::string* err) {
    if (use_q8) {
        return emit_q8_0_blk32_matrix(reader, tracker, synthetic, strict_real, emit_in_synthetic,
                                      writer, model_sha, section_start_offset, next_tid,
                                      layer_id, sub_idx_w, sub_idx_scl, residency,
                                      primary_key, fallback_key, rows, cols, synth_seed, descs, err);
    }
    return emit_nvfp4_matrix(reader, tracker, synthetic, strict_real, emit_in_synthetic,
                             writer, model_sha, section_start_offset, next_tid,
                             layer_id, sub_idx_w, sub_idx_scl, residency,
                             primary_key, fallback_key, rows, cols, synth_seed, descs, err);
}

// Packs a 4-stream HC mixer (attn_hyper_connection, mlp_hyper_connection, or final hyper_connection_mixer).
template <typename Writer>
bool emit_hc_mixer(const SafeTensorsReader* reader,
                   KeyTracker* tracker,
                   bool synthetic,
                   bool strict_real,
                   bool emit_wdown_in_synthetic,
                   bool has_block_inject,
                   bool use_q8,
                   Writer& writer,
                   Sha256Hasher& model_sha,
                   uint64_t section_start_offset,
                   uint32_t& next_tid,
                   uint16_t layer_id,
                   uint16_t sub_base,
                   Q4kDenseResidency residency,
                   const std::string& prefix,
                   const std::string& fallback_prefix,
                   uint64_t synth_seed,
                   std::vector<Q4kDenseTensorDesc>& descs,
                   std::string* err) {
    constexpr uint32_t kHcIn = kHyperConnStreams * kHiddenDim;  // 8192
    const std::string fb = fallback_prefix.empty() ? std::string() : fallback_prefix;

    if (!emit_dense_2d_matrix(reader, tracker, synthetic, strict_real, emit_wdown_in_synthetic, use_q8,
                              writer, model_sha, section_start_offset, next_tid,
                              layer_id, static_cast<uint16_t>(sub_base + 0u),
                              static_cast<uint16_t>(sub_base + 1u), residency,
                              prefix + ".input_mix_weight_down.weight",
                              fb.empty() ? "" : (fb + ".input_mix_weight_down.weight"),
                              kHcLowRank, kHcIn, synth_seed ^ 0x11ULL, descs, err)) {
        return false;
    }
    if (!emit_dense_2d_matrix(reader, tracker, synthetic, strict_real, false, use_q8,
                              writer, model_sha, section_start_offset, next_tid,
                              layer_id, static_cast<uint16_t>(sub_base + 2u),
                              static_cast<uint16_t>(sub_base + 3u), residency,
                              prefix + ".input_mix_weight_up.weight",
                              fb.empty() ? "" : (fb + ".input_mix_weight_up.weight"),
                              kHcIn, kHcLowRank, synth_seed ^ 0x22ULL, descs, err)) {
        return false;
    }
    if (!emit_fp32_tensor(reader, tracker, synthetic, strict_real, false,
                          writer, model_sha, section_start_offset, next_tid,
                          layer_id, static_cast<uint16_t>(sub_base + 4u), residency,
                          prefix + ".hc_norm.weight",
                          fb.empty() ? "" : (fb + ".hc_norm.weight"),
                          kHcIn, 1u, 1u, synth_seed ^ 0x33ULL, descs, err)) {
        return false;
    }
    if (has_block_inject) {
        if (!emit_fp16_tensor(reader, tracker, synthetic, strict_real, false,
                              writer, model_sha, section_start_offset, next_tid,
                              layer_id, static_cast<uint16_t>(sub_base + 5u), residency,
                              prefix + ".block_inject_weight.weight",
                              fb.empty() ? "" : (fb + ".block_inject_weight.weight"),
                              kHyperConnStreams, kHcIn, 1u, synth_seed ^ 0x44ULL, descs, err)) {
            return false;
        }
    }
    return true;
}

// Streams lm_head.weight [vocab, 2048] into planar Q8_0_INT8 + Q8_0_FP16SCL (peak RSS ~64 MiB).
bool emit_lm_head_q8_0(const SafeTensorsReader* reader,
                       KeyTracker* tracker,
                       bool synthetic,
                       bool strict_real,
                       NoCowFileWriter& writer,
                       Sha256Hasher& model_sha,
                       uint64_t section_start_offset,
                       uint32_t& next_tid,
                       uint64_t synth_seed,
                       std::vector<Q4kDenseTensorDesc>& descs,
                       std::string* err) {
    const SafeTensorMeta* meta = (!synthetic && reader)
                                     ? find_key_flex(reader, "lm_head.weight", "model.lm_head.weight")
                                     : nullptr;
    if (meta == nullptr) {
        if (!synthetic && strict_real) {
            if (err) *err = "Missing mandatory lm_head.weight in real 40L checkpoint";
            return false;
        }
        // Compact 256-row synthetic/mini lm_head.
        const uint32_t lm_rows = 256u;
        std::vector<float> tmp_f32(static_cast<size_t>(lm_rows) * kHiddenDim);
        fill_synthetic_weights(tmp_f32.data(), tmp_f32.size(), synth_seed ^ 0x7777ULL, 0.02f);
        std::vector<int8_t> lm_q(static_cast<size_t>(lm_rows) * kHiddenDim);
        std::vector<uint16_t> lm_s(static_cast<size_t>(lm_rows) * (kHiddenDim / 32u));
        quantize_matrix_q8_0_blk32_planar(tmp_f32.data(), static_cast<int>(lm_rows),
                                          static_cast<int>(kHiddenDim), lm_q.data(), lm_s.data());
        if (!write_dense_blob(writer, model_sha, section_start_offset,
                              next_tid++, 0xFFFFu, 0,
                              Q4kDenseDtype::Q8_0_INT8, Q4kDenseResidency::PINNED_STATIC,
                              lm_rows, kHiddenDim, 1,
                              lm_q.data(), lm_q.size(), descs, err)) {
            return false;
        }
        return write_dense_blob(writer, model_sha, section_start_offset,
                                next_tid++, 0xFFFFu, 1,
                                Q4kDenseDtype::Q8_0_FP16SCL, Q4kDenseResidency::PINNED_STATIC,
                                lm_rows, kHiddenDim / 32u, 1,
                                lm_s.data(), lm_s.size() * sizeof(uint16_t), descs, err);
    }

    if (meta->shape.size() != 2 ||
        static_cast<uint32_t>(meta->shape[0]) != kVocabSize ||
        static_cast<uint32_t>(meta->shape[1]) != kHiddenDim) {
        if (err) *err = "Unexpected lm_head.weight shape";
        return false;
    }
    const size_t eb = safedtype_elem_bytes(meta->dtype);
    if (eb == 0) {
        if (err) *err = "Unsupported lm_head.weight dtype";
        return false;
    }

    if (!align_section_offset(writer, model_sha, section_start_offset, kCacheLineBytes, err)) {
        return false;
    }
    const uint64_t q_rel_off = writer.offset() - section_start_offset;
    const uint64_t q_total_bytes = static_cast<uint64_t>(kVocabSize) * kHiddenDim;
    const uint32_t blocks_per_row = kHiddenDim / 32u;

    std::vector<uint16_t> all_scales(static_cast<size_t>(kVocabSize) * blocks_per_row);
    constexpr uint32_t kChunkRows = 4096u;
    std::vector<uint8_t> raw_chunk;
    std::vector<float>   f32_chunk;
    std::vector<int8_t>  q_chunk;

    uint32_t q_crc = crc32c_init();
    for (uint32_t r0 = 0; r0 < kVocabSize; r0 += kChunkRows) {
        const uint32_t take = std::min(kChunkRows, kVocabSize - r0);
        const size_t elems = static_cast<size_t>(take) * kHiddenDim;
        raw_chunk.resize(elems * eb);
        f32_chunk.resize(elems);
        q_chunk.resize(elems);

        if (!reader->read_raw_slice(*meta,
                                    static_cast<uint64_t>(r0) * kHiddenDim * eb,
                                    raw_chunk.data(), raw_chunk.size(), err)) {
            return false;
        }
        if (!decode_raw_to_f32(meta->dtype, raw_chunk.data(), elems, f32_chunk.data())) {
            if (err) *err = "Unsupported lm_head.weight dtype decode";
            return false;
        }
        quantize_matrix_q8_0_blk32_planar(f32_chunk.data(),
                                          static_cast<int>(take),
                                          static_cast<int>(kHiddenDim),
                                          q_chunk.data(),
                                          all_scales.data() + static_cast<size_t>(r0) * blocks_per_row);
        q_crc = crc32c_update(q_crc, q_chunk.data(), q_chunk.size());
        model_sha.update(q_chunk.data(), q_chunk.size());
        if (!writer.write_all(q_chunk.data(), q_chunk.size(), err)) return false;
    }

    Q4kDenseTensorDesc q_desc{};
    q_desc.tensor_id          = next_tid++;
    q_desc.layer_id           = 0xFFFFu;
    q_desc.sub_idx            = 0;
    q_desc.dtype              = static_cast<uint8_t>(Q4kDenseDtype::Q8_0_INT8);
    q_desc.residency          = static_cast<uint8_t>(Q4kDenseResidency::PINNED_STATIC);
    q_desc.dim0               = kVocabSize;
    q_desc.dim1               = kHiddenDim;
    q_desc.dim2               = 1u;
    q_desc.section_rel_offset = q_rel_off;
    q_desc.byte_size          = q_total_bytes;
    q_desc.crc32c             = crc32c_final(q_crc);
    descs.push_back(q_desc);

    if (!write_dense_blob(writer, model_sha, section_start_offset,
                          next_tid++, 0xFFFFu, 1,
                          Q4kDenseDtype::Q8_0_FP16SCL, Q4kDenseResidency::PINNED_STATIC,
                          kVocabSize, blocks_per_row, 1u,
                          all_scales.data(), all_scales.size() * sizeof(uint16_t),
                          descs, err)) {
        return false;
    }
    if (tracker) tracker->mark(meta->name);
    return true;
}

// Streams model.language_model.embed_tokens.weight [248320, 2048] -> FP16 (exact 1,017,118,720 B).
bool emit_embed_tokens_fp16(const SafeTensorsReader* reader,
                            KeyTracker* tracker,
                            bool synthetic,
                            bool strict_real,
                            NoCowFileWriter& writer,
                            Sha256Hasher& model_sha,
                            uint64_t section_start_offset,
                            uint32_t& next_tid,
                            uint64_t synth_seed,
                            std::vector<Q4kDenseTensorDesc>& descs,
                            std::string* err) {
    const SafeTensorMeta* meta = (!synthetic && reader)
                                     ? find_key_flex(reader,
                                                     "model.language_model.embed_tokens.weight",
                                                     "embed_tokens.weight")
                                     : nullptr;
    if (meta == nullptr) {
        if (!synthetic && strict_real) {
            if (err) *err = "Missing mandatory model.language_model.embed_tokens.weight";
            return false;
        }
        const uint32_t emb_rows = 256u;
        std::vector<float> emb_f32(static_cast<size_t>(emb_rows) * kHiddenDim);
        fill_synthetic_weights(emb_f32.data(), emb_f32.size(), synth_seed ^ 0x9999ULL, 0.02f);
        std::vector<uint16_t> emb_fp16(emb_f32.size());
        for (size_t i = 0; i < emb_f32.size(); ++i) emb_fp16[i] = f32_to_fp16(emb_f32[i]);
        return write_dense_blob(writer, model_sha, section_start_offset,
                                next_tid++, 0xFFFFu, 2,
                                Q4kDenseDtype::FP16, Q4kDenseResidency::HOST_RAM_EMBED,
                                emb_rows, kHiddenDim, 1,
                                emb_fp16.data(), emb_fp16.size() * sizeof(uint16_t),
                                descs, err);
    }

    if (meta->shape.size() != 2 ||
        static_cast<uint32_t>(meta->shape[0]) != kVocabSize ||
        static_cast<uint32_t>(meta->shape[1]) != kHiddenDim) {
        if (err) *err = "Unexpected embed_tokens.weight shape";
        return false;
    }
    const size_t eb = safedtype_elem_bytes(meta->dtype);
    if (eb == 0) {
        if (err) *err = "Unsupported embed_tokens.weight dtype";
        return false;
    }

    const uint64_t rel_off = writer.offset() - section_start_offset;
    const uint64_t total_bytes = static_cast<uint64_t>(kVocabSize) * kHiddenDim * sizeof(uint16_t);
    constexpr uint32_t kChunkRows = 4096u;
    std::vector<uint8_t>  raw_chunk;
    std::vector<float>    f32_chunk;
    std::vector<uint16_t> fp16_chunk;

    uint32_t crc = crc32c_init();
    for (uint32_t r0 = 0; r0 < kVocabSize; r0 += kChunkRows) {
        const uint32_t take = std::min(kChunkRows, kVocabSize - r0);
        const size_t elems = static_cast<size_t>(take) * kHiddenDim;
        raw_chunk.resize(elems * eb);
        f32_chunk.resize(elems);
        fp16_chunk.resize(elems);

        if (!reader->read_raw_slice(*meta,
                                    static_cast<uint64_t>(r0) * kHiddenDim * eb,
                                    raw_chunk.data(), raw_chunk.size(), err)) {
            return false;
        }
        if (!decode_raw_to_f32(meta->dtype, raw_chunk.data(), elems, f32_chunk.data())) {
            if (err) *err = "Unsupported embed_tokens.weight dtype decode";
            return false;
        }
        for (size_t i = 0; i < elems; ++i) fp16_chunk[i] = f32_to_fp16(f32_chunk[i]);
        const size_t chunk_bytes = elems * sizeof(uint16_t);
        crc = crc32c_update(crc, fp16_chunk.data(), chunk_bytes);
        model_sha.update(fp16_chunk.data(), chunk_bytes);
        if (!writer.write_all(fp16_chunk.data(), chunk_bytes, err)) return false;
    }

    Q4kDenseTensorDesc desc{};
    desc.tensor_id          = next_tid++;
    desc.layer_id           = 0xFFFFu;
    desc.sub_idx            = 2;
    desc.dtype              = static_cast<uint8_t>(Q4kDenseDtype::FP16);
    desc.residency          = static_cast<uint8_t>(Q4kDenseResidency::HOST_RAM_EMBED);
    desc.dim0               = kVocabSize;
    desc.dim1               = kHiddenDim;
    desc.dim2               = 1u;
    desc.section_rel_offset = rel_off;
    desc.byte_size          = total_bytes;
    desc.crc32c             = crc32c_final(crc);
    descs.push_back(desc);

    if (tracker) tracker->mark(meta->name);
    return true;
}

// Loads a single routed expert (gate, up, down) from fused 3D tensor pair [E, 2*512, 2048] & [E, 2048, 512].
bool load_fused_3d_expert_f32(const SafeTensorsReader& reader,
                              const SafeTensorMeta& gu_meta,
                              const SafeTensorMeta& dn_meta,
                              uint32_t expert_id,
                              std::vector<float>& gate_f32,
                              std::vector<float>& up_f32,
                              std::vector<float>& down_f32,
                              std::string* err) {
    constexpr size_t kGateElems = static_cast<size_t>(kMoeInterDim) * kHiddenDim;
    constexpr size_t kDownElems = static_cast<size_t>(kHiddenDim) * kMoeInterDim;
    gate_f32.resize(kGateElems);
    up_f32.resize(kGateElems);
    down_f32.resize(kDownElems);

    if (gu_meta.shape.size() != 3 ||
        static_cast<uint64_t>(expert_id) >= static_cast<uint64_t>(gu_meta.shape[0]) ||
        gu_meta.shape[1] != static_cast<int64_t>(2u * kMoeInterDim) ||
        gu_meta.shape[2] != static_cast<int64_t>(kHiddenDim)) {
        if (err) *err = "Unexpected fused gate_up_proj shape for " + gu_meta.name;
        return false;
    }
    if (dn_meta.shape.size() != 3 ||
        static_cast<uint64_t>(expert_id) >= static_cast<uint64_t>(dn_meta.shape[0]) ||
        dn_meta.shape[1] != static_cast<int64_t>(kHiddenDim) ||
        dn_meta.shape[2] != static_cast<int64_t>(kMoeInterDim)) {
        if (err) *err = "Unexpected fused down_proj shape for " + dn_meta.name;
        return false;
    }
    const size_t gu_eb = safedtype_elem_bytes(gu_meta.dtype);
    const size_t dn_eb = safedtype_elem_bytes(dn_meta.dtype);
    if (gu_eb == 0 || dn_eb == 0) {
        if (err) *err = "Unsupported fused expert dtype";
        return false;
    }
    const size_t gate_bytes      = kGateElems * gu_eb;
    const size_t gu_expert_bytes = 2u * gate_bytes;
    const size_t dn_expert_bytes = kDownElems * dn_eb;

    std::vector<uint8_t> raw_gu(gu_expert_bytes);
    if (!reader.read_raw_slice(gu_meta,
                               static_cast<uint64_t>(expert_id) * gu_expert_bytes,
                               raw_gu.data(), gu_expert_bytes, err)) {
        return false;
    }
    if (!decode_raw_to_f32(gu_meta.dtype, raw_gu.data(), kGateElems, gate_f32.data()) ||
        !decode_raw_to_f32(gu_meta.dtype, raw_gu.data() + gate_bytes, kGateElems, up_f32.data())) {
        if (err) *err = "Unsupported gate_up_proj dtype for " + gu_meta.name;
        return false;
    }

    std::vector<uint8_t> raw_dn(dn_expert_bytes);
    if (!reader.read_raw_slice(dn_meta,
                               static_cast<uint64_t>(expert_id) * dn_expert_bytes,
                               raw_dn.data(), dn_expert_bytes, err)) {
        return false;
    }
    if (!decode_raw_to_f32(dn_meta.dtype, raw_dn.data(), kDownElems, down_f32.data())) {
        if (err) *err = "Unsupported down_proj dtype for " + dn_meta.name;
        return false;
    }
    return true;
}

bool load_expert_f32(const SafeTensorsReader* reader,
                     KeyTracker* tracker,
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

    // Fast path: upstream HF Qwen4-35B-A3B fused 3D expert tensors.
    const std::string fused_gu_pref  = "model.language_model.layers." + std::to_string(layer_id) +
                                       ".mlp.experts.gate_up_proj";
    const std::string fused_gu_plain = "layers." + std::to_string(layer_id) + ".mlp.experts.gate_up_proj";
    const SafeTensorMeta* gu_meta = find_key_flex(reader, fused_gu_pref, fused_gu_plain);

    const std::string fused_dn_pref  = "model.language_model.layers." + std::to_string(layer_id) +
                                       ".mlp.experts.down_proj";
    const std::string fused_dn_plain = "layers." + std::to_string(layer_id) + ".mlp.experts.down_proj";
    const SafeTensorMeta* dn_meta = find_key_flex(reader, fused_dn_pref, fused_dn_plain);

    if (gu_meta != nullptr && dn_meta != nullptr) {
        if (tracker && expert_id == 0u) {
            tracker->mark(gu_meta->name);
            tracker->mark(dn_meta->name);
        }
        return load_fused_3d_expert_f32(*reader, *gu_meta, *dn_meta, expert_id,
                                        gate_f32, up_f32, down_f32, err);
    }

    // Fallback: unfused per-expert tensors (used by 1A FP8 unit tests).
    auto load_proj = [&](const char* proj_name, int rows, int cols, std::vector<float>& dst) -> bool {
        std::string key_prefixed = "model.language_model.layers." + std::to_string(layer_id) +
                                   ".mlp.experts." + std::to_string(expert_id) + "." + proj_name + ".weight";
        std::string key_plain = "layers." + std::to_string(layer_id) +
                                ".mlp.experts." + std::to_string(expert_id) + "." + proj_name + ".weight";

        const SafeTensorMeta* meta = find_key_flex(reader, key_prefixed, key_plain);
        if (!meta) {
            if (err) *err = "Missing expert weight tensor: " + key_prefixed;
            return false;
        }
        const std::string& key = meta->name;
        if (tracker) tracker->mark(key);

        std::string scale_key = key.substr(0, key.size() - 6) + "weight_scale_inv";
        bool is_fp8 = (meta->dtype == SafeDType::F8_E4M3) || (fp8_block128 && reader->has_tensor(scale_key));
        if (is_fp8) {
            if (used_fp8_out) *used_fp8_out = true;
            std::vector<uint8_t> raw_fp8;
            std::vector<float> scale_inv;
            if (!reader->read_tensor_raw(key, raw_fp8, err)) return false;
            if (!reader->read_tensor_f32(scale_key, scale_inv, err)) return false;
            if (tracker) tracker->mark(scale_key);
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

bool is_ignored_safetensors_key(const std::string& key) noexcept {
    if (key.rfind("model.visual.", 0) == 0) return true;
    if (key.find("ngram_embedding") != std::string::npos) return true;
    if (key.find("layer_multipliers") != std::string::npos) return true;
    if (key.find("ngram_heads_offsets") != std::string::npos) return true;
    if (key.find("ngram_heads_vocab_sizes") != std::string::npos) return true;
    return false;
}

class MemSectionWriter {
public:
    explicit MemSectionWriter(uint64_t base_offset, size_t reserve_bytes = 0)
        : base_offset_(base_offset) {
        if (reserve_bytes > 0) buf_.reserve(reserve_bytes);
    }

    uint64_t offset() const noexcept { return base_offset_ + buf_.size(); }

    bool write_all(const void* data, size_t len, std::string* /*err*/) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + len);
        return true;
    }

    const std::vector<uint8_t>& buffer() const noexcept { return buf_; }

private:
    uint64_t             base_offset_ = 0;
    std::vector<uint8_t> buf_;
};

struct alignas(64) MtpBackupHeader {
    char     magic[8];                  // "Q4MTPBAK"
    uint32_t version;                   // 1
    uint32_t header_crc32c;             // CRC32C of Q4kFileHeader
    uint64_t dense_manifest_offset;
    uint64_t dense_manifest_bytes;
    uint64_t mtp_head_offset;
    uint64_t mtp_head_bytes;
    uint32_t payload_crc32c;            // CRC32C over (Q4kFileHeader || dense_manifest || mtp_head)
    uint32_t reserved[3];
};
static_assert(sizeof(MtpBackupHeader) == 64u);

bool pread_all_fd(int fd, uint64_t offset, void* dst, size_t len, std::string* err) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "Unexpected EOF in pread";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pwrite_all_fd(int fd, uint64_t offset, const void* src, size_t len, std::string* err) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("pwrite failed: ") + std::strerror(errno);
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

int run_graft_mtp(const PackerCliOptions& opts) {
    std::string err;

    // 1. Refuse to overwrite an existing backup unless --force-backup is explicitly passed.
    {
        struct stat bak_st{};
        if (!opts.force_backup && ::stat(opts.backup_out_path.c_str(), &bak_st) == 0) {
            std::fprintf(stderr,
                         "[q4_packer] Refusing to overwrite existing backup '%s' (pass --force-backup to overwrite)\n",
                         opts.backup_out_path.c_str());
            return 1;
        }
    }

    // 2. Open target .q4k in-place (O_RDWR, preserving inode and FS_NOCOW_FL).
    int fd = ::open(opts.target_q4k_path.c_str(), O_RDWR);
    if (fd < 0) {
        std::fprintf(stderr, "[q4_packer] Failed to open target .q4k '%s': %s\n",
                     opts.target_q4k_path.c_str(), std::strerror(errno));
        return 1;
    }
    auto close_fd = [&]() {
        if (fd >= 0) { ::close(fd); fd = -1; }
    };

    struct stat tgt_st{};
    if (::fstat(fd, &tgt_st) != 0) {
        std::fprintf(stderr, "[q4_packer] fstat failed: %s\n", std::strerror(errno));
        close_fd();
        return 1;
    }
    const uint64_t file_size = static_cast<uint64_t>(tgt_st.st_size);

    bool ioctl_supported = false;
    const bool nocow_before = check_fd_nocow(fd, &ioctl_supported, nullptr);

    Q4kFileHeader orig_hdr{};
    if (!pread_all_fd(fd, 0, &orig_hdr, sizeof(orig_hdr), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading Q4kFileHeader: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    if (!has_valid_q4k_magic(orig_hdr)) {
        std::fprintf(stderr, "[q4_packer] Invalid .q4k magic in '%s'\n", opts.target_q4k_path.c_str());
        close_fd();
        return 1;
    }
    const uint32_t orig_hdr_crc = crc32c_bytes(&orig_hdr, offsetof(Q4kFileHeader, header_crc32c));
    if (orig_hdr_crc != orig_hdr.header_crc32c) {
        std::fprintf(stderr, "[q4_packer] Target header_crc32c mismatch (hdr=0x%08x calc=0x%08x)\n",
                     orig_hdr.header_crc32c, orig_hdr_crc);
        close_fd();
        return 1;
    }
    if ((orig_hdr.flags & Q4K_FLAG_HAS_MTP) == 0u || orig_hdr.mtp_head_bytes == 0ULL ||
        orig_hdr.dense_manifest_bytes == 0ULL) {
        std::fprintf(stderr, "[q4_packer] Target .q4k has no valid MTP_HEAD section\n");
        close_fd();
        return 1;
    }

    // 3. Read original dense_manifest and MTP_HEAD bytes.
    std::vector<uint8_t> dm_bytes(static_cast<size_t>(orig_hdr.dense_manifest_bytes));
    if (!pread_all_fd(fd, orig_hdr.dense_manifest_offset, dm_bytes.data(), dm_bytes.size(), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading dense_manifest: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    std::vector<uint8_t> orig_mtp_bytes(static_cast<size_t>(orig_hdr.mtp_head_bytes));
    if (!pread_all_fd(fd, orig_hdr.mtp_head_offset, orig_mtp_bytes.data(), orig_mtp_bytes.size(), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading original MTP_HEAD: %s\n", err.c_str());
        close_fd();
        return 1;
    }

    // 4. Write reversible compact backup BEFORE touching a single byte of target .q4k.
    {
        MtpBackupHeader bhdr{};
        std::memcpy(bhdr.magic, "Q4MTPBAK", 8);
        bhdr.version               = 1u;
        bhdr.header_crc32c         = orig_hdr.header_crc32c;
        bhdr.dense_manifest_offset = orig_hdr.dense_manifest_offset;
        bhdr.dense_manifest_bytes  = orig_hdr.dense_manifest_bytes;
        bhdr.mtp_head_offset       = orig_hdr.mtp_head_offset;
        bhdr.mtp_head_bytes        = orig_hdr.mtp_head_bytes;
        uint32_t pcrc = crc32c_init();
        pcrc = crc32c_update(pcrc, &orig_hdr, sizeof(orig_hdr));
        pcrc = crc32c_update(pcrc, dm_bytes.data(), dm_bytes.size());
        pcrc = crc32c_update(pcrc, orig_mtp_bytes.data(), orig_mtp_bytes.size());
        bhdr.payload_crc32c = crc32c_final(pcrc);

        int bfd = ::open(opts.backup_out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (bfd < 0) {
            std::fprintf(stderr, "[q4_packer] Failed creating backup '%s': %s\n",
                         opts.backup_out_path.c_str(), std::strerror(errno));
            close_fd();
            return 1;
        }
        uint64_t boff = 0;
        bool bok = pwrite_all_fd(bfd, boff, &bhdr, sizeof(bhdr), &err);
        boff += sizeof(bhdr);
        if (bok) { bok = pwrite_all_fd(bfd, boff, &orig_hdr, sizeof(orig_hdr), &err); boff += sizeof(orig_hdr); }
        if (bok) { bok = pwrite_all_fd(bfd, boff, dm_bytes.data(), dm_bytes.size(), &err); boff += dm_bytes.size(); }
        if (bok) { bok = pwrite_all_fd(bfd, boff, orig_mtp_bytes.data(), orig_mtp_bytes.size(), &err); boff += orig_mtp_bytes.size(); }
        if (bok && ::fsync(bfd) != 0) {
            err = std::string("fsync backup failed: ") + std::strerror(errno);
            bok = false;
        }
        ::close(bfd);
        if (!bok) {
            std::fprintf(stderr, "[q4_packer] Failed writing backup '%s': %s\n",
                         opts.backup_out_path.c_str(), err.c_str());
            close_fd();
            return 1;
        }
        std::printf("[q4_packer] Saved reversible MTP backup: %s (%.2f MiB, payload_crc=0x%08x)\n",
                    opts.backup_out_path.c_str(),
                    static_cast<double>(boff) / (1024.0 * 1024.0),
                    bhdr.payload_crc32c);
        std::fflush(stdout);
    }
    // Free original MTP bytes RAM before packing new MTP_HEAD.
    orig_mtp_bytes.clear();
    orig_mtp_bytes.shrink_to_fit();

    // 5. Locate existing MTP_HEAD descriptors in dense_manifest.
    const size_t total_dm_slots = dm_bytes.size() / sizeof(Q4kDenseTensorDesc);
    auto* dm_descs = reinterpret_cast<Q4kDenseTensorDesc*>(dm_bytes.data());
    std::vector<size_t> orig_mtp_indices;
    for (size_t i = 0; i < total_dm_slots; ++i) {
        if (dm_descs[i].byte_size == 0ULL && dm_descs[i].dim0 == 0u) break;
        if (dm_descs[i].residency == static_cast<uint8_t>(Q4kDenseResidency::MTP_HEAD)) {
            orig_mtp_indices.push_back(i);
        }
    }
    if (orig_mtp_indices.empty()) {
        std::fprintf(stderr, "[q4_packer] No MTP_HEAD descriptors found in dense_manifest\n");
        close_fd();
        return 1;
    }
    uint32_t next_tid = dm_descs[orig_mtp_indices.front()].tensor_id;

    // 6. Open staged 1207 mtp.* safetensors shards (partial shard directory supported).
    SafeTensorsReader reader;
    if (!reader.open(opts.graft_mtp_dir, &err, /*allow_partial_shards=*/true)) {
        std::fprintf(stderr, "[q4_packer] Failed to open --graft-mtp '%s': %s\n",
                     opts.graft_mtp_dir.c_str(), err.c_str());
        close_fd();
        return 1;
    }
    if (!reader.has_tensor("mtp.pre_fc_norm_embedding.weight")) {
        std::fprintf(stderr, "[q4_packer] Missing mtp.pre_fc_norm_embedding.weight in '%s'\n",
                     opts.graft_mtp_dir.c_str());
        close_fd();
        return 1;
    }
    std::printf("[q4_packer] Graft MTP: indexed %zu tensors from %s (threads=%u, slab_mse_clip=%d)\n",
                reader.tensor_count(), opts.graft_mtp_dir.c_str(),
                opts.threads, opts.slab_mse_clip ? 1 : 0);
    std::fflush(stdout);

    // 7. Pack ONLY Section 4 MTP_HEAD into memory using exact Dense8_4o6 layout.
    MemSectionWriter mwriter(orig_hdr.mtp_head_offset, static_cast<size_t>(orig_hdr.mtp_head_bytes));
    Sha256Hasher dummy_sha;
    KeyTracker tracker;
    std::vector<Q4kDenseTensorDesc> new_mtp_descs;
    new_mtp_descs.reserve(orig_mtp_indices.size());

    constexpr uint16_t kMtpLid = 40u;
    const uint64_t mseed = opts.seed ^ 0x4D545000ULL;
    const std::string ml = "mtp.layers.0";

    if (!emit_fp32_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 0u, Q4kDenseResidency::MTP_HEAD,
                          "mtp.pre_fc_norm_embedding.weight", "",
                          kHiddenDim, 1u, 1u, mseed ^ 1ULL, new_mtp_descs, &err) ||
        !emit_fp32_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 1u, Q4kDenseResidency::MTP_HEAD,
                          "mtp.pre_fc_norm_hidden.weight", "",
                          8192u, 1u, 1u, mseed ^ 2ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 2u, 3u, Q4kDenseResidency::MTP_HEAD,
                           "mtp.fc_embedding.weight", "",
                           kHiddenDim, kHiddenDim, mseed ^ 3ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 4u, 5u, Q4kDenseResidency::MTP_HEAD,
                           "mtp.fc_hidden.weight", "",
                           kHiddenDim, kHiddenDim, mseed ^ 4ULL, new_mtp_descs, &err) ||
        !emit_hc_mixer(&reader, &tracker, false, true, false, false, false,
                       mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                       kMtpLid, 10u, Q4kDenseResidency::MTP_HEAD,
                       "mtp.hyper_connection_mixer", "",
                       mseed ^ 0x10ULL, new_mtp_descs, &err) ||
        !emit_hc_mixer(&reader, &tracker, false, true, false, true, false,
                       mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                       kMtpLid, 20u, Q4kDenseResidency::MTP_HEAD,
                       ml + ".attn_hyper_connection", "",
                       mseed ^ 0x20ULL, new_mtp_descs, &err) ||
        !emit_hc_mixer(&reader, &tracker, false, true, false, true, false,
                       mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                       kMtpLid, 30u, Q4kDenseResidency::MTP_HEAD,
                       ml + ".mlp_hyper_connection", "",
                       mseed ^ 0x30ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 40u, 41u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".self_attn.q_proj.weight", "",
                           8192u, kHiddenDim, mseed ^ 0x41ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 42u, 43u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".self_attn.k_proj.weight", "",
                           512u, kHiddenDim, mseed ^ 0x42ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 44u, 45u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".self_attn.v_proj.weight", "",
                           512u, kHiddenDim, mseed ^ 0x43ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 46u, 47u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".self_attn.o_proj.weight", "",
                           kHiddenDim, 4096u, mseed ^ 0x44ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 48u, 49u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".self_attn.indexer.index_qk_proj.weight", "",
                           640u, kHiddenDim, mseed ^ 0x45ULL, new_mtp_descs, &err) ||
        !emit_fp32_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 50u, Q4kDenseResidency::MTP_HEAD,
                          ml + ".self_attn.q_norm.weight", "",
                          kQsaHeadDim, 1u, 1u, mseed ^ 0x46ULL, new_mtp_descs, &err) ||
        !emit_fp32_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 51u, Q4kDenseResidency::MTP_HEAD,
                          ml + ".self_attn.k_norm.weight", "",
                          kQsaHeadDim, 1u, 1u, mseed ^ 0x47ULL, new_mtp_descs, &err) ||
        !emit_fp32_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 52u, Q4kDenseResidency::MTP_HEAD,
                          ml + ".self_attn.indexer.q_layernorm.weight", "",
                          kIndexerHeadDim, 1u, 1u, mseed ^ 0x48ULL, new_mtp_descs, &err) ||
        !emit_fp32_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 53u, Q4kDenseResidency::MTP_HEAD,
                          ml + ".self_attn.indexer.k_layernorm.weight", "",
                          kIndexerHeadDim, 1u, 1u, mseed ^ 0x49ULL, new_mtp_descs, &err) ||
        !emit_fp16_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 60u, Q4kDenseResidency::MTP_HEAD,
                          ml + ".mlp.gate.weight", "",
                          kExpertsPerLayer, kHiddenDim, 1u, mseed ^ 0x60ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 61u, 62u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".mlp.shared_expert.gate_proj.weight", "",
                           kMoeInterDim, kHiddenDim, mseed ^ 0x61ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 63u, 64u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".mlp.shared_expert.up_proj.weight", "",
                           kMoeInterDim, kHiddenDim, mseed ^ 0x62ULL, new_mtp_descs, &err) ||
        !emit_nvfp4_matrix(&reader, &tracker, false, true, false,
                           mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                           kMtpLid, 65u, 66u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".mlp.shared_expert.down_proj.weight", "",
                           kHiddenDim, kMoeInterDim, mseed ^ 0x63ULL, new_mtp_descs, &err) ||
        !emit_fp32_tensor(&reader, &tracker, false, true, false,
                          mwriter, dummy_sha, orig_hdr.mtp_head_offset, next_tid,
                          kMtpLid, 67u, Q4kDenseResidency::MTP_HEAD,
                          ml + ".mlp.shared_expert_gate.weight", "",
                          1u, kHiddenDim, 1u, mseed ^ 0x64ULL, new_mtp_descs, &err)) {
        std::fprintf(stderr, "[q4_packer] Failed packing grafted MTP dense weights: %s\n", err.c_str());
        close_fd();
        return 1;
    }

    const SafeTensorMeta* mtp_gu = reader.find_tensor(ml + ".mlp.experts.gate_up_proj");
    const SafeTensorMeta* mtp_dn = reader.find_tensor(ml + ".mlp.experts.down_proj");
    if (!mtp_gu || !mtp_dn) {
        std::fprintf(stderr, "[q4_packer] Missing mandatory MTP 3D expert tensors (%s.mlp.experts.*)\n", ml.c_str());
        close_fd();
        return 1;
    }

    if (!align_section_offset(mwriter, dummy_sha, orig_hdr.mtp_head_offset, kPageAlignBytes, &err)) {
        std::fprintf(stderr, "[q4_packer] Align MTP experts failed: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    const uint64_t mtp_exp_rel_off = mwriter.offset() - orig_hdr.mtp_head_offset;
    uint32_t mtp_exp_crc = crc32c_init();
    const uint32_t mtp_num_exp = static_cast<uint32_t>(mtp_gu->shape[0]);
    const uint32_t nthreads = std::max(1u, std::min(opts.threads, 16u));

    struct GraftWorker {
        std::unique_ptr<Q4Nvfp4ExpertSlot> slot_4p5 = std::make_unique<Q4Nvfp4ExpertSlot>();
        std::vector<float> gate_f32;
        std::vector<float> up_f32;
        std::vector<float> down_f32;
        uint32_t           crc = 0;
        bool               ok = false;
        std::string        err;
    };
    std::vector<GraftWorker> workers(nthreads);

    for (uint32_t e_base = 0; e_base < mtp_num_exp; e_base += nthreads) {
        const uint32_t batch = std::min(nthreads, mtp_num_exp - e_base);
        auto run_mtp = [&](uint32_t ti) {
            const uint32_t e = e_base + ti;
            GraftWorker& ws = workers[ti];
            ws.ok = false;
            ws.err.clear();
            ws.crc = 0;
            if (!load_fused_3d_expert_f32(reader, *mtp_gu, *mtp_dn, e,
                                          ws.gate_f32, ws.up_f32, ws.down_f32, &ws.err)) {
                return;
            }
            Q4Error perr = pack_nvfp4_expert_slot(ws.gate_f32.data(), ws.up_f32.data(),
                                                  ws.down_f32.data(), *ws.slot_4p5, &ws.crc, opts.slab_mse_clip);
            if (perr != Q4Error::OK) {
                ws.err = "pack_nvfp4_expert_slot failed on MTP expert";
                return;
            }
            ws.ok = true;
        };
        if (batch == 1u) {
            run_mtp(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(batch);
            for (uint32_t ti = 0; ti < batch; ++ti) ths.emplace_back(run_mtp, ti);
            for (auto& th : ths) th.join();
        }
        for (uint32_t ti = 0; ti < batch; ++ti) {
            GraftWorker& ws = workers[ti];
            if (!ws.ok) {
                std::fprintf(stderr, "[q4_packer] Failed packing grafted MTP expert E%u: %s\n",
                             e_base + ti, ws.err.c_str());
                close_fd();
                return 1;
            }
            mtp_exp_crc = crc32c_update(mtp_exp_crc, ws.slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot));
            mwriter.write_all(ws.slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot), &err);
        }
    }

    Q4kDenseTensorDesc mtp_exp_desc{};
    mtp_exp_desc.tensor_id          = next_tid++;
    mtp_exp_desc.layer_id           = kMtpLid;
    mtp_exp_desc.sub_idx            = 70u;
    mtp_exp_desc.dtype              = static_cast<uint8_t>(Q4kDenseDtype::NVFP4_NIB);
    mtp_exp_desc.residency          = static_cast<uint8_t>(Q4kDenseResidency::MTP_HEAD);
    mtp_exp_desc.dim0               = mtp_num_exp;
    mtp_exp_desc.dim1               = kSlot4p5Bytes;
    mtp_exp_desc.dim2               = 1u;
    mtp_exp_desc.section_rel_offset = mtp_exp_rel_off;
    mtp_exp_desc.byte_size          = static_cast<uint64_t>(mtp_num_exp) * sizeof(Q4Nvfp4ExpertSlot);
    mtp_exp_desc.crc32c             = crc32c_final(mtp_exp_crc);
    new_mtp_descs.push_back(mtp_exp_desc);

    if (!pad_section_4k_hashed(mwriter, dummy_sha, &err)) {
        std::fprintf(stderr, "[q4_packer] Pad grafted MTP_HEAD failed: %s\n", err.c_str());
        close_fd();
        return 1;
    }

    // 8. Strict layout assertion against original MTP_HEAD descriptors and byte size.
    const std::vector<uint8_t>& new_mtp_buf = mwriter.buffer();
    if (new_mtp_buf.size() != orig_hdr.mtp_head_bytes) {
        std::fprintf(stderr, "[q4_packer] Graft MTP size mismatch: new=%zu != orig=%llu\n",
                     new_mtp_buf.size(), static_cast<unsigned long long>(orig_hdr.mtp_head_bytes));
        close_fd();
        return 1;
    }
    if (new_mtp_descs.size() != orig_mtp_indices.size()) {
        std::fprintf(stderr, "[q4_packer] Graft MTP descriptor count mismatch: new=%zu != orig=%zu\n",
                     new_mtp_descs.size(), orig_mtp_indices.size());
        close_fd();
        return 1;
    }
    for (size_t i = 0; i < orig_mtp_indices.size(); ++i) {
        const Q4kDenseTensorDesc& od = dm_descs[orig_mtp_indices[i]];
        const Q4kDenseTensorDesc& nd = new_mtp_descs[i];
        if (od.tensor_id != nd.tensor_id || od.layer_id != nd.layer_id ||
            od.sub_idx != nd.sub_idx || od.dtype != nd.dtype || od.residency != nd.residency ||
            od.dim0 != nd.dim0 || od.dim1 != nd.dim1 || od.dim2 != nd.dim2 ||
            od.section_rel_offset != nd.section_rel_offset || od.byte_size != nd.byte_size) {
            std::fprintf(stderr,
                         "[q4_packer] Graft MTP descriptor %zu layout mismatch (orig tid=%u sub=%u off=%llu sz=%llu vs new tid=%u sub=%u off=%llu sz=%llu)\n",
                         i, od.tensor_id, od.sub_idx,
                         static_cast<unsigned long long>(od.section_rel_offset),
                         static_cast<unsigned long long>(od.byte_size),
                         nd.tensor_id, nd.sub_idx,
                         static_cast<unsigned long long>(nd.section_rel_offset),
                         static_cast<unsigned long long>(nd.byte_size));
            close_fd();
            return 1;
        }
        dm_descs[orig_mtp_indices[i]] = nd;
    }

    // 9. Patch ONLY Section 4 (MTP_HEAD) and Section 2 (dense_manifest) in-place.
    if (!pwrite_all_fd(fd, orig_hdr.mtp_head_offset, new_mtp_buf.data(), new_mtp_buf.size(), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed writing grafted MTP_HEAD: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    if (!pwrite_all_fd(fd, orig_hdr.dense_manifest_offset, dm_bytes.data(), dm_bytes.size(), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed writing updated dense_manifest: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    if (::fdatasync(fd) != 0) {
        std::fprintf(stderr, "[q4_packer] fdatasync failed: %s\n", std::strerror(errno));
        close_fd();
        return 1;
    }
    ::posix_fadvise(fd, static_cast<off_t>(orig_hdr.mtp_head_offset),
                    static_cast<off_t>(new_mtp_buf.size()), POSIX_FADV_DONTNEED);

    // 10. Refresh model_sha256 over Sections 3..7 via O_DIRECT streaming reads (0 page-cache growth).
    Q4kFileHeader new_hdr = orig_hdr;
    if ((new_hdr.flags & Q4K_FLAG_HAS_SHA256) != 0u) {
        std::printf("[q4_packer] Recomputing model_sha256 over Sections 3..7 (O_DIRECT)...\n");
        std::fflush(stdout);
        DirectFileReader dreader;
        if (!dreader.open(opts.target_q4k_path, &err)) {
            std::fprintf(stderr, "[q4_packer] DirectFileReader open failed: %s\n", err.c_str());
            close_fd();
            return 1;
        }
        constexpr size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
        AlignedBuffer chunk;
        if (!chunk.allocate(kChunkBytes, kPage4K)) {
            std::fprintf(stderr, "[q4_packer] SHA chunk alloc failed\n");
            close_fd();
            return 1;
        }
        Sha256Hasher sha;
        uint64_t off = new_hdr.pinned_static_offset;
        while (off < file_size) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, file_size - off));
            if (!dreader.pread_aligned(off, chunk.data(), take, &err)) {
                std::fprintf(stderr, "[q4_packer] O_DIRECT SHA read failed at 0x%llx: %s\n",
                             static_cast<unsigned long long>(off), err.c_str());
                close_fd();
                return 1;
            }
            sha.update(chunk.data(), take);
            off += take;
        }
        sha.finalize(new_hdr.model_sha256);
    }

    new_hdr.header_crc32c = crc32c_bytes(&new_hdr, offsetof(Q4kFileHeader, header_crc32c));
    if (!pwrite_all_fd(fd, 0, &new_hdr, sizeof(new_hdr), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed writing updated Q4kFileHeader: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    if (::fsync(fd) != 0) {
        std::fprintf(stderr, "[q4_packer] fsync failed: %s\n", std::strerror(errno));
        close_fd();
        return 1;
    }
    const bool nocow_after = check_fd_nocow(fd, &ioctl_supported, nullptr);
    close_fd();

    std::printf("[q4_packer] GRAFT MTP SUCCESS: %s\n"
                "  mtp_tensors=%zu mtp_bytes=%llu B (%.2f MiB) nocow=%d->%d\n"
                "  old_model_sha256=%s\n"
                "  new_model_sha256=%s\n",
                opts.target_q4k_path.c_str(),
                new_mtp_descs.size(),
                static_cast<unsigned long long>(new_mtp_buf.size()),
                static_cast<double>(new_mtp_buf.size()) / (1024.0 * 1024.0),
                nocow_before ? 1 : 0, nocow_after ? 1 : 0,
                sha256_to_hex(orig_hdr.model_sha256).c_str(),
                sha256_to_hex(new_hdr.model_sha256).c_str());
    return 0;
}

int run_restore_mtp(const PackerCliOptions& opts) {
    std::string err;

    int bfd = ::open(opts.restore_mtp_path.c_str(), O_RDONLY);
    if (bfd < 0) {
        std::fprintf(stderr, "[q4_packer] Failed to open backup '%s': %s\n",
                     opts.restore_mtp_path.c_str(), std::strerror(errno));
        return 1;
    }
    auto close_bfd = [&]() {
        if (bfd >= 0) { ::close(bfd); bfd = -1; }
    };

    MtpBackupHeader bhdr{};
    if (!pread_all_fd(bfd, 0, &bhdr, sizeof(bhdr), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading backup header: %s\n", err.c_str());
        close_bfd();
        return 1;
    }
    if (std::memcmp(bhdr.magic, "Q4MTPBAK", 8) != 0 || bhdr.version != 1u) {
        std::fprintf(stderr, "[q4_packer] Invalid backup magic/version in '%s'\n",
                     opts.restore_mtp_path.c_str());
        close_bfd();
        return 1;
    }

    Q4kFileHeader orig_hdr{};
    std::vector<uint8_t> dm_bytes(static_cast<size_t>(bhdr.dense_manifest_bytes));
    std::vector<uint8_t> orig_mtp_bytes(static_cast<size_t>(bhdr.mtp_head_bytes));
    uint64_t boff = sizeof(bhdr);
    if (!pread_all_fd(bfd, boff, &orig_hdr, sizeof(orig_hdr), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading backup Q4kFileHeader: %s\n", err.c_str());
        close_bfd();
        return 1;
    }
    boff += sizeof(orig_hdr);
    if (!pread_all_fd(bfd, boff, dm_bytes.data(), dm_bytes.size(), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading backup dense_manifest: %s\n", err.c_str());
        close_bfd();
        return 1;
    }
    boff += dm_bytes.size();
    if (!pread_all_fd(bfd, boff, orig_mtp_bytes.data(), orig_mtp_bytes.size(), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading backup MTP_HEAD: %s\n", err.c_str());
        close_bfd();
        return 1;
    }
    close_bfd();

    uint32_t pcrc = crc32c_init();
    pcrc = crc32c_update(pcrc, &orig_hdr, sizeof(orig_hdr));
    pcrc = crc32c_update(pcrc, dm_bytes.data(), dm_bytes.size());
    pcrc = crc32c_update(pcrc, orig_mtp_bytes.data(), orig_mtp_bytes.size());
    pcrc = crc32c_final(pcrc);
    if (pcrc != bhdr.payload_crc32c) {
        std::fprintf(stderr, "[q4_packer] Backup payload CRC mismatch (hdr=0x%08x calc=0x%08x)\n",
                     bhdr.payload_crc32c, pcrc);
        return 1;
    }

    int fd = ::open(opts.target_q4k_path.c_str(), O_RDWR);
    if (fd < 0) {
        std::fprintf(stderr, "[q4_packer] Failed to open target .q4k '%s': %s\n",
                     opts.target_q4k_path.c_str(), std::strerror(errno));
        return 1;
    }
    auto close_fd = [&]() {
        if (fd >= 0) { ::close(fd); fd = -1; }
    };

    Q4kFileHeader cur_hdr{};
    if (!pread_all_fd(fd, 0, &cur_hdr, sizeof(cur_hdr), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed reading target header: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    if (cur_hdr.mtp_head_offset != orig_hdr.mtp_head_offset ||
        cur_hdr.mtp_head_bytes != orig_hdr.mtp_head_bytes ||
        cur_hdr.dense_manifest_offset != orig_hdr.dense_manifest_offset ||
        cur_hdr.dense_manifest_bytes != orig_hdr.dense_manifest_bytes ||
        std::memcmp(cur_hdr.engram_sha256, orig_hdr.engram_sha256, 32) != 0) {
        std::fprintf(stderr, "[q4_packer] Backup does not match target .q4k layout/engram_sha256\n");
        close_fd();
        return 1;
    }

    if (!pwrite_all_fd(fd, orig_hdr.mtp_head_offset, orig_mtp_bytes.data(), orig_mtp_bytes.size(), &err) ||
        !pwrite_all_fd(fd, orig_hdr.dense_manifest_offset, dm_bytes.data(), dm_bytes.size(), &err) ||
        !pwrite_all_fd(fd, 0, &orig_hdr, sizeof(orig_hdr), &err)) {
        std::fprintf(stderr, "[q4_packer] Failed restoring backup to target .q4k: %s\n", err.c_str());
        close_fd();
        return 1;
    }
    if (::fsync(fd) != 0) {
        std::fprintf(stderr, "[q4_packer] fsync failed: %s\n", std::strerror(errno));
        close_fd();
        return 1;
    }
    ::posix_fadvise(fd, static_cast<off_t>(orig_hdr.mtp_head_offset),
                    static_cast<off_t>(orig_mtp_bytes.size()), POSIX_FADV_DONTNEED);
    const bool nocow = check_fd_nocow(fd, nullptr, nullptr);
    close_fd();

    std::printf("[q4_packer] RESTORE MTP SUCCESS: %s <- %s (nocow=%d, model_sha256=%s)\n",
                opts.target_q4k_path.c_str(), opts.restore_mtp_path.c_str(),
                nocow ? 1 : 0, sha256_to_hex(orig_hdr.model_sha256).c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    PackerCliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }
    if (!opts.graft_mtp_dir.empty()) {
        return run_graft_mtp(opts);
    }
    if (!opts.restore_mtp_path.empty()) {
        return run_restore_mtp(opts);
    }

    const MemorySnapshot mem_before = sample_memory_snapshot();
    const bool strict_real = (!opts.synthetic && opts.num_layers == kNumLayers &&
                              opts.experts_per_layer == kExpertsPerLayer);

    std::unique_ptr<SafeTensorsReader> reader;
    KeyTracker tracker;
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

    // Bind engram_sha256: either pack new .engram or read from --existing-engram.
    std::array<uint8_t, 32> engram_sha256{};
    if (!opts.existing_engram_path.empty()) {
        std::string err;
        if (!read_existing_engram_sha256(opts.existing_engram_path, engram_sha256, &err)) {
            std::fprintf(stderr, "Failed reading --existing-engram '%s': %s\n",
                         opts.existing_engram_path.c_str(), err.c_str());
            return 1;
        }
        std::printf("[q4_packer] Bound existing .engram '%s' (engram_sha256=%s)\n",
                    opts.existing_engram_path.c_str(), sha256_to_hex(engram_sha256.data()).c_str());
    } else if (!opts.engram_output_path.empty()) {
        EngramPackOptions eopts;
        eopts.output_path    = opts.engram_output_path;
        eopts.row_dtype      = opts.engram_dtype;
        eopts.allow_cow_dev  = opts.allow_cow_dev;
        eopts.overwrite      = opts.overwrite;
        eopts.seed           = opts.seed;
        eopts.synthetic_rows = opts.engram_rows;
        eopts.threads        = opts.threads;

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

    // Reserve 4 KiB-aligned manifest capacity (real 40L needs ~1,362 descs; 40*40+256 = 1,856).
    const uint32_t max_dense_descs = (opts.synthetic || !strict_real)
                                         ? (opts.num_layers * 4u + 60u)
                                         : (opts.num_layers * 40u + 256u);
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

    const uint32_t nthreads = std::max(1u, std::min(opts.threads, 16u));
    struct WorkerScratch {
        std::unique_ptr<Q4Nvfp4ExpertSlot>   slot_4p5 = std::make_unique<Q4Nvfp4ExpertSlot>();
        std::unique_ptr<Q4Cold3p5ExpertSlot> slot_3p5 = std::make_unique<Q4Cold3p5ExpertSlot>();
        std::vector<float> gate_f32;
        std::vector<float> up_f32;
        std::vector<float> down_f32;
        uint32_t           crc = 0;
        bool               used_fp8 = false;
        bool               ok = false;
        std::string        err;
    };
    std::vector<WorkerScratch> workers(nthreads);

    // =========================================================================
    // Section 3: PINNED_STATIC (<= 1,560 MiB)
    // =========================================================================
    const uint64_t pinned_static_offset = writer.offset();
    uint32_t next_tid = 0;

    for (uint32_t l = 0; l < opts.num_layers; ++l) {
        const bool is_qsa = ((l % 4u) == 3u);
        const std::string lp = "model.language_model.layers." + std::to_string(l);
        const std::string lf = "layers." + std::to_string(l);
        const uint64_t lseed = opts.seed ^ (static_cast<uint64_t>(l) * 0x9E3779B9ULL);

        // 1. Router gate [experts_per_layer, 2048] FP16 (sub_idx 0)
        if (!emit_fp16_tensor(reader.get(), &tracker, opts.synthetic, strict_real, true,
                              writer, model_sha, pinned_static_offset, next_tid,
                              static_cast<uint16_t>(l), 0u, Q4kDenseResidency::PINNED_STATIC,
                              lp + ".mlp.gate.weight", lf + ".mlp.gate.weight",
                              opts.experts_per_layer, kHiddenDim, 1u, lseed ^ 1ULL, dense_descs, &err)) {
            std::fprintf(stderr, "Failed packing L%u router: %s\n", l, err.c_str());
            return 1;
        }

        // 2. attn_hyper_connection (sub_idx 10..15; W_down also emitted in synthetic mode)
        if (!emit_hc_mixer(reader.get(), &tracker, opts.synthetic, strict_real, true, true, opts.dense_q8,
                           writer, model_sha, pinned_static_offset, next_tid,
                           static_cast<uint16_t>(l), 10u, Q4kDenseResidency::PINNED_STATIC,
                           lp + ".attn_hyper_connection", lf + ".attn_hyper_connection",
                           lseed ^ 0x100ULL, dense_descs, &err)) {
            std::fprintf(stderr, "Failed packing L%u attn_hc: %s\n", l, err.c_str());
            return 1;
        }

        // 3. mlp_hyper_connection (sub_idx 20..25)
        if (!emit_hc_mixer(reader.get(), &tracker, opts.synthetic, strict_real, false, true, opts.dense_q8,
                           writer, model_sha, pinned_static_offset, next_tid,
                           static_cast<uint16_t>(l), 20u, Q4kDenseResidency::PINNED_STATIC,
                           lp + ".mlp_hyper_connection", lf + ".mlp_hyper_connection",
                           lseed ^ 0x200ULL, dense_descs, &err)) {
            std::fprintf(stderr, "Failed packing L%u mlp_hc: %s\n", l, err.c_str());
            return 1;
        }

        // 4. MoE shared_expert & shared_expert_gate (sub_idx 30..36)
        if (!emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 30u, 31u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".mlp.shared_expert.gate_proj.weight",
                                  lf + ".mlp.shared_expert.gate_proj.weight",
                                  kMoeInterDim, kHiddenDim, lseed ^ 0x301ULL, dense_descs, &err) ||
            !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 32u, 33u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".mlp.shared_expert.up_proj.weight",
                                  lf + ".mlp.shared_expert.up_proj.weight",
                                  kMoeInterDim, kHiddenDim, lseed ^ 0x302ULL, dense_descs, &err) ||
            !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 34u, 35u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".mlp.shared_expert.down_proj.weight",
                                  lf + ".mlp.shared_expert.down_proj.weight",
                                  kHiddenDim, kMoeInterDim, lseed ^ 0x303ULL, dense_descs, &err) ||
            !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                              writer, model_sha, pinned_static_offset, next_tid,
                              static_cast<uint16_t>(l), 36u, Q4kDenseResidency::PINNED_STATIC,
                              lp + ".mlp.shared_expert_gate.weight",
                              lf + ".mlp.shared_expert_gate.weight",
                              1u, kHiddenDim, 1u, lseed ^ 0x304ULL, dense_descs, &err)) {
            std::fprintf(stderr, "Failed packing L%u shared_expert: %s\n", l, err.c_str());
            return 1;
        }

        // 5. Layer mixer: GDN (linear_attn, sub_idx 40..51) or QSA (self_attn, sub_idx 60..73)
        if (!is_qsa) {
            if (!emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 40u, 41u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".linear_attn.in_proj_qkv.weight",
                                      lf + ".linear_attn.in_proj_qkv.weight",
                                      8192u, kHiddenDim, lseed ^ 0x401ULL, dense_descs, &err) ||
                !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 42u, 43u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".linear_attn.in_proj_z.weight",
                                      lf + ".linear_attn.in_proj_z.weight",
                                      4096u, kHiddenDim, lseed ^ 0x402ULL, dense_descs, &err) ||
                !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 44u, 45u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".linear_attn.out_proj.weight",
                                      lf + ".linear_attn.out_proj.weight",
                                      kHiddenDim, 4096u, lseed ^ 0x403ULL, dense_descs, &err) ||
                !emit_fp16_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 46u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".linear_attn.in_proj_a.weight",
                                  lf + ".linear_attn.in_proj_a.weight",
                                  kGdnVHeads, kHiddenDim, 1u, lseed ^ 0x404ULL, dense_descs, &err) ||
                !emit_fp16_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 47u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".linear_attn.in_proj_b.weight",
                                  lf + ".linear_attn.in_proj_b.weight",
                                  kGdnVHeads, kHiddenDim, 1u, lseed ^ 0x405ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 48u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".linear_attn.conv1d.weight",
                                  lf + ".linear_attn.conv1d.weight",
                                  8192u, 1u, 4u, lseed ^ 0x406ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 49u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".linear_attn.A_log",
                                  lf + ".linear_attn.A_log",
                                  kGdnVHeads, 1u, 1u, lseed ^ 0x407ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 50u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".linear_attn.dt_bias",
                                  lf + ".linear_attn.dt_bias",
                                  kGdnVHeads, 1u, 1u, lseed ^ 0x408ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 51u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".linear_attn.norm.weight",
                                  lf + ".linear_attn.norm.weight",
                                  kGdnHeadDim, 1u, 1u, lseed ^ 0x409ULL, dense_descs, &err)) {
                std::fprintf(stderr, "Failed packing L%u linear_attn: %s\n", l, err.c_str());
                return 1;
            }
        } else {
            if (!emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 60u, 61u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".self_attn.q_proj.weight",
                                      lf + ".self_attn.q_proj.weight",
                                      8192u, kHiddenDim, lseed ^ 0x601ULL, dense_descs, &err) ||
                !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 62u, 63u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".self_attn.k_proj.weight",
                                      lf + ".self_attn.k_proj.weight",
                                      512u, kHiddenDim, lseed ^ 0x602ULL, dense_descs, &err) ||
                !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 64u, 65u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".self_attn.v_proj.weight",
                                      lf + ".self_attn.v_proj.weight",
                                      512u, kHiddenDim, lseed ^ 0x603ULL, dense_descs, &err) ||
                !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 66u, 67u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".self_attn.o_proj.weight",
                                      lf + ".self_attn.o_proj.weight",
                                      kHiddenDim, 4096u, lseed ^ 0x604ULL, dense_descs, &err) ||
                !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 68u, 69u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".self_attn.indexer.index_qk_proj.weight",
                                      lf + ".self_attn.indexer.index_qk_proj.weight",
                                      640u, kHiddenDim, lseed ^ 0x605ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 70u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".self_attn.q_norm.weight",
                                  lf + ".self_attn.q_norm.weight",
                                  kQsaHeadDim, 1u, 1u, lseed ^ 0x606ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 71u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".self_attn.k_norm.weight",
                                  lf + ".self_attn.k_norm.weight",
                                  kQsaHeadDim, 1u, 1u, lseed ^ 0x607ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 72u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".self_attn.indexer.q_layernorm.weight",
                                  lf + ".self_attn.indexer.q_layernorm.weight",
                                  kIndexerHeadDim, 1u, 1u, lseed ^ 0x608ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 73u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".self_attn.indexer.k_layernorm.weight",
                                  lf + ".self_attn.indexer.k_layernorm.weight",
                                  kIndexerHeadDim, 1u, 1u, lseed ^ 0x609ULL, dense_descs, &err)) {
                std::fprintf(stderr, "Failed packing L%u self_attn: %s\n", l, err.c_str());
                return 1;
            }
        }

        // 6. Entry-L1 PLE dense projections & norms (sub_idx 80..87)
        if (l == kEngramLayerId) {
            if (!emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 80u, 81u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".ple.key_proj.weight", lf + ".ple.key_proj.weight",
                                      8192u, kHiddenDim, lseed ^ 0x801ULL, dense_descs, &err) ||
                !emit_dense_2d_matrix(reader.get(), &tracker, opts.synthetic, strict_real, false, opts.dense_q8,
                                      writer, model_sha, pinned_static_offset, next_tid,
                                      static_cast<uint16_t>(l), 82u, 83u, Q4kDenseResidency::PINNED_STATIC,
                                      lp + ".ple.value_proj.weight", lf + ".ple.value_proj.weight",
                                      kHiddenDim, kHiddenDim, lseed ^ 0x802ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 84u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".ple.conv1d.weight", lf + ".ple.conv1d.weight",
                                  8192u, 1u, 4u, lseed ^ 0x803ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 85u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".ple.norm_key.weight", lf + ".ple.norm_key.weight",
                                  8192u, 1u, 1u, lseed ^ 0x804ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 86u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".ple.norm_query.weight", lf + ".ple.norm_query.weight",
                                  8192u, 1u, 1u, lseed ^ 0x805ULL, dense_descs, &err) ||
                !emit_fp32_tensor(reader.get(), &tracker, opts.synthetic, strict_real, false,
                                  writer, model_sha, pinned_static_offset, next_tid,
                                  static_cast<uint16_t>(l), 87u, Q4kDenseResidency::PINNED_STATIC,
                                  lp + ".ple.norm_conv.weight", lf + ".ple.norm_conv.weight",
                                  8192u, 1u, 1u, lseed ^ 0x806ULL, dense_descs, &err)) {
                std::fprintf(stderr, "Failed packing L1 PLE dense: %s\n", err.c_str());
                return 1;
            }
        }
    }

    // 7. Final hyper_connection_mixer (layer_id=0xFFFF, sub_idx 10..14)
    if (!emit_hc_mixer(reader.get(), &tracker, opts.synthetic, strict_real, false, false, opts.dense_q8,
                       writer, model_sha, pinned_static_offset, next_tid,
                       0xFFFFu, 10u, Q4kDenseResidency::PINNED_STATIC,
                       "model.language_model.hyper_connection_mixer",
                       "hyper_connection_mixer",
                       opts.seed ^ 0xF001ULL, dense_descs, &err)) {
        std::fprintf(stderr, "Failed packing final hyper_connection_mixer: %s\n", err.c_str());
        return 1;
    }

    // 8. lm_head.weight (Q8_0_BLK32 planar, streamed)
    if (!emit_lm_head_q8_0(reader.get(), &tracker, opts.synthetic, strict_real,
                           writer, model_sha, pinned_static_offset, next_tid,
                           opts.seed, dense_descs, &err)) {
        std::fprintf(stderr, "Failed packing lm_head: %s\n", err.c_str());
        return 1;
    }

    if (!pad_section_4k_hashed(writer, model_sha, &err)) {
        std::fprintf(stderr, "Pad PINNED_STATIC failed: %s\n", err.c_str());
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
    std::printf("[q4_packer] Section 3 PINNED_STATIC: %llu B (%.2f MiB, %u tensors)\n",
                static_cast<unsigned long long>(pinned_static_bytes),
                static_cast<double>(pinned_static_bytes) / (1024.0 * 1024.0),
                dense_tensor_count);
    std::fflush(stdout);

    // =========================================================================
    // Section 4: MTP_HEAD (<= 500 MiB weights)
    // =========================================================================
    const uint64_t mtp_head_offset = writer.offset();
    const bool has_real_mtp = (!opts.synthetic && reader != nullptr &&
                               reader->has_tensor("mtp.pre_fc_norm_embedding.weight"));
    if (has_real_mtp || strict_real) {
        constexpr uint16_t kMtpLid = 40u;
        const uint64_t mseed = opts.seed ^ 0x4D545000ULL;
        const std::string ml = "mtp.layers.0";

        if (!emit_fp32_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 0u, Q4kDenseResidency::MTP_HEAD,
                              "mtp.pre_fc_norm_embedding.weight", "",
                              kHiddenDim, 1u, 1u, mseed ^ 1ULL, dense_descs, &err) ||
            !emit_fp32_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 1u, Q4kDenseResidency::MTP_HEAD,
                              "mtp.pre_fc_norm_hidden.weight", "",
                              8192u, 1u, 1u, mseed ^ 2ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 2u, 3u, Q4kDenseResidency::MTP_HEAD,
                               "mtp.fc_embedding.weight", "",
                               kHiddenDim, kHiddenDim, mseed ^ 3ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 4u, 5u, Q4kDenseResidency::MTP_HEAD,
                               "mtp.fc_hidden.weight", "",
                               kHiddenDim, kHiddenDim, mseed ^ 4ULL, dense_descs, &err) ||
            !emit_hc_mixer(reader.get(), &tracker, false, true, false, false, false,
                           writer, model_sha, mtp_head_offset, next_tid,
                           kMtpLid, 10u, Q4kDenseResidency::MTP_HEAD,
                           "mtp.hyper_connection_mixer", "",
                           mseed ^ 0x10ULL, dense_descs, &err) ||
            !emit_hc_mixer(reader.get(), &tracker, false, true, false, true, false,
                           writer, model_sha, mtp_head_offset, next_tid,
                           kMtpLid, 20u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".attn_hyper_connection", "",
                           mseed ^ 0x20ULL, dense_descs, &err) ||
            !emit_hc_mixer(reader.get(), &tracker, false, true, false, true, false,
                           writer, model_sha, mtp_head_offset, next_tid,
                           kMtpLid, 30u, Q4kDenseResidency::MTP_HEAD,
                           ml + ".mlp_hyper_connection", "",
                           mseed ^ 0x30ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 40u, 41u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".self_attn.q_proj.weight", "",
                               8192u, kHiddenDim, mseed ^ 0x41ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 42u, 43u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".self_attn.k_proj.weight", "",
                               512u, kHiddenDim, mseed ^ 0x42ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 44u, 45u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".self_attn.v_proj.weight", "",
                               512u, kHiddenDim, mseed ^ 0x43ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 46u, 47u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".self_attn.o_proj.weight", "",
                               kHiddenDim, 4096u, mseed ^ 0x44ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 48u, 49u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".self_attn.indexer.index_qk_proj.weight", "",
                               640u, kHiddenDim, mseed ^ 0x45ULL, dense_descs, &err) ||
            !emit_fp32_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 50u, Q4kDenseResidency::MTP_HEAD,
                              ml + ".self_attn.q_norm.weight", "",
                              kQsaHeadDim, 1u, 1u, mseed ^ 0x46ULL, dense_descs, &err) ||
            !emit_fp32_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 51u, Q4kDenseResidency::MTP_HEAD,
                              ml + ".self_attn.k_norm.weight", "",
                              kQsaHeadDim, 1u, 1u, mseed ^ 0x47ULL, dense_descs, &err) ||
            !emit_fp32_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 52u, Q4kDenseResidency::MTP_HEAD,
                              ml + ".self_attn.indexer.q_layernorm.weight", "",
                              kIndexerHeadDim, 1u, 1u, mseed ^ 0x48ULL, dense_descs, &err) ||
            !emit_fp32_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 53u, Q4kDenseResidency::MTP_HEAD,
                              ml + ".self_attn.indexer.k_layernorm.weight", "",
                              kIndexerHeadDim, 1u, 1u, mseed ^ 0x49ULL, dense_descs, &err) ||
            !emit_fp16_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 60u, Q4kDenseResidency::MTP_HEAD,
                              ml + ".mlp.gate.weight", "",
                              kExpertsPerLayer, kHiddenDim, 1u, mseed ^ 0x60ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 61u, 62u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".mlp.shared_expert.gate_proj.weight", "",
                               kMoeInterDim, kHiddenDim, mseed ^ 0x61ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 63u, 64u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".mlp.shared_expert.up_proj.weight", "",
                               kMoeInterDim, kHiddenDim, mseed ^ 0x62ULL, dense_descs, &err) ||
            !emit_nvfp4_matrix(reader.get(), &tracker, false, true, false,
                               writer, model_sha, mtp_head_offset, next_tid,
                               kMtpLid, 65u, 66u, Q4kDenseResidency::MTP_HEAD,
                               ml + ".mlp.shared_expert.down_proj.weight", "",
                               kHiddenDim, kMoeInterDim, mseed ^ 0x63ULL, dense_descs, &err) ||
            !emit_fp32_tensor(reader.get(), &tracker, false, true, false,
                              writer, model_sha, mtp_head_offset, next_tid,
                              kMtpLid, 67u, Q4kDenseResidency::MTP_HEAD,
                              ml + ".mlp.shared_expert_gate.weight", "",
                              1u, kHiddenDim, 1u, mseed ^ 0x64ULL, dense_descs, &err)) {
            std::fprintf(stderr, "Failed packing MTP dense weights: %s\n", err.c_str());
            return 1;
        }

        // Pack 256 MTP routed experts (mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}) into 4 KiB-aligned NVFP4 slots.
        const SafeTensorMeta* mtp_gu = reader->find_tensor(ml + ".mlp.experts.gate_up_proj");
        const SafeTensorMeta* mtp_dn = reader->find_tensor(ml + ".mlp.experts.down_proj");
        if (!mtp_gu || !mtp_dn) {
            std::fprintf(stderr, "Missing mandatory MTP 3D expert tensors (%s.mlp.experts.*)\n", ml.c_str());
            return 1;
        }
        tracker.mark(mtp_gu->name);
        tracker.mark(mtp_dn->name);

        if (!align_section_offset(writer, model_sha, mtp_head_offset, kPageAlignBytes, &err)) {
            std::fprintf(stderr, "Align MTP experts failed: %s\n", err.c_str());
            return 1;
        }
        const uint64_t mtp_exp_rel_off = writer.offset() - mtp_head_offset;
        uint32_t mtp_exp_crc = crc32c_init();
        const uint32_t mtp_num_exp = static_cast<uint32_t>(mtp_gu->shape[0]);
        for (uint32_t e_base = 0; e_base < mtp_num_exp; e_base += nthreads) {
            const uint32_t batch = std::min(nthreads, mtp_num_exp - e_base);
            auto run_mtp = [&](uint32_t ti) {
                const uint32_t e = e_base + ti;
                WorkerScratch& ws = workers[ti];
                ws.ok = false;
                ws.err.clear();
                ws.crc = 0;
                if (!load_fused_3d_expert_f32(*reader, *mtp_gu, *mtp_dn, e,
                                              ws.gate_f32, ws.up_f32, ws.down_f32, &ws.err)) {
                    return;
                }
                Q4Error perr = pack_nvfp4_expert_slot(ws.gate_f32.data(), ws.up_f32.data(),
                                                      ws.down_f32.data(), *ws.slot_4p5, &ws.crc, opts.slab_mse_clip);
                if (perr != Q4Error::OK) {
                    ws.err = "pack_nvfp4_expert_slot failed on MTP expert";
                    return;
                }
                ws.ok = true;
            };
            if (batch == 1u) {
                run_mtp(0);
            } else {
                std::vector<std::thread> ths;
                ths.reserve(batch);
                for (uint32_t ti = 0; ti < batch; ++ti) ths.emplace_back(run_mtp, ti);
                for (auto& th : ths) th.join();
            }
            for (uint32_t ti = 0; ti < batch; ++ti) {
                WorkerScratch& ws = workers[ti];
                if (!ws.ok) {
                    std::fprintf(stderr, "Failed packing MTP expert E%u: %s\n", e_base + ti, ws.err.c_str());
                    return 1;
                }
                mtp_exp_crc = crc32c_update(mtp_exp_crc, ws.slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot));
                model_sha.update(ws.slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot));
                if (!writer.write_all(ws.slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot), &err)) {
                    std::fprintf(stderr, "Write MTP expert slot failed: %s\n", err.c_str());
                    return 1;
                }
            }
        }
        Q4kDenseTensorDesc mtp_exp_desc{};
        mtp_exp_desc.tensor_id          = next_tid++;
        mtp_exp_desc.layer_id           = kMtpLid;
        mtp_exp_desc.sub_idx            = 70u;
        mtp_exp_desc.dtype              = static_cast<uint8_t>(Q4kDenseDtype::NVFP4_NIB);
        mtp_exp_desc.residency          = static_cast<uint8_t>(Q4kDenseResidency::MTP_HEAD);
        mtp_exp_desc.dim0               = mtp_num_exp;
        mtp_exp_desc.dim1               = kSlot4p5Bytes;
        mtp_exp_desc.dim2               = 1u;
        mtp_exp_desc.section_rel_offset = mtp_exp_rel_off;
        mtp_exp_desc.byte_size          = static_cast<uint64_t>(mtp_num_exp) * sizeof(Q4Nvfp4ExpertSlot);
        mtp_exp_desc.crc32c             = crc32c_final(mtp_exp_crc);
        dense_descs.push_back(mtp_exp_desc);
    } else {
        // Synthetic / 1L mini safetensors placeholder so MTP_HEAD section is non-empty & valid.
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
    std::printf("[q4_packer] Section 4 MTP_HEAD: %llu B (%.2f MiB, %u tensors)\n",
                static_cast<unsigned long long>(mtp_head_bytes),
                static_cast<double>(mtp_head_bytes) / (1024.0 * 1024.0),
                mtp_tensor_count);
    std::fflush(stdout);

    // =========================================================================
    // Section 5: HOST_RAM_EMBED (<= 970 MiB FP16)
    // =========================================================================
    const uint64_t embed_table_offset = writer.offset();
    if (!emit_embed_tokens_fp16(reader.get(), &tracker, opts.synthetic, strict_real,
                                writer, model_sha, embed_table_offset, next_tid,
                                opts.seed, dense_descs, &err)) {
        std::fprintf(stderr, "Write embed_tokens failed: %s\n", err.c_str());
        return 1;
    }
    if (!pad_section_4k_hashed(writer, model_sha, &err)) {
        std::fprintf(stderr, "Pad embed failed: %s\n", err.c_str());
        return 1;
    }
    const uint64_t embed_table_bytes = writer.offset() - embed_table_offset;
    if (embed_table_bytes > kEmbedTableMaxBytes) {
        std::fprintf(stderr, "HOST_RAM_EMBED overflow: %llu > %llu\n",
                     static_cast<unsigned long long>(embed_table_bytes),
                     static_cast<unsigned long long>(kEmbedTableMaxBytes));
        return 1;
    }
    std::printf("[q4_packer] Section 5 HOST_RAM_EMBED: %llu B (%.2f MiB)\n",
                static_cast<unsigned long long>(embed_table_bytes),
                static_cast<double>(embed_table_bytes) / (1024.0 * 1024.0));
    std::fflush(stdout);

    if (dense_descs.size() > max_dense_descs) {
        std::fprintf(stderr, "Dense manifest overflow: %zu > %u\n", dense_descs.size(), max_dense_descs);
        return 1;
    }

    // =========================================================================
    // Section 6: slab_4p5 (ALL layers, NVFP4 4.5-bpw, 1,773,568 B/slot)
    // =========================================================================
    const uint64_t slab_4p5_offset = writer.offset();
    std::vector<Q4kExpertSlotEntry> slot_entries(total_experts);
    bool used_fp8_block128 = opts.fp8_block128;

    for (uint32_t l = 0; l < opts.num_layers; ++l) {
        const bool is_qsa = ((l % 4u) == 3u);
        const bool is_bnd = is_boundary_layer(l, opts.num_layers);
        for (uint32_t e_base = 0; e_base < opts.experts_per_layer; e_base += nthreads) {
            const uint32_t batch = std::min(nthreads, opts.experts_per_layer - e_base);
            auto run_one = [&](uint32_t ti) {
                const uint32_t e = e_base + ti;
                WorkerScratch& ws = workers[ti];
                ws.ok = false;
                ws.err.clear();
                ws.crc = 0;
                ws.used_fp8 = false;
                if (!load_expert_f32(reader.get(), &tracker, opts.synthetic, opts.fp8_block128,
                                     l, e, opts.seed, ws.gate_f32, ws.up_f32, ws.down_f32,
                                     &ws.used_fp8, &ws.err)) {
                    return;
                }
                Q4Error perr = pack_nvfp4_expert_slot(ws.gate_f32.data(), ws.up_f32.data(),
                                                      ws.down_f32.data(), *ws.slot_4p5, &ws.crc, opts.slab_mse_clip);
                if (perr != Q4Error::OK) {
                    ws.err = "pack_nvfp4_expert_slot failed";
                    return;
                }
                ws.ok = true;
            };

            if (batch == 1u) {
                run_one(0);
            } else {
                std::vector<std::thread> ths;
                ths.reserve(batch);
                for (uint32_t ti = 0; ti < batch; ++ti) ths.emplace_back(run_one, ti);
                for (auto& th : ths) th.join();
            }

            for (uint32_t ti = 0; ti < batch; ++ti) {
                const uint32_t e = e_base + ti;
                const uint32_t idx = l * opts.experts_per_layer + e;
                WorkerScratch& ws = workers[ti];
                if (!ws.ok) {
                    std::fprintf(stderr, "Failed packing 4.5-bpw L%u E%u: %s\n", l, e, ws.err.c_str());
                    return 1;
                }
                if (ws.used_fp8) used_fp8_block128 = true;

                Q4kExpertSlotEntry& ent = slot_entries[idx];
                std::memset(&ent, 0, sizeof(ent));
                ent.file_offset_4p5  = writer.offset();
                ent.file_offset_3p5  = 0ULL;
                ent.crc32c_4p5       = ws.crc;
                ent.crc32c_3p5       = 0u;
                ent.layer_id         = static_cast<uint16_t>(l);
                ent.expert_id        = static_cast<uint16_t>(e);
                ent.imatrix_priority = is_bnd ? 0xFFFFu : static_cast<uint16_t>(opts.experts_per_layer - e);
                ent.flags            = static_cast<uint8_t>(
                    (is_qsa ? static_cast<uint8_t>(Q4K_SLOT_IS_QSA_LAYER) : uint8_t{0}) |
                    (is_bnd ? static_cast<uint8_t>(Q4K_SLOT_BOUNDARY_4P5_SEALED) : uint8_t{0}));
                ent.sealed_format_id = static_cast<uint8_t>(
                    is_bnd ? Q4ExpertFormatId::NVFP4_4_5BPW : Q4ExpertFormatId::Q3_SYM_E4M3);

                model_sha.update(ws.slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot));
                if (!writer.write_all(ws.slot_4p5.get(), sizeof(Q4Nvfp4ExpertSlot), &err)) {
                    std::fprintf(stderr, "Write slab_4p5 failed: %s\n", err.c_str());
                    return 1;
                }
            }
        }
        if (((l + 1u) % 8u) == 0u || (l + 1u) == opts.num_layers) {
            std::printf("[q4_packer] slab_4p5 progress: %u/%u layers\n", l + 1u, opts.num_layers);
            std::fflush(stdout);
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
        for (uint32_t e_base = 0; e_base < opts.experts_per_layer; e_base += nthreads) {
            const uint32_t batch = std::min(nthreads, opts.experts_per_layer - e_base);
            auto run_one = [&](uint32_t ti) {
                const uint32_t e = e_base + ti;
                WorkerScratch& ws = workers[ti];
                ws.ok = false;
                ws.err.clear();
                ws.crc = 0;
                ws.used_fp8 = false;
                if (!load_expert_f32(reader.get(), &tracker, opts.synthetic, opts.fp8_block128,
                                     l, e, opts.seed, ws.gate_f32, ws.up_f32, ws.down_f32,
                                     &ws.used_fp8, &ws.err)) {
                    return;
                }
                Q4Error perr = pack_cold3p5_expert_slot(ws.gate_f32.data(), ws.up_f32.data(),
                                                        ws.down_f32.data(), l, opts.num_layers,
                                                        *ws.slot_3p5, &ws.crc, opts.slab_mse_clip);
                if (perr != Q4Error::OK) {
                    ws.err = "pack_cold3p5_expert_slot failed (err=" +
                             std::to_string(static_cast<unsigned>(perr)) + ")";
                    return;
                }
                ws.ok = true;
            };

            if (batch == 1u) {
                run_one(0);
            } else {
                std::vector<std::thread> ths;
                ths.reserve(batch);
                for (uint32_t ti = 0; ti < batch; ++ti) ths.emplace_back(run_one, ti);
                for (auto& th : ths) th.join();
            }

            for (uint32_t ti = 0; ti < batch; ++ti) {
                const uint32_t e = e_base + ti;
                const uint32_t idx = l * opts.experts_per_layer + e;
                WorkerScratch& ws = workers[ti];
                if (!ws.ok) {
                    std::fprintf(stderr, "Failed packing 3.5-bpw L%u E%u: %s\n", l, e, ws.err.c_str());
                    return 1;
                }
                if (ws.used_fp8) used_fp8_block128 = true;

                Q4kExpertSlotEntry& ent = slot_entries[idx];
                ent.file_offset_3p5 = writer.offset();
                ent.crc32c_3p5      = ws.crc;

                model_sha.update(ws.slot_3p5.get(), sizeof(Q4Cold3p5ExpertSlot));
                if (!writer.write_all(ws.slot_3p5.get(), sizeof(Q4Cold3p5ExpertSlot), &err)) {
                    std::fprintf(stderr, "Write slab_3p5 failed: %s\n", err.c_str());
                    return 1;
                }
                ++written_3p5;
            }
        }
        if (((l + 1u) % 8u) == 0u || (l + 1u) == opts.num_layers - 2u) {
            std::printf("[q4_packer] slab_3p5 progress: %u/%u experts\n", written_3p5, slab_3p5_count);
            std::fflush(stdout);
        }
    }
    const uint64_t slab_3p5_bytes = writer.offset() - slab_3p5_offset;

    if (written_3p5 != slab_3p5_count) {
        std::fprintf(stderr, "Internal error: written_3p5=%u != expected=%u\n",
                     written_3p5, slab_3p5_count);
        return 1;
    }

    // Strict unmatched-key audit: hard-fail if ANY non-vision / non-engram safetensors key went unmatched!
    if (!opts.synthetic && reader != nullptr) {
        std::vector<std::string> unmatched;
        for (const std::string& key : reader->tensor_names()) {
            if (is_ignored_safetensors_key(key)) continue;
            if (!tracker.contains(key)) {
                unmatched.push_back(key);
            }
        }
        if (!unmatched.empty()) {
            std::fprintf(stderr, "HARD FAIL: %zu non-vision/non-engram safetensors keys went unmatched!\n",
                         unmatched.size());
            for (size_t i = 0; i < std::min<size_t>(unmatched.size(), 32u); ++i) {
                std::fprintf(stderr, "  unmatched[%zu]: %s\n", i, unmatched[i].c_str());
            }
            return 1;
        }
        std::printf("[q4_packer] Unmatched-key audit PASS: 0 unmatched non-vision/non-engram keys (%zu matched)\n",
                    tracker.count());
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
