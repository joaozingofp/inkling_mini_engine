#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "checksum.h"
#include "nocow_io.h"

#include "qwen4/engram_format.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/q4k_format.h"

namespace {

using namespace qwen4;
using namespace qwen4::packer;

struct InspectOptions {
    std::string target_path;
    std::string bind_engram_path;
    bool        allow_cow_dev    = false;
    bool        verify_all_slots = false;
    bool        quiet            = false;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s <file.q4k|file.engram> [options]\n"
        "Options:\n"
        "  --allow-cow-dev           Do not fail if FS_NOCOW_FL is not set\n"
        "  --verify-all-slots        Verify CRC32C of every expert slot via O_DIRECT\n"
        "  --bind-engram <e.engram>  Verify .q4k header.engram_sha256 matches .engram\n"
        "  --quiet                   Minimal output\n",
        prog);
}

bool parse_args(int argc, char** argv, InspectOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--allow-cow-dev") {
            opts.allow_cow_dev = true;
        } else if (arg == "--verify-all-slots") {
            opts.verify_all_slots = true;
        } else if (arg == "--quiet" || arg == "-q") {
            opts.quiet = true;
        } else if (arg == "--bind-engram") {
            if (i + 1 >= argc) return false;
            opts.bind_engram_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (!arg.empty() && arg[0] != '-') {
            opts.target_path = arg;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return !opts.target_path.empty();
}

bool inspect_engram(const DirectFileReader& reader,
                    const EngramFileHeader& hdr,
                    const InspectOptions& opts) {
    if (hdr.version != kEngramVersion || hdr.header_size != kEngramHeaderSize) {
        std::fprintf(stderr, "FAIL: invalid engram version=%u header_size=%u\n",
                     hdr.version, hdr.header_size);
        return false;
    }

    const uint32_t calc_crc = crc32c_bytes(&hdr, offsetof(EngramFileHeader, header_crc32c));
    if (calc_crc != hdr.header_crc32c) {
        std::fprintf(stderr, "FAIL: engram header_crc32c mismatch (hdr=0x%08x calc=0x%08x)\n",
                     hdr.header_crc32c, calc_crc);
        return false;
    }

    const auto dtype = static_cast<EngramRowDtype>(hdr.row_dtype);
    const uint32_t exp_stride = engram_row_stride(dtype);
    const uint32_t exp_rpp    = engram_rows_per_page(dtype);
    if (exp_stride == 0 || exp_rpp == 0 ||
        hdr.row_stride_bytes != exp_stride ||
        hdr.rows_per_4k_page != exp_rpp ||
        hdr.row_stride_bytes * hdr.rows_per_4k_page > kPageAlignBytes) {
        std::fprintf(stderr, "FAIL: invalid engram row geometry (dtype=%u stride=%u rpp=%u)\n",
                     hdr.row_dtype, hdr.row_stride_bytes, hdr.rows_per_4k_page);
        return false;
    }

    if (hdr.row_width != kEngramRowWidth ||
        hdr.layer_id != kEngramLayerId ||
        hdr.eos_token_id != kEosTokenId ||
        hdr.ple_conv_dilation != kPleConvDilation) {
        std::fprintf(stderr, "FAIL: engram metadata mismatch (width=%u layer=%u eos=%u dil=%u)\n",
                     hdr.row_width, hdr.layer_id, hdr.eos_token_id, hdr.ple_conv_dilation);
        return false;
    }

    const uint64_t exp_pages = (hdr.num_rows + hdr.rows_per_4k_page - 1ULL) / hdr.rows_per_4k_page;
    const uint64_t exp_file_size = static_cast<uint64_t>(kEngramHeaderSize) + exp_pages * kPageAlignBytes;
    if (hdr.num_4k_pages != exp_pages || reader.file_size() != exp_file_size) {
        std::fprintf(stderr, "FAIL: engram size mismatch (pages=%llu exp=%llu file=%llu exp=%llu)\n",
                     static_cast<unsigned long long>(hdr.num_4k_pages),
                     static_cast<unsigned long long>(exp_pages),
                     static_cast<unsigned long long>(reader.file_size()),
                     static_cast<unsigned long long>(exp_file_size));
        return false;
    }

    // Stream all 4 KiB data pages via pread(O_DIRECT) and verify engram_sha256.
    constexpr size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
    AlignedBuffer buf;
    if (!buf.allocate(kChunkBytes, kPage4K)) {
        std::fprintf(stderr, "FAIL: O_DIRECT buffer allocation failed\n");
        return false;
    }

    Sha256Hasher sha;
    uint64_t off = kEngramHeaderSize;
    std::string err;
    while (off < reader.file_size()) {
        size_t take = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, reader.file_size() - off));
        if (!reader.pread_aligned(off, buf.data(), take, &err)) {
            std::fprintf(stderr, "FAIL: O_DIRECT read failed at 0x%llx: %s\n",
                         static_cast<unsigned long long>(off), err.c_str());
            return false;
        }
        sha.update(buf.data(), take);
        off += take;
    }
    auto calc_sha = sha.finalize();
    if (std::memcmp(calc_sha.data(), hdr.engram_sha256, 32) != 0) {
        std::fprintf(stderr, "FAIL: engram_sha256 mismatch (hdr=%s calc=%s)\n",
                     sha256_to_hex(hdr.engram_sha256).c_str(),
                     sha256_to_hex(calc_sha.data()).c_str());
        return false;
    }

    if (!opts.quiet) {
        std::printf("[q4_inspect] ENGRAM PASS: %s\n"
                    "  rows=%llu dtype=%u stride=%u B rows/4k=%u pages=%llu eos=%u dil=%u\n"
                    "  engram_sha256=%s\n",
                    opts.target_path.c_str(),
                    static_cast<unsigned long long>(hdr.num_rows),
                    hdr.row_dtype, hdr.row_stride_bytes, hdr.rows_per_4k_page,
                    static_cast<unsigned long long>(hdr.num_4k_pages),
                    hdr.eos_token_id, hdr.ple_conv_dilation,
                    sha256_to_hex(hdr.engram_sha256).c_str());
    }
    return true;
}

bool inspect_q4k(const DirectFileReader& reader,
                 const Q4kFileHeader& hdr,
                 const InspectOptions& opts) {
    if (hdr.version_major != kQ4kVersionMajor ||
        hdr.version_minor != kQ4kVersionMinor ||
        hdr.header_size != kQ4kHeaderSize) {
        std::fprintf(stderr, "FAIL: invalid q4k version=%u.%u header_size=%u\n",
                     hdr.version_major, hdr.version_minor, hdr.header_size);
        return false;
    }

    const uint32_t calc_crc = crc32c_bytes(&hdr, offsetof(Q4kFileHeader, header_crc32c));
    if (calc_crc != hdr.header_crc32c) {
        std::fprintf(stderr, "FAIL: q4k header_crc32c mismatch (hdr=0x%08x calc=0x%08x)\n",
                     hdr.header_crc32c, calc_crc);
        return false;
    }

    // Verify locked Qwen4-35B-A3B invariants.
    if (hdr.vocab_size != kVocabSize ||
        hdr.eos_token_id != kEosTokenId ||
        hdr.hidden_dim != kHiddenDim ||
        hdr.moe_inter != kMoeInterDim ||
        hdr.qsa_rotary_dim != kQsaRotaryDim ||
        hdr.hc_lowrank != kHcLowRank ||
        hdr.ple_conv_dilation != kPleConvDilation ||
        hdr.slot_4p5_bytes != kSlot4p5Bytes ||
        hdr.slot_3p5_bytes != kSlot3p5Bytes) {
        std::fprintf(stderr, "FAIL: q4k architecture invariants mismatch\n");
        return false;
    }

    uint64_t exp_layer_mask = 0ULL;
    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
        if ((l % 4u) == 3u) exp_layer_mask |= (1ULL << l);
    }
    const uint64_t exp_ple_mask = (hdr.num_layers >= 2u) ? kPleLayerMask40 : 0ULL;
    if (hdr.layer_types_mask != exp_layer_mask || hdr.ple_layer_mask != exp_ple_mask) {
        std::fprintf(stderr, "FAIL: layer_types_mask=0x%llx (exp 0x%llx) ple_layer_mask=0x%llx (exp 0x%llx)\n",
                     static_cast<unsigned long long>(hdr.layer_types_mask),
                     static_cast<unsigned long long>(exp_layer_mask),
                     static_cast<unsigned long long>(hdr.ple_layer_mask),
                     static_cast<unsigned long long>(exp_ple_mask));
        return false;
    }

    const uint32_t exp_total = hdr.num_layers * hdr.experts_per_layer;
    const uint32_t exp_3p5   = expected_slab_3p5_expert_count(hdr.num_layers, hdr.experts_per_layer);
    if (hdr.total_routed_experts != exp_total || hdr.slab_3p5_expert_count != exp_3p5) {
        std::fprintf(stderr, "FAIL: expert counts mismatch (total=%u/%u slab_3p5=%u/%u)\n",
                     hdr.total_routed_experts, exp_total, hdr.slab_3p5_expert_count, exp_3p5);
        return false;
    }

    // Budget caps & 4 KiB alignment checks.
    if (hdr.pinned_static_bytes > kPinnedStaticMaxBytes ||
        hdr.mtp_head_bytes > kMtpHeadMaxWeightBytes ||
        hdr.embed_table_bytes > kEmbedTableMaxBytes) {
        std::fprintf(stderr, "FAIL: VRAM/RAM section budget cap exceeded\n");
        return false;
    }

    // Hardened real 40-layer completeness checks (reject silently dropped dense/MTP/embed weights).
    const bool is_real_40l = (hdr.num_layers == 40u) && ((hdr.flags & Q4K_FLAG_SYNTHETIC) == 0u);
    if (is_real_40l) {
        constexpr uint64_t kRealMinPinnedStaticBytes = 1400ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kRealMinMtpHeadBytes      = 450ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kRealExactEmbedBytes      = 1017118720ULL;
        constexpr uint32_t kRealMinDenseTensors      = 1300u;
        constexpr uint32_t kRealMinMtpTensors        = 40u;
        if (hdr.embed_table_bytes != kRealExactEmbedBytes) {
            std::fprintf(stderr, "FAIL: real 40L embed_table_bytes=%llu != expected %llu\n",
                         static_cast<unsigned long long>(hdr.embed_table_bytes),
                         static_cast<unsigned long long>(kRealExactEmbedBytes));
            return false;
        }
        if (hdr.pinned_static_bytes < kRealMinPinnedStaticBytes) {
            std::fprintf(stderr, "FAIL: real 40L pinned_static_bytes=%llu < min %llu (1400 MiB)\n",
                         static_cast<unsigned long long>(hdr.pinned_static_bytes),
                         static_cast<unsigned long long>(kRealMinPinnedStaticBytes));
            return false;
        }
        if (hdr.mtp_head_bytes < kRealMinMtpHeadBytes) {
            std::fprintf(stderr, "FAIL: real 40L mtp_head_bytes=%llu < min %llu (450 MiB)\n",
                         static_cast<unsigned long long>(hdr.mtp_head_bytes),
                         static_cast<unsigned long long>(kRealMinMtpHeadBytes));
            return false;
        }
        if (hdr.dense_tensor_count < kRealMinDenseTensors) {
            std::fprintf(stderr, "FAIL: real 40L dense_tensor_count=%u < min %u\n",
                         hdr.dense_tensor_count, kRealMinDenseTensors);
            return false;
        }
        if (hdr.mtp_tensor_count < kRealMinMtpTensors) {
            std::fprintf(stderr, "FAIL: real 40L mtp_tensor_count=%u < min %u\n",
                         hdr.mtp_tensor_count, kRealMinMtpTensors);
            return false;
        }
    }

    const uint64_t aligned_fields[] = {
        hdr.slot_index_offset, hdr.slot_index_bytes,
        hdr.dense_manifest_offset, hdr.dense_manifest_bytes,
        hdr.pinned_static_offset, hdr.pinned_static_bytes,
        hdr.mtp_head_offset, hdr.mtp_head_bytes,
        hdr.embed_table_offset, hdr.embed_table_bytes,
        hdr.slab_4p5_offset, hdr.slab_4p5_bytes,
        hdr.slab_3p5_offset, hdr.slab_3p5_bytes,
    };
    for (uint64_t v : aligned_fields) {
        if (!is_aligned(v, kPageAlignBytes)) {
            std::fprintf(stderr, "FAIL: section offset/size 0x%llx not 4 KiB-aligned\n",
                         static_cast<unsigned long long>(v));
            return false;
        }
    }

    // Read Section 1 (Q4kExpertSlotEntry[]) via O_DIRECT and enforce HQ-1..HQ-3.
    AlignedBuffer idx_buf;
    if (!idx_buf.allocate(static_cast<size_t>(hdr.slot_index_bytes), kPage4K)) {
        std::fprintf(stderr, "FAIL: slot index buffer alloc failed\n");
        return false;
    }
    std::string err;
    if (!reader.pread_aligned(hdr.slot_index_offset, idx_buf.data(),
                              static_cast<size_t>(hdr.slot_index_bytes), &err)) {
        std::fprintf(stderr, "FAIL: O_DIRECT read of slot index failed: %s\n", err.c_str());
        return false;
    }

    const auto* entries = reinterpret_cast<const Q4kExpertSlotEntry*>(idx_buf.data());
    uint32_t boundary_count = 0;
    uint32_t interior_count = 0;
    for (uint32_t i = 0; i < hdr.total_routed_experts; ++i) {
        const Q4kExpertSlotEntry& e = entries[i];
        Q4Error verr = validate_q4k_slot_entry(e, hdr.num_layers);
        if (verr != Q4Error::OK) {
            std::fprintf(stderr, "FAIL: HQ-1/HQ-3 violation on slot %u (L%u E%u): err=%u\n",
                         i, e.layer_id, e.expert_id, static_cast<unsigned>(verr));
            return false;
        }
        if (!is_aligned(e.file_offset_4p5, kPageAlignBytes) ||
            e.file_offset_4p5 + kSlot4p5Bytes > reader.file_size()) {
            std::fprintf(stderr, "FAIL: invalid 4.5-bpw slot offset on L%u E%u\n", e.layer_id, e.expert_id);
            return false;
        }
        if ((e.flags & Q4K_SLOT_BOUNDARY_4P5_SEALED) != 0u) {
            ++boundary_count;
        } else {
            ++interior_count;
            if (!is_aligned(e.file_offset_3p5, kPageAlignBytes) ||
                e.file_offset_3p5 + kSlot3p5Bytes > reader.file_size()) {
                std::fprintf(stderr, "FAIL: invalid 3.5-bpw slot offset on L%u E%u\n", e.layer_id, e.expert_id);
                return false;
            }
        }
    }
    if (interior_count != hdr.slab_3p5_expert_count) {
        std::fprintf(stderr, "FAIL: interior_count=%u != slab_3p5_expert_count=%u\n",
                     interior_count, hdr.slab_3p5_expert_count);
        return false;
    }

    // Read Section 2 (Q4kDenseTensorDesc[]) via O_DIRECT and verify dense tensor CRCs.
    if (hdr.dense_manifest_bytes > 0) {
        AlignedBuffer dm_buf;
        if (!dm_buf.allocate(static_cast<size_t>(hdr.dense_manifest_bytes), kPage4K)) {
            std::fprintf(stderr, "FAIL: dense manifest buffer alloc failed\n");
            return false;
        }
        if (!reader.pread_aligned(hdr.dense_manifest_offset, dm_buf.data(),
                                  static_cast<size_t>(hdr.dense_manifest_bytes), &err)) {
            std::fprintf(stderr, "FAIL: O_DIRECT read of dense manifest failed: %s\n", err.c_str());
            return false;
        }
        const auto* descs = reinterpret_cast<const Q4kDenseTensorDesc*>(dm_buf.data());
        const uint32_t max_descs = static_cast<uint32_t>(hdr.dense_manifest_bytes / sizeof(Q4kDenseTensorDesc));
        const uint32_t min_descs = hdr.dense_tensor_count + hdr.mtp_tensor_count;
        if (min_descs > max_descs) {
            std::fprintf(stderr, "FAIL: dense manifest count exceeds section size\n");
            return false;
        }
        constexpr size_t kDenseChunkBytes = 4ULL * 1024ULL * 1024ULL;
        std::vector<uint8_t> tmp_dense(kDenseChunkBytes);
        uint32_t seen_pinned = 0;
        uint32_t seen_mtp = 0;
        uint32_t seen_embed = 0;
        float nvfp4_ts_min = std::numeric_limits<float>::infinity();
        float nvfp4_ts_max = 0.0f;
        uint32_t nvfp4_ts_count = 0;
        for (uint32_t i = 0; i < max_descs; ++i) {
            const Q4kDenseTensorDesc& d = descs[i];
            if (d.byte_size == 0) {
                // Zero-padded tail after active descriptors — verify all remaining manifest bytes are zero.
                if (i < min_descs) {
                    std::fprintf(stderr, "FAIL: empty dense descriptor at index %u\n", i);
                    return false;
                }
                const uint8_t* tail_ptr = dm_buf.data() + static_cast<size_t>(i) * sizeof(Q4kDenseTensorDesc);
                const size_t tail_len = static_cast<size_t>(hdr.dense_manifest_bytes) -
                                        static_cast<size_t>(i) * sizeof(Q4kDenseTensorDesc);
                for (size_t b = 0; b < tail_len; ++b) {
                    if (tail_ptr[b] != 0u) {
                        std::fprintf(stderr, "FAIL: non-zero byte in dense_manifest zero-padded tail\n");
                        return false;
                    }
                }
                break;
            }
            if (d.tensor_id != i) {
                std::fprintf(stderr, "FAIL: dense descriptor tensor_id=%u != expected %u\n", d.tensor_id, i);
                return false;
            }
            if (!(d.tensor_scale == 0.0f || (std::isfinite(d.tensor_scale) && d.tensor_scale > 0.0f))) {
                std::fprintf(stderr, "FAIL: dense descriptor %u invalid tensor_scale=%g\n", i, d.tensor_scale);
                return false;
            }
            if (d.dtype == static_cast<uint8_t>(Q4kDenseDtype::NVFP4_NIB)) {
                const float eff_ts = q4k_effective_tensor_scale(d.tensor_scale);
                nvfp4_ts_min = std::min(nvfp4_ts_min, eff_ts);
                nvfp4_ts_max = std::max(nvfp4_ts_max, eff_ts);
                ++nvfp4_ts_count;
            }
            uint64_t base_off = 0;
            uint64_t sec_size = 0;
            if (d.residency == static_cast<uint8_t>(Q4kDenseResidency::PINNED_STATIC)) {
                base_off = hdr.pinned_static_offset;
                sec_size = hdr.pinned_static_bytes;
                ++seen_pinned;
            } else if (d.residency == static_cast<uint8_t>(Q4kDenseResidency::MTP_HEAD)) {
                base_off = hdr.mtp_head_offset;
                sec_size = hdr.mtp_head_bytes;
                ++seen_mtp;
            } else if (d.residency == static_cast<uint8_t>(Q4kDenseResidency::HOST_RAM_EMBED)) {
                base_off = hdr.embed_table_offset;
                sec_size = hdr.embed_table_bytes;
                ++seen_embed;
            } else {
                std::fprintf(stderr, "FAIL: invalid dense residency %u\n", d.residency);
                return false;
            }
            if (d.section_rel_offset + d.byte_size > sec_size) {
                std::fprintf(stderr, "FAIL: dense tensor %u out of section bounds\n", i);
                return false;
            }
            // Stream CRC32C verification in 4 MiB chunks to keep inspector RSS tiny.
            uint32_t crc_state = crc32c_init();
            uint64_t rem = d.byte_size;
            uint64_t cur = base_off + d.section_rel_offset;
            while (rem > 0) {
                size_t take = static_cast<size_t>(std::min<uint64_t>(kDenseChunkBytes, rem));
                if (!reader.pread_exact(cur, tmp_dense.data(), take, &err)) {
                    std::fprintf(stderr, "FAIL: O_DIRECT read of dense tensor %u failed: %s\n", i, err.c_str());
                    return false;
                }
                crc_state = crc32c_update(crc_state, tmp_dense.data(), take);
                cur += take;
                rem -= take;
            }
            if (crc32c_final(crc_state) != d.crc32c) {
                std::fprintf(stderr, "FAIL: dense tensor %u CRC32C mismatch\n", i);
                return false;
            }
        }
        if (is_real_40l && (seen_pinned < 1300u || seen_mtp < 40u || seen_embed < 1u)) {
            std::fprintf(stderr, "FAIL: real 40L descriptor residency counts short (pinned=%u mtp=%u embed=%u)\n",
                         seen_pinned, seen_mtp, seen_embed);
            return false;
        }
        if (!opts.quiet) {
            const float min_out = (nvfp4_ts_count > 0u) ? nvfp4_ts_min : 0.0f;
            std::printf("[q4_inspect] dense NVFP4 tensor_scale: min=%.6g max=%.6g count=%u\n",
                        min_out, nvfp4_ts_max, nvfp4_ts_count);
        }
    }

    // Verify model_sha256 over Sections 3..7 via O_DIRECT streaming reads.
    if ((hdr.flags & Q4K_FLAG_HAS_SHA256) != 0u) {
        constexpr size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
        AlignedBuffer chunk;
        if (!chunk.allocate(kChunkBytes, kPage4K)) {
            std::fprintf(stderr, "FAIL: SHA chunk alloc failed\n");
            return false;
        }
        Sha256Hasher sha;
        uint64_t off = hdr.pinned_static_offset;
        while (off < reader.file_size()) {
            size_t take = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, reader.file_size() - off));
            if (!reader.pread_aligned(off, chunk.data(), take, &err)) {
                std::fprintf(stderr, "FAIL: O_DIRECT SHA read failed at 0x%llx: %s\n",
                             static_cast<unsigned long long>(off), err.c_str());
                return false;
            }
            sha.update(chunk.data(), take);
            off += take;
        }
        auto calc_sha = sha.finalize();
        if (std::memcmp(calc_sha.data(), hdr.model_sha256, 32) != 0) {
            std::fprintf(stderr, "FAIL: model_sha256 mismatch (hdr=%s calc=%s)\n",
                         sha256_to_hex(hdr.model_sha256).c_str(),
                         sha256_to_hex(calc_sha.data()).c_str());
            return false;
        }
    }

    // Verify bit-exact CRC32C of expert slots via pread(O_DIRECT).
    AlignedBuffer slot45_buf;
    AlignedBuffer slot35_buf;
    if (!slot45_buf.allocate(sizeof(Q4Nvfp4ExpertSlot), kPage4K) ||
        !slot35_buf.allocate(sizeof(Q4Cold3p5ExpertSlot), kPage4K)) {
        std::fprintf(stderr, "FAIL: slot verify buffer alloc failed\n");
        return false;
    }

    const bool check_all = opts.verify_all_slots || (hdr.total_routed_experts <= 512u);
    uint32_t verified_4p5 = 0;
    uint32_t verified_3p5 = 0;

    for (uint32_t i = 0; i < hdr.total_routed_experts; ++i) {
        if (!check_all && (i % 64u) != 0u && i != hdr.total_routed_experts - 1u) {
            continue;
        }
        const Q4kExpertSlotEntry& e = entries[i];

        // 4.5-bpw slot O_DIRECT read + CRC32C check
        if (!reader.pread_aligned(e.file_offset_4p5, slot45_buf.data(), sizeof(Q4Nvfp4ExpertSlot), &err)) {
            std::fprintf(stderr, "FAIL: O_DIRECT read 4.5 slot L%u E%u: %s\n", e.layer_id, e.expert_id, err.c_str());
            return false;
        }
        const auto* s45 = reinterpret_cast<const Q4Nvfp4ExpertSlot*>(slot45_buf.data());
        const uint32_t planes_crc = crc32c_bytes(s45, offsetof(Q4Nvfp4ExpertSlot, meta_tail));
        const uint32_t full_crc   = crc32c_bytes(s45, sizeof(Q4Nvfp4ExpertSlot));
        if (s45->meta_tail.fmt_id != static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW) ||
            s45->meta_tail.crc32c != planes_crc ||
            e.crc32c_4p5 != full_crc) {
            std::fprintf(stderr, "FAIL: 4.5-bpw CRC32C/fmt mismatch on L%u E%u\n", e.layer_id, e.expert_id);
            return false;
        }
        ++verified_4p5;

        // 3.5-bpw slot O_DIRECT read + CRC32C + zero-preserving codebook check
        if ((e.flags & Q4K_SLOT_BOUNDARY_4P5_SEALED) == 0u) {
            if (!reader.pread_aligned(e.file_offset_3p5, slot35_buf.data(), sizeof(Q4Cold3p5ExpertSlot), &err)) {
                std::fprintf(stderr, "FAIL: O_DIRECT read 3.5 slot L%u E%u: %s\n", e.layer_id, e.expert_id, err.c_str());
                return false;
            }
            const auto* s35 = reinterpret_cast<const Q4Cold3p5ExpertSlot*>(slot35_buf.data());
            const uint32_t p35_crc = crc32c_bytes(s35, offsetof(Q4Cold3p5ExpertSlot, meta_tail));
            const uint32_t f35_crc = crc32c_bytes(s35, sizeof(Q4Cold3p5ExpertSlot));
            if (s35->meta_tail.fmt_id != static_cast<uint32_t>(Q4ExpertFormatId::Q3_SYM_E4M3) ||
                validate_q3_mag_lut(s35->meta_tail.mag_lut) != Q4Error::OK ||
                s35->meta_tail.crc32c != p35_crc ||
                e.crc32c_3p5 != f35_crc) {
                std::fprintf(stderr, "FAIL: 3.5-bpw CRC32C/fmt/codebook mismatch on L%u E%u\n",
                             e.layer_id, e.expert_id);
                return false;
            }
            ++verified_3p5;
        }
    }

    // Optional cross-file .engram SHA-256 binding check.
    if (!opts.bind_engram_path.empty()) {
        DirectFileReader ereader;
        if (!ereader.open(opts.bind_engram_path, &err)) {
            std::fprintf(stderr, "FAIL: cannot open bound engram '%s': %s\n",
                         opts.bind_engram_path.c_str(), err.c_str());
            return false;
        }
        AlignedBuffer ehdr_buf;
        if (!ehdr_buf.allocate(kPage4K, kPage4K) ||
            !ereader.pread_aligned(0, ehdr_buf.data(), kPage4K, &err)) {
            std::fprintf(stderr, "FAIL: cannot read bound engram header: %s\n", err.c_str());
            return false;
        }
        const auto* ehdr = reinterpret_cast<const EngramFileHeader*>(ehdr_buf.data());
        if (!has_valid_engram_magic(*ehdr) ||
            std::memcmp(ehdr->engram_sha256, hdr.engram_sha256, 32) != 0) {
            std::fprintf(stderr, "FAIL: .q4k engram_sha256 does not match bound .engram\n");
            return false;
        }
    }

    if (!opts.quiet) {
        constexpr double kMiB = 1024.0 * 1024.0;
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        std::printf("[q4_inspect] Q4K PASS: %s\n"
                    "  version=%u.%u layers=%u experts/L=%u boundary_sealed=%u slab_3p5=%u\n"
                    "  layer_types_mask=0x%llx ple_layer_mask=0x%llx qsa_rotary_dim=%u hc_lowrank=%u eos=%u\n"
                    "  dense_tensors=%u mtp_tensors=%u O_DIRECT_verified=(4.5:%u, 3.5:%u)\n"
                    "  sections:\n"
                    "    [0] header         : %12llu B (offset 0x%010llx)\n"
                    "    [1] slot_index     : %12llu B (offset 0x%010llx)\n"
                    "    [2] dense_manifest : %12llu B (offset 0x%010llx)\n"
                    "    [3] pinned_static  : %12llu B (%7.2f MiB <= %.0f MiB)\n"
                    "    [4] mtp_head       : %12llu B (%7.2f MiB <= %.0f MiB)\n"
                    "    [5] embed_table    : %12llu B (%7.2f MiB <= %.0f MiB)\n"
                    "    [6] slab_4p5       : %12llu B (%7.3f GiB)\n"
                    "    [7] slab_3p5       : %12llu B (%7.3f GiB)\n"
                    "    TOTAL file_size    : %12llu B (%7.3f GiB)\n"
                    "  model_sha256=%s\n"
                    "  engram_sha256=%s\n",
                    opts.target_path.c_str(),
                    hdr.version_major, hdr.version_minor,
                    hdr.num_layers, hdr.experts_per_layer, boundary_count, hdr.slab_3p5_expert_count,
                    static_cast<unsigned long long>(hdr.layer_types_mask),
                    static_cast<unsigned long long>(hdr.ple_layer_mask),
                    hdr.qsa_rotary_dim, hdr.hc_lowrank, hdr.eos_token_id,
                    hdr.dense_tensor_count, hdr.mtp_tensor_count,
                    verified_4p5, verified_3p5,
                    static_cast<unsigned long long>(hdr.header_size), 0ULL,
                    static_cast<unsigned long long>(hdr.slot_index_bytes),
                    static_cast<unsigned long long>(hdr.slot_index_offset),
                    static_cast<unsigned long long>(hdr.dense_manifest_bytes),
                    static_cast<unsigned long long>(hdr.dense_manifest_offset),
                    static_cast<unsigned long long>(hdr.pinned_static_bytes),
                    static_cast<double>(hdr.pinned_static_bytes) / kMiB,
                    static_cast<double>(kPinnedStaticMaxBytes) / kMiB,
                    static_cast<unsigned long long>(hdr.mtp_head_bytes),
                    static_cast<double>(hdr.mtp_head_bytes) / kMiB,
                    static_cast<double>(kMtpHeadMaxWeightBytes) / kMiB,
                    static_cast<unsigned long long>(hdr.embed_table_bytes),
                    static_cast<double>(hdr.embed_table_bytes) / kMiB,
                    static_cast<double>(kEmbedTableMaxBytes) / kMiB,
                    static_cast<unsigned long long>(hdr.slab_4p5_bytes),
                    static_cast<double>(hdr.slab_4p5_bytes) / kGiB,
                    static_cast<unsigned long long>(hdr.slab_3p5_bytes),
                    static_cast<double>(hdr.slab_3p5_bytes) / kGiB,
                    static_cast<unsigned long long>(reader.file_size()),
                    static_cast<double>(reader.file_size()) / kGiB,
                    sha256_to_hex(hdr.model_sha256).c_str(),
                    sha256_to_hex(hdr.engram_sha256).c_str());
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    InspectOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    DirectFileReader reader;
    std::string err;
    if (!reader.open(opts.target_path, &err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }

    bool ioctl_supported = false;
    bool nocow = check_fd_nocow(reader.fd(), &ioctl_supported, &err);
    if (!nocow && !opts.allow_cow_dev) {
        std::fprintf(stderr, "FAIL: FS_NOCOW_FL not set on '%s' (ioctl_supported=%d: %s)\n",
                     opts.target_path.c_str(), ioctl_supported ? 1 : 0, err.c_str());
        return 1;
    }

    if (reader.file_size() < kPage4K || !is_aligned(reader.file_size(), kPage4K)) {
        std::fprintf(stderr, "FAIL: file size %llu is not a non-zero multiple of 4096\n",
                     static_cast<unsigned long long>(reader.file_size()));
        return 1;
    }

    AlignedBuffer hdr_buf;
    if (!hdr_buf.allocate(kPage4K, kPage4K) ||
        !reader.pread_aligned(0, hdr_buf.data(), kPage4K, &err)) {
        std::fprintf(stderr, "FAIL: O_DIRECT header read failed: %s\n", err.c_str());
        return 1;
    }

    const auto* qhdr = reinterpret_cast<const Q4kFileHeader*>(hdr_buf.data());
    if (has_valid_q4k_magic(*qhdr)) {
        return inspect_q4k(reader, *qhdr, opts) ? 0 : 1;
    }

    const auto* ehdr = reinterpret_cast<const EngramFileHeader*>(hdr_buf.data());
    if (has_valid_engram_magic(*ehdr)) {
        return inspect_engram(reader, *ehdr, opts) ? 0 : 1;
    }

    std::fprintf(stderr, "FAIL: unrecognized magic header in '%s'\n", opts.target_path.c_str());
    return 1;
}
