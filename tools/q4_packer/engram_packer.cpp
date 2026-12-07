#include "engram_packer.h"

#include "checksum.h"
#include "nocow_io.h"
#include "quant_packer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace qwen4::packer {

namespace {

bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2) return false;
    if ((n & 1ULL) == 0) return n == 2;
    if (n % 3ULL == 0) return n == 3;
    for (uint64_t d = 5; d * d <= n; d += 6) {
        if (n % d == 0 || n % (d + 2) == 0) return false;
    }
    return true;
}

uint64_t find_nth_prime_after(uint64_t start, int nth) noexcept {
    uint64_t cand = start + 1;
    int found = 0;
    while (true) {
        if (is_prime_u64(cand)) {
            ++found;
            if (found == nth) return cand;
        }
        ++cand;
    }
}

void encode_engram_row(EngramRowDtype dtype, const float row128[128], uint8_t* dst) noexcept {
    switch (dtype) {
        case EngramRowDtype::Q8_0_BLK32:
            quantize_engram_row_q8_0_blk32(row128, dst);
            break;
        case EngramRowDtype::NVFP4_E2M1_E4M3:
            quantize_engram_row_nvfp4(row128, dst);
            break;
        case EngramRowDtype::BF16: {
            for (int i = 0; i < 128; ++i) {
                uint16_t b = f32_to_bf16(row128[i]);
                std::memcpy(dst + i * 2, &b, 2);
            }
            break;
        }
        case EngramRowDtype::FP16: {
            for (int i = 0; i < 128; ++i) {
                uint16_t h = f32_to_fp16(row128[i]);
                std::memcpy(dst + i * 2, &h, 2);
            }
            break;
        }
    }
}

void decode_raw_rows_to_f32(SafeDType dt,
                            const uint8_t* raw,
                            size_t count,
                            float weight_scale,
                            float* dst) noexcept {
    if (dt == SafeDType::F32) {
        for (size_t i = 0; i < count; ++i) {
            float v = 0.0f;
            std::memcpy(&v, raw + i * 4, 4);
            dst[i] = v * weight_scale;
        }
    } else if (dt == SafeDType::BF16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + i * 2, 2);
            dst[i] = bf16_to_f32(b) * weight_scale;
        }
    } else if (dt == SafeDType::F16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw + i * 2, 2);
            dst[i] = fp16_to_f32(h) * weight_scale;
        }
    } else if (dt == SafeDType::F8_E4M3) {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = decode_e4m3fn_signed(raw[i]) * weight_scale;
        }
    } else {
        std::memset(dst, 0, count * sizeof(float));
    }
}

std::string find_ple_prefix(const SafeTensorsReader& reader) {
    if (reader.has_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")) {
        return "model.language_model.layers.1.ple.ple_embedding.";
    }
    if (reader.has_tensor("layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")) {
        return "layers.1.ple.ple_embedding.";
    }
    return "";
}

}  // namespace

void fill_default_engram_hash_tables(uint64_t num_rows,
                                     uint64_t hash_base[16],
                                     uint64_t hash_size[16],
                                     uint64_t hash_p1[16],
                                     uint64_t hash_p2[16],
                                     uint64_t hash_p3[8],
                                     uint64_t hash_salt[16]) noexcept {
    // Exact upstream modeling_qwen4_moe.py:_build_layer_multipliers(vocab=248320, ngram_size=3, layer=0, seed=0)
    constexpr uint64_t kSplitmixGamma = 0x9E3779B97F4A7C15ULL;
    constexpr uint64_t kSplitmixM1    = 0xBF58476D1CE4E5B9ULL;
    constexpr uint64_t kSplitmixM2    = 0x94D049BB133111EBULL;
    auto splitmix64_val = [](uint64_t v) noexcept -> uint64_t {
        v += kSplitmixGamma;
        v = (v ^ (v >> 30)) * kSplitmixM1;
        v = (v ^ (v >> 27)) * kSplitmixM2;
        return v ^ (v >> 31);
    };

    constexpr uint64_t kMaxLong       = (1ULL << 63) - 1ULL;
    constexpr uint64_t kMultiplierMax = kMaxLong / static_cast<uint64_t>(kVocabSize);
    constexpr uint64_t kHalfBound     = (kMultiplierMax / 2ULL > 1ULL) ? (kMultiplierMax / 2ULL) : 1ULL;
    uint64_t mult[3] = {};
    for (uint64_t idx = 0; idx < 3ULL; ++idx) {
        uint64_t seed_val = kSplitmixGamma * (idx + 1ULL);  // base_seed = 0 + 10007 * 0 = 0
        mult[idx] = 2ULL * (splitmix64_val(seed_val) % kHalfBound) + 1ULL;
    }

    if (num_rows == kEngramDefaultNumRows) {
        // Exact upstream modeling_qwen4_moe.py:814-828 — all 16 heads are exact primes
        // (sum = 160,003,408); trailing 176 rows in 160,003,584 remain unused padding.
        uint64_t acc = 0;
        for (int h = 0; h < 16; ++h) {
            uint64_t p = find_nth_prime_after(9999999ULL, h + 1);
            hash_base[h] = acc;
            hash_size[h] = p;
            acc += p;
        }
    } else {
        uint64_t chunk = num_rows / 16ULL;
        uint64_t acc = 0;
        for (int h = 0; h < 16; ++h) {
            hash_base[h] = acc;
            hash_size[h] = (h == 15) ? (num_rows - acc) : chunk;
            acc += hash_size[h];
        }
    }

    for (int h = 0; h < 16; ++h) {
        hash_p1[h]   = mult[0];
        hash_p2[h]   = mult[1];
        hash_salt[h] = 0ULL;  // 0 for upstream Qwen4
        if (h < 8) {
            hash_p3[h] = mult[2];
        }
    }
}

bool pack_engram_from_safetensors(const SafeTensorsReader& reader,
                                  const EngramPackOptions& opts,
                                  EngramPackResult* out_result,
                                  std::string* err) {
    const std::string prefix = find_ple_prefix(reader);
    if (prefix.empty()) {
        if (err) *err = "Missing layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight in safetensors";
        return false;
    }

    const uint32_t row_stride    = engram_row_stride(opts.row_dtype);
    const uint32_t rows_per_page = engram_rows_per_page(opts.row_dtype);
    if (row_stride == 0 || rows_per_page == 0) {
        if (err) *err = "Invalid EngramRowDtype";
        return false;
    }

    // Discover shard_0..shard_{K-1} (128 in real Qwen4, or fewer in synthetic safetensors tests).
    std::vector<const SafeTensorMeta*> shards;
    uint64_t total_rows = 0;
    for (uint32_t s = 0; s < kEngramShardCount; ++s) {
        std::string key = prefix + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
        const SafeTensorMeta* meta = reader.find_tensor(key);
        if (!meta) {
            if (s == 0) {
                if (err) *err = "Missing shard_0: " + key;
                return false;
            }
            break;
        }
        if (meta->shape.size() != 2 || static_cast<uint32_t>(meta->shape[1]) != kEngramRowWidth) {
            if (err) *err = "Unexpected shard shape for " + key;
            return false;
        }
        shards.push_back(meta);
        total_rows += static_cast<uint64_t>(meta->shape[0]);
    }

    // Optional weight_scale tensor (scalar or per-shard/per-row).
    std::vector<float> weight_scales;
    {
        std::string scale_key = prefix + "ngram_embedding.weight_scale";
        if (reader.has_tensor(scale_key)) {
            if (!reader.read_tensor_f32(scale_key, weight_scales, err)) {
                return false;
            }
        }
    }

    NoCowFileWriter writer;
    if (!writer.open_empty(opts.output_path, opts.allow_cow_dev, opts.overwrite, err)) {
        return false;
    }

    // Reserve 4 KiB header at offset 0.
    EngramFileHeader hdr{};
    if (!writer.write_zeros(sizeof(EngramFileHeader), err)) {
        return false;
    }

    Sha256Hasher data_sha;
    std::vector<uint8_t> page_buf(kPage4K, 0);
    uint32_t rows_in_page = 0;
    uint64_t pages_written = 0;
    uint64_t global_row = 0;

    constexpr uint64_t kChunkRows = 16384ULL;
    std::vector<uint8_t> raw_chunk;
    std::vector<float>   f32_chunk;
    std::vector<uint8_t> enc_chunk;
    const uint32_t num_threads = std::max(1u, std::min(opts.threads, 16u));

    for (size_t si = 0; si < shards.size(); ++si) {
        const SafeTensorMeta& meta = *shards[si];
        const uint64_t shard_rows = static_cast<uint64_t>(meta.shape[0]);
        const size_t elem_bytes = safedtype_elem_bytes(meta.dtype);
        if (elem_bytes == 0) {
            if (err) *err = "Unsupported shard dtype in " + meta.name;
            return false;
        }
        const size_t raw_row_bytes = static_cast<size_t>(kEngramRowWidth) * elem_bytes;

        uint64_t row_off = 0;
        while (row_off < shard_rows) {
            uint64_t take = std::min(kChunkRows, shard_rows - row_off);
            raw_chunk.resize(static_cast<size_t>(take) * raw_row_bytes);
            f32_chunk.resize(static_cast<size_t>(take) * kEngramRowWidth);
            enc_chunk.resize(static_cast<size_t>(take) * row_stride);

            if (!reader.read_raw_slice(meta,
                                       row_off * raw_row_bytes,
                                       raw_chunk.data(),
                                       raw_chunk.size(),
                                       err)) {
                return false;
            }

            const uint64_t base_global_row = global_row;
            auto encode_range = [&](uint64_t r_begin, uint64_t r_end) {
                for (uint64_t r = r_begin; r < r_end; ++r) {
                    const uint64_t gr = base_global_row + r;
                    float wscale = 1.0f;
                    if (weight_scales.size() == 1) {
                        wscale = weight_scales[0];
                    } else if (weight_scales.size() == shards.size()) {
                        wscale = weight_scales[si];
                    } else if (gr < weight_scales.size()) {
                        wscale = weight_scales[static_cast<size_t>(gr)];
                    }

                    decode_raw_rows_to_f32(meta.dtype,
                                           raw_chunk.data() + static_cast<size_t>(r) * raw_row_bytes,
                                           kEngramRowWidth,
                                           wscale,
                                           f32_chunk.data() + static_cast<size_t>(r) * kEngramRowWidth);

                    encode_engram_row(opts.row_dtype,
                                      f32_chunk.data() + static_cast<size_t>(r) * kEngramRowWidth,
                                      enc_chunk.data() + static_cast<size_t>(r) * row_stride);
                }
            };

            if (num_threads <= 1u || take < 256ULL) {
                encode_range(0, take);
            } else {
                const uint32_t workers = static_cast<uint32_t>(std::min<uint64_t>(num_threads, take));
                std::vector<std::thread> pool;
                pool.reserve(workers);
                for (uint32_t t = 0; t < workers; ++t) {
                    const uint64_t r0 = (take * t) / workers;
                    const uint64_t r1 = (take * (t + 1u)) / workers;
                    pool.emplace_back(encode_range, r0, r1);
                }
                for (auto& th : pool) th.join();
            }

            for (uint64_t r = 0; r < take; ++r) {
                std::memcpy(page_buf.data() + static_cast<size_t>(rows_in_page) * row_stride,
                            enc_chunk.data() + static_cast<size_t>(r) * row_stride,
                            row_stride);
                ++rows_in_page;
                ++global_row;
                if (rows_in_page == rows_per_page) {
                    data_sha.update(page_buf.data(), kPage4K);
                    if (!writer.write_all(page_buf.data(), kPage4K, err)) return false;
                    ++pages_written;
                    std::memset(page_buf.data(), 0, kPage4K);
                    rows_in_page = 0;
                }
            }
            row_off += take;
        }
    }

    if (rows_in_page > 0) {
        data_sha.update(page_buf.data(), kPage4K);
        if (!writer.write_all(page_buf.data(), kPage4K, err)) return false;
        ++pages_written;
    }

    // Populate EngramFileHeader.
    std::memcpy(hdr.magic, kEngramMagic, sizeof(kEngramMagic));
    hdr.version            = kEngramVersion;
    hdr.header_size        = kEngramHeaderSize;
    hdr.num_rows           = total_rows;
    hdr.row_width          = kEngramRowWidth;
    hdr.layer_id           = kEngramLayerId;
    hdr.num_bigram_hashes  = kEngramNumBigramHashes;
    hdr.num_trigram_hashes = kEngramNumTrigramHashes;
    hdr.vocab_size         = kVocabSize;
    hdr.row_dtype          = static_cast<uint32_t>(opts.row_dtype);
    hdr.row_stride_bytes   = row_stride;
    hdr.rows_per_4k_page   = rows_per_page;
    hdr.num_4k_pages       = pages_written;
    hdr.hash_seed_u64      = opts.seed;

    fill_default_engram_hash_tables(total_rows,
                                    hdr.hash_base, hdr.hash_size,
                                    hdr.hash_p1, hdr.hash_p2,
                                    hdr.hash_p3, hdr.hash_salt);

    // Override hash metadata verbatim from checkpoint buffers if present.
    std::vector<int64_t> offsets, sizes, mults;
    if (reader.has_tensor(prefix + "ngram_heads_offsets") &&
        reader.read_tensor_i64(prefix + "ngram_heads_offsets", offsets, nullptr) &&
        offsets.size() >= 16) {
        for (int h = 0; h < 16; ++h) hdr.hash_base[h] = static_cast<uint64_t>(offsets[h]);
    }
    if (reader.has_tensor(prefix + "ngram_heads_vocab_sizes") &&
        reader.read_tensor_i64(prefix + "ngram_heads_vocab_sizes", sizes, nullptr) &&
        sizes.size() >= 16) {
        for (int h = 0; h < 16; ++h) hdr.hash_size[h] = static_cast<uint64_t>(sizes[h]);
    }
    if (reader.has_tensor(prefix + "layer_multipliers") &&
        reader.read_tensor_i64(prefix + "layer_multipliers", mults, nullptr) &&
        mults.size() >= 3) {
        for (int h = 0; h < 16; ++h) {
            hdr.hash_p1[h] = static_cast<uint64_t>(mults[0]);
            hdr.hash_p2[h] = static_cast<uint64_t>(mults[1]);
        }
        for (int h = 0; h < 8; ++h) {
            hdr.hash_p3[h] = static_cast<uint64_t>(mults[2]);
        }
    }

    std::memcpy(hdr.model_sha256, opts.model_sha256.data(), 32);
    data_sha.finalize(hdr.engram_sha256);
    hdr.eos_token_id      = kEosTokenId;
    hdr.ple_conv_dilation = kPleConvDilation;
    hdr.header_crc32c     = crc32c_bytes(&hdr, offsetof(EngramFileHeader, header_crc32c));

    if (!writer.pwrite_all(0, &hdr, sizeof(hdr), err)) return false;
    const uint64_t final_bytes = writer.offset();
    const bool nocow_ok = writer.nocow_verified();
    if (!writer.close(err)) return false;

    if (out_result) {
        out_result->num_rows       = total_rows;
        out_result->num_4k_pages   = pages_written;
        out_result->file_bytes     = final_bytes;
        out_result->nocow_verified = nocow_ok;
        std::memcpy(out_result->engram_sha256.data(), hdr.engram_sha256, 32);
        out_result->header_crc32c  = hdr.header_crc32c;
    }
    return true;
}

bool pack_engram_synthetic(const EngramPackOptions& opts,
                           EngramPackResult* out_result,
                           std::string* err) {
    const uint32_t row_stride    = engram_row_stride(opts.row_dtype);
    const uint32_t rows_per_page = engram_rows_per_page(opts.row_dtype);
    if (row_stride == 0 || rows_per_page == 0) {
        if (err) *err = "Invalid EngramRowDtype";
        return false;
    }
    if (opts.synthetic_rows == 0) {
        if (err) *err = "synthetic_rows must be > 0";
        return false;
    }

    NoCowFileWriter writer;
    if (!writer.open_empty(opts.output_path, opts.allow_cow_dev, opts.overwrite, err)) {
        return false;
    }

    EngramFileHeader hdr{};
    if (!writer.write_zeros(sizeof(EngramFileHeader), err)) {
        return false;
    }

    Sha256Hasher data_sha;
    std::vector<uint8_t> page_buf(kPage4K, 0);
    float row_f32[128];
    uint32_t rows_in_page = 0;
    uint64_t pages_written = 0;

    for (uint64_t r = 0; r < opts.synthetic_rows; ++r) {
        fill_synthetic_weights(row_f32, kEngramRowWidth, opts.seed ^ (r * 0x9E3779B97F4A7C15ULL), 0.1f);
        encode_engram_row(opts.row_dtype,
                          row_f32,
                          page_buf.data() + static_cast<size_t>(rows_in_page) * row_stride);
        ++rows_in_page;
        if (rows_in_page == rows_per_page) {
            data_sha.update(page_buf.data(), kPage4K);
            if (!writer.write_all(page_buf.data(), kPage4K, err)) return false;
            ++pages_written;
            std::memset(page_buf.data(), 0, kPage4K);
            rows_in_page = 0;
        }
    }

    if (rows_in_page > 0) {
        data_sha.update(page_buf.data(), kPage4K);
        if (!writer.write_all(page_buf.data(), kPage4K, err)) return false;
        ++pages_written;
    }

    std::memcpy(hdr.magic, kEngramMagic, sizeof(kEngramMagic));
    hdr.version            = kEngramVersion;
    hdr.header_size        = kEngramHeaderSize;
    hdr.num_rows           = opts.synthetic_rows;
    hdr.row_width          = kEngramRowWidth;
    hdr.layer_id           = kEngramLayerId;
    hdr.num_bigram_hashes  = kEngramNumBigramHashes;
    hdr.num_trigram_hashes = kEngramNumTrigramHashes;
    hdr.vocab_size         = kVocabSize;
    hdr.row_dtype          = static_cast<uint32_t>(opts.row_dtype);
    hdr.row_stride_bytes   = row_stride;
    hdr.rows_per_4k_page   = rows_per_page;
    hdr.num_4k_pages       = pages_written;
    hdr.hash_seed_u64      = opts.seed;

    fill_default_engram_hash_tables(opts.synthetic_rows,
                                    hdr.hash_base, hdr.hash_size,
                                    hdr.hash_p1, hdr.hash_p2,
                                    hdr.hash_p3, hdr.hash_salt);

    std::memcpy(hdr.model_sha256, opts.model_sha256.data(), 32);
    data_sha.finalize(hdr.engram_sha256);
    hdr.eos_token_id      = kEosTokenId;
    hdr.ple_conv_dilation = kPleConvDilation;
    hdr.header_crc32c     = crc32c_bytes(&hdr, offsetof(EngramFileHeader, header_crc32c));

    if (!writer.pwrite_all(0, &hdr, sizeof(hdr), err)) return false;
    const uint64_t final_bytes = writer.offset();
    const bool nocow_ok = writer.nocow_verified();
    if (!writer.close(err)) return false;

    if (out_result) {
        out_result->num_rows       = opts.synthetic_rows;
        out_result->num_4k_pages   = pages_written;
        out_result->file_bytes     = final_bytes;
        out_result->nocow_verified = nocow_ok;
        std::memcpy(out_result->engram_sha256.data(), hdr.engram_sha256, 32);
        out_result->header_crc32c  = hdr.header_crc32c;
    }
    return true;
}

}  // namespace qwen4::packer
