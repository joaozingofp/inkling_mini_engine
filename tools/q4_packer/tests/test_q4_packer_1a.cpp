#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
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

using namespace qwen4;
using namespace qwen4::packer;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                          \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

int run_cmd(const std::string& cmd) {
    int rc = std::system(cmd.c_str());
    if (rc == -1) return -1;
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

void test_checksums() {
    // SHA-256 NIST test vectors
    auto h_empty = sha256_bytes("", 0);
    EXPECT_TRUE(sha256_to_hex(h_empty.data()) ==
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    auto h_abc = sha256_bytes("abc", 3);
    EXPECT_TRUE(sha256_to_hex(h_abc.data()) ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // Multi-block streaming SHA-256 equivalence
    std::string msg(200, '\0');
    for (size_t i = 0; i < msg.size(); ++i) msg[i] = static_cast<char>((i * 37u + 13u) & 0xFFu);
    auto h_one = sha256_bytes(msg.data(), msg.size());
    Sha256Hasher sh;
    sh.update(msg.data(), 17);
    sh.update(msg.data() + 17, 63);
    sh.update(msg.data() + 80, 120);
    auto h_stream = sh.finalize();
    EXPECT_TRUE(h_one == h_stream);

    // SSE4.2 Castagnoli CRC32C standard vector ("123456789" -> 0xE3069283)
    const char* vec = "123456789";
    uint32_t c_one = crc32c_bytes(vec, 9);
    EXPECT_TRUE(c_one == 0xE3069283u);

    // Unaligned streaming CRC32C equivalence
    uint32_t st = crc32c_init();
    st = crc32c_update(st, msg.data(), 3);
    st = crc32c_update(st, msg.data() + 3, 29);
    st = crc32c_update(st, msg.data() + 32, msg.size() - 32);
    EXPECT_TRUE(crc32c_final(st) == crc32c_bytes(msg.data(), msg.size()));
}

void test_exhaustive_numeric_gates() {
    // All 4,096 (e2m1, e4m3fn) pairs: 0 NaN/INF, 0x7F/0xFF -> 0.0f
    EXPECT_TRUE(decode_e4m3fn_unsigned(0x7F) == 0.0f);
    EXPECT_TRUE(decode_e4m3fn_unsigned(0xFF) == 0.0f);
    EXPECT_TRUE(decode_e4m3fn_signed(0x7F) == 0.0f);
    EXPECT_TRUE(decode_e4m3fn_signed(0xFF) == 0.0f);

    int bad_nvfp4 = 0;
    for (int nib = 0; nib < 16; ++nib) {
        float w = decode_e2m1_nibble(static_cast<uint8_t>(nib));
        for (int b = 0; b < 256; ++b) {
            float s = decode_e4m3fn_unsigned(static_cast<uint8_t>(b));
            float prod = w * s;
            if (!std::isfinite(prod)) ++bad_nvfp4;
        }
    }
    EXPECT_TRUE(bad_nvfp4 == 0);

    // All 2,048 (q3, e4m3fn) pairs: 0 NaN/INF
    int bad_q3 = 0;
    for (int qlo = 0; qlo < 4; ++qlo) {
        for (int qhi = 0; qhi < 2; ++qhi) {
            float w = (qhi ? -1.0f : 1.0f) * kQ3MagLut[qlo];
            for (int b = 0; b < 256; ++b) {
                float s = decode_e4m3fn_unsigned(static_cast<uint8_t>(b));
                float prod = w * s;
                if (!std::isfinite(prod)) ++bad_q3;
            }
        }
    }
    EXPECT_TRUE(bad_q3 == 0);
}

void test_quant_roundtrips_and_hq_guards() {
    constexpr int R = static_cast<int>(kMoeInterDim);
    constexpr int C = static_cast<int>(kHiddenDim);
    const size_t n_gate = static_cast<size_t>(R) * C;
    const size_t n_down = static_cast<size_t>(C) * R;

    std::vector<float> gate(n_gate), up(n_gate), down(n_down);
    fill_synthetic_weights(gate.data(), n_gate, 101ULL, 0.08f);
    fill_synthetic_weights(up.data(),   n_gate, 202ULL, 0.08f);
    fill_synthetic_weights(down.data(), n_down, 303ULL, 0.08f);

    // NVFP4 slot round-trip
    auto s45 = std::make_unique<Q4Nvfp4ExpertSlot>();
    uint32_t crc45 = 0;
    EXPECT_TRUE(pack_nvfp4_expert_slot(gate.data(), up.data(), down.data(), *s45, &crc45) == Q4Error::OK);
    EXPECT_TRUE(s45->meta_tail.fmt_id == static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW));
    EXPECT_TRUE(crc45 == crc32c_bytes(s45.get(), sizeof(Q4Nvfp4ExpertSlot)));

    std::vector<float> gate_deq(n_gate);
    dequantize_matrix_nvfp4(s45->gate_nib, s45->gate_scl, s45->meta_tail.tensor_scale[0],
                            R, C, gate_deq.data());
    EXPECT_TRUE(cosine_sim(gate.data(), gate_deq.data(), n_gate) >= 0.99);

    // HQ-1/HQ-3 guard: boundary layers L0, L1, L38, L39 MUST reject Q3_SYM_E4M3 packing
    auto s35 = std::make_unique<Q4Cold3p5ExpertSlot>();
    EXPECT_TRUE(pack_cold3p5_expert_slot(gate.data(), up.data(), down.data(), 0, 40, *s35) ==
                Q4Error::BOUNDARY_FORMAT_VIOLATION);
    EXPECT_TRUE(pack_cold3p5_expert_slot(gate.data(), up.data(), down.data(), 1, 40, *s35) ==
                Q4Error::BOUNDARY_FORMAT_VIOLATION);
    EXPECT_TRUE(pack_cold3p5_expert_slot(gate.data(), up.data(), down.data(), 38, 40, *s35) ==
                Q4Error::BOUNDARY_FORMAT_VIOLATION);
    EXPECT_TRUE(pack_cold3p5_expert_slot(gate.data(), up.data(), down.data(), 39, 40, *s35) ==
                Q4Error::BOUNDARY_FORMAT_VIOLATION);

    // Interior layer L2 MUST succeed with zero-preserving codebook & |mean_bias| < 1e-3
    uint32_t crc35 = 0;
    EXPECT_TRUE(pack_cold3p5_expert_slot(gate.data(), up.data(), down.data(), 2, 40, *s35, &crc35) ==
                Q4Error::OK);
    EXPECT_TRUE(s35->meta_tail.fmt_id == static_cast<uint32_t>(Q4ExpertFormatId::Q3_SYM_E4M3));
    EXPECT_TRUE(validate_q3_mag_lut(s35->meta_tail.mag_lut) == Q4Error::OK);

    std::vector<float> q3_deq(n_gate);
    dequantize_matrix_q3_sym_e4m3(s35->gate_qlo, s35->gate_qhi, s35->gate_scl,
                                  s35->meta_tail.tensor_scale[0], R, C, q3_deq.data());
    double sum_diff = 0.0;
    for (size_t i = 0; i < n_gate; ++i) sum_diff += static_cast<double>(q3_deq[i] - gate[i]);
    double mean_bias = std::fabs(sum_diff / static_cast<double>(n_gate));
    EXPECT_TRUE(mean_bias < 1e-3);
    EXPECT_TRUE(cosine_sim(gate.data(), q3_deq.data(), n_gate) >= 0.975);

    // Q8_0_BLK32 Engram 136B row round-trip
    float erow[128], erow_deq[128];
    uint8_t packed136[136];
    fill_synthetic_weights(erow, 128, 404ULL, 0.5f);
    quantize_engram_row_q8_0_blk32(erow, packed136);
    dequantize_engram_row_q8_0_blk32(packed136, erow_deq);
    EXPECT_TRUE(cosine_sim(erow, erow_deq, 128) >= 0.9999);

    // FP8 E4M3 128x128 block dequantization
    std::vector<uint8_t> fp8_mat(256 * 256, 0x38u);  // 0x38 = +1.0 in E4M3FN
    float scales[4] = {0.5f, 1.5f, 2.0f, 4.0f};
    std::vector<float> fp8_out(256 * 256, 0.0f);
    dequant_fp8_block128(fp8_mat.data(), scales, 256, 256, fp8_out.data());
    EXPECT_TRUE(std::fabs(fp8_out[0 * 256 + 0]     - 0.5f) < 1e-6f);
    EXPECT_TRUE(std::fabs(fp8_out[0 * 256 + 200]   - 1.5f) < 1e-6f);
    EXPECT_TRUE(std::fabs(fp8_out[200 * 256 + 0]   - 2.0f) < 1e-6f);
    EXPECT_TRUE(std::fabs(fp8_out[200 * 256 + 200] - 4.0f) < 1e-6f);
}

void test_cpp_python_bit_exact_parity() {
    namespace fs = std::filesystem;
    const std::string dir = std::string(QWEN4_SOURCE_DIR) + "/phase0_scratch_q4/test_1a_cpp_py_parity";
    fs::create_directories(dir);

    // 1. Test NVFP4 & Q3_SYM_E4M3 bit-exact parity against tools/oracle/q4_ref_math.py
    //    on small weights (std ~ 0.025, where old tensor_scale=1.0 collapsed to subnormals)
    //    plus exact E2M1 midpoint values.
    constexpr int R = 16;
    constexpr int C = 64;
    std::vector<float> w(static_cast<size_t>(R * C));
    fill_synthetic_weights(w.data(), w.size(), 0xC0FFEE1234ULL, 0.025f);
    // Inject exact E2M1 midpoint tie-break cases in row 0
    w[0] = 0.0f;
    w[1] = 0.25f * (0.025f / 6.0f);

    std::vector<uint8_t> nv_nib(static_cast<size_t>(R * (C / 2)));
    std::vector<uint8_t> nv_scl(static_cast<size_t>(R * (C / 16)));
    float nv_tscale = quantize_matrix_nvfp4(w.data(), R, C, nv_nib.data(), nv_scl.data(), true);

    std::vector<uint8_t> q3_lo(static_cast<size_t>(R * (C / 4)));
    std::vector<uint8_t> q3_hi(static_cast<size_t>(R * (C / 8)));
    std::vector<uint8_t> q3_scl(static_cast<size_t>(R * (C / 16)));
    float q3_tscale = quantize_matrix_q3_sym_e4m3(w.data(), R, C, q3_lo.data(), q3_hi.data(), q3_scl.data(), true);

    // 2. Test Engram default hash tables (160,003,584 rows) bit-exact match with q4_ref_math.py
    uint64_t h_base[16], h_size[16], h_p1[16], h_p2[16], h_p3[8], h_salt[16];
    fill_default_engram_hash_tables(kEngramDefaultNumRows, h_base, h_size, h_p1, h_p2, h_p3, h_salt);
    uint64_t prime_sum = 0;
    for (int i = 0; i < 16; ++i) prime_sum += h_size[i];
    EXPECT_TRUE(prime_sum == 160003086ULL);
    EXPECT_TRUE(h_size[15] == 10000339ULL);

    auto write_bin = [](const std::string& p, const void* data, size_t n) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
        return ofs.good();
    };
    EXPECT_TRUE(write_bin(dir + "/w.bin", w.data(), w.size() * sizeof(float)));
    EXPECT_TRUE(write_bin(dir + "/nv_nib.bin", nv_nib.data(), nv_nib.size()));
    EXPECT_TRUE(write_bin(dir + "/nv_scl.bin", nv_scl.data(), nv_scl.size()));
    EXPECT_TRUE(write_bin(dir + "/q3_lo.bin", q3_lo.data(), q3_lo.size()));
    EXPECT_TRUE(write_bin(dir + "/q3_hi.bin", q3_hi.data(), q3_hi.size()));
    EXPECT_TRUE(write_bin(dir + "/q3_scl.bin", q3_scl.data(), q3_scl.size()));
    float tscales[2] = {nv_tscale, q3_tscale};
    EXPECT_TRUE(write_bin(dir + "/tscales.bin", tscales, sizeof(tscales)));
    EXPECT_TRUE(write_bin(dir + "/h_size.bin", h_size, sizeof(h_size)));
    EXPECT_TRUE(write_bin(dir + "/h_base.bin", h_base, sizeof(h_base)));

    std::ostringstream py;
    py << "python3 -c \""
       << "import sys, numpy as np; sys.path.insert(0, '" << QWEN4_SOURCE_DIR << "'); "
       << "from tools.oracle import q4_ref_math as ref; "
       << "w = np.fromfile('" << dir << "/w.bin', dtype=np.float32).reshape(" << R << ", " << C << "); "
       << "tscales = np.fromfile('" << dir << "/tscales.bin', dtype=np.float32); "
       << "nib, scl, ts = ref.quantize_nvfp4_block16(w, use_tensor_scale=True); "
       << "assert np.array_equal(nib.tobytes(), open('" << dir << "/nv_nib.bin', 'rb').read()), 'nv_nib mismatch'; "
       << "assert np.array_equal(scl.tobytes(), open('" << dir << "/nv_scl.bin', 'rb').read()), 'nv_scl mismatch'; "
       << "assert np.float32(ts) == tscales[0], f'nv_ts {ts} vs {tscales[0]}'; "
       << "lo, hi, qs, qts = ref.quantize_q3_sym_e4m3_block16(w, use_tensor_scale=True); "
       << "assert np.array_equal(lo.tobytes(), open('" << dir << "/q3_lo.bin', 'rb').read()), 'q3_lo mismatch'; "
       << "assert np.array_equal(hi.tobytes(), open('" << dir << "/q3_hi.bin', 'rb').read()), 'q3_hi mismatch'; "
       << "assert np.array_equal(qs.tobytes(), open('" << dir << "/q3_scl.bin', 'rb').read()), 'q3_scl mismatch'; "
       << "assert np.float32(qts) == tscales[1], f'q3_ts {qts} vs {tscales[1]}'; "
       << "m = ref.build_ple_layer_multipliers(248320, 3, 0, 0); "
       << "assert int(m[0]) == " << h_p1[0] << " and int(m[1]) == " << h_p2[0] << " and int(m[2]) == " << h_p3[0] << ", f'mult mismatch {m}'; "
       << "py_sizes = np.array([ref._find_nth_prime_after(9999999, i+1) for i in range(16)], dtype=np.uint64); "
       << "py_bases = np.concatenate(([np.uint64(0)], np.cumsum(py_sizes[:-1], dtype=np.uint64))); "
       << "assert np.array_equal(py_sizes, np.fromfile('" << dir << "/h_size.bin', dtype=np.uint64)), 'h_size mismatch'; "
       << "assert np.array_equal(py_bases, np.fromfile('" << dir << "/h_base.bin', dtype=np.uint64)), 'h_base mismatch'; "
       << "print('[cpp_py_parity] BIT-EXACT PASS')\"";

    EXPECT_TRUE(run_cmd(py.str()) == 0);

    std::error_code ec;
    fs::remove_all(dir, ec);
}

// Writes a minimal valid 1-layer HF safetensors file (BF16 dense + 128x128 FP8 expert + Engram shards).
bool write_synthetic_fp8_safetensors(const std::string& path) {
    struct TensorBlob {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<TensorBlob> blobs;

    auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, uint64_t seed) {
        size_t n = 1;
        for (auto d : shape) n *= static_cast<size_t>(d);
        std::vector<float> f(n);
        fill_synthetic_weights(f.data(), n, seed, 0.05f);
        TensorBlob tb{name, "BF16", shape, std::vector<uint8_t>(n * 2)};
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = f32_to_bf16(f[i]);
            std::memcpy(tb.bytes.data() + i * 2, &b, 2);
        }
        blobs.push_back(std::move(tb));
    };

    auto add_fp8_expert_proj = [&](const std::string& prefix, int rows, int cols, uint64_t seed) {
        size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        TensorBlob tw{prefix + ".weight", "F8_E4M3", {rows, cols}, std::vector<uint8_t>(n)};
        for (size_t i = 0; i < n; ++i) {
            // Deterministic valid signed E4M3FN bytes (avoid 0x7F/0xFF).
            uint8_t v = static_cast<uint8_t>(((i + seed) % 60u) + 16u);
            if ((i & 1u) != 0u) v |= 0x80u;
            tw.bytes[i] = v;
        }
        blobs.push_back(std::move(tw));

        int sr = (rows + 127) / 128;
        int sc = (cols + 127) / 128;
        TensorBlob ts{prefix + ".weight_scale_inv", "F32", {sr, sc},
                      std::vector<uint8_t>(static_cast<size_t>(sr * sc) * 4)};
        for (int i = 0; i < sr * sc; ++i) {
            float scv = 0.01f * static_cast<float>((i % 7) + 1);
            std::memcpy(ts.bytes.data() + static_cast<size_t>(i) * 4, &scv, 4);
        }
        blobs.push_back(std::move(ts));
    };

    // Dense router (BF16)
    add_bf16("model.language_model.layers.0.mlp.gate.weight", {1, 2048}, 11ULL);
    // Expert 0 (128x128 block-FP8)
    add_fp8_expert_proj("model.language_model.layers.0.mlp.experts.0.gate_proj", 512, 2048, 21ULL);
    add_fp8_expert_proj("model.language_model.layers.0.mlp.experts.0.up_proj",   512, 2048, 22ULL);
    add_fp8_expert_proj("model.language_model.layers.0.mlp.experts.0.down_proj", 2048, 512, 23ULL);
    // Engram shard_0 & shard_1 + weight_scale
    add_bf16("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", {64, 128}, 31ULL);
    add_bf16("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", {64, 128}, 32ULL);
    {
        TensorBlob ws{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
                      "F32", {1}, std::vector<uint8_t>(4)};
        float s = 0.5f;
        std::memcpy(ws.bytes.data(), &s, 4);
        blobs.push_back(std::move(ws));
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << "\"" << blobs[i].name << "\":{\"dtype\":\"" << blobs[i].dtype << "\",\"shape\":[";
        for (size_t d = 0; d < blobs[i].shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << blobs[i].shape[d];
        }
        uint64_t end = off + blobs[i].bytes.size();
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    uint64_t hlen = hstr.size();

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& tb : blobs) {
        ofs.write(reinterpret_cast<const char*>(tb.bytes.data()),
                  static_cast<std::streamsize>(tb.bytes.size()));
    }
    return ofs.good();
}

void test_end_to_end_pack_and_inspect() {
    namespace fs = std::filesystem;
    const std::string scratch_dir = std::string(QWEN4_SOURCE_DIR) + "/phase0_scratch_q4/test_1a_packer";
    fs::create_directories(scratch_dir);

    const MemorySnapshot mem_start = sample_memory_snapshot();

    // 1. 1L synthetic .q4k + .engram (Q8_0_BLK32) -> q4_inspect (strict FS_NOCOW_FL + O_DIRECT)
    const std::string q4k_1l  = scratch_dir + "/syn_1l.q4k";
    const std::string engr_1l = scratch_dir + "/syn_1l.engram";
    {
        std::string cmd = std::string(QWEN4_PACKER_BIN) +
                          " --synthetic --num-layers 1 --experts-per-layer 4"
                          " --engram-rows 256 --engram-dtype q8_0"
                          " --output " + q4k_1l +
                          " --engram-output " + engr_1l;
        EXPECT_TRUE(run_cmd(cmd) == 0);
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + engr_1l) == 0);
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + q4k_1l +
                            " --verify-all-slots --bind-engram " + engr_1l) == 0);

        // Verify small-weight (std ~ 0.02) dense NVFP4 tensor_scale at +0x34 and 0.0f -> 1.0f fallback
        static_assert(offsetof(Q4kDenseTensorDesc, tensor_scale) == 0x34u);
        EXPECT_TRUE(q4k_effective_tensor_scale(0.0f) == 1.0f);
        EXPECT_TRUE(q4k_effective_tensor_scale(0.125f) == 0.125f);
        int fd = ::open(q4k_1l.c_str(), O_RDONLY);
        EXPECT_TRUE(fd >= 0);
        if (fd >= 0) {
            Q4kFileHeader hdr{};
            EXPECT_TRUE(::pread(fd, &hdr, sizeof(hdr), 0) == static_cast<ssize_t>(sizeof(hdr)));
            const size_t n_descs = static_cast<size_t>(hdr.dense_manifest_bytes / sizeof(Q4kDenseTensorDesc));
            std::vector<Q4kDenseTensorDesc> descs(n_descs);
            EXPECT_TRUE(::pread(fd, descs.data(), hdr.dense_manifest_bytes,
                                static_cast<off_t>(hdr.dense_manifest_offset)) ==
                        static_cast<ssize_t>(hdr.dense_manifest_bytes));
            ::close(fd);
            uint32_t nvfp4_seen = 0;
            for (const auto& d : descs) {
                if (d.byte_size == 0) break;
                if (d.dtype == static_cast<uint8_t>(Q4kDenseDtype::NVFP4_NIB)) {
                    EXPECT_TRUE(std::isfinite(d.tensor_scale));
                    EXPECT_TRUE(d.tensor_scale > 0.0f && d.tensor_scale < 1.0f);
                    EXPECT_TRUE(q4k_effective_tensor_scale(d.tensor_scale) == d.tensor_scale);
                    ++nvfp4_seen;
                }
            }
            EXPECT_TRUE(nvfp4_seen > 0u);
        }
    }

    // 2. 40L synthetic dual-slab .q4k (L0,L1,L38,L39 sealed 4.5-bpw; L2..L37 dual-slab 3.5-bpw)
    const std::string q4k_40l  = scratch_dir + "/syn_40l.q4k";
    const std::string engr_40l = scratch_dir + "/syn_40l.engram";
    {
        std::string cmd = std::string(QWEN4_PACKER_BIN) +
                          " --synthetic --num-layers 40 --experts-per-layer 2"
                          " --engram-rows 512 --engram-dtype q8_0"
                          " --output " + q4k_40l +
                          " --engram-output " + engr_40l;
        EXPECT_TRUE(run_cmd(cmd) == 0);
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + engr_40l) == 0);
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + q4k_40l +
                            " --verify-all-slots --bind-engram " + engr_40l) == 0);
    }

    // 3. Real safetensors --fp8-block128 input -> .q4k + .engram -> q4_inspect
    const std::string st_file  = scratch_dir + "/mini_fp8.safetensors";
    const std::string q4k_fp8  = scratch_dir + "/fp8_1l.q4k";
    const std::string engr_fp8 = scratch_dir + "/fp8_1l.engram";
    {
        EXPECT_TRUE(write_synthetic_fp8_safetensors(st_file));
        std::string cmd = std::string(QWEN4_PACKER_BIN) +
                          " --input " + st_file +
                          " --fp8-block128 --num-layers 1 --experts-per-layer 1"
                          " --engram-dtype q8_0"
                          " --output " + q4k_fp8 +
                          " --engram-output " + engr_fp8;
        EXPECT_TRUE(run_cmd(cmd) == 0);
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + engr_fp8) == 0);
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + q4k_fp8 +
                            " --verify-all-slots --bind-engram " + engr_fp8) == 0);
    }

    // 4. Negative tamper checks: flip 1 byte in Section 2 (dense manifest) & Section 3 (payload)
    {
        int fd = ::open(q4k_1l.c_str(), O_RDWR);
        EXPECT_TRUE(fd >= 0);
        if (fd >= 0) {
            uint8_t b = 0;
            EXPECT_TRUE(::pread(fd, &b, 1, 8192) == 1);
            b ^= 0xFFu;
            EXPECT_TRUE(::pwrite(fd, &b, 1, 8192) == 1);
            ::fsync(fd);
            ::close(fd);
        }
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + q4k_1l + " --quiet") != 0);
    }
    {
        int fd = ::open(q4k_fp8.c_str(), O_RDWR);
        EXPECT_TRUE(fd >= 0);
        if (fd >= 0) {
            uint8_t b = 0;
            EXPECT_TRUE(::pread(fd, &b, 1, 16384) == 1);
            b ^= 0x01u;
            EXPECT_TRUE(::pwrite(fd, &b, 1, 16384) == 1);
            ::fsync(fd);
            ::close(fd);
        }
        EXPECT_TRUE(run_cmd(std::string(QWEN4_INSPECT_BIN) + " " + q4k_fp8 + " --quiet") != 0);
    }

    const MemorySnapshot mem_end = sample_memory_snapshot();
    // Peak RSS <= 4.0 GiB (4 * 1024 * 1024 KiB) & zero swap consumption
    EXPECT_TRUE(mem_end.vm_hwm_kib <= 4ULL * 1024ULL * 1024ULL);
    EXPECT_TRUE(mem_end.vm_swap_kib == 0ULL);
    if (mem_start.swap_free_kib >= 0 && mem_end.swap_free_kib >= 0) {
        EXPECT_TRUE((mem_start.swap_free_kib - mem_end.swap_free_kib) <= 0);
    }

    // Clean up temporary files
    std::error_code ec;
    fs::remove_all(scratch_dir, ec);
}

void test_mse_clip_4o6_and_q3_7pt() {
    constexpr int kRows = 64;
    constexpr int kCols = 512;
    constexpr size_t kN = static_cast<size_t>(kRows) * kCols;
    std::vector<float> w(kN);
    fill_synthetic_weights(w.data(), kN, 0x165320261216ULL, 0.08f);
    // Inject realistic heavy-tail outliers (~1 per 16-weight block) + one all-zero block
    for (size_t i = 0; i < kN; i += 16) {
        if (i == 0) {
            for (size_t j = 0; j < 16; ++j) w[j] = 0.0f;
        } else if ((i / 16) % 3 == 0) {
            w[i + 5] *= 4.5f;
        }
    }

    auto compute_mse = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            s += d * d;
        }
        return s / static_cast<double>(a.size());
    };

    // 1. NVFP4 4/6+MSE vs naive amax
    {
        std::vector<uint8_t> nib_naive(kN / 2), scl_naive(kN / 16);
        std::vector<uint8_t> nib_mse(kN / 2),   scl_mse(kN / 16);
        std::vector<float>   rec_naive(kN),     rec_mse(kN);

        const float ts_naive = quantize_matrix_nvfp4(w.data(), kRows, kCols, nib_naive.data(), scl_naive.data(), true, false);
        const float ts_mse   = quantize_matrix_nvfp4(w.data(), kRows, kCols, nib_mse.data(),   scl_mse.data(),   true, true);

        for (uint8_t s : scl_mse) EXPECT_TRUE(s != 0x7Fu && s != 0xFFu);
        EXPECT_TRUE(scl_mse[0] == 0x00u);

        dequantize_matrix_nvfp4(nib_naive.data(), scl_naive.data(), ts_naive, kRows, kCols, rec_naive.data());
        dequantize_matrix_nvfp4(nib_mse.data(),   scl_mse.data(),   ts_mse,   kRows, kCols, rec_mse.data());
        for (float v : rec_mse) EXPECT_TRUE(std::isfinite(v));

        const double mse_naive = compute_mse(w, rec_naive);
        const double mse_opt   = compute_mse(w, rec_mse);
        const double reduction = (mse_naive - mse_opt) / mse_naive;
        std::printf("[test_q4_packer_1a] NVFP4 4/6+MSE reduction=%.2f%% (naive=%.6e opt=%.6e)\n",
                    reduction * 100.0, mse_naive, mse_opt);
        EXPECT_TRUE(reduction >= 0.18);
    }

    // 2. Q3_SYM_E4M3 7-pt MSE vs naive amax
    {
        std::vector<uint8_t> qlo_naive(kN / 4), qhi_naive(kN / 8), scl_naive(kN / 16);
        std::vector<uint8_t> qlo_mse(kN / 4),   qhi_mse(kN / 8),   scl_mse(kN / 16);
        std::vector<float>   rec_naive(kN),     rec_mse(kN);

        const float ts_naive = quantize_matrix_q3_sym_e4m3(w.data(), kRows, kCols, qlo_naive.data(), qhi_naive.data(), scl_naive.data(), true, false);
        const float ts_mse   = quantize_matrix_q3_sym_e4m3(w.data(), kRows, kCols, qlo_mse.data(),   qhi_mse.data(),   scl_mse.data(),   true, true);

        for (uint8_t s : scl_mse) EXPECT_TRUE(s != 0x7Fu && s != 0xFFu);
        EXPECT_TRUE(scl_mse[0] == 0x00u);
        // Verify canonical +0.0f (q_hi == 0 whenever q_lo == 0)
        for (size_t b = 0; b < kN / 16; ++b) {
            uint32_t plo = 0;
            uint16_t phi = 0;
            std::memcpy(&plo, qlo_mse.data() + b * 4, 4);
            std::memcpy(&phi, qhi_mse.data() + b * 2, 2);
            for (int i = 0; i < 16; ++i) {
                if (((plo >> (2 * i)) & 3u) == 0u) {
                    EXPECT_TRUE(((phi >> i) & 1u) == 0u);
                }
            }
        }

        dequantize_matrix_q3_sym_e4m3(qlo_naive.data(), qhi_naive.data(), scl_naive.data(), ts_naive, kRows, kCols, rec_naive.data());
        dequantize_matrix_q3_sym_e4m3(qlo_mse.data(),   qhi_mse.data(),   scl_mse.data(),   ts_mse,   kRows, kCols, rec_mse.data());
        for (float v : rec_mse) EXPECT_TRUE(std::isfinite(v));

        const double mse_naive = compute_mse(w, rec_naive);
        const double mse_opt   = compute_mse(w, rec_mse);
        const double reduction = (mse_naive - mse_opt) / mse_naive;
        std::printf("[test_q4_packer_1a] Q3_SYM_E4M3 7-pt MSE reduction=%.2f%% (naive=%.6e opt=%.6e)\n",
                    reduction * 100.0, mse_naive, mse_opt);
        EXPECT_TRUE(reduction >= 0.12);
    }
}

}  // namespace

int main() {
    test_checksums();
    test_exhaustive_numeric_gates();
    test_quant_roundtrips_and_hq_guards();
    test_mse_clip_4o6_and_q3_7pt();
    test_cpp_python_bit_exact_parity();
    test_end_to_end_pack_and_inspect();

    if (g_failures == 0) {
        std::printf("[test_q4_packer_1a] ALL TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[test_q4_packer_1a] FAILED (%d errors)\n", g_failures);
    return 1;
}
