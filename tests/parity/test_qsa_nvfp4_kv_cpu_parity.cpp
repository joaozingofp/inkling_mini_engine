#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/qsa_nvfp4_kv.h"
#include "parity_common.hpp"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/kv_page_abi.h"

using namespace qwen4;
using namespace qwen4::cpu;
using namespace qwen4::parity;

namespace {

void test_partial_rope_and_passthrough() {
    const int32_t test_positions[] = {0, 1, 3, 4, 2047, 2048, 32767, 264191};
    SplitMix64 rng(0x5209E001ULL);

    float x_in[kQsaHeadDim];
    for (uint32_t i = 0; i < kQsaHeadDim; ++i) {
        x_in[i] = rng.next_f32_normal(1.25f);
    }
    // Inject special IEEE bit patterns into the non-rotated tail [64..255]
    x_in[64]  = -0.0f;
    x_in[65]  = 1.0e-40f;   // subnormal
    x_in[127] = -3.14159265f;
    x_in[255] = 65504.0f;

    for (int32_t pos : test_positions) {
        float cos_dut[kQsaRotaryDim];
        float sin_dut[kQsaRotaryDim];
        float cos_ref[kQsaRotaryDim];
        float sin_ref[kQsaRotaryDim];

        compute_partial_rope_cos_sin(pos, cos_dut, sin_dut, kQsaRotaryDim, static_cast<double>(kRopeThetaU32));
        ref_compute_rope_cos_sin(pos, kQsaRotaryDim, static_cast<double>(kRopeThetaU32), cos_ref, sin_ref);

        Q4_EXPECT(!has_nan_or_inf(cos_dut, kQsaRotaryDim));
        Q4_EXPECT(!has_nan_or_inf(sin_dut, kQsaRotaryDim));
        Q4_EXPECT_MSG(max_abs_diff(cos_dut, cos_ref, kQsaRotaryDim) <= 1e-6,
                      "RoPE cos mismatch at pos=%d", pos);
        Q4_EXPECT_MSG(max_abs_diff(sin_dut, sin_ref, kQsaRotaryDim) <= 1e-6,
                      "RoPE sin mismatch at pos=%d", pos);

        // Out-of-place partial RoPE (64/256)
        float y_dut[kQsaHeadDim];
        float y_ref[kQsaHeadDim];
        apply_partial_rope_f32(x_in, y_dut, kQsaHeadDim, cos_dut, sin_dut, kQsaRotaryDim);
        ref_apply_partial_rope(x_in, cos_ref, sin_ref, kQsaHeadDim, kQsaRotaryDim, y_ref);

        Q4_EXPECT(!has_nan_or_inf(y_dut, kQsaHeadDim));
        Q4_EXPECT_MSG(max_abs_diff(y_dut, y_ref, kQsaRotaryDim) <= 1e-5,
                      "RoPE rotated [0..63] mismatch at pos=%d", pos);

        // Strict 0-ULP (bit-exact) passthrough on [64..255]
        const size_t tail_bytes = (kQsaHeadDim - kQsaRotaryDim) * sizeof(float);
        Q4_EXPECT_MSG(std::memcmp(y_dut + kQsaRotaryDim, x_in + kQsaRotaryDim, tail_bytes) == 0,
                      "RoPE [64..255] non-0-ULP passthrough at pos=%d", pos);

        // In-place partial RoPE must also preserve [64..255] 0-ULP
        float y_inplace[kQsaHeadDim];
        std::memcpy(y_inplace, x_in, sizeof(x_in));
        apply_partial_rope_f32(y_inplace, y_inplace, kQsaHeadDim, cos_dut, sin_dut, kQsaRotaryDim);
        Q4_EXPECT(std::memcmp(y_inplace, y_dut, sizeof(y_dut)) == 0);
    }
}

void test_rmsnorm_plus_one() {
    SplitMix64 rng(0x5209E002ULL);
    float x[kIndexerHeadDim];
    float w_zero[kIndexerHeadDim];
    float w_rand[kIndexerHeadDim];
    for (uint32_t i = 0; i < kIndexerHeadDim; ++i) {
        x[i] = rng.next_f32_normal(1.5f);
        w_zero[i] = 0.0f;
        w_rand[i] = rng.next_f32_signed(0.25f);
    }

    float out_zero_dut[kIndexerHeadDim];
    float out_zero_ref[kIndexerHeadDim];
    rmsnorm_plus_one_f32(x, w_zero, out_zero_dut, kIndexerHeadDim, 1e-6f);
    ref_rmsnorm_plus1(x, w_zero, out_zero_ref, kIndexerHeadDim, 1e-6f);

    // With weight == 0, +1.0 RMSNorm must NOT collapse to zero!
    double norm_sq = 0.0;
    for (uint32_t i = 0; i < kIndexerHeadDim; ++i) {
        norm_sq += static_cast<double>(out_zero_dut[i]) * static_cast<double>(out_zero_dut[i]);
    }
    const double mean_sq = norm_sq / static_cast<double>(kIndexerHeadDim);
    Q4_EXPECT_MSG(std::fabs(mean_sq - 1.0) <= 1e-4, "RMSNorm(+1.0) w=0 mean_sq=%.6f", mean_sq);
    Q4_EXPECT_MSG(max_abs_diff(out_zero_dut, out_zero_ref, kIndexerHeadDim) <= 1e-5,
                  "RMSNorm(+1.0) w=0 diff=%.3e", max_abs_diff(out_zero_dut, out_zero_ref, kIndexerHeadDim));

    float out_rand_dut[kIndexerHeadDim];
    float out_rand_ref[kIndexerHeadDim];
    rmsnorm_plus_one_f32(x, w_rand, out_rand_dut, kIndexerHeadDim, 1e-6f);
    ref_rmsnorm_plus1(x, w_rand, out_rand_ref, kIndexerHeadDim, 1e-6f);
    Q4_EXPECT_MSG(max_abs_diff(out_rand_dut, out_rand_ref, kIndexerHeadDim) <= 1e-5,
                  "RMSNorm(+1.0) w=rand diff=%.3e", max_abs_diff(out_rand_dut, out_rand_ref, kIndexerHeadDim));
}

void test_qsa_nvfp4_kv_block16_encode_decode() {
    AlignedBuffer<Q4QsaKvPage64> page_buf(1, 64u);
    Q4QsaKvPage64& page = page_buf[0];

    SplitMix64 rng(0x5209E003ULL);

    for (uint32_t h = 0; h < kQsaKvHeads; ++h) {
        Q4QsaKvBlock4& blk = page.blocks[0][h];
        for (uint32_t t = 0; t < kQsaBlockTokens; ++t) {
            float k_src[kQsaHeadDim];
            float v_src[kQsaHeadDim];
            for (uint32_t d = 0; d < kQsaHeadDim; ++d) {
                // Mix normal and large-scale (e4m3 >= 4.0) blocks
                const float scale = (d < 32u) ? 12.0f : ((d < 64u) ? 0.0f : 1.5f);
                k_src[d] = rng.next_f32_normal(scale);
                v_src[d] = rng.next_f32_normal(scale);
            }

            encode_kv_nvfp4_head(k_src, kQsaHeadDim, blk.k_nib[t], blk.k_scl[t]);
            encode_kv_nvfp4_head(v_src, kQsaHeadDim, blk.v_nib[t], blk.v_scl[t]);

            float k_dec[kQsaHeadDim];
            float v_dec[kQsaHeadDim];
            decode_kv_nvfp4_head(blk.k_nib[t], blk.k_scl[t], kQsaHeadDim, k_dec);
            decode_kv_nvfp4_head(blk.v_nib[t], blk.v_scl[t], kQsaHeadDim, v_dec);

            Q4_EXPECT(!has_nan_or_inf(k_dec, kQsaHeadDim));
            Q4_EXPECT(!has_nan_or_inf(v_dec, kQsaHeadDim));

            // Independent bit-exact decode verification
            float k_ref_dec[kQsaHeadDim];
            float v_ref_dec[kQsaHeadDim];
            for (uint32_t b = 0; b < kQsaHeadDim / 16u; ++b) {
                Q4_EXPECT((blk.k_scl[t][b] & 0x7Fu) != 0x7Fu);
                Q4_EXPECT((blk.v_scl[t][b] & 0x7Fu) != 0x7Fu);
                const float ks = ref_decode_e4m3fn_unsigned(blk.k_scl[t][b]);
                const float vs = ref_decode_e4m3fn_unsigned(blk.v_scl[t][b]);
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint8_t kb = blk.k_nib[t][b * 8u + j];
                    const uint8_t vb = blk.v_nib[t][b * 8u + j];
                    k_ref_dec[b * 16u + j * 2u]      = ref_decode_e2m1(kb & 0x0Fu) * ks;
                    k_ref_dec[b * 16u + j * 2u + 1u] = ref_decode_e2m1((kb >> 4) & 0x0Fu) * ks;
                    v_ref_dec[b * 16u + j * 2u]      = ref_decode_e2m1(vb & 0x0Fu) * vs;
                    v_ref_dec[b * 16u + j * 2u + 1u] = ref_decode_e2m1((vb >> 4) & 0x0Fu) * vs;
                }
            }
            Q4_EXPECT(max_abs_diff(k_dec, k_ref_dec, kQsaHeadDim) == 0.0);
            Q4_EXPECT(max_abs_diff(v_dec, v_ref_dec, kQsaHeadDim) == 0.0);

            // Quantization fidelity against FP32 source
            const double cos_k = cosine_similarity(k_dec, k_src, kQsaHeadDim);
            const double cos_v = cosine_similarity(v_dec, v_src, kQsaHeadDim);
            Q4_EXPECT_MSG(cos_k >= 0.99, "KV NVFP4 K cos=%.6f (h=%u, t=%u)", cos_k, h, t);
            Q4_EXPECT_MSG(cos_v >= 0.99, "KV NVFP4 V cos=%.6f (h=%u, t=%u)", cos_v, h, t);
        }
    }

    // Adversarial 0x7F / 0xFF scale bytes must decode strictly to 0.0f (0 NaN/INF)
    uint8_t adv_nib[kQsaHeadDim / 2u];
    uint8_t adv_scl[kQsaHeadDim / 16u];
    std::memset(adv_nib, 0x7Fu, sizeof(adv_nib));
    for (uint32_t b = 0; b < kQsaHeadDim / 16u; ++b) {
        adv_scl[b] = (b & 1u) ? 0x7Fu : 0xFFu;
    }
    float adv_out[kQsaHeadDim];
    decode_kv_nvfp4_head(adv_nib, adv_scl, kQsaHeadDim, adv_out);
    Q4_EXPECT(!has_nan_or_inf(adv_out, kQsaHeadDim));
    for (uint32_t d = 0; d < kQsaHeadDim; ++d) {
        Q4_EXPECT(adv_out[d] == 0.0f);
    }
}

void test_qsa_index_qk_proj_compression_and_score() {
    SplitMix64 rng(0x5209E004ULL);

    float raw_k_idx[4][kIndexerHeadDim];
    float k_ln_w[kIndexerHeadDim];
    for (uint32_t t = 0; t < 4u; ++t) {
        for (uint32_t d = 0; d < kIndexerHeadDim; ++d) {
            raw_k_idx[t][d] = rng.next_f32_normal(1.2f);
        }
    }
    for (uint32_t d = 0; d < kIndexerHeadDim; ++d) {
        k_ln_w[d] = rng.next_f32_signed(0.2f);
    }

    const int32_t group_positions[] = {0, 4, 2048, 264188};
    AlignedBuffer<Q4QsaIdxPage512> idx_page_buf(1, 64u);
    Q4QsaIdxPage512& idx_page = idx_page_buf[0];

    for (uint32_t bi = 0; bi < 4u; ++bi) {
        const int32_t group_start_pos = group_positions[bi];
        Q4_EXPECT((group_start_pos & 3) == 0);

        float k_blk_dut[kIndexerHeadDim];
        compress_k_idx_block4_f32(raw_k_idx, k_ln_w, group_start_pos, k_blk_dut,
                                  1e-6f, static_cast<double>(kRopeThetaU32));

        // Independent reference: FP32 mean-pool -> k_layernorm (+1.0) -> partial RoPE at group_start_pos
        float k_mean_ref[kIndexerHeadDim];
        for (uint32_t d = 0; d < kIndexerHeadDim; ++d) {
            k_mean_ref[d] = 0.25f * (raw_k_idx[0][d] + raw_k_idx[1][d] + raw_k_idx[2][d] + raw_k_idx[3][d]);
        }
        float k_norm_ref[kIndexerHeadDim];
        ref_rmsnorm_plus1(k_mean_ref, k_ln_w, k_norm_ref, kIndexerHeadDim, 1e-6f);

        float cos0[kQsaRotaryDim];
        float sin0[kQsaRotaryDim];
        ref_compute_rope_cos_sin(group_start_pos, kQsaRotaryDim, static_cast<double>(kRopeThetaU32), cos0, sin0);

        float k_blk_ref[kIndexerHeadDim];
        ref_apply_partial_rope(k_norm_ref, cos0, sin0, kIndexerHeadDim, kQsaRotaryDim, k_blk_ref);

        Q4_EXPECT(!has_nan_or_inf(k_blk_dut, kIndexerHeadDim));
        const double diff_blk = max_abs_diff(k_blk_dut, k_blk_ref, kIndexerHeadDim);
        Q4_EXPECT_MSG(diff_blk <= 1e-5, "k_idx block-4 compression diff=%.3e at pos=%d",
                      diff_blk, group_start_pos);

        // Verify [64..127] passthrough matches k_normed without rotation
        float k_norm_dut[kIndexerHeadDim];
        rmsnorm_plus_one_f32(k_mean_ref, k_ln_w, k_norm_dut, kIndexerHeadDim, 1e-6f);
        Q4_EXPECT(std::memcmp(k_blk_dut + kQsaRotaryDim, k_norm_dut + kQsaRotaryDim,
                              (kIndexerHeadDim - kQsaRotaryDim) * sizeof(float)) == 0);

        // Negative check: using group_start_pos + 3 instead of group_start_pos must differ
        float k_blk_wrong_pos[kIndexerHeadDim];
        compress_k_idx_block4_f32(raw_k_idx, k_ln_w, group_start_pos + 3, k_blk_wrong_pos,
                                  1e-6f, static_cast<double>(kRopeThetaU32));
        Q4_EXPECT(max_abs_diff(k_blk_dut, k_blk_wrong_pos, kQsaRotaryDim) > 1e-2);

        // FP8 E4M3FN + FP16 block scale round-trip into Q4QsaIdxPage512
        encode_k_idx_fp8_block(k_blk_dut, idx_page.k_idx_e4m3[bi], &idx_page.k_idx_scale_fp16[bi]);
        float k_fp8_dec[kIndexerHeadDim];
        decode_k_idx_fp8_block(idx_page.k_idx_e4m3[bi], idx_page.k_idx_scale_fp16[bi], k_fp8_dec);

        Q4_EXPECT(!has_nan_or_inf(k_fp8_dec, kIndexerHeadDim));
        const float scl_ref = ref_fp16_to_f32(idx_page.k_idx_scale_fp16[bi]);
        float k_fp8_ref[kIndexerHeadDim];
        for (uint32_t d = 0; d < kIndexerHeadDim; ++d) {
            Q4_EXPECT((idx_page.k_idx_e4m3[bi][d] & 0x7Fu) != 0x7Fu);
            k_fp8_ref[d] = ref_decode_e4m3fn_signed(idx_page.k_idx_e4m3[bi][d]) * scl_ref;
        }
        Q4_EXPECT(max_abs_diff(k_fp8_dec, k_fp8_ref, kIndexerHeadDim) == 0.0);
        const double cos_fp8 = cosine_similarity(k_fp8_dec, k_blk_dut, kIndexerHeadDim);
        Q4_EXPECT_MSG(cos_fp8 >= 0.998, "k_idx FP8 round-trip cos=%.6f", cos_fp8);

        // Indexer block score parity: sum_{h=0..3} relu(dot(q_idx[h], k_blk)) / sqrt(128)
        float q_idx[4][kIndexerHeadDim];
        for (uint32_t h = 0; h < 4u; ++h) {
            for (uint32_t d = 0; d < kIndexerHeadDim; ++d) {
                q_idx[h][d] = rng.next_f32_normal(1.0f);
            }
        }
        const float score_dut = compute_indexer_block_score(q_idx, k_fp8_dec);
        double score_ref = 0.0;
        for (uint32_t h = 0; h < 4u; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0; d < kIndexerHeadDim; ++d) {
                dot += static_cast<double>(q_idx[h][d]) * static_cast<double>(k_fp8_dec[d]);
            }
            if (dot > 0.0) {
                score_ref += dot;
            }
        }
        score_ref /= std::sqrt(128.0);
        Q4_EXPECT_MSG(std::fabs(static_cast<double>(score_dut) - score_ref) <= 1e-5,
                      "indexer score mismatch: dut=%.6f ref=%.6f", score_dut, score_ref);
    }

    // Canonical -0.0f -> +0.0f score test (when all head dots are negative)
    float q_neg[4][kIndexerHeadDim];
    float k_pos[kIndexerHeadDim];
    for (uint32_t d = 0; d < kIndexerHeadDim; ++d) {
        k_pos[d] = 1.0f;
        for (uint32_t h = 0; h < 4u; ++h) {
            q_neg[h][d] = -1.0f;
        }
    }
    const float zero_score = compute_indexer_block_score(q_neg, k_pos);
    uint32_t zero_bits = 0;
    std::memcpy(&zero_bits, &zero_score, sizeof(zero_bits));
    Q4_EXPECT(zero_bits == 0u);  // strictly +0.0f, never -0.0f

    // Scalar E4M3FN NaN masking check
    Q4_EXPECT(decode_e4m3fn_signed_scalar(0x7Fu) == 0.0f);
    Q4_EXPECT(decode_e4m3fn_signed_scalar(0xFFu) == 0.0f);
}

}  // namespace

int main() {
    test_partial_rope_and_passthrough();
    test_rmsnorm_plus_one();
    test_qsa_nvfp4_kv_block16_encode_decode();
    test_qsa_index_qk_proj_compression_and_score();

    if (g_failures == 0) {
        std::printf("[PASS] test_qsa_nvfp4_kv_cpu_parity (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_qsa_nvfp4_kv_cpu_parity (%d/%d checks failed)\n",
                 g_failures, g_checks);
    return 1;
}
