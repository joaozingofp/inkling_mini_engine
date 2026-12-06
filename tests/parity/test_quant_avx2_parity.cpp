#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/avx2_cold3p5_q4.h"
#include "cpu/avx2_nvfp4_q4.h"
#include "cpu/worker_pool.h"
#include "parity_common.hpp"
#include "quant_packer.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/q4k_format.h"

using namespace qwen4;
using namespace qwen4::cpu;
using namespace qwen4::parity;

namespace {

void test_e4m3_lut_and_mxcsr() {
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());
    Q4_EXPECT(WorkerPool::verify_daz_ftz_disabled());

    const float* lut = e4m3_unsigned_lut();
    Q4_EXPECT(lut != nullptr);
    for (uint32_t b = 0; b < 256u; ++b) {
        const float expected = ref_decode_e4m3fn_unsigned(static_cast<uint8_t>(b));
        const float actual_lut = lut[b];
        const float actual_fn = decode_e4m3fn_unsigned(static_cast<uint8_t>(b));
        Q4_EXPECT(!std::isnan(actual_lut) && !std::isinf(actual_lut));
        Q4_EXPECT(actual_lut == expected);
        Q4_EXPECT(actual_fn == expected);
    }
    Q4_EXPECT(lut[0x7Fu] == 0.0f);
    Q4_EXPECT(lut[0xFFu] == 0.0f);
}

void test_nvfp4_parity_m1_to_m4(WorkerPool& pool) {
    AlignedBuffer<Q4Nvfp4ExpertSlot> slot_buf(1, kPageAlignBytes);
    Q4Nvfp4ExpertSlot& slot = slot_buf[0];

    std::vector<float> gate_w(static_cast<size_t>(kMoeInterDim) * kHiddenDim);
    std::vector<float> up_w(static_cast<size_t>(kMoeInterDim) * kHiddenDim);
    std::vector<float> down_w(static_cast<size_t>(kHiddenDim) * kMoeInterDim);

    packer::fill_synthetic_weights(gate_w.data(), gate_w.size(), 0x1B045001ULL, 0.08f);
    packer::fill_synthetic_weights(up_w.data(), up_w.size(), 0x1B045002ULL, 0.08f);
    packer::fill_synthetic_weights(down_w.data(), down_w.size(), 0x1B045003ULL, 0.08f);

    uint32_t slot_crc = 0;
    const Q4Error err = packer::pack_nvfp4_expert_slot(
        gate_w.data(), up_w.data(), down_w.data(), slot, &slot_crc);
    Q4_EXPECT(err == Q4Error::OK);
    Q4_EXPECT(slot.meta_tail.fmt_id == static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW));

    AlignedBuffer<float> x_in(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_st(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_mt(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_acc(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_ref(4u * kHiddenDim, 64u);
    AlignedBuffer<float> mid_scratch(4u * kMoeInterDim, 64u);

    SplitMix64 rng(0xABCD123456780001ULL);
    for (size_t i = 0; i < x_in.size(); ++i) {
        x_in[i] = rng.next_f32_normal(0.5f);
    }

    // Precompute independent FP64 references for all 4 tokens
    for (int m = 0; m < 4; ++m) {
        ref_nvfp4_expert_swiglu(slot, x_in.data() + static_cast<size_t>(m) * kHiddenDim,
                                y_ref.data() + static_cast<size_t>(m) * kHiddenDim);
    }

    const float router_w[4] = {0.35f, 0.125f, 0.75f, 0.25f};

    for (int M = 1; M <= 4; ++M) {
        std::memset(y_st.data(), 0, y_st.size_bytes());
        std::memset(y_mt.data(), 0, y_mt.size_bytes());

        avx2_nvfp4_expert_swiglu_st(slot, x_in.data(), M, y_st.data());
        avx2_nvfp4_expert_swiglu(pool, slot, x_in.data(), M, mid_scratch.data(), y_mt.data());

        const size_t n_elems = static_cast<size_t>(M) * kHiddenDim;
        Q4_EXPECT(!has_nan_or_inf(y_st.data(), n_elems));
        Q4_EXPECT(!has_nan_or_inf(y_mt.data(), n_elems));

        const double diff_st = max_abs_diff(y_st.data(), y_ref.data(), n_elems);
        const double diff_mt = max_abs_diff(y_mt.data(), y_ref.data(), n_elems);
        const double cos_mt = cosine_similarity(y_mt.data(), y_ref.data(), n_elems);
        const double diff_st_mt = max_abs_diff(y_st.data(), y_mt.data(), n_elems);

        Q4_EXPECT_MSG(diff_st <= 1e-4, "NVFP4 ST M=%d max_abs_diff=%.3e", M, diff_st);
        Q4_EXPECT_MSG(diff_mt <= 1e-4, "NVFP4 MT M=%d max_abs_diff=%.3e", M, diff_mt);
        Q4_EXPECT_MSG(cos_mt >= 0.999999, "NVFP4 MT M=%d cos=%.9f", M, cos_mt);
        Q4_EXPECT_MSG(diff_st_mt <= 1e-5, "NVFP4 ST vs MT M=%d diff=%.3e", M, diff_st_mt);

        // Verify weighted accumulation path
        for (size_t i = 0; i < n_elems; ++i) {
            y_acc[i] = 0.25f;
        }
        avx2_nvfp4_expert_swiglu_accum(pool, slot, x_in.data(), router_w, M,
                                       mid_scratch.data(), y_acc.data());
        std::vector<float> expected_acc(n_elems);
        for (int m = 0; m < M; ++m) {
            for (uint32_t d = 0; d < kHiddenDim; ++d) {
                const size_t idx = static_cast<size_t>(m) * kHiddenDim + d;
                expected_acc[idx] = 0.25f + router_w[m] * y_ref[idx];
            }
        }
        const double diff_acc = max_abs_diff(y_acc.data(), expected_acc.data(), n_elems);
        Q4_EXPECT_MSG(diff_acc <= 1e-4, "NVFP4 accum M=%d max_abs_diff=%.3e", M, diff_acc);
    }

    // Generic GEMV row test with adversarial 0x7F/0xFF scale bytes and subnormal inputs
    AlignedBuffer<Q4Nvfp4ExpertSlot> adv_buf(1, kPageAlignBytes);
    std::memcpy(adv_buf.data(), slot_buf.data(), sizeof(Q4Nvfp4ExpertSlot));
    Q4Nvfp4ExpertSlot& adv = adv_buf[0];
    // Inject NaN scale codes (0x7F / 0xFF) which must strictly decode to 0.0f
    for (size_t i = 0; i < sizeof(adv.gate_scl); i += 17u) {
        adv.gate_scl[i] = (i & 1u) ? 0x7Fu : 0xFFu;
    }
    for (size_t i = 0; i < sizeof(adv.down_scl); i += 19u) {
        adv.down_scl[i] = 0x7Fu;
    }
    AlignedBuffer<float> x_sub(kHiddenDim, 64u);
    for (uint32_t i = 0; i < kHiddenDim; ++i) {
        x_sub[i] = (i % 4u == 0u) ? 1.0e-40f : ((i % 4u == 1u) ? -0.0f : x_in[i]);
    }
    AlignedBuffer<float> y_adv_mt(kHiddenDim, 64u);
    AlignedBuffer<float> y_adv_ref(kHiddenDim, 64u);
    ref_nvfp4_expert_swiglu(adv, x_sub.data(), y_adv_ref.data());
    avx2_nvfp4_expert_swiglu(pool, adv, x_sub.data(), 1, mid_scratch.data(), y_adv_mt.data());
    Q4_EXPECT(!has_nan_or_inf(y_adv_mt.data(), kHiddenDim));
    const double diff_adv = max_abs_diff(y_adv_mt.data(), y_adv_ref.data(), kHiddenDim);
    Q4_EXPECT_MSG(diff_adv <= 1e-4, "NVFP4 adversarial NaN-scale/subnormal diff=%.3e", diff_adv);
}

void test_cold3p5_parity_m1_to_m4(WorkerPool& pool) {
    AlignedBuffer<Q4Cold3p5ExpertSlot> slot_buf(1, kPageAlignBytes);
    Q4Cold3p5ExpertSlot& slot = slot_buf[0];

    std::vector<float> gate_w(static_cast<size_t>(kMoeInterDim) * kHiddenDim);
    std::vector<float> up_w(static_cast<size_t>(kMoeInterDim) * kHiddenDim);
    std::vector<float> down_w(static_cast<size_t>(kHiddenDim) * kMoeInterDim);

    packer::fill_synthetic_weights(gate_w.data(), gate_w.size(), 0x1B035001ULL, 0.08f);
    packer::fill_synthetic_weights(up_w.data(), up_w.size(), 0x1B035002ULL, 0.08f);
    packer::fill_synthetic_weights(down_w.data(), down_w.size(), 0x1B035003ULL, 0.08f);

    // Interior layer 10 is eligible for Q3_SYM_E4M3; boundary layer 0 must fail HQ-1
    Q4Cold3p5ExpertSlot dummy{};
    Q4_EXPECT(packer::pack_cold3p5_expert_slot(gate_w.data(), up_w.data(), down_w.data(),
                                               0u, kNumLayers, dummy, nullptr) ==
              Q4Error::BOUNDARY_FORMAT_VIOLATION);

    uint32_t slot_crc = 0;
    const Q4Error err = packer::pack_cold3p5_expert_slot(
        gate_w.data(), up_w.data(), down_w.data(), 10u, kNumLayers, slot, &slot_crc);
    Q4_EXPECT(err == Q4Error::OK);
    Q4_EXPECT(slot.meta_tail.fmt_id == static_cast<uint32_t>(Q4ExpertFormatId::Q3_SYM_E4M3));
    Q4_EXPECT(validate_q3_mag_lut(slot.meta_tail.mag_lut) == Q4Error::OK);

    AlignedBuffer<float> x_in(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_st(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_mt(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_acc(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_ref(4u * kHiddenDim, 64u);
    AlignedBuffer<float> mid_scratch(4u * kMoeInterDim, 64u);

    SplitMix64 rng(0xFEEDFACE00003535ULL);
    for (size_t i = 0; i < x_in.size(); ++i) {
        x_in[i] = rng.next_f32_normal(0.5f);
    }

    for (int m = 0; m < 4; ++m) {
        ref_cold3p5_expert_swiglu(slot, x_in.data() + static_cast<size_t>(m) * kHiddenDim,
                                  y_ref.data() + static_cast<size_t>(m) * kHiddenDim);
    }

    const float router_w[4] = {0.4f, 0.2f, 0.6f, 0.1f};

    for (int M = 1; M <= 4; ++M) {
        std::memset(y_st.data(), 0, y_st.size_bytes());
        std::memset(y_mt.data(), 0, y_mt.size_bytes());

        avx2_cold3p5_expert_swiglu_st(slot, x_in.data(), M, y_st.data());
        avx2_cold3p5_expert_swiglu(pool, slot, x_in.data(), M, mid_scratch.data(), y_mt.data());

        const size_t n_elems = static_cast<size_t>(M) * kHiddenDim;
        Q4_EXPECT(!has_nan_or_inf(y_st.data(), n_elems));
        Q4_EXPECT(!has_nan_or_inf(y_mt.data(), n_elems));

        const double diff_st = max_abs_diff(y_st.data(), y_ref.data(), n_elems);
        const double diff_mt = max_abs_diff(y_mt.data(), y_ref.data(), n_elems);
        const double bias_mt = std::fabs(mean_bias(y_mt.data(), y_ref.data(), n_elems));
        const double cos_mt = cosine_similarity(y_mt.data(), y_ref.data(), n_elems);
        const double diff_st_mt = max_abs_diff(y_st.data(), y_mt.data(), n_elems);

        Q4_EXPECT_MSG(diff_st <= 1e-4, "Q3_SYM ST M=%d max_abs_diff=%.3e", M, diff_st);
        Q4_EXPECT_MSG(diff_mt <= 1e-4, "Q3_SYM MT M=%d max_abs_diff=%.3e", M, diff_mt);
        Q4_EXPECT_MSG(bias_mt <= 1e-5, "Q3_SYM MT M=%d |mean_bias|=%.3e", M, bias_mt);
        Q4_EXPECT_MSG(cos_mt >= 0.999999, "Q3_SYM MT M=%d cos=%.9f", M, cos_mt);
        Q4_EXPECT_MSG(diff_st_mt <= 1e-5, "Q3_SYM ST vs MT M=%d diff=%.3e", M, diff_st_mt);

        for (size_t i = 0; i < n_elems; ++i) {
            y_acc[i] = -0.125f;
        }
        avx2_cold3p5_expert_swiglu_accum(pool, slot, x_in.data(), router_w, M,
                                         mid_scratch.data(), y_acc.data());
        std::vector<float> expected_acc(n_elems);
        for (int m = 0; m < M; ++m) {
            for (uint32_t d = 0; d < kHiddenDim; ++d) {
                const size_t idx = static_cast<size_t>(m) * kHiddenDim + d;
                expected_acc[idx] = -0.125f + router_w[m] * y_ref[idx];
            }
        }
        const double diff_acc = max_abs_diff(y_acc.data(), expected_acc.data(), n_elems);
        Q4_EXPECT_MSG(diff_acc <= 1e-4, "Q3_SYM accum M=%d max_abs_diff=%.3e", M, diff_acc);
    }

    // Adversarial NaN-scale (0x7F/0xFF) + zero-preservation + subnormal input test
    AlignedBuffer<Q4Cold3p5ExpertSlot> adv_buf(1, kPageAlignBytes);
    std::memcpy(adv_buf.data(), slot_buf.data(), sizeof(Q4Cold3p5ExpertSlot));
    Q4Cold3p5ExpertSlot& adv = adv_buf[0];
    for (size_t i = 0; i < sizeof(adv.up_scl); i += 13u) {
        adv.up_scl[i] = (i & 1u) ? 0x7Fu : 0xFFu;
    }
    for (size_t i = 0; i < sizeof(adv.down_scl); i += 23u) {
        adv.down_scl[i] = 0xFFu;
    }
    AlignedBuffer<float> x_sub(kHiddenDim, 64u);
    for (uint32_t i = 0; i < kHiddenDim; ++i) {
        x_sub[i] = (i % 5u == 0u) ? 1.0e-42f : x_in[i];
    }
    AlignedBuffer<float> y_adv_mt(kHiddenDim, 64u);
    AlignedBuffer<float> y_adv_ref(kHiddenDim, 64u);
    ref_cold3p5_expert_swiglu(adv, x_sub.data(), y_adv_ref.data());
    avx2_cold3p5_expert_swiglu(pool, adv, x_sub.data(), 1, mid_scratch.data(), y_adv_mt.data());
    Q4_EXPECT(!has_nan_or_inf(y_adv_mt.data(), kHiddenDim));
    const double diff_adv = max_abs_diff(y_adv_mt.data(), y_adv_ref.data(), kHiddenDim);
    Q4_EXPECT_MSG(diff_adv <= 1e-4, "Q3_SYM adversarial NaN-scale/subnormal diff=%.3e", diff_adv);
}

void test_cold_l3_timing_m1_to_m4(WorkerPool& pool) {
    // Allocate > 60 MiB >> 32 MiB Zen 3 L3 for each format so every call streams from DDR4
    constexpr size_t kNumNvfp4Slots = 36u;   // 36 * 1.691 MiB = 60.89 MiB
    constexpr size_t kNumCold3p5Slots = 48u; // 48 * 1.320 MiB = 63.38 MiB

    AlignedBuffer<Q4Nvfp4ExpertSlot> nvfp4_slots(kNumNvfp4Slots, kPageAlignBytes);
    AlignedBuffer<Q4Cold3p5ExpertSlot> q3_slots(kNumCold3p5Slots, kPageAlignBytes);

    // Initialize slots with valid scales (never 0x7F/0xFF) and valid Q3 LUT
    SplitMix64 rng(0x71A1C01D00000001ULL);
    for (size_t s = 0; s < kNumNvfp4Slots; ++s) {
        auto& sl = nvfp4_slots[s];
        const uint8_t fill_nib = static_cast<uint8_t>((s * 37u + 0x25u) & 0xFFu);
        std::memset(sl.gate_nib, fill_nib, sizeof(sl.gate_nib));
        std::memset(sl.up_nib, fill_nib ^ 0x13u, sizeof(sl.up_nib));
        std::memset(sl.down_nib, fill_nib ^ 0x41u, sizeof(sl.down_nib));
        std::memset(sl.gate_scl, 0x38u, sizeof(sl.gate_scl)); // 1.0f
        std::memset(sl.up_scl, 0x38u, sizeof(sl.up_scl));
        std::memset(sl.down_scl, 0x38u, sizeof(sl.down_scl));
        sl.meta_tail.tensor_scale[0] = 0.05f;
        sl.meta_tail.tensor_scale[1] = 0.05f;
        sl.meta_tail.tensor_scale[2] = 0.05f;
        sl.meta_tail.fmt_id = static_cast<uint32_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
    }

    for (size_t s = 0; s < kNumCold3p5Slots; ++s) {
        auto& sl = q3_slots[s];
        const uint8_t fill_q = static_cast<uint8_t>((s * 29u + 0x5Au) & 0xFFu);
        std::memset(sl.gate_qlo, fill_q, sizeof(sl.gate_qlo));
        std::memset(sl.up_qlo, fill_q ^ 0x33u, sizeof(sl.up_qlo));
        std::memset(sl.down_qlo, fill_q ^ 0xAAu, sizeof(sl.down_qlo));
        std::memset(sl.gate_qhi, fill_q ^ 0x0Fu, sizeof(sl.gate_qhi));
        std::memset(sl.up_qhi, fill_q ^ 0xF0u, sizeof(sl.up_qhi));
        std::memset(sl.down_qhi, fill_q ^ 0x55u, sizeof(sl.down_qhi));
        std::memset(sl.gate_scl, 0x38u, sizeof(sl.gate_scl));
        std::memset(sl.up_scl, 0x38u, sizeof(sl.up_scl));
        std::memset(sl.down_scl, 0x38u, sizeof(sl.down_scl));
        sl.meta_tail.tensor_scale[0] = 0.05f;
        sl.meta_tail.tensor_scale[1] = 0.05f;
        sl.meta_tail.tensor_scale[2] = 0.05f;
        for (int i = 0; i < 4; ++i) {
            sl.meta_tail.mag_lut[i] = kQ3MagLut[i];
        }
        sl.meta_tail.fmt_id = static_cast<uint32_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
    }

    AlignedBuffer<float> x_in(4u * kHiddenDim, 64u);
    AlignedBuffer<float> y_out(4u * kHiddenDim, 64u);
    AlignedBuffer<float> mid_scratch(4u * kMoeInterDim, 64u);
    for (size_t i = 0; i < x_in.size(); ++i) {
        x_in[i] = rng.next_f32_normal(0.5f);
    }

    // Warmup
    for (size_t s = 0; s < 4u; ++s) {
        avx2_nvfp4_expert_swiglu(pool, nvfp4_slots[s], x_in.data(), 1, mid_scratch.data(), y_out.data());
        avx2_cold3p5_expert_swiglu(pool, q3_slots[s], x_in.data(), 1, mid_scratch.data(), y_out.data());
    }

    std::printf("[test_quant_avx2_parity] 5c No-SMT Cold-L3 Timing (workers=%u, pinned=%d):\n",
                pool.num_workers(), pool.all_pinned_verified() ? 1 : 0);

    for (int M = 1; M <= 4; ++M) {
        std::vector<double> samples_4p5;
        samples_4p5.reserve(kNumNvfp4Slots);
        for (size_t s = 0; s < kNumNvfp4Slots; ++s) {
            const auto t0 = std::chrono::steady_clock::now();
            avx2_nvfp4_expert_swiglu(pool, nvfp4_slots[s], x_in.data(), M, mid_scratch.data(), y_out.data());
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            samples_4p5.push_back(us);
        }
        const double med_4p5 = median_us(samples_4p5);

        std::vector<double> samples_3p5;
        samples_3p5.reserve(kNumCold3p5Slots);
        for (size_t s = 0; s < kNumCold3p5Slots; ++s) {
            const auto t0 = std::chrono::steady_clock::now();
            avx2_cold3p5_expert_swiglu(pool, q3_slots[s], x_in.data(), M, mid_scratch.data(), y_out.data());
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            samples_3p5.push_back(us);
        }
        const double med_3p5 = median_us(samples_3p5);

        std::printf("  M=%d: 4.5-bpw NVFP4 median = %.2f us (gate <= 125 us) | "
                    "3.5-bpw Q3_SYM median = %.2f us (gate <= 120 us)\n",
                    M, med_4p5, med_3p5);

        Q4_EXPECT_MSG(med_4p5 <= 125.0, "4.5-bpw M=%d median=%.2f us > 125 us", M, med_4p5);
        Q4_EXPECT_MSG(med_3p5 <= 120.0, "3.5-bpw M=%d median=%.2f us > 120 us", M, med_3p5);
    }
}

}  // namespace

int main() {
    test_e4m3_lut_and_mxcsr();

    WorkerPool pool;
    const bool ok = pool.init(WorkerPool::kDefaultWorkers, true);
    Q4_EXPECT(ok);
    Q4_EXPECT(pool.num_workers() == 5u);

    test_nvfp4_parity_m1_to_m4(pool);
    test_cold3p5_parity_m1_to_m4(pool);
    test_cold_l3_timing_m1_to_m4(pool);

    // Re-check MXCSR DAZ=0/FTZ=0 after all AVX2 kernels
    Q4_EXPECT(is_mxcsr_daz_ftz_clear());
    Q4_EXPECT(WorkerPool::verify_daz_ftz_disabled());

    pool.shutdown();

    if (g_failures == 0) {
        std::printf("[PASS] test_quant_avx2_parity (%d checks, 0 failures, MXCSR=0x%04x)\n",
                    g_checks, get_mxcsr());
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_quant_avx2_parity (%d/%d checks failed)\n",
                 g_failures, g_checks);
    return 1;
}
