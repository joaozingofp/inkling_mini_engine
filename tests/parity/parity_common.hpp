#pragma once

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "qwen4/engram_format.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/q4k_format.h"

namespace qwen4::parity {

// ============================================================================
// Lightweight Test Harness (0 -Werror warnings)
// ============================================================================

inline int g_failures = 0;
inline int g_checks = 0;

#define Q4_EXPECT(cond)                                                              \
    do {                                                                             \
        ++::qwen4::parity::g_checks;                                                 \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);   \
            ++::qwen4::parity::g_failures;                                           \
        }                                                                            \
    } while (0)

#define Q4_EXPECT_MSG(cond, fmt, ...)                                                \
    do {                                                                             \
        ++::qwen4::parity::g_checks;                                                 \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s | " fmt "\n",                     \
                         __FILE__, __LINE__, #cond, ##__VA_ARGS__);                  \
            ++::qwen4::parity::g_failures;                                           \
        }                                                                            \
    } while (0)

// ============================================================================
// RAII Aligned Buffer (for AVX2 64B and O_DIRECT 4096B alignment)
// ============================================================================

template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    AlignedBuffer(size_t count, size_t alignment = 64u) { resize(count, alignment); }

    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_), alignment_(other.alignment_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            alignment_ = other.alignment_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void resize(size_t count, size_t alignment = 64u) {
        reset();
        if (count == 0) {
            return;
        }
        alignment_ = std::max(alignment, alignof(T));
        const size_t raw_bytes = count * sizeof(T);
        const size_t alloc_bytes = ((raw_bytes + alignment_ - 1u) / alignment_) * alignment_;
        void* p = nullptr;
        if (posix_memalign(&p, alignment_, alloc_bytes) != 0 || p == nullptr) {
            std::fprintf(stderr, "FATAL: posix_memalign(%zu, %zu) failed\n", alignment_, alloc_bytes);
            std::abort();
        }
        std::memset(p, 0, alloc_bytes);
        ptr_ = static_cast<T*>(p);
        count_ = count;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            std::free(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t size_bytes() const noexcept { return count_ * sizeof(T); }
    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
    size_t alignment_ = 64u;
};

// ============================================================================
// Deterministic PRNG (SplitMix64)
// ============================================================================

class SplitMix64 {
public:
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    constexpr uint32_t next_u32() noexcept {
        return static_cast<uint32_t>(next_u64() >> 32);
    }

    // Uniform in [-1.0, 1.0]
    float next_f32_signed(float scale = 1.0f) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
    }

    // Approximate Gaussian via CLT (sum of 6 uniforms)
    float next_f32_normal(float stddev = 1.0f) noexcept {
        double sum = 0.0;
        for (int i = 0; i < 6; ++i) {
            sum += static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        }
        // mean = 3.0, var = 6 / 12 = 0.5 => stddev = sqrt(0.5)
        return static_cast<float>((sum - 3.0) * 1.4142135623730951 * static_cast<double>(stddev));
    }

private:
    uint64_t state_;
};

// ============================================================================
// Numerical Comparison & Hardware Hygiene Helpers
// ============================================================================

inline bool has_nan_or_inf(const float* data, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i]) || std::isinf(data[i])) {
            return true;
        }
    }
    return false;
}

inline double max_abs_diff(const float* a, const float* b, size_t n) noexcept {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) {
            m = d;
        }
    }
    return m;
}

inline double mean_bias(const float* a, const float* b, size_t n) noexcept {
    if (n == 0) {
        return 0.0;
    }
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += static_cast<double>(a[i]) - static_cast<double>(b[i]);
    }
    return s / static_cast<double>(n);
}

inline double cosine_similarity(const float* a, const float* b, size_t n) noexcept {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 || nb == 0.0) {
        return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

inline uint32_t float_ulp_diff(float a, float b) noexcept {
    uint32_t ua = 0;
    uint32_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    auto ordered = [](uint32_t u) noexcept -> uint32_t {
        return (u & 0x80000000u) ? (0x80000000u - u) : (u + 0x80000000u);
    };
    const uint32_t oa = ordered(ua);
    const uint32_t ob = ordered(ub);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

inline uint32_t get_mxcsr() noexcept {
    return _mm_getcsr();
}

// DEAD_ENDS #28 / #45: DAZ (bit 6, 0x0040) and FTZ (bit 15, 0x8000) must be 0.
inline bool is_mxcsr_daz_ftz_clear() noexcept {
    return (get_mxcsr() & 0x8040u) == 0u;
}

inline double median_us(std::vector<double>& samples) {
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    const size_t mid = samples.size() / 2u;
    if ((samples.size() & 1u) != 0u) {
        return samples[mid];
    }
    return 0.5 * (samples[mid - 1u] + samples[mid]);
}

// ============================================================================
// Independent Reference Math (matches tools/oracle/q4_ref_math.py §1.1)
// ============================================================================

inline constexpr float kRefE2m1MagLut[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

inline float ref_decode_e4m3fn_unsigned(uint8_t b) noexcept {
    const uint8_t u = b & 0x7Fu;
    if (u == 0x7Fu) {
        return 0.0f;  // NaN code masked strictly to 0.0f
    }
    const int e = static_cast<int>((u >> 3) & 0x0Fu);
    const int m = static_cast<int>(u & 0x07u);
    if (e == 0) {
        return static_cast<float>(m) * (1.0f / 512.0f);  // m * 2^-9
    }
    const float mant = 1.0f + static_cast<float>(m) * 0.125f;
    return std::ldexp(mant, e - 7);
}

inline float ref_decode_e4m3fn_signed(uint8_t b) noexcept {
    if ((b & 0x7Fu) == 0x7Fu) {
        return 0.0f;
    }
    const float mag = ref_decode_e4m3fn_unsigned(b & 0x7Fu);
    return (b & 0x80u) ? -mag : mag;
}

inline uint8_t ref_encode_e4m3fn_unsigned(float val) noexcept {
    if (!std::isfinite(val) || val <= 0.0f) {
        return 0u;
    }
    if (val >= 448.0f) {
        return 0x7Eu;
    }
    uint8_t best_code = 0u;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint32_t c = 0u; c < 0x7Fu; ++c) {
        const float decoded = ref_decode_e4m3fn_unsigned(static_cast<uint8_t>(c));
        const float err = std::fabs(decoded - val);
        if (err < best_err) {
            best_err = err;
            best_code = static_cast<uint8_t>(c);
        }
    }
    return best_code;
}

inline uint8_t ref_encode_e4m3fn_signed(float val) noexcept {
    if (!std::isfinite(val) || val == 0.0f) {
        return 0u;
    }
    const uint8_t mag = ref_encode_e4m3fn_unsigned(std::fabs(val));
    if (mag == 0u) {
        return 0u;  // canonical +0.0
    }
    return static_cast<uint8_t>((val < 0.0f ? 0x80u : 0x00u) | mag);
}

inline float ref_decode_e2m1(uint8_t nibble) noexcept {
    const float mag = kRefE2m1MagLut[nibble & 0x07u];
    return (nibble & 0x08u) ? -mag : mag;
}

inline uint8_t ref_encode_e2m1(float x) noexcept {
    if (!std::isfinite(x)) {
        return 0u;
    }
    const float ax = std::fabs(x);
    uint8_t mag_idx = 0u;
    if (ax >= 5.0f) {
        mag_idx = 7u;
    } else if (ax >= 3.5f) {
        mag_idx = 6u;
    } else if (ax >= 2.5f) {
        mag_idx = 5u;
    } else if (ax >= 1.75f) {
        mag_idx = 4u;
    } else if (ax >= 1.25f) {
        mag_idx = 3u;
    } else if (ax >= 0.75f) {
        mag_idx = 2u;
    } else if (ax >= 0.25f) {
        mag_idx = 1u;
    } else {
        return 0u;  // canonical +0.0
    }
    return static_cast<uint8_t>((x < 0.0f ? 0x08u : 0x00u) | mag_idx);
}

inline float ref_fp16_to_f32(uint16_t h) noexcept {
    return _cvtsh_ss(h);
}

inline uint16_t ref_f32_to_fp16(float x) noexcept {
    return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

inline double ref_silu_f64(double x) noexcept {
    return x / (1.0 + std::exp(-x));
}

inline float ref_silu_f32(float x) noexcept {
    return static_cast<float>(ref_silu_f64(static_cast<double>(x)));
}

// Qwen4MoeTextRMSNorm (+1.0 zero-centered, §1.1 #3)
inline void ref_rmsnorm_plus1(const float* x,
                              const float* weight,
                              float* out,
                              size_t n,
                              float eps = 1e-6f) noexcept {
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps));
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(static_cast<double>(x[i]) * inv_rms *
                                    (1.0 + static_cast<double>(weight[i])));
    }
}

// Exact Castagnoli CRC32C (matches SSE4.2 _mm_crc32_u8/u64)
inline uint32_t ref_crc32c(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, sizeof(v));
        crc = static_cast<uint32_t>(_mm_crc32_u64(crc, v));
    }
    for (; i < len; ++i) {
        crc = _mm_crc32_u8(crc, p[i]);
    }
    return crc ^ 0xFFFFFFFFu;
}

// Reference FP64 SwiGLU expert evaluation on planar 4.5-bpw Q4Nvfp4ExpertSlot
inline void ref_nvfp4_expert_swiglu(const Q4Nvfp4ExpertSlot& slot,
                                    const float x_in[kHiddenDim],
                                    float out_f32[kHiddenDim]) noexcept {
    double h_inter[kMoeInterDim];
    const double ts_gate = static_cast<double>(slot.meta_tail.tensor_scale[0]);
    const double ts_up   = static_cast<double>(slot.meta_tail.tensor_scale[1]);
    const double ts_down = static_cast<double>(slot.meta_tail.tensor_scale[2]);

    for (uint32_t r = 0; r < kMoeInterDim; ++r) {
        double acc_g = 0.0;
        double acc_u = 0.0;
        const uint8_t* g_nib = slot.gate_nib + static_cast<size_t>(r) * (kHiddenDim / 2u);
        const uint8_t* u_nib = slot.up_nib   + static_cast<size_t>(r) * (kHiddenDim / 2u);
        const uint8_t* g_scl = slot.gate_scl + static_cast<size_t>(r) * (kHiddenDim / 16u);
        const uint8_t* u_scl = slot.up_scl   + static_cast<size_t>(r) * (kHiddenDim / 16u);

        for (uint32_t blk = 0; blk < kHiddenDim / 16u; ++blk) {
            const double sg = static_cast<double>(ref_decode_e4m3fn_unsigned(g_scl[blk])) * ts_gate;
            const double su = static_cast<double>(ref_decode_e4m3fn_unsigned(u_scl[blk])) * ts_up;
            double bg = 0.0;
            double bu = 0.0;
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint8_t gb = g_nib[blk * 8u + j];
                const uint8_t ub = u_nib[blk * 8u + j];
                const double x0 = static_cast<double>(x_in[blk * 16u + j * 2u]);
                const double x1 = static_cast<double>(x_in[blk * 16u + j * 2u + 1u]);
                bg += static_cast<double>(ref_decode_e2m1(gb & 0x0Fu)) * x0 +
                      static_cast<double>(ref_decode_e2m1((gb >> 4) & 0x0Fu)) * x1;
                bu += static_cast<double>(ref_decode_e2m1(ub & 0x0Fu)) * x0 +
                      static_cast<double>(ref_decode_e2m1((ub >> 4) & 0x0Fu)) * x1;
            }
            acc_g += bg * sg;
            acc_u += bu * su;
        }
        h_inter[r] = ref_silu_f64(acc_g) * acc_u;
    }

    for (uint32_t r = 0; r < kHiddenDim; ++r) {
        double acc_d = 0.0;
        const uint8_t* d_nib = slot.down_nib + static_cast<size_t>(r) * (kMoeInterDim / 2u);
        const uint8_t* d_scl = slot.down_scl + static_cast<size_t>(r) * (kMoeInterDim / 16u);
        for (uint32_t blk = 0; blk < kMoeInterDim / 16u; ++blk) {
            const double sd = static_cast<double>(ref_decode_e4m3fn_unsigned(d_scl[blk])) * ts_down;
            double bd = 0.0;
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint8_t db = d_nib[blk * 8u + j];
                bd += static_cast<double>(ref_decode_e2m1(db & 0x0Fu)) * h_inter[blk * 16u + j * 2u] +
                      static_cast<double>(ref_decode_e2m1((db >> 4) & 0x0Fu)) * h_inter[blk * 16u + j * 2u + 1u];
            }
            acc_d += bd * sd;
        }
        out_f32[r] = static_cast<float>(acc_d);
    }
}

// Reference FP64 SwiGLU expert evaluation on planar 3.5-bpw Q4Cold3p5ExpertSlot
inline void ref_cold3p5_expert_swiglu(const Q4Cold3p5ExpertSlot& slot,
                                      const float x_in[kHiddenDim],
                                      float out_f32[kHiddenDim]) noexcept {
    double h_inter[kMoeInterDim];
    const double ts_gate = static_cast<double>(slot.meta_tail.tensor_scale[0]);
    const double ts_up   = static_cast<double>(slot.meta_tail.tensor_scale[1]);
    const double ts_down = static_cast<double>(slot.meta_tail.tensor_scale[2]);
    const float* lut     = slot.meta_tail.mag_lut;

    for (uint32_t r = 0; r < kMoeInterDim; ++r) {
        double acc_g = 0.0;
        double acc_u = 0.0;
        const uint8_t* g_qlo = slot.gate_qlo + static_cast<size_t>(r) * (kHiddenDim / 4u);
        const uint8_t* u_qlo = slot.up_qlo   + static_cast<size_t>(r) * (kHiddenDim / 4u);
        const uint8_t* g_qhi = slot.gate_qhi + static_cast<size_t>(r) * (kHiddenDim / 8u);
        const uint8_t* u_qhi = slot.up_qhi   + static_cast<size_t>(r) * (kHiddenDim / 8u);
        const uint8_t* g_scl = slot.gate_scl + static_cast<size_t>(r) * (kHiddenDim / 16u);
        const uint8_t* u_scl = slot.up_scl   + static_cast<size_t>(r) * (kHiddenDim / 16u);

        for (uint32_t blk = 0; blk < kHiddenDim / 16u; ++blk) {
            const double sg = static_cast<double>(ref_decode_e4m3fn_unsigned(g_scl[blk])) * ts_gate;
            const double su = static_cast<double>(ref_decode_e4m3fn_unsigned(u_scl[blk])) * ts_up;
            double bg = 0.0;
            double bu = 0.0;
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t col = blk * 16u + k;
                const uint8_t g_mag_i = static_cast<uint8_t>((g_qlo[col >> 2] >> ((col & 3u) * 2u)) & 3u);
                const uint8_t u_mag_i = static_cast<uint8_t>((u_qlo[col >> 2] >> ((col & 3u) * 2u)) & 3u);
                const uint8_t g_sgn   = static_cast<uint8_t>((g_qhi[col >> 3] >> (col & 7u)) & 1u);
                const uint8_t u_sgn   = static_cast<uint8_t>((u_qhi[col >> 3] >> (col & 7u)) & 1u);
                const double wg = g_sgn ? -static_cast<double>(lut[g_mag_i]) : static_cast<double>(lut[g_mag_i]);
                const double wu = u_sgn ? -static_cast<double>(lut[u_mag_i]) : static_cast<double>(lut[u_mag_i]);
                const double xv = static_cast<double>(x_in[col]);
                bg += wg * xv;
                bu += wu * xv;
            }
            acc_g += bg * sg;
            acc_u += bu * su;
        }
        h_inter[r] = ref_silu_f64(acc_g) * acc_u;
    }

    for (uint32_t r = 0; r < kHiddenDim; ++r) {
        double acc_d = 0.0;
        const uint8_t* d_qlo = slot.down_qlo + static_cast<size_t>(r) * (kMoeInterDim / 4u);
        const uint8_t* d_qhi = slot.down_qhi + static_cast<size_t>(r) * (kMoeInterDim / 8u);
        const uint8_t* d_scl = slot.down_scl + static_cast<size_t>(r) * (kMoeInterDim / 16u);

        for (uint32_t blk = 0; blk < kMoeInterDim / 16u; ++blk) {
            const double sd = static_cast<double>(ref_decode_e4m3fn_unsigned(d_scl[blk])) * ts_down;
            double bd = 0.0;
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t col = blk * 16u + k;
                const uint8_t d_mag_i = static_cast<uint8_t>((d_qlo[col >> 2] >> ((col & 3u) * 2u)) & 3u);
                const uint8_t d_sgn   = static_cast<uint8_t>((d_qhi[col >> 3] >> (col & 7u)) & 1u);
                const double wd = d_sgn ? -static_cast<double>(lut[d_mag_i]) : static_cast<double>(lut[d_mag_i]);
                bd += wd * h_inter[col];
            }
            acc_d += bd * sd;
        }
        out_f32[r] = static_cast<float>(acc_d);
    }
}

// Reference Q8_0_BLK32 Engram row unpack (136 B -> 128 FP32)
inline void ref_dequant_q8_0_blk32_row(const uint8_t src136[136], float dst128[128]) noexcept {
    const auto* q = reinterpret_cast<const int8_t*>(src136);
    uint16_t scales[4];
    std::memcpy(scales, src136 + 128u, sizeof(scales));
    for (uint32_t b = 0; b < 4u; ++b) {
        const float scl = ref_fp16_to_f32(scales[b]);
        for (uint32_t i = 0; i < 32u; ++i) {
            dst128[b * 32u + i] = static_cast<float>(q[b * 32u + i]) * scl;
        }
    }
}

// Reference upstream Engram _shift_right_ignore_eos + 8-bigram + 8-trigram prime-mod hash
inline void ref_engram_hash_token(uint32_t t0,
                                  uint32_t t_minus1,
                                  uint32_t t_minus2,
                                  const EngramFileHeader& hdr,
                                  uint32_t out_rows[16]) noexcept {
    // Upstream _shift_right_ignore_eos(eos_token_id = 248044):
    // If t0 == eos -> both shifted positions are eos? Wait: let's match modeling_qwen4_moe.py exact formula!
    // In _shift_right_ignore_eos:
    //   prev_eos[i] = max_{j < i, tok[j] == eos} j (or -1 if none)
    //   segment_start[i] = prev_eos[i] + 1
    //   pos_in_seg[i] = i - segment_start[i]
    //   valid(shift) = (pos_in_seg[i] >= shift)
    // Thus for a token at position i with history (t_minus2, t_minus1, t0):
    //   - shift=1 sees t_minus1 if t_minus1 != eos, else eos
    //   - shift=2 sees t_minus2 if t_minus1 != eos && t_minus2 != eos, else eos
    // Note: if t0 == eos, prev_eos[i] looks strictly at j < i, so t0 itself starts the NEXT segment!
    const uint32_t eos = hdr.eos_token_id;
    const uint64_t s0 = static_cast<uint64_t>(t0);
    const uint64_t s1 = (t_minus1 == eos) ? static_cast<uint64_t>(eos) : static_cast<uint64_t>(t_minus1);
    const uint64_t s2 = (t_minus1 == eos || t_minus2 == eos)
                            ? static_cast<uint64_t>(eos)
                            : static_cast<uint64_t>(t_minus2);

    for (uint32_t h = 0; h < 8u; ++h) {
        const uint64_t mixed = (s0 * hdr.hash_p1[h]) ^ (s1 * hdr.hash_p2[h]) ^ hdr.hash_salt[h];
        out_rows[h] = static_cast<uint32_t>((mixed % hdr.hash_size[h]) + hdr.hash_base[h]);
    }
    for (uint32_t h = 8u; h < 16u; ++h) {
        const uint64_t mixed = (s0 * hdr.hash_p1[h]) ^ (s1 * hdr.hash_p2[h]) ^
                               (s2 * hdr.hash_p3[h - 8u]) ^ hdr.hash_salt[h];
        out_rows[h] = static_cast<uint32_t>((mixed % hdr.hash_size[h]) + hdr.hash_base[h]);
    }
}

// Reference partial RoPE cos/sin (FP64 trig -> FP32, §1.1 #7, DEAD_ENDS #6)
inline void ref_compute_rope_cos_sin(int32_t pos,
                                     uint32_t rotary_dim,
                                     double rope_theta,
                                     float* cos_out,
                                     float* sin_out) noexcept {
    const uint32_t half = rotary_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(rope_theta, static_cast<double>(2u * i) / static_cast<double>(rotary_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        cos_out[i] = c;
        cos_out[i + half] = c;
        sin_out[i] = s;
        sin_out[i + half] = s;
    }
}

// Reference partial RoPE: rotates [0..rotary_dim), 0-ULP passthrough on [rotary_dim..head_dim)
inline void ref_apply_partial_rope(const float* x,
                                   const float* cos_buf,
                                   const float* sin_buf,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   float* out) noexcept {
    const uint32_t half = rotary_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const float x0 = x[i];
        const float x1 = x[i + half];
        const float c = cos_buf[i];
        const float s = sin_buf[i];
        out[i]        = x0 * c - x1 * s;
        out[i + half] = x1 * c + x0 * s;
    }
    for (uint32_t i = rotary_dim; i < head_dim; ++i) {
        out[i] = x[i];  // strict 0-ULP passthrough
    }
}

}  // namespace qwen4::parity
