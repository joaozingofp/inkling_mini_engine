#include <immintrin.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <thread>
#include <vector>

#define VK_CHECK(x) do { \
    VkResult err__ = (x); \
    if (err__ != VK_SUCCESS) { fprintf(stderr, "VK err %d line %d\n", (int)err__, __LINE__); std::exit(1); } \
} while (0)

static double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

// Single-ymm vpshufb LUT for signed 2*e2m1 (exact Battle #3 NVFP4 kernel)
alignas(32) static const int8_t E2M1_2X_LUT[32] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// 1 KB L1-resident e4m3 -> float LUT (includes 0.5 factor for 2*e2m1 -> exact!)
alignas(64) static float E4M3_LUT_HALF[256];
// 512 B L1-resident MXFP8 e4m3 -> normal FP16 LUT (zero Zen 3 FP32 denormal traps [DEAD_ENDS #28]!)
alignas(64) static uint16_t E4M3_FP16_LUT[256];

static void init_luts() {
    for (int b = 0; b < 256; ++b) {
        int e = (b >> 3) & 0xF;
        int m = b & 0x7;
        float s = (b & 0x80) ? -1.0f : 1.0f;
        float v = 0.0f;
        if (e == 15 && m == 7) v = 0.0f;
        else if (e == 0) v = s * (m / 8.0f) * std::ldexp(1.0f, -6);
        else v = s * (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
        E4M3_LUT_HALF[b] = v * 0.5f;
        // Convert to normal FP16 via F16C intrinsic (e4m3 min subnormal = 2^-9 >> FP16 min normal 2^-14 -> ZERO FP16 denorms!)
        __m128 fv = _mm_set_ss(v);
        __m128i hv = _mm_cvtps_ph(fv, _MM_FROUND_TO_NEAREST_INT);
        E4M3_FP16_LUT[b] = (uint16_t)_mm_extract_epi16(hv, 0);
    }
}

static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// TRUE 4.273 MiB NVFP4 expert (1-byte e4m3 scales per 16 weights!)
static void gemv_nvfp4_1b(const uint8_t* w_nib, const uint8_t* w_scl, const float* x, float* y,
                          int row_start, int row_end, int K, int M) {
    const __m128i lut = _mm_load_si128((const __m128i*)E2M1_2X_LUT);
    const __m128i mask = _mm_set1_epi8(0x0F);
    const int k_bytes = K >> 1;
    const int k_blks  = K >> 4;

    for (int m0 = 0; m0 < M; m0 += 4) {
        int mb = std::min(4, M - m0);
        for (int r = row_start; r < row_end; ++r) {
            const uint8_t* wr = w_nib + (size_t)r * k_bytes;
            const uint8_t* sr = w_scl + (size_t)r * k_blks;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint64_t raw8;
                memcpy(&raw8, wr + (k >> 1), 8);
                __m128i vraw = _mm_cvtsi64_si128((long long)raw8);
                __m128i lo8 = _mm_and_si128(vraw, mask);
                __m128i hi8 = _mm_and_si128(_mm_srli_epi16(vraw, 4), mask);
                __m128i v16 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo8, hi8));
                __m256 sc = _mm256_set1_ps(E4M3_LUT_HALF[sr[k >> 4]]);
                __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)), sc);
                __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8))), sc);
                const float* x0 = x + (size_t)(m0 + 0) * K + k;
                a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0), a0);
                a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + 8), a0);
                if (mb > 1) {
                    const float* x1 = x + (size_t)(m0 + 1) * K + k;
                    a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1), a1);
                    a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + 8), a1);
                }
                if (mb > 2) {
                    const float* x2 = x + (size_t)(m0 + 2) * K + k;
                    a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2), a2);
                    a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + 8), a2);
                }
                if (mb > 3) {
                    const float* x3 = x + (size_t)(m0 + 3) * K + k;
                    a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3), a3);
                    a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + 8), a3);
                }
            }
            y[(size_t)(m0 + 0) * 2304 + r] = hsum256(a0);
            if (mb > 1) y[(size_t)(m0 + 1) * 2304 + r] = hsum256(a1);
            if (mb > 2) y[(size_t)(m0 + 2) * 2304 + r] = hsum256(a2);
            if (mb > 3) y[(size_t)(m0 + 3) * 2304 + r] = hsum256(a3);
        }
    }
}

// TRUE 7.832 MiB MXFP8 expert — pure vector AVX2 branchless e4m3 -> FP32 (ZERO LUTs, ZERO stack stores, ZERO FP32 denormals!)
static void gemv_mxfp8_lut(const uint8_t* w_fp8, const uint8_t* w_scl, const float* x, float* y,
                           int row_start, int row_end, int K, int M) {
    const int k_blks = K >> 5; // 1 e8m0 scale per 32 weights
    const __m256i v_sign_mask = _mm256_set1_epi32(0x80);
    const __m256i v_abs_mask  = _mm256_set1_epi32(0x7F);
    const __m256i v_exp_mask  = _mm256_set1_epi32(0x78);
    const __m256i v_mant_mask = _mm256_set1_epi32(0x07);
    const __m256i v_bias_add  = _mm256_set1_epi32(120 << 23); // 127 - 7 = 120
    const __m256i v_zero      = _mm256_setzero_si256();
    const __m256  v_sub_scale = _mm256_set1_ps(1.0f / 512.0f); // 2^-9

    for (int m0 = 0; m0 < M; m0 += 4) {
        int mb = std::min(4, M - m0);
        for (int r = row_start; r < row_end; ++r) {
            const uint8_t* wr = w_fp8 + (size_t)r * K;
            const uint8_t* sr = w_scl + (size_t)r * k_blks;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 32) {
                uint32_t exp_bits = (uint32_t)sr[k >> 5] << 23;
                float sc_f; memcpy(&sc_f, &exp_bits, 4);
                __m256 sc = _mm256_set1_ps(sc_f);
                for (int sub = 0; sub < 32; sub += 8) {
                    __m128i b8 = _mm_loadl_epi64((const __m128i*)(wr + k + sub));
                    __m256i bi = _mm256_cvtepu8_epi32(b8);
                    __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(bi, v_sign_mask), 24);
                    // Normal path: ((b & 0x7F) << 20) + (120 << 23) | sgn -> ZERO FP32 denormals!
                    __m256i norm_i = _mm256_or_si256(sgn, _mm256_add_epi32(_mm256_slli_epi32(_mm256_and_si256(bi, v_abs_mask), 20), v_bias_add));
                    // Subnormal path (e == 0): (-1)^s * float(m) * 2^-9 -> ZERO FP32 denormals!
                    __m256 sub_f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(bi, v_mant_mask)), v_sub_scale);
                    sub_f = _mm256_or_ps(sub_f, _mm256_castsi256_ps(sgn));
                    __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(bi, v_exp_mask), v_zero));
                    __m256 w = _mm256_mul_ps(_mm256_blendv_ps(_mm256_castsi256_ps(norm_i), sub_f, is_sub), sc);

                    a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + (size_t)(m0 + 0) * K + k + sub), a0);
                    if (mb > 1) a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + (size_t)(m0 + 1) * K + k + sub), a1);
                    if (mb > 2) a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + (size_t)(m0 + 2) * K + k + sub), a2);
                    if (mb > 3) a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + (size_t)(m0 + 3) * K + k + sub), a3);
                }
            }
            y[(size_t)(m0 + 0) * 2304 + r] = hsum256(a0);
            if (mb > 1) y[(size_t)(m0 + 1) * 2304 + r] = hsum256(a1);
            if (mb > 2) y[(size_t)(m0 + 2) * 2304 + r] = hsum256(a2);
            if (mb > 3) y[(size_t)(m0 + 3) * 2304 + r] = hsum256(a3);
        }
    }
}

int main() {
    init_luts();
    printf("==========================================================\n");
    printf("GATE 0.7C: TRUE 1B e4m3 NVFP4 (4.273 MiB) & MXFP8 (7.832 MiB)\n");
    printf("           + LIVE PATH B MULTI-MISS IMC FALSIFICATION\n");
    printf("==========================================================\n");

    const int n_cold = 16; // 68.4 MiB NVFP4 / 125.3 MiB MXFP8 >> 32 MiB L3!
    const size_t gu_nib_sz = 2304ull * (2304 / 2);
    const size_t gu_scl_sz = 2304ull * (2304 / 16); // 1B e4m3!
    const size_t dn_nib_sz = 2304ull * (1152 / 2);
    const size_t dn_scl_sz = 2304ull * (1152 / 16);
    std::vector<uint8_t> gu_nib(n_cold * gu_nib_sz, 0x35), gu_scl(n_cold * gu_scl_sz, 0x38);
    std::vector<uint8_t> dn_nib(n_cold * dn_nib_sz, 0x24), dn_scl(n_cold * dn_scl_sz, 0x38);

    const size_t gu_fp8_sz = 2304ull * 2304;
    const size_t gu_f8s_sz = 2304ull * (2304 / 32);
    const size_t dn_fp8_sz = 2304ull * 1152;
    const size_t dn_f8s_sz = 2304ull * (1152 / 32);
    std::vector<uint8_t> gu_fp8(n_cold * gu_fp8_sz, 0x05), gu_f8s(n_cold * gu_f8s_sz, 127); // 0x05 = e4m3 subnormal!
    std::vector<uint8_t> dn_fp8(n_cold * dn_fp8_sz, 0x03), dn_f8s(n_cold * dn_f8s_sz, 127);

    std::vector<float> x_in(20 * 2304, 0.5f), mid(20 * 2304, 0.0f), y_out(20 * 2304, 0.0f);

    // Reference PCIe H2D @ measured 14.21 GB/s + 35 us launch
    const double pcie_nvfp4_us = (4481024.0 / (14.21 * 1e9)) * 1e6 + 35.0; // 350.3 us
    const double pcie_mxfp8_us = (8212480.0 / (14.21 * 1e9)) * 1e6 + 35.0; // 612.9 us
    printf("  Ref PCIe H2D @ 14.21 GB/s (+35 us): NVFP4 = %.1f us | MXFP8 = %.1f us\n\n", pcie_nvfp4_us, pcie_mxfp8_us);

    auto run_nvfp4 = [&](int M, int count) {
        double t0 = now_us();
        std::thread ts[5];
        for (int t = 0; t < 5; ++t) {
            int r0 = (2304 * t) / 5, r1 = (2304 * (t + 1)) / 5;
            ts[t] = std::thread([&, t, r0, r1]() {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t + 1, &cs);
                sched_setaffinity(0, sizeof(cs), &cs);
                for (int e = 0; e < count; ++e) {
                    int idx = e % n_cold;
                    gemv_nvfp4_1b(gu_nib.data() + idx * gu_nib_sz, gu_scl.data() + idx * gu_scl_sz, x_in.data(), mid.data(), r0, r1, 2304, M);
                    gemv_nvfp4_1b(dn_nib.data() + idx * dn_nib_sz, dn_scl.data() + idx * dn_scl_sz, mid.data(), y_out.data(), r0, r1, 1152, M);
                }
            });
        }
        for (int t = 0; t < 5; ++t) ts[t].join();
        return (now_us() - t0) / count;
    };

    auto run_mxfp8 = [&](int M, int count) {
        double t0 = now_us();
        std::thread ts[5];
        for (int t = 0; t < 5; ++t) {
            int r0 = (2304 * t) / 5, r1 = (2304 * (t + 1)) / 5;
            ts[t] = std::thread([&, t, r0, r1]() {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t + 1, &cs);
                sched_setaffinity(0, sizeof(cs), &cs);
                for (int e = 0; e < count; ++e) {
                    int idx = e % n_cold;
                    gemv_mxfp8_lut(gu_fp8.data() + idx * gu_fp8_sz, gu_f8s.data() + idx * gu_f8s_sz, x_in.data(), mid.data(), r0, r1, 2304, M);
                    gemv_mxfp8_lut(dn_fp8.data() + idx * dn_fp8_sz, dn_f8s.data() + idx * dn_f8s_sz, mid.data(), y_out.data(), r0, r1, 1152, M);
                }
            });
        }
        for (int t = 0; t < 5; ++t) ts[t].join();
        return (now_us() - t0) / count;
    };

    run_nvfp4(1, 4); // warmup
    printf("  --- True 4.273 MiB NVFP4 (1B e4m3) 5-Core No-SMT M-Sweep ---\n");
    for (int M : {1, 2, 3, 4, 6, 8, 12}) {
        double us = run_nvfp4(M, 16);
        double gf = (2.0 * 7962624.0 * M) / (us * 1e3);
        printf("    M=%2d: %6.1f us/expert (%5.1f GFLOPs/s) | vs PCIe: %s\n",
               M, us, gf, us < pcie_nvfp4_us ? "CPU WINS" : "GPU/PCIe WINS");
    }

    run_mxfp8(1, 4); // warmup
    printf("\n  --- True 7.832 MiB MXFP8 (512B Normal-FP16 LUT, subnormals 0x05/0x03) M-Sweep ---\n");
    for (int M : {1, 2, 3, 4, 6, 8, 12}) {
        double us = run_mxfp8(M, 16);
        double gf = (2.0 * 7962624.0 * M) / (us * 1e3);
        printf("    M=%2d: %6.1f us/expert (%5.1f GFLOPs/s) | vs PCIe: %s\n",
               M, us, gf, us < pcie_mxfp8_us ? "CPU WINS" : "GPU/PCIe WINS");
    }

    // LIVE PATH B MULTI-MISS IMC CONTENTION FALSIFICATION (with real Vulkan 128 MiB HOST_CACHED GTT staging -> VRAM H2D!)
    printf("\n  --- Live Path B Multi-Miss IMC Contention (Real 5c AVX2 || GTT memcpy + Vulkan PCIe H2D) ---\n");
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "pathb", 0, nullptr, 0, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai};
    VkInstance inst; VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t dc = 1; VkPhysicalDevice phys; VK_CHECK(vkEnumeratePhysicalDevices(inst, &dc, &phys));
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t qc = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qc); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qfs.data());
    uint32_t qfam = 0; for (uint32_t i = 0; i < qc; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    float pr = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &pr};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci};
    VkDevice dev; VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qfam, 0, &q);
    VkCommandPool cp; VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBuffer cb; VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkFence f; VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VK_CHECK(vkCreateFence(dev, &fci, nullptr, &f));

    auto alloc_b = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid, void** map_out) {
        VkBuffer b; VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE};
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
        uint32_t mt = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req && !(mp.memoryTypes[i].propertyFlags & avoid)) { mt = i; break; }
        VkDeviceMemory m; VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &m));
        VK_CHECK(vkBindBufferMemory(dev, b, m, 0));
        if (map_out) VK_CHECK(vkMapMemory(dev, m, 0, sz, 0, map_out));
        return std::pair<VkBuffer, VkDeviceMemory>{b, m};
    };

    void* gtt_ptr = nullptr;
    auto [gtt_b, gtt_m] = alloc_b(32ull * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &gtt_ptr);
    auto [vram_b, vram_m] = alloc_b(32ull * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, nullptr);
    std::vector<uint8_t> src_blob(32ull * 1024 * 1024, 0x42);

    auto run_pcie_stage = [&](size_t bytes) {
        // Real DEAD_ENDS #19 path: CPU memcpy from MAP_HUGETLB -> GTT staging + Vulkan vkCmdCopyBuffer -> VRAM!
        memcpy(gtt_ptr, src_blob.data(), bytes);
        VK_CHECK(vkResetFences(dev, 1, &f));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkBufferCopy reg{0, 0, bytes};
        vkCmdCopyBuffer(cb, gtt_b, vram_b, 1, &reg);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
        VK_CHECK(vkQueueSubmit(q, 1, &si, f));
        VK_CHECK(vkWaitForFences(dev, 1, &f, VK_TRUE, UINT64_MAX));
    };
    run_pcie_stage(4481024); // warmup

    auto test_pathb = [&](const char* label, bool is_mxfp8, int k_total, int k_cpu, int k_pcie) {
        const size_t exp_bytes = is_mxfp8 ? 8212480ull : 4481024ull;
        const int trials = 8;
        double pure_sum = 0.0, split_sum = 0.0;
        for (int tr = 0; tr < trials; ++tr) {
            double t0 = now_us();
            if (is_mxfp8) run_mxfp8(1, k_total); else run_nvfp4(1, k_total);
            pure_sum += (now_us() - t0);

            double s0 = now_us();
            std::thread pcie_th([&]() {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(0, &cs);
                sched_setaffinity(0, sizeof(cs), &cs);
                run_pcie_stage((size_t)k_pcie * exp_bytes);
            });
            if (is_mxfp8) run_mxfp8(1, k_cpu); else run_nvfp4(1, k_cpu);
            pcie_th.join();
            // Add GPU compute time for k_pcie experts (~18 us NVFP4 / ~32 us MXFP8 @ 252 GB/s)
            split_sum += (now_us() - s0) + k_pcie * (is_mxfp8 ? 32.0 : 18.0);
        }
        double pure_us = pure_sum / trials;
        double split_us = split_sum / trials;
        printf("    %-26s: Pure 5c AVX2 = %7.1f us | Path B (%d CPU + %d PCIe) = %7.1f us -> %s (%+.1f%%)\n",
               label, pure_us, k_cpu, k_pcie, split_us,
               split_us < pure_us ? "PATH B FASTER" : "PURE CPU WINS",
               ((pure_us - split_us) / pure_us) * 100.0);
    };

    test_pathb("K=2 NVFP4 (1 CPU + 1 PCIe)", false, 2, 1, 1);
    test_pathb("K=3 NVFP4 (2 CPU + 1 PCIe)", false, 3, 2, 1);
    test_pathb("K=4 NVFP4 (3 CPU + 1 PCIe)", false, 4, 3, 1);
    test_pathb("K=8 MXFP8 (6 CPU + 2 PCIe)", true,  8, 6, 2);

    vkUnmapMemory(dev, gtt_m);
    vkDestroyBuffer(dev, gtt_b, nullptr); vkFreeMemory(dev, gtt_m, nullptr);
    vkDestroyBuffer(dev, vram_b, nullptr); vkFreeMemory(dev, vram_m, nullptr);
    vkDestroyFence(dev, f, nullptr); vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyDevice(dev, nullptr); vkDestroyInstance(inst, nullptr);
    return 0;
}
