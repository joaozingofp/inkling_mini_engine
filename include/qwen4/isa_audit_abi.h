#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4/error.h"

namespace qwen4 {

// ============================================================================
// Live VK_KHR_pipeline_executable_properties ACO ISA Audit & Startup Selftest ABI
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md §0.1, §2.2, §4.2 & DEAD_ENDS #1, #52, #58, #62
// ============================================================================

inline constexpr uint32_t kAcoRequiredWaveSize       = 32u;
inline constexpr uint32_t kAcoMaxVgprsPerSimd        = 1024u; // 128 KB / SIMD on gfx1102
inline constexpr uint32_t kAcoMaxLdsBytesPerWg       = 65536u;
inline constexpr double   kStartupSelftestMaxMs      = 5.0;
inline constexpr uint32_t kCoopmatSelftestExactLanes = 256u;  // 256/256 exact on Tests 1-2
inline constexpr uint32_t kE2m1SelftestNvfp4Pairs    = 4096u; // 16 e2m1 x 256 e4m3fn
inline constexpr uint32_t kE2m1SelftestFp8Pairs      = 256u;

enum Q4IsaFailFlags : uint32_t {
    ISA_FAIL_NONE                = 0u,
    ISA_FAIL_WAVE_SIZE           = 1u << 0,
    ISA_FAIL_VGPR_LIMIT          = 1u << 1,
    ISA_FAIL_SGPR_LIMIT          = 1u << 2,
    ISA_FAIL_LDS_LIMIT           = 1u << 3,
    ISA_FAIL_VGPR_SPILL          = 1u << 4,
    ISA_FAIL_SGPR_SPILL          = 1u << 5,
    ISA_FAIL_SCRATCH_NONZERO     = 1u << 6,
    ISA_FAIL_SHADER_CYCLES       = 1u << 7, // DEAD_ENDS #58: HW_REG_SHADER_CYCLES banned
    ISA_FAIL_MIN_WAVES           = 1u << 8,
    ISA_FAIL_GLOBAL_ATOMIC       = 1u << 9,
    ISA_FAIL_DS_LOAD_U16         = 1u << 10,
    ISA_FAIL_MISSING_REQUIRED_OP = 1u << 11,
};

struct Q4IsaAuditThresholds {
    uint32_t max_vgprs             = 128u;
    uint32_t max_sgprs             = 106u;
    uint32_t max_lds_bytes         = kAcoMaxLdsBytesPerWg;
    uint32_t min_waves_per_simd    = 0u;
    uint32_t max_spilled_vgprs     = 0u; // Hard 0
    uint32_t max_spilled_sgprs     = 0u; // Hard 0
    uint32_t max_scratch_bytes     = 0u; // Hard 0
    uint32_t min_wmma              = 0u;
    uint32_t min_pk_fma_f16        = 0u;
    uint32_t min_fma_f32           = 0u;
    uint32_t min_load_b128         = 0u;
    uint32_t min_store_b128        = 0u;
    bool     require_wave32        = true;
    bool     forbid_shader_cycles  = true; // Hard true (DEAD_ENDS #58)
    bool     forbid_global_atomic  = false;
    bool     forbid_ds_load_u16    = false;
};

struct Q4IsaAuditReport {
    char     pipeline_name[64];
    uint32_t subgroup_size;
    uint32_t vgprs_used;
    uint32_t sgprs_used;
    uint32_t spilled_vgprs;
    uint32_t spilled_sgprs;
    uint32_t scratch_bytes;
    uint32_t lds_bytes;
    uint32_t waves_per_simd;
    uint32_t code_bytes;
    uint32_t hw_reg_shader_cycles_count;
    uint32_t wmma_count;
    uint32_t pk_fma_f16_count;
    uint32_t fma_f32_count;
    uint32_t load_b128_count;
    uint32_t store_b128_count;
    uint32_t global_atomic_count;
    uint32_t ds_load_u16_count;
    uint32_t fail_flags; // Q4IsaFailFlags bitmask
    uint32_t passed;     // 1 = PASS, 0 = FAIL
};

struct Q4StartupSelftestReport {
    double   elapsed_ms;
    uint32_t coopmat_test1_exact; // 256/256
    uint32_t coopmat_test2_exact; // 256/256
    uint32_t e2m1_nvfp4_checked;  // 4,096
    uint32_t e2m1_fp8_checked;    // 256
    uint32_t e2m1_nan_inf_count;  // 0
    uint32_t fault_inject_aborted;// 1 = negative fault-injection properly caught
    uint32_t isa_pipelines_audited;
    uint32_t isa_all_passed;      // 1 = PASS
    Q4Status status;              // Q4Status::OK if all gates passed
};

constexpr uint32_t evaluate_isa_audit(const Q4IsaAuditReport& r,
                                      const Q4IsaAuditThresholds& t) noexcept {
    uint32_t flags = ISA_FAIL_NONE;
    if (t.require_wave32 && r.subgroup_size != kAcoRequiredWaveSize) {
        flags |= ISA_FAIL_WAVE_SIZE;
    }
    if (r.vgprs_used > t.max_vgprs) {
        flags |= ISA_FAIL_VGPR_LIMIT;
    }
    if (r.sgprs_used > t.max_sgprs) {
        flags |= ISA_FAIL_SGPR_LIMIT;
    }
    if (r.lds_bytes > t.max_lds_bytes) {
        flags |= ISA_FAIL_LDS_LIMIT;
    }
    if (r.spilled_vgprs > t.max_spilled_vgprs) {
        flags |= ISA_FAIL_VGPR_SPILL;
    }
    if (r.spilled_sgprs > t.max_spilled_sgprs) {
        flags |= ISA_FAIL_SGPR_SPILL;
    }
    if (r.scratch_bytes > t.max_scratch_bytes) {
        flags |= ISA_FAIL_SCRATCH_NONZERO;
    }
    if (t.forbid_shader_cycles && r.hw_reg_shader_cycles_count > 0u) {
        flags |= ISA_FAIL_SHADER_CYCLES;
    }
    if (t.min_waves_per_simd > 0u && r.waves_per_simd < t.min_waves_per_simd) {
        flags |= ISA_FAIL_MIN_WAVES;
    }
    if (t.forbid_global_atomic && r.global_atomic_count > 0u) {
        flags |= ISA_FAIL_GLOBAL_ATOMIC;
    }
    if (t.forbid_ds_load_u16 && r.ds_load_u16_count > 0u) {
        flags |= ISA_FAIL_DS_LOAD_U16;
    }
    if (r.wmma_count < t.min_wmma ||
        r.pk_fma_f16_count < t.min_pk_fma_f16 ||
        r.fma_f32_count < t.min_fma_f32 ||
        r.load_b128_count < t.min_load_b128 ||
        r.store_b128_count < t.min_store_b128) {
        flags |= ISA_FAIL_MISSING_REQUIRED_OP;
    }
    return flags;
}

} // namespace qwen4
