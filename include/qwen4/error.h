#pragma once

#include <cstdint>

#include "qwen4/hybrid_quant_guard.h"

namespace qwen4 {

// ============================================================================
// Unified Milestone 1B+ Runtime, Vulkan, I/O & Self-Test Error Codes
// Preserves Q4Error (hybrid_quant_guard.h, codes 0..8) as the canonical
// HQ-1..HQ-5 error enum and extends with Q4Status for runtime/IO/GPU paths.
// ============================================================================

enum class Q4Status : uint32_t {
    OK                           = 0u,

    // 1..8 mirror Q4Error (hybrid_quant_guard.h) 1:1
    INVALID_FORMAT_ID            = 1u,
    INVALID_PROMO_FORMAT         = 2u, // HQ-2: Q3_SYM_E4M3 -> VRAM hard-forbidden
    BOUNDARY_FORMAT_VIOLATION    = 3u, // HQ-1/HQ-3: L0/L1/L38/L39 not sealed NVFP4_4_5BPW
    BOUNDARY_RESIDENCY_VIOLATION = 4u, // HQ-3: boundary layer not LOC_VRAM_SLOT
    SILENT_REQUANT_FORBIDDEN     = 5u, // HQ-5: silent re-quantization mismatch
    KLD_INDIST_EXCEEDED          = 6u, // HQ-4: in-dist KLD > 0.055
    KLD_OOD_EXCEEDED             = 7u, // HQ-4: OOD KLD > 0.072
    INVALID_Q3_CODEBOOK          = 8u, // DEAD_ENDS #66

    // General / Preflight (100..199)
    INVALID_ARGUMENT             = 100u,
    OUT_OF_MEMORY                = 101u,
    BTRFS_COW_FORBIDDEN          = 102u, // FS_NOCOW_FL missing on Btrfs target
    SYSFS_PROBE_FAILED           = 103u,
    MEMLOCK_LIMIT_EXCEEDED       = 104u,
    UNSUPPORTED_PROFILE          = 105u,
    ALIGNMENT_VIOLATION          = 106u,
    CAPACITY_EXCEEDED            = 107u,

    // Vulkan / GPU / ACO ISA / Self-Test (200..299)
    VK_INIT_FAILED               = 200u,
    VK_EXTENSION_MISSING         = 201u,
    VK_DENORM_PRESERVE_MISSING   = 202u, // shaderDenormPreserveFloat16 != VK_TRUE
    VK_MEMTYPE_NOT_FOUND         = 203u,
    VK_AMD_UC_FORBIDDEN          = 204u, // DEAD_ENDS #59: AMD_UC on GTT_STAGING
    VK_GTT_BUDGET_EXCEEDED       = 205u, // DEAD_ENDS #19: Vulkan GTT > 2.0%
    VK_VRAM_BUDGET_EXCEEDED      = 206u,
    VK_COMMAND_FAILED            = 207u,
    VK_SHADER_LOAD_FAILED        = 208u,
    VK_PIPELINE_CREATE_FAILED    = 209u,
    ISA_AUDIT_FAILED             = 210u, // Spills > 0, Scratch > 0, or HW_REG_SHADER_CYCLES > 0
    STARTUP_SELFTEST_FAILED      = 211u, // coopmat or e2m1 numeric selftest failure
    STARTUP_SELFTEST_TIMEOUT     = 212u, // > 5.0 ms gate
    REBAR_WATCHDOG_TIMEOUT       = 213u, // GPU ReBAR poll watchdog tripped

    // Storage / io_uring / Format Validation (300..399)
    IO_OPEN_FAILED               = 300u,
    IO_READ_FAILED               = 301u,
    IO_WRITE_FAILED              = 302u,
    IO_CRC_MISMATCH              = 303u,
    IO_MAGIC_MISMATCH            = 304u,
    IO_VERSION_MISMATCH          = 305u,
    IO_URING_INIT_FAILED         = 306u,
    IO_URING_REGISTER_FAILED     = 307u,
    IO_URING_SUBMIT_FAILED       = 308u,
    IO_ENOSPC_OR_TRUNCATED       = 309u,
};

static_assert(static_cast<uint32_t>(Q4Status::OK) == static_cast<uint32_t>(Q4Error::OK));
static_assert(static_cast<uint32_t>(Q4Status::INVALID_PROMO_FORMAT) ==
              static_cast<uint32_t>(Q4Error::INVALID_PROMO_FORMAT));
static_assert(static_cast<uint32_t>(Q4Status::INVALID_Q3_CODEBOOK) ==
              static_cast<uint32_t>(Q4Error::INVALID_Q3_CODEBOOK));

constexpr Q4Status to_q4_status(Q4Error err) noexcept {
    return static_cast<Q4Status>(static_cast<uint32_t>(err));
}

constexpr bool is_ok(Q4Error err) noexcept {
    return err == Q4Error::OK;
}

constexpr bool is_ok(Q4Status st) noexcept {
    return st == Q4Status::OK;
}

constexpr const char* q4_error_name(Q4Error err) noexcept {
    switch (err) {
        case Q4Error::OK:                           return "OK";
        case Q4Error::INVALID_FORMAT_ID:            return "INVALID_FORMAT_ID";
        case Q4Error::INVALID_PROMO_FORMAT:         return "INVALID_PROMO_FORMAT";
        case Q4Error::BOUNDARY_FORMAT_VIOLATION:    return "BOUNDARY_FORMAT_VIOLATION";
        case Q4Error::BOUNDARY_RESIDENCY_VIOLATION: return "BOUNDARY_RESIDENCY_VIOLATION";
        case Q4Error::SILENT_REQUANT_FORBIDDEN:     return "SILENT_REQUANT_FORBIDDEN";
        case Q4Error::KLD_INDIST_EXCEEDED:          return "KLD_INDIST_EXCEEDED";
        case Q4Error::KLD_OOD_EXCEEDED:             return "KLD_OOD_EXCEEDED";
        case Q4Error::INVALID_Q3_CODEBOOK:          return "INVALID_Q3_CODEBOOK";
    }
    return "UNKNOWN_Q4_ERROR";
}

constexpr const char* q4_status_name(Q4Status st) noexcept {
    switch (st) {
        case Q4Status::OK:                           return "OK";
        case Q4Status::INVALID_FORMAT_ID:            return "INVALID_FORMAT_ID";
        case Q4Status::INVALID_PROMO_FORMAT:         return "INVALID_PROMO_FORMAT";
        case Q4Status::BOUNDARY_FORMAT_VIOLATION:    return "BOUNDARY_FORMAT_VIOLATION";
        case Q4Status::BOUNDARY_RESIDENCY_VIOLATION: return "BOUNDARY_RESIDENCY_VIOLATION";
        case Q4Status::SILENT_REQUANT_FORBIDDEN:     return "SILENT_REQUANT_FORBIDDEN";
        case Q4Status::KLD_INDIST_EXCEEDED:          return "KLD_INDIST_EXCEEDED";
        case Q4Status::KLD_OOD_EXCEEDED:             return "KLD_OOD_EXCEEDED";
        case Q4Status::INVALID_Q3_CODEBOOK:          return "INVALID_Q3_CODEBOOK";
        case Q4Status::INVALID_ARGUMENT:             return "INVALID_ARGUMENT";
        case Q4Status::OUT_OF_MEMORY:                return "OUT_OF_MEMORY";
        case Q4Status::BTRFS_COW_FORBIDDEN:          return "BTRFS_COW_FORBIDDEN";
        case Q4Status::SYSFS_PROBE_FAILED:           return "SYSFS_PROBE_FAILED";
        case Q4Status::MEMLOCK_LIMIT_EXCEEDED:       return "MEMLOCK_LIMIT_EXCEEDED";
        case Q4Status::UNSUPPORTED_PROFILE:          return "UNSUPPORTED_PROFILE";
        case Q4Status::ALIGNMENT_VIOLATION:          return "ALIGNMENT_VIOLATION";
        case Q4Status::CAPACITY_EXCEEDED:            return "CAPACITY_EXCEEDED";
        case Q4Status::VK_INIT_FAILED:               return "VK_INIT_FAILED";
        case Q4Status::VK_EXTENSION_MISSING:         return "VK_EXTENSION_MISSING";
        case Q4Status::VK_DENORM_PRESERVE_MISSING:   return "VK_DENORM_PRESERVE_MISSING";
        case Q4Status::VK_MEMTYPE_NOT_FOUND:         return "VK_MEMTYPE_NOT_FOUND";
        case Q4Status::VK_AMD_UC_FORBIDDEN:          return "VK_AMD_UC_FORBIDDEN";
        case Q4Status::VK_GTT_BUDGET_EXCEEDED:       return "VK_GTT_BUDGET_EXCEEDED";
        case Q4Status::VK_VRAM_BUDGET_EXCEEDED:      return "VK_VRAM_BUDGET_EXCEEDED";
        case Q4Status::VK_COMMAND_FAILED:            return "VK_COMMAND_FAILED";
        case Q4Status::VK_SHADER_LOAD_FAILED:        return "VK_SHADER_LOAD_FAILED";
        case Q4Status::VK_PIPELINE_CREATE_FAILED:    return "VK_PIPELINE_CREATE_FAILED";
        case Q4Status::ISA_AUDIT_FAILED:             return "ISA_AUDIT_FAILED";
        case Q4Status::STARTUP_SELFTEST_FAILED:      return "STARTUP_SELFTEST_FAILED";
        case Q4Status::STARTUP_SELFTEST_TIMEOUT:     return "STARTUP_SELFTEST_TIMEOUT";
        case Q4Status::REBAR_WATCHDOG_TIMEOUT:       return "REBAR_WATCHDOG_TIMEOUT";
        case Q4Status::IO_OPEN_FAILED:               return "IO_OPEN_FAILED";
        case Q4Status::IO_READ_FAILED:               return "IO_READ_FAILED";
        case Q4Status::IO_WRITE_FAILED:              return "IO_WRITE_FAILED";
        case Q4Status::IO_CRC_MISMATCH:              return "IO_CRC_MISMATCH";
        case Q4Status::IO_MAGIC_MISMATCH:            return "IO_MAGIC_MISMATCH";
        case Q4Status::IO_VERSION_MISMATCH:          return "IO_VERSION_MISMATCH";
        case Q4Status::IO_URING_INIT_FAILED:         return "IO_URING_INIT_FAILED";
        case Q4Status::IO_URING_REGISTER_FAILED:     return "IO_URING_REGISTER_FAILED";
        case Q4Status::IO_URING_SUBMIT_FAILED:       return "IO_URING_SUBMIT_FAILED";
        case Q4Status::IO_ENOSPC_OR_TRUNCATED:       return "IO_ENOSPC_OR_TRUNCATED";
    }
    return "UNKNOWN_Q4_STATUS";
}

} // namespace qwen4
