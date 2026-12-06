#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/error.h"
#include "qwen4/isa_audit_abi.h"

namespace qwen4 {

// ============================================================================
// Unconditional <= 5.0 ms Startup ACO Self-Test & M_REBAR Wakeup Self-Test
// Anchored to IMPLEMENTATION_PLAN_QWEN4.md v1.2 §4.1 & §4.2
// ============================================================================

struct StartupSelftestVkHandles {
    VkPhysicalDevice phys          = VK_NULL_HANDLE;
    VkDevice         device        = VK_NULL_HANDLE;
    VkQueue          compute_queue = VK_NULL_HANDLE;
    uint32_t         compute_qfam  = 0u;
    std::string      spv_dir;      // Defaults to QWEN4_SHADER_DIR if empty
};

// Unconditional <= 5.0 ms gate invoked by VkContext::init().
// Runs:
//   1) Live ACO ISA audit on coopmat_lanemap_selftest & e2m1_numeric_selftest
//   2) coopmat_lanemap_selftest (256/256 exact on Tests 1-2)
//   3) e2m1_numeric_selftest (4,096 NVFP4 + 256 FP8 pairs under DenormPreserve 16, 0 NaN/INF)
//   4) Negative fault-injected abort verification on both shaders
Q4Status run_startup_selftest(const StartupSelftestVkHandles& vk,
                              Q4StartupSelftestReport* out_report = nullptr,
                              std::vector<Q4IsaAuditReport>* out_isa_reports = nullptr);

struct RebarWakeupSelftestReport {
    uint32_t         trials              = 0u;
    double           p50_us              = 0.0;
    double           p99_us              = 0.0;
    double           max_us              = 0.0;
    uint32_t         stale_l2_hangs      = 0u; // trials > 100 us or failed wakeup
    bool             watchdog_tripped    = false;
    double           watchdog_elapsed_ms = 0.0;
    Q4IsaAuditReport isa_report{};
    Q4Status         status              = Q4Status::OK;
};

// Runs live M_REBAR GPU->CPU->GPU wakeup latency trials (< 2 us target, 0 stale-L2 hangs)
// plus bounded clockRealtimeEXT() watchdog trip verification using rebar_wakeup_selftest.comp.
Q4Status run_rebar_wakeup_selftest(const StartupSelftestVkHandles& vk,
                                   uint64_t rebar_bda,
                                   void* rebar_mapped,
                                   uint32_t trials,
                                   RebarWakeupSelftestReport* out_report);

} // namespace qwen4
