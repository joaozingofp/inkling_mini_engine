#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace qwen4::cpu {

// 5-core No-SMT worker pool pinned to physical Cores 1..5 (Core 0 = coordinator).
// Enforces DEAD_ENDS.md #29 (5 physical cores, zero SMT contention).
class WorkerPool {
public:
    static constexpr uint32_t kDefaultWorkers = 5u;

    using TaskFn = void (*)(int tid, int num_workers, void* ctx);

    WorkerPool() noexcept = default;
    ~WorkerPool();

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    // Discovers physical cores via /sys/devices/system/cpu/cpu*/topology/thread_siblings_list,
    // pins coordinator to physical core 0 (if requested), and spawns `num_workers` pinned threads.
    bool init(uint32_t num_workers = kDefaultWorkers, bool pin_coordinator_core0 = true);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    uint32_t num_workers() const noexcept { return num_workers_; }
    int coordinator_core() const noexcept { return coord_core_; }
    const std::vector<int>& worker_cores() const noexcept { return worker_cores_; }
    bool all_pinned_verified() const noexcept {
        return initialized_ && pin_ok_count_.load(std::memory_order_acquire) == static_cast<int>(num_workers_);
    }

    // Dispatches a single-phase parallel job across all workers and spins until complete.
    // When caller_participates == true, the calling thread (pinned to Core 0) participates
    // as worker `num_workers_` (6 physical cores total, strictly No-SMT).
    void run_parallel(TaskFn fn, void* ctx, bool caller_participates = false) noexcept;

    // Dispatches a two-phase parallel job with an internal worker barrier between phase1 and phase2.
    // When caller_participates == true, the calling thread (pinned to Core 0) participates
    // as worker `num_workers_` (6 physical cores total, strictly No-SMT).
    void run_two_phase(TaskFn phase1, TaskFn phase2, void* ctx, bool caller_participates = false) noexcept;

    // Topology & affinity utilities.
    static std::vector<int> discover_physical_cores();
    static bool pin_current_thread_to_core(int core_id) noexcept;

    // MXCSR verification (DAZ=0, FTZ=0 per §0.4 & DEAD_ENDS #28).
    static uint32_t read_mxcsr() noexcept;
    static bool verify_daz_ftz_disabled() noexcept;

private:
    struct alignas(64) SharedState {
        TaskFn phase1_fn = nullptr;
        TaskFn phase2_fn = nullptr;
        void*  ctx       = nullptr;
        int    num_workers    = 0;
        int    active_workers = 0;
        alignas(64) std::atomic<uint64_t> epoch{0};
        alignas(64) std::atomic<int>      done_phase1{0};
        alignas(64) std::atomic<int>      done_phase2{0};
        alignas(64) std::atomic<bool>     quit{false};
    };

    void worker_loop(int tid, int phys_core) noexcept;

    bool initialized_ = false;
    uint32_t num_workers_ = 0;
    int coord_core_ = 0;
    std::vector<int> worker_cores_;
    std::vector<std::thread> threads_;
    std::atomic<int> pin_ok_count_{0};
    SharedState state_{};
};

} // namespace qwen4::cpu
