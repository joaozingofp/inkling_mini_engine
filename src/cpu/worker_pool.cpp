#include "worker_pool.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <fstream>
#include <string>

namespace qwen4::cpu {

WorkerPool::~WorkerPool() {
    shutdown();
}

std::vector<int> WorkerPool::discover_physical_cores() {
    std::vector<int> cores;
    for (int cpu = 0; cpu < 128; ++cpu) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                        "/topology/thread_siblings_list");
        if (!f.is_open()) {
            continue;
        }
        std::string line;
        if (!std::getline(f, line) || line.empty()) {
            continue;
        }
        int primary = 0;
        try {
            primary = std::stoi(line);
        } catch (...) {
            continue;
        }
        if (primary == cpu) {
            cores.push_back(cpu);
        }
    }
    if (cores.size() < 6u) {
        cores = {0, 1, 2, 3, 4, 5};
    }
    return cores;
}

bool WorkerPool::pin_current_thread_to_core(int core_id) noexcept {
    if (core_id < 0 || core_id >= CPU_SETSIZE) {
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        return false;
    }
    cpu_set_t check;
    CPU_ZERO(&check);
    if (sched_getaffinity(0, sizeof(check), &check) != 0) {
        return false;
    }
    return CPU_ISSET(core_id, &check) && (CPU_COUNT(&check) == 1);
}

uint32_t WorkerPool::read_mxcsr() noexcept {
    return _mm_getcsr();
}

bool WorkerPool::verify_daz_ftz_disabled() noexcept {
    // Bit 6 = DAZ (0x0040), Bit 15 = FTZ (0x8000)
    const uint32_t mxcsr = read_mxcsr();
    return (mxcsr & 0x8040u) == 0u;
}

bool WorkerPool::init(uint32_t num_workers, bool pin_coordinator_core0) {
    if (initialized_) {
        return true;
    }
    if (num_workers == 0u) {
        return false;
    }

    const std::vector<int> phys_cores = discover_physical_cores();
    coord_core_ = phys_cores[0];
    if (pin_coordinator_core0) {
        (void)pin_current_thread_to_core(coord_core_);
    }

    num_workers_ = num_workers;
    worker_cores_.clear();
    worker_cores_.reserve(num_workers_);
    for (uint32_t i = 0; i < num_workers_; ++i) {
        const size_t idx = (i + 1u < phys_cores.size()) ? (i + 1u) : ((i + 1u) % phys_cores.size());
        worker_cores_.push_back(phys_cores[idx]);
    }

    state_.phase1_fn      = nullptr;
    state_.phase2_fn      = nullptr;
    state_.ctx            = nullptr;
    state_.num_workers    = static_cast<int>(num_workers_);
    state_.active_workers = static_cast<int>(num_workers_);
    state_.epoch.store(0, std::memory_order_relaxed);
    state_.done_phase1.store(0, std::memory_order_relaxed);
    state_.done_phase2.store(0, std::memory_order_relaxed);
    state_.quit.store(false, std::memory_order_relaxed);
    pin_ok_count_.store(0, std::memory_order_relaxed);

    threads_.reserve(num_workers_);
    for (uint32_t i = 0; i < num_workers_; ++i) {
        threads_.emplace_back(&WorkerPool::worker_loop, this, static_cast<int>(i), worker_cores_[i]);
    }

    initialized_ = true;
    return true;
}

void WorkerPool::shutdown() noexcept {
    if (!initialized_) {
        return;
    }
    state_.quit.store(true, std::memory_order_release);
    state_.epoch.fetch_add(1, std::memory_order_release);
    for (auto& t : threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    threads_.clear();
    worker_cores_.clear();
    num_workers_ = 0;
    initialized_ = false;
}

void WorkerPool::worker_loop(int tid, int phys_core) noexcept {
    if (pin_current_thread_to_core(phys_core)) {
        pin_ok_count_.fetch_add(1, std::memory_order_release);
    }

    uint64_t seen = 0;

    while (true) {
        while (state_.epoch.load(std::memory_order_acquire) == seen) {
            if (state_.quit.load(std::memory_order_relaxed)) {
                return;
            }
            _mm_pause();
        }
        seen = state_.epoch.load(std::memory_order_relaxed);
        if (state_.quit.load(std::memory_order_relaxed)) {
            return;
        }

        TaskFn p1     = state_.phase1_fn;
        TaskFn p2     = state_.phase2_fn;
        void* ctx     = state_.ctx;
        const int n   = state_.active_workers;

        if (p1 != nullptr) {
            p1(tid, n, ctx);
        }

        if (p2 != nullptr) {
            state_.done_phase1.fetch_add(1, std::memory_order_release);
            while (state_.done_phase1.load(std::memory_order_acquire) < n) {
                _mm_pause();
            }
            p2(tid, n, ctx);
        }

        state_.done_phase2.fetch_add(1, std::memory_order_release);
    }
}

void WorkerPool::run_parallel(TaskFn fn, void* ctx, bool caller_participates) noexcept {
    run_two_phase(fn, nullptr, ctx, caller_participates);
}

void WorkerPool::run_two_phase(TaskFn phase1, TaskFn phase2, void* ctx, bool caller_participates) noexcept {
    if (!initialized_) {
        if (phase1 != nullptr) {
            phase1(0, 1, ctx);
        }
        if (phase2 != nullptr) {
            phase2(0, 1, ctx);
        }
        return;
    }

    const int n_threads = state_.num_workers;
    const int active_n  = caller_participates ? (n_threads + 1) : n_threads;

    state_.phase1_fn      = phase1;
    state_.phase2_fn      = phase2;
    state_.ctx            = ctx;
    state_.active_workers = active_n;
    state_.done_phase1.store(0, std::memory_order_relaxed);
    state_.done_phase2.store(0, std::memory_order_relaxed);
    state_.epoch.fetch_add(1, std::memory_order_release);

    if (caller_participates) {
        const int caller_tid = n_threads;
        if (phase1 != nullptr) {
            phase1(caller_tid, active_n, ctx);
        }
        if (phase2 != nullptr) {
            state_.done_phase1.fetch_add(1, std::memory_order_release);
            while (state_.done_phase1.load(std::memory_order_acquire) < active_n) {
                _mm_pause();
            }
            phase2(caller_tid, active_n, ctx);
        }
    }

    while (state_.done_phase2.load(std::memory_order_acquire) < n_threads) {
        _mm_pause();
    }
}

} // namespace qwen4::cpu
