# Battle #3 — Round 1 Systems, Memory & I/O Position (`@systems-io-eng`)

## Executive Verdict: Pure `O_DIRECT` + `io_uring` (`MAP_HUGETLB`) + Dual-Threshold `M_break` (`7` NVFP4 / `11` MXFP8) + 35% Static / 65% Cost-Weighted Dynamic ERT Wins Across Desktop & Headless

Building directly on Battle #1's locked Path A dual-slab weights (`4.273 MiB` NVFP4 L0–19 + `7.832 MiB` MXFP8 L20–23; `14.60 GiB` total; `6.41 GiB` for all 12 looped core layers 6–17 `[DEAD_ENDS.md #11]`, `[battle-01/verdict-card.yaml]`) and Battle #2's Hardened Path A Mesa RADV Vulkan indirect runtime (CPU-only `6.0–9.8 GiB` RAM pool outside 8 GiB TTM GTT + `128 MiB` Vulkan staging ring + `68 MiB` submit-boundary VRAM `promo_staging` ring + `9.2 KB` FP32 ReBAR partials `[DEAD_ENDS.md #19, #21, #25]`, `[battle-02/verdict-card.yaml]`):

1. **Backing Store & RAM Pool (`[GUIDE §7]`):** **Pure `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED`, `DEFER_TASKRUN`, `SQPOLL=off`) into CPU-only `MAP_HUGETLB` 2 MB huge-pages** beats both OS-assisted `mmap`/`mlock`/`madvise` (HotPin) and Hybrid (`mmap` prefill + `O_DIRECT` decode) on every metric. `mmap` triggers synchronous blocking page faults (`0.9–2.0 ms`), `mmap_lock` stalls on dynamic `mlock()`, and `5.65 GiB` Linux page-cache inflation that pushes a 16 GB KDE Plasma 6 Wayland desktop into swap. Mixing `mmap` prefill with `O_DIRECT` decode violates Linux `filemap_write_and_wait_range()` coherency and still floods `Cached:` right before decode begins.
2. **Cold-Expert Break-Even (`M_break`, `[GUIDE §2.7, §3 Idea 6]`):** Accounting for 5600X 6C/12T core pinning (Core 0 = KWin/OS + I/O/ReBAR/Vulkan coordinator; **Cores 1–5 = 5-core AVX2 pool saturating `~34 GB/s` DDR4** and `~250–280 GFLOPs/s` effective FP32) vs. `128 MiB` Staging-Ring PCIe 4.0 x8 H2D (`~12.0 GB/s` + `20 µs` sync, compute-copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA empirically locked `[DEAD_ENDS.md #8]`):
   - **NVFP4 (`4.273 MiB`):** **`M_break = 7` tokens/expert** (`M = 1` CPU `145 µs` vs. GPU H2D `435 µs` → **3.0× faster on 5600X AVX2**; `M = 2–3` prompt-lookup `160–200 µs` vs. `435 µs`).
   - **MXFP8 (`7.832 MiB`):** **`M_break = 11` tokens/expert** (`M = 1` CPU `255 µs` vs. GPU H2D `765 µs` → **3.0× faster on 5600X AVX2**).
   - Decode (`M = 1`), ERT-gated prompt-lookup (`M = 2–3`), and rare `< M_break` cold tails run strictly on **5600X AVX2 + `9.2 KB` FP32 ReBAR partials** (`[DEAD_ENDS.md #3, #25]`); `M_chunk = 8,192` prefill (`~512` tok/expert avg `[DEAD_ENDS.md #14]`) streams exclusively through the `128 MiB` staging ring to the GPU.
3. **Eviction, Pinning & Prefetch (`[GUIDE §3 Idea 5, §7, §8 Lever 4]`):** Lock **35%–39% of VRAM** to `imatrix`-seeded `PINNED_STATIC` core experts (L6–17), manage the remaining **60%–65%** via **3× loop-weighted, cost-normalized (`÷1.83` for MXFP8) EWMA heat + 2-hit TinyLFU admission hysteresis** (committed strictly via the `68 MiB` submit-boundary `promo_staging` ring `[DEAD_ENDS.md #21]`), lock all 12 core layers (`6.41 GiB`) inside Desktop's `6.95 GiB` combined NVFP4 pool (`2.95 VRAM + 4.00 RAM`) across Passes 0→2 to guarantee **0× 3-pass NVMe re-reads**, hard-suppress prefetch on high-churn **Layer 18** and single-pass **Layers 20–23**, and alias `102.6 MiB` (`24` dynamic VRAM slots) for zero-allocation prefill workspace reclaim (`[GUIDE §3 Idea 5]`).

### Invariant Evaluation Scorecard Projection (`[GROUND_TRUTH.md §3]`, `[GUIDE §9.5]`)
| Metric | Target | Pure `O_DIRECT`/`io_uring` + Dual `M_break` + Hybrid Static/Dynamic ERT | `mmap`/`mlock` or Hybrid `mmap`+`O_DIRECT` |
| :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util ($B=1$ Decode)** | `75%–85%+` (`216–245 GB/s`) | **`78%–85%`** on VRAM hits; zero VRAM slot thrash from 1-hit cold misses (`145–255 µs` CPU fallback hides behind `S_VRAM` hits) | Eroded by synchronous page-fault stalls (`0.9–2.0 ms`) and `kswapd0` desktop contention |
| **2. Dispatch & Launch Efficiency** | `<1,500–2,000` nodes/tok, `<10%` idle | **`396` dispatches/tok** (298 @ 2-pass `[battle-02/verdict-card.yaml]`); **`0` NVMe misses** headless; **92%–97%+** VRAM+RAM hit rate desktop; **`<5.2%–7.5%`** idle gap | Unpredictable `2–15 ms` page-fault bubbles blow `<10%` idle-gap ceiling on desktop 264k |
| **3. Quality Guardrail (PPL / KL vs. Native)** | `0.000` base KL (`[battle-01/verdict-card.yaml]`) | **`0.000` KL** (`9.2 KB` FP32 AVX2 ReBAR partials `[DEAD_ENDS.md #25]` + zero eviction race `[DEAD_ENDS.md #21]`) | Identical math if uncorrupted, higher OOM/swap failure rate |

---

## 1. Exact 8 GB VRAM + 16 GB RAM Budget Table

All figures enforce Battle #1's exact 4 KiB-aligned dual-slab sizes (`4.2734 MiB` NVFP4 = `1,094 × 4 KiB`; `7.8320 MiB` MXFP8 = `2,005 × 4 KiB`; 12 core layers = `6.41 GiB`; total 3,072 experts = `14.60 GiB` `[DEAD_ENDS.md #11]`) and Battle #2's CPU-only `MAP_HUGETLB` pool + `128 MiB` Vulkan GTT staging ring (`<1.6%` of Linux's `8.0 GiB` TTM GTT cap `[DEAD_ENDS.md #19]`).

### 1A. 8.00 GiB RX 7600 VRAM Budget (Showing Static Pinning, Dynamic Pool, `promo_staging` & Prefill Alias)

| VRAM Allocation Component | Headless TTY 8k (Asym K8/V4) | **Headless TTY 264k (TQ 3b)** | **Wayland Desktop 264k (TQ 3b)** |
| :--- | :---: | :---: | :---: |
| **OS / Wayland KWin (`VK_EXT_memory_budget`) / `amdgpu` FW & PT** (`[GUIDE §2.6, §3 Idea 8]`) | 0.35 GiB | 0.35 GiB | **2.20 GiB** |
| **Non-Expert `PINNED_STATIC`** (LM head Q8 `0.62` + Attn `0.28` + FP16 routers/rank-64 gates `0.19`) | 1.09 GiB | 1.09 GiB | 1.09 GiB |
| **Local Sliding-Window KV (40 visits FP16) + Global KV (8 visits)** (`[GROUND_TRUTH.md §2]`, `[DEAD_ENDS.md #12]`) | 0.26 GiB (`0.16+0.10`) | **1.61 GiB** (`0.16+1.45`) | **1.61 GiB** (`0.16+1.45`) |
| **Decode Activations, Pre-Recorded Indirect PM4 IBs & `2 MiB` ReBAR WC Mailbox** (`[battle-02/verdict-card.yaml]`) | 0.15 GiB | 0.15 GiB | 0.15 GiB |
| **VRAM Expert Pool — `PINNED_STATIC` Core Floor (`imatrix` L6–17 `[GUIDE §7 Rule 3]`)** | 2.14 GiB (`512` slots) | **1.87 GiB (`448` slots)** | **1.07 GiB (`256` slots)** |
| **VRAM Expert Pool — Dynamic Heat/LRU Slots** *(top `24` slots = `0.10 GiB` aliased to prefill workspace `[GUIDE §3 Idea 5]`)* | 3.94 GiB (`945` slots) | **2.86 GiB (`686` slots)** | **1.81 GiB (`434` slots)** |
| **VRAM Expert Pool — Submit-Boundary `promo_staging` Double-Buffer** (`[DEAD_ENDS.md #21]`) | 0.07 GiB (`16` slots) | **0.07 GiB (`16` slots)** | **0.07 GiB (`16` slots)** |
| **Total VRAM (Hard Ceiling, 2 MB Huge-Page `VkDeviceMemory` Slabs)** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** |
| **Total Resident VRAM Expert Slots (Decode / Prefill Active)** | **1,473 / 1,449** | **1,150 / 1,126** | **706 / 682** |

### 1B. 16.00 GiB DDR4 System RAM Budget (Pure `O_DIRECT` + `io_uring` `MAP_HUGETLB`, Zero Page-Cache Bloat)

| System RAM Component | **Headless TTY 264k (100% Zero-NVMe)** | **Wayland Desktop 264k (`6.00 GiB` Hard Cap)** | Rejected `mmap`+`mlock` / Hybrid Desktop 264k |
| :--- | :---: | :---: | :---: |
| **CachyOS Kernel + systemd + TTY / KDE Plasma 6 Wayland + Desktop Apps** | 0.80 GiB | 3.20 GiB | 3.20 GiB |
| **Token Embedding Table** (pinned DDR4, CPU single-row lookup → ReBAR) | 0.70 GiB | 0.70 GiB | 0.70 GiB |
| **CPU-Only `MAP_HUGETLB` Dual-Slab RAM Expert Pool** (`IORING_REGISTER_BUFFERS` in `1 GiB` chunks; **NOT** imported to Vulkan GTT `[DEAD_ENDS.md #19]`) | **9.80 GiB** (`5.88 GiB` = `1,410` NVFP4 + `3.92 GiB` = `512` MXFP8) | **6.00 GiB** (`4.00 GiB` = `958` NVFP4 [incl. `32`-slot `0.13 GiB` prefetch ring] + `2.00 GiB` = `261` MXFP8) | `6.00 GiB` `mlock` + **`1.5–5.65 GiB` uncontrolled kernel page-cache spike** during prefill/misses |
| **Vulkan GTT Staging Ring** (`128 MiB` double-buffered H2D `[DEAD_ENDS.md #19]`, `<1.6%` of 8 GiB TTM GTT) | 0.13 GiB | 0.13 GiB | 0.13 GiB |
| **Engine Runtime, RADV Cache, `24 KiB` L1d ERT, `48 KiB` Disk Table, `io_uring` SQ/CQ, AVX2 Scratch** | 0.39 GiB | 0.39 GiB | 0.39 GiB |
| **Guaranteed Free OS Headroom (Zero Swap)** | **4.18 GiB** | **5.58 GiB** | **0.00–4.08 GiB (swap/OOM cliff!)** |
| **Total Host DDR4** | **16.00 GiB** | **16.00 GiB** | **16.00 GiB** |
| **Combined VRAM + RAM Experts (of 3,072)** | **3,072 (100.0%, 0 NVMe)** | **1,925 (62.7% > 60% knee `[GUIDE §7]`)** | 1,925 (page-fault jitter) |
| **Combined NVFP4 Core Capacity vs. `6.41 GiB` (`1,536` Core Experts `[DEAD_ENDS.md #11]`)** | **10.68 GiB (100% locked)** | **6.95 GiB (`1,664` > `1,536` → 0× 3-pass NVMe re-reads!)** | Thrashing under `kswapd0` reclaim |
| **Cold NVMe Backing Store (`O_RDONLY | O_DIRECT`, 4 KiB-Aligned)** | `14.60 GiB` (warmed once in ~3.2 s; **0 runtime reads**) | `5.65 GiB` cold overflow (`1,147` experts) | `5.65 GiB` (blocking faults) |

---

## 2. Data-Movement & Submission Path (Queues, `M_break` Routing, Core Pinning & Overlap Timeline)

### 2.1 5600X 6C/12T Thread Pinning & Zen 3 TLB Engineering (`[GROUND_TRUTH.md §1]`)
- **Core 0 (`CPU 0, 6`):** Dedicated **Coordinator Thread** (`Q_IO` `io_uring` w/ `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`, **NO `SQPOLL`**, Vulkan `vkQueueSubmit`, `M_REBAR` poll, ERT heat/eviction manager) + KDE Wayland KWin headroom (`nice -5` on coordinator, never 100% spinning—hybrid 50 µs `pause` → futex).
- **Cores 1–5 (`CPU 1–5`, 5 physical cores, 1 pinned worker/core):** **AVX2 Cold-Expert Pool** (`pthread_setaffinity_np`). Five Zen 3 cores saturate `~34 GB/s` dual-channel DDR4 (`~95%` of 6-core ceiling) while protecting KWin Wayland from CPU starvation.
- **2 MB `MAP_HUGETLB` TLB Payoff:** Zen 3's 64-entry L1 dTLB + 2,048-entry L2 dTLB covers **`4.00 GiB` (`66.7%` of Desktop's 6 GiB RAM pool)** and `128 MiB` (`30` experts) in L1 dTLB with 2 MB huge-pages—versus only `8 MiB` (`0.13%`) under 4 KiB `mmap` pages.

### 2.2 Exact Dual-Slab Cold-Expert Break-Even (`M_break`) Routing Table (`[GUIDE §2.7, §3 Idea 6]`, `[DEAD_ENDS.md #3, #8, #19, #25]`)

| Token Count `M` (per cold expert) | NVFP4 (`4.273 MiB`) 5600X AVX2 + `9.2 KB` FP32 ReBAR | NVFP4 Staging-Ring H2D (`12.0 GB/s`) + RX 7600 GPU | MXFP8 (`7.832 MiB`) 5600X AVX2 + `9.2 KB` FP32 ReBAR | MXFP8 Staging-Ring H2D (`12.0 GB/s`) + RX 7600 GPU | Selected Path |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`M = 1` (Decode)** | **`145 µs`** (DDR4-bound) | `435 µs` | **`255 µs`** (DDR4-bound) | `765 µs` | **5600X AVX2 (3.0× faster, 0 VRAM evict)** |
| **`M = 2–3` (Prompt Lookup)** | **`160–200 µs`** | `435 µs` | **`265–290 µs`** | `765 µs` | **5600X AVX2 (2.2–2.8× faster)** |
| **`M = 4`** | **`260 µs`** (compute-bound) | `435 µs` | **`305 µs`** (ridge) | `765 µs` | **5600X AVX2** |
| **`M = 6`** | **`380 µs`** | `440 µs` | **`425 µs`** | `770 µs` | **5600X AVX2 (`M_break(NVFP4) = 7`)** |
| **`M = 8`** | `500 µs` | **`445 µs`** | **`555 µs`** | `775 µs` | **GPU H2D (NVFP4) / 5600X AVX2 (MXFP8)** |
| **`M = 11–12`** | `690–750 µs` | **`450 µs`** | `740–810 µs` | **`780 µs`** | **GPU H2D (`M_break(MXFP8) = 11`)** |
| **`M ≥ 20` (`M_chunk = 8,192` Prefill)** | `> 1,150 µs` | **`455 µs`** (Coop-LDS WMMA) | `> 1,300 µs` | **`790 µs`** (Coop-LDS WMMA) | **GPU H2D Staging Ring (`Q_PROMO`)** |

*Formula:* `T_CPU(M) = max(Bytes / 34 GB/s, M × 15.925 MFLOPs / GFLOPs_5core) + 6 + 1.1×M µs` (`280 GFLOPs/s` NVFP4 `vpshufb` LUT; `250 GFLOPs/s` MXFP8); `T_GPU_H2D(M) = Bytes / 12.0 GB/s + 20 µs sync + 20–40 µs pipeline/GPU`.

### 2.3 3-Tier Overlap Timelines (Decode & `M_chunk = 8,192` Prefill)

```text
Hot ERT (24.0 KiB = 3,072 × 8 B, 75% of 5600X 32 KB L1d):
  flags[16] (tier/pin/lock/io/promo/mxfp8 + 3-bit pass_mask) | vram_slot[16] | ram_slot[16] | heat[16] (3x L6-17)

DECODE LAYER L (Resident-First LOCKED_IN_PASS + Submit-Boundary Promotion [GUIDE §7 Rules 1-2, DEAD_ENDS #21]):
  T0 (0 us)   : GPU Fused_PostAttn_Router_ERT reads mirrored 24 KB ERT -> launches S_VRAM via vkCmdDispatchIndirect
                (100-140 us overlap window). If miss_count > 0, writes missing IDs + 4.6 KB act to M_REBAR.
  T1 (2 us)   : Core 0 wakes, sets LOCKED_IN_PASS on all 8 experts in L1d ERT, and IMMEDIATELY submits:
                (a) Q_IO IORING_OP_READ_FIXED for any S_DISK misses into unlocked RAM victims (0.90 ms NVFP4 / 1.64 ms MXFP8),
                (b) Speculative L9-12 Pass-0->1/2 prefetch (<=2 experts, 32-slot prefetch ring, suppressed on L18 & L20-23).
  T2 (5-150us): Cores 1-5 execute S_RAM cold misses in AVX2 DDR4 (145 us NVFP4 / 255 us MXFP8) in parallel with GPU S_VRAM!
                Write 9.2 KB FP32 partial [DEAD_ENDS #25] + _mm_sfence() + done_seqno to M_REBAR.
  T3 (if disk): On Q_IO CQE arrival, Cores 1-5 immediately run AVX2 in DDR4 (no PCIe bulk read!) -> write 9.2 KB FP32 partial.
  T4 (GPU L+1): Layer L+1 Fused_LoopedCore_PreAttn merges L2 VRAM partials + 9.2 KB FP32 ReBAR partials in FP32
                (single-lane clockARB()-paced glc/slc poll, <=100 ms Wayland / 200 ms headless watchdog [DEAD_ENDS #22]).
  T5 (Boundary): At 8-block (Wayland) or 1-submit (Headless) timeline-semaphore boundary, Q_PROMO commits any
                staged hot promotions (2-hit hysteresis, heat > 1.25*victim, MXFP8 /1.83 cost-scaled) from the
                16-slot (68 MiB) promo_staging ring into the mirrored 24 KB ERT and frees old victims (0 race [DEAD_ENDS #21]).

LAYER-CHUNKED PREFILL (M_chunk = 8,192 -> 16 x B=512 sub-batches [DEAD_ENDS #14]):
  1. Workspace Alias: Evict 24 lowest-heat dynamic VRAM slots (102.6 MiB) -> bind as prefill residual/sort workspace [GUIDE §3 Idea 5].
  2. Core Lock (L6-17): Pass 0 loads cold core experts into 4.00 GiB RAM NVFP4 slab with pass_mask=0b111 (6.95 GiB > 6.41 GiB -> 0x 3-pass NVMe re-reads [GUIDE §7 Rule 4]).
  3. Double-Buffered Streaming: While GPU computes 16 x B=512 on Layer L (~40-47 ms), Q_IO pre-reads Layer L+1 cold experts
     from NVMe into RAM and Q_PROMO pumps Layer L+1 through the 128 MiB GTT staging ring (compute-copy vs SDMA [DEAD_ENDS #8])
     at 11.5-12.5 GB/s (~46 ms NVFP4 / ~84 ms MXFP8).
  4. Exit Prefill: Immediately unbind workspace and restore all 24 slots (+102.6 MiB) to VRAM decode pool (0 vkAllocateMemory).
```

---

## 3. Linux / Firmware Risk Audit

| Risk / Failure Mode | Concrete Mechanism | Mandatory Mitigation & Fallback Behavior |
| :--- | :--- | :--- |
| **1. `mmap` / Hybrid Page-Cache Inflation & Swap OOM (`[GUIDE §7]`)** | File-backed `mmap` + `madvise(MADV_DONTNEED)` does not immediately drop Linux page cache; mixing `mmap` prefill with `O_DIRECT` decode triggers `filemap_write_and_wait_range()` stalls and dumps `5.65 GiB` into `Cached:`, pushing 16 GB KDE Wayland into swap. | **Ban `mmap` for expert tiers in both prefill and decode.** Enforce `O_RDONLY | O_DIRECT` + `io_uring` `IORING_OP_READ_FIXED` into pre-reserved `MAP_HUGETLB` (`vm.nr_hugepages=3072` desktop / `5020` headless). |
| **2. `io_uring` `IORING_REGISTER_BUFFERS` 1 GiB `iovec` Limit & `SQPOLL` Starvation** | Registering a single `6.00–9.80 GiB` buffer fails (`-EINVAL` past `1 GiB`/iovec); enabling `SQPOLL` steals 1 full physical core (17% of 5600X) permanently. | Partition `MAP_HUGETLB` into `6–10 × 1 GiB` fixed `iovec`s at startup; use `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` with `SQPOLL=off`. |
| **3. 8.0 GiB Linux TTM GTT Limit (`[DEAD_ENDS.md #19]`)** | Importing `6–9.8 GiB` RAM pool via `VK_EXT_external_memory_host` fails `vkAllocateMemory` headless and starves KWin GTT on Wayland. | Keep `MAP_HUGETLB` 100% outside Vulkan GTT; map only the `128 MiB` double-buffered staging ring + `2 MiB` ReBAR mailbox (`<1.6%` of 8 GiB GTT). |
| **4. `LOCKED_IN_PASS` Use-After-Evict & Stale L2 ERT (`[DEAD_ENDS.md #21]`)** | Async `Q_PROMO` overwriting a live VRAM slot while GPU takes the zero-CPU-sync fast path corrupts GEMV mid-flight. | All promotions land in the `16`-slot (`68 MiB`) `promo_staging` ring; ERT pointer swaps & victim reclamation commit strictly at 8-block (Wayland) / 1-submit (headless) timeline-semaphore boundaries. |
| **5. Speculative Prefetch Thrashing on Layer 18 & MXFP8 Layers 20–23 (`[GUIDE §8 Lever 4]`)** | Prefetching into high-churn Layer 18 (50%–70% churn) or `7.832 MiB` single-pass MXFP8 layers wastes NVMe IOPS and evicts warm core experts. | Hard-disable prefetch on Layer 18 and Layers 20–23; confine speculative `io_uring` prefetches to a dedicated `32`-slot (`137 MiB`) RAM ring (`≤2`/layer) and auto-disable whenever 64-token prefetch hit rate `< 60%`. |
| **6. `MAP_HUGETLB` Reservation Failure After Desktop Uptime** | Fragmented 16 GB DDR4 after hours of KDE/browser uptime may fail dynamic 2 MB huge-page allocation. | Configure persistent `/etc/sysctl.d/99-inkling-hugepages.conf` (`vm.nr_hugepages = 3072` desktop boot reservation; systemd target increases to `5020` on `multi-user.target` switch `[GUIDE §3 Idea 8]`). Fallback if `MAP_HUGETLB` unavailable: `posix_memalign(2 MiB)` + `madvise(MADV_HUGEPAGE)` + `mlock()` (with strict `O_DIRECT` + warning log). |
| **7. PCIe H2D SDMA Stall (`[DEAD_ENDS.md #8]`, `[GUIDE §2.7]`)** | Uncalibrated `VK_QUEUE_TRANSFER_BIT` SDMA stalls on consumer PCIe 4.0 x8 without deep queues during `M_chunk = 8,192` prefill. | Auto-calibrate compute-shader GTT copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA (`QD=1,8`) on the `128 MiB` staging ring at startup; lock whichever sustains `≥ 11.0 GB/s` with lowest p99. |

---

## 4. Falsifiable Systems Benchmark (`iostat` / `bpftrace` / ReBAR / SDMA / Trace Replay)

Run this 4-test falsification suite on the exact **RX 7600 + Ryzen 5 5600X + 16 GB DDR4 + NVMe** CachyOS box across both Wayland Desktop and `multi-user.target` (`[GUIDE §9.1, §9.4]`):

### Test 1: `O_DIRECT` + `io_uring` (`MAP_HUGETLB`) vs. `mmap`+`mlock`+`madvise` vs. Hybrid (`[GUIDE §7, §9.4]`)
- **Method:** Pre-allocate a `14.60 GiB` 4 KiB-aligned dual-slab file (`2,560 × 4.2734 MiB` + `512 × 7.8320 MiB`). Replay 2,000 random cold-miss reads + one `M_chunk = 8,192` sequential 24-layer sweep (`14.60 GiB`) under live KDE Plasma 6 Wayland across all 3 arms: (A) Pure `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED`, `1 GiB` `MAP_HUGETLB` chunks, `DEFER_TASKRUN`), (B) `mmap` + `mlock` (`6 GiB`) + `madvise(MADV_DONTNEED)`, (C) Hybrid (`mmap` prefill + `O_DIRECT` decode).
- **Instrumentation:**
  - `grep -E 'Cached:|SwapFree:|HugePages_Free:' /proc/meminfo` (sampled at 100 ms intervals)
  - `perf stat -e dTLB-load-misses,major-faults,minor-faults`
  - `iostat -xz 1 /dev/nvme0n1`
  - `bpftrace -e 'tracepoint:block:block_rq_issue { @s[args->sector]=nsecs; } tracepoint:block:block_rq_complete /@s[args->sector]/ { @us=hist((nsecs-@s[args->sector])/1000); delete(@s[args->sector]); }'`
- **Pass/Fail Threshold:** Arm A achieves `Cached` delta **`< 16 MiB`**, `SwapFree` delta **`= 0 KiB`**, `major-faults == 0`, `>= 10×` fewer `dTLB-load-misses` than 4 KiB `mmap`, NVMe `4.273 MiB` p95 **`<= 1.3 ms`** (`7.832 MiB` p95 **`<= 2.2 ms`**), and sequential prefill **`>= 3.8 GB/s`**. Arms B/C are falsified if `Cached` spikes `> 512 MiB` or `major-faults` exceed `0` on cold decode.

### Test 2: Exact Dual-Slab `M_break` & 5-Core AVX2 vs. `128 MiB` Staging-Ring H2D Calibration (`[GUIDE §2.7, §3 Idea 6, §9.1]`, `[DEAD_ENDS.md #8, #19, #25]`)
- **Method:** Pin Coordinator to Core 0 and AVX2 pool to Cores 1–5. Sweep `M ∈ {1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 16, 20}` on both a `4.273 MiB` NVFP4 expert and a `7.832 MiB` MXFP8 expert comparing: (i) 5-core AVX2 in `MAP_HUGETLB` DDR4 + `9.2 KB` FP32 ReBAR WC partial vs. (ii) `128 MiB` staging-ring H2D (`compute-copy` vs. `VK_QUEUE_TRANSFER_BIT` SDMA `QD=1,8`) + RX 7600 GPU execution.
- **Pass/Fail Threshold:**
  - At `M = 1`: 5-core AVX2 completes in **`<= 180 µs` p95** (NVFP4) / **`<= 285 µs` p95** (MXFP8), beating GPU H2D by **`>= 2.0×`** with **0** dropped KWin 60 Hz frames.
  - Lock empirical `M_break(NVFP4)` (predicted `6–8`) and `M_break(MXFP8)` (predicted `10–12`), and lock compute-copy vs. SDMA by whichever hits **`>= 11.0 GB/s`** sustained on `547 MiB` layer bursts.

### Test 3: 264k Trace Replay — 3-Tier ERT Policy, Core-Lock, Layer 18 Guard & Workspace Reclaim (`[GUIDE §3 Idea 5, §7, §8 Lever 4, §9.4]`)
- **Method:** Replay a 20k–100k token real Inkling routing trace (`48 visits × top-8`) through the C++ ERT simulator + live Desktop (`2.95 GiB` VRAM + `6.00 GiB` RAM) and Headless (`4.80 GiB` VRAM + `9.80 GiB` RAM) engine harness, toggling: (a) 0% vs 35% vs 70% `PINNED_STATIC`, (b) 1× vs 3× core heat weighting + `÷1.83` MXFP8 cost scaling, (c) L9–12 prefetch + L18 suppression vs unrestricted prefetch, and (d) `24`-slot (`102.6 MiB`) prefill workspace alias transition.
- **Pass/Fail Threshold:**
  - **Headless 264k:** **`0` runtime NVMe reads** across 10,000 decode tokens + `M_chunk = 8,192` prefill.
  - **Desktop 264k:** **`0` 3-pass core-layer NVMe re-reads** during `M_chunk = 8,192` prefill; **`>= 92%` combined VRAM+RAM hit rate** on decode; L9–12 prefetch accuracy **`>= 70%`** (auto-throttling cleanly if `< 60%`); L18 suppression cuts wasted NVMe reads by **`>= 30%`**; and `102.6 MiB` prefill→decode workspace reclaim completes in **`< 200 µs`** with **`0` `vkAllocateMemory` calls** and **`0` `amdgpu` resets/evictions** (`dmesg`).
