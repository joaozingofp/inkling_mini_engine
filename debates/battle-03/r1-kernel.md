# Battle #3 — Round 1 Position Brief (`@kernel-architect`)

**Verdict:** Lock a **Pure `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED`, `SQPOLL=off`) CPU-Only `MAP_HUGETLB` 2 MB Huge-Page Architecture** paired with:
1. A **5-Core Pinned Zen 3 AVX2 `vpshufb` Signed-`int8` (`2×e2m1`) + FP32-Exact FMA Cold-Expert Micro-Kernel** (`9.2 KB` FP32 ReBAR WC partials `[DEAD_ENDS #25]`) with dual-slab break-even thresholds **`M_break_nvfp4 = 12–16`** (single-pass) and **`M_break_mxfp8 = 22–26`**—while keeping **99.5%+ of `M_chunk = 8,192` prefill experts on GPU** via a `64–128 MiB` chunk-pipelined Vulkan staging ring (`[DEAD_ENDS #14, #19]`).
2. A **Two-Mode Dual-Slab ERT Eviction & Pinning Policy**: **Prefill Core-Lock Mode** (locking all `1,536` core experts = `6.41 GiB` across Passes 0→2 `[DEAD_ENDS #11]`, `[GUIDE §7 Rule 4]`) vs. **Decode 3×-Weighted Decaying-Heat LFU + 2-Hit Promotion Filter + Pass-Scoped `LOCKED_IN_PASS`** (zero 3× NVMe re-reads using only `≤0.40 GiB` active locks while letting hot single-pass Zipfian experts stay in RAM on Wayland Desktop!).
3. **EWMA-Gated Prefetch (`hit_rate >= 75%`, auto-disabling Layer 18 `50%–70%` churn `[GUIDE §8 Lever 4]`)** into a **34 MiB isolated speculative RAM ring** + **zero-alloc BDA Prefill Workspace Reclaim (`+120–140 MiB` = `+28–33` VRAM slots `[GUIDE §3 Idea 5]`)** committed strictly at submit boundaries (`[DEAD_ENDS #21]`).

---

## 1. Proposed Kernel / Math Path

### 1.1 Backing Store & Unified Planar `O_DIRECT` Disk/RAM Layout (`[GUIDE §7]`, `[DEAD_ENDS #11, #16, #19]`)
- **Backing Store Verdict: Pure `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED`, `SQPOLL=off`) into CPU-Only `MAP_HUGETLB` 2 MB Huge-Pages.**
  - **On-Disk Dual-Slab Alignment (`14.60 GiB` total `[battle-01/verdict-card.yaml]`):**
    - NVFP4 L0–19 (`2,560` experts): `4,478,976 B` payload → **4 KiB-aligned shard = `4,481,024 B` (`4.273 MiB`)**; MXFP8 L20–23 (`512` experts): `8,211,456 B` → **`8,212,480 B` (`7.832 MiB`)**.
    - All nibbles/FP8 bytes and `e4m3`/`e8m0` scales are stored **planar in 128 B-aligned blocks** (`[DEAD_ENDS #16]`) so **one single binary layout** feeds RX 7600 `global_load_b128` (`uvec4` BDA) AND Ryzen 5 5600X AVX2 `vmovdqa ymm` (256-bit) with zero conversion or RAM duplication (`[DEAD_ENDS #3]`).
  - **Headless TTY (`4.80 GiB` VRAM + `9.80 GiB` `MAP_HUGETLB` = `14.60 GiB`):** One-time parallel `io_uring` cold load at startup (`~3–4 s` NVMe), then **100% resident (`0` runtime NVMe reads)** across 8k–264k decode and prefill (`battle-02/verdict-card.yaml`).
  - **Wayland Desktop (`2.95 GiB` VRAM + `6.00 GiB` `MAP_HUGETLB` = `62.7%` in-memory, `5.65 GiB` NVMe spill):** `O_DIRECT` guarantees **0 B kernel page-cache inflation** (preserving `5.58 GiB` free DDR4 for KDE Plasma 6) and `MAP_HUGETLB` cuts Zen 3 L1 dTLB misses per `4.273 MiB` expert from **~1,094** (4 KiB `mmap`) down to **3**!

### 1.2 Zen 3 AVX2 Cold-Expert Micro-Kernel & Exact `M_break` Routing (`[GROUND_TRUTH §1]`, `[GUIDE §3 Idea 6]`, `[DEAD_ENDS #3, #25]`)
- **5600X 6C/12T Thread Partitioning (Eliminating Core & SMT Contention):**
  - **Core 0 (1 physical core):** Dedicated ReBAR WC poll, 24 KB L1d ERT scheduler, `io_uring` submit/reap (`SQPOLL=off` so kernel threads don't steal a core), Vulkan 8-block submit, and Wayland KWin headroom.
  - **Cores 1–5 (5 physical cores, 1 thread/core, NO SMT):** Zen 3's dual 256-bit load pipes saturate dual-channel DDR4 (`~35 GB/s` sustained headless / `~30 GB/s` desktop under NVMe/KWin contention) with 3–4 cores; 5 pinned threads maximize L1d (`32 KB`/thread vs `16 KB` SMT) and deliver **`720 GFLOPS` FP32 peak** (`5 cores × 4.5 GHz × 32 FLOPs/cyc`) with minimal barrier jitter (`~2 µs` spin-barrier).
- **Exact AVX2 Instruction Mix (Zero Quality Loss, `0.000` KL `[battle-01/verdict-card.yaml]`):**
  - **NVFP4 (`e2m1` + planar `e4m3`/16):** Every `e2m1` value multiplied by `2` is an **exact signed `int8`**: `{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}`, fitting in ONE `ymm_lut` register!
    - Per 32 weights (16 B nibble load = `vmovdqa xmm`): `vpand` + `vpsrlw` (2 ops) → **1× `vpshufb ymm_w, ymm_lut, ymm_nib`** (produces 32 exact signed `int8` weights in 1 cycle!) → `4× (vpmovsxbd + vcvtdq2ps)` + planar `e4m3 × 0.5` FP32 scale multiply → **`4×M` `vfmadd231ps`** into `M×4` FP32 `ymm` accumulators (tiled `N_reg = 4` rows × `M_reg ≤ 4` tokens, keeping activations hot in L1d).
    - **Cycle cost per 32-weight group:** `~5.5` unpack cycles + `2.0×M` FMA cycles (dual 256-bit FMA pipes) across `49,766` groups/core (`7.963M` params / 5 cores / 32).
  - **MXFP8 (`e4m3` + planar `e8m0`/32):** `vmovdqa ymm` (32 B) → branchless bit-unpack `(b & 0x7F) << 20 | (b & 0x80) << 24` + exponent-bias scale (`~10` unpack cycles/32 weights) + `4×M` `vfmadd231ps`.
  - **Output Handoff (`[DEAD_ENDS #25]`):** Multiply by FP32 router weight on CPU and stream **`9.2 KB` FP32 partial** (`2304 × 4 B`, `+0.37 µs` over PCIe 4.0 x8) via `vmovntdq` non-temporal WC stores into `M_REBAR` + `_mm_sfence()` + atomic `done_seqno`.
- **Exact `M_break` Policy (Decode vs. `M_chunk = 8,192` Prefill):**
  - **Decode (`M = 1`) & ERT-Gated Prompt Lookup (`M = 2–3`, `[GUIDE §8 Lever 7]`):** **100% 5600X AVX2** for all `LOC_RAM_SLOT` (and post-`io_uring` `LOC_DISK_ONLY`) misses (`2.6×–3.1×` faster than staging-ring H2D!). Even on multi-miss layers (2–4 misses), do NOT offload 1 miss over PCIe for the current token: staging-ring `memcpy` + DMA consumes `3×` weight bytes (`13.44 MB`) of DDR4 bandwidth, starving active AVX2 threads.
  - **Single-Pass Break-Even:** **`M_break_nvfp4 = 12–16`** (use `12` on Wayland desktop, `16` headless); **`M_break_mxfp8 = 22–26`** (use `22` desktop, `26` headless).
  - **`M_chunk = 8,192` Layer-Chunked Prefill (`[DEAD_ENDS #14]`):** One H2D transfer amortizes across all `16 × B = 512` sub-batches (`M_chunk_expert ≈ 512` tokens/expert!). Route **every expert with `M_chunk_expert >= M_break` (`99.5%+`)** through the **`64–128 MiB` chunk-pipelined Vulkan staging ring (`[DEAD_ENDS #19]`, empirically locked to compute-shader copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA `[DEAD_ENDS #8]`)** onto the RX 7600 GPU (`2×2` Coop-LDS WMMA `M >= 20`, tiny-GEMM `M < 20`). Route only ultra-skewed `< M_break` chunk-tail experts to 5600X AVX2.

### 1.3 Two-Mode Eviction, Pinning, Anti-Thrash Prefetch & Workspace Reclaim (`[GUIDE §3 Idea 5, §7, §8 Lever 4]`)
- **Mode 1 — Prefill Core-Lock Mode (`M_chunk = 8,192`):** Because `P(active) ≈ 100%` across `8,192` tokens, lock **all `1,536` core experts (layers 6–17 = `6.41 GiB`)** inside the combined `6.95 GiB` desktop NVFP4 VRAM+RAM pool (`10.68 GiB` headless) using `pass_mask` bits `0/1/2` (`[GUIDE §7 Rule 4]`) until Pass 2 completes → **0 redundant 3× NVMe re-reads** (saving `12.82 GiB` / `~3–4 s` per 8k chunk!).
- **Mode 2 — Decode 3×-Weighted Decaying-LFU + `LOCKED_IN_PASS` + 2-Hit Admission Filter:**
  - **VRAM Pool (`1,150` slots headless / `706` slots desktop):** Reserve **35%** (`~400` headless / `~245` desktop) as `imatrix`-seeded `PINNED_STATIC` core head (`[GUIDE §7 Rule 3]`). Manage the remaining **65%** via 16-bit decaying heat (`+3` on L6–17, `+1` on single-pass; decay `heat -= heat >> 4` every 64 tokens). Enforce a **2-Hit Promotion Filter** (`hits_16tok >= 2` AND `heat > victim_heat + margin`) before queueing async `Q_PROMO` into the `34–68 MiB` submit-boundary VRAM promo ring (`[DEAD_ENDS #21]`).
  - **RAM Pool (`6.00 GiB` Desktop = `958` NVFP4 + `261` MXFP8):** Do **NOT** permanently lock all 1,536 core experts above NVMe during desktop decode (that leaves only `128` RAM slots for `1,024` L0–5/L18–19 experts → `~55%` NVMe miss storm!). Instead, let **3×-weighted decaying heat** allocate RAM naturally across all 20 NVFP4 layers (keeping ~1,250 hot L6–17 + ~350–410 hot L0–5/L18–19 experts above NVMe) while **`LOCKED_IN_PASS` pins only the ≤96 active core experts (`≤0.40 GiB`) of the current token across Passes 0→1→2** (`[GUIDE §7 Rule 1 & 4]`) → **0× 3-pass NVMe re-reads AND ~2×–3× fewer single-pass NVMe misses!**
- **EWMA-Gated Prefetch & Layer 18 Anti-Thrash (`[GUIDE §8 Lever 4]`):**
  - **Layers 9–12 Pass-0→1/2 Oracle (`~90%` stability):** Promote hot `LOC_RAM_SLOT` experts hit in Pass 0 via `Q_PROMO` into the `34–68 MiB` staging ring committed at the next 6-layer Wayland submit boundary (`[DEAD_ENDS #21]`) so Passes 1 & 2 hit VRAM (`LOC_DISK_ONLY` hits are already pinned in RAM by `LOCKED_IN_PASS`).
  - **Speculative `L -> L+1` Lookahead (`590 KB` FP16 router on Layer `L` pre-MoE residual):** Track a 24-byte per-layer EWMA precision counter `hit_rate[L]`. Allow **at most 2 speculative `io_uring` NVMe reads/layer** ONLY when `hit_rate[L+1] >= 75%`, landing strictly in a dedicated **8-slot (`34 MiB`) speculative RAM ring** (zero eviction of warm experts until routed!). Layer 18 (`50%–70%` churn → `30%–50%` precision) **auto-disables**, preventing thrashing.
- **Zero-Alloc Prefill Workspace Reclaim (`[GUIDE §3 Idea 5]`):** At the prefill→decode timeline-semaphore boundary, flip `120–140 MiB` of idle prefill activation/sort BDA slabs directly into **`+28–33` extra NVFP4 VRAM slots** (0 Vulkan allocations, committed cleanly before decode submit 0).

---

## 2. Register, Cache, `M_break` & Bandwidth Budget

### 2.1 Zen 3 5600X AVX2 Cold-Expert Kernel Register & Cache Budget (Cores 1–5)
- **YMM Register File (16 × 256-bit `ymm`):** `1` `ymm_lut` (`2×e2m1` signed `int8`) + `2` nibble/scale scratch + `1` input activation broadcast + `4` unpacked FP32 weights + `8` FP32 output accumulators (`N_reg=4 × M_reg=2` or `N_reg=2 × M_reg=4`) = **16/16 `ymm` (0 stack spills)**.
- **Cache Footprint per Core:** `4.6 KB × M` input activations + `24 KB` hot ERT (Core 0 L1d `[GUIDE §7]`) stay 100% in 32 KB L1d / 512 KB L2; weight streaming uses `vprefetcht0` 256 B ahead with `MAP_HUGETLB` (3 L1 dTLB misses/expert).

### 2.2 Exact Dual-Slab `M_break` Latency Table (5600X 5-Core AVX2 vs. Staging-Ring H2D + RX 7600)

*Assumptions (`[GROUND_TRUTH §1]`, `[DEAD_ENDS #19, #25]`): 5600X 5 cores @ 4.5 GHz, DDR4 `35 GB/s` headless / `30 GB/s` desktop, `+12 µs` ReBAR + barrier; PCIe 4.0 x8 H2D `11.5 GB/s` (`389 µs` NVFP4 / `714 µs` MXFP8) + `25 µs` chunk-pipeline/fence + GPU execution (`20–55 µs`).*

| Batch `M` (tok/expert) | NVFP4 AVX2 (`4.273 MiB`, Headless / Desk) | NVFP4 H2D+GPU (`4.273 MiB`) | NVFP4 Winner | MXFP8 AVX2 (`7.832 MiB`, Headless / Desk) | MXFP8 H2D+GPU (`7.832 MiB`) | MXFP8 Winner |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M = 1`** *(Decode)* | **`140 / 161 µs`** *(DDR4-bound)* | `434 µs` | **AVX2 (`2.7×–3.1×`)** | **`247 / 288 µs`** *(DDR4-bound)* | `775 µs` | **AVX2 (`2.7×–3.1×`)** |
| **`M = 3`** *(Lookup)* | **`152 / 168 µs`** | `438 µs` | **AVX2 (`2.6×–2.9×`)** | **`255 / 295 µs`** | `780 µs` | **AVX2 (`2.6×–3.1×`)** |
| **`M = 8`** *(Tail)* | **`275 / 290 µs`** *(FMA-bound)* | `442 µs` | **AVX2 (`1.5×–1.6×`)** | **`330 / 350 µs`** | `785 µs` | **AVX2 (`2.2×–2.4×`)** |
| **`M = 12`** *(Tail)* | **`368 / 385 µs`** | `445 µs` | **AVX2 (`1.16×–1.21×`)** | **`425 / 445 µs`** | `790 µs` | **AVX2 (`1.78×–1.86×`)** |
| **`M = 16`** *(NVFP4 Break)* | `472 / 490 µs` | **`450 µs`** | **Break-Even (`M≈15`)** | **`530 / 550 µs`** | `795 µs` | **AVX2 (`1.45×–1.50×`)** |
| **`M = 20`** *(WMMA Gate)* | `578 / 595 µs` | **`455 µs`** | **GPU (`1.27×–1.31×`)** | **`635 / 655 µs`** | `800 µs` | **AVX2 (`1.22×–1.26×`)** |
| **`M = 26`** *(MXFP8 Break)* | `740 / 760 µs` | **`462 µs`** | **GPU (`1.60×–1.65×`)** | `~795 / 815 µs` | **`~805 µs`** | **Break-Even (`M≈26`)** |
| **`M = 32`** *(`B=512` Avg)* | `915 / 935 µs` | **`470 µs`** | **GPU (`1.95×–1.99×`)** | `950 / 970 µs` | **`815 µs`** | **GPU (`1.17×–1.19×`)** |

### 2.3 Memory, Bandwidth & Scorecard Impact (`[GROUND_TRUTH §3]`, `battle-02/verdict-card.yaml`)
- **Headless TTY (`4.80 GiB` VRAM [`1,150` slots → `+30` = `1,180` post-reclaim] + `9.80 GiB` CPU `MAP_HUGETLB` = `100%` resident):** `0` NVMe misses; VRAM decode stays **78%–85% GDDR6 (`225–245 GB/s`)**; `M=1` RAM cold misses finish in **`140 µs` NVFP4** (overlapping `100%` behind `6–7` VRAM experts = `120–140 µs`!).
- **Wayland Desktop (`2.95 GiB` VRAM [`706` → `736` post-reclaim] + `6.00 GiB` CPU `MAP_HUGETLB` [`34 MiB` spec ring] = `62.7%` resident):** Two-Mode ERT holds `0` 3-pass NVMe re-reads on L6–17, `0 B` page-cache bloat, `<1.6%` GTT (`64–128 MiB` staging), and keeps `M=1` cold RAM misses `2.7×` faster than PCIe while overlapping `S_DISK` `io_uring` reads (`~0.9–1.9 ms`) behind GPU + AVX2 compute.
- **Dispatch & Quality Invariants:** `+0` GPU dispatches (`396` 3-pass / `298` 2-pass), **`0.000` base KL** (exact `2×e2m1` `vpshufb` + FP32 FMA + `9.2 KB` FP32 ReBAR partials `[DEAD_ENDS #25]`).

---

## 3. Why Competing Paths Lose Here

1. **Why `mmap` + `mlock()` + `madvise(MADV_DONTNEED)` (HotPin) & Hybrid (`mmap` Prefill + `O_DIRECT` Decode) Lose (`[GUIDE §7]`):**
   - `mmap` faults synchronously inside AVX2 workers (destroying `io_uring` overlap behind GPU `S_VRAM` compute), burns `~1,094` 4 KiB L1 dTLB misses/expert (vs. `3` with `MAP_HUGETLB`), and triggers cross-core TLB shootdown IPIs on every `MADV_DONTNEED`.
   - Hybrid `mmap` prefill + `O_DIRECT` decode triggers Linux page-cache coherence stalls on mixed buffered/direct I/O to the same file AND fills `≥5.65 GiB` of kernel page cache during `M_chunk = 8,192` prefill—blowing through Wayland Desktop's `5.58 GiB` free DDR4 headroom into swap thrashing right at decode start.
2. **Why Staging-Ring H2D Loses at `M < M_break` (and Why Naive 12-Thread SMT Loses on AVX2):**
   - Shipping one `4.273 MiB` expert through the `64–128 MiB` Vulkan staging ring (`[DEAD_ENDS #19]`) consumes `13.44 MB` of DDR4 traffic (`memcpy` + DMA) + `389 µs` PCIe 4.0 x8 = `434 µs` (`775 µs` MXFP8)—**2.7×–3.1× slower** than 5-core Zen 3 AVX2 (`140–161 µs` NVFP4 / `247–288 µs` MXFP8). Meanwhile, launching 12 SMT threads instead of 5 pinned physical cores halves L1d to `16 KB` and stalls Core 0's `io_uring`/ReBAR/KWin loop without adding a single byte of DDR4 bandwidth.
3. **Why Static All-Core RAM Pinning During Desktop Decode, Pure LRU & Ungated Prefetch Lose (`[GUIDE §7, §8 Lever 4]`):**
   - Locking all `1,536` core experts (`6.41 GiB`) permanently during desktop decode leaves only `128` RAM slots for `1,024` L0–5/L18–19 experts (`~55%` NVMe miss storm!). Using `LOCKED_IN_PASS` (`≤96` active core experts = `0.40 GiB`) during decode + full `6.41 GiB` core-lock only during `M_chunk = 8,192` prefill prevents 3× NVMe re-reads in BOTH phases without starving single-pass layers.
   - Pure LRU suffers one-hit-wonder VRAM thrashing (burning PCIe `Q_PROMO` bandwidth); ungated `L -> L+1` prefetch onto Layer 18 (`50%–70%` churn) wastes NVMe IOPS and evicts hot slots unless isolated by the `hit_rate >= 75%` EWMA gate + `34 MiB` speculative ring.

---

## 4. Falsifiable Validation Test (`[GUIDE §9.1–§9.4]`)

Run this **<= 2-hour Phase 0 micro-benchmark** on the exact Ryzen 5 5600X + RX 7600 CachyOS host (both Wayland Desktop and Headless TTY):

1. **Zen 3 AVX2 `vpshufb` Micro-Kernel Audit & `M_break` Sweep (`[GUIDE §9.1]`, `[DEAD_ENDS #8, #25]`):**
   - Compile the 5-core pinned `vpshufb` NVFP4 (`4.273 MiB`) and MXFP8 (`7.832 MiB`) kernels (`-O3 -march=znver3 -mavx2 -mfma`), inspect via `objdump -d` to confirm **0 stack spills** in the inner K-loop and `vpshufb` + `vfmadd231ps` emission, and verify bit-exact FP32 match (`max_abs_err < 1e-5`) vs. scalar reference across all `16 × 256` `(e2m1, e4m3)` combinations.
   - Sweep `M ∈ {1, 2, 3, 4, 8, 12, 16, 20, 26, 32}` comparing **Arm A (5-core AVX2 + `9.2 KB` FP32 ReBAR WC)** vs. **Arm B (`64–128 MiB` staging ring compute-shader H2D + GPU)** vs. **Arm C (`VK_QUEUE_TRANSFER_BIT` SDMA H2D + GPU)** under live Wayland + concurrent `io_uring` load.
   - **Pass Criteria:** Arm A at `M = 1` achieves **`<= 175 µs`** (NVFP4) and **`<= 305 µs`** (MXFP8), beating Arms B & C by **`>= 2.2×`**, with empirical crossovers locking inside **`M_break_nvfp4 ∈ [11, 18]`** and **`M_break_mxfp8 ∈ [20, 28]`**; winning H2D arm sustains **`>= 11.0 GB/s`** (`[DEAD_ENDS #8]`).
2. **`O_DIRECT` + `io_uring` `MAP_HUGETLB` vs. `mmap`/HotPin Isolation & TLB Benchmark (`[GUIDE §7, §9.4]`):**
   - Stream 5,000 random `4.273 MiB` / `7.832 MiB` cold reads into a `6.00 GiB` `MAP_HUGETLB` pool under concurrent 5-core AVX2 + GPU GDDR6 load (`perf stat -e dTLB-load-misses,iTLB-load-misses` + `bpftrace` block latency + `/proc/meminfo`).
   - **Pass Criteria:** `Cached` delta **`< 16 MiB`**, `SwapFree` delta **`= 0 KiB`**, `dTLB-load-misses` reduced **`>= 50×`** vs. `mmap`, NVMe `4.273 MiB` p95 **`<= 1.3 ms`** / `7.832 MiB` p95 **`<= 2.2 ms`**, and `0` KWin frame drops (`> 16.6 ms`).
3. **264k Routing-Trace Offline Replay of Two-Mode ERT & Layer-18 EWMA Gate (`[GUIDE §9.4]`):**
   - Replay a 50k-token real 48-visit Inkling routing trace (`48 × top-8`) comparing: (a) Static all-1,536-core lock during desktop decode, (b) Pure LRU, (c) Two-Mode 3×-Weighted Decaying-LFU + 2-Hit Filter + `LOCKED_IN_PASS` + EWMA-gated (`>=75%`) prefetch + `34 MiB` spec ring.
   - **Pass Criteria:** Policy (c) achieves **`0` 3-pass core NVMe re-reads**, cuts total desktop 264k NVMe misses by **`>= 40%`** vs. (a), reduces `Q_PROMO` PCIe traffic by **`>= 50%`** vs. (b), auto-disables prefetch on Layer 18 (`0` wasted L18 evictions), and confirms `+28–33` reclaimed VRAM slots at prefill→decode transition.
