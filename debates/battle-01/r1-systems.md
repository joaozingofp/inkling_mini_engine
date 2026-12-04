# Battle #1 — Round 1 Systems, Memory & I/O Position (`@systems-io-eng`)

## Executive Verdict: Conditional Path B Wins End-to-End (8k–264k Context)

From an end-to-end memory residency, PCIe/NVMe transport, and Linux stability standpoint on the **8 GB RX 7600 (`gfx1102`) + 16 GB DDR4 + Ryzen 5 5600X + NVMe** system (`[GROUND_TRUTH.md §1]`), **Path B (Offline 256-block Walsh-Hadamard Rotated GPTQ-INT4 + fused on-chip FWHT epilogue + split-W4A8 fallback for layers 20–23 `[GUIDE §6]`) beats Path A end-to-end across 8k–264k context—ONLY IF Path B incorporates Path A's non-WMMA decode / `<12` tok/expert GEMV bypass (`[GUIDE §5]`) over a single shared, AVX2-compatible 4-bit tensor layout and runs over `O_DIRECT` + `io_uring` 2 MB huge-page pools (`[GUIDE §7]`).**

### Core Systems Proof (Three Hard Byte-Level Drivers)
1. **Exact `GROUND_TRUTH.md` Footprint Correction & Uniform Slot Geometry:** Using Inkling 2 Mini's exact dimensions (`hidden_dim = 2304`, `intermediate_size = 1152`, SwiGLU = `3 × 2304 × 1152 = 7,962,624` params/expert `[GROUND_TRUTH.md §2]`):
   - **4.5 bpw 4-bit expert** (Path A NVFP4 `e2m1` w/ block-16 FP8 scales, OR Path B GPTQ-INT4 w/ 32-col FP16 scales `[GUIDE §6]`): `4,478,976 B` → **4 KiB-aligned `O_DIRECT` slot = `4,481,024 B` (`4.273 MiB`)**.
   - **8.25 bpw MXFP8 expert** (Path A layers 20–23 `[GROUND_TRUTH.md §2]`): `8,211,456 B` → **4 KiB-aligned `O_DIRECT` slot = `8,212,480 B` (`7.832 MiB`)**.
   - **Critical Audit Finding vs. `[GUIDE §7]`:** `[GUIDE §7 Rule 4]` cites `~2.4 MiB/expert` and `~3.6 GB` for all 12 core layers (which only holds at ~2.5 bpw `Q2_K_XL` `[GUIDE §4 Phase 1]`). At true 4.5 bpw, all 12 looped core layers (`1,536` experts) require **`6.41 GiB`**, all 3,072 experts require **`12.82 GiB` under Path B**, and **`14.60 GiB` under Path A** (`+1.78 GiB` penalty on layers 20–23).
   - Because 3× loop-core weighting (`[GUIDE §3 Idea 5]`, `[GUIDE §7 Rule 3]`) pins layers 6–17 in VRAM, **layers 20–23 are disproportionately evicted to RAM/NVMe**. Path A pays a **1.83× penalty** in VRAM slot fragmentation, DDR4 AVX2 fallback bandwidth (`242 µs` vs `132 µs`), PCIe H2D transfer (`657 µs` vs `358 µs`), and NVMe miss latency (`1.64–2.05 ms` vs `0.90–1.12 ms`) precisely on the coldest layers of the model. Path B's split-W4A8 keeps **weights at 4-bit (`4.273 MiB`)** across all 3,072 experts (`[GUIDE §6]`).
2. **264k Context VRAM Survival via Shared On-Chip FWHT (`-0.82 GiB` KV Reclaim):** At 264k context, Dual Q4_0 global KV (`8 visits × 264,000 tok × 16,384 elems × 0.5625 B`) + 40 fixed local visits (`160 MiB`) consumes **`2.43 GiB`** (`[GROUND_TRUTH.md §2]`, `[GUIDE §3 Idea 7]`). Because Path B already implements the fused 256-block on-chip FWHT epilogue (`[GUIDE §6]`), it directly unlocks TurboQuant 3-bit KV (`~1.45 GiB` global + `0.16 GiB` local = **`1.61 GiB`**, `[GUIDE §8 Lever 2]`), reclaiming **`~0.82 GiB` VRAM (+196 expert slots)** with zero additional shader-pipeline architecture. In headless TTY mode, Path B + TurboQuant fits **100% of all 3,072 experts across 8 GB VRAM + 7.98 GiB pinned DDR4 with ZERO runtime NVMe misses even at 264k context**—leaving `6.00 GiB` free DDR4. Path A at 264k requires `10.72 GiB` overflow RAM headless and spills heavily to NVMe on desktop.
3. **Zero Scratch-VRAM Spill Risk under Navi 33's 128 KB VGPR/SIMD:** Path A's FP16 WMMA + inline NVFP4→FP16 VALU dequantization serializes on the shared SIMD pipeline (`[GROUND_TRUTH.md §1]`, `[GUIDE §5 #1]`) and pushes wave register allocation toward the 128 KB/SIMD cliff (`[GUIDE §2.1]`, `[DEAD_ENDS.md #1]`), risking hidden `amdgpu` scratch-buffer VRAM allocations (`64–256 MiB`) that destabilize an 8 GB budget.

### Invariant Evaluation Scorecard Projection (`[GROUND_TRUTH.md §3]`, `[GUIDE §9.5]`)
| Metric | Target | Path A (Native NVFP4 + FP16 WMMA) | **Proposed Path B (Rotated INT4 + W4A8 + `<12` Bypass)** |
| :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util ($B=1$ Decode)** | 75%–85%+ (~220–245 GB/s) | 75%–82% on L0–19; **45% worse tok/s byte cost on L20–23 MXFP8** (`[GUIDE §2.4]`) | **78%–85%** uniformly across all 24 layers via non-WMMA INT4 GEMV + `s_clause`/`global_load_b128`; **1.38x–1.53x** decode over Q4_K_M (`[GUIDE §6]`) |
| **2. Dispatch & Launch Efficiency** | `<1,500–2,000` nodes/tok, `<10%` idle | `<1,500` nodes/tok on Tier 1 RADV Vulkan (`[GUIDE §3 Idea 2]`) | **`<1,500` nodes/tok** with fused RMSNorm/SwiGLU+FWHT epilogue on Tier 2 `/dev/kfd` PM4 (or headless HIP Graph); **zero extra FWHT dispatch** (`[GUIDE §2.3]`, `[GUIDE §6]`) |
| **3. Quality Guardrail (PPL / KL vs. Native)** | Match NVFP4/MXFP8 ref | Reference baseline (0 delta) | **Split-W4A8 on L20–23 + FP16 routers/rank-64 gates** matches perplexity with lower KL divergence (`[GUIDE §6]`, `[GROUND_TRUTH.md §2]`); TurboQuant 3-bit KV zero-calibration (`[GUIDE §8 Lever 2]`) |

---

## 1. Exact 8 GB VRAM + 16 GB RAM Budget Table

All figures use binary GiB (`1 GiB = 1,024 MiB`), exact `GROUND_TRUTH.md §2` tensor dimensions (`4.273 MiB`/expert uniform in Path B; `4.273 MiB` L0–19 + `7.832 MiB` L20–23 in Path A), and `O_DIRECT` 4 KiB alignment (`[GUIDE §7]`). Token embeddings (`~0.70 GiB`) reside in pinned DDR4 (single 4.6 KB row lookup/token via ReBAR `[GUIDE §3 Idea 6]`); LM head (`0.62 GiB` Q8_0), 24 attention layers (`0.24 GiB` Path B / `0.28 GiB` Path A), and FP16 routers/rank-64 message gates/norms (`0.19 GiB`) remain `PINNED_STATIC` in VRAM (`[GROUND_TRUTH.md §2]`, `[GUIDE §7]`).

### 1A. 8.00 GiB RX 7600 VRAM Budget (Path B Winner vs. Path A Delta)

| VRAM Allocation Component | Path B Headless 8k (Asym K8/V4) | Path B Headless 264k (TurboQuant 3b) | Path B Headless 264k (Dual Q4_0) | Path B Wayland Desktop 264k (TQ 3b) | Path A Headless 264k (Dual Q4_0 Ref) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OS / Compositor / `amdgpu` FW & Page Tables** (`[GUIDE §2.6]`, `[GUIDE §3 Idea 8]`) | 0.35 GiB | 0.35 GiB | 0.35 GiB | 2.20 GiB | 0.35 GiB |
| **Non-Expert `PINNED_STATIC`** (LM head Q8 + Attn + FP16 routers/rank-64 gates) | 1.05 GiB | 1.05 GiB | 1.05 GiB | 1.05 GiB | 1.09 GiB |
| **Local Sliding-Window KV** (40 visits × 1,024 tok FP16 `[GROUND_TRUTH.md §2]`) | 0.16 GiB | 0.16 GiB | 0.16 GiB | 0.16 GiB | 0.16 GiB |
| **Global Attention KV** (8 visits; `[GUIDE §3 Idea 7]`, `[GUIDE §8 Lever 2]`) | 0.10 GiB | **1.45 GiB** | 2.27 GiB | **1.45 GiB** | 2.27 GiB |
| **Activations, Sort/Prefill Workspace & PM4/ReBAR Rings** (`[GUIDE §3 Idea 4–5]`) | 0.15 GiB | 0.15 GiB | 0.15 GiB | 0.15 GiB | 0.15 GiB |
| **VGPR Scratch Spill Reserve** (`[GUIDE §2.1]`, `[DEAD_ENDS.md #1]`) | 0.00 GiB | 0.00 GiB | 0.00 GiB | 0.00 GiB | 0.10 GiB |
| **VRAM Expert Slot Pool (2 MB Huge-Page Slabs)** (`[GUIDE §7]`) | **6.19 GiB** | **4.84 GiB** | **4.02 GiB** | **2.99 GiB** | **3.88 GiB** |
| **Total VRAM (Hard Ceiling)** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** |
| **Resident VRAM Experts (of 3,072)** | **1,483 (48.3%)** | **1,159 (37.7%)** | **963 (31.3%)** | **716 (23.3%)** | **~816 mixed (26.6%)** |

> *Prefill Workspace Borrow Rule (`[GUIDE §3 Idea 5]`):* During $B=512$ expert-major prefill, `0.10 GiB` (~24 lowest-heat expert slots) is transiently reclaimed for SwiGLU intermediate buffers and GPU token-sorting scratch, then immediately returned to the VRAM slot pool at decode entry.

### 1B. 16.00 GiB DDR4 Host RAM Budget (Hard-Capped `O_DIRECT` + `io_uring`, Zero Page-Cache Bloat)

| System RAM Component | Path B Headless 264k (Full-Model Zero-NVMe) | Path B Wayland Desktop 264k (6 GiB Hard Cap) | Path A Wayland Desktop 264k (6 GiB Hard Cap) |
| :--- | :---: | :---: | :---: |
| **CachyOS Kernel + systemd + TTY / KDE Plasma 6 + Apps** (`[GUIDE §3 Idea 8]`) | 0.80 GiB | 3.20 GiB | 3.20 GiB |
| **Token Embedding Table** (pinned DDR4, CPU row lookup) | 0.70 GiB | 0.70 GiB | 0.70 GiB |
| **Hard-Capped Pinned RAM Expert Pool** (2 MB huge-pages, `IORING_REGISTER_BUFFERS` `[GUIDE §7]`) | **7.98 GiB** (`1,913` slots) | **6.00 GiB** (`1,437` slots) | **6.00 GiB** (`~1,262` mixed) |
| **Engine Runtime, 24 KB Hot ERT (`L1d`), 48 KB Disk Table, `io_uring` SQ/CQ, AVX2 Scratch** | 0.52 GiB | 0.52 GiB | 0.52 GiB |
| **Guaranteed Free OS / Headroom (Zero Swap)** | **6.00 GiB** | **5.58 GiB** | **5.58 GiB** |
| **Total Host DDR4** | **16.00 GiB** | **16.00 GiB** | **16.00 GiB** |
| **Combined VRAM + RAM Experts (of 3,072)** | **3,072 (100.0%)** | **2,153 (70.1%)** | **~1,689 (55.0%)** |
| **Cold Overflow on NVMe SSD (`O_DIRECT`)** | **0.00 GiB (0 misses)** | **3.83 GiB (919 experts)** | **6.57 GiB (~1,383 experts)** |

**Key Memory Takeaway:** On Desktop 264k with a strict `6.00 GiB` RAM cap (`[GUIDE §7]`), Path B keeps **70.1%** of all experts in VRAM+RAM—comfortably above the ~60% hit-rate knee (92%–97.6% hit rate in oMLX `[GUIDE §7]`) AND above the **`6.41 GiB`** 12-core-layer threshold needed to prevent 3× NVMe re-reads (`[GUIDE §7 Rule 4]`). Path A drops to **55.0%**, dumping `3.92 GiB` of bloated MXFP8 layers 20–23 into the cold tiers.

---

## 2. Data-Movement & Submission Path

### 2.1 Execution Stack Selection (`[GUIDE §2.3]`, `[GUIDE §2.6]`, `[GUIDE §3 Idea 1]`)
- **Rejected — Dual-API ROCm Prefill + Vulkan Decode:** Sharing an 8 GB VRAM expert pool across separate KFD/ROCm and RADV Vulkan contexts via DMA-BUF introduces cross-driver BO residency eviction storms and double page-table overhead. **One single runtime must own the VRAM pool per process.**
- **Target Production Runtime — Tier 2 Direct `/dev/kfd` PM4 Ring Submission (with Headless ROCm/HIP Graph Bring-Up):** Because `v_wmma_i32_16x16x16_iu4` is a native `gfx1102` AMDGCN instruction not cleanly exposed across stock Mesa RADV SPIR-V (`[GUIDE §2.6]`, `[GUIDE §6]`), Path B compiles AMDGCN HSACO kernels (`llvm-objdump`/RGA v2.15 verified `[GUIDE §9.2]`) and submits via **direct `/dev/kfd` PM4 compute queues** (`[GUIDE §2.3]`), retaining `amdgpu` for display/clocks/thermals while bypassing ROCr/HIP host dispatch bloat (`<1,500` nodes/tok `[GUIDE §3 Idea 2]`) and MEC AQL firmware lockups (`[GUIDE §2.3]`).
- **Phase 1 Desktop Fallback Only:** Path A on **Tier 1 Mesa RADV Vulkan** (`[GUIDE §3 Idea 1]`, `[GUIDE §4 Phase 1]`) serves strictly as the safe Day-1 interactive baseline while Tier 2 `/dev/kfd` PM4 + offline rotated INT4 packing are validated. Tinygrad `AM` (`vfio-pci`) remains strictly headless SSH micro-benchmarking (`[DEAD_ENDS.md #4]`, `[GUIDE §2.2]`).

### 2.2 Storage & Memory Layout (Solving the Path B AVX2 + Decode Layout Trap)
- **Single Unified On-Disk Layout (`12.82 GiB`, 4 KiB-Aligned):** Do NOT store duplicate WMMA-packed and linear copies. Pack each `4.273 MiB` rotated GPTQ-INT4 expert as contiguous **16×16-nibble WMMA B-fragment micro-tiles** (`128 B` per 16×16 tile, aligned to 2× 64 B Zen 3 cache lines and 1× `global_load_b128` across 8 lanes).
  - **Prefill ($M \ge 12$ tok/expert):** Direct `global_load_b128` → `v_wmma_i32_16x16x16_iu4` (2-pass split-W4A8 on layers 20–23 `[GUIDE §6]`).
  - **Decode ($M = 1$) & Tail Bypass ($M < 12$ tok/expert `[GUIDE §5]`):** Non-WMMA Wave32 INT4 GEMV (`s_clause` + `global_load_b128` + integer dot/shift-accumulate + DPP/`v_permlane16` reduction `[GUIDE §3 Idea 3]`) reading the **exact same micro-tile bytes** with zero LDS staging.
  - **5600X AVX2 Cold-Expert Fallback (`[GUIDE §3 Idea 6]`):** Reads the same 128 B-aligned micro-tiles directly from pinned DDR4 via 256-bit `vmovdqa` + `vpand`/`vpsrlw`/`vpmaddubsw` after a `~1.5 µs` AVX2 256-block FWHT on the 4.6 KB activation vector—zero disk/RAM duplication and zero PCIe weight traffic (`[DEAD_ENDS.md #3]`).

### 2.3 Queues, Sync Points & Overlap Timeline

```text
3-Tier Expert Residency Table (ERT): 24 KB hot array (3,072 × 8B) pinned in 5600X 32 KB L1d [GUIDE §7]
Queues:
  Q_COMP  : /dev/kfd PM4 Compute Ring (2 MB huge-pages, GPU fused looped-core + WMMA/GEMV + FWHT epilogue)
  Q_COPY  : GTT Shader Copy Queue (HSA_ENABLE_SDMA=0 default) OR Async SDMA Ring (empirically selected [DEAD_ENDS #8])
  Q_REBAR : 256 KiB Uncacheable/Write-Combining ReBAR Activation Ring (4.6 KB slots + 64B atomic fence flags [GUIDE §3 Idea 6])
  Q_IO    : Linux io_uring (SQPOLL disabled on 6C CPU to save core; IORING_OP_READ_FIXED on O_DIRECT NVMe fd [GUIDE §7])
```

#### Batch-1 Decode Timeline (Single Virtual Layer Visit $L$, Resident-First `LOCKED_IN_PASS` `[GUIDE §7 Rules 1–2]`)
1. **T0 (`0 µs`):** GPU fused `RMSNorm + Router + Top-8 + FWHT Epilogue` writes 8 expert IDs + quantized 4.6 KB activation into `Q_REBAR` and rings host event / polls atomic seqno (`~2 µs`).
2. **T1 (`~3 µs`, 5600X L1d ERT Lookup):** CPU looks up all 8 experts in the 24 KB ERT, immediately sets `LOCKED_IN_PASS` on all 8 (`[GUIDE §7 Rule 1]`), and buckets them into:
   - `S_VRAM` (`LOC_VRAM_SLOT`)
   - `S_RAM` (`LOC_RAM_SLOT` — cold miss in VRAM, warm in DDR4)
   - `S_DISK` (`LOC_DISK_ONLY` — cold miss on NVMe)
3. **T2 (`~5 µs`, Overlap Launch — Strict Ordering):**
   - **First:** Submit `IORING_OP_READ_FIXED` on `Q_IO` for any `S_DISK` experts directly into victim 2 MB huge-page RAM slots (never evicting `LOCKED_IN_PASS` or `PINNED_STATIC` core slots `[GUIDE §7 Rules 1–3]`), plus next-layer/loop-stability lookahead prefetches (`[GUIDE §8 Lever 4]`).
   - **Second:** Dispatch `Q_COMP` Wave32 INT4 GEMV for all `S_VRAM` hits (e.g., 6–7 experts × `~20 µs` = **`120–140 µs` overlap window**).
   - **Third (Parallel on 5600X):** Execute `S_RAM` cold experts (`M=1`) directly on 5600X 6C/12T AVX2 in DDR4 (`~140 µs/expert` vs `~390 µs` PCIe H2D `[GUIDE §3 Idea 6]`). Write each 4.6 KB FP16 partial output back to VRAM via `Q_REBAR` WC burst + `sfence`.
4. **T3 (Sync & Accumulate):** Once `Q_IO` CQE arrives for any `S_DISK` expert (`~0.9–1.1 ms`, already partially hidden behind `S_VRAM` + `S_RAM`), 5600X immediately executes it in DDR4 (zero PCIe weight transfer!) and writes the 4.6 KB partial via `Q_REBAR`, OR if its decaying heat score (`3×` weighted on layers 6–17) exceeds the VRAM eviction victim's heat, schedules async promotion into VRAM via `Q_COPY` behind Layer $L+1$ compute.
5. **T4 (Single Reduction Sync):** GPU fused `Weighted Sum + Residual Add + Cross-Pass Gate (FP16)` accumulates VRAM + ReBAR partials, clears `LOCKED_IN_PASS`, and enters Layer $L+1$.

#### Long-Context Prefill Timeline (8k–264k Prompt, Layer-Chunked Expert-Major $B=512$ `[GUIDE §3 Idea 4]`, `[DEAD_ENDS.md #2]`)
- **Preventing PCIe/NVMe Prefill Thrash:** Naive $B=512$ layer-by-layer streaming reloads cold experts `512×` across a 264k prompt (`>4 TB` I/O). Instead, process prompts in **4,096–8,192 token macro-chunks** (residual stream = `18.9–37.7 MiB`, staying inside IC/VRAM), iterating **layer-major** across $B=512$ sub-batches (`8–16` sub-batches per layer load) so each `547 MiB` layer transfer (`45.9 ms` PCIe / `143 ms` NVMe) is amortized over `0.52–1.04 TFLOPs` of `iu4` WMMA compute (`10–20 ms` Path B vs `26–52 ms` Path A).
- **Loop-Core Residency Lock (`[GUIDE §7 Rule 4]`):** Because combined VRAM + pinned RAM (`≥ 8.99 GiB` desktop / `12.82 GiB` headless) exceeds all 12 core layers (`6.41 GiB`), layers 6–17 remain locked across Passes 1→2→3 (`pass_mask` bits `0/1/2`), guaranteeing **zero 3× NVMe re-reads**.
- **Hybrid `<12` Token Bypass (`[GUIDE §5]`):** Within each $B=512$ GPU-sorted expert-major pass, experts with `≥12` tokens route to 2×2/2×4 tiled `v_wmma_i32_16x16x16_iu4` (budgeted `<112 VGPRs/wave`), while skewed tail experts (`<12` tokens) execute on the non-WMMA INT4 GEMV kernel without padding waste.

---

## 3. Linux / Firmware Risk Audit

| Risk Category | Failure Mechanism (Path A vs. Path B) | Concrete Mitigation & Fallback Behavior |
| :--- | :--- | :--- |
| **1. Desktop Wayland OOM / Compositor Eviction (`[GUIDE §2.6]`, `[GROUND_TRUTH.md §1]`)** | Allocating `>5.8 GiB` VRAM under KDE Plasma 6 forces `amdgpu` to evict scanout framebuffers to GTT, stalling KWin or invoking `oom-killer`. | Enforce strict startup VRAM probe (`sysfs mem_info_vram_used`). Auto-cap VRAM slot pool at `2.99–4.34 GiB` when `$WAYLAND_DISPLAY` is active; provide systemd unit to switch to `multi-user.target` (`[GUIDE §3 Idea 8]`) for full `4.84–6.19 GiB` headless pools. |
| **2. `hipHostMalloc` Failures & Kernel Page-Cache Drift (`[GUIDE §2.6]`, `[GUIDE §7]`)** | ROCm `hipHostMalloc` fails unpredictably at 6–8 GiB; standard `mmap` leaks NVMe reads into Linux page cache, pushing 16 GB DDR4 into swap thrashing. | **Ban `mmap` and `hipHostMalloc` for expert tiers.** Allocate the hard-capped RAM pool via `mmap(MAP_HUGETLB \| MAP_ANONYMOUS)` (2 MB huge-pages from `vm.nr_hugepages`), register with `io_uring` (`IORING_REGISTER_BUFFERS`) + KFD userptr/GTT mapping, and open the model file strictly with `O_RDONLY \| O_DIRECT` (0 kernel page-cache inflation). |
| **3. GPU Ring Hang / AQL Firmware Footguns (`[GUIDE §2.3]`, `[DEAD_ENDS.md #7]`)** | Zero-initialized AQL rings execute `format=0` as valid vendor packets; writing AQL headers before payload or without CPU `sfence` causes premature MEC parsing and hard GPU lockups. | Use **PM4 direct packets** over `/dev/kfd` (bypassing MEC AQL microcode `[GUIDE §2.3]`). If any AQL packet is used, initialize ring to `format=1` (invalid), write payload → `_mm_sfence()` → atomic header release → doorbell write. On watchdog timeout (`>2 s`), capture `umr -lb -R gfx1102.mmGRBM_STATUS -R gfx1102.mmSRBM_STATUS` (`[GUIDE §9.3]`) and fall back cleanly to Tier 1 RADV/HIP without rebooting. |
| **4. Navi 33 VGPR Scratch Spills (`[GUIDE §2.1]`, `[DEAD_ENDS.md #1]`)** | Exceeding 128 KB VGPR/SIMD (e.g., Path A FP16 WMMA + NVFP4 unpack glue, or unbudgeted Path B split-W4A8 accumulators) triggers 33% occupancy cliff and hidden scratch VRAM allocations. | Mandatory CI/build gate with **AMD RGA v2.15 + `llvm-objdump`** (`[GUIDE §9.2]`): hard-fail compilation if `scratch_size > 0` or `vgprs > 112` on any `gfx1102` WMMA/GEMV/FWHT kernel. |
| **5. GPU TLB Thrashing Across 264k KV + Slot Pools (`[GUIDE §2.3]`, `[GUIDE §3 Idea 7]`)** | Backing 2.4 GiB KV + 4.8 GiB VRAM slots + 8 GiB RAM slots with 4 KiB pages blows out Navi 33's L1/L2 GPUVM TLB during random MoE/attention gathers. | Align all VRAM KV pools, VRAM expert slabs, and pinned DDR4 pools strictly to **2 MB huge-pages** (`[GUIDE §2.3]`, `[GUIDE §7]`). |
| **6. PCIe Read Stalls (`HSA_ENABLE_SDMA=1` Trap) (`[GUIDE §2.7]`, `[DEAD_ENDS.md #8]`)** | Consumer PCIe 4.0 x8 SDMA reads stall without deep outstanding queues, underperforming compute-shader GTT copies. | Default `HSA_ENABLE_SDMA=0` (shader GTT copy) for VRAM promotions unless empirical boot-time calibration (Section 4) proves deep-queue SDMA wins on this motherboard. Keep `M=1` cold misses on 5600X AVX2 + ReBAR WC (`4.6 KB`), avoiding PCIe bulk reads entirely (`[GUIDE §3 Idea 6]`). |
| **7. Offline Path B Conversion OOM on 16 GB Host (`[GUIDE §6]`)** | Naive offline GPTQ/Hadamard conversion loading full FP16 Inkling 2 Mini (`~52.8 GB`) instantly OOM-kills the 16 GB DDR4 host. | Stream conversion **one physical layer at a time** (`~1.05 GiB` FP16 peak working set + `~0.55 GiB` calibration activations = `<3 GiB` RAM), writing directly to 4 KiB-aligned `O_DIRECT` output shards with SHA-256 verification. |
| **8. Path B AVX2 Cold-Expert Layout Penalty** | Pure GPU-centric WMMA bit-swizzling forces expensive scalar/shuffle unpacking on 5600X AVX2 during DDR4 fallback. | Enforce 128 B-aligned `16×16` micro-tile packing benchmarked on Zen 3 AVX2 (`<160 µs` per `4.273 MiB` expert). If AVX2 de-swizzle overhead exceeds 15% of DDR4 bandwidth, pack 16-col linear-nibble tiles and use 2-cycle `v_permlane16` on GPU prefill load (still cheaper than duplicating RAM). |

---

## 4. Falsifiable Systems Benchmark (`gfx1102` + 5600X + CachyOS)

Every systems claim above MUST be falsified or verified on the exact hardware before writing full engine plumbing (`[GUIDE §9.1–§9.4]`):

### Test 1: Zero Page-Cache Bloat & `io_uring` `O_DIRECT` NVMe Tail Latency (`[GUIDE §7]`, `[GUIDE §9.4]`)
- **Method:** Pre-allocate a `12.82 GiB` 4 KiB-aligned mock expert file (`3,072 × 4,481,024 B`). Stream random `4.273 MiB` (Path B) vs `7.832 MiB` (Path A MXFP8) reads via `io_uring` `IORING_OP_READ_FIXED` into a `6.00 GiB` `MAP_HUGETLB` pool while running concurrent 5600X AVX2 GEMV and GPU GDDR6 saturation load.
- **Instrumentation:**
  - `grep -E 'Cached:|Dirty:|SwapFree:' /proc/meminfo` (before/after 10,000 reads)
  - `iostat -xz 1 /dev/nvme0n1`
  - `bpftrace -e 'tracepoint:block:block_rq_issue { @start[args->sector] = nsecs; } tracepoint:block:block_rq_complete /@start[args->sector]/ { @lat_us = hist((nsecs - @start[args->sector]) / 1000); delete(@start[args->sector]); }'`
- **Pass/Fail Falsification Threshold:**
  - `Cached` delta **< 16 MiB** and `SwapFree` delta **= 0 KiB** (proves strict `O_DIRECT` isolation).
  - Path B `4.273 MiB` read p95 **< 1.3 ms** / p99 **< 2.0 ms**; must beat Path A `7.832 MiB` p95 by **≥ 1.65×**.

### Test 2: Cold-Expert Break-Even (5600X AVX2 + ReBAR WC vs. `HSA_ENABLE_SDMA=0/1` PCIe H2D) (`[GUIDE §2.7]`, `[GUIDE §3 Idea 6]`, `[GUIDE §9.1]`, `[DEAD_ENDS.md #8]`)
- **Method:** Sweep token count $M \in \{1, 2, 4, 8, 12, 16\}$ on a single `4.273 MiB` Path B rotated micro-tile expert (and `7.832 MiB` Path A MXFP8 expert):
  - **Arm A:** 4.6 KB × $M$ GPU→Host + 5600X 6C/12T AVX2 (FWHT + INT4 GEMV) + 4.6 KB × $M$ ReBAR WC Host→GPU.
  - **Arm B:** PCIe 4.0 x8 H2D transfer (`HSA_ENABLE_SDMA=1` queue depth 1 vs 8) + RX 7600 GPU kernel.
  - **Arm C:** PCIe 4.0 x8 H2D shader copy (`HSA_ENABLE_SDMA=0`) + RX 7600 GPU kernel.
- **Pass/Fail Falsification Threshold:**
  - Arm A at $M=1$ must complete in **≤ 180 µs** (Path B) and beat both Arm B and Arm C by **≥ 2.0×** (if Arm A > 250 µs due to WMMA micro-tile AVX2 de-swizzle, **FALSIFIED** → switch to 16-col AVX2-linear tile layout).
  - Empirically lock `M_break` (expected $M \in [4, 6]$) and lock `HSA_ENABLE_SDMA=0` vs `1` by whichever achieves **≥ 11.0 GB/s** sustained H2D with lowest p99 tail.

### Test 3: 128 KB VGPR Scratch-Zero & GDDR6 Bandwidth Ceiling Gate (`[GUIDE §9.1–§9.3]`)
- **Method:** Compile Path B (`v_wmma_i32_16x16x16_iu4` prefill, split-W4A8 fallback, Wave32 INT4 decode GEMV, fused RMSNorm+FWHT) and Path A (NVFP4 bit-shift GEMV, FP16 WMMA prefill) for `gfx1102`.
- **Instrumentation:**
  - `rga -s hip --asic gfx1102 --isa` / `llvm-objdump -d --mcpu=gfx1102` (verify `vgprs`, `sgprs`, `scratch_size`).
  - `echo profile_standard | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level` followed by `rocprofv3 --att --hip-graph-trace` (`[GUIDE §9.3]`) and `umr` ring sanity check.
- **Pass/Fail Falsification Threshold:**
  - **Hard Gate:** `scratch_size == 0` and wave occupancy **≥ 4 waves/SIMD** (≤ 128 VGPRs/wave on Navi 33's 128 KB/SIMD).
  - **Decode Ceiling Gate:** Path B Wave32 INT4 GEMV must achieve **≥ 75% of measured GDDR6 streaming ceiling** (≥ 216 GB/s stock / ≥ 225 GB/s OC) within ±3% of Path A on layers 0–19 while delivering **≥ 1.65× higher layer-throughput** on layers 20–23.

### Test 4: 264k Headless vs. Wayland Stability Stress Test (`[GROUND_TRUTH.md §1–§2]`, `[GUIDE §9.4]`)
- **Method:** Replay a 264k-token real routing trace (`48 visits × top-8`) through the 3-tier ERT with `LOCKED_IN_PASS` and 3× core weighting (`[GUIDE §7]`, `[GUIDE §9.4]`) for 1,000 consecutive decode steps + 8k prefill bursts in both `multi-user.target` and KDE Plasma 6 Wayland.
- **Pass/Fail Falsification Threshold:**
  - Zero `amdgpu` GPU resets (`dmesg | grep -iE 'amdgpu.*reset|fault|evict'`), zero OOM kills, zero swap usage, `0` NVMe misses in Headless 264k Path B + TurboQuant mode, and **≥ 90% VRAM+RAM hit rate** in Desktop 264k 6 GiB-capped mode.
