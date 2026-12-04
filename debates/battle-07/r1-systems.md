# Battle #7 — Round 1 Systems, Memory & I/O Position (`@systems-io-eng`)

## Executive Verdict & Priority Ranking (Anchored Strictly to Live `EMPIRICAL_BASELINE.md` Telemetry)

All calculations below enforce live silicon measurements from `EMPIRICAL_BASELINE.md` (zero datasheet substitution): RX 7600 VRAM **`7.984 GiB`**, GTT **`7.775 GiB`**, GDDR6 streaming ceiling **`251–255 GB/s`** (`75%–85%` target = `190–217 GB/s`), 32 MB Infinity Cache **`933–944 GB/s`**, L2 **`1,770 GB/s`**, PCIe 4.0 x8 H2D **`14.21 GB/s`** (`350.3 µs` per `4.273 MiB` NVFP4 w/ `35 µs` launch; `612.9 µs` MXFP8), 5-core No-SMT 5600X DDR4 **`39.09 GB/s`**, flat AVX2 `M = 1..4` cliff **`225–248 µs`** (`~165–180 µs` w/ 1 B `e4m3`; `448 µs` at `M = 6` → `M_break = 4`), usable DDR4 **`15.55 GiB`** (`RLIMIT_MEMLOCK = 8 MiB` default), and DRAM-less `SM2261XT / NV3000` NVMe **`p50 = 1.90 ms / p95 = 2.90 ms / p99 = 3.07 ms`** (`2.53 GB/s` pipelined; **`27.00 ms` p99** HoL at `QD = 4`).

| Rank | Path / Sub-Path | Verdict | Exact Thresholds & Live-Silicon Systems Rationale |
| :---: | :--- | :---: | :--- |
| **#1** | **Path A:** Preemptible IC Pre-Warming (`prewarm_ic.comp`) + Deferred `P = 64` TQ KV Compaction | **`ACCEPT`** | **`0 B` VRAM, `0 B` DDR4, `0` NVMe IOPS, `0.000` KL.** Strictly gated on **`T_bubble >= 80 µs`** (`K_miss >= 2` RAM NVFP4, OR `>= 1` MXFP8 / `S_DISK` miss). Pre-warms Layer `L+1` dense QKV+OProj+Router (`11.2 MB` in `44 µs` at `252 GB/s`) + top-3 `PINNED_STATIC` experts (`<= 28 MiB < 32 MiB` IC) into **`944 GB/s` IC**, recovering **`~40–100 µs/bubble`** with `512 KiB`-granular (`~2 µs`) ReBAR early exit + hiding `P = 64` KV page sealing inside the `384`-tok FP16 ring. |
| **#2** | **Path D3:** Prompt-Lookup `M = 3` (Wayland) / `M = 4` (Headless) on Flat `M = 1..4` AVX2 Cliff | **`ACCEPT`** | Live `EMPIRICAL_BASELINE.md` §3.2 proves `M = 1..4` AVX2 is flat (`225–248 µs` vs. `448 µs` at `M = 6`), making **shared RAM misses `0` marginal CPU cost**! Keep Battle #5's hard `M_max = 3` Wayland + on-GPU `LOC_DISK_ONLY` draft abort (`[DEAD_ENDS.md #42]`) — doubly critical now that DRAM-less NVMe misses cost **`1.90–3.07 ms`**! |
| **#3** | **Path C1 (`h_hot` `L+1` Probe) & Path C2 (Async-Warm `ResSkip` vs. Stale-1)** | **`TEST_IN_PHASE_0`** *(C1b / C2-Warm)*; **`REJECT`** *(C2 Stale-1)* | On this DRAM-less NVMe (`1.90–3.07 ms`), every mispredicted `4.273 MiB` `C1` prefetch causes **`+1.0–1.9 ms` HoL blocking** against real demand reads vs. only `~0.35 ms` layer overlap → requires **`p >= 0.85`**, **`QD_spec <= 1`**, and **`nvme_demand_inflight == 0`** (Wayland-only; `0` gain Headless). **C2 Stale-1 (`t-1`) injection = `REJECT`** (uncalibrated KL drift `[DEAD_ENDS.md #39]`); **C2 Async-Warm `ResSkip`** (drop rank-7/8 on Pass 0 + idle-NVMe async RAM warm for Passes 1–2) = `TEST_IN_PHASE_0`. |
| **#4** | **Path D1 (`<24 MiB` IC-Resident MTP Draft Head) & Path E (Shared-Prefix `B = 2` Interleaving)** | **`DEFER`** *(Cloud R&D / Opt-In Batch-2)* | **D1:** Only viable if cloud-trained with an **`8k`-vocab shortlist LM head (`<= 24 MiB` total in `944 GB/s` IC)**; full `0.62 GiB` LM head kills draft speed (`2.64 ms`/draft). **E:** Costs **`+205 MiB` (`-48` NVFP4 slots)** on Wayland (`160 MiB` local rings + `41 MiB` delta/anchors), leaving `1,551` slots on `4P K3/V3` (breaches `1,536` if `> 8k` divergence) and `1,587` on `3P K4/V3` (`sysfs 7.984 GiB`), while **hurting single-user latency** on DRAM-less NVMe (`QD = 2` doubles read time!). Opt-in Best-of-2 shared-prefix throughput only (`<= 8k` divergence, BANNED on Wayland 4-Pass). |
| **#5** | **Path B (Concurrent CPU + PCIe Multi-Miss Co-Scheduling) & Path D2 (Self-Speculative 2-Pass Drafting)** | **`REJECT`** | **Path B:** Under `[DEAD_ENDS.md #19]`, shipping `1` expert via CPU-only `MAP_HUGETLB` → `128 MiB` GTT staging ring → `14.21 GB/s` PCIe consumes **`2×–3×` (`8.96–13.44 MB` NVFP4 / `16.42–24.64 MB` MXFP8) DDR4 IMC traffic** on a **`39.09 GB/s` IMC** already saturated by 5-core AVX2 — causing a **net slowdown for ALL `K_miss <= 3` NVFP4 AND ALL `K_miss = 1..8` MXFP8** (even `K = 8` MXFP8: `82.1 MB / 39.09 = 2.10 ms > 1.96 ms` pure CPU!). **Path D2:** Due to the invariant `0.67 GB` LM head (`[DEAD_ENDS.md #40]`), `2` 2-Pass drafts + `1` 3-Pass `M = 3` verify costs `3.32×` (8k) / `3.06×` (264k) a plain 3-Pass token vs. max `3.00` tokens → **`0.90×–0.98×` NET SLOWDOWN EVEN AT `α = 100%` ACCEPTANCE!** |

### Invariant Evaluation Scorecard Projection (`[GROUND_TRUTH.md §3]`, `EMPIRICAL_BASELINE.md`)
| Metric | Empirical Baseline (`252 GB/s` GDDR6 Ceiling) | + Path A (`prewarm_ic`) + Path D3 (`M = 1..4` Flat Cliff) | If Path B or Path D2 Enabled (`REJECT`) |
| :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util ($B=1$ Decode)** | Target `75%–85%` = **`190–217 GB/s`** stock (`202–230 GB/s` OC); `~56–64 tok/s` @ 8k, `~38–43` Hdl / `~14–22` Wl @ 264k | **+3%–7% effective tok/s on miss-heavy layers** via `944 GB/s` IC pre-warm (`~40–100 µs`/bubble recovered); **`1.5×–2.1×`** verbatim bursts (`0` marginal AVX2 cost across `M = 1..4`) | **FAIL:** Path B increases IMC bytes `2×–3×` (`-5%` to `-18%` on `K <= 3` NVFP4 & all MXFP8); Path D2 runs `0.90×–0.98×` even at `α = 100%` |
| **2. Dispatch & Launch Efficiency** | `396` dispatches (`492` w/ LoRA), `< 5.2%` idle | `+0` dispatches on hit layers; `<= +10–20` conditional indirect `prewarm_ic` dispatches on `T_bubble >= 80 µs` layers (`<< 1,500` cap) | Path B adds mid-layer sync/submits (`[DEAD_ENDS.md #21–#22]`) |
| **3. Quality Guardrail (KL / PPL / NIAH)** | `0.000` weight KL; Coding `<= 0.015` KV KL | **`0.000` added KL** (Path A & D3 are 100% bit-exact!) | C2 Stale-1 violates `[DEAD_ENDS.md #39]` |

---

## 1. Exact `7.984 GiB` VRAM + `15.55 GiB` DDR4 Budget Table (Live `sysfs` Caps From `EMPIRICAL_BASELINE.md` §1)

*Sysfs Correction (`EMPIRICAL_BASELINE.md` §1): Real RX 7600 VRAM is **`7.984 GiB`** (`-16 MiB` = `-4` NVFP4 slots vs. nominal `8.00 GiB`), real GTT is **`7.775 GiB`**, and real usable DDR4 is **`15.55 GiB`** (`-0.45 GiB` vs. nominal `16.00 GiB`).*

### 1A. `7.984 GiB` RX 7600 VRAM Budget (Impact of Path A, Path D3 & Path E on Wayland `1,536` Core Floor)

| VRAM Allocation Component (`7.984 GiB` Exact `sysfs`) | **Wayland 264k `3P K4/V3` + Path A/D3** | **Wayland 264k `4P K3/V3` + Path A/D3** | Wayland `3P K4/V3` + **Path E (`B=2` Shared `<=8k`)** | **BANNED:** Wayland `4P K3/V3` + **Path E (`B=2`)** | **Headless 264k `3P / 4P K4/V3` + Path A/D3** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fixed Reserves** (`OS/KWin` + `1.09` dense + `0.16` local + `0.15` rings + `0.016` LoRA `[ARCHITECTURE_SPEC.md §2.2]`) | `3.616 GiB` | `3.616 GiB` | `3.616 GiB` + **`0.156 GiB` (2nd local)** | `3.616 + 0.156 GiB` | `1.766 GiB` |
| **Unified 2 MiB Arena — Global KV (+ `16 MiB` Anchors)** | `1.843 GiB` | `1.989 GiB` | `1.843 + 0.044 GiB` (`B=2` delta+anchor) | `1.989 + 0.044 GiB` | `1.843` / `2.304 GiB` |
| **Path A (`prewarm_ic`) & Path D3 (`Prompt-Lookup`) VRAM** | **`0.000 GiB`** | **`0.000 GiB`** | `0.000 GiB` | `0.000 GiB` | **`0.000 GiB`** |
| **Unified 2 MiB Arena — Homogeneous `4.273 MiB` NVFP4 Pool** *(incl. `40`-slot staging/alias)* | **`2.525 GiB` (`605` slots)** | **`2.379 GiB` (`569` slots)** | **`2.325 GiB` (`557` slots, `-48`)** | **`2.179 GiB` (`521` slots, `-48`)** | **`4.375` (`1,048`) / `3.914` (`938`)** |
| **Total VRAM (`sysfs` Hard Ceiling)** | **`7.984 GiB`** | **`7.984 GiB`** | **`7.984 GiB`** | **`7.984 GiB`** | **`7.984 GiB`** |
| **Wayland Prefill Core Lock (`VRAM_prefill + 1,070 RAM` vs. `1,536` Core)** | **`1,635 > 1,536` (`+99` SAFE)** | **`1,599 > 1,536` (`+63` SAFE)** | **`1,587 > 1,536` (`+51`, `<=8k` div. ONLY)** | **`1,551` (`BREACH <1,536` if `>8k` div.!)** | `2,512 > 1,536` (`0%` NVMe) |

### 1B. `15.55 GiB` Usable DDR4 Host RAM Budget (`EMPIRICAL_BASELINE.md` §1)

| System RAM Component (`15.55 GiB` Exact `sysfs`) | **Wayland 264k (Path A + D3)** | **Headless 264k `3P K4/V3` (Path A + D3)** | **Headless 264k `4P K4/V3` (Path A + D3)** |
| :--- | :---: | :---: | :---: |
| **CachyOS Kernel + KDE Plasma 6 / TTY** | `3.20 GiB` | `0.80 GiB` | `0.80 GiB` |
| **Token Embedding Table** (pinned DDR4) | `0.70 GiB` | `0.70 GiB` | `0.70 GiB` |
| **CPU-Only `MAP_HUGETLB` Pool** (`< 7.775 GiB` GTT `[DEAD_ENDS.md #19]`, requires `RLIMIT_MEMLOCK` fix!) | `6.00 GiB` (`4.50` NVFP4 + `1.50` MXFP8) | `10.22 GiB` (`0%` NVMe) | `10.68 GiB` (`0%` NVMe) |
| **Vulkan `128 MiB` Staging Ring + Runtime + `24 KiB` ERT + `2 MiB` Lookup + `0.12 GiB` LoRA Cache** | `0.64 GiB` | `0.64 GiB` | `0.64 GiB` |
| **Guaranteed Free OS Headroom (Zero Swap; `0 B` added by Path A/D3)** | **`5.01 GiB`** | **`3.19 GiB`** | **`2.73 GiB`** |
| **Total Usable DDR4** | **`15.55 GiB`** | **`15.55 GiB`** | **`15.55 GiB`** |

---

## 2. Data-Movement & Submission Path (Exact IMC `K_miss` Math, DRAM-Less NVMe Queues & Preemptible IC Pre-Warm)

### 2.1 Why Path B Fails Exact `39.09 GB/s` DDR4 IMC Contention Math (`EMPIRICAL_BASELINE.md` §3.1–§3.2)
Under `[DEAD_ENDS.md #19]` (validated by `sysfs` GTT `7.775 GiB`), every expert offloaded over PCIe MUST travel `MAP_HUGETLB` (DDR4 read) → `128 MiB` `HOST_CACHED` GTT staging ring (DDR4/L3 write) → RX 7600 DMA (DDR4/L3 read at `14.21 GB/s`), consuming **`2×` (`8.96 MB` optimistic L3-snoop) to `3×` (`13.44 MB` non-L3) DDR4 IMC bytes** per NVFP4 expert (`16.42–24.64 MB` per MXFP8 expert!) vs. **`1×` (`4.48 / 8.21 MB`)** on 5-core No-SMT AVX2:

| Layer Miss Scenario (`M = 1`) | Pure 5-Core AVX2 (`175 µs` 1B NVFP4 / `245 µs` MXFP8) | Split `(K_cpu, K_pcie)` PCIe Arm (`350.3 µs` + `21 µs` + `30 µs` fill) | Split Total IMC Traffic (`3×` / `2×` L3-snoop) | Split IMC Floor (`÷ 39.09 GB/s` + unpack) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`K = 2` NVFP4 (`1+1`)** | **`350 µs`** | `401 µs` | `17.92 / 13.44 MB` | `458 / 385 µs` | **Pure CPU WINS (`-10%` to `-31%`)** |
| **`K = 3` NVFP4 (`2+1`)** | **`525 µs`** | `401 µs` | `22.41 / 17.92 MB` | `573 / 508 µs` | **Loss (`3×`) / Noise `+3%` (`2×`)** |
| **`K = 4` NVFP4 (`3+1`)** | `700 µs` | `401 µs` | `26.89 / 22.41 MB` | `688 / 638 µs` | `+2%–9%` on `< 2%` of layers (not worth sync complexity!) |
| **`K = 8` MXFP8 (`6+2`, L20–23!)** | **`1,960 µs`** | `1,295 µs` | `98.54 / 82.12 MB` | **`2,521 / 2,101 µs`** | **Pure CPU WINS (`-7%` to `-29%` — Path B FAILS even at `K=8`!)** |

**Result:** **Path B is `REJECT`ed** across ALL `K_miss <= 3` NVFP4 and ALL MXFP8 layers `L20–23` (`K = 1..8`); the rare `K >= 4` NVFP4 edge case does not justify mid-layer Vulkan staging sync complexity (`[DEAD_ENDS.md #21–#22]`).

### 2.2 Path A (`prewarm_ic.comp` + Deferred `P = 64` Compaction) Overlap Timeline
```text
LAYER L (Miss-Bubble Exploitation: T_bubble >= 80 us [K_miss >= 2 RAM, OR >= 1 MXFP8, OR S_DISK > 0]):
  T0 (0 us)    : Fused_PostAttn_Router_ERT writes miss descriptors to M_REBAR -> launches S_VRAM via indirect GEMV
                 (takes ~85-150 us) AND sets prewarm_indirect.x = (T_bubble_est >= 80 us) ? 32 : 0.
  T1 (0-130 us): GPU runs S_VRAM hits while Cores 1-5 run AVX2 cold misses (and Core 0 submits O_DIRECT S_DISK).
  T2 (Bubble)  : S_VRAM finishes while 5600X still busy -> vkCmdDispatchIndirect launches prewarm_ic.comp (0 overhead
                 if count==0 on hit layers!).
                 - Streams in 512 KiB chunks (~2 us/chunk @ 252 GB/s) into 32 MiB IC (944 GB/s):
                   (1) Layer L+1 Fused_QKV_GEMV (6.64 MB) + OProj_GEMV (3.98 MB) + Router (0.59 MB) = 11.21 MB (~44 us)
                   (2) Top-3 PINNED_STATIC core experts of Layer L+1 (13.44 MB, ~53 us) — capped <= 26 MiB (< 32 MiB IC!)
                 - After each 512 KiB chunk, lane 0 runs 1 glc load of M_REBAR cpu_done_flag (~2 us max overrun!).
                 - If pending_uncompacted_kv >= 64 tokens AND bubble >= 80 us, seals 1 P=64 TurboQuant page first (~12 us).
  T3 (L+1)     : Layer L+1 reads pre-warmed QKV+OProj+Router at ~600-944 GB/s instead of ~210 GB/s (~40-100 us saved!).
```

### 2.3 DRAM-Less NVMe Queue Discipline for Path C1/C2 (`EMPIRICAL_BASELINE.md` §4.3)
- Because `SM2261XT / NV3000` exhibits **`1.90–3.07 ms`** single-expert reads and **`27.00 ms` p99** at `QD = 4`:
  - **Strict Demand-First Queue Gate:** Never issue ANY speculative C1 prefetch or C2 async warm-read while `nvme_demand_inflight > 0`.
  - **Hard `QD_spec <= 1` Cap:** At most **1** speculative `4.273 MiB` `O_DIRECT` read may be in flight globally on Wayland (auto-disabled whenever rolling 64-tok C1 precision `< 85%`; completely OFF on Headless `0%` NVMe, Layer 18, and MXFP8 L20–23 `[DEAD_ENDS.md #31]`).

---

## 3. Linux / Firmware Risk Audit

| Risk / Failure Mode | Live Silicon Evidence / Mechanism | Mandatory Mitigation & Fallback Behavior |
| :--- | :--- | :--- |
| **1. `RLIMIT_MEMLOCK = 8 MiB` Failure on `io_uring_register_buffers()` (`EMPIRICAL_BASELINE.md` §1)** | Stock CachyOS caps `ulimit -l` at `8,192 KiB`, returning `-ENOMEM` when registering the `64 MiB` bounce slice or `6–10.68 GiB` `MAP_HUGETLB` pool. | Deploy `/etc/security/limits.d/99-inkling.conf` (`@users soft/hard memlock unlimited`) + `vm.nr_hugepages = 3072` (Wayland) / `5470` (Headless) before Phase 1; fallback to `posix_memalign(2 MiB) + MADV_HUGEPAGE` with unregistered `IORING_OP_READ` warning. |
| **2. DRAM-Less NVMe `39×` HoL Contention Under Path C1 / Path E (`EMPIRICAL_BASELINE.md` §4.3)** | Mispredicted C1 prefetches or Path E `B = 2` concurrent NVMe misses push `QD >= 2–4`, exploding `1.90 ms → 3.8–27.0 ms` and triggering Wayland `100 ms` shader watchdogs (`[DEAD_ENDS.md #22]`). | Enforce `nvme_demand_inflight == 0` + `QD_spec <= 1` + `p >= 0.85` for C1/C2-Warm; ban Path E on Wayland `4-Pass` and independent 264k sessions. |
| **3. `prewarm_ic.comp` Over-Eviction or PCIe Coherent Poll Storm (`[DEAD_ENDS.md #22]`)** | Pre-warming `> 28 MiB` evicts Layer `L+1`'s own `QKV` out of the `32 MiB` IC; tight-loop polling `cpu_done_flag` floods PCIe 4.0 x8 against 5600X `9.2 KB` WC partials. | Hard-cap `prewarm_ic` working set at **`<= 24–26 MiB`** (Layer `L+1` dense first, top-3 `PINNED_STATIC` second); poll `cpu_done_flag` strictly once per `512 KiB` chunk (`~2 µs` pacing, single lane `glc`). |
| **4. Path B DDR4 IMC Starvation & Mid-Layer Vulkan Sync Hazard (`[DEAD_ENDS.md #19, #21]`):** | Path B burns `2×–3×` DDR4 IMC bytes via staging `memcpy` + DMA on a `39.09 GB/s` IMC, slowing concurrent 5-core AVX2 below pure-CPU speed. | **HARD REJECT Path B** for `M = 1` decode across all `K_miss <= 3` NVFP4 and all `K = 1..8` MXFP8. |
| **5. Path D2 2-Pass Self-Speculation Net Slowdown (`[DEAD_ENDS.md #40]`)** | `2` 2-Pass drafts + `1` 3-Pass `M = 3` verify reads `3.06×–3.32×` bytes for `<= 3.00` tokens (`< 1.0×` even at `α = 100%`). | **HARD REJECT Path D2**; lock Path D3 (Prompt-Lookup `M_max = 3/4`) and defer Path D1 (`<= 24 MiB` IC shortlist MTP head). |

---

## 4. Falsifiable Systems Benchmark (Live `marcryzen-llinus` Harness — Anchored to `EMPIRICAL_BASELINE.md`)

Run this 4-test falsification suite extending `phase0/phase0_runner.cpp` and `phase0/avx2_mbreak_probe.cpp` (`[GUIDE §9.1–§9.4]`):

### Test 1: Path A `prewarm_ic.comp` Real Wall-Time Recovery Gate (`252 GB/s` GDDR6 → `944 GB/s` IC)
- **Method:** Replay 48 layers of `fused_qkv_lora16.comp` (`6.64 MB` QKV + `3.98 MB` OProj + `0.59 MB` Router = `11.21 MB`) after synthetic ReBAR miss bubbles `T_bubble ∈ {40, 80, 150, 250, 1900} µs`, comparing **Arm A0 (idle ReBAR poll)** vs. **Arm A1 (`prewarm_ic.comp` `512 KiB`-chunked with `cpu_done_flag` early exit)**.
- **Instrumentation:** Vulkan timestamp queries (`VK_QUERY_TYPE_TIMESTAMP`) + `VK_KHR_pipeline_executable_properties` (confirm `VGPRs <= 32`, `0` scratch, `0` LDS).
- **Pass/Fail Threshold:** At `T_bubble >= 80 µs`, Arm A1 cuts Layer `L+1` dense execution time by **`>= 35%`** (`>= 30 µs` net wall-clock recovery after `<= 4 µs` overrun), confirming exact bubble threshold (`predicted 60–80 µs`) with **`0.000` KL**.

### Test 2: Path B Empirical `39.09 GB/s` IMC Contention Falsification Check
- **Method:** Run `phase0/avx2_mbreak_probe` (5 cores, Cores 1–5 no-SMT, 1 B `e4m3` NVFP4 `4.273 MiB` & MXFP8 `7.832 MiB`) for `K_miss ∈ {2, 3, 4}` NVFP4 and `K_miss = 8` MXFP8 comparing **Pure 5-Core AVX2** vs. **Concurrent `(K-1)` AVX2 + `1` PCIe `14.21 GB/s` staging-ring H2D (`2` PCIe on `K = 8` MXFP8)**.
- **Pass/Fail Threshold:** Confirms Pure 5-Core AVX2 beats Path B on `K = 2, 3` NVFP4 AND `K = 8` MXFP8 (validating `REJECT` on Path B under `[DEAD_ENDS.md #19]`'s `2×–3×` staging IMC tax).

### Test 3: Path C1/C2 DRAM-Less NVMe HoL & Precision Gate (`SM2261XT / NV3000`)
- **Method:** On `/home` DRAM-less NVMe (`btrfs`), replay a Wayland 264k `O_DIRECT` miss trace (`p50 = 1.90 ms`) injecting `C1` speculative prefetches at simulated precision `p ∈ {0.50, 0.75, 0.85, 0.90}` with `QD_spec = 1` (`demand_inflight == 0`) vs. `QD_spec = 2` (unrestricted). Measure demand `S_DISK` p50/p95/p99 via `bpftrace` + net tok/s.
- **Pass/Fail Threshold:** Confirms `QD_spec = 2` or `p <= 0.75` degrades net Wayland tok/s (`+1.0–2.5 ms` HoL tail), locking `C1`/`C2-Warm` strictly to **`QD_spec <= 1` + `demand_inflight == 0` + `p >= 0.85`** (or `REJECT` if net gain `< 5%`).

### Test 4: Path D3 `M = 1..4` Flat-Cliff Shared-Miss Check & Path E Wayland `7.984 GiB` Core-Lock Stress
- **Method:** (a) Replay `M = 3` Wayland / `M = 4` Headless Prompt-Lookup traces on live `fused_qkv_lora16` (post-`v_dot2_f32_f16` fix) + 5-core AVX2 measuring shared vs. unique cold RAM miss times; (b) Stress Wayland `B = 2` shared-prefix (`<= 8k` div.) on `3P K4/V3` (`1,587` slots) vs. `4P K3/V3` (`1,551` slots) monitoring `dmesg` + KWin 60 Hz frame pacing (`> 16.6 ms`).
- **Pass/Fail Threshold:** D3 confirms `<= 1.05×` AVX2 time on shared RAM misses (`M = 1..4`) and `0` speculative `1.90–3.07 ms` NVMe reads; Path E confirms `< 1.0×` single-user latency and `<= 1.5×` aggregate Best-of-2 throughput only on `3P K4/V3` `<= 8k` divergence (validating `DEFER`).
