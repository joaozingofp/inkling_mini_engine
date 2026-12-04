# Battle #6 — Round 1 Systems, Memory & I/O Position (`@systems-io-eng`)

## Executive Verdict & Priority Order (Single Consumer PCIe 4.0 NVMe + 8 GB VRAM + 16 GB DDR4)

Building strictly on the locked Battle #1–#5 engine (`[ARCHITECTURE_SPEC.md]`, `[DEAD_ENDS.md #1–#45]`, `[battle-01]`–`[battle-05]` verdict cards), where our `O_DIRECT` + `io_uring` ERT already owns a hard-capped `6.00 GiB` Wayland (`5.58 GiB` free DDR4; `37.3%` NVMe expert spill) / `9.54–10.65 GiB` Headless (`3.33–4.44 GiB` free DDR4; `0%` NVMe spill) CPU-only `MAP_HUGETLB` pool (`[DEAD_ENDS.md #19, #26–#27]`) sharing **ONE consumer PCIe 4.0 NVMe drive**, the SSD-backed capability tier settles into this strict priority order:

| Priority | Sub-Module | Verdict | Exact Systems / NVMe / RAM Rationale |
| :---: | :--- | :---: | :--- |
| **#1** | **Persistent 256-Token-Chunked KV Cartridges** (8 global visits in Battle #4 bit-planed TQ layout + optional `160 MiB` local-ring tail) | **`ACCEPT`** | **`450×–550×` multi-project TTFT speedup** (`~0.40–0.50 s` load vs. `~210–240 s` 264k prefill), **`0` decode NVMe contention**, **`0 B` extra DDR4**, exact 4 KiB `O_DIRECT` chunk alignment (`1,600 / 1,856 KiB`), and **`< 0.25 TB/yr`** SSD wear under immutable-base + append-only flush rules. |
| **#2** | **Hot-Swappable Multi-LoRA Skill Bank** (Attention/Dense + Router-only `r = 16` unmerged FP16 side-branch; **BAN** 3,072-expert FFN LoRAs) | **`ACCEPT`** | Only **`14.5 MiB`** active FP16 (`~4.6 ms` prompt-boundary load, `0` decode NVMe IOPS, `0` TBW wear, `<= 4` NVFP4 VRAM slots, `0.12 GiB` DDR4 for 8 warm skills), 100% compatible with both Path A (`NVFP4/MXFP8`) and deferred Path B without mutating base weights. |
| **#3** | **Train-Free SSD Phrase Memory (TF-Engram)** (pre-Layer-0 token-addressed `<= 1` async `io_uring` read/tok) | **`DEFER`** *(Preferred Post-Core Retrieval)* | **100% overlappable** behind `14–30 ms` GPU forward pass (fires at `T = 0 µs`), compact **`0.24 GiB`** DDR4 hash/fingerprint filter (`20M` phrases), `<= 1` `4–16 KiB` low-priority NVMe read/tok with zero-stall soft timeout if Wayland NVMe is saturated. Deferred behind #1/#2 because KV Cartridges + Prompt-Lookup already cover 264k verbatim/project recall. |
| **#4** | **DiskANN / PageANN kNN-LM Datastore** (final-hidden-state Layer-47 query, DDR4 PQ index) | **`REJECT` DiskANN** / **`DEFER` PageANN (Headless-Only)** | Final-layer `h_final` query is **100% unhideable** (serialized after all 48 visits!). DiskANN's `8–15` sequential random NVMe hops collide with `4.273 / 7.832 MiB` Wayland cold-expert reads via **NAND-channel head-of-line (HoL) blocking (`6–18 ms` stall/query!)**, while a `20M–50M` PQ table consumes **`1.53–3.20 GiB` DDR4** (breaching Headless 4-Pass `3.33 GiB` headroom!). Only 1–2-read PageANN (`<= 1.0 GiB` DDR4, Headless-only) is even feasible. |
| **#5** | **Cold Archival FP16/MXFP8 Dense Layers** for on-demand 4-pass escalation | **`REJECT`** | Archival FP16 Attn (`0.844 GiB`) + FP16 LM Head (`1.20 GiB`) adds **`+1.144 GiB` VRAM (`-274` NVFP4 slots!)** — **shattering Wayland 4-Pass's `6.41 GiB` core lock (`1,333 << 1,536` slots `[DEAD_ENDS.md #11, #41]`)**, adding `+1.99 GB/tok` (`+8.3 ms/tok`) GDDR6 traffic if pinned, or collapsing decode to **`3–8 tok/s`** (`+98–273 ms/tok`) if streamed from PCIe/NVMe—for a model natively trained in NVFP4/MXFP8 (`[GROUND_TRUTH.md §2]`) whose routers & rank-64 gates are ALREADY FP16! |

### Invariant Evaluation Scorecard Projection (`[GROUND_TRUTH.md §3]`, `[GUIDE §9.5]`)
| Metric | Locked Base (`[ARCHITECTURE_SPEC.md]`) | + #1 KV Cartridges + #2 Multi-LoRA (`ACCEPT`) | + #3 TF-Engram (`DEFER`) | If DiskANN (#4) or Archival FP16 (#5) Added (`REJECT`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util ($B=1$ Decode)** | `78%–85%` (`63–77` @ 8k; `43–49` Hdl / `24–34` Wl @ 264k) | **Unchanged (`78%–85%`)** (`14.5 MiB` LoRA = `< 0.5%` bytes/tok; `0` decode NVMe contention; **`0.45 s` 264k project TTFT**) | **Unchanged (`78%–85%`)** (`T = 0` async read hidden behind `14–30 ms` GPU pass) | **FAIL:** DiskANN HoL stalls cut Wayland tok/s `-30%–50%`; Archival FP16 adds `+8.3 ms/tok` GDDR6 & breaks core lock |
| **2. Dispatch & Launch Efficiency** | `396` dispatches (`298` 2-pass), `< 5.2%` idle | `396` dispatches (`+0` if fused LoRA side-branch or `<= +48` tiny LoRA ops < 500 total; `< 5.5%` idle) | **`+0` GPU dispatches** (CPU pre-Layer-0 `io_uring`) | **FAIL:** Layer-47 DiskANN serializes `6–18 ms` idle gap (`> 25%–40%` idle!) |
| **3. Quality Guardrail (KL / PPL / NIAH)** | Coding `KL <= 0.015`, NIAH `>= 95%`; `0.000` weight KL | **`0.000` cartridge drift** (bit-exact TQ reload + `160 MiB` local-ring tail); domain skill boost via LoRA | `0.000` base KL (strictly additive/gated) | Archival FP16 provides negligible gain on native NVFP4/MXFP8 training distribution |

---

## 1. Exact 8 GB VRAM + 16 GB RAM Budget Table (Battle #6 SSD Capability Tier)

### 1A. 8.00 GiB RX 7600 VRAM Budget (Exact `4.40 GiB` Wayland / `6.25 GiB` Headless Unified Arena `[DEAD_ENDS.md #38]`)

| VRAM Allocation Component | Wayland 264k (`3P K4/V3` + Cart + LoRA) | Headless 264k (`3P K4/V3` + Cart + LoRA) | Headless 264k (`4P K4/V3` + Cart + LoRA) | **REJECTED:** Wayland `4P K3/V3` + Archival FP16 Dense |
| :--- | :---: | :---: | :---: | :---: |
| **Fixed Reserves** (`OS/KWin` + `1.09` dense + `0.16` local + `0.15` rings/IBs `[ARCHITECTURE_SPEC.md §2.2]`) | `3.60 GiB` | `1.75 GiB` | `1.75 GiB` | `3.60 GiB` + **`1.14 GiB` FP16 delta = `4.74 GiB`!** |
| **Active Skill LoRA (`r = 16` Attn/Dense + Router FP16)** | **`0.02 GiB`** (`14.5 MiB`, `4` slots) | **`0.02 GiB`** | **`0.02 GiB`** | `0.02 GiB` |
| **Unified 2 MiB Arena — Global KV Cartridge** (`[battle-04/verdict-card.yaml]`, `0 B` extra vs. live KV) | `1.84 GiB` | `1.84 GiB` | `2.30 GiB` | `1.99 GiB` |
| **Unified 2 MiB Arena — Homogeneous `4.273 MiB` NVFP4 Pool** *(incl. `40`-slot staging/alias)* | **`2.54 GiB` (`609` slots)** | **`4.39 GiB` (`1,052` slots)** | **`3.93 GiB` (`942` slots)** | **`1.25 GiB` (`299` slots — FATAL!)** |
| **Total VRAM (Hard Ceiling)** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** |
| **Wayland Prefill Core Lock (`VRAM_prefill + 1,070 RAM` vs. `1,536` Core `[DEAD_ENDS.md #11]`)** | **`1,639 > 1,536` (`0×` re-reads)** | `2,516 > 1,536` (`0%` NVMe) | `2,516 > 1,536` (`0%` NVMe) | **`1,329 < 1,536` (`-207` BREACH!)** |

### 1B. 16.00 GiB DDR4 Host RAM Budget (Comparing Accepted Tier vs. Deferred TF-Engram vs. Rejected DiskANN PQ Bloat)

| System RAM Component (`16.00 GiB` Ceiling `[GROUND_TRUTH.md §1]`) | **Wayland 264k (Cart + LoRA)** | **Headless 264k `3P K4/V3` (Cart + LoRA)** | **Headless 264k `4P K4/V3` (Cart + LoRA)** | + Deferred TF-Engram (`20M` phrases) | **REJECTED:** + DiskANN `20M–50M` PQ Table |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CachyOS Kernel + TTY / KDE Plasma 6 + Apps** | `3.20 GiB` | `0.80 GiB` | `0.80 GiB` | `0.80` / `3.20 GiB` | `0.80` / `3.20 GiB` |
| **Token Embedding Table** (pinned DDR4) | `0.70 GiB` | `0.70 GiB` | `0.70 GiB` | `0.70 GiB` | `0.70 GiB` |
| **CPU-Only `MAP_HUGETLB` RAM Expert Pool** (`1 GiB`-sliced `io_uring` `[DEAD_ENDS.md #19, #27]`) | `6.00 GiB` (`4.50` NVFP4 + `1.50` MXFP8) | `10.21 GiB` (`0%` NVMe) | `10.67 GiB` (`0%` NVMe) | `10.21` / `6.00 GiB` | `10.67` (4P Hdl) / `6.00` (Wl) |
| **Vulkan `128 MiB` Staging Ring + Runtime + `24 KiB` ERT + `2 MiB` Lookup Table** | `0.52 GiB` | `0.52 GiB` | `0.52 GiB` | `0.52 GiB` | `0.52 GiB` |
| **Battle #6 SSD Module DDR4 Index / Cache** | **`0.12 GiB`** (`8` warm LoRAs; `0 B` Cart) | **`0.12 GiB`** (`8` warm LoRAs) | **`0.12 GiB`** (`8` warm LoRAs) | **`+0.24 GiB`** (`12 B × 20M` Cuckoo/MPH filter) | **`+1.53 to +3.20 GiB`** (`64 B` PQ + beam) |
| **Guaranteed Free OS Headroom (Zero Swap)** | **`5.46 GiB`** | **`3.65 GiB`** | **`3.19 GiB`** | **`3.41` (Hdl) / `5.22` (Wl)** | **`0.00–1.66 GiB` (SWAP/OOM CLIFF on 4P Hdl!)** |
| **Total Host DDR4** | **16.00 GiB** | **16.00 GiB** | **16.00 GiB** | **16.00 GiB** | **16.00 GiB (UNSAFE)** |

---

## 2. Data-Movement & Submission Path (Single-NVMe Contention Isolation, Cartridge Streaming & TBW Rules)

### 2.1 Single Consumer NVMe Queue-Depth & Head-of-Line (HoL) Blocking Physics
- **Why Single-NVMe Contention Kills DiskANN on Wayland (`37.3%` NVMe Spill):** Inside the Linux `nvme` block layer (`max_sectors_kb = 256–512 KiB`), a single Wayland cold-expert `IORING_OP_READ_FIXED` (`4.273 MiB` NVFP4 / `7.832 MiB` MXFP8) emits **`9–31` back-to-back NAND channel commands** occupying all 4–8 flash channels for **`0.9–2.0 ms`**.
  - **KV Cartridges (#1) & Multi-LoRA (#2):** Execute **exclusively at session/prompt boundaries** when cold-expert decode traffic is **`0 B/s`** → **zero HoL contention**, saturating sequential NVMe at `~4.0–5.5 GB/s` (`QD = 16`).
  - **TF-Engram (#3, Deferred):** Fires **`<= 1` `4–16 KiB` `IORING_OP_READ_FIXED`** at **`T = 0 µs` (Pre-Layer-0)** into a dedicated `64 KiB` registered `iovec` slot inside the existing `SINGLE_ISSUER | DEFER_TASKRUN` ring (`SQPOLL=off` `[DEAD_ENDS.md #27]`), tagged lower priority than demand `S_DISK` expert reads (`IOSQE_ASYNC` without `IO_DRAIN`). Even if delayed `2–4 ms` by a Wayland expert read, it completes **`10–25 ms` BEFORE Layer 47 finishes** (and if still pending at Layer 47, Core 0 simply skips injection for that token—`0 µs` stall!).
  - **DiskANN (#4, Rejected):** Fires **`8–15` sequential rounds (`32–60` random `4 KiB` reads)** *after* Layer 47 finishes (`0%` overlap with GPU compute!). Each hop suffers `0.6–2.0 ms` HoL blocking behind queued Wayland expert reads (`6–18 ms` critical-path stall/query!).

### 2.2 Persistent 256-Token-Chunked KV Cartridge Layout & Zero-Requantization Load Path
```text
On-Disk KV Cartridge File (O_RDONLY | O_DIRECT, 4 KiB-Aligned, Immutable Base + Append-Only Delta):
  [4 KiB Header]       : magic, model_sha256, kv_profile (K3V3/K4V3), fwht_sign_seed, total_tokens,
                         num_chunks (256-tok each), visits_mask (6 or 8), crc32c_manifest
  [16 MiB Anchor]      : 128 FP16 sink tokens + 384 FP16 recent tokens (bit-exact Battle #4 guard)
  [Optional 160 MiB]   : 40-visit x 1,024-tok FP16 local ring snapshot (for instant 0-compute mid-chat resume;
                         OMITTED on static repo-prefix cartridges where user prompt re-warms 1,024 local ring in ~0.4 s!)
  [Chunk 0 .. N-1]     : Each 256-tok chunk = EXACTLY 4 x P=64 bit-planed TurboQuant pages [battle-04/verdict-card.yaml]:
                           Sub-stream A (Visits 0..5): 1,200 KiB (K3V3) or 1,392 KiB (K4V3) [exact 4 KiB multiple!]
                           Sub-stream B (Visits 6..7):   400 KiB (K3V3) or   464 KiB (K4V3) [exact 4 KiB multiple!]
                         Total @ 264,192 tok (1,032 chunks): 1.591 GiB (K3V3) / 1.843 GiB (K4V3) [+160 MiB if local saved].

Direct Deserialization Pipeline (0 Re-Rotation, 0 Re-Quantization, 0 Extra DDR4):
  NVMe (O_DIRECT io_uring QD=16, 4.5 GB/s) -> 128 MiB Double-Buffered Vulkan Staging Ring (<1.6% TTM GTT [DEAD_ENDS #19])
     -> Q_PROMO H2D (11.5 GB/s, compute-copy vs SDMA [DEAD_ENDS #8]) -> Bidirectional 2 MiB VRAM Arena [DEAD_ENDS #38]
        * Sub-stream A -> Visits 0..5 2 MiB slab chain; Sub-stream B -> Independent Visits 6..7 2 MiB slab chain [DEAD_ENDS #41]!
  Wall Time @ 264k: ~0.40-0.50 s total (vs. ~210-240 s full 264k prefill = 450x-550x project-switch speedup!).
```

### 2.3 TBW-Safe Cartridge Flush Rules (Protecting Consumer NVMe Endurance)
1. **Immutable Content-Addressed Base Cartridges (`chmod 0444`):** Repo/doc prefixes are written **once** (`1.59–1.84 GiB` sequential `O_DIRECT`, Write Amplification `~1.0`), deduplicated by `(model_sha256, kv_profile, prefix_token_hash)`.
2. **Append-Only Delta Commits (Zero In-Place Rewrites):** Interactive turns NEVER rewrite the base file. Flush ONLY on explicit `/save`, session close, or when **`>= 4,096` new tokens (`16` chunks = `25–29 MiB`) AND `>= 60 s`** have elapsed since last flush—appending only new 256-tok chunks via `O_DIRECT` + atomic 4 KiB header update (`fdatasync` + double-buffered header slots A/B for power-loss safety).
3. **Hard Daily Write Budget:** `100k` generated tokens/day = **`~0.70 GiB/day` (`~0.25 TB/year` = `< 0.04%/yr` of a 600 TBW consumer SSD)**, with `0 MiB` Linux `Dirty:` page-cache spikes on 16 GB DDR4.

### 2.4 Hot-Swappable Multi-LoRA Skill Bank Load Path (`~4.6 ms` Prompt-Boundary Swap)
- Read-only `14.5 MiB` FP16 skill file (`r = 16` Q/K/V/O + all 24 FP16 routers) loads via `O_DIRECT` `io_uring` into the `0.12 GiB` DDR4 LRU skill cache (`~3.3 ms` cold NVMe; `~0 ms` warm RAM hit) → pumps through `128 MiB` staging ring (`~1.3 ms` PCIe) into a fixed `16–32 MiB` VRAM BDA LoRA slot strictly at the prompt/submit boundary (`[DEAD_ENDS.md #21]`). Zero base-weight modification, zero ERT invalidation, zero Wayland frame drop.

---

## 3. Linux / Firmware Risk Audit

| Risk / Failure Mode | Concrete Mechanism | Mandatory Mitigation & Fallback Behavior |
| :--- | :--- | :--- |
| **1. Single-NVMe NAND HoL Blocking (`[GUIDE §7, §9.4]`)** | Mixing multi-hop `4 KiB` DiskANN reads with `4.273 / 7.832 MiB` Wayland cold-expert reads inflates 4 KiB p99 from `60 µs` to `2.5+ ms` per hop (`6–18 ms` unhideable stall). | **REJECT DiskANN**; run KV Cartridges & LoRA strictly at session/prompt boundaries (`0` decode contention); gate deferred TF-Engram to `<= 1` pre-Layer-0 `O_DIRECT` read/tok with zero-stall soft skip if uncompleted by Layer 47. |
| **2. Consumer SSD TBW Burnout & Power-Loss Cartridge Corruption** | Auto-saving full `1.84 GiB` cartridges every few turns burns `> 100 TB/yr` and causes `Dirty:` page-cache OOM on 16 GB DDR4; crashes mid-header corrupt project memory. | Enforce `O_DIRECT` immutable base + append-only `>= 4,096`-tok / `>= 60 s` delta flush + **A/B 4 KiB ping-pong manifest headers with CRC32C**; on CRC mismatch, roll back cleanly to last valid `256`-tok chunk boundary. |
| **3. Stale 40-Visit Local Ring Buffer After Cartridge Load (`[GROUND_TRUTH.md §2]`)** | Loading only the 8 global visits leaves the 40 local 1,024-tok sliding-window FP16 rings zeroed, corrupting output quality for the next 1,024 tokens. | Include optional **`160 MiB` local-ring tail** (`+35 ms` NVMe) for mid-chat instant resume, OR automatically run a `~0.4 s` `1,024`-token tail warm-prefill when resuming a static repo-prefix cartridge. |
| **4. 16 GB DDR4 OOM / Swap Under PQ Index Bloat (`[GROUND_TRUTH.md §1]`)** | Adding a `1.53–3.20 GiB` DiskANN PQ table on top of Headless 4-Pass `10.67 GiB` `MAP_HUGETLB` pool drops free DDR4 below `0.5 GiB` → Linux `oom-killer`. | Enforce hard **`<= 0.36 GiB` total Battle #6 DDR4 budget** (`0.12 GiB` LoRA cache + `0.24 GiB` deferred TF-Engram filter), keeping `>= 3.19 GiB` free Headless / `>= 5.22 GiB` free Wayland (`0` swap). |
| **5. Wayland 4-Pass Core-Lock Breach From Archival FP16 Dense (`[DEAD_ENDS.md #11, #41]`)** | Adding `+1.144 GiB` FP16 Attn+LM Head drops Wayland 4-Pass NVFP4 VRAM to `299` slots (`1,329 < 1,536` core floor), triggering 3× NVMe re-read thrashing. | **HARD REJECT Archival FP16/MXFP8 Dense Layers**; keep native `1.09 GiB` `PINNED_STATIC` dense weights (`Q8` LM head + native NVFP4/MXFP8 attn + FP16 routers/rank-64 gates). |
| **6. Cartridge Format / FWHT Seed Mismatch Silent Garbage** | Loading a `K3/V3` cartridge into a `K4/V3` kernel or with a different randomized FWHT sign seed produces silent attention garbage (`PPL > 100`). | Mandatory 4 KiB cartridge header check validating `(model_sha256, kv_profile, fwht_sign_seed, page_layout_ver)` before DMA; reject mismatched cartridges cleanly with an actionable error. |

---

## 4. Falsifiable Systems Benchmark (Single-NVMe HoL / Cartridge Load / TBW / LoRA Swap)

Run this 4-test falsification suite on the exact **RX 7600 + Ryzen 5 5600X + 16 GB DDR4 + Single PCIe 4.0 NVMe** CachyOS box (`[GUIDE §9.1, §9.4]`):

### Test 1: Single-NVMe HoL Contention Audit (Wayland Cold Experts vs. DiskANN 10-Hop vs. TF-Engram 1-Read) (`[GUIDE §9.4]`)
- **Method:** On `/dev/nvme0n1`, run a background Wayland cold-expert `O_DIRECT` `io_uring` stream (`4.273 / 7.832 MiB` reads at `250–400 MB/s` burst rate matching 264k Wayland misses) concurrently with:
  - **Arm A (DiskANN proxy):** `10` sequential dependent rounds × `QD = 4` random `4 KiB` `O_DIRECT` reads (`40` reads/query).
  - **Arm B (TF-Engram proxy):** `1` async `8 KiB` `O_DIRECT` read fired `15 ms` ahead of deadline.
- **Instrumentation:** `iostat -xz 1 /dev/nvme0n1` + `bpftrace` per-request `block_rq_issue`/`block_rq_complete` latency histogram segmented by `bytes <= 16384` vs. `bytes >= 4481024`.
- **Pass/Fail Threshold:** Confirms Arm A (`10`-hop DiskANN) suffers **`>= 4–10 ms` p95 unhideable query latency** under concurrent `4.273 MiB` expert traffic (falsifying DiskANN on single-NVMe Wayland), while Arm B (`1`-read TF-Engram) completes within the `15 ms` overlap window on **`>= 99%`** of tokens with **`<= 2%`** latency regression on concurrent `4.273 MiB` expert p95.

### Test 2: 264k Bit-Planed KV Cartridge Direct-Load & Bit-Exact Resume Gate (`[battle-04/verdict-card.yaml]`)
- **Method:** Serialize a full `264,192`-token `K4/V3` (`1.843 GiB` + `160 MiB` local-ring tail = `2.00 GiB`) cartridge with separate Visits `0..5` / `6..7` 4 KiB-aligned `256`-token chunks to NVMe (`O_DIRECT`), drop caches (`echo 3 > /proc/sys/vm/drop_caches`), and stream via `io_uring` `QD=16` → `128 MiB` Vulkan staging ring → Bidirectional 2 MiB VRAM Arena.
- **Instrumentation:** `/proc/meminfo` (`Cached:`, `Dirty:`, `SwapFree:`), wall-clock timer, and SHA-256 comparison of VRAM KV slabs + next-token logits against live-prefilled reference.
- **Pass/Fail Threshold:** Full 264k load completes in **`<= 0.65 s`** (**`>= 350×` faster** than 264k prefill), `Cached` & `Dirty` delta **`< 16 MiB`**, **`0` `vkAllocateMemory` calls**, **`0.000` KL / bit-exact logit match** on resumed token `264,193`, and downward `3 → 2` load skips Visits `6..7` saving `25%` load time.

### Test 3: Consumer NVMe TBW & Append-Only Delta Flush Audit
- **Method:** Simulate a `100,000`-token coding session (`4,096`-tok / `60 s` append-only flush rule) reading `nvme smart-log /dev/nvme0n1` (`data_units_written`) and `/sys/block/nvme0n1/stat` before/after, plus inject `SIGKILL` mid-flush to test A/B header CRC32C recovery.
- **Pass/Fail Threshold:** Total physical host bytes written **`<= 1.0 GiB`** per `100k` tokens (Write Amplification **`<= 1.3×`** vs. `~180 GiB` under naive full-rewrite), `0` `Dirty:` spikes `> 32 MiB`, and `100%` clean A/B rollback on `SIGKILL`.

### Test 4: `14.5 MiB` Multi-LoRA Skill Hot-Swap Latency & Wayland Frame Safety
- **Method:** Cold-swap `10` distinct `14.5 MiB` FP16 Attention+Router LoRAs via `O_DIRECT` `io_uring` → `0.12 GiB` DDR4 cache → `128 MiB` staging ring → VRAM BDA slot at prompt boundaries under live KDE Plasma 6 Wayland.
- **Pass/Fail Threshold:** Cold NVMe swap **`<= 8 ms`**, warm DDR4 swap **`<= 2 ms`**, **`0` dropped 60 Hz KWin frames (`> 16.6 ms`)**, **`0` ERT invalidations**, and **`0` VRAM slot leaks**.
