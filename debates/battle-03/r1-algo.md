# Battle #3 — Round 1 Position Brief (`@algo-hacker`)

**Verdict:** Across BOTH Wayland Desktop (`2.95 GiB` VRAM + `6.00 GiB` RAM, `37.3%` NVMe spill) and Headless TTY (`4.80 GiB` VRAM + `9.80 GiB` RAM, `100%` in-memory), the winning 3-tier architecture combines:
1. **Pure `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED`) into CPU-only `MAP_HUGETLB` 2 MB huge-pages** (`[GUIDE §7]`, `[DEAD_ENDS #19]`) — rejecting both `mmap`/`mlock` (HotPin) and Hybrid `mmap`-prefill due to synchronous page-fault stalls and 16 GB DDR4 page-cache/swap thrashing;
2. **Dual-Threshold Cold-Expert Crossover (`M_break = 5–7` for `4.273 MiB` NVFP4; `M_break = 10–13` for `7.832 MiB` MXFP8)** routing `M <= M_break` misses to **5600X AVX2 (4–5 pinned cores in DDR4) + `9.2 KB` FP32 ReBAR WC partials** (`[GUIDE §3 Idea 6]`, `[DEAD_ENDS #3, #25]`) while decoupling async VRAM promotion onto the submit-boundary staging ring (`[DEAD_ENDS #21]`);
3. **Value-Density Dual-Slab Residency (`heat × loop_mult × miss_cost / size_MiB`) + Hard `6.41 GiB` Core Lock (L6–17) + Residency-Aware Tail-Expert Skipping (`k ∈ [6, 8]`, `[GUIDE §8 Lever 3]`) + Stratified L9–12 Pass-0 Prefetch / L18 Churn Firewall (`[GUIDE §8 Lever 4]`)** — eliminating `40%–65%` of Wayland Desktop NVMe misses at lower KL cost than blind skipping and `0` 3× prefill NVMe re-reads.

---

## 1. Algorithmic Lever & Exact Compute/Memory Reduction

### 1.1 Backing Store & RAM Pool Path (`[GUIDE §7]`, `[DEAD_ENDS #19]`)
- **Winner: Pure `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED`) into CPU-only `MAP_HUGETLB` 2 MB huge-pages** (4 KiB-aligned dual-slab file: `4.273 MiB` NVFP4 L0–19 + `7.832 MiB` MXFP8 L20–23 = `14.60 GiB` `[DEAD_ENDS #11]`, `[battle-01/verdict-card.yaml]`).
- **Why `mmap` + `mlock` + `madvise(MADV_DONTNEED)` (HotPin) Fails:**
  - Major page faults block AVX2 worker threads synchronously (`~0.9–2.0 ms/miss`), destroying overlap with `S_VRAM` GPU compute (`~100–140 µs` window) and breaking asynchronous **Lever 4 (Loop-Stability + `L → L+1` Prefetch)** (`[GUIDE §8 Lever 4]`).
  - Under Wayland Desktop (`3.20 GiB` OS/KWin + `6.00 GiB` RAM pool + `1.22 GiB` embed/runtime = `10.42 GiB`, only `5.58 GiB` free `[battle-02/verdict-card.yaml]`), scanning `5.65 GiB` of cold experts via `mmap` inflates kernel page cache faster than `MADV_DONTNEED` reclaims, pushing 16 GB DDR4 into `kswapd`/swap latency cliffs (`[GUIDE §7]`).
- **Why Hybrid (`mmap` Prefill + `O_DIRECT` Decode) Fails:** Mixing buffered `mmap` and `O_DIRECT` on the same backing file triggers Linux inode cache invalidation overhead (`filemap_write_and_wait_range`) AND floods `5.65 GiB` into page cache during `M_chunk = 8,192` prefill (`[DEAD_ENDS #14]`), wiping out the Wayland desktop headroom right before decode begins. Sequential `io_uring` `O_DIRECT` at queue depth `16–32` already saturates PCIe 4.0 NVMe (`3.5–5.5 GB/s`, `~100–156 ms` per `547 MiB` NVFP4 layer) with `0 MiB` page-cache bloat.
- **Headless TTY (`100%` In-Memory, `0%` NVMe):** `4.80 GiB` VRAM + `9.80 GiB` CPU-only `MAP_HUGETLB` (`4.18 GiB` free RAM `[battle-02/verdict-card.yaml]`) loads all 3,072 experts once via `O_DIRECT`/`io_uring` at startup → **0 runtime NVMe I/O across both 8k–264k decode and prefill**.

### 1.2 Exact Cold-Expert Crossover (`M_break`): 5600X AVX2 vs. Staging-Ring PCIe H2D
Accounting for **Ryzen 5 5600X 6C/12T core contention** (`[GROUND_TRUTH §1]`): reserve **1 physical core** for `io_uring` CQE/Vulkan submit/ReBAR poll + KDE Wayland compositor, leaving **4–5 physical cores (`8–10` threads)** for AVX2 (`~34 GB/s` sustained dual-channel DDR4 bandwidth desktop / `~38 GB/s` headless; `~200 GFLOPs` realistic FP32 AVX2+FMA throughput after `vpshufb` `e2m1`/MXFP8 unpack).

- **Single SwiGLU Expert Work (`[GROUND_TRUTH §2]`):** $7.963\text{M}$ params → $15.925\text{ MFLOPs/token}$.
- **5600X AVX2 DDR4 Wall Time (Read Weight Once + Reuse Across `M` Tokens + `10 µs` ReBAR `4.6 KB` in / `9.2 KB` FP32 out `[DEAD_ENDS #25]`):**
  - **NVFP4 (`4.273 MiB = 4.48 MB`):** $T_{\text{CPU, NVFP4}}(M) \approx \max(132,\ 80 M) + 10\text{ }\mu\text{s}$ (`142 µs` @ `M=1`; `170 µs` @ `M=2`; `330 µs` @ `M=4`; `490 µs` @ `M=6`).
  - **MXFP8 (`7.832 MiB = 8.21 MB`):** $T_{\text{CPU, MXFP8}}(M) \approx \max(241,\ 75 M) + 10\text{ }\mu\text{s}$ (`251 µs` @ `M=1..3`; `310 µs` @ `M=4`; `610 µs` @ `M=8`; `760 µs` @ `M=10`).
- **GPU Staging-Ring H2D + Execution Time (`[DEAD_ENDS #19]` CPU-only RAM → `64–128 MiB` Vulkan staging ring → `11.5 GB/s` effective PCIe 4.0 x8 `[GROUND_TRUTH §1]` → GPU GEMV/tiny-GEMM):**
  - **Crucial `[DEAD_ENDS #19]` Hidden Tax:** Because the `6.0–9.8 GiB` `MAP_HUGETLB` pool lives outside Vulkan GTT, copying into the `64–128 MiB` `HOST_VISIBLE` staging ring adds `~140–249 µs` DDR4 `vmovntdq`/`memcpy` unless pipelined in `256 KiB` chunks!
  - **NVFP4 (`4.48 MB`):** `390 µs` PCIe H2D + `19 µs` GPU + `16 µs` sync = **`425 µs`** (chunk-pipelined) to **`565 µs`** (serialized `memcpy`).
  - **MXFP8 (`8.21 MB`):** `714 µs` PCIe H2D + `34 µs` GPU + `17 µs` sync = **`765 µs`** (pipelined) to **`1,020 µs`** (serialized).
- **Exact Dual-Slab Break-Even Thresholds:**
  - **`M_break(NVFP4) = 5–7 tokens/expert`** (`M = 1` decode: **CPU wins `3.0×–4.0×`**, even with 3 simultaneous RAM misses `396 µs` vs. `1,170 µs` PCIe!).
  - **`M_break(MXFP8) = 10–13 tokens/expert`** (`M = 1` decode: **CPU wins `3.0×–4.1×`**!).
  - **Prefill Co-Execution Bonus (`M_chunk = 8,192`, `B = 512`, `[DEAD_ENDS #14]`):** Route skewed non-VRAM prefill tail experts with `M <= M_break` directly to the 5600X AVX2 pool in parallel with GPU WMMA (`M >= 20`) / GPU tiny-GEMM (`M < 20`), saving PCIe staging bandwidth on low-token tail experts!
  - **Critical-Path / Promotion Decoupling (`[DEAD_ENDS #21]`):** Even when a cold `M = 1` expert qualifies for VRAM promotion, **always execute it on 5600X AVX2 immediately for Layer `L`'s critical path (`142/251 µs`)** while `Q_PROMO` asynchronously copies it through the staging ring into the `34–68 MiB` VRAM promo buffer for commit at the next submit boundary (`[DEAD_ENDS #21]`).

### 1.3 Value-Density Tiering + Algorithmic Miss-Elimination Levers
Textbook LRU/LFU ignores two Inkling-specific mathematical facts: **(a) dual-slab byte asymmetry** (`MXFP8` is `1.833×` larger than `NVFP4`) and **(b) 3× loop-core execution asymmetry** (L6–17 execute 3× vs. 1× for outer layers `[GROUND_TRUTH §2]`).

- **Exact Value-Density Eviction Metric:**
  $$\text{Score}(e) = \frac{\text{Heat}(e) \times \text{LoopMult}(e) \times T_{\text{miss}}(e)}{\text{SizeMiB}(e)}$$
  - Core NVFP4 (`L6–17`, `3×`, `142 µs` RAM / `1,050 µs` NVMe, `4.273 MiB`): **`99.7 µs/MiB`** (RAM) / **`737 µs/MiB`** (NVMe).
  - Outer NVFP4 (`L0–5, 18–19`, `1×`, `4.273 MiB`): **`33.2 µs/MiB`** (RAM) / **`246 µs/MiB`** (NVMe) — **`3.0×` lower**.
  - MXFP8 (`L20–23`, `1×`, `251 µs` RAM / `1,900 µs` NVMe, `7.832 MiB`): **`32.0 µs/MiB`** (RAM) / **`243 µs/MiB`** (NVMe) — **`3.1×` lower**.
  - **Policy Result:**
    - **Headless TTY 264k (`4.80 GiB` VRAM + `9.80 GiB` RAM):** Allocate ~`95–100%` of VRAM slots (`~1,150` NVFP4) to core layers 6–17 (`74.9%` core in VRAM) + hottest outer NVFP4; keep MXFP8 L20–23 in RAM unless an MXFP8 hub expert exceeds **`>3.1×` heat** of the coldest VRAM core expert.
    - **Wayland Desktop 264k (`2.95 GiB` VRAM + `6.00 GiB` RAM):** **Hard-lock 100% of all 12 core layers 6–17 (`6.41 GiB` `[DEAD_ENDS #11]`)** across VRAM (`2.95 GiB` = `706` hottest core) + RAM (`3.46 GiB` = remaining `830` core) → **guarantees ZERO 3× NVMe re-reads on BOTH decode and `M_chunk = 8,192` prefill (`[GUIDE §7 Rule 4]`)!** Partition the remaining `2.54 GiB` RAM into: `1.44 GiB` (`345` hot outer NVFP4) + `0.97 GiB` (`127` hot MXFP8) + **`128 MiB` dedicated transient `io_uring` NVMe ring** (`~16–30` slots so incoming disk misses NEVER evict locked core layers!). Total in-memory = **`2,008` experts (`65.4% > 60%` oMLX knee `[GUIDE §7]`)**.

- **Four Stacked Algorithmic Multipliers on Top of the 3-Tier ERT:**

| Algorithmic Lever | Exact I/O, VRAM & Throughput Reduction | Mechanism & Source |
| :--- | :--- | :--- |
| **1. Residency-Aware Tail-Expert Skipping (`k ∈ [6, 8]`)** | Eliminates **`40%–65%` of Wayland Desktop NVMe misses** (`1.0–2.0 ms` each) + **`+20%–35%` decode** at **lower KL** than blind `k=6` | `Fused_PostAttn_Router_ERT` keeps ALL `LOC_VRAM_SLOT` rank 7–8 experts; skips `LOC_RAM_SLOT` only if `p_cum >= 0.94 & w < 0.05`; skips **`LOC_DISK_ONLY`** if `p_cum >= 0.90 & w < 0.07` (`k >= 6` hard floor, FP32 re-norm) (`[GUIDE §8 Lever 3]`) |
| **2. Pass-Counter 2-Pass Steering (`48 → 36` visits)** | Frees **`+368 MiB` VRAM** at 264k (`1.45 → 1.09 GiB` TQ 3-bit KV) = **`+86` VRAM NVFP4 slots** (Wayland core VRAM `46.0% → 51.6%`; Headless `74.9% → 80.5%`); **`-25%`** total expert misses & **`+33%`** decode/prefill | Toggleable per prompt (`pass_steer_alpha = -1`), selecting 6-block pre-recorded `CB_2PASS` (`[GUIDE §8 Lever 1]`, `[battle-02/verdict-card.yaml]`) |
| **3. Stratified L9–12 Pass-0 Prefetch + L18 Churn Firewall + 2-Hit Hysteresis** | Promotes Pass-0 `LOC_RAM_SLOT` hits on L9–12 (~90% pass-to-pass stability) into VRAM for **2 guaranteed hits (Pass 1 & 2)**; prevents L18 (50–70% churn) thrash & 1-hit pinballing | Pass-0 L9–12 promo ticket into `34–68 MiB` promo ring (`[DEAD_ENDS #21]`); **hard-disable prefetch + `0.5×` heat gain on L18**; require `2-hit` TinyLFU filter + `Score(new) > 1.25 × Score(victim)` (`[GUIDE §8 Lever 4]`, `[GUIDE §7]`) |
| **4. Prefill Workspace Reclamation + ERT-Gated Prompt Lookup** | Reclaims **`128–160 MiB` (`+30–37` VRAM slots)** at `decode_enter`; **`1.3×–2.0×`** burst decode on code/RAG with `0` extra misses | Transiently borrow top 30–37 lowest-heat VRAM slots for `M_chunk = 8,192` residual/sort buffers (`[GUIDE §3 Idea 5]`); strictly gate 2–3 token N-gram verification on `100% LOC_VRAM_SLOT` (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`) |

### 1.4 Invariant Evaluation Scorecard (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
| Metric | Headless 264k (`0%` NVMe) | Wayland Desktop 264k (`65.4%` RAM+VRAM + Residency-Aware Skip) |
| :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util (Decode)** | **78%–85%** (`43–49 tok/s` 3-pass VRAM-hit; **`32–42 tok/s`** w/ DDR4 misses; **`65–90+ tok/s`** w/ Levers 1 & 3) | **75%–82%** on VRAM hits; **`22–34 tok/s`** effective (vs. `10–15 tok/s` under `mmap`/blind-LRU NVMe thrash) |
| **2. Dispatch & Launch Efficiency** | **`396` dispatches/tok** (`298` w/ 2-pass), `1` submit (`<4.2%` idle gap `[battle-02/verdict-card.yaml]`) | **`396` dispatches/tok** (`298` w/ 2-pass), `6/8` submits (`<5.2%` idle gap, `0` dropped 60 Hz frames) |
| **3. Quality Guardrail (PPL / KL vs. Native)** | **`0.000` base KL** (`O_DIRECT` + AVX2 FP32 partials `[DEAD_ENDS #25]`) | **`0.000` base KL**; residency-aware skip (`k >= 6`) cuts KL by ~`30%–50%` vs. blind `k = 6` |

---

## 2. Compounding Quality Risk Assessment

I refuse to treat caching and skipping heuristics as automatically quality-free. Four concrete failure modes must be gated:

1. **Domain-Shift Starvation Under Residency-Aware Tail-Expert Skipping (`[GUIDE §8 Lever 3]`):**
   - *Failure Mode:* On Wayland Desktop, if a user pivots mid-264k conversation from Rust kernel code to obscure legal/medical/math text, newly relevant experts start in `LOC_DISK_ONLY`. Skipping `LOC_DISK_ONLY` rank 7–8 experts (`w < 0.07`) during a domain transition suppresses rare specialized facts AND prevents those experts from accumulating heat to enter RAM/VRAM!
   - *Hard Mitigation:* Monitor a 16-token rolling `disk_miss_rate` in the host ERT scheduler. Whenever `disk_miss_rate > 30%` (domain shift detected), **automatically disable `LOC_DISK_ONLY` skipping for 32 tokens** (`k = 8` full fidelity) so the new domain's hot experts warm into RAM/VRAM cleanly. Always keep ranks 1–6 unconditionally (`k_min = 6`) and re-normalize kept softmax weights in **FP32**.
2. **Compounding Stack Interaction (Residency-Aware Skipping + 2-Pass Steering + TurboQuant 3-Bit KV):**
   - *Failure Mode:* Dropping a `LOC_DISK_ONLY` rank 7–8 expert *while* running 2-Pass Steering (`[GUIDE §8 Lever 1]`) and TurboQuant 3-bit KV (`[GUIDE §8 Lever 2]`) on hard multi-step coding or 264k multi-needle retrieval can cause silent variable-name hallucinations or missed rare API edge cases.
   - *Task-Profile Guardrail:*
     - **Coding / Hard Reasoning Profile:** Full 3-pass (no Lever 1), `LOC_DISK_ONLY` skip tightened to `p_cum >= 0.95 & w < 0.04` (only drops truly negligible `<4%` tails), `LOC_RAM_SLOT` skip OFF.
     - **Long-Form Prose / Summarization Profile:** 2-Pass Steering ON (`+86` VRAM slots), `LOC_DISK_ONLY` skip at `p_cum >= 0.90 & w < 0.07`, `LOC_RAM_SLOT` skip at `p_cum >= 0.94 & w < 0.05`.
3. **Speculative `L → L+1` Lookahead Prefetch Waste (Performance Risk, Zero Quality Risk):**
   - Predicting Layer `L+1` experts from pre-MoE hidden state `h_L` has **0.000 quality impact** (true Layer `L+1` FP16 router always selects active experts), but if precision falls below `< 50%` on turbulent layers (especially **Layer 18** with 50–70% churn `[GUIDE §8 Lever 4]`), wasted NVMe reads saturate IOPS and stall real `S_DISK` misses! **Rule:** Gate `L → L+1` NVMe prefetch strictly on `p_pred > 0.25`, disable completely on L18, and cap speculative NVMe queue depth at `<= 2` in-flight reads inside the `128 MiB` transient ring (strictly lower priority than demand `S_DISK` reads).
4. **Domain-Specific Expert Pruning + QLoRA Healing (`[GUIDE §8 Lever 6]`):**
   - Permanently pruning `128 → 72–80` experts eliminates Wayland NVMe spill (`~8.5 GiB` at 4.5 bpp; `~5.0–5.5 GiB` at 2–3 bit), **but** severely degrades out-of-domain recall (`ΔPPL > +1.5` off-domain). Keep strictly as an opt-in offline specialization, never the default general-purpose checkpoint.

---

## 3. Co-Design Hooks (ERT Layout, Shader Hooks & Host Scheduler Contracts)

1. **Extended 8-Byte Hot ERT (`24 KiB` in 5600X L1d + GPU-Mirrored ReBAR Copy, `[GUIDE §7]`, `[battle-02/verdict-card.yaml]`):**
   - Pack per-expert metadata into 8 bytes (`3,072 × 8 B = 24 KiB`): `flags` (`LOC_DISK_ONLY`, `LOC_RAM_SLOT`, `LOC_VRAM_SLOT`, `PINNED_STATIC`, `CORE_LOCKED`, `LOCKED_IN_PASS`, `IO_IN_FLIGHT`, `PROMO_PENDING`), `pass_mask` (3 bits for L6–17 passes 0/1/2), `vram_slot` (`int16`), `ram_slot` (`int16`), and `heat_q8` + `hit_streak` (2-bit TinyLFU filter for 2-hit hysteresis).
   - Sync ERT mutations from host → GPU mirror **strictly at submit boundaries** alongside `34–68 MiB` promo-ring commits (`[DEAD_ENDS #21]`).
2. **Tier-Aware Router Cutoff Push Constants in `Fused_PostAttn_Router_ERT` (`[battle-02/verdict-card.yaml]`):**
   - Pass 4 tiny push constants per submit: `(p_cum_ram, w_max_ram, p_cum_disk, w_max_disk)` (set to `(1.0, 0.0, 1.0, 0.0)` during 32-token domain-shift warmups or strict coding mode).
   - Shader checks `ERT[e].flags` directly in VRAM, drops qualifying `LOC_DISK_ONLY`/`LOC_RAM_SLOT` rank 7–8 tails *before* writing `miss_seqno`, and re-normalizes kept top-`k` weights in FP32.
3. **5600X Thread-Pinning & `M_break` Dispatch Contract (`[GROUND_TRUTH §1]`):**
   - Pin Core 0 (`threads 0,6`) to `io_uring` CQE + ReBAR mailbox poll + Vulkan submit (leaving OS/KWin breathing room on desktop); pin Cores 1–5 (`threads 1–5`, 5 cores headless / 4 cores desktop) to a persistent lock-free AVX2 cold-expert thread pool (`vpshufb` NVFP4 / MXFP8 GEMV → `9.2 KB` FP32 partial write to ReBAR WC + `_mm_sfence()` `[DEAD_ENDS #25]`).
   - During `M_chunk = 8,192` / `B = 512` prefill (`[DEAD_ENDS #14]`), partition non-VRAM experts into `M <= M_break` (`<=6` NVFP4 / `<=11` MXFP8) → 5600X AVX2 pool, and `M > M_break` → double-buffered `64–128 MiB` Vulkan staging ring H2D (`[DEAD_ENDS #19]`, empirically locked between compute-copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA `[DEAD_ENDS #8]`).
4. **Hard Core-Lock & Prefill Workspace Borrow Allocator (`[GUIDE §3 Idea 5, §7 Rule 4]`):**
   - Reserve `6.41 GiB` (`1,536` NVFP4 slots) split across VRAM + `MAP_HUGETLB` RAM with `CORE_LOCKED` flag so neither demand NVMe reads nor speculative prefetches can ever evict L6–17 to disk.
   - Reserve the top `30–37` lowest-heat VRAM slots (`128–160 MiB`) as a zero-alloc borrowable prefill workspace, reclaimed immediately into the decode LRU/Value-Density pool at `decode_enter`.
5. **Pass-0 L9–12 Promotion Queue & L18 Firewall (`[GUIDE §8 Lever 4]`):**
   - On Pass 0 of Layers 9–12, any `LOC_RAM_SLOT` hit automatically queues a high-priority promotion into the `34–68 MiB` submit-boundary promo ring (`[DEAD_ENDS #21]`) so Passes 1 and 2 hit `LOC_VRAM_SLOT`. Mask Layer 18 with `NO_SPEC_PREFETCH | HALF_HEAT_GAIN`.

---

## 4. Falsifiable Quality + Speed Experiment

Run this `<= 3-hour` Phase 0 trace-replay + hardware-I/O + quality falsification suite on the RX 7600 + Ryzen 5 5600X CachyOS machine (`[GUIDE §9.1, §9.4–§9.5]`):

### 4.1 Real Routing Trace Capture & Offline 3-Tier Simulator (`[GUIDE §9.4]`)
- Capture 48-visit Top-8 expert IDs + router softmax weights across **3 real 64k–264k workloads**: (a) multi-file C++/Rust coding session, (b) 200k technical documentation Q&A + domain-pivot test (code → math → prose), and (c) 264k long-form prose.
- Replay traces across **Wayland (`2.95 GiB` VRAM + `6.00 GiB` RAM)** and **Headless (`4.80 GiB` VRAM + `9.80 GiB` RAM)** comparing:
  1. `Baseline_LRU`: Uniform LRU, no core lock, no skip, no prefetch.
  2. `HotPin_mmap`: `mmap` + `imatrix` `mlock` + `madvise(MADV_DONTNEED)`.
  3. `Proposed_ERT`: Pure `O_DIRECT` + `io_uring`, `Value-Density` dual-slab, `6.41 GiB` Core Lock, L9–12 Pass-0 promo + L18 firewall + 2-hit hysteresis.
  4. `Proposed_ERT + ResSkip`: Adding Residency-Aware Tail-Expert Skipping (`k ∈ [6, 8]`, 32-tok domain-shift warmup).
- **Pass/Fail Thresholds:**
  - `Proposed_ERT` must achieve **`0`** 3× core-layer NVMe re-reads across all traces and cut total Wayland NVMe misses by **`>= 25%`** vs. `Baseline_LRU` (and prove L9–12 Pass-0 promotion achieves **`>= 80%`** Pass-1/2 hit rate while L18 firewall cuts L18 wasted prefetches by **`>= 60%`**).
  - `Proposed_ERT + ResSkip` must eliminate **`>= 40%`** of remaining Wayland NVMe misses vs. `Proposed_ERT`.

### 4.2 Hardware `M_break`, `O_DIRECT` vs. `mmap`, and Core-Contention Micro-Benchmark (`[GUIDE §9.1, §9.4]`)
- Sweep $M \in \{1, 2, 4, 6, 8, 10, 12, 16\}$ on real `4.273 MiB` NVFP4 and `7.832 MiB` MXFP8 experts under **live KDE Plasma 6 Wayland** (4 pinned AVX2 cores + 1 I/O core) vs. **Headless TTY** (5 pinned AVX2 cores), comparing 5600X AVX2 + `9.2 KB` FP32 ReBAR WC vs. `64–128 MiB` staging-ring H2D (compute-copy vs. SDMA `[DEAD_ENDS #8]`).
- Simultaneously measure `Cached:` / `SwapFree:` (`/proc/meminfo`) and `bpftrace` NVMe p95/p99 latency for `O_DIRECT` + `io_uring` vs. `mmap`/`mlock` over 10,000 cold reads (`[GUIDE §9.4]`).
- **Pass/Fail Thresholds:**
  - Lock empirical `M_break(NVFP4)` (predicted `5–7`) and `M_break(MXFP8)` (predicted `10–13`); `M = 1` AVX2 must beat staging-ring H2D by **`>= 2.5×`** (`<= 180 µs` NVFP4, `<= 290 µs` MXFP8).
  - `O_DIRECT` + `io_uring`: `Cached` delta **`< 16 MiB`**, `SwapFree` delta **`= 0 KiB`**, NVMe p95 **`< 1.3 ms`** (`4.273 MiB`), strictly outperforming `mmap`/`mlock` p99 tail and page-cache stability.

### 4.3 Quality Guardrail Evaluation (`[GROUND_TRUTH §3 #3]`, `[GUIDE §9.5 #3]`)
- Evaluate `Proposed_ERT + ResSkip` (both Coding and Prose profiles) vs. full `k = 8` native Path A reference on WikiText-2, 164 HumanEval+ coding tasks, 200 MATH-500 problems, and 128k/264k 4-needle NIAH (with domain-pivot prompts).
- **Hard Pass / Falsification Gates:**
  - Coding Profile (`3-pass`, `p_cum >= 0.95 & w < 0.04` disk-only): **KL `<= 0.015`**, **HumanEval+/MATH drop `<= 0.8%`**, **264k NIAH recall `>= 93%`**.
  - Prose Profile (`2-pass` + `TQ 3-bit KV` + `p_cum >= 0.90` disk / `0.94` RAM): **KL `<= 0.05`**, **`ΔPPL <= +0.50`**, and strictly **lower KL** than blind `k = 6` skipping.
  - **Falsification Trigger:** If `ResSkip` drops domain-pivot HumanEval+ by **`> 1.5%`** or NIAH recall by **`> 3%`** even with the 32-token warmup, tighten `w_max_disk` from `0.07 → 0.03` or disable skipping automatically on coding/retrieval sessions.
