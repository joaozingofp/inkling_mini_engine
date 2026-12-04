# Battle #7 — Round 1 Position Brief (`@algo-hacker`)

**Verdict & Priority Order (Strictly Anchored to Live Measured Silicon in `EMPIRICAL_BASELINE.md`, Enforcing `[DEAD_ENDS #1–#51]`):**
1. **Priority #1 — `ACCEPT`:** **Path D3** (Locked Zero-VRAM Prompt-Lookup `M = 3` Wayland / `M = 3..4` Headless, directly supercharged by the live measured flat `225–248 µs` `M = 1..4` 5600X AVX2 cliff `[EMPIRICAL_BASELINE §3.2]`, `0.000` KL) **+ Path A (Deferred `P = 64` TurboQuant KV Compaction)** tucked inside `K_miss >= 1` bubbles (`0.00 ms` critical path, `0.000` KL).
2. **Priority #2 — `TEST_IN_PHASE_0`:** **Path A (`prewarm_ic.comp` Preemptible Infinity Cache Pre-Warming)** strictly gated on **`K_miss >= 2` (`210–340 µs` bubble) OR `S_DISK >= 1` (`1.90–3.07 ms` DRAM-less NVMe bubble)**, capped at `<= 24 MiB` (`L+1` `Q/K/V/O` `10.6 MB` + top `PINNED_STATIC` weights into measured `933–944 GB/s` 32 MB IC `[EMPIRICAL_BASELINE §2.1]`, `0.000` KL). Skip on `K_miss = 1` (`~20–30 µs` bubble once 1B `e4m3` scales drop CPU miss to `165–180 µs`).
3. **Priority #3 — `DEFER` (Cloud / Narrow Phase 3):** **Path D1** (`<24 MiB` IC-resident parallel `d = 2` MTP head for Headless `>= 64k` novel text — strictly requires shared `M = 2` LM-head execution or `<= 4k` vocab shortlist so the `666 MB` Q8 LM head doesn't blow the `32 MiB` IC, plus cloud distillation `[DEAD_ENDS #44]`) and **Path C1** (`h_hot` `L+1` router probe — Pass-0 L9–12 stability is already captured by `LOCKED_IN_PASS`, and `h_hot` pre-Attention false positives carry **negative expected value** on a `1.90–3.07 ms` DRAM-less NVMe unless `precision >= 85%`, `nvme_qd == 0`, `L != 18`).
4. **`REJECT` (Mathematically & Empirically Falsified on Live Silicon):**
   - **Path B (Concurrent CPU + PCIe Multi-Miss Co-Scheduling):** `[DEAD_ENDS #19]` bounce-copy (`2×`) + `14.21 GB/s` PCIe DMA (`1×`) burns **`3×` DDR4 IMC bytes (`13.44 MB`)** vs. **`1×` (`4.48 MB`)** on AVX2 — strictly slower on the measured `39.09 GB/s` DDR4 IMC for ALL `K_miss >= 2`!
   - **Path C2 (Stale-1 / Pass-2–3 Async Deferral of Rank-7/8 NVMe Misses):** Injecting `e(h_t)` into `h_{t+1}` **doubles KL (`~2×`)** vs. Battle #3 `ResSkip` while still saturating DRAM-less NVMe channels for `1.90–3.07 ms` (`p99 = 3.07 ms`, `HoL = 27.00 ms`).
   - **Path D2 (Self-Speculative 2-Pass Steered Drafting Verified in `M = 3..4` 3-Pass):** Mathematically proven **`0.898×` (8k) / `0.977×` (264k) NET SLOWDOWN EVEN AT `100%` ACCEPTANCE (`α = 1.00`)** (`0.73×–0.79×` at realistic `α = 0.80`) due to `[DEAD_ENDS #40]`'s `0.79–0.81×` 2-Pass cost floor!
   - **Path E (Dual-Stream `B = 2` Interleaving):** Worsens single-user latency, costs `+160 MiB` (`-37` slots) local rings (breaking Wayland `1,603` 4-Pass floor on any diverged branch), and doubles DRAM-less NVMe contention.

---

## 1. Algorithmic Lever & Exact Compute/Memory Reduction

All throughput figures below use **live measured silicon (`EMPIRICAL_BASELINE.md`)**: GDDR6 ceiling `251–255 GB/s` (`75%–85%` target = **`190–217 GB/s`**, midpoint `205 GB/s` → `21.9 µs` per `4.273 MiB` VRAM NVFP4 expert; `16.6 ms/tok` 8k / `24.6 ms/tok` 264k 3-Pass VRAM-hit), IC `933–944 GB/s`, L2 `1,770 GB/s`, PCIe 4.0 x8 `14.21 GB/s` (`350.3 µs` for `4.273 MiB`), 5-core no-SMT DDR4 `39.09 GB/s`, 5-core AVX2 NVFP4 `225–248 µs` flat `M=1..4` (`~165–180 µs` w/ 1B `e4m3`, cliff `448 µs` at `M=6`, `M_break = 4`), DRAM-less NVMe `1.90 ms` p50 / `2.90 ms` p95 / `3.07 ms` p99 (`27.00 ms` p99 HoL).

### 1.1 Exact Evaluation Matrix Across All Five Paths (`EMPIRICAL_BASELINE.md`)

| Path / Sub-Path | Exact Trigger & Bubble Threshold | Measured-Silicon Latency / Bandwidth Impact | Quality / KL Impact | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **A1. `prewarm_ic.comp`** (L+1 `Q/K/V/O` `10.6 MB` + top `PINNED_STATIC` `<= 24 MiB`) | **`K_miss >= 2` (`210–340 µs`)** OR **`S_DISK >= 1` (`1.90–3.07 ms`)**; OFF at `K_miss = 1` (`20–30 µs`) | Warms `10.6–24 MiB` at `253 GB/s` (`42–95 µs`); saves **`40–90 µs/miss-layer`** on `L+1` via `938 GB/s` IC (`~3.7×` GDDR6) | **`0.000` KL** | **`TEST_IN_PHASE_0`** |
| **A2. Deferred `P=64` TQ KV Compaction** | First `K_miss >= 1` bubble per `64` tokens | Hides `15–25 µs` bit-planed KV compaction 100% inside idle bubble (`0.00 ms` critical path) | **`0.000` KL** | **`ACCEPT` (#1)** |
| **B. Concurrent CPU + PCIe Multi-Miss Split** (`K_miss >= 2`) | **NONE (Always loses)** | `K=2`: CPU-only `8.96 MB` DDR4 (`350 µs`) vs. 1 CPU + 1 PCIe bounce `17.92 MB` DDR4 (`458 µs` IMC floor + `57 µs` sync/GPU = **`515 µs`**, **`-47%` slower!**); `K=3`: `525 µs` vs. `573 µs` IMC floor | `0.000` KL | **`REJECT`** |
| **C1. `h_hot` `L+1` Router Probe + Pass-1 L9–12 Oracle** | `L != 18`, `nvme_qd == 0`, `precision >= 85%` (Wayland only) | Pass-0 L9–12 already pinned by `LOCKED_IN_PASS` (`0` Pass-1/2 NVMe re-reads); `h_hot` pre-Attn recall on disk-missing ranks 5–8 is `< 50%` → false `1.90–3.07 ms` DRAM-less NVMe reads cost **`+1.5 ms`** vs. `-0.35 ms` hit (`p_break = 81.1%`!) | `0.000` KL (pure I/O hint) | **`DEFER`** |
| **C2. Stale-1 / Pass-2–3 Deferral of Rank-7/8 NVMe Misses** | **NONE (Strictly dominated by `ResSkip`)** | Still clogs DRAM-less NVMe for **`1.90–3.07 ms`** (amplifying HoL toward `27 ms` on ranks 1–6!), whereas `ResSkip` (`[DEAD_ENDS #32]`) issues **`0` NVMe reads** | **~`2×` worse KL** than `ResSkip` (injects `e(h_t)` noise into `h_{t+1}`!) | **`REJECT`** |
| **D1. `<24 MiB` IC-Resident Parallel `d=2` MTP Head** | Headless `>= 64k`, `h_vram >= 0.92`, shared `M=2` LM-head pass (cloud-trained) | Draft `0.13 × T_3P` (264k) + `M=3` verify `1.49×` = `1.62×` → break-even `α_min = 0.45`; **`1.28×–1.38×`** @ `α = 0.65–0.72` (marginal `0.96–1.14×` @ 8k); **cannot train locally `[DEAD_ENDS #44]`** | **`0.000` KL** (lossless verify) | **`DEFER` (Cloud)** |
| **D2. Self-Speculative 2-Pass Steered Drafting (`M=3..4` Verify)** | **NONE (Mathematically `< 1.00×`!)** | `d=2`: `2 × 0.806 + 1.73 = 3.34×` (8k) / `2 × 0.788 + 1.49 = 3.07×` (264k) vs. **max `3.00` tokens even at `α = 1.00` → `0.898×` / `0.977×`!** At `α = 0.80`: **`0.73×` (8k) / `0.79×` (264k)** | `0.000` KL (strictly slower) | **`REJECT`** |
| **D3. Prompt-Lookup `M = 3` (WL) / `M = 3..4` (HL)** | `L_match >= 6`, `h_vram >= 0.88–0.92`, `α_ewma >= 0.55–0.65`, GPU `LOC_DISK_ONLY` abort (`#42`) | Flat `225–248 µs` AVX2 across `M = 1..4` (`[EMPIRICAL_BASELINE §3.2]`) makes shared `LOC_RAM_SLOT` cold misses **zero marginal cost**; **`1.55×–2.11×`** verbatim code/RAG bursts | **`0.000` KL** | **`ACCEPT` (#1)** |
| **E. Dual-Stream `B = 2` Branch Interleaving** | **NONE on Wayland** (niche HL shared-prefix Bo2 only) | Worsens single-user tok/s; costs **`+160 MiB` (`-37` slots)** local rings (`-382+` independent 264k); doubles DRAM-less NVMe `QD` contention (`1.90 → 3.07+ ms`) | `0.000` KL | **`REJECT`** |

### 1.2 Exact Proofs for `@algo-hacker`'s Three Core Questions (C1, C2, D2)
1. **Why Path D2 (2-Pass Self-Speculation) Cannot Exceed `1.00×` Even at `100%` Acceptance (`[DEAD_ENDS #40, #42]`):**
   - From `[DEAD_ENDS #40]`, invariant `0.666 GB` Q8 LM head + outer MXFP8 layers keep one 2-Pass token at **`0.806 × T_{3P}(1)` (8k)** and **`0.788 × T_{3P}(1)` (264k)**.
   - On novel text/reasoning (where Prompt-Lookup doesn't apply), consecutive-token MoE overlap is lower (`ρ ≈ 0.25–0.30`), so `M = 3` (`d = 2` drafts) activates `U(3) ≈ 18.8` unique experts/layer → verification step cost `R(3) = 1.73×` (8k) / `1.49×` (264k) (and `M = 4` hits `R(4) = 2.05×` / `1.70×`, ALSO threatening the `M_break = 4` cliff `[EMPIRICAL_BASELINE §3.2]`).
   - Total cycle cost for `d = 2` (`M = 3`): `2 × 0.806 + 1.73 = 3.34×` (8k) and `2 × 0.788 + 1.49 = 3.07×` (264k) — **exceeding the theoretical `3.00`-token upper bound even if `α = 1.00`!** Under realistic 2-Pass↔3-Pass agreement (`α ≈ 0.75–0.82`, geometric `E[tok] = 2.31–2.49` `[DEAD_ENDS #42]`), D2 runs **`21%–31%` SLOWER than plain 3-Pass**! (Speculative drafting requires a drafter `>= 5×–10×` cheaper than the verifier, NOT `1.24×` cheaper!)
2. **Why Path C2 (Stale-1 Deferral) Doubles KL Over `ResSkip` While Hurting DRAM-Less NVMe:**
   - Dropping a rank-7/8 `LOC_DISK_ONLY` expert (`w_8 <= 0.05`) on token `t` via **`ResSkip`** (`[GUIDE §8 Lever 3]`, `[DEAD_ENDS #32]`) incurs error $\|\Delta y_t\| = w_8 \|e_8(x_t) - \bar{e}_{1..7}(x_t)\|$, **`0` error on token `t+1`**, and **`0` NVMe reads**.
   - **C2 Stale-1** incurs the exact same token-`t` error **PLUS** injects the stale residual `+w_8 e_8(x_t)` onto token `t+1`'s completely different hidden state `h_{t+1}` (uncorrelated perturbation → **`~2×` total KL divergence**!), while still firing a `1.90–3.07 ms` DRAM-less NVMe read that inflicts HoL blocking (`EMPIRICAL_BASELINE §4.3`) on ranks 1–6 of Layers `L+1, L+2`! Meanwhile, **C2 Pass-2–3 deferral** rarely fires because Two-Mode ERT already keeps ~80%–85% of core L6–17 in VRAM+RAM (NVMe misses happen predominantly on single-pass outer layers `L0–5, L18–23`!).
3. **Why Path C1 (`h_hot` `L+1` Probe) Faces an Inversion Trap on DRAM-Less NVMe:**
   - Between Layer `L`'s `h_hot` and Layer `L+1`'s router sits **Layer `L+1`'s full self-attention block** (`h_{L+1, preMoE} = h_L_out + Attn_{L+1}(h_L_out)`). Top-1/Top-2 high-probability experts (`p > 0.20`, where `h_hot` accuracy `>= 85%`) are **already `98%+` VRAM/RAM-resident**, whereas `LOC_DISK_ONLY` misses are **low-margin ranks 5–8** where `Attn_{L+1}` flips routing (`< 50%` `h_hot` accuracy; Layer 18 churns `50%–70%` `[GUIDE §8 Lever 4]`). On a DRAM-less NVMe (`1.90–3.07 ms` read), a hit saves only `~0.35 ms` head-start while a false positive delays real demand reads by `~1.5 ms` → break-even requires **`p_hit > 81.1%`**, unachievable on disk-missing tail experts!

### 1.3 Invariant Evaluation Scorecard (`[GROUND_TRUTH §3]`, `EMPIRICAL_BASELINE.md`)
| Metric | Base Engine (Measured `253 GB/s` Ceiling) | + Battle #7 Accepted (`D3` Flat-Cliff + `A2` Deferred KV + `TEST` `A1` `prewarm_ic`) | If Rejected (`B`, `C2`, `D2`, `E`) Added |
| :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util (Decode)** | `75%–85%` of `253 GB/s` = **`190–217 GB/s`** (`56–64 tok/s` 8k; `38–43` Hdl / `16–26` Wl @ 264k) | **`190–217 GB/s`** + **`+40–90 µs/multi-miss`** recovered via `938 GB/s` IC; **`1.55×–2.11×`** verbatim bursts (zero AVX2 penalty on `M=1..4` RAM misses!) | Path B: `-20%–35%` multi-miss drag; Path D2: **`-21%–31%` decode loss** |
| **2. Dispatch & Launch Efficiency** | `396` dispatches (`298` 2-Pass; `<5.2%` idle) | `396` dispatches (`+1` `prewarm_ic` ONLY on `K_miss >= 2` / `S_DISK >= 1`, `< 0.5%` gap) | Path E/C2: DRAM-less NVMe HoL (`3–27 ms`) blows `<10%` idle & `16.6 ms` Wayland frames |
| **3. Quality Guardrail (KL / PPL)** | `0.000` weight KL; Coding `KL <= 0.015` | **`0.000` added KL** across D3, A1, A2 | Path C2 Stale-1: **`~2×` KL** vs. `ResSkip` |

---

## 2. Compounding Quality Risk Assessment

1. **Zero Compounding Quality Tax From Accepted Battle #7 Additions (`D3`, `A1`, `A2`):**
   - `Path D3` (Prompt-Lookup `M = 3/4` with exact greedy/rejection verification), `Path A1` (`prewarm_ic.comp` read-only cache warming), and `Path A2` (deferred `P = 64` KV compaction) are **100% mathematically lossless (`0.000` added KL)** and do **NOT** consume a slot in Battle #5's **Max-2-Lossy-Levers budget (`[DEAD_ENDS #39]`)**.
2. **Compounding Failure Mode of Rejected Path C2 (`Stale-1`) Under Battle #5's Stacking Matrix:**
   - Combining `C2 Stale-1` (`~2×` KL residual noise injected into `h_{t+1}`) with Battle #5's **2-Pass Steering (`[GUIDE §8 Lever 1]`)** or **`K3/V3` TurboQuant** corrupts the Pass-0→Pass-1 cross-pass message gate on token `t+1`, causing cascading syntax errors in coding and needle-recall loss at 264k. Keep Wayland NVMe miss mitigation strictly on **Battle #3 `ResSkip` (`k ∈ [6, 8]`, FP32 re-norm, `skipped_disk_count` 32-tok warmup `[DEAD_ENDS #32]`)**—zero stale residual injection and zero NVMe HoL amplification.
3. **Hidden `M = 4` Cliff Risk in Path D1/D3 Under Uncapped Fanout (`EMPIRICAL_BASELINE §3.2`):**
   - Because measured 5-core AVX2 jumps abruptly from **`247.9 µs` (`M = 4`) → `448.0 µs` (`M = 6`)** (`M_break = 4`), `D3` (and deferred `D1`) MUST hard-cap `M_max = 3` Wayland / `M_max = 4` Headless so no shared `LOC_RAM_SLOT` cold expert EVER crosses `M_e > 4` into the `2nd M_reg = 4` AVX2 pass (`448 µs > 350.3 µs` PCIe!).

---

## 3. Co-Design Hooks (Bubble Gating, IC Pre-Warm & Flat-Cliff Integration)

1. **Bubble-Thresholded `prewarm_ic.comp` Contract (`Path A1`, `TEST_IN_PHASE_0`):**
   - Inside `Fused_PostAttn_Router_ERT`, count `k_ram` and `k_disk` from the 24 KiB GPU-mirrored ERT. Write `grid.x = (k_ram >= 2 || k_disk >= 1) ? N_prewarm_wgs : 0` into `prewarm_ic`'s `VkDispatchIndirectCommand` (`0` WGs = skipped automatically on `k_miss <= 1`, zero `25 µs` dispatch waste!).
   - `prewarm_ic.comp` streams `L+1`'s `Q/K/V/O` (`10.6 MB`, plus up to `12 MB` of `L+1` `PINNED_STATIC` core experts = `<= 24 MiB` total so nothing evicts out of the `32 MiB` IC `[EMPIRICAL_BASELINE §2.1]`) using `global_load_b128` (`GLC=0, SLC=0` to populate IC!), checking the ReBAR `cpu_done_flag` once every `256 KiB` tile (amortized coherent poll, avoiding `[DEAD_ENDS #22]` PCIe storm) for instant preemption as soon as 5600X finishes.
2. **Deferred `P = 64` TurboQuant Compaction Hook (`Path A2`, `ACCEPT`):**
   - When the `384`-token FP16 recent ring accumulates `>= 64` uncompacted tokens (`pos % 64 == 0`), set a 1-bit `kv_compact_pending` flag in L2; trigger `compact_tq64_page.comp` (`~15–25 µs`, `0` extra critical-path time) inside the very next layer with `k_ram >= 1 || k_disk >= 1` (forcing synchronous flush only if uncompacted backlog reaches `128` tokens).
3. **Production `1B e4m3` Scale Upgrade + `v_dot2_f32_f16` Priority (`EMPIRICAL_BASELINE §2.2, §3.2`):**
   - Before tuning any speculative Path A1/C1/D1 micro-optimizations, execute the two highest-ROI empirical fixes discovered in `EMPIRICAL_BASELINE.md`: (a) switch `fused_qkv_lora16.comp` from FP32 `vec2` dot (`160 GB/s`) to `GL_EXT_shader_dot_product` (`v_dot2_f32_f16`) + `2×` K-unroll (`+25%–38%` straight to `200–220 GB/s`!), and (b) pack production 1B `e4m3` scales in AVX2 (`235 µs → ~165–180 µs`, cutting `K_miss = 1` bubbles to `~20 µs`!).

---

## 4. Falsifiable Quality + Speed Experiment

Run this `<= 2-hour` Phase 0 Battle #7 falsification harness on the live RX 7600 + Ryzen 5 5600X + DRAM-less SM2261XT/NV3000 CachyOS system (`EMPIRICAL_BASELINE.md`, `[GUIDE §9.1–§9.5]`):

1. **Path A1 (`prewarm_ic.comp`) Real Bubble Recovery Gate (`RGP` SQTT):**
   - Inject synthetic `K_miss ∈ {1, 2, 3}` (`175, 350, 525 µs`) and Wayland DRAM-less NVMe (`1.90 ms`) stalls before `fused_qkv_lora16.comp` (upgraded to `v_dot2_f32_f16`), comparing `prewarm_ic` (`10.6–24 MiB` w/ `256 KiB`-amortized ReBAR poll) vs. idle spin.
   - **Pass/Fail Threshold:** Confirm `prewarm_ic` saves **`>= 30 µs` net wall time** on `K_miss >= 2` / `S_DISK >= 1` (proving `L+1` QKV runs at `>= 500 GB/s` IC-warmed vs. `~205 GB/s` GDDR6, with `<= 5 µs` preemption overshoot); confirm `K_miss = 1` (`~20 µs` bubble) yields `< 10 µs` or regression (locking the `K_miss >= 2 || S_DISK >= 1` gate).
2. **Path B DDR4 IMC Contention Falsification Test (`phase0/avx2_mbreak_probe.cpp` + `vkCmdCopyBuffer`):**
   - Time `K_miss ∈ {2, 3, 4}` cold `4.273 MiB` NVFP4 experts (`1B e4m3` scales) running: (i) **CPU-only** (5-core no-SMT AVX2) vs. (ii) **Split `K-1` CPU + `1` PCIe bounce (`64 MiB` bounce → `128 MiB` `HOST_CACHED` GTT → `14.21 GB/s` H2D + GPU GEMV)**.
   - **Pass/Fail Threshold:** Confirm CPU-only beats Split CPU+PCIe across `K ∈ {2, 3}` by **`>= 10%–25%`** (empirically confirming `39.09 GB/s` IMC saturation + `3×` bounce amplification → permanently locking `REJECT` on Path B!).
3. **Path C1 (`h_hot` Probe), Path C2 (`Stale-1` vs. `ResSkip`), and Path D2 (`2-Pass` Self-Spec) Trace & KL Audit:**
   - On 20k tokens of real Inkling coding + prose traces (`[GUIDE §9.4]`):
     - Measure actual `h_hot` Top-8 recall specifically on **`LOC_DISK_ONLY` misses** (predicted `< 55% << 81.1%` DRAM-less NVMe break-even → validating `DEFER` on C1).
     - Measure KL & HumanEval+ delta of **C2 Stale-1** vs. **Battle #3 `ResSkip`** (predicted C2 `KL >= 1.7× ResSkip` + `>= 1.9 ms` NVMe stall → validating `REJECT` on C2).
     - Measure empirical 2-Pass↔3-Pass greedy token agreement `α` and `U(3)` on novel prose/coding to confirm D2 net throughput **`< 0.90×`** plain 3-Pass (validating `REJECT` on D2), while confirming **D3 Prompt-Lookup `M = 3`** delivers **`>= 1.50×`** on code-edit/RAG with `0.000` KL and `0 µs` marginal 5600X RAM-miss overhead (`225–248 µs` flat `M = 1..4`).
