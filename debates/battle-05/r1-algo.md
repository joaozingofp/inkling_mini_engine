# Battle #5 (Final Battle) — Round 1 Position Brief (`@algo-hacker`)

**Verdict:** On top of Battle #1–#4's locked `0.000`-weight-KL base engine (`63–71 tok/s` @ 8k, `43–48 tok/s` Headless / `18–26 tok/s` Wayland @ 264k `[battle-01`–`battle-04]`):
1. **Runtime Stacking Matrix (`ACCEPT` with Hard Task Profiles & Max-2-Lossy-Levers Rule `[DEAD_ENDS #39]`):** Lock **session-scoped Pass-Counter Vector Steering** (`2/3/4-pass`, `[GUIDE §8 Lever 1]` — strictly **downward-only `3 → 2`** mid-session to prevent unpopulated Pass-2 global KV!), **per-token Residency-Aware Tail-Expert Skipping** (`ResSkip`, `k ∈ [6, 8]` + `skipped_disk_count` `[DEAD_ENDS #32]`, `[GUIDE §8 Lever 3]`), and **opt-in `>=128k` Quest 4-bit BBox Top-25%** (`[battle-04/verdict-card.yaml]`). Stacking `2-Pass + ResSkip` hits **`95–108 tok/s` stock (`110+ tok/s` w/ Lever 5 OC) at 8k** (`[DEAD_ENDS #11]`) and **`62–71 tok/s` Headless VRAM-hit at 264k** on prose, while strictly gating Coding, Hard Reasoning, and 264k NIAH to `<= 1` mild approximation (`K4/V3 + 3-Pass`).
2. **Zero-VRAM Prompt-Lookup N-Gram Verification (`ACCEPT` — Strictly Gated, `0.000` KL `[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`):** Cap at **`M = 3` (`K = 2` drafts) Wayland / `M = 3–4` Headless** via pre-recorded indirect `CB_VERIFY_M3` using Battle #1's `M < 20` tiny-GEMM + 5600X AVX2 cold fallback and an **intra-step `LOC_DISK_ONLY` draft-drop abort**. Amortizing `3.20 GB` of dense+KV reads at 264k drops `M = 3` break-even acceptance to **`α_min = 0.33`** (`1.91×–2.11×` speedup at `α ≥ 0.90`; `1.67×–1.85×` at 8k, `α_min = 0.45`).
3. **Silicon Tuning vs. Offline Moonshots (`[GUIDE §3 Idea 9, §8 Levers 5 & 6]`):**
   - **Lever 5 (Physical Silicon Wall Tuning): `ACCEPT`** (`+4.4%–6.7%` GDDR6 `300–307 GB/s`, `+15%–30%` 5600X DDR4 AVX2, `0.000` KL) — strictly gated by a **monotonic GB/s + CRC32 GDDR6 EDC/ECC retry audit**.
   - **Lever 6 (Domain Expert Pruning `128 → 77` + QLoRA): `DEFER`** (cloud-only optional specialization; **mathematically falsify** `[GUIDE §8 Lever 6]`'s "fits 100% in 8 GB VRAM" claim at locked 4.5-bpw: `8.79 GiB > 4.66 GiB` Headless / `2.81 GiB` Wayland VRAM `[DEAD_ENDS #11, #38]`!).
   - **Idea 9 ("Sticky-Expert" Router LoRA): `DEFER`** (requires cloud full-graph backprop, risks code syntax-transition inertia, low marginal ROI over our `96.4%` Headless 8k / `0%` NVMe engine; test zero-training `ResSkip` + tiny VRAM-affinity logit bias `β` first).

---

## 1. Algorithmic Lever & Exact Compute/Memory Reduction

### 1.1 Exact Stacked Byte & Tok/s Ceilings (`288 GB/s` Stock / `305 GB/s` OC @ `82%` = `236 / 250 GB/s`)
Base 3-pass active bytes (`battle-01`–`battle-04`, `[DEAD_ENDS #11]`): **`3.16 GB`** weights (`1.84 GB` MoE + `1.32 GB` dense/attn) + **`0.24 GB`** 8k KV (`3.40 GB/tok`) or **`1.88 GB`** 264k `K3/V3` KV (`5.04 GB/tok`) or **`2.15 GB`** 264k `K4/V3` KV (`5.31 GB/tok`).

- **Lever 1 (2-Pass Steering `48 → 36` visits, `[GUIDE §8 Lever 1]`):** Cuts weights `-25%` (`3.16 → 2.37 GB`), cuts global KV `-25%` (`K3/V3`: `1.591 → 1.193 GiB`, freeing **`+407 MiB` = `+95` NVFP4 VRAM slots**; `K4/V3`: `1.843 → 1.382 GiB`, **`+110` slots**), cuts dispatches `396 → 298/tok` (`6` Wayland submits), and delivers **`+33%` decode AND `+33%` prefill** (cutting both linear and quadratic global attention FLOPs).
- **Lever 3 (`ResSkip`, `k_eff ≈ 6.3`, `[GUIDE §8 Lever 3]`, `[DEAD_ENDS #32]`):** Cuts MoE bytes (`1.84 GB`) by `~21%` (`-0.39 GB` @ 3-pass / `-0.29 GB` @ 2-pass = `+13%` VRAM-hit alone), AND superlinearly eliminates **`40%–65%` of Wayland NVMe misses** (`+30%–40%` Wayland 264k tok/s!).
- **Allowed vs. Forbidden Stacking Safety Matrix (Enforcing `[DEAD_ENDS #39]` Max-2-Lossy-Levers Rule):**

| Task Profile | KV Format (`battle-04`) | Pass Count (`Lever 1`) | `ResSkip` (`Lever 3`) | Quest Top-25% (`>=128k`) | `8k` VRAM-Hit (Stock / OC) | `264k` Headless VRAM-Hit / Wayland | Max Compounded KL / Quality Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Coding / Refactoring** | **`K4/V3`** (`1.843 GiB`) | **3-Pass** (`48` visits) | **OFF** *(or disk-only `w<0.04`)* | **FORBIDDEN** | `69 / 73 tok/s` | `44 / 21–28 tok/s` | `KL <= 0.015`, HumanEval+ drop `<= 0.8%` |
| **2. Hard Multi-Hop Reasoning / Math** | **`K4/V3`** | **3-Pass** *(opt **4-Pass** `+1`)* | **FORBIDDEN** (`k=8` strict) | **FORBIDDEN** | `69` (`55` @ 4p) | `44` (`35` @ 4p) / `19` | `KL <= 0.012`, MATH-500 drop `<= 0.5%` |
| **3. 264k NIAH / RAG / Exact Recall** | **`K4/V3`** (`>=128k`) | **3-Pass** *(2-Pass FORBIDDEN)* | **Disk-only `w<0.04`** | **FORBIDDEN** (`[DEAD_ENDS #39]`) | `69 / 73 tok/s` | `44 / 21–28 tok/s` | **`>= 95%` 264k 4-needle NIAH** |
| **4A. Long-Form Prose (Fast)** | **`K3/V3`** (`1.193 GiB` @ 2p) | **2-Pass** (`+95` VRAM slots) | **Disk `w<0.07` / RAM `w<0.05`** | **FORBIDDEN** w/ 2-Pass | **`104 / 111 tok/s`** | **`68 / 32–44 tok/s`** | `KL <= 0.05`, `ΔPPL <= +0.50` |
| **4B. `>=128k` Fast-Skim / Summary** | **`K3/V3`** (`1.591 GiB`) | **3-Pass** | **Disk-only `w<0.06`** | **OPT-IN (`+33 MiB`)** | N/A (`<128k`) | **`62 / 28–38 tok/s`** | `>= 92%` NIAH, `KL <= 0.04` |
| **FORBIDDEN COMBOS** | `K3/V3` + **2-Pass** + **Quest** (or `+` `k=6` on Coding/Math) | **Upward `2 → 3` mid-context** (unpopulated Pass-2 KV!) | Blind `k=6` w/o `skipped_disk_count` | Centroids (`[DEAD_ENDS #39]`) | — | — | **HARD BAN (non-linear collapse)** |

### 1.2 Zero-VRAM Prompt-Lookup (N-Gram) Verification Math (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`)
For `M = K + 1` tokens verified in parallel (`128` experts/layer, Top-8):
- **Unique-Expert Union $U(M)$:** Uniform worst-case $128(1 - (1 - 8/128)^M)$ = **`8.0 / 15.5 / 22.5 / 29.1`** (`M = 1, 2, 3, 4`). On verbatim code/JSON/RAG spans (~`40%` consecutive-token expert overlap): **`8.0 / 12.8 / 17.1 / 21.0`** unique experts/layer (`1.00× / 1.60× / 2.14× / 2.63×` MoE weights).
- **Crucial 264k Amortization Effect:** Dense weights (`1.32 GB`) + KV cache (`0.24 GB` @ 8k; `1.88 GB` @ 264k `K3/V3`) are **read ONCE and amortized `M×` across all `M` tokens**! Step byte ratio $R(M) = (B_{\text{fixed}} + \frac{U(M)}{8} B_{\text{moe}}) / (B_{\text{fixed}} + B_{\text{moe}})$ and expected tokens $E[\text{tok}] = \frac{1 - \alpha^M}{1 - \alpha}$:

| Verify Width `M` (`K` drafts) | Unique Experts $U(M)$ (40% overlap / Unif) | `8k` Step Ratio $R(M)$ | `8k` Min Accept $\alpha_{\min}$ | `8k` Speedup (@ $\alpha=0.90$ / `1.0`) | `264k` Step Ratio $R(M)$ | `264k` Min Accept $\alpha_{\min}$ | `264k` Speedup (@ $\alpha=0.90$ / `1.0`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M = 2` (`K=1`)** | `12.8` / `15.5` | `1.32×` / `1.51×` | `0.32` / `0.51` | `1.44×` / `1.52×` | `1.22×` / `1.34×` | `0.22` / `0.34` | `1.56×` / `1.64×` |
| **`M = 3` (`K=2`) *(LOCK)*** | `17.1` / `22.5` | **`1.62×`** / `1.98×` | **`0.45`** / `0.62` | **`1.67×` / `1.85×`** | **`1.42×`** / `1.66×` | **`0.33`** / `0.48` | **`1.91×` / `2.11×`** |
| **`M = 4` (`K=3`) *(Headless opt)*** | `21.0` / `29.1` | `1.88×` / `2.43×` | `0.52` / `0.73` | `1.83×` / `2.13×` | `1.60×` / `1.96×` | `0.40` / `0.56` | `2.15×` / `2.50×` |

- **Exact `(h, α)` Cold-Miss Break-Even Surface (`[DEAD_ENDS #5]`):** At `M = 3`, `17.1` unique experts × `48` visits = `+437` extra expert lookups/step. With VRAM hit rate $h$: extra miss time $\Delta T_{\text{miss}} = 437(1 - h) \cdot T_{\text{miss}}$ (`T_miss ≈ 145 µs` Headless DDR4; `~400–600 µs` Wayland RAM+NVMe mix). For net speedup at $\alpha = 0.90$, break-even requires **`h >= 0.88` Headless** (set gate **`h >= 0.92`**, naturally satisfied at 8k–64k!) and **`h >= 0.95` Wayland** + **mandatory intra-step `LOC_DISK_ONLY` draft-drop abort** (if any draft token hits NVMe, drop draft tokens immediately and finish `M = 1`, preventing `1.0–2.0 ms` speculative NVMe stalls!).

### 1.3 Silicon Tuning (`Lever 5`) vs. Offline Moonshots (`Lever 6` & `Idea 9`) True-Size Audit
- **Lever 5 (Silicon Wall Tuning, `[GUIDE §8 Lever 5]`):** RX 7600 GDDR6 `2,250 → 2,350–2,400 MHz` = **`300.8–307.2 GB/s` (`+4.4%–6.7%` universal decode)** + core undervolt (sustains `2.55–2.65 GHz` across 2-min 264k prefill) + 5600X DDR4 XMP `3200–3600` / 1:1 `FCLK` (`36–42 GB/s`, **`+15%–30%` faster cold-expert AVX2**: NVFP4 `155 → ~120 µs`, MXFP8 `270 → ~210 µs`) at **`0.000` KL**.
- **Lever 6 (Domain Pruning `128 → 77` Experts + QLoRA, `[GUIDE §8 Lever 6]`):** At true locked 4.5-bpw / MXFP8 sizes (`[DEAD_ENDS #11]`), `40%` pruning (`1,848` experts) still requires `1,540 × 4.273 MiB (6.43 GiB) + 308 × 7.832 MiB (2.36 GiB)` = **`8.79 GiB`**, which **STILL EXCEEDS** Battle #4's exact `4.66 GiB` Headless (`2.81 GiB` Wayland) 264k VRAM expert budget (`[DEAD_ENDS #38]`) by `+4.13–5.98 GiB`! Reaching `[GUIDE §8 Lever 6]`'s `5.0–5.5 GB` 100%-in-VRAM claim forces stacking **~2.5-bit lossy re-quantization** on top of **40% expert deletion**—and QLoRA healing a 16B–26B 48-visit model cannot run locally in 8 GB VRAM / 16 GB RAM. **Verdict: `DEFER` (cloud-only offline specialization).**
- **Idea 9 (Sticky-Expert Router LoRA $\mathcal{L}_{\text{sticky}} = \lambda \sum_t \|S_t - S_{t-1}\|_2$, `[GUIDE §3 Idea 9]`):** Full-graph backprop through 48 virtual visits cannot run locally in 8 GB / 16 GB; Headless 8k already achieves `96.4%` core VRAM residency and `0%` NVMe (`battle-04/verdict-card.yaml`); and forcing temporal smoothness hurts abrupt syntax transitions in code. **Verdict: `DEFER` (cloud research only; test zero-training `ResSkip` + tiny VRAM-affinity logit bias `β ∈ [0.05, 0.12]` first).**

### 1.4 Invariant Evaluation Scorecard (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
| Metric | Base Engine (`battle-01`–`04`) | + Lever 5 (OC) + Lever 7 (Lookup) | + Full Prose Stack (Levers 1, 3, 5, 7) |
| :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util (Decode)** | `78%–85%` of `288 GB/s` (`63–71` @ 8k; `43–48` @ 264k) | `78%–85%` of **`300–307 GB/s`** (`+5–7%` base; **`1.67×–2.11×`** verbatim code/RAG bursts) | **`95–111+ tok/s`** @ 8k; **`65–75 tok/s`** Headless / **`34–46 tok/s`** Wayland @ 264k |
| **2. Dispatch & Launch Efficiency** | `396` dispatches/tok (`<5.2%` idle gap) | `396` dispatches per `M=3` step (**`132–150` dispatches/accepted tok!**) | **`298` dispatches/tok** (`6` Wayland submits; `<4%` idle gap) |
| **3. Quality Guardrail (PPL / KL)** | `0.000` weight KL; `<= 0.015` (`K4/V3`) / `0.025` (`K3/V3`) | **`0.000` added KL** (OC CRC-verified + lossless N-gram verification) | Coding/Math/NIAH strictly `<= 0.015` KL (`>=95%` NIAH); Prose `<= 0.05` KL (`ΔPPL <= +0.50`) |

---

## 2. Compounding Quality Risk Assessment

1. **The Mid-Session `2-Pass → 3-Pass` Unpopulated Global KV Hazard (`[GUIDE §8 Lever 1]`):**
   - *Failure Mode:* Dynamically toggling `2-Pass` (`6` global KV layers) upward to `3-Pass` (`8` global KV layers) mid-conversation leaves Pass 2's 2 global layers with **empty KV caches for all prior tokens**, causing catastrophic attention hallucination (`PPL → ∞`)!
   - *Hard Rule:* Lock `pass_count ∈ {2, 3, 4}` **before prefill** per session; permit ONLY **downward `3-Pass → 2-Pass`** transitions mid-session (dropping Pass 2's 2 global layers cleanly at a submit boundary to immediately reclaim `+95–110` NVFP4 VRAM slots!).
2. **Non-Linear Degradation Across Stacked Approximations (`[DEAD_ENDS #39]`):**
   - *Failure Mode:* Combining `2-Pass Steering` + `K3/V3` + `Quest Top-25%` + aggressive `ResSkip` (`k = 6`) degrades multi-hop math/coding non-linearly (dropping 25% of core reasoning depth + 75% of distant KV pages + 25% of specialized syntax experts simultaneously).
   - *Hard Rule:* Enforce the **Task Profile Matrix (§1.1)** strictly in the engine CLI/API (`--profile coding|reasoning|niah|prose|skim`). Never auto-enable `2-Pass` or `Quest` on Coding/Math/NIAH.
3. **GDDR6 Silent EDC/ECC Retry Slowdown & Bit-Flip Corruption (`Lever 5`, `[GUIDE §8 Lever 5]`):**
   - *Failure Mode:* Pushing RX 7600 GDDR6 past silicon margin (`>2,375–2,400 MHz`) triggers hardware EDC bus retries before hard-crashing—silently *lowering* effective GB/s and risking uncorrected bit flips inside quantized KV norms or FP16 routers.
   - *Hard Rule:* Mandatory 10-minute sustained thermal bandwidth + CRC32 verification gate before locking OC clocks, with `-25 MHz` safety derating.
4. **Sticky-Expert Inertia (`Idea 9`) & Domain-Pruning Catastrophic Forgetting (`Lever 6`):**
   - *Failure Mode:* $\mathcal{L}_{\text{sticky}}$ penalizes sharp expert switches between consecutive code syntax tokens (`struct` → `{` → `uint32_t`), degrading `pass@1`; pruning 40% of experts + 2.5-bit compression causes `+1.5–4.0` off-domain PPL collapse. Both remain `DEFER`red.

---

## 3. Co-Design Hooks (Indirect Dispatch, Tiny-GEMM & Silicon Safety Contracts)

1. **Pre-Recorded `CB_VERIFY_M3` Indirect Command Buffer + Intra-Step NVMe Abort (`[GUIDE §8 Lever 7]`, `[battle-02/verdict-card.yaml]`):**
   - Pre-record one verification indirect command buffer (`CB_VERIFY_M3`, `396` dispatches, exact same 6-layer Wayland block chunks `<< 16.6 ms` `[DEAD_ENDS #22]`).
   - Host CPU runs a `<= 5 µs`, `0`-VRAM suffix-hash N-gram matcher over the prompt ring (`min_match >= 5` tokens). When entry gates pass (`h >= 0.92` Headless / `>= 0.95` Wayland, `α_ewma >= 0.55`), submit `CB_VERIFY_M3` (`M = 3`, `K = 2` drafts).
   - Inside `Fused_PostAttn_Router_ERT`, group the `M = 3` tokens' active VRAM experts by `expert_id`: route `M_e = 1` experts to Wave32 NVFP4 GEMV (`<=48` VGPRs) and `M_e ∈ {2, 3, 4}` shared experts to Battle #1's **register-tiled `M < 20` non-WMMA tiny-GEMM (`16(N)×4(M)`, `<=72` VGPRs, `0` LDS, reading shared weights ONCE!)**. Route rare `LOC_RAM_SLOT` misses (`M_e <= 4 < M_break`) to 5-core 5600X AVX2 (`battle-03/verdict-card.yaml`).
   - **NVMe Draft-Drop Abort:** If any draft token (`m > 0`) triggers a `LOC_DISK_ONLY` miss on Wayland, set `active_M = 1` in `M_REBAR` immediately (zero speculative NVMe `io_uring` reads!) and roll remaining layers at `M = 1` via `vkCmdDispatchIndirect`.
2. **Downward-Only Pass-Steering Waterline Reclaim (`[GUIDE §8 Lever 1]`, `[battle-04/verdict-card.yaml]`):**
   - Pre-record `CB_2PASS` (`298` dispatches, `6` Wayland blocks), `CB_3PASS` (`396`, `8` blocks), and `CB_4PASS` (`494`, `10` blocks). On downward `3 → 2` transition at a submit boundary (`[DEAD_ENDS #21]`), release Pass 2's 2 global KV super-block streams (`+407–472 MiB`) straight back to the Bidirectional 2 MiB VRAM Arena (`+95–110` NVFP4 slots).
3. **Zero-Training VRAM-Affinity Logit Bias Hook (Optional Idea-9 Proxy):**
   - Expose a single push constant `vram_affinity_beta` (`default = 0.0`) inside `Fused_PostAttn_Router_ERT` (`logit[e] += beta` if `ERT[e] & LOC_VRAM_SLOT`) to test empirically whether tiny `β ∈ [0.05, 0.10]` yields Idea-9-style locality on Wayland with `0` training and `KL <= 0.01`.
4. **Boot-Time Silicon OverDrive Guardrail (`Lever 5`):**
   - Gate `amdgpu.ppfeaturemask=0xffffffff` GDDR6 OC behind a 60-second startup roofline + CRC32 sanity check; auto-revert to `2,250 MHz` stock if measured GB/s regresses (EDC retry detected) or `CRC != 0`.

---

## 4. Falsifiable Quality + Speed Experiment

Run this `<= 3-hour` Phase 0 final-layer falsification suite on the RX 7600 + Ryzen 5 5600X CachyOS system (`[GUIDE §9.1–§9.5]`):

1. **Stacking Safety Matrix Quality Gate (`[GROUND_TRUTH §3 #3]`):**
   - Evaluate all 5 profiles (§1.1) against native 3-pass FP16/K4V3 reference on: WikiText-2, 164 HumanEval+ coding tasks, 200 MATH-500 problems, and 4-needle 264k RULER/NIAH.
   - **Pass/Fail Thresholds:**
     - Coding/Math/NIAH profiles (`K4/V3 + 3-Pass`): `KL <= 0.015`, HumanEval+/MATH drop `<= 0.8%`, 264k NIAH **`>= 95%`**.
     - Prose Fast (`K3/V3 + 2-Pass + ResSkip`): `KL <= 0.05`, `ΔPPL <= +0.50`, achieving **`>= 95 tok/s`** at 8k (`>= 105 tok/s` w/ Lever 5 OC) and **`>= 60 tok/s`** Headless / **`>= 30 tok/s`** Wayland at 264k.
     - Verify `0-training vram_affinity_beta ∈ {0.0, 0.05, 0.10, 0.15}`: reject immediately if `KL > 0.015` or HumanEval+ drops `> 0.5%`.
2. **Zero-VRAM Prompt-Lookup `(h, α)` & Unique-Expert Union Benchmark (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`):**
   - Replay real 50k-token C++/Rust code-editing and 200k RAG traces across `M ∈ {1, 2, 3, 4}` on BOTH 8k and 264k contexts (Headless + Wayland), measuring empirical unique-expert union $U(M)$, acceptance rate $\alpha$, `CB_VERIFY_M3` wall time, and Wayland NVMe abort rate.
   - **Pass/Fail Thresholds:** Empirical `M = 3` achieves **`>= 1.45×`** net tok/s speedup on code-edit/RAG spans (`>= 1.70×` at 264k) with **`0.000` KL** (bit-exact output vs. `M = 1`), **`<= 2%` worst-case regression** on novel prose (matcher bypass), and **`0`** speculative NVMe reads on Wayland.
3. **GDDR6 EDC/ECC Retry & DDR4 XMP Thermal Stability Audit (`Lever 5`, `[GUIDE §8 Lever 5, §9.1]`):**
   - Sweep RX 7600 GDDR6 `{2250, 2300, 2350, 2375, 2400, 2425} MHz` + undervolt during a 15-minute sustained `M_chunk = 8,192` prefill + 264k decode CRC32 streaming loop; benchmark 5600X AVX2 `4.273 MiB` NVFP4 cold miss at stock JEDEC vs. XMP `3200–3600` 1:1 `FCLK`.
   - **Pass/Fail Thresholds:** Lock the highest GDDR6 clock (`-25 MHz` safety margin) that shows **strictly monotonic GB/s increase (`>= +4.5%` over `2,250 MHz`)**, **`0` CRC32 mismatches**, **`0` `dmesg` `amdgpu` resets**, and **`>= +15%`** faster 5600X AVX2 cold-expert latency under XMP 1:1 `FCLK`.
