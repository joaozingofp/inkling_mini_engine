# Battle #5 (Final Battle) — Round 1 Systems, Memory & I/O Position (`@systems-io-eng`)

## Executive Verdict: Lock Per-Prompt 2-Pass/ResSkip/Quest Stacking Matrix + Causality-Safe `M = 1 <-> 3` Prompt-Lookup + EDC-Verified OverDrive (Lever 5); DEFER Lever 6 Pruning & Idea 9 Sticky-LoRA

Building on Battle #1–#4's locked `0.000`-weight-KL base engine (`[battle-01]`–`[battle-04]` verdict cards; `63–71 tok/s` @ 8k, `43–48 tok/s` Headless / `22–34 tok/s` Wayland @ 264k; exact `4.40 GiB` Wayland / `6.25 GiB` Headless Bidirectional 2 MiB VRAM Arena `[DEAD_ENDS.md #38]`):

1. **Runtime Lossy Lever Stacking & Safety Matrix (`[GUIDE §8 Levers 1 & 3]`, `[DEAD_ENDS.md #11, #32, #39]`):**
   - **ACCEPT `2-Pass Steering` (`+33%`, `-25%` global KV = `+96` NVFP4 VRAM slots, `396 -> 298` dispatches/tok), `ResSkip` (`k ∈ [6, 8]` w/ `M_REBAR` `skipped_disk_count` `[DEAD_ENDS.md #32]`), and Opt-In `Quest Top-25%` (`+33 MiB` 4-bit BBox `[DEAD_ENDS.md #39]`)** strictly under a **Max-2-Lossy-Levers per-profile matrix**.
   - **Critical Systems Invariant — Per-Prompt Pass Lock:** Pass depth (`2/3/4-pass`) MUST be locked **per-session/per-prompt** (NOT toggled per-token!), because switching `2-Pass -> 3-Pass` mid-sequence exposes unpopulated KV cache holes on global visits 6 & 7! Conversely, `ResSkip` and `Quest` toggle per-token via push constants (`0` rebuild). On Wayland 264k, **`4-Pass` Boost (`+25%` KV) MUST use `K3/V3` (`1.989 GiB` → `577` VRAM slots, `1,607 > 1,536` core lock)** or cap `K4/V3` at `<= 192k` (otherwise `K4/V3` 4-Pass `2.304 GiB` breaches the `6.41 GiB` core lock!).
   - **Reaching `95–110+ tok/s` Honestly (`[DEAD_ENDS.md #11]`):** Stacking `2-Pass Steering + ResSkip + Lever 5 GDDR6 OC` on 8k Prose hits `~2.34 GB/tok` @ `250–260 GB/s` → **`105–111 tok/s`**, while Coding stays strictly at full `3-Pass + K4/V3` (`0.000` weight KL, `<= 0.015` KV KL).
2. **Zero-VRAM Prompt-Lookup (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS.md #5, #22]`): ACCEPT With Two-Level Causality Gate (`M_max = 3`)**
   - **`[GUIDE §8 Lever 7]` Causality Trap:** The CPU cannot know whether draft tokens `t+1, t+2` route exclusively to `LOC_VRAM_SLOT` *before* running the 48 GPU routers! Fix via **Two-Level Gating**: (a) **Macro-Gate** on `>= 6`-tok n-gram match + rolling `vram_hit >= 0.85` (Headless) / `disk_miss <= 0.02` (Wayland) + acceptance `α >= 0.55`; (b) **Micro-Gate** inside `Fused_PostAttn_Router_ERT` aborting draft tokens `m >= 1` immediately if they trigger a `LOC_DISK_ONLY` NVMe miss (`0` speculative NVMe reads `[DEAD_ENDS.md #5]`), while rare `LOC_RAM_SLOT` misses run on 5600X AVX2 (`160–200 µs << M_break` `[battle-03/verdict-card.yaml]`).
   - At realistic verbatim overlap `ρ ≈ 0.45`, `M = 3` (`2` draft tokens) expands unique MoE experts `2.05×` (`16.4` vs `8.0`) while amortizing dense weights + `264k` global KV **`1.00×`**, requiring only **`α ≥ 0.42` (8k) / `α ≥ 0.30` (264k)** at high VRAM hit rate for **`1.66×–1.88×`** burst speedups via pre-recorded `CB_3PASS_M3` (`<= 4.0 ms`/Wayland chunk `[DEAD_ENDS.md #22]`). Cap at **`M_max = 3`** (ban `M = 4`, where `20–29` unique experts trigger `[DEAD_ENDS.md #5]` bandwidth amplification).
3. **Physical Silicon Tuning vs. Offline Moonshots (`[GUIDE §3 Idea 9, §8 Levers 5 & 6]`):**
   - **Lever 5 (Silicon Wall Tuning): ACCEPT (Opt-In, EDC-Gated).** RX 7600 GDDR6 `2,250 -> 2,350–2,400 MHz` (`+4.4%–6.7%` universal decode uplift, `0.000` KL) + core undervolt + 5600X DDR4 XMP/1:1 FCLK (`+15%–28%` faster cold-expert AVX2: `150 -> 115 µs` NVFP4) — strictly gated by monotonic bandwidth + 30-min SHA-256 stress to catch silent GDDR6 EDC replay slowdowns.
   - **Lever 6 (Domain Pruning `128 -> 76` + QLoRA) & Idea 9 (Sticky-Expert Router LoRA): DEFER (Offline Cloud Research Only).** **Critical Byte Audit vs. `[GUIDE §8 Lever 6]`:** At true `4.273 / 7.832 MiB` (`[DEAD_ENDS.md #11]`), pruning 40% (`128 -> 76`) STILL leaves **`8.66 GiB`** of experts (`+1.09 GiB` dense = `9.75 GiB`) — **failing to fit 100% in `6.25 GiB` Headless or `4.40 GiB` Wayland VRAM (`[DEAD_ENDS.md #38]`)** without crushing weights to `~2.5-bit`! Both require cloud GPUs for healed training (`26.4B` MoE backprop OOMs 8 GB/16 GB locally) and yield tiny marginal gain over Battle #1–#4's already-100%-zero-NVMe Headless / 96.4%-core-in-VRAM 8k engine.

### Invariant Evaluation Scorecard Projection (`[GROUND_TRUTH.md §3]`, `[GUIDE §9.5]`)
| Workload Profile (264k / 8k) | Active Levers (Max 2 Lossy `[DEAD_ENDS.md #39]`) | Effective GDDR6 Util & Tok/s (Headless / Wayland) | Dispatches / Idle Gap | Quality Guardrail (vs. Native Ref) |
| :--- | :--- | :--- | :--- | :--- |
| **Coding & Hard Multi-Hop Reasoning** | `3-Pass` + `K4/V3` (`1.843 GiB`) + Prompt-Lookup (`M_max=3`) + Lever 5 OC *(ResSkip OFF or `w<0.04` disk-only)* | `80%–85%` (`240–260 GB/s` OC): `67–75` (8k) / `42–49` Hdl / `24–34` Wl (264k); **`1.6–1.9×`** on verbatim edits | `396` dispatches; `<5.2%` idle | **`0.000` weight KL**, **`<= 0.015` KV KL**, `>= 95%` 264k NIAH, `<= 0.8%` HumanEval+ |
| **264k NIAH / Exact RAG** | `3-Pass` + `K4/V3` + Prompt-Lookup (verbatim quotes) + Lever 5 OC | `42–49` Hdl / `24–34` Wl (`70–90` on verbatim RAG copies) | `396` dispatches; `<5.2%` idle | **`>= 95%` 264k NIAH**, zero needle eviction |
| **Long-Form Prose / Chat** | `2-Pass Steering` + `K3/V3` (`1.193 GiB`, `+96` slots) + `ResSkip` (`k∈[6,8]`) + Lever 5 OC | **`100–111 tok/s`** (8k) / **`64–74` Hdl** / **`32–48` Wl** (264k) | **`298` dispatches**; `<4.5%` idle | `<= 0.045` KL, `ΔPPL <= +0.50` (`[GUIDE §8 Lever 1]`) |
| **Ultra-Long `>=128k` Fast-Skim** | `3-Pass` + `K3/V3` (`1.591 GiB`) + `Quest Top-25%` (`+33 MiB` BBox) + Lever 5 OC *(NO 2-Pass!)* | **`58–68` Hdl** / **`30–44` Wl** (264k) | `396+8` dispatches; `<5.5%` idle | `>= 92%` 264k NIAH (guaranteed `[k_min, k_max]` bound) |

---

## 1. Exact 8 GB VRAM + 16 GB RAM Budget Table (All Battle #5 Profiles — Exact `4.40 / 6.25 GiB` Arena `[DEAD_ENDS.md #38]`)

### 1A. 8.00 GiB RX 7600 VRAM Budget (`264,192` Tokens; Lever 5 OC & Lever 7 Prompt-Lookup Add `0 MiB` VRAM)

| VRAM Allocation Component | Coding 264k (`3-Pass K4/V3`) Hdl / Wl | **Prose 264k (`2-Pass K3/V3`) Hdl / Wl** | Fast-Skim 264k (`3-Pass K3/V3 + Quest`) Hdl / Wl | Deep Reason 264k (`4-Pass K3/V3` Wl / `K4/V3` Hdl) |
| :--- | :---: | :---: | :---: | :---: |
| **Fixed Reserves** (`OS/KWin` + `1.09` dense + `0.16` local + `0.15` rings/`CB_M3` `[DEAD_ENDS.md #38]`) | `1.75` / `3.60 GiB` | `1.75` / `3.60 GiB` | `1.75` / `3.60 GiB` | `1.75` / `3.60 GiB` |
| **Unified 2 MiB Arena — Global KV (+ `16 MiB` FP16 Anchors + Quest BBox)** | `1.84` / `1.84 GiB` | **`1.19` / `1.19 GiB`** | `1.62` / `1.62 GiB` | `2.30` / `1.99 GiB` |
| **Unified 2 MiB Arena — Homogeneous `4.273 MiB` NVFP4 Pool** *(incl. `16`-slot `promo_staging` + `24`-slot prefill alias)* | `4.41` / `2.56 GiB` | **`5.06` / `3.21 GiB`** | `4.63` / `2.78 GiB` | `3.95` / `2.41 GiB` |
| **Total VRAM (Hard Ceiling)** | **8.00 / 8.00 GiB** | **8.00 / 8.00 GiB** | **8.00 / 8.00 GiB** | **8.00 / 8.00 GiB** |
| **Homogeneous NVFP4 VRAM Slots (Decode / Prefill Active)** | `1,056` / `613` (`573` prefill) | **`1,212` / `769`** (`+96` slots!) | `1,109` / `666` (`626` prefill) | `946` / `577` (`537` prefill) |
| **Wayland Prefill Core Lock (`VRAM_prefill + 1,070 RAM` vs. `1,536` Core)** | `1,643 > 1,536` (`0×` re-reads) | **`1,799 > 1,536`** (`0×` re-reads) | `1,696 > 1,536` (`0×` re-reads) | `1,607 > 1,536` (`0×` re-reads; `K4/V3` capped `<=192k`) |

### 1B. 16.00 GiB DDR4 Host RAM Budget (`O_DIRECT` + `io_uring` `MAP_HUGETLB` + `2 MiB` N-Gram Hash Table)

| System RAM Component | Headless 264k (`3-Pass K4/V3` / `2-Pass K3/V3` / `4-Pass K4/V3`) | Wayland Desktop 264k (All Profiles, `6.00 GiB` Cap) |
| :--- | :---: | :---: |
| **CachyOS Kernel + TTY / KDE Plasma 6 + Apps** | `0.80 GiB` | `3.20 GiB` |
| **Token Embedding Table** (pinned DDR4) | `0.70 GiB` | `0.70 GiB` |
| **CPU-Only `MAP_HUGETLB` RAM Expert Pool** (`1 GiB`-sliced `io_uring` `[DEAD_ENDS.md #19, #27]`) | **`10.19` / `9.54` / `10.65 GiB`** (`0%` NVMe across all 3!) | **`6.00 GiB`** (`4.50 GiB` NVFP4 + `1.50 GiB` MXFP8) |
| **Vulkan `128 MiB` Staging Ring + Runtime + `24 KiB` ERT + `2 MiB` Prompt-Lookup Suffix Table** | `0.52 GiB` | `0.52 GiB` |
| **Guaranteed Free OS Headroom (Zero Swap)** | **`3.79` / `4.44` / `3.33 GiB`** | **`5.58 GiB`** |
| **Total Host DDR4** | **16.00 GiB** | **16.00 GiB** |

> *Lever 6 Offline Pruning Reality Check (`[DEAD_ENDS.md #11, #38]`):* Pruning `128 -> 76` experts (`40%`) yields `6.34 GiB` NVFP4 + `2.32 GiB` MXFP8 = **`8.66 GiB`** experts (`+1.09 GiB` dense = `9.75 GiB`), which **STILL overflows 8 GB VRAM by `2.48–5.85 GiB`**—contradicting `[GUIDE §8 Lever 6]`'s `5.0–5.5 GB` claim unless weights are degraded to `~2.5-bit` (`Q2_K_XL`).

---

## 2. Data-Movement & Submission Path (Prompt-Lookup `M = 1 <-> 3` Indirect Verification & Lever Stacking)

### 2.1 Zero-VRAM Prompt-Lookup (`M = 1 <-> 3`) Inside Pre-Recorded `vkCmdDispatchIndirect` (`[battle-02/verdict-card.yaml]`, `[DEAD_ENDS.md #5, #22]`)
```text
Host Core 0 (Zero-VRAM N-Gram Matcher, 2 MiB rolling-hash table in DDR4, <5 us):
  1. Macro-Gate Check:
     - Exact >=6-token suffix match in 264k prompt proposing d in {1, 2} draft tokens (M = 1 + d <= 3; M=4 BANNED).
     - Rolling 16-tok vram_hit >= 0.85 (Headless) / disk_miss <= 0.02 (Wayland) AND rolling acceptance alpha >= 0.55.
  2. Zero-Recompile Command Selection:
     - If Macro-Gate PASS -> submit pre-recorded CB_{2,3}PASS_M3 (396/298 indirect dispatches, M push constant = 2 or 3).
     - Else               -> submit standard CB_{2,3}PASS_M1 (0 overhead on novel prose!).
  3. On-GPU Micro-Gate (Fused_PostAttn_Router_ERT — Solves Causality Gap!):
     - Routes all M tokens in parallel via FP16 router, computes unique expert union U(M) (avg ~12.4 @ M=2, ~16.4 @ M=3).
     - If ANY draft token m >= 1 triggers a LOC_DISK_ONLY expert (Wayland), IMMEDIATELY truncates active_M = m
       before raising miss_seqno -> ZERO speculative NVMe reads! Token 0 ALWAYS completes cleanly.
     - Unique LOC_VRAM_SLOT experts run in 1 batched vkCmdDispatchIndirect via non-WMMA register-tiled NVFP4 tiny-GEMM
       (16(N) x M/wave, <=72 VGPRs, 14 waves/SIMD, 0 LDS, 0 scratch; NEVER 16x16x16 WMMA [GUIDE §5 #4]).
     - Rare unique LOC_RAM_SLOT experts (M <= 3 << M_break = 7-12) run on 5-core 5600X AVX2 (160-200 us) returning
       M x 9.2 KB FP32 ReBAR partials ([DEAD_ENDS #25]) overlapped with GPU VRAM hits!
  4. Wayland Frame Safety ([DEAD_ENDS #22]):
     - CB_3PASS_M3 splits across the exact same 8 x 6-layer Wayland submits (~2.6-4.0 ms/chunk << 16.6 ms 60 Hz frame).
  5. Verification & KV Rollback:
     - Greedy/rejection check on M output logits; rollback KV write pointer by (M - accepted) tokens in O(1) (0 page frees).
```

### 2.2 Allowed vs. Forbidden Runtime Lever Stacking Matrix (`[DEAD_ENDS.md #39]`)
- **Per-Prompt Locked (Never Mid-Sequence Toggled):** Pass depth (`CB_2PASS` / `CB_3PASS` / `CB_4PASS`) and KV format (`K3/V3` vs. `K4/V3`) — prevents unpopulated KV holes on visits 6–7 and double-quantization compaction (`[DEAD_ENDS.md #34]`).
- **Per-Token Push-Constant Toggled (`0` Stall):** `ResSkip` (`p_cum_disk, w_disk` + `skipped_disk_count` 32-tok `k=8` warmup `[DEAD_ENDS.md #32]`), `Quest Top-25%` (`>= 128k` prose only), and `Prompt-Lookup` (`CB_M1 <-> CB_M3`).
- **Hard Forbidden Combos:** `2-Pass + Quest Top-25%` on retrieval/NIAH (`[DEAD_ENDS.md #39]`); `2-Pass + ResSkip + Quest` simultaneously (`3` lossy levers); `4-Pass K4/V3` above `192k` on Wayland (`< 1,536` core lock); `Prompt-Lookup M >= 4` or ungated on `disk_miss > 2%` (`[DEAD_ENDS.md #5]`).

---

## 3. Linux / Firmware Risk Audit

| Risk / Failure Mode | Concrete Mechanism | Mandatory Mitigation & Fallback Behavior |
| :--- | :--- | :--- |
| **1. Silent GDDR6 EDC/ECC Replay Slowdown & Bit-Flips (Lever 5 `[GUIDE §8 Lever 5]`)** | RX 7600 GDDR6 `>2,350–2,400 MHz` triggers hardware EDC replay retries instead of crashing—silently dropping effective bandwidth by `10%–20%` or corrupting FP16 KV/scales. | Require monotonic bandwidth gain (`>= +4.0%` on 4 GiB sweep) AND 30-min VRAM SHA-256 + 264k prefill thermal soak (`< 90°C` hotspot, `0` `dmesg` `amdgpu` errors) before persisting `LACT`/`sysfs` OC profile. |
| **2. `amdgpu.ppfeaturemask=0xffffffff` Kernel Instability on CachyOS** | Setting all 32 bits enables experimental power features (e.g., aggressive GFXOFF/STUTTER transitions) that can freeze RDNA 3 Wayland desktops. | Use targeted OverDrive mask (`amdgpu.ppfeaturemask=0xfffd7fff` or `LACT` safe OD enable) rather than blind `0xffffffff`; keep a stock GRUB/systemd-boot fallback entry. |
| **3. 5600X DDR4 Overclock / FCLK Instability Corrupting `MAP_HUGETLB` Weights** | Unstable XMP/FCLK (`>1800 MHz` WHEA errors) silently flips bits inside the `6.0–10.6 GiB` CPU-only `MAP_HUGETLB` pool (`0` ECC on consumer DDR4!). | Gate DDR4 tuning on `1`-hour `y-cruncher VT3` + `memtest_vulkan` with **`0` `dmesg` `MCE`/`WHEA` events**; optionally checksum `MAP_HUGETLB` slabs at load time. |
| **4. Mid-Sequence `2-Pass -> 3-Pass` KV Hole Corruption** | Toggling `pass_steer_alpha` from `-1` to `0` mid-generation attends over uninitialized garbage in global KV visits 6 & 7. | Lock pass depth per session/prompt; if user escalates `2-Pass -> 3-Pass` mid-chat, force a clean `M_chunk = 8,192` KV re-prefill of visits 6–7. |
| **5. `Prompt-Lookup` Bandwidth Amplification (`[DEAD_ENDS.md #5]`)** | Verifying `M >= 4` or proposing drafts during high NVMe miss bursts multiplies unique cold experts `2.5×–3.6×`, cutting decode speed in half. | Hard-cap `M_max = 3`, enforce Macro-Gate (`vram_hit >= 0.85` / `disk_miss <= 0.02`, `α >= 0.55`) + on-GPU Micro-Gate aborting draft tokens on any `LOC_DISK_ONLY` hit. |
| **6. Local Training OOM on Lever 6 Pruning / Idea 9 Sticky-LoRA** | Backpropagating through 48 looped visits of a `26.4B` MoE exceeds 8 GB VRAM + 16 GB DDR4 by `>4×`. | Mark Lever 6 & Idea 9 strictly **`DEFER`** (cloud GPU research only); never ship unhealed frozen-feature router fine-tunes across 3× looped layers 6–17. |

---

## 4. Falsifiable Systems Benchmark (OverDrive EDC / Prompt-Lookup Surface / Stacked Quality & Speed)

Run this 4-test falsification suite on the exact **RX 7600 (`gfx1102`) + Ryzen 5 5600X + 16 GB DDR4** CachyOS box (`[GUIDE §9.1–§9.5]`):

### Test 1: Lever 5 GDDR6 EDC-Retry & DDR4 FCLK Soak Gate (`[GUIDE §8 Lever 5, §9.1]`)
- **Method:** Step RX 7600 GDDR6 `2,250 → 2,300 → 2,350 → 2,400 MHz` (`pp_od_clk_voltage` via `LACT`), running a `4 GiB` RADV streaming bandwidth sweep + 30-min SHA-256 VRAM integrity check + 264k prefill thermal soak (`sensors` / `amdgpu_pm_info`). On 5600X, run 5-core `MAP_HUGETLB` NVFP4 (`4.273 MiB`) AVX2 benchmark at stock DDR4 vs. XMP/1:1 FCLK + 1-hour `y-cruncher VT3`.
- **Pass/Fail Threshold:** Lock highest GDDR6 clock showing strictly monotonic streaming gain (**`>= +4.0%`**, `>= 235–255 GB/s` achieved) with **`0` SHA-256 mismatches**, hotspot **`< 90°C`**, and **`0` `dmesg` `amdgpu`/`MCE`/`WHEA` errors**; 5600X AVX2 NVFP4 latency drops **`>= 12%`** (`150 -> <= 130 µs`).

### Test 2: Zero-VRAM Prompt-Lookup (`M = 1, 2, 3, 4`) Expansion & Break-Even Surface (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS.md #5]`)
- **Method:** Replay 500-token code-editing, JSON, RAG, and novel-prose traces (`8k` & `264k`, Headless & Wayland) comparing `CB_3PASS_M1` vs. `CB_3PASS_M2/M3/M4`, logging exact unique experts `U(M)`, GPU RGP timeline, Wayland frame times, and `LOC_DISK_ONLY` micro-gate aborts.
- **Pass/Fail Threshold:** At `M = 3` on verbatim code/RAG (`α >= 0.70`), net tok/s MUST achieve **`>= 1.35×` (8k) / `>= 1.50×` (264k)** over `M = 1`, **`0` speculative NVMe reads**, **`0` dropped 60 Hz Wayland frames**, and **`<= 2%` regression** on novel prose (confirming Macro-Gate auto-bypass); confirm `M = 4` underperforms `M = 3` on Wayland (`[DEAD_ENDS.md #5]`).

### Test 3: Stacked Lossy Lever Matrix — Speed Ceiling & Compounding Quality Audit (`[GROUND_TRUTH.md §3]`, `[DEAD_ENDS.md #11, #39]`)
- **Method:** Benchmark all 4 profiles (`Coding 3-Pass K4/V3`, `Prose 2-Pass K3/V3 + ResSkip`, `Fast-Skim 3-Pass K3/V3 + Quest`, `4-Pass K3/V3`) on WikiText-2, 164 HumanEval+, 200 MATH-500, and 264k 4-needle NIAH + measure real wall-clock tok/s on both Wayland (`4.40 GiB` arena) and Headless (`6.25 GiB` arena).
- **Pass/Fail Threshold:**
  - `Coding`: **`KL <= 0.015`**, `>= 95%` 264k NIAH, `<= 0.8%` HumanEval+ drop.
  - `Prose (2-Pass + ResSkip + OC)`: **`>= 95–105 tok/s` at 8k** (`>= 60` Headless / `>= 30` Wayland at 264k), **`KL <= 0.05`**, **`ΔPPL <= +0.50`**.
  - Confirm `4-Pass K3/V3` on Wayland 264k incurs **`0` 3-pass core NVMe re-reads** (`1,607 > 1,536` slots) and **`0` `amdgpu` evictions/resets**.
