# Battle #5 (Final Battle) — Round 1 Audit (`@silicon-redteamer`)

**Verdict:**
1. **Runtime Lossy Lever Stacking (`[GUIDE §8 Levers 1 & 3]`, `[DEAD_ENDS #11, #32, #39]`):** Lock a strict **Session-Scoped Pass-Count + Per-Token `ResSkip` Matrix** adhering to the **Max-2-Lossy-Levers ceiling (`[DEAD_ENDS #39]`)**: **BAN per-token 2-pass ↔ 3-pass switching** (corrupts Pass 2's 2 global KV caches with missing token holes!). Audit-corrected 2-Pass Steering yields **`+23.4%` (`8k`) / `+26.8%` (`264k`)** decode speedup (not flat `+33%` due to the invariant `0.62 GiB` Q8 LM head) plus **`+93` NVFP4 VRAM slots** (`-398 MiB` KV). Reaching `[GUIDE §4]`'s **`95–107 tok/s`** at 8k strictly requires stacking **2-Pass Steering + `ResSkip` (`k ≈ 6.3`) + Lever 5 GDDR6 OC** (prose profile only).
2. **Zero-VRAM Prompt-Lookup (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`):** **`ACCEPT` ONLY as a Rolling-EWMA-Gated (`h_vram >= 0.88`, `disk_miss_rate < 0.01`, `L_match >= 6`, `alpha_ewma >= 0.65`) `M ≤ 3` (Wayland) / `M ≤ 4` (Headless) overlay** executing inside Battle #2's existing pre-recorded indirect pipeline via Battle #1's non-WMMA `16(N) × m_e(M)` tiny-GEMM (`<= 72` VGPRs, `0` LDS). Refutes `[GUIDE §8 Lever 7]`'s causal impossibility of checking `LOC_VRAM_SLOT` of draft tokens *before* running layers `0..47`'s routers!
3. **Physical Tuning vs. Offline Moonshots (`[GUIDE §3 Idea 9, §8 Levers 5 & 6]`):**
   - **Lever 5 (GDDR6 `2,350–2,400 MHz` OC + Core Undervolt + 5600X DDR4-3600 1:1 FCLK):** **`ACCEPT`** (`+4.4%–6.7%` universal decode, `+8%–15%` sustained 264k prefill thermal stability, `+18%–24%` cold-expert DDR4 speedup, `0.000` KL) — **strictly gated on monotonic bandwidth + SHA-256 burn-in to catch silent GDDR6 EDC/ECC retry regressions**.
   - **Lever 6 (Domain Expert Pruning `128 → 72–80` + QLoRA):** **`REJECT` as general path (`DEFER` cloud-only specialist)** — at true `4.273 / 7.832 MiB` sizes (`[DEAD_ENDS #11, #38]`), `76` experts still occupy **`8.67 GiB`**, overflowing Headless 264k VRAM (`4.66 GiB`) by **`+4.01 GiB`** (and impossible to QLoRA-train on 8 GB VRAM / 16 GB RAM).
   - **Idea 9 ("Sticky-Expert" Router LoRA):** **`DEFER` (cloud-only R&D)** — backprop across 48 frozen MoE visits (`14.6 GiB`) cannot train locally on 8 GB VRAM / 16 GB DDR4 and adds non-toggleable token-transition inertia.

---

## 1. Hard Roofline / Resource Check

All bounds enforce `GROUND_TRUTH.md`, `DEAD_ENDS.md (#1–#39)`, and `battle-01`–`battle-04` verdict cards (`288 GB/s` stock / `300.8–307.2 GB/s` OC GDDR6; `80%–85%` util = `230–245 GB/s` stock / `243–261 GB/s` OC; exact Unified VRAM Arena = `4.40 GiB` Wayland / `6.25 GiB` Headless `[DEAD_ENDS #38]`; `K3/V3 = 1.591 GiB`, `K4/V3 = 1.843 GiB` @ 264k).

### 1.1 Audit-Corrected Stacking Roofline & Allowed/Forbidden Safety Matrix (`[GUIDE §8 Levers 1 & 3]`, `[DEAD_ENDS #11, #32, #39]`)
- **Fixed LM Head Amdahl Correction on 2-Pass Steering (`[GUIDE §8 Lever 1]`):** Skipping Pass 2 drops `12` core visits (`0.430 GB` MoE + `~0.17 GB` dense attn/norms = `0.60 GB/tok`, plus `-25%` global KV = `-398 MiB` / **`+93` NVFP4 VRAM slots** at 264k), **but does NOT shrink the `0.62 GiB` (`0.67 GB`) Q8 LM head**. True 2-pass decode weight reduction is `3.16 → 2.56 GB/tok` (**`+23.4%`** at 8k, **`+26.8%`** at 264k — NOT flat `+33.3%`!).

| Workload Profile | Allowed Stack (Max 2 Lossy Levers `[DEAD_ENDS #39]`) | Forbidden Combinations | 8k Bytes/Tok & Stock / OC Roofline (`80%–85%` Bus) | 264k Bytes/Tok & Headless / Wayland Roofline | Quality Guardrail (`[GROUND_TRUTH §3 #3]`) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Coding & Hard Multi-Hop Reasoning** | **3-Pass** (or 4-Pass boost) + **`K4/V3`** + `ResSkip` OFF (or disk-only `w < 0.04` Wayland) + **Lever 5 OC** + **Lever 7** (`M ≤ 3`) | **NO** 2-Pass, **NO** Quest Top-25%, **NO** RAM `ResSkip` | `3.41 GB` → **`67–72` / `71–77 tok/s`** (`1.5×–1.7×` burst w/ Lever 7) | `5.30 GB` → **`43–46`** / `20–28 tok/s` | `KL ≤ 0.015`, HumanEval+ drop `≤ 0.8%`, NIAH `≥ 95%` |
| **264k NIAH / Exact RAG** | **3-Pass** + **`K4/V3`** (`K3/V3` if Phase 0 `≥ 92%`) + `ResSkip` OFF + **Lever 5 OC** + **Lever 7** (RAG verbatim) | **NO** 2-Pass (drops 2/8 global visits), **NO** Quest Top-25% | `3.38 GB` → **`68–72` / `72–77 tok/s`** | `5.02–5.30 GB` → **`43–49`** / `20–30 tok/s` | 264k 4-needle NIAH **`≥ 92%–95%`** |
| **Long-Form Prose / Summarization** | **2-Pass Steering** (`+93` VRAM slots) + **`K3/V3`** + Wayland `ResSkip` (`k ∈ [6, 8]`, `w < 0.07` disk / `< 0.05` RAM `[DEAD_ENDS #32]`) + **Lever 5 OC** | **NO** Quest Top-25% (would be 3rd/4th lossy lever!) | `2.43 GB` (`2P+ResSkip`) → **`95–101` / `101–107 tok/s`** | `3.66 GB` → **`63–67`** / `30–44 tok/s` | `KL ≤ 0.05`, `ΔPPL ≤ +0.50` |
| **264k Ultra-Long Fast-Skim (`≥128k` Opt-In)** | **3-Pass** + **`K3/V3`** + **Quest 4-bit BBox Top-25%** (`+33 MiB`, `-8` slots) + **Lever 5 OC** | **NO** 2-Pass Steering (`[DEAD_ENDS #39]`), **NO** RAM `ResSkip` | N/A (`≥128k` only) | `3.78 GB` → **`61–65`** / `28–38 tok/s` | 264k NIAH **`≥ 92%`** |

### 1.2 Zero-VRAM Prompt-Lookup (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`): Exact Union Expansion & `(h_vram, alpha)` Break-Even
Verifying `d` verbatim draft tokens + 1 bonus token executes **`M = d + 1`** tokens. Dense weights (`1.32 GB`) + KV (`0.22 GB` @ 8k / `1.86 GB` @ 264k) amortize **`1.00×`** across all `M` tokens, while MoE weights (`1.84 GB` @ `M = 1`) expand by unique-expert union $U(M)/8$ (`128` experts, Top-8; correlated verbatim code $\rho \approx 0.35$ vs. independent $\rho = 0$):

| Step Width `M` (`d` Drafts) | Unique Experts/Layer $U(M)$ (`ρ=0.35` / `ρ=0`) | 8k GDDR6 Byte Ratio (VRAM-Hit, `ρ=0.35`) | 8k Break-Even $\alpha_{\min}$ / Speedup (`α=0.95`) | 264k GDDR6 Byte Ratio (VRAM-Hit, `ρ=0.35`) | 264k Break-Even $\alpha_{\min}$ / Speedup (`α=0.95`) | Wayland 264k Penalty (`h=0.75`, 5% NVMe) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M = 2` (`d = 1`)** | `13.2` (`1.65×`) / `15.5` (`1.94×`) | `1.35×` (`4.58 GB`) | `α > 0.35` / **`1.44×`** | `1.24×` (`6.22 GB`) | `α > 0.24` / **`1.57×`** | `+8.5 ms` → `1.58×` cost (`α > 0.58`) |
| **`M = 3` (`d = 2`)** | `18.0` (`2.25×`) / `22.5` (`2.82×`) | `1.68×` (`5.68 GB`) | `α > 0.50` / **`1.70×`** | `1.46×` (`7.32 GB`) | `α > 0.36` / **`1.95×`** | `+21 ms` → `2.30×` cost (`α > 0.78`) |
| **`M = 4` (`d = 3`)** | `22.5` (`2.81×`) / `29.1` (`3.64×`) | `1.99×` (`6.71 GB`) | `α > 0.54` / **`1.86×`** | `1.66×` (`8.35 GB`) | `α > 0.42` / **`2.23×`** | `+33 ms` → **`> 2.9×` cost (NET LOSS!)** |

- **Kernel & Pipeline Fit:** Every individual expert receives `m_e ∈ [1, 4] << M_break` (`7–12` NVFP4) and `<< 20` WMMA (`battle-01`–`battle-03`), so VRAM hits run cleanly on Battle #2's existing **`16(N) × m_e(M)` non-WMMA tiny-GEMM (`<= 72` VGPRs, `0` LDS)** inside the same pre-recorded `vkCmdDispatchIndirect` command buffers (`grid.y = unique_vram_experts`), while incidental RAM misses run on 5600X AVX2 (`152–168 µs` at `m_e = 1..3`, `battle-03/verdict-card.yaml`).

### 1.3 Physical Tuning (Lever 5) & Offline Moonshot (Lever 6 / Idea 9) Exact Resource Audit
- **Lever 5 ROI (`[GUIDE §8 Lever 5]`):** GDDR6 `2,250 → 2,375 MHz` = **`+5.6%`** (`304.0 GB/s`); core undervolt `-50 mV` holds sustained `2.60+ GHz` during `~120 s` 264k prefill (**`+8%–15%`** vs. thermal droop); 5600X DDR4 `3200 → 3600 MT/s` 1:1 FCLK (`1800 MHz`) lifts sustained DDR4 `34 → 41 GB/s` (**`+20%`** cold-expert speed: `145 → 120 µs`).
- **Lever 6 (`128 → 76` Pruned, `[GUIDE §8 Lever 6]`):** At true `4.273 / 7.832 MiB` (`[DEAD_ENDS #11]`), `76/128` experts = **`8.67 GiB`** (`6.34` NVFP4 + `2.33` MXFP8) — **still overflows Headless 264k VRAM (`4.66 GiB` `[DEAD_ENDS #38]`) by `+4.01 GiB` and Wayland 264k (`2.81 GiB`) by `+5.86 GiB`!** Fitting `100%` in `4.66 GiB` requires pruning `68%` of experts (`128 → 41`) or abandoning native NVFP4/MXFP8 for 2–3 bit!
- **Idea 9 (Sticky Router LoRA, `[GUIDE §3 Idea 9]`):** Only `0.93M` trainable rank-16 router params (`1.86 MB`), **but** computing $\nabla \mathcal{L}_{\text{CE}}$ requires backprop through all `48` virtual MoE visits (`14.6 GiB` frozen weights + backward activations = `> 12–16 GiB` VRAM), making local training on `8 GB` RX 7600 + `16 GB` DDR4 physically impossible.

---

## 2. Failure Modes & Hidden Taxes

1. **Per-Token 2-Pass ↔ 3-Pass Switching Corrupts Global KV History (`[GUIDE §8 Lever 1]`):** Dynamically toggling 2-pass vs. 3-pass *per token* inside a session leaves unpopulated token holes in Pass 2's 2 global attention KV caches (`6` vs. `8` global visits), breaking causal page alignment for every subsequent 3-pass token AND incurring `~100–150 µs` of empty-indirect CP barrier overhead across 98 skipped dispatches. Pass-count MUST be strictly **session/prompt-scoped** (selecting pre-recorded `CB_2PASS / CB_3PASS / CB_4PASS` `[battle-02/verdict-card.yaml]`); only `ResSkip` (`k ∈ [6, 8]`) is safe per-token.
2. **Prompt-Lookup Causality Fallacy & Uncapped `M = 4` Wayland Cold-Miss Explosion (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5, #22]`):** `[GUIDE §8 Lever 7]` assumes you can gate prompt lookup *"strictly when routed experts are flagged `LOC_VRAM_SLOT`"*—which is **causally impossible** because draft tokens `t+1, t+2` have not passed through layers `0..47`'s routers yet! Without an EWMA residency gate (`h_vram >= 0.88`, `disk_miss_rate < 0.01`), `M = 4` expands unique experts `2.81×–3.64×` (`+696` extra lookups/step), triggering `+33 ms` of Wayland DDR4/NVMe stalls (net slowdown even at 95% acceptance!) and blowing Wayland's `16.6 ms` 60 Hz frame budget (`[DEAD_ENDS #22]`).
3. **Silent GDDR6 EDC/ECC Retry Slowdowns & Silent Bit-Flips Under Aggressive OverDrive (`[GUIDE §8 Lever 5]`):** Pushing RX 7600 GDDR6 toward `2,400+ MHz` without monotonic throughput + checksum validation triggers silent hardware EDC bus retries—cutting effective GDDR6 bandwidth by **`-5% to -15%`** while appearing "crash-free" in gaming benchmarks, and risking uncorrected bit-flips in 264k TurboQuant KV pages or Wayland display scanout (`no iGPU` `[GROUND_TRUTH §1]`).
4. **False `5.0–5.5 GB` 8 GB-VRAM-Fit Claim on Lever 6 & Local-Training Impossibility on Lever 6 / Idea 9 (`[GUIDE §3 Idea 9, §8 Lever 6]`, `[DEAD_ENDS #11, #38]`):** `[GUIDE §8 Lever 6]`'s `5.0–5.5 GB` claim relies on crushing native NVFP4/MXFP8 down to 2–3 bits; at locked 4.5/8.25 bpw, `76` experts still require `8.67 GiB` (`+4.01 GiB` over Headless 264k VRAM), while both QLoRA healing (Lever 6) and 48-visit router backprop (Idea 9) exceed 8 GB VRAM + 16 GB DDR4 and require external `48–80 GB` cloud GPUs (with Lever 6 permanently destroying out-of-domain recall and Idea 9 injecting cross-token routing inertia on syntax/numeric transitions).

---

## 3. Minimum Conditions to Survive Audit

- **Session-Scoped Pass Matrix & Per-Token `ResSkip` (`[DEAD_ENDS #32, #39]`):** Lock pass depth (`2/3/4-pass`) per session at prompt start (never mid-KV); enforce the **Max-2-Lossy-Levers rule** across the 4 profiles in Section 1.1; track `(disk_misses + skipped_disk_count) / total_routes > 30%` for 32-token `k = 8` domain-shift warmup (`[DEAD_ENDS #32]`).
- **Causally Valid Prompt-Lookup Gate (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5, #22]`):** Gate entry strictly on: (a) 16-token rolling **`h_vram >= 0.88` AND `disk_miss_rate < 0.01`**, (b) suffix match length **`L_match >= 6` tokens**, and (c) 32-step acceptance EWMA **`alpha >= 0.65`**. Cap step width at **`M ≤ 3` (`d = 2`)** on Wayland (preserving `< 10 ms` per 6-layer chunk) and **`M ≤ 4` (`d = 3`)** Headless; execute via existing `16(N) × m_e(M)` non-WMMA tiny-GEMM (`<= 72` VGPRs, `0` LDS).
- **Lever 5 Stability Gate (`[GUIDE §8 Lever 5]`):** Enable `amdgpu.ppfeaturemask=0xffffffff` via LACT/sysfs; sweep GDDR6 in `25 MHz` steps (`2,250 → 2,400 MHz`), requiring **strictly monotonic measured GDDR6 GB/s** AND **0 bit errors across a 15-min `6 GiB` SHA-256 VRAM thermal burn-in (`>= 80°C` junction)**, backing off **`-25 MHz`** from peak monotonic frequency. Validate 5600X DDR4 XMP/1:1 FCLK (`1800 MHz`) with `y-cruncher VT3` (30 min, 0 errors).
- **Moonshot Disposition:** **REJECT** Lever 6 as general architecture (`DEFER` only as external cloud-built single-domain artifact); **DEFER** Idea 9 to post-engine cloud R&D (zero engine changes needed since routers are already `PINNED_STATIC` FP16).

---

## 4. Falsifiable Phase 0 Check

Execute these four exact verification gates on RX 7600 + Ryzen 5 5600X + CachyOS (`[GUIDE §9.1–§9.5]`):

1. **GDDR6 EDC Monotonicity & Thermal Checksum Burn-In (Lever 5 Gate, `[GUIDE §9.1]`):**
   ```bash
   # Sweep GDDR6 clock 2250..2400 MHz (25 MHz steps) under sustained compute load + 6 GiB SHA-256 verify:
   for mclk in 2250 2300 2325 2350 2375 2400; do
     echo "m 1 $mclk" | sudo tee /sys/class/drm/card0/device/pp_od_clk_voltage
     echo "c" | sudo tee /sys/class/drm/card0/device/pp_od_clk_voltage
     ./bench_gddr6_edc --bytes 6442450944 --duration-s 180 --verify-sha256 --log-bw
   done
   ```
   **Pass/Fail Threshold:** Lock highest `mclk - 25 MHz` where measured GB/s increases monotonically (`>= 245–260 GB/s` decode util, `+4%–6.5%` over stock), `0` SHA-256 mismatches, `0` `amdgpu` resets, and sustained 264k prefill clock holds **`>= 2.55 GHz`** under core undervolt.

2. **Prompt-Lookup Union Expansion & `(h_vram, alpha)` Crossover Benchmark (`[GUIDE §8 Lever 7, §9.4]`):**
   ```bash
   # Replay real 64k–264k code-edit & RAG traces with M in {1,2,3,4} on RADV tiny-GEMM + 5600X AVX2:
   ./bench_prompt_lookup --trace traces/code_rag_64k.bin --m 1,2,3,4 --h-vram 1.0,0.90,0.80,0.70 --wayland-frame-monitor
   ```
   **Pass/Fail Threshold:** At `h_vram >= 0.90`, `M = 3` achieves **`>= 1.50×`** net tok/s on code edits/RAG (`>= 1.80×` at 264k) with `0` KWin dropped frames (`> 16.6 ms`); confirms net slowdown (`< 1.0×`) at `h_vram = 0.70` + `M = 4`, empirically locking the exact `h_vram` cutoff (predicted `0.88`).

3. **Full Stacking Quality & Roofline Matrix Verification (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`):**
   - Benchmark all 4 profiles in Section 1.1 on WikiText-2, 164 HumanEval+, 200 MATH-500, and 4-needle 264k RULER/NIAH, recording exact GDDR6 GB/s, dispatches/tok (`<= 396`), and `KL`/`ΔPPL`.
   - **Pass/Fail Threshold:** Coding (`3P + K4/V3`): **`KL <= 0.015`**, HumanEval+ drop **`<= 0.8%`**, 264k NIAH **`>= 95%`**; Prose (`2P + K3/V3 + ResSkip + OC`): **`>= 95 tok/s`** at 8k VRAM-hit (`KL <= 0.05`, `ΔPPL <= +0.50`); Fast-Skim (`3P + K3/V3 + Quest25`): **`>= 60 tok/s`** at 264k Headless VRAM-hit with 264k NIAH **`>= 92%`**.

4. **Offline Trace Simulation of Lever 6 & Idea 9 Marginal ROI (`[GUIDE §9.4]`):**
   ```bash
   python3 tools/sim_moonshot_roi.py --trace traces/inkling_50k.bin --arena-gb 4.40,6.25 \
     --prune-experts 128,76 --sticky-rho 0.35,0.65,0.80
   ```
   **Pass/Fail Threshold:** Confirms `76`-expert pruning still spills `>= 4.0 GiB` out of Headless 264k VRAM at native 4.5/8.25 bpw (validating `REJECT`), and quantifies whether cloud-trained Idea 9 (`ρ >= 0.70`) yields `>= 15%` Wayland 264k uplift before ever spending cloud GPU budget.
