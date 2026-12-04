# Battle #5 (Final Battle) — Round 1 Position Brief (`@kernel-architect`)

**Verdict:** Across BOTH Wayland Desktop (`4.40 GiB` arena) and Headless TTY (`6.25 GiB` arena) from `8k` to `264k` context on RX 7600 (`gfx1102`) + Ryzen 5 5600X:
1. **Runtime Stacking (`[GUIDE §8 Levers 1 & 3]`, `[DEAD_ENDS #11, #32, #39]`):** **ACCEPT** per-prompt **Pass-Counter Vector Steering (`CB_2PASS`/`CB_3PASS`/`CB_4PASS`, strictly per-request—NEVER mid-sequence!)** and per-token **Residency-Aware `ResSkip` (`k ∈ [6, 8]`, `skipped_disk_count` wired `[DEAD_ENDS #32]`)** under a strict **Max-2-Lossy-Levers Task Profile Matrix**, honestly unlocking **`103–118 tok/s` @ 8k** (`2-pass + ResSkip + GDDR6 OC`) and **`60–69 tok/s` @ 264k Headless** (`25–36 tok/s` Wayland) without breaching coding/NIAH guardrails.
2. **Zero-VRAM Prompt-Lookup (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`):** **ACCEPT** with **two-stage causal gating** (Core-0 `>=5`-gram suffix match + rolling `vram_hit_rate >= 88%` + mid-step GPU router abort on any draft `LOC_DISK_ONLY` miss), executing **`M = 3` (Wayland) / `M = 4` (Headless)** inside Battle #2's pre-recorded 6-layer-block indirect pipeline via **in-register unique-expert union compaction + `<=72`-VGPR (`14` waves/SIMD32) non-WMMA `16(N)×4(M)` tiny-GEMM**, delivering **`1.42×–2.32×` verbatim bursts** (even higher at `264k` where `63.7%` of bytes are `1.00×`-amortized dense+KV!).
3. **Physical Silicon Tuning vs. Offline Moonshots (`[GUIDE §3 Idea 9, §8 Levers 5 & 6]`):** **ACCEPT** Lever 5 (ECC/EDC-verified GDDR6 `2,350–2,400 MHz` + undervolt + 5600X DDR4 XMP/1:1 FCLK: `+4.5%–6.7%` universal lossless decode + `+15%–25%` AVX2 cold-miss uplift); **DEFER** Idea 9 (Sticky-Expert Router LoRA, `<1M` trainable params, strictly preferred over pruning because it preserves 100% of experts and multiplies Lever 7 speedup); **REJECT (for default 4.5-bpw Path A) / DEFER (cloud niche)** Lever 6 (Domain Pruning `128 → 77` experts still requires **`8.79 GiB`** at locked 4.5/8.25 bpw—failing 8 GB VRAM fit by `4.13–5.98 GiB` `[DEAD_ENDS #11, #38]` and impossible to QLoRA-heal locally on 8 GB VRAM / 16 GB RAM).

---

## 1. Proposed Kernel / Math Path

### 1.1 Runtime Stacking Kernel Hooks & Strict Safety Matrix (`[GUIDE §8 Levers 1 & 3]`, `[DEAD_ENDS #25, #32, #39]`)
- **Pass-Counter Vector Steering (`CB_2PASS / CB_3PASS / CB_4PASS`, Strictly Per-Prompt):**
  - Inside `Fused_LoopedCore_PreAttn` (layers 6–17), add `pass_steer_alpha * steer_vec[2304]` (`4.6 KB` FP16 L0-pinned) inside the existing FP32 accumulator (`[DEAD_ENDS #25]`): **`+1` `v_fma_f32` cycle, `+0` VGPRs, `+0` dispatches**.
  - **Why Dynamic Mid-Sequence 2-Pass Switching Is Impossible:** Skipping Pass 2 omits **2 of the 8 global KV cache visits** (`[GUIDE §8 Lever 1]`, freeing `398 MiB` = `+93` NVFP4 VRAM slots at 264k `K3/V3`). Switching `2-pass → 3-pass` mid-generation leaves `150k+` tokens of missing global KV for those 2 visits unless re-prefilled! Steering depth MUST lock per prompt via `CB_2PASS` (`298` dispatches, `6` Wayland submits), `CB_3PASS` (`396`, `8` submits), or `CB_4PASS` (`494`, `10` submits).
- **Per-Token `ResSkip` (`k ∈ [6, 8]`):** Executed dynamically every layer inside `Fused_PostAttn_Router_ERT` (`+0` dispatches), unconditionally retaining ranks `1–6` and `100%` of `LOC_VRAM_SLOT` hits (except explicit Prose-Max mode), atomically updating `skipped_disk_count` in `M_REBAR` so `(disk_misses + skipped_disk_count) / routes > 30%` triggers a 32-token `k = 8` domain-shift warmup (`[DEAD_ENDS #32]`).

| Workload Profile | KV Format (`battle-04`) | Pass Depth | `ResSkip` (`k ∈ [6, 8]`) | Quest Top-25% (`>=128k`) | Prompt-Lookup (`M = 3/4`) | Forbidden Combinations (`[DEAD_ENDS #39]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Coding (`8k–264k`)** | `K4/V3` Full-Scan | **3-Pass** | Headless OFF; Wayland `LOC_DISK` `w < 0.04` | **OFF** | **ON** (`1.5×–2.3×` edits) | 2-Pass, Quest, VRAM-drop |
| **Hard Multi-Hop / Math** | `K4/V3` Full-Scan | **3-Pass** *(or 4-Pass)* | **OFF (`k = 8` strict)** | **OFF** | **ON** *(verbatim only)* | 2-Pass, ResSkip, Quest |
| **264k NIAH / RAG** | `K4/V3` *(or `K3/V3` if ≥92%)* | **3-Pass** | Headless OFF; Wayland `LOC_DISK` `w < 0.04` | **OFF** | **ON** *(massive RAG gain)* | 2-Pass + Quest (`[DEAD_ENDS #39]`) |
| **Long-Form Prose (`8k–264k`)** | `K3/V3` Full-Scan | **2-Pass** (`+93` slots) | Wayland `w < 0.07` disk / `0.05` RAM | **OFF** | **ON** | 2-Pass + Quest together |
| **Fast-Skim `>=128k` (Opt-In)** | `K3/V3` + `33 MiB` BBox | **3-Pass** | Wayland `LOC_DISK` `w < 0.05` | **ON** (`-5.2 ms/tok`) | **ON** | 2-Pass + Quest together |

### 1.2 Zero-VRAM Prompt-Lookup (`M = 1 ↔ 3/4`) Kernel & Indirect Pipeline (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5, #22]`)
- **Core-0 Suffix-Match Drafter (`0 B` VRAM):** Maintains a `1.05 MiB` rolling-hash / suffix index over the `264,192` `uint32` token IDs in Zen 3's 32 MB L3 cache (`< 15 µs` lookup). Proposes `M - 1` draft tokens ONLY on an **exact `>= 5`-gram suffix match** AND when rolling 16-token `vram_hit_rate >= 88%` (`disk_miss_rate <= 3%` Wayland; `>= 92%` Headless for `M = 4`), with a 32-token cooldown if rolling acceptance `α < 0.45`.
- **In-Register Unique-Expert Compaction & Causal Mid-Step NVMe Abort (`Fused_PostAttn_Router_ERT`):**
  - Instead of running `M × 8 = 24–32` redundant expert GEMVs, 1 Wave32 inside `Fused_PostAttn_Router_ERT` computes all `M <= 4` Top-8 routes, **deduplicates the `<= 32` expert IDs in registers (`~30` cycles)** via bitonic sort/compaction into `U_vram` unique VRAM experts with a `4-bit` token mask `tok_mask[u]`, and writes `grid.y = U_vram` directly into `VkDispatchIndirectCommand`.
  - **Solving `[GUIDE §8 Lever 7]`'s Causality Trap:** You cannot know Layer `L`'s draft-token residency before running Layers `0..L-1`. If any *draft* token (`m >= 1`) hits a `LOC_DISK_ONLY` NVMe expert (`1.0–2.0 ms`) while base token `m = 0` hits VRAM/RAM, `Fused_PostAttn_Router_ERT` immediately sets `active_M = 1` in `M_REBAR` for remaining layers—dropping the draft speculatively at **zero NVMe penalty**!
- **Non-WMMA `16(N) × 4(M)` Tiny-GEMM Kernel (`[GUIDE §5 #4]`):**
  - At `M = 2..4`, `16×16×16` WMMA wastes `75%–87.5%` of rows. Reuse Battle #1–#2's locked **`M < 20` non-WMMA Wave32 NVFP4/MXFP8 tiny-GEMM** (`16(N) × 4(M)` register tile, `<= 72` VGPRs = **`14` waves/SIMD32, `0 B` LDS, `0 B` scratch**): loads each unique expert's weights **ONCE** via `s_clause` + `global_load_b128` (`uvec4` BDA) and computes up to 4 active masked tokens via `v_pk_fma_f16` (overflow-safe `2^7 × 2^7` or FP32 rescale `[DEAD_ENDS #18]`).
  - Cold `LOC_RAM_SLOT` unique experts have `m_cnt <= 4 <= M_break` (`battle-03/verdict-card.yaml`: `M_break = 7–12` NVFP4 / `11–16` MXFP8) → execute **100% on 5-core no-SMT Zen 3 AVX2 (`140–222 µs`)**, returning `m_cnt × 9.2 KB <= 36.8 KB` FP32 ReBAR partials (`<= 3.1 µs` PCIe `[DEAD_ENDS #25]`).
  - **Wayland Safety (`[DEAD_ENDS #22]`):** Pre-record `CB_VERIFY_M4` using the exact same **6-layer Inkling-block submits (`6/8` submits Wayland → `~2.5–6 ms/chunk << 16.6 ms`; `1` submit Headless)**—`+0` dispatches (`396` total), `0` runtime command-buffer recording!

### 1.3 Physical Silicon Tuning vs. Offline Moonshots (`[GUIDE §3 Idea 9, §8 Levers 5 & 6]`)
- **Lever 5 (Physical Silicon Wall — `ACCEPT`):** Unlock `amdgpu.ppfeaturemask=0xffffffff` (LACT/sysfs) for RX 7600 GDDR6 `2,250 → 2,350–2,400 MHz` (`288 → 300.8–307.2 GB/s`, **`+4.4%–6.7%` lossless universal decode**), core undervolt (`-30` to `-75 mV`) + fan curve (`<= 80°C` junction to prevent 264k prefill throttle), and 5600X DDR4 XMP 3200–3600 MT/s 1:1 FCLK (`~34 → 38–44 GB/s`, **`+15%–25%` faster AVX2 cold misses**). Strictly gated against **GDDR6 EDC/ECC silent retry slowdowns** (lock clock `25 MHz` below the empirical bandwidth-inflection knee!).
- **Lever 6 (Domain Pruning `128 → 77` + QLoRA — `REJECT` at 4.5 bpw / `DEFER` Cloud-Only):** At locked 4.5/8.25 bpw (`[DEAD_ENDS #11]`), `40%` pruning still weighs **`8.79 GiB`** (`1,540 × 4.273 MiB = 6.43 GiB` + `308 × 7.832 MiB = 2.36 GiB`)—overflowing Battle #4's `4.66 GiB` Headless / `2.81 GiB` Wayland 264k expert budget by `4.13–5.98 GiB` (`[GUIDE §8 Lever 6]`'s `5.0–5.5 GB` only held under destructive 2–3 bit quant!). QLoRA healing `16B` active/pruned params across 48 visits is impossible locally on 8 GB VRAM / 16 GB RAM, while Headless ALREADY has `0%` NVMe unpruned.
- **Idea 9 (Sticky-Expert Router LoRA $\mathcal{L}_{\text{sticky}} = \lambda \sum_t \|S_t - S_{t-1}\|_2$ — `DEFER` Cloud Phase 3):** Only `7.08M` total router params (`<1M` rank-16 LoRA = `11 MB` AdamW states), preserves **100% of all 3,072 experts**, and raising token-to-token overlap `ρ: 0.45 → 0.80` shrinks `M = 3` unique experts from `16.2 → 11.2`—boosting Prompt-Lookup speed from `1.73× → 2.21×`! Deferred strictly to cheap cloud GPU validation (`~1× L40S/A6000`, since 48-visit activation checkpointing still stresses 8 GB VRAM locally) gated on `HumanEval+ drop <= 1.0%` (preventing syntax-transition mode collapse).

---

## 2. Register, Bandwidth & Break-Even Budget (`gfx1102` + 5600X)

### 2.1 Prompt-Lookup Kernel VGPR Budget (`1,024` VGPRs/SIMD32, `[DEAD_ENDS #1]`)
- **`Fused_PostAttn_Router_ERT_CompactM4`:** `48` VGPRs (`16` waves/SIMD32, `0 B` LDS, `0 B` scratch; bitonic in-register dedup of `<=32` expert IDs in `~30` cycles).
- **`Batched_Indirect_GateUpSwiGLU_TinyGEMM` (`M = 2..4`):** `16(N) × 4(M)` tile = `16` `b128` load bufs + `16` FP32/FP16 accumulators (`4` tokens × `2` gate/up × `2` packed) + `16` act/unpack + `20` ptrs/masks = **`68` VGPRs (`72` bucket = `14` waves/SIMD32, `0 B` LDS, `0 B` scratch)**.
- **`Batched_Indirect_DownProj_TinyGEMM` (`M = 2..4`):** `16` load bufs + `8` accumulators + `16` act/unpack + `16` misc = **`56` VGPRs (`72` bucket = `14` waves/SIMD32, `0 B` LDS, `0 B` scratch)**.

### 2.2 Exact Prompt-Lookup Unique-Expert Union & Break-Even Surface (`288 GB/s` GDDR6)

*Bandwidth composition (`battle-04/verdict-card.yaml`): **8k** = `1.84 GB` MoE (`54.4%`, scales by `U(M)/8`) + `1.54 GB` dense+KV (`45.6%`, `1.00×` amortized); **264k (`K3/V3`)** = `1.84 GB` MoE (`36.3%`) + `3.23 GB` dense+KV (`63.7%`, `1.00×` amortized!). Overlap regimes: Realistic verbatim `ρ = 0.45` (`U = 12.4, 16.2, 19.6`) vs. Independent worst-case `ρ = 0.06` (`U = 15.5, 22.5, 29.1`). Speedup = `(1 + (M-1)α) / B_ratio(M)` at `100%` VRAM hit.*

| Draft Batch `M` | `U(M)` Unique Experts (`ρ=0.45` / Indep.) | `8k` `B_ratio(M)` | `8k` Break-Even `α_min` | `8k` Burst @ `α=0.85` | `264k` `B_ratio(M)` | `264k` Break-Even `α_min` | `264k` Burst @ `α=0.85` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M = 2`** *(1 draft)* | `12.4` / `15.5` | `1.30×` / `1.51×` | `0.30` / `0.51` | **`1.42×`** / `1.23×` | **`1.20×`** / `1.34×` | **`0.20`** / `0.34` | **`1.54×`** / `1.38×` |
| **`M = 3`** *(Wayland Max)* | `16.2` / `22.5` | `1.56×` / `1.99×` | `0.28` / `0.50` | **`1.73×`** / `1.36×` | **`1.37×`** / `1.66×` | **`0.19`** / `0.33` | **`1.97×`** / `1.63×` |
| **`M = 4`** *(Headless Max)* | `19.6` / `29.1` | `1.79×` / `2.44×` | `0.26` / `0.48` | **`1.98×`** / `1.45×` | **`1.53×`** / `1.96×` | **`0.18`** / `0.32` | **`2.32×`** / `1.81×` |

### 2.3 End-to-End Stacked Throughput Envelope (`230–245 GB/s` Stock / `245–261 GB/s` Lever 5 GDDR6 OC)

| Profile (`battle-01`–`04` Base + Battle #5 Levers) | `8k` Bytes/Tok | `8k` Decode (Stock / OC) | `264k` Bytes/Tok (VRAM-Hit) | `264k` Headless VRAM-Hit (Stock / OC) | `264k` Wayland Effective |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Coding (`3-Pass + K4/V3 + k=8`)** | `3.38 GB` | `68–72` / **`72–77 tok/s`** | `5.33 GB` | `43–46` / **`46–49 tok/s`** | `20–28 tok/s` (`+50%–130%` edits w/ Lookup) |
| **Prose (`2-Pass + K3/V3 + ResSkip`)** | `2.22 GB` | **`104–110`** / **`110–118 tok/s`** | `3.43 GB` | **`67–71`** / **`71–76 tok/s`** | **`28–40 tok/s`** (`+93` VRAM slots from 2-Pass!) |
| **Fast-Skim `>=128k` (`3-Pass + K3/V3 + Quest25`)** | — | — | `3.81 GB` | **`60–64`** / **`64–68 tok/s`** | **`26–38 tok/s`** |

---

## 3. Why Competing Paths Lose Here

1. **Why Dynamic Mid-Sequence 2-Pass Switching & 3-Way Lossy Stacking Lose:** Mid-sequence `2-pass → 3-pass` transitions hit unpopulated Pass-2 global KV caches (forcing full re-prefill); stacking `2-Pass + Quest Top-25% + aggressive k = 6` simultaneously violates `[DEAD_ENDS #39]` and collapses 264k retrieval and multi-hop reasoning.
2. **Why Ungated Speculation (`[DEAD_ENDS #5]`) & `M = 2..4` WMMA Lose:** Running `M = 3–4` speculation without exact `>=5`-gram matching, `vram_hit_rate >= 88%` pre-gating, and mid-step `LOC_DISK_ONLY` draft abort expands `48 × 22.5` unique experts into `39+` Wayland NVMe misses (`+43 ms` stall → `0.5×` slowdown!); using `16×16×16` WMMA at `M = 2..4` wastes `75%–87.5%` of matrix rows (`[GUIDE §5 #4]`), whereas our `<=72`-VGPR non-WMMA tiny-GEMM runs at 14 waves/SIMD32 with zero padding.
3. **Why Unverified GDDR6 OC & Local 4.5-bpw Domain Pruning Lose:** Blind GDDR6 overclocking triggers silent RDNA 3 EDC replay retries (slower than stock `288 GB/s` + silent bit-flips); Lever 6 domain pruning still weighs `8.79 GiB` at 4.5/8.25 bpw (failing 8 GB VRAM fit `[DEAD_ENDS #11, #38]`), requires cloud A100/H100 QLoRA healing, and destroys out-of-domain recall when Headless ALREADY achieves `0%` NVMe unpruned.

---

## 4. Falsifiable Validation Test (`[GUIDE §9.1–§9.5]`)

Run this **<= 2-hour Phase 0 Battle #5 Verification Suite** on RX 7600 + Ryzen 5 5600X CachyOS:

1. **Prompt-Lookup `M = 2..4` Tiny-GEMM RGA Audit & Union Break-Even Sweep (`[GUIDE §9.2–§9.3]`):**
   - Compile `router_compact_m4.comp`, `batched_gate_up_tinygemm_m4.comp`, and `batched_down_tinygemm_m4.comp` via `rga -s vk-offline --asic gfx1102` + `RADV_DEBUG=shaders`. **Pass:** `ScratchSize == 0`, `VGPRs <= 72` (`>=14` waves/SIMD32), `LDS == 0`.
   - Replay real coding/RAG + novel-prose traces at `M ∈ {1, 2, 3, 4}` (`8k` and `264k`) measuring empirical `U(M)`, `α`, mid-step `LOC_DISK_ONLY` abort rate, and Wayland 60 Hz frame pacing (`CB_VERIFY_M4`, `6/8` submits). **Pass:** `>= 1.40×` wall-clock burst on code/RAG (`<= 2%` regression on novel prose via `>=5`-gram gate), `0` dropped Wayland frames (`>16.6 ms`).
2. **Lever 5 GDDR6 EDC/ECC Roofline & DDR4 Stability Gate (`[GUIDE §8 Lever 5, §9.1]`):**
   - Sweep RX 7600 GDDR6 clocks `2,250 → 2,400 MHz` (`+25 MHz` steps) under LACT (`amdgpu.ppfeaturemask=0xffffffff`) running streaming GDDR6 roofline + SHA-256 buffer checksum + 30-min 264k thermal soak (`<= 80°C` junction); run 1-hour `y-cruncher VT3` on 5600X XMP/1:1 FCLK. **Pass:** Monotonic bandwidth gain to **`>= 300 GB/s`** (`>= 245 GB/s` sustained decode) with **0 checksum/EDC regressions** and **`>= 38 GB/s`** DDR4 (`M=1` AVX2 NVFP4 `<= 130 µs`).
3. **Stacking Safety Matrix Quality Gate (`[GROUND_TRUTH §3 #3]`):**
   - Evaluate all 5 profile rows on WikiText-2, 164 HumanEval+, 200 MATH-500, and 4-needle 264k RULER/NIAH against 3-pass FP16-KV `k=8` reference. **Pass:** Coding profile `KL <= 0.015`, HumanEval+ drop `<= 1.0%`, 264k NIAH `>= 95%`; Prose (`2-Pass + K3/V3 + ResSkip`) `KL <= 0.05`, `ΔPPL <= +0.50`, `>= 100 tok/s` @ 8k; verify `2-Pass + Quest25` breaches NIAH (confirming `[DEAD_ENDS #39]`).
