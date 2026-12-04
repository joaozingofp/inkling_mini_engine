# Battle #1 — Round 1 Position Brief (`@algo-hacker`)

**Verdict:** **Path A wins end-to-end across 8k–264k context on RX 7600 (`gfx1102`)**—not because FP16 WMMA beats `v_wmma_i32_16x16x16_iu4` on isolated micro-benchmarks, but because **Path A preserves 100% of the native NVFP4/MXFP8 quality budget (0.000 re-quantization KL)**, avoids the hidden MXFP8 weight-truncation and 3× looped-core activation-noise traps of Path B, hits the exact same 288 GB/s GDDR6 decode ceiling without FWHT epilogue tax, and unlocks multiplicative model-level levers (**2-Pass Steering**, **standalone 128-pt FWHT TurboQuant 3-bit KV**, and **Tail-Expert Skipping**) that beat Path B's Amdahl- and PCIe-capped prefill gains while simultaneously cutting decode latency and 264k KV VRAM.

Path B (`iu4` WMMA + 256-block FWHT + split-W4A8) should **not** be the primary architecture; it is defensible **only** as an optional prefill-only specialization **if and only if** domain expert pruning (`[GUIDE §8 Lever 6]`) eliminates the PCIe streaming wall and strict 3× looped-core KL guardrails pass.

---

## 1. Algorithmic Lever & Exact Compute/Memory Reduction

### 1.1 First-Principles Workload & Bottleneck Accounting (`gfx1102`, 8k–264k)
From `[GROUND_TRUTH §1–§2]` (`hidden_dim = 2304`, `intermediate_size = 1152`, 24 physical layers, layers 6–17 looped 3× → 48 virtual visits, 128 SwiGLU experts/layer = 3,072 physical experts, Top-8 routing, 5.4B active params/token, 20 NVFP4 layers + 4 MXFP8 layers):

- **Exact Weight & Tier Footprint:**
  - Each SwiGLU expert has $3 \times 2304 \times 1152 = 7.96\text{M}$ params ($3,072 \times 7.96\text{M} = 24.46\text{B}$ expert params + $\sim 1.94\text{B}$ dense/attention/router/embed = $26.4\text{B}$ `[GROUND_TRUTH §2]`).
  - At native **4.5 bpp** (`e2m1` + 1 FP8 scale/16 in Path A; or symmetric INT4 + 1 FP16 scale/32 in Path B `[GUIDE §6]`), each expert is **4.48 MB (4.27 MiB)** → 20 NVFP4 layers = **11.47 GB**. (Note: `[GUIDE §7]`'s `~2.4 MiB/expert` corresponds to secondary ~2.5-bit compression, not 4-bit.)
  - Final 4 **MXFP8** layers (512 experts, ~8.25 bpp) = **8.21 MB (7.83 MiB)/expert** → **4.20 GB** total.
  - Native checkpoint weight footprint is **~17.0–17.6 GB**, exceeding RX 7600's 8 GB VRAM (~5.5–6.0 GB usable on desktop; ~7.2–7.5 GB headless `[GROUND_TRUTH §1]`, `[GUIDE §3 Idea 8]`) and forcing **~10–12 GB of cold experts** into the capped RAM/NVMe tiers (`[GUIDE §7]`).
- **264k Global KV Footprint (`[GROUND_TRUTH §2]`, `[GUIDE §3 Idea 7]`):**
  - 40 local sliding-window visits (1,024-tok FP16): **160 MiB** fixed.
  - 8 global visits at 264k tokens ($32\text{ KiB/tok}$ FP16): **8.06 GiB FP16** (instant OOM), **3.27 GiB** at `K Q8_0 / V Q4_0`, **2.27 GiB** at dual `Q4_0`, **1.46 GiB** at TurboQuant 3-bit (`[GUIDE §8 Lever 2]`), and **1.10 GiB** at TurboQuant 3-bit + 2-Pass Steering (`[GUIDE §8 Lever 1]`).

### 1.2 Why Path B's Headline 2× `iu4` Speedup Collapses End-to-End

1. **Batch-1 Decode (8k–264k) Is GDDR6 Bandwidth-Bound — Path B Cannot Beat Physics:**
   - Active arithmetic intensity at $M=1$ is $2\text{ FLOPs} / 0.5625\text{ B} = \mathbf{3.56\text{ FLOPs/byte}}$ vs. RX 7600's FP16 ridge point of $43,500 / 288 = \mathbf{151\text{ FLOPs/byte}}$ (`[GROUND_TRUTH §1]`).
   - Path A's 128 KB VGPR-budgeted native NVFP4 bit-shift Wave32 GEMV already achieves **75%–85% of peak GDDR6 bandwidth (~220–245 GB/s)** (`[GUIDE §2.4]`, `[GUIDE §3 Idea 3]`, `[GUIDE §4]`).
   - The `1.38x–1.53x` decode gain cited in `[GUIDE §6]` was measured against stock `Q4_K_M`, **not** against a fused native NVFP4 bit-shift GEMV. Against Path A at identical 4.5 bpp payload, Path B hits the exact same 288 GB/s GDDR6 wall (300–307 GB/s OC `[GUIDE §8 Lever 5]`), while paying extra overhead for:
     - 16-row `iu4` WMMA waste (93.75% dead rows at $M=1$ `[GUIDE §5 #4]`) and Wave32 A/B fragment duplication across lanes 0–15 and 16–31 (`[GROUND_TRUTH §1]`, `[GUIDE §5 #2]`),
     - 48 virtual passes of fused **256-point FWHT + dynamic activation quantization** (8 butterfly stages across 256 elements = 8 elements/lane or 3 cross-wave LDS stages per norm/SwiGLU epilogue), and
     - **Cold-expert CPU fallback breakage (`[GUIDE §3 Idea 6]`, `[GUIDE §7]`):** Across 128k–264k context, VRAM-evicted cold experts execute on the Ryzen 5 5600X in DDR4 (~40 GB/s AVX2) over ReBAR. Path B's offline **RDNA 3 WMMA lane-swizzled** nibble layout (`[GUIDE §6]`) forces costly runtime un-swizzling on Zen 3 AVX2 (or duplicating weights in 16 GB RAM), whereas Path A's linear NVFP4 blocks decode cleanly via 1-cycle AVX2 `vpshufb` LUTs without violating `[DEAD_ENDS #3]`.
   - Keeping the final 4 layers in native MXFP8 under Path A adds only **~0.12 GB/token** (~0.5 ms at 240 GB/s, 4 of 48 visits) while avoiding Path B's two-pass split-W4A8 double-dispatch tax.

2. **Prefill (8k–264k) Hits Two Walls That Crush Path B's `iu4` Advantage:**
   - **Wall 1 — PCIe Cold-Expert Streaming (`[GROUND_TRUTH §1]`, `[GUIDE §2.5]`):** At macro-batch $B=512$ (`[GUIDE §3 Idea 4]`), $P(\text{expert active}) = 1 - (1 - 8/128)^{512} \approx 100\%$, touching all 3,072 experts every chunk. Streaming ~10 GB of non-VRAM-resident cold experts over 12.5 GB/s PCIe 4.0 x8 costs **~0.80 s/chunk**. Compare compute per 512-token chunk ($512 \times 10.8\text{ GFLOPs} = 5.53\text{ TFLOPs}$):
     - Path A FP16 WMMA (~20 TFLOPS realistic after `e2m1` VALU serialization `[GUIDE §5 #1]` and `<12` tok/expert bypass `[GUIDE §5]`): **0.28 s/chunk**.
     - Path B `iu4` WMMA (~45 TOPS realistic, discounted for split-W4A8 layers `[GUIDE §6]`): **0.12 s/chunk**.
     - At $B=512$, **both paths are 100% PCIe-bound at 0.80 s/chunk (1.00× net Path B speedup)**. Even raising macro-batch to $B=2048$ (22.1 TFLOPs/chunk: 1.10 s Path A vs. 0.49 s Path B, masked by 0.80 s PCIe) caps Path B at **1.37×**, not 2.27×.
   - **Wall 2 — Quadratic Global Attention Amdahl Ceiling at 264k:**
     - Linear/MoE GEMMs over 264k tokens: $264,000 \times 10.8\text{ GFLOPs} = \mathbf{2,851\text{ TFLOPs}}$ (**44.5%**).
     - Causal attention over 264k tokens (8 global visits: $8 \times 6144 \times 264000^2 = 3,426\text{ TFLOPs}$ + 40 local visits: $133\text{ TFLOPs}$): **3,559 TFLOPs (55.5%)**, which executes in FP16 FlashAttention (`[DEAD_ENDS #6]` on-the-fly FP16 rel-pos bias), **not** `iu4` WMMA.
     - By Amdahl's Law, even with infinite PCIe bandwidth and a full 2.0× MoE speedup, Path B caps end-to-end 264k prefill at $1 / (0.555 + 0.445/2) = \mathbf{1.29\times}$.

### 1.3 The Winning Algorithmic Stack on Path A (`[GUIDE §8 Levers 1–3]`)
Instead of spending complexity and quality budget on Path B's `iu4` re-quantization, **Path A + clean model-level levers** cuts total FLOPs, GDDR6 bytes, AND VRAM simultaneously:

| Lever Stacked on Path A | Compute / Memory Reduction | Exact Impact (8k → 264k) | Source |
| :--- | :--- | :--- | :--- |
| **Base Path A** (Native NVFP4 bit-shift GEMV + FP16 WMMA w/ `<12` bypass + native MXFP8 L20–23) | 0.000 weight/act re-quant error; 75–85% GDDR6 util | Decode baseline 95–110 tok/s (VRAM-hit); prefill zero padding waste on tail experts | `[GUIDE §3 Idea 3]`, `[GUIDE §5]` |
| **Lever 1: Pass-Counter Vector Steering (2-Pass Early Exit)** | 48 → 36 virtual visits (**-25% MoE FLOPs, -25% global attn FLOPs, -25% global KV**) | **+33% prefill & decode ceiling across ALL contexts**; frees **~550 MB–820 MB VRAM** at 264k (depending on KV format) | `[GUIDE §8 Lever 1]` |
| **Lever 2: Decoupled 128-pt FWHT TurboQuant 3-Bit KV** | 8 global visits KV: 8.06 GiB FP16 → **1.46 GiB** (**1.10 GiB** w/ Lever 1) | Frees **1.17–2.17 GiB VRAM** vs. Q4/Q8 asymmetric KV → caches **+270–500 more hot NVFP4 experts** in VRAM; cuts 264k decode attention BW **~30–35%** (~5–9 ms/tok saved) | `[GUIDE §8 Lever 2]`, `[GUIDE §3 Idea 7]` |
| **Lever 3: Adaptive Tail-Expert Skipping (`k = 8 → 6` or 92% mass)** | -25% active expert reads; preferentially drops VRAM-miss tail experts | **+20–35% decode** (superlinear by avoiding PCIe/DDR4 misses) | `[GUIDE §8 Lever 3]` |
| **Lever 7: Zero-VRAM Prompt Lookup** (strictly `LOC_VRAM_SLOT`-gated) | 2–3 verified tokens on verbatim spans, zero VRAM cost | **1.3×–2.0×** on code edits/RAG without triggering `[DEAD_ENDS #5]` bandwidth amplification | `[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]` |

**Key Algorithmic Decoupling:** Path B proponents will argue you need Path B's 256-pt FWHT epilogue to reuse it for TurboQuant 3-bit KV (`[GUIDE §8 Lever 2]`). **False.** TurboQuant rotates per-head K/V vectors of **`head_dim = 128`** (`[GROUND_TRUTH §2]`) on only the **8 global attention visits** (6 under 2-pass steering). A 128-point FWHT fits in **4 elements/lane inside a single Wave32** (7 butterfly stages: 5 intra-wave DPP + 2 register-local, **zero LDS, zero cross-wave sync**). Path A gets 100% of TurboQuant's 264k KV savings without ever quantizing activations to INT4 across 48 MoE passes.

### 1.4 Invariant Evaluation Scorecard (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
| Invariant Metric | Path A + Algo Stack (Levers 1–3) | Path B (`iu4` + 256-FWHT + Split-W4A8) |
| :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util (Decode)** | **75%–85%+** (~220–245 GB/s; +5–7% w/ OC `[GUIDE §8 Lever 5]`), plus 25%–44% fewer bytes/tok via Levers 1 & 3 | **65%–78%** (same 4.5 bpp bus ceiling, eroded by 48× 256-pt FWHT/quant epilogues + split-W4A8 double-pass + lane-swizzle CPU mismatch) |
| **2. Dispatch & Launch Efficiency** | **<1,500 nodes/tok** (48→36 visits cuts fused graph nodes another 25% to **~1,125 nodes/tok**, `[GUIDE §3 Idea 2]`) | **~1,800–2,300+ nodes/tok** (two-pass split-W4A8 doubles dispatches on L20–23 & sensitive projections; separate decode/prefill layouts) |
| **3. Quality Guardrail (KL / PPL vs. Native)** | **0.000 base KL**; entire error budget reserved for toggleable, prompt-adaptive Levers 1–3 | **Permanent, non-toggleable base KL tax** (double-quant + MXFP8→INT4 truncation + 3× loop W4A4 drift) **before** any 264k KV compression |

---

## 2. Compounding Quality Risk Assessment

I refuse to hand-wave quality degradation on either path. At 264k context on 8 GB VRAM, **KV compression is mandatory** (8.06 GiB FP16 KV cannot physically fit `[GROUND_TRUTH §1–§2]`). Therefore, the real question is **how each path behaves when stacked with mandatory 264k approximations**.

### 2.1 Why Path B Suffers Non-Linear Compounding Failure on Inkling 2 Mini
1. **Double Re-Quantization Loss (`e2m1` → FP16 → Hadamard → Uniform INT4):** Inkling 2 Mini was natively trained on block-16 non-uniform `e2m1` (`[GROUND_TRUTH §2]`). Re-quantizing to coarser block-32 uniform INT4 (`[GUIDE §6]`) permanently injects baseline weight error even with GPTQ + 256-block Hadamard rotation.
2. **The Hidden MXFP8 Weight-Truncation Trap:** `[GUIDE §6]` pitches split-W4A8 as the quality safety net for Inkling's final 4 MXFP8 layers. **Split-W4A8 only restores 8-bit activations; it STILL crushes native 8-bit MXFP8 weights down to 4-bit INT4.** (Keeping 8-bit weights via 4 `iu4` passes would run at 0.5× FP16 WMMA, defeating Path B.) The final 4 layers were left in MXFP8 natively because output logits and fine-grained syntax boundaries break at 4-bit weight precision.
3. **3× Looped-Core Error Amplification (Layers 6–17):** Unlike standard feedforward LLMs benchmarked in `[GUIDE §6]`, Inkling loops layers 6–17 **three times recursively** (`[GROUND_TRUTH §2]`). Under W4A4, 4-bit activation quantization noise $\epsilon_0$ injected on Pass 0 is fed back through rank-64 cross-pass message gates and 128-expert Top-8 routers in Pass 1 and Pass 2. Even a 1.5%–2% per-visit router rank flip across 48 visits yields a $(1 - 0.02)^{48} = 62\%$ probability of trajectory divergence per token.
4. **Catastrophic Stacking Interaction at 264k Context:**
   - **Path B + TurboQuant 3-bit KV:** Noisy W4A4 hidden states project into 3-bit quantized K/V vectors, compounding attention dot-product variance across 264k keys → severe **Needle-in-a-Haystack (NIAH) / RULER retrieval collapse** and long-range code variable-binding loss.
   - **Path B + 2-Pass Vector Steering (`[GUIDE §8 Lever 1]`):** Pass-counter steering subtracts a calibrated constant cross-pass direction (recovering 2-pass WikiText PPL from ~18.6 to ~10.5–11.1). Because W4A4 perturbs the Pass-0/Pass-1 hidden-state distribution, the steering direction drifts off-axis, re-exposing the 2-pass perplexity cliff.
   - **Path B + Tail-Expert Skipping (`k = 8 → 6`, `[GUIDE §8 Lever 3]`):** W4A4 router-logit jitter swaps ranks 5–8, causing mass-cutoff skipping to drop genuinely needed experts rather than true low-mass tails.

### 2.2 Honest Failure Modes of Path A + Levers 1–3 (and Mitigation Gates)
Path A starts at **0.000 weight/activation KL**, so approximations remain **independent, toggleable per prompt, and bounded**—but stacking all three levers blindly STILL carries concrete risks:
- **Coding & Exact Symbolic Reasoning (e.g., LiveCodeBench, multi-file debugging):**
  - *Risk:* 2-pass steering (`[GUIDE §8 Lever 1]`) causes a measurable dip on hard multi-hop reasoning; `k = 8 → 6` (`[GUIDE §8 Lever 3]`) drops specialized syntax/API tail experts if probability mass is flat across experts 6–8.
  - *Mitigation:* Keep **full 3-pass** (or even **4-pass boost** via adding the steering vector `[GUIDE §8 Lever 1]`) on hard coding/reasoning prompts; gate tail-expert skipping strictly by **cumulative softmax mass $\ge 0.93$** (never blind `k = 6` when entropy is high); use `K Q8_0 / V Q4_0` at $\le 64\text{k}$ context and switch to TurboQuant 3-bit KV above 64k where VRAM pressure demands it.
- **Long-Form Technical Prose & 128k–264k Retrieval:**
  - *Risk:* TurboQuant 3-bit KV (`[GUIDE §8 Lever 2]`) + 2-pass steering (dropping 2 of 8 global attention visits) can degrade exact verbatim recall of obscure tokens buried at 200k+ depth.
  - *Mitigation:* On 128k–264k retrieval, keep **TurboQuant 3-bit KV** (mandatory for VRAM) with **3-pass full depth** when exact recall is required, or keep the first 128 sink tokens + last 1,024 local window in full FP16 (only +160 MiB `[GROUND_TRUTH §2]`).
- **Compounding Ceiling Rule:** Never stack more than **two lossy levers simultaneously** on hard coding/reasoning (e.g., `Path A [0 loss] + TurboQuant 3-bit KV` OR `Path A [0 loss] + 2-Pass Steering + Q8/Q4 KV`). Under Path B, W4A4 ALREADY consumes 1.5–2.0 slots of your quality budget before you even compress KV!

### 2.3 Honest Concessions to Path B / Kernel Engineers
- On **short-context prefill (8k–32k)** with a **domain-pruned 100%-VRAM-resident checkpoint** (`[GUIDE §8 Lever 6]`, zero PCIe streaming) OR ultra-large macro-batches ($B \ge 4096$), Path A's FP16 WMMA genuinely forfeits ~1.5×–2.0× MoE GEMM throughput due to zero WMMA/VALU overlap (`[GROUND_TRUTH §1]`, `[GUIDE §5 #1]`) and higher VGPR pressure (24 VGPRs/tile for FP16 A/B/C vs. 12 VGPRs/tile for `iu4` A/B + INT32 C, forcing Path A to 2×2 or 2×4 tiles under 128 KB/SIMD `[GUIDE §5 #2]`, `[DEAD_ENDS #1]`).
- Native MXFP8 on layers 20–23 costs ~1.9 GB extra cold storage across the 3-tier ERT (`[GUIDE §7]`), though 3× loop-core weighting naturally keeps those single-pass cold experts out of precious VRAM slots.

---

## 3. Co-Design Hooks (Kernel & Slot-Scheduler Contracts)

To make **Path A + Levers 1–3** saturate Navi 33's 128 KB VGPR/SIMD limit (`[GROUND_TRUTH §1]`, `[DEAD_ENDS #1]`) across 8k–264k context, the kernel and systems engineers must expose six concrete hooks:

1. **Dual-Path Kernel Dispatch Contract (Path A Core, `[GUIDE §3 Idea 3]`, `[GUIDE §5]`):**
   - **Decode & `<12` tok/expert Prefill Tail:** 128 KB VGPR-budgeted Wave32 native `e2m1` bit-shift GEMV/tiny-GEMM (`s_clause` + `global_load_b128` + DPP/`v_permlane16` reduction, zero LDS, fused expert scales), plus native MXFP8 (`e4m3` + E8M0 scale) variant for layers 20–23. Linear block-16 layout must remain **directly readable by Zen 3 AVX2** (`[GUIDE §3 Idea 6]`, `[DEAD_ENDS #3]`) with zero lane un-swizzling.
   - **Prefill $\ge 12$ tok/expert:** 2×2 or 2×4 tiled FP16 WMMA strictly bounded to **$\le 112$ VGPRs/wave** (verifiable via RGA v2.15 `[GUIDE §9.2]` for zero scratch spills under `[DEAD_ENDS #1]`), using OPSEL FP16 accumulation packing and `SLC=1` non-temporal weight loads so the $B=512$ residual stream (~2.36 MB) stays resident in the 32 MB Infinity Cache (`[GUIDE §3 Idea 4]`).
2. **Fused Looped-Core Shader with Runtime Pass-Steering Hook (`[GUIDE §3 Idea 2]`, `[GUIDE §8 Lever 1]`):**
   - Expose a per-request uniform `pass_steer_alpha ∈ {-1.0 (2-pass), 0.0 (3-pass), +1.0 (4-pass)}` inside the fused cross-pass message gate (kept strictly in FP16 `[GROUND_TRUTH §2]`). When `alpha = -1.0`, skip Pass 2 completely (cutting graph nodes from ~1,500 to **~1,125/tok** and freeing 2 of 8 global KV slot pools dynamically).
3. **Standalone Register-Only 128-pt FWHT KV Epilogue (`[GUIDE §8 Lever 2]`):**
   - Implement a 7-stage register-local Wave32 Walsh-Hadamard butterfly (`4 elements/lane`, zero LDS, $\le 64$ VGPRs/wave) fused into the RoPE + KV-store shader **exclusively on the 8 global attention layers**, outputting TurboQuant 3-bit packed codes + per-head scales (with runtime toggle to `K Q8_0 / V Q4_0` below 64k context `[GUIDE §3 Idea 7]`).
   - Fuse on-the-fly FP16 relative-position bias (`[DEAD_ENDS #6]`) and on-the-fly inverse 128-pt FWHT into the FlashAttention Q-projection/score loop so K/V never materialize in FP16 in GDDR6.
4. **Entropy-Gated Tail-Expert Skipping in GPU Router Kernel (`[GUIDE §8 Lever 3]`):**
   - Fuse Top-8 softmax + cumulative-mass cutoff (`p_cum >= 0.93`, bounded to `k ∈ [6, 8]`) directly in the FP16 router shader. Output variable `active_k` per token so ERT lock acquisition (`LOCKED_IN_PASS`, `[GUIDE §7]`) never fetches or locks skipped cold tail experts.
5. **Loop-Stability Prefetch & 3×-Weighted ERT Hints (`[GUIDE §7]`, `[GUIDE §8 Lever 4]`):**
   - Feed Pass-0 expert IDs on layers 9–12 (~90% pass-to-pass stability) into `io_uring` (`O_DIRECT`, `IORING_OP_READ_FIXED`) prefetch queues for Pass 1/2; suppress prefetch speculation on high-churn Layer 18 (50–70% churn). Maintain `3×` heat weighting on layers 6–17 so single-pass MXFP8 layers 20–23 do not evict 3×-hot NVFP4 core experts.
6. **Zero-VRAM Prompt-Lookup Residency Gate (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`):**
   - Expose a fast read of the 24 KB L1-resident ERT (`[GUIDE §7]`) to the CPU N-gram matcher: verify 2–3 speculative draft tokens **only** if 100% of their routed experts carry `LOC_VRAM_SLOT`, immediately bypassing on any RAM/NVMe miss.

---

## 4. Falsifiable Quality + Speed Experiment

Before committing weeks to either custom `iu4` rotated GPTQ pipelines (Path B) or full-stack Path A shader optimization, run a **4-stage falsification protocol** on the exact RX 7600 + Ryzen 5 5600X CachyOS headless TTY setup (`[GUIDE §3 Idea 8]`, `[GUIDE §9.1–§9.5]`):

### 4.1 Evaluation Slices (Fixed Seed, Native NVFP4/MXFP8 FP16-Accumulation Reference)
1. **Perplexity & Distribution Drift:** WikiText-2 (4k stride) + 500k-token C++/Python/Rust repo corpus + 200k-token long-form technical prose.
2. **Coding & Reasoning Accuracy:** LiveCodeBench / HumanEval+ (164 problems, `pass@1` greedy) + GSM8K/MATH-500 subset (200 problems, multi-step reasoning — specifically stresses layers 6–17 3× loop stability).
3. **Long-Context Retrieval (8k, 32k, 128k, 264k):** RULER / multi-needle NIAH (4 needles at 10%/35%/65%/90% depth, 20 trials per context length).
4. **Speed & Hardware Telemetry (`[GUIDE §9.2–§9.5]`):**
   - Static ISA audit via **AMD RGA v2.15** (`gfx1102`): verify 0 VGPR/SGPR spills and $\le 128\text{ KB/SIMD}$ occupancy for both Path A (FP16 WMMA + `e2m1` GEMV) and Path B (`iu4` WMMA + 256-FWHT).
   - Runtime profiling via **`rocprofv3`** (`power_dpm_force_performance_level=profile_standard`, `--att` SQTT) and **RGP** (Mesa RADV) at batch-1 decode and prefill ($B=512$ and $B=2048$) across 8k and 264k contexts, measuring GDDR6 GB/s, PCIe stall fraction, and dispatch count/token.

### 4.2 Exact Matrix of Tested Configurations
- **Ref:** Native NVFP4 (L0–19) + MXFP8 (L20–23), FP16 KV (where fits) / `K Q8_0 V Q4_0` reference.
- **A0:** Path A baseline (`e2m1` bit-shift GEMV + FP16 WMMA `<12` bypass + native MXFP8 L20–23).
- **A1:** Path A + TurboQuant 3-bit KV (128-pt FWHT) + 2-Pass Steering + Mass-Gated `k ∈ [6,8]`.
- **B0:** Path B baseline (256-block Hadamard GPTQ-INT4 `iu4` WMMA + split-W4A8 on L20–23 & routers).
- **B1:** Path B + TurboQuant 3-bit KV + 2-Pass Steering + Mass-Gated `k ∈ [6,8]` (realistic 264k stack).

### 4.3 Hard Pass / Fail Decision Thresholds
| Metric | Mandatory Pass Gate (vs. `Ref`) | Falsification Trigger (Path B Rejected / Path A Revisited) |
| :--- | :--- | :--- |
| **Token-level KL Divergence** (WikiText + Code) | $\text{KL} \le 0.03$ (base); $\le 0.06$ (full 264k stack) | **Reject Path B** if `B0` $\text{KL} > 0.03$ OR `B1` $\text{KL} > 0.08$ (proves compounding 3× loop + MXFP8 truncation collapse). |
| **WikiText-2 / Code PPL Delta** | $\Delta\text{PPL} \le +0.25$ (base); $\le +0.60$ (264k stack) | **Reject Path B** if `B0` $\Delta\text{PPL} > +0.30$ on code OR `B1` exhibits super-additive PPL jump ($> 1.5\times$ sum of individual deltas). |
| **Coding `pass@1` & Reasoning** | $\le 1.5\%$ absolute drop vs. `Ref` | **Reject Path B** if `B0`/`B1` drops $> 2.0\%$ on HumanEval+ or MATH-500. |
| **264k NIAH / RULER Recall** | $\ge 92\%$ exact needle retrieval | **Reject Path B** if `B1` drops $> 5\%$ below `A1` at 128k–264k. |
| **End-to-End Speed (8k & 264k)** | Path A decode $\ge 75\%$ GDDR6 ceiling ($\ge 216\text{ GB/s}$); `<1,500` dispatches/tok | **Adopt Path B ONLY for prefill** if and only if `B0` passes ALL quality gates above **AND** delivers $\ge 1.35\times$ end-to-end wall-clock TTFT speedup at 32k–264k under realistic 8 GB VRAM + 12.5 GB/s PCIe constraints (i.e., proving PCIe & FlashAttention do not mask `iu4` gains). |
