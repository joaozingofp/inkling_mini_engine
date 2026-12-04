# Battle #1 — Round 1 Position Brief (`@kernel-architect`)

**Verdict:** **Path B (Corrected)** wins end-to-end across 8k–264k context on the RX 7600 (`gfx1102`) under Navi 33's 128 KB VGPR/SIMD ceiling—**provided three mandatory architectural corrections are enforced**: (1) **dual-block FWHT (256-block for `hidden_dim = 2304`, 128-block for `intermediate_size = 1152` and `head_dim = 128`)** to fix the `1152 % 256 != 0` divisibility mismatch without 11.1% zero-padding waste, (2) a **unified `16(N) × 32(K)` WMMA-lane pre-packed INT4 layout** consumed directly by prefill `v_wmma_i32_16x16x16_iu4`, `<12` tail-expert tiny-GEMM, batch-1 Wave32 `v_dot4_i32_iu8` (W4A8) decode GEMV, and 5600X AVX2 cold-expert fallback with **zero weight duplication**, and (3) a **quality-gated precision policy** for Inkling's final 4 MXFP8 layers (starting at Path B's two-pass split-W4A8 and escalating strictly to `v_wmma_i32_16x16x16_iu8` W8A8 on layers 20–23 only if KL divergence breaches the guardrail).

Path A (Native NVFP4 `e2m1` bit-shift GEMV + FP16 WMMA prefill) ties Path B on pure batch-1 GDDR6 saturation on layers 0–19 and remains valuable as a zero-conversion Phase 1 reference baseline `[GUIDE §4]`, but **loses decisively (~1.9×–2.1× slower prefill compute, worse VGPR pressure, and no shared FWHT primitive for 264k TurboQuant KV)** across the full 8k–264k envelope.

---

## 1. Proposed Kernel / Math Path

### 1.1 Quantization, Rotation & Data Layout (Fixing the `1152` Block-Size Bug)
- **Offline Dual-Block Walsh-Hadamard Rotation + GPTQ-INT4 (`[GUIDE §6]`, `[GROUND_TRUTH §2]`):**
  - Inkling 2 Mini has `hidden_dim = 2304` (`9 × 256`), `intermediate_size = 1152` (`9 × 128`, **NOT divisible by 256**), and `head_dim = 128` (`[GROUND_TRUTH §2]`). Naively forcing 256-block Hadamard on SwiGLU `down_proj` (`K = 1152`) would require zero-padding to `1280`, wasting **11.1%** of VRAM, GDDR6 bandwidth, and FLOPs across all 3,072 experts.
  - **Fix:** Apply **256-block FWHT** (8 butterfly stages) on `hidden_dim = 2304` inputs (`q/k/v_proj`, `gate_proj`, `up_proj`) and **128-block FWHT** (7 butterfly stages) on `intermediate_size = 1152` (`down_proj`) and `head_dim = 128` (`o_proj` + TurboQuant 3-bit KV `[GUIDE §8 #2]`).
  - Quantize rotated weights once offline via GPTQ to **symmetric INT4 with 1 FP16 scale per 32 columns** (`4.50 bits/param`, identical footprint to NVFP4 `e2m1` block-16 `e4m3`) `[GUIDE §6]`. Never dequantize or re-quantize on the 5600X at runtime `[DEAD_ENDS #3]`, `[GUIDE §6]`.
  - **Sensitive/Non-Quantizable Structures (`[GROUND_TRUTH §2]`):** Rank-64 cross-pass message gates and all 128-expert routers remain strictly **FP16**. Final 4 layers (layers 20–23, natively MXFP8) and any looped-core projection (layers 6–17) showing pass-3 error amplification use **two-pass split-W4A8** (`[GUIDE §6]`), with a quality-gated escape hatch to rotated **W8A8** (`v_wmma_i32_16x16x16_iu8`) on layers 20–23 alone if 4-bit weight compression fails the KL guardrail `[GROUND_TRUTH §3 #3]`.

- **Unified `16(N) × 32(K)` Pre-Packed Weight Tile (`256 bytes/tile`, Zero Duplication):**
  - Store each `16(N) × 32(K)` weight tile offline in exact RDNA 3 `v_wmma_i32_16x16x16_iu4` B-fragment lane order `[GUIDE §5]`, `[GUIDE §6]`: column `n ∈ [0..15]` maps directly to lane `l = n`, holding 32 consecutive K-nibbles (`128 bits = 16 bytes`) contiguously, followed by a packed 32-byte block of 16 FP16 scales (aligned to 4 KiB per expert for `O_DIRECT` + `io_uring` `[GUIDE §7]`).
  - One tile is **256 bytes** (exactly two 128B GDDR6 cache lines). Every consumer reads this **exact same layout** with zero runtime swizzling:
    1. **Prefill WMMA (`≥12` tok/expert):** Lanes `0..15` issue one coalesced `global_load_b128` (`256 B`) into `v[0:3]` (two ready `16×16` B-fragments for `k=0..15` and `k=16..31`); lanes `16..31` load the identical 256 B directly from L1 cache (100% L1 broadcast hit, satisfying Wave32 fragment duplication `[GROUND_TRUTH §1]`, `[GUIDE §5 #2]`).
    2. **Decode GEMV (`M=1`) & `<12` Tail Tiny-GEMM:** Lanes `0..15` load `tile[2k]` (`256 B`) and lanes `16..31` load `tile[2k+1]` (`256 B`) via grouped `s_clause` + `global_load_b128` (`512 B/wave/burst`), 100% coalesced with **zero LDS transpose**.
    3. **5600X CPU AVX2 Cold-Expert Fallback (`[GUIDE §3 Idea 6]`):** `16 × 32` INT4 blocks map cleanly to 256-bit AVX2 `vpmaddubsw` vectors directly in DDR4 over ReBAR write-combining.

### 1.2 Kernel Architecture, Tile Shapes & Instruction Mix

1. **Fused Looped-Core + On-Chip FWHT Epilogue Shader (`[GUIDE §3 Idea 2]`, `[GUIDE §6]`):**
   - Fuse `RMSNorm + DepthMix + LoopGate + ShortConv + Clip + FWHT + Dynamic Quant (INT4/INT8)` (and `SwiGLU + 128-block FWHT + Quant`) into single register-resident shaders to collapse ~8,100 graph nodes/token below `<1,500–2,000` `[GROUND_TRUTH §3 #2]`, `[GUIDE §2.4]`.
   - **In-Register Wave32 FWHT (Zero LDS):**
     - *256-block:* 8 values/lane across 32 lanes → 3 intra-lane butterfly stages (`v_add_f32`/`v_sub_f32`) + 4 DPP stages (XOR 1, 2, 4, 8) + 1 `v_permlanex16_b32` stage (XOR 16). Cost: ~120 cycles (~0.045 µs/wave), **zero extra GDDR6 round-trips**, **zero extra GPU dispatches**.
     - *128-block:* 4 values/lane → 2 intra-lane + 4 DPP + 1 `v_permlanex16_b32` stages. Identical primitive is reused directly by TurboQuant 3-bit KV compression `[GUIDE §8 #2]`.

2. **Prefill Expert-Major WMMA Kernel (`B = 512–1024`, `≥12` tokens/expert, `[GUIDE §3 Idea 4]`, `[GUIDE §5]`, `[DEAD_ENDS #2]`):**
   - GPU-sort routed tokens by `expert_id`; retain residual stream (~2.36 MB at `B=512`) in 32 MB Infinity Cache and stream weights with non-temporal `SLC=1` hints `[GUIDE §3 Idea 4]`, `[GUIDE §9.1]`.
   - **Primary Tile Shape (`W4A4` on layers 0–19):**
     - `M ≥ 32` (hot/average experts): **`2×4` WMMA tile (`32×64` output, `K=32` scale-block step)** using **Recycled `C_i32` Scratch** (two 8-VGPR `C_i32` ping-pong scratch tiles instead of eight live `C_i32` tiles, avoiding a 128-VGPR blowup!).
     - `12 ≤ M < 32` (medium experts): **`2×2` WMMA tile (`32×32` output, `K=32`)** for 10 waves/SIMD32 occupancy.
     - **Instruction mix per `K=32` (`2×4` tile, 131,072 OPs):** `16 × v_wmma_i32_16x16x16_iu4` (16 cycles each = **256 cycles**, 2× FP16 rate `[GROUND_TRUTH §1]`) + `64 × v_cvt_f32_i32` (64 cyc) + `64 × v_fma_f32` (~48–64 cyc with VOPD dual-issue) + `8` scale muls = **~376–392 cycles** → **~58.0 effective TOPS** (66.7% of 87 TOPS peak).
   - **Two-Pass Split-W4A8 Fallback (layers 20–23 & sensitive projections, `[GUIDE §6]`):**
     - Split INT8 activations in-register into `A_lo` (2 VGPRs) and `A_hi` (2 VGPRs) per `16×16` tile.
     - **Instruction mix per `K=32` (`2×4` tile):** `32 × v_wmma_i32_16x16x16_iu4` (**512 cycles**) + `64 × v_lshl_add_u32` (`C_lo + (C_hi << 4)`, 64 cyc) + `64 × v_cvt_f32_i32` (64 cyc) + `64 × v_fma_f32` (64 cyc) = **~688–704 cycles** → **~31.6 effective TOPS**.

3. **Decode (`M = 1`) & `<12` Tail-Expert Bypass Kernel (`[GUIDE §3 Idea 3]`, `[GUIDE §5]`):**
   - WMMA wastes 93.75% of rows at `M=1` and 31%–81% below 12 tokens `[GUIDE §5 #3–#4]`. Both bypass WMMA entirely to a **Wave32 W4A8 `v_dot4_i32_iu8` GEMV / tiny-GEMM**.
   - **Critical Quality Bonus on Decode:** Because `M=1` decode is >20× memory-bandwidth-bound (3.56 FLOPs/byte vs. 75–150 FLOPs/byte VALU ridge), decode runs **W4A8 (INT8 rotated activations)** on *all 48 layer visits* at **zero throughput penalty**, completely eliminating W4A4 activation quantization noise during generation.
   - **Instruction mix per 32 weights/lane:** `s_clause` + `global_load_b128` (4 bursts in-flight = 2 KB/wave) → lightweight signed INT4→INT8 unpack (`v_bfe_i32` / mask-shift-bias, ~2 VALU ops per 4 weights) → `8 × v_dot4_i32_iu8` → per-32-col FP16 scale FMA into FP32 accumulator → final 1-instruction `v_permlanex16_b32` + `v_add_f32` reduction across K-halves (**zero LDS**).

---

## 2. Register, LDS & Bandwidth Budget (`gfx1102` — 128 KB = 1,024 VGPRs/SIMD32)

On Navi 33 (`gfx1102`), Wave32 allocates VGPRs in 24-VGPR steps against **1,024 VGPRs/SIMD32** (max 16 waves/SIMD32) `[GROUND_TRUTH §1]`, `[GUIDE §2.1]`, `[DEAD_ENDS #1]`: `48→16w`, `72→14w`, `96→10w`, `120→8w`, `144→7w`, `168→6w`, `192→5w`.

### 2.1 Per-Kernel VGPR, Occupancy & LDS Budget

| Kernel | Tile / Work | Exact VGPR Breakdown / Wave32 | VGPR Bucket | Waves / SIMD32 | LDS / Workgroup | Scratch Spill |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Path B Prefill W4A4 (`iu4`)** | `2×4` (`32×64`, `K=32`) | `64 C_f32 + 16 C_i32(recycled) + 8 A_i4 + 16 B_i4 + 16 scales/ptrs = 120` | **120** | **8** (960/1024) | 2 KB (A staging) + 8 KB (128-col SwiGLU) | **0 B** |
| **Path B Prefill W4A4 (`iu4`)** | `2×2` (`32×32`, `K=32`) | `32 C_f32 + 16 C_i32 + 16 A(dbl) + 16 B(dbl) + 12 misc = 92` | **96** | **10** (960/1024) | 2 KB | **0 B** |
| **Path B Prefill W4A8 (`iu4`)** | `2×2` (`32×32`, `K=32`) | `32 C_f32 + 16 C_lo/hi + 16 A_lo/hi + 8 B_i4 + 16 misc = 88` | **96** | **10** (960/1024) | 4 KB (A_i8 staging) | **0 B** |
| **Path B Decode GEMV (`M=1`, W4A8)** | `16(N) × 64(K)/burst` | `16 b128_buf(4×) + 8 unpack/act + 4 accum + 12 scales/ptrs = 40` | **48** | **16** (100% max) | **0 B** (DPP/`v_permlanex16`) | **0 B** |
| **Path A Prefill FP16 WMMA** *(contrast)* | `2×2` (`32×32`, `K=16`) | `32 C_f32 + 16 A_f16 + 16 B_f16 + 16 stage + 28 dequant/scales = 108` | **120** | **8** (960/1024) | 4–8 KB | **0 B** |
| **Path A Prefill FP16 WMMA** *(contrast)* | `2×4` (`32×64`, `K=16`) | `64 C_f32 + 16 A_f16 + 32 B_f16 + 28 dequant = 140–160` | **144–168** | **6–7** | 8–16 KB | Risk on spill |
| **Path A Decode NVFP4 GEMV** *(contrast)* | `16(N) × 64(K)/burst` | `16 b128_buf + 12 f16x2/act + 4 accum + 12 e4m3/ptrs = 44` | **48** | **16** (100% max) | **0 B** | **0 B** |

*(Note: WGP LDS ceiling is 128 KB / max 64 KB per workgroup `[GROUND_TRUTH §1]`. Tiling SwiGLU intermediate buffers in 128-column strips keeps LDS at `≤10 KB/workgroup`, supporting ≥8 resident workgroups/WGP without LDS occupancy stalls.)*

### 2.2 End-to-End Bandwidth & Bytes/Token Budget (8k vs. 264k Context)

Inkling 2 Mini activates **5.4B active params/token** across 48 visits (44 visits layers 0–19 + 4 visits layers 20–23), plus **40 fixed local KV visits (~160 MiB FP16)** and **8 global KV visits** (`16,384` KV elements per context token) `[GROUND_TRUTH §2]`. Target GDDR6 effective ceiling: **216–245 GB/s** (75%–85% of 288 GB/s stock; up to ~261 GB/s with OC `[GROUND_TRUTH §1]`, `[GUIDE §8 #5]`).

| Component / Workload Point | Path A (NVFP4 + MXFP8 + Q8/Q4 KV) | Path B (GPTQ-INT4 + W4A8 L20–23 + Shared-FWHT TurboQuant 3-bit KV) | Path B (Quality-Gated W8A8 L20–23 + TurboQuant 3-bit KV) |
| :--- | :---: | :---: | :---: |
| **Weight bpw (avg across 48 visits)** | `4.8125 bpw` (`4.50` L0–19, `8.25` L20–23) | **`4.50 bpw`** (all 48 visits) | `4.833 bpw` (`4.50` L0–19, `8.50` L20–23) |
| **Active Weight Bytes/Token (5.4B active)** | `3.25 GB/tok` (`2.38 GB` on 3.96B MoE+Attn) | **`3.04 GB/tok`** (`-6.5%`; `2.23 GB` core) | `3.26 GB/tok` (`+0.4%` vs Path A) |
| **KV Bytes/Token @ 8k Context** | `0.17 GB` local + `0.11 GB` global = `0.28 GB` | `0.17 GB` local + `0.05 GB` global = **`0.22 GB`** | `0.22 GB` |
| **Total Decode Bytes/Token @ 8k** | `3.53 GB/tok` → **65–70 tok/s** *(full 5.4B)* | **`3.26 GB/tok`** → **71–75 tok/s** *(full 5.4B; 95–110+ tok/s w/ core/skip/2-pass)* | `3.48 GB/tok` → **66–70 tok/s** |
| **KV Bytes/Token @ 264k Context** | `0.17 GB` local + `3.45 GB` global (`Q8/Q4`) = `3.62 GB` | `0.17 GB` local + **`1.61 GB`** global (`3-bit TQ`) = **`1.78 GB`** | `1.78 GB` |
| **Total Decode Bytes/Token @ 264k** | `6.87 GB/tok` *(+ severe VRAM cache starvation)* | **`4.82 GB/tok`** (**-30% GDDR6 traffic** + **~1.9 GB VRAM freed** for ~420+ hot experts) | `5.04 GB/tok` (**-27% GDDR6 traffic**) |
| **Prefill Linear/MoE Effective Rate (`B=512`)** | **~24–28.4 TFLOPS** (VALU-serialized) | **~54–58 TOPS** (W4A4 L0–19, W4A8 L20–23) | **~52–56 TOPS** (`iu8` 43.5T on L20–23) |
| **Prefill Linear Compute @ 264k (2,851 TFLOPs)** | **~100–119 s** | **~49–53 s** (**saves ~50–66 s pure GPU time**) | **~51–55 s** |

---

## 3. Why Competing Paths Lose Here

### 3.1 Why Path A Loses to Corrected Path B Across 8k–264k
1. **Zero VALU/WMMA Overlap Starves Path A's Prefill (`[GROUND_TRUTH §1]`, `[GUIDE §5 #1]`):**
   - Even with an optimal zero-LUT NVFP4 `e2m1`→FP16 bit-shift unpack (`((nib & 7) << 9) | ((nib & 8) << 12)` exploiting IEEE FP16 subnormal `0x0200 = 0.5×2^-14` with `MODE.fp_denorm` FP16 denorms enabled and `2^14` folded into the `e4m3` scale), unpacking 32 weights/lane + applying `e4m3` scales consumes **~52–68 VALU cycles** per `K=16` step.
   - Because RDNA 3 WMMA executes on the **same SIMD vector pipeline** with zero VALU overlap, those ~68 cycles serialize strictly behind the `4 × 32 = 128` WMMA cycles of a `2×2` tile, collapsing FP16 WMMA utilization to `128 / 196 = 65.3%` (**~28.4 TFLOPS**, or **~23.6 TFLOPS** if LDS transpose is needed).
   - Path B eliminates weight-unpacking VALU entirely via offline pre-packed `v_wmma_i32_16x16x16_iu4` (16 cycles/inst), sustaining **~58.0 effective TOPS** (**2.04× Path A**, matching empirical `2.01×–2.27×` RDNA 3 measurements `[GUIDE §6]`). Even Path B's two-pass split-W4A8 fallback sustains **~31.6 TOPS**—beating Path A's FP16 WMMA (`~28.4 TFLOPS`) while cutting MXFP8 weight traffic nearly in half.
2. **4× Larger WMMA Fragment Footprint Hits Navi 33's 128 KB Wall (`[GUIDE §2.1]`, `[GUIDE §5 #2]`, `[DEAD_ENDS #1]`):**
   - FP16 WMMA requires **8 VGPRs per A or B fragment** vs. **2 VGPRs** for `iu4` WMMA. On Navi 33's 1,024 VGPRs/SIMD32, Path A cannot fit a `2×4` FP32-accumulated tile under 128 VGPRs/wave (dropping to 6–7 waves/SIMD32 or forcing lower-precision FP16 OPSEL accumulation). Path B fits `2×4` with full FP32 outer accumulation cleanly at **120 VGPRs/wave (8 waves/SIMD32)** and `2×2` at **92–96 VGPRs/wave (10 waves/SIMD32)** via recycled `C_i32` scratch.
3. **264k Context Amplifies Path A's Missing FWHT Synergy (`[GUIDE §3 Idea 7]`, `[GUIDE §8 #2]`):**
   - At 264k context, global KV cache becomes the #1 VRAM and decode-bandwidth bottleneck. Path B already executes fused in-register **128-block FWHT** inside the attention/norm shaders, unlocking **TurboQuant 3-bit KV** (`~1.5 GiB` vs. `~3.45 GB` Q8/Q4) at zero extra infrastructure cost—cutting 264k decode traffic by ~30% and reclaiming ~1.9 GB of 8 GB VRAM for ~420+ extra hot MoE experts (preventing PCIe/DDR4 thrashing).
4. **Why Naive (Uncorrected) Path B Also Loses If Built Literally:**
   - Naive 256-block FWHT fails on `intermediate_size = 1152` (`1152 / 256 = 4.5`), forcing 11.1% padding waste.
   - Naive `2×4` `iu4` WMMA holding both 8 `C_i32` and 8 `C_f32` tiles simultaneously uses `128+` VGPRs for accumulators alone, spilling straight to scratch VRAM on Navi 33.
   - Naive W4A4 during batch-1 decode throws away free accuracy when W4A8 (`v_dot4_i32_iu8`) is equally bandwidth-bound.
   - Blindly forcing 4-bit weights on native MXFP8 layers 20–23 without a W8A8 quality gate risks breaking the KL guardrail `[GROUND_TRUTH §3 #3]`.

### 3.2 Scorecard Impact Summary (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
1. **Effective GDDR6 Bus Utilization:** **75%–85%+ (216–245 GB/s stock)** on decode via 48-VGPR / 16-wave `s_clause` + `global_load_b128` W4A8 GEMV with zero LDS, plus **-30% total bytes/token at 264k** via shared-FWHT TurboQuant KV.
2. **Dispatch & Launch Efficiency:** **<1,500–2,000 nodes/token**; FWHT + dynamic quant fuses directly into existing RMSNorm/SwiGLU epilogues (**+0 extra dispatches/token**).
3. **Quality Guardrail:** Zero W4A4 noise during decode (free W4A8 GEMV), two-pass W4A8 on sensitive projections/layers 20–23, and hard KL-gated escalation to `iu8` W8A8 on layers 20–23 if needed (cross-pass gates & routers stay FP16).

---

## 4. Falsifiable Validation Test (`[GUIDE §9.1–§9.5]`)

Before committing to the full runtime integration, run this 4-step falsification suite directly on the RX 7600 (`gfx1102`) under CachyOS headless TTY (`profile_standard` DPM `[GUIDE §9.3]`):

1. **RGA v2.15 + `llvm-objdump` Static ISA Audit (`[GUIDE §9.2]`):**
   - Compile all 4 kernels (`prefill_iu4_2x4`, `prefill_iu4_w4a8_2x2`, `decode_w4a8_gemv`, `fused_rmsnorm_fwht_256_128`) targeting `gfx1102`.
   - **Pass Criteria:**
     - `ScratchSize == 0` (zero VGPR/SGPR spills) across all 4 kernels.
     - `prefill_iu4_2x4`: `VGPRs ≤ 120` (≥8 waves/SIMD32); `prefill_iu4_w4a8_2x2`: `VGPRs ≤ 96` (≥10 waves/SIMD32); `decode_w4a8_gemv`: `VGPRs ≤ 48` (16 waves/SIMD32), `LDS == 0`, confirmed `s_clause` grouping around `global_load_b128` and zero LDS instructions.
     - Verify `fused_rmsnorm_fwht_256_128` emits pure DPP + `v_permlanex16_b32` butterflies with `LDS == 0`.
2. **Head-to-Head Prefill Micro-Kernel Roofline (`rocprofv3 --att` SQTT, `[GUIDE §9.3]`):**
   - Benchmark a single Inkling expert SwiGLU (`gate+up: M×2304→M×1152`, `down: M×1152→M×2304`) at `M ∈ {8, 12, 16, 32, 64}` with `SLC=1` weights against Path A's bit-shift NVFP4 + FP16 WMMA kernel.
   - **Falsification Threshold:**
     - Path B `W4A4` MUST sustain **≥48 effective TOPS** at `M=32, 64` and **≥1.75× faster wall time** than Path A FP16 WMMA.
     - Path B `W4A8` MUST sustain **≥28 effective TOPS** and **≥1.10× faster wall time** than Path A FP16 WMMA.
     - At `M < 12`, confirm tiny-GEMM bypass beats WMMA (validating the exact `M=12` crossover `[GUIDE §5]`).
   - *Abort/Pivot Condition:* If SQTT reveals K=32 scale-epilogue stalls dropping Path B `W4A4` below `1.5×` Path A, widen GPTQ group size from 32 → 64 (`~69.5 TOPS` ceiling) and re-test quality.
3. **Batch-1 Decode GDDR6 Saturation Micro-Benchmark (`[GUIDE §9.1]`):**
   - Run 48-layer-equivalent sequential `decode_w4a8_gemv` over a 4 GB VRAM-resident expert pool (exceeding 32 MB Infinity Cache) vs. Path A bit-shift NVFP4 GEMV.
   - **Pass Criteria:** Achieve **≥75%–85% of measured streaming GDDR6 roofline** (≥216–245 GB/s stock) with **≤3% throughput gap** vs. Path A, confirming zero penalty from the unified `16×32` WMMA tile layout.
4. **Quality Guardrail Check (`[GROUND_TRUTH §3 #3]`, `[GUIDE §9.5 #3]`):**
   - Evaluate WikiText-2 + coding/long-context perplexity and token-level KL divergence on 3-pass Inkling 2 Mini against the native NVFP4/MXFP8 reference across: (a) W4A4 L0–19 + W4A8 L20–23 + W4A8 decode, and (b) escalating L20–23 to `iu8` W8A8 if ΔPPL > 0.15 or KL divergence exceeds threshold, and selectively promoting any high-KL looped-core projection (layers 6–17) to two-pass W4A8.
   - *Abort/Pivot Condition:* If 3× looped-core error compounding breaks the KL guardrail even with selective W4A8 promotion on layers 6–17, revert layers 0–19 to Path A's bit-exact NVFP4 bit-shift decode + FP16 WMMA prefill.
