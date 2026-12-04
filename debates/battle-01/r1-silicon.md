# Battle #1 — Round 1 Audit (`@silicon-redteamer`)

**Verdict:** **Path A wins end-to-end across 8k–264k context on Navi 33 (`gfx1102`) — but ONLY after fixing four latent traps in `GUIDE.md`. Path B FAILS silicon, dimensional, and system-I/O audit as specified.**

---

## 1. Hard Roofline / Resource Check

All numbers below are derived strictly from `GROUND_TRUTH.md` (`gfx1102`: 32 CUs / 64 SIMD32, 128 KB = 1,024 VGPRs/SIMD, 128 KB LDS/WGP, 2 MB L2 + 32 MB IC, 8 GB GDDR6 @ 288 GB/s, PCIe 4.0 x8 @ 12.5 GB/s, 5600X + 16 GB DDR4 @ 40 GB/s; Inkling 2 Mini: `H=2304`, `I=1152`, 24 physical / 48 virtual layers, 128 SwiGLU experts/layer, Top-8, 3,072 experts, 5.4B active/token).

### 1.1 Corrected Weight Footprints & VRAM Residency (Refuting `[GUIDE §7]`'s 2.4 MiB/Expert Error)
- **Single SwiGLU Expert Parameters:** $3 \times 2304 \times 1152 = 7,962,624$ params (3,072 experts = 24.46B MoE + ~1.94B dense = 26.4B total, matching `[GROUND_TRUTH §2]`).
- **True 4.5-bit Expert Size (Path A NVFP4 & Path B GPTQ-INT4):**
  - Path A NVFP4 (`e2m1` + 1B E4M3 scale/16): $0.5 + 1/16 = 0.5625\text{ B/param} \Rightarrow \mathbf{4.48\text{ MB } (4.27\text{ MiB})/expert}$.
  - Path B GPTQ-INT4 (`[GUIDE §6]` group-32 FP16 scale): $0.5 + 2/32 = 0.5625\text{ B/param} \Rightarrow \mathbf{4.48\text{ MB } (4.27\text{ MiB})/expert}$ (or **4.64 MB** if `down_proj` is padded $1152 \to 1280$ for 256-block FWHT).
  - Path A MXFP8 final 4 layers (8-bit + 1B E8M0/32): $1.03125\text{ B/param} \Rightarrow \mathbf{8.21\text{ MB } (7.83\text{ MiB})/expert}$.
  - **Audit Correction:** `[GUIDE §7]`'s "~2.4 MiB/expert" and "1,200–1,400 experts in 3.0–3.5 GB" assume ~2.5-bit (`Q2_K_XL`), NOT 4.5-bit NVFP4/GPTQ-INT4. True MoE weight totals: **14.59 GiB** (Path A) vs **12.81 GiB** (Path B, only if illegally crushing MXFP8 layers to 4-bit).
- **Infinity Cache Collapse on 3× Looped Core (`[GROUND_TRUTH §1–2]`):**
  - 1 layer × 8 active experts = **$34.17\text{ MiB} > 32\text{ MiB}$ IC**.
  - 12 looped core layers (layers 6–17) × 8 experts = **$410\text{ MiB/pass}$ (12.8× IC)** $\Rightarrow$ **0% IC reuse** across loop passes 1→2→3; all 12 core layers (1,536 experts = **6.41 GiB**) cannot even fit simultaneously in 8 GB VRAM.
- **VRAM Expert Slot Budget (8 GB GDDR6, `[GROUND_TRUTH §1]`, `[GUIDE §2.6, §3 Idea 7]`):**
  - Non-expert weights + 40 local 1k FP16 KV ring buffers (`160 MiB`): **~1.60 GiB**.
  - 8 global KV visits at 264k (`270,336` tok): **2.32 GiB** (dual Q4_0 past 128k) or **~1.50 GiB** (TurboQuant 3-bit, `[GUIDE §8]`); at 8k (Q8/Q4): **0.10 GiB**.
  - **Headless TTY (`~7.5 GiB` usable):** **~1,320 experts (43.0%)** at 8k; **~838 experts (27.3%)** at 264k (dual Q4_0).
  - **KDE Plasma 6 Desktop (`~5.5 GiB` usable, `[DEAD_ENDS #4]`/`[GUIDE §2.6]`):** **~370 experts (12.0%)** at 264k — catastrophic thrash.

### 1.2 Batch-1 Decode Roofline (GDDR6 = 288 GB/s Stock; 80–85% Target = 230–245 GB/s `[GROUND_TRUTH §3]`)
- **Active Weight Traffic/Token (5.4B active):** 44 NVFP4/INT4 visits (`1.577 GB`) + 4 final visits (`0.263 GB` MXFP8 in Path A vs `0.143 GB` INT4 in Path B) + ~2.34B non-MoE (`~1.32 GB`) = **3.16 GB (Path A)** vs **3.04 GB (Path B)** (delta: only 3.8%, and **0%** if Path B preserves 8-bit weights on layers 20–23).
- **Idealized 100%-VRAM-Hit Ceiling (Refuting `[GUIDE §4]`'s 108.9–120 tok/s Navi-31-extrapolated claim):**
  - **8k context** (+0.275 GB KV): Path A = `3.44 GB/tok` $\rightarrow$ **67.1–71.3 tok/s**; Path B = `3.32 GB/tok` $\rightarrow$ **69.5–73.8 tok/s**.
  - **264k context** (+2.66 GB dual-Q4 KV): Path A = `5.82 GB/tok` $\rightarrow$ **39.6–42.1 tok/s**; Path B = `5.70 GB/tok` $\rightarrow$ **40.4–42.9 tok/s**.
- **Decode VALU vs. GDDR6 Headroom (Path A):** At 288 GB/s, weight arrival rate is $288 / 0.5625 = 512\text{ G-weights/s}$ ($16\text{ G-wave-weights/s}$). 64 SIMD32 @ 2.65 GHz supply $169.6\text{ G-wave-insts/s}$ (single-issue) = **10.6 VALU insts/weight ceiling**. Using SGPR-resident `v_perm_b32` unpack + `v_dot2_f32_f16` needs **~3.2–3.5 VALU insts/weight** (3× headroom; 100% memory-bound).
- **Cold-Expert Miss Tax (4.48 MB/expert):** **358 µs/miss** over PCIe 4.0 x8 (12.5 GB/s) vs **112 µs/miss** on 5600X AVX2 DDR4 (40 GB/s, `[GUIDE §3 Idea 6]`). At 10%–25% miss rate (38–96 misses/tok at 264k): **4.3–10.8 ms** CPU fallback vs **13.8–34.4 ms** PCIe.

### 1.3 Prefill Compute vs. PCIe/NVMe & Attention Roofline (8k vs. 264k)
- **Linear FLOPs:** $2 \times 5.4\text{B} = 10.8\text{ GFLOPs/tok}$ $\Rightarrow$ **88.5 TFLOPs** (8k), **2,920 TFLOPs** (264k); per macro-batch: **5.53 TFLOPs** ($B=512$), **11.06 TFLOPs** ($B=1024$), **44.24 TFLOPs** ($B=4096$).
- **Causal Global Attention FLOPs (8 visits, 24Q×128):** $16 \times N^2 \times 3072$ $\Rightarrow$ **3.30 TFLOPs (3.6%)** at 8k, exploding to **3,592 TFLOPs (54.0% of total prefill!)** at 264k (plus 136 TFLOPs local attention). Neither path accelerates global attention with `iu4` weight pre-packing.
- **Effective Linear WMMA Throughput & VGPR Occupancy (`1,024 VGPRs/SIMD`, `[GUIDE §2.1, §5, §6]`):**

| Kernel Path | Tile ($M\times N\times K$) | VGPRs/Wave (FP32 Master Acc) | Waves/SIMD (Navi 33) | Serialized Cycles / $K=32$ | Effective Peak |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Path A Decode GEMV** (`v_perm_b32`) | Wave32 non-WMMA | **48–64** | **16** (max) | ~3.5 VALU/wt | **230–245 GB/s** (80–85% bus) |
| **Path A Prefill FP16 WMMA** | $2\times 2\times 16$ | **96–112** | **8–10** | 256 WMMA + 160 unpack | **~22–26 TFLOPS** (~14 @ $M=12$) |
| **Path B Prefill `iu4` W4A4** (grp-32) | $2\times 2\times 16$ | **104** (32 i32 + 32 f32 acc) | **8–10** | 128 WMMA + 72 rescale | **~45–52 TOPS** |
| **Path B Prefill `iu4` W4A4** (grp-32) | $2\times 4\times 16$ | **168** (64 i32 + 64 f32 acc) | **6** (cliff!) | 256 WMMA + 144 rescale | **Occupancy-throttled** |
| **Path B Split-W4A8 Fallback** | $2\times 2\times 16$ | **112–120** | **8** | 256 WMMA + 96 combine | **~28–31 TOPS** |

- **The PCIe 4.0 x8 / NVMe Wall:** Streaming ~10 GB of non-VRAM experts per prefill macro-batch costs **800 ms** over 12.5 GB/s PCIe (and **1.0–1.5 s** if spilling 5.5 GB to NVMe `O_DIRECT`, `[GUIDE §7]`). At `[GUIDE §3 Idea 4]`'s **$B=512–1024$**, linear compute is **251–503 ms** (Path A) vs **115–230 ms** (Path B) — **BOTH are 100% I/O-bound**, erasing Path B's entire compute lead unless $B \ge 2,048–4,096$.

---

## 2. Failure Modes & Hidden Taxes

1. **Path B Dimensional Mismatch (`1152 % 256 != 0`) & Decode Dispatch/Barrier Explosion (`[GROUND_TRUTH §2]`, `[GUIDE §2.4, §6]`):** Inkling 2 Mini's SwiGLU `intermediate_size = 1152` is **NOT divisible by 256** ($1152 / 256 = 4.5$). Path B's 256-block FWHT (`[GUIDE §6]` items 1 & 3) either cannot rotate `down_proj` (forcing a mismatched 128-block transform with weaker outlier suppression) or must zero-pad every `down_proj` to `1280` (+11.1% matrix bloat across 3,072 experts = **+510 MB** checkpoint & wasted bandwidth/FLOPs). Worse, during batch-1 decode, a Wave32 Split-K GEMV computing 4–8 rows per wave does not hold 128/256 contiguous channels in registers—so Path B's "fused on-chip FWHT epilogue" (`[GUIDE §6]` item 3) either forces an LDS barrier that cripples CU saturation or splits out into **48–384 extra dispatches/token**, violating `[GROUND_TRUTH §3]`'s <1,500–2,000 dispatch cap.
2. **Path B Group-32 Rescaling Serialization, Dual-Accumulator VGPR Cliff & W4A8/Looped-Core Precision Violation (`[GROUND_TRUTH §1–2]`, `[GUIDE §5–6]`, `[DEAD_ENDS #1]`):** Because `v_wmma_i32_16x16x16_iu4` outputs INT32 while `[GUIDE §6]` item 2 uses group-32 FP16 scales, every 2 `iu4` WMMAs (32 cycles) MUST stall for **16–18 serialized VALU cycles** (`8× v_cvt_f32_i32` + `8× v_fma_f32` + scale mul), cutting Path B's 87 TOPS ceiling by **36%**—AND requiring simultaneous INT32 + FP32 accumulators (**16 VGPRs/tile**, doubling accumulator pressure so $2\times 4$ hits **168 VGPRs/wave → 6 waves/SIMD**, and $4\times 4$ hits 256+ VGPRs and spills to VRAM scratch). Simultaneously, Path B's W4A8 fallback (`[GUIDE §6]` item 4) violates `[GROUND_TRUTH §2]` by crushing the final 4 **MXFP8** layers to **4-bit weights** (true W8A8 needs 4 `iu4` passes = 64 cycles, half FP16 WMMA speed), and compounds double-quantization (non-uniform `e2m1` block-16 → uniform INT4 group-32) noise recursively across Inkling's **3× looped core (layers 6–17)** where non-looped RX 7900 XT `llama.cpp` perplexity results (`[GUIDE §6]`) do not hold.
3. **Path B Cold-Expert AVX2 Layout Hostility + Masked Prefill Gains (`[GUIDE §3 Idea 4 & 6, §6–7]`, `[DEAD_ENDS #2–3]`):** Pre-packing weights offline in `gfx1102` `iu4` WMMA 16-lane interleaved nibble layout (`[GUIDE §6]` item 2) poisons 5600X AVX2 cold-expert DDR4 execution (`[GUIDE §3 Idea 6]`), forcing either expensive AVX2 un-swizzling (destroying the 112 µs vs 358 µs CPU fallback advantage at 264k) or duplicating the 4–6 GB RAM pool in row-major layout (halving RAM expert capacity and triggering 400–800 µs NVMe reads). Meanwhile, at `[GUIDE §3 Idea 4]`'s $B=512–1024$ prefill, the 800–1,500 ms PCIe/NVMe streaming wall completely masks Path B's linear TOPS lead, and at 264k context global attention (54% of FLOPs) caps even an idealized $B=4,096$ TTFT win to ≤1.3×.
4. **Path A Latent Traps — `e2m1` Subnormal Bit-Shift Bug, Serialized Unpack Collapse at `<12` tok/expert, & Dangerous FP16 OPSEL Accumulation (`[GUIDE §3 Idea 3, §5]`):** Naive bit-shifting of NVFP4 `e2m1` (`[GUIDE §3 Idea 3]`) corrupts `0000` (`0.0`) and `0001` (subnormal `0.5` $\neq 0.375$); fixing it with scalar branches bloats VALU past 8–10 insts/weight. On prefill, `[GUIDE §5]`'s 12-token bypass threshold triggers 1×M FP16 WMMA with **zero B-fragment reuse** (40 serialized unpack cycles per 32 WMMA cycles + 25% zero-row padding = **33% efficiency, ~14.4 TFLOPS**), while `[GUIDE §5]`'s suggested FP16 OPSEL accumulation across $K=2304$ (144 K-steps) risks catastrophic FP16 accumulator saturation/underflow.

---

## 3. Minimum Conditions to Survive Audit

For **Path A** (the winning architecture) to pass silicon sign-off on `gfx1102`:
- **Decode NVFP4 GEMV (`[GUIDE §3 Idea 3]`):** Must replace naive bit-shift with SGPR-resident `v_perm_b32` byte-LUT (exploiting that all 8 positive `e2m1` FP16 representations have `0x00` low byte: `{0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}`) + sign XOR; **$\le 64$ VGPRs/wave** (16 waves/SIMD), **0 LDS**, **0 scratch**, **$\le 4.0$ VALU insts/weight**, achieving **$\ge 216\text{ GB/s}$ (75% of 288 GB/s)** at batch-1 decode with **$\le 1,500$ dispatches/token** (`[GROUND_TRUTH §3]`).
- **Prefill FP16 WMMA & Bypass (`[GUIDE §5]`):** Strictly cap WMMA tiling at **$2\times 2$ with FP32 accumulators** (ban FP16 OPSEL accumulators for $K=2304$), **$\le 112$ VGPRs/wave** ($\ge 8$ waves/SIMD on 128 KB/SIMD), raise the non-WMMA bypass threshold from `<12` to **`<20` tokens/expert** (using a register-tiled tiny-GEMM for $M \in [2,19]$), and push prefill macro-batch to **$B = 1,024–2,048$** with 3×-loop-locked RAM/VRAM scheduling (`[GUIDE §7]` rule 4) to amortize the 800 ms PCIe streaming wall.
- **Memory & Cold-Expert Tiering (`[GROUND_TRUTH §1]`, `[GUIDE §3 Idea 6–8]`):** Enforce headless TTY (`multi-user.target`) for $\ge 64\text{k}$ context (reclaiming ~2 GB VRAM so 264k expert pool stays $\ge 800$ slots instead of 370), keep row-major/K-contiguous 4-bit nibble packing so 5600X AVX2 cold-expert DDR4 execution runs with zero swizzle overhead, and preserve native MXFP8 on layers 20–23 + FP16 on routers/rank-64 gates (**0.00 KL divergence**, `[GROUND_TRUTH §2–3]`).

For **Path B** to ever be reconsidered (narrow prefill-only research branch):
- Must prove **$\Delta\text{PPL} < 0.15$ and $\text{KL} < 0.02$** across Inkling's full **3× looped core + MXFP8 final 4 layers** (not a non-looped Llama proxy), resolve `1152 % 256 != 0` via 128-block FWHT with zero weight padding, hold **$2\times 2$ dual-accumulator VGPRs $\le 120$**, and demonstrate **$>1.25\times$ end-to-end TTFT gain at 8k–264k INCLUDING real PCIe/NVMe expert streaming and 8-visit global attention**.

---

## 4. Falsifiable Phase 0 Check

Execute these exact `gfx1102` verification gates before writing engine code (`[GUIDE §9.1–9.3]`):

1. **Static VGPR / Scratch / Clause Audit (`rga` & `llvm-objdump`, `[GUIDE §9.2]`):**
   ```bash
   # HIP/ROCm path (Path A decode GEMV, Path A 2x2 FP16 WMMA, Path B 2x2 iu4 WMMA):
   hipcc --offload-arch=gfx1102 -O3 -S -o kernel.s kernel.hip
   llvm-objdump --mcpu=gfx1102 -d kernel.co | grep -E "s_clause|v_wmma_|v_perm_b32|scratch_|global_load_b128"
   # Vulkan SPIR-V path (RADV decode GEMV):
   rga -s vk-offline --asic gfx1102 --isa isa.txt --livereg livereg.txt --comp nvfp4_gemv.comp
   ```
   **Pass/Fail Thresholds:** `NumVgprs <= 64` (decode GEMV) and `<= 112` (prefill WMMA); `ScratchSize == 0` (hard fail if $>0$); confirm `s_clause` + `global_load_b128` bursts in decode ISA and verify zero `e2m1` branch/subnormal divergence.

2. **Hardware PMC & SQTT Serialization Audit (`rocprofv3`, `[GUIDE §9.3]`):**
   ```bash
   echo profile_standard | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level
   rocprofv3 --pmc FETCH_SIZE WRITE_SIZE SQ_WAVES SQ_INSTS_VALU SQ_INSTS_VMEM_RD SQ_WAIT_INST_LDS \
     --att --output-format csv -- ./bench_battle01 --m 1,12,20,32,64 --n 2304 --k 1152
   ```
   **Pass/Fail Thresholds:**
   - Batch-1 (`M=1`) Path A GEMV achieves **$\ge 216\text{ GB/s}$** measured `(FETCH_SIZE / kernel_ns)` ($\ge 75\%$ of 288 GB/s).
   - SQTT (`--att`) confirms exact `M` crossover where Path A $2\times 2$ FP16 WMMA beats non-WMMA tiny-GEMM (predicted: $M \in [18, 24]$, refuting `[GUIDE §5]`'s `M=12`).
   - Path B group-32 `iu4` WMMA SQTT directly measures VALU rescaling stall fraction (predicted: $\ge 33\%$ stall cycles) vs Path A unpack stall fraction.

3. **Empirical PCIe / 5600X AVX2 / `HSA_ENABLE_SDMA` Crossover Micro-Benchmark (`[GUIDE §9.1]`, `[DEAD_ENDS #8]`):**
   ```bash
   # Measure 4.48 MB (true 4.5-bit expert) streaming vs 5600X AVX2 DDR4 compute:
   HSA_ENABLE_SDMA=0 ./bench_io_crossover --expert-bytes 4478976 --iters 256
   HSA_ENABLE_SDMA=1 ./bench_io_crossover --expert-bytes 4478976 --iters 256
   ```
   **Pass/Fail Threshold:** Confirms PCIe H2D streaming time for 10 GB (~2,230 experts) exceeds Path A's $B=512$ linear compute time (predicted: $\ge 750\text{ ms}$ vs $\sim 250\text{ ms}$), proving $B=512$ is I/O-bound and validating exact 5600X AVX2 break-even latency (predicted: $\sim 115–150\text{ }\mu\text{s}$ vs $\sim 360\text{ }\mu\text{s}$ PCIe).
