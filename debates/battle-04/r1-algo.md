# Battle #4 — Round 1 Position Brief (`@algo-hacker`)

**Verdict:** Across 8k–264k context on RX 7600 (`gfx1102`) under Battle #1–#3's locked Mesa RADV Vulkan / ACO stack (`battle-01`–`battle-03` verdict cards):
1. **Global KV Format:** Lock **Dual-Profile Rescaled-Lloyd-Max TurboQuant with FP16 Sink/Recent Guard**:
   - **Default / Wayland 264k Profile (`K3 / V3`):** 128-pt randomized FWHT + unbiased rescaled 3-bit Lloyd-Max (`3.125 bpe` planar norms = **`1.575 GiB`** global @ 264k, **`1.181 GiB`** w/ 2-Pass Steering `[GUIDE §8 Lever 1]`).
   - **High-Fidelity Coding / 264k NIAH Profile (`K4 / V3`):** 4-bit rescaled Lloyd-Max on Keys (`4.125 bpe`) + 3-bit Lloyd-Max on Values (`3.125 bpe`) = **`1.827 GiB`** global @ 264k (`+258 MiB` = `-60` NVFP4 slots vs. `K3/V3`, still **`-1.45 GiB` / `+347` slots** smaller than `K Q8_0 / V Q4_0`). **Reject `+1-bit QJL` at 3–4 bits** (proven **`5.1×–5.7×` worse Key inner-product variance** than rescaled Lloyd-Max at the same bit budget!), reject permanent sparse eviction and CPU DDR4 KV tiering, and keep **non-destructive Quest 4-bit page-bounding-box Top-25% decode selection** strictly opt-in past `128k`.
2. **128 KB VGPR Attention Kernels:** Exploit **orthogonal rotated-domain invariance** (`<Hq, Hk> = <q, k>` and `H^T sum(p_t H v_t) = sum(p_t v_t)`) to perform **ZERO inverse-FWHTs across all 264,192 K/V tokens** (1 FWHT on `Q`, 1 inverse-FWHT on final `O`), using **3:1 GQA-fused Split-KV (`S = 16–32`, SGPR 8-entry LUT, `0 LDS`, `<=64 VGPRs`)** for decode and **rotated-domain 4-wave `VK_KHR_cooperative_matrix` (`Br=64, Bc=32`, FP32 online softmax, `<=116 VGPRs`, `16 KB` LDS)** for unified `M_chunk = 8,192` prefill.
3. **On-the-Fly Bias & Dynamic Context Reallocation:** Compute FP32 relative-position bias strictly on-the-fly (`<=4` VALU ops, `0` `3 GB` F32 matrix `[DEAD_ENDS #6]`) over `P = 64` token 128 B-coalesced pages inside a **Dual-Ended 2 MiB-Aligned Unified VRAM Pool** (NVFP4 experts grow bottom-up, KV Super-Blocks grow top-down), dynamically reclaiming **`+365` NVFP4 VRAM slots at 8k** (`+1,563 MiB`, lifting Headless 8k core residency to **`98.6%` in VRAM** and Wayland to **`69.7%`**!).

---

## 1. Algorithmic Lever & Exact Compute/Memory Reduction

### 1.1 Exact 264k Global KV Footprint & Key-vs-Value Information Theory (`[GROUND_TRUTH §2]`, `[GUIDE §3 Idea 7, §8 Lever 2]`, `[DEAD_ENDS #12]`)
For `N = 264,192` tokens across `8` global visits, `8` KV heads, `head_dim = 128`: each of `K` and `V` holds $264,192 \times 8 \times 8 \times 128 = \mathbf{2.015625\text{ Gi-elements}}$ (`4.03125 Gi-elems` total; plus `40` local 1k FP16 visits = `160 MiB` fixed `[GROUND_TRUTH §2]`).

- **Mathematical Refutation of `+1-bit QJL` at 3–4 Bits After 128-pt Randomized FWHT:**
  After applying the orthogonal randomized Walsh-Hadamard transform $H_{\text{rand}} = \frac{1}{\sqrt{128}} H_{128} D_{\pm 1}$, coordinates concentrate to $\mathcal{N}(0, \|x\|^2/128)$. For $b$-bit Gaussian Lloyd-Max ($D_2 = 0.1175$, $D_3 = 0.03454$, $D_4 = 0.00950$), correcting radial shrinkage via **1-multiply unbiased rescaling** $\hat{k}' = \hat{k}/(1 - D_b)$ gives exact unbiased inner-product variance $\frac{D_b / (1 - D_b)}{128} \|q\|^2\|k\|^2$ vs. `TurboQuant_prod` (`(b-1)`-bit MSE + `1-bit` QJL) variance $\frac{\pi}{2 \times 128} D_{b-1} \|q\|^2\|k\|^2$:
  - **At 4 bits (`K4` rescaled Lloyd-Max vs. `K 3-bit + 1-bit QJL`):** `0.0000749` vs. `0.000424` → **pure 4-bit rescaled Lloyd-Max achieves `5.66×` lower Key logit variance (`2.38×` lower RMSE)**, eliminates the second QJL random projection & second residual norm, and yields power-of-2 4-bit nibble alignment!
  - **At 3 bits (`K3` rescaled Lloyd-Max vs. `K 2-bit + 1-bit QJL`):** `0.000280` vs. `0.00144` → **`5.15×` lower Key logit variance**!
- **Why Key Sensitivity Dominates Value Sensitivity at 264k:** Keys sit inside $\exp(q \cdot k_t / \sqrt{128})$ across `264,192` competing distractors, amplifying logit error by the extreme-value factor $\sqrt{2 \ln(264,192)} \approx \mathbf{5.0\times}$. Values sit *outside* softmax as a convex average (`3-bit` Lloyd-Max $D_3 = 0.0345$, `14.6 dB` SNR suffices cleanly, whereas `2-bit` $D_2 = 0.1175$ corrupts exact code/numeric tokens).

| Global KV Format (`N = 264,192`, `8` Global Visits, Planar Norms) | Exact Global VRAM (8 Visits / 6 Visits 2-Pass) | Delta vs. `K3/V3` (`4.273 MiB` NVFP4 Slots) | 264k Global Attn GDDR6 Time (@ 235 GB/s) | Key Logit RMSE ($\sigma / \|q\|\|k\|$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FP16 Reference (`16.0 bpe`)** | `8.063 GiB` / `6.047 GiB` | OOM (`-1,554` slots) | `36.8 ms` | `0.0000` | **OOM on 8 GB VRAM** |
| **Asymmetric `K Q8_0 / V Q4_0` (`[GUIDE §3 Idea 7]`)** | `3.275 GiB` / `2.456 GiB` | **`-407` slots** (`+1.70 GiB`) | `15.0 ms` | `~0.002` (unrotated V clips) | **REJECT past 32k** (starves Wayland to `270` VRAM slots) |
| **Dual `Q4_0` (`4.50 bpe`, `[GUIDE §3 Idea 7]`)** | `2.268 GiB` / `1.701 GiB` | `-166` slots (`+0.69 GiB`) | `10.4 ms` | Unrotated K-outlier clip | **REJECT** (worse quality & larger than `K4/V3` TQ) |
| **`K 3+1 QJL / V 3` (`4.25 / 3.125 bpe`)** | `1.858 GiB` / `1.394 GiB` | `-68` slots (`+290 MiB`) | `8.5 ms` | `0.0206` (`2.4×` worse + 2× rot) | **REJECT** (strictly dominated by `K4/V3` rescaled) |
| **Option A: `K3 / V3` Rescaled TQ (`3.125 bpe` planar)** | **`1.575 GiB`** / **`1.181 GiB`** | **Baseline (`0` slots)** | **`7.2 ms`** (`5.4 ms` 2-pass) | `0.0167` | **LOCK DEFAULT (Prose / Wayland 264k)** |
| **Option B2: `K4 / V3` Asymmetric TQ (`4.125 / 3.125 bpe`)** | **`1.827 GiB`** / **`1.370 GiB`** | `-60` slots (`+258 MiB`) | **`8.3 ms`** (`6.2 ms` 2-pass) | **`0.00865`** (**`3.7×` lower var**) | **LOCK HIGH-FIDELITY (Coding / 264k NIAH)** |
| **+ Opt-In Quest 4-Bit Page-BBox Top-25% (Decode `>=128k`)** | `+33 MiB` metadata (`-8` slots) | `-8` slots | **`1.9–2.2 ms`** (**`-5.0–6.1 ms/tok`!**) | Exact on selected pages | **OPT-IN `>=128k` Accelerator** (`+30%–35%` 264k tok/s) |
| **Permanent Sparse Eviction / CPU DDR4 KV Tiering** | — | — | `135 ms/tok` on PCIe DDR4 | Permanent recall loss | **REJECT** (PCIe 20× too slow; eviction breaks NIAH) |

*(Precision audit note: Battle #1–#3 estimated `~1.45 GiB` for 3-bit TurboQuant; exact `N = 264,192` at `3.125 bpe` with planar FP16 norms + `16 MiB` FP16 sink/recent ring (`128` sink + `384` recent tokens) equals **`1.591 GiB` (`+144 MiB` = `-33` NVFP4 slots vs. `1.45 GiB`)**, which is more than recovered at `8k–128k` by dynamic pool aliasing below and at `264k` by 2-Pass Steering (`-403 MiB` = `+94` slots)!)*

### 1.2 Orthogonal Rotated-Domain Invariance & Dynamic Pool Reallocation
1. **Zero Per-Token Inverse-FWHT (`4.2M` FWHTs/Token Eliminated):** Because $H_{\text{rand}}^T H_{\text{rand}} = I_{128}$, rotate `Q` **once** per head, compute all `264,192` dot products $\langle H_{\text{rand}} q, \hat{\tilde{k}}_t \rangle$ and weighted value sums $\tilde{o} = \sum_t p_t \hat{\tilde{v}}_t$ **entirely inside the rotated domain**, and apply **one** inverse-FWHT $H_{\text{rand}}^T \tilde{o}$ at the final Split-KV reduction epilogue (`24` Q heads = `~2 µs`). During `M_chunk = 8,192` prefill (`[DEAD_ENDS #14]`), rotate active-chunk FP16 `Q, K, V` once (`<0.1 ms`) so a **single FlashAttention-2 kernel** attends seamlessly over quantized prior chunks `[0 .. chunk_start)` AND uncompressed rotated-FP16 active chunk `[chunk_start .. chunk_end)` with one output inverse-FWHT.
2. **Dual-Ended 2 MiB-Aligned Unified VRAM Pool (`+365` NVFP4 Slots at 8k!):**
   - Page size **`P = 64` tokens** per `(visit, kv_head)` yields **exact 128 B GDDR6 cache-line alignment** with zero padding (`[DEAD_ENDS #16]`):
     - `3-bit` page: `64 × 48 B = 3,072 B` (`24 × 128 B`) codes + `64 × 2 B = 128 B` (`1 × 128 B`) planar FP16 norms = **`3,200 B`**.
     - `4-bit` K page: `64 × 64 B = 4,096 B` (`32 × 128 B`) nibbles + `128 B` norms = **`4,224 B`**.
   - One `64`-token **Super-Block** across all `8 × 8 = 64` global KV heads = **`400 KiB` (`K3/V3`)** or **`464 KiB` (`K4/V3`)**.
   - Place Dynamic NVFP4 Experts (growing bottom-up from offset `0`) and Global KV Super-Blocks (growing top-down from `PoolEnd`) inside **one unified 2 MiB-aligned `VkDeviceMemory` slab** (`VK_KHR_buffer_device_address`). At `8k` context, global KV occupies only **`50 MiB` (`K3/V3`) / `58 MiB` (`K4/V3`)**, dynamically expanding the homogeneous NVFP4 expert cache by **`+1,563 MiB` (`+365` slots!)**—lifting Headless 8k VRAM core residency from `74.9% → 98.6%` (`1,515 / 1,536` core experts!) and Wayland 8k from `46.0% → 69.7%` (`1,071` slots!). Growing past `8k` evicts 1 lowest-Value-Density expert per `~700` tokens strictly at submit boundaries (`[DEAD_ENDS #21]`).

### 1.3 Invariant Evaluation Scorecard (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
| Metric | 8k Context (Unified Pool `+365` Slots) | 264k Context (`K3/V3` Default / `K4/V3` Coding / Opt-In Quest Top-25%) |
| :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util (Decode)** | **80%–85%** (`230–245 GB/s`); `98.6%` Headless / `69.7%` Wayland core VRAM residency → near-zero DDR4 misses | **78%–85%** across 3:1 GQA Split-KV (`S = 32`, `256` waves); `42–48 tok/s` (`K3/V3`) / `40–46 tok/s` (`K4/V3`) / **`56–64 tok/s`** (Quest Top-25%) VRAM-hit |
| **2. Dispatch & Launch Efficiency** | **`396` dispatches/tok** (`298` @ 2-pass; `+0` extra dispatches over `battle-02/verdict-card.yaml`; `<4.2%–5.2%` idle gap) | **`396` dispatches/tok** (`2` dispatches/global visit: `FlashDecode_SplitK` + `SplitK_LSE_Reduce_InvFWHT`; `+1` tiny `70 µs` centroid scan only if Quest enabled) |
| **3. Quality Guardrail (PPL / KL / 264k NIAH)** | **`~0.002` KL** (`128` sink + `384` recent FP16) | `K4/V3`: **`<= 0.012` KL, `>= 96%` 264k NIAH**; `K3/V3`: **`<= 0.025` KL, `>= 92%` NIAH**; Quest Top-25%: opt-in gated at **`>= 92%` NIAH** |

---

## 2. Compounding Quality Risk Assessment

1. **Key Extreme-Value Distortion vs. `K3/V3` at `200k–264k` Multi-Needle Retrieval & Long-Context Coding:**
   - At `264k` context, `K3/V3`'s Key RMSE (`0.0167 ||q||||k||`, amplified `5.0×` across `264k` distractors) can blur tight exact-match attention logits (e.g., distinguishing two near-identical variable/function names 180k tokens apart in a large codebase).
   - *Mitigation:* Default **Coding / Multi-Needle Retrieval** sessions to **`K4/V3`** (`3.74×` lower Key variance, only `-60` NVFP4 slots = `0.8 ms` extra GDDR6 read) AND preserve the **first `128` attention-sink tokens + last `384` recent tokens in full FP16** (`16 MiB` total), protecting both global sink calibration and local code-completion precision.
2. **Compounding Degradation When Stacking KV Compression + 2-Pass Steering (`[GUIDE §8 Lever 1]`) + Opt-In ResSkip (`battle-03/verdict-card.yaml`):**
   - Stacking `K3/V3` + `2-Pass Steering` (dropping `2` of `8` global attention visits!) + `Quest Top-25%` + `ResSkip` (`k ∈ [6, 8]`) simultaneously creates **4 stacked lossy approximations**—risking severe recall failure on multi-hop reasoning and long-range code edits!
   - *Strict Compounding Policy (Max-2-Lossy-Levers Rule):*
     - **Coding / Reasoning Profile (`8k–264k`):** **`K4/V3` Full-Scan (100% of pages)** + **Full 3-Pass** + `k = 8` (`ResSkip` OFF or `w < 0.04` disk-only) = **only 1 mild approximation** (`KL <= 0.015`).
     - **Prose / Summarization Profile (`8k–264k`):** **`K3/V3` Full-Scan** + **2-Pass Steering** (`1.181 GiB` global KV, `+94` VRAM slots) = **2 bounded approximations** (`KL <= 0.045`).
     - **Ultra-Long `>=128k` Fast-Skim Profile (Opt-In):** **`K3/V3` + Quest 4-bit BBox Top-25%** with **Full 3-Pass** (never stack Quest Top-25% *with* 2-Pass Steering on retrieval tasks!).
3. **Quest Page-Bounding-Box False-Negative Risk (`P = 64`):**
   - Using page centroids (`mean(k)`) fails catastrophically when 1 needle token is cancelled by 63 opposite-sign tokens in the same page! **Mandatory algorithmic condition:** Quest MUST store **per-dimension `[k_min, k_max]` bounding boxes** in the rotated domain (`4-bit` quantized = `33 MiB` @ 264k) so `score_upper_bound(page) = sum_d max(q_d * k_min[d], q_d * k_max[d])` is a **guaranteed mathematical upper bound** on every token inside the page, preventing silent needle drops!
4. **On-the-Fly Relative-Position Bias Numerical Precision (`[DEAD_ENDS #6]`):**
   - Computing `dist = q_pos - k_pos` or log-buckets in FP16 loses integer precision past `2,048` (`FP16` exact integer ceiling = `2,048`!)—silently corrupting long-range positional ordering at `8k–264k`! **Mandatory rule:** Compute `dist` in `int32`, evaluate relative-position bias in **FP32** directly before online-softmax `max`/`exp2`, and store only static bucket values in a tiny `<=4 KiB` FP16/FP32 constant LUT.

---

## 3. Co-Design Hooks (Vulkan RADV Attention Kernels & Unified Pool Contracts)

1. **3:1 GQA-Fused Split-KV Decode Shader (`FlashDecode_SplitK` + `SplitK_LSE_Reduce_InvFWHT`, `<=64 VGPRs`, `0 LDS`):**
   - Launch `(8 KV heads × S splits)` waves (`S = 16` for `<=32k`, `S = 32` for `64k–264k` → `128–256` Wave32s saturating all 32 CUs / 64 SIMDs).
   - Each Wave32 holds all **`3` rotated GQA Q heads** in `12` VGPRs (`4 elems/lane × 3`), broadcasts `8` FP32 `3-bit` Lloyd-Max centroids (or `16` packed FP16 `4-bit` centroids) in **8 SGPRs**, loads `P = 64` coalesced `128 B` KV pages via `s_clause` + `global_load_b128`, multiplies by planar `norm / (1 - D_b)` (exact unbiased rescale), adds on-the-fly FP32 relative-position bias, updates 3 online-softmax `(m, l, O_rot)` states in FP32 (`<=64 VGPRs` total, `0` LDS, `0` scratch `[DEAD_ENDS #1]`), and writes `(m, l, O_rot)` to L2.
   - `SplitK_LSE_Reduce_InvFWHT` (`24` waves = 1 Wave32 per Q head) reduces across `S` splits in FP32 and executes **one** 7-stage register-local inverse 128-pt FWHT (`subgroupShuffleXor`: DPP16 `XOR 1,2` + `ds_swizzle_b32` `XOR 4,8` + `v_permlanex16_b32` `XOR 16` `[DEAD_ENDS #15]`) + sign-flip multiply.
2. **Unified Rotated-Domain `M_chunk = 8,192` FlashAttention-2 Prefill (`VK_KHR_cooperative_matrix`, `<=116 VGPRs`, `16 KB` LDS):**
   - At entry to each `M_chunk = 8,192` global visit, apply 128-pt FWHT to active-chunk FP16 `Q, K, V` once (`<0.1 ms`), writing quantized `K3/V3` or `K4/V3` pages to the KV pool while keeping active-chunk rotated `K, V` in FP16 for diagonal self-attention.
   - 4-wave workgroup (`Br = 64`, `Bc = 32`, `16 KB` double-buffered LDS `<= 64 KB/WG`): cooperatively unpack prior-chunk `[0..chunk_start)` TurboQuant pages into FP16 LDS (0 denormal traps `[DEAD_ENDS #18]`), execute `v_wmma_f32_16x16x16_f16` (`FP32` online softmax `[DEAD_ENDS #10]`, `<=116 VGPRs/wave`, `>=8` waves/SIMD32), add on-the-fly FP32 relative-position bias, and apply 1 output inverse-FWHT on `O_rot`.
3. **Dual-Ended 2 MiB-Aligned Unified VRAM Pool (`BDA` Watermark Reallocation):**
   - Allocate one contiguous 2 MiB-aligned `VkDeviceMemory` pool covering `Global KV + Dynamic NVFP4 Experts` (`4.67 GiB` Headless / `3.42 GiB` Wayland after `PINNED_STATIC` core floor and `68 MiB` `promo_staging`).
   - Dynamic NVFP4 slots allocate from `offset = 0` upward; `400 KiB` (`K3/V3`) / `464 KiB` (`K4/V3`) KV Super-Blocks allocate from `PoolEnd` downward. Whenever KV growth crosses a `4.273 MiB` slot boundary (`~640–700` tokens), evict the 1 lowest-Value-Density dynamic expert strictly at the submit boundary (`[DEAD_ENDS #21]`). On session reset or 2-Pass Steering activation (`-403 MiB`), immediately release freed top-down KV slabs back into NVFP4 expert slots (`+94` to `+365` slots, `0` `vkAllocateMemory`).
4. **Optional Quest 4-Bit Bounding-Box Sidecar (`33 MiB` @ 264k):**
   - Inside `Fused_RoPE_KVStore_TQ` (`[DEAD_ENDS #20]`), whenever a `64`-token page completes, compute per-dimension rotated `min/max` across the 64 tokens and store 4-bit quantized bounds (`64 B` min + `64 B` max = `128 B` = 1 cache line/page!). When `N >= 128k` and Quest mode is active, run a single `70 µs` page-scoring pass before `FlashDecode_SplitK` to emit the Top-`25%` page index list (always forcing Sink + last `1,024` tokens).

---

## 4. Falsifiable Quality + Speed Experiment

Run this `<= 3-hour` Phase 0 quality + `gfx1102` RADV/ACO kernel falsification suite across **8k, 32k, 128k, and 264k** contexts (`[GUIDE §9.1–§9.5]`):

### 4.1 Quality & Key-vs-Value Ablation Matrix (Fixed Native FP16-KV Reference up to 64k + `K Q8_0/V Q4_0` Ref @ 264k)
- **Eval Slices:**
  1. WikiText-2 + 500k-token C++/Python/Rust repo PPL (`4k` & `32k` strides) + token-level KL divergence.
  2. LiveCodeBench / HumanEval+ (`164` tasks, greedy `pass@1`) + `128k`/`264k` cross-file repository variable-tracking & refactoring benchmark (`30` tasks).
  3. RULER Multi-Needle NIAH (`4` needles + multi-hop key-value tracing at `8k, 32k, 128k, 264k`, `20` trials/length).
- **Tested Configurations (all with `128` sink + `384` recent FP16 guard):**
  - `TQ_K3V3`: Symmetric 3-bit rescaled Lloyd-Max (`1.59 GiB`).
  - `TQ_K4V3`: Asymmetric 4-bit K / 3-bit V rescaled Lloyd-Max (`1.84 GiB`).
  - `TQ_K3QJL_V3`: 3-bit MSE + 1-bit QJL K / 3-bit V (`1.87 GiB`) — direct empirical test of our `5.66×` variance proof!
  - `Q8K_Q4V` & `Dual_Q4`: `[GUIDE §3 Idea 7]` unrotated baselines (`3.28 GiB` / `2.27 GiB`).
  - `TQ_K3V3 + Quest25`: Adding 4-bit rotated bounding-box Top-25% page selection at `128k–264k`.
  - `TQ_K3V3 + 2Pass`: Stacking with 2-Pass Steering (`[GUIDE §8 Lever 1]`, `1.19 GiB`).

### 4.2 Hard Pass / Fail Thresholds (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
| Verification Gate | Hard Pass Threshold | Falsification / Pivot Trigger |
| :--- | :--- | :--- |
| **1. Quality (`TQ_K4V3` Coding Profile)** | KL **`<= 0.015`**, `ΔPPL <= +0.10`, HumanEval+ drop **`<= 0.8%`**, 264k NIAH **`>= 95%`**, beats `TQ_K3QJL_V3` on NIAH & KL | If `TQ_K3QJL_V3` beats `TQ_K4V3` by `> 1%` NIAH or `< 0.005` KL, swap K to `3+1` QJL; if `TQ_K4V3` NIAH `< 92%`, widen FP16 recent window to `1,024` tokens. |
| **2. Quality (`TQ_K3V3` Default & `Quest25` Opt-In)** | `TQ_K3V3`: KL **`<= 0.025`**, 264k NIAH **`>= 92%`**; `TQ_K3V3 + Quest25`: 264k NIAH **`>= 92%`** (`<= 2%` drop vs. full scan) | If `TQ_K3V3` NIAH drops `< 90%` at 264k, promote `TQ_K4V3` to universal default (cost: `-60` slots). If `Quest25` drops `> 3%` NIAH, raise keep-ratio `25% → 35%` or disable on retrieval. |
| **3. `gfx1102` ACO ISA & Decode Speed (`rga` + `RGP`)** | `ScratchSize == 0`; Decode `FlashDecode_SplitK` **`VGPRs <= 64`** (`0` LDS, `>= 216 GB/s` GDDR6 @ `264k` = `<= 7.5 ms` `K3/V3`); Prefill `Br=64, Bc=32` **`VGPRs <= 120`** (`>= 8` waves/SIMD, `<= 16 KB` LDS, `>= 26 TFLOPS` effective FP16 FlashAttn-2) | If 3-bit bit-straddling unpack in `FlashDecode_SplitK` drops below `< 200 GB/s` due to VALU stalls while 4-bit K sustains `>= 225 GB/s`, test `K4/V4` (`2.08 GiB`) vs. SIMD bit-pack optimization (`3 × uvec4` per 128-dim vector). |
| **4. Dual-Ended Unified Pool Reallocation (`8k → 264k`)** | `0` `vkAllocateMemory` calls across `8k → 264k` growth; **`+365` active NVFP4 VRAM slots** verified at `8k` (`0` Wayland evictions, `0` ERT races `[DEAD_ENDS #21]`) | Hard fail if dynamic watermark eviction causes `> 50 µs` submit-boundary stall or any GPUVM TLB regression (`perf`/RGP check). |
