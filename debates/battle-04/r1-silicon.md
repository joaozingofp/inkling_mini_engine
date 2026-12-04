# Battle #4 — Round 1 Audit (`@silicon-redteamer`)

**Verdict:**
1. **Global KV Compression Format:** **Bit-Planed 3-Bit TurboQuant (`K = 2b Lloyd-Max + 1b QJL` unbiased inner product / `V = 3b Lloyd-Max`, planar FP16 norms = `1.606 GiB` @ 264k; with quality-gated escalation to `K 4b [3b+1b QJL] / V 3b = 1.827 GiB` ONLY if 264k NIAH fails)** WINS end-to-end. `K Q8_0 / V Q4_0` (`3.275 GiB`, `-408` VRAM slots) and `Dual Q4_0` (`2.268 GiB`, `-166` slots) cripple Wayland VRAM residency; CPU DDR4 KV tiering (`147 ms/tok` PCIe ceiling) and permanent sparse KV eviction are **REJECTED**.
2. **`gfx1102` Attention Kernels:**
   - **Decode (`M = 1`, 3:1 GQA):** Split-KV (`S = 16` @ 8k, `S = 64` @ 64k–264k → `16` waves/SIMD32) sharing 1 bit-planed `3 × uvec4` KV load across all 3 Q heads in registers, running `Q·K` and `P·V` in the **rotated domain** (single inverse-FWHT in LSE-Reduce; `+0` dispatches over Battle #2's `396`), using SGPR FP16 codebook + `v_dot2_f32_f16` in **`≤ 48` VGPRs/wave (`0` LDS, `0` scratch)**.
   - **Prefill (`M_chunk = 8,192`, `54%–55.5%` of 264k FLOPs):** **`Br = 128, Bc = 32, d = 128`** (`8` Wave32s/WG, **`112–116` VGPRs/wave ≤ `120` bucket**, **`47.5 KiB` bank-padded LDS → `2` WGs/WGP = `4` waves/SIMD32**, `~31–33 TFLOPS` FP16→FP32 WMMA `[DEAD_ENDS #10]`), cooperatively unpacking prior-chunk 3-bit KV into shared `8.5 KiB` LDS (`<9%` unpack overhead) while keeping active-chunk `8,192`-tok K/V in `32 MiB` rotated FP16 inside the borrowed prefill workspace.
3. **On-the-Fly Positional Bias & Bidirectional 2 MiB Unified VRAM Arena:** Compute `dist = q_pos - k_pos` strictly in **`int32`/`FP32`** (refuting FP16 distance casts that overflow `FP16_MAX = 65,504` past 65k context → `NaN`!) and add directly into **FP32 `S` accumulators** (`0 B` VRAM `[DEAD_ENDS #6]`). Unify Global KV and Homogeneous `4.273 MiB` NVFP4 experts inside ONE **Bidirectional 2 MiB-Aligned `VkDeviceMemory` Super-Slab** (experts bottom-up, `2 MiB` KV slabs top-down), dynamically reclaiming **`+330` NVFP4 VRAM slots at 32k** and **`+365` slots at 8k** (`98.6%` of all 12 core layers in VRAM on Headless 8k!) with zero `vkAllocateMemory` calls.

---

## 1. Hard Roofline / Resource Check

All numbers enforce `GROUND_TRUTH.md`, `DEAD_ENDS.md (#1–#32)`, and `battle-01`–`battle-03` verdict cards (`gfx1102`: 32 CUs / 64 SIMD32, 128 KB = 1,024 VGPRs/SIMD, 128 KB LDS/WGP / 64 KB max/WG, 8 GB GDDR6 @ 288 GB/s, PCIe 4.0 x8 @ 12.5 GB/s; Inkling: 24Q / 8KV 3:1 GQA, `head_dim = 128`, 40 local 1k FP16 visits = `160 MiB`, 8 global visits @ `264,192` tokens = `16,908,288` K+V vector pairs; 1 homogeneous NVFP4 VRAM slot = `4.2734 MiB` `[DEAD_ENDS #11, #30]`).

### 1.1 Exact 264k Global KV Footprint, Bandwidth & VRAM Expert-Slot Trade-Off (`[GUIDE §3 Idea 7, §4, §8 Lever 2]`, `[DEAD_ENDS #12]`)

| Global KV Option (`264,192` tok, 8 visits × 8 heads × `d=128`) | Bytes / K+V Pair (Planar Scales) | Exact 264k Global KV | Delta vs. Battle #2 `1.45 GiB` Est. | Wayland NVFP4 VRAM Slots (`4.525 GiB` Arena) | Decode Global KV Traffic (`@ 240 GB/s`) | Silicon Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP16 Reference** | `512 B` | `8.063 GiB` | `+6.61 GiB` | **OOM** | `8.66 GB` (`36.1 ms`) | **OOM** |
| **Option B1: `K Q8_0 / V Q4_0`** (`[GUIDE §3 Idea 7]`) | `136 + 72 = 208 B` | **`3.275 GiB`** | `+1.83 GiB` | **`299` slots (`-407`!)** | `3.52 GB` (`14.7 ms`) | **FAIL (Wayland thrash)** |
| **Option B1: `Dual Q4_0`** (`[GUIDE §3 Idea 7]`) | `72 + 72 = 144 B` | **`2.268 GiB`** | `+0.82 GiB` | **`541` slots (`-165`!)** | `2.43 GB` (`10.1 ms`) | **FAIL (outlier + slots)** |
| **Option A: Sym 3-bit TQ** (`3b K / 3b V`, bit-planed) | `50 + 50 = 100 B` | **`1.575 GiB`** | **`+0.125 GiB` (`-30` slots)** | **`707` slots** (`676` w/ `128 MiB` sink/pad) | `1.69 GB` (`7.0 ms`) | **PASS (Audit Baseline)** |
| **Option A+: Unbiased 3-bit TQ** (`K 2b+1b QJL / V 3b`) | `52 + 50 = 102 B` | **`1.606 GiB`** | `+0.156 GiB` (`-37` slots) | **`700` slots** | `1.72 GB` (`7.2 ms`) | **WINNER (Unbiased K)** |
| **Option B2: Asym TQ Escalation** (`K 3b+1b QJL / V 3b`) | `68 + 50 = 118 B` | **`1.858 GiB`** | `+0.408 GiB` (`-98` slots) | **`639` slots (`-61`)** | `2.00 GB` (`8.3 ms`) | **Coding/NIAH Escalation** |
| **Option B2: `K 4b / V 2b` TQ** | `66 + 34 = 100 B` | `1.575 GiB` | `+0.125 GiB` | `707` slots | `1.69 GB` (`7.0 ms`) | **FAIL (`V` 2b MSE 3.4× worse)** |
| **Option C: CPU DDR4 KV Tiering** (`11.5 GB/s` PCIe) | `100 B` | `0 GiB` VRAM | — | — | **`147 ms/tok` (`6.8 tok/s`)** | **REJECT (PCIe wall)** |

*(Audit Correction vs. Battle #1–#3: Battle #1–#3 cited `1.45 GiB` from `[GUIDE §8 Lever 2]`; exact `264,192` tokens × `100–102 B` incl. planar FP16 norms is **`1.575–1.606 GiB`**, trimming `~30–37` slots from Battle #2–#3's 264k VRAM pool unless 2-Pass Steering frees `400 MiB` = `+96` slots!)*

### 1.2 `gfx1102` Attention Kernel VGPR, LDS & VALU-vs-GDDR6 Budget (`1,024` VGPRs/SIMD, `128 KB` LDS/WGP)

| Kernel (`gfx1102` RADV ACO) | Tile / Grid | Exact VGPRs / Wave32 | Waves / SIMD32 | LDS / WG (WGs/WGP) | VALU / Compute Rate | Scratch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Decode Split-KV (3:1 GQA, 3b TQ)** | `8` heads × `S=64` (`512` WGs × `2` waves) | **`48`** (`6 Q + 12 O + 6 m/l + 12 buf + 12 misc`) | **16** (100% max) | **0 B** | `~5.5` VALU/el (`v_dot2_f32_f16`) < `7.37` cap → **≥80% GDDR6** | **0 B** |
| **Decode LSE-Reduce + Inv-FWHT** | `8` visits × `24` Q heads (`192` waves total) | **`44`** (`4 O + 8 buf + 32 misc`) | **16** | `2 KiB` (64-split reduce) | `< 15 µs`/visit (L2-bound) | **0 B** |
| **Prefill FA-2 (Naive `64×64`, REJECTED)** | `4` Wave32s (`16×128` O + `16×64` S/P) | **`132` (`144` bucket!)** | **`3`** (**LDS-throttled!**) | `39.0 KiB` (`3` WGs/WGP) | Occupancy cliff / spill risk | **Risk** |
| **Prefill FA-2 (Optimal `128×32`)** | `8` Wave32s (`16×128` O + `16×32` S/P, `d=128`) | **`116` (`≤120` bucket)** (`64 O + 16 S + 16 Q/KV + 20 misc`) | **`4`** (16 waves/WGP) | **`47.5 KiB`** (`34 Q + 8.5 KV + 5 P`, `2` WGs/WGP) | `1,024` WMMA cyc vs `~50` unpack cyc → **`~31–33 TFLOPS`** | **0 B** |

- **Bit-Plane `3 × 16 B` Coalescing Proof:** For `head_dim = 128`, storing 3-bit codes as **3 separate `128`-bit (`16 B = 1 uvec4`) bit-planes per vector** (`48 B` total) packs `64`-token pages into `3,072 B` codes (`24 × 128 B` cache lines) + `128 B` planar FP16 norms (`1 × 128 B` line) = **`50.0 KiB` per 8-head 64-tok page** (`40` pages = `2,560` tok/layer per `2 MiB` VRAM huge-page). Zero 3-bit cross-word bit-straddling; 100% coalesced `global_load_b128`.
- **Bidirectional Unified VRAM Super-Slab Reclaim (`8k–32k` Context):**
  - `8k` (`0.05 GiB` global KV): reclaims **`+1.55 GiB` = `+365` NVFP4 VRAM slots** → Wayland `700 → 1,065` slots (`69.3%` of core in VRAM); Headless `1,115 → 1,480` slots (**`96.4%` of all 12 core layers in VRAM!**).
  - `32k` (`0.20 GiB` global KV): reclaims **`+1.40 GiB` = `+330` NVFP4 VRAM slots**.

---

## 2. Failure Modes & Hidden Taxes

1. **FP16 Positional Distance Overflow Past `65,504` Context (`[DEAD_ENDS #6]`, `[GUIDE §3 Idea 7]`):** `[GUIDE §3 Idea 7]` and `[DEAD_ENDS #6]` prescribe computing relative-position bias "on the fly in FP16." Casting `dist = q_pos - k_pos` (up to `264,192`) to FP16 overflows `FP16_MAX` (`65,504`) to **`+INF` → `NaN`**, silently destroying all attention logits past 65k context! Every distance calculation (`v_sub_i32`, `v_log_f32`, slope FMA) MUST execute in **`int32`/`FP32`** and add directly into the **FP32 `S` accumulator** (`0` extra VGPRs, `2–5` VALU cycles).
2. **Decode 3-Bit Unpack VALU Wall & Naive 3-Bit Cross-Word Packing (`[GROUND_TRUTH §1]`, `[DEAD_ENDS #16]`):** Interleaving 2 B FP16 scales inline with 48 B codes creates `50 B` strided vectors (breaking 128 B GDDR6 cache lines), while naive bit-packed 3-bit elements straddle 32-bit word boundaries (`32 % 3 != 0`). Worse, at `288 GB/s` GDDR6, `3.125 bpe` arrives at `23 G-wave-elems/s`, capping single-issue VALU at **`7.37` insts/elem**. Naive FP32 3-bit unpack + `3× v_fma_f32` (3:1 GQA) burns **`~8.0+` VALU insts/elem**, turning 264k decode attention **VALU-bound** unless bit-planed `3 × uvec4` loads + SGPR FP16 codebook + **`v_dot2_f32_f16`** (`~5.5` VALU/elem) are enforced!
3. **Prefill FlashAttention-2 Dual-Ceiling Trap (VGPR Spill + 128 KB WGP LDS Throttling, `[GROUND_TRUTH §1]`, `[DEAD_ENDS #1, #10]`):** Naive `Br = 64, Bc = 64, d = 128` FA-2 holds `64` VGPRs (`O`) + `32` VGPRs (`S/P`) + `36` VGPRs (`Q/K/V/misc`) = **`132` VGPRs/wave** (exceeding `120` VGPRs) AND consumes `39 KiB` double-buffered LDS (`⌊128/39⌋ = 3` WGs/WGP = **`3` waves/SIMD32**!). Fixing both requires `Br = 128, Bc = 32` (`8` Wave32s/WG, `116` VGPRs `≤ 120`, single shared `8.5 KiB` K/V LDS buffer = `47.5 KiB`/WG → `2` WGs/WGP = `4` waves/SIMD32, `1,024` WMMA cycles/block) plus keeping active-chunk `8,192`-tok K/V in **`32 MiB` rotated FP16** inside the borrowed prefill workspace (preventing redundant quantize→dequantize inside the causal triangle).
4. **CPU DDR4 KV Tiering Wall & Permanent Sparse KV / `V 2-Bit` Recall Collapse (`[GROUND_TRUTH §1, §3 #3]`, `[GUIDE §4]`):** Streaming `1.69 GB` of global KV over `11.5 GB/s` PCIe 4.0 x8 caps 264k decode at **`147 ms/tok` (`6.8 tok/s`)**, while CPU DDR4 execution burns **`49.7 ms/tok`** across all 5 AVX2 cores needed for cold experts. Conversely, permanent sparse KV eviction destroys unpredictable 264k needle pivots, and compressing Values to `2-bit` (`MSE = 0.1175`, `3.4×` worse than `3-bit` `0.0345`) corrupts sharp 1-token needle retrievals where softmax puts `~1.0` weight on a single Value vector.

---

## 3. Minimum Conditions to Survive Audit

- **KV Format & Exactness Gate (`[GUIDE §8 Lever 2]`, `[DEAD_ENDS #12, #16]`):** Default to **Bit-Planed Unbiased 3-Bit TurboQuant** (`K`: 2b Lloyd-Max + 1b QJL residual = `52 B`; `V`: 3b Lloyd-Max = `50 B`; planar FP16 norms in `128 B` cache lines; `51.0 KiB`/64-tok 8-head page; **`1.606 GiB`** @ 264k, plus keep `128` initial sink tokens in FP16 = `+2 MiB`). Escalate strictly to **`K 3b+1b QJL / V 3b` (`1.858 GiB`, `-61` slots)** ONLY IF Phase 0 264k NIAH falls `< 92%` or coding KL exceeds `> 0.03`. Ban `K Q8_0 / V Q4_0` above `32k` context, ban CPU DDR4 KV tiering, and ban permanent sparse KV eviction.
- **`gfx1102` Decode & Prefill Attention ISA Bounds (`[DEAD_ENDS #1, #10, #15]`):**
  - **Decode Split-KV:** `S = 16` (`≤16k`) → `S = 64` (`64k–264k`), 3:1 GQA shared KV loads, rotated-domain `Q·K` and `P·V` (single inverse-FWHT in LSE-Reduce using DPP16 `XOR 1,2` + `ds_swizzle_b32` `XOR 4,8` + `v_permlanex16_b32` `XOR 16`), SGPR FP16 codebook + `v_dot2_f32_f16`, **`NumVgprs ≤ 48` (16 waves/SIMD32), `LDS == 0`, `ScratchSize == 0`**, achieving **`≥ 216 GB/s` (`≥ 75%` of 288 GB/s)** with `+0` extra dispatches over Battle #2's `396`.
  - **Prefill FA-2 (`M_chunk = 8,192`):** `Br = 128, Bc = 32, d = 128` (`8` Wave32s/WG), **`NumVgprs ≤ 120`**, **`LDS ≤ 48 KiB`** (32-bank padded `+8` FP16/row, `2` WGs/WGP = `4` waves/SIMD32), **`ScratchSize == 0`**, FP32 online-softmax & WMMA accumulators, **`int32`/`FP32` on-the-fly relative-position bias** (`0` FP16 distance casts), achieving **`≥ 28–31 TFLOPS`** across both prior-chunk 3-bit KV and `32 MiB` active-chunk rotated-FP16 KV.
- **Bidirectional 2 MiB Unified VRAM Super-Slab (`[DEAD_ENDS #21]`):** Allocate ONE contiguous 2 MiB-aligned `VkDeviceMemory` arena (`4.525 GiB` Wayland / `6.375 GiB` Headless): homogeneous `4.273 MiB` NVFP4 slots grow bottom-up, `2 MiB` global KV slabs grow top-down. Reclaim unused KV capacity dynamically (`+330–365` NVFP4 slots at `8k–32k`), shrinking the top-most expert slot strictly at **submit boundaries** (`[DEAD_ENDS #21]`) every `640` new tokens (`0` `vkAllocateMemory` calls, `0` races).

---

## 4. Falsifiable Phase 0 Check

Execute these four exact `gfx1102` verification gates on RX 7600 + CachyOS (`[GUIDE §9.1–§9.3, §9.5]`):

1. **RGA v2.15 + Mesa RADV `ACO` Static ISA & Bank-Conflict Audit (`[GUIDE §9.2]`):**
   ```bash
   rga -s vk-offline --asic gfx1102 --isa isa.txt --livereg livereg.txt --comp attn_decode_tq3_gqa3.comp
   rga -s vk-offline --asic gfx1102 --isa fa2.txt --livereg fa2_live.txt --comp attn_prefill_fa2_128x32.comp
   RADV_DEBUG=shaders,nocache ./bench_vk_attn --dump-isa | grep -E "VGPRs|LDS|Scratch|v_dot2_f32_f16|v_wmma_f32_16x16x16_f16|ds_swizzle|global_load_b128"
   ```
   **Pass/Fail Thresholds:** `ScratchSize == 0` on both; `attn_decode_tq3_gqa3`: `VGPRs <= 48` (16 waves/SIMD32), `LDS == 0`, verified `global_load_b128` + `v_dot2_f32_f16`; `attn_prefill_fa2_128x32`: `VGPRs <= 120`, `LDS <= 49152 B` (4 waves/SIMD32).

2. **Decode Split-KV GDDR6 Bandwidth & Prefill 264k FA-2 TFLOPS Benchmark (`RGP` / `rocprofv3`, `[GUIDE §9.3]`):**
   ```bash
   echo profile_standard | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level
   # Measure M=1 3:1 GQA Split-KV (8k, 64k, 264k) + M_chunk=8192 FA-2 at chunk_start=256k:
   MESA_VK_TRACE=rgp ./bench_vk_attn --ctx 8192,65536,264192 --splits 16,32,64 --verify-bias-264k
   ```
   **Pass/Fail Thresholds:**
   - Decode Split-KV at 264k achieves **`≥ 216 GB/s` (`≥ 75%` of 288 GB/s)** (`≤ 7.8 ms/token` for all 8 global visits) and LSE-Reduce + inv-FWHT **`≤ 0.20 ms/token`**.
   - Prefill FA-2 (`128×32`) at `chunk_start = 256k` sustains **`≥ 28 TFLOPS`** with **`< 10%`** 3-bit unpack overhead vs. FP16-KV control and **0 `NaN`/`INF`** on `q_pos = 264,191` relative-position bias (`max_abs_err < 1e-4` vs. FP32 reference).

3. **KV Format Quality & 264k Recall Falsification Gate (`[GROUND_TRUTH §3 #3]`, `[GUIDE §9.5]`):**
   - Evaluate `FP16 ref` vs. `Sym 3b TQ (1.575 GiB)` vs. `Unbiased K(2b+1b QJL)/V(3b) (1.606 GiB)` vs. `Asym K(3b+1b QJL)/V(3b) (1.858 GiB)` vs. `Dual Q4_0 (2.268 GiB)` on 4-needle 264k RULER/NIAH + HumanEval+ + WikiText-2.
   - **Pass/Fail Threshold:** Unbiased 3-bit TQ (`1.606 GiB`) MUST achieve **`≥ 92%` 264k NIAH**, **`KL ≤ 0.03`**, and beat `Dual Q4_0` at `-662 MiB` smaller VRAM; if NIAH `< 92%`, auto-escalate to `K(3b+1b QJL)/V(3b)` (`1.858 GiB`).

4. **Bidirectional 2 MiB Unified Arena Zero-Alloc Shrink Stress Test (`[DEAD_ENDS #21]`):**
   - Grow context continuously from `0 → 264,192` tokens across `412` submit-boundary KV-slab expansions under live KDE Wayland (`4.525 GiB` arena).
   - **Pass/Fail Threshold:** **`0` `vkAllocateMemory` calls**, **`0` `amdgpu` evictions/resets**, verified `+365` NVFP4 VRAM slots active at 8k shrinking deterministically to `700` slots at 264k with `0` ERT corruption.
