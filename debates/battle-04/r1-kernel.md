# Battle #4 — Round 1 Position Brief (`@kernel-architect`)

**Verdict:** Lock **Unbiased TurboQuant-3 (`K = 2-bit Lloyd-Max + 1-bit QJL unbiased residual` [`52 B/vec`, `3.25 bpe`] + `V = 3-bit Lloyd-Max MSE` [`50 B/vec`, `3.125 bpe`] = `1.606 GiB` global KV @ 264k + `12 MiB` FP16 128-sink/256-recent window)** with an opt-in coding/NIAH escalation profile to **Asymmetric TurboQuant-3.5 (`K = 3-bit + 1-bit QJL` + `V = 3-bit` = `1.858 GiB`, `-59` VRAM slots)**, executed entirely in the **rotated Walsh-Hadamard domain** (`1` forward FWHT on Q, `1` inverse FWHT on O — **zero inverse FWHTs inside the 264k loop!**):
1. **Decode Split-KV (`M = 1`, 3:1 GQA):** 3-Q-head-shared Wave32 FlashDecoding (`S = 64` splits = `512` Wave32s @ 264k, **`60 VGPRs` / `14` waves/SIMD32, `0 B` LDS, `0 B` scratch**), using branchless SGPR codebook selection (`0` LDS LUTs) and planar 128 B-aligned `P = 64`-token KV pages to hit **78%–85% of 288 GB/s GDDR6** with `+0` extra dispatches (`396` total `[battle-02/verdict-card.yaml]`).
2. **264k Prefill FlashAttention-2 (`M_chunk = 8,192`, `54%–55.5%` of 264k FLOPs):** 4-wave `Br = 64 × Bc = 32 × D = 128` `VK_KHR_cooperative_matrix` (`v_wmma_f32_16x16x16_f16`, FP32 online-softmax accumulators `[DEAD_ENDS #10]`), streaming `Q` (`16 KB`) from L0/L1 cache so LDS stays at **`12 KB/WG` (`8` waves/SIMD32, `112 VGPRs`, `0 B` scratch)** and sustaining **`~35–38 effective TFLOPS`** across quantized prior chunks (`321 FLOPs/byte`) + exact rotated FP16 active self-attention.
3. **On-the-Fly FP32 Bias & Unified 2 MB BDA Arena:** Zero `3 GB` dense bias tables (`[DEAD_ENDS #6]`) via 1-cycle ALiBi / 6-cycle log-bucket (`1.5 KB` L0 LUT) FP32 bias, plus a **bidirectional 2 MB huge-page VRAM arena** reclaiming **`+1.56 GiB` (`+373` homogeneous NVFP4 expert slots)** at 8k context (`1,523` headless [`99.2%` of all 12 core layers!] / `1,079` Wayland) with **0 `vkAllocateMemory` calls**.

---

## 1. Proposed Kernel / Math Path

### 1.1 Global KV Format & Planar 128 B-Aligned Page Layout (`[GUIDE §3 Idea 7, §8 Lever 2]`, `[DEAD_ENDS #12, #16]`)
- **Why Key vs. Value Asymmetry Matters at 264k Context:** In `softmax(Q · K^T / sqrt(128))`, Key quantization bias is **exponentiated** across `264,192` competing keys (causing plain 3-bit MSE shrinkage to lose buried needles in NIAH/RULER), whereas Value errors combine linearly (`sum_j p_j V_j`).
- **Default Locked Format — Unbiased TurboQuant-3 (`1.606 GiB` global @ `264,192` tok, `3.1875 bpe` avg):**
  - Rotate K & V once inside `Fused_RoPE_KVStore_TQ` (`[battle-02/verdict-card.yaml]`) via standalone 7-stage Wave32 `128`-pt FWHT + deterministic per-head sign flips `D = diag(±1)` (`4` elems/lane, DPP16 `XOR 1,2` + `ds_swizzle_b32` `XOR 4,8` + `v_permlanex16_b32` `XOR 16` `[DEAD_ENDS #15]`, `0 B` LDS).
  - **Keys (`K` = `2-bit` Lloyd-Max MSE + `1-bit` QJL unbiased residual = `52 B/vec`, `3.25 bpe`):**
    - `2-bit` codes (`32 B` = `2 × uvec4`, **zero cross-word 3-bit splits!**) + `1-bit` QJL residual signs (`16 B` = `1 × uvec4`) + `2 × FP16` planar norms (`||k||_2`, `||r||_2` = `4 B`). Guarantees **mathematically unbiased inner products** `E[Q · K_hat] = Q · K`!
  - **Values (`V` = `3-bit` Lloyd-Max MSE = `50 B/vec`, `3.125 bpe`):**
    - `3-bit` codes (`48 B` = `3 × uvec4` = exact `3 × global_load_b128`!) + `1 × FP16` planar norm (`2 B`).
  - **FP16 Anchor Window (`+12 MiB` total across 8 visits):** Keep first `128` attention-sink tokens + last `256` recent tokens in exact FP16 (eliminates sink-token distortion & streaming recent-token drift for `<3` NVFP4 slots!).
  - **High-Precision Profile Escalation (`TurboQuant-3.5`):** For extreme coding / 264k multi-needle NIAH if Phase 0 shows `K 2+1 QJL` dips below `>=92%` recall, flip a single runtime bit to `K = 3-bit Lloyd-Max + 1-bit QJL` (`68 B/vec`, `4.25 bpe`) + `V = 3-bit MSE` (`50 B/vec`) = **`1.858 GiB`** (`+252 MiB` = `-59` NVFP4 slots, still saving `+1.42 GiB` / `+332` slots vs. `K Q8_0 / V Q4_0`).
- **Exact Planar `P = 64`-Token Page Layout (100% 128 B GDDR6 Aligned `[DEAD_ENDS #16]`):**
  - Per `(visit, kv_head)` 64-token page:
    - `K_2bit` (`2,048 B` = `16 × 128 B`) + `K_qjl` (`1,024 B` = `8 × 128 B`) + `K_norms` (`256 B` = `2 × 128 B`) = **`3,328 B` (`26` cache lines)**.
    - `V_3bit` (`3,072 B` = `24 × 128 B`) + `V_norms` (`128 B` = `1 × 128 B`) = **`3,200 B` (`25` cache lines)**.
  - Page table for `264,192 / 64 = 4,128` pages: `4,128 × 4 B = 16.5 KiB` (100% L0/L1 cache resident).

### 1.2 Decode Split-KV Attention Kernel (`M = 1`, 3:1 GQA, Zero Inner-Loop FWHT)
- **Rotated-Domain Linearity Eliminates 264,192 Inverse FWHTs:** Because `H_128 D` is strictly orthogonal:
  1. Rotate all 24 Q heads **once** (`Q' = H_128 D Q` and `Q'_jl = S_qjl Q`) inside `Fused_RoPE_KVStore_TQ` (`[battle-02/verdict-card.yaml]`).
  2. Compute `Q' · K'` and `O' = sum_j p_j V'_j` **directly in the rotated domain** across all `264,192` tokens (**0 inverse FWHTs in the 264k inner loop!**).
  3. Run **1 single inverse 128-pt FWHT** (`D H_128 O'`) inside the final Split-KV LogSumExp reduction kernel (`24` Wave32s, `~0.1 µs`).
- **Grid & 3:1 GQA Sharing (`8` KV Heads → `512` Wave32s @ 264k):**
  - Dynamic split count `S = clamp(ceil(num_pages / 64), 16, 64)` (`S = 64` @ 264k → `8 × 64 = 512` Wave32s = `8` waves/SIMD32 across all 64 SIMD32s; `S = 16` @ 8k → `128` Wave32s).
  - Each Wave32 (`32` lanes = `128` dims, `4` dims/lane) holds **all 3 GQA Q-heads** (`Q'_0..2` + `Q'_jl,0..2` packed as FP16 in `12` VGPRs) and reads each K/V page **ONCE** for all 3 Q-heads (**3× GDDR6 bandwidth reduction** vs. 1-Q-head/wave!).
- **Zero-LDS Codebook Unpack (SGPR Constants, Zero Bank Conflicts):**
  - `2-bit` K Lloyd-Max (`±{0.4528, 1.5104}`): `val = sign * fma(bit0, c1 - c0, c0)` (**2 VALU ops, 0 LUTs, 0 LDS**).
  - `1-bit` K QJL residual: `v_xor_b32` sign-flip onto `Q'_jl` + `v_add_f32` (**0 multiplies!**).
  - `3-bit` V Lloyd-Max (`±{0.245, 0.756, 1.344, 2.152}`): 4 FP32 constants in **SGPRs** + 2 `mix()`/`v_cndmask_b32` + sign XOR (**4 VALU ops, 0 LDS**).
  - Inner-loop `Q' · K'` reduction uses 3-scalar `subgroupAdd()` (~15–20 cyc total across all 3 heads = ~6 cyc/head, hidden behind 14 waves/SIMD32 + `s_clause` `global_load_b128`).
- **Zero Dispatch Growth:** Split-KV + LogSumExp reduction maps 1:1 onto Battle #2's already-budgeted 2 global attention dispatches/visit (**`396` dispatches/token total**, `[battle-02/verdict-card.yaml]`).

### 1.3 264k Prefill FlashAttention-2 (`M_chunk = 8,192`, `Br = 64 × Bc = 32`, `12 KB` LDS/WG)
- **Solving the Navi 33 `128 KB` VGPR & `128 KB` WGP LDS Dual Ceiling (`[GROUND_TRUTH §1]`, `[DEAD_ENDS #1, #10]`):**
  - **Workgroup = `4` Wave32s (`16` query rows/wave → `Br = 64`), KV tile `Bc = 32`, `D = 128`:**
    - Why `Bc = 32` instead of `Bc = 64`? At `Bc = 64`, `O` (`64` VGPRs) + `S` (`32` VGPRs) + A/B (`16` VGPRs) + softmax (`8` VGPRs) = `120` VGPRs with **0 VGPR slack** (high risk of jumping to `144` VGPRs / `7` waves or spilling!). At `Bc = 32`, `S` drops to `16` VGPRs → **`112` VGPRs/wave (`120`-bucket = `8` waves/SIMD32, `8`-VGPR margin, `0 B` scratch!)**.
    - **Avoiding the `36 KB` LDS Occupancy Cliff:** Do NOT stage `Q` (`64×128` FP16 = `16 KB`) in LDS—`16 KB` pins 100% inside each CU's `32 KB` L0 vector cache! Stage ONLY the cooperatively unpacked `K/V` tile (`32×128` FP16 = **`8 KB`**, sequentially reused for `K` then `V`) + softmax `P` (`64×32` FP16 = **`4 KB`**) = **`12 KB` LDS/WG** (`8` WGs/WGP × `12 KB = 96 KB <= 128 KB` WGP LDS → **zero LDS occupancy limit!**).
- **Two-Phase Rotated-Domain `M_chunk = 8,192` Execution:**
  - **Phase 1 — Quantized Prior Chunks `[0 .. chunk_start)` (up to `256k` tokens):** All 4 waves cooperatively unpack each `Bc = 32` TurboQuant K-page (`K'` 2-bit + 1-bit QJL) into `8 KB` LDS → `16 × v_wmma_f32_16x16x16_f16` (`S = Q' · K'^T`, FP32 acc `[DEAD_ENDS #10]`) → add on-the-fly FP32 bias + online softmax → unpack `V'` (`3-bit`) into the same `8 KB` LDS → `16 × v_wmma_f32_16x16x16_f16` (`O' += P · V'`). Per tile: `1,024` WMMA cycles vs. `~136` coop-unpack + softmax/bias cycles → **`88%` WMMA efficiency (`~35–38 effective TFLOPS`)** at **`321 FLOPs/byte`** (100% compute-bound, 0 inverse FWHTs in loop!).
  - **Phase 2 — Active Causal Chunk `[chunk_start .. chunk_end)` (`8,192` tokens):** Continues online `(m, l, O')` directly over exact rotated FP16 `K'_chunk, V'_chunk` (no dequant cost, exact self-attention), followed by **1 single inverse 128-pt FWHT** on `O'` in the epilogue.

### 1.4 On-the-Fly FP32 Bias (`[DEAD_ENDS #6]`) & Dynamic Bidirectional 2 MB BDA Arena
- **Zero `3 GB` Bias Table (`[DEAD_ENDS #6]`):** Compute `d = q_pos - k_pos` (1 cycle; causal mask `k_pos > q_pos → -INF`) directly in FP32 before online softmax:
  - *ALiBi linear slope:* `fma(-slope_h, float(d), S)` (**1 cycle**, SGPR `slope_h`).
  - *T5/log-bucket bias:* `v_log_f32` bucket index + `1.5 KB` L0-resident FP16 bucket LUT (`24` heads × `32` buckets, **~6–8 cycles, `0 B` GDDR6**).
- **Zero-Alloc Bidirectional 2 MB Huge-Page VRAM Arena (`[GUIDE §2.3, §3 Idea 5]`):** Combine `VRAM_Expert_Pool + Global_KV_Pool` into one contiguous 2 MB huge-page `VkDeviceMemory` slab (`6.41 GiB` headless / `4.56 GiB` Wayland). Homogeneous `4.273 MiB` NVFP4 experts grow bottom-up; `P = 64` KV pages grow top-down in `4.273 MiB` (`10`-page = `640`-token) BDA blocks, committing boundary shifts strictly at Battle #2 submit boundaries (`[DEAD_ENDS #21]`).

---

## 2. Register, LDS & Bandwidth Budget (`gfx1102` — 128 KB = 1,024 VGPRs/SIMD32)

### 2.1 Attention Kernel VGPR, Occupancy & LDS Audit (`[GROUND_TRUTH §1]`, `[DEAD_ENDS #1, #10]`)

| Kernel (`gfx1102` RADV ACO) | Tile / Grid | VGPR Breakdown / Wave32 | VGPR Bucket | Waves / SIMD32 | LDS / WG | Scratch | Target Rate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Global_SplitKV_TQ3_Decode`** | `S=64` × `8` KVh (`512` WGs), 3:1 GQA | `12 Q'_rot/jl + 12 O'_f32 + 6 m/l + 16 b128_buf + 14 unpack/ptr = 60` | **`72`** (`≤64` opt) | **`14`** (1008/1024) | **`0 B`** | **`0 B`** | **78%–85%** GDDR6 |
| **`Global_SplitKV_Reduce_InvFWHT`** | `24` Q heads (`24` Wave32s) | `4 O'_f32 + 8 lse/tmp + 16 misc = 28` | **`48`** | **`16`** | **`0 B`** (`ds_swizzle`) | **`0 B`** | `~12 µs` |
| **`Local_1k_Ring_Decode`** | `40` visits, `8` KVh × `4` splits | `6 Q + 12 O + 6 m/l + 16 buf + 12 misc = 52` | **`72`** | **`14`** | **`0 B`** | **`0 B`** | IC-hit (`~115 ns`) |
| **`Prefill_FA2_CoopTQ3`** (`M_chunk=8k`) | `4`-wave `Br=64 × Bc=32 × D=128` | `64 O_f32 + 16 S_f32 + 16 A/B + 16 softmax/bias/ptr = 112` | **`120`** | **`8`** (960/1024) | **`12 KB`** (`96 KB`/WGP) | **`0 B`** | **`~35–38 TFLOPS`** |

### 2.2 Global KV Format Comparison & Dynamic Context VRAM Reallocation (`264,192` tok, 8 Global Visits)

| Global KV Format (+ `160 MiB` Fixed Local FP16) | Exact 264k Global VRAM | Decode KV Traffic @ 264k (`GB/tok`) | 264k Wayland NVFP4 VRAM Slots (`4.56 GiB` Arena) | 264k Headless NVFP4 VRAM Slots (`6.41 GiB` Arena) | 264k NIAH / Coding Quality Risk |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Unbiased TurboQuant-3 (`K 2+1 QJL / V 3b` + `12 MiB` FP16 anchors) *(Default)*** | **`1.618 GiB`** | **`1.74 GB`** (`+0.17` local = `1.91 GB`) | **`703`** (`2.94 GiB`) | **`1,148`** (`4.79 GiB`) | **Low** (unbiased `Q·K`, FP16 sinks) |
| **Asymmetric TurboQuant-3.5 (`K 3+1 QJL / V 3b` + anchors) *(Strict Profile)*** | `1.870 GiB` | `2.01 GB` | `644` (`-59` slots) | `1,089` (`-59` slots) | **Very Low** (near-FP16 NIAH) |
| **Plain TurboQuant-3 MSE (`K 3b MSE / V 3b MSE`, no QJL)** | `1.575 GiB` | `1.69 GB` | `714` (`+11` slots) | `1,158` (`+10` slots) | **Medium** (MSE `Q·K` shrinkage bias) |
| **Dual `Q4_0` Unrotated (`[GUIDE §3 Idea 7]`)** | `2.267 GiB` | `2.43 GB` (`+40%` BW!) | `549` (`-154` slots) | `993` (`-155` slots) | **Medium-High** (Key outlier spikes) |
| **Asymmetric `K Q8_0 / V Q4_0` (`[GUIDE §3 Idea 7]`)** | `3.275 GiB` | `3.52 GB` (`+102%` BW!) | **`308`** (`-395` slots — **thrash!**) | `752` (`-396` slots) | **Low** (prohibitive VRAM cost) |
| **Dynamic Arena @ `8k` Context (`51 MiB` KV)** *(TurboQuant-3)* | **`0.050 GiB`** | `0.05 GB` | **`1,079` (`+376` slots!)** | **`1,523` (`99.2%` of all L6–17 core!)** | **Zero** (`+376` extra hot experts!) |

*Scorecard Impact (`[GROUND_TRUTH §3]`):* Decode GDDR6 utilization stays **78%–85% (`225–245 GB/s`)**; total 264k VRAM-hit decode bytes = `3.16 GB` weights + `1.91 GB` KV = `5.07 GB/tok` → **`44–48 tok/s` Headless**; dispatches stay **`396/tok`** (`298` 2-pass); 264k global FlashAttention (`3,426–3,592 TFLOPs`) completes in **`~95–102 s`** @ `~36 TFLOPS` (zero OOM, zero inverse-FWHT inner-loop overhead).

---

## 3. Why Competing Paths Lose Here

1. **Why Asymmetric `K Q8_0 / V Q4_0` and Dual `Q4_0` Lose at 264k (`[GUIDE §3 Idea 7]`):** `K Q8_0 / V Q4_0` consumes `3.275 GiB` at 264k—collapsing Wayland VRAM experts from `703` down to **`308` slots** (evicting >75% of core layers into RAM/NVMe) and doubling 264k attention bandwidth (`3.52` vs. `1.74 GB/tok`, `+7.5 ms/tok`!). Even Dual `Q4_0` (`2.267 GiB`) forfeits `154` VRAM expert slots and `+3.0 ms/tok` GDDR6 traffic while suffering worse Key outlier distortion than rotated QJL TurboQuant.
2. **Why Plain 3-Bit MSE TurboQuant Loses to `2+1 QJL` Unbiased TurboQuant on 264k Retrieval:** Plain 3-bit Lloyd-Max MSE introduces systematic inner-product attenuation bias on `Q · K` across `264,192` softmax competitors for a trivial `31 MiB` (`7`-slot) saving, whereas `2-bit MSE + 1-bit QJL` (`52 B/vec`) restores mathematically unbiased dot products AND eliminates cross-word 3-bit bit-unpacking on Keys (`32 B` = `2 × uvec4` + `16 B` = `1 × uvec4`).
3. **Why CPU DDR4 KV Tiering & Permanent Sparse KV Eviction Lose (`[GUIDE §4]`):** Streaming `1.61 GiB` KV over `12.5 GB/s` PCIe 4.0 x8 caps decode at **`7.2 tok/s` (`138 ms/tok`)**—6× slower than GDDR6! Permanent token eviction (H2O/SnapKV) irreversibly destroys long-range coding variable lookup and multi-needle NIAH recall (`[GROUND_TRUTH §3 #3]`). (Non-destructive page-summary block-sparse selection over VRAM-resident TurboQuant KV is strictly an optional prose-only knob, never the lossless baseline.)
4. **Why Static KV Partitioning & Naive `Br=64 × Bc=64` LDS-Q FlashAttention Lose:** Static `1.61 GiB` KV partitioning wastes `1.56 GiB` (`376` VRAM NVFP4 expert slots!) at 8k context; staging `Q` + double-buffered `Bc=64` KV in LDS consumes `36–48 KB/WG` (throttling WGP occupancy to `2–3` waves/SIMD32) and pushes VGPRs to `120+` with zero spill margin under Navi 33's 128 KB VGPR/SIMD ceiling (`[DEAD_ENDS #1]`).

---

## 4. Falsifiable Validation Test (`[GUIDE §9.1–§9.5]`)

Run this **<= 2-hour Phase 0 `gfx1102` Attention & 264k KV Falsification Suite** under CachyOS headless TTY (`profile_standard` DPM) and Wayland Desktop:

1. **RGA v2.15 + `RADV_DEBUG=shaders` Static ISA & Occupancy Gate (`[GUIDE §9.2]`):**
   - Compile `global_splitkv_tq3_decode.comp`, `global_splitkv_reduce_invfwht.comp`, and `prefill_fa2_cooptq3.comp` targeting `gfx1102`.
   - **Pass Criteria:** `ScratchSize == 0` on all 3; `global_splitkv_tq3_decode`: `VGPRs <= 72` (`>=14` waves/SIMD32), `LDS == 0`, confirmed `s_clause` + `global_load_b128` on planar `K_2bit`/`K_qjl`/`V_3bit`; `prefill_fa2_cooptq3`: `VGPRs <= 120` (`>=8` waves/SIMD32), `LDS <= 16 KB/WG`, confirmed `v_wmma_f32_16x16x16_f16` (FP32 acc `[DEAD_ENDS #10]`) and `0` `ds_swizzle_b32` inside the 264k K/V inner loop.
2. **264k Decode Split-KV Bandwidth & Prefill FlashAttention-2 Roofline (`RGP` SQTT, `[GUIDE §9.3]`):**
   - Benchmark 8-visit `264,192`-token paged TurboQuant-3 KV decode (`M = 1`, `S ∈ {16, 32, 64, 96}`) and `M_chunk = 8,192` causal FlashAttention-2 (with on-the-fly FP32 ALiBi & log-bucket bias) against an FP16 KV reference.
   - **Pass Criteria:** Decode Split-KV sustains **`>= 216 GB/s`** (`>=75%` of 288 GB/s, `<= 8.0 ms` for all 8 global visits @ 264k); Prefill FlashAttention-2 sustains **`>= 30 effective TFLOPS`** across quantized prior chunks (`<= 12%` overhead vs. FP16-KV FlashAttention-2); bidirectional BDA arena reclaims **`+370` NVFP4 slots** at 8k context in `< 200 µs` with `0` `vkAllocateMemory` calls.
3. **264k Quality Guardrail: Unbiased TurboQuant-3 vs. Plain 3-Bit MSE vs. TurboQuant-3.5 vs. `K Q8 / V Q4` (`[GROUND_TRUTH §3 #3]`):**
   - Evaluate 4-needle 128k/264k RULER/NIAH + WikiText-2 + 500k-token code corpus across all 4 formats against FP16-KV reference.
   - **Pass/Pivot Threshold:** Default Unbiased TurboQuant-3 (`K 2+1 QJL / V 3b` + 128-sink/256-recent FP16) MUST achieve **`>= 92%` 264k NIAH recall**, **`KL <= 0.03`**, and beat plain 3-bit MSE on 264k NIAH. **Pivot Trigger:** If `K 2+1 QJL` drops below `92%` NIAH or `> 1.5%` HumanEval+ on coding, auto-promote the coding/retrieval profile to **Asymmetric TurboQuant-3.5 (`K 3+1 QJL / V 3b`, `1.87 GiB`)** while retaining TurboQuant-3 (`1.62 GiB`) for general long-context prose.
