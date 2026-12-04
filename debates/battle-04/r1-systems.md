# Battle #4 — Round 1 Systems, Memory & I/O Position (`@systems-io-eng`)

## Executive Verdict: Context-Adaptive TurboQuant 3-Bit KV (`1.58 GiB` @ `264,192` tok) Inside a Unified Dual-End 2 MB Huge-Page BDA Arena Wins Across 8k–264k

Building on Battle #1–#3's locked architecture (`[battle-01/verdict-card.yaml]`: Path A `4.273 MiB` NVFP4 / `7.832 MiB` MXFP8 + standalone 128-pt FWHT `[DEAD_ENDS.md #12]`; `[battle-02/verdict-card.yaml]`: single-runtime Mesa RADV Vulkan indirect PM4 IBs, `396` dispatches/tok `[DEAD_ENDS.md #13, #20–#22]`; `[battle-03/verdict-card.yaml]`: CPU-only `MAP_HUGETLB` `O_DIRECT`/`io_uring` pool + `100%` homogeneous NVFP4 VRAM `[DEAD_ENDS.md #19, #26–#30]`):

1. **Global KV Format (`[GUIDE §3 Idea 7, §8 Lever 2]`, `[DEAD_ENDS.md #12]`):**
   - **Lock Option A (TurboQuant 3-Bit KV: 128-pt FWHT + random sign flips + 3-bit Lloyd-Max/PolarQuant codebook, planar FP16 scale/128 = `50 B/head` = `3.125 bpe`) for `> 32k–264k` (`1.576 GiB` global @ `264,192` tokens)**, paired with **unrotated `K Q8_0 / V Q4_0` at `≤ 32k`** (`0.10 GiB` @ 8k, `0.41 GiB` @ 32k — near-lossless when VRAM is abundant).
   - **Quality Escape Hatch (`Option B2` Asymmetric TurboQuant `K 4-bit / V 3-bit` = `1.827 GiB` @ 264k):** Costs `+258 MiB` (`-60` NVFP4 VRAM slots) only if Phase 0 264k NIAH/coding fails 3-bit Keys; still leaves `+109` NVFP4 slots above `6.41 GiB` core lock on Wayland!
   - **Hard Rejects:** Plain `K Q8_0 / V Q4_0` at 264k (`3.28 GiB` global → leaves only `268` NVFP4 VRAM slots on Wayland = catastrophic thrash), Dual `Q4_0` (`2.27 GiB` → `-165` VRAM slots and `+44%` attention bandwidth vs. TQ 3-bit), **CPU DDR4 KV Tiering** (`1.58 GiB / 12.5 GB/s = 135 ms/tok` = **`7.4 tok/s` PCIe wall**, or `50 ms/tok` on 5600X DDR4 stealing AVX2 cold-expert bandwidth!), and **permanent lossy Sparse Eviction** (irreversibly destroys 264k NIAH needles; allow ONLY opt-in lossless `32 MiB` page-summary block-sparse filtering over full VRAM-resident TQ 3-bit KV).
2. **Unified Dual-End 2 MB Huge-Page BDA Arena (`+331–355` Extra NVFP4 Slots at `8k–32k`, Zero `vkAllocateMemory`!):**
   - Allocate **ONE contiguous 2 MB-aligned `VkDeviceMemory` BDA arena (`4.40 GiB` Wayland / `6.25 GiB` Headless)**. Grow the **Paged Global KV Pool (`64` tok/page = `400 KiB`, `5` pages per `2 MiB` slab)** **bottom-up** and the **Homogeneous `4.273 MiB` NVFP4 Expert Pool** **top-down** (`PINNED_STATIC` at top). At `8k` context, unused global KV VRAM automatically expands VRAM expert residency from `675 → 1,030` slots on Wayland (`+355` slots = `67.1%` of core!) and `1,119 → 1,473` slots Headless (`+354` slots = `95.9%` of core!) with **zero Vulkan allocation churn** and **submit-boundary eviction safety (`[DEAD_ENDS.md #21]`)**.
3. **128 KB VGPR Attention & On-the-Fly Positional Bias (`[DEAD_ENDS.md #1, #6, #10, #15]`):**
   - **Decode Split-KV (`M = 1`, 3:1 GQA):** `8 KV heads × 16–32 splits` (`128–256` WGs), each Wave32 reusing loaded K/V across all `3` GQA Q-heads (`3×` GDDR6 reduction), computing `q'·k` in rotated domain and applying **1 single inverse 128-pt FWHT** on `O` inside `SplitK_LogSumExp_Reduce` (`264,192 → 1` inverse FWHTs, respecting `[DEAD_ENDS.md #15]`), `8`-entry FP16 codebook in `4` SGPRs (`<= 64` VGPRs, `0` LDS, `0` scratch), `+0` extra dispatches beyond Battle #2's locked `396/tok`.
   - **Prefill (`M_chunk = 8,192`) & On-the-Fly Bias:** 4-wave `VK_KHR_cooperative_matrix` (`Br = 64, Bc = 64`, FP32 online-softmax accumulators, `<= 120` VGPRs, `<= 32 KB` LDS `<< 64 KB/WG`), keeping the active chunk's `8,192` rotated FP16 K/V (`32.0 MiB`) inside the aliased `102.6 MiB` prefill workspace (`37.7 + 32.0 = 69.7 MiB < 102.6 MiB`) and computing relative-position bias on-the-fly in registers (`0 B` `3 GB` F32 table `[DEAD_ENDS.md #6]`).

### Invariant Evaluation Scorecard Projection (`[GROUND_TRUTH.md §3]`, `[GUIDE §9.5]`)
| Metric | Target | **Proposed TQ 3-Bit + Unified 2 MB BDA Arena** | Dual `Q4_0` KV (`2.27 GiB`) | CPU DDR4 KV Tiering (`12.5 GB/s` PCIe) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util ($B=1$ Decode)** | `75%–85%+` (`216–245 GB/s`) | **`78%–85%`** (128–256 Split-KV WGs, 3:1 GQA register reuse, exact `128 B` coalesced `64`-tok pages; `~7.4 ms` 264k attn vs `10.7 ms` Q4_0) | `75%–82%`, but `+44%` attn bytes/tok + `-165` VRAM expert slots | **FAIL** (`135 ms/tok` PCIe / `50 ms/tok` DDR4 = `7–15 tok/s` ceiling) |
| **2. Dispatch & Launch Efficiency** | `<1,500–2,000` nodes/tok, `<10%` idle | **`396` dispatches/tok** (`298` @ 2-pass; `+0` beyond `[battle-02/verdict-card.yaml]`); `<5.2%` idle gap | `396` dispatches/tok, higher cold-miss stalls | Blows `<10%` idle gap on PCIe sync |
| **3. Quality Guardrail (PPL / KL / 264k NIAH)** | `>= 92%` NIAH, `KL <= 0.05` | Near-lossless `K Q8_0/V Q4_0` at `≤32k`; TQ 3-bit (`14.6 dB` SNR, zero calibration `[GUIDE §8 Lever 2]`) at `>32k–264k` + `K 4-bit/V 3-bit` fallback if NIAH `< 92%` | Lower KV SNR than rotated 3-bit TQ at 1.44× size | 0 KV loss, unusable speed |

---

## 1. Exact 8 GB VRAM + 16 GB RAM Budget Table (`264,192` Tokens Exact)

Exact KV math (`8` global visits × `8` KV heads = `64` head-visits; `head_dim = 128`):
- **TurboQuant 3-bit (planar):** `48 B` codes + `2 B` planar FP16 scale = `50 B/head` (`100 B` K+V) → `64`-tok page = `400 KiB` (`5` pages = `2,000 KiB` per `2 MiB` huge-page slab) → `4,128` pages @ `264,192` tok = `1,612.5 MiB` (`807 × 2 MiB` = **`1.576 GiB`**).
- **Asymmetric TQ `K 4-bit / V 3-bit` (fallback):** `66 B` K + `50 B` V = `116 B` → `64`-tok page = `464 KiB` → `4,128` pages = `1,870.5 MiB` (**`1.827 GiB`**).
- **Unrotated `K Q8_0 / V Q4_0` (short-context `≤32k`):** `136 B` K + `72 B` V = `208 B` → `8,192` tok = **`0.102 GiB`** (`52 × 2 MiB`); `264,192` tok = **`3.276 GiB`** (OOM/thrash).

### 1A. 8.00 GiB RX 7600 VRAM Budget (Unified Dual-End 2 MB BDA Arena Across `8k → 32k → 264k`)

| VRAM Allocation Component | Headless 8k (`K8/V4`) | Headless 32k (`TQ 3b`) | **Headless 264k (`TQ 3b`)** | Wayland 8k (`K8/V4`) | **Wayland 264k (`TQ 3b`)** | Wayland 264k (`K4/V3` Fallback) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OS / Wayland KWin (`VK_EXT_memory_budget`) / `amdgpu` FW & PT** (`[GUIDE §2.6, §3 Idea 8]`) | 0.35 GiB | 0.35 GiB | 0.35 GiB | 2.20 GiB | 2.20 GiB | 2.20 GiB |
| **Non-Expert `PINNED_STATIC`** (LM head Q8 `0.62` + Attn `0.28` + FP16 gates/routers `0.19`) | 1.09 GiB | 1.09 GiB | 1.09 GiB | 1.09 GiB | 1.09 GiB | 1.09 GiB |
| **Local Sliding-Window KV** (40 visits × 1,024 tok FP16 ring `[GROUND_TRUTH.md §2]`) | 0.16 GiB | 0.16 GiB | 0.16 GiB | 0.16 GiB | 0.16 GiB | 0.16 GiB |
| **Decode Activations, Indirect PM4 IBs, `2 MiB` ReBAR WC, `16.5 KiB` KV Page Table & `390 KiB` Split-KV Scratch** | 0.15 GiB | 0.15 GiB | 0.15 GiB | 0.15 GiB | 0.15 GiB | 0.15 GiB |
| **Unified 2 MB Arena — Bottom-Up Paged Global KV Pool** (`[GUIDE §3 Idea 7, §8 Lever 2]`) | **0.10 GiB** | **0.20 GiB** | **1.58 GiB** | **0.10 GiB** | **1.58 GiB** | **1.83 GiB** |
| **Unified 2 MB Arena — Top-Down Homogeneous NVFP4 Expert Pool** *(incl. `16`-slot `0.07 GiB` `promo_staging` + `24`-slot `0.10 GiB` prefill alias `[battle-03/verdict-card.yaml]`)* | **6.15 GiB** | **6.05 GiB** | **4.67 GiB** | **4.30 GiB** | **2.82 GiB** | **2.57 GiB** |
| **Total VRAM (Hard Ceiling, Zero Fragmentation)** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** |
| **Homogeneous `4.273 MiB` NVFP4 VRAM Slots (Decode / Prefill Active)** | **1,473 / 1,433** | **1,449 / 1,409** | **1,119 / 1,079** | **1,030 / 990** | **675 / 635** | **615 / 575** |

### 1B. 16.00 GiB DDR4 System RAM Budget (`O_DIRECT` + `io_uring` `MAP_HUGETLB`, Zero CPU KV Tiering)

| System RAM Component | **Headless 264k (`TQ 3b`, 0% NVMe)** | **Wayland 264k (`TQ 3b`, 6 GiB Cap)** | Wayland 264k (`K4/V3` Fallback) |
| :--- | :---: | :---: | :---: |
| **CachyOS Kernel + TTY / KDE Plasma 6 Wayland + Desktop Apps** | 0.80 GiB | 3.20 GiB | 3.20 GiB |
| **Token Embedding Table** (pinned DDR4, CPU single-row lookup → ReBAR) | 0.70 GiB | 0.70 GiB | 0.70 GiB |
| **CPU-Only `MAP_HUGETLB` Dual-Slab RAM Expert Pool** (`1 GiB`-sliced `io_uring` `[DEAD_ENDS.md #19, #27]`, `[battle-03/verdict-card.yaml]`) | **9.93 GiB** (`6.01 GiB` = `1,441` NVFP4 + `3.92 GiB` = `512` MXFP8) | **6.00 GiB** (`4.50 GiB` = `1,078` NVFP4 [incl. `8`-slot `34 MiB` quarantine] + `1.50 GiB` = `196` MXFP8) | **6.00 GiB** (`4.50 GiB` NVFP4 + `1.50 GiB` MXFP8) |
| **Vulkan GTT Staging Ring** (`128 MiB`, `<1.6%` of 8 GiB TTM GTT `[DEAD_ENDS.md #19]`) | 0.13 GiB | 0.13 GiB | 0.13 GiB |
| **Engine Runtime, RADV Cache, `24 KiB` L1d ERT, `48 KiB` Disk Table, `io_uring` SQ/CQ, AVX2 Scratch** | 0.39 GiB | 0.39 GiB | 0.39 GiB |
| **Guaranteed Free OS Headroom (Zero Swap, Zero CPU KV Storage)** | **4.05 GiB** | **5.58 GiB** | **5.58 GiB** |
| **Total Host DDR4** | **16.00 GiB** | **16.00 GiB** | **16.00 GiB** |
| **Combined NVFP4 Prefill Core Capacity vs. `1,536` (`6.41 GiB` `[DEAD_ENDS.md #11]`)** | **2,520 > 1,536 (100% locked)** | **1,705 > 1,536 (+169 cushion → 0× 3-pass NVMe re-reads!)** | **1,645 > 1,536 (+109 cushion → 0× re-reads!)** |

---

## 2. Data-Movement & Submission Path (Paged KV Layout, Unified Arena Transitions & Attention Pipeline)

### 2.1 Exact 128 B-Coalesced Paged KV Layout (`64` Tokens/Page, Planar Scales `[DEAD_ENDS.md #16]`)
```text
Unified Dual-End 2 MiB-Aligned VkDeviceMemory Arena (4.40 GiB Wayland / 6.25 GiB Headless):
  [0x0000_0000 ---> Growing Upward in 2 MiB Slabs]    Global Paged KV Pool (5 x 400 KiB pages = 320 tok / 2 MiB)
  [   ... Dynamic Waterline (Submit-Boundary) ... ]   Zero vkAllocateMemory; 1 NVFP4 slot evicted per 4.27 MiB KV growth
  [<--- Growing Downward in 4.273 MiB Slots  TOP ]    Dynamic NVFP4 | Prefill Alias (24) | promo_staging (16) | PINNED_STATIC

Single 64-Token Global KV Page (1 Head, Planar K or V = 3,200 B = 25 x 128 B exact):
  [Bytes 0 .. 3,071]   : 64 tok x 48 B (128 x 3-bit codes; 6 x global_load_b128/Wave32, 100% coalesced)
  [Bytes 3,072 .. 3,199]: 64 x FP16 planar norms/scales (1 x 128 B cache line; 0 misalignment [DEAD_ENDS #16])
  KV Page Table (VRAM L2-resident): uint32_t page_base_2mb_off[4,128] = 16.5 KiB (100% L2 hit, ~115 ns)
```
- **Context Reallocation Sync Protocol (`8k → 264k`, Zero Eviction Race `[DEAD_ENDS.md #21]`):** Whenever `seq_len` crosses a `320`-token (`2 MiB`) slab boundary and `kv_top_addr + 2 MiB > expert_floor_addr`, the host flags the lowest-address NVFP4 slot(s) for eviction at the **next submit boundary** (6-layer block Wayland / inter-token Headless), commits the ERT clear to the mirrored `24 KiB` ERT, and hands the `2 MiB` huge-page slab to the KV page table—**zero `vkAllocateMemory`, zero `amdgpu` TTM fragmentation, zero `LOCKED_IN_PASS` race**. At `> 32k` threshold (or pre-selected for prompts `> 32k`), a single `~1.5 ms` GPU compaction kernel converts `K Q8_0 / V Q4_0` pages in-place to 3-bit TurboQuant pages (`416 → 202 MiB`), returning `+50` NVFP4 slots immediately.

### 2.2 Decode Split-KV & 264k Prefill Attention Execution Flow (`[GROUND_TRUTH.md §1–§3]`, `[DEAD_ENDS.md #6, #10, #15, #20]`)
- **Decode (`M = 1`, 8 Global Visits — `+0` Extra Dispatches Within Battle #2's `396/tok`):**
  1. `Fused_RoPE_KVStore_TQ` (`[DEAD_ENDS.md #20]` separate from `Fused_QKV_GEMV`): Runs 7-stage register-local 128-pt Wave32 FWHT (`4 elems/lane`, DPP16 `XOR 1,2` + `ds_swizzle_b32` `XOR 4,8` + `v_permlanex16_b32` `XOR 16` `[DEAD_ENDS.md #15]`) on `Q` (kept rotated in L2), `K`, and `V`; quantizes new `K, V` to 3-bit codes + planar FP16 scale and writes into the current `64`-tok page.
  2. `FlashDecoding_SplitK` (`8 KV heads × 16–32 splits = 128–256` WGs, `<= 64` VGPRs, `0` LDS, `0` scratch): Each Wave32 holds all `3` GQA rotated Q-heads (`3 × 4` FP32/FP16 regs), loads `64`-tok planar K/V pages via `s_clause` + `global_load_b128` using the `16.5 KiB` L2 page table, unpacks 3-bit codes via `4`-SGPR `8`-entry FP16 codebook, computes `q'·k` + **on-the-fly FP32 relative-position bias** (`rel_pos = q_pos - k_pos`, `<= 256 B` SGPR slope/bucket table `[DEAD_ENDS.md #6]`), and writes rotated FP32 partial `O'` + `(m, l)` (`390 KiB` total in L2).
  3. `SplitK_LogSumExp_Reduce` (`24` Q-head WGs, `~4 µs`): Merges `16–32` splits in FP32, then runs **ONE single inverse 128-pt Wave32 FWHT** on final `O'` before `OProj_GEMV`.
- **Prefill (`M_chunk = 8,192`, 54%–55.5% of 264k FLOPs `[DEAD_ENDS.md #14]`):**
  - **Active Chunk `[chunk_start .. chunk_start + 8192)`:** Hold active `8,192`-tok rotated K/V in unquantized FP16 (`32.0 MiB`) inside the aliased `102.6 MiB` prefill workspace (`37.7 MiB` residual + `32.0 MiB` active K/V = `69.7 MiB < 102.6 MiB`), running `4`-wave `VK_KHR_cooperative_matrix` FlashAttention-2 (`Br = 64, Bc = 64`, FP32 online-softmax accumulators, `<= 120` VGPRs, `<= 32 KB` LDS `<< 64 KB/WG`, on-the-fly FP32 rel-pos bias `[DEAD_ENDS.md #6, #10]`) with zero dequantization overhead.
  - **Prior Chunks `[0 .. chunk_start)`:** Cooperatively load `Bc = 64` paged 3-bit TurboQuant K/V blocks (`Nontemporal` `SLC=1` hints on historical pages `[GUIDE §3 Idea 4]`) into double-buffered `32 KB` LDS (`16 KB` K + `16 KB` V FP16) for `VK_KHR_cooperative_matrix`, applying **one** inverse 128-pt FWHT on the final `8,192 × 3072` attention output, then quantizing the active chunk's K/V into 3-bit pages at chunk exit.

---

## 3. Linux / Firmware Risk Audit

| Risk / Failure Mode | Concrete Mechanism | Mandatory Mitigation & Fallback Behavior |
| :--- | :--- | :--- |
| **1. `3 GB` Relative-Position Bias OOM (`[DEAD_ENDS.md #6]`)** | Pre-allocating dense FP32 bias past `12k` context instantly OOM-kills `8 GB` VRAM / KDE Wayland. | Compute `rel_pos = q_pos - k_pos` on-the-fly in FP32 registers from a `<= 256 B` SGPR/UBO bucket-slope table inside both local (1,024 ring) and global (264k paged) attention shaders (`0 B` bias VRAM). |
| **2. GPUVM TLB Thrashing Across `264k` Random/Paged KV Walks (`[GUIDE §2.3, §3 Idea 7]`)** | Allocating hundreds of small per-page `VkDeviceMemory` KV blocks creates `4 KiB` PTE fragmentation and blows out Navi 33's GPUVM L1/L2 TLB during 264k attention scans. | Allocate the entire Unified Dual-End Arena (`4.40 GiB` Wayland / `6.25 GiB` Headless) as **1 single 2 MB-aligned `VkDeviceMemory` allocation** → `amdgpu` TTM guarantees contiguous 2 MB huge-page GPUVM PTEs (`<= 807` PTEs cover 100% of 264k KV). |
| **3. Unified Arena Waterline Race With Async `Q_PROMO` (`[DEAD_ENDS.md #21]`)** | Growing the KV pool upward into an active NVFP4 expert slot mid-submit overwrites live expert weights during MoE GEMV. | Waterline advancement (`kv_top += 2 MiB`) and NVFP4 boundary eviction execute **exclusively at submit boundaries** (6-layer block Wayland / inter-token Headless) synchronized via Vulkan Timeline Semaphore (`Q_COMP` idle before ERT/page-table commit). |
| **4. 264k Prefill Attention Watchdog / Wayland Freeze (`[DEAD_ENDS.md #22]`)** | A single monolithic `8,192 × 264,192` FlashAttention dispatch takes `~10–15 s` across 8 global layers (`~1.2–1.9 s`/layer) — exceeding KDE Plasma 6 Wayland's `16.6 ms` frame budget and risking `amdgpu` `10 s` TDR GPU reset (killing Wayland on no-iGPU 5600X `[GROUND_TRUTH.md §1]`). | **Mandatory Wayland Prefill Tiling:** Split 264k global prefill attention into **`512`-token Q-query sub-dispatches** (`~75–120 ms` / or `128`-token `~18–30 ms` per `vkQueueSubmit` on Wayland, `1` submit/layer headless), keeping every individual DRM CS job `< 30 ms` (`<< 10 s` TDR) and KWin desktop responsive! |
| **5. `gfx1102` 128 KB VGPR Spill in FlashAttention-2 & Split-KV (`[DEAD_ENDS.md #1, #10]`)** | FP32 online-softmax accumulators (`Br=64, Bc=64`) + 3-bit unpack LUT exceeding `120 VGPRs/wave` or `64 KB LDS/WG` triggers hidden scratch VRAM spills. | Hard RGA v2.15 + `RADV_DEBUG=shaders` gate (`[GUIDE §9.2]`): enforce `ScratchSize == 0`, `VGPRs <= 64` (Split-KV decode, `0` LDS) and `<= 120` (4-wave `Br=64, Bc=64` FlashAttention-2, `<= 32 KB` LDS); if ACO spills at `Br=64`, drop cleanly to `Br=32, Bc=64` (`<= 96` VGPRs, `10` waves/SIMD). |
| **6. 264k NIAH Quality Drop Under 3-Bit Keys (`[GROUND_TRUTH.md §3 #3]`)** | Softmax exponentiation amplifies Key quantization noise at `264k` depth. | Keep first `128` sink tokens + last `1,024` local window in full FP16; if Phase 0 264k NIAH `< 92%`, toggle `K 4-bit / V 3-bit` (`1.83 GiB`, still `0×` core NVMe re-reads on Wayland!). |

---

## 4. Falsifiable Systems Benchmark (`RGP` / `RGA` / Wayland TDR / Unified Arena)

Run this 4-test falsification suite on the RX 7600 (`gfx1102`) + Ryzen 5 5600X CachyOS system (`[GUIDE §9.1–§9.4]`):

### Test 1: Unified Dual-End 2 MB Arena Growth & Zero-Fragmentation Stress Test (`8k → 264k`)
- **Method:** Allocate the single `4.40 GiB` (Wayland) / `6.25 GiB` (Headless) 2 MB-aligned `VkDeviceMemory` arena. Simulate live context growth from `8,192 → 264,192` tokens (`807` KV slab expansions) with concurrent `Q_PROMO` expert promotions and `24`-slot prefill alias flips.
- **Instrumentation:** `VK_EXT_memory_budget` polling, `/sys/kernel/debug/dri/0/amdgpu_vram_mm`, `dmesg | grep -iE 'amdgpu.*(reset|evict|fault)'`, and ERT integrity checksums on every submit boundary.
- **Pass/Fail Threshold:** **`0` `vkAllocateMemory` calls** after startup, **`0` `LOCKED_IN_PASS` / waterline corruption events**, **`+355` (Wayland) / `+354` (Headless) extra NVFP4 slots** verified resident at 8k vs. 264k, and **`<= 100 µs`** per 2 MiB slab transition.

### Test 2: Decode Split-KV (`M = 1`, `264,192` tok) GDDR6 Saturation & RGA ISA Gate (`[GUIDE §9.2–§9.3]`)
- **Method:** Compile `flash_decode_splitkv_tq3.comp`, `splitkv_reduce_ifwht128.comp`, and `flash_attn2_prefill_tq3.comp` via `rga -s vk-offline --asic gfx1102` + `RADV_DEBUG=shaders,nocache`. Benchmark `8` global visits at `8k`, `64k`, `128k`, and `264,192` tokens (sweeping `splits ∈ {8, 16, 32}`) vs. Dual `Q4_0` KV and CPU DDR4 PCIe streaming (`1.58 GiB` over `128 MiB` staging ring) under RGP SQTT (`MESA_VK_TRACE=rgp`).
- **Pass/Fail Threshold:**
  - `ScratchSize == 0` across all 3 shaders; Split-KV `VGPRs <= 64`, `LDS == 0`; FlashAttention-2 `VGPRs <= 120`, `LDS <= 32 KB` (`>= 8` waves/SIMD32).
  - TQ 3-bit Split-KV achieves **`>= 216 GB/s` (`>= 75%` of `288 GB/s`)** at 264k (**`<= 8.0 ms`** total across all 8 global visits, beating Dual `Q4_0` by **`>= 1.35×`** and CPU PCIe KV tiering by **`>= 15×`**).

### Test 3: 264k Prefill Attention Wayland TDR & Compositor Frame-Pacing Gate (`[DEAD_ENDS.md #22]`)
- **Method:** Execute one full `M_chunk = 8,192` global FlashAttention-2 pass attending over `256k` quantized prior KV pages under live KDE Plasma 6 Wayland, sweeping Q-query submit tile sizes `Q_sub ∈ {128, 256, 512, 8192}`.
- **Pass/Fail Threshold:** `Q_sub = 128–256` keeps individual CS job time **`<= 35 ms`** with **`0` `amdgpu` TDR resets**, **`0` KWin desktop freezes**, and **`>= 26–30` effective TFLOPS** on `VK_KHR_cooperative_matrix` FP32 online-softmax (within `<= 10%` of monolithic headless `Q_sub = 8192`).

### Test 4: 264k Quality & Bandwidth Gate (`TQ 3-bit` vs. `K 4-bit / V 3-bit` vs. `K Q8_0 / V Q4_0`) (`[GROUND_TRUTH.md §3 #3]`)
- **Method:** Evaluate 4-needle NIAH (`8k, 64k, 128k, 264k` at 10%/35%/65%/90% depth) + WikiText-2 + 164 HumanEval+ prompts comparing `TQ 3-bit` (w/ 128 FP16 sinks + 1,024 local FP16), `Asym TQ K 4-bit / V 3-bit`, and `Dual Q4_0` against FP16/Q8_0 reference.
- **Pass/Fail Threshold:** Lock `TQ 3-bit` (`1.58 GiB`) IF 264k NIAH **`>= 92%`** and `KL <= 0.04` (else promote `K 4-bit / V 3-bit` at `1.83 GiB`, verifying `1,645 > 1,536` core lock still holds `0×` Wayland prefill NVMe re-reads).
