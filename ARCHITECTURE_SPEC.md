# Inkling 2 Mini on RX 7600 (`gfx1102`) — Master Architecture Specification & Phase 0 Plan

> **Provenance:** Synthesized from 7 adversarial 3-round architecture battles (`debates/battle-01/` through `debates/battle-07/`), anchored to live measured hardware telemetry in `.agents/context/EMPIRICAL_BASELINE.md`, `.agents/context/GROUND_TRUTH.md`, `.agents/context/GUIDE.md`, and 57 logged dead ends in `.agents/context/DEAD_ENDS.md`.
>
> **Target System:** AMD Radeon RX 7600 (Navi 33 / `gfx1102`, 32 CUs / 64 SIMD32s, **128 KB VGPR/SIMD**, 128 KB LDS/WGP [64 KB max/WG], 2 MB L2, 32 MB Infinity Cache, 8 GB GDDR6 @ 288 GB/s stock / ~300–307 GB/s OC, PCIe 4.0 x8 ~12.5 GB/s w/ ReBAR) + AMD Ryzen 5 5600X (6C/12T Zen 3, AVX2, **no iGPU**) + 16 GB DDR4 (~40 GB/s) + PCIe 4.0 NVMe SSD on CachyOS Linux (KDE Plasma 6 Wayland & Headless TTY `multi-user.target`).
>
> **Target Model:** Inkling 2 Mini — 26.4B total / 5.4B active, 24 physical layers (core layers 6–17 looped 3× → 48 virtual visits), `hidden_dim = 2304`, `intermediate_size = 1152`, 24 Q / 8 KV heads (3:1 GQA), `head_dim = 128`, 128 SwiGLU experts/layer (Top-8 → 3,072 physical experts), 40 local sliding-window (1,024-tok FP16 ring) + 8 global attention visits up to **264,192 tokens**, native NVFP4 (`e2m1`) L0–19 + MXFP8 L20–23 + FP16 routers & rank-64 cross-pass gates.

---

## 1. Executive Architecture Summary

| Subsystem | Locked Production Choice | Verdict Source | Rejected / Deferred Alternatives |
| :--- | :--- | :--- | :--- |
| **Weights & Compute** | **Corrected Path A:** Native NVFP4 `e2m1` (`4.273 MiB`/expert, L0–19) + native MXFP8 (`7.832 MiB`/expert, L20–23) + FP16 routers/rank-64 gates (`0.000` weight KL). Overflow-safe split `2^7 × 2^7` (`DenormPreserve 16`) or FP32 `e4m3` rescaling. | `battle-01`, `battle-02` | **Deferred (prefill-only R&D):** Rotated GPTQ-INT4 `iu4` WMMA (`Path B`). **Banned:** FP16 OPSEL acc (`#10`), literal 256-block FWHT on `down_proj` (`#9`), FP16 `e4m3 × 2^14` (`#18`). |
| **Runtime & Dispatch** | **Single-Runtime Tier 1 Mesa RADV Vulkan / ACO SPIR-V** (`#13`), **396 dispatches/token** at 3-pass (**298** at 2-pass) via pre-recorded `vkCmdDispatchIndirect` + BDA. **Wayland:** 6-layer Inkling-block submits (`6/8/10` submits, `≤100 ms` `clockARB()` watchdog). **Headless:** 1 submit/token (`≤200 ms` watchdog). | `battle-02` | **Rejected:** ROCm 7.2 / `hipGraph` (`#23`), dual-API VRAM sharing (`#13`). **Deferred (headless-only contingency):** Tier 2 direct `/dev/kfd` PM4 (`#24`). **Headless benchmark only:** Tinygrad `AM` (`#4`). |
| **3-Tier I/O & Cold Experts** | **Pure `O_RDONLY \| O_DIRECT` + `io_uring`** (`6–10 × 1 GiB` `iovec`s, `SINGLE_ISSUER \| DEFER_TASKRUN`, `SQPOLL=off`) into boot-reserved **CPU-only `MAP_HUGETLB` 2 MiB huge-pages** (`<1.6%` TTM GTT via `128 MiB` Vulkan staging ring `#19`). **5-core pinned NO-SMT Zen 3 AVX2** (Cores 1–5; Core 0 = coordinator/KWin) returning `9.2 KB` FP32 ReBAR partials (`#25`), with `vpshufb` NVFP4 + `512 B` L1 normal-FP16 LUT MXFP8 (`#28`). | `battle-03` | **Rejected:** `mmap`/`mlock`/`madvise(MADV_DONTNEED)` HotPin & Hybrid `mmap`-prefill (`#26`), 12-thread SMT (`#29`), `SQPOLL=on` (`#27`), bit-shift MXFP8 on Zen 3 (`#28`), 4.6 KB FP16 ReBAR partials (`#25`). |
| **Residency & Prefetch** | **100% homogeneous `4.273 MiB` NVFP4 VRAM** (all MXFP8 in RAM/NVMe `#30`) + `≤30%–35%` `imatrix` `PINNED_STATIC` + **Two-Mode Core Locking** (full `6.41 GiB` in `M_chunk = 8,192` prefill; `≤0.40 GiB` pass-scoped `LOCKED_IN_PASS` in decode) + 2-hit TinyLFU `≥1.25×` hysteresis (`≤4` promos/block via `34–68 MiB` submit-boundary promo ring `#21`) + Wayland EWMA-gated (`≥75%`) NVMe prefetch into `34 MiB` RAM quarantine ring (L18 & L20–23 OFF `#31`). | `battle-03` | **Rejected:** Permanent all-1,536 core RAM lock during Wayland decode (`#30`), 1-hit Pass-0 RAM→VRAM auto-promotion (`#31`), ungated Layer 18 prefetch (`#31`), async ERT swaps mid-token (`#21`). |
| **264k Attention & KV** | **Dual-Profile Bit-Planed Rescaled Lloyd-Max TurboQuant KV** (`1/(1-D_b)` in planar FP16 norms) + `16 MiB` FP16 128-sink/384-recent guard: **`K3/V3` (`1.591 GiB`)** default/prose & **`K4/V3` (`1.843 GiB`)** Coding/NIAH, with visits `6..7` on an independent 2 MiB slab chain. **100% rotated-domain `S = 64` 3:1 GQA Decode** (`≤48` VGPRs, `0` LDS, `v_dot2_f32_f16`), **`Bc = 32` 4-wave/SIMD Prefill FA-2** (`Q_sub = 128–256` Wayland TDR tiling `#37`), **`int32`/`FP32` on-the-fly bias** (`#6` amended), inside ONE **Bidirectional 2 MiB Unified VRAM Arena (`4.40 / 6.25 GiB`)** (`#38`). | `battle-04` | **Rejected:** `(b-1)+1` QJL at 3–4 bits (`#33`), `K Q8_0/V Q4_0` past 32k & `32k` compaction (`#34`), `Dual Q4_0` (`#34`), `V 2-bit` (`#34`), CPU DDR4 KV tiering (`#34`), permanent sparse KV eviction (`#34`), FP16 distance/bias casts (`#6` amended), `Br=64/Bc=64` FA-2 (`#36`). |
| **Stacking, Lookup & Tuning** | **Strict Max-2-Lossy-Levers Task Profile Matrix** (`#39`), **Two-Stage Causality-Gated Zero-VRAM Prompt-Lookup** (`M_max = 3` Wayland / `4` Headless, unified `≤68–72`-VGPR masked tiny-GEMM, `0..L-1` KV rollback `#42`), and **Safe-OD EDC-Verified Lever 5 Silicon Tuning** (`default \| 0x4000`, `-25 MHz` backoff from SHA-256 peak, `y-cruncher VT3` `#43`). | `battle-05` | **Rejected (default):** Lever 6 4.5-bpw Domain Pruning (`8.66–8.79 GiB` fails 8 GB VRAM `#44`), non-zero `vram_affinity_beta` (`#45`), blind `0xffffffff` OD (`#43`), upward `2→3` mid-session pass switch (`#41`), Wayland `4-Pass K4/V3` >192k (`#41`). **Deferred (cloud R&D):** Idea 9 Sticky-Expert LoRA. |
| **SSD Capability & Knowledge Tier** | **#1 `ACCEPT`:** Persistent 256-Tok-Chunked KV Cartridges (exact Battle #4 split-chain `0..5`/`6..7` + `160 MiB` local tail + `1.05 MiB` token IDs + `adapter_sha256` + `64 MiB` `MAP_HUGETLB` bounce `#46–#47`). **#2 `ACCEPT`:** Scoped Attn `Q/K/V/O` (`12.75 MiB` deterministic `LoRA_Down_A` + `16`-SGPR `Bz`) + lossless FP16 Router/Gate merge (`0 B` extra VRAM `#48`). **#3 `DEFER`:** Turn-Level SSD RAG (`0 ms/tok` decode stall). | `battle-06` | **Rejected:** Full-MoE `972 MiB` LoRAs (`#48`), Per-Token `DiskANN/PageANN kNN-LM` (`#49`), Train-Free `TF-Engram` logit blending (`#50`), Cold Archival FP16/MXFP8 Dense Layers (`#51`). |
| **Idle Bubbles & Flat-Cliff Speculation** | **#1 `ACCEPT`:** Path D3 (Prompt-Lookup `M_max=3` WL / `4` HL on live flat `M=1..4` AVX2 cliff, **`M_break(NVFP4)=M_break(MXFP8)=4`**, `fused_qkv_lora16_v2` **`208.3 GB/s`** live, `clockRealtimeEXT()` + `VK_AMD_device_coherent_memory` `MemType[8/10]` `#58–#59`) + **Path A2** (Deferred `P=64` TQ KV Compaction in `K_miss>=1` bubbles). | `battle-07`, `Gate 0.7` | **Empirically Falsified (`REJECT`):** **Path A1** (`prewarm_ic.comp` max `+10.4–14.0 µs << +50 µs` `#60`), Path B (`-80.9%` at `K=8` MXFP8 `#53`), Path D2 (`#54`), Path C2 (`#55`), Path E single-user / WL `4P` (`#57`), `Fused_Add_RMSNorm_QKV` (`#57`). **Deferred:** Path C1 (`p>=85%`), Path D1 (cloud MTP). |

---

## 2. Exact 8 GB VRAM + 16 GB DDR4 Memory Budgets (`[GROUND_TRUTH §1–§2]`, `[DEAD_ENDS #11, #19, #38]`)

### 2.1 True Expert & Checkpoint Footprint (4 KiB-Aligned Offline Packing)
- **NVFP4 SwiGLU Expert (L0–19, 2,560 experts):** `3 × 2304 × 1152 = 7,962,624` params @ `4.50` bpw (`e2m1` + block-16 `e4m3` scales) → **`4.273 MiB`** (`4,481,024 B`, 4 KiB-aligned).
  - **12 Looped Core Layers (L6–17, 1,536 experts):** **`6.41 GiB`** (exact core-lock floor for `M_chunk = 8,192` prefill `[GUIDE §7 Rule 4]`).
  - **8 Outer NVFP4 Layers (L0–5, L18–19, 1,024 experts):** **`4.27 GiB`**.
- **MXFP8 SwiGLU Expert (L20–23, 512 experts):** `7,962,624` params @ `8.25` bpw → **`7.832 MiB`** (`8,212,480 B`, 4 KiB-aligned) → **`3.92 GiB`** total.
- **Total Experts (3,072):** **`14.60 GiB`**.
- **VRAM-Pinned Dense / Attention / Routers / LM Head (`PINNED_STATIC`):** **`1.09 GiB`** (incl. invariant `0.62 GiB` / `0.666 GB` Q8 LM head + FP16 routers & rank-64 cross-pass gates).
- **Host-RAM Token Embedding Table:** **`0.70 GiB`** (CPU DDR4).

### 2.2 Bidirectional 2 MiB Unified VRAM Arena (`4.40 GiB` Wayland / `6.25 GiB` Headless)

| VRAM Partition (`8.00 GiB` Total) | KDE Plasma 6 Wayland | Headless TTY (`multi-user.target`) | Notes |
| :--- | :---: | :---: | :--- |
| OS / Compositor / Driver Page Tables | `2.20 GiB` | `0.35 GiB` | Safe KWin reserve (`no iGPU` `[GROUND_TRUTH §1]`) |
| `PINNED_STATIC` Dense + LM Head + Routers | `1.09 GiB` | `1.09 GiB` | Always VRAM-resident |
| 40 Local Sliding-Window FP16 Ring Buffers | `0.16 GiB` | `0.16 GiB` | Fixed 1,024-tok rings (`[GROUND_TRUTH §2]`) |
| Pre-Recorded IBs, `2 MiB` ReBAR Mailbox, Scratch | `0.15 GiB` | `0.15 GiB` | Zero dynamic `vkAllocateMemory` |
| **Fixed Overhead Subtotal** | **`3.60 GiB`** | **`1.75 GiB`** | Exact audit (`[DEAD_ENDS #38]`) |
| **Bidirectional 2 MiB Unified BDA Arena** | **`4.40 GiB`** | **`6.25 GiB`** | KV grows top-down (2 MiB slabs); NVFP4 experts grow bottom-up (`4.273 MiB` slots) |

| Operating Point (Context & KV Profile) | Global KV (`+16 MiB` FP16 Anchor) | Wayland VRAM NVFP4 Slots (Decode / Prefill) | Headless VRAM NVFP4 Slots (Decode) | Headless CPU `MAP_HUGETLB` RAM (Free DDR4) | Wayland 16 GB DDR4 Allocation (`6.00 GiB` Pool) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **8k Context (`K3/V3` or `K4/V3`)** | `0.066–0.074 GiB` | **`1,038`** (`67.6%` core!) | **`1,481`** (`96.4%` core!) | `8.42 GiB` (`5.56 GiB` free, **0% NVMe**) | `3.20` KDE + `0.70` embed + `6.00` pool + `0.52` rt = `10.42` (`5.58 GiB` free) |
| **264k `K3/V3` (Default / Prose 3-Pass)** | `1.591 GiB` | **`673`** (`633` prefill + `1,070` RAM = `1,703 > 1,536`) | **`1,116`** | `9.94 GiB` (`4.04 GiB` free, **0% NVMe**) | Same `6.00 GiB` hard cap (`4.50–4.75` NVFP4 / `1.25–1.50` MXFP8 decode) |
| **264k `K4/V3` (Coding / NIAH 3-Pass)** | `1.843 GiB` | **`613`** (`573` prefill + `1,070` RAM = `1,643 > 1,536`) | **`1,056`** | `10.19 GiB` (`3.79 GiB` free, **0% NVMe**) | Same `6.00 GiB` hard cap (**0× 3-pass core NVMe re-reads**) |
| **264k `2-Pass K3/V3` (Prose)** | `1.193 GiB` | **`768`** (`+95` slots vs. 3-Pass!) | **`1,211`** | `9.54 GiB` (`4.44 GiB` free, **0% NVMe**) | Same `6.00 GiB` hard cap |
| **264k `4-Pass` (Hard Reasoning)** | `1.989` (`K3`) / `2.304` (`K4`) | **`K3/V3` ONLY:** `577` (`537` base / **`533` w/ `16 MiB` Attn LoRA** + `1,070` RAM = **`1,603 > 1,536`** [+67 cushion]) | **`K4/V3` OK:** `946` (`942` w/ Attn LoRA) | `10.65 GiB` (`3.33 GiB` free, **0% NVMe**) | **Wayland `4-Pass K4/V3` capped `<= 192k`** (`#41`) |

> **Workspace, Staging & LoRA Accounting:** Within the Unified Arena's NVFP4 end, `68 MiB` (`16` slots) serves as the double-buffered `promo_staging` ring during decode (repurposed as an `8+8` prefill micro-wave buffer during `M_chunk = 8,192` prefill), `102.6 MiB` (`24` slots) of transient prefill workspace (including `32 MiB` active rotated FP16 K/V) aliases directly back into `+24` decode NVFP4 slots via zero-alloc BDA (`[GUIDE §3 Idea 5]`), and **`≤16 MiB` (`3–4` slots)** is reserved when an `r ≤ 16` Attention `Q/K/V/O` LoRA (`12.75 MiB`) is active (trimming Wayland `4-Pass K3/V3`'s prefill cushion from `+71` to **`+67` slots: `1,603` vs. `1,536` core lock** — still cleanly green). Vulkan maps **only** a `128 MiB` double-buffered **`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` GTT** H2D staging ring (or strict sequential 64-byte `_mm256_stream_si256` stores if writing into write-combined ReBAR memory) + `2 MiB` ReBAR mailbox (`<1.6%` of Linux's `7.77–8.0 GiB` default TTM GTT ceiling `#19`).

---

## 3. Compute Kernels & Looped-Core Dispatch Graph (`gfx1102` 128 KB VGPR/SIMD)

### 3.1 Locked Kernel Register, LDS & ISA Budget
1. **`Fused_LoopedCore_PreAttn` (48×/tok):** Merges previous layer's `Batched_DownProj` L2 partials + `9.2 KB` FP32 ReBAR CPU partials (`#25`) + FP16/FP32 `CrossPassRank64Gate` + `DepthMix` + `LoopGate` + `ShortConv` + `Clip` + `PreAttnRMSNorm` using **strict FP32 internal accumulation**. Budget: `≤48` VGPRs, `16` waves/SIMD32, `0` LDS, `0` scratch.
2. **`Fused_QKV_GEMV` (48×/tok, kept separate from RoPE/FWHT `#20`):** Native NVFP4 `e2m1` Wave32 GEMV (`s_clause` + `global_load_b128`, DPP/`v_permlane16` reduction). Unpack uses overflow-safe **split `2^7 × 2^7`** (`v_pk_mul_f16(denorm_e2m1, 128.0)` under `DenormPreserve 16`, then `× (e4m3_scale × 128.0)` where `448 × 128 = 57,344 < FP16_MAX 65,504` `#18`) OR FP32 rescale / normal-range integer unpack (locked in Phase 0). Budget: `≤64` VGPRs, `16` waves/SIMD32, `0` LDS, `0` scratch.
3. **`Fused_RoPE_KVStore_TQ` (48×/tok):** Applies RoPE; on the 8 global visits runs 128-pt randomized Wave32 FWHT (`DPP16 XOR 1,2` + `ds_swizzle_b32 XOR 4,8` + `v_permlanex16_b32 XOR 16` `#15`), folds unbiased rescaling `1 / (1 - D_b)` into planar FP16 norms, and writes bit-planed `3 × uvec4` (`K3/V3`) or `4 × uvec4` (`K4`) pages (`P = 64` tokens, `128 B` planar norms `#16, #35`). Rotates `Q` into `Q'` once (`0` inner-loop inverse FWHTs). Budget: `≤48` VGPRs, `0` LDS.
4. **Attention Kernels (Battle #4):**
   - **Decode Local (40×/tok):** 1,024-tok FP16 ring buffer with `int32` distance + `FP32` on-the-fly relative-position bias (`#6` amended).
   - **Decode Global Split-KV (8×/tok, 2 dispatches: `FlashDecode_SplitK` + `SplitK_LSE_Reduce_InvFWHT` — Gate 0.4A VERIFIED):** `S = 64–128` splits at `64k–264k` (`S = 16` at `≤16k`), 3:1 GQA shared KV loads, **token-major K (`0` `subgroupAdd`s) + pair-packed `3 × uvec4` `ds_bpermute_b32` 1-VGPR register LUT (`0 B` LDS, exact `3,072 B/page`) + uniform SMEM `s_load_b128` Q + packed `v_pk_fmac_f16`** (`#61`). Live `gfx1102` verified: **`64` VGPRs (`16` waves/SIMD32), `0` spill, `0` scratch, `0` LDS, `198.9 GB/s` (`8.50 ms`/8v @ `S=64`) and `213.4 GB/s` (`7.92 ms`/8v @ `S=128`, `84.7%` of `252 GB/s`)**. `SplitK_LSE_Reduce_InvFWHT` MUST perform **deterministic fixed-order reduction (`s = 0 .. S-1`, zero unordered atomics)** before running ONE inverse 128-pt FWHT on final `O'` so `.kvc` cartridge restores achieve `max_abs_logit_diff == 0.0`.
   - **Prefill Global FlashAttention-2 (`M_chunk = 8,192`, Gate 0.4B VERIFIED):** **Locked winner: `Br = 64 × Bc = 32` L0-Q (`13.0 KiB` LDS, `6` waves/SIMD32, `0` spill, `0` scratch)** using ACO's verified Wave32 `coopmat<float, 16, 16, Accumulator>` lane map (`row = 2*i + (lane >> 4)`, `col = lane & 15`, `max_abs_diff = 0.000031`) for **100% in-register softmax & `v_mul_f32` O-rescale (`0 B` `s_lds`, eliminating `+156.4%` `s_lds` tax `#63`)** + `uvec4` K/V loads + transposed `V` (`ds_load_b64`) + `int32`/`FP32` bias (`#6` amended). Live `gfx1102` verified: **`4.48 ms/submit` (`11.50 TFLOPS`) at `Q_sub = 256`** and **`8.65 ms/submit` (`11.92 TFLOPS`) at `Q_sub = 512`** (`kv_len = 16,384`, `3.2×–6.2×` under Wayland's `28 ms` TDR cap `#37`; `128×32` LDS-Q rejected `#62`).
5. **`Fused_PostAttn_Router_ERT` (48×/tok):** Merges attention `O_proj`, runs FP16 router Top-8 (`k ∈ [6, 8]` under opt-in `ResSkip`, incrementing `skipped_disk_count` `#32`), probes the L2-cached `24 KB` GPU-mirrored ERT, populates `vkCmdDispatchIndirect` args for VRAM hits, writes miss descriptors to the `2 MiB` ReBAR mailbox, and executes the **Prompt-Lookup On-GPU Micro-Gate** (truncating `active_M = m` on any draft `LOC_DISK_ONLY` hit + `O(1)` KV pointer rollback across Layers `0..L-1` `#42`).
6. **MoE Decode / Prompt-Lookup Unified Kernels (`Batched_Indirect_GateUpSwiGLU_TinyGEMM` & `Batched_Indirect_DownProj_TinyGEMM`, 48×2/tok):** ONE unified `16(N) × 4(M)` masked non-WMMA kernel (`4-bit` active `tok_mask[u]`) handling both `M = 1` decode and `M = 2–4` Prompt-Lookup with `+0` extra dispatches (`#42`). Budget: `≤68–72` VGPRs (`14` waves/SIMD32), `0` LDS, `0` scratch.
7. **MoE Prefill (`M_chunk = 8,192` subdivided into `B = 512` sub-batches `#14`):** `M >= 20` tokens/expert routes to **4-wave `~8.5 KB` Coop-LDS `VK_KHR_cooperative_matrix` (`2×2` FP32-acc FP16 WMMA, `≤120` VGPRs, `≥8` waves/SIMD32, `SLC=1` `Nontemporal` weights, `~28–30` TFLOPS)**; `M < 20` routes to non-WMMA tiny-GEMM (`battle-01`).

### 3.2 Exact Dispatch & Idle-Gap Budget (`[GROUND_TRUTH §3 #2]`)
- **Total Dispatches/Token:** `40 local × 8 + 8 global × 9 + 4 head/embed` = **`396` dispatches/token** (3-pass) or **`298`** (2-pass) — **3.8×–5.0× below** the `<1,500–2,000` ceiling.
- **Submit Cadence & Real Idle Gap (incl. `395 × 1.0–1.5 µs` `CS_PARTIAL_FLUSH` hardware barriers):**
  - **Headless TTY:** `1` pre-recorded indirect `vkQueueSubmit`/token (`~15–20 µs`) → **`~0.42–0.61 ms` (`2.9%–4.2%` @ 8k)**.
  - **KDE Plasma 6 Wayland:** **6-layer Inkling-block submits** (`6/8/10` submits for `2/3/4-pass`, `~1.8–6.9 ms/chunk << 16.6 ms` 60 Hz frame, `~120–160 µs` host ioctls) → **`~0.55–0.75 ms` (`3.8%–5.2%` @ 8k; `6.0%–8.2%` @ 9.1 ms stacked — PASS `<10%`)**.
- **ReBAR Sync (`#22, #58, #59`):** Allocate the tiny **`2 MiB` `M_REBAR`** sync/partial mailbox strictly in **`VK_AMD_device_coherent_memory` (`DEVICE_COHERENT_BIT_AMD | DEVICE_UNCACHED_BIT_AMD`, `MemType[10]` `0xce` / `MemType[8]` `0xc6`)** — standard `MemType[2/3/5]` stalls `672–4,653 µs` in stale L2, while `DEVICE_UNCACHED_BIT_AMD` forces L2/MALL bypass for `<2 µs` GPU wakeup (**scope `MemType[10]` exclusively to `M_REBAR` and NEVER to the `128 MiB` bulk staging ring**, which stays on `MemType[5]` `HOST_CACHED` GTT). Pace single-lane polling via **`clockRealtimeEXT()` (`GL_EXT_shader_realtime_clock`, 64-bit `100 MHz` monotonic counter — NEVER 20-bit wrapping `clockARB()` `#58`)** with `≤100 ms` Wayland / `≤200 ms` Headless watchdog.

---

## 4. 3-Tier ERT, Host I/O & 5600X Cold-Expert Engine (Battle #3)

- **Backing Store (`#26, #27`):** `O_RDONLY | O_DIRECT` on 4 KiB-aligned dual-slab weights + `io_uring` (`IORING_OP_READ_FIXED`, `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`, `SQPOLL=off`) into boot-reserved CPU-only `MAP_HUGETLB` 2 MiB huge-pages (`vm.nr_hugepages=3072` Wayland / `5020–5455` Headless), registered in **`6–11 × 1 GiB` `iovec` slices**. Fallback if boot huge-pages are unavailable: `posix_memalign(2 MiB) + MADV_HUGEPAGE + mlock() + O_DIRECT`.
- **5600X Core Affinity & ISA (`#28, #29`):**
  - **Core 0:** Coordinator (`io_uring` CQE, ReBAR mailbox, ERT updates, Vulkan submits, Core-0 `≤2 MiB` L3 Prompt-Lookup suffix matcher, KWin headroom).
  - **Cores 1–5 (5 physical cores, NO SMT):** AVX2 cold-expert compute (`vpshufb` signed-`int8` `2×e2m1` NVFP4; **`512 B` L1 normal-FP16 LUT + `vcvtph2ps` MXFP8** eliminating Zen 3 FP32 denormal traps `#28`), streaming `9.2 KB` FP32 partials via ReBAR WC (`#25`).
- **Cold-Expert Break-Even (`M_break`):**
  - `M = 1–3` (decode + Prompt-Lookup): **100% 5600X AVX2** (`140–165 µs` NVFP4 / `245–288 µs` MXFP8 — `2.7×–3.8×` faster than PCIe staging).
  - Single-pass crossover: empirical **`M_break ≈ 7–12` (NVFP4) / `11–16` (MXFP8)** (calibrated in Phase 0; up to `12–14 / 18–24` if L1d K-blocking wins).
  - `M_chunk = 8,192` prefill: evaluate `M_break` strictly on **chunk-aggregate `sum_{b=0..15} M(b,e)`** (`99.5%+` GPU via `128 MiB` staging ring, empirically gating compute-copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA `#8`).
- **Two-Mode ERT & Promotion/Prefetch Hygiene (`#21, #30, #31`):**
  - **Prefill Mode (`M_chunk = 8,192`):** Lock all `1,536` core experts (`6.41 GiB`) across Passes `0→2` → **`0×` 3-pass NVMe re-reads**.
  - **Decode Mode:** Release all-1,536 RAM lock; pin only `≤96` active core experts (`≤0.40 GiB` `LOCKED_IN_PASS`) across Passes `0→2`; arbitrate VRAM & RAM via **Value-Density** (`heat × loop_mult × T_miss / size_MiB`: `101.8` Core NVFP4 vs. `33.9` Outer NVFP4 vs. `32.6` MXFP8 `µs/MiB`) with `≤30%–35%` `imatrix` `PINNED_STATIC` core floor.
  - **Promotions:** Gate all RAM→VRAM promotions on **2-hit TinyLFU (`≥2` hits / 16 tok) + `≥1.25×` victim**, rate-limited `≤4` promos / 6-layer block, written into the `34–68 MiB` `promo_staging` ring and committed strictly at submit boundaries (`#21, #31`).
  - **Prefetch:** Wayland-only EWMA-gated (`≥75%` precision, `disk_miss > 5%`) `io_uring` prefetch strictly from `LOC_DISK_ONLY → 34 MiB` (8-slot) RAM quarantine ring; **Layer 18 & MXFP8 L20–23 hard-disabled** (`#31`).

---

## 5. Task Profile Matrix, Prompt-Lookup & Silicon Tuning (Battle #5)

### 5.1 Locked Task Profile Matrix (Strict Max-2-Lossy-Levers Rule `#39`)

| Profile | Pass Depth | Global KV | `ResSkip` (`k ∈ [6,8]`) | Quest Top-25% | Lever 5 OC & Lever 7 Lookup | Expected Decode (`8k` / `264k` Headless / `264k` Wayland) | Quality Guardrail |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Coding & 264k NIAH/RAG** | 3-Pass | `K4/V3` (`1.843 GiB`) | OFF (or Wayland disk-only `w<0.04`) | OFF | **ON** (`M≤3` WL / `M≤4` HL) | `71–77` / `46–49` / `24–34 tok/s` (`1.5×–2.0×` verbatim bursts) | `KL ≤ 0.015`, HumanEval+ `≤0.8%`, NIAH `≥95%` |
| **Hard Multi-Hop / Math** | 3-Pass (opt. 4-Pass*) | `K4/V3` (*WL `>192k`: `K3/V3`) | **OFF (`k=8` strict)** | OFF | **ON** | `71–77` (3P) / `58–63` (4P) @ 8k | `KL ≤ 0.015`, `0%` math regression |
| **Long-Form Prose** | **2-Pass** (or downward `3→2`) | `K3/V3` (`1.193 GiB`) | Wayland ON (`w<0.07` + `skipped_disk_count`) | **OFF** | OC **ON**; Lookup auto-bypassed | **`99–107` OC (`93–100` stock)** / `64–74` / `30–44 tok/s` | `KL ≤ 0.05`, `ΔPPL ≤ +0.50` |
| **`≥128k` Fast-Skim (Opt-In)** | **3-Pass** (NO 2-Pass) | `K3/V3` (`1.591 GiB`) | OFF | **ON** (`+33 MiB`, 4-bit BBox) | OC **ON** | `60–68` Headless / `28–38` Wayland @ 264k | 264k NIAH `≥92%` |

### 5.2 Physical Silicon Tuning (`Lever 5` — Zero-KL Universal Uplift `#43`)
- **Kernel Boot Flag:** Targeted OverDrive ONLY (`default | 0x4000`, e.g., `amdgpu.ppfeaturemask=0xfffd7fff` via LACT safe OD mask — **never `0xffffffff`** on Wayland), keeping a stock GRUB/systemd-boot fallback entry.
- **RX 7600 Clocks:** Sweep GDDR6 `2,250 → 2,400 MHz` (`+25 MHz` steps), lock `peak_monotonic_GBs_clock - 25 MHz` after 15–30 min `6 GiB` SHA-256 VRAM burn-in (`0` silent EDC retry drops/corruptions), core undervolt + fan curve holding `<90°C` hotspot (`+4.4%–6.7%` decode, `+8%–15%` sustained prefill).
- **5600X DDR4:** XMP `3200–3600` MT/s + `1:1 FCLK` verified via 1-hr `y-cruncher VT3` (`0` MCE/WHEA errors on non-ECC DDR4 → `+15%–25%` AVX2 cold-miss uplift).

---

## 5.5 SSD-Backed Capability & Knowledge Tier (Battle #6 — Frozen Pre-Phase-0 Spec)

### 5.5.1 Priority #1 (`ACCEPT`): Persistent 256-Token-Chunked KV Cartridges (`.kvc`)
- **Binary Layout (4 KiB `O_DIRECT` + 128 B GDDR6 Aligned):**
  1. **A/B Ping-Pong 4 KiB CRC32C Manifest Headers (Offsets `0` and `4096`):** Seals `magic/version`, `model_sha256`, **`adapter_sha256`** (`0` for base; blocks silent `Q_lora × K_base/V_base` mismatch `#47`), `kv_profile` (`K3/V3` or `K4/V3`), `pass_count`, `seq_len`, **`sliding_ring_write_head = seq_len % 1024`**, **`fwht_sign_seed_u64` + `fwht_token_offset`**, `chain_a_chunks`, `chain_b_chunks`, and CRC32C checksums.
  2. **Trailing State Snapshot (Mandatory Default `#47`):** `160 MiB` 40-visit local 1,024-tok FP16 sliding-window ring (eliminates `0.45–3.5 s` re-warm), `16 MiB` FP16 128-sink/384-recent anchors, and `1.05 MiB` `uint32` token IDs (hydrates Core-0 Prompt-Lookup suffix matcher).
  3. **Append-Only 256-Token Split-Chain Chunks (`4 × P=64` exact Battle #4 bit-planed pages):**
     - **Stream A (Global Visits `0..5`):** `1,200 KiB` (`K3/V3`) / `1,392 KiB` (`K4/V3`) per 256-tok chunk.
     - **Stream B (Global Visits `6..7`, `#41`):** `400 KiB` (`K3/V3`) / `464 KiB` (`K4/V3`) per 256-tok chunk (skipped cleanly on 2-Pass load for `-25%` I/O).
- **Pipelined Zero-`EFAULT` Restore Path (`~0.45–0.65 s` target at `~1.9–2.0 GiB`):**
  - Pipeline the `64 MiB` CPU-only `MAP_HUGETLB` bounce slice in **`4–8 MiB` sub-chunks**, overlapping **`io_uring` `IORING_OP_READ_FIXED` read `i+1`**, **5-core CPU `memcpy` `i`** into the **`128 MiB` `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` GTT** Vulkan staging ring (or strict sequential 64-byte `_mm256_stream_si256` stores if writing WC ReBAR), and **page-table-guided `≤4`-region/chunk `vkCmdCopyBuffer` scatter `i-1`** into the `4.40 / 6.25 GiB` Unified Arena (`#46, #47`).
- **TBW-Safe Persistence:** Immutable base cartridge + append-only delta flushes strictly at **`≥4,096` new tokens OR `≥60 s`** (or explicit session save) toggling the A/B 4 KiB header (`~0.25–1.0 TB/yr`, `<0.2%/yr` of 600 TBW).
- **Bit-Exact `max_abs_logit_diff == 0.0` Determinism Contract:** Requires restoring `sliding_ring_write_head = pos % 1024`, exact `(fwht_sign_seed_u64, token_offset)`, and deterministic fixed-order `s = 0 .. S-1` Split-KV reduction (`§3.1 #4`).

### 5.5.2 Priority #2 (`ACCEPT` Scoped): Hot-Swappable Multi-LoRA Skill Bank (`r ≤ 16` FP16)
- **Scope & Footprint (`14.53 MiB` total; `58–116 MiB` DDR4 warm cache for 4–8 adapters; BAN `972 MiB` full-MoE LoRAs `#48`):**
  - **Router & Rank-64 Cross-Pass Gate LoRAs (`1.78 MiB`):** Lossless load-time merge `W_base + (α/r) B_r A_r` into existing `14.2 MiB` `PINNED_STATIC` FP16 VRAM working buffers (`<0.2 ms` swap, **`0 B` extra VRAM, `+0` VGPRs, `+0` dispatches, `+0.00 ms` decode**).
  - **Attention `Q/K/V/O` LoRAs (`12.75 MiB`, `≤16 MiB` VRAM reservation = `3–4` slots → `1,603` Wayland 4-Pass floor):** Unmerged FP16 side-branch via deterministic atomic-free `LoRA_Down_A` (`48` WGs QKV / `16` WGs O, `≤48` VGPRs, `0` LDS, `+96` dispatches → `492 << 1,500`) + fused `B z` epilogue inside `Fused_QKV_GEMV` / `OProj_GEMV` (`≤64` VGPRs / 16 waves, `+0.12 ms/tok`).
- **SGPR Packing & `M = 3/4` Prompt-Lookup Uniformity Rule:**
  - At `M = 1` decode, `r = 16` FP16 `z[0..15]` packs into **`8` SGPRs (`f16x2` pairs)** for `v_dot2_f32_f16 acc, v_B_pair, s_z_pair, acc` (separate `A_q, A_k, A_v` in `Fused_QKV_GEMV` = **`24` SGPRs = `3 × 8`**, legal under RDNA 3's constant-bus rule).
  - For **`M = 3/4` Prompt-Lookup (and prefill)**, waves MUST process one token row at a time (sequential loop over the `1..4` active draft tokens with scalar loads per token) so `z` remains wave-uniform in SGPRs and never spills to VGPRs.
- **Per-Projection `is_input_rotated` Guard (Path B Compatibility):** Adapter loader tracks a per-projection `bool is_input_rotated` flag so `A' = A · H^T` load-time pre-rotation applies **only** to projections whose incoming activations are Hadamard-rotated (`Q/K/V` after rotated RMSNorm; `O` ONLY if attention outputs are rotated before `OProj_GEMV`), preventing accidental double-rotation of `O`.

### 5.5.3 Priority #3 (`DEFER` Phase 2/3): Dormant Turn-Level SSD RAG Hook (Supersedes `TF-Engram` & `DiskANN kNN-LM`)
- **Interface Hook:** Strictly between user turns on Core 0 (`≤64 MiB` DDR4, `0.00 ms/tok` decode stall, `0` decode NVMe contention), retrieve `4k–16k` text chunks from an external BM25/compact disk index and append them into the `264k` KV Cartridge for full 48-layer deep cross-attention + Prompt-Lookup (`Lever 7`) synergy. Per-token `DiskANN/PageANN kNN-LM` (`#49`), train-free `TF-Engram` (`#50`), and Cold Archival FP16/MXFP8 Dense Layers (`#51`) are permanently **`REJECT`ed**.

---

## 6. Preserved Minority Dissent & Escalation Gates

| Deferred / Dissent Branch | Source | Exact Promotion Trigger (Must Pass in Phase 0 / Cloud Eval) |
| :--- | :---: | :--- |
| **Path B Prefill-Only Rotated `iu4` WMMA** (`1.7×–2.0×` 8k–32k headless TTFT) | `battle-01` | Recycled-`C_i32` `2×4` `iu4` hits `VGPRs ≤ 120`, `Scratch == 0`, `≥48 TOPS` (`≥1.75×` Path A) at `M=32/64`, AND 3-pass eval passes `KL ≤ 0.03` / `ΔPPL ≤ +0.15` without escalating L20–23 to W8A8. |
| **Tier 2 Headless-Only `/dev/kfd` PM4 Ring** | `battle-02` | Escalate **strictly headless** ONLY IF Mesa RADV ACO fails a hard gate: `Scratch > 0`, missing `s_clause`/`slc`, decode `<216 GB/s`, RGP idle gap `>10%`, or Coop-LDS prefill `>15%–20%` slower than `hipcc`. |
| **L1d K-Blocked (`8 KB` Strip) Zen 3 AVX2** | `battle-03` | Auto-adopted if Phase 0 `M`-sweep beats register-only `M_reg ≤ 4` under 65 W stock power limits (shifting `M_break` upward to `12–14 / 18–24`). |
| **Prefill FA-2 `Br=64×32` vs. `Br=128×32`** | `battle-04` | 15-minute Phase 0 RGP A/B directly locks whichever `4`-wave/SIMD32 `Bc=32` tile delivers higher TFLOPS with `0` scratch. |
| **Idea 9 Sticky-Expert Router LoRA (Cloud R&D)** | `battle-05` | Post-engine cloud fine-tune raising overlap `ρ: 0.45 → 0.80` at `HumanEval+ drop ≤ 1.0%` (`0` engine code changes required; routers are already `PINNED_STATIC` FP16). |

---

## 7. Consolidated Phase 0 Verification Harness Plan (`[GUIDE §9.1–§9.5]`)

Run these five `<=2-hour` hardware gates in strict order **before writing full engine infrastructure**:

### Gate 0.1 — Physical Silicon Roofline & Safe-OD Burn-In (`battle-05`, `[GUIDE §9.1]`)
- **Action:** Enable targeted OD (`default | 0x4000`), run `64 KB → 256 MB` L2/IC/GDDR6 sweep (`SLC=1` check), sweep GDDR6 `2,250..2,400 MHz` + 15-min `6 GiB` SHA-256 burn-in + 1-hr `y-cruncher VT3` on 5600X DDR4 XMP/1:1 FCLK.
- **Pass:** Lock `peak - 25 MHz` (`≥+4.0%` GB/s, `0` SHA-256/WHEA/MCE/`amdgpu` errors, `<90°C` hotspot).

### Gate 0.2 — `gfx1102` ACO Static ISA, Exhaustive Numeric & Decode/Prefill Micro-Kernels (`battle-01`, `battle-02`)
- **Action:** Compile `batched_gate_up_swiglu.comp`, `fused_looped_core.comp`, `rope_tq128_fwht.comp`, `batched_tinygemm_m4.comp`, and `prefill_cooplds_wmma.comp` via `rga -s vk-offline --asic gfx1102` + `RADV_DEBUG=shaders,nocache`; run `profile_standard` DPM + RGP SQTT 396-dispatch replay vs. `hipcc`/`hipGraph` (`rocprofv3 --att`).
- **Pass:** `ScratchSize == 0` on ALL kernels; `VGPRs ≤ 48–64` (decode/core/TQ, 16 waves, `0` LDS), `≤72` (masked `M≤4` tiny-GEMM, 14 waves, `0` LDS), `≤120` (4-wave Coop-LDS `≤10 KB` LDS, `≥8` waves); confirmed `s_clause`, `global_load_b128`, `slc`, `glc`; exhaustive `16×256` `(e2m1, e4m3)` test with `0` `NaN`/`INF` & `0` FTZ loss on `0x0200` (split `2^7×2^7` or FP32); RADV decode `≥216 GB/s` (`≥245 GB/s` OC), RGP idle gap `≤0.75 ms` (`<6%` @ 8k), Coop-LDS `≥26–28 TFLOPS` (`≤15%` of `hipcc`), `≥1.10×` faster decode than `hipGraph`, exact `M_bypass` recorded (`~16–24`). *(Optional parallel check: recycled-`C_i32` `2×4` `iu4` dissent gate.)*

### Gate 0.3 — `O_DIRECT`/`io_uring`, Zen 3 AVX2 `M_break` & Routing Trace Replay (`battle-03`, `[GUIDE §9.4]`)
- **Action:** On a `14.60 GiB` 4 KiB-aligned dual-slab file under live KDE Wayland (`6 × 1 GiB` `MAP_HUGETLB` `iovec`s, `SQPOLL=off`, `DEFER_TASKRUN`), benchmark `2,000` random reads + `14.60 GiB` sweep vs. `mmap` (`perf stat`, `bpftrace`, `/proc/meminfo`). Compile `taskset -c 1-5` `vpshufb` NVFP4 + `512 B` FP16-LUT MXFP8 (`-O3 -march=znver3 -mavx2 -mfma`), sweep `M ∈ {1..20}` vs. `128 MiB` Vulkan staging ring (compute-copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA `#8`). Replay 50k-token 48-visit traces.
- **Pass:** `Cached` delta `<16 MiB`, `SwapFree == 0 KiB`, `major-faults == 0`, `≥50×` fewer `dTLB-load-misses`, `0` KWin drops (`>16.6 ms`); AVX2 `0` spills, `0` FP32 denormal traps, `M=1 ≤ 175 µs` (NVFP4) / `≤285 µs` (MXFP8) (`≤130 µs` w/ Lever 5 DDR4), H2D `≥11.0 GB/s`; `0×` 3-pass core NVMe re-reads, `≥40%` fewer Wayland NVMe misses than permanent core-lock, `0` wasted L18 evictions, `+24` slots reclaimed in `<200 µs`.

### Gate 0.4 — 264k Bit-Planed Split-KV, `Bc=32` FA-2 A/B, Wayland TDR & Dual-End Arena (`battle-04`)
- **Action:** Compile `FlashDecode_SplitK` (`S=64`, `v_dot2_f32_f16`), `SplitK_LSE_Reduce_InvFWHT`, and both `Bc=32` FA-2 tiles (`64×32` vs. `128×32`); test `q_pos = 264,191` `int32`/`FP32` bias; stress live Wayland (`4.40 GiB` arena) across `Q_sub ∈ {128, 256, 512}` at `chunk_start = 256k` and grow `8k → 264,192` (`807` 2 MiB slabs).
- **Pass:** Decode Split-KV `VGPRs ≤ 48`, `LDS == 0`, `≥216 GB/s` (`≤7.8 ms` @ 264k); winning `Bc=32` FA-2 `VGPRs ≤ 120`, `4` waves/SIMD32, `≥28–30 TFLOPS` (`≤12%` vs. FP16-KV), `0` `NaN`/`INF` (`max_abs_err < 1e-4`); `Q_sub = 128` or `256` CS job `≤28 ms` with `0` TDR/KWin freezes; `0` `vkAllocateMemory`, `+365` slots at `8k` shrinking cleanly to `673` (`K3/V3`) / `613` (`K4/V3`) at `264k`.

### Gate 0.5 — End-to-End Quality, Prompt-Lookup Causality & Stacking Matrix (`battle-04`, `battle-05`, `[GUIDE §9.5]`)
- **Action:** Run 4-needle 264k RULER/NIAH + 164 HumanEval+ + 200 MATH-500 + WikiText-2 across `K3/V3`, `K4/V3`, `K(3+1 QJL)/V3` control, Coding (`3P+K4/V3`), Prose (`2P+K3/V3+ResSkip+OC`), Fast-Skim (`3P+K3/V3+Quest25`), and Wayland `4-Pass K3/V3`; replay 64k–264k code-edit/RAG + novel-prose Prompt-Lookup traces (`M ∈ {1..4}`).
- **Pass:** Coding `KL ≤ 0.015`, HumanEval+ `≤0.8%`, NIAH `≥95%`; Prose `≥95 tok/s` @ 8k, `KL ≤ 0.05`, `ΔPPL ≤ +0.50`; Fast-Skim NIAH `≥92%` (if `K3/V3 < 90%` NIAH, promote `K4/V3` to universal default); Prompt-Lookup `M=3` hits `≥1.45×` (8k) / `≥1.70×` (264k) verbatim speedup with `0.000` KL bit-exact match (incl. `0..L-1` KV rollback on `LOC_DISK_ONLY` abort), `0` speculative NVMe reads, `≤2%` novel-prose regression.

### Gate 0.6 — SSD KV Cartridges, Scoped Multi-LoRA & Single-NVMe Contention (`battle-06`)
- **Action:** Serialize & restore a `264,192`-tok `K4/V3` `.kvc` cartridge (split Chain A `0..5` / Chain B `6..7` + `160 MiB` local 1k ring + `16 MiB` anchors + `1.05 MiB` token IDs + A/B CRC32C header w/ `adapter_sha256`) via `O_DIRECT` `io_uring` → `64 MiB` `MAP_HUGETLB` bounce (`#46`) → `128 MiB` Vulkan staging ring → `≤4`-region/chunk `vkCmdCopyBuffer` scatter. Compile `lora_down_a.comp` + `fused_qkv_lora16.comp` (`rga` + `RADV_DEBUG=shaders`). Run `bpftrace` concurrent Wayland cold-expert + 10-hop `4 KiB` DiskANN proxy check.
- **Pass:** `0` `-EFAULT`, full `.kvc` load `≤0.75 s`, `Cached`/`Dirty` delta `<16 MiB`, `0` `vkAllocateMemory`, `max_abs_logit_diff == 0.0` vs. live prefill across 100 tokens, `100k`-tok append-only flush `≤1.0 GiB` (`nvme smart-log`) w/ 100% `SIGKILL` recovery; Multi-LoRA `ScratchSize == 0`, `VGPRs ≤ 64` (`16` waves), `LDS == 0`, decode tax `≤1.5%` (`≤+0.25 ms/tok`), `0`-ULP greedy parity across 1,000 runs, swap `≤8 ms` NVMe / `≤2 ms` DDR4 (`0` KWin drops), `A'=A*H^T` `<1e-4`; DiskANN proxy confirms `≥3–6 ms` HoL stall (`REJECT` confirmed).

### Gate 0.7 — `v_dot2_f32_f16` QKV, `1B e4m3` AVX2, `RLIMIT_MEMLOCK` & Path A1 `prewarm_ic.comp` (`battle-07`, `EMPIRICAL_BASELINE.md`)
- **Live Silicon Budget Sync (`#52`):** Anchor all budgets to live `7.984 GiB` `sysfs` VRAM (`1,599` Wayland `4-Pass K3/V3` / `1,635` `3-Pass K4/V3` prefill floors w/ `16 MiB` Attn LoRA), `7.775 GiB` GTT, `15.55 GiB` usable DDR4 (`2.73 GiB` free HL `4P`), `251–255 GB/s` GDDR6 (`190–217 GB/s` target), `14.21 GB/s` PCIe H2D, `39.09 GB/s` 5-core DDR4, and `1.90–3.07 ms` DRAM-less NVMe (`27.00 ms` HoL).
- **Action:** Configure `/etc/security/limits.d/99-inkling.conf` (`memlock unlimited`) + `vm.nr_hugepages=3072/5470` and verify `io_uring_register_buffers` on `6.0 GiB`; patch `phase0/shaders/fused_qkv_lora16.comp` to `GL_EXT_shader_dot_product` (`v_dot2_f32_f16`) + `2×` K-unroll (`VK_KHR_pipeline_executable_properties` audit); update `phase0/avx2_mbreak_probe.cpp` to `1B e4m3` (`4.273 MiB`) + Path B split check; benchmark `prewarm_ic.comp` (`≤24 MiB`, `WG0-Lane0` `4 µs` `clockARB()` → `4 B` L2 `exit_flag`) across `T_bubble ∈ {25, 80, 150, 220, 1900} µs`.
- **Pass:** `fused_qkv_lora16`: `VGPRs ≤ 64`, `Spills == 0`, `Scratch == 0`, `v_dot2 > 0`, `M=1 ≥ 200 GB/s` (`≤38 µs/layer`), `M=3 ≤ 55 µs/layer`; AVX2 `1B e4m3`: `M=1..4 ≤ 185 µs` (`M_break = 4`), Path B slower than pure CPU; **Path A1 promotion to `ACCEPT`:** `VGPRs ≤ 24`, `LDS == 0`, `Scratch == 0`, preemption tail `≤5 µs`, zero `ACQUIRE_MEM` L2/IC flush, net `L+1` recovery `≥+50 µs` at `T_bubble ≥ 150–220 µs`, and no-op/loss confirmed at `25 µs` (`K_miss = 1` ban).
