# Battle #2 — Round 1 Position Brief (`@kernel-architect`)

**Verdict:** **Path A (Single-Runtime Tier 1 Mesa RADV Vulkan / ACO SPIR-V Fused Pipeline + Pre-Recorded Single-Submit `vkCmdDispatchIndirect` + GPU-Mirrored 24 KB ERT)** wins end-to-end across BOTH CachyOS KDE Plasma 6 Wayland desktop and headless TTY (`multi-user.target`) for 8k–264k context on RX 7600 (`gfx1102`).

Once aggressive looped-core + batched-MoE op fusion slashes execution from ~8,100 nodes / ~2,500 dispatches (`[GUIDE §2.4]`) down to **396 GPU dispatches/token** (298 under 2-pass steering) and a single pre-recorded `VkCommandBuffer` (compiled by Mesa RADV directly into hardware PM4 Indirect Buffers!) executes all 48 layer visits via `vkCmdDispatchIndirect` + `VK_KHR_buffer_device_address` + ReBAR WC sync, the submission delta between Path A (RADV PM4 IB) and Path B (hand-rolled `/dev/kfd` PM4) shrinks to **~15–20 µs/token (<0.15% of a 14.6 ms 8k decode step)**—while Path A eliminates Path B's desktop Wayland ring-hang blast radius (`[GUIDE §2.3]`, `[DEAD_ENDS #4]`), unlocks `VK_EXT_memory_budget` compositor protection (`[GUIDE §2.6]`), avoids Path C's `hipHostMalloc` crashes and `hipGraph` dynamic-MoE rebuild collapse, AND erases ROCm's historical TTFT lead via **4-wave cooperative-LDS `VK_KHR_cooperative_matrix` FP16→FP32 WMMA (~33.1 effective TFLOPS, 96 VGPRs/wave, 10 waves/SIMD32)**.

---

## 1. Proposed Kernel / Math Path

### 1.1 Single-Runtime Execution Stack & Submission Architecture (`[DEAD_ENDS #13]`)
- **Single-Runtime VRAM Owner:** **Mesa RADV Vulkan (ACO compiler)** exclusively owns the 8 GB GDDR6 VRAM pool across both prefill and decode (`[DEAD_ENDS #13]`, `[GUIDE §2.6, §3 Idea 1]`).
  - **VRAM Expert Pool (Dual-Slab `4.273 MiB` NVFP4 + `7.832 MiB` MXFP8, `battle-01/verdict-card.yaml`):** Allocated via `vkAllocateMemory` in `DEVICE_LOCAL` memory (backed by 2 MB VRAM huge-pages in `amdgpu` TTM `[GUIDE §2.3]`), queried dynamically on Wayland via `VK_EXT_memory_budget` to protect KWin from OOM eviction (`[GUIDE §2.6]`).
  - **ReBAR Activation & Sync Ring (`256 KiB`–`2 MiB`):** Allocated in `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` ReBAR/SAM memory (`[GROUND_TRUTH §1]`, `[GUIDE §3 Idea 6]`), accessed via `VK_KHR_buffer_device_address` (`coherent` `device`-scope atomics under `VK_KHR_vulkan_memory_model`, emitting `global_load/store` with `GLC=1 SLC=1` so GPU polls never read stale L1/L2 cache lines).
  - **Hard-Capped Pinned RAM Pool (`6.0–9.8 GiB` `MAP_HUGETLB` + `O_DIRECT` `io_uring`, `[GUIDE §7]`):** Imported zero-copy via `VK_EXT_external_memory_host` (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`) for prefill layer-chunk streaming (`M_chunk = 8,192`, `[DEAD_ENDS #14]`) and VRAM promotions, with copy queue (`VK_QUEUE_COMPUTE` shader GTT copy vs. `VK_QUEUE_TRANSFER` SDMA) empirically gated per `[DEAD_ENDS #8]`. For `M = 1` cold misses, the GPU never reads RAM—the 5600X executes AVX2 directly in DDR4 and writes 4.6 KB FP16 partials via ReBAR WC (`[GUIDE §3 Idea 6]`, `[DEAD_ENDS #3]`).
- **Single-Submit Pre-Recorded `vkCmdDispatchIndirect` + GPU-Mirrored 24 KB ERT:**
  - Mirror the 24 KB hot ERT (`3,072 × 8 B`, `[GUIDE §7]`) in L2-cached VRAM (updated atomically on promotions/evictions).
  - Pre-record **ONE** reusable 48-visit decode `VkCommandBuffer` (`vkCmdDispatchIndirect` for MoE + fixed-grid dispatches for dense ops). Mesa RADV lowers this command buffer once into a **resident hardware PM4 Indirect Buffer (IB)**.
  - **Zero-CPU-Round-Trip Fast Path (All 8 `LOC_VRAM_SLOT`):** The fused GPU Router shader reads the 24 KB VRAM ERT, writes the 8 planar BDA weight pointers + `grid.y = 8` into the L2-resident indirect dispatch struct, sets `cold_count = 0`, and hardware CP rolls straight into MoE execution with **zero CPU wakeups** and **1 `vkQueueSubmit` per token (~15–25 µs total host cost)**.
  - **Overlapped Cold-Miss Path (`cold_count > 0`):** The Router writes `k_vram` pointers for GPU execution (`120–140 µs` window) and streams cold expert IDs + 4.6 KB normed FP16 activation + seqno into the ReBAR WC ring. The 5600X polling thread wakes in `~1–2 µs`, submits `io_uring` `IORING_OP_READ_FIXED` for `LOC_DISK_ONLY` misses, executes `LOC_RAM_SLOT` experts in AVX2 DDR4 (`~132–242 µs`), and writes 4.6 KB FP16 partials + ready flag via ReBAR WC (`sfence`). The next layer's `Pre-Attn Fused Core` kernel checks `cold_count`; if `> 0`, a single lane performs a bounded coherent `clockARB()`-guarded ReBAR poll (`500 ms` watchdog preventing `amdgpu` reset) before merging the ReBAR partials in registers.

### 1.2 Aggressive Looped-Core & Batched-MoE Graph Fusion (`396` Dispatches/Token)
Following `[GUIDE §2.4, §3 Idea 2]` and `battle-01/verdict-card.yaml`, each of the **48 virtual layer visits** (40 local sliding-window + 8 global attention; layers 6–17 looped 3× `[GROUND_TRUTH §2]`) collapses from ~168 unfused graph nodes (~52 dispatches) down to **8 dispatches (local) / 9 dispatches (global)**:

1. **`Fused_LoopedCore_PreAttn` (1 dispatch/visit):** Merges *previous layer's* `k_vram` MoE weighted sum (`≤36.8 KB` L2-resident) + ReBAR cold-expert partial sum + `ResidualAdd` + `CrossPassRank64Gate` (FP16, layers 6–17, with runtime `pass_steer_alpha` hook `[GUIDE §8 Lever 1]`) + `DepthMix` + `LoopGate` + `ShortConv` + `Clip` + `PreAttnRMSNorm`. Writes 4.6 KB FP16 normed activation into L2.
2. **`Fused_QKV_GEMV` (1 dispatch/visit):** Single Wave32 NVFP4 (L0–19) / MXFP8 (L20–23) GEMV computing Q (`3072`), K (`1024`), V (`1024`) simultaneously (`5120 / 16 = 320` Wave32s = 5 waves/SIMD32, reading 4.6 KB input once from L2; planar 128 B-aligned scales `[DEAD_ENDS #16]`).
3. **`Fused_RoPE_KVStore_TQ` (1 dispatch/visit):** Applies RoPE; writes 1,024-tok FP16 ring buffer on 40 local visits, OR executes standalone 7-stage register-local **128-pt Wave32 FWHT** (`4 elems/lane`, `subgroupShuffleXor` → ACO DPP16 `XOR 1,2` + `ds_swizzle_b32` `XOR 4,8` + `v_permlanex16_b32` `XOR 16`, `[DEAD_ENDS #12, #15]`) + TurboQuant 3-bit KV pack on 8 global visits.
4. **`FlashDecoding_Attn` (1 local / 2 global dispatches/visit):** On-the-fly FP16 relative-position bias (`[DEAD_ENDS #6]`); Split-KV across 32 CUs + 1 LogSumExp reduction on the 8 global visits (264k context).
5. **`OProj_GEMV` (1 dispatch/visit):** `3072 → 2304` NVFP4/MXFP8 Wave32 GEMV (split-K=4 → `576` Wave32s = 9 waves/SIMD32).
6. **`Fused_PostAttn_Router_ERT` (1 dispatch/visit):** Fuses `ResidualAdd + PreMoERMSNorm + FP16 Router (2304→128) + Softmax + Top-8 (+ mass-cutoff) + 24 KB GPU-ERT Lookup + Indirect Arg Write + ReBAR Cold-Miss Staging`.
7. **`Batched_Indirect_GateUpSwiGLU_GEMV` (1 dispatch/visit via `vkCmdDispatchIndirect`):** Replaces `8 gate + 8 up + 8 SwiGLU = 24` dispatches with **1** dispatch (`grid.x = 1152/16 = 72`, `grid.y = k_vram` → up to `576` Wave32s = 9 waves/SIMD32). Each wave reads the 4.6 KB input once from L2, computes paired `gate[n]` and `up[n]` via planar NVFP4 `e2m1` bit-shift (`OpExecutionMode DenormPreserve 16`, `((nib & 7) << 9) | ((nib & 8) << 12)` + `2^14` folded into `e4m3` scale, `s_clause` + `global_load_b128` via `uvec4` BDA), computes `silu(gate) * up` **in-register**, and writes only `k_vram × 2.3 KB = ≤18.4 KB` to L2!
8. **`Batched_Indirect_DownProj_GEMV` (1 dispatch/visit via `vkCmdDispatchIndirect`):** Replaces `8` dispatches with **1** dispatch (`grid.x = 2304/16 = 144`, `grid.y = k_vram` → up to `1,152` Wave32s = 16 waves/SIMD32 max saturation), writing `k_vram × 4.6 KB = ≤36.8 KB` into L2 for deterministic reduction inside Layer `L+1`'s `Fused_LoopedCore_PreAttn`.

### 1.3 Solving the `VK_KHR_cooperative_matrix` Prefill Bottleneck (4-Wave Coop-LDS Dequant)
- **The SPIR-V Constraint:** `VK_KHR_cooperative_matrix` (`v_wmma_f32_16x16x16_f16`, FP32 accumulators mandatory `[DEAD_ENDS #10]`) has opaque lane-to-element mapping, requiring `coopMatLoad` from LDS/memory rather than direct in-register lane stuffing.
- **Turning LDS Staging Into a Net Speed + VGPR Win:** Configure each prefill workgroup (`M ≥ 20` tok/expert, layer-chunked `M_chunk = 8,192` / `B = 512` `[DEAD_ENDS #14]`, non-temporal `Nontemporal` SPIR-V → `SLC=1` weight loads `[GUIDE §3 Idea 4]`) as **4 Wave32s arranged `2×2`** computing a **`64(M) × 64(N)`** tile (each wave owns a `2×2` FP32-accumulated FP16 WMMA sub-tile = `32×32` output):
  - All 4 waves cooperatively unpack `64(N) × 16(K)` NVFP4 nibbles + multiply by `e4m3_scale × 2^14` **before** storing normal FP16 values into **4 KB double-buffered LDS** (2 KB active).
  - **Two Breakthrough Payoffs:**
    1. **Zero WMMA FTZ Risk:** Multiplying subnormal `0x0200` (`0.5 × 2^-14`) by `e4m3_scale × 2^14` via `v_pk_mul_f16` (under `DenormPreserve 16`) promotes it to a **normal FP16 number** before `coopMatLoad`—so `v_wmma_f32_16x16x16_f16` **never sees a denormal input**, eliminating the `v_perm_b32` fallback requirement in SPIR-V!
    2. **2× Lower Unpack VALU + Higher Occupancy:** Because pairs of waves share the unpacked B-tile in LDS, each wave unpacks only **16 weights/lane** (`~24 VALU cycles` + `~16 LDS cycles` = `40` cycles serialized against `128` WMMA cycles → `128 / 168 = 76.2%` of 43.5 TFLOPS = **~33.1 effective TFLOPS**, beating single-wave `~24–28 TFLOPS` AND erasing ROCm's +17.5%–21.7% stock TTFT gap `[GUIDE §2.6]`!).
- **`M < 20` Tail-Expert Bypass (`battle-01/verdict-card.yaml`):** Register-tiled Wave32 NVFP4 tiny-GEMM (`16(N) × 4(M)`/wave, `72 VGPRs`, 14 waves/SIMD32, 0 LDS, 4× weight reuse).

---

## 2. Register, LDS, Dispatch & Bandwidth Budget (`gfx1102` — 1,024 VGPRs/SIMD32)

### 2.1 Kernel Occupancy & Resource Audit (Strict 128 KB VGPR/SIMD `[GROUND_TRUTH §1]`, `[DEAD_ENDS #1]`)

| Path A (RADV ACO) Kernel | Tile / Grid | VGPRs / Wave32 (24-step bucket) | Waves / SIMD32 | LDS / WG | Scratch | Target Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Batched_GateUpSwiGLU_GEMV`** (`M=1`) | `16(N) × 64(K)` × `k_vram` | `48` (`≤48`) | **16** (100% max) | **0 B** | **0 B** | **78%–85%** GDDR6 |
| **`Batched_DownProj_GEMV`** (`M=1`) | `16(N) × 64(K)` × `k_vram` | `44` (`≤48`) | **16** (100% max) | **0 B** | **0 B** | **78%–85%** GDDR6 |
| **`Fused_LoopedCore_PreAttn`** (`M=1`) | `2304 / 32 = 72` WGs | `44` (`≤48`) | **16** | **0 B** (DPP/reg) | **0 B** | L2-bound (~3 µs) |
| **`Fused_RoPE_KVStore_TQ`** (Global) | `head_dim=128`, 4 el/lane | `48` (`≤48`) | **16** | **0 B** (`ds_swizzle`) | **0 B** | L2-bound (~4 µs) |
| **`Prefill_CoopLDS_WMMA`** (`M ≥ 20`) | 4-wave `64×64` (`2×2`/wave, FP32 acc) | `96` (`32 C + 16 A + 16 B + 32 misc`) | **10** (960/1024) | **4 KB** (dbl-buf) | **0 B** | **~30–33 TFLOPS** |
| **`Prefill_Tail_TinyGEMM`** (`M < 20`) | `16(N) × 4(M)` / wave | `68` (`≤72`) | **14** (1008/1024) | **0 B** | **0 B** | BW/VALU balanced |

### 2.2 Exact Dispatch Count & Idle-Gap Microsecond Budget (`[GROUND_TRUTH §3]`, `[DEAD_ENDS #11]`)

- **Total GPU Dispatches/Token:** `40 local × 8 + 8 global × 9 + 4 (embed/norm/lm_head/sample)` = **`396` dispatches/token** (`298` with 2-Pass Steering `[GUIDE §8 Lever 1]`) — **3.8×–5.0× below** the `<1,500–2,000` target (`[GROUND_TRUTH §3 #2]`).
- **Bytes/Token & Compute Time (`battle-01/verdict-card.yaml`, `[DEAD_ENDS #11]`):**
  - **8k Context (VRAM-hit):** `3.38–3.44 GB/tok` @ 80–85% of 288 GB/s (`230–245 GB/s`) = **`14.0–14.9 ms/tok`** (**63–71 tok/s**).
  - **264k Context (TurboQuant 3-bit KV, `1.61 GiB`):** `4.94–5.03 GB/tok` @ `230–245 GB/s` = **`20.2–21.9 ms/tok`** VRAM-hit (**43–49 tok/s**; `30–50 ms` w/ DDR4 cold misses).

| Idle-Gap Component (396 Dispatches/Token) | Path A (RADV Pre-Recorded Indirect PM4 IB) | Path B (Direct `/dev/kfd` PM4 Ring) | Path C (ROCm 7.2 / `hipGraph` Dynamic MoE) |
| :--- | :---: | :---: | :---: |
| **Host Submit / Ring Wakeup** | **~20 µs** (1 `vkQueueSubmit`/tok) | **~2 µs** (1 MMIO doorbell) | **~550–1,400 µs** (48–96 launches/updates) |
| **GPU Hardware Barrier Floor (`395 × ~1.5 µs`)** | **~592 µs** (`CS_PARTIAL_FLUSH` + L1 inv) | **~592 µs** (identical `gfx1102` silicon) | **~650–800 µs** (AQL packet + barrier) |
| **Total Timeline Idle Gap / Token** | **`~0.61 ms`** | **`~0.59 ms`** | **`~1.20–2.20 ms`** |
| **Idle Fraction @ 8k (`14.6 ms` / 100 tok/s `10 ms`)** | **`4.2%`** (`6.1%` @ 100 tok/s) — **PASS `<10%`** | **`4.0%`** (`5.9%` @ 100 tok/s) — **PASS** | **`8.2%–15.1%`** (`12%–22%` @ 100 tok/s) — **FAIL** |
| **Idle Fraction @ 264k (`21.0 ms` VRAM-hit)** | **`2.9%`** — **PASS `<10%`** | **`2.8%`** — **PASS** | **`5.7%–10.5%`** — **BORDERLINE/FAIL** |

---

## 3. Why Competing Paths Lose Here

### 3.1 Why Path B (Direct `/dev/kfd` PM4 Ring) Loses End-to-End
1. **Vanishing 0.14% Speed Gain Once Graph Fusion & Pre-Recorded PM4 IBs Are Applied:** Because Mesa RADV compiles a pre-recorded `VkCommandBuffer` directly into a hardware PM4 Indirect Buffer and executes all 396 indirect dispatches from **one** `vkQueueSubmit`, the hardware compute-barrier floor (`~592 µs`) dominates identically in both Path A and Path B. Path B saves only **~18 µs/token** (`0.12%` at 8k, `0.09%` at 264k)—confirming `[GUIDE §1]`'s core thesis that driver bypass is marginal once graph fusion is solved.
2. **Unacceptable Wayland Desktop Hang/Eviction Blast Radius (`[GROUND_TRUTH §1]`, `[GUIDE §2.3, §2.6]`, `[DEAD_ENDS #4]`):** On a single-GPU 5600X desktop (no iGPU), hand-rolled PM4 packets over `/dev/kfd` bypass `gfx1102` Mesa errata workarounds, cache-flush sequences, and `VK_EXT_memory_budget` compositor pressure signals. Any PM4 ring fault triggers an `amdgpu` GPU reset that kills KDE Plasma 6 Wayland; `umr` (`[GUIDE §9.3]`) diagnoses hangs *after* the fact—it does not make a daily desktop resilient.
3. **Zero Kernel-Codegen Advantage for Locked Path A:** With `OpExecutionMode DenormPreserve 16` + pre-LDS `e4m3×2^14` scaling (eliminating WMMA denormal FTZ and `v_perm_b32`), `subgroupShuffleXor` (exact DPP16 + `ds_swizzle_b32` + `v_permlanex16_b32`), `Nontemporal` (`SLC=1`), and 4-wave coop-LDS `VK_KHR_cooperative_matrix` (`~33.1 TFLOPS`, `96 VGPRs`), Mesa RADV ACO matches LLVM AMDGCN ISA quality on every single Battle #1 locked Path A kernel. Path B is only justified as a separate headless-only process if Battle #1's deferred `v_wmma_i32_16x16x16_iu4` branch is ever promoted.

### 3.2 Why Path C (ROCm 7.2 / HIP Graphs) Loses on Every Axis
1. **Structural Mismatch With Dynamic 3-Tier MoE (`[GUIDE §7]`):** `hipGraph` cannot dynamically change per-layer `k_vram` grids and coordinate mid-layer 5600X AVX2/ReBAR cold-expert execution without splitting into 48–96 host launches/updates (`~1.2–2.2 ms/token`), violating `[GROUND_TRUTH §3 #2]`'s `<10%` idle-gap target—especially once Levers 1 & 3 push decode toward 95–110 tok/s (`~9–10.5 ms/tok`).
2. **Empirical Decode Deficit & Linux Host Instability (`[GUIDE §2.6]`, `[DEAD_ENDS #7]`):** ROCm 7.2 empirically trails Mesa RADV by **9.5%–31.9%** on RDNA 3 single-token decode, suffers unpredictable `hipHostMalloc` crashes at 6–8 GiB on 16 GB hosts, lacks Wayland `VK_EXT_memory_budget` integration, and rides over MEC AQL queues susceptible to firmware lockups (`[GUIDE §2.3]`).
3. **Historical TTFT Advantage Neutralized:** ROCm's `+17.5%–21.7%` prompt-ingestion lead (`[GUIDE §2.6]`) came from stock `llama.cpp` lacking `VK_KHR_cooperative_matrix` tiling; our 4-wave coop-LDS `VK_KHR_cooperative_matrix` kernel (`~33.1 TFLOPS`) closes that gap inside Path A's single Vulkan runtime.

---

## 4. Falsifiable Validation Test (`[GUIDE §9.1–§9.3]`)

Execute this **<= 2-hour Phase 0 RADV/ACO vs. HIP/PM4 verification gate** on RX 7600 (`gfx1102`) under both CachyOS headless TTY (`profile_standard` DPM) and KDE Plasma 6 Wayland:

1. **RGA v2.15 (`vk-offline --asic gfx1102`) Static ISA Audit (`[GUIDE §9.2]`):**
   - Compile `batched_gate_up_swiglu.comp`, `fused_looped_core.comp`, `rope_tq128_fwht.comp`, and `prefill_cooplds_wmma.comp` via `rga -s vk-offline --asic gfx1102 --isa isa.txt --livereg livereg.txt`.
   - **Pass Criteria:**
     - `ScratchSize == 0` across all 4 SPIR-V shaders.
     - Decode GEMV & LoopedCore: `VGPRs <= 48` (16 waves/SIMD32), `LDS == 0`, verified `s_clause` + `global_load_b128` on BDA `uvec4` loads, verified `DenormPreserve 16` bit-shift (`<= 4` VALU ops/weight), and `global_load_b32 glc slc` on ReBAR coherent poll.
     - Prefill Coop-LDS WMMA: `VGPRs <= 112` (target `<= 96`, ≥10 waves/SIMD32), `LDS <= 8 KB`, verified `v_wmma_f32_16x16x16_f16` emission, verified `SLC=1` on `Nontemporal` weight loads, and bit-exact numeric match against FP32 reference for `e2m1 = 0001` (`0.5`).
2. **RGP SQTT 396-Dispatch Timeline & Idle-Gap Benchmark (`[GUIDE §9.3]`):**
   - Record a single-submit 48-layer synthetic Inkling decode `VkCommandBuffer` (`396` indirect dispatches over a 4 GiB VRAM expert slab + ReBAR WC cold-miss ring) and capture an **AMD Radeon GPU Profiler (RGP)** SQTT trace.
   - **Pass Criteria:**
     - Measured GDDR6 throughput **`>= 216–245 GB/s`** (75%–85% of 288 GB/s stock).
     - Total non-compute idle gap across all 396 dispatches **`<= 0.90 ms/token`** (**`< 6.5%`** of 14.6 ms 8k decode step; hard fail if `> 10%`).
     - Single-submit `vkQueueSubmit` host overhead **`<= 40 µs/token`**; zero Wayland compositor stalls or `dmesg` `amdgpu` evictions over 10,000 tokens.
3. **Coop-LDS `VK_KHR_cooperative_matrix` vs. `hipcc` Prefill Parity Check (`[GUIDE §2.6, §9.3]`):**
   - Benchmark `prefill_cooplds_wmma.comp` (`M = 32, 64`, `2304 × 1152`) against an equivalent `hipcc --offload-arch=gfx1102` `2×2` FP32-acc FP16 WMMA kernel (`rocprofv3 --att`).
   - **Pass Criteria:** Path A RADV Coop-LDS achieves **`>= 28 effective TFLOPS`** and stays within **`<= 8%`** of `hipcc` wall time.
   - *Abort/Pivot Trigger to Path B (`/dev/kfd` PM4, headless-only):* Pivot ONLY IF (a) RGA/RGP exposes an unfixable ACO compiler regression (`ScratchSize > 0`, missing `s_clause`/`SLC=1`, or `>10%` decode/prefill gap vs `llvm-objdump` AMDGCN), OR (b) RADV `VK_EXT_external_memory_host` fails zero-copy `MAP_HUGETLB` import / hits `>10%` idle gap under Wayland.
