# Battle #2 — Round 1 Systems, Memory & I/O Position (`@systems-io-eng`)

## Executive Verdict: Path A (Tier 1 Mesa RADV Vulkan / SPIR-V Fused Indirect Pipeline) Wins End-to-End

Building on Battle #1's locked Path A compute format (`[battle-01/verdict-card.yaml]`: Native NVFP4 `e2m1` Wave32 GEMV `<=64` VGPRs + `2×2` FP32-acc FP16 WMMA `<=120` VGPRs w/ `M < 20` bypass + native MXFP8 L20–23 + standalone 128-pt FWHT TurboQuant 3-bit KV + single-runtime VRAM ownership `[DEAD_ENDS.md #13]`), **Path A (Tier 1 Mesa RADV Vulkan / SPIR-V Fused Pipeline + `VK_KHR_buffer_device_address` + `vkCmdDispatchIndirect` + 2 MiB ReBAR WC Mailbox + `O_DIRECT`/`io_uring` `MAP_HUGETLB` pool)** wins decisively across **both** CachyOS KDE Plasma 6 Wayland desktop and headless TTY (`multi-user.target`) from 8k to 264k context.

### Core Systems Proof (Why Path A Beats Path B & Path C End-to-End)
1. **Dispatch Overhead Math Refutes Premature `/dev/kfd` PM4 Bring-Up (Path B):** Aggressive looped-core op fusion (`[GUIDE §2.4, §3 Idea 2]`) collapses ~8,100 graph nodes/token down to **`~384–1,056` dispatches/token** (well below `[GROUND_TRUTH.md §3 #2]`'s `<1,500–2,000` target). By mirroring the `24 KiB` ERT (`[GUIDE §7]`) inside a `2 MiB` ReBAR WC slab and driving VRAM-hit MoE experts via `VK_KHR_buffer_device_address` (BDA) + `vkCmdDispatchIndirect`, **VRAM-hit layers require ZERO CPU round-trips and ZERO extra `vkQueueSubmit` calls**. Headless TTY submits **1 pre-recorded command buffer/token (`~12 µs` `ioctl(DRM_IOCTL_AMDGPU_CS)`)**, and KDE Plasma 6 Wayland submits **4 quarter-pass command buffers/token (`~48 µs/token`)** to keep compositor frame pacing under `~4–12 ms`. Against a `14–22 ms` (8k–264k VRAM-hit) or `35–55 ms` (264k with DDR4 misses) token time, Path B's raw `/dev/kfd` PM4 doorbell (`~0.5 µs`) saves **`11–47 µs/token` (`0.08%–0.34%`)**—directly validating `[GUIDE §1 Core Thesis]` and `[GUIDE §3 Idea 1]`, while exposing a no-iGPU CachyOS rolling-kernel machine (`[GROUND_TRUTH.md §1]`, `[DEAD_ENDS.md #4]`) to undocumented KFD MQD/PM4 breakage and full Wayland desktop crashes on any ring/cache-flush bug (`[GUIDE §2.3]`).
2. **Dynamic Top-8 MoE + 3-Tier ERT Breaks Static `hipGraph` Replay (Path C):** Inkling's Top-8 routing is data-dependent on all 48 visits, with dynamic `vram_slot` indices and 3-tier fallbacks (`LOC_VRAM_SLOT` / `LOC_RAM_SLOT` AVX2 / `LOC_DISK_ONLY` `io_uring` `[GUIDE §7]`). Static `hipGraph` cannot branch on runtime miss counts or launch Linux `io_uring` reads without `hipLaunchHostFunc` stream stalls (`~15–50 µs × 48` = `0.7–2.4 ms/token`) or `384` `hipGraphExecKernelNodeSetParams` mutations/token. Worse, Path C inherits ROCm's **-9.5% to -31.9% slower single-token decode vs. Mesa RADV** (`[GUIDE §2.6]`), `hipHostMalloc` pinning failures (`[GUIDE §2.6]`), `--mmap-experts` page-cache bloat (`[GUIDE §7]`), `+0.30–0.45 GiB` ROCr/HIP caching-allocator VRAM tax, and zero `VK_EXT_memory_budget` desktop compositor awareness. Path C's sole published lead (`+17.5%–21.7%` TTFT via stock `rocWMMA` `[GUIDE §2.6]`) disappears once Battle #1 mandates custom `128 KB VGPR`-budgeted `2×2` FP32-acc `gfx1102` WMMA kernels (`[DEAD_ENDS.md #1, #10]`).
3. **Desktop + Headless Unified Safety (`[GROUND_TRUTH.md §1]`, `[GUIDE §2.6, §3 Idea 8]`):** Mesa RADV shares the exact same `amdgpu` DRM/TTM scheduler with KDE Plasma 6 Wayland, queries live desktop VRAM pressure via `VK_EXT_memory_budget` before sizing dual-slab (`4.273 MiB` / `7.832 MiB`) 2 MB-aligned `VkDeviceMemory` pools, recovers cleanly via `VK_ERROR_DEVICE_LOST` without kernel/session lockups, and exposes BOTH compute-shader GTT copies (`VK_EXT_external_memory_host` = `HSA_ENABLE_SDMA=0` equivalent) AND `VK_QUEUE_TRANSFER_BIT` SDMA (`[DEAD_ENDS.md #8]`) inside a single runtime (`[DEAD_ENDS.md #13]`).

### Invariant Evaluation Scorecard Projection (`[GROUND_TRUTH.md §3]`, `[GUIDE §9.5]`)
| Metric | Target | **Path A (Mesa RADV Fused + BDA/Indirect)** | Path B (`/dev/kfd` Direct PM4) | Path C (ROCm 7.2 `hipGraph`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util ($B=1$ Decode)** | `75%–85%+` (`216–245 GB/s`) | **`78%–85%`** (ACO `s_clause` + `global_load_b128`, `+9.5%–31.9%` over ROCm `[GUIDE §2.6]`) | `78%–85%` (identical GDDR6 roofline; explicit ISA `slc`) | `65%–76%` (ROCr/AQL queue jitter + worse decode `[GUIDE §2.6]`) |
| **2. Dispatch & Launch Efficiency** | `<1,500–2,000` nodes/tok, `<10%` idle | **`384–1,056` dispatches/tok**; `1–4` submits/tok (`12–48 µs`, **`<1.5%` idle gap**) | `384–1,056` dispatches/tok; `~0.5 µs` doorbell (`<0.5%` idle gap) | `~1,056–1,800` nodes/tok; `hipLaunchHostFunc`/param-update stalls (**`6%–15%` idle**) |
| **3. Quality Guardrail (PPL / KL vs. Native)** | `0.000` base KL (`[battle-01/verdict-card.yaml]`) | **`0.000` base KL** (SPV `DenormPreserve 16` or `v_perm_b32`, FP32 WMMA acc `[DEAD_ENDS.md #10]`) | `0.000` base KL (identical Path A math) | `0.000` base KL (identical Path A math) |

---

## 1. Exact 8 GB VRAM + 16 GB RAM Budget Table

All figures enforce Battle #1's locked dual-slab 4 KiB-aligned expert sizes (`4.273 MiB` NVFP4 L0–19 = `10.68 GiB`; `7.832 MiB` MXFP8 L20–23 = `3.92 GiB`; total `14.60 GiB` `[DEAD_ENDS.md #11]`, `[battle-01/verdict-card.yaml]`) and decoupled 128-pt FWHT TurboQuant 3-bit KV (`1.45 GiB` global + `0.16 GiB` local = `1.61 GiB` at 264k `[DEAD_ENDS.md #12]`, `[GUIDE §8 Lever 2]`).

### 1A. 8.00 GiB RX 7600 VRAM Budget (Path A Winner vs. Path B & Path C Runtime Overhead)

| VRAM Allocation Component | Path A (RADV) Headless 8k (Asym K8/V4) | **Path A (RADV) Headless 264k (TQ 3b)** | **Path A (RADV) Wayland Desktop 264k (TQ 3b)** | Path B (`/dev/kfd` PM4) Headless 264k | Path C (ROCm 7.2 HIP) Wayland Desktop 264k |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OS / Wayland Compositor / Driver FW & Page Tables / Runtime Cache** (`[GUIDE §2.6, §3 Idea 8]`) | 0.35 GiB | 0.35 GiB | **2.20 GiB** (`VK_EXT_memory_budget`) | 0.30 GiB | **2.55 GiB** (+0.35 GiB ROCr/HIP cache) |
| **Non-Expert `PINNED_STATIC`** (LM head Q8 `0.62` + Attn `0.28` + FP16 routers/rank-64 gates `0.19`) | 1.09 GiB | 1.09 GiB | 1.09 GiB | 1.09 GiB | 1.09 GiB |
| **Local Sliding-Window KV** (40 visits × 1,024 tok FP16 `[GROUND_TRUTH.md §2]`) | 0.16 GiB | 0.16 GiB | 0.16 GiB | 0.16 GiB | 0.16 GiB |
| **Global Attention KV** (8 visits; `[GUIDE §3 Idea 7]`, `[GUIDE §8 Lever 2]`) | 0.10 GiB | 1.45 GiB | 1.45 GiB | 1.45 GiB | 1.45 GiB |
| **Activations, Indirect CmdBufs, 2 MiB ReBAR Mailbox & Workspace** (`[GUIDE §3 Idea 4–5]`) | 0.15 GiB | 0.15 GiB | 0.15 GiB | 0.15 GiB | 0.15 GiB |
| **VGPR Scratch Spill Budget** (`[DEAD_ENDS.md #1]`, RGA/ACO hard gate) | 0.00 GiB | 0.00 GiB | 0.00 GiB | 0.00 GiB | 0.00 GiB |
| **Dual-Slab VRAM Expert Slot Pool (2 MB-Aligned `VkDeviceMemory` / KFD BOs)** | **6.15 GiB** | **4.80 GiB** | **2.95 GiB** | **4.85 GiB** (+12 slots) | **2.60 GiB** (-83 slots) |
| **Total VRAM (Hard Ceiling)** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** | **8.00 GiB** |
| **Resident NVFP4 VRAM Experts (3× Core Priority `[GUIDE §3 Idea 5]`)** | **1,473 (95.9% core)** | **1,150 (74.9% core)** | **706 (46.0% core)** | **1,162 (75.7% core)** | **623 (40.6% core)** |

> *2 MB Huge-Page Alignment Proof:* Under `amdgpu` DRM/TTM, allocating the VRAM expert pool as **two contiguous 2 MB-aligned `VkDeviceMemory` slabs** (Slab 0 for `4.273 MiB` NVFP4 experts; Slab 1 for `7.832 MiB` MXFP8 if promoted) and sub-addressing slots via `VK_KHR_buffer_device_address` forces 2 MB GPUVM huge PTEs (`[GUIDE §2.3, §3 Idea 7]`) without per-expert BO churn.

### 1B. 16.00 GiB DDR4 Host RAM Budget (`O_DIRECT` + `io_uring` `MAP_HUGETLB`, Zero Page-Cache Bloat)

| System RAM Component | **Path A (RADV) Headless 264k (Zero-NVMe)** | **Path A (RADV) Wayland Desktop 264k (6 GiB Cap)** | Path C (ROCm 7.2 `--mmap-experts`) Wayland 264k |
| :--- | :---: | :---: | :---: |
| **CachyOS Kernel + systemd + TTY / KDE Plasma 6 + Desktop Apps** | 0.80 GiB | 3.20 GiB | 3.20 GiB |
| **Token Embedding Table** (pinned DDR4, CPU single-row lookup → ReBAR) | 0.70 GiB | 0.70 GiB | 0.70 GiB |
| **Hard-Capped `MAP_HUGETLB` 2 MB Huge-Page RAM Expert Pool** (`IORING_REGISTER_BUFFERS` + `VK_EXT_external_memory_host` `[GUIDE §7]`) | **9.80 GiB** (`1,410` NVFP4 + `512` MXFP8) | **6.00 GiB** (`4.00 GiB` = `958` NVFP4 + `2.00 GiB` = `261` MXFP8) | **6.00 GiB** (`mlock` cap, but **unbounded page-cache drift** on cold reads `[GUIDE §7]`) |
| **Runtime Host Heap, SPIR-V/Pipeline Cache, 24 KB Hot ERT (`L1d`), 48 KB Disk Table, `io_uring` SQ/CQ, AVX2 Scratch** | 0.52 GiB | 0.52 GiB | **0.95 GiB** (ROCr/HSA + `hipGraph` metadata) |
| **Guaranteed Free OS Headroom (Zero Swap)** | **4.18 GiB** | **5.58 GiB** | **5.15 GiB** *(erodes toward 0 under `mmap` page cache → swap cliff)* |
| **Total Host DDR4** | **16.00 GiB** | **16.00 GiB** | **16.00 GiB** |
| **Combined VRAM + RAM Experts (of 3,072)** | **3,072 (100.0%)** | **1,925 (62.7% > 60% knee `[GUIDE §7]`)** | **1,842 (60.0%)** |
| **Combined NVFP4 Core Capacity vs. `6.41 GiB` Core Floor (`[DEAD_ENDS.md #11]`, `[GUIDE §7 Rule 4]`)** | **10.68 GiB (100% core locked)** | **6.95 GiB > 6.41 GiB (100% core locked, 0× 3-pass NVMe re-reads!)** | 6.60 GiB (vulnerable to `mlock` drift) |
| **Cold Overflow on NVMe SSD (`O_DIRECT`)** | **0.00 GiB (0 misses)** | **5.65 GiB (1,147 experts)** | **6.00 GiB (page-fault jitter)** |

---

## 2. Data-Movement & Submission Path (Looped-Core Fusion + Indirect ReBAR Sync)

### 2.1 Looped-Core Op Fusion Budget (Targeting `384–1,056` Dispatches/Token `[GROUND_TRUTH.md §3 #2]`)
Per virtual layer visit (48 visits/token `[GROUND_TRUTH.md §2]`), Path A fuses all tiny looped-core micro-ops (`[GUIDE §2.4, §3 Idea 2]`) into **8 SPIR-V compute dispatches/layer** (`8 × 48 = 384` dispatches/token; or `~1,056` if unbatched per-expert SwiGLU):
1. `fused_pre_attn_core` (1 dispatch): `RMSNorm + DepthMix + LoopGate + ShortConv + Clip` (register-resident, zero intermediate GDDR6 writes).
2. `fused_qkv_rope_tqkv` (1 dispatch): `Q/K/V GEMV + RoPE + standalone 128-pt Wave32 FWHT TurboQuant 3-bit KV store` (global layers only `[DEAD_ENDS.md #12]`, `[GUIDE §8 Lever 2]`; FP16 ring store on 40 local visits).
3. `flash_attn_onthefly` (1 dispatch): Split-K FlashDecoding / FlashAttention with **on-the-fly FP16 relative-position bias** (`[DEAD_ENDS.md #6]`, `[GUIDE §3 Idea 7]`) and on-the-fly inverse 128-pt FWHT.
4. `o_proj_resid` (1 dispatch): `O_proj` + residual add.
5. `fused_router_ert_probe` (1 dispatch): `Post-Attn RMSNorm + FP16 Router + Top-8 + on-GPU ERT lookup` (reads mirrored `24 KiB` ERT in ReBAR VRAM, writes `S_VRAM` BDA slot list + `vkCmdDispatchIndirect` workgroup counts; if `S_RAM + S_DISK > 0`, writes missing IDs + `4.6 KB` FP16 activation to the ReBAR WC mailbox and increments atomic `miss_seqno`).
6. `moe_gate_up_swiglu_indirect` (1 indirect dispatch): Single `vkCmdDispatchIndirect` (`workgroup.z ∈ [0, S_VRAM)`) executing Battle #1's `<=64`-VGPR NVFP4 `e2m1` (or MXFP8 L20–23) GEMV across all VRAM-hit experts in parallel (`s_clause` + `global_load_b128`, 0 LDS).
7. `moe_down_indirect` (1 indirect dispatch): Single `vkCmdDispatchIndirect` computing `down_proj` weighted accumulation for all `S_VRAM` hits.
8. `fused_rebar_reduce_gate` (1 dispatch): If `miss_seqno` incremented, bounded-cycle atomic spin (`watchdog_cycles`) waits for 5600X `4.6 KB` ReBAR WC partial sum, accumulates with VRAM partial, applies **FP16 rank-64 cross-pass message gate** (`[GROUND_TRUTH.md §2]`), and outputs Layer $L+1$ hidden state.

### 2.2 Vulkan Queues, Sync Points & Overlap Timeline

```text
Single Vulkan VkDevice (Mesa RADV, gfx1102 — strict single-runtime VRAM ownership [DEAD_ENDS #13]):
  Q_COMP   : Primary Compute Queue (VK_QUEUE_COMPUTE_BIT) — pre-recorded looped-core + vkCmdDispatchIndirect
  Q_PROMO  : Async Compute Queue (GTT shader copy via VK_EXT_external_memory_host = HSA_ENABLE_SDMA=0)
             OR VK_QUEUE_TRANSFER_BIT (SDMA = HSA_ENABLE_SDMA=1), locked by Phase 0 calibration [DEAD_ENDS #8]
  M_REBAR  : 2 MiB DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT slab (24 KiB ERT + 4.6 KB act/partial ring + 64B seqnos)
  Q_IO     : Linux io_uring (IORING_OP_READ_FIXED into MAP_HUGETLB DDR4 pool, O_RDONLY | O_DIRECT, SQPOLL=off [GUIDE §7])
```

#### Decode Overlap Timeline (1 Virtual Layer Visit $L$)
- **VRAM-Hit Fast Path (all 8 experts `LOC_VRAM_SLOT`, 0 misses):**
  - `T0 (0 µs)`: `fused_router_ert_probe` sees all 8 `LOC_VRAM_SLOT` in `M_REBAR`, populates indirect args, does **not** touch `miss_seqno`.
  - `T1 (~8 µs)`: `moe_gate_up_swiglu_indirect` → `moe_down_indirect` → `fused_rebar_reduce_gate` execute back-to-back inside the **same pre-recorded command buffer** with lightweight `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT` execution barriers. **Zero CPU wakeup, zero `ioctl`, `<1.5 µs` inter-kernel gap.**
- **Cold-Miss Overlap Path (`≥1` expert in `LOC_RAM_SLOT` or `LOC_DISK_ONLY`, Resident-First `LOCKED_IN_PASS` `[GUIDE §7 Rules 1–2]`):**
  - `T0 (0 µs)`: `fused_router_ert_probe` writes `4.6 KB` FP16 activation + missing expert IDs to `M_REBAR` (posted GPU→ReBAR write) and bumps `miss_seqno`. Immediately launches `S_VRAM` hits on `Q_COMP` (`~100–140 µs` overlap window).
  - `T1 (~2 µs, 5600X)`: Dedicated pinned host poll thread (sleeping via hybrid 50 µs `umwait`/pause → futex so desktop CPU stays idle between tokens) reads `miss_seqno`, checks 24 KB L1d ERT, sets `LOCKED_IN_PASS` on all 8 experts (`[GUIDE §7 Rule 1]`), and **immediately submits `IORING_OP_READ_FIXED`** on `Q_IO` for any `S_DISK` misses + next-layer lookahead (`[GUIDE §7 Rule 2, §8 Lever 4]`).
  - `T2 (~5–150 µs, 5600X parallel with GPU `S_VRAM`)`: 5600X 6C/12T AVX2 executes `S_RAM` cold experts directly in DDR4 (`~132 µs` NVFP4 `4.273 MiB` / `~242 µs` MXFP8 `7.832 MiB`, strictly beating `358–657 µs` PCIe H2D `[GUIDE §3 Idea 6]`, `[DEAD_ENDS.md #3]`). Writes `4.6 KB` FP16 partial sum to `M_REBAR` WC buffer + `_mm_sfence()` + atomic `done_seqno`.
  - `T3`: If `S_DISK > 0`, `Q_IO` CQE arrives (`~0.9–2.0 ms`, overlapped with `S_VRAM` + `S_RAM`), 5600X executes AVX2 in DDR4 and writes `4.6 KB` partial to `M_REBAR`. Async VRAM promotion of high-heat experts runs on `Q_PROMO` behind Layer $L+1$ compute, updating `ERT[id]` only on `Q_PROMO` timeline semaphore completion.
- **Submission Granularity (Desktop vs. Headless):**
  - **Headless TTY (`multi-user.target`):** **1 `vkQueueSubmit` per token** covering all 48 virtual visits (`~12 µs` kernel CS cost).
  - **KDE Plasma 6 Wayland Desktop:** **4 `vkQueueSubmit` calls per token** (12 virtual visits per submit, `~4–12 ms/submit`, total `~48 µs/token`) so `amdgpu`'s DRM scheduler preempts cleanly between submits for Wayland compositor VSync frames.

#### Long-Context Prefill Submission Path (`M_chunk = 8,192`, `B = 512` Sub-Batches `[DEAD_ENDS.md #14]`, `[GUIDE §3 Idea 4]`)
- Process 8k–264k prompts **layer-major in `M_chunk = 8,192` token chunks** (residual stream `37.7 MiB` in VRAM, subdivided into `16 × B = 512` GPU-sorted expert-major sub-batches so intermediate SwiGLU stays `≤144 KiB` in LDS/L2).
- Within each $B=512$ sub-batch, GPU token-sort partitions experts into two `vkCmdDispatchIndirect` buckets: `M ≥ 20` → `2×2` FP32-acc `VK_KHR_cooperative_matrix` (`v_wmma_f32_16x16x16_f16`, `<=120` VGPRs, `Nontemporal` `SLC=1` loads) and `M < 20` → tiny-GEMM bypass (`[battle-01/verdict-card.yaml]`, `[GUIDE §5]`).
- `Q_PROMO` double-buffers Layer $L+1$'s cold experts (`547 MiB` NVFP4 / `1,002 MiB` MXFP8) over PCIe 4.0 x8 (`45.9–84.1 ms`) while `Q_COMP` executes `8,192` tokens on Layer $L$ (`~40–47 ms` compute), locking all 12 core layers (`6.41 GiB`) inside VRAM+RAM (`6.95 GiB` desktop / `10.68 GiB` headless) across Passes 1→2→3 (`[GUIDE §7 Rule 4]`).

---

## 3. Linux / Firmware Risk Audit

| Risk / Failure Mode | Stack Impact (Path A vs. Path B vs. Path C) | Mandatory Mitigation & Fallback Behavior |
| :--- | :--- | :--- |
| **1. KDE Plasma 6 Wayland VRAM Eviction / OOM (`[GUIDE §2.6]`, `[GROUND_TRUTH.md §1]`)** | Path C (`hipMalloc`) lacks compositor backpressure and fragments 8 GB VRAM. Path B (`/dev/kfd`) bypasses DRM budget hints. | Path A polls `VK_EXT_memory_budget` before allocating dual-slab VRAM pools, reserves `≥2.20 GiB` when `$WAYLAND_DISPLAY` is set, and shrinks pool on `VK_ERROR_OUT_OF_DEVICE_MEMORY`. Provide one-command `multi-user.target` switch (`[GUIDE §3 Idea 8]`) for 64k–264k. |
| **2. GPU Shader Spin Watchdog / `amdgpu` `10s` Lockup Timeout** | Unbounded GPU ReBAR spin-wait during a stalled `io_uring` NVMe read or Wayland CPU preemption triggers `amdgpu: ring comp timeout` → hard GPU reset → **kills Wayland** (no iGPU `[GROUND_TRUTH.md §1]`). | Bound `fused_rebar_reduce_gate` spin loop via `s_memrealtime` / `shaderClockEXT` (`200 ms` hard timeout → sets `ERR_HOST_TIMEOUT` bit in `M_REBAR` and exits wave cleanly). On timeout, host retries the single layer via synchronous `vkQueueSubmit` with zero GPU reset. |
| **3. CachyOS Rolling Kernel Breakage & Undocumented KFD PM4/AQL Traps (`[GUIDE §2.3]`, `[DEAD_ENDS.md #7]`)** | Path B depends on internal KFD MQD/PM4/MES doorbell ABI that shifts across rolling `linux-cachyos` kernels; any packet error or AQL `format=0` zero-init trap hangs MEC and forces `umr` SSH triage (`[GUIDE §9.3]`). | Lock **Path A (Mesa RADV)** as primary stable ABI (versioned Khronos Vulkan spec). Use `RADV_DEBUG=hang` + `umr -lb -R gfx1102.mmGRBM_STATUS` for post-mortem diagnostics without rebooting. Escalate to Path B (`/dev/kfd` PM4) **ONLY** if Phase 0 proves a hard ACO blocker (below). |
| **4. Mesa RADV ACO Compiler Hazards (`s_clause`, `SLC=1`, `DenormPreserve 16`, VGPR Spills) (`[DEAD_ENDS.md #1, #10]`, `[battle-01/verdict-card.yaml]`)** | SPIR-V does not express raw ISA assembly; a naive GLSL/SPIR-V shader could miss `s_clause`, ignore `Nontemporal` (`SLC=1`), flush FP16 denorm `0x0200` (FTZ), or spill VGPRs past 128 KB/SIMD. | Hard CI/Phase 0 gate with `rga -s vk-offline --asic gfx1102` + `RADV_DEBUG=shaders` (`[GUIDE §9.2]`): require `ScratchSize == 0`, `VGPRs <= 64` (decode) / `<= 120` (WMMA), confirmed `s_clause` + `global_load_b128` + `slc` bits. If ACO fails `DenormPreserve 16`, lock SGPR `v_perm_b32` byte-LUT (`[battle-01/verdict-card.yaml]`). **Escalation Trigger:** Pivot to Path B (`/dev/kfd` PM4 + LLVM AMDGCN) ONLY IF ACO fails to hold `<=120` VGPRs / `>=75%` GDDR6 / `slc` after SPIR-V tuning. |
| **5. `hipHostMalloc` Failure & Linux Page-Cache Swap Thrashing (`[GUIDE §2.6, §7]`)** | Path C's `hipHostMalloc` fails on 6–8 GB pools; `--mmap-experts` leaks cold NVMe reads into kernel page cache on 16 GB DDR4. | Path A allocates host RAM pool strictly via `mmap(MAP_HUGETLB | MAP_ANONYMOUS)` (pre-reserved `vm.nr_hugepages=3072` desktop / `5020` headless), registered with `io_uring` `IORING_REGISTER_BUFFERS` + `VK_EXT_external_memory_host`, reading NVMe strictly via `O_RDONLY | O_DIRECT` (`0` page-cache bloat). |
| **6. PCIe Read Asymmetry (`HSA_ENABLE_SDMA=1` Stall) (`[GUIDE §2.7]`, `[DEAD_ENDS.md #8]`)** | Blindly using `VK_QUEUE_TRANSFER_BIT` (SDMA) for H2D expert promotion stalls on consumer PCIe 4.0 x8 without deep queues. | Benchmark `Q_PROMO` compute-shader GTT copy (`VK_EXT_external_memory_host`) vs `VK_QUEUE_TRANSFER_BIT` SDMA at boot/Phase 0 and lock the faster path (`>=11.0 GB/s`). Keep `M=1` cold misses on 5600X AVX2 + ReBAR WC (`4.6 KB`), avoiding PCIe bulk reads entirely (`[GUIDE §3 Idea 6]`). |

---

## 4. Falsifiable Systems Benchmark (`gfx1102` + 5600X + CachyOS)

Run this 4-test falsification harness on both **KDE Plasma 6 Wayland** and **`multi-user.target` headless TTY** before locking the production engine stack (`[GUIDE §9.1–§9.4]`):

### Test 1: Dispatch & Submission Latency Showdown (Path A Indirect RADV vs. Path C `hipGraph` vs. Path B PM4 Reference) (`[GROUND_TRUTH.md §3 #2]`, `[GUIDE §9.3]`)
- **Method:** Replay a synthetic 48-visit Inkling 2 Mini decode graph (`384` fused dispatches + dynamic Top-8 indirect table + simulated 10% cold-expert ReBAR handoffs) across 1,000 tokens:
  - **Arm A1 (Path A Headless):** 1 `vkQueueSubmit`/tok + `vkCmdDispatchIndirect` + `M_REBAR` mailbox.
  - **Arm A2 (Path A Wayland):** 4 `vkQueueSubmit`/tok + `vkCmdDispatchIndirect` + `M_REBAR` mailbox.
  - **Arm C (Path C ROCm 7.2):** `hipGraph` w/ `hipLaunchHostFunc` / `hipGraphExecKernelNodeSetParams` on misses.
- **Instrumentation:** `RADV_THREAD_TRACE=1` → AMD **RGP** SQTT timeline (Path A); `echo profile_standard | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level` + `rocprofv3 --hip-graph-trace --att` (Path C, `[GUIDE §9.3]`).
- **Pass/Fail Threshold:**
  - Arm A1 total host+idle timeline gap **< 3.0% (< 0.5 ms/tok)**; Arm A2 **< 5.0% (< 0.8 ms/tok)** with **zero** KWin frame drops (>16.6 ms).
  - **Falsification Trigger:** If Arm A1/A2 idle gap exceeds **10%** (`[GROUND_TRUTH.md §3 #2]`) or fails to beat Arm C by **≥ 1.09×** decode throughput (`[GUIDE §2.6]`), Path A is falsified → promote Path B (`/dev/kfd` PM4).

### Test 2: Mesa RADV ACO Static ISA & Cache-Hint Audit (`[GUIDE §9.1–§9.2]`, `[battle-01/verdict-card.yaml]`)
- **Method:** Compile Path A's SPIR-V fused kernels (`decode_nvfp4_gemv.comp`, `prefill_wmma_2x2_fp32.comp`, `fused_core_norm.comp`, `qkv_tq128_fwht.comp`) with `rga -s vk-offline --asic gfx1102 --isa isa.txt` and `RADV_DEBUG=shaders`.
- **Pass/Fail Threshold:**
  - `ScratchSize == 0` across all shaders; `VGPRs <= 64` (decode GEMV, 16 waves/SIMD) and `<= 120` (`2×2` FP32-acc `v_wmma_f32_16x16x16_f16`, `>=8` waves/SIMD); confirmed `s_clause` + `global_load_b128` bursts; confirmed `slc` bit emitted on `Nontemporal` prefill weight loads (verified empirically via `64 KB → 256 MB` IC eviction sweep `[GUIDE §9.1]`).
  - Decode GEMV sustains **≥ 75% of measured GDDR6 ceiling (`≥ 216 GB/s` stock)** on a 4.80 GiB dual-slab BDA pool.
  - **Falsification Trigger:** If ACO refuses to emit `slc`, spills VGPRs (`ScratchSize > 0`), or drops below `210 GB/s`, pivot kernel submission to Path B (`/dev/kfd` PM4 + LLVM AMDGCN).

### Test 3: Vulkan Single-Runtime H2D Copy (`VK_EXT_external_memory_host` Shader Copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA) & ReBAR Mailbox Round-Trip (`[DEAD_ENDS.md #8]`, `[GUIDE §3 Idea 6, §9.1]`)
- **Method:** Measure sustained H2D transfer of `547 MiB` (`128 × 4.273 MiB` experts) from a `6.00 GiB` `MAP_HUGETLB` pool into the VRAM slab via (i) RADV compute-shader GTT copy vs (ii) RADV `VK_QUEUE_TRANSFER_BIT` SDMA (queue depths 1 and 8), plus 10,000 round-trips of a `4.6 KB` activation GPU→`M_REBAR`→5600X AVX2→`M_REBAR`→GPU.
- **Pass/Fail Threshold:**
  - Winning H2D arm achieves **≥ 11.0 GB/s** (`<= 50 ms` per `547 MiB` layer) with zero DRM/TTM page-fault stalls (`perf stat -e dTLB-load-misses,page-faults`).
  - `4.6 KB` ReBAR WC round-trip latency (excluding AVX2 compute) **≤ 12 µs p99**; combined with 5600X AVX2 (`4.273 MiB` NVFP4) **≤ 180 µs p95** (`<= 280 µs` for `7.832 MiB` MXFP8).

### Test 4: 264k Dual-Slab `O_DIRECT` + `io_uring` Wayland Compositor Stress & Watchdog Recovery (`[GUIDE §7, §9.4]`)
- **Method:** Replay 1,000 steps of a 264k routing trace (`48 visits × top-8`) under active KDE Plasma 6 Wayland (with browser + compositor active) using `VK_EXT_memory_budget` (`2.95 GiB` VRAM dual-slab + `6.00 GiB` `MAP_HUGETLB` RAM + `5.65 GiB` NVMe `O_DIRECT`), injecting 10 synthetic `500 ms` host stalls to test the shader `200 ms` watchdog.
- **Instrumentation:**
  - `grep -E 'Cached:|SwapFree:|HugePages_Free:' /proc/meminfo`
  - `iostat -xz 1 /dev/nvme0n1` + `bpftrace` `block_rq_issue`/`block_rq_complete` tail histogram (`[GUIDE §9.4]`)
  - `dmesg -T | grep -iE 'amdgpu.*(reset|timeout|fault|evict)|oom'`
- **Pass/Fail Threshold:**
  - `Cached` delta **< 16 MiB**, `SwapFree` delta **= 0 KiB**, **0** `amdgpu` resets/OOM kills/Wayland disconnects across all 10 injected stalls (100% clean `ERR_HOST_TIMEOUT` software recovery), and **0** 3-pass core-layer NVMe re-reads (`6.95 GiB > 6.41 GiB` core lock verified).
