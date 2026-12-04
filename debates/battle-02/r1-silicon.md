# Battle #2 — Round 1 Audit (`@silicon-redteamer`)

**Verdict:** **Path A (Tier 1 Mesa RADV Vulkan / SPIR-V with 24 KB GPU-Mirrored ERT, Pre-Recorded `vkCmdDispatchIndirect`, and 8-Block Submits) WINS end-to-end across BOTH KDE Plasma 6 Wayland Desktop AND Headless TTY (`multi-user.target`) for 8k–264k context — conditional on passing two strict `ACO` compiler ISA gates. Path C (ROCm 7.2 / HIP Graphs) FAILS the `<10%` idle-gap and 8 GB VRAM/host-pinning audits. Path B (Direct `/dev/kfd` PM4) FAILS Wayland desktop stability (`no iGPU`) and saves only `~150–250 µs/token` over optimized Path A, relegating it strictly to a Phase 3 headless-only research tier (`[GUIDE §3 Idea 1, §4 Phase 3]`).**

---

## 1. Hard Roofline / Resource Check

All bounds build strictly on `GROUND_TRUTH.md`, `DEAD_ENDS.md (#1–#17)`, and `battle-01/verdict-card.yaml` (locked Path A compute: Native NVFP4 `e2m1` Wave32 GEMV `≤64` VGPRs / 16 waves / 0 LDS / 0 scratch; `2×2` FP32-acc FP16 WMMA prefill `≤120` VGPRs w/ `M<20` bypass; native MXFP8 L20–23; standalone 128-pt FWHT TurboQuant 3-bit KV on 8 global visits; single-runtime VRAM ownership `[DEAD_ENDS #13]`; true 4.5-bpw expert = `4.273 MiB`, MXFP8 = `7.832 MiB` `[DEAD_ENDS #11]`).

### 1.1 Irreducible Fused Dispatch Count (`48` Virtual Visits, `[GROUND_TRUTH §2–§3]`, `[GUIDE §2.4, §3 Idea 2]`)
Aggressive looped-core op fusion collapses `[GUIDE §2.4]`'s ~8,100 unfused nodes (~2,500 dispatches) down to **7 dependent GPU dispatches per virtual layer visit**:
1. `Fused_CorePreNorm` (`RMSNorm + DepthMix + LoopGate + ShortConv + Clip`, register-resident, ~1–2 µs)
2. `QKV_GEMV_RoPE_KVStore` (fused Q/K/V GEMV + RoPE + KV write, including standalone 128-pt FWHT TurboQuant on the 8 global visits `[DEAD_ENDS #12]`)
3. `Attention` (local 1k ring or global 264k split-KV w/ on-the-fly FP16 rel-pos bias `[DEAD_ENDS #6]`)
4. `O_Proj_GEMV`
5. `Fused_PostAttn_Norm_Router` (Residual + RMSNorm + FP16 Top-8 Router + 24 KB GPU-ERT lookup + `vkCmdDispatchIndirect` arg generation + ReBAR WC miss packet)
6. `Batched_MoE_GateUp_SwiGLU` (**1 batched `grid.z = num_vram_hits` indirect dispatch** for all VRAM-resident experts in layer $L$)
7. `Batched_MoE_Down_Reduce` (**1 batched indirect dispatch** + weighted reduce + ReBAR cold-expert partial wait/add + FP16 rank-64 cross-pass gate)

- **Total Fused Dispatches/Token:** $48 \times 7 + 8\text{ (264k split-KV reduce)} + 3\text{ (embed/final norm/LM head)} = \mathbf{347\text{ dispatches/token}}$ (or **263** under 2-Pass Steering, `[GUIDE §8 Lever 1]`). Even unbatched per-expert MoE is `1,067` dispatches/token — all strictly below `[GROUND_TRUTH §3 #2]`'s `<1,500–2,000` ceiling.

### 1.2 Decode Timeline & `<10%` Idle-Gap Audit (`[GROUND_TRUTH §3 #2]`, `[DEAD_ENDS #11]`)
From `battle-01/verdict-card.yaml`, realistic decode token times on RX 7600 (`288 GB/s` stock) are:
- **8k 3-pass VRAM-hit (`63–71 tok/s`):** `14.1–15.9 ms/tok` $\Rightarrow$ **10% idle-gap ceiling = `1.41 ms/tok`**.
- **8k stacked Levers 1 & 3 (`95–110 tok/s`):** `9.1–10.5 ms/tok` $\Rightarrow$ **10% idle-gap ceiling = `0.91 ms/tok`**.
- **264k (`43–49 tok/s` VRAM-hit / `18–30 tok/s` w/ DDR4 misses):** `20.4–55.5 ms/tok` $\Rightarrow$ **10% idle-gap ceiling = `2.04–5.55 ms/tok`**.

Crucial hardware fact: Mesa RADV compiles pre-recorded `VkCommandBuffer`s directly into **native `gfx1102` PM4 Indirect Buffers (IBs)** executed by the exact same hardware Command Processor (CP/MEC) as `/dev/kfd` PM4!

| Runtime Stack | Host Submit / Sync Overhead (per tok) | GPU Barrier Gap (`347` barriers) | Total Idle Gap | % of 8k (`14.1 ms`) / Stacked (`9.1 ms`) | Runtime VRAM Tax (Lost `4.27 MiB` Slots) | Scorecard Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Path A (Optimized RADV Vulkan: 8-block submits + GPU-ERT + indirect)** | **`160 µs`** (`8 × 20 µs`; `20 µs` headless 1-submit) | `350–520 µs` (`1.0–1.5 µs`/bar) | **`0.51–0.68 ms`** | **3.6–4.8%** / **5.6–7.5%** | `~50–90 MiB` (`12–21` slots) | **PASS (Desktop + Headless)** |
| **Path A (Naive RADV: 48 per-layer `vkQueueSubmit`)** | **`1,200 µs`** (`48 × 25 µs`) | `350–520 µs` | **`1.55–1.72 ms`** | **11.0–12.2%** / **17.0–18.9%** | `~50–90 MiB` | **FAIL (`>10%` gap)** |
| **Path B (Direct `/dev/kfd` PM4 + `WAIT_REG_MEM`)** | **`5–48 µs`** (MMIO doorbell + `WAIT_REG_MEM`) | `300–450 µs` (same `gfx1102` CP!) | **`0.31–0.50 ms`** | **2.2–3.5%** / **3.4–5.5%** | `~16–32 MiB` (`4–7` slots) | **FAIL Wayland stability; saves only ~0.15–0.25 ms** |
| **Path C (ROCm 7.2 / `hipGraph` + `hipGraphExecUpdate`)** | **`960–1,400 µs`** (`48` launches or node updates) | `500–850 µs` (MEC AQL translation) | **`1.46–2.25 ms`** | **10.4–16.0%** / **16.0–24.7%** | **`~280–450 MiB`** (**`65–105` slots!**) | **FAIL (`>10%` gap + decode drag + `hipHostMalloc`)** |

### 1.3 Host RAM, TTM GTT Ceiling & Prefill Compiler Delta (`[GROUND_TRUTH §1]`, `[GUIDE §2.6]`)
- **Linux `amdgpu` Default TTM GTT Cap:** On a 16 GB DDR4 host, Linux TTM defaults GTT to **50% of RAM (`8.0 GiB`)**. Because Battle #1's locked architecture executes cold experts on the **5600X AVX2 CPU** (`[GUIDE §3 Idea 6]`, `[DEAD_ENDS #3]`), Path A keeps the `6.0–9.8 GiB` `O_DIRECT` + `io_uring` `MAP_HUGETLB` pool **100% in CPU user-space RAM** and maps ONLY a **`32–64 MiB` ReBAR/staging ring** into Vulkan (`VK_KHR_buffer_device_address`), never touching the `8.0 GiB` GTT wall or triggering `hipHostMalloc` failures (`[GUIDE §2.6]`).
- **Prefill Linear Compiler Penalty (Path A `ACO` vs. Path B/C LLVM AMDGPU):** `[GUIDE §2.6]` measures ROCm `+17.5% to +21.7%` faster TTFT than stock Vulkan due to `rocWMMA` vs. LDS-staged SPIR-V `coopmat`. On 264k prefill (55% FP16 FlashAttention, 45% linear GEMMs `[battle-01/verdict-card.yaml]`), even a worst-case 20% linear `ACO` penalty translates to only **~9% end-to-end 264k TTFT** (and **0%** when I/O-bound on Wayland NVMe spill), whereas Path C loses **9.5%–31.9%** on decode (`[GUIDE §2.6]`).

---

## 2. Failure Modes & Hidden Taxes

1. **Path B (`/dev/kfd` PM4) Wayland Eviction Storms & Desktop-Killing MES Resets (`[GROUND_TRUTH §1]`, `[GUIDE §2.3, §2.6]`, `[DEAD_ENDS #4, #7]`):** Under KDE Plasma 6 Wayland (5600X has **no iGPU**), `/dev/kfd` compute allocations fight DRM/KWin framebuffers through `amdkfd`'s `kfd_process_evict_queues()` mechanism—stop-the-world MES queue preemption (`2–10 ms` stalls) that dumps KFD VRAM BOs into the already-saturated 16 GB DDR4 pool (`9.8 GiB` RAM expert slots → host OOM!). Worse, `gfx1102` (`gc_11_0_4`) has **no stable public user-space PM4 ABI**: a single misconfigured `GCR_CNTL` (`GL2_INV`/`GL2_WB`) cache-flush bit silently corrupts looped-core layers 6–17 across passes 1→3, while a malformed `SET_SH_REG`/`DISPATCH_DIRECT` packet triggers a hard `amdgpu` MES reset that kills KDE Wayland. Paying that engineering and crash risk to save **`~150–250 µs/token`** (~1.0%–2.5% over 8-block pre-recorded RADV PM4 IBs) fails basic cost-benefit math.
2. **Path C (ROCm 7.2 / `hipGraph`) Dynamic MoE Impotence, Decode Tax & Hidden VRAM Bloat (`[GROUND_TRUTH §3]`, `[GUIDE §2.6, §3 Idea 6]`):** `hipGraph` statically binds pointers and grid dimensions, breaking on Inkling's 48 layers of per-token dynamic Top-8 routing + 5600X AVX2 cold-expert sync. Updating or relaunching 48 sub-graphs per token adds **`0.96–1.40 ms/tok`** host overhead plus MEC AQL translation latency (**`1.46–2.25 ms` total idle gap**, failing `<10%` on both 14.1 ms and 9.1 ms decode). Simultaneously, ROCm 7.2 burns **`~280–450 MiB`** of precious 8 GB VRAM (`65–105` lost expert slots), suffers `hipHostMalloc` allocation crashes at 6–10 GiB (`[GUIDE §2.6]`), and trails Mesa RADV by **9.5%–31.9%** on single-token decode (`[GUIDE §2.6]`).
3. **Path A (Mesa RADV Vulkan / SPIR-V) `ACO` Compiler & `coopmat` ISA Blind Spots (`[GUIDE §3 Idea 3, §5, §9.2]`, `[battle-01/verdict-card.yaml]`):** SPIR-V exposes **no `v_perm_b32` intrinsic** and **no explicit `s_clause` directive**. If Phase 0 reveals `gfx1102` `v_wmma_f32_16x16x16_f16` flushes FP16 denorm `0x0200` (`0.5`) to zero (`FTZ`), Path A cannot rely on `((nib & 7) << 9) | ((nib & 8) << 12)` (`OpExecutionMode DenormPreserve 16`) and risks `ACO` spilling a software `e2m1` LUT to LDS/scratch unless explicitly encoded as a branchless SGPR/VALU arithmetic sequence. Likewise, `VK_KHR_cooperative_matrix` (`OpCooperativeMatrixLoadKHR`) forces unpacked FP16 B-fragments through **LDS staging** (`+20–30` cycles/`K=16` tile → ~15–20% prefill drag vs. direct-VGPR AMDGCN) unless `coopmat` element-wise construction lowers register-directly without cross-lane `ds_bpermute` or VGPR spills past `120` VGPRs (`[DEAD_ENDS #1, #10]`).
4. **Path A Naive 48-Submit Trap & ReBAR Polling Watchdog Hazard (`[GROUND_TRUTH §1, §3 #2]`, `[GUIDE §2.6, §3 Idea 6]`):** Submitting 1 `VkCommandBuffer` per virtual layer (`48` `vkQueueSubmit`/tok) burns **`1.20 ms/tok`** in Linux `drm_amdgpu_cs` ioctls (blowing the `<10%` idle gap). Conversely, packing all 48 layers into 1 unbounded `VkCommandBuffer` with a naive tight spin-loop waiting on 5600X cold-expert ReBAR flags starves Wayland 60 Hz (`16.6 ms`) compositor frames at 264k decode (`25–55 ms/tok`) and risks triggering `amdgpu` TDR resets on NVMe p99 tail stalls.

---

## 3. Minimum Conditions to Survive Audit

For **Path A (Single-Runtime Mesa RADV Vulkan / SPIR-V)** to pass silicon sign-off across BOTH KDE Plasma 6 Wayland AND headless TTY (`multi-user.target`):
- **Pre-Recorded Indirect Execution & 8-Block Wayland Chunking:** Maintain a **24 KB GPU-mirrored ERT** in VRAM (updated only on slot evictions) so `Fused_PostAttn_Norm_Router` populates `vkCmdDispatchIndirect` args directly on-GPU. Partition the 48 virtual visits into **8 pre-recorded indirect command-buffer chunks** (6 visits/chunk = `~1.8 ms/chunk` $\ll 16.6\text{ ms}$ Wayland frame; **`8 × 20 µs = 160 µs/tok`** total submit overhead; optional 1-submit mode headless = `20 µs/tok`), holding total idle gap **`≤ 0.70 ms/tok` (`<5%` @ 8k, `<8%` stacked)** and **`≤ 350` dispatches/token** (`[GROUND_TRUTH §3 #2]`).
- **Spin-Free Coherent ReBAR Handoff (`VK_KHR_vulkan_memory_model`):** Inside `Batched_MoE_Down_Reduce`, when `miss_count > 0`, only **1 wave** polls the `HOST_VISIBLE | HOST_COHERENT` ReBAR completion seqno via `OpAtomicLoad` (`QueueFamily`/`Device` coherent → `global_load_b32 glc dlc`) with a bounded backoff loop (never spinning all 32 CUs), overlapping the 5600X's `~112–150 µs` AVX2 cold-expert execution behind `S_VRAM` hits with **zero extra `vkQueueSubmit` calls on hit layers**.
- **Hard `ACO` ISA & Register Gates (`[DEAD_ENDS #1, #10, #15]`, `[battle-01/verdict-card.yaml]`):**
  - Decode NVFP4 GEMV: **`NumVgprs ≤ 64`** (16 waves/SIMD32 on `gfx1102`'s 128 KB/SIMD), **`LDS == 0`**, **`ScratchSize == 0`**, confirmed `s_clause` + `global_load_b128` bursts, achieving **`≥ 216 GB/s` (`≥75%` of 288 GB/s)**.
  - Prefill `2×2` FP32-acc FP16 `coopmat` WMMA (`M ≥ 20` bypass): **`NumVgprs ≤ 120`** (≥8 waves/SIMD32), **`ScratchSize == 0`**, verified `SLC=1` (`OpLoad Nontemporal`) on weight loads (`[GUIDE §3 Idea 4]`), and **`≤ 25%` linear prefill gap** vs. `hipcc` baseline (if `ACO` LDS staging exceeds `25%` penalty, revisit Path B strictly for headless-only prefill).
- **Zero-GTT-Pressure Memory Isolation:** Keep the `6.0–9.8 GiB` `O_DIRECT` + `io_uring` `MAP_HUGETLB` cold-expert pool strictly in CPU user-space RAM; map only **`≤ 64 MiB`** of `HOST_VISIBLE` ReBAR/staging buffers into Vulkan so Desktop Wayland VRAM stays strictly **`≤ 5.8 GiB`** (`[GUIDE §2.6]`) and TTM GTT stays **`< 1%`** of the `8.0 GiB` default cap.

---

## 4. Falsifiable Phase 0 Check

Run these four exact `gfx1102` verification gates on CachyOS before committing to the full runtime (`[GUIDE §9.1–§9.3]`):

1. **Mesa RADV `ACO` Static ISA & `coopmat` Disassembly Audit (`rga` + `RADV_DEBUG=shaders`, `[GUIDE §9.2]`):**
   ```bash
   # Offline RGA audit for decode GEMV, 2x2 FP32-acc coopmat prefill, and 128-pt FWHT KV:
   rga -s vk-offline --asic gfx1102 --isa isa.txt --livereg livereg.txt --comp nvfp4_gemv.comp
   # Live Mesa RADV ACO ISA dump (verifies exact driver codegen, s_clause, SLC=1, DenormPreserve, glc/dlc):
   RADV_DEBUG=shaders,nocache ./bench_vk_battle02 --dump-isa > aco_isa.txt 2>&1
   grep -E "s_clause|global_load_b128|v_wmma_f32_16x16x16_f16|slc|glc|scratch_|VGPRs" aco_isa.txt
   ```
   **Pass/Fail Thresholds:** `VGPRs <= 64` (decode GEMV, `LDS == 0`) and `<= 120` (`2×2` `coopmat` prefill); `ScratchSize == 0`; confirmed `s_clause` + `global_load_b128` in decode, `slc` on prefill `Nontemporal` loads, `glc` on ReBAR coherent poll, and verified FP16 `0x0200` (`0.5`) denorm preservation in `v_wmma_f32_16x16x16_f16` (if FTZ occurs, swap to branchless normal-range SPIR-V unpack).

2. **Dispatch Idle-Gap & Submit Comparison: RADV 8-Block vs. RADV 48-Submit vs. `hipGraph` (`RGP` & `rocprofv3`, `[GUIDE §9.3]`):**
   ```bash
   echo profile_standard | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level
   # Vulkan RADV SQTT capture via Radeon GPU Profiler (RGP) over 347 synthetic Inkling dispatches:
   MESA_VK_TRACE=rgp MESA_VK_TRACE_TRIGGER=/tmp/rgp_trig ./bench_vk_graph --visits 48 --chunks 1,8,48
   # Head-to-head ROCm 7.2 hipGraph dynamic-pointer replay comparison:
   rocprofv3 --hip-graph-trace --att --output-format csv -- ./bench_hip_graph --visits 48 --dynamic-moe 1
   ```
   **Pass/Fail Thresholds:** RADV 8-block indirect achieves **`≤ 0.70 ms` total idle gap** (`< 7.5%` of 9.1 ms stacked decode) and beats `hipGraph` dynamic-MoE replay by **`≥ 2.0×` lower idle gap**; RADV `2×2` `coopmat` linear prefill must land within **`≤ 25%`** wall time of `hipcc` FP16 WMMA at `M = 32, 64`.

3. **Vulkan `VK_KHR_vulkan_memory_model` Coherent ReBAR Round-Trip & Wayland 60 Hz Stress Test (`[GUIDE §9.1]`):**
   ```bash
   # Measure GPU->5600X AVX2 (4.273 MiB cold expert)->GPU ReBAR coherent poll latency under live KDE Wayland:
   ./bench_vk_rebar_sync --expert-bytes 4481024 --layers 48 --iters 500 --wayland-frame-monitor
   dmesg | grep -iE "amdgpu.*(reset|timeout|fault|evict)"
   ```
   **Pass/Fail Thresholds:** Coherent single-wave ReBAR wakeup latency **`≤ 5 µs`** past 5600X `_mm_sfence()`, total 1-expert CPU fallback **`≤ 180 µs`**, **0 dropped Wayland frames (`>16.6 ms`)**, and **0 `amdgpu` resets/evictions**.

4. **`/dev/kfd` Wayland Eviction Falsification Test (Path B Disqualification Gate):**
   ```bash
   # Allocate 4.8 GiB VRAM via KFD alongside KDE Plasma 6 Wayland + 6 GiB MAP_HUGETLB RAM pool:
   ./bench_kfd_wayland_stress --vram-mb 4900 --ram-hugepage-mb 6144 --duration-s 60
   grep -iE "evict_process_queues|oom|amdgpu.*reset" <(dmesg)
   ```
   **Falsification Trigger:** Any `kfd_process_evict_queues` preemption storm (`>5 ms` stall) or KWin/system OOM confirms Path B is unsafe for daily Wayland desktop use and locks Path B strictly to headless TTY research.
