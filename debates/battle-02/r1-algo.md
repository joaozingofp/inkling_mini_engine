# Battle #2 — Round 1 Position Brief (`@algo-hacker`)

**Verdict:** **Path A (Tier 1 Mesa RADV Vulkan / SPIR-V Fused Pipeline + GPU-Indirect `vkCmdDispatchIndirect` + `VK_KHR_buffer_device_address`) wins end-to-end across BOTH CachyOS KDE Plasma 6 Wayland desktop and headless TTY (`multi-user.target`) for 8k–264k context.**

Path B (direct `/dev/kfd` PM4 rings) is classic systems over-engineering that spends weeks on fragile ring-bypass code and desktop hang hazards (`[GROUND_TRUTH §1]`, `[DEAD_ENDS #4, #7]`) to chase **`~0.17–0.22 ms/token` (`0.4%–1.5%`)** of residual dispatch overhead—an order of magnitude smaller than the **`3.6–13.9 ms/token` (`+33%`)** unlocked by clean, dynamic model-level levers (`[GUIDE §8 Levers 1, 3, 7]`). Path C (`ROCm 7.2 / hipGraph`) fails on both decode speed (`-9.5%` to `-31.9%` vs. RADV `[GUIDE §2.6]`) and dynamic-topology mismatch (`hipGraph` breaks on per-token MoE routing, variable `k ∈ [6, 8]` tail skipping, `2/3/4-pass` steering, and `M = 1 ↔ 3` prompt-lookup bursts).

---

## 1. Algorithmic Lever & Exact Compute/Memory Reduction

### 1.1 Exact Dispatch & Idle-Gap Accounting: Why Op Fusion + Indirect BDA Makes Path B's PM4 Bypass Irrelevant
Building on Battle #1's locked Path A compute format (`battle-01/verdict-card.yaml`: native NVFP4 `e2m1` Wave32 GEMV `<=64 VGPRs` + `2×2` FP32-acc FP16 WMMA `<=120 VGPRs` w/ `M < 20` bypass + native MXFP8 L20–23 + standalone 128-pt FWHT TurboQuant 3-bit KV + single-runtime VRAM ownership `[DEAD_ENDS #13]`):

- **Baseline Unfused vs. Fused Dispatch Count (`[GUIDE §2.4, §3 Idea 2]`):**
  - Unfused Inkling 2 Mini executes `~8,100` graph nodes / `~2,500` dependent GPU dispatches (`~2.5 ms/token` overhead).
  - By fusing looped-core micro-ops AND batching all `k_vram` VRAM-resident experts per layer into a single `vkCmdDispatchIndirect` kernel via `VK_KHR_buffer_device_address` (BDA) reading a **GPU-mirrored 24 KB ERT** (`[GUIDE §7]`), each virtual layer visit reduces to **9 GPU dispatches**:
    1. `Fused_PreAttn_LoopedCore` (`RMSNorm + DepthMix + FP16 Rank-64 Cross-Pass Gate + Pass-Steering + ShortConv + Clip`): **1**
    2. `QKV_GEMV` + `Fused_RoPE_KVStore` (128-pt FWHT TurboQuant 3-bit KV on 8 global visits `[DEAD_ENDS #12]`, FP16 ring on 40 local visits): **2**
    3. `FlashDecode_SplitK` (on-the-fly FP16 rel-pos bias `[DEAD_ENDS #6]`) + `SplitK_Reduce` + `O_Proj_ResAdd`: **3**
    4. `Fused_PostAttn_Norm_Router_ERT` (`RMSNorm + FP16 Top-8 Router + Mass-Gated k∈[6,8] + GPU 24 KB ERT Lookup + Indirect Dispatch Fill`): **1**
    5. `Batched_BDA_MoE_GateUp_SwiGLU` (indirect over `k_vram` experts): **1**
    6. `Batched_BDA_MoE_Down_Reduce` (indirect over `k_vram` + ReBAR CPU partial merge + Residual Add): **1**
  - **Total Dispatches / Token:**
    - **3-Pass (48 visits):** `48 × 9 + 10 (embed/norm/lm_head)` = **`442` GPU dispatches/token** (even unbatched per-expert: `1,104` dispatches—already well below `[GROUND_TRUTH §3]`'s `<1,500–2,000` ceiling).
    - **2-Pass Steered (36 visits, `[GUIDE §8 Lever 1]`):** `36 × 9 + 10` = **`334` GPU dispatches/token** (`-24.4%` dispatches).

- **Exact Latency Ceiling Comparison (`battle-01/verdict-card.yaml`, `[DEAD_ENDS #11]`):**
  - From Battle #1's corrected GDDR6 roofline (`288 GB/s` stock, `75–85%` target = `216–245 GB/s`), realistic full 3-pass decode step latency is **`14.1–15.9 ms/tok`** at 8k (`63–71 tok/s`) and **`20.4–55.5 ms/tok`** at 264k (`43–49 tok/s` VRAM-hit; `18–30 tok/s` with DDR4 misses).
  - Inside a pre-recorded indirect Mesa RADV command buffer (compiled to driver PM4 once), `442` dispatches at `~1.0 µs` hardware barrier gap (`EVENT_WRITE` / L2 sync) consume **`0.44 ms/tok`** (`2.8%–3.1%` idle gap at 8k; **`0.8%–2.1%`** at 264k—beating `[GUIDE §9.5]`'s `<10%` target by >3×).
  - Even if Path B (`/dev/kfd` raw PM4) slashed inter-dispatch gap by an optimistic 50% (`1.0 → 0.5 µs`; hardware dependency barriers cannot vanish), it saves **`0.22 ms/tok`** (`~1.4%` at 8k; **`0.4%–1.0%`** at 264k).

### 1.2 Why Dynamic Model-Level Levers Decisively Favor Path A Over Paths B & C

| Runtime / Lever | End-to-End Speed & Memory Impact (8k → 264k) | Compatibility With Dynamic Algorithmic Control Flow | Source |
| :--- | :--- | :--- | :--- |
| **Path A (Mesa RADV Vulkan + Indirect BDA)** | **+9.5%–31.9% decode over ROCm**; `442` dispatches (`0.44 ms`, `<3.1%` gap); native Wayland KWin + headless `/dev/dri/renderD128` | **Native fit:** `vkCmdDispatchIndirect` + BDA executes variable `k∈[6,8]`, 3 pre-recorded `CB_2PASS/3PASS/4PASS` buffers, `M<20` prefill bypass, and `M=1↔3` prompt-lookup with **zero graph recompilation** | `[GUIDE §2.4, §2.6, §3 Idea 1–2]`, `[DEAD_ENDS #13]` |
| **Path B (Direct `/dev/kfd` PM4)** | **+0.4%–1.5% (`~0.22 ms`)** over fused indirect RADV; zero native Wayland `VK_EXT_memory_budget` cooperation | Requires hand-maintained PM4 ring builders for every dynamic algorithmic branch; any PM4 bug hard-freezes KDE desktop on no-iGPU 5600X (`[DEAD_ENDS #4, #7]`) | `[GUIDE §2.3, §4 Phase 3]`, `[GROUND_TRUTH §1]` |
| **Path C (ROCm 7.2 / `hipGraph`)** | **-9.5% to -31.9% decode loss** vs. RADV; only `+17.5%–21.7%` prefill over *stock* Vulkan (`<10%` vs custom RADV `VK_KHR_cooperative_matrix`, shrunk by 55% 264k attention Amdahl) | **Topology-Hostile:** Per-token ERT misses, variable `k∈[6,8]`, `2/3/4-pass` switching, and `M=1↔3` prompt lookup trigger `hipGraphExecUpdate` topology faults (`hipGraphInstantiate` ms-scale stalls); `hipHostMalloc` fails on 16 GB Linux | `[GUIDE §2.6]`, `[DEAD_ENDS #13]` |
| **+ Lever 1: 2-Pass Vector Steering (on Path A)** | **+33% decode & prefill** (`3.6–13.9 ms/tok` saved); **`-25%` global KV (`-360 MiB` on TQ 3-bit → `1.10 GiB`, `+85` VRAM experts)**; `442 → 334` dispatches | Single push-constant `pass_steer_alpha ∈ {-1, 0, +1}` selecting `CB_2PASS / CB_3PASS / CB_4PASS` per prompt | `[GUIDE §8 Lever 1]` |
| **+ Lever 3: Mass-Gated Tail-Skip (`k ∈ [6, 8]`)** | **+20%–35% decode** (`-25%` expert reads; superlinear by dropping cold DDR4/NVMe tail misses, raising hit rate `95% → 98%+`) | GPU router writes `active_k_vram` directly into `VkDispatchIndirectCommand` — **0 CPU sync** | `[GUIDE §8 Lever 3]` |
| **+ Lever 4: Loop-Stability Prefetch (L9–12)** | Hides `0.9–1.1 ms` NVMe / `112–140 µs` DDR4 cold misses across Passes 1→2 (~90% routing stability) | Triggers async `io_uring` (`O_DIRECT`) prefetches from Pass-0 ReBAR telemetry; suppressed on high-churn L18 | `[GUIDE §8 Lever 4]`, `[GUIDE §7]` |
| **+ Lever 7: ERT-Gated Prompt Lookup** | **1.3×–2.0× bursts** on code edits/JSON/RAG, 0 VRAM | Strictly gated on 100% `LOC_VRAM_SLOT` (`[DEAD_ENDS #5]`); toggles `M = 1 ↔ 3` indirect dispatch dynamically | `[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]` |

### 1.3 Invariant Evaluation Scorecard (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
| Metric | Path A (RADV Vulkan + Indirect BDA + Levers 1/3/4/7) | Path B (Direct `/dev/kfd` PM4) | Path C (ROCm 7.2 / `hipGraph`) |
| :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util (Decode)** | **78%–85%+** (`225–245 GB/s`, ACO `<=48–64` VGPRs / 16 waves, `0` LDS); reaches **`95–110+ tok/s`** via Levers 1 & 3 (`[DEAD_ENDS #11]`) | **78%–85%+** (identical `288 GB/s` bus ceiling; `0%` bandwidth win over Path A) | **60%–75%** (`-9.5%` to `-31.9%` decode deficit `[GUIDE §2.6]`) |
| **2. Dispatch & Launch Efficiency** | **`334–442` dispatches/tok** (`~0.33–0.44 ms`, **`<3.1%` idle gap** at 8k, `<2.1%` at 264k) | **`334–442` dispatches/tok** (`~0.22 ms`, `<1.6%` gap — marginal `~1%` net delta) | **`442–1,104` dispatches/tok**; **`>10%–25%` idle spikes** on `hipGraph` topology rebuilds |
| **3. Quality Guardrail (PPL / KL vs. Native)** | **0.000 base KL** (`battle-01/verdict-card.yaml`); per-prompt dynamic quality gating (`2/3/4-pass`, `p_cum`) w/ zero graph rebuild | **0.000 base KL** (identical math, higher silent-corruption risk from manual PM4 memory barriers `[DEAD_ENDS #7]`) | **0.000 base KL**, but rigid static graph discourages per-token entropy-gated quality safeguards |

---

## 2. Compounding Quality Risk Assessment

Runtime stack choice and aggressive looped-core op fusion are **NOT quality-neutral**. Three silent numerical failure modes emerge when fusing Inkling 2 Mini's 3× looped core under Navi 33's 128 KB VGPR limit (`[GROUND_TRUTH §1–§2]`, `[DEAD_ENDS #1, #10]`):

1. **SPIR-V / ACO Denorm Flush-To-Zero (`FTZ`) Collapse on `e2m1` Bit-Shift (`battle-01/verdict-card.yaml`):**
   - Path A's fast `e2m1` bit-shift unpack (`((nib & 7) << 9) | ((nib & 8) << 12)`) relies on IEEE FP16 subnormal `0x0200 = 0.5 × 2^-14`. If Mesa RADV SPIR-V omits `SPV_KHR_float_controls` (`ExecutionModeDenormPreserve 16`) or ACO/WMMA hardware flushes FP16 denorms to zero, every `±0.5` weight silently zeroes out—causing **total perplexity collapse (`PPL > 100`)** on all 20 NVFP4 layers.
   - *Guardrail:* Gate bit-shift behind a mandatory Phase 0 bit-exact unit test; if FP16 denorms are flushed anywhere in the RADV pipeline, immediately lock the SGPR `v_perm_b32` byte-LUT (`~3.2–3.5 VALU/wt`, 0 denorm dependency, `battle-01/verdict-card.yaml`).
2. **Fused Looped-Core FP16 Intermediate Drift Across 3× Recursive Passes (`[GROUND_TRUTH §2]`, `[GUIDE §3 Idea 2]`):**
   - Aggressively fusing `RMSNorm + DepthMix + LoopGate (rank-64 cross-pass gate) + ShortConv + Clip` while shrinking registers to fit `<=64–112` VGPRs risks demoting intermediate sums to FP16 or enabling SPIR-V `NoContraction`-off `FastMath`.
   - *Compounding Failure Mode:* FP16 variance rounding in `RMSNorm` + FP16 accumulation in the rank-64 cross-pass gate compounds across Pass 0 → Pass 1 → Pass 2, rotating hidden states off the calibrated **Pass-Counter Steering vector (`[GUIDE §8 Lever 1]`)** and flipping low-margin Top-8 router ranks (`128 experts`). When stacked with **TurboQuant 3-bit KV (`[GUIDE §8 Lever 2]`)** and **Tail-Expert Skipping (`[GUIDE §8 Lever 3]`)**, this triggers silent **syntax errors in long-context coding** and **needle recall drops at 128k–264k**.
   - *Guardrail:* Mandate **FP32 register accumulation** inside the fused looped-core shader for `RMSNorm`, `DepthMix`, `LoopGate` rank-64 projection, `Pass-Steering` subtraction, and `Top-8` router softmax—plus **FP32 WMMA accumulation (`[DEAD_ENDS #10]`)** on prefill.
3. **Heterogeneous GPU/CPU Partial Reduction Drift (`S_VRAM + S_RAM/S_DISK`, `[GUIDE §3 Idea 6]`):**
   - Merging GPU NVFP4 GEMV partials with 5600X AVX2 cold-expert partials over ReBAR (`4.6 KB` FP16) introduces double rounding if CPU partials are downcast to FP16 *before* router weighting and final residual summation.
   - *Guardrail:* Either pre-scale by router weight in FP32 on the 5600X before FP16 packing, or stream `9.2 KB` FP32 partials over ReBAR WC (`<1 µs` on PCIe 4.0 x8) and accumulate all 8 experts in fixed slot order in FP32.
4. **Compounding Stack Budget Policy (Why Dynamic Path A Protects Quality):**
   - Never simultaneously stack `2-Pass Steering` + `TurboQuant 3-bit KV` + aggressive `k = 6` on hard coding or multi-hop math prompts. Because Path A switches `CB_2PASS / CB_3PASS / CB_4PASS` and `p_cum` router thresholds per request with zero rebuild penalty, enforce two quality profiles:
     - **High-Fidelity Coding/Reasoning (`8k–264k`):** Full 3-pass (or 4-pass boost), `p_cum >= 0.95` (`k ∈ [7, 8]`), `K Q8_0 / V Q4_0` ($\le 64\text{k}$) → `TurboQuant 3-bit KV` ($> 64\text{k}$, keeping 128 sink tokens + 1,024 local window FP16).
     - **High-Throughput Prose / Summarization (`8k–264k`):** 2-Pass Steering (`+33%`), `p_cum >= 0.92` (`k ∈ [6, 8]`), `TurboQuant 3-bit KV` (`1.10 GiB` global KV at 264k).

---

## 3. Co-Design Hooks (Vulkan RADV Pipeline, Fused Shaders & ERT Contracts)

To capture full algorithmic gains on Path A while addressing the two genuine low-level risks of Vulkan SPIR-V (honest concessions to Path B/C: **non-temporal `SLC=1` codegen** and **mid-layer CPU/GPU ReBAR sync**):

1. **GPU-Mirrored 24 KB ERT + Zero-CPU-Sync Indirect MoE Dispatch (`[GUIDE §7]`, `[GUIDE §8 Lever 3]`):**
   - Mirror the 24 KB ERT (`3,072 × 8 B`) into a host-coherent ReBAR/VRAM buffer readable directly by `Fused_PostAttn_Norm_Router_ERT`.
   - The router shader executes FP32 Top-8 softmax + cumulative-mass cutoff (`p_cum >= thresh`, `k ∈ [6, 8]`), checks `LOC_VRAM_SLOT` in the 24 KB ERT, writes `k_vram` expert BDA base pointers into a tiny ring buffer, and writes `VkDispatchIndirectCommand` (`workgroup_count_x`) directly for `Batched_BDA_MoE_GateUp_SwiGLU` and `Batched_BDA_MoE_Down_Reduce`. **100%-VRAM-hit layers execute with ZERO CPU round-trip.**
2. **Pre-Recorded Multi-Pass Command Buffers + Push-Constant Steering (`[GUIDE §8 Lever 1]`):**
   - Pre-record three lightweight static indirect command buffers at startup: `CB_2PASS` (36 visits, `334` dispatches), `CB_3PASS` (48 visits, `442` dispatches), and `CB_4PASS` (60 visits). Select per prompt via push constant `pass_steer_alpha ∈ {-1.0, 0.0, +1.0}` and dynamic `M ∈ {1, 2, 3}` for ERT-gated prompt lookup (`[GUIDE §8 Lever 7]`, `[DEAD_ENDS #5]`).
3. **Cold-Miss Sync Boundary Without Per-Layer `vkQueueSubmit` Storms (`[GUIDE §3 Idea 6]`, `[GUIDE §7]`):**
   - When `miss_count > 0` (only ~3–12 layers/token at 95–98% hit rate with Lever 3), split command submission *only* at sparse miss boundaries via `VK_KHR_timeline_semaphore` (`~5–10 × 12 µs = 60–120 µs/tok`, `<0.8%` overhead) while GPU VRAM-hit experts overlap with 5600X AVX2 DDR4 compute and `io_uring` `O_DIRECT` NVMe reads (`MAP_HUGETLB` 2 MB huge-pages imported via `VK_EXT_external_memory_host`—eliminating `hipHostMalloc` crashes `[GUIDE §2.6]`).
   - Feed Pass-0 L9–12 expert IDs from the ReBAR telemetry ring to `io_uring` prefetch queues (`[GUIDE §8 Lever 4]`), suppressing prefetch on high-churn L18.
4. **RADV ACO Codegen Guardrails (Addressing Path B's Only Legitimate ISA Advantages):**
   - Enforce `VK_KHR_shader_float_controls` (`DenormPreserve` FP16) + `VK_KHR_cooperative_matrix` (`16×16×16` FP16→FP32, `<=120 VGPRs` `[DEAD_ENDS #1, #10]`) + `VK_KHR_subgroup_size_control` (`Wave32` mandatory, `ds_swizzle_b32`/`v_permlane16` awareness for 128-pt KV FWHT `[DEAD_ENDS #15]`).
   - Verify via `rga -s vk-offline --asic gfx1102` (`[GUIDE §9.2]`) that prefill weight loads emit non-temporal `SLC=1` (via SPIR-V `NonTemporal` decoration on `VK_KHR_vulkan_memory_model`) so layer-chunked `M_chunk = 8,192` / `B = 512` prefill (`[DEAD_ENDS #14]`) does not evict the 2.36 MB residual stream from the 32 MB Infinity Cache (`[GUIDE §3 Idea 4]`).
5. **Dual-Mode Desktop / Headless Memory Policy (`[GROUND_TRUTH §1]`, `[GUIDE §2.6, §3 Idea 8]`):**
   - Query `VK_EXT_memory_budget` at startup: auto-cap VRAM expert slab pool at `~3.0–3.5 GiB` under KDE Plasma 6 Wayland (zero KWin eviction/OOM kills) and expand to `~4.8–6.2 GiB` on headless `/dev/dri/renderD128` (`multi-user.target`) backed by large 2 MB-aligned TTM allocations.
   - **Explicit Phase-3 Escape Hatch:** Defer Path B (`/dev/kfd` PM4) strictly per `[GUIDE §3 Idea 1, §4 Phase 3]`—only trigger Path B if Phase 0 RGP traces prove RADV dispatch/idle gap exceeds `>10%` OR ACO fails `SLC=1` / `<=120 VGPR` zero-spill gates.

---

## 4. Falsifiable Quality + Speed Experiment

Run this `<=3-hour` head-to-head Phase 0 experiment on the exact RX 7600 (`gfx1102`) + Ryzen 5 5600X CachyOS system across **both KDE Plasma 6 Wayland and headless `multi-user.target`** (`[GUIDE §9.1–§9.5]`):

### 4.1 Static ISA & Numerical Fidelity Audit (`[GUIDE §9.2]`, `[DEAD_ENDS #1, #10]`)
1. **RGA v2.15 + ACO Disassembly (`rga -s vk-offline --asic gfx1102`):**
   - Compile Path A's 4 core SPIR-V shaders: `nvfp4_gemv_decode`, `fused_looped_core_pass`, `fp16_wmma_2x2_prefill`, and `fwht128_turboquant_kv`.
   - **Pass Criteria:** `ScratchSize == 0` on all 4; `NumVgprs <= 64` (decode GEMV, 16 waves/SIMD) and `<= 120` (WMMA prefill, >=8 waves/SIMD); confirm `s_clause` + `global_load_b128` in decode and `SLC=1` on prefill weight loads (or measure L2/IC hit delta via `rocprofv3`/RGP `[GUIDE §9.1]`).
2. **Fused Looped-Core & `e2m1` Bit-Exactness Check (`[GROUND_TRUTH §3 #3]`):**
   - Compare fused `Fused_PreAttn_LoopedCore` (FP32 internal acc) + `nvfp4_gemv_decode` against an unfused FP32-reference execution over 1,000 tokens of WikiText-2 + 164 HumanEval+ prompts + 128k/264k 4-needle NIAH.
   - **Hard Quality Pass Threshold:**
     - Base fused Path A vs. unfused native reference: **max logit diff `< 1e-3`**, **token-level KL `<= 0.001`**, **0% HumanEval+ drop**, **0% `e2m1` `0x0200` FTZ corruption**.
     - Stacked Path A (`TurboQuant 3-bit KV` + `2-Pass Steering` + `p_cum >= 0.93` tail-skip): **WikiText/Code `ΔPPL <= +0.50`**, **KL `<= 0.05`**, **HumanEval+ drop `<= 1.5%`** (coding profile: 3-pass + `p_cum >= 0.95`), **264k NIAH recall `>= 92%`**.

### 4.2 Runtime Showdown Benchmark (Path A RADV Indirect vs. Path C ROCm `hipGraph` vs. Path B Dispatch Ceiling)
- **Workload:** Replay a real 48-visit Inkling routing trace (`[GUIDE §9.4]`) for 500 decode steps + `M_chunk = 8,192` prefill across 8k and 264k contexts, toggling `2-pass ↔ 3-pass`, variable `k ∈ [6, 8]`, and `M = 1 ↔ 3` prompt-lookup on 10% of steps.
- **Instrumentation:** AMD **RGP** (Mesa RADV SQTT timeline) and **`rocprofv3 --hip-graph-trace --att`** (`power_dpm_force_performance_level=profile_standard`, `[GUIDE §9.3]`), plus `dmesg` Wayland eviction audit (`[GUIDE §2.6]`).
- **Falsification & Pivot Decision Rules:**
  1. **Path A Locks as Production Winner IF:**
     - Decode GDDR6 utilization **`>= 75%` (`>= 216 GB/s` stock)**, GPU dispatch count **`<= 500/token`** (3-pass) / **`<= 380/token`** (2-pass), RGP measured inter-dispatch idle gap **`< 6%` (`< 0.9 ms` at 8k)**, `0` KWin/Wayland evictions, and `>= 1.10×` faster decode than Path C ROCm under dynamic `k ∈ [6, 8]` + `M = 1 ↔ 3` replay.
  2. **Trigger Path B (`/dev/kfd` PM4) Research Escalation ONLY IF:**
     - Path A's RGP idle gap exceeds **`> 10%`** (`> 1.5 ms/tok` at 8k) due to RADV driver/semaphore overhead, **OR** ACO spills `> 0 B` scratch / drops `> 15%` below HIP on `M_chunk = 8,192` prefill due to missing `SLC=1` or inferior `VK_KHR_cooperative_matrix` codegen.
  3. **Reject Path C (`hipGraph`) IF:**
     - Dynamic `k ∈ [6, 8]` / ERT-miss / `M = 1 ↔ 3` replay triggers `hipGraphExecUpdate` rebuilds adding **`> 1.0 ms/tok`**, OR `hipHostMalloc` fails on a `6–9.8 GiB` pinned pool, OR ROCm decode trails Path A by **`> 8%`**.
