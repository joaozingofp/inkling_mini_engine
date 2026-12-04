# RX 7600 (`gfx1102`) Near Bare-Metal Inference Engine: Strategy vs. Reality Research & Brainstorm

## 1. Executive Summary & Target System Baseline
The primary objective of this technical investigation is to extract maximum real-world Large Language Model (LLM) inference performance from a severely hardware-constrained consumer desktop. The target workload focuses on complex, multi-pass, looped sparse Mixture-of-Experts (MoE) architectures, specifically exemplified by Thinking Machines Lab's Inkling 2 Mini:

- **Total Parameters:** 26.4 Billion total, featuring 128 SwiGLU experts per layer routed via Top-8 gating.
- **Layer Topology:** 24 physical transformer layers where the middle core layers (layers 6–17) are looped 3×, resulting in 48 virtual layer visits per forward pass.
- **Quantization & Context:** Native NVFP4 weights with the final 4 layers quantized in MXFP8, designed for up to a 1M token context window.

### Target System Profile
- **GPU:** AMD Radeon RX 7600 (Navi 33 / `gfx1102` architecture). Monolithic 6nm die housing 32 Compute Units (16 Workgroup Processors / WGPs) and 64 AI Accelerators. Local VRAM is 8 GB GDDR6 across a 128-bit memory bus operating at 288 GB/s peak bandwidth, backed by 2 MB L2 cache and 32 MB Infinity Cache (Mallard). Host interface runs over PCIe 4.0 x8 (~12.5 GB/s unidirectional bandwidth).
- **Host CPU & System RAM:** AMD Ryzen 5 5600X (6 cores / 12 threads, Zen 3 architecture, AVX2 support, no integrated GPU) paired with 16 GB DDR4 system memory (~40 GB/s dual-channel bandwidth).
- **OS Environment:** CachyOS (Arch Linux derivative running KDE Plasma 6 on Wayland) dual-booted with Windows 11.

**Core Thesis:** Analyzing recent late-2026 RDNA 3 inference benchmarks, low-level microarchitectural profiling, and Tinygrad's bare-metal AMD driver research demonstrates that standard textbook RDNA 3 optimization guidelines frequently fail on consumer monolithic dies (`gfx1102`). Bypassing the kernel driver via user-space ring buffers provides marginal relief compared to resolving higher-level software bottlenecks. The largest real-world throughput gains derive from aggressive op/graph fusion, custom 128 KB VGPR-budgeted NVFP4 bit-shift GEMV kernels, and conversation-adaptive expert caching before dropping to raw driver submission.

---

## 2. Confronting Strategies Against Silicon & Software Reality

| Proposed Strategy | What RX 7600 / Software Actually Gives | Engineering Verdict & Pivot |
| :--- | :--- | :--- |
| WMMA & FlashAttention Tuning via 192 KB Register Allocation | Navi 33 (`gfx1102`) features only 128 KB VGPR per SIMD32, unlike chiplet Navi 31/32. | **Pivot:** Re-budget all GEMM/Attention micro-kernels for 128 KB/SIMD limit to avoid catastrophic register spilling. |
| Pure Bare-Metal Execution via Tinygrad AM Driver (`vfio-pci`) | Bypassing `amdgpu` disables local display output. Host CPU (5600X) lacks an iGPU. | **Pivot:** AM is a headless benchmark tool. Target `/dev/kfd` with direct PM4 packet submission for daily Linux desktop use. |
| Bypassing User-space Driver via Direct `/dev/kfd` Submission | Zero-initialized rings corrupt execution (`format=0` is valid); missing 2 MB alignment degrades TLB. | **Pivot:** Write AQL packet headers post-payload behind CPU memory barriers; enforce strictly aligned 2 MB huge-pages. |
| Maximizing VOPD Dual-Issue FLOPs | Looped MoEs stall on CPU graph dispatch latencies (~1 µs/node across ~8,100 nodes/token). | **Pivot:** Fuse tiny looped core ops (depth mix, loop gate, RMSNorm) to cut graph overhead down to <2,300 nodes/token. |
| Infinity Cache Optimization (Micro-batch `ubatch=128`) | 128-expert routing at `ubatch=128` hits 99.97% expert coverage, creating sparse ~8 token/expert dispatches. | **Pivot:** Increase macro-batch during prefill ($B=512–1024$) and process expert-major to saturate 16x16x16 WMMA tiles. |
| Unified Execution Stack (ROCm/HIP vs. Vulkan RADV) | ROCm wins prompt ingestion (+20% TTFT via rocWMMA); RADV Vulkan wins single-token decode (+10–30%). | **Pivot:** Use custom Vulkan/SPIR-V pipeline for single-token decode; fall back to HIP/ROCm for heavy prefill. |
| Asynchronous SDMA Transfers for Cold Experts | PCIe reads stall without deep request queues; disabling SDMA (`HSA_ENABLE_SDMA=0`) can improve bandwidth. | **Pivot:** Use CPU AVX2 execution for cold experts directly in DDR4 via ReBAR write-combining; avoid PCIe read round-trips. |
| Speculative Decoding via DSpark Drafter | Multi-token verification activates excessive unique experts, crashing low-bandwidth throughput. | **Pivot:** Dynamically disable DSpark speculation on 8 GB cards when VRAM expert hit rate drops below 90%. |

### Technical Deep Dives

#### 2.1 VGPR Register File Correction (192 KB Assumed vs. 128 KB Actual on Navi 33)
Optimization papers targeting RDNA 3 often assume a 192 KB Vector General Purpose Register (VGPR) file per SIMD32, which holds true for chiplet-based GPUs like Navi 31 (RX 7900 XTX) and Navi 32 (RX 7800 XT). However, hardware analysis documented in Chips and Cheese hardware discussions and Navi 33 architecture analyses confirms that Navi 33 (`gfx1102`) and RDNA 3 integrated APUs implement a reduced 128 KB VGPR register file per SIMD.

Porting high-performance Wave32 WMMA (Waveform Matrix Multiply-Accumulate) or FlashAttention kernels configured for 192 KB results in a 33% wave-occupancy penalty on `gfx1102`. When wave occupancy drops, memory latency hiding fails, forcing the execution unit to spill register states to scratch space in VRAM over PCIe or local GDDR6. Custom micro-kernels designed for the RX 7600 must explicitly bound register allocation to fit within the 128 KB/SIMD constraints.

#### 2.2 True Bare-Metal Userspace Driver (Tinygrad AM) vs. Single-GPU Desktop Constraint
Tinygrad's AM driver proves that user-space software can directly control RDNA 3 hardware by unbinding the card from the Linux `amdgpu` driver using `vfio-pci`. AM manages a VMID=0 3-level page table (512 GB virtual address space), mapping one compute queue directly to the MicroEngine Compute (MEC: pipe=0, queue=0, bypassing MES) and one SDMA queue (engine=0, queue=0).

```text
+--------------------------------------------------------------------------------+
|                             TINYGRAD AM ARCHITECTURE                           |
+--------------------------------------------------------------------------------+
| [ User Application ]                                                           |
|        |                                                                       |
|        v (User-space ring submission)                                          |
| [ VFIO-PCI Driver ] -> Bypasses amdgpu kernel module                           |
|        |                                                                       |
|        +--> Compute Queue (MEC: Pipe 0, Queue 0) - Bypasses MES Firmware       |
|        +--> SDMA Queue    (Engine 0, Queue 0)                                  |
|        |                                                                       |
|        v                                                                       |
| [ Hardware Queues ] -> VMID=0 3-Level Page Table (512 GB VA)                   |
+--------------------------------------------------------------------------------+
```

While AM eliminates kernel overhead, unbinding `amdgpu` detaches the display controller. Because the host Ryzen 5 5600X lacks an integrated GPU, initiating AM takes down the KDE Plasma display server. Consequently, pure AM execution remains limited to automated benchmark runs or headless SSH sessions; interactive usage requires a near bare-metal wrapper over `/dev/kfd`.

#### 2.3 Near Bare-Metal (`/dev/kfd` + Direct AQL/PM4) vs. Firmware Footguns
Retaining `amdgpu` for display rendering, clock management, and thermal throttling while submitting raw packets via `/dev/kfd` bypassing ROCr/HIP runtimes yields $O(1)$ dispatch latencies. However, real-world low-level kernel development notes in Tinygrad's HSA/KFD backend documentation highlight several critical hardware/firmware hazards:

- **Packet Header Memory Ordering:** Architecturally, Architected Queue Language (AQL) headers must be committed to memory strictly after the packet payload using a CPU write fence. The packet processor starts parsing the ring buffer the moment a valid header byte is detected, even before the doorbell register is rung.
- **Ring Zero-Initialization Trap:** In the AMD AQL spec, `format=0` denotes a valid vendor-specific packet, whereas `format=1` represents an invalid packet. Zero-initializing ring buffer memory causes the hardware execution engine to process uninitialized slots as active packets, generating system freezes.
- **Huge-Page Alignment:** Physical memory backing queues and working buffers must be mapped using 2 MB huge-pages. Standard 4 KiB pages severely degrade Translation Lookaside Buffer (TLB) hit rates when traversing large parameter spaces.
- **MEC vs. PM4 Packets:** Multi-SDMA engines require explicit doorbell page mapping per process. Furthermore, the MEC AQL microcode layer can lock up under complex dependent dispatch chains. Transitioning to direct PM4 packet queues—diagnostic via the `umr` tool—bypasses MEC microcode issues entirely.

#### 2.4 Compute/ALU Tuning vs. Dispatch Overhead & Graph Node Explosion
Theoretical performance models emphasize VOPD (Vector Operational Dual-Issue) ALU utilization, which AMD ROCm Speed-of-Light documentation rates at 256 FP32 FLOPs/CU/cycle and 512 packed FP16 FLOPs/CU/cycle. On looped MoE models like Inkling 2 Mini, CPU dispatch overhead dominates execution time during single-token generation.

A late-2026 RDNA 3 Vulkan llama.cpp fork for Inkling 2 Mini on RX 7900 XT demonstrated a 4.3× generation speedup (from 25 to 108.9 tok/s) primarily by resolving graph topology and host dispatch bottlenecks:

- **Eliminating CPU Fallbacks:** Correcting strided-view operations across expert gate/up tensors eliminated 96 CPU round-trips per token, lifting speed from 25 to 66.5 tok/s.
- **Op Fusion:** Fusing tiny intermediate operations (depth mix, loop gate, short convolution, clipping) reduced execution graph size from ~8,100 nodes (~2,500 dependent GPU dispatches costing ~1 µs each) to ~2,300 nodes/token, pushing performance to 98.7 tok/s.
- **Dedicated NVFP4 Mat-Vec Kernel:** Replacing generic LUT operations with a native bit-shift NVFP4 matrix-vector kernel featuring integrated expert scaling factors reached 108.9 tok/s (~75% of peak GDDR6 bandwidth). At batch size 1, host dispatch overhead and memory bus bandwidth dictate performance, making raw VOPD dual-issue optimization secondary.

#### 2.5 Infinity Cache Latency vs. 128-Expert MoE Access Patterns
Navi 33 utilizes a monolithic die design, yielding lower last-level cache access latencies (~115 ns) compared to chiplet-based Navi 31 (~135 ns), as measured in community re-evaluations of Chips and Cheese benchmarks. Consequently, its 2 MB L2 cache and 32 MB Infinity Cache perform well for localized data structures.

However, capping the prefill micro-batch size (`ubatch=128`) under the assumption that materialized activations (~14.2 MB) will fit entirely inside the 32 MB Infinity Cache causes performance degradation on 128-expert MoEs. Selecting 8 experts out of 128 across 128 tokens results in an expert activation probability of:

$$P(\text{expert active}) = 1 - \left(1 - \frac{8}{128}\right)^{128} \approx 99.97\%$$

Virtually all 128 experts are triggered per pass, routing an average of only ~8 tokens per expert. This sparse distribution fails to fill 16x16x16 WMMA execution tiles (wasting ~50% of available compute) and increases PCIe weight-streaming transactions by 4× relative to a 512-token batch.

#### 2.6 ROCm/HIP vs. Vulkan (Mesa RADV) Trade-Offs & Linux Memory Traps
Empirical benchmarks comparing RDNA 3 ROCm 7.2 and Vulkan runtimes demonstrate distinct performance traits:

- **ROCm / HIP:** Superior prompt processing (Time-To-First-Token / TTFT) by +17.5% to +21.7% due to optimized rocWMMA GEMM routines.
- **Mesa RADV Vulkan:** Outperforms ROCm during single-token generation decode by +9.5% to +31.9%, while maintaining lower host overhead on 2-bit quantization schemes.

```text
Prompt Ingestion (TTFT)      [ROCm 7.2 / rocWMMA]   =====================> (+21.7% faster)
Single-Token Decode          [Mesa RADV Vulkan]     ===================> (+31.9% faster)
```

Operating 8 GB GPUs under Linux introduces specific memory management risks, as outlined in PolyStrata's AMD HIP documentation:

- **Pinned Memory Allocations:** ROCm driver calls for large pinned host RAM buffers (`hipHostMalloc`) can fail unpredictably even when physical RAM is available, requiring explicit memory mapping strategies (`--mmap-experts`).
- **System Compositor Eviction:** Allocating the full 8 GB VRAM capacity causes `amdgpu` to evict active framebuffers to host RAM. On active desktop environments like KDE Plasma 6 Wayland, this triggers driver stalls or invokes the Out-Of-Memory (OOM) killer against the display server. Sustained stability requires reserving ~2–3 GB VRAM for OS graphics unless executing in a pure headless TTY session.

#### 2.7 Hardware SDMA Overlap vs. PCIe Read/Write Asymmetry
While asynchronous System DMA (SDMA) hardware engines theoretically allow overlapping host-to-device expert weight transfers with compute execution, low-level execution logs in Tinygrad KFD backend notes show that PCIe writes operate asynchronously via posted writes, making them easy to saturate.

Conversely, PCIe reads require deep queues of outstanding read requests to hide host bus latencies. In practice, setting `HSA_ENABLE_SDMA=0` to force transfer operations through compute shaders often achieves higher effective throughput across host-device boundaries on consumer motherboards.

#### 2.8 Speculative Decoding (DSpark) vs. MoE Bandwidth Amplification
Inkling 2 Mini incorporates a DSpark draft model designed to accelerate inference on high-bandwidth hardware, such as an RTX 5080 16 GB running Basalt.

On memory-bandwidth-constrained RDNA 3 GPUs, speculative verification can degrade total performance. As reported in the RDNA 3 Vulkan Inkling benchmark thread, evaluating multiple speculative tokens forces the gating router to fetch additional unique experts per decode step. On bandwidth-bound integrated and mid-range discrete cards, this expert footprint expansion reduced generation speeds from 18.1 tok/s down to 10.1 tok/s. On an 8 GB RX 7600, speculative decoding must be programmatically gated off whenever the VRAM expert cache hit rate drops below a set threshold.

---

## 3. High-Leverage Architecture & Optimization Ideas

```text
+-----------------------------------------------------------------------------------+
|                        PROPOSED INFERENCE ENGINE PIPELINE                         |
+-----------------------------------------------------------------------------------+
|  [ Level 1: RADV Vulkan / SPIR-V Fused Pipeline ] (Daily Interactive Desktop)     |
|         |                                                                         |
|         v (If headless compute target)                                            |
|  [ Level 2: Direct /dev/kfd Ring Submission ]     (PM4 Packets + 2MB Huge-Pages)  |
|         |                                                                         |
|         v (If pure isolated micro-benchmark)                                      |
|  [ Level 3: Bare-Metal Tinygrad AM Driver ]       (VFIO-PCI, Bypasses amdgpu)     |
+-----------------------------------------------------------------------------------+
```

### Idea 1: Three-Tier Execution Runtime Ladder
Avoid premature optimization in kernel space before verifying compute pipeline behavior. Implement a phased runtime selector:

- **Tier 1 (Production Desktop):** Custom fused SPIR-V compute shaders running over Mesa RADV Vulkan. Prevents OS display crashes while achieving high decode speeds.
- **Tier 2 (Near Bare-Metal Compute):** Direct `/dev/kfd` submission using custom PM4 command rings, bypassing ROCr/HIP overhead while retaining standard graphics driver controls.
- **Tier 3 (Bare-Metal Research):** Isolated Tinygrad AM (`vfio-pci`) driver mode for raw hardware profiling in headless environments.

### Idea 2: Looped-Core Op Fusion & Persistent Dispatch Graph
Target the virtual layer structure of Inkling 2 Mini. The middle core layers (6–17) repeat 3 times per pass. Unfused graph execution incurs up to 8,100 node dispatches per token, creating massive driver submission bottlenecks.

```text
+-----------------------------------------------------------------------------------+
|                            UNFUSED VS. FUSED GRAPH DISPATCH                       |
+-----------------------------------------------------------------------------------+
| UNFUSED: [RMSNorm] -> [DepthMix] -> [LoopGate] -> [ShortConv] -> [Clip] (8100 ops)|
|                                                                                   |
| FUSED:   [ ------------ Fused Looped-Core Execution Shader ------------ ] (1500 ops)|
+-----------------------------------------------------------------------------------+
```

Merge sequential intermediate operations—Depth Mix, Loop Gate, Short Convolutions, Clipping, and RMSNorm—into unified execution shaders. Retaining state within registers between sub-operations reduces graph node count from ~8,100 to under ~1,500 nodes per token, recovering 1.5–2.0 ms of CPU latency per token generation step.

### Idea 3: 128 KB VGPR-Budgeted Native NVFP4 (`e2m1`) Bit-Shift Decode Kernel
Develop a dedicated matrix-vector GEMV decode kernel for native NVFP4 parameters that operates within the 128 KB VGPR allocation of `gfx1102`:

- **Bit-Shift Unpacking:** Unpack `e2m1` values directly within Wave32 vector registers using bit-shift operations, bypassing software Look-Up Tables (LUTs) that cause cache pollution.
- **Fused Scales:** Apply expert scale factors directly inside the GEMV register accumulator pipeline.
- **Burst Memory Fetches:** Combine `s_clause` instruction grouping with `global_load_b128` instructions to saturate the 128-bit GDDR6 memory interface.
- **In-Register Reductions:** Perform Wave32 intra-wave reductions using Data Parallel Primitives (DPP) and `v_permlane16` instructions, bypassing Local Data Share (LDS) usage to maximize wave occupancy per SIMD.

### Idea 4: Decoupled Expert-Major Fused Prefill (Macro-Batch $B = 512–1,024$)
Restructure prefill execution mechanics during prompt processing:

- **Residual Stream Residency:** Retain the compact activation residual stream (~2.36 MB for $B=512$, calculated as $512 \times 2304 \times 2\text{ bytes}$) inside the 32 MB Infinity Cache.
- **GPU Token Sorting:** Sort token-expert routing assignments directly on the GPU prior to GEMM execution.
- **Expert-Major Processing:** Process tokens grouped by expert index (e.g., 4 experts per wave), ensuring each active expert evaluates 32–64 tokens per invocation. This achieves 100% saturation of 16x16x16 WMMA instruction tiles.
- **LDS Intermediate Buffering:** Maintain intermediate SwiGLU activation buffers (~144 KiB) inside 128 KB WGP LDS and 2 MB L2 cache, streaming static weights with non-temporal (`SLC=1`) cache hints to avoid evicting the core residual stream.

### Idea 5: Loop-Weighted VRAM Expert Cache with Prefill Workspace Reallocation
Combine memory-tiering concepts from PolyStrata's 6 GB VRAM MoE benchmarks (~1,021 experts cached in VRAM) and Basalt's dynamic memory reallocation:

```text
+-----------------------------------------------------------------------------------+
|                      ADAPTIVE EXPERT CACHING MEMORY LAYOUT                        |
+-----------------------------------------------------------------------------------+
|  System VRAM Capacity: 8.0 GB                                                     |
|  +-----------------------+-------------------------+---------------------------+  |
|  | OS & Desktop Reserve  | Layers 6-17 Core Experts| Dynamic Cache / Workspace |  |
|  | (2.0 - 2.5 GB)        | (Priority Weight x3)    | Reclaimed during decode   |  |
|  +-----------------------+-------------------------+---------------------------+  |
+-----------------------------------------------------------------------------------+
```

- **Loop-Weighted Priority:** Assign a 3× weight multiplier to experts residing in looped core layers 6–17 when building the Least Recently Used (LRU) cache policy. Because these layers execute 3 times per token, caching a core expert yields 3× the latency reduction compared to a single-pass layer expert.
- **Dynamic Workspace Reallocation:** Temporarily reclaim idle prefill workspace allocations during decode phases to expand the active expert cache footprint, targeting dynamic hit rates above 95%.

### Idea 6: Hybrid GPU/CPU Cold-Expert Execution over ReBAR Write-Combining
Avoid streaming cold expert weight parameters across the PCIe 4.0 x8 bus (~12.5 GB/s) for individual single-token evaluation steps.

- **DDR4 CPU Compute Fallback:** Process cold experts directly on the host Ryzen 5 5600X using AVX2 vector instructions. Dual-channel DDR4 memory provides ~40 GB/s bandwidth, processing low-batch cold experts faster than transferring raw weights over PCIe.
- **ReBAR Transfer Ring:** Write the compact 4.6 KB FP16 layer activation vectors to CPU memory, execute the cold expert in DDR4, and stream the resulting 4.6 KB partial activation tensor back into GPU VRAM using Resizable BAR (ReBAR) write-combining buffer operations.

### Idea 7: On-the-Fly Relative-Position Bias & Asymmetric KV Quantization
Resolve memory expansion issues during long-context processing:

- **On-the-Fly Mask Generation:** Eliminate pre-allocated 3 GB FP32 relative position bias matrices, which cause out-of-memory errors past 12k tokens as documented in RDNA 3 Vulkan experiments. Compute positional biases dynamically within attention compute shaders using FP16 precision.
- **Sliding-Window Ring Buffers:** Maintain 40 sliding-window attention heads as fixed 1,024-token FP16 ring buffers (~160 MiB static allocation).
- **Asymmetric KV Compression:** Quantize the remaining 8 global-attention key/value passes using asymmetric precision: Key state at Q8_0 and Value state at Q4_0 (transitioning to dual Q4_0 past 128k context). Back all allocation pools with 2 MB huge-pages to maintain GPU TLB coverage.

### Idea 8: CachyOS Headless Compute Profile (TTY Dedicated VRAM Reclaim)
Running a desktop compositor under KDE Plasma 6 consumes ~500–800 MB of VRAM and introduces driver-level buffer eviction risks.

Switching to a dedicated systemd target (`systemctl isolate multi-user.target`) unloads Wayland, freeing graphics memory entirely for compute tasks. On an 8 GB graphics card, reclaiming this buffer allows caching 200–350 additional MoE experts in high-speed VRAM, directly increasing token generation rates without physical hardware upgrades.

### Idea 9: Co-Designed "Sticky-Expert" Router Fine-Tuning (Moonshot)
Tuning routing behavior for memory-constrained hardware:

- **Temporal Hysteresis Loss:** Apply a low-rank adapter (LoRA) fine-tune to the gating router network. Introduce an auxiliary loss penalty that encourages temporal consistency in expert selection across consecutive token steps:

$$\mathcal{L}_{\text{sticky}} = \lambda \sum_{t} \left\| S_t - S_{t-1} \right\|_2$$

where $S_t$ represents the softmax routing probabilities at token step $t$.

- **Block-Level Reuse:** Restructure gating outputs to favor expert reuse across 8-token generation blocks. Increasing local routing locality raises 8 GB VRAM expert cache hit rates to 95–99%, reducing off-chip memory traffic with minimal loss in model perplexity.

---

## 4. Prioritized Implementation Roadmap & Realistic Targets

### Phased Engineering Execution Plan

| Phase | Scope & Key Objectives | Engineering Effort | Expected Payoff (RX 7600 + 5600X + 16GB) |
| :--- | :--- | :--- | :--- |
| **Phase 1: Immediate Baseline** (Days) | • Configure CachyOS headless TTY profile.<br>• Deploy PolyStrata (HIP + `--mmap-experts`).<br>• Patch Vulkan `llama.cpp` fork for NVFP4/Q2_K_XL.<br>• Enable asymmetric KV (K Q8_0 / V Q4_0).<br>• Gate off DSpark speculation past low context. | Low (Config & CLI Tuning) | 25–42 tok/s decode at 8k–32k context. Prevents OS compositor evictions and fixes memory-allocator crashes. |
| **Phase 2: Custom Shader Stack** (Weeks) | • Write 128 KB VGPR NVFP4 bit-shift GEMV kernel.<br>• Fuse looped-core micro-ops (depth mix, gates).<br>• Implement loop-weighted adaptive LRU expert cache.<br>• Deploy decoupled expert-major prefill ($B=512$). | Medium-High (SPIR-V / C++ Pipeline) | 75–85% GDDR6 bus utilization (~220–245 GB/s effective bandwidth). Sustained decode speeds on high-hit VRAM contexts. |
| **Phase 3: Direct Driver Integration** (Research) | • Implement direct `/dev/kfd` PM4 queue submission.<br>• Enforce 2 MB huge-page physical memory backing.<br>• Integrate AVX2 cold-expert CPU execution over ReBAR.<br>• Profile bare-metal Tinygrad AM driver via SSH. | High (Low-Level Drivers & Assembly) | Eliminates remaining 1–2 ms/token host dispatch overhead. Stabilizes 128k–264k context throughput at 15–22 tok/s ceiling. |

### Projected Hardware Ceiling & Performance Summary

```text
+-----------------------------------------------------------------------------------+
|                        DECODE THROUGHPUT PERFORMANCE TRAJECTORY                   |
+-----------------------------------------------------------------------------------+
| Stock Unfused Baseline:     [==>                 ]  25.0 tok/s                    |
| Phase 1 (Headless + RADV):  [=======>            ]  42.0 tok/s                    |
| Phase 2 (Fused NVFP4 GEMV): [=================>  ]  108.9 tok/s (Peak VRAM Cache) |
| Phase 3 (Near Bare-Metal):  [====================]  120.0+ tok/s (Hardware Limit) |
+-----------------------------------------------------------------------------------+
```

- **Decode Phase (Batch Size = 1):** With custom 128 KB VGPR NVFP4 bit-shift kernels, fused looped-core graph dispatches, and an optimized VRAM expert cache, single-token generation speeds on high-hit cached contexts can reach 75–85% of theoretical GDDR6 bandwidth (~220–245 GB/s effective). This translates to generation rates between 95 and 110+ tok/s for parameters residing in local VRAM.
- **Long-Context & Off-Chip Processing:** When processing extended contexts (128k–264k tokens) that exceed local VRAM capacity, host memory access and PCIe transfer rates become the primary constraint. Utilizing ReBAR write-combining paired with AVX2 host execution on the Ryzen 5 5600X establishes a stable processing floor of 15–22 tok/s (or 25–35 tok/s when incorporating sparse KV cache eviction).

---

## 5. 16x16x16 WMMA Bottlenecks & Hybrid Bypass Architecture
Even after eliminating the naive `ubatch = 128` trap with larger expert-major prefill batches, RDNA 3's fixed 16x16x16 WMMA instruction remains a structural bottleneck on the RX 7600 (`gfx1102`) due to five compounding hardware constraints:

1. **Zero Overlap Between WMMA and VALU Dequantization Glue:** Unlike NVIDIA Tensor Cores or AMD CDNA matrix engines, RDNA 3 WMMA instructions execute on the same SIMD vector pipeline as regular VALU instructions. A single 16x16x16 WMMA occupies the SIMD vector pipeline for roughly 32 cycles, forcing surrounding vector glue (bit-unpacking, format widening, scale multiplies) to serialize behind matrix math. Because Inkling 2 Mini is natively NVFP4 (`e2m1`) with MXFP8 on the last 4 layers and RDNA 3 lacks native FP4/FP8 matrix instructions, unpacking NVFP4 to FP16 on the fly starves the matrix unit.
2. **Wave32 Fragment Duplication vs. Navi 33's 128 KB VGPR Ceiling:** In Wave32 mode on RDNA 3, lanes 0–15 and lanes 16–31 duplicate input fragments so each lane holds 16 packed FP16 elements (8 VGPRs for A, 8 VGPRs for B, and 8 VGPRs for C/D, with OPSEL selecting lower/upper 16-bit halves for FP16 accumulation). On Navi 33's 128 KB VGPR file per SIMD (1,024 total VGPRs across resident waves), a standard 4x4 WMMA tile consumes 192 VGPRs before double-buffering or dequant scratch, collapsing wave occupancy and latency hiding.
3. **MoE Routing Skew Padding Waste:** At $B = 512$, average occupancy is 32 tokens per expert (two 16-row tiles), but real MoE routing is skewed. Hot experts may receive 70–90 tokens while cold tail experts receive only 3–11 tokens, forcing zero-padding on partial 16-row tiles and quietly burning 15%–25% of prefill FLOPs across 48 layer visits.
4. **Useless for Decode ($M = 1$) and Tiny Speculative Batches:** At batch size 1, a 16-row WMMA tile wastes 93.75% of its rows; even 4-token speculative verification wastes 75%. Decode and prefill require separate kernel paths.
5. **Layout Swizzling Overhead:** RDNA 3 lacks hardware matrix-transpose loads from LDS into WMMA fragments, burning LDS bandwidth or cross-lane shuffles unless weights are pre-permuted.

### Hybrid Dispatch Mitigation for `gfx1102`
- **Token-Count Routing Threshold (~12 Tokens/Expert):** After sorting routed tokens by `expert_id` during prefill, route experts with 12 or more tokens to a 2x2 or 2x4 tiled WMMA kernel (budgeted under 112–128 VGPRs/wave using OPSEL FP16 packing where safe). Route tail experts with fewer than 12 tokens—and all single-token decode steps—directly to the non-WMMA bit-shift GEMV/tiny-GEMM kernel to eliminate padding waste and LDS staging.
- **Offline WMMA Lane Pre-Packing:** Permute quantized 4-bit nibbles offline on disk into exact RDNA 3 WMMA lane order so `global_load_b128` feeds fragments directly with minimal runtime swizzling.

---

## 6. Offline Rotated GPTQ-INT4 Recipe vs. Runtime CPU/RAM Conversion
To unlock RDNA 3's double-rate INT4 matrix instruction (`v_wmma_i32_16x16x16_iu4`, ~87 TOPS theoretical vs. 43.5 TFLOPS FP16) without collapsing model accuracy or stalling on runtime weight unpacking, static conversion must happen once offline while dynamic activation conversion is fused on-chip.

### The Offline + Fused On-Chip Recipe
1. **Offline Block-Hadamard Rotation (Weights):** Dequantize the checkpoint once offline and multiply each 256-element weight block by a fixed orthogonal Walsh-Hadamard transform ($W' = R \cdot W$). Rotation spreads outlier spikes into a near-Gaussian distribution suited to a uniform 4-bit integer grid. (Note: Hadamard rotation hurts when staying inside fine-grained block-16 NVFP4, but is specifically effective when converting out of NVFP4 into uniform INT4 for RDNA 3 hardware.)
2. **Offline GPTQ Symmetric INT4 + WMMA Lane Packing:** Quantize rotated weights via GPTQ to symmetric INT4 (e.g., one FP16 scale per 32 columns) and pack nibbles directly in RDNA 3 WMMA lane order on disk, eliminating runtime weight-unpacking VALU overhead.
3. **Fused On-Chip Activation Rotation (FWHT Epilogue):** Fuse the 256-element Fast Walsh-Hadamard Transform (8 butterfly stages of adds/subtracts) and INT4/INT8 quantization directly into the preceding RMSNorm or SwiGLU GPU shader so activations leave registers already rotated and quantized with zero extra GDDR6 round-trips.
4. **Two-Pass Split-Nibble Fallback (W4A8) for Sensitive Layers:** For Inkling's final 4 MXFP8 layers, routers, and sensitive projections where 4-bit activations degrade quality, quantize activations to INT8, split into two 4-bit nibbles, and run two back-to-back `iu4` WMMA passes. In late-2026 RDNA 3 `llama.cpp` testing (RX 7900 XT), pure W4A4 achieved 2.01x–2.27x prefill and 1.38x–1.53x decode over `Q4_K_M`, while the split-8-bit preset achieved 1.30x prefill and 1.38x decode at matching perplexity and lower KL divergence.

### Why Runtime CPU/RAM Re-Quantization Fails

| Conversion Strategy | Memory & Bus Behavior | Verdict on RX 7600 + 5600X |
| :--- | :--- | :--- |
| Offline Rotated GPTQ-INT4 Recipe -> Stored in RAM/VRAM | Weights rotated, quantized, and WMMA-packed once offline; GPU reads 4-bit weights straight into `iu4` WMMA. | **Optimal:** Removes GPU weight-unpacking glue while keeping VRAM/PCIe traffic at 4 bits. |
| Runtime CPU/RAM Dequantization -> Stream FP16 to GPU | Ryzen 5 5600X unpacks 4-bit to FP16 in DDR4 and ships over PCIe 4.0 x8 (~12.5 GB/s). | **Severe Slowdown:** Quadruples transfer volume across a bus 23x slower than GDDR6 (288 GB/s). |
| Runtime CPU/RAM Activation Quantization -> Round-Trip to GPU | GPU sends live activations over PCIe to DDR4 for CPU FWHT/quant and fetches them back. | **Severe Slowdown:** Adds tens of microseconds of PCIe latency per layer across 48 visits. |
| On-Chip Fused GPU Epilogue (RMSNorm + FWHT + Quant) | Activations stay in VGPRs/L2 during norm pass and exit pre-quantized for WMMA. | **Optimal:** Zero PCIe traffic, zero extra GDDR6 reads/writes, minimal VALU cost. |

---

## 7. 3-Tier Expert Pinning & Residency Flagging (VRAM / Capped RAM / NVMe)
Because Inkling 2 Mini has only 3,072 physical experts (24 layers × 128 experts), tracking exact residency across VRAM, a hard-capped RAM pool, and NVMe SSD requires just a 24 KB hot lookup table (3,072 × 8 bytes)—fitting completely inside the Ryzen 5 5600X's 32 KB L1 data cache. Holding roughly 60% of experts in memory has been shown on Inkling 2 Mini (oMLX slot-cache SSD streaming) to maintain a 97.6% hit rate on short prompts and ~92% across 63k-context coding sessions.

### Expert Residency Table (ERT) Design
- **Hot 8-Byte Entry (24 KB total):** Stores bitmask flags (`LOC_DISK_ONLY`, `LOC_RAM_SLOT`, `LOC_VRAM_SLOT`, `PINNED_STATIC`, `LOCKED_IN_PASS`, `IO_IN_FLIGHT`, `DMA_IN_FLIGHT`), a `pass_mask` tracking loop passes 0/1/2 on layers 6–17, signed 16-bit `vram_slot` and `ram_slot` indices (-1 if absent), and a 16-bit decaying heat score (weighted 3x for looped core layers 6–17).
- **Separate Cold Disk Descriptor Table (3,072 entries):** Stores immutable 4 KiB-aligned NVMe file offsets and packed byte sizes for `O_DIRECT` reads.
- **Memory Tier Allocation on 8 GB VRAM + 16 GB RAM:** Non-expert weights and KV cache stay `PINNED_STATIC` in VRAM; a ~3.0–3.5 GB headless VRAM slot pool caches ~1,200–1,400 hottest experts; a hard-capped 4.0–6.0 GB pinned DDR4 RAM slot pool holds warm overflow experts (leaving 10–12 GB free for OS/buffers); NVMe holds cold experts as the read-only backing store.

### Linux Implementation Comparison

| Mechanism | How It Works on Linux (CachyOS) | Trade-Offs & Verdict |
| :--- | :--- | :--- |
| OS-Assisted: `mmap` + Selective `mlock` + `madvise(MADV_DONTNEED)` | Memory-maps model file, pins hot experts via `mlock()` (seeded by `imatrix` counts), and immediately releases evicted cold pages via `madvise(MADV_DONTNEED)` (proven in HotPin with 30%–67% RAM savings). | Low code complexity, but page faults block synchronously and OS page cache can drift under desktop load. |
| Near Bare-Metal: `O_DIRECT` + `io_uring` Fixed Pools | Opens model file with `O_DIRECT` (bypassing kernel page cache) and submits async NVMe reads via `io_uring` (`IORING_OP_READ_FIXED`) directly into 2 MB huge-page pinned RAM slots. | **Optimal:** Strictly deterministic RAM cap, zero page-fault jitter, full async overlap with GPU compute; requires 4 KiB-aligned offline expert packing. |

### Four Operational Rules for Fast 3-Tier Execution
1. **Resident-First Scheduling with `LOCKED_IN_PASS`:** Immediately lock all 8 routed experts for the active pass and execute in tier order (VRAM hits -> RAM hits -> Disk misses) so incoming loads never evict a peer expert needed in the same layer.
2. **Overlap `io_uring` NVMe Reads with Active Compute:** Submit async `io_uring` reads for `LOC_DISK_ONLY` misses before launching VRAM hit kernels so PCIe 4.0 NVMe fetches (~0.4–0.8 ms per ~2.4 MiB expert) hide behind RX 7600 and 5600X compute.
3. **`imatrix`-Seeded `PINNED_STATIC` + 3x Loop Weighting:** Pre-pin top calibration-frequency core experts (layers 6–17) so transient prefill bursts never flush critical 3x-executed experts.
4. **Prevent 3x Loop-Core NVMe Re-Reads During Cold Prefill:** Ensure the RAM slot pool (at least ~3.6 GB for all 12 core layers at ~2–4 bit) or prefill loop scheduling keeps Pass 1 core experts locked until Pass 3 completes before releasing slots.

---

## 8. Seven Additional Untapped Performance Levers
Beyond kernels, driver queues, quantization, and 3-tier slot caching, seven model-level, KV-algorithm, and physical-clock levers stack multiplicatively on this machine:

| Performance Lever | Mechanism | Estimated Payoff on RX 7600 + 5600X | Trade-Off / Risk |
| :--- | :--- | :--- | :--- |
| **1. Pass-Counter Vector Steering (2-Pass Early Exit)** | Subtract one constant pass-counter direction in Inkling's cross-pass message entering Pass 2, cutting layer visits from 48 to 36 (recovering 2-pass WikiText perplexity from ~18.6 back to ~10.5–11.1). | +33% decode & prefill ceiling; shrinks 264k global KV by 25% (~550 MB VRAM freed). | Mild reasoning dip on hard multi-hop tasks; toggleable per prompt (adding the vector enables 4-pass boost). |
| **2. TurboQuant 3-Bit KV Cache Compression** | Walsh-Hadamard rotation + random sign flips + Lloyd-Max / PolarQuant codebook compresses KV 5.2x–6x over FP16 with zero calibration. | Shrinks 264k 8-visit global KV to ~1.4–1.5 GiB (~1.0–1.1 GiB with 2-pass steering), freeing 700–1,100 MB VRAM and cutting attention bandwidth ~30%–35%. | Requires custom kernel; reuses the exact same on-chip FWHT routine as rotated INT4 WMMA. |
| **3. Tail-Expert Skipping (`k = 8 -> 6` or Mass Cutoff)** | Drop the bottom 1–2 lowest-weight experts per layer (or stop at ~90%–95% cumulative router probability). | +20%–35% decode (superlinear gain because dropped tail experts are disproportionately VRAM cache misses). | ~1%–2% quality dip if pushed below `k = 6` on text. |
| **4. Loop-Stability + Next-Layer Lookahead Prefetch** | Use ~90% pass-to-pass routing stability in middle core layers 9–12 as a Pass 1 prefetch oracle (anticipating 50%–70% churn at layer 18) plus deterministic Layer $L \to L+1$ router lookahead. | Hides PCIe and NVMe fetch stalls behind Layer $L$ compute. | Slight scheduler complexity and occasional wasted prefetch on high-churn layers. |
| **5. Physical Silicon Wall Tuning (GDDR6 OC + Undervolt + DDR4)** | Unlock Linux OverDrive (`amdgpu.ppfeaturemask=0xffffffff` via LACT/sysfs) to push RX 7600 GDDR6 from 2,250 MHz toward ~2,350–2,400 MHz (~300–307 GB/s), undervolt core + tune fan curve to stop sustained thermal throttling, and tighten 5600X DDR4 XMP 3200+ / 1:1 FCLK timings. | +5%–7% universal decode bandwidth uplift + 15%–30% faster 5600X cold-expert DDR4 fallback. | Silicon lottery; requires sustained stress testing under long inference heat. |
| **6. Domain-Specific Expert Pruning + QLoRA Healing** | Calibrate routers on one target domain (e.g., systems coding or fantasy prose), permanently prune 35%–45% least-used experts (128 -> ~72–80), and heal via short QLoRA pass. | Compresses checkpoint to ~5.0–5.5 GB at 2–3 bit—fitting 100% inside 8 GB VRAM with zero PCIe/SSD misses. | Narrower domain specialization; degrades out-of-domain recall. |
| **7. Zero-VRAM Prompt-Lookup (N-Gram) Verification** | CPU suffix matching against the 264k prompt proposes 2–3 verbatim continuation tokens in microseconds, gated strictly when routed experts are flagged `LOC_VRAM_SLOT`. | 1.3x–2.0x bursts on code edits, JSON, and RAG with zero VRAM overhead. | Only accelerates verbatim/grounded spans; bypassed on novel prose. |

---

## 9. Optimization Research Methodology & `gfx1102` Profiling Playbook
Before investing weeks into custom assembly or kernel-bypass ring buffers, treat performance engineering as an empirical measurement loop on the exact RX 7600 + Ryzen 5 5600X hardware.

### 9.1 Build an Empirical Hardware Roofline Harness First
Measure actual local numbers on CachyOS before trusting datasheet claims:
- **Memory Hierarchy Sweep:** Run a custom pointer-chasing and streaming micro-benchmark from 64 KB to 256 MB to plot the exact bandwidth and latency steps across Navi 33's 2 MB L2 cache, 32 MB Infinity Cache, and 288 GB/s GDDR6 bus—and verify your non-temporal load flags (`SLC=1`) actually prevent L2/IC eviction.
- **Bus & Fallback Calibration:** Benchmark PCIe 4.0 x8 H2D vs. D2H throughput with `HSA_ENABLE_SDMA=1` versus `HSA_ENABLE_SDMA=0` (shader copies), measure ReBAR write-combining round-trip latency for 4.6 KB activation vectors, and measure exact 5600X AVX2 DDR4 latency for a single ~2.4 MiB cold expert to confirm the exact break-even threshold between CPU fallback and PCIe transfer.

### 9.2 Static ISA & Register Pressure Auditing (Pre-Runtime)
- **Radeon GPU Analyzer (AMD RGA v2.15) & `llvm-objdump`:** Compile every candidate Vulkan SPIR-V or AMDGCN compute kernel for `gfx1102` and inspect its Disassembly View before benchmarking. Verify zero VGPR/SGPR spills, zero scratch memory usage, LDS bank-conflict absence, and strict adherence to Navi 33's 128 KB/SIMD VGPR occupancy targets. Check that hot decode loops actually emit packed VOPD dual-issue pairs and grouped `s_clause` memory bursts.

### 9.3 Cycle-Accurate GPU Profiling & Ring Debugging on Linux
- **HIP / ROCm Profiling via `rocprofv3` (ROCm Core SDK):** Always set sysfs `power_dpm_force_performance_level` to `profile_standard` before collecting hardware PMC counters on RDNA 3 (otherwise counters return invalid data). Use `--hip-graph-trace` for per-node graph attribution to catch dispatch gaps, and use Advanced Thread Trace (`--att` / SQTT) with the `rocprof-trace-decoder` Python API to visualize exact wave stalls between WMMA tiles and VALU dequantization glue.
- **Vulkan Compute Profiling via AMD Radeon GPU Profiler (RGP):** Capture Mesa RADV SQTT traces to expose pipeline bubbles, barrier stalls, and low CU occupancy across fused Inkling looped-core passes.
- **Low-Level Command Ring & Hang Debugging via `umr`:** When testing direct `/dev/kfd` or PM4 submission, use AMD's open-source User Mode Register debugger (`umr`) to inspect `mmGRBM_STATUS`, `mmSRBM_STATUS`, active PM4 ring contents, and GPUVM page-fault status registers without blindly rebooting on hangs.

### 9.4 Host I/O & Routing Telemetry Studies
- **NVMe & Cache Isolation Audits:** Use `perf stat`, `iostat`, and `bpftrace` while streaming cold experts to confirm `O_DIRECT` + `io_uring` triggers zero kernel page-cache inflation and to measure p95/p99 NVMe read tail latencies under concurrent GPU/CPU load.
- **Workload Routing Trace Capture:** Log all 48 layer-visit top-8 expert IDs across 20k–100k tokens of your real workloads (coding, technical Q&A, long-form fiction). Offline Python replay over those real traces lets you simulate VRAM/RAM slot-pool sizes, 3x loop-core heat decay curves, `k = 8 -> 6` skip thresholds, and pruning candidates in seconds instead of guessing in C++.

### 9.5 Three Invariant Metrics for Every Experiment
Evaluate every optimization against a fixed scorecard so speedups never silently degrade output quality:
1. **Effective Bus Utilization:** Measured GDDR6 GB/s achieved during batch-1 decode as a percentage of your card's measured streaming ceiling (target: 75%–85%+).
2. **Dispatch & Launch Efficiency:** Total GPU dispatches per token and average inter-kernel launch gap in microseconds (target: under 1,500–2,000 nodes/token and sub-10% idle timeline gap).
3. **Quality Guardrail (Perplexity & KL Divergence):** WikiText/domain perplexity and KL divergence against the native NVFP4/MXFP8 reference whenever testing W4A4, 2-pass steering, TurboQuant 3-bit KV, or tail-expert skipping.
