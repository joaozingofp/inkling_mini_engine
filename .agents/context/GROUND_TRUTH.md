# Hardware & Workload Ground-Truth Manifest (Immutable)

All claims, bandwidth budgets, register counts, and latency estimates MUST satisfy these exact constraints. Do not substitute Navi 31, CDNA, or NVIDIA specs.

## 1. Host & GPU Silicon
- **GPU:** AMD Radeon RX 7600 (Navi 33 / `gfx1102`, monolithic 6nm die)
  - Compute: 32 CUs / 16 WGPs, 64 AI Accelerators
  - **VGPR File:** **128 KB per SIMD32** (1,024 total VGPRs/SIMD across resident waves — NOT 192 KB)
  - LDS: 128 KB per WGP (max 64 KB addressable per workgroup)
  - Cache Hierarchy: 2 MB L2 + 32 MB Infinity Cache (MALL, ~115 ns monolithic latency; hardware-managed, not pinnable)
  - VRAM: 8 GB GDDR6, 128-bit bus, **288 GB/s** stock (~300–307 GB/s with stable ~2,350–2,400 MHz OC)
  - WMMA (`16x16x16`): Executes on the same SIMD vector pipeline as VALU (~32 cycles/inst, **zero VALU overlap**). Wave32 duplicates A/B fragments across lanes 0–15 and 16–31. No native FP4 or FP8 WMMA. `v_wmma_i32_16x16x16_iu4` executes at 2x FP16/INT8 rate (~87 TOPS vs 43.5 TFLOPS theoretical).
  - Bus: PCIe 4.0 x8 (**~12.5 GB/s** unidirectional practical), ReBAR / SAM supported
- **CPU & System RAM:** AMD Ryzen 5 5600X (6C/12T Zen 3, AVX2, **NO integrated GPU**) + 16 GB DDR4 (~40 GB/s dual-channel)
- **Storage:** PCIe NVMe SSD (read-only backing store for cold experts via `O_DIRECT` + `io_uring`)
- **OS:** CachyOS Linux (KDE Plasma 6 on Wayland). Interactive desktop reserves ~2–3 GB VRAM to prevent `amdgpu` eviction/OOM kills; headless TTY (`multi-user.target`) reclaims ~500–800 MB and allows safe full-8 GB budgeting.

## 2. Target Model: Inkling 2 Mini
- **Parameters:** 26.4B total, **5.4B active/token**
- **Topology:** 24 physical layers; middle core layers **6–17 loop 3x** → **48 virtual layer visits/token**
- **Dimensions:** `hidden_dim = 2304`, `intermediate_size = 1152`, 24 Q heads, 8 KV heads, `head_dim = 128`
- **MoE:** 128 SwiGLU experts/layer, Top-8 routing → **3,072 physical experts total**
- **Attention & KV:** 5 sliding-window (1,024-tok fixed ring buffer) + 1 global-attention layer per 6-layer block → **40 local visits** (~160 MiB fixed FP16) + **8 global visits** (scales with context). Target stress test: **264k context**.
- **Precision:** Natively trained in **NVFP4 (`e2m1`)** with the final 4 layers in **MXFP8**; rank-64 cross-pass message gates and routers MUST stay in FP16.

## 3. Invariant Evaluation Scorecard
Every accepted optimization must state expected impact on:
1. **Effective GDDR6 Bus Utilization** (% of measured streaming ceiling during batch-1 decode; target 75%–85%+)
2. **Dispatch & Launch Efficiency** (GPU dispatches/token and idle gap in µs; target <1,500–2,000 nodes/token)
3. **Quality Guardrail** (WikiText/domain perplexity & KL divergence vs. native NVFP4/MXFP8 reference)
