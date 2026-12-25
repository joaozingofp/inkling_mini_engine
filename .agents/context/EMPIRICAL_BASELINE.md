# Empirical Hardware Baseline — RX 7600 (`gfx1102`) + Ryzen 5 5600X + CachyOS Linux

> **Captured:** 2026-12-02 on live target hardware (`marcryzen-llinus`, Linux `7.3.6-3-cachyos #1 SMP PREEMPT_DYNAMIC`).
> **Purpose:** Replaces datasheet estimates with verified silicon measurements so all Phase 0/1/2 implementation and swarm audits anchor to real hardware telemetry.
> **Repro Harnesses:** `phase0/phase0_runner.cpp`, `phase0/avx2_mbreak_probe.cpp`, and `phase0/shaders/*.comp` (compiled via `glslangValidator -V --target-env vulkan1.3` and `g++ -O3 -march=znver3 -mavx2 -mfma`).

---

## 1. Live System & Driver Inventory

| Component | Measured / Observed Value | Engineering Impact vs. Battle #1–#6 Models |
| :--- | :--- | :--- |
| **OS & Kernel** | CachyOS Linux `7.3.6-3-cachyos` (KDE Plasma 6 Wayland) | Supports `IORING_SETUP_SINGLE_ISSUER \| IORING_SETUP_DEFER_TASKRUN` (`liburing 2.15`). |
| **GPU & Driver** | AMD Radeon RX 7600 (`RADV NAVI33`, `gfx1102`) — **Mesa `26.3.1-arch3.5`**, Vulkan `1.4.363` | All locked extensions present natively: `VK_KHR_cooperative_matrix` (rev 2), `VK_KHR_buffer_device_address`, `VK_KHR_vulkan_memory_model` (rev 3), `VK_KHR_shader_clock`, `VK_KHR_shader_float_controls` (rev 4), `VK_KHR_shader_float_controls2`, `VK_EXT_memory_budget`, `VK_KHR_pipeline_executable_properties`. |
| **VRAM & GTT Caps (`sysfs`)** | VRAM Total: **`7.984 GiB`** (`8,573,157,376 B`), live Wayland used: `1.001 GiB`<br>GTT Total: **`7.775 GiB`** (`8,347,820,032 B`) | **Confirms `DEAD_ENDS #19`:** Default TTM GTT is strictly `7.775 GiB` (< `8.0 GiB`), validating keeping the `6.0–10.65 GiB` `MAP_HUGETLB` pool 100% CPU-side. |
| **GPU Clocks & `ppfeaturemask`** | Stock MCLK state 3: `1124 MHz` (`18 Gbps` / `288 GB/s` theoretical); `ppfeaturemask = 0xfff7ffff` | **Bit `0x4000` (`PP_OVERDRIVE_MASK`) is ALREADY enabled safely** while unstable bit `0x80000` is masked off (validates `DEAD_ENDS #43`). |
| **CPU & RAM** | AMD Ryzen 5 5600X (6C/12T Zen 3, AVX2/FMA) + `15.55 GiB` usable DDR4 (`16,304,336 KiB`) + `15.5 GiB` `zram0` | Live desktop `MemAvailable = 9.48 GiB`. |
| **Storage (NVMe)** | Multi-device `btrfs` (`/home`) on **two DRAM-less NVMe drives**: `nvme0n1` (`X15 Lite SSD 256GB`, Silicon Motion SM2261XT x2 DRAM-less) + `nvme1n1` (`Netac NVMe SSD 500GB`, NV3000 DRAM-less) | **Critical Discovery:** DRAM-less controllers exhibit much harsher single-queue HoL blocking than DRAM-cached NVMe drives (see §4 below). |
| **OS Limits Discovered** | `ulimit -l` (`RLIMIT_MEMLOCK`) = **`8,192 KiB` (`8 MiB`)**; `HugePages_Total = 0` | **Mandatory Phase 0 Host Setup:** Configure `/etc/security/limits.d/99-inkling.conf` (`memlock unlimited` or `>=12 GiB`) so `io_uring_register_buffers()` (`IORING_OP_READ_FIXED`) succeeds on `64 MiB–10 GiB` (currently returns `-ENOMEM` above `8 MiB`). Configure `vm.nr_hugepages=3072` (Wayland) / `5455` (Headless) or fall back to `posix_memalign(2 MiB) + MADV_HUGEPAGE`. |
| **Static ISA Tooling** | `/usr/bin/rga` on this host is `ripgrep-all 0.10.10` (not AMD RGA). | **Better Alternative Live:** `VK_KHR_pipeline_executable_properties` (built into Mesa RADV `26.3.1`) dumps exact **live ACO `gfx1102` VGPR/SGPR/LDS/Scratch/Waves + raw AMDGCN ISA** directly from the production compiler! |

---

## 2. RX 7600 (`gfx1102`) Memory Hierarchy, PCIe H2D & Live ACO ISA Gate

### 2.1 Measured Memory Hierarchy Roofline (`phase0/shaders/gddr6_roofline.comp`, `uvec4` bursts)

| Working Set Size | Tier | Measured Time (2 GiB Traffic) | Measured Bandwidth |
| :---: | :--- | :---: | :---: |
| `512 KiB` | L0/L1/L2 Hot | `0.81 ms` | **`2,654.5 GB/s`** |
| `2.0 MiB` | L2 Cache (`2 MB`) | `1.21 ms` | **`1,769.7 GB/s`** |
| `8.0 MiB` | Infinity Cache (`32 MB`) | `2.29 ms` | **`937.7 GB/s`** |
| `16.0 MiB` | Infinity Cache (`32 MB`) | `2.30 ms` | **`932.9 GB/s`** |
| `32.0 MiB` | Infinity Cache Edge (`32 MB`) | `2.28 ms` | **`943.8 GB/s`** |
| `64.0 MiB` | IC Spillover Transition | `2.82 ms` | `761.2 GB/s` |
| `128.0 MiB` | **GDDR6 Streaming Ceiling** | `8.56 ms` | **`250.9 – 253.2 GB/s`** |
| `256.0 MiB` | **GDDR6 Streaming Ceiling** | `8.55 ms` | **`251.2 – 254.6 GB/s`** |

- **Empirical GDDR6 Streaming Ceiling (Stock MCLK):** **`~251–255 GB/s`** (`87.2%–88.4%` of theoretical `288 GB/s`).
  - Therefore, `[GROUND_TRUTH §3 #1]`'s **75%–85% of measured streaming ceiling** target is **`190–217 GB/s` stock** (rising toward `~202–230 GB/s` after Lever 5 GDDR6 OC).
- **Measured PCIe 4.0 x8 H2D (`1.0 GiB` `HOST_CACHED` GTT → VRAM, 4-region `vkCmdCopyBuffer` scatter):** **`75.6 ms` → `14.21 GB/s`** (**+13.7% faster** than our `12.5 GB/s` conservative model!).

### 2.2 Live Mesa 26.3.1 RADV ACO `gfx1102` ISA Audit (`VK_KHR_pipeline_executable_properties`)

| Shader | Wave Size | VGPRs (Pre-Sched) | Spilled VGPRs | Scratch | LDS | Waves/SIMD | Key Emitted ISA | Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `lora_down_a.comp` | Wave32 | **`64`** (`6`) | **`0`** | **`0 B`** | **`0 B`** | **`16`** | `s_clause=1`, zero atomics | **PASS** |
| `fused_qkv_lora16.comp` (`M=1..4` + `r=16` LoRA) | Wave32 | **`64`** (`30`) | **`0`** | **`0 B`** | **`0 B`** | **`16`** | `s_clause=6`, `global_load_b128=1`, `v_pk_mul_f16=16`, `SMEM=16` | **PASS** |
| `gddr6_roofline.comp` | Wave64 | **`24`** (`14`) | **`0`** | **`0 B`** | **`0 B`** | **`32`** | `s_clause=1`, `global_load_b128=2` | **PASS** |

- **Initial Prototype Throughput (`fused_qkv_lora16.comp`, `N=5120, K=2304`, 48 layers = 1 full token of QKV):**
  - `M = 1`: **`2.262 ms`** (`47.1 µs/layer`, `160.0 GB/s` effective = `63.5%` of measured `252 GB/s` ceiling).
  - `M = 3` (weight-amortized): **`4.393 ms`** (`91.5 µs/layer` — `1.94×` cost for `3` tokens = `1.55×` per-token speedup).
  - **Actionable Phase 1 Kernel Optimization Discovered:** ACO emitted `v_dot2 = 0` because `dot(vec2(wv), vec2(x))` widened to FP32 `v_fma_f32` (`722` VALU instructions). Switching to `f16vec2` `fma` / `GL_EXT_shader_dot_product` (`v_dot2_f32_f16`) + K-unrolling `2×` is expected to lift `M=1` straight into the **`200–220 GB/s` (`80%–87%`)** target band.

### 2.3 Exhaustive `16 × 256` `(e2m1 × e4m3)` Hardware Numeric Gate (`phase0/shaders/e2m1_exhaustive_test.comp`)

| Rescaling Method | `NaN`/`INF` Count (`/ 4,096`) | FTZ / Accuracy Errors | Verdict |
| :--- | :---: | :---: | :--- |
| **BANNED:** FP16 `(e4m3 * 16384.0) * h_denorm` (`DEAD_ENDS #18`) | **`1,760 / 4,096` (`43.0%`!)** | — | **FAIL — Live Silicon Proof of `DEAD_ENDS #18`** |
| **LOCKED (Option 1):** Split `2^7 × 2^7` FP16 (`(h_denorm * 128.0) * (e4m3 * 128.0)`) | **`0`** | **`0`** (`0x0200 * 128 = 0x1c00 = 2^-8` exact!) | **PASS — Mesa RADV preserves FP16 denorms by default!** |
| **LOCKED (Option 2):** FP32 rescale `(float(h_denorm) * 16384.0) * s` | **`0`** | **`0`** | **PASS** |

---

## 3. Ryzen 5 5600X DDR4 Roofline & Cold NVFP4 Expert `M_break` (`phase0/avx2_mbreak_probe.cpp`)

### 3.1 Measured DDR4 Read Ceiling (`128 MiB` Buffer > `32 MiB` L3)
- **5 physical cores (Cores 1–5, NO SMT):** **`39.09 GB/s`** (**97.7%** of theoretical `40 GB/s` dual-channel DDR4!)
- **6 threads (SMT):** `37.20 GB/s` (`-4.8%`)
- **10 threads (SMT):** `37.29 GB/s` (`-4.6%`)
- **Empirical Confirmation of `DEAD_ENDS #29`:** 5 physical cores with NO SMT strictly maximizes DDR4 throughput while leaving Core 0 free for coordinator/`io_uring`/KWin.

### 3.2 Cold NVFP4 SwiGLU Expert `M`-Sweep (5-Core No-SMT `vpshufb`, 16 Cold Copies = `68.4 MiB` > L3)
Reference: `4.273 MiB` PCIe 4.0 x8 H2D @ measured **`14.21 GB/s`** (`315.3 µs`) + `35 µs` launch = **`350.3 µs`**. *(Prototype used 4 B FP32 scales = `5.97 MiB`/expert; production 1 B `e4m3` scales = `4.273 MiB` will be ~20%–28% faster at `M=1..4`.)*

| Batch `M` | 5-Core No-SMT AVX2 (`µs/expert`) | Effective GFLOPs/s | Winner vs. Measured `350.3 µs` PCIe H2D |
| :---: | :---: | :---: | :--- |
| **`M = 1`** | **`235.6 µs`** *(~`165–180 µs` w/ 1B `e4m3`)* | `67.6` | **CPU WINS (`1.49×`–`2.1×`)** |
| **`M = 2`** | **`235.2 µs`** | `135.4` | **CPU WINS (Zero marginal cost!)** |
| **`M = 3`** | **`225.2 µs`** | `212.1` | **CPU WINS (Prompt-Lookup `M=3` is free!)** |
| **`M = 4`** | **`247.9 µs`** | `257.0` | **CPU WINS (`M_reg = 4` sweet spot!)** |
| **`M = 6`** | `448.0 µs` *(2nd `M_reg=4` pass!)* | `213.3` | **GPU / PCIe WINS** |
| **`M = 8`** | `472.7 µs` | `269.5` | **GPU / PCIe WINS** |
| **`M = 12`** | `674.6 µs` | **`283.3`** | **GPU / PCIe WINS** |
| **`M = 16`** | `907.3 µs` | **`280.8`** | **GPU / PCIe WINS** |

- **Empirical Lock:** `M_reg = 4` register tiling creates a crisp cliff between **`M = 4` (`247.9 µs`)** and **`M = 6` (`448.0 µs`)**, locking empirical register-only **`M_break(NVFP4) = 4`** against this machine's fast `14.21 GB/s` PCIe 4.0 x8 link! Peak sustained 5-core Zen 3 AVX2 throughput is **`283.3 GFLOPs/s`** (dead-center of Battle #3's predicted `250–310 GFLOPs/s`).

---

## 4. `O_DIRECT` Bounce-Pipe & Single DRAM-Less NVMe Contention (`phase0/phase0_runner.cpp`)

### 4.1 Live Proof of `DEAD_ENDS #46` (Linux Kernel `7.3.6-3-cachyos`)
- `io_uring_register_buffers(4 KiB vkMapMemory GTT)`: **`ret = -14 (-EFAULT / Bad address)`**
- `io_uring_register_buffers(4 KiB vkMapMemory ReBAR)`: **`ret = -14 (-EFAULT / Bad address)`**
- **Confirmed:** Direct `IORING_OP_READ_FIXED` into `vkMapMemory` hard-fails `-EFAULT` on BOTH GTT and ReBAR — the `64 MiB` CPU-only `MAP_HUGETLB` bounce slice is strictly mandatory.

### 4.2 Pipelined `.kvc` Cartridge Restore (`1.0 GiB` Cold `O_DIRECT` → `64 MiB` Bounce → `128 MiB` `HOST_CACHED` GTT → 4-Region VRAM Scatter)

| Mode | `1.0 GiB` Time | Throughput | Projected `1.95 GiB` 264k `.kvc` | `Cached` Δ | `Dirty` Δ | `SwapFree` Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Serial `64 MiB` | `587.0 ms` | `1.83 GB/s` | `1.145 s` | `+1,136 KiB` | `-8,944 KiB` | `0 KiB` |
| **Pipelined `8 MiB`** | **`423.8 ms`** | **`2.53 GB/s`** | **`0.826 s`** (**`~280×`** faster than 264k prefill) | **`+112 KiB`** | **`-100 KiB`** | **`0 KiB`** |
| **Pipelined `4 MiB`** | **`424.5 ms`** | **`2.53 GB/s`** | **`0.828 s`** | **`+112 KiB`** | **`+96 KiB`** | **`0 KiB`** |

- **Edge Case #2 Proven:** Sub-chunking `64 MiB` into `4–8 MiB` pipelined stages delivers **+38.3% real speedup** (`1.83 → 2.53 GB/s`), saturating the underlying DRAM-less SM2261XT x2 NVMe ceiling with **`~0` page-cache/swap drift** (`112 KiB << 16 MiB` gate!).

### 4.3 Live Single-NVMe Contention Proof (DRAM-Less NVMe HoL Blocking — Battle #6 Gate 0.6)

| Workload (`O_DIRECT` `io_uring` on `/home` DRAM-less NVMe) | `p50` | `p95` | `p99` |
| :--- | :---: | :---: | :---: |
| Single `4.273 MiB` NVFP4 Cold Expert Read | **`1.90 ms`** | **`2.90 ms`** | **`3.07 ms`** |
| DiskANN 10-Hop Random `4 KiB` Proxy (**IDLE NVMe**) | `0.58 ms` | `0.65 ms` | `0.69 ms` |
| DiskANN 10-Hop Random `4 KiB` Proxy (**CONCURRENT QD=4 `4.273 MiB` Experts**) | **`17.71 ms`** | **`26.05 ms`** | **`27.00 ms`** |

- **Decisive Empirical Confirmation of Battle #6:** On this machine's real DRAM-less NVMe, concurrent `4.273 MiB` Wayland cold-expert streaming amplifies a 10-hop `4 KiB` DiskANN query by **`39×`** (`0.69 ms → 27.00 ms` p99!), shattering both `[GROUND_TRUTH §3 #2]`'s `<10%` idle gap and KDE Wayland's `16.6 ms` 60 Hz frame budget on every single query.
- **Extra Operational Finding:** Because single `4.273 MiB` NVMe reads take `1.90–3.07 ms` on this DRAM-less drive (slower than the `0.9–1.3 ms` datasheet estimate), **Headless TTY (`0%` NVMe)** and **Two-Mode Core Locking (`0×` 3-pass NVMe re-reads)** + **opt-in `ResSkip`** on Wayland have **~2× higher real-world ROI** than originally modeled!

---

## 5. Remaining Phase 0 Items Before Engine Phase 1 Bring-Up
1. **Host Config (2 min, requires `sudo`):** Add `/etc/security/limits.d/99-inkling.conf` (`memlock unlimited`) so `IORING_OP_READ_FIXED` registers the full `6–10 GiB` pool, and reserve `vm.nr_hugepages=3072` (Wayland) / `5455` (Headless).
2. **Attention Kernel Gate (`Gate 0.4`):** Build & audit `FlashDecode_SplitK` (`S=64`, bit-planed `3 × uvec4`) and the `Bc = 32` Prefill FA-2 (`64×32` vs. `128×32`) live ACO A/B shaders.
3. **Thermal & Clock Soak (`Gate 0.1`):** Sweep GDDR6 `1124 → 1200 MHz` (`2,250 → 2,400 MHz` effective) via `LACT` (since `ppfeaturemask=0xfff7ffff` already has safe OD enabled!) with 15-min SHA-256 burn-in + 1-hr `y-cruncher VT3` on DDR4.

---

## 6. Gate 0.7 Live Execution Results (2026-12-03 — `gate07_gpu_probe`, `avx2_mbreak_v2`, `rebar_coherency_probe`)

### 6.1 `fused_qkv_lora16_v2.comp` (`v_pk_fma_f16` + 4 Rows/Wave32 — **PASS `>= 200 GB/s`**)
- **Live ACO ISA (`VK_KHR_pipeline_executable_properties`):** `VGPRs = 64` (`Pre-Sched = 47`), `Spilled = 0`, `Scratch = 0 B`, `LDS = 0 B`, **`16 waves/SIMD`**, `s_clause = 16`, `global_load_b128 = 5`, `v_pk_fma_f16 = 35`, `VOPD = 8`.
- **Cold GDDR6 (`90.5 MiB` weight pool >> `32 MiB` IC, 48 layers, hardware timestamps):**
  - **`M = 1`:** **`1.737 ms` (`36.2 µs/layer` ≤ `38 µs` gate) → `208.3 GB/s` effective = `82.7%` of measured `252 GB/s` GDDR6 ceiling (PASS!)**
  - `M = 2`: `3.018 ms` (`62.9 µs/layer`) | `M = 3`: `3.975 ms` (`82.8 µs/layer`) | `M = 4`: `4.798 ms` (`100.0 µs/layer`). *(Phase 1 note: split `M > 1` rows across separate WGs to push `M = 3` from `82.8 → <= 55 µs/layer`.)*

### 6.2 Live `gfx1102` System-Coherency & `clockARB()` Hardware Discoveries (`rebar_coherency_probe.cpp`)
- **`clockARB()` 20-Bit Wrap Trap (`DEAD_ENDS #58`):** Live ACO compiled `clockARB()` to `hwreg(HW_REG_SHADER_CYCLES, 0, 20)` (wraps every `~420 µs`, hanging `t < next_t` loops!). Switched to **`clockRealtimeEXT()`** (`s_sendmsg_rtn_b64 MSG_RTN_GET_REALTIME`, true 64-bit `100 MHz` monotonic counter).
- **Mandatory `VK_AMD_device_coherent_memory` for `M_REBAR` (`DEAD_ENDS #59`):**

| Vulkan Memory Type | GPU Seen (`77`) | `gpu_us` (CPU wait `500 µs`) | Total `wakeup_after_set` (incl. `vkWaitForFences`) | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| `MemType[2]` GTT WC (`0x6`) | `77` | `994–2,451 µs` | `738.9–1,988.7 µs` | **FAIL (Stale L2)** |
| `MemType[3]` ReBAR DL+HV+HC (`0x7`) | `77` | `1,130–1,345 µs` | `671.8–878.7 µs` | **FAIL (Stale L2)** |
| `MemType[5]` GTT CACHED (`0xe`) | `0–77` | `1,479–5,109 µs` | `1,031–4,653.4 µs` | **FAIL (Stale L2 Hang)** |
| **`MemType[8]` GTT WC + `AMD_UC` (`0xc6`)** | **`77`** | **`245–474 µs`** | **`15.5–15.7 µs`** (`<2 µs` GPU!) | **PASS** |
| **`MemType[9]` ReBAR + `AMD_UC` (`0xc7`)** | **`77`** | **`460–484 µs`** | **`25.1–25.7 µs`** | **PASS** |
| **`MemType[10]` GTT CACHED + `AMD_UC` (`0xce`)** | **`77`** | **`451–477 µs`** | **`13.6–14.5 µs`** (`<2 µs` GPU!) | **PASS (Fastest!)** |

### 6.3 Path A1 (`prewarm_ic.comp`) — **EMPIRICALLY FALSIFIED (`DEAD_ENDS #60`)**
- `prewarm_ic.comp` live ACO ISA: `VGPRs = 16`, `LDS = 0`, `Scratch = 0`, `32 waves/SIMD` (**PASS**).
- `15.08 MB` `L+1` QKV cold baseline: **`79.1 µs` (`190.7 GB/s`)** vs. 100%-HOT IC ceiling: **`68.7 µs` (`219.6 GB/s`)** → **Max physical save = `+10.4 to +14.0 µs` (`<< +50 µs` gate!)**. RADV `SHADER_WRITE → SHADER_READ` barrier did NOT flush IC (`L+1 = 65.1–65.8 µs`), confirming IC persistence, but the VALU ceiling (`219.6 GB/s`) leaves insufficient headroom to justify Path A1.

### 6.4 True `1B e4m3` NVFP4 (`4.273 MiB`), Pure Vector AVX2 MXFP8 (`7.832 MiB`) & Live Path B Falsification (`avx2_mbreak_v2.cpp`)
- **True `4.273 MiB` `1B e4m3` NVFP4 (5c No-SMT):** Flat **`244.2 / 254.7 / 266.1 / 293.8 µs`** across `M = 1..4` (ALL beat `350.3 µs` PCIe H2D), jumping to `510.5 µs` at `M = 6` → **`M_break(NVFP4) = 4` locked**.
- **True `7.832 MiB` MXFP8 (pure branchless vector AVX2, zero LUTs, zero FP32 denormal traps on `0x05/0x03`):** Cut from `674.5 µs` (scalar LUT) down to flat **`341.8 / 341.4 / 367.8 / 350.1 µs`** across `M = 1..4` (ALL beat `612.9 µs` PCIe H2D by `1.75×–1.80×`), jumping to `795.5 µs` at `M = 6` → **`M_break(MXFP8) = 4` locked**.
- **Live Path B Multi-Miss IMC Contention (`5c AVX2` ‖ `GTT memcpy + Vulkan PCIe H2D`):**
  - `K = 2` NVFP4 (`1+1`): Pure CPU **`635.9 µs`** vs. Path B `793.4 µs` → **Pure CPU wins (`-24.8%`)**
  - `K = 3` NVFP4 (`2+1`): Pure CPU **`744.4 µs`** vs. Path B `839.0 µs` → **Pure CPU wins (`-12.7%`)**
  - `K = 4` NVFP4 (`3+1`): Pure CPU `1,076.2 µs` vs. Path B `914.6 µs` (`+15.0%`, `<1%` of layers)
  - **`K = 8` MXFP8 (`6+2`, L20–23):** Pure CPU **`2,461.2 µs`** vs. Path B `4,453.5 µs` → **Pure CPU crushes Path B by `-80.9%` (`DEAD_ENDS #53` proven live!)**.

---

## 7. Gate 0.4 Live Attention Kernel Suite Results (`gate04_attention_probe` + `gate04_v3_probe`, 2026-12-03)

All shaders compiled with `glslangValidator -V --target-env vulkan1.3` and audited live via `VK_KHR_pipeline_executable_properties` + Vulkan 1.3 `requiredSubgroupSize = 32` (`VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`) on Mesa `26.3.1` RADV ACO (`gfx1102`, `maxComputeSharedMemorySize = 65,536 B`).

### 7.1 Gate 0.4A — 264,192-Token 8-Global-Visit Split-KV Decode (`1.691 GB` Cold GDDR6 Read, `3,072 B/page` `K3/V3`, `0` LDS, `0` Scratch)

| Kernel Variant | Layout & Math | VGPRs (`Pre`) / Waves | Spills / Scratch / LDS | `S` (WGs) | 8-Visit Latency (`ms/visit`) | Effective GDDR6 GB/s (% of `252`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `flash_decode_splitk_tq3` (`v1`) | Bit-planed 1-bit `decode_lm3` + `96×` DPP `subgroupAdd` | `64 (60)` / `16` | `0 / 0 B / 0 B` | `64` (`512`) | `29.636 ms` (`3.705 ms/v`) | `57.05 GB/s` (`22.6%`) | **FAIL (VALU Wall `#61`)** |
| `flash_decode_splitk_tq3_v2` (`v2`) | K-token-major (`0` `subgroupAdd`) + pair-packed `ds_bpermute` LUT + FP32 FMA | `64 (48)` / `16` | `0 / 0 B / 0 B` | `64` (`512`) | `10.622 ms` (`1.328 ms/v`) | `159.18 GB/s` (`63.2%`) | Intermediate (`+2.79×`) |
| **`flash_decode_splitk_tq3_v3` (`v3`, LOCKED)** | **Same `3,072 B/page` + SMEM `s_load_b128` Q + `72× v_pk_fmac_f16` + batched `ds_bpermute`** | **`64 (59)` / `16`** | **`0 / 0 B / 0 B`** | **`64` (`512`)** | **`8.501 ms` (`1.063 ms/v`)** | **`198.91 GB/s` (`78.9%`)** | **PASS (`>= 190 GB/s`)** |
| **`flash_decode_splitk_tq3_v3` (`v3`, `S=128`)** | **Same `v3` kernel @ `1,024` WGs (full `16` waves/SIMD32)** | **`64 (59)` / `16`** | **`0 / 0 B / 0 B`** | **`128` (`1,024`)** | **`7.924 ms` (`0.991 ms/v`)** | **`213.38 GB/s` (`84.7%`)** | **PASS (Top of Band!)** |

- **Zero Waterfall Verified:** `v_readfirstlane = 1` (prolog integer division only; `0` in inner loop), `0` `NaN`/`INF`, exact parity between `v2` (`ML0 = (-26.1090, 3403.37)`) and `v3` (`ML0 = (-26.1091, 3403.37)`).
- **Exact Footprint Preserved:** Pair-packed `3 × uvec4` (`p0/p1` = `64 × 4`-bit mag pairs, `p2` = `128` sign bits) is identically **`3.000` bits/elem (`3,072 B/page`, `1.591 GiB` @ `264k`)** with `0 B` LDS (`ds_bpermute_b32` runs on the LDS unit with `0 B` allocated).

### 7.2 Gate 0.4B — `Bc = 32` Prefill FA-2 A/B (`64×32` L0-Q vs. `128×32` LDS-Q, `Q_sub = 256 / 512`, `kv_len = 16,384`, `24` Q Heads)

| Kernel Variant | VGPRs (`Pre`) / Waves | Spills / Scratch | LDS Size | `Q_sub=256` (`51.54` GFLOPs) | `Q_sub=512` (`103.08` GFLOPs) | Parity vs. `v1` (`256²` rand) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prefill_fa2_128x32` (`v1`) | — | — | `66.5 KiB` (`>64`) | **CRASH (`SIGFPE` in RADV ACO!)** | — | — | **FAIL (`DEAD_ENDS #62`)** |
| `prefill_fa2_64x32` (`v1` portable) | `160 (147)` / `6` | `0 / 0 B` | `21.0 KiB` | `16.086 ms` (`3.20 TFLOPS`) | — | Reference (`0 NaN`) | Baseline |
| `prefill_fa2_64x32_mllds` (portable `s_lds` + vec128) | `256 (125)` / `4` | `0 / 0 B` | `22.0 KiB` | `11.841 ms` (`4.35 TFLOPS`) | — | `max_diff = 0.000000` | `+156.4%` `s_lds` tax (`#63`) |
| `prefill_fa2_64x32_inreg` (`v2`, unrolled `kd`) | `160 (137)` / `6` | `0 / 0 B` | `13.0 KiB` | `4.618 ms` (`11.16 TFLOPS`) | — | `max_diff = 0.000031` | `2.56×` over `s_lds` |
| **`prefill_fa2_64x32_v3_l0q` (LOCKED WINNER)** | **`160 (130)` / `6`** | **`0 / 0 B`** | **`13.0 KiB`** | **`4.482 ms` (`11.50 TFLOPS`)** | **`8.649 ms` (`11.92 TFLOPS`)** | **`max_diff = 0.000031`** | **PASS (`3.59×` vs `v1`, `<=28 ms` WL)** |
| `prefill_fa2_64x32_v4` (`k+v` 2-bar, `ml_lds`) | `224 (115)` / `4` | `0 / 0 B` | `22.0 KiB` | `4.818 ms` (`10.70 TFLOPS`) | `8.865 ms` (`11.63 TFLOPS`) | `max_diff = 0.000031` | LDS caps waves `6→4` |
| `prefill_fa2_64x32_v3_ldsq` (`64×32` LDS-Q) | `256 (129)` / `4` | `0 / 0 B` | `30.0 KiB` | `4.893 ms` (`10.53 TFLOPS`) | `8.882 ms` (`11.60 TFLOPS`) | `max_diff = 0.000031` | Slower (`-9.2%`) |
| `prefill_fa2_128x32_v3_ldsq` (`128×32` LDS-Q) | `256 (129)` / `4` | `0 / 0 B` | `51.0 KiB` | `6.217 ms` (`8.29 TFLOPS`) | `9.073 ms` (`11.36 TFLOPS`) | `max_diff = 0.000031` | **LOSES (`-38.7%` @ `Q_sub=256` `#62`)** |

- **Verified ACO `gfx1102` Wave32 `coopmat<float, 16, 16, Accumulator>` Lane Map:** Live ACO dump + non-uniform random causal+bias parity (`max_abs_diff = 0.000031`, `0 NaN`) proves element `i (0..7)` in lane `l (0..31)` is **`row = 2*i + (l >> 4)`**, **`col = l & 15`**.
- **Portable `s_lds` O-Rescale Audit:** Cost `+156.4%` (`11.841 ms` vs. `4.618 ms`, `2.56×` slower — far exceeding the `10%` swap threshold). Eliminated completely via in-register `o_acc[j][i] *= alpha` (`v_mul_f32`) + 16-lane half-wave `subgroupShuffleXor(1,2,4,8)` softmax.
- **Wayland TDR Headroom:** `Br = 64 × Bc = 32` L0-Q runs worst-case tail `Q_sub = 256, kv_len = 16,384` in **`4.482 ms/submit`** (`6.2×` below `28 ms` TDR cap) and `Q_sub = 512` in **`8.649 ms/submit`** (`3.2×` below `28 ms` cap).

---

## 8. Phase 0.8 Live Qwen4-35B-A3B Silicon Probes & Gate 0.8D Sign-Off (2026-12-04)

### 8.1 Storage Topology & Probe 0.8A — `layers.1` Engram (`QD=16`) vs. `1.691 MiB` Expert NVMe Contention (`phase0/qwen4_engram_nvme_probe.cpp`)
- **Live Btrfs Pool (`lsblk` + `btrfs filesystem df /home`):** `nvme0n1p2` (`234.5G` X15 Lite SSD 256GB) and `nvme1n1` (`465.8G` Netac NVMe SSD 500GB) are pooled into a **single multi-device Btrfs `Data, single` volume** (`total=593.46 GiB`, `used=563.76 GiB`, `~128 GiB` free; no separate mountpoint for physical 2-NVMe isolation).
- **12 GiB Steady-State (`O_DIRECT` + `chattr +C` + `IORING_OP_READ_FIXED` under stock `ulimit -l = 8,192 KiB`):**
  - Single `1.691 MiB` (`1,773,568 B = 433 × 4 KiB`) Qwen4 Expert IDLE: **`p50 = 1,290.2 µs`** | `p95 = 4,007.3 µs` | `p99 = 6,146.5 µs` (`2 GiB` smoke: `p50 = 1,283.4 µs`, `p95 = 1,425.7 µs`)
  - Engram `QD=16 × 4 KiB` IDLE (`12 GiB`): **`p50 = 305.0 µs`** | `p95 = 420.3 µs` | `p99 = 498.2 µs` (fits Layer 0 overlap; post-init hot SLC: `197.4 µs`; `2 GiB` smoke: `554.9 µs`)
  - Engram `QD=16 || BG Experts (QD=2 × 1.691 MiB)`: **`p50 = 3,750.9 µs` (`3.75 ms`)** | `p95 = 5,129.1 µs` | `p99 = 5,915.9 µs` (**> 3 ms contention wall**)
  - Engram `QD=16 || BG Experts (QD=4 × 1.691 MiB)`: **`p50 = 6,172.9 µs` (`6.17 ms`)** | `p95 = 7,323.7 µs` | `p99 = 8,398.1 µs`
- **Decision Locked:** Primary mode = **Headless TTY 0-Disk-Expert Hybrid Precision** (hot `4.5-bpw` VRAM + cold `3.5-bpw` RAM = `0` disk experts at `264k`), isolating `layers.1` Engram on an idle Btrfs pool without splitting `nvme0n1`/`nvme1n1`.

### 8.2 Probe 0.8B & Gate 0.8D-CPU — 5-Core No-SMT Zen 3 AVX2 `M`-Sweep (`2048×512`)
Reference PCIe 4.0 x8 H2D (`1.691 MiB @ 14.21 GB/s + 35 µs launch`) = **`159.8 µs`**.

| Batch `M` | `4.5-bpw` NVFP4 (`1,773,568 B`, `0.8B`) | `3.5-bpw` `Q3_SYM_E4M3` (`1,384,448 B`, `0.8D-CPU`) | `3.5-bpw` GFLOPs/s | Verdict vs. `159.8 µs` PCIe |
| :---: | :---: | :---: | :---: | :---: |
| **`M = 1`** | `112.2–115.5 µs` | **`74.9 µs`** (`70.3–79.7`) | `84.0` | **CPU WINS (`<= 120 µs` PASS)** |
| **`M = 2`** | `84.9–102.0 µs` | **`83.6 µs`** (`79.6–90.0`) | `150.5` | **CPU WINS (`<= 120 µs` PASS)** |
| **`M = 3`** | `96.4–100.7 µs` | **`98.8 µs`** (`90.4–103.4`) | `191.1` | **CPU WINS (`<= 120 µs` PASS)** |
| **`M = 4`** | `95.3–100.0 µs` | **`108.1 µs`** (`97.2–111.7`) | `232.8` | **CPU WINS (`M_break = 4` LOCKED)** |
| `M = 5` | `173.5–202.6 µs` | `184.7 µs` | `170.3` | GPU/PCIe WINS |
| `M = 6` | `177.9–198.9 µs` | `190.6 µs` | `198.0` | GPU/PCIe WINS |

- **`Q3_SYM_E4M3` Audit (`phase0/qwen4_avx2_q3_probe.cpp`):** Zero-preserving dyadic codebook `{0.0, 0.25, 0.5625, 1.0}`, `0` inner-loop stack spills in `objdump`, `MXCSR = 0x1f80` (`DAZ=0, FTZ=0`), subnormal ratio `0.934 <= 1.05`, `FP64 max_abs_diff = 9.060e-7 <= 1e-4`, `mean_bias = -0.000000`, `SiLU cos = 0.988279 >= 0.985`.

### 8.3 Probe 0.8C — `10,240`-Expert Residency Projections (`CPU=100 µs`, `NVMe=1.29 ms`, `Engram=0.305 ms`, `GDDR6=208.3 GB/s`)
- **Headless 32k `4.5-bpw` `M=1`:** `3648/6386/206` slots, `1.5` SSD misses → **`69.2 tok/s`**
- **Headless 264k `4.5-bpw` `M=1`:** `2537/6386/1317` slots, `8.6` SSD misses → **`43.5 tok/s`** (`37.9` contended)
- **Headless 264k `3.5-bpw` `M=1`:** `3250/6990/0` slots, **`0` disk experts** → **`71.0 tok/s`**
- **Headless 264k `3.5-bpw` MTP4:** `2712/7528/0` slots, **`0` disk experts** → **`96.4 tok/s`**
- **Wayland 32k `3.5-bpw` `M=1`:** `3242/4242/2756` slots, `19.0` SSD misses → **`33.1 tok/s`** (`29.7` contended)

### 8.4 Gate 0.8D-IO — `QD=48/64` MTP Engram & `Q8_0_BLK32` Gather (`phase0/qwen4_engram_qd64_probe.cpp`)
- **Physical IOPS Roofline Proven (`12 GiB` span, `O_DIRECT` + `chattr +C` + `256 KiB READ_FIXED` under stock `ulimit -l = 8,192 KiB`):**
  - `QD=16`: `p50 = 583.9 µs` (`27.4k` IOPS)
  - **`0.8D-1a` (`M=3`, `QD=48`):** **`p50 = 1,329.3 µs` | `p99 = 1,884.8 µs`** (`36.1k` IOPS — **SOFT PASS `<= 1,500 µs`**; `~2.9%` exposed stall on MTP3)
  - **`0.8D-1b` (`M=4`, `QD=64`):** **`p50 = 1,691.5 µs` | `p99 = 2,217.1 µs`** (`37.8k` IOPS — pooled DRAM-less NVMe hits **`~37k` random 4 KiB IOPS ceiling**)
- **Functional/OS/Math:** `Q8_0_BLK32` (`136 B`/row, `30` rows/page) AVX2+F16C gather `max_abs_diff = 0.000e+00` (`gather p50 = 2.7–3.5 µs`), `Cached Δ = +9,504 KiB < 16 MiB`, `SwapFree Δ = 0`, `majflt = 0`.
- **Binding Mitigation:** Lock MTP Depth-2 (`M=3`) as default + **`256 MiB` host-RAM Zipfian `4 KiB`-page LRU cache** (`65,536` pages = `1.97M` hot `Q8_0_BLK32` rows; `<= 64 MiB` on Wayland) in `src/io/engram_io.cpp`.

### 8.5 Gate 0.8D-GPU — All 4 Live `gfx1102` ACO ISA & Performance Gates (`gate08d_isa_probe_main.cpp`, **ALL PASS**)
All production pipelines verified forced Wave32, `Spilled VGPRs = 0`, `Spilled SGPRs = 0`, `Scratch = 0 B`, `HW_REG_SHADER_CYCLES = 0`, `LDS <= 23.0 KiB << 64 KiB`:

| Gate / Kernel | VGPRs (`Pre`) / Waves | LDS | Live `gfx1102` Performance | Parity / Determinism | Verdict |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **0.8D-1 `gated_deltanet_decode`** | `64 (36)` / `16` | `0 B` | **`238.1 GB/s`** (`17.6 µs/L`) @ `M=1`; **`225.8 GB/s`** (`18.6 µs/L`) @ `M=4` | `max_o=2.80e-8`, **`0`-ULP exact** | **PASS** |
| **0.8D-1 `gated_deltanet_rollback_commit`** | `64 (32)` / `16` | `0 B` | **`0.529 ms`** across 30L (`237.7 GB/s`) | **`0`-ULP exact** (`a=1..3`) | **PASS** |
| **0.8D-2 `qsa_indexer_score_hist` (264k)** | `64 (56)` / `16` | `8.0 KiB` | **`222.0 GB/s`** (`39.9 µs/L <= 45`) | `100%` exact Top-512 | **PASS** |
| **0.8D-2 `qsa_indexer_top512_select`** | `64 (17)` / `16` | `11.0 KiB` | **`17.9 µs/L <= 20`** (`57.8 µs/L` combined) | `100%` exact incl. 66k zero-ties | **PASS** |
| **0.8D-3 `qsa_sparse_attn_nvfp4` (LDS)** | `64` / `16` | `4.0 KiB` | **`17.0 µs/L <= 25`** (`2.44×` vs L0); Reduce `1.3 µs/L`; `M=4 = 63.9 µs/L` | `max_abs=1.22e-4`, `0`-ULP repeat | **PASS** |
| **0.8D-4 `prefill_fa2_hd256` (`Br=64×Bc=32`)** | **`128 (124/128)` / `8`** | **`23.0 KiB`** | **`5.753 ms` (`11.85 TFLOPS >= 10.5`)** (`+30.5%` vs `32×32`, `+58.2%` vs `64×16`) | `max_abs=5.10e-5 <= 1e-4` | **PASS** |


---

## §9. Battle 1E Throughput, Dispatch, `SPEC_M` & Multi-Miss CPU Baseline (2026-12-09)
> **Source:** `docs/BATTLE_1E_REPORT.md` (`phase0/battle_1e/probe_1e0{1,2,3,4}_*` on live `marcryzen-llinus`, Mesa `26.3.1` RADV ACO, Vulkan `1.4.363`, Ryzen 5 5600X 5c No-SMT AVX2).

| Probe / Mechanism | Live Silicon Measurement (`marcryzen-llinus`) | Impact / Verdict |
| :--- | :--- | :--- |
| **1E-01 Static CB Record** | `CB_HEADLESS_M1=0.17–0.25 ms`, `M_VERIFY=0.11–0.15 ms`, `MTP_DRAFT=0.005 ms`, `ROLLBACK=0.0005 ms` (ALL templates currently re-record per step) | Static CB replay saves `0.11–0.25 ms/step` |
| **1E-01 `HL_32K` / `HL_264K` Baseline** | `HL_32K`: `M=1` `27.8–28.8 tok/s` (`35.4 ms`), `M=2` `31.4–34.0 tok/s` (`58.5 ms`). `HL_264K`: `M=1` `26.6–26.9 tok/s` (`37.3 ms`, `gpu=15.6 ms`, `cpu=21.7 ms`, `267 misses/step`), `M=2` prose `32.6 tok/s` (`60.5 ms`) | Resolves `BATTLE-1E-00` (`17.09 ms` vs `22.41 ms` = `238` vs `269` misses/step; swap cliff spikes `cpu_moe` to `46–50 ms` if `VmSwap > 0`) |
| **1E-02 Barrier & Dispatch Tax** | `VkMemoryBarrier2` = **`1.238 µs/barrier`** (`142` fewer = `0.176 ms`); `162× grid=(1,1,1)` HC = **`1.392 ms`** → `81× grid=(32,1,1)` = **`0.067 ms`** (**`-1.325 ms`**); GDN `in_proj_z` fold (`30×`) = **`-0.482 ms`**; QSA `4*M` merge (`10×`) = **`-0.179 / -0.288 / -0.421 ms`** (`M=1/2/3`) | Total `743→601` + multi-WG HC saves **`1.986 ms/step`** (`M=1`) / **`~2.1–2.8 ms`** (`M=2`) |
| **1E-03 `SPEC_M ∈ {1,2,3}` ACO Gate** | `0` spills, `0 B` scratch, `64` VGPRs, `16` waves/SIMD, `0`-ULP exact (`max_diff=0.0`) across ALL `M=1..3`. `T(M)/T(1)`: `lm_head_q8` = **`1.074×` (`M=2`) / `1.265×` (`M=3`)** (vs current `2.020×`!); `dense_nvfp4` = `1.422× / 1.981×`; `moe_nvfp4` (`168E`) = **`1.171× / 1.362×`** | **PASS** for `SPEC_M=2` and `SPEC_M=3`; `lm_head_q8` `SPEC_M=2` alone saves `~1.98 ms/round` |
| **1E-04 Real 40L CPU Replay (`256` real tokens)** | **Unranked 1E:** `M=1` `19.51 ms` (`249.3` misses), `M=2` `31.82 ms` (`391.4`), `M=3` `42.84 ms` (`516.4`), `M=4` `53.23 ms` (`620.8`). **OptC-HQ3 1F (`2k 4.5 + 6k 3.5`):** `M=1` **`14.47 ms`** (`181.3`), `M=2` **`24.38 ms`** (`295.7`), `M=3` **`33.33 ms`** (`399.3`), `M=4` **`41.20 ms`** (`487.8`) | OptC-HQ3 saves **`-5.04 ms`** (`M=1`) / **`-7.44 ms`** (`M=2`); **`2,000` `4.5-bpw` RAM slots add `0 ms` DDR4 tax** (`-0.22` to `-0.37 ms` vs pure `3.5-bpw`) |
| **Silicon-Anchored Gates (`264k`)** | **1E (Unranked):** `M=1 >= 28.0 tok/s`, `M=2 >= 32.0 tok/s` (`40 tok/s` physically impossible on unranked ERT). **1F (OptC-HQ3 + 1E):** `M=1 >= 34.0 tok/s`, `M=2 >= 40.0 tok/s` | Lock `M=2 >= 40.0 tok/s` strictly to **1E + 1F combined** |

---

## §10. Milestone 1F Empirical Residency, KLD & Thermal Control (2026-12-15)

### 10.1 Option C-HQ3 Slot Allocation & Live Throughput (`ert_manifest_option_c_hq3.json`)
- **Headless `264k` Residency (`10,240` experts, `0` disk):** `512` `L0–L1` PINNED VRAM (`4.5-bpw`) + `1,696` `L2–L39` ranked VRAM (`4.5-bpw`) + `2,000` `4.5-bpw` RAM (all cold `L38–L39` exit-boundary experts + top interior OOD/hot experts) + `6,032` `3.5-bpw` RAM = **`11.09 GiB`** dual-format `UringPool` (`0` disk misses, `0` swap).
- **Wayland `32k` Ranked RAM Residency:** `512/512` `L38–L39` resident at `4.5-bpw` (`0` disk misses on `L38–L39`), overall `LOC_DISK_ONLY` miss rate **`1.77%`** (vs `~45%` unranked).
- **Live Headless `264k` `M=2` (LACT-cooled, `49–56 °C` junction):**
  - `m1e_passed` baseline (`oracle_baseline_m1e_m2.json`): `40.50 tok/s` (`CV = 0.26%`), `avg_step_ms = 38.71 ms`, `pure_gpu_ms = 15.70 ms`, `gpu_wait_ms = 22.85 ms`, `interior_vram_hit = 12.17%`.
  - Option C-HQ3 Static (`ram_4p5_budget = 2000`): median **`57.15 tok/s`** (`57.42` peak), `gpu_wait_ms = 9.11 ms` (`-13.74 ms`), `interior_vram_hit = 58.95%`, `0` disk misses, `0` swap, `hygiene_all_ok = true`.

### 10.2 Full 5-Slice `ALL5` KLD (`N = 1,213`, Engram ON, vs `bf16_ref.q4logits`)
| Configuration | Mean KLD | `p99` KLD | `max` KLD | `Top-1%` | `in_dist` | `ood` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1e_passed` (Unranked) | `0.15298` | `1.367` | `3.354` | `85.16%` | — | — |
| **Option C-HQ3 Static** | **`0.12885 ± 0.00703`** (`-0.02413` / `-15.8%`) | **`1.18571`** (`-0.181`) | **`3.0650`** (`-0.289`) | **`86.73%`** (`+1.57 pp`) | **`0.0929`** | **`0.1551`** |

Every individual slice improved over `m1e_passed`.

### 10.3 Permanent Thermal / Clock Law & DRAM-Less NVMe Engram FTL Finding
- **RX 7600 Thermal & LACT Law (PERMANENT):** The RX 7600 (`gfx1102`) MUST stay under `lactd` management (`45–56 °C` junction) with LACT-safe oracle flags (`--allow-high --no-require-max-mclk`). Stopping `lactd` or forcing `profile_peak` disables the custom fan/voltage curve and drives junction temperatures to `96–99 °C` thermal throttling — permanently banned.
- **DRAM-Less NVMe Engram FTL Noise:** On back-to-back cold subprocess launches (`14×` `11 GiB` `.q4k` loads), async `engram_l1_poll_wait.comp` stalls bill `+2.5–3.5 ms` into `pure_gpu_ms` on 1–2 outlier trials (`CV > 2.0%`), whereas `--no-engram` locks `pure_gpu_ms` to `0.019%–0.109% CV` and `gpu_wait_ms` to `0.54% CV`. Mitigated in `q4_oracle_harness.py` via `--inter-trial-sleep <sec>` (NVMe SLC/FTL drain) and `--no-engram --kld-with-engram` (tight timing CV while keeping Stage 1/2 KLD strictly Engram-ON).

---

## §11. Milestone 1G Empirical Baseline: `vpmaddubsw` CPU MoE + Planar `Q8_0_BLK32` Dense8 + `4/6+MSE` (2026-12-16)

### 11.1 AVX2 `vpmaddubsw` (`Q8_0_BLK16`) CPU MoE (`--cpu-moe-int8`)
- **Cross-Batch `0-ULP` Parity:** Exhaustive audit across all 7 non-empty `token_mask` subsets (`0b001..0b111`, `MC ∈ {1, 2, 3}`, outlier activations) verified strict **`memcmp == 0`** vs. `MC=1` for both `NVFP4_4_5BPW` and `Q3_SYM_E4M3`; `M=4` falls back `0-ULP` to FP32.
- **Cold DDR4 5c WorkerPool Speedups:** `NVFP4_4_5BPW` `M=1` `73.9 → 50.2 µs` (`1.47×`, `35.3 GB/s`), `M=2` `84.5 → 67.6 µs` (`1.25×`); `Q3_SYM_E4M3` `M=1` `80.4 → 59.4 µs` (`1.36×`), `M=2` `95.3 → 72.4 µs` (`1.32×`).
- **Legacy NVFP4 `.q4k` (`HL 264k M=2`):** **`65.11 tok/s`** median (`ALL5` KLD `0.12619`).

### 11.2 Planar `Q8_0_BLK32` Full Dense8 GPU Stack + Fused `hc_wup_combine_q8`
- **All 19 Q8 Pipelines (`SPEC_M ∈ {1,2,3}` + `hc_wup_combine_q8` `SPEC_M ∈ {0..3}`):** Wave32, `64 VGPR` (`16 waves/SIMD32`), `0 B` LDS, `0/0` spills, `0 B` scratch, `0` `HW_REG_SHADER_CYCLES`.
- **Fused `hc_wup_combine_q8.comp`:** Collapses 81× HC `W_up` + 4-stream combine (`764 → 683` dispatches/step, `-81` serial barriers), `cos = 1.0000000`, `max_abs <= 3.58e-7`, `4.4 / 6.3 / 8.1 µs` (`M=1/2/3`).
- **Dense8 VRAM/GTT Reserve:** Reserving `640 MiB` TTM headroom (`+32 MiB` scratch budget, exact `mtp_vram_budget`) prevents silent AMDGPU GTT eviction when `has_mtp == false` (`M=1` has no idle MTP BOs to absorb spikes).

### 11.3 Non-Destructive Repack (`qwen4_35b_a3b_dense8_4o6.q4k`) & Full `ALL5` HQ-3 PASS
- **Repack Specs:** `32.518 GiB` total (`PINNED_STATIC = 2,377.21 MiB` Q8_0_BLK32, `MTP_HEAD = 462.54 MiB` NVFP4 + `4/6+MSE`, `slab_4p5 = 16.914 GiB` 9-pt `4/6+MSE`, `slab_3p5 = 11.883 GiB` 7-pt MSE, `nocow=1`, `0` unmatched keys).
- **Full 5-Slice `ALL5` KLD (`N = 1,213`, `HL 264k`, Engram ON, `--cpu-moe-int8` vs `bf16_ref.q4logits`):**

| Candidate | Trunk GiB | Mean KLD ± SE | p95 | p99 | Top-1 % | `in_dist` | `ood` | HQ-3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `UD-IQ4_XS` | 19.10 | `0.05070 ± 0.00265` | 0.2005 | 0.4277 | 90.27% | 0.0403 | 0.0583 | **PASS** |
| `Hybrid_OptC_HQ3_m1f_ALL5` | 17.80 | `0.12885 ± 0.00703` | 0.5098 | 1.1857 | 86.73% | 0.0929 | 0.1551 | FAIL |
| **`Hybrid_OptC_HQ3_m1g_s3_dense8_4o6_ALL5`** | **17.80** | **`0.06351 ± 0.00438`** (`-50.7%`) | **0.2468** | **0.5449** | **89.28%** | **0.0522** | **0.0718** | **PASS** |

---

## §12. Phase 2A Prefill Kernel Rooflines & 4-Path PCIe H2D Probe (2026-12-17)

### 12.1 Live 4-Path PCIe 4.0 x8 H2D Probe (`phase0/qwen4_h2d_paths_probe` — Stock RADV vs. `RADV_EXPERIMENTAL=transfer_queue`)
- **Queue Discovery:** Stock Mesa 26.3.1 RADV exposes no transfer-only queue (`dedicated_sdma = 0`). Setting **`RADV_EXPERIMENTAL=transfer_queue`** exposes a true dedicated SDMA engine (**`compute_qf = 1, sdma_qf = 3, dedicated_sdma = 1`**).

| H2D Path (RX 7600 PCIe 4.0 x8 + Zen 3 32 MiB L3) | Stock RADV Solo | `RADV_EXPERIMENTAL=transfer_queue` Solo | Concurrent w/ Heavy GDDR6 Compute | Compute Slowdown | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Path 2 (LOCKED):** `MemType[5]` HOST_CACHED GTT ping-pong (`<= 11.0 MiB`/half, 1–2T `memcpy`) + SDMA | `~13.5 GB/s` | **`13.94 GB/s`** | **`8.98 GB/s`** (`0` mismatches) | **`+4.7%`** | **LOCKED WINNER** (zero new allocators, fits Zen 3 L3) |
| Path 2 (`>= 22–32 MiB`/half, L3-spilling) | — | `8.49–10.37 GB/s` | — | — | **REJECTED (`DEAD_ENDS #75`, `-39%` L3 spill)** |
| Path 3: `MemType[3]` ReBAR WC direct CPU write | — | — | Contends w/ GDDR6 | `+10.7%` | **REJECTED (`DEAD_ENDS #75`)** |
| Path 4: `VK_EXT_external_memory_host` `USERPTR` | — | — | Capped by `7.27 GiB` TTM GTT | — | **REJECTED (`DEAD_ENDS #75`)** |

### 12.2 Phase 2A Prefill Kernel Rooflines (`test_2a_prefill_core_kernels` & `test_2a_qsa_prefill_parity`, `gfx1102`)
- **WMMA Prefill GEMMs (`Wave32`, `0/0` spills, `0 B` scratch, `cyc = 0`, `STRIDE_U32 = 18`, `E_lds` aliased):**
  - `prefill_q8_wmma` (`96` VGPR, `10` waves, `9.00 KiB` LDS): **`13.63 TF` warm / `12.10 TF` cold** (`112 MiB` rotation, `[8192, 2048] M=512`); `prefill_q8_wmma_m32` (`80` VGPR, `12` waves, `7.00 KiB` LDS) for `N <= 256` (`W_down`).
  - `prefill_nvfp4_wmma` (`112` VGPR, `9` waves, `9.00 KiB` LDS): **`13.86–13.94 TF` cold** (`[2048, 512] M=128`); `prefill_nvfp4_wmma_m32` (`80` VGPR, `12` waves, `7.00 KiB` LDS) + fused `GATHER_X` & `SCATTER_ADD`.
  - `prefill_q3_wmma` (`128` VGPR, `8` waves, `9.00 KiB` LDS): **`12.73 TF` cold** (`[2048, 512] M=128`); `prefill_q3_wmma_m32` (`80` VGPR, `12` waves, `7.00 KiB` LDS).
  - `prefill_fp16_gemm` (Wave32 FP16 WMMA, `80` VGPR, `12` waves, `7.00 KiB` LDS, `v_wmma = 4`): Router `[256, 2048]` `3.09 ms → 0.25 ms` (`12×` speedup).
- **Chunkwise `C=32` FP32 WY Gated DeltaNet (`gdn_prefill_wy32`):** `64` VGPR, `34` SGPR, `16` waves, `21.00 KiB` LDS (`K_STRIDE=33`, `UT_STRIDE=33`, `0`-way bank conflicts, hoisted `exp` decay), `0/0` spills; `rel_rmse <= 5e-5`, `cos >= 0.999999`, `0` NaN under extreme mixed decay (`alpha ∈ [1e-4, 0.99999]`); isolated `B=2048` `9.43 → 7.95 ms` (`-15.7%`, `B=512` `2.45 → 1.97 ms`, `-19.4%`).
- **Fused HyperConnection (`hc_prefill_ops`):** `64` VGPR, `22` SGPR, `16` waves, `1.00 KiB` LDS, `0/0` spills; register-resident `xv_reg[8]` + separate `inj_out_addr` fuses `post_hc` `ADD_MIXER | NORM_AND_INJ` (`-40` dispatches/chunk, `-2.56 GiB` VRAM reads/chunk).
- **Slice 4B Prefill Speed Pass (`PENDING HEADLESS TTY SIGN-OFF`):** Async QD=64 `io_uring` next-chunk Engram (`memcmp == 0` at `2,307` & `4,096` incl. `EOS=248044`), deep `189.4 MiB` (`14 × 8 = 112` slots) Elastic-safe cold-expert SDMA prefetch ring with 4-bank GTT/CB pipelining & RAM-backed Elastic restore (`overlap == 0`).
- **Unaliased `153.3 MiB` `264k` Cold-GDDR6 QSA Prefill (`4,124/4,128` physical pages touched):**
  - `kv_len = 4k`: Indexer `0.72 ms`, Sparse `Q_sub = 128` `2.36 ms` / `Q_sub = 256` `3.80 ms` (`79.5 GB/s`), 10L `B = 2,048` subtotal = `363.9 ms`.
  - `kv_len = 32k`: Indexer `0.92 ms`, Sparse `Q_sub = 128` `1.92 ms` / `Q_sub = 256` `3.88 ms` (`77.8 GB/s`), 10L `B = 2,048` subtotal = `387.0 ms`.
  - `kv_len = 264k`: Indexer `5.86 ms`, Sparse `Q_sub = 128` `2.01 ms` / `Q_sub = 256` `3.91 ms` (`77.2 GB/s`), 10L `B = 2,048` subtotal = `784.6 ms` (`<= 28 ms` Wayland TDR PASS).

## Decode Slice 11B — desktop measurements

- [Detailed results](../../docs/DECODE_SLICE_11B.md). The 8,630-shadow slice planner gives 12,146 / 11,784 / 11,592 MiB at budgets 2,000 / 1,024 / 512. The 362 MiB planned reduction at 1,024 still needs live RSS and swap measurement.
- Adaptive neural and mixed PLD joint errors 0.00054 / 0.00087 at 200k draws each, zero allocations. Slice A 1,211/1,211. Padded full-vocab LM M4 regressed from 3.115 to 3.592 ms with paired M2, so production retains the Slice 11A kernels.

## Decode Slice 12 — desktop, 2026-12-23

- [Measurements and acceptance decisions](../../docs/DECODE_SLICE_12.md). At 110k the ten-layer indexer took 439.16 → 322.38 µs for M3 and 585.83 → 407.01 µs for M4. At 264k it took 1061.39 → 763.70 and 1385.98 → 938.77 µs. Scores and Top-512 matched byte for byte.
- Exact Top-64 on dispersed M4 data measured 33.60 and 46.88 µs in separate desktop runs. Compact CPU proposal processing measured 0.309 µs vs 537.09 µs full, excluding GPU work. Mixed compact joint error was 0.00055 over 200k draws with zero allocations.
- Shared-expert 2+2 with independent precision decisions failed CPU parity for both weight formats. Only synchronized execution is enabled. The 72.88 tok/s warm result and zero sampled swap were Slice 11B results at effective budget 512. Live Slice 12 results remain pending.
