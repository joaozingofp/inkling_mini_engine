# Qwen4-35B-A3B on RX 7600 (`gfx1102`) + Ryzen 5 5600X — Phase 1 Implementation Plan

> **Status:** LOCKED FINAL (v1.1 — Phase 1 Tech Lead `@judge-verifier`, reconciled from `@algo-hacker` (#7), `@systems-io-eng` (#8), `@kernel-architect` (#9), all 8 BLOCKING + 4 MINOR audit findings from `@silicon-redteamer` (#11, sign-off #13), plus 5 pre-Gate-0.8D targeted patches from `@coordinator` (#16)).
> **Immutable Anchors:** `.agents/context/GROUND_TRUTH.md`, `.agents/context/EMPIRICAL_BASELINE.md`, `.agents/context/DEAD_ENDS.md` (`#1–#63`, all non-`[INKLING-ONLY]` hardware/OS/ISA laws enforced), Live Phase 0.8A/B/C telemetry (`phase0/qwen4_{engram_nvme_probe,avx2_probe,residency_sim}`), and `docs/archive/IMPLEMENTATION_PLAN_inkling2mini.md` (archived intact for structural/ABI rigor).
> **Non-Negotiable Scope Rule:** Zero re-litigation of locked Qwen4-35B-A3B architectural decisions or `DEAD_ENDS.md #1–#63`. Zero overlapping file ownership across the 5 Phase 1 roles.

---

## 0. Live Hardware Anchors, Directory Tree, 5-Role Ownership & CMake Policy

### 0.1 Locked Empirical Silicon Constants (`marcryzen-llinus`, 2026-12-04 — Phase 0.4/0.7/0.8A–C)
All budgets, allocators, pre-flight checks, and exit gates anchor to live telemetry on `marcryzen-llinus` (CachyOS Linux `7.3.6-3-cachyos`, Mesa `26.3.1` RADV ACO, Vulkan `1.4.363`, RX 7600 `gfx1102`, Ryzen 5 5600X 6C/12T no iGPU, `15.55 GiB` usable DDR4, multi-device Btrfs `Data,single` pool across `nvme0n1p2` X15 Lite 234.5G + `nvme1n1` Netac NV3000 465.8G = `~701G` total / `~128G` free, no second mountpoint):

| Hardware / Phase 0.8 Parameter | Locked Live Value | Engineering Rule |
| :--- | :--- | :--- |
| **VRAM (`sysfs`)** | **`7.984 GiB`** (`8,176 MiB` = `8,573,157,376 B`) | Single Bidirectional `2 MiB` BDA Arena clamped to `floor_2MiB(sysfs_vram - os_reserve - fixed)`: `6,354 MiB` HL M=1 / `5,644 MiB` HL MTP4 / `4,462 MiB` WL 32k (`#38, #52`). |
| **GTT (`sysfs`)** | **`7.775 GiB`** (`7,961 MiB` = `8,347,820,032 B`) | Vulkan GTT strictly `128 MiB` `GTT_STAGING` (`MemType[5]`) + `2 MiB` `M_REBAR` (`MemType[10]`/`[8]`) = **`130 MiB` (`1.633% <= 2.0%`)**. Never import the `5.5–10.6 GiB` CPU `MAP_HUGETLB` pool into Vulkan (`#19`). |
| **Usable DDR4** | **`15.55 GiB`** (`15,922 MiB` = `16,304,336 KiB`) | Headless 264k MTP4 cold 3.5-bpw payload `10.091 GiB` actual KV (`10.526 GiB` conservative KV envelope), `>= 2.80 GiB` free headroom (`3.24 GiB` actual KV); `SwapFree` Δ `== 0 KiB` (`#26`). |
| **GDDR6 Streaming Ceiling** | **`251–255 GB/s`** stock (`252 GB/s` ref) | Proven `v_pk_fma_f16` NVFP4 GEMV = **`208.3 GB/s`** (`82.7%` of ceiling); decode kernels target `>= 180–200 GB/s`. |
| **PCIe 4.0 x8 H2D** | **`14.21 GB/s`** (4-region `vkCmdCopyBuffer`) | `1.691 MiB` (`1,773,568 B`) NVFP4 H2D + `35 µs` launch = **`159.8 µs`** reference ceiling. |
| **Probe 0.8B (5c No-SMT AVX2)** | `M=1: 112.2–115.5 µs` \| `M=2: 84.9–102.0 µs`<br>`M=3: 96.4–100.7 µs` \| `M=4: 95.3–100.0 µs`<br>`M=5: 173.5–202.6 µs` \| `M=6: 177.9–198.9 µs` | **`M_break = 4` locked** (`251.8–264.1 GFLOPs/s`, Cores 1–5 No-SMT; Core 0 coord `#29`). Path B multi-miss co-scheduling permanently disabled (`#53`). |
| **Probe 0.8A (12 GiB Btrfs `O_DIRECT` `chattr +C`)** | Expert `1.691 MiB` IDLE: `p50=1290.2 \| p95=4007.3 \| p99=6146.5 µs`<br>Engram `QD=16` IDLE: **`p50=305.0 \| p95=420.3 \| p99=498.2 µs`**<br>Engram `QD=16 \|\| BG QD=2`: `p50=3750.9 \| p99=5915.9 µs`<br>Engram `QD=16 \|\| BG QD=4`: `p50=6172.9 \| p99=8398.1 µs` | **Primary Mode = Headless 0-Disk-Expert Hybrid Precision** (hot VRAM 4.5-bpw + cold RAM 3.5-bpw = **0 disk experts** → isolates `layers.1` Engram on an idle Btrfs pool at `305 µs` p50, hidden behind Layer 0 + L1 DeltaNet!). |
| **Probe 0.8C (Projected Decode)** | HL 32k 4.5bpw M=1: `69.2 tok/s` (`1.5` SSD)<br>HL 264k 4.5bpw M=1: `43.5 tok/s` (`8.6` SSD)<br>**HL 264k 3.5bpw M=1: `71.0 tok/s` (`0` disk)**<br>**HL 264k 3.5bpw MTP4: `96.4 tok/s` (`0` disk)**<br>WL 32k 3.5bpw M=1: `33.1 tok/s` (`29.7` cont.) | Validates Hybrid 4.5-bpw VRAM + 3.5-bpw RAM + 1-layer MTP4 (`~2.25` avg accepted → `3.25` eff tok/step) as the primary architecture and Wayland 32k (`4 × 10`-layer submits `<= 12 ms` + opt-in `ResSkip`) as secondary interactive mode. |
| **OS Limits & `io_uring`** | Stock `ulimit -l = 8,192 KiB` (`8 MiB`) | `SQPOLL=off`, `SINGLE_ISSUER \| DEFER_TASKRUN` (`#27`). Under stock `ulimit -l`, `ring_engram` (`256 KiB`) + `ring_bulk` (**`6 MiB` = 3-stage `2 MiB`** `READ_FIXED`) total `~6,528 KiB < 8,192 KiB` (zero-sudo compliant; **NEVER `mlock()`** THP fallback when `RLIMIT_MEMLOCK < pool_bytes`). Configured host (`>= 12 GiB` memlock) registers full `1 GiB` slices & scales `.kvc` v2 to 3-stage `8 MiB` `READ_FIXED`. |
| **GPU Clock & ReBAR Coherency** | **`clockRealtimeEXT()`** (`100 MHz`, `10 ns`/tick)<br>**`MemType[10]` `0xce`** (`AMD_UC` → `[8]` `0xc6`) | **BAN `clockARB()`** (`HW_REG_SHADER_CYCLES` 20-bit wrap `#58`). `DEVICE_COHERENT_BIT_AMD \| DEVICE_UNCACHED_BIT_AMD` strictly on `2 MiB` `M_REBAR` (`<2 µs` GPU wakeup); **NEVER** on `128 MiB` `GTT_STAGING` (`MemType[5]` `0x0e` `#59`). Single-WG Wave-0 Lane-0 polling ONLY (`#56`). |
| **VGPR / LDS / ACO Tooling** | `128 KB` VGPR/SIMD (`1,024` VGPRs), `64 KiB` max LDS/WG (`128 KiB`/WGP), `DenormPreserve 16` | Live **`VK_KHR_pipeline_executable_properties`** ACO ISA audit on every pipeline (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0` `#1, #52, #62`). |

### 0.2 Target Model Invariants — Qwen4-35B-A3B (Locked)
- **Topology:** `40` unlooped layers = `10 × [3 Gated DeltaNet (L % 4 ∈ {0, 1, 2}) + 1 QSA (L % 4 == 3)]`.
- **Dimensions:** `hidden_dim = 2,048`, `moe_inter = 512`, `vocab_size = 248,320`, `4`-stream HyperConnections (`X_L ∈ R^{4 × 2048}` FP32).
- **MoE:** `256` routed + `1` shared expert per layer → **`10,240` routed experts** (`3 × 2048 × 512 = 3,145,728` weights/expert), `top_k = 8`.
- **Gated DeltaNet (`30` layers):** `H_k = 16`, `H_v = 32`, `d_k = d_v = 128`, `mamba_ssm_dtype = "float32"` → `30 × 32 × 128 × 128 × 4 B = 60.000 MiB` (`+ 60.000 MiB` `S_work` double-buffer for `0`-ULP MTP4 rollback).
- **QSA (`10` layers):** `16` Q heads / `2` KV heads, `head_dim = 256`, **`qsa_rotary_dim = 64`** (partial RoPE on dims `[0..63]`, `0`-ULP unrotated passthrough on `[64..255]`), FP8 (`e4m3fn`) block-4 lightning indexer (`<= 66,048` blocks @ `264k`) selecting Top-512 blocks (`2,048` KV tokens) over native **NVFP4 KV** (`36 KiB` / 64-tok page).
- **`layers.1` Engram:** Key `layers.1.ple.ple_embedding.ngram_embedding` (`160,003,584` rows × `128` width, `8` bigram + `8` trigram deterministic hashes, `O_DIRECT` `.engram` v1 defaulting to **`Q8_0_BLK32`** `136 B`/row = `128 B` int8 + `4 × FP16` scales, `0 B` dead pad, `20.35 GiB`).
- **1-Layer MTP (Parameterized Depth):** Default **depth-2 draft (`M = 3` verify, `QD <= 48` Engram)** matching live Qwen4 MTP efficiency curves, with **depth-3 draft (`M = 4` verify, `QD <= 64` Engram)** as runtime A/B flag (`initial_m ∈ {1, 2, 3, 4}`) inside dedicated `<= 650 MiB` `MTP_HEAD` (bypassing `80 KiB` ERT via `SPEC_IS_MTP=1`) with `0`-ULP DeltaNet + Engram conv1d + QSA indexer tail + MTP state rollback.
- **Hybrid Quant Invariants (`HQ-1..HQ-5`):** Per-expert `format_id` (`0=NVFP4_4_5BPW`, `1=Q3_SYM_E4M3`) is immutable/sealed in `.q4k` + `Q4ErtEntry`; boundary layers **`L0, L1, L38, L39`** (`1,024` experts) are permanently sealed to native `4.5-bpw` NVFP4 (`PINNED_STATIC` hot VRAM residents — zero extra VRAM/DDR4, zero Layer 0/1 CPU contention during Engram I/O!); `Q3_SYM_E4M3` cold RAM buffers are **hard-forbidden** from ever being copied into the homogeneous `4.5-bpw` VRAM Arena; Milestone 1A enforces the 4-slice KLD/OOD shift gate (`in-dist <= 0.055`, `OOD <= 0.072`).

### 0.3 Master Directory Tree & Strict Zero-Overlap 5-Role File Ownership Matrix

| Role | Exclusive Owned Paths (No Other Role May Write) | Phase 1 Responsibility |
| :--- | :--- | :--- |
| **`@judge-verifier`** | `IMPLEMENTATION_PLAN_QWEN4.md`, `CMakeLists.txt`, `cmake/*`, `include/qwen4/*` | Root CMake, SPIR-V build rules, compiler flags, unified C++/GLSL-mirrored ABI headers (`static_assert` verified), CTest exit gates. |
| **`@systems-io-eng`** | `phase0/qwen4_engram_qd64_probe.cpp`, `phase0/qwen4_avx2_q3_probe.cpp`, `tools/q4_packer/*`, `src/runtime/*`, `src/io/*`, `src/cpu/*` | Gate 0.8D QD=48/64 Engram probe + AVX2 Q3 probe, `.q4k`/`.engram` packers & inspector, pre-flight, Vulkan init, BDA Arena, GTT staging, `M_REBAR`, `80 KiB` ERT, `1 GiB`-sliced `io_uring`, 5-core AVX2 (4.5 & 3.5-bpw), CPU QSA NVFP4 KV ref, async Engram I/O, 1C/1D schedulers, `.kvc` v2 I/O, parameterized MTP host orchestrator. |
| **`@kernel-architect`** | `shaders/*`, `src/gpu/pipelines/*` | Gate 0.8D 4 GPU probe shaders + `gate08d_isa_probe_main.cpp`, all GLSL `.glslh`/`.comp` kernels, `<= 5 ms` startup ACO self-tests, forced-Wave32 pipeline compiler, live `VK_KHR_pipeline_executable_properties` ISA auditor, pre-recorded CB builders. |
| **`@algo-hacker`** | `tools/oracle/*`, `tests/parity/*` | Real HF Qwen4-35B-A3B (`tiktoken` locked) + seeded stress Python FP64/FP32 M0 oracle, Milestone 1A 4-slice KLD/OOD gate, `.q4fx` golden & `.q4rtr` routing trace generators, packer manifest interface, all 1B/1C/1D C++ numerical parity & determinism test harnesses. |
| **`@silicon-redteamer`** | *(Strictly Read-Only — zero file writes)* | Plan hostile audit + independent Gate 0.8D / 1A / 1B / 1C / 1D gate audit (live ACO ISA dumps, `objdump` AVX2 audit, `sysfs`/`/proc/meminfo` logs, parity JSON reports). |

### 0.4 Root CMake, Compiler Flag Policy & CTest Targets (`CMakeLists.txt`, `cmake/Qwen4Options.cmake`, `cmake/Qwen4Shaders.cmake`)
- **Minimum CMake:** `3.24`, C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_STANDARD_REQUIRED ON`).
- **Global C++ Flags (`cmake/Qwen4Options.cmake`):**
  - `-Wall -Wextra -Werror -Wno-missing-field-initializers -O3 -march=znver3 -mavx2 -mfma -mf16c -msse4.2`
  - **Explicitly BANNED flags:** `-ffast-math`, `-Ofast`, `-ffinite-math-only`, `-funsafe-math-optimizations`, `-mdaz-ftz` (preserves IEEE `NaN`/`INF` checks, zero Zen 3 denormal traps, and `0`-ULP determinism `#18, #28, #45`).
- **Dependencies:** `Vulkan::Vulkan` (headers `>= 1.3.280`, runtime `1.4.363`), `PkgConfig::LIBURING` (`liburing >= 2.6`, live `2.15`), `Threads::Threads`, `glslangValidator`, `spirv-val`, `Python3` (`numpy`, `safetensors`, **`tiktoken`** required for real HF checkpoints).
- **SPIR-V Build Macro (`cmake/Qwen4Shaders.cmake`):**
  1. `glslangValidator -V --target-env vulkan1.3 -I ${CMAKE_SOURCE_DIR}/shaders/common <in.comp> -o <out.spv>`
  2. `spirv-val --target-env vulkan1.3 <out.spv>`
  - Outputs to `${CMAKE_BINARY_DIR}/shaders/*.spv` (injected via `QWEN4_SHADER_DIR`).
- **Libraries & Executables by Milestone:**
  - **Gate 0.8D:** `qwen4_engram_qd64_probe` (`phase0/`), `qwen4_avx2_q3_probe` (`phase0/`), `gate08d_isa_probe` (`src/gpu/pipelines/gate08d_isa_probe_main.cpp`)
  - **1A:** `qwen4_abi` (`INTERFACE`, `include/qwen4/`), `q4_packer`, `q4_inspect` (`tools/q4_packer/`)
  - **1B:** `qwen4_cpu`, `qwen4_io`, `qwen4_pipelines`, `qwen4_runtime`, `selftest_1b`, `test_quant_avx2_parity`, `test_q4_pack_roundtrip`, `test_engram_hash_cpu_parity`, `test_qsa_nvfp4_kv_cpu_parity`
  - **1C:** `test_slice_a_deltanet_engram_parity`, `test_slice_b_qsa_parity`
  - **1D:** `qwen4_decode` (`src/runtime/qwen4_cli_main.cpp`), `test_full_40layer_parity`, `test_mtp4_and_kvc_v2_parity`, `test_wayland_resskip_and_trace`
- **CTest Registration:** `ctest --output-on-failure -L <08D|1A|1B|1C|1D>` executes every milestone's compile, live ACO ISA, runtime telemetry, and numerical parity gates.

---

## 1. Unified Binary, Buffer & Shader ABI Contracts (`include/qwen4/` & `shaders/common/`)

Every structure below is **little-endian**, **zero-implicit-padding**, verified by C++ `static_assert(sizeof(...) == ...)` and `offsetof(...)`, and mirrored identically in GLSL `std430` (`shaders/common/qwen4_types.glslh`) and Python `struct` (`tools/oracle/`).

### 1.1 Exact Mathematical, Quantization & Numeric Contracts (`include/qwen4/oracle_abi.h`, `shaders/common/nvfp4_unpack.glslh`)

1. **Hot VRAM Native `4.5`-bpw NVFP4 (`e2m1` + `1 B e4m3fn` per 16 weights, `#18, #28`):**
   - `e2m1` nibble `n ∈ 0..15`: sign `bit 3`, magnitude `n & 7 ∈ {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`.
   - `e4m3fn` unsigned scale byte `b`: `(b & 0x7F) == 0x7F` masked strictly to `0.0f` (blocks NaN); `e == 0` → `m * 2^-9`; `e ∈ 1..15` → `(1 + m/8) * 2^(e-7)` (max `0x7E = 448.0f`).
   - **GPU Overflow/Denormal-Free Split-Scale Unpack (`DenormPreserve 16`, `#18`):**
     - `e2m1`: `h = ((n & 7u) << 9) | ((n & 8u) << 12)` → `unpackFloat2x16(h0 | (h1 << 16)) * f16vec2(1024.0)` (`2^10`, exact normal FP16 `±{0, 0.03125..0.375}`).
     - `e4m3fn` scale: `h_s = ((b & 0x7Fu) == 0x7Fu) ? 0u : ((b & 0x7Fu) << 7)` → `unpackFloat2x16(h_s0 | (h_s1 << 16)) * f16vec2(4096.0)` (`2^4`, max `448 × 16 = 7,168.0 << 65,504`; total factor `2^10 × 2^4 = 2^14 = 16,384`, zero FTZ on `0x0200` and all `e4m3` subnormals).
     - **Mandatory FP32 Scale-Apply Widening:** After accumulating the 16-element block dot `dot_f16` via `v_pk_fma_f16`, **ALWAYS widen to FP32 BEFORE multiplying by `scl_x16`**: `acc_f32 = fma(float(dot_f16), float(scl_x16), acc_f32)`. Never compute `dot_f16 * scl_x16` in FP16 (prevents `FP16_MAX = 65,504` overflow when `e4m3 = 448.0` → `scl_x16 = 7,168.0` and `|dot_f16| >= 9.14`).
     - `PINNED_STATIC` dense weights may store pre-scaled FP16 scales `float16_t(e4m3_val * 16.0f)` (`dtype = 4`, `FP16_PRESCALED_X16`) with the same FP32 widening rule.
   - **CPU Zen 3 AVX2:** `vpshufb` `2× e2m1` signed int8 LUT + `1 KiB` L1d normal-FP32 `E4M3_LUT[256]` (`0x7F`/`0xFF` → `0.0f`; zero FP32 subnormal traps `#28`).
2. **Cold RAM `3.5`-bpw `Q3_SYM_E4M3` (`3.0` bpw split-plane codes + `0.5` bpw block-16 `e4m3fn` scales):**
   - **Zero-Preserving Dyadic Codebook (`Q3_MAG_LUT[4]`):** Exact dyadic normal floats **`{0.0f, 0.25f, 0.5625f, 1.0f}`** (`0`, `1/4`, `9/16`, `1`) paired with 1-bit sign `q_hi ∈ {0: +, 1: -}` → 7 symmetric levels `{0.0, ±0.25, ±0.5625, ±1.0}` (exact `0.0` preservation eliminates positive DC bias on sparse experts and non-zero-mean `SiLU` `down_proj` activations: `+1.00 dB` SQNR = `16.51 dB`, zero DC bias, `cos(SiLU) = 0.98894`, zero denormals/NaNs).
   - **Offline Quantizer (from FP32 or native NVFP4):** For each 16-weight block `g`: `amax = max|w|`; `s_e4m3 = quantize_e4m3fn_unsigned(amax)` (`0x00` if `amax == 0`, clamped `<= 0x7E`, never `0x7F`). For each weight `w_i`: `r = (s_e4m3 == 0) ? 0.0f : (|w_i| / decode_e4m3fn(s_e4m3))`; `q_lo = argmin_{c∈0..3} |r - Q3_MAG_LUT[c]|` (thresholds **`{0.125f, 0.40625f, 0.78125f}`**); `q_hi = (q_lo == 0 || w_i >= 0.0f) ? 0 : 1` (canonical `+0.0f` for all zero-bin weights).
   - **Bit-Packing per 16-weight block:** `4 B q_lo` (4 weights/byte, `bits [2k+1:2k]` = 2-bit mag of weight `4b+k`, `k ∈ 0..3`) + `2 B q_hi` (8 weights/byte, `bit k` = sign of weight `8b+k`, `k ∈ 0..7`) + `1 B scl` (unsigned `e4m3fn`).
   - **Dequant Equation:** `w_hat = tensor_scale * decode_e4m3fn(scl[g]) * ((-1)^{q_hi} * Q3_MAG_LUT[q_lo])`.
   - **Zen 3 AVX2 Inner Loop (`M_reg = 4`, branchless, zero denormal traps `#28`):** Load `uint32_t q_lo` → extract 2-bit indices (`vpmovzxbd` + `vpsrlvd` + `vpand(3)`) → 1-cycle `vpermps(ymm_mag_lut, ymm_idx)` → expand `uint16_t q_hi` to sign-bit mask + `vxorps` → multiply by `vbroadcastss(E4M3_LUT[scl])` → `4 × vfmadd231ps` across `m = 0..3`.
3. **Signed FP8 `e4m3fn` (QSA Block-4 Indexer Only — Zero MXFP8 `e8m0`):**
   - GPU unpack under `DenormPreserve 16`: `h = ((b & 0x7Fu) == 0x7Fu) ? 0u : (((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))` → `unpackFloat2x16(...) * f16vec2(8.0)` (`w_norm = e4m3 / 32.0 ∈ [-14.0..+14.0]`; smallest subnormal `m=1` → `2^-14 = 0x0400` exact normal FP16!), accumulate block dot strictly in FP32, then apply `(dot_f32 * 32.0f) * float(k_idx_scl)`.
4. **Gated DeltaNet (`30` layers, `L % 4 ∈ {0, 1, 2}`, strictly FP32 `mamba_ssm_dtype = "float32"`):**
   - `(q_raw, k_raw, v_raw, z_t, a_t, b_t) = Proj(u_t)`; causal depthwise `conv1d` (`K_conv = 4`) + `SiLU` on `(q_raw, k_raw, v_raw)`.
   - L2-norm (`eps = 1e-6`): `k_t = k_conv / sqrt(‖k_conv‖_2^2 + eps)`, `q_t = (q_conv / sqrt(‖q_conv‖_2^2 + eps)) / sqrt(128.0f)` (GQA `h_k = h_v / (H_v / H_k)`).
   - Gates per head `h ∈ 0..31`: `softplus(x) = (x <= 20.0f) ? log1p(exp(x)) : x`; `alpha_t = exp(-exp(A_log[h]) * softplus(a_t[h] + dt_bias[h]))`; `beta_t = 1.0f / (1.0f + exp(-b_t[h]))`.
   - Delta rule (exact FP32 FMA order shared across decode & rollback via `deltanet_math.glslh`):
     `S_dec = alpha_t * S_{t-1}`; `v_pred = S_dec^T · k_t`; `delta = beta_t * (v_t - v_pred)`; `S_t[i,j] = fma(k_t[i], delta[j], S_dec[i,j])`; `o_t = S_t^T · q_t`; `y_t = RMSNorm(o_t; gamma, eps) ⊙ SiLU(z_t)`; `out_t = W_o · y_t`.
   - **`0`-ULP MTP Rollback (Parameterized `initial_m ∈ {1, 2, 3, 4}`, Zero `60 MiB` Copy, NEVER Invert Rank-1 Update):** Ping-pong `S_buf[0]` / `S_buf[1]` (`cur = gdn_state_buf_idx ∈ {0, 1}`). During `M = initial_m` verify (`M = 3` default depth-2; `M = 4` A/B depth-3), `S_buf[cur]` (`S_commit`), `conv_buf[cur]`, `engram_conv_buf[cur]`, and `qsa_idx_tail_buf[cur]` are **strictly read-only**; kernels write `cur ^ 1` (`work`) and save FP32 replay inputs for `m = 0..initial_m-2` (`<= 2.131 MiB` GDN + `2.836 MiB` conv + `15 KiB` QSA tail). After acceptance count `a ∈ {1 .. initial_m}`: if `a == initial_m`, host flips `cur ^= 1` (`0 µs`, `0 B` copy); if `a < initial_m`, `CB_GDN_ROLLBACK` (`mtp_commit_count = a`) replays strictly `m = 0..a-1` from untouched `cur` → `cur ^ 1` across all `30` GDN layers + `1` Engram conv + `10` QSA indexer tails + `1` MTP state using identical FP32 FMA order, then flips `cur ^= 1`. Guarantees **`memcmp == 0` (`0`-ULP)** vs `M = 1`.
5. **4-Stream HyperConnections (All 40 Layers, FP32 `X_L ∈ R^{4 × 2048}`):**
   - Entry: `X_0[s, :] = embed(tok_id)` for `s ∈ 0..3` (or HF `config.json` init).
   - For each sub-layer `F ∈ {Mixer_L, MoE_L}`: `X_hat[s] = RMSNorm(X[s]; eps)`; compute `(H_pre ∈ R^4, H_post ∈ R^4, H_res ∈ R^{4×4})` in FP32 (`SPEC_HC_MODE=0` standard `alpha*tanh(X_hat·W)+B`, `SPEC_HC_MODE=1` mHC `sigmoid` + 20-iter Sinkhorn-Knopp); fixed-order read-in `h_in = sum_{s=0}^3 H_pre[s]*X[s]`; `y = F(RMSNorm(h_in))`; fixed-order write-back `X_next[s] = sum_{j=0}^3 H_res[s,j]*X[j] + H_post[s]*y`.
   - Final collapse after Layer 39: `h_final = 0.25f * sum_{s=0}^3 X_40[s]` (or learned collapse weights per HF `config.json`) → `FinalRMSNorm` → Q8 LM Head (`V = 248,320`).
6. **`layers.1` Engram (`layers.1.ple.ple_embedding.ngram_embedding`, `160,003,584 × 128`):**
   - Deterministic 8 bigram + 8 trigram hashes over canonicalized `(c_{t-2}, c_{t-1}, c_t)` (`BOS = 0` for `t < 2`; canonical token IDs strictly from reference **`tiktoken`**):
     - `row_bi[k] = hash_base[k] + (((uint64_t(c_{t-1}) * hash_p1[k]) ^ (uint64_t(c_t) * hash_p2[k]) ^ hash_salt[k]) % hash_size[k])`, `k ∈ 0..7`.
     - `row_tri[k] = hash_base[8+k] + (((uint64_t(c_{t-2}) * hash_p1[8+k]) ^ (uint64_t(c_{t-1}) * hash_p2[8+k]) ^ (uint64_t(c_t) * hash_p3[k]) ^ hash_salt[8+k]) % hash_size[8+k])`, `k ∈ 0..7`.
     - Parameters embedded in `EngramFileHeader` (`sum(hash_size) == 160,003,584`, `100%` indices in `[0, 160,003,584)`).
   - Default **`Q8_0_BLK32`** row unpack (Core 0): each `136 B` row stores `int8 q[128]` + `float16_t scl[4]` (block-32 scales, `0 B` dead pad); for block `b ∈ 0..3`, `row_f32[32b + i] = float(q[32b + i]) * float(scl[b])` (offline quantizer: `scl[b] = fp16(amax_b / 127.0f)`, `q = clamp(round(x / scl[b]), -127, 127)`).
   - `M ∈ {1, 2, 3, 4}` dedup by `page_idx = row_idx / rows_per_4k_page` → `QD <= 16*M` (`<= 48` default `M=3`, `<= 64` A/B `M=4`) `READ_FIXED` 4 KiB pages → unpack into FP32 `m_rebar.engram_l1_rows[4][16][128]` (`32,768 B`; preserves full `Q8_0_BLK32`/BF16/FP16/NVFP4 fidelity!).
   - Layer-1 FP32 fusion: `e_t = concat(row_0..row_15) ∈ R^{2048}`; full-GPU `W_KV_eng [4096, 2048]` NVFP4 GEMV produces `(K_eng, V_eng)`; sequential 1-WG `m = 0..active_m-1` `engram_l1_gate_conv_fuse` computes `k_e = RMSNorm(K_eng[m])`, `q_e = RMSNorm(h_t[m])`, `alpha_e = sigmoid((q_e·k_e)/sqrt(2048.0f))`, `v_gated[m] = alpha_e * V_eng[m]`, causal `Conv1D_K4` (`engram_conv_buf[cur → cur^1]`, rollback-safe!), and adds `y_eng = SiLU(Conv1D_K4(RMSNorm(v_gated))) + v_gated` into Layer-1 residual.
7. **QSA (`10` layers, `L % 4 == 3`, `16Q/2KV`, `head_dim = 256`, `qsa_rotary_dim = 64` — ZERO TurboQuant/FWHT):**
   - **Partial RoPE (`qsa_rotary_dim = 64`):** Strictly `int32` position + `FP32` RoPE trig (`#6`, `inv_freq[p] = theta^(-2p/64.0)`, `p ∈ 0..31`) applied ONLY to dims `[0..63]`; dims **`[64..255]` pass through unrotated (`0`-ULP passthrough)** after optional QK-RMSNorm, before all `256` dims are quantized to native NVFP4 KV!
   - FP8 block-4 lightning indexer (`B = 4` toks/blk, `<= 66,048` blocks @ `264k`): `128 B` FP8 keys + `2 B` FP16 scale per block (`42` slabs = `84 MiB` across 10 layers; supports both pooled `1×d128` and `4×d32` max-over-token scoring via `SPEC_IDX_TOKENS_PER_BLK ∈ {1, 4}` in the exact same `128 B` cache line!). Sink + recent blocks forced to `+INF`; future tokens `t > pos_base + m` masked to `-INF`. Canonicalize `-0.0f → +0.0f` before monotonic float→`uint32` radix mapping.
   - Deterministic Top-512 tie-breaking: if `num_blocks <= 512`, keep all blocks (dense exact `<= 2,048` tok). Else select Top-512 maximizing `(score_blk[b], -b)` (**strictly lowest `block_id` wins ties**), then sort `B_sel[0..511]` in **ascending `block_id` order** before online-softmax reduction (`inv_sqrt_d = 0.0625f` FP32).
   - Native NVFP4 KV quantization (16-dim blocks): `s_e4m3 = quantize_e4m3fn_unsigned(max|x| / 6.0f)` (`0x00` if zero, `<= 0x7E`), `n_i = nearest_e2m1(x_i / decode_e4m3fn(s_e4m3))` (RNE).
   - **`0`-ULP Partial-Block Indexer Rollback:** Ping-pong `qsa_idx_tail_buf[2][10][4][128]` FP32 (`40 KiB`) + `qsa_idx_tail_replay[10][3][128]` FP32 (`15 KiB`) preserve exact pre-quantization FP32 `K_idx` for committed tokens inside partial block `b_start = pos_base >> 2` whenever `pos_base % 4 != 0`, enabling exact `0`-ULP block recomputation on MTP rejection (`a < initial_m`).
8. **1-Layer Parameterized MTP (`depth = 2` Default `M = 3`, `depth = 3` A/B `M = 4`) Execution & Acceptance Contract:**
   - Dedicated `MTP_HEAD` (`<= 650 MiB` outside BDA Arena): `W_eh` (`4.5 MiB`) + MTP dense (`~18 MiB`) + 1 shared expert (`1.69 MiB`) + FP16 router (`1.00 MiB`) + all `256` MTP routed experts at native `4.5-bpw` NVFP4 (`433.00 MiB` contiguous at `mtp_experts_base`) = `458.2 MiB` weights, PLUS dedicated MTP 1-layer state inside the remaining `191.8 MiB` (`158 MiB` if MTP layer is QSA @ 264k = `616.2 <= 650 MiB`, OR `4.25 MiB` ping-pong FP32 state if MTP layer is GDN = `462.5 <= 650 MiB`, selected by HF `config.json`).
   - `router_top8_ert_dispatch_q4` compiles with **`SPEC_IS_MTP = 1`** for the MTP layer: bypasses the `80 KiB` `Q4ErtTable` (zero OOB read at `layer_id == 40`), emits `vram_slot_idx = expert_id`, `has_cpu_misses = 0`, and passes `mtp_experts_base` as `arena_base` to `moe_nvfp4_*` (`0` ReBAR stalls during draft!).
   - Greedy (`temp == 0`): accept `y_{k+1}` (`k ∈ 0..depth-1`) iff `argmax_v Z_k[v] == y_{k+1}` (lowest `vocab_id` tie-break). Stochastic (`temp > 0`): deterministic per-position **Philox-4x32-10** keyed by `(session_seed, pos)`.
9. **Hybrid Quant Invariants (`HQ-1..HQ-5` — Mandatory Across Packer, Runtime & Oracle):**
   - **HQ-1 (Immutable Sealed Format):** Every expert carries an immutable `format_id` (`0 = NVFP4_4_5BPW`, `1 = Q3_SYM_E4M3`) in `Q4kExpertSlotEntry.sealed_format_id` and `Q4ErtEntry.word0[4]`. Boundary layers `L0, L1, L38, L39` (`1,024` experts) set `BOUNDARY_4P5_SEALED = 1` and `format_id = 0` permanently (`slab_3p5` omits them completely: `slab_3p5_expert_count = 9,216`).
   - **HQ-2 (Homogeneous `4.5-bpw` VRAM Guard):** `tier == LOC_VRAM_SLOT` implies `format_id == 0` ALWAYS. Copying a `Q3_SYM_E4M3` (`format_id == 1`) RAM slot into the VRAM Arena is **hard-forbidden** (`Q4Error::INVALID_PROMO_FORMAT`). Any VRAM promotion of an interior expert MUST source its native `4.5-bpw` image (`1,773,568 B`) from `.q4k` `slab_4p5` (`file_offset_4p5`), never from its `3.5-bpw` cold RAM buffer.
   - **HQ-3 (Boundary Pinning):** All `1,024` boundary experts (`L0, L1, L38, L39`) reside in Hot `4.5-bpw` VRAM as `PINNED_STATIC` across all profiles (`>= 2,076` hot slots available even at HL 264k MTP4 conservative floor → **0 extra VRAM, 0 extra DDR4, 0 disk experts at HL 264k**, and **0 CPU/NVMe misses on L0–L1** during the `layers.1` Engram async I/O window!). If any future profile demotes a boundary expert to RAM, it MUST occupy a `4.5-bpw` (`605`/slice) RAM slot (`format_id == 0`), never `3.5-bpw`.
   - **HQ-4 (Milestone 1A 4-Slice KLD/OOD Gate):** Before Milestone 1B begins, `tools/oracle/q4_kld_gate.py` MUST prove hybrid `4.5-bpw` (boundary + hot VRAM) + `3.5-bpw` (`Q3_SYM_E4M3` interior cold) against pure native `4.5-bpw` across 4 slices (`2` in-dist: prose + code; `2` OOD: math/symbolic + long-context retrieval): **`in-dist KLD <= 0.055`**, **`OOD KLD <= 0.072`**.
   - **HQ-5 (Zero Silent Re-Quantization):** No runtime path may silently downcast `4.5-bpw` to `3.5-bpw` or upcast `3.5-bpw` into VRAM; any format mismatch triggers a hard `Q4Error` abort.

### 1.2 `.q4k` v1 Hybrid Binary Format (`include/qwen4/q4k_format.h` — 4 KiB `O_DIRECT` + 64 KiB Planes)
All section offsets and sizes are exact multiples of `4,096 B`; all internal weight and scale sub-planes are `64 KiB`-aligned (`>= 128 B` `#16`).

- **Section 0 — `Q4kFileHeader` (Offset `0x0000`, `4,096 B`):**
  ```cpp
  struct alignas(64) Q4kFileHeader {
      char     magic[8];              // +0x000: "Q4K00001"
      uint16_t version_major;         // +0x008: 1
      uint16_t version_minor;         // +0x00A: 0
      uint32_t header_size;           // +0x00C: 4096
      uint32_t flags;                 // +0x010: bit0=HAS_3P5, bit1=HAS_4P5, bit2=HAS_MTP, bit3=SYNTHETIC, bit4=HAS_SHA256, bit5=FP16_DENSE_SCL
      uint32_t vocab_size;            // +0x014: 248320
      uint32_t hidden_dim;            // +0x018: 2048
      uint32_t moe_inter;             // +0x01C: 512
      uint32_t num_layers;            // +0x020: 40 (or 1 for 1C single-layer slices)
      uint32_t qsa_stride;            // +0x024: 4 (QSA at L % 4 == 3)
      uint32_t qsa_q_heads;           // +0x028: 16
      uint32_t qsa_kv_heads;          // +0x02C: 2
      uint32_t qsa_head_dim;          // +0x030: 256
      uint32_t qsa_rotary_dim;        // +0x034: 64 (partial RoPE [0..63], passthrough [64..255])
      uint32_t gdn_k_heads;           // +0x038: 16
      uint32_t gdn_v_heads;           // +0x03C: 32
      uint32_t gdn_head_dim;          // +0x040: 128
      uint32_t hyperconn_streams;     // +0x044: 4
      uint32_t experts_per_layer;     // +0x048: 256
      uint32_t top_k;                 // +0x04C: 8
      uint32_t mtp_depth_default;     // +0x050: 2 (M=3 default; runtime A/B supports 1..3 -> M=2..4)
      uint32_t engram_layer_id;       // +0x054: 1
      uint32_t slot_4p5_bytes;        // +0x058: 1773568 (0x1B1000 = 433 * 4096)
      uint32_t slot_3p5_bytes;        // +0x05C: 1384448 (0x152000 = 338 * 4096)
      uint32_t total_routed_experts;  // +0x060: 10240 (or 256 for 1L)
      uint32_t slab_3p5_expert_count; // +0x064: 9216 (L2..37 only; L0,L1,L38,L39 sealed 4.5-bpw HQ-3)
      uint32_t dense_tensor_count;    // +0x068
      uint32_t mtp_tensor_count;      // +0x06C
      uint64_t slot_index_offset;     // +0x070: 4096 (8 B-aligned, zero implicit padding)
      uint64_t slot_index_bytes;      // +0x078: 655360 (10240 * 64)
      uint64_t dense_manifest_offset; // +0x080: 659456
      uint64_t dense_manifest_bytes;  // +0x088: 4 KiB-padded (N * 64)
      uint64_t pinned_static_offset;  // +0x090: 4 KiB-aligned
      uint64_t pinned_static_bytes;   // +0x098: <= 1,447,034,880 (1,380 MiB)
      uint64_t mtp_head_offset;       // +0x0A0: 4 KiB-aligned
      uint64_t mtp_head_bytes;        // +0x0A8: <= 503,316,480 (480 MiB weights; 650 MiB VRAM incl. state)
      uint64_t embed_table_offset;    // +0x0B0: 4 KiB-aligned
      uint64_t embed_table_bytes;     // +0x0B8: <= 1,017,118,720 (970 MiB FP16 host RAM)
      uint64_t slab_4p5_offset;       // +0x0C0: 4 KiB-aligned
      uint64_t slab_4p5_bytes;        // +0x0C8: 10240 * 1773568 = 18,161,336,320 (16.914 GiB)
      uint64_t slab_3p5_offset;       // +0x0D0: 4 KiB-aligned
      uint64_t slab_3p5_bytes;        // +0x0D8: 9216 * 1384448 = 12,759,072,768 (11.883 GiB)
      uint8_t  model_sha256[32];      // +0x0E0: SHA-256 over Sections 3..7
      uint8_t  engram_sha256[32];     // +0x100: binds .q4k to .engram
      uint32_t header_crc32c;         // +0x120: CRC32C of bytes [0x000..0x120)
      uint8_t  reserved[3804];        // +0x124..0xFFF: zero-padded to exact 4,096 B
  };
  static_assert(sizeof(Q4kFileHeader) == 4096);
  static_assert(offsetof(Q4kFileHeader, qsa_rotary_dim) == 0x034);
  static_assert(offsetof(Q4kFileHeader, slot_index_offset) == 0x070);
  static_assert(offsetof(Q4kFileHeader, header_crc32c) == 0x120);
  ```
- **Section 1 — `Q4kExpertSlotEntry[10240]` (`64 B` each = `655,360 B = 160 × 4 KiB`):**
  `uint64_t file_offset_4p5 (+0x00)`, `uint64_t file_offset_3p5 (+0x08; 0 if BOUNDARY_4P5_SEALED)`, `uint32_t crc32c_4p5 (+0x10)`, `uint32_t crc32c_3p5 (+0x14; 0 if sealed 4.5)`, `uint16_t layer_id (+0x18)`, `uint16_t expert_id (+0x1A)`, `uint16_t imatrix_priority (+0x1C)`, `uint8_t flags (+0x1E: bit0=IS_QSA_LAYER, bit1=IMATRIX_PIN_CANDIDATE, bit2=BOUNDARY_4P5_SEALED)`, **`uint8_t sealed_format_id (+0x1F: immutable HQ-1 format: 0=NVFP4_4_5BPW for L0,L1,L38,L39; 1=Q3_SYM_E4M3 cold-RAM-eligible for L2..37)`**, `uint64_t reserved[4] (+0x20..+0x3F)`. `static_assert(sizeof(Q4kExpertSlotEntry) == 64); static_assert(offsetof(Q4kExpertSlotEntry, sealed_format_id) == 0x1F);`.
- **Section 2 — `Q4kDenseTensorDesc` (`64 B` each, 4 KiB-padded):**
  `uint32_t tensor_id (+0x00)`, `uint16_t layer_id (+0x04)`, `uint16_t sub_idx (+0x06)`, `uint8_t dtype (+0x08: 0=FP32, 1=FP16, 2=NVFP4_NIB, 3=E4M3_U8, 4=FP16_PRESCALED_X16, 5=Q8_0_INT8, 6=Q8_0_FP16SCL)`, `uint8_t residency (+0x09: 0=PINNED_STATIC, 1=MTP_HEAD, 2=HOST_RAM_EMBED)`, `uint16_t pad0 (+0x0A)`, `uint32_t dim0, dim1, dim2 (+0x0C..+0x17)`, `uint32_t pad1[2] (+0x18..+0x1F)`, `uint64_t section_rel_offset (+0x20)`, `uint64_t byte_size (+0x28)`, `uint32_t crc32c (+0x30)`, `uint32_t pad2 (+0x34)`, `uint64_t reserved (+0x38)`. `static_assert(sizeof(Q4kDenseTensorDesc) == 64)`.
- **Section 6 — Planar `Q4Nvfp4ExpertSlot` (Exact `1,773,568 B = 0x1B1000 = 433 × 4 KiB`, `605` slots / `1 GiB` slice):**

  | Offset (Hex / Dec) | Plane | Shape & Format | Size (B) | Row Stride | Align |
  | :--- | :--- | :--- | ---: | ---: | ---: |
  | `0x000000` (`0`) | `gate_nib` | `[512, 2048/2]` `e2m1` (`64 uvec4`/row) | `524,288` | `1,024 B` | `64 KiB` |
  | `0x080000` (`524,288`) | `up_nib` | `[512, 2048/2]` contiguous → `gate_up_nib[1024,1024]` | `524,288` | `1,024 B` | `64 KiB` |
  | `0x100000` (`1,048,576`) | `down_nib` | `[2048, 512/2]` `e2m1` (`16 uvec4`/row) | `524,288` | `256 B` | `64 KiB` |
  | `0x180000` (`1,572,864`) | `gate_scl` | `[512, 2048/16]` planar `1 B e4m3fn` | `65,536` | `128 B` | `64 KiB` |
  | `0x190000` (`1,638,400`) | `up_scl` | `[512, 2048/16]` contiguous → `gate_up_scl[1024,128]` | `65,536` | `128 B` | `64 KiB` |
  | `0x1A0000` (`1,703,936`) | `down_scl` | `[2048, 512/16]` planar `1 B e4m3fn` (`uint32`-aligned!) | `65,536` | `32 B` | `64 KiB` |
  | `0x1B0000` (`1,769,472`) | `meta_tail` | `float tensor_scale[3]`, `uint32_t fmt_id=0`, `uint32_t crc32c`, `pad[4076]` | `4,096` | — | `4 KiB` |
  | **Total** | | **`3×524,288 + 3×65,536 + 4,096`** | **`1,773,568`** | | **`433 × 4 KiB`** |

- **Section 7 — Planar `Q4Cold3p5ExpertSlot` (Exact `1,384,448 B = 0x152000 = 338 × 4 KiB`, `775` slots / `1 GiB` slice):**

  | Offset (Hex / Dec) | Plane | Shape & Format (`Q3_SYM_E4M3`, Zero-Preserving) | Size (B) | Row Stride | Align |
  | :--- | :--- | :--- | ---: | ---: | ---: |
  | `0x000000` (`0`) | `gate_qlo` | `[512, 2048/4]` 2-bit mag (`4` w/B) | `262,144` | `512 B` | `64 KiB` |
  | `0x040000` (`262,144`) | `up_qlo` | `[512, 2048/4]` contiguous → `gate_up_qlo[1024,512]` | `262,144` | `512 B` | `64 KiB` |
  | `0x080000` (`524,288`) | `down_qlo` | `[2048, 512/4]` 2-bit mag (`4` w/B) | `262,144` | `128 B` | `64 KiB` |
  | `0x0C0000` (`786,432`) | `gate_qhi` | `[512, 2048/8]` 1-bit sign (`8` w/B) | `131,072` | `256 B` | `64 KiB` |
  | `0x0E0000` (`917,504`) | `up_qhi` | `[512, 2048/8]` contiguous → `gate_up_qhi[1024,256]` | `131,072` | `256 B` | `64 KiB` |
  | `0x100000` (`1,048,576`) | `down_qhi` | `[2048, 512/8]` 1-bit sign (`8` w/B) | `131,072` | `64 B` | `64 KiB` |
  | `0x120000` (`1,179,648`) | `gate_scl` | `[512, 2048/16]` planar `1 B e4m3fn` | `65,536` | `128 B` | `64 KiB` |
  | `0x130000` (`1,245,184`) | `up_scl` | `[512, 2048/16]` contiguous → `gate_up_scl[1024,128]` | `65,536` | `128 B` | `64 KiB` |
  | `0x140000` (`1,310,720`) | `down_scl` | `[2048, 512/16]` planar `1 B e4m3fn` | `65,536` | `32 B` | `64 KiB` |
  | `0x150000` (`1,376,256`) | `meta_tail` | `float tensor_scale[3]`, `float mag_lut[4]={0,0.25,0.5625,1.0}`, `uint32_t fmt_id=1`, `uint32_t crc32c`, `pad[8156]` | `8,192` | — | `4 KiB` |
  | **Total** | | **`3×(262,144+131,072+65,536) + 8,192`** | **`1,384,448`** | | **`338 × 4 KiB`** |

- **Total Dual-Slab `.q4k` Disk Size:** `~31.56 GiB` (`16.914 GiB` `slab_4p5` + `11.883 GiB` interior `slab_3p5` + `~2.76 GiB` dense/MTP/embed; fits alongside `20.35 GiB` default `Q8_0_BLK32` `.engram` + `~1.65 GiB` `.kvc` v2 = **`~53.56 GiB << 128 GiB`** free Btrfs).

### 1.3 `.engram` v1 `O_DIRECT` File Format (`include/qwen4/engram_format.h`)
- **Zero Cross-Page Split Reads Invariant:** Every row lives strictly inside ONE `4,096 B` page:
  - `page_idx = row_idx / rows_per_4k_page`, `file_offset = 4096ULL + page_idx * 4096ULL`, `byte_in_page = (row_idx % rows_per_4k_page) * row_stride_bytes`.
- **Supported `row_dtype` Modes:**
  - `0 = BF16` / `1 = FP16`: `row_stride = 256 B`, `rows_per_4k_page = 16`, `10,000,224` pages (`38.15 GiB`).
  - `2 = Q8_0_BLK32` **(DEFAULT — free ~6% KLD gain, 0 extra IOPS/VRAM/DDR4, `0 B` dead row pad):** `row_stride = 136 B` (`128 B` signed `int8` `[4×32]` + **`8 B` = `4 × FP16` block-32 scales**), `rows_per_4k_page = 30` (`4,080 B` + `16 B` page tail), `5,333,453` pages (**`20.35 GiB`**).
  - `3 = NVFP4_E2M1_E4M3` *(disk-constrained fallback)*: `row_stride = 72 B` (`64 B` `e2m1` nibbles + `8 B` `e4m3fn` scales), `rows_per_4k_page = 56` (`4,032 B` + `64 B` tail), `2,857,207` pages (`10.90 GiB`).
- **`EngramFileHeader` (Offset `0x0000`, `4,096 B`):**
  ```cpp
  struct alignas(64) EngramFileHeader {
      char     magic[8];            // +0x000: "ENGR0001"
      uint32_t version;             // +0x008: 1
      uint32_t header_size;         // +0x00C: 4096
      uint64_t num_rows;            // +0x010: 160003584ULL
      uint32_t row_width;           // +0x018: 128
      uint32_t layer_id;            // +0x01C: 1
      uint32_t num_bigram_hashes;   // +0x020: 8
      uint32_t num_trigram_hashes;  // +0x024: 8
      uint32_t vocab_size;          // +0x028: 248320
      uint32_t row_dtype;           // +0x02C: 0=BF16, 1=FP16, 2=Q8_0_BLK32 (DEFAULT), 3=NVFP4_E2M1_E4M3
      uint32_t row_stride_bytes;    // +0x030: 256 | 256 | 136 (DEFAULT) | 72
      uint32_t rows_per_4k_page;    // +0x034: 16  | 16  | 30  (DEFAULT) | 56
      uint64_t num_4k_pages;        // +0x038: 5333453ULL for Q8_0_BLK32 default
      uint64_t hash_seed_u64;       // +0x040
      uint64_t hash_base[16];       // +0x048..+0x0C7
      uint64_t hash_size[16];       // +0x0C8..+0x147 (sum == 160003584)
      uint64_t hash_p1[16];         // +0x148..+0x1C7
      uint64_t hash_p2[16];         // +0x1C8..+0x247
      uint64_t hash_p3[8];          // +0x248..+0x287 (trigram heads 0..7)
      uint64_t hash_salt[16];       // +0x288..+0x307
      uint8_t  model_sha256[32];    // +0x308..+0x327
      uint8_t  engram_sha256[32];   // +0x328..+0x347
      uint32_t header_crc32c;       // +0x348: CRC32C of [0x000..0x348)
      uint8_t  reserved[3252];      // +0x34C..+0xFFF
  };
  static_assert(sizeof(EngramFileHeader) == 4096);
  ```

### 1.4 `.kvc` v2 Cartridge A/B Manifest (`include/qwen4/kvc_format.h` — `#46, #47`)
Written at `0x0000` (Header A) and `0x1000` (Header B) inside a `chattr +C` (`FS_NOCOW_FL`) directory; highest valid `CRC32C` + `generation_seq` wins on `SIGKILL` recovery. Zero Inkling-only fields (no local 1k ring, no FWHT seed, no TQ3/K4V3, no pass split):
```cpp
struct alignas(64) KvcV2ManifestHeader {
    char     magic[8];              // +0x000: "KVC00002"
    uint32_t version;               // +0x008: 2
    uint32_t flags;                 // +0x00C: 0
    uint64_t generation_seq;        // +0x010: monotonic A/B toggle
    uint8_t  model_sha256[32];      // +0x018: must match Q4kFileHeader.model_sha256
    uint8_t  engram_sha256[32];     // +0x038: must match EngramFileHeader.engram_sha256
    uint8_t  adapter_sha256[32];    // +0x058: 0 for base; prevents adapter/KV mismatch (#47)
    uint32_t seq_len;               // +0x078: 0..264192
    uint32_t num_gdn_layers;        // +0x07C: 30
    uint32_t num_qsa_layers;        // +0x080: 10
    uint32_t qsa_block_size;        // +0x084: 4
    uint32_t qsa_page_tokens;       // +0x088: 64
    uint32_t pad0;                  // +0x08C: 0
    uint64_t gdn_fp32_state_offset; // +0x090: 4 KiB-aligned (60.000 MiB committed S_commit)
    uint64_t gdn_fp32_state_bytes;  // +0x098: 62,914,560
    uint64_t gdn_conv1d_offset;     // +0x0A0: 4 KiB-aligned (3.750 MiB committed 30L conv1d)
    uint64_t gdn_conv1d_bytes;      // +0x0A8: 3,932,160
    uint64_t engram_conv1d_offset;  // +0x0B0: 4 KiB-aligned (32 KiB committed L1 Engram conv1d)
    uint64_t engram_conv1d_bytes;   // +0x0B8: 32,768
    uint64_t token_ids_offset;      // +0x0C0: 4 KiB-aligned (uint32_t[seq_len] for Engram context)
    uint64_t token_ids_bytes;       // +0x0C8: align4k(seq_len * 4)
    uint64_t qsa_indexer_offset;    // +0x0D0: 4 KiB-aligned (10.16 MiB @ 32k | 81.89 MiB @ 264k)
    uint64_t qsa_indexer_bytes;     // +0x0D8
    uint64_t qsa_kv_offset;         // +0x0E0: 4 KiB-aligned (184 MiB @ 32k | 1,476 MiB @ 264k)
    uint64_t qsa_kv_bytes;          // +0x0E8
    uint64_t qsa_idx_tail_offset;   // +0x0F0: 4 KiB-aligned (20 KiB committed partial-block FP32 K_idx tail)
    uint64_t qsa_idx_tail_bytes;    // +0x0F8: 20,480 (10 * 4 * 128 * 4 B = 5 * 4 KiB)
    uint32_t payload_crc32c[7];     // +0x100..+0x11B: per-section CRC32C
    uint32_t header_crc32c;         // +0x11C: CRC32C of [0x000..0x11C)
    uint8_t  reserved[3808];        // +0x120..+0xFFF
};
static_assert(sizeof(KvcV2ManifestHeader) == 4096);
```

### 1.5 Golden Fixture (`.q4fx` v1) & Routing Trace (`.q4rtr` v1) ABI (`include/qwen4/oracle_abi.h`)
- **`.q4fx` v1 (`Q4fxHeader` `128 B` + `Q4fxTensorEntry[N]` `128 B` each, 64 B-aligned payloads):**
  - `Q4fxHeader`: `magic[8]="Q4FX0001"` (`+0x00`), `version=1` (`+0x08`), `flags` (`+0x0C`), `model_sha256[32]` (`+0x10`), `engram_sha256[32]` (`+0x30`), `rng_seed_u64` (`+0x50`), `manifest_offset=128` (`+0x58`), `num_tensors` (`+0x60`), `seq_len` (`+0x64`), `decode_steps` (`+0x68`), `vocab_size=248320` (`+0x6C`), `num_layers=40` (`+0x70`), `mtp_depth` (`+0x74`), `header_crc32c` over `[0x00..0x78)` (`+0x78`), `reserved=0` (`+0x7C`). `static_assert(sizeof(Q4fxHeader) == 128)`.
  - `Q4fxTensorEntry`: `name[64]` (`+0x00`), `data_offset` (`+0x40`), `data_bytes` (`+0x48`), `dtype` (`+0x50`), `ndim` (`+0x54`), `shape[4]` (`+0x58`), `layer_id` (`+0x68`), `step_idx` (`+0x6C`), `payload_crc32c` (`+0x70`), `reserved[3]` (`+0x74..+0x7F`). `static_assert(sizeof(Q4fxTensorEntry) == 128)`.
- **`.q4rtr` v1 (`Q4rtrHeader` `128 B` + `Q4rtrLayerRecord[N*40]` `32 B` + `Q4rtrTokenMeta[N]` `80 B`):**
  - `Q4rtrHeader`: `magic[8]="Q4RT0001"` (`+0x00`), `version=1` (`+0x08`), `flags` (`+0x0C`), `model_sha256[32]` (`+0x10`), `num_tokens` (`+0x30`), `num_layers=40` (`+0x34`), `top_k=8` (`+0x38`), `experts_per_layer=256` (`+0x3C`), `record_bytes=32` (`+0x40`), `token_meta_bytes=80` (`+0x44`), `records_offset=128` (`+0x48`), `token_meta_offset=align64(128+N*40*32)` (`+0x50`), `engram_num_rows=160003584` (`+0x58`), `header_crc32c` over `[0x00..0x60)` (`+0x60`), `reserved[28]` (`+0x64..+0x7F`). `static_assert(sizeof(Q4rtrHeader) == 128)`.
  - `Q4rtrLayerRecord` (`32 B`): `uint8_t expert_id[8]`, `uint16_t weight_fp16[8]`, `uint8_t layer_id`, `uint8_t layer_type`, `uint16_t flags`, `float router_entropy`.
  - `Q4rtrTokenMeta` (`80 B`): `uint32_t token_id`, `uint32_t seq_pos`, `uint16_t domain_id`, `uint8_t phase`, `uint8_t mtp_accepted_len`, `uint32_t pad0`, `uint32_t engram_rows[16]`.

### 1.6 QSA Native NVFP4 KV Page & FP8 Indexer Block ABI (`include/qwen4/kv_page_abi.h`)
- **QSA Native NVFP4 KV Block-4 (`1,152 B = 9 × 128 B` per 4-token block × 1 KV head; ZERO TurboQuant/FWHT):**
  - `+0x000` (`512 B`): `K_nib[4][8 uvec4]` (`128 B`/tok = `32 × uint32`/tok, `head_dim = 256`)
  - `+0x200` (`512 B`): `V_nib[4][8 uvec4]` (`128 B`/tok = `32 × uint32`/tok)
  - `+0x400` (`64 B`): `K_scl[4][16 e4m3fn]` (`16 B = uvec4`/tok)
  - `+0x440` (`64 B`): `V_scl[4][16 e4m3fn]` (`16 B = uvec4`/tok)
- **64-Token QSA KV Page (`16` blocks × `2` KV heads):** **`36,864 B` (`36.0 KiB`)** → **`56` pages per `2 MiB` Arena slab** (`98.44%` density) → `92` slabs (`184 MiB`) @ `32k` / `738` slabs (**`1,476 MiB` = `1.441 GiB`**) @ `264k` (`4,128` pages/layer × `10` QSA layers = `41,280` pages). Addressed via `uint64_t qsa_kv_page_bda[10][4128]` (`322.5 KiB`).
- **QSA FP8 Block-4 Indexer Page (`512` blocks = `2,048` tokens/page):** Planar `512 × 128 B = 65,536 B` (`64 KiB`) FP8 `e4m3fn` keys + `512 × 2 B = 1,024 B` FP16 scales = `66,560 B` (`65 KiB`) → `31` pages per `2 MiB` slab.
  - At `32k`: `10 × ceil(8,192 / 512) = 160` pages → `ceil(160 / 31) = 6` slabs (**`12 MiB`**, capacity `186 >= 160`).
  - At `264k`: `10 × ceil(66,048 / 512) = 1,290` pages → `ceil(1,290 / 31) = 42` slabs (**`84 MiB`**, capacity `1,302 >= 1,290`!). Addressed via `uint64_t qsa_idx_page_bda[10][129]` (`10.3 KiB`).

### 1.7 `80 KiB` ERT, `2 MiB` `M_REBAR`, `TokenRuntimeState` & `RoutingPlan` (`include/qwen4/{ert,rebar,routing}_abi.h`)

1. **`Q4ErtTable` (`81,920 B` = `80.000 KiB` — Zen 3 L2 + GPU L2 Mirror, `HQ-1..HQ-3` Enforced):**
   - `struct alignas(8) Q4ErtEntry { uint32_t word0; uint32_t word1; };` (`10,240 × 8 B = 81,920 B`, strictly `L0..39`; MTP `L40` bypasses ERT via `SPEC_IS_MTP=1`). `static_assert(sizeof(Q4ErtEntry) == 8); static_assert(sizeof(Q4ErtEntry) * 10240 == 81920);`
   - `word0` exact 32-bit packing (`2+2+1+1+12+14 = 32` bits, zero overlap):
     - `[1:0] tier`: `0=LOC_VRAM_SLOT`, `1=LOC_RAM_PINNED`, `2=LOC_DISK_ONLY`, `3=LOC_PROMOTING`
     - `[3:2] lock_state`: `0=EVICTABLE`, `1=PINNED_STATIC`, `2=LOCKED_IN_STEP`, `3=QUARANTINE`
     - `[4] format_id` (**sealed immutable per-slot format `HQ-1`:** `0=NVFP4_4_5BPW (1,773,568 B)`, `1=Q3_SYM_E4M3 (1,384,448 B)`. Hard invariants: `tier == LOC_VRAM_SLOT => format_id == 0`; `BOUNDARY_4P5_SEALED == 1 => format_id == 0`)
     - `[5] boundary_4p5_sealed`: `1` for boundary layers `L0, L1, L38, L39` (`1,024` experts `HQ-3`), else `0` *(QSA layer check is `(layer_id & 3u) == 3u`)*
     - `[17:6] vram_slot_idx` (`12` bits): `0..4094`, `0xFFF` invalid
     - `[31:18] ram_slot_idx` (`14` bits): `0..16382`, `0x3FFF` invalid
   - `word1` (CPU submit-boundary maintained): `[15:0] tinylfu_heat`, `[23:16] hit_streak`, `[31:24] last_epoch`.
   - Core 0 also holds a `10,240 × 8 B = 80 KiB` direct-pointer LUT `void* ram_slot_ptr[10240]` (O(1) slice lookup, zero division).

2. **`2 MiB` `M_REBAR` (`Q4RebarMailbox`, `MemType[10]` `0xce` → `[8]` `0xc6` → `[9]` `0xc7`, `VK_AMD_device_coherent_memory` `#58, #59`):**
   ```cpp
   struct alignas(64) Q4RebarControl {
       // CL0 (+0x000..+0x03F): GPU -> CPU MoE Doorbell
       uint32_t gpu_req_seq;             // +0x000: monotonic release-store when miss_count > 0
       uint32_t layer_id;                // +0x004: 0..39
       uint32_t active_m;                // +0x008: 1..4 (M=3 default MTP depth-2; M=4 A/B depth-3)
       uint32_t miss_count;              // +0x00C: 0..32 cold (token, expert) misses
       uint32_t skipped_disk_count;      // +0x010: cumulative ResSkip dropped LOC_DISK_ONLY (#32)
       uint32_t disk_miss_count;         // +0x014: cumulative LOC_DISK_ONLY misses (#32)
       uint32_t total_routes;            // +0x018: cumulative Top-8 routes (#32)
       uint32_t flags;                   // +0x01C: bit0=IS_MTP, bit1=PREFILL, bit2=RESSKIP, bit3=DUMP_EXPERTS
       uint64_t gpu_req_timestamp_ticks; // +0x020: clockRealtimeEXT() 100 MHz (#58)
       uint32_t pad_cl0[6];              // +0x028..+0x03F
       // CL1 (+0x040..+0x07F): CPU -> GPU MoE Completion Doorbell
       uint32_t cpu_done_flag;           // +0x040: set to gpu_req_seq after partials + _mm_sfence()
       uint32_t cpu_status;              // +0x044: 0=OK, 1=PARTIAL_SKIPPED, 2=ERR_IO, 3=ABORT
       uint32_t cpu_computed_count;      // +0x048
       uint32_t cpu_nvme_reads;          // +0x04C
       uint64_t cpu_compute_ns;          // +0x050
       uint64_t cpu_io_ns;               // +0x058
       uint32_t pad_cl1[8];              // +0x060..+0x07F
       // CL2 (+0x080..+0x0BF): CPU -> GPU layers.1 Engram Completion Doorbell (cacheline-isolated!)
       uint32_t engram_done_seq;         // +0x080: set to host_in.engram_target_seq after rows + _mm_sfence()
       uint32_t engram_status;           // +0x084: 0=OK, 1=ERR_IO, 2=DISABLED
       uint32_t engram_unique_pages;     // +0x088: deduped 4 KiB pages (<=16 M=1, <=48 M=3 def, <=64 M=4 A/B)
       uint32_t engram_hit_count;        // +0x08C: 16 * active_m
       uint64_t engram_io_ns;            // +0x090
       uint64_t engram_gpu_wait_ticks;   // +0x098: clockRealtimeEXT() spin ticks at layers.1
       uint32_t engram_watchdog_tripped; // +0x0A0: 0=OK, 1=TIMEOUT
       uint32_t pad_cl2[7];              // +0x0A4..+0x0BF
       // CL3 (+0x0C0..+0x0FF): Watchdogs & Token Metadata
       uint64_t watchdog_timeout_ticks;  // +0x0C0: 10,000,000 WL (100 ms) / 20,000,000 HL (200 ms)
       uint64_t engram_timeout_ticks;    // +0x0C8: 2,000,000 WL (20 ms) / 5,000,000 HL (50 ms)
       uint32_t poll_backoff_ticks;      // +0x0D0: 100 (1.0 us @ 100 MHz; single-WG Wave-0 Lane-0 ONLY!)
       uint32_t gpu_watchdog_tripped;    // +0x0D4: 0=OK, 1=TIMEOUT
       uint64_t gpu_wait_elapsed_ticks;  // +0x0D8
       uint32_t gpu_wait_polls;          // +0x0E0
       uint32_t gpu_watchdog_layer_id;   // +0x0E4
       uint32_t token_seq;               // +0x0E8
       uint32_t initial_m;               // +0x0EC: 1, 2, 3 (default MTP depth-2), or 4 (A/B depth-3)
       uint32_t pad_cl3[4];              // +0x0F0..+0x0FF
   };
   static_assert(sizeof(Q4RebarControl) == 256);

   struct alignas(16) Q4RebarMissDesc {
       uint32_t packed_meta;             // +0x00: [15:0]=global_expert_id(0..10239), [23:16]=tok(0..3), [31:24]=rank(0..7)
       float    router_weight;           // +0x04: FP32 post-softmax weight
       uint32_t ert_tier;                // +0x08: 1=LOC_RAM_PINNED, 2=LOC_DISK_ONLY
       uint32_t ram_slot_and_fmt;        // +0x0C: [13:0]=ram_slot_idx (0x3FFF invalid), [14]=format_id (0=NVFP4_4_5BPW, 1=Q3_SYM_E4M3)
   };
   static_assert(sizeof(Q4RebarMissDesc) == 16);

   struct alignas(64) Q4HostTokenInput {
       uint32_t seq_len;                 // +0x00: total tokens including current step
       uint32_t pos_base;                // +0x04: starting position of current token(s)
       uint32_t initial_m;               // +0x08: 1, 2, 3 (default MTP depth-2), or 4 (A/B depth-3)
       uint32_t token_seq;               // +0x0C: monotonic token sequence
       uint32_t engram_target_seq;       // +0x10: monotonic target for layers.1 Engram poll (0=disabled)
       uint32_t gdn_state_buf_idx;       // +0x14: 0 or 1 (ping-pong S_commit vs S_work, 0 B copy!)
       uint32_t mtp_commit_count;        // +0x18: 1..initial_m (used by CB_GDN_ROLLBACK when a < initial_m)
       uint32_t resskip_enabled;         // +0x1C: 0 or 1
       float    resskip_thresh;          // +0x20: 0.04f (Coding WL) or 0.07f (Prose WL)
       uint32_t vocab_size;              // +0x24: 248320
       uint32_t debug_flags;             // +0x28: bit0=DUMP_EXPERTS, bit1=DUMP_LOGITS, bit2=DISABLE_ENGRAM
       uint32_t qsa_sink_blocks;         // +0x2C: default 4 (16 sink tokens)
       uint32_t qsa_local_blocks;        // +0x30: default 16 (64 recent tokens)
       uint32_t pad[3];                  // +0x34..+0x3F
   };
   static_assert(sizeof(Q4HostTokenInput) == 64);

   struct alignas(64) Q4LmHeadOut {
       uint32_t argmax_id;               // +0x000: lowest vocab_id tie-break
       float    argmax_val;              // +0x004
       uint32_t top64_ids[64];           // +0x008..+0x107
       float    top64_logits[64];        // +0x108..+0x207
       uint32_t pad[14];                 // +0x208..+0x23F
   };
   static_assert(sizeof(Q4LmHeadOut) == 576);

   struct alignas(128) Q4RebarMailbox {
       Q4RebarControl   ctrl;                          // +0x000000 (256 B)
       Q4RebarMissDesc  misses[32];                    // +0x000100 (512 B)
       uint8_t          pad_hdr[256];                  // +0x000300 (256 B -> 0x400 align)
       float            gpu_to_cpu_x[4][2048];         // +0x000400 (32,768 B; FP16-rounded x_norm as FP32)
       float            cpu_summed_partial[4][2048];   // +0x008400 (32,768 B = 8,192 B/tok FP32 #25)
       float            engram_l1_rows[4][16][128];    // +0x010400 (32,768 B; FP32 unpacked Engram rows)
       float            cpu_expert_partials[32][2048]; // +0x018400 (262,144 B; when DUMP_EXPERTS=1)
       Q4RebarLayerLog  layer_log[44];                 // +0x058400 (2,816 B; 44 x 64 B, L0..39 + MTP)
       Q4HostTokenInput host_in;                       // +0x058F00 (64 B; Core 0 writes pre-submit)
       uint16_t         host_embed_in[4][2048];        // +0x058F40 (16,384 B; FP16 token embeds)
       Q4LmHeadOut      lm_out[4];                     // +0x05CF40 (2,304 B; avoids 3.97 MiB D2H copy!)
       uint8_t          reserved[1714112];             // +0x05D840..+0x1FFFFF
   };
   static_assert(sizeof(Q4RebarMailbox) == 2097152);
   ```
   > **Monotonic Doorbell Invariant:** `ctrl.gpu_req_seq`, `ctrl.cpu_done_flag`, and `ctrl.engram_done_seq` are **strictly monotonic `uint32_t` across the entire session** (NEVER reset per token by GPU). Cumulative `#32` counters (`skipped_disk_count`, `disk_miss_count`, `total_routes`) are reset strictly by Core 0 at its 16-token domain-shift window boundary. `decode_indirect_setup_q4.comp` resets ONLY transient per-step flags (`gpu_watchdog_tripped`, `engram_watchdog_tripped`, `miss_count`).

3. **`Q4TokenRuntimeState` (`128 B`), `Q4RoutingPlan` (`1,216 B`) & `Q4IndirectDispatchBlock` (`256 B`):**
   - `Q4TokenRuntimeState` (`128 B`): Populated once per step by `decode_indirect_setup_q4.comp` from `m_rebar.host_in`.
   - `Q4RoutingPlan` (`64 B` header + `36 × 32 B` `Q4RoutingExpertSlot` = `1,216 B`): Supports up to `32` unique VRAM routed experts + **`1` folded Shared Expert** (`slot.is_shared = 1`, carrying its sigmoid gate in `weight[m]`, saving `-80` dispatches/step!).
   - `Q4IndirectDispatchBlock` (`16 × 16 B = 256 B`): Indirect `VkDispatchIndirectCommand` slots (`embed_hc_init`, `qsa_sparse_attn`, `qsa_splitk_reduce`, `moe_gate_up`, `moe_down`, `lm_head_q8`, `lm_argmax_s1`, `lm_argmax_final`, etc.).

### 1.8 Exact Byte-Verified VRAM (`8,176 MiB`), GTT (`7,961 MiB`) & DDR4 (`15,922 MiB`) Budgets

**A. VRAM Budget Table (`sysfs = 8,176 MiB = 4,088 × 2 MiB = 7.984 GiB`):**
*(Actual `36 KiB`-page QSA KV uses `184 MiB` @ 32k / `1,476 MiB` @ 264k; conservative vLLM `8 KiB/tok` envelope `256` / `2,048 MiB` shown in parentheses as hard floor!)*

| Region (`2 MiB`-aligned) | Headless 32k M=1 | Headless 264k M=1 | Headless 264k MTP4 | Wayland 32k M=1 |
| :--- | ---: | ---: | ---: | ---: |
| OS / Compositor Reserve | `360 MiB` | `360 MiB` | `360 MiB` | `2,252 MiB` |
| `PINNED_STATIC` (30 GDN incl. `z_gate` `542.1–602.3` + 10 QSA `112.5–125` + 40 Shared `67.7` + 40 Routers `40.0` + Q8_0 blk-32 LM `515.3` + HC/Engram `~25` = `1,302.6–1,375.3 <= 1,380`) | `1,380 MiB` | `1,380 MiB` | `1,380 MiB` | `1,380 MiB` |
| `RUNTIME_SCRATCH_AND_IB` (`7.50` GDN conv + `0.06` Engram conv + `0.055` QSA idx tail + `2.13` GDN replay + `2.84` conv replay + `3.79` logits + `1.01` idx scores + `1.00` QSA `o_part` + `0.50` argmax + `0.41` BDA tables + `0.83` MoE/HC/ERT/inproj = `20.12 <= 22` unaliased!) | `22 MiB` | `22 MiB` | `22 MiB` | `22 MiB` |
| Gated DeltaNet FP32 State (`60.000 MiB`; `2×` ping-pong for MTP4) | `60 MiB` | `60 MiB` | `120 MiB` | `60 MiB` |
| 1-Layer `MTP_HEAD` (`458.2 MiB` NVFP4 weights/256 experts + dedicated MTP QSA `158 MiB` / GDN `4.25 MiB` state `<= 650`) | `0 MiB` | `0 MiB` | `650 MiB` | `0 MiB` |
| **Fixed Non-Arena Subtotal** | **`1,822 MiB`** | **`1,822 MiB`** | **`2,532 MiB`** | **`3,714 MiB`** |
| **Single Bidirectional `2 MiB` BDA Arena** | **`6,354 MiB`** | **`6,354 MiB`** | **`5,644 MiB`** | **`4,462 MiB`** |
| ↳ *Top-Down: QSA FP8 Indexer (`6` slabs @ 32k / **`42` slabs** @ 264k = `1,302 >= 1,290` pages)* | `12 MiB` | `84 MiB` | `84 MiB` | `12 MiB` |
| ↳ *Top-Down: QSA Native NVFP4 KV (Actual `36 KiB` pages / Conservative `8 KiB/tok` floor)* | `184` (`256`) `MiB` | `1,476` (`2,048`) `MiB` | `1,476` (`2,048`) `MiB` | `184` (`256`) `MiB` |
| ↳ *Bottom-Up: Hot `4.5-bpw` NVFP4 Experts (`1,773,568 B` each) + `promo_staging`* | `6,158` (`6,086`) `MiB` | `4,794` (`4,222`) `MiB` | `4,084` (`3,512`) `MiB` | `4,266` (`4,194`) `MiB` |
| **Hot VRAM Slots: Total (`Boundary 1,024 + Interior + Promo`) [Conservative Floor]** | **`3,640`** (`1,024+2,616+0`)<br>[`3,598`] | **`2,834`** (`1,024+1,810+0`)<br>[`2,496`] | **`2,414`** (`1,024+1,390+0`)<br>[`2,076` (`1,024+1,052+0`)] | **`2,522`** (`1,024+1,490+8`)<br>[`2,479` (`1,024+1,447+8`)] |
| **TOTAL VRAM (`sysfs = 8,176 MiB`)** | **`8,176 MiB`** | **`8,176 MiB`** | **`8,176 MiB`** | **`8,176 MiB`** |

*HQ-3 Boundary-Pinning Proof:* All `1,024` boundary experts (`L0, L1, L38, L39`, `1,732.0 MiB`) fit natively as `PINNED_STATIC` inside the homogeneous `4.5-bpw` Hot VRAM Arena across every profile (`>= 2,076` slots even at HL 264k MTP conservative floor), incurring **`0 B` extra VRAM, `0 B` extra DDR4, `0` disk experts at HL 264k**, and **`0` Layer-0/1 CPU misses** during `layers.1` Engram async I/O. All cold RAM slots host strictly interior `L2..37` `3.5-bpw` experts (`9,216` total eligible `>= 8,164` max cold).

**B. Vulkan GTT Budget (`sysfs = 7,961 MiB = 7.775 GiB`, Hard Cap `<= 2.0%` = `159.2 MiB` `#19`):**
- `GTT_STAGING` (`MemType[5]` `0x0e`, `HOST_CACHED && !AMD_UC` `#59`): `128 MiB` (`2 × 64 MiB`).
- `M_REBAR` (`MemType[10]` `0xce` → `[8]` `0xc6` → `[9]` `0xc7`, `VK_AMD_device_coherent_memory`): `2 MiB`.
- **Total Vulkan GTT:** **`130 MiB` (`1.633% <= 2.0%`)**.

**C. Host DDR4 Budget Table (`15,922 MiB = 15.55 GiB` usable; `SwapFree` Δ `== 0 KiB`):**

| DDR4 Consumer | Headless 32k M=1 | Headless 264k M=1 | Headless 264k MTP4 (Actual KV) | Headless 264k MTP4 (Conserv. KV) | Wayland 32k M=1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| OS / Kernel / Desktop Baseline | `800 MiB` | `800 MiB` | `800 MiB` | `800 MiB` | `6,214 MiB` |
| Host FP16 Token Embedding (`248,320 × 2,048 × 2 B`) | `970 MiB` | `970 MiB` | `970 MiB` | `970 MiB` | `970 MiB` |
| Vulkan GTT (`128 MiB` `GTT_STAGING` + `2 MiB` `M_REBAR`) | `130 MiB` | `130 MiB` | `130 MiB` | `130 MiB` | `130 MiB` |
| Engine Process + RADV + Heap + `80 KiB` ERT + `80 KiB` Ptr LUT + Engram Ring | `300 MiB` | `300 MiB` | `300 MiB` | `300 MiB` | `300 MiB` |
| `1 GiB`-Sliced `MAP_HUGETLB` Cold Pool (`3.5-bpw` + `64 MiB` Bounce + Quarantine) | `9,216 MiB` (`9.00 GiB`) | `10,240 MiB` (`10.00 GiB`) | `10,404 MiB` (`10.160 GiB`) | `10,850 MiB` (`10.596 GiB`) | `5,632 MiB` (`5.50 GiB`) |
| ↳ *Exact Slice Geometry (`775`/full `1 GiB` slice; Slice 0 = `727` HL / `702` WL w/ `32 MiB` 24-slot quarantine; WL Slice 5 `512 MiB` = `387`; HL MTP4 Slice 10 = `164 MiB` (`124` slots) actual / `610 MiB` (`462` slots) conserv.)* | `6,600` (`6,642`) cold<br>**`0` disk** | `7,406` cold (`0` disk; `56 MiB` S10 if conserv. `7,744`) | `7,826` cold (`10.091 GiB`)<br>**`0` disk** | `8,164` cold (`10.526 GiB`)<br>**`0` disk** | `4,189` cold<br>`3,537` (`3,580`) disk |
| **TOTAL USED DDR4** | **`11,416 MiB`** | **`12,440 MiB`** | **`12,604 MiB`** | **`13,050 MiB`** | **`13,246 MiB`** |
| **FREE DDR4 HEADROOM (`15,922 MiB` usable)** | **`4,506 MiB` (`4.40 GiB`)** | **`3,482 MiB` (`3.40 GiB`)** | **`3,318 MiB` (`3.24 GiB`)** | **`2,872 MiB` (`2.80 GiB`)** | **`2,676 MiB` (`2.61 GiB`)** |

---

## 2. Gate 0.8D — 30-Minute Pre-1C Silicon Micro-Gate (MANDATORY BEFORE Milestone 1C)

Executed on live `marcryzen-llinus` silicon BEFORE any Milestone 1C engine integration begins. Any VGPR/SGPR spill (`Scratch > 0 B`), `HW_REG_SHADER_CYCLES > 0`, `READ_FIXED` `-ENOMEM` under stock `ulimit -l = 8,192 KiB`, or throughput/parity miss blocks 1C entry.

### 2.1 Gate 0.8D-IO — `QD = 48` (M=3 Default) & `QD = 64` (M=4 A/B) Idle Engram Probe (`@systems-io-eng`: `phase0/qwen4_engram_qd64_probe.cpp`)
- **Backing File:** `12 GiB` (`12,884,901,888 B`, `3,145,728 × 4 KiB` pages; supports optional `20.35 GiB` `Q8_0_BLK32` full-span run) on live pooled Btrfs, opened `O_RDONLY | O_DIRECT`; hard-fail if `ioctl(FS_IOC_GETFLAGS)` lacks `FS_NOCOW_FL` (`chattr +C`).
- **`io_uring` Stock `ulimit -l = 8,192 KiB` Contract:** `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` (`SQPOLL=off`, `128` entries), registers `1` fixed `iovec` of **`256 KiB` (`64 × 4 KiB`)** (`~320 KiB << 8,192 KiB` → `registered == true`, `0` `-ENOMEM` without `sudo`).
- **Benchmark Cases (`500` steady-state trials, `50` warmup):**
  - `0.8D-1a` (**Default MTP Depth-2 `M = 3` Uniform Idle**): `QD = 48` unique random `4 KiB` `READ_FIXED` reads across backing file.
  - `0.8D-1b` (**A/B MTP Depth-3 `M = 4` Uniform Idle**): `QD = 64` unique random `4 KiB` `READ_FIXED` reads across backing file.
  - `0.8D-2` (**Deduped Realistic `M = 3` & `M = 4` + `Q8_0_BLK32` Gather**): `3` (`~36–44` deduped pages) & `4` (`~48–58` deduped pages) contiguous tokens + CPU `Q8_0_BLK32` (`136 B`/row = `128 B` int8 + `4 × FP16` scales) scatter-unpack into `32 KiB` FP32 `engram_l1_rows[4][16][128]`.
  - `0.8D-3` (Control): `QD = 16` idle parity check vs 0.8A (`p50 <= 350 µs`).
- **Exit Criteria (vs Layer 0 `M=3/4` Overlap `~450–550 µs`):**
  - **HARD PASS:** `0.8D-1a` (`QD=48`) `p50 <= 600 µs`, `p95 <= 900 µs`, `p99 <= 1,250 µs`; `0.8D-1b` (`QD=64`) `p50 <= 750 µs`, `p95 <= 1,100 µs`, `p99 <= 1,500 µs`; `READ_FIXED == true`; `/proc/meminfo` `Cached` Δ `< 16 MiB`, `SwapFree` Δ `== 0 KiB`, `major-faults == 0`.
  - **SOFT PASS (Mitigable):** `750 < p50 <= 1,500 µs` → enable optional `128–256 MiB` host-RAM hot-Ngram LRU page cache carved from Headless's `>= 2.80 GiB` free DDR4.
  - **HARD FAIL:** `p50 > 2,000 µs` OR `p99 > 4,000 µs` OR `-ENOMEM` → mandatory `256–512 MiB` Zipfian Engram page cache before 1D MTP bring-up.

### 2.2 Gate 0.8D-GPU — 4 Live ACO `gfx1102` ISA & Roofline Shader Gates (`@kernel-architect`: `src/gpu/pipelines/gate08d_isa_probe_main.cpp`)
All probes compiled via `glslangValidator -V --target-env vulkan1.3` + `spirv-val`, forced Wave32 (`requiredSubgroupSize = 32`, `REQUIRE_FULL_SUBGROUPS_BIT`), audited live via `VK_KHR_pipeline_executable_properties` (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0` `#58`):

1. **`gated_deltanet_decode.comp` + `gated_deltanet_rollback_commit.comp`:** `WG=(32,1,1)`, `grid=(32,32,1)` (`1,024` WGs/layer = `16` waves/SIMD), `R_v = 4` rows/WG, lane `l` owns `4` contiguous `d_k` floats (`4 × global_load_b128`, `s_clause=4`). Loads `S_buf[cur]` once into `16` VGPRs (`4 × vec4`), loops `m = 0..active_m-1` in registers via shared `deltanet_step_row()`, stores `S_buf[cur ^ 1]` once. Rollback replays `m = 0..a-1` across all 30 GDN layers (+ slice `30` if MTP is GDN: `grid=(32,32,30|31)`).
2. **`qsa_indexer_score_hist.comp` + `qsa_indexer_top512_select.comp`:** Stage 1 (`WG=(256,1,1)`, `grid=(128,M,1)`, `8,192 B` LDS) scores `<= 66,048` blocks @ `264k` (`128 B` FP8 + `2 B` FP16 scale), canonicalizes **`-0.0f → +0.0f`** before float→`uint32` radix mapping, and accumulates the 11-bit coarse radix histogram. Stage 2 (`WG=(256,1,1)`, `grid=(1,M,1)`, `<= 12,288 B` LDS) runs a **3-level 11-11-10-bit exact radix pivot** (zero LDS overflow even on `66,048` identical `0.0` ReLU ties!) + ordered lowest-`block_id` tie-break + 512-element Bitonic sort ascending by `block_id`, and **zero-clears `hist_global[m][0..2047]` on exit** (zero clear dispatches needed in pre-recorded CBs!).
3. **`qsa_sparse_attn_nvfp4.comp` + `qsa_splitk_lse_reduce.comp`:** `WG=(256,1,1)` (`8` Wave32s = all 8 GQA Q-heads of 1 KV head in one WG, `8` dims/lane → `Q = 4` VGPRs, `O_acc = 8` VGPRs), `grid=(S, 2, M)` (`S = 32` @ `M=1` → `512` waves; `S = 16` @ `M=4` → `1,024` waves), cooperative `4`-block LDS staging (`4,608 B` → `5,120 B` granule; A/B vs `0 B` L0-shared in 0.8D!) over native `1,152 B` NVFP4 KV blocks (`inv_sqrt_d = 0.0625f`, `int32` causal mask `#6`). `qsa_splitk_lse_reduce` (`grid=(16,M,1)`, `0` atomics) merges `s = 0..S-1` deterministically.
4. **`prefill_fa2_hd256.comp` (Zero-Spill Split-D `Br = 32 × Bc = 32` L0-Q):** `WG=(128,1,1)` (`4` Wave32s = `2` row-groups × `2` D-halves `D=0..127` / `D=128..255` so each wave keeps strictly `o_acc[8] = 64` VGPRs instead of `128`!). Aliased `kv_lds` (`18,432 B` transposed `V[256,36]` / `16,896 B` `K[32,264]` / `4,096 B` `s_red`) + `p_lds` (`2,048 B`) + `alpha_lds` (`128 B`) = `20,608 B` → **`21,504 B` (`21.0 KiB`) GFX11 granule** (`<= 25,600 B` cap, `<< 64 KiB` `#62`, `6` waves/SIMD, `16 KiB` L0 Q `#36`). Supports `SPEC_KV_MODE ∈ {0: FP16, 1: NVFP4}`. Gate 0.8D A/B benchmarks Split-D `32×32` vs non-split `64×16`.

| Gate 0.8D Probe Shader | Max VGPR | Max SGPR | Max LDS (B) | Min Waves | Emitted ISA & Perf / Parity Gate | Max `v_readfirstlane` |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `gated_deltanet_decode` (+ `rollback_commit`) | `64` (`48` tgt) | `64` | `0` | `16` | `global_load_b128 >= 4`, `global_store_b128 >= 4`, `v_fma_f32 >= 32`, `s_clause >= 2`; `>= 200 GB/s`, `0`-ULP rollback | `0` |
| `qsa_indexer_score_hist` | `64` (`48` tgt) | `64` | `8,192` | `16` | `v_pk_fma_f16 >= 8`, `s_clause >= 2`; `>= 190 GB/s` (`<= 45 µs/L` @ 264k) | `0` |
| `qsa_indexer_top512_select` | `64` (`48` tgt) | `64` | `12,288` | `16` | `global_atomic == 0`; `<= 20 µs/L`, `100%` exact Top-512 incl. 66k zero-ties, auto-clears `hist_global` | `0` |
| `qsa_sparse_attn_nvfp4` | `64` (`48` tgt) | `64` | `5,120` | `16` | `v_pk_fma_f16 >= 16`, `v_fma_f32 >= 8`, `global_atomic == 0`; `>= 180 GB/s`, `<= 25 µs/L` (`M=1`) | `<= 2` (prolog) |
| `qsa_splitk_lse_reduce` | `48` | `64` | `0` | `16` | `global_atomic == 0`; `<= 6 µs/L`, `0`-ULP repeatable | `0` |
| `prefill_fa2_hd256` (Split-D `32×32`, `FP16`/`NVFP4`) | `160` | `80` | `25,600` (`21,504` tgt) | `5` (`6` tgt) | `v_wmma_f32_16x16x16_f16 >= 16`, `ds_load_b64 > 0`, `ds_load_u16 == 0` (`#63`), `v_mul_f32 > 0`; `>= 10.5 TFLOPS`, `<= 7.0 ms` @ `Q_sub=256, kv=16k` | `0` |

### 2.3 Gate 0.8D-CPU — 5-Core No-SMT Zen 3 AVX2 `Q3_SYM_E4M3` Probe (`@systems-io-eng`: `phase0/qwen4_avx2_q3_probe.cpp`)
Executed BEFORE Milestone 1A packs `11.88 GiB` of `3.5-bpw` slabs so Zen 3 AVX2 ALU throughput for `Q3_SYM_E4M3` (`1,384,448 B` = `338 × 4 KiB`) is empirically proven on live silicon:
- **Workload:** `48` cold `Q4Cold3p5ExpertSlot` (`63.4 MiB >> 32 MiB` Zen 3 L3) experts (`2048 × 512`, exact zero-preserving codebook `{0.0f, 0.25f, 0.5625f, 1.0f}` and `64 KiB`-aligned `qlo/qhi/scl` planes) executed across `M ∈ {1, 2, 3, 4, 5, 6}` on **5 physical cores (Cores 1–5 No-SMT)** (`-O3 -march=znver3 -mavx2 -mfma -mf16c`, ban `-ffast-math`/`-mdaz-ftz`).
- **Exit Criteria:**
  - `M = 1..4` latency strictly **`<= 120 µs/expert`** (beats `159.8 µs` PCIe H2D ref; locks `M_break = 4` for `3.5-bpw` on real Zen 3 silicon).
  - `objdump -d` confirms `vpermps`/`vpshufb`, `vfmadd231ps`, **`0` inner-loop stack spills**, **`0` `-ffast-math`/`DAZ`**, and `subnormal_e4m3_time / normal_time <= 1.05` (`#28`).
  - Exact numerical parity vs scalar FP64 reference (`max_abs_diff <= 1e-4`, `0` NaN/INF, `|mean_bias| < 1e-3` on sparse zero-heavy `down_proj` weights).

---

## 3. Milestone 1A — Real HF Qwen4-35B-A3B M0 Oracle & `.q4k` / `.engram` Packers

### 3.1 File List & Strict Ownership
- **`@judge-verifier`:** `CMakeLists.txt`, `cmake/Qwen4Options.cmake`, `cmake/Qwen4Shaders.cmake`, `include/qwen4/q4k_format.h`, `include/qwen4/engram_format.h`, `include/qwen4/oracle_abi.h`.
- **`@algo-hacker` (`tools/oracle/`):**
  - `tools/oracle/q4_ref_math.py`: Exact FP64/FP32 reference implementation of §1.1 (4.5-bpw NVFP4, zero-preserving 3.5-bpw `Q3_SYM_E4M3` `{0.0, 0.25, 0.5625, 1.0}`, Gated DeltaNet + `0`-ULP parameterized MTP rollback, 4-stream HC/mHC, `layers.1` Engram hash/`Q8_0_BLK32`/dedup/fusion, QSA partial RoPE `qsa_rotary_dim = 64` + FP8 block-4 indexer + partial-block tail rollback + Top-512 tie-break + native NVFP4 KV, 1-layer MTP depth `2`/`3` greedy & Philox-4x32-10 stochastic equivalence, `vram_affinity_beta == 0.0` `#45`, opt-in Wayland `ResSkip`).
  - `tools/oracle/hf_qwen4_loader.py`: Real HF `Qwen4-35B-A3B` `config.json`/safetensors loader mandating **reference `tiktoken` tokenizer** (hard-rejects `tokenizer-compat/` or any rebuilt tokenizer if the 256-prompt canonical token-ID checksum drifts, preventing Engram hash corruption!) + `--synthetic` seeded stress generator (`e4m3 >= 4.0` `#18`, `0x0200`, `0x7F` NaN-mask, `q_pos = 264,191` `#6`, partial RoPE `64/256` passthrough check, equal-score QSA ties, equal-logit router ties, sparse zero-heavy `down_proj` weights, forced MTP reject lengths `a ∈ 1..initial_m` at `pos_base % 4 != 0`).
  - `tools/oracle/q4_kld_gate.py`: **Milestone 1A HQ-4/HQ-5 4-Slice KLD/OOD Shift Gate** comparing Hybrid `4.5-bpw` (boundary `L0,L1,L38,L39` + hot VRAM) + `3.5-bpw` (`Q3_SYM_E4M3` interior cold) against pure native `4.5-bpw` across 4 slices (`2` in-dist: prose + code; `2` OOD: math/symbolic + long-context retrieval).
  - `tools/oracle/q4_golden_gen.py`: Emits `.q4fx` v1 goldens (`--mode slice-a|slice-b|full-40layer`, `--mtp-depth {0|2|3}`, `--seq-len`, `--resskip`).
  - `tools/oracle/q4_packer_iface.py`: Emits raw planar shards + `manifest.json` (`model_sha256`, `engram_sha256`, sealed `HQ-1`/`HQ-3` 4.5-bpw & interior-only 3.5-bpw expert layouts).
  - `tools/oracle/q4_trace_extractor.py`: Extracts `20k–50k × 40L × Top-8` `.q4rtr` v1 routing + Engram traces.
  - `tools/oracle/README.md`: Canonical CLI commands & seeds.
- **`@systems-io-eng` (`tools/q4_packer/`):**
  - `tools/q4_packer/q4_packer_main.cpp`: Streaming CLI (`--hf-dir` | `--manifest` | `--synthetic-1l` | `--synthetic-40l`, `--imatrix`, `--out-q4k`, `--out-engram`, `--engram-dtype {q8_0|nvfp4|bf16|fp16}` defaulting to **`q8_0`**, `--threads 5`, `--verify`).
  - `tools/q4_packer/quant_packer.h/.cpp`: Planar 4.5-bpw (`1,773,568 B`, all `10,240` experts), zero-preserving 3.5-bpw `Q3_SYM_E4M3` (`1,384,448 B`, `9,216` interior `L2..37` experts ONLY; `L0,L1,L38,L39` sealed `BOUNDARY_4P5_SEALED` `HQ-1`/`HQ-3`), `PINNED_STATIC` (`<= 1,380 MiB`), `MTP` head (`<= 480 MiB` weights), FP16 embed.
  - `tools/q4_packer/engram_packer.h/.cpp`: Streaming `160,003,584 × 128` `.engram` v1 builder (default `Q8_0_BLK32` `136 B`/row = `128 B` int8 + `4 × FP16` scales, `30` rows/4 KiB page, `20.35 GiB`, `<= 512 MiB` peak RSS).
  - `tools/q4_packer/checksum.h/.cpp`: SHA-256 + SSE4.2 hardware CRC32C (`_mm_crc32_u64`).
  - `tools/q4_packer/q4_inspector.cpp`: Standalone `q4_inspect` validator for `.q4k` v1 & `.engram` v1 (verifies `HQ-1` sealed `format_id`, `L0/L1/L38/L39` `BOUNDARY_4P5_SEALED`, `qsa_rotary_dim == 64`, `Q8_0_BLK32` stride `136 B`).
- **`@kernel-architect`:** Zero file writes in 1A (spec contract frozen in §1).

### 3.2 Streaming Packer Memory & Btrfs `chattr +C` Law
- Both packers create output files empty (`O_CREAT | O_EXCL | O_RDWR`), immediately call `ioctl(fd, FS_IOC_SETFLAGS, flags | FS_NOCOW_FL)` BEFORE writing byte 0 (required on Btrfs), and verify `FS_NOCOW_FL` via `FS_IOC_GETFLAGS` (hard-fail if COW remains unless `--allow-cow-dev`).
- Peak packer DDR4 cap strictly **`<= 12 GiB`** (actual `<= 4.0 GiB`: streams 1 layer = `256` experts × `3.01 MiB = 771 MiB` across 5 threads, calling `posix_fadvise(..., POSIX_FADV_DONTNEED)` + `sync_file_range` every `64 MiB` on source & output fds so page cache never pushes into swap `#26`).

### 3.3 Milestone 1A Exit Gates (All Must Pass Before 1B)
1. **Compile Gate:** `q4_packer` and `q4_inspect` build with `0` warnings under C++20 `-Wall -Wextra -Werror -O3 -march=znver3 -msse4.2`.
2. **Oracle Math, Tokenizer & HQ-4 KLD/OOD Gate:** `0` NaN/INF across all `4,096` `(e2m1, e4m3fn)` and `2,048` `(q3, e4m3fn)` pairs (`0x7F`/`0xFF` → `0.0f`); `Q3_SYM_E4M3` zero-weight DC bias `|mean_bias| < 1e-3` & `cos(SiLU down_proj) >= 0.985` on NVFP4 Gaussian weights; **reference `tiktoken` 256-prompt token-ID checksum `100%` exact** (negative test rejects drifted `tokenizer-compat/`); `100%` of `100,000` Engram hashes in `[0, 160,003,584)` with `M ∈ {3, 4}` dedup `0`-ULP identical to `M = 1` and `Q8_0_BLK32` round-trip verified; QSA partial RoPE (`qsa_rotary_dim = 64`, `0`-ULP passthrough `[64..255]`), Top-512 tie-break, native NVFP4 KV, and partial-block rollback (`pos_base % 4 != 0`) verified; DeltaNet + Engram conv1d MTP rollback `0`-ULP vs `M = 1`; **HQ-4 4-slice KLD/OOD shift gate (`q4_kld_gate.py`) passes `in-dist KLD <= 0.055` AND `OOD KLD <= 0.072`**; `.q4fx` & `.q4rtr` CRC32C `100%` valid (`sizeof(Q4rtrHeader) == 128`, `sum(weight_fp16) ∈ [0.995, 1.005]`).
3. **`.q4k` & `.engram` Packing + `O_DIRECT` Hardware Gate:** Pack 1-layer and 40-layer fixtures; `q4_inspect` verifies valid CRC32C, SHA-256, `engram_sha256` binding, `qsa_rotary_dim == 64`, `slab_3p5_expert_count == 9216`, `L0/L1/L38/L39` `BOUNDARY_4P5_SEALED` (`HQ-1`/`HQ-3`), default `Q8_0_BLK32` `.engram` (`136 B` stride, `30` rows/4 KiB page), all section offsets `% 4096 == 0`, 4.5-bpw slot `== 1,773,568 B`, 3.5-bpw slot `== 1,384,448 B`, all sub-planes `% 65536 == 0`, `FS_NOCOW_FL` set, packer peak RSS `<= 4.0 GiB` (`<< 12 GiB`), `SwapFree` Δ `== 0 KiB`; `pread(O_DIRECT)` readback passes with `0` `EINVAL` and bit-exact slot CRC32C.

---

## 4. Milestone 1B — Model-Agnostic Vulkan 1.4 / `io_uring` / ReBAR / 5-Core AVX2 Runtime

### 4.1 File List & Strict Ownership
- **`@judge-verifier`:** `include/qwen4/error.h`, `include/qwen4/rebar_abi.h`, `include/qwen4/ert_abi.h`, `include/qwen4/routing_abi.h`, `include/qwen4/kv_page_abi.h`, `include/qwen4/isa_audit_abi.h`, `include/qwen4/kvc_format.h`.
- **`@systems-io-eng` (`src/runtime/`, `src/io/`, `src/cpu/`):**
  - `src/runtime/preflight.h/.cpp`: Live `sysfs` VRAM (`7.984 GiB`) / GTT (`7.775 GiB`) probe (`0x1002:0x7480`), Wayland/Headless detect, Btrfs `FS_NOCOW_FL` check (warn `.q4k`, hard-fail `.engram`/writable `.kvc` COW), `RLIMIT_MEMLOCK` mode select (full `1 GiB` slices vs stock `8,192 KiB` `6 MiB + 256 KiB` zero-sudo fallback), `/proc/meminfo` `HugePages_Free` check.
  - `src/runtime/vk_context.h/.cpp`: Vulkan 1.4 init (all required extensions + `shaderDenormPreserveFloat16 == VK_TRUE`), programmatic memory-type resolver (`VRAM_LOCAL`, `MemType[5]` `GTT_STAGING` forbidding `AMD_UC` `#59`, `MemType[10]→[8]→[9]` `M_REBAR_COHERENT`), and **unconditional `<= 5.0 ms` startup self-test hook**.
  - `src/runtime/vram_arena.h/.cpp`: Single-allocation Bidirectional `2 MiB` Unified BDA VRAM Arena (top-down `2 MiB` slabs for QSA FP8 indexer `6/42` slabs + QSA NVFP4 KV pages `92/738` slabs; bottom-up `1,773,568 B` native 4.5-bpw slots + optional `8`-slot Wayland `promo_staging`).
  - `src/runtime/staging_ring.h/.cpp`: `128 MiB` double-buffered `MemType[5]` `GTT_STAGING` + pipelined bounce→GTT→VRAM engine (**3-stage `2 MiB`** `READ_FIXED` under stock `ulimit -l = 8,192 KiB`; **3-stage `8 MiB`** `READ_FIXED` when `RLIMIT_MEMLOCK >= 12 GiB` `#46`).
  - `src/runtime/rebar_mailbox.h/.cpp`: `2 MiB` `M_REBAR` allocator (`MemType[10]`/`[8]`/`[9]`), persistent map, `std::atomic_ref` acquire/release helpers.
  - `src/runtime/ert_table.h/.cpp`: `80 KiB` CPU L2 + GPU L2 mirror (`10,240 × 8 B`), `80 KiB` `ram_slot_ptr[10240]` O(1) LUT, `HQ-1..HQ-3` immutable `format_id` & `BOUNDARY_4P5_SEALED` enforcement (hard-returns `Q4Error::INVALID_PROMO_FORMAT` if any caller attempts to promote a `Q3_SYM_E4M3` RAM slot into VRAM!), 2-hit TinyLFU hysteresis, submit-boundary `commit_ert_to_gpu()`.
  - `src/io/q4k_reader.h/.cpp`: `O_RDONLY | O_DIRECT` `.q4k` v1 loader (`PINNED_STATIC` + `MTP` head via bounce→GTT→VRAM; FP16 `embed_table` into host RAM; cold interior `slab_3p5` into `MAP_HUGETLB` pool using unregistered `IORING_OP_READ` when under stock `ulimit -l`).
  - `src/io/engram_io.h/.cpp`: Pre-Layer-0 deterministic 8-bigram + 8-trigram hasher, `M ∈ {1, 2, 3, 4}` (`QD <= 48` default `M=3`, `QD <= 64` A/B `M=4`) `4 KiB` page deduplicator, `ring_engram` (`256 KiB` fixed `iovec`) non-blocking `READ_FIXED` launcher, and `Q8_0_BLK32` (default) / BF16 / FP16 / NVFP4 FP32 scatter-unpack into `m_rebar.engram_l1_rows[4][16][128]`.
  - `src/io/uring_pool.h/.cpp`: `1 GiB`-sliced `MAP_HUGETLB` (fallback `posix_memalign(2 MiB) + MADV_HUGEPAGE`, **explicitly forbidding `mlock()` when `RLIMIT_MEMLOCK < pool_bytes`**!) + dual `io_uring` rings (`ring_engram` `256 KiB` + `ring_bulk` `N × 1 GiB` slices when `RLIMIT_MEMLOCK >= 12 GiB` or **`6 MiB` = `3 × 2 MiB`** stock zero-sudo fallback, `SINGLE_ISSUER | DEFER_TASKRUN`, `SQPOLL=off` `#27`), zero-cross-slice `605` (4.5-bpw) / `775` (3.5-bpw) allocators.
  - `src/cpu/worker_pool.h/.cpp`: Topology-verified 5-core No-SMT pinned worker pool (Cores 1–5; Core 0 coord `#29`), lock-free `alignas(64)` epoch spin + `200 µs` futex idle park.
  - `src/cpu/avx2_nvfp4_q4.h/.cpp`: Production Probe 0.8B 5-core AVX2 `vpshufb` `1 B e4m3` NVFP4 SwiGLU (`2048×512`, `M = 1..4`, `M_break = 4` locked).
  - `src/cpu/avx2_cold3p5_q4.h/.cpp`: Branchless 5-core AVX2 zero-preserving `Q3_SYM_E4M3` (`1,384,448 B`) SwiGLU (`2048×512`, `M = 1..4`, `M_break = 4` locked).
  - `src/cpu/qsa_nvfp4_kv.h/.cpp`: C++ reference QSA native NVFP4 KV block-16 quant/dequant (`head_dim = 256`) + FP8 block-4 lightning indexer + deterministic Top-512 lowest-`block_id` tie-breaker (unit under test for `test_qsa_nvfp4_kv_cpu_parity.cpp`).
  - `src/runtime/selftest_1b_main.cpp`: Standalone 1B hardware self-test binary.
- **`@kernel-architect` (`shaders/`, `src/gpu/pipelines/`):**
  - `shaders/common/qwen4_types.glslh`: Byte-exact `std430` BDA mirrors of `rebar_abi.h`, `ert_abi.h`, `routing_abi.h`, `kv_page_abi.h`.
  - `shaders/common/nvfp4_unpack.glslh`: Production overflow/denormal-free NVFP4 (`e2m1 * 1024.0` + `e4m3 * 4096.0` + mandatory FP32 widening `fma(float(dot_f16), float(scl_x16), acc_f32)`), signed FP8 (`e4m3 * 8.0`), and `dot32_pk_f16` helpers.
  - `shaders/common/rebar_sync.glslh`: Strictly single-WG Wave-0 Lane-0 `clockRealtimeEXT()` (`100`-tick backoff, `clockARB()` banned `#58`, `#56`) bounded polling helpers `rebar_poll_cpu_moe()` & `rebar_poll_engram_l1()`.
  - `shaders/common/deltanet_math.glslh`: Canonical inline FP32 `deltanet_step_row()` shared by decode & rollback (`0`-ULP).
  - `shaders/selftest/coopmat_lanemap_selftest.comp` & `shaders/selftest/e2m1_numeric_selftest.comp`.
  - `src/gpu/pipelines/pipeline_compiler.h/.cpp`: SPIR-V loader, forced-Wave32 pipeline creator, and automated live `VK_KHR_pipeline_executable_properties` ACO ISA auditor.
  - `src/gpu/pipelines/startup_selftest.h/.cpp`: Unconditional `<= 5.0 ms` startup self-test runner inside `VkContext::init()`.
- **`@algo-hacker` (`tests/parity/`):**
  - `tests/parity/parity_common.hpp`, `test_quant_avx2_parity.cpp`, `test_q4_pack_roundtrip.cpp`, `test_engram_hash_cpu_parity.cpp`, `test_qsa_nvfp4_kv_cpu_parity.cpp`.

### 4.2 Mandatory `<= 5.0 ms` Startup ACO CoopMat & Numeric Self-Test Contract
Executed unconditionally inside `VkContext::init()` BEFORE any production pipeline or model load:
1. **`coopmat_lanemap_selftest.comp`** (`WG=(32,1,1)`, `grid=(1,1,1)`): Bijective Test 1 (`A1[r,c] = r*16+c+1` × `I_16`) & Dense Anti-Folding Test 2 (`A2 × B2`) verify ACO Wave32 `coopmat<float, 16, 16, Accumulator>` lane map `row = 2*i + (l >> 4), col = l & 15` (`256/256` exact, `max_abs_diff == 0.0`, `0` NaN/INF → hard-abort `Q4Error::COOPMAT_LANEMAP_MISMATCH`).
2. **`e2m1_numeric_selftest.comp`** (`WG=(32,1,1)`, `grid=(128,1,1)`): Exhaustively tests all `4,096` `(e2m1, e4m3fn)` NVFP4 pairs (including `e4m3 = 448.0` × large `|dot_f16| >= 10.0` FP32 widening overflow guard!) AND all `256` signed FP8 `e4m3fn * 8.0` QSA indexer values (`0x01..0x07`, `0x81..0x87`, `0x7F`/`0xFF` NaN mask) via production `nvfp4_unpack.glslh` under live `DenormPreserve 16` (`0` NaN/INF, `0` FTZ loss → hard-abort `Q4Error::E2M1_SELFTEST_FAILED`).
3. **Wall-Clock Cap:** Both self-tests + fence wait + host verification **`<= 5.0 ms`** (plus negative fault-injection test confirming hard-abort).

### 4.3 Milestone 1B Exit Gates (All Must Pass Before 1C)
1. **Compile & Assembly Gate:** `0` C++ warnings (`-Werror`); `objdump` on `avx2_nvfp4_q4.o`/`avx2_cold3p5_q4.o` confirms `vpshufb`/`vpermps`, `vfmadd231ps`, `0` inner-loop spills, `0` `-ffast-math`/`DAZ`. Both 1B `.comp` shaders pass `glslangValidator` + `spirv-val`.
2. **Live ACO ISA Gate:** `coopmat_lanemap_selftest` (`VGPR <= 64`, `SGPR <= 64`, `LDS == 0`, `Spills == 0`, `Scratch == 0`, `Waves >= 16`, `v_wmma_f32_16x16x16_f16 >= 2`, `v_readfirstlane == 0`, `HW_REG_SHADER_CYCLES == 0`); `e2m1_numeric_selftest` (`VGPR <= 32`, `SGPR <= 48`, `LDS == 0`, `Spills == 0`, `Waves >= 16`, `v_pk_mul_f16 >= 1`).
3. **Runtime & Hardware Telemetry Gate (`selftest_1b`):**
   - Pre-flight probes `7.984 GiB` VRAM / `7.775 GiB` GTT; negative-tests COW rejection on `.engram`/`.kvc` AND negative-tests `HQ-2` rejection (`Q4Error::INVALID_PROMO_FORMAT`) on attempting to promote a `Q3_SYM_E4M3` RAM slot into VRAM; Vulkan GTT `== 130 MiB` (`1.633% <= 2.0%`), `GTT_STAGING` asserts `MemType[5]` (`HOST_CACHED && !AMD_UC`), `M_REBAR` asserts `DEVICE_COHERENT_BIT_AMD | DEVICE_UNCACHED_BIT_AMD`.
   - Startup self-test passes in `<= 5.0 ms`; `M_REBAR` `< 2 µs` GPU wakeup (`<= 25 µs` incl. fence), `0` stale-L2 hangs over `1,000` trials; fault-injected `5 ms` stall cleanly trips `gpu_watchdog_tripped == 1` & `engram_watchdog_tripped == 1`.
   - Dual `io_uring` (`ring_engram` `256 KiB` + `ring_bulk` `3 × 2 MiB = 6 MiB` stock / `N × 1 GiB` configured, `SQPOLL=off`) succeeds with `0` `-ENOMEM` under stock `ulimit -l = 8,192 KiB`, `0` `-EFAULT` (`#46`), `/proc/meminfo` `Cached` Δ `< 16 MiB`, `SwapFree` Δ `== 0 KiB`, `major-faults == 0`; pipelined bounce→GTT→VRAM `>= 2.0 GB/s`, pure H2D `>= 13.0 GB/s`.
   - 5-core pinned AVX2 (`sched_getaffinity` confirms Cores 1–5 No-SMT): cold 4.5-bpw `<= 125 µs/expert` (`< 159.8 µs` PCIe) & cold 3.5-bpw `<= 105 µs/expert` across `M = 1..4`.
4. **Numerical Parity Gate (`tests/parity/` 1B):**
   - Exhaustive 4.5-bpw (`4,096`) & 3.5-bpw (`2,048`): `0` NaN/INF, `0` FTZ on `0x0200`, `max_abs_diff == 0.0` (FP32) / `<= max(1e-4, 2e-3*|exp|)` (split FP16), `subnormal_time / normal_time <= 1.05` (`#28`).
   - 5-core AVX2 SwiGLU (`M ∈ 1..4`, both formats): `max_abs_diff <= 1e-4`, `cosine_sim >= 0.999999`, `0`-ULP across `N = 10` runs; isolated 3.5-bpw `down_proj` on SiLU inputs `cos >= 0.985` & `|mean_bias| < 1e-3`.
   - `.q4k` round-trip: `0` byte diffs; C++ Engram hash + `M ∈ {3, 4}` dedup + `Q8_0_BLK32` unpack (`100k` toks): **`0`-bit diff**; C++ `src/cpu/qsa_nvfp4_kv` vs `q4_ref_math.py`: **`0`-bit diff** on KV codes/scales, `100%` exact Top-512 IDs.

---

## 5. Milestone 1C — Dual Single-Layer End-to-End Parity Slices (Slice A & Slice B)

### 5.1 File List & Strict Ownership
- **`@judge-verifier`:** `include/qwen4/push_constants_1c.h` (`static_assert(sizeof(PC) <= 128)` for all 1C shaders).
- **`@systems-io-eng` (`src/runtime/`):** `src/runtime/layer_executor.h/.cpp` (orchestrates Slice A `L0`/`L1` w/ async `ring_engram` + Slice B QSA up to `264k` + `Q_sub = 256` prefill + forced ERT splits & `DUMP_EXPERTS`).
- **`@kernel-architect` (`shaders/`, `src/gpu/pipelines/`):**
  - `shaders/decode/` (shared): `hc_pre_mix_rebar_merge.comp`, `dense_nvfp4_gemv.comp`, `hc_post_mixer_pre_moe.comp`, `router_fp16_gemv_q4.comp`, `router_top8_ert_dispatch_q4.comp`, `moe_nvfp4_gate_up_swiglu_q4.comp`, `moe_nvfp4_down_proj_q4.comp`.
  - `shaders/decode/` (Slice A — Gated DeltaNet + L1 Engram): `gdn_inproj_nvfp4.comp`, `gdn_conv1d_silu_l2norm.comp`, `gated_deltanet_decode.comp`, `gated_deltanet_rollback_commit.comp`, `engram_l1_poll_wait.comp`, `engram_l1_gate_conv_fuse.comp`.
  - `shaders/decode/` (Slice B — QSA): `qsa_qkv_idx_nvfp4.comp`, `qsa_rope_kv_nvfp4_append.comp`, `qsa_indexer_score_hist.comp`, `qsa_indexer_top512_select.comp`, `qsa_sparse_attn_nvfp4.comp`, `qsa_splitk_lse_reduce.comp`.
  - `shaders/prefill/prefill_fa2_hd256.comp`.
  - `src/gpu/pipelines/single_layer_pipelines.h/.cpp`.
- **`@algo-hacker` (`tests/parity/`):** `test_slice_a_deltanet_engram_parity.cpp`, `test_slice_b_qsa_parity.cpp`.

### 5.2 Slice A & Slice B Kernel Chains, Push Constants (`<= 128 B`), Dispatch Geometry & ABI Contracts
*(All non-coopmat shaders use **0 descriptor sets** — 100% BDA + `<= 128 B` PCs; `prefill_fa2_hd256` binds `Q/ChunkK/ChunkV/O` on Set 0 `b0..b3` + BDA for NVFP4 KV. Mandatory `VkMemoryBarrier2` `COMPUTE(SHADER_WRITE) → DRAW_INDIRECT(INDIRECT_COMMAND_READ) | COMPUTE(SHADER_READ)` after `decode_indirect_setup_q4` and `router_top8_ert_dispatch_q4`.)*

| # | Shader (`.comp`) | Slice | PC (B) | WG / Grid | Key Behavioral & ABI Contract |
| :-: | :--- | :---: | :---: | :---: | :--- |
| 1 | `hc_pre_mix_rebar_merge` | A, B | `104 B` | `(256,1,1)` / **`(1,1,1)`** | Strictly 1 WG (`#56` safe — zero multi-CU PCIe poll!). If `SPEC_HAS_PREV_MOE && routing_plan.has_cpu_misses != 0`, **Wave-0 Lane-0 ONLY** calls `rebar_poll_cpu_moe()` (`clockRealtimeEXT()` `100`-tick backoff) + `barrier(); memoryBarrierBuffer();`. Loops `m = 0..active_m-1` inside the single WG: deterministic FP32 merge of prev `down_partials[m, 0..vram_cnt-1]` (incl. folded shared expert) + `m_rebar.cpu_summed_partial[m]` (`8,192 B` FP32 `#25`) → 4-stream HC post-writeback → current layer 4-stream HC pre-mix + Pre-Mixer RMSNorm (`<= 1,024 B` LDS, `< 3 µs`). |
| 2 | `gdn_inproj_nvfp4` | A | `72 B` | `(32,1,1)` / `(N_gdn/4,1,1)` or `(N_gdn,1,1)` | Proven `208.3 GB/s` `v_pk_fma_f16` NVFP4 GEMV (`SPEC_M_SPLIT {0,1}`) producing `(q_raw, k_raw, v_raw, z_gate, a_raw, b_raw)`. |
| 3 | `gdn_conv1d_silu_l2norm` | A | `72 B` | `(32,1,1)` / `(N_conv/32,1,1)` | Sequential `m = 0..active_m-1` per 32-ch WG (race-free `conv_buf[cur → cur^1]`), `SiLU`, L2-norm (`q * 1/sqrt(128)`), `alpha/beta` gates, saves FP32 `(k_m, v_m, alpha_m, beta_m)` + conv inputs for `m = 0..2` into MTP replay buffers. |
| 4 | `gated_deltanet_decode` | A | `80 B` | `(32,1,1)` / `(32,32,1)` | Reads `S_buf[cur]` (`2 MiB` FP32) once, loops `m = 0..active_m-1` in registers via `deltanet_step_row()`, writes `S_buf[cur ^ 1]` once + gated `RMSNorm(o) ⊙ SiLU(z)`. |
| 5a | `engram_l1_poll_wait` | A (`L==1`) | `48 B` | `(32,1,1)` / **`(1,1,1)`** | Dispatched strictly on `layer_id == 1` (hidden behind `~400–530 µs` of L0 + L1 DeltaNet `> 305 µs` p50 Engram!). **Wave-0 Lane-0 ONLY** calls `rebar_poll_engram_l1()` (`clockRealtimeEXT()` bounded, `#56` safe) + `memoryBarrierBuffer();`. |
| 5b | `dense_nvfp4_gemv` (`W_KV_eng`) | A (`L==1`) | `72 B` | `(32,1,1)` / `(1024,1,1)` or `(4096,1,1)` | Full-32-CU `208.3 GB/s` (`~22 µs`!) NVFP4 GEMV reading FP32 `m_rebar.engram_l1_rows[m]` × fused `W_KV_eng [4096, 2048]` (`4.50 MiB`) → `(K_eng[m], V_eng[m])`. |
| 5c | `engram_l1_gate_conv_fuse` | A (`L==1`) | `88 B` | `(256,1,1)` / **`(1,1,1)`** | Loops **sequentially `m = 0..active_m-1`** inside 1 WG (`0` Conv1D race!): computes `alpha_e = sigmoid((q_e·k_e)/sqrt(2048))`, `v_gated[m]`, updates `engram_conv_buf[cur → cur^1]` (saving `v_gated[0..2]` to replay buf for `0`-ULP MTP4 rollback!), and adds `y_eng[m]` into Layer-1 residual (`<= 1,024 B` LDS). |
| 6 | `qsa_qkv_idx_nvfp4` | B | `72 B` | `(32,1,1)` / `(N_qsa/4,1,1)` or `(N_qsa,1,1)` | Proven `208.3 GB/s` `v_pk_fma_f16` NVFP4 GEMV (`SPEC_M_SPLIT {0,1}`) producing `Q[16×256]`, `K[2×256]`, `V[2×256]`, `Q_idx`, `K_idx`, `w_idx`. |
| 7 | `qsa_rope_kv_nvfp4_append` | B | `88 B` | `(32,1,1)` / `(21,1,1)` | WGs `0..15` Q, `16..17` K, `18..19` V, `20` FP8 `K_idx` block-4. Sequential `m = 0..active_m-1` loop (zero races!), QK-RMSNorm + **partial `int32`/FP32 RoPE on `qsa_rotary_dim = 64` (`[0..63]` rotated, `[64..255]` `0`-ULP unrotated passthrough `#6`)** + native NVFP4 block-16 KV append (`1,152 B`/blk, ZERO TurboQuant/FWHT) + ping-pong `qsa_idx_tail_buf[cur → cur^1]` & `qsa_idx_tail_replay[0..2]` update (`0`-ULP partial-block rollback!). |
| 8 | `qsa_indexer_score_hist` + `qsa_indexer_top512_select` | B | `72 B` / `56 B` | `(256,1,1)` / `(128,M,1)` & `(1,M,1)` | Gate 0.8D 2-stage FP8 block-4 indexer (`-0.0f → +0.0f` canonicalized) + 3-level 11-11-10-bit exact radix Top-512 selector (lowest-`block_id` tie-break, ascending output, auto-clears `hist_global[m]`). |
| 9 | `qsa_sparse_attn_nvfp4` + `qsa_splitk_lse_reduce` | B | `72 B` / `56 B` | `(256,1,1)` / Ind `(S,2,M)` & `(32,1,1)` / Ind `(16,M,1)` | Gate 0.8D 16Q/2KV `head_dim=256` sparse decode over top-512 native NVFP4 blocks (`2,048` KV toks) + deterministic `s = 0..S-1` reduce (`inv_sqrt_d = 0.0625f`, `int32` causal mask `#6`). |
| 10 | `dense_nvfp4_gemv` (`O_proj`/`W_eh`) | A, B, MTP | `72 B` | `(32,1,1)` / `(N/4,1,1)` or `(N,1,1)` | Proven `208.3 GB/s` `v_pk_fma_f16` NVFP4 GEMV (`SPEC_M_SPLIT {0,1}`). |
| 11a | `hc_post_mixer_pre_moe` | A, B | `88 B` | `(256,1,1)` / `(1,1,1)` | Loops `m = 0..active_m-1`: HC post-mixer writeback + pre-MoE HC pre-mix + Pre-MoE RMSNorm → L2 FP16 `x_moe[0..active_m-1][2048]` (`16 KiB` L2, `<= 1,024 B` LDS). |
| 11b | `router_fp16_gemv_q4` | A, B, MTP | `56 B` | `(32,1,1)` / `(64,1,1)` | Full-32-CU FP16 Router GEMV (`64` WGs × `4` rows/WG = `256` rows, `0 B` LDS, `<= 48` VGPRs, `>= 200 GB/s` → `~5 µs/L = 0.20 ms/step`!): reads cold `1.00 MiB` `W_router` ONCE and reuses across `m = 0..active_m-1` in registers → L2 FP32 `router_logits[4][256]`. |
| 11c | `router_top8_ert_dispatch_q4` | A, B, MTP | `96 B` | `(256,1,1)` / `(1,1,1)` | Spec `SPEC_IS_MTP {0,1}`. Loops `m = 0..active_m-1` over L2 `router_logits[m][0..255]` (`<= 2,048 B` LDS): deterministic Top-8 (`vram_affinity_beta == 0.0` `#45`, lowest `expert_id` tie-break) + shared-expert sigmoid gate `weight[m]`; if `SPEC_IS_MTP == 0`, probes **`80 KiB` ERT** + opt-in Wayland `ResSkip` (`#32`); if `SPEC_IS_MTP == 1`, bypasses ERT (`vram_slot_idx = expert_id`, `has_cpu_misses = 0`!). Packs `U` VRAM experts + `1` folded Shared Expert, writes `IndirectDispatchBlock` + `M_REBAR` doorbell (`barrier(); memoryBarrierBuffer();`, Wave-0 Lane-0 `ctrl.gpu_req_seq = next_seq`). |
| 12 | `moe_nvfp4_gate_up_swiglu_q4` & `moe_nvfp4_down_proj_q4` | A, B, MTP | `56 B` | `(32,1,1)` / Ind `(32\|128, U+1, 1)` | Unified masked `16(N) × 4(M)` `v_pk_fma_f16` over planar `1,773,568 B` (`0x1B1000`) NVFP4 slots (`64`-bit BDA: `arena_base + uint64_t(vram_slot_idx) * 1773568ul`, where `arena_base = mtp_experts_base` for MTP, or `shared_slot_bda` when `is_shared == 1`). GateUp → FP16 `swiglu_buf[4][9][512]` (`36 KiB` L2); DownProj → FP32 `down_partials[4][9][2048]` (`288 KiB` L2, `0` atomics). |
| 13 | `prefill_fa2_hd256` | B (Prefill) | `64 B` (`Set 0`) | `(128,1,1)` / `(ceil(Q_sub/32),16,1)` | Gate 0.8D Split-D `Br = 32 × Bc = 32` L0-Q (`<= 160` VGPRs, `<= 25,600 B` LDS, `5–6` waves/SIMD, Wayland `Q_sub = 256 <= 7.0 ms`/submit `#37`). |

### 5.3 Milestone 1C Exit Gates (Compile, Live ACO ISA & Dual-Slice Parity)
1. **Compile & Live ACO ISA Gate:** All 20 1C `.comp` shaders pass `glslangValidator` + `spirv-val` + live `VK_KHR_pipeline_executable_properties` (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0`): Gate 0.8D table (§2.2) PLUS `hc_pre_mix_rebar_merge` & `engram_l1_poll_wait` (`<= 48`/`24` VGPR, `<= 1,024`/`0` B LDS, `16` waves, `MSG_RTN_GET_REALTIME >= 2`), `engram_l1_gate_conv_fuse` & `hc_post_mixer_pre_moe` (`<= 48` VGPR, `<= 1,024 B` LDS, `16` waves), `gdn_inproj`/`qsa_qkv_idx`/`dense_nvfp4_gemv` (`<= 64` VGPR, `0` LDS, `16` waves, `>= 200 GB/s`), `router_fp16_gemv_q4` (`<= 48` VGPR, `0` LDS, `16` waves, `>= 200 GB/s`), `gdn_conv1d`/`qsa_rope_kv` (`<= 48` VGPR, `0` LDS, `16` waves), `router_top8_ert_dispatch_q4` (`<= 48` VGPR, `<= 2,048 B` LDS, `16` waves), `moe_nvfp4_gate_up`/`down` (`<= 72` VGPR, `0` LDS, `>= 14` waves, `global_load_b128 >= 4`, `v_pk_fma_f16 >= 16`).
2. **Slice A Parity Gate (`test_slice_a_deltanet_engram_parity`, `M ∈ {1, 3, 4}`, forced `(8V/0R)`, `(4V/4R)`, `(0V/8R)`):**
   - `0` NaN/INF; `4-stream HC` `<= 1e-4` (`cos >= 0.99999`); `Gated DeltaNet` `S_t <= 1e-4`, `o_t <= 5e-4` (`cos >= 0.99995`).
   - **Parameterized MTP DeltaNet & Engram Rollback (`initial_m ∈ {3, 4}`, `a ∈ 1..initial_m`):** Post-rollback `S_commit`, `conv_commit`, `engram_conv_commit` **`0`-ULP (`memcmp == 0`)** vs `M = 1`.
   - **`layers.1` Engram:** `engram_l1_rows[4][16][128]` **`0`-bit match** (`Q8_0_BLK32` default); fused output `<= 5e-4` (`cos >= 0.99995`); `M ∈ {3, 4}` dedup **`0`-ULP** vs `M = 1`.
   - `Router + Shared + Hybrid MoE`: router logits `<= 5e-4`, `100%` Top-8 exact (`#45`), FP32 ReBAR partial `<= 1e-4`, final `X_{L+1} <= 1.5e-3` (`cos >= 0.9999` vs hybrid oracle; `cos >= 0.995` for 3.5-bpw cold vs 4.5-bpw native ref).
3. **Slice B Parity Gate (`test_slice_b_qsa_parity`, `32k` & `264k`, `M ∈ {1, 3, 4}`):**
   - `QKV + QK-Norm + Partial RoPE (64/256)` (incl. `q_pos = 264,191` `#6`): dims `[0..63]` `<= 5e-4` (`cos >= 0.99995`), dims `[64..255]` **`0`-ULP unrotated passthrough**, `0` NaN/INF.
   - `FP8 Block-4 Indexer`: scores `<= 1e-3`, **`100%` exact Top-512 `block_id` match** (ascending order, adversarial 66k zero-ties verified; dense exact `<= 2,048` tok; partial-block MTP4 rollback at `pos_base % 4 != 0` **`0`-ULP** vs `M = 1`!).
   - `Top-512 NVFP4 Sparse Attn`: `<= 1e-3` (`cos >= 0.9999`), **`0`-ULP repeatability**; `Prefill FA-2 HD=256`: `<= 1e-4`; `Hybrid MoE + HC`: `<= 1.5e-3` (`cos >= 0.9999`).

---

## 6. Milestone 1D — Full 40-Layer Headless `32k`/`264k` + Wayland `32k` + `.kvc` v2 + MTP4 Bring-Up

### 6.1 File List & Strict Ownership
- **`@judge-verifier`:** `include/qwen4/decode_graph_abi.h` (40-layer dispatch schedule, 1D preamble/LM-head/MTP PCs, `Q4DecodeConfig`, `Q4DecodeTelemetry`).
- **`@systems-io-eng` (`src/runtime/`, `src/io/`):**
  - `src/runtime/decode_scheduler.h/.cpp`: Full 40-layer Headless `32k`/`264k` (`1` pre-recorded submit, `0` disk experts) & Wayland `32k` (`4 × 10`-layer submits `<= 12 ms` each) orchestration + deadlock-free Core-0 dual-event server loop (reaping `ring_engram` CQEs + polling `gpu_req_seq` interleaved with `vkGetFenceStatus == VK_NOT_READY`, plus 1 trailing drain check after `VK_SUCCESS`).
  - `src/runtime/promo_prefetch.h/.cpp`: Wayland-only submit-boundary **native `4.5-bpw` VRAM promotion (`HQ-2` strict!)**: `<= 2` promos/block on `B1..B3` only — **hard-paused during `B0` until `engram_done_seq` posts** to prevent Probe 0.8A's `3.75–6.17 ms` HoL blocking!; `>= 2` hits/16 tok & `>= 1.25×` victim; **NEVER promotes a `Q3_SYM_E4M3` (`3.5-bpw`) RAM buffer into VRAM** — sources strictly from `.q4k` `slab_4p5` (`file_offset_4p5`, `1,773,568 B`, `format_id = 0`) into the `8`-slot `promo_staging` ring (or from a `4.5-bpw` RAM slot if any), then commits `81,920 B` ERT via `vkCmdCopyBuffer` (`#21`) + EWMA `>= 85%` (`#55`) prefetch of interior `3.5-bpw` experts into Slice 0's `32 MiB` (`24`-slot) quarantine ring + `> 30%` 32-tok `k = 8` warmup (`#32`).
  - `src/runtime/mtp_orchestrator.h/.cpp`: Parameterized 1-layer MTP (**default depth-2 `M = 3`**, A/B `--mtp-depth 3` `M = 4`, `initial_m ∈ {1, 2, 3, 4}`): runs `CB_MTP_DRAFT[0..depth-1]` on dedicated `MTP_HEAD` (`SPEC_IS_MTP=1`, zero ERT OOB) + `CB_HEADLESS_M_VERIFY` (dynamic `active_m = initial_m`) + greedy/Philox-4x32-10 acceptance + `0`-ULP `CB_GDN_ROLLBACK` (`a < initial_m`) & `gdn_state_buf_idx ^= 1` flip (`a == initial_m`: `0 µs`).
  - `src/io/kvc_io.h/.cpp`: `.kvc` v2 A/B `4 KiB` CRC32C manifest (all 7 sections incl. `20 KiB` `qsa_idx_tail` & `32 KiB` `engram_conv1d`) + pipelined bounce-pipe save/restore (**3-stage `2 MiB`** `READ_FIXED` under stock `ulimit -l = 8,192 KiB`; **3-stage `8 MiB`** `READ_FIXED` when `RLIMIT_MEMLOCK >= 12 GiB` `#46, #47`; `>= 4,096`-tok / `>= 60 s` append-only flush cadence).
  - `src/runtime/qwen4_cli_main.cpp`: `qwen4_decode` bring-up & benchmark CLI (`--mtp-depth {0|1|2|3}`, default `2` on Headless).
- **`@kernel-architect` (`shaders/decode/`, `src/gpu/pipelines/`):**
  - `decode_indirect_setup_q4.comp` (`<= 32` VGPR, `0` LDS, `16` waves; resets ONLY transient flags, never monotonic doorbells or `#32` counters).
  - `embed_hc_init_q4.comp` (`<= 24` VGPR, `0` LDS, Ind `(64, M, 1)`).
  - `final_hc_collapse_rmsnorm.comp` (`WG=(256,1,1)`, **`grid=(1,1,1)`** `#56` safe!, `<= 48` VGPR, `<= 1,024 B` LDS, `16` waves, `MSG_RTN_GET_REALTIME >= 2`; Wave-0 Lane-0 Layer-39 ReBAR poll + barrier + sequential `m = 0..active_m-1` merge + `0.25 * sum X_40` saving FP32 `h_final[m]` + Final RMSNorm).
  - `lm_head_q8_gemv_q4.comp` (`WG=(32,1,1)`, Ind `(62080, M, 1)` exact `248,320 / 4`, `<= 64` VGPR, `0` LDS, `16` waves, `>= 200 GB/s`; planar `Q8_0` block-32 `[248320, 2048]` int8 + `[248320, 64]` FP16 scales = `515.31 MiB`, `int8 / 128.0` → FP16, FP32 block dot).
  - `lm_head_argmax_topk_q4.comp` (`WG=(256,1,1)`, Ind `(256, M, 1)` + `(1, M, 1)`, `<= 32` VGPR, `<= 4,096 B` LDS; reduces into `m_rebar.lm_out[m]`, eliminating `3.97 MiB` D2H copy).
  - `mtp_fusion_norm_q4.comp` (`WG=(256,1,1)`, `grid=(1,1,1)`, `<= 48` VGPR, `<= 1,024 B` LDS) & `gdn_conv_rollback_commit.comp` (**`grid=(42,1,1)`**: WGs `0..29` GDN conv1d + WG `30` Engram conv1d + WGs `31..40` 10 QSA partial-block `qsa_idx_tail` recompute + WG `41` MTP state rollback; `<= 32` VGPR, `0` LDS, `< 8 µs`).
  - `src/gpu/pipelines/decode_graph_pipelines.h/.cpp`: Pre-recorded CB templates (`CB_HEADLESS_M1`, `CB_HEADLESS_M_VERIFY` covering `M ∈ {2, 3, 4}`, `CB_WAYLAND_BLOCK[4]`, `CB_MTP_DRAFT[3]`, `CB_GDN_ROLLBACK`).
- **`@algo-hacker` (`tests/parity/`):** `test_full_40layer_parity.cpp`, `test_mtp4_and_kvc_v2_parity.cpp`, `test_wayland_resskip_and_trace.cpp`.

### 6.2 Exact Pre-Recorded Dispatch Graph & Submit Cadence
- **Exact Dispatch Count / 40-Layer Step:** `30` GDN × `10` (`300`) + `layers.1` Engram (`3`: poll + full-GPU `W_KV_eng` GEMV + sequential gate/conv fuse) + `10` QSA × `13` (`130`) + Preamble/Head (`6`) = **`439` dispatches/step** (`<< 1,500–2,000` `[GROUND_TRUTH §3 #2]`; folded shared expert saves `-80` dispatches, split `router_fp16_gemv_q4` eliminates `~2.6–10 ms/step` of single-CU cold GDDR6 router stalls!).
- **Headless TTY (`32k`/`264k`):** `1` pre-recorded indirect submit/step (`CB_HEADLESS_M1` or `CB_HEADLESS_M_VERIFY` for `M = 3` default / `M = 4` A/B; watchdogs `200 ms` MoE / `50 ms` Engram; `disk_miss_count == 0` → `layers.1` Engram owns a 100% idle Btrfs pool).
- **Wayland `32k` Interactive (`4 × 10`-Layer Block Submits, `<= 12.0 ms`/block `< 16.6 ms` KWin `#22`):**
  - `B0 (L0..9)`: Preamble + `8` GDN + `2` QSA + `L1` Engram (NVMe promos/prefetch hard-paused until `engram_done_seq` posts!)
  - `B1 (L10..19)`: `7` GDN + `3` QSA | `B2 (L20..29)`: `8` GDN + `2` QSA | `B3 (L30..39)`: `7` GDN + `3` QSA + Final Collapse + Q8 LM Head + Argmax.
  - Watchdogs `100 ms` MoE / `20 ms` Engram; submit-boundary ERT commits strictly between blocks (`#21`, `HQ-2` native `slab_4p5` only).

### 6.3 Milestone 1D Exit Gates (Final Phase 1 Bring-Up Lock)
1. **Compile & Live ACO ISA Gate:** All 1D shaders pass `glslangValidator` + `spirv-val` + live `VK_KHR_pipeline_executable_properties` (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0`; `lm_head_q8_gemv_q4 >= 200 GB/s`).
2. **Runtime & Hardware Telemetry Gate (`>= 64` steps @ `32k` & `264k`):**
   - Exact `439` dispatches/step; `0` dynamic `vkAllocateMemory`; `/proc/meminfo` `Cached` Δ `< 16 MiB`, `SwapFree` Δ `== 0 KiB`, `major-faults == 0`, `0` `-EFAULT`/`-ENOMEM` under stock `ulimit -l = 8,192 KiB`.
   - Headless `264k`: `disk_miss_count == 0`, `1`-submit idle gap `<= 0.50 ms`, `engram_watchdog_tripped == 0`, `0` Layer-0/1 CPU misses (`HQ-3`).
   - Wayland `32k` (`4 × 10`-layer submits): every block submit `<= 12.0 ms` (`0` KWin frame drops/TDR), `0` mid-submit ERT mutations (`#21`), `0` `Q3_SYM_E4M3` RAM→VRAM promo violations (`HQ-2`), `0` NVMe promos during `L0..1` Engram window.
   - `.kvc` v2 save + pipelined restore (`32k` & `264k`, all 7 sections incl. `qsa_idx_tail`): `>= 2.0 GB/s`, `0` `-EFAULT`, A/B CRC32C recovery verified, **`max_abs_logit_diff == 0.0` (`0`-ULP)** (`#46, #47`).
3. **Numerical Parity, Parameterized MTP Rollback, `0`-ULP Repeatability & Trace Gates (`tests/parity/` 1D):**
   - `0` NaN/INF across all 40 layers & 64 steps; Layer-39 collapsed hidden `cosine_sim >= 0.999`; Q8 LM Head logits vs hybrid `.q4fx`: `cosine_sim >= 0.9995`, `max_abs_logit_diff <= 5e-2`, `KL <= 0.015` (and hybrid 4.5/3.5-bpw vs all-4.5-bpw native ref: `KL <= 0.035`, PPL Δ `<= +1.5%`); greedy Top-1 `100%` (synthetic) / `>= 98%` (real).
   - **1-Layer Parameterized MTP (`initial_m ∈ {3, 4}`, `a ∈ {1 .. initial_m}`, incl. `pos_base % 4 != 0`):** Greedy `100%` bit-exact token match vs `M = 1`; post-rollback `S_commit`, `conv_commit`, `engram_conv_commit`, `qsa_idx_tail`, and MTP state **`0`-ULP (`memcmp == 0`)** vs `M = 1`; stochastic Philox-4x32-10 `100%` acceptance parity vs M0 oracle.
   - **`0`-ULP Repeatability:** `N = 10` repeated `32k` runs produce `memcmp == 0` on all logits & tokens (`#45`).
   - **Wayland `32k` `ResSkip` & `.q4rtr` Trace Replay:** Verifies `skipped_disk_count` + `> 30%` 32-tok `k = 8` warmup (`#32`), bounded drift (`KL <= 0.02` Coding `thresh=0.04` / `KL <= 0.04` Prose `thresh=0.07`, greedy Top-1 `>= 97%`), `0` disk experts in Headless `264k` trace replay, and `0` use-after-evict (`#21`).

---

## 7. Explicit Deletion List (Inkling-Only & Falsified Paths — DO NOT IMPLEMENT)

All items below are permanently removed from the Qwen4-35B-A3B engine and MUST NOT appear in `CMakeLists.txt`, `include/qwen4/`, `shaders/`, `src/`, `tools/`, or `tests/`:

1. **TurboQuant FWHT / TQ3 / K4V3 KV Compression:** Delete `fwht128.glslh`, `src/cpu/fwht_tq.*`, `fused_rope_kvstore_tq.comp`, `flash_decode_splitk_tq3.comp`, `flash_decode_splitk_k4v3.comp`, `splitk_lse_reduce_invfwht.comp`, `fwht_sign_seed_u64`, and Lloyd-Max `C3`/`C4` tables (replaced by QSA FP8 block-4 indexer + native NVFP4 KV).
2. **40-Visit 1,024-Token Local Sliding-Window Ring (`160.625 MiB`):** Delete `local_attn_decode.comp`, `sliding_ring_write_head`, and `.kvc` local-ring section (replaced by 30 Gated DeltaNet FP32 recurrent layers).
3. **MXFP8 (`e8m0`) Routed & Dense Experts (`8,212,480 B` slots):** Delete `InkMxfp8ExpertSlot`, `src/cpu/avx2_mxfp8.*`, `SPEC_WEIGHT_FMT=1`, and all `e8m0` scale paths (replaced by uniform `1,773,568 B` 4.5-bpw NVFP4 VRAM + `1,384,448 B` 3.5-bpw zero-preserving `Q3_SYM_E4M3` cold RAM).
4. **Looped-Core Steering (`2/3/4`-Pass L6–17 Cross-Pass Gates / Chain A–B KV Split):** Delete `fused_looped_core_preattn.comp`, `CrossPassRank64Gate`, `DepthMix`, `LoopGate`, Two-Mode Core Locking, and `pass_count` (Qwen4-35B-A3B is 40 unlooped layers with 4-stream HyperConnections).
5. **Phase 0 / Battle Falsified Paths:** `prewarm_ic.comp` (`#60`), Path B multi-miss CPU+PCIe co-scheduling (`#53`), `clockARB()` (`#58`), `DEVICE_UNCACHED_BIT_AMD` on `GTT_STAGING` (`#59`), `mmap`+`mlock` expert backing (`#26`), `SQPOLL=on` (`#27`), SMT AVX2 workers (`#29`), multi-CU ReBAR polling (`#56`), and Phase 1 LoRA hooks (`lora_down_a.comp` deferred out of Phase 1 Qwen4 base bring-up).
