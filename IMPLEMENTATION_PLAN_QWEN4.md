# Qwen4-35B-A3B on RX 7600 (`gfx1102`) + Ryzen 5 5600X — Phase 1 Implementation Plan

> **Status:** LOCKED FINAL (v1.2 — Phase 1 Tech Lead `@judge-verifier`, reconciled from `@algo-hacker` (#7), `@systems-io-eng` (#8), `@kernel-architect` (#9), `@silicon-redteamer` audits (#11/#13/#18/#28), Gate 0.8D live silicon sign-off (#25/#27/#28), and verified upstream `Qwen/Qwen4-35B-A3B-FP8` `modeling_qwen4_moe.py` / `config.json` / `model.safetensors.index.json` deltas (`refs/qwen4_meta/UPSTREAM_DELTAS_PRE_1A.md`, `#31`)).
> **Immutable Anchors:** `.agents/context/GROUND_TRUTH.md`, `.agents/context/EMPIRICAL_BASELINE.md` (§1–§8), `.agents/context/DEAD_ENDS.md` (`#1–#67`, all non-`[INKLING-ONLY]` hardware/OS/ISA laws enforced), `refs/qwen4_meta/{UPSTREAM_DELTAS_PRE_1A.md,modeling_qwen4_moe.py,config.json,model.safetensors.index.json}`, and `docs/archive/IMPLEMENTATION_PLAN_inkling2mini.md` (archived intact).
> **Non-Negotiable Scope Rule:** Zero re-litigation of locked Qwen4-35B-A3B architectural decisions or `DEAD_ENDS.md #1–#67`. Zero overlapping file ownership across the 5 Phase 1 roles.

---

## 0. Live Hardware Anchors, Directory Tree, 5-Role Ownership & CMake Policy

### 0.1 Locked Empirical Silicon Constants (`marcryzen-llinus`, 2026-12-04 — Phase 0.4/0.7/0.8A–D)
All budgets, allocators, pre-flight checks, and exit gates anchor to live telemetry on `marcryzen-llinus` (CachyOS Linux `7.3.6-3-cachyos`, Mesa `26.3.1` RADV ACO, Vulkan `1.4.363`, RX 7600 `gfx1102`, Ryzen 5 5600X 6C/12T no iGPU, `15.55 GiB` usable DDR4, multi-device Btrfs `Data,single` pool across `nvme0n1p2` X15 Lite 234.5G + `nvme1n1` Netac NV3000 465.8G = `~701G` total / `~128G` free, no second mountpoint):

| Hardware / Phase 0.8 Parameter | Locked Live Value | Engineering Rule |
| :--- | :--- | :--- |
| **VRAM (`sysfs`)** | **`7.984 GiB`** (`8,176 MiB` = `8,573,157,376 B`) | Single Bidirectional `2 MiB` BDA Arena clamped to `floor_2MiB(sysfs_vram - os_reserve - fixed)`: `6,172 MiB` HL M=1 / `5,462 MiB` HL MTP / `4,280 MiB` WL 32k (`#38, #52`). |
| **GTT (`sysfs`)** | **`7.775 GiB`** (`7,961 MiB` = `8,347,820,032 B`) | Vulkan GTT strictly `128 MiB` `GTT_STAGING` (`MemType[5]`) + `2 MiB` `M_REBAR` (`MemType[10]`/`[8]`) = **`130 MiB` (`1.633% <= 2.0%`)**. Never import the `5.5–10.7 GiB` CPU `MAP_HUGETLB` pool into Vulkan (`#19`). |
| **Usable DDR4** | **`15.55 GiB`** (`15,922 MiB` = `16,304,336 KiB`) | Headless 264k MTP cold `3.5-bpw` payload `10.230 GiB` actual KV (`10.666 GiB` conservative KV) + `141 MiB` 8-way AVX2 CLOCK Engram row cache → **`2.96 GiB` (`2.53 GiB` conserv.) free DDR4**, `0` disk experts, `SwapFree` Δ `== 0 KiB` (`#26`). |
| **GDDR6 Streaming Ceiling** | **`251–255 GB/s`** stock (`252 GB/s` ref) | Proven `v_pk_fma_f16` NVFP4 GEMV = **`208.3 GB/s`** (`82.7%`); Gate 0.8D-1 DeltaNet = **`238.1 GB/s`** (`94.5%`); Gate 0.8D-2 Indexer = **`222.0 GB/s`**. |
| **PCIe 4.0 x8 H2D** | **`14.21 GB/s`** (4-region `vkCmdCopyBuffer`) | `1.691 MiB` (`1,773,568 B`) NVFP4 H2D + `35 µs` launch = **`159.8 µs`** reference ceiling. |
| **Probe 0.8B & Gate 0.8D-CPU (5c No-SMT AVX2)** | `4.5-bpw M=1..4`: `84.9–115.5 µs`<br>**`3.5-bpw M=1..4`: `74.9 / 83.6 / 98.8 / 108.1 µs`**<br>`3.5-bpw M=5..6`: `184.7 / 190.6 µs` | **`M_break = 4` locked on live silicon** for BOTH `4.5-bpw` & `3.5-bpw` (`0` spills, `MXCSR=0x1f80`, subnormal ratio `0.934`, Cores 1–5 No-SMT; Core 0 coord `#29`). Path B multi-miss co-scheduling permanently disabled (`#53`). |
| **Probe 0.8A & Gate 0.8D-IO (12 GiB Btrfs `O_DIRECT` `chattr +C`)** | Expert IDLE: `p50=1290.2 \| p99=6146.5 µs`<br>Engram `QD=16`: `305.0–583.9 µs`<br>Engram `QD=48` (`M=3`): **`p50=1329.3 \| p99=1884.8 µs`**<br>Engram `QD=64` (`M=4`): `p50=1691.5 \| p99=2217.1 µs`<br>Engram `QD=16 \|\| BG QD=2/4`: `3750.9 / 6172.9 µs` | Pooled DRAM-less NVMe caps at **`~37k` random 4 KiB IOPS** (`#64, #65`). **Primary Mode = Headless 0-Disk-Expert Hybrid Precision** + **MTP Depth-2 (`M=3`) default** + **`140 MiB` Headless (`35 MiB` Wayland) 8-way AVX2 CLOCK `Q8_0_BLK32` row cache** (`1,048,576` hot rows in DDR4!). |
| **OS Limits & `io_uring`** | Stock `ulimit -l = 8,192 KiB` (`8 MiB`) | `SQPOLL=off`, `SINGLE_ISSUER \| DEFER_TASKRUN` (`#27`). Under stock `ulimit -l`, `ring_engram` (`256 KiB`) + `ring_bulk` (**`6 MiB` = 3-stage `2 MiB`** `READ_FIXED`) total `~6,528 KiB < 8,192 KiB` (zero-sudo compliant; **NEVER `mlock()`** THP fallback when `RLIMIT_MEMLOCK < pool_bytes`). Configured host (`>= 12 GiB` memlock) registers full `1 GiB` slices & scales `.kvc` v2 to 3-stage `8 MiB` `READ_FIXED`. |
| **GPU Clock & ReBAR Coherency** | **`clockRealtimeEXT()`** (`100 MHz`, `10 ns`/tick)<br>**`MemType[10]` `0xce`** (`AMD_UC` → `[8]` `0xc6`) | **BAN `clockARB()`** (`HW_REG_SHADER_CYCLES` 20-bit wrap `#58`). `DEVICE_COHERENT_BIT_AMD \| DEVICE_UNCACHED_BIT_AMD` strictly on `2 MiB` `M_REBAR` (`<2 µs` GPU wakeup); **NEVER** on `128 MiB` `GTT_STAGING` (`MemType[5]` `0x0e` `#59`). Single-WG Wave-0 Lane-0 polling ONLY (`#56`). |
| **VGPR / LDS / ACO Tooling** | `128 KB` VGPR/SIMD (`1,024` VGPRs), `64 KiB` max LDS/WG (`128 KiB`/WGP), `DenormPreserve 16` | Live **`VK_KHR_pipeline_executable_properties`** ACO ISA audit on every pipeline (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0` `#1, #52, #62`). |

### 0.2 Target Model Invariants — Verified Upstream `Qwen/Qwen4-35B-A3B` (`config.json`, `modeling_qwen4_moe.py`)
- **Topology:** `40` unlooped layers driven by `Q4kFileHeader.layer_types_mask` (`0x0000008888888888ULL` = `10 × [3 Gated DeltaNet (L % 4 ∈ {0, 1, 2}) + 1 QSA (L % 4 == 3)]`, Qwen 4.x future-proof up to `64` layers).
- **Dimensions:** `hidden_dim = 2,048`, `moe_inter = 512`, `vocab_size = 248,320`, `eos_token_id = bos_token_id = 248,044`, `4`-stream Gated-Residual HyperConnections (`hc_count = 4`, `hc_lowrank = 256`, `X_L ∈ R^{4 × 2048}` FP32, `Qwen4MoeTextGatedResidual` — NOT Sinkhorn-Knopp!).
- **MoE:** `256` routed + `1` shared expert (`shared_expert_intermediate_size = 512`, `shared_expert_gate`) per layer → **`10,240` routed experts** (`3 × 2048 × 512 = 3,145,728` weights/expert), `top_k = 8`.
- **Gated DeltaNet (`30` layers):** `H_k = 16`, `H_v = 32`, `d_k = d_v = 128`, `mamba_ssm_dtype = "float32"` → `30 × 32 × 128 × 128 × 4 B = 60.000 MiB` (`+ 60.000 MiB` `S_work` ping-pong for `0`-ULP MTP rollback). `Qwen4MoeTextRMSNormGated` uses **plain `weight` (NO `+1.0`)** + **`sigmoid(z_t)`** (`output_gate_type = "sigmoid"`).
- **QSA (`10` main layers + `1` MTP layer = `11` QSA layers total):** `16` Q heads / `2` KV heads, `head_dim = 256`, `q_proj` is **`2×` (`[2048 → 8,192]`: `[Q, gate]`)**, `q_norm`/`k_norm` (`+1.0`), **`qsa_rotary_dim = 64`** (partial M-RoPE `rope_theta = 10_000_000`, `[64..255]` `0`-ULP passthrough), `index_qk_proj` (`[q_idx: 4×128, k_idx: 1×128]`), `indexer_compress_ratio = 4`, `indexer_budget = 2,048` tokens (`512` blocks) over native **NVFP4 KV** (`36 KiB` / 64-tok page).
- **`layers.1` PLE / Engram (`ple_layer_ids = [2]` 1-indexed → `ple_layer_mask = 0x2ULL` 0-indexed):** Key `layers.1.ple.ple_embedding.ngram_embedding.shard_0..127` (`160,003,584 × 128`, `8` bigram + `8` trigram prime-mod hashes with **`eos_token_id = 248044`** segment reset, `O_DIRECT` `.engram` v1 defaulting to **`Q8_0_BLK32`** `136 B`/row = `128 B` int8 + `4 × FP16` scales, `0 B` dead pad, `20.35 GiB`). Executes at **Layer-1 ENTRY** (BEFORE `layers.1.attn_hyper_connection` & DeltaNet — hides behind Layer 0 ONLY!), with **`conv_dilation = 3`** (`short_conv_state_len = 9` tokens = **`288 KiB` FP32** across `8,192` channels) and signed-sqrt gating.
- **1-Layer MTP (`mtp.layer_types = ["full_attention"]` — Strictly QSA `layer 10`, NO GDN MTP branch):** Parameterized depth (`default = 2` → `M = 3`, `QD <= 48` Engram; A/B `depth = 3` → `M = 4`, `QD <= 64` Engram; `initial_m ∈ {1, 2, 3, 4}`), dedicated `<= 650 MiB` `MTP_HEAD` (`~475 MiB` weights incl. `256` NVFP4 experts + `158 MiB` L10 QSA KV/indexer = `633 <= 650 MiB`, bypassing `80 KiB` ERT via `SPEC_IS_MTP=1`), `0`-ULP rollback across 30 GDN + 1 Engram conv + 11 QSA indexer tails.
- **Hybrid Quant Invariants (`HQ-1..HQ-5`):** Immutable `format_id` (`0=NVFP4_4_5BPW`, `1=Q3_SYM_E4M3`) sealed in `.q4k` + `Q4ErtEntry`; boundary layers **`L0, L1, L38, L39`** (`1,024` experts) pinned as `PINNED_STATIC` in Hot `4.5-bpw` VRAM (zero extra VRAM/DDR4, zero Layer 0/1 CPU contention during Engram I/O); `Q3_SYM_E4M3` cold RAM buffers **hard-forbidden** from ever copying into VRAM (`Q4Error::INVALID_PROMO_FORMAT`); Milestone 1A 4-slice KLD/OOD shift gate (`in-dist <= 0.055`, `OOD <= 0.072`).

### 0.3 Master Directory Tree & Strict Zero-Overlap 5-Role File Ownership Matrix

| Role | Exclusive Owned Paths (No Other Role May Write) | Phase 1 Responsibility |
| :--- | :--- | :--- |
| **`@judge-verifier`** | `IMPLEMENTATION_PLAN_QWEN4.md`, `CMakeLists.txt`, `cmake/*`, `include/qwen4/*` | Root CMake, SPIR-V build rules, compiler flags, unified C++/GLSL-mirrored ABI headers (`static_assert` verified), CTest exit gates. |
| **`@systems-io-eng`** | `phase0/qwen4_engram_qd64_probe.cpp`, `phase0/qwen4_avx2_q3_probe.cpp`, `tools/q4_packer/*`, `src/runtime/*`, `src/io/*`, `src/cpu/*` | Gate 0.8D probes (PASSED), BF16-default (+ optional block-FP8) `.q4k`/`.engram` packers & inspector, pre-flight, Vulkan init, BDA Arena, GTT staging, `M_REBAR`, `80 KiB` ERT, `1 GiB`-sliced `io_uring`, `140 MiB`/`35 MiB` 8-way AVX2 CLOCK Engram row cache, 5-core AVX2 (4.5 & 3.5-bpw), CPU QSA NVFP4 KV ref, 1C/1D schedulers, `.kvc` v2 I/O, parameterized MTP host orchestrator. |
| **`@kernel-architect`** | `shaders/*`, `src/gpu/pipelines/*` | Gate 0.8D 4 GPU probe shaders + `gate08d_isa_probe_main.cpp` (PASSED), all GLSL `.glslh`/`.comp` kernels (incl. split HC `W_down`/`W_up` & Symmetric Split-D `64×32` FA-2), `<= 5 ms` startup ACO self-tests, forced-Wave32 pipeline compiler, live `VK_KHR_pipeline_executable_properties` ISA auditor, pre-recorded CB builders. |
| **`@algo-hacker`** | `tools/oracle/*`, `tests/parity/*` | Real HF `Qwen4-35B-A3B` (`tiktoken` locked, exact `modeling_qwen4_moe.py` math) + seeded stress Python FP64/FP32 M0 oracle, Milestone 1A 4-slice KLD/OOD gate, `.q4fx` golden & `.q4rtr` routing trace generators, packer manifest interface, all 1B/1C/1D C++ numerical parity & determinism test harnesses. |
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
  - **Gate 0.8D (PASSED):** `qwen4_engram_qd64_probe` (`phase0/`), `qwen4_avx2_q3_probe` (`phase0/`), `gate08d_isa_probe` (`src/gpu/pipelines/gate08d_isa_probe_main.cpp`)
  - **1A:** `qwen4_abi` (`INTERFACE`, `include/qwen4/`), `q4_packer`, `q4_inspect` (`tools/q4_packer/`)
  - **1B:** `qwen4_cpu`, `qwen4_io`, `qwen4_pipelines`, `qwen4_runtime`, `selftest_1b`, `test_quant_avx2_parity`, `test_q4_pack_roundtrip`, `test_engram_hash_cpu_parity`, `test_qsa_nvfp4_kv_cpu_parity`
  - **1C:** `test_slice_a_deltanet_engram_parity`, `test_slice_b_qsa_parity`
  - **1D:** `qwen4_decode` (`src/runtime/qwen4_cli_main.cpp`), `test_full_40layer_parity`, `test_mtp4_and_kvc_v2_parity`, `test_wayland_resskip_and_trace`
- **CTest Registration:** `ctest --output-on-failure -L <08D|1A|1B|1C|1D>` executes every milestone's compile, live ACO ISA, runtime telemetry, and numerical parity gates.

---

## 1. Unified Binary, Buffer & Shader ABI Contracts (`include/qwen4/` & `shaders/common/`)

Every structure below is **little-endian**, **zero-implicit-padding**, verified by C++ `static_assert(sizeof(...) == ...)` and `offsetof(...)`, and mirrored identically in GLSL `std430` (`shaders/common/qwen4_types.glslh`) and Python `struct` (`tools/oracle/`).

### 1.1 Exact Upstream Mathematical, Quantization & Numeric Contracts (`modeling_qwen4_moe.py` Verified)

1. **Hot VRAM Native `4.5`-bpw NVFP4 (`e2m1` + `1 B e4m3fn` per 16 weights, `#18, #28`):**
   - `e2m1` nibble `n ∈ 0..15`: sign `bit 3`, magnitude `n & 7 ∈ {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`.
   - `e4m3fn` unsigned scale byte `b`: `(b & 0x7F) == 0x7F` masked strictly to `0.0f` (blocks NaN); `e == 0` → `m * 2^-9`; `e ∈ 1..15` → `(1 + m/8) * 2^(e-7)` (max `0x7E = 448.0f`).
   - **GPU Overflow/Denormal-Free Split-Scale Unpack (`DenormPreserve 16`, `#18`):**
     - `e2m1`: `h = ((n & 7u) << 9) | ((n & 8u) << 12)` → `unpackFloat2x16(h0 | (h1 << 16)) * f16vec2(1024.0)` (`2^10`).
     - `e4m3fn` scale: `h_s = ((b & 0x7Fu) == 0x7Fu) ? 0u : ((b & 0x7Fu) << 7)` → `unpackFloat2x16(h_s0 | (h_s1 << 16)) * f16vec2(4096.0)` (`2^4`, max `7,168.0 << 65,504`; total factor `2^14 = 16,384`, zero FTZ on `0x0200` and subnormals).
     - **Mandatory FP32 Scale-Apply Widening:** `acc_f32 = fma(float(dot_f16), float(scl_x16), acc_f32)` (never `dot_f16 * scl_x16` in FP16).
   - **CPU Zen 3 AVX2:** `vpshufb` `2× e2m1` signed int8 LUT + `1 KiB` L1d normal-FP32 `E4M3_LUT[256]` (`0x7F`/`0xFF` → `0.0f`; zero FP32 subnormal traps `#28`).
2. **Cold RAM `3.5`-bpw `Q3_SYM_E4M3` (`3.0` bpw split-plane codes + `0.5` bpw block-16 `e4m3fn` scales, `#66`):**
   - **Zero-Preserving Dyadic Codebook (`Q3_MAG_LUT[4]`):** Exact dyadic normal floats **`{0.0f, 0.25f, 0.5625f, 1.0f}`** (`{0, 4, 9, 16}/16`), thresholds **`{0.125f, 0.40625f, 0.78125f}`**, canonical `q_hi = 0` when `q_lo == 0` (Gate 0.8D-CPU live proof: `|mean_bias| < 1e-6`, `SiLU cos = 0.9883`, `74.9–108.1 µs` `M=1..4`).
   - **Bit-Packing per 16-weight block:** `4 B q_lo` (`bits [2k+1:2k]`) + `2 B q_hi` (`bit k`) + `1 B scl` (unsigned `e4m3fn`).
   - **Dequant Equation:** `w_hat = tensor_scale * decode_e4m3fn(scl[g]) * ((-1)^{q_hi} * Q3_MAG_LUT[q_lo])`.
3. **RMSNorm (`+1.0` Zero-Centered) vs. Gated DeltaNet `RMSNormGated` (Plain `weight` + `sigmoid(z_t)`):**
   - **`Qwen4MoeTextRMSNorm` (`modeling_qwen4_moe.py:76-96`):** Used for all HC `hc_norm` (`group_size=2048` over `[8192]`), PLE `norm_key`/`norm_query`/`norm_conv` (`group_size=2048`), QSA `q_norm`/`k_norm`, indexer `q_layernorm`/`k_layernorm`, and MTP `pre_fc_norm_{embedding,hidden}`:
     `out = rsqrt(mean(x_f32^2) + 1e-6) * x_f32 * (1.0f + weight_f32)`.
   - **`Qwen4MoeTextRMSNormGated` (`modeling_qwen4_moe.py:104-120, 496` — Gated DeltaNet ONLY):** Standard RMSNorm (**plain `weight`, NO `+1.0` offset!**) multiplied by **`sigmoid(z_t)`** (`output_gate_type = "sigmoid"` overrides `hidden_act = "silu"`!):
     `y_t = (weight * (o_t * rsqrt(mean(o_t^2) + 1e-6))) * sigmoid(z_t)`.
4. **Gated DeltaNet (`30` layers, `L % 4 ∈ {0, 1, 2}`, strictly FP32 `mamba_ssm_dtype = "float32"`):**
   - `(q_raw, k_raw, v_raw, z_t, a_t, b_t) = Proj(u_t)`; causal depthwise `conv1d` (`K_conv = 4`) + `SiLU` on `(q_raw, k_raw, v_raw)`.
   - L2-norm (`eps = 1e-6`): `k_t = k_conv / sqrt(‖k_conv‖_2^2 + eps)`, `q_t = (q_conv / sqrt(‖q_conv‖_2^2 + eps)) / sqrt(128.0f)` (GQA `h_k = h_v / 2`).
   - Gates per head `h ∈ 0..31`: `softplus(x) = (x <= 20.0f) ? log1p(exp(x)) : x`; `alpha_t = exp(-exp(A_log[h]) * softplus(a_t[h] + dt_bias[h]))`; `beta_t = sigmoid(b_t[h])`.
   - Delta rule (shared via `deltanet_math.glslh`, `0`-ULP verified in Gate 0.8D-1):
     `S_dec = alpha_t * S_{t-1}`; `v_pred = S_dec^T · k_t`; `delta = beta_t * (v_t - v_pred)`; `S_t[i,j] = fma(k_t[i], delta[j], S_dec[i,j])`; `o_t = S_t^T · q_t`; `y_t = RMSNormGated_PlainWeight_Sigmoid(o_t, z_t)`; `out_t = W_o · y_t`.
   - **`0`-ULP Parameterized MTP Rollback (`initial_m ∈ {1, 2, 3, 4}`, Zero `60 MiB` Copy):** Ping-pong `S_buf[0/1]`, `conv_buf[0/1]`, `engram_conv_buf[0/1]`, `qsa_idx_tail_buf[0/1]` via `cur = gdn_state_buf_idx`. During verify, `cur` is strictly read-only; kernels write `cur ^ 1` and save FP32 replay inputs for `m = 0..initial_m-2`. If `a == initial_m`, flip `cur ^= 1` (`0 µs`); if `a < initial_m`, `CB_GDN_ROLLBACK` (`mtp_commit_count = a`) replays strictly `m = 0..a-1` from `cur` → `cur ^ 1` across `30` GDN + `1` Engram dilated conv + **`11` QSA indexer tails (`0..9` main + `10` MTP)**, then flips `cur ^= 1` (`memcmp == 0` vs `M = 1`).
5. **4-Stream Gated-Residual HyperConnections (`Qwen4MoeTextGatedResidual`, `modeling_qwen4_moe.py:1491-1520, 1547-1572, 1675` — NOT Sinkhorn-Knopp!):**
   - Input expansion: `X_0 = embed_tokens(tok_id).repeat(1, 1, 4)` (`[4, 2048]` FP32, `32 KiB/tok`).
   - Each sublayer HC (`attn_hyper_connection`, `mlp_hyper_connection`, `hc_lowrank = 256`, `W_down [256, 8192]` & `W_up [8192, 256]` stored in NVFP4):
     1. `h_norm = hc_norm(X)` (group RMSNorm `+1.0`, `group_size = 2048`)
     2. `z_256 = silu((W_down @ h_norm) / 4.0f)` (full-32-CU NVFP4 GEMV)
     3. `w = sigmoid(W_up @ z_256)` (reshaped `[4, 2048]`); `mixed_input = mean_{s=0..3}(w[s] ⊙ h_norm[s])` (`[2048]`, fused in `hc_wup_mix_nvfp4`)
     4. `inj = 2.0f * sigmoid((W_inj @ h_norm) / 4.0f)` (`[4]` scalars; `W_inj [4, 8192]` FP16)
     5. Post-sublayer writeback: `X_next[s] = X[s] + inj[s] * sublayer_out` (`s ∈ 0..3`).
   - **Final Readout (`hyper_connection_mixer`, `use_combine = False`, line `1675`):** Runs steps 1–3 above on `X_40` → `h_final [2048]` fed **directly into `lm_head`** (**NO extra final RMSNorm** before `lm_head`!).
6. **`layers.1` PLE / Engram (`Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`, `modeling_qwen4_moe.py:750-990, 1547-1550`):**
   - **Placement:** Executes at **Layer-1 ENTRY** (BEFORE `layers.1.attn_hyper_connection` & Layer-1 DeltaNet): `X_1 = X_1 + ple(X_1, ple_input_ids, cache)` — hides behind **Layer 0 ONLY**!
   - **Deterministic Hashing & Segment Reset:** Pad / reset token is **`eos_token_id = 248044`** (NOT `0`!). `_shift_right_ignore_eos` resets `(t_{-1}, t_{-2})` to `248044` across any `248044` boundary. `16` head primes = `_find_nth_prime_after(9_999_999, 1..16)` (`sum` padded divisible by `512` = `160,003,584`); `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes` loaded verbatim from checkpoint buffers into `EngramFileHeader`:
     - Bigram (`h ∈ 0..7`): `row_h = ((t_0 * m_0) ^ (t_{-1} * m_1)) % V_h + offset_h`
     - Trigram (`h ∈ 8..15`): `row_h = ((t_0 * m_0) ^ (t_{-1} * m_1) ^ (t_{-2} * m_2)) % V_h + offset_h`
   - **Sharding & `Q8_0_BLK32` Unpack:** `engram_packer` concatenates `ngram_embedding.shard_0..127` in order and applies `ngram_embedding.weight_scale` before packing `Q8_0_BLK32` (`136 B`/row = `128 B` signed `int8` + `4 × FP16` block-32 scales, `0 B` dead pad; `row_f32[32b+i] = float(q[32b+i]) * float(scl[b])`). Core 0 probes the **`140 MiB` HL (`35 MiB` WL) 8-way AVX2 CLOCK row cache** first and issues `O_DIRECT` `READ_FIXED` ONLY for cache-miss rows (deduped by `page_idx`, `QD <= 48` default `M=3` / `QD <= 64` A/B `M=4`).
   - **Gating & Dilated Conv1D (`K = 4, conv_dilation = 3 → short_conv_state_len = 9` tokens = `288 KiB` FP32 across `8,192` ch):**
     - `E = concat(row_0..row_15) ∈ R^{2048}`; full-32-CU NVFP4 `W_KV_eng [10240, 2048]` computes `key_proj(E)` (`[4, 2048]`) and `value_proj(E)` (`[2048]`).
     - `key_normed = norm_key(key_proj(E))` (`+1.0`), `query_normed = norm_query(X_1)` (`+1.0`).
     - `g = (key_normed * query_normed).sum(-1, keepdim=True) / sqrt(2048.0f)` → **signed-sqrt compression**: `g = sqrt(max(|g|, 1e-6f)) * sign(g)`.
     - `gated_val = sigmoid(g) * value.unsqueeze(-2)` (`[4, 2048] → [8192]`); `gated_val_normed = norm_conv(gated_val)` (`+1.0`).
     - `ple_out = gated_val + causal_conv1d_silu(gated_val_normed, K=4, dilation=3)` (using ping-pong `engram_conv_buf[2][9][8192]` FP32 = `576 KiB` total, rollback-safe!).
7. **QSA (`11` layers total: `0..9` main + `10` MTP, `16Q/2KV`, `head_dim = 256`, `qsa_rotary_dim = 64` — `modeling_qwen4_moe.py:1292-1488`):**
   - **`2×` Gated `q_proj`:** `q_proj [2048 → 8,192]` splits per head (`chunk(2, dim=-1)`) into `Q [16, 256]` and `gate [16, 256]`. Apply `q_norm` & `k_norm` (`+1.0`) → partial M-RoPE (`rope_theta = 10_000_000`, `int32` pos + `FP32` trig `#6`; dims `[0..63]` rotated, dims `[64..255]` `0`-ULP passthrough; for text-only Phase 1 `pos_t == pos_h == pos_w` interleaved `[11,11,10]` collapses identically to 1D partial RoPE) → native NVFP4 block-16 KV quant → Top-512 sparse attention (`inv_sqrt_d = 0.0625f`) → **`attn_output = attn_output.reshape(..., 4096) * sigmoid(gate)`** → `o_proj`.
   - **`index_qk_proj` (`[2048 → 640]`):** Output slice order is **`[q_idx: 4 × 128 = 512, k_idx: 1 × 128 = 128]`**:
     - `q_idx`: `q_layernorm (+1.0)` → partial RoPE (`64` dims rotated of `128`).
     - `k_idx` block-4 compression (`indexer_compress_ratio = 4`): **FP32 mean-pool 4 raw `k` keys → `k_layernorm (+1.0)` → partial RoPE using group-start `(cos_0, sin_0)`** → store `128 B` signed FP8 `e4m3fn` (`e4m3 * 8.0` GPU unpack, `DenormPreserve 16`) + `2 B` FP16 scale (`42` slabs = `84 MiB` for 10 main QSA layers @ `264k`).
     - **Exact Score (`line 1356-1357`):** `scores = relu(q_idx @ k_idx^T).sum(head=0..3) / sqrt(128.0f)`. Canonicalize `-0.0f → +0.0f`; mandatory sink + recent blocks forced to `+INF`; future tokens `-INF`; Top-512 maximizes `(score_blk[b], -b)` (lowest `block_id` wins ties), sorted ascending by `block_id`.
   - **`0`-ULP Partial-Block Indexer Rollback (`11` QSA layers):** Ping-pong `qsa_idx_tail_buf[2][11][4][128]` FP32 (`44 KiB`) + `qsa_idx_tail_replay[11][3][128]` FP32 (`16.5 KiB`) preserve exact raw pre-mean-pool FP32 `k_idx` vectors for committed tokens inside partial block `pos_base >> 2` (group-start position `(pos_base >> 2) << 2` gives exact `(cos_0, sin_0)` deterministically!).
8. **1-Layer Parameterized MTP (`mtp.layer_types = ["full_attention"]` — Strictly QSA `layer 10`):**
   - `mtp_use_dedicated_embeddings = false`; fusion computes `u_mtp = mtp.fc_embedding(pre_fc_norm_embedding(embed(tok))) + mtp.fc_hidden(pre_fc_norm_hidden(h_prev))` (`+1.0` norms), expands via `.repeat(1, 1, 4)` → `mtp.layers.0` (`attn_hyper_connection` + QSA `layer 10` + `mlp_hyper_connection` + `256` NVFP4 routed experts + shared expert) → `mtp.hyper_connection_mixer` → shared Q8 `lm_head`.
   - Dedicated `MTP_HEAD` (`<= 650 MiB` outside BDA Arena): `433.0 MiB` (`256` NVFP4 experts at `mtp_experts_base`) + `~42.0 MiB` MTP dense/HC/QSA/shared = **`~475.0 MiB`** weights + `148.0 MiB` (`74` slabs) L10 QSA NVFP4 KV + `10.0 MiB` (`5` slabs) L10 FP8 indexer = **`633.0 MiB <= 650.0 MiB`**!
   - `router_top8_ert_dispatch_q4` compiles with **`SPEC_IS_MTP = 1`** (bypasses `80 KiB` ERT, sets `vram_slot_idx = expert_id`, `has_cpu_misses = 0`, `arena_base = mtp_experts_base`).
   - Parameterized depth: **default `depth = 2` (`M = 3`, `QD <= 48` Engram)**, A/B **`depth = 3` (`M = 4`, `QD <= 64` Engram)** (`initial_m ∈ {1, 2, 3, 4}`). Greedy lowest-`vocab_id` tie-break; stochastic deterministic per-position **Philox-4x32-10**.
9. **Hybrid Quant Invariants (`HQ-1..HQ-5`):**
   - **HQ-1:** Immutable `format_id` (`0=NVFP4_4_5BPW`, `1=Q3_SYM_E4M3`) in `Q4kExpertSlotEntry.sealed_format_id` and `Q4ErtEntry.word0[4]`; `L0, L1, L38, L39` (`1,024` experts) sealed `BOUNDARY_4P5_SEALED = 1`, `format_id = 0` (`slab_3p5_expert_count = 9,216`).
   - **HQ-2:** `tier == LOC_VRAM_SLOT => format_id == 0` ALWAYS; promoting a `Q3_SYM_E4M3` RAM slot into VRAM is hard-forbidden (`Q4Error::INVALID_PROMO_FORMAT`); Wayland VRAM promos source strictly from `.q4k` `slab_4p5`.
   - **HQ-3:** All `1,024` boundary experts (`L0, L1, L38, L39`, `1,732.0 MiB`) pinned `PINNED_STATIC` in Hot `4.5-bpw` VRAM across all profiles (`>= 1,968` hot slots even at HL 264k MTP conservative floor → `0 B` extra VRAM/DDR4, `0` disk experts at HL 264k, `0` L0/L1 CPU misses during Engram I/O).
   - **HQ-4:** Milestone 1A 4-slice KLD/OOD gate (`tools/oracle/q4_kld_gate.py`): **`in-dist KLD <= 0.055`**, **`OOD KLD <= 0.072`** (before 1B).
   - **HQ-5:** Zero silent re-quantization across packer, runtime, or oracle.

### 1.2 `.q4k` v1.2 Future-Proof Hybrid Binary Format (`include/qwen4/q4k_format.h` — 4 KiB `O_DIRECT` + 64 KiB Planes)
All section offsets/sizes are multiples of `4,096 B`; all internal weight/scale sub-planes are `64 KiB`-aligned (`>= 128 B` `#16`). Header embeds Qwen 4.x topology (`layer_types_mask`, `ple_layer_mask`, `indexer_budget`, `indexer_compress_ratio`, `qsa_rotary_dim`, `hc_lowrank`, `mtp_depth_default`) so future Qwen 4.5/4.6 checkpoints drop in without engine rewrites:

- **Section 0 — `Q4kFileHeader` (Offset `0x0000`, `4,096 B`):**
  ```cpp
  struct alignas(64) Q4kFileHeader {
      char     magic[8];              // +0x000: "Q4K00001"
      uint16_t version_major;         // +0x008: 1
      uint16_t version_minor;         // +0x00A: 2
      uint32_t header_size;           // +0x00C: 4096
      uint32_t flags;                 // +0x010: bit0=HAS_3P5, bit1=HAS_4P5, bit2=HAS_MTP, bit3=SYNTHETIC, bit4=HAS_SHA256, bit5=FP16_DENSE_SCL, bit6=SRC_BF16, bit7=SRC_FP8_BLOCK128
      uint32_t vocab_size;            // +0x014: 248320
      uint32_t eos_token_id;          // +0x018: 248044 (PLE pad / segment reset)
      uint32_t hidden_dim;            // +0x01C: 2048
      uint32_t moe_inter;             // +0x020: 512
      uint32_t num_layers;            // +0x024: 40 (up to 64 for Qwen 4.x)
      uint32_t qsa_q_heads;           // +0x028: 16
      uint32_t qsa_kv_heads;          // +0x02C: 2
      uint32_t qsa_head_dim;          // +0x030: 256
      uint32_t qsa_rotary_dim;        // +0x034: 64 (partial M-RoPE [0..63], passthrough [64..255])
      uint32_t indexer_n_heads;       // +0x038: 4
      uint32_t indexer_head_dim;      // +0x03C: 128
      uint32_t indexer_budget;        // +0x040: 2048 tokens (= 512 blocks)
      uint32_t indexer_compress_ratio;// +0x044: 4
      uint32_t gdn_k_heads;           // +0x048: 16
      uint32_t gdn_v_heads;           // +0x04C: 32
      uint32_t gdn_head_dim;          // +0x050: 128
      uint32_t hyperconn_streams;     // +0x054: 4
      uint32_t hc_lowrank;            // +0x058: 256
      uint32_t ple_conv_dilation;     // +0x05C: 3 (short_conv_state_len = (4-1)*3 = 9)
      uint32_t experts_per_layer;     // +0x060: 256
      uint32_t top_k;                 // +0x064: 8
      uint32_t mtp_depth_default;     // +0x068: 2 (M=3 default; runtime A/B supports 1..3 -> M=2..4)
      uint32_t slot_4p5_bytes;        // +0x06C: 1773568 (0x1B1000 = 433 * 4096)
      uint32_t slot_3p5_bytes;        // +0x070: 1384448 (0x152000 = 338 * 4096)
      uint32_t total_routed_experts;  // +0x074: 10240 (or 256 for 1L)
      uint32_t slab_3p5_expert_count; // +0x078: 9216 (L2..37 only; L0,L1,L38,L39 sealed 4.5-bpw HQ-3)
      uint32_t dense_tensor_count;    // +0x07C
      uint32_t mtp_tensor_count;      // +0x080
      uint32_t rope_theta_u32;        // +0x084: 10000000
      uint64_t layer_types_mask;      // +0x088: bit L: 0=linear_attn, 1=full_attn (0x0000008888888888ULL)
      uint64_t ple_layer_mask;        // +0x090: 0-indexed bit L: 1=has PLE (0x0000000000000002ULL for L1)
      uint64_t slot_index_offset;     // +0x098: 4096 (8 B-aligned, zero implicit padding)
      uint64_t slot_index_bytes;      // +0x0A0: 655360 (10240 * 64)
      uint64_t dense_manifest_offset; // +0x0A8: 659456
      uint64_t dense_manifest_bytes;  // +0x0B0: 4 KiB-padded (N * 64)
      uint64_t pinned_static_offset;  // +0x0B8: 4 KiB-aligned
      uint64_t pinned_static_bytes;   // +0x0C0: <= 1,635,778,560 (1,560 MiB)
      uint64_t mtp_head_offset;       // +0x0C8: 4 KiB-aligned
      uint64_t mtp_head_bytes;        // +0x0D0: <= 524,288,000 (500 MiB weights; 650 MiB VRAM incl. L10 QSA state)
      uint64_t embed_table_offset;    // +0x0D8: 4 KiB-aligned
      uint64_t embed_table_bytes;     // +0x0E0: <= 1,017,118,720 (970 MiB FP16 host RAM)
      uint64_t slab_4p5_offset;       // +0x0E8: 4 KiB-aligned
      uint64_t slab_4p5_bytes;        // +0x0F0: 10240 * 1773568 = 18,161,336,320 (16.914 GiB)
      uint64_t slab_3p5_offset;       // +0x0F8: 4 KiB-aligned
      uint64_t slab_3p5_bytes;        // +0x100: 9216 * 1384448 = 12,759,072,768 (11.883 GiB)
      uint8_t  model_sha256[32];      // +0x108: SHA-256 over Sections 3..7
      uint8_t  engram_sha256[32];     // +0x128: binds .q4k to .engram
      uint32_t header_crc32c;         // +0x148: CRC32C of bytes [0x000..0x148)
      uint8_t  reserved[3764];        // +0x14C..0xFFF: zero-padded to exact 4,096 B
  };
  static_assert(sizeof(Q4kFileHeader) == 4096);
  static_assert(offsetof(Q4kFileHeader, qsa_rotary_dim) == 0x034);
  static_assert(offsetof(Q4kFileHeader, layer_types_mask) == 0x088);
  static_assert(offsetof(Q4kFileHeader, ple_layer_mask) == 0x090);
  static_assert(offsetof(Q4kFileHeader, slot_index_offset) == 0x098);
  static_assert(offsetof(Q4kFileHeader, header_crc32c) == 0x148);
  ```
- **Section 1 — `Q4kExpertSlotEntry[10240]` (`64 B` each = `655,360 B = 160 × 4 KiB`):**
  `uint64_t file_offset_4p5 (+0x00)`, `uint64_t file_offset_3p5 (+0x08; 0 if BOUNDARY_4P5_SEALED)`, `uint32_t crc32c_4p5 (+0x10)`, `uint32_t crc32c_3p5 (+0x14; 0 if sealed 4.5)`, `uint16_t layer_id (+0x18)`, `uint16_t expert_id (+0x1A)`, `uint16_t imatrix_priority (+0x1C)`, `uint8_t flags (+0x1E: bit0=IS_QSA_LAYER, bit1=IMATRIX_PIN_CANDIDATE, bit2=BOUNDARY_4P5_SEALED)`, **`uint8_t sealed_format_id (+0x1F: immutable HQ-1: 0=NVFP4_4_5BPW for L0,L1,L38,L39; 1=Q3_SYM_E4M3 cold-RAM-eligible for L2..37)`**, `uint64_t reserved[4] (+0x20..+0x3F)`. `static_assert(sizeof(Q4kExpertSlotEntry) == 64); static_assert(offsetof(Q4kExpertSlotEntry, sealed_format_id) == 0x1F);`.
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

- **Total Dual-Slab `.q4k` Disk Size:** `~31.74 GiB` (`16.914 GiB` `slab_4p5` + `11.883 GiB` interior `slab_3p5` + `~2.94 GiB` dense/MTP/embed; fits alongside `20.35 GiB` default `Q8_0_BLK32` `.engram` + `~1.71 GiB` `.kvc` v2 = **`~53.8 GiB << 128 GiB`** free Btrfs).

### 1.3 `.engram` v1 `O_DIRECT` File Format & 8-Way AVX2 CLOCK Row Cache (`include/qwen4/engram_format.h`)
- **Zero Cross-Page Split Reads Invariant:** Every row lives strictly inside ONE `4,096 B` page:
  - `page_idx = row_idx / rows_per_4k_page`, `file_offset = 4096ULL + page_idx * 4096ULL`, `byte_in_page = (row_idx % rows_per_4k_page) * row_stride_bytes`.
- **Supported `row_dtype` Modes:**
  - `0 = BF16` / `1 = FP16`: `row_stride = 256 B`, `rows_per_4k_page = 16`, `10,000,224` pages (`38.15 GiB`).
  - `2 = Q8_0_BLK32` **(DEFAULT — free ~6% KLD gain, 0 extra IOPS/VRAM/DDR4, `0 B` dead row pad):** `row_stride = 136 B` (`128 B` signed `int8` `[4×32]` + **`8 B` = `4 × FP16` block-32 scales**), `rows_per_4k_page = 30` (`4,080 B` + `16 B` page tail), `5,333,453` pages (**`20.35 GiB`**).
  - `3 = NVFP4_E2M1_E4M3` *(disk-constrained fallback)*: `row_stride = 72 B`, `rows_per_4k_page = 56`, `2,857,207` pages (`10.90 GiB`).
- **`EngramFileHeader` (Offset `0x0000`, `4,096 B`):**
  ```cpp
  struct alignas(64) EngramFileHeader {
      char     magic[8];            // +0x000: "ENGR0001"
      uint32_t version;             // +0x008: 1
      uint32_t header_size;         // +0x00C: 4096
      uint64_t num_rows;            // +0x010: 160003584ULL
      uint32_t row_width;           // +0x018: 128
      uint32_t layer_id;            // +0x01C: 1 (0-indexed)
      uint32_t num_bigram_hashes;   // +0x020: 8
      uint32_t num_trigram_hashes;  // +0x024: 8
      uint32_t vocab_size;          // +0x028: 248320
      uint32_t row_dtype;           // +0x02C: 0=BF16, 1=FP16, 2=Q8_0_BLK32 (DEFAULT), 3=NVFP4_E2M1_E4M3
      uint32_t row_stride_bytes;    // +0x030: 256 | 256 | 136 (DEFAULT) | 72
      uint32_t rows_per_4k_page;    // +0x034: 16  | 16  | 30  (DEFAULT) | 56
      uint64_t num_4k_pages;        // +0x038: 5333453ULL for Q8_0_BLK32 default
      uint64_t hash_seed_u64;       // +0x040
      uint64_t hash_base[16];       // +0x048..+0x0C7 (upstream ngram_heads_offsets)
      uint64_t hash_size[16];       // +0x0C8..+0x147 (upstream ngram_heads_vocab_sizes, sum == 160003584)
      uint64_t hash_p1[16];         // +0x148..+0x1C7 (upstream layer_multipliers m_0)
      uint64_t hash_p2[16];         // +0x1C8..+0x247 (upstream layer_multipliers m_1)
      uint64_t hash_p3[8];          // +0x248..+0x287 (trigram m_2 for heads 8..15)
      uint64_t hash_salt[16];       // +0x288..+0x307 (0 for upstream Qwen4)
      uint8_t  model_sha256[32];    // +0x308..+0x327
      uint8_t  engram_sha256[32];   // +0x328..+0x347
      uint32_t eos_token_id;        // +0x348: 248044 (_shift_right_ignore_eos pad/reset)
      uint32_t ple_conv_dilation;   // +0x34C: 3 (short_conv_state_len = 9)
      uint32_t header_crc32c;       // +0x350: CRC32C of [0x000..0x350)
      uint8_t  reserved[3244];      // +0x354..+0xFFF
  };
  static_assert(sizeof(EngramFileHeader) == 4096);
  static_assert(offsetof(EngramFileHeader, eos_token_id) == 0x348);
  static_assert(offsetof(EngramFileHeader, header_crc32c) == 0x350);
  ```
- **8-Way Set-Associative AVX2 CLOCK Row Cache (`EngramRowCache` in `src/io/engram_io.h`, Replaces `256 MiB` 4 KiB-Page LRU):**
  Caches individual `136 B` `Q8_0_BLK32` rows (zero wasted 29 cold neighbor rows per `4 KiB` page; Core 0 single-owner, zero atomics/locks, `O(1)` 1-instruction AVX2 `_mm256_cmpeq_epi32` tag match across all 8 ways!):
  - **SoA Layout (64 B-aligned arrays, `set_idx = (row_idx * 0x9E3779B1u) >> (32 - S_LOG2)`):**
    1. `alignas(64) uint32_t tags[S][8]` (`32 B`/set — 1 YMM `_mm256_load_si256` compares all 8 full `row_idx` tags in ~2 cycles; `0xFFFFFFFFu` = empty)
    2. `alignas(64) uint16_t clock_meta[S]` (`2 B`/set: `[7:0] ref_bits`, `[10:8] clock_hand`, `[15:11] 0`)
    3. `alignas(64) uint8_t  row_data[S][8][136]` (`1,088 B`/set, exact `136 B` `Q8_0_BLK32` rows)
  - **Exact Sizing:**
    - **Headless (`S = 131,072 = 2^17` sets × `8` ways = `1,048,576` hot rows):** `row_data = 136.000 MiB` + `tags = 4.000 MiB` + `clock_meta = 0.250 MiB` = **`140.250 MiB`** (`147,062,784 B`; budgeted `141 MiB` in DDR4 table — saves `-115 MiB` vs 4 KiB-page LRU while holding `~16×` more effective hot rows per MiB!).
    - **Wayland (`S = 32,768 = 2^15` sets × `8` ways = `262,144` hot rows):** `row_data = 34.000 MiB` + `tags = 1.000 MiB` + `clock_meta = 0.0625 MiB` = **`35.0625 MiB`** (`36,765,696 B`; budgeted `36 MiB` in DDR4 table).

### 1.4 `.kvc` v2 Cartridge A/B Manifest (`include/qwen4/kvc_format.h` — `#46, #47`)
Written at `0x0000` (Header A) and `0x1000` (Header B) inside a `chattr +C` (`FS_NOCOW_FL`) directory; highest valid `CRC32C` + `generation_seq` wins on `SIGKILL` recovery. Covers all `30` GDN layers, `288 KiB` dilated `layers.1` Engram conv state (`K=4, dilation=3`), and **`11` QSA layers (`0..9` main + `10` MTP)**:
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
    uint32_t num_qsa_layers;        // +0x080: 11 (10 main + 1 MTP; or 10 if MTP disabled)
    uint32_t qsa_block_size;        // +0x084: 4
    uint32_t qsa_page_tokens;       // +0x088: 64
    uint32_t pad0;                  // +0x08C: 0
    uint64_t gdn_fp32_state_offset; // +0x090: 4 KiB-aligned (60.000 MiB committed S_commit)
    uint64_t gdn_fp32_state_bytes;  // +0x098: 62,914,560
    uint64_t gdn_conv1d_offset;     // +0x0A0: 4 KiB-aligned (3.750 MiB committed 30L conv1d)
    uint64_t gdn_conv1d_bytes;      // +0x0A8: 3,932,160
    uint64_t engram_conv1d_offset;  // +0x0B0: 4 KiB-aligned (288 KiB committed L1 PLE K=4 d=3 conv1d: 9*8192*4 B)
    uint64_t engram_conv1d_bytes;   // +0x0B8: 294,912 (72 * 4 KiB)
    uint64_t token_ids_offset;      // +0x0C0: 4 KiB-aligned (uint32_t[seq_len] for Engram context)
    uint64_t token_ids_bytes;       // +0x0C8: align4k(seq_len * 4)
    uint64_t qsa_indexer_offset;    // +0x0D0: 4 KiB-aligned (11 QSA layers: 11.17 MiB @ 32k | 90.08 MiB @ 264k)
    uint64_t qsa_indexer_bytes;     // +0x0D8
    uint64_t qsa_kv_offset;         // +0x0E0: 4 KiB-aligned (11 QSA layers: 198 MiB @ 32k | 1,596.4 MiB @ 264k)
    uint64_t qsa_kv_bytes;          // +0x0E8
    uint64_t qsa_idx_tail_offset;   // +0x0F0: 4 KiB-aligned (24 KiB committed 11-layer partial-block FP32 k_idx tail)
    uint64_t qsa_idx_tail_bytes;    // +0x0F8: 24,576 (align4k(11 * 4 * 128 * 4 B = 22,528 B) = 6 * 4 KiB)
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

### 1.6 QSA Native NVFP4 KV Page & FP8 Indexer Block ABI (`include/qwen4/kv_page_abi.h` — `11` QSA Layers)
- **QSA Native NVFP4 KV Block-4 (`1,152 B = 9 × 128 B` per 4-token block × 1 KV head; ZERO TurboQuant/FWHT):**
  `+0x000` (`512 B`) `K_nib[4][8 uvec4]`, `+0x200` (`512 B`) `V_nib[4][8 uvec4]`, `+0x400` (`64 B`) `K_scl[4][16 e4m3fn]`, `+0x440` (`64 B`) `V_scl[4][16 e4m3fn]`.
- **64-Token QSA KV Page (`16` blocks × `2` KV heads = `36,864 B` = `36.0 KiB`, `56` pages / `2 MiB` slab):**
  - `10` main QSA layers (`0..9`) in Bidirectional Arena: `92` slabs (`184 MiB`) @ `32k` / `738` slabs (**`1,476 MiB`**) @ `264k`.
  - `1` MTP QSA layer (`layer 10`) inside dedicated `MTP_HEAD` (`650 MiB`): `74` slabs (`148 MiB`) @ `264k`.
  - Unified per-page BDA table: `uint64_t qsa_kv_page_bda[11][4128]` (`354.75 KiB` in `RUNTIME_SCRATCH_AND_IB`).
- **QSA FP8 Block-4 Indexer Page (`512` blocks = `2,048` tokens/page, `65 KiB`/page, `31` pages / `2 MiB` slab):**
  - `10` main QSA layers (`0..9`) in Arena: `6` slabs (`12 MiB`) @ `32k` / **`42` slabs (`84 MiB`, capacity `1,302 >= 1,290` pages)** @ `264k`.
  - `1` MTP QSA layer (`layer 10`) inside `MTP_HEAD`: `5` slabs (`10 MiB`, `155 >= 129` pages) @ `264k`.
  - Unified per-page BDA table: `uint64_t qsa_idx_page_bda[11][129]` (`11.1 KiB`).

### 1.7 `80 KiB` ERT, `2 MiB` `M_REBAR`, `TokenRuntimeState` & `RoutingPlan` (`include/qwen4/{ert,rebar,routing}_abi.h`)

1. **`Q4ErtTable` (`81,920 B` = `80.000 KiB` — Zen 3 L2 + GPU L2 Mirror, `HQ-1..HQ-3` Enforced):**
   - `struct alignas(8) Q4ErtEntry { uint32_t word0; uint32_t word1; };` (`10,240 × 8 B = 81,920 B`, strictly `L0..39`; MTP `L40` bypasses ERT via `SPEC_IS_MTP=1`). `static_assert(sizeof(Q4ErtEntry) == 8); static_assert(sizeof(Q4ErtEntry) * 10240 == 81920);`
   - `word0` exact 32-bit packing (`2+2+1+1+12+14 = 32` bits): `[1:0] tier`, `[3:2] lock_state`, `[4] format_id` (`0=NVFP4_4_5BPW`, `1=Q3_SYM_E4M3`; invariants `tier==LOC_VRAM_SLOT => format_id==0` & `boundary_4p5_sealed==1 => format_id==0`), `[5] boundary_4p5_sealed` (`1` for `L0, L1, L38, L39`), `[17:6] vram_slot_idx` (`0..4094`, `0xFFF` invalid), `[31:18] ram_slot_idx` (`0..16382`, `0x3FFF` invalid).
   - `word1`: `[15:0] tinylfu_heat`, `[23:16] hit_streak`, `[31:24] last_epoch`. Core 0 holds `void* ram_slot_ptr[10240]` (`80 KiB` O(1) LUT).

2. **`2 MiB` `M_REBAR` (`Q4RebarMailbox`, `MemType[10]` `0xce` → `[8]` `0xc6` → `[9]` `0xc7`, `VK_AMD_device_coherent_memory` `#58, #59`):**
   - `Q4RebarControl` (`256 B`, 4 × 64 B cachelines: CL0 GPU→CPU MoE doorbell, CL1 CPU→GPU MoE completion, CL2 isolated CPU→GPU Engram completion `engram_done_seq` + `engram_unique_pages <= 16/48/64`, CL3 `clockRealtimeEXT()` watchdogs + `initial_m ∈ {1, 2, 3, 4}`). `static_assert(sizeof(Q4RebarControl) == 256)`.
   - `Q4RebarMissDesc[32]` (`16 B` each: `packed_meta`, `router_weight`, `ert_tier`, `ram_slot_and_fmt` with `[14] = format_id {0=4.5, 1=3.5}`). `static_assert(sizeof(Q4RebarMissDesc) == 16)`.
   - `Q4HostTokenInput` (`64 B`: `seq_len`, `pos_base`, `initial_m ∈ {1,2,3,4}`, `token_seq`, `engram_target_seq`, `gdn_state_buf_idx ∈ {0,1}`, `mtp_commit_count ∈ 1..initial_m`, `resskip_enabled`, `resskip_thresh`, `vocab_size=248320`, `debug_flags`, `qsa_sink_blocks`, `qsa_local_blocks`, `pad[3]`). `static_assert(sizeof(Q4HostTokenInput) == 64)`.
   - `Q4LmHeadOut[4]` (`576 B` each = `2,304 B`: `argmax_id`, `argmax_val`, `top64_ids[64]`, `top64_logits[64]`, `pad[14]`). `static_assert(sizeof(Q4LmHeadOut) == 576)`.
   - `Q4RebarMailbox` (`2,097,152 B` exact): `ctrl (+0x0)`, `misses[32] (+0x100)`, `pad_hdr[256] (+0x300)`, `gpu_to_cpu_x[4][2048] (+0x400)`, `cpu_summed_partial[4][2048] (+0x8400)`, `engram_l1_rows[4][16][128] (+0x10400, 32 KiB FP32)`, `cpu_expert_partials[32][2048] (+0x18400)`, `layer_log[44] (+0x58400)`, `host_in (+0x58F00)`, `host_embed_in[4][2048] (+0x58F40)`, `lm_out[4] (+0x5CF40)`, `reserved[1714112] (+0x5D840..+0x1FFFFF)`. `static_assert(sizeof(Q4RebarMailbox) == 2097152)`.
   - **Monotonic Doorbell Invariant:** `gpu_req_seq`, `cpu_done_flag`, and `engram_done_seq` are strictly monotonic across the session (never reset per token by GPU).

3. **`Q4TokenRuntimeState` (`128 B`), `Q4RoutingPlan` (`1,216 B`) & `Q4IndirectDispatchBlock` (`256 B`):**
   Populated once per step by `decode_indirect_setup_q4.comp` from `m_rebar.host_in`. `Q4RoutingPlan` packs up to `32` unique VRAM routed experts + `1` folded Shared Expert (with sigmoid gate in `weight[m]`, saving `-80` dispatches/step!).

### 1.8 Exact Byte-Verified VRAM (`8,176 MiB`), GTT (`7,961 MiB`) & DDR4 (`15,922 MiB`) Budgets

**A. VRAM Budget Table (`sysfs = 8,176 MiB = 4,088 × 2 MiB = 7.984 GiB`):**
*(Actual `36 KiB`-page QSA KV uses `184 MiB` @ 32k / `1,476 MiB` @ 264k; conservative `8 KiB/tok` envelope `256` / `2,048 MiB` shown in parentheses as hard floor!)*

| Region (`2 MiB`-aligned) | Headless 32k M=1 | Headless 264k M=1 | Headless 264k MTP | Wayland 32k M=1 |
| :--- | ---: | ---: | ---: | ---: |
| OS / Compositor Reserve | `360 MiB` | `360 MiB` | `360 MiB` | `2,252 MiB` |
| `PINNED_STATIC` (`lm_head` `515.3` + `30` GDN `552.0` + `10` QSA incl. `2× q_proj` `153.3` + `40` Shared+Router `107.9` + `81` NVFP4 HC mixers `188.6` + `L1` PLE `11.6` = **`1,528.7 <= 1,560`**) | `1,560 MiB` | `1,560 MiB` | `1,560 MiB` | `1,560 MiB` |
| `RUNTIME_SCRATCH_AND_IB` (`7.50` GDN conv + `0.56` PLE d=3 conv + `0.06` 11L QSA tail + `2.13` GDN replay + `2.91` conv replay + `3.79` logits + `1.01` idx scores + `1.00` QSA `o_part` + `0.50` argmax + `0.36` 11L BDA tables + `1.26` MoE/HC/ERT/inproj = **`21.08 <= 24`** unaliased!) | `24 MiB` | `24 MiB` | `24 MiB` | `24 MiB` |
| Gated DeltaNet FP32 State (`60.000 MiB`; `2×` ping-pong for MTP) | `60 MiB` | `60 MiB` | `120 MiB` | `60 MiB` |
| 1-Layer `MTP_HEAD` (`475.0 MiB` weights incl. `256` NVFP4 experts + `148.0 MiB` L10 QSA KV + `10.0 MiB` L10 FP8 idx = **`633.0 <= 650`**) | `0 MiB` | `0 MiB` | `650 MiB` | `0 MiB` |
| **Fixed Non-Arena Subtotal** | **`2,004 MiB`** | **`2,004 MiB`** | **`2,714 MiB`** | **`3,896 MiB`** |
| **Single Bidirectional `2 MiB` BDA Arena** | **`6,172 MiB`** | **`6,172 MiB`** | **`5,462 MiB`** | **`4,280 MiB`** |
| ↳ *Top-Down: 10-Layer Main QSA FP8 Indexer (`6` slabs @ 32k / `42` slabs @ 264k)* | `12 MiB` | `84 MiB` | `84 MiB` | `12 MiB` |
| ↳ *Top-Down: 10-Layer Main QSA NVFP4 KV (Actual `36 KiB` pages / Conserv. floor)* | `184` (`256`) `MiB` | `1,476` (`2,048`) `MiB` | `1,476` (`2,048`) `MiB` | `184` (`256`) `MiB` |
| ↳ *Bottom-Up: Hot `4.5-bpw` NVFP4 Experts (`1,773,568 B` each) + `promo_staging`* | `5,976` (`5,904`) `MiB` | `4,612` (`4,040`) `MiB` | `3,902` (`3,330`) `MiB` | `4,084` (`4,012`) `MiB` |
| **Hot VRAM Slots: Total (`Boundary 1,024 + Interior + Promo`) [Conserv. Floor]** | **`3,533`** (`1,024+2,509+0`)<br>[`3,490`] | **`2,726`** (`1,024+1,702+0`)<br>[`2,388`] | **`2,306`** (`1,024+1,282+0`)<br>[`1,968` (`1,024+944+0`)] | **`2,414`** (`1,024+1,382+8`)<br>[`2,371` (`1,024+1,339+8`)] |
| **TOTAL VRAM (`sysfs = 8,176 MiB`)** | **`8,176 MiB`** | **`8,176 MiB`** | **`8,176 MiB`** | **`8,176 MiB`** |

*HQ-3 Proof:* All `1,024` boundary experts (`L0, L1, L38, L39`, `1,732.0 MiB`) reside `PINNED_STATIC` inside the Hot `4.5-bpw` VRAM Arena across every profile (`1,968 >= 1,024` even at HL 264k MTP conservative floor → `0 B` extra VRAM/DDR4, `0` disk experts at HL 264k, `0` Layer 0/1 CPU misses during Engram I/O).

**B. Vulkan GTT Budget (`sysfs = 7,961 MiB = 7.775 GiB`, Hard Cap `<= 2.0%` = `159.2 MiB` `#19`):**
- `GTT_STAGING` (`MemType[5]` `0x0e`, `HOST_CACHED && !AMD_UC` `#59`): `128 MiB` (`2 × 64 MiB`).
- `M_REBAR` (`MemType[10]` `0xce` → `[8]` `0xc6` → `[9]` `0xc7`, `VK_AMD_device_coherent_memory`): `2 MiB`.
- **Total Vulkan GTT:** **`130 MiB` (`1.633% <= 2.0%`)**.

**C. Host DDR4 Budget Table (`15,922 MiB = 15.55 GiB` usable; `SwapFree` Δ `== 0 KiB`):**

| DDR4 Consumer | Headless 32k M=1 | Headless 264k M=1 | Headless 264k MTP (Actual KV) | Headless 264k MTP (Conserv. KV) | Wayland 32k M=1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| OS / Kernel / Desktop Baseline | `800 MiB` | `800 MiB` | `800 MiB` | `800 MiB` | `6,214 MiB` |
| Host FP16 Token Embedding (`248,320 × 2,048 × 2 B`) | `970 MiB` | `970 MiB` | `970 MiB` | `970 MiB` | `970 MiB` |
| Vulkan GTT (`128 MiB` `GTT_STAGING` + `2 MiB` `M_REBAR`) | `130 MiB` | `130 MiB` | `130 MiB` | `130 MiB` | `130 MiB` |
| Engine Process + RADV + Heap + `80 KiB` ERT + `80 KiB` Ptr LUT + Engram Ring | `300 MiB` | `300 MiB` | `300 MiB` | `300 MiB` | `300 MiB` |
| **8-Way AVX2 CLOCK Engram Row Cache** (`140.25 MiB` HL `1.049M` rows / `35.06 MiB` WL `262k` rows) | **`141 MiB`** | **`141 MiB`** | **`141 MiB`** | **`141 MiB`** | **`36 MiB`** |
| `1 GiB`-Sliced `MAP_HUGETLB` Cold Pool (`3.5-bpw` + `64 MiB` Bounce + Quarantine) | `9,216 MiB` (`9.00 GiB`) | `10,240 MiB` (`10.00 GiB`) | `10,548 MiB` (`10.301 GiB`) | `10,994 MiB` (`10.736 GiB`) | `5,632 MiB` (`5.50 GiB`) |
| ↳ *Exact Slice Geometry (`775`/full `1 GiB` slice; S0 = `727` HL / `702` WL w/ `32 MiB` 24-slot quarantine; WL S5 `512 MiB` = `387`; HL MTP S10 = `308 MiB` (`232` slots) actual / `754 MiB` (`570` slots) conserv.)* | `6,707` (`6,750`) cold<br>**`0` disk** | `7,514` cold (`0` disk; `200 MiB` S10 if conserv. `7,852`) | `7,934` cold (`10.230 GiB`)<br>**`0` disk** | `8,272` cold (`10.666 GiB`)<br>**`0` disk** | `4,189` cold<br>`3,645` (`3,688`) disk |
| **TOTAL USED DDR4** | **`11,557 MiB`** | **`12,581 MiB`** | **`12,889 MiB`** | **`13,335 MiB`** | **`13,282 MiB`** |
| **FREE DDR4 HEADROOM (`15,922 MiB` usable)** | **`4,365 MiB` (`4.26 GiB`)** | **`3,341 MiB` (`3.26 GiB`)** | **`3,033 MiB` (`2.96 GiB`)** | **`2,587 MiB` (`2.53 GiB`)** | **`2,640 MiB` (`2.58 GiB`)** |

---

## 2. Gate 0.8D — Pre-1C Silicon Micro-Gate (**STATUS: PASSED & SIGNED OFF `#28`, 2026-12-04**)

All three Gate 0.8D tracks executed live on `marcryzen-llinus` (`#25`, `#27`) and passed independent hostile audit by `@silicon-redteamer` (`#28`; recorded in `EMPIRICAL_BASELINE.md §8` & `DEAD_ENDS.md #64–#67`). Milestone 1A/1B/1C are unblocked:

### 2.1 Gate 0.8D-IO — `QD=48/64` Idle Engram & `Q8_0_BLK32` Gather (**CONDITIONAL SOFT PASS — MITIGATION LOCKED**)
- **Artifact (`@systems-io-eng`):** `phase0/qwen4_engram_qd64_probe.cpp` (`12 GiB` `chattr +C`, `O_DIRECT`, `256 KiB` `READ_FIXED` registered cleanly under stock `ulimit -l = 8,192 KiB`, `Cached Δ = +9.5 MiB < 16 MiB`, `SwapFree Δ = 0`, `majflt = 0`).
- **Live Silicon Numbers:** `QD=16`: `p50 = 583.9 µs` (`27.4k` IOPS); **`0.8D-1a` (`M=3`, `QD=48`): `p50 = 1,329.3 µs | p99 = 1,884.8 µs`** (`36.1k` IOPS — **SOFT PASS `<= 1,500 µs`**); `0.8D-1b` (`M=4`, `QD=64`): `p50 = 1,691.5 µs | p99 = 2,217.1 µs` (`~37k` random 4 KiB IOPS ceiling `#65`); `Q8_0_BLK32` AVX2+F16C gather `max_abs_diff = 0.000e+00` (`gather p50 = 2.7–3.5 µs`).
- **Locked Mitigation:** Default to **MTP Depth-2 (`M=3`, `QD <= 48`)** AND mandate the **`140 MiB` Headless (`35 MiB` Wayland) 8-way AVX2 CLOCK `Q8_0_BLK32` row cache** (`1,048,576` hot rows, §1.3) in `src/io/engram_io.cpp`.

### 2.2 Gate 0.8D-GPU — 4 Live ACO `gfx1102` ISA & Roofline Shader Gates (**HARD PASS — ALL 4 CLEARED**)
- **Artifacts (`@kernel-architect`):** `shaders/common/{nvfp4_unpack,deltanet_math}.glslh`, `shaders/decode/{gated_deltanet_decode,gated_deltanet_rollback_commit,qsa_indexer_score_hist,qsa_indexer_top512_select,qsa_sparse_attn_nvfp4,qsa_splitk_lse_reduce}.comp`, `shaders/prefill/prefill_fa2_hd256.comp`, `src/gpu/pipelines/gate08d_isa_probe_main.cpp`.
- **Live `VK_KHR_pipeline_executable_properties` Audit (ALL: forced Wave32, `Spilled VGPRs == 0`, `Spilled SGPRs == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0`, `LDS <= 23.0 KiB << 64 KiB`):**

| Gate 0.8D Probe Shader | Live VGPR (`Pre`) / Waves | Live LDS | Live `gfx1102` Silicon Performance | Live Parity / Determinism | Status |
| :--- | :---: | :---: | :--- | :--- | :---: |
| `gated_deltanet_decode` (+ `rollback_commit`) | `64 (36/32)` / `16` | `0 B` | **`238.1 GB/s`** (`17.6 µs/L`) `M=1`; **`225.8 GB/s`** (`18.6 µs/L`) `M=4`; **`0.529 ms`** 30L rollback | `max_o=2.80e-8`, **`0`-ULP exact** | **PASS** |
| `qsa_indexer_score_hist` (264k) | `64 (56)` / `16` | `8.0 KiB` | **`222.0 GB/s`** (`39.9 µs/L <= 45`) | `100%` exact Top-512 | **PASS** |
| `qsa_indexer_top512_select` | `64 (17)` / `16` | `11.0 KiB` | **`17.9 µs/L <= 20`** (`57.8 µs/L` combined) | `100%` exact incl. 66k zero-ties, auto-cleared | **PASS** |
| `qsa_sparse_attn_nvfp4` (LDS) + `reduce` | `64 (40)` / `16` | `4.0 KiB` | **`17.0 µs/L <= 25`** (`2.44×` vs L0); `M=4 = 63.9 µs/L`; Reduce `1.3 µs/L` | `max_abs=1.22e-4`, `0`-ULP repeat | **PASS** |
| `prefill_fa2_hd256` (**Symmetric Split-D `Br=64×Bc=32`**, `WG=256`, `FP16` & `NVFP4`) | **`128 (124/128)` / `8`** | **`23.0 KiB`** | **`5.753 ms` (`11.85 TFLOPS >= 10.5`)** (`+30.5%` vs `32×32`, `+58.2%` vs `64×16` `#67`) | `max_abs=5.10e-5 <= 1e-4`, `dsu16=0` | **PASS** |

- **2 Non-Blocking 1C Hardening Items Logged (`#28`):**
  1. Add the 6-line `tail_beg` loop at `qsa_indexer_top512_select.comp:378` for Level-2 heavy ties when `num_blocks % 4 != 0`.
  2. Lock production `prefill_fa2_hd256.comp` strictly to **Symmetric Split-D `Br = 64 × Bc = 32` (`WG = 256, grid = (ceil(Q_sub/64), 16, 1)`)**, and account for FP16 indexer dot ULP (`<= max(2e-2, 2e-3*|score|)` or FP32 `v_dot2_f32_f16`) in Slice B raw score parity.

### 2.3 Gate 0.8D-CPU — 5-Core No-SMT Zen 3 AVX2 `Q3_SYM_E4M3` Probe (**HARD PASS**)
- **Artifact (`@systems-io-eng`):** `phase0/qwen4_avx2_q3_probe.cpp` (`48` cold `1,384,448 B` slots = `63.38 MiB >> 32 MiB` L3, zero-preserving `{0.0, 0.25, 0.5625, 1.0}`).
- **Live Silicon Numbers:** **`M = 1..4 = 74.9 / 83.6 / 98.8 / 108.1 µs/expert`** (`<= 120 µs` gate; beats `159.8 µs` PCIe H2D; `M = 5/6 = 184.7 / 190.6 µs` → `M_break = 4` locked); `objdump -d -C` verified `0` inner-loop stack spills, `MXCSR = 0x1f80` (`DAZ=0, FTZ=0`), subnormal ratio `0.934 <= 1.05`, `FP64 max_abs_diff = 9.060e-7 <= 1e-4`, `mean_bias = -0.000000`, `SiLU cos = 0.988279 >= 0.985`.

---

## 3. Milestone 1A — Real HF Qwen4-35B-A3B M0 Oracle & `.q4k` / `.engram` Packers

### 3.1 File List & Strict Ownership
- **`@judge-verifier`:** `CMakeLists.txt`, `cmake/Qwen4Options.cmake`, `cmake/Qwen4Shaders.cmake`, `include/qwen4/q4k_format.h`, `include/qwen4/engram_format.h`, `include/qwen4/oracle_abi.h`.
- **`@algo-hacker` (`tools/oracle/`):**
  - `tools/oracle/q4_ref_math.py`: Exact FP64/FP32 implementation of §1.1 matching `refs/qwen4_meta/modeling_qwen4_moe.py` verbatim (`Qwen4MoeTextRMSNorm (+1.0)` vs `Qwen4MoeTextRMSNormGated (plain weight + sigmoid)`, `Qwen4MoeTextGatedResidual` HC + `hyper_connection_mixer` final readout w/ NO extra final RMSNorm, Layer-1 entry PLE w/ `eos_token_id=248044`, signed-sqrt gate, `K=4, d=3` `288 KiB` dilated conv1d & `Q8_0_BLK32`, QSA `2× q_proj` `* sigmoid(gate)`, `qsa_rotary_dim=64`, `index_qk_proj` FP32 mean-pool → `k_layernorm` → group-start `(cos_0, sin_0)` RoPE, 11-QSA-layer MTP, `HQ-1..HQ-5`).
  - `tools/oracle/hf_qwen4_loader.py`: Real HF `Qwen4-35B-A3B` (BF16 default + optional `128×128` block-FP8 reader for `-FP8` checkpoints) `config.json`/safetensors loader mandating **reference `tiktoken` tokenizer** (hard-rejects `tokenizer-compat/` drift via 256-prompt token-ID checksum!) + `--synthetic` seeded stress generator (`e4m3 >= 4.0` `#18`, `0x0200`, `0x7F`, `q_pos = 264,191` `#6`, partial RoPE `64/256`, `eos_token_id=248044` reset, equal-score QSA ties, sparse zero-heavy `down_proj`, forced MTP reject `a ∈ 1..initial_m` at `pos_base % 4 != 0`).
  - `tools/oracle/q4_kld_gate.py`: **Milestone 1A HQ-4/HQ-5 4-Slice KLD/OOD Shift Gate** (`2` in-dist: prose + code `<= 0.055`; `2` OOD: math/symbolic + long-context retrieval `<= 0.072`).
  - `tools/oracle/q4_golden_gen.py`, `tools/oracle/q4_packer_iface.py`, `tools/oracle/q4_trace_extractor.py`, `tools/oracle/README.md`.
- **`@systems-io-eng` (`tools/q4_packer/`):**
  - `tools/q4_packer/q4_packer_main.cpp`: Direct **BF16 → Dual-Slab `.q4k`** default (`4.5-bpw` all `10,240` experts + `3.5-bpw` `9,216` interior `L2..37` experts) with optional **`--fp8-block128`** input reader for `Qwen/Qwen4-35B-A3B-FP8` (where all dense/HC/router/shared/LM/MTP-dense weights are native BF16 and ONLY routed experts + Engram shards use FP8 scales!) & community fine-tunes; `--engram-dtype {q8_0|nvfp4|bf16|fp16}` defaulting to **`q8_0`**.
  - `tools/q4_packer/quant_packer.h/.cpp`: Planar `4.5-bpw` (`1,773,568 B`), zero-preserving `3.5-bpw` `Q3_SYM_E4M3` (`1,384,448 B`, `9,216` interior only; `L0,L1,L38,L39` sealed `BOUNDARY_4P5_SEALED`), `PINNED_STATIC` (`<= 1,560 MiB`, packing all `81` HC mixers in NVFP4!), `MTP_HEAD` (`<= 500 MiB` weights), FP16 embed.
  - `tools/q4_packer/engram_packer.h/.cpp`: Streams `ngram_embedding.shard_0..127` in order, applies `weight_scale`, and packs default `Q8_0_BLK32` (`136 B`/row, `30` rows/page, `20.35 GiB`, `<= 512 MiB` peak RSS).
  - `tools/q4_packer/checksum.h/.cpp`, `tools/q4_packer/q4_inspector.cpp`.
- **`@kernel-architect`:** Zero file writes in 1A (spec contract frozen in §1).

### 3.2 Streaming Packer Memory & Btrfs `chattr +C` Law
- Both packers create output files empty (`O_CREAT | O_EXCL | O_RDWR`), immediately invoke `ioctl(fd, FS_IOC_SETFLAGS, flags | FS_NOCOW_FL)` BEFORE writing byte 0, and verify `FS_NOCOW_FL` (hard-fail on COW unless `--allow-cow-dev`). Peak RSS `<= 4.0 GiB << 12 GiB` cap (`posix_fadvise(POSIX_FADV_DONTNEED)` + `sync_file_range` every `64 MiB` `#26`).

### 3.3 Milestone 1A Exit Gates (All Must Pass Before 1B)
1. **Compile Gate:** `q4_packer` and `q4_inspect` build with `0` warnings under C++20 `-Wall -Wextra -Werror -O3 -march=znver3 -msse4.2`.
2. **Oracle Math, Upstream Parity, Tokenizer & HQ-4 Gate:** `0` NaN/INF across all `4,096` `(e2m1, e4m3fn)` & `2,048` `(q3, e4m3fn)` pairs; `Q3_SYM_E4M3` `|mean_bias| < 1e-3` & `cos(SiLU) >= 0.985`; reference **`tiktoken` 256-prompt checksum `100%` exact** (negative test rejects drifted `tokenizer-compat/`); `q4_ref_math.py` matches upstream `modeling_qwen4_moe.py` on synthetic `Qwen4MoeTextConfig` layers (`max_abs_diff <= 1e-5` on RMSNorm `+1.0`, DeltaNet plain-weight+sigmoid, `Qwen4MoeTextGatedResidual` HC, PLE signed-sqrt + `d=3` conv + `eos=248044`, QSA `2× q_proj` + `index_qk_proj` mean-pool→norm→group-start RoPE); **HQ-4 4-slice KLD/OOD shift gate (`q4_kld_gate.py`) passes `in-dist KLD <= 0.055` AND `OOD KLD <= 0.072`**; `.q4fx` & `.q4rtr` CRC32C `100%` valid.
3. **`.q4k` & `.engram` Packing + `O_DIRECT` Gate:** Pack 1-layer & 40-layer fixtures (testing both BF16 default and `--fp8-block128` paths); `q4_inspect` verifies `version_minor == 2`, `layer_types_mask == 0x8888888888ULL`, `ple_layer_mask == 0x2ULL`, `qsa_rotary_dim == 64`, `hc_lowrank == 256`, `eos_token_id == 248044`, `slab_3p5_expert_count == 9216`, `L0/L1/L38/L39` `BOUNDARY_4P5_SEALED`, `PINNED_STATIC <= 1,560 MiB`, `Q8_0_BLK32` `.engram` (`136 B` stride, `30` rows/page), `FS_NOCOW_FL` set, `SwapFree` Δ `== 0`, `pread(O_DIRECT)` bit-exact CRC32C.

---

## 4. Milestone 1B — Model-Agnostic Vulkan 1.4 / `io_uring` / ReBAR / 5-Core AVX2 Runtime

### 4.1 File List & Strict Ownership
- **`@judge-verifier`:** `include/qwen4/error.h`, `include/qwen4/rebar_abi.h`, `include/qwen4/ert_abi.h`, `include/qwen4/routing_abi.h`, `include/qwen4/kv_page_abi.h`, `include/qwen4/isa_audit_abi.h`, `include/qwen4/kvc_format.h`.
- **`@systems-io-eng` (`src/runtime/`, `src/io/`, `src/cpu/`):**
  - `src/runtime/preflight.h/.cpp`: Live `sysfs` VRAM/GTT probe, Wayland/Headless detect, Btrfs `FS_NOCOW_FL` check, `RLIMIT_MEMLOCK` mode select (full `1 GiB` slices vs stock `8,192 KiB` `6 MiB + 256 KiB`), `/proc/meminfo` `HugePages_Free`.
  - `src/runtime/vk_context.h/.cpp`: Vulkan 1.4 init (`shaderDenormPreserveFloat16 == VK_TRUE`), memory-type resolver (`MemType[5]` `GTT_STAGING` `!AMD_UC` `#59`, `MemType[10]→[8]→[9]` `M_REBAR`), unconditional `<= 5.0 ms` startup self-test hook.
  - `src/runtime/vram_arena.h/.cpp`: Single-allocation Bidirectional `2 MiB` Unified BDA VRAM Arena (top-down `6/42` QSA indexer slabs + `92/738` QSA KV slabs; bottom-up `1,773,568 B` native `4.5-bpw` slots + optional `8`-slot Wayland `promo_staging`).
  - `src/runtime/staging_ring.h/.cpp`: `128 MiB` `MemType[5]` `GTT_STAGING` + pipelined bounce→GTT→VRAM (`3 × 2 MiB` stock / `3 × 8 MiB` configured `#46`).
  - `src/runtime/rebar_mailbox.h/.cpp`, `src/runtime/ert_table.h/.cpp` (`HQ-1..HQ-3` enforcement; returns `Q4Error::INVALID_PROMO_FORMAT` on `3.5-bpw` RAM→VRAM promo), `src/runtime/selftest_1b_main.cpp`.
  - `src/io/q4k_reader.h/.cpp`: `O_DIRECT` `.q4k` v1.2 loader (`PINNED_STATIC`, `MTP_HEAD`, FP16 embed, interior `slab_3p5`).
  - `src/io/engram_io.h/.cpp`: Upstream prime-mod 8-bigram + 8-trigram hasher w/ `eos_token_id = 248044` segment reset, **`140.25 MiB` HL (`35.06 MiB` WL) 8-way AVX2 CLOCK `Q8_0_BLK32` row cache**, cache-miss `4 KiB` page deduplicator (`QD <= 48` M=3 / `<= 64` M=4), `ring_engram` (`256 KiB` `READ_FIXED`), and FP32 scatter-unpack into `m_rebar.engram_l1_rows[4][16][128]`.
  - `src/io/uring_pool.h/.cpp`: `1 GiB`-sliced `MAP_HUGETLB` (non-`mlock()` `posix_memalign(2 MiB) + MADV_HUGEPAGE` fallback under stock `ulimit -l`) + dual `io_uring` rings (`SQPOLL=off` `#27`), `605` (4.5-bpw) / `775` (3.5-bpw) allocators.
  - `src/cpu/worker_pool.h/.cpp` (5c No-SMT Cores 1–5 `#29`), `src/cpu/avx2_nvfp4_q4.h/.cpp`, `src/cpu/avx2_cold3p5_q4.h/.cpp`, `src/cpu/qsa_nvfp4_kv.h/.cpp` (matching upstream `index_qk_proj` mean-pool → `k_layernorm` → group-start `(cos_0, sin_0)` RoPE & partial `64/256` RoPE).
- **`@kernel-architect` (`shaders/`, `src/gpu/pipelines/`):**
  - `shaders/common/{qwen4_types,nvfp4_unpack,rebar_sync,deltanet_math}.glslh`
  - `shaders/selftest/{coopmat_lanemap_selftest,e2m1_numeric_selftest}.comp`
  - `src/gpu/pipelines/{pipeline_compiler,startup_selftest}.h/.cpp`.
- **`@algo-hacker` (`tests/parity/`):** `parity_common.hpp`, `test_quant_avx2_parity.cpp`, `test_q4_pack_roundtrip.cpp`, `test_engram_hash_cpu_parity.cpp`, `test_qsa_nvfp4_kv_cpu_parity.cpp`.

### 4.2 Mandatory `<= 5.0 ms` Startup ACO Self-Test & Milestone 1B Exit Gates
- Unconditional `VkContext::init()` startup tests (`coopmat_lanemap_selftest` 256/256 exact on Tests 1–2; `e2m1_numeric_selftest` 4,096 NVFP4 + 256 FP8 pairs under `DenormPreserve 16`, `<= 5.0 ms` total, negative fault-injection abort verified).
- **1B Exit Gates:** `0` C++ warnings (`-Werror`), `objdump` `0` spills / `0` DAZ; live ACO ISA gates pass; `selftest_1b` verifies `7.984 GiB` VRAM / `7.775 GiB` GTT, Vulkan GTT `== 130 MiB` (`1.633% <= 2%`), `HQ-2` negative promo abort, COW rejection, `M_REBAR < 2 µs` GPU wakeup (`1,000` trials, `0` stale-L2 hangs, watchdog trip test), stock `ulimit -l` `READ_FIXED` `0` `-ENOMEM`/`-EFAULT`, `Cached Δ < 16 MiB`, `SwapFree Δ == 0`, 5c AVX2 `4.5-bpw <= 125 µs` / `3.5-bpw <= 115 µs`, 8-way AVX2 CLOCK row cache hit/evict correctness & `sizeof` checks; all 4 `tests/parity/` 1B binaries pass (`0`-bit diff on `.q4k` round-trip, Engram hash + `eos=248044` reset + `Q8_0_BLK32` unpack, and QSA NVFP4 KV + `index_qk_proj` compression).

---

## 5. Milestone 1C — Dual Single-Layer End-to-End Parity Slices (Slice A & Slice B)

### 5.1 File List & Strict Ownership
- **`@judge-verifier`:** `include/qwen4/push_constants_1c.h` (`static_assert(sizeof(PC) <= 128)` for all 1C shaders).
- **`@systems-io-eng` (`src/runtime/`):** `src/runtime/layer_executor.h/.cpp` (orchestrates Slice A `L0`/`L1` w/ Layer-1-entry async `ring_engram` + CLOCK row cache & Slice B QSA up to `264k` + `Q_sub = 256` prefill + forced ERT splits).
- **`@kernel-architect` (`shaders/`, `src/gpu/pipelines/`):**
  - `shaders/decode/` (shared): `hc_pre_attn_merge_norm.comp`, `hc_post_mixer_norm.comp`, `hc_wdown_silu_nvfp4.comp`, `hc_wup_mix_nvfp4.comp`, `dense_nvfp4_gemv.comp`, `router_fp16_gemv_q4.comp`, `router_top8_ert_dispatch_q4.comp`, `moe_nvfp4_gate_up_swiglu_q4.comp`, `moe_nvfp4_down_proj_q4.comp`.
  - `shaders/decode/` (Slice A — Gated DeltaNet + Layer-1 Entry PLE): `gdn_inproj_nvfp4.comp`, `gdn_conv1d_silu_l2norm.comp`, `gated_deltanet_decode.comp`, `gated_deltanet_rollback_commit.comp`, `engram_l1_poll_wait.comp`, `engram_l1_gate_conv_fuse.comp`.
  - `shaders/decode/` (Slice B — QSA): `qsa_qkv_idx_nvfp4.comp`, `qsa_rope_kv_nvfp4_append.comp`, `qsa_indexer_score_hist.comp`, `qsa_indexer_top512_select.comp` *(with Gate 0.8D hardening note #1 `tail_beg` fix at line 378)*, `qsa_sparse_attn_nvfp4.comp`, `qsa_splitk_lse_reduce.comp`.
  - `shaders/prefill/prefill_fa2_hd256.comp` *(locked to Symmetric Split-D `Br=64 × Bc=32`, `WG=256`, `11.85 TFLOPS` `#67`)*.
  - `src/gpu/pipelines/single_layer_pipelines.h/.cpp`.
- **`@algo-hacker` (`tests/parity/`):** `test_slice_a_deltanet_engram_parity.cpp`, `test_slice_b_qsa_parity.cpp`.

### 5.2 Slice A & Slice B Kernel Chains, Push Constants (`<= 128 B`), Dispatch Geometry & ABI Contracts
*(All non-coopmat shaders use **0 descriptor sets** — 100% BDA + `<= 128 B` PCs; `prefill_fa2_hd256` binds Set 0 `b0..b3` + BDA. Mandatory `VkMemoryBarrier2` `COMPUTE(SHADER_WRITE) → DRAW_INDIRECT | COMPUTE(SHADER_READ)` after `decode_indirect_setup_q4` and `router_top8_ert_dispatch_q4`.)*

| # | Shader (`.comp`) | Slice | PC (B) | WG / Grid | Key Behavioral & ABI Contract |
| :-: | :--- | :---: | :---: | :---: | :--- |
| 1a | `hc_pre_attn_merge_norm` | A, B | `96 B` | `(256,1,1)` / **`(1,1,1)`** | Strictly 1 WG (`#56` safe). If `SPEC_HAS_PREV_MOE && has_cpu_misses != 0`, **Wave-0 Lane-0 ONLY** calls `rebar_poll_cpu_moe()` + barrier. Loops `m = 0..active_m-1`: merges prev `down_partials` + `cpu_summed_partial[m]` → `X += inj_mlp * moe_out` → `h_norm = hc_norm(X)` (`+1.0`, `group_size=2048`) + `inj_attn = 2*sigmoid((W_inj @ h_norm)/4)` (`<= 1,024 B` LDS). *(On Layer 1, `SPEC_HAS_PREV_MOE=0` since `engram_l1_gate_conv_fuse` already merged Layer 0's MoE before PLE!)* |
| 1b | `hc_wdown_silu_nvfp4` | A, B, Final | `64 B` | `(32,1,1)` / `(64,1,1)` or `(256,1,1)` | Full-32-CU NVFP4 GEMV (`SPEC_M_SPLIT {0,1}`, `208.3 GB/s`, `~5.4 µs`, `0 B` LDS): computes `z_256 = silu((W_down[256, 8192] @ h_norm) / 4.0f)`. |
| 1c | `hc_wup_mix_nvfp4` | A, B, Final | `72 B` | `(32,1,1)` / `(512,1,1)` or `(2048,1,1)` | Full-32-CU NVFP4 GEMV (`SPEC_M_SPLIT {0,1}`, `208.3 GB/s`, `~5.4 µs`, `0 B` LDS): each wave computes 4 output dims across all 4 streams `W_up[4×2048, 256] @ z_256` → `mixed[d] = 0.25 * sum_s(sigmoid(w[s,d]) * h_norm[s,d])` directly in registers (zero `[M, 8192]` round-trip!). |
| 2 | `gdn_inproj_nvfp4` | A | `72 B` | `(32,1,1)` / `(N_gdn/4\|N_gdn,1,1)` | Proven `208.3 GB/s` `v_pk_fma_f16` NVFP4 GEMV producing `(q_raw, k_raw, v_raw, z_t, a_t, b_t)`. |
| 3 | `gdn_conv1d_silu_l2norm` | A | `72 B` | `(32,1,1)` / `(N_conv/32,1,1)` | Sequential `m = 0..active_m-1` per 32-ch WG (`conv_buf[cur → cur^1]`), `SiLU`, L2-norm (`q * 1/sqrt(128)`), `alpha/beta` gates, saves FP32 replay inputs for `m = 0..initial_m-2`. |
| 4 | `gated_deltanet_decode` | A | `80 B` | `(32,1,1)` / `(32,32,1)` | Gate 0.8D-1 `238.1 GB/s` kernel: loads `S_buf[cur]` once, loops `m = 0..active_m-1` in registers via `deltanet_step_row()`, writes `S_buf[cur^1]` once, applies **`Qwen4MoeTextRMSNormGated` (plain `weight`, NO `+1.0`, `* sigmoid(z_t)`)**. |
| 5a | `engram_l1_poll_wait` | A (`L==1` entry) | `48 B` | `(32,1,1)` / **`(1,1,1)`** | Runs at **Layer-1 ENTRY** (hides behind Layer 0 ONLY!). **Wave-0 Lane-0 ONLY** calls `rebar_poll_engram_l1()` (`clockRealtimeEXT()` bounded, `#56` safe) + `memoryBarrierBuffer();`. |
| 5b | `dense_nvfp4_gemv` (`W_KV_eng`) | A (`L==1` entry) | `72 B` | `(32,1,1)` / `(2560\|10240,1,1)` | Full-32-CU `208.3 GB/s` (`~54 µs`) NVFP4 GEMV reading FP32 `m_rebar.engram_l1_rows[m]` × fused `W_KV_eng [10240, 2048]` (`key_proj [8192,2048]` + `value_proj [2048,2048]`, `11.25 MiB`). |
| 5c | `engram_l1_gate_conv_fuse` | A (`L==1` entry) | `96 B` | `(256,1,1)` / **`(1,1,1)`** | Sequential `m = 0..active_m-1` inside 1 WG (`0` Conv1D race!): closes Layer-0 MoE merge → `X_1`, computes `norm_key` & `norm_query` (`+1.0`), signed-sqrt `g = sqrt(max(|g|,1e-6))*sign(g)`, `gated_val = sigmoid(g)*value`, `norm_conv` (`+1.0`), **dilated causal `Conv1D(K=4, dilation=3)`** (`engram_conv_buf[cur → cur^1]`, `288 KiB` FP32 = `9` toks × `8192` ch, saving `m = 0..initial_m-2` to replay buf), and writes `X_1 += ple_out` (`<= 1,024 B` LDS). |
| 6 | `qsa_qkv_idx_nvfp4` | B, MTP | `72 B` | `(32,1,1)` / `(N_qsa/4\|N_qsa,1,1)` | Full-32-CU `208.3 GB/s` NVFP4 GEMV producing **`2× q_proj [Q(4096), gate(4096)]`**, `K[512]`, `V[512]`, and **`index_qk_proj [q_idx(4×128), k_idx(1×128)]`**. |
| 7 | `qsa_rope_kv_nvfp4_append` | B, MTP | `96 B` | `(32,1,1)` / `(21,1,1)` | Sequential `m = 0..active_m-1` per WG (`0..15` Q, `16..17` K, `18..19` V, `20` `q_idx`/`k_idx`): `q_norm`/`k_norm` (`+1.0`) + partial M-RoPE (`qsa_rotary_dim = 64`, `[64..255]` `0`-ULP passthrough `#6`) + native NVFP4 block-16 KV append (`1,152 B`/blk); WG `20` does `q_idx` `q_layernorm (+1.0)` → partial RoPE (`64/128`), and `k_idx` **FP32 mean-pool over 4 raw keys → `k_layernorm (+1.0)` → partial RoPE with group-start `(cos_0, sin_0)`** + ping-pong `qsa_idx_tail_buf[cur → cur^1]` & `qsa_idx_tail_replay[0..2]` (`11` QSA layers). |
| 8 | `qsa_indexer_score_hist` + `qsa_indexer_top512_select` | B, MTP | `72 B` / `56 B` | `(256,1,1)` / `(128,M,1)` & `(1024,1,1)` / `(1,M,1)` | Gate 0.8D-2 `222.0 GB/s` (`57.8 µs/L` @ 264k): computes `relu(q_idx @ k_idx^T).sum(0..3) / sqrt(128.0)`, canonical `-0.0f → +0.0f`, exact Top-512 ascending (incl. `tail_beg` hardening fix), auto-clears `hist_global[m]`. |
| 9 | `qsa_sparse_attn_nvfp4` + `qsa_splitk_lse_reduce` | B, MTP | `72 B` / `64 B` | `(256,1,1)` / Ind `(S,2,M)` & `(32,1,1)` / Ind `(16,M,1)` | Gate 0.8D-3 `17.0 µs/L` LDS-staged sparse decode (`4.0 KiB` LDS) + `1.3 µs/L` reduce folding **`* sigmoid(gate)`** right before `O_proj`! |
| 10 | `dense_nvfp4_gemv` (`O_proj`) | A, B, MTP | `72 B` | `(32,1,1)` / `(512\|2048,1,1)` | Proven `208.3 GB/s` NVFP4 GEMV (`4096 → 2048`). |
| 11a | `hc_post_mixer_norm` | A, B, MTP | `88 B` | `(256,1,1)` / `(1,1,1)` | Loops `m = 0..active_m-1`: `X += inj_attn * mixer_out` → `h_norm = hc_norm(X)` (`+1.0`) + `inj_mlp = 2*sigmoid((W_inj @ h_norm)/4)` (`<= 1,024 B` LDS); followed by `hc_wdown_silu_nvfp4` + `hc_wup_mix_nvfp4` → `mixed_moe[m, 2048]`. |
| 11b | `router_fp16_gemv_q4` | A, B, MTP | `56 B` | `(32,1,1)` / `(64,1,1)` | Full-32-CU FP16 Router GEMV (`0 B` LDS, `<= 48` VGPRs, `>= 200 GB/s`, `~5 µs/L`) → L2 `router_logits[4][256]`. |
| 11c | `router_top8_ert_dispatch_q4` | A, B, MTP | `96 B` | `(256,1,1)` / `(1,1,1)` | Spec `SPEC_IS_MTP {0,1}`: Top-8 (`vram_affinity_beta == 0.0` `#45`, lowest `expert_id` tie-break) + shared-expert sigmoid gate; `SPEC_IS_MTP==0` probes `80 KiB` ERT + Wayland `ResSkip` (`#32`); `SPEC_IS_MTP==1` bypasses ERT (`vram_slot_idx = expert_id`, `has_cpu_misses = 0`). Packs `U` VRAM + `1` folded Shared Expert, writes indirect args + `M_REBAR` doorbell. |
| 12 | `moe_nvfp4_gate_up_swiglu_q4` & `moe_nvfp4_down_proj_q4` | A, B, MTP | `56 B` | `(32,1,1)` / Ind `(32\|128, U+1, 1)` | Unified masked `16(N) × 4(M)` `v_pk_fma_f16` over `1,773,568 B` NVFP4 slots (`64`-bit BDA; `mtp_experts_base` for MTP, `shared_slot_bda` for shared) → `swiglu_buf` (`36 KiB`) → FP32 `down_partials` (`288 KiB`, `0` atomics). |
| 13 | `prefill_fa2_hd256` | B (Prefill) | `64 B` (`Set 0`) | `(256,1,1)` / `(ceil(Q_sub/64),16,1)` | Locked Gate 0.8D-4 **Symmetric Split-D `Br = 64 × Bc = 32`** (`VGPR=128`, `Waves=8`, `LDS=23.0 KiB`, `11.85 TFLOPS`, `<= 5.8 ms` @ `Q_sub=256, kv=16k` `#67`). |

### 5.3 Milestone 1C Exit Gates (Compile, Live ACO ISA & Dual-Slice Parity)
1. **Compile & Live ACO ISA Gate:** All 22 1C `.comp` shaders pass `glslangValidator` + `spirv-val` + live `VK_KHR_pipeline_executable_properties` (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0`; `hc_wdown_silu_nvfp4` & `hc_wup_mix_nvfp4`: `<= 64` VGPR, `0` LDS, `16` waves, `>= 200 GB/s`; all Gate 0.8D assertions §2.2).
2. **Slice A Parity Gate (`test_slice_a_deltanet_engram_parity`, `M ∈ {1, 3, 4}`, forced `(8V/0R)`, `(4V/4R)`, `(0V/8R)`):**
   - `0` NaN/INF; `Qwen4MoeTextGatedResidual` HC `<= 1e-4` (`cos >= 0.99999`); Gated DeltaNet (`plain weight + sigmoid(z_t)`) `S_t <= 1e-4`, `o_t <= 5e-4` (`cos >= 0.99995`).
   - **Parameterized MTP Rollback (`initial_m ∈ {3, 4}`, `a ∈ 1..initial_m`):** Post-rollback `S_commit`, `conv_commit`, and `288 KiB` dilated `engram_conv_commit` **`0`-ULP (`memcmp == 0`)** vs `M = 1`.
   - **`layers.1` Entry PLE/Engram:** `engram_l1_rows[4][16][128]` **`0`-bit match** (`Q8_0_BLK32` + CLOCK row cache + `eos=248044` segment reset); signed-sqrt gate + `K=4, d=3` conv output `<= 5e-4` (`cos >= 0.99995`); `M ∈ {3, 4}` dedup **`0`-ULP** vs `M = 1`.
   - `Router + Shared + Hybrid MoE`: router logits `<= 5e-4`, `100%` Top-8 exact (`#45`), FP32 ReBAR partial `<= 1e-4`, final `X_{L+1} <= 1.5e-3` (`cos >= 0.9999` vs hybrid oracle; `cos >= 0.995` vs 4.5-bpw native ref).
3. **Slice B Parity Gate (`test_slice_b_qsa_parity`, `32k` & `264k`, `M ∈ {1, 3, 4}`):**
   - `2× q_proj + QK-Norm (+1.0) + Partial RoPE (64/256)` (incl. `q_pos = 264,191` `#6`): `[0..63]` `<= 5e-4`, `[64..255]` **`0`-ULP passthrough**, `* sigmoid(gate)` verified, `0` NaN/INF.
   - `index_qk_proj` + FP8 Block-4 Indexer (`mean-pool → k_layernorm → group-start (cos_0, sin_0) RoPE`): raw scores `<= max(2e-2, 2e-3*|score|)` (accounting for FP16 dot ULP `#28`), **`100%` exact Top-512 `block_id` match** (incl. `num_blocks % 4 != 0` heavy ties & 66k zero-ties; partial-block MTP rollback at `pos_base % 4 != 0` **`0`-ULP** vs `M = 1`!).
   - `Top-512 NVFP4 Sparse Attn`: `<= 1e-3` (`cos >= 0.9999`), **`0`-ULP repeatability**; `Prefill FA-2 HD=256 (64×32)`: `<= 1e-4`; `Hybrid MoE + HC`: `<= 1.5e-3` (`cos >= 0.9999`).

---

## 6. Milestone 1D — Full 40-Layer Headless `32k`/`264k` + Wayland `32k` + `.kvc` v2 + MTP Bring-Up

### 6.1 File List & Strict Ownership
- **`@judge-verifier`:** `include/qwen4/decode_graph_abi.h` (`601`-dispatch schedule, 1D preamble/LM-head/MTP PCs, `Q4DecodeConfig`, `Q4DecodeTelemetry`).
- **`@systems-io-eng` (`src/runtime/`, `src/io/`):**
  - `src/runtime/decode_scheduler.h/.cpp`: Full 40-layer Headless `32k`/`264k` (`1` pre-recorded submit, `0` disk experts) & Wayland `32k` (`4 × 10`-layer submits `<= 12 ms` each) + deadlock-free Core-0 dual-event server loop (8-way AVX2 CLOCK Engram row cache probe + `ring_engram` CQE reap + `gpu_req_seq` poll interleaved with `vkGetFenceStatus == VK_NOT_READY` + trailing drain check).
  - `src/runtime/promo_prefetch.h/.cpp`: Wayland-only submit-boundary **native `4.5-bpw` VRAM promotion (`HQ-2` strict!)**: `<= 2` promos/block on `B1..B3` only (hard-paused during `B0` until `engram_done_seq` posts; sources strictly from `.q4k` `slab_4p5`, NEVER from `3.5-bpw` RAM!) + EWMA `>= 85%` (`#55`) prefetch of interior `3.5-bpw` experts into Slice 0's `32 MiB` (`24`-slot) quarantine ring + `> 30%` 32-tok `k = 8` warmup (`#32`).
  - `src/runtime/mtp_orchestrator.h/.cpp`: Parameterized 1-layer QSA MTP (`layer 10`, **default depth-2 `M = 3`**, A/B `--mtp-depth 3` `M = 4`, `initial_m ∈ {1, 2, 3, 4}`): runs `CB_MTP_DRAFT[0..depth-1]` (`mtp.pre_fc_norm_{embedding,hidden}` + `mtp.fc_{embedding,hidden}` + MTP QSA `layer 10` + `SPEC_IS_MTP=1` 256 experts + `mtp.hyper_connection_mixer` → shared Q8 `lm_head`) + `CB_HEADLESS_M_VERIFY` + greedy/Philox-4x32-10 acceptance + `0`-ULP `CB_GDN_ROLLBACK` (`a < initial_m`) & `gdn_state_buf_idx ^= 1` flip (`a == initial_m`: `0 µs`).
  - `src/io/kvc_io.h/.cpp`: `.kvc` v2 A/B `4 KiB` CRC32C manifest (all 7 sections incl. `288 KiB` dilated `engram_conv1d` & `24 KiB` 11-layer `qsa_idx_tail`) + pipelined bounce-pipe (`3 × 2 MiB` stock / `3 × 8 MiB` configured `#46, #47`; `>= 4,096`-tok / `>= 60 s` append-only cadence).
  - `src/runtime/qwen4_cli_main.cpp`: `qwen4_decode` CLI (`--mtp-depth {0|1|2|3}`, default `2` Headless).
- **`@kernel-architect` (`shaders/decode/`, `src/gpu/pipelines/`):**
  - `decode_indirect_setup_q4.comp` (`<= 32` VGPR, `0` LDS, `16` waves; resets ONLY transient flags, never monotonic doorbells or `#32` counters).
  - `embed_hc_init_q4.comp` (`<= 24` VGPR, `0` LDS, Ind `(64, M, 1)`; `embed_tokens.repeat(1, 1, 4)` → `X_0`).
  - `final_hc_merge_norm.comp` (`WG=(256,1,1)`, **`grid=(1,1,1)`** `#56` safe!, `<= 48` VGPR, `<= 1,024 B` LDS, `16` waves, `MSG_RTN_GET_REALTIME >= 2`; Wave-0 Lane-0 L39 ReBAR poll + barrier + sequential `m = 0..active_m-1` merge + `X_40` + `hc_norm(X_40)`, followed by `hc_wdown_silu_nvfp4` + `hc_wup_mix_nvfp4` (`hyper_connection_mixer`, `use_combine=False`) → `h_final[m]` directly to `lm_head` with **NO extra final RMSNorm**!).
  - `lm_head_q8_gemv_q4.comp` (`WG=(32,1,1)`, Ind `(62080, M, 1)` exact `248,320 / 4`, `<= 64` VGPR, `0` LDS, `16` waves, `>= 200 GB/s`; planar `Q8_0` block-32 `515.31 MiB`).
  - `lm_head_argmax_topk_q4.comp` (`WG=(256,1,1)`, Ind `(256, M, 1)` + `(1, M, 1)`, `<= 32` VGPR, `<= 4,096 B` LDS; reduces into `m_rebar.lm_out[m]`).
  - `mtp_fusion_norm_q4.comp` (`WG=(256,1,1)`, `grid=(1,1,1)`, `<= 48` VGPR, `<= 1,024 B` LDS: `mtp.pre_fc_norm_embedding(embed)` + `mtp.pre_fc_norm_hidden(h_prev)` (`+1.0`), followed by `dense_nvfp4_gemv` `mtp.fc_embedding` + `mtp.fc_hidden` sum & `.repeat(1,1,4)`).
  - `gdn_conv_rollback_commit.comp` (**`grid=(42,1,1)`**: WGs `0..29` 30 GDN `conv1d` + WG `30` `288 KiB` dilated `layers.1` PLE `conv1d` + WGs `31..40` 10 main QSA `qsa_idx_tail` + **WG `41` strictly MTP QSA `layer 10` `qsa_idx_tail`**; `<= 32` VGPR, `0` LDS, `< 10 µs`). `gated_deltanet_rollback_commit` runs strictly `grid=(32,32,30)` (no GDN MTP slice).
  - `src/gpu/pipelines/decode_graph_pipelines.h/.cpp`: Pre-recorded CB templates (`CB_HEADLESS_M1`, `CB_HEADLESS_M_VERIFY` for `M ∈ {2,3,4}`, `CB_WAYLAND_BLOCK[4]`, `CB_MTP_DRAFT[3]`, `CB_GDN_ROLLBACK`).
- **`@algo-hacker` (`tests/parity/`):** `test_full_40layer_parity.cpp`, `test_mtp4_and_kvc_v2_parity.cpp`, `test_wayland_resskip_and_trace.cpp`.

### 6.2 Exact Pre-Recorded Dispatch Graph & Submit Cadence (`601` Dispatches/Step)
- **Exact Dispatch Count / 40-Layer Step:**
  - `30` GDN layers × `14` (`3` attn HC + `gdn_inproj`, `gdn_conv1d`, `deltanet_decode`, `O_proj` + `3` mlp HC + `router_gemv`, `router_top8_ert`, `moe_gate_up`, `moe_down`) = **`420`**
  - `10` QSA layers × `17` (`3` attn HC + `qsa_qkv_idx`, `qsa_rope_kv_append`, `indexer_hist`, `indexer_top512`, `sparse_attn`, `splitk_reduce`, `O_proj` + `3` mlp HC + `router_gemv`, `router_top8_ert`, `moe_gate_up`, `moe_down`) = **`170`**
  - `layers.1` Entry PLE / Engram (`engram_l1_poll_wait`, `dense_nvfp4_gemv W_KV_eng`, `engram_l1_gate_conv_fuse`) = **`3`**
  - Preamble + Final Readout + Head (`decode_indirect_setup`, `embed_hc_init`, `final_hc_merge_norm`, `hc_wdown_silu`, `hc_wup_mix`, `lm_head_q8`, `argmax_s1`, `argmax_final`) = **`8`**
  - **Exact Total = `420 + 170 + 3 + 8 = 601` dispatches/step** (`<< 1,500–2,000` `[GROUND_TRUTH §3 #2]`; eliminates all single-CU HC `W_down`/`W_up`, PLE `W_KV_eng`, and Router cold GDDR6 walls!).
- **Headless TTY (`32k`/`264k`):** `1` pre-recorded indirect submit/step (`CB_HEADLESS_M1` or `CB_HEADLESS_M_VERIFY` for `M = 3` default / `M = 4` A/B; watchdogs `200 ms` MoE / `50 ms` Engram; `disk_miss_count == 0`, `0` L0/L1 CPU misses).
- **Wayland `32k` Interactive (`4 × 10`-Layer Block Submits, `<= 12.0 ms`/block `< 16.6 ms` KWin `#22`):**
  - `B0 (L0..9)`: Preamble + `8` GDN + `2` QSA + `L1` Entry PLE (NVMe promos/prefetch hard-paused until `engram_done_seq` posts!)
  - `B1 (L10..19)`: `7` GDN + `3` QSA | `B2 (L20..29)`: `8` GDN + `2` QSA | `B3 (L30..39)`: `7` GDN + `3` QSA + Final HC Mixer + Q8 LM Head + Argmax.
  - Watchdogs `100 ms` MoE / `20 ms` Engram; submit-boundary ERT commits strictly between blocks (`#21`, `HQ-2` native `slab_4p5` only).

### 6.3 Milestone 1D Exit Gates (Final Phase 1 Bring-Up Lock)
1. **Compile & Live ACO ISA Gate:** All 1D shaders pass `glslangValidator` + `spirv-val` + live `VK_KHR_pipeline_executable_properties` (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0`; `lm_head_q8_gemv_q4 >= 200 GB/s`).
2. **Runtime & Hardware Telemetry Gate (`>= 64` steps @ `32k` & `264k`):**
   - Exact **`601`** dispatches/step; `0` dynamic `vkAllocateMemory`; `/proc/meminfo` `Cached` Δ `< 16 MiB`, `SwapFree` Δ `== 0 KiB`, `major-faults == 0`, `0` `-EFAULT`/`-ENOMEM` under stock `ulimit -l = 8,192 KiB`.
   - Headless `264k`: `disk_miss_count == 0`, `1`-submit idle gap `<= 0.50 ms`, `engram_watchdog_tripped == 0`, `0` L0/L1 CPU misses (`HQ-3`), `140.25 MiB` 8-way AVX2 CLOCK row cache hit rate logged.
   - Wayland `32k` (`4 × 10`-layer submits): every block submit `<= 12.0 ms` (`0` KWin drops/TDR), `0` mid-submit ERT mutations (`#21`), `0` `Q3_SYM_E4M3` RAM→VRAM promo violations (`HQ-2`), `0` NVMe promos during `L0..1` Engram window.
   - `.kvc` v2 save + pipelined restore (`32k` & `264k`, all 7 sections incl. `288 KiB` dilated `engram_conv1d` & `24 KiB` 11-layer `qsa_idx_tail`): `>= 2.0 GB/s`, `0` `-EFAULT`, A/B CRC32C recovery verified, **`max_abs_logit_diff == 0.0` (`0`-ULP)** (`#46, #47`).
3. **Numerical Parity, Parameterized MTP Rollback, `0`-ULP Repeatability & Trace Gates (`tests/parity/` 1D):**
   - `0` NaN/INF across all 40 layers & 64 steps; final `hyper_connection_mixer` `h_final` `cosine_sim >= 0.999`; Q8 LM Head logits vs hybrid `.q4fx`: `cosine_sim >= 0.9995`, `max_abs_logit_diff <= 5e-2`, `KL <= 0.015` (and hybrid 4.5/3.5-bpw vs all-4.5-bpw native ref: `KL <= 0.035`, PPL Δ `<= +1.5%`); greedy Top-1 `100%` (synthetic) / `>= 98%` (real).
   - **1-Layer Parameterized QSA MTP (`initial_m ∈ {3, 4}`, `a ∈ {1 .. initial_m}`, incl. `pos_base % 4 != 0`):** Greedy `100%` bit-exact token match vs `M = 1`; post-rollback `S_commit`, `conv_commit`, `288 KiB` `engram_conv_commit`, and all **`11` QSA `qsa_idx_tail`s (`0..9` main + `10` MTP)** **`0`-ULP (`memcmp == 0`)** vs `M = 1`; stochastic Philox-4x32-10 `100%` acceptance parity vs M0 oracle.
   - **`0`-ULP Repeatability:** `N = 10` repeated `32k` runs produce `memcmp == 0` on all logits & tokens (`#45`).
   - **Wayland `32k` `ResSkip` & `.q4rtr` Trace Replay:** Verifies `skipped_disk_count` + `> 30%` 32-tok `k = 8` warmup (`#32`), bounded drift (`KL <= 0.02` Coding `thresh=0.04` / `KL <= 0.04` Prose `thresh=0.07`, greedy Top-1 `>= 97%`), `0` disk experts in Headless `264k` trace replay, and `0` use-after-evict (`#21`).

---

## 7. Explicit Deletion List (Inkling-Only & Falsified Paths — DO NOT IMPLEMENT)

All items below are permanently removed from the Qwen4-35B-A3B engine and MUST NOT appear in `CMakeLists.txt`, `include/qwen4/`, `shaders/`, `src/`, `tools/`, or `tests/`:

1. **TurboQuant FWHT / TQ3 / K4V3 KV Compression:** Delete `fwht128.glslh`, `src/cpu/fwht_tq.*`, `fused_rope_kvstore_tq.comp`, `flash_decode_splitk_tq3.comp`, `flash_decode_splitk_k4v3.comp`, `splitk_lse_reduce_invfwht.comp`, `fwht_sign_seed_u64`, and Lloyd-Max `C3`/`C4` tables (replaced by QSA FP8 block-4 indexer + native NVFP4 KV).
2. **40-Visit 1,024-Token Local Sliding-Window Ring (`160.625 MiB`):** Delete `local_attn_decode.comp`, `sliding_ring_write_head`, and `.kvc` local-ring section (replaced by 30 Gated DeltaNet FP32 recurrent layers).
3. **MXFP8 (`e8m0`) Routed & Dense Experts (`8,212,480 B` slots):** Delete `InkMxfp8ExpertSlot`, `src/cpu/avx2_mxfp8.*`, `SPEC_WEIGHT_FMT=1`, and all `e8m0` scale paths (replaced by uniform `1,773,568 B` 4.5-bpw NVFP4 VRAM + `1,384,448 B` 3.5-bpw zero-preserving `Q3_SYM_E4M3` cold RAM).
4. **Looped-Core Steering, Sinkhorn-Knopp HC, GDN MTP Branch & `4 KiB`-Page Engram LRU:** Delete `fused_looped_core_preattn.comp`, `CrossPassRank64Gate`, `DepthMix`, `LoopGate`, Sinkhorn-Knopp mHC, GDN MTP fallback branches (`mtp.layer_types == ["full_attention"]` strictly), extra post-HC final RMSNorm before `lm_head`, and the `256 MiB` `4 KiB`-page Engram LRU (replaced by `Qwen4MoeTextGatedResidual` + `hyper_connection_mixer` + `140.25 MiB` 8-way AVX2 CLOCK row cache).
5. **Phase 0 / Battle Falsified Paths:** `prewarm_ic.comp` (`#60`), Path B multi-miss CPU+PCIe co-scheduling (`#53`), `clockARB()` (`#58`), `DEVICE_UNCACHED_BIT_AMD` on `GTT_STAGING` (`#59`), `mmap`+`mlock` expert backing (`#26`), `SQPOLL=on` (`#27`), SMT AVX2 workers (`#29`), multi-CU ReBAR polling (`#56`), non-split `64×16` / `32×32` Split-D FA-2 `HD=256` (`#67`), and Phase 1 LoRA hooks (`lora_down_a.comp`).
