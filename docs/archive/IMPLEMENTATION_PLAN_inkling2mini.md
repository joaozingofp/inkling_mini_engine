# Inkling 2 Mini on RX 7600 (`gfx1102`) — Phase 1 Implementation Plan

> **Status:** LOCKED FINAL (Phase 1 Tech Lead `@judge-verifier`, reconciled from `@algo-hacker` (#7), `@systems-io-eng` (#8), `@kernel-architect` (#9), and all 7 BLOCKING + 4 MINOR audit findings from `@silicon-redteamer` (#11)).
> **Immutable Anchors:** `ARCHITECTURE_SPEC.md`, `.agents/context/GROUND_TRUTH.md`, `.agents/context/EMPIRICAL_BASELINE.md`, `.agents/context/DEAD_ENDS.md` (`#1–#63`), and Phase 0 proven shaders (`phase0/shaders/fused_qkv_lora16_v2.comp`, `flash_decode_splitk_tq3_v3.comp`, `prefill_fa2_bc32_v3.comp`, `rebar_poll_test.comp`).
> **Non-Negotiable Scope Rule:** Zero re-litigation of settled architecture decisions or `DEAD_ENDS.md #1–#63`. Zero overlapping file ownership across the 5 Phase 1 roles.

---

## 0. Live Hardware Anchors, CMake Layout & 5-Role File Ownership

### 0.1 Locked Empirical Silicon Constants (`EMPIRICAL_BASELINE.md`, `DEAD_ENDS #52–#63`)
All budgets, allocators, pre-flight checks, and exit gates anchor to live telemetry on `marcryzen-llinus` (CachyOS Linux `7.3.6-3-cachyos`, Mesa `26.3.1` RADV ACO, Vulkan `1.4.363`, RX 7600 `gfx1102`, Ryzen 5 5600X 6C/12T no iGPU, 2× DRAM-less NVMe on Btrfs):

| Hardware Parameter | Locked Live Value | Engineering Rule |
| :--- | :--- | :--- |
| **VRAM (`sysfs`)** | **`7.984 GiB`** (`8,573,157,376 B`) | Unified BDA Arena clamped to `floor_2MiB(min(target, sysfs_vram - os_reserve - fixed))`: **`<= 4.384 GiB`** (`2,244 × 2 MiB`) Wayland (`2.20 GiB` OS reserve) / **`<= 6.234 GiB`** (`3,191 × 2 MiB`) Headless (`0.35 GiB` OS reserve) (`#38, #52`). |
| **GTT (`sysfs`)** | **`7.775 GiB`** (`8,347,820,032 B`) | Vulkan GTT strictly `128 MiB` staging (`MemType[5]`) + `2 MiB` `M_REBAR` (`MemType[10]`/`[8]`) = `130 MiB` (`1.67% <= 2%`). Never import the `6–11 GiB` CPU `MAP_HUGETLB` pool into Vulkan (`#19`). |
| **GDDR6 Streaming Ceiling** | **`251–255 GB/s`** stock (`252 GB/s` ref) | `75%–85%` decode target = **`190–217 GB/s`** (`fused_qkv_lora16_v2`: `208.3 GB/s`; `flash_decode_splitk_tq3_v3`: `198.9–213.4 GB/s`). |
| **PCIe 4.0 x8 H2D** | **`14.21 GB/s`** (4-region `vkCmdCopyBuffer`) | `4.273 MiB` NVFP4 H2D + launch = `350.3 µs`; `7.832 MiB` MXFP8 = `612.9 µs`. |
| **5600X DDR4 (5c No-SMT)** | **`39.09 GB/s`** (Cores 1–5; Core 0 coord) | **`M_break(NVFP4) = M_break(MXFP8) = 4`** locked; Path B multi-miss co-scheduling permanently disabled (`-80.9%` at `K=8` MXFP8 `#53`). |
| **NVMe (`O_DIRECT` DRAM-less)** | `1.90–3.07 ms` / `4.273 MiB` (`27.0 ms` HoL) | Wayland prefetch EWMA gate strictly **`>= 85%`** (`#55`, L18 & L20–23 hard-disabled `#31`); Btrfs `chattr +C` (`FS_NOCOW_FL`) enforced. |
| **GPU Real-Time Clock** | **`clockRealtimeEXT()`** (`100 MHz`, `10 ns`/tick) | **BAN `clockARB()`** (`HW_REG_SHADER_CYCLES` 20-bit wrap trap `#58`). |
| **ReBAR Coherency** | **`VK_AMD_device_coherent_memory`** (`MemType[10]` `0xce` → `[8]` `0xc6`) | Strictly scoped to `2 MiB` `M_REBAR` (`<2 µs` GPU wakeup). **NEVER** use `DEVICE_UNCACHED_BIT_AMD` on `128 MiB` `GTT_STAGING` (`MemType[5]` `0x0e` `#59`). |
| **Path A1 (`prewarm_ic`)** | **FALSIFIED / REJECTED** (`#60`) | Max `+10.4–14.0 µs << +50 µs` gate; excluded from Phase 1. |
| **ACO ISA Tooling** | **`VK_KHR_pipeline_executable_properties`** | Live RADV ACO stats + AMDGCN ISA audit at pipeline creation (`/usr/bin/rga` is `ripgrep-all` `#52`). |
| **VGPR / LDS Silicon Caps** | `128 KB` VGPR/SIMD (`1,024` VGPRs), `64 KiB` max LDS/WG (`128 KiB`/WGP) | `Spilled VGPRs == 0`, `Spilled SGPRs == 0`, `Scratch == 0 B` on ALL shaders (`#1, #62`). |

### 0.2 Master Directory Tree & Zero-Overlap Ownership Matrix

| Role | Exclusive Owned Paths (No Other Role May Write) | Phase 1 Responsibility |
| :--- | :--- | :--- |
| **`@judge-verifier`** | `IMPLEMENTATION_PLAN.md`, `CMakeLists.txt`, `cmake/*`, `include/inkling/*` | Root CMake, SPIR-V build rules, compiler flags, unified C++/GLSL-mirrored ABI headers, CTest exit gates. |
| **`@systems-io-eng`** | `tools/ink_packer/*`, `src/runtime/*`, `src/io/*`, `src/cpu/*` | `.ink` packer & inspector, pre-flight, Vulkan init, BDA Arena, GTT staging, `M_REBAR`, `io_uring` huge-page pool, 5-core AVX2, ERT, single-layer & 48-visit schedulers, `.kvc` I/O. |
| **`@kernel-architect`** | `shaders/*`, `src/gpu/pipelines/*` | All GLSL `.glslh`/`.comp` kernels, startup self-test shaders & runner, forced-Wave32 pipeline compiler, live `VK_KHR_pipeline_executable_properties` ISA auditor, pre-recorded graph builders. |
| **`@algo-hacker`** | `tools/oracle/*`, `tests/parity/*` | M0 Python FP64/FP32 oracle, `.igfx` golden & `.irtr` routing trace generators, fixture packer manifest interface, all 1B/1C/1D C++ numerical parity & determinism test harnesses. |
| **`@silicon-redteamer`** | *(Read-only — zero file writes)* | Plan hostile audit + independent milestone gate audit (live ACO ISA dumps, `objdump` AVX2 audit, `sysfs`/`/proc/meminfo` logs, parity JSON reports). |

### 0.3 Root CMake & Compiler Flag Policy (`CMakeLists.txt`, `cmake/InklingOptions.cmake`, `cmake/InklingShaders.cmake`)
- **Minimum CMake:** `3.24`, C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_STANDARD_REQUIRED ON`).
- **Global C++ Warnings & Arch Flags (`cmake/InklingOptions.cmake`):**
  - `-Wall -Wextra -Werror -Wno-missing-field-initializers -O3 -march=znver3 -mavx2 -mfma -mf16c -msse4.2`
  - **Explicitly BANNED flags:** `-ffast-math`, `-Ofast`, `-ffinite-math-only`, `-funsafe-math-optimizations`, `-mdaz-ftz` (preserves strict IEEE `NaN`/`INF` detection, FP32 subnormal safety, and `0`-ULP determinism `#18, #28, #45`).
- **Dependencies:** `Vulkan::Vulkan` (headers `>= 1.3.280`, runtime `1.4.363`), `PkgConfig::LIBURING` (`liburing >= 2.6`, live `2.15`), `Threads::Threads`, `glslangValidator`, `spirv-val`, `Python3` (`numpy`, `scipy` optional).
- **SPIR-V Compilation Macro (`cmake/InklingShaders.cmake`):**
  - Every `.comp` compiles at build time via:
    1. `glslangValidator -V --target-env vulkan1.3 -I ${CMAKE_SOURCE_DIR}/shaders/common <in.comp> -o <out.spv>`
    2. `spirv-val --target-env vulkan1.3 <out.spv>`
  - Output directory: `${CMAKE_BINARY_DIR}/shaders/*.spv` (path injected via `INKLING_SHADER_DIR` compile definition).
- **Static Libraries & Targets:**
  - `inkling_abi` (`INTERFACE`, `include/inkling/`) — Milestone 1A+
  - `ink_packer`, `ink_inspect` (executables from `tools/ink_packer/`) — Milestone 1A
  - `inkling_cpu` (`src/cpu/`), `inkling_io` (`src/io/`), `inkling_pipelines` (`src/gpu/pipelines/`), `inkling_runtime` (`src/runtime/`) — Milestone 1B+
  - `selftest_1b` (`src/runtime/selftest_1b_main.cpp`) — Milestone 1B
  - `test_quant_avx2_parity`, `test_ink_roundtrip`, `test_fwht_tq_cpu_parity` — Milestone 1B
  - `test_single_layer_parity`, `test_layer_edge_cases` — Milestone 1C
  - `inkling_decode` (`src/runtime/engine_cli_main.cpp`), `test_full_48visit_8k_parity`, `test_determinism_and_residency`, `test_trace_replay_validator` — Milestone 1D
- **CTest Registration:** `ctest --output-on-failure -L <1A|1B|1C|1D>` runs each milestone's exact compile, ISA, runtime, and numerical parity exit gates.

---

## 1. Unified Binary, Buffer & Shader ABI Contracts (`include/inkling/` & `shaders/common/`)

Every structure below is **little-endian**, **zero-implicit-padding**, verified by C++ `static_assert(sizeof(...) == ...)` and `offsetof(...)`, and mirrored identically in GLSL `std430` (`shaders/common/inkling_types.glslh`) and Python `struct` (`tools/oracle/`).

### 1.1 Exact Numeric & Quantization Rules (`include/inkling/oracle_abi.h`, `shaders/common/nvfp4_unpack.glslh`)
1. **NVFP4 (`e2m1` + `1 B e4m3fn` per 16 weights, `#18`):**
   - `e2m1` nibble `n ∈ 0..15`: sign `bit 3`, mag `n & 7 ∈ {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`.
   - **GPU `e2m1` normal-range unpack (`* 2^10 = 1024.0`, zero denorms):**
     `h = ((n & 7u) << 9) | ((n & 8u) << 12);` → `unpackFloat2x16(h0 | (h1 << 16)) * f16vec2(1024.0)` → exact values in `±{0, 0.03125, 0.0625, 0.09375, 0.125, 0.1875, 0.25, 0.375}` (`0x0200 * 1024 = 0x2800 = 0.03125` normal FP16 under `DenormPreserve 16`).
   - **GPU `1 B e4m3fn` unsigned scale unpack (`* 2^4 = 16.0`, total factor `2^10 × 2^4 = 2^14 = 16,384`):**
     For each scale byte `b` (`0x00..0x7E`; `0x7F`/`0xFF` masked to `0`):
     `h_s = ((b & 0x7Fu) == 0x7Fu) ? 0u : ((b & 0x7Fu) << 7);` → `unpackFloat2x16(h_s0 | (h_s1 << 16)) * f16vec2(4096.0)`.
     - Normal `e ∈ 1..15`: `(1 + m/8) * 2^(e-15) * 2^12 = ((1 + m/8) * 2^(e-7)) * 16.0` (max `0x7E` `448.0 → 7,168.0 << 65,504`).
     - Subnormal `e == 0, m ∈ 1..7`: `(m * 2^-17) * 2^12 = m * 2^-5 = (m * 2^-9) * 16.0` (exact normal FP16 under `DenormPreserve 16`).
   - **GPU `PINNED_STATIC` pre-scaled FP16 dense scales (`dtype = 4`, `FP16_PRESCALED_X16`):** `float16_t(e4m3_val * 16.0f)` (`<= 7,168.0`), loaded directly as `f16vec2` in `fused_qkv_lora16.comp` (`208.3 GB/s`).
2. **MXFP8 (`e4m3fn` + `1 B e8m0` per 32 weights, `#28`):**
   - `e4m3fn` weight `b ∈ 0..255`: `(b & 0x7F) == 0x7F` → `0.0f`; `e == 0` → `sgn * (m / 8.0) * 2^-6 = sgn * m * 2^-9`; `e ∈ 1..15` → `sgn * (1 + m/8.0) * 2^(e - 7)`.
   - **`e8m0` scale byte `s ∈ 0..255` (Unified Zero-Block Rule across Python/CPU/GPU):**
     - `s == 0x00` OR `s == 0xFF` → `0.0f` (blocks both OCP `NaN` and Zen 3 `2^-127` FP32 subnormal traps `#28`).
     - `s ∈ 0x01..0xFE` → exact normal FP32 `bit_cast<float>(uint32_t(s) << 23) = 2^(s - 127)`.
   - **CPU Zen 3 AVX2 (`src/cpu/avx2_mxfp8.cpp`):** Pure branchless vector `e4m3 → FP32` (zero LUTs, zero FP32 denormals: normal `((b&0x7F)<<20)+(120<<23)|sgn`, subnormal `e==0` via `float(m)*2^-9|sgn`).
   - **GPU `L20..23` `PINNED_STATIC` `QKV`/`O_proj` (`fused_qkv_lora16.comp`, `SPEC_WEIGHT_FMT=1`):**
     `h = ((b & 0x7Fu) == 0x7Fu) ? 0u : (((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))` → `unpackFloat2x16(...) * f16vec2(8.0)` (`w_norm = e4m3 / 32.0 ∈ [-14.0..+14.0]`; smallest subnormal `m=1`: `2^-17 * 8 = 2^-14 = 0x0400` exact normal FP16 under `DenormPreserve 16`, zero denorms!). Accumulate the 32-element block dot strictly in **FP32** (`v_dot2_f32_f16` via `GL_EXT_shader_dot_product` or FP32 `fma` — zero FP16 accumulator overflow for any `|x|`), then apply `(dot_f32 * 32.0f) * e8m0_f32` (**NEVER** pre-multiply `e8m0_f32 * 32.0f`, preventing `+INF` overflow on valid `e8m0 ∈ 0xFB..0xFE`).
3. **128-Point Randomized Orthonormal FWHT (`fwht_sign_seed_u64`):**
   - Diagonal sign vector `D[0..127] ∈ {-1, +1}` generated deterministically via 2 iterations of **SplitMix64** starting from `state = fwht_sign_seed_u64`:
     - Iteration 0 produces 64-bit `s0` → `D[i] = ((s0 >> i) & 1ULL) ? -1.0f : +1.0f` for `i = 0..63`.
     - Iteration 1 produces 64-bit `s1` → `D[64 + i] = ((s1 >> i) & 1ULL) ? -1.0f : +1.0f` for `i = 0..63`.
     - SplitMix64 step: `state += 0x9E3779B97F4A7C15ULL; z = state; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);`
   - Forward transform: `y = (1 / sqrt(128.0)) * H_128 * (D ⊙ x)`. Inverse transform: `x = D ⊙ ((1 / sqrt(128.0)) * H_128 * y)` (exact orthogonal inverse `H^T H = I`).
   - **Global constant per session** (stored in `.ink`, `.kvc`, `.igfx`, and `TokenRuntimeState`).
4. **Unbiased Rescaled Gaussian Lloyd-Max TurboQuant Constants (`include/inkling/oracle_abi.h`):**
   - `K3` / `V3` (`b = 3`): `C3[4] = {0.2451f, 0.7560f, 1.3440f, 2.1519f}`, decision thresholds `{0.50055f, 1.05000f, 1.74795f}`, rescaling factor **`TQ3_INV_1_MINUS_D = 1.035776f`** (`D_3 = 0.03454`).
   - `K4` (`b = 4`): `C4[8] = {0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6180f, 2.0690f, 2.7326f}`, decision thresholds `{0.25825f, 0.52245f, 0.79960f, 1.09930f, 1.43710f, 1.84350f, 2.40080f}`, rescaling factor **`TQ4_INV_1_MINUS_D = 1.009588f`** (`D_4 = 0.009497`).
   - **Norm Folding & `inv_sqrt_d` Rule (Zero Double-Scaling):**
     - `k_norms[t] = float16_t((‖k'[t]‖_2 / sqrt(128.0f)) * TQ{3|4}_INV_1_MINUS_D)` (reconstructs `k'` at its true scale; attention multiplies by `inv_sqrt_d = 0.0883883476f` ONCE).
     - `v_norms[t] = float16_t((‖v'[t]‖_2 / sqrt(128.0f)) * TQ3_INV_1_MINUS_D)` (applied directly during `V` accumulation; NO `inv_sqrt_d`).

### 1.2 `.ink` v1 File Format (`include/inkling/ink_format.h` — 4 KiB `O_DIRECT` + 128 B Planar `#16`)
All section offsets and sizes are exact multiples of `4,096 B`; all internal weight and scale sub-planes are aligned to `>= 128 B`.

- **Section 0 — `InkFileHeader` (Offset `0x0000`, `4,096 B`):**
  ```cpp
  struct alignas(64) InkFileHeader {
      char     magic[8];              // +0x000: "INKL0001"
      uint16_t version_major;         // +0x008: 1
      uint16_t version_minor;         // +0x00A: 0
      uint32_t header_size;           // +0x00C: 4096
      uint32_t flags;                 // +0x010: bit0=FP16_DENSE_SCL, bit1=SYNTHETIC, bit2=HAS_SHA256
      uint32_t vocab_size;            // +0x014: dynamic from checkpoint
      uint32_t hidden_dim;            // +0x018: 2304
      uint32_t intermediate_size;     // +0x01C: 1152
      uint32_t num_layers;            // +0x020: 24 (or 1 for 1C single-layer fixture)
      uint32_t core_layer_start;      // +0x024: 6
      uint32_t core_layer_end;        // +0x028: 17 (inclusive)
      uint32_t num_q_heads;           // +0x02C: 24
      uint32_t num_kv_heads;          // +0x030: 8
      uint32_t head_dim;              // +0x034: 128
      uint32_t experts_per_layer;     // +0x038: 128
      uint32_t top_k;                 // +0x03C: 8
      uint32_t nvfp4_layer_end;       // +0x040: 19 (L0..19)
      uint32_t mxfp8_layer_start;     // +0x044: 20 (L20..23)
      uint32_t nvfp4_slot_bytes;      // +0x048: 4481024 (0x446000 = 1094 * 4096)
      uint32_t mxfp8_slot_bytes;      // +0x04C: 8212480 (0x7D5000 = 2005 * 4096)
      uint32_t nvfp4_expert_count;    // +0x050: 2560 (or 128 for 1L NVFP4)
      uint32_t mxfp8_expert_count;    // +0x054: 512  (or 0/128 for 1L MXFP8)
      uint32_t dense_tensor_count;    // +0x058: entries in Section 2
      uint32_t pad0;                  // +0x05C: 0
      uint64_t slot_index_offset;     // +0x060: 4096
      uint64_t slot_index_bytes;      // +0x068: 98304 (3072 * 32, 4 KiB-aligned)
      uint64_t dense_manifest_offset; // +0x070: 102400
      uint64_t dense_manifest_bytes;  // +0x078: 4 KiB-aligned (e.g., 32768 = 512 * 64)
      uint64_t pinned_static_offset;  // +0x080: 4 KiB-aligned
      uint64_t pinned_static_bytes;   // +0x088: <= 1,170,378,752 (1.09 GiB)
      uint64_t embed_table_offset;    // +0x090: 4 KiB-aligned
      uint64_t embed_table_bytes;     // +0x098: <= 751,619,276 (0.70 GiB, host RAM)
      uint64_t nvfp4_slab_offset;     // +0x0A0: 4 KiB-aligned
      uint64_t nvfp4_slab_bytes;      // +0x0A8: nvfp4_expert_count * 4481024 (11,471,421,440 full)
      uint64_t mxfp8_slab_offset;     // +0x0B0: 4 KiB-aligned
      uint64_t mxfp8_slab_bytes;      // +0x0B8: mxfp8_expert_count * 8212480 (4,204,789,760 full)
      uint64_t fwht_sign_seed_u64;    // +0x0C0: canonical 128-pt FWHT seed
      uint8_t  model_sha256[32];      // +0x0C8: SHA-256 over Sections 3..6 (pinned+embed+nvfp4+mxfp8)
      uint32_t header_crc32c;         // +0x0E8: CRC32C of bytes [0x000..0x0E8)
      uint8_t  reserved[3860];        // +0x0EC..0xFFF: zero-padded to exact 4,096 B
  };
  static_assert(sizeof(InkFileHeader) == 4096);
  ```
- **Section 1 — `InkExpertSlotEntry[3072]` (Offset `4096`, `32 B × 3072 = 98,304 B`):**
  ```cpp
  struct alignas(32) InkExpertSlotEntry {
      uint64_t file_offset;      // +0x00: 4 KiB-aligned offset in .ink
      uint32_t byte_size;        // +0x08: 4481024 (NVFP4) or 8212480 (MXFP8)
      uint16_t layer_id;         // +0x0C: 0..23
      uint16_t expert_id;        // +0x0E: 0..127
      uint8_t  format;           // +0x10: 0=NVFP4_E2M1_E4M3, 1=MXFP8_E4M3_E8M0
      uint8_t  flags;            // +0x11: bit0=CORE_LAYER, bit1=IMATRIX_PIN_CANDIDATE
      uint16_t imatrix_priority; // +0x12: 0..65535 descending pin priority (<=30-35% static floor)
      uint32_t crc32c;           // +0x14: payload CRC32C
      uint64_t reserved;         // +0x18: 0
  };
  static_assert(sizeof(InkExpertSlotEntry) == 32);
  ```
- **Section 2 — `InkDenseTensorDesc` (`64 B` each, padded to `4 KiB`):**
  ```cpp
  struct alignas(64) InkDenseTensorDesc {
      uint32_t tensor_id;          // +0x00: enum InkDenseTensorId (QKV_NIB/SCL, OPROJ_NIB/SCL, ROUTER_FP16,
                                   //        XPASS_DOWN/UP, DEPTH_MIX, LOOP_GATE, SHORT_CONV, PRE/POST/FINAL_NORM,
                                   //        LM_HEAD_Q8_DATA/SCL, EMBED_FP16, ALIBI_SLOPES)
      uint16_t layer_id;           // +0x04: 0..23 or 0xFFFF (global)
      uint16_t pass_id;            // +0x06: 0..3 or 0xFFFF (shared)
      uint8_t  dtype;              // +0x08: 0=FP32, 1=FP16, 2=NVFP4_NIB, 3=E4M3_U8, 4=FP16_PRESCALED_X16,
                                   //        5=MXFP8_E4M3, 6=E8M0_U8, 7=Q8_0_INT8
      uint8_t  residency;          // +0x09: 0=VRAM_PINNED_STATIC, 1=HOST_RAM_EMBED
      uint16_t pad0;               // +0x0A: 0
      uint32_t dim0, dim1, dim2;   // +0x0C..+0x17
      uint32_t pad1[2];            // +0x18..+0x1F: 0 (zero implicit padding before uint64_t!)
      uint64_t section_rel_offset; // +0x20: 128 B-aligned offset in PINNED_STATIC or EMBED section
      uint64_t byte_size;          // +0x28: 128 B-padded size
      uint32_t crc32c;             // +0x30
      uint32_t pad2;               // +0x34: 0
      uint64_t reserved;           // +0x38: 0
  };
  static_assert(sizeof(InkDenseTensorDesc) == 64);
  ```
- **Section 5 — Planar `InkNvfp4ExpertSlot` (Exact `4,481,024 B` = `0x446000` = `1,094 × 4 KiB`):**
  | Offset (Hex / Dec) | Plane | Shape & Format | Size (B) | Align |
  | :--- | :--- | :--- | ---: | ---: |
  | `0x000000` (`0`) | `gate_nib` | `[1152, 2304/2]` `e2m1` (`72 uvec4`/row) | `1,327,104` | `4096` |
  | `0x144000` (`1,327,104`) | `up_nib` | `[1152, 2304/2]` (contiguous → `gate_up_nib[2304×1152]`) | `1,327,104` | `4096` |
  | `0x288000` (`2,654,208`) | `down_nib` | `[2304, 1152/2]` `e2m1` (`36 uvec4`/row) | `1,327,104` | `4096` |
  | `0x3CC000` (`3,981,312`) | `gate_scl` | `[1152, 2304/16]` planar `1 B e4m3` (`144 B`/row = `72 uint16`) | `165,888` | `4096` |
  | `0x3F4800` (`4,147,200`) | `up_scl` | `[1152, 2304/16]` (contiguous → `gate_up_scl[2304×144]`) | `165,888` | `2048` |
  | `0x41D000` (`4,313,088`) | `down_scl` | `[2304, 1152/16]` planar `1 B e4m3` (`72 B`/row = `36 uint16`) | `165,888` | `4096` |
  | `0x445800` (`4,478,976`) | `meta_tail` | `float tensor_scale[3]` (`gate,up,down`), `uint32_t crc32c`, `pad[2032]` | `2,048` | `2048` |
- **Section 6 — Planar `InkMxfp8ExpertSlot` (Exact `8,212,480 B` = `0x7D5000` = `2,005 × 4 KiB`):**
  | Offset (Hex / Dec) | Plane | Shape & Format | Size (B) | Align |
  | :--- | :--- | :--- | ---: | ---: |
  | `0x000000` (`0`) | `gate_fp8` | `[1152, 2304]` `e4m3fn` (`1 B`/weight) | `2,654,208` | `4096` |
  | `0x288000` (`2,654,208`) | `up_fp8` | `[1152, 2304]` (contiguous → `gate_up_fp8[2304×2304]`) | `2,654,208` | `4096` |
  | `0x510000` (`5,308,416`) | `down_fp8` | `[2304, 1152]` `e4m3fn` | `2,654,208` | `4096` |
  | `0x798000` (`7,962,624`) | `gate_scl` | `[1152, 2304/32]` planar `1 B e8m0` (`72 B`/row) | `82,944` | `4096` |
  | `0x7AC400` (`8,045,568`) | `up_scl` | `[1152, 2304/32]` (contiguous → `gate_up_scl[2304×72]`) | `82,944` | `1024` |
  | `0x7C0800` (`8,128,512`) | `down_scl` | `[2304, 1152/32]` planar `1 B e8m0` (`36 B`/row) | `82,944` | `2048` |
  | `0x7D4C00` (`8,211,456`) | `meta_tail` | `float tensor_scale[3]`, `uint32_t crc32c`, `pad[1008]` | `1,024` | `1024` |

### 1.3 `.kvc` v1 Cartridge A/B Manifest Header (`include/inkling/ink_format.h` — `#46, #47`)
Written at offsets `0` (Header A) and `4096` (Header B) on a `chattr +C` (`FS_NOCOW_FL`) directory; highest valid `generation_seq` wins on `SIGKILL` recovery:
```cpp
struct alignas(64) KvcManifestHeader {
    char     magic[8];                 // +0x000: "KVC00001"
    uint32_t version;                  // +0x008: 1
    uint32_t kv_profile;               // +0x00C: 0=K3/V3 (50 KiB/pg), 1=K4/V3 (58 KiB/pg)
    uint64_t generation_seq;           // +0x010: monotonic A/B toggle seq
    uint8_t  model_sha256[32];         // +0x018: must match InkFileHeader.model_sha256
    uint8_t  adapter_sha256[32];       // +0x038: 0 for base; blocks Q_lora x K_base mismatch (#47)
    uint32_t pass_count;               // +0x058: 2, 3, or 4
    uint32_t seq_len;                  // +0x05C: 0..264192
    uint32_t sliding_ring_write_head;  // +0x060: seq_len % 1028 (matches 1,028-slot rollback-safe local ring #42, #47)
    uint32_t fwht_token_offset;        // +0x064: token offset for FWHT determinism
    uint64_t fwht_sign_seed_u64;       // +0x068: must match InkFileHeader.fwht_sign_seed_u64
    uint32_t chain_a_chunks;           // +0x070: 256-tok chunks (1,200 KiB K3/V3 | 1,392 KiB K4/V3)
    uint32_t chain_b_chunks;           // +0x074: 256-tok chunks (400 KiB K3/V3   | 464 KiB K4/V3)
    uint64_t local_ring_offset;        // +0x078: 4 KiB-aligned (160.625 MiB = 41,120 x 4 KiB 40-visit 1,028-slot ring)
    uint64_t anchor_offset;            // +0x080: 4 KiB-aligned (16 MiB FP16 128-sink/384-recent)
    uint64_t token_ids_offset;         // +0x088: 4 KiB-aligned (1.05 MiB uint32 token IDs)
    uint64_t stream_a_offset;          // +0x090: 4 KiB-aligned (Global Visits 0..5)
    uint64_t stream_b_offset;          // +0x098: 4 KiB-aligned (Global Visits 6..7)
    uint32_t header_crc32c;            // +0x0A0: CRC32C of bytes [0x000..0x0A0)
    uint8_t  reserved[3932];           // +0x0A4..0xFFF: zero-padded to exact 4,096 B
};
static_assert(sizeof(KvcManifestHeader) == 4096);
```

### 1.4 Golden Fixture (`.igfx` v1) & Routing Trace (`.irtr` v1) ABI (`include/inkling/oracle_abi.h`)
- **`.igfx` v1:** `IgfxHeader` (`128 B`, offset `0`, `magic="IGFX0001"`, `version=1`, `flags {bit0=synthetic, bit1=kv_k4v3, bit2=lora_active, bits[4:3]=pass_mode}`, `model_sha256[32]`, `adapter_sha256[32]`, `fwht_sign_seed_u64`, `rng_seed_u64`, `manifest_offset=128`, `num_tensors`, `seq_len`, `decode_steps`, `vocab_size`, `header_crc32c` over `[0..120)`, `reserved`), followed by `IgfxTensorEntry[num_tensors]` (`128 B` each: `name[64]`, `data_offset` 64 B-aligned, `data_bytes`, `dtype {0=FP32, 1=FP16, 2=U32, 3=I32, 4=U8, 5=TQ3_UVEC4, 6=TQ4_UVEC4}`, `ndim`, `shape[4]`, `layer_visit`, `step_idx`, `payload_crc32c`, `reserved[3]`).
- **`.irtr` v1:** `IrtrHeader` (`128 B`, offset `0`, `magic="IRTR0001"`, `version=1`, `flags`, `model_sha256[32]`, `num_tokens` `20k–50k`, `visits_per_token=48`, `top_k=8`, `num_physical_layers=24`, `experts_per_layer=128`, `record_bytes=32`, `records_offset=128`, `token_meta_offset=align64(128 + N*V*32)`, `header_crc32c` over `[0..88)`, `reserved[36]`), followed by `IrtrVisitRecord` (`32 B`: `uint8_t expert_id[8]`, `uint16_t weight_fp16[8]`, `uint8_t physical_layer`, `uint8_t pass_idx`, `uint16_t flags`, `float router_entropy`) and `IrtrTokenMeta` (`16 B`: `uint32_t token_id` `+0x00`, `uint32_t seq_pos` `+0x04`, `uint16_t domain_id` `+0x08`, `uint16_t phase` `+0x0A`, `uint32_t prompt_match_len` `+0x0C`).

### 1.5 `v3` `K3/V3` & `K4/V3` Global KV Page ABI (`include/inkling/kv_page_abi.h`, Synced Across Store/Decode/Prefill/`.kvc`)
Every global page (`P = 64` tokens, `8` KV heads) is addressed via `uint64_t page_base = kv_page_bda[global_visit_idx * 4128u + pg]` (stored in `RUNTIME_SCRATCH_AND_IB`, sized for up to 4-Pass `10` global visits: `10 × 4,128 × 8 B = 330,240 B` = `322.5 KiB`). KV head `h ∈ 0..7` sits at `page_base + uint64_t(h) * HEAD_PAGE_BYTES`. All sub-planes are **128 B aligned**.

- **`K3/V3` (`HEAD_PAGE_BYTES = 6,400 B` → `51,200 B` = `50.0 KiB/page`; `40` pages/`2 MiB` slab → `827` slabs = `1.615 GiB` + `16 MiB` anchor @ `264k`; raw `1.591 GiB`):**
  - `+0` (`3,072 B`): `k_codes` — **token-major** (`2` halves × `96 uvec4`, `idx = half_id*96 + {0,32,64} + t_local`, `t_local ∈ 0..31`). `kb0.xyzw` = `k_mags[0..3]`, `kb1.xyzw` = `k_mags[4..7]`, `kb2.xyzw` = `k_sgns[0..3]`. Group `g ∈ 0..7` (dims `16g..16g+15`): nibble `p ∈ 0..7` in `k_mags[g]` = `(mag(16g+2p) | (mag(16g+2p+1) << 2))`. In `k_sgns[g>>1]`: even-dim sign `16g+2p` at bit `(g&1)*8 + p`, odd-dim sign `16g+2p+1` at bit `16 + (g&1)*8 + p` (exact match to `phase0/shaders/flash_decode_splitk_tq3_v3.comp` `((sw << (s_shift_base - p)) & 0x80008000u)`).
  - `+3,072` (`3,072 B`): `v_codes` — **dim-major** (`2` halves × `96 uvec4`, `idx = half_id*96 + {0,32,64} + lane`, `lane ∈ 0..31` owns pair A `(4l, 4l+1)` and pair B `(4l+2, 4l+3)`). Chunk `c ∈ 0..3` (8 toks `t = c*8 + k`, `k ∈ 0..7`): `vb0[c]` nibble `k` = pair A mag, `vb1[c]` nibble `k` = pair B mag; `vb2.xy` (`vs0[c>>1]`) = pair A signs (`bit (c&1)*8+k` even, `16+(c&1)*8+k` odd); `vb2.zw` (`vs1[c>>1]`) = pair B signs. **Mandatory RMW rule:** `Fused_RoPE_KVStore_TQ` MUST perform **bit-clear-then-insert** `(old & ~mask) | new_bits` (never `|=`) so aborted Prompt-Lookup draft nibbles/signs can never corrupt future tokens sharing the same `uint32` word.
  - `+6,144` (`128 B`): `k_norms` (`float16_t[64]`, `(‖k'‖_2/sqrt(128)) * 1.035776f`).
  - `+6,272` (`128 B`): `v_norms` (`float16_t[64]`, `(‖v'‖_2/sqrt(128)) * 1.035776f`).
- **`K4/V3` (`HEAD_PAGE_BYTES = 7,424 B` → `59,392 B` = `58.0 KiB/page`; `35` pages/`2 MiB` slab → `944` slabs = `1.844 GiB` + `16 MiB` anchor @ `264k`; raw `1.843 GiB`):**
  - `+0` (`4,096 B`): `k_codes` — **token-major** (`2` halves × `128 uvec4`, `idx = half_id*128 + {0,32,64,96} + t_local`). `16 uint32` words (`kb0..kb3`), each packing 8 contiguous signed 4-bit nibbles (`c ∈ 0..7 → +C4[c]`, `c ∈ 8..15 → -C4[c-8]`), nibble `2p` = dim `8w+2p`, nibble `2p+1` = dim `8w+2p+1` (zero sign plane). Decoded via **2-VGPR `ds_bpermute` LUT** (`lut_k4_lo = packHalf2x16(S4[l&15], 0)`, `lut_k4_hi = packHalf2x16(0, S4[l&15])`, `k_pair = u32_to_f16x2(lo | hi)`, `0 B` LDS, `64` VGPRs / `16` waves).
  - `+4,096` (`3,072 B`): `v_codes` — bit-identical to `K3/V3` `v_codes` (same bit-clear-then-insert RMW rule).
  - `+7,168` (`128 B`): `k_norms` (`float16_t[64]`, `(‖k'‖_2/sqrt(128)) * 1.009588f`).
  - `+7,296` (`128 B`): `v_norms` (`float16_t[64]`, `(‖v'‖_2/sqrt(128)) * 1.035776f`).
- **Rollback-Safe FP16 Anchor Guard (`16 MiB` @ 3P = top `8 × 2 MiB` Arena slabs, `2 MiB`/global visit) & Local Ring (`1,028` Physical Slots `#42`):**
  - **Global FP16 Anchor (`512` physical slots/visit, exact `2.000 MiB`/visit):** Slots `0..127` = sink tokens `0..127`; slots `128..511` = `384`-slot ring `128 + ((pos - 128) % 384)`. To make `M_max = 4` Prompt-Lookup rollback `O(1)` and 100% corruption-free (`0 B` extra VRAM), the active FP16 recent window is strictly **`380` tokens** (`tq_end_tok = (seq_len > 508u) ? (seq_len - 380u) : 128u`): up to 4 aborted draft writes at `pos_base..pos_base+3` can ONLY overwrite slots belonging to tokens `<= pos_base - 381`, which are already permanently committed in TQ pages!
  - `Fused_RoPE_KVStore_TQ` writes BOTH the anchor slot AND the TQ page (`pg = pos >> 6`), so ring eviction requires `0` copies. `FlashDecode_SplitK` scans strictly `[128, tq_end_tok)`; `SplitK_LSE_Reduce_InvFWHT` deterministically merges the `<= 508` active anchor tokens (`0..127` + `[tq_end_tok, pos_base + m]`, causally masked `k_pos <= pos_base + m`) right after `s = 0..S-1`.
  - **Local 40-Visit FP16 Rings (`1,028` physical slots = `1,024 + 4` rollback guard):** `slot = pos % 1028`, total `40 × 1,028 × 8 × 128 × 2 × 2 B = 168,427,520 B` = **`160.625 MiB < 0.16 GiB (163.84 MiB)`**. `local_attn_decode` scans strictly `[max(0, q_pos - 1023), q_pos]` (causally masked `k_pos <= pos_base + m`), so up to 4 aborted drafts never overwrite any live token in the `1,024`-token window.

### 1.6 `2 MiB` `M_REBAR` Sync & Partial Mailbox ABI (`include/inkling/rebar_abi.h`, `MemType[10]`/`[8]` `#58, #59`)
Allocated strictly in `VK_AMD_device_coherent_memory` (`HOST_VISIBLE | HOST_COHERENT | DEVICE_COHERENT_BIT_AMD | DEVICE_UNCACHED_BIT_AMD`, prefer `+ HOST_CACHED_BIT` `MemType[10]` `0xce`, fallback `MemType[8]` `0xc6`, fallback `MemType[9]` `0xc7`). Exact `2,097,152 B` (`0x200000`), all `uint64_t` `8 B`-aligned, GLSL `std430` uses 32/64-bit scalars only:

```cpp
struct alignas(64) RebarControl {
    // CL0 (+0x000..+0x03F): GPU -> CPU Doorbell
    uint32_t gpu_req_seq;             // +0x000: release-store by GPU when miss_count > 0
    uint32_t visit_id;                // +0x004: 0..47 (or 0..63)
    uint32_t layer_id;                // +0x008: 0..23
    uint32_t active_m;                // +0x00C: 1..4 (post Prompt-Lookup micro-gate #42)
    uint32_t miss_count;              // +0x010: 0..32 cold (token, expert) misses
    uint32_t skipped_disk_count;      // +0x014: cumulative ResSkip dropped LOC_DISK_ONLY (#32)
    uint32_t rollback_triggered;      // +0x018: 1 if micro-gate truncated active_m (#42)
    uint32_t total_routes;            // +0x01C: cumulative Top-K routes evaluated (#32)
    uint64_t gpu_req_timestamp_ticks; // +0x020: clockRealtimeEXT() 100 MHz (10 ns/tick) (#58)
    uint32_t disk_miss_count;         // +0x028: cumulative LOC_DISK_ONLY misses (#32)
    uint32_t flags;                   // +0x02C: bit0=IS_MXFP8, bit1=PREFILL, bit2=RESSKIP, bit3=DUMP_EXPERTS
    uint32_t pad_cl0[4];              // +0x030..+0x03F
    // CL1 (+0x040..+0x07F): CPU -> GPU Doorbell
    uint32_t cpu_done_flag;           // +0x040: set to gpu_req_seq after partials + _mm_sfence()
    uint32_t cpu_status;              // +0x044: 0=OK, 1=PARTIAL_SKIPPED, 2=ERR_IO, 3=ABORT
    uint32_t cpu_computed_count;      // +0x048
    uint32_t cpu_nvme_reads;          // +0x04C
    uint64_t cpu_compute_ns;          // +0x050
    uint64_t cpu_io_ns;               // +0x058
    uint32_t pad_cl1[8];              // +0x060..+0x07F
    // CL2 (+0x080..+0x0BF): Watchdog Config & Telemetry
    uint64_t watchdog_timeout_ticks;  // +0x080: 10,000,000 WL (100 ms) / 20,000,000 HL (200 ms)
    uint32_t poll_backoff_ticks;      // +0x088: 100 (1.0 us @ 100 MHz; single-lane lane==0 ONLY)
    uint32_t gpu_watchdog_tripped;    // +0x08C: 0=OK, 1=TIMEOUT
    uint64_t gpu_wait_elapsed_ticks;  // +0x090
    uint32_t gpu_wait_polls;          // +0x098
    uint32_t gpu_watchdog_visit_id;   // +0x09C
    uint32_t pad_cl2[8];              // +0x0A0..+0x0BF
    // CL3 (+0x0C0..+0x0FF): Token Sync
    uint32_t token_seq;               // +0x0C0
    uint32_t initial_m;               // +0x0C4: 1..4 requested M before micro-gate
    uint32_t pad_cl3[14];             // +0x0C8..+0x0FF
};
static_assert(sizeof(RebarControl) == 256);

struct alignas(16) RebarMissDesc {
    uint32_t packed_meta;             // +0x00: [15:0]=global_expert_id(0..3071), [23:16]=token_idx(0..3), [31:24]=rank_idx(0..7)
    float    router_weight;           // +0x04: FP32 post-softmax weight
    uint32_t ert_tier;                // +0x08: 1=LOC_RAM_PINNED, 2=LOC_DISK_ONLY
    uint32_t ram_slot_or_invalid;     // +0x0C: ram_slot_idx if tier==1, else 0xFFFFFFFF
};
static_assert(sizeof(RebarMissDesc) == 16);

struct alignas(64) RebarVisitLog {
    uint32_t selected_experts_packed[4]; // +0x00: 8 x uint16 global_expert_id (2 per u32)
    uint32_t selected_weights_packed[4]; // +0x10: 8 x fp16 router weights (2 per u32)
    uint32_t miss_count;                 // +0x20
    uint32_t disk_miss_count;            // +0x24
    uint32_t skipped_disk_count;         // +0x28
    uint32_t active_m;                   // +0x2C
    uint64_t gpu_wait_ticks;             // +0x30
    uint32_t visit_id;                   // +0x38
    uint32_t pad;                        // +0x3C
};
static_assert(sizeof(RebarVisitLog) == 64);

struct alignas(64) HostTokenInput {
    uint32_t seq_len;                 // +0x00: total tokens including current batch
    uint32_t pos_base;                // +0x04: starting position of current token(s)
    uint32_t initial_m;               // +0x08: 1..4 requested M
    uint32_t token_seq;               // +0x0C: monotonic token sequence
    uint64_t fwht_sign_seed_u64;      // +0x10: session FWHT seed
    uint32_t pass_count;              // +0x18: 2, 3, or 4
    uint32_t kv_fmt;                  // +0x1C: 0=K3/V3, 1=K4/V3
    uint32_t resskip_enabled;         // +0x20: 0 or 1
    float    resskip_thresh;          // +0x24: 0.04 (Coding WL) or 0.07 (Prose WL)
    uint32_t vocab_size;              // +0x28
    uint32_t debug_flags;             // +0x2C: bit0=DUMP_EXPERTS
    uint32_t pad[4];                  // +0x30..+0x3F
};
static_assert(sizeof(HostTokenInput) == 64);

struct alignas(128) RebarMailbox {
    RebarControl   ctrl;                         // +0x000000 (256 B)
    RebarMissDesc  misses[32];                   // +0x000100 (512 B)
    float          gpu_to_cpu_x[4][2304];        // +0x000300 (36,864 B; FP16-rounded x_norm as FP32 for GPU/CPU parity)
    uint8_t        pad_x[256];                   // +0x009300 (256 B -> 0x9400 align)
    float          cpu_summed_partial[4][2304];  // +0x009400 (36,864 B = 9,216 B/tok FP32 #25)
    float          cpu_expert_partials[32][2304];// +0x012400 (294,912 B; populated when flags.DUMP_EXPERTS=1)
    RebarVisitLog  visit_log[64];                // +0x05A400 (4,096 B)
    HostTokenInput host_in;                      // +0x05B400 (64 B: Core 0 writes pre-submit; read by decode_indirect_setup)
    uint16_t       host_embed_in[4][2304];       // +0x05B440 (18,432 B FP16: Core 0 writes pre-submit; read by embed_init)
    uint8_t        reserved[1704896];            // +0x05FC40..+0x1FFFFF
};
static_assert(sizeof(RebarMailbox) == 2097152);
```
> **Monotonic Doorbell Invariant (Zero-Deadlock / Zero-ABA):** `ctrl.gpu_req_seq` and `ctrl.cpu_done_flag` are **strictly monotonic `uint32_t` across the entire session** (initialized to `0` at engine startup, **NEVER reset per token by GPU**). Cumulative `#32` counters (`skipped_disk_count`, `disk_miss_count`, `total_routes`) are reset strictly by Core 0 at its 16-token domain-shift window boundary. `decode_indirect_setup.comp` resets ONLY `ctrl.rollback_triggered = 0u`, `ctrl.gpu_watchdog_tripped = 0u`, and `ctrl.miss_count = 0u`.

### 1.7 `24 KB` ERT, `TokenRuntimeState`, `RoutingPlan` & `IndirectDispatchBlock` (`include/inkling/ert_abi.h`, `routing_abi.h`)
1. **`ErtTable` (`24,576 B`, `include/inkling/ert_abi.h` — CPU L1d & GPU L2 Mirror `#21, #30, #31`):**
   - `struct alignas(8) ErtEntry { uint32_t word0; uint32_t word1; };` (`3,072 × 8 B = 24,576 B`).
   - `word0`: `[1:0] tier` (`0=LOC_VRAM_SLOT, 1=LOC_RAM_PINNED, 2=LOC_DISK_ONLY, 3=LOC_PROMOTING`), `[3:2] lock_state` (`0=EVICTABLE, 1=PINNED_STATIC, 2=LOCKED_IN_PASS, 3=QUARANTINE`), `[4] is_mxfp8` (never VRAM `#30`), `[5] is_core_layer`, `[7:6] reserved=0`, `[19:8] vram_slot_idx` (`0..2047`, `0xFFF` invalid), `[31:20] ram_slot_idx` (`0..3071`, `0xFFF` invalid).
   - `word1` (CPU-maintained at submit boundaries): `[15:0] tinylfu_heat`, `[23:16] hit_streak`, `[31:24] last_epoch`.
2. **`TokenRuntimeState` (`128 B` in `RUNTIME_SCRATCH_AND_IB`, `include/inkling/routing_abi.h`):**
   Populated once per token by `decode_indirect_setup.comp` from `m_rebar.host_in` (eliminating per-token CB re-recording!). Every pre-recorded shader reads dynamic per-token state via 1 wave-uniform `s_load_b128`:
   ```cpp
   struct alignas(128) TokenRuntimeState {
       uint32_t seq_len;                 // +0x00: total tokens (truncated to pos_base + active_m on abort)
       uint32_t pos_base;                // +0x04: starting position of current token(s)
       uint32_t initial_m;               // +0x08: 1..4 requested M
       uint32_t active_m;                // +0x0C: 1..4 live M (mutated on GPU by Prompt-Lookup micro-gate)
       uint32_t num_splits;              // +0x10: S = clamp(ceil(seq_len/64)/4, 1, 128)
       uint32_t tq_end_tok;              // +0x14: (seq_len > 508) ? (seq_len - 380) : 128 (rollback-safe!)
       uint32_t sliding_ring_write_head; // +0x18: pos_base % 1028u (rollback-safe 1,028-slot local ring!)
       uint32_t token_seq;               // +0x1C: monotonic token sequence
       uint64_t fwht_sign_seed_u64;      // +0x20: session FWHT seed
       uint32_t pass_count;              // +0x28: 2, 3, or 4
       uint32_t kv_fmt;                  // +0x2C: 0=K3/V3, 1=K4/V3
       uint32_t resskip_enabled;         // +0x30: 0 or 1
       float    resskip_thresh;          // +0x34: 0.04 (Coding WL) or 0.07 (Prose WL)
       uint32_t vocab_size;              // +0x38
       uint32_t debug_flags;             // +0x3C: bit0=DUMP_EXPERTS
       uint32_t reserved[16];            // +0x40..+0x7F
   };
   static_assert(sizeof(TokenRuntimeState) == 128);
   ```
3. **`RoutingPlan` (`1,088 B` in `RUNTIME_SCRATCH_AND_IB`, `include/inkling/routing_abi.h`):**
   Prevents `M = 2..4` `u_slot` collisions in `down_partials[4][8][2304]` (`288 KiB` L2) and eliminates spurious ReBAR polls on 100% VRAM hits:
   ```cpp
   struct alignas(32) RoutingExpertSlot {
       uint32_t vram_slot_idx;    // +0x00: 0..2047
       uint32_t tok_mask;         // +0x04: bits [3:0] active tokens m=0..3
       uint32_t out_slots_packed; // +0x08: byte m = 0..7 dense VRAM partial slot (ascending rank order!)
       uint32_t global_expert_id; // +0x0C: 0..3071
       float    weight[4];        // +0x10..+0x1F: FP32 router weight for token m=0..3
   };
   static_assert(sizeof(RoutingExpertSlot) == 32);

   struct alignas(64) RoutingPlan {
       uint32_t active_m;         // +0x00: 1..4
       uint32_t num_vram_unique;  // +0x04: 0..32
       uint32_t visit_id;         // +0x08: 0..47 (or 0..63)
       uint32_t has_cpu_misses;   // +0x0C: 0 or 1 (gates ReBAR poll in next visit's PreAttn)
       uint32_t vram_count[4];    // +0x10..+0x1F: 0..8 VRAM partials per token m=0..3
       uint32_t rollback_delta;   // +0x20: initial_m - active_m
       uint32_t expected_req_seq; // +0x24: exact cpu_done_flag target when has_cpu_misses==1
       uint32_t pad[6];           // +0x28..+0x3F
       RoutingExpertSlot slots[32]; // +0x40..+0x43F (1,024 B)
   };
   static_assert(sizeof(RoutingPlan) == 1088);
   ```
4. **`IndirectDispatchBlock` (`160 B` in `RUNTIME_SCRATCH_AND_IB`, `16 B`-aligned `VkDispatchIndirectCommand` slots):**
   - `+0x00`: `splitk_global (S, 8, active_m)` | `+0x10`: `moe_gate_up (72, num_vram_unique, 1)` | `+0x20`: `moe_down (144, num_vram_unique, 1)` | `+0x30`: `splitk_reduce (24, active_m, 1)` | `+0x40`: `local_attn (8, active_m, 1)` | `+0x50`: `rope_kvstore (40, 1, 1)` *(single WG/head sequential `m` loop — zero `v_codes` race!)* | `+0x60`: `lora_qkv (24, active_m, 1)` | `+0x70`: `lora_o (8, active_m, 1)` | `+0x80`: `embed_init (72, active_m, 1)` | `+0x90`: `lm_head (ceil(V/4), active_m, 1)`.

---

## 2. Milestone 1A — Golden Oracle & `.ink` Packer

### 2.1 File List & Strict Ownership
- **`@judge-verifier`:**
  - `CMakeLists.txt`, `cmake/InklingOptions.cmake`, `cmake/InklingShaders.cmake`
  - `include/inkling/ink_format.h`, `include/inkling/oracle_abi.h`
- **`@algo-hacker` (`tools/oracle/`):**
  - `tools/oracle/m0_ref_math.py`: Exact FP64/FP32 reference primitives (NVFP4 `e2m1`+`e4m3fn`, MXFP8 `e4m3fn`+`e8m0` w/ subnormals `0x01..0x07` & `0x81..0x87` `#28`, SplitMix64 128-pt FWHT, `K3/V3` & `K4/V3` Lloyd-Max + `1/(1-D_b)` norm fold + exact `v3` pair-packed `k_codes`/`v_codes`, full Inkling layer ops, `vram_affinity_beta == 0.0` `#45`, Q8 LM head).
  - `tools/oracle/m0_golden_gen.py`: Emits `.igfx` v1 golden dumps (`--mode single-layer`, `--mode full-48visit`) from seeded stress synthetic weights (`e4m3 >= 4.0` `#18`, `0x0200`, MXFP8 subnormals `#28`, `q_pos = 264,191` `#6`) or real checkpoint shards.
  - `tools/oracle/fixture_packer_iface.py`: Emits raw weight shards + `manifest.json` (`model_sha256`, `fwht_sign_seed_u64`, planar NVFP4/MXFP8/dense/embed layout; `--tiny-1layer`, `--full-24layer`).
  - `tools/oracle/trace_extractor.py`: Extracts `20,000–50,000` token × `48` visits × Top-8 `.irtr` v1 routing traces (real weights or Zipfian + domain-shift generator).
  - `tools/oracle/README.md`: Canonical CLI flags and seeds.
- **`@systems-io-eng` (`tools/ink_packer/`):**
  - `tools/ink_packer/ink_packer_main.cpp`: CLI (`--manifest <json>`, `--synthetic-1l`, `--synthetic-24l`, `--imatrix`, `--output`, `--verify`, `--threads 5`).
  - `tools/ink_packer/quant_packer.h`, `tools/ink_packer/quant_packer.cpp`: Planar 128 B-aligned NVFP4 (`4,481,024 B`), MXFP8 (`8,212,480 B`), `PINNED_STATIC` (`<= 1.09 GiB`), host-RAM FP16 embed (`<= 0.70 GiB`).
  - `tools/ink_packer/checksum.h`, `tools/ink_packer/checksum.cpp`: SHA-256 + SSE4.2 hardware CRC32C (`_mm_crc32_u64`).
  - `tools/ink_packer/ink_inspector.cpp`: Standalone `ink_inspect <file.ink>` structural, alignment, CRC32C & SHA-256 validator.
- **`@kernel-architect`:** Zero file writes in 1A (spec contract frozen in §1.1 & §1.5).

### 2.2 ABI Contracts
Frozen in §1.1 (exact quant/FWHT/Lloyd-Max math), §1.2 (`.ink` v1), and §1.4 (`.igfx` v1 & `.irtr` v1).

### 2.3 Milestone 1A Exit Gates (All Must Pass Before 1B)
1. **Compile Gate:** `ink_packer` and `ink_inspect` build with `0` warnings under C++20 `-Wall -Wextra -Werror -O3 -march=znver3 -msse4.2`.
2. **Oracle Math Gate:**
   - `0` `NaN`/`INF` across all `4,096` `(e2m1, e4m3)` and `65,536` `(e4m3fn, e8m0)` pairs.
   - 128-pt FWHT: `max_abs_diff(H^T H, I) < 1e-6`, `0`-bit drift for fixed `fwht_sign_seed_u64`.
   - `K3/V3` (`1.035776`) & `K4/V3` (`1.009588`) unbiased inner-product mean bias `< 1e-3` over `10,000` Gaussian draws.
   - `.igfx` & `.irtr` CRC32C 100% valid; `.irtr` `20k–50k × 48 × Top-8` has `sum(weight_fp16) ∈ [0.995, 1.005]`.
3. **`.ink` Packing & `O_DIRECT` Hardware Gate:**
   - Pack 1-layer and 24-layer fixtures from `fixture_packer_iface.py` manifest; `ink_inspect` confirms valid header CRC32C, full SHA-256, all section offsets `% 4096 == 0`, NVFP4 slot `== 4,481,024 B`, MXFP8 slot `== 8,212,480 B`, internal planes `% 128 == 0`, `PINNED_STATIC <= 1.09 GiB`, `embed <= 0.70 GiB`.
   - `pread(O_DIRECT)` readback on Btrfs passes with `0` `EINVAL` and bit-exact slot CRC32C.

---

## 3. Milestone 1B — Core Vulkan/`io_uring`/ReBAR Runtime & Allocators

### 3.1 File List & Strict Ownership
- **`@judge-verifier`:**
  - `include/inkling/error.h`, `include/inkling/rebar_abi.h`, `include/inkling/ert_abi.h`, `include/inkling/kv_page_abi.h`, `include/inkling/isa_audit_abi.h`, `include/inkling/routing_abi.h` *(placed in 1B so `inkling_types.glslh` mirrors all ABI structs with zero forward-milestone dependency)*
- **`@systems-io-eng` (`src/runtime/`, `src/io/`, `src/cpu/`):**
  - `src/runtime/preflight.h/.cpp`: Btrfs `FS_NOCOW_FL` check (warn `.ink`, hard-fail writable `.kvc` COW), `RLIMIT_MEMLOCK >= max(12 GiB, pool)` (`#52`), `/proc/meminfo` `HugePages_Free` check + fallback, `sysfs` `mem_info_{vram,gtt}_{total,used}` probe (`0x1002:0x7480`) + Wayland/Headless detect.
  - `src/runtime/vk_context.h/.cpp`: Vulkan 1.4 init (all 9 required extensions/features + `shaderDenormPreserveFloat16 == VK_TRUE`), programmatic memory-type resolver (`VRAM_LOCAL`, `MemType[5]` `GTT_STAGING` forbidding `AMD_UC`, `MemType[10]→[8]→[9]` `M_REBAR_COHERENT`), and **mandatory `<5 ms` startup self-test hook**.
  - `src/runtime/vram_arena.h/.cpp`: Single-allocation Bidirectional 2 MiB Unified BDA VRAM Arena (top-down 2 MiB KV slabs w/ independent Chain A `0..5` & Chain B `6..7` `#41`; bottom-up `4,481,024 B` NVFP4 slots + `16`-slot `promo_staging` / `24`-slot prefill workspace alias / optional `4`-slot Attn LoRA reservation).
  - `src/runtime/staging_ring.h/.cpp`: `128 MiB` double-buffered `MemType[5]` `GTT_STAGING` + 3-stage `8 MiB` pipelined bounce→GTT→VRAM engine (`#46`).
  - `src/runtime/rebar_mailbox.h/.cpp`: `2 MiB` `M_REBAR` allocator (`MemType[10]`/`[8]`), persistent map, acquire/release helpers.
  - `src/io/ink_reader.h/.cpp`: `O_RDONLY | O_DIRECT` `.ink` v1 loader (`PINNED_STATIC` via `64 MiB` bounce → `128 MiB` GTT → VRAM; `embed_table` into host RAM).
  - `src/io/uring_pool.h/.cpp`: `1 GiB`-sliced `MAP_HUGETLB` (fallback `posix_memalign(2 MiB) + MADV_HUGEPAGE + mlock`) + `io_uring` (`SINGLE_ISSUER | DEFER_TASKRUN`, `SQPOLL=off`, `IORING_OP_READ_FIXED`, `6–11 × 1 GiB` iovecs `#27`), Slice 0 `[0..64 MiB)` bounce + `[64..98.19 MiB)` quarantine ring + zero-cross-slice NVFP4 (`239`/slice) / MXFP8 (`130`/slice) slot allocators.
  - `src/cpu/worker_pool.h/.cpp`: 5-core no-SMT pinned worker pool (Cores 1–5; Core 0 coordinator `#29`), lock-free epoch spin + idle futex park.
  - `src/cpu/avx2_nvfp4.h/.cpp`: Zen 3 AVX2 `vpshufb` `1 B e4m3` NVFP4 SwiGLU (`M = 1..4`, `M_break = 4` locked `#53`).
  - `src/cpu/avx2_mxfp8.h/.cpp`: Zen 3 AVX2 pure-vector branchless `e4m3`+`e8m0` MXFP8 SwiGLU (`M = 1..4`, zero LUTs, zero FP32 denormal traps `#28`).
  - `src/cpu/fwht_tq.h/.cpp`: C++ reference 128-pt SplitMix64 FWHT + `K3/V3` & `K4/V3` page encoder/decoder (bit-exact to `m0_ref_math.py`, tested by `test_fwht_tq_cpu_parity.cpp`).
  - `src/runtime/selftest_1b_main.cpp`: Standalone 1B hardware self-test binary.
- **`@kernel-architect` (`shaders/`, `src/gpu/pipelines/`):**
  - `shaders/common/inkling_types.glslh`: GLSL `std430` BDA mirrors byte-identical to `rebar_abi.h`, `ert_abi.h`, `routing_abi.h`, `kv_page_abi.h`, plus `clockRealtimeEXT()` (`#58`) polling helper.
  - `shaders/common/nvfp4_unpack.glslh`: Production overflow-free NVFP4 (`e2m1 * 1024.0` + `1 B e4m3 * 4096.0`) and MXFP8 (`e4m3 * 8.0` + FP32 `e8m0`) unpack helpers (shared directly by `e2m1_numeric_selftest.comp` in 1B and production GEMV kernels in 1C).
  - `shaders/selftest/coopmat_lanemap_selftest.comp`: Mandatory `<5 ms` startup ACO Wave32 `coopmat<float, 16, 16, Accumulator>` lane-map self-test.
  - `shaders/selftest/e2m1_numeric_selftest.comp`: Startup exhaustive `16×256` `(e2m1, e4m3)` + `256` MXFP8 `e4m3 * 8.0` live `DenormPreserve 16` numeric self-test exercising production `nvfp4_unpack.glslh`.
  - `src/gpu/pipelines/pipeline_compiler.h/.cpp`: SPIR-V loader, forced-Wave32 creator (`requiredSubgroupSize = 32` + `REQUIRE_FULL_SUBGROUPS_BIT` + `CAPTURE_STATISTICS_BIT_KHR | CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR`), and live `VK_KHR_pipeline_executable_properties` ACO ISA auditor.
  - `src/gpu/pipelines/startup_selftest.h/.cpp`: Executes both startup self-tests inside `VkContext::init()` and hard-aborts on any failure.
- **`@algo-hacker` (`tests/parity/`):**
  - `tests/parity/parity_common.hpp`: `.igfx`/`.irtr` readers, CRC32C, `max_abs_diff`, `cosine_sim`, `kl_divergence`, `ulp_diff`, `NaN`/`INF` check, JSON reporter.
  - `tests/parity/test_quant_avx2_parity.cpp`: Exhaustive NVFP4 (`16×256`), exhaustive MXFP8 (`256×256` incl. subnormals `0x01..0x07` & `0x81..0x87` + timing trap ratio), and 5-core AVX2 SwiGLU GEMV (`M ∈ 1..4`).
  - `tests/parity/test_ink_roundtrip.cpp`: `.ink` v1 bit-exact round-trip vs. `fixture_packer_iface.py` source shards.
  - `tests/parity/test_fwht_tq_cpu_parity.cpp`: C++ 128-pt FWHT & `K3/V3`/`K4/V3` encoder (`src/cpu/fwht_tq.h`) bit-for-bit vs. `m0_ref_math.py`.

### 3.2 Mandatory `<5 ms` Startup ACO CoopMat Lane-Map & Numeric Self-Test Contract
Executed unconditionally inside `VkContext::init()` BEFORE any production pipeline is compiled or model loaded:
1. **`coopmat_lanemap_selftest.comp`** (`WG=(32,1,1)`, `grid=(1,1,1)`, Set 0: `b0=A1[256]`, `b1=B1[256]`, `b2=A2[256]`, `b3=B2[256]` FP16, `b4=CoopmatSelftestOut` `4,100 B` in `MemType[5]` GTT):
   - **Test 1 (Bijective Position Map):** `A1[r, c] = float16_t(r * 16 + c + 1)` (`256` distinct non-zero integers `1..256`) × `B1 = I_16`.
   - **Test 2 (Dense Non-Identity Anti-Folding):** `A2[r, k] = float16_t(((r + 1) * (k + 3)) % 7 - 3)` × `B2[k, c] = float16_t(((k + 2) * (c + 5)) % 5 - 2)` (exact integer sums in `[-96..+96]`).
   - For every `i ∈ 0..7`, lane `l ∈ 0..31` computes `r = 2*i + (l >> 4)`, `c = l & 15`, writes `out_inreg[r*16 + c] = acc[i]`, AND executes `coopMatStore(acc, out_store, 0, 16, gl_CooperativeMatrixLayoutRowMajor)`.
   - Host checks all `256` positions of BOTH Test 1 & Test 2: `out_inreg[k] == out_store[k] == expected[k]` (`max_abs_diff == 0.0f`, `0` NaN/INF, `mismatch_count == 0`). On ANY mismatch, logs `(test, lane, i, r, c, expected, got)` and returns **`InkError::COOPMAT_LANEMAP_MISMATCH`** (hard abort; engine init fails).
2. **`e2m1_numeric_selftest.comp`** (`WG=(32,1,1)`, `grid=(128,1,1)`, `PC = 8 B` BDA `out_addr`): Exhaustively checks all `4,096` `(e2m1, e4m3)` pairs via production `nvfp4_unpack.glslh` (`e2m1 * 1024.0` + `e4m3 * 4096.0`) AND all `256` MXFP8 `e4m3 * 8.0` values (`0x01..0x07`, `0x81..0x87`, `0x7F`/`0xFF` NaN mask) under live `DenormPreserve 16` (`0` NaN/INF, `0` FTZ loss on `0x0200` and all `e4m3` subnormals). Hard-aborts with **`InkError::E2M1_SELFTEST_FAILED`** on any error.
3. **Total Wall-Clock Cap:** Both self-tests + fence wait + host verify MUST complete in **`<= 5.0 ms`**.

### 3.3 Milestone 1B Exit Gates (All Must Pass Before 1C)
1. **Compile & Assembly Gate:** `0` C++ warnings (`-Werror`); `objdump` on `avx2_nvfp4.o`/`avx2_mxfp8.o` confirms `vpshufb`, `vfmadd231ps`, `0` inner-loop stack spills, `0` `-ffast-math`/`DAZ`. Both 1B `.comp` shaders pass `glslangValidator --target-env vulkan1.3` and `spirv-val`.
2. **Live ACO ISA Gate (`VK_KHR_pipeline_executable_properties`):**
   - `coopmat_lanemap_selftest`: `VGPRs <= 64`, `SGPRs <= 64`, `Spills == 0`, `Scratch == 0 B`, `LDS == 0 B`, `Waves/SIMD >= 16`, `v_wmma_f32_16x16x16_f16 >= 2`, `v_readfirstlane == 0`, `HW_REG_SHADER_CYCLES == 0`.
   - `e2m1_numeric_selftest`: `VGPRs <= 32`, `SGPRs <= 48`, `Spills == 0`, `Scratch == 0 B`, `LDS == 0 B`, `Waves/SIMD >= 16`, `v_pk_mul_f16 >= 1`, `v_readfirstlane == 0`.
3. **Runtime & Hardware Gates (`selftest_1b`):**
   - Pre-flight detects live `7.984 GiB` VRAM / `7.775 GiB` GTT, verifies `RLIMIT_MEMLOCK` & `HugePages_Free`, and negative-tests Btrfs COW rejection on `.kvc`.
   - Startup self-test passes in **`<= 5.0 ms`** (`256/256` exact on Tests 1 & 2, `0` `e2m1`/`e4m3` errors); negative fault-injection test confirms hard abort.
   - Single BDA Arena (`<= 4.384 GiB` WL / `<= 6.234 GiB` HL) grows `8k → 264k` KV and releases Chain B (`6..7`), reclaiming `+95` NVFP4 slots in `< 200 µs` with `0` dynamic `vkAllocateMemory`; `GTT_STAGING` asserts `MemType[5]` (`HOST_CACHED && !AMD_UC`), total Vulkan GTT `<= 2%` of `7.775 GiB`.
   - `M_REBAR` (`MemType[10]`/`[8]`) achieves `< 2 µs` GPU wakeup (`<= 25 µs` incl. fence), `0` stale-L2 hangs over `1,000` trials, and trips `gpu_watchdog_tripped == 1` on a synthetic `5 ms` stall.
   - `io_uring` (`6–10 × 1 GiB` `IORING_OP_READ_FIXED`, `SQPOLL=off`) over `200` random reads keeps `/proc/meminfo` `Cached` Δ `< 16 MiB`, `SwapFree` Δ `== 0 KiB`, `major-faults == 0`, `0` `-EFAULT`; pipelined `8 MiB` bounce→GTT→VRAM `>= 2.0 GB/s`; pure H2D `>= 13.0 GB/s`.
   - 5-core pinned AVX2 (Cores 1–5 verified via `sched_getaffinity`): cold NVFP4 `M = 1..4 <= 300 µs/expert` (`< 350.3 µs` PCIe); cold MXFP8 w/ `0x01..0x07` subnormals `M = 1..4 <= 400 µs/expert` (`< 612.9 µs` PCIe).
4. **Numerical Parity Gates (`tests/parity/` 1B):**
   - Exhaustive NVFP4 (`16×256`): `0` NaN/INF, `0` FTZ loss on `0x0200`, `max_abs_diff == 0.0` (FP32) / `<= max(1e-4, 2e-3*|exp|)` (split FP16).
   - Exhaustive MXFP8 (`256×256` incl. `0x01..0x07` & `0x81..0x87`): `0` NaN/INF, `max_abs_diff == 0.0` vs. FP32 ref, `subnormal_time / normal_time <= 1.05` (`0` Zen 3 denormal traps `#28`).
   - 5-core AVX2 SwiGLU GEMV (`M ∈ 1..4`): `max_abs_diff <= 1e-4`, `cosine_sim >= 0.999999`, `0` NaN/INF.
   - `.ink` v1 round-trip: `0` byte diffs vs. manifest, exact SHA-256; C++ FWHT + `K3/V3`/`K4/V3` encoder: **`0`-bit diff** vs. `m0_ref_math.py`.

---

## 4. Milestone 1C — Single-Layer End-to-End Parity Slice

### 4.1 File List & Strict Ownership
- **`@judge-verifier`:**
  - `include/inkling/push_constants_1c.h` *(all 1C shader `PushConstants` structs with `static_assert(sizeof(PC) <= 128)`, keeping `routing_abi.h` cleanly in 1B)*
- **`@systems-io-eng` (`src/runtime/`):**
  - `src/runtime/ert_table.h/.cpp`: `24 KB` CPU L1d + GPU-mirrored ERT (`3,072 × 8 B`), Two-Mode Core Locking, Value-Density scoring, 2-hit TinyLFU hysteresis, submit-boundary `commit_ert_to_gpu()`.
  - `src/runtime/layer_executor.h/.cpp`: Records & executes 1 full Inkling virtual visit (local/global, NVFP4/MXFP8, optional `r <= 16` Attn LoRA) with non-blocking Core-0 ReBAR cold-expert server loop + intermediate tensor dump hooks for 1C parity.
- **`@kernel-architect` (`shaders/`, `src/gpu/pipelines/`):**
  - `shaders/common/fwht128.glslh` *(note: `nvfp4_unpack.glslh` already landed in 1B)*
  - `shaders/decode/`: `fused_looped_core_preattn.comp`, `lora_down_a.comp`, `fused_qkv_lora16.comp`, `fused_rope_kvstore_tq.comp`, `local_attn_decode.comp`, `flash_decode_splitk_tq3.comp`, `flash_decode_splitk_k4v3.comp`, `splitk_lse_reduce_invfwht.comp`, `fused_postattn_router_ert.comp`, `moe_nvfp4_gate_up_swiglu.comp`, `moe_nvfp4_down_proj.comp`
  - `shaders/prefill/prefill_fa2_bc32.comp`
  - `src/gpu/pipelines/single_layer_pipelines.h/.cpp`: Compiles, live-ISA-audits, and provides push-constant builders for all 1C pipelines.
- **`@algo-hacker` (`tests/parity/`):**
  - `tests/parity/test_single_layer_parity.cpp`: End-to-end stage-by-stage comparison of 1 full Inkling layer (local NVFP4, global `K3/V3` & `K4/V3`, looped-core pass `0/1/2`, outer MXFP8 `L20–23`, forced VRAM/RAM/Disk splits) against `.igfx`.
  - `tests/parity/test_layer_edge_cases.cpp`: Targeted regressions for `q_pos = 264,191` `int32`/`FP32` bias (`#6`), Prompt-Lookup `LOC_DISK_ONLY` abort + `0..L-1` KV rollback (`#42`), and LoRA `is_input_rotated` `A' = A · H^T` guard (`#48`).

### 4.2 Production Shader Binding Tables, Push Constants (`<= 128 B`), Dispatch Geometry & Budgets
**Universal Rule:** All non-coopmat shaders use **0 descriptor sets** (100% BDA + `<= 128 B` `std430` push constants reading per-token dynamic fields from `token_state_addr` so command buffers are pre-recorded once). Coopmat shader `prefill_fa2_bc32.comp` binds `Q/ChunkK/ChunkV/O` on Set 0 (`b0..b3`) + BDA for TQ prefix/anchors. **Mandatory Indirect Barrier Rule:** After `decode_indirect_setup` and `fused_postattn_router_ert`, insert `VkMemoryBarrier2` with `srcStageMask = COMPUTE_SHADER_BIT (SHADER_WRITE)` → `dstStageMask = DRAW_INDIRECT_BIT | COMPUTE_SHADER_BIT (INDIRECT_COMMAND_READ | SHADER_READ)`.

| # | Shader (`.comp`) | Desc Sets / PC (B) | WG / Grid | Key Behavioral & ABI Contract |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `fused_looped_core_preattn` | `0` / `120 B` | **`(256,1,1)`** / `(1,1,1)` | PC: `token_state`, `m_rebar`, `routing_plan`, `down_partials`, `h_res`, `h_carry`, `x_qkv_out`, `w_xpass_down`, `w_xpass_up`, `core_params`, `conv_state` (11×8=88 B) + `visit_id`, `core_flags`, `k_conv`, `rms_eps`, `clip_val`, `pad[3]` (32 B). `8` Wave32s/WG (`9` dims/thread = `2304/256`, `<= 1,024 B` LDS for `z[64]` FP32 + 8-wave RMSNorm reduction → `<= 48` VGPRs, `0` spill, `8×` faster `CrossPassRank64Gate`). If `HAS_PREV_MOE && routing_plan.has_cpu_misses != 0`, **Wave 0 Lane 0 (`tid == 0`) ONLY** polls `m_rebar.ctrl.cpu_done_flag >= routing_plan.expected_req_seq` via `clockRealtimeEXT()` (`100`-tick backoff, `watchdog_timeout_ticks`), followed by `barrier(); memoryBarrierBuffer();`. Fixed-order `k=0..vram_count[m]-1` L2 `down_partials` + `m_rebar.cpu_summed_partial[m]` (`9.2 KB` FP32 `#25`) + CrossPassRank64Gate + DepthMix + LoopGate + ShortConv + Clip + PreAttnRMSNorm (FP32 internal acc). |
| 2 | `lora_down_a` | `0` / `48 B` | `(32,1,1)` / Ind `(24\|8, M, 1)` | PC: `token_state`, `x`, `a`, `z` (32 B) + `K`, `num_banks`, `pad[2]` (16 B). Each Wave32 computes 2 adjacent rank rows and writes 1 packed `f16vec2` to `z[(m*num_banks)*8 + wg_x]`. `0` atomics (`#48`). |
| 3 | `fused_qkv_lora16` | `0` / `96 B` | `(32,1,1)` / `(N/4,1,1)` (`CB_M1`) or `(N,1,1)` (`CB_M_LOOKUP`) | Spec constants: `SPEC_IS_OPROJ {0,1}`, `SPEC_HAS_LORA {0,1}`, `SPEC_M_SPLIT {0,1}`, **`SPEC_WEIGHT_FMT {0:NVFP4, 1:MXFP8}`** (covers L0–19 NVFP4 + L20–23 MXFP8!). PC: `token_state`, `w_data`, `w_scl`, `x`, `h_res`, `b_lora`, `z_lora`, `out` (64 B) + `N`, `K`, `lora_scale`, `pad[5]` (32 B). `M=1` (`SPEC_M_SPLIT=0`): exact `v2` 4-rows/Wave32 (`208.3 GB/s`). `M=2..4` (`SPEC_M_SPLIT=1`): WG-split 1-row/Wave32 sharing unpacked weights across `m=0..active_m-1`, wave-uniform `z` in 8 SGPRs per token (`<= 55 µs/L` @ `M=3`). MXFP8 uses `e4m3 * 8.0` + FP32 block-32 dot + `(dot_f32 * 32.0f) * e8m0_f32` (overflow-free `#28`). `O_proj` adds `h_res` residual (`h_mid`). |
| 4 | `fused_rope_kvstore_tq` | `0` / `80 B` | `(32,1,1)` / `(40,1,1)` | Spec: `SPEC_IS_GLOBAL {0,1}`, `SPEC_KV_FMT {0:K3V3, 1:K4V3}`. PC: `token_state`, `qkv_in`, `q_out`, `local_kv_ring`, `kv_page_bda`, `anchor_kv` (48 B) + `visit_global_idx`, `rope_theta_log`, **`fwht_norm`** (`1/sqrt(128.0)`, NOT attention `inv_sqrt_d`), `pad[5]` (32 B). **Loops sequentially `m=0..active_m-1` inside each head WG** (100% race-free, zero-atomic `v_codes` update!). Applies RoPE; local visits write `slot = (pos_base + m) % 1028u`; global visits run 128-pt FWHT (`fwht128.glslh`), write rotated FP16 anchor AND TQ page (`k_codes` via `subgroupShuffleXor` `0` LDS; `v_codes` lane-exclusive **bit-clear-then-insert** `(old & ~mask) | new_bits`; `1/(1-D_b)` norm fold). |
| 5 | `local_attn_decode` | `0` / `48 B` | `(256,1,1)` / Ind `(8, M, 1)` | PC: `token_state`, `q`, `local_kv_ring`, `o_out`, `alibi_slopes` (40 B) + `inv_sqrt_d`, `pad` (8 B). `8` Wave32s/WG scan strictly `[max(0, q_pos-1023), q_pos]` (`slot = k_pos % 1028u`, causally masked `k_pos <= pos_base + m`, `int32`/`FP32` bias `#6`), deterministic `w=0..7` merge in `12,480 B` (`13,312 B` GFX11 granule) LDS → FP16 `o_out` in 1 dispatch. |
| 6 | `flash_decode_splitk_tq3` & `_k4v3` | `0` / `64 B` | `(32,1,1)` / Ind `(S, 8, M)` | PC: `token_state`, `q_rot`, `kv_page_bda`, `o_part`, `ml_part`, `alibi_slopes` (48 B) + `visit_global_idx`, `inv_sqrt_d`, `pad[2]` (16 B). Exact `v3` SMEM `s_load_b128` Q + batched `ds_bpermute` (1-VGPR `K3` / 2-VGPR `K4` + 1-VGPR `V3`) + `v_pk_fmac_f16`, scanning strictly `[128, tq_end_tok)` with `int32`/`FP32` bias (`#6`). |
| 7 | `splitk_lse_reduce_invfwht` | `0` / `64 B` | `(32,1,1)` / Ind `(24, M, 1)` | PC: `token_state`, `q_rot`, `o_part`, `ml_part`, `anchor_kv`, `o_out`, `alibi_slopes` (56 B) + `visit_global_idx`, `inv_sqrt_d` (8 B). Deterministic `s = 0..S-1` online-softmax merge (`0` atomics `#47`) + deterministic `<= 508` rotated FP16 anchor scan (`0..127` + `[tq_end_tok, pos_base + m]`, causally masked `k_pos <= pos_base + m`) + ONE inverse 128-pt FWHT → FP16 `o_out`. |
| 8 | `fused_postattn_router_ert` | `0` / `96 B` | `(256,1,1)` / `(1,1,1)` | PC: `token_state`, `h_mid`, `x_moe_out`, `rms_gamma`, `w_router`, `ert`, `routing_plan`, `indirect_args`, `m_rebar` (72 B) + `visit_id`, `layer_id`, `flags`, `rms_eps`, `pad[2]` (24 B). PreFFN RMSNorm → `x_norm_lds` (`4,608 B`) + FP16 `x_moe_out`; 8-wave FP16 Router (`W_router[128,2304]`) → `router_logits_lds` (`512 B`, `6,144 B` GFX11 granule); Wave 0 deterministic Top-8 (`vram_affinity_beta == 0.0` `#45`, tie-break lowest `expert_id`), opt-in `ResSkip` (`#32`), `24 KB` ERT probe, **Prompt-Lookup Micro-Gate** (`#42`: truncates `token_state.active_m = m`, sets **`token_state.seq_len = pos_base + m`**, recomputes **`token_state.tq_end_tok`**, and updates indirect dispatch `M`-dims on draft `LOC_DISK_ONLY` hit), builds `RoutingPlan` w/ `out_slots_packed`, writes `indirect_gate_up`/`indirect_down`. If `miss_count > 0`, WG writes FP16-rounded `m_rebar.gpu_to_cpu_x`, `misses[]`, `visit_log[visit_id]`, `routing_plan.expected_req_seq = next_seq`, executes **`barrier(); memoryBarrierBuffer();`**, and **Wave 0 Lane 0** release-stores `m_rebar.ctrl.gpu_req_seq = next_seq`. |
| 9 | `moe_nvfp4_gate_up_swiglu` & `moe_nvfp4_down_proj` | `0` / `48 B` | `(32,1,1)` / Ind `(72\|144, U, 1)` | PC: `token_state`, `arena_base`, `routing_plan`, `x_in`, `out` (40 B) + `pad[2]` (8 B). Unified masked `16(N) × 4(M)` non-WMMA kernel (`#42`) computing 64-bit **`uint64_t slot_bda = arena_base + uint64_t(slot.vram_slot_idx) * 4481024ul;`** (avoids 32-bit wrap `>= 959` slots!) over planar `4,481,024 B` NVFP4 slots (`1 B e4m3` via `buffer_reference_align = 2` `uint16_t` for `down_scl` `72 B/row` + `tensor_scale[3]` at `+0x445800`). GateUp sub-tiles **`2(rows) × 4(tokens) × 2(gate+up) = 16` live FP32 accs** (`8` outer row-pair iters = `1×` GDDR6 weight read), applies `tensor_scale[0]` (gate) & `tensor_scale[1]` (up), and writes **`float16_t swiglu_buf[4][8][1152]`** (`72 KiB` L2, indexed `[(m*8 + out_slot_m)*1152 + n]`). DownProj sub-tiles `4(rows) × 4(tokens) = 16` accs, reads `swiglu_buf`, multiplies by `tensor_scale[2] * slot.weight[m]`, and writes FP32 `down_partials[(m*8 + out_slot_m)*2304 + row]` (`0` atomics, zero collision). |
| 10 | `prefill_fa2_bc32` | `Set 0 (4)` / `64 B` | `(128,1,1)` / `(ceil(Q_sub/64), 24, 1)` | Spec: `SPEC_KV_MODE {0:FP16, 1:K3V3, 2:K4V3}`. Locked `Br=64 × Bc=32` L0-Q (`13.0 KiB` LDS: `kv_lds[128*36]` `9.0 KiB` + `p_lds[64*32]` `4.0 KiB`, `6` waves/SIMD32 `#62, #63`). PC: `kv_page_bda`, `anchor_kv`, `alibi_slopes` (24 B) + `q_sub_offset`, `q_len`, `kv_len`, `kv_q_offset`, `chunk_kv_start`, `visit_global_idx`, `inv_sqrt_d`, `pad[3]` (40 B). In-register `o_acc[j][i] *= alpha` using verified lane map `row = 2*i + (l>>4), col = l&15`. On-the-fly TQ-to-LDS half-page loader (`Bc=32` == 1 `v3` half-page, `0 B` extra LDS; `V3` already dim-major transposed!). |

### 4.3 Milestone 1C Exit Gates (Compile, Live ACO ISA & Numerical Parity)
1. **Compile Gate:** All 12 1C `.comp` shaders pass `glslangValidator -V --target-env vulkan1.3` and `spirv-val --target-env vulkan1.3` (`0` errors/warnings); C++ compiles with `0` warnings (`-Werror`).
2. **Automated Live ACO `gfx1102` ISA Gate (`pipeline_compiler.cpp`, ALL: `subgroupSize == 32`, `Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0` `#58`; LDS caps aligned to GFX11 `1,024 B` granules):**

   | Pipeline | Max VGPR | Max SGPR | Max LDS (B) | Min Waves | Key Emitted ISA Assertions | Max `v_readfirstlane` |
   | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
   | `fused_looped_core_preattn` | `48` | `64` | **`1,024`** | `16` | `MSG_RTN_GET_REALTIME >= 2`, `global_atomic == 0` | `0` |
   | `lora_down_a` | `48` | `48` | `0` | `16` | `global_atomic == 0` | `0` |
   | `fused_qkv_lora16` (NVFP4/MXFP8/O) | `64` | `64` | `0` | `16` | `global_load_b128 >= 4`, `v_pk_fma_f16 >= 16` (NVFP4) / `v_dot2_f32_f16 >= 8 \|\| v_fma_f32 >= 16` (MXFP8), `s_clause >= 4` | `0` |
   | `fused_rope_kvstore_tq` | `48` | `64` | `0` | `16` | `ds_swizzle_b32 >= 2`, `v_permlanex16_b32 >= 1`, `global_atomic == 0` | `0` |
   | `local_attn_decode` | `48` | `64` | **`13,312`** | `16` | `global_atomic == 0` | `0` |
   | `flash_decode_splitk_tq3` | `64` | `64` | `0` | `16` | `ds_bpermute >= 12`, `s_load_b128 >= 6`, `v_pk_fma_f16 >= 24` | `<= 2` (prolog) |
   | `flash_decode_splitk_k4v3` | `64` | `64` | `0` | `16` | `ds_bpermute >= 16`, `s_load_b128 >= 6`, `v_pk_fma_f16 >= 24` | `<= 2` (prolog) |
   | `splitk_lse_reduce_invfwht` | `48` | `64` | `0` | `16` | `ds_swizzle_b32 >= 2`, `v_permlanex16_b32 >= 1`, `global_atomic == 0` | `0` |
   | `fused_postattn_router_ert` | `48` | `64` | **`6,144`** | `16` | `global_atomic == 0` (non-doorbell) | `0` |
   | `moe_nvfp4_gate_up_swiglu` | `72` | `64` | `0` | `14` | `global_load_b128 >= 4`, `v_pk_fma_f16 >= 16`, `s_clause >= 2`, `global_atomic == 0` | `0` |
   | `moe_nvfp4_down_proj` | `72` | `64` | `0` | `14` | `global_load_b128 >= 4`, `v_pk_fma_f16 >= 16`, `s_clause >= 2`, `global_atomic == 0` | `0` |
   | `prefill_fa2_bc32` (`FP16`/`K3V3`/`K4V3`) | `160` | `80` | `13,312` | `6` | `v_wmma_f32_16x16x16_f16 >= 16`, `ds_load_b64 > 0`, `ds_load_u16 == 0` (`#63`), `v_mul_f32 > 0` | `0` |

3. **Kernel Performance & Runtime Gate:**
   - `fused_qkv_lora16`: `>= 200 GB/s` (`<= 38 µs/L` @ `M=1`, `<= 55 µs/L` @ `M=3`); `flash_decode_splitk_tq3`: `>= 190 GB/s` (`S=64`) / `>= 205 GB/s` (`S=128`); `flash_decode_splitk_k4v3`: `>= 185 GB/s` (`S=128`); `prefill_fa2_bc32`: `>= 11.0 TFLOPS` (`<= 5.0 ms` @ `Q_sub=256, kv_len=16,384`).
   - Forced ERT splits `(8V/0R)`, `(4V/4R)`, `(2V/4R/2D)` on NVFP4 & MXFP8 layers: `0` stale-L2 hangs, `gpu_watchdog_tripped == 0`, `0` dynamic `vkAllocateMemory`.
4. **Numerical Parity Gate (`test_single_layer_parity`, `test_layer_edge_cases`):**
   - `0` `NaN`/`INF` across all stages.
   - `PreAttn/LoopedCore`: `max_abs_diff <= 1e-4`, `cosine_sim >= 0.99999`.
   - `QKV + LoRA16`: `max_abs_diff <= 5e-4`, `cosine_sim >= 0.99995`; `A' = A · H^T` guard `< 1e-4` (`#48`).
   - `RoPE + FWHT + TQ3/K4V3 Store`: `Q'` `<= 5e-4`, `k_norms`/`v_norms` `<= 1e-3`, `0`-ULP determinism for fixed `fwht_sign_seed_u64`.
   - `Local & Global Split-KV` (`S ∈ {16, 64, 128}` + `SplitK_Reduce`): `max_abs_diff <= 1e-3`, `cosine_sim >= 0.9999`; `q_pos = 264,191` bias `<= 1e-4` (`#6`); fixed-`S` repeat = **`0`-ULP** (`#47`).
   - `Prefill FA-2` (`64×32` L0-Q): `max_abs_diff <= 1e-4` (`0.000031` Phase 0 baseline).
   - `PostAttn + Router + ERT`: router logits `<= 5e-4`, `100%` Top-8 `expert_id` exact match (`vram_affinity_beta == 0.0` `#45`).
   - `Hybrid VRAM + CPU AVX2 MoE Merge` (`M ∈ {1, 3, 4}`): `9.2 KB` FP32 ReBAR partial `<= 1e-4`; final `h_out` `max_abs_diff <= 1.5e-3`, `cosine_sim >= 0.9999`; Prompt-Lookup `LOC_DISK_ONLY` abort + `0..L-1` KV rollback = **`0`-ULP** vs. `M = 1` (`#42`).

---

## 5. Milestone 1D — Full 48-Visit 8k Decode Bring-Up

### 5.1 File List & Strict Ownership
- **`@judge-verifier`:**
  - `include/inkling/decode_graph_abi.h` (48-visit dispatch schedule constants, 1D preamble/LM-head `PushConstants`, `DecodeConfig`, `DecodeTelemetry`)
- **`@systems-io-eng` (`src/runtime/`, `src/io/`):**
  - `src/runtime/decode_scheduler.h/.cpp`: Pre-recorded indirect `VkCommandBuffer` execution (`1` submit/tok Headless `<= 200 ms` watchdog; `6/8/10` 6-layer Inkling-block submits/tok Wayland `<= 100 ms` watchdog), Core-0 embed lookup + **non-blocking ReBAR server loop**, `(disk_misses + skipped_disk_count)/total_routes > 30%` 32-tok `k=8` warmup (`#32`), logits readback.
  - `src/runtime/promo_prefetch.h/.cpp`: Submit-boundary RAM→VRAM promotion (`<= 4` promos/6-layer block, `>= 2` hits/16 tok + `>= 1.25×` victim, `16`-slot `promo_staging` ring `#21, #31`) + Wayland-only EWMA-gated (`>= 85%` precision `#55`, `disk_miss > 5%`, L18 & L20–23 hard-disabled `#31`) `io_uring` prefetch into `34 MiB` quarantine ring.
  - `src/io/kvc_io.h/.cpp`: `.kvc` A/B 4 KiB CRC32C manifest + 3-stage `8 MiB` pipelined bounce-pipe snapshot/restore (`#46, #47`).
  - `src/runtime/engine_cli_main.cpp`: `inkling_decode` bring-up & benchmark CLI.
- **`@kernel-architect` (`shaders/decode/`, `src/gpu/pipelines/`):**
  - `shaders/decode/decode_indirect_setup.comp`: 1-WG token preamble (`WG=(32,1,1)`, `PC=48 B`, `<= 32` VGPRs, `0` LDS). Copies `m_rebar.host_in` → `TokenRuntimeState`, computes `S = clamp(((seq_len+63)>>6)>>2, 1, 128)`, `tq_end_tok = (seq_len > 508u) ? (seq_len - 380u) : 128u`, `sliding_ring_write_head = pos_base % 1028u`, populates `IndirectDispatchBlock`, and resets ONLY `m_rebar.ctrl.{rollback_triggered, gpu_watchdog_tripped, miss_count}` to `0` (**NEVER resets monotonic `gpu_req_seq`/`cpu_done_flag` or cumulative `#32` counters!**).
  - `shaders/decode/embed_init.comp`: `WG=(32,1,1)`, Ind `(72, M, 1)`, `PC=40 B` (`<= 24` VGPRs, `0` LDS). Reads fixed-BDA `m_rebar.host_embed_in[m]` (`+0x05B440`, FP16) → FP32 `h_res`, zeroes carry state.
  - `shaders/decode/final_rmsnorm_merge.comp`: **`WG=(256,1,1)`** (`8` Wave32s, `9` dims/thread, `<= 1,024 B` LDS for 8-wave RMSNorm reduction), `grid=(1,1,1)`, `PC=64 B` (`<= 48` VGPRs, `16` waves). Wave 0 Lane 0 `clockRealtimeEXT()` ReBAR poll + `barrier(); memoryBarrierBuffer();` + Visit 47 L2 & CPU FP32 partial merge + final `RMSNorm`.
  - `shaders/decode/lm_head_q8_gemv.comp`: `WG=(32,1,1)`, Ind `(ceil(V/4), M, 1)`, `PC=48 B` (`<= 64` VGPRs, `0` LDS, `16` waves). Planar `Q8_0` (`[V, 2304]` `int8` 128 B-aligned + `[V, 72]` FP16 scales), 4 rows/Wave32, scales `int8` by `1/128.0` into FP16 (`[-1..+1]`, overflow-free for any `|x|`), accumulates block-32 dot in **FP32** (`v_dot2_f32_f16` / FP32 `fma`), applies `(dot_f32 * 128.0f) * float(scl)` + `subgroupAdd`.
  - `src/gpu/pipelines/decode_graph_pipelines.h/.cpp`: Full 48-visit pipeline registry + **2 pre-recorded indirect command-buffer templates** (`CB_M1` w/ `SPEC_M_SPLIT=0` `N/4` WGs vs. `CB_M_LOOKUP` w/ `SPEC_M_SPLIT=1` `N` WGs, chosen at submit time from `initial_m`, zero per-token CB re-recording!).
- **`@algo-hacker` (`tests/parity/`):**
  - `tests/parity/test_full_48visit_8k_parity.cpp`: Full 48-visit 8k decode (`L0–5` NVFP4 → `L6–17 × 3P` looped core → `L18–19` NVFP4 → `L20–23` MXFP8 → Q8 LM head) comparing checkpointed hidden states, FP32 logits, and 64-step greedy tokens against `.igfx`.
  - `tests/parity/test_determinism_and_residency.cpp`: `N = 10` repeated 8k runs (`0`-ULP logits & tokens) + Wayland vs. Headless residency invariance + 8k `.kvc` save/restore (`max_abs_logit_diff == 0.0` `#47`).
  - `tests/parity/test_trace_replay_validator.cpp`: Replays `20k–50k` `.irtr` traces checking ERT/prefill/prefetch/`ResSkip` invariants (`#21, #31, #32`).

### 5.2 Exact Pre-Recorded Dispatch Graph, Submit Cadence & Core-0 Non-Blocking Server Loop
- **Exact Dispatch Count (`ARCHITECTURE_SPEC.md §3.2`):**
  - Per local visit (`8`): `PreAttn`, `QKV`, `RoPE_KVStore`, `LocalAttn`, `O_proj`, `PostAttn_Router_ERT`, `MoE_GateUp`, `MoE_Down`.
  - Per global visit (`9`): same `8` + `SplitK_LSE_Reduce_InvFWHT` (`FlashDecode_SplitK` replaces `LocalAttn`).
  - Head/Preamble (`4`): `Decode_Indirect_Setup`, `Embed_Init`, `Final_RMSNorm_Merge`, `LMHead_Q8_GEMV`.
  - **Total:** `40×8 + 8×9 + 4 = 396` (3-pass) | `30×8 + 6×9 + 4 = 298` (2-pass) | `+96` `LoRA_Down_A` = `492` (LoRA active).
- **Pre-Recorded Templates & Submit Cadence:**
  - Two pre-recorded CB templates per `(pass_mode, kv_fmt, lora_flag)`: **`CB_M1`** (`initial_m == 1`, `fused_qkv_lora16` `SPEC_M_SPLIT=0` `N/4` WGs) and **`CB_M_LOOKUP`** (`initial_m ∈ 2..4`, `SPEC_M_SPLIT=1` `N` WGs). Core 0 writes `m_rebar->host_in` + `m_rebar->host_embed_in[0..initial_m-1]` + `_mm_sfence()` before submitting the chosen pre-recorded CB (**0 per-token CB re-recording**).
  - **Headless TTY:** `1` pre-recorded indirect `vkQueueSubmit`/token (`watchdog_timeout_ticks = 20,000,000` = `200 ms`).
  - **KDE Plasma 6 Wayland:** `8` pre-recorded 6-layer Inkling-block submits/token at 3-pass (`6` at 2-pass / `10` at 4-pass; `watchdog_timeout_ticks = 10,000,000` = `100 ms`), with submit-boundary ERT promotion commits (`<= 4` promos, `vkCmdCopyBuffer` `24,576 B`) strictly between block submits (`#21, #22`).
- **Deadlock-Free Core-0 ReBAR Server Loop (Mandatory Rule):**
  Core 0 **NEVER** calls blocking `vkWaitForFences` while a submitted chunk can raise a `M_REBAR` request. Instead, Core 0 polls `vkGetFenceStatus(dev, chunk_fence) == VK_NOT_READY` interleaved with C++20 **`std::atomic_ref<uint32_t>(m_rebar->ctrl.gpu_req_seq).load(std::memory_order_acquire)`**:
  - On `seq > last_handled_seq`: Core 0 dispatches cold `LOC_DISK_ONLY` reads via `io_uring` (if any) + 5-core AVX2 (`Cores 1–5`) in ascending `rank_idx` order, writes `m_rebar->cpu_summed_partial[m]` (`9,216 B` FP32), executes `_mm_sfence()`, and stores `std::atomic_ref<uint32_t>(m_rebar->ctrl.cpu_done_flag).store(seq, std::memory_order_release)`.
  - Immediately after `vkGetFenceStatus` returns `VK_SUCCESS`, Core 0 drains one final check of `gpu_req_seq > last_handled_seq` to service the trailing visit of the completed Wayland 6-layer block before submitting the next block!

### 5.3 Milestone 1D Exit Gates (Final Phase 1 Bring-Up Lock)
1. **Compile & Live ACO ISA Gate:** All 4 1D shaders pass `glslangValidator` + `spirv-val` + live `VK_KHR_pipeline_executable_properties` (`Spills == 0`, `Scratch == 0 B`, `HW_REG_SHADER_CYCLES == 0`; `decode_indirect_setup`/`embed_init`: `<= 48` VGPRs, `0` LDS, `16` waves; `final_rmsnorm_merge`: `<= 48` VGPRs, `<= 1,024 B` LDS, `16` waves, `MSG_RTN_GET_REALTIME >= 2`; `lm_head_q8_gemv`: `<= 64` VGPRs, `0` LDS, `16` waves, `global_load_b128 >= 4`, `v_dot2_f32_f16 >= 8 || v_fma_f32 >= 16`, `s_clause >= 2`, `>= 200 GB/s`).
2. **Runtime & Hardware Telemetry Gate (`>= 64` decode tokens @ 8k, `S = 32`):**
   - Exact `396` dispatches/tok (3P) / `298` (2P) / `492` (LoRA); `0` dynamic `vkAllocateMemory`; `/proc/meminfo` `Cached` Δ `< 16 MiB`, `SwapFree` Δ `== 0 KiB`.
   - Wayland (`8` submits/tok): every block submit `<= 12 ms` (`< 16.6 ms` 60 Hz frame), `0` KWin drops/TDR, idle gap `<= 0.75 ms` (`< 6%`); Headless (`1` submit/tok): idle gap `<= 0.61 ms`.
   - ERT invariants: `0` mid-submit ERT mutations (`#21`), `<= 4` promos/block (`#31`), `LOCKED_IN_PASS <= 96` (`#30`), `0` MXFP8 in VRAM (`#30`), `0` L18/L20–23 prefetches (`#31`).
   - 8k `.kvc` save + `8 MiB` pipelined bounce-pipe restore: `0` `-EFAULT` and **`max_abs_logit_diff == 0.0`** (`#46, #47`).
3. **Numerical Parity, `0`-ULP Repeatability & Trace Replay Gates:**
   - `0` `NaN`/`INF` across all 48 visits & 64 decode steps.
   - Layer-23 hidden state: `cosine_sim >= 0.999`; Q8 LM-Head logits vs. `.igfx`: `cosine_sim >= 0.9995`, `KL <= 0.015` (Coding `K4/V3` 3P) / `<= 0.05` (Prose `K3/V3` 2P), `max_abs_logit_diff <= 5e-2`, greedy Top-1 `>= 98%` (real) / `100%` (synthetic).
   - **`0`-ULP Repeatability:** `N = 10` repeated 8k decode runs produce **`memcmp == 0` (`max_abs_logit_diff == 0.0`)** on all logits and `100%` identical tokens (`#45, #47`).
   - **Wayland vs. Headless Residency Invariance:** `100%` identical greedy tokens, `max_abs_logit_diff <= 1e-3`, `KL <= 1e-6` (`0`-ULP when GPU/CPU expert split is fixed).
   - **`.irtr` Trace Replay (`20k–50k`):** `0×` 3-pass core prefill NVMe re-reads, `0` use-after-evict (`#21`), `0` L18/L20–23 prefetches (`#31`), and `skipped_disk_count` `> 30%` 32-tok warmup trigger verified (`#32`).
