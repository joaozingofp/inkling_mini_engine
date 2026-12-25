# Qwen4-35B-A3B Engine Implementation Progress

> **Target Platform:** AMD Radeon RX 7600 (`gfx1102`, Mesa 26.3.1 RADV ACO, Vulkan 1.4.363) + AMD Ryzen 5 5600X (6C/12T Zen 3) + CachyOS Linux (`7.3.6-3-cachyos`)
> **Master Spec:** `IMPLEMENTATION_PLAN_QWEN4.md` (v1.2, synced with `refs/qwen4_meta/UPSTREAM_DELTAS_PRE_1A.md`)

---

**Current priority, December 24, 2026** — [Slice 12 numerical-quality handoff](docs/SLICE12_QUALITY_HANDOFF.md). Pause speed tuning. Direct M1 reproduced the failure. The revised isolated-hit capture still needs a live run. No layer or expert has been identified.

## Milestone Status Overview

| Milestone | Scope | Status | Audit Verdict |
| :--- | :--- | :---: | :---: |
| **Gate 0.8D** | Live `gfx1102` ACO ISA, 5c AVX2 `Q3_SYM_E4M3`, & `QD=48/64` Btrfs Engram Probes | **PASSED** (2026-12-04) | Signed Off (`EMPIRICAL_BASELINE.md §8`) |
| **Milestone 1A** | ABI Headers, CMake/CTest, Python M0 Oracle & KLD Gate, C++20 `.q4k`/`.engram` Packers & Inspector | **PASSED & SIGNED OFF** (2026-12-06) | `@silicon-redteamer` **PASS** (0 P0/P1 remaining) |
| **Milestone 1B** | Model-Agnostic Vulkan 1.4 / `io_uring` / ReBAR / 5c AVX2 Runtime | **PASSED & SIGNED OFF** (2026-12-06) | `@silicon-redteamer` **PASS** (0 P0/P1) |
| **Milestone 1C** | Dual Single-Layer End-to-End Parity Slices (Slice A GDN+Engram, Slice B QSA) | **PASSED & SIGNED OFF** (2026-12-06) | `@silicon-redteamer` **PASS** (0 P0/P1) |
| **Milestone 1D** | Full 40-Layer Headless 32k/264k + Wayland 32k + `.kvc` v2 + MTP Bring-Up | **PASSED & SIGNED OFF** (2026-12-07) | `@silicon-redteamer` **PASS** (0 P0/P1) |
| **Milestone 1E** | Static CB Replay, Async Engram, 601-Dispatch Collapse, `SPEC_M` Tiny-GEMM, Slice 4.5 GPU Pass | **PASSED & SIGNED OFF** (`m1e-passed`) | `40.50 tok/s` HL 264k M=2 (`CV=0.26%`) |
| **Milestone 1F** | Option C-HQ3 Manifest, Dual-Format `11.09 GiB` `UringPool`, Wayland Ranked RAM, Zero-NVMe TinyLFU, `-L 1F` `>= 50 tok/s` Gate | **PASSED & SIGNED OFF** (`m1f-passed`) | `57.15 tok/s` HL 264k M=2 (`ALL5` KLD `0.12885`) |
| **Milestone 1G** | AVX2 `vpmaddubsw` CPU MoE, Planar `Q8_0_BLK32` Full Dense8 GPU Stack + Fused `hc_wup_combine_q8`, 9-pt `4/6+MSE` + 7-pt Q3 MSE Slab Repack, Dynamic VRAM Sizing & `--candidate-model` Oracle | **PASSED & SIGNED OFF** (`m1g-passed`) | `ALL5` KLD **`0.06351` (HQ-3 PASS)**, `53.92+ tok/s` HL 264k M=2 |
| **Phase 2A** | Chunked Prefill Stack: `Q8/NVFP4/Q3/FP16` WMMA (`M64/M32` + Fused Gather/Scatter), `C=32` WY Gated DeltaNet, `<= 2k` FA-2 & `> 2k` Causal Block-4 Sparse QSA, 40-Layer Orchestrator w/ Transient VRAM Borrow/Restore, L3-Sized Dedicated-SDMA Overlap & `4k/32k/264k` `.kvc v2` Gate | **IN VERIFICATION — CODE COMPLETE; PENDING HEADLESS TTY 264K GATE & TAG `p2a-passed`** | `KLD = 4.55e-4`, `16/16` M=1/M=2 match, `0-ULP` `.kvc v2`, `WL32k <= 13.1 ms` |
| **Phase 2B** | Local OpenAI HTTP/1.1 + SSE Serving Stack: Harness-Mutable Settings, `IEngineBackend`, Pure C++20 `tiktoken` + Direct Token-ID Prompt Assembler + Output/Tool Parser, DeltaNet-Safe `.kvc v2` Prefix Cache FSM, `LiveEngineBackend`, `qwen4_serve`, & `docs/SERVE_QUICKSTART.md` | **SLICE 1–3 CODE COMPLETE; PENDING HEADLESS TTY `2B_LIVE` SIGN-OFF FOR TAG `p2b-passed`** | `2B_CPU` **5/5 PASS**, `1A` **3/3 PASS**, `0` warnings under `-Werror` |

---

## Milestone 1A Sign-Off Record (2026-12-06)

### 1. Deliverables by Role (Strict Zero-Overlap Ownership)
- **`@judge-verifier` (Phase 1 Tech Lead & ABI/CMake):**
  - Verified all 6 Pre-1A upstream deltas (`refs/qwen4_meta/UPSTREAM_DELTAS_PRE_1A.md`) are synced cleanly in `IMPLEMENTATION_PLAN_QWEN4.md` (v1.2).
  - Implemented `include/qwen4/{hybrid_quant_guard.h, q4k_format.h, engram_format.h, oracle_abi.h}` with full C++20 `static_assert` verification of sizes, alignments, offsets, magic/versions, and HQ-1..HQ-5 compile-time & runtime guards.
  - Implemented `CMakeLists.txt`, `cmake/Qwen4Options.cmake` (`-Wall -Wextra -Werror -O3 -march=znver3 -mavx2 -mfma -mf16c -msse4.2`, banned FP flags enforced), `cmake/Qwen4Shaders.cmake` (`glslangValidator` + `spirv-val` Vulkan 1.3 ready for 1B+), and `tests/1a/test_abi_and_hq_guards.cpp`.
- **`@algo-hacker` (Python M0 Oracle & HQ-4 KLD Gate — `tools/oracle/`):**
  - Implemented `q4_ref_math.py`, `hf_qwen4_loader.py`, `q4_kld_gate.py`, `q4_golden_gen.py`, `q4_trace_extractor.py`, `q4_packer_iface.py`, `README.md`, and 19 `unittest`-discoverable parity/ABI/tokenizer/KLD tests under `tools/oracle/tests/`.
- **`@systems-io-eng` (C++20 Packers, Checksum & Inspector — `tools/q4_packer/`):**
  - Implemented `checksum.{h,cpp}`, `nocow_io.{h,cpp}`, `safetensors_reader.{h,cpp}`, `quant_packer.{h,cpp}`, `engram_packer.{h,cpp}`, `q4_packer_main.cpp`, `q4_inspector.cpp`, `CMakeLists.txt`, and `tests/test_q4_packer_1a.cpp`.

### 2. Exit Gate & Audit Verification
- **Compile Gate:** Clean GCC 16.2.1 C++20 build (`cmake --build build -j6`) with **`0` warnings under `-Werror`**.
- **Full CTest `-L 1A` Suite (`ctest --test-dir build --output-on-failure -L 1A`):** **`3/3 Passed` (`13.00s`)**
  1. `test_1a_abi_hq_guards` (`0.00s` PASS) — ABI `static_assert`s + HQ-1..HQ-5 compile-time & runtime guards.
  2. `test_1a_oracle_suite` (`0.36s` PASS) — 19/19 tests: upstream `modeling_qwen4_moe.py` Patches 1–6 math parity, E2M1/Q3/Q8_0_BLK32 numeric gates, `encoding_qwen4.py` 256-prompt checksum & drift rejection (no `cl100k_base` fallback), HQ-4 4-slice KLD gate (`max_indist_kld=0.0123 <= 0.055`, `max_ood_kld=0.0298 <= 0.072`), and `.q4fx`/`.q4rtr`/`.q4k`/`.engram` binary ABI validation.
  3. `q4_packer_test_q4_packer_1a` (`12.64s` PASS) — FIPS 180-4 SHA-256 & SSE4.2 CRC32C, exhaustive 4,096 NVFP4 + 2,048 Q3 NaN/INF-free gates, bit-exact C++ ↔ Python quantization & Engram prime/multiplier parity, live Btrfs `FS_NOCOW_FL` (set before byte 0) + `pread(O_DIRECT)` CRC32C/SHA-256 verification on 1L/40L synthetic dual-slab & `--fp8-block128` safetensors packs, negative tamper rejection, peak RSS `~20.8 MiB <= 4.0 GiB`, and `SwapFree` Δ `== 0`.
- **Adversarial Read-Only Audit (`@silicon-redteamer`):** Initial audit (#10) caught 2 P0 + 1 P1 defects (NVFP4/Q3 `tensor_scale` & E2M1 tie-break parity, Engram `hash_size[15]` & upstream multiplier table, `cl100k_base` fallback); all 3 fixed (#11, #12) and re-audited **PASS (0 P0/P1 findings remaining)** (#13).

---

## Milestone 1B Sign-Off Record (2026-12-06 — `m1b-passed`)

### 1. Deliverables by Role (Strict Zero-Overlap Ownership)
- **`@judge-verifier` (Phase 1 Tech Lead, ABI Headers & Root CMake):**
  - Implemented all 7 Milestone 1B ABI headers in `include/qwen4/`: `error.h`, `ert_abi.h` (`80 KiB` ERT, HQ-1..HQ-3), `rebar_abi.h` (`2 MiB` `M_REBAR`, monotonic doorbells, `engram_l1_rows[4][16][128]`, watchdogs), `routing_abi.h`, `kv_page_abi.h` (11 QSA layers), `isa_audit_abi.h`, and `kvc_format.h` (`.kvc` v2 w/ `288 KiB` PLE conv1d + `24 KiB` 11L QSA tail), all C++20 `static_assert`-verified.
  - Updated `cmake/Qwen4Shaders.cmake` (`-I<dir>` no-space fix + `.glslh` dependency tracking) and root `CMakeLists.txt` (`Vulkan::Vulkan`, `PkgConfig::LIBURING`, `qwen4_shaders_1b`, `qwen4_cpu`, `qwen4_io`, `qwen4_pipelines`, `qwen4_runtime`, `selftest_1b`, and 4 `tests/parity/` CTest `-L 1B` targets).
- **`@kernel-architect` (GLSL Common/Selftest Shaders & Pipeline/ISA Auditor — `shaders/`, `src/gpu/pipelines/`):**
  - Implemented `shaders/common/{qwen4_types,rebar_sync,rmsnorm_common}.glslh` (verified `nvfp4_unpack.glslh` mandatory FP32 widening before scale multiply & `deltanet_math.glslh`), `shaders/selftest/{coopmat_lanemap_selftest,e2m1_numeric_selftest,rebar_wakeup_selftest}.comp`, and `src/gpu/pipelines/{pipeline_compiler,startup_selftest}.{h,cpp}` (forced Wave32 + live `VK_KHR_pipeline_executable_properties` ACO ISA audit + unconditional `<= 5.0 ms` startup selftest w/ fault-injected abort).
- **`@systems-io-eng` / `@systems-io-eng-2` (Runtime, `io_uring`, Engram Cache & 5c AVX2 — `src/runtime/`, `src/io/`, `src/cpu/`):**
  - Implemented `src/runtime/{preflight,vk_context,vram_arena,staging_ring,rebar_mailbox,ert_table}.{h,cpp}` and `selftest_1b_main.cpp`.
  - Implemented `src/io/{q4k_reader,uring_pool,engram_io}.{h,cpp}` (`O_DIRECT` `.q4k` v1.2, `1 GiB`-sliced `MAP_HUGETLB` w/ non-`mlock` fallback, dual `SQPOLL=off` `io_uring` rings, `140.25 MiB` HL / `35.06 MiB` WL 8-way AVX2 CLOCK row cache).
  - Implemented `src/cpu/{worker_pool,avx2_nvfp4_q4,avx2_cold3p5_q4,qsa_nvfp4_kv}.{h,cpp}` (Cores 1–5 No-SMT pinned workers, compile-time `M=1..4` specialized AVX2 kernels).
- **`@algo-hacker` (1B Parity Test Suite — `tests/parity/`):**
  - Implemented `parity_common.hpp`, `test_quant_avx2_parity.cpp`, `test_q4_pack_roundtrip.cpp`, `test_engram_hash_cpu_parity.cpp`, and `test_qsa_nvfp4_kv_cpu_parity.cpp`.

### 2. Live Silicon Exit Gate & Audit Verification (`marcryzen-llinus`)
- **Compile Gate:** Clean GCC C++20 build (`cmake --build build -j6`) with **`0` warnings under `-Werror`** and banned FP flags (`-ffast-math`, `-Ofast`, `-mdaz-ftz`) hard-guarded.
- **Full Live Host CTest `-L 1B` Suite (`ctest --test-dir build --output-on-failure -L 1B`):** **`5/5 Passed (100%)`**
  1. `selftest_1b` (**86/86 PASS**, `0.27s`):
     - Sysfs VRAM `7.984 GiB` (`8,176 MiB`) / GTT `7.775 GiB` (`7,961 MiB`); Vulkan 1.4.363 (`RX 7600 RADV NAVI33`), `shaderDenormPreserveFloat16 == VK_TRUE`; `GTT_STAGING = MemType[5]` (`0xe`, `!AMD_UC` `#59`); `M_REBAR = MemType[10]` (`0xce`); Vulkan GTT **`130 MiB` (`1.633% <= 2.0%`)**.
     - Unconditional Startup ACO Self-Test: **`0.267–0.458 ms <= 5.0 ms`** (`coopmat=(256,256)/256`, `e2m1=4096/4096`, `fp8=256/256`, `nan_inf=0`, negative fault-injection abort verified, live ACO ISA `Spills==0, Scratch==0, HW_REG_SHADER_CYCLES==0`).
     - `M_REBAR` Wakeup (`1,000` trials): **`p50 = 1.600 µs < 2.0 µs`**, `p99 = 1.640 µs`, `stale_l2_hangs = 0`, watchdog trip verified (`1.000–1.001 ms`), Wave-0 Lane-0 `clockRealtimeEXT()` only (`#56, #58`).
     - Btrfs COW rejected (`BTRFS_COW_FORBIDDEN`); HQ-1..HQ-3 enforced (`Q3_SYM_E4M3 -> VRAM` returns `INVALID_PROMO_FORMAT`); `io_uring READ_FIXED` (`SQPOLL=off` `#27`) `Cached Δ = 0.00–0.02 MiB < 16 MiB`, `SwapFree` `0 KiB` consumed; 8-way AVX2 CLOCK row cache (`140.25 MiB` HL / `35.06 MiB` WL) hit/evict verified.
     - 5-Core No-SMT AVX2 Cold-L3 (`M=1..4`, `MXCSR = 0x1fa0`, `DAZ=0/FTZ=0`): `4.5-bpw = 81.16 / 72.83 / 97.89 / 107.27 µs <= 125 µs`; `3.5-bpw = 72.08 / 85.42 / 91.89 / 100.21 µs <= 120 µs`.
  2. `test_quant_avx2_parity` (**855/855 PASS**, `0.27s`) — 4.5-bpw NVFP4 & 3.5-bpw `Q3_SYM_E4M3` parity + timing across `M=1..4`.
  3. `test_q4_pack_roundtrip` (**385/385 PASS**, `16.01s`) — 0-bit diff `.q4k` v1.2 pack → `O_DIRECT` `q4k_reader` + `io_uring` + Btrfs COW rejection.
  4. `test_engram_hash_cpu_parity` (**3,730/3,730 PASS**, `0.03s`) — upstream prime-mod 8-bigram + 8-trigram hash, `eos=248044` reset, 8-way AVX2 CLOCK cache, `Q8_0_BLK32` 0-bit unpack.
  5. `test_qsa_nvfp4_kv_cpu_parity` (**1,179/1,179 PASS**, `0.00s`) — QSA NVFP4 KV block-16 + `index_qk_proj` mean-pool → `k_layernorm` → group-start `(cos_0, sin_0)` RoPE & partial `64/256` RoPE 0-ULP passthrough.
- **`objdump -d -C` & Adversarial Read-Only Audit (`@silicon-redteamer`, #21):** Verified `0` inner-loop register spills and `0` `ldmxcsr`/`stmxcsr` tampering in AVX2 hot loops, live ACO ISA & shader contracts, and real non-tautological parity coverage. Formal verdict: **PASS (0 P0 / 0 P1 findings)**.

---

## Milestone 1C Sign-Off Record (2026-12-06 — ready for `m1c-passed`)

### 1. Deliverables by Role (Strict Zero-Overlap Ownership)
- **`@judge-verifier` (Phase 1 Tech Lead, ABI & Root CMake):**
  - Implemented `include/qwen4/push_constants_1c.h` defining exact C++20 `alignas(8)`, zero-implicit-padding push-constant structs for all 20 Milestone 1C shaders (`static_assert(sizeof(PC) <= 128)` and `offsetof` verified, preserving exact Gate 0.8D offsets for existing kernels).
  - Updated root `CMakeLists.txt` wiring `qwen4_shaders_1c` (all 20 `.comp` shaders via `glslangValidator` + `spirv-val`), `single_layer_pipelines.cpp`, `layer_executor.cpp`, and CTest `-L 1C` targets (`test_slice_a_deltanet_engram_parity`, `test_slice_b_qsa_parity`).
- **`@kernel-architect` + `@shader-helper` (20 Milestone 1C Shaders & 22 Live-Audited Pipelines — `shaders/`, `src/gpu/pipelines/`):**
  - Implemented & updated all 20 `.comp` shaders: Shared (`hc_pre_mix_rebar_merge`, `hc_post_mixer_pre_moe`, `dense_nvfp4_gemv`, `router_fp16_gemv_q4`, `router_top8_ert_dispatch_q4` w/ `SPEC_IS_MTP {0,1}`, `moe_nvfp4_gate_up_swiglu_q4`, `moe_nvfp4_down_proj_q4`), Slice A (`gdn_inproj_nvfp4`, `gdn_conv1d_silu_l2norm`, `gated_deltanet_decode` w/ plain-weight RMSNorm + `sigmoid(z_t)`, `gated_deltanet_rollback_commit`, `engram_l1_poll_wait`, `engram_l1_gate_conv_fuse` w/ 8,192 ch, `conv_dilation=3`, signed-sqrt gate, 288 KiB ping-pong state), and Slice B + Prefill (`qsa_qkv_idx_nvfp4`, `qsa_rope_kv_nvfp4_append` w/ FMA-free 264k RoPE + `[64..255]` 0-ULP passthrough + mean-pool-4 → `k_layernorm` → group-start RoPE + 11L tail replay, `qsa_indexer_score_hist`, `qsa_indexer_top512_select` w/ `num_blocks % 4 != 0` Level-2 `tail_beg` fix, `qsa_sparse_attn_nvfp4`, `qsa_splitk_lse_reduce` w/ fused `* sigmoid(gate)`, `prefill_fa2_hd256` locked Symmetric Split-D `Br=64 × Bc=32`).
  - Implemented `src/gpu/pipelines/single_layer_pipelines.{h,cpp}` compiling and live-auditing all 22 pipelines via `VK_KHR_pipeline_executable_properties`.
- **`@systems-io-eng` (Single-Layer Hybrid Executor — `src/runtime/`):**
  - Implemented `src/runtime/layer_executor.{h,cpp}` orchestrating Slice A (`L0`/`L1` GDN + Entry-L1 async `ring_engram`/CLOCK row cache + 0-ULP rollback), Slice B (QSA decode up to `q_pos=264,191`, 11L partial-block tail rollback, `Q_sub=256` Prefill FA-2), forced `(8V/0R)`, `(4V/4R)`, `(0V/8R)` ERT splits with Core-0 `M_REBAR` 5c AVX2 server loop, and `VK_QUERY_TYPE_TIMESTAMP` roofline helpers.
- **`@algo-hacker` (1C End-to-End Parity Test Suite — `tests/parity/`):**
  - Implemented `test_slice_a_deltanet_engram_parity.cpp` and `test_slice_b_qsa_parity.cpp` against independent FP64/FP32 CPU reference math.

### 2. Live Silicon Exit Gate & Audit Verification (`marcryzen-llinus`)
- **Compile Gate:** Clean GCC C++20 build (`cmake --build build -j6`) with **`0` warnings under `-Werror`**, banned FP flags hard-guarded, all 20 1C shaders passing `glslangValidator` + `spirv-val`.
- **Live ACO ISA Audit (22/22 Pipelines):** `100%` forced `Wave32`, `Spills = (0, 0)`, `Scratch = 0 B`, `HW_REG_SHADER_CYCLES = 0`; `moe_nvfp4_down_proj_q4` `global_atomic = 0`; `prefill_fa2_hd256_{fp16,nvfp4}` `VGPR = 128`, `Waves = 8`, `LDS = 23,552 B (23.0 KiB)`, `ds_load_u16 = 0`.
- **Full Live Host CTest `-L 1C` Suite (`ctest --test-dir build --output-on-failure -V -L 1C`):** **`2/2 Passed (100%, 5,302/5,302 checks, 33.09s)`**
  1. `test_slice_a_deltanet_engram_parity` (**1,202/1,202 PASS**, `19.70s`):
     - End-to-end `L0`/`L1` GDN + Entry-L1 PLE (`ring_engram` + `140.25 MiB` CLOCK row cache + `eos=248044` reset, `0`-bit `engram_l1_rows` match) and `L2` forced ERT splits `(8V/0R)`, `(4V/4R)`, `(0V/8R)` across `M ∈ {1, 3, 4}` (`3.5-bpw` & `4.5-bpw` 5c AVX2 + `M_REBAR`): `S_err = 1.39e-5..4.75e-5`, `X_err = 7.82e-4..1.89e-3`, `cos = 1.000000`, `100%` Top-8 exact.
     - Forced MTP rejections (`M ∈ {3, 4}`, `a = 1..M-1`): `S_commit`, GDN `conv1d`, and `288 KiB` dilated PLE `conv1d` (`conv_dilation=3`) **strict `0`-ULP (`memcmp == 0`)** vs sequential `M = 1` (`125.1–223.3 µs`).
     - Live Cold-GDDR6 Rooflines (`VK_QUERY_TYPE_TIMESTAMP`): `dense_nvfp4_gemv` (`90 MiB`) = **`214.57 GB/s`** (`>= 200`), `router_fp16_gemv_q4` (`64 MiB`) = **`242.91 GB/s`** (`>= 200`), `gated_deltanet_decode` (`30L = 120 MiB`) = **`232.49 GB/s`** (`>= 220`).
  2. `test_slice_b_qsa_parity` (**4,100/4,100 PASS**, `13.39s`):
     - End-to-end `L3` QSA (`2× q_proj` + `sigmoid(gate)`, partial RoPE `64/256`, native NVFP4 KV, forced `(8V/0R)`, `(4V/4R)`, `(0V/8R)` splits, `M ∈ {1, 3, 4}`): `attn_err = 5.15e-5..2.43e-3`, `X_err = 7.03e-5..2.38e-4`, `cos = 1.000000`.
     - Long-context & edge cases: `q_pos = 264,191` (`[0..63]` `max_err = 9.68e-4`, `[64..255]` `0`-ULP mismatches `= 0`); `66,048`-block zero-ties `0` Top-512 mismatches; `num_blocks % 4 != 0` Level-2 heavy-tie fix (`{513, 515, 1025, 1027, 4099}`) `100%` exact.
     - Forced MTP rejections at `pos_base % 4 != 0` (`17, 19`, `M ∈ {3, 4}`, `a = 1..M-1`): **11/11 QSA layers** partial-block tails **strict `0`-ULP (`memcmp == 0`)**.
     - Prefill FA-2 (`Q_sub = 256, kv = 512`, causal): `max_diff = 7.96e-5 <= 1e-4`, `cos = 1.0000000`.
     - Live Cold-GDDR6 Rooflines (`VK_QUERY_TYPE_TIMESTAMP`): `qsa_qkv_idx_nvfp4` (`86.6 MiB`) = **`221.44 GB/s`** (`>= 200`), `router_fp16_gemv_q4` (`64 MiB`) = **`246.95 GB/s`** (`>= 200`), `qsa_indexer_score_hist` (`10L 264k = 83.9 MiB`) = **`223.05 GB/s`** (`39.68 µs/L`, `>= 220`), `prefill_fa2_hd256` (`Q=256, KV=16k`) = **`11.76 TFLOPS`** (`>= 10.5`).
- **Adversarial Read-Only Audit (`@silicon-redteamer`, #18):** Verified zero file overlap, C++ ↔ GLSL push-constant parity across all 20 shaders, live ACO ISA & Wave-0 Lane-0 `clockRealtimeEXT()` compliance, non-tautological reference math, and genuine cold-GDDR6 rooflines. Formal verdict: **PASS (0 P0 / 0 P1 findings)**.

---

## Milestone 1D Sign-Off Record (2026-12-07 — ready for `m1d-passed`)

### 1. Deliverables by Role (Strict Zero-Overlap Ownership)
- **`@judge-verifier` (Phase 1 Tech Lead, ABI & Root CMake):**
  - Implemented `include/qwen4/decode_graph_abi.h` (exact `.q4k` sub-index enums `Q4kLayerSubIdx`/`Q4kGlobalSubIdx`/`Q4kMtpSubIdx` matching `tools/q4_packer/q4_packer_main.cpp`, 601-dispatch schedule constants, all 7 Milestone 1D `Pc*` structs `static_assert(sizeof <= 128)`, `Q4DecodeConfig`, and `Q4DecodeTelemetry` w/ process-local `process_vm_swap_kib` & per-bucket latency/hit-rate counters).
  - Updated `include/qwen4/routing_abi.h` (`Q4RoutingPlan` `1,216 B` canonical `k=0..7` `token_slot_order[4][8]` + `token_slot_count[4]` for 0-ULP `M>1 == M=1` MoE summation) and `include/qwen4/push_constants_1c.h` (`ROUTER_GEMV_FLAG_SHARED_GATE_FP32`).
  - Updated root `CMakeLists.txt` wiring `qwen4_shaders_1d`, `kvc_io`, `decode_graph_pipelines`, `decode_scheduler`, `promo_prefetch`, `mtp_orchestrator`, `qwen4_decode` CLI, and CTest `-L 1D` targets.
- **`@kernel-architect` (7 Milestone 1D Shaders & Pre-Recorded CB Pipelines — `shaders/`, `src/gpu/pipelines/`):**
  - Implemented `decode_indirect_setup_q4.comp`, `embed_hc_init_q4.comp`, `final_hc_collapse_q4.comp` (`grid=(1,1,1)`, Wave-0 Lane-0 `clockRealtimeEXT()` L39 ReBAR poll + direct learned HC readout into `lm_head`, NO extra final RMSNorm), `lm_head_q8_gemv_q4.comp` (`Q8_0_BLK32` planar, `V=248,320`), `lm_head_argmax_topk_q4.comp` (deterministic lowest-`vocab_id` tie-break), `mtp_fusion_norm_q4.comp` (per-stream group-2048 `+1.0` RMSNorm + `fc_embed`/`fc_hidden` chaining), and `gdn_conv_rollback_commit.comp` (`grid=(42,1,1)` 0-ULP rollback).
  - Hardened canonical `k=0..7` GPU MoE summation (`qwen4_types.glslh`, `router_top8_ert_dispatch_q4.comp`, `hc_pre_mix_rebar_merge.comp`, `final_hc_collapse_q4.comp`) and planar `M=1..4` QSA projections (`qsa_rope_kv_nvfp4_append.comp`, eliminating `4*M` dispatch explosion -> `743` dispatches across all `M=1..4`).
  - Implemented `src/gpu/pipelines/decode_graph_pipelines.{h,cpp}` (`CB_HEADLESS_M1`, `CB_HEADLESS_M_VERIFY`, `CB_WAYLAND_B0..B3`, `CB_MTP_DRAFT`, `CB_GDN_ROLLBACK`) with live `VK_KHR_pipeline_executable_properties` ACO ISA auditing across all 29 pipelines.
- **`@systems-io-eng` (40-Layer Runtime, `.kvc` v2, MTP & CLI — `src/runtime/`, `src/io/`, `src/cli/`):**
  - Implemented `src/io/kvc_io.{h,cpp}` (`.kvc` v2 A/B 4 KiB CRC32C 7-section `O_DIRECT` + `READ_FIXED` save/restore), `src/runtime/promo_prefetch.{h,cpp}` (Wayland `HQ-2`-strict native `slab_4p5` promos, `B0` Engram pause, EWMA `>= 85%` prefetch, opt-in `ResSkip`), `src/runtime/decode_scheduler.{h,cpp}` (real `.q4k` 64 MiB streaming weight load, lossless `q_proj` `[Q_h, gate_h]` row de-interleave, canonical `k=0..7` 5c AVX2 CPU MoE summation, honest parallel 5-worker `LOC_DISK_ONLY` evaluation, ping-pong static CBs, live sysfs DPM query & per-bucket telemetry), `src/runtime/mtp_orchestrator.{h,cpp}` (default depth-2 `M=3`, A/B `M=4`, greedy + `Philox-4x32-10`, 0-ULP rollback), and `src/cli/qwen4_cli_main.cpp` (`qwen4_decode`).
- **`@algo-hacker` (Milestone 1D Real-Weight Parity, MTP, `.kvc` v2 & Wayland Tests — `tests/parity/`):**
  - Implemented `test_full_40layer_parity.cpp`, `test_mtp4_and_kvc_v2_parity.cpp`, and `test_wayland_resskip_and_trace.cpp` against real packed `Qwen4-35B-A3B` weights (`/home/marcos/Downloads/qwen4_store/{qwen4_35b_a3b_dual.q4k, qwen4_35b_a3b_q8_0.engram}`).

### 2. Live Silicon Exit Gate & Audit Verification (`marcryzen-llinus`)
- **Compile Gate:** Clean GCC C++20 build (`cmake --build build -j6`) with **`0` warnings under `-Werror`**, banned FP flags hard-guarded, all 30 shaders (1B+1C+1D) passing `glslangValidator` + `spirv-val`.
- **Live ACO ISA Audit (29/29 Pipelines):** `100%` forced `Wave32`, `Spills = (0, 0)`, `Scratch = 0 B`, `HW_REG_SHADER_CYCLES = 0`.
- **Full Live Host CTest `-L 1D` Suite (`ctest --test-dir build --output-on-failure -V -L 1D`):** **`3/3 Passed (100%, 7,338/7,338 checks, 0 failures, 118.57s)`**
  1. `test_full_40layer_parity` (**320/320 PASS**, `71.97s`):
     - Cold GDDR6 `lm_head_q8_gemv_q4` (`515.31 MiB` Q8_0): **`256.72 GB/s`** (`>= 200.0 GB/s`).
     - Real-weight 40-layer coherence (`"The capital of France is"` -> **`" Paris. The capital of Germany is Berlin. The capital of Italy is Rome."`**), `N=10` `0`-ULP repeatability (`10/10`, `memcmp == 0`), `M=3 vs M=1` **`KLD = 0.000000, cos = 1.000000`** across all 4 slices.
     - Real 4-Slice HQ-3 KLD (Hybrid `4.5/3.5-bpw` vs Uniform `4.5-bpw`, `100%` Top-1 match): `prose = 0.046838 (<= 0.055)`, `code = 0.004760 (<= 0.055)`, `math_symbolic = 0.008874 (<= 0.072)`, `long_context_retrieval = 0.019321 (<= 0.072)` — **4/4 PASS**.
     - **Headless `32k` Telemetry (`dispatches = 743`, `disk_miss = 0`, `bnd_cpu = 0`, `wd = (0,0)`, `dyn_alloc = 0`, `vm_swap = 0 KiB`, `majflt = 0`):**
       - `M=1`: **`29.47 tok/s`** | Per-bucket: `gpu = 16.63 ms`, `cpu_moe = 19.53 ms`, `gpu_wait = 16.00 ms`, `engram = 0.44 ms`
       - MTP `M=2`: **`22.19 tok/s`** (`mean_acc = 1.83`, `83.3%`) | `M=3`: **`21.98 tok/s`** (`2.40`, `70.0%`) | `M=4`: **`18.12 tok/s`** (`2.40`, `46.7%`)
     - **Headless `264k` `M=1` Telemetry (`disk_miss = 0`, `bnd_cpu = 0`, `wd = (0,0)`, `dyn_alloc = 0`, `steady_vm_swap_delta = 0 KiB`):**
       - **`26.01 tok/s`** | Per-bucket: `gpu = 15.96 ms`, `cpu_moe = 22.41 ms`, `gpu_wait = 14.70 ms`, `engram = 0.95 ms`
  2. `test_mtp4_and_kvc_v2_parity` (**165/165 PASS**, `28.26s`):
     - `Philox-4x32-10` `15/15` 0-bit exact; `prose` & `code` `M=3`/`M=4` **`10/10` (100%) greedy parity** with real positive MTP acceptance (`33.3%–62.5%`, `mean_acc = 2.00–2.25`); forced `M=4 -> a=1,2,3` at `pos_base=5 (%4=1)` **4-state `0`-ULP (`memcmp == 0`)**; stochastic `M=3` repeatable; `.kvc` v2 (`282.06 MiB`) **4-state + logits `0`-ULP (`max_diff = 0.0e+00`)** + A/B CRC32C recovery PASS.
  3. `test_wayland_resskip_and_trace` (**6,853/6,853 PASS**, `18.30s`):
     - HQ-2 negative guard & `B0` Engram pause PASS; honest parallel 5-worker `LOC_DISK_ONLY` evaluation (`0` silent skips, `first_tok = 11751` `" Paris"`, `resskip_skipped = 395`, `disk_miss = 840`); **`steady_med_block = 9.09 ms`, `steady_peak_block = 10.11 ms` (`<= 12.0 ms` PASS)**, **`16.82 tok/s`**, `hq2_viol = 0`, `vm_swap = 0 KiB`, `.q4rtr` v1 trace valid (`65,408 B`, `CRC32C = 0xcf114ade`).
- **Adversarial Read-Only Audit (`@silicon-redteamer`, #58):** Verified clean build, zero file overlap, 29/29 live ACO ISA, C++ ↔ GLSL ABI parity, real 4-slice HQ-3 KLD, 0-ULP `M>1==M=1` / rollback / `.kvc` v2, honest Wayland `LOC_DISK_ONLY` + `<= 12.0 ms/block` cadence, and intact `/home/marcos/Downloads/qwen4_store/`. Formal verdict: **PASS (0 P0 / 0 P1 findings)**.

---

## Milestone 1F Summary (Slices 1–4 Code Complete — Pending Headless TTY Confirm & `m1f-passed`)

### 1. Scope & Guardrail Compliance
- **Zero GPU Shader or Pipeline Edits:** `git diff m1e-passed -- shaders/ src/gpu/pipelines/` is **completely empty**.
- **Thermal / LACT Safety:** All verification runs keep `lactd` active (`--allow-high --no-require-max-mclk`, `45–56 °C` junction); `profile_peak` without `lactd` is permanently banned.

### 2. Deliverables (Slices 1–4)
- **Slice 1 (Option C-HQ3 Manifest & Dual-Format `UringPool`):** Implemented `src/runtime/ert_manifest.{h,cpp}` (`option_c_hq3_v1` strict validator), `11.09 GiB` 12-slice dual-format `UringPool` (`2,000` `4.5-bpw` + `6,032` `3.5-bpw` RAM slots, `0` disk experts), and HQ-3 exit-boundary (`L38–L39`) `4.5-bpw` RAM residency invariants in `ErtTable::verify_ert_hybrid_invariants()`.
- **Slice 2 (Dual-Format CPU MoE Dispatch & Wayland Ranked RAM):** Wired dual-format `NVFP4_4_5BPW` / `Q3_SYM_E4M3` AVX2 CPU MoE dispatch in `DecodeScheduler`, `ert_manifest_option_c_hq3.json` boot allocation across `HEADLESS_32K`, `HEADLESS_264K`, and `WAYLAND_32K` (`512/512` `L38–L39` resident at `4.5-bpw`, `1.77%` Wayland disk miss rate vs `~45%` unranked).
- **Slice 3 (Submit-Boundary Zero-NVMe RAM↔VRAM TinyLFU Swap):** Implemented deterministic commit-prefix TinyLFU tracking + cadence-clamped `MtpOrchestrator` batching + zero-NVMe `RAM(4.5-bpw) <-> VRAM(4.5-bpw)` PCIe DMA swaps (`K <= 4`, `0` dynamic Vulkan allocs, strict HQ-2/HQ-3 guards, `0-ULP` rollback & `M=2/M=3 == M=1` parity).
- **Slice 4 (`-L 1F` Isolated A/B `>= 50 tok/s` Gate & Oracle Harness Hardening):** Added `tests/parity/test_1f_allocator_and_50tps_gate.cpp` (registered under CTest `-L 1F`), hardened `tools/oracle/q4_oracle_harness.py` with `--inter-trial-sleep` and `--kld-with-engram` (plus expanded 13-suite `self-test`), and updated docs.

### 3. Verified Live Headless `264k` `M=2` & Full 5-Slice `ALL5` KLD Results
- **Baseline (`m1e_passed`, `oracle_baseline_m1e_m2.json`, LACT-cooled):** `40.50 tok/s` (`CV = 0.26%`, `READY_FOR_SWARM`), `avg_step_ms = 38.71 ms`, `pure_gpu_ms = 15.70 ms`, `gpu_wait_ms = 22.85 ms`, `interior_vram_hit = 12.17%`.
- **Option C-HQ3 Static (`ert_manifest_option_c_hq3.json`, `ram_4p5_budget = 2000`, `11.09 GiB` RAM pool):**
  - Headless `264k` `M=2` median **`57.15 tok/s`** (`57.42` peak, **`+41.1%`** vs `m1e_passed`), `gpu_wait_ms = 9.11 ms` (`-13.74 ms`), `interior_vram_hit = 58.95%`, `0` disk misses, `0` swap, `hygiene_all_ok = true`.
- **Full 5-Slice `ALL5` KLD (`N = 1,213`, Engram ON, vs `bf16_ref.q4logits`):**

| Config | Mean KLD (`± 95% CI`) | `p99` KLD | `max` KLD | `Top-1%` | `in_dist` KLD | `ood` KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1e_passed` (Unranked) | `0.15298` | `1.367` | `3.354` | `85.16%` | — | — |
| **Option C-HQ3 Static** | **`0.12885 ± 0.00703`** (`-15.8%`) | **`1.18571`** (`-0.181`) | **`3.0650`** (`-0.289`) | **`86.73%`** (`+1.57 pp`) | **`0.0929`** | **`0.1551`** |

### 4. `[PENDING HEADLESS TTY CONFIRM]`
- **Final `LFU ON` Headless `264k` `M=2` `tok/s`:** `[PENDING HEADLESS TTY CONFIRM]`
- **Direct `D_KL(Uniform_4p5 || Hybrid_OptC_HQ3)` (`<= 0.015` gate):** `[PENDING HEADLESS TTY CONFIRM]`
- **`oracle_baseline_m1f_m2.json` `CONFIRMED_PROMOTE` SHA-256 & git tag `m1f-passed`:** `[PENDING HEADLESS TTY CONFIRM]`

---

## Milestone 1G Summary (Slices 1–4 Code Complete — Pending Headless TTY Confirm & `m1g-passed`)

### 1. Deliverables (Slices 1–4)
- **Slice 1 (AVX2 `vpmaddubsw` CPU MoE — `Q8_0_BLK16`):** Implemented `avx2_nvfp4_expert_swiglu_i8` and `avx2_cold3p5_expert_swiglu_i8` (`MC ∈ {1, 2, 3}`, `M=4` `0-ULP` FP32 fallback, strict `0-ULP` cross-batch `memcmp == 0` across all 7 `token_mask` subsets). Verified `65.11 tok/s` median `HL 264k M=2` on legacy NVFP4 `.q4k` (`ALL5` KLD `0.12619`).
- **Slice 2 (Planar `Q8_0_BLK32` Dense GPU Stack & Dual-Dtype Dispatch):** Implemented `q8_unpack.glslh` and 5 planar Q8 compute shaders (`dense_q8_gemv`, `gdn_inproj_q8`, `qsa_qkv_idx_q8`, `shared_expert_q8_gate_up_swiglu_q4`, `shared_expert_q8_down_proj_q4`) across `SPEC_M ∈ {0, 1, 2, 3}`, additive `ROUTER_DISP_FLAG_SHARED_Q8_SEPARATE`, automatic per-tensor dual-dtype dispatch in `DecodeGraphPipelines` & `DecodeScheduler`, and `test_1g_dense_q8_gpu_parity` (`-L 1G`).
- **Slice 3 (`--dense-q8` + `4/6+MSE` Slab Packing & Non-Destructive Repack):** Added opt-in 9-pt bimodal `4/6+MSE` (`NVFP4_4_5BPW`, `-20.30%` MSE) and 7-pt MSE (`Q3_SYM_E4M3`, `-14.37%` MSE) scale search in `tools/q4_packer/`, raised `kPinnedStaticMaxBytes` to `2,560 MiB`, and packed `/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dense8_4o6.q4k` (`32.518 GiB`, `PINNED_STATIC = 2,377.21 MiB`, `MTP_HEAD = 462.54 MiB`, `nocow=1`, `q4_inspect` PASS).
- **Slice 4 (Fused `hc_wup_combine_q8`, `M=1` VRAM/GTT Fix, `MC=1..3` 0-ULP Audit, `--candidate-model` Oracle & `-L 1G` Gate):**
  - Fixed Headless `M=1` (`has_mtp == false`) VRAM/GTT overcommit in `DecodeScheduler::init()` (exact `mtp_vram_budget`, `32 MiB` scratch budget, `640 MiB` Dense8 TTM reserve, `[qwen4_vram]` boot breakdown).
  - Implemented fused `shaders/decode/hc_wup_combine_q8.comp` (`SPEC_M ∈ {0..3}`, `64 VGPR / 16 waves / 0 B LDS / 0 spills / 0 cyc`, `cos = 1.0000000`, `max_abs <= 3.58e-7`), dropping Dense8 `dispatches_per_step` from **`764 → 683`** (`-81` serial barriers).
  - Added `--candidate-model` support + 14th `self-test` suite to `tools/oracle/q4_oracle_harness.py` and added `tests/parity/test_1g_dense8_50tps_gate.cpp` under CTest `-L 1G`.

### 2. Verified Full 5-Slice `ALL5` KLD (`N = 1,213`, `HL 264k`, Engram ON, `--cpu-moe-int8`)
- **`qwen4_35b_a3b_dense8_4o6.q4k` (`17.80 GiB` trunk):** Mean KLD **`0.06351 ± 0.00438`** (`-50.7%` vs. `m1f` `0.12885`), **`HQ-3 PASS`**, `in_dist = 0.0522` (`<= 0.055`), `ood = 0.0718` (`<= 0.072`), `Top-1 = 89.28%` (`+2.55 pp`), `p95 = 0.2468`, `p99 = 0.5449`.

### 3. `[PENDING HEADLESS TTY CONFIRM]`
- **Final `ctest -V -L 1G` (`HL 264k` Phase 2 `M=1/M=2/M=3` A/B) & `oracle_baseline_m1g_m2.json` `CONFIRMED_PROMOTE` + git tag `m1g-passed`:** Completed (`m1g-passed`).

---

## Phase 2A Summary (Slices 1–4B Code Complete — Pending Headless TTY 264k Gate & Tag `p2a-passed`)

### 1. Deliverables (Slices 1–4B)
- **Slice 1 (Core Prefill Kernels & Cold-GDDR6 Gate):** Promoted `prefill_{q8,nvfp4,q3}_wmma.comp` (`M64/M32`, `STRIDE_U32=18`, `E_lds` aliased to `9.00/7.00 KiB` LDS, `8–12` waves/SIMD), `gdn_conv1d_prefill.comp`, `gdn_prefill_wy32.comp` (`C=32` FP32 WY, `0` NaN under extreme decay `alpha ∈ [1e-4, 0.99999]`), `hc_prefill_ops.comp`, `ple_prefill_gate_conv.comp` (`dilation=3`), `PrefillPipelines`, and `test_2a_prefill_core_kernels` (`-L 2A`).
- **Slice 2 (QSA Long-Prefill Stack & Unaliased `264k` Gate):** Implemented `qsa_rope_kv_nvfp4_prefill.comp` (`0`-byte diff vs. decode KV/Idx pages + tail handoff), `qsa_indexer_prefill_{score_hist,top512}.comp`, `qsa_sparse_prefill_nvfp4.comp` (unconditional `0..3` partial tail), `qsa_gate_apply_prefill.comp`, verbatim `prefill_fa2_hd256.comp` (`<= 2,048`) wiring, and `test_2a_qsa_prefill_parity` (`-L 2A`, unaliased `153.3 MiB` `264k` cold-GDDR6 pool).
- **Slice 3 (40-Layer Chunked Prefill Orchestrator & `.kvc v2` Parity):** Implemented `EngramReader::fetch_chunk`, `PrefillOrchestrator` (`B_chunk = 2,048`, transient VRAM tail-slot borrow + sequential `.q4k` `slab_4p5` restore with `0 B` extra host DDR4 & `0` dynamic `vkAllocateMemory`), `qwen4_decode --prefill-fast`, and `test_2a_40layer_prefill_parity` (`-L 2A`, `KLD = 4.55e-4`, `16/16` `M=1`/`M=2` match, `0-ULP` `.kvc v2` restore, `WL32k <= 13.1 ms` TDR).
- **Slice 4A & 4B (Non-MoE Tax Fix, Async QD=64 Engram, Bank-Conflict-Free GDN WY-32, Fused Post-HC, Deep `~189 MiB` Elastic-Safe SDMA Prefetch Ring & `264k` Exit Gate):**
  - Upgraded `prefill_fp16_gemm.comp` to Wave32 FP16 WMMA (`80` VGPR, `12` waves, `7.00 KiB` LDS, `v_wmma = 4`; Router `3.09 ms → 0.25 ms`), added `prefill_q8_wmma_m32` for `N <= 256` (`W_down` `-31%`), fused `GATHER_X` + `SCATTER_ADD` into `NVFP4`/`Q3` WMMA (`moe_gpu` `-43%`), and eliminated `X_IS_FP32` across `hc_mixed`, `hc_z256`, and `mixed_moe` (FP16 `8 MiB` IC-resident).
  - **Slice 4B Speed Pass:**
    - **Async Next-Chunk Engram (`engram_io.cpp`, `prefill_orchestrator.cpp`):** Added thread-local QD=64 `io_uring` (`SINGLE_ISSUER | COOP_TASKRUN`, `0 B` mlock) in `EngramReader::fetch_chunk()` for background workers; overlapped Chunk `0` behind `L0` and Chunk `c+1` behind `L1..39` with double-buffered `engram_chunk_f32[2]`; verified bit-exact `memcmp == 0` parity across `seq_len = 2,307` and `4,096` (including `EOS = 248044` chunk-boundary resets) and logged `engram_wait_ms`.
    - **GDN WY-32 & Fused Post-HC (`gdn_prefill_wy32.comp`, `hc_prefill_ops.comp`, `push_constants_2a.h`):** Padded `s_k` and `s_ut` to bank-conflict-free stride `33` (`21.00 KiB` LDS, `64` VGPR, `16` waves, `(0,0)` spills), hoisted `exp(cum_g[31] - cum_g[j])` (`32,768 → 32` `exp`s/chunk), and fused `post_hc` `ADD_MIXER | NORM_AND_INJ` (`inj_out_addr` + register-resident `xv_reg[8]`), reclaiming `gdn_prefill_wy32` `-28.7%` (`13.08 → 9.32 ms` at `B=2048` WL32k; `9.43 → 7.95 ms` isolated) and `L00 GDN` `-9.61 ms/L` (`51.25 → 41.64 ms`).
    - **Deep `~189 MiB` Elastic-Safe Cold-Expert Prefetch Ring (`prefill_orchestrator.{h,cpp}`):** Expanded Headless (`B >= 1,024`) cold-expert staging to `14` wave-banks × `8` slots (`112` slots = `189.4 MiB`, dynamically capped below active KV watermark with strict `overlap == 0` guard and `L0–L1 PINNED` protection), 4-bank GTT (`<= 11 MiB`/wave, 2T cached `memcpy`) + 4-bank compute/SDMA CB pipelining streaming up to `12` waves behind GDN/QSA, and fast RAM-backed DMA restore for borrowed Elastic `ram_4p5` shadow slots.
  - Exposed dedicated SDMA transfer queue (`sdma_qf = 3` under `RADV_EXPERIMENTAL=transfer_queue` / `~/.drirc` `radv_enable_transfer_queue="true"`, graceful fallback when absent) + Vulkan 1.2 timeline semaphores, and added `tests/parity/test_2a_264k_prefill_gate.cpp` (`-L 2A_LONG`) for `4k / 32k / 264k` prefill + `.kvc v2` `0-ULP` restore + 16-step `M=2` steady-state verification.

### 2. `[PENDING HEADLESS TTY SIGN-OFF]`
- **Final Headless TTY (`radv_enable_transfer_queue=true`) `test_2a_40layer_prefill_parity --force-hl264 --strict-tdr`, `test_2a_264k_prefill_gate --full-264k`, post-prefill `qwen4_decode` sanity, & git tag `p2a-passed`:** `[PENDING HEADLESS TTY SIGN-OFF]`

## Decode Slice 11B — desktop validation complete, TTY pending

- Implemented independent RAM shadows, moving native prefill suffix, stall-weighted placement, adaptive effective-depth accounting and fixed-token replay. Server default is 1,024 native RAM slots.
- Desktop 2B_CPU, guarded 1G, filtered 2A, 1A, 1B and Slice A passed. All paired M4 shaders were rejected. See [measurements and caveats](docs/DECODE_SLICE_11B.md).
- After graphical logout run `bash docs/verify_slice11b.sh` from a physical TTY. Full-model determinism, restore reads, memory pressure, quality and speed remain open.

## Decode Slice 12 — desktop results, staggered execution blocked

- Implemented exit-growth and Q3 eviction guards, committed OpenCode trace capture, deterministic manifest ranking, exact compact stochastic sampling and M3/M4 indexer reuse. See [Slice 12](docs/DECODE_SLICE_12.md).
- Desktop 2B_CPU, guarded 1G, filtered 2A, 1A, 1B and Slices A/B passed. M2 indexer reuse missed the latency gate. Top-64 latency varied above 35 µs. Independent M4 halves changed expert arithmetic, so execution stays synchronous.
- December 24, 2026. The 512-budget TTY checks ran. Live quality failed on both repetition and isolated Rust code corruption. The 2000/1024 reference sequence remains pending.
