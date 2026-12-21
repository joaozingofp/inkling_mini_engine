# BATTLE-1E Empirical Silicon Investigation Report (`marcryzen-llinus`)

> **Date:** 2026-12-09
> **Hardware:** AMD Radeon RX 7600 (`gfx1102`, Mesa 26.3.1 RADV ACO, Vulkan 1.4.363) + AMD Ryzen 5 5600X (6C/12T Zen 3, 15,922 MiB DDR4) + CachyOS Linux
> **Scope:** Gate-0.8D-grade empirical silicon foundation for Milestones **1E (Compute/MTP/Dispatch)** and **1F (Option C-HQ3 Allocator + LFU)**, resolving `BATTLE-1E-00`.
> **Production Tree Status:** `git diff -- src/ shaders/ include/` is **empty**; all standalone probes live under `phase0/battle_1e/`.

---

## 0. Live Hardware Environment Snapshot (Pre-Probe)

- `power_dpm_force_performance_level`: `auto` (sysfs root-owned; SCLK observed `764–1949 MHz` active, MCLK `96 MHz` idle / boosts under load)
- `scaling_governor`: `powersave` (CPU1 active frequency `3.64–4.79 GHz` under load)
- `free -m`: `15,922 MiB` total, `5,408 MiB` used, `4,144 MiB` free, `5,688 MiB` buff/cache, **`10,513 MiB` available**
- `/proc/meminfo`: `SwapTotal = 16,304,124 KiB`, `SwapFree = 16,070,488 KiB`, `HugePages_Total = 0`, `HugePages_Free = 0`

---

## 1. Probe 1E-01 — Full `M=1..4` Per-Bucket & GPU Timestamp Breakdown

**Binary:** `phase0/battle_1e/probe_1e01_breakdown.cpp` (real weights `qwen4_35b_a3b_dual.q4k` + `qwen4_35b_a3b_q8_0.engram`, `>= 64` steady-state tokens after 4 warmup tokens).

### 1.1 Static CB Audit & Per-Step Recording Cost (`1E-01.2`)
Direct code inspection of `src/runtime/decode_scheduler.cpp` (lines 1767–1965) confirms **NONE** of the command buffer templates are replaying pre-recorded static CBs yet — all of them call `vkResetCommandBuffer` + `vkBeginCommandBuffer(ONE_TIME_SUBMIT_BIT)` + `record_*()` + `vkEndCommandBuffer` on every step:

| Template | `M` | Dispatches | Measured Record Cost (`ms/step`) |
| :--- | :---: | :---: | :---: |
| `CB_HEADLESS_M1` | 1 | 743 | `0.1729–0.2467 ms` |
| `CB_HEADLESS_M_VERIFY` | 2 | 743 | `0.1353–0.1482 ms` |
| `CB_HEADLESS_M_VERIFY` | 3 | 743 | `0.1110–0.1124 ms` |
| `CB_HEADLESS_M_VERIFY` | 4 | 743 | `0.1107–0.1110 ms` |
| `CB_MTP_DRAFT` | 1 | 33 | `0.0049–0.0054 ms` |
| `CB_GDN_ROLLBACK` | 1 | 2 | `0.0004–0.0006 ms` |

**Finding:** Static CB replay will save **`0.11–0.25 ms/step`** — worthwhile hygiene, but NOT a multi-millisecond win.

### 1.2 Host Per-Phase Round Breakdown (`1E-01.1`, Unranked ERT)

| Profile | Prompt | `M` | `total_ms` | `draft_ms` | `verify_ms` | `gpu_ms` | `cpu_moe_ms` | `gpu_wait_ms` | `engram_ms` | `rb_ms` | `mean_acc` (`%`) | `misses/rnd` | `eff_tok_s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HL_32K** | prose | 1 | 35.98 | 0.00 | 35.98 | 16.06 | 19.85 | 15.82 | 0.08 | 0.00 | 1.00 (100.0%) | 245.3 | **27.79** |
| **HL_32K** | code | 1 | 34.76 | 0.00 | 34.76 | 15.90 | 18.79 | 14.91 | 0.82 | 0.00 | 1.00 (100.0%) | 239.6 | **28.77** |
| **HL_32K** | prose | 2 | 57.88 | 3.40 | 54.43 | 24.92 | 29.45 | 24.67 | 0.10 | 0.04 | 1.97 (97.0%) | 490.2 | **34.03** |
| **HL_32K** | code | 2 | 59.21 | 3.48 | 55.52 | 25.37 | 30.09 | 24.67 | 0.54 | 0.21 | 1.86 (85.7%) | 480.2 | **31.37** |
| **HL_32K** | prose | 3 | 80.60 | 6.27 | 73.67 | 33.82 | 39.78 | 33.52 | 0.14 | 0.65 | 2.56 (78.0%) | 736.9 | **31.76** |
| **HL_32K** | code | 3 | 80.34 | 5.92 | 73.45 | 34.22 | 39.16 | 33.08 | 0.99 | 0.98 | 2.17 (58.3%) | 720.7 | **26.97** |
| **HL_32K** | prose | 4 | 100.26 | 8.64 | 90.56 | 45.22 | 45.27 | 43.68 | 1.41 | 1.06 | 2.64 (54.7%) | 981.1 | **26.33** |
| **HL_32K** | code | 4 | 102.70 | 8.40 | 93.04 | 46.37 | 46.60 | 43.30 | 2.93 | 1.26 | 2.17 (38.9%) | 959.8 | **21.10** |
| **HL_264K** | prose | 1 | 37.54 | 0.00 | 37.54 | 15.09 | 22.38 | 14.91 | 0.01 | 0.00 | 1.00 (100.0%) | 268.8 | **26.64** |
| **HL_264K** | code | 1 | 37.13 | 0.00 | 37.13 | 16.11 | 20.94 | 14.47 | 1.47 | 0.00 | 1.00 (100.0%) | 265.3 | **26.93** |
| **HL_264K** | prose | 2 | 60.51 | 2.83 | 57.65 | 22.77 | 34.81 | 22.55 | 0.07 | 0.02 | 1.97 (97.0%) | 537.5 | **32.55** |
| **HL_264K** | code | 2 | 77.00 | 4.52 | 71.81 | 29.36 | 42.37 | 22.32 | 3.62 | 0.67 | 1.52 (52.4%) | 530.8 | **19.79** |
| **HL_264K** | prose | 3 | 86.93 | 5.55 | 81.06 | 32.04 | 48.94 | 30.96 | 0.89 | 0.31 | 2.56 (78.0%) | 806.0 | **29.45** |
| **HL_264K** | code | 3 | 118.15 | 12.02 | 105.20 | 37.63 | 67.50 | 31.97 | 5.09 | 0.92 | 1.73 (36.5%) | 795.3 | **14.64** |
| **HL_264K** | prose | 4 | 97.23 | 8.13 | 89.05 | 41.09 | 47.89 | 40.86 | 0.06 | 0.05 | 3.94 (98.0%) | 1074.8 | **40.54** |

### 1.3 Resolution of `BATTLE-1E-00` (`17.09 ms` vs `22.41 ms` `cpu_moe` Discrepancy)
1. **Miss-count difference (Primary cause between `17.09 ms` and `22.38 ms`):** In `ctest_last2.md`, the 13-step short run had `237.8 misses/step` (`~71.9 µs/miss` → `17.09 ms`), whereas steady-state 64-token `HL_264K` prose has **`268.8 misses/step`** (`83.2 µs/miss` → **`22.38 ms`**, matching `PROGRESS.md`'s `22.41 ms` to `0.03 ms`!).
2. **Swap / memory-pressure cliff on 16 GiB RAM:** When `HL_264K` (~10.8 GiB resident) runs while desktop/background processes hold `~5.4 GiB`, the kernel pushes `~1.0 GiB` into swap (`VmSwap = 1,015,360 KiB`, `majflt_d = 284–333`), spiking `cpu_moe` to **`46.02–50.01 ms`** (`171–186 µs/miss`, `14.96–15.90 tok/s`) and tripping `REBAR_WD_ENGRAM_TIMEOUT` under `M=4` code. Headless `264k` requires clean TTY with `>= 11.5 GiB` free RAM (`VmSwap == 0`).

### 1.4 Hardware `vkCmdWriteTimestamp` Stage Breakdown (`1E-01.4`, `M=1` vs `M=2`, 743 Dispatches)

| Pipeline | Count | `M=1` Total (µs) | `M=1` Avg (µs) | `M=2` Total (µs) | `M=2` Avg (µs) | `M=2 / M=1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `decode_indirect_setup_q4` | 1 | 2.94 | 2.94 | 2.78 | 2.78 | 0.95× |
| `embed_hc_init_q4` | 1 | 2.82 | 2.82 | 3.38 | 3.38 | 1.20× |
| `engram_l1_poll_wait` | 1 | 2.57 | 2.57 | 2.58 | 2.58 | 1.00× |
| `engram_l1_gate_conv_fuse` | 1 | 115.26 | 115.26 | 176.06 | 176.06 | 1.53× |
| `dense_nvfp4_gemv` | 273 | **8,429.92** | 30.88 | **11,420.74** | 41.83 | **1.355×** |
| `gdn_inproj_nvfp4` | 30 | **2,329.26** | 77.64 | **3,064.67** | 102.16 | **1.316×** |
| `gdn_conv1d_silu_l2norm` | 30 | 77.06 | 2.57 | 98.96 | 3.30 | 1.28× |
| `gated_deltanet_decode` | 30 | 442.54 | 14.75 | 508.80 | 16.96 | 1.15× |
| `qsa_rope_kv_nvfp4_append` | 10 | 232.51 | 23.25 | 315.27 | 31.53 | 1.36× |
| `qsa_indexer_score_hist` | 10 | 30.63 | 3.06 | 39.41 | 3.94 | 1.29× |
| `qsa_indexer_top512_select` | 10 | 23.85 | 2.38 | 24.56 | 2.46 | 1.03× |
| `qsa_sparse_attn_nvfp4` | 10 | 24.54 | 2.45 | 29.79 | 2.98 | 1.21× |
| `qsa_splitk_lse_reduce` | 10 | 29.86 | 2.99 | 34.59 | 3.46 | 1.16× |
| `router_fp16_gemv_q4` | 40 | 403.78 | 10.09 | 685.44 | 17.14 | 1.70× |
| `router_top8_ert_dispatch_main` | 40 | 381.93 | 9.55 | 638.07 | 15.95 | 1.67× |
| `moe_nvfp4_gate_up_swiglu_q4` | 40 | 1,072.45 | 26.81 | 1,635.14 | 40.88 | 1.52× |
| `moe_nvfp4_down_proj_q4` | 40 | 584.69 | 14.62 | 903.78 | 22.59 | 1.55× |
| `hc_post_mixer_pre_moe` (`grid=1`) | 80 | **1,409.10** | 17.61 | **2,217.05** | 27.71 | **1.57×** |
| `hc_pre_mix_rebar_merge` (incl. CPU poll) | 81 | 19,257.64 | 237.75 | 28,912.29 | 356.94 | 1.50× |
| `final_hc_collapse_q4` | 2 | 30.70 | 15.35 | 64.90 | 32.45 | 2.11× |
| `lm_head_q8_gemv_q4` | 1 | **2,100.40** | 2,100.40 | **4,241.98** | 4,241.98 | **2.020×** |
| `lm_head_argmax_topk_q4` | 2 | 10.42 | 5.21 | 14.91 | 7.46 | 1.43× |
| **Total GPU Span** | **743** | **33,800 µs** | — | **50,784 µs** | — | **1.502×** |

---

## 2. Probe 1E-02 — Live `gfx1102` Barrier, `1`-CU Wrapper & Split-Projection Micro-Probe

**Binary:** `phase0/battle_1e/probe_1e02_dispatch_tax.cpp` (`0` spills, `16` waves/SIMD, `HW_REG_SHADER_CYCLES=0`).

1. **Barrier Tax (`N=600`):**
   - `600` dispatches NO barrier: `30.34 µs` (`0.051 µs/dispatch`)
   - `600` dispatches WITH `VkMemoryBarrier2`: `772.91 µs` (`1.288 µs/dispatch`)
   - **Net barrier tax: `1.238 µs/barrier`** (`142` fewer barriers `743 → 601` = **`0.176 ms/step`**).
2. **HC `grid=(1,1,1)` vs Multi-WG + Collapse (`162 → 81`):**
   - `162× grid=(1,1,1)` [current]: **`1.392 ms/step`**
   - `162× grid=(16,1,1)`: `0.176 ms/step` (**saved `1.216 ms`**)
   - `162× grid=(32,1,1)`: `0.134 ms/step` (**saved `1.258 ms`**)
   - `81× grid=(32,1,1)` [fused]: `0.067 ms/step` (**saved `1.325 ms/step`**!)
3. **GDN `in_proj_z` Fold (`30×`, cold GDDR6):**
   - `30×` separate (`8192 + 4096`): `3.764 ms` (`125.45 µs/L`)
   - `30×` fused (`12288`, separate `tensor_scale_z`): `3.282 ms` (`109.40 µs/L`)
   - **Saved: `0.482 ms/step`** (`16.05 µs/L`).
4. **QSA `4*M` Merge (`10×`, cold GDDR6):**
   - `M=1`: `1.056 ms → 0.877 ms` (**saved `0.179 ms/step`**)
   - `M=2`: `1.806 ms → 1.518 ms` (**saved `0.288 ms/step`**)
   - `M=3`: `2.562 ms → 2.141 ms` (**saved `0.421 ms/step`**)

**Total Recoverable from `743/823 → 601` Dispatch Collapse + Multi-WG HC:**
- **`M=1`: `1.325 + 0.482 + 0.179 = 1.986 ms/step`** (of which `~0.176 ms` is pure barrier tax and `1.325 ms` is the `1`-CU HC wrapper bottleneck).
- **`M=2`: `~2.10–2.80 ms/step`** (HC wrapper alone was `2.217 ms` at `M=2`).

---

## 3. Probe 1E-03 — Standalone `SPEC_M ∈ {1, 2, 3}` Tiny-GEMM ACO Micro-Gate

**Binary:** `phase0/battle_1e/probe_1e03_spec_m.cpp` (live Mesa 26.3.1 RADV ACO).

| Kernel | `SPEC_M` | VGPR | SGPR | LDS | Spills | Scratch | Waves | Latency (ms) | Eff. GB/s | `T(M)/T(1)` | Max Diff vs `M=1` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lm_head_q8`** (`515.3 MiB`) | 1 | 64 | 11 | 0 B | (0,0) | 0 B | 16 | 5.027 | 107.48 | 1.000× | `0.0e+00` | **PASS** |
| **`lm_head_q8`** (`515.3 MiB`) | 2 | 64 | 11 | 0 B | (0,0) | 0 B | 16 | 5.399 | 100.09 | **1.074×** | `0.0e+00` | **PASS** |
| **`lm_head_q8`** (`515.3 MiB`) | 3 | 64 | 11 | 0 B | (0,0) | 0 B | 16 | 6.357 | 85.00 | **1.265×** | `0.0e+00` | **PASS** |
| **`dense_nvfp4`** (`108 MiB`) | 1 | 64 | 16 | 0 B | (0,0) | 0 B | 16 | 0.763 | 148.37 | 1.000× | `0.0e+00` | **PASS** |
| **`dense_nvfp4`** (`108 MiB`) | 2 | 64 | 17 | 0 B | (0,0) | 0 B | 16 | 1.085 | 104.34 | **1.422×** | `0.0e+00` | **PASS** |
| **`dense_nvfp4`** (`108 MiB`) | 3 | 64 | 17 | 0 B | (0,0) | 0 B | 16 | 1.512 | 74.91 | **1.981×** | `0.0e+00` | **PASS** |
| **`moe_nvfp4`** (`168E, 297 MiB`) | 1 | 64/64 | 19/19 | 0 B | (0,0) | 0 B | 16/16 | 3.121 | 95.25 | 1.000× | — | **PASS** |
| **`moe_nvfp4`** (`168E, 297 MiB`) | 2 | 64/64 | 22/23 | 0 B | (0,0) | 0 B | 16/16 | 3.653 | 81.38 | **1.171×** | — | **PASS** |
| **`moe_nvfp4`** (`168E, 297 MiB`) | 3 | 64/64 | 25/25 | 0 B | (0,0) | 0 B | 16/16 | 4.250 | 69.95 | **1.362×** | — | **PASS** |

**Hard Verdict for `SPEC_M=2` and `SPEC_M=3`:** **PASS** — `0` VGPR/SGPR spills, `0 B` scratch, `64` VGPRs, `16` waves/SIMD, `0`-ULP exact parity (`max_abs_diff == 0.0`). On `lm_head_q8` alone, `SPEC_M=2` cuts `M=2` latency from `2.020×` (`4.24 ms`) to `1.074×` (`~2.26 ms`), saving **`~1.98 ms/round`**.

---

## 4. Probe 1E-04 — Real 40-Layer Multi-Miss CPU Burst Replay

**Binary:** `phase0/battle_1e/probe_1e04_cpu_replay.cpp` (256 consecutive real tokens from `multi_domain_routing.q4rtr`, 5-core No-SMT AVX2 `WorkerPool`, cold `434 MiB` arenas, `majflt = 0`).

| Config | `M` | `unique_misses/rnd` | `4.5-bpw` / `3.5-bpw` | `cpu_moe_ms/rnd` | `µs/miss` | `M_e=1 / 2 / 3 / 4` (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unranked 1E** (`3.5-bpw` RAM) | 1 | 249.3 | 0.0 / 249.3 | **19.51 ms** | 78.26 | 78.2 / — / — / — |
| **Unranked 1E** (`3.5-bpw` RAM) | 2 | 391.4 | 0.0 / 391.4 | **31.82 ms** | 81.30 | 78.9 / 87.4 / — / — |
| **Unranked 1E** (`3.5-bpw` RAM) | 3 | 516.4 | 0.0 / 516.4 | **42.84 ms** | 82.95 | 79.1 / 87.3 / 96.7 / — |
| **Unranked 1E** (`3.5-bpw` RAM) | 4 | 620.8 | 0.0 / 620.8 | **53.23 ms** | 85.74 | 80.2 / 89.0 / 98.8 / 107.1 |
| **OptC-HQ3 1F** (`3.5-bpw` RAM) | 1 | 181.3 | 0.0 / 181.3 | **14.84 ms** | 81.89 | 81.8 / — / — / — |
| **OptC-HQ3 1F** (`3.5-bpw` RAM) | 2 | 295.7 | 0.0 / 295.7 | **24.60 ms** | 83.22 | 81.2 / 89.9 / — / — |
| **OptC-HQ3 1F** (`3.5-bpw` RAM) | 3 | 399.3 | 0.0 / 399.3 | **33.67 ms** | 84.32 | 81.3 / 88.9 / 99.3 / — |
| **OptC-HQ3 1F** (`3.5-bpw` RAM) | 4 | 487.8 | 0.0 / 487.8 | **41.49 ms** | 85.07 | 80.6 / 89.4 / 99.2 / 107.9 |
| **OptC-HQ3 1F** (`2k 4.5 + 6k 3.5`) | 1 | 181.3 | 22.3 / 158.9 | **14.47 ms** | 79.82 | 79.8 / — / — / — |
| **OptC-HQ3 1F** (`2k 4.5 + 6k 3.5`) | 2 | 295.7 | 39.0 / 256.7 | **24.38 ms** | 82.44 | 80.3 / 89.4 / — / — |
| **OptC-HQ3 1F** (`2k 4.5 + 6k 3.5`) | 3 | 399.3 | 54.8 / 344.5 | **33.33 ms** | 83.48 | 80.3 / 88.8 / 97.9 / — |
| **OptC-HQ3 1F** (`2k 4.5 + 6k 3.5`) | 4 | 487.8 | 69.4 / 418.4 | **41.20 ms** | 84.47 | 79.9 / 88.6 / 100.3 / 107.1 |

**Key Findings:**
1. **Zero DDR4 bandwidth tax from `2,000` `4.5-bpw` RAM slots:** Mixed `2k 4.5-bpw + 6k 3.5-bpw` is **`-0.22` to `-0.37 ms` faster** than pure `3.5-bpw` RAM (within noise; simpler NVFP4 unpack offsets the `+28%` slot size).
2. **Option C-HQ3 CPU MoE Savings:** **`-5.04 ms/step`** at `M=1` (`19.51 → 14.47 ms`) and **`-7.44 ms/round`** at `M=2` (`31.82 → 24.38 ms`).

---

## 5. Silicon-Anchored Gate Recommendation (Binding Answers)

### Q1. Exact Physically Achievable `M=1`, `M=2`, `M=3` Gates for **Milestone 1E** (Unranked `264k`)
Combining current `HL_264K` baseline (`gpu = 15.6 ms`, `cpu_moe = 21.0–22.4 ms`, `total = 37.3 ms` @ `M=1`) with measured 1E savings (`-1.99 ms` dispatch collapse + multi-WG HC, `-0.18 ms` static CB, `-1.98 ms` `SPEC_M=2` `lm_head_q8`, `-0.8 ms` `SPEC_M=2` `moe_nvfp4`):
- **`M=1` (Unranked `264k`):** `gpu ≈ 13.4 ms`, `cpu_moe ≈ 19.5–22.4 ms` → `total ≈ 33.0–35.8 ms` → **`27.9–30.3 tok/s`** (**Recommended Gate: `>= 28.0 tok/s`**).
- **`M=2` (Unranked `264k`):** `draft ≈ 2.8 ms`, `verify_gpu ≈ 18.5 ms`, `verify_cpu ≈ 31.8–34.8 ms` → `total ≈ 53.1–56.1 ms/round`. At realistic `mean_acc = 1.85–1.95` → **`33.0–36.7 tok/s`** (**Recommended Gate: `>= 32.0 tok/s`** — **YES, `M=2` IS net-positive over `M=1` even before 1F**, but **cannot reach `40.0 tok/s` on unranked ERT** because `cpu_moe` alone is `31.8–34.8 ms`!).
- **`M=3` (Unranked `264k`):** `total ≈ 75–80 ms/round`, `mean_acc = 2.2–2.55` → **`28.0–33.5 tok/s`** (dominated by `M=2` on unranked ERT; **do NOT gate `M=3 > M=2` before 1F**).
- **Ordering Recommendation:** `1E` (`M=2` + `SPEC_M=2` + multi-WG HC + dispatch collapse) is net-positive on its own (`+15–20%`), **OR** running **1F Option C-HQ3 first** immediately drops `cpu_moe` by `-5.0 to -7.4 ms` and unlocks `> 40 tok/s` once combined with 1E.

### Q2. Exact Physically Achievable `M=1` and `M=2` Gates for **Milestone 1F** (Option C-HQ3 + LFU on `264k`)
With Option C-HQ3 (`-5.04 ms` `M=1` / `-7.44 ms` `M=2` CPU MoE, `0 ms` `4.5-bpw` RAM tax) + 1E GPU optimizations:
- **`M=1` (Option C-HQ3 `264k`):** `gpu ≈ 13.4 ms`, `cpu_moe ≈ 14.5 ms` → `total ≈ 27.9 ms` → **`35.8 tok/s`** (**Recommended Gate: `>= 34.0 tok/s`**).
- **`M=2` (Option C-HQ3 `264k`):** `draft ≈ 2.8 ms`, `verify_gpu ≈ 18.5 ms`, `verify_cpu ≈ 24.4 ms` → `total ≈ 45.7 ms/round`. At `mean_acc = 1.85–1.95` → **`40.5–42.7 tok/s`** (**Recommended Gate: `>= 40.0 tok/s`** — **`40.0 tok/s` IS physically achievable on `264k`, strictly requiring BOTH 1E + 1F!**).

### Q3. Clean Tree Verification
- `git diff -- src/ shaders/ include/` is **empty**.
- `ctest -L 1D` remains untouched.
