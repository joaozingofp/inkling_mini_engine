# Battle #7 — Round 1 Position Brief (`@kernel-architect`)

> **Silicon Anchor:** All bandwidths, latencies, and crossover bounds below use live measured telemetry from `EMPIRICAL_BASELINE.md` (`251–255 GB/s` GDDR6 streaming ceiling [`190–217 GB/s` 75%–85% target], `933–944 GB/s` 32 MB IC, `1,770 GB/s` L2, `14.21 GB/s` PCIe 4.0 x8 H2D [`350.3 µs` / `4.273 MiB`], `39.09 GB/s` 5-core No-SMT DDR4, `225–248 µs` flat `M = 1..4` AVX2 cliff jumping to `448 µs` at `M = 6` [`M_break = 4`], `1.90 / 2.90 / 3.07 ms` DRAM-less NVMe reads with `27.00 ms` p99 HoL, `7.984 GiB` VRAM / `7.775 GiB` GTT, `ppfeaturemask = 0xfff7ffff`).

**Priority-Ranked Verdicts (Idle-Bubble Exploitation, Multi-Miss Co-Scheduling & Flat-Cliff Speculation):**
1. **Priority #1 — `ACCEPT`: Path D3 (Prompt-Lookup `M = 3` Wayland / `M = 4` Headless + `v_dot2_f32_f16` Kernel Fix):** Directly exploits the live measured flat `M = 1..4` 5600X AVX2 cliff (`225–248 µs` vs. `448 µs` @ `M = 6`, `EMPIRICAL_BASELINE.md §3.2`) AND fixing `fused_qkv_lora16.comp` from FP32 `vec2` widening (`160 GB/s`, `91.5 µs` @ `M=3`) to `v_dot2_f32_f16` + 2× K-unroll lifts `M = 1` to `>=200 GB/s` and cuts `M = 3` dense QKV toward `~42–50 µs/layer` (`~2.0×–2.4×` per-token dense efficiency).
2. **Priority #2 — `ACCEPT` (Thresholded): Path A (Preemptible IC Pre-Warming `prewarm_ic.comp` strictly for `K_miss >= 2` RAM misses [`T_bubble >= 100 µs`] or `>=1` NVMe miss [`1.90–3.07 ms`], capped `<= 24 MiB`, + Deferred `P = 64` TurboQuant KV Compaction inside any `K_miss >= 1` bubble; `TEST_IN_PHASE_0` for `K_miss = 1` pre-warm).** Recovers `~68–75 µs` per warmed `L+1` layer (`938 GB/s` IC vs. `252 GB/s` GDDR6 = `3.73×`) with `<0.05%` PCIe ReBAR poll traffic.
3. **Priority #3 — `DEFER` (Cloud Phase 3 R&D): Path D1 (`<=20 MiB` IC-Resident EAGLE/MTP Draft Head w/ Top-8k Shortlist)** (`~35–50 µs/draft` inside `938 GB/s` IC; zero engine changes beyond `CB_VERIFY_M3/M4`, requires offline cloud training `[DEAD_ENDS #44]`).
4. **Priority #4 — `TEST_IN_PHASE_0` (Narrow Sub-Variant Only): Path C2-Warm (Idle-NVMe-Only Background Warming of `ResSkip`-Dropped Rank-7/8 Core Experts, ZERO Stale Injection) & Path C1-Oracle (Pass-0→1/2 Multi-Layer Only When `NVMe_idle == true`); `REJECT` C1 Approximate `h_hot` `L→L+1` NVMe Prefetch & `REJECT` C2 Stale-1 Output Substitution.**
5. **`REJECT`: Path B (Concurrent CPU + PCIe Multi-Miss Co-Scheduling)** (`2×–3×` staging-copy DDR4 tax against the `39.09 GB/s` IMC makes splitting slower than 5-core AVX2 at `K_miss = 2` and neutral-to-worse at `K_miss = 3–4`).
6. **`REJECT`: Path D2 (Self-Speculative 2-Pass Steered Drafting Verified in `M = 3..4` 3-Pass)** (mathematically `< 1.0×` even at `α = 1.00` due to `[DEAD_ENDS #40]` invariant LM head: `3.27×` byte cost for `<= 3.00` tokens @ 8k!).
7. **`REJECT` (Wayland Single-Stream Stall Hider) / `DEFER` (Headless Best-of-2 Batching): Path E (Dual-Stream `B = 2` Interleaving)** (steals `41` VRAM slots on Wayland's `1,603`-slot 4-Pass floor, worsens single-stream latency `1.3×–1.6×`, and doubles DRAM-less NVMe HoL risk).

---

## 1. Proposed Kernel / Math Path

### 1.1 Fixing `fused_qkv_lora16.comp` (`v_dot2_f32_f16`) & Rejecting `Fused_Add_RMSNorm_QKV` Fold (`EMPIRICAL_BASELINE.md §2.2`)
- **Live Silicon Bottleneck Diagnosed (`EMPIRICAL_BASELINE.md §2.2`):** The Phase 0 `fused_qkv_lora16.comp` prototype hit `47.1 µs/layer` (`160.0 GB/s` = `63.5%` of `252 GB/s`) at `M = 1` and `91.5 µs/layer` (`1.94×` cost) at `M = 3` because `dot(vec2(wv), vec2(x))` widened to FP32 `v_fma_f32` (`722` VALU insts, `v_dot2 = 0`), making `M = 1` and `M = 3` **VALU-throttled** instead of GDDR6-bound!
  - **Kernel Fix (`GL_EXT_shader_dot_product` / `f16vec2` + 2× K-Unroll):** Pack split `2^7 × 2^7` (`DenormPreserve 16`, proven `0` errors on live silicon `EMPIRICAL_BASELINE.md §2.3`, `[DEAD_ENDS #18]`) directly into `f16vec2` pairs fed into **`v_dot2_f32_f16`** (or `v_pk_fma_f16` block-16 inner accumulators → FP32 outer accumulator), unrolling `K` by `2×` (`2 × global_load_b128` inside `s_clause`). Cuts inner-loop VALU `~2.5×–3×` (`722 → ~260` insts), lifting `M = 1` from `160 → 200–217 GB/s` (`~34–37 µs/layer`) and cutting `M = 3` from `91.5 → ~42–50 µs/layer` (`~1.25×–1.4×` of `M = 1` = **`~2.1×–2.4×` per-token speedup** across `QKV`, `OProj`, and `Batched_TinyGEMM`!).
- **Why `Fused_Add_RMSNorm_QKV` Residual Fold Is REJECTED (`[DEAD_ENDS #20]`):**
  - `Fused_QKV_GEMV` dispatches `320` independent Wave32 WGs (`5120 / 16`). Folding `MoE_Reduce + ResidualAdd + PreAttnRMSNorm` (`36.8 KB` L2 partials) into `Fused_QKV_GEMV` forces all `320` WGs to redundantly read and reduce `36.8 KB` (`11.8 MB` L2 traffic = `6.7 µs` @ measured `1,770 GB/s` L2!) and adds `~12–16` VGPRs—breaking our live-verified `64`-VGPR / `16`-wave ceiling (`EMPIRICAL_BASELINE.md §2.2`)! Keeping `Fused_LoopedCore_PreAttn` separate (`72` WGs, `~3 µs` + `1.5 µs` barrier = `4.5 µs`, `<=48` VGPRs) is both faster and spill-free.

### 1.2 Path A: Preemptible `prewarm_ic.comp` + Deferred `P = 64` TurboQuant Compaction (`ACCEPT`, Thresholded)
- **Measured Bubble Math (`210 GB/s` GDDR6 = `21.3 µs`/NVFP4 VRAM expert; `~175 µs`/AVX2 RAM miss w/ 1B `e4m3` scales [`235 µs` prototype]):**
  - `K_miss = 1` (`7` VRAM = `149 µs`): `T_bubble ≈ 26 µs` (`85 µs` prototype).
  - `K_miss = 2` (`6` VRAM = `128 µs`): `T_bubble ≈ 222 µs` (`342 µs` prototype).
  - `K_miss >= 1` NVMe miss (Wayland DRAM-less `1.90–3.07 ms`): `T_bubble ≈ 1,950–3,120 µs`.
- **Preemptible `prewarm_ic.comp` Instruction Mix & Zero-PCIe-Storm ReBAR Poll (`[DEAD_ENDS #22]`):**
  - Dispatched via `vkCmdDispatchIndirect` (`grid = (0,0,0)` on `K_miss == 0` → `0` waves; `64` WGs × `1` Wave32 when triggered).
  - Streams up to **`<= 24 MiB`** (`8 MiB` IC headroom preserved!) of Layer `L+1`'s `Fused_QKV_GEMV` (`6.64 MB`) + `OProj_GEMV` (`3.98 MB`) + top `PINNED_STATIC` core experts (`~13.4 MB`) using `uvec4` `global_load_b128` (no `SLC=1` so lines allocate into the `938 GB/s` 32 MB IC!), accumulating a dummy XOR checksum into an unstored VGPR so ACO does not DCE the loads (`<= 24` VGPRs, `0 B` LDS, `0 B` scratch).
  - **Low-Traffic Early Exit:** **ONLY Lane 0 of WG 0** checks `cpu_done_flag` via `global_load_b32 glc slc` once every **`~4 µs` (`clockARB()` paced `[DEAD_ENDS #22]`)** and sets a 4 B L2 `exit_flag`; other 63 WGs read L2 `exit_flag` (`1,770 GB/s`, `0` PCIe traffic!) once per `64 KiB` chunk! Total PCIe poll bandwidth = **`1 MB/s` (`0.007%` of `14.21 GB/s`)**, preemption latency **`<= 4 µs`**.
  - **Exact Thresholds:** Trigger `prewarm_ic.comp` strictly when **`K_miss >= 2` RAM misses OR `>= 1` NVMe miss (`T_bubble >= 100 µs`)**: warms `24 MiB` in `95 µs` inside the bubble, saving **`~68–75 µs`** on `L+1` (`938 GB/s` IC vs. `252 GB/s` GDDR6). Gate `K_miss = 1` (`~26 µs` bubble → net `~10–14 µs` after `3 µs` barrier + `4 µs` exit) behind `TEST_IN_PHASE_0`.
- **Deferred `P = 64` TurboQuant KV Compaction (`ACCEPT` for any `K_miss >= 1`):** Whenever a `64`-token page completes inside Battle #4's `384`-token FP16 recent ring (`ARCHITECTURE_SPEC.md §5.5.1`), defer its `~15–20 µs` FWHT + bit-planed `3 × uvec4`/`4 × uvec4` compaction into the next `K_miss >= 1` GPU bubble (forcing synchronous flush only at `>= 320` pending tokens), eliminating periodic `1/64`-token stalls completely.

### 1.3 Path D (`D3` `ACCEPT`, `D1` `DEFER`, `D2` `REJECT`) & Path B / C / E Dispositions
- **Path D3 (`ACCEPT`) + Path D1 (`DEFER` Cloud R&D):** Battle #5's `CB_VERIFY_M3` (Wayland) / `CB_VERIFY_M4` (Headless) masked `16(N) × 4(M)` tiny-GEMM (`<= 72` VGPRs, `0` LDS) aligns 1:1 with the live measured `M_break(NVFP4) = 4` flat AVX2 cliff (`225–248 µs` for `M = 1..4`, jumping to `448 µs` at `M = 6`, `EMPIRICAL_BASELINE.md §3.2`). If a cloud-trained `<= 20 MiB` EAGLE/MTP draft head with an 8k-token vocab shortlist (`10.6 MB` NVFP4 head + `6 MB` 1-layer block = `16.6 MB <= 24 MiB` IC) is ever built (`D1`), it drafts at **`~35–50 µs/tok`** inside the `938 GB/s` IC (`< 0.7%` draft tax) and plugs directly into `CB_VERIFY_M3/M4` with `0` kernel rewrites!
- **Path D2 (`REJECT` — Self-Speculative 2-Pass Drafting):** Under `[DEAD_ENDS #40]` (invariant `0.666 GB` Q8 LM head → 2-Pass = `2.57 GB` weights + `0.22 GB` 8k KV = `2.79 GB/tok` = `0.825×` of 3-Pass `3.38 GB`): drafting `2` tokens in 2-Pass (`5.58 GB`) + verifying `M = 3` in 3-Pass (`1.62 × 3.38 = 5.48 GB`) costs **`11.06 GB = 3.27×` of 3-Pass** to emit at most **`3.00` tokens** (`0.917×` **NET SLOWDOWN even at `α = 1.00`!**; at 264k: `2 × 3.85 + 1.42 × 5.04 = 14.86 GB = 2.95×` → `0.78×` at realistic `α = 0.75`!).

---

## 2. Register, IMC & Measured Silicon Bandwidth Budget (`EMPIRICAL_BASELINE.md`)

### 2.1 Kernel Resource Table (`gfx1102` — 128 KB VGPR/SIMD, Live ACO Verified)

| Kernel / Path | Wave / VGPRs (Live ACO) | LDS / Scratch | Extra Dispatches / Tok | Measured / Projected Silicon Payoff |
| :--- | :---: | :---: | :---: | :--- |
| **`fused_qkv_lora16` (`v_dot2_f32_f16` fix, D3)** | Wave32 / `<= 64` (`16` waves) | `0 B / 0 B` | `+0` (`492` w/ LoRA) | `M=1`: `160 → 200–217 GB/s`; `M=3`: `91.5 → ~42–50 µs/layer` |
| **`prewarm_ic.comp` (Path A, `K_miss >= 2` / NVMe)** | Wave32 / `<= 24` (`16` waves) | `0 B / 0 B` | `+1` indirect/miss layer | Warms `<= 24 MiB` in `95 µs` bubble → saves **`~68–75 µs`** on `L+1` |
| **Deferred `P=64` TQ Compaction (Path A)** | Wave32 / `<= 48` (`16` waves) | `0 B / 0 B` | `+0` (moved into bubble) | Hides `~15–20 µs` compaction spike inside `K_miss >= 1` bubble |
| **IC-Resident Draft Head (`<= 20 MiB`, D1 `DEFER`)** | Wave32 / `<= 64` (`16` waves) | `0 B / 0 B` | `+3` / draft step | `~35–50 µs`/draft inside `938 GB/s` IC (vs. `3.1 ms` if GDDR6 LM head) |

### 2.2 Path B Exact `39.09 GB/s` DDR4 IMC Contention Proof (`EMPIRICAL_BASELINE.md §2.1, §3.1–3.2`)

*Because `[DEAD_ENDS #19]` keeps `MAP_HUGETLB` CPU-only, PCIe H2D staging copies `4.48 MB` (`8.96 MB` DDR4 read+write; `13.44 MB` if PCIe DMA misses Zen 3 32 MB L3) on the SAME `39.09 GB/s` DDR4 IMC as 5-core AVX2 (`4.48 MB`/expert = `175 µs` w/ 1B `e4m3`, `235 µs` prototype; PCIe H2D = `350.3 µs` + `21 µs` GPU = `371 µs`).*

| `K_miss` (RAM Experts, `M = 1`) | Pure 5-Core AVX2 (`1B e4m3` / `4B proto`) | Split (`K-1` AVX2 + `1` PCIe H2D) DDR4 Bytes (L3-hit / L3-miss) | Split IMC Floor (`@ 39.09 GB/s`) | Split Wall Time (`max(IMC, 371 µs)`) | Verdict |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`K_miss = 1` NVFP4** | **`175 / 235 µs`** | `8.96 / 13.44 MB` | `229 / 344 µs` | `371 µs` | **CPU WINS (`1.6×–2.1×`)** |
| **`K_miss = 2` NVFP4** | **`350 / 470 µs`** | `13.44 / 17.92 MB` | `344 / 458 µs` | **`371–458 µs`** | **CPU WINS (1B `e4m3`) / Tie** |
| **`K_miss = 3` NVFP4** | **`525 / 705 µs`** | `17.92 / 22.40 MB` | `458 / 573 µs` | **`478–593 µs`** | **Marginal `±8%` (Kills Path A)** |
| **`K_miss = 2` MXFP8** (`8.21 MB`) | **`510 µs`** | `24.63 / 32.84 MB` | `630 / 840 µs` | **`652–840 µs`** | **CPU WINS (`1.28×–1.65×`)** |
| **`K_miss = 3` MXFP8** (`8.21 MB`) | **`765 µs`** | `32.84 / 41.05 MB` | `840 / 1,050 µs` | **`840–1,050 µs`** | **CPU WINS (`1.10×–1.37×`)** |

---

## 3. Why Competing Paths Lose Here

1. **Why Path B (`K_miss >= 2` CPU+PCIe Split) Loses:** Under `[DEAD_ENDS #19]`, staging an expert through `HOST_CACHED` GTT costs `2×–3×` more DDR4 IMC traffic (`8.96–13.44 MB`) than executing it directly on 5-core AVX2 (`4.48 MB`). Against the measured `39.09 GB/s` IMC, splitting loses outright at `K_miss = 2` NVFP4 (`371–458 µs` vs. `350 µs`) and at ALL `K_miss` for MXFP8 (`652–840 µs` vs. `510 µs`), while robbing `prewarm_ic.comp` of its bubble.
2. **Why Path C1 (`h_hot` `L→L+1` NVMe Prefetch) & Path C2 (Stale-1 Output) Lose:** A single layer executes in `~0.30 ms`, hiding `<15%` of a measured `1.90–3.07 ms` DRAM-less NVMe read—while mispredictions (`25%–70%`, esp. Layer 18 `[DEAD_ENDS #31]`) trigger `39×` DRAM-less HoL blocking (`27.00 ms` p99 `EMPIRICAL_BASELINE.md §4.3`)! Substituting token `t-1`'s stale expert output (`C2`) injects directional vector noise strictly worse in KL than Battle #3's FP32-renormalized `ResSkip`.
3. **Why Path D2 (2-Pass Self-Speculation) Loses:** Invariant Q8 LM head + 36/48 visits (`[DEAD_ENDS #40]`) make drafting `2` tokens in 2-Pass (`1.65×`) + verifying `M = 3` in 3-Pass (`1.62×`) cost `3.27×` of 3-Pass for `<= 3.00` tokens (`0.917×` even at `α = 1.00`!).
4. **Why Path E (`B = 2` Interleaving) Loses on Wayland:** Stealing `41` NVFP4 slots (`160 MiB` local ring + `16 MiB` anchors) shrinks Wayland's `1,603`-slot 4-Pass floor to `1,562` (+26 slots razor-thin), slows single-user interactive latency `1.3×–1.6×`, and doubles DRAM-less NVMe queue contention if Stream B misses concurrently.

---

## 4. Falsifiable Validation Test (`phase0/` Live Harness Extension, `<= 2 Hours`)

1. **`fused_qkv_lora16` `v_dot2_f32_f16` + 2× K-Unroll Gate (`VK_KHR_pipeline_executable_properties`):**
   - Patch `phase0/shaders/fused_qkv_lora16.comp` to use `GL_EXT_shader_dot_product` (`v_dot2_f32_f16`) + `2×` K-unroll; verify live ACO dump (`EMPIRICAL_BASELINE.md §2.2`). **Pass:** `VGPRs <= 64`, `Spills == 0`, `Scratch == 0`, `v_dot2 > 0`, `M = 1` lifts from `160 → >= 200 GB/s` (`<= 38 µs/layer`), `M = 3` drops from `91.5 → <= 55 µs/layer`.
2. **Path A `prewarm_ic.comp` Real Bubble Recovery & PCIe Poll Overhead Gate:**
   - Run `prewarm_ic.comp` (`<= 24 MiB` `L+1` QKV+OProj+static, `4 µs` `clockARB()` single-lane ReBAR poll) inside simulated `T_bubble ∈ {25, 85, 220, 2000} µs` stalls while timing `L+1` `fused_qkv_lora16` (`RGP` SQTT). **Pass:** `VGPRs <= 24`, `LDS == 0`, `prewarm` preemption `<= 5 µs` after `_mm_sfence()`, `L+1` QKV+OProj saves **`>= 50 µs`** at `T_bubble >= 220 µs` (and confirms exact `K_miss = 1` `25 µs` break-even).
3. **Path B `39.09 GB/s` IMC Contention & `1B e4m3` AVX2 `M`-Sweep Gate:**
   - Update `phase0/avx2_mbreak_probe.cpp` from 4B FP32 scales (`5.97 MiB`) to production **1B `e4m3` scales (`4.273 MiB`)**, sweep `M ∈ {1..8}`, and run `K_miss ∈ {2, 3, 4}` Pure 5-Core AVX2 vs. Split (`K-1` AVX2 + `1` `14.21 GB/s` PCIe H2D). **Pass:** Confirm 1B `e4m3` `M = 1..4` holds `<= 185 µs` (`M_break = 4` verified) and confirm Split loses at `K_miss = 2` (`>= +15 µs` slower due to `39.09 GB/s` IMC saturation, validating Path B `REJECT`).
