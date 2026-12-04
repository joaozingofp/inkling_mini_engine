# Battle #7 — Round 1 Audit (`@silicon-redteamer`)

**Empirical Anchor (`EMPIRICAL_BASELINE.md` — Zero Datasheet Substitution):** Stock GDDR6 streaming ceiling = **`251–255 GB/s`** (`75%–85%` target = **`190–217 GB/s`**); `32 MiB` IC = **`933–944 GB/s`**; `2 MiB` L2 = **`1,770 GB/s`**; PCIe 4.0 x8 H2D (`HOST_CACHED` GTT) = **`14.21 GB/s`** (`315.3 µs` + `35 µs` launch = **`350.3 µs`** for `4.273 MiB`); 5-core No-SMT DDR4 = **`39.09 GB/s`**; 5-core AVX2 cold NVFP4 = **flat `225–248 µs` across `M = 1..4`** (`~165–180 µs` w/ 1B `e4m3`), jumping to **`448.0 µs` at `M = 6`** (`M_break = 4`, `283.3 GFLOPs/s` peak); DRAM-less NVMe (`SM2261XT/NV3000 btrfs`) `4.273 MiB` read = **`p50 1.90 ms / p95 2.90 ms / p99 3.07 ms`**, pipelined bounce = **`2.53 GB/s`**, concurrent 10-hop 4K HoL = **`27.00 ms` p99**; VRAM = `7.984 GiB`, GTT = `7.775 GiB`.

**Ranked Verdicts & Exact Thresholds:**
1. **#1 — `ACCEPT`: Path D3 (Prompt-Lookup-Only `M_max = 3` Wayland / `M_max = 4` Headless)** — empirically validated by the flat `225–248 µs` `M = 1..4` AVX2 cliff (`M_break = 4`), making shared cold-expert verification 100% free up to `M = 4` (`[DEAD_ENDS #42]`).
2. **#2 — `TEST_IN_PHASE_0`: Path A (`prewarm_ic.comp`, Strictly Gated on `K_miss >= 2` OR `K_disk >= 1`, `bubble >= 150 µs`, `<= 28 MiB` IC Cap)** — **BANNED on `K_miss = 1`** (`20–85 µs` bubble eaten by `~8–14 µs` launch+drain). Deferred `P=64` KV compaction is negligible (`~0.5 µs/tok` amortized).
3. **#3 — `TEST_IN_PHASE_0` (Wayland-Only): Path C1 (`h_hot` `L+1` Router Lookahead)** — strictly gated on **`QD_demand == 0`** (empty DRAM-less NVMe demand queue) + `>= 75%` EWMA precision + `34 MiB` quarantine ring (`[DEAD_ENDS #31]`), preventing `1.90 ms` false-positive HoL stalls.
4. **#4 — `DEFER`: Path E (Shared-Prefix `B = 2` Branch Interleaving)** — **`REJECT`** for single-stream interactive decode (`-42` VRAM slots, slower per-stream latency); `DEFER` strictly as opt-in Best-of-2 shared-`.kvc` aggregate throughput mode.
5. **HARD `REJECT`:** **Path D2** (2-Pass self-speculation: mathematically `< 1.0×` even at `α = 100%`!), **Path D1** (`<24 MiB` IC draft head: no shipped weights, `α < α_min`), **Path B** (CPU+PCIe multi-miss split: slower at `K_miss = 2`, starved by shared `39.09 GB/s` DDR4 IMC + `[DEAD_ENDS #19]` staging copy), and **Path C2** (Stale-1 deferred injection: unaligned cross-pass hidden-state noise worse than Battle #3 `ResSkip`).

---

## 1. Hard Roofline / Resource Check

All numbers strictly use measured silicon from `EMPIRICAL_BASELINE.md`, `GROUND_TRUTH.md`, `DEAD_ENDS.md (#1–#51)`, and `ARCHITECTURE_SPEC.md`.

### 1.1 Measured Idle-Bubble & Path A (`prewarm_ic.comp`) Roofline
- **GPU `S_VRAM` Hit Time (`4.481 MB` NVFP4 @ `205 GB/s` target of `253 GB/s` measured ceiling):** `~21.9 µs/expert` (`~18 µs` at `253 GB/s`).
- **Measured Layer Bubbles (`175 µs` prod 1B-`e4m3` / `236 µs` measured 4B-scale AVX2 + `10 µs` ReBAR):**
  - `K_miss = 1` (`7` VRAM hits = `~140–153 µs`): bubble = **`~32–93 µs`** (`~20–85 µs`).
  - `K_miss = 2` (`6` VRAM hits = `~120–131 µs`): bubble = **`~230–350 µs`**.
  - `K_disk = 1` (Wayland DRAM-less NVMe `p50 1.90 ms / p99 3.07 ms`): bubble = **`~2.08–3.25 ms`**.
- **Path A `prewarm_ic.comp` Exact Math (`253 GB/s` GDDR6 → `938 GB/s` `32 MiB` IC):**
  - Launch + barrier + wave-drain tail on `cpu_done_flag` = **`~8–14 µs`** fixed overhead.
  - At `25 µs` bubble (`K_miss = 1`): `12 µs` useful load = `3.0 MB` warmed → saves `3.0 × (1/205 - 1/938) = 11.4 µs` vs. `8–14 µs` overhead = **`-2.6 to +3.4 µs` (NO-OP / LOSS!)**.
  - At `K_miss >= 2` (`>= 230 µs` bubble): warming deterministic `L+1` `QKV (6.64 MB) + O_proj (3.98 MB) + local 1k KV (4.00 MB)` + top-3 `PINNED_STATIC` `L+1` core experts = **`28.1 MB <= 32 MiB` IC** (`111 µs` load at `253 GB/s`) saves `28.1 × (1/205 - 1/938) = 107 µs` → **`~95 µs` net saved** (`~35%–42%` of a `K_miss = 2` bubble; `0 B/s` DDR4/PCIe contention!). Pulling `> 32 MiB` self-evicts (`761 GB/s` at `64 MiB` `EMPIRICAL_BASELINE.md §2.1`).

### 1.2 Path B: Shared `39.09 GB/s` DDR4 IMC Contention & Staging-Copy Math (`EMPIRICAL_BASELINE.md §2.1, §3.1–3.2`, `[DEAD_ENDS #19]`)
- **Single-Expert PCIe H2D Floor (`4.273 MiB` NVFP4):** Measured **`350.3 µs`** (`315.3 µs` @ `14.21 GB/s` + `35 µs` launch) + `~20 µs` GPU GEMV + `~30 µs` pipelined `MAP_HUGETLB → HOST_CACHED` staging copy head (`[DEAD_ENDS #19]`) = **`~400 µs` hard floor**.
- **IMC Conservation:** Both 5-core AVX2 and PCIe H2D share the single `39.09 GB/s` Zen 3 DDR4 IMC. Moving `4.481 MB` through the `128 MiB` staging ring consumes **`4.481 MB`** DDR4 read (optimistic L3-snooped) to **`13.443 MB`** DDR4 R/W/DMA (DDR4-spilled), throttling concurrent 5-core AVX2 to `39.09 - 14.21 = 24.88 GB/s` (`-36.4%`!) during the `315.3 µs` transfer:

| `K_miss` (NVFP4 `M=1`) | Pure 5-Core AVX2 (Prod `175 µs` / Proto `236 µs`) | Path B Split (`K_cpu` + `1` PCIe) — Best L3-Snoop / Worst DDR4-Spill | Net Delta (Prod 1B `e4m3`) | Verdict |
| :---: | :---: | :---: | :---: | :---: |
| **`K_miss = 2`** | **`350 µs`** / `471 µs` | `max(240, 400) = 400 µs` / `450 µs` | **`-50 to -100 µs` SLOWER!** | **REJECT** |
| **`K_miss = 3`** | **`525 µs`** / `707 µs` | `~440 µs` (L3-snoop) / `573 µs` (DDR4-spill) | `+85 µs` best / **`-48 µs` SLOWER** | **REJECT** |
| **`K_miss = 4`** | **`700 µs`** / `942 µs` | `~610 µs` (L3-snoop) / `730 µs` (DDR4-spill) | `+90 µs` best / **`-30 µs` SLOWER** | **REJECT** |

*(For `7.832 MiB` MXFP8: PCIe H2D alone = `578 + 55 = 633 µs` > `2 × 265 = 530 µs` pure CPU!)*

### 1.3 Path D: Exact Unique-Expert Fanout & Self-Speculation Cost Proof (`EMPIRICAL_BASELINE.md §2.2, §3.2`, `[DEAD_ENDS #40, #42]`)
- **Flat `M = 1..4` AVX2 Advantage vs. Unique-Expert Union `U(M)`:** Per-expert AVX2 is flat at `225–248 µs` for `m_e ∈ [1..4]` (`448 µs` at `M = 6`!), so shared experts are free — **but** every *new* unique expert in $U(M)$ still costs `4.481 MB` GDDR6 + `175–248 µs` if RAM-missed (`1.90–3.07 ms` if NVMe-missed!).
- **Non-Verbatim Prose/Reasoning Overlap (`ρ ≈ 0.25`):** `U(2) = 13.8` (`1.73×` MoE), `U(3) = 19.2` (`2.40×`), `U(4) = 24.2` (`3.03×`).
  - `8k` GDDR6 `B_ratio(M)`: `1.40×` (`M=2`), `1.76×` (`M=3`), `2.11×` (`M=4`).
  - `264k` GDDR6 `B_ratio(M)` (`63.7%` fixed Dense+KV): `1.27×` (`M=2`), `1.51×` (`M=3`), `1.74×` (`M=4`).
- **Path D2 (2-Pass Self-Speculation) Exact Impossibility Proof (`[DEAD_ENDS #40]`):**
  - 1 2-Pass draft token costs **`0.808×`** (8k) / **`0.789×`** (264k) of a 3-Pass token (`LM head` + outer MXFP8 are invariant!).
  - **`d = 2` drafts + `M = 3` verify:** Total cost = `2 × 0.808 + 1.76 = 3.38×` (8k) / `2 × 0.789 + 1.51 = 3.09×` (264k) to emit **`<= 3.00` tokens** → **`0.89×` (8k) / `0.97×` (264k) EVEN AT `α = 100.0%`!**
  - **`d = 3` drafts + `M = 4` verify (264k):** Cost = `3 × 0.789 + 1.74 = 4.11×` to emit **`<= 4.00` tokens** → **`0.97×` at `α = 100%`** (`0.62×` at `α = 0.70`)!

---

## 2. Failure Modes & Hidden Taxes

1. **Path B DDR4 IMC Conservation Violation & Battle #2 Indirect-Submit Breakage (`EMPIRICAL_BASELINE.md §3.1–3.2`, `[DEAD_ENDS #19, #22]`):** Splitting `K_miss >= 2` across 5-core AVX2 and `14.21 GB/s` PCIe H2D does NOT create extra memory bandwidth—both contend for the single **`39.09 GB/s`** Zen 3 DDR4 IMC, while `[DEAD_ENDS #19]`'s CPU-only `MAP_HUGETLB` pool forces a `4.481 MB` staging-ring `memcpy`. At `K_miss = 2`, PCIe's `400 µs` floor is strictly slower than pure 5-core AVX2 (`350 µs`), and at `K_miss = 3–4` DDR4 spill yields a net `-30 to -48 µs` regression while injecting mid-layer `vkQueueSubmit` sync stalls (`+35 µs`) that shatter Battle #2's pre-recorded indirect command buffers.
2. **Path A Launch/Drain Overhead Eating `K_miss = 1` Bubbles & `>32 MiB` IC Self-Eviction (`EMPIRICAL_BASELINE.md §2.1`, `[DEAD_ENDS #22]`):** Firing `prewarm_ic.comp` on a `20–85 µs` single-miss bubble burns `~8–14 µs` in dispatch/barrier/wave-drain overhead for at most `~11 µs` of GDDR6→IC savings (net negative on `25 µs` bubbles), while pre-warming `>32 MiB` during `1.90–3.07 ms` NVMe stalls triggers IC thrashing (`944 → 761 GB/s` at `64 MiB`).
3. **Path D2 Mathematical Impossibility (`<1.0×` at `α=100%`) & Path D `M = 4` Cold-Miss Fanout Blowup (`EMPIRICAL_BASELINE.md §3.2, §4.3`, `[DEAD_ENDS #5, #40]`):** Because 2-Pass Steering still costs `0.79×–0.81×` of 3-Pass (`[DEAD_ENDS #40]`), D2 self-speculation costs `3.09×–4.11×` for at most `3–4` tokens (strictly `< 1.0×` even at `100%` acceptance!). Meanwhile, general `M = 4` drafting expands unique lookups by `+778`/step: at `15%` RAM misses (`+20.5 ms` AVX2) it requires `α > 0.72` just to break even, and on Wayland `5%` DRAM-less NVMe misses (`+39 × 1.90 ms = +74.1 ms`!) collapse decode by `>4×`.
4. **Path C1 DRAM-Less NVMe HoL Amplification, Path C2 Stale-Activation Corruption, & Path E Wayland Slot Tax (`EMPIRICAL_BASELINE.md §4.3`, `[DEAD_ENDS #31, #32, #41]`):** On this host's real DRAM-less SM2261XT/NV3000 NVMe (`1.90–3.07 ms` per `4.273 MiB` read, `27.00 ms` p99 HoL), every false-positive C1 speculative read stalls real demand reads by `+1.90 ms` unless strictly gated on `QD_demand == 0` + `>= 75%` EWMA. Path C2 injecting stale Pass-0 expert outputs into Pass-1/2 hidden states corrupts KL worse than clean `ResSkip` (and misses outer layers L0–5/L18–23 entirely). Path E (`B = 2`) steals **`-42` NVFP4 VRAM slots** (`+160 MiB` local rings + `16 MiB` anchors) on Wayland (`609 → 567` 3-Pass `K4/V3`; `573 → 531` 4-Pass `K3/V3`), worsening single-stream miss rates and NVMe queue depth.

---

## 3. Minimum Conditions to Survive Audit

- **Path D3 (`ACCEPT` — #1):** Lock `M_max = 3` (Wayland) / `M_max = 4` (Headless) strictly for **Zero-VRAM Prompt-Lookup** (`L_match >= 5–6`, rolling `h_vram >= 0.88–0.92`, `disk_miss <= 1–2%`, geometric `α_ewma >= 0.55–0.65`, on-GPU `LOC_DISK_ONLY` draft abort + `0..L-1` KV rollback `[DEAD_ENDS #42]`). Immediately fix `fused_qkv_lora16.comp` (`EMPIRICAL_BASELINE.md §2.2`) to emit **`v_dot2_f32_f16`** + 2× K-unroll so `M = 1` reaches `>= 200 GB/s` (`>= 80%` of `253 GB/s`) before measuring `M = 3/4` gains.
- **Path A (`TEST_IN_PHASE_0` — #2):** Gate `prewarm_ic.comp` strictly inside `Fused_PostAttn_Router_ERT` indirect dispatch args to fire **ONLY when `K_miss >= 2` OR `K_disk >= 1` (`bubble >= 150 µs`)**, **hard-capped at `<= 28 MiB`** (`L+1` `QKV + O_proj + local 1k KV` + top-3 `PINNED_STATIC` core experts), checking `cpu_done_flag` once per `256 KiB` tile (zero unpaced `glc` storm `[DEAD_ENDS #22]`). Promote to `ACCEPT` only if RGP proves **`>= +60 µs` net layer savings** with `0` regression on `K_miss = 0..1`.
- **Path C1 (`TEST_IN_PHASE_0` Wayland-Only — #3):** Fire `h_hot` `L+1` FP16 router probe (`~3 µs`) and issue `<= 1` `4.273 MiB` `O_DIRECT` `io_uring` prefetch into Battle #3's `34 MiB` quarantine ring **ONLY when `QD_demand == 0` AND rolling per-layer EWMA precision `>= 75%`** (L18 & L20–23 hard-disabled `[DEAD_ENDS #31]`). Promote only if trace replay shows `>= 10%` Wayland decode speedup with `<= 2%` p95 demand-read inflation on the DRAM-less NVMe.
- **Hard Dispositions:** **`DEFER`** Path E strictly as opt-in shared-`.kvc` Best-of-2 batch mode (`REJECT` single-stream); **`REJECT`** Paths B, C2, D1, and D2.

---

## 4. Falsifiable Phase 0 Check

Execute these three exact tests on `marcryzen-llinus` (RX 7600 + 5600X + DRAM-less `/home` NVMe, `EMPIRICAL_BASELINE.md`):

1. **Path B Shared-IMC Contention Falsification Benchmark (`phase0/avx2_mbreak_probe.cpp` + `phase0_runner.cpp`):**
   ```bash
   # Run K_miss in {2,3,4} 1B-e4m3 4.273 MiB NVFP4 misses: (a) Pure 5-core AVX2 vs (b) (K-1) AVX2 + 1 PCIe 14.21 GB/s H2D
   taskset -c 1-5 ./build/bench_path_b_imc --k-miss 2,3,4 --expert-bytes 4481024 --staging-mode host_cached_l3,nt_store --iters 500
   ```
   **Pass/Fail Threshold:** Confirms Path B is strictly slower at `K_miss = 2` (`>= 380 µs` vs. `<= 360 µs` pure 5-core AVX2) and saves `< 10%` (or regresses) at `K_miss = 3..4` under shared `39.09 GB/s` IMC, confirming `REJECT`.

2. **Path A `prewarm_ic.comp` Bubble-Threshold & IC-Ceiling Gate (`VK_KHR_pipeline_executable_properties` + RGP):**
   ```bash
   # Measure L+1 QKV+O+LocalKV wall time after prewarm_ic.comp across artificial CPU bubbles {25, 60, 150, 250, 2000} us
   ./build/bench_prewarm_ic --bubble-us 25,60,150,250,2000 --warm-mib 14,28,64 --check-early-exit-us
   ```
   **Pass/Fail Threshold:** `VGPRs <= 48`, `ScratchSize == 0`; confirms net regression/no-op at `25 µs` (`K_miss = 1` ban) and `64 MiB` (IC self-eviction); promotes Path A ONLY if `<= 28 MiB` at `bubble = 250 µs` saves **`>= +60 µs` net** with early-exit drain `<= 12 µs`.

3. **Path C1 DRAM-Less NVMe HoL & `QD_demand == 0` Gate (`bpftrace` + `io_uring`, `EMPIRICAL_BASELINE.md §4.3`):**
   ```bash
   # Replay Wayland 264k 4.273 MiB demand reads + C1 speculative prefetches at precision {0.60, 0.75, 0.90} w/ & w/o QD_demand==0
   ./build/bench_c1_nvme --demand-p50-ms 1.90 --precision 0.60,0.75,0.90 --gate-qd0 0,1 --iters 1000
   ```
   **Pass/Fail Threshold:** Confirms ungated C1 (`gate-qd0=0`) inflates demand NVMe p95 from `2.90 ms → >= 4.0 ms`; promotes C1 ONLY if `gate-qd0=1` at `precision >= 0.75` cuts effective Wayland miss latency by **`>= 10%`** with demand p95 inflation **`<= 2%`**.
