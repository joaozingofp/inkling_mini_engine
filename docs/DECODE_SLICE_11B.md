# Decode Slice 11B

## Slice 11A measured baseline

Source `/tmp/tmp.9qYQWt453e`. Five cold launches, repeated fast prefill logits CRC32C 65479f2c, max difference zero. Sequential M1 used different arithmetic. Boot had 940 elastic slots, 443 exit shadows and 11.8613 GiB of expert RAM. Capacity fell to about 536 at 110k and 337 at 170k. Effective M4 CPU groups stayed below 1%. Wait at 110k reached 17.06/21.66 ms for M2/M3. Layer data below includes CPU unique groups, assignments, native/compact group counts and effective mask populations. GPU assignments equal 8M minus CPU assignments. RSS and per-source net PLD profitability cannot be inferred from these summaries.

Warm depth 2 reached 70.22 tok/s versus auto 60.95 with 256/276 M2 rounds. Hit rate alone misses changes in accepted length and waiting. PLD savings estimate avoided draft time only. Representative server turns follow the CLI data.

| Synthetic position | M | CPU groups | CPU assignments | CPU service ms | Whole-CB wait ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 153 | 153 | 7.54 | 5.486 |
| 0 | 2 | 279 | 333 | 13.64 | 10.606 |
| 0 | 3 | 485 | 581 | 24.32 | 19.881 |
| 0 | 4 | 564 | 759 | 27.81 | 23.480 |
| 110000 | 1 | 229 | 229 | 12.32 | 10.667 |
| 110000 | 2 | 353 | 436 | 19.24 | 17.058 |
| 110000 | 3 | 506 | 627 | 26.13 | 21.656 |
| 110000 | 4 | 596 | 790 | 29.57 | 25.630 |

CPU rows sum three-sample layer means. The whole-CB panel reports independent summary timings. L02–08, L14–15, L26–30 and L37–39 often stalled. L09–10, L22–23 and L34 often had slack. No layer IDs enter the scoring function. Pure GPU at position zero measured 15.320/18.072/20.553/27.084 ms. Slice 11A reported Engram M4 at 0.227 ms and gated joint error 0.00079.

For the 28-token coding prompt, borrowing 49 slots cost 7.76/7.69/7.73 ms to restore cold and 59.46/232.59/55.37 ms warm at depth 2/3/auto respectively. The old logs omit restore-source counts. The 169,408-token server turn measured 42.2% L2–39 hits, 1.81 accepted, 14.62 ms wait, 46.4 tok/s, 129.9 ms for 48 promotions and 768,136 KiB swap. See the appendix for individual runs.

## Runtime changes

### RAM shadows and physical ownership

Server default 1,024. The decode CLI retains its preset behavior. The MemAvailable estimate counts all non-base experts, including elastic shadows. The exit boundary must fit before boot. For reduced headless budgets the physical suffix receives up to 212 native shadows, including any overlapping exit experts. Remaining native slots follow sensitivity then frequency. The original 2,000 configuration retains its selection order. Native VRAM images for compact shadows come from aligned slab reads. Eviction restores the actual pool format. Snapshot loading validates model and CRC, then applies logical heat to the current pool.

| Budget | Exit | Interior tail | Flexible interior | Native suffix | Q3 RAM | Boot Q3 shadows | Aligned MiB | Metadata B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2000 | 443 | 195 | 1362 | 212 | 6630 | 0 | 12146 | 1064 |
| 1536 | 443 | 201 | 892 | 212 | 7094 | 76 | 11974 | 1064 |
| 1024 | 443 | 201 | 380 | 212 | 7606 | 380 | 11784 | 1024 |
| 768 | 443 | 201 | 124 | 212 | 7862 | 594 | 11688 | 1064 |
| 512 | 443 | 64 | 5 | 69 | 8118 | 808 | 11592 | 1024 |

Manifest simulation uses 1,098 interior/exit base slots and 940 elastic slots. At 1,024, eleven exit experts overlap the last 212 positions. The pool planner measured 2 MiB rounded slice sizes for 8,630 shadows. Metadata uses the compiled pool size (544 B) plus 40 B per slice, assuming exact vector reservation. Excludes allocator bookkeeping, auxiliary I/O buffers and kernel memory. Live allocation and RSS still need TTY confirmation. Planned savings are 362 MiB at 1,024 and 554 MiB at 512. No extra persistent expert cache. Active coverage changes with routing. BF16-relative KLD remains unmeasured.

KV growth sorts reclaimed and surviving groups, pairs disjoint moves in batches of 64, then packs native owners toward the new high end. Each exchange moves whole slots including scales. A reclaimed slot serves as temporary storage before KV zeroing. Promotions reuse consumed staging space in the existing submission. The host ERT and physical owners change together before the mirror upload. Mid-decode reads only native RAM. Reset can reload compact owners from the slab. If fewer native owners survive than requested, smaller high-address borrows take priority and larger restores use reported slab reads. Neither capacity nor zero swap is guaranteed under external memory pressure.

### Residency and adaptive verification

The verification loop samples cumulative ReBAR spin ticks at existing layer boundaries and flushes the last delta after the fence. One pooled EMA per layer uses beta 0.08 and decays on zero samples. No new timestamp queries, per-expert default clocks or submissions. The scoring rule is `heat * (1 + 2 * wait_us / (wait_us + 250))`. Promotion needs at least 1.5 times victim value and a margin of 2 for RAM LFU or 3 at turn boundaries. A 32-committed-token cooldown protects new promotions. Compulsory moves skip both thresholds. Equal-value KV choices favor native shadows then lower physical indices. `--no-stall-weighted-lfu` disables pressure and cooldown while retaining safe placement. `Q4_RESIDENCY_LAYERS=1` prints per-layer counters. A standalone optimized loop measured 71.6 ns for 38 EMA updates including synthetic sample generation. It excludes ReBAR latency, fencing and selection. End-to-end overhead is unknown.

The controller starts at neural depth two. It tracks M2–4 separately for neural and deterministic lookup. The ratio of decayed time to committed tokens uses 0.10 after startup, with a 3% switching margin. New turns, a five-point hit gain and a 64-slot change soften confidence. After 24 eligible M2 rounds it requests M3. Stale probes and M4 exploration use attempt clocks so gated rounds do not manufacture deep measurements. Weak single-token lookup must win on cost or receive a periodic probe. Strong lookup can reach M4 independently. The source and cap freeze before drafting. Conditional processed maxima are evaluated before drawing each extension, including penalties and thinking guards. Failed extensions stay charged to the effective arm. Target verification retains the original residual and Philox paths.

### Desktop Q8 experiment, all candidates discarded

Only specialized M4 FP32 activation paths changed in temporary shaders. Two M2 helpers shared packed weights, retaining row mapping, subgroup order and stride. Four SPIR-V modules passed glslang and spirv-val for Vulkan 1.3. Baseline SPIR-V was restored and compared byte for byte. Desktop fixture measurements are per dispatch. The table uses medians of two A and two B fixture medians in A-B-B-A order where available. Parentheses give min–max. Dense, GDN and QSA use rotating pools. The first failing ISA gate stops pipeline creation, so those candidates have no timing or parity result. GDN and QSA were separately compiled and audited after dense blocked the combined fixture.

| Kernel | A µs | B µs | A GB/s | B GB/s | B VGPR / waves | A→B static v_cvt_f32_ubyte | Bitwise | Decision |
|---|---:|---:|---:|---:|---:|---:|---|---|
| GDN input | 179.65 (178.4–180.9) | — | 150.3 | — | 80 / 12 | 256→64 | unrun | reject ISA |
| QSA QKV | 144.85 (144.8–144.9) | — | 148.05 | — | 80 / 12 | 256→64 | unrun | reject ISA |
| GDN output | 72.0 (71.6–72.4) | — | 123.85 | — | 96 / 10 | 256→64 | unrun | reject ISA |
| HC down | 18.85 (18.5–19.2) | — | 118.35 | — | 96 / 10 | 256→64 | unrun | reject ISA |
| LM padded | 3115 (3105–3125) | 3591.5 (3569–3614) | 173.45 | 150.45 | 64 / 16 | 192→192 | equal | reject speed |
| LM packed | 3023.55 (3010.8–3036.3) | 3554.55 (3544.3–3564.8) | 178.75 | 152.05 | 64 / 16 | 192→192 | see below | reject speed |

All reported ACO variants used Wave32, 0/0 spills, 0 scratch and no cycle reads. Counts span static assembly, including alternate branches. The padded full-vocab LM M4 capture (3,973,120 bytes) matched baseline and passed M1–4 comparisons. Packed timing had no separate byte capture. The LM section finished before the unrelated dense pipeline audit rejected the combined test. No production shader change or throughput gain is claimed.

## Regression and handoff

- `cmake --build build -j6` passed with zero warnings. `git diff --check` and protected-path diff passed.
- `ctest --test-dir build -V --output-on-failure -L 2B_CPU` passed 5/5 with loopback access. Neural gated and mixed Dirac/neural tests each ran 200,000 draws. Maximum joint errors were 0.00054 and 0.00087 with zero allocations. The negative control moved P(0) from 0.800930 to 0.960295 for target 0.8.
- `Q4_CPU_FIXTURES_ONLY=1 ctest --test-dir build -V --output-on-failure -L 1G -E '^test_1g_dense8_50tps_gate$'` passed 4/4, including 67,008 elastic checks. Keep the environment guard on desktop because the CPU test can start a full model if assets are present.
- `RADV_EXPERIMENTAL=transfer_queue ctest --test-dir build -V --output-on-failure -L 2A -E '40layer|264k'` passed 2/2. Labels 1A and 1B passed 3/3 and 5/5.
- `./build/test_slice_a_deltanet_engram_parity` passed 1,211/1,211. Dense/router/DeltaNet measured 252.53/247.36/229.66 GB/s.
- `bash -n docs/verify_slice11b.sh` passed. A non-TTY invocation was rejected before model loading.

Log out of Wayland and run `bash docs/verify_slice11b.sh` on a physical TTY. Set `REFERENCE_BUDGET=1` for the optional 2,000 matrix. Inspect the private summary and logs. Fixed replay commits identical token IDs at synthetic positions, including optional per-group profiling overhead. It does not reproduce a real 110k prefix. Compare natural continuations separately. Check exact CRC at 2,000, repeated logits at 1,024, reset and suffix byte parity, snapshot compatibility, HQ-2, disk misses, restore reads by size, VmSwap, wait per committed token, acceptance and wall throughput. The clean server starts without a synthetic snapshot. All full-model results remain pending.

### Reduced-memory TTY run

The first TTY warmup in `/tmp/tmp.AsGIXavROL/warmup.log` completed with dedicated SDMA. At 12.74 GiB available the guard clamped 1,024 to 512, with 11,592 MiB allocated and 1,512.9 MiB available after boot. The 512 floor cannot guarantee the nominal 2 GiB reserve. The script stopped at the effective-budget check.

For a separate 512-only run use `SLICE11B_BUDGET=512 bash docs/verify_slice11b.sh` after graphical logout. This retains same-budget determinism, replay, natural generation and a clean server. It skips reference CRC, 1,024 lifecycle and cross-budget validation. Both script branches were tested with mock executables only. The default run still requires the original budgets.

## Reduced TTY measurements, 512 native RAM slots

Source `/tmp/tmp.SXFa61Svfk/`, through the 88,041-token prompt. Both cold launches produced identical FP32 files with fast prefill CRC32C `bf806b5d` and zero repeat difference. This is specific to the 512 layout. Dedicated SDMA was active. The server reported 11,592 MiB pool, peak sampled RSS 12,907.2 MiB, minimum sampled MemAvailable 798.3 MiB, zero sampled VmSwap, zero decode disk misses and zero HQ-2 violations.

| Coding depth | Legacy cold / warm tok/s | Weighted cold / warm tok/s |
|---|---:|---:|
| 2 | 61.63 / 68.55 | 62.63 / 66.98 |
| 3 | 54.94 / 68.42 | 53.52 / 67.64 |
| Auto | 60.53 / 63.53 | 56.96 / 72.88 |

Weighted auto warm recorded 95/113/13 M2/M3/M4 rounds, 2.17 committed per round, 29.89 ms/round and 2.9189 ms wait/token. All six legacy/weighted continuations differed. These single natural runs cannot isolate the policy effect.

| Fixed replay | Legacy → weighted wait ms/token | Legacy → weighted tok/s |
|---|---:|---:|
| 0 M2 | 4.4209 → 4.3757 | 65.39 → 70.62 |
| 0 M3 | 4.0887 → 4.0267 | 85.38 → 85.78 |
| 110k M2 | 5.0970 → 5.0331 | 64.22 → 64.67 |
| 110k M3 | 4.7429 → 4.7280 | 78.07 → 71.08 |

At 110k M3, cumulative GPU time rose from 4,028 to 4,678 ms across 512 tokens. The separate CPU profile measured M2/M3 waits of 14.892/21.923 ms per round. Weighted replay gains remain small.

Across 18 completed turns the server generated 28,253 tokens at approximately 52.53 tok/s excluding prefill. Seven 49-slot restores and one 75-slot restore used RAM only (7.79–8.10 and 11.69 ms). Two large suffixes borrowed 371 slots and read 178 and 222 native slabs. Four history divergences triggered 578.6 seconds of full prefill combined, including two with only 65 and 12 tokens of the previous live history beyond the shared prefix. No 1,024 or 2,000 sign-off follows from this run.

## Slice 11A log appendix

```text
2-cold.log [qwen4_decode] mode=headless-264k mtp_depth=2 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.00 pld=1 dispatches=683 committed_tok_s=54.06 (verify_slot_tok_s=67.49) avg_round_ms=36.01 (verify_ms=34.59 draft_ms=1.05 rb_ms=0.22) mtp_mean_accepted=1.95 (m2=153 m3=99 m4=0 d1_skip=88 d1_drop=28 d2_drop=0) pld_hits=41 pld_acc=29 pld_saved_ms=55.7 emitted=512/614 vram_hits=95848 cpu_misses=100632 disk_misses=0
2-warm.log [qwen4_decode] mode=headless-264k mtp_depth=2 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.00 pld=1 dispatches=683 committed_tok_s=70.22 (verify_slot_tok_s=85.98) avg_round_ms=29.64 (verify_ms=28.08 draft_ms=1.21 rb_ms=0.19) mtp_mean_accepted=2.09 (m2=118 m3=115 m4=0 d1_skip=68 d1_drop=29 d2_drop=0) pld_hits=20 pld_acc=18 pld_saved_ms=31.2 emitted=512/594 vram_hits=127451 cpu_misses=62629 disk_misses=0
3-cold.log [qwen4_decode] mode=headless-264k mtp_depth=3 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.55 pld=1 dispatches=683 committed_tok_s=59.21 (verify_slot_tok_s=76.27) avg_round_ms=41.57 (verify_ms=40.22 draft_ms=0.95 rb_ms=0.22) mtp_mean_accepted=2.47 (m2=73 m3=18 m4=107 d1_skip=35 d1_drop=14 d2_drop=7) pld_hits=81 pld_acc=156 pld_saved_ms=194.5 emitted=512/638 vram_hits=93382 cpu_misses=110778 disk_misses=0
3-warm.log [qwen4_decode] mode=headless-264k mtp_depth=3 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.55 pld=1 dispatches=683 committed_tok_s=57.16 (verify_slot_tok_s=75.94) avg_round_ms=38.28 (verify_ms=36.69 draft_ms=1.17 rb_ms=0.24) mtp_mean_accepted=2.19 (m2=119 m3=19 m4=87 d1_skip=60 d1_drop=32 d2_drop=10) pld_hits=58 pld_acc=82 pld_saved_ms=129.9 emitted=512/652 vram_hits=126381 cpu_misses=82259 disk_misses=0
auto-cold.log [qwen4_decode] mode=headless-264k mtp_depth=3 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.55 pld=1 dispatches=683 committed_tok_s=61.31 (verify_slot_tok_s=73.50) avg_round_ms=32.62 (verify_ms=31.35 draft_ms=0.95 rb_ms=0.16) mtp_mean_accepted=2.00 (m2=192 m3=11 m4=40 d1_skip=13 d1_drop=5 d2_drop=4) pld_hits=34 pld_acc=37 pld_saved_ms=55.1 emitted=512/590 vram_hits=105421 cpu_misses=83379 disk_misses=0
auto-warm.log [qwen4_decode] mode=headless-264k mtp_depth=3 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.55 pld=1 dispatches=683 committed_tok_s=60.95 (verify_slot_tok_s=73.89) avg_round_ms=28.38 (verify_ms=27.34 draft_ms=0.76 rb_ms=0.17) mtp_mean_accepted=1.73 (m2=256 m3=14 m4=6 d1_skip=7 d1_drop=8 d2_drop=2) pld_hits=51 pld_acc=34 pld_saved_ms=50.1 emitted=512/598 vram_hits=117718 cpu_misses=73642 disk_misses=0
cpu-0.log M=1 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-0.log L02 5.0 5.0 1.0/4.0 5.0/0.0/0.0/0.0 258.47 47.36 211.11 4.09
cpu-0.log L03 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 277.79 40.30 237.49 3.84
cpu-0.log L04 4.0 4.0 1.0/3.0 4.0/0.0/0.0/0.0 193.25 54.79 138.45 2.96
cpu-0.log L05 5.0 5.0 0.0/5.0 5.0/0.0/0.0/0.0 235.11 46.46 188.65 3.32
cpu-0.log L06 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 298.77 39.37 259.40 3.98
cpu-0.log L07 6.0 6.0 1.0/5.0 6.0/0.0/0.0/0.0 293.38 39.62 253.76 3.68
cpu-0.log L08 6.0 6.0 4.0/2.0 6.0/0.0/0.0/0.0 311.13 39.43 271.69 4.19
cpu-0.log L09 1.0 1.0 0.0/1.0 1.0/0.0/0.0/0.0 48.29 47.21 1.08 1.46
cpu-0.log L10 2.0 2.0 0.0/2.0 2.0/0.0/0.0/0.0 100.50 69.96 30.53 2.07
cpu-0.log L11 4.0 4.0 1.0/3.0 4.0/0.0/0.0/0.0 193.90 52.86 141.04 3.10
cpu-0.log L12 5.0 5.0 1.0/4.0 5.0/0.0/0.0/0.0 240.85 47.00 193.85 3.30
cpu-0.log L13 5.0 5.0 0.0/5.0 5.0/0.0/0.0/0.0 236.07 47.72 188.35 3.27
cpu-0.log L14 5.0 5.0 2.0/3.0 5.0/0.0/0.0/0.0 247.59 46.47 201.12 3.97
cpu-0.log L15 7.0 7.0 0.0/7.0 7.0/0.0/0.0/0.0 330.95 31.54 299.41 4.65
cpu-0.log L16 5.0 5.0 0.0/5.0 5.0/0.0/0.0/0.0 239.16 47.36 191.80 3.43
cpu-0.log L17 5.0 5.0 0.0/5.0 5.0/0.0/0.0/0.0 233.46 47.05 186.41 3.34
cpu-0.log L18 3.0 3.0 1.0/2.0 3.0/0.0/0.0/0.0 150.34 61.92 88.41 2.41
cpu-0.log L19 3.0 3.0 0.0/3.0 3.0/0.0/0.0/0.0 149.07 60.96 88.11 2.26
cpu-0.log L20 3.0 3.0 1.0/2.0 3.0/0.0/0.0/0.0 147.08 63.20 83.88 2.56
cpu-0.log L21 4.0 4.0 0.0/4.0 4.0/0.0/0.0/0.0 184.54 53.46 131.08 2.99
cpu-0.log L22 3.0 3.0 3.0/0.0 3.0/0.0/0.0/0.0 164.11 60.90 103.21 2.67
cpu-0.log L23 2.0 2.0 0.0/2.0 2.0/0.0/0.0/0.0 95.72 68.16 27.56 2.00
cpu-0.log L24 4.0 4.0 0.0/4.0 4.0/0.0/0.0/0.0 196.41 54.87 141.55 2.73
cpu-0.log L25 3.0 3.0 1.0/2.0 3.0/0.0/0.0/0.0 146.80 60.45 86.35 2.74
cpu-0.log L26 3.0 3.0 2.0/1.0 3.0/0.0/0.0/0.0 157.31 63.21 94.09 2.95
cpu-0.log L27 4.0 4.0 0.0/4.0 4.0/0.0/0.0/0.0 184.78 52.80 131.99 2.85
cpu-0.log L28 3.0 3.0 2.0/1.0 3.0/0.0/0.0/0.0 156.12 61.02 95.09 2.51
cpu-0.log L29 7.0 7.0 3.0/4.0 7.0/0.0/0.0/0.0 345.29 32.57 312.72 5.57
cpu-0.log L30 7.0 7.0 2.0/5.0 7.0/0.0/0.0/0.0 342.58 31.37 311.21 4.57
cpu-0.log L31 3.0 3.0 0.0/3.0 3.0/0.0/0.0/0.0 148.71 62.56 86.15 2.51
cpu-0.log L32 4.0 4.0 1.0/3.0 4.0/0.0/0.0/0.0 209.04 54.72 154.32 2.99
cpu-0.log L33 3.0 3.0 0.0/3.0 3.0/0.0/0.0/0.0 154.09 63.05 91.04 2.68
cpu-0.log L34 0.0 0.0 0.0/0.0 0.0/0.0/0.0/0.0 0.00 0.00 0.00 0.00
cpu-0.log L35 3.0 3.0 1.0/2.0 3.0/0.0/0.0/0.0 152.18 60.58 91.60 2.25
cpu-0.log L36 3.0 3.0 0.0/3.0 3.0/0.0/0.0/0.0 147.29 62.92 84.37 2.47
cpu-0.log L37 4.0 4.0 1.0/3.0 4.0/0.0/0.0/0.0 199.12 54.65 144.47 3.03
cpu-0.log L38 3.0 3.0 3.0/0.0 3.0/0.0/0.0/0.0 161.29 61.05 100.24 2.83
cpu-0.log L39 4.0 4.0 4.0/0.0 4.0/0.0/0.0/0.0 205.59 53.91 151.68 2.97
cpu-0.log M=2 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-0.log L02 11.0 13.0 2.0/9.0 9.0/2.0/0.0/0.0 572.10 50.25 521.85 10.17
cpu-0.log L03 11.0 12.0 1.0/10.0 10.0/1.0/0.0/0.0 520.80 54.05 466.75 8.12
cpu-0.log L04 9.0 12.0 1.0/8.0 6.0/3.0/0.0/0.0 444.15 60.00 384.15 7.60
cpu-0.log L05 10.0 12.0 0.0/10.0 8.0/2.0/0.0/0.0 478.64 54.75 423.89 7.55
cpu-0.log L06 11.0 13.0 0.0/11.0 9.0/2.0/0.0/0.0 521.45 51.60 469.85 7.82
cpu-0.log L07 11.0 13.0 2.0/9.0 9.0/2.0/0.0/0.0 544.56 46.63 497.93 8.32
cpu-0.log L08 10.0 13.0 6.0/4.0 7.0/3.0/0.0/0.0 506.11 47.77 458.35 8.37
cpu-0.log L09 3.0 4.0 0.0/3.0 2.0/1.0/0.0/0.0 149.00 109.54 39.45 3.73
cpu-0.log L10 3.0 3.0 0.0/3.0 3.0/0.0/0.0/0.0 143.88 102.13 41.75 3.56
cpu-0.log L11 5.0 6.0 1.0/4.0 4.0/1.0/0.0/0.0 245.60 93.12 152.48 4.76
cpu-0.log L12 6.0 8.0 2.0/4.0 4.0/2.0/0.0/0.0 298.20 79.17 219.03 5.45
cpu-0.log L13 8.0 8.0 0.0/8.0 8.0/0.0/0.0/0.0 372.63 86.43 286.20 5.58
cpu-0.log L14 11.0 11.0 5.0/6.0 11.0/0.0/0.0/0.0 538.87 56.59 482.28 7.75
cpu-0.log L15 10.0 12.0 0.0/10.0 8.0/2.0/0.0/0.0 471.84 53.92 417.92 6.92
cpu-0.log L16 7.0 10.0 0.0/7.0 4.0/3.0/0.0/0.0 334.48 55.78 278.71 6.16
cpu-0.log L17 5.0 6.0 0.0/5.0 4.0/1.0/0.0/0.0 241.14 91.86 149.28 4.57
cpu-0.log L18 7.0 8.0 2.0/5.0 6.0/1.0/0.0/0.0 344.37 80.32 264.05 6.16
cpu-0.log L19 6.0 7.0 0.0/6.0 5.0/1.0/0.0/0.0 281.39 85.52 195.87 5.11
cpu-0.log L20 7.0 8.0 1.0/6.0 6.0/1.0/0.0/0.0 333.14 78.59 254.55 5.67
cpu-0.log L21 6.0 8.0 0.0/6.0 4.0/2.0/0.0/0.0 289.51 84.04 205.47 5.53
cpu-0.log L22 4.0 5.0 4.0/0.0 3.0/1.0/0.0/0.0 216.54 101.59 114.95 4.37
cpu-0.log L23 3.0 4.0 0.0/3.0 2.0/1.0/0.0/0.0 146.61 98.37 48.24 3.46
cpu-0.log L24 5.0 7.0 0.0/5.0 3.0/2.0/0.0/0.0 244.69 76.41 168.28 4.87
cpu-0.log L25 7.0 7.0 1.0/6.0 7.0/0.0/0.0/0.0 345.33 87.90 257.43 5.66
cpu-0.log L26 8.0 9.0 3.0/5.0 7.0/1.0/0.0/0.0 389.18 85.48 303.69 6.20
cpu-0.log L27 7.0 9.0 0.0/7.0 5.0/2.0/0.0/0.0 337.56 64.87 272.69 5.49
cpu-0.log L28 8.0 10.0 2.0/6.0 6.0/2.0/0.0/0.0 398.62 71.11 327.51 6.57
cpu-0.log L29 11.0 13.0 3.0/8.0 9.0/2.0/0.0/0.0 528.63 49.99 478.64 8.42
cpu-0.log L30 15.0 15.0 2.0/13.0 15.0/0.0/0.0/0.0 712.71 34.82 677.89 9.96
cpu-0.log L31 4.0 5.0 0.0/4.0 3.0/1.0/0.0/0.0 197.20 97.43 99.77 3.96
cpu-0.log L32 8.0 10.0 1.0/7.0 6.0/2.0/0.0/0.0 389.65 69.47 320.19 6.47
cpu-0.log L33 6.0 7.0 0.0/6.0 5.0/1.0/0.0/0.0 284.50 95.31 189.19 4.93
cpu-0.log L34 3.0 3.0 0.0/3.0 3.0/0.0/0.0/0.0 153.08 124.01 29.07 3.46
cpu-0.log L35 5.0 7.0 2.0/3.0 3.0/2.0/0.0/0.0 250.12 79.49 170.63 4.65
cpu-0.log L36 7.0 8.0 0.0/7.0 6.0/1.0/0.0/0.0 332.68 83.38 249.29 5.21
cpu-0.log L37 6.0 8.0 2.0/4.0 4.0/2.0/0.0/0.0 297.27 84.96 212.31 5.15
cpu-0.log L38 7.0 9.0 7.0/0.0 5.0/2.0/0.0/0.0 370.26 75.45 294.81 6.52
cpu-0.log L39 8.0 10.0 8.0/0.0 6.0/2.0/0.0/0.0 413.93 68.14 345.79 6.79
cpu-0.log M=3 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-0.log L02 18.0 21.0 3.0/15.0 15.0/3.0/0.0/0.0 903.11 54.77 848.33 15.52
cpu-0.log L03 16.0 19.0 1.0/15.0 14.0/1.0/1.0/0.0 806.31 63.87 742.44 11.58
cpu-0.log L04 15.0 18.0 1.0/14.0 12.0/3.0/0.0/0.0 750.09 83.19 666.89 10.49
cpu-0.log L05 16.0 19.0 0.0/16.0 14.0/1.0/1.0/0.0 798.73 60.11 738.61 10.98
cpu-0.log L06 17.0 20.0 0.0/17.0 15.0/1.0/1.0/0.0 843.05 64.04 779.01 11.57
cpu-0.log L07 17.0 20.0 2.0/15.0 14.0/3.0/0.0/0.0 869.88 58.13 811.75 11.86
cpu-0.log L08 17.0 21.0 6.0/11.0 14.0/2.0/1.0/0.0 871.55 50.33 821.21 12.44
cpu-0.log L09 9.0 10.0 0.0/9.0 8.0/1.0/0.0/0.0 441.12 116.33 324.79 7.83
cpu-0.log L10 10.0 10.0 0.0/10.0 10.0/0.0/0.0/0.0 499.44 110.83 388.61 7.05
cpu-0.log L11 10.0 11.0 1.0/9.0 9.0/1.0/0.0/0.0 503.77 115.75 388.03 7.70
cpu-0.log L12 11.0 13.0 3.0/8.0 9.0/2.0/0.0/0.0 582.43 106.32 476.11 9.23
cpu-0.log L13 10.0 12.0 0.0/10.0 8.0/2.0/0.0/0.0 498.12 104.64 393.48 7.69
cpu-0.log L14 18.0 18.0 6.0/12.0 18.0/0.0/0.0/0.0 904.46 66.98 837.48 12.56
cpu-0.log L15 18.0 20.0 0.0/18.0 16.0/2.0/0.0/0.0 886.38 58.07 828.31 12.29
cpu-0.log L16 13.0 17.0 0.0/13.0 9.0/4.0/0.0/0.0 640.89 64.30 576.59 10.11
cpu-0.log L17 8.0 10.0 0.0/8.0 6.0/2.0/0.0/0.0 410.27 109.45 300.83 7.15
cpu-0.log L18 13.0 16.0 3.0/10.0 11.0/1.0/1.0/0.0 662.49 83.88 578.61 10.06
cpu-0.log L19 11.0 14.0 0.0/11.0 8.0/3.0/0.0/0.0 555.41 92.70 462.71 8.83
cpu-0.log L20 14.0 16.0 1.0/13.0 12.0/2.0/0.0/0.0 660.80 85.20 575.60 9.80
cpu-0.log L21 13.0 16.0 0.0/13.0 10.0/3.0/0.0/0.0 668.24 87.62 580.61 9.50
cpu-0.log L22 6.0 8.0 4.0/2.0 5.0/0.0/1.0/0.0 331.87 141.51 190.36 6.40
cpu-0.log L23 7.0 8.0 1.0/6.0 6.0/1.0/0.0/0.0 348.48 126.78 221.69 6.58
cpu-0.log L24 11.0 15.0 1.0/10.0 8.0/2.0/1.0/0.0 559.03 80.64 478.39 8.75
cpu-0.log L25 14.0 15.0 1.0/13.0 13.0/1.0/0.0/0.0 695.56 91.18 604.39 9.69
cpu-0.log L26 14.0 17.0 3.0/11.0 11.0/3.0/0.0/0.0 715.70 89.18 626.52 10.82
cpu-0.log L27 14.0 17.0 0.0/14.0 11.0/3.0/0.0/0.0 710.35 68.10 642.25 9.92
cpu-0.log L28 13.0 16.0 2.0/11.0 10.0/3.0/0.0/0.0 691.67 86.61 605.05 9.55
cpu-0.log L29 17.0 20.0 4.0/13.0 15.0/1.0/1.0/0.0 827.40 57.00 770.40 12.87
cpu-0.log L30 20.0 23.0 2.0/18.0 17.0/3.0/0.0/0.0 953.37 39.35 914.01 14.45
cpu-0.log L31 9.0 11.0 0.0/9.0 7.0/2.0/0.0/0.0 428.71 112.14 316.57 7.56
cpu-0.log L32 14.0 17.0 1.0/13.0 11.0/3.0/0.0/0.0 669.21 79.34 589.87 9.98
cpu-0.log L33 9.0 13.0 0.0/9.0 6.0/2.0/1.0/0.0 441.29 117.81 323.48 7.91
cpu-0.log L34 8.0 9.0 0.0/8.0 7.0/1.0/0.0/0.0 397.72 135.87 261.85 6.81
cpu-0.log L35 9.0 11.0 2.0/7.0 7.0/2.0/0.0/0.0 439.11 107.33 331.77 7.91
cpu-0.log L36 11.0 14.0 0.0/11.0 9.0/1.0/1.0/0.0 529.66 98.67 430.99 8.63
cpu-0.log L37 9.0 14.0 2.0/7.0 6.0/1.0/2.0/0.0 456.47 96.28 360.19 8.78
cpu-0.log L38 13.0 16.0 13.0/0.0 10.0/3.0/0.0/0.0 689.75 89.11 600.64 10.99
cpu-0.log L39 13.0 16.0 13.0/0.0 10.0/3.0/0.0/0.0 681.14 89.18 591.96 10.05
cpu-0.log M=4 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-0.log L02 22.0 29.0 3.0/19.0 16.0/5.0/1.0/0.0 1093.45 61.22 1032.23 20.04
cpu-0.log L03 20.0 25.0 2.0/18.0 17.0/2.0/0.0/1.0 1013.42 81.28 932.15 14.11
cpu-0.log L04 19.0 22.0 1.0/18.0 16.0/3.0/0.0/0.0 892.76 106.92 785.84 12.97
cpu-0.log L05 20.0 26.0 0.0/20.0 16.0/3.0/0.0/1.0 992.66 65.49 927.17 14.20
cpu-0.log L06 22.0 27.0 0.0/22.0 19.0/1.0/2.0/0.0 1061.73 79.81 981.92 14.82
cpu-0.log L07 21.0 25.0 2.0/19.0 17.0/4.0/0.0/0.0 997.89 86.61 911.28 14.84
cpu-0.log L08 19.0 28.0 6.0/13.0 13.0/4.0/1.0/1.0 954.57 56.66 897.91 15.42
cpu-0.log L09 11.0 14.0 0.0/11.0 8.0/3.0/0.0/0.0 527.09 142.74 384.35 9.61
cpu-0.log L10 14.0 15.0 0.0/14.0 13.0/1.0/0.0/0.0 679.88 140.68 539.20 9.64
cpu-0.log L11 11.0 15.0 2.0/9.0 8.0/2.0/1.0/0.0 551.04 134.86 416.19 9.59
cpu-0.log L12 12.0 17.0 3.0/9.0 9.0/1.0/2.0/0.0 592.49 132.29 460.20 11.61
cpu-0.log L13 11.0 14.0 0.0/11.0 9.0/1.0/1.0/0.0 529.18 143.23 385.95 9.36
cpu-0.log L14 19.0 21.0 6.0/13.0 17.0/2.0/0.0/0.0 924.85 112.01 812.84 13.98
cpu-0.log L15 19.0 26.0 0.0/19.0 12.0/7.0/0.0/0.0 911.72 72.76 838.96 15.40
cpu-0.log L16 14.0 22.0 1.0/13.0 9.0/2.0/3.0/0.0 687.01 87.65 599.36 12.81
cpu-0.log L17 10.0 13.0 0.0/10.0 7.0/3.0/0.0/0.0 479.76 122.55 357.21 9.06
cpu-0.log L18 15.0 19.0 4.0/11.0 13.0/0.0/2.0/0.0 724.69 116.50 608.19 12.60
cpu-0.log L19 11.0 19.0 0.0/11.0 5.0/4.0/2.0/0.0 546.21 113.26 432.95 12.75
cpu-0.log L20 16.0 22.0 1.0/15.0 12.0/2.0/2.0/0.0 751.53 104.26 647.27 12.78
cpu-0.log L21 15.0 21.0 1.0/14.0 10.0/4.0/1.0/0.0 727.41 107.14 620.27 12.75
cpu-0.log L22 6.0 9.0 4.0/2.0 5.0/0.0/0.0/1.0 355.11 174.85 180.27 7.84
cpu-0.log L23 9.0 10.0 1.0/8.0 8.0/1.0/0.0/0.0 436.74 166.83 269.91 8.24
cpu-0.log L24 14.0 22.0 1.0/13.0 9.0/3.0/1.0/1.0 712.80 95.96 616.84 12.16
cpu-0.log L25 16.0 20.0 1.0/15.0 12.0/4.0/0.0/0.0 761.87 107.67 654.20 12.24
cpu-0.log L26 17.0 22.0 6.0/11.0 14.0/1.0/2.0/0.0 838.83 120.27 718.56 13.01
cpu-0.log L27 15.0 25.0 0.0/15.0 6.0/8.0/1.0/0.0 743.31 73.74 669.57 14.74
cpu-0.log L28 14.0 19.0 2.0/12.0 9.0/5.0/0.0/0.0 672.11 114.69 557.43 11.50
cpu-0.log L29 18.0 24.0 4.0/14.0 13.0/4.0/1.0/0.0 865.81 88.82 776.99 14.31
cpu-0.log L30 21.0 30.0 2.0/19.0 15.0/3.0/3.0/0.0 1061.28 53.44 1007.84 18.25
cpu-0.log L31 10.0 15.0 0.0/10.0 6.0/3.0/1.0/0.0 487.70 124.63 363.07 9.62
cpu-0.log L32 15.0 23.0 1.0/14.0 8.0/6.0/1.0/0.0 742.04 93.01 649.03 12.87
cpu-0.log L33 10.0 16.0 0.0/10.0 6.0/2.0/2.0/0.0 490.33 161.49 328.84 10.02
cpu-0.log L34 9.0 13.0 1.0/8.0 6.0/2.0/1.0/0.0 449.10 163.53 285.57 8.95
cpu-0.log L35 13.0 15.0 4.0/9.0 11.0/2.0/0.0/0.0 635.78 134.29 501.49 10.72
cpu-0.log L36 14.0 20.0 3.0/11.0 10.0/2.0/2.0/0.0 687.66 118.92 568.75 12.24
cpu-0.log L37 12.0 18.0 4.0/8.0 8.0/2.0/2.0/0.0 596.95 118.31 478.64 11.97
cpu-0.log L38 16.0 20.0 16.0/0.0 12.0/4.0/0.0/0.0 845.05 119.77 725.28 13.77
cpu-0.log L39 14.0 18.0 14.0/0.0 10.0/4.0/0.0/0.0 785.55 127.62 657.93 11.63
cpu-110000.log M=1 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-110000.log L02 7.0 7.0 0.0/7.0 7.0/0.0/0.0/0.0 371.84 32.23 339.61 5.03
cpu-110000.log L03 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 322.69 39.00 283.69 3.63
cpu-110000.log L04 6.0 6.0 4.0/2.0 6.0/0.0/0.0/0.0 373.89 38.95 334.95 3.94
cpu-110000.log L05 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 339.58 39.04 300.53 4.18
cpu-110000.log L06 6.0 6.0 2.0/4.0 6.0/0.0/0.0/0.0 338.26 38.81 299.45 3.84
cpu-110000.log L07 7.0 7.0 3.0/4.0 7.0/0.0/0.0/0.0 379.31 31.67 347.64 4.43
cpu-110000.log L08 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 308.36 39.15 269.21 3.78
cpu-110000.log L09 7.0 7.0 1.0/6.0 7.0/0.0/0.0/0.0 370.99 31.76 339.23 4.16
cpu-110000.log L10 2.0 2.0 0.0/2.0 2.0/0.0/0.0/0.0 118.96 72.53 46.43 2.15
cpu-110000.log L11 6.0 6.0 1.0/5.0 6.0/0.0/0.0/0.0 332.86 39.52 293.33 3.94
cpu-110000.log L12 7.0 7.0 0.0/7.0 7.0/0.0/0.0/0.0 365.33 31.76 333.57 3.95
cpu-110000.log L13 5.0 5.0 0.0/5.0 5.0/0.0/0.0/0.0 254.67 45.92 208.75 3.39
cpu-110000.log L14 8.0 8.0 2.0/6.0 8.0/0.0/0.0/0.0 429.43 26.31 403.12 5.56
cpu-110000.log L15 6.0 6.0 3.0/3.0 6.0/0.0/0.0/0.0 340.66 38.68 301.99 4.05
cpu-110000.log L16 3.0 3.0 1.0/2.0 3.0/0.0/0.0/0.0 163.80 61.34 102.47 2.67
cpu-110000.log L17 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 307.30 39.37 267.93 3.84
cpu-110000.log L18 6.0 6.0 3.0/3.0 6.0/0.0/0.0/0.0 321.17 39.13 282.04 4.48
cpu-110000.log L19 5.0 5.0 1.0/4.0 5.0/0.0/0.0/0.0 272.55 47.32 225.23 3.43
cpu-110000.log L20 6.0 6.0 2.0/4.0 6.0/0.0/0.0/0.0 324.53 39.94 284.59 4.26
cpu-110000.log L21 7.0 7.0 2.0/5.0 7.0/0.0/0.0/0.0 372.24 31.50 340.75 4.96
cpu-110000.log L22 7.0 7.0 3.0/4.0 7.0/0.0/0.0/0.0 383.33 32.17 351.16 4.58
cpu-110000.log L23 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 305.20 40.28 264.92 3.82
cpu-110000.log L24 5.0 5.0 0.0/5.0 5.0/0.0/0.0/0.0 254.03 48.22 205.81 3.54
cpu-110000.log L25 4.0 4.0 2.0/2.0 4.0/0.0/0.0/0.0 222.46 54.26 168.20 3.01
cpu-110000.log L26 8.0 8.0 5.0/3.0 8.0/0.0/0.0/0.0 442.56 26.06 416.51 5.71
cpu-110000.log L27 8.0 8.0 2.0/6.0 8.0/0.0/0.0/0.0 438.10 26.74 411.36 4.96
cpu-110000.log L28 5.0 5.0 1.0/4.0 5.0/0.0/0.0/0.0 263.79 47.70 216.09 3.45
cpu-110000.log L29 4.0 4.0 1.0/3.0 4.0/0.0/0.0/0.0 214.47 51.70 162.77 2.97
cpu-110000.log L30 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 307.69 38.81 268.88 3.82
cpu-110000.log L31 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 304.12 39.19 264.93 4.01
cpu-110000.log L32 4.0 4.0 0.0/4.0 4.0/0.0/0.0/0.0 205.91 53.77 152.13 2.90
cpu-110000.log L33 7.0 7.0 1.0/6.0 7.0/0.0/0.0/0.0 365.66 30.79 334.87 4.51
cpu-110000.log L34 8.0 8.0 2.0/6.0 8.0/0.0/0.0/0.0 417.34 25.80 391.55 4.86
cpu-110000.log L35 8.0 8.0 2.0/6.0 8.0/0.0/0.0/0.0 420.83 26.85 393.97 5.06
cpu-110000.log L36 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 314.08 39.34 274.75 4.09
cpu-110000.log L37 7.0 7.0 0.0/7.0 7.0/0.0/0.0/0.0 369.45 31.37 338.08 4.48
cpu-110000.log L38 7.0 7.0 7.0/0.0 7.0/0.0/0.0/0.0 393.03 31.08 361.95 5.64
cpu-110000.log L39 5.0 5.0 5.0/0.0 5.0/0.0/0.0/0.0 286.15 47.14 239.01 4.06
cpu-110000.log M=2 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-110000.log L02 11.0 14.0 0.0/11.0 8.0/3.0/0.0/0.0 580.17 43.90 536.27 13.78
cpu-110000.log L03 10.0 11.0 0.0/10.0 9.0/1.0/0.0/0.0 554.06 55.92 498.15 7.06
cpu-110000.log L04 10.0 12.0 4.0/6.0 8.0/2.0/0.0/0.0 581.97 53.27 528.71 7.47
cpu-110000.log L05 11.0 12.0 0.0/11.0 10.0/1.0/0.0/0.0 576.99 54.44 522.55 7.47
cpu-110000.log L06 9.0 13.0 2.0/7.0 5.0/4.0/0.0/0.0 500.99 46.60 454.39 7.58
cpu-110000.log L07 9.0 12.0 4.0/5.0 6.0/3.0/0.0/0.0 490.60 54.32 436.28 7.15
cpu-110000.log L08 10.0 11.0 3.0/7.0 9.0/1.0/0.0/0.0 544.73 55.97 488.76 6.65
cpu-110000.log L09 8.0 11.0 1.0/7.0 5.0/3.0/0.0/0.0 433.27 67.33 365.93 6.65
cpu-110000.log L10 2.0 2.0 0.0/2.0 2.0/0.0/0.0/0.0 106.27 105.16 1.11 3.35
cpu-110000.log L11 7.0 11.0 1.0/6.0 3.0/4.0/0.0/0.0 390.18 65.10 325.08 6.22
cpu-110000.log L12 10.0 12.0 1.0/9.0 8.0/2.0/0.0/0.0 527.30 53.84 473.45 6.76
cpu-110000.log L13 7.0 9.0 0.0/7.0 5.0/2.0/0.0/0.0 367.86 71.09 296.76 5.46
cpu-110000.log L14 12.0 15.0 6.0/6.0 9.0/3.0/0.0/0.0 665.89 35.06 630.83 10.91
cpu-110000.log L15 7.0 12.0 3.0/4.0 2.0/5.0/0.0/0.0 411.56 58.08 353.48 7.08
cpu-110000.log L16 6.0 8.0 1.0/5.0 4.0/2.0/0.0/0.0 324.66 75.69 248.97 5.51
cpu-110000.log L17 8.0 11.0 1.0/7.0 5.0/3.0/0.0/0.0 430.78 56.55 374.23 6.92
cpu-110000.log L18 8.0 10.0 4.0/4.0 6.0/2.0/0.0/0.0 433.33 66.48 366.85 6.49
cpu-110000.log L19 8.0 12.0 2.0/6.0 4.0/4.0/0.0/0.0 469.83 53.88 415.95 6.82
cpu-110000.log L20 7.0 11.0 2.0/5.0 3.0/4.0/0.0/0.0 392.51 57.11 335.40 6.84
cpu-110000.log L21 12.0 14.0 3.0/9.0 10.0/2.0/0.0/0.0 652.46 38.16 614.29 8.45
cpu-110000.log L22 10.0 12.0 4.0/6.0 8.0/2.0/0.0/0.0 549.43 57.94 491.49 8.01
cpu-110000.log L23 7.0 13.0 1.0/6.0 1.0/6.0/0.0/0.0 397.02 47.69 349.33 6.82
cpu-110000.log L24 8.0 11.0 0.0/8.0 5.0/3.0/0.0/0.0 420.48 56.09 364.39 6.65
cpu-110000.log L25 8.0 9.0 2.0/6.0 7.0/1.0/0.0/0.0 438.84 66.94 371.91 6.42
cpu-110000.log L26 15.0 16.0 7.0/8.0 14.0/1.0/0.0/0.0 814.14 29.45 784.69 11.72
cpu-110000.log L27 13.0 15.0 2.0/11.0 11.0/2.0/0.0/0.0 700.17 34.70 665.47 8.32
cpu-110000.log L28 7.0 9.0 2.0/5.0 5.0/2.0/0.0/0.0 377.96 65.47 312.49 6.09
cpu-110000.log L29 6.0 8.0 1.0/5.0 4.0/2.0/0.0/0.0 328.99 75.26 253.73 5.40
cpu-110000.log L30 9.0 13.0 0.0/9.0 5.0/4.0/0.0/0.0 474.38 47.29 427.09 7.67
cpu-110000.log L31 9.0 11.0 0.0/9.0 7.0/2.0/0.0/0.0 483.81 60.86 422.95 6.94
cpu-110000.log L32 8.0 8.0 0.0/8.0 8.0/0.0/0.0/0.0 414.12 89.04 325.08 6.01
cpu-110000.log L33 12.0 12.0 2.0/10.0 12.0/0.0/0.0/0.0 629.41 59.24 570.17 7.71
cpu-110000.log L34 11.0 13.0 2.0/9.0 9.0/2.0/0.0/0.0 593.08 51.28 541.80 7.87
cpu-110000.log L35 11.0 13.0 4.0/7.0 9.0/2.0/0.0/0.0 591.79 50.02 541.77 8.31
cpu-110000.log L36 10.0 12.0 1.0/9.0 8.0/2.0/0.0/0.0 541.71 55.10 486.61 7.26
cpu-110000.log L37 13.0 13.0 3.0/10.0 13.0/0.0/0.0/0.0 684.91 50.81 634.09 8.39
cpu-110000.log L38 12.0 13.0 12.0/0.0 11.0/1.0/0.0/0.0 683.20 47.22 635.97 8.88
cpu-110000.log L39 12.0 12.0 12.0/0.0 12.0/0.0/0.0/0.0 680.46 53.64 626.81 8.44
cpu-110000.log M=3 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-110000.log L02 17.0 22.0 0.0/17.0 13.0/3.0/1.0/0.0 908.21 47.30 860.91 15.36
cpu-110000.log L03 17.0 18.0 0.0/17.0 16.0/1.0/0.0/0.0 890.22 58.74 831.48 11.09
cpu-110000.log L04 16.0 18.0 5.0/11.0 14.0/2.0/0.0/0.0 843.61 73.26 770.35 11.35
cpu-110000.log L05 17.0 19.0 0.0/17.0 15.0/2.0/0.0/0.0 875.95 58.33 817.63 11.58
cpu-110000.log L06 16.0 20.0 2.0/14.0 12.0/4.0/0.0/0.0 846.23 59.98 786.25 12.23
cpu-110000.log L07 15.0 19.0 5.0/10.0 11.0/4.0/0.0/0.0 814.47 64.23 750.24 11.19
cpu-110000.log L08 15.0 17.0 3.0/12.0 13.0/2.0/0.0/0.0 784.75 78.59 706.16 10.00
cpu-110000.log L09 12.0 17.0 1.0/11.0 8.0/3.0/1.0/0.0 630.37 81.16 549.21 9.93
cpu-110000.log L10 5.0 5.0 0.0/5.0 5.0/0.0/0.0/0.0 272.83 146.56 126.27 5.40
cpu-110000.log L11 8.0 13.0 1.0/7.0 4.0/3.0/1.0/0.0 436.71 98.95 337.76 7.76
cpu-110000.log L12 12.0 17.0 1.0/11.0 8.0/3.0/1.0/0.0 633.67 81.07 552.60 9.55
cpu-110000.log L13 9.0 12.0 0.0/9.0 6.0/3.0/0.0/0.0 463.26 103.39 359.87 7.67
cpu-110000.log L14 18.0 21.0 7.0/11.0 15.0/3.0/0.0/0.0 928.80 49.99 878.81 13.89
cpu-110000.log L15 10.0 16.0 3.0/7.0 5.0/4.0/1.0/0.0 538.46 86.69 451.77 10.57
cpu-110000.log L16 6.0 9.0 1.0/5.0 3.0/3.0/0.0/0.0 323.22 117.14 206.08 6.73
cpu-110000.log L17 9.0 13.0 1.0/8.0 5.0/4.0/0.0/0.0 465.43 97.07 368.36 7.64
cpu-110000.log L18 11.0 14.0 5.0/6.0 9.0/1.0/1.0/0.0 588.96 89.88 499.08 8.83
cpu-110000.log L19 13.0 18.0 3.0/10.0 8.0/5.0/0.0/0.0 688.75 71.44 617.31 10.85
cpu-110000.log L20 13.0 17.0 2.0/11.0 9.0/4.0/0.0/0.0 667.02 75.70 591.32 9.88
cpu-110000.log L21 14.0 17.0 3.0/11.0 11.0/3.0/0.0/0.0 705.53 81.54 623.99 10.09
cpu-110000.log L22 10.0 13.0 4.0/6.0 7.0/3.0/0.0/0.0 512.65 110.97 401.68 8.44
cpu-110000.log L23 7.0 15.0 1.0/6.0 1.0/4.0/2.0/0.0 376.42 88.58 287.84 7.84
cpu-110000.log L24 14.0 17.0 0.0/14.0 11.0/3.0/0.0/0.0 695.78 72.18 623.60 9.80
cpu-110000.log L25 13.0 15.0 2.0/11.0 11.0/2.0/0.0/0.0 660.07 75.31 584.76 9.47
cpu-110000.log L26 20.0 22.0 9.0/11.0 18.0/2.0/0.0/0.0 1005.42 48.05 957.37 16.39
cpu-110000.log L27 18.0 22.0 2.0/16.0 14.0/4.0/0.0/0.0 947.37 47.83 899.53 11.80
cpu-110000.log L28 11.0 14.0 3.0/8.0 9.0/1.0/1.0/0.0 563.14 94.42 468.72 8.98
cpu-110000.log L29 11.0 16.0 5.0/6.0 8.0/1.0/2.0/0.0 575.67 78.94 496.73 9.08
cpu-110000.log L30 14.0 19.0 0.0/14.0 10.0/3.0/1.0/0.0 685.57 61.19 624.39 10.36
cpu-110000.log L31 16.0 18.0 0.0/16.0 14.0/2.0/0.0/0.0 792.37 72.14 720.23 10.24
cpu-110000.log L32 12.0 13.0 0.0/12.0 11.0/1.0/0.0/0.0 589.32 117.76 471.56 8.38
cpu-110000.log L33 16.0 16.0 2.0/14.0 16.0/0.0/0.0/0.0 794.14 92.42 701.72 10.13
cpu-110000.log L34 13.0 16.0 2.0/11.0 10.0/3.0/0.0/0.0 633.13 76.87 556.25 9.01
cpu-110000.log L35 15.0 18.0 6.0/9.0 12.0/3.0/0.0/0.0 751.88 72.84 679.04 11.13
cpu-110000.log L36 15.0 19.0 3.0/12.0 12.0/2.0/1.0/0.0 726.05 67.13 658.92 11.06
cpu-110000.log L37 18.0 20.0 4.0/14.0 16.0/2.0/0.0/0.0 896.35 60.81 835.55 11.54
cpu-110000.log L38 14.0 16.0 14.0/0.0 12.0/2.0/0.0/0.0 791.61 80.74 710.87 10.88
cpu-110000.log L39 16.0 16.0 16.0/0.0 16.0/0.0/0.0/0.0 824.79 84.21 740.57 10.94
cpu-110000.log M=4 mean of 3: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us
cpu-110000.log L02 22.0 29.0 0.0/22.0 17.0/4.0/0.0/1.0 1081.98 53.46 1028.52 18.07
cpu-110000.log L03 21.0 23.0 1.0/20.0 19.0/2.0/0.0/0.0 1006.47 80.56 925.91 13.14
cpu-110000.log L04 20.0 23.0 5.0/15.0 18.0/1.0/1.0/0.0 963.66 89.61 874.05 12.93
cpu-110000.log L05 19.0 25.0 0.0/19.0 14.0/4.0/1.0/0.0 905.49 70.74 834.75 13.76
cpu-110000.log L06 19.0 26.0 2.0/17.0 13.0/5.0/1.0/0.0 924.85 76.68 848.17 14.10
cpu-110000.log L07 16.0 23.0 6.0/10.0 10.0/5.0/1.0/0.0 799.89 90.96 708.93 12.71
cpu-110000.log L08 16.0 22.0 3.0/13.0 11.0/4.0/1.0/0.0 784.02 90.60 693.43 11.81
cpu-110000.log L09 13.0 18.0 1.0/12.0 9.0/3.0/1.0/0.0 620.20 119.37 500.83 10.33
cpu-110000.log L10 6.0 6.0 0.0/6.0 6.0/0.0/0.0/0.0 284.62 181.28 103.35 7.11
cpu-110000.log L11 10.0 15.0 1.0/9.0 6.0/3.0/1.0/0.0 513.58 133.48 380.11 9.09
cpu-110000.log L12 11.0 19.0 1.0/10.0 6.0/3.0/1.0/1.0 573.57 120.45 453.12 10.59
cpu-110000.log L13 10.0 13.0 0.0/10.0 7.0/3.0/0.0/0.0 485.62 143.61 342.01 8.92
cpu-110000.log L14 21.0 25.0 7.0/14.0 18.0/2.0/1.0/0.0 1020.89 83.49 937.40 15.97
cpu-110000.log L15 11.0 19.0 3.0/8.0 6.0/3.0/1.0/1.0 586.00 111.92 474.08 11.22
cpu-110000.log L16 7.0 13.0 1.0/6.0 2.0/4.0/1.0/0.0 362.28 135.37 226.91 8.67
cpu-110000.log L17 9.0 15.0 1.0/8.0 4.0/4.0/1.0/0.0 443.50 132.06 311.44 9.64
cpu-110000.log L18 14.0 17.0 6.0/8.0 12.0/1.0/1.0/0.0 695.61 123.95 571.65 11.27
cpu-110000.log L19 13.0 22.0 3.0/10.0 7.0/3.0/3.0/0.0 667.82 89.31 578.51 12.58
cpu-110000.log L20 14.0 21.0 2.0/12.0 9.0/3.0/2.0/0.0 694.77 87.82 606.95 12.63
cpu-110000.log L21 15.0 21.0 3.0/12.0 9.0/6.0/0.0/0.0 744.61 118.46 626.15 11.83
cpu-110000.log L22 11.0 16.0 4.0/7.0 8.0/1.0/2.0/0.0 555.50 132.53 422.97 10.79
cpu-110000.log L23 8.0 17.0 1.0/7.0 2.0/4.0/1.0/1.0 440.72 121.80 318.92 10.03
cpu-110000.log L24 15.0 21.0 0.0/15.0 10.0/4.0/1.0/0.0 714.21 101.07 613.13 11.76
cpu-110000.log L25 17.0 22.0 3.0/14.0 13.0/3.0/1.0/0.0 852.12 77.31 774.81 12.32
cpu-110000.log L26 22.0 27.0 8.0/14.0 18.0/3.0/1.0/0.0 1068.88 72.88 996.00 18.05
cpu-110000.log L27 22.0 28.0 3.0/19.0 17.0/4.0/1.0/0.0 1050.93 63.52 987.41 15.89
cpu-110000.log L28 13.0 17.0 4.0/9.0 11.0/0.0/2.0/0.0 640.55 125.02 515.53 10.91
cpu-110000.log L29 17.0 24.0 5.0/12.0 13.0/2.0/1.0/1.0 862.11 83.78 778.33 13.47
cpu-110000.log L30 19.0 27.0 3.0/16.0 15.0/1.0/2.0/1.0 969.81 57.54 912.27 14.28
cpu-110000.log L31 22.0 25.0 1.0/21.0 19.0/3.0/0.0/0.0 1032.37 85.06 947.31 13.98
cpu-110000.log L32 17.0 18.0 2.0/15.0 16.0/1.0/0.0/0.0 810.26 133.39 676.87 11.32
cpu-110000.log L33 19.0 20.0 2.0/17.0 18.0/1.0/0.0/0.0 931.24 119.74 811.51 12.46
cpu-110000.log L34 16.0 19.0 6.0/10.0 13.0/3.0/0.0/0.0 784.58 107.85 676.73 11.07
cpu-110000.log L35 17.0 20.0 8.0/9.0 14.0/3.0/0.0/0.0 872.52 103.97 768.55 13.34
cpu-110000.log L36 18.0 27.0 5.0/13.0 11.0/5.0/2.0/0.0 893.05 76.03 817.01 18.01
cpu-110000.log L37 21.0 24.0 5.0/16.0 19.0/1.0/1.0/0.0 1065.91 96.87 969.04 13.99
cpu-110000.log L38 18.0 23.0 18.0/0.0 14.0/3.0/1.0/0.0 985.56 94.38 891.17 15.27
cpu-110000.log L39 17.0 20.0 17.0/0.0 14.0/3.0/0.0/0.0 881.06 114.83 766.23 12.90
gpu-0.log | Kernel Family                     | cnt | M=1 ms | M=2 ms | M=3 ms | M=4 ms | M=1 GB/s | M=2 GB/s | M=3 GB/s | M=4 GB/s |
gpu-0.log |-----------------------------------|-----|--------|--------|--------|--------|----------|----------|----------|----------|
gpu-0.log | preamble (setup + embed_hc)       |   2 |  0.004 |  0.005 |  0.006 |  0.006 |        - |        - |        - |        - |
gpu-0.log | hc_pre_mix_rebar_merge (raw)      |  41 |  6.198 | 11.394 | 20.687 | 24.599 |        - |        - |        - |        - |
gpu-0.log | hc_post_mixer_pre_moe             |  40 |  0.397 |  0.400 |  0.398 |  0.402 |        - |        - |        - |        - |
gpu-0.log | hc_wdown_q8 (81x, 172.1 MiB)      |  81 |  0.917 |  1.109 |  1.337 |  1.578 |    196.9 |    162.7 |    135.0 |    114.4 |
gpu-0.log | hc_wup_combine_q8 (81x)           |  81 |  0.932 |  1.021 |  1.169 |  1.296 |    193.6 |    176.8 |    154.3 |    139.3 |
gpu-0.log | gdn_inproj_q8 (30x, 772.5 MiB)    |  30 |  3.382 |  3.713 |  3.839 |  6.062 |    239.5 |    218.2 |    211.0 |    133.6 |
gpu-0.log | gdn_conv1d_silu_l2norm (30x)      |  30 |  0.066 |  0.089 |  0.110 |  0.128 |        - |        - |        - |        - |
gpu-0.log | gated_deltanet_decode (30x)       |  30 |  0.389 |  0.483 |  0.561 |  0.640 |        - |        - |        - |        - |
gpu-0.log | gdn_out_proj_q8 (30x, 255 MiB)    |  30 |  1.142 |  1.385 |  1.840 |  2.216 |    234.1 |    193.1 |    145.3 |    120.7 |
gpu-0.log | qsa_qkv_idx_q8 (10x, 204.5MiB)    |  10 |  0.906 |  1.007 |  1.031 |  1.647 |    236.6 |    213.0 |    208.1 |    130.2 |
gpu-0.log | qsa_rope+idx+attn+splitk (10x)    |  50 |  0.341 |  0.430 |  0.519 |  0.664 |        - |        - |        - |        - |
gpu-0.log | qsa_o_proj_q8 (10x, 85 MiB)       |  10 |  0.407 |  0.442 |  0.487 |  0.550 |    218.8 |    201.8 |    183.0 |    162.0 |
gpu-0.log | router_fp16_gemv_q4 (40x, 40MiB)  |  40 |  0.219 |  0.248 |  0.284 |  0.334 |    191.4 |    169.2 |    147.9 |    125.7 |
gpu-0.log | router_top8_ert_dispatch (40x)    |  40 |  0.298 |  0.409 |  0.498 |  0.625 |        - |        - |        - |        - |
gpu-0.log | moe_nvfp4_gate_up_swiglu (40x)    |  40 |  1.148 |  1.614 |  1.877 |  2.426 |    171.6 |    173.9 |    174.1 |    162.9 |
gpu-0.log | moe_nvfp4_down_proj (40x)         |  40 |  0.577 |  0.850 |  1.001 |  1.237 |    170.8 |    165.2 |    163.1 |    159.7 |
gpu-0.log | shared_q8_gate_up_swiglu (40x)    |  40 |  0.271 |  0.426 |  0.556 |  0.699 |    329.2 |    209.0 |    160.3 |    127.4 |
gpu-0.log | shared_q8_down_proj (40x)         |  40 |  0.064 |  0.102 |  0.145 |  0.193 |    700.3 |    436.1 |    307.0 |    231.4 |
gpu-0.log | engram_l1_poll                    |   1 |  0.020 |  0.037 |  0.054 |  0.072 |        - |        - |        - |        - |
gpu-0.log | engram_l1_key_gemv                |   1 |  0.088 |  0.084 |  0.116 |  0.134 |        - |        - |        - |        - |
gpu-0.log | engram_l1_val_gemv                |   1 |  0.012 |  0.014 |  0.016 |  0.020 |        - |        - |        - |        - |
gpu-0.log | engram_l1_gate_conv               |   1 |  0.120 |  0.144 |  0.151 |  0.177 |        - |        - |        - |        - |
gpu-0.log | final_hc_collapse_q4 (raw)        |   1 |  0.163 |  0.378 |  0.612 |  0.642 |        - |        - |        - |        - |
gpu-0.log | lm_head_q8_gemv_q4 (515.4 MiB)    |   1 |  2.089 |  2.122 |  2.257 |  2.978 |    258.7 |    254.7 |    239.5 |    181.5 |
gpu-0.log | lm_head_argmax_topk (2x)          |   2 |  0.010 |  0.014 |  0.019 |  0.024 |        - |        - |        - |        - |
gpu-0.log |-----------------------------------|-----|--------|--------|--------|--------|----------|----------|----------|----------|
gpu-0.log | hc_pre_mix + final (net of spin)  |  41 |  0.713 |  1.104 |  1.440 |  1.812 |        - |        - |        - |        - |
gpu-0.log | gpu_spin_ms (ReBAR wait)          |   - |  5.647 | 10.669 | 19.858 | 23.429 |        - |        - |        - |        - |
gpu-0.log | BUCKET SUM (net of spin)          | 683 | 14.513 | 17.250 | 19.712 | 25.921 |        - |        - |        - |        - |
gpu-0.log | WHOLE-CB pure_gpu_ms              | 683 | 15.320 | 18.072 | 20.553 | 27.084 |        - |        - |        - |        - |
gpu-0.log | WHOLE-CB cb_gpu_ms (pure + spin)  | 683 | 20.967 | 28.727 | 40.411 | 50.513 |        - |        - |        - |        - |
gpu-110000.log | Kernel Family                     | cnt | M=1 ms | M=2 ms | M=3 ms | M=4 ms | M=1 GB/s | M=2 GB/s | M=3 GB/s | M=4 GB/s |
gpu-110000.log |-----------------------------------|-----|--------|--------|--------|--------|----------|----------|----------|----------|
gpu-110000.log | preamble (setup + embed_hc)       |   2 |  0.004 |  0.005 |  0.006 |  0.006 |        - |        - |        - |        - |
gpu-110000.log | hc_pre_mix_rebar_merge (raw)      |  41 |  9.926 | 15.559 | 22.060 | 26.325 |        - |        - |        - |        - |
gpu-110000.log | hc_post_mixer_pre_moe             |  40 |  0.399 |  0.399 |  0.400 |  0.405 |        - |        - |        - |        - |
gpu-110000.log | hc_wdown_q8 (81x, 172.1 MiB)      |  81 |  0.936 |  1.110 |  1.351 |  1.591 |    192.9 |    162.5 |    133.6 |    113.4 |
gpu-110000.log | hc_wup_combine_q8 (81x)           |  81 |  0.911 |  1.010 |  1.174 |  1.293 |    198.1 |    178.8 |    153.7 |    139.6 |
gpu-110000.log | gdn_inproj_q8 (30x, 772.5 MiB)    |  30 |  3.383 |  3.744 |  3.827 |  6.074 |    239.5 |    216.4 |    211.6 |    133.4 |
gpu-110000.log | gdn_conv1d_silu_l2norm (30x)      |  30 |  0.064 |  0.088 |  0.109 |  0.128 |        - |        - |        - |        - |
gpu-110000.log | gated_deltanet_decode (30x)       |  30 |  0.388 |  0.479 |  0.561 |  0.640 |        - |        - |        - |        - |
gpu-110000.log | gdn_out_proj_q8 (30x, 255 MiB)    |  30 |  1.145 |  1.384 |  1.855 |  2.216 |    233.6 |    193.3 |    144.2 |    120.6 |
gpu-110000.log | qsa_qkv_idx_q8 (10x, 204.5MiB)    |  10 |  0.937 |  1.043 |  1.049 |  1.691 |    228.9 |    205.6 |    204.5 |    126.8 |
gpu-110000.log | qsa_rope+idx+attn+splitk (10x)    |  50 |  1.540 |  1.858 |  2.206 |  2.630 |        - |        - |        - |        - |
gpu-110000.log | qsa_o_proj_q8 (10x, 85 MiB)       |  10 |  0.412 |  0.439 |  0.486 |  0.548 |    216.2 |    203.2 |    183.4 |    162.7 |
gpu-110000.log | router_fp16_gemv_q4 (40x, 40MiB)  |  40 |  0.217 |  0.245 |  0.284 |  0.335 |    193.5 |    171.1 |    147.7 |    125.1 |
gpu-110000.log | router_top8_ert_dispatch (40x)    |  40 |  0.288 |  0.380 |  0.480 |  0.606 |        - |        - |        - |        - |
gpu-110000.log | moe_nvfp4_gate_up_swiglu (40x)    |  40 |  0.747 |  1.165 |  1.670 |  2.231 |    143.7 |    154.9 |    172.3 |    156.5 |
gpu-110000.log | moe_nvfp4_down_proj (40x)         |  40 |  0.353 |  0.591 |  0.879 |  1.104 |    152.0 |    152.8 |    163.7 |    158.1 |
gpu-110000.log | shared_q8_gate_up_swiglu (40x)    |  40 |  0.299 |  0.425 |  0.537 |  0.692 |    298.1 |    209.6 |    166.0 |    128.8 |
gpu-110000.log | shared_q8_down_proj (40x)         |  40 |  0.090 |  0.098 |  0.153 |  0.187 |    496.3 |    456.4 |    291.2 |    238.5 |
gpu-110000.log | engram_l1_poll                    |   1 |  0.020 |  0.037 |  0.054 |  0.071 |        - |        - |        - |        - |
gpu-110000.log | engram_l1_key_gemv                |   1 |  0.084 |  0.082 |  0.114 |  0.134 |        - |        - |        - |        - |
gpu-110000.log | engram_l1_val_gemv                |   1 |  0.013 |  0.014 |  0.017 |  0.021 |        - |        - |        - |        - |
gpu-110000.log | engram_l1_gate_conv               |   1 |  0.124 |  0.146 |  0.151 |  0.176 |        - |        - |        - |        - |
gpu-110000.log | final_hc_collapse_q4 (raw)        |   1 |  0.239 |  0.591 |  0.764 |  0.808 |        - |        - |        - |        - |
gpu-110000.log | lm_head_q8_gemv_q4 (515.4 MiB)    |   1 |  2.086 |  2.120 |  2.255 |  2.945 |    259.0 |    254.9 |    239.7 |    183.5 |
gpu-110000.log | lm_head_argmax_topk (2x)          |   2 |  0.010 |  0.014 |  0.019 |  0.024 |        - |        - |        - |        - |
gpu-110000.log |-----------------------------------|-----|--------|--------|--------|--------|----------|----------|----------|----------|
gpu-110000.log | hc_pre_mix + final (net of spin)  |  41 |  0.696 |  1.065 |  1.414 |  1.783 |        - |        - |        - |        - |
gpu-110000.log | gpu_spin_ms (ReBAR wait)          |   - |  9.468 | 15.085 | 21.411 | 25.349 |        - |        - |        - |        - |
gpu-110000.log | BUCKET SUM (net of spin)          | 683 | 15.147 | 17.941 | 21.052 | 27.533 |        - |        - |        - |        - |
gpu-110000.log | WHOLE-CB pure_gpu_ms              | 683 | 16.012 | 18.805 | 21.980 | 28.623 |        - |        - |        - |        - |
gpu-110000.log | WHOLE-CB cb_gpu_ms (pure + spin)  | 683 | 25.466 | 33.889 | 43.383 | 53.972 |        - |        - |        - |        - |
greedy.log [qwen4_decode] mode=headless-264k mtp_depth=3 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.55 pld=1 dispatches=683 committed_tok_s=51.58 (verify_slot_tok_s=62.95) avg_round_ms=37.04 (verify_ms=35.57 draft_ms=1.05 rb_ms=0.19) mtp_mean_accepted=1.91 (m2=42 m3=13 m4=5 d1_skip=9 d1_drop=5 d2_drop=1) pld_hits=6 pld_acc=7 pld_saved_ms=12.0 emitted=128/150 vram_hits=15634 cpu_misses=32366 disk_misses=0
i8-0.log | WHOLE-CB pure_gpu_ms              | 683 | 15.282 | 18.067 | 20.608 | 27.048 |        - |        - |        - |        - |
i8-0.log | WHOLE-CB cb_gpu_ms (pure + spin)  | 683 | 20.731 | 28.683 | 40.442 | 50.689 |        - |        - |        - |        - |
i8-110000.log | WHOLE-CB pure_gpu_ms              | 683 | 16.098 | 18.787 | 22.050 | 28.577 |        - |        - |        - |        - |
i8-110000.log | WHOLE-CB cb_gpu_ms (pure + spin)  | 683 | 25.779 | 33.920 | 44.012 | 53.632 |        - |        - |        - |        - |
[qwen4_serve][turn] action=cold_reset_prefill prompt=10389 cached=0 pf=26103.3ms (398.0 tok/s) | gen=262 tok (52.9 tok/s) comp=261 reas=151 tools=2 finish=tool_calls | rounds=139 acc=1.88 m2/3/4=117/11/11 pld=47/38 l2_l39_hit=39.1% avg_rnd=35.63ms (gpu=19.75 wait=13.36 draft=0.92) elastic=915 tb_promo=32+0 (80.1ms) disk_miss=0 swap=80060KiB
[qwen4_serve][turn] action=extend_live_suffix prompt=169408 cached=169241 pf=1548.4ms (107.9 tok/s) | gen=594 tok (46.4 tok/s) comp=593 reas=525 tools=1 finish=tool_calls | rounds=329 acc=1.81 m2/3/4=184/143/2 pld=185/137 l2_l39_hit=42.2% avg_rnd=38.95ms (gpu=21.98 wait=14.62 draft=0.71) elastic=337 tb_promo=48+0 (129.9ms) disk_miss=0 swap=768136KiB
[qwen4_serve][turn] action=extend_live_suffix prompt=39068 cached=39051 pf=238.8ms (71.2 tok/s) | gen=256 tok (54.3 tok/s) comp=255 reas=38 tools=0 finish=stop | rounds=125 acc=2.06 m2/3/4=51/74/0 pld=41/26 l2_l39_hit=43.7% avg_rnd=37.72ms (gpu=21.07 wait=13.72 draft=1.21) elastic=811 tb_promo=32+0 (75.8ms) disk_miss=0 swap=740696KiB
stochastic.log [qwen4_decode] mode=headless-264k mtp_depth=3 p_min=0.80 joint_p_min=0.60 d2_jp_min=0.55 pld=1 dispatches=683 committed_tok_s=50.58 (verify_slot_tok_s=61.03) avg_round_ms=35.64 (verify_ms=33.46 draft_ms=1.02 rb_ms=0.15) mtp_mean_accepted=1.80 (m2=53 m3=9 m4=1 d1_skip=13 d1_drop=5 d2_drop=0) pld_hits=7 pld_acc=6 pld_saved_ms=18.4 emitted=128/145 vram_hits=15616 cpu_misses=30784 disk_misses=0
warmup.log | WHOLE-CB pure_gpu_ms              | 683 | 15.288 | 18.041 | 20.553 | 27.084 |        - |        - |        - |        - |
warmup.log | WHOLE-CB cb_gpu_ms (pure + spin)  | 683 | 20.819 | 28.569 | 40.369 | 50.379 |        - |        - |        - |        - |
```
