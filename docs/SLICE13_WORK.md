# Decode Slice 13 work plan

**2026-12-25 · Planning only · Next task 13A.1**

Reduce GPU time waiting for CPU MoE results on the RX 7600 and Ryzen 5600X. Keep the working synchronous server available throughout. Start each session with `git status --short --branch`, read this file and [the Slice 12 quality handoff](SLICE12_QUALITY_HANDOFF.md). See [Slice 12 measurements](DECODE_SLICE_12.md) for the failed M4 split and [Slice 11B](DECODE_SLICE_11B.md) for adaptive depth. Read the architecture spec and implementation plan before changing subsystem boundaries.

## Control and constraints

- Use the original Option C HQ3 manifest, headless-264k, 2000 effective 4.5-bpw RAM slots, CPU MoE INT8 enabled, elastic VRAM, stall-weighted LFU, turn-boundary promotion limit 48, dedicated SDMA, MTP auto, PLD and 49152 draft shortlist. Keep GPU Top-64 and multi-query indexing eligible. Leave .kvc disabled. Fail before measurement on a budget clamp or SDMA fallback.
- Preserve L00–01 pinning, native L38–39, HQ2 guards, no decode disk misses and no process swap. No extra persistent DDR4, no extra VRAM for stagger, no hot-path heap allocations. Measure peak and steady memory, including command buffers. Keep the memory guard. No changes to src/cpu/, Q8 shaders, prefill, packer, model files, clocks, GPU sysfs, lactd or preflight settings.
- Full-model runs belong on the user's physical TTY after graphical logout. Never run them indirectly on desktop via broad CTest labels or the oracle harness. Keep private prompts, traces, manifests and captures outside Git. Temporary directories may disappear. Retain aggregate results and note unavailable inputs.
- For each step build with `cmake --build build -j4`, run focused CPU fixtures and `ctest --test-dir build -L 2B_CPU --output-on-failure` as applicable. Register new tests in CMake. Separate desktop results from pending hardware checks. Stop on quality, parity or memory regressions and return to the previous passing configuration.

## Reference run

Normal server via `bash docs/verify_slice12.sh --serve-only` in a clean shell. Clear inherited SLICE12_DIAGNOSTIC, Q4_FORCE_FULL_LOGITS, Q4_SINGLE_QUERY_INDEXER, Q4_VERIFY_DIRECT_M1 and Q4_VERIFY_HEAD_DIR overrides. The older direct M1 diagnostic is a different control.

Private run `/tmp/tmp.9BAnZ5s2Xs` had 217 shards, 101024 generated tokens and 47153 GPU Top-64 rounds. Overall 57.22 tok/s. Three turns starting above 100k yielded 5389 tokens at 54.72 tok/s. The trace contained 101115 committed records including 21016 at positions >=100000, maximum 121178. No watched IDs or loop triggers. This does not resolve the earlier corruption. One cancelled prefill, 11 busy responses, minimum sampled MemAvailable 331.8 MiB. No swap, disk misses or HQ2 violations.

Round-weighted means were 37.44 ms wall, 21.12 ms GPU compute, 14.32 ms GPU MoE spin and 1.44 ms draft. The 0.56 ms remainder is an accounting residual. One turn starting at 120531 reported 35.8% L2–39 hits, 513 elastic slots and 16.74 ms spin per round. Record exposed wait per committed token as well as per round. Residency and staggering can hide the same wait. Never add their projected gains.

## 13A — Residency at 2000

### 13A.1 — Reproducible offline evaluation

- [ ] Add an offline comparison tool and synthetic fixtures alongside tools/build_opencode_ert_manifest.py. Validate shard order, geometry, model identity, token continuity within turns and 40-layer wait sidecars. Report incomplete data. Exclude captures with unresolved quality hits. Use only the supplied local records.
- [ ] Reproduce the preliminary split by position below 100000 versus >=100000. For L2–39 count eight routes per committed token, rank training counts weighted by 1 + 2w/(w+250), w in microseconds from each shard's end EMA. Preserve template order on ties. Report unweighted held-out route coverage. For independent validation hold out entire later turns or sessions and never share a boundary shard's EMA across train and evaluation.
- [ ] Compare the following preliminary percentages. The last column ranks on evaluation data itself and is only a static upper bound. Static coverage excludes rejected speculative routes and dynamic promotions.

| Slots | Original | OpenCode | Evaluation upper bound |
|---|---:|---:|---:|
| 1098 | 13.55 | 43.41 | 51.08 |
| 1611 | 19.57 | 54.87 | 62.37 |

- [ ] Mirror boot placement in src/runtime/decode_scheduler.cpp. Compare base, elastic and RAM backing independently. Choosing the first 1098 base experts then the first 2000 non-base entries of unchanged ram_4p5_priority displaced 631 members of the original combined native set in the preliminary split. Audit both transition directions by layer, sensitivity rank and weighted traffic. Verify actual boot maps and effective precision after promotions. Unchanged priority does not guarantee identical weights.

### 13A.2 — Isolate the manifest

- [ ] Write a separate candidate. Keep the original immutable. The current builder sorts the entire VRAM list, which also seeds elastic placement. Implement a base-only selection with stable remainder order and report unavoidable downstream changes. Preserve both full permutations and HQ3 RAM priority. Record manifest hashes and training split. Never install a generated manifest automatically.
- [ ] Compare original and candidate with identical synchronous scheduling, fixed token inputs and fresh ERT state per arm. Require repeatability within each fixed layout. Across different effective precisions report logit deltas, top choices, watched-token probabilities and live quality. Do not claim bitwise equivalence across changed weights. Hold the original default pending review of any quality drift.

### 13A.3 — Isolate guard tuning

- [ ] Inspect src/runtime/promo_prefetch.{h,cpp} and the actual 2000-slot partition. Measure exit occupancy, blocked comparisons, Q3 demotions, promotion time, KV relocations, hits and wait/token by context. Test the exit cap, victim score ratio and protection window one at a time. Keep HQ2 exclusions intact. Compare against the same manifest without retuning. Adopt only measured wins after costs. Treat 50–56% late hit rate and 3.5–5.5 ms saved per round as hypotheses.

## 13B — Exact staggered verification

- [ ] Start with sync default and a forced experimental arm. M2 uses 1+1, M3 uses 2+1. M1 and M4 always stay synchronous. M4 shared cold experts can switch from FP32 to INT8 when split. Slice 12 proved only synthetic CPU 2+1 equality for NVFP4 and Q3. Verify M2 independently.
- [ ] Map dependencies in decode_scheduler.cpp, layer_executor.cpp, decode_graph_pipelines.cpp and mtp_orchestrator.cpp. Document mailbox sequence ownership, buffer lifetimes, fences, global token offsets, recurrent dependencies and the legal overlap before writing the second graph. Reuse existing storage. Reject unsafe aliasing. Measure lost batching, multi-query reuse, duplicate expert reads and dispatch cost.
- [ ] Freeze placement across both halves. Preserve canonical accumulation order, causal visibility and rollback indexing. Publish only complete results. Combine trace, LFU, wait and timing contributions once per logical round. Commit only accepted input positions. Test abort, reset, stale sequence and partial completion.
- [ ] At identical placement require memcmp == 0 on full logits for every row, routing IDs and weights, logical committed KV, GDN, convolution, PLE and QSA state. Compare every legal accepted length and subsequent continuation, including positions 0, 17, 110003, block boundaries and near capacity. Cover shared/disjoint routes, both formats, PLD and MTP. Compare defined bytes only. Any mismatch blocks auto mode.
- [ ] Measure matched M2 and M3 time at warm and long contexts. Test the proposed 5–7 and 7–10 ms savings respectively. Keep sync where overlap loses. No speed claim from arithmetic fixtures.

## 13C — Adaptive selection

- [ ] After 13B parity, add proposed --stagger-mode sync|stagger|auto across CLI and server. Force unsupported widths to sync and log actual choices. Keep schedule choice separate from draft depth in include/qwen4/sampler.h and src/server/live_engine_backend.cpp. Freeze policy before random draws. Handle gated depth reductions without resampling.
- [ ] Track decayed total wall time divided by committed tokens per source, width and schedule. Include draft, verification, synchronization and rollback. Try 7/10 ms wait thresholds only as initial hysteresis. Bound exploration, soften stale estimates when capacity or hit rate shifts, and avoid double-counting split halves. Report arm counts, emitted tokens, wait, rollback and cost/token.
- [ ] Test deterministic selection and reset, zero hot-path allocations, identical fixed-seed outputs under matched arithmetic, and >=200000 stochastic draws per case with maximum absolute probability error <0.003 against reference. Include mixed PLD/MTP and a deliberately biased negative control that must fail. Compare auto with both forced arms on held-out workloads.

## 13D — Stochastic TTY sign-off

- [ ] Build docs/verify_slice13.sh incrementally as arms become available. Reuse Slice 12 safeguards, elapsed-time progress, interrupt handling, private output directories, effective-budget checks and summaries. Test with mocked launches and bash -n before TTY use. This script does not exist yet.
- [ ] Keep two-pass --diag-first-token determinism and fixed-token sync/stagger byte comparisons. Skip greedy throughput matrices. Use stochastic thinking settings matching the clean run, temperature 1, top_p 0.95, top_k 20, min_p 0, presence and frequency 0, repetition 1. Record actual flags, seed, layout and binary revision.
- [ ] Run original sync, candidate sync, guard changes, forced stagger and auto in isolated comparisons. Use matched prompts, cold starts and context bands. Repeat in reversed order to check drift. Record tokens divided by total decode seconds, separating prefill, short turns, cancellations and requests starting above 100k. Report acceptance by width, wait/token, hit rate, promotion costs, memory minima, swap, disk, HQ2 and any fallbacks.
- [ ] Finish with natural OpenCode past 100k. Check IDs 176591, 161090 and 208764, repeated digits, alternating loops, premature truncation and malformed tool calls. Review legitimate mentions privately. Stop on unexplained failures. Keep prior control available. No automatic promotion of manifests or defaults.
- [ ] Compare against 57.22 overall and 54.72 above 100k. Proposed goals are 65 overall, 70 preferred, 75 stretch and 65 above 100k. Report actual results even when below target. No extrapolation to 264k without measurement.

## Session log

Append date, commit, completed checkboxes, commands, test results, private artifact location, failed gates and next action at each handoff. Keep implementation, desktop parity and TTY validation distinct.

| Date | Status | Next action |
|---|---|---|
| 2026-12-25 | Slice 12 control and preliminary static estimates recorded. No Slice 13 runtime changes. | Implement 13A.1 and verify the placement simulation before changing defaults. |
