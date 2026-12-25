# Decode Slice 12

Desktop review on 2026-12-23, RX 7600 gfx1102 and Ryzen 5600X. Residency guards, routing capture, compact stochastic sampling and M3/M4 indexer reuse are implemented. Verification remains synchronous. Full-model gains and BF16-relative KLD have not been measured.

## Evidence and revised plan

The [Slice 11B handoff](DECODE_SLICE_11B.md) and the retained TTY logs give the comparison points. The 1024 request in `/tmp/tmp.AsGIXavROL/warmup.log` was clamped to 512. In `/tmp/tmp.SXFa61Svfk/serve.log`, the last cumulative reading was 3150 RAM promotions and 1068.660 ms. The 512 pool was 11592 MiB with 443 exit slots, 64 interior tail slots and five flexible slots. The live run sampled zero swap over 18 turns. Warm CLI coding reached 72.88 tok/s. Different turns and histories prevent inferring victim identity or causal speedups from these totals.

| Position | Pure GPU M1–4 ms | Exposed spin M1–4 ms |
|---|---|---|
| 0 | 15.32 / 18.07 / 20.55 / 27.08 | 5.65 / 10.67 / 19.86 / 23.43 |
| 110000 | 16.11 / 18.79 / 21.97 / 28.80 | 10.67 / 17.06 / 21.66 / 25.63 |

The revised sequence was to observe actual Q3 evictions, certify global candidate selection, isolate the indexer from the rest of attention, then test the split CPU arithmetic before enabling a second graph. The 1.64–2.17 ms gap in accounting includes other host and synchronization work. A 110k query reads about 3.58 MB of index keys and scales per layer, or 35.75 MB over ten layers.

## A. Elastic residency and OpenCode calibration

The selector keeps separate fixed-size candidate lists for interior and exit experts, and separate victim lists by exit status and native shadow. A blocked pair cannot hide the best feasible alternative. The existing score uses heat times `1 + 2*w/(w+250)` for exposed wait EMA w in microseconds, beta 0.08. Disabling weighting keeps the new safety guards.

- Mid-decode exit growth stops at floor(active elastic slots / 5). Occupancy includes protected slots and is updated after each proposed pair. An exit-for-exit swap can still proceed. Boot, KV and turn-boundary choices can leave occupancy above this limit. The guard never evicts an expert to enforce the cap.
- Native RAM candidates require two hits and a score delta of at least two. Native victims retain the 1.5× rule. A Q3 shadow requires 2.25× and 128 committed tokens of protection. Classification uses the actual UringPool partition. The active elastic image is always native NVFP4. Turn-boundary slab promotion keeps 1.5×.
- `blocked_exit_cap` and `blocked_asym_shadow` count rejected comparisons or protected slots, including repeated scans. `mid_decode_slab_evictions` counts completed Q3-shadow demotions. Compare deltas against wait per committed token, effective RAM budget and observed exit occupancy. The cap cannot by itself guarantee higher hit rate or non-increasing KLD.
- The server's optional `--trace-out` records only committed verification rows. Two reusable 512-token buffers hold at most 1360 KiB of records and metadata when enabled. One asynchronous write may be outstanding. Slow storage can impose backpressure at a shard boundary. A turn drains the writer. Existing files are refused. Each v1 shard has a corresponding `.wait_us` file of 40 end-of-shard EMAs. Trace files contain token IDs and should remain private.

Build a separate manifest after a trace session. The script also attempts this on normal server exit.

```bash
python3 tools/build_opencode_ert_manifest.py \
  --template /home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json \
  --output "$logs/ert_manifest_opencode_hq3.json" "$logs"/live*.q4rtr
```

Repeat `--calibration path.q4rtr` to blend normalized live and calibration frequencies 70/30. Traces without sidecars use unit weights. The builder checks model identity across inputs, header CRC, layer order, permutations and exit priority. Stable ties follow the template. The first 1098 ranked L02–39 pairs fill the permanent base on this rig. The runtime pins L00–01 separately and the original RAM priority is preserved. Evaluate a new ranking on held-out sessions before adoption. Changing which interior experts run in 4.5 versus 3.5 bpw can change continuations.

The desktop fixture committed two out of four staged rows 257 times. The resulting 512- and 2-token shards passed the Python reader. Two builds yielded identical JSON with the expected 16 high-wait winners. This was synthetic calibration.

## B. Exact compact sampling

The existing 576-byte aligned output record per token already carries 64 IDs and 64 logits. Stages 2/3 reuse it and an additional 4096 bytes inside reserved GPU scratch. No expert-cache DDR4, extra submit or full-logit transfer is needed on eligible rounds. The CPU still reads the small ReBAR result. Legacy stages 0/1 retain the greedy and confidence path.

A workgroup winner bounds every other member of its bucket. A bucket outside the best 64 winners cannot contribute. For the remaining buckets a runner-up upper bound identifies possible challengers. Rescanning them, excluding the original winner, and merging by descending logit and ascending real token ID gives the exact global set. Heavy ties and compaction overflow use bounded repeated merges. No sampled token is retrospectively discarded.

Eligible requests have positive finite temperature, positive top-k with room for the possible EOT ban, and neutral presence, frequency and repetition penalties. The two stochastic loops reuse processed weights, pre-draw gates, Philox streams and ascending-ID residual accumulation. Tokens outside the processed target support have zero positive residual. Unsupported configurations use dense readback. Set `Q4_FORCE_FULL_LOGITS=1` to compare. Server logs report compact and full stochastic round counts.

The GPU fixture compared all 64 IDs and logit bits for M1–4, ties, concentrated maxima, negative values, NaN masking and the 49152 shortlist. The original serial rescan measured 104.28 µs for dispersed M4. The final implementation measured 33.60 and 46.88 µs in separate runs (median of 11). All-tie single samples took 46.84 and 62.88 µs. The 35 µs target is **not consistently met**. A subgroup-max alternative hit 64 VGPR and failed the existing 32-VGPR pipeline limit.

Full versus compact CPU proposal processing measured 537.09 versus 0.309 µs on the 248320 fixture. Tests cover top-k 1/20/63 with temperature, min-p, top-p, guarded EOT, sparse proposals and residual draws. The compact mixed adaptive/Dirac test gave maximum joint error 0.00055 over 200000 draws with zero allocations. The largest joint error among all suites was 0.00088. The biased control shifted 0.800930 to 0.960295.

## D. QSA indexer

Each 128-workgroup grid processes up to two pages per group. Two independent 16-bit histogram counters share each LDS word. The maximum per query is 1024, so no carry can leak into the adjacent counter. The original per-query arithmetic, mask, score ordering and Top-512 selector are retained. Static command buffers are keyed by M. The M1 and M2 graphs retain the single-query dispatch. Set `Q4_SINGLE_QUERY_INDEXER=1` to force that dispatch for M3/M4 too.

Ten-layer medians in µs from alternating A B B A trials use disjoint layer pages and score regions. The rejected M2 result comes from the isolated prototype. M3 and M4 use the integrated signed-key fixture. Selection uses at least 20% lower latency at both long lengths.

| M | Position 0 | 110000 | 264000 | Decision |
|---|---:|---:|---:|---|
| 2 | 24.21 → 10.03 | 291.28 → 238.46 | 710.52 → 574.46 | Discard |
| 3 | 34.04 → 14.69 | 439.16 → 322.38 | 1061.39 → 763.70 | Keep |
| 4 | 44.90 → 16.93 | 585.83 → 407.01 | 1385.98 → 938.77 | Keep |

Scores and selected IDs matched by memcmp at 0, 17, 2048, 65536, 105000, 110000, 110003, 132000, 264000 and a 264001 zero-key tie case. These timings exclude the remainder of attention. M4 saved 0.179 ms at 110k and 0.447 ms at 264k.

| RX 7600 pipeline | Wave | VGPR | Waves/SIMD | LDS bytes | Spills | Scratch bytes | Cycle reads |
|---|---:|---:|---:|---:|---|---:|---:|
| LM argmax and exact Top-64 | 32 | 32 | 16 | 4096 | 0/0 | 0 | 0 |
| Indexer single-query | 32 | 64 | 16 | 8192 | 0/0 | 0 | 0 |
| Indexer M2 prototype | 32 | 64 | 16 | 8192 | 0/0 | 0 | 0 |
| Indexer M3 and M4 | 32 | 64 | 16 | 16384 | 0/0 | 0 | 0 |

## C. Staggered execution gate failed

A legal cold route shared across all four positions reaches `service_cpu_moe_request` with effective M4. Production uses FP32 activations there. Two independently serviced pairs each select INT8. Synthetic expert results from `test_1g_cpu_int8_parity_and_speed` follow.

| Format | 2+1 max difference | Independent 2+2 max difference | Split with original precision |
|---|---:|---:|---|
| NVFP4 | 0 | 0.0318411887 | memcmp equal |
| Q3 | 0 | 0.000410232693 | memcmp equal |

The first half cannot determine whether both later tokens will select a shared expert. An exact design must retain first-half contributions for ambiguous masks until the second route is available, then evaluate or recompute with the synchronous precision and accumulate in canonical order before signaling completion. This changes the projected overlap. The three-slot conv and indexer rollback buffers must also suppress a write at global token index three.

No staggered mailbox, graph, controller or CLI switch is enabled. The M3 CPU result alone does not establish whole-graph equality. Full-logit and state parity, all rejection lengths, 17/110003 partial-block rollback and speedups are unverified. There is no staggered performance matrix in the script.

## Verification

CMake build with -Werror and both shader validations passed. Desktop results were 2B_CPU 5/5, guarded 1G 4/4, filtered 2A 2/2, 1A 3/3, 1B 5/5, Slice A 1211/1211 and Slice B 64865/64865. The elastic fixture passed 90632 checks. An initial startup self-test timeout cleared on retry. The protected path diff and whitespace checks passed.

Keep `Q4_CPU_FIXTURES_ONLY=1` for desktop 1G and exclude `^test_1g_dense8_50tps_gate$`. Exclude `40layer|264k` for 2A. No full-model desktop runs were performed. Both TTY budget branches passed mock command tests. After logging out of Wayland, use a physical virtual console.

```bash
SLICE12_BUDGET=512 bash docs/verify_slice12.sh
```

The default `bash docs/verify_slice12.sh` also requires enough available RAM for the unclamped 2000 and 1024 passes. The original prompt CRC is 65479f2c at 2000 and bf806b5d at 512. A clamp stops the comparison. The script checks dedicated SDMA, paired prefill, synchronized kernel profiles, fixed-token single/multi-query logits and exact GPU candidates, cold/warm coding and fixed-depth stochastic token equality. The server starts from a separate absent serve.ert. Check actual swap, restore reads, wait per token, promotion deltas, disk misses and HQ violations in its log. OpenCode turn measurements remain pending.

## Headless follow-up at 512

The completed run in `/tmp/tmp.bVmtWeS7Gq` used dedicated SDMA, 1098 permanent L02–39 slots and 940 elastic slots across all 32 boots. Both prefill dumps matched (CRC32C `bf806b5d`, max_abs 0). Single and multi-query 24-token dumps matched byte for byte at both M3 and M4. Fixed-depth full and compact sampling emitted the same 128 IDs at 49.69 and 50.43 tok/s. Auto measured 51.07 and 51.33 tok/s. These are single runs. The 110k QSA group improved from 2.237 to 2.130 ms for M3 and 2.646 to 2.511 ms for M4. Whole-CB pure GPU times were 21.908 to 21.914 and 28.509 to 28.638 ms respectively, so these profiles establish no whole-CB speedup.

| Coding depth | Legacy cold / warm tok/s | Weighted cold / warm tok/s |
|---|---:|---:|
| 2 | 56.73 / 59.51 | 57.03 / 70.67 |
| 3 | 63.87 / 65.90 | 60.22 / 68.38 |
| auto | 56.17 / 71.29 | 56.17 / 68.37 |

All reported swap, disk miss and HQ-2 samples were zero. The asymmetric guard blocked candidates, but the exit cap never fired in these CLI samples. The server reached READY with zero swap and stopped before a live turn. There is no measured OpenCode thrash reduction yet.

In `/tmp/tmp.T91DSbB8fg`, M4 single and multi-query processes received 4438 and 4428 MiB arenas, 1098 and 1092 permanent interior/exit slots and 2624 and 2638 CPU groups. Logits diverged at byte 3973121. This pair cannot establish fixed-placement parity. The verifier now checks boot geometry and retries a changed layout only for stateless launches. It retains strict byte comparisons. At 8630 shadows the 1024 budget requires about 13.50 GiB MemAvailable including the 2 GiB guard. The 512 floor can leave less headroom. The guard remains unchanged.

For just the outstanding live collection, log out of Wayland and use a physical TTY.

```bash
bash docs/verify_slice12.sh --serve-only
```

This mode defaults to 512, creates a fresh private log directory and starts with no ERT snapshot. Use OpenCode against `http://127.0.0.1:8080/v1`. Finish at least one generation, then press Ctrl+C once on the server console. The script checks the trace sidecars and builds a separate `ert_manifest_opencode_hq3.json` there. An empty session produces no manifest. The original manifest stays in place.

## Live OpenCode quality gate failed

The 512-budget capture in `/tmp/tmp.G7k76dPRB5` contains 53 full shards with 27,136 contiguous committed positions from 91,998 through 119,133. Token 176591 repeats for the final 10,701 positions starting at 108,433. No think-close token appears in this capture. All recorded FP16 routing weights are finite. The server log ends during shutdown without turn-end sampling counts or target logits. Neither the triggering distribution nor the responsible subsystem can be identified from these records. Exclude this run from manifest calibration and performance claims.

The verification script now enables a diagnostic failure after 64 identical consecutive generated IDs, checked at round boundaries. This heuristic can flag intentional repetitions. It does not resample, change penalties or change normal serving defaults. A detected failure suppresses manifest generation. The builder also rejects consecutive runs of this length in existing traces. Shutdown now interrupts active decode at a round boundary. The 63/64 boundary test and 2B_CPU suite passed. Live recovery is unverified.

For a controlled follow-up, reuse the same request, sampling settings and initial model state from a physical TTY. Use `SLICE12_DIAGNOSTIC=full bash docs/verify_slice12.sh --serve-only` to force full-logit readback. Separately, `SLICE12_DIAGNOSTIC=single bash docs/verify_slice12.sh --serve-only` isolates single-query indexing. Both default to 512 and start with clean ERT state. Natural sampling and adaptive scheduling can diverge, so a single successful rerun cannot prove causality.

### Full-logit retry also failed

In `/tmp/tmp.XCiFvSKAe3`, all 7275 stochastic rounds used full logits and none used GPU Top-64. The server stopped after 14,446 generated reasoning tokens on a 92,022-token prompt when ID 176591 repeated 64 times. The sampler used temperature 1, top-k 20, top-p 0.95, neutral penalties and the thinking EOT guard. Reported swap, disk misses and HQ-2 violations were zero. GPU Top-64 is unnecessary for this failure. The two prompts differ in length, and these runs do not isolate the indexer or establish a model-level cause.

Only 28 full shards persisted, ending at position 106357, before the recurrence. The abort path now drains partial shards before a retry without running turn promotions. Verification now retains the most recent 96 stochastic draft acceptance target rows and prints the best ID, adjusted logit, gap, processed probability and support on failure. These rows exclude bonus-token draws. The 2B_CPU suite passed 5/5 including the abort hook and probability checks.

Run `SLICE12_DIAGNOSTIC=full-single bash docs/verify_slice12.sh --serve-only` on a physical TTY with the same request to hold full logits fixed and disable multi-query indexing. Check for `compact_eligible=0 single_query=1`. Keep failed captures out of calibration. Quality remains blocked.

### Full logits and single-query indexing, December 24

The six turns in `/tmp/tmp.dPpTtAFbi5` completed five tool-call responses and one stop. Across 23,200 full-logit rounds, generation reported 48,930 tokens at approximately 53.7 tok/s excluding prefill. The 99 trace shards contained 48,926 committed input positions. Reported swap, disk misses and HQ-2 violations were zero. Three history divergences caused expensive cold prefills. Do not use the generated manifest for calibration.

The previous 64-token guard missed seven runs on turn three before the think-close at 125854. ID 161090 (` Quel`) repeated 63 times starting at 116589. ID 176591 (` Quelle`) repeated in six runs of 30–42. These shorter runs show abnormal repetition with both new GPU paths disabled. They do not establish the cause of the earlier sustained loops. No target history was printed under the old threshold.

The verification-only threshold and offline manifest rejection threshold are now 16 consecutive identical tokens. This heuristic may flag deliberate runs. Shard 31 fails at 112636. The original capture and generated manifest remain untouched. The build and 2B_CPU 5/5 passed, including 15/16 checks and a scripted direct-sampling failure.

For the next physical TTY control use `SLICE12_DIAGNOSTIC=direct bash docs/verify_slice12.sh --serve-only` and check `single_query=1 direct_m1=1`. Startup still loads MTP weights to preserve the VRAM layout. HTTP generation uses single-token target steps, bypassing MTP, PLD and speculative rollback. This changes the random draw schedule and expert grouping. A clean session alone would not isolate a specific fault. Direct control remains unverified on the full model.

### Direct M1 failures and overlapping chat requests, December 24

The 512-budget direct control in `/tmp/tmp.xYX1Oqss9D` reported single-query indexing, full-logit direct generation, no speculative rounds and two verification errors. Both occurred on an identical 138,176-token input prefix. In the first response the 16-token run fell outside reasoning at positions 139143–139158. In the second it fell inside reasoning at 142849–142864. ID 176591 ranked first on all 32 rows. After top-k 20 and top-p 0.95 filtering, 7 and 14 rows respectively had only one candidate. The unfiltered probabilities were not recorded. The third attempt reached a tool call. The first two attempts already differed at generated token zero. The traces do not fix seed overrides or active ERT state across retries. Nonzero VmSwap samples ranged from 3860 to 5500 KiB.

This establishes that neither speculation nor the two optimized GPU paths are required to produce the symptom. It does not establish quantization as the cause. A useful quality comparison would teacher-force identical long prefixes through the current engine and a trusted BF16 reference, including the steps preceding onset, and compare raw logits, ranks, margins and probability mass before sampling. The historical 1213-position ALL5 KLD result does not cover these trajectories.

The later HTTP 429 was a separate slot conflict during a long prefill. Background compaction is plausible from the client timeline, but the server lacked request identity logging for this run. Verification mode now logs chat acquire, release and busy events with Unix milliseconds, request ID, message/tool counts and generation settings. It omits prompt text and tool arguments. Normal single-slot behavior and Retry-After remain unchanged.

### Long-context numerical investigation

The 138176-token prompt from the original failures was not stored. Q4RTR contains generated inputs starting at 138176. Synthetic offsets and a suffix alone cannot reproduce this state. Only 3 of the 33 indexed safetensors shards are available locally. Shard 32 contains the entire BF16 LM head. The earlier BF16 output cache covers five inputs of lengths 135, 379, 271, 261 and 172, including just 261 tokens in the retrieval input.

Reproduce the offline measurements without launching the engine.

```bash
d=/home/marcos/Downloads/qwen4_store/kld_bench
python3 tools/compare_target_rows.py "$d/bf16_ref.q4logits" "$d/Hybrid_OptC_HQ3_m1g_s3_dense8_4o6_ALL5.q4logits"
python3 tools/audit_lm_head.py
```

The two FP16 caches have the same bundle digest. Across 1213 positions the mean forward KL is 0.06350893, max 3.584206 and top-1 agreement 89.28%. Neither ID reached top 20 in either file.

| ID | Best rank BF16 / candidate | BF16 row norm | Norm rank of 248320 | Relative Q8 row error |
|---|---:|---:|---:|---:|
| 176591 | 75 / 38 | 1.80223 | 6 | 0.4911% |
| 161090 | 103 / 45 | 1.85790 | 2 | 0.4733% |

The BF16 rows have cosine similarity 0.9290. Median row norm is 0.79586 and median relative L2 error is 0.5542%. This is evidence of unusually large, aligned output vectors in the stored BF16 head. It does not identify the source of the failing hidden state or prove that the BF16 model loops.

For a new failure, log out of Wayland and run from a physical TTY. The head mode is opt-in because the private files can be decoded back into the complete prompt and output. Keep them local.

```bash
SLICE12_DIAGNOSTIC=head bash docs/verify_slice12.sh --serve-only
```

The server uses direct M1. At a new run of either suspect token after the prefill sample, it retains one 2048-float head input and 248320 raw FP32 logits until that run ends. On verification failure it saves the prompt and emitted tokens, including the 16-token run, and the paired onset data if available. A hidden-vector readback adds a synchronous copy only for these diagnostic events. Stop the server once with Ctrl+C. The script audits each captured row on CPU and retains failure status. A large GPU versus recomputed Q8 discrepancy warrants checking the capture and GEMV first. A rank reversal between Q8 and BF16 implicates the output projection for that row. Agreement points upstream or to the prompt. Neither comparison measures whole-model BF16 KLD.

For a separate TTY replay, substitute the capture prefix printed in the directory, without the file extension.

```bash
bash docs/verify_slice12.sh --replay-failure /tmp/PRIVATE_DIR/failure-N
```

This uses actual prompt prefill and feeds the saved outputs one token at a time. It writes the 16 raw FP32 target rows beginning at prompt length plus output length minus 16. Two cold INT8 launches must match bytewise before comparison with CPU MoE FP32 activations. All use quantized weights with prefill warmup and LFU disabled. This controls promotion history across replays while differing from the original live placement. Timing-dependent elastic placement and the full BF16 trunk remain untested.

Desktop checks passed for server 2B_CPU 5/5 including the mock capture, the two mocked TTY branches, and a synthetic one-hot CPU projection against a separately indexed Q8 column. The latter had zero maximum difference. Live hidden readback and full-model replay require TTY validation.

### Isolated code corruption, December 24

The head-mode run in `/tmp/tmp.Kpj2yRTy5A` completed 43 requests. Request 43 (turn 30, prompt length 37857) generated ID 176591 ten times, each followed by parentheses, at positions 41642, 42370, 42509, 43170, 43246, 43364, 43530, 43641, 44626 and 45554. Nine were inside a completed Rust file write. The last was outside its content. The first instance followed a score increment. Others occurred in numeric expressions. The seven later trace occurrences included discussion of the errors. There were no occurrences of ID 161090. The file no longer contained Quelle when checked. Do not use this run's automatically generated manifest as clean calibration.

The earlier head mode discarded a captured vector when the run ended below 16 identical IDs. No live vector remains from this run. The occurrence at 41642 rules out a requirement for 100k context for isolated insertions. The same token occurring in both symptoms does not prove a shared cause. Of 13 chat conflicts, six had matching message, tool and token counts and seven involved a tool-free request competing with a tool-enabled request. Request metadata does not establish the intended task.

The revised opt-in head mode logs the processed draw probability on entry to each watched run. It also retains the first post-prefill watched run that ends on a different token in each request, saving a private hit-N.head.f32 and prompt/output IDs. When available, the output includes 15 following tokens so the first replay row aligns with the observed hit. A response shorter than 16 tokens can still be audited at the output layer but cannot use the 16-row replay. A watched word alone does not abort the response. It suppresses automatic manifest generation pending review. The existing 16-token failure check remains active. No word bans or changes to sampling were introduced.

After logging out of Wayland, use `SLICE12_DIAGNOSTIC=head bash docs/verify_slice12.sh --serve-only`. Stop with Ctrl+C after the affected tool response completes. Keep the private diagnostics local. The script audits the captured heads and the replay option accepts the corresponding hit-N prefix. Mock capture, shutdown audit and 2B_CPU 5/5 passed. Live confirmation remains pending.
