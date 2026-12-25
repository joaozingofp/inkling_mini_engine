# Slice 12 numerical-quality investigation

**December 25, 2026 · 2000 passed the live watched-token check · Optimization resumed**

1500 produced an unsolicited token. Adopt 2000 for the headless verification server. No further budget sweep is planned. This is a working baseline. The underlying cause remains open.

## December 25 live continuation at 2000

Private directory `/tmp/tmp.EAJ9yptvzp`. Fresh server, 2000 effective 4.5-bpw RAM slots, dedicated SDMA, direct M1, full logits and single query. All 123 shards contained 56777 committed records in total, including 21170 at positions >=100000. Maximum position 120611. No 176591, 161090 or 208764. The 16 sixes at 72252 were part of the expected decimal and generation continued. Longer repeated blocks inspected were rows of text art. Sampled process swap, decode disk misses and HQ-2 violations were zero. Minimum sampled available RAM was 520.8 MiB. Keep the original HQ-3 manifest. The generated manifest was not installed.

23 turns generated 56632 tokens at approximately 41.27 tok/s excluding prefill (estimated from printed rates). Four turns starting above 100k generated 11235 tokens at 40.31 tok/s. One additional turn was cancelled before generation. 15 concurrent requests received HTTP 429. These are baseline measurements before the redundant M1 logits copy was removed.

## Optimization baseline

After graphical logout on a physical TTY, use `bash docs/verify_slice12.sh --serve-only` for normal optimized execution. This script mode defaults to 2000 slots. The standalone binary default is unchanged. The verification server checks effective slots before serving and logs watched IDs even outside head capture. Normal mode permits speculative execution, compact sampling and multi-query indexing where eligible. Check the actual telemetry. Head mode remains available via `SLICE12_DIAGNOSTIC=head`. The optimized path has not been measured in this session. Build, 2B_CPU 5/5 and mock script checks passed.

## December 25 initial live session at 2000

Private directory `/tmp/tmp.YT2EUmhLJN`. Effective 2000 slots, dedicated SDMA, direct M1, single-query, full logits. No 176591, 161090 or 208764 across 71021 committed records in 169 shards. All sampled process swap, decode disk misses and HQ-2 violations were zero. No manifest generated.

Requests 47–54 and 59–62 stopped in reasoning on two repeated prompts (64197 and 68999 tokens). Every saved output ended with the same decimal prefix 0.01 followed by 16 sixes (ID 21), consistent with 1/60 arithmetic. These are premature verification stops. The intended continuation is unknown. Do not classify them as 12 observed degeneration loops.

Verification and offline trace checks now allow up to 31 identical digits in the fractional part of a decimal. The 32nd trips verification. The 16-token threshold outside decimals and 16 distinct alternating pairs remain. No change to sampling. Build, 2B_CPU 5/5 and mocked shard checks on all 12 endings passed. The continuation above confirmed the decimal fix.

## December 25 live session at 1500

Private directory `/tmp/tmp.agKZT2KWaB`. Effective 1500 slots, dedicated SDMA, direct M1, single-query QSA, full logits. Across 277 shards and 129219 committed records, the only watched ID was 176591 at position 118407 in request 47. The trace reached 118480. No sustained single-token or alternating loop. All sampled process swap, decode disk misses and HQ-2 violations were zero. No manifest generated.

Request 47 extended 108296 cached tokens to a 108463-token prompt with no watched IDs or literal Quelle. Its 9960 saved output IDs matched the trace. The hit was outside reasoning, after a shell command parameter closed and before redundant closing tags. The parser skips this trailing text when extracting arguments. The request finished with two tool calls. This is a generation defect even though the insertion was outside the command.

GPU raw probability .6462244, filtered probability .672409236. The same-hidden BF16 head retained rank one at .6417539. IDs 161090 and 208764 ranked third and sixth. GPU versus CPU Q8 max absolute difference 4.264139e-6, output-only KL .000092592879. The upstream cause is still open. Keep the capture private and exclude this session from calibration.

## 2000-slot replay on December 24

Private directory `/tmp/tmp.BcJPdlYJuq`. Four passes, dedicated SDMA, 443 exit, 195 tail and 1362 flexible slots, 12146 MiB pool, no boot slab reads, no decode disk misses or HQ-2 violations. Fixed logits matched byte for byte. At position 85510 all passes favored token 1911. No watched ID entered the top 20 anywhere in the window.

| Pass | Promotions | KV relocations | P(static) | Quelle rank | Live top 50 increase overlap |
|---|---:|---:|---:|---:|---:|
| Fixed (both) | 0 | 0 | .99996597 | 68846 | — |
| LFU 1 | 1548 | 45 | .99995715 | 21629 | 0 |
| LFU 2 | 1548 | 45 | .99993599 | 35664 | 0 |

Mean KL(fixed || LFU) was 0.02443 and 0.04206 over 16 rows. Both disagreed with fixed top-1 only at 85512, after forcing the bad insertion. KL(LFU 1 || LFU 2) averaged 0.02241 versus 0.03315 at 512 and 0.13083 at 1024. These measure variability. They do not establish accuracy against BF16 or a monotonic budget effect. Equal promotion counts do not imply equal placement. Minimum sampled available RAM was 801.8 MiB. Peak sampled process swap was 153928 KiB in split and 85748 KiB in lfu_repeat, zero in the other passes.

The replay omits accumulated session placement and turn-boundary promotions. After graphical logout use a physical TTY and a natural coding task. This saves recoverable IDs locally. Keep the logs private. The script accepts 1500, 1800 and 2000 in head mode. The server checks the requested budget against the effective count before serving. The build and script mock passed. Full-model live validation is pending.

```bash
SLICE12_BUDGET=2000 SLICE12_DIAGNOSTIC=head bash docs/verify_slice12.sh --serve-only
```

## December 24 follow-up at 1863 and 1024 slots

The 2000 request in `/tmp/tmp.NwFM4CP4y1` saw 14030.3 MiB available at startup and 12853.7 MiB immediately before pool allocation, a 50.8 MiB shortfall. The guard admitted 1863 slots. Replay stopped before prefill as intended. There are no 1863 logits. The headless process snapshot showed no Plasma desktop. PipeWire, its PulseAudio service and WirePlumber accounted for 48.5 MiB of anonymous memory combined and were also present during the subsequent run.

The completed 1024 run in `/tmp/tmp.hZofxyYv7P` matches the hit-41 boundaries and onset. All four passes had dedicated SDMA, 1024 effective slots, 271 KV relocations, zero decode disk misses and zero HQ-2 violations. Pre-pool available memory ranged from 13249.8 to 13280.9 MiB. The first fixed pass reported up to 12204 KiB of process swap. Other passes reported zero. The fixed repeats were byte-identical. Fixed 512 and 1024 agreed on 16/16 winners with mean KL(512 || 1024) 0.05072.

| Pass at 85510 | Promotions | P(static) | Quelle rank | Top 50 logit increase overlap with live |
|---|---:|---:|---:|---:|
| Fixed 1024 | 0 | .99999165 | 86702 | — |
| LFU 1 | 1532 | .99996108 | 52526 | 0 |
| LFU 2 | 1529 | .99997159 | 9847 | 4 |

No watched ID reached the top 20 anywhere in the 16-row windows. The two LFU passes agreed on 14/16 winners. Their mean KL was 0.13083 versus 0.03315 for the two 512 LFU passes. The later rows force the corrupted continuation. These are sensitivity measurements, not BF16-relative accuracy scores. Two passes do not establish a cure.

## Budget guard on December 24

In `/tmp/tmp.mpijP9MAlW/split.log` the guard sampled 12.86 GiB MemAvailable after loading the 970 MiB host embedding table and initializing Vulkan. The user saw 14.2 GiB available and 12.86 GiB free in btop. No synchronized startup sample exists for this run. At 8630 RAM slots the 2000 request requires an estimated 13.852 GiB available at the guard including the 2 GiB reserve. Even 1024 requires 13.498 GiB. The 512 floor overrides the reserve target and the measured post-boot available memory was 1638.6 MiB. The decoder stopped before prefill as intended. Instrumentation now logs startup and guard MemAvailable, MemFree and Cached together with the pool estimate and any reserve shortfall. That run used the previous reserve. Avoid treating this run as a quality result. If memory remains insufficient, prioritize recording placement and swap sequences at 512.

## Stall-weighted LFU at 512

Both passes in `/tmp/tmp.JzNXzmL0NH` used dedicated SDMA, 125 KV relocations and zero disk misses or HQ-2 violations. At 85510 both still strongly preferred token 1911. Only pass one showed a large shift toward the live failure. Relative to the split control, compare vocabulary-wide raw logit changes for the live row and each LFU row. The top 50 here are the largest increases in logits, not the most probable tokens.

| Pass | Total promotions | P(static) | Quelle rank | Quelle minus static | Delta correlation | Top 50 overlap |
|---|---:|---:|---:|---:|---:|---:|
| Fixed split | 0 | .99994814 | 144770 | -30.534 | — | — |
| LFU 1 | 1405 | .99994208 | 7 | -13.347 | .75934 | 48 |
| LFU 2 | 1418 | .99998098 | 102617 | -31.465 | .22338 | 0 |

LFU 1 gave Quelle only 1.598e-6 raw probability. The actual live margin was +1.194. The shift warrants investigating placement. No swap fault or causal effect of the 512 budget is proven. Different measured waits can alter placement.

On a physical TTY after logout, omit the prior baseline to build a matched split control twice before running LFU twice. The original memory guard remains active. Replay stops before prefill on a budget mismatch. Keep the resulting log if clamped. A 1024 run is possible with the same command and a different budget if memory permits.

```bash
SLICE12_BUDGET=2000 bash docs/verify_slice12.sh --replay-lfu /tmp/tmp.4aeiSHcTNK/hit-41 73089 73946
```

The build, shell syntax and mocked script paths passed. Both the 1024 and 2000 comparisons completed. If clamped, prioritize recording placement and swap sequences at 512. Avoid assuming that two clean LFU runs establish quality.

## Split INT8 result and next control

Both runs in `/tmp/tmp.drDYgMxaxT` produced byte-identical logits. At position 85510, token 1911 ranked first with probability 0.99994814. Token 176591 ranked 144770 with probability 5.487e-14. KL(cold || split) was 9.386e-6 at onset and 0.013304 averaged across the 16 rows, with 16/16 matching winners. KL(live || split) was 23.71819 at onset. Both runs reported 125 KV relocations, zero weighted promotions, zero decode disk misses and zero HQ-2 violations. These turn boundaries alone were insufficient to reproduce the failure under the controlled policy.

The live weighted promotion counter rose from 9799 to 11113 between the prefill and end-of-turn reports for request 41. This includes any promotions after onset. On a physical TTY after logout, use the split control as the baseline.

```bash
bash docs/verify_slice12.sh --replay-lfu /tmp/tmp.4aeiSHcTNK/hit-41 73089 73946 /tmp/tmp.drDYgMxaxT
```

Both new passes enable headless stall-weighted LFU from boot. Warmup stays off. Prior session history and turn-boundary NVMe promotions are absent. Measured waits can change placement, so inspect both comparisons even if the repeats differ. A reproduced shift warrants tracing expert placement and comparing with fixed placement. If both stay healthy, investigate accumulated session placement, turn-boundary promotions and state surviving reset. Shell syntax, mock cold/split/LFU comparisons including divergent repeats and rejection of zero promotions, and the build passed. The measured LFU results are above.

## Fixed-token replay results

Both cold INT8 repeats matched byte for byte across 16 rows. Both arithmetic paths strongly preferred the appropriate continuation at onset. No watched token entered either top 20 over the two windows. Rows after onset condition on the actual corrupted output.

| Capture and private baseline | Top token | Raw INT8 / FP32 probability | Live to INT8 KL | FP32 to INT8 KL at onset | 16-row top-1 agreement |
|---|---|---|---:|---:|---:|
| 41 `/tmp/tmp.3X3luHOBgX` | static | .99996728 / .99998041 | 23.99953 | .00001051 | 15/16 |
| 42 `/tmp/tmp.72psOnEfEf` | ancement | .99999438 / .99998935 | 37.18442 | .00000428 | 16/16 |

The live trajectory is missing in cold replay. Changing CPU activation precision alone cannot explain the live versus cold INT8 difference. Expert placement and arithmetic interactions remain open. The saved prompt for 42 includes the entire saved prefix for 41. The live trace independently matches all 857 and 11126 committed M1 inputs from turns 40 and 41 respectively.

On a physical TTY after logout, restore the turn 40 cold prefill (73089), force its 857 M1 inputs, then prefill the 474-token extension before forcing turn 41. The script runs twice, checks repeatability and compares against the existing cold INT8 and live rows. Use only the matching baseline since raw logits lack prefix IDs.

```bash
bash docs/verify_slice12.sh --replay-split /tmp/tmp.4aeiSHcTNK/hit-41 73089 73946 /tmp/tmp.3X3luHOBgX
```

This split control keeps warmup and dynamic LFU off. It does not reproduce the 23-token batched suffix for 42.

## Live captures from December 24

Private directory `/tmp/tmp.4aeiSHcTNK`. Dedicated SDMA, effective budget 512, direct M1, single-query, compact ineligible. No decode disk misses or HQ-2 violations reported. Both output prefixes matched the committed trace exactly. Both requests extended live state. No manifest generated.

| Request | Position | Quelle GPU / BF16 rank | Raw probability GPU / BF16 | GPU / BF16 top-two gap | GPU vs CPU Q8 max error | KL(BF16 head to Q8) |
|---|---:|---|---|---|---:|---:|
| 41 | 85510 | 1 / 1 | .60164 / .59594 | 1.19403 / 1.18398 | 2.56e-6 | .00012437 |
| 42 | 85936 | 5 / 5 | .11489 / .11439 | .01979 / .02634 | 1.60e-6 | .00004967 |

Request 41 had no 176591 in the prompt. The insertion interrupted a Rust lifetime with `static` second. Request 42 already had one prompt occurrence and the new insertion interrupted an identifier. Both were outside reasoning and followed by literal ellipses. Request 44 generated another malformed expression ending with token 3296 and ellipsis at 87319 after cold prefill. All three reached tool-call boundaries below the 32000 limit. These defects are in the generated stream. Other forms of truncation remain untested.

Request 46 generated 20583 reasoning tokens. Token 208764 (` Объ`, Cyrillic) first appeared at 87998. The final uninterrupted alternating sequence at 88341–108576 contains 10118 copies of [208764, 1076] (` Объ...`). No live head or prompt capture for 46. The reported stop does not establish why streaming ended. Verification now also watches 208764 and flags 16 identical adjacent pairs. The isolated hit and failure files have different replay windows for a pair loop.

208764 ranked 7 and 16 on the two live GPU rows. Its BF16 norm ranks third and its cosine similarities to 176591 and 161090 are .86830 and .87568. A shared sensitivity is plausible. Token 3296 has cosine .028 with 176591, so avoid assuming all defects have this signature.

To reproduce the completed cold controls on a physical TTY after logout, run these separately. The script reads onset positions from the adjacent serve.log and compares both replay arms to the live GPU row. Both saved windows start exactly at onset. Cold replay and fixed placement may differ from live suffix extension.

```bash
bash docs/verify_slice12.sh --replay-failure /tmp/tmp.4aeiSHcTNK/hit-41
bash docs/verify_slice12.sh --replay-failure /tmp/tmp.4aeiSHcTNK/hit-42
```

This checkout contains substantial uncommitted work after commit `54ed448`, including untracked source, tools and documents. Check the working tree before editing and preserve it. See [Slice 12 engineering record](DECODE_SLICE_12.md), [Slice 11B](DECODE_SLICE_11B.md) and [empirical baseline §11.3](../.agents/context/EMPIRICAL_BASELINE.md).

## What failed

- Sustained loops repeatedly emitted token 176591 (` Quelle`, including the leading space). A related token 161090 (` Quel`) also repeated. Failures occurred both inside and outside reasoning.
- A fresh OpenCode conversation produced malformed Rust at position **41,642**. This establishes that isolated corruption can occur well before 100k tokens. Whether both symptoms share a cause is unresolved.
- In the Rust request, the trace contained ten instances of 176591 followed by parentheses. Nine were inside the completed `main.rs` write and one was outside the file content. The first followed a score increment. Other instances interrupted numeric expressions. The model subsequently noticed errors. The file had no remaining `Quelle` occurrences on inspection. Later discussion of the word should be distinguished from unsolicited generation. The user also reported other typos, whose cause is unknown.
- No token ban, added penalty or automatic rewrite was introduced. A 16-identical-token error is a diagnostic heuristic enabled by verification. A successful HTTP response or clean shutdown does not establish quality.

## Evidence by run

All runs used the 512 RAM 4.5-bpw budget. Paths identify the original private directories. The first two were already absent on December 24 when this handoff was written. Their results come from earlier analysis recorded in the engineering record. The last three were rechecked against the logs and numeric trace shards.

| Original directory | Control | Observation |
|---|---|---|
| `/tmp/tmp.G7k76dPRB5` | Initial traced run | Prompt 91,998. Final 10,701 recorded positions repeated 176591 starting at 108,433. No final sampler counters. |
| `/tmp/tmp.XCiFvSKAe3` | Forced full logits | Prompt 92,022. All 7,275 rounds used full logits. Failed after 14,446 generated tokens. The old abort path lost the partial shard. |
| `/tmp/tmp.dPpTtAFbi5` | Full logits and single-query QSA | Six turns completed. Turn three included 63 consecutive 161090 tokens and six runs of 30–42 copies of 176591. The old 64-token threshold missed them. |
| `/tmp/tmp.xYX1Oqss9D` | Direct M1, full logits, single-query QSA | Same 138,176-token prompt on three attempts. The first two failed, the third reached a tool call. VmSwap samples were 3,860–5,500 KiB. |
| `/tmp/tmp.Kpj2yRTy5A` | Original direct M1 head capture | 43 completed requests. Request ID 43 was turn 30, with 37,857 prompt and 7,732 generated tokens. No consecutive 176591 pair. The old code discarded isolated rows. No live head file exists for this case. |

Rust request positions were 41642, 42370, 42509, 43170, 43246, 43364, 43530, 43641, 44626 and 45554. Of 17 trace occurrences across the session, seven came later. **Exclude suspect sessions from manifest calibration**, including the files automatically produced in the third and fifth directories. Keep the original Option C HQ-3 manifest.

### Direct M1 evidence preserved in this repository

[32 prediction rows](slice12_direct_m1_targets.csv) retain the printed log precision. Both attempts used temperature 1, top-k 20, top-p 0.95, min-p 0, neutral history penalties and the thinking EOT guard. Both used the target directly with no MTP, PLD or rollback during generation.

| Attempt | Positions | Reasoning at failure | Top-ranked token | Rows with one surviving candidate |
|---|---|---|---|---:|
| 1 | 139143–139158 | No | 176591 on 16/16 | 7/16 |
| 2 | 142849–142864 | Yes | 176591 on 16/16 | 14/16 |

The probability column is **after filtering**. A value of 1 does not imply raw softmax probability 1. The first rows had top-two gaps of 3.2733 and 5.2811. Q4RTR records committed inputs, so the final sampled token can be absent when generation aborts. The verifier recorded all 16 draws per failure. Attempts one and two diverged on the first generated token. Neither the sampling seed override nor identical active ERT placement was established for those retries.

These failures establish that compact GPU Top-64, multi-query indexing and speculative generation are unnecessary for the symptom. Direct mode still loads MTP weights to preserve VRAM layout. It retains the quantized trunk, CPU MoE, prefill, recurrent state, base QSA, KV and residency machinery. Natural generations do not isolate those factors.

## Why the existing KLD result cannot settle this

The two cached ALL5 files have matching bundle digests. Across 1,213 predictions, mean forward KL was 0.06350893, maximum 3.584206 and top-1 agreement 89.28%. Input lengths were 135, 379, 271, 261 and 172. Neither watched ID reached the top 20 in either cache. The benchmark did not test these failure trajectories.

| ID | Best cached rank BF16 / candidate | BF16 row L2 norm | Norm rank of 248,320 | Relative Q8 row L2 error |
|---|---:|---:|---:|---:|
| 176591 | 75 / 38 | 1.80223 | 6 | 0.4911% |
| 161090 | 103 / 45 | 1.85790 | 2 | 0.4733% |

Median BF16 row norm was 0.79586, median relative Q8 error 0.5542%, and cosine similarity between the two BF16 vectors 0.928996. A hidden-state perturbation aligned with these vectors could raise both scores. This is a hypothesis. Neither norm nor row error alone determines the logit error at a particular position.

Only shards 31–33 of 33 were available in `mtp_1207_bf16`. Shard 32 contains the complete BF16 output head. The local `raw_bf16` directory held tokenizer assets. The original failing prompt IDs were not saved by earlier versions. Generated IDs, routing records or an empty KV offset cannot reconstruct the full prefix. No whole-model BF16 comparison at failure onset exists.

Reproduce the offline cache comparison and output-weight audit from the repository root.

```bash
d=/home/marcos/Downloads/qwen4_store/kld_bench
python3 tools/compare_target_rows.py "$d/bf16_ref.q4logits" "$d/Hybrid_OptC_HQ3_m1g_s3_dense8_4o6_ALL5.q4logits"
python3 tools/audit_lm_head.py
```

## Capture and replay procedure for subsequent runs

1. Check whether the user has already supplied a newer log directory. Look for `[verify_hit]`, `[capture]`, `hit-N.head.f32` and `failure-N.head.f32`. Preserve original files. If a capture exists, analyze it before requesting another run.
2. Otherwise, after graphical logout, the user runs the following on a physical TTY. Use a natural coding task without introducing the watched words into the prompt. Wait for the affected response to finish, then press Ctrl+C once so the script audits the saved heads.

```bash
SLICE12_DIAGNOSTIC=head bash docs/verify_slice12.sh --serve-only
```

3. Confirm `sdma=dedicated`, effective budget 512, `direct_m1=1`, `single_query=1` and `compact_eligible=0`. The revised opt-in mode saves the first eligible post-prefill isolated run per request when a different token follows. A 16-token failure has its own prefix. The first cached prefill draw lacks a direct M1 hidden readback. Match each capture to the request and onset position. A legitimate mention can precede a malformed insertion.
4. Each head file contains 2,048 FP32 hidden values followed by 248,320 raw GPU logits. Compare GPU output with the independent CPU Q8 projection first. Investigate large disagreement before attributing it to precision. Then compare Q8 and BF16 output weights on that same hidden vector. Record raw rank, margins, probabilities and output-only KL. A BF16 rank reversal implicates head precision for that row. Agreement leaves upstream arithmetic and the original model's behavior open.
5. Run fixed-token replay on TTY using the actual prefix without extensions. Substitute `failure-N` for `hit-N` when appropriate.

```bash
base=/tmp/PRIVATE_DIR/hit-N
python3 tools/audit_lm_head.py --capture "$base.head.f32"
bash docs/verify_slice12.sh --replay-failure "$base"
```

The replay prefills real prompt IDs and teacher-forces the saved output. It compares the final 16 rows, normally starting at the hit if 15 later tokens were available. Check actual offsets. Fewer than 16 output tokens cannot be replayed by this option. Require identical boot layout and byte-identical repeated INT8 results before comparing CPU MoE FP32 activation arithmetic. Both arms use quantized weights. Warmup and mid-decode LFU are disabled, so live placement may differ. Compare the replay against the live onset row before generalizing.

**Privacy:** capture mode saves recoverable prompt and response IDs. Keep the private directory local. Do not commit captures, tool arguments, private code or conversation text. Temporary directories can disappear. Retain only consented evidence outside them.

## Subsequent isolation plan

If head precision does not explain the failure, compare matched prefixes at and before onset with fixed ERT and recorded formats. Test prefill versus sequential M1 and examine recurrent GDN state and QSA/KV transitions. For a true BF16-relative diagnosis, obtain a trusted full reference or aligned reference outputs. Compare layer outputs, router choices, expert weights and hidden-vector projections toward both watched rows. Use controlled single-variable changes to determine whether a layer difference causes the output shift. Consider selective native 4.5-bpw restoration only after localizing a reproducible sensitivity. Preserve the memory envelope and report coverage changes separately from measured KLD.

OpenCode HTTP 429s are a separate observation. The last session had 13 conflicts. Six shared request sizes and tool counts, seven involved tool-free and tool-enabled requests. Background compaction is plausible but unproven. Request metadata cannot identify purpose. Earlier records showed no persisted new session corresponding to the reported blank session.

## Operating constraints and validation

Preserve `AGENTS.md`, `src/cpu/`, `tools/q4_packer/`, model files and prior changes. Never stop lactd, run the oracle harness, apply preflight settings, write GPU sysfs or change clocks. No full-model desktop runs, including indirect tests. Keep L00–01 pinned, L38–39 native 4.5-bpw, zero disk misses and HQ-2 violations. Avoid further speed tuning, kernel rewrites, checkpoint rings or extra expert-cache DDR4 during diagnosis.

Build and desktop 2B_CPU passed 5/5 including the alternating threshold. Shell syntax, both live offset extractions and a same-row comparison passed. Live alternating capture remains untested.
