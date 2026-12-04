# Battle #6 — Round 1 Position Brief (`@algo-hacker`)

**Verdict & Priority Order (Single Consumer NVMe + `8 GB` VRAM / `16 GB` DDR4, `ARCHITECTURE_SPEC.md`):**
1. **Priority #1 — `ACCEPT`: Persistent 256-Token-Chunked KV Cartridges** (Battle #4 bit-planed Rescaled Lloyd-Max `K3/V3` `1.591 GiB` / `K4/V3` `1.843 GiB` + `16 MiB` FP16 anchors + trailing `160 MiB` 40-visit local 1k ring tail). Delivers **`350×–500×` TTFT speedup (`~220 s → ~0.5 s`)**, full 48-layer deep cross-attention memory across coding/docs/fiction, **`0.000` added KL**, **`0 MiB` DDR4 tax**, and **`0` decode-time NVMe contention**.
2. **Priority #2 — `ACCEPT` (Scoped): Hot-Swappable Multi-LoRA Skill Bank (Attention `Q/K/V/O` + FP16 Routers + Rank-64 Cross-Pass Gates ONLY, `r ≤ 16`, `≤ 14.5–16 MiB` FP16)**. Zero base-weight modification, `~3 ms` session load, `< 0.1 ms/tok` decode cost, directly hosts Battle #5's deferred cloud-trained Idea 9 Router LoRAs (`1.78 MiB`). **REJECT** 3,072-expert MoE LoRAs (`971 MiB` FP16 = `-227` NVFP4 VRAM slots).
3. **`DEFER` (Headless Research Only; `REJECT` Default): Per-Token `DiskANN / PageANN kNN-LM` Datastore.** Unhideable `1–6 ms` final-layer NVMe decode stall on `15%–25%` of tokens, `0.6–3.2 GiB` DDR4 PQ collision against Headless `3.33–4.04 GiB` free RAM (`ARCHITECTURE_SPEC.md §2.2`), `2-Pass` $h_{\text{final}}$ embedding-shift miscalibration, breaks `M = 3` Prompt-Lookup (`[DEAD_ENDS #42]`), and is dominated on coding/docs by **264k KV Cartridges + Turn-Level RAG**.
4. **`REJECT`: Train-Free SSD Phrase Memory (`TF-Engram`).** Unaligned train-free hidden injection breaks frozen Inkling; surface N-gram logit blending lacks semantic recall, pollutes logits with boilerplate, duplicates KV Cartridges + Zero-VRAM Prompt-Lookup (`[GUIDE §8 Lever 7]`) inside 264k, and adds random NVMe IOPS contention.
5. **`REJECT`: Cold Archival FP16/MXFP8 Dense Layers for 4-Pass Escalation.** Inkling 2 Mini was natively trained in NVFP4/MXFP8 with routers & rank-64 cross-pass gates already FP16 (`[GROUND_TRUTH §2]`); upgrading `1.8%` of params (`0.45B` attn + `0.62 GiB` Q8 LM head → `+1.18 GiB` FP16 = `-283` NVFP4 slots) yields negligible accuracy gain while **shattering Wayland 264k 4-Pass core lock (`1,324 < 1,536`, `[DEAD_ENDS #41]`)** and adding `+6–9 ms/tok` decode drag.

---

## 1. Algorithmic Lever & Exact Compute/Memory Reduction

### 1.1 Knowledge & Accuracy Comparison Across Coding, Technical Docs & Long-Form Fiction

| SSD Capability Module | Knowledge Mechanism & Scope | Coding (Repo / API) Gain | Tech Docs / Multi-Hop Gain | Long-Form Fiction Gain | Decode Latency / DDR4 / NVMe Tax | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **1. Persistent 256-Tok KV Cartridges** (`4 × P=64` pages, `1.75–2.00 GiB` w/ local tail) | Full 48-layer deep cross-attention + 3× looped reasoning over pre-baked `<=264k` context | **Highest:** Full multi-file symbol/AST tracking; **`~220 s → ~0.5 s` TTFT (`440×`)** | **Highest:** Exact multi-hop synthesis across full manuals | **Highest:** Exact plot/character continuity across 200k-word novels | **`0 ms/tok`** decode, **`0 MiB`** DDR4, **`0`** decode NVMe IOPS (`<1.1%/yr` TBW read-only) | **ACCEPT (#1)** |
| **2A. Train-Free `TF-Engram`** (pre-L0 token N-gram SSD prefetch) | Surface lexical N-gram match (`k=3..6`), zero semantic attention | **Negligible:** Boilerplate only; already covered lossless by Prompt-Lookup (`Lever 7`) | **Poor:** Zero paraphrase recall; generic-prefix false positives | **Harmful:** Breaks voice with verbatim template snippets | `~0 ms` hidden pre-L0, **but** adds random `4 KiB` NVMe IOPS contending w/ Wayland `4.27 MiB` cold experts | **REJECT** |
| **2B. `DiskANN / PageANN kNN-LM`** (final-hidden-state query, entropy-gated) | Contextual $h_{\text{final}} \in \mathbb{R}^{2304}$ nearest-neighbor logit interpolation over `>264k` (`10M–100M` tok) | **Moderate-High** on *out-of-context* SDKs (`-15%–30%` API PPL); weak on multi-file refactors | **Moderate** on encyclopedic single-token facts; weak on multi-hop synthesis | **Harmful:** Out-of-story entity/style bleed | **Unhideable `1–6 ms` stall** on `15%–25%` of tokens + **`0.6–3.2 GiB` DDR4 PQ** (OOMs Headless `3.33 GiB` free!) | **DEFER (Research)** |
| **3A. Multi-LoRA Skill Bank** (Attn `Q/K/V/O` + Router + Gate, `r ≤ 16`, `14.5 MiB`) | Low-rank behavioral/routing adaptation without modifying native NVFP4/MXFP8 base | **High:** Language/framework idioms + router specialization (`1.78 MiB` Idea 9 host) | **Moderate:** Domain terminology & structured formatting | **High:** Style/prose cadence steering | **`0.094 ms/tok` (`<0.6%`)**, `14.5 MiB` VRAM (`3.4` slots), `~3 ms` load, **`0`** decode NVMe | **ACCEPT (#2)** |
| **3B. Cold Archival FP16/MXFP8 Dense Layers** (for 4-Pass escalation) | Replaces QAT-native NVFP4 `Q/K/V/O` (`0.45B`) + Q8 LM head (`0.62 GiB`) w/ FP16 (`2.08 GiB`) | **`<0.1%` HumanEval+** (`98.2%` of model = `24.46B` MoE stays NVFP4/MXFP8!) | **`<0.005` PPL** (routers & rank-64 gates ALREADY FP16 `[GROUND_TRUTH §2]`) | **Zero measurable gain** | **`+1.18 GiB` VRAM (`-283` slots)** → breaks Wayland 4-Pass core lock (`#41`); **`+6–9 ms/tok`** (`-25%`) | **REJECT** |

### 1.2 Exact Byte & Throughput Math Driving Each Verdict
1. **KV Cartridges (`256`-Token Chunks = `4 × P(64)` Pages `[battle-04/verdict-card.yaml]`):**
   - `256` tokens = `1.5625 MiB` (`K3/V3`) / `1.8125 MiB` (`K4/V3`). A `264,192`-token cartridge = `1,032` chunks (`1.591 GiB` `K3/V3` or `1.843 GiB` `K4/V3` incl. `16 MiB` FP16 anchors) + **`160 MiB` trailing 40-visit local 1k FP16 ring snapshot** = **`1.75–2.00 GiB`**.
   - Sequential `O_DIRECT` + `io_uring` read (`~4.0 GB/s` NVMe) pipelined through Battle #2's `128 MiB` staging ring (`11.5 GB/s` PCIe 4.0 x8 `[DEAD_ENDS #19]`) loads directly into Battle #4's Bidirectional 2 MiB VRAM Arena in **`~0.48–0.55 s`** vs. **`~210–250 s`** live prefill (`6,410 TFLOPs`), with **zero re-rotation and zero re-quantization**!
   - **TBW Endurance:** Writing `10` full `264k` project cartridges/day (immutable prefix-hashed `.kvc`, never rewritten per decode token) = `~18 GB/day` (`~6.6 TB/year` = `1.1%/year` of a standard `600 TBW` consumer NVMe).
2. **Why Turn-Level SSD RAG Beats Per-Token `kNN-LM` on Coding & Docs (`>264k` Corpora):**
   - `kNN-LM` was invented for `2k–4k` context models. With a `264k` context window + `0.5 s` KV Cartridges, querying an SSD BM25/DiskANN doc index **once per user turn** (injecting `4k–16k` retrieved chunks into context) gives **full 48-layer attention**, **`0 ms/tok` decode stall**, **`0` decode-time NVMe contention**, and **synergizes with Zero-VRAM Prompt-Lookup (`Lever 7`, `1.7×–2.1×` verbatim bursts)**—whereas per-token `kNN-LM` stalls `1–6 ms` *after* Layer 23 (zero overlap window!) and breaks `M = 3` Prompt-Lookup (`3` sequential NVMe queries/step).
3. **Why Archival FP16 Dense Layers Fail Numerically AND Physically:**
   - Inkling's `Q/K/V/O` (`453M` params = `1.8%` of 26.4B) were **natively QAT-trained in NVFP4** (`[GROUND_TRUTH §2]`); routers & rank-64 cross-pass gates are **already FP16** (`0.19 GiB`); Q8_0 LM head (`0.62 GiB`) already sits within `<0.002` KL of FP16. Loading archival FP16 (`0.844 GiB` attn + `1.24 GiB` LM head = `+1.18 GiB` delta = `-283` NVFP4 VRAM slots) drops Wayland 264k `4-Pass K3/V3` prefill slots from `1,607 → 1,324 < 1,536` core floor (`[DEAD_ENDS #11, #41]`), triggering catastrophic `4×` NVMe re-reads while adding `+1.5–2.2 GB/tok` (`+6–9 ms/tok`) to every decode step.

### 1.3 Invariant Evaluation Scorecard (`[GROUND_TRUTH §3]`, `[GUIDE §9.5]`)
| Metric | Base Engine (`ARCHITECTURE_SPEC.md`) | + KV Cartridges (#1) + Scoped Multi-LoRA (#2) | If Per-Token `kNN-LM` or Archival FP16 Added |
| :--- | :--- | :--- | :--- |
| **1. Effective GDDR6 Bus Util (Decode)** | `78%–85%` (`71–77` @ 8k; `46–49` Hdl / `24–34` Wl @ 264k) | **Unchanged (`-0.6%` w/ active LoRA)**; TTFT **`440×` faster** (`~220 s → ~0.5 s`) | Archival FP16: **`-25%` decode** (`+6–9 ms/tok`) + breaks Wayland 4-Pass core lock (`#41`) |
| **2. Dispatch & Launch Efficiency** | `396` dispatches/tok (`298` @ 2-pass; `<5.2%` idle) | **`396` dispatches/tok (`+0` dispatches!** LoRA fuses into QKV/O/Router shaders) | Per-token `kNN-LM`: **`+1–6 ms` unhideable final-layer stall** (`>15%–35%` idle gap — **FAIL `<10%`**!) |
| **3. Quality Guardrail (PPL / KL / NIAH)** | `0.000` weight KL; `<= 0.015` (`K4/V3`) / `<= 0.025` (`K3/V3`) | **`0.000` added KL** for KV Cartridges (exact bit-restore); task-specific gain for LoRA | `kNN-LM` + `2-Pass` causes $h_{\text{final}}$ calibration drift; `TF-Engram` pollutes logits |

---

## 2. Compounding Quality Risk Assessment

1. **KV Cartridge Boundary Continuity & Pass-Depth Integrity (`[DEAD_ENDS #41]`):**
   - *Risk:* Persisting only the 8 global KV visits while omitting the **trailing `1,024` tokens of the 40 local sliding-window FP16 rings (`160 MiB`)** leaves local attention blind across the join boundary (`tokens [N-1024..N)`), causing immediate syntax/coherence drops for the first ~500 generated tokens! Likewise, loading a `2-Pass` (`6`-visit) cartridge into a `3-Pass` (`8`-visit) session violates `[DEAD_ENDS #41]` (unpopulated KV visits `6..7`).
   - *Mitigation:* Mandate that every `.kvc` cartridge header seals `(model_hash, kv_format, pass_count, fwht_seed, chunk_tokens=256)` AND appends the final `160 MiB` local ring snapshot; allow **downward `3-Pass cartridge → 2-Pass session`** loading cleanly via Battle #5's isolated `visits 6..7` 2 MiB slab chain (`[battle-05/verdict-card.yaml]`), while hard-rejecting upward `2-Pass → 3-Pass` loads.
2. **Logit-Interpolation Miscalibration & Max-2-Lossy-Levers Collision (`kNN-LM` / `TF-Engram` vs. `[DEAD_ENDS #39]`):**
   - *Risk:* Interpolating external SSD datastore distributions `(1 - λ) P_LM + λ P_ext` on top of Battle #5's **Long-Form Prose (`2-Pass + K3/V3 + ResSkip`)** or **Fast-Skim (`K3/V3 + Quest25`)** causes two compounding failures:
     1. **Hidden-State Drift (`kNN-LM`):** `2-Pass` steering alters $h_{\text{final}}$ relative to a `3-Pass`-indexed datastore, inflating neighbor L2 distances and miscalibrating softmax temperature $\tau$ + entropy gate $H(P_{\text{LM}})$.
     2. **Max-2-Lossy-Levers Violation (`[DEAD_ENDS #39]`):** External logit interpolation counts as an additional lossy perturbation—stacking it onto `K3/V3 + 2-Pass` or `K3/V3 + Quest25` breaches the 2-lever ceiling and causes entity/variable-name collisions in coding.
   - *Rule:* Keep both `TF-Engram` (`REJECT`) and per-token `kNN-LM` (`DEFER`) out of the lossy stacking matrix; if `kNN-LM` is ever tested in Headless research, restrict it strictly to **`3-Pass + K4/V3` (`k = 8`)** with an identical `3-Pass`-built datastore.
3. **Multi-LoRA Base-Weight Interaction (`Path A` + Deferred `Path B`):**
   - *Risk:* Merging LoRA weights `W + BA` offline into 4-bit NVFP4 or rotated GPTQ-INT4 re-quantizes the adapter and introduces permanent rounding error (`ΔKL`).
   - *Mitigation:* **Never merge LoRAs into quantized base weights.** Execute `y += (x A) B` in FP32/FP16 registers as a fused side-branch inside `Fused_QKV_GEMV`, `OProj_GEMV`, and `Fused_PostAttn_Router_ERT` (`<= 14.5 MiB` FP16, `0` re-quantization, 100% compatible with both locked Path A and Battle #1's deferred rotated INT4 branch).

---

## 3. Co-Design Hooks (Cartridge Deserialization, Fused LoRA & Turn-Level RAG Contracts)

1. **Zero-Requant `.kvc` Cartridge Format (1:1 With Battle #4 Bit-Planed Layout `[battle-04/verdict-card.yaml]`):**
   - Store `256`-token chunks (`4 × P(64)` bit-planed `3 × uvec4` / `4 × uvec4` codes + `128 B` planar `1/(1-D_b)` FP16 norms, 4 KiB-aligned) split into two contiguous file streams: **Stream A (`visits 0..5`)** and **Stream B (`visits 6..7`, matching Battle #5's isolated 2 MiB slab chain `[DEAD_ENDS #41]`)** + **Tail (`16 MiB` FP16 anchors + `160 MiB` 40-visit local 1k ring)** + **Optional `33 MiB` Quest 4-bit `[k_min, k_max]` sidecar**.
   - Load via `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED` into temporary staging slices of the `128 MiB` Vulkan staging ring `[DEAD_ENDS #19]`) straight into the top-down KV end of the **Bidirectional 2 MiB Unified VRAM Arena (`4.40 / 6.25 GiB` `[DEAD_ENDS #38]`)** at a submit boundary (`[DEAD_ENDS #21]`). Prefix-hash cache matches allow reusing partial `256`-token prefixes when editing a repo!
   - **TBW-Safe Flush Policy:** Cartridge writes occur **only** on explicit user save or idle project-index build (never auto-flushing per decode turn); use `O_DIRECT` sequential `2 MiB` writes with `SHA-256` chunk verification.
2. **Zero-Dispatch Fused Low-Rank Side-Branch (`r ≤ 16`, `<= 14.5 MiB` FP16):**
   - Reserve a tiny `16 MiB` `PINNED_STATIC` LoRA slot (`3.7` NVFP4 slots, optionally aliased from the dynamic arena when `lora_rank == 0`).
   - Inside `Fused_QKV_GEMV`, `OProj_GEMV`, and `Fused_PostAttn_Router_ERT`, add an optional push-constant-gated `r ≤ 16` side-branch (`A` `[2304 × 16]` computed once into `16` shared FP32 registers / `64 B` LDS → `B` `[16 × N]` FMA into existing FP32 accumulators), keeping `VGPRs <= 64`, `+0` extra dispatches (`396` total), and `~3 ms` hot-swap latency from NVMe between tasks.
3. **Turn-Level SSD RAG Interface (Clean Alternative to Per-Token `kNN-LM`):**
   - Run BM25 / compact DiskANN chunk retrieval **strictly between user turns** on Core 0 (zero overlap with `io_uring` decode cold experts, `< 50 MiB` metadata footprint, `0 ms/tok` decode stall), appending retrieved `4k–16k` doc chunks after the loaded `.kvc` project cartridge.

---

## 4. Falsifiable Quality + Speed Experiment

Run this `<= 3-hour` Phase 0 Battle #6 falsification suite on RX 7600 + Ryzen 5 5600X + single consumer PCIe 4.0 NVMe (`[GUIDE §9.1, §9.4–§9.5]`):

1. **Persistent 256-Token KV Cartridge Bit-Exactness, Join Continuity & Load Speed Gate:**
   - Prefill a `264,192`-token multi-file Rust/C++ repository (`K4/V3`) and a `264k` prose novel (`K3/V3`), serialize `.kvc` cartridges (with and without the `160 MiB` local 1k ring tail), cold-reload after `echo 3 > /proc/sys/vm/drop_caches`, and generate 1,000 continuation tokens.
   - **Pass/Fail Thresholds:**
     - Cold load (`O_DIRECT` + `io_uring` → `128 MiB` staging → `4.40/6.25 GiB` Unified Arena) completes in **`<= 0.80 s`** (`>= 250×` faster than live 264k prefill), `Cached` delta **`< 16 MiB`**, `0` `vkAllocateMemory` calls.
     - Bit-exact logit parity vs. live prefill: **max logit diff `== 0.0`**, **`KL == 0.000`** with local ring tail included (and empirically quantify the join-boundary PPL spike when the `160 MiB` local tail is omitted, verifying mandatory tail inclusion).
     - Loading a `3-Pass` `.kvc` into a `2-Pass` session (Stream A only) succeeds cleanly with `+93–108` reclaimed NVFP4 slots.
2. **Knowledge & Latency Head-to-Head: KV Cartridge + Turn-Level RAG vs. Per-Token `kNN-LM` vs. `TF-Engram`:**
   - Construct a `20M`-token out-of-context API documentation + code corpus (`~20 GB` SSD datastore; `1.28 GiB` PQ index in DDR4) and evaluate `100` obscure-API coding tasks + `100` multi-hop doc Q&A tasks + `20` fiction continuations under Headless (`3-Pass K4/V3` & `2-Pass K3/V3`) and Wayland (`6.00 GiB` RAM cap + concurrent cold-expert `io_uring` reads).
   - **Pass/Fail Thresholds:**
     - Confirm `TF-Engram` yields **`< 2%`** API accuracy gain while raising novel-prose PPL (validating `REJECT`).
     - Confirm per-token `DiskANN kNN-LM` adds **`>= 1.5 ms/tok` mean (`>= 3.0 ms` p95 Wayland)** unhideable decode stall (breaching `< 10%` idle gap `[GROUND_TRUTH §3 #2]`) and suffers `>= 30%` relative gain collapse under `2-Pass` $h_{\text{final}}$ drift—while **Turn-Level RAG + 264k KV Cartridge** matches or beats `kNN-LM` accuracy at **`0.0 ms/tok`** decode stall (validating `DEFER` on per-token `kNN-LM`).
3. **Scoped Multi-LoRA (`r = 16`, `14.5 MiB`) ISA & Archival FP16 Dense Layer Falsification Gate:**
   - Compile `r = 16` fused side-branch into `Fused_QKV_GEMV` / `OProj_GEMV` / `Router` via `rga -s vk-offline --asic gfx1102`: **Pass:** `ScratchSize == 0`, `VGPRs <= 64`, `+0` dispatches, decode overhead **`<= 1.5%`**, hot-swap time **`<= 10 ms`**.
   - Compare native NVFP4/MXFP8 (`0.28` attn + `0.62` Q8 LM head) vs. Archival FP16 dense (`2.08 GiB`) on `200` MATH-500 + `164` HumanEval+ in 4-Pass mode: confirm accuracy delta **`<= 0.3%`** while Wayland 264k decode drops **`>= 20%`** and breaches the `1,536`-slot core lock (validating `REJECT` on Archival FP16 dense layers).
