# Battle #6 — Round 1 Position Brief (`@kernel-architect`)

**Priority-Ordered Verdicts (SSD-Backed Capability, Precision & Knowledge Tier on RX 7600 + 5600X + 16 GB DDR4 + Single NVMe):**
1. **Priority #1 — `ACCEPT`: Persistent 256-Token-Chunked KV Cartridges** (zero-re-rotation, zero-re-quantization bit-planed TurboQuant binary extents split into **Chain A [visits `0..5`]** and **Chain B [visits `6..7`]** matching `[DEAD_ENDS #41]`, cutting 264k TTFT **`~350×–550×`** from `~215 s → ~0.45 s` at `0.000` extra KL and `<0.001%` TBW).
2. **Priority #2 — `ACCEPT`: Hot-Swappable Multi-LoRA Skill Bank (Dense Attention `q/k/v/o` + Router-Only LoRAs, `r = 16` FP16 = `14.53 MiB`/adapter)** via **Fused Side-Branch Epilogue** (`z[0..15]` in SGPRs, `<=64` VGPRs / `16` waves/SIMD32, `0` LDS, `0` weight-merge KL damage, `<5 ms` SSD / `1.3 ms` DDR4 swap; compatible with BOTH Path A NVFP4 and deferred Path B rotated INT4; full 3,072-expert MoE LoRAs = **`DEFER`**).
3. **Priority #3 — `DEFER` (Opt-In Phase 3 Experiment): Train-Free SSD Phrase Memory (TF-Engram)** (pre-Layer-0 async `io_uring` `4 KiB` read hides 100% behind 48 GPU visits with `0` GPU VGPRs/dispatches and `192 MiB` DDR4 index, but deferred behind KV Cartridges due to uncalibrated N-gram logit-bias KL risk on coding).
4. **`REJECT`: DiskANN / PageANN kNN-LM Datastore** (unhideable post-Layer-23 critical-path `4–12 ms` p99 single-NVMe stall + `640 MiB–6.4 GiB` PQ DDR4 bloat breaching the 16 GB RAM ceiling + `>=70 min` corpus indexing cost).
5. **`REJECT`: Cold Archival FP16/MXFP8 Dense Layers for 4-Pass Escalation** (Inkling L0–19 is natively trained in NVFP4 `[GROUND_TRUTH §2]` → `0.000` fidelity gain from zero-padding to FP16; `+577 MiB` FP16 breaks Wayland 4-Pass's `1,536`-expert core lock `[DEAD_ENDS #41]` and adds `+1.62 GB/tok` / `+6.8 ms` decode drag).

---

## 1. Proposed Kernel / Math Path

### 1.1 Zero-Re-Rotation, Zero-Re-Quantization 256-Token KV Cartridge Layout (`ACCEPT` — Priority #1)
Builds directly on Battle #4's locked bit-planed Rescaled Lloyd-Max TurboQuant `P = 64`-token pages (`[battle-04/verdict-card.yaml]`, `[DEAD_ENDS #16, #35]`) and Battle #5's independent visits `6..7` 2 MiB slab chain (`[DEAD_ENDS #41]`):
- **Exact On-Disk = On-GPU Binary Equivalence (`4 × P = 64` Pages = `256` Tokens/Chunk):**
  - Each `(visit, kv_head)` `64`-token page is **`3,200 B`** (`3 × 1,024 B` `uvec4` bit-planes + `128 B` planar FP16 norms pre-multiplied by `1/(1 - D_3)`) for `K3`/`V3`, or **`4,224 B`** (`4 × 1,024 B` + `128 B`) for `K4` (`[DEAD_ENDS #35]`).
  - Splitting every 256-token chunk into two contiguous extents—**Chain A (`visits 0..5`)** and **Chain B (`visits 6..7`)**—produces **exact multiples of BOTH `128 B` GDDR6 cache lines AND `4 KiB` `O_DIRECT` NVMe sectors with ZERO padding**:
    - **`K3/V3` (256 tok):** Chain A = `6 × 8 × 4 × 6,400 B` = **`1,200 KiB` (`300 × 4 KiB`)**; Chain B = `2 × 8 × 4 × 6,400 B` = **`400 KiB` (`100 × 4 KiB`)** → **`1,600 KiB/chunk` (`1.5625 MiB`)**.
    - **`K4/V3` (256 tok):** Chain A = `6 × 8 × 4 × 7,424 B` = **`1,392 KiB` (`348 × 4 KiB`)**; Chain B = `2 × 8 × 4 × 7,424 B` = **`464 KiB` (`116 × 4 KiB`)** → **`1,856 KiB/chunk` (`1.8125 MiB`)**.
  - **Cartridge Metadata (`4 KiB` Header + Tail Snapshot):** Stores `(model_sha256, fwht_sign_seed_u64, kv_format[K3V3|K4V3], pass_count, seq_len, has_quest_bbox, chunk_crc32[])`, plus the `160 MiB` 40-visit local 1k FP16 ring snapshot, `16 MiB` FP16 128-sink/384-recent anchors, `16.5 KiB` page table, and `1.05 MiB` `uint32` token IDs (instantly hydrating Battle #5's Core-0 Prompt-Lookup suffix matcher!).
  - **Zero-Compute Deserialization Path:** `O_DIRECT` `io_uring` (`1 GiB`-sliced `MAP_HUGETLB` or `128 MiB` double-buffered Vulkan staging ring `[DEAD_ENDS #19]`) → `vkCmdCopyBuffer` / compute-copy straight into the top-down 2 MiB slabs of the Bidirectional Unified VRAM Arena (`[DEAD_ENDS #38]`). Because `fwht_sign_seed_u64` deterministically locks the exact `D_±1` sign flips used at save time, **0 GPU ALU cycles, 0 re-rotation (`H_128 D`), and 0 re-quantization** execute on load!
  - **2-Pass Skip & TBW Hygiene:** Loading a 3-pass cartridge into a 2-pass Prose session skips Chain B completely (`-25%` NVMe read, `+95` VRAM slots immediately). Chunks are immutable, content-addressed (`blake3(prev_hash || tokens[256])`), and flushed **only** on explicit project save or `>=4,096`-token milestones (`<2 GB`/project write vs. `300–600 TBW` drive life).

### 1.2 Fused Side-Branch Multi-LoRA Kernel vs. Weight Merge (`ACCEPT` — Priority #2)
- **Why Fused Side-Branch (`y = W_quant x + (α/r) B (A x)`) Strictly Beats Weight Merging:**
  1. **Zero Quantization Damage & Instant Hot-Swap:** Merging FP16 `B A` into block-16 `e2m1` NVFP4 (or MXFP8 L20–23) forces dequantize → add → re-quantize (destroying `0.000` base KL, duplicating `14.60 GiB` per skill on SSD, and flushing the entire `6–10.6 GiB` RAM/VRAM expert cache on swap).
  2. **100% Compatible With Battle #1's Deferred Path B (Hadamard-Rotated INT4 `iu4`):** Merging into rotated `W' = R W` would require offline re-rotation + full GPTQ re-calibration per skill! With a fused side-branch, pre-rotating the tiny `A' = A R^T` (`~7 MiB`) once at adapter load (`<0.5 ms`) lets `A' (R x)` consume the ALREADY-rotated activation directly with **zero extra FWHT**!
- **Exact `gfx1102` Fused Side-Branch Instruction Mix (`r = 16` FP16 on Dense `q/k/v/o` + Routers = `14.53 MiB`/adapter):**
  - **Router-Only LoRA (`1.78 MiB` total across 24 layers = `24 × 16 × (2304 + 128) × 2 B`):** Fused **directly** inside `Fused_PostAttn_Router_ERT` (`ARCHITECTURE_SPEC.md §3.1 #5`, already computing dense FP16 `2304 → 128`): computes `z = A_r x` (`16` FP32 regs) + `logit += (α/r) B_r z` in-register → **`+0` dispatches, `<=64` VGPRs (`16` waves/SIMD32), `0` LDS, `~0.8 µs`/layer**!
  - **Attention `q/k/v/o` LoRA (`12.75 MiB` total across 24 layers):**
    - *Stage A (`z = A x`, `r = 16`):* Fused into `Fused_LoopedCore_PreAttn` (for `q/k/v`: `3 × 16 = 48` outputs) and `SplitK_LSE_Reduce_InvFWHT` / `Local_Attn` epilogue (for `o`: `16` outputs) via native RDNA 3 L2 `global_atomic_add_f32` into `192 B` L2 scratch (`+0` extra dispatches, `~1.5 µs`!). *(Fallback if RGP shows atomic contention: `1` tiny `48`-wave `LoRA_Down_A` dispatch = `+96` dispatches/tok → `492` total `<< 1,500` cap `[GROUND_TRUTH §3 #2]`.)*
    - *Stage B (Fused `B z` Epilogue inside `Fused_QKV_GEMV` & `OProj_GEMV`, `+0` Dispatches):* After the K-loop finishes (reusing dead K-loop VGPRs!), each Wave32 (`16` output rows) loads uniform `z[0..15]` into **`16` SGPRs (`0` VGPR cost!)**, loads `B[row, 0..15]` (`32 B/lane = 2 × global_load_b128` from L2), runs **`8 × v_dot2_f32_f16` (8 cycles)**, and adds `(α/r) * dot` into its FP32 output accumulator!
    - *Prefill (`M_chunk = 8,192`, `B = 512`):* Tiny `Z = X A^T` (`512 × 16` FP16 WMMA, `<2 µs`) + epilogue `Y += Z B^T` (`<0.5%` prefill FLOPs).

### 1.3 TF-Engram (`DEFER`) vs. DiskANN kNN-LM (`REJECT`) & Archival Dense (`REJECT`)
- **TF-Engram (`DEFER`, Priority #3):** Pre-Layer-0 token-addressed `4 KiB` `O_DIRECT` `io_uring` read overlaps `100%` behind `14–30 ms` of GPU Layers `0..47` (`0` GPU VGPRs, `0` GPU dispatches, `192 MiB` DDR4 hash index for `16M` phrases, CPU post-LM-head merge `<5 µs`). Deferred because 264k KV Cartridges + Prompt-Lookup already serve active projects with full deep attention and zero uncalibrated logit-bias KL drift.
- **DiskANN / PageANN kNN-LM (`REJECT`):** Queries post-Layer-23 `h_final` (zero overlap behind Layers `0..22`), stalls `4–12 ms` p99 on `4–8` sequential NVMe random 4K graph hops competing against `4.273 / 7.832 MiB` Wayland cold experts, and burns `640 MiB–6.4 GiB` DDR4 for PQ64 codes.
- **Cold Archival FP16/MXFP8 Dense Layers (`REJECT`):** Inkling L0–19 is natively NVFP4 (`[GROUND_TRUTH §2]`); FP16 attention (`864 MiB`, `+577 MiB` over pinned `0.28 GiB`) evicts `135` VRAM slots—breaking Wayland 4-Pass's `1,536`-expert core lock (`1,472 < 1,536` `[DEAD_ENDS #41]`)—and adds `+1.62 GB/tok` (`+6.8 ms`) decode traffic across 60 visits.

---

## 2. Register, LDS, Memory & Bandwidth Budget (`gfx1102` + 16 GB DDR4 + Single NVMe)

### 2.1 `gfx1102` Kernel Impact (`128 KB = 1,024` VGPRs/SIMD32, `[DEAD_ENDS #1, #19, #38]`)

| Kernel / Module | Extra VGPRs / Wave32 | Final VGPR Bucket (Waves/SIMD32) | Extra LDS / Scratch | Extra Dispatches / Tok | Decode Bandwidth / Latency Tax |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KV Cartridge Deserializer (`256`-tok chunks)** | `0` (copy engine) | N/A | `0 B / 0 B` | `0` (load-time only) | **`0.00 ms` decode**; `~0.45 s` 264k load (`~450×` faster than `215 s` prefill!) |
| **`Fused_QKV_GEMV` + `B z` LoRA Epilogue (`r=16`)** | `0` (`z` in `16` SGPRs, reuses dead K-regs) | **`<=64`** (`16` waves) | `0 B / 0 B` | **`+0`** (or `+96` if atomic-free `A`) | `+29.1 MiB/tok` across 48 visits = **`+0.12 ms/tok` (`+0.85%`)** |
| **`Fused_PostAttn_Router_ERT` + Router LoRA (`r=16`)** | `+8` (packed FP16 `z`) | **`<=64`** (`16` waves) | `0 B / 0 B` | **`+0`** | `+3.56 MiB/tok` = **`+0.015 ms/tok` (`+0.1%`)** |
| **TF-Engram (`DEFER`, pre-L0 `4 KiB` `io_uring`)** | `0` (CPU post-merge) | N/A | `0 B / 0 B` | `0` | **`~0.00 ms` critical path** (`100%` hidden behind L0–47); `0.09%` NVMe BW |
| **DiskANN kNN-LM (`REJECT`, post-L23)** | `0` | N/A | `0 B / 0 B` | `0` | **`+4–12 ms` p99 critical-path stall** (`-25%–45%` decode, Wayland drop!) |
| **Archival FP16 Dense (`REJECT`, 4-Pass)** | `0` | N/A | `0 B / 0 B` | `0` | **`+1.62 GB/tok` (`+6.8 ms/tok`)** + **`-135` VRAM slots** (breaks core lock!) |

### 2.2 8 GB VRAM & 16 GB DDR4 Budget Verification (`ARCHITECTURE_SPEC.md §2.2`, `[DEAD_ENDS #38, #41]`)
- **KV Cartridge (Loaded):** Occupies the **exact** `1.591 GiB` (`K3/V3`) / `1.843 GiB` (`K4/V3`) top-down Unified VRAM Arena already budgeted in Battle #4 (`0 B` extra VRAM, `0 B` extra DDR4!).
- **Multi-LoRA Skill Bank (`r = 16` Attn + Router = `14.53 MiB`/adapter):** Active adapter sits inside fixed VRAM (`14.53 MiB` = `3.4` NVFP4 slots; `<= 4` warm adapters cached in DDR4 = `58 MiB` out of `3.33–5.58 GiB` free DDR4; `<5 ms` NVMe / `1.3 ms` PCIe hot-swap).
- **Scorecard Impact (`[GROUND_TRUTH §3]`):** GDDR6 decode stays **`78%–85%` (`225–261 GB/s`)** (`-0.85%` when `r=16` LoRA active); dispatches stay **`396/tok`** (`298` 2-pass); **`0.000` extra KL** on KV Cartridges and exact FP16 LoRA math (`0` re-quantization drift).

---

## 3. Why Competing Paths Lose Here

1. **Why Weight-Merged LoRAs & Full 3,072-Expert MoE LoRAs Lose:** Merging FP16 `B A` into block-16 `e2m1` NVFP4 corrupts base precision, multiplies `14.60 GiB` disk/RAM storage per skill, triggers `3–5 s` ERT flushes on swap, and breaks deferred Path B rotated INT4; full `r = 16` MoE LoRAs (`972 MiB`) evict `227` Wayland VRAM slots (`33%` of Wayland's entire pool!).
2. **Why DiskANN / PageANN kNN-LM Loses to KV Cartridges & TF-Engram:** Post-Layer-23 query timing makes `4–8` dependent NVMe graph hops unhideable behind Layers `0..22`, colliding directly with `4.273 / 7.832 MiB` Wayland cold-expert reads on our single consumer NVMe (`+4–12 ms` p99 stall), while `PQ64` tables (`640 MiB–6.4 GiB`) breach our 16 GB DDR4 ceiling and require `>=70 min` GPU prefill just to index `10M` tokens.
3. **Why Cold Archival FP16/MXFP8 Dense Layers Lose:** Layers 0–19 were natively trained in NVFP4 (`[GROUND_TRUTH §2]`), so zero-padding dense projections to FP16 yields zero precision gain while consuming `+577 MiB` VRAM (crashing Wayland 4-Pass below the `1,536`-expert core floor `[DEAD_ENDS #41]`) and `+1.62 GB/tok` (`+6.8 ms`) decode traffic.
4. **Why Non-Aligned / Un-Split KV Cartridges Lose:** Failing to mirror Battle #4's exact bit-planed `P = 64` layout (`3,200` / `4,224 B`) forces GPU re-rotation (`H_128 D`) and lossy re-quantization on load; failing to split Chain A (`visits 0..5`) vs. Chain B (`visits 6..7`) breaks Battle #5's 2-Pass load skip and downward `3 → 2` VRAM reclaim (`[DEAD_ENDS #41]`).

---

## 4. Falsifiable Validation Test (`[GUIDE §9.1–§9.5]`)

Run this **<= 2-hour Phase 0 Battle #6 Verification Suite** on RX 7600 + Ryzen 5 5600X + single PCIe 4.0 NVMe CachyOS:

1. **Persistent 256-Token KV Cartridge Bit-Exactness & Load-Speed Gate:**
   - Prefill a `264,192`-token coding/RAG context into `K4/V3` (`1.843 GiB`), flush content-addressed `256`-tok Chain-A/Chain-B chunks (`1,392 + 464 KiB`), drop all VRAM/RAM state, and reload via `O_DIRECT` `io_uring` → `128 MiB` staging ring → Bidirectional 2 MiB VRAM Arena (testing both full 3-pass load and Chain-A-only 2-pass load).
   - **Pass Criteria:** Full 264k reload completes in **`<= 0.75 s`** (`>= 280×` faster than `215 s` prefill), `Cached:` delta **`< 16 MiB`**, **0 GPU re-rotation/re-quantization dispatches**, and **bit-identical greedy logits (`max_abs_diff == 0.0`)** vs. live prefill across 100 generated tokens.
2. **Fused Side-Branch Multi-LoRA (`r = 16`) RGA Static ISA & Hot-Swap Gate (`[GUIDE §9.2–§9.3]`):**
   - Compile `fused_qkv_lora16.comp` (SGPR `z[0..15]` + `B z` epilogue) and `fused_router_lora16.comp` via `rga -s vk-offline --asic gfx1102` + `RADV_DEBUG=shaders`; benchmark `M = 1` decode with `r = 16` active vs. disabled (`RGP` SQTT) and time 100 hot-swaps of `14.53 MiB` adapters from NVMe and DDR4.
   - **Pass Criteria:** `ScratchSize == 0`, `VGPRs <= 64` (`16` waves/SIMD32), `LDS == 0`, decode throughput overhead **`<= 2.0%`** (`<= 0.30 ms/tok` @ 8k), SSD hot-swap **`<= 8 ms`** (`<= 2 ms` from DDR4), and **`max_abs_err < 1e-4`** vs. separate FP32 reference (`0.000` base-weight drift when `alpha = 0`).
3. **Single-NVMe Contention Audit (Why DiskANN kNN-LM Is Rejected vs. TF-Engram):**
   - Replay a Wayland 264k `O_DIRECT` `io_uring` cold-expert workload (`4.273 / 7.832 MiB` misses) concurrently with: (a) 1× `4 KiB` pre-L0 TF-Engram read/tok vs. (b) 6× dependent post-L23 `4 KiB` DiskANN graph hops/tok (`bpftrace` block latency).
   - **Pass/Falsification Criteria:** Confirm DiskANN post-L23 stalls **`>= 3.0 ms` p95 / `>= 6.0 ms` p99** on the critical path (validating `REJECT`), while pre-L0 TF-Engram adds **`<= 0.1 ms`** critical-path overhead (`<1%` NVMe contention, validating `DEFER` as safe Phase 3 R&D).
