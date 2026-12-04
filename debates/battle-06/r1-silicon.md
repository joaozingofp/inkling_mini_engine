# Battle #6 — Round 1 Audit (`@silicon-redteamer`)

**Verdict & Priority Order (Single Consumer PCIe 4.0 NVMe + 8 GB RX 7600 + 5600X + 16 GB DDR4):**
1. **Priority #1 — `ACCEPT`: Persistent 256-Token-Chunked KV Cartridges** (storing Battle #4's exact bit-planed `P = 64` Rescaled Lloyd-Max TurboQuant `K3/V3` / `K4/V3` + `16 MiB` FP16 anchors + **`160 MiB` trailing 40-visit local sliding-window FP16 rings** = `1.751 / 2.003 GiB` @ 264k): delivers **`~400×` TTFT speedup (`~217 s → 0.54 s`)**, `0` re-rotation/re-quantization, `0 ms` decode stall, `0 B` persistent DDR4, and TBW-safe WORM semantics.
2. **Priority #2 — `ACCEPT`: Hot-Swappable Dense-Attention + Cross-Pass + Router-Only Multi-LoRA Skill Bank (`r ≤ 16`, `≤ 32 MiB` FP16)**: FP16 side-branch `B(Ax)` (and pre-rotated `B(A'x')` with `A' = A H^T` for Battle #1's deferred Path B) + lossless merge into `14.2 MiB` FP16 routers (`4 ms` NVMe hot-swap, `+0.11 ms/tok` = `< 1%` decode overhead, `≤ 8` VRAM slots). **BAN full-MoE `972 MiB` LoRAs** on 8 GB VRAM.
3. **Priority #3 — `DEFER` (Phase 2/3 Optional): Train-Free SSD Phrase Memory (`TF-Engram`)**: strictly beats kNN-LM by issuing `1–2` async `4 KiB` `O_DIRECT`/`io_uring` reads pre-Layer-0 hidden behind the `14–45 ms` GPU forward pass (`0 ms` critical-path stall, hard-capped `≤ 256–512 MiB` DDR4, non-blocking drop-on-timeout), but deferred behind KV Cartridges which already provide exact full-attention project memory.
4. **`REJECT`: `DiskANN / PageANN kNN-LM` Datastore**: unhideable post-Layer-23 serial decode stall (`1.5–6.0 ms/query`), `6.40 GiB` PQ index OOMs 16 GB DDR4 headroom (`3.33–5.58 GiB` free), NVMe queue contention on Wayland, and invalidated by LoRAs.
5. **`REJECT`: Cold Archival FP16/MXFP8 Dense Layers for 4-Pass Escalation**: breaks Wayland 264k 4-Pass core lock (`1,472 < 1,536` `[DEAD_ENDS #41]`) if VRAM-pinned, hits a `197–566 ms/tok` PCIe/NVMe streaming wall if off-VRAM, and is mathematically redundant on natively NVFP4/MXFP8-trained weights whose routers and rank-64 cross-pass gates are already `PINNED_STATIC` FP16 (`[GROUND_TRUTH §2]`).

---

## 1. Hard Roofline / Resource Check

All bounds strictly enforce `GROUND_TRUTH.md`, `DEAD_ENDS.md (#1–#45)`, `ARCHITECTURE_SPEC.md`, and `battle-01`–`battle-05` verdict cards (Wayland: `4.40 GiB` Unified Arena, `6.00 GiB` CPU-only `MAP_HUGETLB` RAM, `5.58 GiB` free DDR4, `37.3%` NVMe spill; Headless: `6.25 GiB` Arena, `9.54–10.65 GiB` RAM, `3.33–4.44 GiB` free DDR4, `0%` NVMe; PCIe 4.0 x8 `11.5 GB/s` sustained via `128 MiB` staging ring `[DEAD_ENDS #19]`; single consumer PCIe 4.0 NVMe `~4.0 GB/s` sequential / `60–110 µs` random 4 KiB low-QD read).

### 1.1 Sub-Module Roofline Comparison Matrix (`264,192` Context, Single Consumer NVMe)

| SSD-Backed Module | On-Disk Size | Persistent VRAM / DDR4 Cost | Critical-Path Decode Tax | Prefill / Swap Time | Wayland `1,536` Core Lock (`[DEAD_ENDS #41]`) | Verdict (Priority) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 256-Tok KV Cartridges** (`K3/V3` or `K4/V3` + `160 MiB` local rings) | `1.75 / 2.00 GiB` | `0 B` extra (`1.59 / 1.84 GiB` already budgeted) / `0 B` DDR4 | **`0.00 ms`** (0 decode I/O) | **`0.54 s`** restore vs. `~217 s` prefill (**`400×`**!) | **INTACT** (`1,703 / 1,643 > 1,536`) | **`ACCEPT` (#1)** |
| **2A. `TF-Engram` Phrase Store** (pre-Layer-0 async `io_uring`) | `1–20 GiB` | `0 B` VRAM / `256–512 MiB` DDR4 Bloom+dir | **`0.00 ms`** (100% hidden behind `14–45 ms` GPU pass) | `~0.1 ms` async (non-blocking) | **INTACT** | **`DEFER` (#3)** |
| **2B. `DiskANN / PageANN kNN-LM`** (post-Layer-23 `h_final` query) | `40–400 GiB` | `0 B` VRAM / **`6.40 GiB` DDR4** (100M×64B PQ → **OOM!**) | **`+1.5–6.0 ms/query` SERIAL** (8–12 NVMe hops, 0 overlap!) | `1.85 hrs` offline index per 16M tok | **OOMs 16 GB DDR4** | **`REJECT`** |
| **3A. Attn + Gate + Router LoRA** (`r = 16`, FP16 side-branch) | **`16–32 MiB`** | **`16–32 MiB`** (`4–8` slots) / `0 B` DDR4 | **`+0.11 ms/tok`** (`26.8 MB` = `0.8%` GDDR6) | **`4.0 ms`** NVMe swap | **INTACT** (`1,635 > 1,536`) | **`ACCEPT` (#2)** |
| **3A-Alt. Full-MoE LoRA** (3,072 experts, `r = 16`, FP16) | `972 MiB` | **`972 MiB` (`-227` VRAM slots!)** | `+7.6%` MoE bytes + re-pack stall | `250 ms` swap | **BREACHED** (`1,416 < 1,536`!) | **`REJECT`** |
| **3B. Archival FP16 Dense Layers** (24 Attn + LM Head, 4-Pass) | `1.21–2.15 GiB` | **`+578 MiB` (Attn) to `+1.21 GiB` (+LM)** | **`+5.7 ms/tok`** pinned / **`+197–566 ms/tok`** streamed! | `150–500 ms` swap | **BREACHED** (`1,472 < 1,536`!) | **`REJECT`** |

### 1.2 Exact LoRA Mathematical Compatibility Audit (`Path A` NVFP4/MXFP8 & Deferred `Path B` Rotated `iu4`)
- **Why In-Place Weight Merging FAILS on Both Path A and Deferred Path B:**
  - *Path A (`battle-01/verdict-card.yaml`):* Native `e2m1` has only 16 non-uniform levels (`{0, ±0.5..±6}`) + block-16 `e4m3` scales. Merging FP16 $\Delta W = B A$ into quantized weights requires dequantizing `W`, adding `BA`, and re-quantizing—rounding small LoRA updates `< 0.25 × scale` to **zero**, destroying fine-tuned skills, and mutating shared base weights.
  - *Deferred Path B (`[GUIDE §6]`, `battle-01/verdict-card.yaml`):* Base weights are offline rotated ($W' = W H^T$), GPTQ-quantized to symmetric INT4, and `16(N)×32(K)` WMMA lane-permuted; runtime weight merge would require re-running GPTQ!
- **Exact Orthogonal Side-Branch Solution (Compatible With BOTH Path A & Deferred Path B!):**
  - *Path A:* Keep base weights immutable; evaluate FP16 side-branch $y = W_{\text{NVFP4}} x + B(A x)$ (`24` attn layers `Q/K/V/O`, `r = 16` = `6.68M` params = `13.37 MiB` FP16; `48` virtual visits read `26.8 MB/tok` = **`0.11 ms/tok`** at `240 GB/s`).
  - *Deferred Path B (Orthogonal Invariance):* Activations arrive already rotated ($x' = H x$, $H^T H = I$). Pre-rotate the tiny `A` matrix **once at load time** ($A' = A H^T$, `< 0.1 ms` on GPU): then $y = W' x' + B(A' x')$ is **algebraically bit-exact** with **zero extra FWHTs** and **zero base-weight mutation**!
  - *Router-Only & Cross-Pass LoRAs:* Because routers (`24 × 2304 × 128 = 14.2 MiB`) and rank-64 cross-pass gates are **already `PINNED_STATIC` FP16** (`[GROUND_TRUTH §2]`), merge $W_{\text{router}} + B A$ losslessly into a `14.2 MiB` FP16 working buffer in `< 0.2 ms` (`0` extra runtime dispatches, `0` extra FLOPs!).

### 1.3 Exact Archival FP16/MXFP8 Dense Layer Rooflines Under 4-Pass Escalation (`60` Virtual Visits)
- **Attention Dense Params (`24` layers × `2304 × (3072 + 1024 + 1024 + 3072)`):** `453.0M` params = `0.28 GiB` in Path A vs. `0.435 GiB` MXFP8 (`+159 MiB`, `-37` NVFP4 slots) vs. **`0.844 GiB` FP16 (`+578 MiB`, `-135` NVFP4 slots)**. Adding FP16 LM Head (`1.24 GiB` vs. `0.62 GiB` Q8_0) adds **`+635 MiB` (`-148` slots)** → total **`+1.21 GiB` (`-283` NVFP4 slots)**.
- **Wayland 264k 4-Pass Core-Lock Failure (`[DEAD_ENDS #38, #41]`):** Wayland 4-Pass `K3/V3` has only `537` prefill VRAM + `1,070` RAM = `1,607` slots (`+71` slots = `303 MiB` above the `1,536` core floor). Pinning FP16 Attention (`-135` slots) drops total to **`1,472 < 1,536`** — breaching the `6.41 GiB` core lock!
- **Off-VRAM Streaming Collapse (`60` Visits):** Streaming `37.75 MB/layer` FP16 Attention across `60` visits = **`2.265 GB/token`** → **`197 ms/tok` (`5.0 tok/s`)** over `11.5 GB/s` PCIe 4.0 x8 or **`566 ms/tok` (`1.7 tok/s`)** from `4.0 GB/s` NVMe!

---

## 2. Failure Modes & Hidden Taxes

1. **Serial Post-Layer-23 `DiskANN / PageANN kNN-LM` Decode Stall & 16 GB DDR4 PQ OOM (`[GROUND_TRUTH §1]`, `ARCHITECTURE_SPEC.md §2.2`):** Because kNN-LM requires the final post-Layer-23 hidden state $h_{\text{final}}$, **0% of its latency overlaps with the 48-visit forward pass**. On a single consumer NVMe, `8–12` dependent 4 KiB Vamana graph hops cost `0.65–1.50 ms` idle and **`2.5–6.0 ms` serially** under Wayland cold-expert `4.273/7.832 MiB` `io_uring` contention, while a 100M-token 64-byte PQ index (`6.40 GiB`) **instantly OOMs** both Headless (`3.33–4.04 GiB` free DDR4) and Wayland (`5.58 GiB` free).
2. **Archival FP16/MXFP8 Dense Layers Are Mathematically Redundant & Break 4-Pass Wayland Core Lock (`[GROUND_TRUTH §2]`, `[DEAD_ENDS #41]`):** Inkling 2 Mini was **natively trained in NVFP4 (L0–19) and MXFP8 (L20–23)** with FP16 routers/cross-pass gates already `PINNED_STATIC` in VRAM. Promoting native NVFP4 dense layers to FP16 adds zero training information while either breaking Wayland's `1,536` core lock (`1,472 < 1,536` if VRAM-pinned, `+5.7 ms/tok` GDDR6) or crashing decode to `5.0 tok/s` (`197 ms/tok` PCIe streaming across 60 visits).
3. **Incomplete KV Cartridge Snapshots (Missing `160 MiB` Local Rings & PRNG Seeds) & TBW Abuse (`battle-04/verdict-card.yaml`):** Saving only the 8 global KV caches (`1.591 / 1.843 GiB`) without the **trailing `1,024` tokens of the 40 local sliding-window FP16 rings (`160 MiB`)**, `16 MiB` FP16 anchors, and exact `D_±1` FWHT PRNG seed forces a `~0.5 s` re-prefill or corrupts local attention on restore. Continuously flushing KV chunks per-token burns NVMe write endurance and stalls `io_uring` reads; cartridges MUST flush strictly as **WORM project checkpoints on explicit session save/pause** (`≤ 20 GB/day` = `< 1.2%` of 600 TBW/yr).
4. **Naive Full-MoE LoRA (`972 MiB`) & Weight-Merge Precision Destruction (`[DEAD_ENDS #11, #38]`):** Merging FP16 LoRA deltas into native `e2m1` NVFP4 or rotated GPTQ-INT4 rounds small updates to zero and destroys multi-adapter hot-swapping, while pinning a `972 MiB` (`r = 16`) full-MoE LoRA evicts **`227` NVFP4 VRAM slots**—breaking Wayland's `1,536` core lock (`1,416 < 1,536`).

---

## 3. Minimum Conditions to Survive Audit

- **Priority #1 — KV Cartridges (`ACCEPT`):** Pack each `256`-token chunk as `4 × P=64` exact Battle #4 bit-planed pages (`1,600 KiB` `K3/V3` / `1,856 KiB` `K4/V3`, 4 KiB-aligned `O_DIRECT` `[DEAD_ENDS #16, #35]`) plus a header/trailer holding the `16 MiB` FP16 anchor, **`160 MiB` trailing 40-visit local FP16 ring snapshot**, `D_±1` rotation seed, and SHA-256 digest (`1.751 / 2.003 GiB` @ 264k). Stream via `O_DIRECT` + `io_uring` → `128 MiB` Vulkan staging ring → Bidirectional 2 MiB Arena strictly at **session init** (`<= 0.7 s`, `0` decode NVMe contention, WORM flush only on explicit save/exit).
- **Priority #2 — Multi-LoRA Skill Bank (`ACCEPT`):** Restrict hot-swappable adapters to **Dense Attention + Cross-Pass Gate + Router-Only (`r ≤ 16`, `≤ 32 MiB` FP16, `<= 8` VRAM slots)**. Execute Attention LoRA as an **FP16 side-branch `B(Ax)`** (with load-time `A' = A H^T` pre-rotation if Path B prefill is ever enabled), merge Router/Cross-Pass LoRAs losslessly into `14.2 MiB` FP16 working copies (`+0` dispatches), and keep fused side-branch VGPRs **`<= 64` (`0` scratch)** with **`<= +96` dispatches** (`<= 492 << 1,500` `[GROUND_TRUTH §3 #2]`).
- **Priority #3 — `TF-Engram` (`DEFER` to Phase 2/3):** Hard-cap DDR4 Bloom+directory at **`<= 256–512 MiB`**, submit `<= 1` `4 KiB` async `O_DIRECT` `io_uring` read pre-Layer-0 with **non-blocking drop-on-timeout** (`0.00 ms` critical-path stall guaranteed), strictly lower NVMe queue priority than `S_DISK` cold experts.
- **Hard Bans:** **`REJECT`** `DiskANN/PageANN kNN-LM`, **`REJECT`** archival FP16/MXFP8 dense layers under 4-pass escalation, and **`REJECT`** full-MoE `972 MiB` LoRAs on 8 GB VRAM.

---

## 4. Falsifiable Phase 0 Check

Execute these three exact verification gates on RX 7600 + Ryzen 5 5600X + single PCIe 4.0 NVMe (`[GUIDE §9.1–§9.4]`):

1. **264k KV Cartridge `O_DIRECT` Restore & Bit-Exact Continuity Gate:**
   ```bash
   # Stream 2.003 GiB K4/V3 + 160 MiB local-ring cartridge via io_uring -> 128 MiB Vulkan staging -> 2 MiB Arena:
   ./bench_kv_cartridge --size-gb 2.003 --chunk-tok 256 --staging-mb 128 --verify-sha256 --check-first-token-kl
   grep -E 'Cached:|SwapFree:' /proc/meminfo
   ```
   **Pass/Fail Threshold:** Full 264k restore completes in **`<= 0.75 s`** (`>= 2.8 GB/s` end-to-end NVMe→VRAM), `Cached` delta **`< 16 MiB`**, `SwapFree` delta **`= 0 KiB`**, `0` `vkAllocateMemory` calls, and restored-vs-live next-token logit diff **`== 0.0` (bit-exact)** confirming zero re-quantization and intact 40-visit local rings.

2. **Multi-LoRA `r = 16` FP16 Side-Branch ISA & Overhead Gate (`rga` + `RGP`, `[GUIDE §9.2–§9.3]`):**
   ```bash
   rga -s vk-offline --asic gfx1102 --isa lora_isa.txt --comp qkv_nvfp4_lora_r16.comp
   MESA_VK_TRACE=rgp ./bench_lora_swap --rank 16 --adapters 4 --swap-iters 50 --verify-pathb-ortho
   ```
   **Pass/Fail Threshold:** `ScratchSize == 0`, `VGPRs <= 64` (16 waves/SIMD32), NVMe hot-swap **`<= 8 ms`**, decode overhead **`<= 1.5%` (`<= +0.25 ms/tok` @ 8k)**, and algebraic check confirms `max_abs_err < 1e-4` between `B(Ax)` and Path B rotated `B((AH^T)(Hx))`.

3. **kNN-LM vs. `TF-Engram` Single-NVMe Contention Falsification Benchmark (`bpftrace`, `[GUIDE §9.4]`):**
   ```bash
   # Run concurrent Wayland 4.273 MiB cold-expert io_uring reads alongside (a) 10-hop 4 KiB DiskANN vs (b) 1-read pre-L0 TF-Engram:
   ./bench_nvme_contention --cold-expert-mb 4.273 --mode diskann_10hop,tf_engram_prel0 --iters 1000
   ```
   **Pass/Fail Threshold:** Confirms `diskann_10hop` adds **`>= 1.5 ms` p50 / `>= 4.0 ms` p99** serial decode stall under concurrent cold-expert reads (validating `REJECT`), while `tf_engram_prel0` completes **`>= 98%`** of reads inside the `14 ms` GPU window with **`0.00 ms` critical-path stall**.
