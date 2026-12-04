# Battle #3 — Round 1 Audit (`@silicon-redteamer`)

**Verdict:**
1. **Backing Store & RAM Pool:** **Pure `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED`, `SQPOLL=off`, 1 GiB-sliced `iovec`s) into CPU-only `MAP_HUGETLB` 2 MiB huge-pages** WINS across both Wayland Desktop and Headless TTY. Both `mmap`+`mlock`+`madvise(MADV_DONTNEED)` (HotPin) and Hybrid (`mmap` prefill + `O_DIRECT` decode) **FAIL** Linux page-cache isolation, Zen 3 DTLB, and VFS coherency audits.
2. **Cold-Expert Break-Even (`M_break`):** **5600X AVX2 in DDR4 + `9.2 KB` FP32 ReBAR partials (`[DEAD_ENDS #25]`) WINS strictly for `M ≤ 5` (NVFP4 `4.273 MiB`) and `M ≤ 8` (MXFP8 `7.832 MiB`)** on Wayland (5 pinned AVX2 cores; `M ≤ 6` / `M ≤ 10` on Headless 6 cores), beating `12.5 GB/s` PCIe 4.0 x8 staging-ring H2D by **`2.8×–3.8×` at `M = 1`**. Above `M_break` (and for 100% of `M_chunk = 8,192` prefill `[DEAD_ENDS #14]`), **double-buffered `2 × 64 MiB` Vulkan staging-ring H2D + GPU execution** wins.
3. **Eviction, Pinning & Prefetch Policy:** Enforce **Heat-Per-Byte (`loop_weight / size_MiB`: `5.5×` Core NVFP4 vs. MXFP8)** with **`PINNED_STATIC` capped at `≤ 30%–35%` of VRAM slots**, **100% homogeneous NVFP4 VRAM on Wayland (`706` slots)** (zero dual-slab fragmentation; MXFP8 lives in RAM Slab 1), **Pass 1→3 core lock (`6.70 GiB > 6.41 GiB`, 0× NVMe re-reads)**, **submit-boundary VRAM promotion with `≥ 1.25×` hysteresis** (no 1-hit RAM→VRAM speculative promotion), and **NVMe-only (`LOC_DISK_ONLY → RAM` 8-slot quarantine) loop-stability prefetch on Layers 9–12**, strictly gated OFF on Layer 18 and whenever rolling accuracy `< 65%`.

---

## 1. Hard Roofline / Resource Check

All bounds enforce `GROUND_TRUTH.md`, `DEAD_ENDS.md (#1–#25)`, `battle-01/verdict-card.yaml` (`4.273 MiB` NVFP4, `7.832 MiB` MXFP8, `14.60 GiB` total, `6.41 GiB` for 12 core layers 6–17 `[DEAD_ENDS #11]`), and `battle-02/verdict-card.yaml` (CPU-only `6.0–9.8 GiB` `MAP_HUGETLB` pool + `64–128 MiB` Vulkan staging ring + `34–68 MiB` submit-boundary VRAM promo ring + `9.2 KB` FP32 ReBAR partials `[DEAD_ENDS #19, #21, #25]`).

### 1.1 Backing Store & Zen 3 TLB / Page-Cache Math (`16.00 GiB` DDR4, `[GROUND_TRUTH §1]`, `[GUIDE §7]`)
- **Wayland 264k Headroom (`battle-02/verdict-card.yaml`):** `2.95 GiB` VRAM (`706` NVFP4 slots) + `6.00 GiB` RAM (`4.00 GiB` = `958` NVFP4 + `2.00 GiB` = `261` MXFP8) + `3.20 GiB` OS/KDE + `0.70 GiB` embed + `0.52 GiB` runtime = **`5.58 GiB` free RAM** vs. **`5.65 GiB` cold NVMe overflow (`1,147` experts)**. Any buffered `mmap` read across one `M_chunk = 8,192` prefill chunk overflows `5.58 GiB` and triggers `kswapd` swap thrashing.
- **Zen 3 5600X L2 DTLB Reach (`2,048` entries):**
  - `4 KiB` `mmap` pages: `8 MiB` total reach $\Rightarrow$ **`1,094` DTLB misses per `4.273 MiB` NVFP4 expert** (`2,005` per `7.832 MiB` MXFP8 expert).
  - `2 MiB` `MAP_HUGETLB` huge-pages: **`4.00 GiB` total reach** $\Rightarrow$ **`2–3` DTLB entries/expert** (**`365×` fewer DTLB misses**).
- **Headless TTY 264k Startup (`4.80 GiB` VRAM + `9.80 GiB` RAM = `14.60 GiB` = `100%` in-memory):** One-shot `O_DIRECT` + `io_uring` sequential load at `3.5–5.0 GB/s` NVMe completes in **`3.0–4.2 s`** with **`0 B` page-cache inflation** (`4.18 GiB` free DDR4) and **`0` runtime NVMe reads** across 8k–264k decode and prefill.

### 1.2 Exact Cold-Expert Break-Even (`M_break`): 5600X AVX2 DDR4 vs. Staging-Ring PCIe + RX 7600 (`[GUIDE §2.7, §3 Idea 6]`, `[DEAD_ENDS #3, #8, #19, #25]`)
- **5600X AVX2 Roofline (`4.45 GHz` all-core, `~34 GB/s` sustained dual-channel DDR4-3200 of `40 GB/s` peak, `15.925 MFLOPs/expert/token`):**
  - **Core Partitioning:** Wayland pins **5 cores** to AVX2 (`core 0` reserved for KDE KWin + `io_uring` CQE + 8-block Vulkan submits → `356 GFLOPs/s` peak, `~215 GFLOPs/s` effective FP32 FMA = **`+74 µs/token`** marginal); Headless uses **6 cores** (`427 GFLOPs/s` peak, `~255 GFLOPs/s` effective = **`+62 µs/token`** marginal).
  - **Fixed `M = 1` Floor (DDR4 Read + AVX2 `e2m1` `vpshufb`/`vcvtph2ps` Unpack + `9.2 KB` FP32 ReBAR WC `[DEAD_ENDS #25]`):**
    - `NVFP4 (4.48 MB)`: DDR4 `132 µs` vs. 5-core unpack ALU `134 µs` + `~10 µs` ReBAR handshake = **`145–160 µs`** Wayland (`130–145 µs` Headless).
    - `MXFP8 (8.21 MB)`: DDR4 `241 µs` + `~10 µs` ReBAR = **`255–270 µs`** Wayland (`225–245 µs` Headless).
- **Staging-Ring H2D + RX 7600 Roofline (`11.5 GB/s` sustained of `12.5 GB/s` PCIe 4.0 x8 + CPU→Staging `memcpy` per `[DEAD_ENDS #19]` + GPU kernel + submit):**
  - `NVFP4 (4.48 MB)`: `390 µs` PCIe + `~40–100 µs` staging `memcpy` (pipelined 256 KB chunks) + `~20 µs` GPU + `~15 µs` submit = **`465–525 µs`**.
  - `MXFP8 (8.21 MB)`: `714 µs` PCIe + `~70–110 µs` staging `memcpy` + `~35 µs` GPU + `~15 µs` submit = **`835–875 µs`**.

| Token Count `M` | NVFP4 (`4.273 MiB`) 5600X (5C / 6C) | NVFP4 PCIe+GPU | Winner (NVFP4) | MXFP8 (`7.832 MiB`) 5600X (5C / 6C) | MXFP8 PCIe+GPU | Winner (MXFP8) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M = 1`** | **`150 µs` / `135 µs`** | `465–525 µs` | **5600X (`3.1×–3.8×`)** | **`260 µs` / `235 µs`** | `835–875 µs` | **5600X (`3.2×–3.7×`)** |
| **`M = 3`** | **`300 µs` / `265 µs`** | `465–525 µs` | **5600X (`1.6×–2.0×`)** | **`410 µs` / `365 µs`** | `840–880 µs` | **5600X (`2.0×–2.4×`)** |
| **`M = 5`** | **`450 µs` / `390 µs`** | `475–535 µs` | **Crossover (Wayland)** | **`560 µs` / `490 µs`** | `845–885 µs` | **5600X (`1.5×–1.8×`)** |
| **`M = 6–7`** | `525–600 µs` / `455–520 µs` | **`480–540 µs`** | **PCIe + GPU** | **`635–710 µs` / `555–620 µs`** | `850–890 µs` | **5600X (`1.2×–1.6×`)** |
| **`M = 8–10`** | `675–825 µs` / `580–705 µs` | **`490–550 µs`** | **PCIe + GPU** | `785–935 µs` / `680–805 µs` | **`855–895 µs`** | **Crossover (`M≈9–11`)** |
| **`M = 512` (Prefill)** | `~38 ms` | **`~0.75 ms`** | **PCIe + GPU (`50×`)** | `~38 ms` | **`~1.1 ms`** | **PCIe + GPU (`34×`)** |

### 1.3 Value-Per-Byte VRAM Eviction & Core-Lock Math (`[GUIDE §3 Idea 5, §7]`)
- **Latency Saved per MiB of VRAM per Token (`M = 1`):**
  - **Looped Core NVFP4 (L6–17, `3×` visits / `4.273 MiB`):** $(3 \times 150\text{ }\mu\text{s}) / 4.273\text{ MiB} = \mathbf{105.3\text{ }\mu\text{s/MiB}}$ (**`3.17×` MXFP8!**).
  - **Non-Core NVFP4 (L0–5, L18–19, `1×` / `4.273 MiB`):** $150 / 4.273 = \mathbf{35.1\text{ }\mu\text{s/MiB}}$.
  - **Final MXFP8 (L20–23, `1×` / `7.832 MiB`):** $260 / 7.832 = \mathbf{33.2\text{ }\mu\text{s/MiB}}$ — **lower per-MiB value than even single-pass NVFP4**, and **`3.17×` lower than core NVFP4**!
- **Wayland Prefill Core-Lock Floor (`[GUIDE §7 Rule 4]`, `[DEAD_ENDS #11]`):** Reclaiming `0.25 GiB` transient prefill micro-wave streaming buffer (`2 × 128 MiB`, 16 NVFP4 or 16 MXFP8 experts/wave) from the `2.95 GiB` VRAM pool leaves `2.70 GiB` (`647` NVFP4 slots) + `4.00 GiB` NVFP4 RAM (`958` slots) = **`6.70 GiB` (`1,605` slots) > `6.41 GiB` (`1,536` core experts L6–17)** $\Rightarrow$ **0× 3-pass NVMe re-reads** during `M_chunk = 8,192` prefill, then `0.25 GiB` (`+60` NVFP4 slots) is reclaimed immediately for decode (`[GUIDE §3 Idea 5]`).

---

## 2. Failure Modes & Hidden Taxes

1. **Linux `madvise(MADV_DONTNEED)` Page-Cache Myth & Hybrid VFS Coherency Stall (`[GUIDE §7]`):** In Linux (`mm/madvise.c`), `madvise(MADV_DONTNEED)` on file-backed `mmap` unmaps process PTEs but **DOES NOT evict clean pages from the global kernel page cache** (only `posix_fadvise(POSIX_FADV_DONTNEED)` hints eviction, and silently skips active readahead pages). On Wayland Desktop (`5.58 GiB` free RAM vs. `5.65 GiB` cold experts), HotPin `mmap` bleeds page cache until `kswapd` swaps KDE/engine heap, while synchronous major page faults block `0.9–2.0 ms` and 4 KiB pages burn `1,094` Zen 3 DTLB misses/expert. Hybrid (`mmap` prefill + `O_DIRECT` decode on the same file) triggers Linux VFS `invalidate_inode_pages2_range()` serialization stalls on every overlapping `O_DIRECT` read while leaking `5.65 GiB` page cache right into decode.
2. **`io_uring` `1 GiB` `iovec` Limit & `SQPOLL` Core Theft on 6C/12T 5600X (`[GROUND_TRUTH §1]`, `[GUIDE §7]`):** Registering a contiguous `6.0–9.8 GiB` `MAP_HUGETLB` pool as a single `IORING_REGISTER_BUFFERS` `iovec` fails Linux's `1 GiB` per-`iovec` cap (`-EINVAL`). Worse, enabling `IORING_SETUP_SQPOLL` pins a busy kernel polling thread on 1 of 6 physical cores—permanently stealing **`16.7%` of 5600X AVX2 throughput** (`+25 µs/miss` on Wayland) even in Headless mode where NVMe I/O is `0 B/s`!
3. **1-Hit Speculative RAM→VRAM Promotion Thrashing & Unbounded `L -> L+1` / Layer 18 NVMe Prefetch (`[GUIDE §8 Lever 4]`, `[DEAD_ENDS #21]`):** Promoting one `4.273 MiB` expert over PCIe (`390 µs`) costs **`2.6×` more** than running it once on 5600X AVX2 (`150 µs`), and PCIe DMA steals `11.5 GB/s` from DDR4 (`34 → 22.5 GB/s`), slowing concurrent CPU cold misses by `~35%`. Speculative RAM→VRAM promotion on a single hit (or prefetching Layer 18 at `50%–70%` churn `[GUIDE §8 Lever 4]`) causes net slowdowns and evicts hotter experts; likewise, running `L -> L+1` router lookahead on approximate pre-MoE residuals (`h_L + Attn_L`) without an online accuracy gate clogs `io_uring` NVMe queues with false-positive `0.9 ms` reads.
4. **Over-Pinning `PINNED_STATIC` & Dual-Slab VRAM Fragmentation (`[GUIDE §7 Rule 3]`):** Pinning `>60%` of Wayland's `706` VRAM slots via static `imatrix` counts starves dynamic adaptation on domain shifts (prose → systems code), collapsing hit rate `<70%`. Mixing `7.832 MiB` MXFP8 experts into VRAM at equal priority with `4.273 MiB` 3×-looped core experts wastes **`3.17×` latency-saved/MiB** and causes external slab fragmentation when evicting two `4.273 MiB` slots to fit one `7.832 MiB` slot.

---

## 3. Minimum Conditions to Survive Audit

- **Pure `O_DIRECT` + `io_uring` `MAP_HUGETLB` Pool:** Open checkpoint strictly `O_RDONLY | O_DIRECT` (4 KiB-aligned dual-slab file). Register the CPU-only `6.00 GiB` (Wayland) / `9.80 GiB` (Headless) `MAP_HUGETLB` pool (`[DEAD_ENDS #19]`) as **6–10 separate `1 GiB` `iovec` entries** via `IORING_REGISTER_BUFFERS`, with **`SQPOLL=off`** (`io_uring_enter` batched per miss layer). Allocate an **8-slot (`34.2 MiB`) NVMe prefetch quarantine ring** inside the `6.00 GiB` RAM pool so speculative NVMe prefetches never evict `LOCKED_IN_PASS` or hot core slots.
- **Exact `M_break` & Core-Affinity Contract:** Pin AVX2 workers to **cores 1–5** on Wayland (`core 0` for KWin + `io_uring` + Vulkan submits; all **6 cores** on Headless). Execute all cold experts with **`M ≤ 5` (NVFP4) / `M ≤ 8` (MXFP8)** on Wayland (`M ≤ 6` / `M ≤ 10` Headless) strictly on 5600X AVX2 in DDR4 returning **`9.2 KB` FP32 ReBAR partials (`[DEAD_ENDS #25]`)**. Route **`M > M_break`** and **100% of `M_chunk = 8,192` prefill** through the double-buffered **`2 × 64 MiB = 128 MiB` Vulkan staging ring** (`[DEAD_ENDS #19]`) into a **`256 MiB` transient prefill VRAM micro-wave ring** (16 experts/wave, reclaimed into `+60` decode NVFP4 VRAM slots immediately after prefill `[GUIDE §3 Idea 5]`), empirically choosing compute-shader GTT copy vs. `VK_QUEUE_TRANSFER_BIT` SDMA at Phase 0 (`[DEAD_ENDS #8]`).
- **Heat-Per-Byte Eviction, Bounded Pinning & Gated Prefetch:**
  - Score every expert by **`heat_per_MiB = decaying_heat × (loop_weight / size_MiB)`** (`decay = 0.995/tok`, `3×` on layers 6–17). Keep **100% of Wayland's `2.95 GiB` VRAM pool homogeneous `4.273 MiB` NVFP4 Slab 0** (`706` slots; optional `16`-slot/`125 MiB` MXFP8 sub-slab only on Headless `4.80 GiB` if top-16 L20–23 experts beat core heat-per-MiB).
  - Cap `imatrix` `PINNED_STATIC` at **`≤ 30%–35%` of VRAM slots** (`≤ 240` Wayland / `≤ 380` Headless, strictly inside layers 6–17), leaving `≥ 65%` dynamic.
  - Lock all `1,536` core experts (`6.41 GiB`) across Passes 1→3 (`pass_mask = 0b111`) inside `2.70 GiB VRAM + 4.00 GiB NVFP4 RAM = 6.70 GiB` during cold prefill (`0×` NVMe re-reads).
  - Restrict RAM→VRAM promotion (`34–68 MiB` submit-boundary ring `[DEAD_ENDS #21]`) strictly to **`heat_per_MiB >= 1.25× victim` AND `>= 2` hits in 16 tokens** (zero 1-hit speculative PCIe promotions). Restrict `io_uring` NVMe prefetch strictly to **Wayland `LOC_DISK_ONLY` misses** on **Layers 9–12 Pass-0→1/2** (hard-disabled on Layer 18, and auto-disabled on any layer whose 64-token rolling hit rate drops **`< 65%`**).

---

## 4. Falsifiable Phase 0 Check

Execute these four exact hardware verification benchmarks on RX 7600 + Ryzen 5 5600X + CachyOS (`[GUIDE §9.1, §9.4]`):

1. **`O_DIRECT` `io_uring` vs. `mmap`+`madvise` Page-Cache & Zen 3 DTLB Audit (`perf stat`, `bpftrace`, `[GUIDE §9.4]`):**
   ```bash
   # Pre-allocate 14.60 GiB 4 KiB-aligned mock checkpoint; run 2,000 random 4.273 MiB + 7.832 MiB reads:
   perf stat -e dTLB-load-misses,page-faults,cycles -- \
     ./bench_tier_io --mode odirect_uring_hugetlb --ram-cap-gb 6 --iovec-gb 1 --sqpoll 0 --reads 2000
   perf stat -e dTLB-load-misses,page-faults,cycles -- \
     ./bench_tier_io --mode mmap_mlock_madvise --ram-cap-gb 6 --reads 2000
   grep -E 'Cached:|SwapFree:|HugePages_Free:' /proc/meminfo
   ```
   **Pass/Fail Thresholds:** `odirect_uring_hugetlb` achieves **`Cached` delta `< 16 MiB`**, **`SwapFree` delta `= 0 KiB`**, **`≥ 100×` fewer `dTLB-load-misses`** than `mmap`, NVMe `4.273 MiB` p95 **`≤ 1.3 ms`** (`7.832 MiB` p95 **`≤ 2.2 ms`**), and `mmap_mlock_madvise` confirms `> 1 GiB` page-cache bloat (falsifying HotPin on 16 GB DDR4).

2. **Empirical `M_break` Crossover & Dual-Slab Contention Sweep (`[GUIDE §9.1]`, `[DEAD_ENDS #8, #19, #25]`):**
   ```bash
   # Sweep M in {1,2,3,4,5,6,8,10,12,16} on NVFP4 (4,481,024 B) & MXFP8 (8,212,480 B) under live KDE Wayland:
   taskset -c 1-5 ./bench_m_break --arm avx2_rebar_fp32 --m 1,2,3,4,5,6,8,10,12,16 --cores 5,6
   ./bench_m_break --arm vk_staging_compute_copy --staging-mb 128 --m 1,2,3,4,5,6,8,10,12,16
   ./bench_m_break --arm vk_staging_sdma --staging-mb 128 --m 1,2,3,4,5,6,8,10,12,16
   ```
   **Pass/Fail Thresholds:** Confirms `M = 1` 5600X AVX2 + `9.2 KB` FP32 ReBAR completes in **`≤ 170 µs` (NVFP4)** / **`≤ 280 µs` (MXFP8)** (`≥ 2.5×` faster than PCIe staging), locks exact empirical `M_break` (predicted `5–6` NVFP4, `8–10` MXFP8), and locks compute-copy vs. SDMA at **`≥ 11.0 GB/s`** sustained H2D.

3. **Routing Trace Replay Simulator (Heat-Per-Byte, `PINNED_STATIC` Cap, & Prefetch Gate, `[GUIDE §9.4]`):**
   ```bash
   # Replay 50k tokens (code + prose + 264k retrieval, 48 visits x top-8) through 3-tier ERT simulator:
   python3 tools/sim_ert_replay.py --trace traces/inkling_50k.bin \
     --vram-gb 2.95,4.80 --ram-gb 6.00,9.80 --pin-frac 0.0,0.30,0.60 \
     --policy heat_per_mib,plain_lru --prefetch none,l9_12_gated,all_layers
   ```
   **Pass/Fail Thresholds:** `heat_per_mib` + `30%` `PINNED_STATIC` beats `plain_lru` and `60%` over-pinning by **`≥ 5%` hit rate** on domain-switch traces; `l9_12_gated` hits **`≥ 80%` prefetch accuracy** with **`0` `LOCKED_IN_PASS` evictions** while confirming Layer 18 `< 55%` (auto-gated OFF); prefill trace confirms **`0` 3-pass core NVMe re-reads**.

4. **Concurrent Wayland Decode + Prefill `M_chunk = 8,192` Stress Gate (`[GUIDE §9.3–§9.4]`):**
   ```bash
   bpftrace -e 'tracepoint:block:block_rq_issue { @t[args->sector]=nsecs; } tracepoint:block:block_rq_complete /@t[args->sector]/ { @us=hist((nsecs-@t[args->sector])/1000); delete(@t[args->sector]); }' &
   ./bench_e2e_tiers --profile wayland_264k --prefill-chunk 8192 --decode-steps 500 --reclaim-prefill-mb 256
   ```
   **Pass/Fail Thresholds:** `0` KWin dropped frames (`> 16.6 ms`), `0` `amdgpu` resets/evictions, `0` swap growth, **`+60` NVFP4 VRAM slots** verified reclaimed within `1 ms` of prefill→decode transition, and sustained decode floor **`≥ 18–30 tok/s`** at 264k Wayland (`≥ 43–49 tok/s` Headless VRAM-hit).
