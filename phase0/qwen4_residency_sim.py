#!/usr/bin/env python3
"""Phase 0.8C: Qwen4-35B-A3B 10,240-Expert Residency & Decode Throughput Simulator."""
import argparse, math, numpy as np

VRAM_TOTAL_MIB = 7.984 * 1024       # Live marcryzen-llinus sysfs VRAM
DDR4_TOTAL_MIB = 15.55 * 1024       # Live usable DDR4
LAYERS, EXPERTS_PER_LAYER, TOP_K = 40, 256, 8
TOTAL_EXPERTS = LAYERS * EXPERTS_PER_LAYER  # 10,240

def kv_and_fixed_vram_mib(ctx_len: int, mtp_vram: bool) -> float:
    pinned_dense_shared_lm = 1320.0                 # Dense + 40 shared (68 MiB) + Q8 LM head (515 MiB)
    gdn_fp32_state = 120.0 if mtp_vram else 60.0    # 60 MiB FP32 state (+60 MiB MTP rollback buffer)
    qsa_indexer_fp8 = 10 * 128 * (ctx_len / 4) / (1024**2)
    qsa_nvfp4_kv = (8192.0 * (ctx_len / 1_048_576)) # Matches vLLM 8 GiB @ 1M NVFP4 KV
    mtp_head = 650.0 if mtp_vram else 0.0           # 1-layer MTP head in 4-bit
    return pinned_dense_shared_lm + gdn_fp32_state + qsa_indexer_fp8 + qsa_nvfp4_kv + mtp_head

def simulate_zipf_hits(zipf_s: float, vram_slots: int, ram_slots: int, batch_m: int, trials=5000):
    rng = np.random.default_rng(42)
    ranks = np.arange(1, EXPERTS_PER_LAYER + 1, dtype=np.float64)
    probs = (1.0 / (ranks ** zipf_s))
    probs /= probs.sum()

    # Uniform layer-budget approximation: hottest slots per layer live in VRAM, next tier in RAM
    v_per_l = min(EXPERTS_PER_LAYER, vram_slots // LAYERS)
    r_per_l = min(EXPERTS_PER_LAYER - v_per_l, ram_slots // LAYERS)

    v_hits, r_hits, d_misses = 0, 0, 0
    for _ in range(trials):
        # Union of unique experts activated across M tokens in one layer
        active = set()
        for _m in range(batch_m):
            chosen = rng.choice(EXPERTS_PER_LAYER, size=TOP_K, replace=False, p=probs)
            active.update(chosen.tolist())
        for e in active:
            if e < v_per_l:            v_hits += 1
            elif e < v_per_l + r_per_l: r_hits += 1
            else:                      d_misses += 1
    scale = LAYERS / trials
    return v_hits * scale, r_hits * scale, d_misses * scale

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-us", type=float, default=110.0, help="Measured Probe 0.8B AVX2 us/expert")
    ap.add_argument("--nvme-expert-ms", type=float, default=1.05, help="Measured Probe 0.8A 1.691 MiB NVMe p50 ms")
    ap.add_argument("--engram-ms", type=float, default=0.35, help="Measured Probe 0.8A Engram QD=16 p50 ms")
    ap.add_argument("--gd-gbps", type=float, default=210.0, help="Effective GDDR6 GB/s (Gate 0.7A = 208.3)")
    args = ap.parse_args()

    print(f"=== Phase 0.8C: Qwen4-35B-A3B Residency Sweep (marcryzen-llinus) ===")
    print(f"Inputs: CPU={args.cpu_us:.1f} us/exp | NVMe_exp={args.nvme_expert_ms:.2f} ms | Engram={args.engram_ms:.2f} ms | GDDR6={args.gd_gbps:.0f} GB/s\n")
    print(f"{'Profile':<34} | {'VRAM/RAM/Disk':<15} | {'V/R/D Hits/Step':<17} | {'Base ms':>7} | {'RAM ms':>6} | {'SSD ms':>6} | {'Est tok/s':>9}")
    print("-" * 112)

    configs = [
        ("Wayland 32k  4.5bpw M=1",   2250, 5600,  32768, 1.691, False, 1, 1.00),
        ("Wayland 32k  3.5bpw M=1",   2250, 5600,  32768, 1.320, False, 1, 1.00),
        ("Wayland 264k 4.5bpw M=1",   2250, 5600, 264192, 1.691, False, 1, 1.00),
        ("Headless 32k  4.5bpw M=1",   360, 10800, 32768, 1.691, False, 1, 1.00),
        ("Headless 264k 4.5bpw M=1",   360, 10800,264192, 1.691, False, 1, 1.00),
        ("Headless 264k 3.5bpw M=1",   360, 10800,264192, 1.320, False, 1, 1.00),
        ("Headless 32k  4.5bpw MTP4",  360, 10800, 32768, 1.691, True,  4, 1.00),
        ("Headless 264k 3.5bpw MTP4",  360, 10800,264192, 1.320, True,  4, 1.00),
    ]

    for name, os_vram, ram_pool, ctx, slot_mib, mtp, m_batch, zipf_s in configs:
        avail_vram = max(0.0, VRAM_TOTAL_MIB - os_vram - kv_and_fixed_vram_mib(ctx, mtp))
        v_slots = int(avail_vram // slot_mib)
        r_slots = min(TOTAL_EXPERTS - v_slots, int(ram_pool // slot_mib))
        d_slots = max(0, TOTAL_EXPERTS - v_slots - r_slots)

        vh, rh, dm = simulate_zipf_hits(zipf_s, v_slots, r_slots, m_batch)

        # GPU base traffic: dense/LM/shared (~1.25 GB) + VRAM experts + QSA top-2k (~1.5 ms) + MTP (1.2 ms)
        gpu_bytes_gb = (1.25 + (vh * slot_mib) / 1024.0) * (1.07374)
        base_ms = (gpu_bytes_gb / args.gd_gbps) * 1000.0 + (1.6 if ctx > 32768 else 0.7) + (1.2 if mtp else 0.0)
        # Engram exposed stall beyond ~0.30 ms Layer-0 overlap
        engram_stall_ms = max(0.0, args.engram_ms - 0.30)
        # Conservative RAM miss excess beyond GPU overlap (~40% overlaps VRAM hits per layer)
        ram_ms = (rh * (args.cpu_us / 1000.0)) * 0.60
        # DRAM-less NVMe misses (assume QD=2 overlap -> ~0.75x serial)
        ssd_ms = dm * args.nvme_expert_ms * 0.75 + engram_stall_ms
        total_ms = base_ms + ram_ms + ssd_ms
        eff_toks = (3.25 if mtp else 1.0)  # 1 base + ~2.25 avg MTP accepted
        tok_s = (eff_toks * 1000.0) / total_ms

        print(f"{name:<34} | {v_slots:4d}/{r_slots:4d}/{d_slots:4d} | "
              f"{vh:5.1f}/{rh:5.1f}/{dm:4.1f} | {base_ms:7.1f} | {ram_ms:6.1f} | {ssd_ms:6.1f} | {tok_s:9.1f}")

if __name__ == "__main__":
    main()
