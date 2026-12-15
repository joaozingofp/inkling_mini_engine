#!/usr/bin/env python3
"""
Standalone streaming profiler & precision-allocation evaluator for Qwen4-35B-A3B.

Capabilities:
  1. Streams raw_bf16 safetensors (numpy-only, low RSS) to compute per-expert:
     - Direct Q3_SYM_E4M3 vs NVFP4 reconstruction error & marginal delta_sse
     - Weight crest factor (max|w| / rms)
     - Optional RFID-MoE effective rank (--compute-erank; skipped by default)
     - Widened per-block MSE-optimal Q3 clipping ablation (alpha 0.60..1.00)
  2. Joins the 40-layer sensitivity CSV with traced routing stats (--routing-csv:
     layer,expert,count,w2) using --from-csv in <1s to compare:
     - Option A: per-layer mean-threshold on delta_sse * (w2 + eps)
     - Option B: global knapsack on delta_sse * (w2 + eps) (VRAM-only)
     - Option C: decoupled global count(e) VRAM + global delta_sse * (w2 + eps) RAM 4.5-bpw

Dependencies: Python 3.9+, numpy (no torch / safetensors / scipy required).
"""

import os

# Avoid BLAS thread oversubscription under ThreadPoolExecutor
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import math
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact OCP FP8 E4M3FN & Quantization LUTs (bit-exact positive scale snapping)
# ---------------------------------------------------------------------------

def _build_e4m3fn_pos_lut() -> Tuple[np.ndarray, np.ndarray]:
    vals: List[float] = []
    # Subnormals (e = 0, m = 0..7)
    for m in range(8):
        vals.append(m * (2.0 ** -9))
    # Normals (e = 1..15, m = 0..7; skip e=15, m=7 NaN)
    for e in range(1, 16):
        scale = 2.0 ** (e - 7)
        for m in range(8):
            if e == 15 and m == 7:
                continue
            vals.append(scale * (1.0 + m / 8.0))
    lut = np.array(vals, dtype=np.float32)  # 127 sorted values, max = 448.0
    mids = 0.5 * (lut[:-1] + lut[1:])
    return lut, mids


E4M3_LUT, E4M3_MIDS = _build_e4m3fn_pos_lut()
Q3_LEVELS = np.array([0.0, 0.25, 0.5625, 1.0], dtype=np.float32)
Q3_MIDS = np.array([0.125, 0.40625, 0.78125], dtype=np.float32)
FP4_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
FP4_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
CLIP_ALPHAS = (0.60, 0.64, 0.68, 0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)


def snap_e4m3(x: np.ndarray) -> np.ndarray:
    return E4M3_LUT[np.searchsorted(E4M3_MIDS, x)]


def q3_sym_e4m3_sse(w: np.ndarray, alpha: float = 1.0) -> float:
    """Return sum of squared errors ||W - Q3_SYM_E4M3(W)||_F^2 (block16)."""
    g_amax = float(np.max(np.abs(w)))
    if g_amax == 0.0:
        return 0.0
    t_scale = g_amax / 448.0
    blocks = w.reshape(-1, 16)
    abs_blocks = np.abs(blocks)
    blk_amax = np.max(abs_blocks, axis=1)
    s_e4m3 = snap_e4m3((alpha * blk_amax) / t_scale)
    eff_s = s_e4m3 * t_scale
    inv_s = np.where(eff_s > 0.0, 1.0 / eff_s, 0.0)[:, None]
    q_mag = Q3_LEVELS[np.searchsorted(Q3_MIDS, abs_blocks * inv_s)]
    diff = abs_blocks - q_mag * eff_s[:, None]
    return float(np.sum(diff.astype(np.float64) ** 2))


def q3_sym_e4m3_clipped_sse(
    w: np.ndarray, alphas: Tuple[float, ...] = CLIP_ALPHAS
) -> Tuple[float, np.ndarray]:
    """Offline per-block L2-optimal scale clipping inside exact Q3_SYM_E4M3 wire format."""
    counts = np.zeros(len(alphas), dtype=np.int64)
    g_amax = float(np.max(np.abs(w)))
    if g_amax == 0.0:
        return 0.0, counts
    t_scale = g_amax / 448.0
    blocks = w.reshape(-1, 16)
    abs_blocks = np.abs(blocks)
    blk_amax = np.max(abs_blocks, axis=1)
    best_blk_sse = np.full(blocks.shape[0], np.inf, dtype=np.float64)
    best_idx = np.zeros(blocks.shape[0], dtype=np.int32)
    for idx, alpha in enumerate(alphas):
        s_e4m3 = snap_e4m3((alpha * blk_amax) / t_scale)
        eff_s = s_e4m3 * t_scale
        inv_s = np.where(eff_s > 0.0, 1.0 / eff_s, 0.0)[:, None]
        q_mag = Q3_LEVELS[np.searchsorted(Q3_MIDS, abs_blocks * inv_s)]
        diff = abs_blocks - q_mag * eff_s[:, None]
        blk_sse = np.sum(diff.astype(np.float64) ** 2, axis=1)
        better = blk_sse < best_blk_sse
        best_blk_sse[better] = blk_sse[better]
        best_idx[better] = idx
    counts = np.bincount(best_idx, minlength=len(alphas)).astype(np.int64)
    return float(np.sum(best_blk_sse)), counts


def nvfp4_sse(w: np.ndarray) -> float:
    """Return sum of squared errors ||W - NVFP4(W)||_F^2 (E2M1 + E4M3FN block16)."""
    g_amax = float(np.max(np.abs(w)))
    if g_amax == 0.0:
        return 0.0
    t_scale = g_amax / (448.0 * 6.0)
    blocks = w.reshape(-1, 16)
    abs_blocks = np.abs(blocks)
    blk_amax = np.max(abs_blocks, axis=1)
    s_e4m3 = snap_e4m3(blk_amax / (6.0 * t_scale))
    eff_s = s_e4m3 * t_scale
    inv_s = np.where(eff_s > 0.0, 1.0 / eff_s, 0.0)[:, None]
    q_mag = FP4_LEVELS[np.searchsorted(FP4_MIDS, abs_blocks * inv_s)]
    diff = abs_blocks - q_mag * eff_s[:, None]
    return float(np.sum(diff.astype(np.float64) ** 2))


def effective_rank(w: np.ndarray) -> float:
    """Roy & Vetterli (2007) / RFID-MoE effective rank via min(m,n)^2 Gram matrix."""
    m, n = w.shape
    gram = (w @ w.T) if m <= n else (w.T @ w)
    eigvals = np.linalg.eigvalsh(gram.astype(np.float64))
    sigma = np.sqrt(np.maximum(eigvals, 0.0))
    s_sum = float(np.sum(sigma))
    if s_sum <= 0.0:
        return 0.0
    p = sigma / s_sum
    p = p[p > 0.0]
    return float(np.exp(-float(np.sum(p * np.log(p)))))


# ---------------------------------------------------------------------------
# Minimal Zero-Dependency Streaming SafeTensors Reader
# ---------------------------------------------------------------------------

class StreamingSafeTensors:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        with open(idx_path, "r", encoding="utf-8") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._header_cache: Dict[str, Tuple[int, Dict[str, dict]]] = {}

    def _get_header(self, shard_name: str) -> Tuple[int, Dict[str, dict]]:
        if shard_name not in self._header_cache:
            path = self.model_dir / shard_name
            with open(path, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            self._header_cache[shard_name] = (8 + hdr_len, hdr)
        return self._header_cache[shard_name]

    def tensor_info(self, key: str) -> Tuple[Path, int, List[int], str]:
        shard = self.weight_map[key]
        data_base, hdr = self._get_header(shard)
        meta = hdr[key]
        start, _ = meta["data_offsets"]
        return self.model_dir / shard, data_base + start, meta["shape"], meta["dtype"]

    def read_expert_slice_fp32(self, key: str, e0: int, e1: int) -> np.ndarray:
        path, offset, shape, dtype = self.tensor_info(key)
        if dtype != "BF16":
            raise ValueError(f"Expected BF16 for {key}, got {dtype}")
        per_expert_elems = int(np.prod(shape[1:]))
        n_exp = e1 - e0
        byte_start = offset + e0 * per_expert_elems * 2
        byte_len = n_exp * per_expert_elems * 2
        with open(path, "rb") as f:
            f.seek(byte_start)
            raw = f.read(byte_len)
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape((n_exp,) + tuple(shape[1:]))
        return (u16.astype(np.uint32) << 16).view(np.float32)


def vm_hwm_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - np.mean(x)
    dy = y - np.mean(y)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / denom) if denom > 0.0 else 0.0


def _avg_ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    return ranks


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_r(_avg_ranks(x), _avg_ranks(y))


# ---------------------------------------------------------------------------
# Per-Expert Scoring Worker
# ---------------------------------------------------------------------------

def score_one_expert(
    layer: int,
    expert: int,
    gu: np.ndarray,
    dn: np.ndarray,
    do_clip: bool,
    skip_erank: bool,
) -> Tuple[dict, Optional[np.ndarray]]:
    half = gu.shape[0] // 2
    w_gate = gu[:half, :]
    w_up = gu[half:, :]
    w_down = dn

    min_dim = float(min(w_gate.shape))
    if skip_erank:
        er_g = er_u = er_d = er_mean = 0.0
    else:
        er_g = effective_rank(w_gate)
        er_u = effective_rank(w_up)
        er_d = effective_rank(w_down)
        er_mean = (er_g + er_u + er_d) / 3.0

    norm2 = (
        float(np.sum(w_gate.astype(np.float64) ** 2))
        + float(np.sum(w_up.astype(np.float64) ** 2))
        + float(np.sum(w_down.astype(np.float64) ** 2))
    )
    total_elems = w_gate.size + w_up.size + w_down.size
    rms = math.sqrt(norm2 / total_elems) if norm2 > 0.0 else 0.0
    max_abs = max(
        float(np.max(np.abs(w_gate))),
        float(np.max(np.abs(w_up))),
        float(np.max(np.abs(w_down))),
    )
    crest = (max_abs / rms) if rms > 0.0 else 0.0

    q3_sse = q3_sym_e4m3_sse(w_gate) + q3_sym_e4m3_sse(w_up) + q3_sym_e4m3_sse(w_down)
    fp4_sse = nvfp4_sse(w_gate) + nvfp4_sse(w_up) + nvfp4_sse(w_down)

    q3_rel_rmse = math.sqrt(q3_sse / norm2) if norm2 > 0.0 else 0.0
    fp4_rel_rmse = math.sqrt(fp4_sse / norm2) if norm2 > 0.0 else 0.0
    delta_sse = max(0.0, q3_sse - fp4_sse)
    delta_rel_mse = delta_sse / norm2 if norm2 > 0.0 else 0.0

    q3_clip_rel_rmse = -1.0
    alpha_hist: Optional[np.ndarray] = None
    if do_clip:
        cg, hg = q3_sym_e4m3_clipped_sse(w_gate)
        cu, hu = q3_sym_e4m3_clipped_sse(w_up)
        cd, hd = q3_sym_e4m3_clipped_sse(w_down)
        q3_clip_rel_rmse = math.sqrt((cg + cu + cd) / norm2) if norm2 > 0.0 else 0.0
        alpha_hist = hg + hu + hd

    row = {
        "layer": layer,
        "expert": expert,
        "is_boundary": 1 if layer in (0, 1, 38, 39) else 0,
        "erank_gate": er_g,
        "erank_up": er_u,
        "erank_down": er_d,
        "erank_mean": er_mean,
        "erank_norm": (er_mean / min_dim) if not skip_erank else 0.0,
        "norm2": norm2,
        "crest_factor": crest,
        "q3_rel_rmse": q3_rel_rmse,
        "nvfp4_rel_rmse": fp4_rel_rmse,
        "delta_sse": delta_sse,
        "delta_rel_mse": delta_rel_mse,
        "q3_clip_rel_rmse": q3_clip_rel_rmse,
    }
    return row, alpha_hist


def load_rows_from_csv(path: Path) -> List[dict]:
    int_cols = {"layer", "expert", "is_boundary"}
    rows: List[dict] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {}
            for k, v in raw.items():
                row[k] = int(v) if k in int_cols else float(v)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Routing-Weighted Precision & Placement Policy Evaluation
# ---------------------------------------------------------------------------

def load_routing_stats_from_q4rtr(q4rtr_path: Path) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """Aggregate per-(layer, expert) (count, sum(w^2)) directly from a .q4rtr v1 trace."""
    raw = q4rtr_path.read_bytes()
    if len(raw) < 128 or raw[:8] != b"Q4RT0001":
        raise ValueError(f"Invalid .q4rtr v1 file: {q4rtr_path}")
    (
        _magic, _ver, _flags, _sha,
        num_tokens, num_layers, _top_k, _n_exp,
        rec_bytes, _meta_bytes, rec_off, _meta_off, _engram_rows, _crc, _pad,
    ) = struct.unpack("<8sII32sIIIIIIQQQI28s", raw[:128])
    n_recs = num_tokens * num_layers
    rec_dt = np.dtype([
        ("eids", np.uint8, (8,)),
        ("w_f16", np.float16, (8,)),
        ("layer_id", np.uint8),
        ("layer_type", np.uint8),
        ("flags", np.uint16),
        ("entropy", np.float32),
    ])
    assert rec_dt.itemsize == rec_bytes == 32
    arr = np.frombuffer(raw, dtype=rec_dt, count=n_recs, offset=rec_off)
    counts = np.zeros((num_layers, 256), dtype=np.float64)
    w2_sum = np.zeros((num_layers, 256), dtype=np.float64)
    layers = np.broadcast_to(arr["layer_id"][:, None], (n_recs, 8)).ravel()
    eids = arr["eids"].ravel()
    w2 = arr["w_f16"].astype(np.float64).ravel() ** 2
    np.add.at(counts, (layers, eids), 1.0)
    np.add.at(w2_sum, (layers, eids), w2)
    rstats: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for L in range(num_layers):
        for e in range(256):
            if counts[L, e] > 0.0 or w2_sum[L, e] > 0.0:
                rstats[(L, e)] = (float(counts[L, e]), float(w2_sum[L, e]))
    return rstats


def evaluate_routing_policies(
    rows: List[dict],
    routing_csv: Optional[Path],
    vram_budget: int,
    ram_4p5_budget: int,
    laplace_eps_frac: float,
    q4rtr_path: Optional[Path] = None,
    ood_guard_thr: float = 80.0,
) -> dict:
    """
    Join per-expert delta_sse with traced routing stats (layer,expert,count,w2)
    on L02..L39 (L00-L01 remain VRAM-pinned 4.5-bpw for the L1 Engram window)
    and compare Option A (per-layer mean threshold), Option B (global knapsack
    VRAM-only), and Option C (decoupled count VRAM + distortion RAM 4.5-bpw).
    """
    rstats: Dict[Tuple[int, int], Tuple[float, float]] = {}
    if q4rtr_path is not None:
        rstats = load_routing_stats_from_q4rtr(q4rtr_path)
        routing_source = str(q4rtr_path)
    elif routing_csv is not None:
        with open(routing_csv, "r", newline="", encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                L = int(rec["layer"])
                e = int(rec["expert"])
                cnt = float(rec["count"])
                w2 = float(rec["w2"])
                rstats[(L, e)] = (cnt, w2)
        routing_source = str(routing_csv)
    else:
        raise ValueError("evaluate_routing_policies requires either q4rtr_path or routing_csv")

    elig = [r for r in rows if r["layer"] >= 2]
    active_w2 = [rstats.get((r["layer"], r["expert"]), (0.0, 0.0))[1] for r in elig]
    nonzero_w2 = [x for x in active_w2 if x > 0.0]
    mean_active_w2 = float(np.mean(nonzero_w2)) if nonzero_w2 else 1.0
    eps = laplace_eps_frac * mean_active_w2

    enriched = []
    for r in elig:
        cnt, w2 = rstats.get((r["layer"], r["expert"]), (0.0, 0.0))
        ds = r["delta_sse"]
        enriched.append({
            "layer": r["layer"],
            "expert": r["expert"],
            "delta_sse": ds,
            "count": cnt,
            "w2": w2,
            "dist_raw": ds * w2,
            "score": ds * (w2 + eps),
        })

    tot_cnt = sum(x["count"] for x in enriched) or 1.0
    tot_dist = sum(x["dist_raw"] for x in enriched) or 1.0

    def summarize(name: str, vram_set: set, ram45_set: set) -> dict:
        prot = vram_set | ram45_set
        vram_hits = sum(x["count"] for x in enriched if (x["layer"], x["expert"]) in vram_set)
        dist_saved = sum(x["dist_raw"] for x in enriched if (x["layer"], x["expert"]) in prot)
        unprot_ds = [x["delta_sse"] for x in enriched if (x["layer"], x["expert"]) not in prot]
        max_unprot = max(unprot_ds) if unprot_ds else 0.0
        p99_unprot = float(np.percentile(unprot_ds, 99)) if unprot_ds else 0.0
        return {
            "policy": name,
            "vram_slots": len(vram_set),
            "ram_4p5_slots": len(ram45_set),
            "total_4p5_slots": len(prot),
            "vram_hit_rate_pct": round(100.0 * vram_hits / tot_cnt, 2),
            "weighted_dist_removed_pct": round(100.0 * dist_saved / tot_dist, 2),
            "unprotected_p99_delta_sse": round(p99_unprot, 3),
            "unprotected_max_delta_sse": round(max_unprot, 3),
        }

    # Option A: per-layer mean threshold on score(e) = delta_sse * (w2 + eps)
    opt_a_set = set()
    by_layer: Dict[int, List[dict]] = {}
    for x in enriched:
        by_layer.setdefault(x["layer"], []).append(x)
    for L, items in by_layer.items():
        thr = float(np.mean([x["score"] for x in items]))
        for x in items:
            if x["score"] > thr:
                opt_a_set.add((L, x["expert"]))

    # Option B: global knapsack on score(e) into VRAM budget (zero extra RAM)
    by_score = sorted(enriched, key=lambda x: x["score"], reverse=True)
    opt_b_vram = {(x["layer"], x["expert"]) for x in by_score[:vram_budget]}

    # Option C: decoupled — count(e) fills VRAM, score(e) fills RAM 4.5-bpw from remainder
    by_count = sorted(enriched, key=lambda x: (x["count"], x["score"]), reverse=True)
    opt_c_vram = {(x["layer"], x["expert"]) for x in by_count[:vram_budget]}
    rem_by_score = [x for x in by_score if (x["layer"], x["expert"]) not in opt_c_vram]
    opt_c_ram45 = {(x["layer"], x["expert"]) for x in rem_by_score[:ram_4p5_budget]}

    results = [
        summarize("Option A (per-layer mean thr)", opt_a_set, set()),
        summarize("Option B (global score VRAM)", opt_b_vram, set()),
        summarize("Option C (count VRAM + score RAM4.5)", opt_c_vram, opt_c_ram45),
    ]

    print(f"\n=== ROUTING-WEIGHTED POLICY COMPARISON (L02-L39, eps={eps:.4g}) ===")
    print(f"  {'Policy':38s} | {'VRAM':>5s} | {'RAM4.5':>6s} | {'VRAM Hit%':>9s} | {'DistRm%':>7s} | {'Unprot p99/max':>15s}")
    for r in results:
        print(
            f"  {r['policy']:38s} | {r['vram_slots']:5d} | {r['ram_4p5_slots']:6d} | "
            f"{r['vram_hit_rate_pct']:8.2f}% | {r['weighted_dist_removed_pct']:6.2f}% | "
            f"{r['unprotected_p99_delta_sse']:6.2f} / {r['unprotected_max_delta_sse']:6.2f}"
        )

    # Option C-HQ3 full priority permutations across all 9,728 L02..L39 experts:
    # - vram_l2_l39_priority: descending by (count, score, delta_sse)
    # - ram_4p5_priority: tier 2 = exit boundary L38-L39 (strictly first 512 entries for HQ-3),
    #                     tier 1 = OOD guard (delta_sse > ood_guard_thr),
    #                     tier 0 = remaining L02-L37; descending by (score, delta_sse) within each tier.
    by_ram45_hq3 = sorted(
        enriched,
        key=lambda x: (
            2 if x["layer"] >= 38 else (1 if x["delta_sse"] > ood_guard_thr else 0),
            x["score"],
            x["delta_sse"],
        ),
        reverse=True,
    )
    vram_l2_l39_priority = [[x["layer"], x["expert"]] for x in by_count]
    ram_4p5_priority = [[x["layer"], x["expert"]] for x in by_ram45_hq3]

    return {
        "routing_source": routing_source,
        "laplace_eps": round(eps, 6),
        "ood_guard_thr": float(ood_guard_thr),
        "vram_budget_l2_l39": vram_budget,
        "ram_4p5_budget": ram_4p5_budget,
        "summary": results,
        "option_c_vram": sorted([list(k) for k in opt_c_vram]),
        "option_c_ram_4p5": sorted([list(k) for k in opt_c_ram45]),
        "vram_l2_l39_priority": vram_l2_l39_priority,
        "ram_4p5_priority": ram_4p5_priority,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B raw_bf16 expert sensitivity & allocation audit")
    ap.add_argument("--model-dir", type=Path, default=Path("/home/marcos/Downloads/qwen4_store/raw_bf16"))
    ap.add_argument("--from-csv", type=Path, default=None,
                    help="Skip raw_bf16 scan and load existing expert_sensitivity CSV directly")
    ap.add_argument("--out-csv", type=Path, default=Path("/home/marcos/Downloads/qwen4_store/expert_sensitivity_40l.csv"))
    ap.add_argument("--out-ranking-json", type=Path, default=Path("/home/marcos/Downloads/qwen4_store/ram_4p5_retention_ranking.json"))
    ap.add_argument("--layers", type=str, default="0-39", help="Layer range/list, e.g. '0-39' or '0,1,2,15,28,38,39'")
    ap.add_argument("--chunk-size", type=int, default=8, help="Experts read per disk chunk (8 -> ~64 MiB FP32)")
    ap.add_argument("--workers", type=int, default=4, help="Worker threads (4 recommended on 5600X)")
    ap.add_argument("--skip-erank", dest="skip_erank", action="store_true", default=True,
                    help="Skip 512x512 Gram eigvalsh effective rank (default: True; ~10x faster)")
    ap.add_argument("--compute-erank", dest="skip_erank", action="store_false",
                    help="Compute RFID-MoE effective rank (slow: ~50s/layer)")
    ap.add_argument("--clip-sample-layers", type=str, default="0,1,2,15,28,38,39",
                    help="Layers on which to benchmark widened per-block MSE-optimal Q3 clipping")
    ap.add_argument("--clip-experts-per-layer", type=int, default=32,
                    help="Experts per clip-sample layer (default 32)")
    ap.add_argument("--top-ram-4p5", type=int, default=2000,
                    help="Number of top L02..L39 experts by delta_sse to flag for 4.5-bpw RAM retention")
    ap.add_argument("--routing-csv", type=Path, default=None,
                    help="Optional traced routing CSV (columns: layer,expert,count,w2) to evaluate Options A/B/C")
    ap.add_argument("--q4rtr", type=Path, default=None,
                    help="Optional binary .q4rtr v1 routing trace (preferred over --routing-csv)")
    ap.add_argument("--vram-budget", type=int, default=1696,
                    help="Hot VRAM slots for L02..L39 (after pinning 512 L00-L01 Engram slots)")
    ap.add_argument("--laplace-eps-frac", type=float, default=0.05,
                    help="Laplace floor eps as fraction of mean active w2 (protects OOD outliers)")
    ap.add_argument("--ood-guard-thr", type=float, default=80.0,
                    help="delta_sse threshold above which L02-L37 experts get OOD-guard RAM 4.5-bpw priority")
    ap.add_argument("--out-manifest-json", type=Path, default=None,
                    help="Optional output path for profile-universal Option C-HQ3 ERT manifest JSON")
    args = ap.parse_args()

    t0 = time.perf_counter()
    alpha_hist_total = np.zeros(len(CLIP_ALPHAS), dtype=np.int64)

    if args.from_csv is not None:
        rows = load_rows_from_csv(args.from_csv)
        has_erank = any(r["erank_mean"] > 0.0 for r in rows)
        print(f"Loaded {len(rows)} expert rows from {args.from_csv} (has_erank={has_erank})")
    else:
        layers: List[int] = []
        for tok in args.layers.split(","):
            tok = tok.strip()
            if "-" in tok:
                a, b = tok.split("-", 1)
                layers.extend(range(int(a), int(b) + 1))
            elif tok:
                layers.append(int(tok))

        clip_layers = {int(x) for x in args.clip_sample_layers.split(",") if x.strip()}
        reader = StreamingSafeTensors(args.model_dir)
        prefix = "model.language_model.layers"
        if f"{prefix}.0.mlp.experts.gate_up_proj" not in reader.weight_map:
            prefix = "model.layers"

        rows = []
        has_erank = not args.skip_erank

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for L in layers:
                gu_key = f"{prefix}.{L}.mlp.experts.gate_up_proj"
                dn_key = f"{prefix}.{L}.mlp.experts.down_proj"
                _, _, gu_shape, _ = reader.tensor_info(gu_key)
                n_experts = gu_shape[0]
                tl = time.perf_counter()

                for e0 in range(0, n_experts, args.chunk_size):
                    e1 = min(n_experts, e0 + args.chunk_size)
                    gu_chunk = reader.read_expert_slice_fp32(gu_key, e0, e1)
                    dn_chunk = reader.read_expert_slice_fp32(dn_key, e0, e1)

                    futs = []
                    for i in range(e1 - e0):
                        eid = e0 + i
                        do_clip = (L in clip_layers) and (eid < args.clip_experts_per_layer)
                        futs.append(
                            pool.submit(
                                score_one_expert, L, eid, gu_chunk[i], dn_chunk[i], do_clip, args.skip_erank
                            )
                        )
                    for fut in futs:
                        row, ahist = fut.result()
                        rows.append(row)
                        if ahist is not None:
                            alpha_hist_total += ahist

                l_rows = rows[-n_experts:]
                l_ds = np.array([r["delta_sse"] for r in l_rows])
                l_q3 = np.mean([r["q3_rel_rmse"] for r in l_rows])
                l_fp4 = np.mean([r["nvfp4_rel_rmse"] for r in l_rows])
                kind = "QSA" if (L % 4 == 3) else "GDN"
                n75 = int(np.sum(l_ds > 75.0))
                print(
                    f"L{L:02d} [{kind}] ({time.perf_counter() - tl:4.1f}s | VmHWM={vm_hwm_mib():5.1f} MiB): "
                    f"q3={l_q3:.4f} fp4={l_fp4:.4f} delta_sse={np.mean(l_ds):6.2f} "
                    f"(p95={np.percentile(l_ds, 95):6.2f}, max={np.max(l_ds):6.2f}, >75:{n75:3d})",
                    flush=True,
                )

        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    # Per-layer delta_sse outlier profile across all profiled layers
    by_layer: Dict[int, List[dict]] = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r)

    print("\n=== PER-LAYER DELTA_SSE & OUTLIER HISTOGRAM ===")
    print(f"  {'Layer':9s} | {'Mean':>7s} | {'p95':>7s} | {'Max':>7s} | {'>70':>4s} | {'>75':>4s} | {'>85':>4s} | {'Crest':>6s}")
    for L in sorted(by_layer.keys()):
        l_rows = by_layer[L]
        ds = np.array([r["delta_sse"] for r in l_rows])
        cr = np.mean([r["crest_factor"] for r in l_rows])
        tag = "QSA" if (L % 4 == 3) else "GDN"
        print(
            f"  L{L:02d} ({tag}) | {np.mean(ds):7.2f} | {np.percentile(ds, 95):7.2f} | {np.max(ds):7.2f} | "
            f"{int(np.sum(ds > 70.0)):4d} | {int(np.sum(ds > 75.0)):4d} | {int(np.sum(ds > 85.0)):4d} | {cr:6.2f}"
        )

    # Band summary
    print("\n=== SUMMARY: BOUNDARY vs INTERIOR SENSITIVITY ===")
    groups = [
        ("L00-L01 (Engram boundary)", [r for r in rows if r["layer"] in (0, 1)]),
        ("L02-L37 (Interior)",        [r for r in rows if 2 <= r["layer"] <= 37]),
        ("L38-L39 (Exit boundary)",   [r for r in rows if r["layer"] in (38, 39)]),
        ("GDN layers (L%4 != 3)",     [r for r in rows if r["layer"] % 4 != 3]),
        ("QSA layers (L%4 == 3)",     [r for r in rows if r["layer"] % 4 == 3]),
    ]
    for name, grp in groups:
        if not grp:
            continue
        q3 = np.array([r["q3_rel_rmse"] for r in grp])
        ds = np.array([r["delta_sse"] for r in grp])
        cr = np.array([r["crest_factor"] for r in grp])
        print(
            f"  {name:26s} (n={len(grp):5d}): "
            f"q3_rmse={np.mean(q3):.4f} (p95={np.percentile(q3, 95):.4f}) | "
            f"delta_sse={np.mean(ds):6.2f} (p95={np.percentile(ds, 95):6.2f}, >75={int(np.sum(ds > 75.0)):4d}) | "
            f"crest={np.mean(cr):5.2f}"
        )

    # Correlations
    arr_layer = np.array([r["layer"] for r in rows], dtype=np.float64)
    arr_q3 = np.array([r["q3_rel_rmse"] for r in rows], dtype=np.float64)
    arr_fp4 = np.array([r["nvfp4_rel_rmse"] for r in rows], dtype=np.float64)
    arr_dsse = np.array([r["delta_sse"] for r in rows], dtype=np.float64)
    arr_crest = np.array([r["crest_factor"] for r in rows], dtype=np.float64)

    print("\n=== CORRELATIONS (All Profiled Experts) ===")
    print(f"  Spearman(crest, q3_rel_rmse)   = {spearman_r(arr_crest, arr_q3):+.4f}")
    print(f"  Spearman(crest, delta_sse)     = {spearman_r(arr_crest, arr_dsse):+.4f}")
    print(f"  Spearman(layer, delta_sse)     = {spearman_r(arr_layer, arr_dsse):+.4f}")
    print(f"  Spearman(q3_rmse, nvfp4_rmse)  = {spearman_r(arr_q3, arr_fp4):+.4f}")
    if has_erank:
        arr_er = np.array([r["erank_mean"] for r in rows], dtype=np.float64)
        print(f"  Spearman(erank, q3_rel_rmse)   = {spearman_r(arr_er, arr_q3):+.4f}")
        print(f"  Spearman(erank, delta_sse)     = {spearman_r(arr_er, arr_dsse):+.4f}")

    # Top-15 interior vs Bottom-10 L38-L39
    interior = [r for r in rows if 2 <= r["layer"] <= 37]
    exit_bnd = [r for r in rows if r["layer"] in (38, 39)]
    if interior and exit_bnd:
        top_int = sorted(interior, key=lambda r: r["delta_sse"], reverse=True)[:15]
        bot_ext = sorted(exit_bnd, key=lambda r: r["delta_sse"])[:10]
        print("\n=== TOP-15 MOST SENSITIVE INTERIOR (L02-L37) vs BOTTOM-10 L38-L39 ===")
        print("  Top-15 Interior (currently 3.5-bpw in RAM):")
        for r in top_int:
            print(f"    L{r['layer']:02d}.E{r['expert']:03d}: delta_sse={r['delta_sse']:8.3f} q3={r['q3_rel_rmse']:.4f} crest={r['crest_factor']:5.2f}")
        print("  Bottom-10 Exit Boundary L38-L39 (currently hard-pinned 4.5-bpw in VRAM):")
        for r in bot_ext:
            print(f"    L{r['layer']:02d}.E{r['expert']:03d}: delta_sse={r['delta_sse']:8.3f} q3={r['q3_rel_rmse']:.4f} crest={r['crest_factor']:5.2f}")

    # Widened clipping ablation report
    clipped = [r for r in rows if r["q3_clip_rel_rmse"] >= 0.0]
    if clipped:
        raw_rmse = np.array([r["q3_rel_rmse"] for r in clipped])
        clp_rmse = np.array([r["q3_clip_rel_rmse"] for r in clipped])
        fp4_rmse = np.array([r["nvfp4_rel_rmse"] for r in clipped])
        mse_drop_pct = 100.0 * (1.0 - np.mean(clp_rmse ** 2) / np.mean(raw_rmse ** 2))
        print(f"\n=== ZERO-ABI Q3_SYM_E4M3 PER-BLOCK MSE CLIPPING ABLATION (n={len(clipped)}, alphas={CLIP_ALPHAS[0]:.2f}..{CLIP_ALPHAS[-1]:.2f}) ===")
        print(f"  Naive amax Q3 RMSE   : {np.mean(raw_rmse):.5f}")
        print(f"  MSE-clipped Q3 RMSE  : {np.mean(clp_rmse):.5f}  (MSE reduction: -{mse_drop_pct:.2f}%)")
        print(f"  NVFP4 (4.5-bpw) RMSE : {np.mean(fp4_rmse):.5f}")
        tot_blks = int(np.sum(alpha_hist_total))
        if tot_blks > 0:
            dist_str = " ".join(
                f"{a:.2f}:{100.0 * c / tot_blks:4.1f}%"
                for a, c in zip(CLIP_ALPHAS, alpha_hist_total)
            )
            print(f"  Optimal alpha share  : {dist_str}")

    # Pure delta_sse ranking for L02..L39 (L00-L01 stay VRAM-pinned for Engram)
    eligible = [r for r in rows if r["layer"] >= 2]
    eligible.sort(key=lambda r: r["delta_sse"], reverse=True)

    routing_eval = None
    if args.q4rtr is not None or args.routing_csv is not None:
        routing_eval = evaluate_routing_policies(
            rows,
            args.routing_csv,
            vram_budget=args.vram_budget,
            ram_4p5_budget=args.top_ram_4p5,
            laplace_eps_frac=args.laplace_eps_frac,
            q4rtr_path=args.q4rtr,
            ood_guard_thr=args.ood_guard_thr,
        )

    if args.out_manifest_json is not None:
        if routing_eval is None:
            raise ValueError("--out-manifest-json requires --q4rtr or --routing-csv")
        manifest_payload = {
            "schema": "option_c_hq3_v1",
            "source_sensitivity": str(args.from_csv or args.model_dir),
            "source_routing": routing_eval["routing_source"],
            "laplace_eps": routing_eval["laplace_eps"],
            "ood_guard_thr": routing_eval["ood_guard_thr"],
            "vram_budget_l2_l39": routing_eval["vram_budget_l2_l39"],
            "ram_4p5_budget": routing_eval["ram_4p5_budget"],
            "vram_l2_l39_priority": routing_eval["vram_l2_l39_priority"],
            "ram_4p5_priority": routing_eval["ram_4p5_priority"],
        }
        args.out_manifest_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_manifest_json, "w", encoding="utf-8") as f:
            json.dump(manifest_payload, f)
        print(f"Wrote Option C-HQ3 ERT manifest -> {args.out_manifest_json}")

    ranking_payload = {
        "source": str(args.from_csv or args.model_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mib": round(vm_hwm_mib(), 2),
        "scoring_formula": "delta_sse (descending; erank removed after negative Q3 correlation)",
        "top_ram_4p5_count": min(args.top_ram_4p5, len(eligible)),
        "top_ram_4p5": [
            {
                "layer": r["layer"],
                "expert": r["expert"],
                "delta_sse": round(r["delta_sse"], 4),
                "q3_rel_rmse": round(r["q3_rel_rmse"], 5),
                "crest_factor": round(r["crest_factor"], 2),
            }
            for r in eligible[: args.top_ram_4p5]
        ],
    }
    if routing_eval is not None:
        ranking_payload["routing_policy_eval"] = routing_eval

    args.out_ranking_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_ranking_json, "w", encoding="utf-8") as f:
        json.dump(ranking_payload, f, indent=2)

    print(
        f"\nDone in {time.perf_counter() - t0:.1f}s | Peak VmHWM={vm_hwm_mib():.1f} MiB\n"
        f"  CSV     : {args.from_csv or args.out_csv}\n"
        f"  Ranking : {args.out_ranking_json}"
    )


if __name__ == "__main__":
    main()
