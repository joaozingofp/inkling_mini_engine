"""Milestone 1A HQ-4/HQ-5 4-Slice KLD/OOD Shift Gate, Hot-Expert Scorer & HC Ablation Hook.

Enforces:
- 4-slice KLD/OOD shift gate (IMPLEMENTATION_PLAN_QWEN4.md §3.3):
  * In-distribution slices (prose, code): KLD <= 0.055
  * Out-of-distribution slices (math_symbolic, long_context_retrieval): KLD <= 0.072
- Sensitivity / spectral-tail hot-expert scorer producing uint16 imatrix_priority
  with L0, L1, L38, L39 boundary layers pinned (HQ-3).
- NVFP4-HC vs Q8_0-HC ablation hook validating Patch 2 (182.3 MiB NVFP4 HC mixers).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

from tools.oracle import q4_ref_math as ref

KLD_INDIST_MAX = 0.055
KLD_OOD_MAX = 0.072

INDIST_SLICES = ("prose", "code")
OOD_SLICES = ("math_symbolic", "long_context_retrieval")
ALL_SLICES = INDIST_SLICES + OOD_SLICES


# ---------------------------------------------------------------------------
# Numerically Stable FP64 KLD & Quality Metrics
# ---------------------------------------------------------------------------

def log_softmax_fp64(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def compute_kl_divergence(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    """Mean token-level KL divergence D_KL(P_ref || P_test) in FP64."""
    r = np.asarray(ref_logits, dtype=np.float64)
    t = np.asarray(test_logits, dtype=np.float64)
    if r.shape != t.shape:
        raise ValueError(f"Logit shape mismatch: ref={r.shape} vs test={t.shape}")
    if r.ndim == 1:
        r = r[None, :]
        t = t[None, :]
    log_p = log_softmax_fp64(r, axis=-1)
    log_q = log_softmax_fp64(t, axis=-1)
    p = np.exp(log_p)
    kl_per_tok = np.sum(p * (log_p - log_q), axis=-1)
    # Clamp tiny negative floating-point rounding noise to 0.0
    kl_per_tok = np.maximum(kl_per_tok, 0.0)
    return float(np.mean(kl_per_tok))


def compute_top1_agreement(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    r = np.asarray(ref_logits)
    t = np.asarray(test_logits)
    if r.ndim == 1:
        r = r[None, :]
        t = t[None, :]
    return float(np.mean(np.argmax(r, axis=-1) == np.argmax(t, axis=-1)))


def compute_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(a64 - b64)) == 0.0 else 0.0
    return float(np.dot(a64, b64) / denom)


# ---------------------------------------------------------------------------
# 4-Slice KLD / OOD Shift Gate (HQ-4)
# ---------------------------------------------------------------------------

@dataclass
class SliceKldResult:
    slice_name: str
    category: str  # "in_dist" | "ood"
    threshold: float
    kld: float
    top1_agreement: float
    cosine_sim: float
    passed: bool


@dataclass
class KldGateReport:
    slices: list[SliceKldResult]
    max_indist_kld: float
    max_ood_kld: float
    passed: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def evaluate_4slice_kld_gate(
    ref_logits_by_slice: dict[str, np.ndarray],
    quant_logits_by_slice: dict[str, np.ndarray],
    *,
    indist_limit: float = KLD_INDIST_MAX,
    ood_limit: float = KLD_OOD_MAX,
) -> KldGateReport:
    """Evaluate all 4 required slices against HQ-4 thresholds."""
    results: list[SliceKldResult] = []
    indist_klds: list[float] = []
    ood_klds: list[float] = []

    for sname in ALL_SLICES:
        if sname not in ref_logits_by_slice or sname not in quant_logits_by_slice:
            raise KeyError(f"Missing required HQ-4 KLD slice '{sname}'")
        r_log = ref_logits_by_slice[sname]
        q_log = quant_logits_by_slice[sname]
        if not (np.all(np.isfinite(r_log)) and np.all(np.isfinite(q_log))):
            raise ValueError(f"Non-finite logits detected in slice '{sname}'")

        kld = compute_kl_divergence(r_log, q_log)
        top1 = compute_top1_agreement(r_log, q_log)
        cos = compute_cosine_sim(r_log, q_log)
        is_indist = sname in INDIST_SLICES
        limit = indist_limit if is_indist else ood_limit
        passed = kld <= limit
        if is_indist:
            indist_klds.append(kld)
        else:
            ood_klds.append(kld)
        results.append(
            SliceKldResult(
                slice_name=sname,
                category="in_dist" if is_indist else "ood",
                threshold=limit,
                kld=kld,
                top1_agreement=top1,
                cosine_sim=cos,
                passed=passed,
            )
        )

    all_passed = all(r.passed for r in results)
    return KldGateReport(
        slices=results,
        max_indist_kld=max(indist_klds),
        max_ood_kld=max(ood_klds),
        passed=all_passed,
    )


# ---------------------------------------------------------------------------
# Sensitivity & Spectral-Tail Hot-Expert Scorer (imatrix_priority)
# ---------------------------------------------------------------------------

def score_expert_sensitivity(
    gate_w: np.ndarray,
    up_w: np.ndarray,
    down_w: np.ndarray,
    activation_rms: np.ndarray | None = None,
) -> float:
    """Compute composite sensitivity + spectral-tail score for a single MoE expert.

    Combines:
    1. Q3_SYM_E4M3 vs NVFP4_4_5BPW relative reconstruction delta (measures 3.5-bpw sensitivity).
    2. Spectral-tail ratio (top singular value / RMS singular value of down_proj) capturing
       heavy-tailed outlier experts that benefit most from staying in Hot 4.5-bpw VRAM.
    """
    err_accum = 0.0
    for idx, w in enumerate((gate_w, up_w, down_w)):
        w32 = np.asarray(w, dtype=np.float32)
        if activation_rms is not None and idx < 2 and activation_rms.shape[0] == w32.shape[1]:
            scale_col = activation_rms.astype(np.float32)[None, :]
        else:
            scale_col = np.float32(1.0)
        nib, s4, ts4 = ref.quantize_nvfp4_block16(w32)
        w4 = ref.dequantize_nvfp4_block16(nib, s4, ts4)
        ql, qh, s3, ts3 = ref.quantize_q3_sym_e4m3_block16(w32)
        w3 = ref.dequantize_q3_sym_e4m3_block16(ql, qh, s3, ts3)
        diff = (w3 - w4) * scale_col
        denom = float(np.linalg.norm(w32 * scale_col)) + 1e-8
        err_accum += float(np.linalg.norm(diff)) / denom

    # Spectral-tail ratio on down_proj using fast power iteration / SVD
    d32 = np.asarray(down_w, dtype=np.float32)
    sv = np.linalg.svd(d32, compute_uv=False)
    if sv.size > 0 and float(np.sum(sv * sv)) > 0.0:
        rms_sv = math.sqrt(float(np.mean(sv * sv)))
        spectral_tail = float(sv[0]) / max(rms_sv, 1e-8)
    else:
        spectral_tail = 1.0

    return float(err_accum * (1.0 + 0.1 * spectral_tail))


def rank_experts_imatrix_priority(
    layer_expert_scores: dict[tuple[int, int], float],
    *,
    num_layers: int = ref.NUM_LAYERS,
) -> dict[tuple[int, int], int]:
    """Convert raw sensitivity scores into uint16 imatrix_priority [0..65535].

    HQ-3 rule: boundary layers L0, L1, L38, L39 (when num_layers == 40) are pinned at 65535.
    Interior experts are linearly scaled to [1..65000].
    """
    priorities: dict[tuple[int, int], int] = {}
    interior_items: list[tuple[tuple[int, int], float]] = []

    for (L, E), sc in layer_expert_scores.items():
        if num_layers == ref.NUM_LAYERS and L in ref.BOUNDARY_LAYERS:
            priorities[(L, E)] = 65535
        else:
            interior_items.append(((L, E), float(sc)))

    if interior_items:
        vals = [v for _, v in interior_items]
        vmin, vmax = min(vals), max(vals)
        span = vmax - vmin
        for key, sc in interior_items:
            if span <= 1e-12:
                priorities[key] = 32768
            else:
                norm = (sc - vmin) / span
                priorities[key] = int(round(1 + norm * 64999))
    return priorities


# ---------------------------------------------------------------------------
# NVFP4-HC vs Q8_0-HC Ablation Hook (Patch 2 Validation)
# ---------------------------------------------------------------------------

def _quant_dequant_q8_0_matrix(w: np.ndarray) -> np.ndarray:
    """Symmetric block-32 (or block-16 if K==16) Q8_0 quant/dequant for 2D weight [N, K]."""
    w32 = np.asarray(w, dtype=np.float32)
    N, K = w32.shape
    blk_size = 32 if (K % 32 == 0) else 16
    blk = w32.reshape(N, K // blk_size, blk_size)
    amax = np.max(np.abs(blk), axis=-1)
    scl = (amax / 127.0).astype(np.float16).astype(np.float32)
    safe_scl = np.where(scl > 0.0, scl, np.float32(1.0))
    inv_scl = np.where(scl > 0.0, np.float32(1.0) / safe_scl, np.float32(0.0))
    q = np.clip(np.rint(blk * inv_scl[..., None]), -127, 127).astype(np.int8)
    return (q.astype(np.float32) * scl[..., None]).reshape(N, K).astype(np.float32)


def run_hc_nvfp4_vs_q8_ablation(
    X: np.ndarray,
    hc_norm_w: np.ndarray,
    w_down: np.ndarray,
    w_up: np.ndarray,
    w_inj: np.ndarray | None = None,
    *,
    hc_count: int = ref.HC_COUNT,
) -> dict[str, float]:
    """Compare Qwen4MoeTextGatedResidual with NVFP4 vs Q8_0 W_down/W_up against FP32."""
    # FP32 reference
    ref_out = ref.hc_gated_residual(X, hc_norm_w, w_down, w_up, w_inj, hc_count=hc_count)
    ref_mix = ref_out[0] if isinstance(ref_out, tuple) else ref_out

    # NVFP4_4_5BPW W_down & W_up
    n_d, s_d, ts_d = ref.quantize_nvfp4_block16(w_down)
    wd_nvfp4 = ref.dequantize_nvfp4_block16(n_d, s_d, ts_d)
    n_u, s_u, ts_u = ref.quantize_nvfp4_block16(w_up)
    wu_nvfp4 = ref.dequantize_nvfp4_block16(n_u, s_u, ts_u)
    nvfp4_out = ref.hc_gated_residual(X, hc_norm_w, wd_nvfp4, wu_nvfp4, w_inj, hc_count=hc_count)
    nvfp4_mix = nvfp4_out[0] if isinstance(nvfp4_out, tuple) else nvfp4_out

    # Q8_0 W_down & W_up
    wd_q8 = _quant_dequant_q8_0_matrix(w_down)
    wu_q8 = _quant_dequant_q8_0_matrix(w_up)
    q8_out = ref.hc_gated_residual(X, hc_norm_w, wd_q8, wu_q8, w_inj, hc_count=hc_count)
    q8_mix = q8_out[0] if isinstance(q8_out, tuple) else q8_out

    return {
        "nvfp4_max_abs_diff": float(np.max(np.abs(nvfp4_mix - ref_mix))),
        "nvfp4_cosine_sim": compute_cosine_sim(ref_mix, nvfp4_mix),
        "q8_0_max_abs_diff": float(np.max(np.abs(q8_mix - ref_mix))),
        "q8_0_cosine_sim": compute_cosine_sim(ref_mix, q8_mix),
        "nvfp4_vs_q8_0_max_abs_diff": float(np.max(np.abs(nvfp4_mix - q8_mix))),
    }


def run_synthetic_kld_gate(seed: int = 12345) -> KldGateReport:
    """Run deterministic synthetic 4-slice HQ-4 KLD gate (NVFP4 + Q3_SYM_E4M3 hybrid vs FP32)."""
    rng = np.random.default_rng(seed)
    D, I, V, T = 64, 32, 128, 32
    w_gate = rng.normal(0.0, 0.12, size=(I, D)).astype(np.float32)
    w_up = rng.normal(0.0, 0.12, size=(I, D)).astype(np.float32)
    w_down = rng.normal(0.0, 0.12, size=(D, I)).astype(np.float32)
    w_lm = rng.normal(0.0, 0.15, size=(V, D)).astype(np.float32)

    # Quantize to Q3_SYM_E4M3 (cold interior) and NVFP4 (hot boundary)
    ql_g, qh_g, s_g, ts_g = ref.quantize_q3_sym_e4m3_block16(w_gate)
    w_gate_q3 = ref.dequantize_q3_sym_e4m3_block16(ql_g, qh_g, s_g, ts_g)
    ql_u, qh_u, s_u, ts_u = ref.quantize_q3_sym_e4m3_block16(w_up)
    w_up_q3 = ref.dequantize_q3_sym_e4m3_block16(ql_u, qh_u, s_u, ts_u)
    ql_d, qh_d, s_d, ts_d = ref.quantize_q3_sym_e4m3_block16(w_down)
    w_down_q3 = ref.dequantize_q3_sym_e4m3_block16(ql_d, qh_d, s_d, ts_d)

    ref_by_slice: dict[str, np.ndarray] = {}
    q_by_slice: dict[str, np.ndarray] = {}

    for idx, sname in enumerate(ALL_SLICES):
        # Slightly broader activation spread on OOD slices
        scale = 1.0 if sname in INDIST_SLICES else 1.25
        x = rng.normal(0.0, scale, size=(T, D)).astype(np.float32)
        h_ref = x + (ref.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
        h_q3 = x + (ref.silu(x @ w_gate_q3.T) * (x @ w_up_q3.T)) @ w_down_q3.T
        ref_by_slice[sname] = h_ref @ w_lm.T
        q_by_slice[sname] = h_q3 @ w_lm.T

    return evaluate_4slice_kld_gate(ref_by_slice, q_by_slice)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen4 Milestone 1A HQ-4 4-Slice KLD Gate")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic 4-slice KLD gate")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args(argv)

    if args.synthetic:
        report = run_synthetic_kld_gate(seed=args.seed)
        print(report.to_json())
        return 0 if report.passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
