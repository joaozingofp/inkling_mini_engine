#!/usr/bin/env python3
"""
q4_kld_benchmark.py — Unified BF16-Reference KLD & Top-1 Benchmark Harness
for Qwen4-35B-A3B (.q4k Hybrid vs. llama.cpp GGUFs such as UD-IQ4_XS / UD-IQ3_XXS).

Key Memory Architecture (for 8 GiB VRAM + 16 GiB DDR4 hosts):
  - dump-bf16 (--backend hf) NEVER calls AutoModelForCausalLM.from_pretrained() on full weights.
  - Instead, it builds a 0-byte `meta` skeleton from the model config, then runs a true
    LAYER-MAJOR safetensors streaming pass using `safe_open(...).get_slice(...)`:
      1. Token embeddings (`embed_tokens`): slices ONLY unique eval token IDs (~20 MiB).
      2. Layer-1 Engram (`ngram_embedding`, 160M rows / 38.15 GiB): wrapped in
         `SafetensorsSlicedEmbedding` — slices ONLY hashed eval n-gram rows (~16–30 MiB).
      3. Decoder layers `L = 0..39`: loads ONE layer at a time (~1.56 GiB BF16), runs ALL
         eval slices through layer `L` (~75–150 MiB activations), evicts weights back to
         `meta`, runs gc, and calls `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` on every
         shard FD so Linux page cache never spills into zram0 swap.
      4. Final readout (`hyper_connection_mixer`) + token-chunked `lm_head` (~970 MiB weights
         + ~60 MiB chunk logits) streamed straight to `.q4logits`.
  - Target Peak RSS: ~2.3–3.2 GiB (< 3.5 GiB ceiling), 0 swap, 0 duplicate disk writes.

Workflow:
  1. build-bundle   : Freeze one canonical reference-tiktoken uint32 token stream
                      (Wikitext-2 chunks + 4 HQ-3 slices + Portuguese OOD) with SHA-256.
  2. dump-bf16      : Stream raw_bf16 layer-major once into a `.q4logits` FP16 cache.
  3. dump-candidate : Evaluate any `.q4k` variant (M1D unranked, Option C-HQ3, Uniform 4.5)
                      or GGUF (`UD-IQ4_XS` via llama-cpp-python on exact uint32 token IDs).
  4. compare        : Stream reference + candidates row-by-row in FP64 (< 50 MiB RSS) to
                      compute Mean KLD ± SE, p50/p95/p99/max KLD, Top-1 match %, ΔP(target),
                      PPL, HQ-3 pass/fail, and ΔKLD/GiB vs. baseline.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from probe_int_hybrid_kld import (
    ClipDiagnostics,
    HybridRecipe,
    PRESET_RECIPES,
    compute_weight_budget,
    fake_quant_activation,
    load_hot_experts,
    print_clip_diagnostics,
    quantize_layer_tensors,
)
import numpy as np

# ---------------------------------------------------------------------------
# Binary Container Constants (.q4logits v1)
# ---------------------------------------------------------------------------
# Header (128 bytes, little-endian):
#   magic[8]           = b"Q4LG0001"
#   version            = uint32 (1)
#   dtype_code         = uint32 (1 = float16, 2 = float32)
#   vocab_size         = uint32 (248320 for Qwen4-35B-A3B)
#   num_positions      = uint32 (total evaluated next-token positions)
#   bundle_sha256[32]  = 32 bytes SHA-256 of canonical uint32 token stream
#   model_label[48]    = UTF-8 zero-padded label
#   size_gib_f64       = float64 (resident trunk GiB, 0.0 if unspecified)
#   reserved[16]       = zero-padded
Q4LG_MAGIC = b"Q4LG0001"
Q4LG_HEADER_FMT = "<8sIIII32s48sd16s"
Q4LG_HEADER_SIZE = struct.calcsize(Q4LG_HEADER_FMT)
assert Q4LG_HEADER_SIZE == 128

DTYPE_FP16 = 1
DTYPE_FP32 = 2

DEFAULT_VOCAB_SIZE = 248320
HQ3_LIMIT_INDIST = 0.055
HQ3_LIMIT_OOD = 0.072

# Default compact built-in HQ-3 + Portuguese OOD slices (override/augment via --wikitext-file / --slice)
DEFAULT_SLICES: List[Tuple[str, str, str]] = [
    (
        "prose",
        "in_dist",
        (
            "In modern sparse Mixture-of-Experts language models, memory bandwidth rather than "
            "arithmetic throughput governs single-stream decode latency. When only eight of two "
            "hundred and fifty-six routed experts fire per layer, keeping the hottest experts "
            "resident in high-bandwidth GPU memory while streaming cold tail experts from host "
            "DRAM creates a sharp precision-versus-capacity frontier. Uniform three-bit formats "
            "save bytes indiscriminately, yet degrade narrative coherence whenever high-kurtosis "
            "exit-layer weights suffer clipping distortion on rare lexical continuations. "
            "Separating residency from precision allows the runtime to preserve full four-and-a-half "
            "bit fidelity on sensitive boundary layers and outlier specialists without triggering "
            "NVMe paging faults during long-context generation."
        ),
    ),
    (
        "code",
        "in_dist",
        (
            "```cpp\n"
            "#include <cstdint>\n#include <vector>\n#include <algorithm>\n\n"
            "struct ExpertSlot {\n"
            "    uint32_t layer_id;\n"
            "    uint32_t expert_id;\n"
            "    uint8_t  format_id; // 0 = NVFP4_4_5BPW, 1 = Q3_SYM_E4M3\n"
            "    double   delta_sse;\n"
            "    double   routing_w2;\n"
            "};\n\n"
            "std::vector<uint32_t> select_ram_4p5_slots(\n"
            "    const std::vector<ExpertSlot>& experts,\n"
            "    size_t budget,\n"
            "    double ood_guard_thr,\n"
            "    double laplace_eps) {\n"
            "    std::vector<uint32_t> order(experts.size());\n"
            "    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);\n"
            "    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {\n"
            "        const auto& ea = experts[a];\n"
            "        const auto& eb = experts[b];\n"
            "        const bool ga = (ea.layer_id >= 38) || (ea.delta_sse > ood_guard_thr);\n"
            "        const bool gb = (eb.layer_id >= 38) || (eb.delta_sse > ood_guard_thr);\n"
            "        if (ga != gb) return ga > gb;\n"
            "        const double sa = ea.delta_sse * (ea.routing_w2 + laplace_eps);\n"
            "        const double sb = eb.delta_sse * (eb.routing_w2 + laplace_eps);\n"
            "        return sa > sb;\n"
            "    });\n"
            "    if (order.size() > budget) order.resize(budget);\n"
            "    return order;\n"
            "}\n```\n"
        ),
    ),
    (
        "math_symbolic",
        "ood",
        (
            "Theorem (Weighted Diagonal Quantization Distortion). Let W in R^{m x n} be an expert "
            "projection matrix and let I = diag(I_1, ..., I_n) with I_j = sum_t x_{t,j}^2 + lambda "
            "be the damped diagonal Fisher proxy. For a 16-element group g with candidate scale s "
            "snapped to unsigned OCP FP8 E4M3FN, the weighted reconstruction loss is "
            "L_g(s) = sum_{j in g} I_j * (w_j - Q_3(w_j / s) * s)^2, where Q_3 maps onto "
            "{0, +-0.25, +-0.5625, +-1.0}. Differentiating with respect to continuous s on a fixed "
            "assignment q_j gives s* = (sum_{j in g} I_j w_j q_j) / (sum_{j in g} I_j q_j^2). "
            "Evaluate the forward KL divergence D_KL(P || Q) = sum_v P(v) [log P(v) - log Q(v)] "
            "and verify that for a temperature-1 softmax perturbation delta_z with zero mean under P, "
            "D_KL(P || Q) = 0.5 * Var_P(delta_z) + O(||delta_z||^3)."
        ),
    ),
    (
        "long_context_retrieval",
        "ood",
        (
            "ARCHIVE RECORD 001: Station Alpha reported a barometric drop to 994.2 hPa at 04:15 UTC; "
            "checksum token = KESTREL-4819.\n"
            "ARCHIVE RECORD 002: Station Bravo logged turbine bearing temperature 61.8 C at 05:00 UTC; "
            "checksum token = FALCON-2073.\n"
            "ARCHIVE RECORD 003: Station Charlie recorded coolant flow 142.5 L/min at 05:45 UTC; "
            "checksum token = OSPREY-7741.\n"
            "ARCHIVE RECORD 004: Station Delta observed grid frequency 59.98 Hz at 06:30 UTC; "
            "checksum token = HARRIER-3390.\n"
            "ARCHIVE RECORD 005: Station Echo verified backup inverter phase lock at 07:10 UTC; "
            "checksum token = MERLIN-9154.\n"
            "QUERY: Which station reported a coolant flow of 142.5 L/min, and what was its exact "
            "checksum token? ANSWER: Station Charlie reported 142.5 L/min with checksum token "
            "OSPREY-7741."
        ),
    ),
    (
        "portuguese_ood",
        "ood",
        (
            "Na arquitetura híbrida de quantização para modelos MoE esparsos, a combinação de "
            "camadas de fronteira em 4,5 bits por peso com especialistas frios em 3,5 bits reduz "
            "drasticamente o tráfego na memória DDR4 sem comprometer a coerência em textos técnicos "
            "e multilíngues. Contudo, quando o conjunto de calibração é estreito demais, especialistas "
            "raramente ativados em português podem sofrer distorção excessiva nos blocos de 16 pesos, "
            "gerando picos isolados de divergência KL no percentil 99 e ciclos de repetição em "
            "gerações longas. Avaliar a distribuição completa de logits contra a referência BF16 "
            "garante uma comparação justa frente aos quants UD-IQ4_XS e UD-IQ3_XXS do llama.cpp."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Linux Memory & Page-Cache Hygiene Utilities
# ---------------------------------------------------------------------------

def read_linux_mem_mib() -> Dict[str, float]:
    """Reads live VmRSS, VmHWM, MemAvailable, and SwapFree in MiB (Linux /proc)."""
    out = {"rss_mib": 0.0, "hwm_mib": 0.0, "avail_mib": 0.0, "swap_free_mib": 0.0}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                out["rss_mib"] = float(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                out["hwm_mib"] = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                out["avail_mib"] = float(line.split()[1]) / 1024.0
            elif line.startswith("SwapFree:"):
                out["swap_free_mib"] = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return out


def evict_file_page_cache(path: Path) -> None:
    """Calls POSIX_FADV_DONTNEED on a safetensors shard so page cache never spills into swap."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Exact NVFP4 (e2m1 + unsigned e4m3fn blk-16) & Q8_0_BLK32 Fake-Quantization
# (Chunked along dim-0 so peak FP32 scratch stays < 128 MiB on 16 GiB DDR4)
# ---------------------------------------------------------------------------

FAKE_QUANT_MODES = ("none", "routed-nvfp4", "dense-nvfp4", "hc-nvfp4", "all-nvfp4", "tier2a-plus-nvfp4")
NVFP4_MSE_4O6_OFFSETS = (-2, -1, 0, 1, 3, 4, 5, 6, 7)

_E4M3_LUT_CACHE: Dict[str, Any] = {}


def _get_nvfp4_tables():
    """Returns (e4m3_vals[127], e4m3_mids[126], e2m1_mags[8], e2m1_mids[7]) on CPU FP32."""
    if "tables" in _E4M3_LUT_CACHE:
        return _E4M3_LUT_CACHE["tables"]
    import torch  # type: ignore

    # Unsigned OCP FP8 E4M3FN codes 0x00..0x7E (0x7F is NaN -> excluded)
    vals = []
    for b in range(0x7F):
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = float(m) * (2.0 ** -9)
        else:
            v = (1.0 + float(m) / 8.0) * (2.0 ** (e - 7))
        vals.append(v)
    e4m3_vals = torch.tensor(vals, dtype=torch.float32)  # [127], strictly ascending, max=448.0
    e4m3_mids = 0.5 * (e4m3_vals[:-1] + e4m3_vals[1:])   # [126]
    e2m1_mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    e2m1_mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
    res = (e4m3_vals, e4m3_mids, e2m1_mags, e2m1_mids)
    _E4M3_LUT_CACHE["tables"] = res
    return res


def _quantize_nvfp4_blocks_mse_4o6(
    blk,
    t_scl_b,
    e4m3_vals,
    e4m3_mids,
    e2m1_mags,
    e2m1_mids,
):
    """
    Zero-ABI 9-point bimodal discrete e4m3fn scale search per 16-weight block.
    blk: [..., n_blk, 16] FP32
    t_scl_b: broadcastable to [..., n_blk] FP32 (global_amax / (4.0 * 448.0))
    """
    import torch  # type: ignore

    blk_abs = blk.abs()
    b_amax = blk_abs.amax(dim=-1)  # [..., n_blk]
    s_raw = (b_amax / 6.0) / t_scl_b
    base_idx = torch.bucketize(s_raw, e4m3_mids)
    nonzero_blk = b_amax > 0.0
    zero_idx = torch.zeros_like(base_idx)
    zero_s = torch.zeros_like(b_amax).unsqueeze(-1)

    best_err = torch.full_like(b_amax, float("inf"))
    best_idx = zero_idx.clone()

    for d in NVFP4_MSE_4O6_OFFSETS:
        cand_idx = torch.clamp(base_idx + d, 1, 126)
        cand_idx = torch.where(nonzero_blk, cand_idx, zero_idx)
        s_eff = (e4m3_vals[cand_idx] * t_scl_b).unsqueeze(-1)
        inv_s = torch.where(s_eff > 0.0, 1.0 / s_eff, zero_s)
        q_idx = torch.bucketize(blk_abs * inv_s, e2m1_mids, out_int32=True)
        diff = blk_abs - e2m1_mags[q_idx] * s_eff
        err = (diff * diff).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_idx = torch.where(better, cand_idx, best_idx)

    s_eff = (e4m3_vals[best_idx] * t_scl_b).unsqueeze(-1)
    inv_s = torch.where(s_eff > 0.0, 1.0 / s_eff, zero_s)
    q_idx = torch.bucketize(blk_abs * inv_s, e2m1_mids, out_int32=True)
    q_val = torch.copysign(e2m1_mags[q_idx], blk) * s_eff
    return torch.where(s_eff > 0.0, q_val, torch.zeros_like(q_val))


def fake_quant_nvfp4_tensor(
    t,
    two_level: bool = True,
    chunk_elems: int = 16 * 1024 * 1024,
    scale_mode: Optional[str] = None,
    in_place: bool = False,
):
    """
    Exact block-16 NVFP4 (e2m1 + unsigned e4m3fn <= 0x7E) fake quantization along dim -1.
    - scale_mode='two-level' (or two_level=True) : standard NVFP4 with per-tensor scale
      `amax_tensor / (448.0 * 6.0)` (matches Q4Nvfp4ExpertSlot.meta_tail.tensor_scale).
    - scale_mode='unscaled' (or two_level=False) : unscaled `tensor_scale = 1.0`.
    - scale_mode='mse-4o6' : zero-ABI 9-point bimodal discrete e4m3fn MSE search per block
      using `tensor_scale = amax_tensor / (4.0 * 448.0)` and offsets (-2,-1,0,1,3,4,5,6,7).
    Processes slices along dim-0 so peak FP32 scratch stays <= ~128 MiB (< 16 MiB for mse-4o6).
    """
    import torch  # type: ignore

    if t.ndim < 2 or t.shape[-1] < 16 or (t.shape[-1] % 16) != 0:
        return t

    eff_mode = scale_mode if scale_mode is not None else ("two-level" if two_level else "unscaled")
    if eff_mode not in ("two-level", "unscaled", "mse-4o6"):
        raise ValueError(f"Unsupported nvfp4 scale_mode={eff_mode!r}")

    orig_dtype = t.dtype
    e4m3_vals, e4m3_mids, e2m1_mags, e2m1_mids = _get_nvfp4_tables()

    # Use L3-resident 512K-elem (2 MiB FP32) chunks for mse-4o6 to stay in L3 across 9 offsets
    eff_chunk = min(chunk_elems, 512 * 1024) if eff_mode == "mse-4o6" else chunk_elems

    # Compute per-tensor scale once (for 3D routed experts [E, M, K], per-expert tensor_scale
    # matches q4_packer's per-expert slot meta_tail.tensor_scale!)
    out = t if in_place else torch.empty_like(t)
    if t.ndim == 3:
        n_exp = t.shape[0]
        if eff_mode == "mse-4o6":
            rows = t.shape[1]
            row_step = max(1, min(rows, eff_chunk // max(1, t.shape[2])))
            for ei in range(n_exp):
                exp_t = t[ei]
                t_amax = float(exp_t.abs().max().item())
                t_scl_f = (t_amax / (4.0 * 448.0)) if t_amax > 0.0 else 1.0
                for r0 in range(0, rows, row_step):
                    r1 = min(rows, r0 + row_step)
                    sub = exp_t[r0:r1].to(torch.float32)
                    blk = sub.reshape(-1, 16)
                    q_val = _quantize_nvfp4_blocks_mse_4o6(
                        blk, t_scl_f, e4m3_vals, e4m3_mids, e2m1_mags, e2m1_mids
                    )
                    out[ei, r0:r1] = q_val.reshape_as(sub).to(orig_dtype)
            return out

        exp_step = max(1, min(n_exp, eff_chunk // max(1, t.shape[1] * t.shape[2])))
        for e0 in range(0, n_exp, exp_step):
            e1 = min(n_exp, e0 + exp_step)
            sub = t[e0:e1].to(torch.float32)
            blk = sub.reshape(e1 - e0, -1, 16)

            # Per-expert amax -> [chunk_e, 1, 1]
            if eff_mode == "two-level":
                t_amax = sub.abs().amax(dim=(1, 2), keepdim=True)
                t_scl = torch.where(t_amax > 0.0, t_amax / (448.0 * 6.0), torch.ones_like(t_amax))
            else:
                t_scl = torch.ones((e1 - e0, 1, 1), dtype=torch.float32)

            b_amax = blk.abs().amax(dim=-1)  # [chunk_e, n_blk]
            s_raw = (b_amax / 6.0) / t_scl.squeeze(-1)
            s_idx = torch.bucketize(s_raw, e4m3_mids)
            s_e4m3 = e4m3_vals[s_idx]
            s_eff = (s_e4m3 * t_scl.squeeze(-1)).unsqueeze(-1)  # [chunk_e, n_blk, 1]

            inv_s = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
            mag = blk.abs() * inv_s
            q_idx = torch.bucketize(mag, e2m1_mids, out_int32=True)
            q_mag = e2m1_mags[q_idx]
            q_val = torch.copysign(q_mag, blk) * s_eff
            q_val = torch.where(s_eff > 0.0, q_val, torch.zeros_like(q_val))
            out[e0:e1] = q_val.reshape_as(sub).to(orig_dtype)
        return out

    # 2D tensor [M, K]
    if eff_mode == "mse-4o6":
        t_amax = float(t.abs().max().item())
        t_scl_f = (t_amax / (4.0 * 448.0)) if t_amax > 0.0 else 1.0
    elif eff_mode == "two-level":
        t_amax = float(t.abs().max().item())
        t_scl_f = (t_amax / (448.0 * 6.0)) if t_amax > 0.0 else 1.0
    else:
        t_scl_f = 1.0

    rows = t.shape[0]
    row_step = max(1, min(rows, eff_chunk // max(1, t.shape[1])))
    for r0 in range(0, rows, row_step):
        r1 = min(rows, r0 + row_step)
        sub = t[r0:r1].to(torch.float32)
        blk = sub.reshape(-1, 16)
        if eff_mode == "mse-4o6":
            q_val = _quantize_nvfp4_blocks_mse_4o6(
                blk, t_scl_f, e4m3_vals, e4m3_mids, e2m1_mags, e2m1_mids
            )
            out[r0:r1] = q_val.reshape_as(sub).to(orig_dtype)
            continue

        b_amax = blk.abs().amax(dim=-1)
        s_raw = (b_amax / 6.0) / t_scl_f
        s_idx = torch.bucketize(s_raw, e4m3_mids)
        s_eff = (e4m3_vals[s_idx] * t_scl_f).unsqueeze(-1)

        inv_s = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
        mag = blk.abs() * inv_s
        q_idx = torch.bucketize(mag, e2m1_mids)
        q_val = torch.copysign(e2m1_mags[q_idx], blk) * s_eff
        q_val = torch.where(s_eff > 0.0, q_val, torch.zeros_like(q_val))
        out[r0:r1] = q_val.reshape_as(sub).to(orig_dtype)
    return out


def fake_quant_q8_0_blk32_tensor(t, chunk_elems: int = 16 * 1024 * 1024, in_place: bool = False):
    """
    Exact Q8_0_BLK32 fake quantization (int8 [-127, 127] + FP16 block-32 scale) along dim -1.
    Matches q4_packer's lm_head (Q8_0_BLK32) and .engram (Q8_0_BLK32 136 B/row) format.
    """
    import torch  # type: ignore

    if t.ndim < 2 or t.shape[-1] < 32 or (t.shape[-1] % 32) != 0:
        return t

    orig_dtype = t.dtype
    out = t if in_place else torch.empty_like(t)
    rows = t.shape[0]
    tail = 1
    for d in t.shape[1:]:
        tail *= d
    row_step = max(1, min(rows, chunk_elems // max(1, tail)))
    for r0 in range(0, rows, row_step):
        r1 = min(rows, r0 + row_step)
        sub = t[r0:r1].to(torch.float32)
        blk = sub.reshape(-1, 32)
        b_amax = blk.abs().amax(dim=-1, keepdim=True)
        scl = (b_amax / 127.0).to(torch.float16).to(torch.float32)
        inv_s = torch.where(scl > 0.0, 1.0 / scl, torch.zeros_like(scl))
        q = torch.clamp(torch.round(blk * inv_s), -127.0, 127.0)
        q_val = torch.where(scl > 0.0, q * scl, torch.zeros_like(blk))
        out[r0:r1] = q_val.reshape_as(sub).to(orig_dtype)
    return out


def classify_tensor_for_fake_quant(full_key: str, tensor, mode: str) -> str:
    """
    Maps (safetensors_key, tensor, fake_quant_mode) -> action:
      'none' | 'nvfp4_routed' | 'nvfp4_hc' | 'nvfp4_dense'
      | 'q8_0_lm_head' | 'q8_0_hc' | 'q8_0_shared'
    Matches q4_packer_main.cpp residency/precision rules:
      - Routed MoE experts (`*.mlp.experts.*`, 3D or 2D) -> NVFP4 in routed-nvfp4 / all-nvfp4 / tier2a-plus-nvfp4
      - 81 HyperConnection mixers (`*hyper_connection*`, 2D) -> NVFP4 in hc-nvfp4 / dense-nvfp4 / all-nvfp4;
        Q8_0_BLK32 in tier2a-plus-nvfp4
      - 40 shared experts (`*.mlp.shared_expert.*`, 2D) -> Q8_0_BLK32 in tier2a-plus-nvfp4; NVFP4 in dense-nvfp4 / all-nvfp4
      - Other PINNED_STATIC 2D projections (GDN, QSA, L1 PLE key/value) -> NVFP4 in dense-nvfp4 / all-nvfp4 / tier2a-plus-nvfp4
      - Norms, biases, conv1d, A_log, dt_bias, FP16 routers (`mlp.gate`, `shared_expert_gate`), embed_tokens -> never NVFP4
      - `in_proj_a` / `in_proj_b` -> untouched in tier2a-plus-nvfp4
      - lm_head -> Q8_0_BLK32 in all-nvfp4 / tier2a-plus-nvfp4
    """
    if mode == "none" or not tensor.is_floating_point() or tensor.ndim < 2:
        return "none"

    k_low = full_key.lower()
    if any(tok in k_low for tok in ("norm", "bias", "conv1d", "a_log", "dt_bias", "embed_tokens", "ngram_embedding")):
        return "none"

    if k_low.endswith("lm_head.weight") or k_low == "lm_head.weight":
        return "q8_0_lm_head" if mode in ("all-nvfp4", "tier2a-plus-nvfp4") else "none"

    # FP16 routers / scalar gates stay unquantized (matches PINNED_STATIC FP16 routers)
    if k_low.endswith(".mlp.gate.weight") or k_low.endswith(".shared_expert_gate.weight"):
        return "none"

    # Leave GDN in_proj_a / in_proj_b untouched in tier2a-plus-nvfp4 (matching real engine)
    if mode == "tier2a-plus-nvfp4" and (".in_proj_a." in k_low or ".in_proj_b." in k_low):
        return "none"

    if tensor.shape[-1] < 16 or (tensor.shape[-1] % 16) != 0:
        return "none"

    if ".mlp.experts." in k_low:
        return "nvfp4_routed" if mode in ("routed-nvfp4", "all-nvfp4", "tier2a-plus-nvfp4") else "none"

    if "hyper_connection" in k_low:
        if mode == "tier2a-plus-nvfp4":
            return "q8_0_hc"
        return "nvfp4_hc" if mode in ("hc-nvfp4", "dense-nvfp4", "all-nvfp4") else "none"

    if ".mlp.shared_expert." in k_low and mode == "tier2a-plus-nvfp4":
        return "q8_0_shared"

    # Remaining 2D linear projections in layers (GDN, QSA, shared_expert, PLE key/value, etc.)
    if tensor.ndim == 2:
        return "nvfp4_dense" if mode in ("dense-nvfp4", "all-nvfp4", "tier2a-plus-nvfp4") else "none"

    return "none"


# ---------------------------------------------------------------------------
# .q4logits Binary Reader / Writer (Streaming, Low-RSS)
# ---------------------------------------------------------------------------

def write_q4logits_header(
    fh,
    dtype_code: int,
    vocab_size: int,
    num_positions: int,
    bundle_sha256_hex: str,
    model_label: str,
    size_gib: float = 0.0,
) -> None:
    sha_bytes = bytes.fromhex(bundle_sha256_hex)
    if len(sha_bytes) != 32:
        raise ValueError(f"Expected 32-byte SHA-256 hex, got {len(sha_bytes)} bytes")
    label_bytes = model_label.encode("utf-8")[:48].ljust(48, b"\x00")
    hdr = struct.pack(
        Q4LG_HEADER_FMT,
        Q4LG_MAGIC,
        1,
        dtype_code,
        vocab_size,
        num_positions,
        sha_bytes,
        label_bytes,
        float(size_gib),
        b"\x00" * 16,
    )
    fh.seek(0)
    fh.write(hdr)


def read_q4logits_header(path: Path) -> dict:
    with open(path, "rb") as f:
        raw = f.read(Q4LG_HEADER_SIZE)
    if len(raw) != Q4LG_HEADER_SIZE:
        raise ValueError(f"{path}: truncated header ({len(raw)} B)")
    magic, ver, dtype_code, vocab_size, num_pos, sha_b, label_b, size_gib, _ = struct.unpack(
        Q4LG_HEADER_FMT, raw
    )
    if magic != Q4LG_MAGIC:
        raise ValueError(f"{path}: invalid magic {magic!r} (expected {Q4LG_MAGIC!r})")
    if ver != 1:
        raise ValueError(f"{path}: unsupported version {ver}")
    if dtype_code not in (DTYPE_FP16, DTYPE_FP32):
        raise ValueError(f"{path}: unsupported dtype_code {dtype_code}")
    elem_bytes = 2 if dtype_code == DTYPE_FP16 else 4
    expected_bytes = Q4LG_HEADER_SIZE + num_pos * vocab_size * elem_bytes
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path}: size mismatch (actual={actual_bytes} B, expected={expected_bytes} B "
            f"for {num_pos} x {vocab_size})"
        )
    return {
        "path": str(path),
        "version": ver,
        "dtype": np.float16 if dtype_code == DTYPE_FP16 else np.float32,
        "dtype_code": dtype_code,
        "vocab_size": vocab_size,
        "num_positions": num_pos,
        "bundle_sha256": sha_b.hex(),
        "label": label_b.rstrip(b"\x00").decode("utf-8", errors="replace"),
        "size_gib": size_gib,
    }


def open_q4logits_memmap(path: Path) -> Tuple[dict, np.memmap]:
    meta = read_q4logits_header(path)
    mm = np.memmap(
        path,
        dtype=meta["dtype"],
        mode="r",
        offset=Q4LG_HEADER_SIZE,
        shape=(meta["num_positions"], meta["vocab_size"]),
    )
    return meta, mm


# ---------------------------------------------------------------------------
# Sharded Safetensors Index & Row-Slice Engine (safe_open.get_slice + pread fallback)
# ---------------------------------------------------------------------------

_ST_DTYPE_TO_TORCH = {
    "BF16": ("bfloat16", 2),
    "F16": ("float16", 2),
    "F32": ("float32", 4),
    "F64": ("float64", 8),
    "I64": ("int64", 8),
    "I32": ("int32", 4),
    "I16": ("int16", 2),
    "I8": ("int8", 1),
    "U8": ("uint8", 1),
    "BOOL": ("bool", 1),
}


class _PurePythonSafeSlice:
    """
    Zero-mmap pread()-based tensor slice reader implementing the exact PySafeSlice
    interface (`get_shape()`, `get_dtype()`, `__getitem__(int | slice)`).
    Used automatically if `safetensors` is unavailable or `--pread-slicing` is enabled.
    """

    def __init__(self, fd: int, data_base: int, info: dict):
        import torch  # type: ignore

        self._fd = fd
        self._shape = tuple(int(x) for x in info["shape"])
        self._dtype_str = str(info["dtype"])
        tname, elem_sz = _ST_DTYPE_TO_TORCH[self._dtype_str]
        self._torch_dtype = getattr(torch, tname)
        self._elem_bytes = elem_sz
        rel_start, rel_end = info["data_offsets"]
        self._abs_start = data_base + int(rel_start)
        self._abs_end = data_base + int(rel_end)

    def get_shape(self) -> List[int]:
        return list(self._shape)

    def get_dtype(self) -> str:
        return self._dtype_str

    def __getitem__(self, key):
        import torch  # type: ignore

        if key == slice(None) or (
            isinstance(key, tuple) and all(k == slice(None) for k in key)
        ):
            nbytes = self._abs_end - self._abs_start
            raw = bytearray(os.pread(self._fd, nbytes, self._abs_start))
            if nbytes == 0:
                return torch.empty(self._shape, dtype=self._torch_dtype)
            return torch.frombuffer(raw, dtype=self._torch_dtype).reshape(self._shape).clone()

        if len(self._shape) == 0:
            raise IndexError("Cannot slice a 0-D scalar tensor")

        row_elems = 1
        for d in self._shape[1:]:
            row_elems *= d
        row_bytes = row_elems * self._elem_bytes

        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += self._shape[0]
            if not (0 <= idx < self._shape[0]):
                raise IndexError(f"Row index {idx} out of bounds for dim0={self._shape[0]}")
            raw = bytearray(os.pread(self._fd, row_bytes, self._abs_start + idx * row_bytes))
            return torch.frombuffer(raw, dtype=self._torch_dtype).reshape(self._shape[1:]).clone()

        if isinstance(key, slice):
            start, stop, step = key.indices(self._shape[0])
            if step != 1:
                raise NotImplementedError("Only step=1 slices supported in _PurePythonSafeSlice")
            n_rows = max(0, stop - start)
            out_shape = (n_rows,) + self._shape[1:]
            if n_rows == 0:
                return torch.empty(out_shape, dtype=self._torch_dtype)
            raw = bytearray(
                os.pread(self._fd, n_rows * row_bytes, self._abs_start + start * row_bytes)
            )
            return torch.frombuffer(raw, dtype=self._torch_dtype).reshape(out_shape).clone()

        raise TypeError(f"Unsupported slice key: {type(key)}")


class _PurePythonSafeOpen:
    """Context manager matching `safetensors.safe_open(path, framework='pt', device='cpu')`."""

    def __init__(self, path: Path):
        self._path = Path(path)
        self._fd: Optional[int] = None
        self._header: Dict[str, Any] = {}
        self._data_base: int = 0

    def __enter__(self) -> "_PurePythonSafeOpen":
        self._fd = os.open(str(self._path), os.O_RDONLY)
        hdr_len_b = os.pread(self._fd, 8, 0)
        if len(hdr_len_b) != 8:
            raise ValueError(f"{self._path}: truncated safetensors header length")
        (hdr_len,) = struct.unpack("<Q", hdr_len_b)
        hdr_json = os.pread(self._fd, hdr_len, 8)
        self._header = json.loads(hdr_json.decode("utf-8"))
        self._data_base = 8 + hdr_len
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def keys(self) -> List[str]:
        return [k for k in self._header.keys() if k != "__metadata__"]

    def get_slice(self, key: str) -> _PurePythonSafeSlice:
        assert self._fd is not None
        return _PurePythonSafeSlice(self._fd, self._data_base, self._header[key])

    def get_tensor(self, key: str):
        return self.get_slice(key)[:]


class ShardedSafetensorsStore:
    """
    Indexes `model.safetensors.index.json` (or single `model.safetensors`) without
    mapping or loading any weights upfront. Supports:
      - `load_tensors(keys)` via `safe_open(...).get_slice(k)[:]` grouped by shard,
        followed by immediate shard close + `POSIX_FADV_DONTNEED`.
      - `fetch_rows(key, sorted_unique_indices)` via `get_slice(k)[a:b]` coalescing
        contiguous index runs so embeddings (970 MiB) and Layer-1 Engram (38.15 GiB)
        never touch unused rows.
    """

    def __init__(self, model_dir: Path, prefer_pread: bool = False, use_fadvise: bool = True):
        self.model_dir = Path(model_dir)
        self.prefer_pread = prefer_pread
        self.use_fadvise = use_fadvise
        self._has_safetensors = False
        if not prefer_pread:
            try:
                import safetensors  # noqa: F401
                self._has_safetensors = True
            except ImportError:
                self._has_safetensors = False

        idx_path = self.model_dir / "model.safetensors.index.json"
        single_path = self.model_dir / "model.safetensors"
        if idx_path.exists():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: Dict[str, str] = dict(data["weight_map"])
        elif single_path.exists():
            with self._open_shard(single_path) as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        else:
            shards = sorted(self.model_dir.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
            self.weight_map = {}
            for sp in shards:
                with self._open_shard(sp) as f:
                    for k in f.keys():
                        self.weight_map[k] = sp.name

    def _open_shard(self, shard_path: Path):
        if self._has_safetensors and not self.prefer_pread:
            from safetensors import safe_open  # type: ignore

            return safe_open(str(shard_path), framework="pt", device="cpu")
        return _PurePythonSafeOpen(shard_path)

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def keys_with_prefix(self, prefix: str) -> List[str]:
        return [k for k in self.weight_map.keys() if k.startswith(prefix)]

    def get_tensor_shape_dtype(self, key: str) -> Tuple[List[int], str]:
        shard_path = self.model_dir / self.weight_map[key]
        with self._open_shard(shard_path) as f:
            sl = f.get_slice(key)
            return list(sl.get_shape()), str(sl.get_dtype())

    def load_tensors(
        self,
        keys: Sequence[str],
        cast_dtype=None,
    ) -> Tuple[Dict[str, Any], Set[Path]]:
        """
        Loads the requested keys grouped by shard via `get_slice(k)[:]`.
        Returns (tensors_dict, touched_shard_paths).
        """
        by_shard: Dict[Path, List[str]] = {}
        for k in keys:
            if k not in self.weight_map:
                continue
            sp = self.model_dir / self.weight_map[k]
            by_shard.setdefault(sp, []).append(k)

        out: Dict[str, Any] = {}
        touched: Set[Path] = set()
        for sp, skeys in by_shard.items():
            touched.add(sp)
            with self._open_shard(sp) as f:
                for k in skeys:
                    sl = f.get_slice(k)
                    t = sl[:]
                    if cast_dtype is not None and t.is_floating_point() and t.dtype != cast_dtype:
                        t = t.to(dtype=cast_dtype)
                    out[k] = t.contiguous()
        return out, touched

    def fetch_rows(
        self,
        key: str,
        row_ids: Sequence[int],
        cast_dtype=None,
        evict_after: bool = True,
    ):
        """
        Fetches ONLY the requested unique rows along dim-0 via `get_slice(key)` with
        ascending sort + contiguous run coalescing (`sl[a:b]`).
        Returns (unique_sorted_ids_np, tensor[len(unique), *tail_shape]).
        """
        import torch  # type: ignore

        uniq = np.unique(np.asarray(row_ids, dtype=np.int64))
        shard_path = self.model_dir / self.weight_map[key]

        chunks = []
        with self._open_shard(shard_path) as f:
            sl = f.get_slice(key)
            if uniq.size == 0:
                shape = [0] + list(sl.get_shape())[1:]
                dt = cast_dtype or torch.bfloat16
                return uniq, torch.empty(shape, dtype=dt)

            # Coalesce contiguous runs [r0..r1) into slice reads sl[r0:r1]
            run_start = int(uniq[0])
            run_prev = run_start
            runs: List[Tuple[int, int]] = []
            for r in uniq[1:]:
                ri = int(r)
                if ri == run_prev + 1:
                    run_prev = ri
                else:
                    runs.append((run_start, run_prev + 1))
                    run_start = ri
                    run_prev = ri
            runs.append((run_start, run_prev + 1))

            for a, b in runs:
                part = sl[a:b]
                if cast_dtype is not None and part.is_floating_point() and part.dtype != cast_dtype:
                    part = part.to(dtype=cast_dtype)
                chunks.append(part.contiguous())

        mat = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        if evict_after and self.use_fadvise:
            evict_file_page_cache(shard_path)
        return uniq, mat

    def resolve_embedding_shards(
        self,
        full_mod_prefix: str,
        expected_rows: Optional[int] = None,
        expected_dim: Optional[int] = None,
    ) -> Optional[List[Tuple[str, Path, int, int]]]:
        """
        Resolves either a monolithic embedding key (`<prefix>.weight`) OR a split
        embedding sharded along dim-0 (`<prefix>.shard_0..N`, `<prefix>.weight.shard_0..N`,
        or `<prefix>.shard_0.weight..`).
        Returns sorted list of `(tensor_key, shard_path, row_start, row_end)` or None.
        """
        mono_key = f"{full_mod_prefix}.weight"
        if mono_key in self.weight_map:
            sp = self.model_dir / self.weight_map[mono_key]
            with self._open_shard(sp) as f:
                shape = list(f.get_slice(mono_key).get_shape())
            return [(mono_key, sp, 0, int(shape[0]))]

        # Look for sharded keys like `...ngram_embedding.shard_0` .. `shard_127`
        shard_re = re.compile(r"(?:^|[._])(?:shard[_.]?|part[_.]?)?(\d+)(?:\.weight)?$")
        matched: List[Tuple[int, str]] = []
        for k in self.weight_map.keys():
            if not (k.startswith(full_mod_prefix + ".") or k.startswith(full_mod_prefix + "_")):
                continue
            tail = k[len(full_mod_prefix) :]
            m = shard_re.search(tail)
            if m:
                matched.append((int(m.group(1)), k))

        if not matched:
            return None

        matched.sort(key=lambda x: x[0])
        # Inspect shapes grouped by physical safetensors file (reads headers ONLY, 0 weight bytes)
        by_file: Dict[Path, List[str]] = {}
        for _, k in matched:
            sp = self.model_dir / self.weight_map[k]
            by_file.setdefault(sp, []).append(k)

        shapes: Dict[str, List[int]] = {}
        for sp, skeys in by_file.items():
            with self._open_shard(sp) as f:
                for k in skeys:
                    shapes[k] = list(f.get_slice(k).get_shape())

        layout: List[Tuple[str, Path, int, int]] = []
        cursor = 0
        for _, k in matched:
            sh = shapes[k]
            if len(sh) < 2:
                raise RuntimeError(f"Unexpected rank-{len(sh)} embedding shard {k}: shape={sh}")
            if expected_dim is not None and int(sh[1]) != int(expected_dim):
                raise RuntimeError(
                    f"Embedding shard {k} has dim1={sh[1]} != expected_dim={expected_dim}"
                )
            n_rows = int(sh[0])
            layout.append((k, self.model_dir / self.weight_map[k], cursor, cursor + n_rows))
            cursor += n_rows

        if expected_rows is not None and cursor != int(expected_rows):
            raise RuntimeError(
                f"Sharded embedding {full_mod_prefix} total rows={cursor} != expected={expected_rows} "
                f"across {len(layout)} shards."
            )
        return layout

    def fetch_rows_sharded(
        self,
        shard_layout: Sequence[Tuple[str, Path, int, int]],
        row_ids: Sequence[int],
        embedding_dim: int,
        cast_dtype=None,
        evict_after: bool = True,
    ):
        """
        Fetches ONLY the requested unique rows across 1 or N dim-0 embedding shards
        (e.g. Qwen4 Layer-1 Engram `shard_0..127`), opening each touched `.safetensors`
        file AT MOST ONCE, coalescing contiguous row runs via `get_slice`, and evicting
        page cache immediately afterward.
        """
        import torch  # type: ignore

        uniq = np.unique(np.asarray(row_ids, dtype=np.int64))
        dt = cast_dtype or torch.bfloat16
        if uniq.size == 0:
            return uniq, torch.empty((0, int(embedding_dim)), dtype=dt)

        if len(shard_layout) == 1:
            tkey = shard_layout[0][0]
            return self.fetch_rows(tkey, uniq, cast_dtype=dt, evict_after=evict_after)

        row_ends = np.array([entry[3] for entry in shard_layout], dtype=np.int64)
        shard_indices = np.searchsorted(row_ends, uniq, side="right")
        if int(np.max(shard_indices)) >= len(shard_layout) or int(np.min(uniq)) < 0:
            raise IndexError(
                f"Row ID out of bounds [{int(np.min(uniq))}, {int(np.max(uniq))}] "
                f"for total_rows={int(row_ends[-1])}"
            )

        # Group requests by physical `.safetensors` file -> tensor key -> (local_rows, out_positions)
        by_file: Dict[Path, List[Tuple[str, np.ndarray, np.ndarray]]] = {}
        unique_sids = np.unique(shard_indices)
        for sid in unique_sids:
            sid_i = int(sid)
            tkey, sp, r_start, _ = shard_layout[sid_i]
            out_pos = np.nonzero(shard_indices == sid_i)[0]
            local_rows = uniq[out_pos] - r_start
            by_file.setdefault(sp, []).append((tkey, local_rows, out_pos))

        out_mat = torch.empty((uniq.size, int(embedding_dim)), dtype=dt)
        for sp, reqs in by_file.items():
            with self._open_shard(sp) as f:
                for tkey, local_rows, out_pos in reqs:
                    sl = f.get_slice(tkey)
                    # Coalesce contiguous local runs [a:b]
                    run_start = int(local_rows[0])
                    run_prev = run_start
                    runs: List[Tuple[int, int]] = []
                    for r in local_rows[1:]:
                        ri = int(r)
                        if ri == run_prev + 1:
                            run_prev = ri
                        else:
                            runs.append((run_start, run_prev + 1))
                            run_start = ri
                            run_prev = ri
                    runs.append((run_start, run_prev + 1))

                    parts = []
                    for a, b in runs:
                        part = sl[a:b]
                        if part.is_floating_point() and part.dtype != dt:
                            part = part.to(dtype=dt)
                        parts.append(part.contiguous())
                    gathered = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                    out_mat[torch.from_numpy(out_pos)] = gathered
            if evict_after and self.use_fadvise:
                evict_file_page_cache(sp)

        return uniq, out_mat

    def evict_shards(self, shards: Iterable[Path]) -> None:
        if not self.use_fadvise:
            return
        for sp in shards:
            evict_file_page_cache(sp)


def _build_sliced_embedding_module(
    store: ShardedSafetensorsStore,
    shard_layout: Sequence[Tuple[str, Path, int, int]],
    num_embeddings: int,
    embedding_dim: int,
    compute_dtype,
    run_device,
    preloaded_ids: Optional[Sequence[int]] = None,
    q8_0_rows: bool = False,
):
    """
    Creates a PyTorch nn.Module drop-in replacement for `nn.Embedding` that NEVER loads
    the full weight table (critical for 970 MiB `embed_tokens` and 38.15 GiB Layer-1
    Engram `ngram_embedding`). Supports BOTH `mod(indices)` and `mod.weight[indices]`.
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    class _SlicedWeightProxy:
        def __init__(self, owner: "SafetensorsSlicedEmbedding"):
            self._owner = owner

        @property
        def shape(self):
            return torch.Size([self._owner.num_embeddings, self._owner.embedding_dim])

        @property
        def dtype(self):
            return self._owner.compute_dtype

        @property
        def device(self):
            return self._owner.run_device

        def __getitem__(self, idx):
            if isinstance(idx, torch.Tensor):
                return self._owner.forward(idx)
            t_idx = torch.as_tensor(idx, dtype=torch.long)
            return self._owner.forward(t_idx)

    class SafetensorsSlicedEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.store = store
            self.shard_layout = list(shard_layout)
            self.num_embeddings = int(num_embeddings)
            self.embedding_dim = int(embedding_dim)
            self.compute_dtype = compute_dtype
            self.run_device = run_device
            self._cache_ids_np: Optional[np.ndarray] = None
            self._cache_vecs: Optional[torch.Tensor] = None
            self._weight_proxy = _SlicedWeightProxy(self)
            self.total_unique_fetched: int = 0
            if preloaded_ids is not None:
                self.preload_rows(preloaded_ids)

        @property
        def weight(self):
            return self._weight_proxy

        def preload_rows(self, row_ids: Sequence[int]) -> None:
            uniq, vecs = self.store.fetch_rows_sharded(
                self.shard_layout,
                row_ids,
                embedding_dim=self.embedding_dim,
                cast_dtype=self.compute_dtype,
                evict_after=True,
            )
            self._cache_ids_np = uniq
            self._cache_vecs = vecs.to(self.run_device)
            self.total_unique_fetched += int(uniq.size)

        def clear_cache(self) -> None:
            self._cache_ids_np = None
            self._cache_vecs = None

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            orig_shape = input_ids.shape
            flat_cpu = input_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).numpy()

            # Fast path if all requested rows are already in the active preloaded cache
            if self._cache_ids_np is not None and self._cache_vecs is not None and flat_cpu.size > 0:
                pos = np.searchsorted(self._cache_ids_np, flat_cpu)
                in_bounds = pos < self._cache_ids_np.size
                hit = np.zeros_like(in_bounds)
                hit[in_bounds] = self._cache_ids_np[pos[in_bounds]] == flat_cpu[in_bounds]
                if bool(np.all(hit)):
                    pos_t = torch.from_numpy(pos).to(self._cache_vecs.device, dtype=torch.long)
                    out = self._cache_vecs.index_select(0, pos_t)
                    return out.view(*orig_shape, self.embedding_dim).to(input_ids.device)

            # On-demand get_slice path (handles both monolithic and 128-shard Layer-1 Engram)
            uniq, vecs = self.store.fetch_rows_sharded(
                self.shard_layout,
                flat_cpu,
                embedding_dim=self.embedding_dim,
                cast_dtype=self.compute_dtype,
                evict_after=True,
            )
            if q8_0_rows and vecs.numel() > 0:
                vecs = fake_quant_q8_0_blk32_tensor(vecs)
            self.total_unique_fetched += int(uniq.size)
            pos = np.searchsorted(uniq, flat_cpu)
            pos_t = torch.from_numpy(pos).to(dtype=torch.long)
            out = vecs.index_select(0, pos_t).view(*orig_shape, self.embedding_dim)
            return out.to(self.run_device)

    return SafetensorsSlicedEmbedding()


# ---------------------------------------------------------------------------
# Reference Tokenizer Loader (Strict Reference Priority)
# ---------------------------------------------------------------------------

def load_reference_tokenizer(model_dir: Optional[Path], allow_fallback: bool = False):
    """
    Loads the Qwen4 reference tokenizer (AutoTokenizer with trust_remote_code=True
    from raw_bf16 / refs/qwen4_meta). Rejects accidental fallback unless explicitly enabled.
    """
    if model_dir is not None and model_dir.exists():
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(
                str(model_dir), trust_remote_code=True, use_fast=False
            )
            def _encode(text: str) -> List[int]:
                return list(tok.encode(text, add_special_tokens=False))
            return _encode, f"transformers:{model_dir}"
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"Failed to load reference Qwen4 tokenizer from {model_dir}: {exc}\n"
                    "Refusing silent fallback to avoid Engram hash drift. "
                    "(Pass --allow-fallback-tokenizer only for synthetic testing.)"
                ) from exc

    if not allow_fallback:
        raise RuntimeError(
            "Reference tokenizer directory not provided or missing. "
            "Pass --model-dir /home/marcos/Downloads/qwen4_store/raw_bf16 (or refs/qwen4_meta)."
        )

    def _byte_encode(text: str) -> List[int]:
        return [int(b) + 1 for b in text.encode("utf-8")]
    return _byte_encode, "synthetic-utf8-bytes"


# ---------------------------------------------------------------------------
# Subcommand 1: build-bundle
# ---------------------------------------------------------------------------

def cmd_build_bundle(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    encode_fn, tok_info = load_reference_tokenizer(
        Path(args.model_dir) if args.model_dir else None,
        allow_fallback=args.allow_fallback_tokenizer,
    )

    slices_raw: List[Tuple[str, str, str]] = []
    if not args.no_default_slices:
        slices_raw.extend(DEFAULT_SLICES)

    if args.wikitext_file:
        wt_text = Path(args.wikitext_file).read_text(encoding="utf-8")
        wt_ids = encode_fn(wt_text)
        chunk_len = args.chunk_len
        max_chunks = args.wiki_chunks
        n_chunks = min(max_chunks, len(wt_ids) // chunk_len)
        if n_chunks == 0:
            raise ValueError(
                f"Wikitext file has only {len(wt_ids)} tokens (< chunk_len={chunk_len})"
            )
        wt_chunks: List[Tuple[str, str, List[int]]] = [
            (
                f"wikitext2_c{i:02d}",
                "wikitext2",
                wt_ids[i * chunk_len : (i + 1) * chunk_len],
            )
            for i in range(n_chunks)
        ]
    else:
        wt_chunks = []

    for spec in args.slice or []:
        lhs, fpath = spec.split("=", 1)
        if ":" in lhs:
            sname, sdom = lhs.split(":", 1)
        else:
            sname, sdom = lhs, "ood"
        slices_raw.append((sname.strip(), sdom.strip(), Path(fpath).read_text(encoding="utf-8")))

    all_token_ids: List[int] = []
    slice_meta: List[dict] = []
    eval_pos_cursor = 0
    tok_cursor = 0

    def _append_slice(name: str, domain: str, ids: List[int], text_opt: Optional[str] = None) -> None:
        nonlocal eval_pos_cursor, tok_cursor
        if len(ids) < 2:
            raise ValueError(f"Slice {name!r} has <2 tokens; cannot form next-token targets.")
        if args.max_slice_tokens > 0 and len(ids) > args.max_slice_tokens:
            ids = ids[: args.max_slice_tokens]
        eval_start_in_slice = max(0, args.eval_start_offset)
        n_eval = max(0, (len(ids) - 1) - eval_start_in_slice)
        if n_eval == 0:
            raise ValueError(f"Slice {name!r} too short for eval_start_offset={eval_start_in_slice}")
        all_token_ids.extend(ids)
        entry = {
            "name": name,
            "domain": domain,
            "token_offset": tok_cursor,
            "num_tokens": len(ids),
            "eval_start_in_slice": eval_start_in_slice,
            "eval_offset": eval_pos_cursor,
            "num_eval_positions": n_eval,
        }
        slice_meta.append(entry)
        tok_cursor += len(ids)
        eval_pos_cursor += n_eval
        if text_opt is not None:
            (out_dir / f"slice_{name}.txt").write_text(text_opt, encoding="utf-8")

    for name, domain, text in slices_raw:
        ids = encode_fn(text)
        _append_slice(name, domain, ids, text_opt=text)

    for name, domain, ids in wt_chunks:
        _append_slice(name, domain, ids, text_opt=None)

    arr = np.array(all_token_ids, dtype=np.uint32)
    tok_bin_path = out_dir / "eval_tokens.u32"
    arr.tofile(tok_bin_path)
    bundle_sha = hashlib.sha256(arr.tobytes()).hexdigest()

    targets = np.empty(eval_pos_cursor, dtype=np.uint32)
    for sl in slice_meta:
        t0 = sl["token_offset"]
        es = sl["eval_start_in_slice"]
        e0 = sl["eval_offset"]
        ne = sl["num_eval_positions"]
        targets[e0 : e0 + ne] = arr[t0 + es + 1 : t0 + es + 1 + ne]
    tgt_bin_path = out_dir / "eval_targets.u32"
    targets.tofile(tgt_bin_path)

    manifest = {
        "schema": "q4_kld_bundle_v1",
        "tokenizer": tok_info,
        "vocab_size": args.vocab_size,
        "bundle_sha256": bundle_sha,
        "tokens_file": tok_bin_path.name,
        "targets_file": tgt_bin_path.name,
        "total_tokens": int(len(arr)),
        "total_eval_positions": int(eval_pos_cursor),
        "slices": slice_meta,
    }
    manifest_path = out_dir / "eval_bundle.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    est_fp16_gib = (eval_pos_cursor * args.vocab_size * 2) / (1024 ** 3)
    print(f"Built canonical bundle: {manifest_path}")
    print(f"  Tokenizer       : {tok_info}")
    print(f"  Bundle SHA-256  : {bundle_sha}")
    print(f"  Total tokens    : {len(arr)} ({eval_pos_cursor} eval positions across {len(slice_meta)} slices)")
    print(f"  FP16 cache size : {est_fp16_gib:.3f} GiB per model (V={args.vocab_size})")
    for sl in slice_meta:
        print(
            f"    - {sl['name']:24s} [{sl['domain']:9s}] tokens={sl['num_tokens']:5d} "
            f"eval_pos={sl['num_eval_positions']:5d}"
        )


def load_bundle(bundle_json: Path) -> Tuple[dict, np.ndarray, np.ndarray]:
    manifest = json.loads(bundle_json.read_text(encoding="utf-8"))
    base = bundle_json.parent
    tokens = np.fromfile(base / manifest["tokens_file"], dtype=np.uint32)
    targets = np.fromfile(base / manifest["targets_file"], dtype=np.uint32)
    sha = hashlib.sha256(tokens.tobytes()).hexdigest()
    if sha != manifest["bundle_sha256"]:
        raise ValueError(
            f"Bundle SHA-256 mismatch: file={sha} vs manifest={manifest['bundle_sha256']}"
        )
    return manifest, tokens, targets


# ---------------------------------------------------------------------------
# Subcommand 2: True Layer-Major Safetensors BF16 Streamer (< 3.5 GiB RSS)
# ---------------------------------------------------------------------------

class _DryCaptureStop(Exception):
    """Control-flow sentinel to halt Step-1 dry capture right after the last decoder layer."""


def _set_submodule(root, dotted_path: str, new_mod) -> None:
    parts = dotted_path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _locate_model_components(model) -> Tuple[str, Any, str, Any, List[Tuple[str, Any]]]:
    """
    Resolves (lang_prefix, lang_model, lm_head_prefix, lm_head, final_readout_mods)
    across both multimodal (`Qwen4MoeForConditionalGeneration` -> `model.language_model`)
    and causal-LM (`model`) skeletons.
    """
    lang_prefix = ""
    lang_model = None
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lang_prefix = "model.language_model"
        lang_model = model.model.language_model
    elif hasattr(model, "language_model"):
        lang_prefix = "language_model"
        lang_model = model.language_model
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        lang_prefix = "model"
        lang_model = model.model
    elif hasattr(model, "layers"):
        lang_prefix = ""
        lang_model = model
    else:
        raise RuntimeError(
            f"Could not locate language_model / layers inside {type(model).__name__}"
        )

    lm_head_prefix = "lm_head"
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(lang_model, "lm_head"):
        lm_head = lang_model.lm_head
        lm_head_prefix = f"{lang_prefix}.lm_head" if lang_prefix else "lm_head"
    if lm_head is None:
        raise RuntimeError(f"Could not locate lm_head inside {type(model).__name__}")

    # Final readout modules executed between layers[-1] and lm_head
    # (Qwen4 uses `hyper_connection_mixer` with NO extra final RMSNorm; other LLMs use `norm`)
    final_mods: List[Tuple[str, Any]] = []
    for attr in ("hyper_connection_mixer", "norm", "final_layernorm"):
        m = getattr(lang_model, attr, None)
        if m is not None:
            pref = f"{lang_prefix}.{attr}" if lang_prefix else attr
            final_mods.append((pref, m))

    return lang_prefix, lang_model, lm_head_prefix, lm_head, final_mods


def _materialize_nonpersistent_buffers(mod, config_candidates: Sequence[Any], device, layer_idx: Optional[int] = None) -> None:
    """
    Ensures non-persistent buffers (like `rotary_emb.inv_freq` or PLE hash tables) that
    were constructed under `torch.device('meta')` and are NOT in safetensors get exact
    CPU values without allocating giant weight tables.
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    # 1) Fast path for HuggingFace RotaryEmbedding (has rope_init_fn)
    if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
        if mod.inv_freq.device.type == "meta":
            cfg = getattr(mod, "config", None) or (config_candidates[0] if config_candidates else None)
            res = mod.rope_init_fn(cfg, device="cpu")
            inv_freq = res[0] if isinstance(res, tuple) else res
            mod.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
            if isinstance(res, tuple) and len(res) > 1 and hasattr(mod, "attention_scaling"):
                mod.attention_scaling = res[1]
            return

    # 2) Check if any buffer on this module is still on `meta`
    meta_bufs = [name for name, buf in mod.named_buffers(recurse=False) if buf is not None and buf.device.type == "meta"]
    if not meta_bufs:
        return

    # Re-instantiate this small submodule with giant nn.Embedding patched to meta so ONLY
    # non-persistent buffers (e.g. PLE n-gram prime/offset tables) materialize cleanly on CPU.
    orig_emb_init = nn.Embedding.__init__

    def _safe_emb_init(self_emb, num_embeddings, embedding_dim, *a, **kw):
        if int(num_embeddings) >= 100_000:
            kw["device"] = "meta"
        return orig_emb_init(self_emb, num_embeddings, embedding_dim, *a, **kw)

    nn.Embedding.__init__ = _safe_emb_init  # type: ignore
    fresh = None
    try:
        cls = type(mod)
        for cfg in config_candidates:
            if cfg is None:
                continue
            attempts = [
                lambda c=cfg: cls(c),
                lambda c=cfg: cls(config=c),
            ]
            if layer_idx is not None:
                attempts.extend([
                    lambda c=cfg, li=layer_idx: cls(c, li),
                    lambda c=cfg, li=layer_idx: cls(config=c, layer_idx=li),
                ])
            for fn in attempts:
                try:
                    fresh = fn()
                    break
                except Exception:
                    continue
            if fresh is not None:
                break
    finally:
        nn.Embedding.__init__ = orig_emb_init  # type: ignore

    if fresh is not None:
        fresh_bufs = dict(fresh.named_buffers(recurse=False))
        for bname in meta_bufs:
            if bname in fresh_bufs and fresh_bufs[bname].device.type != "meta":
                mod.register_buffer(bname, fresh_bufs[bname].to(device), persistent=False)


def _attach_layer_act_quant_hooks(layer, recipe: Optional[HybridRecipe]) -> List[Any]:
    """Attach temporary activation fake-quant pre-hooks on a single resident layer."""
    if recipe is None or (recipe.act_quant == "none" and recipe.expert_act_quant == "none"):
        return []
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    handles: List[Any] = []
    for sub_name, sub_mod in layer.named_modules():
        low = sub_name.lower()
        if isinstance(sub_mod, nn.Linear):
            is_routed = ("expert" in low) and ("shared" not in low)
            fmt = recipe.expert_act_quant if (is_routed and recipe.expert_act_quant != "none") else recipe.act_quant
            if fmt and fmt != "none":
                def _make_lin_hook(act_fmt: str):
                    def _pre(_m, inp):
                        if not inp or not torch.is_tensor(inp[0]):
                            return inp
                        return (fake_quant_activation(inp[0], act_fmt),) + inp[1:]
                    return _pre
                handles.append(sub_mod.register_forward_pre_hook(_make_lin_hook(fmt)))
        else:
            fused_3d = any(
                p.ndim == 3 and any(k in pn.lower() for k in ("gate_up", "down", "w1", "w2", "w3"))
                for pn, p in sub_mod.named_parameters(recurse=False)
            )
            if fused_3d:
                fmt = recipe.expert_act_quant if recipe.expert_act_quant != "none" else recipe.act_quant
                if fmt and fmt != "none":
                    def _make_moe_hook(act_fmt: str):
                        def _pre(_m, inp):
                            if not inp or not torch.is_tensor(inp[0]):
                                return inp
                            return (fake_quant_activation(inp[0], act_fmt),) + inp[1:]
                        return _pre
                    handles.append(sub_mod.register_forward_pre_hook(_make_moe_hook(fmt)))
    return handles


def _load_module_weights_from_store(
    mod,
    mod_prefix: str,
    store: ShardedSafetensorsStore,
    compute_dtype,
    run_device,
    skip_submodules: Optional[Set[str]] = None,
    config_candidates: Sequence[Any] = (),
    layer_idx: Optional[int] = None,
    fake_quant_mode: str = "none",
    nvfp4_two_level: bool = True,
    nvfp4_scale_mode: Optional[str] = None,
    fq_stats: Optional[Dict[str, Tuple[int, int]]] = None,
    int_hybrid_recipe: Optional[HybridRecipe] = None,
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
    clip_diags: Optional[Dict[str, ClipDiagnostics]] = None,
    hybrid_fmt_params: Optional[Dict[str, int]] = None,
) -> Tuple[Set[Path], int]:
    """
    Loads all parameters and persistent buffers of `mod` from `store` using `get_slice`,
    assigns them zero-copy (`assign=True`), and materializes any non-persistent `meta` buffers.
    """
    import torch  # type: ignore

    skip_submodules = skip_submodules or set()
    needed_keys: List[str] = []
    local_to_full: Dict[str, str] = {}

    def _is_skipped(local_name: str) -> bool:
        for sp in skip_submodules:
            if local_name == sp or local_name.startswith(sp + "."):
                return True
        return False

    for pname, _ in mod.named_parameters(recurse=True):
        if _is_skipped(pname):
            continue
        fkey = f"{mod_prefix}.{pname}" if mod_prefix else pname
        if store.has_key(fkey):
            needed_keys.append(fkey)
            local_to_full[pname] = fkey

    for bname, _ in mod.named_buffers(recurse=True):
        if _is_skipped(bname):
            continue
        fkey = f"{mod_prefix}.{bname}" if mod_prefix else bname
        if store.has_key(fkey):
            needed_keys.append(fkey)
            local_to_full[bname] = fkey

    loaded, touched_shards = store.load_tensors(needed_keys, cast_dtype=compute_dtype)

    state_dict = {}
    if int_hybrid_recipe is not None:
        raw_tensors: Dict[str, Any] = {}
        for local_name, fkey in local_to_full.items():
            if fkey in loaded:
                raw_tensors[fkey] = loaded.pop(fkey)
        q_tensors, fmt_params = quantize_layer_tensors(
            layer_id=layer_idx if layer_idx is not None else -1,
            tensors=raw_tensors,
            recipe=int_hybrid_recipe,
            hot_expert_set=hot_expert_set,
            clip_diags=clip_diags,
            strict_coverage=True,
        )
        if hybrid_fmt_params is not None:
            for fn, cnt in fmt_params.items():
                hybrid_fmt_params[fn] = hybrid_fmt_params.get(fn, 0) + cnt
        for local_name, fkey in local_to_full.items():
            if fkey in q_tensors:
                t = q_tensors.pop(fkey)
                if run_device.type != "cpu":
                    t = t.to(run_device, non_blocking=False)
                state_dict[local_name] = t
        del raw_tensors, q_tensors
    else:
        eff_nvfp4_mode = nvfp4_scale_mode if nvfp4_scale_mode is not None else (
            "two-level" if nvfp4_two_level else "unscaled"
        )
        for local_name, fkey in local_to_full.items():
            if fkey in loaded:
                t = loaded.pop(fkey)
                action = classify_tensor_for_fake_quant(fkey, t, fake_quant_mode)
                if action in ("nvfp4_routed", "nvfp4_hc", "nvfp4_dense"):
                    t = fake_quant_nvfp4_tensor(t, scale_mode=eff_nvfp4_mode, in_place=True)
                    if fq_stats is not None:
                        cnt, ne = fq_stats.get(action, (0, 0))
                        fq_stats[action] = (cnt + 1, ne + int(t.numel()))
                elif action in ("q8_0_lm_head", "q8_0_hc", "q8_0_shared"):
                    t = fake_quant_q8_0_blk32_tensor(t, in_place=True)
                    if fq_stats is not None:
                        cnt, ne = fq_stats.get(action, (0, 0))
                        fq_stats[action] = (cnt + 1, ne + int(t.numel()))
                if run_device.type != "cpu":
                    t = t.to(run_device, non_blocking=False)
                state_dict[local_name] = t

    mod.load_state_dict(state_dict, strict=False, assign=True)
    del state_dict, loaded

    # Materialize any non-persistent buffers still on `meta` (e.g. inv_freq / PLE hash buffers)
    for sub_name, sub_mod in mod.named_modules():
        if _is_skipped(sub_name):
            continue
        _materialize_nonpersistent_buffers(sub_mod, config_candidates, run_device, layer_idx=layer_idx)

    # Verify zero leftover meta parameters (outside skipped giant sliced embeddings)
    leftover = [
        n
        for n, p in mod.named_parameters(recurse=True)
        if not _is_skipped(n) and p.device.type == "meta"
    ]
    if leftover:
        raise RuntimeError(
            f"Module {mod_prefix!r} still has unloaded meta parameters: {leftover[:6]} "
            f"(total {len(leftover)}). Check safetensors key prefix alignment."
        )

    return touched_shards, len(needed_keys)


def _evict_module_to_meta(mod, skip_submodules: Optional[Set[str]] = None) -> None:
    """Frees every parameter and persistent buffer of `mod` back to 0-byte `meta` tensors."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    skip_submodules = skip_submodules or set()
    for sub_name, sub_mod in mod.named_modules():
        if any(sub_name == sp or sub_name.startswith(sp + ".") for sp in skip_submodules):
            if hasattr(sub_mod, "clear_cache"):
                sub_mod.clear_cache()
            continue
        for pname, p in list(sub_mod._parameters.items()):
            if p is not None:
                sub_mod._parameters[pname] = nn.Parameter(
                    torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False
                )
        for bname, b in list(sub_mod._buffers.items()):
            if b is not None and bname in getattr(sub_mod, "_non_persistent_buffers_set", set()):
                continue
            if b is not None:
                sub_mod._buffers[bname] = torch.empty(b.shape, dtype=b.dtype, device="meta")


def _move_tree(obj, device):
    import torch  # type: ignore

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


def _select_slices(manifest: dict, only_slice: Optional[str]) -> List[dict]:
    all_slices = list(manifest["slices"])
    if not only_slice:
        return all_slices
    wanted = [s.strip() for s in only_slice.split(",") if s.strip()]
    known = {sl["name"] for sl in all_slices}
    missing = [w for w in wanted if w not in known]
    if missing:
        raise ValueError(f"Unknown --only-slice name(s): {missing} (available: {sorted(known)})")
    wanted_set = set(wanted)
    return [sl for sl in all_slices if sl["name"] in wanted_set]


def _stream_layer_major_bf16(
    model,
    config_candidates: Sequence[Any],
    store: ShardedSafetensorsStore,
    manifest: dict,
    tokens: np.ndarray,
    out_path: Path,
    dtype_code: int,
    label: str,
    size_gib: float,
    compute_dtype_str: str = "bf16",
    device_str: str = "cpu",
    lm_head_chunk: int = 64,
    engram_slice_threshold: int = 500_000,
    only_slice: Optional[str] = None,
    fake_quant_mode: str = "none",
    nvfp4_scale_mode: str = "two-level",
    int_hybrid_recipe: Optional[HybridRecipe] = None,
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
) -> None:
    """
    Core Layer-Major Safetensors BF16 Streamer.
    Operates on any `meta`-initialized Qwen4MoeForConditionalGeneration / CausalLM skeleton:
      - Step 1: Slices ONLY unique `embed_tokens` rows via `get_slice`, dry-captures exact
                upstream per-layer aux kwargs & Layer-0 entry activations for all slices.
      - Step 2: Streams layers `L = 0..num_layers-1` ONE AT A TIME (~1.56 GiB BF16), wraps
                any giant `nn.Embedding` (Layer-1 Engram 160M rows) in `SafetensorsSlicedEmbedding`,
                runs all eval slices through layer `L`, evicts weights to `meta` + calls
                `POSIX_FADV_DONTNEED` on closed shards.
      - Step 3: Loads `hyper_connection_mixer` / `norm` + `lm_head`, streams chunked logits
                into `.q4logits` (< 65 MiB logit buffer).
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    compute_dtype = torch.bfloat16 if compute_dtype_str == "bf16" else torch.float32
    run_device = torch.device(device_str)
    vocab_size = int(manifest["vocab_size"])
    slices_info = _select_slices(manifest, only_slice)
    num_eval = sum(int(sl["num_eval_positions"]) for sl in slices_info)
    out_np_dtype = np.float16 if dtype_code == DTYPE_FP16 else np.float32
    nvfp4_two_level = (nvfp4_scale_mode == "two-level")
    fq_stats: Dict[str, Tuple[int, int]] = {}
    clip_diags: Dict[str, ClipDiagnostics] = {}
    hybrid_fmt_params: Dict[str, int] = {}

    lang_prefix, lang_model, lm_head_prefix, lm_head, final_mods = _locate_model_components(model)
    layers = lang_model.layers
    num_layers = len(layers)

    m0 = read_linux_mem_mib()
    sl_desc = ",".join(sl["name"] for sl in slices_info) if only_slice else f"ALL({len(slices_info)})"
    if int_hybrid_recipe is not None:
        fq_desc = f"int_hybrid:{int_hybrid_recipe.name}"
    else:
        fq_desc = f"{fake_quant_mode}({nvfp4_scale_mode})" if fake_quant_mode != "none" else "none"
    print(
        f"[bf16-stream] Model skeleton ready: {num_layers} layers | prefix={lang_prefix!r} | "
        f"slices={sl_desc} ({num_eval} pos) | fake_quant={fq_desc} | "
        f"compute={compute_dtype_str} | device={run_device} | "
        f"RSS={m0['rss_mib']:.1f} MiB | SwapFree={m0['swap_free_mib']:.1f} MiB",
        flush=True,
    )

    # Collect per-slice input token tensors (tokens[:-1] predict tokens[1:])
    slice_inputs: List[torch.Tensor] = []
    all_needed_token_ids: List[np.ndarray] = []
    for sl in slices_info:
        t_off = sl["token_offset"]
        n_tok = sl["num_tokens"]
        sl_ids = tokens[t_off : t_off + n_tok - 1].astype(np.int64)
        slice_inputs.append(torch.from_numpy(sl_ids).unsqueeze(0))  # [1, T-1]
        all_needed_token_ids.append(sl_ids)

    unique_tok_ids = np.unique(np.concatenate(all_needed_token_ids))

    # ------------------------------------------------------------------
    # STEP 1: Slice ONLY unique embed_tokens rows + dry-capture Layer-0..N-1 args
    # ------------------------------------------------------------------
    embed_attr = "embed_tokens"
    orig_embed = getattr(lang_model, embed_attr)
    embed_prefix = f"{lang_prefix}.{embed_attr}" if lang_prefix else embed_attr
    embed_layout = store.resolve_embedding_shards(
        embed_prefix,
        expected_rows=orig_embed.num_embeddings,
        expected_dim=orig_embed.embedding_dim,
    )
    if embed_layout is None:
        raise KeyError(f"Expected embedding key {embed_prefix + '.weight'!r} not found in safetensors store")

    sliced_embed = _build_sliced_embedding_module(
        store=store,
        shard_layout=embed_layout,
        num_embeddings=orig_embed.num_embeddings,
        embedding_dim=orig_embed.embedding_dim,
        compute_dtype=compute_dtype,
        run_device=torch.device("cpu"),
        preloaded_ids=unique_tok_ids,
    )
    setattr(lang_model, embed_attr, sliced_embed)

    # Materialize rotary_emb (and any non-layer top-level non-persistent buffers on lang_model)
    for cname, cmod in lang_model.named_children():
        if cname in ("layers", embed_attr) or any(cmod is fm for _, fm in final_mods):
            continue
        _materialize_nonpersistent_buffers(cmod, config_candidates, torch.device("cpu"))

    # Also pre-wrap any giant nn.Embedding outside layers (safety guard)
    giant_global_wrapped: List[str] = []
    for sub_name, sub_mod in list(lang_model.named_modules()):
        if sub_name.startswith("layers.") or sub_name == embed_attr:
            continue
        if isinstance(sub_mod, nn.Embedding) and sub_mod.num_embeddings >= engram_slice_threshold:
            gpref = f"{lang_prefix}.{sub_name}" if lang_prefix else sub_name
            glayout = store.resolve_embedding_shards(
                gpref,
                expected_rows=sub_mod.num_embeddings,
                expected_dim=sub_mod.embedding_dim,
            )
            if glayout is not None:
                _set_submodule(
                    lang_model,
                    sub_name,
                    _build_sliced_embedding_module(
                        store, glayout, sub_mod.num_embeddings, sub_mod.embedding_dim,
                        compute_dtype, torch.device("cpu")
                    ),
                )
                giant_global_wrapped.append(sub_name)

    print(
        f"[bf16-stream] Step 1/3: Sliced {len(unique_tok_ids)} unique embed_tokens rows via get_slice "
        f"(~{len(unique_tok_ids) * orig_embed.embedding_dim * 2 / (1024**2):.2f} MiB vs 970 MiB full).",
        flush=True,
    )

    # Dry-capture exact upstream arguments passed to every layer L=0..num_layers-1 per slice
    slice_hidden: List[torch.Tensor] = []
    slice_layer_aux: List[List[Tuple[tuple, dict]]] = []
    layer_returns_tuple = False

    def _run_dry_capture(ret_tuple: bool) -> Tuple[List[torch.Tensor], List[List[Tuple[tuple, dict]]], bool]:
        orig_fwds = [layer.forward for layer in layers]
        stop_handles = []
        for _, fm in final_mods:
            stop_handles.append(fm.register_forward_pre_hook(lambda _m, _inp: (_ for _ in ()).throw(_DryCaptureStop())))

        cap_hiddens: List[torch.Tensor] = []
        cap_aux_all: List[List[Tuple[tuple, dict]]] = []
        ndim_dropped = False

        try:
            for s_idx, inp_ids in enumerate(slice_inputs):
                cur_init_h: List[Optional[torch.Tensor]] = [None]
                cur_aux: List[Optional[Tuple[tuple, dict]]] = [None] * num_layers
                # Deduplicate identical mask/RoPE tensors across layers within a slice
                tensor_dedup: Dict[int, torch.Tensor] = {}

                def _dedup_cpu(obj):
                    if isinstance(obj, torch.Tensor):
                        oid = id(obj)
                        if oid not in tensor_dedup:
                            tensor_dedup[oid] = obj.detach().cpu()
                        return tensor_dedup[oid]
                    if isinstance(obj, tuple):
                        return tuple(_dedup_cpu(x) for x in obj)
                    if isinstance(obj, list):
                        return [_dedup_cpu(x) for x in obj]
                    if isinstance(obj, dict):
                        return {k: _dedup_cpu(v) for k, v in obj.items()}
                    return obj

                for li in range(num_layers):
                    def _make_stub(idx: int):
                        def _stub(*c_args, **c_kwargs):
                            nonlocal ndim_dropped
                            if c_args:
                                h = c_args[0]
                                r_args = c_args[1:]
                            else:
                                h = c_kwargs["hidden_states"]
                                r_args = ()
                            a_kw = {k: v for k, v in c_kwargs.items() if k != "hidden_states"}
                            if idx == 0:
                                cur_init_h[0] = h.detach().cpu()
                            elif idx == 1 and cur_init_h[0] is not None and h.ndim < cur_init_h[0].ndim:
                                ndim_dropped = True
                                raise _DryCaptureStop()
                            cur_aux[idx] = (_dedup_cpu(r_args), _dedup_cpu(a_kw))
                            return (h,) if ret_tuple else h
                        return _stub
                    layers[li].forward = _make_stub(li)  # type: ignore

                with torch.no_grad():
                    try:
                        # Pass use_cache=False (and pass only args accepted by lang_model.forward)
                        sig = inspect.signature(lang_model.forward)
                        call_kw: Dict[str, Any] = {"input_ids": inp_ids}
                        if "use_cache" in sig.parameters:
                            call_kw["use_cache"] = False
                        lang_model(**call_kw)
                    except _DryCaptureStop:
                        pass

                if ndim_dropped:
                    return [], [], True
                assert cur_init_h[0] is not None, f"Layer 0 was not reached during dry capture on slice {s_idx}"
                cap_hiddens.append(cur_init_h[0])
                cap_aux_all.append([x if x is not None else ((), {}) for x in cur_aux])
        finally:
            for li, fn in enumerate(orig_fwds):
                layers[li].forward = fn  # type: ignore
            for hdl in stop_handles:
                hdl.remove()

        return cap_hiddens, cap_aux_all, False

    slice_hidden, slice_layer_aux, dropped = _run_dry_capture(ret_tuple=False)
    if dropped:
        layer_returns_tuple = True
        slice_hidden, slice_layer_aux, dropped2 = _run_dry_capture(ret_tuple=True)
        if dropped2:
            raise RuntimeError("Could not reconcile decoder layer return convention during dry capture.")

    # Release embed_tokens cache immediately
    sliced_embed.clear_cache()
    setattr(lang_model, embed_attr, orig_embed)
    gc.collect()

    act_mib = sum(h.numel() * h.element_size() for h in slice_hidden) / (1024 ** 2)
    m1 = read_linux_mem_mib()
    print(
        f"[bf16-stream] Step 1/3 done: {len(slice_hidden)} slices captured | "
        f"activations={act_mib:.1f} MiB | hidden_shape[0]={tuple(slice_hidden[0].shape)} | "
        f"RSS={m1['rss_mib']:.1f} MiB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 2: True Layer-Major Streaming Loop (L = 0..num_layers-1)
    # ------------------------------------------------------------------
    t_stream_start = time.perf_counter()
    for li in range(num_layers):
        t_layer = time.perf_counter()
        layer = layers[li]
        layer_prefix = f"{lang_prefix}.layers.{li}" if lang_prefix else f"layers.{li}"

        # Detect and wrap any giant nn.Embedding inside layer L (e.g. L1 Engram 160M rows)
        giant_submodules: Set[str] = set()
        giant_orig_map: Dict[str, Any] = {}
        giant_wrappers: List[Any] = []
        for sub_name, sub_mod in list(layer.named_modules()):
            n_rows, e_dim = None, None
            if isinstance(sub_mod, nn.Embedding) and sub_mod.num_embeddings >= engram_slice_threshold:
                n_rows, e_dim = int(sub_mod.num_embeddings), int(sub_mod.embedding_dim)
            elif (
                len(list(sub_mod.children())) == 0
                and isinstance(getattr(sub_mod, "weight", None), nn.Parameter)
                and sub_mod.weight.ndim == 2
                and int(sub_mod.weight.shape[0]) >= engram_slice_threshold
            ):
                n_rows, e_dim = int(sub_mod.weight.shape[0]), int(sub_mod.weight.shape[1])

            if n_rows is not None and e_dim is not None:
                gpref = f"{layer_prefix}.{sub_name}"
                glayout = store.resolve_embedding_shards(
                    gpref,
                    expected_rows=n_rows,
                    expected_dim=e_dim,
                )
                if glayout is not None:
                    wrapper = _build_sliced_embedding_module(
                        store=store,
                        shard_layout=glayout,
                        num_embeddings=n_rows,
                        embedding_dim=e_dim,
                        compute_dtype=compute_dtype,
                        run_device=run_device,
                        q8_0_rows=(fake_quant_mode in ("all-nvfp4", "tier2a-plus-nvfp4")),
                    )
                    giant_orig_map[sub_name] = sub_mod
                    giant_submodules.add(sub_name)
                    giant_wrappers.append((sub_name, wrapper, len(glayout)))
                    _set_submodule(layer, sub_name, wrapper)

        # Load ONLY Layer L's weights (~1.56 GiB BF16) via get_slice
        touched_shards, n_tensors = _load_module_weights_from_store(
            mod=layer,
            mod_prefix=layer_prefix,
            store=store,
            compute_dtype=compute_dtype,
            run_device=run_device,
            skip_submodules=giant_submodules,
            config_candidates=config_candidates,
            layer_idx=li,
            fake_quant_mode=fake_quant_mode,
            nvfp4_two_level=nvfp4_two_level,
            nvfp4_scale_mode=nvfp4_scale_mode,
            fq_stats=fq_stats,
            int_hybrid_recipe=int_hybrid_recipe,
            hot_expert_set=hot_expert_set,
            clip_diags=clip_diags,
            hybrid_fmt_params=hybrid_fmt_params,
        )

        # Execute ALL slices through Layer L while it is resident
        act_hooks = _attach_layer_act_quant_hooks(layer, int_hybrid_recipe)
        try:
            with torch.no_grad():
                for s_idx in range(len(slice_hidden)):
                    r_args, a_kw = slice_layer_aux[s_idx][li]
                    h_in = slice_hidden[s_idx].to(run_device, dtype=compute_dtype)
                    r_args_d = _move_tree(r_args, run_device)
                    a_kw_d = _move_tree(a_kw, run_device)
                    out = layer(h_in, *r_args_d, **a_kw_d)
                    h_out = out[0] if isinstance(out, tuple) else out
                    slice_hidden[s_idx] = h_out.detach().to("cpu")
                    # Free per-slice layer aux immediately once consumed
                    slice_layer_aux[s_idx][li] = ((), {})
                    del h_in, r_args_d, a_kw_d, out, h_out
        finally:
            for h in act_hooks:
                h.remove()

        # Record any sliced Engram fetches for logging
        engram_note = ""
        if giant_wrappers:
            parts = [
                f"{sn}:{w.total_unique_fetched} rows/{nsh}sh"
                for sn, w, nsh in giant_wrappers
            ]
            engram_note = f" | sliced_embed=[{', '.join(parts)}]"

        # Evict Layer L back to 0-byte meta + restore original giant embedding stub + drop page cache
        _evict_module_to_meta(layer, skip_submodules=giant_submodules)
        for sn, orig_sub in giant_orig_map.items():
            _set_submodule(layer, sn, orig_sub)
        del giant_wrappers, giant_orig_map
        gc.collect()
        if run_device.type == "cuda":
            torch.cuda.empty_cache()
        store.evict_shards(touched_shards)

        ml = read_linux_mem_mib()
        print(
            f"  [L{li:02d}/{num_layers-1:02d}] tensors={n_tensors:3d} | "
            f"{time.perf_counter() - t_layer:5.1f}s (tot {time.perf_counter() - t_stream_start:6.1f}s) | "
            f"RSS={ml['rss_mib']:6.1f} MiB (peak {ml['hwm_mib']:6.1f}) | "
            f"SwapFree={ml['swap_free_mib']:6.1f} MiB{engram_note}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STEP 3: Final Readout (hyper_connection_mixer / norm) + Chunked lm_head
    # ------------------------------------------------------------------
    for fpref, fmod in final_mods:
        touched_f, _ = _load_module_weights_from_store(
            mod=fmod,
            mod_prefix=fpref,
            store=store,
            compute_dtype=compute_dtype,
            run_device=run_device,
            config_candidates=config_candidates,
            fake_quant_mode=fake_quant_mode,
            nvfp4_two_level=nvfp4_two_level,
            nvfp4_scale_mode=nvfp4_scale_mode,
            fq_stats=fq_stats,
            int_hybrid_recipe=int_hybrid_recipe,
            hot_expert_set=hot_expert_set,
            clip_diags=clip_diags,
            hybrid_fmt_params=hybrid_fmt_params,
        )
        with torch.no_grad():
            for s_idx in range(len(slice_hidden)):
                h = slice_hidden[s_idx].to(run_device, dtype=compute_dtype)
                h = fmod(h)
                if isinstance(h, tuple):
                    h = h[0]
                slice_hidden[s_idx] = h.detach().to("cpu")
        _evict_module_to_meta(fmod)
        gc.collect()
        store.evict_shards(touched_f)

    # Load lm_head (~970 MiB BF16) and stream token chunks (default 64 tokens -> ~60 MiB temp logits)
    touched_lm, _ = _load_module_weights_from_store(
        mod=lm_head,
        mod_prefix=lm_head_prefix,
        store=store,
        compute_dtype=compute_dtype,
        run_device=run_device,
        config_candidates=config_candidates,
        fake_quant_mode=fake_quant_mode,
        nvfp4_two_level=nvfp4_two_level,
        nvfp4_scale_mode=nvfp4_scale_mode,
        fq_stats=fq_stats,
        int_hybrid_recipe=int_hybrid_recipe,
        hot_expert_set=hot_expert_set,
        clip_diags=clip_diags,
        hybrid_fmt_params=hybrid_fmt_params,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        write_q4logits_header(
            fh, dtype_code, vocab_size, num_eval, manifest["bundle_sha256"], label, size_gib
        )
        done = 0
        with torch.no_grad():
            for s_idx, sl in enumerate(slices_info):
                es = sl["eval_start_in_slice"]
                ne = sl["num_eval_positions"]
                h_eval = slice_hidden[s_idx][0, es : es + ne]  # [ne, hidden_dim]
                for c0 in range(0, ne, lm_head_chunk):
                    c1 = min(ne, c0 + lm_head_chunk)
                    hc = h_eval[c0:c1].to(run_device, dtype=compute_dtype)
                    zc = lm_head(hc).to(torch.float32).cpu().numpy()
                    if zc.shape != (c1 - c0, vocab_size):
                        raise RuntimeError(
                            f"lm_head output shape mismatch on {sl['name']}: got {zc.shape}, "
                            f"expected {(c1 - c0, vocab_size)}"
                        )
                    fh.write(zc.astype(out_np_dtype).tobytes())
                    del hc, zc
                slice_hidden[s_idx] = torch.empty(0)
                done += ne

    _evict_module_to_meta(lm_head)
    gc.collect()
    if run_device.type == "cuda":
        torch.cuda.empty_cache()
    store.evict_shards(touched_lm)

    if only_slice:
        sidecar = Path(str(out_path) + ".slices.json")
        sidecar.write_text(
            json.dumps(
                {
                    "bundle_sha256": manifest["bundle_sha256"],
                    "slices": [sl["name"] for sl in slices_info],
                    "num_positions": done,
                    "fake_quant": fake_quant_mode,
                    "nvfp4_scale_mode": nvfp4_scale_mode,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    mf = read_linux_mem_mib()
    swap_delta = m0["swap_free_mib"] - mf["swap_free_mib"]
    if fq_stats:
        stat_str = ", ".join(
            f"{k}:{cnt}t/{ne/1e6:.1f}M" for k, (cnt, ne) in sorted(fq_stats.items())
        )
        print(f"[bf16-stream] Fake-quant summary ({fq_desc}): {stat_str}", flush=True)
    if hybrid_fmt_params:
        h_str = ", ".join(f"{k}:{v/1e6:.1f}M" for k, v in sorted(hybrid_fmt_params.items()))
        print(f"[bf16-stream] INT-hybrid format params ({fq_desc}): {h_str}", flush=True)
        if clip_diags:
            print_clip_diagnostics(clip_diags)
    print(
        f"[bf16-stream] DONE -> {out_path} ({done} pos) | "
        f"Peak RSS (VmHWM)={mf['hwm_mib']:.1f} MiB | SwapDelta={swap_delta:+.1f} MiB",
        flush=True,
    )


def _dump_hf_bf16_layer_major(
    manifest: dict,
    tokens: np.ndarray,
    model_dir: Path,
    out_path: Path,
    dtype_code: int,
    label: str,
    size_gib: float,
    compute_dtype_str: str = "bf16",
    device_str: str = "cpu",
    n_threads: int = 5,
    lm_head_chunk: int = 64,
    engram_slice_threshold: int = 500_000,
    prefer_pread: bool = False,
    use_fadvise: bool = True,
    only_slice: Optional[str] = None,
    fake_quant_mode: str = "none",
    nvfp4_scale_mode: str = "two-level",
    int_hybrid_recipe: Optional[HybridRecipe] = None,
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
) -> None:
    """
    Entrypoint for `--backend hf`: instantiates the Hugging Face Qwen4 skeleton on
    `torch.device('meta')` (0 bytes weight RAM) and runs `_stream_layer_major_bf16`.
    """
    import torch  # type: ignore
    from transformers import AutoConfig  # type: ignore

    if n_threads > 0:
        torch.set_num_threads(n_threads)

    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    text_config = getattr(config, "text_config", config)

    # Try AutoModelForImageTextToText (Qwen4MoeForConditionalGeneration) -> AutoModelForCausalLM -> AutoModel
    auto_classes = []
    for cname in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"):
        try:
            mod_t = __import__("transformers", fromlist=[cname])
            auto_classes.append(getattr(mod_t, cname))
        except (ImportError, AttributeError):
            pass

    model = None
    last_err = None
    with torch.device("meta"):
        for cls in auto_classes:
            try:
                model = cls.from_config(config, trust_remote_code=True)
                break
            except Exception as exc:
                last_err = exc
    if model is None:
        raise RuntimeError(f"Failed to construct meta skeleton from {model_dir}: {last_err}")
    model.eval()

    store = ShardedSafetensorsStore(
        model_dir=model_dir, prefer_pread=prefer_pread, use_fadvise=use_fadvise
    )
    _stream_layer_major_bf16(
        model=model,
        config_candidates=(text_config, config),
        store=store,
        manifest=manifest,
        tokens=tokens,
        out_path=out_path,
        dtype_code=dtype_code,
        label=label,
        size_gib=size_gib,
        compute_dtype_str=compute_dtype_str,
        device_str=device_str,
        lm_head_chunk=lm_head_chunk,
        engram_slice_threshold=engram_slice_threshold,
        only_slice=only_slice,
        fake_quant_mode=fake_quant_mode,
        nvfp4_scale_mode=nvfp4_scale_mode,
        int_hybrid_recipe=int_hybrid_recipe,
        hot_expert_set=hot_expert_set,
    )


# ---------------------------------------------------------------------------
# Subcommand 3: Candidate Backends (GGUF / .q4k / Raw)
# ---------------------------------------------------------------------------

def _dump_llama_cpp_python(
    manifest: dict,
    tokens: np.ndarray,
    gguf_path: Path,
    out_path: Path,
    dtype_code: int,
    label: str,
    size_gib: float,
    n_ctx: int,
    n_batch: int,
    n_gpu_layers: int,
    n_threads: int,
    only_slice: Optional[str] = None,
) -> None:
    """
    Uses llama-cpp-python feeding the EXACT uint32 token IDs from eval_bundle.json.
    Guarantees zero tokenizer drift and identical Layer-1 Engram n-gram hashes.
    """
    from llama_cpp import Llama  # type: ignore

    selected = _select_slices(manifest, only_slice)
    vocab_size = int(manifest["vocab_size"])
    num_eval = sum(int(sl["num_eval_positions"]) for sl in selected)
    out_np_dtype = np.float16 if dtype_code == DTYPE_FP16 else np.float32

    print(
        f"[dump-gguf] Loading {gguf_path} (n_ctx={n_ctx}, n_batch={n_batch}, "
        f"ngl={n_gpu_layers}, threads={n_threads}) ..."
    )
    llm = Llama(
        model_path=str(gguf_path),
        n_ctx=n_ctx,
        n_batch=n_batch,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        logits_all=True,
        verbose=False,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        write_q4logits_header(
            fh, dtype_code, vocab_size, num_eval, manifest["bundle_sha256"], label, size_gib
        )
        t0 = time.perf_counter()
        done = 0
        for sl in selected:
            t_off = sl["token_offset"]
            n_tok = sl["num_tokens"]
            es = sl["eval_start_in_slice"]
            ne = sl["num_eval_positions"]
            sl_ids = [int(x) for x in tokens[t_off : t_off + n_tok - 1]]
            if len(sl_ids) > n_ctx:
                raise ValueError(
                    f"Slice {sl['name']} has {len(sl_ids)} eval tokens > n_ctx={n_ctx}; raise --n-ctx."
                )
            llm.reset()
            llm.eval(sl_ids)
            scores = np.asarray(llm.scores[: len(sl_ids)], dtype=np.float32)
            logits_slice = scores[es : es + ne]
            if logits_slice.shape != (ne, vocab_size):
                raise RuntimeError(
                    f"GGUF logit shape mismatch on {sl['name']}: got {logits_slice.shape}, "
                    f"expected {(ne, vocab_size)}"
                )
            fh.write(logits_slice.astype(out_np_dtype).tobytes())
            done += ne
            print(
                f"  slice {sl['name']:24s}: {ne:5d} pos written "
                f"({done}/{num_eval}, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    if only_slice:
        Path(str(out_path) + ".slices.json").write_text(
            json.dumps(
                {
                    "bundle_sha256": manifest["bundle_sha256"],
                    "slices": [sl["name"] for sl in selected],
                    "num_positions": done,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Saved GGUF logits -> {out_path}")


def _dump_q4k_subprocess(
    manifest: dict,
    tokens: np.ndarray,
    out_path: Path,
    dtype_code: int,
    label: str,
    size_gib: float,
    q4k_cmd_template: str,
    raw_logits_dtype: str,
    only_slice: Optional[str] = None,
) -> None:
    selected = _select_slices(manifest, only_slice)
    vocab_size = int(manifest["vocab_size"])
    num_eval = sum(int(sl["num_eval_positions"]) for sl in selected)
    out_np_dtype = np.float16 if dtype_code == DTYPE_FP16 else np.float32
    in_np_dtype = np.float16 if raw_logits_dtype == "fp16" else np.float32

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="q4k_kld_") as tmpdir:
        tmp = Path(tmpdir)
        with open(out_path, "wb") as fh:
            write_q4logits_header(
                fh, dtype_code, vocab_size, num_eval, manifest["bundle_sha256"], label, size_gib
            )
            t0 = time.perf_counter()
            done = 0
            for sl in selected:
                t_off = sl["token_offset"]
                n_tok = sl["num_tokens"]
                es = sl["eval_start_in_slice"]
                ne = sl["num_eval_positions"]
                tok_file = tmp / f"{sl['name']}.u32"
                raw_out = tmp / f"{sl['name']}.logits.bin"
                tokens[t_off : t_off + n_tok].tofile(tok_file)

                tok_csv = ",".join(str(int(x)) for x in tokens[t_off : t_off + n_tok])
                cmd_str = q4k_cmd_template.format(
                    slice_name=sl["name"],
                    tokens_bin=str(tok_file),
                    tokens_csv=tok_csv,
                    logits_out=str(raw_out),
                    num_tokens=n_tok,
                )
                print(f"[dump-q4k] Running: {cmd_str}", flush=True)
                subprocess.run(shlex.split(cmd_str), check=True)

                raw = np.fromfile(raw_out, dtype=in_np_dtype)
                expected_rows_full = n_tok - 1
                if raw.size == expected_rows_full * vocab_size:
                    mat = raw.reshape(expected_rows_full, vocab_size)[es : es + ne]
                elif raw.size == ne * vocab_size:
                    mat = raw.reshape(ne, vocab_size)
                else:
                    raise RuntimeError(
                        f"Engine output {raw_out} has {raw.size} elems; expected "
                        f"{expected_rows_full * vocab_size} or {ne * vocab_size}"
                    )
                fh.write(mat.astype(out_np_dtype).tobytes())
                raw_out.unlink(missing_ok=True)
                done += ne
                print(
                    f"  slice {sl['name']:24s}: {ne:5d} pos written "
                    f"({done}/{num_eval}, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    if only_slice:
        Path(str(out_path) + ".slices.json").write_text(
            json.dumps(
                {
                    "bundle_sha256": manifest["bundle_sha256"],
                    "slices": [sl["name"] for sl in selected],
                    "num_positions": done,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Saved .q4k logits -> {out_path}")


def _import_raw_logits(
    manifest: dict,
    raw_path: Path,
    raw_dtype_str: str,
    out_path: Path,
    dtype_code: int,
    label: str,
    size_gib: float,
    only_slice: Optional[str] = None,
) -> None:
    selected = _select_slices(manifest, only_slice)
    vocab_size = int(manifest["vocab_size"])
    num_eval = sum(int(sl["num_eval_positions"]) for sl in selected)
    in_dt = np.float16 if raw_dtype_str == "fp16" else np.float32
    out_dt = np.float16 if dtype_code == DTYPE_FP16 else np.float32

    mm = np.memmap(raw_path, dtype=in_dt, mode="r", shape=(num_eval, vocab_size))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        write_q4logits_header(
            fh, dtype_code, vocab_size, num_eval, manifest["bundle_sha256"], label, size_gib
        )
        for i in range(num_eval):
            fh.write(np.asarray(mm[i], dtype=out_dt).tobytes())
    if only_slice:
        Path(str(out_path) + ".slices.json").write_text(
            json.dumps(
                {
                    "bundle_sha256": manifest["bundle_sha256"],
                    "slices": [sl["name"] for sl in selected],
                    "num_positions": num_eval,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Wrapped raw logits ({raw_path}) -> {out_path}")


def cmd_dump_bf16(args: argparse.Namespace) -> None:
    manifest, tokens, _ = load_bundle(Path(args.bundle))
    dtype_code = DTYPE_FP32 if args.fp32 else DTYPE_FP16
    out_path = Path(args.out)
    int_hybrid_recipe: Optional[HybridRecipe] = None
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None
    if args.int_hybrid_json:
        int_hybrid_recipe = HybridRecipe(**json.loads(Path(args.int_hybrid_json).read_text(encoding="utf-8")))
    elif args.int_hybrid_recipe:
        int_hybrid_recipe = PRESET_RECIPES[args.int_hybrid_recipe]
    if args.expert_rank:
        hot_expert_set = load_hot_experts(args.expert_rank, args.hot_expert_k)
    if args.backend == "hf":
        if args.device_map:
            print(
                f"[bf16-stream] Note: --device-map={args.device_map!r} ignored; "
                f"using layer-major safetensors streamer on --device={args.device!r}."
            )
        _dump_hf_bf16_layer_major(
            manifest=manifest,
            tokens=tokens,
            model_dir=Path(args.model_dir),
            out_path=out_path,
            dtype_code=dtype_code,
            label=args.label,
            size_gib=args.size_gib,
            compute_dtype_str=args.compute_dtype,
            device_str=args.device,
            n_threads=args.n_threads,
            lm_head_chunk=args.lm_head_chunk,
            engram_slice_threshold=args.engram_slice_threshold,
            prefer_pread=args.pread_slicing,
            use_fadvise=not args.no_fadvise,
            only_slice=args.only_slice,
            fake_quant_mode=args.fake_quant,
            nvfp4_scale_mode=args.nvfp4_scale_mode,
            int_hybrid_recipe=int_hybrid_recipe,
            hot_expert_set=hot_expert_set,
        )
    elif args.backend == "gguf":
        _dump_llama_cpp_python(
            manifest,
            tokens,
            Path(args.gguf),
            out_path,
            dtype_code,
            label=args.label,
            size_gib=args.size_gib,
            n_ctx=args.n_ctx,
            n_batch=args.n_batch,
            n_gpu_layers=args.n_gpu_layers,
            n_threads=args.n_threads,
            only_slice=args.only_slice,
        )
    elif args.backend == "raw":
        _import_raw_logits(
            manifest,
            Path(args.raw_logits),
            args.raw_dtype,
            out_path,
            dtype_code,
            label=args.label,
            size_gib=args.size_gib,
            only_slice=args.only_slice,
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend}")


def cmd_dump_candidate(args: argparse.Namespace) -> None:
    manifest, tokens, _ = load_bundle(Path(args.bundle))
    dtype_code = DTYPE_FP32 if args.fp32 else DTYPE_FP16
    out_path = Path(args.out)

    if args.backend == "gguf":
        _dump_llama_cpp_python(
            manifest,
            tokens,
            Path(args.gguf),
            out_path,
            dtype_code,
            label=args.label,
            size_gib=args.size_gib,
            n_ctx=args.n_ctx,
            n_batch=args.n_batch,
            n_gpu_layers=args.n_gpu_layers,
            n_threads=args.n_threads,
            only_slice=args.only_slice,
        )
    elif args.backend == "q4k":
        if (
            args.q4k_cmd
            and "uniform" in args.label.lower()
            and "--uniform-4p5" not in args.q4k_cmd
        ):
            print(
                "[WARN] --label mentions 'uniform' but --q4k-cmd does not include '--uniform-4p5'; "
                "qwen4_decode defaults to Hybrid 4.5/3.5-bpw unless --uniform-4p5 is passed!",
                file=sys.stderr,
                flush=True,
            )
        _dump_q4k_subprocess(
            manifest,
            tokens,
            out_path,
            dtype_code,
            label=args.label,
            size_gib=args.size_gib,
            q4k_cmd_template=args.q4k_cmd,
            raw_logits_dtype=args.raw_dtype,
            only_slice=args.only_slice,
        )
    elif args.backend == "raw":
        _import_raw_logits(
            manifest,
            Path(args.raw_logits),
            args.raw_dtype,
            out_path,
            dtype_code,
            label=args.label,
            size_gib=args.size_gib,
            only_slice=args.only_slice,
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend}")


# ---------------------------------------------------------------------------
# Subcommand 4: Exact Streaming KLD / Top-1 / ΔP / PPL Comparator (FP64)
# ---------------------------------------------------------------------------

def _log_softmax_fp64(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    z64 = z.astype(np.float64, copy=False)
    top1 = int(np.argmax(z64))
    z_max = float(z64[top1])
    shifted = z64 - z_max
    exp_s = np.exp(shifted)
    sum_exp = float(np.sum(exp_s))
    lse = math.log(sum_exp)
    log_p = shifted - lse
    p = exp_s / sum_exp
    return log_p, p, top1


def _build_row_index_map(
    manifest: dict,
    selected_slices: Sequence[dict],
    q4logits_path: Path,
    q4logits_num_pos: int,
) -> np.ndarray:
    """
    Maps each position `0..sum(selected_ne)-1` to its row index inside a `.q4logits` file.
    Works seamlessly whether the `.q4logits` file holds the FULL bundle or ONLY the
    selected `--only-slice` subset!
    """
    total_bundle = int(manifest["total_eval_positions"])
    selected_total = sum(int(sl["num_eval_positions"]) for sl in selected_slices)
    sel_names = [sl["name"] for sl in selected_slices]

    if q4logits_num_pos == total_bundle:
        rows: List[int] = []
        for sl in selected_slices:
            e0 = int(sl["eval_offset"])
            ne = int(sl["num_eval_positions"])
            rows.extend(range(e0, e0 + ne))
        return np.array(rows, dtype=np.int64)

    if q4logits_num_pos == selected_total:
        sidecar = Path(str(q4logits_path) + ".slices.json")
        if sidecar.exists():
            sc = json.loads(sidecar.read_text(encoding="utf-8"))
            if sc.get("slices") != sel_names:
                raise ValueError(
                    f"{q4logits_path}: sidecar slices {sc.get('slices')} != requested {sel_names}"
                )
        return np.arange(selected_total, dtype=np.int64)

    raise ValueError(
        f"{q4logits_path}: has {q4logits_num_pos} positions, which matches neither full bundle "
        f"({total_bundle}) nor selected slices {sel_names} ({selected_total}). "
        "Pass matching --only-slice <name> to compare."
    )


def evaluate_candidate_vs_ref(
    manifest: dict,
    targets: np.ndarray,
    ref_mm: np.memmap,
    cand_mm: np.memmap,
    selected_slices: Optional[Sequence[dict]] = None,
    ref_row_map: Optional[np.ndarray] = None,
    cand_row_map: Optional[np.ndarray] = None,
) -> dict:
    slices_eval = list(selected_slices) if selected_slices is not None else list(manifest["slices"])
    n_pos = sum(int(sl["num_eval_positions"]) for sl in slices_eval)

    # Target indices in the full bundle's targets array
    tgt_idx_list: List[int] = []
    for sl in slices_eval:
        e0 = int(sl["eval_offset"])
        ne = int(sl["num_eval_positions"])
        tgt_idx_list.extend(range(e0, e0 + ne))
    tgt_idx = np.array(tgt_idx_list, dtype=np.int64)
    r_map = ref_row_map if ref_row_map is not None else tgt_idx
    c_map = cand_row_map if cand_row_map is not None else tgt_idx

    kld_arr = np.empty(n_pos, dtype=np.float64)
    dp_arr = np.empty(n_pos, dtype=np.float64)
    top1_match = np.empty(n_pos, dtype=np.bool_)
    cos_arr = np.empty(n_pos, dtype=np.float64)
    nll_ref_arr = np.empty(n_pos, dtype=np.float64)
    nll_cand_arr = np.empty(n_pos, dtype=np.float64)

    for i in range(n_pos):
        zr = ref_mm[int(r_map[i])]
        zc = cand_mm[int(c_map[i])]
        log_p, p, top_r = _log_softmax_fp64(zr)
        log_q, q, top_c = _log_softmax_fp64(zc)

        kl = float(np.sum(p * (log_p - log_q)))
        kld_arr[i] = max(0.0, kl)
        top1_match[i] = (top_r == top_c)

        tgt = int(targets[int(tgt_idx[i])])
        dp_arr[i] = float(q[tgt] - p[tgt])
        nll_ref_arr[i] = float(-log_p[tgt])
        nll_cand_arr[i] = float(-log_q[tgt])

        zr64 = zr.astype(np.float64, copy=False)
        zc64 = zc.astype(np.float64, copy=False)
        denom = math.sqrt(float(np.dot(zr64, zr64)) * float(np.dot(zc64, zc64)))
        cos_arr[i] = (float(np.dot(zr64, zc64)) / denom) if denom > 0.0 else 0.0

    def _summarize(idxs: np.ndarray) -> dict:
        k = kld_arr[idxs]
        dp = dp_arr[idxs]
        t1 = top1_match[idxs]
        cs = cos_arr[idxs]
        nr = nll_ref_arr[idxs]
        nc = nll_cand_arr[idxs]
        n = len(k)
        mean_kld = float(np.mean(k))
        se_kld = float(np.std(k, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        mean_dp = float(np.mean(dp))
        se_dp = float(np.std(dp, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        ppl_ref = math.exp(min(float(np.mean(nr)), 80.0))
        ppl_cand = math.exp(min(float(np.mean(nc)), 80.0))
        return {
            "n_pos": int(n),
            "mean_kld": mean_kld,
            "se_kld": se_kld,
            "p50_kld": float(np.percentile(k, 50)),
            "p95_kld": float(np.percentile(k, 95)),
            "p99_kld": float(np.percentile(k, 99)),
            "max_kld": float(np.max(k)),
            "top1_pct": float(100.0 * np.mean(t1)),
            "mean_dp_pct": float(100.0 * mean_dp),
            "se_dp_pct": float(100.0 * se_dp),
            "p05_dp_pct": float(100.0 * np.percentile(dp, 5)),
            "p50_dp_pct": float(100.0 * np.percentile(dp, 50)),
            "p95_dp_pct": float(100.0 * np.percentile(dp, 95)),
            "mean_cos": float(np.mean(cs)),
            "ppl_ref": ppl_ref,
            "ppl_cand": ppl_cand,
            "delta_ppl": ppl_cand - ppl_ref,
        }

    per_slice: Dict[str, dict] = {}
    domain_indices: Dict[str, List[int]] = {}
    local_cursor = 0
    for sl in slices_eval:
        ne = int(sl["num_eval_positions"])
        idxs = np.arange(local_cursor, local_cursor + ne, dtype=np.int64)
        local_cursor += ne
        per_slice[sl["name"]] = {"domain": sl["domain"], **_summarize(idxs)}
        domain_indices.setdefault(sl["domain"], []).extend(idxs.tolist())

    per_domain: Dict[str, dict] = {
        dom: _summarize(np.array(ix, dtype=np.int64))
        for dom, ix in domain_indices.items()
    }
    overall = _summarize(np.arange(n_pos, dtype=np.int64))

    hq3_indist_ok = (
        per_domain["in_dist"]["mean_kld"] <= HQ3_LIMIT_INDIST
        if "in_dist" in per_domain
        else True
    )
    hq3_ood_ok = (
        per_domain["ood"]["mean_kld"] <= HQ3_LIMIT_OOD
        if "ood" in per_domain
        else True
    )
    hq3_pass = bool(hq3_indist_ok and hq3_ood_ok)

    return {
        "overall": overall,
        "per_domain": per_domain,
        "per_slice": per_slice,
        "hq3_gate": {
            "in_dist_limit": HQ3_LIMIT_INDIST,
            "ood_limit": HQ3_LIMIT_OOD,
            "in_dist_pass": hq3_indist_ok,
            "ood_pass": hq3_ood_ok,
            "overall_pass": hq3_pass,
        },
    }


def _parse_candidate_spec(spec: str) -> Tuple[Optional[str], Path, Optional[float]]:
    label_override: Optional[str] = None
    size_override: Optional[float] = None
    body = spec
    if "=" in body:
        label_override, body = body.split("=", 1)
        label_override = label_override.strip()
    if ":" in body:
        maybe_path, maybe_sz = body.rsplit(":", 1)
        try:
            size_override = float(maybe_sz)
            body = maybe_path
        except ValueError:
            pass
    return label_override, Path(body), size_override


def cmd_compare(args: argparse.Namespace) -> None:
    manifest, _, targets = load_bundle(Path(args.bundle))
    selected_slices = _select_slices(manifest, getattr(args, "only_slice", None))
    eval_total_pos = sum(int(sl["num_eval_positions"]) for sl in selected_slices)

    ref_path = Path(args.ref)
    ref_meta, ref_mm = open_q4logits_memmap(ref_path)
    if ref_meta["bundle_sha256"] != manifest["bundle_sha256"]:
        raise ValueError("Reference .q4logits bundle_sha256 does not match eval_bundle.json")
    ref_row_map = _build_row_index_map(manifest, selected_slices, ref_path, ref_meta["num_positions"])

    results: List[dict] = []
    for spec in args.candidate:
        lbl_ovr, cpath, sz_ovr = _parse_candidate_spec(spec)
        cmeta, cmm = open_q4logits_memmap(cpath)
        if cmeta["bundle_sha256"] != manifest["bundle_sha256"]:
            raise ValueError(f"{cpath}: bundle_sha256 mismatch vs eval_bundle.json")
        if cmeta["vocab_size"] != ref_meta["vocab_size"]:
            raise ValueError(f"{cpath}: vocab_size mismatch")
        cand_row_map = _build_row_index_map(manifest, selected_slices, cpath, cmeta["num_positions"])

        t0 = time.perf_counter()
        metrics = evaluate_candidate_vs_ref(
            manifest,
            targets,
            ref_mm,
            cmm,
            selected_slices=selected_slices,
            ref_row_map=ref_row_map,
            cand_row_map=cand_row_map,
        )
        elapsed = time.perf_counter() - t0
        results.append(
            {
                "label": lbl_ovr or cmeta["label"] or cpath.stem,
                "path": str(cpath),
                "size_gib": sz_ovr if sz_ovr is not None else cmeta["size_gib"],
                "elapsed_sec": round(elapsed, 2),
                **metrics,
            }
        )

    base_res: Optional[dict] = None
    if args.baseline:
        for r in results:
            if r["label"] == args.baseline:
                base_res = r
                break
    if base_res is None and results:
        base_res = results[0]

    sl_tag = f", slices={args.only_slice}" if getattr(args, "only_slice", None) else ""
    print(
        f"\n=== OVERALL KLD COMPARISON vs. BF16 REF ({ref_meta['label']}, "
        f"N={eval_total_pos} pos{sl_tag}) ===\n"
    )
    hdr = (
        "| Candidate | Trunk GiB | Mean KLD ± SE | p50 | p95 | p99 | Max | "
        "Top-1 % | Mean ΔP % | ΔKLD vs Base | ΔKLD/GiB | HQ-3 |"
    )
    sep = (
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | :---: |"
    )
    print(hdr)
    print(sep)

    for r in results:
        ov = r["overall"]
        sz = r["size_gib"]
        sz_s = f"{sz:.2f}" if sz > 0 else "—"
        if base_res is not None and r is not base_res:
            dkld = ov["mean_kld"] - base_res["overall"]["mean_kld"]
            dkld_s = f"{dkld:+.5f}"
            if sz > 0 and base_res["size_gib"] > 0 and abs(sz - base_res["size_gib"]) > 1e-6:
                per_gib = dkld / (sz - base_res["size_gib"])
                pg_s = f"{per_gib:+.5f}"
            else:
                pg_s = "—"
        else:
            dkld_s = "base"
            pg_s = "—"
        hq3_s = "PASS" if r["hq3_gate"]["overall_pass"] else "FAIL"
        print(
            f"| **{r['label']}** | {sz_s} | "
            f"{ov['mean_kld']:.5f} ± {ov['se_kld']:.5f} | "
            f"{ov['p50_kld']:.5f} | {ov['p95_kld']:.5f} | {ov['p99_kld']:.5f} | {ov['max_kld']:.4f} | "
            f"{ov['top1_pct']:.2f}% | {ov['mean_dp_pct']:+.2f}% | "
            f"{dkld_s} | {pg_s} | {hq3_s} |"
        )

    domains = sorted({d for r in results for d in r["per_domain"].keys()})
    print("\n=== PER-DOMAIN KLD (Mean / p99 / Top-1%) ===\n")
    d_hdr = "| Candidate | " + " | ".join(domains) + " |"
    d_sep = "| :--- | " + " | ".join(["---:" for _ in domains]) + " |"
    print(d_hdr)
    print(d_sep)
    for r in results:
        cells = []
        for dom in domains:
            m = r["per_domain"].get(dom)
            if m is None:
                cells.append("—")
            else:
                cells.append(f"{m['mean_kld']:.4f} / {m['p99_kld']:.3f} / {m['top1_pct']:.1f}%")
        print(f"| **{r['label']}** | " + " | ".join(cells) + " |")

    slice_names = [sl["name"] for sl in selected_slices]
    print("\n=== PER-SLICE MEAN KLD / p99 KLD ===\n")
    s_hdr = "| Slice (Domain) | " + " | ".join(r["label"] for r in results) + " |"
    s_sep = "| :--- | " + " | ".join(["---:" for _ in results]) + " |"
    print(s_hdr)
    print(s_sep)
    for sname in slice_names:
        dom = results[0]["per_slice"][sname]["domain"] if results else ""
        cells = []
        for r in results:
            m = r["per_slice"][sname]
            cells.append(f"{m['mean_kld']:.4f} (p99 {m['p99_kld']:.3f})")
        print(f"| `{sname}` ({dom}) | " + " | ".join(cells) + " |")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bundle": str(args.bundle),
            "bundle_sha256": manifest["bundle_sha256"],
            "reference": ref_meta["label"],
            "baseline": base_res["label"] if base_res else None,
            "candidates": results,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {out_json}")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "candidate", "size_gib", "slice", "domain", "n_pos",
            "mean_kld", "se_kld", "p50_kld", "p95_kld", "p99_kld", "max_kld",
            "top1_pct", "mean_dp_pct", "p05_dp_pct", "p50_dp_pct", "p95_dp_pct",
            "mean_cos", "ppl_ref", "ppl_cand", "delta_ppl",
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in results:
                for sname, m in r["per_slice"].items():
                    w.writerow({
                        "candidate": r["label"],
                        "size_gib": r["size_gib"],
                        "slice": sname,
                        "domain": m["domain"],
                        "n_pos": m["n_pos"],
                        "mean_kld": round(m["mean_kld"], 6),
                        "se_kld": round(m["se_kld"], 6),
                        "p50_kld": round(m["p50_kld"], 6),
                        "p95_kld": round(m["p95_kld"], 6),
                        "p99_kld": round(m["p99_kld"], 6),
                        "max_kld": round(m["max_kld"], 6),
                        "top1_pct": round(m["top1_pct"], 3),
                        "mean_dp_pct": round(m["mean_dp_pct"], 4),
                        "p05_dp_pct": round(m["p05_dp_pct"], 4),
                        "p50_dp_pct": round(m["p50_dp_pct"], 4),
                        "p95_dp_pct": round(m["p95_dp_pct"], 4),
                        "mean_cos": round(m["mean_cos"], 6),
                        "ppl_ref": round(m["ppl_ref"], 4),
                        "ppl_cand": round(m["ppl_cand"], 4),
                        "delta_ppl": round(m["delta_ppl"], 4),
                    })
        print(f"Saved CSV report  -> {out_csv}")


# ---------------------------------------------------------------------------
# Built-in End-to-End Self-Test (Sharded Safetensors Layer-Major BF16 + KLD)
# ---------------------------------------------------------------------------

def _write_safetensors_file(path: Path, tensors: Dict[str, Any]) -> None:
    """Minimal valid safetensors v1 writer for self-testing sharded BF16 streaming."""
    import torch  # type: ignore

    dtype_map = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.int64: "I64",
    }
    header: Dict[str, Any] = {}
    payloads: List[bytes] = []
    offset = 0
    for name, t in tensors.items():
        tc = t.detach().cpu().contiguous()
        raw = bytes(tc.view(torch.uint8).numpy().tobytes())
        header[name] = {
            "dtype": dtype_map[tc.dtype],
            "shape": list(tc.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)


def cmd_self_test(_args: argparse.Namespace) -> None:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    test_vocab = 512
    hidden_dim = 64
    engram_rows = 4096  # Small in test, threshold set to 2048 so sliced Engram path runs!

    # Build a 4-layer Qwen4-like mock (4-stream HC, L1 PLE Engram, GDN+QSA masks, final HC readout)
    class MockPLE(nn.Module):
        def __init__(self, rows: int, dim: int):
            super().__init__()
            self.ngram_embedding = nn.Embedding(rows, dim // 2)
            self.proj = nn.Linear(dim // 2, dim, bias=False)
            self.register_buffer("hash_mul", torch.tensor([131, 997], dtype=torch.int64), persistent=False)

        def forward(self, h4: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
            # Deterministic bigram-style hash -> exercises SafetensorsSlicedEmbedding
            prev = torch.nn.functional.pad(input_ids[:, :-1], (1, 0), value=0)
            rids = ((prev * self.hash_mul[0]) ^ (input_ids * self.hash_mul[1])) % self.ngram_embedding.num_embeddings
            e = self.proj(self.ngram_embedding(rids))
            return h4 + e.unsqueeze(2) * 0.1

    class MockDecoderLayer(nn.Module):
        def __init__(self, layer_idx: int, dim: int, e_rows: int):
            super().__init__()
            self.layer_type = "full_attention" if (layer_idx % 4 == 3) else "linear_attention"
            self.ple = MockPLE(e_rows, dim) if layer_idx == 1 else None
            self.proj1 = nn.Linear(dim, dim, bias=False)
            self.proj2 = nn.Linear(dim, dim, bias=False)

        def forward(self, hidden_states, attention_mask=None, input_ids=None):
            x = hidden_states
            if self.ple is not None and input_ids is not None:
                x = self.ple(x, input_ids)
            # Mix streams slightly and apply mask-dependent scale to verify per-layer_type mask capture
            m_scale = 1.0 if attention_mask is None else float(attention_mask.mean().item()) * 0.05 + 1.0
            return x + 0.05 * self.proj2(torch.nn.functional.silu(self.proj1(x))) * m_scale

    class MockHCReadout(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4, dim))

        def forward(self, x4: torch.Tensor) -> torch.Tensor:
            return (x4 * self.weight.view(1, 1, 4, -1)).mean(dim=2)

    class MockLangModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(test_vocab, hidden_dim)
            self.layers = nn.ModuleList([MockDecoderLayer(i, hidden_dim, engram_rows) for i in range(4)])
            self.hyper_connection_mixer = MockHCReadout(hidden_dim)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            x = self.embed_tokens(input_ids)
            h4 = x.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
            masks = {
                "linear_attention": torch.ones((1, input_ids.shape[1]), dtype=torch.float32) * 1.0,
                "full_attention": torch.ones((1, input_ids.shape[1]), dtype=torch.float32) * 2.0,
            }
            for layer in self.layers:
                h4 = layer(h4, attention_mask=masks[layer.layer_type], input_ids=input_ids)
            return self.hyper_connection_mixer(h4)

    class MockQwen4Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = MockLangModel()
            self.lm_head = nn.Linear(hidden_dim, test_vocab, bias=False)

        def forward(self, input_ids: torch.Tensor):
            return self.lm_head(self.model.language_model(input_ids))

    with tempfile.TemporaryDirectory(prefix="q4_kld_selftest_") as td:
        tdir = Path(td)
        b_args = argparse.Namespace(
            out_dir=str(tdir / "bundle"),
            model_dir=None,
            allow_fallback_tokenizer=True,
            no_default_slices=False,
            wikitext_file=None,
            wiki_chunks=4,
            chunk_len=128,
            slice=None,
            max_slice_tokens=64,
            eval_start_offset=0,
            vocab_size=test_vocab,
        )
        cmd_build_bundle(b_args)
        bundle_json = tdir / "bundle" / "eval_bundle.json"
        manifest, tokens, targets = load_bundle(bundle_json)
        n_pos = manifest["total_eval_positions"]

        # 1) Create reference BF16 model and write it across 3 sharded safetensors files
        ref_model = MockQwen4Wrapper().to(torch.bfloat16).eval()
        sd = ref_model.state_dict()
        shard_dir = tdir / "raw_bf16_mock"
        shard_dir.mkdir()
        shard0, shard1, shard2 = {}, {}, {}
        for k, v in sd.items():
            if "ngram_embedding" in k:
                # Split into 8 row-shards matching Qwen4's `ngram_embedding.shard_0..127` layout
                base_k = k[:-7] if k.endswith(".weight") else k
                chunks8 = torch.chunk(v, 8, dim=0)
                for si, ch in enumerate(chunks8):
                    target_dict = shard2 if si >= 4 else shard1
                    target_dict[f"{base_k}.shard_{si}"] = ch.contiguous()
            elif ".layers.2." in k or ".layers.3." in k or "lm_head" in k:
                shard1[k] = v
            else:
                shard0[k] = v
        _write_safetensors_file(shard_dir / "model-00001-of-00003.safetensors", shard0)
        _write_safetensors_file(shard_dir / "model-00002-of-00003.safetensors", shard1)
        _write_safetensors_file(shard_dir / "model-00003-of-00003.safetensors", shard2)
        wmap = {}
        for sname, sdict in [
            ("model-00001-of-00003.safetensors", shard0),
            ("model-00002-of-00003.safetensors", shard1),
            ("model-00003-of-00003.safetensors", shard2),
        ]:
            for k in sdict:
                wmap[k] = sname
        (shard_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}, indent=2), encoding="utf-8"
        )

        # Compute monolithic exact BF16 logits across all slices
        mono_rows = []
        with torch.no_grad():
            for sl in manifest["slices"]:
                t0, nt = sl["token_offset"], sl["num_tokens"]
                inp = torch.from_numpy(tokens[t0 : t0 + nt - 1].astype(np.int64)).unsqueeze(0)
                mono_rows.append(ref_model(inp)[0].to(torch.float32).numpy())
        mono_logits = np.concatenate(mono_rows, axis=0)
        mono_p = tdir / "mono_bf16.q4logits"
        with open(mono_p, "wb") as fh:
            write_q4logits_header(fh, DTYPE_FP32, test_vocab, n_pos, manifest["bundle_sha256"], "Monolithic_BF16", 65.0)
            fh.write(mono_logits.astype(np.float32).tobytes())

        # 2) Run our true layer-major safetensors streamer on a 0-byte meta skeleton!
        with torch.device("meta"):
            meta_model = MockQwen4Wrapper()
        meta_model.eval()
        # Re-materialize MockPLE's non-persistent hash_mul on CPU (simulating _materialize_nonpersistent_buffers)
        meta_model.model.language_model.layers[1].ple.register_buffer(
            "hash_mul", torch.tensor([131, 997], dtype=torch.int64), persistent=False
        )
        store = ShardedSafetensorsStore(shard_dir, prefer_pread=True, use_fadvise=True)
        stream_p = tdir / "stream_bf16.q4logits"
        _stream_layer_major_bf16(
            model=meta_model,
            config_candidates=(),
            store=store,
            manifest=manifest,
            tokens=tokens,
            out_path=stream_p,
            dtype_code=DTYPE_FP32,
            label="Streamed_BF16",
            size_gib=65.0,
            compute_dtype_str="bf16",
            device_str="cpu",
            lm_head_chunk=16,
            engram_slice_threshold=2048,
        )

        _, mm_mono = open_q4logits_memmap(mono_p)
        _, mm_str = open_q4logits_memmap(stream_p)
        max_abs_diff = float(np.max(np.abs(np.asarray(mm_mono) - np.asarray(mm_str))))
        assert max_abs_diff == 0.0, f"Layer-major streamer drift: max_abs_diff={max_abs_diff}"

        # 3) Run KLD comparator against UD-IQ4_XS / Hybrid_q4k synthetic candidates
        def _save_cand(name: str, noise_std: float, gib: float) -> Path:
            p = tdir / f"{name}.q4logits"
            arr = mono_logits + rng.normal(0.0, noise_std, size=mono_logits.shape).astype(np.float32)
            with open(p, "wb") as fh:
                write_q4logits_header(fh, DTYPE_FP16, test_vocab, n_pos, manifest["bundle_sha256"], name, gib)
                fh.write(arr.astype(np.float16).tobytes())
            return p

        iq4_p = _save_cand("UD-IQ4_XS", 0.30, 19.1)
        optc_p = _save_cand("Hybrid_q4k_OptC", 0.34, 17.8)
        u45_p = _save_cand("Uniform_4p5_q4k", 0.24, 19.8)

        c_args = argparse.Namespace(
            bundle=str(bundle_json),
            ref=str(stream_p),
            candidate=[
                f"UD-IQ4_XS={iq4_p}:19.1",
                f"Hybrid_q4k_OptC={optc_p}:17.8",
                f"Uniform_4p5_q4k={u45_p}:19.8",
                f"Monolithic_BF16={mono_p}:65.0",
            ],
            baseline="UD-IQ4_XS",
            out_json=str(tdir / "report.json"),
            out_csv=str(tdir / "slices.csv"),
        )
        cmd_compare(c_args)

        rep = json.loads((tdir / "report.json").read_text(encoding="utf-8"))
        mono_ov = [c for c in rep["candidates"] if c["label"] == "Monolithic_BF16"][0]["overall"]
        assert mono_ov["mean_kld"] < 1e-12 and mono_ov["top1_pct"] == 100.0
        # 4) Verify --only-slice prose + --fake-quant (dense-nvfp4 & all-nvfp4) + mixed full/subset compare
        fq_dense_p = tdir / "fq_dense_prose.q4logits"
        _stream_layer_major_bf16(
            model=meta_model,
            config_candidates=(),
            store=store,
            manifest=manifest,
            tokens=tokens,
            out_path=fq_dense_p,
            dtype_code=DTYPE_FP16,
            label="FQ_Dense_NVFP4",
            size_gib=65.0,
            compute_dtype_str="bf16",
            device_str="cpu",
            lm_head_chunk=16,
            engram_slice_threshold=2048,
            only_slice="prose",
            fake_quant_mode="dense-nvfp4",
            nvfp4_scale_mode="two-level",
        )
        fq_all_p = tdir / "fq_all_prose.q4logits"
        _stream_layer_major_bf16(
            model=meta_model,
            config_candidates=(),
            store=store,
            manifest=manifest,
            tokens=tokens,
            out_path=fq_all_p,
            dtype_code=DTYPE_FP16,
            label="FQ_All_NVFP4",
            size_gib=19.8,
            compute_dtype_str="bf16",
            device_str="cpu",
            lm_head_chunk=16,
            engram_slice_threshold=2048,
            only_slice="prose",
            fake_quant_mode="all-nvfp4",
            nvfp4_scale_mode="two-level",
        )
        # Mix FULL-bundle ref & UD-IQ4_XS (315 pos) with prose-only fake-quant files (63 pos)
        c_sub_args = argparse.Namespace(
            bundle=str(bundle_json),
            ref=str(stream_p),
            candidate=[
                f"UD-IQ4_XS={iq4_p}:19.1",
                f"FQ_Dense_NVFP4={fq_dense_p}:65.0",
                f"FQ_All_NVFP4={fq_all_p}:19.8",
            ],
            baseline="UD-IQ4_XS",
            only_slice="prose",
            out_json=str(tdir / "report_prose.json"),
            out_csv=None,
        )
        cmd_compare(c_sub_args)
        rep_p = json.loads((tdir / "report_prose.json").read_text(encoding="utf-8"))
        fq_ov = [c for c in rep_p["candidates"] if c["label"] == "FQ_All_NVFP4"][0]["overall"]
        assert fq_ov["n_pos"] == 63 and fq_ov["mean_kld"] > 0.0, f"Unexpected fake-quant result: {fq_ov}"

        # Unit check: NVFP4 two-level vs unscaled underflow detection on small weights
        tiny_w = torch.randn(32, 64, dtype=torch.float32) * 0.002
        q_two = fake_quant_nvfp4_tensor(tiny_w, two_level=True)
        q_uns = fake_quant_nvfp4_tensor(tiny_w, two_level=False)
        err_two = float((tiny_w - q_two).pow(2).mean().sqrt())
        err_uns = float((tiny_w - q_uns).pow(2).mean().sqrt())
        assert err_two < 0.2 * err_uns, f"Expected two-level NVFP4 to avoid underflow: {err_two} vs {err_uns}"

        print(
            f"\n[SELF-TEST PASS] Sharded Layer-Major BF16 Streamer max_abs_diff == {max_abs_diff:.6f} "
            "(bit-exact vs. monolithic!), NVFP4/Q8_0 fake-quant ablation, --only-slice mixed compare verified."
        )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified BF16-Reference KLD Benchmark Harness (.q4k vs llama.cpp GGUFs)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. build-bundle
    p_bld = sub.add_parser("build-bundle", help="Freeze canonical reference-tiktoken eval token bundle")
    p_bld.add_argument("--out-dir", required=True, help="Output directory for eval_bundle.json & .u32")
    p_bld.add_argument(
        "--model-dir",
        default="/home/marcos/Downloads/qwen4_store/raw_bf16",
        help="HF Qwen4 directory with reference tokenizer",
    )
    p_bld.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    p_bld.add_argument("--wikitext-file", default=None, help="Optional wiki.test.raw file")
    p_bld.add_argument("--wiki-chunks", type=int, default=8, help="Number of Wikitext-2 chunks (default 8)")
    p_bld.add_argument("--chunk-len", type=int, default=512, help="Tokens per Wikitext-2 chunk (default 512)")
    p_bld.add_argument(
        "--slice",
        action="append",
        help="Extra slice spec: name:domain=/path/to/file.txt (domain: in_dist|ood|wikitext2)",
    )
    p_bld.add_argument("--no-default-slices", action="store_true", help="Omit built-in 5 HQ-3+PT slices")
    p_bld.add_argument("--max-slice-tokens", type=int, default=2048)
    p_bld.add_argument("--eval-start-offset", type=int, default=0)
    p_bld.add_argument("--allow-fallback-tokenizer", action="store_true", help="Debug/synthetic only")
    p_bld.set_defaults(func=cmd_build_bundle)

    # 2. dump-bf16 (True Layer-Major Safetensors Streamer)
    p_ref = sub.add_parser("dump-bf16", help="Stream BF16 reference logits layer-major (< 3.5 GiB RSS)")
    p_ref.add_argument("--bundle", required=True, help="Path to eval_bundle.json")
    p_ref.add_argument("--backend", choices=["hf", "gguf", "raw"], default="hf")
    p_ref.add_argument("--model-dir", default="/home/marcos/Downloads/qwen4_store/raw_bf16")
    p_ref.add_argument("--gguf", default=None, help="BF16 GGUF path (if --backend gguf)")
    p_ref.add_argument("--raw-logits", default=None, help="Pre-dumped flat logits (if --backend raw)")
    p_ref.add_argument("--raw-dtype", choices=["fp16", "fp32"], default="fp32")
    p_ref.add_argument("--device", default="cpu", help="Compute device for active single layer (cpu|cuda)")
    p_ref.add_argument("--compute-dtype", choices=["bf16", "fp32"], default="bf16", help="Active layer weight dtype (default bf16)")
    p_ref.add_argument("--lm-head-chunk", type=int, default=64, help="Tokens per lm_head chunk (default 64 -> ~60 MiB)")
    p_ref.add_argument("--engram-slice-threshold", type=int, default=500000, help="Wrap nn.Embedding >= N rows via get_slice")
    p_ref.add_argument("--pread-slicing", action="store_true", help="Use zero-mmap pread() safetensors slice reader")
    p_ref.add_argument("--no-fadvise", action="store_true", help="Disable POSIX_FADV_DONTNEED shard cache eviction")
    p_ref.add_argument(
        "--only-slice",
        default=None,
        help="Comma-separated slice name(s) to run (e.g. 'prose' for a fast ~35s ablation)",
    )
    p_ref.add_argument(
        "--fake-quant",
        choices=list(FAKE_QUANT_MODES),
        default="none",
        help="In-memory fake quantization ablation: none | routed-nvfp4 | dense-nvfp4 | hc-nvfp4 | all-nvfp4 | tier2a-plus-nvfp4",
    )
    p_ref.add_argument(
        "--nvfp4-scale-mode",
        choices=["two-level", "unscaled", "mse-4o6"],
        default="two-level",
        help="NVFP4 block scale mode: two-level (per-tensor scale + e4m3fn), unscaled (tensor_scale=1.0), or mse-4o6 (9-pt bimodal discrete e4m3fn MSE search)",
    )
    p_ref.add_argument(
        "--int-hybrid-recipe",
        type=str,
        default=None,
        choices=sorted(PRESET_RECIPES.keys()),
        help="Run layer-major INT8/INT4/INT2 hybrid fake-quant instead of raw BF16",
    )
    p_ref.add_argument(
        "--int-hybrid-json",
        type=str,
        default=None,
        help="Path to a single HybridRecipe JSON dict (overrides --int-hybrid-recipe)",
    )
    p_ref.add_argument(
        "--expert-rank",
        type=str,
        default=None,
        help="Optional ert_manifest_option_c_hq3.json or sensitivity ranking JSON",
    )
    p_ref.add_argument(
        "--hot-expert-k",
        type=int,
        default=2304,
        help="Interior hot expert count when --expert-rank is used (e.g. 3696 for Option C-HQ3)",
    )
    p_ref.add_argument("--device-map", default=None, help="Deprecated no-op (kept for CLI backward compatibility)")
    p_ref.add_argument("--n-ctx", type=int, default=2048)
    p_ref.add_argument("--n-batch", type=int, default=512)
    p_ref.add_argument("--n-gpu-layers", type=int, default=0)
    p_ref.add_argument("--n-threads", type=int, default=5)
    p_ref.add_argument("--fp32", action="store_true", help="Store FP32 logits instead of FP16")
    p_ref.add_argument("--label", default="Qwen4-35B-A3B-BF16")
    p_ref.add_argument("--size-gib", type=float, default=65.0)
    p_ref.add_argument("--out", required=True, help="Output .q4logits path")
    p_ref.set_defaults(func=cmd_dump_bf16)

    # 3. dump-candidate
    p_cnd = sub.add_parser("dump-candidate", help="Capture candidate .q4logits (GGUF / .q4k / raw)")
    p_cnd.add_argument("--bundle", required=True, help="Path to eval_bundle.json")
    p_cnd.add_argument("--backend", choices=["gguf", "q4k", "raw"], required=True)
    p_cnd.add_argument("--gguf", default=None, help="GGUF file path (e.g. UD-IQ4_XS)")
    p_cnd.add_argument(
        "--q4k-cmd",
        default=None,
        help="Command template for qwen4_decode using {tokens_bin} and {logits_out} (pass --uniform-4p5 for Uniform-4.5 runs)",
    )
    p_cnd.add_argument("--raw-logits", default=None, help="Flat logits file (if --backend raw)")
    p_cnd.add_argument("--raw-dtype", choices=["fp16", "fp32"], default="fp32")
    p_cnd.add_argument("--n-ctx", type=int, default=2048)
    p_cnd.add_argument("--n-batch", type=int, default=512)
    p_cnd.add_argument("--n-gpu-layers", type=int, default=0)
    p_cnd.add_argument("--n-threads", type=int, default=5)
    p_cnd.add_argument("--fp32", action="store_true", help="Store FP32 logits instead of FP16")
    p_cnd.add_argument(
        "--only-slice",
        default=None,
        help="Comma-separated slice name(s) to run (e.g. 'prose' for a fast ablation)",
    )
    p_cnd.add_argument("--label", required=True, help="Candidate display label")
    p_cnd.add_argument("--size-gib", type=float, default=0.0, help="Resident trunk size in GiB")
    p_cnd.add_argument("--out", required=True, help="Output .q4logits path")
    p_cnd.set_defaults(func=cmd_dump_candidate)

    # 4. compare
    p_cmp = sub.add_parser("compare", help="Compute streaming FP64 Mean/p95/p99 KLD + Top-1 table")
    p_cmp.add_argument("--bundle", required=True, help="Path to eval_bundle.json")
    p_cmp.add_argument("--ref", required=True, help="BF16 reference .q4logits path")
    p_cmp.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="Candidate spec: [Label=]path.q4logits[:size_gib] (repeatable)",
    )
    p_cmp.add_argument("--baseline", default="UD-IQ4_XS", help="Baseline label for ΔKLD & ΔKLD/GiB")
    p_cmp.add_argument(
        "--only-slice",
        default=None,
        help="Compare only specified slice(s) (seamlessly mixes full-bundle and --only-slice .q4logits)",
    )
    p_cmp.add_argument("--out-json", default=None, help="Optional JSON report path")
    p_cmp.add_argument("--out-csv", default=None, help="Optional per-slice CSV path")
    p_cmp.set_defaults(func=cmd_compare)

    # 5. self-test
    p_st = sub.add_parser("self-test", help="Run end-to-end sharded BF16 streamer + KLD verification")
    p_st.set_defaults(func=cmd_self_test)

    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
