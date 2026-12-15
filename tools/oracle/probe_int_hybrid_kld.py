#!/usr/bin/env python3
"""
tools/oracle/probe_int_hybrid_kld.py

Hardened falsification probe for INT-based hybrid quantization (INT8 / INT4 / INT2)
on Qwen4-35B-A3B (or any HF CausalLM / MoE checkpoint):
  1. Single-source-of-truth tier map shared by exact .q4k size/residency calculator
     AND fake-quantization hooks (including --expert-rank).
  2. Strict parameter coverage audit (0 unmatched weights allowed) + runtime forward
     invocation check + exception-safe weight restoration in __exit__.
  3. Hard block on meta tensors / accelerate offload; exports quantize_layer_tensors()
     for low-RAM (~3.5 GiB) layer-major streaming over raw_bf16 safetensors.
  4. SHA-256 model+token cache keys, optional direct scoring against existing
     eval_bundle.json + bf16_ref.q4logits, mandatory R_ctrl_bf16 control check,
     and non-empty InDist/OOD domain gating.
  5. Optional dynamic INT8 activation fake-quantization (global or routed-expert only)
     plus ternary INT2 clipping down to alpha=0.15 with boundary-saturation telemetry.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Qwen4-35B-A3B Architectural Constants & Hardware Caps
# ---------------------------------------------------------------------------

QWEN4_ARCH = {
    "num_layers": 40,
    "experts_per_layer": 256,
    "total_experts": 10_240,
    "h_dim": 2048,
    "i_dim": 512,
    "weights_per_expert_mat": 2048 * 512,          # 1,048,576
    "weights_per_expert": 3 * 2048 * 512,          # 3,145,728
    "boundary_layers": (0, 1, 38, 39),             # 1,024 experts
    "sensitive_interior_layers": (14, 17, 18, 22, 23, 26, 35, 36, 37),  # 2,304 experts
    "flat_interior_layers": (4, 5, 6, 7, 8, 9, 10, 11),                 # 2,048 experts
    "params_hc_mixers": 339_650_000,               # 81 HC mixers
    "params_shared_experts": 40 * 3 * 2048 * 512,  # 125,829,120
    "params_other_dense": 1_312_200_000,           # 30 GDN + 10 QSA + L1 PLE
    "routers_fp16_mib": 40.0,
    "lm_head_q8_mib": 515.3,
    "mtp_head_cap_mib": 650.0,
    "embed_fp16_mib": 970.0,
    "engram_ram_cache_mib": 140.0,
    "vram_cap_mib": 7.984 * 1024.0,                # RX 7600: 8,175.6 MiB
    "ram_cap_mib": 15.55 * 1024.0,                 # DDR4: 15,923.2 MiB
    "vram_kv_runtime_264k_mib": 1220.0,
    "vram_kv_runtime_32k_mib": 580.0,
    "ram_os_reserve_mib": 1400.0,
    "slot_meta_bytes": 4096,
    "page_align": 4096,
}

GATE_INDIST_KLD = 0.055
GATE_OOD_KLD = 0.072
GATE_INDIST_TOP1 = 0.92
GATE_OOD_TOP1 = 0.89
CTRL_BF16_LIVE_MAX_KLD = 1e-5
ORACLE_BF16_NOISE_FLOOR = 0.012  # Measured T-shape/dtype BF16 spread (~0.0065-0.0118)


# ---------------------------------------------------------------------------
# 2. Quantization Formats & Recipes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QuantFormat:
    name: str
    bits: int                 # 16 (bf16), 8, 4, 2
    symmetric: bool           # True = zero-preserving/sym, False = affine [0, 2^b - 1]
    blk_size: int             # 1, 16, or 32
    scale_bytes: int          # scale (+ zp if asymmetric) bytes per block
    scale_dtype: str          # "none" | "fp16" | "e4m3fn"
    int2_levels: int = 3      # 3 => {-1, 0, +1}; 4 => {-1.5, -0.5, +0.5, +1.5}

    @property
    def bpw(self) -> float:
        if self.bits == 16:
            return 16.0
        return self.bits + (8.0 * self.scale_bytes) / self.blk_size

    def matrix_bytes(self, num_weights: int) -> int:
        if self.bits == 16:
            return num_weights * 2
        n_blks = math.ceil(num_weights / self.blk_size)
        code_bytes = math.ceil((n_blks * self.blk_size * self.bits) / 8)
        return code_bytes + n_blks * self.scale_bytes


FORMATS: Dict[str, QuantFormat] = {
    "bf16":               QuantFormat("bf16",               16, True,  1,  0, "none"),
    "int8_sym_b32":       QuantFormat("int8_sym_b32",        8, True, 32,  2, "fp16"),
    "int4_sym_b32":       QuantFormat("int4_sym_b32",        4, True, 32,  2, "fp16"),
    "int4_asym_b32":      QuantFormat("int4_asym_b32",       4, False,32,  4, "fp16"),
    "int4_sym_b16_fp8":   QuantFormat("int4_sym_b16_fp8",    4, True, 16,  1, "e4m3fn"),
    "int2_sym_b32":       QuantFormat("int2_sym_b32",        2, True, 32,  2, "fp16", int2_levels=3),
    "int2_sym4_b32":      QuantFormat("int2_sym4_b32",       2, True, 32,  2, "fp16", int2_levels=4),
    "int2_sym_b16_fp8":   QuantFormat("int2_sym_b16_fp8",    2, True, 16,  1, "e4m3fn", int2_levels=3),
    "int2_asym_b32_fp16": QuantFormat("int2_asym_b32_fp16",  2, False,32,  4, "fp16"),
    "int2_asym_b32_fp8":  QuantFormat("int2_asym_b32_fp8",   2, False,32,  2, "e4m3fn"),
    "int2_asym_b16_fp8":  QuantFormat("int2_asym_b16_fp8",   2, False,16,  2, "e4m3fn"),
}

VALID_ACT_QUANTS = ("none", "int8_sym_b32", "int8_sym_tok")


@dataclass
class HybridRecipe:
    name: str
    description: str
    # Dense / PINNED_STATIC formats
    hc_mixers: str = "int8_sym_b32"
    shared_experts: str = "int8_sym_b32"
    other_dense: str = "int8_sym_b32"
    lm_head: str = "int8_sym_b32"
    # Routed expert tier formats
    boundary_gu: str = "int4_sym_b32"
    boundary_down: str = "int4_sym_b32"
    sensitive_gu: str = "int4_sym_b32"
    sensitive_down: str = "int4_sym_b32"
    cold_gu: str = "int2_sym_b32"
    cold_down: str = "int2_sym_b32"
    # Layer fallback sets (used when --expert-rank is NOT provided)
    sensitive_layers: Tuple[int, ...] = QWEN4_ARCH["sensitive_interior_layers"]
    cold_only_layers: Optional[Tuple[int, ...]] = None
    # Quantization enhancement toggles
    clip_grid: int = 1               # 1 = RTN amax; 18 = sweep [clip_min_alpha..1.00]
    clip_min_alpha: float = 0.15     # Low enough for ternary INT2 optimal scale
    hadamard_blk: int = 0            # 0 = off; 16/32/64 = block-diagonal WHT
    # Activation quantization ("none" | "int8_sym_b32" | "int8_sym_tok")
    act_quant: str = "none"          # Applied to dense + experts if set
    expert_act_quant: str = "none"   # Applied to routed experts only (models AVX2 A8 CPU MoE)

    def is_bf16_control(self) -> bool:
        fmts = (
            self.hc_mixers, self.shared_experts, self.other_dense, self.lm_head,
            self.boundary_gu, self.boundary_down, self.sensitive_gu, self.sensitive_down,
            self.cold_gu, self.cold_down,
        )
        return all(f == "bf16" for f in fmts) and self.act_quant == "none" and self.expert_act_quant == "none"


PRESET_RECIPES: Dict[str, HybridRecipe] = {
    "R_ctrl_bf16": HybridRecipe(
        name="R_ctrl_bf16",
        description="MANDATORY CONTROL: 100% BF16 passthrough (must give KLD ~= 0)",
        hc_mixers="bf16", shared_experts="bf16", other_dense="bf16", lm_head="bf16",
        boundary_gu="bf16", boundary_down="bf16",
        sensitive_gu="bf16", sensitive_down="bf16",
        cold_gu="bf16", cold_down="bf16",
    ),
    "R0_dense8_int4_all": HybridRecipe(
        name="R0_dense8_int4_all",
        description="Weight-only ceiling: Dense8 + all 10,240 experts INT4 (4.5 bpw)",
        cold_gu="int4_sym_b32", cold_down="int4_sym_b32",
    ),
    "R1_dense8_int4_int2_sym": HybridRecipe(
        name="R1_dense8_int4_int2_sym",
        description="Dense8 + boundary/sens INT4 + cold INT2-sym RTN (2.5 bpw)",
        cold_gu="int2_sym_b32", cold_down="int2_sym_b32",
    ),
    "R2_dense8_int4_int2_asym": HybridRecipe(
        name="R2_dense8_int4_int2_asym",
        description="Dense8 + boundary/sens INT4 + cold INT2-asym RTN (3.0 bpw)",
        cold_gu="int2_asym_b32_fp16", cold_down="int2_asym_b32_fp16",
    ),
    "R3_dense8_int2gu_int4down": HybridRecipe(
        name="R3_dense8_int2gu_int4down",
        description="Dense8 + cold gate/up INT2-sym (2.5 bpw), cold down_proj INT4 (4.5 bpw)",
        cold_gu="int2_sym_b32", cold_down="int4_sym_b32",
    ),
    "R4_dense8_int2_flat_only": HybridRecipe(
        name="R4_dense8_int2_flat_only",
        description="Dense8 + INT4 everywhere EXCEPT flat L04-L11 (2,048 experts) INT2-sym",
        cold_only_layers=QWEN4_ARCH["flat_interior_layers"],
        cold_gu="int2_sym_b32", cold_down="int2_sym_b32",
    ),
    "R5_dense8_int2_clip_had": HybridRecipe(
        name="R5_dense8_int2_clip_had",
        description="R1 + MSE clip [0.15..1.00] (18-pt) + block-32 Hadamard rotation",
        cold_gu="int2_sym_b32", cold_down="int2_sym_b32",
        clip_grid=18, clip_min_alpha=0.15, hadamard_blk=32,
    ),
    "R6_dense8_int2gu4d_clip_had": HybridRecipe(
        name="R6_dense8_int2gu4d_clip_had",
        description="R3 + MSE clip [0.15..1.00] (18-pt) + block-32 Hadamard rotation",
        cold_gu="int2_sym_b32", cold_down="int4_sym_b32",
        clip_grid=18, clip_min_alpha=0.15, hadamard_blk=32,
    ),
    "R7_int8_bnd_int4_sens_int2_cold": HybridRecipe(
        name="R7_int8_bnd_int4_sens_int2_cold",
        description="3-tier experts: Dense8 + INT8 boundary + INT4 sens + clipped INT2 cold",
        boundary_gu="int8_sym_b32", boundary_down="int8_sym_b32",
        sensitive_gu="int4_sym_b32", sensitive_down="int4_sym_b32",
        cold_gu="int2_sym_b32", cold_down="int2_sym_b32",
        clip_grid=18, clip_min_alpha=0.15,
    ),
    "R8_dense8_int2_clip_a8_exp": HybridRecipe(
        name="R8_dense8_int2_clip_a8_exp",
        description="R5 + dynamic INT8_b32 activation quant on routed experts (models AVX2 A8)",
        cold_gu="int2_sym_b32", cold_down="int2_sym_b32",
        clip_grid=18, clip_min_alpha=0.15, hadamard_blk=32,
        expert_act_quant="int8_sym_b32",
    ),
}


# ---------------------------------------------------------------------------
# 3. Single-Source-of-Truth Expert Tier Map & Weight Budget Calculator
# ---------------------------------------------------------------------------

def build_expert_tier_map(
    recipe: HybridRecipe,
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
    num_layers: int = QWEN4_ARCH["num_layers"],
    experts_per_layer: int = QWEN4_ARCH["experts_per_layer"],
) -> Tuple[Dict[Tuple[int, int], str], Dict[str, int]]:
    """
    Single source of truth mapping every (layer_id, exp_id) -> 'boundary'|'sensitive'|'cold'.
    Used identically by BOTH compute_weight_budget() and the quantizer.
    """
    bnd_layers = set(QWEN4_ARCH["boundary_layers"])
    cold_only = set(recipe.cold_only_layers) if recipe.cold_only_layers is not None else None
    sens_layers = set(recipe.sensitive_layers)

    tier_map: Dict[Tuple[int, int], str] = {}
    counts = {"boundary": 0, "sensitive": 0, "cold": 0, "hot_set_in_bnd": 0, "hot_set_in_interior": 0}

    for lid in range(num_layers):
        for eid in range(experts_per_layer):
            key = (lid, eid)
            if lid in bnd_layers:
                tier = "boundary"
                if hot_expert_set is not None and key in hot_expert_set:
                    counts["hot_set_in_bnd"] += 1
            elif hot_expert_set is not None:
                if key in hot_expert_set:
                    tier = "sensitive"
                    counts["hot_set_in_interior"] += 1
                else:
                    tier = "cold"
            elif cold_only is not None:
                tier = "cold" if lid in cold_only else "sensitive"
            else:
                tier = "sensitive" if lid in sens_layers else "cold"
            tier_map[key] = tier
            counts[tier] += 1

    return tier_map, counts


def slot_bytes_split(gu_fmt: str, down_fmt: str) -> int:
    f_gu = FORMATS[gu_fmt]
    f_dn = FORMATS[down_fmt]
    w_mat = QWEN4_ARCH["weights_per_expert_mat"]
    raw = 2 * f_gu.matrix_bytes(w_mat) + f_dn.matrix_bytes(w_mat) + QWEN4_ARCH["slot_meta_bytes"]
    align = QWEN4_ARCH["page_align"]
    return ((raw + align - 1) // align) * align


def compute_weight_budget(
    recipe: HybridRecipe,
    context_profile: str = "264k",
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
) -> Dict[str, float]:
    mib = 1024.0 * 1024.0
    hc_mib = FORMATS[recipe.hc_mixers].matrix_bytes(QWEN4_ARCH["params_hc_mixers"]) / mib
    sh_mib = FORMATS[recipe.shared_experts].matrix_bytes(QWEN4_ARCH["params_shared_experts"]) / mib
    od_mib = FORMATS[recipe.other_dense].matrix_bytes(QWEN4_ARCH["params_other_dense"]) / mib
    lm_mib = QWEN4_ARCH["lm_head_q8_mib"] * (FORMATS[recipe.lm_head].bpw / 8.5)
    pinned_static_mib = hc_mib + sh_mib + od_mib + lm_mib + QWEN4_ARCH["routers_fp16_mib"]

    _, tier_counts = build_expert_tier_map(recipe, hot_expert_set=hot_expert_set)
    n_bnd = tier_counts["boundary"]
    n_sens = tier_counts["sensitive"]
    n_cold = tier_counts["cold"]

    b_bnd = slot_bytes_split(recipe.boundary_gu, recipe.boundary_down)
    b_sens = slot_bytes_split(recipe.sensitive_gu, recipe.sensitive_down)
    b_cold = slot_bytes_split(recipe.cold_gu, recipe.cold_down)

    experts_mib = (n_bnd * b_bnd + n_sens * b_sens + n_cold * b_cold) / mib
    experts_avg_bpw = (
        (n_bnd * b_bnd + n_sens * b_sens + n_cold * b_cold) * 8.0
        / (QWEN4_ARCH["total_experts"] * QWEN4_ARCH["weights_per_expert"])
    )

    kv_rt = (
        QWEN4_ARCH["vram_kv_runtime_264k_mib"]
        if context_profile == "264k"
        else QWEN4_ARCH["vram_kv_runtime_32k_mib"]
    )
    vram_fixed_mib = pinned_static_mib + QWEN4_ARCH["mtp_head_cap_mib"] + kv_rt
    vram_free_mib = max(0.0, QWEN4_ARCH["vram_cap_mib"] - vram_fixed_mib)

    vram_rem_bytes = vram_free_mib * mib
    vram_bnd = min(n_bnd, int(vram_rem_bytes // b_bnd))
    vram_rem_bytes -= vram_bnd * b_bnd
    vram_sens = min(n_sens, int(vram_rem_bytes // b_sens))
    vram_rem_bytes -= vram_sens * b_sens
    vram_experts = vram_bnd + vram_sens

    ram_need_bytes = (n_bnd - vram_bnd) * b_bnd + (n_sens - vram_sens) * b_sens + n_cold * b_cold
    ram_fixed_mib = (
        QWEN4_ARCH["embed_fp16_mib"]
        + QWEN4_ARCH["engram_ram_cache_mib"]
        + QWEN4_ARCH["ram_os_reserve_mib"]
    )
    ram_avail_mib = max(0.0, QWEN4_ARCH["ram_cap_mib"] - ram_fixed_mib)
    ram_need_mib = ram_need_bytes / mib
    ram_headroom_mib = ram_avail_mib - ram_need_mib
    disk_overflow_mib = max(0.0, -ram_headroom_mib)
    disk_experts = math.ceil((disk_overflow_mib * mib) / max(b_cold, 1)) if disk_overflow_mib > 0 else 0

    total_weights_gib = (
        pinned_static_mib + QWEN4_ARCH["mtp_head_cap_mib"] + QWEN4_ARCH["embed_fp16_mib"] + experts_mib
    ) / 1024.0

    return {
        "pinned_static_mib": pinned_static_mib,
        "experts_gib": experts_mib / 1024.0,
        "experts_avg_bpw": experts_avg_bpw,
        "total_weights_gib": total_weights_gib,
        "n_bnd": n_bnd,
        "n_sens": n_sens,
        "n_cold": n_cold,
        "vram_free_mib": vram_free_mib,
        "vram_experts": vram_experts,
        "ram_experts_need_gib": ram_need_mib / 1024.0,
        "ram_headroom_mib": ram_headroom_mib,
        "disk_experts": disk_experts,
        "zero_disk_pass": float(disk_experts == 0),
    }


def print_size_matrix(
    recipes: Sequence[HybridRecipe],
    context_profile: str,
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
) -> None:
    rank_note = f"expert_rank_set={len(hot_expert_set)}" if hot_expert_set is not None else "layer-band tiers"
    print(f"\n=== Qwen4-35B-A3B INT Hybrid Weight Size & Residency Matrix ({context_profile} | {rank_note}) ===")
    print(f"Caps: RX 7600 VRAM = {QWEN4_ARCH['vram_cap_mib']/1024:.3f} GiB | DDR4 = {QWEN4_ARCH['ram_cap_mib']/1024:.2f} GiB\n")
    hdr = (
        f"{'Recipe':<31} | {'Bnd/Sns/Cld':>15} | {'Dense':>7} | {'ExpGiB':>6} | {'ExpBPW':>6} | "
        f"{'VRAM#':>5} | {'RAM_Exp':>7} | {'RAM_Pad':>8} | {'Disk#':>5} | Status"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in recipes:
        b = compute_weight_budget(r, context_profile, hot_expert_set=hot_expert_set)
        tiers_str = f"{int(b['n_bnd'])}/{int(b['n_sens'])}/{int(b['n_cold'])}"
        status = "0-DISK PASS" if b["disk_experts"] == 0 else "SPILLS NVME"
        print(
            f"{r.name:<31} | {tiers_str:>15} | {b['pinned_static_mib']:5.0f}M | "
            f"{b['experts_gib']:6.2f} | {b['experts_avg_bpw']:6.3f} | "
            f"{int(b['vram_experts']):5d} | {b['ram_experts_need_gib']:6.2f}G | "
            f"{b['ram_headroom_mib']:+7.0f}M | {int(b['disk_experts']):5d} | {status}"
        )


# ---------------------------------------------------------------------------
# 4. Vectorized INT8 / INT4 / INT2 Weight & Activation Fake-Quantizer
# ---------------------------------------------------------------------------

_HADAMARD_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


@dataclass
class ClipDiagnostics:
    blocks_total: int = 0
    hit_min_alpha: int = 0
    hit_max_alpha: int = 0
    alpha_sum: float = 0.0
    zero_weights: int = 0
    total_weights: int = 0
    min_alpha_cfg: float = 1.0

    def merge(self, other: "ClipDiagnostics") -> None:
        self.blocks_total += other.blocks_total
        self.hit_min_alpha += other.hit_min_alpha
        self.hit_max_alpha += other.hit_max_alpha
        self.alpha_sum += other.alpha_sum
        self.zero_weights += other.zero_weights
        self.total_weights += other.total_weights
        self.min_alpha_cfg = min(self.min_alpha_cfg, other.min_alpha_cfg)


def get_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, device, dtype)
    if key not in _HADAMARD_CACHE:
        assert n > 0 and (n & (n - 1)) == 0, f"Hadamard block must be power of 2, got {n}"
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _HADAMARD_CACHE[key] = (h / math.sqrt(n)).to(dtype=dtype)
    return _HADAMARD_CACHE[key]


def sim_e4m3fn_unsigned(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x.float(), min=0.0, max=448.0)
    sub_mask = x < (1.0 / 64.0)
    sub_q = torch.round(x * 512.0) / 512.0
    safe_x = torch.where(sub_mask, torch.ones_like(x), x)
    exp = torch.floor(torch.log2(safe_x))
    step = torch.pow(2.0, exp - 3.0)
    norm_q = torch.round(safe_x / step) * step
    return torch.clamp(torch.where(sub_mask, sub_q, norm_q), max=448.0)


def quantize_scale(s: torch.Tensor, scale_dtype: str) -> torch.Tensor:
    if scale_dtype == "fp16":
        return s.to(torch.float16).float()
    if scale_dtype == "e4m3fn":
        max_s = s.amax().clamp(min=1e-12)
        t_scale = max_s / 448.0
        return sim_e4m3fn_unsigned(s / t_scale) * t_scale
    return s


def _quant_dequant_blocks(
    x_blk: torch.Tensor, fmt: QuantFormat, alpha: float = 1.0
) -> torch.Tensor:
    if fmt.bits == 16:
        return x_blk

    if fmt.symmetric:
        amax = x_blk.abs().amax(dim=-1, keepdim=True) * alpha
        if fmt.bits == 8:
            s = quantize_scale(amax / 127.0, fmt.scale_dtype).clamp(min=1e-12)
            q = torch.clamp(torch.round(x_blk / s), -127.0, 127.0)
            return torch.where(amax > 0, q * s, torch.zeros_like(x_blk))
        if fmt.bits == 4:
            s = quantize_scale(amax / 7.0, fmt.scale_dtype).clamp(min=1e-12)
            q = torch.clamp(torch.round(x_blk / s), -7.0, 7.0)
            return torch.where(amax > 0, q * s, torch.zeros_like(x_blk))
        if fmt.bits == 2:
            if fmt.int2_levels == 3:
                # Zero-preserving ternary {-1, 0, +1}; deadzone is |x| < 0.5 * s
                s = quantize_scale(amax, fmt.scale_dtype).clamp(min=1e-12)
                q = torch.clamp(torch.round(x_blk / s), -1.0, 1.0)
                return torch.where(amax > 0, q * s, torch.zeros_like(x_blk))
            s = quantize_scale(amax / 1.5, fmt.scale_dtype).clamp(min=1e-12)
            q = torch.clamp(torch.floor(x_blk / s) + 0.5, -1.5, 1.5)
            return torch.where(amax > 0, q * s, torch.zeros_like(x_blk))

    qmax = float((1 << fmt.bits) - 1)
    xmin = x_blk.amin(dim=-1, keepdim=True)
    xmax = x_blk.amax(dim=-1, keepdim=True)
    if alpha < 1.0:
        mid = 0.5 * (xmin + xmax)
        half = 0.5 * (xmax - xmin) * alpha
        xmin, xmax = mid - half, mid + half
    span = xmax - xmin
    s = quantize_scale(span / qmax, fmt.scale_dtype).clamp(min=1e-12)
    z = quantize_scale(xmin.abs(), fmt.scale_dtype) * torch.sign(xmin)
    q = torch.clamp(torch.round((x_blk - z) / s), 0.0, qmax)
    return torch.where(span > 0, q * s + z, xmin.expand_as(x_blk))


@torch.no_grad()
def fake_quant_tensor(
    w: torch.Tensor,
    fmt_name: str,
    clip_grid: int = 1,
    clip_min_alpha: float = 0.15,
    hadamard_blk: int = 0,
    diag: Optional[ClipDiagnostics] = None,
) -> torch.Tensor:
    fmt = FORMATS[fmt_name]
    if fmt.bits == 16:
        return w

    orig_dtype = w.dtype
    orig_shape = w.shape
    k = orig_shape[-1]
    x = w.float()

    apply_had = hadamard_blk > 0 and fmt.bits <= 4 and (k % hadamard_blk == 0)
    if apply_had:
        h = get_hadamard(hadamard_blk, x.device, torch.float32)
        x = (x.reshape(-1, k // hadamard_blk, hadamard_blk) @ h).reshape(orig_shape)

    pad = (fmt.blk_size - (k % fmt.blk_size)) % fmt.blk_size
    if pad:
        x = F.pad(x, (0, pad))
    x_blk = x.reshape(*x.shape[:-1], -1, fmt.blk_size)

    if clip_grid <= 1 or fmt.bits == 8:
        dq_blk = _quant_dequant_blocks(x_blk, fmt, alpha=1.0)
        best_alpha = torch.ones_like(x_blk[..., :1])
        a_min_eff = 1.0
    else:
        a_min_eff = float(clip_min_alpha)
        alphas = torch.linspace(a_min_eff, 1.00, steps=clip_grid, device=x.device)
        best_dq = _quant_dequant_blocks(x_blk, fmt, alpha=1.0)
        best_err = ((x_blk - best_dq) ** 2).mean(dim=-1, keepdim=True)
        best_alpha = torch.ones_like(best_err)
        for a in alphas[:-1]:
            af = float(a.item())
            cand = _quant_dequant_blocks(x_blk, fmt, alpha=af)
            err = ((x_blk - cand) ** 2).mean(dim=-1, keepdim=True)
            better = err < best_err
            best_dq = torch.where(better, cand, best_dq)
            best_err = torch.where(better, err, best_err)
            best_alpha = torch.where(better, torch.full_like(best_alpha, af), best_alpha)
        dq_blk = best_dq

    if diag is not None:
        diag.blocks_total += int(best_alpha.numel())
        diag.hit_min_alpha += int((best_alpha <= a_min_eff + 1e-6).sum().item())
        diag.hit_max_alpha += int((best_alpha >= 1.0 - 1e-6).sum().item())
        diag.alpha_sum += float(best_alpha.sum().item())
        diag.zero_weights += int((dq_blk == 0.0).sum().item())
        diag.total_weights += int(dq_blk.numel())
        diag.min_alpha_cfg = min(diag.min_alpha_cfg, a_min_eff)

    dq = dq_blk.reshape(*x.shape)
    if pad:
        dq = dq[..., :k]

    if apply_had:
        h = get_hadamard(hadamard_blk, dq.device, torch.float32)
        dq = (dq.reshape(-1, k // hadamard_blk, hadamard_blk) @ h.T).reshape(orig_shape)

    return dq.to(dtype=orig_dtype)


@torch.no_grad()
def fake_quant_activation(x: torch.Tensor, act_quant: str) -> torch.Tensor:
    """Dynamic symmetric INT8 activation fake-quantization (matches AVX2 CPU MoE A8)."""
    if act_quant == "none" or not torch.is_floating_point(x):
        return x
    orig_dtype = x.dtype
    xf = x.float()
    if act_quant == "int8_sym_tok":
        amax = xf.abs().amax(dim=-1, keepdim=True)
        s = (amax / 127.0).to(torch.float16).float().clamp(min=1e-12)
        q = torch.clamp(torch.round(xf / s), -127.0, 127.0)
        return torch.where(amax > 0, q * s, torch.zeros_like(xf)).to(orig_dtype)
    if act_quant == "int8_sym_b32":
        k = xf.shape[-1]
        pad = (32 - (k % 32)) % 32
        if pad:
            xf = F.pad(xf, (0, pad))
        xb = xf.reshape(*xf.shape[:-1], -1, 32)
        amax = xb.abs().amax(dim=-1, keepdim=True)
        s = (amax / 127.0).to(torch.float16).float().clamp(min=1e-12)
        q = torch.clamp(torch.round(xb / s), -127.0, 127.0)
        out = torch.where(amax > 0, q * s, torch.zeros_like(xb)).reshape(*xf.shape)
        if pad:
            out = out[..., :k]
        return out.to(orig_dtype)
    raise ValueError(f"Unknown act_quant={act_quant!r}")


# ---------------------------------------------------------------------------
# 5. Strict Parameter Classifier, Coverage Audit & Offload Guard
# ---------------------------------------------------------------------------

_LAYER_RE = re.compile(r"(?:layers|blocks)\.(\d+)\.")
_EXPERT_RE = re.compile(r"experts\.(\d+)\.")

# Explicit BF16/FP16 exempt allowlist (matches Qwen4 .q4k spec)
EXEMPT_SUBSTRINGS = (
    "embed_tokens",
    "ngram_embedding",
    "ple_embedding",
    "norm",
    "router",
    "shared_expert_gate",
    "conv1d",
    "a_log",
    "dt_bias",
    "block_inject_weight",
    "inv_freq",
    "rotary_emb",
)


def is_exempt_param_name(full_param_name: str) -> bool:
    low = full_param_name.lower()
    if low.endswith(".bias"):
        return True
    # Router gate (`mlp.gate.weight`) is FP16, whereas `gate_proj` / `gate_up_proj` are quantized
    if (".gate.weight" in low or low.endswith("mlp.gate")) and "gate_proj" not in low and "gate_up_proj" not in low:
        return True
    return any(tok in low for tok in EXEMPT_SUBSTRINGS)


def resolve_expert_fmt(
    layer_id: int,
    exp_id: int,
    is_down: bool,
    recipe: HybridRecipe,
    tier_map: Dict[Tuple[int, int], str],
) -> Tuple[str, str]:
    """Returns (tier_name, fmt_name)."""
    tier = tier_map.get((layer_id, exp_id))
    if tier is None:
        # Fallback for synthetic models with different layer counts
        if layer_id in QWEN4_ARCH["boundary_layers"]:
            tier = "boundary"
        elif recipe.cold_only_layers is not None:
            tier = "cold" if layer_id in recipe.cold_only_layers else "sensitive"
        elif layer_id in recipe.sensitive_layers:
            tier = "sensitive"
        else:
            tier = "cold"

    if tier == "boundary":
        return "boundary", (recipe.boundary_down if is_down else recipe.boundary_gu)
    if tier == "sensitive":
        return "sensitive", (recipe.sensitive_down if is_down else recipe.sensitive_gu)
    return "cold", (recipe.cold_down if is_down else recipe.cold_gu)


def classify_linear_tier_and_fmt(
    mod_name: str,
    recipe: HybridRecipe,
    tier_map: Dict[Tuple[int, int], str],
) -> Tuple[Optional[str], Optional[str]]:
    """Returns (tier_label, fmt_name) or (None, None) if explicitly exempt."""
    low = mod_name.lower()
    if is_exempt_param_name(low + ".weight"):
        return None, None
    if "lm_head" in low:
        return "lm_head", recipe.lm_head
    if "hc_mixer" in low or "hyper_conn" in low:
        return "hc_mixers", recipe.hc_mixers
    if "shared_expert" in low:
        return "shared_experts", recipe.shared_experts

    m_layer = _LAYER_RE.search(low)
    layer_id = int(m_layer.group(1)) if m_layer else -1
    m_exp = _EXPERT_RE.search(low)
    if m_exp is not None:
        exp_id = int(m_exp.group(1))
        is_down = ("down_proj" in low) or ("w2" in low)
        tier, fmt = resolve_expert_fmt(layer_id, exp_id, is_down, recipe, tier_map)
        return f"expert_{tier}_{'down' if is_down else 'gu'}", fmt

    if any(k in low for k in ("proj", "linear", "qkv", "fc", "w1", "w2", "w3")):
        return "other_dense", recipe.other_dense
    return "UNMATCHED", None


def assert_no_meta_or_offload(model: nn.Module) -> None:
    """Hard guard: refuses meta tensors or accelerate disk/CPU offload hooks."""
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    hf_hooks = [n for n, m in model.named_modules() if hasattr(m, "_hf_hook")]
    if meta_params or meta_bufs or hf_hooks:
        raise RuntimeError(
            "Refusing to evaluate model with meta tensors or accelerate offload hooks!\n"
            f"  meta_params={len(meta_params)} (e.g. {meta_params[:3]})\n"
            f"  meta_buffers={len(meta_bufs)} | accelerate _hf_hook modules={len(hf_hooks)}\n"
            "  Why: pre-hooks running against offloaded/meta weights silently fail or skip quant.\n"
            "  Fix: Load all weights onto real devices (no device_map='auto' offload), OR call\n"
            "       quantize_layer_tensors() inside your ~3.5 GiB layer-major streaming runner."
        )


@dataclass
class CoverageReport:
    total_params: int
    tier_param_counts: Dict[str, int]
    tier_tensor_counts: Dict[str, int]
    fmt_param_counts: Dict[str, int]
    exempt_params: int
    exempt_tensors: int
    unmatched_params: List[Tuple[str, Tuple[int, ...], int]]
    hooked_linear_names: List[str]
    hooked_fused_moe_names: List[str]

    def print_table(self, recipe_name: str) -> None:
        print(f"\n  [Coverage Audit: {recipe_name}] Total model params = {self.total_params:,}")
        for tier in sorted(self.tier_param_counts):
            cnt = self.tier_param_counts[tier]
            nt = self.tier_tensor_counts.get(tier, 0)
            pct = 100.0 * cnt / max(self.total_params, 1)
            print(f"    tier={tier:<24} | tensors={nt:6d} | params={cnt:14,d} ({pct:6.2f}%)")
        ex_pct = 100.0 * self.exempt_params / max(self.total_params, 1)
        print(f"    tier={'EXEMPT_BF16':<24} | tensors={self.exempt_tensors:6d} | params={self.exempt_params:14,d} ({ex_pct:6.2f}%)")
        print("    By QuantFormat:")
        for fn in sorted(self.fmt_param_counts):
            cnt = self.fmt_param_counts[fn]
            pct = 100.0 * cnt / max(self.total_params, 1)
            print(f"      {fn:<22}: {cnt:14,d} params ({pct:6.2f}%)")
        if self.unmatched_params:
            print(f"    [ERROR] UNMATCHED PARAMS ({len(self.unmatched_params)}):")
            for n, shp, nel in self.unmatched_params[:10]:
                print(f"      - {n} shape={shp} numel={nel:,}")


# ---------------------------------------------------------------------------
# 6. Drop-In Layer-Major Streaming Quantizer (for 15.55 GiB DDR4 Host)
# ---------------------------------------------------------------------------

def quantize_layer_tensors(
    layer_id: int,
    tensors: Dict[str, torch.Tensor],
    recipe: HybridRecipe,
    hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
    clip_diags: Optional[Dict[str, ClipDiagnostics]] = None,
    strict_coverage: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """
    Drop-in helper for ~3.5 GiB layer-major streaming over raw_bf16 safetensors.
    Quantizes one layer's dict of {tensor_name: Tensor} in-place/copy and returns
    (quantized_dict, fmt_param_counts). Splits fused 3D gate_up_proj into independent
    gate and up halves so two-level e4m3fn scales match q4_packer.
    """
    tier_map, _ = build_expert_tier_map(recipe, hot_expert_set=hot_expert_set)
    out: Dict[str, torch.Tensor] = {}
    fmt_params: Dict[str, int] = {}
    unmatched: List[str] = []

    for name, w in tensors.items():
        if is_exempt_param_name(name):
            out[name] = w
            fmt_params["EXEMPT_BF16"] = fmt_params.get("EXEMPT_BF16", 0) + w.numel()
            continue

        low = name.lower()
        if w.ndim == 3 and any(k in low for k in ("gate_up", "down", "w1", "w2", "w3")):
            is_down = ("down" in low) or ("w2" in low)
            is_gate_up = ("gate_up" in low)
            fq_full = w.clone()
            groups: Dict[str, List[int]] = {}
            for eid in range(w.shape[0]):
                _, fn = resolve_expert_fmt(layer_id, eid, is_down, recipe, tier_map)
                groups.setdefault(fn, []).append(eid)
            for fn, eids in groups.items():
                idx = torch.tensor(eids, device=w.device, dtype=torch.long)
                sub = w.index_select(0, idx)
                fmt_params[fn] = fmt_params.get(fn, 0) + sub.numel()
                if fn == "bf16":
                    continue
                d = clip_diags.setdefault(fn, ClipDiagnostics()) if clip_diags is not None else None
                if is_gate_up:
                    half = sub.shape[1] // 2
                    fq_g = fake_quant_tensor(sub[:, :half, :], fn, recipe.clip_grid, recipe.clip_min_alpha, recipe.hadamard_blk, d)
                    fq_u = fake_quant_tensor(sub[:, half:, :], fn, recipe.clip_grid, recipe.clip_min_alpha, recipe.hadamard_blk, d)
                    fq_sub = torch.cat([fq_g, fq_u], dim=1)
                else:
                    fq_sub = fake_quant_tensor(sub, fn, recipe.clip_grid, recipe.clip_min_alpha, recipe.hadamard_blk, d)
                fq_full.index_copy_(0, idx, fq_sub)
            out[name] = fq_full
            continue

        mod_stem = name[:-7] if name.endswith(".weight") else name
        tier, fn = classify_linear_tier_and_fmt(mod_stem, recipe, tier_map)
        if tier == "UNMATCHED" or fn is None:
            unmatched.append(name)
            out[name] = w
            continue
        fmt_params[fn] = fmt_params.get(fn, 0) + w.numel()
        if fn == "bf16":
            out[name] = w
        else:
            d = clip_diags.setdefault(fn, ClipDiagnostics()) if clip_diags is not None else None
            out[name] = fake_quant_tensor(w, fn, recipe.clip_grid, recipe.clip_min_alpha, recipe.hadamard_blk, d)

    if strict_coverage and unmatched:
        raise RuntimeError(f"Layer {layer_id} has UNMATCHED weight tensors: {unmatched}")
    return out, fmt_params


# ---------------------------------------------------------------------------
# 7. Exception-Safe Hook Context with Full Parameter Accounting
# ---------------------------------------------------------------------------

class HybridFakeQuantContext:
    """
    Hook-based fake-quantizer with:
      - Hard 100% parameter coverage audit before entering forward.
      - Runtime invocation counter (catches F.linear / dead-module bypasses).
      - Exception-safe restoration in __exit__ (never leaves quantized weights behind).
      - Dynamic INT8 activation fake-quantization (global or routed-expert only).
    """

    def __init__(
        self,
        model: nn.Module,
        recipe: HybridRecipe,
        hot_expert_set: Optional[Set[Tuple[int, int]]] = None,
        strict_coverage: bool = True,
        collect_sqnr: bool = False,
    ):
        self.model = model
        self.recipe = recipe
        self.hot_expert_set = hot_expert_set
        self.strict_coverage = strict_coverage
        self.collect_sqnr = collect_sqnr
        self.tier_map, _ = build_expert_tier_map(recipe, hot_expert_set=hot_expert_set)
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self._active_swaps: Dict[int, Tuple[nn.Parameter, torch.Tensor]] = {}
        self.exec_counts: Dict[str, int] = {}
        self.sqnr_logs: Dict[str, List[float]] = {}
        self.clip_diags: Dict[str, ClipDiagnostics] = {}
        self.coverage: Optional[CoverageReport] = None
        self.fused_moe_act_warning_emitted = False

    def _record_sqnr(self, key: str, orig: torch.Tensor, fq: torch.Tensor) -> None:
        if not self.collect_sqnr:
            return
        sig = orig.float().pow(2).mean().item()
        err = (orig.float() - fq.float()).pow(2).mean().item()
        sqnr = 10.0 * math.log10((sig + 1e-12) / (err + 1e-12))
        self.sqnr_logs.setdefault(key, []).append(sqnr)

    def _swap_in(self, param: nn.Parameter, fq: torch.Tensor) -> None:
        pid = id(param)
        if pid not in self._active_swaps:
            self._active_swaps[pid] = (param, param.data)
        param.data = fq

    def _restore_one(self, param: nn.Parameter) -> None:
        pid = id(param)
        entry = self._active_swaps.pop(pid, None)
        if entry is not None:
            p, orig = entry
            p.data = orig

    def restore_all(self) -> int:
        restored = 0
        for pid in list(self._active_swaps.keys()):
            p, orig = self._active_swaps.pop(pid)
            p.data = orig
            restored += 1
        return restored

    def __enter__(self) -> "HybridFakeQuantContext":
        assert_no_meta_or_offload(self.model)

        covered_param_ids: Set[int] = set()
        tier_params: Dict[str, int] = {}
        tier_tensors: Dict[str, int] = {}
        fmt_params: Dict[str, int] = {}
        hooked_linears: List[str] = []
        hooked_fused: List[str] = []

        for mod_name, mod in self.model.named_modules():
            if isinstance(mod, nn.Linear):
                tier, fmt_name = classify_linear_tier_and_fmt(mod_name, self.recipe, self.tier_map)
                if tier is None:
                    continue  # Exempt (checked in parameter sweep below)
                if tier == "UNMATCHED" or fmt_name is None:
                    continue  # Caught as unmatched in parameter sweep below
                w = mod.weight
                covered_param_ids.add(id(w))
                tier_params[tier] = tier_params.get(tier, 0) + w.numel()
                tier_tensors[tier] = tier_tensors.get(tier, 0) + 1
                fmt_params[fmt_name] = fmt_params.get(fmt_name, 0) + w.numel()
                hooked_linears.append(mod_name)
                is_expert = tier.startswith("expert_")
                act_q = self.recipe.expert_act_quant if (is_expert and self.recipe.expert_act_quant != "none") else self.recipe.act_quant
                self._attach_linear_hooks(mod_name, mod, fmt_name, act_q)
            else:
                fused_params = [
                    (pname, p) for pname, p in mod.named_parameters(recurse=False)
                    if p.ndim == 3 and any(k in pname.lower() for k in ("gate_up", "down", "w1", "w2", "w3"))
                ]
                if fused_params:
                    m_layer = _LAYER_RE.search(mod_name.lower())
                    layer_id = int(m_layer.group(1)) if m_layer else -1
                    for pname, p in fused_params:
                        covered_param_ids.add(id(p))
                        is_down = ("down" in pname.lower()) or ("w2" in pname.lower())
                        per_e = p[0].numel()
                        for eid in range(p.shape[0]):
                            tier, fn = resolve_expert_fmt(layer_id, eid, is_down, self.recipe, self.tier_map)
                            tkey = f"expert_{tier}_{'down' if is_down else 'gu'}"
                            tier_params[tkey] = tier_params.get(tkey, 0) + per_e
                            fmt_params[fn] = fmt_params.get(fn, 0) + per_e
                        tier_tensors[f"fused_{'down' if is_down else 'gu'}"] = (
                            tier_tensors.get(f"fused_{'down' if is_down else 'gu'}", 0) + 1
                        )
                    hooked_fused.append(mod_name)
                    act_q = self.recipe.expert_act_quant if self.recipe.expert_act_quant != "none" else self.recipe.act_quant
                    self._attach_fused_moe_hooks(mod_name, mod, layer_id, fused_params, act_q)

        # Full parameter accounting sweep: catch EVERY unhooked / F.linear / unknown parameter!
        total_params = 0
        exempt_params = 0
        exempt_tensors = 0
        unmatched: List[Tuple[str, Tuple[int, ...], int]] = []
        seen_ids: Set[int] = set()

        for pname, p in self.model.named_parameters():
            if id(p) in seen_ids:
                continue  # Tied weight already counted
            seen_ids.add(id(p))
            total_params += p.numel()
            if id(p) in covered_param_ids:
                continue
            if is_exempt_param_name(pname):
                exempt_params += p.numel()
                exempt_tensors += 1
            else:
                unmatched.append((pname, tuple(p.shape), p.numel()))

        self.coverage = CoverageReport(
            total_params=total_params,
            tier_param_counts=tier_params,
            tier_tensor_counts=tier_tensors,
            fmt_param_counts=fmt_params,
            exempt_params=exempt_params,
            exempt_tensors=exempt_tensors,
            unmatched_params=unmatched,
            hooked_linear_names=hooked_linears,
            hooked_fused_moe_names=hooked_fused,
        )

        # Hard invariants
        accounted = sum(tier_params.values()) + exempt_params + sum(x[2] for x in unmatched)
        assert accounted == total_params, f"Accounting bug: {accounted} != {total_params}"
        if self.strict_coverage and unmatched:
            self.coverage.print_table(self.recipe.name)
            self._cleanup_hooks()
            raise RuntimeError(
                f"HARD COVERAGE ASSERT FAILED: {len(unmatched)} parameter(s) were not matched "
                f"to any quant tier or BF16 allowlist (e.g. {unmatched[0][0]}). "
                "Update classifier/allowlist or pass --allow-partial-coverage to override."
            )
        return self

    def assert_runtime_invocations(self) -> None:
        """Verify hooked dense / lm_head / fused MoE modules actually executed during forward."""
        assert self.coverage is not None
        zero_dense = [
            n for n in self.coverage.hooked_linear_names
            if self.exec_counts.get(n, 0) == 0 and ".experts." not in n
        ]
        zero_fused = [
            n for n in self.coverage.hooked_fused_moe_names
            if self.exec_counts.get(n, 0) == 0
        ]
        if (zero_dense or zero_fused) and self.strict_coverage:
            raise RuntimeError(
                "RUNTIME EXECUTION ASSERT FAILED: Hooked modules were NEVER called during forward "
                "(possible direct F.linear(x, mod.weight) bypass or dead module)!\n"
                f"  Uninvoked dense linears ({len(zero_dense)}): {zero_dense[:5]}\n"
                f"  Uninvoked fused MoE ({len(zero_fused)}): {zero_fused[:5]}"
            )

    def _attach_linear_hooks(self, name: str, mod: nn.Linear, fmt_name: str, act_q: str) -> None:
        def pre_hook(_m, inp):
            self.exec_counts[name] = self.exec_counts.get(name, 0) + 1
            if fmt_name != "bf16":
                w = mod.weight.data
                d = self.clip_diags.setdefault(fmt_name, ClipDiagnostics())
                fq = fake_quant_tensor(
                    w, fmt_name, self.recipe.clip_grid, self.recipe.clip_min_alpha, self.recipe.hadamard_blk, d
                )
                self._record_sqnr(fmt_name, w, fq)
                self._swap_in(mod.weight, fq)
            if act_q != "none" and inp and torch.is_floating_point(inp[0]):
                return (fake_quant_activation(inp[0], act_q), *inp[1:])
            return None

        def post_hook(_m, _inp, _out):
            self._restore_one(mod.weight)

        self.handles.append(mod.register_forward_pre_hook(pre_hook))
        self.handles.append(mod.register_forward_hook(post_hook))

    def _attach_fused_moe_hooks(
        self,
        mod_name: str,
        mod: nn.Module,
        layer_id: int,
        fused_params: List[Tuple[str, nn.Parameter]],
        act_q: str,
    ) -> None:
        if act_q != "none" and not self.fused_moe_act_warning_emitted:
            self.fused_moe_act_warning_emitted = True
            print(
                f"  [Note] Fused 3D MoE module '{mod_name}': pre-hook applies act_quant='{act_q}' to "
                "gate_up input; post-SiLU down_proj input is internal to the fused op."
            )

        def pre_hook(_m, inp):
            self.exec_counts[mod_name] = self.exec_counts.get(mod_name, 0) + 1
            for pname, param in fused_params:
                w = param.data
                is_down = ("down" in pname.lower()) or ("w2" in pname.lower())
                is_gate_up = ("gate_up" in pname.lower())
                groups: Dict[str, List[int]] = {}
                for eid in range(w.shape[0]):
                    _, fn = resolve_expert_fmt(layer_id, eid, is_down, self.recipe, self.tier_map)
                    groups.setdefault(fn, []).append(eid)
                if list(groups.keys()) == ["bf16"]:
                    continue
                fq_full = w.clone()
                for fn, eids in groups.items():
                    if fn == "bf16":
                        continue
                    idx = torch.tensor(eids, device=w.device, dtype=torch.long)
                    sub = w.index_select(0, idx)
                    d = self.clip_diags.setdefault(fn, ClipDiagnostics())
                    if is_gate_up:
                        half = sub.shape[1] // 2
                        fq_g = fake_quant_tensor(sub[:, :half, :], fn, self.recipe.clip_grid, self.recipe.clip_min_alpha, self.recipe.hadamard_blk, d)
                        fq_u = fake_quant_tensor(sub[:, half:, :], fn, self.recipe.clip_grid, self.recipe.clip_min_alpha, self.recipe.hadamard_blk, d)
                        fq_sub = torch.cat([fq_g, fq_u], dim=1)
                    else:
                        fq_sub = fake_quant_tensor(sub, fn, self.recipe.clip_grid, self.recipe.clip_min_alpha, self.recipe.hadamard_blk, d)
                    self._record_sqnr(f"moe_{'down' if is_down else 'gu'}:{fn}", sub, fq_sub)
                    fq_full.index_copy_(0, idx, fq_sub)
                self._swap_in(param, fq_full)

            if act_q != "none" and inp and torch.is_floating_point(inp[0]):
                return (fake_quant_activation(inp[0], act_q), *inp[1:])
            return None

        def post_hook(_m, _inp, _out):
            for _pname, param in fused_params:
                self._restore_one(param)

        self.handles.append(mod.register_forward_pre_hook(pre_hook))
        self.handles.append(mod.register_forward_hook(post_hook))

    def _cleanup_hooks(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            restored = self.restore_all()
            if restored > 0 and exc_type is not None:
                print(f"  [Exception Cleanup] Restored {restored} active fake-quantized parameter(s) cleanly.")
        finally:
            self._cleanup_hooks()
        return False  # Never swallow exceptions


# ---------------------------------------------------------------------------
# 8. Exact FP64/FP32 KLD Referral, Position Bins & Non-Empty OOD Gate
# ---------------------------------------------------------------------------

@dataclass
class SliceMetrics:
    slice_name: str
    is_ood: bool
    tokens: int
    kld_mean: float
    kld_se: float
    kld_p50: float
    kld_p95: float
    kld_p99: float
    ppl_ref: float
    ppl_q: float
    top1_agree: float
    top5_agree: float
    pos_bins: Dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def forward_logprobs(model: nn.Module, input_ids: torch.Tensor) -> Tuple[torch.Tensor, float]:
    out = model(input_ids=input_ids)
    logits = out.logits if hasattr(out, "logits") else out
    shift_logits = logits[0, :-1, :].float()
    targets = input_ids[0, 1:].to(shift_logits.device)
    log_p = F.log_softmax(shift_logits, dim=-1)
    nll = F.nll_loss(log_p, targets, reduction="mean").item()
    return log_p.cpu(), nll


@torch.no_grad()
def compute_slice_kld(
    ref_logp: torch.Tensor,
    q_logp: torch.Tensor,
    ref_nll: float,
    q_nll: float,
    slice_name: str,
    is_ood: bool,
) -> SliceMetrics:
    # Exact FP64 forward KL D_KL(P_ref || P_q)
    r64 = ref_logp.double()
    q64 = q_logp.double()
    p_ref = torch.exp(r64)
    per_tok_kld = torch.clamp((p_ref * (r64 - q64)).sum(dim=-1), min=0.0)

    n = int(per_tok_kld.numel())
    ref_top1 = ref_logp.argmax(dim=-1)
    q_top1 = q_logp.argmax(dim=-1)
    q_top5 = q_logp.topk(min(5, q_logp.shape[-1]), dim=-1).indices

    bins: Dict[str, float] = {}
    for a, b in ((0, 1), (1, 5), (5, 20), (20, 60), (60, n)):
        if a < n:
            hi = min(b, n)
            if hi > a:
                bins[f"[{a}:{hi}]"] = float(per_tok_kld[a:hi].mean().item())

    return SliceMetrics(
        slice_name=slice_name,
        is_ood=is_ood,
        tokens=n,
        kld_mean=float(per_tok_kld.mean().item()),
        kld_se=float(per_tok_kld.std(unbiased=True).item() / math.sqrt(max(n, 1))) if n > 1 else 0.0,
        kld_p50=float(torch.quantile(per_tok_kld, 0.50).item()),
        kld_p95=float(torch.quantile(per_tok_kld, 0.95).item()),
        kld_p99=float(torch.quantile(per_tok_kld, 0.99).item()),
        ppl_ref=math.exp(min(ref_nll, 20.0)),
        ppl_q=math.exp(min(q_nll, 20.0)),
        top1_agree=float((ref_top1 == q_top1).float().mean().item()),
        top5_agree=float((q_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()),
        pos_bins=bins,
    )


def print_clip_diagnostics(clip_diags: Dict[str, ClipDiagnostics]) -> None:
    if not clip_diags:
        return
    print("  [Clip & Zero Diagnostics]")
    for fn, d in sorted(clip_diags.items()):
        if d.blocks_total == 0:
            continue
        mean_a = d.alpha_sum / d.blocks_total
        min_pct = 100.0 * d.hit_min_alpha / d.blocks_total
        max_pct = 100.0 * d.hit_max_alpha / d.blocks_total
        zero_pct = 100.0 * d.zero_weights / max(d.total_weights, 1)
        warn = " <-- WARNING: >5% AT LOWER EDGE, LOWER clip_min_alpha!" if (d.min_alpha_cfg < 1.0 and min_pct > 5.0) else ""
        print(
            f"    {fn:<20}: mean_alpha={mean_a:.3f} | hit_min({d.min_alpha_cfg:.2f})={min_pct:5.1f}% | "
            f"hit_max(1.00)={max_pct:5.1f}% | exact_zero={zero_pct:5.1f}%{warn}"
        )


def summarize_and_gate(
    recipe: HybridRecipe,
    metrics: List[SliceMetrics],
    ctx: str,
    hot_expert_set: Optional[Set[Tuple[int, int]]],
    external_ref: bool = False,
) -> Dict[str, Any]:
    indist = [m for m in metrics if not m.is_ood]
    ood = [m for m in metrics if m.is_ood]
    max_slice_toks = max((m.tokens for m in metrics), default=0)

    def wmean(items: List[SliceMetrics], attr: str) -> float:
        if not items:
            return float("nan")
        tot_t = sum(m.tokens for m in items)
        return sum(getattr(m, attr) * m.tokens for m in items) / max(tot_t, 1)

    in_kld = wmean(indist, "kld_mean")
    ood_kld = wmean(ood, "kld_mean")
    in_t1 = wmean(indist, "top1_agree")
    ood_t1 = wmean(ood, "top1_agree")
    b = compute_weight_budget(recipe, ctx, hot_expert_set=hot_expert_set)

    # Non-empty domain guard: NEVER pass a missing OOD or InDist gate for free
    if not indist or not ood:
        verdict = "INCOMPLETE_MISSING_DOMAIN"
    elif recipe.is_bf16_control():
        max_kld = max(m.kld_mean for m in metrics)
        limit = ORACLE_BF16_NOISE_FLOOR if external_ref else CTRL_BF16_LIVE_MAX_KLD
        verdict = "CTRL_PASS" if max_kld <= limit else f"CTRL_FAIL (max_kld={max_kld:.6f} > {limit})"
    else:
        kld_pass = (in_kld <= GATE_INDIST_KLD) and (ood_kld <= GATE_OOD_KLD)
        t1_pass = (in_t1 >= GATE_INDIST_TOP1) and (ood_t1 >= GATE_OOD_TOP1)
        verdict = "PASS" if (kld_pass and t1_pass and b["disk_experts"] == 0) else "FAIL"

    print(f"\n--- Recipe: {recipe.name} ({recipe.description}) ---")
    print(
        f"  Size: Dense={b['pinned_static_mib']:.0f} MiB | Experts={b['experts_gib']:.2f} GiB "
        f"({b['experts_avg_bpw']:.3f} bpw, {int(b['n_bnd'])}/{int(b['n_sens'])}/{int(b['n_cold'])}) | "
        f"RAM Pad={b['ram_headroom_mib']:+.0f} MiB | Disk={int(b['disk_experts'])}"
    )
    print(f"  ActQuant: global={recipe.act_quant} | routed_experts={recipe.expert_act_quant}")
    if max_slice_toks < 4096:
        print(
            f"  [Scope] Max slice length = {max_slice_toks} tok -> SHORT_CONTEXT_FILTER_ONLY "
            "(falsifies bad recipes; does NOT validate 264k KV/GDN/QSA recurrence)."
        )
    print(
        f"  {'Slice':<22} | {'Type':<6} | {'Toks':>5} | {'KLD +- SE':>15} | "
        f"{'p95':>7} | {'p99':>7} | {'PPL(ref->q)':>14} | {'Top1':>6} | {'Top5':>6}"
    )
    for m in metrics:
        print(
            f"  {m.slice_name:<22} | {'OOD' if m.is_ood else 'InDist':<6} | {m.tokens:5d} | "
            f"{m.kld_mean:7.5f}+-{m.kld_se:6.5f} | {m.kld_p95:7.4f} | {m.kld_p99:7.4f} | "
            f"{m.ppl_ref:6.2f}->{m.ppl_q:<6.2f} | {m.top1_agree*100:5.1f}% | {m.top5_agree*100:5.1f}%"
        )
        if m.pos_bins:
            bstr = " ".join(f"{k}={v:.4f}" for k, v in m.pos_bins.items())
            print(f"    pos-bins: {bstr}")
    print(
        f"  GATE CHECK: InDist KLD={in_kld:.5f} (<={GATE_INDIST_KLD}) | "
        f"OOD KLD={ood_kld:.5f} (<={GATE_OOD_KLD}) | "
        f"Top1={in_t1*100:.1f}%/{ood_t1*100:.1f}% | VERDICT: [{verdict}]"
    )
    return {
        "in_dist_kld": in_kld,
        "ood_kld": ood_kld,
        "in_dist_top1": in_t1,
        "ood_top1": ood_t1,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 9. Content- & Model-Hashed Cache Helpers + q4_kld_benchmark Bundle Support
# ---------------------------------------------------------------------------

def fingerprint_model(model_path: str, dtype: str, device_str: str) -> str:
    h = hashlib.sha256()
    p = Path(model_path).resolve()
    h.update(str(p).encode("utf-8"))
    h.update(f"|dtype={dtype}|dev={device_str}".encode("utf-8"))
    for fname in ("config.json", "model.safetensors.index.json", "generation_config.json"):
        fp = p / fname
        if fp.is_file():
            h.update(fp.read_bytes())
    return h.hexdigest()


def build_ref_cache_key(
    model_fp: str, slice_name: str, is_ood: bool, input_ids: torch.Tensor
) -> str:
    h = hashlib.sha256()
    h.update(model_fp.encode("utf-8"))
    h.update(f"|slice={slice_name}|ood={int(is_ood)}|len={input_ids.numel()}|".encode("utf-8"))
    h.update(input_ids.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_q4_bundle_slices(bundle_json: str) -> Tuple[List[Tuple[str, bool, torch.Tensor, int, int]], str]:
    """Loads canonical eval_bundle.json (compatible with q4_kld_benchmark.py)."""
    bp = Path(bundle_json)
    manifest = json.loads(bp.read_text(encoding="utf-8"))
    tok_path = bp.parent / manifest.get("tokens_file", "tokens.u32")
    raw_u32 = np.fromfile(tok_path, dtype=np.uint32)
    bundle_sha = hashlib.sha256(bp.read_bytes() + raw_u32.tobytes()).hexdigest()
    slices = []
    for sl in manifest["slices"]:
        # Support either explicit token_offset/num_tokens or eval_offset/num_eval
        t_off = int(sl.get("token_offset", sl["eval_offset"]))
        n_tok = int(sl.get("num_tokens", sl["num_eval"] + 1))
        ids = torch.from_numpy(raw_u32[t_off : t_off + n_tok].astype(np.int64)).unsqueeze(0)
        is_ood = str(sl.get("domain", "")).lower() == "ood" or bool(sl.get("ood", False))
        slices.append((sl["name"], is_ood, ids, int(sl["eval_offset"]), int(sl["num_eval"])))
    return slices, bundle_sha


# ---------------------------------------------------------------------------
# 10. Synthetic Self-Test Suite (Quantizers, Coverage, Exception Cleanup, BF16 Ctrl)
# ---------------------------------------------------------------------------

class TinyMockMoELM(nn.Module):
    def __init__(self, vocab: int = 256, h: int = 128, i_dim: int = 64, n_layers: int = 4):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, h)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = nn.Module()
            layer.attn_hyper_connection = nn.Module()
            layer.attn_hyper_connection.input_mix_weight_down = nn.Linear(h, h, bias=False)
            layer.attn_hyper_connection.block_inject_weight = nn.Parameter(torch.ones(4))
            layer.q_proj = nn.Linear(h, h, bias=False)
            layer.shared_expert_gate_proj = nn.Linear(h, i_dim, bias=False)
            layer.shared_expert_down_proj = nn.Linear(i_dim, h, bias=False)
            layer.experts = nn.Module()
            layer.experts.gate_up_proj = nn.Parameter(torch.randn(4, 2 * i_dim, h) * 0.02)
            layer.experts.down_proj = nn.Parameter(torch.randn(4, h, i_dim) * 0.02)
            self.layers.append(layer)
        self.lm_head = nn.Linear(h, vocab, bias=False)
        self.fail_at_layer: Optional[int] = None

    def _run_fused_experts(self, experts_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # Simulate module.forward being called so hooks execute properly
        gu = experts_mod.gate_up_proj
        dn = experts_mod.down_proj
        half = gu.shape[1] // 2
        out = torch.zeros_like(x)
        for e in range(2):
            g = F.linear(x, gu[e, :half, :])
            u = F.linear(x, gu[e, half:, :])
            out = out + 0.5 * F.linear(F.silu(g) * u, dn[e])
        return out

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for li, layer in enumerate(self.layers):
            if self.fail_at_layer == li:
                raise RuntimeError("Simulated mid-forward OOM/crash")
            x = x + 0.1 * layer.attn_hyper_connection.input_mix_weight_down(x) + 0.1 * layer.q_proj(x)
            sh = layer.shared_expert_down_proj(F.silu(layer.shared_expert_gate_proj(x)))
            # Bind a forward method on experts for realistic hook execution
            e_out = layer.experts(x)
            x = x + 0.2 * (sh + e_out)
        return self.lm_head(x)


def _attach_mock_experts_forward(model: TinyMockMoELM) -> None:
    for layer in model.layers:
        def _fwd(x, _em=layer.experts):
            return model._run_fused_experts(_em, x)
        layer.experts.forward = _fwd


def run_self_test() -> None:
    torch.manual_seed(42)
    print("=== [SELF-TEST 1] Quantizer SQNR, Clipping Edge Check (alpha down to 0.15) & DC Bias ===")
    w = torch.randn(512, 2048) * 0.02
    w = torch.where(torch.rand_like(w) < 0.01, w * 6.0, w)  # Heavy-tailed 1% 6x outliers

    print(
        f"\n{'Format':<20} | {'BPW':>5} | {'Clip':>4} | {'Had':>3} | "
        f"{'SQNR(dB)':>8} | {'MeanA':>5} | {'MinA%':>5} | {'Zero%':>5} | {'DC_Bias':>10}"
    )
    print("-" * 88)
    for fn, cg, hb in (
        ("int8_sym_b32",       1,  0),
        ("int4_sym_b32",       1,  0),
        ("int4_sym_b16_fp8",   1,  0),
        ("int2_sym_b32",       1,  0),
        ("int2_sym_b32",      18,  0),
        ("int2_sym_b32",      18, 32),
        ("int2_sym4_b32",     18, 32),
        ("int2_asym_b32_fp16", 1,  0),
        ("int2_asym_b32_fp16",18, 32),
    ):
        d = ClipDiagnostics()
        fq = fake_quant_tensor(w, fn, clip_grid=cg, clip_min_alpha=0.15, hadamard_blk=hb, diag=d)
        err = w - fq
        sqnr = 10.0 * math.log10((w.pow(2).mean().item() + 1e-12) / (err.pow(2).mean().item() + 1e-12))
        mean_a = d.alpha_sum / max(d.blocks_total, 1)
        min_pct = 100.0 * d.hit_min_alpha / max(d.blocks_total, 1)
        z_pct = 100.0 * d.zero_weights / max(d.total_weights, 1)
        print(
            f"{fn:<20} | {FORMATS[fn].bpw:5.2f} | {cg:4d} | {hb:3d} | "
            f"{sqnr:8.2f} | {mean_a:5.3f} | {min_pct:5.1f} | {z_pct:5.1f} | {err.mean().item():+10.2e}"
        )

    print("\n=== [SELF-TEST 2] BF16 Control, Hard Coverage, Empty-OOD Guard & Exception Restoration ===")
    model = TinyMockMoELM()
    _attach_mock_experts_forward(model)
    snap = {k: v.clone() for k, v in model.state_dict().items()}
    ids_in = torch.randint(0, 256, (1, 64))
    ids_ood = torch.randint(0, 256, (1, 64))
    ref_in, nll_in = forward_logprobs(model, ids_in)
    ref_ood, nll_ood = forward_logprobs(model, ids_ood)

    # 2a. BF16 control MUST yield KLD == 0.0 and 100% coverage
    with HybridFakeQuantContext(model, PRESET_RECIPES["R_ctrl_bf16"]) as ctx:
        q_in, qn_in = forward_logprobs(model, ids_in)
        q_ood, qn_ood = forward_logprobs(model, ids_ood)
        ctx.assert_runtime_invocations()
        ctx.coverage.print_table("R_ctrl_bf16")
    m_in = compute_slice_kld(ref_in, q_in, nll_in, qn_in, "mock_in", False)
    m_ood = compute_slice_kld(ref_ood, q_ood, nll_ood, qn_ood, "mock_ood", True)
    assert m_in.kld_mean <= 1e-7 and m_ood.kld_mean <= 1e-7, f"BF16 control KLD non-zero: {m_in.kld_mean}"
    print(f"  [PASS] R_ctrl_bf16 KLD = {m_in.kld_mean:.2e} / {m_ood.kld_mean:.2e}")

    # 2b. Empty OOD slice MUST NOT pass gate for free
    res_no_ood = summarize_and_gate(PRESET_RECIPES["R0_dense8_int4_all"], [m_in], "264k", None)
    assert res_no_ood["verdict"] == "INCOMPLETE_MISSING_DOMAIN", f"Empty OOD leaked pass: {res_no_ood}"
    print("  [PASS] Empty OOD domain properly blocked from passing gate.")

    # 2c. Compare Weight-Only vs Weight+Act8 on synthetic model
    for rname in ("R1_dense8_int4_int2_sym", "R5_dense8_int2_clip_had", "R8_dense8_int2_clip_a8_exp"):
        r = PRESET_RECIPES[rname]
        with HybridFakeQuantContext(model, r) as ctx:
            q_in, qn_in = forward_logprobs(model, ids_in)
            ctx.assert_runtime_invocations()
        m = compute_slice_kld(ref_in, q_in, nll_in, qn_in, "mock_in", False)
        print(f"  Mock [{rname:<28}]: KLD={m.kld_mean:.5f} Top1={m.top1_agree*100:.1f}%")
        print_clip_diagnostics(ctx.clip_diags)

    # 2d. Exception mid-forward MUST restore all weights in __exit__
    model.fail_at_layer = 2
    caught = False
    try:
        with HybridFakeQuantContext(model, PRESET_RECIPES["R1_dense8_int4_int2_sym"]):
            _ = model(ids_in)
    except RuntimeError as e:
        caught = "Simulated mid-forward" in str(e)
    model.fail_at_layer = None
    assert caught, "Expected simulated exception did not fire"
    max_drift = max((model.state_dict()[k] - snap[k]).abs().max().item() for k in snap)
    assert max_drift == 0.0, f"Exception left quantized weights behind! max_drift={max_drift}"
    print(f"  [PASS] Exception-safe restoration verified (max_drift = {max_drift:.1e}).")

    # 2e. Unmatched parameter MUST trigger hard coverage assert
    model.rogue_weight = nn.Parameter(torch.randn(16, 16))
    caught_cov = False
    try:
        with HybridFakeQuantContext(model, PRESET_RECIPES["R0_dense8_int4_all"], strict_coverage=True):
            pass
    except RuntimeError as e:
        caught_cov = "HARD COVERAGE ASSERT FAILED" in str(e)
    del model.rogue_weight
    assert caught_cov, "Rogue unmatched weight was not caught by coverage assert!"
    print("  [PASS] Hard coverage assert caught unmatched parameter.")


# ---------------------------------------------------------------------------
# 11. Real Evaluation Runner
# ---------------------------------------------------------------------------

def load_eval_slices_jsonl(path: str, tokenizer, max_tokens: int) -> List[Tuple[str, bool, torch.Tensor]]:
    slices = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids = tokenizer(obj["text"], return_tensors="pt", truncation=True, max_length=max_tokens).input_ids
            slices.append((obj["name"], bool(obj.get("ood", False)), ids))
    return slices


def load_hot_experts(path: Optional[str], top_k: int) -> Optional[Set[Tuple[int, int]]]:
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {(int(x[0]), int(x[1])) for x in data[:top_k]}
    if isinstance(data, dict) and "ram_4p5_priority" in data:
        # Compatible with ert_manifest_option_c_hq3.json ([layer, expert] pairs or flat expert indices)
        out = set()
        for item in data["ram_4p5_priority"][:top_k]:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                out.add((int(item[0]), int(item[1])))
            else:
                fid = int(item)
                out.add((fid // QWEN4_ARCH["experts_per_layer"], fid % QWEN4_ARCH["experts_per_layer"]))
        return out
    ranked = sorted(data.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    out = set()
    for k, _ in ranked:
        m = re.match(r"L(\d+)[._]E(\d+)", k)
        if m:
            out.add((int(m.group(1)), int(m.group(2))))
    return out


def run_eval(args: argparse.Namespace, recipes: List[HybridRecipe], hot_set: Optional[Set[Tuple[int, int]]]) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Ensure R_ctrl_bf16 always runs first unless explicitly disabled
    if not args.skip_bf16_control and not any(r.is_bf16_control() for r in recipes):
        recipes = [PRESET_RECIPES["R_ctrl_bf16"]] + list(recipes)

    print(f"Loading BF16 parent model onto explicit device='{args.device}' (no offload): {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()
    assert_no_meta_or_offload(model)
    device0 = next(model.parameters()).device

    if args.q4_bundle:
        raw_slices, _bsha = load_q4_bundle_slices(args.q4_bundle)
        slices = [(n, ood, ids) for (n, ood, ids, _off, _ne) in raw_slices]
    else:
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        slices = load_eval_slices_jsonl(args.eval_jsonl, tok, args.max_tokens)

    model_fp = fingerprint_model(args.model, "bfloat16", str(device0))

    # 1. Compute or load content- & model-hashed BF16 reference log-probs
    refs: Dict[str, Tuple[torch.Tensor, float]] = {}
    for sname, is_ood, ids in slices:
        ckey = build_ref_cache_key(model_fp, sname, is_ood, ids)
        cfile = cache_dir / f"ref_{sname}_{ckey[:16]}.pt"
        if cfile.exists() and not args.recompute_ref:
            blob = torch.load(cfile, map_location="cpu", weights_only=True)
            if blob.get("cache_key") != ckey:
                raise RuntimeError(f"Cache key collision/mismatch in {cfile}; pass --recompute-ref.")
            refs[sname] = (blob["logp"], float(blob["nll"]))
            print(f"  [Cache Hit] {sname} ({ids.shape[1]} tok, sha={ckey[:12]})")
        else:
            t0 = time.time()
            lp, nll = forward_logprobs(model, ids.to(device0))
            torch.save({"cache_key": ckey, "logp": lp, "nll": nll}, cfile)
            refs[sname] = (lp, nll)
            print(f"  [BF16 Ref]  {sname} ({ids.shape[1]} tok, sha={ckey[:12]}) NLL={nll:.4f} in {time.time()-t0:.1f}s")

    # 2. Evaluate recipes with strict coverage + execution assert
    results_dump = []
    for r in recipes:
        t0 = time.time()
        slice_metrics: List[SliceMetrics] = []
        with HybridFakeQuantContext(
            model, r, hot_expert_set=hot_set,
            strict_coverage=not args.allow_partial_coverage,
            collect_sqnr=args.log_sqnr,
        ) as ctx:
            ctx.coverage.print_table(r.name)
            for sname, is_ood, ids in slices:
                q_lp, q_nll = forward_logprobs(model, ids.to(device0))
                ref_lp, ref_nll = refs[sname]
                slice_metrics.append(compute_slice_kld(ref_lp, q_lp, ref_nll, q_nll, sname, is_ood))
            ctx.assert_runtime_invocations()
            print_clip_diagnostics(ctx.clip_diags)
            if args.log_sqnr and ctx.sqnr_logs:
                print(f"  [SQNR Diagnostics for {r.name}]")
                for k, vals in sorted(ctx.sqnr_logs.items()):
                    print(f"    {k:<32}: mean={sum(vals)/len(vals):.2f} dB | min={min(vals):.2f} dB ({len(vals)} calls)")

        gate = summarize_and_gate(r, slice_metrics, args.context, hot_expert_set=hot_set)
        if r.is_bf16_control() and not gate["verdict"].startswith("CTRL_PASS"):
            raise RuntimeError(f"Mandatory BF16 control failed ({gate['verdict']}); aborting sweep.")
        print(f"  Elapsed: {time.time()-t0:.1f}s")
        results_dump.append({
            "recipe": dataclasses.asdict(r),
            "budget": compute_weight_budget(r, args.context, hot_expert_set=hot_set),
            "gate": gate,
            "slices": [dataclasses.asdict(m) for m in slice_metrics],
        })

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results_dump, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.out_json}")


# ---------------------------------------------------------------------------
# 12. CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Hardened Qwen4 INT8/INT4/INT2 Hybrid Quant Probe")
    p.add_argument("--mode", choices=["size", "self-test", "eval"], default="size")
    p.add_argument("--context", choices=["264k", "32k"], default="264k")
    p.add_argument("--recipes", nargs="*", default=list(PRESET_RECIPES.keys()))
    p.add_argument("--custom-recipe-json", type=str, default=None)
    p.add_argument("--model", type=str, default="/home/marcos/Downloads/qwen4_store/raw_bf16")
    p.add_argument("--device", type=str, default="cpu",
                   help="Explicit real device ('cpu', 'cuda:0'). Offload/device_map='auto' is intentionally disallowed.")
    p.add_argument("--q4-bundle", type=str, default=None,
                   help="Optional path to canonical eval_bundle.json (e.g. kld_bench/bundle/eval_bundle.json)")
    p.add_argument("--eval-jsonl", type=str, default="tools/oracle/eval_slices_4x.jsonl")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--cache-dir", type=str, default="/tmp/q4_int_probe_ref_cache")
    p.add_argument("--recompute-ref", action="store_true")
    p.add_argument("--expert-rank", type=str, default=None,
                   help="Sensitivity ranking JSON or ert_manifest_option_c_hq3.json (applied to BOTH size & eval)")
    p.add_argument("--hot-expert-k", type=int, default=2304)
    p.add_argument("--allow-partial-coverage", action="store_true")
    p.add_argument("--skip-bf16-control", action="store_true")
    p.add_argument("--log-sqnr", action="store_true")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    hot_set = load_hot_experts(args.expert_rank, args.hot_expert_k)
    if args.custom_recipe_json:
        raw = json.loads(Path(args.custom_recipe_json).read_text(encoding="utf-8"))
        recipes = [HybridRecipe(**item) for item in raw]
    else:
        recipes = [PRESET_RECIPES[k] for k in args.recipes]

    if args.mode == "size":
        print_size_matrix(recipes, args.context, hot_expert_set=hot_set)
    elif args.mode == "self-test":
        print_size_matrix(recipes, args.context, hot_expert_set=hot_set)
        run_self_test()
    elif args.mode == "eval":
        print_size_matrix(recipes, args.context, hot_expert_set=hot_set)
        run_eval(args, recipes, hot_set)


if __name__ == "__main__":
    main()
