#!/usr/bin/env python3
"""
q4_oracle_harness.py — Fail-Closed, Clock-Locked, Interleaved Decode + Logit-Parity +
Full-5-Slice KLD + Expert-Accounting Oracle Harness for Qwen4-35B-A3B (marcryzen-llinus).

Subcommands:
  preflight  Check (or apply with --apply as root) GPU DPM profile_peak, CPU performance
             governor, headless session, RLIMIT_MEMLOCK, and swap hygiene.
  baseline   Measure clock-locked run-to-run CV, snapshot baseline binary/shaders for
             future ABBA-interleaved evals, capture FP32 logit SHA-256 (memcmp-exact),
             enforce fail-closed telemetry + expert-execution invariant, optionally run
             Engram A/B noise isolation, and compute the swarm accept threshold.
  eval       Evaluate a candidate build against a locked baseline. Supports:
               - ABBA counterbalanced interleaved trials (default when baseline binary
                 snapshot exists, eliminating thermal/NVMe/page-cache session drift).
               - Stored-baseline staleness enforcement (halts after K candidates).
               - Fail-closed telemetry schema & steps*L*top_k expert-execution invariant.
               - Exact FP32 logit SHA-256 parity (0-ULP across 248,320 logits).
               - Two-stage KLD enforcement (fast prose filter -> mandatory ALL 5 slices
                 before ACCEPT; checks HQ-3, p99 KLD, max KLD, Top-1%, and actual mtp_depth).
  confirm    Independent fresh-trial ABBA confirmation gate to defeat multiple-comparisons
             winner's curse before promoting an accepted candidate to the new baseline.json.
  self-test  Comprehensive offline verification of all 14 accept, reject, fail-closed,
             silent-skip, interleaved, KLD-stage2, logit-1ULP, MTP, and confirm paths.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import resource
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_REPO = Path("/home/marcos/Downloads/inkling_mini_engine")
DEFAULT_STORE = Path("/home/marcos/Downloads/qwen4_store")
DEFAULT_DECODE_BIN = DEFAULT_REPO / "build" / "qwen4_decode"
DEFAULT_MODEL = DEFAULT_STORE / "qwen4_35b_a3b_dual.q4k"
DEFAULT_ENGRAM = DEFAULT_STORE / "qwen4_35b_a3b_q8_0.engram"
DEFAULT_KLD_SCRIPT = DEFAULT_REPO / "tools" / "oracle" / "q4_kld_benchmark.py"
DEFAULT_KLD_BUNDLE = DEFAULT_STORE / "kld_bench" / "bundle" / "eval_bundle.json"
DEFAULT_KLD_REF = DEFAULT_STORE / "kld_bench" / "bf16_ref.q4logits"

DEFAULT_PROMPT_TOKENS = (
    "785,6722,315,15235,11229,374,311,1855,4489,429,646,3535,311,3535,11,504,279,"
    "1196,315,279,1879,11,323,311,3535,279,1879,315,279,1196,13,576"
)

# Fail-closed required telemetry keys (canonical Q4DecodeTelemetry names and accepted aliases).
# Missing ANY group fails trial hygiene rather than silently defaulting to 0.
REQUIRED_TELEMETRY_KEY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "steps_executed": ("steps_executed", "steps"),
    "tokens_generated": ("tokens_generated", "emitted"),
    "dispatches_per_step": ("dispatches_per_step", "dispatches"),
    "decode_tok_s": ("decode_tok_s", "tok_s", "tokens_per_sec"),
    "avg_step_ms": ("avg_step_ms", "step_ms"),
    "pure_gpu_ms": ("pure_gpu_ms", "gpu_ms"),
    "cpu_compute_ms": ("cpu_compute_ms", "cpu_moe_ms"),
    "gpu_wait_ms": ("gpu_wait_ms",),
    "engram_wait_ms": ("engram_wait_ms", "engram_ms"),
    "total_vram_hits": ("total_vram_hits", "vram_hits"),
    "total_cpu_misses": ("total_cpu_misses", "cpu_misses"),
    "total_disk_misses": ("total_disk_misses", "disk_miss", "disk_misses"),
    "boundary_cpu_misses": ("boundary_cpu_misses", "bnd_cpu"),
    "interior_vram_hits": ("interior_vram_hits",),
    "interior_cpu_misses": ("interior_cpu_misses",),
    "engram_watchdog_trips": ("engram_watchdog_trips",),
    "moe_watchdog_trips": ("moe_watchdog_trips",),
    "hq2_promo_violations": ("hq2_promo_violations",),
    "dynamic_vk_allocs": ("dynamic_vk_allocs", "dyn_alloc"),
    "process_vm_swap_kib": ("process_vm_swap_kib", "vm_swap_kib", "vm_swap"),
    "major_faults": ("major_faults", "majflt"),
}


# ---------------------------------------------------------------------------
# Pure-Python Statistical Helpers (Zero External Dependencies)
# ---------------------------------------------------------------------------

def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _sample_std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    idx = (len(s) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def summarize_series(xs: Sequence[float]) -> Dict[str, float]:
    if not xs:
        return {
            "n": 0, "mean": 0.0, "std": 0.0, "cv_pct": 0.0,
            "median": 0.0, "iqr": 0.0, "min": 0.0, "p95": 0.0, "max": 0.0,
        }
    m = _mean(xs)
    sd = _sample_std(xs)
    cv_pct = (100.0 * sd / abs(m)) if abs(m) > 1e-12 else 0.0
    q25 = _percentile(xs, 0.25)
    q75 = _percentile(xs, 0.75)
    return {
        "n": len(xs),
        "mean": m,
        "std": sd,
        "cv_pct": cv_pct,
        "median": _percentile(xs, 0.50),
        "iqr": q75 - q25,
        "min": min(xs),
        "p95": _percentile(xs, 0.95),
        "max": max(xs),
    }


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return num / (dx * dy)


_T_CRIT_99_ONE_SIDED = {
    1: 31.821, 2: 6.965, 3: 4.541, 4: 3.747, 5: 3.365,
    6: 3.143, 7: 2.998, 8: 2.896, 9: 2.821, 10: 2.764,
    11: 2.718, 12: 2.681, 13: 2.650, 14: 2.624, 15: 2.602,
    16: 2.583, 18: 2.552, 20: 2.528, 25: 2.485, 30: 2.457,
    40: 2.423, 60: 2.390, 120: 2.358,
}

_T_CRIT_995_ONE_SIDED = {
    1: 63.657, 2: 9.925, 3: 5.841, 4: 4.604, 5: 4.032,
    6: 3.707, 7: 3.499, 8: 3.355, 9: 3.250, 10: 3.169,
    11: 3.106, 12: 3.055, 13: 3.012, 14: 2.977, 15: 2.947,
    16: 2.921, 18: 2.878, 20: 2.845, 25: 2.787, 30: 2.750,
    40: 2.704, 60: 2.660, 120: 2.617,
}

_T_CRIT_95_TWO_SIDED = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 18: 2.101, 20: 2.086, 25: 2.060, 30: 2.042,
    40: 2.021, 60: 2.000, 120: 1.980,
}


def _lookup_t_crit(df: float, table: Dict[int, float], z_inf: float) -> float:
    if df <= 1.0:
        return table[1]
    keys = sorted(table.keys())
    if df >= keys[-1]:
        return z_inf
    for i in range(len(keys) - 1):
        k0, k1 = keys[i], keys[i + 1]
        if k0 <= df <= k1:
            frac = (df - k0) / (k1 - k0)
            return table[k0] + frac * (table[k1] - table[k0])
    return z_inf


def welch_test(base_xs: Sequence[float], cand_xs: Sequence[float], alpha: float = 0.01) -> Dict[str, Any]:
    """Unpaired Welch one-sided test (positive delta means cand > base)."""
    n1, n2 = len(base_xs), len(cand_xs)
    m1, m2 = _mean(base_xs), _mean(cand_xs)
    v1 = (_sample_std(base_xs) ** 2) if n1 > 1 else 0.0
    v2 = (_sample_std(cand_xs) ** 2) if n2 > 1 else 0.0
    diff = m2 - m1
    rel_pct = (100.0 * diff / m1) if abs(m1) > 1e-12 else 0.0
    se = math.sqrt((v1 / max(n1, 1)) + (v2 / max(n2, 1)))
    if se <= 1e-12:
        t_stat = float("inf") if diff > 0 else (float("-inf") if diff < 0 else 0.0)
        df = float(max(n1 + n2 - 2, 1))
    else:
        t_stat = diff / se
        num = ((v1 / n1) + (v2 / n2)) ** 2
        den = 0.0
        if n1 > 1 and v1 > 0:
            den += ((v1 / n1) ** 2) / (n1 - 1)
        if n2 > 1 and v2 > 0:
            den += ((v2 / n2) ** 2) / (n2 - 1)
        df = (num / den) if den > 1e-18 else float(max(n1 + n2 - 2, 1))

    crit_table, z_inf = (_T_CRIT_995_ONE_SIDED, 2.576) if alpha <= 0.005 else (_T_CRIT_99_ONE_SIDED, 2.326)
    t_crit = _lookup_t_crit(df, crit_table, z_inf)
    t95_two = _lookup_t_crit(df, _T_CRIT_95_TWO_SIDED, 1.960)
    ci95_lo = diff - t95_two * se
    ci95_hi = diff + t95_two * se
    ci95_rel_lo = (100.0 * ci95_lo / m1) if abs(m1) > 1e-12 else 0.0
    ci95_rel_hi = (100.0 * ci95_hi / m1) if abs(m1) > 1e-12 else 0.0
    return {
        "test_type": "welch_unpaired",
        "alpha_one_sided": alpha,
        "base_mean": m1,
        "cand_mean": m2,
        "diff": diff,
        "rel_pct": rel_pct,
        "se": se,
        "t_stat": t_stat,
        "df": df,
        "t_crit_one_sided": t_crit,
        "significant_one_sided": bool(t_stat >= t_crit),
        "ci95_rel_pct": [ci95_rel_lo, ci95_rel_hi],
    }


def paired_t_test(base_xs: Sequence[float], cand_xs: Sequence[float], alpha: float = 0.01) -> Dict[str, Any]:
    """Paired one-sided t-test for ABBA-interleaved trials (cancels session/thermal drift)."""
    n = min(len(base_xs), len(cand_xs))
    diffs = [cand_xs[i] - base_xs[i] for i in range(n)]
    rel_diffs_pct = [
        (100.0 * (cand_xs[i] - base_xs[i]) / base_xs[i]) if abs(base_xs[i]) > 1e-12 else 0.0
        for i in range(n)
    ]
    m1, m2 = _mean(base_xs[:n]), _mean(cand_xs[:n])
    md = _mean(diffs)
    sd = _sample_std(diffs)
    se = (sd / math.sqrt(n)) if n > 0 else 0.0
    df = float(max(n - 1, 1))
    if se <= 1e-12:
        t_stat = float("inf") if md > 0 else (float("-inf") if md < 0 else 0.0)
    else:
        t_stat = md / se
    crit_table, z_inf = (_T_CRIT_995_ONE_SIDED, 2.576) if alpha <= 0.005 else (_T_CRIT_99_ONE_SIDED, 2.326)
    t_crit = _lookup_t_crit(df, crit_table, z_inf)
    t95_two = _lookup_t_crit(df, _T_CRIT_95_TWO_SIDED, 1.960)
    ci95_lo = md - t95_two * se
    ci95_hi = md + t95_two * se
    rel_pct = (100.0 * md / m1) if abs(m1) > 1e-12 else 0.0
    ci95_rel_lo = (100.0 * ci95_lo / m1) if abs(m1) > 1e-12 else 0.0
    ci95_rel_hi = (100.0 * ci95_hi / m1) if abs(m1) > 1e-12 else 0.0
    return {
        "test_type": "paired_interleaved",
        "alpha_one_sided": alpha,
        "n_pairs": n,
        "base_mean": m1,
        "cand_mean": m2,
        "diff": md,
        "diff_std": sd,
        "paired_cv_pct": (100.0 * sd / abs(m1)) if abs(m1) > 1e-12 else 0.0,
        "rel_pct": rel_pct,
        "mean_pair_rel_pct": _mean(rel_diffs_pct),
        "se": se,
        "t_stat": t_stat,
        "df": df,
        "t_crit_one_sided": t_crit,
        "significant_one_sided": bool(t_stat >= t_crit),
        "ci95_rel_pct": [ci95_rel_lo, ci95_rel_hi],
    }


def derive_swarm_threshold(cv_pct: float, n_trials: int, max_cv_pct: float = 2.0) -> Dict[str, Any]:
    df = max(2 * (n_trials - 1), 1)
    t99 = _lookup_t_crit(float(df), _T_CRIT_99_ONE_SIDED, 2.326)
    welch_99_mean_pct = t99 * math.sqrt(2.0 / max(n_trials, 1)) * cv_pct
    conservative_3sigma_pct = 3.0 * cv_pct
    recommended_accept_pct = round(max(conservative_3sigma_pct, welch_99_mean_pct, 1.0), 3)
    noise_ok = cv_pct <= max_cv_pct
    return {
        "baseline_cv_pct": round(cv_pct, 4),
        "n_trials": n_trials,
        "max_allowed_cv_pct": max_cv_pct,
        "status": "READY_FOR_SWARM" if noise_ok else "HOLD_FIX_HOST_NOISE",
        "welch_99_mean_threshold_pct": round(welch_99_mean_pct, 3),
        "conservative_3sigma_pct": round(conservative_3sigma_pct, 3),
        "recommended_accept_pct": recommended_accept_pct,
        "guidance": (
            f"CV={cv_pct:.2f}% <= {max_cv_pct:.1f}%: clock-locked noise floor is tight. "
            f"Set swarm accept threshold to >= +{recommended_accept_pct:.2f}% "
            f"(Welch 99% mean gate = +{welch_99_mean_pct:.2f}%, 3xCV floor = +{conservative_3sigma_pct:.2f}%)."
            if noise_ok
            else
            f"CV={cv_pct:.2f}% > {max_cv_pct:.1f}% (3xCV = {conservative_3sigma_pct:.2f}%): "
            f"HOLD swarm searches for <6% gains; isolate and fix host-side noise first."
        ),
    }


# ---------------------------------------------------------------------------
# Sysfs / Hardware Clock-Lock & System Hygiene Inspection
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _parse_dpm_table(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {"raw": None, "levels": [], "active_idx": None, "active_mhz": None, "max_idx": None, "max_mhz": None}
    levels: List[Tuple[int, int, bool]] = []
    active_idx = None
    active_mhz = None
    for line in raw.splitlines():
        m = re.match(r"^\s*(\d+):\s*(\d+)\s*[Mm][Hh][Zz]\s*(\*)?", line)
        if m:
            idx = int(m.group(1))
            mhz = int(m.group(2))
            is_active = bool(m.group(3))
            levels.append((idx, mhz, is_active))
            if is_active:
                active_idx = idx
                active_mhz = mhz
    max_idx, max_mhz = (levels[-1][0], levels[-1][1]) if levels else (None, None)
    return {
        "raw": raw,
        "levels": [{"idx": i, "mhz": f, "active": a} for i, f, a in levels],
        "active_idx": active_idx,
        "active_mhz": active_mhz,
        "max_idx": max_idx,
        "max_mhz": max_mhz,
        "at_max": bool(active_mhz is not None and max_mhz is not None and active_mhz >= max_mhz),
    }


def detect_amdgpu_card(sysfs_root: Path = Path("/sys"), preferred_card: Optional[str] = None) -> Optional[Path]:
    drm_dir = sysfs_root / "class" / "drm"
    if preferred_card:
        p = drm_dir / preferred_card / "device"
        if (p / "power_dpm_force_performance_level").exists():
            return p
    if not drm_dir.exists():
        return None
    for card_dir in sorted(drm_dir.glob("card[0-9]*")):
        if "-" in card_dir.name:
            continue
        dev = card_dir / "device"
        vendor = _read_text(dev / "vendor")
        if (dev / "power_dpm_force_performance_level").exists() and (vendor in (None, "0x1002")):
            return dev
    return None


def sample_gpu_state(sysfs_root: Path = Path("/sys"), preferred_card: Optional[str] = None) -> Dict[str, Any]:
    dev = detect_amdgpu_card(sysfs_root, preferred_card)
    if dev is None:
        return {"found": False, "device_path": None}
    perf_level = _read_text(dev / "power_dpm_force_performance_level")
    sclk = _parse_dpm_table(_read_text(dev / "pp_dpm_sclk"))
    mclk = _parse_dpm_table(_read_text(dev / "pp_dpm_mclk"))
    temps_c: Dict[str, float] = {}
    hwmon_dir = dev / "hwmon"
    if hwmon_dir.exists():
        for hm in sorted(hwmon_dir.glob("hwmon*")):
            for tfile in sorted(hm.glob("temp*_input")):
                val = _read_text(tfile)
                lbl = _read_text(tfile.with_name(tfile.name.replace("_input", "_label"))) or tfile.stem
                if val and val.isdigit():
                    temps_c[lbl] = round(int(val) / 1000.0, 1)
    return {
        "found": True,
        "device_path": str(dev),
        "card": dev.parent.name,
        "perf_level": perf_level,
        "sclk": sclk,
        "mclk": mclk,
        "temps_c": temps_c,
    }


def sample_cpu_state(sysfs_root: Path = Path("/sys")) -> Dict[str, Any]:
    cpu_root = sysfs_root / "devices" / "system" / "cpu"
    governors: Dict[str, str] = {}
    drivers: set[str] = set()
    epps: set[str] = set()
    cur_khz: List[int] = []
    if cpu_root.exists():
        for cdir in sorted(cpu_root.glob("cpu[0-9]*")):
            cpufreq = cdir / "cpufreq"
            if not cpufreq.exists():
                continue
            gov = _read_text(cpufreq / "scaling_governor")
            if gov:
                governors[cdir.name] = gov
            drv = _read_text(cpufreq / "scaling_driver")
            if drv:
                drivers.add(drv)
            epp = _read_text(cpufreq / "energy_performance_preference")
            if epp:
                epps.add(epp)
            khz = _read_text(cpufreq / "scaling_cur_freq")
            if khz and khz.isdigit():
                cur_khz.append(int(khz))
    boost = _read_text(cpu_root / "cpufreq" / "boost")
    smt_active = _read_text(cpu_root / "smt" / "active")
    unique_govs = sorted(set(governors.values()))
    return {
        "n_cpufreq_cpus": len(governors),
        "drivers": sorted(drivers),
        "governors_unique": unique_govs,
        "all_performance": bool(governors) and unique_govs == ["performance"],
        "epp_unique": sorted(epps),
        "boost": boost,
        "smt_active": smt_active,
        "cur_mhz_min": round(min(cur_khz) / 1000.0, 1) if cur_khz else None,
        "cur_mhz_max": round(max(cur_khz) / 1000.0, 1) if cur_khz else None,
    }


def sample_host_hygiene(proc_root: Path = Path("/proc")) -> Dict[str, Any]:
    meminfo_raw = _read_text(proc_root / "meminfo") or ""
    mem: Dict[str, int] = {}
    for line in meminfo_raw.splitlines():
        m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
        if m:
            mem[m.group(1)] = int(m.group(2))
    soft_mlock, hard_mlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    swap_total = mem.get("SwapTotal", 0)
    swap_free = mem.get("SwapFree", 0)
    return {
        "wayland_display": os.environ.get("WAYLAND_DISPLAY") or None,
        "x11_display": os.environ.get("DISPLAY") or None,
        "is_headless_tty": not bool(os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")),
        "mem_available_mib": round(mem.get("MemAvailable", 0) / 1024.0, 1),
        "swap_total_kib": swap_total,
        "swap_used_kib": max(swap_total - swap_free, 0),
        "rlimit_memlock_soft": "unlimited" if soft_mlock == resource.RLIM_INFINITY else soft_mlock,
        "rlimit_memlock_hard": "unlimited" if hard_mlock == resource.RLIM_INFINITY else hard_mlock,
    }


def apply_clock_locks(
    sysfs_root: Path = Path("/sys"),
    preferred_card: Optional[str] = None,
    gpu_level: str = "profile_peak",
    cpu_governor: str = "performance",
) -> List[str]:
    notes: List[str] = []
    dev = detect_amdgpu_card(sysfs_root, preferred_card)
    if dev is not None:
        p = dev / "power_dpm_force_performance_level"
        p.write_text(gpu_level + "\n", encoding="utf-8")
        notes.append(f"Set {p} -> {gpu_level}")
    else:
        notes.append("WARNING: No amdgpu card found under sysfs; skipped GPU DPM lock.")

    cpu_root = sysfs_root / "devices" / "system" / "cpu"
    n_gov = 0
    for gfile in sorted(cpu_root.glob("cpu[0-9]*/cpufreq/scaling_governor")):
        gfile.write_text(cpu_governor + "\n", encoding="utf-8")
        n_gov += 1
        epp = gfile.with_name("energy_performance_preference")
        if epp.exists() and cpu_governor == "performance":
            try:
                epp.write_text("performance\n", encoding="utf-8")
            except OSError:
                pass
    notes.append(f"Set scaling_governor={cpu_governor} on {n_gov} CPUs")
    return notes


def check_preflight(
    sysfs_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    preferred_card: Optional[str] = None,
    require_gpu_levels: Sequence[str] = ("profile_peak",),
    require_cpu_perf: bool = True,
    require_headless: bool = True,
    strict: bool = True,
    require_max_mclk: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    gpu = sample_gpu_state(sysfs_root, preferred_card)
    cpu = sample_cpu_state(sysfs_root)
    host = sample_host_hygiene(proc_root)
    failures: List[str] = []
    warnings: List[str] = []

    if not gpu.get("found"):
        failures.append("No amdgpu sysfs device found (pass --drm-card card1 or --no-strict-clocks).")
    else:
        lvl = gpu.get("perf_level")
        if lvl not in require_gpu_levels:
            failures.append(
                f"GPU DPM level is '{lvl}', expected one of {list(require_gpu_levels)}. "
                f"Run: echo {require_gpu_levels[0]} | sudo tee {gpu['device_path']}/power_dpm_force_performance_level"
            )
        if gpu["mclk"].get("max_mhz") and not gpu["mclk"].get("at_max"):
            if not require_max_mclk:
                warnings.append(
                    f"GPU MCLK max check disabled (--no-require-max-mclk): "
                    f"active={gpu['mclk'].get('active_mhz')} MHz vs max {gpu['mclk'].get('max_mhz')} MHz."
                )
            elif gpu["mclk"].get("active_mhz") is None and gpu.get("perf_level") in ("profile_peak", "high"):
                warnings.append(
                    f"GPU MCLK idle readout None MHz (no '*' under {gpu.get('perf_level')}; max {gpu['mclk']['max_mhz']} MHz)."
                )
            else:
                failures.append(
                    f"GPU MCLK not at max ({gpu['mclk']['active_mhz']} MHz vs max {gpu['mclk']['max_mhz']} MHz)."
                )
        if lvl == "profile_peak" and gpu["sclk"].get("max_mhz") and not gpu["sclk"].get("at_max"):
            warnings.append(
                f"GPU SCLK idle readout {gpu['sclk']['active_mhz']} MHz < max {gpu['sclk']['max_mhz']} MHz."
            )

    if require_cpu_perf and cpu["n_cpufreq_cpus"] > 0 and not cpu["all_performance"]:
        failures.append(
            f"CPU scaling_governor is {cpu['governors_unique']}, expected ['performance']. "
            "Run: echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
        )

    if require_headless and not host["is_headless_tty"]:
        failures.append(
            f"Desktop session detected (WAYLAND_DISPLAY={host['wayland_display']}, DISPLAY={host['x11_display']}). "
            "Run from Headless TTY or pass --allow-wayland."
        )

    if host["swap_used_kib"] > 0:
        warnings.append(f"System swap currently in use: {host['swap_used_kib']} KiB (process VmSwap must still be 0).")

    ok = (len(failures) == 0) if strict else True
    return ok, {
        "ok": ok,
        "strict": strict,
        "failures": failures,
        "warnings": warnings,
        "gpu": gpu,
        "cpu": cpu,
        "host": host,
    }


# ---------------------------------------------------------------------------
# Binary Snapshotting, .q4rtr v1 Parser, Logit Hashing, & Fail-Closed Telemetry
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_metadata(repo_dir: Path) -> Dict[str, Any]:
    if not (repo_dir / ".git").exists():
        return {"commit": None, "branch": None, "dirty": None}
    def _run(cmd: List[str]) -> Optional[str]:
        try:
            res = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, check=True)
            return res.stdout.strip()
        except Exception:
            return None
    return {
        "commit": _run(["git", "rev-parse", "--short=12", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def snapshot_baseline_artifacts(
    decode_bin: Path,
    shader_dir: Optional[Path],
    snapshot_dir: Path,
) -> Dict[str, Optional[str]]:
    """Copy baseline binary (and optional compiled SPIR-V shader dir) for ABBA interleaving."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snap_bin = snapshot_dir / decode_bin.name
    shutil.copy2(decode_bin, snap_bin)
    snap_bin.chmod(decode_bin.stat().st_mode)
    snap_shaders = None
    if shader_dir is not None and shader_dir.exists():
        dst = snapshot_dir / "shaders"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(shader_dir, dst)
        snap_shaders = str(dst)
    return {"snapshot_bin": str(snap_bin), "snapshot_shader_dir": snap_shaders}


def parse_q4rtr_summary(rtr_path: Path) -> Dict[str, Any]:
    data = rtr_path.read_bytes()
    if len(data) < 128 or data[:8] != b"Q4RT0001":
        raise ValueError(f"Invalid .q4rtr v1 file: {rtr_path}")
    version, _flags = struct.unpack_from("<II", data, 0x08)
    num_tokens, num_layers, top_k, _experts_per_layer, rec_bytes, _meta_bytes = struct.unpack_from(
        "<6I", data, 0x30
    )
    records_offset, _token_meta_offset = struct.unpack_from("<QQ", data, 0x48)
    n_recs = num_tokens * num_layers
    rec_end = records_offset + n_recs * rec_bytes
    rec_slice = data[records_offset:min(rec_end, len(data))]
    routing_sha = hashlib.sha256(rec_slice).hexdigest()

    unique_experts_per_layer: Dict[int, set[int]] = {}
    entropies: List[float] = []
    if rec_bytes >= 32 and top_k <= 8:
        for i in range(min(n_recs, len(rec_slice) // rec_bytes)):
            off = i * rec_bytes
            eids = struct.unpack_from("<8B", rec_slice, off)
            layer_id, _ltype, _rflags, entropy = struct.unpack_from("<BBHf", rec_slice, off + 24)
            unique_experts_per_layer.setdefault(layer_id, set()).update(eids[:top_k])
            if math.isfinite(entropy):
                entropies.append(entropy)

    mean_unique_interior = (
        _mean([len(s) for lid, s in unique_experts_per_layer.items() if 2 <= lid <= 37])
        if any(2 <= lid <= 37 for lid in unique_experts_per_layer)
        else 0.0
    )
    return {
        "version": version,
        "num_tokens": num_tokens,
        "num_layers": num_layers,
        "top_k": top_k,
        "record_bytes": rec_bytes,
        "routing_records_sha256": routing_sha,
        "mean_unique_experts_per_interior_layer": round(mean_unique_interior, 2),
        "mean_router_entropy": round(_mean(entropies), 4) if entropies else 0.0,
    }


def _pick_present(d: Dict[str, Any], keys: Sequence[str]) -> Tuple[bool, Any]:
    for k in keys:
        if k in d and d[k] is not None:
            return True, d[k]
    return False, None


def normalize_telemetry(
    raw_json: Dict[str, Any],
    stdout: str,
    stderr: str,
    wall_ms: float,
    mtp_depth: int = 0,
    strict_schema: bool = True,
) -> Dict[str, Any]:
    """
    Fail-closed parser for Q4DecodeTelemetry JSON.
      - Never silently defaults missing hygiene/accounting keys to 0 when strict_schema=True.
      - Never silently inverts decode_tok_s -> avg_step_ms when mtp_depth > 0.
    """
    if not isinstance(raw_json, dict) or not raw_json:
        if strict_schema:
            raise ValueError("Empty or missing --telemetry-json payload (fail-closed).")
        raw_json = {}
    src = raw_json.get("telemetry", raw_json) if isinstance(raw_json.get("telemetry"), dict) else raw_json

    missing_keys: List[str] = []
    values: Dict[str, Any] = {}
    for canonical, aliases in REQUIRED_TELEMETRY_KEY_GROUPS.items():
        ok, val = _pick_present(src, aliases)
        if not ok:
            missing_keys.append(canonical)
            values[canonical] = None
        else:
            values[canonical] = val

    if strict_schema and missing_keys:
        raise KeyError(
            f"Telemetry JSON missing required keys (fail-closed): {missing_keys}"
        )

    def _flt(name: str, default: float = 0.0) -> float:
        v = values.get(name)
        return float(v) if v is not None else default

    def _int(name: str, default: int = 0) -> int:
        v = values.get(name)
        return int(v) if v is not None else default

    def _opt_int(aliases: Sequence[str], default: int = 0) -> int:
        ok, v = _pick_present(src, aliases)
        return int(v) if ok else default

    def _opt_flt(aliases: Sequence[str], default: float = 0.0) -> float:
        ok, v = _pick_present(src, aliases)
        return float(v) if ok else default

    steps_executed = _int("steps_executed")
    tokens_generated = _int("tokens_generated")
    decode_tok_s = _flt("decode_tok_s")
    avg_step_ms = _flt("avg_step_ms")

    # Gate 1000/tok_s fallback strictly to mtp_depth == 0
    if avg_step_ms <= 0.0:
        if mtp_depth == 0 and decode_tok_s > 0.0:
            avg_step_ms = 1000.0 / decode_tok_s
        else:
            raise ValueError(
                f"avg_step_ms missing or <= 0 at mtp_depth={mtp_depth} (decode_tok_s={decode_tok_s:.3f}); "
                "refusing silent inversion."
            )
    if decode_tok_s <= 0.0:
        if mtp_depth == 0 and avg_step_ms > 0.0:
            decode_tok_s = 1000.0 / avg_step_ms
        else:
            raise ValueError(
                f"decode_tok_s missing or <= 0 at mtp_depth={mtp_depth} (avg_step_ms={avg_step_ms:.3f}); "
                "refusing silent inversion."
            )

    mean_acc = (
        float(tokens_generated) / float(steps_executed)
        if (steps_executed > 0 and tokens_generated > 0)
        else (1.0 if mtp_depth == 0 else 0.0)
    )

    pure_gpu_ms = _flt("pure_gpu_ms")
    cpu_compute_ms = _flt("cpu_compute_ms")
    gpu_wait_ms = _flt("gpu_wait_ms")
    engram_wait_ms = _flt("engram_wait_ms")
    host_residual_ms = (
        avg_step_ms - (pure_gpu_ms + gpu_wait_ms)
        if (avg_step_ms > 0.0 and (pure_gpu_ms > 0.0 or gpu_wait_ms > 0.0))
        else 0.0
    )

    vram_hits = _int("total_vram_hits")
    cpu_misses = _int("total_cpu_misses")
    disk_misses = _int("total_disk_misses")
    bnd_cpu_misses = _int("boundary_cpu_misses")
    int_vram_hits = _int("interior_vram_hits")
    int_cpu_misses = _int("interior_cpu_misses")
    skipped_disk = _opt_int(("skipped_disk_count",), 0)
    eng_hits = _opt_int(("engram_cache_hits",), 0)
    eng_misses = _opt_int(("engram_cache_misses",), 0)

    int_tot = int_vram_hits + int_cpu_misses
    tot_exp = vram_hits + cpu_misses + disk_misses
    eng_tot = eng_hits + eng_misses

    combined_log = stdout + "\n" + stderr
    ok_gen, gen_tokens = _pick_present(raw_json, ("generated_tokens", "output_tokens", "tokens_out"))
    if not ok_gen:
        m = re.search(r"(?:GENERATED_TOKENS:|Generated\s+\d+[^:]*:)\s*([0-9 ]+)", combined_log)
        if m:
            gen_tokens = [int(x) for x in m.group(1).strip().split() if x.isdigit()]
    tokens_sha = (
        hashlib.sha256(json.dumps(gen_tokens).encode("utf-8")).hexdigest()
        if gen_tokens is not None
        else hashlib.sha256(stdout.encode("utf-8")).hexdigest()
    )

    return {
        "missing_required_keys": missing_keys,
        "steps_executed": steps_executed,
        "tokens_generated": tokens_generated,
        "mean_acc": round(mean_acc, 4),
        "dispatches_per_step": _int("dispatches_per_step"),
        "decode_tok_s": decode_tok_s,
        "avg_step_ms": avg_step_ms,
        "pure_gpu_ms": pure_gpu_ms,
        "cpu_compute_ms": cpu_compute_ms,
        "gpu_wait_ms": gpu_wait_ms,
        "engram_wait_ms": engram_wait_ms,
        "host_residual_ms": host_residual_ms,
        "wall_ms": wall_ms,
        "lm_head_gb_s": _opt_flt(("lm_head_gb_s",), 0.0),
        "total_vram_hits": vram_hits,
        "total_cpu_misses": cpu_misses,
        "total_disk_misses": disk_misses,
        "skipped_disk_count": skipped_disk,
        "executed_experts": vram_hits + cpu_misses,
        "accounted_experts": tot_exp,
        "boundary_cpu_misses": bnd_cpu_misses,
        "interior_vram_hits": int_vram_hits,
        "interior_cpu_misses": int_cpu_misses,
        "interior_vram_hit_pct": (100.0 * int_vram_hits / int_tot) if int_tot > 0 else 0.0,
        "overall_vram_hit_pct": (100.0 * vram_hits / tot_exp) if tot_exp > 0 else 0.0,
        "engram_cache_hits": eng_hits,
        "engram_cache_misses": eng_misses,
        "engram_hit_pct": (100.0 * eng_hits / eng_tot) if eng_tot > 0 else 0.0,
        "engram_watchdog_trips": _int("engram_watchdog_trips"),
        "moe_watchdog_trips": _int("moe_watchdog_trips"),
        "hq2_promo_violations": _int("hq2_promo_violations"),
        "dynamic_vk_allocs": _int("dynamic_vk_allocs"),
        "process_vm_swap_kib": _int("process_vm_swap_kib"),
        "swap_delta_kib": _opt_int(("swap_delta_kib",), 0),
        "major_faults": _int("major_faults"),
        "mtp_draft_tokens": _opt_int(("mtp_draft_tokens",), 0),
        "mtp_accepted_tokens": _opt_int(("mtp_accepted_tokens", "mtp_accepted_drafts"), 0),
        "mtp_rollbacks": _opt_int(("mtp_rollbacks",), 0),
        "generated_tokens": gen_tokens,
        "output_fingerprint": tokens_sha,
    }


def load_prompt_tokens_from_bundle(bundle_path: Path, slice_name: str = "prose", n_tokens: int = 32) -> str:
    try:
        b = json.loads(bundle_path.read_text(encoding="utf-8"))
        slices = b.get("slices", [])
        chosen = next((s for s in slices if s.get("name") == slice_name), slices[0] if slices else None)
        if chosen is None:
            raise ValueError(f"No slices found in {bundle_path}")
        if "tokens" in chosen and isinstance(chosen["tokens"], list):
            ids = [int(x) for x in chosen["tokens"][:n_tokens]]
            if not ids:
                raise ValueError("Empty inline token list in bundle slice")
            return ",".join(str(x) for x in ids)
        tok_file = chosen.get("tokens_file") or b.get("tokens_file") or "eval_tokens.u32"
        tok_path = Path(tok_file)
        if not tok_path.is_absolute():
            tok_path = bundle_path.parent / tok_path
        offset = int(chosen.get("token_offset", 0))
        count = min(int(chosen.get("num_tokens", n_tokens)), n_tokens)
        raw = tok_path.read_bytes()
        ids = list(struct.unpack_from(f"<{count}I", raw, offset * 4))
        return ",".join(str(x) for x in ids)
    except (OSError, json.JSONDecodeError, struct.error, ValueError) as exc:
        print(
            f"[WARNING] Failed to load prompt tokens from {bundle_path} ({exc}); "
            "falling back to DEFAULT_PROMPT_TOKENS.",
            file=sys.stderr,
        )
        return DEFAULT_PROMPT_TOKENS


def capture_fp32_logit_fingerprint(
    decode_bin: Path,
    model_path: Path,
    engram_path: Optional[Path],
    no_engram: bool,
    mode: str,
    mtp_depth: int,
    tokens_csv: str,
    shader_dir: Optional[Path],
    extra_args: Sequence[str],
    work_dir: Path,
    tag: str,
    vocab_size: int = 248320,
) -> Dict[str, Any]:
    """
    Dump raw FP32 logits via qwen4_decode --tokens-in <u32> --dump-logits <bin>,
    verify exact byte length = (T-1) * vocab_size * 4, verify 0 NaN/INF, and return
    the bit-exact SHA-256 hash (equivalent to memcmp == 0 over all 248,320 logits/pos).
    """
    tok_ids = [int(x.strip()) for x in tokens_csv.split(",") if x.strip()]
    if len(tok_ids) < 2:
        raise ValueError("Logit parity capture requires at least 2 prompt tokens.")
    tok_u32 = work_dir / f"logit_prompt_{tag}.u32"
    logits_bin = work_dir / f"logits_{tag}.f32"
    tok_u32.write_bytes(struct.pack(f"<{len(tok_ids)}I", *tok_ids))

    cmd = [
        str(decode_bin),
        "--model", str(model_path),
        "--mode", mode,
        "--mtp-depth", str(mtp_depth),
        "--tokens-in", str(tok_u32),
        "--dump-logits", str(logits_bin),
    ]
    if no_engram:
        cmd.append("--no-engram")
    elif engram_path is not None:
        cmd.extend(["--engram", str(engram_path)])
    if shader_dir is not None:
        cmd.extend(["--shader-dir", str(shader_dir)])
    cmd.extend(extra_args)

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not logits_bin.exists():
        raise RuntimeError(
            f"FP32 logit capture failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(shlex.quote(c) for c in cmd)}\n"
            f"STDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}"
        )

    n_pos = len(tok_ids) - 1
    actual_bytes = logits_bin.stat().st_size
    if actual_bytes == 0 or (actual_bytes % 4) != 0:
        raise ValueError(f"Invalid FP32 logit dump size: {actual_bytes} bytes")
    if (actual_bytes % (n_pos * 4)) != 0:
        raise ValueError(f"Logit dump size {actual_bytes} not divisible by n_pos*4 ({n_pos * 4})")
    inferred_vocab = actual_bytes // (n_pos * 4)
    if vocab_size > 0 and inferred_vocab != vocab_size:
        # Allow smaller synthetic vocab in self-test when vocab_size=0, otherwise enforce exact vocab
        raise ValueError(f"Logit dump vocab mismatch: got {inferred_vocab}, expected {vocab_size}")

    h = hashlib.sha256()
    nan_inf_count = 0
    with logits_bin.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            # Fast IEEE-754 FP32 exponent==0xFF check (NaN/INF)
            n_f = len(chunk) // 4
            for (u32,) in struct.iter_unpack("<I", chunk[: n_f * 4]):
                if (u32 & 0x7F800000) == 0x7F800000:
                    nan_inf_count += 1

    return {
        "n_positions": n_pos,
        "vocab_size": inferred_vocab,
        "bytes": actual_bytes,
        "nan_inf_count": nan_inf_count,
        "mtp_depth": mtp_depth,
        "fp32_logits_sha256": h.hexdigest(),
    }


# ---------------------------------------------------------------------------
# Expert Execution Invariant & Trial Runner
# ---------------------------------------------------------------------------

def resolve_boundary_miss_limit(
    allow_boundary_demote: bool,
    max_boundary_cpu_misses: Optional[int],
) -> Optional[int]:
    if max_boundary_cpu_misses is not None:
        return max_boundary_cpu_misses
    if allow_boundary_demote:
        return None
    return 0


def check_expert_execution_invariant(
    tel: Dict[str, Any],
    mtp_depth: int,
    moe_layers: int,
    top_k: int,
    rtr_summary: Optional[Dict[str, Any]],
) -> Optional[str]:
    """
    Verify executed experts (vram_hits + cpu_misses) matches steps * num_layers * top_k.
    Catches silent LOC_DISK_ONLY expert-skipping bugs (e.g., the Wayland 39.94 tok/s artifact).
    """
    layers = int(rtr_summary["num_layers"]) if (rtr_summary and rtr_summary.get("num_layers")) else moe_layers
    tk = int(rtr_summary["top_k"]) if (rtr_summary and rtr_summary.get("top_k")) else top_k
    steps = tel["steps_executed"]
    if steps <= 0:
        return f"expert_invariant_failed: steps_executed={steps} <= 0"

    executed = tel["total_vram_hits"] + tel["total_cpu_misses"]
    accounted = executed + tel["total_disk_misses"]

    if mtp_depth == 0:
        expected = steps * layers * tk
        if executed != expected:
            return (
                f"expert_execution_invariant_failed (M=1): executed={executed} "
                f"(vram={tel['total_vram_hits']} + cpu={tel['total_cpu_misses']}, "
                f"disk_miss={tel['total_disk_misses']}, accounted={accounted}) "
                f"!= expected={expected} ({steps} steps * {layers} layers * {tk} top_k)"
            )
    else:
        min_expected = steps * layers * tk
        max_expected = steps * (mtp_depth + 1) * layers * tk
        if executed < min_expected or executed > max_expected:
            return (
                f"expert_execution_invariant_failed (mtp_depth={mtp_depth}): executed={executed} "
                f"outside [{min_expected}, {max_expected}] for {steps} steps * {layers} layers * {tk} top_k"
            )
    return None


def run_single_trial(
    decode_bin: Path,
    model_path: Path,
    engram_path: Optional[Path],
    no_engram: bool,
    mode: str,
    mtp_depth: int,
    tokens_csv: str,
    max_new_tokens: int,
    shader_dir: Optional[Path],
    extra_args: Sequence[str],
    work_dir: Path,
    trial_tag: str,
    capture_trace: bool,
    sysfs_root: Path,
    drm_card: Optional[str],
    expected_gpu_levels: Sequence[str],
    max_boundary_cpu_misses: Optional[int],
    moe_layers: int,
    top_k: int,
) -> Dict[str, Any]:
    tel_path = work_dir / f"telemetry_{trial_tag}.json"
    rtr_path = work_dir / f"trace_{trial_tag}.q4rtr" if capture_trace else None

    cmd = [
        str(decode_bin),
        "--model", str(model_path),
        "--mode", mode,
        "--mtp-depth", str(mtp_depth),
        "--tokens", tokens_csv,
        "--max-new-tokens", str(max_new_tokens),
        "--greedy",
        "--no-stop-eos",
        "--telemetry-json", str(tel_path),
    ]
    if no_engram:
        cmd.append("--no-engram")
    elif engram_path is not None:
        cmd.extend(["--engram", str(engram_path)])
    if shader_dir is not None:
        cmd.extend(["--shader-dir", str(shader_dir)])
    if rtr_path is not None:
        cmd.extend(["--trace-out", str(rtr_path)])
    cmd.extend(extra_args)

    gpu_before = sample_gpu_state(sysfs_root, drm_card)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    gpu_after = sample_gpu_state(sysfs_root, drm_card)

    if proc.returncode != 0:
        raise RuntimeError(
            f"qwen4_decode failed (rc={proc.returncode}) on {trial_tag}:\n"
            f"CMD: {' '.join(shlex.quote(c) for c in cmd)}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    hygiene_violations: List[str] = []
    if not tel_path.exists():
        hygiene_violations.append(f"telemetry_json_missing: {tel_path}")
        raw_tel: Dict[str, Any] = {}
        tel = normalize_telemetry(raw_tel, proc.stdout, proc.stderr, wall_ms, mtp_depth=mtp_depth, strict_schema=False)
    else:
        raw_tel = json.loads(tel_path.read_text(encoding="utf-8"))
        try:
            tel = normalize_telemetry(raw_tel, proc.stdout, proc.stderr, wall_ms, mtp_depth=mtp_depth, strict_schema=True)
        except KeyError as exc:
            hygiene_violations.append(f"telemetry_schema_fail_closed: {exc}")
            tel = normalize_telemetry(raw_tel, proc.stdout, proc.stderr, wall_ms, mtp_depth=mtp_depth, strict_schema=False)

    rtr_summary = None
    if rtr_path is not None and rtr_path.exists():
        rtr_summary = parse_q4rtr_summary(rtr_path)

    if not hygiene_violations:
        if tel["process_vm_swap_kib"] != 0:
            hygiene_violations.append(f"process_vm_swap_kib={tel['process_vm_swap_kib']} != 0")
        if tel["major_faults"] != 0:
            hygiene_violations.append(f"major_faults={tel['major_faults']} != 0")
        if tel["dynamic_vk_allocs"] != 0:
            hygiene_violations.append(f"dynamic_vk_allocs={tel['dynamic_vk_allocs']} != 0")
        if tel["engram_watchdog_trips"] != 0:
            hygiene_violations.append(f"engram_watchdog_trips={tel['engram_watchdog_trips']} != 0")
        if tel["moe_watchdog_trips"] != 0:
            hygiene_violations.append(f"moe_watchdog_trips={tel['moe_watchdog_trips']} != 0")
        if tel["hq2_promo_violations"] != 0:
            hygiene_violations.append(f"hq2_promo_violations={tel['hq2_promo_violations']} != 0")
        if mode.startswith("headless") and tel["total_disk_misses"] != 0:
            hygiene_violations.append(f"total_disk_misses={tel['total_disk_misses']} != 0 in {mode}")
        if max_boundary_cpu_misses is not None and tel["boundary_cpu_misses"] > max_boundary_cpu_misses:
            hygiene_violations.append(
                f"boundary_cpu_misses={tel['boundary_cpu_misses']} > limit {max_boundary_cpu_misses}"
            )
        inv_err = check_expert_execution_invariant(tel, mtp_depth, moe_layers, top_k, rtr_summary)
        if inv_err:
            hygiene_violations.append(inv_err)
    if gpu_after.get("found") and gpu_after.get("perf_level") not in expected_gpu_levels:
        hygiene_violations.append(
            f"post-trial GPU perf_level={gpu_after.get('perf_level')} not in {list(expected_gpu_levels)}"
        )

    return {
        "trial_tag": trial_tag,
        "cmd": cmd,
        "telemetry": tel,
        "rtr_summary": rtr_summary,
        "gpu_before": {
            "perf_level": gpu_before.get("perf_level"),
            "mclk_mhz": gpu_before.get("mclk", {}).get("active_mhz"),
            "sclk_mhz": gpu_before.get("sclk", {}).get("active_mhz"),
            "temps_c": gpu_before.get("temps_c"),
        },
        "gpu_after": {
            "perf_level": gpu_after.get("perf_level"),
            "mclk_mhz": gpu_after.get("mclk", {}).get("active_mhz"),
            "sclk_mhz": gpu_after.get("sclk", {}).get("active_mhz"),
            "temps_c": gpu_after.get("temps_c"),
        },
        "hygiene_ok": len(hygiene_violations) == 0,
        "hygiene_violations": hygiene_violations,
    }


def aggregate_trials(trials: Sequence[Dict[str, Any]], warmup_count: int, no_engram: bool) -> Dict[str, Any]:
    tels = [t["telemetry"] for t in trials]
    metrics = [
        "decode_tok_s", "avg_step_ms", "pure_gpu_ms", "cpu_compute_ms",
        "gpu_wait_ms", "engram_wait_ms", "host_residual_ms", "wall_ms",
        "lm_head_gb_s", "interior_vram_hit_pct", "overall_vram_hit_pct", "engram_hit_pct",
    ]
    stats = {k: summarize_series([t[k] for t in tels]) for k in metrics}

    step_ms = [t["avg_step_ms"] for t in tels]
    step_var = (_sample_std(step_ms) ** 2) if len(step_ms) > 1 else 0.0
    buckets = ("pure_gpu_ms", "gpu_wait_ms", "engram_wait_ms", "host_residual_ms", "cpu_compute_ms")
    attribution: Dict[str, Any] = {}
    dominant_bucket = None
    max_std = -1.0
    for b in buckets:
        bs = [t[b] for t in tels]
        bsd = _sample_std(bs)
        bvar = bsd ** 2
        r = pearson_r(step_ms, bs)
        attribution[b] = {
            "mean_ms": round(_mean(bs), 4),
            "std_ms": round(bsd, 4),
            "range_ms": round(max(bs) - min(bs), 4) if bs else 0.0,
            "var_ratio_to_step": round(bvar / step_var, 4) if step_var > 1e-12 else 0.0,
            "corr_with_step_ms": round(r, 4),
        }
        if b != "cpu_compute_ms" and bsd > max_std:
            max_std = bsd
            dominant_bucket = b

    fingerprints = {t["output_fingerprint"] for t in tels}
    dispatches_set = sorted({t["dispatches_per_step"] for t in tels})
    hygiene_failures = [
        {"trial": t["trial_tag"], "violations": t["hygiene_violations"]}
        for t in trials if not t["hygiene_ok"]
    ]

    expert_accounting = {
        "dispatches_per_step_unique": dispatches_set,
        "executed_experts_mean": round(_mean([t["executed_experts"] for t in tels]), 1),
        "total_vram_hits_mean": round(_mean([t["total_vram_hits"] for t in tels]), 1),
        "total_cpu_misses_mean": round(_mean([t["total_cpu_misses"] for t in tels]), 1),
        "total_disk_misses_sum": sum(t["total_disk_misses"] for t in tels),
        "boundary_cpu_misses_sum": sum(t["boundary_cpu_misses"] for t in tels),
        "interior_vram_hits_mean": round(_mean([t["interior_vram_hits"] for t in tels]), 1),
        "interior_cpu_misses_mean": round(_mean([t["interior_cpu_misses"] for t in tels]), 1),
        "interior_vram_hit_pct_mean": round(stats["interior_vram_hit_pct"]["mean"], 2),
        "engram_cache_hits_mean": round(_mean([t["engram_cache_hits"] for t in tels]), 1),
        "engram_cache_misses_mean": round(_mean([t["engram_cache_misses"] for t in tels]), 1),
        "engram_hit_pct_mean": round(stats["engram_hit_pct"]["mean"], 2),
        "rtr_summary_trial0": trials[0].get("rtr_summary") if trials else None,
    }

    return {
        "n_trials": len(trials),
        "warmup_count": warmup_count,
        "no_engram": no_engram,
        "deterministic_output": len(fingerprints) == 1,
        "output_fingerprint": next(iter(fingerprints)) if len(fingerprints) == 1 else "NON_DETERMINISTIC",
        "hygiene_all_ok": len(hygiene_failures) == 0,
        "hygiene_failures": hygiene_failures,
        "stats": stats,
        "variance_attribution": {
            "dominant_noise_bucket": dominant_bucket,
            "buckets": attribution,
        },
        "expert_accounting": expert_accounting,
        "series": {
            "decode_tok_s": [t["decode_tok_s"] for t in tels],
            "avg_step_ms": step_ms,
            "pure_gpu_ms": [t["pure_gpu_ms"] for t in tels],
            "gpu_wait_ms": [t["gpu_wait_ms"] for t in tels],
            "engram_wait_ms": [t["engram_wait_ms"] for t in tels],
            "host_residual_ms": [t["host_residual_ms"] for t in tels],
        },
        "trials": list(trials),
    }


def run_trial_suite(
    decode_bin: Path,
    shader_dir: Optional[Path],
    extra_decode_args: Sequence[str],
    args: argparse.Namespace,
    tokens_csv: str,
    work_dir: Path,
    no_engram: bool,
    suite_prefix: str,
    expected_gpu_levels: Sequence[str],
    max_boundary_cpu_misses: Optional[int],
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    eff_model = model_path if model_path is not None else args.model
    inter_sleep = float(getattr(args, "inter_trial_sleep", 0.0) or 0.0)
    launched = 0

    def _maybe_sleep() -> None:
        nonlocal launched
        if launched > 0 and inter_sleep > 0.0:
            time.sleep(inter_sleep)
        launched += 1

    for w in range(args.warmup):
        _maybe_sleep()
        run_single_trial(
            decode_bin=decode_bin, model_path=eff_model, engram_path=args.engram,
            no_engram=no_engram, mode=args.mode, mtp_depth=args.mtp_depth,
            tokens_csv=tokens_csv, max_new_tokens=args.max_new_tokens,
            shader_dir=shader_dir, extra_args=extra_decode_args, work_dir=work_dir,
            trial_tag=f"{suite_prefix}_warmup{w}", capture_trace=False,
            sysfs_root=args.sysfs_root, drm_card=args.drm_card,
            expected_gpu_levels=expected_gpu_levels,
            max_boundary_cpu_misses=max_boundary_cpu_misses,
            moe_layers=args.moe_layers, top_k=args.top_k,
        )
    timed: List[Dict[str, Any]] = []
    for i in range(args.trials):
        _maybe_sleep()
        timed.append(
            run_single_trial(
                decode_bin=decode_bin, model_path=eff_model, engram_path=args.engram,
                no_engram=no_engram, mode=args.mode, mtp_depth=args.mtp_depth,
                tokens_csv=tokens_csv, max_new_tokens=args.max_new_tokens,
                shader_dir=shader_dir, extra_args=extra_decode_args, work_dir=work_dir,
                trial_tag=f"{suite_prefix}_t{i:02d}",
                capture_trace=(args.capture_rtr and (i == 0 or args.trace_all)),
                sysfs_root=args.sysfs_root, drm_card=args.drm_card,
                expected_gpu_levels=expected_gpu_levels,
                max_boundary_cpu_misses=max_boundary_cpu_misses,
                moe_layers=args.moe_layers, top_k=args.top_k,
            )
        )
    return aggregate_trials(timed, warmup_count=args.warmup, no_engram=no_engram)


def run_interleaved_abba_suite(
    base_bin: Path,
    base_shader_dir: Optional[Path],
    base_extra_args: Sequence[str],
    cand_bin: Path,
    cand_shader_dir: Optional[Path],
    cand_extra_args: Sequence[str],
    args: argparse.Namespace,
    tokens_csv: str,
    work_dir: Path,
    no_engram: bool,
    expected_gpu_levels: Sequence[str],
    base_bnd_limit: Optional[int],
    cand_bnd_limit: Optional[int],
    base_model: Optional[Path] = None,
    cand_model: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    ABBA-counterbalanced interleaved execution in a single session:
      Warmup: base then cand (for each warmup round)
      Pairs i=0..N-1:
        even i -> Base then Cand (A, B)
        odd  i -> Cand then Base (B, A)
    Cancels linear thermal ramps, NVMe cache warm-up, and OS background drift.
    """
    eff_base_model = base_model if base_model is not None else args.model
    eff_cand_model = cand_model if cand_model is not None else args.model
    inter_sleep = float(getattr(args, "inter_trial_sleep", 0.0) or 0.0)
    launched = 0

    def _maybe_sleep() -> None:
        nonlocal launched
        if launched > 0 and inter_sleep > 0.0:
            time.sleep(inter_sleep)
        launched += 1

    for w in range(args.warmup):
        _maybe_sleep()
        run_single_trial(
            decode_bin=base_bin, model_path=eff_base_model, engram_path=args.engram,
            no_engram=no_engram, mode=args.mode, mtp_depth=args.mtp_depth,
            tokens_csv=tokens_csv, max_new_tokens=args.max_new_tokens,
            shader_dir=base_shader_dir, extra_args=base_extra_args, work_dir=work_dir,
            trial_tag=f"inter_base_w{w}", capture_trace=False,
            sysfs_root=args.sysfs_root, drm_card=args.drm_card,
            expected_gpu_levels=expected_gpu_levels, max_boundary_cpu_misses=base_bnd_limit,
            moe_layers=args.moe_layers, top_k=args.top_k,
        )
        _maybe_sleep()
        run_single_trial(
            decode_bin=cand_bin, model_path=eff_cand_model, engram_path=args.engram,
            no_engram=no_engram, mode=args.mode, mtp_depth=args.mtp_depth,
            tokens_csv=tokens_csv, max_new_tokens=args.max_new_tokens,
            shader_dir=cand_shader_dir, extra_args=cand_extra_args, work_dir=work_dir,
            trial_tag=f"inter_cand_w{w}", capture_trace=False,
            sysfs_root=args.sysfs_root, drm_card=args.drm_card,
            expected_gpu_levels=expected_gpu_levels, max_boundary_cpu_misses=cand_bnd_limit,
            moe_layers=args.moe_layers, top_k=args.top_k,
        )

    base_trials: List[Dict[str, Any]] = []
    cand_trials: List[Dict[str, Any]] = []
    for i in range(args.trials):
        order = ("base", "cand") if (i % 2 == 0) else ("cand", "base")
        for role in order:
            _maybe_sleep()
            if role == "base":
                base_trials.append(
                    run_single_trial(
                        decode_bin=base_bin, model_path=eff_base_model, engram_path=args.engram,
                        no_engram=no_engram, mode=args.mode, mtp_depth=args.mtp_depth,
                        tokens_csv=tokens_csv, max_new_tokens=args.max_new_tokens,
                        shader_dir=base_shader_dir, extra_args=base_extra_args, work_dir=work_dir,
                        trial_tag=f"inter_base_p{i:02d}",
                        capture_trace=(args.capture_rtr and (i == 0 or args.trace_all)),
                        sysfs_root=args.sysfs_root, drm_card=args.drm_card,
                        expected_gpu_levels=expected_gpu_levels, max_boundary_cpu_misses=base_bnd_limit,
                        moe_layers=args.moe_layers, top_k=args.top_k,
                    )
                )
            else:
                cand_trials.append(
                    run_single_trial(
                        decode_bin=cand_bin, model_path=eff_cand_model, engram_path=args.engram,
                        no_engram=no_engram, mode=args.mode, mtp_depth=args.mtp_depth,
                        tokens_csv=tokens_csv, max_new_tokens=args.max_new_tokens,
                        shader_dir=cand_shader_dir, extra_args=cand_extra_args, work_dir=work_dir,
                        trial_tag=f"inter_cand_p{i:02d}",
                        capture_trace=(args.capture_rtr and (i == 0 or args.trace_all)),
                        sysfs_root=args.sysfs_root, drm_card=args.drm_card,
                        expected_gpu_levels=expected_gpu_levels, max_boundary_cpu_misses=cand_bnd_limit,
                        moe_layers=args.moe_layers, top_k=args.top_k,
                    )
                )

    return (
        aggregate_trials(base_trials, warmup_count=args.warmup, no_engram=no_engram),
        aggregate_trials(cand_trials, warmup_count=args.warmup, no_engram=no_engram),
    )


# ---------------------------------------------------------------------------
# KLD Gate (Actual mtp_depth + Two-Stage Prose -> Full 5-Slice + Enforcement)
# ---------------------------------------------------------------------------

def _extract_kld_metrics(report: Dict[str, Any], candidate_name: str) -> Dict[str, Any]:
    """Parse q4_kld_benchmark.py compare --json-out payload (fail-closed)."""
    if not isinstance(report, dict):
        raise ValueError("KLD report JSON is not an object")
    cands = report.get("candidates")
    entry = None
    if isinstance(cands, list) and cands:
        for c in cands:
            if isinstance(c, dict) and c.get("label") == candidate_name:
                entry = c
                break
        if entry is None:
            entry = cands[0]
    elif "overall" in report:
        entry = report
    if not isinstance(entry, dict) or not isinstance(entry.get("overall"), dict):
        raise ValueError(f"KLD report missing candidate/overall metrics for '{candidate_name}'")

    ov = entry["overall"]
    def _req_flt(d: Dict[str, Any], aliases: Sequence[str], label: str) -> float:
        ok, v = _pick_present(d, aliases)
        if not ok:
            raise ValueError(f"KLD report missing required metric '{label}' (checked {aliases})")
        return float(v)

    mean_kld = _req_flt(ov, ("mean_kld", "mean"), "overall.mean_kld")
    p99_kld = _req_flt(ov, ("p99_kld", "p99"), "overall.p99_kld")
    max_kld = _req_flt(ov, ("max_kld", "max"), "overall.max_kld")
    top1_pct = _req_flt(ov, ("top1_pct", "top1_match_pct", "top1"), "overall.top1_pct")

    per_domain = entry.get("per_domain") if isinstance(entry.get("per_domain"), dict) else {}
    per_slice = entry.get("per_slice") if isinstance(entry.get("per_slice"), dict) else {}

    hq3_gate_obj = entry.get("hq3_gate") if isinstance(entry.get("hq3_gate"), dict) else {}
    if "overall_pass" in hq3_gate_obj and hq3_gate_obj["overall_pass"] is not None:
        ok_hq3, raw_hq3 = True, hq3_gate_obj["overall_pass"]
    else:
        ok_hq3, raw_hq3 = _pick_present(entry, ("hq3_pass", "hq3_passed", "hq3", "overall_pass"))
    if ok_hq3:
        hq3_pass = raw_hq3 if isinstance(raw_hq3, bool) else (str(raw_hq3).upper() == "PASS")
    else:
        # Derive HQ-3 directly from per_domain / per_slice if boolean omitted
        in_dist_kld = per_domain.get("in_dist", {}).get("mean_kld")
        ood_kld = per_domain.get("ood", {}).get("mean_kld")
        if in_dist_kld is not None or ood_kld is not None:
            hq3_pass = (
                (in_dist_kld is None or float(in_dist_kld) <= 0.055)
                and (ood_kld is None or float(ood_kld) <= 0.072)
            )
        else:
            hq3_pass = mean_kld <= 0.055

    return {
        "label": entry.get("label", candidate_name),
        "hq3_pass": bool(hq3_pass),
        "mean_kld": mean_kld,
        "p99_kld": p99_kld,
        "max_kld": max_kld,
        "top1_pct": top1_pct,
        "n_slices": len(per_slice),
        "slices": sorted(per_slice.keys()),
        "per_domain": per_domain,
    }


def evaluate_kld_gates(
    metrics: Dict[str, Any],
    base_metrics: Optional[Dict[str, Any]],
    require_hq3: bool,
    relative_to_baseline: bool,
    max_p99_kld: float,
    max_max_kld: float,
    min_top1_pct: float,
    max_mean_delta: float,
    max_p99_delta: float,
    max_max_delta: float,
    max_top1_drop_pct: float,
    stage_label: str,
) -> List[str]:
    """Return list of hard KLD reject reasons (empty == PASS)."""
    reasons: List[str] = []
    if require_hq3 and not relative_to_baseline and not metrics["hq3_pass"]:
        reasons.append(
            f"KLD[{stage_label}] HQ-3 FAIL (mean_kld={metrics['mean_kld']:.5f}, "
            f"per_domain={metrics['per_domain']})"
        )
    if relative_to_baseline:
        if base_metrics is None:
            reasons.append(
                f"KLD[{stage_label}] --kld-relative-to-baseline requested but baseline has no KLD metrics (fail-closed)"
            )
        else:
            dm = metrics["mean_kld"] - base_metrics["mean_kld"]
            dp99 = metrics["p99_kld"] - base_metrics["p99_kld"]
            dmax = metrics["max_kld"] - base_metrics["max_kld"]
            dtop1 = metrics["top1_pct"] - base_metrics["top1_pct"]
            if dm > max_mean_delta:
                reasons.append(f"KLD[{stage_label}] mean_kld regressed {dm:+.5f} > +{max_mean_delta:.5f}")
            if dp99 > max_p99_delta:
                reasons.append(f"KLD[{stage_label}] p99_kld regressed {dp99:+.5f} > +{max_p99_delta:.5f}")
            if dmax > max_max_delta:
                reasons.append(f"KLD[{stage_label}] max_kld regressed {dmax:+.5f} > +{max_max_delta:.5f}")
            if dtop1 < -max_top1_drop_pct:
                reasons.append(f"KLD[{stage_label}] top1_pct dropped {dtop1:+.2f} pp < -{max_top1_drop_pct:.2f} pp")
    else:
        if metrics["p99_kld"] > max_p99_kld:
            reasons.append(f"KLD[{stage_label}] p99_kld={metrics['p99_kld']:.5f} > limit {max_p99_kld:.5f}")
        if metrics["max_kld"] > max_max_kld:
            reasons.append(f"KLD[{stage_label}] max_kld={metrics['max_kld']:.5f} > limit {max_max_kld:.5f}")
        if metrics["top1_pct"] < min_top1_pct:
            reasons.append(f"KLD[{stage_label}] top1_pct={metrics['top1_pct']:.2f}% < limit {min_top1_pct:.2f}%")
    return reasons


def run_kld_stage(
    kld_script: Path,
    bundle_path: Path,
    ref_logits: Path,
    decode_bin: Path,
    model_path: Path,
    engram_path: Optional[Path],
    no_engram: bool,
    mode: str,
    mtp_depth: int,
    shader_dir: Optional[Path],
    candidate_name: str,
    only_slice: Optional[str],
    extra_decode_args: Sequence[str],
    work_dir: Path,
) -> Dict[str, Any]:
    stage_tag = only_slice if only_slice else "ALL5"
    cand_logits = work_dir / f"{candidate_name}_{stage_tag}.q4logits"
    report_json = work_dir / f"{candidate_name}_{stage_tag}_kld_report.json"

    # Pass actual mtp_depth (NEVER hard-code 0, so SPEC_M=2 verify path is KLD-checked!)
    q4k_parts = [
        str(decode_bin),
        "--model", str(model_path),
        "--mode", mode,
        "--mtp-depth", str(mtp_depth),
        "--tokens-in", "{tokens_bin}",
        "--dump-logits", "{logits_out}",
    ]
    if no_engram:
        q4k_parts.append("--no-engram")
    elif engram_path is not None:
        q4k_parts.extend(["--engram", str(engram_path)])
    if shader_dir is not None:
        q4k_parts.extend(["--shader-dir", str(shader_dir)])
    q4k_parts.extend(extra_decode_args)
    q4k_cmd_tmpl = " ".join(q4k_parts)

    dump_cmd = [
        sys.executable, str(kld_script), "dump-candidate",
        "--bundle", str(bundle_path),
        "--backend", "q4k",
        "--q4k-cmd", q4k_cmd_tmpl,
        "--label", candidate_name,
        "--out", str(cand_logits),
    ]
    if only_slice:
        dump_cmd.extend(["--only-slice", only_slice])

    p1 = subprocess.run(dump_cmd, capture_output=True, text=True)
    if p1.returncode != 0:
        raise RuntimeError(f"KLD[{stage_tag}] dump-candidate failed:\n{p1.stdout[-1000:]}\n{p1.stderr[-1000:]}")

    cmp_cmd = [
        sys.executable, str(kld_script), "compare",
        "--bundle", str(bundle_path),
        "--ref", str(ref_logits),
        "--candidate", str(cand_logits),
        "--out-json", str(report_json),
    ]
    if only_slice:
        cmp_cmd.extend(["--only-slice", only_slice])

    p2 = subprocess.run(cmp_cmd, capture_output=True, text=True)
    if p2.returncode != 0:
        raise RuntimeError(f"KLD[{stage_tag}] compare failed:\n{p2.stdout[-1000:]}\n{p2.stderr[-1000:]}")

    if not report_json.exists():
        raise RuntimeError(f"KLD[{stage_tag}] compare exited 0 but did not write {report_json}")
    parsed = json.loads(report_json.read_text(encoding="utf-8"))
    metrics = _extract_kld_metrics(parsed, candidate_name)
    return {
        "stage": stage_tag,
        "only_slice": only_slice or "ALL",
        "mtp_depth": mtp_depth,
        "q4k_cmd_template": q4k_cmd_tmpl,
        "metrics": metrics,
        "report": parsed,
    }


# ---------------------------------------------------------------------------
# Stored-Baseline Staleness Counter
# ---------------------------------------------------------------------------

def _staleness_path(baseline_path: Path) -> Path:
    return baseline_path.with_suffix(baseline_path.suffix + ".eval_count")


def check_and_increment_baseline_staleness(
    baseline_path: Path,
    max_candidates: int,
) -> Tuple[bool, int]:
    """Track non-interleaved evals since baseline; return (is_stale, count_after)."""
    p = _staleness_path(baseline_path)
    cur = 0
    if p.exists():
        try:
            cur = int(p.read_text(encoding="utf-8").strip())
        except ValueError:
            cur = 0
    if cur >= max_candidates:
        return True, cur
    p.write_text(str(cur + 1), encoding="utf-8")
    return False, cur + 1


# ---------------------------------------------------------------------------
# Terminal Reporting
# ---------------------------------------------------------------------------

def print_suite_summary(title: str, agg: Dict[str, Any], threshold: Optional[Dict[str, Any]] = None) -> None:
    st = agg["stats"]
    ea = agg["expert_accounting"]
    va = agg["variance_attribution"]
    print(f"\n=== {title} (N={agg['n_trials']}, warmup={agg['warmup_count']}, no_engram={agg['no_engram']}) ===")
    print(
        f"  Decode tok/s     : mean={st['decode_tok_s']['mean']:.3f}  sd={st['decode_tok_s']['std']:.3f}  "
        f"CV={st['decode_tok_s']['cv_pct']:.3f}%  [min={st['decode_tok_s']['min']:.3f}, med={st['decode_tok_s']['median']:.3f}, max={st['decode_tok_s']['max']:.3f}]"
    )
    print(
        f"  Step ms          : mean={st['avg_step_ms']['mean']:.3f}  sd={st['avg_step_ms']['std']:.3f}  "
        f"CV={st['avg_step_ms']['cv_pct']:.3f}%  p95={st['avg_step_ms']['p95']:.3f}"
    )
    print(
        f"  Buckets (ms)     : gpu={st['pure_gpu_ms']['mean']:.2f} (±{st['pure_gpu_ms']['std']:.3f}) | "
        f"cpu_moe={st['cpu_compute_ms']['mean']:.2f} (±{st['cpu_compute_ms']['std']:.3f}) | "
        f"gpu_wait={st['gpu_wait_ms']['mean']:.2f} (±{st['gpu_wait_ms']['std']:.3f}) | "
        f"engram={st['engram_wait_ms']['mean']:.2f} (±{st['engram_wait_ms']['std']:.3f}) | "
        f"host={st['host_residual_ms']['mean']:.2f} (±{st['host_residual_ms']['std']:.3f})"
    )
    print(
        f"  Experts/Engram   : dispatches={ea['dispatches_per_step_unique']} | "
        f"exec_exp={ea['executed_experts_mean']} | int_vram_hit={ea['interior_vram_hit_pct_mean']:.2f}% | "
        f"disk_miss_sum={ea['total_disk_misses_sum']} | bnd_cpu_sum={ea['boundary_cpu_misses_sum']}"
    )
    print(
        f"  Determinism/Hyg  : deterministic={agg['deterministic_output']} | "
        f"hygiene_all_ok={agg['hygiene_all_ok']} | dominant_noise_bucket={va['dominant_noise_bucket']}"
    )
    if threshold is not None:
        print(f"  Swarm Threshold  : [{threshold['status']}] {threshold['guidance']}")


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------

def cmd_preflight(args: argparse.Namespace) -> int:
    if args.apply:
        for n in apply_clock_locks(args.sysfs_root, args.drm_card, args.gpu_level, "performance"):
            print(f"[apply] {n}")
    expected_levels = ("profile_peak", "high", "manual", "auto") if args.allow_high else ("profile_peak",)
    ok, info = check_preflight(
        sysfs_root=args.sysfs_root, proc_root=args.proc_root, preferred_card=args.drm_card,
        require_gpu_levels=expected_levels, require_cpu_perf=True,
        require_headless=not args.allow_wayland, strict=not args.no_strict_clocks,
        require_max_mclk=getattr(args, "require_max_mclk", True),
    )
    print(json.dumps(info, indent=2))
    return 0 if ok else 2


def _resolve_tokens(args: argparse.Namespace) -> str:
    if args.tokens:
        return args.tokens
    if args.bundle and args.bundle.exists():
        return load_prompt_tokens_from_bundle(args.bundle, args.prompt_slice, args.prompt_tokens)
    return DEFAULT_PROMPT_TOKENS


def _build_baseline_payload(
    label: str,
    repo: Path,
    decode_bin: Path,
    shader_dir: Optional[Path],
    snapshot_info: Dict[str, Optional[str]],
    cfg_dict: Dict[str, Any],
    pre: Dict[str, Any],
    agg: Dict[str, Any],
    threshold: Dict[str, Any],
    logit_fp: Optional[Dict[str, Any]],
    engram_ab: Optional[Dict[str, Any]],
    kld_full: Optional[Dict[str, Any]],
    promoted_from: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": 3,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "label": label,
        "git": git_metadata(repo),
        "binary_sha256": sha256_file(decode_bin),
        "snapshot": snapshot_info,
        "config": cfg_dict,
        "preflight": pre,
        "logit_fingerprint": logit_fp,
        "results": agg,
        "swarm_threshold": threshold,
        "engram_ab_diagnostic": engram_ab,
        "kld_gate": kld_full,
        "promoted_from": promoted_from,
    }


def _normalize_extra_decode_args(raw: Any) -> List[str]:
    """Flatten repeatable/quoted --extra-decode-args into a clean argv token list."""
    if not raw:
        return []
    out: List[str] = []
    if isinstance(raw, str):
        return shlex.split(raw)
    for item in raw:
        if isinstance(item, (list, tuple)):
            for sub in item:
                out.extend(shlex.split(str(sub)))
        else:
            out.extend(shlex.split(str(item)))
    return out


def cmd_baseline(args: argparse.Namespace) -> int:
    args.extra_decode_args = _normalize_extra_decode_args(args.extra_decode_args)
    expected_levels = ("profile_peak", "high", "manual", "auto") if args.allow_high else ("profile_peak",)
    ok, pre = check_preflight(
        sysfs_root=args.sysfs_root, proc_root=args.proc_root, preferred_card=args.drm_card,
        require_gpu_levels=expected_levels, require_cpu_perf=True,
        require_headless=not args.allow_wayland, strict=not args.no_strict_clocks,
        require_max_mclk=getattr(args, "require_max_mclk", True),
    )
    if not ok:
        print("[PREFLIGHT FAIL] Refusing to measure baseline under unlocked clocks/host:")
        for f in pre["failures"]:
            print(f"  - {f}")
        return 2

    bnd_limit = resolve_boundary_miss_limit(args.allow_boundary_demote, args.max_boundary_cpu_misses)
    tokens_csv = _resolve_tokens(args)
    work_dir = Path(tempfile.mkdtemp(prefix="q4_oracle_base_"))
    try:
        agg = run_trial_suite(
            args.decode_bin, args.shader_dir, args.extra_decode_args, args, tokens_csv, work_dir,
            no_engram=args.no_engram, suite_prefix="base",
            expected_gpu_levels=expected_levels, max_boundary_cpu_misses=bnd_limit,
        )
        cv_pct = agg["stats"]["decode_tok_s"]["cv_pct"]
        threshold = derive_swarm_threshold(cv_pct, args.trials, max_cv_pct=args.max_cv_pct)

        logit_fp = None
        if not args.token_only_parity:
            logit_fp = capture_fp32_logit_fingerprint(
                args.decode_bin, args.model, args.engram, args.no_engram, args.mode, args.mtp_depth,
                tokens_csv, args.shader_dir, args.extra_decode_args, work_dir, "base",
                vocab_size=args.vocab_size,
            )
            if logit_fp["nan_inf_count"] > 0:
                print(f"[ERROR] Baseline FP32 logit dump contains {logit_fp['nan_inf_count']} NaN/INF values!")
                return 3

        engram_ab = None
        if args.diagnose_engram_ab and not args.no_engram:
            no_eng = run_trial_suite(
                args.decode_bin, args.shader_dir, args.extra_decode_args, args, tokens_csv, work_dir,
                no_engram=True, suite_prefix="no_engram",
                expected_gpu_levels=expected_levels, max_boundary_cpu_misses=bnd_limit,
            )
            cv_no_eng = no_eng["stats"]["decode_tok_s"]["cv_pct"]
            engram_ab = {
                "with_engram_cv_pct": round(cv_pct, 4),
                "no_engram_cv_pct": round(cv_no_eng, 4),
                "cv_reduction_pct_pts": round(cv_pct - cv_no_eng, 4),
                "engram_wait_ms_stats": agg["stats"]["engram_wait_ms"],
                "engram_is_primary_noise": bool(cv_pct > args.max_cv_pct and cv_no_eng <= args.max_cv_pct),
                "no_engram_summary": {
                    "decode_tok_s": no_eng["stats"]["decode_tok_s"],
                    "avg_step_ms": no_eng["stats"]["avg_step_ms"],
                    "variance_attribution": no_eng["variance_attribution"],
                },
            }
            print_suite_summary("Engram-OFF Noise Isolation Sweep", no_eng)

        kld_full = None
        if args.run_kld:
            kld_no_engram = False if getattr(args, "kld_with_engram", False) else args.no_engram
            kld_full = run_kld_stage(
                args.kld_script, args.kld_bundle, args.kld_ref,
                args.decode_bin, args.model, args.engram, kld_no_engram,
                args.mode, args.mtp_depth, args.shader_dir, args.label,
                only_slice=None, extra_decode_args=args.extra_decode_args, work_dir=work_dir,
            )
            if getattr(args, "kld_with_engram", False):
                kld_full["kld_with_engram"] = True

        snapshot_dir = args.snapshot_dir or args.out.with_suffix(".snapshot")
        snapshot_info = (
            {"snapshot_bin": None, "snapshot_shader_dir": None}
            if args.no_snapshot
            else snapshot_baseline_artifacts(args.decode_bin, args.shader_dir, snapshot_dir)
        )

        cfg_dict = {
            "decode_bin": str(args.decode_bin),
            "shader_dir": str(args.shader_dir) if args.shader_dir else None,
            "model": str(args.model),
            "engram": None if args.no_engram else str(args.engram),
            "no_engram": args.no_engram,
            "mode": args.mode,
            "mtp_depth": args.mtp_depth,
            "max_new_tokens": args.max_new_tokens,
            "warmup": args.warmup,
            "trials": args.trials,
            "inter_trial_sleep_s": float(getattr(args, "inter_trial_sleep", 0.0) or 0.0),
            "moe_layers": args.moe_layers,
            "top_k": args.top_k,
            "vocab_size": args.vocab_size,
            "allow_boundary_demote": args.allow_boundary_demote,
            "max_boundary_cpu_misses": bnd_limit,
            "tokens_csv": tokens_csv,
            "extra_decode_args": list(args.extra_decode_args),
        }
        payload = _build_baseline_payload(
            args.label, args.repo, args.decode_bin, args.shader_dir, snapshot_info,
            cfg_dict, pre, agg, threshold, logit_fp, engram_ab, kld_full,
        )

        print_suite_summary(f"Clock-Locked Baseline [{args.label}]", agg, threshold)
        if logit_fp:
            print(f"  FP32 Logit SHA   : {logit_fp['fp32_logits_sha256'][:24]}... (n_pos={logit_fp['n_positions']}, V={logit_fp['vocab_size']}, nan_inf=0)")
        if snapshot_info["snapshot_bin"]:
            print(f"  Snapshot         : {snapshot_info['snapshot_bin']} (enables ABBA-interleaved eval)")

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        # Reset stored-baseline staleness counter
        sp = _staleness_path(args.out)
        if sp.exists():
            sp.unlink()
        print(f"\nSaved baseline artifact -> {args.out}")

        if not agg["hygiene_all_ok"] or not agg["deterministic_output"]:
            print(f"[ERROR] Baseline hygiene/determinism failed: {agg['hygiene_failures']}")
            return 3
        if threshold["status"] != "READY_FOR_SWARM":
            return 4
        return 0
    finally:
        if not args.keep_workdir:
            shutil.rmtree(work_dir, ignore_errors=True)


def _evaluate_candidate_core(
    args: argparse.Namespace,
    base: Dict[str, Any],
    is_confirmation: bool,
) -> Tuple[int, Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Shared core for `eval` and `confirm`:
      - Enforces preflight locks.
      - Runs ABBA-interleaved trials whenever baseline binary snapshot is available
        (required for `confirm`; falls back to stored baseline + staleness cap in `eval`).
      - Enforces exact FP32 logit SHA-256 (0-ULP) OR mandatory two-stage KLD (prose -> ALL 5 slices).
      - Returns (exit_code, report_dict, new_baseline_payload_if_confirmed).
    """
    base_cfg = base["config"]
    base_res = base["results"]
    base_thr = base["swarm_threshold"]

    if base_thr["status"] != "READY_FOR_SWARM" and not args.override_noisy_baseline:
        print(
            f"[INVALID] Baseline {args.baseline} has status={base_thr['status']} "
            f"(CV={base_thr['baseline_cv_pct']}%). Fix host noise first."
        )
        return 4, {}, None

    expected_levels = ("profile_peak", "high", "manual", "auto") if args.allow_high else ("profile_peak",)
    ok, pre = check_preflight(
        sysfs_root=args.sysfs_root, proc_root=args.proc_root, preferred_card=args.drm_card,
        require_gpu_levels=expected_levels, require_cpu_perf=True,
        require_headless=not args.allow_wayland, strict=not args.no_strict_clocks,
        require_max_mclk=getattr(args, "require_max_mclk", True),
    )
    if not ok:
        print("[PREFLIGHT FAIL] Refusing candidate eval under unlocked clocks/host:")
        for f in pre["failures"]:
            print(f"  - {f}")
        return 2, {}, None

    # Inherit locked baseline config
    args.mode = args.mode or base_cfg["mode"]
    args.mtp_depth = base_cfg["mtp_depth"] if args.mtp_depth is None else args.mtp_depth
    args.max_new_tokens = base_cfg["max_new_tokens"] if args.max_new_tokens is None else args.max_new_tokens
    args.no_engram = base_cfg["no_engram"] if args.no_engram is None else args.no_engram
    args.warmup = int(base_cfg.get("warmup", 1)) if args.warmup is None else args.warmup
    args.trials = int(base_cfg.get("trials", 7)) if args.trials is None else args.trials
    args.moe_layers = int(base_cfg.get("moe_layers", args.moe_layers))
    args.top_k = int(base_cfg.get("top_k", args.top_k))
    args.vocab_size = int(base_cfg.get("vocab_size", args.vocab_size))
    if args.extra_decode_args is None:
        args.extra_decode_args = list(base_cfg.get("extra_decode_args", []))
    else:
        args.extra_decode_args = _normalize_extra_decode_args(args.extra_decode_args)
    tokens_csv = base_cfg["tokens_csv"]

    # Hard guard: --no-require-exact-tokens CANNOT be used without --run-kld (no silent bypass!)
    kld_only_gate = not args.require_exact_tokens
    if kld_only_gate and not args.run_kld:
        print(
            "[REFUSED] --no-require-exact-tokens requires --run-kld. "
            "Dropping 0-ULP parity without an enforced KLD gate is forbidden."
        )
        return 2, {}, None

    # Resolve ABBA interleaving vs stored-baseline mode
    snap = base.get("snapshot") or {}
    base_bin = args.baseline_bin or (Path(snap["snapshot_bin"]) if snap.get("snapshot_bin") else None)
    base_shader_dir = args.baseline_shader_dir or (
        Path(snap["snapshot_shader_dir"]) if snap.get("snapshot_shader_dir") else None
    )
    use_interleaved = (not args.stored_baseline) and (base_bin is not None and base_bin.exists())
    if is_confirmation and not use_interleaved:
        print(
            "[REFUSED] `confirm` requires ABBA-interleaved fresh baseline trials. "
            "Provide --baseline-bin or ensure baseline snapshot exists."
        )
        return 2, {}, None

    eval_count_since_base = None
    if not use_interleaved:
        is_stale, eval_count_since_base = check_and_increment_baseline_staleness(
            args.baseline, args.max_candidates_since_baseline
        )
        if is_stale:
            print(
                f"[STALE_BASELINE] {args.baseline} has already been used for "
                f"{eval_count_since_base} non-interleaved candidates (limit={args.max_candidates_since_baseline}). "
                "Re-run `baseline` or use ABBA-interleaved mode."
            )
            return 5, {"verdict": "STALE_BASELINE", "evals_since_baseline": eval_count_since_base}, None

    cand_bnd_limit = resolve_boundary_miss_limit(args.allow_boundary_demote, args.max_boundary_cpu_misses)
    base_bnd_limit = base_cfg.get("max_boundary_cpu_misses", 0)
    accept_pct = (
        args.accept_pct if args.accept_pct is not None else float(base_thr["recommended_accept_pct"])
    )
    alpha = 0.005 if is_confirmation else 0.01

    warnings: List[str] = []
    if not use_interleaved:
        warnings.append(
            f"Non-interleaved stored baseline mode (eval #{eval_count_since_base}/{args.max_candidates_since_baseline}); "
            "thermal/NVMe drift between sessions is not canceled."
        )
    if kld_only_gate:
        warnings.append(
            "kld_only_gate=True: 0-ULP logit/token parity replaced by enforced 2-stage KLD gate "
            "(FORBIDDEN on pure dispatch/compute sprints)."
        )
    if args.token_only_parity and not kld_only_gate:
        warnings.append(
            "parity_mode=tokens_only_degraded: hashing token IDs only (enable FP32 --dump-logits for full 248,320-logit 0-ULP check)."
        )
    if args.allow_boundary_demote or (cand_bnd_limit is not None and cand_bnd_limit > 0):
        warnings.append(
            f"Boundary CPU miss hygiene gate relaxed (allow_boundary_demote={args.allow_boundary_demote}, "
            f"max_boundary_cpu_misses={cand_bnd_limit}); permitted for allocator sprints only."
        )
    if getattr(args, "kld_with_engram", False):
        warnings.append(
            f"kld_with_engram=True: Stage 1/2 KLD runs with --engram {args.engram} "
            f"(timing trials no_engram={args.no_engram})."
        )
    if float(args.max_cv_pct) > 2.0:
        warnings.append(
            f"max_cv_pct raised above default 2.0% to {float(args.max_cv_pct):.2f}% "
            "(permitted for macro allocator sweeps on DRAM-less NVMe)."
        )

    work_dir = Path(tempfile.mkdtemp(prefix="q4_oracle_confirm_" if is_confirmation else "q4_oracle_eval_"))
    base_model = Path(base_cfg["model"]) if base_cfg.get("model") else (args.model or DEFAULT_MODEL)
    cand_model = (
        args.candidate_model
        if getattr(args, "candidate_model", None) is not None
        else (args.model if args.model is not None else base_model)
    )
    args.model = cand_model
    try:
        if use_interleaved:
            live_base, cand = run_interleaved_abba_suite(
                base_bin=base_bin, base_shader_dir=base_shader_dir,
                base_extra_args=base_cfg.get("extra_decode_args", []),
                cand_bin=args.decode_bin, cand_shader_dir=args.shader_dir,
                cand_extra_args=args.extra_decode_args,
                args=args, tokens_csv=tokens_csv, work_dir=work_dir,
                no_engram=args.no_engram, expected_gpu_levels=expected_levels,
                base_bnd_limit=base_bnd_limit, cand_bnd_limit=cand_bnd_limit,
                base_model=base_model, cand_model=cand_model,
            )
            ref_res = live_base
            stat_tok = paired_t_test(live_base["series"]["decode_tok_s"], cand["series"]["decode_tok_s"], alpha=alpha)
            stat_step = paired_t_test(live_base["series"]["avg_step_ms"], cand["series"]["avg_step_ms"], alpha=alpha)
            welch_tok = welch_test(live_base["series"]["decode_tok_s"], cand["series"]["decode_tok_s"], alpha=alpha)
            stored_m = base_res["stats"]["decode_tok_s"]["mean"]
            live_m = live_base["stats"]["decode_tok_s"]["mean"]
            if stored_m > 0 and abs(100.0 * (live_m - stored_m) / stored_m) > 3.0:
                warnings.append(
                    f"Session drift detected: live baseline {live_m:.3f} tok/s vs stored {stored_m:.3f} tok/s "
                    f"({100.0 * (live_m - stored_m) / stored_m:+.2f}%); ABBA pairing protected this eval."
                )
        else:
            live_base = None
            cand = run_trial_suite(
                args.decode_bin, args.shader_dir, args.extra_decode_args, args, tokens_csv, work_dir,
                no_engram=args.no_engram, suite_prefix="cand",
                expected_gpu_levels=expected_levels, max_boundary_cpu_misses=cand_bnd_limit,
                model_path=cand_model,
            )
            ref_res = base_res
            stat_tok = welch_test(base_res["series"]["decode_tok_s"], cand["series"]["decode_tok_s"], alpha=alpha)
            stat_step = welch_test(base_res["series"]["avg_step_ms"], cand["series"]["avg_step_ms"], alpha=alpha)
            welch_tok = stat_tok

        reject_reasons: List[str] = []

        # 1. Hygiene & determinism checks (on candidate AND on live interleaved baseline)
        if use_interleaved and live_base is not None:
            if not live_base["hygiene_all_ok"]:
                reject_reasons.append(f"live_baseline_hygiene_failed (INVALID_NOISE): {live_base['hygiene_failures']}")
            if not live_base["deterministic_output"]:
                reject_reasons.append("live_baseline_non_deterministic (INVALID_NOISE)")
        if not cand["hygiene_all_ok"]:
            reject_reasons.append(f"hygiene_failed: {cand['hygiene_failures']}")
        if not cand["deterministic_output"]:
            reject_reasons.append("candidate output non-deterministic across trials")

        # 2. Noise ceiling check
        # Under ABBA interleaving, paired_cv_pct captures true residual comparison noise even under
        # a slow session thermal drift; raw candidate CV is checked in stored-baseline mode.
        cand_cv = cand["stats"]["decode_tok_s"]["cv_pct"]
        effective_cv = stat_tok["paired_cv_pct"] if use_interleaved else cand_cv
        if effective_cv > args.max_cv_pct:
            reject_reasons.append(
                f"effective CV={effective_cv:.3f}% (cand_cv={cand_cv:.3f}%) exceeds max_cv_pct={args.max_cv_pct:.2f}% (INVALID_NOISE)"
            )

        # 3. Throughput & statistical significance check
        if stat_tok["rel_pct"] < accept_pct:
            reject_reasons.append(f"tok/s gain {stat_tok['rel_pct']:+.3f}% < accept_pct +{accept_pct:.3f}%")
        if not stat_tok["significant_one_sided"]:
            reject_reasons.append(
                f"{stat_tok['test_type']} t={stat_tok['t_stat']:.2f} < t_crit={stat_tok['t_crit_one_sided']:.2f} "
                f"(alpha={alpha}, not statistically significant)"
            )

        # 4. Exact 0-ULP Parity Gate (FP32 Logit SHA-256 preferred, token fingerprint secondary)
        token_parity_match = cand["output_fingerprint"] == ref_res["output_fingerprint"]
        cand_logit_fp = None
        logit_parity_match = None
        parity_mode = "kld_only" if kld_only_gate else ("tokens_only_degraded" if args.token_only_parity else "fp32_logits_sha256")
        base_logit_fp = base.get("logit_fingerprint")

        if not args.token_only_parity:
            cand_logit_fp = capture_fp32_logit_fingerprint(
                args.decode_bin, cand_model, args.engram, args.no_engram, args.mode, args.mtp_depth,
                tokens_csv, args.shader_dir, args.extra_decode_args, work_dir, "cand",
                vocab_size=args.vocab_size,
            )
            if cand_logit_fp["nan_inf_count"] > 0:
                reject_reasons.append(f"candidate FP32 logits contain {cand_logit_fp['nan_inf_count']} NaN/INF values")
            if base_logit_fp is not None:
                logit_parity_match = (
                    cand_logit_fp["fp32_logits_sha256"] == base_logit_fp["fp32_logits_sha256"]
                )
            elif not kld_only_gate:
                reject_reasons.append(
                    "baseline.json missing fp32_logits_sha256 (re-run baseline with FP32 logit capture or pass --token-only-parity)"
                )

        if not kld_only_gate:
            if not token_parity_match:
                reject_reasons.append(
                    f"token parity mismatch vs baseline ({cand['output_fingerprint'][:12]} != {ref_res['output_fingerprint'][:12]})"
                )
            if not args.token_only_parity and logit_parity_match is False:
                reject_reasons.append(
                    f"0-ULP FP32 logit SHA-256 mismatch vs baseline "
                    f"({cand_logit_fp['fp32_logits_sha256'][:12]} != {base_logit_fp['fp32_logits_sha256'][:12]})"
                )

        # 5. Routing drift warning (.q4rtr)
        base_rtr = ref_res.get("expert_accounting", {}).get("rtr_summary_trial0")
        cand_rtr = cand.get("expert_accounting", {}).get("rtr_summary_trial0")
        routing_drift = None
        if base_rtr and cand_rtr:
            b_u = float(base_rtr.get("mean_unique_experts_per_interior_layer", 0.0))
            c_u = float(cand_rtr.get("mean_unique_experts_per_interior_layer", 0.0))
            du = round(c_u - b_u, 4)
            drift_flag = abs(du) > 1.0
            sha_match = base_rtr.get("routing_records_sha256") == cand_rtr.get("routing_records_sha256")
            routing_drift = {
                "base_mean_unique_interior": b_u,
                "cand_mean_unique_interior": c_u,
                "delta_mean_unique_interior": du,
                "routing_records_sha_match": sha_match,
                "drift_warning": drift_flag,
            }
            if drift_flag:
                warnings.append(
                    f"Routing drift detected: mean_unique_experts_per_interior_layer shifted "
                    f"{b_u:.2f} -> {c_u:.2f} (delta={du:+.2f}, |delta| > 1.0)."
                )

        # 6. Enforced Two-Stage KLD Gate (Fast prose filter -> Mandatory ALL 5 slices before ACCEPT)
        kld_gate_out: Optional[Dict[str, Any]] = None
        kld_full_stage: Optional[Dict[str, Any]] = None
        if args.run_kld:
            base_kld_metrics = (base.get("kld_gate") or {}).get("metrics")
            kld_stages: Dict[str, Any] = {}
            kld_failures: List[str] = []
            kld_with_engram = bool(getattr(args, "kld_with_engram", False))
            kld_no_engram = False if kld_with_engram else args.no_engram

            # Stage 1: Fast filter slice (default: prose), unless confirmation runs full 5 directly
            if args.kld_fast_slice and not is_confirmation:
                s1 = run_kld_stage(
                    args.kld_script, args.kld_bundle, args.kld_ref,
                    args.decode_bin, cand_model, args.engram, kld_no_engram,
                    args.mode, args.mtp_depth, args.shader_dir, args.label,
                    only_slice=args.kld_fast_slice, extra_decode_args=args.extra_decode_args, work_dir=work_dir,
                )
                kld_stages["stage1_fast"] = s1
                s1_base = None
                if base_kld_metrics and args.kld_fast_slice in ((base.get("kld_gate") or {}).get("report", {}).get("candidates", [{}])[0].get("per_slice", {})):
                    sl_obj = base["kld_gate"]["report"]["candidates"][0]["per_slice"][args.kld_fast_slice]
                    s1_base = {
                        "mean_kld": float(sl_obj["mean_kld"]),
                        "p99_kld": float(sl_obj.get("p99_kld", sl_obj.get("p99", 0.0))),
                        "max_kld": float(sl_obj.get("max_kld", sl_obj.get("max", 0.0))),
                        "top1_pct": float(sl_obj.get("top1_pct", 0.0)),
                    }
                s1_fails = evaluate_kld_gates(
                    s1["metrics"], s1_base or base_kld_metrics,
                    require_hq3=True, relative_to_baseline=args.kld_relative_to_baseline,
                    max_p99_kld=args.kld_max_p99, max_max_kld=args.kld_max_max, min_top1_pct=args.kld_min_top1_pct,
                    max_mean_delta=args.kld_max_mean_delta, max_p99_delta=args.kld_max_p99_delta,
                    max_max_delta=args.kld_max_max_delta, max_top1_drop_pct=args.kld_max_top1_drop_pct,
                    stage_label=f"fast:{args.kld_fast_slice}",
                )
                kld_failures.extend(s1_fails)

            # Stage 2: Mandatory ALL 5 slices whenever candidate is otherwise eligible for ACCEPT
            if not reject_reasons and not kld_failures:
                s2 = run_kld_stage(
                    args.kld_script, args.kld_bundle, args.kld_ref,
                    args.decode_bin, cand_model, args.engram, kld_no_engram,
                    args.mode, args.mtp_depth, args.shader_dir, args.label,
                    only_slice=None, extra_decode_args=args.extra_decode_args, work_dir=work_dir,
                )
                kld_stages["stage2_full_all5"] = s2
                kld_full_stage = s2
                s2_fails = evaluate_kld_gates(
                    s2["metrics"], base_kld_metrics,
                    require_hq3=True, relative_to_baseline=args.kld_relative_to_baseline,
                    max_p99_kld=args.kld_max_p99, max_max_kld=args.kld_max_max, min_top1_pct=args.kld_min_top1_pct,
                    max_mean_delta=args.kld_max_mean_delta, max_p99_delta=args.kld_max_p99_delta,
                    max_max_delta=args.kld_max_max_delta, max_top1_drop_pct=args.kld_max_top1_drop_pct,
                    stage_label="full:ALL5",
                )
                kld_failures.extend(s2_fails)

            reject_reasons.extend(kld_failures)
            kld_gate_out = {
                "passed": len(kld_failures) == 0,
                "mtp_depth": args.mtp_depth,
                "relative_to_baseline": args.kld_relative_to_baseline,
                "kld_with_engram": kld_with_engram,
                "failures": kld_failures,
                "full_all5_evaluated": "stage2_full_all5" in kld_stages,
                "stages": kld_stages,
            }

        # Final Verdict
        if any("INVALID_NOISE" in r for r in reject_reasons):
            verdict = "INVALID_NOISE"
            rc = 4
        elif reject_reasons:
            verdict = "REJECT"
            rc = 1
        else:
            verdict = "CONFIRMED_PROMOTE" if is_confirmation else "ACCEPT"
            rc = 0

        report = {
            "schema_version": 3,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "mode_kind": "confirm" if is_confirmation else "eval",
            "verdict": verdict,
            "promoted_to_baseline": bool(is_confirmation and verdict == "CONFIRMED_PROMOTE"),
            "requires_confirmation": bool((not is_confirmation) and verdict == "ACCEPT"),
            "reject_reasons": reject_reasons,
            "warnings": warnings,
            "interleaved_abba": use_interleaved,
            "evals_since_baseline": eval_count_since_base,
            "parity_mode": parity_mode,
            "kld_only_gate": kld_only_gate,
            "token_parity_match": token_parity_match,
            "logit_parity_match": logit_parity_match,
            "allow_boundary_demote": args.allow_boundary_demote,
            "max_boundary_cpu_misses": cand_bnd_limit,
            "accept_threshold_pct": accept_pct,
            "effective_config": {
                "mode": args.mode,
                "mtp_depth": args.mtp_depth,
                "max_new_tokens": args.max_new_tokens,
                "no_engram": args.no_engram,
                "warmup": args.warmup,
                "trials": args.trials,
                "inter_trial_sleep_s": float(getattr(args, "inter_trial_sleep", 0.0) or 0.0),
                "max_cv_pct": float(args.max_cv_pct),
                "baseline_model": str(base_model),
                "candidate_model": str(cand_model),
            },
            "baseline_label": base["label"],
            "candidate_label": args.label,
            "git": git_metadata(args.repo),
            "binary_sha256": sha256_file(args.decode_bin),
            "primary_stat_tok_s": stat_tok,
            "primary_stat_step_ms": stat_step,
            "welch_tok_s": welch_tok,
            "delta_buckets_ms": {
                b: round(cand["stats"][b]["mean"] - ref_res["stats"][b]["mean"], 4)
                for b in ("avg_step_ms", "pure_gpu_ms", "cpu_compute_ms", "gpu_wait_ms", "engram_wait_ms", "host_residual_ms")
            },
            "routing_drift": routing_drift,
            "candidate_logit_fingerprint": cand_logit_fp,
            "live_baseline_results": live_base,
            "candidate_results": cand,
            "kld_gate": kld_gate_out,
        }

        print_suite_summary(f"Candidate [{args.label}]", cand)
        print(
            f"\n=== ORACLE VERDICT: {verdict} "
            f"(interleaved={use_interleaved}, parity={parity_mode}, kld_only_gate={kld_only_gate}) ==="
        )
        print(
            f"  tok/s delta : {stat_tok['base_mean']:.3f} -> {stat_tok['cand_mean']:.3f} "
            f"({stat_tok['rel_pct']:+.3f}%, 95% CI [{stat_tok['ci95_rel_pct'][0]:+.2f}%, {stat_tok['ci95_rel_pct'][1]:+.2f}%], "
            f"{stat_tok['test_type']} t={stat_tok['t_stat']:.2f} vs {stat_tok['t_crit_one_sided']:.2f}, gate=+{accept_pct:.2f}%)"
        )
        print(f"  Bucket Δ ms : {report['delta_buckets_ms']}")
        if cand_logit_fp:
            print(f"  Logit SHA256: {cand_logit_fp['fp32_logits_sha256'][:24]}... (match={logit_parity_match})")
        if kld_gate_out:
            print(
                f"  KLD Gate    : passed={kld_gate_out['passed']} "
                f"(full_all5={kld_gate_out['full_all5_evaluated']}, mtp_depth={kld_gate_out['mtp_depth']})"
            )
        if routing_drift:
            print(
                f"  Routing .rtr: unique_int {routing_drift['base_mean_unique_interior']:.2f} -> "
                f"{routing_drift['cand_mean_unique_interior']:.2f} "
                f"(Δ={routing_drift['delta_mean_unique_interior']:+.2f}, sha_match={routing_drift['routing_records_sha_match']})"
            )
        for w in warnings:
            print(f"  WARNING     : {w}")
        for r in reject_reasons:
            print(f"  REJECT WHY  : {r}")

        new_baseline_payload = None
        if is_confirmation and verdict == "CONFIRMED_PROMOTE" and args.out_new_baseline:
            cand_threshold = derive_swarm_threshold(cand_cv, args.trials, max_cv_pct=args.max_cv_pct)
            snap_dir = args.snapshot_dir or args.out_new_baseline.with_suffix(".snapshot")
            snap_info = snapshot_baseline_artifacts(args.decode_bin, args.shader_dir, snap_dir)
            new_cfg = dict(base_cfg)
            new_cfg.update({
                "decode_bin": str(args.decode_bin),
                "shader_dir": str(args.shader_dir) if args.shader_dir else None,
                "model": str(cand_model),
                "warmup": args.warmup,
                "trials": args.trials,
                "allow_boundary_demote": args.allow_boundary_demote,
                "max_boundary_cpu_misses": cand_bnd_limit,
                "extra_decode_args": list(args.extra_decode_args),
            })
            new_baseline_payload = _build_baseline_payload(
                label=args.label, repo=args.repo, decode_bin=args.decode_bin, shader_dir=args.shader_dir,
                snapshot_info=snap_info, cfg_dict=new_cfg, pre=pre, agg=cand, threshold=cand_threshold,
                logit_fp=cand_logit_fp or base_logit_fp, engram_ab=None,
                kld_full=kld_full_stage or base.get("kld_gate"),
                promoted_from={
                    "previous_baseline": base["label"],
                    "confirmed_rel_pct": round(stat_tok["rel_pct"], 4),
                    "paired_t_stat": round(stat_tok["t_stat"], 4),
                },
            )
        return rc, report, new_baseline_payload
    finally:
        if not args.keep_workdir:
            shutil.rmtree(work_dir, ignore_errors=True)


def cmd_eval(args: argparse.Namespace) -> int:
    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    rc, report, _ = _evaluate_candidate_core(args, base, is_confirmation=False)
    if args.out and report:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved eval artifact -> {args.out}")
    return rc


def cmd_confirm(args: argparse.Namespace) -> int:
    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    rc, report, new_base = _evaluate_candidate_core(args, base, is_confirmation=True)
    if args.out and report:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved confirmation report -> {args.out}")
    if rc == 0 and new_base is not None and args.out_new_baseline:
        args.out_new_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.out_new_baseline.write_text(json.dumps(new_base, indent=2), encoding="utf-8")
        sp = _staleness_path(args.out_new_baseline)
        if sp.exists():
            sp.unlink()
        print(f"PROMOTED new locked baseline -> {args.out_new_baseline}")
    return rc


# ---------------------------------------------------------------------------
# Offline Self-Test (14 Paths Covering Every Audit Finding)
# ---------------------------------------------------------------------------

def cmd_self_test(_args: argparse.Namespace) -> int:
    tmp = Path(tempfile.mkdtemp(prefix="q4_oracle_selftest_"))
    try:
        # 0A. MTP > 0 refuses silent avg_step_ms fallback; missing required key fails closed
        try:
            normalize_telemetry(
                {"steps_executed": 10, "tokens_generated": 24, "dispatches_per_step": 601,
                 "decode_tok_s": 20.71, "avg_step_ms": 0.0, "pure_gpu_ms": 40.0, "cpu_compute_ms": 70.0,
                 "gpu_wait_ms": 60.0, "engram_wait_ms": 0.5, "total_vram_hits": 2000, "total_cpu_misses": 4000,
                 "total_disk_misses": 0, "boundary_cpu_misses": 0, "interior_vram_hits": 1500, "interior_cpu_misses": 4000,
                 "engram_watchdog_trips": 0, "moe_watchdog_trips": 0, "hq2_promo_violations": 0,
                 "dynamic_vk_allocs": 0, "process_vm_swap_kib": 0, "major_faults": 0},
                "", "", 1200.0, mtp_depth=2, strict_schema=True,
            )
            raise AssertionError("Expected ValueError for avg_step_ms=0 at mtp_depth=2")
        except ValueError:
            pass

        try:
            normalize_telemetry({"decode_tok_s": 30.0}, "", "", 1000.0, mtp_depth=0, strict_schema=True)
            raise AssertionError("Expected KeyError for missing required telemetry keys")
        except KeyError:
            pass

        # 0B. Truncated .u32 falls back cleanly
        trunc_bundle = tmp / "trunc_bundle.json"
        (tmp / "trunc.u32").write_bytes(b"\x01\x02")
        trunc_bundle.write_text(json.dumps({
            "slices": [{"name": "prose", "tokens_file": "trunc.u32", "token_offset": 0, "num_tokens": 32}]
        }), encoding="utf-8")
        assert load_prompt_tokens_from_bundle(trunc_bundle) == DEFAULT_PROMPT_TOKENS

        # 1. Mock sysfs (profile_peak + performance governor)
        sysfs = tmp / "sys"
        dev = sysfs / "class" / "drm" / "card1" / "device"
        (dev / "hwmon" / "hwmon0").mkdir(parents=True)
        (dev / "vendor").write_text("0x1002\n")
        (dev / "power_dpm_force_performance_level").write_text("profile_peak\n")
        (dev / "pp_dpm_sclk").write_text("0: 800Mhz\n1: 2250Mhz *\n")
        (dev / "pp_dpm_mclk").write_text("0: 96Mhz\n1: 456Mhz\n2: 1124Mhz *\n")
        (dev / "hwmon" / "hwmon0" / "temp1_input").write_text("48000\n")
        (dev / "hwmon" / "hwmon0" / "temp1_label").write_text("edge\n")
        for c in range(6):
            cpufreq = sysfs / "devices" / "system" / "cpu" / f"cpu{c}" / "cpufreq"
            cpufreq.mkdir(parents=True)
            (cpufreq / "scaling_driver").write_text("amd-pstate-epp\n")
            (cpufreq / "scaling_governor").write_text("performance\n")
            (cpufreq / "scaling_cur_freq").write_text("4450000\n")

        # 2. Build mock qwen4_decode binary (supports --dump-logits, --telemetry-json, --trace-out)
        def _make_mock_decode(path: Path, role_default: str) -> None:
            path.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, struct, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "def get_arg(k, d=None):\n"
                "    return args[args.index(k)+1] if k in args else d\n"
                f"scenario = os.environ.get('MOCK_ROLE_{role_default}', os.environ.get('MOCK_SCENARIO', '{role_default}'))\n"
                "dump_logits = get_arg('--dump-logits')\n"
                "if dump_logits:\n"
                "    tok_in = Path(get_arg('--tokens-in')).read_bytes()\n"
                "    n_pos = max(len(tok_in)//4 - 1, 1)\n"
                "    V = 64\n"
                "    delta = 1e-6 if scenario == 'logit_1ulp_drift' else (0.05 if scenario == 'alloc_drift_cand' else 0.0)\n"
                "    vals = [float(i % 7) * 0.25 + (delta if i == 3 else 0.0) for i in range(n_pos * V)]\n"
                "    Path(dump_logits).write_bytes(struct.pack(f'<{len(vals)}f', *vals))\n"
                "    sys.exit(0)\n"
                "tel_path = Path(get_arg('--telemetry-json'))\n"
                "rtr_path = get_arg('--trace-out')\n"
                "no_engram = '--no-engram' in args\n"
                "mtp_depth = int(get_arg('--mtp-depth', '0'))\n"
                "drift_file = tel_path.parent / '.global_step'\n"
                "gstep = int(drift_file.read_text()) if drift_file.exists() else 0\n"
                "drift_file.write_text(str(gstep + 1))\n"
                "cnt_file = tel_path.parent / f'.cnt_{scenario}_{int(no_engram)}'\n"
                "idx = int(cnt_file.read_text()) if cnt_file.exists() else 0\n"
                "cnt_file.write_text(str(idx + 1))\n"
                "jitter = [0.00, 0.12, -0.10, 0.08, -0.14, 0.05, -0.04, 0.11][idx % 8]\n"
                "thermal = float(os.environ.get('MOCK_THERMAL_SLOPE', '0.0')) * gstep\n"
                "vm_swap, bnd_cpu, skip_exp = 0, 0, 0\n"
                "omit_key = None\n"
                "gen_toks = [11751, 13, 561, 6511, 314, 9564]\n"
                "rtr_shift = 0\n"
                "gpu_ms, wait_ms, eng_ms, host_ms = 13.39 + jitter*0.4 + thermal, 14.89 + jitter*0.4, 0.35 + jitter*0.2, 0.85\n"
                "if scenario == 'noisy_engram':\n"
                "    eng_j = 0.0 if no_engram else [0.10, 2.80, 0.20, 3.60, 0.15, 1.90, 0.05, 2.40][idx % 8]\n"
                "    gpu_ms, wait_ms, eng_ms, host_ms = 13.39, 14.89, 0.30 + eng_j, 0.85 + eng_j\n"
                "elif scenario in ('fast_cand', 'logit_1ulp_drift', 'hygiene_fail', 'missing_key', 'silent_skip', 'nondet_cand'):\n"
                "    gpu_ms, wait_ms, eng_ms, host_ms = 11.40 + jitter*0.4 + thermal, 14.89 + jitter*0.4, 0.35 + jitter*0.2, 0.70\n"
                "    if scenario == 'hygiene_fail': vm_swap = 4096\n"
                "    if scenario == 'missing_key': omit_key = 'major_faults'\n"
                "    if scenario == 'silent_skip': skip_exp = 3000\n"
                "    if scenario == 'nondet_cand': gen_toks = [11751, 13, 561, 6511, 314, 9564 + idx]\n"
                "elif scenario == 'slow_cand':\n"
                "    gpu_ms, wait_ms, eng_ms, host_ms = 13.25 + jitter*0.4 + thermal, 14.89 + jitter*0.4, 0.35 + jitter*0.2, 0.85\n"
                "elif scenario == 'alloc_drift_cand':\n"
                "    gpu_ms, wait_ms, eng_ms, host_ms = 13.39 + jitter*0.4 + thermal, 11.20 + jitter*0.4, 0.35 + jitter*0.2, 0.85\n"
                "    bnd_cpu = 12; gen_toks = [11751, 13, 561, 6511, 314, 9999]; rtr_shift = 4\n"
                "steps = 64\n"
                "expected_exp = steps * 40 * 8\n"
                "vram_hits = 5248\n"
                "cpu_misses = expected_exp - vram_hits - skip_exp\n"
                "step_ms = gpu_ms + wait_ms + host_ms\n"
                "tok_s = (1000.0 * (1.83 if mtp_depth == 1 else 1.0)) / step_ms\n"
                "tel = {\n"
                "  'steps_executed': steps, 'tokens_generated': int(round(steps * (1.83 if mtp_depth == 1 else 1.0))),\n"
                "  'dispatches_per_step': 601 if scenario == 'fast_cand' else 743,\n"
                "  'decode_tok_s': tok_s, 'avg_step_ms': step_ms, 'pure_gpu_ms': gpu_ms, 'cpu_compute_ms': wait_ms + 2.20,\n"
                "  'gpu_wait_ms': wait_ms, 'engram_wait_ms': eng_ms, 'lm_head_gb_s': 256.8,\n"
                "  'total_vram_hits': vram_hits, 'total_cpu_misses': cpu_misses, 'total_disk_misses': 0,\n"
                "  'boundary_cpu_misses': bnd_cpu, 'interior_vram_hits': 3200, 'interior_cpu_misses': cpu_misses,\n"
                "  'engram_cache_hits': 912, 'engram_cache_misses': 112,\n"
                "  'engram_watchdog_trips': 0, 'moe_watchdog_trips': 0, 'hq2_promo_violations': 0,\n"
                "  'dynamic_vk_allocs': 0, 'process_vm_swap_kib': vm_swap, 'major_faults': 0,\n"
                "  'generated_tokens': gen_toks,\n"
                "}\n"
                "if omit_key: del tel[omit_key]\n"
                "tel_path.write_text(json.dumps(tel))\n"
                "if rtr_path:\n"
                "    hdr = bytearray(128); hdr[0:8] = b'Q4RT0001'\n"
                "    struct.pack_into('<II', hdr, 0x08, 1, 0)\n"
                "    struct.pack_into('<6I', hdr, 0x30, 2, 40, 8, 256, 32, 80)\n"
                "    struct.pack_into('<QQ', hdr, 0x48, 128, 128 + 80 * 32)\n"
                "    recs = bytearray()\n"
                "    for t in range(2):\n"
                "        for l in range(40):\n"
                "            eids = [((k + t * rtr_shift) % 256) for k in range(8)]\n"
                "            recs += struct.pack('<8B8HBBHf', *eids, *([0x3000]*8), l, 0, 0, 1.85)\n"
                "    Path(rtr_path).write_bytes(bytes(hdr) + bytes(recs))\n",
                encoding="utf-8",
            )
            path.chmod(0o755)

        base_mock = tmp / "mock_base_decode.py"
        cand_mock = tmp / "mock_cand_decode.py"
        _make_mock_decode(base_mock, "BASE")
        _make_mock_decode(cand_mock, "CAND")

        # 3. Build mock q4_kld_benchmark.py verifying mtp_depth pass-through & 2-stage KLD
        mock_kld = tmp / "mock_kld_bench.py"
        mock_kld.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "sub = args[0]\n"
            "def get_arg(k, d=None):\n"
            "    return args[args.index(k)+1] if k in args else d\n"
            "if sub == 'dump-candidate':\n"
            "    q4k_cmd = get_arg('--q4k-cmd', '')\n"
            "    assert get_arg('--label') is not None, 'missing --label'\n"
            "    assert '{logits_out}' in q4k_cmd, 'missing {logits_out} placeholder'\n"
            "    out = Path(get_arg('--out'))\n"
            "    # Record exact q4k_cmd so self-test can verify --mtp-depth was forwarded!\n"
            "    out.write_text(json.dumps({'q4k_cmd': q4k_cmd, 'only_slice': get_arg('--only-slice') or 'ALL'}))\n"
            "elif sub == 'compare':\n"
            "    cand = json.loads(Path(get_arg('--candidate')).read_text())\n"
            "    only_slice = get_arg('--only-slice') or 'ALL'\n"
            "    mode = os.environ.get('MOCK_KLD_MODE', 'pass_all')\n"
            "    # pass_prose_fail_ood passes prose (Stage 1) but fails ALL5 (Stage 2)!\n"
            "    if mode == 'fail_prose':\n"
            "        hq3, mk, p99, mx, t1 = False, 0.085, 0.65, 2.50, 81.0\n"
            "    elif mode == 'pass_prose_fail_ood' and only_slice == 'ALL':\n"
            "        hq3, mk, p99, mx, t1 = False, 0.042, 0.72, 2.40, 83.5\n"
            "    else:\n"
            "        hq3, mk, p99, mx, t1 = True, 0.028, 0.21, 0.85, 91.5\n"
            "    rep = {'q4k_cmd': cand['q4k_cmd'], 'candidates': [{'label': 'cand', 'hq3_gate': {'overall_pass': hq3},\n"
            "           'overall': {'mean_kld': mk, 'p99_kld': p99, 'max_kld': mx, 'top1_pct': t1},\n"
            "           'per_domain': {'in_dist': {'mean_kld': 0.025}, 'ood': {'mean_kld': 0.095 if not hq3 else 0.031}},\n"
            "           'per_slice': {'prose': {'mean_kld': 0.025, 'p99_kld': 0.21, 'max_kld': 0.85, 'top1_pct': 91.5}}}]}\n"
            "    Path(get_arg('--out-json')).write_text(json.dumps(rep))\n",
            encoding="utf-8",
        )
        mock_kld.chmod(0o755)
        dummy_model = tmp / "model.q4k"; dummy_model.write_bytes(b"Q4K")
        dummy_engram = tmp / "model.engram"; dummy_engram.write_bytes(b"ENG")
        dummy_bundle = tmp / "bundle.json"; dummy_bundle.write_text(json.dumps({"slices": []}))
        dummy_ref = tmp / "ref.q4logits"; dummy_ref.write_bytes(b"Q4LG")

        def _run(cmd_args: List[str], extra_env: Dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = dict(os.environ, **extra_env)
            return subprocess.run([sys.executable, __file__] + cmd_args, env=env, capture_output=True, text=True)

        common_hw = ["--sysfs-root", str(sysfs), "--allow-wayland", "--model", str(dummy_model), "--engram", str(dummy_engram)]
        common_kld = ["--kld-script", str(mock_kld), "--kld-bundle", str(dummy_bundle), "--kld-ref", str(dummy_ref)]

        # 1. Noisy Engram baseline -> HOLD_FIX_HOST_NOISE (rc=4)
        noisy_out = tmp / "noisy.json"
        p = _run(["baseline", "--decode-bin", str(base_mock), "--vocab-size", "64", "--warmup", "1", "--trials", "6",
                  "--diagnose-engram-ab", "--out", str(noisy_out)] + common_hw, {"MOCK_ROLE_BASE": "noisy_engram"})
        assert p.returncode == 4 and json.loads(noisy_out.read_text())["engram_ab_diagnostic"]["engram_is_primary_noise"]

        # 2. Tight baseline with snapshot + FP32 logit SHA-256 (N=8, W=2) -> READY_FOR_SWARM (rc=0)
        tight_out = tmp / "tight_base.json"
        p = _run(["baseline", "--decode-bin", str(base_mock), "--vocab-size", "64", "--warmup", "2", "--trials", "8",
                  "--out", str(tight_out)] + common_hw, {"MOCK_ROLE_BASE": "tight_base"})
        assert p.returncode == 0, f"Tight base failed: {p.stdout}\n{p.stderr}"
        tight_data = json.loads(tight_out.read_text())
        assert tight_data["logit_fingerprint"]["fp32_logits_sha256"] and tight_data["snapshot"]["snapshot_bin"]

        # 3. Interleaved ABBA eval under linear thermal drift -> ACCEPT (paired test cancels drift!)
        eval_abba = tmp / "eval_abba.json"
        p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "fast_abba",
                  "--out", str(eval_abba)] + common_hw,
                 {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "fast_cand", "MOCK_THERMAL_SLOPE": "0.18"})
        assert p.returncode == 0, f"ABBA eval failed: {p.stdout}\n{p.stderr}"
        d = json.loads(eval_abba.read_text())
        assert d["verdict"] == "ACCEPT" and d["interleaved_abba"] is True and d["logit_parity_match"] is True
        assert d["effective_config"]["trials"] == 8 and d["requires_confirmation"] is True

        # 4. 1-ULP logit drift with IDENTICAL greedy tokens -> REJECT under default fp32_logits_sha256!
        eval_1ulp = tmp / "eval_1ulp.json"
        p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "logit_1ulp",
                  "--out", str(eval_1ulp)] + common_hw,
                 {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "logit_1ulp_drift"})
        assert p.returncode == 1
        d = json.loads(eval_1ulp.read_text())
        assert d["token_parity_match"] is True and d["logit_parity_match"] is False
        assert any("0-ULP FP32 logit SHA-256" in r for r in d["reject_reasons"])

        # 5. Missing telemetry key (fail-closed) -> REJECT
        eval_miss = tmp / "eval_miss.json"
        p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "miss_key",
                  "--out", str(eval_miss)] + common_hw,
                 {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "missing_key"})
        assert p.returncode == 1 and any("telemetry_schema_fail_closed" in r for r in json.loads(eval_miss.read_text())["reject_reasons"])

        # 6. Silent-skip expert invariant failure (Wayland artifact class) -> REJECT
        eval_skip = tmp / "eval_skip.json"
        p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "silent_skip",
                  "--out", str(eval_skip)] + common_hw,
                 {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "silent_skip"})
        assert p.returncode == 1 and any("expert_execution_invariant_failed" in r for r in json.loads(eval_skip.read_text())["reject_reasons"])

        # 7. Slow candidate / vm_swap hygiene fail / non-deterministic -> REJECT
        for scen, key_substr in [("slow_cand", "accept_pct"), ("hygiene_fail", "process_vm_swap_kib"), ("nondet_cand", "non-deterministic")]:
            outp = tmp / f"eval_{scen}.json"
            p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", scen,
                      "--out", str(outp)] + common_hw, {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": scen})
            assert p.returncode == 1 and any(key_substr in r for r in json.loads(outp.read_text())["reject_reasons"])

        # 8. --no-require-exact-tokens WITHOUT --run-kld -> REFUSED (rc=2)
        p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "unsafe_bypass",
                  "--allow-boundary-demote", "--no-require-exact-tokens"] + common_hw,
                 {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "alloc_drift_cand"})
        assert p.returncode == 2

        # 9. Two-stage KLD: prose PASSES (Stage 1), OOD FAILS (Stage 2 ALL5) -> REJECT!
        eval_ood = tmp / "eval_ood_fail.json"
        p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "alloc_ood_fail",
                  "--allow-boundary-demote", "--no-require-exact-tokens", "--run-kld",
                  "--out", str(eval_ood)] + common_hw + common_kld,
                 {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "alloc_drift_cand", "MOCK_KLD_MODE": "pass_prose_fail_ood"})
        assert p.returncode == 1
        d = json.loads(eval_ood.read_text())
        assert d["kld_gate"]["full_all5_evaluated"] is True and d["kld_gate"]["passed"] is False
        assert any("KLD[full:ALL5]" in r for r in d["reject_reasons"])

        # 10. Allocator candidate with full 5-slice KLD PASS + MTP depth=1 forwarded to KLD -> ACCEPT!
        eval_alloc = tmp / "eval_alloc_ok.json"
        p = _run(["eval", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "alloc_ok",
                  "--mtp-depth", "1", "--allow-boundary-demote", "--no-require-exact-tokens", "--run-kld",
                  "--out", str(eval_alloc)] + common_hw + common_kld,
                 {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "alloc_drift_cand", "MOCK_KLD_MODE": "pass_all"})
        assert p.returncode == 0, f"Alloc KLD pass failed: {p.stdout}\n{p.stderr}"
        d = json.loads(eval_alloc.read_text())
        assert d["verdict"] == "ACCEPT" and d["kld_gate"]["passed"] is True
        assert "--mtp-depth 1" in d["kld_gate"]["stages"]["stage2_full_all5"]["q4k_cmd_template"]
        assert d["routing_drift"]["drift_warning"] is True

        # 11. Stored-baseline staleness cap (max 1 candidate -> 2nd returns STALE_BASELINE rc=5)
        p1 = _run(["eval", "--baseline", str(tight_out), "--stored-baseline", "--max-candidates-since-baseline", "1",
                   "--decode-bin", str(cand_mock), "--label", "stored_1"] + common_hw,
                  {"MOCK_ROLE_CAND": "fast_cand"})
        p2 = _run(["eval", "--baseline", str(tight_out), "--stored-baseline", "--max-candidates-since-baseline", "1",
                   "--decode-bin", str(cand_mock), "--label", "stored_2"] + common_hw,
                  {"MOCK_ROLE_CAND": "fast_cand"})
        assert p1.returncode == 0 and p2.returncode == 5

        # 12. Winner's-curse `confirm` promotion -> writes new locked baseline JSON + snapshot!
        new_base = tmp / "promoted_base_v2.json"
        p_conf = _run(["confirm", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "m1f_promoted",
                       "--run-kld", "--out-new-baseline", str(new_base)] + common_hw + common_kld,
                      {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "fast_cand", "MOCK_KLD_MODE": "pass_all"})
        assert p_conf.returncode == 0, f"Confirm failed: {p_conf.stdout}\n{p_conf.stderr}"
        nb = json.loads(new_base.read_text())
        assert nb["label"] == "m1f_promoted" and nb["promoted_from"]["previous_baseline"] == "m1d_baseline"
        assert nb["kld_gate"]["stage"] == "ALL5" and nb["snapshot"]["snapshot_bin"]

        # 13. LACT-safe confirm + --inter-trial-sleep + --no-engram --kld-with-engram injects --engram into KLD!
        conf_rep = tmp / "confirm_kld_engram_report.json"
        new_base_eng = tmp / "promoted_base_v3.json"
        p_conf2 = _run(
            ["confirm", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "m1f_kld_eng",
             "--no-engram", "--kld-with-engram", "--inter-trial-sleep", "0.01",
             "--allow-high", "--no-require-max-mclk", "--allow-boundary-demote", "--no-require-exact-tokens",
             "--run-kld", "--out", str(conf_rep), "--out-new-baseline", str(new_base_eng)] + common_hw + common_kld,
            {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "alloc_drift_cand", "MOCK_KLD_MODE": "pass_all"},
        )
        assert p_conf2.returncode == 0, f"Confirm --kld-with-engram failed: {p_conf2.stdout}\n{p_conf2.stderr}"
        cr = json.loads(conf_rep.read_text())
        assert cr["verdict"] == "CONFIRMED_PROMOTE"
        assert cr["effective_config"]["inter_trial_sleep_s"] == 0.01
        assert cr["effective_config"]["no_engram"] is True
        assert cr["kld_gate"]["kld_with_engram"] is True
        kld_tmpl = cr["kld_gate"]["stages"]["stage2_full_all5"]["q4k_cmd_template"]
        assert f"--engram {dummy_engram}" in kld_tmpl and "--no-engram" not in kld_tmpl
        assert any("kld_with_engram=True" in w for w in cr["warnings"])

        # 14. --candidate-model forwards alternate .q4k to candidate trials + KLD + promoted baseline JSON
        cand_model_q4k = tmp / "dense8_4o6_cand.q4k"
        cand_model_q4k.write_bytes(b"Q4K_CAND_DUMMY")
        conf_cm_rep = tmp / "confirm_cand_model_report.json"
        new_base_cm = tmp / "promoted_base_v4.json"
        p_conf3 = _run(
            ["confirm", "--baseline", str(tight_out), "--decode-bin", str(cand_mock), "--label", "m1g_dense8_promoted",
             "--candidate-model", str(cand_model_q4k),
             "--allow-high", "--no-require-max-mclk", "--allow-boundary-demote", "--no-require-exact-tokens",
             "--run-kld", "--out", str(conf_cm_rep), "--out-new-baseline", str(new_base_cm)] + common_hw + common_kld,
            {"MOCK_ROLE_BASE": "tight_base", "MOCK_ROLE_CAND": "alloc_drift_cand", "MOCK_KLD_MODE": "pass_all"},
        )
        assert p_conf3.returncode == 0, f"Confirm --candidate-model failed: {p_conf3.stdout}\n{p_conf3.stderr}"
        cmr = json.loads(conf_cm_rep.read_text())
        assert cmr["verdict"] == "CONFIRMED_PROMOTE"
        assert cmr["effective_config"]["candidate_model"] == str(cand_model_q4k)
        assert cmr["effective_config"]["baseline_model"] != str(cand_model_q4k)
        cm_kld_tmpl = cmr["kld_gate"]["stages"]["stage2_full_all5"]["q4k_cmd_template"]
        assert f"--model {cand_model_q4k}" in cm_kld_tmpl
        nb_cm = json.loads(new_base_cm.read_text())
        assert nb_cm["config"]["model"] == str(cand_model_q4k)

        print("[SELF-TEST PASS] All 14 hardened oracle verification suites passed:")
        print("  1. MTP>0 fallback guard, fail-closed schema, truncated .u32 : PASS")
        print("  2. Noisy Engram A/B -> HOLD_FIX_HOST_NOISE (rc=4)           : PASS")
        print("  3. Baseline snapshot + FP32 logit SHA-256 capture           : PASS")
        print("  4. ABBA-interleaved eval cancels thermal ramp -> ACCEPT     : PASS")
        print("  5. 1-ULP FP32 logit drift w/ same greedy tokens -> REJECT   : PASS")
        print("  6. Missing telemetry key (major_faults) -> fail-closed REJ  : PASS")
        print("  7. Silent-skip expert invariant violation -> REJECT         : PASS")
        print("  8. Slow / vm_swap / non-deterministic -> REJECT             : PASS")
        print("  9. --no-require-exact-tokens w/o --run-kld -> REFUSED (rc=2): PASS")
        print(" 10. 2-stage KLD: prose PASS + OOD ALL5 FAIL -> REJECT        : PASS")
        print(" 11. Allocator KLD ALL5 PASS + --mtp-depth 1 forwarded -> ACC : PASS")
        print(" 12. Stored-baseline staleness (rc=5) & `confirm` promotion   : PASS")
        print(" 13. LACT-safe confirm + inter-trial-sleep + kld-with-engram  : PASS")
        print(" 14. --candidate-model ABBA/KLD forwarding & baseline promote : PASS")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def _add_common_hw_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sysfs-root", type=Path, default=Path("/sys"))
    p.add_argument("--proc-root", type=Path, default=Path("/proc"))
    p.add_argument("--drm-card", type=str, default=None, help="Specific DRM card (e.g. card1); auto-detected if omitted.")
    p.add_argument("--allow-high", action="store_true", help="Accept amdgpu perf=high in addition to profile_peak.")
    p.add_argument(
        "--no-require-max-mclk",
        dest="require_max_mclk",
        action="store_false",
        default=True,
        help="Disable strict max-MCLK preflight enforcement (for LACT-managed GPU profiles).",
    )
    p.add_argument("--allow-wayland", action="store_true", help="Allow running under Wayland/X11 instead of Headless TTY.")
    p.add_argument("--no-strict-clocks", action="store_true", help="Warn instead of failing preflight clock-lock checks.")


def _add_common_run_args(p: argparse.ArgumentParser, is_eval: bool = False) -> None:
    p.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    p.add_argument("--decode-bin", type=Path, default=DEFAULT_DECODE_BIN)
    p.add_argument("--shader-dir", type=Path, default=None, help="Optional compiled SPIR-V directory for this binary.")
    p.add_argument("--model", type=Path, default=(None if is_eval else DEFAULT_MODEL))
    p.add_argument("--engram", type=Path, default=DEFAULT_ENGRAM)
    if is_eval:
        p.add_argument("--mode", type=str, default=None, choices=("headless-264k", "headless-32k", "wayland-32k"))
        p.add_argument("--mtp-depth", type=int, default=None, choices=(0, 1, 2, 3))
        p.add_argument("--max-new-tokens", type=int, default=None)
        p.add_argument("--no-engram", action="store_true", default=None)
        p.add_argument("--warmup", type=int, default=None)
        p.add_argument("--trials", type=int, default=None)
    else:
        p.add_argument("--mode", type=str, default="headless-264k", choices=("headless-264k", "headless-32k", "wayland-32k"))
        p.add_argument("--mtp-depth", type=int, default=0, choices=(0, 1, 2, 3))
        p.add_argument("--max-new-tokens", type=int, default=64)
        p.add_argument("--no-engram", action="store_true", default=False)
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--trials", type=int, default=7)
    p.add_argument("--moe-layers", type=int, default=40, help="MoE layers for expert execution invariant (overridden by .q4rtr).")
    p.add_argument("--top-k", type=int, default=8, help="Routed top-k experts per layer (overridden by .q4rtr).")
    p.add_argument("--vocab-size", type=int, default=248320, help="Expected FP32 vocab size for --dump-logits parity.")
    p.add_argument("--token-only-parity", action="store_true", default=False,
                   help="Degraded fallback if qwen4_decode --dump-logits is not wired yet (hashes tokens only).")
    p.add_argument("--max-cv-pct", type=float, default=2.0)
    p.add_argument("--allow-boundary-demote", action="store_true", default=False,
                   help="Allow boundary_cpu_misses > 0 (allocator sprints ONLY).")
    p.add_argument("--max-boundary-cpu-misses", type=int, default=None)
    p.add_argument("--no-rtr", dest="capture_rtr", action="store_false", default=True)
    p.add_argument("--trace-all", action="store_true")
    p.add_argument(
        "--extra-decode-args",
        action="append",
        nargs="+",
        default=(None if is_eval else []),
        help="Extra args forwarded to qwen4_decode (repeatable or quoted string, e.g. --extra-decode-args=\"--cpu-moe-int8\"). In eval/confirm, omitted inherits baseline.",
    )
    p.add_argument(
        "--inter-trial-sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep between subprocess trial launches (lets DRAM-less NVMe SLC/FTL drain).",
    )
    p.add_argument("--run-kld", action="store_true")
    p.add_argument(
        "--kld-with-engram",
        action="store_true",
        default=False,
        help="Force Stage 1/2 --run-kld dump-candidate to pass --engram even when timing trials run with --no-engram.",
    )
    p.add_argument("--kld-script", type=Path, default=DEFAULT_KLD_SCRIPT)
    p.add_argument("--kld-bundle", type=Path, default=DEFAULT_KLD_BUNDLE)
    p.add_argument("--kld-ref", type=Path, default=DEFAULT_KLD_REF)
    p.add_argument("--keep-workdir", action="store_true")


def _add_eval_gate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--baseline-bin", type=Path, default=None, help="Explicit baseline binary for ABBA interleaving.")
    p.add_argument("--baseline-shader-dir", type=Path, default=None, help="Explicit baseline SPIR-V dir for ABBA interleaving.")
    p.add_argument(
        "--candidate-model",
        type=Path,
        default=None,
        help="Optional candidate .q4k model path (defaults to baseline's model; ABBA baseline trials still use baseline's model).",
    )
    p.add_argument("--stored-baseline", action="store_true", default=False,
                   help="Force comparison against stored baseline.json instead of ABBA interleaving.")
    p.add_argument("--max-candidates-since-baseline", type=int, default=10,
                   help="Max non-interleaved evals before halting with STALE_BASELINE (rc=5).")
    p.add_argument("--label", type=str, required=True)
    p.add_argument("--accept-pct", type=float, default=None)
    p.add_argument("--no-require-exact-tokens", dest="require_exact_tokens", action="store_false", default=True,
                   help="Replace 0-ULP logit/token parity with enforced 2-stage KLD gate (requires --run-kld; FORBIDDEN on pure dispatch/compute sprints).")
    p.add_argument("--kld-fast-slice", type=str, default="prose",
                   help="Stage 1 fast KLD slice filter (empty string runs all 5 slices immediately). Stage 2 ALWAYS runs ALL 5 slices before ACCEPT.")
    p.add_argument("--kld-relative-to-baseline", action="store_true", default=False,
                   help="Gate KLD deltas relative to baseline KLD instead of absolute HQ-3 (useful before backbone Dense8/Tier1).")
    p.add_argument("--kld-max-p99", type=float, default=0.50, help="Absolute p99 KLD ceiling.")
    p.add_argument("--kld-max-max", type=float, default=2.00, help="Absolute max KLD ceiling.")
    p.add_argument("--kld-min-top1-pct", type=float, default=85.0, help="Absolute Top-1 match %% floor.")
    p.add_argument("--kld-max-mean-delta", type=float, default=0.005, help="Relative mean KLD regression limit.")
    p.add_argument("--kld-max-p99-delta", type=float, default=0.05, help="Relative p99 KLD regression limit.")
    p.add_argument("--kld-max-max-delta", type=float, default=0.15, help="Relative max KLD regression limit.")
    p.add_argument("--kld-max-top1-drop-pct", type=float, default=0.5, help="Relative Top-1 %% drop limit.")
    p.add_argument("--override-noisy-baseline", action="store_true")
    p.add_argument("--out", type=Path, default=None)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fail-closed, clock-locked, interleaved oracle harness for Qwen4-35B-A3B.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Inspect or apply GPU/CPU clock locks and host hygiene.")
    _add_common_hw_args(p_pre)
    p_pre.add_argument("--apply", action="store_true")
    p_pre.add_argument("--gpu-level", type=str, default="profile_peak", choices=("profile_peak", "high"))
    p_pre.set_defaults(func=cmd_preflight)

    p_base = sub.add_parser("baseline", help="Measure clock-locked baseline CV, snapshot binary, and derive swarm threshold.")
    _add_common_hw_args(p_base)
    _add_common_run_args(p_base, is_eval=False)
    p_base.add_argument("--label", type=str, default="m1d_baseline")
    p_base.add_argument("--tokens", type=str, default=None)
    p_base.add_argument("--bundle", type=Path, default=DEFAULT_KLD_BUNDLE)
    p_base.add_argument("--prompt-slice", type=str, default="prose")
    p_base.add_argument("--prompt-tokens", type=int, default=32)
    p_base.add_argument("--diagnose-engram-ab", action="store_true")
    p_base.add_argument("--snapshot-dir", type=Path, default=None, help="Directory to snapshot baseline binary + shaders.")
    p_base.add_argument("--no-snapshot", action="store_true", default=False)
    p_base.add_argument("--out", type=Path, default=Path("baseline_clock_locked.json"))
    p_base.set_defaults(func=cmd_baseline)

    p_eval = sub.add_parser("eval", help="Evaluate a candidate build (ABBA-interleaved by default when snapshot exists).")
    _add_common_hw_args(p_eval)
    _add_common_run_args(p_eval, is_eval=True)
    _add_eval_gate_args(p_eval)
    p_eval.set_defaults(func=cmd_eval)

    p_conf = sub.add_parser("confirm", help="Fresh ABBA confirmation sweep (alpha=0.005 + full 5-slice KLD) before promoting baseline.")
    _add_common_hw_args(p_conf)
    _add_common_run_args(p_conf, is_eval=True)
    _add_eval_gate_args(p_conf)
    p_conf.add_argument("--out-new-baseline", type=Path, required=True, help="Write promoted baseline JSON only on CONFIRMED_PROMOTE.")
    p_conf.add_argument("--snapshot-dir", type=Path, default=None)
    p_conf.set_defaults(func=cmd_confirm)

    p_st = sub.add_parser("self-test", help="Run all 12 offline verification suites.")
    p_st.set_defaults(func=cmd_self_test)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "kld_fast_slice", None) == "":
        args.kld_fast_slice = None
    if hasattr(args, "extra_decode_args") and args.extra_decode_args:
        flat_extra: List[str] = []
        for item in args.extra_decode_args:
            flat_extra.extend(shlex.split(item) if any(ch.isspace() for ch in item) else [item])
        args.extra_decode_args = flat_extra
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
