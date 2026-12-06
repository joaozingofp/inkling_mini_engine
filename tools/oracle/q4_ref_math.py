"""Exact Qwen4-35B-A3B FP64/FP32 Reference Math & Quantization Oracle.

Matches refs/qwen4_meta/modeling_qwen4_moe.py and IMPLEMENTATION_PLAN_QWEN4.md
(v1.2, §1.1) verbatim, using pure NumPy + Python stdlib (no PyTorch dependency).

Key invariants enforced:
- Qwen4MoeTextRMSNorm (+1.0, optional group_size=2048) vs
  Qwen4MoeTextRMSNormGated (plain weight, NO +1.0, sigmoid(z_t) output gate)
- 4-stream Qwen4MoeTextGatedResidual HyperConnections (NOT Sinkhorn-Knopp) +
  final hyper_connection_mixer (use_combine=False, NO extra final RMSNorm)
- Gated DeltaNet recurrence (H_k=16, H_v=32, d_k=d_v=128, FP32 state, 0-ULP rollback)
- QSA 2x gated q_proj [D -> 2*H_q*head_dim] split [Q, gate], q_norm/k_norm (+1.0),
  partial M-RoPE (64/256 rotated, [64..255] 0-ULP passthrough, rope_theta=10_000_000),
  index_qk_proj ([q_idx: 4x128, k_idx: 1x128]), k_idx block-4 compression
  (FP32 mean-pool -> k_layernorm +1.0 -> RoPE at group-start pos),
  ReLU-sum/sqrt(128) indexer score, top-512 block selection, sigmoid(gate) before o_proj,
  11 QSA layers (0..9 + MTP L10) & 0-ULP rollback
- layers.1 PLE/Engram at Layer-1 ENTRY (eos_token_id=248044 segment reset,
  16 prime-mod bigram/trigram hashes, signed-sqrt gating, causal conv1d K=4
  dilation=3 short_conv_state_len=9)
- MTP Layer 0 (full_attention QSA + 256 routed experts + HC)
- NVFP4_4_5BPW, Q3_SYM_E4M3 (zero-preserving dyadic), Q8_0_BLK32 (136 B/row),
  and 128x128 block-FP8 reference quant/dequant math + HQ-1..HQ-5 guards
"""

from __future__ import annotations

import copy
import math
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Architectural & Hybrid Quantization Constants (IMPLEMENTATION_PLAN_QWEN4.md)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 248_320
EOS_TOKEN_ID = 248_044
BOS_TOKEN_ID = 248_044
HIDDEN_DIM = 2_048
MOE_INTER = 512
NUM_LAYERS = 40
EXPERTS_PER_LAYER = 256
TOP_K = 8
HC_COUNT = 4
HC_LOWRANK = 256

GDN_K_HEADS = 16
GDN_V_HEADS = 32
GDN_HEAD_DIM = 128
GDN_CONV_KERNEL = 4

QSA_Q_HEADS = 16
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_ROTARY_DIM = 64
ROPE_THETA = 10_000_000.0
MROPE_SECTION = (11, 11, 10)
INDEXER_N_HEADS = 4
INDEXER_KV_HEADS = 1
INDEXER_HEAD_DIM = 128
INDEXER_BUDGET = 2_048
INDEXER_COMPRESS_RATIO = 4
NUM_QSA_MAIN_LAYERS = 10
NUM_QSA_TOTAL_LAYERS = 11  # 0..9 main + 10 MTP

PLE_LAYER_IDX = 1  # 0-indexed (ple_layer_ids = [2] 1-indexed)
PLE_LAYER_MASK = 0x2
LAYER_TYPES_MASK = 0x0000008888888888
PLE_NGRAM_SIZE = 3
PLE_HEADS_PER_NGRAM = 8
PLE_TOTAL_HEADS = 16
PLE_EMBED_DIM = 2_048
PLE_ROW_WIDTH = 128
PLE_CONV_KERNEL = 4
PLE_CONV_DILATION = 3
PLE_SHORT_CONV_STATE_LEN = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION  # 9
PLE_VOCAB_BASE = 10_000_000
PLE_VOCAB_DIVISOR = 512
ENGRAM_NUM_ROWS = 160_003_584

# Hybrid Quantization Invariants (HQ-1..HQ-5)
FORMAT_NVFP4_4_5BPW = 0
FORMAT_Q3_SYM_E4M3 = 1
BOUNDARY_LAYERS = frozenset({0, 1, 38, 39})

# Q3_SYM_E4M3 Zero-Preserving Dyadic Codebook (§1.1 #2)
Q3_MAG_LUT = np.array([0.0, 0.25, 0.5625, 1.0], dtype=np.float32)
Q3_THRESHOLDS = (0.125, 0.40625, 0.78125)

# E2M1 4-bit Float Codebook (§1.1 #1)
E2M1_MAG_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_LUT = np.concatenate([E2M1_MAG_LUT, -E2M1_MAG_LUT]).astype(np.float32)


# ---------------------------------------------------------------------------
# CRC32C (Castagnoli — matches SSE4.2 _mm_crc32_u64 / _mm_crc32_u8 bit-exact)
# ---------------------------------------------------------------------------

def _build_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
        table.append(crc & 0xFFFFFFFF)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Compute Castagnoli CRC32C matching x86 SSE4.2 hardware instructions."""
    crc = (~init) & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# E4M3FN & E2M1 Tables & Quantization / Dequantization Reference Math
# ---------------------------------------------------------------------------

def decode_e4m3fn_unsigned_scalar(b: int) -> float:
    """Decode unsigned E4M3FN byte (0x7F/0xFF masked strictly to 0.0f)."""
    u = int(b) & 0x7F
    if u == 0x7F:
        return 0.0
    e = (u >> 3) & 0xF
    m = u & 0x7
    if e == 0:
        return float(m) * (2.0 ** -9)
    return (1.0 + float(m) / 8.0) * (2.0 ** (e - 7))


def decode_e4m3fn_signed_scalar(b: int) -> float:
    """Decode signed FP8 E4M3FN byte (0x7F/0xFF -> 0.0f, zero NaN)."""
    u = int(b) & 0xFF
    if (u & 0x7F) == 0x7F:
        return 0.0
    mag = decode_e4m3fn_unsigned_scalar(u & 0x7F)
    return -mag if (u & 0x80) else mag


E4M3FN_UNSIGNED_LUT = np.array(
    [decode_e4m3fn_unsigned_scalar(i) for i in range(256)], dtype=np.float32
)
E4M3FN_SIGNED_LUT = np.array(
    [decode_e4m3fn_signed_scalar(i) for i in range(256)], dtype=np.float32
)

# Sorted valid unsigned E4M3FN values (codes 0..126; code 127 is NaN -> excluded)
_E4M3FN_VALID_VALS = E4M3FN_UNSIGNED_LUT[:127].copy()


def encode_e4m3fn_unsigned(vals: np.ndarray) -> np.ndarray:
    """Encode non-negative floats to nearest unsigned E4M3FN byte in [0..126]."""
    arr = np.asarray(vals, dtype=np.float32)
    arr = np.where(np.isfinite(arr), np.clip(arr, 0.0, 448.0), 0.0)
    idx = np.searchsorted(_E4M3FN_VALID_VALS, arr)
    idx = np.clip(idx, 0, 126)
    prev_idx = np.maximum(idx - 1, 0)
    d_cur = np.abs(_E4M3FN_VALID_VALS[idx] - arr)
    d_prev = np.abs(_E4M3FN_VALID_VALS[prev_idx] - arr)
    best = np.where(d_prev <= d_cur, prev_idx, idx)
    return best.astype(np.uint8)


def encode_e4m3fn_signed(vals: np.ndarray) -> np.ndarray:
    """Encode signed floats to nearest FP8 E4M3FN byte (never emitting 0x7F/0xFF)."""
    arr = np.asarray(vals, dtype=np.float32)
    sign = (arr < 0.0).astype(np.uint8) << 7
    mag_u8 = encode_e4m3fn_unsigned(np.abs(arr))
    # Canonicalize -0.0 to +0.0 (code 0x00)
    return np.where(mag_u8 == 0, np.uint8(0), sign | mag_u8).astype(np.uint8)


def gpu_split_scale_unpack_nvfp4_pair(nibble: int, scale_byte: int) -> float:
    """Exact software model of GPU DenormPreserve-16 split-scale NVFP4 unpack (§1.1 #1).

    Verifies zero overflow, zero FTZ on 0x0200 / subnormals, and zero NaN/INF.
    """
    n = int(nibble) & 0xF
    b = int(scale_byte) & 0xFF
    h_e2m1 = np.uint16(((n & 7) << 9) | ((n & 8) << 12))
    f16_e2m1 = h_e2m1.view(np.float16) * np.float16(1024.0)

    u_scl = b & 0x7F
    h_scl = np.uint16(0 if u_scl == 0x7F else (u_scl << 7))
    f16_scl = h_scl.view(np.float16) * np.float16(4096.0)

    # Mandatory FP32 scale-apply widening (never FP16 * FP16)
    return float(np.float32(f16_e2m1) * np.float32(f16_scl))


def validate_hybrid_quant_invariants(
    layer_id: int,
    format_id: int,
    *,
    is_vram: bool = False,
    num_layers: int = NUM_LAYERS,
) -> None:
    """Enforce HQ-1, HQ-2, HQ-3 invariants (raises ValueError on violation)."""
    if format_id not in (FORMAT_NVFP4_4_5BPW, FORMAT_Q3_SYM_E4M3):
        raise ValueError(f"HQ-1 violation: invalid format_id={format_id}")
    if is_vram and format_id != FORMAT_NVFP4_4_5BPW:
        raise ValueError(
            f"HQ-2 violation (INVALID_PROMO_FORMAT): VRAM slot cannot use format_id={format_id}"
        )
    if num_layers == NUM_LAYERS and layer_id in BOUNDARY_LAYERS and format_id != FORMAT_NVFP4_4_5BPW:
        raise ValueError(
            f"HQ-1/HQ-3 violation: boundary layer {layer_id} must be sealed NVFP4_4_5BPW (0), got {format_id}"
        )


def quantize_nvfp4_block16(
    weights: np.ndarray,
    *,
    use_tensor_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize 2D weight [N, K] (K % 16 == 0) to planar NVFP4 (4.5-bpw).

    Returns:
        nibbles: uint8 [N, K // 2] (lo nibble = even k, hi nibble = odd k)
        scales:  uint8 [N, K // 16] (unsigned E4M3FN block-16 scales)
        tensor_scale: float32 global scale factor
    """
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % 16) != 0:
        raise ValueError(f"NVFP4 requires 2D [N, K] with K % 16 == 0, got {w.shape}")
    N, K = w.shape
    w_blk = w.reshape(N, K // 16, 16)
    amax = np.max(np.abs(w_blk), axis=-1)  # [N, K//16]

    max_global = float(np.max(amax)) if amax.size > 0 else 0.0
    if use_tensor_scale and max_global > 0.0:
        # Target block scales around E4M3FN sweet spot (max 448.0 * 6.0 = 2688.0)
        tensor_scale = float(np.float32(max_global / (6.0 * 448.0)))
        if tensor_scale < 1e-12:
            tensor_scale = 1.0
    else:
        tensor_scale = 1.0

    raw_scl = amax / (6.0 * tensor_scale)
    scl_u8 = encode_e4m3fn_unsigned(raw_scl)
    scl_f32 = E4M3FN_UNSIGNED_LUT[scl_u8] * np.float32(tensor_scale)

    # Normalize each block by its quantized scale (zero-division-warning free)
    safe_scl = np.where(scl_f32 > 0.0, scl_f32, np.float32(1.0))
    inv_scl = np.where(scl_f32 > 0.0, np.float32(1.0) / safe_scl, np.float32(0.0))
    w_norm = w_blk * inv_scl[..., None]

    # Quantize to nearest E2M1 code
    sign = (w_norm < 0.0).astype(np.uint8)
    abs_w = np.abs(w_norm)
    # Midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    # Use side="right" (>= midpoint rounds up) to match C++ quant_packer.cpp bit-for-bit.
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    mag_idx = np.searchsorted(mids, abs_w, side="right").astype(np.uint8)
    # Canonicalize -0.0 -> +0.0
    code = np.where(mag_idx == 0, np.uint8(0), (sign << 3) | mag_idx).astype(np.uint8)
    code_flat = code.reshape(N, K)
    nibbles = (code_flat[:, 0::2] | (code_flat[:, 1::2] << 4)).astype(np.uint8)
    return nibbles, scl_u8, float(tensor_scale)


def dequantize_nvfp4_block16(
    nibbles: np.ndarray,
    scales: np.ndarray,
    tensor_scale: float = 1.0,
) -> np.ndarray:
    """Dequantize planar NVFP4 block-16 [N, K//2] + [N, K//16] -> FP32 [N, K]."""
    nib = np.asarray(nibbles, dtype=np.uint8)
    scl = np.asarray(scales, dtype=np.uint8)
    N, K_half = nib.shape
    K = K_half * 2
    lo = nib & 0x0F
    hi = (nib >> 4) & 0x0F
    codes = np.empty((N, K), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    vals = E2M1_LUT[codes].reshape(N, K // 16, 16)
    scl_f32 = E4M3FN_UNSIGNED_LUT[scl] * np.float32(tensor_scale)
    return (vals * scl_f32[..., None]).reshape(N, K).astype(np.float32)


def quantize_q3_sym_e4m3_block16(
    weights: np.ndarray,
    *,
    use_tensor_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Quantize 2D weight [N, K] (K % 16 == 0) to zero-preserving Q3_SYM_E4M3 (3.5-bpw).

    Bit packing per 16-weight block (§1.1 #2):
    - q_lo: uint8 [N, K // 4] — 4 weights/byte, 2-bit mag at bits [2k+1:2k]
    - q_hi: uint8 [N, K // 8] — 8 weights/byte, 1-bit sign at bit k (0 when q_lo == 0)
    - scales: uint8 [N, K // 16] — unsigned E4M3FN block-16 scales
    """
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % 16) != 0:
        raise ValueError(f"Q3_SYM_E4M3 requires 2D [N, K] with K % 16 == 0, got {w.shape}")
    N, K = w.shape
    w_blk = w.reshape(N, K // 16, 16)
    amax = np.max(np.abs(w_blk), axis=-1)

    max_global = float(np.max(amax)) if amax.size > 0 else 0.0
    if use_tensor_scale and max_global > 0.0:
        tensor_scale = float(np.float32(max_global / 448.0))
        if tensor_scale < 1e-12:
            tensor_scale = 1.0
    else:
        tensor_scale = 1.0

    raw_scl = amax / tensor_scale
    scl_u8 = encode_e4m3fn_unsigned(raw_scl)
    scl_f32 = E4M3FN_UNSIGNED_LUT[scl_u8] * np.float32(tensor_scale)

    safe_scl = np.where(scl_f32 > 0.0, scl_f32, np.float32(1.0))
    inv_scl = np.where(scl_f32 > 0.0, np.float32(1.0) / safe_scl, np.float32(0.0))
    w_norm = w_blk * inv_scl[..., None]

    abs_w = np.abs(w_norm)
    q_lo_unpacked = np.zeros_like(abs_w, dtype=np.uint8)
    q_lo_unpacked = np.where(abs_w >= Q3_THRESHOLDS[0], np.uint8(1), q_lo_unpacked)
    q_lo_unpacked = np.where(abs_w >= Q3_THRESHOLDS[1], np.uint8(2), q_lo_unpacked)
    q_lo_unpacked = np.where(abs_w >= Q3_THRESHOLDS[2], np.uint8(3), q_lo_unpacked)

    # Canonical q_hi = 0 whenever q_lo == 0 (zero-preserving)
    q_hi_unpacked = np.where((q_lo_unpacked != 0) & (w_norm < 0.0), np.uint8(1), np.uint8(0))

    ql = q_lo_unpacked.reshape(N, K // 4, 4)
    q_lo = (
        ql[:, :, 0]
        | (ql[:, :, 1] << 2)
        | (ql[:, :, 2] << 4)
        | (ql[:, :, 3] << 6)
    ).astype(np.uint8)

    qh = q_hi_unpacked.reshape(N, K // 8, 8)
    q_hi = np.zeros((N, K // 8), dtype=np.uint8)
    for b in range(8):
        q_hi |= qh[:, :, b] << b

    return q_lo, q_hi, scl_u8, float(tensor_scale)


def dequantize_q3_sym_e4m3_block16(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    scales: np.ndarray,
    tensor_scale: float = 1.0,
) -> np.ndarray:
    """Dequantize zero-preserving Q3_SYM_E4M3 [N, K//4], [N, K//8], [N, K//16] -> FP32 [N, K]."""
    ql = np.asarray(q_lo, dtype=np.uint8)
    qh = np.asarray(q_hi, dtype=np.uint8)
    scl = np.asarray(scales, dtype=np.uint8)
    N, K_q4 = ql.shape
    K = K_q4 * 4

    mag_idx = np.empty((N, K), dtype=np.uint8)
    mag_idx[:, 0::4] = ql & 0x3
    mag_idx[:, 1::4] = (ql >> 2) & 0x3
    mag_idx[:, 2::4] = (ql >> 4) & 0x3
    mag_idx[:, 3::4] = (ql >> 6) & 0x3

    sign_bit = np.empty((N, K), dtype=np.uint8)
    for b in range(8):
        sign_bit[:, b::8] = (qh >> b) & 0x1

    mag = Q3_MAG_LUT[mag_idx]
    signed_mag = np.where(sign_bit != 0, -mag, mag).reshape(N, K // 16, 16)
    scl_f32 = E4M3FN_UNSIGNED_LUT[scl] * np.float32(tensor_scale)
    return (signed_mag * scl_f32[..., None]).reshape(N, K).astype(np.float32)


def quantize_q8_0_blk32_rows(rows_f32: np.ndarray) -> np.ndarray:
    """Pack [R, 128] FP32 rows into Q8_0_BLK32 (136 B/row = 128 B int8 + 4 x FP16 scales)."""
    arr = np.asarray(rows_f32, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 128:
        raise ValueError(f"Q8_0_BLK32 expects [R, 128], got {arr.shape}")
    R = arr.shape[0]
    blk = arr.reshape(R, 4, 32)
    amax = np.max(np.abs(blk), axis=-1)  # [R, 4]
    scl_f16 = (amax / 127.0).astype(np.float16)
    scl_f32 = scl_f16.astype(np.float32)
    safe_scl = np.where(scl_f32 > 0.0, scl_f32, np.float32(1.0))
    inv_scl = np.where(scl_f32 > 0.0, np.float32(1.0) / safe_scl, np.float32(0.0))
    q = np.clip(np.rint(blk * inv_scl[..., None]), -127, 127).astype(np.int8)
    out = np.empty((R, 136), dtype=np.uint8)
    out[:, :128] = q.reshape(R, 128).view(np.uint8)
    out[:, 128:136] = scl_f16.view(np.uint8).reshape(R, 8)
    return out


def dequantize_q8_0_blk32_rows(packed: np.ndarray) -> np.ndarray:
    """Unpack [R, 136] uint8 Q8_0_BLK32 rows -> [R, 128] FP32."""
    p = np.asarray(packed, dtype=np.uint8)
    if p.ndim != 2 or p.shape[1] != 136:
        raise ValueError(f"Q8_0_BLK32 expects [R, 136], got {p.shape}")
    R = p.shape[0]
    q = p[:, :128].view(np.int8).reshape(R, 4, 32).astype(np.float32)
    scl = np.ascontiguousarray(p[:, 128:136]).view(np.float16).reshape(R, 4).astype(np.float32)
    return (q * scl[..., None]).reshape(R, 128).astype(np.float32)


def dequantize_fp8_block128(
    weight_fp8_u8: np.ndarray,
    weight_scale_inv: np.ndarray,
    block_size: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Dequantize 128x128 block-FP8 E4M3FN weight matrix to FP32."""
    w_u8 = np.asarray(weight_fp8_u8, dtype=np.uint8)
    scale = np.asarray(weight_scale_inv, dtype=np.float32)
    rows, cols = w_u8.shape
    br, bc = block_size
    w_f32 = E4M3FN_SIGNED_LUT[w_u8]
    # Expand block scales to match weight shape (supports edge blocks cleanly)
    s_rep = np.repeat(np.repeat(scale, br, axis=0), bc, axis=1)[:rows, :cols]
    return (w_f32 * s_rep).astype(np.float32)


# ---------------------------------------------------------------------------
# Norms & Activations (modeling_qwen4_moe.py:76-120)
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    # Numerically stable sigmoid without overflow warnings
    pos = x64 >= 0
    out = np.empty_like(x64)
    out[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    exp_x = np.exp(x64[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out.astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return (x32 * sigmoid(x32)).astype(np.float32)


def softplus(x: np.ndarray, beta: float = 1.0, threshold: float = 20.0) -> np.ndarray:
    """Exact softplus matching PyTorch F.softplus and §1.1 #4."""
    x32 = np.asarray(x, dtype=np.float32)
    bx = beta * x32
    return np.where(bx <= threshold, np.log1p(np.exp(np.minimum(bx, threshold))) / beta, x32).astype(
        np.float32
    )


def l2norm(x: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    """Exact l2norm matching modeling_qwen4_moe.py:236-239."""
    x32 = np.asarray(x, dtype=np.float32)
    inv_norm = 1.0 / np.sqrt(np.sum(x32 * x32, axis=axis, keepdims=True) + np.float32(eps))
    return (x32 * inv_norm).astype(np.float32)


def rmsnorm_qwen4(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
    group_size: int | None = None,
) -> np.ndarray:
    """Exact Qwen4MoeTextRMSNorm (modeling_qwen4_moe.py:76-96): +1.0 zero-centered."""
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(weight, dtype=np.float32)
    orig_shape = x32.shape
    if group_size is not None:
        if orig_shape[-1] % group_size != 0:
            raise ValueError(f"last dim {orig_shape[-1]} not divisible by group_size {group_size}")
        xg = x32.reshape(*orig_shape[:-1], -1, group_size)
        inv_rms = 1.0 / np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + np.float32(eps))
        normed = (xg * inv_rms).reshape(orig_shape)
    else:
        inv_rms = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
        normed = x32 * inv_rms
    return (normed * (np.float32(1.0) + w32)).astype(np.float32)


def rmsnorm_gated_qwen4(
    hidden_states: np.ndarray,
    weight: np.ndarray,
    gate: np.ndarray,
    eps: float = 1e-6,
    activation: str = "sigmoid",
) -> np.ndarray:
    """Exact Qwen4MoeTextRMSNormGated (modeling_qwen4_moe.py:104-120, 496).

    CRITICAL: NO +1.0 offset on weight, and output_gate_type='sigmoid'!
    """
    x32 = np.asarray(hidden_states, dtype=np.float32)
    w32 = np.asarray(weight, dtype=np.float32)
    g32 = np.asarray(gate, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    normed = w32 * (x32 * inv_rms)
    if activation == "sigmoid":
        act = sigmoid(g32)
    elif activation == "silu":
        act = silu(g32)
    else:
        raise ValueError(f"Unsupported RMSNormGated activation: {activation}")
    return (normed * act).astype(np.float32)


# ---------------------------------------------------------------------------
# 4-Stream Gated-Residual HyperConnections (modeling_qwen4_moe.py:1491-1520)
# ---------------------------------------------------------------------------

def hc_expand_input(embed: np.ndarray, hc_count: int = HC_COUNT) -> np.ndarray:
    """Expand token embedding [..., D] -> [..., hc_count * D] (X_0)."""
    return np.tile(np.asarray(embed, dtype=np.float32), (1,) * (embed.ndim - 1) + (hc_count,))


def hc_gated_residual(
    hyper_input: np.ndarray,
    hc_norm_weight: np.ndarray,
    input_mix_weight_down: np.ndarray,
    input_mix_weight_up: np.ndarray,
    block_inject_weight: np.ndarray | None = None,
    *,
    hc_count: int = HC_COUNT,
    eps: float = 1e-6,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Qwen4MoeTextGatedResidual (NOT Sinkhorn-Knopp).

    When block_inject_weight is None (use_combine=False, final hyper_connection_mixer),
    returns mixed_input [..., D] directly (NO extra final RMSNorm).
    Otherwise returns (mixed_input, hyper_input, injection_weights).
    """
    x = np.asarray(hyper_input, dtype=np.float32)
    hc_hidden = x.shape[-1]
    if hc_hidden % hc_count != 0:
        raise ValueError(f"hc_hidden={hc_hidden} not divisible by hc_count={hc_count}")
    hidden_size = hc_hidden // hc_count

    h_norm = rmsnorm_qwen4(x, hc_norm_weight, eps=eps, group_size=hidden_size)
    z = silu((h_norm @ np.asarray(input_mix_weight_down, dtype=np.float32).T) / np.float32(hc_count))
    w = sigmoid(z @ np.asarray(input_mix_weight_up, dtype=np.float32).T)
    w_4 = w.reshape(*x.shape[:-1], hc_count, hidden_size)
    h_norm_4 = h_norm.reshape(*x.shape[:-1], hc_count, hidden_size)
    mixed_input = np.mean(w_4 * h_norm_4, axis=-2).astype(np.float32)

    if block_inject_weight is None:
        return mixed_input
    inj = (
        np.float32(2.0)
        * sigmoid((h_norm @ np.asarray(block_inject_weight, dtype=np.float32).T) / np.float32(hc_count))
    ).astype(np.float32)
    return mixed_input, x, inj


def hc_inject(
    hyper_input: np.ndarray,
    sublayer_out: np.ndarray,
    injection_weights: np.ndarray,
    hc_count: int = HC_COUNT,
) -> np.ndarray:
    """Post-sublayer residual writeback: X_next[s] = X[s] + inj[s] * sublayer_out."""
    x = np.asarray(hyper_input, dtype=np.float32)
    out = np.asarray(sublayer_out, dtype=np.float32)
    inj = np.asarray(injection_weights, dtype=np.float32)
    injection = out[..., None, :] * inj[..., :, None]
    return (x + injection.reshape(*x.shape[:-1], hc_count * out.shape[-1])).astype(np.float32)


# ---------------------------------------------------------------------------
# Gated DeltaNet Recurrence (modeling_qwen4_moe.py:385-649, §1.1 #4)
# ---------------------------------------------------------------------------

@dataclass
class GatedDeltaNetState:
    """FP32 Gated DeltaNet recurrent + conv1d state with 0-ULP snapshot/restore."""

    S: np.ndarray  # [H_v, d_k, d_v] FP32
    conv_state: np.ndarray  # [conv_dim, K_conv - 1] FP32

    @classmethod
    def zeros(
        cls,
        num_k_heads: int = GDN_K_HEADS,
        num_v_heads: int = GDN_V_HEADS,
        head_k_dim: int = GDN_HEAD_DIM,
        head_v_dim: int = GDN_HEAD_DIM,
        conv_kernel: int = GDN_CONV_KERNEL,
    ) -> "GatedDeltaNetState":
        conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
        return cls(
            S=np.zeros((num_v_heads, head_k_dim, head_v_dim), dtype=np.float32),
            conv_state=np.zeros((conv_dim, conv_kernel - 1), dtype=np.float32),
        )

    def snapshot(self) -> "GatedDeltaNetState":
        return GatedDeltaNetState(S=self.S.copy(), conv_state=self.conv_state.copy())

    def restore(self, snap: "GatedDeltaNetState") -> None:
        np.copyto(self.S, snap.S)
        np.copyto(self.conv_state, snap.conv_state)


def gdn_step(
    u_t: np.ndarray,
    weights: dict[str, np.ndarray],
    state: GatedDeltaNetState,
    *,
    num_k_heads: int = GDN_K_HEADS,
    num_v_heads: int = GDN_V_HEADS,
    head_k_dim: int = GDN_HEAD_DIM,
    head_v_dim: int = GDN_HEAD_DIM,
    eps: float = 1e-6,
    output_gate_type: str = "sigmoid",
) -> np.ndarray:
    """Single-token Gated DeltaNet decode step (mutates `state` in place, FP32)."""
    u = np.asarray(u_t, dtype=np.float32)  # [D]
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim

    qkv_raw = u @ np.asarray(weights["in_proj_qkv"], dtype=np.float32).T  # [conv_dim]
    z_t = (u @ np.asarray(weights["in_proj_z"], dtype=np.float32).T).reshape(num_v_heads, head_v_dim)
    b_t = u @ np.asarray(weights["in_proj_b"], dtype=np.float32).T  # [H_v]
    a_t = u @ np.asarray(weights["in_proj_a"], dtype=np.float32).T  # [H_v]

    # Causal depthwise conv1d (K=4) + SiLU
    conv_w = np.asarray(weights["conv1d"], dtype=np.float32)
    if conv_w.ndim == 3:
        conv_w = conv_w[:, 0, :]  # [conv_dim, K]
    k_len = conv_w.shape[1]
    window = np.concatenate([state.conv_state, qkv_raw[:, None]], axis=-1)  # [conv_dim, K]
    np.copyto(state.conv_state, window[:, -(k_len - 1) :])
    qkv_conv = silu(np.sum(window * conv_w, axis=-1))

    q_conv = qkv_conv[:key_dim].reshape(num_k_heads, head_k_dim)
    k_conv = qkv_conv[key_dim : 2 * key_dim].reshape(num_k_heads, head_k_dim)
    v_t = qkv_conv[2 * key_dim : 2 * key_dim + val_dim].reshape(num_v_heads, head_v_dim)

    # GQA repeat_interleave
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        q_conv = np.repeat(q_conv, rep, axis=0)
        k_conv = np.repeat(k_conv, rep, axis=0)

    # L2-norm + q scaling by 1/sqrt(d_k)
    q_t = l2norm(q_conv, axis=-1, eps=eps) / np.float32(math.sqrt(head_k_dim))
    k_t = l2norm(k_conv, axis=-1, eps=eps)

    # Gates per head
    A_log = np.asarray(weights["A_log"], dtype=np.float32)
    dt_bias = np.asarray(weights["dt_bias"], dtype=np.float32)
    g_t = -np.exp(A_log) * softplus(a_t + dt_bias)
    alpha_t = np.exp(g_t).astype(np.float32)
    beta_t = sigmoid(b_t)

    # Delta rule recurrence in FP32
    S_dec = state.S * alpha_t[:, None, None]
    v_pred = np.sum(S_dec * k_t[:, :, None], axis=1)  # [H_v, d_v]
    delta = (v_t - v_pred) * beta_t[:, None]
    S_new = S_dec + k_t[:, :, None] * delta[:, None, :]
    np.copyto(state.S, S_new.astype(np.float32))
    o_t = np.sum(state.S * q_t[:, :, None], axis=1)  # [H_v, d_v]

    # Qwen4MoeTextRMSNormGated (plain weight, NO +1.0, sigmoid(z_t))
    y_t = rmsnorm_gated_qwen4(
        o_t, weights["norm"], z_t, eps=eps, activation=output_gate_type
    ).reshape(-1)
    out_t = y_t @ np.asarray(weights["out_proj"], dtype=np.float32).T
    return out_t.astype(np.float32)


def gdn_forward_seq(
    u_seq: np.ndarray,
    weights: dict[str, np.ndarray],
    state: GatedDeltaNetState,
    **kwargs: Any,
) -> np.ndarray:
    """Sequential Gated DeltaNet over [T, D] tokens (exact match to step-by-step)."""
    T = u_seq.shape[0]
    outs = [gdn_step(u_seq[t], weights, state, **kwargs) for t in range(T)]
    return np.stack(outs, axis=0)


# ---------------------------------------------------------------------------
# Partial M-RoPE & QSA (modeling_qwen4_moe.py:1040-1488, §1.1 #7)
# ---------------------------------------------------------------------------

def compute_rope_cos_sin(
    positions: np.ndarray | int,
    *,
    rotary_dim: int = QSA_ROTARY_DIM,
    rope_theta: float = ROPE_THETA,
    mrope_section: tuple[int, int, int] = MROPE_SECTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Qwen4MoeTextRotaryEmbedding partial M-RoPE cos/sin in FP64->FP32.

    Supports scalar int, 1D [T] positions (text-only: T==H==W), or 2D [3, T].
    Returns (cos, sin) of shape [..., rotary_dim] in FP32.
    """
    inv_freq = 1.0 / (
        float(rope_theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim))
    )
    pos = np.asarray(positions, dtype=np.int64)
    scalar_in = pos.ndim == 0
    if scalar_in:
        pos_3 = np.broadcast_to(pos.reshape(1, 1), (3, 1))
    elif pos.ndim == 1:
        pos_3 = np.broadcast_to(pos[None, :], (3, pos.shape[0]))
    elif pos.ndim == 2 and pos.shape[0] == 3:
        pos_3 = pos
    else:
        raise ValueError(f"Unsupported positions shape: {pos.shape}")

    freqs = pos_3[..., None].astype(np.float64) * inv_freq[None, None, :]  # [3, T, rotary_dim//2]
    cos_raw = np.cos(freqs)
    sin_raw = np.sin(freqs)

    def _recompose(freq: np.ndarray) -> np.ndarray:
        out = freq[0].copy()
        for dim, offset in ((1, 1), (2, 2)):
            length = mrope_section[dim] * 3
            out[..., offset:length:3] = freq[dim, ..., offset:length:3]
        return np.concatenate([out, out], axis=-1)

    cos = _recompose(cos_raw).astype(np.float32)
    sin = _recompose(sin_raw).astype(np.float32)
    if scalar_in:
        return cos[0], sin[0]
    return cos, sin


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_partial_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply partial RoPE to [..., :rotary_dim] with 0-ULP passthrough on [..., rotary_dim:]."""
    rotary_dim = cos.shape[-1]
    x_rope = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    rotated = (x_rope * cos + _rotate_half(x_rope) * sin).astype(x.dtype)
    if x_nope.shape[-1] == 0:
        return rotated
    return np.concatenate([rotated, x_nope], axis=-1)


@dataclass
class QSAState:
    """Per-layer QSA KV cache + FP8/FP32 block-4 indexer cache with 0-ULP rollback."""

    k_cache: list[np.ndarray] = field(default_factory=list)  # list of [H_kv, head_dim]
    v_cache: list[np.ndarray] = field(default_factory=list)  # list of [H_kv, head_dim]
    k_idx_blocks: list[np.ndarray] = field(default_factory=list)  # list of [idx_head_dim] FP32
    k_idx_tail: np.ndarray = field(
        default_factory=lambda: np.zeros((INDEXER_COMPRESS_RATIO, INDEXER_HEAD_DIM), dtype=np.float32)
    )
    tail_len: int = 0
    tail_group_start_pos: int = 0
    seq_len: int = 0

    def snapshot(self) -> "QSAState":
        return QSAState(
            k_cache=[x.copy() for x in self.k_cache],
            v_cache=[x.copy() for x in self.v_cache],
            k_idx_blocks=[x.copy() for x in self.k_idx_blocks],
            k_idx_tail=self.k_idx_tail.copy(),
            tail_len=self.tail_len,
            tail_group_start_pos=self.tail_group_start_pos,
            seq_len=self.seq_len,
        )

    def restore(self, snap: "QSAState") -> None:
        self.k_cache = [x.copy() for x in snap.k_cache]
        self.v_cache = [x.copy() for x in snap.v_cache]
        self.k_idx_blocks = [x.copy() for x in snap.k_idx_blocks]
        np.copyto(self.k_idx_tail, snap.k_idx_tail)
        self.tail_len = snap.tail_len
        self.tail_group_start_pos = snap.tail_group_start_pos
        self.seq_len = snap.seq_len


def _quant_dequant_kv_nvfp4(x_kv: np.ndarray) -> np.ndarray:
    """Simulate native NVFP4 block-16 KV quant/dequant on [H_kv, head_dim]."""
    nib, scl, t_scl = quantize_nvfp4_block16(x_kv, use_tensor_scale=False)
    return dequantize_nvfp4_block16(nib, scl, t_scl)


def _quant_dequant_k_idx_fp8(k_blk: np.ndarray) -> np.ndarray:
    """Simulate FP8 E4M3FN + FP16 block scale for compressed k_idx [128]."""
    amax = float(np.max(np.abs(k_blk)))
    scl = np.float16(amax / 448.0) if amax > 0.0 else np.float16(0.0)
    scl_f32 = float(scl)
    if scl_f32 == 0.0:
        return np.zeros_like(k_blk, dtype=np.float32)
    q_u8 = encode_e4m3fn_signed(k_blk / scl_f32)
    return (E4M3FN_SIGNED_LUT[q_u8] * np.float32(scl_f32)).astype(np.float32)


def qsa_select_top_blocks(
    scores: np.ndarray,
    *,
    budget_blocks: int = INDEXER_BUDGET // INDEXER_COMPRESS_RATIO,
    sink_blocks: int = 0,
    local_blocks: int = 0,
) -> np.ndarray:
    """Deterministic Top-K block selection: max (score, -block_id), sorted ascending."""
    num_blocks = scores.shape[0]
    if num_blocks == 0:
        return np.zeros((0,), dtype=np.int32)
    s = np.asarray(scores, dtype=np.float32).copy()
    # Canonicalize -0.0f -> +0.0f
    s = np.where(s == 0.0, np.float32(0.0), s)
    if sink_blocks > 0:
        s[: min(sink_blocks, num_blocks)] = np.float32(np.inf)
    if local_blocks > 0:
        s[max(0, num_blocks - local_blocks) :] = np.float32(np.inf)

    k = min(budget_blocks, num_blocks)
    ids = np.arange(num_blocks, dtype=np.int32)
    # lexsort sorts ascending by last key first: primary = -s (descending score), secondary = +ids (lowest block_id wins ties)
    order = np.lexsort((ids, -s))
    selected = order[:k]
    selected = selected[np.isfinite(s[selected]) | np.isposinf(s[selected])]
    return np.sort(selected).astype(np.int32)


def qsa_step(
    u_t: np.ndarray,
    pos: int,
    weights: dict[str, np.ndarray],
    state: QSAState,
    *,
    num_q_heads: int = QSA_Q_HEADS,
    num_kv_heads: int = QSA_KV_HEADS,
    head_dim: int = QSA_HEAD_DIM,
    rotary_dim: int = QSA_ROTARY_DIM,
    rope_theta: float = ROPE_THETA,
    idx_n_heads: int = INDEXER_N_HEADS,
    idx_head_dim: int = INDEXER_HEAD_DIM,
    indexer_budget: int = INDEXER_BUDGET,
    compress_ratio: int = INDEXER_COMPRESS_RATIO,
    eps: float = 1e-6,
    quantize_kv_nvfp4: bool = False,
    quantize_idx_fp8: bool = False,
    sink_blocks: int = 0,
    local_blocks: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-token QSA decode step matching modeling_qwen4_moe.py:1292-1488.

    Returns:
        out_t: [D] FP32
        idx_scores: [num_complete_blocks] FP32
        selected_blocks: [<= budget_blocks] int32 ascending
    """
    u = np.asarray(u_t, dtype=np.float32)

    # 1. 2x gated q_proj [D -> num_q_heads * head_dim * 2], split per head into [Q, gate]
    qg = (u @ np.asarray(weights["q_proj"], dtype=np.float32).T).reshape(num_q_heads, 2 * head_dim)
    q = qg[:, :head_dim]
    gate = qg[:, head_dim:].reshape(-1)  # [num_q_heads * head_dim]

    k = (u @ np.asarray(weights["k_proj"], dtype=np.float32).T).reshape(num_kv_heads, head_dim)
    v = (u @ np.asarray(weights["v_proj"], dtype=np.float32).T).reshape(num_kv_heads, head_dim)

    # 2. q_norm & k_norm (+1.0) BEFORE partial M-RoPE
    q = rmsnorm_qwen4(q, weights["q_norm"], eps=eps)
    k = rmsnorm_qwen4(k, weights["k_norm"], eps=eps)

    cos, sin = compute_rope_cos_sin(pos, rotary_dim=rotary_dim, rope_theta=rope_theta)
    q = apply_partial_rope(q, cos, sin)
    k = apply_partial_rope(k, cos, sin)

    if quantize_kv_nvfp4:
        k = _quant_dequant_kv_nvfp4(k)
        v = _quant_dequant_kv_nvfp4(v)

    state.k_cache.append(k)
    state.v_cache.append(v)
    state.seq_len += 1

    # 3. index_qk_proj: [q_idx: 4x128, k_idx: 1x128]
    qk_idx = u @ np.asarray(weights["index_qk_proj"], dtype=np.float32).T
    q_idx_raw = qk_idx[: idx_n_heads * idx_head_dim].reshape(idx_n_heads, idx_head_dim)
    k_idx_raw = qk_idx[idx_n_heads * idx_head_dim :]

    q_idx = rmsnorm_qwen4(q_idx_raw, weights["q_layernorm"], eps=eps)
    q_idx = apply_partial_rope(q_idx, cos, sin)

    # 4. k_idx block-4 compression: FP32 mean-pool -> k_layernorm (+1.0) -> RoPE at group-start pos
    if state.tail_len == 0:
        state.tail_group_start_pos = pos
    state.k_idx_tail[state.tail_len] = k_idx_raw
    state.tail_len += 1

    if state.tail_len == compress_ratio:
        k_mean = np.mean(state.k_idx_tail, axis=0, dtype=np.float32)
        k_normed = rmsnorm_qwen4(k_mean, weights["k_layernorm"], eps=eps)
        cos0, sin0 = compute_rope_cos_sin(
            state.tail_group_start_pos, rotary_dim=rotary_dim, rope_theta=rope_theta
        )
        k_blk = apply_partial_rope(k_normed, cos0, sin0)
        if quantize_idx_fp8:
            k_blk = _quant_dequant_k_idx_fp8(k_blk)
        state.k_idx_blocks.append(k_blk)
        state.k_idx_tail.fill(0.0)
        state.tail_len = 0

    # 5. Indexer scores: ReLU(q_idx @ k_idx^T).sum(head=0..3) / sqrt(128)
    num_complete = len(state.k_idx_blocks)
    if num_complete > 0:
        k_mat = np.stack(state.k_idx_blocks, axis=0)  # [num_complete, idx_head_dim]
        dots = q_idx @ k_mat.T  # [4, num_complete]
        idx_scores = (
            np.sum(np.maximum(dots, np.float32(0.0)), axis=0) / np.float32(math.sqrt(idx_head_dim))
        ).astype(np.float32)
        idx_scores = np.where(idx_scores == 0.0, np.float32(0.0), idx_scores)
        selected_blocks = qsa_select_top_blocks(
            idx_scores,
            budget_blocks=indexer_budget // compress_ratio,
            sink_blocks=sink_blocks,
            local_blocks=local_blocks,
        )
    else:
        idx_scores = np.zeros((0,), dtype=np.float32)
        selected_blocks = np.zeros((0,), dtype=np.int32)

    # Expand selected blocks + incomplete tail tokens (include_tail=True)
    tok_indices: list[int] = []
    for b in selected_blocks:
        base = int(b) * compress_ratio
        tok_indices.extend(range(base, base + compress_ratio))
    if state.tail_len > 0:
        tail_start = num_complete * compress_ratio
        tok_indices.extend(range(tail_start, state.seq_len))

    # 6. Sparse Attention (GQA)
    K_sel = np.stack([state.k_cache[i] for i in tok_indices], axis=0)  # [S, H_kv, head_dim]
    V_sel = np.stack([state.v_cache[i] for i in tok_indices], axis=0)  # [S, H_kv, head_dim]
    rep = num_q_heads // num_kv_heads
    K_exp = np.repeat(K_sel, rep, axis=1)  # [S, H_q, head_dim]
    V_exp = np.repeat(V_sel, rep, axis=1)

    scaling = np.float32(head_dim ** -0.5)
    # logits: [H_q, S]
    attn_logits = np.einsum("hd,shd->hs", q, K_exp, optimize=True) * scaling
    attn_logits = attn_logits - np.max(attn_logits, axis=-1, keepdims=True)
    attn_probs = np.exp(attn_logits.astype(np.float64))
    attn_probs = (attn_probs / np.sum(attn_probs, axis=-1, keepdims=True)).astype(np.float32)
    attn_out = np.einsum("hs,shd->hd", attn_probs, V_exp, optimize=True)  # [H_q, head_dim]

    # 7. Gate before o_proj: attn_output.reshape(..., 4096) * sigmoid(gate)
    attn_flat = attn_out.reshape(-1) * sigmoid(gate)
    out_t = attn_flat @ np.asarray(weights["o_proj"], dtype=np.float32).T
    return out_t.astype(np.float32), idx_scores, selected_blocks


# ---------------------------------------------------------------------------
# layers.1 PLE / Engram (modeling_qwen4_moe.py:750-990, §1.1 #6)
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_ple_layer_multipliers(
    unigram_vocab_size: int = VOCAB_SIZE,
    ngram_size: int = PLE_NGRAM_SIZE,
    ple_layer_index: int = 0,
    seed: int = 0,
) -> np.ndarray:
    """Exact match to modeling_qwen4_moe.py:_build_layer_multipliers."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return np.array(multipliers, dtype=np.int64)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def build_ple_head_layout(
    ngram_vocab_size_base: int = PLE_VOCAB_BASE,
    ngram_size: int = PLE_NGRAM_SIZE,
    heads_per_ngram: int = PLE_HEADS_PER_NGRAM,
    ple_layer_index: int = 0,
    divisor: int = PLE_VOCAB_DIVISOR,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (head_vocab_sizes[16], head_offsets[16], padded_vocab_size=160_003_584)."""
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    sizes = []
    offsets = []
    total = 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = _find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    padded = math.ceil(total / divisor) * divisor
    return np.array(sizes, dtype=np.int64), np.array(offsets, dtype=np.int64), padded


def engram_shift_right_ignore_eos(
    token_ids: np.ndarray,
    shift: int,
    eos_token_id: int = EOS_TOKEN_ID,
) -> np.ndarray:
    """Exact match to Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos (1D or 2D)."""
    ids = np.asarray(token_ids, dtype=np.int64)
    was_1d = ids.ndim == 1
    if was_1d:
        ids = ids[None, :]
    if shift == 0:
        return ids[0].copy() if was_1d else ids.copy()

    batch_size, seq_len = ids.shape
    positions = np.arange(seq_len, dtype=np.int64)
    eos_positions = np.where(ids == eos_token_id, positions[None, :], -1)
    prev_eos_incl = np.maximum.accumulate(eos_positions, axis=1)
    prev_eos = np.concatenate(
        [np.full((batch_size, 1), -1, dtype=np.int64), prev_eos_incl[:, :-1]], axis=1
    )
    segment_start = prev_eos + 1
    position_in_segment = positions[None, :] - segment_start
    source_positions = positions - shift
    gather_pos = np.maximum(source_positions, 0)
    shifted = np.take_along_axis(ids, np.broadcast_to(gather_pos[None, :], (batch_size, seq_len)), axis=1)
    valid = (position_in_segment >= shift) & (source_positions[None, :] >= 0)
    out = np.where(valid, shifted, np.int64(eos_token_id))
    return out[0] if was_1d else out


def engram_hash_sequence(
    input_ids: np.ndarray,
    multipliers: np.ndarray,
    head_vocab_sizes: np.ndarray,
    head_offsets: np.ndarray,
    *,
    prev_context: np.ndarray | None = None,
    eos_token_id: int = EOS_TOKEN_ID,
    ngram_size: int = PLE_NGRAM_SIZE,
    heads_per_ngram: int = PLE_HEADS_PER_NGRAM,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 16 Engram row indices per token with eos_token_id=248044 segment reset.

    Returns:
        row_ids: int64 [T, 16]
        new_context: int64 [ngram_size - 1]
    """
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    T = ids.shape[0]
    ctx_len = ngram_size - 1
    if prev_context is None:
        ctx = np.full((ctx_len,), eos_token_id, dtype=np.int64)
    else:
        ctx = np.asarray(prev_context, dtype=np.int64).reshape(ctx_len)

    history = np.concatenate([ctx, ids], axis=0)
    new_ctx = history[-ctx_len:].copy()

    shifted = [engram_shift_right_ignore_eos(history, s, eos_token_id=eos_token_id) for s in range(ngram_size)]

    blocks = []
    for ngram in range(2, ngram_size + 1):
        start_idx = (ngram - 2) * heads_per_ngram
        end_idx = start_idx + heads_per_ngram
        # Use Python big-int-safe / int64 arithmetic (matches torch.long since m * vocab < 2^63)
        mixed = shifted[0] * int(multipliers[0])
        for pos in range(1, ngram):
            mixed = np.bitwise_xor(mixed, shifted[pos] * int(multipliers[pos]))
        v_sizes = head_vocab_sizes[start_idx:end_idx]
        v_offs = head_offsets[start_idx:end_idx]
        # numpy remainder matches torch.remainder (always in [0, V_h))
        ngram_ids = np.remainder(mixed[:, None], v_sizes[None, :]) + v_offs[None, :]
        blocks.append(ngram_ids)

    all_ids = np.concatenate(blocks, axis=-1)[-T:, :]
    return all_ids.astype(np.int64), new_ctx


@dataclass
class PLEState:
    """State for layers.1 PLE/Engram (token history + K=4 d=3 short_conv_state_len=9)."""

    prev_context: np.ndarray  # [2] int64 initialized to eos_token_id=248044
    conv_state: np.ndarray  # [hc_hidden, 9] FP32

    @classmethod
    def zeros(
        cls,
        hc_hidden: int = HC_COUNT * HIDDEN_DIM,
        eos_token_id: int = EOS_TOKEN_ID,
        context_len: int = PLE_NGRAM_SIZE - 1,
        short_conv_state_len: int = PLE_SHORT_CONV_STATE_LEN,
    ) -> "PLEState":
        return cls(
            prev_context=np.full((context_len,), eos_token_id, dtype=np.int64),
            conv_state=np.zeros((hc_hidden, short_conv_state_len), dtype=np.float32),
        )

    def snapshot(self) -> "PLEState":
        return PLEState(prev_context=self.prev_context.copy(), conv_state=self.conv_state.copy())

    def restore(self, snap: "PLEState") -> None:
        np.copyto(self.prev_context, snap.prev_context)
        np.copyto(self.conv_state, snap.conv_state)


def ple_step(
    X_1: np.ndarray,
    token_id: int,
    ngram_rows_f32: np.ndarray,
    weights: dict[str, np.ndarray],
    state: PLEState,
    *,
    hc_count: int = HC_COUNT,
    hidden_size: int = HIDDEN_DIM,
    conv_kernel: int = PLE_CONV_KERNEL,
    conv_dilation: int = PLE_CONV_DILATION,
    eps: float = 1e-6,
) -> np.ndarray:
    """Single-token layers.1 PLE/Engram forward (returns ple_out to add to X_1 at L1 ENTRY)."""
    E = np.asarray(ngram_rows_f32, dtype=np.float32).reshape(-1)  # [2048]
    x = np.asarray(X_1, dtype=np.float32)  # [4 * D]

    key = E @ np.asarray(weights["key_proj"], dtype=np.float32).T  # [4 * D]
    value = E @ np.asarray(weights["value_proj"], dtype=np.float32).T  # [D]

    key_normed = rmsnorm_qwen4(key, weights["norm_key"], eps=eps, group_size=hidden_size).reshape(
        hc_count, hidden_size
    )
    query_normed = rmsnorm_qwen4(x, weights["norm_query"], eps=eps, group_size=hidden_size).reshape(
        hc_count, hidden_size
    )

    gate = np.sum(key_normed * query_normed, axis=-1, keepdims=True) / np.float32(math.sqrt(hidden_size))
    # Signed-sqrt compression: sqrt(max(|g|, 1e-6)) * sign(g)
    gate = np.sqrt(np.maximum(np.abs(gate), np.float32(1e-6))) * np.sign(gate)
    gated_val = (sigmoid(gate) * value[None, :]).reshape(-1)  # [4 * D]
    gated_val_normed = rmsnorm_qwen4(gated_val, weights["norm_conv"], eps=eps, group_size=hidden_size)

    # Dilated causal depthwise conv1d (K=4, dilation=3, state_len=9) + SiLU
    conv_w = np.asarray(weights["conv1d"], dtype=np.float32)
    if conv_w.ndim == 3:
        conv_w = conv_w[:, 0, :]  # [4*D, K]
    state_len = (conv_kernel - 1) * conv_dilation
    window = np.concatenate([state.conv_state, gated_val_normed[:, None]], axis=-1)  # [4*D, state_len + 1]
    np.copyto(state.conv_state, window[:, -state_len:])
    # Taps at indices [0, 3, 6, 9] for K=4, dilation=3
    taps = window[:, 0 : state_len + 1 : conv_dilation]  # [4*D, K]
    conv_out = silu(np.sum(taps * conv_w, axis=-1))

    # Update prev_context token history
    state.prev_context = np.concatenate([state.prev_context[1:], np.array([token_id], dtype=np.int64)])
    return (gated_val + conv_out).astype(np.float32)


# ---------------------------------------------------------------------------
# MoE Block & MTP Layer 0 (modeling_qwen4_moe.py:651-748, Patch 3)
# ---------------------------------------------------------------------------

def moe_forward(
    x: np.ndarray,
    router_weight: np.ndarray,
    experts_gate_proj: np.ndarray,
    experts_up_proj: np.ndarray,
    experts_down_proj: np.ndarray,
    shared_gate_proj: np.ndarray,
    shared_up_proj: np.ndarray,
    shared_down_proj: np.ndarray,
    shared_expert_gate: np.ndarray,
    *,
    top_k: int = TOP_K,
    norm_topk_prob: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Single-token MoE forward (256 routed + 1 shared expert).

    Returns (out, router_logits, topk_ids, topk_weights, router_entropy).
    """
    u = np.asarray(x, dtype=np.float32)
    logits = u @ np.asarray(router_weight, dtype=np.float32).T  # [E]
    logits_shift = logits - np.max(logits)
    probs = np.exp(logits_shift.astype(np.float64))
    probs = probs / np.sum(probs)
    entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-30))))

    ids = np.arange(logits.shape[0], dtype=np.int32)
    order = np.lexsort((ids, -probs))
    topk_ids = order[:top_k].astype(np.int32)
    topk_w = probs[topk_ids].astype(np.float32)
    if norm_topk_prob:
        topk_w = topk_w / np.sum(topk_w)

    routed_out = np.zeros_like(u, dtype=np.float32)
    for k_idx in range(top_k):
        eid = int(topk_ids[k_idx])
        g = u @ np.asarray(experts_gate_proj[eid], dtype=np.float32).T
        up = u @ np.asarray(experts_up_proj[eid], dtype=np.float32).T
        h = silu(g) * up
        e_out = h @ np.asarray(experts_down_proj[eid], dtype=np.float32).T
        routed_out += topk_w[k_idx] * e_out

    sh_g = u @ np.asarray(shared_gate_proj, dtype=np.float32).T
    sh_up = u @ np.asarray(shared_up_proj, dtype=np.float32).T
    sh_out = (silu(sh_g) * sh_up) @ np.asarray(shared_down_proj, dtype=np.float32).T
    sh_gate = sigmoid(u @ np.asarray(shared_expert_gate, dtype=np.float32).T)
    total = (routed_out + sh_gate * sh_out).astype(np.float32)
    return total, logits.astype(np.float32), topk_ids, topk_w, entropy


def mtp_layer0_step(
    tok_embed: np.ndarray,
    h_prev: np.ndarray,
    pos: int,
    mtp_weights: dict[str, Any],
    mtp_qsa_state: QSAState,
    *,
    hc_count: int = HC_COUNT,
    eps: float = 1e-6,
    **qsa_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1-Layer QSA MTP step (mtp.layer_types == ['full_attention'], Patch 3).

    Returns (h_mtp_final, router_logits, topk_ids).
    """
    e_norm = rmsnorm_qwen4(tok_embed, mtp_weights["pre_fc_norm_embedding"], eps=eps)
    h_norm = rmsnorm_qwen4(h_prev, mtp_weights["pre_fc_norm_hidden"], eps=eps)
    u_mtp = (
        e_norm @ np.asarray(mtp_weights["fc_embedding"], dtype=np.float32).T
        + h_norm @ np.asarray(mtp_weights["fc_hidden"], dtype=np.float32).T
    ).astype(np.float32)

    X = hc_expand_input(u_mtp, hc_count=hc_count)

    # Attn HC + QSA (layer 10)
    ahc = mtp_weights["attn_hyper_connection"]
    mixed_a, X_res, inj_a = hc_gated_residual(
        X, ahc["hc_norm"], ahc["input_mix_weight_down"], ahc["input_mix_weight_up"], ahc["block_inject_weight"],
        hc_count=hc_count, eps=eps,
    )
    qsa_out, _, _ = qsa_step(mixed_a, pos, mtp_weights["self_attn"], mtp_qsa_state, eps=eps, **qsa_kwargs)
    X = hc_inject(X_res, qsa_out, inj_a, hc_count=hc_count)

    # MLP HC + 256 routed experts + shared expert
    mhc = mtp_weights["mlp_hyper_connection"]
    mixed_m, X_res, inj_m = hc_gated_residual(
        X, mhc["hc_norm"], mhc["input_mix_weight_down"], mhc["input_mix_weight_up"], mhc["block_inject_weight"],
        hc_count=hc_count, eps=eps,
    )
    mlp = mtp_weights["mlp"]
    moe_out, r_logits, topk_ids, _, _ = moe_forward(
        mixed_m,
        mlp["gate"],
        mlp["experts_gate"],
        mlp["experts_up"],
        mlp["experts_down"],
        mlp["shared_gate"],
        mlp["shared_up"],
        mlp["shared_down"],
        mlp["shared_expert_gate"],
    )
    X = hc_inject(X_res, moe_out, inj_m, hc_count=hc_count)

    # Final MTP hyper_connection_mixer (use_combine=False, NO extra final RMSNorm)
    fhc = mtp_weights["hyper_connection_mixer"]
    h_final = hc_gated_residual(
        X, fhc["hc_norm"], fhc["input_mix_weight_down"], fhc["input_mix_weight_up"], None,
        hc_count=hc_count, eps=eps,
    )
    return h_final, r_logits, topk_ids


# ---------------------------------------------------------------------------
# Philox-4x32-10 Deterministic PRNG (MTP stochastic acceptance parity §1.1 #8)
# ---------------------------------------------------------------------------

def philox4x32_10(counter: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, int, int, int]:
    """Exact Philox-4x32-10 PRNG (Salmon et al. 2011) for deterministic MTP sampling."""
    M0 = 0xD2511F53
    M1 = 0xCD9E8D57
    W0 = 0x9E3779B9
    W1 = 0xBB67AE85
    c0, c1, c2, c3 = (x & 0xFFFFFFFF for x in counter)
    k0, k1 = key[0] & 0xFFFFFFFF, key[1] & 0xFFFFFFFF

    for _ in range(10):
        p0 = M0 * c0
        p1 = M1 * c2
        hi0, lo0 = (p0 >> 32) & 0xFFFFFFFF, p0 & 0xFFFFFFFF
        hi1, lo1 = (p1 >> 32) & 0xFFFFFFFF, p1 & 0xFFFFFFFF
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0 + W0) & 0xFFFFFFFF
        k1 = (k1 + W1) & 0xFFFFFFFF
    return (c0, c1, c2, c3)


def philox_uniform_f32(pos: int, seed_u64: int) -> float:
    """Map (pos, seed_u64) deterministically to [0, 1) FP32 via Philox-4x32-10."""
    c = (pos & 0xFFFFFFFF, (pos >> 32) & 0xFFFFFFFF, 0, 0)
    k = (seed_u64 & 0xFFFFFFFF, (seed_u64 >> 32) & 0xFFFFFFFF)
    r0, _, _, _ = philox4x32_10(c, k)
    return float((r0 >> 8) * (2.0 ** -24))
