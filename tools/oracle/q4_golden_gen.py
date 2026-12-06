"""Binary .q4fx v1 Golden Fixture Generator & Validator.

Bit-for-bit aligned with include/qwen4/oracle_abi.h:
- Q4fxHeader:      128 B, magic="Q4FX0001", version=1, header_crc32c @ +0x78 over [0x00..0x78)
- Q4fxTensorEntry: 128 B, 64 B-aligned payloads, payload_crc32c @ +0x70
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tools.oracle import hf_qwen4_loader as loader
from tools.oracle import q4_ref_math as ref

Q4FX_MAGIC = b"Q4FX0001"
Q4FX_VERSION = 1
Q4FX_HEADER_BYTES = 128
Q4FX_ENTRY_BYTES = 128

# Q4fxDtype enum (include/qwen4/oracle_abi.h)
DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_BF16 = 2
DTYPE_INT32 = 3
DTYPE_UINT32 = 4
DTYPE_UINT8 = 5
DTYPE_INT8 = 6
DTYPE_FP64 = 7

# Q4fxFlags bitmask (include/qwen4/oracle_abi.h)
Q4FX_FLAG_SYNTHETIC = 1 << 0
Q4FX_FLAG_HYBRID_Q3 = 1 << 1
Q4FX_FLAG_HAS_MTP = 1 << 2
Q4FX_FLAG_HAS_ENGRAM = 1 << 3

Q4FX_GLOBAL_LAYER_ID = 0xFFFFFFFF

Q4FX_HEADER_STRUCT = struct.Struct("<8sII32s32sQQIIIIIIII")
Q4FX_ENTRY_STRUCT = struct.Struct("<64sQQII4IIII3I")
assert Q4FX_HEADER_STRUCT.size == Q4FX_HEADER_BYTES
assert Q4FX_ENTRY_STRUCT.size == Q4FX_ENTRY_BYTES

_NUMPY_TO_Q4FX_DTYPE: dict[np.dtype, int] = {
    np.dtype(np.float32): DTYPE_FP32,
    np.dtype(np.float16): DTYPE_FP16,
    np.dtype(np.int32): DTYPE_INT32,
    np.dtype(np.uint32): DTYPE_UINT32,
    np.dtype(np.uint8): DTYPE_UINT8,
    np.dtype(np.int8): DTYPE_INT8,
    np.dtype(np.float64): DTYPE_FP64,
}

_Q4FX_TO_NUMPY_DTYPE: dict[int, np.dtype] = {v: k for k, v in _NUMPY_TO_Q4FX_DTYPE.items()}


def _align64(v: int) -> int:
    return (v + 63) & ~63


@dataclass
class Q4fxTensorSpec:
    name: str
    array: np.ndarray
    layer_id: int = Q4FX_GLOBAL_LAYER_ID
    step_idx: int = 0
    dtype_override: int | None = None


def write_q4fx(
    path: str | Path,
    tensors: list[Q4fxTensorSpec],
    *,
    flags: int = Q4FX_FLAG_SYNTHETIC | Q4FX_FLAG_HYBRID_Q3 | Q4FX_FLAG_HAS_MTP | Q4FX_FLAG_HAS_ENGRAM,
    model_sha256: bytes = b"\x00" * 32,
    engram_sha256: bytes = b"\x00" * 32,
    rng_seed_u64: int = 0x5157454E34000001,
    seq_len: int = 1,
    decode_steps: int = 1,
    vocab_size: int = ref.VOCAB_SIZE,
    num_layers: int = ref.NUM_LAYERS,
    mtp_depth: int = 2,
) -> Path:
    """Serialize tensors to a .q4fx v1 file matching include/qwen4/oracle_abi.h bit-for-bit."""
    if len(model_sha256) != 32 or len(engram_sha256) != 32:
        raise ValueError("model_sha256 and engram_sha256 must be exactly 32 bytes")

    num_tensors = len(tensors)
    manifest_offset = Q4FX_HEADER_BYTES
    cur_offset = _align64(manifest_offset + num_tensors * Q4FX_ENTRY_BYTES)

    entries_bytes = bytearray()
    payload_chunks: list[tuple[int, bytes]] = []

    for spec in tensors:
        arr = np.ascontiguousarray(spec.array)
        if arr.ndim < 1 or arr.ndim > 4:
            raise ValueError(f"Tensor '{spec.name}' ndim={arr.ndim} outside [1..4]")
        name_b = spec.name.encode("utf-8")
        if len(name_b) >= 64:
            raise ValueError(f"Tensor name too long (>= 64 B): {spec.name}")
        name_padded = name_b + b"\x00" * (64 - len(name_b))

        dtype_id = (
            spec.dtype_override
            if spec.dtype_override is not None
            else _NUMPY_TO_Q4FX_DTYPE[arr.dtype]
        )
        raw = arr.tobytes(order="C")
        data_offset = cur_offset
        data_bytes = len(raw)
        crc = ref.crc32c(raw)
        shape4 = list(arr.shape) + [0] * (4 - arr.ndim)

        entries_bytes += Q4FX_ENTRY_STRUCT.pack(
            name_padded,
            data_offset,
            data_bytes,
            dtype_id,
            arr.ndim,
            shape4[0],
            shape4[1],
            shape4[2],
            shape4[3],
            spec.layer_id & 0xFFFFFFFF,
            spec.step_idx & 0xFFFFFFFF,
            crc,
            0,
            0,
            0,
        )
        payload_chunks.append((data_offset, raw))
        cur_offset = _align64(data_offset + data_bytes)

    # Pack header without CRC first (bytes [0x00..0x78))
    hdr_prefix = struct.pack(
        "<8sII32s32sQQIIIIII",
        Q4FX_MAGIC,
        Q4FX_VERSION,
        flags & 0xFFFFFFFF,
        model_sha256,
        engram_sha256,
        rng_seed_u64 & 0xFFFFFFFFFFFFFFFF,
        manifest_offset,
        num_tensors,
        seq_len,
        decode_steps,
        vocab_size,
        num_layers,
        mtp_depth,
    )
    assert len(hdr_prefix) == 0x78
    hdr_crc = ref.crc32c(hdr_prefix)
    header_bytes = hdr_prefix + struct.pack("<II", hdr_crc, 0)
    assert len(header_bytes) == Q4FX_HEADER_BYTES

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header_bytes)
        f.write(entries_bytes)
        for offset, raw in payload_chunks:
            pos = f.tell()
            if pos < offset:
                f.write(b"\x00" * (offset - pos))
            f.write(raw)
    return out_path


def read_and_validate_q4fx(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read and strictly validate a .q4fx v1 file (magic, version, offsets, CRCs)."""
    data = Path(path).read_bytes()
    if len(data) < Q4FX_HEADER_BYTES:
        raise ValueError(f".q4fx truncated: {len(data)} < {Q4FX_HEADER_BYTES}")

    fields = Q4FX_HEADER_STRUCT.unpack_from(data, 0)
    magic = fields[0]
    if magic != Q4FX_MAGIC:
        raise ValueError(f"Bad .q4fx magic: {magic!r}")
    version = fields[1]
    if version != Q4FX_VERSION:
        raise ValueError(f"Unsupported .q4fx version: {version}")
    expected_crc = ref.crc32c(data[:0x78])
    stored_crc = fields[13]
    if expected_crc != stored_crc:
        raise ValueError(f"Header CRC32C mismatch: stored=0x{stored_crc:08x} calc=0x{expected_crc:08x}")

    header = {
        "magic": magic.decode("ascii"),
        "version": version,
        "flags": fields[2],
        "model_sha256": fields[3],
        "engram_sha256": fields[4],
        "rng_seed_u64": fields[5],
        "manifest_offset": fields[6],
        "num_tensors": fields[7],
        "seq_len": fields[8],
        "decode_steps": fields[9],
        "vocab_size": fields[10],
        "num_layers": fields[11],
        "mtp_depth": fields[12],
        "header_crc32c": stored_crc,
    }

    tensors: dict[str, np.ndarray] = {}
    manifest_off = header["manifest_offset"]
    for i in range(header["num_tensors"]):
        e_off = manifest_off + i * Q4FX_ENTRY_BYTES
        ef = Q4FX_ENTRY_STRUCT.unpack_from(data, e_off)
        name = ef[0].split(b"\x00", 1)[0].decode("utf-8")
        d_off, d_bytes = ef[1], ef[2]
        dtype_id, ndim = ef[3], ef[4]
        shape = tuple(ef[5 : 5 + ndim])
        payload_crc = ef[11]
        if (d_off % 64) != 0:
            raise ValueError(f"Tensor '{name}' offset {d_off} is not 64 B aligned")
        raw = data[d_off : d_off + d_bytes]
        if len(raw) != d_bytes:
            raise ValueError(f"Tensor '{name}' truncated")
        calc_crc = ref.crc32c(raw)
        if calc_crc != payload_crc:
            raise ValueError(
                f"Tensor '{name}' CRC32C mismatch: stored=0x{payload_crc:08x} calc=0x{calc_crc:08x}"
            )
        if dtype_id == DTYPE_BF16:
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        else:
            arr = np.frombuffer(raw, dtype=_Q4FX_TO_NUMPY_DTYPE[dtype_id]).reshape(shape).copy()
        tensors[name] = arr

    return header, tensors


def generate_synthetic_golden_fixture(
    out_path: str | Path,
    *,
    num_layers: int = 1,
    seed: int = 0x5157454E34000001,
) -> Path:
    """Generate a deterministic 1L or 40L synthetic .q4fx golden fixture for C++/Python parity."""
    model = loader.build_synthetic_model(num_layers=num_layers, seed=seed)
    cfg = model["config"]
    stress = model["stress"]

    tok_ids = np.array([17, 42, ref.EOS_TOKEN_ID, 99], dtype=np.uint32)
    embed0 = model["embed_tokens"][17]
    X = ref.hc_expand_input(embed0, hc_count=cfg.hc_count)

    # Run Layer 0 (GDN + HC + MoE)
    L0 = model["layers"][0]
    ahc0 = L0["attn_hyper_connection"]
    mixed_a0, X_res, inj_a0 = ref.hc_gated_residual(
        X, ahc0["hc_norm"], ahc0["input_mix_weight_down"], ahc0["input_mix_weight_up"],
        ahc0["block_inject_weight"], hc_count=cfg.hc_count,
    )
    gdn_state = ref.GatedDeltaNetState.zeros(
        cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim, cfg.gdn_head_dim
    )
    gdn_out0 = ref.gdn_step(
        mixed_a0, L0["linear_attn"], gdn_state,
        num_k_heads=cfg.gdn_k_heads, num_v_heads=cfg.gdn_v_heads,
        head_k_dim=cfg.gdn_head_dim, head_v_dim=cfg.gdn_head_dim,
    )
    X_after_gdn0 = ref.hc_inject(X_res, gdn_out0, inj_a0, hc_count=cfg.hc_count)

    # Final HC mixer (NO extra RMSNorm) + logits
    fhc = model["hyper_connection_mixer"]
    h_final = ref.hc_gated_residual(
        X_after_gdn0, fhc["hc_norm"], fhc["input_mix_weight_down"], fhc["input_mix_weight_up"],
        None, hc_count=cfg.hc_count,
    )
    logits = (h_final @ model["lm_head"].T).astype(np.float32)

    # Engram hash rows with eos_token_id=248044 segment reset
    mult = ref.build_ple_layer_multipliers()
    v_sizes, v_offs, _ = ref.build_ple_head_layout()
    engram_rows, _ = ref.engram_hash_sequence(stress["tok_seq_with_eos"], mult, v_sizes, v_offs)

    # Q3_SYM_E4M3 reference dequant on sparse stress matrix
    ql, qh, s3, ts3 = ref.quantize_q3_sym_e4m3_block16(stress["w_sparse_down_proj"])
    w_q3_dequant = ref.dequantize_q3_sym_e4m3_block16(ql, qh, s3, ts3)

    tensors = [
        Q4fxTensorSpec("input_token_ids", tok_ids, layer_id=Q4FX_GLOBAL_LAYER_ID, step_idx=0),
        Q4fxTensorSpec("L0.x_init", X.astype(np.float32), layer_id=0, step_idx=0),
        Q4fxTensorSpec("L0.gdn_out", gdn_out0.astype(np.float32), layer_id=0, step_idx=0),
        Q4fxTensorSpec("L0.gdn_state_S", gdn_state.S.astype(np.float32), layer_id=0, step_idx=0),
        Q4fxTensorSpec("final.h_mixed", h_final.astype(np.float32), layer_id=Q4FX_GLOBAL_LAYER_ID, step_idx=0),
        Q4fxTensorSpec("final.logits", logits, layer_id=Q4FX_GLOBAL_LAYER_ID, step_idx=0),
        Q4fxTensorSpec("engram.hash_rows", engram_rows.astype(np.uint32), layer_id=1, step_idx=0),
        Q4fxTensorSpec("stress.q3_dequant", w_q3_dequant.astype(np.float32), layer_id=2, step_idx=0),
    ]

    model_sha = hashlib.sha256(f"qwen4-synthetic-{num_layers}L-{seed}".encode("utf-8")).digest()
    engram_sha = hashlib.sha256(f"qwen4-engram-{seed}".encode("utf-8")).digest()
    return write_q4fx(
        out_path,
        tensors,
        model_sha256=model_sha,
        engram_sha256=engram_sha,
        rng_seed_u64=seed,
        seq_len=len(tok_ids),
        decode_steps=1,
        vocab_size=ref.VOCAB_SIZE,
        num_layers=num_layers,
        mtp_depth=2,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or validate .q4fx v1 golden fixtures")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--layers", type=int, default=1, choices=(1, 40))
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0x5157454E34000001)
    args = parser.parse_args(argv)

    p = generate_synthetic_golden_fixture(args.out, num_layers=args.layers, seed=args.seed)
    hdr, tensors = read_and_validate_q4fx(p)
    print(f"wrote {p} layers={hdr['num_layers']} tensors={len(tensors)} crc=0x{hdr['header_crc32c']:08x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
