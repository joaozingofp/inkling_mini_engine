"""Binary .q4rtr v1 Router Trace Extractor & Validator.

Bit-for-bit aligned with include/qwen4/oracle_abi.h:
- Q4rtrHeader:      128 B, magic="Q4RT0001", version=1, header_crc32c @ +0x60 over [0x00..0x60)
- Q4rtrLayerRecord:  32 B, N * num_layers records starting at records_offset=128
- Q4rtrTokenMeta:    80 B, N records starting at token_meta_offset=align64(128 + N * num_layers * 32)
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tools.oracle import q4_ref_math as ref

Q4RTR_MAGIC = b"Q4RT0001"
Q4RTR_VERSION = 1
Q4RTR_HEADER_BYTES = 128
Q4RTR_RECORD_BYTES = 32
Q4RTR_TOKEN_META_BYTES = 80

Q4RTR_HEADER_STRUCT = struct.Struct("<8sII32sIIIIIIQQQI28s")
Q4RTR_RECORD_STRUCT = struct.Struct("<8B8HBBHf")
Q4RTR_TOKEN_META_STRUCT = struct.Struct("<IIHBBI16I")

assert Q4RTR_HEADER_STRUCT.size == Q4RTR_HEADER_BYTES
assert Q4RTR_RECORD_STRUCT.size == Q4RTR_RECORD_BYTES
assert Q4RTR_TOKEN_META_STRUCT.size == Q4RTR_TOKEN_META_BYTES


def _align64(v: int) -> int:
    return (v + 63) & ~63


@dataclass
class LayerRouteRecord:
    expert_ids: list[int]  # len 8, values 0..255
    weights: list[float]  # len 8, normalized FP16
    layer_id: int
    layer_type: int  # 0=GDN, 1=QSA
    flags: int = 0
    router_entropy: float = 0.0


@dataclass
class TokenTraceMeta:
    token_id: int
    seq_pos: int
    domain_id: int
    phase: int  # 0=prefill, 1=decode
    mtp_accepted_len: int
    engram_rows: list[int]  # len 16


def write_q4rtr(
    path: str | Path,
    layer_records: list[LayerRouteRecord],
    token_metas: list[TokenTraceMeta],
    *,
    num_layers: int = ref.NUM_LAYERS,
    top_k: int = ref.TOP_K,
    experts_per_layer: int = ref.EXPERTS_PER_LAYER,
    flags: int = 0,
    model_sha256: bytes = b"\x00" * 32,
    engram_num_rows: int = ref.ENGRAM_NUM_ROWS,
) -> Path:
    """Write a .q4rtr v1 binary trace matching include/qwen4/oracle_abi.h bit-for-bit."""
    num_tokens = len(token_metas)
    if len(layer_records) != num_tokens * num_layers:
        raise ValueError(
            f"Expected {num_tokens * num_layers} layer records, got {len(layer_records)}"
        )
    if len(model_sha256) != 32:
        raise ValueError("model_sha256 must be 32 bytes")

    records_offset = Q4RTR_HEADER_BYTES
    token_meta_offset = _align64(records_offset + len(layer_records) * Q4RTR_RECORD_BYTES)

    hdr_prefix = struct.pack(
        "<8sII32sIIIIIIQQQ",
        Q4RTR_MAGIC,
        Q4RTR_VERSION,
        flags & 0xFFFFFFFF,
        model_sha256,
        num_tokens,
        num_layers,
        top_k,
        experts_per_layer,
        Q4RTR_RECORD_BYTES,
        Q4RTR_TOKEN_META_BYTES,
        records_offset,
        token_meta_offset,
        engram_num_rows,
    )
    assert len(hdr_prefix) == 0x60
    hdr_crc = ref.crc32c(hdr_prefix)
    header_bytes = hdr_prefix + struct.pack("<I28s", hdr_crc, b"\x00" * 28)
    assert len(header_bytes) == Q4RTR_HEADER_BYTES

    rec_buf = bytearray()
    for r in layer_records:
        if len(r.expert_ids) != 8 or len(r.weights) != 8:
            raise ValueError("Each LayerRouteRecord requires exactly 8 expert_ids and 8 weights")
        w_f16_u16 = np.asarray(r.weights, dtype=np.float16).view(np.uint16).tolist()
        rec_buf += Q4RTR_RECORD_STRUCT.pack(
            *(int(e) & 0xFF for e in r.expert_ids),
            *(int(w) & 0xFFFF for w in w_f16_u16),
            r.layer_id & 0xFF,
            r.layer_type & 0xFF,
            r.flags & 0xFFFF,
            float(r.router_entropy),
        )

    meta_buf = bytearray()
    for m in token_metas:
        if len(m.engram_rows) != 16:
            raise ValueError("Each TokenTraceMeta requires exactly 16 engram_rows")
        meta_buf += Q4RTR_TOKEN_META_STRUCT.pack(
            m.token_id & 0xFFFFFFFF,
            m.seq_pos & 0xFFFFFFFF,
            m.domain_id & 0xFFFF,
            m.phase & 0xFF,
            m.mtp_accepted_len & 0xFF,
            0,
            *(int(r) & 0xFFFFFFFF for r in m.engram_rows),
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header_bytes)
        f.write(rec_buf)
        pad = token_meta_offset - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)
        f.write(meta_buf)
    return out_path


def read_and_validate_q4rtr(path: str | Path) -> tuple[dict[str, Any], list[LayerRouteRecord], list[TokenTraceMeta]]:
    """Read and strictly validate a .q4rtr v1 file."""
    data = Path(path).read_bytes()
    if len(data) < Q4RTR_HEADER_BYTES:
        raise ValueError(f".q4rtr truncated: {len(data)} < {Q4RTR_HEADER_BYTES}")

    f = Q4RTR_HEADER_STRUCT.unpack_from(data, 0)
    if f[0] != Q4RTR_MAGIC:
        raise ValueError(f"Bad .q4rtr magic: {f[0]!r}")
    if f[1] != Q4RTR_VERSION:
        raise ValueError(f"Unsupported .q4rtr version: {f[1]}")
    calc_crc = ref.crc32c(data[:0x60])
    if calc_crc != f[13]:
        raise ValueError(f".q4rtr header CRC32C mismatch: stored=0x{f[13]:08x} calc=0x{calc_crc:08x}")

    header = {
        "magic": f[0].decode("ascii"),
        "version": f[1],
        "flags": f[2],
        "model_sha256": f[3],
        "num_tokens": f[4],
        "num_layers": f[5],
        "top_k": f[6],
        "experts_per_layer": f[7],
        "record_bytes": f[8],
        "token_meta_bytes": f[9],
        "records_offset": f[10],
        "token_meta_offset": f[11],
        "engram_num_rows": f[12],
        "header_crc32c": f[13],
    }
    if header["record_bytes"] != Q4RTR_RECORD_BYTES or header["token_meta_bytes"] != Q4RTR_TOKEN_META_BYTES:
        raise ValueError("Unexpected record_bytes or token_meta_bytes in .q4rtr header")

    total_recs = header["num_tokens"] * header["num_layers"]
    records: list[LayerRouteRecord] = []
    for i in range(total_recs):
        off = header["records_offset"] + i * Q4RTR_RECORD_BYTES
        rf = Q4RTR_RECORD_STRUCT.unpack_from(data, off)
        eids = list(rf[0:8])
        w_f16 = np.asarray(rf[8:16], dtype=np.uint16).view(np.float16).astype(np.float32).tolist()
        records.append(
            LayerRouteRecord(
                expert_ids=eids,
                weights=w_f16,
                layer_id=rf[16],
                layer_type=rf[17],
                flags=rf[18],
                router_entropy=rf[19],
            )
        )

    metas: list[TokenTraceMeta] = []
    for t in range(header["num_tokens"]):
        off = header["token_meta_offset"] + t * Q4RTR_TOKEN_META_BYTES
        mf = Q4RTR_TOKEN_META_STRUCT.unpack_from(data, off)
        metas.append(
            TokenTraceMeta(
                token_id=mf[0],
                seq_pos=mf[1],
                domain_id=mf[2],
                phase=mf[3],
                mtp_accepted_len=mf[4],
                engram_rows=list(mf[6:22]),
            )
        )
    return header, records, metas


def generate_synthetic_router_trace(
    out_path: str | Path,
    *,
    num_tokens: int = 16,
    num_layers: int = ref.NUM_LAYERS,
    seed: int = 20261206,
) -> Path:
    """Generate a deterministic synthetic .q4rtr v1 trace with Zipfian routing & real Engram hashes."""
    rng = np.random.default_rng(seed)
    token_ids = rng.integers(10, 50_000, size=(num_tokens,), dtype=np.int64)
    if num_tokens >= 5:
        token_ids[4] = ref.EOS_TOKEN_ID  # exercise EOS segment reset

    mult = ref.build_ple_layer_multipliers()
    v_sizes, v_offs, _ = ref.build_ple_head_layout()
    engram_rows, _ = ref.engram_hash_sequence(token_ids, mult, v_sizes, v_offs)

    records: list[LayerRouteRecord] = []
    metas: list[TokenTraceMeta] = []

    for t in range(num_tokens):
        metas.append(
            TokenTraceMeta(
                token_id=int(token_ids[t]),
                seq_pos=t,
                domain_id=t % 4,
                phase=0 if t < 4 else 1,
                mtp_accepted_len=1 if t < 4 else (1 + (t % 3)),
                engram_rows=[int(x) for x in engram_rows[t]],
            )
        )
        for L in range(num_layers):
            is_qsa = int((ref.LAYER_TYPES_MASK >> L) & 1)
            logits = rng.normal(0.0, 1.5, size=(ref.EXPERTS_PER_LAYER,))
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-30))))
            order = np.lexsort((np.arange(ref.EXPERTS_PER_LAYER), -probs))
            top8 = order[:8].tolist()
            w8 = probs[top8]
            w8 = (w8 / np.sum(w8)).tolist()
            records.append(
                LayerRouteRecord(
                    expert_ids=top8,
                    weights=w8,
                    layer_id=L,
                    layer_type=is_qsa,
                    flags=0,
                    router_entropy=entropy,
                )
            )

    sha = hashlib.sha256(f"qwen4-trace-{num_layers}L-{seed}".encode("utf-8")).digest()
    return write_q4rtr(out_path, records, metas, num_layers=num_layers, model_sha256=sha)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract or validate .q4rtr v1 router traces")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--layers", type=int, default=ref.NUM_LAYERS)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args(argv)

    p = generate_synthetic_router_trace(args.out, num_tokens=args.tokens, num_layers=args.layers)
    hdr, recs, metas = read_and_validate_q4rtr(p)
    print(f"wrote {p} tokens={hdr['num_tokens']} layers={hdr['num_layers']} records={len(recs)} metas={len(metas)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
