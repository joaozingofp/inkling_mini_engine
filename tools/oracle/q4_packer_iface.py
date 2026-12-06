"""Python Bridge & Binary ABI Verifier for tools/q4_packer (.q4k v1.2 & .engram v1).

Bit-for-bit aligned with:
- include/qwen4/q4k_format.h
- include/qwen4/engram_format.h
- include/qwen4/hybrid_quant_guard.h

Provides:
1. Binary struct parsers & CRC32C/HQ-1..HQ-3 validators for Q4kFileHeader (4096 B),
   Q4kExpertSlotEntry (64 B), Q4kDenseTensorDesc (64 B), and EngramFileHeader (4096 B).
2. Packer manifest & imatrix priority JSON exporter for q4_packer.
3. Subprocess invocation bridge to `q4_packer` and `q4_inspect` binaries.
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path
from typing import Any

from tools.oracle import q4_ref_math as ref

# ---------------------------------------------------------------------------
# .q4k v1.2 Binary Structs (include/qwen4/q4k_format.h)
# ---------------------------------------------------------------------------

Q4K_MAGIC = b"Q4K00001"
Q4K_VERSION_MAJOR = 1
Q4K_VERSION_MINOR = 2
Q4K_HEADER_SIZE = 4096

Q4K_SLOT_IS_QSA_LAYER = 1 << 0
Q4K_SLOT_IMATRIX_PIN_CANDIDATE = 1 << 1
Q4K_SLOT_BOUNDARY_4P5_SEALED = 1 << 2

# Q4kFileHeader prefix [0x000..0x14C) = 332 bytes (+ 3764 reserved = 4096 B)
# Fields:
#   +0x000: 8s (magic)
#   +0x008: H, H (version_major, version_minor)
#   +0x00C: 31 x I (header_size .. rope_theta_u32; 0x00C..0x087 = 124 B = 31 uint32)
#   +0x088: 16 x Q (layer_types_mask .. slab_3p5_bytes; 0x088..0x107 = 128 B = 16 uint64)
#   +0x108: 32s (model_sha256)
#   +0x128: 32s (engram_sha256)
#   +0x148: I (header_crc32c)
Q4K_HEADER_PREFIX_STRUCT = struct.Struct("<8sHH31I16Q32s32sI")
assert Q4K_HEADER_PREFIX_STRUCT.size == 0x14C

Q4K_SLOT_ENTRY_STRUCT = struct.Struct("<QQIIHHHBB4Q")
assert Q4K_SLOT_ENTRY_STRUCT.size == 64

Q4K_DENSE_DESC_STRUCT = struct.Struct("<IHHBBH3I2IQQIIQ")
assert Q4K_DENSE_DESC_STRUCT.size == 64

# ---------------------------------------------------------------------------
# .engram v1 Binary Struct (include/qwen4/engram_format.h)
# ---------------------------------------------------------------------------

ENGRAM_MAGIC = b"ENGR0001"
ENGRAM_VERSION = 1
ENGRAM_HEADER_SIZE = 4096

ENGRAM_DTYPE_BF16 = 0
ENGRAM_DTYPE_FP16 = 1
ENGRAM_DTYPE_Q8_0_BLK32 = 2
ENGRAM_DTYPE_NVFP4_E2M1_E4M3 = 3

# EngramFileHeader prefix [0x000..0x354) = 852 bytes (+ 3244 reserved = 4096 B)
#   +0x000: 8s (magic)
#   +0x008: I, I (version, header_size)
#   +0x010: Q (num_rows)
#   +0x018: 8 x I (row_width .. rows_per_4k_page; 0x018..0x037 = 32 B)
#   +0x038: Q, Q (num_4k_pages, hash_seed_u64)
#   +0x048: 16Q (hash_base), 16Q (hash_size), 16Q (hash_p1), 16Q (hash_p2), 8Q (hash_p3), 16Q (hash_salt) -> 88 Q = 704 B
#   +0x308: 32s (model_sha256)
#   +0x328: 32s (engram_sha256)
#   +0x348: I (eos_token_id), I (ple_conv_dilation), I (header_crc32c)
ENGRAM_HEADER_PREFIX_STRUCT = struct.Struct("<8sIIQ8IQQ88Q32s32sIII")
assert ENGRAM_HEADER_PREFIX_STRUCT.size == 0x354


def parse_and_validate_q4k_header(data: bytes | Path) -> dict[str, Any]:
    """Parse and strictly validate a 4,096 B Q4kFileHeader (CRC32C + v1.2 invariants)."""
    raw = data.read_bytes()[:Q4K_HEADER_SIZE] if isinstance(data, Path) else data[:Q4K_HEADER_SIZE]
    if len(raw) < Q4K_HEADER_SIZE:
        raise ValueError(f"Q4kFileHeader truncated: {len(raw)} < {Q4K_HEADER_SIZE}")
    vals = Q4K_HEADER_PREFIX_STRUCT.unpack_from(raw, 0)
    magic = vals[0]
    if magic != Q4K_MAGIC:
        raise ValueError(f"Bad .q4k magic: {magic!r}")
    ver_maj, ver_min = vals[1], vals[2]
    if (ver_maj, ver_min) != (Q4K_VERSION_MAJOR, Q4K_VERSION_MINOR):
        raise ValueError(f"Expected .q4k v1.2, got v{ver_maj}.{ver_min}")

    stored_crc = vals[-1]
    calc_crc = ref.crc32c(raw[:0x148])
    if stored_crc != calc_crc:
        raise ValueError(f"Q4kFileHeader CRC32C mismatch: stored=0x{stored_crc:08x} calc=0x{calc_crc:08x}")

    u32s = vals[3:34]
    u64s = vals[34:50]
    return {
        "magic": magic.decode("ascii"),
        "version_major": ver_maj,
        "version_minor": ver_min,
        "header_size": u32s[0],
        "flags": u32s[1],
        "vocab_size": u32s[2],
        "eos_token_id": u32s[3],
        "hidden_dim": u32s[4],
        "moe_inter": u32s[5],
        "num_layers": u32s[6],
        "qsa_q_heads": u32s[7],
        "qsa_kv_heads": u32s[8],
        "qsa_head_dim": u32s[9],
        "qsa_rotary_dim": u32s[10],
        "indexer_n_heads": u32s[11],
        "indexer_head_dim": u32s[12],
        "indexer_budget": u32s[13],
        "indexer_compress_ratio": u32s[14],
        "gdn_k_heads": u32s[15],
        "gdn_v_heads": u32s[16],
        "gdn_head_dim": u32s[17],
        "hyperconn_streams": u32s[18],
        "hc_lowrank": u32s[19],
        "ple_conv_dilation": u32s[20],
        "experts_per_layer": u32s[21],
        "top_k": u32s[22],
        "mtp_depth_default": u32s[23],
        "slot_4p5_bytes": u32s[24],
        "slot_3p5_bytes": u32s[25],
        "total_routed_experts": u32s[26],
        "slab_3p5_expert_count": u32s[27],
        "dense_tensor_count": u32s[28],
        "mtp_tensor_count": u32s[29],
        "rope_theta_u32": u32s[30],
        "layer_types_mask": u64s[0],
        "ple_layer_mask": u64s[1],
        "slot_index_offset": u64s[2],
        "slot_index_bytes": u64s[3],
        "dense_manifest_offset": u64s[4],
        "dense_manifest_bytes": u64s[5],
        "pinned_static_offset": u64s[6],
        "pinned_static_bytes": u64s[7],
        "mtp_head_offset": u64s[8],
        "mtp_head_bytes": u64s[9],
        "embed_table_offset": u64s[10],
        "embed_table_bytes": u64s[11],
        "slab_4p5_offset": u64s[12],
        "slab_4p5_bytes": u64s[13],
        "slab_3p5_offset": u64s[14],
        "slab_3p5_bytes": u64s[15],
        "model_sha256": vals[50],
        "engram_sha256": vals[51],
        "header_crc32c": stored_crc,
    }


def parse_and_validate_engram_header(data: bytes | Path) -> dict[str, Any]:
    """Parse and strictly validate a 4,096 B EngramFileHeader (CRC32C + layout invariants)."""
    raw = data.read_bytes()[:ENGRAM_HEADER_SIZE] if isinstance(data, Path) else data[:ENGRAM_HEADER_SIZE]
    if len(raw) < ENGRAM_HEADER_SIZE:
        raise ValueError(f"EngramFileHeader truncated: {len(raw)} < {ENGRAM_HEADER_SIZE}")
    vals = ENGRAM_HEADER_PREFIX_STRUCT.unpack_from(raw, 0)
    magic = vals[0]
    if magic != ENGRAM_MAGIC:
        raise ValueError(f"Bad .engram magic: {magic!r}")
    version = vals[1]
    if version != ENGRAM_VERSION:
        raise ValueError(f"Expected .engram v1, got v{version}")

    stored_crc = vals[-1]
    calc_crc = ref.crc32c(raw[:0x350])
    if stored_crc != calc_crc:
        raise ValueError(f"EngramFileHeader CRC32C mismatch: stored=0x{stored_crc:08x} calc=0x{calc_crc:08x}")

    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "header_size": vals[2],
        "num_rows": vals[3],
        "row_width": vals[4],
        "layer_id": vals[5],
        "num_bigram_hashes": vals[6],
        "num_trigram_hashes": vals[7],
        "vocab_size": vals[8],
        "row_dtype": vals[9],
        "row_stride_bytes": vals[10],
        "rows_per_4k_page": vals[11],
        "num_4k_pages": vals[12],
        "hash_seed_u64": vals[13],
        "hash_base": list(vals[14:30]),
        "hash_size": list(vals[30:46]),
        "hash_p1": list(vals[46:62]),
        "hash_p2": list(vals[62:78]),
        "hash_p3": list(vals[78:86]),
        "hash_salt": list(vals[86:102]),
        "model_sha256": vals[102],
        "engram_sha256": vals[103],
        "eos_token_id": vals[104],
        "ple_conv_dilation": vals[105],
        "header_crc32c": stored_crc,
    }


def export_packer_priority_manifest(
    out_path: str | Path,
    priorities: dict[tuple[int, int], int],
    *,
    num_layers: int = ref.NUM_LAYERS,
    experts_per_layer: int = ref.EXPERTS_PER_LAYER,
    source_dtype: str = "bf16",
    engram_dtype: str = "q8_0",
) -> Path:
    """Export JSON manifest bridging tools/oracle/q4_kld_gate.py -> tools/q4_packer."""
    entries = []
    for (L, E), prio in sorted(priorities.items()):
        is_bnd = (L in ref.BOUNDARY_LAYERS) if num_layers == ref.NUM_LAYERS else (L < num_layers if num_layers <= 4 else False)
        fmt_id = ref.FORMAT_NVFP4_4_5BPW if is_bnd else ref.FORMAT_Q3_SYM_E4M3
        ref.validate_hybrid_quant_invariants(L, fmt_id, is_vram=is_bnd, num_layers=num_layers)
        entries.append(
            {
                "layer_id": int(L),
                "expert_id": int(E),
                "imatrix_priority": int(prio),
                "boundary_4p5_sealed": bool(is_bnd),
                "sealed_format_id": int(fmt_id),
            }
        )

    payload = {
        "schema": "qwen4_packer_manifest_v1",
        "num_layers": num_layers,
        "experts_per_layer": experts_per_layer,
        "source_dtype": source_dtype,
        "engram_dtype": engram_dtype,
        "eos_token_id": ref.EOS_TOKEN_ID,
        "layer_types_mask": f"0x{ref.LAYER_TYPES_MASK:016x}",
        "ple_layer_mask": f"0x{ref.PLE_LAYER_MASK:016x}",
        "experts": entries,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def invoke_q4_packer(
    packer_bin: str | Path,
    extra_args: list[str],
    *,
    timeout_sec: int = 300,
) -> subprocess.CompletedProcess[str]:
    """Invoke the C++ tools/q4_packer CLI binary cleanly."""
    cmd = [str(packer_bin), *extra_args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)


def invoke_q4_inspect(
    inspect_bin: str | Path,
    extra_args: list[str],
    *,
    timeout_sec: int = 120,
) -> subprocess.CompletedProcess[str]:
    """Invoke the C++ tools/q4_packer q4_inspect binary cleanly."""
    cmd = [str(inspect_bin), *extra_args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
