#!/usr/bin/env python3
"""Stream the BF16 and packed Q8 output layers on CPU. Optional same-hidden-state comparison."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

V, H = 248320, 2048


def planes(q4, shard):
    header = q4.read(4096)
    manifest, _, base = struct.unpack_from("<QQQ", header, 0xA8)
    q4.seek(manifest)
    offsets = {}
    for _ in range(struct.unpack_from("<I", header, 0x7C)[0]):
        desc = q4.read(64)
        layer, sub, _, tier = struct.unpack_from("<HHBB", desc, 4)
        if layer == 65535 and sub in (0, 1) and tier == 0:
            off, size = struct.unpack_from("<QQ", desc, 32)
            if size != (V*H, V*H//16)[sub] or sub in offsets:
                raise ValueError("Unexpected Q8 output layer layout")
            offsets[sub] = base + off
    length, = struct.unpack("<Q", shard.read(8))
    head = json.loads(shard.read(length))["lm_head.weight"]
    lo, hi = head["data_offsets"]
    if head["dtype"] != "BF16" or head["shape"] != [V, H] or hi-lo != 2*V*H:
        raise ValueError("Unexpected BF16 output layer layout")
    return offsets[0], offsets[1], 8 + length + lo


def audit(store, capture=None):
    q4 = store / "qwen4_35b_a3b_dense8_4o6.q4k"
    shard = store / "mtp_1207_bf16/model-00032-of-00033.safetensors"
    if capture:
        data = np.fromfile(capture, dtype="<f4")
        if data.size != H + V or not np.isfinite(data).all():
            raise ValueError("Expected one finite hidden vector followed by its GPU logits")
        hidden, live = data[:H].astype(np.float64), data[H:]
        bf, q8 = np.empty(V), np.empty(V)
    errors = np.empty(V)
    norms = np.empty(V)
    selected = {}
    with q4.open("rb") as q, shard.open("rb") as b:
        values, scales, raw = planes(q, b)
        b.seek(raw)
        for i in range(0, V, 512):
            n = min(512, V-i)
            ref = (np.fromfile(b, "<u2", n*H).astype(np.uint32) << 16).view(np.float32).reshape(n, H)
            q.seek(values + i*H)
            quant = np.fromfile(q, "i1", n*H).astype(np.float32).reshape(n, H//32, 32)
            q.seek(scales + i*H//16)
            quant *= np.fromfile(q, "<f2", n*H//32).reshape(n, H//32, 1)
            quant = quant.reshape(n, H)
            norm = np.linalg.norm(ref, axis=1)
            norms[i:i+n] = norm
            for token in (176591, 161090):
                if i <= token < i+n:
                    selected[token] = ref[token-i].astype(np.float64)
            errors[i:i+n] = np.linalg.norm(ref - quant, axis=1) / np.maximum(norm, 1e-30)
            if capture:
                bf[i:i+n] = np.einsum("ij,j->i", ref, hidden)
                q8[i:i+n] = np.einsum("ij,j->i", quant, hidden)
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite output weights")
    print("relative L2 p50/p99/max", np.percentile(errors, [50, 99, 100]))
    print(f"median BF16 norm={np.median(norms):.7g} cosine={selected[176591] @ selected[161090] / (norms[176591]*norms[161090]):.7g}")
    for token in [176591, 161090, 208764, 1076]:
        print(f"norm={norms[token]:.7g} norm_rank={1+np.sum(norms>norms[token])} id={token} relative_L2={errors[token]:.7g} percentile={100*np.mean(errors<=errors[token]):.2f}")
    if capture:
        print(f"GPU vs CPU Q8 max_abs={abs(q8-live).max():.7g} hidden_L2={np.linalg.norm(hidden):.7g}")
        logp = bf - bf.max()
        logp -= np.log(np.exp(logp).sum())
        logq = q8 - q8.max()
        logq -= np.log(np.exp(logq).sum())
        print(f"output-layer-only KL(BF16||Q8)={np.sum(np.exp(logp)*(logp-logq)):.8g}")
        for name, row in [("GPU",live), ("Q8",q8), ("BF16-head",bf)]:
            best = int(row.argmax())
            second = np.partition(row, -2)[-2]
            print(f"{name} top1={best} margin={row[best]-second:.8g}")
            lp = row.astype(np.float64) - row.max()
            lp -= np.log(np.exp(lp).sum())
            for token in [176591, 161090, 208764, 1076]:
                print(f"{name} best={best} id={token} logit={row[token]:.8g} "
                      f"rank={1+(row>row[token]).sum()+(row[:token]==row[token]).sum()} p={np.exp(lp[token]):.7g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("/home/marcos/Downloads/qwen4_store"))
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    audit(args.store, args.capture)
