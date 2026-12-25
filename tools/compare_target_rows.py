#!/usr/bin/env python3
"""Compare aligned raw FP32 or Q4LG rows, before sampling filters."""
import argparse
import struct
from pathlib import Path

import numpy as np


def rows(path):
    header = struct.Struct("<8sIIII32s48sd16s")
    with path.open("rb") as f:
        data = f.read(header.size)
    if data.startswith(b"Q4LG0001"):
        _, version, dtype, vocab, count, digest, *_ = header.unpack(data)
        if version != 1 or dtype not in (1, 2) or vocab != 248320:
            raise ValueError(f"Unsupported Q4LG header in {path}")
        offset = header.size
        fmt = "<f2" if dtype == 1 else "<f4"
    else:
        vocab, offset, fmt, digest = 248320, 0, "<f4", None
        count = path.stat().st_size // (4 * vocab)
    if count == 0 or path.stat().st_size != offset + count * vocab * np.dtype(fmt).itemsize:
        raise ValueError(f"Incorrect row count or file size in {path}")
    return digest, np.memmap(path, mode="r", offset=offset, dtype=fmt, shape=(count, vocab))


def compare(reference, candidate, ids, start, details):
    sha, a = rows(reference)
    other, b = rows(candidate)
    if sha != other or a.shape != b.shape:
        raise ValueError("Incompatible bundle, format or row count")
    if sha is None:
        print("Raw rows lack bundle IDs. Caller must establish identical token prefixes and offsets.")
    compare_arrays(a, b, ids, start, details)


def compare_arrays(a, b, ids, start, details):
    kl, matches = [], []
    stats = {i: [] for i in ids}
    for pos, (x, y) in enumerate(zip(a, b), start):
        x, y = x.astype(np.float64), y.astype(np.float64)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"Non-finite logits at {pos}")
        lx, ly = x - x.max(), y - y.max()
        lx -= np.log(np.exp(lx).sum())
        ly -= np.log(np.exp(ly).sum())
        kl.append(float(np.sum(np.exp(lx) * (lx - ly))))
        matches.append(x.argmax() == y.argmax())
        if details:
            print(f"pos={pos} top_ids={x.argmax()}/{y.argmax()} "
                  f"top_probs={np.exp(lx.max()):.8g}/{np.exp(ly.max()):.8g}")
        for i in ids:
            def rank(v):
                return int(1 + (v > v[i]).sum() + (v[:i] == v[i]).sum())
            r, s = rank(x), rank(y)
            p, q = np.exp(lx[i]), np.exp(ly[i])
            stats[i].append((r, s, p, q, ly[i] - lx[i]))
            if details:
                print(f"pos={pos} id={i} KL={kl[-1]:.8g} ranks={r}/{s} prob={p:.8g}/{q:.8g} "
                      f"logits={x[i]:.8g}/{y[i]:.8g}")
    print(f"rows={len(a)} top1={np.mean(matches):.6f} mean_KL={np.mean(kl):.7g} max_KL={max(kl):.7g}")
    for i, values in stats.items():
        r, s, p, q, delta = np.array(values).T
        print(f"id={i} best_rank={int(r.min())}/{int(s.min())} top20={(r<=20).sum()}/{(s<=20).sum()} "
              f"max_prob={p.max():.8g}/{q.max():.8g} mean_log_prob_delta={delta.mean():.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--ids", nargs="+", type=int, default=[176591, 161090, 208764])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--live-head", type=Path)
    parser.add_argument("--live-pos", type=int)
    args = parser.parse_args()
    if (args.live_head is None) != (args.live_pos is None):
        parser.error("Supply --live-head and --live-pos together")
    if not all(0 <= i < 248320 for i in args.ids):
        parser.error("Token out of vocabulary")
    compare(args.reference, args.candidate, args.ids, args.start, args.details)

    if args.live_head:
        live = np.fromfile(args.live_head, "<f4")
        if live.size != 2048 + 248320:
            parser.error("Invalid live capture size")
        index = args.live_pos - args.start
        aligned = []
        for path in (args.candidate, args.reference):
            _, replay = rows(path)
            if not 0 <= index < len(replay):
                parser.error("Live position outside replay window")
            aligned.append(replay[index].astype(np.float64))
            print(f"Live GPU vs {path.name} at {args.live_pos}")
            compare_arrays(live[None, 2048:], replay[index:index+1], args.ids, args.live_pos, True)

        # Compare logit changes relative to the same control across the vocabulary.
        candidate, reference = aligned
        x = live[2048:] - reference
        y = candidate - reference
        if np.ptp(x) and np.ptp(y):
            top_x = np.argsort(-x, kind="stable")[:50]
            top_y = np.argsort(-y, kind="stable")[:50]
            overlap = np.intersect1d(top_x, top_y).size
            print(f"pos={args.live_pos} live_vs_candidate_delta_corr={np.corrcoef(x, y)[0, 1]:.7g} "
                  f"top50_logit_increase_overlap={overlap}/50")
