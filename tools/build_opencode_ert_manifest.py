"""Re-rank HQ-3 VRAM using committed Q4RTR v1 shards and their wait EMAs."""
import argparse
import json
import math
import re
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.oracle.q4_trace_extractor import read_and_validate_q4rtr


def frequencies(paths, models):
    hits = Counter()
    tokens = 0
    # Shard zero is the unsuffixed path. Read subsequent parts in numeric
    # order so a repeated run across a file boundary cannot evade validation.
    def shard_key(path):
        match = re.fullmatch(r"(.+\.q4rtr)\.(\d+)\.q4rtr", str(path))
        return (match[1], int(match[2])) if match else (str(path), 0)

    fractional_digits = False
    previous = None
    run = 0
    for path in sorted(paths, key=shard_key):
        header, records, meta = read_and_validate_q4rtr(path)
        models.add(header["model_sha256"])
        if len(models) != 1 or [header[x] for x in ("num_layers", "top_k", "experts_per_layer")] != [40, 8, 256]:
            raise ValueError(f"Incompatible model or routing geometry in {path}")
        sidecar = Path(str(path) + ".wait_us")
        waits = list(map(float, sidecar.read_text().split())) if sidecar.exists() else [0.] * 40
        if len(waits) != 40 or any(not math.isfinite(w) or w < 0 for w in waits):
            raise ValueError(f"Invalid waits in {sidecar}")
        group, _ = shard_key(path)
        for token in meta:
            run = run + 1 if previous == (group, token.seq_pos, token.token_id) else 1
            # Mirror the server's decimal exception across contiguous shards.
            contiguous = previous is not None and previous[:2] == (group, token.seq_pos)
            if not contiguous:
                fractional_digits = False
            elif not 15 <= token.token_id <= 24:
                fractional_digits = token.token_id == 13 and 15 <= previous[2] <= 24
            if run >= (32 if fractional_digits else 16):
                raise ValueError(f"Rejected repetitive routing trace {path} at position {token.seq_pos}")
            previous = (group, token.seq_pos + 1, token.token_id)
        tokens += len(meta)
        for i, record in enumerate(records):
            layer = record.layer_id
            if layer != i % 40:
                raise ValueError(f"Unexpected layer order in {path}")
            if layer >= 2:
                weight = 1 + 2 * waits[layer] / (250 + waits[layer])
                for expert in record.expert_ids:
                    hits[layer, expert] += weight
    if not tokens:
        raise ValueError("Empty trace")
    return Counter({key: val / tokens for key, val in hits.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ert_manifest_opencode_hq3.json"))
    parser.add_argument("--calibration", type=Path, action="append")
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.template.read_text())
    expected = {(l, e) for l in range(2, 40) for e in range(256)}
    for key in ("vram_l2_l39_priority", "ram_4p5_priority"):
        if len(manifest[key]) != len(expected) or set(map(tuple, manifest[key])) != expected:
            raise ValueError(f"Invalid {key}")
    if any(l < 38 for l, _ in manifest["ram_4p5_priority"][:512]):
        raise ValueError("Template lacks HQ-3 exit priority")
    models = set()
    live = frequencies(args.traces, models)
    calibration = frequencies(args.calibration, models) if args.calibration else live
    # Stable ties preserve the original template prior for unobserved experts.
    manifest["vram_l2_l39_priority"].sort(key=lambda pair: -(7 * live[tuple(pair)] + 3 * calibration[tuple(pair)]))
    manifest["source_routing"] = "OpenCode stall-weighted " + next(iter(models)).hex()
    with args.output.open("x") as out:
        json.dump(manifest, out, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
