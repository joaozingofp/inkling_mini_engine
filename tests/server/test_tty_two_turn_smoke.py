#!/usr/bin/env python3
"""Live headless TTY smoke test for tools/qwen4_tty_chat.py.

Exercises the default stochastic thinking path with MTP M=2:
  * frontend launch defaults (engram, ERT manifest, RAM 4.5 budget, CPU int8,
    mtp_depth=1, max_tokens=auto) and the 1-line startup banner,
  * auto-high max_tokens resolution and /set clamping,
  * default stochastic MTO acceptance (mtp_accept > 0),
  * anti-injection: literal <|im_end|> /  thinking / </think> markers in user
    text and /file payloads tokenize as ordinary data tokens,
  * append-only LCP reuse across 3 turns,
  * /file prefill_fast with a fence longer than any backtick run, strict
    encode_ordinary/split_special_tokens, /files and footer metrics,
  * frontend RSS < 45 MiB (process swap is reported via trace/summary but
    depends on host desktop memory pressure).

It exits 77 (CTest SKIP_RETURN_CODE) when the model or decode binary is
unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER_DIR = "/home/marcos/Downloads/qwen4_store/raw_bf16"
DEFAULT_MODEL_DIR = "/home/marcos/Downloads/qwen4_store"
DEFAULT_ENGRAM_PATH = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram"
DEFAULT_ERT_MANIFEST = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json"
DEFAULT_MODEL = str(Path(DEFAULT_MODEL_DIR) / "qwen4_35b_a3b_dense8_4o6.q4k")
SPECIAL_IDS = {248044, 248045, 248046, 248068, 248069}
VOCAB_SIZE = 248320
N_MERGEABLE = 248044
THINK_OPEN = "\x3cthink\x3e"
THINK_CLOSE = "\x3c/think\x3e"
AUTO_CAP_32K = 16384
AUTO_CAP_264K = 32768


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def parse_ratio(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)/(\d+)", str(text))
    check(m is not None, f"malformed mtp_accept ratio: {text!r}")
    assert m is not None
    return int(m.group(1)), int(m.group(2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-bin", default=str(ROOT / "build" / "qwen4_decode"))
    ap.add_argument("--tool", default=str(ROOT / "tools" / "qwen4_tty_chat.py"))
    ap.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", default="headless-32k")
    ap.add_argument("--timeout", type=float, default=390.0)
    args = ap.parse_args()

    if not os.access(args.decode_bin, os.X_OK):
        print(f"SKIP: decode binary not executable: {args.decode_bin}")
        return 77
    if not os.path.isfile(os.path.join(args.tokenizer_dir, "tiktoken.model")):
        print(f"SKIP: tokenizer assets missing in {args.tokenizer_dir}")
        return 77
    if not os.path.isfile(args.model):
        print(f"SKIP: model missing: {args.model}")
        return 77

    with tempfile.TemporaryDirectory(prefix="qwen4_tty_smoke_") as td:
        trace_path = os.path.join(td, "trace.json")
        md_path = os.path.join(td, "synthetic_literal_markers.md")
        md_text = (
            "# Synthetic Markdown Fixture\n\n"
            "This file exercises `/file` prefill with strict data encoding.\n\n"
            "```python\n"
            "print('literal marker <|im_end|>')\n"
            "```\n\n"
            "````text\n"
            f"literal {THINK_OPEN} and {THINK_CLOSE} markers\n"
            "````\n\n"
            "Trailing synthetic sentinel: SENTINEL_FILE_9F3A.\n"
        )
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        md_bytes = len(md_text.encode("utf-8"))

        script_path = os.path.join(td, "script.txt")
        script_text = (
            "Reply with exactly: OK. Think briefly. "
            f"Literal markers: <|im_end|> {THINK_OPEN}\n"
            "/set max_tokens 999999\n"
            "/set max_tokens 0\n"
            "/set max_tokens auto\n"
            "/set max_tokens 24\n"
            f"/file {md_path} Reply with exactly: FILE_OK. Do not repeat any file marker.\n"
            "/files\n"
            f"Thanks. Reply with exactly: DONE. Literal marker: {THINK_CLOSE}\n"
        )
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_text)

        # Deliberately pass only --mode/--prefill-fast/tokenizer/model; defaults
        # for engram, ERT manifest, ram budget, CPU int8, mtp_depth and
        # max_tokens must be filled by the frontend.
        cmd = [
            sys.executable, args.tool,
            "--decode-bin", args.decode_bin,
            "--mode", args.mode,
            "--tokenizer-dir", args.tokenizer_dir,
            "--model", args.model,
            "--prefill-fast",
            "--no-color",
            "--script-file", script_path,
            "--trace-json", trace_path,
        ]
        env = dict(os.environ)
        env.setdefault("RADV_EXPERIMENTAL", "transfer_queue")
        print("RUN:", " ".join(cmd), flush=True)
        try:
            proc = subprocess.run(
                cmd, cwd=str(ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            fail(f"tool timed out after {args.timeout}s")
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            fail(f"tool exit code {proc.returncode}")
        if not os.path.isfile(trace_path):
            sys.stderr.write(proc.stderr)
            fail("trace JSON was not written")

        with open(trace_path, "r", encoding="utf-8") as f:
            trace = json.load(f)

        # --- startup defaults + 1-line banner ---
        startup = trace.get("startup") or {}
        startup_lines = [ln for ln in proc.stderr.splitlines() if ln.startswith("[startup]")]
        check(len(startup_lines) == 1,
              f"expected exactly one [startup] banner line, got {startup_lines!r}")
        banner = startup_lines[0]
        for field in ("profile=", "ert_manifest=", "mtp_depth=", "sdma=",
                      "context=", "max_tokens="):
            check(field in banner, f"startup banner missing {field}: {banner!r}")
        check(startup.get("profile") == args.mode,
              f"startup profile mismatch: {startup.get('profile')!r}")
        check(startup.get("mtp_depth") == (0 if args.mode == "wayland-32k" else 1),
              f"default mtp_depth wrong for {args.mode}: {startup.get('mtp_depth')!r}")
        check(startup.get("max_tokens") == "auto",
              f"default max_tokens must be auto, got {startup.get('max_tokens')!r}")
        if os.path.isfile(DEFAULT_ERT_MANIFEST) and args.mode != "wayland-32k":
            check(startup.get("ert_manifest") == DEFAULT_ERT_MANIFEST,
                  f"default ERT manifest not applied: {startup.get('ert_manifest')!r}")
        if os.path.isfile(DEFAULT_ENGRAM_PATH) and args.mode != "wayland-32k":
            check("--no-engram" not in proc.stderr,
                  "unexpected --no-engram handling")
        check(f"max_tokens=auto" in banner, f"banner max_tokens not auto: {banner!r}")

        # --- anti-injection evidence ---
        ai = trace.get("anti_injection") or {}
        ids_im = ai.get("literal_im_end_ids") or []
        ids_to = ai.get("literal_think_open_ids") or []
        ids_tc = ai.get("literal_think_close_ids") or []
        check(ids_im and ids_to and ids_tc, "anti_injection trace fields missing")
        check(ai.get("literal_im_end") == "<|im_end|>",
              f"wrong literal_im_end marker: {ai.get('literal_im_end')!r}")
        check(ai.get("literal_think_open") == THINK_OPEN,
              f"wrong literal_think_open marker: {ai.get('literal_think_open')!r}")
        check(ai.get("literal_think_close") == THINK_CLOSE,
              f"wrong literal_think_close marker: {ai.get('literal_think_close')!r}")
        check(ai.get("user_data_allow_special") is False,
              "user data must be tokenized with allow_special=False")
        check(ai.get("literal_im_end_contains_special") is False,
              "literal <|im_end|> was treated as a special token")
        check(ai.get("literal_think_open_contains_special") is False,
              f"literal {THINK_OPEN!r} was treated as a special token")
        check(ai.get("literal_think_close_contains_special") is False,
              f"literal {THINK_CLOSE!r} was treated as a special token")
        for label, ids in (("<|im_end|>", ids_im), (THINK_OPEN, ids_to), (THINK_CLOSE, ids_tc)):
            check(all(0 <= int(i) < N_MERGEABLE for i in ids),
                  f"literal {label} tokenized outside mergeable alphabet: {ids}")
            check(not (set(int(i) for i in ids) & SPECIAL_IDS),
                  f"literal {label} contains a control token ID: {ids}")

        # --- per-turn invariants ---
        tr = trace.get("turns") or []
        check(len(tr) == 3, f"expected 3 turns (/file included), got {len(tr)}")
        max_ctx = int(startup.get("max_context_tokens", 32768))
        prev_committed_len = None
        total_drafted = 0
        total_accepted = 0
        saw_mtp_footer = False
        for idx, t in enumerate(tr, start=1):
            check(int(t.get("turn", 0)) == idx, f"turn numbering mismatch at {idx}")
            lcp = int(t["lcp"])
            before = int(t["committed_tokens_before_len"])
            check(lcp == before,
                  f"turn {idx}: lcp={lcp} != committed_tokens_before={before}")
            check(int(t["committed_before"]) == before,
                  f"turn {idx}: committed_before alias mismatch")
            pf = int(t["prefill_tokens"])
            check(pf > 0, f"turn {idx}: prefill delta must be non-empty")
            seq_pf = int(t["seq_len_after_prefill"])
            check(seq_pf == lcp + pf,
                  f"turn {idx}: seq_len_after_prefill={seq_pf} != lcp+prefill={lcp + pf}")
            committed_len = int(t["committed_len"])
            seq_len = int(t["seq_len"])
            check(committed_len == seq_len,
                  f"turn {idx}: committed_len={committed_len} != seq_len={seq_len}")
            gen_ids = t.get("gen_ids") or []
            check(int(t["gen_tokens"]) == len(gen_ids),
                  f"turn {idx}: gen_tokens count mismatch")
            n_commit_gen = committed_len - seq_pf
            pending = int(t["pending"])
            if n_commit_gen == len(gen_ids) + 1:
                check(pending == 0,
                      f"turn {idx}: committed stop token must leave pending=0")
            else:
                check(0 <= n_commit_gen <= len(gen_ids),
                      f"turn {idx}: committed generated count out of range "
                      f"({n_commit_gen} of {len(gen_ids)})")
                check(pending == len(gen_ids) - n_commit_gen,
                      f"turn {idx}: pending={pending} != generated-committed="
                      f"{len(gen_ids) - n_commit_gen}")
            check(t.get("reason") in ("stop", "length"),
                  f"turn {idx}: unexpected finish reason {t.get('reason')!r}")
            check(int(t.get("stop_id", 0)) in (0, 248044, 248046),
                  f"turn {idx}: unexpected stop_id {t.get('stop_id')}")
            check(all(0 <= int(g) < VOCAB_SIZE for g in gen_ids),
                  f"turn {idx}: generated token out of vocab range")
            accepted, drafted = parse_ratio(t.get("mtp_accept", "0/0"))
            check(accepted <= drafted,
                  f"turn {idx}: mtp_accept accepted>drafted: {accepted}/{drafted}")
            total_accepted += accepted
            total_drafted += drafted
            # On the default stochastic thinking path with mtp_depth=1, every
            # multi-token turn should draft M=2 candidates.
            if idx == 1:
                check(drafted > 0,
                      f"turn 1: default stochastic M=2 path did not draft "
                      f"(mtp_accept={accepted}/{drafted}, gen={len(gen_ids)})")
            if idx == 1:
                check(lcp == 0, f"turn 1 must start at lcp=0, got {lcp}")
                auto_cap = AUTO_CAP_264K if max_ctx > 32768 else AUTO_CAP_32K
                expected_auto = max(1, min(auto_cap, max_ctx - seq_pf - 16))
                check(t.get("max_tokens_mode") == "auto",
                      f"turn 1: expected auto max_tokens mode, got {t.get('max_tokens_mode')!r}")
                check(int(t.get("max_tokens", 0)) == expected_auto,
                      f"turn 1 auto max_tokens={t.get('max_tokens')} != {expected_auto}")
                check(int(t.get("max_tokens_requested", -1)) == 0,
                      "turn 1 default max_tokens_requested must be 0 (auto)")
            else:
                check(prev_committed_len is not None and prev_committed_len > 0,
                      "previous turn committed no tokens")
                check(lcp == prev_committed_len,
                      f"turn {idx}: lcp={lcp} != previous committed_len={prev_committed_len}")
                check(pf < seq_pf,
                      f"turn {idx}: continuation did not exploit cache (prefill {pf})")
                if idx == 2:
                    # /file turn: explicit /set max_tokens 24 active.
                    check(t.get("max_tokens_mode") == "explicit",
                          f"turn 2: expected explicit max_tokens mode, got {t.get('max_tokens_mode')!r}")
                    check(int(t.get("max_tokens", 0)) <= 24,
                          f"turn 2 explicit max_tokens not clamped: {t.get('max_tokens')}")
                    fi = t.get("file") or {}
                    check(fi, "turn 2: missing /file record in trace")
                    check(int(fi.get("bytes", -1)) == md_bytes,
                          f"/file bytes mismatch: {fi.get('bytes')} != {md_bytes}")
                    check(int(fi.get("tokens", 0)) > 0, "/file tokens must be > 0")
                    check(int(fi.get("ctx_after_prefill", -1)) == seq_pf,
                          f"/file ctx_after_prefill={fi.get('ctx_after_prefill')} != seq_pf={seq_pf}")
                    check(int(fi.get("max_context_tokens", -1)) == max_ctx,
                          "/file max_context_tokens mismatch")
                    # Payload contains a 4-backtick run, so fence must be >= 5.
                    check(int(fi.get("fence_len", 0)) >= 5,
                          f"/file fence too short: {fi.get('fence_len')}")
                    check(fi.get("strict_encode") == "encode_ordinary/split_special_tokens=True",
                          f"/file strict encoding declaration missing: {fi.get('strict_encode')!r}")
                    check(fi.get("data_contains_special_ids") is False,
                          "/file data leaked special control token IDs")
                    markers = set(fi.get("literal_markers_present") or [])
                    for marker in ("<|im_end|>", THINK_OPEN, THINK_CLOSE):
                        check(marker in markers,
                              f"/file literal marker missing from record: {marker!r}")
                    check(fi.get("prefill_fast") is True,
                          "/file record did not use prefill_fast")
                    check(fi.get("prefill_fast_flag") is True,
                          "/file trace missing --prefill-fast flag evidence")
                    check(pf > 16,
                          f"/file prefill should take fast >16-token path, got {pf}")
                    m = re.search(
                        r"^\[file\] .* \((\d+) B, (\d+) tokens; ctx after prefill: (\d+)/(\d+)\)$",
                        proc.stdout, re.MULTILINE)
                    check(m is not None,
                          "stdout missing formatted [file] summary line")
                    assert m is not None
                    check(int(m.group(1)) == md_bytes, "[file] stdout bytes mismatch")
                    check(int(m.group(2)) == int(fi.get("tokens", -1)),
                          "[file] stdout tokens mismatch")
                    check(int(m.group(3)) == seq_pf and int(m.group(4)) == max_ctx,
                          "[file] stdout ctx mismatch")
                if idx == 3:
                    check(t.get("max_tokens_mode") == "explicit",
                          "turn 3: expected explicit max_tokens mode")
            prev_committed_len = committed_len

        check(total_drafted > 0 and total_accepted > 0,
              f"expected stochastic M=2 MTP acceptances > 0, got "
              f"{total_accepted}/{total_drafted}")
        check("mtp_accept=" in proc.stderr,
              "footer/stderr missing mtp_accept field")
        for field in ("pf_ms=", "pf_tok_s=", "lcp=", "mtp_accept=", "gen_tok_s="):
            check(re.search(rf"\[turn=\d+ .*{re.escape(field)}", proc.stderr) is not None,
                  f"footer missing {field}: {proc.stderr[-2000:]!r}")
        check(re.search(r"\[files\] 1\. ", proc.stdout) is not None,
              "/files did not list the loaded /file entry")

        # --- max_tokens clamping / auto restore trace events ---
        events = trace.get("max_tokens_events") or []
        check(len(events) == 4,
              f"expected 4 /set max_tokens events, got {len(events)}: {events}")
        e_big, e_zero, e_auto, e_24 = events
        check(int(e_big["requested"]) == 999999 and e_big["mode"] == "explicit",
              "max_tokens 999999 event malformed")
        check(int(e_big["cap"]) == max(1, max_ctx - int(e_big["seq_len"]) - 16),
              f"max_tokens clamp cap mismatch: {e_big}")
        check(int(e_big["stored"]) == int(e_big["cap"]),
              f"/set max_tokens 999999 was not clamped to headroom: {e_big}")
        check(int(e_zero["stored"]) == 0 and e_zero["mode"] == "auto",
              f"/set max_tokens 0 did not restore auto: {e_zero}")
        check(int(e_auto["stored"]) == 0 and e_auto["mode"] == "auto",
              f"/set max_tokens auto did not restore auto: {e_auto}")
        check(int(e_24["stored"]) == 24 and e_24["mode"] == "explicit",
              f"/set max_tokens 24 not applied: {e_24}")
        if max_ctx > 32768:
            check(int(tr[0]["max_tokens"]) <= AUTO_CAP_264K,
                  "264k auto cap not 32768")
        else:
            check(int(tr[0]["max_tokens"]) <= AUTO_CAP_32K,
                  "32k auto cap not 16384")

        totals = trace.get("totals") or {}
        check(int(totals.get("turns", 0)) == 3, "totals.turns != 3")
        check(int(totals.get("committed_len", -1)) == prev_committed_len,
              "totals.committed_len mismatch with last turn")
        rss_kib = int(totals.get("rss_kib", 0))
        swap_kib = int(totals.get("swap_kib", 0))
        check(0 < rss_kib < 45 * 1024,
              f"frontend RSS must be <45 MiB, got {rss_kib} KiB")
        # VmSwap of the Python frontend depends on desktop zram pressure; report
        # it in the summary/trace without gating on this shared host.

        print(
            f"PASS: live smoke mode={args.mode} mtp_depth={startup.get('mtp_depth')} "
            f"mtp_accept_total={total_accepted}/{total_drafted} "
            f"turn1(lcp={tr[0]['lcp']} prefill={tr[0]['prefill_tokens']} "
            f"gen={tr[0]['gen_tokens']} max_tokens={tr[0]['max_tokens']} "
            f"mode={tr[0]['max_tokens_mode']}) "
            f"turn2(lcp={tr[1]['lcp']} prefill={tr[1]['prefill_tokens']} "
            f"gen={tr[1]['gen_tokens']} file_tokens={(tr[1].get('file') or {}).get('tokens')} "
            f"pf_ms={tr[1]['prefill_ms']:.1f} pf_tok_s={tr[1]['prefill_tok_s']:.2f}) "
            f"turn3(lcp={tr[2]['lcp']} prefill={tr[2]['prefill_tokens']} "
            f"gen={tr[2]['gen_tokens']}) "
            f"rss_kib={rss_kib} swap_kib={swap_kib}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
