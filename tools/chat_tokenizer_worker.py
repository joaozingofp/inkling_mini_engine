#!/usr/bin/env python3
"""Persistent JSON-lines tokenizer worker for qwen4_decode --chat.

Loads `tiktoken.model` + `tokenizer_config.json` with the exact upstream
regex & special tokens from `tokenization_qwen4.py` and renders messages
using `refs/qwen4_meta/encoding_qwen4.py` (`Qwen4ChatEncoder`).
"""
import json
import os
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFS_META = os.path.join(ROOT, "refs", "qwen4_meta")
if REFS_META not in sys.path:
    sys.path.insert(0, REFS_META)

from encoding_qwen4 import Qwen4ChatEncoder

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class FastQwen4Tok:
    def __init__(self, model_dir: str) -> None:
        vocab_file = os.path.join(model_dir, "tiktoken.model")
        if not os.path.isfile(vocab_file):
            raise FileNotFoundError(f"Missing {vocab_file}")
        cfg_file = os.path.join(model_dir, "tokenizer_config.json")
        known_specials: dict[int, str] = {}
        if os.path.isfile(cfg_file):
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            for k, v in (cfg.get("added_tokens_decoder") or {}).items():
                content = v["content"] if isinstance(v, dict) else str(v)
                known_specials[int(k)] = content
        mergeable_ranks = load_tiktoken_bpe(vocab_file)
        first_special = len(mergeable_ranks)
        self.special_tokens = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, first_special + 276)
        }
        self._id_to_special = {v: k for k, v in self.special_tokens.items()}
        self.enc = tiktoken.Encoding(
            name="tiktoken.model",
            pat_str=PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return list(self.enc.encode(text, allowed_special="all"))
        return list(self.enc.encode(text, disallowed_special=()))

    def decode(self, token_ids: int | list[int], **kwargs) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self.enc.decode(ids, errors="replace")


def main() -> int:
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/marcos/Downloads/qwen4_store/raw_bf16"
    tok = FastQwen4Tok(model_dir)
    enc = Qwen4ChatEncoder(tok)

    sys.stdout.write(json.dumps({"ok": True, "n_vocab": tok.enc.n_vocab}) + "\n")
    sys.stdout.flush()

    prev_text = ""
    pending_ids: list[int] = []

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        op = req.get("op")
        if op == "quit":
            break
        elif op == "encode_turn":
            is_first = bool(req.get("is_first", False))
            system_msg = req.get("system", "")
            if "system_hex" in req:
                system_msg = bytes.fromhex(req["system_hex"]).decode("utf-8", errors="replace")
            user_msg = req.get("user", "")
            if "user_hex" in req:
                user_msg = bytes.fromhex(req["user_hex"]).decode("utf-8", errors="replace")
            thinking = bool(req.get("thinking", True))
            effort = req.get("reasoning_effort", "high" if thinking else "off")
            if not thinking:
                effort = "off"

            if is_first:
                msgs = []
                if system_msg:
                    msgs.append({"role": "system", "content": system_msg})
                msgs.append({"role": "user", "content": user_msg})
                ids = enc.render_tokens(
                    msgs,
                    add_generation_prompt=True,
                    reasoning_effort=effort,
                )
            else:
                asst_prefix = "<|im_start|>assistant\n<think>"
                if effort == "off":
                    asst_prefix += "</think>"
                segs = []
                if bool(req.get("need_im_end", True)):
                    segs.append(("<|im_end|>", True))
                segs.extend([
                    ("\n", False),
                    ("<|im_start|>user\n", True),
                    (user_msg, False),
                    (f"<|im_end|>\n{asst_prefix}", True),
                ])
                ids = []
                for text, allow_sp in segs:
                    ids.extend(tok.tokenize_segment(text, allow_special=allow_sp))
            prev_text = ""
            pending_ids = []
            sys.stdout.write(json.dumps({"ids": ids}) + "\n")
            sys.stdout.flush()
        elif op == "decode_delta":
            new_ids = req.get("ids", [])
            pending_ids.extend(int(x) for x in new_ids)
            full_text = tok.decode(pending_ids)
            if full_text.endswith("\ufffd"):
                delta = ""
            else:
                delta = full_text[len(prev_text):]
                prev_text = full_text
            sys.stdout.write(json.dumps({"hex": delta.encode("utf-8").hex()}) + "\n")
            sys.stdout.flush()
        elif op == "reset_stream":
            prev_text = ""
            pending_ids = []
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
        else:
            sys.stdout.write(json.dumps({"error": f"unknown op {op}"}) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
