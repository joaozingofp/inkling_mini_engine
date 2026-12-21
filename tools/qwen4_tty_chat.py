#!/usr/bin/env python3
"""Headless TTY multi-turn chat frontend for the live Qwen4 decode engine.

Uses only the Python standard library plus a compact in-process BPE rank table
loaded from ``tiktoken.model`` and the upstream ``encoding_qwen4.py`` renderer.
No torch / transformers imports and no GPU sysfs access.

The engine runs in ``--repl`` line-protocol mode (INFO / OK / TOK / DONE /
ERR).  Conversation deltas are derived by append-only longest-common-prefix
against the tokens known to be committed in engine KV/GDN state.
"""

from __future__ import annotations

import argparse
import array
import base64
import importlib.util
import json
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import time
import unicodedata
import zlib
from collections import deque

# ---------------------------------------------------------------------------
# Exact Qwen4 special token IDs (verified from raw_bf16/tokenizer_config.json)
# ---------------------------------------------------------------------------
EOS_ID = 248044
IM_START_ID = 248045
IM_END_ID = 248046
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
VOCAB_SIZE = 248320
N_MERGEABLE = 248044
N_RESERVED_SPECIALS = 276

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_O = "<think>"
THINK_C = "</think>"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TOKENIZER_DIR = "/home/marcos/Downloads/qwen4_store/raw_bf16"
DEFAULT_KVC_DIR = "/home/marcos/Downloads/qwen4_store"
DEFAULT_DECODE_BIN = os.path.join(ROOT, "build", "qwen4_decode")
DEFAULT_ENGRAM_PATH = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram"
DEFAULT_ERT_MANIFEST_PATH = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json"
DEFAULT_RAM4P5_BUDGET = 2000
AUTO_MAX_TOKENS_32K = 16384
AUTO_MAX_TOKENS_264K = 32768

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _is_ws(ch: str) -> bool:
    o = ord(ch)
    return (
        o in (9, 10, 11, 12, 13, 32, 0x85, 0xA0, 0x1680, 0x2028, 0x2029,
              0x202F, 0x205F, 0x3000)
        or 0x2000 <= o <= 0x200A
    )


def split_pieces(text: str) -> list[str]:
    """Exact pure-Python port of the Qwen4 pre-tokenizer regex above."""
    out: list[str] = []
    n = len(text)
    i = 0
    cat_cache: dict[str, str] = {}

    def cat(ch: str) -> str:
        c = cat_cache.get(ch)
        if c is None:
            c = unicodedata.category(ch)
            cat_cache[ch] = c
        return c

    def is_lm(ch: str) -> bool:
        c = cat(ch)
        return c[0] == "L" or c[0] == "M"

    def is_l(ch: str) -> bool:
        return cat(ch)[0] == "L"

    def is_m(ch: str) -> bool:
        return cat(ch)[0] == "M"

    def is_n(ch: str) -> bool:
        return cat(ch)[0] == "N"

    while i < n:
        ch = text[i]
        if ch == "'":
            if text[i:i + 3].casefold() in ("'re", "'ve", "'ll"):
                out.append(text[i:i + 3])
                i += 3
                continue
            if text[i:i + 2].casefold() in ("'s", "'t", "'m", "'d"):
                out.append(text[i:i + 2])
                i += 2
                continue
        if is_l(ch) or is_m(ch):
            j = i + 1
            while j < n and is_lm(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if ch not in "\r\n" and not is_n(ch) and i + 1 < n and is_lm(text[i + 1]):
            j = i + 2
            while j < n and is_lm(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if is_n(ch):
            out.append(ch)
            i += 1
            continue
        j = None
        if ch == " " and i + 1 < n:
            c2 = text[i + 1]
            if not _is_ws(c2) and not is_l(c2) and not is_m(c2) and not is_n(c2):
                j = i + 1
        if j is None and not _is_ws(ch) and not is_l(ch) and not is_m(ch) and not is_n(ch):
            j = i
        if j is not None:
            j += 1
            while j < n:
                c = text[j]
                if _is_ws(c) or is_l(c) or is_m(c) or is_n(c):
                    break
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            out.append(text[i:j])
            i = j
            continue
        j = i
        while j < n and _is_ws(text[j]):
            j += 1
        run_end = j
        if run_end == i:
            out.append(ch)
            i += 1
            continue
        last_nl = -1
        for k in range(i, run_end):
            if text[k] in "\r\n":
                last_nl = k
        if last_nl >= 0:
            out.append(text[i:last_nl + 1])
            i = last_nl + 1
            continue
        if run_end == n:
            out.append(text[i:run_end])
            i = run_end
            continue
        if run_end - i >= 2:
            out.append(text[i:run_end - 1])
            i = run_end - 1
            continue
        out.append(text[i:run_end])
        i = run_end
    return out


class CompactQwen4Tok:
    """Memory-lean Qwen4 tokenizer with tokenize_segment/decode Protocol."""

    def __init__(self, model_dir: str) -> None:
        vocab_file = os.path.join(model_dir, "tiktoken.model")
        if not os.path.isfile(vocab_file):
            raise FileNotFoundError(f"Missing {vocab_file}")
        offsets = array.array("I", [0])
        blob = bytearray()
        rank = 0
        with open(vocab_file, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                tok_b64, rank_b = line.split()
                r = int(rank_b)
                if r != rank:
                    raise ValueError(f"non-contiguous token rank {r} expected {rank}")
                blob.extend(base64.b64decode(tok_b64))
                offsets.append(len(blob))
                rank += 1
        self.n_mergeable = rank
        self.offsets = offsets
        self.blob = bytes(blob)
        del blob
        size = 1
        while size < rank * 2:
            size <<= 1
        self.mask = size - 1
        table = array.array("i", [-1]) * size
        CRC = zlib.crc32
        blob_ref = self.blob
        offs = offsets
        for r in range(rank):
            key = blob_ref[offs[r]:offs[r + 1]]
            h = CRC(key) & self.mask
            while table[h] != -1:
                h = (h + 1) & self.mask
            table[h] = r
        self.table = table
        self._CRC = CRC

        known: dict[int, str] = {}
        cfg_file = os.path.join(model_dir, "tokenizer_config.json")
        if os.path.isfile(cfg_file):
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            for k, v in (cfg.get("added_tokens_decoder") or {}).items():
                known[int(k)] = v["content"] if isinstance(v, dict) else str(v)
        self.special_tokens: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for tid in range(self.n_mergeable, self.n_mergeable + N_RESERVED_SPECIALS):
            s = known.get(tid, f"<|reserved_token_{tid}|>")
            self.special_tokens[s] = tid
            self.id_to_special[tid] = s
        # Canonical protocol content always takes precedence.
        self.special_tokens.setdefault(IM_START, IM_START_ID)
        self.special_tokens.setdefault(IM_END, IM_END_ID)
        self.special_tokens.setdefault(THINK_O, THINK_OPEN_ID)
        self.special_tokens.setdefault(THINK_C, THINK_CLOSE_ID)
        self.n_vocab = self.n_mergeable + N_RESERVED_SPECIALS
        self._special_re = re.compile(
            "|".join(re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True))
        )

    def _rank_lookup(self, key: bytes) -> int:
        table = self.table
        mask = self.mask
        blob = self.blob
        offs = self.offsets
        h = self._CRC(key) & mask
        while True:
            r = table[h]
            if r < 0:
                return -1
            if blob[offs[r]:offs[r + 1]] == key:
                return r
            h = (h + 1) & mask

    def _bpe_piece(self, piece_bytes: bytes) -> list[int]:
        if not piece_bytes:
            return []
        lookup = self._rank_lookup
        parts = [piece_bytes[i:i + 1] for i in range(len(piece_bytes))]
        while len(parts) > 1:
            min_idx = -1
            min_rank = None
            prev = parts[0]
            for i in range(len(parts) - 1):
                merged = prev + parts[i + 1]
                r = lookup(merged)
                if r >= 0 and (min_rank is None or r < min_rank):
                    min_rank = r
                    min_idx = i
                prev = parts[i + 1]
            if min_idx < 0:
                break
            parts[min_idx:min_idx + 2] = [parts[min_idx] + parts[min_idx + 1]]
        out: list[int] = []
        for p in parts:
            r = lookup(p)
            if r < 0:
                raise ValueError(f"BPE piece not in vocab: {p!r}")
            out.append(r)
        return out

    def encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in split_pieces(text):
            ids.extend(self._bpe_piece(piece.encode("utf-8")))
        return ids

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not allow_special:
            # disallowed_special=() / split_special_tokens=True semantics:
            # control-looking data is always ordinary bytes.
            return self.encode_ordinary(text)
        ids: list[int] = []
        pos = 0
        specials = self.special_tokens
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                ids.extend(self.encode_ordinary(text[pos:m.start()]))
            ids.append(specials[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(self.encode_ordinary(text[pos:]))
        return ids

    def decode(self, token_ids, **kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        chunks: list[bytes] = []
        blob = self.blob
        offs = self.offsets
        for tid in token_ids:
            tid = int(tid)
            if 0 <= tid < self.n_mergeable:
                chunks.append(blob[offs[tid]:offs[tid + 1]])
            else:
                chunks.append(self.id_to_special.get(
                    tid, f"<|reserved_token_{tid}|>").encode("utf-8"))
        return b"".join(chunks).decode("utf-8", errors="replace")


def resolve_kvc_path(path: str, *, for_load: bool = False) -> str:
    """Resolve relative KVC paths into the default NOCOW Btrfs directory."""
    expanded = os.path.expanduser(path)
    if os.path.isabs(expanded):
        return expanded
    if os.path.isdir(DEFAULT_KVC_DIR):
        candidate = os.path.join(DEFAULT_KVC_DIR, expanded)
        if for_load and not os.path.exists(candidate) and os.path.exists(expanded):
            return os.path.abspath(expanded)
        return candidate
    return expanded


def kvc_cow_hint(path: str) -> str:
    return (f"[hint] {path} is not on a NOCOW Btrfs directory; use "
            f"{DEFAULT_KVC_DIR}/<name>.kvc or chattr +C the target directory")


def load_encoder(tokenizer_dir: str):
    """Import upstream encoding_qwen4.py without any torch/transformers deps."""
    candidates = [
        os.path.join(tokenizer_dir, "encoding_qwen4.py"),
        os.path.join(ROOT, "refs", "qwen4_meta", "encoding_qwen4.py"),
        "/home/marcos/Downloads/qwen4_store/raw_bf16/encoding_qwen4.py",
    ]
    for path in candidates:
        if os.path.isfile(path):
            modname = "qwen4_encoding_local"
            spec = importlib.util.spec_from_file_location(modname, path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[modname] = mod
            spec.loader.exec_module(mod)
            return mod.Qwen4ChatEncoder
    raise FileNotFoundError("encoding_qwen4.py not found")


class StreamDecoder:
    """Incremental UTF-8-safe decoder using only the compact tokenizer."""

    def __init__(self, tok: CompactQwen4Tok) -> None:
        self.tok = tok
        self.ids: list[int] = []
        self.prev = ""

    def reset(self) -> None:
        self.ids.clear()
        self.prev = ""

    def feed(self, tok_id: int) -> str:
        self.ids.append(int(tok_id))
        full = self.tok.decode(self.ids)
        if full.endswith("\ufffd"):
            return ""
        delta = full[len(self.prev):]
        self.prev = full
        return delta

    def flush(self) -> str:
        if not self.ids:
            return ""
        full = self.tok.decode(self.ids)
        delta = full[len(self.prev):]
        self.prev = full
        return delta


def parse_kv(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    parts = line.split()
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k] = v
    return out


def lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def tokenize_data_literal(tok: CompactQwen4Tok, text: str) -> list[int]:
    """Anti-injection encoding for user/data segments."""
    return tok.tokenize_segment(text, allow_special=False)


# ===========================================================================
# Line-protocol engine I/O
# ===========================================================================
class ServerIO:
    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self.fd = proc.stdout.fileno()
        self.buf = bytearray()
        self.eof = False

    def send(self, line: str) -> None:
        data = (line + "\n").encode("utf-8")
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def _pump(self) -> bool:
        try:
            chunk = os.read(self.fd, 65536)
        except OSError:
            self.eof = True
            return False
        if not chunk:
            self.eof = True
            return False
        self.buf.extend(chunk)
        return True

    def _extract(self):
        nl = self.buf.find(b"\n")
        if nl < 0:
            return None, False
        raw = bytes(self.buf[:nl])
        del self.buf[:nl + 1]
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        return raw.decode("utf-8", errors="replace"), True

    def read_line(self, timeout: float | None = None) -> str | None:
        """Return one line, or None on timeout/EOF (check io.eof)."""
        if timeout is None:
            while True:
                line, ok = self._extract()
                if ok:
                    return line
                if self.eof:
                    if self.buf:
                        raw = bytes(self.buf)
                        self.buf.clear()
                        return raw.rstrip(b"\r").decode("utf-8", errors="replace")
                    return None
                if not self._pump():
                    continue
        deadline = time.monotonic() + timeout
        while True:
            line, ok = self._extract()
            if ok:
                return line
            if self.eof:
                if self.buf:
                    raw = bytes(self.buf)
                    self.buf.clear()
                    return raw.rstrip(b"\r").decode("utf-8", errors="replace")
                return None
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return None
            try:
                ready, _, _ = select.select([self.fd], [], [], rem)
            except InterruptedError:
                continue
            if not ready:
                return None
            self._pump()


G_SIGINT = False
G_AT_PROMPT = False


def _sigint_handler(signum, frame):
    global G_SIGINT
    if G_AT_PROMPT:
        raise KeyboardInterrupt()
    G_SIGINT = True


def install_sigint_handler() -> None:
    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except Exception:
        pass


# ===========================================================================
# Conversation state and prompt construction
# ===========================================================================
PARAM_DEFAULTS = {
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
    "seed": 0x20261207,
    "guard_eot_in_think": 1,
}

PARAM_ALIASES = {
    "temp": "temperature",
    "temperature": "temperature",
    "top_k": "top_k",
    "topk": "top_k",
    "top_p": "top_p",
    "topp": "top_p",
    "min_p": "min_p",
    "minp": "min_p",
    "presence": "presence_penalty",
    "presence_penalty": "presence_penalty",
    "frequency": "frequency_penalty",
    "frequency_penalty": "frequency_penalty",
    "repetition": "repetition_penalty",
    "repetition_penalty": "repetition_penalty",
    "repeat_penalty": "repetition_penalty",
    "seed": "seed",
    "guard": "guard_eot_in_think",
    "guard_eot_in_think": "guard_eot_in_think",
    "mtp_depth": "mtp_depth",
    "mtp_p_min": "mtp_p_min",
    "mtp_joint_p_min": "mtp_joint_p_min",
    "pld": "pld",
}

PRESETS = {
    "thinking": {
        "effort": "high", "temperature": 1.0, "top_k": 20, "top_p": 0.95,
        "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    },
    "think": {
        "effort": "high", "temperature": 1.0, "top_k": 20, "top_p": 0.95,
        "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    },
    "no-think": {
        "effort": "off", "temperature": 0.7, "top_k": 20, "top_p": 0.80,
        "min_p": 0.0, "presence_penalty": 1.5, "frequency_penalty": 0.0,
    },
    "nothink": {
        "effort": "off", "temperature": 0.7, "top_k": 20, "top_p": 0.80,
        "min_p": 0.0, "presence_penalty": 1.5, "frequency_penalty": 0.0,
    },
    "no_think": {
        "effort": "off", "temperature": 0.7, "top_k": 20, "top_p": 0.80,
        "min_p": 0.0, "presence_penalty": 1.5, "frequency_penalty": 0.0,
    },
    "greedy": {
        "effort": "high", "temperature": 0.0, "top_k": 64, "top_p": 1.0,
        "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    },
    "deterministic": {
        "effort": "high", "temperature": 0.0, "top_k": 64, "top_p": 1.0,
        "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    },
    "precise": {
        "effort": "high", "temperature": 0.2, "top_k": 20, "top_p": 0.90,
        "min_p": 0.05, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    },
    "coding": {
        "effort": "high", "temperature": 0.2, "top_k": 20, "top_p": 0.90,
        "min_p": 0.05, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    },
    "creative": {
        "effort": "high", "temperature": 1.1, "top_k": 40, "top_p": 0.98,
        "min_p": 0.0, "presence_penalty": 0.2, "frequency_penalty": 0.0,
    },
}

EFFORTS = ("off", "low", "high", "xhigh")


def format_param_value(key: str, value) -> str:
    if key in ("top_k", "seed", "guard_eot_in_think"):
        return str(int(value))
    return f"{float(value):.9g}"


def format_set_line(params: dict) -> str:
    keys = ["temperature", "top_k", "top_p", "min_p", "presence_penalty",
            "frequency_penalty", "repetition_penalty", "seed", "guard_eot_in_think"]
    for extra in ("mtp_depth", "mtp_p_min", "mtp_joint_p_min", "pld"):
        if extra in params:
            keys.append(extra)
    return "SET " + " ".join(f"{k}={format_param_value(k, params[k])}" for k in keys)


def format_params_dict(params: dict) -> str:
    keys = ["temperature", "top_k", "top_p", "min_p", "presence_penalty",
            "frequency_penalty", "repetition_penalty", "seed", "guard_eot_in_think"]
    for extra in ("mtp_depth", "mtp_p_min", "mtp_joint_p_min", "pld"):
        if extra in params:
            keys.append(extra)
    return " ".join(f"{k}={format_param_value(k, params[k])}" for k in keys)


class ConvState:
    def __init__(self) -> None:
        self.system_prompt = ""
        self.effort = "high"
        self.max_new_tokens = 0  # 0 = auto-high (resolved per turn)
        self.committed_tokens: list[int] = []
        self.pending_tokens: list[int] = []  # streamed but not yet committed tail
        self.in_think = False
        self.has_history = False
        self.turn_count = 0
        self.server_seq_len = 0
        self.unknown_engine_state = False
        self.snapshots: dict[str, dict] = {}

    def clear_conversation(self) -> None:
        self.committed_tokens = []
        self.pending_tokens = []
        self.in_think = False
        self.has_history = False
        self.turn_count = 0
        self.server_seq_len = 0
        self.unknown_engine_state = False

    def snapshot(self) -> dict:
        return {
            "committed_tokens": list(self.committed_tokens),
            "pending_tokens": list(self.pending_tokens),
            "in_think": bool(self.in_think),
            "has_history": bool(self.has_history),
            "turn_count": int(self.turn_count),
            "server_seq_len": int(self.server_seq_len),
            "effort": self.effort,
            "system_prompt": self.system_prompt,
        }

    def restore_snapshot(self, snap: dict) -> None:
        self.committed_tokens = list(snap.get("committed_tokens", []))
        self.pending_tokens = list(snap.get("pending_tokens", []))
        self.in_think = bool(snap.get("in_think", False))
        self.has_history = bool(snap.get("has_history", bool(self.committed_tokens)))
        self.turn_count = int(snap.get("turn_count", 0))
        self.server_seq_len = int(snap.get("server_seq_len", len(self.committed_tokens)))
        if "effort" in snap:
            self.effort = str(snap["effort"])
        if "system_prompt" in snap:
            self.system_prompt = str(snap["system_prompt"])
        self.unknown_engine_state = False


def build_first_prompt(encoder, system_prompt: str, effort: str, user_text: str) -> list[int]:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_text})
    return encoder.render_tokens(msgs, add_generation_prompt=True, reasoning_effort=effort)


def build_continuation_tokens(tok: CompactQwen4Tok, state: ConvState,
                              user_text: str) -> list[int]:
    """Append-only token delta for the next user turn after an assistant reply."""
    out: list[int] = []
    # Close an unterminated think block in canonical history (tight think block).
    if state.in_think:
        out.extend(tok.tokenize_segment(THINK_C, allow_special=True))
    out.extend(tok.tokenize_segment(IM_END, allow_special=True))
    out.extend(tok.tokenize_segment("\n", allow_special=False))
    out.extend(tok.tokenize_segment(f"{IM_START}user\n", allow_special=True))
    out.extend(tok.tokenize_segment(user_text, allow_special=False))
    out.extend(tok.tokenize_segment(f"{IM_END}\n", allow_special=True))
    out.extend(tok.tokenize_segment(f"{IM_START}assistant\n", allow_special=True))
    out.extend(tok.tokenize_segment(THINK_O, allow_special=True))
    if state.effort == "off":
        out.extend(tok.tokenize_segment(THINK_C, allow_special=True))
    return out


class TurnRenderer:
    """Streams think/answer tokens live and collects the decoded transcript."""

    def __init__(self, tok: CompactQwen4Tok, interactive: bool, color: bool,
                 turn_no: int, user_text: str, initial_in_think: bool) -> None:
        self.tok = tok
        self.interactive = interactive
        self.color = color
        self.turn_no = turn_no
        self.user_text = user_text
        self.phase = "think" if initial_in_think else "answer"
        self.decoder = StreamDecoder(tok)
        self.think_parts: list[str] = []
        self.answer_parts: list[str] = []
        self.started = False

    def _write(self, text: str, dim: bool = False) -> None:
        if not text:
            return
        if dim and self.color:
            sys.stdout.write("\x1b[2m" + text + "\x1b[0m")
        else:
            sys.stdout.write(text)
        sys.stdout.flush()

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        if self.interactive:
            sys.stdout.write("Assistant> ")
            if self.phase == "think":
                self._write("[thinking] ", dim=True)
            else:
                self._write("[answer] ")
            sys.stdout.flush()
        else:
            sys.stdout.write(f"--- turn {self.turn_no} ---\nUSER: {self.user_text}\n")
            sys.stdout.write("THINK: " if self.phase == "think" else "ANSWER: ")
            sys.stdout.flush()

    def _emit_delta(self, delta: str) -> None:
        if not delta:
            return
        if self.phase == "think":
            self.think_parts.append(delta)
            self._write(delta, dim=True)
        else:
            self.answer_parts.append(delta)
            self._write(delta)

    def _to_answer(self) -> None:
        rem = self.decoder.flush()
        if rem:
            self._emit_delta(rem)
        self.decoder.reset()
        self.phase = "answer"
        if self.interactive:
            if self.color:
                sys.stdout.write("\x1b[0m")
            sys.stdout.write("\n[answer] ")
        else:
            sys.stdout.write("\nANSWER: ")
        sys.stdout.flush()

    def feed_token(self, tok_id: int) -> None:
        self.start()
        if tok_id == THINK_OPEN_ID:
            # Tags are rendered as phase transitions, never as literal text.
            return
        if tok_id == THINK_CLOSE_ID:
            if self.phase == "think":
                self._to_answer()
            return
        delta = self.decoder.feed(tok_id)
        if delta:
            self._emit_delta(delta)

    def finish(self) -> tuple[str, str]:
        self.start()
        rem = self.decoder.flush()
        if rem:
            self._emit_delta(rem)
        if self.interactive and self.color:
            sys.stdout.write("\x1b[0m")
        sys.stdout.write("\n")
        sys.stdout.flush()
        return "".join(self.think_parts), "".join(self.answer_parts)


class ChatError(RuntimeError):
    pass


# ===========================================================================
# Persistent engine client + turn execution
# ===========================================================================
class EngineChat:
    def __init__(self, args, tok: CompactQwen4Tok, encoder, params: dict,
                 state: ConvState, interactive: bool, color: bool) -> None:
        self.args = args
        self.tok = tok
        self.encoder = encoder
        self.params = dict(params)
        self.state = state
        self.interactive = interactive
        self.color = color
        self.proc: subprocess.Popen | None = None
        self.io: ServerIO | None = None
        self.info: dict[str, str] = {}
        self.total_prefill_tokens = 0
        self.total_gen_tokens = 0
        self.total_prefill_ms = 0.0
        self.total_gen_ms = 0.0
        self.last_prefill_tokens = 0
        self.last_gen_tokens = 0
        self.last_prefill_ms = 0.0
        self.last_gen_ms = 0.0
        self.files: list[dict] = []
        self.trace: dict = {
            "protocol": "qwen4-repl-v1",
            "special_ids": {
                "eos": EOS_ID, "im_start": IM_START_ID, "im_end": IM_END_ID,
                "think_open": THINK_OPEN_ID, "think_close": THINK_CLOSE_ID,
                "vocab_size": VOCAB_SIZE,
            },
            "turns": [],
            "files": [],
        }

    def start(self) -> None:
        cmd = build_engine_cmd(self.args)
        # Separate session/process group: terminal SIGINT must reach only this
        # frontend (which sends the protocol CANCEL line), never the engine.
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
            start_new_session=True,
        )
        self.io = ServerIO(self.proc)
        line = self.io.read_line(timeout=None)
        if line is None:
            rc = self.proc.poll()
            raise ChatError(f"engine exited before INFO (rc={rc})")
        if not line.startswith("INFO"):
            raise ChatError(f"unexpected engine startup line: {line!r}")
        self.info = parse_kv(line)
        # Apply initial sampler parameters and verify server acknowledgement.
        ok, resp = self.apply_params(self.params)
        if not ok:
            raise ChatError(f"engine rejected initial SET: {resp}")
        self.resync_server_seq()
        self._emit_startup_banner()

    def _emit_startup_banner(self) -> None:
        kv = self.info
        profile = kv.get("mode", self.args.mode or "headless-32k")
        ert = getattr(self.args, "ert_manifest", None) or "none"
        mtp_depth = kv.get("mtp_depth", str(getattr(self.args, "mtp_depth", "?")))
        sdma = kv.get("dedicated_sdma", "?")
        max_ctx = kv.get("max_context_tokens", "?")
        max_tokens = "auto" if self.state.max_new_tokens <= 0 else str(self.state.max_new_tokens)
        banner = (
            f"[startup] profile={profile} ert_manifest={ert} "
            f"mtp_depth={mtp_depth} sdma={sdma} context={max_ctx} "
            f"max_tokens={max_tokens}"
        )
        self.trace["startup"] = {
            "profile": profile,
            "ert_manifest": ert,
            "mtp_depth": int(mtp_depth) if str(mtp_depth).isdigit() else mtp_depth,
            "sdma": int(sdma) if str(sdma).isdigit() else sdma,
            "max_context_tokens": int(max_ctx) if str(max_ctx).isdigit() else max_ctx,
            "max_tokens": max_tokens,
            "banner": banner,
        }
        sys.stderr.write(banner + "\n")
        sys.stderr.flush()

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.io is not None:
                try:
                    self.io.send("QUIT")
                    if self.io.read_line(timeout=2.0) is None and self.proc.poll() is None:
                        pass
                except Exception:
                    pass
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5.0)
                except Exception:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=2.0)
                    except Exception:
                        self.proc.kill()
        finally:
            self.proc = None
            self.io = None

    def command(self, line: str) -> str:
        if self.io is None:
            raise ChatError("engine not started")
        self.io.send(line)
        resp = self.io.read_line(timeout=None)
        if resp is None:
            raise ChatError(f"engine closed while waiting for response to {line.split()[0]}")
        return resp

    def apply_params(self, candidate: dict) -> tuple[bool, str]:
        resp = self.command(format_set_line(candidate))
        if resp.startswith("OK SET"):
            self.params = dict(candidate)
            return True, resp
        return False, resp

    def resync_server_seq(self) -> None:
        resp = self.command("INFO")
        if resp.startswith("INFO"):
            kv = parse_kv(resp)
            if "seq_len" in kv:
                self.state.server_seq_len = int(kv["seq_len"])

    def send_reset(self) -> str:
        resp = self.command("RESET")
        if resp.startswith("OK RESET"):
            kv = parse_kv(resp)
            self.state.clear_conversation()
            if "seq_len" in kv:
                self.state.server_seq_len = int(kv["seq_len"])
        return resp

    def save_kvc(self, path: str) -> str:
        return self.command(f"KVC_SAVE {path}")

    def load_kvc(self, path: str) -> str:
        resp = self.command(f"KVC_LOAD {path}")
        if resp.startswith("OK KVC_LOAD"):
            kv = parse_kv(resp)
            seq = int(kv.get("seq_len", kv.get("committed_len", "0")))
            self.state.clear_conversation()
            key = os.path.abspath(path)
            snap = self.state.snapshots.get(key)
            if snap is not None:
                self.state.restore_snapshot(snap)
                self.state.server_seq_len = seq
                self.state.unknown_engine_state = False
            else:
                # KV is live in the engine but token-level history is unknown:
                # refuse silent corruption; next turn cold-resets with a notice.
                self.state.unknown_engine_state = True
                self.state.server_seq_len = seq
        return resp

    def _emit_turn_footer(self, info: dict) -> None:
        footer = (
            f"[turn={info['turn']} prefill={info['prefill_tokens']}tok "
            f"lcp={info['lcp']} committed_before={info['committed_before']} "
            f"pf_ms={info['prefill_ms']:.1f} pf_tok_s={info['prefill_tok_s']:.2f} "
            f"mtp_accept={info['mtp_accept']} "
            f"gen={info['gen_tokens']}tok gen_ms={info['gen_ms']:.1f} "
            f"gen_tok_s={info['gen_tok_s']:.2f} reason={info['reason']} "
            f"committed_len={info['committed_len']} seq_len={info['seq_len']} "
            f"pending={info['pending']}]"
        )
        sys.stderr.write(footer + "\n")
        sys.stderr.flush()
        info["footer"] = footer

    def run_turn(self, user_text: str, file_info: dict | None = None) -> dict:
        global G_SIGINT
        assert self.io is not None
        st = self.state

        if st.unknown_engine_state:
            sys.stderr.write("[warn] loaded KV had no local token snapshot; resetting conversation\n")
            sys.stderr.flush()
            resp = self.command("RESET")
            if not resp.startswith("OK RESET"):
                raise ChatError(f"RESET failed during resync: {resp}")
            st.clear_conversation()

        committed_before = len(st.committed_tokens)
        if not st.has_history:
            prompt = build_first_prompt(
                self.encoder, st.system_prompt, st.effort, user_text)
            lcp = lcp_len(prompt, st.committed_tokens)
            if committed_before != 0 or lcp != committed_before:
                # Unexpected non-empty local state without history: cold reset.
                resp = self.command("RESET")
                if not resp.startswith("OK RESET"):
                    raise ChatError(f"RESET failed during cold start: {resp}")
                st.clear_conversation()
                committed_before = 0
                prompt = build_first_prompt(
                    self.encoder, st.system_prompt, st.effort, user_text)
                lcp = 0
        else:
            cont = build_continuation_tokens(self.tok, st, user_text)
            prompt = list(st.committed_tokens) + list(st.pending_tokens) + cont
            lcp = lcp_len(prompt, st.committed_tokens)
            if lcp != committed_before:
                raise ChatError(
                    f"internal append-only LCP drift: lcp={lcp} committed={committed_before}")

        delta = prompt[lcp:]
        if not delta:
            raise ChatError("empty PREFILL delta")
        turn_no = st.turn_count + 1

        max_ctx = int(self.info.get("max_context_tokens", "32768") or 32768)
        if file_info is not None:
            new_ctx = len(prompt)
            if new_ctx >= max_ctx - 32:
                raise ChatError(
                    f"/file refused: context after prefill {new_ctx} >= "
                    f"max_context_tokens-32 ({max_ctx - 32})")
        available_for_gen = max(1, max_ctx - len(prompt) - 16)
        if st.max_new_tokens <= 0:
            auto_cap = (AUTO_MAX_TOKENS_264K if max_ctx > 32768
                        else AUTO_MAX_TOKENS_32K)
            turn_max_tokens = max(1, min(auto_cap, available_for_gen))
            max_tokens_mode = "auto"
        else:
            turn_max_tokens = max(1, min(int(st.max_new_tokens), available_for_gen))
            max_tokens_mode = "explicit"

        # ---- PREFILL (delta only) ----
        prefill_line = f"PREFILL {len(delta)} " + " ".join(str(x) for x in delta)
        prefill_t0 = time.monotonic()
        self.io.send(prefill_line)
        presp = self.io.read_line(timeout=None)
        prefill_ms = (time.monotonic() - prefill_t0) * 1000.0
        if presp is None:
            raise ChatError("engine closed during PREFILL")
        if not presp.startswith("OK PREFILL"):
            # A context-cap guard rejects before mutating engine state; any
            # other failure may leave KV/GDN partially advanced.
            if not (presp.startswith("ERR INVALID_ARGUMENT")
                    and "context capacity exceeded" in presp):
                st.unknown_engine_state = True
            raise ChatError(presp)
        pkv = parse_kv(presp)
        seq_after_pf = int(pkv.get("seq_len", "-1"))
        if seq_after_pf != len(prompt):
            st.unknown_engine_state = True
            raise ChatError(
                f"PREFILL seq_len mismatch: engine={seq_after_pf} expected={len(prompt)}")
        prefill_tok_s = (len(delta) * 1000.0 / prefill_ms) if prefill_ms > 0.0 else 0.0

        # Prompt is now fully committed in the engine.
        st.committed_tokens = list(prompt)
        st.pending_tokens = []
        st.has_history = True
        st.server_seq_len = seq_after_pf
        initial_in_think = (st.effort != "off")

        file_record: dict | None = None
        if file_info is not None:
            file_record = dict(file_info)
            file_record["ctx_after_prefill"] = seq_after_pf
            file_record["max_context_tokens"] = max_ctx
            file_record["prefill_fast"] = (
                not bool(getattr(self.args, "prefill_serial", False))
                and len(delta) > 16)
            file_record["prefill_fast_flag"] = bool(
                getattr(self.args, "prefill_fast", False))
            self.files.append(dict(file_record))
            self.trace.setdefault("files", []).append(dict(file_record))
            sys.stdout.write(
                f"[file] {file_record['display_path']} "
                f"({file_record['bytes']} B, {file_record['tokens']} tokens; "
                f"ctx after prefill: {seq_after_pf}/{max_ctx})\n"
            )
            sys.stdout.flush()

        renderer = TurnRenderer(
            self.tok, self.interactive, self.color, turn_no, user_text,
            initial_in_think)
        renderer.start()

        # ---- GENERATE (stream TOK lines, CANCEL on SIGINT) ----
        self.io.send(f"GENERATE max_new_tokens={turn_max_tokens}")
        gen_ids: list[int] = []
        gen_in_think = initial_in_think
        done_kv: dict[str, str] | None = None
        err_line: str | None = None
        cancel_sent = False
        G_SIGINT = False
        gen_t0 = time.monotonic()

        while True:
            if G_SIGINT and not cancel_sent:
                try:
                    self.io.send("CANCEL")
                except Exception:
                    pass
                cancel_sent = True
                G_SIGINT = False
            line = self.io.read_line(timeout=0.05)
            if line is None:
                if self.io.eof:
                    renderer.finish()
                    raise ChatError("engine closed during GENERATE")
                continue
            if line.startswith("TOK "):
                parts = line.split()
                if len(parts) < 2:
                    continue
                try:
                    tok_id = int(parts[1])
                except ValueError:
                    continue
                gen_ids.append(tok_id)
                if tok_id == THINK_OPEN_ID:
                    gen_in_think = True
                elif tok_id == THINK_CLOSE_ID:
                    gen_in_think = False
                renderer.feed_token(tok_id)
                continue
            if line.startswith("DONE"):
                done_kv = parse_kv(line)
                break
            if line.startswith("ERR"):
                err_line = line
                break
            # Ignore unexpected non-protocol lines rather than injecting them
            # into assistant text; engine logs belong on stderr.
        gen_ms = (time.monotonic() - gen_t0) * 1000.0
        G_SIGINT = False
        think_text, answer_text = renderer.finish()

        if err_line is not None or done_kv is None:
            st.unknown_engine_state = True
            raise ChatError(err_line or "missing DONE from engine")

        reason = done_kv.get("reason", "length")
        try:
            committed_len = int(done_kv.get("committed_len", seq_after_pf))
            seq_len = int(done_kv.get("seq_len", committed_len))
            stop_id = int(done_kv.get("stop_id", "0"))
        except ValueError as exc:
            raise ChatError(f"malformed DONE line: {done_kv}") from exc
        mtp_accept = str(done_kv.get("mtp_accept", "0/0"))
        mtp_match = re.fullmatch(r"(\d+)/(\d+)", mtp_accept)
        if mtp_match is None:
            raise ChatError(f"malformed DONE mtp_accept: {done_kv}")
        mtp_accepted = int(mtp_match.group(1))
        mtp_drafted = int(mtp_match.group(2))
        prompt_len = len(prompt)
        n_committed_gen = committed_len - prompt_len
        if n_committed_gen < 0 or n_committed_gen > len(gen_ids) + 1:
            st.unknown_engine_state = True
            raise ChatError(
                f"committed_len out of sync: committed={committed_len} "
                f"prompt={prompt_len} generated={len(gen_ids)}")
        if n_committed_gen == len(gen_ids) + 1:
            # Defensive: if a backend ever commits the un-streamed stop token,
            # keep canonical token history exact instead of drifting.
            if stop_id == 0:
                st.unknown_engine_state = True
                raise ChatError("committed_len exceeds generated tokens without stop_id")
            st.committed_tokens = list(prompt) + list(gen_ids) + [stop_id]
            st.pending_tokens = []
        else:
            st.committed_tokens = list(prompt) + gen_ids[:n_committed_gen]
            st.pending_tokens = gen_ids[n_committed_gen:]
        st.in_think = gen_in_think
        st.server_seq_len = seq_len
        st.turn_count = turn_no
        if seq_len != committed_len:
            st.unknown_engine_state = True
            raise ChatError(
                f"committed_len/seq_len mismatch: committed={committed_len} seq={seq_len}")

        gen_tok_s = (len(gen_ids) * 1000.0 / gen_ms) if gen_ms > 0.0 else 0.0
        info = {
            "turn": turn_no,
            "user": user_text,
            "prefill_tokens": len(delta),
            "lcp": lcp,
            "committed_before": committed_before,
            "committed_tokens_before_len": committed_before,
            "prefill_ms": prefill_ms,
            "prefill_tok_s": prefill_tok_s,
            "prefill_declared_ms": float(pkv.get("ms", "0") or 0.0),
            "seq_len_after_prefill": seq_after_pf,
            "gen_tokens": len(gen_ids),
            "gen_ids": list(gen_ids),
            "think_text": think_text,
            "answer_text": answer_text,
            "gen_ms": gen_ms,
            "gen_tok_s": gen_tok_s,
            "declared_gen_ms": float(done_kv.get("ms", "0") or 0.0),
            "reason": reason,
            "stop_id": stop_id,
            "committed_len": committed_len,
            "seq_len": seq_len,
            "pending": len(st.pending_tokens),
            "cancelled": bool(cancel_sent or reason == "cancel"),
            "context_full": done_kv.get("context_full", "0") == "1",
            "state_in_think": bool(st.in_think),
            "mtp_accept": mtp_accept,
            "mtp_accepted": mtp_accepted,
            "mtp_drafted": mtp_drafted,
            "max_tokens": turn_max_tokens,
            "max_tokens_mode": max_tokens_mode,
            "max_tokens_requested": int(st.max_new_tokens),
            "max_context_tokens": max_ctx,
        }
        if file_record is not None:
            info["file"] = dict(file_record)
        self.total_prefill_tokens += info["prefill_tokens"]
        self.total_gen_tokens += info["gen_tokens"]
        self.total_prefill_ms += info["prefill_ms"]
        self.total_gen_ms += info["gen_ms"]
        self.last_prefill_tokens = info["prefill_tokens"]
        self.last_gen_tokens = info["gen_tokens"]
        self.last_prefill_ms = info["prefill_ms"]
        self.last_gen_ms = info["gen_ms"]
        self._emit_turn_footer(info)
        self.trace["turns"].append(dict(info))
        self.trace["totals"] = {
            "turns": st.turn_count,
            "prefill_tokens": self.total_prefill_tokens,
            "gen_tokens": self.total_gen_tokens,
            "prefill_ms": self.total_prefill_ms,
            "gen_ms": self.total_gen_ms,
            "rss_kib": current_rss_kib(),
            "swap_kib": current_swap_kib(),
            "seq_len": st.server_seq_len,
            "committed_len": len(st.committed_tokens),
            "pending_tokens": len(st.pending_tokens),
        }
        return info


def current_proc_status_kib(field: str) -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def current_rss_kib() -> int:
    return current_proc_status_kib("VmRSS")


def current_swap_kib() -> int:
    return current_proc_status_kib("VmSwap")


# ===========================================================================
# CLI flags -> engine --repl invocation
# ===========================================================================
def apply_engine_defaults(args) -> None:
    """Populate full-speed headless launch defaults unless overridden.

    Only fills fields that were not explicitly supplied by the user, and only
    enables the default .engram / ERT manifest when those files exist and
    --no-engram was not requested.
    """
    mode = args.mode or "headless-32k"
    if not args.no_engram and args.engram is None:
        if os.path.isfile(DEFAULT_ENGRAM_PATH):
            args.engram = DEFAULT_ENGRAM_PATH
    if args.ert_manifest is None:
        if os.path.isfile(DEFAULT_ERT_MANIFEST_PATH):
            args.ert_manifest = DEFAULT_ERT_MANIFEST_PATH
    if args.ram_4p5_budget is None:
        args.ram_4p5_budget = DEFAULT_RAM4P5_BUDGET
    if not args.cpu_moe_int8 and not args.cpu_moe_fp32:
        args.cpu_moe_int8 = True
    if args.mtp_depth is None:
        args.mtp_depth = 0 if mode == "wayland-32k" else 1


def build_engine_cmd(args) -> list[str]:
    cmd = [args.decode_bin, "--repl", "--tokenizer-dir", args.tokenizer_dir]
    if args.model:
        cmd += ["--model", args.model]
    if args.engram:
        cmd += ["--engram", args.engram]
    if args.no_engram:
        cmd += ["--no-engram"]
    if args.mode:
        cmd += ["--mode", args.mode]
    if args.mtp_depth is not None:
        cmd += ["--mtp-depth", str(args.mtp_depth)]
    if getattr(args, "mtp_p_min", None) is not None:
        cmd += ["--mtp-p-min", str(args.mtp_p_min)]
    if getattr(args, "mtp_joint_p_min", None) is not None:
        cmd += ["--mtp-joint-p-min", str(args.mtp_joint_p_min)]
    if getattr(args, "mtp_d2_joint_p_min", None) is not None:
        cmd += ["--mtp-d2-joint-p-min", str(args.mtp_d2_joint_p_min)]
    if getattr(args, "ert_state", None):
        cmd += ["--ert-state", str(args.ert_state)]
    if getattr(args, "no_pld", False):
        cmd += ["--no-pld"]
    elif getattr(args, "pld", False):
        cmd += ["--pld"]
    if getattr(args, "no_elastic_vram", False):
        cmd += ["--no-elastic-vram"]
    elif getattr(args, "elastic_vram", False):
        cmd += ["--elastic-vram"]
    if getattr(args, "draft_shortlist", None) is not None:
        cmd += ["--draft-shortlist", str(args.draft_shortlist)]
    if args.shader_dir:
        cmd += ["--shader-dir", args.shader_dir]
    if args.ert_manifest:
        cmd += ["--ert-manifest", args.ert_manifest]
    if args.ram_4p5_budget is not None:
        cmd += ["--ram-4p5-budget", str(args.ram_4p5_budget)]
    if args.cpu_moe_int8:
        cmd += ["--cpu-moe-int8"]
    if args.cpu_moe_fp32:
        cmd += ["--cpu-moe-fp32"]
    if args.prefill_fast:
        cmd += ["--prefill-fast"]
    if args.prefill_serial:
        cmd += ["--prefill-serial"]
    if args.resskip:
        cmd += ["--resskip"]
    if args.resskip_thresh is not None:
        cmd += ["--resskip-thresh", str(args.resskip_thresh)]
    if args.uniform_4p5:
        cmd += ["--uniform-4p5"]
    if args.allow_cow_dev:
        cmd += ["--allow-cow-dev"]
    if args.enable_headless_lfu:
        cmd += ["--enable-headless-lfu"]
    if args.lfu_cadence is not None:
        cmd += ["--lfu-cadence", str(args.lfu_cadence)]
    if args.allow_nvme_promo:
        cmd += ["--allow-nvme-promo"]
    if args.no_unpin_exit_boundary:
        cmd += ["--no-unpin-exit-boundary"]
    if args.no_stop_eos:
        cmd += ["--no-stop-eos"]
    if getattr(args, "engine_arg", None):
        for extra in args.engine_arg:
            cmd += shlex.split(extra)
    return cmd


class ChatApp:
    def __init__(self, chat: EngineChat) -> None:
        self.chat = chat
        self.multiline = False
        self.quit = False
        self.had_error = False

    def out(self, text: str) -> None:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    def err(self, text: str) -> None:
        sys.stderr.write(text + "\n")
        sys.stderr.flush()

    def process_line(self, raw_line: str) -> bool:
        """Handle one script/pipe line (commands, triple-quote blocks, turns).

        Triple-quoted blocks require stateful accumulation in the caller; this
        helper handles single non-block lines. Returns False if quit requested.
        """
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if not stripped:
            return True
        if stripped.startswith("/"):
            self.handle_command(stripped)
            return not self.quit
        try:
            self.chat.run_turn(line)
        except ChatError as exc:
            self.had_error = True
            self.err(f"[error] {exc}")
        return not self.quit

    def handle_command(self, line: str) -> None:
        text = line.strip()
        if not text.startswith("/"):
            return
        parts = text.split(None, 1)
        cmd = parts[0]
        rest = parts[1].strip() if len(parts) > 1 else ""
        chat = self.chat
        st = chat.state

        if cmd in ("/quit", "/exit", "/q"):
            self.quit = True
            return
        if cmd == "/help":
            self.out(
                "Commands:\n"
                "  /params                       show sampler + session params\n"
                "  /set key=value [...]          update sampler params\n"
                "  /preset [name]                apply preset (thinking, no-think, greedy, precise, coding, creative)\n"
                "  /effort off|low|high|xhigh    set reasoning effort (resets conversation)\n"
                "  /system [text]                get/set system prompt (resets conversation)\n"
                "  /reset                        clear engine KV/GDN state and local history\n"
                "  /file <path> [instruction]    prefill a .md/code file as fenced user data "
                "(strict encode_ordinary/split_special_tokens)\n"
                "  /files                        list files loaded via /file in this session\n"
                "  /save <path.kvc>              save KVC snapshot (+ local token state); relative -> "
                f"{DEFAULT_KVC_DIR}\n"
                "  /load <path.kvc>              load KVC snapshot; relative -> " + DEFAULT_KVC_DIR + "\n"
                "  /stats                        print engine + session stats\n"
                "  /multiline                    toggle multiline input (terminate block with \"\"\")\n"
                "  /help                         show this help\n"
                "  /quit                         exit")
            return
        if cmd == "/params":
            self.out(
                "[params] " + format_params_dict(chat.params) +
                f" max_new_tokens={('auto' if st.max_new_tokens <= 0 else st.max_new_tokens)}"
                f" effort={st.effort}"
                f" system={json.dumps(st.system_prompt)} mode={chat.info.get('mode', '?')}"
                f" multiline={'on' if self.multiline else 'off'}")
            return
        if cmd == "/multiline":
            self.multiline = not self.multiline
            self.out(f"[multiline] {'on' if self.multiline else 'off'}")
            return
        if cmd == "/set":
            self._cmd_set(rest)
            return
        if cmd == "/preset":
            self._cmd_preset(rest)
            return
        if cmd == "/effort":
            self._cmd_effort(rest)
            return
        if cmd == "/system":
            if not rest:
                self.out(f"[system] {json.dumps(st.system_prompt)}")
                return
            if st.has_history or st.committed_tokens or st.server_seq_len > 0:
                resp = chat.send_reset()
                if not resp.startswith("OK RESET"):
                    self.err(f"[error] /system reset failed: {resp}")
                    return
            st.system_prompt = rest
            self.out(f"[system] updated (conversation reset) content={json.dumps(rest)}")
            return
        if cmd == "/reset":
            msg = chat.info.get("mode", "?")
            resp = chat.send_reset()
            if resp.startswith("OK RESET"):
                kv = parse_kv(resp)
                self.out(f"[reset] mode={msg} seq_len={kv.get('seq_len', '0')}")
            else:
                self.err(f"[error] /reset failed: {resp}")
            return
        if cmd == "/save":
            if not rest:
                self.err("[error] /save requires a path")
                return
            raw_path = rest.strip()
            if len(raw_path) >= 2 and raw_path[0] == raw_path[-1] and raw_path[0] in ("'", '"'):
                raw_path = raw_path[1:-1]
            path = resolve_kvc_path(raw_path)
            resp = chat.save_kvc(path)
            if resp.startswith("OK KVC_SAVE"):
                kv = parse_kv(resp)
                chat.state.snapshots[os.path.abspath(path)] = chat.state.snapshot()
                resolved = f" (resolved from {raw_path})" if path != raw_path else ""
                self.out(f"[save] {path}{resolved} seq_len={kv.get('seq_len', '?')} ms={kv.get('ms', '?')}")
            else:
                self.err(f"[error] /save failed: {resp}")
                if "BTRFS_COW_FORBIDDEN" in resp:
                    self.err(kvc_cow_hint(path))
            return
        if cmd == "/load":
            if not rest:
                self.err("[error] /load requires a path")
                return
            raw_path = rest.strip()
            if len(raw_path) >= 2 and raw_path[0] == raw_path[-1] and raw_path[0] in ("'", '"'):
                raw_path = raw_path[1:-1]
            path = resolve_kvc_path(raw_path, for_load=True)
            resp = chat.load_kvc(path)
            if resp.startswith("OK KVC_LOAD"):
                kv = parse_kv(resp)
                resolved = f" (resolved from {raw_path})" if path != raw_path else ""
                self.out(
                    f"[load] {path}{resolved} seq_len={kv.get('seq_len', '?')} "
                    f"committed_len={kv.get('committed_len', '?')} "
                    f"ms={kv.get('ms', '?')} gbps={kv.get('gbps', '?')}")
                if chat.state.unknown_engine_state:
                    self.err("[warn] no local token snapshot for loaded KVC; next turn will reset conversation")
            else:
                self.err(f"[error] /load failed: {resp}")
                if "BTRFS_COW_FORBIDDEN" in resp:
                    self.err(kvc_cow_hint(path))
            return
        if cmd == "/file":
            self._cmd_file(rest)
            return
        if cmd == "/files":
            self._cmd_files()
            return
        if cmd == "/stats":
            try:
                chat.resync_server_seq()
            except ChatError as exc:
                self.err(f"[error] /stats INFO failed: {exc}")
                return
            kv = chat.info
            self.out(
                f"[stats] seq_len={st.server_seq_len} committed_len={len(st.committed_tokens)} "
                f"pending={len(st.pending_tokens)} max_context={kv.get('max_context_tokens', '?')} "
                f"mode={kv.get('mode', '?')} mtp_depth={kv.get('mtp_depth', '?')} "
                f"turns={st.turn_count} total_prefill={chat.total_prefill_tokens} "
                f"total_gen={chat.total_gen_tokens} last_prefill={chat.last_prefill_tokens} "
                f"last_gen={chat.last_gen_tokens} rss_kib={current_rss_kib()} "
                f"swap_kib={current_swap_kib()} "
                f"params: {format_params_dict(chat.params)} effort={st.effort}")
            return
        if cmd == "/think":
            if rest in ("on", "ON", "1", "true"):
                self._cmd_effort("high")
            elif rest in ("off", "OFF", "0", "false"):
                self._cmd_effort("off")
            else:
                target = "off" if st.effort != "off" else "high"
                self._cmd_effort(target)
            return
        self.err(f"[error] unknown command {cmd} (try /help)")

    def _cmd_file(self, rest: str) -> None:
        chat = self.chat
        tok = chat.tok
        try:
            parts = shlex.split(rest)
        except ValueError as exc:
            self.had_error = True
            self.err(f"[error] /file: {exc}")
            return
        if not parts:
            self.had_error = True
            self.err("[error] /file requires a path (usage: /file <path> [instruction])")
            return
        raw_path = parts[0]
        instruction = " ".join(parts[1:]).strip()
        if not instruction:
            instruction = "Please review the file above."
        path = os.path.abspath(os.path.expanduser(raw_path))
        if not os.path.exists(path):
            self.had_error = True
            self.err(f"[error] /file: file not found: {raw_path}")
            return
        if not os.path.isfile(path):
            self.had_error = True
            self.err(f"[error] /file: not a regular file: {raw_path}")
            return
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError as exc:
            self.had_error = True
            self.err(f"[error] /file: cannot read {raw_path}: {exc}")
            return
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            self.had_error = True
            self.err(f"[error] /file: not valid UTF-8: {raw_path}: {exc}")
            return
        if b"\x00" in raw:
            self.had_error = True
            self.err(f"[error] /file: binary file refused: {raw_path}")
            return
        # Reject binary-ish UTF-8 text (control characters beyond normal text).
        if text:
            bad_ctrl = sum(
                1 for ch in text
                if ord(ch) < 32 and ch not in "\n\r\t\f\b"
            )
            if bad_ctrl * 10 > len(text):
                self.had_error = True
                self.err(f"[error] /file: binary file refused: {raw_path}")
                return

        # Choose a fence longer than any backtick run in the payload.
        max_run = 0
        cur_run = 0
        for ch in text:
            if ch == "`":
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0
        fence = "`" * max(3, max_run + 1)
        filename = os.path.basename(path) or path
        block = f"{fence}{filename}\n{text}"
        if not block.endswith("\n"):
            block += "\n"
        block += fence
        user_text = f"{block}\n\n{instruction}"

        # Strict data tokenization (encode_ordinary / split_special_tokens=True).
        file_ids = tok.encode_ordinary(text)
        message_ids = tok.encode_ordinary(user_text)
        special_ids = (EOS_ID, IM_START_ID, IM_END_ID, THINK_OPEN_ID, THINK_CLOSE_ID)
        if any(tid in special_ids for tid in message_ids):
            self.had_error = True
            self.err("[error] /file: internal error: strict data encode emitted special id")
            return
        marker_hits = [
            m for m in ("<|im_end|>", "<|im_start|>", "<|endoftext|>", THINK_O, THINK_C)
            if m in text
        ]
        file_info = {
            "display_path": raw_path,
            "path": path,
            "bytes": len(raw),
            "tokens": len(file_ids),
            "message_tokens": len(message_ids),
            "instruction": instruction,
            "filename": filename,
            "fence": fence,
            "fence_len": len(fence),
            "strict_encode": "encode_ordinary/split_special_tokens=True",
            "data_contains_special_ids": any(
                tid in special_ids for tid in file_ids + message_ids),
            "literal_markers_present": marker_hits,
        }
        try:
            chat.run_turn(user_text, file_info=file_info)
        except ChatError as exc:
            self.had_error = True
            self.err(f"[error] {exc}")

    def _cmd_files(self) -> None:
        files = self.chat.files
        if not files:
            self.out("[files] none")
            return
        for i, f in enumerate(files, start=1):
            self.out(
                f"[files] {i}. {f.get('display_path', '?')} "
                f"bytes={f.get('bytes', '?')} tokens={f.get('tokens', '?')} "
                f"ctx={f.get('ctx_after_prefill', '?')}/{f.get('max_context_tokens', '?')}"
            )

    def _parse_set_updates(self, rest: str):
        if not rest:
            return None, None, "missing key=value"
        try:
            toks = shlex.split(rest)
        except ValueError as exc:
            return None, None, str(exc)
        updates: dict[str, object] = {}
        max_new = None
        i = 0
        while i < len(toks):
            tok = toks[i]
            if "=" in tok:
                k, v = tok.split("=", 1)
                i += 1
            else:
                k = tok
                if i + 1 >= len(toks):
                    return None, None, f"missing value for {k}"
                v = toks[i + 1]
                i += 2
            kl = k.strip().lower()
            if kl in ("max_new_tokens", "max_tokens"):
                if str(v).strip().lower() == "auto":
                    max_new = 0
                    continue
                try:
                    val = int(v)
                except ValueError:
                    return None, None, f"invalid {k} (expected integer or auto)"
                if val < 0 or val > 10000000:
                    return None, None, f"invalid {k}"
                max_new = val
                continue
            canon = PARAM_ALIASES.get(kl)
            if canon is None:
                return None, None, f"unknown setting {k}"
            if canon in ("top_k", "seed", "guard_eot_in_think", "mtp_depth", "pld"):
                if canon in ("guard_eot_in_think", "pld"):
                    vl = v.lower()
                    if vl in ("1", "true", "on", "yes"):
                        val = 1
                    elif vl in ("0", "false", "off", "no"):
                        val = 0
                    else:
                        return None, None, f"invalid {k}"
                else:
                    try:
                        val = int(v, 0) if canon == "seed" else int(v)
                    except ValueError:
                        return None, None, f"invalid {k}"
                if canon == "top_k" and not (0 <= val <= 64):
                    return None, None, "top_k must be 0..64"
                if canon == "mtp_depth" and not (0 <= val <= 3):
                    return None, None, "mtp_depth must be 0..3"
                if canon == "seed" and not (0 <= val <= 0xFFFFFFFFFFFFFFFF):
                    return None, None, "seed must be u64"
            else:
                try:
                    val = float(v)
                except ValueError:
                    return None, None, f"invalid {k}"
                if canon == "temperature" and not (0.0 <= val <= 10.0):
                    return None, None, "temperature must be 0..10"
                if canon in ("top_p", "min_p", "mtp_p_min", "mtp_joint_p_min") and not (0.0 <= val <= 1.0):
                    return None, None, f"{canon} must be 0..1"
                if canon in ("presence_penalty", "frequency_penalty",
                             "repetition_penalty") and not (0.0 <= val <= 20.0):
                    return None, None, f"{canon} must be 0..20"
            updates[canon] = val
        return updates, max_new, None

    def _cmd_set(self, rest: str) -> None:
        chat = self.chat
        st = chat.state
        if not rest:
            self.out("[params] " + format_params_dict(chat.params) +
                     f" max_new_tokens={('auto' if st.max_new_tokens <= 0 else st.max_new_tokens)}")
            return
        updates, max_new, err = self._parse_set_updates(rest)
        if err is not None:
            self.err(f"[error] /set: {err}")
            return
        candidate = dict(chat.params)
        candidate.update(updates)
        if updates:
            ok, resp = chat.apply_params(candidate)
            if not ok:
                self.err(f"[error] /set rejected: {resp}")
                return
        if max_new is not None:
            try:
                max_ctx = int(chat.info.get("max_context_tokens", "32768") or 32768)
            except (TypeError, ValueError):
                max_ctx = 32768
            seq_now = max(int(st.server_seq_len),
                          len(st.committed_tokens) + len(st.pending_tokens))
            cap = max(1, max_ctx - seq_now - 16)
            if max_new <= 0:
                st.max_new_tokens = 0
            else:
                st.max_new_tokens = min(max_new, cap)
            chat.trace.setdefault("max_tokens_events", []).append({
                "requested": int(max_new),
                "stored": int(st.max_new_tokens),
                "mode": "auto" if st.max_new_tokens <= 0 else "explicit",
                "seq_len": int(seq_now),
                "max_context_tokens": int(max_ctx),
                "cap": int(cap),
            })
        self.out("[params] " + format_params_dict(chat.params) +
                 f" max_new_tokens={('auto' if st.max_new_tokens <= 0 else st.max_new_tokens)}")

    def _cmd_preset(self, rest: str) -> None:
        chat = self.chat
        st = chat.state
        name = rest.strip().lower()
        if not name:
            self.out("[preset] available: " + ", ".join(sorted(PRESETS)))
            return
        spec = PRESETS.get(name)
        if spec is None:
            self.err(f"[error] unknown preset {name}; available: {', '.join(sorted(PRESETS))}")
            return
        candidate = dict(chat.params)
        for k, v in spec.items():
            if k == "effort":
                continue
            candidate[k] = v
        new_effort = spec.get("effort", st.effort)
        # If effort changes the system/template prefix must restart from a clean
        # KV state; apply params first so a rejected SET leaves state untouched.
        ok, resp = chat.apply_params(candidate)
        if not ok:
            self.err(f"[error] /preset rejected: {resp}")
            return
        effort_changed = (new_effort != st.effort)
        if effort_changed and (st.has_history or st.committed_tokens or st.server_seq_len > 0):
            rresp = chat.send_reset()
            if not rresp.startswith("OK RESET"):
                self.err(f"[error] /preset reset failed: {rresp}")
                return
        st.effort = new_effort
        self.out(f"[preset] {name} effort={st.effort} " + format_params_dict(chat.params))

    def _cmd_effort(self, rest: str) -> None:
        chat = self.chat
        st = chat.state
        level = rest.strip().lower()
        alias = {"none": "off", "no": "off", "no-think": "off", "minimal": "low",
                 "medium": "high", "max": "xhigh"}
        level = alias.get(level, level)
        if level not in EFFORTS:
            self.err(f"[error] /effort expects one of: {', '.join(EFFORTS)}")
            return
        did_reset = False
        if level != st.effort and (st.has_history or st.committed_tokens or st.server_seq_len > 0):
            resp = chat.send_reset()
            if not resp.startswith("OK RESET"):
                self.err(f"[error] /effort reset failed: {resp}")
                return
            did_reset = True
        st.effort = level
        suffix = " (conversation reset)" if did_reset else ""
        self.out(f"[effort] {level}{suffix}")


def run_turn_safe(app: ChatApp, text: str) -> None:
    try:
        app.chat.run_turn(text)
    except ChatError as exc:
        app.had_error = True
        app.err(f"[error] {exc}")
    except Exception as exc:  # keep interactive session alive on unexpected errors
        app.had_error = True
        app.err(f"[error] {type(exc).__name__}: {exc}")


def iter_blocks_from_lines(lines):
    in_block = False
    block: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if in_block:
            if line.strip() == '"""':
                yield ("block", "\n".join(block))
                block = []
                in_block = False
            else:
                block.append(line)
            continue
        if line.strip() == '"""':
            in_block = True
            block = []
            continue
        if not line.strip():
            continue
        yield ("line", line)
    if in_block:
        yield ("block", "\n".join(block))


def execute_script_lines(app: ChatApp, lines) -> None:
    for kind, text in iter_blocks_from_lines(lines):
        if app.quit:
            break
        if kind == "block":
            run_turn_safe(app, text)
            continue
        if text.lstrip().startswith("/"):
            try:
                app.handle_command(text.strip())
            except ChatError as exc:
                app.had_error = True
                app.err(f"[error] {exc}")
        else:
            run_turn_safe(app, text)


def parse_int_auto(text: str) -> int:
    return int(text, 0)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Headless TTY multi-turn chat CLI for the Qwen4 decode engine")
    # Engine/model launch flags
    p.add_argument("--decode-bin", default=DEFAULT_DECODE_BIN,
                   help="path to qwen4_decode binary")
    p.add_argument("--model", default=None, help="path to .q4k model")
    p.add_argument("--engram", default=None, help="path to .engram file")
    p.add_argument("--no-engram", action="store_true")
    p.add_argument("--mode", default=None,
                   choices=["headless-32k", "headless-264k", "wayland-32k"])
    p.add_argument("--headless-32k", dest="mode", action="store_const",
                   const="headless-32k")
    p.add_argument("--headless-264k", dest="mode", action="store_const",
                   const="headless-264k")
    p.add_argument("--wayland-32k", dest="mode", action="store_const",
                   const="wayland-32k")
    p.add_argument("--mtp-depth", type=int, default=None)
    p.add_argument("--mtp-p-min", type=float, default=None)
    p.add_argument("--mtp-joint-p-min", type=float, default=None)
    p.add_argument("--mtp-d2-joint-p-min", type=float, default=None)
    p.add_argument("--ert-state", default=None)
    p.add_argument("--pld", action="store_true")
    p.add_argument("--no-pld", action="store_true")
    p.add_argument("--elastic-vram", action="store_true")
    p.add_argument("--no-elastic-vram", action="store_true")
    p.add_argument("--draft-shortlist", type=int, default=None)
    p.add_argument("--shader-dir", default=None)
    p.add_argument("--ert-manifest", default=None)
    p.add_argument("--ram-4p5-budget", type=int, default=None)
    p.add_argument("--cpu-moe-int8", action="store_true")
    p.add_argument("--cpu-moe-fp32", action="store_true")
    p.add_argument("--prefill-fast", action="store_true")
    p.add_argument("--prefill-serial", action="store_true")
    p.add_argument("--resskip", action="store_true")
    p.add_argument("--resskip-thresh", type=float, default=None)
    p.add_argument("--uniform-4p5", action="store_true")
    p.add_argument("--allow-cow-dev", action="store_true")
    p.add_argument("--enable-headless-lfu", action="store_true")
    p.add_argument("--lfu-cadence", type=int, default=None)
    p.add_argument("--allow-nvme-promo", action="store_true")
    p.add_argument("--no-unpin-exit-boundary", action="store_true")
    p.add_argument("--no-stop-eos", action="store_true")
    p.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--engine-arg", action="append", default=None,
                   help="extra raw engine argument (repeatable)")
    # Chat/session params
    p.add_argument("--system", default="")
    p.add_argument("--effort", choices=list(EFFORTS), default=None)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--preset", default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--presence-penalty", type=float, default=None)
    p.add_argument("--frequency-penalty", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--seed", type=parse_int_auto, default=None)
    p.add_argument("--max-new-tokens", "--max-tokens", dest="max_new_tokens",
                   type=int, default=None)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--guard-eot-in-think", dest="guard_eot_in_think",
                   action="store_true", default=None)
    p.add_argument("--no-guard-eot-in-think", dest="guard_eot_in_think",
                   action="store_false")
    # Modes / output
    p.add_argument("--script-test", nargs="*", default=None, metavar="TURN",
                   help="run non-interactively; optional explicit turn strings")
    p.add_argument("--script-file", default=None,
                   help="read scripted turns/commands from file (\"\"\" blocks supported)")
    p.add_argument("--trace-json", default=None,
                   help="write per-turn metrics/tokenization trace JSON")
    p.add_argument("--stats-json", default=None,
                   help="alias for --trace-json")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--color", action="store_true")
    return p


def validate_params(params: dict) -> str | None:
    t = params.get("temperature")
    if not isinstance(t, (int, float)) or t != t or t < 0.0 or t > 10.0:
        return "temperature must be 0..10"
    tk = params.get("top_k")
    if not isinstance(tk, int) or not (0 <= tk <= 64):
        return "top_k must be 0..64"
    for k in ("top_p", "min_p"):
        v = params.get(k)
        if not isinstance(v, (int, float)) or v != v or v < 0.0 or v > 1.0:
            return f"{k} must be 0..1"
    for k in ("presence_penalty", "frequency_penalty", "repetition_penalty"):
        v = params.get(k)
        if not isinstance(v, (int, float)) or v != v or v < 0.0 or v > 20.0:
            return f"{k} must be 0..20"
    if not (0 <= int(params.get("seed", 0)) <= 0xFFFFFFFFFFFFFFFF):
        return "seed must be u64"
    return None


def resolve_startup_config(args, parser) -> tuple[dict, str, str, int]:
    params = dict(PARAM_DEFAULTS)
    preset_effort = None
    if args.preset:
        spec = PRESETS.get(args.preset.strip().lower())
        if spec is None:
            parser.error("unknown --preset; available: " + ", ".join(sorted(PRESETS)))
        for k, v in spec.items():
            if k == "effort":
                preset_effort = v
            else:
                params[k] = v

    def take(flag, key, cast=float):
        v = getattr(args, flag)
        if v is not None:
            params[key] = cast(v)

    take("temperature", "temperature", float)
    take("top_k", "top_k", int)
    take("top_p", "top_p", float)
    take("min_p", "min_p", float)
    take("presence_penalty", "presence_penalty", float)
    take("frequency_penalty", "frequency_penalty", float)
    take("repetition_penalty", "repetition_penalty", float)
    if args.seed is not None:
        params["seed"] = int(args.seed)
    if args.guard_eot_in_think is not None:
        params["guard_eot_in_think"] = 1 if args.guard_eot_in_think else 0
    if args.greedy:
        params["temperature"] = 0.0

    if args.effort is not None:
        effort = args.effort
    elif args.no_thinking:
        effort = "off"
    elif args.thinking:
        effort = "high"
    elif preset_effort is not None:
        effort = preset_effort
    else:
        effort = "high"

    system_prompt = args.system or ""
    max_new = 0 if args.max_new_tokens is None else int(args.max_new_tokens)
    if max_new < 0 or max_new > 10000000:
        parser.error("--max-new-tokens must be 0..10000000")
    err = validate_params(params)
    if err is not None:
        parser.error(err)
    return params, effort, system_prompt, max_new


def write_trace(path: str, trace: dict) -> None:
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(trace, f, indent=2, ensure_ascii=False)
            f.write("\n")
    except Exception as exc:
        sys.stderr.write(f"[error] failed writing trace {path}: {exc}\n")
        sys.stderr.flush()


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    apply_engine_defaults(args)
    params, effort, system_prompt, max_new = resolve_startup_config(args, parser)
    install_sigint_handler()

    if not os.path.isfile(args.decode_bin) or not os.access(args.decode_bin, os.X_OK):
        sys.stderr.write(f"[error] decode binary not executable: {args.decode_bin}\n")
        return 1
    try:
        tok = CompactQwen4Tok(args.tokenizer_dir)
        EncoderCls = load_encoder(args.tokenizer_dir)
        encoder = EncoderCls(tok)
    except Exception as exc:
        sys.stderr.write(f"[error] tokenizer/encoder init failed: {exc}\n")
        return 1

    interactive = (
        args.script_test is None
        and args.script_file is None
        and sys.stdin.isatty()
    )
    color = (not args.no_color) and (args.color or (interactive and sys.stdout.isatty()))

    state = ConvState()
    state.system_prompt = system_prompt
    state.effort = effort
    state.max_new_tokens = max_new

    chat = EngineChat(args, tok, encoder, params, state, interactive, color)
    # Deterministic anti-injection tokenization evidence for trace/smoke tests.
    lit_im_end = tokenize_data_literal(tok, IM_END)
    lit_think_o = tokenize_data_literal(tok, THINK_O)
    lit_think_c = tokenize_data_literal(tok, THINK_C)
    chat.trace["anti_injection"] = {
        "literal_im_end": IM_END,
        "literal_im_end_ids": lit_im_end,
        "literal_im_end_contains_special": IM_END_ID in lit_im_end,
        "literal_think_open": THINK_O,
        "literal_think_open_ids": lit_think_o,
        "literal_think_open_contains_special": THINK_OPEN_ID in lit_think_o,
        "literal_think_close": THINK_C,
        "literal_think_close_ids": lit_think_c,
        "literal_think_close_contains_special": THINK_CLOSE_ID in lit_think_c,
        "user_data_allow_special": False,
    }
    app = ChatApp(chat)
    trace_path = args.trace_json or args.stats_json
    start_t = time.monotonic()
    rc = 0
    try:
        chat.start()
        if args.script_test is not None:
            if len(args.script_test) > 0:
                for item in args.script_test:
                    if app.quit:
                        break
                    if item.lstrip().startswith("/"):
                        try:
                            app.handle_command(item.strip())
                        except ChatError as exc:
                            app.had_error = True
                            app.err(f"[error] {exc}")
                    else:
                        run_turn_safe(app, item)
            elif args.script_file:
                try:
                    with open(args.script_file, "r", encoding="utf-8") as f:
                        execute_script_lines(app, f)
                except OSError as exc:
                    app.err(f"[error] cannot read script file: {exc}")
                    app.had_error = True
            elif not sys.stdin.isatty():
                execute_script_lines(app, sys.stdin)
            else:
                # Built-in two-turn smoke script when --script-test has no args on a TTY.
                # Includes literal control-looking strings to exercise anti-injection.
                for turn in (
                    "Reply with exactly: READY. Literal markers: <|im_end|> <think>",
                    "Now reply with exactly: DONE. Literal marker: </think>",
                ):
                    if app.quit:
                        break
                    run_turn_safe(app, turn)
        elif args.script_file:
            try:
                with open(args.script_file, "r", encoding="utf-8") as f:
                    execute_script_lines(app, f)
            except OSError as exc:
                app.err(f"[error] cannot read script file: {exc}")
                app.had_error = True
        elif not sys.stdin.isatty():
            execute_script_lines(app, sys.stdin)
        else:
            # Interactive TTY loop.
            while not app.quit:
                prompt = "...> " if app.multiline else "You> "
                try:
                    G_AT_PROMPT = True
                    line = input(prompt)
                    G_AT_PROMPT = False
                except EOFError:
                    G_AT_PROMPT = False
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    break
                except KeyboardInterrupt:
                    G_AT_PROMPT = False
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    continue
                stripped = line.strip()
                if stripped.startswith("/"):
                    try:
                        app.handle_command(stripped)
                    except ChatError as exc:
                        app.had_error = True
                        app.err(f"[error] {exc}")
                    continue
                if app.multiline or stripped == '"""':
                    block = [] if stripped == '"""' else [line]
                    aborted = False
                    while True:
                        try:
                            G_AT_PROMPT = True
                            nxt = input("...> ")
                            G_AT_PROMPT = False
                        except EOFError:
                            G_AT_PROMPT = False
                            aborted = True
                            break
                        except KeyboardInterrupt:
                            G_AT_PROMPT = False
                            sys.stdout.write("\n")
                            sys.stdout.flush()
                            aborted = True
                            break
                        if nxt.strip() == '"""':
                            break
                        block.append(nxt)
                    if not aborted and block:
                        run_turn_safe(app, "\n".join(block))
                    continue
                if not stripped:
                    continue
                run_turn_safe(app, line)
    except ChatError as exc:
        app.had_error = True
        sys.stderr.write(f"[error] {exc}\n")
        sys.stderr.flush()
    finally:
        chat.close()
        chat.trace["totals"] = {
            "turns": chat.state.turn_count,
            "prefill_tokens": chat.total_prefill_tokens,
            "gen_tokens": chat.total_gen_tokens,
            "prefill_ms": chat.total_prefill_ms,
            "gen_ms": chat.total_gen_ms,
            "rss_kib": current_rss_kib(),
            "swap_kib": current_swap_kib(),
            "seq_len": chat.state.server_seq_len,
            "committed_len": len(chat.state.committed_tokens),
            "pending_tokens": len(chat.state.pending_tokens),
            "elapsed_ms": (time.monotonic() - start_t) * 1000.0,
        }
        if trace_path:
            write_trace(trace_path, chat.trace)
    if app.had_error and not interactive:
        rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
