#!/usr/bin/env python3
"""Phase 2B Slice 3: Live RX 7600 OpenAI HTTP/1.1 + SSE Smoke Test (-L 2B_LIVE)."""

import argparse
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(port: int, method: str, path: str, body=None, timeout: float = 120.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    data = json.dumps(body).encode("utf-8") if body is not None else None
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw) if raw else {}


def http_sse(port: int, path: str, body: dict, timeout: float = 120.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = json.dumps(body).encode("utf-8")
    conn.request("POST", path, body=data, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"SSE status {resp.status}: {resp.read()}"
    events = []
    saw_done = False
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", errors="replace").strip()
        if not s or not s.startswith("data: "):
            continue
        payload = s[6:]
        if payload == "[DONE]":
            saw_done = True
            break
        events.append(json.loads(payload))
    conn.close()
    return events, saw_done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve-bin", required=True)
    args = ap.parse_args()

    model_path = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dense8_4o6.q4k"
    if not os.path.isfile(model_path):
        print(f"SKIP: missing {model_path}", file=sys.stderr)
        return 77

    port = find_free_port()
    kvc_dir = tempfile.mkdtemp(prefix="qwen4_serve_smoke_", dir="/home/marcos/Downloads/qwen4_store")
    proc = None
    try:
        cmd = [
            args.serve_bin,
            "--mode", "headless-32k",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--kvc-dir", kvc_dir,
            "--allow-cow-dev",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        # 1. Poll /health until ready
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                err_out = proc.stderr.read() if proc.stderr else ""
                print(f"FAIL: qwen4_serve exited early ({proc.returncode}):\n{err_out}", file=sys.stderr)
                return 1
            try:
                st, h = http_json(port, "GET", "/health", timeout=2.0)
                if st == 200 and h.get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        assert ready, "qwen4_serve did not become ready in time"

        st, models = http_json(port, "GET", "/v1/models")
        assert st == 200 and models.get("object") == "list"
        st, settings = http_json(port, "GET", "/v1/qwen4/settings")
        assert st == 200 and settings["generation_defaults"]["enable_thinking"] is True

        # 2. Turn 1: Streaming SSE + include_usage
        t0 = time.monotonic()
        evs1, done1 = http_sse(port, "/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "What is 2 + 2? Answer briefly."}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 64,
        })
        t1 = time.monotonic()
        assert done1, "Turn 1 missing [DONE]"
        assert evs1[0]["choices"][0]["delta"].get("role") == "assistant"
        reasoning1 = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in evs1 if e.get("choices"))
        content1 = "".join(e["choices"][0]["delta"].get("content", "") for e in evs1 if e.get("choices"))
        usage1 = next((e["usage"] for e in evs1 if e.get("usage")), None)
        assert usage1 is not None
        assert len(reasoning1) > 0 or len(content1) > 0
        print(f"[SMOKE] Turn 1: prompt={usage1['prompt_tokens']} comp={usage1['completion_tokens']} "
              f"cached={usage1['prompt_tokens_details']['cached_tokens']} wall={t1-t0:.2f}s")

        # 3. Turn 2: Multi-turn live prefix reuse
        st, r2 = http_json(port, "POST", "/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "What is 2 + 2? Answer briefly."},
                {"role": "assistant", "reasoning_content": reasoning1, "content": content1},
                {"role": "user", "content": "Multiply that by 3."},
            ],
            "stream": False,
            "max_tokens": 32,
        })
        assert st == 200
        cached2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"[SMOKE] Turn 2: prompt={r2['usage']['prompt_tokens']} cached={cached2}")
        assert cached2 > 0, f"Expected live prefix reuse (cached_tokens > 0), got {cached2}"

        # 4. PATCH /v1/qwen4/settings -> reasoning_effort: off -> Turn 3 -> reset
        st, patched = http_json(port, "PATCH", "/v1/qwen4/settings", {
            "generation_defaults": {"reasoning_effort": "off"}
        })
        assert st == 200 and patched["generation_defaults"]["reasoning_effort"] == "off"
        st, r3 = http_json(port, "POST", "/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Say OK."}],
            "stream": False,
            "max_tokens": 16,
        })
        assert st == 200 and r3["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0
        st, reset_s = http_json(port, "POST", "/v1/qwen4/settings/reset")
        assert st == 200 and reset_s["generation_defaults"]["enable_thinking"] is True

        # 5. Tool calling
        st, rtool = http_json(port, "POST", "/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "stream": False,
            "max_tokens": 64,
            "reasoning_effort": "off",
        })
        assert st == 200
        print(f"[SMOKE] Tool call finish_reason={rtool['choices'][0]['finish_reason']}")

        # 6. .kvc v2 save -> session reset -> load
        st, sv = http_json(port, "POST", "/v1/qwen4/kvc/save", {"name": "smoke_ckpt"})
        assert st == 200 and sv["saved"] is True
        saved_len = sv["seq_len"]
        st, rs = http_json(port, "POST", "/v1/qwen4/session/reset")
        assert st == 200 and rs["ctx_pos"] == 0
        st, ld = http_json(port, "POST", "/v1/qwen4/kvc/load", {"name": "smoke_ckpt"})
        assert st == 200 and ld["loaded"] is True and ld["seq_len"] == saved_len
        print(f"[SMOKE] .kvc v2 roundtrip: saved={saved_len} -> reset=0 -> loaded={ld['seq_len']}")

        # 7. Clean SIGTERM shutdown
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=30)
        assert rc == 0, f"Expected exit code 0 on SIGTERM, got {rc}"
        print("[PASS] test_serve_live_smoke (all live RX 7600 checks passed, SIGTERM exit=0)")
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(kvc_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
