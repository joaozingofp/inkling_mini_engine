# Qwen4 Local OpenAI-Compatible Server (`qwen4_serve`) Quickstart

## 1. Launch Commands

For full async SDMA transfer-queue performance on RADV, set `RADV_EXPERIMENTAL=transfer_queue` (or add `radv_enable_transfer_queue=true` to `~/.drirc`).

**Headless 32k (default, fast coding/chat):**
```bash
RADV_EXPERIMENTAL=transfer_queue ./build/qwen4_serve \
  --mode headless-32k --host 127.0.0.1 --port 8080 \
  --kvc-dir /home/marcos/Downloads/qwen4_store/kvc_sessions
```

**Headless 264k (long-context):**
```bash
RADV_EXPERIMENTAL=transfer_queue ./build/qwen4_serve \
  --mode headless-264k --host 127.0.0.1 --port 8080 \
  --kvc-dir /home/marcos/Downloads/qwen4_store/kvc_sessions
```

**Wayland 32k (desktop-friendly, MTP disabled by default):**
```bash
RADV_EXPERIMENTAL=transfer_queue ./build/qwen4_serve \
  --mode wayland-32k --host 127.0.0.1 --port 8080
```

## 2. `curl` Examples

**Streaming SSE Chat:**
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain Gated DeltaNet in 2 sentences."}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

**Live Settings Mutation (`PATCH /v1/qwen4/settings`):**
```bash
curl -X PATCH http://127.0.0.1:8080/v1/qwen4/settings \
  -H 'Content-Type: application/json' \
  -d '{"generation_defaults": {"reasoning_effort": "low"}}'
```

**`.kvc v2` Cartridge Save / Load:**
```bash
curl -X POST http://127.0.0.1:8080/v1/qwen4/kvc/save \
  -H 'Content-Type: application/json' -d '{"name": "project_ctx"}'

curl -X POST http://127.0.0.1:8080/v1/qwen4/kvc/load \
  -H 'Content-Type: application/json' -d '{"name": "project_ctx"}'
```

## 3. OpenCode / OpenAI Python SDK

**`opencode.jsonc` provider snippet:**
```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "qwen4-local": {
      "name": "Qwen4 Local (RX 7600)",
      "env": ["QWEN4_API_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
      },
      "body": {
        "preserve_thinking": true,
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B-A3B",
        },
      },
    },
  },
}
```

**OpenAI Python SDK (with `preserve_thinking: true` for live DeltaNet prefix reuse):**
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Hello!"}],
    extra_body={"preserve_thinking": True},
)
print(resp.choices[0].message.content)
```

## 4. Optional `systemd --user` Unit

```ini
[Unit]
Description=Qwen4-35B-A3B Local OpenAI Server
After=network.target

[Service]
Type=simple
Environment=RADV_EXPERIMENTAL=transfer_queue
ExecStart=/home/marcos/Downloads/inkling_mini_engine/build/qwen4_serve --mode headless-32k --host 127.0.0.1 --port 8080
Restart=on-failure

[Install]
WantedBy=default.target
```
