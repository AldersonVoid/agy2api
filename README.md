# agy2api

**OpenAI & Anthropic dual-compatible HTTP API bridge for Google Antigravity CLI (`agy`)**, powered by a persistent warm `agy acp` JSON-RPC 2.0 daemon.

Built for drop-in compatibility with **Claude Code**, **OpenAI SDK**, **Anthropic SDK**, **Open WebUI**, **Hermes**, **OpenClaw**, **Rakazo**, **Cline**, **Roo Code**, **n8n**, and **LangChain**.

## Features

- **Persistent Warm ACP Daemon (`agy acp`)** — Eliminates per-request CLI cold starts (~3x faster TTFT) with multiplexed concurrent sessions and auto-recovery.
- **OpenAI-Compatible API (`/v1/...`)**
  - `GET /v1/models` & `GET /v1/models/{id}` — Live model discovery from `agy`
  - `POST /v1/chat/completions` — Real-time SSE streaming, `stream_options.include_usage`, parallel `tool_calls`, `json_object` / `json_schema`, vision/PDF/audio inputs
  - `POST /v1/completions` — Legacy text completions
  - `POST /v1/responses` — OpenAI Responses API compatibility
  - `POST /v1/images/generations` & `POST /v1/images/edits` — Image generation & editing via `agy`'s native image generator
  - `POST /v1/embeddings` — Local lazy-loaded ONNX embeddings (`fastembed`, auto-unloads when idle to save RAM)
  - `POST /v1/audio/speech` — Neural TTS (`edge-tts` with OpenAI voice mapping & automatic multilingual/Bengali voice switching)
  - `POST /v1/audio/transcriptions` & `/v1/audio/translations` — Whisper-compatible STT powered by `agy` multimodal audio reading
- **Anthropic-Compatible API (`/v1/messages`)**
  - `POST /v1/messages` & `POST /v1/messages/count_tokens` — Full Anthropic SSE lifecycle (`message_start`, `content_block_*`, `input_json_delta`, `message_delta`, `message_stop`)
  - Claude Code compatible model exposure (`claude-agy-*` auto-mapping for Anthropic clients so every model appears cleanly without `1M` duplication)
  - Ultra-compact tool schema serialization to handle large 80KB+ Claude Code tool payloads without truncation
- **Multi-Turn 1M Context Retention (ACP Session Continuation Cache)**
  - Automatically reuses the active ACP session across multi-turn agent loops, sending only the new turn delta so long 30–100+ turn sessions never lose context.
- **Zero-Persistence Ephemeral Storage**
  - Runs `agy acp` with an isolated `--app-data-dir` (symlinking only auth/config/binaries) and immediately purges closed/expired session files so API traffic never pollutes your personal `agy` CLI history.
- **Automatic Model Fallback & Retry**
  - Seamlessly retries on backup models if a model fails before emitting tokens.
- **Native `agy` Power Endpoints**
  - `POST /v1/web/search` — Live web search with structured summary & citations
  - `POST /v1/agy/agent` — Autonomous `agy` agent turn (coding, shell, files, skills, MCP)
  - `POST /v1/agy/browser` — Browser automation + optional screenshot capture
  - `GET /v1/agy/capabilities` — Live models, skills, MCP servers, plugins, and daemon health

## Quick Start

### Prerequisites
- Linux/macOS with Python 3.11+
- [Google Antigravity CLI (`agy`)](https://antigravity.google) installed and logged in

### Installation

```bash
git clone https://github.com/AldersonVoid/agy2api.git /opt/agy2api
cd /opt/agy2api

cp .env.example .env
# Edit .env and set a strong AGY2API_API_KEYS value

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run locally
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8085
```

### Production Deployment (systemd + Nginx)

Example configs are provided in `deploy/`:
- `deploy/agy2api.service.example` — main systemd service
- `deploy/agy2api-cleanup.service.example` & `.timer.example` — daily cleanup for generated images, uploads, and stale ephemeral session files
- `deploy/nginx.conf.example` — Nginx reverse proxy with SSE streaming (`proxy_buffering off`)

## Usage Examples

### OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://your-domain.example.com/v1",
    api_key="sk-agy-your-key",
)

stream = client.chat.completions.create(
    model="gemini-4-neon-medium",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### Claude Code / Anthropic SDK
```bash
export ANTHROPIC_BASE_URL="https://your-domain.example.com"
export ANTHROPIC_API_KEY="sk-agy-your-key"
claude
```

### Image Generation
```bash
curl -X POST https://your-domain.example.com/v1/images/generations \
  -H "Authorization: Bearer sk-agy-your-key" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Minimalist geometric blue cube on white background","size":"1024x1024"}'
```

### Embeddings & Audio (TTS / STT)
```bash
# Embeddings
curl -X POST https://your-domain.example.com/v1/embeddings \
  -H "Authorization: Bearer sk-agy-your-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"text-embedding-3-small","input":"Hello world"}'

# Text-to-Speech
curl -X POST https://your-domain.example.com/v1/audio/speech \
  -H "Authorization: Bearer sk-agy-your-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","voice":"alloy","input":"Hello from agy2api"}' \
  --output speech.mp3

# Speech-to-Text
curl -X POST https://your-domain.example.com/v1/audio/transcriptions \
  -H "Authorization: Bearer sk-agy-your-key" \
  -F "file=@speech.mp3" \
  -F "model=whisper-1"
```

## License

MIT — see [LICENSE](LICENSE).
