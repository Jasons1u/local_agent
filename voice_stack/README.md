# Local Voice & Web Stack (`local_agent/voice_stack`)

Runs alongside [start_qwen4.sh](file:///home/lab/projects/basalt_ada/start_qwen4.sh) (`127.0.0.1:8080/v1`, single slot, `ctx=32768`).
All services bind strictly to **`127.0.0.1`**.

## Active Services

| Service | Local | Tailscale (tailnet only) | Runtime | Version |
| --- | --- | --- | --- | --- |
| Basalt (`Qwen4-35B-A3B`) | `127.0.0.1:8080` | — | `start_qwen4.sh` | `basalt 0.11.0` |
| Open WebUI | `127.0.0.1:3000` | `https://burdickxps.tailc7dd47.ts.net` | Docker (`network_mode: host`) | `ghcr.io/open-webui/open-webui:v0.14.3` |
| SearXNG | `127.0.0.1:8888` | — | Docker (`network_mode: host`) | `searxng/searxng:2026.12.26-34c191342` |
| Realtime Voice (`realtime_voice/app.py`) | `127.0.0.1:8001` | `https://burdickxps.tailc7dd47.ts.net:8443` | Host `uv` venv (`.venv`, no PyTorch) | `faster-whisper 1.2.1` (`small.en` `int8`) + `neutts==2.0.1` |

*Optional / stopped:* `server.py` (`127.0.0.1:8000`) provides OpenAI-compatible TTS (`POST /v1/audio/speech`, `GET /v1/audio/voices`) only if you want Open WebUI's built-in Read Aloud speaker button.

## Start / Stop

```bash
# Open WebUI + SearXNG (keeps open-webui-data volume on down)
docker compose -f voice_stack/docker-compose.yml up -d
docker compose -f voice_stack/docker-compose.yml down

# Standalone real-time streaming voice (Whisper small.en -> Basalt SSE -> NeuTTS Mini 1 stream)
voice_stack/.venv/bin/python voice_stack/realtime_voice/app.py

# Check loopback-only listeners & memory
ss -ltn | grep -E "State|:8080|:3000|:8888|:8001|:8000"
free -h
```

## Tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=voice_stack/realtime_voice voice_stack/.venv/bin/python -m unittest discover -s voice_stack/realtime_voice -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=voice_stack voice_stack/.venv/bin/python -m unittest discover -s voice_stack -p "test_*.py" -v
```

## Current Status

- **Phase 0–2:** Complete. Realtime voice (`:8001`) handles streaming STT (`small.en` `int8`, CPU, ~0.8–1.1s), streaming Basalt (`reasoning_effort: "none"`), streaming NeuTTS Mini 1 (`telemetry=False`, ~35 ms TTFA, 22 voices), voice swapping, and barge-in (with live `mic · noise · thr` readout + sensitivity slider).
- **Phase 3 (Search):**
  - `local-agent`: `export LOCAL_AGENT_SEARCH_URL="http://127.0.0.1:8888/search"` in `~/.bashrc` (verified live).
  - Open WebUI: `web.search.enable = true`, `searxng`, `http://127.0.0.1:8888/search?q=<query>`, `result_count = 3` *(set `concurrent_requests = 3` in Admin Settings if searches ever drop)*.
  - Optional: add a test doc in **Workspace → Knowledge** and create **Voice / Deep Work / Music Practice** personas (share each with `user@local.invalid`).
- **Phase 4 (Next — Visual & Music Plugins):**
  - Test a `.stl` file in Open WebUI's native 3D viewer (chat reply + file browser).
  - Audited **Inline Visualizer v2** (commit `4df045417143484baae0827d10a838e8da0b29f2`) is saved in `voice_stack/audit_visualizer/` (not yet installed). Static import check passed (`re`, `asyncio`, `typing.Literal`, `fastapi.responses.HTMLResponse`, `pydantic.BaseModel/Field`). Skill name: **`visualize`**; markers: `@@@VIZ-START` / `@@@VIZ-END`. Enable `iframe Sandbox Allow Same Origin` **only** on `user@local.invalid` (**Settings → Preferences**) and keep web search **off** in the Music Practice persona.
- **Phase 5 (Deferred):** Zotero `pyzotero` tool + `__event_call__` folder-picker action button.

## Optional Helpers Kept in `voice_stack/`
- `server.py` / `test_server.py`: OpenAI-compatible TTS wrapper on `:8000` (for Open WebUI's Read Aloud button).
- `think_stripper_filter.py`: Optional Open WebUI `Filter` (**Admin Panel → Functions**) to strip `<think>`/`<thought>`/`<reasoning>` blocks from chat payloads.
- `bench_neutts.py`: 3-sentence NeuTTS Mini 1 CPU benchmark.
