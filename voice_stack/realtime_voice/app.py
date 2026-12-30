"""Minimal real-time streaming voice server (Whisper small.en -> Basalt SSE -> NeuTTS Mini 1 stream).

Runs on 127.0.0.1:8001 with zero PyTorch and zero extra GPU VRAM.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Callable, Iterator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import httpx
import numpy as np

HOST = os.environ.get("VOICE_HOST", "127.0.0.1")
PORT = int(os.environ.get("VOICE_PORT", "8001"))
BASALT_URL = os.environ.get("BASALT_URL", "http://127.0.0.1:8080/v1/chat/completions")
BASALT_MODEL = os.environ.get("BASALT_MODEL", "Qwen4-35B-A3B-Uncensored-STQ-3.000bpw-16GB")
DEFAULT_VOICE = os.environ.get("TTS_DEFAULT_VOICE", "amelia")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small.en")
NEUTTS_SOURCE = os.environ.get("NEUTTS_MODEL_DIR", "").strip() or "neuphonic/neutts-mini-1"

SAMPLE_RATE_IN = 16000
MAX_UTTERANCE_BYTES = SAMPLE_RATE_IN * 2 * 30
MAX_HISTORY = 16  # 8 user/assistant pairs
SYSTEM_PROMPT = (
    "You are a fast, friendly local voice assistant in a real-time spoken conversation. "
    "Reply in 1 to 2 short, natural spoken sentences. Never use Markdown, bullets, code, "
    "or emojis. Answer directly without thinking aloud."
)

_THINK_CLOSED_RX = re.compile(r"<(?:think|thought|reasoning)\b[^>]*>.*?</(?:think|thought|reasoning)>", re.S | re.I)
_THINK_OPEN_RX = re.compile(r"<(?:think|thought|reasoning)\b[^>]*>.*$", re.S | re.I)
_SENTENCE_RX = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_RX = re.compile(r"(?<=[,;:])\s+")


def clean_for_speech(text: str) -> str:
    s = _THINK_OPEN_RX.sub("", _THINK_CLOSED_RX.sub("", text))
    return re.sub(r"\s+", " ", re.sub(r"[`*_#>]+", "", s)).strip()


def pop_speakable_chunk(buf: str, final: bool = False, min_clause: int = 42) -> tuple[str | None, str]:
    if not buf:
        return None, ""
    m = _SENTENCE_RX.search(buf)
    if m and m.start() > 0:
        return clean_for_speech(buf[: m.end()]) or None, buf[m.end() :]
    if len(buf) >= min_clause and (cm := _CLAUSE_RX.search(buf, pos=min_clause // 2)):
        return clean_for_speech(buf[: cm.end()]) or None, buf[cm.end() :]
    if final:
        return clean_for_speech(buf) or None, ""
    return None, buf


def float_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes() if arr.size else b""


class DefaultSTT:
    def __init__(self, model_name: str = WHISPER_MODEL) -> None:
        from faster_whisper import WhisperModel
        self._model = WhisperModel(model_name, device="cpu", compute_type="int8")

    def transcribe(self, pcm16_16k: bytes) -> str:
        audio = np.frombuffer(pcm16_16k, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size < SAMPLE_RATE_IN // 5:
            return ""
        peak = float(np.max(np.abs(audio)))
        if 0.02 < peak < 0.7:
            audio = audio * min(8.0, 0.85 / peak)
        segs, _ = self._model.transcribe(
            audio, language="en", beam_size=3, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segs if s.text.strip())


class DefaultTTS:
    def __init__(self, source: str = NEUTTS_SOURCE) -> None:
        from neutts import NeuTTSMini
        self._tts = NeuTTSMini(
            backbone_repo=source, language="en", neural_engine="off",
            watermark=False, telemetry=False,
        )
        self.sample_rate = self._tts.sample_rate
        self.speakers = tuple(self._tts.SPEAKERS)
        self._lock = threading.Lock()

    def stream(self, text: str, voice: str, cancel: threading.Event) -> Iterator[bytes]:
        with self._lock:
            if cancel.is_set():
                return
            gen = self._tts.infer_stream(text, speaker=voice)
            try:
                for chunk in gen:
                    if cancel.is_set():
                        break
                    if pcm := float_to_pcm16_bytes(chunk):
                        yield pcm
            finally:
                gen.close()


def default_llm_stream(messages: list[dict[str, str]], cancel: threading.Event) -> Iterator[str]:
    payload = {
        "model": BASALT_MODEL, "messages": messages, "stream": True,
        "reasoning_effort": "none", "temperature": 0.6, "max_tokens": 180,
    }
    timeout = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
    with httpx.Client(timeout=timeout) as client, client.stream("POST", BASALT_URL, json=payload) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if cancel.is_set():
                break
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                break
            try:
                choices = json.loads(raw).get("choices") or []
            except ValueError:
                continue
            tok = choices[0].get("delta", {}).get("content") if choices else None
            if tok:
                yield tok


def create_app(
    stt: Any = None,
    tts: Any = None,
    llm_stream: Callable[[list[dict[str, str]], threading.Event], Iterator[str]] | None = None,
    default_voice: str = DEFAULT_VOICE,
) -> FastAPI:
    state: dict[str, Any] = {"stt": stt, "tts": tts}
    stream_llm = llm_stream or default_llm_stream
    html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state["stt"] = state["stt"] or DefaultSTT()
        state["tts"] = state["tts"] or DefaultTTS()
        yield

    app = FastAPI(title="Local Realtime Voice", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(html)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "stt_loaded": state["stt"] is not None, "tts_loaded": state["tts"] is not None, "default_voice": default_voice}

    @app.websocket("/ws")
    async def voice_ws(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        stt_eng, tts_eng = state["stt"], state["tts"]
        voices = list(tts_eng.speakers)
        voice = default_voice if default_voice in voices else voices[0]
        pcm_buf, history, turn_id = bytearray(), [], 0
        active_cancel: threading.Event | None = None
        active_task: asyncio.Task | None = None
        send_lock = asyncio.Lock()

        async def send_json(data: dict[str, Any]) -> None:
            async with send_lock:
                await ws.send_text(json.dumps(data))

        async def send_pcm(tid: int, pcm: bytes) -> None:
            async with send_lock:
                await ws.send_bytes(struct.pack("<I", tid) + pcm)

        def emit_threadsafe(data: dict[str, Any]) -> None:
            try:
                asyncio.run_coroutine_threadsafe(send_json(data), loop)
            except RuntimeError:
                pass

        async def cancel_active() -> None:
            nonlocal active_cancel, active_task
            if active_cancel:
                active_cancel.set()
            if active_task and not active_task.done():
                active_task.cancel()
                try:
                    await active_task
                except (asyncio.CancelledError, Exception):
                    pass
            active_task = active_cancel = None

        async def run_turn(tid: int, cancel: threading.Event, raw_pcm: bytes | None, typed: str | None) -> None:
            t_turn = time.perf_counter()
            llm_ttft_ms = tts_ttfa_ms = None
            stt_ms = 0
            try:
                await send_json({"type": "turn_start", "turn_id": tid})
                if typed is not None:
                    user_text = typed.strip()
                else:
                    t_stt = time.perf_counter()
                    user_text = await loop.run_in_executor(None, stt_eng.transcribe, raw_pcm or b"")
                    stt_ms = int((time.perf_counter() - t_stt) * 1000)

                if cancel.is_set() or not user_text:
                    await send_json({"type": "turn_end", "turn_id": tid, "interrupted": cancel.is_set()})
                    return

                await send_json({"type": "user_transcript", "turn_id": tid, "text": user_text, "stt_ms": stt_ms})
                print(f"[voice] turn={tid} stt_ms={stt_ms} heard={user_text!r}", flush=True)

                messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history[-MAX_HISTORY:], {"role": "user", "content": user_text}]
                sentence_q: asyncio.Queue[str | None] = asyncio.Queue()
                reply_parts: list[str] = []

                def llm_worker() -> None:
                    nonlocal llm_ttft_ms
                    t_llm, buf = time.perf_counter(), ""
                    try:
                        for tok in stream_llm(messages, cancel):
                            if cancel.is_set():
                                break
                            if llm_ttft_ms is None:
                                llm_ttft_ms = int((time.perf_counter() - t_llm) * 1000)
                            reply_parts.append(tok)
                            buf += tok
                            emit_threadsafe({"type": "assistant_delta", "turn_id": tid, "text": tok})
                            while (item := pop_speakable_chunk(buf))[0]:
                                chunk, buf = item
                                loop.call_soon_threadsafe(sentence_q.put_nowait, chunk)
                        if not cancel.is_set() and (tail := pop_speakable_chunk(buf, final=True)[0]):
                            loop.call_soon_threadsafe(sentence_q.put_nowait, tail)
                    except Exception as exc:
                        if not cancel.is_set():
                            emit_threadsafe({"type": "error", "message": f"LLM error: {exc}"})
                    finally:
                        loop.call_soon_threadsafe(sentence_q.put_nowait, None)

                async def tts_worker() -> None:
                    nonlocal tts_ttfa_ms
                    while not cancel.is_set() and (sent := await sentence_q.get()) is not None:
                        t_tts = time.perf_counter()
                        chunk_q: asyncio.Queue[bytes | None] = asyncio.Queue()

                        def synth(s: str) -> None:
                            try:
                                for pcm in tts_eng.stream(s, voice, cancel):
                                    if cancel.is_set():
                                        break
                                    loop.call_soon_threadsafe(chunk_q.put_nowait, pcm)
                            finally:
                                loop.call_soon_threadsafe(chunk_q.put_nowait, None)

                        fut = loop.run_in_executor(None, synth, sent)
                        while not cancel.is_set() and (pcm := await chunk_q.get()) is not None:
                            if tts_ttfa_ms is None:
                                tts_ttfa_ms = int((time.perf_counter() - t_tts) * 1000)
                            await send_pcm(tid, pcm)
                        await fut

                await asyncio.gather(loop.run_in_executor(None, llm_worker), tts_worker())

                reply = clean_for_speech("".join(reply_parts))
                if not cancel.is_set() and reply:
                    history.extend([{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}])
                    del history[:-MAX_HISTORY]

                await send_json({
                    "type": "metrics", "turn_id": tid, "stt_ms": stt_ms,
                    "llm_ttft_ms": llm_ttft_ms, "tts_ttfa_ms": tts_ttfa_ms,
                    "total_ms": int((time.perf_counter() - t_turn) * 1000),
                })
                await send_json({"type": "turn_end", "turn_id": tid, "interrupted": cancel.is_set()})
            except asyncio.CancelledError:
                cancel.set()
            except Exception as exc:
                if not cancel.is_set():
                    await send_json({"type": "error", "message": str(exc)})
                    await send_json({"type": "turn_end", "turn_id": tid, "interrupted": True})

        async def start_turn(raw_pcm: bytes | None, typed: str | None) -> None:
            nonlocal turn_id, active_cancel, active_task
            await cancel_active()
            turn_id += 1
            active_cancel = threading.Event()
            active_task = asyncio.create_task(run_turn(turn_id, active_cancel, raw_pcm, typed))

        await send_json({"type": "ready", "voices": voices, "voice": voice})
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if len(pcm_buf) < MAX_UTTERANCE_BYTES:
                        pcm_buf.extend(msg["bytes"])
                    continue
                try:
                    data = json.loads(msg.get("text") or "")
                except ValueError:
                    continue
                mtype = data.get("type")
                if mtype == "config":
                    v = str(data.get("voice") or "").strip().lower()
                    if v in voices:
                        voice = v
                        print(f"[voice] voice={voice}", flush=True)
                        await send_json({"type": "config_ok", "voice": voice})
                    else:
                        await send_json({"type": "error", "message": f"Unknown voice: {v}"})
                elif mtype == "interrupt":
                    print(f"[voice] interrupt (active_turn={turn_id})", flush=True)
                    await cancel_active()
                    pcm_buf.clear()
                elif mtype == "reset":
                    await cancel_active()
                    pcm_buf.clear()
                    history.clear()
                    await send_json({"type": "reset_ok"})
                elif mtype == "end_of_speech" and pcm_buf:
                    captured = bytes(pcm_buf)
                    pcm_buf.clear()
                    await start_turn(captured, None)
                elif mtype == "text" and (t := str(data.get("text") or "").strip()):
                    await start_turn(None, t)
        except WebSocketDisconnect:
            pass
        finally:
            await cancel_active()

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
