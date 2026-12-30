"""Optional OpenAI-compatible TTS wrapper for NeuTTS Mini 1 (for Open WebUI's Read Aloud button).

Run: voice_stack/.venv/bin/python voice_stack/server.py
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import io
import os
import re
import threading
import wave
from typing import Any, Callable, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
import numpy as np
from pydantic import BaseModel

HOST = os.environ.get("TTS_HOST", "127.0.0.1")
PORT = int(os.environ.get("TTS_PORT", "8000"))
DEFAULT_VOICE = os.environ.get("TTS_DEFAULT_VOICE", "amelia")
MAX_INPUT_CHARS = int(os.environ.get("TTS_MAX_INPUT_CHARS", "1000"))
MODEL_SOURCE = os.environ.get("NEUTTS_MODEL_DIR", "").strip() or "neuphonic/neutts-mini-1"

_DETAILS_RX = re.compile(r'<details\b[^>]*type=["\']reasoning["\'][^>]*>.*?</details>', re.S | re.I)
_THINK_CLOSED_RX = re.compile(r"<(?:think|thought|reasoning)\b[^>]*>.*?</(?:think|thought|reasoning)>", re.S | re.I)
_THINK_OPEN_RX = re.compile(r"<(?:think|thought|reasoning)\b[^>]*>.*$", re.S | re.I)


class TTSEngine(Protocol):
    sample_rate: int
    SPEAKERS: tuple[str, ...]
    def infer(self, text: str, speaker: str | None = None) -> np.ndarray: ...


class SpeechRequest(BaseModel):
    model: str = "neutts-mini-1"
    voice: str = DEFAULT_VOICE
    input: str
    response_format: str | None = "wav"
    speed: float | None = 1.0


def strip_thinking(text: str) -> str:
    s = _THINK_OPEN_RX.sub("", _THINK_CLOSED_RX.sub("", _DETAILS_RX.sub("", text)))
    return re.sub(r"\s+", " ", s).strip()


def pcm_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    arr = np.asarray(audio).reshape(-1)
    pcm = arr.astype("<i2") if arr.dtype == np.int16 else (np.clip(arr.astype(np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _default_loader() -> TTSEngine:
    from neutts import NeuTTSMini
    return NeuTTSMini(
        backbone_repo=MODEL_SOURCE, language=os.environ.get("TTS_LANGUAGE", "en"),
        neural_engine="off", watermark=False, telemetry=False,
    )


def create_app(
    engine: TTSEngine | None = None,
    loader: Callable[[], TTSEngine] | None = None,
    max_input_chars: int = MAX_INPUT_CHARS,
    default_voice: str = DEFAULT_VOICE,
) -> FastAPI:
    state: dict[str, Any] = {"engine": engine}
    lock = threading.Lock()
    load_fn = loader or _default_loader

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None:
            state["engine"] = load_fn()
        yield

    def get_engine() -> TTSEngine:
        if state["engine"] is None:
            with lock:
                state["engine"] = state["engine"] or load_fn()
        return state["engine"]

    app = FastAPI(title="NeuTTS Mini 1 TTS", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": state["engine"] is not None, "default_voice": default_voice, "model_source": MODEL_SOURCE}

    @app.get("/v1/audio/voices")
    def list_voices() -> dict[str, list[dict[str, str]]]:
        return {"voices": [{"id": v, "name": v.title()} for v in get_engine().SPEAKERS]}

    @app.post("/v1/audio/speech")
    def synthesize(req: SpeechRequest) -> Response:
        text = strip_thinking(req.input or "")
        if not text:
            raise HTTPException(400, "input must not be empty")
        if len(text) > max_input_chars:
            raise HTTPException(400, f"input exceeds max length of {max_input_chars} characters (got {len(text)})")
        eng = get_engine()
        voice = (req.voice or default_voice).strip().lower()
        if voice not in eng.SPEAKERS:
            raise HTTPException(400, f"unknown voice '{voice}'. Available: {', '.join(eng.SPEAKERS)}")
        with lock:
            audio = eng.infer(text, speaker=voice)
        return Response(content=pcm_to_wav_bytes(audio, eng.sample_rate), media_type="audio/wav")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
