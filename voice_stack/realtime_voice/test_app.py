"""Unit tests for voice_stack/realtime_voice/app.py (no GPU/network/HF needed)."""
from __future__ import annotations

import json
import struct
import threading
import unittest

from fastapi.testclient import TestClient
import numpy as np

from app import clean_for_speech, create_app, float_to_pcm16_bytes, pop_speakable_chunk


class FakeSTT:
    def transcribe(self, pcm16_16k: bytes) -> str:
        return "Hello local voice." if pcm16_16k else ""


class FakeTTS:
    sample_rate = 24000
    speakers = ("amelia", "oscar")

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def stream(self, text: str, voice: str, cancel: threading.Event):
        self.calls.append((text, voice))
        if cancel.is_set():
            return
        yield float_to_pcm16_bytes(np.zeros(240, dtype=np.float32))


def fake_llm_stream(messages, cancel):
    yield "Hi there! "
    if not cancel.is_set():
        yield "How can I help?"


class RealtimeVoiceTests(unittest.TestCase):
    def test_clean_for_speech(self) -> None:
        self.assertEqual(clean_for_speech("<think>plan</think> **Hello** `world`!"), "Hello world!")
        self.assertEqual(clean_for_speech("Answer.<think>unclosed"), "Answer.")

    def test_pop_speakable_chunk(self) -> None:
        chunk, rest = pop_speakable_chunk("Hello world. Next one", final=False)
        self.assertEqual(chunk, "Hello world.")
        self.assertEqual(rest, "Next one")
        tail, rest2 = pop_speakable_chunk(rest, final=True)
        self.assertEqual(tail, "Next one")
        self.assertEqual(rest2, "")

    def test_websocket_full_turn(self) -> None:
        tts = FakeTTS()
        client = TestClient(create_app(stt=FakeSTT(), tts=tts, llm_stream=fake_llm_stream))
        with client.websocket_connect("/ws") as ws:
            ready = json.loads(ws.receive_text())
            self.assertEqual(ready["type"], "ready")
            self.assertEqual(ready["voice"], "amelia")

            # Send 0.2s fake PCM + end_of_speech
            ws.send_bytes(b"\x01\x00" * 3200)
            ws.send_text(json.dumps({"type": "end_of_speech"}))

            seen_types = []
            pcm_frames = 0
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    tid = struct.unpack("<I", msg["bytes"][:4])[0]
                    self.assertEqual(tid, 1)
                    pcm_frames += 1
                else:
                    data = json.loads(msg["text"])
                    seen_types.append(data["type"])
                    if data["type"] == "turn_end":
                        break

            self.assertIn("user_transcript", seen_types)
            self.assertIn("assistant_delta", seen_types)
            self.assertIn("metrics", seen_types)
            self.assertGreaterEqual(pcm_frames, 1)
            self.assertEqual(tts.calls, [("Hi there!", "amelia"), ("How can I help?", "amelia")])


if __name__ == "__main__":
    unittest.main()
