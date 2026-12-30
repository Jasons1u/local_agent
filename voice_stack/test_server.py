"""Unit tests for voice_stack/server.py using a fake TTS engine (no HF token needed)."""
from __future__ import annotations

import io
import threading
import time
import unittest
import wave

from fastapi.testclient import TestClient
import numpy as np

from server import create_app


class FakeTTS:
    sample_rate = 24000
    SPEAKERS = ("amelia", "oscar")

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls: list[tuple[str, str | None]] = []
        self._active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def infer(self, text: str, speaker: str | None = None) -> np.ndarray:
        with self._guard:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            self.calls.append((text, speaker))
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            # 0.1s sine tone at 440 Hz
            t = np.linspace(0, 0.1, int(self.sample_rate * 0.1), endpoint=False, dtype=np.float32)
            return 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        finally:
            with self._guard:
                self._active -= 1


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeTTS()
        self.client = TestClient(create_app(engine=self.fake, max_input_chars=50))

    def test_health(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["model_loaded"])

    def test_voices_shape_matches_open_webui(self) -> None:
        r = self.client.get("/v1/audio/voices")
        self.assertEqual(r.status_code, 200)
        voices = r.json()["voices"]
        self.assertEqual(
            voices,
            [{"id": "amelia", "name": "Amelia"}, {"id": "oscar", "name": "Oscar"}],
        )

    def test_speech_returns_valid_wav(self) -> None:
        r = self.client.post(
            "/v1/audio/speech",
            json={"model": "neutts-mini-1", "voice": "amelia", "input": "Hello world."},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "audio/wav")
        with wave.open(io.BytesIO(r.content), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertGreater(wf.getnframes(), 0)
        self.assertEqual(self.fake.calls, [("Hello world.", "amelia")])

    def test_rejects_empty_oversized_and_unknown_voice(self) -> None:
        self.assertEqual(
            self.client.post("/v1/audio/speech", json={"input": "   "}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/v1/audio/speech", json={"input": "x" * 51}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/v1/audio/speech", json={"voice": "nonexistent", "input": "hi"}
            ).status_code,
            400,
        )

    def test_strips_thinking_blocks_before_synthesis(self) -> None:
        r = self.client.post(
            "/v1/audio/speech",
            json={
                "voice": "amelia",
                "input": "<think>secret plan</think> Hello there.",
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.fake.calls[-1], ("Hello there.", "amelia"))

        r2 = self.client.post(
            "/v1/audio/speech",
            json={
                "voice": "amelia",
                "input": '<details type="reasoning"><summary>Thought</summary>hmm</details> Done.',
            },
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(self.fake.calls[-1], ("Done.", "amelia"))

        r3 = self.client.post(
            "/v1/audio/speech",
            json={"voice": "amelia", "input": "<think>only reasoning</think>"},
        )
        self.assertEqual(r3.status_code, 400)

    def test_serializes_concurrent_requests(self) -> None:
        fake = FakeTTS(delay_s=0.05)
        client = TestClient(create_app(engine=fake))
        results: list[int] = []

        def call_once(idx: int) -> None:
            r = client.post("/v1/audio/speech", json={"voice": "amelia", "input": f"hi {idx}"})
            results.append(r.status_code)

        t1 = threading.Thread(target=call_once, args=(1,))
        t2 = threading.Thread(target=call_once, args=(2,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(results, [200, 200])
        self.assertEqual(fake.max_active, 1)


if __name__ == "__main__":
    unittest.main()
