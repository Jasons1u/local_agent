"""Benchmark NeuTTS Mini 1 on 3 sentences (RAM, time-to-first-audio, RTF, WAV outputs)."""
from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf

SENTENCES = [
    "Okay, got it.",
    "Basalt runs Qwen4 at thirty-two thousand tokens of context on one slot.",
    "Here is a quick summary: your local search is listening on loopback port eight eight eight eight, and speech runs on the CPU to leave GPU memory free.",
]


def rss_mb() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def main() -> None:
    from neutts import NeuTTSMini

    model_dir = os.environ.get("NEUTTS_MODEL_DIR", "").strip() or "neuphonic/neutts-mini-1"
    voice = os.environ.get("TTS_DEFAULT_VOICE", "amelia")
    out_dir = Path(__file__).parent / "bench_out"
    out_dir.mkdir(exist_ok=True)

    rss_before = rss_mb()
    t0 = time.perf_counter()
    tts = NeuTTSMini(
        backbone_repo=model_dir,
        language="en",
        neural_engine="off",
        watermark=False,
        telemetry=False,
    )
    load_s = time.perf_counter() - t0
    rss_after = rss_mb()
    print(f"model={model_dir} voice={voice} load_s={load_s:.2f} rss_before_mb={rss_before:.1f} rss_after_mb={rss_after:.1f}")

    for idx, text in enumerate(SENTENCES, 1):
        t_start = time.perf_counter()
        ttfa_s = None
        chunks = []
        for chunk in tts.infer_stream(text, speaker=voice):
            if ttfa_s is None:
                ttfa_s = time.perf_counter() - t_start
            chunks.append(chunk)
        total_s = time.perf_counter() - t_start
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        dur_s = len(audio) / float(tts.sample_rate) if len(audio) else 0.0
        rtf = (total_s / dur_s) if dur_s > 0 else 0.0
        out_path = out_dir / f"sample_{idx}.wav"
        sf.write(out_path, audio, tts.sample_rate)
        print(
            f"[{idx}] chars={len(text)} dur_s={dur_s:.2f} ttfa_s={ttfa_s or 0:.3f} "
            f"total_s={total_s:.2f} rtf={rtf:.3f} rss_mb={rss_mb():.1f} -> {out_path}"
        )


if __name__ == "__main__":
    main()
