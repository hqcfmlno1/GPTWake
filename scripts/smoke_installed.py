"""Run the installed package through Whisper CPU inference on a reference window."""

from __future__ import annotations

import wave
from importlib import resources
from pathlib import Path

import numpy as np

from gptwake.config import DEFAULT_THRESHOLD
from gptwake.engine import WakeWordEngine
from gptwake.model_release import SAMPLE_RATE, WINDOW_SAMPLES, load_bundle


def main() -> None:
    metadata = load_bundle()
    assert resources.files("gptwake").joinpath("web", "index.html").is_file()
    with wave.open(str(Path("tests/fixtures/background.wav")), "rb") as fixture:
        assert fixture.getparams()[:4] == (1, 2, SAMPLE_RATE, WINDOW_SAMPLES)
        pcm = fixture.readframes(WINDOW_SAMPLES)
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    engine = WakeWordEngine()
    assert engine.threshold == DEFAULT_THRESHOLD == metadata["threshold_probability"]
    score = engine.score_window(audio)
    assert np.isfinite(score) and 0.0 < score < 1.0
    print(f"CPU smoke passed for {metadata['tag']}: score={score:.6f}")


if __name__ == "__main__":
    main()
