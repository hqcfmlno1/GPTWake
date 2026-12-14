"""Run the installed package through CPU inference for every bundled model on a reference window."""

from __future__ import annotations

import wave
from importlib import resources
from pathlib import Path

import numpy as np

from gptwake.engine import WakeWordEngine
from gptwake.model_release import MODELS, SAMPLE_RATE, WINDOW_SAMPLES, load_bundle


def main() -> None:
    assert resources.files("gptwake").joinpath("web", "index.html").is_file()
    with wave.open(str(Path("tests/fixtures/background.wav")), "rb") as fixture:
        assert fixture.getparams()[:4] == (1, 2, SAMPLE_RATE, WINDOW_SAMPLES)
        pcm = fixture.readframes(WINDOW_SAMPLES)
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    for model in MODELS:
        metadata = load_bundle(model=model)
        engine = WakeWordEngine(model=model)
        assert engine.threshold == metadata["threshold_probability"]
        score = engine.score_window(audio)
        assert np.isfinite(score) and 0.0 <= score <= 1.0
        print(f"CPU smoke passed for {metadata['tag']}: score={score:.6f}")
        del engine


if __name__ == "__main__":
    main()
