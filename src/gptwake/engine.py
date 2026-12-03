"""Wake-word detection engine wrapping PyTorch inference and microphone capture."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from importlib import resources
from pathlib import Path

import numpy as np
import sounddevice as sd
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from scipy.signal import resample_poly
from torch import nn
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from gptwake.config import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_CPU_THREADS,
    DEFAULT_THRESHOLD,
    get_cache_dir,
)

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 40_000  # 2.5 seconds at 16 kHz
STRIDE_SECONDS = 0.20
PACKAGED_CHECKPOINT_NAME = "whisper_h70_pilot.pt"


class AttentionHead(nn.Module):
    """Attention-pooling binary classification head on top of WhisperEncoder."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(width, 1)
        self.scorer = nn.Linear(width, 1, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = self.scorer(tokens).softmax(dim=1)
        pooled = torch.bmm(weights.transpose(1, 2), tokens).squeeze(1)
        return self.classifier(pooled)


def _load_checkpoint(model_path: str | None, device: torch.device) -> dict:
    """Load the pilot head checkpoint from custom path or packaged assets."""
    if model_path:
        custom = Path(model_path).expanduser()
        if not custom.is_file():
            raise FileNotFoundError(f"Configured model_path not found: {custom}")
        logger.info("Loading checkpoint from custom path: %s", custom)
        return torch.load(custom, map_location=device, weights_only=True)

    asset = resources.files("gptwake.assets").joinpath(PACKAGED_CHECKPOINT_NAME)
    with resources.as_file(asset) as ckpt_path:
        logger.info("Loading packaged checkpoint: %s", ckpt_path)
        return torch.load(ckpt_path, map_location=device, weights_only=True)


def microphone_rate(device: int | str | None) -> int:
    """Prefer direct 16 kHz capture and fall back to the device's default rate."""
    try:
        sd.check_input_settings(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        return SAMPLE_RATE
    except sd.PortAudioError:
        rate = round(sd.query_devices(device, "input")["default_samplerate"])
        sd.check_input_settings(device=device, samplerate=rate, channels=1, dtype="float32")
        return rate


class WakeWordEngine:
    """Loads Whisper-small H70 model and scores rolling microphone windows."""

    def __init__(
        self,
        *,
        model_path: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        input_device: int | str | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be non-negative.")

        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.input_device = input_device
        self.device = torch.device("cpu")
        torch.set_num_threads(cpu_threads)

        checkpoint = _load_checkpoint(model_path, self.device)
        expected = ("openai/whisper-small", "H70", "attention", 15)
        actual = (
            checkpoint.get("model_id"),
            checkpoint.get("preset"),
            checkpoint.get("pooling"),
            checkpoint.get("epoch"),
        )
        if actual != expected:
            raise ValueError(f"Unexpected checkpoint metadata {actual}; expected {expected}.")

        model_id = checkpoint["model_id"]
        revision = checkpoint["revision"]
        cache_dir = str(get_cache_dir())

        logger.info("Loading Whisper backbone %s (cache: %s)", model_id, cache_dir)
        self.extractor = WhisperFeatureExtractor.from_pretrained(
            model_id, revision=revision, cache_dir=cache_dir
        )
        config = WhisperConfig.from_pretrained(model_id, revision=revision, cache_dir=cache_dir)
        config.max_source_positions = checkpoint["max_source_positions"]
        self.encoder = WhisperEncoder(config)

        weights_path = hf_hub_download(
            model_id, "model.safetensors", revision=revision, cache_dir=cache_dir
        )
        prefix = "model.encoder."
        with safe_open(weights_path, framework="pt", device="cpu") as weights:
            encoder_state = {
                key.removeprefix(prefix): weights.get_tensor(key)
                for key in weights.keys()
                if key.startswith(prefix)
            }
            encoder_state["embed_positions.weight"] = encoder_state["embed_positions.weight"][
                : config.max_source_positions
            ]
            self.encoder.load_state_dict(encoder_state, strict=True)
        del encoder_state
        self.encoder.to(self.device).eval().requires_grad_(False)

        self.head = AttentionHead(config.d_model)
        self.head.load_state_dict(checkpoint["head"], strict=True)
        self.head.to(self.device).eval().requires_grad_(False)

        # Warm up CPU inference path before opening microphone.
        self.score_window(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        logger.info(
            "WakeWordEngine ready (threshold=%.4f, cooldown=%.1fs)", threshold, cooldown_seconds
        )

    @torch.inference_mode()
    def score_window(self, window: np.ndarray) -> float:
        """Return the 0-to-1 wake score for one mono 16 kHz, 2.5-second window."""
        arr = np.ascontiguousarray(window, dtype=np.float32)
        if arr.shape != (WINDOW_SAMPLES,):
            raise ValueError(f"Expected {WINDOW_SAMPLES} mono samples, got {arr.shape}.")
        mel = self.extractor(
            arr[None, :],
            sampling_rate=SAMPLE_RATE,
            padding=False,
            truncation=False,
            return_tensors="pt",
        ).input_features
        logit = self.head(self.encoder(mel).last_hidden_state)
        return logit.double().sigmoid().item()

    def run_loop(
        self,
        stop_event: threading.Event,
        on_wake: Callable[[float], None],
    ) -> None:
        """Continuously listen to the microphone and invoke on_wake on detection."""
        rate = microphone_rate(self.input_device)
        capture_window = round(WINDOW_SAMPLES * rate / SAMPLE_RATE)
        capture_hop = round(STRIDE_SECONDS * rate)
        if not 1 <= capture_hop <= capture_window:
            raise ValueError("STRIDE_SECONDS must be positive and at most 2.5 seconds.")

        common = math.gcd(SAMPLE_RATE, rate)
        last_trigger_time = -math.inf

        logger.info("Opening microphone stream (device=%s, rate=%d Hz)", self.input_device, rate)
        with sd.InputStream(
            device=self.input_device, samplerate=rate, channels=1, dtype="float32"
        ) as stream:
            window, overflow = stream.read(capture_window)
            while not stop_event.is_set():
                if overflow:
                    logger.warning("Audio input overflow; resetting rolling window.")
                    window, overflow = stream.read(capture_window)
                    continue

                mono = window[:, 0]
                if rate != SAMPLE_RATE:
                    mono = resample_poly(mono, SAMPLE_RATE // common, rate // common)
                    mono = mono[:WINDOW_SAMPLES]

                score = self.score_window(mono)
                if score >= self.threshold:
                    now = time.monotonic()
                    elapsed = now - last_trigger_time
                    if elapsed >= self.cooldown_seconds:
                        last_trigger_time = now
                        logger.info("Wake word detected (score=%.4f)", score)
                        try:
                            on_wake(score)
                        except Exception:
                            logger.exception("Error inside on_wake callback")
                    else:
                        logger.debug(
                            "Wake detection suppressed by cooldown (%.1fs/%.1fs)",
                            elapsed,
                            self.cooldown_seconds,
                        )

                frames, overflow = stream.read(capture_hop)
                window = np.concatenate((window[capture_hop:], frames), axis=0)
        logger.info("Microphone listening loop stopped.")
