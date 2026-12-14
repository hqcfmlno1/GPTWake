"""Wake-word detection engine wrapping PyTorch inference and microphone capture."""

from __future__ import annotations

import io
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
    get_cache_dir,
)
from gptwake.model_release import (
    DEFAULT_MODEL,
    MAX_SOURCE_POSITIONS,
    MODEL_ID,
    MODELS,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    load_bundle,
    verify_checkpoint,
)
from gptwake.models.bcresnet import BCResNet

logger = logging.getLogger(__name__)

STRIDE_SECONDS = 0.20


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


def _load_checkpoint(model: str, model_path: str | None, metadata: dict) -> dict:
    """Load the head checkpoint from a custom path or verified packaged assets."""
    if model_path:
        custom = Path(model_path).expanduser()
        if not custom.is_file():
            raise FileNotFoundError(f"Configured model_path not found: {custom}")
        logger.info("Loading checkpoint from custom path: %s", custom)
        return torch.load(custom, map_location="cpu", weights_only=True)

    asset = resources.files("gptwake.assets").joinpath(MODELS[model].checkpoint)
    checkpoint_bytes = asset.read_bytes()
    verify_checkpoint(checkpoint_bytes, metadata)
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    logger.info("Loaded packaged checkpoint from %s", metadata["tag"])
    return checkpoint


def _whisper_attention(checkpoint: dict, metadata: dict, custom: bool):
    if not custom and checkpoint.get("revision") != metadata["revision"]:
        raise ValueError("The bundled checkpoint revision does not match model.json.")
    expected = (MODEL_ID, "attention", MAX_SOURCE_POSITIONS)
    actual = (
        checkpoint.get("model_id"),
        checkpoint.get("pooling"),
        checkpoint.get("max_source_positions"),
    )
    if actual != expected:
        raise ValueError(f"Unexpected checkpoint architecture {actual}; expected {expected}.")

    model_id = checkpoint["model_id"]
    revision = checkpoint["revision"]
    cache_dir = str(get_cache_dir())

    logger.info("Loading Whisper backbone %s (cache: %s)", model_id, cache_dir)
    extractor = WhisperFeatureExtractor.from_pretrained(
        model_id, revision=revision, cache_dir=cache_dir
    )
    config = WhisperConfig.from_pretrained(model_id, revision=revision, cache_dir=cache_dir)
    config.max_source_positions = checkpoint["max_source_positions"]
    encoder = WhisperEncoder(config)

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
        encoder.load_state_dict(encoder_state, strict=True)
    del encoder_state
    encoder.eval().requires_grad_(False)

    head = AttentionHead(config.d_model)
    head.load_state_dict(checkpoint["head"], strict=True)
    head.eval().requires_grad_(False)

    def predict(mel):
        return head(encoder(mel).last_hidden_state)

    return extractor, predict


def _bcresnet(checkpoint: dict, metadata: dict, custom: bool):
    if checkpoint.get("base_c") != metadata["base_channels"]:
        raise ValueError("The BC-ResNet checkpoint width does not match model metadata.")
    model = BCResNet(metadata["base_channels"])
    model.load_state_dict(checkpoint["state"], strict=True)
    model.eval().requires_grad_(False)
    # Same log-Mel configuration used during distillation, available offline.
    extractor = WhisperFeatureExtractor(
        feature_size=80, sampling_rate=SAMPLE_RATE, hop_length=160, n_fft=400
    )
    return extractor, model


LOADERS = {"whisper_attention": _whisper_attention, "bcresnet": _bcresnet}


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
    """Load a detector and score rolling microphone windows."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        model_path: str | None = None,
        threshold: float | None = None,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        input_device: int | str | None = None,
    ) -> None:
        metadata = load_bundle(model=model)
        threshold = metadata["threshold_probability"] if threshold is None else threshold
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be non-negative.")

        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.input_device = input_device
        torch.set_num_threads(cpu_threads)

        if model_path and model != DEFAULT_MODEL:
            raise ValueError("The legacy model_path setting expects a Whisper checkpoint.")
        checkpoint = _load_checkpoint(model, model_path, metadata)
        self.extractor, self.predict = LOADERS[MODELS[model].architecture](
            checkpoint, metadata, bool(model_path)
        )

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
        logit = self.predict(mel)
        return logit.double().sigmoid().item()

    def run_loop(
        self,
        stop_event: threading.Event,
        on_wake: Callable[[float], bool | None],
    ) -> bool:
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
            window = np.empty((0, 1), dtype=np.float32)
            while not stop_event.is_set():
                if len(window) < capture_window:
                    frames, overflow = stream.read(min(capture_hop, capture_window - len(window)))
                    if overflow:
                        logger.warning("Audio input overflow; resetting rolling window.")
                        window = np.empty((0, 1), dtype=np.float32)
                        continue
                    window = np.concatenate((window, frames), axis=0)
                    continue

                mono = window[:, 0]
                if rate != SAMPLE_RATE:
                    mono = resample_poly(mono, SAMPLE_RATE // common, rate // common)
                    mono = mono[:WINDOW_SAMPLES]

                score = self.score_window(mono)
                if stop_event.is_set():
                    break
                if score >= self.threshold:
                    now = time.monotonic()
                    elapsed = now - last_trigger_time
                    if elapsed >= self.cooldown_seconds:
                        last_trigger_time = now
                        logger.info("Wake word detected (score=%.4f)", score)
                        try:
                            if on_wake(score):
                                return True
                        except Exception:
                            logger.exception("Error inside on_wake callback")
                    else:
                        logger.debug(
                            "Wake detection suppressed by cooldown (%.1fs/%.1fs)",
                            elapsed,
                            self.cooldown_seconds,
                        )

                if stop_event.is_set():
                    break
                frames, overflow = stream.read(capture_hop)
                if overflow:
                    logger.warning("Audio input overflow; resetting rolling window.")
                    window = np.empty((0, 1), dtype=np.float32)
                else:
                    window = np.concatenate((window[capture_hop:], frames), axis=0)
        logger.info("Microphone listening loop stopped.")
        return False
