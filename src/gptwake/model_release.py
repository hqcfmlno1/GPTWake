"""Catalog, metadata, and integrity checks for bundled wake-word models."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

CHECKPOINT_NAME = "wakeword_head.pt"
METADATA_NAME = "model.json"
MODEL_ID = "openai/whisper-small"
DEFAULT_MODEL = "whisper-small"
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 40_000
MAX_SOURCE_POSITIONS = 125
VERSION_PATTERN = r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"


@dataclass(frozen=True)
class ModelBundle:
    label: str
    architecture: str
    metadata: str
    checkpoint: str


MODELS = {
    DEFAULT_MODEL: ModelBundle(
        "Whisper-small (Attention)", "whisper_attention", METADATA_NAME, CHECKPOINT_NAME
    ),
    "bcresnet3-distilled": ModelBundle(
        "BC-ResNet-3 (Distilled)", "bcresnet", "bcresnet3_distilled.json", "bcresnet3_distilled.pt"
    ),
}


def parse_model_tag(tag: str) -> tuple[str, tuple[int, int, int]]:
    match = re.fullmatch(r"model/([a-z0-9-]+)/" + VERSION_PATTERN, tag)
    if match is None or match[1] not in MODELS:
        raise ValueError(f"Unsupported model release tag: {tag!r}")
    return match[1], (int(match[2]), int(match[3]), int(match[4]))


def release_version(tag: str) -> tuple[int, int, int]:
    return parse_model_tag(tag)[1]


def patch_version(version: str) -> str:
    match = re.fullmatch(VERSION_PATTERN, version)
    if match is None:
        raise ValueError(f"Expected an app release version in X.Y.Z format, got {version!r}")
    major, minor, patch = match.groups()
    return f"{major}.{minor}.{int(patch) + 1}"


def _validate_whisper(metadata: dict, model: str) -> None:
    if (
        metadata.get("model_id") != MODEL_ID
        or metadata.get("pooling") != "attention"
        or metadata.get("max_source_positions") != MAX_SOURCE_POSITIONS
    ):
        raise ValueError(f"Unexpected Whisper attention configuration for {model}.")
    revision = metadata.get("revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Invalid Whisper backbone revision.")


def _validate_bcresnet(metadata: dict, model: str) -> None:
    width = metadata.get("base_channels")
    if metadata.get("model_id") != model or type(width) is not int or width <= 0:
        raise ValueError(f"Unexpected BC-ResNet configuration for {model}.")


VALIDATORS = {"whisper_attention": _validate_whisper, "bcresnet": _validate_bcresnet}


def validate_metadata(metadata: dict, model: str | None = None) -> dict:
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")
    expected = {
        "schema_version": 1,
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Expected model metadata {key}={value!r}, got {metadata.get(key)!r}.")
    tag = metadata.get("tag")
    if not isinstance(tag, str):
        raise ValueError("Model release tag is missing.")
    tagged_model, _ = parse_model_tag(tag)
    if model is not None and model != tagged_model:
        raise ValueError(f"Expected model metadata for {model}, got {tagged_model}.")
    architecture = MODELS[tagged_model].architecture
    # Existing Whisper releases predate the architecture field.
    legacy_architecture = "whisper_attention" if tagged_model == DEFAULT_MODEL else None
    if metadata.get("architecture", legacy_architecture) != architecture:
        raise ValueError(f"Invalid model architecture for {tagged_model}.")
    VALIDATORS[architecture](metadata, tagged_model)
    checksum = metadata.get("checkpoint_sha256")
    if not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
        raise ValueError("Invalid model metadata checkpoint_sha256.")
    threshold = metadata.get("threshold_probability")
    if type(threshold) not in (int, float) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Model threshold must be a probability between 0 and 1.")
    return metadata


def load_bundle(directory: Path | None = None, *, model: str = DEFAULT_MODEL) -> dict:
    bundle = directory if directory is not None else resources.files("gptwake.assets")
    raw = bundle.joinpath(MODELS[model].metadata).read_text(encoding="utf-8")
    return validate_metadata(json.loads(raw), model)


def verify_checkpoint(checkpoint: bytes, metadata: dict) -> None:
    if hashlib.sha256(checkpoint).hexdigest() != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 does not match model.json.")
