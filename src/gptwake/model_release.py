"""Metadata and integrity checks for the Whisper attention model bundle."""

from __future__ import annotations

import hashlib
import json
import re
from importlib import resources
from pathlib import Path

CHECKPOINT_NAME = "wakeword_head.pt"
METADATA_NAME = "model.json"
MODEL_ID = "openai/whisper-small"
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 40_000
MAX_SOURCE_POSITIONS = 125
VERSION_PATTERN = r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"


def release_version(tag: str) -> tuple[int, int, int]:
    match = re.fullmatch("model/whisper-small/" + VERSION_PATTERN, tag)
    if match is None:
        raise ValueError(f"Unsupported model release tag: {tag!r}")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def patch_version(version: str) -> str:
    match = re.fullmatch(VERSION_PATTERN, version)
    if match is None:
        raise ValueError(f"Expected an app release version in X.Y.Z format, got {version!r}")
    major, minor, patch = match.groups()
    return f"{major}.{minor}.{int(patch) + 1}"


def validate_metadata(metadata: dict) -> dict:
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")
    expected = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "pooling": "attention",
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "max_source_positions": MAX_SOURCE_POSITIONS,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Expected model metadata {key}={value!r}, got {metadata.get(key)!r}.")
    if not isinstance(metadata.get("tag"), str):
        raise ValueError("Model release tag is missing.")
    release_version(metadata["tag"])
    for key, pattern in (("revision", r"[0-9a-f]{40}"), ("checkpoint_sha256", r"[0-9a-f]{64}")):
        value = metadata.get(key)
        if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
            raise ValueError(f"Invalid model metadata {key}.")
    threshold = metadata.get("threshold_probability")
    if type(threshold) not in (int, float) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Model threshold must be a probability between 0 and 1.")
    return metadata


def load_bundle(directory: Path | None = None) -> dict:
    bundle = directory if directory is not None else resources.files("gptwake.assets")
    return validate_metadata(json.loads(bundle.joinpath(METADATA_NAME).read_text(encoding="utf-8")))


def verify_checkpoint(checkpoint: bytes, metadata: dict) -> None:
    if hashlib.sha256(checkpoint).hexdigest() != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 does not match model.json.")
