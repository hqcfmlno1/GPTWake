"""Verify a downloaded model release and update the bundled model and version."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tomllib
from pathlib import Path

from gptwake.model_release import (
    METADATA_NAME,
    MODELS,
    load_bundle,
    parse_model_tag,
    patch_version,
    release_version,
    validate_metadata,
    verify_checkpoint,
)

ASSETS = Path("src/gptwake/assets")


def prepare(directory: Path, tag: str) -> bool:
    model, incoming_version = parse_model_tag(tag)
    bundle = MODELS[model]
    metadata_path = directory / METADATA_NAME
    incoming = validate_metadata(json.loads(metadata_path.read_text(encoding="utf-8")), model)
    current = load_bundle(ASSETS, model=model)
    if incoming["tag"] != tag:
        raise ValueError("The release tag does not match model.json.")
    checkpoint = directory / "best.pt"
    verify_checkpoint(checkpoint.read_bytes(), incoming)

    installed_version = release_version(current["tag"])
    if incoming_version < installed_version:
        raise ValueError(f"Model {tag} predates the bundled model {current['tag']}.")
    if incoming_version == installed_version:
        if incoming != current:
            raise ValueError("The published model tag is already bundled with different metadata.")
        verify_checkpoint((ASSETS / bundle.checkpoint).read_bytes(), current)
        return False

    project = Path("pyproject.toml")
    project_text = project.read_text(encoding="utf-8")
    version = tomllib.loads(project_text)["project"]["version"]
    new_version = patch_version(version)
    updated, count = re.subn(
        rf'(?m)^version = "{re.escape(version)}"$',
        f'version = "{new_version}"',
        project_text,
        count=1,
    )
    if count != 1:
        raise ValueError("Unable to update the project version.")
    shutil.copyfile(checkpoint, ASSETS / bundle.checkpoint)
    shutil.copyfile(metadata_path, ASSETS / bundle.metadata)
    project.write_text(updated, encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("tag")
    args = parser.parse_args()
    print("true" if prepare(args.directory, args.tag) else "false")


if __name__ == "__main__":
    main()
