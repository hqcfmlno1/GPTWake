"""Verify a downloaded model release and update the bundled model and version."""

from __future__ import annotations

import argparse
import re
import shutil
import tomllib
from pathlib import Path

from gptwake.model_release import (
    CHECKPOINT_NAME,
    METADATA_NAME,
    load_bundle,
    patch_version,
    release_version,
    verify_checkpoint,
)

ASSETS = Path("src/gptwake/assets")


def prepare(directory: Path, tag: str) -> bool:
    incoming = load_bundle(directory)
    current = load_bundle(ASSETS)
    if incoming["tag"] != tag:
        raise ValueError("The release tag does not match model.json.")
    checkpoint = directory / "best.pt"
    verify_checkpoint(checkpoint.read_bytes(), incoming)

    incoming_version = release_version(tag)
    installed_version = release_version(current["tag"])
    if incoming_version < installed_version:
        raise ValueError(f"Model {tag} predates the bundled model {current['tag']}.")
    if incoming_version == installed_version:
        if incoming != current:
            raise ValueError("The published model tag is already bundled with different metadata.")
        verify_checkpoint((ASSETS / CHECKPOINT_NAME).read_bytes(), current)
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
    project.write_text(updated, encoding="utf-8")
    shutil.copyfile(checkpoint, ASSETS / CHECKPOINT_NAME)
    shutil.copyfile(directory / METADATA_NAME, ASSETS / METADATA_NAME)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("tag")
    args = parser.parse_args()
    print("true" if prepare(args.directory, args.tag) else "false")


if __name__ == "__main__":
    main()
