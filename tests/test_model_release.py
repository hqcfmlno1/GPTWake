from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gptwake import config
from gptwake.model_release import load_bundle, patch_version, release_version


class ModelReleaseTests(unittest.TestCase):
    def test_bundled_metadata_is_complete_and_matches_config(self):
        bundle = load_bundle()
        self.assertEqual(bundle["threshold_probability"], config.DEFAULT_THRESHOLD)
        self.assertEqual(bundle["sample_rate"], 16000)
        self.assertEqual(bundle["window_samples"], 40000)

    def test_release_and_package_versions_are_independent(self):
        self.assertEqual(release_version("model/whisper-small/1.2.3"), (1, 2, 3))
        self.assertEqual(patch_version("0.2.9"), "0.2.10")
        with self.assertRaises(ValueError):
            release_version("v1.2.3")

    def test_legacy_default_follows_package_updates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "config.json")
            path.write_text(json.dumps({"threshold": 0.7811700052684897}), encoding="utf-8")
            with (
                patch.object(config, "get_config_file", return_value=path),
                patch.object(config, "DEFAULT_THRESHOLD", 0.48),
            ):
                result = config.load_config()
                self.assertEqual(result.threshold, 0.48)
                config.save_config(result)
                self.assertIsNone(json.loads(path.read_text(encoding="utf-8"))["threshold"])

    def test_explicit_threshold_survives_package_updates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "config.json")
            with patch.object(config, "get_config_file", return_value=path):
                saved = config.GPTWakeConfig(threshold=0.55, threshold_override=True)
                config.save_config(saved)
                self.assertEqual(config.load_config().threshold, 0.55)


if __name__ == "__main__":
    unittest.main()


def test_promotion_updates_only_the_tagged_model(tmp_path, monkeypatch):
    import hashlib
    import shutil
    import subprocess
    import sys

    from gptwake import model_release

    root = Path(__file__).resolve().parents[1]
    assets = tmp_path / "src/gptwake/assets"
    shutil.copytree(root / "src/gptwake/assets", assets)
    version = tmp_path / "pyproject.toml"
    version.write_text('[project]\nname = "gptwake"\nversion = "0.3.0"\n')
    before = {p.name: p.read_bytes() for p in assets.iterdir() if p.is_file()}
    release = tmp_path / "release"
    release.mkdir()
    model = "bcresnet3-distilled"
    tag = f"model/{model}/1.0.1"
    spec = model_release.MODELS[model]
    best = before[spec.checkpoint] + b"new-model-version"
    (release / "best.pt").write_bytes(best)
    metadata = model_release.load_bundle(model=model)
    metadata.update(tag=tag, checkpoint_sha256=hashlib.sha256(best).hexdigest())
    (release / "model.json").write_text(json.dumps(metadata))
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))
    cmd = [sys.executable, str(root / "scripts/prepare_model_release.py"), str(release), tag]

    assert subprocess.check_output(cmd, cwd=tmp_path, text=True).strip() == "true"
    assert (assets / spec.checkpoint).read_bytes() == best
    assert model_release.load_bundle(assets, model=model) == metadata
    assert 'version = "0.3.1"' in version.read_text()
    for name in before.keys() - {spec.checkpoint, spec.metadata}:
        assert (assets / name).read_bytes() == before[name]
    assert subprocess.check_output(cmd, cwd=tmp_path, text=True).strip() == "false"
    assert 'version = "0.3.1"' in version.read_text()
    for bad_tag in ("model/whisper-small/1.0.1", "model/unknown/1.0.1"):
        result = subprocess.run(
            [*cmd[:-1], bad_tag], cwd=tmp_path, text=True, capture_output=True, check=False
        )
        assert result.returncode != 0
    assert model_release.load_bundle(assets, model=model) == metadata
    assert 'version = "0.3.1"' in version.read_text()
