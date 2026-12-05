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
