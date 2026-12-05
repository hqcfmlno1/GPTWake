# Model and package releases

## Publish a model

Train and evaluate on a workstation or server. Choose a validation checkpoint
and calibrate its default threshold on validation. Report holdout metrics at
that fixed probability threshold.

Create a GitHub Release from the current default branch with a tag of the
form `model/whisper-small/1.2.3`. Attach:

- `best.pt`: the Whisper-small attention-pooling head using the deployed
  checkpoint format.
- `model.json`: the same fields as the
  [bundled model metadata](../src/gptwake/assets/model.json). Set the release
  tag, backbone revision, probability threshold, and SHA-256 of `best.pt`.
- `metrics.json`: validation calibration and fixed-threshold holdout results.

Publish after uploading all assets. Drafts and prereleases are excluded.
Model versions are independent of package versions and increase monotonically.

## Automated promotion

`model-release.yml` downloads the two runtime assets, verifies the metadata
and checksum, opens a PR with the bundled model and patch version, then runs
CI on the exact PR commit. It squash-merges after CI passes and checks that
the final tree matches the tested tree before dispatching `release.yml` on the
default branch. If the base branch advances or a run fails, rerun the promotion
with the same tag from the default branch. The same model tag does not bump
the version twice. Publish model releases one at a time.

`release.yml` verifies the merged commit, builds the distributions through
reusable CI, and uploads them directly to PyPI. An app Git tag and a separate
GitHub Release are optional. Install with `pip install -U gptwake`.

## One-time repository setup

1. Under GitHub Actions settings, allow Actions to create PRs. The promotion
   uses the workflow token with explicit permissions and invokes reusable CI
   directly.
2. Create the GitHub `pypi` environment and restrict deployment branches to
   `main`. On the existing PyPI `gptwake` project, register a GitHub Actions
   Trusted Publisher using owner `hqcfmlno1`, repository `GPTWake`, workflow
   filename `release.yml`, and environment `pypi`.
3. Set the repository Actions variable `ENABLE_PYPI_PUBLISH` to `true`.
   To deliver a model already merged while publishing was disabled, run
   the release workflow on the default branch with the verified merge commit.
