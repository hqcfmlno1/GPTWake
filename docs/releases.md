# Model and package releases

## Publish a model

Train and evaluate on a workstation or server. Choose a validation checkpoint
and calibrate its default threshold on validation. Report holdout metrics at
that fixed probability threshold.

Create a GitHub Release from the current default branch with a tag of the
form `model/<model-id>/<version>`. Use `whisper-small` or `bcresnet3-distilled`
for the currently bundled models. Attach these files.

- `best.pt` contains the runtime checkpoint for that model.
- `model.json` uses the fields in the model's bundled metadata. Set the tag,
  probability threshold, and SHA-256 of `best.pt`. Include the matching
  architecture fields, such as the backbone revision for Whisper or the base
  channel count for BC-ResNet.
- `metrics.json` records validation calibration and fixed-threshold holdout results.

Publish after uploading the assets. Each model ID has its own version sequence,
independent of the package version.

## Add a selectable model

1. Register the model ID, display name, architecture, and asset filenames in
   `MODELS` in `src/gptwake/model_release.py`.
2. Add the initial checkpoint and metadata under `src/gptwake/assets/`. For a
   new architecture, register its metadata validator and a loader that
   returns a feature extractor and a logit predictor. The engine passes the
   extractor a mono, 16 kHz, 40,000-sample window.
3. Open a PR with the assets and loader. The dashboard, CLI, and installed
   package smoke test discover the model through the catalog. After the PR
   merges, publish future checkpoints using that model ID in the release tag.

## Automated promotion

`model-release.yml` downloads the two runtime assets, verifies the metadata
and checksum, opens a PR updating that model's assets and the package patch
version, then runs CI on the exact PR commit. It squash-merges after CI passes and checks that
the final tree matches the tested tree before dispatching `release.yml` on the
default branch. If the base branch advances or a run fails, rerun the promotion
with the same tag from the default branch. The same model tag does not bump
the version twice. The promotion workflow serializes model releases because they share the package version.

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
