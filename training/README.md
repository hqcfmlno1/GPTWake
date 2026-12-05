# Training

Train and evaluate models on a local workstation or a rented server. Store run
artifacts in the local `outputs/` directory. The training commands and
configuration for reproducible shared experiments belong here. Keep private
drafts and fetched backbone weights in local ignored paths.

Select the lowest validation BCE checkpoint. Calibrate the probability threshold
on validation for a target false accept rate of 5%, then evaluate that threshold
on the fixed holdout. See [data provenance](../data/README.md) for the releases
and [Model and package releases](../docs/releases.md) for promotion.
