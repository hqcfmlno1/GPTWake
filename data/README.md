# GPTWake datasets

Dataset files are maintained outside the app repository. Use the published
[Kaggle dataset](https://www.kaggle.com/datasets/cuonghoangquoc/gptwake) for the
original public experiments. At the time of the Whisper v3 release, that Kaggle
listing was version 1. The legacy files that previously lived in Git are
available in the [historical data tree](https://github.com/hqcfmlno1/GPTWake/tree/b2977e3b7/data).

## Whisper attention v3

The reference v3 export has 61,380 Parquet training rows, 200 validation rows,
and 700 holdout rows. The released checkpoint includes 5,550 additional
hard-negative training rows from the v3 draft collection and 580 further
LGBT-related augmented hard-negative rows (67,510 training rows in total).
The evaluation splits are unchanged. These additional training files are local
team data. Kaggle version 1 cannot reproduce this run.

Open the versioned Parquet export in a Kaggle notebook or locally with PyArrow.
The training directory contains `train-*.parquet`, `validation.parquet`, and
`holdout.parquet`. The H00, H25, H50, and H70 columns identify the fixed preset
memberships. Use the fixed evaluation splits delivered with the dataset.
`scripts/create_train.py` recreates legacy WAV-based presets with its fixed
seed when working from the matching legacy data tree.

The recording notebook writes local WAVs under `data/positive/`,
`data/negative/`, `data/hard_negative/`, and `data/noise/`. Keep raw captures,
prepared excerpts, and generated variants in those local directories.
