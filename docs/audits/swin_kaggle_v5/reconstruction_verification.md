# Swin Kaggle checkpoint reconstruction verification

Verified UTC: 2026-12-11T12:28:05.564285+00:00

## Downloaded snapshots

- Source: [Kaggle Swin-UPer run 01, notebook version 5](https://www.kaggle.com/code/fazeisfaze/swin-uper?scriptVersionId=379844596)
- Checkpoints: **21/21** SHA-256 verified against `checkpoint_manifest.csv`.
- Size: **242,478,283 bytes each** (5,092,043,943 bytes total).
- No pending checkpoint downloads or partial files remain.
- Kaggle checkpoints only; Colab run 03 remains explicitly not requested.

## Re-evaluation

- Results: `results/vietnam/swin_uper/run_01_swin_uper_tuned/reconstructed_learning_curves/`
- Per-epoch JSON records: **21/21**, epochs 1–21; `history_eval.csv` has 21 rows.
- Each epoch record's checkpoint hash matches the manifest and downloaded checkpoint.
- Every epoch evaluated **2,973 train** and **819 validation** unique manifest samples.
- Each sample was checked at 512×512; confusion counts sum to **778,436,352 train pixels** and **214,695,936 validation pixels** per epoch.
- All recorded losses and metrics are finite. Curves present: `loss_train_val.png`, `f1_train_val.png`, `accuracy_train_val.png`.
- Best reconstructed validation F1: **0.794859** at epoch **14**; the run uses the same strict sigmoid threshold and foreground mask convention recorded by the evaluator.
- These are **FP16 snapshot re-evaluation** metrics. Historical notebook values are retained separately as FP32 provenance fields in each JSON/CSV row.

The evaluator completed epoch 21, and both local Swin jobs exited. The downloader status record has been updated to reflect completion.
