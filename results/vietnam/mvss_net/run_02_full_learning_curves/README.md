# MVSS-Net — local full-learning-curve rerun

Started locally on 2026-12-11 after dataset hash audit and a separate smoke run.
This README records launch configuration, not successful completion; inspect
`status.json`, history and checkpoint files for actual progress.

- GPU at launch: NVIDIA RTX 4060 Laptop, 8 GiB.
- Pretrained: original MVSS-Net CASIA, SHA-256
  `080bc6c3aae59f748b547dbf090786fe9d31a6e50749daaa40871e298d6a7e50`.
- Fixed Vietnam V02 split: 2973 Train / 819 Validation / 815 Test.
- Seed 42, physical batch 2, effective batch 8, max 30 epochs, patience 7.
- Every epoch: full clean Train and Validation loss, F1, IoU, Precision,
  Recall, Accuracy and TP/FP/FN/TN; separate augmented optimization loss.
- Best selected by validation micro-F1 at strict pixel threshold p > 0.5.
- Best and last checkpoints: `checkpoints/mvss_net/run_02_full_learning_curves/`.
- Launcher/PID and stdout/stderr:
  `results/retraining_logs/run_02_full_learning_curves/mvss_local_launcher.json`
  and `training_mvss_net.log`.
- After training: automatic test Original and JPEG Q90/Q80/Q75 evaluation.
- No automatic five-model report generation or new qualitative image export.
- Resume with the identical trainer/config and run ID from last.pth;
  an interrupted partial epoch will be repeated. Requires this machine awake.

Full configuration/code hashes: `model_config.json`; environment: `environment.json`.

## Numerical recovery at epoch 8

The first process stopped during epoch-8 clean Train evaluation because AMP
produced nonfinite loss/probability. The last complete checkpoint at epoch 7
was retained. The resumed process uses `scripts/resume_mvss_stable_eval.py`: train
AMP is unchanged; only failed evaluation batches are recomputed in FP32 with
the same weights/objective. `numerical_policy.json` and `numerical_fallbacks.jsonl`
record this exception to the original precision setting; do not omit this
policy when reporting resumed results. Original trainer/model source hashes
are unchanged. Launcher: `mvss_stable_eval_launcher.json` in the run's log folder.
