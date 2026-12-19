# Experiment results

Small CSV/JSON metrics, learning curves and selected qualitative figures live in
`vietnam/<model>/<run_id>/`. CAT-Net historical artifacts use separate
`vietnam/catnet/training/` and `vietnam/catnet/test/<run_id>/` directories.
Keep weights and bulk predictions outside Git; preserve completed runs.

## Runs in the [final report](../report/main.pdf)

| Model | Run | Epochs | Selected epoch |
|---|---|---:|---:|
| DTD | run_02_full_learning_curves | 30 | 29 |
| Swin-UPer | run_01_swin_uper_tuned | 21 | 14 |
| MVSS-Net | run_02_full_learning_curves | 14 | 7 |
| CAT-Net v2 | run_02_full_learning_curves | 21 | 15 |
| PSCC-Net | run_02_full_learning_curves | 12 | 5 |

Swin-UPer uses [re-evaluated FP16 snapshots](vietnam/swin_uper/run_01_swin_uper_tuned/reconstructed_learning_curves/README.md) for Train/Validation curves and the original run 01 test metrics. Run 03 is an incomplete experiment. CAT-Net resumed locally after epoch 10. Operational logs and smoke tests are separate from the selected results.
