# Swin-UPer Checkpoints

Model weights stay outside Git (see root `.gitignore`). Record exact provenance and SHA-256 checksums here after completing Kaggle training.

## Pretrained Backbone Provenance

- **Architecture:** Swin Transformer backbone (`timm`, `features_only=True`, `img_size=512`) + UPerNet decoder (`PPM + FPN + Stage-3 Aux FCN`).
- **Pretrained source:** ImageNet-22K / ImageNet-1K pretrained Swin weights automatically downloaded by `timm` (e.g., `swin_base_patch4_window7_224`, `swin_small_patch4_window7_224`, or `swin_tiny_patch4_window7_224`).
- **Zero-shot policy (Protocol Step 3):** No official document-forgery segmentation checkpoint exists for Swin-UPer. Per `docs/experiment_protocol.md`, Step 3 is recorded as `N/A` rather than evaluating a randomly initialized binary segmentation head.

## Fine-tuned Checkpoint Payload Contract

`best.pth` produced by `notebooks/SwinUPer_VN_Kaggle_Pipeline.ipynb` stores a self-describing dictionary so `SwinUPerAdapter.load()` reconstructs the exact tuned architecture with `strict=True`:

```python
{
    "model_state_dict": ...,   # Clean state_dict (no DataParallel "module." prefix)
    "arch_config": {
        "backbone_name": "swin_base_patch4_window7_224",
        "img_size": 512,
        "fpn_dim": 512,
        "num_classes": 1,
        "drop_path_rate": 0.3,
        "dropout": 0.1,
        "pool_scales": [1, 2, 3, 6],
        "use_aux_head": True,
        "in_channels": [128, 256, 512, 1024],
    },
    "epoch": ...,
    "best_val_f1": ...,
    "best_val_iou": ...,
    "seed": 42,
}
```

## Published Vietnam V02 Runs

| Run ID | Backbone | Best Epoch | Val F1 | Test F1 | Q75 F1 | File | SHA-256 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `run_01_swin_uper_tuned` | `swin_base_patch4_window7_224` (`T2_swinB_bce_dice_lr3e5`) | 14 / 21 | 0.7948 | 0.6038 | 0.5580 | `best.pth` (462.34 MB) | `7bf0390a1a4c216f7dd0dd8bc6e69728f76b637fc4fcbd310a3304964b5ec608` |
| `run_01_swin_uper_tuned` | `swin_base_patch4_window7_224` | 21 / 21 | — | — | — | `last.pth` | `c9fb7361f6e3390a0e1f5dbb7b27df1e090f69cbe487df851de1e43d83af48f1` |

- **Manifest SHA-256:** `840de16e2301f1f43b11a8862e839c591698b4b711ef2e8d6d85681d5cef31c0`
- **Project commit:** `7008a61b3206473a43996ef52a4594d7521a3a99`
- **Seed / Hardware:** `seed=42`, NVIDIA Tesla T4, PyTorch `2.11.0+cu130`, `timm==1.0.30`.
- **Per-epoch checkpoints:** 21 epoch checkpoints (`epoch_001.pth`–`epoch_021.pth`) tracked in `results/vietnam/swin_uper/run_01_swin_uper_tuned/metrics/checkpoint_manifest.csv`.
