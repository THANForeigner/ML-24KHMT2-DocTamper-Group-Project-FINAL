# Bao cao Danh gia Mo hinh Swin-UPer (`run_01_swin_uper_tuned`)

## 1. Thong tin Provenance & Cau hinh

- **Model ID / Run ID:** `swin_uper` / `run_01_swin_uper_tuned`
- **Kien truc:** Swin-UPer: swin_base_patch4_window7_224 (timm features_only, img_size=512) + UPerNet (PPM[1,2,3,6] + FPN dim=512 + Stage-3 Aux FCN)
- **Tham so:** `121,161,146` (trainable `121,161,146`)
- **Loss / Optimizer / LR:** bce_dice + 0.4*aux | AdamW(wd=0.01, Swin no-decay rules) | Warmup(2ep)+CosineAnnealing | backbone_lr=3e-05, decoder_lr=0.0003
- **Augmentation & Sampling:** H/V Flip + Rot90 + Mild Brightness/Contrast + JPEG_aug=True(QF 70-100, p=0.5) | WeightedRandomSampler=True | seed=42
- **Phan cung & Thoi gian:** Tesla T4 | Python 3.13.16 | PyTorch 2.11.0+cu130 | 13466.6s
- **Manifest SHA-256:** `840de16e2301f1f43b11a8862e839c591698b4b711ef2e8d6d85681d5cef31c0`
- **Best Checkpoint SHA-256:** `7bf0390a1a4c216f7dd0dd8bc6e69728f76b637fc4fcbd310a3304964b5ec608`

## 2. Kiem toan Du lieu (Buoc 1)

| Split | Expected | Valid | Missing/corrupt | Invalid size | Empty masks | Cross-split overlap |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 2973 | 2973 | 0 | 0 | 0 | 0 |
| Val | 819 | 819 | 0 | 0 | 0 | 0 |
| Test | 815 | 815 | 0 | 0 | 0 | 0 |
| All | 4607 | 4607 | 0 | 0 | 0 | 0 |

| Split | Generation | CopyMove | Splicing | Total |
| --- | --- | --- | --- | --- |
| Train | 1227 | 1167 | 579 | 2973 |
| Val | 282 | 269 | 268 | 819 |
| Test | 275 | 270 | 270 | 815 |
| All | 1784 | 1706 | 1117 | 4607 |

## 3. Ket qua Hyperparameter Tuning tren Validation (Buoc 4A)

| trial_id | backbone_name | fpn_dim | backbone_lr | decoder_lr | weight_decay | loss_name | jpeg_aug | drop_path_rate | tuning_epochs | best_epoch | best_val_f1 | best_val_iou | best_val_precision | best_val_recall | duration_sec | peak_vram_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2_swinB_bce_dice_lr3e5 | swin_base_patch4_window7_224 | 512 | 0.0000 | 0.0003 | 0.0100 | bce_dice | True | 0.3000 | 5 | 5 | 0.7234 | 0.5667 | 0.7436 | 0.7043 | 3203.3489 | 9255.3555 |
| T4_swinS_bce_lovasz_lr5e5 | swin_small_patch4_window7_224 | 512 | 0.0001 | 0.0005 | 0.0100 | bce_lovasz | True | 0.2000 | 5 | 5 | 0.7040 | 0.5432 | 0.7119 | 0.6962 | 2773.9710 | 8779.7026 |
| T3_swinB_focal_dice_lr5e5 | swin_base_patch4_window7_224 | 512 | 0.0001 | 0.0005 | 0.0200 | focal_dice | True | 0.3000 | 5 | 5 | 0.6992 | 0.5375 | 0.6911 | 0.7074 | 3219.7420 | 9245.6021 |
| T1_swinB_bce_lovasz_lr3e5 | swin_base_patch4_window7_224 | 512 | 0.0000 | 0.0003 | 0.0100 | bce_lovasz | True | 0.3000 | 5 | 5 | 0.6490 | 0.4804 | 0.5478 | 0.7961 | 3248.7440 | 8779.0508 |

## 4. Tom tat Huan luyen Chinh thuc (Buoc 4B)

| Model | Best epoch | Epochs completed | Best val F1 | Best val IoU | Train time (s) | Peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| swin_uper | 14 | 21 | 0.7948 | 0.6595 | 13466.5586 | 9090.0513 |

## 5. Phan tich Nguong Validation (Buoc 5)

| Pixel threshold | Val IoU | Val Precision | Val Recall | Val F1 |
| --- | --- | --- | --- | --- |
| 0.1000 | 0.6095 | 0.7023 | 0.8218 | 0.7574 |
| 0.2000 | 0.6375 | 0.7554 | 0.8033 | 0.7787 |
| 0.3000 | 0.6498 | 0.7849 | 0.7907 | 0.7878 |
| 0.4000 | 0.6562 | 0.8051 | 0.7801 | 0.7924 |
| 0.5000 | 0.6595 | 0.8211 | 0.7701 | 0.7948 |
| 0.6000 | 0.6613 | 0.8360 | 0.7599 | 0.7961 |
| 0.7000 | 0.6621 | 0.8513 | 0.7487 | 0.7967 |
| 0.8000 | 0.6610 | 0.8686 | 0.7344 | 0.7959 |
| 0.9000 | 0.6556 | 0.8923 | 0.7119 | 0.7920 |

## 6. Ket qua Danh gia Chinh thuc Tap Test (Buoc 6, threshold = 0.5)

| Category | IoU | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| All | 0.4324 | 0.5453 | 0.6763 | 0.6038 |
| Generation | 0.7545 | 0.7842 | 0.9522 | 0.8601 |
| CopyMove | 0.2587 | 0.5022 | 0.3478 | 0.4110 |
| Splicing | 0.2717 | 0.3281 | 0.6127 | 0.4274 |

## 7. Do ben vung truoc Nen JPEG (Buoc 7)

| JPEG_Quality | IoU | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| Original | 0.4324 | 0.5453 | 0.6763 | 0.6038 |
| QF=90 | 0.3989 | 0.4997 | 0.6641 | 0.5703 |
| QF=80 | 0.3964 | 0.5024 | 0.6527 | 0.5678 |
| QF=75 | 0.3870 | 0.4879 | 0.6518 | 0.5580 |

| JPEG_Quality | F1_drop | F1_retention |
| --- | --- | --- |
| QF=90 | 0.0335 | 0.9445 |
| QF=80 | 0.0360 | 0.9404 |
| QF=75 | 0.0458 | 0.9242 |

## 8. Phan tich Dinh tinh & Loi (Buoc 8)

| sample_key | tamper_type | case_group | IoU | Precision | Recall | gt_area_pct | pred_area_pct | Error type | Observation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test/Generation/1806_9f7324da_cut_02 | Generation | good | 0.9076 | 0.9938 | 0.9128 | 1.2726 | 1.1688 | None / Accurate | Dinh vi sat khung ROI (IoU=0.908, P=0.994, R=0.913). |
| test/Generation/1722_75bf4103_cut_02 | Generation | failure | 0.1578 | 0.2524 | 0.2962 | 0.8141 | 0.9552 | Mixed FN/FP | Loi hon hop bien vung ROI (IoU=0.158, P=0.252, R=0.296). |
| test/CopyMove/1906_cut_02 | CopyMove | good | 0.9384 | 0.9870 | 0.9502 | 3.4767 | 3.3470 | None / Accurate | Dinh vi sat khung ROI (IoU=0.938, P=0.987, R=0.950). |
| test/CopyMove/1960_cut_01 | CopyMove | failure | 0.0000 | 0.0000 | 0.0000 | 0.5688 | 0.0000 | Complete FN (Missed) | Model bo sot hoan toan vung gia mao (GT area=0.57%). |
| test/Splicing/1998_cut_02 | Splicing | good | 0.9428 | 0.9970 | 0.9455 | 1.7700 | 1.6785 | None / Accurate | Dinh vi sat khung ROI (IoU=0.943, P=0.997, R=0.945). |
| test/Splicing/1961_cut_01 | Splicing | failure | 0.0000 | 0.0000 | 0.0000 | 0.1907 | 0.2010 | Wrong Location (FP+FN) | Du doan lech vi tri so voi GT (GT=0.19%, Pred=0.20%). |
| test/CopyMove/1833_cut_02 | CopyMove | representative | 0.0000 | 0.0000 | 0.0000 | 1.2016 | 0.0515 | Wrong Location (FP+FN) | Du doan lech vi tri so voi GT (GT=1.20%, Pred=0.05%). |
| test/CopyMove/1848_cut_02 | CopyMove | representative | 0.2776 | 1.0000 | 0.2776 | 1.5488 | 0.4299 | Partial FN (Under-segmentation) | Bao phu thieu vung gia mao (R=0.278 < P=1.000). |
| test/CopyMove/1895_cut_01 | CopyMove | representative | 0.4186 | 0.7050 | 0.5075 | 1.0223 | 0.7359 | Partial FN (Under-segmentation) | Bao phu thieu vung gia mao (R=0.507 < P=0.705). |
| test/CopyMove/1917_cut_02 | CopyMove | representative | 0.0000 | 0.0000 | 0.0000 | 0.5264 | 1.4030 | Wrong Location (FP+FN) | Du doan lech vi tri so voi GT (GT=0.53%, Pred=1.40%). |
| test/Generation/1693_0a99640c_cut_02 | Generation | representative | 0.5980 | 0.8709 | 0.6561 | 0.8553 | 0.6443 | Partial FN (Under-segmentation) | Bao phu thieu vung gia mao (R=0.656 < P=0.871). |
| test/Generation/1742_af6b5f40_cut_01 | Generation | representative | 0.7944 | 0.8191 | 0.9634 | 2.1389 | 2.5158 | None / Accurate | Dinh vi sat khung ROI (IoU=0.794, P=0.819, R=0.963). |
| test/Generation/1772_b1c24d80_cut_02 | Generation | representative | 0.8405 | 0.8419 | 0.9981 | 0.5981 | 0.7092 | None / Accurate | Dinh vi sat khung ROI (IoU=0.840, P=0.842, R=0.998). |
| test/Generation/1788_15883705_cut_02 | Generation | representative | 0.7840 | 0.9207 | 0.8408 | 2.4750 | 2.2602 | None / Accurate | Dinh vi sat khung ROI (IoU=0.784, P=0.921, R=0.841). |
| test/Splicing/1979_cut_01 | Splicing | representative | 0.4495 | 0.4838 | 0.8638 | 0.2632 | 0.4700 | Over-segmentation (FP) | Du doan lan ra nen xung quanh (P=0.484 < R=0.864). |
| test/Splicing/2033_cut_01 | Splicing | representative | 0.0000 | 0.0000 | 0.0000 | 0.4738 | 0.1755 | Wrong Location (FP+FN) | Du doan lech vi tri so voi GT (GT=0.47%, Pred=0.18%). |
| test/Splicing/2060_cut_01 | Splicing | representative | 0.5404 | 1.0000 | 0.5404 | 0.3544 | 0.1915 | Partial FN (Under-segmentation) | Bao phu thieu vung gia mao (R=0.540 < P=1.000). |
| test/Splicing/2069_cut_02 | Splicing | representative | 0.0000 | 0.0000 | 0.0000 | 0.5035 | 0.2926 | Wrong Location (FP+FN) | Du doan lech vi tri so voi GT (GT=0.50%, Pred=0.29%). |

## 9. Inference Benchmark (FP32, Batch=1) & Application Smoke Test (Buoc 9)

| Model | Device | Precision | Input | Batch | N | Params | Weights (MB) | Pre (ms) | Fwd (ms) | Post (ms) | E2E mean (ms) | E2E P95 (ms) | Peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| swin_uper | Tesla T4 | FP32 | 512x512 | 1 | 100 | 121161146 | 462.3409 | 10.8906 | 230.4600 | 1.5033 | 242.8539 | 249.9365 | 2153.9551 |

| Test case | Expected | Status | Notes |
| --- | --- | --- | --- |
| Load outside notebook | Thanh cong | PASS | subprocess stdout=(512, 512) float32 |
| JPG upload | Prob map + binary mask + overlay + pred_area_pct | PASS | shape=(512, 512), pred_area_pct=0.99%, warning=None |
| PNG upload | Dung contract; RGB-only khong can re-encode | PASS | shape=(512, 512), native RGB PNG (warning=None) |
| Large / non-square | Dung kich thuoc goc (kem EXIF) | PASS | EXIF orientation=6 applied, output shape=(900, 600) |
| Corrupt image | Loi co kiem soat | PASS | Raised ValueError: Invalid image bytes: failed to decode image (cannot identify image file <_io.BytesIO object at 0x7b0570190ae0>). |
| Registry switch | Load dung checkpoint & adapter | PASS | Registry loaded SwinUPerAdapter, shape=(512, 512) |

## 10. Ablation Study (Buoc 10)

| Variant | Changed factor | Seed | Epochs | Val F1 | Test IoU | Test F1 | Q75 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tuned (T2_swinB_bce_dice_lr3e5) | backbone=swin_base_patch4_window7_224, loss=bce_dice, lr=3e-05/0.0003, jpeg_aug=True | 42 | 21 | 0.7948 | 0.4324 | 0.6038 | 0.5580 |
