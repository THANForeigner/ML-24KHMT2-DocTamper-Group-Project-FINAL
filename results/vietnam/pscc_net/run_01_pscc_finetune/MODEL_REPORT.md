# Model report: PSCC-Net (run_01_pscc_finetune)

## Kiến trúc

PSCC-Net: HRNet-W18-small-v2 (FENet) + NLCDetection (SegNet). 2,748,396 tham số, crop_size 256.

## Sai khác so với paper

- **A1**: Bỏ DetectionHead, chỉ train HRNet + NLCDetection (tập train chỉ có ảnh tampered).
- **A2**: Giữ crop_size [256, 256] như gốc vì 512 không vừa GPU.
- **A3**: BCE tính bằng fp32 ngoài autocast.
- **A4**: Bỏ tiền tố module. trong state dict, load với map_location.
- **A5**: Train trên ảnh tampered 512x512 tiếng Việt, RGB/255.
- **A6**: Đặt np.int = int trước khi import code PSCC-Net (NumPy >= 1.24).

## Training

Adam LR 0.0001, giảm một nửa mỗi 5 epoch, batch 6.

| Model | Best epoch | Epochs completed | Best val F1 | Best val IoU | Train time (s) | Peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| pscc_net | 21 | 28 | 0.3806 | 0.2350 | 25423.4736 | 12794.2939 |

## Zero-shot (test)

| Category | IoU | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| All | 0.0226 | 0.0234 | 0.3968 | 0.0442 |
| Generation | 0.0269 | 0.0281 | 0.3795 | 0.0524 |
| CopyMove | 0.0154 | 0.0158 | 0.4128 | 0.0304 |
| Splicing | 0.0314 | 0.0329 | 0.4058 | 0.0609 |

## Fine-tuned (test, threshold 0.5)

| Category | IoU | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| All | 0.2164 | 0.2270 | 0.8226 | 0.3558 |
| Generation | 0.5398 | 0.5412 | 0.9950 | 0.7011 |
| CopyMove | 0.1586 | 0.1735 | 0.6479 | 0.2737 |
| Splicing | 0.1162 | 0.1209 | 0.7501 | 0.2083 |

## JPEG robustness

| JPEG_Quality | IoU | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| Original | 0.2164 | 0.2270 | 0.8226 | 0.3558 |
| QF=90 | 0.0802 | 0.0822 | 0.7690 | 0.1485 |
| QF=80 | 0.0791 | 0.0848 | 0.5375 | 0.1465 |
| QF=75 | 0.0713 | 0.0775 | 0.4686 | 0.1330 |

| JPEG_Quality | F1_drop | F1_retention |
| --- | --- | --- |
| QF=90 | 0.2073 | 0.4173 |
| QF=80 | 0.2092 | 0.4119 |
| QF=75 | 0.2227 | 0.3739 |

## Ngưỡng trên validation

Ngưỡng chọn trên val: 0.9.

| Pixel threshold | Val IoU | Val Precision | Val Recall | Val F1 |
| --- | --- | --- | --- | --- |
| 0.1000 | 0.1189 | 0.1193 | 0.9699 | 0.2125 |
| 0.2000 | 0.1527 | 0.1536 | 0.9611 | 0.2649 |
| 0.3000 | 0.1808 | 0.1824 | 0.9540 | 0.3063 |
| 0.4000 | 0.2071 | 0.2096 | 0.9457 | 0.3431 |
| 0.5000 | 0.2350 | 0.2388 | 0.9360 | 0.3806 |
| 0.6000 | 0.2654 | 0.2713 | 0.9241 | 0.4195 |
| 0.7000 | 0.3023 | 0.3120 | 0.9076 | 0.4643 |
| 0.8000 | 0.3515 | 0.3691 | 0.8808 | 0.5202 |
| 0.9000 | 0.4202 | 0.4591 | 0.8322 | 0.5918 |

## Benchmark

| Model | Device | Precision | Input | Batch | N | Params | Weights (MB) | Pre (ms) | Fwd (ms) | Post (ms) | E2E mean (ms) | E2E P95 (ms) | Peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pscc_net | Tesla T4 | FP32 | 512×512 | 1 | 100 | 2748396 | 10.6885 | 4.5617 | 110.6281 | 3.4309 | 118.6207 | 122.6857 | 861.9380 |

## Failure analysis

| sample_key | tamper_type | case_group | IoU | Precision | Recall | gt_area_pct | pred_area_pct | Error type | Observation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test/Generation/1681_190747b2_cut_02 | Generation | good | 0.7883 | 0.7918 | 0.9945 | 0.9071 | 1.1395 | Accurate | GT=0.91%, Pred=1.14%, IoU=0.788 |
| test/Generation/1784_22a1b415_cut_01 | Generation | failure | 0.0402 | 0.0402 | 1.0000 | 0.1133 | 2.8187 | Over-segmentation (FP) | GT=0.11%, Pred=2.82%, IoU=0.040 |
| test/CopyMove/1916_cut_02 | CopyMove | good | 0.9036 | 0.9234 | 0.9768 | 1.7090 | 1.8078 | Accurate | GT=1.71%, Pred=1.81%, IoU=0.904 |
| test/CopyMove/1821_cut_02 | CopyMove | failure | 0.0000 | 0.0000 | 0.0000 | 1.4954 | 2.9335 | Wrong location | GT=1.50%, Pred=2.93%, IoU=0.000 |
| test/Splicing/2004_cut_01 | Splicing | good | 0.9200 | 0.9517 | 0.9651 | 0.4593 | 0.4658 | Accurate | GT=0.46%, Pred=0.47%, IoU=0.920 |
| test/Splicing/1961_cut_01 | Splicing | failure | 0.0000 | 0.0000 | 0.0000 | 0.1907 | 1.2928 | Wrong location | GT=0.19%, Pred=1.29%, IoU=0.000 |
| test/CopyMove/1833_cut_02 | CopyMove | representative | 0.1091 | 0.1224 | 0.5000 | 1.2016 | 4.9080 | Over-segmentation (FP) | GT=1.20%, Pred=4.91%, IoU=0.109 |
| test/CopyMove/1848_cut_02 | CopyMove | representative | 0.8330 | 0.8364 | 0.9951 | 1.5488 | 1.8425 | Accurate | GT=1.55%, Pred=1.84%, IoU=0.833 |
| test/CopyMove/1895_cut_01 | CopyMove | representative | 0.5086 | 0.6374 | 0.7157 | 1.0223 | 1.1478 | Accurate | GT=1.02%, Pred=1.15%, IoU=0.509 |
| test/CopyMove/1917_cut_02 | CopyMove | representative | 0.2501 | 0.2501 | 1.0000 | 0.5264 | 2.1046 | Over-segmentation (FP) | GT=0.53%, Pred=2.10%, IoU=0.250 |
| test/Generation/1693_0a99640c_cut_02 | Generation | representative | 0.5929 | 0.6581 | 0.8568 | 0.8553 | 1.1135 | Accurate | GT=0.86%, Pred=1.11%, IoU=0.593 |
| test/Generation/1742_af6b5f40_cut_01 | Generation | representative | 0.6224 | 0.6224 | 1.0000 | 2.1389 | 3.4363 | Accurate | GT=2.14%, Pred=3.44%, IoU=0.622 |
| test/Generation/1772_b1c24d80_cut_02 | Generation | representative | 0.5797 | 0.5797 | 1.0000 | 0.5981 | 1.0319 | Accurate | GT=0.60%, Pred=1.03%, IoU=0.580 |
| test/Generation/1788_15883705_cut_02 | Generation | representative | 0.6714 | 0.7160 | 0.9151 | 2.4750 | 3.1631 | Accurate | GT=2.47%, Pred=3.16%, IoU=0.671 |
| test/Splicing/1979_cut_01 | Splicing | representative | 0.0000 | 0.0000 | 0.0000 | 0.2632 | 0.8934 | Wrong location | GT=0.26%, Pred=0.89%, IoU=0.000 |
| test/Splicing/2033_cut_01 | Splicing | representative | 0.4800 | 0.4929 | 0.9485 | 0.4738 | 0.9117 | Over-segmentation (FP) | GT=0.47%, Pred=0.91%, IoU=0.480 |
| test/Splicing/2060_cut_01 | Splicing | representative | 0.5119 | 0.7117 | 0.6459 | 0.3544 | 0.3216 | Accurate | GT=0.35%, Pred=0.32%, IoU=0.512 |
| test/Splicing/2069_cut_02 | Splicing | representative | 0.0000 | 0.0000 | 0.0000 | 0.5035 | 8.0193 | Wrong location | GT=0.50%, Pred=8.02%, IoU=0.000 |

## Giới hạn

- Mask là Rectangle ROI, không phải mask pixel chính xác.
- Không kiểm tra được donor leakage của Splicing (thiếu metadata).
- Bỏ DetectionHead nên không có điểm phân loại cấp ảnh.
- Ảnh lớn được chia tile 512, mỗi tile không thấy ngữ cảnh ngoài tile; app chưa giới hạn kích thước ảnh.
- representative_ids/benchmark_ids của repo (data/) khác danh sách DTD đã dùng trong notebook của DTD.
- Bộ JPEG trùng hash với DTD.
