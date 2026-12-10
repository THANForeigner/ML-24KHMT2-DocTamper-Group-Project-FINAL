# Model Report — MVSS-Net (`run_01_mvssnet_weighted`)

## 1. Kiến trúc & Thông số mô hình
- **Mô hình:** MVSS-Net (Dong et al., IEEE TPAMI 2022, mã nguồn `dong03/MVSS-Net`, commit `cc2aed77a823723015f95e4a6a3e344f3ddb7ccc`).
- **Cấu trúc 2 nhánh song song:**
  - **Edge-Supervised Branch (ESB):** Backbone ResNet50 kết hợp lọc Sobel dự đoán biên vùng giả mạo (`128×128`).
  - **Noise-Sensitive Branch (NSB):** Lớp BayarConv 5×5 + ResNet50 trích xuất đặc trưng nhiễu cục bộ.
  - **Dual Attention (DA) Fusion:** Trộn đặc trưng hai nhánh và xuất bản đồ xác suất `sigmoid` (`512×512`).
- **Tham số:** `146.880.335` tổng tham số (`146.811.215` trainable), dung lượng checkpoint `560,97 MB`, đầu vào RGB thuần (không cần `jpegio` hay trích xuất DCT/Q-table).
- **Pretrained khởi tạo:** `mvssnet_casia.pt` (pretrain trên ảnh tự nhiên CASIAv2).
- **Checkpoint tốt nhất:** `best.pth` tại **Epoch 6**, SHA-256 `3b62699d132cd8bc3612cd174449ed870ca322546f4ba3897b31d38b7a73c26d`.

## 2. Thiết lập huấn luyện & kiểm chứng
- **Dữ liệu:** Vietnam Document Forgery V02 — train `2.973`, val `819`, test `815` ảnh `tampered` (`mask > 127`, `pixel_threshold = 0.5`; ảnh sạch `originals` chỉ dùng cho đối chiếu trực quan).
- **Cấu hình:** `seed = 42`, `batch_size = 8`, `AdamW (lr = 1e-4 → 1e-5, weight_decay = 1e-4)`, `CosineAnnealingLR (T_max = 30)`, `grad_clip = 1.0`, `WeightedRandomSampler`, dynamic JPEG augmentation (`QF ∈ [75, 100]`, `p = 0.5`) + lật ngang/dọc (`p = 0.5`).
- **Hàm mất mát:** `0.8 * DiceLoss(mask) + 0.2 * DiceLoss(edge) + 0.5 * BCEWithLogitsLoss(mask)`.
- **Quá trình chạy (Tesla T4, PyTorch `2.14.1+cu130`):** Hoàn tất 13 epochs (dừng sớm theo `patience = 7`), best tại **Epoch 6** (`Val F1 = 0.6385`, `Val IoU = 0.4690`), tổng thời gian `7.444s` (`Peak VRAM = 7.453 MB`). Khi bật `AMP + GradScaler` từ giai đoạn resume, thời gian mỗi epoch giảm gần một nửa từ `~726s` xuống `~366–369s`.
- **Kiểm chứng tự động:** `verify_run.py` đạt **PASS** (đủ 815 dòng, `tp+fp+fn+tn == 512×512`, tái tính micro-average khớp tuyệt đối, không commit `.pth` hay bulk `.npy`).

## 3. Kết quả đánh giá trên tập Test (815 ảnh tampered)

| Category | Zero-shot IoU | Zero-shot F1 | Fine-tuned IoU | Fine-tuned Precision | Fine-tuned Recall | Fine-tuned F1 | Delta F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All** | 0.0240 | 0.0469 | **0.3665** | 0.5062 | 0.5706 | **0.5364** | **+0.4896** |
| **Generation** | 0.0143 | 0.0282 | **0.5570** | 0.6312 | 0.8257 | **0.7155** | **+0.6873** |
| **Splicing** | 0.0511 | 0.0973 | **0.2910** | 0.3990 | 0.5179 | **0.4508** | **+0.3535** |
| **CopyMove** | 0.0086 | 0.0171 | **0.1797** | 0.3656 | 0.2611 | **0.3046** | **+0.2875** |

## 4. Độ bền vững trước nén JPEG (`Original, QF=90, 80, 75`)

| JPEG Quality | IoU | Precision | Recall | F1-score | F1_drop | F1_retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original** | 0.3665 | 0.5062 | 0.5706 | 0.5364 | 0.0000 | 100.00% |
| **QF=90** | 0.3597 | 0.4959 | 0.5670 | 0.5291 | 0.0074 | **98.62%** |
| **QF=80** | 0.3565 | 0.5147 | 0.5371 | 0.5256 | 0.0108 | **97.98%** |
| **QF=75** | 0.3481 | 0.5032 | 0.5304 | 0.5165 | 0.0200 | **96.27%** |

Nhờ không phụ thuộc vào hệ số DCT JPEG và được huấn luyện kèm dynamic JPEG augmentation (`QF ∈ [75, 100]`), MVSS-Net chỉ mất `0.0200` F1 tại `QF=75` (giữ **96,27%** hiệu năng gốc), bền vững hơn nhiều trước nén lại so với DTD (`run_01_dtd_cltd_weighted` giữ `81,65%`, giảm `0.1254` tại `QF=75`).

## 5. Phân tích lỗi & Benchmark suy luận
- **Phân bố lỗi trên 815 ảnh test (`test_per_sample_iou.csv`):**
  - `Generation` (`n=275`): `mean IoU = 0.5751`, `median = 0.6157`, `67,6%` đạt `IoU ≥ 0.5`, chỉ `2,2%` (`6` ảnh) bị `IoU = 0` và `0` ca bỏ sót trắng hoàn toàn.
  - `Splicing` (`n=270`): `mean IoU = 0.3494`, `median = 0.3019`, `36,7%` đạt `IoU ≥ 0.5`, `31,1%` (`84` ảnh) bị `IoU = 0`.
  - `CopyMove` (`n=270`): `mean IoU = 0.1431`, `median = 0.0000`, `68,5%` (`185` ảnh, gồm `69` ca complete FN) bị `IoU = 0` — tương đồng với điểm yếu của DTD do vùng dán giữ nguyên phông chữ và nền giấy.
  - Khác với DTD (Precision cao `~0,81`, lỗi chủ yếu là FN), MVSS-Net có **Precision thấp hơn (`0.5062`)**, tức xu hướng dự đoán lan viền (FP) nhiều hơn ở `CopyMove` và `Splicing`.
- **Benchmark (`FP32`, `batch_size = 1`, `N = 100`, Tesla T4):**
  - `Pre = 10,50 ms`, `Fwd = 88,17 ms`, `Post = 0,20 ms`, **`E2E mean = 98,87 ms`**, **`E2E P95 = 101,42 ms`**, **`Peak VRAM = 3.307,2 MB`**.
- **Giới hạn & Tích hợp ứng dụng:** Standalone adapter đã có tại `src/doctamper/models/mvss_net/` (hỗ trợ cả JPG và PNG, không cần `cv2`, tự sliding window `512/stride 384`). Khi tải checkpoint lớn (`561 MB`), VRAM và dung lượng lưu trữ cao hơn DTD (`257 MB`).
