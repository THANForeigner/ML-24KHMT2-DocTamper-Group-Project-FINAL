# Bàn giao CAT-Net: thư mục output và cách tính logging

Tài liệu này quy định đầu ra để chạy lại CAT-Net và đưa kết quả vào báo cáo
`ml-model.pdf`. Mỗi lần thí nghiệm mới dùng một `RUN_ID` riêng. Chạy tiếp một
thí nghiệm bị ngắt thì giữ nguyên `RUN_ID` và cấu hình để resume.

**Phân biệt triển khai:** runner `src/doctamper/training/retrain.py` đã ghi các
file đánh dấu **Có** bên dưới. Notebook
`notebooks/CATNET_VN_Kaggle_Training.ipynb` là pipeline lịch sử, mặc định output
ở `/kaggle/working/catnet`; nó **chưa được sửa trong lần bàn giao này** để tuân
thủ toàn bộ quy ước mới. Người tiếp tục notebook cần nối logging và export theo
tài liệu này. Không coi tài liệu là bằng chứng notebook đã chạy thành công.

## 1. Quy tắc đặt tên và thư mục gốc

Ví dụ:

```python
RUN_ID = "run_02_full_learning_curves"  # Run mới đầu tiên cho CAT-Net.
# Đổi thành run_03_... nếu đổi loss, batch, seed, LR hoặc thử cấu hình mới.
```

Giữ đúng cấu trúc bên dưới trong thư mục output của notebook. Khi bàn giao,
chép `results/` vào `results/` của repo và `checkpoints/` vào `checkpoints/`.
Các file cùng `RUN_ID` phải thuộc cùng một lần thí nghiệm.

```text
<OUTPUT_ROOT>/
├── results/
│   ├── vietnam/catnet/<RUN_ID>/
│   │   ├── model_config.json
│   │   ├── environment.json
│   │   ├── status.json
│   │   ├── README.md                         # Bổ sung bản tóm tắt run.
│   │   ├── metrics/
│   │   │   ├── train_history.csv
│   │   │   ├── training_summary.csv
│   │   │   ├── test_lock.json
│   │   │   ├── test_per_sample_iou.csv
│   │   │   ├── exp2_finetuned_metrics.csv
│   │   │   ├── pixel_confusion_matrix.csv     # Cần xuất thêm từ test counts.
│   │   │   ├── qualitative_cases.csv         # Cần xuất thêm.
│   │   │   ├── robustness_jpeg.csv
│   │   │   ├── test_Q90_per_sample.csv
│   │   │   ├── test_Q80_per_sample.csv
│   │   │   └── test_Q75_per_sample.csv
│   │   └── figures/
│   │       ├── training_curves.png
│   │       ├── pixel_confusion_matrix.png    # Cần xuất thêm.
│   │       └── qualitative/                 # Cần xuất thêm.
│   │           └── <sample_id>_<case>.png
│   └── retraining_logs/<RUN_ID>/
│       ├── setup.log                        # Notebook cần ghi.
│       ├── smoke_catnet.log                 # Notebook cần ghi.
│       ├── training_catnet.log              # Notebook cần ghi.
│       └── input_audit.json                 # Bản sao audit đầu vào.
└── checkpoints/catnet/<RUN_ID>/
    ├── best.pth
    └── last.pth
```

- **Kaggle:** ví dụ `OUTPUT_ROOT=/kaggle/working/catnet_full_logging`. Ghi file
  tại đây không bảo đảm tồn tại sau khi runtime bị thu hồi. Lưu notebook
  version/output; khi resume ở phiên mới, attach output phiên cũ rồi chép
  checkpoint và artifact cùng run sang thư mục working trước khi chạy tiếp.
- **Colab nếu người chạy chọn dùng:** output bền vững cần trỏ tới thư mục Drive
  đã mount. File chỉ ở `/content` có thể mất khi runtime bị thu hồi.
- **Local:** `OUTPUT_ROOT` là thư mục repo nếu dùng runner hiện có.
- Không đặt dataset, virtualenv, pretrained gốc hoặc cache vào thư mục kết quả
  của run. Không ghi đè các run lịch sử trong `results/vietnam/catnet/training/`
  và `results/vietnam/catnet/test/`.

## 2. Mỗi file lưu gì và vào lúc nào?

| File trong run | Nội dung | Thời điểm ghi | Runner hiện có |
|---|---|---|---|
| `model_config.json` | Loss, optimizer, LR/scheduler, batch vật lý/hiệu dụng, augmentation, seed, giới hạn epoch, patience, số tham số, manifest hash, pretrained hash và code hash | Khởi tạo run | Có |
| `environment.json` | Python, PyTorch, CUDA, GPU và VRAM | Khởi tạo/tiếp tục run | Có; phiên resume hiện ghi lại môi trường |
| `status.json` | Trạng thái và tiến độ; khi hoàn tất có best epoch, checkpoint hash, số epoch | Trong quá trình chạy/hoàn tất/lỗi | Có |
| `metrics/train_history.csv` | Một hàng mỗi epoch: optimization loss, Train/Val loss và metric, LR, thời gian, VRAM | Sau khi eval xong cả Train và Val | Có |
| `figures/training_curves.png` | Ba panel Loss, F1 và Accuracy; mỗi panel có Train và Validation | Sau mỗi epoch | Có |
| `best.pth` | Model state, epoch, Val F1 và cấu hình | Khi Val F1 tốt hơn tất cả epoch trước | Có |
| `last.pth` | Model, optimizer, scheduler, scaler, history và RNG để resume | Cuối mỗi epoch | Có; ghi file tạm rồi thay thế |
| `metrics/test_lock.json` | SHA-256 best checkpoint, best epoch, Val F1, ngưỡng và manifest hash | Sau chốt best, trước khi test | Có |
| `metrics/test_per_sample_iou.csv` | Mỗi ảnh test một hàng, có ID/loại và TP/FP/FN/TN cùng metric | Khi hoàn tất test Original | Có |
| `metrics/exp2_finetuned_metrics.csv` | All và ba loại sửa: IoU, Precision, Recall, F1, Accuracy | Khi hoàn tất test Original | Có |
| `metrics/training_summary.csv` | Best epoch, số epoch hoàn thành, best Val F1/IoU, tổng thời gian epoch, peak VRAM | Khi kết thúc train và các lượt test/JPEG | Có |
| `metrics/pixel_confusion_matrix.csv` và hình tương ứng | Ma trận 2×2 của pixel sạch/giả mạo | Từ CSV test sau đánh giá | Cần xuất thêm |
| `metrics/qualitative_cases.csv` và `figures/qualitative/` | ID, loại, IoU/F1, dạng lỗi; hình Tampered–GT–Prediction–Overlay | Sau đánh giá checkpoint best | Cần xuất thêm |
| `metrics/robustness_jpeg.csv`, `test_Q*_per_sample.csv` | Đánh giá độc lập Original/Q90/Q80/Q75 | Sau khi chốt best | Có; JPEG là phần bổ sung so với PDF |
| `README.md` | Run ID, người chạy, môi trường, trạng thái, lý do dừng, đường dẫn checkpoint và các giới hạn | Khi bàn giao, kể cả run dở | Cần bổ sung |

Console log không thay thế CSV. Notebook cần ghi stdout/stderr ra các file
`.log` nêu trên và hiển thị tiến độ để người chạy phát hiện lỗi.
`status.json` còn chữ `training` sau khi phiên ngắt không có nghĩa tiến trình
vẫn hoạt động; kiểm tra checkpoint và epoch cuối đã lưu.

Nếu cần giữ lịch sử môi trường qua nhiều phiên, lưu thêm
`environment_sessions/<timestamp>.json` và dependency lock từng phiên; không
thay thế bằng giả định các phiên dùng cùng GPU/thư viện.

## 3. Logging Train và Validation tính như thế nào?

### Dữ liệu và thời điểm đo

Giữ manifest `data/vietnam_v02_manifest.csv`: **2.973 Train / 819 Validation /
815 Test**. Đầu vào là ảnh `tampered`, nhãn là `roi_mask`. Không đưa ảnh
`originals` vào model; không đưa test vào quá trình chọn checkpoint.

Mỗi epoch thực hiện:

1. Train với augmentation và sampler; ghi `optimization_loss`.
2. Chuyển `model.eval()` và tắt gradient.
3. Chạy lại **toàn bộ 2.973 ảnh Train duy nhất**, không augmentation, không
   weighted sampler, không bỏ batch cuối; tính `train_loss` và Train metric.
4. Chạy **toàn bộ 819 ảnh Validation** với cùng quy tắc; tính `val_loss` và
   Validation metric.
5. Ghi history, curves, best checkpoint nếu cải thiện và last checkpoint.

Runner hiện tại đánh giá batch 1, tính loss trung bình theo số ảnh.
`optimization_loss` là trung bình loss theo số ảnh thực sự đi qua các batch
training, có augmentation và lấy mẫu lặp. Không dùng nó thay cho `train_loss`
ở chế độ eval khi so sánh Train–Validation.

**Loss CAT-Net:** Cross-Entropy hai lớp + Lovász-Softmax, tính FP32. Cấu hình
hiện có dùng AdamW, LR `1e-5`, weight decay `1e-4`, batch hiệu dụng 8, AMP cho
forward, đóng băng thống kê BatchNorm. Mặc định tối đa 30 epoch, patience 6,
seed 42. Batch vật lý mặc định 2; nếu đổi cấu hình thì ghi rõ và dùng run mới.
Runner có warmup/cosine; lưu cấu hình và LR thực tế mỗi epoch thay vì suy ra
lịch từ tên notebook cũ.

### Chuyển đầu ra thành dự đoán

- Softmax logits hai lớp; lấy xác suất lớp giả mạo.
- Dự đoán pixel giả mạo khi **`p > 0.5`**; `p == 0.5` thuộc nền.
- GT: pixel mask `> 127` là giả mạo, còn lại là nền.
- Kích thước đánh giá: 512×512; không đổi kích thước tùy tiện để giảm VRAM.

### Cộng counts rồi tính metric

```text
TP: dự đoán giả mạo, GT giả mạo
FP: dự đoán giả mạo, GT sạch
FN: dự đoán sạch,    GT giả mạo
TN: dự đoán sạch,    GT sạch

Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2*TP / (2*TP + FP + FN)
IoU       = TP / (TP + FP + FN)
Accuracy  = (TP + TN) / (TP + FP + FN + TN)
```

Metric toàn tập dùng **micro-average**: cộng TP/FP/FN/TN của mọi ảnh trước rồi
mới áp dụng công thức. Không lấy trung bình F1 từng ảnh hoặc trung bình F1 ba
loại làm điểm All. Nếu mẫu số bằng 0, trả 0. Lưu metric dạng tỷ lệ **0–1**,
thời gian bằng **giây**, VRAM theo **MiB** (runner đặt tên cột `peak_vram_mb`
nhưng chia byte cho `2**20`).

`train_history.csv` có các cột:

```text
epoch, optimization_loss, train_loss, val_loss, learning_rate,
epoch_duration_sec, cltd_q_min, peak_vram_mb,
train_tp, train_fp, train_fn, train_tn,
train_precision, train_recall, train_iou, train_f1, train_accuracy,
val_tp, val_fp, val_fn, val_tn,
val_precision, val_recall, val_iou, val_f1, val_accuracy
```

`cltd_q_min` là cột chung của runner nhiều mô hình; **CAT-Net hiện dùng JPEG
ngẫu nhiên đều Q75–100**, không được dùng tên cột này để tuyên bố đã chạy CLTD.
`epoch_duration_sec` hiện đo train + Train eval + Val eval, chưa gồm thời gian
vẽ hình/lưu checkpoint và test. `training_summary.csv` cộng các thời gian
này; không gọi đó là toàn bộ wall-clock phiên notebook.

## 4. Chọn checkpoint, test và confusion matrix

- Chọn `best.pth` theo **Validation micro-F1 cao nhất** tại ngưỡng 0,5.
  Hòa điểm thì giữ checkpoint tốt nhất trước đó; không chọn bằng test.
- Dừng sớm sau 6 epoch không cải thiện theo cấu hình CAT-Net hiện tại.
- `last.pth` dùng resume; `best.pth` dùng test. Không mặc định hai file là một.
- Sau khi chốt best, lưu `test_lock.json`, rồi test toàn bộ 815 ảnh.
- `test_per_sample_iou.csv` phải có đúng 815 `sample_key` duy nhất, khớp
  manifest test. Mỗi hàng có `sample_key`, `tamper_type`, `tp`, `fp`, `fn`,
  `tn`, `precision`, `recall`, `iou`, `f1`, `accuracy`.
- Bảng tổng hợp gồm `All`, `Generation` (275 ảnh), `CopyMove` (270),
  `Splicing` (270); mỗi hàng cộng counts trong nhóm rồi mới tính metric.

Confusion matrix theo pixel, **hàng = GT, cột = dự đoán**:

```text
                  Dự đoán sạch    Dự đoán giả mạo
GT sạch                 TN               FP
GT giả mạo              FN               TP
```

Hai lớp đầu ra là sạch/giả mạo. Generation/CopyMove/Splicing là nhóm phân tích,
không phải ba lớp đầu ra của CAT-Net.

Ảnh lỗi phải được suy luận bằng chính checkpoint có hash trong test lock.
Lưu ít nhất ca lỗi cụ thể theo ba kiểu sửa, kèm ID và IoU; chọn thêm ca tốt
để đối chiếu nếu cần. Giải thích rõ cách chọn ví dụ sau đánh giá, không gọi
chúng là mẫu ngẫu nhiên đại diện toàn bộ tập test.

## 5. Khi phiên bị ngắt hoặc chạy lại

- Giữ nguyên config/code và `RUN_ID` nếu resume; phục hồi model, optimizer,
  scheduler, scaler, RNG và history từ `last.pth`.
- Epoch ngắt giữa chừng chưa có checkpoint hoàn chỉnh sẽ phải chạy lại.
- Không chỉ load `best.pth` rồi tuyên bố đã resume đầy đủ optimizer/lịch học.
- Giữ `train_history.csv` có epoch liên tiếp, không append trùng hàng.
- Nếu đổi thí nghiệm/cấu hình, tạo `RUN_ID` mới; không trộn lịch sử hai run.
- Best/last checkpoint cần ghi file tạm rồi thay thế để giảm nguy cơ đọc file
  chưa hoàn tất. Không tự gán `completed` cho run còn thiếu test hoặc bị lỗi.
- Khi dừng do hết thời gian, ghi rõ số epoch và lý do. PDF không bắt buộc đủ
  30 epoch; phải phản ánh đúng quá trình đã chạy.

## 6. Checklist bàn giao kết quả vào repo

1. Gửi nguyên thư mục `results/vietnam/catnet/<RUN_ID>/`, không chỉ ảnh chụp
   màn hình notebook. Gửi log vận hành riêng cùng `RUN_ID`.
2. Gửi best/last checkpoint riêng hoặc link tải kèm SHA-256; trọng số bị
   `.gitignore` loại khỏi Git. Không nhét file trọng số vào thư mục figures.
3. Kiểm tra mỗi epoch Train có tổng counts `779354112`, Val `214695936`;
   test All có `213647360` pixel. Tất cả loss/metric phải hữu hạn.
4. Đối chiếu F1/IoU trong bảng tổng hợp với counts CSV; SHA-256 best khớp
   `test_lock.json`; các hình lỗi phải thuộc đúng checkpoint.
5. Bàn giao cả run dở với trạng thái rõ ràng nếu chưa hoàn tất; không thay
   bằng số liệu run cũ. PDF chính chỉ cập nhật khi đã đối soát.

**File gửi người chạy:** repo hiện tại + notebook Training/Test + dataset hoặc
nguồn truy cập hợp lệ. Kaggle dataset từng trả 404; cần chuẩn bị dataset trước
khi chạy dài. Chạy smoke ngắn và kiểm tra đủ cột CSV trước khi bật full run.
Smoke dùng 6 ảnh/split phải lưu riêng (`smoke_<RUN_ID>`), không tính vào kết quả
báo cáo. Với runner hiện tại, entry point đầy đủ là
`python -m doctamper.training.retrain --model catnet --run-id <RUN_ID>` sau khi
đã setup môi trường và `configs/retrain_sources.local.json`; xem
[LOCAL_RETRAINING.md](LOCAL_RETRAINING.md) cho phần setup.
