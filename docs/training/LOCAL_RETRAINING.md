# Chạy lại 5 mô hình để bổ sung learning curves

Báo cáo dùng bốn lần chạy mã 02 và 21 checkpoint Swin-UPer mã 01. Xem [nguồn báo cáo](../../report/README.md) để tái tạo biểu đồ mà không huấn luyện lại. Hướng dẫn dưới đây mô tả hàng đợi huấn luyện độc lập.

## Phạm vi

- Dataset Vietnam V02 theo manifest cố định 2.973/819/815. Preflight local đã kiểm tra toàn bộ 9.214 file tampered/mask: đủ file, tất cả hash khớp manifest.
- Khởi tạo từ **pretrained gốc**, không dùng các checkpoint đã fine-tune trên Vietnam V02 để huấn luyện lại.
- GPU local: RTX 4060 Laptop 8 GB, CUDA torch 2.9.1+cu128. Chạy tuần tự từng mô hình.
- Trong báo cáo, batch vật lý của DTD, PSCC và MVSS là 2, của CAT và Swin là 4. Batch hiệu dụng DTD/CAT/MVSS là 8, PSCC là 6 và Swin là 16.
- Tối đa 30 epoch, checkpoint theo val micro-F1, early stopping patience 6 (CAT) hoặc 7 (còn lại). DTD run cũ không dừng sớm; run mới có early stopping, nên không giả định hai run giống hệt nhau.

## Logging đầy đủ và cách tính

Sau mỗi epoch, chạy eval trên **toàn bộ 2.973 ảnh Train duy nhất, không augmentation/sampler**, rồi 819 ảnh Validation. Hai tập dùng cùng chế độ eval và loss; lưu `train_loss`, `val_loss`, `train_f1`, `val_f1`, IoU, Precision, Recall, Accuracy và confusion counts. `optimization_loss` được lưu riêng vì đo trong train mode trên ảnh augment/sampled. Nhờ vậy có thể so sánh Train–Validation một cách rõ ràng.

Ngưỡng pixel nghiêm ngặt `p > 0.5`, cộng confusion counts trước khi tính metric. Accuracy pixel được bổ sung nhưng F1/IoU vẫn là metric chính do foreground thưa. MVSS-Net được tính thêm validation loss đầy đủ.

FP16 autocast cho forward, loss FP32; PSCC-Net dùng FP32 cả forward/backward để tránh tràn số tại SCCM, gradient clipping norm 1.0. CAT-Net đóng băng thống kê BatchNorm như run cũ. Swin/CAT warmup được triển khai theo epoch trong runner local. CLTD DTD cập nhật qmin mỗi epoch dựa trên số bước optimizer đã hoàn thành và được đồng bộ khi worker được tạo lại. Các điều chỉnh này lưu trong model_config; không được ghép learning curves của run mới với test score của run cũ.

## Chạy

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements-training.txt
# Cấu hình local đã chuẩn bị tại configs/retrain_sources.local.json (không commit).
.venv/bin/python scripts/retrain_all.py
```

Queue smoke cả 5 trên 6 ảnh mỗi split trước khi train đầy đủ. Smoke chỉ xác minh forward/backward, eval, checkpoint/reload và logging; không phải kết quả báo cáo. Queue dừng khi một mô hình lỗi, không tự giảm resolution hoặc bỏ qua mô hình để coi như thành công.

- Queue/log: `results/retraining_logs/run_02_full_learning_curves/`
- Trạng thái: `queue_status.json`; log riêng `smoke_<model>.log`, `training_<model>.log`.
- Kết quả: `results/vietnam/<model>/run_02_full_learning_curves/`
- Trọng số: `checkpoints/<model>/run_02_full_learning_curves/{best,last}.pth`

Chạy lại cùng lệnh sẽ resume từ `last.pth` tại cuối epoch, gồm optimizer/scheduler/scaler và trạng thái RNG. Epoch bị ngắt giữa chừng sẽ được chạy lại từ checkpoint cuối epoch trước. Cấu hình hoặc trainer thay đổi sẽ bị từ chối resume cùng run ID.

Sau khi chốt best checkpoint, ghi test lock rồi mới chạy test (Original và JPEG Q90/Q80/Q75 từ cùng encoder OpenCV). Lưu CSV per-sample có cả TP/FP/FN/TN và các bảng tổng hợp. Chưa tự tuyên bố nghiệm thu ứng dụng, benchmark hay image-level classification chỉ từ việc hoàn tất training.

## Báo cáo sau khi chạy xong

Hàng đợi cho năm mô hình cùng chuẩn log gọi script riêng [finalize_retraining_report.py](../../scripts/finalize_retraining_report.py) để tạo PDF trong thư mục report/retraining. [Báo cáo chính](../../report/main.pdf) có quy trình riêng để đọc đúng lịch sử Swin-UPer trên Kaggle. Xem [hướng dẫn biên dịch](../../report/README.md).
