# Swin-UPer: resume qua Colab CLI ngày 11/12/2026

Đợt triển khai mới dùng phiên `group6-swin-resume-t4-20261211`, T4 high RAM.
Cấp quyền Drive và kiểm tra ghi đã hoàn tất. Trạng thái triển khai local tại
`results/retraining_logs/swin_resume_colab_20261211/deployment.json`.

- Run giữ nguyên: `run_03_t4_full_learning_curves`.
- Khôi phục 13 epoch đã lưu, resume từ epoch 14; best ban đầu ở epoch 9,
  bộ đếm không cải thiện 4/7. Early stopping có thể sớm nhất sau epoch 16
  nếu các epoch tiếp theo đều không cải thiện.
- Giữ nguyên trainer SHA-256, mã mô hình, cấu hình và batch vật lý 4 / hiệu dụng
  16. Khôi phục model/optimizer/scheduler/scaler/RNG/history từ last.pth.
- Hai checkpoint được kiểm tra SHA-256 sau khi truyền; baseline epoch 13 phải
  sao lưu lên Drive trước bước tối ưu mới.
- Controller `scripts/colab_swin_resume.py` chạy ở tiến trình tách khỏi CLI;
  mất WebSocket không đồng nghĩa job chết và không kích hoạt trả runtime.
- MVSS-Net tiếp tục ở GPU local, không chạy trong phiên Colab này.

## Nơi xem tiến độ và lấy kết quả

Drive: `MyDrive/DocTamper_Group6_Swin_Resume_20261211/`.

```text
resume_setup_status.json       # Cài đặt và audit dữ liệu.
resume_job_status.json         # Verify / baseline backup / smoke / train / completed / lỗi.
resume_lineage.json            # Nguồn checkpoint, history và môi trường ban đầu.
resume_controller.py           # Bản controller dùng thực tế, được lưu khi launch.
resume_controller.log          # Log controller.
resume_smoke.log               # Smoke test tách biệt.
resume_training.log            # Log train/test của worker.
resume_history_before.csv      # 13 epoch gốc để đối chiếu.
resume_checkpoint_manifest.json # Size/hash checkpoint được chuyển từ local.
resume_source_snapshot.tar.gz  # Snapshot trainer và model gốc.
workspace/
  results/vietnam/swin_uper/run_03_t4_full_learning_curves/
    metrics/train_history.csv  # Lịch sử nối tiếp từ epoch 1; Train/Val loss/F1/IoU/Accuracy/counts.
    figures/training_curves.png
    metrics/test_lock.json
    metrics/test_per_sample_iou.csv
    metrics/exp2_finetuned_metrics.csv
    metrics/robustness_jpeg.csv
    status.json
  checkpoints/swin_uper/run_03_t4_full_learning_curves/
    best.pth
    last.pth
    best.pth.sha256
    last.pth.sha256
```

Worker sao lưu đồng bộ sau mỗi checkpoint cuối epoch và lần nữa khi kết thúc.
Một epoch chỉ có thể phục hồi khi checkpoint đã ghi và sao lưu xong; giữa epoch
bị ngắt thì chạy lại epoch đó. Cần xem log `CHECKPOINT_BACKUP_COMPLETE` và đối
chiếu hash, không suy ra đã backup chỉ từ epoch trong status.

Controller giữ runtime khi job lỗi để chẩn đoán. Nó cũng giữ runtime sau khi
hoàn tất để thu kết quả; sau khi đã xác minh kết quả bền vững trên Drive và tải
về local, dừng đúng phiên bằng `colab stop -s group6-swin-resume-t4-20261211`.
Không dùng watchdog cũ để suy ra lỗi job từ lỗi kết nối CLI.

Bản sao kết quả local chỉ cập nhật khi có bước tải/đối soát; không mặc định
file local thay đổi theo file trên Drive. Các file status chỉ là snapshot,
cần kiểm tra timestamp và PID khi xác nhận job hiện vẫn hoạt động.
