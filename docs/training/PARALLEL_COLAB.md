# Local + Colab T4 high RAM

Theo yêu cầu người dùng, dùng **Colab CLI**, không dùng gcloud.

- Local: DTD đang chạy được giữ nguyên; sau đó PSCC-Net (FP32).
- Colab T4 high RAM: Swin-UPer, CAT-Net, MVSS-Net; không train trùng local.
- File chạy đủ 5 khi dùng riêng một runtime: `notebooks/Group6_All5_Colab_AutoSave.ipynb`.
- File dùng cho phân chia hiện tại: `notebooks/Group6_Parallel_Colab3_AutoSave.ipynb`.

Hai notebook tự tải dataset, pretrained và dependencies, audit hash ảnh/mask, smoke test,
log Train/Validation loss/F1/IoU/Accuracy, chọn checkpoint theo validation, test + JPEG,
và lưu Drive sau mỗi epoch. Không chứa credentials hoặc trọng số nhúng.

Drive: `MyDrive/DocTamper_Group6_Colab_20261211/`.
Local dùng `run_02_full_learning_curves`; Colab dùng `run_03_t4_full_learning_curves`.
Controller `scripts/parallel_colab_collector.py` thu hồi exports qua CLI, trả runtime,
đợi hai mô hình local và tạo PDF tổng hợp với mapping run theo từng mô hình.

Máy local cần tiếp tục bật và không sleep vì vừa huấn luyện vừa chạy controller CLI.
Ngắt máy local không dừng kernel Colab đã chạy, nhưng sẽ ngắt việc thu hồi/tổng hợp tự động.
Checkpoint Colab vẫn được lưu Drive theo từng epoch.

## Chế độ sao lưu hiện tại khi chưa mount lại Drive

Runtime đầu đã được cấp quyền Drive nhưng bị trả sau lỗi smoke test; runtime thay thế yêu cầu
xác minh Drive mới. Trong khi chờ, job có thể chạy với `DOCTAMPER_LOCAL_MIRROR=1`:
checkpoint đầy đủ sau mỗi epoch được đóng gói, chia chunk 24 MiB và tải về local qua Colab CLI,
kiểm tra SHA-256 rồi mới giải nén. Nếu Drive được mount lại, worker tự chuyển thêm bản sao
vào thư mục Drive ở epoch tiếp theo; việc mirror local vẫn tiếp tục.

Link Kaggle hiện trả HTTP 404 khi tải mới. Job hiện tại dùng bản dữ liệu local đã kiểm tra hash,
chuyển lên Colab bằng CLI và kiểm tra lại toàn bộ manifest. Notebook chạy riêng ưu tiên ZIP
đã có sẵn trên Drive (đã hoạt động trong lượt chuẩn bị đầu) trước khi thử Kaggle.
File all-5 dùng `run_04_all5_full_learning_curves` và thư mục Drive riêng để tránh trộn với job phân chia.
