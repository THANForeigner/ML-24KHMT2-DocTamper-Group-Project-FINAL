# Swin-UPer Kaggle version 5: kiểm tra checkpoint từng epoch

Nguồn: https://www.kaggle.com/code/fazeisfaze/swin-uper?scriptVersionId=379844596

Ngày kiểm tra: 11/12/2026. Đã tải manifest công khai và kiểm tra trực tiếp
21 URL file thuộc `swin_uper_workspace/checkpoints/run_01_swin_uper_tuned/epochs/`.
Tất cả `epoch_001.pth` đến `epoch_021.pth` trả HTTP 206 cho request Range;
Content-Range xác nhận mỗi file 242.478.283 byte (khoảng 231,25 MiB).
Không thiếu epoch nào trong 21 epoch đã hoàn thành. Log run ghi early stopping
sau epoch 21, best epoch 14 và kiểm tra đủ 21/21 checkpoint.

`checkpoint_manifest.csv` là bản sao manifest nguồn, có SHA-256 do notebook
xuất. `file_availability.json` ghi kết quả kiểm tra truy cập/kích thước từng
file. Chưa tải toàn bộ khoảng 4,74 GiB trọng số để xác minh lại SHA-256 hoặc
nạp từng checkpoint; không đồng nhất việc file tồn tại với kiểm tra toàn bộ
nội dung file.

Các epoch snapshot dùng trọng số **FP16**; chỉ last.pth lưu trạng thái đầy đủ
để resume optimizer/scheduler/scaler/RNG theo code notebook. Có thể dùng các
snapshot để đánh giá bổ sung từng epoch, nhưng FP16 đã làm tròn trọng số nên
không khẳng định kết quả trùng tuyệt đối với metric FP32 của run gốc. Khi tái
đánh giá để dựng learning curves, cần công bố precision và đo Train/Val nhất
quán, không trộn số tái tính với log cũ như cùng điều kiện.
