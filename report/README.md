# Báo cáo mô hình của Nhóm 6

[Bản PDF cuối kỳ](main.pdf) được biên dịch từ [main.tex](main.tex) theo [yêu cầu môn học](../ml-model.pdf) và [template FIT-HCMUS](https://github.com/lenbui/report-template) tại commit d1705c3da2405fa530c34c5e6355623c9bddf763.

- [Thông tin bìa](metadata.tex) gồm 5 thành viên và 2 giảng viên. Intro2ML và học kỳ I năm học 2026–2027 là thông tin suy ra từ thư mục học phần và thời điểm làm bài.
- [Kiến trúc DTD](sections/03_models.tex) có sơ đồ, kích thước đặc trưng và diễn giải từ JPEG đến mặt nạ.
- [Đối chiếu tiêu chí](REQUIREMENTS.md), [các lần chạy](../results/README.md) và [SHA-256 nguồn số liệu](asset_provenance.json).

## Biên dịch từ thư mục gốc

Chạy `make -C report` với XeLaTeX, latexmk, BibTeX, Times New Roman và Consolas hoặc Noto Sans Mono. Các bảng và hình đã có sẵn. Chạy `make -C report clean` để dọn tệp trung gian.

## Tái tạo số liệu và hình

1. Cài pandas, NumPy và Matplotlib. Chạy `python report/generate_assets.py` để kiểm tra mã mẫu, số pixel, chỉ số tổng hợp, lịch sử từng epoch và tạo bảng, ma trận nhầm lẫn, đường cong học cùng danh sách hash nguồn.
2. Nếu cần xuất lại hình hai ca lỗi, dùng môi trường CUDA theo [hướng dẫn training](../docs/training/LOCAL_RETRAINING.md), cấu hình đường dẫn trong `configs/retrain_sources.local.json` và chuẩn bị checkpoint tốt nhất của bốn run 02. Chạy `python report/export_cases.py`. Script kiểm tra SHA-256 của checkpoint và đối chiếu từng dự đoán với TP/FP/FN/TN đã lưu.
3. Chạy `make -C report` sau khi tạo lại hình.

Bốn lần chạy mã 02 cung cấp Train/Validation đầy đủ và test tương ứng. Riêng Swin-UPer dùng [21 bản trọng số FP16](../results/vietnam/swin_uper/run_01_swin_uper_tuned/reconstructed_learning_curves/README.md) để tính lại đường cong. Việc chọn epoch và kết quả test dùng số liệu gốc của chính lần chạy mã 01. Các điểm JPEG của Swin lấy từ bảng tổng hợp đã lưu. Bốn mô hình còn lại có thêm CSV từng ảnh cho mỗi mức nén.

[Nhật ký thực nghiệm trước đây](EXPERIMENT_NOTES.md) được giữ để đối chiếu lịch sử. Các hình trình chiếu cũ nằm trong [docs/slides](../docs/slides/).
