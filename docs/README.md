# Tài liệu dự án

- [Kiểm kê báo cáo ngày 11/12/2026](report_audit_20261211.md): bản lịch sử trước khi chốt số liệu.
- [Kiểm tra figures lịch sử](figure_audit_20261211.md): kiểm kê trước khi chạy lại.
- [Yêu cầu báo cáo](../ml-model.pdf): tiêu chí chính thức; yêu cầu ít nhất ba mô hình.
- [Nguồn báo cáo FIT-HCMUS](../report/README.md): cách biên dịch báo cáo cuối kỳ.
- [Giao thức thí nghiệm](experiment_protocol.md): split, chọn checkpoint, seed và điều kiện so sánh.
- [Metric, robustness và phân tích lỗi](metrics_robustness_error_analysis.md): phân tích các artifact DTD lịch sử.
- [Bàn giao notebook CAT-Net](training/CATNET_HANDOFF.md): file cần gửi và logging phải kiểm tra trước khi chạy.
- [Huấn luyện local](training/LOCAL_RETRAINING.md): setup và resume bằng script.
- [Chạy local/Colab song song](training/PARALLEL_COLAB.md): tài liệu vận hành trước đây; không có nghĩa phiên Colab hiện đang hoạt động.

Không ghép test score/ảnh minh họa của run cũ với learning curves run mới như cùng checkpoint. Các artifact smoke chỉ kiểm tra pipeline, không thay thế đánh giá đầy đủ.
