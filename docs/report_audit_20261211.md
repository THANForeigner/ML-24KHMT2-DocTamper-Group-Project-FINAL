> Bản kiểm kê lịch sử ngày 11/12. Xem [kết quả cuối kỳ](../report/README.md) để biết các lần chạy được chọn.

# Kiểm kê repo và phần còn thiếu — 11/12/2026

## Kết luận

Repo có kết quả lịch sử của đủ năm mô hình và báo cáo `report/main.pdf`. Chưa có báo cáo cuối tích hợp các run mới và đáp ứng đầy đủ learning curves theo `ml-model.pdf`. PDF yêu cầu **ít nhất ba mô hình**, không yêu cầu năm lần huấn luyện mới hay đủ 30 epoch.

Kiểm tra này chỉ đọc/đối soát dữ liệu local và ghi bản kiểm kê; không gọi Colab, không khởi chạy training, không nghiệm thu suy luận web. `status.json` ghi `training` không chứng minh một tiến trình còn hoạt động.

## Trạng thái kết quả

| Mô hình | Kết quả lịch sử | Run mới có learning curves đầy đủ | Còn thiếu ở run mới |
|---|---|---|---|
| DTD | Có test và ảnh minh họa | `run_02_full_learning_curves`: 30 epoch, best 29; đủ Train/Val loss, F1, Accuracy | Ảnh dự đoán/ca lỗi từ chính checkpoint mới; tích hợp báo cáo |
| PSCC-Net | Có test và ảnh minh họa | `run_02_full_learning_curves`: 12 epoch, best 5; đủ Train/Val loss, F1, Accuracy | Ảnh dự đoán/ca lỗi từ chính checkpoint mới; tích hợp báo cáo |
| Swin-UPer | Có test và ảnh minh họa | `run_03_t4_full_learning_curves`: lưu 13 epoch, best 9 | Test checkpoint mới, confusion matrix, phân tích lỗi, chốt mô tả run bị gián đoạn hoặc tiếp tục huấn luyện |
| CAT-Net | Có test tổng hợp, biểu đồ training dạng PNG | Chưa có run mới đầy đủ; smoke không phải kết quả thực nghiệm | Chuỗi Train/Val metric từng epoch; raw history và confusion counts test của run lịch sử không có trong bản trích local |
| MVSS-Net | Có test và ảnh minh họa | Chưa có run mới đầy đủ; smoke không phải kết quả thực nghiệm | Train metric từng epoch và Val loss còn thiếu trong lịch sử; cần log gốc hoặc run mới để bổ sung |

Nguồn: `results/vietnam/<model>/<run>/metrics/`, `checkpoints/<model>/<run>/`.

Đã kiểm tra trực tiếp hai run mới DTD/PSCC: 815 sample key duy nhất, F1 tái tính từ TP/FP/FN khớp bảng All, tổng pixel Train/Val mỗi epoch đúng 2973/819 ảnh × 512² và SHA-256 best checkpoint khớp `metrics/test_lock.json`.

- DTD test F1 = 0.6995100294311393; checkpoint SHA-256 `ba7f14c462b0971add4324422b46223415257b21bf30d0a09b4b483870b2e07f`.
- PSCC test F1 = 0.2646982064613118; checkpoint SHA-256 `55191c3cc26a253f5c01ee65aab2b8aabdf35fa88ab70f493a59162ca1c85a75`.
- PSCC mới thấp hơn lịch sử: cần báo cáo trung thực và thảo luận; điểm thấp không làm mất tính hợp lệ của thí nghiệm.

## Đối chiếu tiêu chí bắt buộc

| Tiêu chí ml-model.pdf | Bằng chứng hiện tại | Việc còn lại |
|---|---|---|
| Giới thiệu bài toán | `report/sections/01_introduction.tex` | Rà nội dung sau khi chốt bộ run |
| Split, tỷ lệ, lý do và preprocessing | `data/vietnam_v02_manifest.csv`, `report/sections/02_data.tex` | Giữ rõ 2973/819/815 trên 4607 mẫu; cập nhật nguồn tải có thể tái lập |
| Ít nhất 3 mô hình, lý do, sơ đồ, tham số, activation | `report/sections/03_models.tex` | Đã có năm; kiểm tra mô tả cấu hình đúng run được chọn |
| Loss, optimizer/LR/scheduler, siêu tham số, cách tuning | `report/sections/04_training.tex`, `model_config.json` từng run | Viết lại batch/GPU/lịch thực tế cho run mới; không giữ nguyên cấu hình cũ rồi gán cho run mới |
| Loss và Accuracy hoặc metric khác trên cả Train/Val từng epoch | Run mới DTD/PSCC đủ; Swin đủ 13 epoch | Chốt mô hình thứ ba và đưa đường cong mới vào báo cáo; CAT/MVSS chưa đủ nếu giữ năm mô hình ngang hàng với cùng tiêu chí |
| Nhận xét hội tụ, overfit/underfit | Báo cáo cũ đã có phân tích theo log cũ | Phân tích lại Train/Val/Test của checkpoint đã chọn |
| Test metrics và confusion matrix | Lịch sử đủ test năm mô hình; confusion counts local có bốn; DTD/PSCC mới đủ counts | Đánh giá Swin mới; dựng ma trận từ counts; CAT cần counts gốc hoặc đánh giá lại nếu đưa vào cùng bộ đầy đủ |
| Ca dự đoán sai cụ thể và giả thuyết | Báo cáo có ảnh DTD lịch sử | Bổ sung minh họa/phân tích từ checkpoint mới; không đổi nhãn ảnh cũ thành kết quả mới |
| Bảng so sánh | `report/tables/overall.tex` dùng run cũ | Tạo lại bảng và cập nhật toàn bộ nhận xét/thứ hạng theo bộ run cuối |
| Caption, tiêu đề bảng, đơn vị, trích dẫn | Đã có trong nguồn LaTeX | Biên dịch lại và kiểm tra bản PDF sau cập nhật |

F1/IoU là metric phù hợp cho phân đoạn có mất cân bằng; không bắt buộc dùng Accuracy làm metric chính. Confusion matrix là nhị phân theo pixel, không phải ba lớp Generation/CopyMove/Splicing.

## Báo cáo cuối chưa được đồng bộ

- `report/main.pdf` là báo cáo lịch sử 28 trang; `report/sections/05_results.tex` vẫn dùng DTD F1 0.6835 và PSCC 0.3558, không phải hai run mới.
- `report/retraining/main.pdf` chưa tồn tại.
- Các câu khái quát “repo không có Train F1” trong báo cáo/README cần giới hạn cho các run lịch sử.
- Không ghép learning curves của run mới với test score, ảnh lỗi hoặc benchmark run cũ như cùng checkpoint.
- Thông tin nhóm và hai giảng viên đã có trong `report/metadata.tex`; mã môn Intro2ML và học kỳ/năm 2026–2027 chưa được người dùng xác nhận chính thức.

## Các vấn đề phụ trợ trong repo

1. `scripts/finalize_retraining_report.py` cố định năm mô hình, yêu cầu status completed và JPEG metrics. Chưa hỗ trợ trực tiếp báo cáo tối thiểu ba mô hình hoặc run Swin gián đoạn được chốt trung thực. Không sửa status thành completed chỉ để vượt điều kiện.
2. Script này chỉ tạo bảng ca lỗi từ CSV, chưa xuất ảnh dự đoán mới. Nó sao chép nguyên chương mô hình cũ và có đường dẫn phụ lục giả định chung run ID dù có `--run-map`; cần rà lại trước khi dùng cho báo cáo cuối.
3. Hai notebook `Group6_All5_Colab_AutoSave.ipynb` và `Group6_Parallel_Colab3_AutoSave.ipynb` đều nhúng snapshot 129 file. So sánh byte với local thấy lệch `.gitignore`, `scripts/colab_a100_prepare.py`, `scripts/colab_a100_worker.py`; chưa thể coi notebook đã chứa các sửa mới nhất. Không gọi Colab trong lần kiểm kê này.
4. App đã có registry/adapter năm mô hình, nhưng cấu hình checkpoint và nội dung experiments vẫn tham chiếu run lịch sử (`src/doctamper/config.py`, `src/doctamper/experiments.py`). Chưa tích hợp và nghiệm thu web với checkpoint mới.
5. README gốc vẫn gọi thư mục report là IEEE; `docs/README.md` trỏ tới `paper_analysis.md`, `code_walkthrough.md` không có; `results/README.md` nói chưa có kết quả được tạo/xác minh. Tài liệu chưa phản ánh trạng thái thật.
6. Link Kaggle dataset đã trả HTTP 404 trong lần chuẩn bị trước; local đã có dữ liệu được xác minh nhưng hướng dẫn tự tải/tái lập cần nguồn hoạt động và provenance rõ ràng. Không kiểm tra mạng lại trong bản kiểm kê này.
7. Có nhiều thay đổi uncommitted/untracked; artifact báo cáo, notebook, trainer và script mới chưa được đóng gói thành một phiên bản nộp nhất quán. Checkpoint/dataset lớn cần phương thức phân phối riêng, không mặc định đưa vào Git.

## Lộ trình tối thiểu để đáp ứng PDF

1. Chốt DTD mới + PSCC mới + Swin mới làm ba mô hình chính; kết quả CAT/MVSS lịch sử có thể để phần bổ sung với giới hạn rõ ràng.
2. Đánh giá best checkpoint Swin epoch 9 trên test; công bố run lưu 13 epoch rồi gián đoạn. Không bắt buộc huấn luyện thêm 17 epoch chỉ để đạt số 30, nhưng phải nêu rõ lý do dừng và giới hạn hội tụ.
3. Tạo curves Train/Val, ma trận nhầm lẫn, bảng test và ví dụ lỗi của các checkpoint đã chọn.
4. Cập nhật loss/cấu hình/GPU, phân tích hội tụ và Train–Val–Test, viết lại kết luận, biên dịch và rà PDF.
5. Sửa README, đường dẫn tái lập và đóng gói bản nộp.

Nếu vẫn giữ mục tiêu người dùng đã yêu cầu là **cả năm run mới**, cần hoàn tất/chốt Swin và có run CAT/MVSS đủ logging; sau đó làm các bước tích hợp tương tự. Đây là phạm vi rộng hơn mức tối thiểu của PDF.

JPEG robustness, latency/VRAM, ROC/AUROC, ablation và nhiều seed hữu ích theo giao thức dự án nhưng không phải yêu cầu bắt buộc được nêu trong `ml-model.pdf`. Không cần mở thêm các thí nghiệm này để lấp tiêu chí báo cáo cơ bản.
