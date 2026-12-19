> Bản kiểm kê lịch sử ngày 11/12. Xem [kết quả cuối kỳ](../report/README.md) để biết các lần chạy được chọn.

# Kiểm tra figures của các run lịch sử — 11/12/2026

## Phạm vi và kết luận

Đã kiểm tra đọc/giải mã 47 PNG thuộc các run lịch sử, loại smoke ra khỏi kết quả;
không có file hỏng. Bốn PDF biểu đồ trong `report/figures/` đều đọc được và có
một trang. Đã xem trực quan learning curves của cả năm mô hình, ảnh failure
của DTD/PSCC/Swin/MVSS và confusion matrix DTD. Số lượng file nhiều không đồng
nghĩa đầy đủ tiêu chí `ml-model.pdf`.

Kết luận: **chưa đủ**, chủ yếu thiếu metric Train trong learning curves,
Val loss MVSS, ảnh lỗi CAT-Net và hình confusion matrix pixel thống nhất.
Một số phần có thể xuất lại từ CSV mà không huấn luyện.

## Kiểm kê theo mô hình

| Mô hình/run lịch sử | PNG | Learning curves | Ví dụ tốt/xấu/đại diện | Hình confusion matrix |
|---|---:|---|---|---|
| DTD `run_01_dtd_cltd_weighted` | 11 | 30 epoch; Train/Val loss, chỉ Val F1/IoU; thiếu Train metric | Có cả ba loại hình; có CSV ca lỗi | Có nhưng **cấp ảnh**, không phải pixel |
| PSCC `run_01_pscc_finetune` | 7 | 28 epoch; Train/Val loss, chỉ Val metrics; thiếu Train metric | Có cả ba loại hình; có CSV ca lỗi | Chưa có PNG ma trận pixel; có counts để vẽ |
| Swin `run_01_swin_uper_tuned` | 8 | 21 epoch; Train/Val loss, chỉ Val F1/IoU, thêm LR; thiếu Train metric | Có cả ba loại hình; có CSV ca lỗi | Chưa có PNG ma trận pixel; có counts để vẽ |
| MVSS `run_01_mvssnet_weighted` | 5 | 13 epoch; chỉ Train loss và Val F1/IoU; thiếu Val loss và Train metric | Có cả ba loại hình, nhưng thiếu CSV ca lỗi và nhãn sample ID trong grid | Chưa có PNG ma trận pixel; có counts để vẽ |
| CAT-Net `training/` và `test/` | 16 | CAT-02/CAT-03 có Train/Val loss và Val metrics dạng PNG; thiếu Train metric, raw history CSV không có trong bản trích local | **Chưa có ảnh qualitative** trong repo; notebook Training/Test cũng không có output PNG nhúng | Chưa có ma trận pixel; thiếu per-sample counts trong bản trích local |

CAT-Net 16 PNG gồm nhiều run/pilot/overfit; không được tính chúng thành 16 hình
của một checkpoint duy nhất. Các hình tuning, JPEG, IoU distribution,
finetune comparison, ROC/PR/false positive là phần bổ sung; không thay thế
learning curves có đủ Train/Validation theo epoch.

## Đối soát nội dung hình

### Learning curves

- Legend và đường vẽ xác nhận cả năm mô hình đều chưa có Train F1/Accuracy.
- MVSS `metrics/train_history.csv` có Val loss rỗng ở cả 13 hàng; đây là thiếu
  log gốc, không phải lỗi renderer. Không thể vẽ thêm đường Val loss hợp lệ từ
  CSV hiện tại.
- CSV DTD/PSCC/Swin có Train/Val loss nhưng chỉ Val F1/IoU. Vẽ lại hình không
  khôi phục được Train metric từng epoch; cần log gốc hoặc run được logging mới.
- CAT-02/CAT-03 chỉ có raster training chart trong repo. Không suy ngược số
  liệu chính xác từng epoch bằng cách đọc tọa độ ảnh.

### Hình dự đoán và ca lỗi

DTD, PSCC, Swin và MVSS đều có năm cột Original/Tampered/GT/Pred/Overlay.
Nhìn thấy các dạng lỗi bỏ sót, sai vị trí và dự đoán dư; mask đen ở một ca bỏ
sót không tự nó chứng tỏ file hỏng.

Đã đối chiếu `qualitative_cases.csv` của DTD (12 hàng), PSCC (18), Swin (18)
với `test_per_sample_iou.csv` cùng run: sample key đều có trong test; IoU,
Precision và Recall khớp. Các ca failure trong CSV là ca IoU thấp nhất theo
loại, đúng với cách chọn đã mô tả.

MVSS có ảnh tốt/xấu/đại diện nhưng không có `qualitative_cases.csv` local.
Code notebook chọn ca min/max IoU theo loại, tuy nhiên grid không in sample
ID nên bản PNG hiện tại chưa đủ tự truy lại ca cụ thể thuận tiện. Cần xuất
metadata ID/IoU và chú thích tương ứng, hoặc tạo lại hình từ đúng checkpoint
nếu vẫn dùng kết quả lịch sử.

Khi đưa vào PDF, giữ sample ID, IoU và giải thích màu overlay trong caption.
Không ép grid đại diện 12 hàng vào một trang làm chữ quá nhỏ; có thể chia
trang hoặc crop vùng sửa. Probability heatmap hữu ích nhưng không bắt buộc
được nêu trong PDF yêu cầu.

### Confusion matrix

DTD `figures/confusion_matrix.png` chứa hai ma trận **cấp ảnh** trên 815 ảnh
sạch + 815 ảnh giả, với ngưỡng diện tích. Nó không phải ma trận pixel của 815
ảnh tampered; không dùng lẫn với điểm micro-F1 phân đoạn. Nhãn
`Validation-selected` trên ảnh cũ cần đọc cùng giới hạn hiệu chỉnh ngưỡng đã
nêu trong `report/sections/05_results.tex`.

Chưa có hình 2×2 pixel riêng trong các thư mục figure lịch sử. Có thể dựng
không cần training từ `test_per_sample_iou.csv` của DTD/PSCC/Swin/MVSS:

```text
                 Pred sạch     Pred giả
GT sạch             TN            FP
GT giả              FN            TP
```

DTD thiếu cột TN nhưng có thể tính `TN = 815*512^2 - TP - FP - FN` khi tổng
hợp. Các mô hình còn lại lưu TN trực tiếp. Báo cáo hiện có bảng counts gộp
bốn mô hình trong `report/tables/pixel_confusion.tex`; nên bổ sung hình 2×2
để đọc nhầm lẫn dễ hơn. CAT-Net cần counts gốc hoặc đánh giá lại checkpoint,
không suy counts từ metric đã làm tròn.

## Những gì đã có trong nguồn báo cáo

- Sơ đồ kiến trúc năm mô hình được vẽ trực tiếp bằng TikZ tại
  `report/sections/03_models.tex`; không thiếu chỉ vì không có PNG riêng.
- Sơ đồ ứng dụng cũng là TikZ, tại `report/sections/06_discussion.tex`.
- `report/figures/learning_curves.pdf`, `comparison.pdf`, `robustness.pdf`,
  `image_confusion.pdf` đọc được. `image_confusion.pdf` vẫn là cấp ảnh DTD.
- `dtd_failures.png`, `dtd_good.png`, `catnet_learning.png` trong report có
  hash byte khớp chính xác ảnh nguồn lịch sử tương ứng.
- Phần lỗi của PDF hiện chỉ chèn hình DTD; ảnh PSCC/Swin/MVSS có trong repo
  nhưng chưa được chèn vào phần đó. PDF không quy định số ảnh bắt buộc cho
  mỗi mô hình, tuy nhiên bổ sung ca lỗi cho các mô hình chính sẽ giúp so sánh.

## Việc nên làm tiếp

1. Dùng full Train/Val curves từ các run mới để đáp ứng tiêu chí bắt buộc;
   giữ các hình lịch sử dưới đúng run/nhãn, không đổi tên thành kết quả mới.
2. Xuất ma trận pixel 2×2 từ counts cùng checkpoint. Bước này không cần train.
3. Bổ sung CAT-Net qualitative và confusion counts trong lần chạy lại.
4. Với kết quả mới DTD/PSCC và các run MVSS/Swin đang tiếp tục, xuất lại ảnh
   lỗi từ **chính best checkpoint mới**. Generic trainer hiện tự tạo curves
   và test CSV, chưa tự tạo qualitative grid hay hình confusion matrix.
5. Khi chốt PDF, cập nhật caption, nguồn run/checkpoint, sample ID, đơn vị,
   cỡ chữ và nhận xét. Không ghép learning curve mới với ảnh lỗi/test cũ.

Lần kiểm tra này không huấn luyện, không suy luận lại mô hình, không sửa
artifact lịch sử và không tác động hai job local/Colab đang chạy.

## Bổ sung: checkpoint Swin trên Kaggle

Sau kiểm kê local, đã kiểm tra nguồn Kaggle do người dùng cung cấp: version 5
có đủ 21 snapshot FP16, epoch 001–021, ngoài bản best/last. Các checkpoint
này chưa có trong bản trích local ban đầu. Chúng tạo thêm lựa chọn tái đánh
giá từng epoch để bổ sung learning curves, cần nêu rõ ảnh hưởng làm tròn FP16
và giữ Train/Val cùng điều kiện. Xem [bằng chứng kiểm tra file](audits/swin_kaggle_v5/README.md).
