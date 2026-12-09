# CAT-Net v2 trên Vietnam Document Forgery V02

## Tóm tắt

Fine-tuning trên tài liệu tiếng Việt nâng pixel micro-F1 của CAT-Net v2 từ **0,1945** lên **0,5486** trên 815 ảnh test giả mạo. CAT-02, dùng JPEG augmentation với QF lấy đều, được chọn trước khi mở tập test theo kết quả validation. CAT-03 dùng CLTD đạt F1 **0,5183** ở checkpoint tốt nhất trên validation. Khi so hai checkpoint ở cùng 2.232 bước optimizer, CLTD nâng F1 từ **0,4474** lên **0,4763**. Kết luận về CLTD vì vậy phụ thuộc vào cách chọn checkpoint. [Bảng số liệu theo loại giả mạo](test/cat-02-c0fd4011c0e8/metrics/comparison_by_tamper_type.csv) · [Ablation cùng ngân sách](test/cat-02-c0fd4011c0e8/metrics/ablation_metrics.csv)

## Mô hình và phần thực hiện của nhóm

CAT-Net của Kwon và cộng sự kết hợp một nhánh RGB với một nhánh phân tích dấu vết nén JPEG để định vị vùng bị chỉnh sửa. Thực nghiệm dùng kiến trúc **CAT_full v2** và checkpoint segmentation của upstream tại commit `5eb85900b0e72423c95a8d41bc835b86c8671f8a`. Adapter kiểm tra tên và shape của các tensor khi tải. Lần chạy ghi nhận đủ **114.263.810** tham số, với độ bao phủ 100%. [Bài báo CAT-Net](https://arxiv.org/abs/2108.12947) · [Mã upstream tại commit đã pin](https://github.com/mjkwon2021/CAT-Net/tree/5eb85900b0e72423c95a8d41bc835b86c8671f8a) · [Cấu hình mô hình và hash trọng số](test/cat-02-c0fd4011c0e8/model_config.json)

Nhóm xây dựng pipeline Kaggle, adapter suy luận, kiểm tra split và quy trình fine-tuning trên Vietnam V02. RGB, hệ số DCT và bảng lượng tử được lấy từ cùng byte stream JPEG. RGB được chuẩn hóa về `[-1, 1]`. Hệ số DCT kênh Y được mã hóa one-hot thành 21 kênh theo `min(abs(DCT_Y), 20)`. Hai nhánh HRNet hợp nhất đặc trưng đa phân giải. Đầu ra được nội suy về kích thước mục tiêu và lấy xác suất lớp giả mạo qua softmax. Adapter ghép tile 512 pixel với stride 384 cho ảnh lớn, lấy trung bình xác suất ở vùng chồng lấp. [Adapter](../../../src/doctamper/models/catnet/README.md) · [Mã CAT-Net của nhóm](../../../src/doctamper/models/catnet/)

## Thiết lập thực nghiệm

Vietnam V02 dùng split cố định và mask ROI hình chữ nhật. Các số liệu phân đoạn được tính ở kích thước 512 × 512. Hai ảnh trùng hash được ghi nhận trong test. Kiểm tra hash ảnh và các dấu hiệu nguồn có sẵn chưa phát hiện trùng giữa các split. Metadata donor thiếu nên kiểm tra rò rỉ theo donor còn giới hạn. [Bảng phân bố dữ liệu](training/dataset_distribution.csv) · [Giao thức của nhóm](../../../docs/experiment_protocol.md) · [Vietnam V02 trên Kaggle](https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02)

| Split | Generation | CopyMove | Splicing | Tổng |
| --- | ---: | ---: | ---: | ---: |
| Train | 1.227 | 1.167 | 579 | 2.973 |
| Validation | 282 | 269 | 268 | 819 |
| Test | 275 | 270 | 270 | 815 |

CAT-01 dùng trọng số gốc để đo zero-shot. CAT-02 và CAT-03 fine-tune toàn bộ mô hình từ cùng checkpoint nguồn với seed 42, weighted sampling theo loại giả mạo, AdamW, CE + Lovász-Softmax, AMP, batch vật lý 2 và batch hiệu dụng 8. Thử học thuộc 24 ảnh ở FP32 đạt điều kiện tại LR `1e-5` sau khi `1e-4` thất bại. Pilot AMP chọn `1e-5` thay vì `5e-6` theo F1 validation. Cả hai cấu hình có xác suất tái nén 50%. CAT-02 lấy đều QF nguyên từ 75 đến 100. CAT-03 hạ dần cận dưới QF từ 100 xuống 75 theo số bước optimizer, với hai lần lấy mẫu lồng nhau để ưu tiên QF cao trong dải đang mở. [Cấu hình training](../../../configs/catnet/) · [Kết quả kiểm tra học thuộc](training/overfit_attempts.csv) · [Kết quả pilot](training/pilot_trials.json) · [Cài đặt CLTD](../../../src/doctamper/models/catnet/cltd.py)

Checkpoint được chọn theo micro-F1 trên toàn bộ validation ở ngưỡng pixel 0,5. Hai run dừng sau 23 epoch, với checkpoint tốt nhất đều ở epoch 17. Kaggle ghi nhận Python 3.13.16, PyTorch 2.11.0+cu130 và Tesla T4. Thời gian từng run khoảng 4,56–4,57 giờ, peak VRAM khoảng 3.856–3.865 MB theo log. Notebook Test đọc evaluation lock trước khi suy luận. Bảng dưới dùng ngưỡng pixel chung 0,5. Ngưỡng pixel 0,2 được khảo sát trên validation và lưu riêng trong lock. [Tóm tắt training](training/training_summary.csv) · [Môi trường](training/environment.json) · [Evaluation lock](training/evaluation_lock.json)

| Run training | Chính sách JPEG | Best epoch | Val micro-F1 | Val IoU |
| --- | --- | ---: | ---: | ---: |
| CAT-02 · `cat-02-a84bfc7d9e9f` | Uniform | 17 | **0,5768** | **0,4053** |
| CAT-03 · `cat-03-019626ee9083` | CLTD | 17 | 0,5725 | 0,4011 |

![Loss và metric validation theo epoch của CAT-02](training/figures/CAT-02-train_history.png)

## Kết quả test

IoU, precision, recall và F1 được tính bằng cách cộng confusion counts theo pixel trước khi tính tỷ lệ. Dòng *All* gộp tất cả 815 ảnh. Các checkpoint *matched* được lưu sau cùng 2.232 optimizer updates để đo ảnh hưởng của lịch JPEG ở cùng ngân sách. [Bảng đầy đủ theo loại giả mạo](test/cat-02-c0fd4011c0e8/metrics/comparison_by_tamper_type.csv) · [Danh sách run test](test/run_summary.json)

| Thí nghiệm | Run ID | IoU | Precision | Recall | Micro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| CAT-01 · zero-shot | `cat-01-f82aaafdd114` | 0,1077 | 0,3026 | 0,1433 | 0,1945 |
| CAT-02 · Uniform, best val | `cat-02-c0fd4011c0e8` | **0,3780** | **0,6632** | 0,4678 | **0,5486** |
| CAT-03 · CLTD, best val | `cat-03-fd811dd311c9` | 0,3498 | 0,6018 | 0,4552 | 0,5183 |
| CAT-02-matched · Uniform | `cat-02-matched-f136cf3f3529` | 0,2882 | 0,4264 | **0,4706** | 0,4474 |
| CAT-03-matched · CLTD | `cat-03-matched-2d410197bd52` | 0,3126 | 0,6255 | 0,3846 | 0,4763 |

Fine-tuning tăng F1 **35,41 điểm phần trăm** từ CAT-01 đến CAT-02. CAT-02 định vị Generation tốt nhất và có recall thấp nhất ở CopyMove. Trong bốn ảnh CopyMove đại diện được cố định trước, CAT-02 trả mask rỗng cho cả bốn. Một ca Generation có vùng dự đoán khoảng 2,10% ảnh nhưng IoU bằng 0, cho thấy mô hình có thể phát hiện nhầm vị trí. Những ví dụ này được tổng hợp từ `qualitative_cases.csv` của gói Test. [Phân bố IoU của CAT-02](test/cat-02-c0fd4011c0e8/figures/iou_distribution.png)

| Nhóm test | Ảnh | F1 CAT-01 | F1 CAT-02 | F1 CAT-03 |
| --- | ---: | ---: | ---: | ---: |
| Generation | 275 | 0,1411 | **0,7351** | 0,7188 |
| CopyMove | 270 | 0,1638 | **0,3396** | 0,2758 |
| Splicing | 270 | 0,2862 | **0,4195** | 0,3958 |

### Độ bền khi tái nén JPEG

Tập test được đánh giá trên byte gốc và ba bản tái nén độc lập ở QF 90, 80 và 75. Tất cả điều kiện dùng cùng ảnh, mask và ngưỡng pixel. Evaluation lock ghi OpenCV 4.14.0 và chroma subsampling mặc định của encoder. [Lock và encoder](training/evaluation_lock.json)

| Thí nghiệm | Original F1 | QF 90 F1 | QF 80 F1 | QF 75 F1 |
| --- | ---: | ---: | ---: | ---: |
| CAT-01 | 0,1945 | 0,1861 | 0,1148 | 0,0949 |
| CAT-02 | **0,5486** | **0,5491** | **0,5212** | **0,4990** |
| CAT-03 | 0,5183 | 0,5134 | 0,4716 | 0,4468 |
| CAT-02-matched | 0,4474 | 0,4172 | 0,4087 | 0,3873 |
| CAT-03-matched | 0,4763 | 0,4503 | 0,4049 | 0,3989 |

CAT-02 dẫn đầu ở cả bốn điều kiện. Ở cặp cùng số bước, CLTD tăng 2,90 điểm phần trăm trên ảnh gốc và 1,16 điểm tại QF 75, trong khi QF 80 giảm 0,38 điểm. Mỗi biến thể được báo cáo từ một seed, nên mức chênh lệch này chưa cho biết độ ổn định qua các lần huấn luyện. [CSV robustness của CAT-02](test/cat-02-c0fd4011c0e8/metrics/robustness_jpeg.csv) · [Ablation cùng số bước](test/cat-02-c0fd4011c0e8/metrics/ablation_metrics.csv)

![IoU và F1 của CAT-02 theo chất lượng JPEG](test/cat-02-c0fd4011c0e8/figures/robustness_curve.png)

### Suy luận và giới hạn

Benchmark CAT-02 trên Tesla T4 với FP32, batch 1 và 100 ảnh 512 × 512 đo trung bình **185,4 ms/ảnh**, P95 **190,0 ms** và peak VRAM **635,1 MB**. Smoke test của adapter đạt với JPG, PNG, ảnh lớn/EXIF và lỗi decode có kiểm soát. PNG được nén thành JPEG QF 100 (4:4:4) và trả cảnh báo. Tích hợp chọn CAT-Net trên website chưa được nghiệm thu. [Benchmark](test/cat-02-c0fd4011c0e8/metrics/inference_benchmark.csv) · [Smoke test](test/cat-02-c0fd4011c0e8/metrics/application_smoke_test.csv)

Giao thức dành ảnh `originals` cho audit và đối chiếu trực quan. Các chỉ số FPR ảnh sạch, phân loại ảnh, ROC/PR và biến thể fine-tuning có ảnh sạch chưa có kết quả theo giao thức này. Gói Test cũng chưa có kết quả chạy CAT-05 (đổi sampling) hoặc CAT-06 (đổi loss). ROI hình chữ nhật đánh giá vùng sửa theo khung nhãn, nên không đo trực tiếp độ khớp với nét chữ thật. [Giao thức của nhóm](../../../docs/experiment_protocol.md)

Các benchmark gốc của CAT-Net và Table 4 của Qu et al. dùng dữ liệu và thiết lập khác. Báo cáo này ghi kết quả chạy trên Vietnam V02. Kết quả DTD lưu trong repo thuộc lần chạy lịch sử riêng và cần xác nhận lock, encoder và phạm vi dữ liệu trước khi đối chiếu trực tiếp. [Qu et al., CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Qu_Towards_Robust_Tampered_Text_Detection_in_Document_Image_New_Dataset_and_CVPR_2023_paper.pdf) · [Run DTD tiếng Việt](../dtd/run_01_dtd_cltd_weighted/MODEL_REPORT.md)

## Tái lập và đối soát

1. Mở notebook Training trên Kaggle, bật GPU và gắn Vietnam V02. Chạy các cell theo thứ tự. Chế độ online lấy upstream và trọng số đã pin. Chế độ offline dùng các asset và wheelhouse đã gắn vào notebook. Với phiên huấn luyện bị ngắt, đặt `resume_root` trỏ tới output Training trước. [Notebook Training](../../../notebooks/CATNET_VN_Kaggle_Training.ipynb)
2. Gắn output Training đã khóa và Vietnam V02 vào notebook Test. Nếu có nhiều output, đặt `training_bundle` tới đúng thư mục chứa `evaluation_lock.json`. Notebook kiểm tra hash trước khi dùng các checkpoint đã chọn. [Notebook Test](../../../notebooks/CATNET_VN_Kaggle_Test.ipynb)
3. Tải output Test đầy đủ và chạy bộ đối soát. Lệnh dưới đã trả `PASS` khi chạy trên bản lưu `resume-v3/catnet-test`, gồm kiểm tra inventory, tính lại metric robustness từ confusion counts và kiểm tra các mảng dự đoán đại diện. [Script đối soát](../../../scripts/verify_catnet_artifacts.py)

```bash
PYTHONPATH=src python scripts/verify_catnet_artifacts.py /path/to/catnet-test
```

Thư mục `training/` và `test/` lưu bản trích từ output Kaggle để đọc báo cáo trên GitHub. Bản trích gồm bảng tổng hợp, biểu đồ, thông số môi trường, cấu hình và evaluation lock. Gói Kaggle đầy đủ phục vụ chạy lại validator và xem kết quả theo từng ảnh. Hai notebook nhúng đúng nội dung nguồn đã khóa. Hai file khởi tạo package dùng chung ở nhánh chính đã thay đổi sau lần chạy, nên khi đối soát hash nguồn hãy dùng bản snapshot xuất từ Training. Trọng số `.pth` và `.pth.tar`, tập ảnh, hình minh họa chứa ảnh tài liệu và dự đoán theo từng mẫu được lưu bên ngoài Git theo quy ước của dự án.
