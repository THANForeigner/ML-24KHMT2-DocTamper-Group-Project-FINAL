# pscc_net / run_01_pscc_finetune

Trạng thái: completed (2026-12-08T01:54:53.317920).

## Provenance

- Project commit: `61dcafd7fac27b71ac1cceb838fa8ad082f96bf4`
- PSCC-Net commit: `53e5ff77d8dc5feddda060cd085f9b765761f816`
- Dataset manifest SHA-256: `9ee03b7ab70657ee20170a1d998bb314a82d48ef8292cd24aca9d6a021fe5f4f`
- best.pth SHA-256: `f5e7387d8f3365dc4b3648b6b0126f69e36d9adcdfaff143b9456ba30aae0eb8`
- last.pth SHA-256: `763496e5537f4a83875628ff7259f8c124f728ceac7a5de486438af813155126`
- Seed: 42. GPU: Tesla T4. Chi tiết: environment.json, model_config.json.

## Giới hạn

- Mask là Rectangle ROI, không phải mask pixel chính xác.
- Không kiểm tra được donor leakage của Splicing (thiếu metadata).
- Bỏ DetectionHead nên không có điểm phân loại cấp ảnh.
- Ảnh lớn được chia tile 512, mỗi tile không thấy ngữ cảnh ngoài tile; app chưa giới hạn kích thước ảnh.
- representative_ids/benchmark_ids của repo (data/) khác danh sách DTD đã dùng trong notebook của DTD.
- Bộ JPEG trùng hash với DTD.
