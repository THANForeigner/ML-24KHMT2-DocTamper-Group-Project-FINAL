# CAT-Net v2 adapter

`CATNetAdapter(upstream=source_dir).load(checkpoint, device)` load full model
với strict keys/shapes. Loader import theo giao thức nhóm nhận
`doctamper.models.catnet.adapter:CATNetAdapter` và thư mục source qua biến
`CATNET_UPSTREAM`.

`predict_proba(image_bytes)` trả H×W float32 theo tọa độ JPEG đã mã hóa, cho
evaluator. `predict_with_warning` dùng tọa độ hiển thị EXIF và trả cảnh báo nếu
PNG được encode JPEG QF100 4:4:4. Overlay ở app cần hiển thị ảnh đã áp EXIF
tương ứng. Hỗ trợ JPEG RGB/grayscale và PNG tối đa 4096 pixel mỗi chiều.
Ảnh lớn được cắt tile 512 với stride 384, pooling xác suất trung bình ở vùng
chồng lấp.

Đầu vào RGB [B,3,H,W] được scale từ [0,255] về [-1,1]. DCT [B,21,H,W] được
one-hot theo `min(abs(DCT_Y),20)`. Q-table [B,1,8,8] của component Y
đi vào stream DCT, giữ liên hệ với dấu vết lượng tử của cùng ảnh. Hai stream
gộp ở nhiều mức HRNet trước khi xuất logits hai lớp. Nội suy bilinear về
resolution mục tiêu rồi softmax class 1 để thu xác suất.

DCT input cung cấp thông tin nén mà RGB đơn lẻ có thể bỏ sót. Cả hai tín hiệu
có thể yếu khi ảnh đã nén nhiều lần, bị resize, hoặc vùng giả mạo quá nhỏ.
Dự đoán ROI hình chữ nhật của Vietnam V02 có ranh giới nhãn khác mask bám nét chữ.
