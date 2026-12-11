# Trọng số CNN

`air_math_cnn.pth` là checkpoint PyTorch CPU cho 14 lớp theo thứ tự `0,1,2,3,4,5,6,7,8,9,+,-,*,/`. Checkpoint có `state_dict`, `classes` và metadata dữ liệu/đánh giá. Bộ nạp dùng `weights_only=True`, kiểm tra lớp và cấu trúc trọng số. Chỉ nạp mô hình từ nguồn bạn biết.

Độ chính xác thực đo, số mẫu từng lớp và ma trận nhầm lẫn được ghi trong `air_math_cnn.metrics.json`. Đây là đánh giá ký tự trên bộ test, không phải độ chính xác toàn biểu thức viết trước camera. Lượt huấn luyện được ghi ở `training.log`; nguồn và checksum dữ liệu ở `../data/download_provenance.json`.

Nếu trọng số chưa tồn tại, ứng dụng vẫn mở được bảng vẽ và bộ tính, đồng thời báo chưa có mô hình. Xem README dự án và `docs/DATASETS.md` để huấn luyện. Không có cơ chế giả lập dự đoán bằng mô hình ngẫu nhiên.
