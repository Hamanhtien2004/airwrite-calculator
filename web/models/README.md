# Mô hình dùng trong bản web

## Theo dõi bàn tay

Tệp `hand_landmarker.task` là gói **MediaPipe Hand Landmarker float16, phiên bản 1** tải từ kho mô hình chính thức của Google:

- Nguồn: [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task).
- Kích thước: **7.819.105 byte**.
- SHA-256: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.

Ứng dụng dùng `@mediapipe/tasks-vision` **0.10.32**, chạy CPU trong classic worker, chế độ VIDEO và một bàn tay. Mô hình trả 21 điểm khớp; logic ngón trỏ để viết và nắm tay để chốt nằm riêng trong [hand-gesture.js](../hand-gesture.js). Tệp này phục vụ theo dõi tay, không nhận diện chữ số hay phép toán.

## Nhận diện chữ viết

`air_math_cnn.onnx` là CNN đã huấn luyện của dự án, xuất từ checkpoint PyTorch sang ONNX opset 17. Mô hình nhận ảnh `N×1×28×28`, trả logits cho 14 lớp `0–9,+,-,*,/`. [Metadata](air_math_cnn.metadata.json) ghi thứ tự lớp, mã băm ONNX và checkpoint, phạm vi đánh giá và sai số so với PyTorch. Độ chính xác ký tự trong metadata không phải độ chính xác biểu thức viết qua webcam.

## Chuẩn bị tài nguyên tại máy

Sau `npm ci`, chạy `node tools/prepare_web.mjs` để sao chép hai tệp mô hình vào `web/public/models/`, WASM từ các gói npm vào `web/public/vendor/` và tạo `vendor/mediapipe/vision.js`. `npm run build` tự thực hiện bước này. Mô hình, mã worker và WASM được phục vụ cùng website; khung hình camera không gửi tới dịch vụ Google. Các thư mục bản sao và `dist/` không phải nguồn mô hình để chỉnh sửa.
