# AirWrite trên trình duyệt

Web công khai: <https://hamanhtien2004.github.io/airwrite-calculator/>.
Mã nguồn: <https://github.com/Hamanhtien2004/airwrite-calculator>.

## Kiến trúc

```text
Camera → khung hình 640×480, lật gương
       → RGB → HSV → ngưỡng xanh → mở/đóng hình thái học
       → thành phần liên thông → lọc diện tích → trọng tâm → EMA
       → quản lý nét, nhấc bút, ngắt nét → Canvas trắng
Chuột / bút cảm ứng / cảm ứng ───────────→ Canvas trắng
Canvas → Web Worker: tách ký tự → chuẩn hóa 28×28
       → ONNX Runtime Web / WASM → CNN 14 lớp → top-3 beam search
       → người dùng kiểm tra / sửa → parser bốn phép toán → kết quả
```

`web/app.js` quản lý giao diện, camera, canvas và lịch sử hoàn tác. `web/core.js` chứa thuật toán ảnh và parser; `web/recognition-worker.js` chạy tách ký tự và suy luận ngoài luồng giao diện. Vite tạo gói tĩnh cho GitHub Pages; website không cần backend, khóa API hoặc dịch vụ nhận dạng bên ngoài. Không tải ảnh camera hay nét viết lên máy chủ. Mô hình và thư viện WASM được tải từ chính website.

## Thuật toán và mô hình

- Theo dõi bút: ngưỡng HSV theo thang OpenCV, mặc định H 95–130, S 120–255, V 70–255. Mở rồi đóng với kernel ellipse 5×5; chọn vùng hợp lệ có diện tích từ 150 đến 3.000 pixel; làm mượt vị trí bằng EMA hệ số 0,65.
- Quản lý nét: giữ Space/P hoặc bật công tắc để nhấc bút, mất dấu quá 0,35 giây để ngắt nét. Chặn bước nhảy lớn và giới hạn số đoạn nhằm tránh nối sai hoặc tăng bộ nhớ vô hạn.
- Tách ký tự: nhị phân hóa, thành phần liên thông, loại nhiễu, gộp các phần chồng lấn theo chiều ngang trên 50%, sắp từ trái sang phải. Giữ tỷ lệ, đưa nội dung vào vùng 20×20 trên nền 28×28 và căn trọng tâm.
- CNN: trọng số PyTorch đã huấn luyện được xuất sang ONNX opset 17. Cùng 14 lớp `0–9,+,-,*,/`, đầu vào `N×1×28×28`, đầu ra logits. Trọng số web là mô hình thật, không thay bằng quy tắc nhận dạng ví dụ.
- Beam search: kết hợp các lớp có điểm cao của từng ký tự, giữ tối đa ba biểu thức kèm tích điểm softmax. Điểm này chưa được hiệu chuẩn thành xác suất biểu thức đúng.
- Tính toán: parser đệ quy cho số, số âm, ngoặc và bốn toán tử; tôn trọng thứ tự nhân/chia trước cộng/trừ. Không dùng `eval()` hoặc `Function()` để thực thi biểu thức.

Mô hình ảnh chỉ có 14 lớp; dấu ngoặc và số thập phân hỗ trợ khi nhập văn bản. Ký tự chạm nhau, ánh sáng yếu, vật xanh khác trong phòng và chuyển nét chưa ngắt có thể làm sai nhận diện. Người dùng có thể chọn dự đoán khác và sửa biểu thức.

## Kiểm tra

```sh
npm run test:web
npm run build
npm run preview -- --port 4173
node tools/check_browser.mjs
node tools/check_web_interactions.mjs
```

Hai script trình duyệt sử dụng Chrome đã cài trên Windows qua Playwright. Kiểm tra camera tự động dùng nguồn video giả của Chromium để xác minh cấp quyền và vòng đời luồng; chất lượng theo dõi bút thật cần kiểm tra bằng webcam thực tế.

`web/tests/fixtures/python-parity.json` lưu đầu vào và kết quả chuẩn từ Python. Kiểm thử so khớp hộp ký tự và ảnh chuẩn hóa của JavaScript. Khi xuất ONNX, độ lệch logits lớn nhất so với PyTorch trên tám ví dụ kiểm tra là khoảng 7,63×10⁻⁶. Xem metadata tại `web/models/air_math_cnn.metadata.json`.

Các ví dụ tích hợp `25+14`, `12*8`, `9-3`, `8/2` được vẽ lên canvas rồi nhận diện thực bằng WASM. Chúng kiểm tra hoạt động xuyên suốt của ứng dụng; không dùng để công bố độ chính xác chung. Độ chính xác 98,8961% thuộc phép đánh giá ký tự trên 40.401 mẫu EMNIST/HASY, chưa phải độ chính xác biểu thức qua camera.

Kiểm tra bản bàn giao: **17 kiểm thử thuật toán web, 13 nhóm kiểm tra tương tác và 69 kiểm thử Python đạt**. Báo cáo trong `docs/web/browser-check.json` và `docs/web/interaction-check.json`. Benchmark Chrome trên khung tổng hợp 640×480 ghi nhận trung vị phần theo dõi bút giảm từ 46,0 xuống 14,2 ms; đầu ra mặt nạ trước/sau giống nhau. Đây là phép đo riêng CPU tracking, không bao gồm video, vẽ giao diện hay phần cứng camera. Xem phạm vi và từng mẫu tại `docs/web/tracking-benchmark.json`; có thể chạy lại bằng `node web/tests/benchmark-tracking-browser.mjs`.

## Triển khai

Workflow `.github/workflows/pages.yml` dùng Node 22, `npm ci`, kiểm thử web, build, tải artifact và triển khai GitHub Pages. Repository phải bật Pages với nguồn GitHub Actions. Không đặt credential hoặc token trong mã frontend.

`tools/prepare_web.mjs` đưa mô hình, WASM và hai bài thuyết trình vào `web/public` trước khi build. Các bản sao này được bỏ qua trong Git; bản nguồn nằm trong `web/models`, `presentations` và gói npm đã khóa bằng `package-lock.json`.
