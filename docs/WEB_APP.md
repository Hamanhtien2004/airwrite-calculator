# AirWrite trên trình duyệt

Web công khai: <https://hamanhtien2004.github.io/airwrite-calculator/>.
Mã nguồn: <https://github.com/Hamanhtien2004/airwrite-calculator>.

## Kiến trúc

```text
Camera → khung hình 640×480, lật gương
       → MediaPipe Hand Landmarker: 21 điểm khớp
       → ngón trỏ: viết / mở tay: nhấc bút / nắm tay: chốt lệnh
       → làm mượt, quản lý nét → Canvas trắng
Chuột / bút cảm ứng / cảm ứng ───────────→ Canvas trắng
Canvas → Web Worker: tách ký tự → chuẩn hóa 28×28
       → ONNX Runtime Web / WASM → CNN 14 lớp → top-3 beam search
       → người dùng kiểm tra / sửa → parser bốn phép toán → kết quả
```

`web/app.js` quản lý giao diện, camera, canvas và lịch sử hoàn tác. Chế độ mặc định là **Bàn tay**: `web/hand-tracking-worker.js` chạy MediaPipe, còn `web/hand-gesture.js` chuyển các điểm khớp thành thao tác viết và chốt. Worker bàn tay là **classic worker** để trình nạp WASM dùng được `importScripts`; bundle `vision.js`, các tệp WASM và mô hình đều nằm trên chính website.

`web/core.js` chứa thuật toán ảnh và parser; `web/recognition-worker.js` chạy tách ký tự và CNN ngoài luồng giao diện. Vite tạo gói tĩnh cho GitHub Pages; website không cần backend, khóa API hoặc dịch vụ nhận dạng bên ngoài. Không tải ảnh camera hay nét viết lên máy chủ.

## Cử chỉ bàn tay

1. **Bật camera** và đợi bộ theo dõi sẵn sàng. Chế độ bàn tay tự cho phép viết; các điểm khớp và trạng thái hiện trực tiếp trên video.
2. **Giơ riêng ngón trỏ**, gập các ngón còn lại. Tư thế ổn định ít nhất **80 ms** mới tạo nét theo đầu ngón trỏ; mở bàn tay để nhấc bút và chuyển nét.
3. **Nắm tay ít nhất 450 ms** để chốt một biểu thức có nét và chạy nhận diện. Giữ nguyên nắm tay chỉ chốt một lần. Trạng thái chốt vẫn được giữ khi mất dấu tạm thời; tư thế khác nắm tay phải hiện ổn định **120 ms** để cho phép chốt lần tiếp theo.
4. Khi nhận diện xong, **giơ ngón trỏ để viết phép tiếp theo trên bảng mới**. Kết quả trước vẫn hiện trong lúc viết; không phải bấm Xóa sau mỗi phép tính.

Mở tay, mất dấu hoặc nhấc bút không được coi là chốt lệnh. Nút tạm dừng, công tắc nhấc bút và phím giữ Space/P chặn cả nét camera lẫn thao tác chốt. Nắm tay khi bảng trống không gửi ảnh nhận diện. Khi đang nhận diện, ứng dụng chờ kết quả trước khi nhận nét cho phép mới.

## Thuật toán và mô hình

- Theo dõi tay: MediaPipe Tasks Vision **0.10.32**, Hand Landmarker chạy CPU ở chế độ VIDEO, một bàn tay. Ba ngưỡng detection, presence và tracking đều là **0,5**. Bộ điều khiển dùng góc khớp và khoảng cách theo kích thước lòng bàn tay, có xét độ sâu, để phân biệt ngón trỏ, nắm tay và tư thế nhấc bút; làm mượt EMA hệ số **0,5**.
- Quản lý nét: mất dấu tay ngắt nét ngay; khoảng cách khung trên **250 ms** hoặc bước nhảy quá lớn hủy tính liên tục của cử chỉ. Giới hạn số điểm tránh tăng bộ nhớ vô hạn. Mất dấu không kích hoạt nhận diện.
- **Bút xanh** là chế độ tùy chọn, cần bấm **Cho phép viết** riêng. Chế độ này dùng ngưỡng HSV OpenCV H 95–130, S 120–255, V 70–255, mở/đóng hình thái học và lọc diện tích 150–3.000 pixel. Nó có thể bắt nhầm vật cùng màu; chế độ bàn tay không tự chuyển sang HSV khi tải mô hình lỗi.
- Tách ký tự: nhị phân hóa, thành phần liên thông, loại nhiễu, gộp các phần chồng lấn theo chiều ngang trên 50%, sắp từ trái sang phải. Giữ tỷ lệ, đưa nội dung vào vùng 20×20 trên nền 28×28 và căn trọng tâm.
- CNN: trọng số PyTorch đã huấn luyện được xuất sang ONNX opset 17. Cùng 14 lớp `0–9,+,-,*,/`, đầu vào `N×1×28×28`, đầu ra logits. Trọng số web là mô hình thật, không thay bằng quy tắc nhận dạng ví dụ.
- Beam search: kết hợp các lớp có điểm cao của từng ký tự, giữ tối đa ba biểu thức kèm tích điểm softmax. Điểm này chưa được hiệu chuẩn thành xác suất biểu thức đúng.
- Tính toán: parser đệ quy cho số, số âm, ngoặc và bốn toán tử; tôn trọng thứ tự nhân/chia trước cộng/trừ. Không dùng `eval()` hoặc `Function()` để thực thi biểu thức.

Mô hình ảnh chỉ có 14 lớp; dấu ngoặc và số thập phân hỗ trợ khi nhập văn bản. Ký tự chạm nhau, ánh sáng yếu, tay bị che khuất và chuyển nét chưa ngắt có thể làm sai nhận diện. Người dùng có thể chọn dự đoán khác và sửa biểu thức. Nguồn mô hình và mã băm nằm trong [web/models/README.md](../web/models/README.md).

## Kiểm tra

```sh
npm run test:web
npm run build
npm run preview -- --port 4173
node tools/check_browser.mjs
node tools/check_web_interactions.mjs
node tools/check_hand_tracking.mjs
```

Các script trình duyệt sử dụng Chrome đã cài trên Windows qua Playwright. **32 kiểm thử web đạt** ở bản cử chỉ hiện tại, gồm thuật toán ảnh, parser, quy tắc cử chỉ, chốt một lần, mất dấu và hai lượt viết liên tiếp.

`check_hand_tracking.mjs` tải ảnh cử chỉ thật từ bộ tài nguyên MediaPipe và kiểm tra mã băm. Nó chạy **mô hình thật** trên ảnh ngón trỏ, nắm tay, mở tay, giơ ngón cái và chữ V, có lật gương và xoay ảnh. Kiểm tra luồng camera đưa các ảnh này qua `canvas.captureStream`, xác minh tạo nét, ngắt nét, chốt một lần, bảng mới và gửi lệnh tiếp theo; không thay bằng điểm khớp hoặc kết quả CNN giả. Ảnh nét mẫu `25+14` được nhận diện thành `39` khi chốt bằng ảnh nắm tay. Báo cáo và ảnh bằng chứng mặc định nằm trong `presentations/.build/hand-tests/`.

Đây là kiểm tra ảnh và nguồn camera được điều khiển trong trình duyệt, **chưa xác minh trực tiếp webcam, ánh sáng và tư thế tay của người dùng**. Nó không đo độ chính xác nhận cử chỉ trên nhiều người, cũng không chứng minh độ chính xác phép tính do người dùng viết trong không gian. Các script còn kiểm tra vòng đời luồng, từ chối quyền camera, lỗi tải mô hình và vật xanh chuyển động không tạo nét trong chế độ bàn tay.

`web/tests/fixtures/python-parity.json` lưu đầu vào và kết quả chuẩn từ Python. Kiểm thử so khớp hộp ký tự và ảnh chuẩn hóa của JavaScript. Khi xuất ONNX, độ lệch logits lớn nhất so với PyTorch trên tám ví dụ kiểm tra là khoảng 7,63×10⁻⁶. Xem metadata tại `web/models/air_math_cnn.metadata.json`.

Các ví dụ tích hợp `25+14`, `12*8`, `9-3`, `8/2` được vẽ lên canvas rồi nhận diện thực bằng WASM. Chúng kiểm tra hoạt động xuyên suốt của ứng dụng; không dùng để công bố độ chính xác chung. Độ chính xác 98,8961% thuộc phép đánh giá ký tự trên 40.401 mẫu EMNIST/HASY, chưa phải độ chính xác biểu thức qua camera.

Các báo cáo trình duyệt và tương tác được ghi vào thư mục đầu ra của script; bằng chứng cũ trong `docs/web/` cần đọc theo phạm vi từng báo cáo. Benchmark HSV trên khung tổng hợp 640×480 trước đây ghi nhận trung vị 14,2 ms, không phải tốc độ MediaPipe hay tốc độ webcam thực tế. Xem phạm vi tại `docs/web/tracking-benchmark.json`; có thể chạy lại bằng `node web/tests/benchmark-tracking-browser.mjs`.

## Triển khai

Workflow `.github/workflows/pages.yml` dùng Node 22, `npm ci`, kiểm thử web, build, tải artifact và triển khai GitHub Pages. Repository phải bật Pages với nguồn GitHub Actions. Không đặt credential hoặc token trong mã frontend.

`tools/prepare_web.mjs` đưa hai mô hình, WASM và hai bài thuyết trình vào `web/public` trước khi build; đồng thời tạo bundle MediaPipe cho classic worker. Các bản sao này được bỏ qua trong Git; bản nguồn nằm trong `web/models`, `presentations` và các gói npm đã khóa bằng `package-lock.json`. `npm run build` tự chạy bước chuẩn bị; khi chạy dev lần đầu cần `node tools/prepare_web.mjs`.
