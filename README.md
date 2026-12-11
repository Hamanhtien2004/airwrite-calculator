# AirWrite: viết trong không gian và giải toán

Ứng dụng viết phép tính bằng **ngón trỏ trước webcam**, nhận diện chữ viết tay bằng CNN và tính kết quả. Bản **web chạy trực tiếp trên trình duyệt** dùng MediaPipe để theo dõi bàn tay: giơ ngón trỏ để viết, nắm tay để chốt phép tính rồi viết tiếp. Chế độ bút xanh và bản desktop Python dùng đầu bút/nắp bút **màu xanh dương**. Camera, nét viết và suy luận mô hình được xử lý trên thiết bị; không cần máy chủ nhận diện.

Bản bàn giao có trọng số đã huấn luyện thật trong `models/air_math_cnn.pth`: **98,8961% trên 40.401 mẫu test**, vượt mục tiêu 98,5%; riêng ký hiệu toán học đạt 99,2519% trên 401 mẫu. **69 kiểm thử Python đạt**. Các số liệu này đánh giá ký tự trên bộ dữ liệu; độ chính xác biểu thức viết trực tiếp trước webcam cần đo riêng. Xem [báo cáo đối chiếu và nghiệm thu](docs/NGHIEM_THU.md) và [báo cáo mô hình](models/air_math_cnn.metrics.json).

## Dùng bản web

**[Mở AirWrite trên GitHub Pages](https://hamanhtien2004.github.io/airwrite-calculator/)** · [Kho mã nguồn](https://github.com/Hamanhtien2004/airwrite-calculator)

1. Mở trang bằng Chrome hoặc Edge; bấm **Bật camera**, cấp quyền và đợi thấy các điểm khớp trên bàn tay. Giữ cả bàn tay đủ sáng, nằm trọn trong khung hình.
2. **Giơ riêng ngón trỏ**, gập các ngón còn lại và di chuyển để viết. Mở bàn tay để nhấc bút khi chuyển nét. Camera nhận tay xong sẽ tự cho phép viết bằng cử chỉ.
3. **Nắm tay khoảng 0,5 giây** để chốt một phép tính và chạy nhận diện. Giữ nguyên nắm tay chỉ gửi một lệnh; mất dấu tay không được coi là chốt lệnh.
4. Kiểm tra các dự đoán, chọn dự đoán khác hoặc sửa trực tiếp biểu thức nếu cần. **Giơ ngón trỏ lần nữa để viết phép tiếp theo trên bảng mới**; kết quả trước vẫn được giữ lại trong lúc viết.

Nút **Tạm dừng viết** và công tắc **Nhấc bút / tạm dừng** cho phép dừng thao tác camera. Bạn cũng có thể giữ Space/P để nhấc bút, chọn phép tính mẫu hoặc kéo chuột/ngón tay trực tiếp trên bảng rồi bấm **Nhận diện & tính**. Chế độ **Bút xanh** là tùy chọn riêng, cần bấm **Cho phép viết** sau khi đã nhận đúng vị trí đầu bút; vật màu xanh khác có thể gây nhiễu ở chế độ này.

Mô hình MediaPipe Hand Landmarker và mô hình ONNX được tải cùng website, chạy bằng WebAssembly trong các Web Worker. Webcam cần HTTPS hoặc localhost. Có thể dùng bảng viết và bộ tính khi không cấp quyền camera. Nếu chưa thấy các điểm khớp trên tay, điều chỉnh ánh sáng và vị trí tay trước; trạng thái **Chưa thấy bàn tay** không thể tạo nét hoặc chốt lệnh. Hai bài thuyết trình có thể tải tại mục Về AirWrite trên web hoặc từ thư mục [presentations](presentations).

![Giao diện web AirWrite](docs/web/desktop.png)

## Chạy và xây dựng web tại máy

Cần Node.js 22 và npm:

```sh
npm ci
npm run test:web
npm run build
npm run preview -- --port 4173
```

Mở `http://127.0.0.1:4173/`. Khi phát triển, chạy `node tools/prepare_web.mjs` rồi `npm run dev`. Bản build nằm trong `dist/`; đường dẫn tài nguyên tương đối hỗ trợ GitHub Pages dưới tên repository. Mỗi lần đẩy lên nhánh `main`, workflow [pages.yml](.github/workflows/pages.yml) tự kiểm thử, build và triển khai.

Xem [kiến trúc, thuật toán và cách kiểm tra web](docs/WEB_APP.md). Tệp ONNX đã xuất sẵn trong repository. Để xuất lại và đối chiếu mô hình, cài `requirements-export.txt`, chuẩn bị dữ liệu theo [hướng dẫn dữ liệu](docs/DATASETS.md), rồi chạy `python tools/export_onnx.py`.

## Hai file thuyết trình

- [Giới thiệu sản phẩm](presentations/AirWrite_Gioi_Thieu_San_Pham.pptx): bài toán, trải nghiệm, demo, kết quả và giới hạn.
- [Công nghệ và thuật toán](presentations/AirWrite_Cong_Nghe_Thuat_Toan.pptx): theo dõi HSV, tách ký tự, CNN, beam search, bộ tính và kiến trúc web.

## Mở ứng dụng desktop

Trên máy hiện tại, nhấp đúp **`run.cmd`** trong thư mục này. Môi trường Python 3.9.18 và các thư viện đã được cài vào `.venv`; không cần cài lại mỗi lần.

Hoặc dùng PowerShell:

```powershell
Set-Location -LiteralPath 'D:\vẽ trong khooomg gian\Air_Writing_Math_Calculator'
.\.venv\Scripts\python.exe -X utf8 main_app.py
```

Ứng dụng chờ bạn bấm **Bật camera**. Nếu máy có nhiều camera:

```powershell
.\run.cmd --camera 1
```

Để mở camera ngay khi khởi động, thêm `--start-camera`. Để kiểm tra luồng xử lý bằng video:

```powershell
.\run.cmd --video '..\1796990667685_788978932788723373_7803180202880868628.mp4'
```

Video gốc là cảnh quay hội thảo có màn hình trình diễn; chế độ video chỉ dùng kiểm tra kỹ thuật đọc khung hình, không phải dữ liệu camera sạch để đánh giá độ chính xác theo dõi.

## Cách viết trên bản desktop bằng bút xanh

1. Đặt camera trước mặt, dùng hậu cảnh ít màu xanh. Đưa đầu bút xanh vào khung hình bên phải. Camera được lật gương để viết thuận chiều.
2. Viết từng chữ số và dấu toán học từ trái sang phải, chừa khoảng trống giữa các ký tự. Nét vàng hiện trên camera và nét đen hiện trên bảng trái.
3. **Giữ Space hoặc P** khi di chuyển sang nét tiếp theo; thả phím để viết. Hoặc che đầu bút hơn **0,35 giây** để ngắt nét. Ô “Nhấc bút / tạm dừng vẽ” cho phép dừng lâu hơn.
4. Nhấn **Enter** hoặc **Nhận diện & tính** để xem tối đa ba dự đoán, điểm mô hình và kết quả. Bấm một dự đoán để chọn, hoặc sửa trực tiếp biểu thức rồi bấm **Tính**.
5. **C** xóa bảng; **Ctrl+Z** hoặc **Hoàn tác** bỏ nét gần nhất, lưu tối đa 20 trạng thái. Có thể lưu ảnh PNG để kiểm tra hoặc thu thập thêm dữ liệu.

Bạn cũng có thể **kéo chuột trên bảng trắng** để viết khi chưa dùng webcam. Khi đang nhập vào ô biểu thức, các phím Space/P/C được dùng để nhập bình thường.

Mô hình hình ảnh có **14 lớp: 0–9, +, −, ×, ÷**. Hãy viết dấu nhân bằng hai nét chéo, dấu chia bằng một gạch với hai chấm hoặc dấu `/`. Dấu bằng, dấu ngoặc và dấu thập phân không thuộc 14 lớp. Bộ tính văn bản chấp nhận dấu ngoặc, số thập phân, số âm và các biến thể `x`, `X`, `×`, `÷`, `:`. Không dùng `eval()`; chỉ các nút AST cho số và bốn toán tử được phép.

## Hiệu chỉnh HSV và xử lý sự cố bản desktop

- Ngưỡng mặc định: **H 95–130, S 120–255, V 70–255** theo OpenCV. Ba cặp thanh trượt chỉnh ngưỡng thấp/cao; nhấn “Mặc định HSV” để khôi phục. Ngưỡng thấp cần nhỏ hơn hoặc bằng ngưỡng cao.
- Bật **Xem mặt nạ màu** để thấy phần được lọc. Đầu bút nên là một vùng trắng nhỏ trong mặt nạ. Bộ theo dõi chọn contour lớn nhất có diện tích **150 < A < 3000 px** trên khung chuẩn 640×480; áo xanh hoặc vật thể quá lớn bị loại theo diện tích, nhưng vật xanh nhỏ khác vẫn có thể gây nhiễu.
- Camera không kết nối: đóng chương trình khác đang chiếm webcam, kiểm tra quyền Camera của Windows, đổi `--camera 1`, rồi bấm Kết nối lại. Luồng camera chạy riêng, lỗi camera không chặn bảng chuột và bộ tính.
- Nhận diện chưa đúng: ngắt nét khi di chuyển, tránh để hai ký tự chạm nhau, viết to hơn, chọn dự đoán khác hoặc sửa ô biểu thức. Điểm hiển thị là tích điểm softmax của từng ký tự, **chưa hiệu chuẩn thành xác suất biểu thức đúng**.
- Thiếu hoặc sai tệp trọng số: ứng dụng thông báo rõ và giữ bảng vẽ/bộ tính sử dụng được. Không sử dụng trọng số ngẫu nhiên để giả lập kết quả. Xem phần huấn luyện bên dưới.

## Cài đặt trên máy khác

Yêu cầu Windows 64 bit và kết nối Internet để tải môi trường lần đầu. Chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\run.cmd
```

Script tải công cụ uv và Python vào `.runtime` của dự án, tạo `.venv`, rồi cài `requirements.txt`. Không thay đổi Python hệ thống hay PATH. Mô hình đã huấn luyện là tệp riêng trong `models`; giữ tệp đó khi sao chép ứng dụng. Nếu sao chép kèm một `.venv` từ máy khác, hãy bỏ môi trường ảo cũ rồi chạy setup để tạo môi trường phù hợp trên máy mới.

Phiên bản chính: Python **3.9.18**, OpenCV **4.8.1.78**, NumPy **1.23.5**, PyTorch **2.1.2 CPU**, torchvision **0.16.2 CPU**, Pillow **10.1.0**. Giao diện Tkinter đi kèm Python. PyTorch CPU dùng chỉ mục chính thức trong requirements. `packaging` và `setuptools` được khóa để torchvision 0.16.2 nạp được trong môi trường sạch.

## Huấn luyện và đánh giá

Xem [hướng dẫn dữ liệu](docs/DATASETS.md) để biết nguồn EMNIST/HASYv2, cách chia tập và giới hạn đánh giá. Chuẩn bị dữ liệu bằng:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m core.prepare_data
```

Sau khi có dữ liệu:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m core.train_cnn --symbols data/hasyv2 --epochs 15 --threads 4
```

Chương trình chuẩn hóa giữ tỷ lệ, căn trọng tâm, tăng cường xoay ±15° và thay đổi độ dày nét; chọn checkpoint bằng validation và đánh giá tập test riêng. Đầu ra là `models/air_math_cnn.pth` và báo cáo `models/air_math_cnn.metrics.json`. Trong ứng dụng, bấm **Nạp lại mô hình** sau khi huấn luyện.

Đánh giá lại cần đúng seed và giới hạn mẫu train của checkpoint. Lượt huấn luyện bàn giao dùng 6.000 mẫu/chữ số ở giai đoạn sau:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m core.train_cnn --symbols data/hasyv2 --max-train-per-class 6000 --evaluate models/air_math_cnn.pth --require-target
```

`--require-target` trả mã 2 nếu test accuracy chưa đạt 98,5%. Độ chính xác trên bộ ký tự chưa thay thế đo trên biểu thức viết trước webcam. Các thành phần dấu chia được gộp khi chồng lấn ngang **trên 50%** chiều rộng thành phần nhỏ hơn, theo ràng buộc chặt hơn ở mục 2.2 của tài liệu (mục 3.2 nêu 45%).

## Kiểm thử và đo tốc độ

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 tools/benchmark.py --frames 600 --output docs/benchmark_synthetic.json
.\.venv\Scripts\python.exe -X utf8 tools/benchmark.py --video '..\1796990667685_788978932788723373_7803180202880868628.mp4' --frames 300
.\.venv\Scripts\python.exe -X utf8 tools/evaluate_examples.py
```

Kiểm thử gồm AST an toàn, chuỗi dự đoán, checkpoint, ảnh phân tách, bút xanh, ngắt nét, dữ liệu huấn luyện và tương tác Tk. `tools/evaluate_examples.py` chạy các biểu thức cố định25+14,12×8,9−3,8÷2 từ mẫu viết tay held-out và nét vector riêng, ghi kết quả cùng mã băm checkpoint tại `docs/example_predictions.json`; các ví dụ này là kiểm tra tích hợp, không phải phép đo độ chính xác. Các báo cáo benchmark ghi rõ phạm vi: xử lý khung hình và chuẩn bị ảnh hiển thị, **chưa tính vẽ Tk và độ trễ phần cứng camera**. Chỉ số FPS trong ứng dụng đo từ các khung hình thực sự nhận được, không tự gán mục tiêu 30 FPS.

## Cấu trúc

```text
main_app.py                  Giao diện Tkinter và điều phối
core/camera.py               Luồng đọc webcam/video, giữ khung mới nhất
core/marker_tracker.py       HSV, morphology, EMA, quản lý nét
core/char_segmenter.py       Connected components, gộp nét, chuẩn hóa
core/model.py                CNN 14 lớp
core/math_recognizer.py      Top-3 beam search và AST calculator
core/prepare_data.py         Tải/chuẩn bị dữ liệu thật, ghi nguồn và checksum
core/train_cnn.py            Huấn luyện, validation, kiểm thử độc lập
models/                      Trọng số và báo cáo thực đo
tests/                       Kiểm thử tự động
tools/                       Đo tốc độ và kiểm tra ví dụ
docs/                        Dữ liệu, nghiệm thu và báo cáo benchmark
run.cmd / setup.ps1          Mở ứng dụng / cài môi trường
```
