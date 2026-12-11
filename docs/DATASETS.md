# Huấn luyện và kiểm chứng mô hình

Ứng dụng nhận diện 14 lớp theo thứ tự `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, +, -, *, /`. Trọng số chỉ được xem là đã huấn luyện khi có checkpoint thật. Không dùng mô hình khởi tạo ngẫu nhiên để đưa ra dự đoán.

## Chuẩn bị dữ liệu thật

- **EMNIST Digits**: trình huấn luyện dùng `torchvision.datasets.EMNIST(split="digits")`, với tập train và test chính thức tách riêng. Thông tin bộ dữ liệu: [NIST EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset). Thêm `--download-emnist` để torchvision tải dữ liệu; lần sau có thể bỏ cờ này. Các tensor ảnh gốc được chuyển vị trước khi chuẩn hóa để chữ số đúng chiều.
- **HASYv2**: lấy bộ ảnh PNG và CSV từ [kho mã HASY của tác giả](https://github.com/MartinThoma/HASY) hoặc [bản ghi HASYv2 trên Zenodo](https://zenodo.org/records/259444). Giải nén vào thư mục dữ liệu. Trỏ `--symbols` vào thư mục chứa `hasy-data-labels.csv`, `symbols.csv` và thư mục ảnh `hasy-data`. Giữ nguyên các đường dẫn tương đối trong CSV. Chỉ các nhãn `+`, `-`, `\times`, `\div`, `/` và các tên tương đương trong mã được chọn. Các ký hiệu toán học khác bị loại. Kiểm tra điều khoản sử dụng của bộ dữ liệu tại nguồn trước khi phân phối dữ liệu cùng sản phẩm.
- **Dữ liệu tự thu thập**: thay HASY bằng thư mục `plus/`, `minus/`, `times/`, `divide/`. Mỗi thư mục chứa ảnh viết tay riêng lẻ đúng nhãn, đuôi PNG/JPG/BMP/TIFF. Nên thu hàng trăm đến hàng nghìn ảnh mỗi lớp từ nhiều người, đặc biệt nét viết trên không. Tối thiểu kỹ thuật là 3 ảnh khác nhau mỗi lớp để tạo đủ ba tập; con số này không đủ cho chất lượng nhận diện thực tế.

```text
data/
  operators/
    plus/
    minus/
    times/
    divide/
```

Màu nền ảnh ký hiệu được xác định từ viền ảnh, rồi chuyển thành nét trắng trên nền đen. Trình đọc sử dụng `imdecode` nên hỗ trợ tên đường dẫn có dấu trên Windows. Ảnh được cắt theo nét, chuẩn hóa bằng cùng hàm `normalize_character` như khi nhận diện. Tăng cường ảnh huấn luyện gồm xoay trong ±15 độ và thay đổi độ dày nét; không tăng cường tập validation hoặc test.

## Huấn luyện

Chạy trong thư mục dự án bằng môi trường Python được mô tả ở README:

```powershell
python -m core.prepare_data
```

Lệnh trên tải HASYv2 từ API Zenodo, xác minh MD5 `fddf23f36e24b5236f6b3a0880c778e3` rồi trích riêng 2.704 ảnh ký hiệu được dùng. Máy chủ tải EMNIST của NIST trả HTTP 403 trong phiên triển khai, nên tiện ích tải bốn tệp IDX Digits từ [bản sao tanganke/emnist_digits](https://huggingface.co/datasets/tanganke/emnist_digits), cố định commit của bản sao tại thời điểm tải và kiểm tra SHA256 từ metadata của từng tệp. Giữ nguyên train/test IDX để bộ nạp torchvision đọc bình thường; ảnh được chuyển vị khi nạp như EMNIST gốc. Các nguồn, commit và checksum thực dùng được ghi vào `data/download_provenance.json`. Đây là bản sao bên thứ ba; mã kiểm tra tính toàn vẹn tải xuống đối chiếu bản sao, không có xác nhận checksum từ NIST cho riêng từng tệp.

Tiện ích tải dữ liệu không cần cài thêm thư viện ngoài Python chuẩn. Sau đó huấn luyện với dữ liệu đã có:

```powershell
python -m core.train_cnn --symbols "data/hasyv2" --epochs 15 --threads 4
```

Hoặc dùng dữ liệu tự thu thập:

```powershell
python -m core.train_cnn --symbols "data/operators" --epochs 15
```

Mặc định chạy CPU, tối đa 6.000 mẫu train mỗi chữ số để giới hạn thời gian. Dùng `--max-train-per-class 0` để dùng tất cả mẫu train còn lại sau khi dành validation. Thời gian phụ thuộc CPU và số mẫu; chương trình in loss và độ chính xác validation sau mỗi epoch. Không có cam kết đạt mục tiêu sau 15 epoch.

Có thể tiếp tục huấn luyện trọng số đã lưu; optimizer được khởi tạo lại và dữ liệu validation/test phải giữ nguyên. Ví dụ tăng số mẫu train mỗi chữ số nhưng vẫn dùng cùng seed và cùng dữ liệu ký hiệu:

```powershell
python -m core.train_cnn --symbols "data/hasyv2" --resume "models/air_math_cnn.pth" --epochs 12 --max-train-per-class 6000 --learning-rate 0.0005
```

Mặc định dừng sớm khi validation đạt ít nhất 99% trong hai epoch liên tiếp, trước khi đánh giá tập test. Thay đổi bằng `--validation-stop 0.99 --validation-stop-patience 2`, hoặc dùng `--validation-stop 0` để tắt. Quyết định chọn epoch chỉ dựa trên validation.

Đầu ra:

- `models/air_math_cnn.pth`: checkpoint có `state_dict`, thứ tự lớp và thông tin dữ liệu huấn luyện.
- `models/air_math_cnn.metrics.json`: độ chính xác kiểm thử thực đo, trung bình theo lớp, độ chính xác riêng chữ số/ký hiệu, số mẫu từng lớp, ma trận nhầm lẫn, dấu vân tay các tập và kết luận đạt/chưa đạt mục tiêu 98,5%.

Checkpoint được chọn theo validation tốt nhất. Tập test chỉ được đánh giá sau khi chọn xong checkpoint. Ảnh ký hiệu trùng nội dung tệp được loại trước khi chia tập; mỗi lớp chia khoảng 70% train, 15% validation, 15% test với seed cố định. Dữ liệu train chữ số được dành riêng 10% làm validation, còn test chữ số dùng tập test EMNIST chính thức. Các ký hiệu được lấy mẫu cân bằng với chữ số khi train để không bị lấn át bởi EMNIST.

Việc loại bản sao kiểm tra nội dung byte của tệp, không phát hiện mọi ảnh trùng sau khi nén lại hoặc chỉnh sửa. Tập ký hiệu được tách theo mẫu ảnh, chưa bảo đảm tách theo người viết. Kết quả trên tập này chưa thay thế kiểm thử người viết mới hoặc camera thực tế. Muốn đánh giá tổng quát theo người viết, cần chuẩn bị các tập tách người viết từ trước và mở rộng bộ nạp tương ứng.

## Đánh giá lại

```powershell
python -m core.train_cnn --symbols "data/hasyv2" --evaluate "models/air_math_cnn.pth" --require-target
```

Dùng đúng dữ liệu, `--seed` và giới hạn mẫu train đã dùng lúc huấn luyện; chương trình đối chiếu dấu vân tay tập dữ liệu với checkpoint. Kết quả được in và ghi vào `models/air_math_cnn.evaluation.json`. Cờ `--require-target` trả mã thoát 2 nếu test accuracy chưa đạt 98,5%; không có cờ này, quá trình hoàn tất sẽ trả 0 và vẫn ghi rõ đạt/chưa đạt trong báo cáo. Chỉ nạp checkpoint từ nguồn tin cậy; bộ nạp dùng `weights_only=True` để giới hạn kiểu đối tượng.

Các mục tiêu 98,5%, 30 FPS và độ trễ dưới 50 ms trong tài liệu yêu cầu cần đo trên dữ liệu và phần cứng thực tế. Mã nguồn và kiểm thử thuật toán không tự chứng minh các chỉ tiêu đó.

## Kết quả mô hình đi kèm

Checkpoint được huấn luyện thật trong phiên triển khai ngày 11/12/2026 bằng EMNIST Digits và các lớp ký hiệu của HASYv2. Lượt đầu dùng 1.500 mẫu train mỗi chữ số, dừng sau epoch 6 trước khi đánh giá test. Lượt tiếp tục dùng 6.000 mẫu mỗi chữ số trong 12 epoch, chọn checkpoint tốt nhất bằng validation ở epoch 4. Seed là 42, batch size 128, CPU 4 luồng. Không dùng ảnh sinh bằng font để thay bộ dữ liệu viết tay.

| Phép đo | Kết quả |
| --- | --- |
| Mẫu train lượt chính | 61.884 |
| Mẫu validation | 24.401 |
| Mẫu test giữ riêng | 40.401 |
| Validation của checkpoint được chọn | 98,9017% |
| Test toàn bộ 14 lớp | 98,8961% |
| Test chữ số EMNIST | 98,8925% trên 40.000 mẫu |
| Test ký hiệu HASYv2 | 99,2519% trên 401 mẫu |
| Trung bình accuracy 14 lớp | 99,0689% |
| Mục tiêu test tổng thể 98,5% | Đạt |

Ký hiệu test gồm cộng 13/13, trừ 15/15, nhân 243/244 và chia 127/129 dự đoán đúng. Tập test cộng/trừ còn nhỏ; điểm 100% ở hai lớp này không bảo đảm độ chính xác tương tự với người viết mới. Chữ số `1` đạt 97% và có thể nhầm với nét chia `/`. Phần lớn dữ liệu test là chữ số, nên cần đọc cả kết quả từng lớp trong báo cáo, không chỉ accuracy tổng.

Tập test chỉ được dùng sau khi lựa chọn xong checkpoint bằng validation. Các lượt train tiếp tục dùng nguyên validation/test và thêm mẫu vào tập train. Chỉ tiêu trên là **độ chính xác từng ký tự** trên bộ dữ liệu giữ riêng. Chưa có phép đo độ chính xác toàn biểu thức viết trên không bằng camera từ nhiều người và điều kiện ánh sáng; các chỉ tiêu FPS và độ trễ phải xem báo cáo benchmark của ứng dụng.

Trọng số có SHA256 `6f38b7ecebc307e0401f669c1f1327d140150c9241419e273af76e0275af6230`. Lưu lịch sử ở `models/training.log`, `models/training_full.log`, báo cáo chính xác ở `models/air_math_cnn.metrics.json`, và nguồn/checksum tải dữ liệu ở `data/download_provenance.json`.
