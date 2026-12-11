# Đối chiếu yêu cầu Air-Writing & Calculator

Nguồn yêu cầu: tài liệu `Ke_Hoach_Va_Rang_Buoc_Ung_Dung_Air_Writing_Calculator.docx` và video MP4 trong thư mục cha. Ứng dụng giữ nền tảng desktop Python/Tkinter và bố cục bảng nét viết bên trái, camera lật gương bên phải.

## Chức năng đã triển khai

| Yêu cầu trong tài liệu | Thực hiện | Kiểm chứng |
| --- | --- | --- |
| Python 3.9.18, OpenCV 4.8.1.78, NumPy 1.23.5, PyTorch 2.1.2 CPU | Môi trường `.venv`, requirements khóa phiên bản, `setup.ps1` | Đã nạp các thư viện và mở Tk 8.6.12 |
| Theo dõi bút xanh bằng HSV, morphology, diện tích hợp lệ | `core/marker_tracker.py`, mặc định H95–130/S120–255/V70–255; open/close; 150<A<3000 | Ảnh màu tổng hợp, vùng nhiễu, contour quá nhỏ/quá lớn |
| Hiệu chỉnh HSV | Sáu thanh trượt thấp/cao, mặt nạ xem trước và khôi phục mặc định | Tương tác giao diện, kiểm tra ngưỡng không hợp lệ |
| Làm mượt và nhiều nét | EMA alpha0,65; giữ Space/P hoặc tạm dừng; mất bút >0,35 giây ngắt nét | Kiểm thử phím giữ, nhiều phím, mất nét và khôi phục |
| Camera lật gương và nét vàng | Luồng đọc riêng, khung 640×480 có đệm giữ tỷ lệ, overlay nét vàng | Camera giả lập có tọa độ biết trước, đọc video tham khảo |
| Bảng trắng, nét đen | Bảng dữ liệu 640×480 riêng với ảnh hiển thị co giữ tỷ lệ; vẽ tăng dần | Kiểm thử raster, vẽ chuột và lưu PNG |
| Phân tách các thành phần rời | Connected components; gộp lặp các khung chồng lấn ngang >50% chiều rộng nhỏ hơn | Dấu chia ba phần, dấu bằng hai phần, gộp bắc cầu và biên 50% |
| Chuẩn hóa CNN | Giữ tỷ lệ, miền nét tối đa20px, đệm đen28×28, giãn nở và căn trọng tâm | Dấu trừ, số1, nét bất đối xứng và ảnh trắng |
| CNN 14 lớp | Hai khối convolution, BatchNorm, pooling, dropout, linear1600→256→14 | Kiểm tra checkpoint thực bằng PyTorch CPU |
| Dữ liệu EMNIST và ký hiệu viết tay | EMNIST Digits và HASYv2; chia train/validation/test, tăng cường ±15° và độ dày nét | Dấu vân tay các tập và nguồn/checksum tải dữ liệu |
| Ba chuỗi dự đoán có điểm | Beam search lấy hai lớp tốt nhất mỗi ký tự, giữ ba chuỗi có tổng log điểm tốt nhất | Đối chiếu vét cạn và tình huống thuật toán gap cũ xếp sai |
| AST an toàn, bốn phép tính | Chỉ số, toán tử cho phép, dấu đơn ngôi; chuẩn hóa x/X/×/÷/: | 25+14=39, 12*8=96, ưu tiên phép tính, lỗi chia0/cú pháp; từ chối mã Python |
| Nút nhận diện xanh, xóa đỏ, kết quả dưới bảng | `main_app.py`, ba dự đoán chọn được, ô sửa biểu thức và kết quả | Ảnh cửa sổ thật `app_screenshot.png`, kiểm thử Tk |
| Không khóa giao diện khi nhận diện/camera lỗi | Camera và CNN chạy ở luồng riêng; ảnh snapshot bất biến; kết quả cũ bị loại | Lỗi mở/đọc camera, xóa/viết tiếp khi đang nhận diện, chỉnh biểu thức thủ công |

Tài liệu ghi hai ngưỡng gộp nét khác nhau: >50% tại ràng buộc2.2 và45% tại thuật toán3.2. Triển khai dùng **>50%** theo ràng buộc chặt hơn. Dấu bằng có kiểm thử gộp nét nhưng không được bổ sung vào tập14 lớp, đúng danh sách lớp trong tài liệu.

## Đo tốc độ xử lý khung hình

Các lần đo dưới đây chạy tuần tự trước khi huấn luyện để tránh tranh chấp CPU:

| Dữ liệu | Số khung | Trung vị | Phân vị95% | Thông lượng CPU |
| --- | ---: | ---: | ---: | ---: |
| Bút xanh chuyển động tổng hợp | 600 | 12,15ms | 14,80ms | 80,14khung/giây |
| Video tham khảo do người dùng cung cấp | 300 | 14,92ms | 18,57ms | 65,77khung/giây |

Phạm vi gồm lật/chuẩn hóa khung, theo dõi HSV, quản lý/vẽ nét, overlay và chuẩn bị hai ảnh PIL. Chưa tính vẽ cửa sổ Tk và độ trễ phơi sáng/truyền của webcam. Vì vậy các số này chứng minh thời gian xử lý phần mềm trong phép đo, chưa xác nhận camera thực tế đạt30FPS. Báo cáo máy đọc được nằm tại `benchmark_synthetic.json` và `benchmark_reference_video.json`.

Video gốc quay cả hội trường và màn hình sân khấu; số lần bắt được vùng xanh trong video không được dùng làm độ chính xác theo dõi bút.

## Kết quả huấn luyện và kiểm thử cuối

Checkpoint bàn giao `models/air_math_cnn.pth` đã được huấn luyện trên dữ liệu thật: sáu epoch khởi động với1.500 mẫu mỗi chữ số, sau đó12 epoch với6.000 mẫu mỗi chữ số, kết hợp các ký hiệu HASYv2 được lấy mẫu cân bằng. Lượt sau có61.884 mẫu train và24.401 mẫu validation; checkpoint tốt nhất được chọn ở epoch4 với validation98,9017%. Tập test chỉ được đánh giá sau khi chọn checkpoint cuối.

| Chỉ tiêu test độc lập | Kết quả |
| --- | ---: |
| Tổng số ký tự test | 40.401 |
| Độ chính xác chung | **98,8961%** |
| Mục tiêu yêu cầu | 98,5%: **đạt** |
| Chữ số EMNIST,40.000 mẫu | 98,8925% |
| Ký hiệu HASYv2,401 mẫu | 99,2519% |
| Trung bình độ chính xác14 lớp | 99,0689% |
| Dấu cộng | 13/13 |
| Dấu trừ | 15/15 |
| Dấu nhân | 243/244 |
| Dấu chia | 127/129 |

Các số mẫu dấu cộng/trừ còn nhỏ; kết quả100% trên13/15 mẫu không chứng minh độ chính xác100% khi dùng thực tế. Tập ký hiệu tách theo mẫu, chưa tách hoàn toàn theo người viết. Báo cáo đầy đủ và ma trận nhầm lẫn nằm ở `../models/air_math_cnn.metrics.json`; nguồn/checksum dữ liệu ở `../data/download_provenance.json`.

**69 kiểm thử tự động đều đạt**, lần xác minh cuối mất5,352 giây. Nhật ký `test-results.txt` gồm kiểm thử bộ tính an toàn, beam search, checkpoint, HSV/EMA, ngắt nét, phân tách/chuẩn hóa, bộ dữ liệu, số liệu đánh giá, luồng camera và tương tác Tk.

Các biểu thức cố định25+14=39,12×8=96,9−3=6,8÷2=4 được kiểm tra qua toàn bộ phân tách→CNN→beam search→AST trên ảnh ghép từ mẫu viết tay test và một bộ nét vector riêng. Đây là kiểm tra tích hợp theo ví dụ, không dùng để chọn mô hình hoặc suy ra độ chính xác viết trước webcam. Kết quả và mã băm checkpoint được ghi tại `example_predictions.json`; ảnh cửa sổ chạy thật nằm tại `app_example.png`.

Đo sau khi huấn luyện dừng, mỗi biểu thức30 lượt sau làm nóng: phân vị95% của25+14 là6,95ms,12×8 là5,10ms,9−3 là4,05ms và8÷2 là4,86ms. Trường hợp cao nhất trong cả tám ví dụ viết tay ghép/nét vector là6,95ms, thấp hơn mục tiêu50ms cho phần phân tách, suy luận, beam search và AST. Phép đo loại thời gian nạp mô hình và vẽ kết quả lên Tk; chưa xác nhận độ trễ từ thao tác nhấn nút đến hiển thị trên mọi máy.

SHA256 checkpoint: `6f38b7ecebc307e0401f669c1f1327d140150c9241419e273af76e0275af6230`.

## Phạm vi nghiệm thu còn cần thao tác trực tiếp

Độ chính xác biểu thức khi cầm bút trước webcam phụ thuộc cỡ đầu bút, nền phòng, ánh sáng và cách ngắt nét. Cần dùng bút xanh thật, thử ít nhất25+14 và12×8, kiểm tra dấu cộng/nhân/chia nhiều nét và điều chỉnh HSV trong phòng sử dụng. Kiểm thử tự động mô phỏng camera không thay thế bước này.

Phần mềm không suy luận bằng trọng số ngẫu nhiên khi thiếu checkpoint. Khi đó giao diện báo rõ, bảng vẽ và bộ tính văn bản tiếp tục hoạt động. Điểm dự đoán chưa được hiệu chuẩn thành xác suất đúng toàn biểu thức.
