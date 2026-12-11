# Thuyết trình AirWrite

- `AirWrite_Gioi_Thieu_San_Pham.pptx`: 11 slide giới thiệu bài toán, thao tác, giao diện web, khả năng nhận diện, kết quả và liên kết demo.
- `AirWrite_Cong_Nghe_Thuat_Toan.pptx`: 18 slide về kiến trúc, HSV, morphology, EMA, tách ký tự, CNN, dữ liệu, huấn luyện, beam search, bộ tính, ONNX và GitHub Pages.

Hai bản PDF cùng tên do Microsoft PowerPoint xuất trực tiếp từ deck cuối, phù hợp để xem nhanh hoặc chia sẻ khi thiết bị chưa có PowerPoint. Dùng PPTX để chỉnh sửa nội dung và xem ghi chú thuyết trình.

Các tệp chứa văn bản, bảng và sơ đồ chỉnh sửa được. Ghi chú người thuyết trình ở mỗi slide nêu nguồn và phạm vi của số liệu. Độ chính xác 98,8961% thuộc tập test ký tự độc lập, chưa đại diện cho độ chính xác cả biểu thức qua camera thực tế.

## Xuất lại

Yêu cầu Node.js và PptxGenJS 4.0.1. Chạy từ thư mục gốc dự án:

```powershell
npm install --prefix presentations/.build --no-audit --no-fund pptxgenjs@4.0.1
node --check presentations/build_presentations.mjs
node presentations/build_presentations.mjs
```

Ảnh giao diện thực nằm trong `presentations/assets/`. Builder tạo PPTX rồi định dạng lại ghi chú OOXML thành các đoạn native có tiêu đề đậm và bullet. Đường kẻ dùng kích thước không âm cùng thuộc tính lật để PowerPoint mở chính xác.

## Kết xuất kiểm tra trong PowerPoint

Trên Windows có Microsoft PowerPoint:

```powershell
powershell -ExecutionPolicy Bypass -File presentations/render_presentations.ps1
```

Script mở từng deck và xuất tất cả slide sang PNG 1600×900 trong `presentations/.build/render/`. Thư mục `.build/` chỉ dùng cục bộ và không đưa lên GitHub. Hai deck cuối đã mở, kết xuất và kiểm tra trực quan từng slide bằng PowerPoint.

Các nguồn chính gồm báo cáo mô hình trong `models/air_math_cnn.metrics.json`, kiểm tra trình duyệt trong `docs/web/browser-check.json`, các báo cáo benchmark trong `docs/` và mã nguồn tương ứng của từng thuật toán.
