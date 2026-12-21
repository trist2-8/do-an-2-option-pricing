# Đồ án 2: định giá quyền chọn mua châu Âu

Báo cáo và mã nguồn cho đề tài xấp xỉ giá quyền chọn bằng học máy, so sánh với Black–Scholes, cây CRR và Monte Carlo. Báo cáo dùng dữ liệu mô phỏng theo GBM, lãi suất và độ biến động không đổi, không có cổ tức.

## Nội dung

- 01_Bao_cao_Do_an_2.pdf: báo cáo hoàn chỉnh.
- 02_Demo/: mã Python, bộ kiểm thử, dữ liệu mẫu, mô hình đã huấn luyện và kết quả thực nghiệm.
- 03_Nguon_LaTeX/: mã nguồn dùng để biên dịch báo cáo.
- MANIFEST_SHA256.json: mã SHA-256 của các tệp trong repo.

## Chạy demo với Python đã cài thư viện

Mở PowerShell trong 02_Demo. Chọn Python đã có các thư viện trong requirements-tested.txt:

~~~powershell
$py = "python"
& $py .\scripts\demo_pricing.py
& $py .\scripts\demo_pricing.py --input .\data\sample_contracts.csv --output .\demo_output\sample
~~~

Demo nạp các mô hình có sẵn trong results/full/models/. Nó không huấn luyện lại và không cần tải thêm gói nếu Python bạn chọn đã cài dependencies. Muốn kiểm thử:

~~~powershell
& $py -m unittest discover -s .\tests -v
~~~

Nếu máy chưa có thư viện, xem 02_Demo/README.md và 02_Demo/requirements-tested.txt để dựng môi trường riêng.

## Biên dịch báo cáo

Cần MiKTeX hoặc TeX Live với các gói LaTeX được liệt kê trong 03_Nguon_LaTeX/README.md. Tại thư mục đó, chạy:

~~~powershell
.\build.ps1
~~~

## Phạm vi

Dữ liệu là dữ liệu mô phỏng; kết quả không đại diện cho giá quyền chọn thị trường. Black–Scholes được dùng làm giá chuẩn, MLP là mô hình học máy chính và HGB là mô hình đối chiếu. Cấu hình cùng các bảng kết quả được lưu tại 02_Demo/results/full/.
