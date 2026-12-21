# Demo định giá quyền chọn mua châu Âu

Mã nguồn và sản phẩm chạy thử cho đồ án về xấp xỉ giá quyền chọn bằng học máy, đối chiếu với Black–Scholes, cây CRR và Monte Carlo. Dữ liệu mẫu và dữ liệu thực nghiệm đều là dữ liệu mô phỏng.

## Nội dung

- 02_Demo/scripts/: lệnh chạy demo, ví dụ giá và thí nghiệm.
- 02_Demo/option_pricing/: thuật toán định giá và thành phần thực nghiệm.
- 02_Demo/data/sample_contracts.csv: 12 hợp đồng mẫu.
- 02_Demo/results/full/models/: hai mô hình đã huấn luyện để chạy demo.
- 02_Demo/results/full/config.json: cấu hình và miền tham số của các mô hình.
- 02_Demo/tests/: kiểm thử.
- 02_Demo/README.md: hướng dẫn chi tiết.

## Chạy demo với Python đã cài thư viện

Mở PowerShell trong 02_Demo và chọn Python đã có các gói trong requirements-tested.txt:

~~~powershell
$py = "python"
& $py .scriptsdemo_pricing.py
& $py .scriptsdemo_pricing.py --input .datasample_contracts.csv --output .demo_outputsample
~~~

Demo dùng các mô hình đã lưu; lệnh trên không huấn luyện lại. Muốn chạy kiểm thử:

~~~powershell
& $py -m unittest discover -s .	ests -v
~~~

Máy chưa có thư viện có thể cài theo 02_Demo/README.md và 02_Demo/requirements-tested.txt.
