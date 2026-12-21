# Demo định giá quyền chọn mua châu Âu

Mã nguồn và sản phẩm chạy thử cho đồ án về xấp xỉ giá quyền chọn bằng học máy, đối chiếu với Black–Scholes, cây CRR và Monte Carlo. Dữ liệu mẫu và dữ liệu thực nghiệm đều là dữ liệu mô phỏng.

## Nội dung

- `02_Demo/scripts/`: lệnh chạy demo, ví dụ giá, thí nghiệm và script dựng hình.
- `02_Demo/option_pricing/`: thuật toán định giá và thành phần thực nghiệm.
- `02_Demo/data/sample_contracts.csv`: 12 hợp đồng mẫu.
- `02_Demo/results/full/models/`: hai mô hình đã huấn luyện để chạy demo.
- `02_Demo/results/full/config.json`: cấu hình và miền tham số của các mô hình.
- `02_Demo/tests/`: kiểm thử.
- `02_Demo/README.md`: hướng dẫn chạy đầy đủ.

## Chạy demo

Mở PowerShell trong `02_Demo`, rồi chọn Python đã cài các gói trong `requirements-tested.txt`:

```powershell
$py = "python"
& $py .\scripts\demo_pricing.py
& $py .\scripts\demo_pricing.py --input .\data\sample_contracts.csv --output .\demo_output\sample
```

Demo dùng các mô hình đã lưu nên không huấn luyện lại. Chạy kiểm thử bằng lệnh:

```powershell
& $py -m unittest discover -s .\tests -v
```

Nếu Python đã cài `matplotlib` cùng các gói khác trong `requirements-tested.txt`, có thể dựng lại hai hình dùng trong báo cáo từ CSV thực nghiệm đã lưu:

```powershell
& $py .\scripts\prepare_report2026_results.py --report-dir .\results\report_scope
```

Hình được ghi vào `results/report_scope/figures/`: `res_accuracy_time` so sánh sai số và thời gian, còn `res_mlp_diagnostics` vẽ giá dự đoán và sai lệch của MLP. Cùng lệnh đó cũng dựng lại ba bảng trong `results/report_scope/tables/`.

Lệnh chạy thí nghiệm từ đầu cũng sinh biểu đồ hội tụ CRR và Monte Carlo, so sánh giá, và sai số/thời gian:

```powershell
& $py .\scripts\run_experiment.py --quick --seed 42 --output .\results\pilot
```

Máy chưa có thư viện có thể cài theo `02_Demo/README.md` và `02_Demo/requirements-tested.txt`.
