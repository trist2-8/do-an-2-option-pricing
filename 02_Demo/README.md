# Hướng dẫn chạy demo trong miền tham số cố định

Demo dùng MLP làm mô hình học máy chính và HGB làm mô hình đối chiếu phụ. Chương trình nhận tham số của quyền chọn mua châu Âu, tính giá Black-Scholes làm chuẩn rồi so sánh với CRR, Monte Carlo thường, Monte Carlo đối ngẫu và hai mô hình đã huấn luyện. Có thể nhập một hợp đồng bằng dòng lệnh hoặc nhiều hợp đồng từ CSV. Kết quả gồm giá, sai số tuyệt đối, kiểm tra cận giá và khoảng tin cậy Monte Carlo.

Phạm vi của phần học máy là cổ tức liên tục `q=0`. Thời gian `T` tính bằng năm; `r=0.05` tương ứng 5%/năm, `sigma=0.20` tương ứng 20%/năm. `S` và `K` dùng cùng đơn vị tiền. Dữ liệu đi kèm được tạo bằng các bộ tham số mô phỏng, không chứa dữ liệu cá nhân hoặc giá thị trường có điều kiện phân phối lại.

## 1. Cài môi trường

Cần Python từ 3.11 trở lên. Các mô hình cung cấp được huấn luyện bằng Python 3.13.9 và scikit-learn 1.7.2; cấu hình chi tiết nằm trong `results/full/config.json`. Mở PowerShell tại thư mục gốc của gói mã nguồn:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r results/full/requirements-tested.txt
```

Tệp trên ghi đúng các phiên bản thư viện của lần chạy báo cáo. Nếu Python hoặc hệ điều hành hiện tại không cài được các phiên bản đó, dùng môi trường Python 3.13, hoặc cài `requirements.txt` rồi huấn luyện lại theo mục 5. Demo từ chối nạp mô hình khi phiên bản scikit-learn khác bản đã lưu để tránh kết quả không tương thích.

Sau bước cài đặt, chạy demo không cần kết nối mạng. `joblib` nạp mô hình bằng cơ chế pickle, vì vậy chỉ dùng các tệp mô hình tin cậy do gói này cung cấp hoặc do chính bạn huấn luyện; không thay bằng tệp tải từ nguồn lạ.

## 2. Chạy nhanh một hợp đồng

```powershell
.\.venv\Scripts\python.exe scripts/demo_pricing.py
```

Giá trị mặc định là `S=100`, `K=100`, `T=1`, `r=0.05`, `sigma=0.20`, `q=0`. Giá Black-Scholes xấp xỉ `10.4505835722`. Demo dùng CRR 1.000 bước và mỗi biến thể Monte Carlo 100.000 giá trị cuối kỳ, seed 42. Giá học máy và Monte Carlo có sai số nên không cần trùng giá chuẩn.

Ví dụ đổi hợp đồng và độ phân giải:

```powershell
.\.venv\Scripts\python.exe scripts/demo_pricing.py --S 120 --K 100 --T 0.5 --r 0.05 --sigma 0.30 --crr-steps 1000 --mc-paths 100000 --seed 42 --output demo_output/hop_dong_2
```

`--mc-paths` phải là số chẵn từ 4 trở lên vì demo chạy cả phương pháp đối ngẫu. CRR cần xác suất trung hòa rủi ro thuộc `[0,1]`; nếu công cụ báo xác suất không hợp lệ, kiểm tra tham số hoặc tăng `--crr-steps`. `S,K` phải dương; `T,sigma` phải không âm; mọi đầu vào phải hữu hạn. `q` khác 0 bị từ chối.

## 3. Chạy dữ liệu mẫu

`data/sample_contracts.csv` gồm 12 hợp đồng tự tạo và tất cả đều nằm trong miền tham số của báo cáo. Các ca minh họa mức giá tài sản cao hơn hoặc thấp hơn giá thực hiện, kỳ hạn ngắn, thay đổi độ biến động và thay đổi quy mô tiền tệ. Ca `BOUNDARY_SIGMA` dùng `sigma=0.60`, đúng tại biên trên của khoảng độ biến động đã học.

```powershell
.\.venv\Scripts\python.exe scripts/demo_pricing.py --input data/sample_contracts.csv --output demo_output/sample
```

CSV cần các cột `S,K,T,r,sigma`; cột `q` được điền 0 nếu không có. Có thể thêm `contract_id` duy nhất cho từng dòng và các cột mô tả. Cột giá chuẩn trong CSV, nếu có, không được dùng để định giá: chương trình tính lại Black-Scholes từ các đầu vào.

Miền tham số cố định: `S/K` từ 0,6 đến 1,4; `K` từ 50 đến 150; `T` từ 7/365 đến 2 năm; `r` từ 0 đến 0,08; `sigma` từ 0,08 đến 0,60; `q=0`. Bộ dữ liệu dùng khi huấn luyện và 12 hợp đồng mẫu đều thuộc miền này. Chương trình lấy các mốc từ cấu hình của mô hình đã lưu và vẫn cảnh báo khi người chạy tự nhập giá trị ngoài miền. Báo cáo ngắn chỉ đánh giá mô hình trong miền cố định trên.

## 4. Đọc kết quả

Mỗi lần chạy tạo ba tệp trong thư mục `--output` (mặc định `demo_output`):

| Tệp | Nội dung |
|---|---|
| `input_contracts.csv` | Đầu vào thực tế đã dùng |
| `comparison.csv` | Mỗi hợp đồng có sáu dòng ứng với sáu phương pháp |
| `demo_metadata.json` | Seed, độ phân giải, miền huấn luyện, phiên bản và SHA-256 của mô hình |

Trong `comparison.csv`, `price` là giá dự đoán; `absolute_error` là độ lệch tuyệt đối so với Black-Scholes; `lower_bound,upper_bound` là cận giá; hai cột `below_lower_bound,above_upper_bound` ghi nhận vi phạm với dung sai `1e-8`. Giá âm và giá vượt cận được giữ nguyên để thấy hạn chế của mô hình, không cắt về cận.

Các cột `mc_std_error`, `mc_ci_low_approx95`, `mc_ci_high_approx95` chỉ có giá trị ở phương pháp Monte Carlo. Khoảng tin cậy chuẩn 95% là xấp xỉ, có thể kém khi rất ít quỹ đạo có lãi. Với đối ngẫu, số mẫu độc lập là số cặp, bằng một nửa `mc_n_paths`. Hai biến thể dùng cùng seed theo từng hợp đồng nên một phần luồng số ngẫu nhiên trùng nhau; không xem sai số của chúng là độc lập.

Cột `demo_seconds` đo một lần gọi ở demo, gồm chuẩn bị đặc trưng đối với học máy. Báo cáo chính đo theo lô, chạy thử trước khi đo và lấy trung vị nhiều lần. Không dùng thời gian một hợp đồng trong demo thay cho bảng benchmark, hoặc dùng 12 ca minh họa để suy ra sai số toàn miền.

## 5. Huấn luyện lại và kiểm thử

Chạy kiểm thử hiện có:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Chạy lại thí nghiệm nhỏ trong thư mục mới để giữ nguyên kết quả đã công bố:

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py --quick --seed 42 --output results/demo_retrain
.\.venv\Scripts\python.exe scripts/demo_pricing.py --models-dir results/demo_retrain/models --output demo_output/retrained
```

Lệnh huấn luyện tạo dữ liệu, chia tập, huấn luyện HGB và MLP, chọn mô hình bằng tập lựa chọn, đánh giá và lưu mô hình. Mỗi mô hình học `C/K` từ bốn đặc trưng `log(S/K),T,r,sigma`; dự đoán giá được khôi phục bằng cách nhân `K`. MLP chuẩn hóa đầu vào trước khi học và dùng lại cách chuẩn hóa đó khi dự đoán.

Mã thí nghiệm gốc còn tạo bộ kiểm tra có độ biến động cao hơn miền huấn luyện. Các kết quả phụ này được giữ trong `results/full` để tra cứu, nhưng không dùng trong các bảng và kết luận của báo cáo ngắn. Các lệnh huấn luyện lại dưới đây chạy mã gốc nên cũng tạo các tệp kết quả phụ này.

Muốn dựng lại cấu hình 40.000 mẫu của báo cáo, bỏ `--quick` và chọn thư mục kết quả mới:

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py --seed 42 --output results/full_reproduced
.\.venv\Scripts\python.exe scripts/demo_pricing.py --models-dir results/full_reproduced/models --output demo_output/full_reproduced
```

Thời gian chạy phụ thuộc máy. Khi đổi phiên bản thư viện hoặc phần cứng, số học và thời gian có thể khác bản kèm theo. Các kết luận của đồ án áp dụng cho dữ liệu mô phỏng trong mô hình Black-Scholes; demo chưa đánh giá khả năng định giá thị trường.

## 6. Kết quả dùng trong báo cáo ngắn

`results/report_scope/` chứa hai bảng kết quả đúng phạm vi: 6.000 hợp đồng kiểm tra trong miền và sáu phương pháp trên nhóm 256 hợp đồng, cùng thống kê kiểm tra cận và sai phân. `results/full/` giữ nguyên hồ sơ thực nghiệm gốc, gồm cả các tệp phụ không dùng trong bản ngắn.

## 7. Dựng lại hình kết quả

Các biểu đồ hội tụ CRR/Monte Carlo, so sánh giá và sai số/thời gian được tạo khi chạy `scripts/run_experiment.py`. Kết quả nằm trong thư mục truyền cho `--output`, bên trong thư mục `figures/`.

Hai hình dùng trong báo cáo ngắn được dựng từ các CSV đã lưu trong `results/full/`. Tại thư mục gốc của demo, chạy:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_report2026_results.py --report-dir results/report_scope
```

Hình `res_accuracy_time` và `res_mlp_diagnostics` được ghi vào `results/report_scope/figures/` ở định dạng PDF và PNG. Lệnh cũng dựng lại ba bảng LaTeX trong `results/report_scope/tables/`. Không cần huấn luyện mô hình lại; script đọc dữ liệu thực nghiệm và các mô hình đã có.
