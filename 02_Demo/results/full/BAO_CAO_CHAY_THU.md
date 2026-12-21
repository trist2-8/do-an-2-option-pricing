# Kết quả chạy thử

Ngày chạy tại Việt Nam (UTC+7): 26/11/2026 08:59:10. Seed: 42. Cấu hình: full.

Đây là kết quả trên dữ liệu mô phỏng trong mô hình Black–Scholes với q = 0. Giá chuẩn là giá giải tích; các con số đo độ chính xác khi xấp xỉ mô hình này. Chưa có dữ liệu thị trường trong thực nghiệm.

## Dữ liệu và chọn mô hình

Tổng số mẫu cùng miền: 40000; chia train/validation/test theo tỷ lệ 70%/15%/15%. Dữ liệu lấy mẫu Latin hypercube rồi chia ngẫu nhiên, nên các điểm có cấu trúc phân tầng, không phải một bộ mẫu IID độc lập. Tập ngoài miền có 4000 mẫu, sigma từ 0.60 đến 0.90; các biến còn lại giữ cùng miền lấy mẫu. Mô hình được chọn bằng RMSE trên validation: `mlp`. Kết quả test và ngoài miền được tính sau bước chọn này. StandardScaler và tham số mô hình chỉ được fit từ train; hai mô hình tách thêm validation nội bộ để dừng sớm.

| Mô hình | Huấn luyện (s) | RMSE validation | MAE validation |
| --- | --- | --- | --- |
| hist_gradient_boosting | 1.84946 | 0.366685 | 0.265873 |
| mlp | 20.5973 | 0.194428 | 0.13165 |

Thời gian sinh toàn bộ dữ liệu cùng miền và nhãn: 0.032932 s. Chi phí này bao gồm cả dữ liệu đánh giá nên không phải chi phí tạo nhãn riêng cho train. Thời gian huấn luyện ở bảng trên được đo riêng.

## Sai số trên tập kiểm tra

| Tập | Mô hình | Số mẫu | MAE | RMSE | Tỷ lệ vi phạm biên giá |
| --- | --- | --- | --- | --- | --- |
| in_domain_test | hist_gradient_boosting | 6000 | 0.264059 | 0.363858 | 0.0695 |
| in_domain_test | mlp | 6000 | 0.131282 | 0.19917 | 0.0925 |
| ood_sigma | hist_gradient_boosting | 4000 | 4.93366 | 6.26378 | 0.003 |
| ood_sigma | mlp | 4000 | 1.82824 | 2.5668 | 0.00975 |

Biên giá được kiểm tra trên dự đoán thô, không cắt về miền hợp lệ. MAE và RMSE có cùng đơn vị với S, K; CSV còn có sai số chuẩn hóa theo K. Không dùng MAPE vì giá quyền chọn có thể gần 0. Tập ngoài miền chỉ gây dịch chuyển sigma; kết quả không mô tả mọi kiểu dịch chuyển phân phối.

## So sánh trên cùng hợp đồng

| Phương pháp | Số hợp đồng | MAE | RMSE | Sai số lớn nhất | µs/hợp đồng |
| --- | --- | --- | --- | --- | --- |
| black_scholes | 256 | 0 | 0 | 0 | 0.464844 |
| hist_gradient_boosting | 256 | 0.283508 | 0.385693 | 1.46742 | 50.4941 |
| mlp | 256 | 0.120378 | 0.174356 | 0.966779 | 4.3582 |
| crr_200 | 256 | 0.00759824 | 0.0113646 | 0.0472543 | 749.402 |
| crr_1000 | 256 | 0.00142705 | 0.00213504 | 0.00864416 | 4713.94 |
| mc_plain_10000 | 256 | 0.219504 | 0.377396 | 1.96647 | 348.66 |
| mc_plain_100000 | 256 | 0.0735713 | 0.127239 | 0.823104 | 2269.72 |
| mc_antithetic_10000 | 256 | 0.153094 | 0.272767 | 1.38154 | 301.647 |
| mc_antithetic_100000 | 256 | 0.0489947 | 0.0809772 | 0.371502 | 1302.43 |

Tất cả dòng dùng cùng 256 hợp đồng được lấy từ test. Thời gian là trung vị của 3 lần chạy sau một lần khởi động, có giới hạn thư viện tính toán ở 1 luồng. Mỗi lần đo định giá cả lô; µs/hợp đồng là thời gian lô chia số hợp đồng, không phải độ trễ của một yêu cầu đơn lẻ. Phần học máy tính cả chuẩn bị đặc trưng và chuyển giá chuẩn hóa về giá. CRR dùng lùi cây O(N²); Monte Carlo lấy trực tiếp giá tài sản tại đáo hạn theo GBM. Mức tối ưu mã nguồn và cách vector hóa khác nhau giữa các phương pháp, vì vậy thời gian này gắn với cách cài đặt hiện tại.

Giá Black–Scholes cũng được đo thời gian. Đồ án cần giải thích chi phí huấn luyện và tạo nhãn khi bàn về lợi ích tốc độ của học máy. Kết quả tại một seed và một cấu hình chưa đủ để kết luận phương pháp nào tốt nhất.

## Khoảng tin cậy Monte Carlo

| Phương pháp | Tỷ lệ CI chứa giá BS | SE trung bình | Số SE = 0 |
| --- | --- | --- | --- |
| mc_antithetic_10000 | 0.929688 | 0.19897 | 4 |
| mc_antithetic_100000 | 0.945312 | 0.0631133 | 3 |
| mc_plain_10000 | 0.933594 | 0.276341 | 4 |
| mc_plain_100000 | 0.941406 | 0.087488 | 3 |

Khoảng tin cậy 95% dùng xấp xỉ chuẩn. SE của đối ngẫu tính từ các trung bình cặp độc lập. n_paths luôn là tổng số giá cuối kỳ, bao gồm cả hai phần tử trong cặp. Với payoff hiếm, mẫu có thể cho SE = 0 dù giá thật dương; không được xem khoảng co về 0 là bằng chứng định giá chính xác. Tỷ lệ bao phủ trên nhiều hợp đồng ở bảng này có sai số lấy mẫu và khác với đánh giá bao phủ lặp lại trên một hợp đồng cố định.

Các lần đo thời gian tái sử dụng seed để giữ nguyên công việc. Chúng không phải các lần lặp độc lập để đánh giá sai số. `convergence_mc.csv` dùng 100 seed độc lập cho mỗi cấu hình và hợp đồng. Các phương pháp Monte Carlo trên cùng hợp đồng có chung seed gốc; phần so sánh sai số giữa chúng có thể tương quan.

## Kiểm tra hội tụ và tính chất giá

![Hội tụ](figures/convergence.png)

CRR có thể hội tụ dao động khi số bước thay đổi. Đường O(M^(-1/2)) trên hình là đường tham chiếu cho RMSE Monte Carlo. Số lần lặp chạy thử còn nhỏ nên không dùng hình này để khẳng định một tốc độ hội tụ thực nghiệm chính xác.

![Giá dự đoán và giá chuẩn](figures/price_comparison.png)

![Sai số và thời gian](figures/accuracy_runtime.png)

`shape_checks.csv` kiểm tra sai phân theo S và sigma, gồm dấu delta, giới hạn delta, độ lồi theo S và dấu vega. Đây là chẩn đoán cục bộ tại các điểm mẫu, không phải chứng minh mô hình học máy thỏa điều kiện không có cơ hội kinh doanh chênh lệch giá trên toàn miền. Với cây quyết định, sai phân hữu hạn có thể chạm các đoạn hằng hoặc biên chia nhánh.

## Việc tiếp theo trong tuần 2

Chạy nhiều seed độc lập, thử cỡ tập huấn luyện và siêu tham số bằng validation, rồi khóa cấu hình trước khi đánh giá cuối. Nếu thay đổi mô hình dựa trên kết quả test của chạy thử này, cần tạo tập kiểm tra cuối mới để giữ đánh giá độc lập. Phân tích riêng vùng gần đáo hạn và quanh S/K = 1, kiểm tra các vi phạm biên giá, so sánh trên phần cứng cố định. Chỉ mở rộng sang dữ liệu thị trường nếu còn thời gian và có nguồn dữ liệu quyền chọn châu Âu phù hợp.

## Tái lập

Lệnh từ thư mục dự án: `python scripts/run_experiment.py --seed 42 --output results/full`.

Phiên bản Python, thư viện, hệ điều hành, tham số mô hình, seed và cấu hình nằm trong `config.json`, `model_parameters.json`, `requirements-tested.txt`. Các file joblib chỉ nên nạp khi biết rõ nguồn tạo.
