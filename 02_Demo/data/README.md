# Dữ liệu mẫu trong miền tham số cố định

`sample_contracts.csv` gồm 12 hợp đồng mô phỏng, tất cả nằm trong miền của báo cáo: S/K từ 0,60 đến 1,40; K từ 50 đến 150; T từ 7/365 đến 2 năm; r từ 0 đến 0,08; sigma từ 0,08 đến 0,60; q=0. Ca BOUNDARY_SIGMA có sigma=0.60, tại biên trên. T tính bằng năm; r, sigma nhập dưới dạng số thập phân; S,K cùng đơn vị tiền.

Dữ liệu được tự tạo để chạy thử và có thể chia sẻ cùng mã nguồn. Không có báo giá thị trường hoặc dữ liệu cá nhân. Giá chuẩn được chương trình tính từ tham số, không đọc nhãn có sẵn để làm dự đoán.

Bộ dữ liệu chính 40.000 mẫu nằm tại `results/full/dataset_in_domain.csv`; cột split xác định các tập huấn luyện, lựa chọn và kiểm tra. Mã sinh nằm trong `option_pricing/dataset.py`. Các tệp ngoài miền còn trong hồ sơ thí nghiệm gốc không dùng cho báo cáo ngắn này.
