# Báo cáo đồ án 2 theo yêu cầu 15–30 trang

Bản báo cáo hiện có 25 trang, kể cả bìa, tóm tắt, mục lục, tài liệu tham khảo và phụ lục. Nội dung gồm năm chương: bài toán và phạm vi triển khai; cơ sở toán học; dữ liệu và học máy; cài đặt Python và kiểm thử; kết quả trong miền khảo sát. Phần kết luận nêu giới hạn của thực nghiệm.

Sinh viên: Nguyễn Hữu Triết. MSV 4651140010. Lớp Toán ứng dụng K46. Trường Đại học Quy Nhơn, Khoa Toán - Thống kê. Giảng viên hướng dẫn: TS. Cao Tấn Bình.

## Biên dịch bằng pdfLaTeX

Mở PowerShell tại thư mục nguồn và chạy `build.ps1`, hoặc chạy ba lần:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Đã kèm toàn bộ các chương, bảng và hình. Không cần Python để biên dịch báo cáo. Cần MiKTeX hoặc TeX Live có vntex, babel-vietnamese, mathptmx, amsmath, amssymb, amsthm, geometry, graphicx, booktabs, tabularx, longtable, array, float, enumitem, setspace, fancyhdr, listings, microtype, caption, xurl và hyperref.

## Đối chiếu kết quả và mã nguồn

Báo cáo chỉ xét miền tham số huấn luyện đã chốt. MLP là mô hình chính; HGB là đối chiếu phụ; CRR 1.000 bước và Monte Carlo 100.000 mẫu. Bộ dữ liệu 40.000 mẫu được chia 28.000/6.000/6.000; nhóm đo chung có 256 hợp đồng. Các kết quả kiểm tra sai phân chỉ dùng 5.844 điểm có cả hai lân cận nằm trong miền.

`tables/res_sources.json` ghi nguồn và SHA-256 của dữ liệu tạo bảng, hình. `scope_statistics.json` ghi số lượt huấn luyện MLP, giá trung bình, mức vi phạm cận và kiểm tra sai phân. Ba đoạn Python trong chương cài đặt được trích nguyên văn từ mã nguồn; thuật toán Adam và các mô hình hồi quy do scikit-learn thực hiện.

Trong dự án gốc, chạy `python scripts/prepare_report2026_results.py` để sinh lại ba bảng và hai hình kết quả. Trong gói nộp, đứng tại `02_Demo`, chạy:

```powershell
python scripts/prepare_report2026_results.py --report-dir ../03_Nguon_LaTeX
```

Tệp hướng dẫn tự kiểm tra được để riêng trong gói nộp. Các ô chưa được đánh dấu; sinh viên cần trực tiếp thực hiện và tự xác nhận phần đã hiểu hoặc đã làm. Bản báo cáo ghi nhận sự hỗ trợ của AI và không có lời cam đoan tự viết toàn bộ mã nguồn.
