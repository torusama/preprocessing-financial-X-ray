# Tiền xử lý dữ liệu

Chuỗi thời gian tài chính và ảnh X-quang trong đồ án môn Khai thác dữ liệu
của Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

**Võ Tấn An · MSSV 24127318**

## Mục tiêu đồ án

Khảo sát dữ liệu gốc, xây dựng quy trình tiền xử lý và đo tác động của từng
kỹ thuật qua thực nghiệm có đối chứng. Đồ án chọn chuỗi thời gian cho phần
(a) và ảnh số cho phần (b). [Đề bài Tiền xử lý dữ liệu](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/).

## Phần (a) · Chuỗi thời gian tài chính

Phân tích **1.762 phiên** giá đóng cửa điều chỉnh của Visa (2010–2016). So sánh
nội suy, kiểm định tính dừng, phân rã, phát hiện dị thường và dự báo phiên kế
tiếp. Mở đầu tại chương [Khám phá chuỗi giá tài chính](time_series/01_eda.ipynb).
Nguồn dữ liệu là [NYSE trên Kaggle](https://www.kaggle.com/datasets/dgawlik/nyse).

## Phần (b) · Ảnh X-quang ngực

Khảo sát **7.000 ảnh một nhãn thuộc sáu lớp**. Đo tác động của thay đổi kích
thước, không gian màu, chuẩn hóa và tăng cường dữ liệu trên cùng tập test.
Mở đầu tại chương [Khám phá ảnh X-quang](image/01_eda.ipynb).
Nguồn dữ liệu là [NIH Chest X-rays trên Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data).

## Kết quả và tái lập

- [Dự báo chuỗi thời gian](time_series/07_forecasting.ipynb) so sánh Random Forest với mốc lấy giá phiên hiện tại.
- [Ablation ảnh](image/06_ablation_study.ipynb) báo Accuracy, F1-macro và recall từng lớp.
- [Tổng kết và giới hạn](report.md) đối chiếu kết quả của cả hai phần.

Mỗi chương là một notebook có thể chạy độc lập. Cài môi trường Python 3.11,
chạy `python -m src.setup` để chuẩn bị dữ liệu và `python -m src.build`
để chạy toàn bộ notebook và dựng book. [Hướng dẫn trong README](https://github.com/torusama/preprocessing-financial-X-ray#ch%E1%BA%A1y-l%E1%BA%A1i-t%E1%BB%AB-repository).
