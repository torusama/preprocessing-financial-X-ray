# Tiền xử lý dữ liệu tài chính và ảnh X-quang

:::{container} book-intro

**Võ Tấn An · MSSV 24127318**

Môn Khai thác dữ liệu · Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM

Với chuỗi giá, ta đo mức thay đổi sai số dự báo khi thêm đặc trưng thời gian.
Với X-quang, ta dùng đối chứng phân loại để xem
mỗi phép tiền xử lý ảnh hưởng thế nào đến lớp đa số và các lớp hiếm.

:::

::::{grid} 1 1 2 2
:class-container: book-paths
:gutter: 3

:::{grid-item-card} Chuỗi thời gian tài chính
:link: time_series/01_eda
:link-type: doc

Giá đóng cửa điều chỉnh của Visa trong **1.762 phiên** (2010–2016).
Khảo sát chuỗi, nội suy, kiểm định tính dừng, phân rã và dự báo phiên kế tiếp.
:::

:::{grid-item-card} Ảnh X-quang ngực
:link: image/01_eda
:link-type: doc

**7.000 ảnh** thuộc **6 lớp** của NIH ChestX-ray14.
Đo tác động của resize, không gian màu, chuẩn hóa và augmentation trên tập test cố định.
:::

::::

## Đọc kết quả

- [Dự báo Random Forest](time_series/07_forecasting.ipynb) so với lấy giá phiên hiện tại.
- [Ablation ảnh](image/06_ablation_study.ipynb) với Accuracy, F1-macro và recall từng lớp.
- [Tổng kết và giới hạn](report.md) trình bày điều thực nghiệm đo được và các giới hạn của dữ liệu.

## Chạy lại

Mỗi chương tự nạp dữ liệu. Lệnh `python -m src.setup` chuẩn bị dữ liệu và
mô hình Kaggle trước khi chạy toàn bộ bằng `python -m src.build`.
[Hướng dẫn cài đặt và tái lập trong README](https://github.com/torusama/preprocessing-financial-X-ray#c%C3%A0i-m%C3%B4i-tr%C6%B0%E1%BB%9Dng).

Nguồn dữ liệu [NYSE trên Kaggle](https://www.kaggle.com/datasets/dgawlik/nyse)
và [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data).
