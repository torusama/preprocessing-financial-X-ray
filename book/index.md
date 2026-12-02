# Tiền xử lý dữ liệu

Chuỗi thời gian tài chính và ảnh X-quang trong đồ án môn Khai thác dữ liệu
của Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

**Võ Tấn An · MSSV 24127318**

[GitHub mã nguồn](https://github.com/torusama/preprocessing-financial-X-ray) ·
[Notebook](https://github.com/torusama/preprocessing-financial-X-ray/tree/main/book) ·
[Dữ liệu đã chuẩn bị](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) ·
[Model đã huấn luyện](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models/versions/2)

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

## Mã nguồn và tài nguyên

| Tài nguyên | Nội dung và phiên bản |
| --- | --- |
| [GitHub repository](https://github.com/torusama/preprocessing-financial-X-ray) | Mã Python, nguồn Jupyter Book và lịch sử thực hiện |
| [Notebook chuỗi thời gian](https://github.com/torusama/preprocessing-financial-X-ray/tree/main/book/time_series) · [Notebook ảnh](https://github.com/torusama/preprocessing-financial-X-ray/tree/main/book/image) | 16 file `.ipynb` có code, bảng, hình và phân tích |
| [Gói dữ liệu Kaggle](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) | Notebook v2 xuất 14 ZIP chứa 7.000 ảnh gốc, metadata và bảng giá |
| [Bộ model Kaggle v2](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models/versions/2) | `models_bundle.bin` chứa model, cấu hình và manifest chia train/test |
| [Job huấn luyện chính](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-training) | Notebook v4 huấn luyện Random Forest và Logistic Regression trên CPU |
| [Thử nghiệm DenseNet GPU](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-accuracy) | Notebook v1 có checkpoint và bảng kết quả của thử nghiệm bổ sung |
| [Phiên bản và SHA-256](https://github.com/torusama/preprocessing-financial-X-ray/blob/main/artifacts.json) | Định danh chính xác các phiên bản được tải và mã kiểm tra tài nguyên |

## Chạy lại bài

Cài môi trường Python 3.11 theo README, sau đó chạy từ thư mục gốc repository.
Đăng nhập Kaggle một lần trên máy.

```bash
python -m kaggle auth login
python -m src.setup
python -m src.build
```

`src.setup` tải dữ liệu và model theo phiên bản trong `artifacts.json`.
`src.build` thực thi cả 16 notebook theo mục lục và xuất
`book/_build/html/index.html`. Để chạy một chương, dùng `python -m notebook`,
mở file `.ipynb`, chọn môi trường ảo rồi **Run All**.
[Hướng dẫn cài đặt tiếng Việt](https://github.com/torusama/preprocessing-financial-X-ray/blob/main/README.vi.md#chay-lai) ·
[English quick start](https://github.com/torusama/preprocessing-financial-X-ray#quick-start).
