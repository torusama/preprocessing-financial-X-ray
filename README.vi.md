<h1 align="center">Tiền xử lý dữ liệu tài chính và X-quang</h1>

<p align="center"><strong>Thực nghiệm tiền xử lý chuỗi thời gian tài chính và ảnh X-quang ngực</strong></p>

<p align="center">
  <a href="README.md">English</a> · <strong>Tiếng Việt</strong>
</p>

<p align="center">
  <img src=".github/badges/python.svg" alt="Python 3.11" height="20">
  <img src=".github/badges/jupyter-book.svg" alt="Jupyter Book 1.x" height="20">
  <img src=".github/badges/scikit-learn.svg" alt="scikit-learn 1.6" height="20">
</p>

<p align="center">Võ Tấn An · MSSV 24127318 · Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM</p>

<p align="center">
  <a href="https://torusama.github.io/preprocessing-financial-X-ray/"><strong>Mở Jupyter Book</strong></a> ·
  <a href="#tong-quan">Tổng quan</a> ·
  <a href="#du-lieu">Dữ liệu</a> ·
  <a href="#chay-lai">Chạy lại</a>
</p>

<a name="tong-quan"></a>

## Tổng quan

16 notebook đánh giá tác động của tiền xử lý qua dự báo giá phiên tiếp theo
và các thí nghiệm phân loại ảnh có đối chứng.

- **Chuỗi thời gian tài chính.** Random Forest học mức thay đổi giá đạt RMSE
  1,0632, sát với mốc lấy giá phiên hiện tại là 1,0620. [Chương dự báo](https://torusama.github.io/preprocessing-financial-X-ray/time_series/07_forecasting.html).
- **Ảnh X-quang.** Cấu hình 32×32 đạt Accuracy 72,87% trong ablation bằng
  Logistic Regression. Recall của `Infiltration` giảm từ 5,13% ở cỡ 64×64
  xuống 1,28%. [Chương ablation](https://torusama.github.io/preprocessing-financial-X-ray/image/06_ablation_study.html).

<a name="du-lieu"></a>

## Dữ liệu

| Tập dữ liệu | Phạm vi |
| --- | --- |
| [NYSE](https://www.kaggle.com/datasets/dgawlik/nyse) | 1.762 phiên giao dịch của Visa (2010–2016). Kiểm định Granger dùng thêm ba mã cổ phiếu. |
| [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 7.000 ảnh một nhãn thuộc sáu lớp. Tập test gồm 1.423 ảnh, chia theo nhóm bệnh nhân và ảnh gần trùng. |

[Gói dữ liệu trên Kaggle](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) · [Mô hình đã huấn luyện trên Kaggle](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models)

<a name="chay-lai"></a>

## Chạy lại

Dùng Python 3.11 và chạy từ thư mục gốc của repo. Đăng nhập Kaggle một lần,
chừa khoảng 9 GB trống cho dữ liệu, bộ nhớ đệm và bản HTML.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m kaggle auth login
python -m src.setup
python -m src.build
```

Trên Linux/macOS, kích hoạt bằng `source .venv/bin/activate`.
Lệnh build chạy cả 16 notebook và xuất `book/_build/html/index.html`.
Để chạy một chương, dùng `python -m notebook`, mở file tương ứng trong
[`book/`](book/), chọn kernel của môi trường ảo rồi bấm **Run All**.
