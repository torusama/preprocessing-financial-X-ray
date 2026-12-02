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
  <a href="#quy-trinh">Quy trình</a> ·
  <a href="#ket-qua">Kết quả</a> ·
  <a href="#chay-lai">Chạy lại</a>
</p>

<a name="tong-quan"></a>

## Tổng quan

16 notebook đánh giá tác động của tiền xử lý qua dự báo giá phiên tiếp theo
và các thí nghiệm phân loại ảnh có đối chứng.

Các thí nghiệm gồm xử lý thiếu, tính dừng, phân rã, dị thường, thay đổi kích
thước, chuẩn hóa, tăng cường dữ liệu và giảm chiều. Mỗi chương có mã chạy,
kết quả đo và phân tích.

<a name="du-lieu"></a>

## Dữ liệu

| Tập dữ liệu | Phạm vi |
| --- | --- |
| [NYSE](https://www.kaggle.com/datasets/dgawlik/nyse) | 1.762 phiên giao dịch của Visa (2010–2016). Kiểm định Granger dùng thêm ba mã cổ phiếu. |
| [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 7.000 ảnh một nhãn thuộc sáu lớp. Tập test gồm 1.423 ảnh, chia theo nhóm bệnh nhân và ảnh gần trùng. |

[Gói dữ liệu trên Kaggle](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) · [Mô hình đã huấn luyện trên Kaggle](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models)

<a name="quy-trinh"></a>

## Quy trình

```mermaid
flowchart TD
    subgraph Financial["Chuỗi thời gian tài chính"]
        A["Giá NYSE"] --> B["EDA · nội suy · tính dừng"]
        B --> C["Lag · lịch · rolling · STL quá khứ"]
        C --> D["Chia theo thời gian"]
        D --> E["Random Forest và persistence"]
    end
    subgraph Images["Ảnh X-quang"]
        F["Ảnh NIH"] --> G["EDA pixel · SHA-256 · pHash"]
        G --> H["Gom bệnh nhân và ảnh gần trùng"]
        H --> I["Resize · chuẩn hóa · augment train"]
        I --> J["Ablation Logistic Regression"]
    end
    E --> K["16 notebook · Jupyter Book"]
    J --> K
```

Đặc trưng giá chỉ đọc thông tin đến cuối phiên hiện tại. Thống kê chuẩn hóa
ảnh và PCA dùng cho phân loại được fit trên train. Tập ảnh chia thành
**5.577 ảnh train** và **1.423 ảnh test**.

<a name="ket-qua"></a>

## Kết quả

![RMSE dự báo và so sánh Accuracy với balanced accuracy của mô hình ảnh](.github/assets/results-overview.png)

### Dự báo giá phiên tiếp theo

Các mô hình dùng cùng **353 phiên test**. MAE và RMSE càng thấp thì sai số
dự báo càng nhỏ.

| Mô hình | MAE | RMSE |
| --- | ---: | ---: |
| Persistence | 0,7914 | 1,0620 |
| Random Forest · thay đổi giá, đủ đặc trưng | 0,7902 | 1,0632 |
| Random Forest · mức giá | 3,9413 | 4,6854 |

Học mức thay đổi giá giúp giảm mạnh RMSE của Random Forest. Persistence
vẫn có RMSE thấp nhất trên test trong phép so sánh này. [Chương dự báo](https://torusama.github.io/preprocessing-financial-X-ray/time_series/07_forecasting.html).

### Phân loại ảnh

Các dòng dùng cùng **1.423 ảnh test**. Thử nghiệm DenseNet có tập validation
riêng chia theo nhóm bệnh nhân bên trong tập train gốc.

| Mô hình | Accuracy | F1-macro | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Luôn đoán lớp đa số | 74,14% | 0,1419 | 16,67% |
| Logistic Regression · 32×32 | 72,87% | 0,1785 | 18,41% |
| DenseNet-121 tinh chỉnh · thử nghiệm bổ sung | 74,77% | 0,2059 | 21,19% |

Số ảnh lớp lớn nhất gấp **54,24 lần** lớp nhỏ nhất. Balanced accuracy tính
trung bình recall của các lớp, cho thấy khả năng nhận diện các nhãn hiếm còn
thấp. [Chương ablation](https://torusama.github.io/preprocessing-financial-X-ray/image/06_ablation_study.html) · [Tổng kết và giới hạn](https://torusama.github.io/preprocessing-financial-X-ray/report.html).

### Số đo tiền xử lý

| Thí nghiệm | Kết quả đo |
| --- | --- |
| Nội suy · 88 điểm giá bị che | RMSE linear **0,5026**, forward fill **0,7206** |
| Resize · 180 ảnh gốc | SSIM trung bình **0,8640 → 0,8886 → 0,9135** ở cỡ 32, 64 và 128 px |
| PCA · toàn bộ 7.000 ảnh | **46 / 120 / 643** thành phần giữ **90% / 95% / 99%** phương sai |

Nội suy và PCA toàn tập phục vụ phân tích mô tả. Dự báo và phân loại dùng
các bước tiền xử lý được fit trong tập train tương ứng.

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
