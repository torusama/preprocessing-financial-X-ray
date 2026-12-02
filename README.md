# Tiền xử lý dữ liệu tài chính và ảnh X-quang

**Võ Tấn An · MSSV 24127318**

Môn Khai thác dữ liệu · Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM

Đồ án chọn **chuỗi thời gian** cho phần (a) và **ảnh số** cho phần (b).
Báo cáo gồm 16 notebook trong một Jupyter Book. [Đề bài chính thức](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/) · [Bản đề trong repo](preprocessing.md).

**[Link Jupyter Book để nộp Moodle](https://torusama.github.io/preprocessing-financial-X-ray/)**

## Dữ liệu

| Phần | Phạm vi dùng trong đồ án | Nguồn |
| --- | --- | --- |
| Chuỗi thời gian | Giá đóng cửa điều chỉnh của Visa qua 1.762 phiên (2010–2016). Visa, Mastercard, American Express và JPMorgan dùng cho kiểm định Granger. | [NYSE](https://www.kaggle.com/datasets/dgawlik/nyse) |
| Ảnh X-quang | 7.000 ảnh gốc một nhãn thuộc sáu lớp. Chia 5.577 ảnh train và 1.423 ảnh test theo nhóm bệnh nhân và ảnh gần trùng. | [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) |

Sáu lớp ảnh gồm No Finding (5.207), Infiltration (790), Atelectasis (347),
Effusion (320), Nodule (240) và Cardiomegaly (96). Giữ tỉ lệ lớp tự nhiên,
kiểm tra file trùng bằng SHA-256 và dùng pHash để phát hiện cặp gần trùng.

| Tài nguyên tái lập | Phiên bản |
| --- | --- |
| [Gói ảnh gốc, metadata và bảng giá](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) | Kaggle notebook v2 |
| [Job huấn luyện Random Forest và Logistic Regression](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-training) | Kaggle notebook v4, CPU |
| [Gói model, phép chia và cấu hình](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models) | Kaggle Dataset v2 |

[artifacts.json](artifacts.json) ghi phiên bản và mã SHA-256 của tài nguyên.
Dữ liệu và model được tải từ Kaggle khi chạy lại.

## Chạy lại từ repository

Dùng **Python 3.11**. Chạy từ thư mục gốc của nhánh `main`. Nếu vừa clone,
hãy vào thư mục `preprocessing-financial-X-ray` trước khi tạo môi trường.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Trên Linux/macOS, kích hoạt bằng `source .venv/bin/activate`. Nếu PowerShell
chặn kích hoạt, dùng `.\.venv\Scripts\python.exe` thay cho `python`.

### Chạy toàn bộ Jupyter Book

```powershell
python -m kaggle auth login
python -m src.setup
python -m src.build
```

Đăng nhập Kaggle một lần trên máy. `src.setup` tải và xác minh 14 gói ZIP dữ
liệu (tổng khoảng 2,9 GB) cùng bộ model đã huấn luyện. Chừa khoảng 9 GB cho
bản tải, dữ liệu giải nén, cache và HTML. Máy đã có dữ liệu và model có thể
dùng lại các tệp đó.

`src.build` dùng [book/_toc.yml](book/_toc.yml) để chạy cả 16 notebook, dừng
khi lỗi thực thi và xuất trang đầu tại **`book/_build/html/index.html`**.
Bản HTML trên GitHub Pages có thể đọc trực tiếp trong trình duyệt.

### Chạy riêng một notebook

```powershell
python -m notebook
```

Mở một file `.ipynb` trong `book/time_series/` hoặc `book/image/`, chọn kernel
Python của `.venv` rồi **Run All**. Mỗi chương tự nạp dữ liệu và gọi các hàm
trong `src/`. Bảng và hình nằm ngay dưới mã thực nghiệm. Mục **Nhật ký thực
thi và số liệu chi tiết** chứa thông báo và số liệu đầy đủ.

### Chạy qua dòng lệnh

```powershell
python -m src.run --part time-series
python -m src.run --part image
python -m unittest discover -s tests -v
```

`src.run` chạy thực nghiệm và tạo bảng CSV ở `results/metrics/` cùng biểu
đồ PNG ở `results/figures/`.
Thêm `--retrain` để huấn luyện lại các model chính trong môi trường đủ RAM.

### Thư viện

[requirements.txt](requirements.txt) khóa phiên bản các gói cài trực tiếp.
[requirements-lock.txt](requirements-lock.txt) ghi thêm các dependency của
môi trường Windows đã kiểm tra. Phân tích chính dùng NumPy, pandas, Matplotlib,
Seaborn, SciPy, Statsmodels, scikit-learn, OpenCV và `holidays`. Kaggle CLI tải
tài nguyên. Jupyter Book, Notebook và IPython chạy, định dạng và xuất báo cáo.

## Nội dung và kết quả

- **Chuỗi thời gian.** EDA, nội suy, ADF/KPSS/Phillips–Perron, phân rã, lịch và
  rolling, dị thường, dự báo và Granger. Dự báo chia theo thời gian với đặc
  trưng chỉ dùng thông tin đã có đến phiên hiện tại. Trên 353 phiên test,
  lấy giá phiên hiện tại đạt RMSE 1,0620. Random Forest học thay đổi giá với
  đầy đủ đặc trưng đạt 1,0632. [Chương dự báo](https://torusama.github.io/preprocessing-financial-X-ray/time_series/07_forecasting.html).
- **Ảnh X-quang.** EDA pixel và pHash, resize, màu, chuẩn hóa, tăng cường dữ
  liệu, ablation, PCA, t-SNE và phát hiện cạnh. SSIM/PSNR đo trên mẫu 180 ảnh
  gốc. Trong 11 cấu hình Logistic Regression chính, ảnh 32×32 đạt Accuracy
  cao nhất (72,87%). Bảng theo lớp cho thấy recall thay đổi khác nhau giữa
  lớp đa số và các lớp hiếm. PCA dùng cho đối chứng phân loại chỉ fit trên
  train. [Chương ablation](https://torusama.github.io/preprocessing-financial-X-ray/image/06_ablation_study.html).
- **Thử nghiệm GPU bổ sung.** DenseNet-121 khởi tạo từ CheXpert đạt Accuracy
  74,77%, F1-macro 0,2059 và balanced accuracy 21,19% trên cùng 1.423 ảnh test.
  PyTorch, `torchvision` và `safetensors` thuộc môi trường GPU riêng của thử
  nghiệm này. [Job Kaggle GPU v1](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-accuracy).

Phân tích và giới hạn của từng phép đánh giá nằm trong
[chương tổng kết](https://torusama.github.io/preprocessing-financial-X-ray/report.html).

## Cấu trúc repository

| Đường dẫn | Nội dung |
| --- | --- |
| [book/](book/) | 16 notebook, mục lục và báo cáo tổng kết |
| [src/](src/) | Tải dữ liệu, phân tích chuỗi, xử lý ảnh, đánh giá và build |
| `results/` | Đầu ra tạo cục bộ khi chạy thí nghiệm hoặc build. Git giữ hai bảng từ job GPU. |
| [scripts/](scripts/) · [kaggle/](kaggle/) | Chuẩn bị dữ liệu, đóng gói và chạy các job Kaggle |
| [tests/](tests/) | Kiểm thử công thức, chuẩn hóa và đặc trưng dự báo |

## Duy trì và xuất bản

Nhánh `main` giữ nguồn. GitHub Pages phục vụ HTML từ thư mục gốc của nhánh
`gh-pages`. Khi xuất bản một lần build mới, đưa nội dung
`book/_build/html/` và tệp `.nojekyll` vào nhánh đó. Workflow
**Verify Jupyter Book build** kiểm tra build trên GitHub Actions với secret
`KAGGLE_API_TOKEN` có quyền đọc. Dữ liệu, model, log và đầu ra build cục bộ
được bỏ qua bằng [.gitignore](.gitignore).

<details>
<summary>Lệnh dành cho người duy trì tài nguyên Kaggle</summary>

```powershell
python scripts/submit_training.py --update
python -m kaggle kernels status vtan2405/preprocessing-financial-xray-training
python scripts/fetch_training.py
python scripts/fetch_accuracy.py --version 1
```

Lệnh `submit_training.py --update` cập nhật dataset mã nguồn và tạo phiên
bản train mới. Khi lấy bản mới, dùng `fetch_training.py --kernel` với mã job
gồm cả số phiên bản. Các lệnh tải mặc định dùng bản đã khóa trong
[artifacts.json](artifacts.json). Mã chọn mẫu và đóng gói nằm trong
[scripts/prepare_kaggle.py](scripts/prepare_kaggle.py) và
[scripts/publish_models.py](scripts/publish_models.py).

</details>
