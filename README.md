# Tiền xử lý dữ liệu tài chính và ảnh X-quang

**Sinh viên: Võ Tấn An — MSSV: 24127318**

Môn Khai thác dữ liệu, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

Đồ án theo [preprocessing.md](preprocessing.md), chọn chuỗi thời gian cho phần
(a) và ảnh số cho phần (b). Nguồn báo cáo là 16 notebook trong một Jupyter Book.
Thiết kế thực nghiệm chi tiết ban đầu được giữ ở
[docs/experiment_design.md](docs/experiment_design.md).

Cuốn book công khai trên [GitHub Pages](https://torusama.github.io/preprocessing-financial-X-ray/).

## Dữ liệu và phạm vi

| Phần | Dữ liệu | Phạm vi |
| --- | --- | --- |
| Chuỗi thời gian | [NYSE](https://www.kaggle.com/datasets/dgawlik/nyse) | Giá đóng cửa điều chỉnh của V, MA, AXP, JPM, 2010–2016. V dùng cho dự báo |
| Ảnh | [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 7.000 ảnh gốc một nhãn, sáu lớp, sample ngẫu nhiên seed 42 |

Sáu lớp ảnh: No Finding (5.207), Infiltration (790), Atelectasis (347), Effusion
(320), Nodule (240), Cardiomegaly (96). Giữ mất cân bằng tự nhiên. Loại file trùng
SHA-256 và gộp bệnh nhân/cặp pHash gần trùng vào cùng nhóm trước khi chia tập.
Sau lọc tiếp tục kiểm tra ít nhất 5.000 ảnh và mọi lớp có mặt trong train/test.

Giữ ảnh gốc để tính SSIM/PSNR. Không push data hoặc model vào Git.
Dữ liệu và model được công khai qua Kaggle để máy khác tự tải về.

| Tài nguyên | Địa chỉ |
| --- | --- |
| Gói ảnh gốc, metadata và bảng giá | [Kaggle data preparation](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) |
| Job huấn luyện trên CPU | [Kaggle training notebook](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-training) |
| Model, cấu hình, train/test, metrics | [Kaggle trained models](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models) |

Luồng tải data cố định **version 2** của notebook Kaggle, không lấy bản mới nhất
một cách ngầm định. Tham chiếu tài nguyên và mã băm nằm trong `artifacts.json`.

## Cài môi trường

Dùng **Python 3.11**, chạy từ thư mục gốc repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Linux/macOS kích hoạt bằng `source .venv/bin/activate`. Nếu PowerShell chặn
Activate.ps1, dùng trực tiếp `.\.venv\Scripts\python.exe` thay cho `python`.
Không cần đổi chính sách hệ thống.

Dependency trực tiếp được khóa trong `requirements.txt`. `requirements-lock.txt`
ghi đầy đủ phiên bản môi trường Windows đã kiểm tra. Runtime chỉ dùng thư viện
thuộc phạm vi đề và công cụ notebook/book. `holidays` dùng cho yêu cầu ngày lễ.
Không thêm `arch`, `scikit-image`, `ImageHash` hoặc framework Deep Learning.
PP dùng NumPy/Statsmodels, pHash và SSIM/PSNR dùng NumPy/OpenCV.

## Tải tự động data và model

Đăng nhập Kaggle một lần trên máy, sau đó chạy:

```powershell
kaggle auth login
python -m src.setup
```

Setup tải data khoảng 2,9 GB trong 14 ZIP nhỏ và model đã train. Cần khoảng
9 GB trống cho bản tải, ảnh giải nén, cache và book. Các lần chạy sau dùng lại
file đã có. Model bundle được kiểm tra SHA-256 trước khi giải nén. Chỉ nạp pickle
của chính repo qua luồng kiểm tra này. Token Kaggle chỉ ở cấu hình cá nhân.

Nếu muốn tải riêng dữ liệu:

```powershell
python -m src.setup --data-only
```

## Chạy các phần

```powershell
python -m src.run
python -m src.run --part time-series
python -m src.run --part image
```

Mặc định nạp model đã có hoặc tự tải phiên bản công khai đã khóa. Gói chứa
Random Forest dự báo giá, hai Random Forest dự báo thay đổi, 11 cấu hình
Logistic Regression đối chứng và một Logistic Regression được chọn bằng
validation theo nhóm bệnh nhân. Việc train chính chạy trên Kaggle bằng CLI.

```powershell
python scripts/submit_training.py
kaggle kernels status vtan2405/preprocessing-financial-xray-training
python scripts/fetch_training.py
```

Nếu dataset mã nguồn đã tồn tại, dùng `python scripts/submit_training.py --update`.
`fetch_training.py` mặc định tải phiên bản train đã ghi trong `artifacts.json`.
Với job mới, truyền `--kernel vtan2405/preprocessing-financial-xray-training/N`
và cập nhật phiên bản đã kiểm thử trong registry trước khi nộp.
Job chính chạy Random Forest và Logistic Regression của scikit-learn trên CPU
để thực hiện các đối chứng theo đề.
`--retrain` trong `src.run` là lựa chọn chạy train trực tiếp ở môi trường đủ RAM,
không phải lệnh mặc định để máy thầy chạy lại bài.

Các mô hình trong gói mặc định được train trên dữ liệu đồ án.

- Chuỗi thời gian: EDA, 5 cấu hình nội suy, ADF/KPSS/PP, 3 cách phân rã, đặc trưng
  lịch và rolling, 3 cách phát hiện dị thường, dự báo và 12 hướng Granger với FDR.
- Ảnh: histogram/KDE toàn tập, pHash, 3 kích thước, 4 không gian màu, 4 cách chuẩn
  hóa, 5 phép augmentation, ablation, PCA đủ ngưỡng 99% và 6 cấu hình cạnh.
- Dự báo chia theo thời gian. Lag và tham số học từ train. Điểm cuối STL được
  tính trên cửa sổ quá khứ, không dùng STL toàn chuỗi làm đặc trưng dự báo.
- Ảnh chia theo bệnh nhân và nhóm gần trùng. Không augmentation test hoặc học
  thống kê chuẩn hóa từ test. Giữ cảnh báo và cờ hội tụ của Logistic Regression.

Bảng lưu ở `results/metrics/`, hình ở `results/figures/`. Mỗi kết quả số đều được
in và giữ trong biến Python. File môi trường và cấu hình nằm trong `results/`.
Log cục bộ nằm trong `logs/`, riêng log tải từ Kaggle nằm trong `logs/kaggle/`.

### Thử nghiệm GPU với mục tiêu Accuracy 80%

Thử nghiệm riêng dùng DenseNet-121 với trọng số
[CheXpert](https://huggingface.co/itsomk/chexpert-densenet121), khóa theo phiên bản
checkpoint. Tập test NIH giữ nguyên 1.423 ảnh thuộc sáu lớp. Validation được
chia bên trong train theo nhóm bệnh nhân và ảnh gần trùng. So sánh đầu phân
loại tuyến tính trên đặc trưng DenseNet với DenseNet tinh chỉnh. Chọn model,
epoch và ngưỡng trên validation trước khi tính Accuracy, F1-macro, balanced
accuracy và recall từng lớp trên test. Ablation trong book dùng Logistic
Regression như yêu cầu của đề.

Job GPU phiên bản 1 hoàn tất với Accuracy **74,77%**, F1-macro **0,2059** và
balanced accuracy **21,19%** trên 1.423 ảnh test. Accuracy còn dưới mục tiêu
80%. [Kaggle GPU](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-accuracy).

```powershell
kaggle kernels status vtan2405/preprocessing-financial-xray-accuracy/1
python scripts/fetch_accuracy.py --version 1
```

Lệnh tải đối chiếu kết quả theo lớp và SHA-256 của checkpoint. Gói thử nghiệm
nằm trong `artifacts/accuracy/version_1/`, cùng `verified_summary.json`. Các bảng
đã đối chiếu nằm trong `results/metrics/image_gpu_test.csv` và
`results/metrics/image_gpu_by_class.csv`. Khi cần huấn luyện lại trên tài khoản
Kaggle có GPU, dùng `kaggle kernels push -p kaggle/accuracy --accelerator NvidiaTeslaT4 -t 7200`.

## Notebook và build book

```powershell
python -m notebook
```

Chọn kernel Python của `.venv`, mở notebook trong `book/`. Mỗi chương tự nạp dữ
liệu và không phụ thuộc biến của chương trước. Mỗi notebook trình bày thiết kế,
lệnh chạy, bảng và hình kết quả, sau đó phân tích các giới hạn. Mục **Nhật ký
thực thi và số liệu chi tiết** có thể mở để đọc toàn bộ thông báo từ code.

```powershell
python -m unittest discover -s tests -v
python -m src.build
```

Book chạy lại mọi notebook với `execute_notebooks: force` và dừng khi lỗi.
Lệnh build đặt UTF-8 để hỗ trợ đường dẫn tiếng Việt trên Windows, đồng thời
dừng khi có cảnh báo của trình dựng book.
HTML ở `book/_build/html/index.html`. Build phần ảnh cần nhiều thời gian hơn
chuỗi thời gian. SSIM/PSNR đo trên **180 ảnh gốc** có lưu danh sách mẫu, t-SNE
dùng tối đa 1.500 điểm. Histogram, PCA chuyên sâu và ablation dùng toàn bộ scope.
Trong đối chứng bổ sung, PCA chỉ fit trên train. Mật độ cạnh được tính riêng
cho từng ảnh từ sáu cấu hình Sobel, Prewitt và Canny.

## Cấu trúc

```text
book/                       nguồn Jupyter Book và 16 notebook
src/common.py               lưu kết quả, model, mã băm
src/data_loader.py          tải Kaggle và đọc dữ liệu
src/time_series.py          phân tích chuỗi và dự báo
src/image.py                xử lý ảnh và phân loại
src/setup.py                lệnh tải data và model
src/run.py                  lệnh chạy thực nghiệm
scripts/prepare_kaggle.py   chọn mẫu ảnh gốc trên Kaggle
scripts/publish_models.py   đóng gói và công khai model
kaggle/train/              job train trên Kaggle bằng CLI
kaggle/accuracy/           thử nghiệm DenseNet-121 trên Kaggle GPU
results/                   bảng số liệu, hình, cấu hình thật
models/                    model tải về hoặc tự train, không commit
data/                      dữ liệu và cache, không commit
tests/                     kiểm tra công thức và chống rò rỉ tương lai
```

## Cập nhật tài nguyên công khai

Chủ tài khoản có thể chạy lại mã chuẩn bị data bằng lệnh sau. Lệnh này tạo
version mới công khai, không cần chạy khi chỉ chấm hoặc tải tài nguyên.

```powershell
kaggle kernels push -p scripts
```

Job Kaggle xuất gói nén chứa các model và `artifacts.json` chứa mã
băm. Chủ tài khoản tải output này rồi công khai bằng Kaggle Dataset. Script sau
dành cho môi trường đang có đủ model đã train:

```powershell
python scripts/fetch_training.py --publish
```

Gói công khai có tên `models_bundle.bin`, bên trong là ZIP. Đuôi `.bin` giữ
nguyên gói khi tạo dataset Kaggle, tránh Kaggle tự giải nén. `src.setup` kiểm tra
mã băm và đọc gói bằng `zipfile`. Nếu đóng gói từ model đang có trong máy:

```powershell
python scripts/publish_models.py
python scripts/publish_models.py --publish
```

Không có `--publish` thì chỉ đóng gói. Có `--publish` thì tạo dataset công khai
lần đầu. Khi dataset đã tồn tại, sau khi đóng gói lại dùng:

```powershell
python scripts/fetch_training.py --kernel vtan2405/preprocessing-financial-xray-training/4 --publish-version 2
```

Nếu thay phiên bản tài nguyên, cần cập nhật mã băm và kiểm tra tải lại trước khi
nộp. Không chạy lệnh xuất bản chỉ để đọc model.

## GitHub Pages và nộp bài

GitHub Pages phục vụ bản HTML đã build từ thư mục gốc nhánh `gh-pages`. Mã nguồn
và notebook nằm trên `main`. Khi cập nhật bài, chạy `python -m src.setup` và
`python -m src.build`, rồi cập nhật nhánh `gh-pages` bằng nội dung
`book/_build/html` cùng file `.nojekyll` rỗng. Cấu hình Pages dùng **Deploy from a
branch**, nhánh `gh-pages` và thư mục `/ (root)`.

Workflow thủ công **Verify Jupyter Book build** cho phép kiểm tra lại từ GitHub
Actions và tải artifact HTML nếu repo có secret `KAGGLE_API_TOKEN` có quyền đọc.
Việc xem website đã xuất bản không cần token Kaggle.

Nộp **một link GitHub Pages của cuốn book** trên Moodle theo đề, không thay bằng
link repository. Không đưa token, `.venv`, data, cache hoặc model vào Git.

## Giới hạn và tài liệu

Mô hình chỉ dùng đánh giá tác động tiền xử lý, không dùng cho đầu tư hoặc chẩn
đoán. Nhãn NIH có thể nhiễu. pHash là gợi ý gần trùng. KS trên pixel có giới hạn
về độc lập quan sát, ANOVA có nhiều ảnh cùng bệnh nhân. Granger không chứng minh
nhân quả thực. Ablation chỉ dùng một test split, không chọn model triển khai từ
thứ hạng test. Chi tiết nằm trong từng notebook và chương tổng kết.

Nguồn gốc NIH: Wang và cộng sự (2017), *ChestX-ray8: Hospital-scale Chest X-ray
Database and Benchmarks on Weakly-Supervised Classification and Localization of
Common Thorax Diseases*, CVPR. Ghi nhận NIH Clinical Center cung cấp dữ liệu.
Các tài liệu thuật toán và thư viện được dẫn ở từng chương.
