# Tổng kết và giới hạn

**Persistence có RMSE thấp nhất ở dự báo Visa. Các mô hình ảnh vẫn khó nhận diện
lớp hiếm, kể cả khi Accuracy tăng.**

Theo đề, phần (a) dùng chuỗi thời gian và phần (b) dùng ảnh số. Bảng và biểu đồ
chi tiết được xuất từ code ở từng chương và lưu trong `results/`.

## Chuỗi thời gian tài chính

Chuỗi giá Visa có 1.762 phiên. Trong thí nghiệm che 88 giá trị, linear đạt
RMSE 0,5026, thấp hơn forward fill 0,7206 và polynomial bậc 2 là 0,6175.
Đây là khôi phục hồi cứu hai phía, không dùng làm đầu vào dự báo.

Giá gốc chưa được các kiểm định ủng hộ tính dừng: ADF p=0,9527 và KPSS p=0,01
ở biên bảng tra. Sai phân bậc 1, bậc 2 và log-return được cả ba kiểm định ủng hộ.
Ưu tiên sai phân bậc 1 thay vì sai phân thêm khi đã đạt mục tiêu tính dừng.

So sánh ba cách phân rã trên cùng 1.758 phiên hợp lệ. Tỉ lệ phương sai phần dư
của mô hình cộng là 0,0004214, mô hình nhân là 0,0004222, và STL là 0,0009509.
Dự báo dùng đặc trưng STL tính đến phiên hiện tại để tránh đọc dữ liệu tương lai.
[Chương phân rã chuỗi](time_series/04_decomposition.ipynb).

| Mô hình dự báo | MAE | RMSE | Số phiên test |
| --- | ---: | ---: | ---: |
| Random Forest | 3,9413 | 4,6854 | 353 |
| Persistence | 0,7914 | 1,0620 | 353 |
| Random Forest học thay đổi, chỉ dùng lag | 0,7902 | 1,0661 | 353 |
| Random Forest học thay đổi, đủ đặc trưng | 0,7902 | 1,0632 | 353 |
| Chọn bằng validation theo thời gian | 0,7914 | 1,0620 | 353 |

Random Forest dự báo trực tiếp mức giá gặp khó khi giá test vượt miền train.
Học mức thay đổi đưa RMSE từ 4,6854 xuống 1,0632 với bộ đặc trưng đầy đủ.
Khi giữ cố định mô hình và tập test, lịch, rolling và STL giảm RMSE khoảng
0,0029 so với chỉ dùng lag. Mức cải thiện nhỏ và cả hai cấu hình vẫn cao hơn
persistence về RMSE. Validation chọn trọng số thay đổi bằng 0, nên cấu hình
được chọn trên train cho kết quả đúng bằng persistence.

Granger còn hai hướng sau hiệu chỉnh FDR: AXP→JPM và MA→AXP, cùng adjusted
p-value khoảng 0,0481 với năm lag cố định. Kết quả gần mức 0,05 và phụ thuộc
cấu hình, cần diễn giải thận trọng.

## Ảnh X-quang ngực

Toàn bộ 7.000 ảnh giữ lại sau kiểm tra file trùng tuyệt đối. Có 212 cặp gần
trùng theo pHash, liên quan 4,9% số ảnh, được gộp nhóm trước khi chia tập.
Train có 5.577 ảnh, test có 1.423 ảnh. Lớp lớn nhất gấp khoảng 54,24 lần lớp nhỏ
nhất, nên Accuracy cần đi cùng F1-macro.

| Kích thước | SSIM trung bình | PSNR trung bình |
| --- | ---: | ---: |
| 32×32 | 0,8640 | 26,63 dB |
| 64×64 | 0,8886 | 29,76 dB |
| 128×128 | 0,9135 | 32,65 dB |

Chất lượng tái tạo tăng theo kích thước trên mẫu 180 ảnh gốc. PCA 50 thành phần
giải thích khoảng 90,64% phương sai ở grayscale/RGB/HSV, còn LAB khoảng 90,35%.
RGB lặp kênh không bổ sung thông tin màu. PCA chuyên sâu trên 7.000 ảnh cần
46, 120 và 643 thành phần để đạt tương ứng 90%, 95% và 99% phương sai.

Global và per-channel Z-score cho cùng thống kê trên ảnh xám lặp kênh. P-value
KS đều rất nhỏ vì đổi thang pixel, không chứng minh chất lượng phân loại tăng.
Giá trị p-value in bằng 0,0 biểu thị giới hạn độ chính xác số, không phải xác
suất bằng không theo nghĩa toán học.
ANOVA mật độ cạnh có p-value dưới 0,001 ở cả sáu cấu hình nhưng còn giới hạn
độc lập theo bệnh nhân và kiểm định nhiều lần.
Hiệu ứng lớn nhất cũng chỉ giải thích khoảng 1,54% phương sai mật độ cạnh.

Cả 11 cấu hình Logistic Regression hội tụ sau khi quy đổi nhóm pixel thô về
0–1 và tăng giới hạn vòng lặp. Baseline mới đạt Accuracy 67,25%, so với 60,44%
ở lần chạy cũ. Cỡ 32×32 có Accuracy cao nhất trong ablation, 72,87%, với
balanced accuracy 18,41%. So với baseline 64×64, recall `No Finding` tăng
từ 89,19% lên 97,63%, còn recall `Infiltration` giảm từ 5,13% xuống 1,28%.
Cỡ 128×128 có F1-macro 0,1811 so với 0,1785 của cỡ 32×32. Dùng 64×64 làm
cỡ chuẩn cân bằng mức giữ chi tiết ảnh và dung lượng. Ba cách biểu diễn màu
có chênh lệch F1-macro nhỏ. Augmentation nâng F1-macro từ 0,1725 lên 0,1803
và recall `Effusion` từ 7,04% lên 11,27%. Cần thêm lần chia để kiểm tra độ
ổn định của các chênh lệch này. [Bảng và biểu đồ recall của ablation](image/06_ablation_study.ipynb).

### Đối chứng PCA và phát hiện cạnh

| Biểu diễn ảnh 64×64 | Số đặc trưng | Accuracy | F1-macro | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Pixel mức xám | 4.096 | 67,25% | 0,1725 | 17,62% |
| PCA chỉ fit trên train | 50 | 73,79% | 0,1417 | 16,59% |
| Mật độ cạnh | 6 | 74,14% | 0,1419 | 16,67% |

Trên cùng train/test và cấu hình Logistic Regression, PCA nén đầu vào từ
4.096 xuống 50 chiều. F1-macro và balanced accuracy đều giảm. Sáu mật độ
cạnh cho điểm trùng mốc lớp đa số, phù hợp với kích thước hiệu ứng nhỏ của
ANOVA. Kết quả này áp dụng cho biểu diễn mật độ cạnh toàn ảnh.

### Chọn cấu hình bằng validation

| Mô hình trên tập test | Accuracy | F1-macro | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Logistic Regression chọn bằng validation theo bệnh nhân | 74,21% | 0,1441 | 16,77% |
| Luôn đoán lớp đa số `No Finding` | 74,14% | 0,1419 | 16,67% |

Validation chọn ảnh cường độ 16×16, C=0,03 và trọng số lớp mặc định. Accuracy
74,21% chỉ hơn mốc đa số đúng một ảnh trong 1.423 ảnh test. Mô hình này nhận
đúng một ảnh `Infiltration` và bỏ sót toàn bộ ảnh của bốn lớp bệnh còn lại.
Một số cấu hình ablation có F1-macro cao hơn dù Accuracy thấp hơn. Kết quả cho
thấy tối ưu Accuracy trên tập mất cân bằng có thể ưu tiên lớp đa số và chưa
giải quyết phân loại các lớp hiếm.

### Thử nghiệm bổ sung trên Kaggle GPU

DenseNet-121 khởi tạo từ trọng số CheXpert dùng cùng 1.423 ảnh test. Trong
5.577 ảnh train gốc, 4.496 ảnh dùng huấn luyện và 1.081 ảnh dùng validation.
Chia theo nhóm bệnh nhân và ảnh gần trùng. Validation so sánh bộ trích đặc
trưng đóng băng với tinh chỉnh hai khối cuối, rồi chọn epoch 1 của mô hình
tinh chỉnh với logit lớp `No Finding` cộng 0,6. Cấu hình này đạt Accuracy
76,04% trên validation. [Kaggle GPU, phiên bản 1](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-accuracy).

| Mô hình trên tập test | Accuracy | F1-macro | Balanced accuracy |
| --- | ---: | ---: | ---: |
| DenseNet-121 tinh chỉnh | 74,77% | 0,2059 | 21,19% |
| Luôn đoán lớp đa số `No Finding` | 74,14% | 0,1419 | 16,67% |

DenseNet đúng 1.064 ảnh, hơn mốc đa số 9 ảnh và chưa đạt mục tiêu thử nghiệm
80%. Recall của `No Finding` là 98,96% (1.044/1.055) và của `Effusion` là
28,17% (20/71). Recall bằng 0 ở bốn lớp còn lại. Chênh lệch giữa Accuracy
và balanced accuracy cho thấy kết quả phụ thuộc nhiều vào lớp đa số.
Các đối chứng Logistic Regression ở chương ablation dùng cùng mô hình để
đo tác động của từng phép tiền xử lý.

## Giới hạn thực nghiệm

- Phạm vi ảnh là mẫu 7.000 ảnh sáu lớp, loại ảnh nhiều nhãn, không đại diện đầy đủ
  cho 14 bệnh của NIH. Sau lọc file trùng vẫn kiểm tra ngưỡng ít nhất 5.000 ảnh.
- SSIM/PSNR đo trên 180 ảnh gốc có lưu tên, t-SNE dùng mẫu 1.500 điểm. Histogram
  và PCA chuyên sâu thực hiện trên toàn tập đã scope.
- pHash là gợi ý gần trùng. Các ảnh gần trùng được gộp nhóm, chỉ file trùng tuyệt
  đối mới bị loại tự động.
- P-value KS trên pixel và ANOVA trên nhiều ảnh cùng bệnh nhân có giới hạn về
  độc lập quan sát. Các phép so sánh nhiều lần cần được diễn giải thận trọng.
- Thứ hạng ablation trên một tập test mang tính mô tả. Thí nghiệm tối ưu chọn
  cấu hình trên ba fold của tập train. Tập test cố định cũng đã dùng để báo cáo
  phiên bản trước, nên các điểm hiện tại chưa phải xác nhận trên tập ngoài.
- Thử nghiệm DenseNet chọn theo Accuracy trước F1-macro. Cách chọn này phù
  hợp với mục tiêu 80% Accuracy nhưng có thể chọn mô hình nhận diện ít lớp hơn
  khi tập validation lệch lớp.
- Granger phản ánh thông tin dự báo có điều kiện trong mô hình đã chọn, không
  chứng minh nhân quả ngoài thực tế.

## Tài liệu tham khảo

- [Đề bài của môn học](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/).
- [NYSE — Kaggle](https://www.kaggle.com/datasets/dgawlik/nyse).
- [NIH Chest X-rays — Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data).
- [Mã nguồn và 16 notebook trên GitHub](https://github.com/torusama/preprocessing-financial-X-ray).
- [Gói dữ liệu dùng trong bài — Kaggle notebook v2](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data).
- [Bộ model và manifest chia tập — Kaggle Dataset v2](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models/versions/2).
- [Huấn luyện Random Forest và Logistic Regression — Kaggle notebook v4](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-training).
- [Trọng số CheXpert khởi tạo DenseNet-121](https://huggingface.co/itsomk/chexpert-densenet121/tree/81be45e4d43011e8f50e17d002190c76cb069edd).
- Wang et al. (2017), *ChestX-ray8: Hospital-scale Chest X-ray Database and
  Benchmarks on Weakly-Supervised Classification and Localization of Common
  Thorax Diseases*, CVPR.
- [Statsmodels time series](https://www.statsmodels.org/stable/tsa.html).
- [Scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html).
- [OpenCV HOGDescriptor](https://docs.opencv.org/4.x/d5/d33/structcv_1_1HOGDescriptor.html).
- [Scikit-learn StratifiedGroupKFold](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).
- [Phillips–Perron: công thức tham chiếu](https://github.com/bashtage/arch/blob/main/arch/unitroot/unitroot.py).
- [Jupyter Book 1.x](https://jupyter-book.readthedocs.io/v1/).
