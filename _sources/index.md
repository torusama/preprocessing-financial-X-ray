# Tiền xử lý dữ liệu tài chính và ảnh X-quang

**Võ Tấn An — MSSV 24127318**

Môn Khai thác dữ liệu, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

Cuốn book nghiên cứu hai dạng dữ liệu theo đề `preprocessing.md`: chuỗi thời gian
giá cổ phiếu và ảnh X-quang ngực. Mục tiêu là giải thích, triển khai và đo lường tác
động của các kỹ thuật tiền xử lý bằng thực nghiệm có đối chứng.

Phần tài chính dùng giá điều chỉnh của V, MA, AXP, JPM từ
[NYSE trên Kaggle](https://www.kaggle.com/datasets/dgawlik/nyse). Phần ảnh lấy 7.000
ảnh một nhãn từ sáu lớp của
[NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data).

Các chương có thể chạy độc lập. Bước chuẩn bị tự tải dữ liệu bằng Kaggle CLI.
Mô hình đã train được tải cùng cấu hình và danh sách train/test qua lệnh
`python -m src.setup`. Job `kaggle/train/` huấn luyện trên Kaggle bằng CLI.
Hướng dẫn cài đặt và build đầy đủ nằm trong README của repository.

Mọi kết quả số trong book là đầu ra từ code. Mô hình tài chính không phục vụ
đầu tư, mô hình ảnh không phục vụ chẩn đoán. Các giới hạn thống kê và khả năng
rò rỉ dữ liệu được thảo luận ở từng chương.
