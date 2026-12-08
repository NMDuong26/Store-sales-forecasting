# Lộ trình phát triển

Mỗi giai đoạn tạo ra một kết quả có thể kiểm tra và giải thích lại.

| Giai đoạn | Công việc | Đầu ra và cách kiểm tra |
| --- | --- | --- |
| 01. Khám phá dữ liệu | Kiểm tra ngày, khóa cửa hàng–nhóm hàng, độ phủ, dòng thiếu, số 0 và thay đổi khuyến mãi. | [Notebook](../notebooks/01_data_audit.ipynb) chạy từ CSV gốc. Kiểm tra số dòng và khóa trùng. |
| 02. Kiểm định và baseline | Cố định ba cutoff, dự báo 16 ngày và lấy mô hình mùa vụ tuần làm mốc. | [Script baseline](../scripts/baseline.py) in điểm từng kỳ. Mỗi kỳ có 28.512 dòng. |
| 03. Tiền xử lý và đặc trưng | Dựng bảng theo cutoff, ghép lịch và khuyến mãi. Tạo lag 7, lag 14 và thống kê trượt. | Một lệnh dựng bảng. Kiểm tra số dòng, ID trùng, giá trị thiếu và ngày nguồn của các lag. |
| 04. Mô hình cây | Train LightGBM với bộ đặc trưng tối thiểu. Thêm từng nhóm đặc trưng, rồi so sánh dự báo trực tiếp với đệ quy. | Bảng RMSLE cùng kỳ và cùng ID với baseline. Đồ thị thực tế và dự báo cho một ca sai số. |
| 05. Học sâu | Dựng cửa sổ lịch sử và huấn luyện mạng dự báo đồng thời 16 ngày. Đánh giá thêm phần xử lý doanh số bằng 0 nếu cần. | Lệnh train có cấu hình và seed. Bảng điểm cùng giao thức kiểm định. |
| 06. Tổ hợp và giải thích | Học trọng số từ dự báo ngoài mẫu. So sánh trọng số chung với trọng số theo chặng dự báo. Dùng SHAP cho một mô hình cây. | Kết quả có và không ghép, biểu đồ theo ngày dự báo và một ca giải thích cụ thể. |
| 07. Xuất dự báo và cập nhật | Xuất `id,sales`, kiểm tra đủ ID và giá trị không âm. Ghi điểm Kaggle theo phiên bản nếu có. | CSV có 28.512 dòng theo thứ tự test, kèm cấu hình và mục tương ứng trong nhật ký. |

## Từ Step 24 đến Step 40

- Step 24–30B so sánh cửa sổ lịch sử, loss Huber, WaveNet và mô hình hurdle cho chuỗi bán gián đoạn.
- Step 31–38 làm sạch đợt gián đoạn dữ liệu, rồi thử lại tổ hợp boosting trực tiếp và đệ quy.
- Step 39–40 thử nhánh học sâu và dự báo trực tiếp toàn cục, rồi đối chiếu tổ hợp hai nhánh và ba nhánh.

Để tái lập tổ hợp, đặt dữ liệu Kaggle trong `data/raw/` và dựng các dự báo thành phần theo thứ tự trong [nhật ký thử nghiệm](experiments.md). Ô nạp dữ liệu trong notebook ghi các tên CSV cần có trong `results/`. Một số notebook tổng hợp đọc trực tiếp các cache từ lần huấn luyện trước. Checkout mới cần tạo lại hoặc bổ sung các cache đó để chạy trọn vẹn các notebook tổng hợp.

Step 39 đạt 0,36506, thấp nhất trong phạm vi đến Step 40. Xem [lịch sử bản nộp và file tương ứng](submission-roadmap.md).
