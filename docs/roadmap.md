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

## Sau Step 19

Tiếp tục dùng Step 18 với RMSLE Kaggle 0,36599 làm mốc. Trên cùng các kỳ kiểm định, thử bỏ lần lượt từng nhánh dự báo trực tiếp mới của Step 19 và ghi chênh lệch RMSLE theo kỳ, chặng dự báo và nhóm sản phẩm. Xem [lịch sử bản nộp và file tương ứng](submission-roadmap.md).
