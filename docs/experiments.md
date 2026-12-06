# Nhật ký thử nghiệm

Báo cáo điểm kiểm định theo từng cửa sổ 16 ngày. So sánh các thay đổi trên cùng tập ID và ghi điểm Kaggle riêng khi có bản nộp.

## 001. Baseline theo mùa vụ tuần

- **Giả thuyết**. Doanh số của cùng thứ trong tuần gần nhất là một mốc so sánh cho các mô hình sau.
- **Cách làm**. Lặp lại bảy ngày doanh số cuối trước và đến cutoff, khớp theo thứ.
- **Mã chạy**. [scripts/baseline.py](../scripts/baseline.py).
- **Phạm vi**. Ba kỳ 16 ngày, mỗi kỳ 28.512 ID. Mỗi dự báo tra dữ liệu của bảy ngày đến cutoff.

| Kỳ dự báo | RMSLE |
| --- | ---: |
| 15–30/06/2017 | 0,52146 |
| 15–30/07/2017 | 0,52117 |
| 31/07–15/08/2017 | 0,61704 |
| **Trung bình** | **0,55322** |

Kỳ 31/07–15/08 có sai số cao nhất. Bước tiếp theo là xây đặc trưng theo cutoff và kiểm tra LightGBM trên cả ba kỳ.

## Lịch sử nộp Kaggle

[Lộ trình nộp đến Step 23](submission-roadmap.md) ghi 25 lần đối chiếu CSV. Bản tốt nhất là Step 23 với 0,36594. Bản mới nhất là Step 23 với 0,36594.

| Step | Thay đổi | RMSLE nội bộ | Kaggle |
| --- | --- | ---: | ---: |
| 20 | Rút cửa sổ chuẩn hóa nhánh đệ quy xuống 180 ngày và chia dự báo trực tiếp theo hai khối ngày. | 0,37919 | 0,36598 |
| 21 | Thử dự báo log-sales trực tiếp trên thang mục tiêu gốc và mô hình hurdle hai tầng theo nhóm hàng. | 0,37920 | 0,36599 |
| 22 | Điều chỉnh tín hiệu kỳ nghỉ Puente ở lượng giao dịch dự báo và các độ trễ doanh số. | 0,37919 | 0,36598 |
| 23 | Thêm đặc trưng cửa hàng tương đồng trong cùng nhóm hàng, nhánh đệ quy 120 ngày và nhánh trực tiếp chia ba khối. | — | 0,36594 |

## Mẫu ghi thử nghiệm tiếp theo

```text
Tên và commit:
Giả thuyết:
Mô hình tham chiếu:
Thay đổi dữ liệu, đặc trưng hoặc mô hình:
Kỳ và số dòng được đánh giá:
RMSLE mỗi kỳ và trung bình:
Chênh lệch với tham chiếu:
Điểm Kaggle, tên file và ngày nộp (nếu có):
Ca sai số đáng chú ý:
Quyết định và bước tiếp:
```
