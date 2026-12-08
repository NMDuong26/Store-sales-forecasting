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

[Lộ trình nộp đến Step 40](submission-roadmap.md) ghi từng CSV và điểm Kaggle. Step 39 đạt 0,36506 và Step 40 đạt 0,36507. RMSLE nội bộ là trung bình ba kỳ 16 ngày của tổ hợp được xuất trong notebook.

| Step | Thay đổi | RMSLE nội bộ | Kaggle |
| --- | --- | ---: | ---: |
| 20 | Rút cửa sổ chuẩn hóa nhánh đệ quy xuống 180 ngày và chia dự báo trực tiếp theo hai khối ngày. | 0,37919 | 0,36598 |
| 21 | Thử dự báo log-sales trực tiếp trên thang mục tiêu gốc và mô hình hurdle hai tầng theo nhóm hàng. | 0,37920 | 0,36599 |
| 22 | Điều chỉnh tín hiệu kỳ nghỉ Puente ở lượng giao dịch dự báo và các độ trễ doanh số. | 0,37919 | 0,36598 |
| 23 | Thêm đặc trưng cửa hàng tương đồng trong cùng nhóm hàng, nhánh đệ quy 120 ngày và nhánh trực tiếp chia ba khối. | — | 0,36594 |
| 24 | Mở rộng cửa sổ huấn luyện, giữ chuẩn hóa Z-score theo chuỗi và chia dự báo trực tiếp thành ba chặng. [Notebook](../notebooks/step24_pf_z_multiyear_promo_peer_grand_duong.ipynb) | 0,37926 | 0,36585 |
| 25 | Thử loss Huber trên log-sales và rút gọn tổ hợp theo chặng. [Notebook](../notebooks/step25_multiyear_huber_dirv6_logrec_grand_duong.ipynb) | 0,37921 | 0,36570 |
| 26 | Dùng mức log-sales gần một năm làm tâm thích nghi cho nhánh Huber và thử tổ hợp tám cột. [Notebook](../notebooks/step26_multiyear_mu365_logrec_clean8_grand_duong.ipynb) | 0,37922 | 0,36562 |
| 27 | Đối chứng mô hình trực tiếp và WaveNet với tổ hợp Huber bảy cột. [Notebook](../notebooks/step27_clean7_pure_huber_ablation_grand_duong.ipynb) | 0,37930 | 0,36559 |
| 28 | Thử nhánh Huber theo nhóm hàng trên toàn lịch sử và so sánh các đầu vào toàn lịch sử. [Notebook](../notebooks/step28_fullhist_s2cat_pfz_fh28_grand_duong.ipynb) | 0,37943 | 0,36559 |
| 29 | Thử hurdle dự báo xác suất có bán và mức doanh số khi có bán, rồi ghép theo hai chế độ. [Notebook](../notebooks/step29_2regime_hurdle_intermittency_grand_duong.ipynb) | 0,37894 | 0,36585 |
| 30B | Đối chứng bỏ thống kê cửa sổ 24 ngày ở nhánh S3 và chọn một tổ hợp gọn hơn. [Notebook](../notebooks/step30b_s3_no_st24_top5_grand_duong.ipynb) | 0,37928 | 0,36559 |
| 31 | Làm sạch đợt gián đoạn dữ liệu theo nhóm hàng và kết hợp boosted hybrid với dự báo trực tiếp V7. [Notebook](../notebooks/step31_etl_clean_boosted_hybrid_direct_v7_grand_duong.ipynb) | 0,37911 | 0,36554 |
| 32 | Huấn luyện lại nhánh theo nhóm hàng trên dữ liệu đã làm sạch, với hai dạng chuẩn hóa log-sales và Z-score. [Notebook](../notebooks/step32_etl_v2_core_triple_grand_duong.ipynb) | 0,37898 | 0,36545 |
| 33 | So sánh loss L2 trên lịch sử gần với nhánh Huber nhiều năm. [Notebook](../notebooks/step33_recent_l2_etl_v2_grand_duong.ipynb) | 0,37896 | 0,36550 |
| 34 | Kết hợp boosted hybrid bỏ thống kê st24 với các mô hình theo nhóm hàng đã làm sạch. [Notebook](../notebooks/step34_nost24_hyb_v2_etl_grand_duong.ipynb) | 0,37860 | 0,36531 |
| 35 | Ghép ba nhánh boosted hybrid, S2 CatBoost và dự báo toàn cục bổ sung. [Notebook](../notebooks/step35_hyb_tri_zclean_s2cat_grand_duong.ipynb) | 0,37872 | 0,36522 |
| 36 | So sánh boosted hybrid chuẩn hóa Z-score trên lịch sử một năm và toàn lịch sử. [Notebook](../notebooks/step36_hyb_z_multiscale_grand_duong.ipynb) | 0,37884 | 0,36516 |
| 37 | Thử bỏ S9 và đưa XGBoost Huber cùng nhánh Z-score đã làm sạch vào tổ hợp. [Notebook](../notebooks/step37_zero_s9_xgb_elite_pfz_clean_grand_duong.ipynb) | 0,37903 | 0,36507 |
| 38 | Cân lại tổ hợp với boosted hybrid, S3 hurdle và một tỷ trọng nhỏ cho S9. [Notebook](../notebooks/step38_surgical_p31_s3hur_clean11_grand_duong.ipynb) | 0,37911 | 0,36507 |
| 39 | Thêm nhánh học sâu hurdle và dự báo trực tiếp toàn cục 16 ngày. Ghép hai nhánh theo chặng. [Notebook](../notebooks/step39_dl_v2_gz_dir_v2_dual_grand_duong.ipynb) | 0,37911 | 0,36506 |
| 40 | Đối chứng Poisson và Tweedie. Xuất dự báo ba nhánh theo chặng với quy tắc giữ 0 cho chuỗi bất hoạt. [Notebook](../notebooks/step40_grand_finale_tri_branch_hz3_duong.ipynb) | 0,37921 | 0,36507 |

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
