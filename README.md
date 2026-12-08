# Dự báo doanh số cửa hàng

Dự đoán doanh số theo ngày cho **54 cửa hàng và 33 nhóm sản phẩm** của Corporación Favorita. Mỗi lần dự báo gồm **16 ngày** cho **1.782 chuỗi cửa hàng–nhóm hàng**, tương ứng 28.512 dòng dự báo.

Dự án đi từ kiểm tra dữ liệu và baseline đến mô hình cây, học sâu và tổ hợp theo chặng dự báo. Các lần thử đến Step 40 được ghi theo thứ tự, kèm điểm kiểm định hoặc điểm Kaggle khi có.

## Quy trình phát triển

| Giai đoạn | Việc thực hiện | Trạng thái |
| --- | --- | --- |
| **Khám phá dữ liệu** | Kiểm tra khóa cửa hàng–nhóm hàng–ngày, phạm vi thời gian, số 0, khuyến mãi và mẫu theo thứ. | [Notebook kiểm tra dữ liệu](notebooks/01_data_audit.ipynb) |
| **Kiểm định và baseline** | Cố định ba kỳ 16 ngày và dự báo theo doanh số cùng thứ ở tuần gần nhất đã quan sát. | [Script baseline](scripts/baseline.py) |
| **Tiền xử lý và tạo đặc trưng** | Dựng bảng theo cutoff, kiểm tra phép ghép và tạo đặc trưng lịch, khuyến mãi, độ trễ doanh số. | [Mã dựng dữ liệu](src/step1_clean_data.py) |
| **Mô hình và đánh giá** | Thử LightGBM, so sánh với baseline, phân tích sai số rồi mở rộng sang học sâu và tổ hợp dự báo. | Theo [lộ trình phát triển](docs/roadmap.md) |

## Dữ liệu

`train.csv` chứa lịch sử doanh số và khuyến mãi. `test.csv` xác định các ngày, cửa hàng, nhóm hàng và ID cần dự báo. Dữ liệu bổ sung về cửa hàng, ngày lễ, giá dầu và giao dịch sẽ được đưa vào theo từng thí nghiệm. [Dữ liệu Kaggle Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)

- Train có **3.000.888 dòng**, trong đó khoảng **31,3%** có doanh số bằng 0. Giá trị 0 quan sát được được giữ riêng với giá trị thiếu.
- Notebook kiểm tra ID, khóa thời gian và độ phủ trước khi làm sạch. Tỷ lệ có khuyến mãi thay đổi rõ trong năm 2014. Đây là một tín hiệu cần lưu ý khi chọn cửa sổ huấn luyện.
- Mỗi đặc trưng sẽ có quy tắc về thời điểm khả dụng. Doanh số dùng cho lag và thống kê trượt phải có trước thời điểm dự báo.

## Baseline và kiểm định

Baseline **seasonal naive theo tuần** lấy doanh số của bảy ngày cuối đã quan sát và lặp theo thứ cho cả 16 ngày. Ví dụ, cả hai thứ Hai trong cửa sổ dự báo dùng doanh số thứ Hai gần nhất tính đến cutoff. RMSLE đo sai số trên thang `log(1 + sales)`. Thấp hơn là tốt hơn.

| Cutoff | Kỳ dự báo | RMSLE |
| --- | --- | ---: |
| 14/06/2017 | 15–30/06/2017 | 0,52146 |
| 14/07/2017 | 15–30/07/2017 | 0,52117 |
| 30/07/2017 | 31/07–15/08/2017 | 0,61704 |
| | **Trung bình ba kỳ** | **0,55322** |

Các kỳ này dùng để kiểm định nội bộ. Kỳ Kaggle 16–31/08/2017 sẽ được theo dõi riêng khi xuất bản nộp.

## Các mốc Kaggle đã ghi nhận

| Lần thử | Thay đổi nổi bật | RMSLE Kaggle |
| --- | --- | ---: |
| Step 0 | Tổ hợp tham chiếu ban đầu | 0,37473 |
| Step 14 | Ghép dự báo trực tiếp và đệ quy theo nhóm hàng | 0,36619 |
| Step 17 | PF-Z365 và tổ hợp theo ba chặng | 0,36615 |
| Step 18 | PF-Log365 và tầng ghép 11 cột | 0,36599 |
| Step 19 | Thử thêm dự báo trực tiếp toàn cục và theo nhóm hàng | 0,36609 |
| Step 20 | Rút cửa sổ chuẩn hóa nhánh đệ quy xuống 180 ngày và chia dự báo trực tiếp theo hai khối ngày. | 0,36598 |
| Step 21 | Thử dự báo log-sales trực tiếp trên thang mục tiêu gốc và mô hình hurdle hai tầng theo nhóm hàng. | 0,36599 |
| Step 22 | Điều chỉnh tín hiệu kỳ nghỉ Puente ở lượng giao dịch dự báo và các độ trễ doanh số. | 0,36598 |
| **Step 23** | Thêm đặc trưng cửa hàng tương đồng trong cùng nhóm hàng, nhánh đệ quy 120 ngày và nhánh trực tiếp chia ba khối. | **0,36594** |
| Step 24 | Mở rộng cửa sổ huấn luyện, giữ chuẩn hóa Z-score theo chuỗi và chia dự báo trực tiếp thành ba chặng. | 0,36585 |
| Step 27 | Đối chứng mô hình trực tiếp và WaveNet với tổ hợp Huber bảy cột. | 0,36559 |
| Step 32 | Huấn luyện lại nhánh theo nhóm hàng trên dữ liệu đã làm sạch, với hai dạng chuẩn hóa log-sales và Z-score. | 0,36545 |
| Step 34 | Kết hợp boosted hybrid bỏ thống kê st24 với các mô hình theo nhóm hàng đã làm sạch. | 0,36531 |
| Step 37 | Thử bỏ S9 và đưa XGBoost Huber cùng nhánh Z-score đã làm sạch vào tổ hợp. | 0,36507 |
| **Step 39** | Thêm nhánh học sâu hurdle và dự báo trực tiếp toàn cục 16 ngày. Ghép hai nhánh theo chặng. | **0,36506** |
| Step 40 | Đối chứng Poisson và Tweedie. Xuất dự báo ba nhánh theo chặng với quy tắc giữ 0 cho chuỗi bất hoạt. | 0,36507 |

**Step 39 đạt điểm Kaggle tốt nhất trong phạm vi repo này với 0,36506. Step 40 là bản mới nhất với 0,36507.** Xem [lộ trình nộp và cập nhật mã](docs/submission-roadmap.md) để tra từng CSV và thứ tự đưa notebook, mã nguồn lên GitHub. Bảng này ghi các kết quả thực nghiệm. Phần dưới liệt kê mã đã được đưa vào repo theo từng đợt.

## Mã mô hình đã đưa vào repo

| Đợt | Nội dung | Điểm vào | Mốc Kaggle |
| --- | --- | --- | ---: |
| Step 1–3 | Làm sạch và dự báo cây | [Notebook mở đầu](notebooks/step1_clean_aug16_and_lead1_duong.ipynb) | 0,36831 |
| Step 4–6 | Học sâu, Tweedie và cách ghép dự báo | [Notebook mở đầu](notebooks/step4_seq_dl_and_grand_reconcile_duong.ipynb) | 0,36816 |
| Step 7–11 | Z-score, Huber, phân cấp và dữ liệu trước mở bán | [Notebook mở đầu](notebooks/step7_clean_pf_znorm_fullhist_duong.ipynb) | 0,36659 |
| Step 12–16 | So sánh mô hình toàn cục, theo nhóm hàng và theo cửa hàng | [Notebook mở đầu](notebooks/step12_global_z_direct_horizon_grand_duong.ipynb) | 0,36619 (Step 14) |
| Step 17 | PF-Z365, Ridge/Huber-Ridge và ghép 12 cột | [Notebook mở đầu](notebooks/step17_recent_pfz365_nontree_linear_grand_duong.ipynb) | 0,36615 |
| Step 18 | PF-Log365 và ghép 11 cột | [Notebook mở đầu](notebooks/step18_recent_pf_log365_clean_grand_duong.ipynb) | 0,36599 |
| Step 19 | Thử nghiệm dự báo trực tiếp trên lịch sử gần | [Notebook mở đầu](notebooks/step19_recent_global_pfz365_dir_grand_duong.ipynb) | 0,36609 |
| Step 20 | Rút cửa sổ chuẩn hóa nhánh đệ quy xuống 180 ngày và chia dự báo trực tiếp theo hai khối ngày. | [Notebook](notebooks/step20_recent_pf_log180_dir2b_grand_duong.ipynb) | 0,36598 |
| Step 21 | Thử dự báo log-sales trực tiếp trên thang mục tiêu gốc và mô hình hurdle hai tầng theo nhóm hàng. | [Notebook](notebooks/step21_recent_pf_rawlog_hurdle_grand_duong.ipynb) | 0,36599 |
| Step 22 | Điều chỉnh tín hiệu kỳ nghỉ Puente ở lượng giao dịch dự báo và các độ trễ doanh số. | [Notebook](notebooks/step22_puente_clean_txhat_pf_log_grand_duong.ipynb) | 0,36598 |
| Step 23 | Thêm đặc trưng cửa hàng tương đồng trong cùng nhóm hàng, nhánh đệ quy 120 ngày và nhánh trực tiếp chia ba khối. | [Notebook](notebooks/step23_pf_rec120_peer_dir4b_grand_duong.ipynb) | 0,36594 |
| Step 24–30B | Cửa sổ nhiều năm, Huber, WaveNet và hurdle | [Notebook](notebooks/step24_pf_z_multiyear_promo_peer_grand_duong.ipynb) | 0,36559 |
| Step 31–38 | Làm sạch ETL, boosted hybrid và đối chứng tổ hợp | [Notebook](notebooks/step31_etl_clean_boosted_hybrid_direct_v7_grand_duong.ipynb) | 0,36507 |
| Step 39 | Học sâu và dự báo trực tiếp toàn cục, ghép hai nhánh | [Notebook](notebooks/step39_dl_v2_gz_dir_v2_dual_grand_duong.ipynb) | 0,36506 |
| Step 40 | Đối chứng Poisson/Tweedie và tổ hợp ba nhánh | [Notebook](notebooks/step40_grand_finale_tri_branch_hz3_duong.ipynb) | 0,36507 |

Để chạy các notebook mô hình, cài thêm `requirements-models.txt`. Các notebook xuất tổ hợp đọc CSV dự báo thành phần từ những bước trước trong `results/`. Xem input ở phần nạp dữ liệu của từng notebook và đối chiếu với [lộ trình nộp](docs/submission-roadmap.md). Checkout mới có thể chạy kiểm tra dữ liệu và baseline khi có dữ liệu Kaggle. Các notebook mô hình cần thêm đầu vào của từng thí nghiệm.

## Cài đặt và chạy

Dùng Python 3.12. Tải dữ liệu Kaggle và giải nén `train.csv`, `test.csv` vào `data/raw/`. Từ thư mục gốc của repo, chạy trên PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\baseline.py
```

Nếu CSV đã nằm ở một thư mục khác, truyền đường dẫn trực tiếp:

```powershell
.\.venv\Scripts\python.exe scripts\baseline.py --data "C:\duong-dan\train.csv"
```

Để chạy notebook trong VS Code, chọn kernel của `.venv`. Dữ liệu gốc và file sinh ra khi chạy được giữ ngoài Git.

## Theo dõi cải tiến

Mỗi thay đổi được ghi vào [nhật ký thử nghiệm](docs/experiments.md), gồm giả thuyết, cấu hình, điểm theo từng kỳ và quyết định tiếp theo. Sau mỗi lần thử, ghi kết quả theo kỳ, kiểm tra ca sai số và cập nhật mốc tốt nhất khi có điểm mới.
