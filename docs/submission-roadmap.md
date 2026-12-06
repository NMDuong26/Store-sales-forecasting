# Lộ trình nộp Kaggle và cập nhật repo đến Step 23

Repo cá nhân bắt đầu bằng khám phá dữ liệu và baseline theo tuần. Lịch sử thực nghiệm bên dưới mô tả những gì thay đổi từ dự báo tham chiếu đến Step 23. Dùng nó để bổ sung mã và notebook theo mốc triển khai, mỗi mốc ghi rõ phần nào đã có thể chạy lại.

## Mốc cần nhớ

- **Baseline repo cá nhân** đạt **0,55322 RMSLE nội bộ** qua ba kỳ, chưa có điểm Kaggle trong lộ trình này.
- **Step 0** là mốc Kaggle ban đầu của chuỗi thí nghiệm, đạt **0,37473**.
- **Step 18** đạt **0,36599**, cải thiện **0,00016** so với Step 17.
- **Step 19** đạt **0,36609**. Mốc tốt nhất sau các lần tiếp theo là **Step 23, 0,36594**. Step 23 là bản mới nhất với **0,36594**.

## Bản nộp theo thứ tự

File trong bảng nằm ở thư mục `results/` của workspace có kết quả thí nghiệm, hiện là `C:\Users\Admin\MachineLearning-Store-sales\results`. Các prefix như `36615` và `36599` là một phần tên file. Dùng cột **RMSLE Kaggle** để ghi điểm thực tế. Điểm các bước đến Step 18 được đối chiếu với bảng mốc trong notebook Step 19. Điểm Step 19 do người thực hiện xác nhận. Điểm Step 20–22 được ghi trong các notebook kế tiếp. Điểm Step 23 do người thực hiện xác nhận.

`Δ` là điểm so với lần nộp liền trước, số âm là cải thiện. Cột cuối giữ điểm tốt nhất đã đạt tính đến từng lần nộp.

| Step | Thay đổi | File CSV nộp Kaggle | RMSLE Kaggle | Δ | Tốt nhất đến lúc đó |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | Mốc Kaggle ban đầu dùng tổ hợp tham chiếu Meta v2. | `submission_37601_meta_v2.csv` | 0,37473 | — | **0,37473** |
| 1 | Làm sạch tín hiệu khuyến mãi ngày đầu, đánh dấu gián đoạn cửa hàng và thêm dự báo chuyên cho ngày 1. | `submission_37473_step1_clean_aug16.csv` | 0,36954 | −0,00519 | **0,36954** |
| 2 | Dự báo đệ quy theo nhóm hàng bằng boosting và bổ sung lượng giao dịch dự báo. | `submission_36954_step2_rec_pf_v2.csv` | 0,36848 | −0,00106 | **0,36848** |
| 3 | Thêm dự báo trực tiếp toàn cục theo nhiều ngày để bổ sung cho hướng đệ quy. | `submission_36848_step3_direct_v5.csv` | 0,36831 | −0,00017 | **0,36831** |
| 4 | Thêm mạng đa thang dự báo đồng thời 16 ngày và ghép với các nhánh cây. | `submission_36831_step4_seq_grand.csv` | 0,36821 | −0,00010 | **0,36821** |
| 5 | Thử Tweedie trên doanh số gốc và cửa sổ lịch sử dài. | `submission_36821_step5_anchor_free_tweedie.csv` | 0,36825 | +0,00004 | 0,36821 |
| 6a | Thử cân bằng trọng số các nhóm dự báo theo chặng. | `submission_36821_step6_group_balanced_5paradigm.csv` | 0,36851 | +0,00026 | 0,36821 |
| 6b | Gộp các biến thể Step 5 vào một cột và dùng lại tầng ghép toàn cục. Giữ dự báo học sâu Step 6. | `submission_36821_step6_global_1col_s5_fix.csv` | 0,36816 | −0,00035 | **0,36816** |
| 7 | Chuẩn hóa Z-score cho từng chuỗi và huấn luyện boosting theo nhóm hàng. | `submission_36816_step7_pf_znorm_grand.csv` | 0,36757 | −0,00059 | **0,36757** |
| 8 | Thêm loss Huber và tín hiệu giao dịch dự báo cùng ngày. | `submission_36757_step8_pf_huber_txhat_grand.csv` | 0,36703 | −0,00054 | **0,36703** |
| 9 | Thêm tín hiệu phân cấp theo vùng và cụm cửa hàng, cùng dự báo hurdle. | `submission_36703_step9_hier_pf_hurdle_grand.csv` | 0,36688 | −0,00015 | **0,36688** |
| 10 | Kết hợp chuẩn hóa từng chuỗi và đặc trưng phân cấp. Thử thêm ExtraTrees. | `submission_36688_step10_hier_pfz_extratrees_grand.csv` | 0,36680 | −0,00008 | **0,36680** |
| 11 | Điều chỉnh giai đoạn trước mở bán, căn lịch năm nhuận và bổ sung dự báo học sâu. | `submission_36680_step11_prelaunch_nhits_clean_anchor_grand.csv` | 0,36659 | −0,00021 | **0,36659** |
| 12 | Thử mô hình toàn cục trên doanh số chuẩn hóa, theo cả hướng trực tiếp và đệ quy. | `submission_36659_step12_global_z_direct_horizon_grand.csv` | 0,36630 | −0,00029 | **0,36630** |
| 13 | Thử thêm nhánh hurdle toàn cục và cải tiến nhánh đệ quy theo nhóm hàng. | `submission_36630_step13_super_paradigm_hurdle_regime_grand.csv` | 0,36636 | +0,00006 | 0,36630 |
| 14 | Ghép hai nhánh trực tiếp và đệ quy theo nhóm hàng trên log(1 + sales). | `submission_36630_step14_pf_log_rec_direct_horizon_grand.csv` | 0,36619 | −0,00017 | **0,36619** |
| 15 | Thử chuyên biệt hóa mô hình theo từng cửa hàng. | `submission_36619_step15_per_store_3axis_horizon_grand.csv` | 0,36646 | +0,00027 | 0,36619 |
| 16 | Chia mô hình trực tiếp toàn cục thành hai khối ngày để học khác biệt giữa dự báo gần và xa. | `submission_36619_step16_global_dir2b_v6_horizon_grand.csv` | 0,36620 | −0,00026 | 0,36619 |
| 17 | Thêm PF-Z365 và Ridge/Huber-Ridge rồi ghép 12 cột theo ba chặng. | `submission_36619_step17_recent_pfz365_nontree_linear_grand.csv` | 0,36615 | −0,00005 | **0,36615** |
| 18 | Dùng mức log-sales gần một năm cho hai nhánh theo nhóm hàng, trực tiếp và đệ quy. Ghép 11 cột theo ba chặng. | `submission_36615_step18_recent_pf_log365_clean_grand.csv` | 0,36599 | −0,00016 | **0,36599** |
| 19 | Thêm dự báo trực tiếp toàn cục và theo nhóm hàng. Giữ các nhánh học sâu cũ, loại DL365 khỏi bản ghép cuối. | `submission_36599_step19_recent_global_pfz365_dir_grand.csv` | 0,36609 | +0,00010 | 0,36599 |
| 20 | Rút cửa sổ chuẩn hóa nhánh đệ quy xuống 180 ngày và chia dự báo trực tiếp theo hai khối ngày. | `submission_36599_step20_recent_pf_log180_dir2b_grand.csv` | 0,36598 | −0,00011 | **0,36598** |
| 21 | Thử dự báo log-sales trực tiếp trên thang mục tiêu gốc và mô hình hurdle hai tầng theo nhóm hàng. | `submission_36598_step21_recent_pf_rawlog_hurdle_grand.csv` | 0,36599 | +0,00001 | 0,36598 |
| 22 | Điều chỉnh tín hiệu kỳ nghỉ Puente ở lượng giao dịch dự báo và các độ trễ doanh số. | `submission_36598_step22_puente_clean_txhat_pf_log_grand.csv` | 0,36598 | −0,00001 | 0,36598 |
| 23 | Thêm đặc trưng cửa hàng tương đồng trong cùng nhóm hàng, nhánh đệ quy 120 ngày và nhánh trực tiếp chia ba khối. | `submission_36598_step23_pf_rec120_peer_dir4b_grand.csv` | 0,36594 | −0,00004 | **0,36594** |

Đã kiểm tra cả 25 CSV. Mỗi file có đúng hai cột `id,sales`, 28.512 ID duy nhất theo đúng thứ tự `test.csv` và doanh số hữu hạn, không âm. Bản Step 18 và Step 19 có tên dễ nhầm, nên dùng tên đầy đủ trong bảng. Các bản đã có điểm có thể được ghi làm mốc lịch sử mà không cần nộp lại.

## Thứ tự đẩy mã lên GitHub

Đẩy theo nhóm thay đổi để mỗi commit giải thích được một bước tiến. `results/` chứa CSV dùng để nộp Kaggle và được loại khỏi Git bởi `.gitignore`. Trong GitHub, ghi tên CSV trong nhật ký cùng mã nguồn, notebook, kỳ kiểm định và kết quả. Khi thêm notebook vào repo, đưa theo các module nó import và ghi rõ nó cần những dự báo lưu sẵn nào. Nếu còn thiếu đầu vào, mô tả phần quy trình hiện đã tái lập.

| Đợt GitHub | Phạm vi | File mã hoặc notebook ưu tiên | README cần bổ sung |
| --- | --- | --- | --- |
| 0. Nền tảng | Khám phá dữ liệu và baseline nội bộ | `notebooks/01_data_audit.ipynb`, `scripts/baseline.py` | Giữ bài toán 16 ngày, ba kỳ kiểm định và mốc nội bộ 0,55322. Đã có trên `main`. |
| 1. Tiền xử lý và mô hình cây | Step 0–3 | `src/step1_clean_data.py`, `src/step2_recursive_pf.py`, `src/step3_direct_v5.py` và các notebook Step 1–3. | Giải thích cutoff, cleaning, dự báo đệ quy và trực tiếp. Có thể ghi mốc Kaggle đầu 0,37473 và Step 3 đạt 0,36831. |
| 2. Học sâu và thử nghiệm tầng ghép | Step 4–6 | `src/step4_seq_dl.py`, `src/step4_reconcile.py`, `src/step5_anchor_free_fullhist.py`, notebook Step 4, 5 và hai bản Step 6. | Thêm sơ đồ dự báo đồng thời 16 ngày. Ghi Step 6b đạt 0,36816 và nêu bài học từ 6a trong nhật ký. |
| 3. Chuẩn hóa và đặc trưng phân cấp | Step 7–11 | Các module `src/step7_*.py` đến `src/step11_*.py`, notebook tương ứng. | Thêm vai trò của Z-score, Huber, giao dịch dự báo và xử lý trước mở bán. Cập nhật mốc Step 11 là 0,36659. |
| 4. So sánh cách huấn luyện và dự báo | Step 12–16 | Các module `src/step12_*.py` đến `src/step16_*.py`, notebook tương ứng. | Thêm bảng so sánh theo nhóm hàng, theo cửa hàng và toàn cục. Chọn Step 14 là mốc tốt nhất của đợt, 0,36619. |
| 5. Tổ hợp PF-Z365 | Step 17 | `src/step17_recent_pfz365.py`, `src/step17_nontree_linear_suite.py`, notebook Step 17. | Mô tả 12 đầu vào và ba chặng ghép. Ghi 0,36615 Kaggle và 0,37926 kiểm định nội bộ, kèm ca SHAP hoặc phân tích sai số khi có mã và hình. |
| 6. Tổ hợp PF-Log365 | Step 18 | `src/step18_recent_pf_log_rec.py`, `src/step18_recent_pf_log_direct.py`, notebook Step 18. | Đưa **0,36599** lên mục kết quả tốt nhất. Giải thích nhánh trực tiếp và đệ quy trên log-sales cùng tầng ghép 11 cột. |
| 7. Dự báo trực tiếp trên lịch sử gần | Step 19 | `src/step19_recent_global_log_direct.py`, `src/step19_recent_pf_z365_direct.py`, notebook Step 19. Mã `src/step19_recent_nhits365_dl.py` có thể ghi trong phần thí nghiệm nhánh DL365. | Ghi **0,36609** là bản thử mới nhất và giữ **0,36599** của Step 18 là điểm tốt nhất. Giải thích phần trực tiếp thêm vào và kết quả so sánh. |
| 8. short-history per-family log-sales models | Step 20 | `src/step20_recent_pf_log180_rec.py`, `src/step20_recent_pf_log_dir2b.py`, [notebook](../notebooks/step20_recent_pf_log180_dir2b_grand_duong.ipynb) | Ghi điểm 0,36598 và thay đổi so với bản liền trước. |
| 9. raw log-sales and hurdle experiments | Step 21 | `src/step21_recent_pf_hurdle_rec.py`, `src/step21_recent_pf_rawlog_rec.py`, [notebook](../notebooks/step21_recent_pf_rawlog_hurdle_grand_duong.ipynb) | Ghi điểm 0,36599 và thay đổi so với bản liền trước. |
| 10. holiday-aware transaction and sales features | Step 22 | `src/step22_clean_txhat_v2.py`, `src/step22_puente_clean_pf_log_dir2b.py`, `src/step22_puente_clean_pf_log_rec.py`, [notebook](../notebooks/step22_puente_clean_txhat_pf_log_grand_duong.ipynb) | Ghi điểm 0,36598 và thay đổi so với bản liền trước. |
| 11. peer features and best Kaggle submission | Step 23 | `src/step23_pf_multi16_direct.py`, `src/step23_pf_peer_dir4b.py`, `src/step23_pf_recent120_peer_rec.py`, [notebook](../notebooks/step23_pf_rec120_peer_dir4b_grand_duong.ipynb) | Ghi điểm 0,36594 và thay đổi so với bản liền trước. |

Với mỗi đợt, ghi cả kết quả kiểm định và Kaggle nếu có. Có thể dùng mẫu [nhật ký thử nghiệm](experiments.md#mẫu-ghi-thử-nghiệm-tiếp-theo). README giữ các mốc chính để người đọc nắm được tiến trình, bảng trên giữ từng lần nộp.

## Nhãn để phân biệt các bản nộp cuối

Ví dụ tên mô tả khi lưu kết quả hoặc khi cần tạo một lượt nộp mới:

- `Step 17 | PF-Z365 + Ridge/Huber | 12 cột, 3 chặng`
- `Step 18 | PF-Log365 trực tiếp và đệ quy | 11 cột, 3 chặng`
- `Step 19 | Global Direct + Per-Family Direct | 12 cột, 3 chặng`

Dùng Step 23 (0,36594) làm tham chiếu cho lần thử tiếp theo. Một lần thử có thay đổi cấu hình, cutoff hoặc tập ID cần ghi rõ trước khi so sánh.
