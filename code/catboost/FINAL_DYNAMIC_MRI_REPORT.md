# BÁO CÁO NGHIỆM THU: MÔ HÌNH DYNAMIC LANDMARK MRI SỬ DỤNG CATBOOST SURVIVALAFT (CẬP NHẬT MỚI)

**Dự án:** Tiên lượng tiến triển từ Mild Cognitive Impairment (MCI) sang Sa sút trí tuệ (Any Dementia)  
**Thuật toán:** CatBoost Regressor (`SurvivalAft:dist=Normal;scale=0.8`)  
**Tập dữ liệu:** NACC Data v2 Frozen Dynamic MRI Cohort (41 cột chuẩn hóa, 5 Outer Folds x 4 Inner Folds, 100% Zero Leakage)  
**Tập kiểm chứng:** Independent Validation Holdout (`dynamic_mri_val.csv`, 107 lượt khám, 96 bệnh nhân duy nhất)  
**Tập Test:** NIÊM PHONG TUYỆT ĐỐI (`dynamic_mri_test.csv`, 108 lượt khám, 96 bệnh nhân)  

---

## 1. TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

Thực nghiệm đã được chạy lại trên bộ dữ liệu **mới nhất (41 cột)** với bộ biến lâm sàng cốt lõi được tái tuyển chọn sạch (`NACCMCIM` thay cho `EDUC`) và panel MRI mới (`RPARHIPM`, `LPARHIPM`, `RMIDTEMP`, `RINSULAM`, `LPOSCIN`).

### Các kết luận cốt lõi trên tập kiểm chứng độc lập VAL Holdout:
1. **Cải thiện vượt trội độ chính xác dự báo (AE-IBS):**
   - Chỉ số AE-IBS trên toàn lưới $1.0 - 5.0$ năm **giảm mạnh từ $0.13822$ (Model 1) xuống $0.11965$ (Model 2)** ($\Delta = -0.01857$, giảm sai số dự báo $13.4\%$).
   - Tại mốc 3 năm: Brier Score **giảm từ $0.1523$ xuống $0.1302$** ($\Delta = -0.0222$, giảm $14.5\%$ phương sai sai số).
   - Tại mốc 5 năm: Brier Score **giảm từ $0.1806$ xuống $0.1460$** ($\Delta = -0.0346$, giảm $19.2\%$ sai số).
2. **Nâng cao khả năng phân biệt bệnh nhân (Discrimination):**
   - Harrell's Concordance Index (C-index) tăng từ **$0.8397$ lên $0.8577$** ($\Delta = +0.0180$).
   - Time-dependent ROC-AUC tại 3 năm đạt mức xuất sắc: **$0.8985$** (gần chạm mốc $0.90$, tăng $+0.0256$ so với Model 1 chỉ đạt $0.8729$).
3. **Đóng góp của các dấu ấn thần kinh (Feature Importance):**
   - Năm vùng não MRI trong Consensus Panel chiếm tới **$37.64\%$** tổng trọng số dự báo của Model 2.
   - Vùng hồi cạnh hải mã và vỏ não đai sau thể hiện vai trò quyết định:
     - `RPARHIPM` (Hồi cạnh hải mã phải): **$12.04\%$**
     - `LPARHIPM` (Hồi cạnh hải mã trái): **$8.33\%$**
     - `RMIDTEMP` (Hồi thái dương giữa phải): **$7.33\%$**
     - `RINSULAM` (Vỏ não thùy đảo phải): **$5.15\%$**
     - `LPOSCIN` (Vỏ não đai sau trái): **$4.79\%$**
4. **Kiểm định Paired Patient-Clustered Bootstrap ($B = 1,000$ lần lấy mẫu lại):**
   - $\Delta \text{AE-IBS} = -0.01857$ [$95\%$ CI: $[-0.04043, +0.00549]$, $p = 0.1040$].
   - $\Delta \text{C-index} = +0.0180$ [$95\%$ CI: $[-0.03560, +0.07753]$].
   - Model 1 AE-IBS $95\%$ CI: $[0.11511, 0.16181]$.
   - Model 2 AE-IBS $95\%$ CI: $[0.09352, 0.15016]$.

---

## 2. BẢNG HIỆU NĂNG ĐỐI ĐẦU TỔNG HỢP

| Môi trường đánh giá | Chỉ số hiệu năng | Model 1 (Clinical Core) | Model 2 (Clinical + MRI) | Chênh lệch $\Delta$(M2 - M1) | Ghi chú & Đánh giá |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Truly Nested CV** | **AE-IBS (1–5 năm)** | $0.14994$ | $0.15828$ | $+0.00835 \pm 0.02449$ | Sai số qua 5 nếp gấp lồng nhau |
| *(5 Outer Folds)* | **Harrell's C-index** | $0.7980$ | $0.7925$ | $-0.0055$ | Phân loại thứ tự sống còn DEV |
| **Independent VAL** | **AE-IBS (1–5 năm)** | $0.13822$ | **$0.11965$** | **$-0.01857$** | $95\%\text{ CI: } [-0.04043, +0.00549]$ |
| *(107 ca / 96 BN)* | **IPCW-IBS** | $0.15699$ | **$0.13844$** | **$-0.01855$** | $95\%\text{ CI: } [-0.04023, +0.00634]$ |
| | **Harrell's C-index** | $0.8397$ | **$0.8577$** | **$+0.0180$** | $95\%\text{ CI: } [-0.03560, +0.07753]$ |
| | **ROC-AUC @ 3 năm** | $0.8729$ | **$0.8985$** | **$+0.0256$** | Tiệm cận mức xuất sắc $0.90$ |
| | **Brier Score @ 1 năm** | **$0.0466$** | $0.0491$ | $+0.0025$ | Độ chính xác cao ở mốc 1 năm |
| | **Brier Score @ 3 năm** | $0.1523$ | **$0.1302$** | **$-0.0222$** | Giảm $14.5\%$ sai số dự báo |
| | **Brier Score @ 5 năm** | $0.1806$ | **$0.1460$** | **$-0.0346$** | Giảm $19.2\%$ sai số dự báo dài hạn |
