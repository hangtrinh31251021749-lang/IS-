# GIAO THỨC ĐÁNH GIÁ MÔ HÌNH DYNAMIC LANDMARK MRI (CATBOOST SURVIVALAFT)

**Phiên bản:** `v1.0-dynamic-mri-catboost`  
**Mục tiêu:** Đánh giá giá trị gia tăng lâm sàng của dấu ấn não MRI trên nền bộ biến lâm sàng cốt lõi sạch bằng thuật toán CatBoost SurvivalAft.

---

## 1. NGUYÊN TẮC THIẾT KẾ THÍ NGHIỆM

1. **Phân cấp mô hình đối đầu công bằng:**
   - **Model 1 (Clinical Core):** $K_{\text{clinical}} = 11$ biến lâm sàng sạch (tuyển chọn độc lập trên DEV ngoài cohort MRI để triệt tiêu nguy cơ rò rỉ dữ liệu).
   - **Model 2 (Clinical + MRI):** $K_{\text{clinical}} = 11$ biến + panel MRI não (chuẩn hóa tỷ lệ ICV, tuyển chọn bằng Truly Nested PFI qua 5 outer folds).
2. **Khóa chặt phân phối tham số AFT:**
   - Phân phối mục tiêu: `Normal`.
   - Tham số tỷ lệ: $\sigma = 0.8$.
   - Đồng bộ 100% với baseline của dự án (`baseline.ipynb` và `dynamic.ipynb`).
3. **Mã hóa nhãn thời gian ngắt quãng (Interval-Censored):**
   - Không áp dụng phép biến đổi logarit trước khi truyền vào thư viện.
   - Event: `[left_days, right_days]` (ngày thực tế).
   - Right-censored: `[left_days, -1.0]`.
4. **Quy trình kiểm định 2 cấp độ:**
   - **Cấp độ 1:** Truly Nested 5 Outer Folds x 4 Inner Folds CV trên tập DEV.
   - **Cấp độ 2:** Independent Validation Holdout trên $107$ ca ($96$ bệnh nhân) sau khi refit trên $100\%$ DEV ($509$ ca / $447$ bệnh nhân).
5. **Niêm phong tập TEST:**
   - Tập `dynamic_mri_test.csv` ($108$ ca / $96$ bệnh nhân) được khóa tuyệt đối.
