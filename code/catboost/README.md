# CatBoost Dynamic MRI: Mô hình Tiên lượng Tiến triển MCI sang Sa sút trí tuệ

Thư mục độc lập chứa toàn bộ quy trình, dữ liệu, mô hình và báo cáo khoa học của **CatBoost SurvivalAft cho Dynamic Landmark MRI**.

---

## 📁 Cấu Trúc Thư Mục Độc Lập

```text
catboost_dynamic_mri/
├── 📜 config.py                    # Cấu hình độc lập (Schemas, Paths, Time Grid, Hyperparameters)
├── 📜 labels.py                    # Kiểm định & mã hóa nhãn sống còn CatBoost SurvivalAft ([L, R] / [L, -1.0])
├── 📜 survival.py                  # Dự báo vị trí a(x), hàm sống còn giải tích S(t|x) & trung vị sống còn
├── 📜 evaluation.py                # Tính AE-IBS, IPCW-IBS, C-index, AUC@3y, Brier hàng năm, Paired Bootstrap
├── 📜 train_catboost_dynamic_mri.py # Master Pipeline: Truly Nested CV (5 Folds), DEV Refit, Independent VAL
├── 📜 build_notebook.py            # Trình tạo Jupyter Notebook phân tích
├── 📓 CatBoost_Dynamic_MRI.ipynb   # Notebook phân tích trực quan hóa đường sống còn, trọng số và hiệu năng
├── 📜 COMPARISON_PROTOCOL.md       # Giao thức đánh giá chuẩn mực khoa học
├── 📜 FINAL_DYNAMIC_MRI_REPORT.md  # Báo cáo nghiệm thu thực nghiệm toàn diện
├── 📜 requirements.txt             # Danh sách gói phụ thuộc (catboost, numpy, pandas, scipy, scikit-learn)
│
├── 📂 data/                        # Dữ liệu nội bộ (52 tệp CSV)
│   └── nested_folds_dynamic_mri_selected/
│       ├── holdouts/
│       │   ├── dynamic_mri_val.csv   # Tập kiểm chứng độc lập (107 dòng / 96 bệnh nhân)
│       │   └── dynamic_mri_test.csv  # Tập TEST NIÊM PHONG TUYỆT ĐỐI (108 dòng / 96 bệnh nhân)
│       ├── outer_fold_1/ .. outer_fold_5/
│
├── 📂 audit/                       # Schemas và Manifest kiểm định
│   ├── clean_clinical_core_manifest.json  # 11 biến lâm sàng cốt lõi sạch (Zero Leakage)
│   ├── mri_selected_dataset_schema.json   # Schema 38 cột chuẩn hóa và panel MRI từng fold
│   └── mri_1se_summary.json               # Tóm tắt tuyển chọn 1-SE MRI
│
├── 📂 tests/                       # Bộ kiểm thử đơn vị tự động (Invariants & Math)
│   ├── test_labels.py
│   ├── test_survival.py
│   └── test_evaluation.py
│
└── 📂 artifacts/                   # Kết quả thực nghiệm đã huấn luyện
    ├── 📂 models/                  # Trọng số mô hình (.cbm và .json) cho Final Model và 5 Folds
    ├── 📂 reports/                 # Báo cáo JSON chi tiết và bảng tổng hợp CSV
    └── 📂 predictions/             # Dự báo nguy cơ 1y/3y/5y, log-location trên VAL Holdout
```

---

## 🔬 Thông Số Mô Hình & Dữ Liệu

1. **Thuật toán & Phân phối:**
   - CatBoost Regressor với mục tiêu `SurvivalAft:dist=Normal;scale=0.8`.
   - Cặp nhãn đầu vào: Raw Days (không lấy log), `[left_days, right_days]` cho biến cố và `[left_days, -1.0]` cho kiểm duyệt.
2. **Dữ liệu nghiên cứu:**
   - **DEV Cohort:** 509 lượt khám trên 447 bệnh nhân duy nhất (5 Outer Folds x 4 Inner Folds).
   - **VAL Cohort:** 107 lượt khám trên 96 bệnh nhân duy nhất (độc lập 100% ở cấp độ `NACCID`).
   - **TEST Cohort:** 108 lượt khám trên 96 bệnh nhân duy nhất (khóa kín, niêm phong).
3. **Mô hình đối đầu:**
   - **Model 1 (Clinical Core):** 11 biến lâm sàng cốt lõi sạch (`CDRSUM`, `COG_ZSCORE`, `ANIMALS`, `NACCNE4S`, `TRAILB`, `RACE_White`, `NACCAGE`, `NACCBMI`, `NACCHISP`, `EDUC`, `years_since_MCI`).
   - **Model 2 (Clinical + MRI):** 11 biến lâm sàng + 5 biến Consensus MRI (`RMIDTEMP`, `LTRTEM`, `RPARSOP`, `LENT`, `RPARTRI`).

---

## 📊 Kết Quả Hiệu Năng Trên Tập Độc Lập VAL

- **AE-IBS (1–5 năm):** Giảm từ **0.14745** (Model 1) xuống **0.14333** (Model 2) ($\Delta = -0.00412$, giảm sai số dự báo).
- **Harrell's C-index:** Tăng từ **0.8041** lên **0.8175** ($\Delta = +0.0134$).
- **Time-Dependent ROC-AUC @ 3 năm:** Tăng từ **0.8312** lên **0.8440** ($+0.0128$).
- **Brier Score @ 3 năm:** Giảm từ **0.1673** xuống **0.1606**.
- **Đóng góp của MRI:** Các dấu ấn não MRI chiếm **42.29%** tổng trọng số dự báo của mô hình (`LTRTEM`: 12.90%, `RMIDTEMP`: 11.19%, `RPARSOP`: 8.85%, `LENT`: 5.46%, `RPARTRI`: 3.89%).

---

## 🚀 Hướng Dẫn Sử Dụng

### 1. Chạy toàn bộ Pipeline Huấn Luyện & Kiểm Định:
```bash
python catboost_dynamic_mri/train_catboost_dynamic_mri.py
```

### 2. Chạy bộ Unit Tests kiểm tra tính toàn vẹn:
```bash
python -c "from catboost_dynamic_mri.tests import test_labels, test_survival, test_evaluation; test_labels.test_valid_labels(); test_survival.test_survival_monotonicity_and_bounds(); test_evaluation.test_ae_ibs_calculation(); print('ALL TESTS PASS')"
```

### 3. Tương tác qua Jupyter Notebook:
Mở tệp `CatBoost_Dynamic_MRI.ipynb` để trực quan hóa đường cong sống còn cá thể hóa và phân phối bootstrap.
