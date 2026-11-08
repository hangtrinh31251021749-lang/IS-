# Pipeline Preprocessing, Clean Clinical Core Reselection & Truly Nested Feature Selection Dynamic MRI

Thư mục chuyên biệt chứa toàn bộ quy trình tiền xử lý, tái tuyển chọn bộ biến lâm sàng cốt lõi sạch (Clean Clinical Core Reselection trên DEV_clean loại trừ 100% bệnh nhân MRI), phân chia nếp gấp lồng nhau (5 Outer Folds x 4 Inner Folds), phân hoạch tập Holdout độc lập (70% DEV / 15% VAL / 15% TEST), tuyển chọn đặc trưng não MRI lồng nhau thực sự (Truly Nested Per-Fold Feature Selection) có điều kiện hóa trên bộ lâm sàng cốt lõi sạch, kiểm định cấu trúc y sinh toàn diện và niêm phong tập kiểm thử độc lập (Locked Test Vault).

---

## 📁 Cấu trúc Thư mục Chuẩn Hóa

```
preprocessing mri dynamic/
│
├── 📜 01_prepare_cohort.py                     # Tiền xử lý y sinh, chuẩn hóa ICV thể tích, bảo toàn 100% biến lâm sàng & loại bỏ lỗi suy race/mean-shift
├── 📜 00_reselect_clean_clinical_core.py       # Tái tuyển chọn bộ lâm sàng cốt lõi sạch trên DEV_clean (loại sạch 639 BN MRI), luật 1-SE mô hình thực trên AE-IBS
├── 📜 02_split_nested_folds.py                 # Phân hoạch 70% DEV / 15% VAL / 15% TEST & chia 5 Outer x 4 Inner Folds (Zero Leakage)
├── 📜 03_nested_survival_feature_selection.py  # Tuyển chọn PFI & 1-SE cho 133 đặc trưng MRI ứng viên; xuất dataset theo schema động
├── 📜 04_verify_pipeline.py                    # Kiểm định động bắt buộc theo Schema, Zero Leakage, bao phủ đơn K-Fold, bất biến AFT/lâm sàng & đối chiếu toàn bộ cột
├── 📜 05_train_dynamic_mri_hpo.py              # Huấn luyện mô hình đối đầu công bằng (Model 1: Clinical only vs Model 2: Clinical + MRI) trên cùng 639 ca MRI
├── 📜 06_cascaded_two_stage_dynamic_mri.py     # Chuỗi dự báo hai tầng nối tiếp (Tầng 1: Sàng lọc AFT 3y -> Tầng 2: Phân loại căn nguyên AD vs Non-AD)
├── 📜 run_pipeline.py                          # Master Orchestrator mặc định chạy tuần tự Modules 01 -> 00 -> 02 -> 03 -> 04
├── 📘 README.md                                # Hướng dẫn chi tiết cách chạy và cấu trúc dữ liệu
│
├── 📂 data/                                    # Dữ liệu phục vụ huấn luyện và kiểm định mô hình
│   ├── dynamic_mri_cohort_clean.csv            # 724 lượt khám sạch của 639 bệnh nhân x 192 đặc trưng
│   │
│   ├── nested_folds_dynamic_mri_selected/      # BỘ DỮ LIỆU FUSION CHÍNH THỨC (Schema động: 8 ID/Targets + K_clinical Clinical Core + |Union MRI| cột; thực tế: 8 + 11 + 19 = 38 cột)
│   │   ├── holdouts/
│   │   │   ├── dynamic_mri_val.csv             # 1 tập Val độc lập (107 dòng x số cột theo schema)
│   │   │   └── dynamic_mri_test.csv            # 1 tập Test độc lập - NIÊM PHONG (108 dòng x số cột theo schema)
│   │   ├── outer_fold_1/ .. outer_fold_5/      # 5 Outer x 10 files = 50 files CSV
│   │
│   └── nested_folds_dynamic_mri/               # Bộ 192 cột thô (Cache nguồn cho feature selection)
│       ├── holdouts/
│       │   ├── dynamic_mri_val.csv             # 107 dòng x 192 cột
│       │   └── dynamic_mri_test.csv            # 108 dòng x 192 cột
│       └── outer_fold_1/ .. outer_fold_5/
│
└── 📂 audit/                                   # Chứng chỉ và tài liệu nghiệm thu
    ├── clean_clinical_core_manifest.json       # Manifest bộ lâm sàng cốt lõi sạch (Zero Leakage verified, K_final=10 + years_since_MCI = 11 biến)
    ├── mri_pipeline_certificate.json           # Biên bản kiểm định SHA-256 (104/104 files PASS, cờ động)
    ├── mri_feature_selection_manifest.json     # Bảng kê khai SHA-256 của 40 files inner fold đầu vào (5 Outer x 4 Inner x 2 train/val)
    ├── mri_selected_dataset_schema.json        # Schema bắt buộc (số cột theo schema manifest) phục vụ xác thực động
    ├── mri_1se_summary.json                    # Báo cáo chi tiết 1-SE, chữ ký cache và 4 điểm k_ibs_folds của mỗi K
    ├── mri_pfi_consensus.csv                   # Bảng xếp hạng PFI (delta_IBS) đồng thuận toàn DEV
    ├── mri_pfi_fold_ranks.csv                  # Điểm PFI chi tiết của từng outer fold
    ├── mri_folds_audit.csv                     # Báo cáo tỷ lệ Overlap = 0 và bảo toàn dòng
    └── mri_tracking_metadata.csv               # 10 cột metadata kỹ thuật đã bóc tách
```

---

## 🔬 Cấu Trúc Cột Của Tập Dữ Liệu Tuyển Chọn Chính Thức

Số lượng cột của tập dữ liệu chốt [nested_folds_dynamic_mri_selected](file:///c:/Users/HP/Downloads/IS%20project/preprocessing%20mri%20dynamic/data/nested_folds_dynamic_mri_selected) được xác định động theo công thức tổng quát:
$$N_{\text{cột}} = 8 \text{ (ID & Targets)} + K_{\text{clinical}} \text{ (Clean Clinical Core thực tế)} + |\text{Union MRI}|$$
Với kết quả tuyển chọn hiện tại ($K_{\text{clinical}} = 11$, $|\text{Union MRI}| = 19$), tập dữ liệu gồm $8 + 11 + 19 = 38$ cột chuẩn hóa:

1. **8 Cột định danh & đích sống còn AFT**:
   `NACCID`, `LANDMARK_DATE`, `MRI_DATE`, `event`, `left_days`, `right_days`, `left_time`, `right_time`.
2. **11 Biến lâm sàng cốt lõi sạch từ quy trình 1-SE mô hình thực độc lập (Clean Clinical Core)**:
   `CDRSUM`, `COG_ZSCORE`, `ANIMALS`, `NACCNE4S`, `TRAILB`, `RACE_White`, `NACCAGE`, `NACCBMI`, `NACCHISP`, `EDUC`, `years_since_MCI`.
   - Top 10 biến đầu tiên được tuyển chọn khách quan trên 7.883 bệnh nhân DEV ngoài cohort MRI (loại bỏ 100% 639 ca MRI để triệt tiêu hoàn toàn nguy cơ rò rỉ dữ liệu / Data Leakage, sử dụng thống nhất đơn vị ngày `left_days`/`right_days` và `AE-IBS`).
   - Biến thứ 11 (`years_since_MCI`) được đưa vào theo thiết kế mốc thời gian động (Dynamic Landmark Protocol) để định vị thời gian mang bệnh tính tới từng lần chụp MRI.
3. **Các đặc trưng não MRI (Hợp tất cả các panel riêng 5 Outer Folds và Consensus)**:
   - Được tuyển chọn khách quan thông qua Truly Nested PFI (30 hoán vị) và luật 1-SE Rule trong từng Outer Fold trên nền bộ biến lâm sàng cốt lõi sạch.
   - **Đơn vị dữ liệu:** Thể tích não FreeSurfer (cc) được chuẩn hóa theo tỷ lệ $ROI / NACCICV \times 1000$ (đơn vị ‰ ICV); Độ dày vỏ não FreeSurfer giữ nguyên đơn vị mm.
   - **Lưu ý giải phẫu thần kinh & đa cộng tuyến:** Tập 133 ROIs bao gồm các vùng đối xứng hai bán cầu và tổng thể tích (ví dụ `HIPPOVOL = LHIPPO + RHIPPO`) cũng như cặp thể tích/độ dày vỏ não cùng vùng; do PFI phân tán tín hiệu qua các biến tương quan, panel được chọn đóng vai trò đại diện tiên lượng (prognostic surrogates) và được kiểm định độ ổn định (Jaccard & tần suất chọn) trong `audit/mri_comparative_benchmark.json`.
   - Chi tiết danh sách cột chính thức và phân bố panel từng fold được lưu tự động tại schema manifest: `audit/mri_selected_dataset_schema.json`.

---

## 📊 Đánh Giá Đa Chỉ Số & Suy Luận Thống Kê (Module 05)

Mô-đun `05_train_dynamic_mri_hpo.py` thực thi kiểm định Provenance tự động trước khi huấn luyện và báo cáo bộ chỉ số toàn diện trên cả 5 Outer Folds CV và tập **Validation Holdout độc lập (`holdouts/dynamic_mri_val.csv`, 96 BN / 107 ca)**:
- **Primary Descriptive Metric on Observable Status Subgroup:** `AE-IBS` (Ambiguous-Exclusion IBS) trên lưới `[1y, 5y]` và Brier Score tại từng mốc `1y` ($76.66\%$ ca xác định trạng thái), `3y` ($50.41\%$), `5y` ($44.75\%$), ưu tiên quy ước `right_days <= t` cho biến cố chính xác $[t, t]$.
- **Full-Cohort Interval- & Right-Censoring Adjusted Metric (`IPCW-IBS`, Graf et al. 1999 & Tsouprou 2015):** Kết hợp trọng số nghịch đảo xác suất kiểm duyệt Kaplan-Meier $\hat{G}(t)$ (học độc lập 100% trên tập Train) với ước lượng kỳ vọng có điều kiện $\hat{w}_i(t) = \frac{\hat{S}_i(t) - \hat{S}_i(R_i)}{\hat{S}_i(L_i) - \hat{S}_i(R_i)}$ cho các ca kiểm duyệt khoảng $(L_i < t < R_i)$. Cận sống còn $S(L_i)$ và $S(R_i)$ được tính toán giải tích trực tiếp qua hàm phân phối tích lũy (CDF) cho **3 phân phối AFT chuẩn của XGBoost (`normal`, `logistic`, `extreme`)**, đồng thời hỗ trợ tường minh phân phối benchmark `exponential` ($S(t) = e^{-t / \mu}$ tương đương Extreme Value với $\text{scale}=1.0$) và cơ chế fallback nội suy/ngoại suy khi không truyền `pred_T`, với cận giải tích chặt chẽ $S(0) = 1.0$ và $S(\infty) = 0.0$ (mọi tên phân phối không được hỗ trợ đều ném `ValueError` thay vì âm thầm dùng normal). Phép đo này cung cấp ước lượng toàn cohort dưới giả định phân phối AFT, song hành cùng chỉ số phi tham số khách quan `AE-IBS` trên phân nhóm quan sát được trạng thái.
- **Discrimination & Calibration:** Harrell's `C-index` (chỉ ghép cặp có thứ tự chắc chắn $R_i < L_j$), `Time-dependent ROC-AUC @ 3y` và độ lệch hiệu chuẩn tại 3 năm (được đánh giá như các chỉ số mô tả trên phân nhóm xác định được trạng thái tại mốc 3 năm: $R_i \le 3\text{y}$ cho cases, $L_i \ge 3\text{y}$ cho controls).
- **Multi-Landmark Sensitivity:** `Subject-Weighted AE-IBS` (mỗi bệnh nhân có tổng trọng số bằng 1) và `First-Landmark AE-IBS` (chỉ tính mốc khám đầu tiên của mỗi bệnh nhân).
- **Confirmatory Non-Parametric Inference:** Kiểm định **Paired Patient-Clustered Bootstrap ($B = 1000$ lần lấy mẫu lại cấp `NACCID`)** trên tập `Validation Holdout` độc lập, giữ nguyên tập **Test Holdout Vault (`dynamic_mri_test.csv`, 96 BN / 108 ca)** khóa kín 100%.

### 🔍 Truy vết Nguồn gốc Tiền xử lý Upstream (Upstream Provenance Notes)
1. **Khôi phục Điểm Nhận Thức Gốc và Chuẩn Hóa Fold Độc Lập trong Module 00 (`COG_ZSCORE`):** Điểm nhận thức gốc `COMMON_COGNITIVE_SCORE` được khôi phục trực tiếp từ `baseline_cog_lookup.csv` cho 7.883 bệnh nhân DEV sạch. Tham số chuẩn hóa $(\mu_{\text{inner\_train}}, \sigma_{\text{inner\_train}})$ được fit thuần túy trên từng tập `inner_train` (`ddof=0`) và áp dụng sang `inner_val` cho cả vòng PFI và vòng đánh giá mô hình 1-SE (Zero Data Leakage, triệt tiêu hoàn toàn việc dùng scaler fold cũ).
2. **Nguồn gốc `NACCICV` và 8 biến thể tích dưới vỏ trong `dynamic_mri_full_feature.csv`:** Tệp đầu vào được xuất từ `step6_residual_harmonization.py` (mã nguồn lưu sẵn trong workspace tại `dynamic mri-20261025T170551Z-1-001/step6_residual_harmonization.py`, hợp nhất `BATCH=0` Legacy IDeA Lab và `BATCH=1` FreeSurfer 7.4.1). Trong bước upstream cấp độ thiết bị đó, `NACCICV` của `BATCH=1` được dịch chuyển theo hằng số $\gamma_{\text{ICV}} = 216.11\text{ cc}$ để triệt tiêu độ lệch trung bình giữa hai giao thức chụp, và 8 biến thể tích dưới vỏ chung (`HIPPOVOL`, `LHIPPO`, `RHIPPO`, `LATVENT`, `THIRVENT`, `GRAYVOL`, `WHITEVOL`, `CSFVOL`) đã được hiệu chỉnh hồi quy hai nhân tố ($ROI \sim \text{ICV}_{\text{centered}} + \text{BATCH}$). Trong khi đó, **124 biến vỏ não Desikan-Killiany (62 thể tích + 62 độ dày)** và `WMHVOL` được giữ nguyên 100% từ FreeSurfer; các thể tích vỏ não được chuẩn hóa theo tỷ lệ $ROI / NACCICV \times 1000$ trong Module 01 (và toàn bộ 5 biến Consensus MRI được chọn gồm `lh_entorhinal_volume`, `rh_entorhinal_volume`, `lh_inferiortemporal_volume`, `lh_middletemporal_volume`, `lh_fusiform_volume` đều thuộc nhóm 124 biến vỏ não Desikan-Killiany này).
   - *Phạm vi phương pháp luận & Thảo luận rò rỉ tiền xử lý (Preprocessing Leakage Discussion):* Quá trình điều chỉnh thiết bị này là phi giám sát (unsupervised, không sử dụng nhãn sống còn hay kết quả nhận thức). Tuy nhiên, theo các tiêu chuẩn khắt khe về tiền xử lý ảnh thần kinh (như thảo luận trên *Scientific Data* 2023), việc ước lượng độ lệch lô $\gamma_{\text{ICV}}$ trên gộp $N=709$ trước khi chia Holdout có thể đưa thông tin phân bố thể tích đầu của các ca Holdout vào tham số điều chỉnh trung bình. Điểm giới hạn tiền xử lý ngược dòng này được ghi nhận minh bạch như một đặc tính của dữ liệu đầu vào chuẩn hóa đa trung tâm, và được phân biệt rõ với sự cách ly Zero Leakage tuyệt đối ở tầng feature selection và huấn luyện mô hình của pipeline `preprocessing mri dynamic`.
3. **An toàn Quản lý Tệp & Xuất Artifacts Nguyên Tử (Atomic Artifact Management):** Module 05 loại bỏ hoàn toàn thao tác xóa sớm tệp trọng số trước khi huấn luyện (bảo vệ tuyệt đối artifacts đã được chứng thực nếu lần chạy mới bị gián đoạn). Toàn bộ trọng số mô hình (`dev_refit_*.json`) được kiểm soát chặt chẽ bằng chữ ký mật mã `booster_sha256` trong `stage1_inference_manifest.json`, và Module 06 kích hoạt cơ chế Fail-Closed đối chiếu mã băm bắt buộc trước khi nạp mô hình.

---

## 🚀 Cách Chạy Pipeline

1. **Chạy toàn bộ Preprocessing, Clinical Reselection, Feature Selection & Verification (Modules 01 -> 04):**
   ```bash
   python "preprocessing mri dynamic/run_pipeline.py"
   ```

2. **Nếu muốn ép buộc tính lại Feature Selection MRI từ đầu (bỏ qua cache):**
   ```bash
   python "preprocessing mri dynamic/run_pipeline.py" --recompute
   ```

3. **Huấn luyện mô hình đối đầu công bằng (Head-to-head Model 1 vs Model 2) bằng ParameterSampler (30 cấu hình ngẫu nhiên đồng bộ dynamic.ipynb):**
   ```bash
   python "preprocessing mri dynamic/05_train_dynamic_mri_hpo.py"
   ```

4. **Đánh giá chuỗi dự báo hai tầng nối tiếp (Tầng 1 Sàng lọc Nguy cơ cao -> Tầng 2 Phân loại Căn nguyên AD vs Non-AD):**
   ```bash
   # Chạy đánh giá trên tập Validation Holdout (mặc định ngưỡng Tầng 1 là 0.50)
   python "preprocessing mri dynamic/06_cascaded_two_stage_dynamic_mri.py" --split val --threshold 0.50

   # Hoặc kiểm tra cấu trúc kỹ thuật (dry-run khi chưa huấn luyện mô hình Tầng 1)
   python "preprocessing mri dynamic/06_cascaded_two_stage_dynamic_mri.py" --dry-run
   ```
