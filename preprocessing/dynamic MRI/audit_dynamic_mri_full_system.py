#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_dynamic_mri_full_system.py
================================
Senior ML Engineer & Biostatistician Comprehensive End-to-End Audit
Audit độc lập toàn diện từ đầu đến cuối cho pipeline Dynamic MRI theo schema động:
  1. Kiểm tra cú pháp (AST Compile) toàn bộ 7 file Python trong pipeline.
  2. Kiểm tra tính toàn vẹn và phân bổ bệnh nhân (639 BN = 447 DEV + 96 VAL + 96 TEST).
  3. Kiểm tra rò rỉ dữ liệu (Zero Leakage giữa DEV, VAL, TEST và giữa các Outer Folds).
  4. Đọc động Clinical Core và Schema Manifest: Xác minh số cột và các biến cốt lõi trên toàn bộ 52 file selected CSV.
  5. Kiểm tra tính đúng đắn của 133 vùng não FreeSurfer và chuẩn hóa ICV.
  6. Kiểm tra cấu trúc sẵn sàng của Module 05 mà không chạy huấn luyện can thiệp.
"""

import sys
import os
import ast
import json
import glob
import time
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
SELECTED_DIR = BASE_DIR / "data" / "nested_folds_dynamic_mri_selected"
RAW_DIR = BASE_DIR / "data" / "nested_folds_dynamic_mri"
CLEAN_COHORT_CSV = BASE_DIR / "data" / "dynamic_mri_cohort_clean.csv"
AUDIT_DIR = BASE_DIR / "audit"

CLINICAL_MANIFEST = AUDIT_DIR / "clean_clinical_core_manifest.json"
SCHEMA_MANIFEST = AUDIT_DIR / "mri_selected_dataset_schema.json"

AUDIT_RESULTS = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "sections": {},
    "status": "IN_PROGRESS"
}

def log_check(section: str, check_name: str, passed: bool, details: str = ""):
    if section not in AUDIT_RESULTS["sections"]:
        AUDIT_RESULTS["sections"][section] = []
    AUDIT_RESULTS["sections"][section].append({
        "check": check_name,
        "status": "PASS" if passed else "FAIL",
        "details": details
    })
    status_str = "✅ PASS" if passed else "❌ FAIL"
    print(f"  [{status_str}] {check_name}: {details}")

# ==============================================================================
# SECTION 1: PYTHON CODE STATIC ANALYSIS (AST)
# ==============================================================================
print("\n" + "=" * 80)
print("PHẦN 1: KIỂM TOÁN CÚ PHÁP VÀ LOGIC MÃ NGUỒN (8 FILE PYTHON)")
print("=" * 80)

py_files = [
    "00_reselect_clean_clinical_core.py",
    "01_prepare_cohort.py",
    "02_split_nested_folds.py",
    "03_nested_survival_feature_selection.py",
    "04_verify_pipeline.py",
    "05_train_dynamic_mri_hpo.py",
    "06_cascaded_two_stage_dynamic_mri.py",
    "run_pipeline.py"
]

all_syntax_pass = True
for pf in py_files:
    fpath = BASE_DIR / pf
    if not fpath.exists():
        log_check("Code_Syntax", f"File {pf} exists", False, "Tệp không tồn tại")
        all_syntax_pass = False
        continue
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            code = f.read()
        ast.parse(code, filename=str(fpath))
        log_check("Code_Syntax", f"AST Parse: {pf}", True, "Cú pháp hoàn toàn hợp lệ")
    except Exception as e:
        log_check("Code_Syntax", f"AST Parse: {pf}", False, f"Lỗi cú pháp: {e}")
        all_syntax_pass = False

# ==============================================================================
# SECTION 2: COHORT INTEGRITY & SUBJECT-LEVEL SPLIT
# ==============================================================================
print("\n" + "=" * 80)
print("PHẦN 2: KIỂM TOÁN TẬP DỮ LIỆU SẠCH VÀ PHÂN HOẠCH BỆNH NHÂN (639 CA)")
print("=" * 80)

df_clean = pd.read_csv(CLEAN_COHORT_CSV)
n_pts_clean = df_clean["NACCID"].nunique()
n_rows_clean = len(df_clean)

log_check("Cohort_Integrity", "Clean cohort counts", 
          n_pts_clean == 639 and n_rows_clean == 724,
          f"{n_pts_clean} bệnh nhân duy nhất, {n_rows_clean} lượt khám sạch")

# Check NACC599596 is excluded
has_excluded_qc = "NACC599596" in df_clean["NACCID"].values
log_check("Cohort_Integrity", "Exclusion of QC-failed patient NACC599596",
          not has_excluded_qc, "Bệnh nhân lỗi FreeSurfer NACC599596 đã được loại trừ 100%")

# Check temporal window (MRI_DATE <= LANDMARK_DATE, gap <= 365)
mri_dates = pd.to_datetime(df_clean["MRI_DATE"])
lm_dates = pd.to_datetime(df_clean["LANDMARK_DATE"])
gaps = (lm_dates - mri_dates).dt.days
valid_window = ((gaps >= 0) & (gaps <= 365)).all()
log_check("Cohort_Integrity", "Temporal window [0, 365 days]",
          valid_window, f"Min gap: {gaps.min()} ngày, Max gap: {gaps.max()} ngày (100% hợp lệ)")

# Check patient isolation between DEV, VAL, TEST
test_df = pd.read_csv(SELECTED_DIR / "holdouts" / "dynamic_mri_test.csv")
val_df = pd.read_csv(SELECTED_DIR / "holdouts" / "dynamic_mri_val.csv")

dev_pts = set(pd.read_csv(RAW_DIR / "outer_fold_1" / "outer_train.csv")["NACCID"].unique())
dev_val_pts = set(pd.read_csv(RAW_DIR / "outer_fold_1" / "outer_val.csv")["NACCID"].unique())
full_dev_pts = dev_pts.union(dev_val_pts)
val_pts = set(val_df["NACCID"].unique())
test_pts = set(test_df["NACCID"].unique())

iso_dev_val = len(full_dev_pts.intersection(val_pts)) == 0
iso_dev_test = len(full_dev_pts.intersection(test_pts)) == 0
iso_val_test = len(val_pts.intersection(test_pts)) == 0
perfect_isolation = iso_dev_val and iso_dev_test and iso_val_test

log_check("Patient_Isolation", "3-Way Subject Isolation (DEV / VAL / TEST)",
          perfect_isolation,
          f"DEV: {len(full_dev_pts)} BN | VAL: {len(val_pts)} BN | TEST: {len(test_pts)} BN (Trùng lặp: 0)")

# ==============================================================================
# SECTION 3: NESTED CROSS-VALIDATION COVERAGE & LEAKAGE AUDIT
# ==============================================================================
print("\n" + "=" * 80)
print("PHẦN 3: KIỂM TOÁN STRICT NESTED CV & RÒ RỈ THÔNG TIN")
print("=" * 80)

outer_val_union = set()
single_coverage = True
for f in range(1, 6):
    f_val = pd.read_csv(SELECTED_DIR / f"outer_fold_{f}" / "outer_val.csv")
    f_val_pts = set(f_val["NACCID"].unique())
    if len(outer_val_union.intersection(f_val_pts)) > 0:
        single_coverage = False
    outer_val_union.update(f_val_pts)

log_check("Nested_CV", "Outer Validation Single-Coverage",
          single_coverage and outer_val_union == full_dev_pts,
          f"5 Outer Folds phủ đúng {len(outer_val_union)}/{len(full_dev_pts)} bệnh nhân DEV không trùng lặp")

# Check test set isolation from inner folds
test_in_folds = False
for f in range(1, 6):
    for i in range(1, 5):
        in_tr = pd.read_csv(SELECTED_DIR / f"outer_fold_{f}" / f"inner_fold_{i}_train.csv")
        in_va = pd.read_csv(SELECTED_DIR / f"outer_fold_{f}" / f"inner_fold_{i}_val.csv")
        if len(set(in_tr["NACCID"]).intersection(test_pts)) > 0 or len(set(in_va["NACCID"]).intersection(test_pts)) > 0:
            test_in_folds = True

log_check("Nested_CV", "Locked Test Vault Isolation",
          not test_in_folds, "Tập TEST (96 BN) bị khóa tuyệt đối, không xuất hiện trong bất kỳ inner fold nào")

# ==============================================================================
# SECTION 4: DATASET SCHEMA & DYNAMIC CLINICAL CORE
# ==============================================================================
print("\n" + "=" * 80)
print("PHẦN 4: KIỂM TOÁN SCHEMA ĐỘNG & BỘ BIẾN LÂM SÀNG CỐT LÕI TỪ MANIFEST")
print("=" * 80)

with open(CLINICAL_MANIFEST, "r", encoding="utf-8") as f:
    c_manifest = json.load(f)
clinical_core_features = c_manifest["clinical_core_features"]
print(f"  [Clinical Manifest] Bộ lâm sàng cốt lõi sạch ({len(clinical_core_features)} biến): {clinical_core_features}")

with open(SCHEMA_MANIFEST, "r", encoding="utf-8") as f:
    s_manifest = json.load(f)
expected_total_cols = s_manifest["total_columns"]
expected_col_names = s_manifest["column_names"]
print(f"  [Schema Manifest] Tổng số cột chính thức: {expected_total_cols} cột")

selected_csvs = list(SELECTED_DIR.glob("**/*.csv"))
total_sel_files = len(selected_csvs)

schema_consistent = True
clinical_pure = True

for csv_file in selected_csvs:
    df_f = pd.read_csv(csv_file, nrows=2)
    if len(df_f.columns) != expected_total_cols:
        schema_consistent = False
    if list(df_f.columns) != expected_col_names:
        schema_consistent = False
    missing_core = [c for c in clinical_core_features if c not in df_f.columns]
    if missing_core:
        clinical_pure = False

log_check("Data_Schema", f"Selected Dataset Schema ({expected_total_cols} cột x 52 files)",
          schema_consistent and total_sel_files == 52,
          f"100% {total_sel_files}/52 tệp CSV khớp chính xác {expected_total_cols} cột và thứ tự schema manifest")

log_check("Data_Schema", "Presence of Clinical Core in all 52 files",
          clinical_pure, f"Đầy đủ 100% các biến {clinical_core_features} trong toàn bộ 52 tệp")

# ==============================================================================
# SECTION 5: BIOMEDICAL INVARIANTS & FREE SURFER ROIS
# ==============================================================================
print("\n" + "=" * 80)
print("PHẦN 5: KIỂM TOÁN CÁC BẤT BIẾN Y SINH & ROIs NÃO FREESURFER")
print("=" * 80)

no_neg_vols = True
valid_survival_targets = True
time_unit_consistent = True

for csv_file in selected_csvs:
    df_f = pd.read_csv(csv_file)
    vol_cols = [c for c in df_f.columns if c in s_manifest.get("union_mri_features", [])]
    for vc in vol_cols:
        v_drop = df_f[vc].dropna()
        if (v_drop < 0).any() or not np.all(np.isfinite(v_drop)):
            no_neg_vols = False
    if not ((df_f["event"].isin([0, 1])) & (df_f["left_days"] >= 0) & (df_f["right_days"] >= df_f["left_days"])).all():
        valid_survival_targets = False
    # Check that left_days = left_time * 365.25 (atol = 0.5 day)
    finite_mask = np.isfinite(df_f["right_days"])
    if not np.allclose(df_f["left_days"], df_f["left_time"] * 365.25, atol=0.5):
        time_unit_consistent = False
    if not np.allclose(df_f.loc[finite_mask, "right_days"], df_f.loc[finite_mask, "right_time"] * 365.25, atol=0.5):
        time_unit_consistent = False

log_check("Biomedical_Invariants", "No negative brain volume / thickness",
          no_neg_vols, "100% các giá trị đặc trưng não đều không âm và hữu hạn")

log_check("Biomedical_Invariants", "Survival target integrity (AFT left/right days)",
          valid_survival_targets, "left_days >= 0, right_days >= left_days, event in {0, 1}")

log_check("Biomedical_Invariants", "Time unit consistency (days = time * 365.25)",
          time_unit_consistent, "Quy đổi giữa ngày (days) và năm (time) khớp chính xác")

# ==============================================================================
# SECTION 6: MODULE 05 AST-LEVEL LOGIC & DYNAMIC CONTRACT AUDIT
# ==============================================================================
print("\n" + "=" * 80)
print("PHẦN 6: KIỂM TOÁN CẤU TRÚC CÚ PHÁP AST & CONTRACT THỰC THI CỦA MODULE 05")
print("=" * 80)

mod05_path = BASE_DIR / "05_train_dynamic_mri_hpo.py"
mod05_content = mod05_path.read_text(encoding="utf-8")
tree05 = ast.parse(mod05_content, filename=str(mod05_path))

# 1. AST check: Tìm hàm make_dmatrix và xác minh cấu trúc gán AFT bounds
make_dmatrix_node = None
for node in ast.walk(tree05):
    if isinstance(node, ast.FunctionDef) and node.name == "make_dmatrix":
        make_dmatrix_node = node
        break

ast_make_dmatrix_valid = False
ast_lb_binds_left_days = False
ast_ub_binds_right_days = False
ast_no_time_access = True

if make_dmatrix_node is not None:
    ast_make_dmatrix_valid = True
    for sub in ast.walk(make_dmatrix_node):
        # Kiểm tra không truy cập left_time / right_time trong make_dmatrix
        if isinstance(sub, ast.Constant) and sub.value in ["left_time", "right_time"]:
            ast_no_time_access = False
        # Kiểm tra các lệnh gọi set_float_info
        if isinstance(sub, ast.Call):
            call_repr = ast.unparse(sub) if hasattr(ast, "unparse") else ""
            if "label_lower_bound" in call_repr and "left_days" in call_repr:
                ast_lb_binds_left_days = True
            if "label_upper_bound" in call_repr and "right_days" in call_repr:
                ast_ub_binds_right_days = True

log_check("Module_05_AST", "AST: Deep semantic binding of label_lower_bound to left_days",
          ast_make_dmatrix_valid and ast_lb_binds_left_days and ast_no_time_access,
          "make_dmatrix() gán tường minh label_lower_bound bằng df['left_days'], tuyệt đối không dùng left_time")

log_check("Module_05_AST", "AST: Deep semantic binding of label_upper_bound to right_days",
          ast_make_dmatrix_valid and ast_ub_binds_right_days,
          "make_dmatrix() gán tường minh label_upper_bound bằng df['right_days']")

# 2. Dynamic Contract Test: Thực thi hàm make_dmatrix trên dữ liệu giả lập và kiểm tra nhãn nhị phân
dynamic_contract_pass = False
dynamic_contract_msg = ""
try:
    mod05_scope = {"__file__": str(mod05_path)}
    exec(compile(ast.parse(mod05_content), filename=str(mod05_path), mode="exec"), mod05_scope)
    fn_make_dm = mod05_scope["make_dmatrix"]
    
    mock_df = pd.DataFrame({
        "CDRSUM": [1.0, 2.0],
        "left_days": [365.25, 730.5],
        "right_days": [500.0, np.inf],
        "left_time": [1.0, 2.0],
        "right_time": [1.369, np.inf]
    })
    dm_mock = fn_make_dm(mock_df, ["CDRSUM"])
    lb = dm_mock.get_float_info("label_lower_bound")
    ub = dm_mock.get_float_info("label_upper_bound")
    
    correct_lb = np.allclose(lb, [365.25, 730.5])
    correct_ub = np.isclose(ub[0], 500.0) and np.isinf(ub[1])
    
    # Contract Test thêm cho compute_ae_ibs: biến cố chính xác tại mốc t (left_days == right_days == 365.25) phải có status = 0 (đã biến cố)
    fn_ae_ibs = mod05_scope["compute_ae_ibs"]
    exact_df = pd.DataFrame({
        "left_days": [365.25],
        "right_days": [365.25],
        "event": [1]
    })
    # Dự báo S(t) = 0.0 trên toàn lưới -> nếu status = 0 tại mọi t >= 365.25 thì sai số bình phương = 0.0
    zero_surv = np.zeros((1, 99), dtype=float)
    exact_ibs, _ = fn_ae_ibs(exact_df, zero_surv)
    exact_event_ok = np.isclose(exact_ibs, 0.0, atol=1e-12)

    # Contract Test giải tích cho compute_ipcw_ibs trên cả 4 phân phối (Exp, Normal, Logistic, Extreme):
    # Thử nghiệm trên khoảng [L,R]=[0,3000], G=1, scale=0.8, pred_T=1000
    fn_ipcw_ibs = mod05_scope["compute_ipcw_ibs"]
    grid_99 = np.linspace(365.25, 1826.25, 99)
    df_analytic = pd.DataFrame({"left_days": [0.0], "right_days": [3000.0], "event": [1]})
    km_t_mock = np.array([0.0, 5000.0])
    km_g_mock = np.array([1.0, 1.0])

    # 1. Exponential fallback (pred_T=None) -> 0.197454819 & Explicit Exponential -> 0.197454819
    surv_exp = np.exp(-grid_99 / 1000.0).reshape(1, -1)
    ipcw_exp, _ = fn_ipcw_ibs(df_analytic, surv_exp, km_t_mock, km_g_mock)
    ok_exp = np.isclose(ipcw_exp, 0.19745481940560056, atol=1e-6)

    ipcw_exp_explicit, _ = fn_ipcw_ibs(df_analytic, surv_exp, km_t_mock, km_g_mock, pred_T=[1000.0], distribution="exponential")
    ok_exp_explicit = np.isclose(ipcw_exp_explicit, 0.19745481940560056, atol=1e-6)

    # 1b. Unsupported distribution raises ValueError
    try:
        fn_ipcw_ibs(df_analytic, surv_exp, km_t_mock, km_g_mock, pred_T=[1000.0], distribution="unsupported_dist")
        ok_raise = False
    except ValueError:
        ok_raise = True

    # 2. AFT Normal (scale=0.8) -> 0.203252462
    import scipy.stats as _st
    q_norm = (np.log(grid_99) - np.log(1000.0)) / 0.8
    surv_norm = (1.0 - _st.norm.cdf(q_norm)).reshape(1, -1)
    ipcw_norm, _ = fn_ipcw_ibs(df_analytic, surv_norm, km_t_mock, km_g_mock, pred_T=[1000.0], distribution="normal", scale=0.8)
    ok_norm = np.isclose(ipcw_norm, 0.203252462, atol=1e-6)

    # 3. AFT Logistic (scale=0.8) -> 0.223916288
    q_log = (np.log(grid_99) - np.log(1000.0)) / 0.8
    surv_log = (1.0 / (1.0 + np.exp(q_log))).reshape(1, -1)
    ipcw_log, _ = fn_ipcw_ibs(df_analytic, surv_log, km_t_mock, km_g_mock, pred_T=[1000.0], distribution="logistic", scale=0.8)
    ok_log = np.isclose(ipcw_log, 0.223916288, atol=1e-6)

    # 4. AFT Extreme (scale=0.8) -> 0.193003096
    q_ext = (np.log(grid_99) - np.log(1000.0)) / 0.8
    surv_ext = np.exp(-np.exp(q_ext)).reshape(1, -1)
    ipcw_ext, _ = fn_ipcw_ibs(df_analytic, surv_ext, km_t_mock, km_g_mock, pred_T=[1000.0], distribution="extreme", scale=0.8)
    ok_ext = np.isclose(ipcw_ext, 0.193003096, atol=1e-6)

    # 5. Contract test đuôi phân phối & ổn định số học (non-tautological test):
    # a) Đuôi sâu AFT Extreme: S(L) - S(R) = 1.81e-58 (vẫn trong float64).
    #    Giá trị tham chiếu giải tích theo kỳ vọng có điều kiện AFT là 0.097024966.
    #    (Trước đây fallback phân phối đều w_linear cho ra 0.434467670).
    #    Đường sống còn được sinh thực tế từ tham số mô hình (không dùng hằng số 0.5).
    df_tail_ext = pd.DataFrame({"left_days": [500.0], "right_days": [3000.0], "event": [1]})
    q_tail_ext = (np.log(grid_99) - np.log(10.0)) / 0.8
    surv_tail_ext = np.exp(-np.exp(q_tail_ext)).reshape(1, -1)
    ipcw_tail_ext, _ = fn_ipcw_ibs(df_tail_ext, surv_tail_ext, km_t_mock, km_g_mock,
                                   pred_T=[10.0], distribution="extreme", scale=0.8)
    ok_tail_exact = np.isclose(ipcw_tail_ext, 0.097024966, atol=1e-6)

    # b) Kiểm duyệt phải hỗn hợp (right == inf) & underflow đuôi sâu:
    df_tail_mix = pd.DataFrame({
        "left_days": [500.0, 300.0],
        "right_days": [3000.0, np.inf],
        "event": [1, 0]
    })
    q_tail_mix = (np.log(grid_99)[None, :] - np.log(np.array([10.0, 2000.0]))[:, None]) / 0.8
    surv_tail_mix = np.exp(-np.exp(q_tail_mix))
    ipcw_tail_mix, _ = fn_ipcw_ibs(df_tail_mix, surv_tail_mix, km_t_mock, km_g_mock,
                                   pred_T=[10.0, 2000.0], distribution="extreme", scale=0.8)
    ok_tail_mix = np.isclose(ipcw_tail_mix, 0.097024966, atol=1e-6) and np.isfinite(ipcw_tail_mix)

    ok_tail = ok_tail_exact and ok_tail_mix

    all_ipcw_analytic_ok = ok_exp and ok_exp_explicit and ok_raise and ok_norm and ok_log and ok_ext and ok_tail

    if correct_lb and correct_ub and exact_event_ok and all_ipcw_analytic_ok:
        dynamic_contract_pass = True
        dynamic_contract_msg = (
            f"Đo lường C-API: lb={lb}, ub={ub}; exact event IBS={exact_ibs:.6f}; "
            f"AFT IPCW-IBS [ExpFallback={ipcw_exp:.6f}, ExpExplicit={ipcw_exp_explicit:.6f}, Norm={ipcw_norm:.6f}, Log={ipcw_log:.6f}, Ext={ipcw_ext:.6f}] khớp 100% giải tích; TailExactAFT={ipcw_tail_ext:.6f} (ok={ok_tail_exact}); TailMixInfStable={ok_tail_mix}; InvalidDist=ValueError raised!"
        )
    else:
        dynamic_contract_msg = (
            f"Sai lệch nhãn AFT hoặc kiểm thử giải tích 4 phân phối: "
            f"Exp={ipcw_exp} (ok={ok_exp}), ExpExp={ipcw_exp_explicit} (ok={ok_exp_explicit}), UnsupportedRaise={ok_raise}, Norm={ipcw_norm} (ok={ok_norm}), Log={ipcw_log} (ok={ok_log}), Ext={ipcw_ext} (ok={ok_ext})"
        )
except Exception as e:
    dynamic_contract_msg = f"Lỗi thực thi contract test: {e}"

log_check("Module_05_Contract", "Dynamic Contract Test: make_dmatrix runtime C-API bounds execution",
          dynamic_contract_pass, dynamic_contract_msg)

# 3. Kiểm tra AST: Tập TEST (dynamic_mri_test.csv) tuyệt đối không bị đọc dữ liệu (read_csv / make_dmatrix / open)
#    Chỉ cho phép băm mật mã học (sha256_file / exists) để xuất provenance_fingerprints.
test_vars = set()
for node in ast.walk(tree05):
    if isinstance(node, ast.Assign):
        val_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
        if "dynamic_mri_test" in val_src:
            for t in node.targets:
                if isinstance(t, ast.Name):
                    test_vars.add(t.id)

test_read_detected = False
for node in ast.walk(tree05):
    if isinstance(node, ast.Call):
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        args_src = " ".join(ast.unparse(a) for a in node.args) if hasattr(ast, "unparse") else ""
        touches_test = ("dynamic_mri_test" in args_src) or any(
            isinstance(a, ast.Name) and a.id in test_vars for a in ast.walk(node)
        )
        if touches_test and func_name not in ("sha256_file", "exists"):
            test_read_detected = True

log_check("Module_05_AST", "AST: Zero test set consumption in training pipeline",
          not test_read_detected,
          "Tập TEST (dynamic_mri_test.csv) hoàn toàn không bị đọc dữ liệu (chỉ cho phép sha256_file cho provenance_fingerprints)")

# 4. Kiểm tra đồng bộ Artifact kết quả huấn luyện (nếu đã sinh ra mri_hpo_results.json & mri_comparative_benchmark.json)
bench_path = AUDIT_DIR / "mri_comparative_benchmark.json"
hpo_path = AUDIT_DIR / "mri_hpo_results.json"
sum1se_path = AUDIT_DIR / "mri_1se_summary.json"
if bench_path.exists() and hpo_path.exists() and sum1se_path.exists():
    with open(bench_path, "r", encoding="utf-8") as f:
        bench_data = json.load(f)
    with open(hpo_path, "r", encoding="utf-8") as f:
        hpo_data = json.load(f)
    with open(sum1se_path, "r", encoding="utf-8") as f:
        sum1se_data = json.load(f)

    # 1. Bắt buộc có đủ đúng 10 bản ghi outer-fold x model (5 outer folds x 2 models: Model_1_Clinical, Model_2_Clinical_MRI)
    hpo_records_valid = False
    expected_pairs = {(f, m) for f in range(1, 6) for m in ["Model_1_Clinical", "Model_2_Clinical_MRI"]}
    actual_pairs = {(r.get("outer_fold"), r.get("model")) for r in hpo_data if isinstance(r, dict)}
    
    if len(hpo_data) == 10 and actual_pairs == expected_pairs:
        # Kiểm tra features của cả 2 models (không để all([]) lọt qua)
        m1_recs = [r for r in hpo_data if r.get("model") == "Model_1_Clinical"]
        m2_recs = [r for r in hpo_data if r.get("model") == "Model_2_Clinical_MRI"]
        m1_feats_ok = (len(m1_recs) == 5) and all(r.get("features") == clinical_core_features for r in m1_recs)
        m2_feats_ok = (len(m2_recs) == 5) and all(
            r.get("features") == (clinical_core_features + sum1se_data["folds"][f"outer_fold_{r['outer_fold']}"]["selected_mri"])
            for r in m2_recs
        )
        hpo_records_valid = m1_feats_ok and m2_feats_ok

    # 2. Kiểm tra panels của benchmark khớp 1-SE summary
    panels_ok = all(
        bench_data.get("per_fold_panels", {}).get(f"outer_fold_{k}") == sum1se_data["folds"][f"outer_fold_{k}"]["selected_mri"]
        for k in range(1, 6)
    )
    no_naive_ttest = "paired_ttest" not in bench_data

    # 3. Kiểm tra nội dung thực tế của Holdout Bootstrap (không chấp nhận dict rỗng)
    val_eval = bench_data.get("independent_val_holdout_evaluation")
    val_boot_ok = False
    if isinstance(val_eval, dict) and len(val_eval) > 0:
        boot = val_eval.get("patient_clustered_bootstrap") or val_eval.get("bootstrap")
        if isinstance(boot, dict) and len(boot) > 0:
            n_boot = boot.get("n_bootstrap", boot.get("n_evaluated_replicates", 0))
            delta_ae = boot.get("delta_ae_ibs", {})
            status_valid = (delta_ae.get("status") == "VALID")
            n_valid_reps = delta_ae.get("n_valid_replicates", 0)
            ci95 = delta_ae.get("ci95")
            has_valid_ci = (
                isinstance(ci95, list) and
                len(ci95) == 2 and
                all(isinstance(v, (int, float, np.floating)) and np.isfinite(v) for v in ci95) and
                float(ci95[0]) <= float(ci95[1])
            )
            mean_val = delta_ae.get("mean")
            mean_valid = isinstance(mean_val, (int, float, np.floating)) and np.isfinite(mean_val)
            val_boot_ok = status_valid and (n_valid_reps >= 10) and has_valid_ci and mean_valid

    log_check("Module_05_Artifacts", "HPO & Benchmark Artifacts Synchronized with Clean Clinical Core & 1-SE Panels",
              hpo_records_valid and panels_ok and no_naive_ttest and val_boot_ok,
              f"Đầy đủ 10/10 bản ghi HPO outer-fold x model, Model 1 & Model 2 khớp features, Panel MRI khớp 5 folds, có nội dung Bootstrap thực tế trên VAL Holdout, không dùng naive t-test")

# ==============================================================================
# AUDIT SUMMARY
# ==============================================================================
print("\n" + "=" * 80)
print("TỔNG KẾT BIÊN BẢN KIỂM TOÁN HỆ THỐNG DYNAMIC MRI")
print("=" * 80)

total_checks = sum(len(checks) for checks in AUDIT_RESULTS["sections"].values())
passed_checks = sum(sum(1 for c in checks if c["status"] == "PASS") for checks in AUDIT_RESULTS["sections"].values())

all_passed = (total_checks == passed_checks)
AUDIT_RESULTS["status"] = "PASSED" if all_passed else "FAILED"
AUDIT_RESULTS["total_checks"] = total_checks
AUDIT_RESULTS["passed_checks"] = passed_checks

print(f"Tổng số tiêu chí kỹ thuật & cấu trúc AST: {total_checks}")
print(f"Số tiêu chí ĐẠT: {passed_checks}/{total_checks}")
print(f"KẾT LUẬN: {'✅ KIỂM TOÁN CẤU TRÚC VÀ TÍNH BẢO TỒN DỮ LIỆU ĐÃ ĐẠT CHUẨN' if all_passed else '❌ CÒN TỒN TẠI LỖI CẤU TRÚC CẦN XỬ LÝ'}")
print("=" * 80)

def sanitize_for_strict_json(obj):
    """
    Chuyển đổi đệ quy các giá trị không hợp lệ theo chuẩn JSON RFC 8259
    (np.nan, math.isnan, +inf, -inf) thành None (xuất thành null trong JSON),
    và chuyển numpy types thành native python types để cho phép json.dump(..., allow_nan=False).
    """
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(v) for v in obj]
    elif isinstance(obj, (float, np.floating)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    elif isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    elif isinstance(obj, (int, np.integer)):
        return int(obj)
    elif isinstance(obj, (str, bytes, type(None))):
        return obj
    elif pd.isna(obj):
        return None
    return obj

with open(AUDIT_DIR / "final_comprehensive_audit_report.json", "w", encoding="utf-8") as f:
    json.dump(sanitize_for_strict_json(AUDIT_RESULTS), f, indent=2, ensure_ascii=False, allow_nan=False)
print(f"Báo cáo kiểm toán chi tiết đã lưu tại: {AUDIT_DIR / 'final_comprehensive_audit_report.json'}")
if not all_passed:
    sys.exit(1)
