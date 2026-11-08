#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_verify_pipeline.py
=====================
Mô-đun 4 trong thư mục `preprocessing mri dynamic`:
KIỂM ĐỊNH TOÀN DIỆN CẤU TRÚC VÀ BẢO TỒN ĐẶC TRƯNG Y SINH CHO BỘ DỮ LIỆU DYNAMIC MRI
  1. Kiểm định kích thước và tính nhất quán cột động theo Schema Manifest BẮT BUỘC:
     - Nạp trực tiếp từ `audit/mri_selected_dataset_schema.json` để xác minh số cột và thứ tự tên cột chính xác.
     - Nếu schema bị thiếu hoặc không đọc được, quá trình kiểm định LẬP TỨC THẤT BẠI (không fallback ngầm định).
     - Kiểm tra toàn bộ 52 files trong `nested_folds_dynamic_mri_selected` và 52 files trong `nested_folds_dynamic_mri`.
  2. Xác minh cách ly 3-way cấp bệnh nhân (Zero Patient Leakage) giữa DEV (447 BN), VAL (96 BN), TEST (96 BN).
  3. Xác minh tính bất biến phân hoạch lồng nhau (Exact K-Fold Validation Coverage):
     a) Tập DEV (bệnh nhân và lượt khám) phải hoàn toàn cố định giống hệt nhau qua cả 5 outer folds (tr_k | va_k == DEV).
     b) Năm Outer Validations phải phủ trọn vẹn tập DEV ĐÚNG 1 LẦN DUY NHẤT (Single-Coverage: không lặp, không sót).
     c) Trong từng outer fold k, bốn Inner Validations phải phủ trọn vẹn Outer Train k ĐÚNG 1 LẦN DUY NHẤT.
     d) Hợp DEV + VAL + TEST phân hoạch trọn vẹn 724 ca của cohort sạch (cả cấp lượt khám và cấp bệnh nhân).
  4. Kiểm tra tính duy nhất của khóa phức hợp (NACCID, LANDMARK_DATE) trên toàn bộ 104 files CSV.
  5. Kiểm tra tính bảo toàn số lượng dòng: len(inner_train) + len(inner_val) == len(outer_train).
  6. Kiểm định quy ước sống còn AFT chuẩn mực trên TOÀN BỘ 52 tệp CSV (kể cả toàn bộ 40 inner fold files):
     - left_days >= 0, hữu hạn.
     - event == 0 (censored) -> right_days == +inf, right_time == +inf.
     - event == 1 (event) -> right_days hữu hạn, right_days >= left_days > 0.
     - Tính nhất quán giữa days và time (years = days / 365.25 với dung sai làm tròn 4 chữ số thập phân).
  7. Kiểm định các bất biến y sinh (Clinical Invariants) trên TOÀN BỘ 52 tệp CSV:
     - years_since_MCI >= 0 và không bị dịch chuyển thập phân.
     - Biến nhị phân (DIABETES, NACCHISP, STROKE, CVD,...) strictly in {0, 1, NaN}.
     - num_previous_visits strictly integer >= 0.
  8. Kiểm tra tính đồng nhất từng dòng trên MỌI CỘT XUẤT NGUYÊN BẢN (Row-by-Row Identity Check across ALL columns):
     - So sánh đối chiếu từng dòng (index theo NACCID, LANDMARK_DATE) với `data/dynamic_mri_cohort_clean.csv`.
     - Bao phủ 100% các cột: Clinical Core, Longitudinal History (slopes, prev, from_baseline), Targets, và MRI candidates.
     - Xác nhận khớp chính xác trong dung sai số học định nghĩa (atol=1e-12 cho số thực, exact equality cho chuỗi/phân loại).
  9. Kiểm định cửa sổ thời gian MRI protocol: Bắt buộc MRI_DATE <= LANDMARK_DATE và 0 <= gap_days <= 365 trên toàn bộ các tệp.
  10. Kiểm tra đối chiếu độc lập với dữ liệu gốc (dynamic_mri_full_feature.csv):
      - Xác minh 71 thể tích FreeSurfer khớp chính xác (ROI_raw / NACCICV_raw) * 1000.0 (atol=1e-12, rtol=0.0).
      - Xác minh 62 độ dày vỏ não FreeSurfer giữ nguyên đơn vị mm.
      - Xác minh NACCICV và các vị trí khuyết ẩn NaN được bảo toàn 100%.
  11. Đối chiếu chéo 52 cặp tệp giữa Raw và Selected (100% khớp khóa và giá trị dữ liệu).
  12. Băm mã SHA-256 cho toàn bộ 104 tệp CSV và lưu biên bản kiểm định chi tiết tại `audit/mri_pipeline_certificate.json`.
"""

import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
AUDIT_DIR = BASE_DIR / "audit"
CERTIFICATE_PATH = AUDIT_DIR / "mri_pipeline_certificate.json"
TEST_CERTIFICATE_PATH = AUDIT_DIR / "mri_pipeline_test_certificate.json"
SCHEMA_PATH = AUDIT_DIR / "mri_selected_dataset_schema.json"
CLINICAL_MANIFEST_PATH = AUDIT_DIR / "clean_clinical_core_manifest.json"
MRI_SUMMARY_PATH = AUDIT_DIR / "mri_1se_summary.json"
MRI_MANIFEST_PATH = AUDIT_DIR / "mri_feature_selection_manifest.json"
MRI_RANKS_PATH = AUDIT_DIR / "mri_pfi_fold_ranks.json"
MRI_RANKS_CSV_PATH = AUDIT_DIR / "mri_pfi_fold_ranks.csv"
MRI_CONSENSUS_CSV_PATH = AUDIT_DIR / "mri_pfi_consensus.csv"
CLEAN_COHORT_PATH = BASE_DIR / "data" / "dynamic_mri_cohort_clean.csv"

OUTER_SPLITS = 5
INNER_SPLITS = 4

PROJECT_ROOT = BASE_DIR.parent

def resolve_raw_cohort_path() -> Path:
    """
    Tìm đường dẫn tệp dynamic_mri_full_feature.csv.
    - Khi DYNAMIC_MRI_RAW_CSV được thiết lập (khác rỗng): Bắt buộc tệp phải tồn tại;
      nếu không tồn tại, ném FileNotFoundError lập tức (chặn đứng fallback âm thầm sang file khác).
    - Chỉ tìm kiếm ở các vị trí mặc định khi DYNAMIC_MRI_RAW_CSV không được thiết lập.
    """
    env_p = os.environ.get("DYNAMIC_MRI_RAW_CSV")
    if env_p is not None and env_p.strip() != "":
        raw_path = Path(env_p.strip())
        if not raw_path.exists():
            raise FileNotFoundError(
                f"[CONFIG ERROR]: Biến môi trường DYNAMIC_MRI_RAW_CSV được chỉ định '{env_p}' "
                "nhưng tệp không tồn tại trên đĩa! Vui lòng kiểm tra lại đường dẫn."
            )
        return raw_path

    candidates = [
        PROJECT_ROOT / "dynamic mri-20261025T170551Z-1-001" / "dynamic mri" / "dynamic_mri_full_feature.csv",
        PROJECT_ROOT / "dynamic_mri_full_feature.csv",
        PROJECT_ROOT / "data" / "dynamic_mri_full_feature.csv",
        BASE_DIR / "data" / "dynamic_mri_full_feature.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

RAW_COHORT_PATH = resolve_raw_cohort_path()

FREESURFER_VOLUME_COLS = [
    'HIPPOVOL', 'LHIPPO', 'RHIPPO', 'GRAYVOL', 'WHITEVOL', 'CSFVOL', 'WMHVOL',
    'LATVENT', 'THIRVENT',
    'LCAC', 'LCMF', 'LCUN', 'LENT', 'LFUS', 'LINFPAR', 'LINFTEMP',
    'LINSULA', 'LISTHC', 'LLATOCC', 'LLATORBF', 'LLING', 'LMEDORBF', 'LMIDTEMP',
    'LPARCEN', 'LPARHIP', 'LPARSOP', 'LPARORB', 'LPARTRI', 'LPERCAL', 'LPOSCEN',
    'LPOSCIN', 'LPRECEN', 'LPRECUN', 'LROSANC', 'LROSMF', 'LSUPFR', 'LSUPPAR',
    'LSUPTEM', 'LSUPMAR', 'LTRTEM',
    'RCAC', 'RCMF', 'RCUN', 'RENT', 'RFUS', 'RINFPAR', 'RINFTEMP',
    'RINSULA', 'RISTHC', 'RLATOCC', 'RLATORBF', 'RLING', 'RMEDORBF', 'RMIDTEMP',
    'RPARCEN', 'RPARHIP', 'RPARSOP', 'RPARORB', 'RPARTRI', 'RPERCAL', 'RPOSCEN',
    'RPOSCIN', 'RPRECEN', 'RPRECUN', 'RROSANC', 'RROSMF', 'RSUPFR', 'RSUPPAR',
    'RSUPTEM', 'RSUPMAR', 'RTRTEM',
]

FREESURFER_MRI_CANDIDATES_133 = [
    'HIPPOVOL', 'LHIPPO', 'RHIPPO', 'GRAYVOL', 'WHITEVOL', 'CSFVOL', 'WMHVOL',
    'LATVENT', 'THIRVENT', 'LCAC', 'LCACM', 'LCMF', 'LCMFM', 'LCUN', 'LCUNM',
    'LENT', 'LENTM', 'LFUS', 'LFUSM', 'LINFPAR', 'LINFPARM', 'LINFTEMP', 'LINFTEMM',
    'LINSULA', 'LINSULAM', 'LISTHC', 'LISTHCM', 'LLATOCC', 'LLATOCCM', 'LLATORBF',
    'LLATORBM', 'LLING', 'LLINGM', 'LMEDORBF', 'LMEDORBM', 'LMIDTEMP', 'LMIDTEMM',
    'LPARCEN', 'LPARCENM', 'LPARHIP', 'LPARHIPM', 'LPARSOP', 'LPARSOPM', 'LPARORB',
    'LPARORBM', 'LPARTRI', 'LPARTRIM', 'LPERCAL', 'LPERCALM', 'LPOSCEN', 'LPOSCENM',
    'LPOSCIN', 'LPOSCINM', 'LPRECEN', 'LPRECENM', 'LPRECUN', 'LPRECUNM', 'LROSANC',
    'LROSANCM', 'LROSMF', 'LROSMFM', 'LSUPFR', 'LSUPFRM', 'LSUPPAR', 'LSUPPARM',
    'LSUPTEM', 'LSUPTEMM', 'LSUPMAR', 'LSUPMARM', 'LTRTEM', 'LTRTEMM', 'RCAC',
    'RCACM', 'RCMF', 'RCMFM', 'RCUN', 'RCUNM', 'RENT', 'RENTM', 'RFUS', 'RFUSM',
    'RINFPAR', 'RINFPARM', 'RINFTEMP', 'RINFTEMM', 'RINSULA', 'RINSULAM', 'RISTHC',
    'RISTHCM', 'RLATOCC', 'RLATOCCM', 'RLATORBF', 'RLATORBM', 'RLING', 'RLINGM',
    'RMEDORBF', 'RMEDORBM', 'RMIDTEMP', 'RMIDTEMM', 'RPARCEN', 'RPARCENM', 'RPARHIP',
    'RPARHIPM', 'RPARSOP', 'RPARSOPM', 'RPARORB', 'RPARORBM', 'RPARTRI', 'RPARTRIM',
    'RPERCAL', 'RPERCALM', 'RPOSCEN', 'RPOSCENM', 'RPOSCIN', 'RPOSCINM', 'RPRECEN',
    'RPRECENM', 'RPRECUN', 'RPRECUNM', 'RROSANC', 'RROSANCM', 'RROSMF', 'RROSMFM',
    'RSUPFR', 'RSUPFRM', 'RSUPPAR', 'RSUPPARM', 'RSUPTEM', 'RSUPTEMM', 'RSUPMAR',
    'RSUPMARM', 'RTRTEM', 'RTRTEMM'
]

FREESURFER_THICKNESS_62 = [c for c in FREESURFER_MRI_CANDIDATES_133 if c not in FREESURFER_VOLUME_COLS]

BINARY_COLS_CHECK = [
    "DIABETES", "HYPERTEN", "HYPERCHO", "DEP", "ANXIET", "PARK", "MEDS",
    "OTHCOG", "NACCFAM", "CVD", "STROKE", "NACCHISP", "COG_ZSCORE_missing",
    "NACCMCIM", "NACCMCIL", "NACCMCIA", "NACCMCIE", "NACCMCIV"
]


def check_mri_temporal_validity(df: pd.DataFrame, label: str) -> bool:
    """Kiểm tra tính hợp lệ thời gian: MRI_DATE <= LANDMARK_DATE và 0 <= gap_days <= 365."""
    if "MRI_DATE" not in df.columns or "LANDMARK_DATE" not in df.columns:
        print(f"  [FAIL] Thiếu cột ngày MRI_DATE hoặc LANDMARK_DATE tại {label}!")
        return False
    mri_dt = pd.to_datetime(df["MRI_DATE"], errors="coerce")
    lm_dt = pd.to_datetime(df["LANDMARK_DATE"], errors="coerce")
    if mri_dt.isna().any() or lm_dt.isna().any():
        print(f"  [FAIL] Giá trị ngày tháng thiếu hoặc không đọc được tại {label}!")
        return False
    gap_days = (lm_dt - mri_dt).dt.days
    if not gap_days.between(0, 365).all():
        print(f"  [FAIL] Vi phạm cửa sổ MRI tại {label}: Min gap={gap_days.min()}, Max gap={gap_days.max()}!")
        return False
    return True


def verify_icv_normalization_from_raw(clean_df: pd.DataFrame, raw_csv_path: Path) -> bool:
    """
    Kiểm tra đối chiếu độc lập TOÀN DIỆN giữa clean cohort và dữ liệu gốc trước chuẩn hóa (dynamic_mri_full_feature.csv):
    1. 71 biến thể tích FreeSurfer khớp chính xác (raw_ROI / raw_ICV) * 1000 (atol=1e-12, rtol=0.0).
    2. 62 biến độ dày vỏ não FreeSurfer giữ nguyên đơn vị mm (atol=1e-12, rtol=0.0).
    3. NACCICV giữ nguyên không đổi.
    4. Xử lý khuyết ẩn: LATVENT == 0.0 -> NaN, CSFVOL == 0.0 -> NaN.
    5. NACCSEX khớp chính xác quy tắc chuẩn hóa {1.0: 0, 2.0: 1}.
    6. TOÀN BỘ các cột còn lại (Clinical Core, Longitudinal History, Targets event/left_days/right_days/left_time/right_time,
       và MRI_DATE) phải khớp 100% nguyên bản từng dòng theo khóa (NACCID, LANDMARK_DATE) (atol=1e-12, rtol=0.0).
    """
    if not raw_csv_path.exists():
        print(f"  [SKIP/FAIL] Không tìm thấy tệp dữ liệu nguồn tại: {raw_csv_path}")
        return False

    raw_df = pd.read_csv(raw_csv_path, low_memory=False)
    # Loại trừ ca Recon-All QC failure NACC599596
    raw_df = raw_df[raw_df["NACCID"] != "NACC599596"].copy()
    raw_df["LANDMARK_DATE"] = pd.to_datetime(raw_df["LANDMARK_DATE"], format="mixed").dt.strftime("%Y-%m-%d")
    raw_df["MRI_DATE"] = pd.to_datetime(raw_df["MRI_DATE"], format="mixed").dt.strftime("%Y-%m-%d")

    raw_indexed = raw_df.set_index(["NACCID", "LANDMARK_DATE"])
    clean_indexed = clean_df.set_index(["NACCID", "LANDMARK_DATE"])

    if set(raw_indexed.index) != set(clean_indexed.index):
        print(f"  [FAIL] Khóa phân hoạch giữa raw ({len(raw_indexed)}) và clean ({len(clean_indexed)}) không khớp!")
        return False

    raw_aligned = raw_indexed.loc[clean_indexed.index]
    icv_raw = raw_aligned["NACCICV"].astype(float)
    if not (np.isfinite(icv_raw) & (icv_raw > 0)).all():
        print("  [FAIL] NACCICV trong dữ liệu gốc có giá trị không dương hoặc thiếu!")
        return False

    passed = True
    # 1. Kiểm tra 71 thể tích
    for col in FREESURFER_VOLUME_COLS:
        if col not in clean_indexed.columns:
            print(f"  [FAIL] Thiếu cột thể tích {col} trong clean cohort!")
            passed = False
            continue
        r_val = raw_aligned[col].astype(float).copy()
        if col in ["LATVENT", "CSFVOL"]:
            r_val = r_val.replace(0.0, np.nan)
        expected = (r_val / icv_raw) * 1000.0
        actual = clean_indexed[col].astype(float)

        nan_mism = pd.isna(expected) != pd.isna(actual)
        if nan_mism.any():
            print(f"  [FAIL] Sai lệch vị trí NaN tại biến thể tích {col} ({nan_mism.sum()} dòng)!")
            passed = False

        valid = ~pd.isna(expected) & ~pd.isna(actual)
        if valid.any():
            mism = ~np.isclose(expected[valid], actual[valid], rtol=0.0, atol=1e-12)
            if mism.any():
                print(f"  [FAIL] Sai lệch giá trị chuẩn hóa ICV tại cột {col} ({mism.sum()} dòng)!")
                passed = False

    # 2. Kiểm tra 62 độ dày vỏ não
    for col in FREESURFER_THICKNESS_62:
        if col not in clean_indexed.columns:
            print(f"  [FAIL] Thiếu cột độ dày {col} trong clean cohort!")
            passed = False
            continue
        r_val = raw_aligned[col].astype(float)
        actual = clean_indexed[col].astype(float)
        nan_mism = pd.isna(r_val) != pd.isna(actual)
        if nan_mism.any():
            print(f"  [FAIL] Sai lệch vị trí NaN tại biến độ dày {col} ({nan_mism.sum()} dòng)!")
            passed = False
        valid = ~pd.isna(r_val) & ~pd.isna(actual)
        if valid.any():
            mism = ~np.isclose(r_val[valid], actual[valid], rtol=0.0, atol=1e-12)
            if mism.any():
                print(f"  [FAIL] Biến độ dày {col} không được bảo tồn nguyên bản ({mism.sum()} dòng)!")
                passed = False

    # 3. Kiểm tra NACCICV giữ nguyên
    c_icv = clean_indexed["NACCICV"].astype(float)
    if not np.isclose(icv_raw, c_icv, rtol=0.0, atol=1e-12).all():
        print("  [FAIL] NACCICV bị biến đổi trong clean cohort so với nguồn!")
        passed = False

    # 4. Kiểm tra NACCSEX khớp chính xác phép ánh xạ {1.0: 0, 2.0: 1} từ raw
    if "NACCSEX" not in clean_indexed.columns or "NACCSEX" not in raw_aligned.columns:
        print("  [FAIL] Thiếu cột NACCSEX trong raw hoặc clean cohort!")
        passed = False
    else:
        exp_sex = raw_aligned["NACCSEX"].map({1.0: 0.0, 2.0: 1.0, 1: 0.0, 2: 1.0}).astype(float)
        act_sex = clean_indexed["NACCSEX"].astype(float)
        nan_m = pd.isna(exp_sex) != pd.isna(act_sex)
        val_m = ~np.isclose(exp_sex[~pd.isna(exp_sex)], act_sex[~pd.isna(act_sex)], rtol=0.0, atol=1e-12)
        if nan_m.any() or val_m.any():
            print("  [FAIL] Cột NACCSEX trong clean cohort không khớp phép ánh xạ chuẩn {1->0, 2->1} từ dữ liệu nguồn!")
            passed = False

    # 5. Kiểm tra TOÀN BỘ các cột còn lại (Clinical Core, Longitudinal, Targets, MRI_DATE) khớp nguyên bản 100% với raw
    vol_set = set(FREESURFER_VOLUME_COLS)
    thk_set = set(FREESURFER_THICKNESS_62)
    other_cols = [
        c for c in clean_indexed.columns
        if c not in vol_set and c not in thk_set and c not in ("NACCICV", "NACCSEX")
    ]
    for col in other_cols:
        if col not in raw_aligned.columns:
            print(f"  [FAIL] Cột {col} trong clean cohort không tồn tại trong dữ liệu nguồn raw!")
            passed = False
            continue
        rv = raw_aligned[col].to_numpy()
        cv = clean_indexed[col].to_numpy()
        nan_m = pd.isna(rv) != pd.isna(cv)
        if np.any(nan_m):
            print(f"  [FAIL] Sai lệch vị trí NaN giữa dữ liệu nguồn raw và clean cohort tại cột lâm sàng/đích '{col}'!")
            passed = False
            continue
        valid = ~pd.isna(rv) & ~pd.isna(cv)
        if np.any(valid):
            if rv.dtype.kind in "biufc" or cv.dtype.kind in "biufc":
                mism = ~np.isclose(rv[valid].astype(float), cv[valid].astype(float), rtol=0.0, atol=1e-12, equal_nan=True)
                if np.any(mism):
                    print(f"  [FAIL] Phát hiện biến đổi trái phép giá trị cột '{col}' trong clean cohort so với dữ liệu nguồn raw ({np.sum(mism)} dòng)!")
                    passed = False
            else:
                mism = (rv[valid] != cv[valid])
                if np.any(mism):
                    print(f"  [FAIL] Phát hiện biến đổi trái phép chuỗi/ngày tại cột '{col}' trong clean cohort so với raw ({np.sum(mism)} dòng)!")
                    passed = False

    if passed:
        print(
            f"  [Raw-to-Clean Full Audit] PASS: 71 thể tích khớp ROI_raw/ICV*1000, 62 độ dày giữ nguyên mm, "
            f"NACCSEX chuẩn hóa {len(clean_indexed)} dòng, và {len(other_cols)} cột lâm sàng/đích bảo toàn nguyên bản 100% từ Raw!"
        )
    return passed


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_survival_aft(df: pd.DataFrame, label: str) -> bool:
    """Kiểm tra ràng buộc sống còn AFT theo quy ước toán học chuẩn mực."""
    passed = True
    ev = df["event"].to_numpy()
    left_days = df["left_days"].to_numpy(dtype=float)
    right_days = df["right_days"].to_numpy(dtype=float)

    # 1. Kiểm tra miền giá trị nhãn event
    if not np.isin(ev, [0.0, 1.0, 0, 1]).all():
        print(f"  [FAIL] Biến cố event có giá trị ngoài {0, 1} tại {label}!")
        passed = False

    # 2. Quy ước sống còn AFT chuẩn mực
    c0 = (ev == 0)
    c1 = (ev == 1)

    if not (np.isfinite(left_days).all() and (left_days >= 0).all()):
        print(f"  [FAIL] left_days có giá trị âm hoặc không hữu hạn tại {label}!")
        passed = False

    if not (np.isinf(right_days[c0]) & (right_days[c0] > 0)).all():
        print(f"  [FAIL] Quy ước AFT cho event=0: right_days phải là +inf tại {label}!")
        passed = False

    if not (np.isfinite(right_days[c1]) & (right_days[c1] >= left_days[c1])).all():
        print(f"  [FAIL] Quy ước AFT cho event=1: right_days phải hữu hạn và >= left_days tại {label}!")
        passed = False

    # Kiểm tra tính nhất quán với left_time và right_time (độ chính xác 4 chữ số thập phân, atol=1e-4)
    if "left_time" in df.columns and "right_time" in df.columns:
        left_time = df["left_time"].to_numpy(dtype=float)
        right_time = df["right_time"].to_numpy(dtype=float)
        if not np.isclose(left_days / 365.25, left_time, atol=1e-4, equal_nan=True).all():
            print(f"  [FAIL] Sai lệch quy đổi left_time = left_days / 365.25 tại {label}!")
            passed = False
        if not (np.isinf(right_time[c0]) & (right_time[c0] > 0)).all():
            print(f"  [FAIL] right_time cho event=0 phải là +inf tại {label}!")
            passed = False
        if not np.isclose(right_days[c1] / 365.25, right_time[c1], atol=1e-4, equal_nan=True).all():
            print(f"  [FAIL] Sai lệch quy đổi right_time = right_days / 365.25 tại {label}!")
            passed = False

    return passed


def check_clinical_invariants(df: pd.DataFrame, label: str) -> bool:
    """Kiểm tra các bất biến y sinh trên phân chia dữ liệu."""
    passed = True
    if "years_since_MCI" in df.columns:
        y_mci = df["years_since_MCI"].dropna()
        if (y_mci < 0).any():
            print(f"  [FAIL] years_since_MCI có giá trị âm tại {label}!")
            passed = False

    if "num_previous_visits" in df.columns:
        npv = df["num_previous_visits"].dropna()
        if (npv < 0).any() or not (npv % 1 == 0).all():
            print(f"  [FAIL] num_previous_visits không hợp lệ tại {label}!")
            passed = False

    for b_col in BINARY_COLS_CHECK:
        if b_col in df.columns:
            vals = set(df[b_col].dropna().unique())
            if not vals.issubset({0.0, 1.0, 0, 1}):
                print(f"  [FAIL] Biến nhị phân {b_col} bị lệch giá trị: {vals} tại {label}!")
                passed = False

    if "NACCSEX" in df.columns:
        sex_vals = set(df["NACCSEX"].dropna().unique())
        if not sex_vals.issubset({0.0, 1.0, 0, 1}):
            print(f"  [FAIL] NACCSEX bị lệch giá trị: {sex_vals} tại {label}!")
            passed = False

    # Bất biến y sinh thể tích & độ dày não: Tuyệt đối không âm (>= 0) và phải hữu hạn (không chứa +inf / -inf)
    for mri_col in FREESURFER_MRI_CANDIDATES_133:
        if mri_col in df.columns:
            m_vals = df[mri_col].dropna()
            if (m_vals < 0).any():
                print(f"  [FAIL] Phát hiện giá trị thể tích/độ dày âm tại cột {mri_col} ở {label} (min={m_vals.min()})!")
                passed = False
            if not np.all(np.isfinite(m_vals)):
                n_inf = int((~np.isfinite(m_vals)).sum())
                print(f"  [FAIL] Phát hiện {n_inf} giá trị thể tích/độ dày không hữu hạn (+inf/-inf) tại cột {mri_col} ở {label}!")
                passed = False

    return passed


def check_all_columns_identity(df: pd.DataFrame, clean_df_indexed: pd.DataFrame, label: str) -> bool:
    """
    Kiểm tra đối chiếu từng dòng trên TOÀN BỘ các cột chung với clean cohort:
    Bao gồm Clinical Core, Longitudinal History (slopes, prev, from_baseline), Targets, và MRI candidates.
    Bảo đảm khớp chính xác trong dung sai quy định (atol=1e-12 cho số thực).
    """
    passed = True
    df_indexed = df.set_index(["NACCID", "LANDMARK_DATE"])
    cols_to_check = [c for c in df_indexed.columns if c in clean_df_indexed.columns]

    clean_sub = clean_df_indexed.loc[df_indexed.index, cols_to_check]
    test_sub = df_indexed[cols_to_check]

    for col in cols_to_check:
        clean_vals = clean_sub[col].to_numpy()
        test_vals = test_sub[col].to_numpy()
        if clean_vals.dtype.kind in "biufc":
            nan_clean = pd.isna(clean_vals)
            nan_test = pd.isna(test_vals)
            if not np.array_equal(nan_clean, nan_test):
                print(f"  [FAIL] Sai lệch vị trí NaN tại cột {col} ở {label}!")
                passed = False
            valid = ~nan_clean
            if np.any(valid):
                # Kiểm tra dung sai số học khắt khe (tuyệt đối atol=1e-12, rtol=0.0, hỗ trợ inf và float)
                mismatch = ~np.isclose(clean_vals[valid].astype(float), test_vals[valid].astype(float), rtol=0.0, atol=1e-12, equal_nan=True)
                if np.any(mismatch):
                    print(f"  [FAIL] Phát hiện sai lệch giá trị số tại cột {col} ở {label} ({np.sum(mismatch)} dòng)!")
                    passed = False
        else:
            mismatch = (clean_vals != test_vals) & ~(pd.isna(clean_vals) & pd.isna(test_vals))
            if np.any(mismatch):
                print(f"  [FAIL] Phát hiện sai lệch giá trị đối tượng tại cột {col} ở {label} ({np.sum(mismatch)} dòng)!")
                passed = False

    return passed


def check_key_uniqueness(df: pd.DataFrame, label: str) -> tuple[bool, set]:
    """Kiểm tra không trùng lặp khóa phức hợp (NACCID, LANDMARK_DATE)."""
    keys = list(zip(df["NACCID"], df["LANDMARK_DATE"]))
    if len(keys) != len(set(keys)):
        print(f"  [FAIL] Phát hiện trùng lặp khóa (NACCID, LANDMARK_DATE) tại {label}!")
        return False, set(keys)
    return True, set(keys)


def _execute_verification_logic(allow_missing_raw: bool = False):
    # Flags động xác nhận từng hạng mục kiểm định
    schema_pass = True
    iso_pass = True
    key_unique_pass = True
    dev_consistent_pass = True
    outer_val_single_coverage_pass = True
    inner_val_single_coverage_pass = True
    holdout_partition_pass = True
    partition_pass = True
    subset_pass = True
    cons_pass = True
    aft_pass = True
    invariants_pass = True
    identity_pass = True
    mri_window_pass = True
    icv_audit_pass = True
    provenance_clinical_pass = True
    mri_selection_pass = True
    c_manifest = None
    schema_manifest = None
    required_clinical_core = None

    # 0. BẮT BUỘC Kiểm định nguồn gốc Clean Clinical Core (Zero Leakage Check)
    if not CLINICAL_MANIFEST_PATH.exists():
        print(f"  [FAIL] Không tìm thấy manifest lâm sàng sạch tại: {CLINICAL_MANIFEST_PATH}")
        print("  => Pipeline thất bại: Mô-đun 00 phải chạy trước và xuất artifact tuyển chọn!")
        provenance_clinical_pass = False
    else:
        try:
            with open(CLINICAL_MANIFEST_PATH, "r", encoding="utf-8") as f:
                c_manifest = json.load(f)
            required_clinical_core = c_manifest.get("clinical_core_features")
            if not isinstance(required_clinical_core, list) or len(required_clinical_core) == 0:
                print("  [FAIL] clean_clinical_core_manifest.json thiếu hoặc rỗng danh sách clinical_core_features!")
                provenance_clinical_pass = False
                required_clinical_core = None

            # Kiểm tra chủ động: Tái tính toán băm SHA-256 của TOÀN BỘ 11 nguồn dữ liệu đầu vào và giao tập bệnh nhân độc lập
            input_hashes = c_manifest.get("input_hashes", {})
            baseline_data_dir = PROJECT_ROOT / "data_v2-20261024T083809Z-1-001" / "data_v2" / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001" / "nested_folds_baseline_cogzscore"
            cog_lookup_fp = PROJECT_ROOT / "data_v2-20261024T083809Z-1-001" / "data_v2" / "patch_audit" / "baseline_cog_lookup.csv"

            expected_11_sources = {}
            for fold in range(1, OUTER_SPLITS + 1):
                expected_11_sources[f"baseline_outer_{fold}"] = baseline_data_dir / f"outer_fold_{fold}" / "outer_train.csv"
                expected_11_sources[f"baseline_outer_val_{fold}"] = baseline_data_dir / f"outer_fold_{fold}" / "outer_val.csv"
            expected_11_sources["baseline_cog_lookup"] = cog_lookup_fp

            hashes_match = True
            baseline_pts = set()

            # Bắt buộc manifest phải có đủ 11 khóa hash nguồn
            missing_keys = [k for k in expected_11_sources.keys() if k not in input_hashes]
            if missing_keys:
                print(f"  [FAIL] clean_clinical_core_manifest.json thiếu các khóa hash nguồn bắt buộc: {missing_keys}")
                hashes_match = False

            for k, fp in expected_11_sources.items():
                if not fp.exists():
                    print(f"  [FAIL] Không tìm thấy tệp dữ liệu nguồn {k} tại: {fp}")
                    hashes_match = False
                else:
                    h = sha256_file(fp)
                    exp_h = input_hashes.get(k)
                    if exp_h is None or h != exp_h:
                        print(f"  [FAIL] Hash dữ liệu nguồn {k} ({fp.name}) không khớp: {h} vs {exp_h}")
                        hashes_match = False

                    # Thu thập tập bệnh nhân đầy đủ từ dữ liệu baseline
                    if k.startswith("baseline_outer_"):
                        df_f = pd.read_csv(fp, usecols=["NACCID"])
                        baseline_pts.update(df_f["NACCID"].unique())

            if not hashes_match:
                provenance_clinical_pass = False

            # Đọc clean cohort để lấy danh sách bệnh nhân MRI thực tế
            df_mri_cohort = pd.read_csv(CLEAN_COHORT_PATH, usecols=["NACCID"])
            mri_pts_set = set(df_mri_cohort["NACCID"].unique())

            # BẰNG CHỨNG KIỂM ĐỊNH ĐỘC LẬP THỰC SỰ (Non-tautological ID Provenance Audit):
            # 1. Đọc danh sách ID bệnh nhân THỰC TẾ đã đưa vào Module 00 feature selection
            clean_dev_pts_actual = c_manifest.get("clean_dev_patient_ids")
            if clean_dev_pts_actual is None:
                # Fallback đọc từ artifact clean_dev_patient_ids.json nếu manifest chưa có
                clean_ids_file = AUDIT_DIR / "clean_dev_patient_ids.json"
                if clean_ids_file.exists():
                    with open(clean_ids_file, "r", encoding="utf-8") as f_ids:
                        clean_dev_pts_actual = json.load(f_ids)

            if clean_dev_pts_actual is None:
                print("  [FAIL] Không tìm thấy danh sách ID bệnh nhân DEV sạch thực tế để kiểm tra đối chiếu!")
                provenance_clinical_pass = False
            else:
                clean_dev_set = set(clean_dev_pts_actual)

                # 2. Đối chiếu trực tiếp danh sách ID thực tế với tập MRI IDs (Kiểm tra rò rỉ thực chất)
                direct_leakage = clean_dev_set.intersection(mri_pts_set)
                if len(direct_leakage) != 0:
                    print(f"  [FAIL] PHÁT HIỆN RÒ RỈ THỰC TẾ: {len(direct_leakage)} bệnh nhân MRI nằm trong tập DEV sạch dùng cho selection: {direct_leakage}")
                    provenance_clinical_pass = False
                else:
                    # 3. Đối chiếu danh sách ID thực tế với công thức chuẩn (baseline_pts - mri_pts_set)
                    expected_clean_set = baseline_pts - mri_pts_set
                    if clean_dev_set != expected_clean_set:
                        diff_missing = expected_clean_set - clean_dev_set
                        diff_extra = clean_dev_set - expected_clean_set
                        print(f"  [FAIL] Danh sách ID DEV sạch không khớp chuẩn baseline trừ MRI: Thiếu {len(diff_missing)}, Thừa {len(diff_extra)}")
                        provenance_clinical_pass = False
                    else:
                        actual_n_clean = len(clean_dev_set)
                        actual_n_excl = len(baseline_pts.intersection(mri_pts_set))
                        exp_n_clean = c_manifest.get("n_patients_clean_dev")
                        exp_n_excl = c_manifest.get("n_mri_patients_excluded")
                        if actual_n_clean != exp_n_clean or actual_n_excl != exp_n_excl:
                            print(f"  [FAIL] Số lượng bệnh nhân không khớp manifest: Clean={actual_n_clean} (exp {exp_n_clean}), Excl={actual_n_excl} (exp {exp_n_excl})")
                            provenance_clinical_pass = False
                        else:
                            print(f"  [Independent Provenance Audit] PASS: Độc lập kiểm chứng 100% ID bệnh nhân: {actual_n_clean} BN DEV sạch có Giao với MRI cohort = 0 BN (Zero Leakage Verified)!")
        except Exception as e:
            print(f"  [FAIL] Lỗi nạp manifest lâm sàng sạch: {e}")
            provenance_clinical_pass = False

    # 1. BẮT BUỘC Tải Schema Manifest để kiểm định động
    if not SCHEMA_PATH.exists():
        print(f"  [FAIL] Không tìm thấy tệp schema manifest bắt buộc tại: {SCHEMA_PATH}")
        print("  => Pipeline thất bại: Mô-đun 03 phải xuất schema hoàn chỉnh trước khi kiểm định!")
        schema_pass = False
        expected_selected_cols = None
        expected_selected_names = None
    else:
        try:
            with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
                schema_manifest = json.load(f)
            expected_selected_cols = schema_manifest["total_columns"]
            expected_selected_names = schema_manifest["column_names"]
            print(f"  [Dynamic Schema] Đã nạp thành công schema từ: {SCHEMA_PATH.name}")
            print(f"                   Tổng số cột chỉ định cho tập tuyển chọn: {expected_selected_cols}")

            if "clinical_core_features" not in schema_manifest:
                print("  [FAIL] Schema manifest thiếu khóa bắt buộc 'clinical_core_features'!")
                schema_pass = False
                provenance_clinical_pass = False
            elif c_manifest is not None:
                if schema_manifest.get("clinical_core_features") != required_clinical_core:
                    print("  [FAIL] Danh sách biến clinical_core_features trong schema manifest không khớp với clean_clinical_core_manifest!")
                    schema_pass = False
                    provenance_clinical_pass = False
                else:
                    print("  [Clinical Schema Alignment] PASS: clinical_core_features trong Schema khớp 100% với manifest lâm sàng sạch!")
        except Exception as e:
            print(f"  [FAIL] Lỗi khi phân tích cú pháp tệp schema manifest: {e}")
            schema_pass = False
            expected_selected_cols = None
            expected_selected_names = None

    # 1b. BẮT BUỘC Kiểm định toàn diện kết quả tuyển chọn MRI (Module 03 PFI & 1-SE Audit)
    if not (MRI_SUMMARY_PATH.exists() and MRI_MANIFEST_PATH.exists() and MRI_RANKS_CSV_PATH.exists() and MRI_CONSENSUS_CSV_PATH.exists()):
        print("  [FAIL] Thiếu các tệp kết quả tuyển chọn MRI bắt buộc (mri_1se_summary.json, mri_feature_selection_manifest.json, mri_pfi_fold_ranks.csv, mri_pfi_consensus.csv)!")
        mri_selection_pass = False
    else:
        try:
            with open(MRI_SUMMARY_PATH, "r", encoding="utf-8") as f:
                mri_sum = json.load(f)
            with open(MRI_MANIFEST_PATH, "r", encoding="utf-8") as f:
                mri_man = json.load(f)

            # A. Tái tính toán mã băm SHA-256 của toàn bộ 40 tệp inner fold trong nested_folds_dynamic_mri
            raw_folds_dir = BASE_DIR / "data" / "nested_folds_dynamic_mri"
            hasher = hashlib.sha256()
            recomp_file_hashes = {}
            for o in range(1, OUTER_SPLITS + 1):
                o_dir = raw_folds_dir / f"outer_fold_{o}"
                for i in range(1, INNER_SPLITS + 1):
                    for name in [f"inner_fold_{i}_train.csv", f"inner_fold_{i}_val.csv"]:
                        p = o_dir / name
                        if not p.exists():
                            print(f"  [FAIL] Không tìm thấy tệp inner fold để kiểm định hash: {p}")
                            mri_selection_pass = False
                        else:
                            h = sha256_file(p)
                            recomp_file_hashes[f"outer_{o}/{name}"] = h
                            hasher.update(h.encode())
            actual_agg_hash = hasher.hexdigest()

            sig = mri_sum.get("cache_signature", {})
            if mri_man.get("aggregate_input_hash") != actual_agg_hash or mri_man.get("file_hashes") != recomp_file_hashes:
                print("  [FAIL] mri_feature_selection_manifest.json không khớp SHA-256 với 40 tệp inner fold hiện tại!")
                mri_selection_pass = False
            if sig.get("aggregate_input_hash") != actual_agg_hash:
                print("  [FAIL] Chữ ký dữ liệu aggregate_input_hash trong mri_1se_summary.json đã cũ hoặc không khớp 40 tệp inner hiện tại!")
                mri_selection_pass = False
            if required_clinical_core is not None and sig.get("clinical_core_features") != required_clinical_core:
                print("  [FAIL] clinical_core_features trong chữ ký mri_1se_summary.json không khớp với clean_clinical_core_manifest.json!")
                mri_selection_pass = False
            exp_mri_hash = hashlib.sha256(",".join(FREESURFER_MRI_CANDIDATES_133).encode()).hexdigest()
            if sig.get("mri_candidates_count") != 133 or sig.get("mri_candidates_hash") != exp_mri_hash:
                print("  [FAIL] Danh sách 133 ứng viên MRI trong chữ ký mri_1se_summary.json không hợp lệ!")
                mri_selection_pass = False

            # B. Nạp bảng xếp hạng PFI để kiểm tra thứ tự chọn biến của từng fold và consensus
            df_ranks = pd.read_csv(MRI_RANKS_CSV_PATH)
            df_cons = pd.read_csv(MRI_CONSENSUS_CSV_PATH)
            whitelist_set = set(FREESURFER_MRI_CANDIDATES_133)

            cand_k_list = mri_sum.get("candidate_K", [0, 5, 10, 15, 20, 25, 30])
            folds_dict = mri_sum.get("folds", {})
            recomp_k_stars = []
            recomp_union = set()

            for o in range(1, OUTER_SPLITS + 1):
                fk = f"outer_fold_{o}"
                if fk not in folds_dict:
                    print(f"  [FAIL] Thiếu {fk} trong mri_1se_summary.json!")
                    mri_selection_pass = False
                    continue
                f_info = folds_dict[fk]
                k_folds_map = f_info.get("k_ibs_folds", {})
                k_means_map = f_info.get("k_ibs_means", {})

                # Tái tính mean, SE, threshold_1se và K* từ 4 điểm inner fold
                recomp_means = {}
                for K in cand_k_list:
                    ks = str(K)
                    if ks not in k_folds_map or len(k_folds_map[ks]) != INNER_SPLITS:
                        print(f"  [FAIL] Thiếu điểm inner fold cho K={K} tại {fk}!")
                        mri_selection_pass = False
                        continue
                    pts = np.array(k_folds_map[ks], dtype=float)
                    if not np.all(np.isfinite(pts)):
                        print(f"  [FAIL] Điểm inner fold chứa NaN/Inf cho K={K} tại {fk}!")
                        mri_selection_pass = False
                    m_val = float(np.mean(pts))
                    recomp_means[K] = m_val
                    if ks not in k_means_map or not np.isclose(m_val, float(k_means_map[ks]), rtol=0.0, atol=1e-12):
                        print(f"  [FAIL] k_ibs_means[{ks}] không khớp trung bình cộng 4 điểm inner tại {fk}!")
                        mri_selection_pass = False

                if len(recomp_means) == len(cand_k_list):
                    best_k = min(recomp_means, key=recomp_means.get)
                    min_m = recomp_means[best_k]
                    se_v = float(np.std(k_folds_map[str(best_k)], ddof=1) / np.sqrt(INNER_SPLITS))
                    thresh_v = min_m + se_v
                    k_star_recomp = None
                    for K in sorted(cand_k_list):
                        if recomp_means[K] <= thresh_v + 1e-15:
                            k_star_recomp = K
                            break
                    if (
                        f_info.get("k_min") != best_k
                        or not np.isclose(float(f_info.get("min_mean_ibs", -1)), min_m, rtol=0.0, atol=1e-12)
                        or not np.isclose(float(f_info.get("se", -1)), se_v, rtol=0.0, atol=1e-12)
                        or not np.isclose(float(f_info.get("threshold_1se", -1)), thresh_v, rtol=0.0, atol=1e-12)
                        or f_info.get("k_star") != k_star_recomp
                    ):
                        print(f"  [FAIL] Luật 1-SE tại {fk} tính sai (K*={f_info.get('k_star')} vs tái tính={k_star_recomp})!")
                        mri_selection_pass = False
                    recomp_k_stars.append(k_star_recomp)

                # Kiểm tra panel MRI của fold: thuộc whitelist 133 biến, không trùng lặp, độ dài == K*, khớp top K* PFI của fold
                panel = f_info.get("selected_mri", [])
                if not isinstance(panel, list) or len(panel) != f_info.get("k_star") or len(panel) != len(set(panel)):
                    print(f"  [FAIL] Panel MRI tại {fk} có độ dài sai hoặc chứa biến trùng lặp: {panel}")
                    mri_selection_pass = False
                if not set(panel).issubset(whitelist_set):
                    print(f"  [FAIL] Panel MRI tại {fk} chứa biến ngoài Whitelist 133 vùng não: {set(panel) - whitelist_set}")
                    mri_selection_pass = False

                sub_rk = df_ranks[df_ranks["outer_fold"] == o].sort_values("rank")
                if len(sub_rk) != 133 or set(sub_rk["feature"]) != whitelist_set:
                    print(f"  [FAIL] Bảng xếp hạng PFI tại {fk} trong mri_pfi_fold_ranks.csv không đủ 133 biến chuẩn!")
                    mri_selection_pass = False
                else:
                    # Kiểm tra toán học nghiêm ngặt: Thứ tự rank phải khớp 100% điểm PFI giảm dần
                    rk_list = sub_rk["rank"].tolist()
                    scores = sub_rk["mean_delta_ibs"].values
                    if rk_list != list(range(1, 134)):
                        print(f"  [FAIL] Cột rank tại {fk} trong mri_pfi_fold_ranks.csv không phải là dãy số chuẩn từ 1 đến 133!")
                        mri_selection_pass = False
                    elif not np.all(np.isfinite(scores)):
                        print(f"  [FAIL] Điểm mean_delta_ibs tại {fk} chứa NaN hoặc Inf!")
                        mri_selection_pass = False
                    elif (np.diff(scores) > 1e-12).any():
                        bad_steps = np.where(np.diff(scores) > 1e-12)[0]
                        print(f"  [FAIL] Thứ tự rank tại {fk} không khớp thứ tự giảm dần của mean_delta_ibs (lỗi tại vị trí {bad_steps[:3]})!")
                        mri_selection_pass = False
                    else:
                        exp_top_k = sub_rk["feature"].tolist()[: f_info.get("k_star", 0)]
                        if panel != exp_top_k:
                            print(f"  [FAIL] selected_mri tại {fk} ({panel}) không khớp Top-{f_info.get('k_star')} PFI ({exp_top_k})!")
                            mri_selection_pass = False

                if schema_manifest is not None:
                    sch_panel = schema_manifest.get("per_fold_panels", {}).get(fk)
                    if sch_panel != panel:
                        print(f"  [FAIL] Panel MRI tại {fk} trong mri_1se_summary.json không khớp với schema manifest!")
                        mri_selection_pass = False

                recomp_union.update(panel)

            # Kiểm tra Consensus K* và Consensus Panel
            if len(recomp_k_stars) == OUTER_SPLITS:
                exp_med_k = int(np.round(np.median(recomp_k_stars)))
                if mri_sum.get("median_k_star") != exp_med_k:
                    print(f"  [FAIL] median_k_star ({mri_sum.get('median_k_star')}) không khớp trung vị ({exp_med_k})!")
                    mri_selection_pass = False
                cons_panel = mri_sum.get("consensus_selected_mri", [])
                recomp_cons_series = df_ranks.groupby("feature")["mean_delta_ibs"].mean().sort_values(ascending=False)
                exp_cons_panel = list(recomp_cons_series.head(exp_med_k).index)

                # Kiểm tra đối chiếu thực chất 100% nội dung tệp mri_pfi_consensus.csv (Bắt buộc đủ 133 đặc trưng duy nhất thuộc Whitelist)
                n_cons = len(df_cons)
                if n_cons != len(FREESURFER_MRI_CANDIDATES_133):
                    print(f"  [FAIL] mri_pfi_consensus.csv có {n_cons} dòng, không đủ trọn vẹn 133 đặc trưng MRI ứng viên!")
                    mri_selection_pass = False
                elif not df_cons["feature"].is_unique:
                    print("  [FAIL] mri_pfi_consensus.csv chứa các đặc trưng bị trùng lặp!")
                    mri_selection_pass = False
                elif set(df_cons["feature"]) != whitelist_set:
                    diff_missing = whitelist_set - set(df_cons["feature"])
                    diff_extra = set(df_cons["feature"]) - whitelist_set
                    print(f"  [FAIL] Tập đặc trưng trong mri_pfi_consensus.csv không khớp chính xác 133 vùng não Whitelist: thiếu {len(diff_missing)}, thừa {len(diff_extra)}!")
                    mri_selection_pass = False
                elif df_cons["rank"].tolist() != list(range(1, len(FREESURFER_MRI_CANDIDATES_133) + 1)):
                    print(f"  [FAIL] Cột rank trong mri_pfi_consensus.csv không phải là dãy số chuẩn từ 1 đến {len(FREESURFER_MRI_CANDIDATES_133)}!")
                    mri_selection_pass = False
                else:
                    score_col = "mean_delta_ibs" if "mean_delta_ibs" in df_cons.columns else "consensus_mean_delta_ibs"
                    cons_scores = df_cons[score_col].values
                    if not np.all(np.isfinite(cons_scores)):
                        print(f"  [FAIL] Cột {score_col} trong mri_pfi_consensus.csv chứa NaN hoặc Inf!")
                        mri_selection_pass = False
                    elif (np.diff(cons_scores) > 1e-12).any():
                        bad_cons = np.where(np.diff(cons_scores) > 1e-12)[0]
                        print(f"  [FAIL] Thứ tự rank trong mri_pfi_consensus.csv không khớp thứ tự giảm dần của {score_col} (tại {bad_cons[:3]})!")
                        mri_selection_pass = False
                    else:
                        # Kiểm tra điểm số của từng biến khớp chính xác trung bình cộng qua 5 outer folds
                        cons_mismatch = False
                        for _, r in df_cons.iterrows():
                            f_name = r["feature"]
                            exp_val = recomp_cons_series[f_name]
                            act_val = float(r[score_col])
                            if not np.isclose(act_val, exp_val, atol=1e-12):
                                print(f"  [FAIL] Điểm consensus của {f_name} không khớp trung bình 5 folds: {act_val} vs {exp_val}")
                                cons_mismatch = True
                                break
                        if cons_mismatch:
                            mri_selection_pass = False
                        elif cons_panel != df_cons["feature"].tolist()[:exp_med_k]:
                            print(f"  [FAIL] consensus_selected_mri ({cons_panel}) không khớp Top-{exp_med_k} trong mri_pfi_consensus.csv!")
                            mri_selection_pass = False

                if cons_panel != exp_cons_panel or len(cons_panel) != len(set(cons_panel)) or not set(cons_panel).issubset(whitelist_set):
                    print(f"  [FAIL] consensus_selected_mri ({cons_panel}) không khớp Top-{exp_med_k} Consensus PFI ({exp_cons_panel})!")
                    mri_selection_pass = False
                recomp_union.update(cons_panel)

                if schema_manifest is not None:
                    if schema_manifest.get("consensus_panel") != cons_panel:
                        print("  [FAIL] consensus_panel trong schema manifest không khớp với mri_1se_summary.json!")
                        mri_selection_pass = False
                    if schema_manifest.get("union_mri_features") != sorted(list(recomp_union)):
                        print("  [FAIL] union_mri_features trong schema manifest không khớp hợp (Union) các panel MRI!")
                        mri_selection_pass = False
                    exp_full_cols = (
                        schema_manifest.get("id_and_target_cols", [])
                        + (required_clinical_core if required_clinical_core else [])
                        + sorted(list(recomp_union))
                    )
                    if schema_manifest.get("column_names") != exp_full_cols or schema_manifest.get("total_columns") != len(exp_full_cols):
                        print("  [FAIL] Danh sách column_names trong schema manifest không khớp (8 ID/Target + Clinical Core + Union MRI)!")
                        mri_selection_pass = False

            if mri_selection_pass:
                print(
                    f"  [MRI Selection & 1-SE Audit] PASS: Chữ ký SHA-256 khớp 40 inner files, tái tính đúng 100% mean/SE/threshold/K* "
                    f"trên 5 folds và đồng bộ tuyệt đối với Schema ({len(recomp_union)} biến Union MRI)!"
                )
        except Exception as e:
            print(f"  [FAIL] Lỗi khi kiểm định kết quả tuyển chọn MRI: {e}")
            mri_selection_pass = False

    # 2. Tải Clean Cohort để thực hiện đối chiếu dòng
    if not CLEAN_COHORT_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy clean cohort tại: {CLEAN_COHORT_PATH}")
    clean_cohort_df = pd.read_csv(CLEAN_COHORT_PATH)
    clean_df_indexed = clean_cohort_df.set_index(["NACCID", "LANDMARK_DATE"])
    clean_cohort_keys = set(zip(clean_cohort_df["NACCID"], clean_cohort_df["LANDMARK_DATE"]))
    clean_cohort_pts = set(clean_cohort_df["NACCID"])

    if len(clean_cohort_keys) != len(clean_cohort_df):
        print("  [FAIL] Clean cohort đầu vào có khóa trùng lặp!")
        key_unique_pass = False

    # 2a. Kiểm tra tính hợp lệ thời gian MRI và đối chiếu chuẩn hóa ICV từ dữ liệu nguồn RAW
    if not check_mri_temporal_validity(clean_cohort_df, "Clean Cohort"):
        mri_window_pass = False

    raw_cohort_path = resolve_raw_cohort_path()
    if raw_cohort_path.exists():
        icv_audit_pass = verify_icv_normalization_from_raw(clean_cohort_df, raw_cohort_path)
        icv_status_str = "PASSED" if icv_audit_pass else "FAILED"
        icv_summary_str = "VERIFIED_VALID" if icv_audit_pass else "FAILED"
    else:
        if allow_missing_raw:
            icv_audit_pass = False  # Tuyệt đối không dùng True cho kiểm tra chưa chạy
            icv_status_str = "SKIPPED"
            icv_summary_str = "SKIPPED_SOURCE_ABSENT"
            print(
                f"  [RAW DATA NOTICE]: Không tìm thấy tệp nguồn raw tại {raw_cohort_path}.\n"
                f"  -> Chế độ --allow-missing-raw: Đánh dấu hạng mục raw ICV là SKIPPED và ghi chứng chỉ thử nghiệm riêng vào: {TEST_CERTIFICATE_PATH.name}."
            )
        else:
            icv_audit_pass = False
            icv_status_str = "FAILED"
            icv_summary_str = "FAILED"
            print(f"  [SKIP/FAIL] Không tìm thấy tệp dữ liệu nguồn tại: {raw_cohort_path}")
            print("  => Để chạy kiểm thử mã nguồn trên tập tiền xử lý: truyền cờ --allow-missing-raw hoặc đặt DYNAMIC_MRI_ALLOW_MISSING_RAW=1.")

    datasets = [
        ("nested_folds_dynamic_mri_selected", expected_selected_cols, expected_selected_names),
        ("nested_folds_dynamic_mri", 192, None),
    ]

    total_files_checked = 0

    for ds_name, exp_cols, exp_names in datasets:
        ds_dir = BASE_DIR / "data" / ds_name
        print(f"\n[Kiểm tra Dataset] {ds_name} (Kỳ vọng: {exp_cols} cột x 50 fold files + 2 Holdouts)")
        if not ds_dir.exists():
            print(f"  [FAIL] Không tìm thấy thư mục: {ds_dir}")
            schema_pass = False
            continue

        dev_keys_by_outer = []
        dev_pts_by_outer = []
        outer_val_keys_list = []
        outer_val_pts_list = []

        # Kiểm tra 5 Outer Folds x 10 files = 50 files
        for outer in range(1, OUTER_SPLITS + 1):
            outer_dir = ds_dir / f"outer_fold_{outer}"
            tr_f = outer_dir / "outer_train.csv"
            va_f = outer_dir / "outer_val.csv"

            if not tr_f.exists() or not va_f.exists():
                print(f"  [FAIL] Outer fold {outer} thiếu outer_train.csv hoặc outer_val.csv")
                schema_pass = False
                continue

            df_tr = pd.read_csv(tr_f)
            df_va = pd.read_csv(va_f)
            total_files_checked += 2

            # Khóa duy nhất (NACCID, LANDMARK_DATE)
            k_tr_ok, tr_keys = check_key_uniqueness(df_tr, f"Outer {outer} Train")
            k_va_ok, va_keys = check_key_uniqueness(df_va, f"Outer {outer} Val")
            if not (k_tr_ok and k_va_ok):
                key_unique_pass = False

            # Bệnh nhân
            tr_ids = set(df_tr["NACCID"])
            va_ids = set(df_va["NACCID"])

            # Lưu DEV của fold này để kiểm tra tính nhất quán (Condition 1)
            outer_dev_keys = tr_keys | va_keys
            outer_dev_pts = tr_ids | va_ids
            dev_keys_by_outer.append(outer_dev_keys)
            dev_pts_by_outer.append(outer_dev_pts)

            outer_val_keys_list.extend(list(va_keys))
            outer_val_pts_list.extend(list(va_ids))

            # A. Kiểm tra số cột và tên cột chính xác theo schema, đồng thời kiểm tra trực tiếp Clinical Core và MRI Panel
            for split_lbl, df_sub in [("Train", df_tr), ("Val", df_va)]:
                if exp_cols is None or df_sub.shape[1] != exp_cols:
                    print(f"  [FAIL] Sai số cột Outer Fold {outer} {split_lbl}: {df_sub.shape[1]} (Kỳ vọng: {exp_cols})")
                    schema_pass = False
                if exp_names is not None and list(df_sub.columns) != exp_names:
                    print(f"  [FAIL] Tên/Thứ tự cột không khớp Schema tại Outer Fold {outer} {split_lbl}!")
                    schema_pass = False
                if required_clinical_core is None or not set(required_clinical_core).issubset(df_sub.columns):
                    print(f"  [FAIL] Thiếu biến lâm sàng bắt buộc từ clean_clinical_core_manifest tại Outer Fold {outer} {split_lbl}!")
                    schema_pass = False
                    provenance_clinical_pass = False
                if ds_name == "nested_folds_dynamic_mri_selected" and schema_manifest is not None:
                    fold_panel = schema_manifest.get("per_fold_panels", {}).get(f"outer_fold_{outer}", [])
                    if not set(fold_panel).issubset(df_sub.columns):
                        print(f"  [FAIL] Thiếu biến MRI của panel fold {outer} trong CSV Outer Fold {outer} {split_lbl}!")
                        schema_pass = False
                        mri_selection_pass = False

            # B. Zero Patient Overlap & Zero Key Overlap Outer
            overlap_outer_pts = tr_ids.intersection(va_ids)
            overlap_outer_keys = tr_keys.intersection(va_keys)
            if len(overlap_outer_pts) > 0:
                print(f"  [FAIL] Rò rỉ {len(overlap_outer_pts)} bệnh nhân tại Outer Fold {outer}!")
                iso_pass = False
            if len(overlap_outer_keys) > 0:
                print(f"  [FAIL] Rò rỉ {len(overlap_outer_keys)} lượt khám tại Outer Fold {outer}!")
                partition_pass = False

            # C. Ràng buộc AFT, Invariants, Cửa sổ MRI và Đồng nhất TOÀN BỘ Cột (Outer Train & Val)
            for split_name, df_check in [("Train", df_tr), ("Val", df_va)]:
                lbl = f"Outer Fold {outer} {split_name}"
                if not check_survival_aft(df_check, lbl):
                    aft_pass = False
                if not check_clinical_invariants(df_check, lbl):
                    invariants_pass = False
                if not check_mri_temporal_validity(df_check, lbl):
                    mri_window_pass = False
                if not check_all_columns_identity(df_check, clean_df_indexed, lbl):
                    identity_pass = False

            # D. Kiểm tra 4 Inner Folds (Bao gồm AFT, Invariants, Row Conservation, Subset, Key Partitioning)
            inner_val_keys_in_outer = []
            inner_val_pts_in_outer = []

            for inner in range(1, INNER_SPLITS + 1):
                in_tr_f = outer_dir / f"inner_fold_{inner}_train.csv"
                in_va_f = outer_dir / f"inner_fold_{inner}_val.csv"

                if not in_tr_f.exists() or not in_va_f.exists():
                    print(f"  [FAIL] Thiếu inner fold {inner} tại Outer Fold {outer}")
                    schema_pass = False
                    continue

                df_in_tr = pd.read_csv(in_tr_f)
                df_in_va = pd.read_csv(in_va_f)
                total_files_checked += 2

                k_intr_ok, in_tr_keys = check_key_uniqueness(df_in_tr, f"Outer {outer} Inner {inner} Train")
                k_inva_ok, in_va_keys = check_key_uniqueness(df_in_va, f"Outer {outer} Inner {inner} Val")
                if not (k_intr_ok and k_inva_ok):
                    key_unique_pass = False

                in_tr_ids = set(df_in_tr["NACCID"])
                in_va_ids = set(df_in_va["NACCID"])

                inner_val_keys_in_outer.extend(list(in_va_keys))
                inner_val_pts_in_outer.extend(list(in_va_ids))

                # Số cột và tên cột inner
                for in_lbl, df_in_sub in [(f"Inner {inner} Train", df_in_tr), (f"Inner {inner} Val", df_in_va)]:
                    if exp_cols is None or df_in_sub.shape[1] != exp_cols:
                        print(f"  [FAIL] Sai số cột {in_lbl} (Outer {outer})")
                        schema_pass = False
                    if exp_names is not None and list(df_in_sub.columns) != exp_names:
                        print(f"  [FAIL] Tên/Thứ tự cột không khớp Schema tại {in_lbl} (Outer {outer})!")
                        schema_pass = False
                    if required_clinical_core is None or not set(required_clinical_core).issubset(df_in_sub.columns):
                        print(f"  [FAIL] Thiếu biến lâm sàng bắt buộc tại {in_lbl} (Outer {outer})!")
                        schema_pass = False
                        provenance_clinical_pass = False
                    if ds_name == "nested_folds_dynamic_mri_selected" and schema_manifest is not None:
                        fold_panel = schema_manifest.get("per_fold_panels", {}).get(f"outer_fold_{outer}", [])
                        if not set(fold_panel).issubset(df_in_sub.columns):
                            print(f"  [FAIL] Thiếu biến MRI của panel fold {outer} tại {in_lbl} (Outer {outer})!")
                            schema_pass = False
                            mri_selection_pass = False

                    # Kiểm tra AFT, Invariants, Cửa sổ MRI trên TOÀN BỘ Inner Files
                    lbl_in = f"Outer {outer} {in_lbl}"
                    if not check_survival_aft(df_in_sub, lbl_in):
                        aft_pass = False
                    if not check_clinical_invariants(df_in_sub, lbl_in):
                        invariants_pass = False
                    if not check_mri_temporal_validity(df_in_sub, lbl_in):
                        mri_window_pass = False
                    if not check_all_columns_identity(df_in_sub, clean_df_indexed, lbl_in):
                        identity_pass = False

                # Zero overlap inner (Bệnh nhân & Lượt khám)
                overlap_inner_pts = in_tr_ids.intersection(in_va_ids)
                overlap_inner_keys = in_tr_keys.intersection(in_va_keys)
                if len(overlap_inner_pts) > 0:
                    print(f"  [FAIL] Rò rỉ {len(overlap_inner_pts)} bệnh nhân tại Inner Fold {inner} (Outer {outer})!")
                    iso_pass = False
                if len(overlap_inner_keys) > 0:
                    print(f"  [FAIL] Rò rỉ {len(overlap_inner_keys)} lượt khám tại Inner Fold {inner} (Outer {outer})!")
                    partition_pass = False

                # Tính phân hoạch chính xác Inner Train + Inner Val == Outer Train
                if (in_tr_keys | in_va_keys) != tr_keys:
                    print(f"  [FAIL] Lỗi phân hoạch khóa Inner Train + Inner Val != Outer Train tại Outer {outer} Inner {inner}!")
                    partition_pass = False

                # Tính bảo toàn số dòng
                if len(df_in_tr) + len(df_in_va) != len(df_tr):
                    print(f"  [FAIL] Vi phạm bảo toàn dòng: InnerTrain({len(df_in_tr)}) + InnerVal({len(df_in_va)}) != OuterTrain({len(df_tr)})")
                    cons_pass = False

                # Inner IDs phải nằm trọn trong Outer Train IDs
                if not (in_tr_ids.issubset(tr_ids) and in_va_ids.issubset(tr_ids)):
                    print(f"  [FAIL] Inner bệnh nhân nằm ngoài Outer Train tại Outer {outer} Inner {inner}!")
                    subset_pass = False

            # ĐIỀU KIỆN 3 (PHẢN BIỆN): 4 Inner validations phải phủ trọn vẹn Outer Train ĐÚNG 1 LẦN DUY NHẤT
            cnt_in_k = Counter(inner_val_keys_in_outer)
            cnt_in_p = Counter(inner_val_pts_in_outer)
            if set(cnt_in_k.keys()) != tr_keys or not all(c == 1 for c in cnt_in_k.values()):
                print(f"  [FAIL] Lỗi bao phủ: 4 Inner validations không phủ lượt khám Outer Train đúng 1 lần tại Outer {outer}!")
                inner_val_single_coverage_pass = False
                partition_pass = False
            if set(cnt_in_p.keys()) != tr_ids or not all(c == 1 for c in cnt_in_p.values()):
                print(f"  [FAIL] Lỗi bao phủ: 4 Inner validations không phủ bệnh nhân Outer Train đúng 1 lần tại Outer {outer}!")
                inner_val_single_coverage_pass = False
                partition_pass = False

        # ĐIỀU KIỆN 1 (PHẢN BIỆN): DEV phải hoàn toàn cố định giống hệt nhau qua cả 5 outer folds
        dev_keys_fixed = dev_keys_by_outer[0]
        dev_patients_fixed = dev_pts_by_outer[0]
        for f_idx, (f_k, f_p) in enumerate(zip(dev_keys_by_outer[1:], dev_pts_by_outer[1:]), 2):
            if f_k != dev_keys_fixed:
                print(f"  [FAIL] Outer fold {f_idx} có tập lượt khám DEV không khớp Outer fold 1!")
                dev_consistent_pass = False
                partition_pass = False
            if f_p != dev_patients_fixed:
                print(f"  [FAIL] Outer fold {f_idx} có tập bệnh nhân DEV không khớp Outer fold 1!")
                dev_consistent_pass = False
                partition_pass = False

        if dev_consistent_pass:
            print(f"  [DEV Set Consistency] PASS: Cả 5 Outer Folds dùng chung tập DEV cố định ({len(dev_patients_fixed)} BN, {len(dev_keys_fixed)} lượt khám) 100%!")

        # ĐIỀU KIỆN 2 (PHẢN BIỆN): 5 Outer validations phải phủ trọn vẹn tập DEV ĐÚNG 1 LẦN DUY NHẤT
        cnt_out_k = Counter(outer_val_keys_list)
        cnt_out_p = Counter(outer_val_pts_list)
        if set(cnt_out_k.keys()) != dev_keys_fixed or not all(c == 1 for c in cnt_out_k.values()):
            print("  [FAIL] Lỗi bao phủ: 5 Outer validations không phủ lượt khám DEV đúng 1 lần duy nhất!")
            outer_val_single_coverage_pass = False
            partition_pass = False
        if set(cnt_out_p.keys()) != dev_patients_fixed or not all(c == 1 for c in cnt_out_p.values()):
            print("  [FAIL] Lỗi bao phủ: 5 Outer validations không phủ bệnh nhân DEV đúng 1 lần duy nhất!")
            outer_val_single_coverage_pass = False
            partition_pass = False

        if outer_val_single_coverage_pass:
            print(f"  [Outer Val Single-Coverage] PASS: 5 Outer validations phủ trọn vẹn DEV đúng 1 lần duy nhất (Zero Re-validation)!")

        # Kiểm tra Holdout Files (dynamic_mri_val.csv và dynamic_mri_test.csv)
        val_holdout_f = ds_dir / "holdouts" / "dynamic_mri_val.csv"
        test_holdout_f = ds_dir / "holdouts" / "dynamic_mri_test.csv"

        if not val_holdout_f.exists() or not test_holdout_f.exists():
            print(f"  [FAIL] Thiếu tệp holdouts tại {ds_dir / 'holdouts'}")
            schema_pass = False
            continue

        df_h_val = pd.read_csv(val_holdout_f)
        df_h_test = pd.read_csv(test_holdout_f)
        total_files_checked += 2

        k_val_ok, val_h_keys = check_key_uniqueness(df_h_val, "Val Holdout")
        k_test_ok, test_h_keys = check_key_uniqueness(df_h_test, "Test Holdout")
        if not (k_val_ok and k_test_ok):
            key_unique_pass = False

        val_h_ids = set(df_h_val["NACCID"])
        test_h_ids = set(df_h_test["NACCID"])

        for split_name, df_h in [("Val_Holdout", df_h_val), ("Test_Holdout", df_h_test)]:
            if exp_cols is None or df_h.shape[1] != exp_cols:
                print(f"  [FAIL] Sai số cột Holdout {ds_name} {split_name}: {df_h.shape[1]} (Kỳ vọng: {exp_cols})")
                schema_pass = False
            if exp_names is not None and list(df_h.columns) != exp_names:
                print(f"  [FAIL] Tên/Thứ tự cột không khớp Schema tại Holdout {ds_name} {split_name}!")
                schema_pass = False
            if required_clinical_core is None or not set(required_clinical_core).issubset(df_h.columns):
                print(f"  [FAIL] Thiếu biến lâm sàng bắt buộc tại Holdout {ds_name} {split_name}!")
                schema_pass = False
                provenance_clinical_pass = False
            if ds_name == "nested_folds_dynamic_mri_selected" and schema_manifest is not None:
                cons_p = schema_manifest.get("consensus_panel", [])
                if not set(cons_p).issubset(df_h.columns):
                    print(f"  [FAIL] Thiếu biến MRI của consensus panel tại Holdout {ds_name} {split_name}!")
                    schema_pass = False
                    mri_selection_pass = False

            lbl_h = f"Holdout {ds_name} {split_name}"
            if not check_survival_aft(df_h, lbl_h):
                aft_pass = False
            if not check_clinical_invariants(df_h, lbl_h):
                invariants_pass = False
            if not check_mri_temporal_validity(df_h, lbl_h):
                mri_window_pass = False
            if not check_all_columns_identity(df_h, clean_df_indexed, lbl_h):
                identity_pass = False

        # Phân hoạch 3-way cấp bệnh nhân
        overlap_dev_val_pts = dev_patients_fixed.intersection(val_h_ids)
        overlap_dev_test_pts = dev_patients_fixed.intersection(test_h_ids)
        overlap_val_test_pts = val_h_ids.intersection(test_h_ids)

        if len(overlap_dev_val_pts) > 0 or len(overlap_dev_test_pts) > 0 or len(overlap_val_test_pts) > 0:
            print(f"  [FAIL] Rò rỉ bệnh nhân 3-way Holdout! DEV-VAL={len(overlap_dev_val_pts)}, DEV-TEST={len(overlap_dev_test_pts)}, VAL-TEST={len(overlap_val_test_pts)}")
            iso_pass = False
        else:
            print(f"  [3-Way Patient Isolation] PASS: DEV ({len(dev_patients_fixed)} BN), VAL ({len(val_h_ids)} BN), TEST ({len(test_h_ids)} BN) hoàn toàn độc lập 100%!")

        # Phân hoạch 3-way cấp lượt khám (Composite Keys)
        overlap_dev_val_k = dev_keys_fixed.intersection(val_h_keys)
        overlap_dev_test_k = dev_keys_fixed.intersection(test_h_keys)
        overlap_val_test_k = val_h_keys.intersection(test_h_keys)

        if len(overlap_dev_val_k) > 0 or len(overlap_dev_test_k) > 0 or len(overlap_val_test_k) > 0:
            print(f"  [FAIL] Rò rỉ lượt khám 3-way Holdout! DEV-VAL={len(overlap_dev_val_k)}, DEV-TEST={len(overlap_dev_test_k)}, VAL-TEST={len(overlap_val_test_k)}")
            partition_pass = False

        total_ds_keys = dev_keys_fixed | val_h_keys | test_h_keys
        total_ds_pts = dev_patients_fixed | val_h_ids | test_h_ids
        if total_ds_keys != clean_cohort_keys or len(total_ds_keys) != 724:
            print(f"  [FAIL] Tập hợp lượt khám DEV + VAL + TEST ({len(total_ds_keys)}) không khớp chính xác 724 ca của clean cohort!")
            holdout_partition_pass = False
            partition_pass = False
        if total_ds_pts != clean_cohort_pts or len(total_ds_pts) != 639:
            print(f"  [FAIL] Tập hợp bệnh nhân DEV + VAL + TEST ({len(total_ds_pts)}) không khớp chính xác 639 BN của clean cohort!")
            holdout_partition_pass = False
            partition_pass = False

        if holdout_partition_pass:
            print(f"  [Cohort Exact Partitioning] PASS: DEV ({len(dev_keys_fixed)} ca) + VAL ({len(val_h_keys)} ca) + TEST ({len(test_h_keys)} ca) = {len(total_ds_keys)}/724 ca trọn vẹn 100%!")

        print(f"  [OK] Dataset {ds_name}: Đã kiểm định toàn bộ 50 fold files + 2 holdout files thành công.")

    # 2b. ĐỐI CHIẾU CHÉO TỪNG CẶP TỆP GIỮA BỘ RAW VÀ BỘ SELECTED (PAIRWISE RAW VS SELECTED ALIGNMENT)
    print("\n" + "─" * 85)
    print("[Kiểm tra Đối chiếu Chéo] nested_folds_dynamic_mri (Raw) vs nested_folds_dynamic_mri_selected (Selected)")
    print("─" * 85)
    raw_dir = BASE_DIR / "data" / "nested_folds_dynamic_mri"
    sel_dir = BASE_DIR / "data" / "nested_folds_dynamic_mri_selected"

    pairwise_alignment_pass = True
    pairs_checked = 0

    if not raw_dir.exists() or not sel_dir.exists():
        print("  [FAIL] Một trong hai thư mục raw hoặc selected không tồn tại!")
        pairwise_alignment_pass = False
    else:
        for raw_csv in sorted(raw_dir.rglob("*.csv")):
            rel_file = raw_csv.relative_to(raw_dir)
            sel_csv = sel_dir / rel_file
            if not sel_csv.exists():
                print(f"  [FAIL] Tệp {rel_file} có trong raw nhưng thiếu trong selected!")
                pairwise_alignment_pass = False
                continue

            raw_df = pd.read_csv(raw_csv)
            sel_df = pd.read_csv(sel_csv)
            pairs_checked += 1

            raw_keys = set(zip(raw_df["NACCID"], raw_df["LANDMARK_DATE"]))
            sel_keys = set(zip(sel_df["NACCID"], sel_df["LANDMARK_DATE"]))
            if raw_keys != sel_keys:
                print(f"  [FAIL] Lệch phân hoạch khóa tại {rel_file}: Raw ({len(raw_keys)}) != Selected ({len(sel_keys)})!")
                pairwise_alignment_pass = False
                continue

            # Đối chiếu từng dòng trên 100% cột chung giữa raw và selected
            common_cols = [c for c in sel_df.columns if c in raw_df.columns and c not in ["NACCID", "LANDMARK_DATE"]]
            raw_indexed = raw_df.set_index(["NACCID", "LANDMARK_DATE"])[common_cols]
            sel_indexed = sel_df.set_index(["NACCID", "LANDMARK_DATE"])[common_cols]
            raw_aligned = raw_indexed.loc[sel_indexed.index]

            for col in common_cols:
                rv = raw_aligned[col].to_numpy()
                sv = sel_indexed[col].to_numpy()

                # Kiểm tra vị trí NaN phải khớp nhau tuyệt đối (tránh một bên NaN, một bên có giá trị)
                nan_mism = pd.isna(rv) != pd.isna(sv)
                if np.any(nan_mism):
                    print(f"  [FAIL] Sai lệch vị trí NaN cột {col} tại {rel_file}!")
                    pairwise_alignment_pass = False

                valid = ~pd.isna(rv) & ~pd.isna(sv)
                if np.any(valid):
                    if rv.dtype.kind in "biufc":
                        mism = ~np.isclose(rv[valid].astype(float), sv[valid].astype(float), rtol=0.0, atol=1e-12, equal_nan=True)
                        if np.any(mism):
                            print(f"  [FAIL] Sai lệch giá trị số cột {col} tại {rel_file}!")
                            pairwise_alignment_pass = False
                    else:
                        mism = (rv[valid] != sv[valid])
                        if np.any(mism):
                            print(f"  [FAIL] Sai lệch giá trị đối tượng cột {col} tại {rel_file}!")
                            pairwise_alignment_pass = False

        if pairwise_alignment_pass and pairs_checked == 52:
            print(f"  [Pairwise Raw-Selected Alignment] PASS: Khớp chính xác 100% khóa và giá trị qua toàn bộ {pairs_checked}/52 cặp tệp CSV!")
        elif pairs_checked != 52:
            print(f"  [FAIL] Chỉ kiểm tra được {pairs_checked}/52 cặp tệp CSV!")
            pairwise_alignment_pass = False

    # 3. Tính mã băm SHA-256 cho toàn bộ 104 CSV và các tệp JSON/CSV manifest trong audit/
    file_hashes = {}
    for ds_name, _, _ in datasets:
        ds_dir = BASE_DIR / "data" / ds_name
        if ds_dir.exists():
            for p in sorted(ds_dir.rglob("*.csv")):
                rel_path = str(p.relative_to(BASE_DIR)).replace("\\", "/")
                file_hashes[rel_path] = sha256_file(p)

    artifact_hashes = {}
    for art_p in [CLINICAL_MANIFEST_PATH, SCHEMA_PATH, MRI_SUMMARY_PATH, MRI_MANIFEST_PATH, MRI_RANKS_CSV_PATH, MRI_CONSENSUS_CSV_PATH]:
        if art_p.exists():
            rel_art = str(art_p.relative_to(BASE_DIR)).replace("\\", "/")
            artifact_hashes[rel_art] = sha256_file(art_p)

    structural_pass = (
        provenance_clinical_pass and mri_selection_pass and schema_pass and iso_pass and key_unique_pass and dev_consistent_pass and
        outer_val_single_coverage_pass and inner_val_single_coverage_pass and
        holdout_partition_pass and partition_pass and subset_pass and cons_pass and
        aft_pass and invariants_pass and identity_pass and pairwise_alignment_pass and
        mri_window_pass
    )
    if allow_missing_raw:
        target_cert_file = TEST_CERTIFICATE_PATH
        overall_status = "PARTIAL_TEST_ONLY" if structural_pass else "FAILED"
        all_pass = structural_pass
    else:
        target_cert_file = CERTIFICATE_PATH
        all_pass = structural_pass and icv_audit_pass
        overall_status = "PASSED" if all_pass else "FAILED"

    report = {
        "verification_status": overall_status,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_files_verified": len(file_hashes),
            "total_unique_hashes": len(set(file_hashes.values())),
            "clean_cohort_counts": {
                "patients": len(clean_cohort_pts),
                "visits": len(clean_cohort_keys)
            },
            "dev_cohort_counts": {
                "patients": len(dev_patients_fixed),
                "visits": len(dev_keys_fixed)
            },
            "val_holdout_counts": {
                "patients": len(val_h_ids),
                "visits": len(val_h_keys)
            },
            "test_holdout_counts": {
                "patients": len(test_h_ids),
                "visits": len(test_h_keys)
            },
            "cross_validation_coverage": {
                "outer_splits": OUTER_SPLITS,
                "inner_splits": INNER_SPLITS,
                "dev_fixed_across_all_outer_folds": dev_consistent_pass,
                "outer_val_single_coverage": outer_val_single_coverage_pass,
                "inner_val_single_coverage": inner_val_single_coverage_pass
            }
        },
        "checks": [
            {
                "name": "clinical_core_provenance",
                "status": "PASSED" if provenance_clinical_pass else "FAILED",
                "description": "Nguồn gốc bộ lâm sàng sạch: Tuyển chọn độc lập trên DEV_clean (loại trừ 100% bệnh nhân MRI, Zero Leakage) và đồng bộ với schema"
            },
            {
                "name": "schema_manifest_validation",
                "status": "PASSED" if schema_pass else "FAILED",
                "description": f"Bắt buộc nạp và khớp chính xác {expected_selected_cols} cột và thứ tự schema manifest"
            },
            {
                "name": "3_way_patient_isolation",
                "status": "PASSED" if iso_pass else "FAILED",
                "description": "Cách ly tuyệt đối 0% rò rỉ bệnh nhân giữa DEV, VAL, TEST"
            },
            {
                "name": "composite_key_uniqueness",
                "status": "PASSED" if key_unique_pass else "FAILED",
                "description": "Khóa phức hợp (NACCID, LANDMARK_DATE) không trùng lặp trong bất kỳ file nào"
            },
            {
                "name": "dev_consistency_across_outer_folds",
                "status": "PASSED" if dev_consistent_pass else "FAILED",
                "description": "Tập DEV (bệnh nhân và lượt khám) cố định 100% giống nhau qua cả 5 outer folds"
            },
            {
                "name": "outer_validation_single_coverage",
                "status": "PASSED" if outer_val_single_coverage_pass else "FAILED",
                "description": "5 outer validations phân hoạch trọn vẹn và phủ tập DEV đúng 1 lần duy nhất"
            },
            {
                "name": "inner_validation_single_coverage",
                "status": "PASSED" if inner_val_single_coverage_pass else "FAILED",
                "description": "4 inner validations phân hoạch trọn vẹn và phủ Outer Train đúng 1 lần duy nhất trên từng outer fold"
            },
            {
                "name": "holdouts_exact_partition",
                "status": "PASSED" if holdout_partition_pass else "FAILED",
                "description": "DEV + VAL + TEST phân hoạch trọn vẹn 724 lượt khám / 639 bệnh nhân của clean cohort"
            },
            {
                "name": "row_conservation_inner_outer",
                "status": "PASSED" if cons_pass else "FAILED",
                "description": "len(inner_train) + len(inner_val) == len(outer_train)"
            },
            {
                "name": "survival_bounds_aft_convention",
                "status": "PASSED" if aft_pass else "FAILED",
                "description": "Quy ước AFT hình thức: event 0 có right_days=+inf; event 1 có right_days hữu hạn >= left_days"
            },
            {
                "name": "clinical_invariants_protected",
                "status": "PASSED" if invariants_pass else "FAILED",
                "description": "Bảo tồn giá trị years_since_MCI >= 0, nhị phân in {0, 1, NaN}, num_previous_visits nguyên"
            },
            {
                "name": "row_level_identity_all_columns",
                "status": "PASSED" if identity_pass else "FAILED",
                "description": "Đối chiếu từng dòng trên 100% cột chung với clean cohort khớp chính xác (dung sai atol=1e-12)"
            },
            {
                "name": "raw_selected_pairwise_alignment",
                "status": "PASSED" if pairwise_alignment_pass else "FAILED",
                "description": "Đối chiếu chéo 52 cặp tệp giữa Raw và Selected: Khớp 100% khóa phức hợp và giá trị các cột chung"
            },
            {
                "name": "mri_temporal_window_protocol",
                "status": "PASSED" if mri_window_pass else "FAILED",
                "description": "Xác minh 100% tệp tuân thủ cửa sổ thời gian MRI protocol: MRI_DATE <= LANDMARK_DATE và 0 <= gap_days <= 365"
            },
            {
                "name": "mri_selection_and_1se_provenance",
                "status": "PASSED" if mri_selection_pass else "FAILED",
                "description": "Kiểm định mri_1se_summary.json & manifest: Khớp SHA-256 40 inner files, tái tính đúng mean/SE/threshold/K* và đồng bộ schema"
            },
            {
                "name": "raw_icv_normalization_independent_audit",
                "status": icv_status_str,
                "description": (
                    "Đối chiếu độc lập với dữ liệu gốc: 71 thể tích khớp ROI_raw/ICV*1000, 62 độ dày giữ nguyên mm, NACCICV và toàn bộ cột lâm sàng/đích bảo toàn 100%"
                    if icv_status_str == "PASSED" else
                    (
                        "BỎ QUA DO THIẾU TỆP NGUỒN RAW: Chưa thực hiện đối chiếu 71 thể tích FreeSurfer/ICV, 62 độ dày và bảo tồn cột lâm sàng/đích. "
                        "Chỉ phục vụ kiểm thử mã nguồn, KHÔNG CÓ GIÁ TRỊ NGHIỆM THU CHÍNH THỨC."
                        if icv_status_str == "SKIPPED" else
                        "THẤT BẠI: Không tìm thấy tệp nguồn raw hoặc phát hiện sai lệch chuẩn hóa ICV."
                    )
                )
            }
        ],
        "checks_summary": {
            "clinical_core_provenance": "VERIFIED_ZERO_LEAKAGE" if provenance_clinical_pass else "FAILED",
            "mri_selection_and_1se_provenance": "VERIFIED_1SE_AND_HASHES" if mri_selection_pass else "FAILED",
            "schema_manifest_validation": "VERIFIED_VALID" if schema_pass else "FAILED",
            "3_way_patient_isolation": "VERIFIED_ZERO_LEAKAGE" if iso_pass else "FAILED",
            "composite_key_uniqueness": "VERIFIED_UNIQUE" if key_unique_pass else "FAILED",
            "dev_consistency_across_outer_folds": "VERIFIED_IDENTICAL_DEV" if dev_consistent_pass else "FAILED",
            "outer_validation_single_coverage": "VERIFIED_SINGLE_COVERAGE" if outer_val_single_coverage_pass else "FAILED",
            "inner_validation_single_coverage": "VERIFIED_SINGLE_COVERAGE" if inner_val_single_coverage_pass else "FAILED",
            "holdouts_exact_partition": "VERIFIED_EXACT_PARTITION" if holdout_partition_pass else "FAILED",
            "nested_inner_subset_invariance": "VERIFIED_VALID" if subset_pass else "FAILED",
            "row_conservation_inner_outer": "VERIFIED_VALID" if cons_pass else "FAILED",
            "survival_bounds_aft_convention": "VERIFIED_VALID" if aft_pass else "FAILED",
            "clinical_invariants_protected": "VERIFIED_VALID" if invariants_pass else "FAILED",
            "row_level_identity_all_columns": "VERIFIED_IDENTICAL_TOL_1E_12" if identity_pass else "FAILED",
            "raw_selected_pairwise_alignment": "VERIFIED_MATCHED_52_PAIRS" if pairwise_alignment_pass else "FAILED",
            "mri_temporal_window_protocol": "VERIFIED_VALID" if mri_window_pass else "FAILED",
            "raw_icv_normalization_independent_audit": icv_summary_str,
            "datasets_verified": [d[0] for d in datasets]
        },
        "artifact_sha256_manifest": artifact_hashes,
        "sha256_manifest": file_hashes
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with open(target_cert_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 85)
    if allow_missing_raw:
        if structural_pass:
            print("BIÊN BẢN KIỂM THỬ MÃ NGUỒN (TEST ONLY): ĐẠT 16/16 HẠNG MỤC CẤU TRÚC (Raw ICV: SKIPPED)")
            print(f"  - Chi tiết biên bản kiểm thử đã lưu tại: {target_cert_file.resolve()}")
            print(f"  - [CẢNH BÁO]: Trạng thái là {overall_status}. Chứng chỉ này KHÔNG DÙNG ĐƯỢC để chạy chính thức.")
        else:
            print("BIÊN BẢN KIỂM THỬ MÃ NGUỒN (TEST ONLY): KHÔNG ĐẠT (Có kiểm tra cấu trúc thất bại)")
    else:
        if all_pass:
            print("BIÊN BẢN KIỂM ĐỊNH TOÀN DIỆN CHÍNH THỨC: ĐẠT (TẤT CẢ 17 RÀNG BUỘC ĐÃ ĐƯỢC XÁC THỰC)")
            print(f"  - Tổng số tệp CSV kiểm định: {len(file_hashes)} tệp")
            print(f"  - Chi tiết biên bản chính thức đã lưu tại: {target_cert_file.resolve()}")
        else:
            print("BIÊN BẢN KIỂM ĐỊNH TOÀN DIỆN CHÍNH THỨC: KHÔNG ĐẠT (Có kiểm tra thất bại)")
            print(f"  - Clinical provenance pass: {provenance_clinical_pass}")
            print(f"  - MRI selection & 1-SE pass: {mri_selection_pass}")
            print(f"  - Schema pass: {schema_pass}")
            print(f"  - Patient isolation pass: {iso_pass}")
            print(f"  - Key uniqueness pass: {key_unique_pass}")
            print(f"  - DEV consistency pass: {dev_consistent_pass}")
            print(f"  - Outer val single coverage pass: {outer_val_single_coverage_pass}")
            print(f"  - Inner val single coverage pass: {inner_val_single_coverage_pass}")
            print(f"  - Holdouts partition pass: {holdout_partition_pass}")
            print(f"  - Inner subset pass: {subset_pass}")
            print(f"  - Row conservation pass: {cons_pass}")
            print(f"  - Survival AFT convention pass: {aft_pass}")
            print(f"  - Clinical invariants pass: {invariants_pass}")
            print(f"  - Row identity (all columns) pass: {identity_pass}")
            print(f"  - Raw-selected pairwise pass: {pairwise_alignment_pass}")
            print(f"  - MRI temporal window pass: {mri_window_pass}")
            print(f"  - Raw ICV audit pass: {icv_audit_pass}")
    print("=" * 85 + "\n")
    return all_pass


def verify_all_mri_folds(allow_missing_raw: bool = False):
    if not allow_missing_raw:
        allow_missing_raw = (
            "--allow-missing-raw" in sys.argv
            or os.environ.get("DYNAMIC_MRI_ALLOW_MISSING_RAW") == "1"
        )

    target_cert = TEST_CERTIFICATE_PATH if allow_missing_raw else CERTIFICATE_PATH

    print("=" * 85)
    print("MÔ-ĐUN 4: KIỂM ĐỊNH TOÀN DIỆN CẤU TRÚC & TÍNH TOÀN VẸN Y SINH (DYNAMIC MRI)")
    if allow_missing_raw:
        print("  [CHẾ ĐỘ KIỂM THỬ MÃ NGUỒN]: Cho phép bỏ qua kiểm tra raw (kết quả lưu riêng tại test certificate).")
    print("=" * 85)

    # Quản lý vòng đời Certificate: Khởi tạo RUNNING cho chứng chỉ tương ứng
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with open(target_cert, "w", encoding="utf-8") as f:
        json.dump({
            "verification_status": "RUNNING",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "message": "Kiểm định đang diễn ra hoặc đã bị gián đoạn trước khi hoàn tất."
        }, f, indent=2, ensure_ascii=False)

    try:
        all_pass = _execute_verification_logic(allow_missing_raw=allow_missing_raw)
        return all_pass
    except Exception as e:
        with open(target_cert, "w", encoding="utf-8") as f:
            json.dump({
                "verification_status": "FAILED",
                "error_type": type(e).__name__,
                "error_message": str(e),
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "traceback": traceback.format_exc(),
            }, f, indent=2, ensure_ascii=False)
        print(f"\n[CRITICAL ERROR] Kiểm định phát sinh ngoại lệ không mong muốn: {e}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    allow_missing = "--allow-missing-raw" in sys.argv or os.environ.get("DYNAMIC_MRI_ALLOW_MISSING_RAW") == "1"
    success = verify_all_mri_folds(allow_missing_raw=allow_missing)
    if not success:
        sys.exit(1)
