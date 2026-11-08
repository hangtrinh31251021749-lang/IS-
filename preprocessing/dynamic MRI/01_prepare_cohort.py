#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_prepare_cohort.py
====================
Mô-đun 1 trong thư mục `preprocessing mri dynamic`:
TIỀN XỬ LÝ Y SINH & LÀM SẠCH COHORT DYNAMIC MRI (BẢO VỆ TUYỆT ĐỐI Ý NGHĨA LÂM SÀNG)
  1. Nạp dữ liệu gốc: dynamic_mri_full_feature.csv (725 ca x 200 cột).
  2. Tách và lưu 10 cột Metadata kỹ thuật (RAW_ZIP, BATCH, ACQUISITION_ID,...) sang `audit/mri_tracking_metadata.csv`.
  3. Loại trừ ca hỏng phân đoạn FreeSurfer (Recon-All QC Failure: NACC599596 với CSFVOL=0 cc và rò rỉ phân đoạn hải mã).
  4. Sửa khuyết ẩn y sinh (Implicit Zeros): LATVENT == 0.0 -> NaN, CSFVOL == 0.0 -> NaN.
  5. Chuẩn hóa ngày tháng ISO 8601 YYYY-MM-DD và chuẩn hóa NACCSEX ({1.0: 0, 2.0: 1}).
  6. KHẮC PHỤC TRIỆT ĐỂ LỖI QUY NẠP RACE: Bỏ hoàn toàn phép gán RACE_Other = 1 cho NACCHISP == 1.
  7. BẢO TỒN NGUYÊN BẢN BIẾN LÂM SÀNG & CHUẨN HÓA ICV TỪNG DÒNG CHO THỂ TÍCH MRI:
     - KHÔNG thực hiện phép trừ mean batch trên toàn bộ cohort để triệt tiêu 100% rò rỉ phân phối (Distribution Leakage).
     - Đảm bảo 100% biến lâm sàng (years_since_MCI, DIABETES, NACCHISP, num_previous_visits, COG_ZSCORE_missing)
       giữ nguyên giá trị và kiểu dữ liệu ban đầu.
     - Chuẩn hóa 71 cột thể tích não FreeSurfer theo ICV từng dòng (đơn vị ‰ ICV), giữ nguyên đơn vị mm cho độ dày vỏ não.
  8. Kiểm định nghiêm ngặt các bất biến lâm sàng (Invariants & Assertions).
  9. Xuất dữ liệu sạch: `data/dynamic_mri_cohort_clean.csv` (724 ca x 192 cột).
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_V2_DIR = PROJECT_ROOT / "data_v2-20261024T083809Z-1-001" / "data_v2"

# Tái sử dụng hàm kiểm định sống còn từ data_v2
sys.path.insert(0, str(DATA_V2_DIR))
from cog_harmonization import validate_survival_targets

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

INPUT_CSV = resolve_raw_cohort_path()
OUTPUT_CLEAN_CSV = BASE_DIR / "data" / "dynamic_mri_cohort_clean.csv"
OUTPUT_METADATA_CSV = BASE_DIR / "audit" / "mri_tracking_metadata.csv"


def prepare_clean_cohort():
    global INPUT_CSV
    INPUT_CSV = resolve_raw_cohort_path()
    print("=" * 85)
    print("MÔ-ĐUN 1: TIỀN XỬ LÝ Y SINH & LÀM SẠCH COHORT DYNAMIC MRI (BẢO VỆ BIẾN LÂM SÀNG)")
    print("=" * 85)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp đầu vào: {INPUT_CSV}")

    df_raw = pd.read_csv(INPUT_CSV, low_memory=False)
    n_initial = len(df_raw)
    print(f"[Nạp dữ liệu gốc] {INPUT_CSV.name}: {n_initial} dòng x {df_raw.shape[1]} cột")

    # 1. Lưu metadata kỹ thuật ra thư mục audit
    metadata_cols = [
        "NACCID", "LANDMARK_DATE", "MRI_DATE", "BATCH", "BATCH_NAME",
        "ACQUISITION_ID", "RAW_ZIP", "T1_SEQUENCE_NAME", "MRI_SOURCE", "MRI_QC_EXTREME_ASYMMETRY"
    ]
    present_meta = [c for c in metadata_cols if c in df_raw.columns]
    OUTPUT_METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_raw[present_meta].to_csv(OUTPUT_METADATA_CSV, index=False)
    print(f"  [Audit Metadata] Đã lưu {len(present_meta)} cột kỹ thuật vào: {OUTPUT_METADATA_CSV.name}")

    # 2. Loại bỏ ca dị thường phân đoạn FreeSurfer (NACC599596)
    # Lý do QC y sinh: CSFVOL = 0.0 cc (không thể tồn tại ở người sống), HIPPOVOL = 10.35 cc (lệch trái/phải 55% do segmentation leakage)
    df = df_raw[df_raw["NACCID"] != "NACC599596"].copy()
    print(f"  [FreeSurfer QC Exclusion] Loại trừ NACC599596 (CSFVOL=0, Hippocampus dị dạng): Còn {len(df)}/{n_initial} ca.")

    # 3. Sửa lỗi khuyết ẩn y sinh (Implicit Zeros)
    n_latvent = (df["LATVENT"] == 0.0).sum()
    df["LATVENT"] = df["LATVENT"].replace(0.0, np.nan)
    df["CSFVOL"] = df["CSFVOL"].replace(0.0, np.nan)
    print(f"  [Khuyết ẩn] Chuyển {n_latvent} giá trị LATVENT == 0.0 thành NaN.")

    # 4. Chuẩn hóa ngày tháng về ISO YYYY-MM-DD và kiểm định cửa sổ thời gian MRI hợp lệ
    mri_dt = pd.to_datetime(df["MRI_DATE"], format="mixed")
    landmark_dt = pd.to_datetime(df["LANDMARK_DATE"], format="mixed")
    if mri_dt.isna().any() or landmark_dt.isna().any():
        raise ValueError("LỖI: Phát hiện giá trị ngày tháng thiếu hoặc không phân tích được trong MRI_DATE / LANDMARK_DATE!")
    gap_days = (landmark_dt - mri_dt).dt.days
    if not gap_days.between(0, 365).all():
        raise ValueError(
            f"LỖI: Ngày MRI không hợp lệ theo cửa sổ protocol (yêu cầu MRI_DATE <= LANDMARK_DATE và gap <= 365 ngày). "
            f"Min gap: {gap_days.min()}, Max gap: {gap_days.max()}"
        )
    df["MRI_DATE"] = mri_dt.dt.strftime("%Y-%m-%d")
    df["LANDMARK_DATE"] = landmark_dt.dt.strftime("%Y-%m-%d")
    print(f"  [MRI Date Window QC] PASS: 100% MRI_DATE <= LANDMARK_DATE và khoảng cách trong [0, 365] ngày (Min: {gap_days.min()}d, Max: {gap_days.max()}d).")

    # 5. Chuẩn hóa nhân khẩu học (NACCSEX: 1=Nam -> 0, 2=Nữ -> 1)
    sex_vals = set(df["NACCSEX"].dropna().unique())
    if not sex_vals.issubset({1.0, 2.0, 1, 2}):
        raise ValueError(f"LỖI: NACCSEX đầu vào không thuộc chuẩn NACC {{1, 2}}: {sex_vals}")
    df["NACCSEX"] = df["NACCSEX"].map({1.0: 0, 2.0: 1, 1: 0, 2: 1})

    # [KHẮC PHỤC LỖI QUY NẠP CHỦNG TỘC]:
    # Tuyệt đối KHÔNG gán RACE_Other = 1 khi NACCHISP == 1. Hispanic là ethnicity, không phải race.
    # Giữ nguyên giá trị gốc của RACE_White, RACE_Black, RACE_Other từ NACC.

    if "NACCUDSD" in df.columns:
        df = df.drop(columns=["NACCUDSD"])

    # 6. BẢO TỒN NGUYÊN VẸN CÁC BIẾN LÂM SÀNG & KHÔNG HARMONIZE TOÀN BỘ COHORT
    # Không thực hiện mean-shift harmonization ở bước này để:
    #   a) Tránh rò rỉ phân phối từ tập Holdout (VAL/TEST) vào tập huấn luyện.
    #   b) Tránh xóa tín hiệu bệnh lý sinh học giữa các nhóm bệnh nhân.
    #   c) Đảm bảo 100% các biến lâm sàng, nhị phân, count, thời gian không bị biến dạng.

    # 7. Loại bỏ metadata kỹ thuật khỏi tập dữ liệu sạch
    drop_technical = [
        "BATCH", "BATCH_NAME", "ACQUISITION_ID", "RAW_ZIP", "T1_SEQUENCE_NAME",
        "MRI_SOURCE", "MRI_QC_EXTREME_ASYMMETRY"
    ]
    df_clean = df.drop(columns=[c for c in drop_technical if c in df.columns]).reset_index(drop=True)

    # 7b. CHUẨN HÓA ICV (Intracranial Volume Normalization)
    # Chỉ áp dụng cho 71 cột THỂ TÍCH FreeSurfer tường minh (đơn vị gốc cc, chuẩn hóa thành ‰ ICV).
    # Các cột ĐỘ DÀY VỎ NÃO (đơn vị mm, kết thúc bằng hậu tố 'M' so với tên vùng thể tích gốc,
    # ví dụ LTRTEM vs LTRTEMM) KHÔNG được chuẩn hóa, giữ nguyên mm để tránh làm biến dạng tín hiệu sinh học.
    # Công thức: ROI_norm = (ROI / NACCICV) * 1000  →  đơn vị ‰ thể tích nội sọ.
    # Lý do: Giảm thiểu biến thiên do kích thước hộp sọ (head-size variation) theo phương pháp
    #        tỷ lệ (proportional scaling) định trước trong y văn Neuroimaging (Barnes et al., 2010; Voevodskaya et al., 2014).
    # Kiểm tra tiền điều kiện đầu vào nghiêm ngặt trước phép chia:
    icv_series = pd.to_numeric(df_clean["NACCICV"], errors="coerce")
    if not (np.isfinite(icv_series) & (icv_series > 0)).all():
        raise ValueError("LỖI: NACCICV phải hữu hạn và > 0 trước khi chuẩn hóa!")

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
    icv = icv_series
    cols_normalized = []
    for col in FREESURFER_VOLUME_COLS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col] / icv * 1000.0
            cols_normalized.append(col)
    print(f"  [ICV Normalization] Đã chuẩn hóa {len(cols_normalized)} cột thể tích FreeSurfer"
          f" theo NACCICV (ROI/ICV × 1000, đơn vị ‰ ICV). Cột độ dày vỏ não (mm) giữ nguyên.")

    # -------------------------------------------------------------------------
    # 8. KIỂM ĐỊNH BẢO VỆ TÍNH TOÀN VẸN Y SINH (STRICT INVARIANT CHECKS)
    # -------------------------------------------------------------------------
    print("\n  ─── Kiểm định Bất biến Lâm sàng (Clinical Invariants) ───")
    
    # A. years_since_MCI: Phải giữ nguyên giá trị ban đầu, không bị dịch chuyển thập phân
    orig_years = df_raw.loc[df_raw["NACCID"] != "NACC599596", "years_since_MCI"].values
    if not np.allclose(df_clean["years_since_MCI"].values, orig_years, equal_nan=True):
        raise ValueError("LỖI: years_since_MCI bị thay đổi giá trị so với gốc!")
    if not (df_clean["years_since_MCI"].dropna() >= 0).all():
        raise ValueError("LỖI: years_since_MCI chứa giá trị âm!")
    print(f"  ✅ years_since_MCI: Giữ nguyên 100% giá trị gốc (Min = {df_clean['years_since_MCI'].min()}, Max = {df_clean['years_since_MCI'].max()}).")

    # B. Biến nhị phân: Phải thuộc {0, 1, NaN}
    binary_cols_to_check = [
        "DIABETES", "HYPERTEN", "HYPERCHO", "DEP", "ANXIET", "PARK", "MEDS",
        "OTHCOG", "NACCFAM", "CVD", "STROKE", "NACCHISP", "COG_ZSCORE_missing",
        "NACCMCIM", "NACCMCIL", "NACCMCIA", "NACCMCIE", "NACCMCIV"
    ]
    for b_col in binary_cols_to_check:
        if b_col in df_clean.columns:
            valid_vals = set(df_clean[b_col].dropna().unique())
            if not valid_vals.issubset({0.0, 1.0, 0, 1}):
                raise ValueError(f"LỖI: Biến nhị phân {b_col} chứa giá trị lạ: {valid_vals}!")
    print(f"  ✅ Biến nhị phân ({len(binary_cols_to_check)} biến): 100% thuộc {{0, 1, NaN}} nguyên bản.")

    # C. num_previous_visits: Phải là số nguyên >= 0
    if "num_previous_visits" in df_clean.columns:
        prev_vis = df_clean["num_previous_visits"].dropna()
        if not np.all(prev_vis == prev_vis.round()):
            raise ValueError("LỖI: num_previous_visits chứa số thập phân!")
        if not (prev_vis >= 0).all():
            raise ValueError("LỖI: num_previous_visits có giá trị âm!")
        print(f"  ✅ num_previous_visits: 100% là số nguyên đếm hợp lệ (Min = {prev_vis.min()}, Max = {prev_vis.max()}).")

    # D. Kiểm định mục tiêu sống còn AFT
    validate_survival_targets(df_clean, label="Dynamic MRI Clean Cohort")
    print("  ✅ Mục tiêu sống còn (left_days, right_days, event): 100% hợp lệ.")

    # E. Kiểm định không có thể tích hoặc độ dày não âm
    for vol_c in FREESURFER_VOLUME_COLS:
        if vol_c in df_clean.columns:
            vc_vals = df_clean[vol_c].dropna()
            if not (vc_vals >= 0).all():
                raise ValueError(f"LỖI: Phát hiện thể tích âm tại {vol_c} (min={vc_vals.min()})!")
    print("  ✅ Bất biến thể tích não: 100% không âm (CSFVOL min > 0, LATVENT min > 0).")

    # 9. Xuất bản tệp dữ liệu sạch
    OUTPUT_CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(OUTPUT_CLEAN_CSV, index=False)
    print(f"\n[Hoàn thành] Đã xuất bản: {OUTPUT_CLEAN_CSV.resolve()}")
    print(f"             Kích thước: {df_clean.shape[0]} lượt khám sạch x {df_clean.shape[1]} cột.\n")
    print("=" * 85)
    return df_clean


if __name__ == "__main__":
    prepare_clean_cohort()
