#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00_reselect_clean_clinical_core.py
==================================
Tuyển chọn lại bộ biến lâm sàng cốt lõi trên DEV sạch (DEV_clean):
  - Dữ liệu nguồn: 8,522 bệnh nhân DEV gốc (từ data_v2 nested_folds_baseline_cogzscore).
  - Loại trừ nghiêm ngặt: Loại bỏ 100% bệnh nhân thuộc Dynamic MRI Cohort (639 bệnh nhân).
  - Mẫu sạch thực tế: Đúng 7,883 bệnh nhân (Zero Leakage đối với MRI TEST/VAL/DEV).
  - Giao thức 2 bước chuẩn mực (Tái lập 100% logic Baseline Step 15b - 15e):
      1. BƯỚC 1 - XẾP HẠNG PFI:
         Huấn luyện Reference XGBoost AFT model (Full-33) trên inner train.
         Tính PFI (hoán vị N=30 lần, đo delta AE-IBS tại best_iteration) trên inner val.
         Lấy trung bình xếp hạng PFI 2 tầng (inner -> outer fold, outer fold -> consensus).
      2. BƯỚC 2 - 1-SE RULE TRÊN HIỆU NĂNG MÔ HÌNH THỰC TẾ:
         Với mỗi candidate K in [5, 10, 15, 20, 25, 30, 33]:
           - Huấn luyện lại mô hình XGBoost AFT với đúng Top-K biến trên 4 inner train.
           - Đánh giá thực tế sai số tích lũy AE-IBS trên 4 inner val.
           - Tìm K_min có Mean AE-IBS nhỏ nhất và tính SE = std_IBS(K_min) / sqrt(4).
           - Ngưỡng Threshold = Mean_IBS(K_min) + SE.
           - Chọn K*_k = min {K : Mean_IBS(K) <= Threshold}.
      3. BƯỚC 3 - TỔNG HỢP VÀ XUẤT ARTIFACT:
         K_final = round(median([K*_1, ..., K*_5])).
         Chọn Top K_final theo consensus ranking + biến động học 'years_since_MCI'.
         Xuất artifact chính thức: `audit/clean_clinical_core_manifest.json`.
"""

import sys
import json
import os
import time
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.integrate import trapezoid
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_V2_DIR = PROJECT_ROOT / "data_v2-20261024T083809Z-1-001" / "data_v2"
BASE_DATA = DATA_V2_DIR / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001" / "nested_folds_baseline_cogzscore"
MRI_PATH = BASE_DIR / "data" / "dynamic_mri_cohort_clean.csv"
AUDIT_DIR = BASE_DIR / "audit"
SUMMARY_DIR = PROJECT_ROOT / "baseline_tuning" / "summary"

# Cấu hình thời gian và lưới tích phân AE-IBS (Đồng bộ 100% baseline.ipynb & Module 03)
DAYS_PER_YEAR = 365.25
T_START = 1.0 * DAYS_PER_YEAR
T_END = 5.0 * DAYS_PER_YEAR
TIME_GRID = np.linspace(T_START, T_END, 99)

N_OUTER = 5
N_INNER = 4
N_PERM = 30
SEED = 42
N_ROUNDS = 300
EARLY_STOP = 25

K_CANDIDATES = [5, 10, 15, 20, 25, 30, 33]

REF_PARAMS = {
    "objective": "survival:aft",
    "eval_metric": "aft-nloglik",
    "tree_method": "hist",
    "aft_loss_distribution": "normal",
    "aft_loss_distribution_scale": 0.8,
    "max_depth": 3,
    "learning_rate": 0.03,
    "reg_lambda": 10.0,
    "reg_alpha": 0.1,
    "min_child_weight": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "nthread": -1,
    "seed": SEED,
    "verbosity": 0,
}

# 33 đặc trưng lâm sàng ứng viên chuẩn
CANDIDATE_FEATURES = [
    "NACCAGE", "NACCSEX", "EDUC", "NACCBMI", "NACCHISP",
    "NACCFAM", "RACE_White", "RACE_Black", "RACE_Other", "NACCNE4S",
    "CVHATT", "CVAFIB", "DIABETES", "HYPERTEN", "HYPERCHO",
    "CVD", "STROKE", "DEP", "ANXIET", "PARK",
    "OTHCOG", "MEDS",
    "NACCMCIM", "NACCMCIL", "NACCMCIA", "NACCMCIE", "NACCMCIV",
    "CDRSUM", "COG_ZSCORE", "COG_ZSCORE_missing", "ANIMALS",
    "TRAILA", "TRAILB",
]

ORIGINAL_15 = [
    "CDRSUM", "COG_ZSCORE", "ANIMALS", "NACCNE4S", "TRAILB",
    "NACCAGE", "RACE_White", "NACCBMI", "EDUC", "NACCMCIM",
    "NACCHISP", "RACE_Black", "TRAILA", "STROKE", "CVD",
]


def make_dm(df: pd.DataFrame, feats: list) -> xgb.DMatrix:
    X = df[feats].values.astype(float)
    lo = df["left_days"].values.astype(float)
    hi = df["right_days"].values.astype(float)
    return xgb.DMatrix(X, label_lower_bound=lo, label_upper_bound=hi, feature_names=feats)


def predict_survival(model: xgb.Booster, dm: xgb.DMatrix, time_grid: np.ndarray,
                     best_round: int, distribution: str = "normal", scale: float = 0.8) -> np.ndarray:
    """Dự báo ma trận xác suất sống còn S(t|x) tại best_iteration."""
    pred_T = model.predict(dm, iteration_range=(0, int(best_round)))
    eta = np.log(np.maximum(pred_T, 1e-5))
    q = (np.log(time_grid)[None, :] - eta[:, None]) / scale
    if distribution == "normal":
        surv = 1.0 - stats.norm.cdf(q)
    elif distribution == "logistic":
        surv = 1.0 / (1.0 + np.exp(np.clip(q, -50, 50)))
    elif distribution == "extreme":
        surv = np.exp(-np.exp(np.clip(q, -50, 50)))
    else:
        raise ValueError(f"Phân phối {distribution} không hợp lệ!")
    return np.clip(surv, 0.0, 1.0)


def validate_survival_evaluator_inputs(
    df: pd.DataFrame,
    surv_matrix: np.ndarray,
    time_grid: np.ndarray,
    tol: float = 1e-6
) -> None:
    """
    Kiểm định phòng thủ toàn diện (Unified Strict Defensive Validator):
    1. Định dạng kiểu: df phải là pd.DataFrame, surv_matrix và time_grid phải là np.ndarray.
    2. Cột bắt buộc: 'left_days', 'right_days'.
    3. Lưới thời gian (time_grid):
       - Mảng 1D, độ dài >= 2.
       - Tất cả giá trị phải hữu hạn (không NaN, không Inf).
       - Các mốc phải dương (> 0).
       - Tăng nghiêm ngặt (time_grid[k+1] > time_grid[k]).
    4. Ma trận sống còn (surv_matrix):
       - Ma trận 2D (N x N_time).
       - Shape khớp chính xác tuyệt đối: len(df) == surv_matrix.shape[0] và len(time_grid) == surv_matrix.shape[1].
         (Chặn triệt để hiện tượng NumPy broadcasting âm thầm khi surv_matrix có shape (1, N_grid)).
       - Tất cả giá trị phải hữu hạn (không NaN, không Inf).
       - Miền xác suất hợp lệ: thuộc [-tol, 1.0 + tol].
       - Tính đơn điệu không tăng theo thời gian: S(t_{k+1}) <= S(t_k) + tol.
    5. Cận thời gian sống còn (df):
       - 'left_days': bắt buộc phải hữu hạn (không NaN, không Inf) và không âm (>= -tol).
       - 'right_days': không được chứa NaN.
       - Khoảng sống còn: right_days >= left_days - tol.
    6. Hợp đồng biến cố / kiểm duyệt (nếu có cột 'event'):
       - 'event': không được chứa NaN, giá trị phải thuộc {0, 1, 0.0, 1.0}.
       - event == 1 (chuyển bệnh quan sát được): right_days bắt buộc phải HỮU HẠN (không được là +Inf, không được là NaN).
       - event == 0 (kiểm duyệt phải): right_days bắt buộc phải là DƯƠNG VÔ CÙNG (+Inf, np.isposinf).
         Tuyệt đối không chấp nhận right_days hữu hạn hoặc NaN ở ca kiểm duyệt (tránh ngộ nhận trạng thái biến cố).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df phải là pd.DataFrame, nhận được: {type(df)}")
    if not isinstance(surv_matrix, np.ndarray):
        raise TypeError(f"surv_matrix phải là np.ndarray, nhận được: {type(surv_matrix)}")
    if not isinstance(time_grid, np.ndarray):
        raise TypeError(f"time_grid phải là np.ndarray, nhận được: {type(time_grid)}")

    # 1. Kiểm tra time_grid
    if time_grid.ndim != 1 or len(time_grid) < 2:
        raise ValueError(f"time_grid phải là mảng 1D có ít nhất 2 mốc thời gian, shape={time_grid.shape}")
    if not np.all(np.isfinite(time_grid)):
        n_bad_t = int(np.sum(~np.isfinite(time_grid)))
        raise ValueError(f"time_grid chứa {n_bad_t} giá trị không hữu hạn (NaN hoặc Inf)!")
    if np.any(time_grid <= 0):
        raise ValueError("time_grid chứa mốc thời gian không dương (<= 0)!")
    if np.any(np.diff(time_grid) <= 0):
        raise ValueError("time_grid phải tăng nghiêm ngặt (time_grid[k+1] > time_grid[k])!")

    # 2. Kiểm tra surv_matrix
    if surv_matrix.ndim != 2:
        raise ValueError(f"surv_matrix phải là ma trận 2D (N x N_time), nhận được shape={surv_matrix.shape}")

    n_df = len(df)
    n_surv, n_time = surv_matrix.shape

    if n_df != n_surv or len(time_grid) != n_time:
        raise ValueError(
            f"[LỖI EVALUATOR SHAPE MISMATCH]: Không khớp kích thước ma trận sống còn!\n"
            f"  df rows: {n_df}, surv_matrix shape: {surv_matrix.shape}, time_grid points: {len(time_grid)}.\n"
            f"  Đã chặn broadcasting sai lệch giữa dữ liệu bệnh nhân và ma trận dự báo."
        )

    if not np.all(np.isfinite(surv_matrix)):
        n_bad = int(np.sum(~np.isfinite(surv_matrix)))
        raise ValueError(f"surv_matrix chứa {n_bad} giá trị không hữu hạn (NaN hoặc Inf)!")

    if np.any(surv_matrix < -tol) or np.any(surv_matrix > 1.0 + tol):
        min_v = float(np.min(surv_matrix))
        max_v = float(np.max(surv_matrix))
        raise ValueError(f"surv_matrix chứa xác suất ngoài đoạn [0, 1]: min={min_v:.5f}, max={max_v:.5f}!")

    diffs = np.diff(surv_matrix, axis=1)
    if np.any(diffs > tol):
        max_increase = float(np.max(diffs))
        raise ValueError(
            f"Hàm sống còn S(t) vi phạm tính đơn điệu không tăng theo thời gian (độ tăng cực đại = {max_increase:.6f})!"
        )

    # 3. Kiểm tra df targets
    for req_col in ["left_days", "right_days"]:
        if req_col not in df.columns:
            raise ValueError(f"df thiếu cột bắt buộc '{req_col}'!")

    left = df["left_days"].to_numpy(dtype=float)
    right = df["right_days"].to_numpy(dtype=float)

    if not np.all(np.isfinite(left)):
        n_bad_l = int(np.sum(~np.isfinite(left)))
        raise ValueError(f"left_days chứa {n_bad_l} giá trị không hữu hạn (NaN hoặc +Inf/-Inf)!")
    if np.any(left < -tol):
        raise ValueError("Phát hiện giá trị left_days âm (< 0) không hợp lệ trong dữ liệu sống còn!")

    if np.any(np.isnan(right)):
        n_nan_r = int(np.sum(np.isnan(right)))
        raise ValueError(f"right_days chứa {n_nan_r} giá trị NaN không hợp lệ! (Ca kiểm duyệt bắt buộc phải là +Inf).")

    if np.any(right < left - tol):
        raise ValueError("Phát hiện right_days < left_days (vi phạm tiên đề khoảng thời gian sống còn)!")

    # 4. Kiểm tra hợp đồng event
    if "event" in df.columns:
        ev = df["event"].to_numpy(dtype=float)
        if not np.all(np.isfinite(ev)):
            raise ValueError("Cột 'event' chứa giá trị không hữu hạn (NaN)!")
        unique_ev = set(pd.unique(ev))
        if not unique_ev.issubset({0.0, 1.0, 0, 1}):
            raise ValueError(f"Nhãn 'event' chứa giá trị không hợp lệ (ngoài 0 và 1): {unique_ev}")

        ev1_mask = (ev == 1)
        ev0_mask = (ev == 0)

        # Biến cố (event == 1): right_days phải hữu hạn
        if np.any(ev1_mask & (~np.isfinite(right))):
            raise ValueError("Phát hiện bệnh nhân có event=1 nhưng right_days không hữu hạn (là Inf hoặc NaN)!")

        # Kiểm duyệt (event == 0): right_days bắt buộc phải là +Inf
        if np.any(ev0_mask & (~np.isposinf(right))):
            n_bad_censor = int(np.sum(ev0_mask & (~np.isposinf(right))))
            raise ValueError(
                f"Phát hiện {n_bad_censor} ca kiểm duyệt (event=0) có right_days hữu hạn hoặc không phải +Inf! "
                "Theo quy ước dữ liệu pipeline, ca kiểm duyệt phải có right_days=+Inf để phản ánh chính xác unobserved status."
            )


def compute_ae_ibs(df: pd.DataFrame, surv_matrix: np.ndarray, time_grid: np.ndarray) -> float:
    validate_survival_evaluator_inputs(df, surv_matrix, time_grid)
    """Ambiguous-Exclusion Integrated Brier Score chuẩn mực (ưu tiên right_days <= t cho biến cố chính xác)."""
    left_limits  = df["left_days"].astype(float).values[:, None]
    right_limits = df["right_days"].astype(float).values[:, None]
    T = time_grid[None, :]
    mask            = (left_limits < T) & (right_limits > T)
    weight          = 1.0 - mask.astype(float)
    # Ưu tiên right_limits <= T là đã xảy ra biến cố (survival_status = 0.0) kể cả khi left_days == right_days == t
    survival_status = ((left_limits >= T) & (right_limits > T)).astype(float)
    sq_err = np.square(surv_matrix - survival_status) * weight
    sum_w  = np.sum(weight, axis=0)
    bs_grid = np.divide(np.sum(sq_err, axis=0), sum_w, out=np.full_like(sum_w, np.nan, dtype=float), where=sum_w > 0)
    if not np.all(np.isfinite(bs_grid)):
        bad_idx = np.where(~np.isfinite(bs_grid))[0]
        raise ValueError(f"LỖI: IBS grid có {len(bad_idx)}/{len(time_grid)} mốc không hợp lệ!")
    integral_bs = trapezoid(bs_grid, time_grid)
    return float(integral_bs / (time_grid[-1] - time_grid[0]))


def run_clean_clinical_reselection():
    t0 = time.time()
    print("=" * 85, flush=True)
    print("MÔ-ĐUN 00: TUYỂN CHỌN ĐẶC TRƯNG LÂM SÀNG SẠCH ĐỘC LẬP (DEV_clean)", flush=True)
    print("           TÁI LẬP 100% QUY TRÌNH PFI + LUẬT 1-SE TRÊN HIỆU NĂNG MÔ HÌNH", flush=True)
    print("=" * 85, flush=True)

    # 1. Kiểm tra tồn tại dữ liệu nguồn
    if not BASE_DATA.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục baseline data tại: {BASE_DATA}")
    if not MRI_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp cohort MRI tại: {MRI_PATH}. Vui lòng chạy 01_prepare_cohort.py trước!")

    # 2. Tải toàn bộ DEV gốc (8,522 bệnh nhân) từ 5 tập outer_val.csv (Single-Coverage, mỗi BN xuất hiện đúng 1 lần)
    # Đồng thời kiểm tra đối chiếu 5 tập outer_train.csv để xác minh tính nhất quán tuyệt đối của các cột tiền xử lý
    frames_tr = []
    frames_va = []
    input_hashes = {}
    for fold in range(1, N_OUTER + 1):
        fp_tr = BASE_DATA / f"outer_fold_{fold}" / "outer_train.csv"
        fp_va = BASE_DATA / f"outer_fold_{fold}" / "outer_val.csv"
        with open(fp_tr, "rb") as f:
            input_hashes[f"baseline_outer_{fold}"] = hashlib.sha256(f.read()).hexdigest()
        with open(fp_va, "rb") as f:
            input_hashes[f"baseline_outer_val_{fold}"] = hashlib.sha256(f.read()).hexdigest()
        frames_tr.append(pd.read_csv(fp_tr))
        frames_va.append(pd.read_csv(fp_va))

    df_all_tr = pd.concat(frames_tr, ignore_index=True)
    df_all_va = pd.concat(frames_va, ignore_index=True)

    # Kiểm tra các bản trùng khóa (NACCID, VISITDATE) giữa 5 tập outer_train:
    # Mọi cột ngoại trừ COG_ZSCORE (vốn được chuẩn hóa Z-score theo mu/sigma riêng từng fold) bắt buộc giống hệt 100%
    non_fold_scaled_cols = [c for c in df_all_tr.columns if c not in ("NACCID", "VISITDATE", "COG_ZSCORE")]
    for col in non_fold_scaled_cols:
        n_uniq = df_all_tr.groupby(["NACCID", "VISITDATE"])[col].nunique(dropna=False)
        if (n_uniq > 1).any():
            bad_keys = n_uniq[n_uniq > 1].index.tolist()[:5]
            raise ValueError(
                f"FATAL UPSTREAM ERROR: Cột '{col}' có giá trị không nhất quán giữa các outer_train folds "
                f"cho cùng khóa (NACCID, VISITDATE): {bad_keys}"
            )

    # Kiểm tra 5 outer_val phân hoạch đơn phủ (Single-Coverage, 0 trùng lặp) toàn bộ 8,522 bệnh nhân DEV
    if df_all_va.duplicated(subset=["NACCID", "VISITDATE"]).any():
        raise ValueError("FATAL UPSTREAM ERROR: Phát hiện khóa (NACCID, VISITDATE) trùng lặp giữa các outer_val.csv!")
    if set(df_all_va["NACCID"]) != set(df_all_tr["NACCID"]):
        raise ValueError("FATAL UPSTREAM ERROR: Tập bệnh nhân giữa 5 outer_val và 5 outer_train không khớp!")

    df_dev = df_all_tr.drop_duplicates(subset=["NACCID", "VISITDATE"]).copy().reset_index(drop=True)
    n_dev_original = df_dev["NACCID"].nunique()
    print(f"[1] Nạp DEV lâm sàng gốc: {n_dev_original} bệnh nhân | {len(df_dev)} dòng (Đã xác minh tính nhất quán đa fold)", flush=True)

    # 3. Loại trừ nghiêm ngặt toàn bộ bệnh nhân thuộc MRI cohort
    df_mri = pd.read_csv(MRI_PATH)
    mri_ids = set(df_mri["NACCID"].unique())
    df_clean = df_dev[~df_dev["NACCID"].isin(mri_ids)].copy().reset_index(drop=True)
    clean_pts = set(df_clean["NACCID"].unique())
    n_clean = len(clean_pts)

    # 3b. Khôi phục bắt buộc COMMON_COGNITIVE_SCORE từ baseline_cog_lookup.csv và kiểm soát chặt chẽ:
    cog_lookup_path = DATA_V2_DIR / "patch_audit" / "baseline_cog_lookup.csv"
    if not cog_lookup_path.exists():
        raise FileNotFoundError(
            f"FATAL ERROR: Không tìm thấy tệp bắt buộc {cog_lookup_path}. "
            f"Clinical Re-selection bắt buộc phải khôi phục điểm nhận thức gốc độc lập!"
        )
    
    with open(cog_lookup_path, "rb") as f_cog:
        input_hashes["baseline_cog_lookup"] = hashlib.sha256(f_cog.read()).hexdigest()

    df_cog_lkp = pd.read_csv(cog_lookup_path)
    if not df_cog_lkp["NACCID"].is_unique:
        raise ValueError("FATAL ERROR: Khóa NACCID trong baseline_cog_lookup.csv không phải là duy nhất!")

    lookup_pts = set(df_cog_lkp["NACCID"].unique())
    if not clean_pts.issubset(lookup_pts):
        missing_ids = clean_pts - lookup_pts
        raise ValueError(f"FATAL ERROR: baseline_cog_lookup.csv thiếu {len(missing_ids)} bệnh nhân DEV sạch: {list(missing_ids)[:5]}")

    # Kiểm tra tính nhất quán nội tại của bảng tra cứu lookup và quan hệ logic giữa cờ và điểm số:
    # 1. Các dòng có cờ COG_ZSCORE_missing == 0 (có quan sát) bắt buộc phải có COMMON_COGNITIVE_SCORE là số thực hữu hạn
    lkp_obs_mask = (df_cog_lkp["COG_ZSCORE_missing"] == 0)
    lkp_obs_scores = df_cog_lkp.loc[lkp_obs_mask, "COMMON_COGNITIVE_SCORE"]
    if not (lkp_obs_scores.notna() & np.isfinite(lkp_obs_scores)).all():
        bad_obs = int((~(lkp_obs_scores.notna() & np.isfinite(lkp_obs_scores))).sum())
        raise ValueError(f"FATAL ERROR: baseline_cog_lookup.csv có {bad_obs} dòng mang cờ missing=0 nhưng điểm nhận thức là NaN hoặc không hữu hạn!")

    # 2. Các dòng có cờ COG_ZSCORE_missing == 1 (khuyết tật điểm gốc) bắt buộc phải có COMMON_COGNITIVE_SCORE là NaN (tiền imputation)
    lkp_mis_mask = (df_cog_lkp["COG_ZSCORE_missing"] == 1)
    lkp_mis_scores = df_cog_lkp.loc[lkp_mis_mask, "COMMON_COGNITIVE_SCORE"]
    if not lkp_mis_scores.isna().all():
        bad_mis = int(lkp_mis_scores.notna().sum())
        raise ValueError(f"FATAL ERROR: baseline_cog_lookup.csv có {bad_mis} dòng mang cờ missing=1 nhưng điểm nhận thức lại chứa giá trị số!")

    raw_cog_map = dict(zip(df_cog_lkp["NACCID"], df_cog_lkp["COMMON_COGNITIVE_SCORE"]))
    raw_missing_map = dict(zip(df_cog_lkp["NACCID"], df_cog_lkp["COG_ZSCORE_missing"]))

    # Gán điểm nhận thức gốc và đối chiếu cờ khuyết tật
    df_clean["COMMON_COGNITIVE_SCORE"] = df_clean["NACCID"].map(raw_cog_map)
    expected_missing = df_clean["NACCID"].map(raw_missing_map)
    if not (df_clean["COG_ZSCORE_missing"] == expected_missing).all():
        bad_flags = (df_clean["COG_ZSCORE_missing"] != expected_missing).sum()
        raise ValueError(f"FATAL ERROR: Có {bad_flags} dòng không khớp cờ COG_ZSCORE_missing giữa df_clean và lookup table!")

    # Xác minh lại tính nhất quán logic trên chính df_clean sau khi map
    clean_obs_mask = (df_clean["COG_ZSCORE_missing"] == 0)
    clean_obs_scores = df_clean.loc[clean_obs_mask, "COMMON_COGNITIVE_SCORE"]
    if not (clean_obs_scores.notna() & np.isfinite(clean_obs_scores)).all():
        raise ValueError("FATAL ERROR: Phát hiện dòng trong df_clean mang cờ missing=0 nhưng COMMON_COGNITIVE_SCORE không phải số thực hữu hạn!")

    clean_mis_mask = (df_clean["COG_ZSCORE_missing"] == 1)
    clean_mis_scores = df_clean.loc[clean_mis_mask, "COMMON_COGNITIVE_SCORE"]
    if not clean_mis_scores.isna().all():
        raise ValueError("FATAL ERROR: Phát hiện dòng trong df_clean mang cờ missing=1 nhưng COMMON_COGNITIVE_SCORE lại chứa giá trị số!")

    n_matched_obs = int(df_clean["COMMON_COGNITIVE_SCORE"].notna().sum())
    n_matched_missing = int(df_clean["COMMON_COGNITIVE_SCORE"].isna().sum())
    print(f"    ✅ Khôi phục COMMON_COGNITIVE_SCORE thành công: {n_matched_obs} ca quan sát, {n_matched_missing} ca khuyết tật "
          f"(100% bao phủ {n_clean} BN DEV sạch, khớp cờ COG_ZSCORE_missing).", flush=True)
    n_evts_clean = int(df_clean.groupby("NACCID")["event"].max().sum())

    # Ràng buộc Provenance: Giao giữa DEV sạch và MRI cohort bắt buộc bằng RỖNG
    intersection_pts = clean_pts.intersection(mri_ids)
    if len(intersection_pts) > 0:
        raise ValueError(f"FATAL ERROR: Rò rỉ {len(intersection_pts)} bệnh nhân MRI vào DEV sạch: {intersection_pts}")
    print(f"    DEV sạch sau loại trừ MRI: {n_clean} bệnh nhân | {len(df_clean)} dòng | {n_evts_clean} biến cố", flush=True)
    print(f"    ✅ Provenance Verified: Giao DEV sạch và MRI cohort = 0 bệnh nhân (Zero Leakage).", flush=True)

    # 4. Kiểm tra bắt buộc đầy đủ 33 đặc trưng ứng viên (Nghiêm cấm âm thầm bỏ cột)
    missing_features = [f for f in CANDIDATE_FEATURES if f not in df_clean.columns]
    if missing_features:
        raise ValueError(f"FATAL ERROR: Dữ liệu thiếu các đặc trưng ứng viên bắt buộc: {missing_features}")
    feats = list(CANDIDATE_FEATURES)
    print(f"    Đầy đủ 100% {len(feats)} đặc trưng ứng viên theo giao thức.", flush=True)

    # 5. Phân tầng bệnh nhân cấp Outer Fold
    pt = df_clean.groupby("NACCID")["event"].max().reset_index()
    pt_ids = pt["NACCID"].values
    pt_ev = pt["event"].values

    outer_skf = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    rng = np.random.RandomState(SEED)

    all_pfi_records = []
    outer_fold_rankings = {}
    outer_1se_results = {}

    print("\n[2] BƯỚC 1: TÍNH PFI 33 ĐẶC TRƯNG TRÊN FULL-33 MODEL (5 OUTER x 4 INNER)...", flush=True)
    for oi, (otr_idx, _) in enumerate(outer_skf.split(pt_ids, pt_ev)):
        of = oi + 1
        otr_ids = set(pt_ids[otr_idx])
        df_otr = df_clean[df_clean["NACCID"].isin(otr_ids)]
        pt_o = df_otr.groupby("NACCID")["event"].max().reset_index()
        in_ids = pt_o["NACCID"].values
        in_ev = pt_o["event"].values

        inner_skf = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + of)
        fold_pfi_recs = []

        # Lưu inner_dfs để tái sử dụng ở Bước 2 (1-SE model training)
        inner_dfs = {}

        for ii, (itr_idx, ival_idx) in enumerate(inner_skf.split(in_ids, in_ev)):
            inf = ii + 1
            itr_ids = set(in_ids[itr_idx])
            ival_ids = set(in_ids[ival_idx])
            df_itr = df_otr[df_otr["NACCID"].isin(itr_ids)].copy()
            df_ival = df_otr[df_otr["NACCID"].isin(ival_ids)].copy()

            if df_ival["event"].sum() < 5:
                raise RuntimeError(f"LỖI: Inner val fold {inf} có ít hơn 5 biến cố ({df_ival['event'].sum()}).")

            # Chuẩn hóa Z-score độc lập cho COG_ZSCORE fit thuần túy trên inner_train, áp dụng sang inner_val (Zero Leakage)
            if "COMMON_COGNITIVE_SCORE" in df_clean.columns and raw_cog_map is not None:
                tr_obs = df_itr["COMMON_COGNITIVE_SCORE"].dropna()
                if len(tr_obs) < 10:
                    raise RuntimeError(f"Inner train fold {inf} chỉ có {len(tr_obs)} quan sát nhận thức quan sát được!")
                mu_tr = float(tr_obs.mean())
                sigma_tr = float(tr_obs.std(ddof=0))
                if not np.isfinite(mu_tr) or not np.isfinite(sigma_tr) or sigma_tr <= 1e-7:
                    raise RuntimeError(f"Inner train fold {inf} có mu_tr={mu_tr}, sigma_tr={sigma_tr} không hợp lệ!")
                df_itr["COG_ZSCORE"] = (df_itr["COMMON_COGNITIVE_SCORE"] - mu_tr) / sigma_tr
                df_ival["COG_ZSCORE"] = (df_ival["COMMON_COGNITIVE_SCORE"] - mu_tr) / sigma_tr

            inner_dfs[inf] = {"tr": df_itr, "va": df_ival}

            dm_tr = make_dm(df_itr, feats)
            dm_va = make_dm(df_ival, feats)

            model = xgb.train(
                REF_PARAMS, dm_tr,
                num_boost_round=N_ROUNDS,
                evals=[(dm_va, "val")],
                early_stopping_rounds=EARLY_STOP,
                verbose_eval=False
            )

            best_round = int(getattr(model, "best_iteration", N_ROUNDS - 1) + 1)
            surv_base = predict_survival(model, dm_va, TIME_GRID, best_round=best_round)
            base_ibs = compute_ae_ibs(df_ival, surv_base, TIME_GRID)

            # PFI với best_iteration (Vectorized Batch PFI 30 hoán vị)
            X_orig = df_ival[feats].values.astype(float)
            y_lo = df_ival["left_days"].values.astype(float)
            y_hi = df_ival["right_days"].values.astype(float)
            n_va = len(df_ival)

            # Tiền tính toán ma trận trọng số và trạng thái phục vụ tính toán theo lô (Batch Vectorized IBS)
            va_left_2d = y_lo[:, None]
            va_right_2d = y_hi[:, None]
            T_grid = TIME_GRID[None, :]
            va_mask = (va_left_2d < T_grid) & (va_right_2d > T_grid)
            va_weight = (1.0 - va_mask.astype(float))[None, :, :]  # shape (1, n_va, 99)
            va_status = ((va_left_2d >= T_grid) & (va_right_2d > T_grid)).astype(float)[None, :, :]  # shape (1, n_va, 99)
            sum_w = np.sum(va_weight, axis=1)  # shape (1, 99)

            dist_name = REF_PARAMS["aft_loss_distribution"]
            scale_val = REF_PARAMS["aft_loss_distribution_scale"]

            # Lọc các đặc trưng có tham gia phân nhánh cây (Used Features Filter)
            bst_used_features = set(model.get_score(importance_type="weight").keys())

            for feat_idx, feat in enumerate(feats):
                if feat not in bst_used_features:
                    fold_pfi_recs.append({
                        "outer_fold": of, "inner_fold": inf,
                        "feature": feat, "mean_delta_ibs": 0.0
                    })
                    continue

                orig_col = X_orig[:, feat_idx]
                X_tile = np.tile(X_orig, (N_PERM, 1))
                for rep in range(N_PERM):
                    X_tile[rep * n_va : (rep + 1) * n_va, feat_idx] = rng.permutation(orig_col)

                y_lo_tile = np.tile(y_lo, N_PERM)
                y_hi_tile = np.tile(y_hi, N_PERM)
                dm_batch = xgb.DMatrix(X_tile, label_lower_bound=y_lo_tile, label_upper_bound=y_hi_tile, feature_names=feats)
                pred_T = model.predict(dm_batch, iteration_range=(0, int(best_round)))
                eta = np.log(np.maximum(pred_T, 1e-5))
                q = (np.log(TIME_GRID)[None, :] - eta[:, None]) / scale_val
                if dist_name == "normal":
                    surv_all = 1.0 - stats.norm.cdf(q)
                elif dist_name == "logistic":
                    surv_all = 1.0 / (1.0 + np.exp(np.clip(q, -50, 50)))
                elif dist_name == "extreme":
                    surv_all = np.exp(-np.exp(np.clip(q, -50, 50)))
                else:
                    raise ValueError(f"Phân phối '{dist_name}' không hợp lệ! Chỉ hỗ trợ: 'normal', 'logistic', 'extreme'.")
                surv_all = np.clip(surv_all, 0.0, 1.0).reshape(N_PERM, n_va, len(TIME_GRID))

                # Vectorized AE-IBS song song cho toàn bộ 30 hoán vị
                sq_err = np.square(surv_all - va_status) * va_weight
                sum_sq = np.sum(sq_err, axis=1)
                bs_grid = np.divide(sum_sq, sum_w, out=np.full_like(sum_sq, np.nan, dtype=float), where=sum_w > 0)
                integral_bs = trapezoid(bs_grid, TIME_GRID, axis=-1) / (TIME_GRID[-1] - TIME_GRID[0])
                mean_delta = float(np.mean(integral_bs - base_ibs))

                fold_pfi_recs.append({
                    "outer_fold": of, "inner_fold": inf,
                    "feature": feat, "mean_delta_ibs": mean_delta
                })

        all_pfi_records.extend(fold_pfi_recs)
        df_f = pd.DataFrame(fold_pfi_recs)
        fold_ranked = df_f.groupby("feature")["mean_delta_ibs"].mean().sort_values(ascending=False).index.tolist()
        outer_fold_rankings[of] = fold_ranked
        print(f"  Outer Fold {of}: PFI hoàn tất | Top 3: {fold_ranked[:3]}", flush=True)

        # ----------------------------------------------------------------------
        # BƯỚC 2: 1-SE RULE TRÊN HIỆU NĂNG MÔ HÌNH THỰC TẾ
        # ----------------------------------------------------------------------
        print(f"  Outer Fold {of}: Đang đánh giá candidate K trên 4 Inner Folds theo luật 1-SE...", flush=True)
        k_fold_ibs = {K: [] for K in K_CANDIDATES}
        k_fold_rounds = {K: [] for K in K_CANDIDATES}

        for K in K_CANDIDATES:
            top_k_feats = fold_ranked[:K]
            for inf in range(1, N_INNER + 1):
                df_itr = inner_dfs[inf]["tr"]
                df_ival = inner_dfs[inf]["va"]

                dm_itr = make_dm(df_itr, top_k_feats)
                dm_ival = make_dm(df_ival, top_k_feats)

                m_k = xgb.train(
                    REF_PARAMS, dm_itr,
                    num_boost_round=N_ROUNDS,
                    evals=[(dm_ival, "val")],
                    early_stopping_rounds=EARLY_STOP,
                    verbose_eval=False
                )
                br_k = int(getattr(m_k, "best_iteration", N_ROUNDS - 1) + 1)
                surv_k = predict_survival(m_k, dm_ival, TIME_GRID, best_round=br_k)
                ibs_k = compute_ae_ibs(df_ival, surv_k, TIME_GRID)

                k_fold_ibs[K].append(ibs_k)
                k_fold_rounds[K].append(br_k)

        mean_ibs_per_k = {K: float(np.mean(k_fold_ibs[K])) for K in K_CANDIDATES}
        best_k_min = min(mean_ibs_per_k, key=mean_ibs_per_k.get)
        best_mean = mean_ibs_per_k[best_k_min]
        se_best = float(np.std(k_fold_ibs[best_k_min], ddof=1) / np.sqrt(N_INNER))
        threshold = best_mean + se_best

        # Luật 1-SE: Chọn K nhỏ nhất có Mean IBS <= Threshold
        k_star = best_k_min
        for K in sorted(K_CANDIDATES):
            if mean_ibs_per_k[K] <= threshold:
                k_star = K
                break

        outer_1se_results[f"outer_fold_{of}"] = {
            "k_star": int(k_star),
            "best_k_min_ibs": int(best_k_min),
            "best_mean_ibs": best_mean,
            "se_best": se_best,
            "threshold": threshold,
            "mean_ibs_per_k": mean_ibs_per_k,
            "fold_level_ibs": {K: [float(v) for v in k_fold_ibs[K]] for K in K_CANDIDATES},
            "selected_features": fold_ranked[:k_star]
        }
        print(f"  ==> Outer Fold {of}: K* = {k_star} (K_min={best_k_min}, Mean IBS={mean_ibs_per_k[k_star]:.6f} <= Thresh={threshold:.6f})", flush=True)

    # --------------------------------------------------------------------------
    # BƯỚC 3: TỔNG HỢP VÀ XUẤT BẢN ARTIFACT CHÍNH THỨC
    # --------------------------------------------------------------------------
    print("\n[3] BƯỚC 3: TỔNG HỢP CONSENSUS & XUẤT ARTIFACT CHO PIPELINE...", flush=True)
    k_star_list = [outer_1se_results[f"outer_fold_{f}"]["k_star"] for f in range(1, N_OUTER + 1)]
    K_final = int(np.round(np.median(k_star_list)))

    df_all_pfi = pd.DataFrame(all_pfi_records)
    consensus = (df_all_pfi.groupby("feature")["mean_delta_ibs"]
                 .mean().sort_values(ascending=False).reset_index())
    consensus.columns = ["feature", "consensus_mean_delta_ibs"]
    consensus["rank"] = range(1, len(consensus) + 1)

    top_clean_features = consensus["feature"].tolist()[:K_final]
    clinical_core_features = top_clean_features + ["years_since_MCI"]

    removed_from_original = sorted(list(set(ORIGINAL_15) - set(top_clean_features)))
    added_to_original = sorted(list(set(top_clean_features) - set(ORIGINAL_15)))

    print("=" * 85, flush=True)
    print(f"KẾT QUẢ ĐỒNG THUẬN CUỐI CÙNG: K_final = {K_final} (từ K* = {k_star_list})", flush=True)
    print(f"Top {K_final} đặc trưng lâm sàng tuyển chọn (theo thứ hạng Consensus ΔAE-IBS):", flush=True)
    for i, f in enumerate(top_clean_features, 1):
        score = consensus.loc[consensus["feature"] == f, "consensus_mean_delta_ibs"].values[0]
        print(f"  {i:>2}. {f:<22} ΔAE-IBS = {score:.6f}", flush=True)
    print(f"\nBộ đặc trưng lâm sàng động học chính thức ({len(clinical_core_features)} biến):", flush=True)
    print(f"  {clinical_core_features}", flush=True)
    print(f"Biến rớt khỏi Top-15 cũ: {removed_from_original}", flush=True)
    print(f"Biến mới vào Top: {added_to_original}", flush=True)
    print(f"Tổng thời gian thực thi: {time.time()-t0:.1f}s", flush=True)
    print("=" * 85, flush=True)

    # Xuất artifact cho Module 03, Module 04, Module 05
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    manifest_data = {
        "artifact_name": "clean_clinical_core_manifest",
        "description": "Bộ biến lâm sàng tuyển chọn độc lập trên DEV_clean (loại trừ 100% bệnh nhân MRI)",
        "protocol_version": "2.4_CleanDEV_1SE_TrueModelEvaluation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "k_final": K_final,
        "k_star_per_fold": {f: outer_1se_results[f"outer_fold_{f}"]["k_star"] for f in range(1, N_OUTER + 1)},
        "n_patients_original_dev": int(n_dev_original),
        "n_patients_clean_dev": int(n_clean),
        "n_mri_patients_excluded": len(mri_ids),
        "leakage_verification": {
            "intersection_clean_dev_and_mri_cohort": len(intersection_pts),
            "status": "ZERO_LEAKAGE_VERIFIED"
        },
        "top_features_univariate": top_clean_features,
        "clinical_core_features": clinical_core_features,
        "clean_dev_patient_ids": sorted(list(clean_pts)),
        "clean_dev_patient_ids_sha256": hashlib.sha256(",".join(sorted(clean_pts)).encode()).hexdigest(),
        "removed_from_original_15": removed_from_original,
        "added_to_original_15": added_to_original,
        "candidate_K": K_CANDIDATES,
        "outer_1se_details": outer_1se_results,
        "input_hashes": input_hashes
    }

    manifest_file = AUDIT_DIR / "clean_clinical_core_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)
    print(f"Đã xuất bản Manifest chính thức: {manifest_file.resolve()}", flush=True)

    # Xuất CSV xếp hạng chi tiết và danh sách bệnh nhân DEV sạch
    consensus.to_csv(AUDIT_DIR / "clean_clinical_pfi_consensus.csv", index=False)
    df_all_pfi.to_csv(AUDIT_DIR / "clean_clinical_pfi_raw.csv", index=False)
    with open(AUDIT_DIR / "clean_dev_patient_ids.json", "w", encoding="utf-8") as f:
        json.dump(sorted(list(clean_pts)), f, indent=2, ensure_ascii=False)
    with open(SUMMARY_DIR / "clean_clinical_selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)

    return clinical_core_features


if __name__ == "__main__":
    run_clean_clinical_reselection()
