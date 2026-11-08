#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_nested_survival_feature_selection.py
=======================================
Mô-đun 3 trong thư mục `preprocessing mri dynamic`:
TUYỂN CHỌN ĐẶC TRƯNG LỒNG NHAU THỰC SỰ (TRULY NESTED PER-OUTER-FOLD FEATURE SELECTION):
  1. Whitelist cứng 133 vùng não FreeSurfer trích xuất thể tích (loại trừ NACCICV),
     loại bỏ hoàn toàn sự phụ thuộc vào thứ tự vị trí cột sau MRI_DATE.
  2. Quản lý Cache & Nguồn gốc Dữ liệu nghiêm ngặt (Strict Provenance & Cache Manifest):
     - Tính băm SHA-256 cho toàn bộ 40 tệp inner fold đầu vào.
     - Tạo chữ ký cache (Cache Signature) kết hợp: aggregate input hash, REF_PARAMS, candidate K,
       danh sách biến lâm sàng và metric AE-IBS.
     - Tự động phát hiện khi dữ liệu đầu vào hoặc cấu hình thay đổi để kích hoạt Recompute.
  3. Với mỗi Outer Fold k (1..5):
     - Chỉ dùng `outer_train_k` (thông qua 4 Inner Folds) để thực hiện:
       a) Permutation Feature Importance (PFI) đo lường Delta AE-IBS cho 133 vùng não MRI.
       b) Xếp hạng PFI riêng của từng outer fold.
       c) Đánh giá các tập con ứng viên K in {0, 5, 10, 15, 20, 25, 30} trên 4 Inner Folds.
       d) Áp dụng luật 1-SE Rule để chọn K*_k riêng cho Outer Fold k:
          K_min = argmin Mean_IBS(K)
          SE = std_IBS(K_min) / sqrt(4)
          Threshold = Mean_IBS(K_min) + SE
          K*_k = min {K : Mean_IBS(K) <= Threshold}
       e) Lưu lại đầy đủ 4 điểm inner fold của từng K (`k_ibs_folds`) để phục vụ kiểm toán độc lập.
       f) Lưu panel MRI được chọn riêng của Outer Fold k (nếu K*_k = 0, fold đó dùng 0 MRI).
  4. Tổng hợp Consensus toàn DEV:
     - Consensus PFI ranking = trung bình Delta-IBS qua 20 Inner Folds.
     - Consensus K*_final = median(K*_1, ..., K*_5).
     - Consensus MRI panel = Top K*_final theo Consensus PFI ranking.
  5. Xuất tập dữ liệu fusion chuẩn theo Schema động (8 + K_clinical + |Union MRI| cột) đảm bảo KHÔNG THIẾU BẤT KỲ CỘT NÀO của các panel riêng:
     - 8 Cột ID & Đích sống còn AFT
     - K_clinical Biến Lâm sàng cốt lõi sạch (nạp động từ clean_clinical_core_manifest.json)
     - Toàn bộ các biến Não MRI thuộc Hợp (Union) của tất cả các panel riêng 5 outer folds và consensus
     - Thư mục đích: `data/nested_folds_dynamic_mri_selected/` (50 files fold + 2 files holdout)
  6. Lưu đầy đủ các chứng chỉ kiểm toán tại `audit/`:
     - `mri_1se_summary.json` (kết quả 1-SE, chi tiết 4 inner points của mỗi K, chữ ký cache)
     - `mri_feature_selection_manifest.json` (bảng kê SHA-256 của toàn bộ 40 files input)
     - `mri_selected_dataset_schema.json` (schema chính thức của tập dữ liệu xuất bản)
     - `mri_pfi_fold_ranks.csv` (điểm PFI chi tiết từng fold)
     - `mri_pfi_consensus.csv` (bảng xếp hạng đồng thuận toàn DEV)
"""

import sys
import gc
import json
import time
import inspect
import shutil
import hashlib
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.integrate import trapezoid
import xgboost as xgb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
FOLDS_DIR = BASE_DIR / "data" / "nested_folds_dynamic_mri"
OUTPUT_SELECTED_DIR = BASE_DIR / "data" / "nested_folds_dynamic_mri_selected"
AUDIT_DIR = BASE_DIR / "audit"

DAYS_PER_YEAR = 365.25
T_START = 1.0 * DAYS_PER_YEAR
T_END = 5.0 * DAYS_PER_YEAR
TIME_GRID = np.linspace(T_START, T_END, 99)

OUTER_SPLITS = 5
INNER_SPLITS = 4
CANDIDATE_K = [0, 5, 10, 15, 20, 25, 30]

FEATURE_SELECTION_VERSION = "2.5.0"  # 2.5.0: Áp dụng CLINICAL_CORE nạp động từ manifest, Zero Leakage verified
N_PERMUTATIONS = 30
NUM_BOOST_ROUND = 1200
EARLY_STOPPING_ROUNDS = 40

# 8 Cột định danh và đích sống còn AFT
ID_AND_TARGET_COLS = [
    "NACCID", "LANDMARK_DATE", "MRI_DATE", "event",
    "left_days", "right_days", "left_time", "right_time"
]

# Tải động bộ biến lâm sàng cốt lõi sạch từ Artifact của Mô-đun 00 (Zero Leakage)
MANIFEST_CLINICAL = AUDIT_DIR / "clean_clinical_core_manifest.json"
if not MANIFEST_CLINICAL.exists():
    raise FileNotFoundError(
        f"FATAL: Không tìm thấy artifact tuyển chọn lâm sàng tại: {MANIFEST_CLINICAL}. "
        "Vui lòng chạy 00_reselect_clean_clinical_core.py trước!"
    )
with open(MANIFEST_CLINICAL, "r", encoding="utf-8") as f:
    _c_manifest = json.load(f)
CLINICAL_CORE = _c_manifest["clinical_core_features"]
print(f"[Clinical Core] Đã nạp thành công {len(CLINICAL_CORE)} biến lâm sàng từ: {MANIFEST_CLINICAL.name}")

# Whitelist cứng 133 đặc trưng MRI ứng viên (FreeSurfer ROIs bao gồm thể tích và độ dày vỏ não, loại trừ NACCICV)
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

# Bộ tham số tham chiếu chuẩn mực (REF_PARAMS)
REF_PARAMS = {
    "objective": "survival:aft", "eval_metric": "aft-nloglik", "tree_method": "hist",
    "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 0.8,
    "max_depth": 3, "learning_rate": 0.03, "reg_lambda": 10.0, "reg_alpha": 0.1,
    "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8,
    "nthread": 4, "seed": 42
}


def compute_input_manifest(folds_dir: Path) -> dict:
    """Tính mã băm SHA-256 cho toàn bộ 40 tệp CSV đầu vào của feature selection."""
    hasher = hashlib.sha256()
    file_hashes = {}
    for o in range(1, OUTER_SPLITS + 1):
        o_dir = folds_dir / f"outer_fold_{o}"
        for i in range(1, INNER_SPLITS + 1):
            for name in [f"inner_fold_{i}_train.csv", f"inner_fold_{i}_val.csv"]:
                p = o_dir / name
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                file_hashes[f"outer_{o}/{name}"] = h
                hasher.update(h.encode())
    return {
        "aggregate_input_hash": hasher.hexdigest(),
        "total_files": len(file_hashes),
        "file_hashes": file_hashes
    }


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


def validate_and_prepare_dmatrix(df: pd.DataFrame, features: list) -> xgb.DMatrix:
    if not ("left_days" in df.columns and "right_days" in df.columns and "event" in df.columns):
        raise ValueError("Thiếu một trong các cột bắt buộc: left_days, right_days, event!")
    left = df["left_days"].to_numpy(dtype=float)
    right = df["right_days"].to_numpy(dtype=float)
    X = df[features].copy().replace([np.inf, -np.inf], np.nan)
    dm = xgb.DMatrix(X, feature_names=features, missing=np.nan)
    dm.set_float_info("label_lower_bound", left)
    dm.set_float_info("label_upper_bound", right)
    return dm


def predict_survival(model: xgb.Booster, dm: xgb.DMatrix, time_grid: np.ndarray,
                     best_round: int, distribution: str = "normal", scale: float = 0.8) -> np.ndarray:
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


def compute_ibs(df: pd.DataFrame, surv_matrix: np.ndarray, time_grid: np.ndarray) -> float:
    """Ambiguous-Exclusion Integrated Brier Score trên tập bệnh nhân xác định được trạng thái (ưu tiên right_days <= t cho biến cố chính xác)."""
    validate_survival_evaluator_inputs(df, surv_matrix, time_grid)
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
        raise ValueError(f"LỖI: IBS grid có {len(bad_idx)}/{len(time_grid)} mốc không hợp lệ (sum_w == 0 hoặc NaN)!")
    integral_bs = trapezoid(bs_grid, time_grid)
    return float(integral_bs / (time_grid[-1] - time_grid[0]))


def run_nested_feature_selection(recompute: bool = False):
    print("=" * 85)
    print("MÔ-ĐUN 3: TUYỂN CHỌN ĐẶC TRƯNG LỒNG NHAU THỰC SỰ (TRULY NESTED PER-OUTER-FOLD)")
    print("=" * 85)

    sample_df = pd.read_csv(FOLDS_DIR / "outer_fold_1" / "outer_train.csv")
    # Kiểm tra bắt buộc đầy đủ 133 đặc trưng MRI ứng viên (FreeSurfer ROIs) theo Whitelist chuẩn protocol
    missing_candidates = sorted(set(FREESURFER_MRI_CANDIDATES_133) - set(sample_df.columns))
    if missing_candidates:
        raise ValueError(f"LỖI: Thiếu {len(missing_candidates)} đặc trưng MRI ứng viên theo protocol: {missing_candidates}")
    raw_mri_candidates = list(FREESURFER_MRI_CANDIDATES_133)
    print(f"Tổng số đặc trưng MRI ứng viên (FreeSurfer ROIs): {len(raw_mri_candidates)} (Đầy đủ 100% Whitelist)")

    summary_file = AUDIT_DIR / "mri_1se_summary.json"
    ranks_file = AUDIT_DIR / "mri_pfi_fold_ranks.csv"
    consensus_file = AUDIT_DIR / "mri_pfi_consensus.csv"
    manifest_file = AUDIT_DIR / "mri_feature_selection_manifest.json"
    schema_file = AUDIT_DIR / "mri_selected_dataset_schema.json"

    # Tính chữ ký dữ liệu đầu vào và tham số hiện tại (bao gồm SHA-256 mã nguồn Evaluator để khóa cache L04)
    input_manifest = compute_input_manifest(FOLDS_DIR)
    # Chữ ký mã nguồn toàn diện: bao phủ 100% logic validator, DMatrix, dự báo, AE-IBS evaluator và toàn bộ selection pipeline
    selection_source = (
        inspect.getsource(validate_survival_evaluator_inputs) +
        inspect.getsource(validate_and_prepare_dmatrix) +
        inspect.getsource(predict_survival) +
        inspect.getsource(compute_ibs) +
        inspect.getsource(run_nested_feature_selection)
    )
    selection_code_hash = hashlib.sha256(selection_source.encode("utf-8")).hexdigest()
    current_cache_signature = {
        "feature_selection_version": FEATURE_SELECTION_VERSION,
        "aggregate_input_hash": input_manifest["aggregate_input_hash"],
        "candidate_K": CANDIDATE_K,
        "ref_params": REF_PARAMS,
        "clinical_core_features": CLINICAL_CORE,
        "mri_candidates_count": len(raw_mri_candidates),
        "mri_candidates_hash": hashlib.sha256(",".join(raw_mri_candidates).encode()).hexdigest(),
        "metric": "AE-IBS",
        "selection_code_hash": selection_code_hash,
        "time_grid_start_years": float(T_START / DAYS_PER_YEAR),
        "time_grid_end_years": float(T_END / DAYS_PER_YEAR),
        "time_grid_points": len(TIME_GRID),
        "n_permutations": N_PERMUTATIONS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "random_seed": 42
    }

    # Kiểm tra tính hợp lệ của Cache theo nguyên tắc Fail-Closed (L04)
    cache_is_valid = False
    if not recompute and summary_file.exists() and ranks_file.exists() and consensus_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
            cached_sig = cached_data.get("cache_signature", {})

            # BẮT BUỘC phải có 'selection_code_hash' và khớp chính xác 100% với mã nguồn hiện hành (Fail-Closed)
            if "selection_code_hash" not in cached_sig:
                print("  [Audit Cache Cảnh báo] Cache hiện tại thiếu chữ ký mã nguồn 'selection_code_hash'. Bị từ chối theo nguyên tắc Fail-Closed!")
                cache_is_valid = False
            elif cached_sig.get("selection_code_hash") != current_cache_signature["selection_code_hash"]:
                print("  [Audit Cache Cảnh báo] 'selection_code_hash' không khớp với mã nguồn hiện hành. Bị từ chối theo nguyên tắc Fail-Closed!")
                cache_is_valid = False
            elif cached_sig != current_cache_signature:
                print("  [Audit Cache Cảnh báo] Chữ ký tham số hoặc dữ liệu không khớp hoàn toàn với cấu hình hiện tại!")
                cache_is_valid = False
            else:
                # Kiểm tra đầy đủ 5 outer folds và toàn bộ candidate K
                folds_data = cached_data.get("folds", {})
                all_folds_ok = (len(folds_data) == OUTER_SPLITS)
                for f_idx in range(1, OUTER_SPLITS + 1):
                    f_key = f"outer_fold_{f_idx}"
                    if f_key not in folds_data:
                        all_folds_ok = False
                        break
                    f_info = folds_data[f_key]
                    if "k_ibs_folds" not in f_info:
                        all_folds_ok = False
                        break
                    for K in CANDIDATE_K:
                        k_str = str(K)
                        if k_str not in f_info["k_ibs_folds"]:
                            all_folds_ok = False
                            break
                        k_vals = f_info["k_ibs_folds"][k_str]
                        if len(k_vals) != INNER_SPLITS or not all(np.isfinite(v) for v in k_vals):
                            all_folds_ok = False
                            break
                    if not all_folds_ok:
                        break
                if all_folds_ok:
                    cache_is_valid = True
        except Exception:
            cache_is_valid = False

    if cache_is_valid:
        print("  [Audit Cache] Xác thực chữ ký dữ liệu đầu vào (SHA-256) và tham số hoàn toàn khớp 100%. Nạp trực tiếp...")
        summary_1se_export = cached_data
        df_pfi_all = pd.read_csv(ranks_file)
        df_consensus = pd.read_csv(consensus_file)
        outer_1se_results = summary_1se_export["folds"]
        final_k_star = summary_1se_export["median_k_star"]
        consensus_top_mri = summary_1se_export["consensus_selected_mri"]

        # Tự động phục hồi mri_feature_selection_manifest.json nếu bị thiếu khi cache hợp lệ
        if not manifest_file.exists():
            with open(manifest_file, "w", encoding="utf-8") as f_man:
                json.dump(input_manifest, f_man, indent=2, ensure_ascii=False)
            print(f"  [Cache Self-Healing] Đã tự động phục hồi manifest: {manifest_file.name}", flush=True)

        # Tự động nâng cấp consensus_file đủ 133 đặc trưng nếu cache cũ chỉ lưu 20 dòng
        if len(df_consensus) < len(FREESURFER_MRI_CANDIDATES_133):
            consensus_pfi_series = df_pfi_all.groupby("feature")["mean_delta_ibs"].mean().sort_values(ascending=False)
            consensus_pfi_records = [{"rank": r, "feature": f, "mean_delta_ibs": float(s)} for r, (f, s) in enumerate(consensus_pfi_series.items(), 1)]
            df_consensus = pd.DataFrame(consensus_pfi_records)
            df_consensus.to_csv(consensus_file, index=False)
            print(f"  [Cache Self-Healing] Đã tự động nâng cấp {consensus_file.name} lên đầy đủ {len(df_consensus)} đặc trưng!", flush=True)
    else:
        if not recompute:
            print("  [Cache Miss / Signature Update] Chữ ký dữ liệu đầu vào hoặc cấu hình PFI/1-SE chưa có/không khớp.")
            print("  => Khởi chạy tính toán chuẩn xác trên 20 Inner Folds...")
        else:
            print("  [Cờ --recompute] Người dùng yêu cầu tính toán lại toàn diện từ đầu...")
            print("  => Xóa toàn bộ checkpoint cũ để tính toán mới 100%...")
            for f_idx in range(1, OUTER_SPLITS + 1):
                ckpt_p = AUDIT_DIR / f".pfi_checkpoint_outer_{f_idx}.json"
                if ckpt_p.exists():
                    try:
                        ckpt_p.unlink()
                    except Exception:
                        pass

        t_start = time.time()
        outer_fold_rankings = {}
        outer_pfi_records = []
        outer_1se_results = {}

        for o_fold in range(1, OUTER_SPLITS + 1):
            print(f"\n{'='*30} OUTER FOLD {o_fold}/5 {'='*30}")
            o_dir = FOLDS_DIR / f"outer_fold_{o_fold}"
            full_pool = CLINICAL_CORE + raw_mri_candidates

            # Kiểm tra checkpoint cho outer fold: Bắt buộc khớp cache_signature và không chạy dưới cờ recompute
            checkpoint_file = AUDIT_DIR / f".pfi_checkpoint_outer_{o_fold}.json"
            if not recompute and checkpoint_file.exists():
                try:
                    with open(checkpoint_file, "r", encoding="utf-8") as f:
                        ckpt = json.load(f)
                    ckpt_sig = ckpt.get("cache_signature")
                    ckpt_fold = ckpt.get("o_fold")
                    ckpt_ranked = ckpt.get("fold_ranked")
                    ckpt_1se = ckpt.get("outer_1se_result")
                    ckpt_records = ckpt.get("outer_pfi_records")

                    # Kiểm tra tính toàn vẹn đầy đủ của cấu trúc checkpoint trước khi cập nhật bất kỳ trạng thái nào
                    is_valid_ckpt = (
                        ckpt_sig == current_cache_signature
                        and ckpt_fold == o_fold
                        and isinstance(ckpt_ranked, list)
                        and len(ckpt_ranked) > 0
                        and isinstance(ckpt_1se, dict)
                        and "k_star" in ckpt_1se
                        and ckpt_1se["k_star"] is not None
                        and isinstance(ckpt_records, list)
                        and len(ckpt_records) > 0
                    )

                    if is_valid_ckpt:
                        # Transactional commit: Chỉ cập nhật trạng thái khi đã xác thực 100% cấu trúc
                        outer_fold_rankings[o_fold] = ckpt_ranked
                        outer_1se_results[f"outer_fold_{o_fold}"] = ckpt_1se
                        outer_pfi_records.extend(ckpt_records)
                        print(f"  [Checkpoint Valid] Outer Fold {o_fold} khớp signature hoàn toàn (K* = {ckpt_1se['k_star']}). Nạp ngay!")
                        continue
                    else:
                        print(f"  [Checkpoint Invalidation] Checkpoint fold {o_fold} không hợp lệ hoặc signature không khớp (dữ liệu/tham số đã thay đổi), tiến hành tính lại...")
                except Exception as e:
                    print(f"  [Checkpoint Warn] Không thể đọc checkpoint fold {o_fold}: {e}, sẽ tính lại...")

            # Tiền nạp 4 cặp inner fold DataFrames vào bộ nhớ (tránh đọc đĩa lặp lại)
            inner_dfs = {}
            for i_fold in range(1, INNER_SPLITS + 1):
                inner_dfs[i_fold] = {
                    "tr": pd.read_csv(o_dir / f"inner_fold_{i_fold}_train.csv"),
                    "va": pd.read_csv(o_dir / f"inner_fold_{i_fold}_val.csv"),
                }

            # Bước A: Permutation Feature Importance (PFI) trên 4 Inner Folds
            inner_pfi_deltas = {feat: [] for feat in raw_mri_candidates}
            for i_fold in range(1, INNER_SPLITS + 1):
                t_inner = time.time()
                df_tr = inner_dfs[i_fold]["tr"]
                df_va = inner_dfs[i_fold]["va"]

                dtr = validate_and_prepare_dmatrix(df_tr, full_pool)
                dva = validate_and_prepare_dmatrix(df_va, full_pool)

                bst = xgb.train(REF_PARAMS, dtr, num_boost_round=NUM_BOOST_ROUND, evals=[(dva, "val")], early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbose_eval=False)
                best_round = int(bst.best_iteration) + 1

                surv_base = predict_survival(bst, dva, TIME_GRID, best_round,
                                             distribution=REF_PARAMS["aft_loss_distribution"],
                                             scale=REF_PARAMS["aft_loss_distribution_scale"])
                base_ibs = compute_ibs(df_va, surv_base, TIME_GRID)

                rng = np.random.RandomState(42 + o_fold * 10 + i_fold)
                n_va = len(df_va)
                X_va_base = df_va[full_pool].to_numpy(dtype=float)
                X_va_base[np.isinf(X_va_base)] = np.nan
                feat_indices = {feat: idx for idx, feat in enumerate(full_pool)}

                # Tiền tính toán ma trận trọng số và trạng thái phục vụ tính toán theo lô (Batch Vectorized IBS)
                va_left_2d = df_va["left_days"].astype(float).values[:, None]
                va_right_2d = df_va["right_days"].astype(float).values[:, None]
                T_grid = TIME_GRID[None, :]
                va_mask = (va_left_2d < T_grid) & (va_right_2d > T_grid)
                va_weight = (1.0 - va_mask.astype(float))[None, :, :]  # shape (1, n_va, 99)
                va_status = ((va_left_2d >= T_grid) & (va_right_2d > T_grid)).astype(float)[None, :, :]  # shape (1, n_va, 99)
                sum_w = np.sum(va_weight, axis=1)  # shape (1, 99)
                if not (sum_w > 0).all():
                    zero_idx = np.where(sum_w <= 0)[1]
                    raise ValueError(f"LỖI: Trọng số sum_w = 0 tại {len(zero_idx)} mốc thời gian trong PFI (Outer {o_fold}, Inner {i_fold})!")

                dist_name = REF_PARAMS["aft_loss_distribution"]
                scale_val = REF_PARAMS["aft_loss_distribution_scale"]

                # Lọc nhanh các đặc trưng có tham gia phân nhánh cây (Used Features Filter)
                # Biến không xuất hiện trong bất kỳ node nào của cây có delta IBS chính xác bằng 0.0
                bst_used_features = set(bst.get_score(importance_type="weight").keys())

                for feat in raw_mri_candidates:
                    if feat not in bst_used_features:
                        inner_pfi_deltas[feat].append(0.0)
                        continue

                    col_idx = feat_indices[feat]
                    orig_col = X_va_base[:, col_idx]

                    # Gộp toàn bộ 30 lượt hoán vị vào 1 ma trận duy nhất (tăng tốc gấp 30 lần)
                    X_tile = np.tile(X_va_base, (N_PERMUTATIONS, 1))
                    for rep in range(N_PERMUTATIONS):
                        X_tile[rep * n_va : (rep + 1) * n_va, col_idx] = rng.permutation(orig_col)

                    dm_batch = xgb.DMatrix(X_tile, feature_names=full_pool, missing=np.nan)
                    pred_T = bst.predict(dm_batch, iteration_range=(0, int(best_round)))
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
                    surv_all = np.clip(surv_all, 0.0, 1.0).reshape(N_PERMUTATIONS, n_va, len(TIME_GRID))

                    # Vectorized AE-IBS song song cho toàn bộ 30 hoán vị
                    sq_err = np.square(surv_all - va_status) * va_weight
                    sum_sq = np.sum(sq_err, axis=1)
                    bs_grid = np.divide(sum_sq, sum_w, out=np.full_like(sum_sq, np.nan, dtype=float), where=sum_w > 0)
                    if not np.all(np.isfinite(bs_grid)):
                        raise ValueError(f"LỖI: bs_grid chứa NaN/inf trong PFI đặc trưng {feat} (Outer {o_fold}, Inner {i_fold})!")
                    integral_bs = trapezoid(bs_grid, TIME_GRID, axis=-1) / (TIME_GRID[-1] - TIME_GRID[0])
                    inner_pfi_deltas[feat].append(float(np.mean(integral_bs - base_ibs)))
                    del dm_batch, X_tile, pred_T, surv_all

                del bst, dtr, dva, surv_base
                gc.collect()
                print(f"  [Outer {o_fold}/5] Inner Fold {i_fold}/4 hoàn tất: PFI ({len(bst_used_features)} active / 133 vùng não, {time.time()-t_inner:.1f}s)", flush=True)

            mean_fold_pfi = {feat: float(np.mean(inner_pfi_deltas[feat])) for feat in raw_mri_candidates}
            fold_ranked = sorted(mean_fold_pfi.keys(), key=lambda x: mean_fold_pfi[x], reverse=True)
            outer_fold_rankings[o_fold] = fold_ranked

            for r, feat in enumerate(fold_ranked, 1):
                outer_pfi_records.append({
                    "outer_fold": o_fold, "rank": r, "feature": feat, "mean_delta_ibs": mean_fold_pfi[feat]
                })

            # Bước B: Luật 1-SE Rule per outer fold (Lưu toàn bộ 4 inner points của mỗi K)
            k_ibs_means = {}
            k_ibs_folds = {}
            for K in CANDIDATE_K:
                feats_k = CLINICAL_CORE + fold_ranked[:K]
                ibs_inner_list = []
                for i_fold in range(1, INNER_SPLITS + 1):
                    df_tr = inner_dfs[i_fold]["tr"]
                    df_va = inner_dfs[i_fold]["va"]
                    dtr = validate_and_prepare_dmatrix(df_tr, feats_k)
                    dva = validate_and_prepare_dmatrix(df_va, feats_k)
                    bst = xgb.train(REF_PARAMS, dtr, num_boost_round=NUM_BOOST_ROUND, evals=[(dva, "val")], early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbose_eval=False)
                    best_round = int(bst.best_iteration) + 1
                    surv = predict_survival(bst, dva, TIME_GRID, best_round,
                                            distribution=REF_PARAMS["aft_loss_distribution"],
                                            scale=REF_PARAMS["aft_loss_distribution_scale"])
                    ibs = compute_ibs(df_va, surv, TIME_GRID)
                    ibs_inner_list.append(ibs)
                    del bst, dtr, dva, surv

                k_ibs_means[str(K)] = float(np.mean(ibs_inner_list))
                k_ibs_folds[str(K)] = [float(val) for val in ibs_inner_list]
                print(f"  [Outer {o_fold}/5] 1-SE Đánh giá K={K:2d}: Mean IBS = {k_ibs_means[str(K)]:.6f}", flush=True)

            best_k_min = int(min(k_ibs_means, key=lambda k: k_ibs_means[k]))
            min_ibs = k_ibs_means[str(best_k_min)]
            se_val = float(np.std(k_ibs_folds[str(best_k_min)], ddof=1) / np.sqrt(INNER_SPLITS))
            threshold_1se = min_ibs + se_val

            k_star = None
            for K in CANDIDATE_K:
                if k_ibs_means[str(K)] <= threshold_1se:
                    k_star = K
                    break

            selected_mri_fold = fold_ranked[:k_star]
            outer_1se_results[f"outer_fold_{o_fold}"] = {
                "k_min": best_k_min,
                "min_mean_ibs": min_ibs,
                "se": se_val,
                "threshold_1se": threshold_1se,
                "k_star": k_star,
                "k_ibs_means": k_ibs_means,
                "k_ibs_folds": k_ibs_folds,  # Lưu đủ 4 điểm inner để tái tính SE
                "selected_mri": selected_mri_fold
            }
            print(f"  => Fold {o_fold}: K* = {k_star} (K_min = {best_k_min}) -> Panel ({len(selected_mri_fold)} MRI): {selected_mri_fold}")

            # Lưu checkpoint từng outer fold để tăng tính bền bỉ và tái sử dụng
            ckpt_data = {
                "cache_signature": current_cache_signature,
                "o_fold": o_fold,
                "fold_ranked": fold_ranked,
                "outer_1se_result": outer_1se_results[f"outer_fold_{o_fold}"],
                "outer_pfi_records": [r for r in outer_pfi_records if r["outer_fold"] == o_fold]
            }
            with open(checkpoint_file, "w", encoding="utf-8") as f:
                json.dump(ckpt_data, f, indent=2, ensure_ascii=False)

        # Dọn dẹp checkpoint tạm sau khi 5 folds hoàn tất thành công
        for f_idx in range(1, OUTER_SPLITS + 1):
            ckpt_p = AUDIT_DIR / f".pfi_checkpoint_outer_{f_idx}.json"
            if ckpt_p.exists():
                try:
                    ckpt_p.unlink()
                except Exception:
                    pass

        df_pfi_all = pd.DataFrame(outer_pfi_records)
        consensus_pfi = df_pfi_all.groupby("feature")["mean_delta_ibs"].mean().sort_values(ascending=False)
        k_star_list = [outer_1se_results[f"outer_fold_{f}"]["k_star"] for f in range(1, OUTER_SPLITS + 1)]
        final_k_star = int(np.round(np.median(k_star_list)))
        consensus_top_mri = list(consensus_pfi.head(final_k_star).index)

        # Lưu Audit & Manifest (Toàn bộ 133 đặc trưng xếp hạng theo điểm PFI đồng thuận toàn DEV)
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        consensus_pfi_records = [{"rank": r, "feature": f, "mean_delta_ibs": float(s)} for r, (f, s) in enumerate(consensus_pfi.items(), 1)]
        pd.DataFrame(consensus_pfi_records).to_csv(consensus_file, index=False)
        df_pfi_all.to_csv(ranks_file, index=False)

        summary_1se_export = {
            "cache_signature": current_cache_signature,
            "candidate_K": CANDIDATE_K,
            "folds": outer_1se_results,
            "median_k_star": final_k_star,
            "consensus_selected_mri": consensus_top_mri
        }
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary_1se_export, f, indent=2, ensure_ascii=False)

        # Lưu bảng kê khai nguồn gốc (Manifest)
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(input_manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 85)
    print("BẢNG TỔNG HỢP K* VÀ PANEL MRI RIÊNG TỪNG FOLD (TRULY NESTED):")
    print("=" * 85)
    all_selected_union = set()
    per_fold_panels_export = {}
    for f in range(1, OUTER_SPLITS + 1):
        f_key = f"outer_fold_{f}"
        f_info = outer_1se_results[f_key]
        f_k = f_info["k_star"]
        f_mri = f_info["selected_mri"]
        all_selected_union.update(f_mri)
        per_fold_panels_export[f_key] = f_mri
        print(f"  • Outer Fold {f}: K* = {f_k} | Panel: {f_mri}")

    all_selected_union.update(consensus_top_mri)
    union_mri_features = sorted(list(all_selected_union))
    print(f"\n  🎯 Consensus toàn DEV (để refit Holdout): K* = {final_k_star} | Panel: {consensus_top_mri}")
    print(f"  📦 Hợp (Union) tất cả các panel riêng ({len(union_mri_features)} MRI): {union_mri_features}")

    # -------------------------------------------------------------------------
    # XUẤT TẬP DỮ LIỆU FUSION CHỨA TRỌN VẸN CÁC BIẾN CỦA TỪNG PANEL RIÊNG
    # -------------------------------------------------------------------------
    export_columns = ID_AND_TARGET_COLS + CLINICAL_CORE + union_mri_features
    print(f"\nTổng số cột xuất bản vào nested_folds_dynamic_mri_selected: {len(export_columns)} cột")
    print(f"  - 8 Cột ID & AFT Targets")
    print(f"  - {len(CLINICAL_CORE)} Cột Lâm sàng cốt lõi sạch (CLINICAL_CORE)")
    print(f"  - {len(union_mri_features)} Cột MRI (Hợp tất cả các panel của 5 outer folds và consensus)")

    # Lưu Dataset Schema Manifest phục vụ kiểm định động ở Module 04
    schema_manifest = {
        "dataset_name": "nested_folds_dynamic_mri_selected",
        "total_columns": len(export_columns),
        "column_names": export_columns,
        "id_and_target_cols": ID_AND_TARGET_COLS,
        "clinical_core_features": CLINICAL_CORE,
        "union_mri_features": union_mri_features,
        "per_fold_panels": per_fold_panels_export,
        "consensus_panel": consensus_top_mri,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(schema_file, "w", encoding="utf-8") as f:
        json.dump(schema_manifest, f, indent=2, ensure_ascii=False)

    # Xuất bản nguyên tử (Atomic Directory Export): Xuất vào thư mục staging tạm, kiểm tra toàn vẹn đủ 52 tệp rồi mới publish
    staging_dir = OUTPUT_SELECTED_DIR.parent / ".nested_folds_dynamic_mri_selected_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    total_exported = 0
    for outer in range(1, OUTER_SPLITS + 1):
        in_o_dir = FOLDS_DIR / f"outer_fold_{outer}"
        out_o_dir = staging_dir / f"outer_fold_{outer}"
        out_o_dir.mkdir(parents=True, exist_ok=True)

        for fname in ["outer_train.csv", "outer_val.csv"]:
            df = pd.read_csv(in_o_dir / fname)
            df[export_columns].to_csv(out_o_dir / fname, index=False)
            total_exported += 1

        for inner in range(1, INNER_SPLITS + 1):
            for fname in [f"inner_fold_{inner}_train.csv", f"inner_fold_{inner}_val.csv"]:
                df = pd.read_csv(in_o_dir / fname)
                df[export_columns].to_csv(out_o_dir / fname, index=False)
                total_exported += 1

    in_h_dir = FOLDS_DIR / "holdouts"
    out_h_dir = staging_dir / "holdouts"
    out_h_dir.mkdir(parents=True, exist_ok=True)

    for h_name in ["dynamic_mri_val.csv", "dynamic_mri_test.csv"]:
        df_h = pd.read_csv(in_h_dir / h_name)
        df_h[export_columns].to_csv(out_h_dir / h_name, index=False)
        total_exported += 1
        print(f"  [Holdout Exported] {h_name}: {df_h.shape[0]} rows x {len(export_columns)} cols")

    # Kiểm tra nghiệm thu toàn vẹn 52 tệp CSV trước khi publish chính thức (Fail-Closed Publishing)
    if total_exported != 52:
        shutil.rmtree(staging_dir)
        raise RuntimeError(f"[LỖI XUẤT BẢN]: Chỉ xuất được {total_exported}/52 tệp CSV. Đã hủy bỏ thao tác xuất bản để bảo vệ dữ liệu cũ!")

    # Sau khi 52 tệp đều xuất thành công trọn vẹn, tráo đổi thư mục nguyên tử
    if OUTPUT_SELECTED_DIR.exists():
        shutil.rmtree(OUTPUT_SELECTED_DIR)
    staging_dir.rename(OUTPUT_SELECTED_DIR)

    print(f"\n[Hoàn thành] Đã xuất {total_exported} tệp CSV chính thức tại: {OUTPUT_SELECTED_DIR.resolve()}")
    print(f"  - Schema manifest đã lưu tại: {schema_file.name}")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    recomp = "--recompute" in sys.argv
    run_nested_feature_selection(recompute=recomp)
