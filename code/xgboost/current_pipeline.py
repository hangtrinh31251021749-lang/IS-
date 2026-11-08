"""

================================================================================

DYNAMIC LANDMARK: FULL NESTED SELECTION & HPO (AUDITED 1-SE & N_USABLE REPORT)

Protocol khoa học chuẩn mực:

- 5 Outer Folds × 4 Inner Group CV theo NACCID (100% Patient-Level Isolation)

- Giai đoạn A: Chọn cấu hình bằng 1-SE Rule chuẩn mực (Step 15B của Baseline)

- Giai đoạn B: HPO 30 candidate configurations theo Min Mean IBS (Step 14 của Baseline)

- Giai đoạn C: Refit trên 100% dữ liệu Outer Train và đánh giá trên Outer Validation

- Target Bounds: Vectorized checks (left >= 0, right > left, right=inf khi event=0)

- Estimand: Pre-specified Ambiguous-Exclusion IBS (AE-IBS) tích phân đúng 1.0 -> 5.0 năm (4.0y span)
  cho dữ liệu interval-censored (khác biệt toán học với IPCW-IBS cho right-censored).

- Báo cáo chẩn đoán: Bổ sung get_n_usable (@1y, @3y, @5y) và Patient-Level Sensitivity IBS.

- Kiểm soát Data Leakage: Cung cấp 2 chế độ feature selection:
  1) 'baseline_aligned' (mặc định): Cố định C1 từ Baseline DEV để đối chiếu trực tiếp benchmark,
     công bố rõ giới hạn phương pháp luận về nguy cơ lạc quan nhẹ từ tiền lựa chọn đặc trưng.
  2) 'nested_inner_cv': Tái chọn đặc trưng hoàn toàn độc lập bên trong từng Outer Train fold.

- Tái lập & Kiểm toán Nghiêm ngặt: Xác thực băm SHA-256 (16 ký tự) cho dữ liệu 10 tệp,
  không gian HPO, mã nguồn script và kiểm tra tương thích phiên bản XGBoost.

- Independent Held-out TEST: Tích hợp mô-đun đánh giá độc lập trên tập TEST (4,045 lượt khám / 1,827 BN).

================================================================================

"""



import sys
import os
import json
import hashlib
import time

import warnings

import gc

from pathlib import Path



import numpy as np

import pandas as pd

import scipy.stats as stats

from scipy.integrate import trapezoid

import xgboost as xgb

from sklearn.model_selection import ParameterSampler



warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):

    sys.stdout.reconfigure(encoding="utf-8")



# ==============================================================================

# 1. CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU & THƯ MỤC ARTIFACTS (CHUẨN DATA V2)

# ==============================================================================

BASE_CANDIDATES = [

    Path(__file__).resolve().parent if "__file__" in globals() else Path("."),

    Path("."),

    Path.cwd(),

]

BASE_DIR = next(

    (

        p for p in BASE_CANDIDATES

        if (p / "data_v2-20261024T083809Z-1-001" / "data_v2").exists()

        or (p / "nested_folds_dynamic-20261004T135328Z-1-001").exists()

    ),

    BASE_CANDIDATES[0],

)

DATA_V2_CANDIDATES = [

    BASE_DIR / "data_v2-20261024T083809Z-1-001" / "data_v2",

    BASE_DIR / "data_v2",

    BASE_DIR,

]

DATA_V2_ROOT = next(

    (p for p in DATA_V2_CANDIDATES if (p / "nested_folds_dynamic-20261004T135328Z-1-001" / "nested_folds_dynamic").exists()),

    BASE_DIR,

)

DYNAMIC_DIR = DATA_V2_ROOT / "nested_folds_dynamic-20261004T135328Z-1-001" / "nested_folds_dynamic"

OUT_DIR = BASE_DIR / "dynamic_landmark_artifacts_16feats"

OUT_DIR.mkdir(parents=True, exist_ok=True)



if not DYNAMIC_DIR.exists():
    raise FileNotFoundError(f"FATAL: Không tìm thấy thư mục dữ liệu tại: {DYNAMIC_DIR}")



# ==============================================================================

# 2. ĐỊNH NGHĨA 5 CẤU HÌNH ĐẶC TRƯNG LỒNG NHAU (C1 -> C5)

# ==============================================================================

C1_CLINICAL_CORE = [

    'CDRSUM', 'COG_ZSCORE', 'ANIMALS', 'TRAILB', 'NACCNE4S', 

    'NACCAGE', 'STROKE', 'RACE_White', 'NACCBMI', 'NACCMCIM', 

    'EDUC', 'NACCHISP', 'RACE_Black', 'TRAILA', 'CVD',

    'years_since_MCI'

]

SLOPE_FEATURES = ['CDRSUM_slope', 'COG_ZSCORE_slope', 'ANIMALS_slope', 'TRAILA_slope', 'TRAILB_slope']

PREV_FEATURES = ['CDRSUM_prev', 'COG_ZSCORE_prev', 'ANIMALS_prev', 'TRAILA_prev', 'TRAILB_prev']

FROM_BASE_FEATURES = ['CDRSUM_from_baseline', 'COG_ZSCORE_from_baseline', 'ANIMALS_from_baseline', 'TRAILA_from_baseline', 'TRAILB_from_baseline']

HISTORY_FEATURES = ['num_previous_visits']



CONFIGURATIONS = {

    "C1_Clinical_Core": C1_CLINICAL_CORE,                                                          # 16 features

    "C2_Plus_Slope":    C1_CLINICAL_CORE + SLOPE_FEATURES,                                         # 21 features

    "C3_Plus_Prev":     C1_CLINICAL_CORE + SLOPE_FEATURES + PREV_FEATURES,                         # 26 features

    "C4_Plus_FromBase": C1_CLINICAL_CORE + SLOPE_FEATURES + PREV_FEATURES + FROM_BASE_FEATURES,   # 31 features

    "C5_Plus_History":  C1_CLINICAL_CORE + SLOPE_FEATURES + PREV_FEATURES + FROM_BASE_FEATURES + HISTORY_FEATURES # 32 features

}

CLINICAL_CANDIDATE_POOL = [
    'CDRSUM', 'COG_ZSCORE', 'ANIMALS', 'TRAILB', 'NACCNE4S', 
    'NACCAGE', 'STROKE', 'RACE_White', 'NACCBMI', 'NACCMCIM', 
    'EDUC', 'NACCHISP', 'RACE_Black', 'TRAILA', 'CVD',
    'HYPERTEN', 'HYPERCHO', 'DIABETES', 'CVAFIB', 'CVHATT', 
    'DEP', 'ANXIET', 'PARK', 'NACCFAM', 'NACCMCIL', 'NACCMCIA', 
    'NACCMCIE', 'NACCMCIV', 'MEDS', 'OTHCOG', 'RACE_Other'
]

def build_configurations(clinical_core):
    """Xây dựng 5 cấu hình động C1-C5 từ một tập clinical core bất kỳ."""
    core = list(clinical_core)
    return {
        "C1_Clinical_Core": core,
        "C2_Plus_Slope":    core + SLOPE_FEATURES,
        "C3_Plus_Prev":     core + SLOPE_FEATURES + PREV_FEATURES,
        "C4_Plus_FromBase": core + SLOPE_FEATURES + PREV_FEATURES + FROM_BASE_FEATURES,
        "C5_Plus_History":  core + SLOPE_FEATURES + PREV_FEATURES + FROM_BASE_FEATURES + HISTORY_FEATURES
    }



# ==============================================================================

# 3. SEARCH SPACE HPO (30 CANDIDATE CONFIGURATIONS, SEED=42)

# ==============================================================================

PARAM_SPACE = {

    "max_depth":                    [2, 3, 4],

    "learning_rate":                [0.02, 0.03, 0.05],

    "min_child_weight":             [3, 5, 10],

    "subsample":                    [0.7, 0.8, 0.9],

    "colsample_bytree":             [0.7, 0.8, 1.0],

    "gamma":                        [0.0, 0.1],

    "reg_alpha":                    [0.0, 0.1, 0.5],

    "reg_lambda":                   [1.0, 5.0, 10.0, 20.0],

    "aft_loss_distribution":        ["normal", "logistic", "extreme"],

    "aft_loss_distribution_scale":  [0.8, 1.0, 1.2, 1.5, 2.0],

}

sampler = ParameterSampler(PARAM_SPACE, n_iter=30, random_state=42)

HPO_CONFIGS = list(sampler)

for idx, cfg in enumerate(HPO_CONFIGS):

    cfg["config_id"] = idx + 1



REF_PARAMS = {

    "objective": "survival:aft", "eval_metric": "aft-nloglik", "tree_method": "hist",

    "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 0.8,

    "max_depth": 3, "learning_rate": 0.03, "reg_lambda": 10.0, "reg_alpha": 0.1,

    "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, 

    "nthread": 2, "seed": 42

}



DAYS_PER_YEAR = 365.25

T_START = 1.0 * DAYS_PER_YEAR

T_END = 5.0 * DAYS_PER_YEAR

TOTAL_SPAN = T_END - T_START

TIME_GRID = np.linspace(T_START, T_END, 99)



# ==============================================================================

# 4. HÀM KIỂM TRA TARGET, TÍNH TOÁN N_USABLE VÀ IBS CHUẨN XÁC

# ==============================================================================

def validate_and_prepare_dmatrix(df, features):

    """Kiểm tra target bounds chặt chẽ bằng NumPy Vectorization và tạo DMatrix."""

    if not ("left_days" in df.columns and "right_days" in df.columns and "event" in df.columns):
        raise ValueError("LỖI: Thiếu cột target bắt buộc ('left_days', 'right_days', 'event')!")

    

    left = df["left_days"].to_numpy(dtype=float)

    right = df["right_days"].to_numpy(dtype=float)

    event = df["event"].to_numpy(dtype=float)



    if not np.isfinite(left).all():
        raise ValueError("LỖI: left_days chứa NaN hoặc inf!")

    if not (left >= 0).all():
        raise ValueError("LỖI: Có giá trị left_days < 0!")

    if not np.isin(event, [0.0, 1.0]).all():
        raise ValueError("LỖI: event chứa giá trị ngoài [0, 1]!")

    if np.isnan(right).any():
        raise ValueError("LỖI: right_days chứa NaN!")

    if not (right >= left).all():
        raise ValueError("LỖI: right_days < left_days!")



    is_event = (event == 1.0)

    is_censored = (event == 0.0)



    if not np.isfinite(right[is_event]).all():
        raise ValueError("LỖI: Event=1 nhưng right_days bị vô hạn!")

    if not (right[is_event] > left[is_event]).all():
        raise ValueError("LỖI: Event=1 nhưng right_days <= left_days!")

    if not np.isinf(right[is_censored]).all():
        raise ValueError("LỖI: Event=0 nhưng right_days không phải inf!")



    missing_cols = [c for c in features if c not in df.columns]

    if len(missing_cols) != 0:
        raise ValueError(f"LỖI: Thiếu cột đặc trưng: {missing_cols}")



    X = df[features].copy().replace([np.inf, -np.inf], np.nan)

    dm = xgb.DMatrix(X, feature_names=features, missing=np.nan)

    dm.set_float_info("label_lower_bound", left)

    dm.set_float_info("label_upper_bound", right)

    return dm



make_dmatrix = validate_and_prepare_dmatrix


def select_nested_clinical_features(inner_data_dict, candidate_pool=CLINICAL_CANDIDATE_POOL, top_k=15):
    """
    [GIẢI PHÁP CHO VẤN ĐỀ 1: TRULY NESTED PER-OUTER-FOLD FEATURE SELECTION]
    Tái chọn lọc đặc trưng lâm sàng phụ thuộc dữ liệu bên trong từng Outer Train fold bằng 4 Inner Folds.
    Đảm bảo 100% không rò rỉ (zero leakage) thông tin từ Outer Validation vào khâu feature selection.
    
    Quy trình:
    1. Huấn luyện mô hình XGBoost AFT nhanh trên từng inner train fold với tập candidate features.
    2. Đo lường tầm quan trọng (gain) của từng đặc trưng trên từng inner fold.
    3. Tính điểm trung bình cộng qua 4 inner folds để tạo bảng xếp hạng consensus nội bộ.
    4. Chọn Top-15 đặc trưng lâm sàng có điểm cao nhất, ghép cùng 'years_since_MCI' thành Clinical Core.
    """
    sample_df = inner_data_dict[1]["tr"]
    
    # [P1 KIỂM ĐỊNH BẮT BUỘC - Issue 2]: Bắt buộc biến thời gian 'years_since_MCI' và tối thiểu top_k ứng viên lâm sàng
    if "years_since_MCI" not in sample_df.columns:
        raise ValueError(
            "LỖI CẤU TRÚC ĐẶC TRƯNG: Dữ liệu huấn luyện inner folds thiếu biến thời gian bắt buộc 'years_since_MCI'!"
        )

    available_candidates = [c for c in candidate_pool if c in sample_df.columns]
    if len(available_candidates) < top_k:
        raise ValueError(
            f"LỖI CẤU TRÚC ĐẶC TRƯNG: Không đủ số lượng biến ứng viên lâm sàng khả dụng ({len(available_candidates)}/{top_k})! "
            f"Giao thức nghiên cứu yêu cầu tối thiểu {top_k} biến lâm sàng ứng viên để chọn ra Top-{top_k} Clinical Core."
        )
    
    scores = {feat: 0.0 for feat in available_candidates}
    for i_f in range(1, 5):
        dtr = validate_and_prepare_dmatrix(inner_data_dict[i_f]["tr"], available_candidates)
        dva = validate_and_prepare_dmatrix(inner_data_dict[i_f]["va"], available_candidates)
        bst = xgb.train(
            REF_PARAMS, dtr, num_boost_round=120,
            evals=[(dva, "val")], early_stopping_rounds=20, verbose_eval=False
        )
        fscore = bst.get_score(importance_type="gain")
        for feat in available_candidates:
            scores[feat] += fscore.get(feat, 0.0) / 4.0
        del bst, dtr, dva
    
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected_core = [feat for feat, _ in ranked[:top_k]]
    
    if "years_since_MCI" not in selected_core:
        selected_core.append("years_since_MCI")

    if len(selected_core) != top_k + 1:
        raise ValueError(
            f"LỖI CẤU TRÚC ĐẶC TRƯNG: Tập Clinical Core không đạt chuẩn {top_k + 1} đặc trưng ({len(selected_core)} != {top_k + 1})!"
        )
    return selected_core




def compute_feature_set_hash(features):

    # [BUG FIX A] Nâng cấp từ MD5-8 lên SHA-256-16 để tăng bảo mật, tránh collision.
    # [BACKWARD COMPAT] Checkpoints cũ (MD5-8, 8 chars) sẽ KHÔNG khớp với SHA-256-16 (16 chars).
    # Kết quả: is_hash_ok=False → fold sẽ được re-run (hành vi an toàn, không crash).
    """Tính hash 16 ký tự SHA-256 chuẩn hóa của tập đặc trưng đã sắp xếp.
    NOTE: Đã nâng cấp từ MD5-8 lên SHA-256-16 (Bug Fix A). Checkpoints cũ MD5-8 sẽ kích hoạt re-run.
    """

    import hashlib

    return hashlib.sha256(",".join(sorted(features)).encode("utf-8")).hexdigest()[:16]  # [BUG FIX A] MD5-8->SHA256-16



def compute_data_hash(fold_dir):

    """

    [BUG FIX A] Tính hash SHA-256 16 ký tự toàn diện của fold bao gồm cả 10 tệp CSV (Reviewer 3.1):
    [BACKWARD COMPAT] Checkpoints cũ lưu data_hash MD5-8 sẽ không khớp → fold re-run (safe behavior).

    - outer_train.csv, outer_val.csv

    - inner_fold_{1..4}_train.csv, inner_fold_{1..4}_val.csv

    Ném ngoại lệ FileNotFoundError nếu bất kỳ tệp nào bị thiếu để tránh silent failure.

    """

    import hashlib

    h = hashlib.sha256()  # [BUG FIX A] MD5-8->SHA256-16

    required_files = ["outer_train.csv", "outer_val.csv"]

    for i in range(1, 5):

        required_files.extend([f"inner_fold_{i}_train.csv", f"inner_fold_{i}_val.csv"])



    fold_path = Path(fold_dir)

    for fn in required_files:

        fp = fold_path / fn

        if not fp.exists():

            raise FileNotFoundError(f"FATAL: Thiếu tệp dữ liệu cần thiết cho việc kiểm toán fold: {fp}")

        h.update(fp.read_bytes())

    return h.hexdigest()[:16]  # [BUG FIX A] SHA256-16



def compute_code_hash(script_path=None):

    """[BUG FIX A] Tính hash SHA-256 16 ký tự của mã nguồn script (Reviewer 3.1).
    NOTE: Đã nâng cấp từ MD5-8. code_hash cũ sẽ không khớp nhưng chỉ gây WARN, không chặn (ACCEPT_CODE_DRIFT).
    """

    import hashlib

    if script_path is None:

        script_path = Path(__file__).resolve() if "__file__" in globals() else (Path(".") / "current_pipeline.py").resolve()

    p_sc = Path(script_path)

    if p_sc.exists():

        return hashlib.sha256(p_sc.read_bytes()).hexdigest()[:16]  # [BUG FIX A] MD5-8->SHA256-16

    return "CODE_FILE_NOT_FOUND"  # [BUG FIX A] Rõ ràng hơn "UNKNOWN"



def compute_hpo_space_hash(configs):

    """[BUG FIX A] Tính hash SHA-256 16 ký tự của search space HPO (Reviewer 3.1).
    NOTE: Đã nâng cấp từ MD5-8. Checkpoints cũ HPO hash MD5-8 sẽ kích hoạt re-run (safe).
    """

    import hashlib

    serialized = json.dumps([{k: v for k, v in sorted(c.items())} for c in configs], sort_keys=True)

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]  # [BUG FIX A] MD5-8->SHA256-16


BAD_MANIFEST_EXTS = (".backup", ".bak", ".tmp", ".old", ".orig")


def is_matching_manifest_key(
    key: str,
    rel_suffix: str = None,
    exact_name: str = None,
    expected_parts: list = None,
    required_sub: str = None
) -> bool:
    """
    [P0 HARDENED GATE & Issue 4a]: Kiểm tra khớp chính xác khóa trong manifest,
    loại trừ triệt để mọi khóa backup / tạm thời (.backup, .bak, .tmp, .old, .orig),
    và đối chiếu chính xác các thành phần đường dẫn (path components) thay vì chỉ so khớp chuỗi con.
    """
    k_norm = str(key).replace("\\", "/")
    if any(k_norm.endswith(ext) for ext in BAD_MANIFEST_EXTS):
        return False
    parts = k_norm.split("/")
    if exact_name is not None and parts[-1] != exact_name:
        return False
    if expected_parts is not None:
        n = len(expected_parts)
        if len(parts) < n or parts[-n:] != expected_parts:
            return False
    if rel_suffix is not None:
        rel_norm = str(rel_suffix).replace("\\", "/")
        rel_parts = rel_norm.split("/")
        if len(parts) < len(rel_parts) or parts[-len(rel_parts):] != rel_parts:
            return False
    if required_sub is not None:
        if required_sub not in parts and not any(p.startswith(required_sub) for p in parts):
            return False
    return True


RESULTS_MANIFEST_PATH = OUT_DIR / "nested_cv_results_manifest.json"
MODEL_CERTIFICATE_PATH = OUT_DIR / "final_model_certificate.json"


def _os_lock_file(f):
    """Khóa nguyên tử độc quyền ở cấp độ OS Kernel (Đa nền tảng: Windows msvcrt, Linux/macOS fcntl)."""
    f.seek(0)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _os_unlock_file(f):
    """Mở khóa ở cấp độ OS Kernel (Đa nền tảng: Windows msvcrt, Linux/macOS fcntl)."""
    f.seek(0)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class ManifestFileLock:
    """
    [P1 HARDENED GATE & Lỗi D & Khắc phục Race Condition thu hồi Stale Lock]:
    Khóa tệp độc quyền liên tiến trình ở cấp độ OS Kernel (Windows msvcrt / Linux fcntl)
    với tệp khóa cố định (persistent rendezvous lockfile).
    TUYỆT ĐỐI KHÔNG XÓA TỆP KHÓA (.unlink()):
    1. Tránh hoàn toàn race condition khi nhiều tiến trình cùng cố thu hồi stale-lock.
    2. Khi tiến trình giữ khóa kết thúc hoặc crash đột ngột, OS Kernel sẽ tự động
       giải phóng khóa tệp cấp kernel ngay lập tức, đảm bảo an toàn tuyệt đối.
    """
    def __init__(self, lock_path: Path, timeout: float = 60.0, poll_interval: float = 0.05):
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._file_handle = None
        self._i_hold_the_lock = False

    def __enter__(self):
        start = time.time()
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Đảm bảo tệp lockfile tồn tại với ít nhất 1 byte để Windows msvcrt.locking khóa byte 0
        if not self.lock_path.exists() or self.lock_path.stat().st_size == 0:
            try:
                with open(self.lock_path, "a+b") as init_f:
                    if init_f.tell() == 0:
                        init_f.write(b" ")
                        init_f.flush()
            except OSError:
                pass

        while True:
            try:
                self._file_handle = open(self.lock_path, "r+b")
                _os_lock_file(self._file_handle)
                self._i_hold_the_lock = True

                # Ghi thông tin tiến trình vào lockfile để phục vụ audit/debug
                try:
                    self._file_handle.seek(0)
                    self._file_handle.write(
                        f"PID:{os.getpid()};TIME:{time.time()};STATUS:ACTIVE\n".encode("utf-8")
                    )
                    self._file_handle.flush()
                except OSError:
                    pass

                return self

            except (OSError, IOError):
                # Khóa đang được giữ bởi một tiến trình khác
                if self._file_handle is not None and not self._file_handle.closed:
                    try:
                        self._file_handle.close()
                    except OSError:
                        pass
                    self._file_handle = None

                if time.time() - start >= self.timeout:
                    raise TimeoutError(
                        f"LỖI KHÓA MANIFEST: Không thể lấy khóa độc quyền cấp hệ điều hành cho '{self.lock_path}' sau {self.timeout} giây!\n"
                        f"Một tiến trình outer fold khác đang nắm giữ khóa OS Kernel Lock."
                    )
                time.sleep(self.poll_interval)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._i_hold_the_lock and self._file_handle is not None and not self._file_handle.closed:
            try:
                # Ghi nhận trạng thái idle trước khi nhả khóa OS Kernel
                self._file_handle.seek(0)
                self._file_handle.write(b"STATUS:IDLE\n")
                self._file_handle.flush()
            except OSError:
                pass
            try:
                _os_unlock_file(self._file_handle)
            except OSError:
                pass
            try:
                self._file_handle.close()
            except OSError:
                pass
            self._file_handle = None
            self._i_hold_the_lock = False


def record_outer_fold_manifest(o_fold: int, fold_res: dict, checkpoint_path: Path, model_path: Path = None):
    """
    [P0 HARDENED GATE & Issue P3 & Issue 2 & Lỗi D]: Khóa kết quả huấn luyện của outer fold vào manifest kết quả độc lập.
    Ghi nhận SHA-256 của file checkpoint JSON, SHA-256 của Booster model (nếu có),
    chữ ký mật mã học checkpoint_signature, và các thông số then chốt (outer_val_IBS, best_hpo_id).
    Bảo vệ toàn bộ giao dịch đọc–sửa–ghi bằng khóa độc quyền ManifestFileLock khi chạy song song nhiều tiến trình,
    ghi nguyên tử (atomic write qua file tạm + os.replace) và từ chối ghi đè nếu manifest hiện hữu bị hỏng.
    """
    lock_file = RESULTS_MANIFEST_PATH.with_suffix(".lock")
    with ManifestFileLock(lock_file):
        if RESULTS_MANIFEST_PATH.exists():
            try:
                with open(RESULTS_MANIFEST_PATH, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
            except Exception as e:
                raise ValueError(
                    f"LỖI TOÀN VẸN RESULTS MANIFEST: Tệp manifest kết quả '{RESULTS_MANIFEST_PATH}' "
                    f"đã tồn tại nhưng bị hỏng hoặc không thể đọc: {e}\n"
                    f"Từ chối ghi đè để bảo vệ toàn vẹn lịch sử kết quả của các outer folds trước đó! "
                    f"Vui lòng kiểm tra hoặc khôi phục tệp trước khi tiếp tục."
                )
            if not isinstance(manifest_data, dict):
                raise ValueError(
                    f"LỖI TOÀN VẸN RESULTS MANIFEST: Tệp manifest kết quả '{RESULTS_MANIFEST_PATH}' "
                    f"không phải là JSON object hợp lệ ({type(manifest_data).__name__})! "
                    f"Từ chối ghi đè để bảo vệ dữ liệu."
                )
        else:
            manifest_data = {}

        folds_ledger = manifest_data.setdefault("outer_folds", {})

        with open(checkpoint_path, "rb") as cf:
            cp_sha = hashlib.sha256(cf.read()).hexdigest()

        model_sha = None
        if model_path is not None and model_path.exists():
            with open(model_path, "rb") as mf:
                model_sha = hashlib.sha256(mf.read()).hexdigest()

        folds_ledger[str(o_fold)] = {
            "checkpoint_file": checkpoint_path.name,
            "checkpoint_sha256": cp_sha,
            "checkpoint_signature": fold_res.get("checkpoint_signature"),
            "model_file": model_path.name if model_path is not None else None,
            "model_sha256": model_sha,
            "outer_val_IBS": fold_res.get("outer_val_IBS"),
            "best_hpo_id": fold_res.get("best_hpo_id"),
            "optimal_rounds": fold_res.get("optimal_rounds"),
            "selected_config": fold_res.get("selected_config"),
            "data_hash": fold_res.get("data_hash"),
            "code_hash": fold_res.get("code_hash"),
            "feature_set_hash": fold_res.get("feature_set_hash"),
            "timestamp": fold_res.get("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
        }

        manifest_data["protocol_version"] = fold_res.get("protocol_version", EXPECTED_PROTOCOL)
        manifest_data["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")

        # [LỖI 2 FIX]: Ghi nguyên tử qua file tạm và os.replace để ngăn chặn file bị hỏng nếu tiến trình bị ngắt
        tmp_manifest_path = RESULTS_MANIFEST_PATH.with_suffix(f".tmp_{os.getpid()}_{time.time_ns()}")
        try:
            with open(tmp_manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest_data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_manifest_path, RESULTS_MANIFEST_PATH)
        finally:
            if tmp_manifest_path.exists():
                try:
                    tmp_manifest_path.unlink()
                except Exception:
                    pass


def verify_checkpoint_provenance(
    o_fold: int,
    fold_res: dict,
    checkpoint_path: Path,
    fold_model_path: Path,
    outer_val_path: Path,
    time_grid=TIME_GRID,
    strict: bool = True
):
    """
    [P0 HARDENED GATE & Issue P3 & Issue 2 & Lỗi mới 3]: Xác thực nguồn gốc và chống giả mạo kết quả checkpoint.
    Bắt buộc phải có bằng chứng kiểm chứng độc lập (Booster model hoặc results manifest).
    Ở chế độ strict=True:
      - Bắt buộc manifest kết quả phải chứa 'checkpoint_sha256' hợp lệ và khớp mã băm thực tế của checkpoint.
      - Bắt buộc phải có bằng chứng mô hình Booster được kiểm chứng độc lập theo giao thức đã công bố.
      - Thiếu mã hash mật mã học hoặc thiếu mô hình kiểm chứng sẽ bị từ chối (Fail-Closed).
    """
    if not checkpoint_path.exists():
        return False, f"File checkpoint không tồn tại: {checkpoint_path}"

    with open(checkpoint_path, "rb") as cf:
        actual_cp_sha = hashlib.sha256(cf.read()).hexdigest()

    has_manifest_proof = False
    fold_entry = None

    # 1. Kiểm tra với independent results manifest (nếu có)
    if RESULTS_MANIFEST_PATH.exists():
        try:
            with open(RESULTS_MANIFEST_PATH, "r", encoding="utf-8") as f:
                m_res = json.load(f)
            fold_entry = m_res.get("outer_folds", {}).get(str(o_fold))
            if fold_entry:
                expected_cp_sha = fold_entry.get("checkpoint_sha256")
                if not expected_cp_sha:
                    if strict:
                        return False, f"LỖI PROVENANCE: Manifest kết quả ({RESULTS_MANIFEST_PATH}) thiếu mã băm bắt buộc 'checkpoint_sha256' cho Outer Fold {o_fold}!"
                elif actual_cp_sha != expected_cp_sha:
                    return False, f"Mã SHA-256 của file checkpoint ({actual_cp_sha}) không khớp với manifest kết quả đã khóa ({expected_cp_sha})!"

                # [AUDIT FIX - Phát hiện mới 1]: Kiểm tra nghiêm ngặt tính hữu hạn và khoảng [0, 1] cho cả checkpoint và manifest
                exp_ibs = fold_entry.get("outer_val_IBS")
                chk_ibs = fold_res.get("outer_val_IBS")
                if exp_ibs is None or not np.isfinite(float(exp_ibs)):
                    return False, f"LỖI PROVENANCE: Manifest kết quả thiếu hoặc chứa outer_val_IBS không hữu hạn ({exp_ibs}) cho Outer Fold {o_fold}!"
                if chk_ibs is None or not np.isfinite(float(chk_ibs)):
                    return False, f"LỖI PROVENANCE: Checkpoint thiếu hoặc chứa outer_val_IBS không hữu hạn ({chk_ibs}) cho Outer Fold {o_fold}!"
                exp_ibs_f = float(exp_ibs)
                chk_ibs_f = float(chk_ibs)
                if not (0.0 <= exp_ibs_f <= 1.0):
                    return False, f"LỖI PROVENANCE: Manifest outer_val_IBS ({exp_ibs_f}) nằm ngoài đoạn [0, 1] cho Outer Fold {o_fold}!"
                if not (0.0 <= chk_ibs_f <= 1.0):
                    return False, f"LỖI PROVENANCE: Checkpoint outer_val_IBS ({chk_ibs_f}) nằm ngoài đoạn [0, 1] cho Outer Fold {o_fold}!"
                if abs(chk_ibs_f - exp_ibs_f) > 1e-6:
                    return False, f"Điểm outer_val_IBS ({chk_ibs_f}) không khớp với manifest kết quả ({exp_ibs_f})!"

                # Chỉ tính là có bằng chứng manifest nếu checkpoint_sha256 tồn tại và khớp
                if expected_cp_sha and actual_cp_sha == expected_cp_sha:
                    has_manifest_proof = True
            elif strict:
                return False, f"Outer Fold {o_fold} không có mục đăng ký trong manifest kết quả độc lập ({RESULTS_MANIFEST_PATH})!"
        except Exception as e:
            return False, f"Lỗi đọc results manifest: {e}"
    elif strict:
        return False, f"Chế độ strict yêu cầu tệp manifest kết quả độc lập phải tồn tại: {RESULTS_MANIFEST_PATH}"

    # 2. Kiểm tra với Booster model và tái đánh giá cross-eval
    declared_model_sha = fold_res.get("model_sha256")
    manifest_model_sha = fold_entry.get("model_sha256") if fold_entry else None

    # [P0 GATE & Issue 2 - Lỗi mới 2]: Ở chế độ strict, bắt buộc cả 3 mã SHA-256 phải cùng tồn tại:
    # 1. Checkpoint model_sha256, 2. Results manifest model_sha256, 3. Booster file thực tế trên đĩa
    if strict:
        if not declared_model_sha:
            return False, f"LỖI PROVENANCE: Checkpoint Outer Fold {o_fold} thiếu mã băm bắt buộc 'model_sha256'!"
        if not manifest_model_sha:
            return False, f"LỖI PROVENANCE: Manifest kết quả ({RESULTS_MANIFEST_PATH}) thiếu mã băm bắt buộc 'model_sha256' cho Outer Fold {o_fold}!"
        if not fold_model_path.exists():
            return False, f"Chế độ strict từ chối checkpoint: Thiếu bằng chứng mô hình Booster ({fold_model_path}) trên đĩa theo giao thức đã công bố!"

    # Bắt buộc đối chiếu chéo giữa Checkpoint và Manifest (nếu cả hai cùng khai báo)
    if declared_model_sha and manifest_model_sha and declared_model_sha != manifest_model_sha:
        return False, (
            f"Mã SHA-256 của mô hình trong checkpoint ({declared_model_sha}) không khớp với "
            f"manifest kết quả đã khóa ({manifest_model_sha}) cho Outer Fold {o_fold}!"
        )

    has_model_proof = False
    if declared_model_sha or manifest_model_sha or fold_model_path.exists():
        if not fold_model_path.exists():
            target_model_sha = declared_model_sha or manifest_model_sha
            return False, f"Checkpoint/Manifest có khai báo model_sha256 ({target_model_sha}) nhưng file mô hình Booster không tồn tại trên đĩa ({fold_model_path})!"

        with open(fold_model_path, "rb") as mf:
            act_m_sha = hashlib.sha256(mf.read()).hexdigest()

        # Đối chiếu mã hash thực tế của Booster với cả Checkpoint lẫn Manifest
        if declared_model_sha and act_m_sha != declared_model_sha:
            return False, f"Mã SHA-256 của file mô hình outer fold {o_fold} ({act_m_sha}) không khớp với checkpoint ({declared_model_sha})!"
        if manifest_model_sha and act_m_sha != manifest_model_sha:
            return False, f"Mã SHA-256 của file mô hình outer fold {o_fold} ({act_m_sha}) không khớp với manifest kết quả ({manifest_model_sha})!"

        if not outer_val_path.exists():
            return False, f"Không tìm thấy file dữ liệu outer_val trên đĩa để cross-eval: {outer_val_path}"

        try:
            saved_bst = xgb.Booster()
            saved_bst.load_model(str(fold_model_path))
            va_df = pd.read_csv(outer_val_path, dtype={"NACCID": str})
            if "NACCID" in va_df.columns:
                va_df["NACCID"] = va_df["NACCID"].astype(str).str.strip()
            feats = fold_res.get("feature_list", [])
            if saved_bst.feature_names is None or list(saved_bst.feature_names) != list(feats):
                return False, (
                    f"LỖI PROVENANCE: Thứ tự đặc trưng trong Booster Outer Fold {o_fold} "
                    f"({saved_bst.feature_names}) không khớp với feature_list trong checkpoint ({feats})!"
                )
            hpo_params = fold_res.get("best_hpo_params", {})
            rounds = fold_res.get("optimal_rounds", 1)
            dist = hpo_params.get("aft_loss_distribution", "normal")
            scale = float(hpo_params.get("aft_loss_distribution_scale", 1.0))
            try:
                if saved_bst.num_boosted_rounds() != int(rounds):
                    return False, (
                        f"LỖI PROVENANCE: Số vòng boosting của Booster Outer Fold {o_fold} "
                        f"({saved_bst.num_boosted_rounds()}) không khớp với optimal_rounds ({rounds})!"
                    )
                bst_cfg = json.loads(saved_bst.save_config())
                obj_cfg = bst_cfg.get("learner", {}).get("objective", {})
                if obj_cfg.get("name") != "survival:aft":
                    return False, f"LỖI PROVENANCE: Objective của Booster Outer Fold {o_fold} ('{obj_cfg.get('name')}') != 'survival:aft'!"
                aft_cfg = obj_cfg.get("aft_loss_param", {})
                bst_dist = aft_cfg.get("aft_loss_distribution")
                bst_scale_raw = aft_cfg.get("aft_loss_distribution_scale")
                if not bst_dist or str(bst_dist).strip().lower() != str(dist).strip().lower():
                    return False, (
                        f"LỖI PROVENANCE: aft_loss_distribution trong Booster Outer Fold {o_fold} "
                        f"('{bst_dist}') không khớp với checkpoint ('{dist}')!"
                    )
                if bst_scale_raw is None or not np.isfinite(float(bst_scale_raw)) or abs(float(bst_scale_raw) - scale) > 1e-5:
                    return False, (
                        f"LỖI PROVENANCE: aft_loss_distribution_scale trong Booster Outer Fold {o_fold} "
                        f"({bst_scale_raw}) không khớp với checkpoint ({scale})!"
                    )
            except Exception as cfg_err:
                return False, f"LỖI PROVENANCE: Không thể xác thực cấu hình AFT nội tại của Booster Outer Fold {o_fold}: {cfg_err}"

            dm_va = validate_and_prepare_dmatrix(va_df, feats)
            surv_eval = predict_survival(saved_bst, dm_va, time_grid, rounds, distribution=dist, scale=scale)
            # [AUDIT FIX - Phát hiện mới 1]: Kiểm tra nghiêm ngặt tính hữu hạn và khoảng [0, 1] cho cả điểm tái đánh giá và checkpoint
            eval_ibs = compute_ibs(va_df, surv_eval, time_grid)
            saved_ibs = fold_res.get("outer_val_IBS")
            if saved_ibs is None or not np.isfinite(float(saved_ibs)):
                return False, f"LỖI PROVENANCE: Điểm IBS trong checkpoint không hợp lệ hoặc NaN ({saved_ibs}) cho Outer Fold {o_fold}!"
            if not np.isfinite(eval_ibs):
                return False, f"LỖI PROVENANCE: Điểm IBS tái đánh giá từ mô hình không hữu hạn hoặc NaN ({eval_ibs}) cho Outer Fold {o_fold}!"
            saved_ibs_f = float(saved_ibs)
            if not (0.0 <= saved_ibs_f <= 1.0):
                return False, f"LỖI PROVENANCE: Điểm IBS trong checkpoint ({saved_ibs_f}) nằm ngoài đoạn [0, 1] cho Outer Fold {o_fold}!"
            if not (0.0 <= eval_ibs <= 1.0):
                return False, f"LỖI PROVENANCE: Điểm IBS tái đánh giá ({eval_ibs}) nằm ngoài đoạn [0, 1] cho Outer Fold {o_fold}!"
            if abs(eval_ibs - saved_ibs_f) > 1e-4:
                return False, f"Điểm IBS trong checkpoint ({saved_ibs_f}) không khớp với điểm tái đánh giá thực tế từ mô hình ({eval_ibs:.6f})!"
            has_model_proof = True
        except Exception as eval_err:
            return False, f"Lỗi trong quá trình cross-eval xác thực mô hình outer fold {o_fold}: {eval_err}"
    elif strict:
        return False, f"Chế độ strict từ chối checkpoint: Thiếu bằng chứng mô hình Booster ({fold_model_path}) theo giao thức đã công bố!"

    if strict and not (has_manifest_proof and has_model_proof):
        return False, (
            f"Chế độ strict từ chối checkpoint: Bắt buộc phải có cả bằng chứng xác thực SHA-256 từ manifest kết quả "
            f"lẫn mô hình Booster kiểm chứng độc lập! (manifest_proof={has_manifest_proof}, model_proof={has_model_proof})"
        )

    if not (has_manifest_proof or has_model_proof):
        if strict:
            return False, "Không tìm thấy bằng chứng kiểm chứng độc lập hợp lệ (thiếu cả results manifest và mô hình Booster)!"
        # Chế độ non-strict (strict=False) cho phép tương thích ngược checkpoint legacy khi không có bằng chứng mâu thuẫn
        return True, None

    return True, None


def record_final_model_certificate(
    model_path: Path,
    meta_path: Path,
    consensus_cfg: str,
    consensus_rounds: int,
    dev_data_hash: str,
    cert_path: Path = None
):
    """
    [P0 HARDENED GATE & Issue 4b & Lỗi F & Lỗi P2]: Khóa chứng chỉ độc lập cho Final Model và Metadata.
    Ngăn chặn việc thay thế đồng thời cả hai file mà không qua manifest độc lập.
    Chứng chỉ được lưu trực tiếp vào thư mục chứa model (model_path.parent / 'final_model_certificate.json').
    Tuyệt đối không ghi đè MODEL_CERTIFICATE_PATH toàn cục khi model được lưu ở thư mục tùy chỉnh khác OUT_DIR.
    """
    model_path = Path(model_path)
    meta_path = Path(meta_path)
    with open(model_path, "rb") as mf:
        model_sha = hashlib.sha256(mf.read()).hexdigest()
    with open(meta_path, "rb") as metaf:
        meta_sha = hashlib.sha256(metaf.read()).hexdigest()

    cert_data = {
        "final_model_file": model_path.name,
        "final_model_sha256": model_sha,
        "final_metadata_file": meta_path.name,
        "final_metadata_sha256": meta_sha,
        "consensus_config": consensus_cfg,
        "consensus_rounds": consensus_rounds,
        "dev_data_hash": dev_data_hash,
        "certified_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    target_cert = Path(cert_path) if cert_path is not None else (model_path.parent / "final_model_certificate.json")
    target_cert.parent.mkdir(parents=True, exist_ok=True)

    # [LỖI 2 & F FIX]: Ghi nguyên tử qua file tạm và os.replace vào target_cert trong thư mục mô hình
    tmp_cert_path = target_cert.with_suffix(f".tmp_{os.getpid()}_{time.time_ns()}")
    try:
        with open(tmp_cert_path, "w", encoding="utf-8") as f:
            json.dump(cert_data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_cert_path, target_cert)
    finally:
        if tmp_cert_path.exists():
            try:
                tmp_cert_path.unlink()
            except Exception:
                pass


def compute_checkpoint_signature(fold_res: dict) -> str:
    """
    [P0 HARDENED GATE]: Tính toán chữ ký mật mã học SHA-256 (checkpoint signature)
    cho nội dung của checkpoint kết quả outer fold.
    Bảo vệ chống sửa đổi trái phép các trường: outer_val_IBS, best_hpo_params,
    optimal_rounds, best_hpo_id, feature_list, selected_config, data_hash, code_hash, v.v.
    """
    import hashlib
    core_payload = {
        "protocol_version": fold_res.get("protocol_version"),
        "outer_fold": fold_res.get("outer_fold"),
        "selected_config": fold_res.get("selected_config"),
        "feature_set_hash": fold_res.get("feature_set_hash"),
        "feature_list": fold_res.get("feature_list"),
        "n_features": fold_res.get("n_features"),
        "data_hash": fold_res.get("data_hash"),
        "code_hash": fold_res.get("code_hash"),
        "hpo_space_hash": fold_res.get("hpo_space_hash"),
        "best_hpo_id": fold_res.get("best_hpo_id"),
        "optimal_rounds": fold_res.get("optimal_rounds"),
        "best_hpo_params": fold_res.get("best_hpo_params"),
        "inner_best_ibs": fold_res.get("inner_best_ibs"),
        "outer_val_IBS": fold_res.get("outer_val_IBS"),
        "outer_val_IBS_patient_weighted": fold_res.get("outer_val_IBS_patient_weighted"),
        "outer_val_IBS_first_visit": fold_res.get("outer_val_IBS_first_visit"),
        "feature_selection_mode": fold_res.get("feature_selection_mode")
    }
    if "model_sha256" in fold_res:
        core_payload["model_sha256"] = fold_res.get("model_sha256")
    serialized = json.dumps(core_payload, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def get_manifest_path():
    """Tìm đường dẫn tệp manifest data_v2_manifest.json độc lập đã khóa."""
    manifest_candidates = [
        BASE_DIR / "data_v2_manifest.json",
        DATA_V2_ROOT / "data_v2_manifest.json",
        BASE_DIR / "data_v2-20261024T083809Z-1-001" / "data_v2" / "data_v2_manifest.json"
    ]
    manifest_path = next((p for p in manifest_candidates if p.exists()), None)
    if manifest_path is None:
        raise FileNotFoundError(
            f"LỖI MANIFEST DEV: Không tìm thấy tệp manifest 'data_v2_manifest.json' độc lập để xác thực DEV!\n"
            f"Đã tìm kiếm tại: {[str(p) for p in manifest_candidates]}"
        )
    return manifest_path


def verify_dynamic_folds_manifest(outer_folds=None):
    """
    [P0 HARDENED GATE]: Xác thực mật mã học SHA-256 của các tệp dynamic folds với data_v2_manifest.json.
    - Nếu outer_folds=None: kiểm tra toàn bộ 50 tệp CSV (5 outer folds x 10 tệp/fold).
    - Nếu outer_folds=[1, 2, ...]: kiểm tra toàn bộ 10 tệp CSV của các outer folds được chỉ định.
    - Bắt buộc kiểm tra trước khi chạy Nested CV, trước khi chạy từng fold, và trước khi refit final model.
    """
    import hashlib
    if outer_folds is None:
        outer_folds = list(range(1, 6))
    elif isinstance(outer_folds, int):
        outer_folds = [outer_folds]

    manifest_path = get_manifest_path()
    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            m_data = json.load(mf)
    except Exception as e:
        raise ValueError(f"LỖI MANIFEST DEV: Tệp manifest {manifest_path} không đúng định dạng JSON hợp lệ: {e}")

    if not isinstance(m_data, dict):
        raise ValueError(f"LỖI MANIFEST DEV: Tệp manifest {manifest_path} có cấu trúc không hợp lệ (không phải JSON object)!")

    canonical = {}
    for section in ["files", "canonical_holdout_files", "canonical_fold_files", "legacy_mirror_files", "support_files"]:
        if section in m_data and isinstance(m_data[section], dict):
            canonical.update(m_data[section])

    verified_count = 0
    manifest_mismatches = []
    missing_manifest_files = []
    expected_total = len(outer_folds) * 10

    for o_f in outer_folds:
        # Xác thực 2 tệp Outer (outer_train, outer_val)
        for kind in ["outer_train", "outer_val"]:
            f_path = DYNAMIC_DIR / f"outer_fold_{o_f}" / f"{kind}.csv"
            rel_suffix = f"outer_fold_{o_f}/{kind}.csv"
            if not f_path.exists():
                raise FileNotFoundError(f"LỖI TOÀN VẸN: Không tìm thấy tệp trên đĩa: {f_path}")

            matched_keys = [
                k for k in canonical.keys()
                if is_matching_manifest_key(k, expected_parts=["nested_folds_dynamic", f"outer_fold_{o_f}", f"{kind}.csv"], exact_name=f"{kind}.csv")
            ]
            if len(matched_keys) != 1:
                if len(matched_keys) == 0:
                    missing_manifest_files.append(rel_suffix)
                else:
                    raise ValueError(f"LỖI MANIFEST DEV: Khóa không duy nhất cho {rel_suffix} trong manifest: {matched_keys}")
                continue

            expected_sha = canonical[matched_keys[0]]
            actual_sha = hashlib.sha256(open(f_path, "rb").read()).hexdigest()
            if expected_sha != actual_sha:
                manifest_mismatches.append((rel_suffix, expected_sha, actual_sha))
            verified_count += 1

        # Xác thực 8 tệp Inner (inner_fold_1..4 train & val)
        for i_f in range(1, 5):
            for kind in ["train", "val"]:
                inner_name = f"inner_fold_{i_f}_{kind}.csv"
                f_path = DYNAMIC_DIR / f"outer_fold_{o_f}" / inner_name
                rel_suffix = f"outer_fold_{o_f}/{inner_name}"
                if not f_path.exists():
                    raise FileNotFoundError(f"LỖI TOÀN VẸN: Không tìm thấy tệp inner trên đĩa: {f_path}")

                matched_keys = [
                    k for k in canonical.keys()
                    if is_matching_manifest_key(k, expected_parts=["nested_folds_dynamic", f"outer_fold_{o_f}", inner_name], exact_name=inner_name)
                ]
                if len(matched_keys) != 1:
                    if len(matched_keys) == 0:
                        missing_manifest_files.append(rel_suffix)
                    else:
                        raise ValueError(f"LỖI MANIFEST DEV: Khóa không duy nhất cho {rel_suffix} trong manifest: {matched_keys}")
                    continue

                expected_sha = canonical[matched_keys[0]]
                actual_sha = hashlib.sha256(open(f_path, "rb").read()).hexdigest()
                if expected_sha != actual_sha:
                    manifest_mismatches.append((rel_suffix, expected_sha, actual_sha))
                verified_count += 1

    if missing_manifest_files:
        raise ValueError(
            f"LỖI MANIFEST DEV: Manifest thiếu thông tin SHA-256 của {len(missing_manifest_files)}/{expected_total} tệp dynamic fold: {missing_manifest_files}"
        )
    if manifest_mismatches:
        raise ValueError(
            f"LỖI MANIFEST DEV: Phát hiện {len(manifest_mismatches)}/{expected_total} tệp dynamic fold có SHA-256 không khớp với manifest đã khóa: {manifest_mismatches}"
        )
    if verified_count != expected_total:
        raise ValueError(f"LỖI TOÀN VẸN: Yêu cầu xác thực đủ {expected_total} tệp dynamic fold, nhưng chỉ xác thực được {verified_count}/{expected_total} tệp!")

    return True



def compute_brier_at_year(df, surv_col, yr):

    """

    Tính Brier Score tại đúng mốc năm xác định yr * DAYS_PER_YEAR theo chuẩn Ambiguous-Exclusion.

    - known_event: (event == 1) & (right_days <= t_target)

    - known_survival: left_days >= t_target

    """

    t_target = yr * DAYS_PER_YEAR

    known_event = (df["event"].values == 1) & (df["right_days"].values <= t_target)

    known_survival = df["left_days"].values >= t_target

    eval_mask = known_event | known_survival

    if not np.any(eval_mask):

        return float("nan")

    y_true = np.where(known_event[eval_mask], 1.0, 0.0)

    p_pred = 1.0 - surv_col[eval_mask]

    return float(np.mean((p_pred - y_true) ** 2))



def get_n_usable(df, time_years=(1, 3, 5)):
    """Báo cáo tách bạch cả số dòng landmark hợp lệ và số bệnh nhân duy nhất."""
    # [P2 KIỂM ĐỊNH BẮT BUỘC - Issue 5]: Kiểm tra tính hợp lệ của NACCID, từ chối NaN và placeholder
    if "NACCID" in df.columns:
        nacc_s = df["NACCID"]
        if nacc_s.isna().any():
            n_missing = int(nacc_s.isna().sum())
            raise ValueError(f"LỖI TOÀN VẸN: Có {n_missing} dòng bị thiếu 'NACCID' (NaN/None) trong get_n_usable!")
        str_ids = nacc_s.astype(str).str.strip().str.lower()
        bad_mask = str_ids.isin({"", "nan", "none", "null", "unknown", "n/a", "na"})
        if bad_mask.any():
            n_bad = int(bad_mask.sum())
            raise ValueError(f"LỖI TOÀN VẸN: Có {n_bad} dòng chứa placeholder NACCID không hợp lệ trong get_n_usable!")

    left = df["left_days"].to_numpy(dtype=float)
    right = df["right_days"].to_numpy(dtype=float)
    event = df["event"].to_numpy()
    result = {}

    for year in time_years:

        t = year * DAYS_PER_YEAR

        known_event = (event == 1) & (right <= t)

        known_survival = (left >= t)

        included = known_event | known_survival

        n_rows = int(np.sum(included))

        n_pats = int(nacc_s.astype(str).str.strip().loc[included].nunique()) if "NACCID" in df.columns else n_rows

        result[f"usable_rows_{year}y"] = n_rows

        result[f"usable_patients_{year}y"] = n_pats

        result[f"N_usable_{year}y"] = n_rows

    return result



def predict_survival(model, dm, time_grid, best_round, distribution="normal", scale=0.8):

    """

    Dự báo hàm sống sót S(t|X) đồng bộ tuyệt đối với phân phối của mô hình.

    Đã bổ sung assertions kiểm tra tính hữu hạn, giá trị dương và tính đơn điệu.

    """

    # [AUDIT FIX - A03 & P2 Domain Check]: Kiểm tra toàn diện miền của scale, best_round, time_grid (chặn bool, NaN, Inf)
    if scale is None or isinstance(scale, bool):
        raise ValueError(f"LỖI INPUT [A03]: scale không được là None hoặc boolean, nhận được: {scale}")
    try:
        scale_f = float(scale)
    except (ValueError, TypeError) as e:
        raise ValueError(f"LỖI INPUT [A03]: scale không phải số thực hợp lệ: {scale}") from e
    if not np.isfinite(scale_f) or scale_f <= 0:
        raise ValueError(f"LỖI INPUT [A03]: scale phải là số thực hữu hạn > 0, nhận được: {scale}")
    scale = scale_f
    if time_grid is None:
        raise ValueError("LỖI INPUT [A03]: time_grid không được là None!")
    time_grid_arr = np.asarray(time_grid, dtype=float)
    if time_grid_arr.ndim != 1 or len(time_grid_arr) == 0:
        raise ValueError(f"LỖI INPUT [A03]: time_grid phải là mảng 1D không rỗng, nhận được shape={time_grid_arr.shape}")
    if not np.all(np.isfinite(time_grid_arr)) or np.any(time_grid_arr <= 0):
        raise ValueError("LỖI INPUT [A03]: time_grid phải chứa các giá trị số thực hữu hạn > 0!")
    if len(time_grid_arr) > 1 and np.any(np.diff(time_grid_arr) <= 0):
        raise ValueError("LỖI INPUT [A03]: time_grid phải đơn điệu tăng nghiêm ngặt!")

    # [AUDIT FIX - Phát hiện mới 3]: Kiểm tra nghiêm ngặt best_round là số nguyên dương hữu hạn > 0 (chặn bool) và không vượt quá số cây
    if best_round is None or isinstance(best_round, bool):
        raise ValueError(f"LỖI INPUT: 'best_round' không được là None hoặc boolean: {best_round}")
    try:
        br_num = float(best_round)
    except (ValueError, TypeError) as e:
        raise ValueError(f"LỖI INPUT: 'best_round' không phải số hợp lệ: {best_round}") from e

    if not (np.isfinite(br_num) and br_num.is_integer() and br_num > 0):
        raise ValueError(f"LỖI INPUT: 'best_round' phải là số nguyên dương hữu hạn > 0, nhận được: {best_round}")
    best_round = int(br_num)

    if hasattr(model, "save_config"):
        _bcfg = json.loads(model.save_config())
        _lobj = _bcfg.get("learner", {}).get("objective", {})
        if _lobj.get("name") != "survival:aft":
            raise ValueError(f"LỖI TOÀN VẸN BOOSTER: Objective ('{_lobj.get('name')}') != 'survival:aft'!")
        _aftp = _lobj.get("aft_loss_param", {})
        _bdist = _aftp.get("aft_loss_distribution")
        _bscale = _aftp.get("aft_loss_distribution_scale")
        if not _bdist or str(_bdist).strip().lower() != str(distribution).strip().lower():
            raise ValueError(f"LỖI BẤT ĐỒNG BỘ PHÂN PHỐI AFT: Booster ('{_bdist}') != tham số dự báo ('{distribution}')!")
        if _bscale is None or not np.isfinite(float(_bscale)) or abs(float(_bscale) - scale) > 1e-4:
            raise ValueError(f"LỖI BẤT ĐỒNG BỘ SCALE AFT: Booster ({_bscale}) != tham số dự báo ({scale})!")

    num_trees = len(model.get_dump()) if hasattr(model, "get_dump") else None
    if num_trees is not None and num_trees > 0 and best_round > num_trees:
        raise ValueError(f"LỖI INPUT: 'best_round' ({best_round}) vượt quá tổng số cây của mô hình ({num_trees})!")

    pred_T = model.predict(dm, iteration_range=(0, int(best_round)))

    if not np.all(np.isfinite(pred_T)):
        raise ValueError("LỖI: pred_T chứa giá trị NaN hoặc inf!")

    if not np.all(pred_T > 0):
        raise ValueError("LỖI: pred_T chứa giá trị <= 0!")



    eta = np.log(np.maximum(pred_T, 1e-5))

    q = (np.log(time_grid_arr)[None, :] - eta[:, None]) / scale



    if distribution == "normal":

        surv = 1.0 - stats.norm.cdf(q)

    elif distribution == "logistic":

        surv = 1.0 / (1.0 + np.exp(np.clip(q, -50, 50)))

    elif distribution == "extreme":

        surv = np.exp(-np.exp(np.clip(q, -50, 50)))

    else:

        raise ValueError(f"Phân phối không hợp lệ: {distribution}")

        

    surv = np.clip(surv, 0.0, 1.0)

    if not (np.all(surv >= 0.0) and np.all(surv <= 1.0)):
        raise ValueError("LỖI: surv nằm ngoài [0, 1]!")

    diffs = np.diff(surv, axis=1)

    if not (diffs <= 1e-5).all():
        raise ValueError("CẢNH BÁO: Đường cong hàm sống sót S(t) bị tăng theo thời gian!")

    return surv



def _validate_ibs_inputs(df, surv_matrix, time_grid):
    """
    [P1 HARDENED GATE]: Kiểm định tính hợp lệ tuyệt đối của các đầu vào trước khi tính AE-IBS:
      1. df phải là DataFrame chứa 'left_days' và 'right_days'.
      2. time_grid phải là mảng 1D, độ dài >= 2, đơn điệu tăng nghiêm ngặt, hữu hạn và > 0.
      3. surv_matrix phải có đúng shape (len(df), len(time_grid)), không chứa NaN/inf, thuộc [0, 1].
      4. left_days >= 0, hữu hạn. right_days >= left_days, không chứa NaN.
      5. Nếu có cột 'event', phải nhị phân {0, 1}; event=1 thì right_days hữu hạn và > left_days.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"LỖI INPUT: df phải là pandas DataFrame, nhận được: {type(df).__name__}")
    if "left_days" not in df.columns or "right_days" not in df.columns:
        raise ValueError("LỖI INPUT: df thiếu cột bắt buộc 'left_days' hoặc 'right_days'!")

    # [P2 KIỂM ĐỊNH BẮT BUỘC - Issue 5]: Bắt buộc kiểm tra tính hợp lệ của NACCID nếu có trong df
    if "NACCID" in df.columns:
        nacc_s = df["NACCID"]
        if nacc_s.isna().any():
            n_missing = int(nacc_s.isna().sum())
            raise ValueError(f"LỖI TOÀN VẸN: Có {n_missing} dòng bị thiếu 'NACCID' (NaN/None)!")
        str_ids = nacc_s.astype(str).str.strip().str.lower()
        bad_mask = str_ids.isin({"", "nan", "none", "null", "unknown", "n/a", "na"})
        if bad_mask.any():
            n_bad = int(bad_mask.sum())
            raise ValueError(f"LỖI TOÀN VẸN: Có {n_bad} dòng chứa placeholder NACCID không hợp lệ ({str_ids[bad_mask].iloc[0]})!")

    time_grid_arr = np.asarray(time_grid, dtype=float)
    if time_grid_arr.ndim != 1 or len(time_grid_arr) < 2:
        raise ValueError(f"LỖI INPUT: time_grid phải là mảng 1D có độ dài >= 2, nhận được shape={time_grid_arr.shape}")
    if not np.all(np.isfinite(time_grid_arr)) or np.any(time_grid_arr <= 0):
        raise ValueError("LỖI INPUT: time_grid chứa giá trị <= 0 hoặc không hữu hạn!")
    if np.any(np.diff(time_grid_arr) <= 0):
        raise ValueError("LỖI INPUT: time_grid phải đơn điệu tăng nghiêm ngặt!")

    surv_arr = np.asarray(surv_matrix, dtype=float)
    expected_shape = (len(df), len(time_grid_arr))
    if surv_arr.shape != expected_shape:
        raise ValueError(
            f"LỖI INPUT: surv_matrix có shape {surv_arr.shape} không khớp với kỳ vọng {expected_shape} "
            f"(len(df)={len(df)}, len(time_grid)={len(time_grid_arr)})!"
        )
    if not np.all(np.isfinite(surv_arr)):
        raise ValueError("LỖI INPUT: surv_matrix chứa giá trị NaN hoặc inf!")
    if np.any(surv_arr < 0.0) or np.any(surv_arr > 1.0):
        raise ValueError(
            f"LỖI INPUT: surv_matrix chứa xác suất ngoài đoạn [0, 1]! "
            f"min={float(np.min(surv_arr))}, max={float(np.max(surv_arr))}"
        )

    left_vals = df["left_days"].to_numpy(dtype=float)
    right_vals = df["right_days"].to_numpy(dtype=float)
    if not np.all(np.isfinite(left_vals)):
        raise ValueError("LỖI INPUT: left_days chứa giá trị NaN hoặc inf!")
    if np.any(left_vals < 0.0):
        raise ValueError("LỖI INPUT: left_days chứa giá trị âm (< 0)!")
    if np.any(np.isnan(right_vals)):
        raise ValueError("LỖI INPUT: right_days chứa giá trị NaN!")
    if np.any(right_vals < left_vals):
        raise ValueError("LỖI INPUT: Phát hiện right_days < left_days trong khoảng thời gian sống sót!")

    if "event" in df.columns:
        ev_vals = df["event"].to_numpy(dtype=float)
        if not np.all(np.isin(ev_vals, [0.0, 1.0])):
            raise ValueError("LỖI INPUT: Cột 'event' phải là nhị phân {0, 1}!")
        is_ev = (ev_vals == 1.0)
        if np.any(np.isinf(right_vals[is_ev])):
            raise ValueError("LỖI INPUT: event=1 nhưng right_days là inf!")
        if np.any(right_vals[is_ev] <= left_vals[is_ev]):
            raise ValueError("LỖI INPUT: event=1 nhưng right_days <= left_days!")
        is_cens = (ev_vals == 0.0)
        if np.any(~np.isinf(right_vals[is_cens])):
            raise ValueError("LỖI INPUT: event=0 (right-censored) nhưng right_days không phải là inf!")

    return time_grid_arr, surv_arr, left_vals, right_vals



def compute_ibs(df, surv_matrix, time_grid):

    """

    Tính Ambiguous-Exclusion Integrated Brier Score (AE-IBS) chuẩn xác từ 1 đến 5 năm

    theo đúng công thức và implementation vector hóa của Baseline (Cell 4 & Cell 11).

    [GIAO THỨC & BẢN CHẤT PHƯƠNG PHÁP LUẬN / METHODOLOGICAL SPECIFICATION]:

    1. Cơ chế Ambiguous-Exclusion (AE):

       - Tại mỗi mốc t in time_grid, loại trừ các quan sát chưa xác định được biến cố

         (left_days < t < right_days với right_days < inf), và tính Brier score trên

         tập quan sát có trạng thái rõ ràng (known events: right_days <= t; known survivors: left_days >= t).

       - AE-IBS KHÔNG PHẢI là IBS chuẩn theo IPCW (Inverse Probability of Censoring Weighting - Graf et al., 1999).

         IPCW chuẩn giả định right-censoring và tái gán trọng số theo phân phối Kaplan-Meier của biến kiểm duyệt.

         AE-IBS và IPCW-IBS giải quyết vấn đề censoring theo các cơ chế toán học khác nhau;

         do đó KHÔNG ĐỒNG NHẤT AE-IBS với IPCW-IBS hoặc mặc định so sánh trực tiếp với các nghiên cứu dùng IPCW.

    2. Estimand theo cấp độ Landmark:

       - Hàm tính toán trung bình có trọng số theo từng dòng landmark (visit-level estimand).

       - Khi một bệnh nhân có nhiều lượt khám landmark, họ đóng góp nhiều dòng tương ứng.

       - Để kiểm tra độ nhạy ở cấp độ bệnh nhân, sử dụng hàm: `compute_patient_sensitivity_ibs`.

    """

    time_grid, surv_matrix, left_vals, right_vals = _validate_ibs_inputs(df, surv_matrix, time_grid)

    left_limits  = left_vals[:, None]

    right_limits = right_vals[:, None]

    T = time_grid[None, :]



    mask            = (left_limits < T) & (right_limits > T)

    weight          = 1.0 - mask.astype(float)

    survival_status = (left_limits >= T).astype(float)



    sq_err = np.square(surv_matrix - survival_status) * weight

    sum_w  = np.sum(weight, axis=0)



    bs_grid = np.divide(

        np.sum(sq_err, axis=0), sum_w,

        out=np.full_like(sum_w, np.nan, dtype=float),

        where=sum_w > 0

    )



    if not np.all(np.isfinite(bs_grid)):

        bad_idx = np.where(~np.isfinite(bs_grid))[0]

        raise ValueError(

            f"LỖI: IBS grid có {len(bad_idx)}/{len(time_grid)} mốc không hợp lệ! "

            f"Không được rút ngắn evaluation horizon."

        )



    ibs = trapezoid(bs_grid, time_grid) / (time_grid[-1] - time_grid[0])

    return float(ibs)



def _parse_calendar_series_safe(s: pd.Series) -> pd.Series:
    """
    [AUDIT FIX - CP-01 (Nanosecond Epoch Defense)]:
    Chuyển đổi cột ngày lịch sang datetime64 an toàn, ngăn chặn triệt để lỗi pandas
    hiểu nhầm số nguyên YYYYMMDD (ví dụ 20200101) hoặc số thứ tự (1, 2, 3) thành
    số nanosecond tính từ 1970-01-01. Chỉ chấp nhận ngày lịch thực tế trong [1980, 2050].
    """
    if s is None or len(s) == 0:
        return pd.Series(pd.NaT, index=s.index if s is not None else [], dtype="datetime64[ns]")
    if pd.api.types.is_bool_dtype(s):
        return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if pd.api.types.is_datetime64_any_dtype(s):
        parsed_dt = pd.to_datetime(s, errors="coerce")
    elif pd.api.types.is_numeric_dtype(s):
        s_num = pd.to_numeric(s, errors="coerce")
        valid_num = s_num.dropna()
        if len(valid_num) == 0:
            return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        is_int_like = np.all(np.isfinite(valid_num)) and np.all(np.floor(valid_num) == valid_num)
        in_yyyymmdd = bool((valid_num >= 19800101).all() and (valid_num <= 20501231).all())
        if not (is_int_like and in_yyyymmdd):
            return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        str_s = pd.Series(index=s.index, dtype=object)
        notna_m = s_num.notna()
        str_s.loc[notna_m] = s_num.loc[notna_m].astype(np.int64).astype(str)
        parsed_dt = pd.to_datetime(str_s, format="%Y%m%d", errors="coerce")
    else:
        s_str = s.astype(str).str.strip()
        empty_m = s.isna() | s_str.str.lower().isin({"", "nan", "none", "nat", "<na>", "null"})
        s_clean = s_str.mask(empty_m, np.nan)
        # Chuẩn hóa chuỗi số thực nguyên 8 chữ số dạng '20200101.0' -> '20200101'
        float_8d = s_clean.dropna().str.fullmatch(r"\d{8}\.0+")
        if len(float_8d) > 0 and float_8d.any():
            f8_idx = float_8d[float_8d].index
            s_clean.loc[f8_idx] = s_clean.loc[f8_idx].str.split(".").str[0]

        parsed_dt = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        valid_s = s_clean.dropna()
        if len(valid_s) > 0:
            m_iso_dash = valid_s.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
            if m_iso_dash.any():
                idx_d = m_iso_dash[m_iso_dash].index
                parsed_dt.loc[idx_d] = pd.to_datetime(valid_s.loc[idx_d], format="%Y-%m-%d", exact=True, errors="coerce")

            m_compact = valid_s.str.fullmatch(r"\d{8}")
            if m_compact.any():
                idx_c = m_compact[m_compact].index
                c_int = valid_s.loc[idx_c].astype(np.int64)
                in_rng = (c_int >= 19800101) & (c_int <= 20501231)
                idx_c_ok = in_rng[in_rng].index
                if len(idx_c_ok) > 0:
                    parsed_dt.loc[idx_c_ok] = pd.to_datetime(valid_s.loc[idx_c_ok], format="%Y%m%d", exact=True, errors="coerce")

            m_slash = valid_s.str.fullmatch(r"\d{4}/\d{2}/\d{2}")
            if m_slash.any():
                idx_s = m_slash[m_slash].index
                parsed_dt.loc[idx_s] = pd.to_datetime(valid_s.loc[idx_s], format="%Y/%m/%d", exact=True, errors="coerce")

            m_iso_ts = valid_s.str.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?")
            if m_iso_ts.any():
                idx_t = m_iso_ts[m_iso_ts].index
                parsed_dt.loc[idx_t] = pd.to_datetime(valid_s.loc[idx_t], format="ISO8601", errors="coerce")

    if parsed_dt.notna().any():
        yr = parsed_dt.dt.year
        out_of_bounds = parsed_dt.notna() & ((yr < 1980) | (yr > 2050))
        if out_of_bounds.any():
            parsed_dt = parsed_dt.mask(out_of_bounds, pd.NaT)
    return parsed_dt


def compute_patient_sensitivity_ibs(df, surv_matrix, time_grid, method="weighted"):

    """

    [GIẢI PHÁP CHO VẤN ĐỀ 4: KIỂM TRA ĐỘ NHẠY Ở CẤP ĐỘ BỆNH NHÂN]

    Đo lường AE-IBS có hiệu chỉnh theo cấp độ bệnh nhân (Patient-Level Sensitivity Check).

    

    Khi một bệnh nhân có nhiều lượt khám landmark, họ có thể đóng góp nhiều dòng vào bảng dữ liệu.

    Hàm này cung cấp 2 phương thức đánh giá độ nhạy:

      1. method='weighted' (khuyến nghị): Chuẩn hóa trọng số bệnh nhân chính xác tại từng mốc thời gian t

         (Equal-Patient Weighting at each t). Tại mỗi mốc t, nếu bệnh nhân i có k_i(t) > 0 lượt khám có trạng thái

         xác định (usable), mỗi lượt khám nhận trọng số 1 / k_i(t), đảm bảo tổng đóng góp của mỗi bệnh nhân có quan sát

         hợp lệ tại mốc t luôn bằng đúng 1.0 (loại trừ hoàn toàn thiên lệch do tần suất khám khác nhau giữa các bệnh nhân).

      2. method='first_visit': Chỉ đánh giá trên lượt khám landmark đầu tiên của mỗi bệnh nhân

         (cohort bệnh nhân độc nhất không lặp lại).

    """

    time_grid, surv_matrix, left_vals, right_vals = _validate_ibs_inputs(df, surv_matrix, time_grid)

    # [AUDIT FIX - Phát hiện mới 2]: Kiểm tra bắt buộc method hợp lệ và NACCID bắt buộc phải tồn tại
    VALID_METHODS = ("weighted", "first_visit")
    if method not in VALID_METHODS:
        raise ValueError(
            f"LỖI INPUT: method='{method}' không hợp lệ! "
            f"Chỉ chấp nhận một trong hai phương thức đánh giá cấp bệnh nhân: {VALID_METHODS}."
        )

    if "NACCID" not in df.columns:
        raise ValueError(
            "LỖI INPUT: DataFrame bắt buộc phải chứa cột 'NACCID' để thực hiện đánh giá ở cấp độ bệnh nhân "
            f"(Patient-Level Sensitivity Evaluation với method='{method}')!"
        )

    # [AUDIT FIX - NACCID Whitespace & Integrity Gate]: Chuẩn hóa và làm sạch triệt để khoảng trắng mã bệnh nhân
    clean_naccid = df["NACCID"].astype(str).str.strip()
    if (clean_naccid == "").any() or (clean_naccid.str.lower() == "nan").any():
        raise ValueError("LỖI TOÀN VẸN NACCID: Cột 'NACCID' chứa giá trị rỗng, khoảng trắng hoặc NaN!")

    if method == "first_visit":
        # [CẢI THIỆN P1 & Issue C]: Đảm bảo chọn đúng lượt khám sớm nhất theo thứ tự thời gian thực tế,
        # kết hợp thứ tự chuỗi khám lâm sàng (num_previous_visits, NACCVNUM, years_since_MCI,...)
        # và ngày lịch với format='mixed' (chống lỗi NaT do lẫn lộn định dạng ngày),
        # hoàn toàn độc lập với index label của DataFrame (phòng chống lỗi duplicate index).
        temp_df = pd.DataFrame({"NACCID": clean_naccid.values, "__row_pos": np.arange(len(df))})

        # 1. Thu thập TẤT CẢ chuỗi thứ tự lượt khám dạng số (num_previous_visits, NACCVNUM, VISITNUM, years_since_MCI,...)
        seq_candidates = ["num_previous_visits", "NACCVNUM", "VISITNUM", "years_since_MCI", "time_years", "years_from_baseline"]
        present_seq_cols = [c for c in seq_candidates if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        valid_seq_cols = []
        for c in present_seq_cols:
            s_num = pd.to_numeric(df[c], errors="coerce")
            if s_num.notna().any():
                temp_df[f"__seq_{c}"] = s_num.values
                valid_seq_cols.append(c)

        has_seq = len(valid_seq_cols) > 0
        if has_seq:
            temp_df["__time_seq"] = temp_df[f"__seq_{valid_seq_cols[0]}"]

        # 2. Tìm TẤT CẢ các cột ngày lịch thực sự và chuyển đổi sang datetime an toàn (chống lỗi int64 YYYYMMDD -> nanosecond epoch 1970)
        calendar_candidates = ["VISITDATE", "LANDMARK_DATE", "visit_date", "landmark_date"]
        present_cal_cols = [c for c in calendar_candidates if c in df.columns]
        valid_cal_cols = []
        for c in present_cal_cols:
            parsed_dt = _parse_calendar_series_safe(df[c])
            if parsed_dt.notna().any():
                temp_df[f"__cal_{c}"] = parsed_dt.values
                valid_cal_cols.append(c)

        has_calendar = len(valid_cal_cols) > 0
        if has_calendar:
            temp_df["__time_dt"] = temp_df[f"__cal_{valid_cal_cols[0]}"]

        # Helper kiểm tra giá trị baseline theo từng loại cột sequence
        def _is_base_val(col_name, val):
            if pd.isna(val) or col_name is None:
                return False
            if col_name in ["num_previous_visits", "years_since_MCI", "time_years", "years_from_baseline"]:
                return (val == 0 or val == 0.0)
            elif col_name in ["NACCVNUM", "VISITNUM"]:
                return (val == 1 or val == 1.0)
            return False

        # [LỖI 4 & Issue 4 FIX + FIX CHỌN NGUỒN THỜI GIAN THEO BỆNH NHÂN]:
        # Chọn nguồn thời gian theo mức độ đầy đủ trên từng bệnh nhân, ưu tiên nguồn hợp lệ,
        # và kiểm tra mâu thuẫn giữa tất cả các nguồn thời gian (lịch và sequence).
        order_key = pd.Series(np.nan, index=temp_df.index, dtype=float)

        for pat_id, pat_group in temp_df.groupby("NACCID"):
            p_idx = pat_group.index
            n_visits = len(pat_group)

            if n_visits == 1:
                order_key.loc[p_idx[0]] = 1.0
                continue

            # Thu thập các nguồn thời gian có dữ liệu thực tế của riêng bệnh nhân này
            pat_cal_sources = {}
            for c in valid_cal_cols:
                s = pat_group[f"__cal_{c}"]
                if s.notna().any():
                    pat_cal_sources[c] = s

            pat_seq_sources = {}
            for c in valid_seq_cols:
                s = pat_group[f"__seq_{c}"]
                if s.notna().any():
                    pat_seq_sources[c] = s

            if len(pat_cal_sources) == 0 and len(pat_seq_sources) == 0:
                # Không có bất kỳ thông tin thời gian nào cho bệnh nhân có nhiều lượt khám
                order_key.loc[p_idx] = np.nan
                continue

            # 1. Kiểm tra bất nhất / mâu thuẫn giữa TẤT CẢ các cặp nguồn thời gian của bệnh nhân
            all_pat_sources = []
            for c, s in pat_cal_sources.items():
                all_pat_sources.append((c, True, s))
            for c, s in pat_seq_sources.items():
                all_pat_sources.append((c, False, s))

            conflict_found = False
            n_src = len(all_pat_sources)
            for src_a_idx in range(n_src):
                name_a, is_cal_a, s_a = all_pat_sources[src_a_idx]
                for src_b_idx in range(src_a_idx + 1, n_src):
                    name_b, is_cal_b, s_b = all_pat_sources[src_b_idx]

                    for i in range(n_visits):
                        idx_i = p_idx[i]
                        v_a_i = s_a.loc[idx_i]
                        v_b_i = s_b.loc[idx_i]

                        for j in range(i + 1, n_visits):
                            idx_j = p_idx[j]
                            v_a_j = s_a.loc[idx_j]
                            v_b_j = s_b.loc[idx_j]

                            # a) Đảo ngược thứ tự thời gian giữa 2 nguồn bất kỳ
                            if pd.notna(v_a_i) and pd.notna(v_a_j) and pd.notna(v_b_i) and pd.notna(v_b_j):
                                if (v_a_i < v_a_j and v_b_i > v_b_j) or (v_a_i > v_a_j and v_b_i < v_b_j):
                                    conflict_found = True
                                    break

                            # b) Mâu thuẫn baseline khi một nguồn chỉ thiếu một phần hoặc giữa 2 sequence
                            if not is_cal_a:
                                if _is_base_val(name_a, v_a_i):
                                    if pd.notna(v_b_i) and pd.notna(v_b_j) and v_b_j < v_b_i and not _is_base_val(name_a, v_a_j):
                                        conflict_found = True
                                        break
                                    if (not is_cal_b) and _is_base_val(name_b, v_b_j):
                                        conflict_found = True
                                        break
                                if _is_base_val(name_a, v_a_j):
                                    if pd.notna(v_b_i) and pd.notna(v_b_j) and v_b_i < v_b_j and not _is_base_val(name_a, v_a_i):
                                        conflict_found = True
                                        break
                                    if (not is_cal_b) and _is_base_val(name_b, v_b_i):
                                        conflict_found = True
                                        break

                            if not is_cal_b:
                                if _is_base_val(name_b, v_b_i):
                                    if pd.notna(v_a_i) and pd.notna(v_a_j) and v_a_j < v_a_i and not _is_base_val(name_b, v_b_j):
                                        conflict_found = True
                                        break
                                if _is_base_val(name_b, v_b_j):
                                    if pd.notna(v_a_i) and pd.notna(v_a_j) and v_a_i < v_a_j and not _is_base_val(name_b, v_b_i):
                                        conflict_found = True
                                        break

                        if conflict_found:
                            break
                    if conflict_found:
                        break
                if conflict_found:
                    break

            if conflict_found:
                # Bất nhất / mâu thuẫn thời gian -> Loại bệnh nhân khỏi First-Visit sensitivity
                order_key.loc[p_idx] = np.nan
                continue

            # 2. Xác định lượt khám đầu tiên khi không có mâu thuẫn
            earliest_in_pat = None

            # a) Nếu có ngày lịch đầy đủ và phân biệt tuyệt đối
            for c, p_dt in pat_cal_sources.items():
                if p_dt.notna().all() and p_dt.nunique() == n_visits:
                    earliest_in_pat = p_dt.idxmin()
                    break

            # b) Nếu ngày lịch đầy đủ nhưng có trùng lặp tại min, phân định bằng sequence
            if earliest_in_pat is None:
                for c, p_dt in pat_cal_sources.items():
                    if p_dt.notna().all():
                        min_d = p_dt.min()
                        tied_d_idx = pat_group[p_dt == min_d].index
                        for sc, p_seq in pat_seq_sources.items():
                            if p_seq.loc[tied_d_idx].notna().all() and p_seq.loc[tied_d_idx].nunique() == len(tied_d_idx):
                                earliest_in_pat = p_seq.loc[tied_d_idx].idxmin()
                                break
                        if earliest_in_pat is not None:
                            break

            # c) Nếu có chuỗi lượt khám (sequence) đầy đủ và phân biệt tuyệt đối
            if earliest_in_pat is None:
                for sc, p_seq in pat_seq_sources.items():
                    if p_seq.notna().all() and p_seq.nunique() == n_visits:
                        earliest_in_pat = p_seq.idxmin()
                        break

            # d) Nếu sequence đầy đủ nhưng có trùng lặp tại min, phân định bằng ngày lịch hoặc sequence khác
            if earliest_in_pat is None:
                for sc, p_seq in pat_seq_sources.items():
                    if p_seq.notna().all():
                        min_s = p_seq.min()
                        tied_s_idx = pat_group[p_seq == min_s].index
                        # Thử bằng ngày lịch
                        for c, p_dt in pat_cal_sources.items():
                            if p_dt.loc[tied_s_idx].notna().all() and p_dt.loc[tied_s_idx].nunique() == len(tied_s_idx):
                                earliest_in_pat = p_dt.loc[tied_s_idx].idxmin()
                                break
                        if earliest_in_pat is not None:
                            break
                        # Thử bằng sequence khác
                        for sc2, p_seq2 in pat_seq_sources.items():
                            if sc2 != sc and p_seq2.loc[tied_s_idx].notna().all() and p_seq2.loc[tied_s_idx].nunique() == len(tied_s_idx):
                                earliest_in_pat = p_seq2.loc[tied_s_idx].idxmin()
                                break
                        if earliest_in_pat is not None:
                            break

            # e) Kiểm tra sequence baseline duy nhất hoặc nhiều baseline
            if earliest_in_pat is None:
                for sc, p_seq in pat_seq_sources.items():
                    is_baseline = p_seq.apply(lambda val: _is_base_val(sc, val))
                    if is_baseline.sum() == 1:
                        base_idx = pat_group[is_baseline].index[0]
                        cand_valid = True
                        # Kiểm tra xem có bất kỳ nguồn nào có giá trị nhỏ hơn baseline không
                        for c, p_dt in pat_cal_sources.items():
                            base_dt = p_dt.loc[base_idx]
                            if pd.notna(base_dt) and (p_dt.dropna() < base_dt).any():
                                cand_valid = False
                                break
                        if cand_valid:
                            for sc2, p_seq2 in pat_seq_sources.items():
                                base_s = p_seq2.loc[base_idx]
                                if pd.notna(base_s) and (p_seq2.dropna() < base_s).any():
                                    cand_valid = False
                                    break
                        if cand_valid:
                            earliest_in_pat = base_idx
                            break
                    elif is_baseline.sum() > 1:
                        base_indices = pat_group[is_baseline].index
                        # Phân định bằng ngày lịch
                        for c, p_dt in pat_cal_sources.items():
                            base_dts = p_dt.loc[base_indices]
                            if base_dts.notna().all() and base_dts.nunique() == len(base_dts):
                                earliest_in_pat = base_dts.idxmin()
                                break
                        if earliest_in_pat is not None:
                            break
                        # Phân định bằng sequence khác
                        for sc2, p_seq2 in pat_seq_sources.items():
                            if sc2 != sc:
                                base_seqs = p_seq2.loc[base_indices]
                                if base_seqs.notna().all() and base_seqs.nunique() == len(base_seqs):
                                    earliest_in_pat = base_seqs.idxmin()
                                    break
                        if earliest_in_pat is not None:
                            break

            # f) Tìm ứng viên V* sao cho với mọi lượt khám khác V, đều có bằng chứng chắc chắn V diễn ra SAU V*
            if earliest_in_pat is None:
                candidates = []
                for cand_idx in p_idx:
                    cand_proven_earliest = True

                    for other_idx in p_idx:
                        if other_idx == cand_idx:
                            continue
                        has_proof = False
                        # Chứng minh qua ngày lịch
                        for c, p_dt in pat_cal_sources.items():
                            oth_dt = p_dt.loc[other_idx]
                            cand_dt = p_dt.loc[cand_idx]
                            if pd.notna(cand_dt) and pd.notna(oth_dt) and oth_dt > cand_dt:
                                has_proof = True
                                break
                        if not has_proof:
                            # Chứng minh qua sequence
                            for sc, p_seq in pat_seq_sources.items():
                                oth_seq = p_seq.loc[other_idx]
                                cand_seq = p_seq.loc[cand_idx]
                                if pd.notna(cand_seq) and pd.notna(oth_seq) and oth_seq > cand_seq:
                                    has_proof = True
                                    break

                        if not has_proof:
                            cand_proven_earliest = False
                            break

                    if cand_proven_earliest:
                        candidates.append(cand_idx)

                if len(candidates) == 1:
                    earliest_in_pat = candidates[0]
                else:
                    earliest_in_pat = None

            if earliest_in_pat is not None:
                order_key.loc[p_idx] = 2.0
                order_key.loc[earliest_in_pat] = 1.0
            else:
                order_key.loc[p_idx] = np.nan

        temp_df["__order_key"] = order_key

        # [LỖI MỚI 1 FIX]: Kiểm tra và triệt tiêu các trường hợp có nhiều hơn 1 dòng cùng nhận order_key == 1.0
        # (Ví dụ: 2 lượt khám cùng ngày trong Case 1, hoặc 2 lượt khám cùng sequence min trong Case 2).
        # Tuyệt đối không để thứ tự dòng ngẫu nhiên trong file CSV quyết định.
        first_candidates = temp_df[temp_df["__order_key"] == 1.0]
        tied_pat_counts = first_candidates["NACCID"].value_counts()
        tied_pats = tied_pat_counts[tied_pat_counts > 1].index

        for pat_id in tied_pats:
            pat_tied_mask = (temp_df["NACCID"] == pat_id) & (temp_df["__order_key"] == 1.0)
            tied_indices = temp_df[pat_tied_mask].index

            resolved_idx = None
            # Thử phân định bằng bất kỳ ngày lịch nào (nếu tất cả các dòng tranh chấp đều có ngày lịch đầy đủ và phân biệt)
            for c in valid_cal_cols:
                t_dt = temp_df.loc[tied_indices, f"__cal_{c}"]
                if t_dt.notna().all() and t_dt.nunique() == len(t_dt):
                    resolved_idx = t_dt.idxmin()
                    break
            # Thử phân định bằng bất kỳ sequence nào (nếu tất cả các dòng tranh chấp đều có sequence đầy đủ và phân biệt)
            if resolved_idx is None:
                for c in valid_seq_cols:
                    t_seq = temp_df.loc[tied_indices, f"__seq_{c}"]
                    if t_seq.notna().all() and t_seq.nunique() == len(t_seq):
                        resolved_idx = t_seq.idxmin()
                        break

            if resolved_idx is not None:
                order_key.loc[tied_indices] = 2.0
                order_key.loc[resolved_idx] = 1.0
            else:
                # Không thể phân biệt các lượt khám trùng lặp -> TỪ CHỐI bệnh nhân này!
                order_key.loc[temp_df["NACCID"] == pat_id] = np.nan

        temp_df["__order_key"] = order_key

        # [LỖI 2 FIX]: Chỉ lấy các lượt khám được xác thực chắc chắn là First-Visit (__order_key == 1.0)
        # Loại bỏ triệt để các bệnh nhân bị từ chối do timeline không đầy đủ/mơ hồ
        valid_first_visits = temp_df[temp_df["__order_key"] == 1.0]

        if len(valid_first_visits) == 0:
            raise ValueError(
                "LỖI TOÀN VẸN TIMELINE: Không thể xác định chắc chắn lượt khám đầu tiên (First-Visit) "
                "cho bất kỳ bệnh nhân nào trong tập dữ liệu! Toàn bộ bệnh nhân có timeline không đầy đủ đều bị từ chối."
            )

        earliest_pos = valid_first_visits.sort_values(
            by=["NACCID", "__row_pos"], ascending=[True, True], kind="mergesort"
        ).groupby("NACCID", sort=False)["__row_pos"].first().to_numpy()

        n_total_pats = temp_df["NACCID"].nunique()
        n_accepted_pats = len(earliest_pos)
        if n_accepted_pats < n_total_pats:
            n_rejected = n_total_pats - n_accepted_pats
            print(
                f"\n[CẢNH BÁO FIRST-VISIT TIMELINE]: Đã từ chối {n_rejected} bệnh nhân do timeline không đầy đủ "
                f"hoặc không thể xác định chắc chắn lượt khám đầu tiên. "
                f"Đánh giá First-Visit AE-IBS được thực hiện trên {n_accepted_pats}/{n_total_pats} bệnh nhân đạt chuẩn."
            )

        sub_df = df.iloc[earliest_pos].reset_index(drop=True)
        sub_surv = surv_matrix[earliest_pos, :]
        return compute_ibs(sub_df, sub_surv, time_grid)



    # [AUDIT FIX - A01]: Cân bằng trọng số bệnh nhân chính xác tại từng mốc thời gian t (Equal-Patient Weighting at each t)
    # Tại mỗi mốc t, nếu bệnh nhân i có k_i(t) > 0 lượt khám có trạng thái xác định (usable),
    # mỗi lượt khám nhận trọng số 1 / k_i(t), đảm bảo tổng đóng góp của mỗi bệnh nhân tại mốc t luôn bằng đúng 1.0.
    left_limits  = left_vals[:, None]
    right_limits = right_vals[:, None]
    T = time_grid[None, :]

    mask            = (left_limits < T) & (right_limits > T)
    usable_mask     = (1.0 - mask.astype(float))
    survival_status = (left_limits >= T).astype(float)
    sq_err          = np.square(surv_matrix - survival_status)

    pat_ids, pat_inv = np.unique(clean_naccid.to_numpy(), return_inverse=True)
    n_times = len(time_grid)
    bs_grid = np.zeros(n_times, dtype=float)

    for j in range(n_times):
        u_col = usable_mask[:, j]
        counts_pat = np.bincount(pat_inv, weights=u_col, minlength=len(pat_ids))
        counts_for_visits = counts_pat[pat_inv]
        # [AUDIT FIX - B04]: Phép chia an toàn tuyệt đối với np.divide tránh RuntimeWarning & FloatingPointError
        valid_visit_mask = (counts_for_visits > 0) & (u_col > 0)
        weights_col = np.divide(
            1.0,
            counts_for_visits,
            out=np.zeros_like(counts_for_visits, dtype=float),
            where=valid_visit_mask
        )
        n_usable_patients = float(np.sum(counts_pat > 0))
        if n_usable_patients > 0:
            bs_grid[j] = float(np.sum(sq_err[:, j] * weights_col) / n_usable_patients)
        else:
            bs_grid[j] = np.nan



    if not np.all(np.isfinite(bs_grid)):

        bad_idx = np.where(~np.isfinite(bs_grid))[0]

        raise ValueError(

            f"LỖI: Patient-weighted IBS grid có {len(bad_idx)}/{len(time_grid)} mốc không hợp lệ!"

        )



    ibs = trapezoid(bs_grid, time_grid) / (time_grid[-1] - time_grid[0])

    return float(ibs)



# ==============================================================================

# 5. THỰC THI FULL NESTED PIPELINE

# ==============================================================================

def run_single_outer_fold(o_fold, feature_selection_mode="baseline_aligned"):
    # [AUDIT FIX - A02]: Kiểm tra bắt buộc feature_selection_mode hợp lệ
    VALID_FS_MODES = ("baseline_aligned", "nested_inner_cv")
    if feature_selection_mode not in VALID_FS_MODES:
        raise ValueError(
            f"FATAL [A02]: feature_selection_mode='{feature_selection_mode}' không hợp lệ! "
            f"Chỉ chấp nhận một trong hai chế độ: {VALID_FS_MODES}."
        )

    t_fstart = time.time()

    print(f"\n{'='*35} OUTER FOLD {o_fold}/5 {'='*35}")

    # 0. [XÁC THỰC MẬT MÃ 10 TỆP DYNAMIC FOLD CỦA OUTER FOLD NÀY VỚI MANIFEST ĐÃ KHÓA] (Issue 3)
    verify_dynamic_folds_manifest(outer_folds=[o_fold])

    fold_dir = DYNAMIC_DIR / f"outer_fold_{o_fold}"

    

    # 1. Đọc Outer Train & Outer Val, chuẩn hóa khoảng trắng NACCID và kiểm tra chống rò rỉ bệnh nhân
    def _clean_fold_ids(df_in: pd.DataFrame, tag: str, v_col_name: str = None) -> pd.DataFrame:
        if "NACCID" not in df_in.columns:
            raise ValueError(f"LỖI TOÀN VẸN [{tag}]: Thiếu cột định danh bắt buộc 'NACCID'!")
        if df_in["NACCID"].isna().any():
            raise ValueError(f"LỖI TOÀN VẸN [{tag}]: Cột 'NACCID' chứa giá trị NaN/Null!")
        df_in["NACCID"] = df_in["NACCID"].astype(str).str.strip()
        if df_in["NACCID"].str.lower().isin({"", "nan", "none", "null", "<na>", "unknown", "n/a", "na"}).any():
            raise ValueError(f"LỖI TOÀN VẸN [{tag}]: Cột 'NACCID' chứa chuỗi rỗng hoặc placeholder không hợp lệ!")
        if v_col_name is not None and v_col_name in df_in.columns and pd.api.types.is_string_dtype(df_in[v_col_name]):
            df_in[v_col_name] = df_in[v_col_name].astype(str).str.strip()
        return df_in

    out_tr_df = pd.read_csv(fold_dir / "outer_train.csv", dtype={"NACCID": str})
    out_va_df = pd.read_csv(fold_dir / "outer_val.csv", dtype={"NACCID": str})
    candidate_v_cols = ["VISITDATE", "LANDMARK_DATE", "visit_date", "landmark_date", "NACCVNUM", "years_since_MCI"]
    inner_v_col = next((c for c in candidate_v_cols if c in out_tr_df.columns), None)
    out_tr_df = _clean_fold_ids(out_tr_df, f"Outer Train Fold {o_fold}", inner_v_col)
    out_va_df = _clean_fold_ids(out_va_df, f"Outer Val Fold {o_fold}", inner_v_col)

    out_tr_pats = set(out_tr_df["NACCID"])
    out_va_pats = set(out_va_df["NACCID"])

    if len(out_tr_pats.intersection(out_va_pats)) != 0:
        raise ValueError(
            f"LỖI TOÀN VẸN OUTER FOLD {o_fold}: Phát hiện rò rỉ dữ liệu giữa Outer Train và Outer Val! "
            f"Chồng lấn {len(out_tr_pats.intersection(out_va_pats))} bệnh nhân."
        )

    # Chẩn đoán N_usable trên Outer Val (Tách bạch Rows vs Unique Patients)
    n_usable_outer = get_n_usable(out_va_df)
    print(f"📊 Outer Val Sample: {len(out_va_df)} rows ({out_va_df['NACCID'].nunique()} patients) | Rows @1y={n_usable_outer['usable_rows_1y']} (Pats: {n_usable_outer['usable_patients_1y']}) | @3y={n_usable_outer['usable_rows_3y']} (Pats: {n_usable_outer['usable_patients_3y']}) | @5y={n_usable_outer['usable_rows_5y']} (Pats: {n_usable_outer['usable_patients_5y']})")

    # 2. Đọc 4 Inner Folds và kiểm tra toàn vẹn phân hoạch đối ngẫu (P0 Hardened Gate)
    key_cols = ["NACCID"] if inner_v_col is None else ["NACCID", inner_v_col]

    # Kiểm tra không có bản ghi trùng lặp trên outer folds (Issue 2)
    if out_tr_df.duplicated(subset=key_cols).any():
        n_dup = int(out_tr_df.duplicated(subset=key_cols).sum())
        raise ValueError(f"LỖI TOÀN VẸN: Outer Train fold {o_fold} chứa {n_dup} lượt khám bị trùng lặp trên khóa {key_cols}!")
    if out_va_df.duplicated(subset=key_cols).any():
        n_dup = int(out_va_df.duplicated(subset=key_cols).sum())
        raise ValueError(f"LỖI TOÀN VẸN: Outer Val fold {o_fold} chứa {n_dup} lượt khám bị trùng lặp trên khóa {key_cols}!")

    out_tr_visits = set(zip(out_tr_df["NACCID"], out_tr_df[inner_v_col])) if inner_v_col else set(out_tr_df["NACCID"])

    inner_data = {}
    inner_va_pats_list = []
    inner_va_visits_list = []

    for i_fold in range(1, 5):
        tr = pd.read_csv(fold_dir / f"inner_fold_{i_fold}_train.csv", dtype={"NACCID": str})
        va = pd.read_csv(fold_dir / f"inner_fold_{i_fold}_val.csv", dtype={"NACCID": str})
        tr = _clean_fold_ids(tr, f"Inner {i_fold} Train Fold {o_fold}", inner_v_col)
        va = _clean_fold_ids(va, f"Inner {i_fold} Val Fold {o_fold}", inner_v_col)

        # [Issue 2]: Kiểm tra không có bản ghi trùng lặp trong từng Inner Fold
        if tr.duplicated(subset=key_cols).any():
            n_dup = int(tr.duplicated(subset=key_cols).sum())
            raise ValueError(f"LỖI TOÀN VẸN: Inner {i_fold} Train fold {o_fold} chứa {n_dup} lượt khám bị trùng lặp trên khóa {key_cols}!")
        if va.duplicated(subset=key_cols).any():
            n_dup = int(va.duplicated(subset=key_cols).sum())
            raise ValueError(f"LỖI TOÀN VẸN: Inner {i_fold} Val fold {o_fold} chứa {n_dup} lượt khám bị trùng lặp trên khóa {key_cols}!")

        # [Issue 2]: Tổng số dòng của Inner Train và Inner Val phải bằng Outer Train
        if len(tr) + len(va) != len(out_tr_df):
            raise ValueError(
                f"LỖI TOÀN VẸN INNER FOLD: Tổng số dòng Inner Train {i_fold} ({len(tr)}) + Inner Val {i_fold} ({len(va)}) "
                f"không bằng Outer Train ({len(out_tr_df)})!"
            )

        in_tr_pats = set(tr["NACCID"])
        in_va_pats = set(va["NACCID"])

        # a) Rời nhau giữa inner train và val (patient-level disjoint)
        if not in_tr_pats.isdisjoint(in_va_pats):
            raise ValueError(f"LỖI: Inner {i_fold} Train và Val bị trùng NACCID ({len(in_tr_pats & in_va_pats)} bệnh nhân)!")

        # b) Là tập con của outer train
        if not in_tr_pats.issubset(out_tr_pats):
            raise ValueError(f"LỖI: Inner {i_fold} Train chứa bệnh nhân ngoài Outer Train!")
        if not in_va_pats.issubset(out_tr_pats):
            raise ValueError(f"LỖI: Inner {i_fold} Val chứa bệnh nhân ngoài Outer Train!")

        # c) Hoàn toàn cách ly khỏi outer val
        if len(in_tr_pats.intersection(out_va_pats)) != 0:
            raise ValueError(f"LỖI: Inner {i_fold} Train dính Outer Val ({len(in_tr_pats & out_va_pats)} bệnh nhân)!")
        if len(in_va_pats.intersection(out_va_pats)) != 0:
            raise ValueError(f"LỖI: Inner {i_fold} Val dính Outer Val ({len(in_va_pats & out_va_pats)} bệnh nhân)!")

        # d) [P0 MỚI]: Đối ngẫu inner train U inner val = outer train (100% bệnh nhân & lượt khám)
        if (in_tr_pats | in_va_pats) != out_tr_pats:
            missing_in_pats = out_tr_pats - (in_tr_pats | in_va_pats)
            raise ValueError(
                f"LỖI TOÀN VẸN INNER FOLD: Hợp Inner Train {i_fold} và Inner Val {i_fold} thiếu {len(missing_in_pats)} bệnh nhân của Outer Train!"
            )
        
        in_tr_visits = set(zip(tr["NACCID"], tr[inner_v_col])) if inner_v_col else set(tr["NACCID"])
        in_va_visits = set(zip(va["NACCID"], va[inner_v_col])) if inner_v_col else set(va["NACCID"])
        if (in_tr_visits | in_va_visits) != out_tr_visits:
            missing_in_vis = out_tr_visits - (in_tr_visits | in_va_visits)
            raise ValueError(
                f"LỖI TOÀN VẸN INNER FOLD: Hợp Inner Train {i_fold} và Inner Val {i_fold} thiếu {len(missing_in_vis)} lượt khám của Outer Train!"
            )

        # e) [P0 MỚI - Issue 1]: Đối chiếu nội dung đặc trưng và nhãn giữa hợp (Inner Train U Inner Val) và Outer Train
        inner_union = pd.concat([tr, va], ignore_index=True)
        common_cols = [c for c in out_tr_df.columns if c in inner_union.columns]
        if len(common_cols) != len(out_tr_df.columns):
            missing_cols = set(out_tr_df.columns) - set(inner_union.columns)
            raise ValueError(f"LỖI TOÀN VẸN: Inner Fold {i_fold} thiếu các cột so với Outer Train: {missing_cols}")

        s_outer = out_tr_df.sort_values(by=key_cols).reset_index(drop=True)
        s_inner = inner_union.sort_values(by=key_cols).reset_index(drop=True)

        for col in ["left_days", "right_days", "event"] + [c for c in s_outer.columns if c not in key_cols]:
            if col not in s_inner.columns:
                continue
            s1 = s_outer[col]
            s2 = s_inner[col]
            if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
                v1 = s1.to_numpy(dtype=float)
                v2 = s2.to_numpy(dtype=float)
                both_nan = np.isnan(v1) & np.isnan(v2)
                both_posinf = np.isposinf(v1) & np.isposinf(v2)
                both_neginf = np.isneginf(v1) & np.isneginf(v2)
                fin = np.isfinite(v1) & np.isfinite(v2)
                mismatch = ~(both_nan | both_posinf | both_neginf | (fin & np.isclose(v1, v2, atol=1e-7, rtol=1e-7)))
                if np.any(mismatch):
                    idx_bad = np.where(mismatch)[0][0]
                    raise ValueError(
                        f"LỖI TOÀN VẸN INNER FOLD: Phát hiện dữ liệu cột '{col}' ở Inner Fold {i_fold} bị sai lệch so với Outer Train!\n"
                        f"Bệnh nhân: {s_outer.loc[idx_bad, 'NACCID']}, Giá trị Outer: {v1[idx_bad]}, Giá trị Inner: {v2[idx_bad]}"
                    )
            else:
                mismatch = ~(s1.isna() & s2.isna()) & (s1 != s2)
                if mismatch.any():
                    idx_bad = mismatch.idxmax()
                    raise ValueError(
                        f"LỖI TOÀN VẸN INNER FOLD: Phát hiện dữ liệu cột '{col}' ở Inner Fold {i_fold} bị sai lệch so với Outer Train!\n"
                        f"Bệnh nhân: {s_outer.loc[idx_bad, 'NACCID']}, Giá trị Outer: {s1[idx_bad]}, Giá trị Inner: {s2[idx_bad]}"
                    )

        inner_va_pats_list.append(in_va_pats)
        inner_va_visits_list.append(in_va_visits)
        inner_data[i_fold] = {"tr": tr, "va": va, "n_usable": get_n_usable(va)}

    # e) [P0 MỚI]: Bốn Inner Validation tạo thành một phân hoạch chuẩn tắc của Outer Train
    # (i) Đôi một rời nhau giữa 4 inner validation
    for a in range(4):
        for b in range(a + 1, 4):
            overlap_p = inner_va_pats_list[a] & inner_va_pats_list[b]
            if overlap_p:
                raise ValueError(f"LỖI PHÂN HOẠCH INNER: Inner Val {a+1} và Inner Val {b+1} có {len(overlap_p)} bệnh nhân trùng nhau!")
            overlap_v = inner_va_visits_list[a] & inner_va_visits_list[b]
            if overlap_v:
                raise ValueError(f"LỖI PHÂN HOẠCH INNER: Inner Val {a+1} và Inner Val {b+1} có {len(overlap_v)} lượt khám trùng nhau!")

    # (ii) Hợp của 4 inner validation phủ kín 100% Outer Train
    union_inner_va_pats = set().union(*inner_va_pats_list)
    if union_inner_va_pats != out_tr_pats:
        raise ValueError(f"LỖI PHÂN HOẠCH INNER: Hợp 4 Inner Val không phủ đủ Outer Train (thiếu {len(out_tr_pats - union_inner_va_pats)} bệnh nhân)!")
    union_inner_va_vis = set().union(*inner_va_visits_list)
    if union_inner_va_vis != out_tr_visits:
        raise ValueError(f"LỖI PHÂN HOẠCH INNER: Hợp 4 Inner Val không phủ đủ Outer Train (thiếu {len(out_tr_visits - union_inner_va_vis)} lượt khám)!")

        

    inner_n_usable = {

        f"inner_fold_{i}": inner_data[i]["n_usable"]

        for i in range(1, 5)

    }

    # ----------------------------------------------------------------------

    # BƯỚC A: CHỌN CẤU HÌNH BẰNG 1-SE RULE CỦA BASELINE TRONG 4 INNER FOLDS

    # [GHI CHÚ PHƯƠNG PHÁP LUẬN / METHODOLOGY NOTE]:

    # Early stopping (aft-nloglik) và điểm Inner Val IBS ở đây hoàn toàn nằm trong

    # vòng lặp Inner CV nội bộ, phục vụ ĐỘC QUYỀN mục đích ranking/lựa chọn cấu hình (1-SE Rule).

    # [VỀ TÍNH KHÔNG CHỆCH & RỦI RO DATA LEAKAGE]:

    # Outer Val AE-IBS được đánh giá trên tập Outer Validation độc lập ở cấp độ bệnh nhân

    # (Patient-Level Disjoint) nhằm mục tiêu so sánh đối chiếu với Baseline.

    # TUY NHIÊN, khi chạy ở chế độ 'baseline_aligned' (mặc định), 15 đặc trưng lâm sàng cốt lõi

    # trong C1 được kế thừa từ toàn bộ DEV của Baseline trước khi chia fold. Do đó, Outer IBS

    # đóng vai trò là "thước đo đối chiếu benchmark" (benchmark comparative estimate) và có thể

    # mang tính lạc quan nhẹ (optimism) do feature pre-selection, chứ KHÔNG phải ước lượng

    # hoàn toàn không chệch (strictly unbiased generalization estimate).

    # Để đạt tính không chệch triệt để (zero leakage), kích hoạt mode='nested_inner_cv'.

    # ----------------------------------------------------------------------

    if feature_selection_mode == "nested_inner_cv":
        print(f"\n[Outer {o_fold}] Kích hoạt Truly Nested Feature Selection trên 4 Inner Folds (Zero Leakage)...")
        fold_clinical_core = select_nested_clinical_features(inner_data)
        fold_configs = build_configurations(fold_clinical_core)
        print(f"   Selected Inner-CV Clinical Core ({len(fold_clinical_core)} feats): {fold_clinical_core}")
    else:
        fold_clinical_core = list(C1_CLINICAL_CORE)
        fold_configs = CONFIGURATIONS

    print(f"\n[Outer {o_fold} - Bước A] Đánh giá C1-C5 và áp dụng 1-SE Rule của Baseline...")

    ablation_mean_ibs = {}

    ablation_fold_ibs = {}



    for cfg_name, feat_list in fold_configs.items():

        inner_ibs = []

        inner_dm_a = {

            i_f: (

                validate_and_prepare_dmatrix(inner_data[i_f]["tr"], feat_list),

                validate_and_prepare_dmatrix(inner_data[i_f]["va"], feat_list)

            ) for i_f in range(1, 5)

        }

        for i_fold in range(1, 5):

            dtr, dva = inner_dm_a[i_fold]

            bst = xgb.train(

                REF_PARAMS, dtr, num_boost_round=1200, 

                evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False

            )

            best_round = int(bst.best_iteration) + 1

            surv = predict_survival(bst, dva, TIME_GRID, best_round, REF_PARAMS["aft_loss_distribution"], REF_PARAMS["aft_loss_distribution_scale"])

            ibs = compute_ibs(inner_data[i_fold]["va"], surv, TIME_GRID)

            if not np.isfinite(ibs):

                raise ValueError(f"LỖI: Inner IBS không hợp lệ ({ibs}) tại Outer {o_fold}, Inner {i_fold}, Config {cfg_name}!")

            inner_ibs.append(ibs)

            del bst, surv

        del inner_dm_a

        gc.collect()



        ablation_mean_ibs[cfg_name] = float(np.mean(inner_ibs))

        ablation_fold_ibs[cfg_name] = inner_ibs

        print(f"   • {cfg_name:<20}: Mean Inner IBS = {ablation_mean_ibs[cfg_name]:.6f}")



    # 1-SE RULE THEO ĐÚNG CÔNG THỨC BASELINE (STEP 15B)

    best_cfg_by_min = min(ablation_mean_ibs, key=ablation_mean_ibs.get)

    best_mean = ablation_mean_ibs[best_cfg_by_min]

    best_folds = ablation_fold_ibs[best_cfg_by_min]

    se_best = float(np.std(best_folds, ddof=1) / np.sqrt(4))

    threshold_1se = best_mean + se_best



    selected_cfg_name = None

    for cfg_name in fold_configs.keys():

        if ablation_mean_ibs[cfg_name] <= threshold_1se:

            selected_cfg_name = cfg_name

            break

    if selected_cfg_name is None:
        raise ValueError("1-SE Rule không tìm được cấu hình!")



    selected_features = fold_configs[selected_cfg_name]

    print(f"\n  ─── 1-SE Rule (Baseline Protocol) ───────────────────")

    print(f"  Best Config (Min IBS) : {best_cfg_by_min} (IBS = {best_mean:.6f})")

    print(f"  SE (4 Inner Folds)    : {se_best:.6f}")

    print(f"  1-SE Threshold        : {threshold_1se:.6f}")

    print(f"  ✅ CẤU HÌNH ĐƯỢC CHỌN : {selected_cfg_name} ({len(selected_features)} features)")



    # ----------------------------------------------------------------------

    # BƯỚC B: HPO 30 CONFIGURATIONS TRÊN 4 INNER FOLDS (THEO RULE BASELINE STEP 14)

    # ----------------------------------------------------------------------

    print(f"\n[Outer {o_fold} - Bước B] HPO 30 configurations cho {selected_cfg_name}...")

    inner_dm_b = {

        i_f: (

            validate_and_prepare_dmatrix(inner_data[i_f]["tr"], selected_features),

            validate_and_prepare_dmatrix(inner_data[i_f]["va"], selected_features)

        ) for i_f in range(1, 5)

    }



    hpo_records = []

    for cfg in HPO_CONFIGS:

        dist = cfg["aft_loss_distribution"]

        scale = cfg["aft_loss_distribution_scale"]

        xgb_p = {

            "objective": "survival:aft", "eval_metric": "aft-nloglik", "tree_method": "hist",

            "aft_loss_distribution": dist, "aft_loss_distribution_scale": scale,

            "max_depth": cfg["max_depth"], "learning_rate": cfg["learning_rate"],

            "min_child_weight": cfg["min_child_weight"], "subsample": cfg["subsample"],

            "colsample_bytree": cfg["colsample_bytree"], "gamma": cfg["gamma"],

            "reg_alpha": cfg["reg_alpha"], "reg_lambda": cfg["reg_lambda"], 

            "nthread": 2, "seed": 42

        }

        inner_ibs_list, inner_rounds = [], []

        for i_fold in range(1, 5):

            dtr, dva = inner_dm_b[i_fold]

            

            bst = xgb.train(xgb_p, dtr, num_boost_round=1200, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)

            best_r = int(bst.best_iteration) + 1

            inner_rounds.append(best_r)

            surv = predict_survival(bst, dva, TIME_GRID, best_r, dist, scale)

            ibs = compute_ibs(inner_data[i_fold]["va"], surv, TIME_GRID)

            if not np.isfinite(ibs):

                raise ValueError(f"LỖI: HPO IBS không hợp lệ ({ibs}) tại Outer {o_fold}, Inner {i_fold}, CfgID {cfg['config_id']}!")

            inner_ibs_list.append(ibs)

            del bst, surv

        gc.collect()

            

        mean_hpo_ibs = float(np.mean(inner_ibs_list))

        avg_rounds = max(1, int(np.rint(np.mean(inner_rounds))))

        hpo_records.append({

            "cfg_id": cfg["config_id"],

            "mean_ibs": mean_hpo_ibs,

            "avg_round": avg_rounds,

            "inner_fold_ibs": inner_ibs_list,

            "params": xgb_p

        })

        

    del inner_dm_b

    gc.collect()

        

    best_hpo = min(hpo_records, key=lambda x: x["mean_ibs"])

    print(f"👉 [Outer {o_fold}] HPO Champion: Config {best_hpo['cfg_id']} | Inner IBS: {best_hpo['mean_ibs']:.6f} | Rounds: {best_hpo['avg_round']}")



    # ----------------------------------------------------------------------

    # BƯỚC C: REFIT TRÊN 100% OUTER TRAIN & ĐÁNH GIÁ TRÊN OUTER VAL

    # ----------------------------------------------------------------------

    print(f"\n[Outer {o_fold} - Bước C] Refit trên 100% Outer Train & Đánh giá Outer Val...")

    dm_outer_tr = validate_and_prepare_dmatrix(out_tr_df, selected_features)

    dm_outer_va = validate_and_prepare_dmatrix(out_va_df, selected_features)



    final_bst = xgb.train(best_hpo["params"], dm_outer_tr, num_boost_round=best_hpo["avg_round"])

    

    surv_outer = predict_survival(

        final_bst, dm_outer_va, TIME_GRID, best_hpo["avg_round"],

        distribution=best_hpo["params"]["aft_loss_distribution"],

        scale=best_hpo["params"]["aft_loss_distribution_scale"]

    )

    outer_val_ibs = compute_ibs(out_va_df, surv_outer, TIME_GRID)

    outer_val_ibs_pat_weighted = compute_patient_sensitivity_ibs(out_va_df, surv_outer, TIME_GRID, method="weighted")

    outer_val_ibs_first_visit = compute_patient_sensitivity_ibs(out_va_df, surv_outer, TIME_GRID, method="first_visit")

    runtime_fold = round(time.time() - t_fstart, 2)

    # [P0 MỚI - Issue P3]: Lưu mô hình Booster của outer fold và tính SHA-256 để phục vụ đối soát độc lập
    fold_model_path = OUT_DIR / f"nested_outer_fold_{o_fold}_model.json"
    final_bst.save_model(str(fold_model_path))
    fold_model_sha = hashlib.sha256(open(fold_model_path, "rb").read()).hexdigest()

    del dm_outer_tr, dm_outer_va, final_bst, surv_outer, inner_data, out_tr_df, out_va_df
    gc.collect()



    print(f"🏁 [OUTER FOLD {o_fold} XONG]: Selected: {selected_cfg_name} | Outer Val AE-IBS (Landmark): {outer_val_ibs:.6f} | Pat-Weighted: {outer_val_ibs_pat_weighted:.6f} | Runtime: {runtime_fold}s")



    feat_hash = compute_feature_set_hash(selected_features)

    data_hash = compute_data_hash(fold_dir)

    code_hash = compute_code_hash()

    hpo_space_hash = compute_hpo_space_hash(HPO_CONFIGS)



    fold_res = {

        "protocol_version": "v2.1_AE-IBS_1SE_HPO30_16feats",

        "feature_set_hash": feat_hash,

        "feature_list": selected_features,

        "data_hash": data_hash,

        "code_hash": code_hash,

        "hpo_space_hash": hpo_space_hash,

        "xgboost_version": xgb.__version__,

        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),

        "outer_fold": o_fold,

        "selected_config": selected_cfg_name,

        "n_features": len(selected_features),

        "1se_threshold": round(threshold_1se, 6),

        "best_hpo_id": best_hpo["cfg_id"],

        "model_file": fold_model_path.name,

        "model_sha256": fold_model_sha,

        "optimal_rounds": best_hpo["avg_round"],

        "inner_best_ibs": round(best_hpo["mean_ibs"], 6),

        "outer_val_IBS": round(outer_val_ibs, 6),

        "outer_val_IBS_patient_weighted": round(outer_val_ibs_pat_weighted, 6),

        "outer_val_IBS_first_visit": round(outer_val_ibs_first_visit, 6),

        "estimand_primary": "Landmark-level AE-IBS across 1.0->5.0 years (ambiguous exclusion under interval censoring)",

        "estimand_sensitivity": "Patient-weighted AE-IBS (equal-patient weighting at each evaluation time point)",

        "feature_selection_mode": feature_selection_mode,
        "clinical_core_features": fold_clinical_core,
        "feature_selection_provenance": "baseline_dev_top15" if feature_selection_mode == "baseline_aligned" else "nested_inner_cv_selection",

        "methodological_caveat": (

            "C1 clinical core features inherited from Baseline DEV; Outer IBS serves as comparative benchmark with potential mild pre-selection optimism."

            if feature_selection_mode == "baseline_aligned" else

            "Strictly nested feature selection performed within outer train inner folds (leakage-free)."

        ),

        "n_usable_outer_val": n_usable_outer,

        "n_usable_inner_val": inner_n_usable,

        "runtime_seconds": runtime_fold,

        "ablation_scores_inner": ablation_mean_ibs,

        "ablation_details_inner": ablation_fold_ibs,

        "best_hpo_params": best_hpo["params"],

        "hpo_details": hpo_records

    }

    # [P0 MỚI - Issue A]: Tính toán chữ ký mật mã học cho checkpoint payload
    fold_res["checkpoint_signature"] = compute_checkpoint_signature(fold_res)

    cp_path = OUT_DIR / f"nested_outer_fold_{o_fold}_summary.json"
    tmp_cp_path = OUT_DIR / f"nested_outer_fold_{o_fold}_summary.json.tmp"
    with open(tmp_cp_path, "w", encoding="utf-8") as f:
        json.dump(fold_res, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_cp_path, cp_path)

    # [P0 MỚI - Issue P3]: Khóa kết quả vào manifest độc lập
    record_outer_fold_manifest(o_fold, fold_res, cp_path, fold_model_path)



    return fold_res





def aggregate_and_report_results(outer_results, t_start=None):

    print("\n" + "=" * 85)

    print("🏆 TỔNG HỢP KẾT QUẢ FULL NESTED SELECTION & HPO")

    print("=" * 85)

    summary_df = pd.DataFrame(outer_results)

    

    # Bổ sung các thông số chi tiết của HPO Champion vào bảng

    summary_df["aft_distribution"] = summary_df["best_hpo_params"].apply(lambda p: p.get("aft_loss_distribution"))

    summary_df["aft_scale"] = summary_df["best_hpo_params"].apply(lambda p: p.get("aft_loss_distribution_scale"))

    summary_df["learning_rate"] = summary_df["best_hpo_params"].apply(lambda p: p.get("learning_rate"))

    summary_df["max_depth"] = summary_df["best_hpo_params"].apply(lambda p: p.get("max_depth"))

    

    # Bổ sung số lượng mẫu usable tại mốc 1, 3, 5 năm

    summary_df["usable_rows_1y"] = summary_df["n_usable_outer_val"].apply(lambda s: s.get("usable_rows_1y"))

    summary_df["usable_patients_1y"] = summary_df["n_usable_outer_val"].apply(lambda s: s.get("usable_patients_1y"))

    summary_df["usable_rows_3y"] = summary_df["n_usable_outer_val"].apply(lambda s: s.get("usable_rows_3y"))

    summary_df["usable_patients_3y"] = summary_df["n_usable_outer_val"].apply(lambda s: s.get("usable_patients_3y"))

    summary_df["usable_rows_5y"] = summary_df["n_usable_outer_val"].apply(lambda s: s.get("usable_rows_5y"))

    summary_df["usable_patients_5y"] = summary_df["n_usable_outer_val"].apply(lambda s: s.get("usable_patients_5y"))



    display_cols = ["outer_fold", "selected_config", "n_features", "best_hpo_id", "optimal_rounds", "outer_val_IBS"]
    if "outer_val_IBS_patient_weighted" in summary_df.columns:
        display_cols.append("outer_val_IBS_patient_weighted")
    display_cols.append("runtime_seconds")

    print(summary_df[display_cols].to_string(index=False))

    mean_outer_ibs = float(summary_df["outer_val_IBS"].mean())
    std_outer_ibs = float(summary_df["outer_val_IBS"].std(ddof=1)) if len(summary_df) >= 2 else None

    mean_pat_ibs = None
    std_pat_ibs = None
    if "outer_val_IBS_patient_weighted" in summary_df.columns:
        mean_pat_ibs = float(summary_df["outer_val_IBS_patient_weighted"].mean())
        std_pat_ibs = float(summary_df["outer_val_IBS_patient_weighted"].std(ddof=1)) if len(summary_df) >= 2 else None

    total_time = round(time.time() - t_start, 2) if t_start is not None else sum(r.get("runtime_seconds", 0) for r in outer_results)

    std_str = f"± {std_outer_ibs:.6f}" if std_outer_ibs is not None else "(Pilot 1 Fold: N/A)"
    print("-" * 85)
    print(f"🎯 Mean Outer-Fold AE-IBS (Landmark):     {mean_outer_ibs:.6f} {std_str}")
    if mean_pat_ibs is not None:
        pat_std_str = f"± {std_pat_ibs:.6f}" if std_pat_ibs is not None else "(Pilot 1 Fold: N/A)"
        print(f"🔬 Mean Outer-Fold AE-IBS (Patient-Wtd):  {mean_pat_ibs:.6f} {pat_std_str} (Sensitivity Estimand)")
    print(f"⏱️ Tổng thời gian chạy:                   {total_time} giây ({total_time/60:.2f} phút)")
    print("=" * 85)

    # 1. Lưu file JSON tổng kết
    final_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "xgboost_version": xgb.__version__,
        "estimand_primary": "Landmark-level AE-IBS across 1.0->5.0 years (Ambiguous-Exclusion under interval censoring)",
        "estimand_sensitivity": "Patient-weighted AE-IBS (equal-patient weighting at each evaluation time point)",
        "methodological_notes": (
            "AE-IBS evaluates Brier scores on resolved observations under interval censoring, "
            "which is mathematically distinct from right-censored IPCW-IBS (Graf et al., 1999). "
            "Outer IBS serves as a comparative benchmark against baseline DEV features."
        ),
        "mean_outer_val_IBS": round(mean_outer_ibs, 6),
        "std_outer_val_IBS": round(std_outer_ibs, 6) if std_outer_ibs is not None else None,
        "mean_outer_val_IBS_patient_weighted": round(mean_pat_ibs, 6) if mean_pat_ibs is not None else None,
        "std_outer_val_IBS_patient_weighted": round(std_pat_ibs, 6) if std_pat_ibs is not None else None,
        "total_runtime_seconds": total_time,
        "fold_details": outer_results
    }

    with open(OUT_DIR / "final_nested_selection_hpo_summary.json", "w", encoding="utf-8") as f:

        json.dump(final_summary, f, indent=2)



    # 2. Xuất file CSV kết quả chi tiết từng Outer Fold

    csv_out_path = OUT_DIR / "outer_folds_detailed_results.csv"

    summary_df.to_csv(csv_out_path, index=False, encoding="utf-8-sig")

    print(f"✅ Đã lưu bảng kết quả chi tiết từng fold tại: {csv_out_path}")



    # 3. Xuất bảng điểm so sánh Ablation C1-C5 qua các Outer Folds

    ablation_records = []

    for r in outer_results:

        row_dict = {"outer_fold": r["outer_fold"], "selected_config": r["selected_config"]}

        if "ablation_scores_inner" in r:

            row_dict.update(r["ablation_scores_inner"])

        ablation_records.append(row_dict)

    ablation_df = pd.DataFrame(ablation_records)

    ablation_csv_path = OUT_DIR / "ablation_c1_c5_all_folds.csv"

    ablation_df.to_csv(ablation_csv_path, index=False, encoding="utf-8-sig")

    print(f"✅ Đã lưu chi tiết điểm Ablation C1-C5 tại: {ablation_csv_path}")



    print(f"✅ Đã lưu file tổng kết hoàn chỉnh tại: {OUT_DIR / 'final_nested_selection_hpo_summary.json'}")





EXPECTED_PROTOCOL = "v2.1_AE-IBS_1SE_HPO30_16feats"


def train_and_save_final_model(
    outer_results,
    feature_selection_mode="baseline_aligned",
    save_dir=OUT_DIR,
    require_manifest: bool = True,
    strict: bool = True,
    time_grid=TIME_GRID
):
    """
    [GIẢI QUYẾT TRIỆT ĐỂ LỖI NGHIÊM TRỌNG 2 & VẤN ĐỀ 2, 3, 4: XÂY DỰNG FINAL MODEL TỪ NESTED CV]
    Xác định mô hình Final từ kết quả Nested CV trên DEV theo đúng quy trình khoa học:
      1. Xác nhận đầy đủ cả 5 Outer Folds (Assert len(outer_results) == 5).
      2. Consensus Configuration: Cấu hình được chọn nhiều nhất qua 5 Outer Folds (1-SE Rule).
      3. Consensus Features:
         - baseline_aligned: CONFIGURATIONS[consensus_cfg].
         - nested_inner_cv: Top-15 clinical core đồng thuận qua các folds + years_since_MCI,
           sau đó sinh tập đặc trưng hoàn chỉnh strictly theo cấu trúc của consensus_cfg qua build_configurations().
           Không bao giờ để lẫn lộn đặc trưng slope/prev vào C1.
      4. Consensus HPO Hyperparameters: Tham số của HPO Champion được chọn nhiều nhất qua các folds.
      5. Optimal Boosting Rounds: Trung vị (median) của optimal_rounds từ các outer folds.
      6. Huấn luyện Final Model trên 100% dữ liệu DEV (gộp outer_val từ 5 folds, bảo toàn toàn vẹn các lượt khám longitudinal).
      7. Lưu mô hình Booster (.json) cùng file Metadata (.json) với đầy đủ provenance và số vòng khóa.
    """
    from collections import Counter

    # [AUDIT FIX - A02]: Kiểm tra bắt buộc feature_selection_mode hợp lệ cho Final Model
    VALID_FS_MODES = ("baseline_aligned", "nested_inner_cv")
    if feature_selection_mode not in VALID_FS_MODES:
        raise ValueError(
            f"FATAL [A02]: feature_selection_mode='{feature_selection_mode}' không hợp lệ! "
            f"Chỉ chấp nhận một trong hai chế độ: {VALID_FS_MODES}."
        )

    # [VẤN ĐỀ 4 & Tightening 5]: Xác nhận chính xác 5 kết quả Outer Fold duy nhất (Folds 1..5) và hợp lệ
    if len(outer_results) != 5:
        raise ValueError(
            f"LỖI TOÀN VẸN: Yêu cầu chính xác 5 kết quả Outer Fold duy nhất (Folds 1..5)! "
            f"Số kết quả nhận được: {len(outer_results)}/5 folds."
        )

    # [P0 MỚI - Issue P3 & Issue 3 & Lỗi 4 & Issue 1]: Đối chiếu các folds với manifest kết quả độc lập (Fail-Closed)
    if not RESULTS_MANIFEST_PATH.exists():
        if require_manifest or strict:
            raise FileNotFoundError(
                f"LỖI TOÀN VẸN RESULTS MANIFEST: Không tìm thấy tệp manifest kết quả độc lập '{RESULTS_MANIFEST_PATH}'!\n"
                f"Chế độ kiểm toán nghiêm ngặt bắt buộc kết quả của cả 5 outer folds phải được khóa trong results manifest "
                f"trước khi tiến hành Final Refit trên 100% DEV.\n"
                f"Hãy hoàn tất các outer folds với record_outer_fold_manifest() trước khi xây dựng final model."
            )
        else:
            print(f"[CẢNH BÁO RESULTS MANIFEST]: Không tìm thấy '{RESULTS_MANIFEST_PATH}'. Bỏ qua kiểm tra manifest theo require_manifest=False.")
        res_manifest = None
    else:
        try:
            with open(RESULTS_MANIFEST_PATH, "r", encoding="utf-8") as f:
                res_manifest = json.load(f)
        except Exception as mf_err:
            raise ValueError(
                f"LỖI TOÀN VẸN RESULTS MANIFEST: Tệp kết quả '{RESULTS_MANIFEST_PATH}' tồn tại nhưng bị hỏng hoặc không thể đọc: {mf_err}"
            )

        if not isinstance(res_manifest, dict):
            raise ValueError(f"LỖI TOÀN VẸN RESULTS MANIFEST: Tệp '{RESULTS_MANIFEST_PATH}' không phải JSON object hợp lệ!")

    # [LỖI E FIX]: Kiểm tra tính đồng nhất của chế độ chọn đặc trưng qua các outer folds
    declared_modes = {r.get("feature_selection_mode") for r in outer_results if isinstance(r, dict) and r.get("feature_selection_mode") is not None}
    if len(declared_modes) > 1:
        raise ValueError(
            f"LỖI TOÀN VẸN GIAO THỨC: Phát hiện nhiều chế độ chọn đặc trưng không đồng nhất giữa các Outer Folds: {declared_modes}! "
            f"Tất cả các outer folds phải chạy trên cùng một chế độ chọn đặc trưng."
        )
    if len(declared_modes) == 1 and list(declared_modes)[0] != feature_selection_mode:
        raise ValueError(
            f"LỖI TOÀN VẸN GIAO THỨC: Chế độ chọn đặc trưng của các Outer Folds ('{list(declared_modes)[0]}') "
            f"không khớp với chế độ Final Refit yêu cầu ('{feature_selection_mode}')! "
            f"Tuyệt đối không kết hợp kết quả từ hai giao thức chọn đặc trưng khác nhau."
        )

    # 1. Kiểm tra cấu trúc cơ bản và chữ ký toán học của từng fold
    for r in outer_results:
        if not isinstance(r, dict):
            raise TypeError("LỖI TOÀN VẸN: Mỗi phần tử trong outer_results phải là dict!")
        required_keys = ["outer_fold", "selected_config", "optimal_rounds", "best_hpo_id", "best_hpo_params", "outer_val_IBS"]
        for k in required_keys:
            if k not in r:
                raise ValueError(f"LỖI TOÀN VẸN: Kết quả fold thiếu trường bắt buộc '{k}': {r}")
        if not (1 <= r["outer_fold"] <= 5):
            raise ValueError(f"LỖI TOÀN VẸN: outer_fold không hợp lệ: {r['outer_fold']}")
        if not (isinstance(r["optimal_rounds"], int) and r["optimal_rounds"] >= 1):
            raise ValueError(f"LỖI TOÀN VẸN: optimal_rounds ({r['optimal_rounds']}) phải là số nguyên >= 1!")
        if not (isinstance(r["best_hpo_id"], int) and 1 <= r["best_hpo_id"] <= len(HPO_CONFIGS)):
            raise ValueError(f"LỖI TOÀN VẸN: best_hpo_id ({r['best_hpo_id']}) không hợp lệ!")
        ibs_val = float(r["outer_val_IBS"])
        if not (np.isfinite(ibs_val) and 0.0 <= ibs_val <= 1.0):
            raise ValueError(f"LỖI TOÀN VẸN: outer_val_IBS ({ibs_val}) ngoài khoảng hợp lệ [0.0, 1.0]!")

        # [AUDIT FIX - Fail-Closed Provenance Gate in Nested CV]: Bắt buộc khai báo đầy đủ feature_selection_mode và protocol_version
        if strict or require_manifest:
            if "feature_selection_mode" not in r or r["feature_selection_mode"] is None:
                raise ValueError(
                    f"LỖI TOÀN VẸN GIAO THỨC: Chế độ strict yêu cầu Outer Fold {r['outer_fold']} "
                    f"phải có trường 'feature_selection_mode' xác định!"
                )
            if "protocol_version" not in r or r["protocol_version"] is None:
                raise ValueError(
                    f"LỖI TOÀN VẸN GIAO THỨC: Chế độ strict yêu cầu Outer Fold {r['outer_fold']} "
                    f"phải có trường 'protocol_version' xác định!"
                )

        r_fs_mode = r.get("feature_selection_mode")
        if r_fs_mode is not None and r_fs_mode != feature_selection_mode:
            raise ValueError(
                f"LỖI TOÀN VẸN GIAO THỨC: Chế độ chọn đặc trưng của Outer Fold {r['outer_fold']} ('{r_fs_mode}') "
                f"không khớp với chế độ Final Refit yêu cầu ('{feature_selection_mode}')! "
                f"Tuyệt đối không kết hợp kết quả từ hai giao thức chọn đặc trưng khác nhau."
            )
        r_proto = r.get("protocol_version")
        if r_proto is not None and r_proto != EXPECTED_PROTOCOL:
            raise ValueError(
                f"LỖI TOÀN VẸN GIAO THỨC: Protocol version của Outer Fold {r['outer_fold']} ('{r_proto}') "
                f"không khớp với EXPECTED_PROTOCOL ('{EXPECTED_PROTOCOL}')!"
            )

        # Chữ ký checkpoint: Ở chế độ strict, bắt buộc phải có checkpoint_signature
        if "checkpoint_signature" not in r:
            if strict or require_manifest:
                raise ValueError(
                    f"LỖI TOÀN VẸN: Chế độ strict yêu cầu chữ ký checkpoint 'checkpoint_signature' cho Outer Fold {r['outer_fold']}!"
                )
        else:
            expected_sig = compute_checkpoint_signature(r)
            if r["checkpoint_signature"] != expected_sig:
                raise ValueError(
                    f"LỖI TOÀN VẸN: Chữ ký checkpoint của Outer Fold {r['outer_fold']} không khớp! "
                    f"Phát hiện can thiệp số liệu kết quả trước khi refit final model."
                )

        # Siêu tham số HPO với không gian HPO_CONFIGS
        expected_hpo_cfg = HPO_CONFIGS[r["best_hpo_id"] - 1]
        r_hpo_params = r.get("best_hpo_params", {})
        if not isinstance(r_hpo_params, dict):
            raise ValueError(f"LỖI TOÀN VẸN HPO: 'best_hpo_params' của Outer Fold {r['outer_fold']} phải là dict!")
        for param_k, param_v in expected_hpo_cfg.items():
            if param_k == "config_id":
                continue
            if param_k not in r_hpo_params or r_hpo_params[param_k] != param_v:
                raise ValueError(
                    f"LỖI TOÀN VẸN HPO: Tham số 'best_hpo_params' của Outer Fold {r['outer_fold']} "
                    f"không khớp với không gian HPO Config ID {r['best_hpo_id']} (tham số '{param_k}' sai lệch)!"
                )

    # 2. Đối chiếu với Manifest kết quả độc lập (nếu có hoặc nếu ở chế độ strict)
    if res_manifest is not None:
        outer_ledger = res_manifest.get("outer_folds", {})
        for r in outer_results:
            f_str = str(r["outer_fold"])
            if f_str not in outer_ledger:
                raise ValueError(
                    f"LỖI TOÀN VẸN RESULTS MANIFEST: Outer Fold {f_str} chưa được đăng ký trong results manifest đã khóa ({RESULTS_MANIFEST_PATH})!"
                )
            saved_rec = outer_ledger[f_str]
            if abs(float(r["outer_val_IBS"]) - float(saved_rec.get("outer_val_IBS", -999))) > 1e-6:
                raise ValueError(
                    f"LỖI TOÀN VẸN: Điểm outer_val_IBS ({r['outer_val_IBS']}) của Fold {f_str} "
                    f"không khớp với manifest kết quả đã khóa ({saved_rec.get('outer_val_IBS')})!"
                )
            if r["best_hpo_id"] != saved_rec.get("best_hpo_id"):
                raise ValueError(
                    f"LỖI TOÀN VẸN: best_hpo_id ({r['best_hpo_id']}) của Fold {f_str} "
                    f"không khớp với manifest kết quả đã khóa ({saved_rec.get('best_hpo_id')})!"
                )
            if saved_rec.get("selected_config") and r["selected_config"] != saved_rec.get("selected_config"):
                raise ValueError(
                    f"LỖI TOÀN VẸN: selected_config ({r['selected_config']}) của Fold {f_str} "
                    f"không khớp với manifest kết quả đã khóa ({saved_rec.get('selected_config')})!"
                )
            if saved_rec.get("optimal_rounds") and r["optimal_rounds"] != saved_rec.get("optimal_rounds"):
                raise ValueError(
                    f"LỖI TOÀN VẸN: optimal_rounds ({r['optimal_rounds']}) của Fold {f_str} "
                    f"không khớp với manifest kết quả đã khóa ({saved_rec.get('optimal_rounds')})!"
                )
            if "feature_list" in r and saved_rec.get("feature_set_hash"):
                r_feat_hash = compute_feature_set_hash(r["feature_list"])
                if r_feat_hash != saved_rec.get("feature_set_hash"):
                    raise ValueError(
                        f"LỖI TOÀN VẸN: feature_set_hash ({r_feat_hash}) của Fold {f_str} "
                        f"không khớp với manifest kết quả đã khóa ({saved_rec.get('feature_set_hash')})!"
                    )
            if saved_rec.get("checkpoint_signature") and r.get("checkpoint_signature"):
                if r["checkpoint_signature"] != saved_rec["checkpoint_signature"]:
                    raise ValueError(
                        f"LỖI TOÀN VẸN: checkpoint_signature của Fold {f_str} "
                        f"không khớp với manifest kết quả đã khóa!"
                    )

            # [P1 FIX - Issue 1]: Ở chế độ strict, bắt buộc manifest phải có checkpoint_sha256
            if strict or require_manifest:
                if not saved_rec.get("checkpoint_sha256"):
                    raise ValueError(
                        f"LỖI TOÀN VẸN RESULTS MANIFEST: Manifest kết quả thiếu mã băm bắt buộc 'checkpoint_sha256' cho Outer Fold {f_str}!"
                    )

            # Đối chiếu với file checkpoint tương ứng trên đĩa
            cp_candidates = [
                Path(save_dir) / f"nested_outer_fold_{r['outer_fold']}_summary.json",
                OUT_DIR / f"nested_outer_fold_{r['outer_fold']}_summary.json"
            ]
            cp_path = next((p for p in cp_candidates if p.exists()), None)
            if cp_path is not None:
                with open(cp_path, "rb") as cpf:
                    actual_cp_sha = hashlib.sha256(cpf.read()).hexdigest()
                if saved_rec.get("checkpoint_sha256") and actual_cp_sha != saved_rec["checkpoint_sha256"]:
                    raise ValueError(
                        f"LỖI TOÀN VẸN: Mã SHA-256 của file checkpoint Outer Fold {f_str} ({actual_cp_sha}) "
                        f"không khớp với manifest kết quả đã khóa ({saved_rec['checkpoint_sha256']})!"
                    )
                try:
                    with open(cp_path, "r", encoding="utf-8") as cpf:
                        disk_cp = json.load(cpf)
                    if disk_cp.get("selected_config") != r["selected_config"]:
                        raise ValueError(f"LỖI TOÀN VẸN CHECKPOINT: selected_config trong file checkpoint không khớp với Outer Fold {f_str}!")
                    if disk_cp.get("optimal_rounds") != r["optimal_rounds"]:
                        raise ValueError(f"LỖI TOÀN VẸN CHECKPOINT: optimal_rounds trong file checkpoint không khớp với Outer Fold {f_str}!")
                    if disk_cp.get("best_hpo_id") != r["best_hpo_id"]:
                        raise ValueError(f"LỖI TOÀN VẸN CHECKPOINT: best_hpo_id trong file checkpoint không khớp với Outer Fold {f_str}!")
                    if "feature_list" in disk_cp and "feature_list" in r and disk_cp["feature_list"] != r["feature_list"]:
                        raise ValueError(f"LỖI TOÀN VẸN CHECKPOINT: feature_list trong file checkpoint không khớp với Outer Fold {f_str}!")
                except json.JSONDecodeError as jde:
                    raise ValueError(f"LỖI TOÀN VẸN CHECKPOINT: File checkpoint '{cp_path}' bị hỏng: {jde}")
            elif strict or require_manifest:
                raise FileNotFoundError(
                    f"LỖI TOÀN VẸN CHECKPOINT: Chế độ strict yêu cầu file checkpoint của Outer Fold {f_str} phải tồn tại trên đĩa!\n"
                    f"Đã tìm tại: {[str(p) for p in cp_candidates]}"
                )

    # 3. [P1 FIX - Issue 1]: Xác thực nguồn gốc toàn diện (Fail-Closed) cho cả 5 Outer Folds qua verify_checkpoint_provenance
    if strict or require_manifest:
        for r in outer_results:
            o_f = r["outer_fold"]
            cp_candidates = [
                Path(save_dir) / f"nested_outer_fold_{o_f}_summary.json",
                OUT_DIR / f"nested_outer_fold_{o_f}_summary.json"
            ]
            cp_path = next((p for p in cp_candidates if p.exists()), None)
            if cp_path is None or not cp_path.exists():
                raise FileNotFoundError(
                    f"LỖI TOÀN VẸN CHECKPOINT: Không tìm thấy file checkpoint Outer Fold {o_f} trên đĩa để xác thực provenance!"
                )

            model_candidates = [
                Path(save_dir) / f"nested_outer_fold_{o_f}_model.json",
                OUT_DIR / f"nested_outer_fold_{o_f}_model.json"
            ]
            model_path = next((p for p in model_candidates if p.exists()), None)
            if model_path is None or not model_path.exists():
                raise FileNotFoundError(
                    f"LỖI TOÀN VẸN MÔ HÌNH: Không tìm thấy file mô hình Booster Outer Fold {o_f} trên đĩa ({model_candidates[0]})!"
                )

            val_candidates = [
                DYNAMIC_DIR / f"outer_fold_{o_f}" / "outer_val.csv",
                DATA_V2_ROOT / f"outer_fold_{o_f}" / "outer_val.csv",
                BASE_DIR / f"outer_fold_{o_f}" / "outer_val.csv",
                Path(save_dir) / f"outer_fold_{o_f}" / "outer_val.csv"
            ]
            outer_val_path = next((p for p in val_candidates if p.exists()), val_candidates[0])

            ok_prov, prov_err = verify_checkpoint_provenance(
                o_fold=o_f,
                fold_res=r,
                checkpoint_path=cp_path,
                fold_model_path=model_path,
                outer_val_path=outer_val_path,
                time_grid=time_grid,
                strict=True
            )
            if not ok_prov:
                raise ValueError(
                    f"LỖI TOÀN VẸN PROVENANCE [Outer Fold {o_f}]: Không vượt qua kiểm toán nguồn gốc nghiêm ngặt: {prov_err}"
                )

    outer_fold_ids = [r["outer_fold"] for r in outer_results]
    if len(set(outer_fold_ids)) != 5 or set(outer_fold_ids) != {1, 2, 3, 4, 5}:
        raise ValueError(
            f"LỖI TOÀN VẸN: Danh sách Outer Folds không hợp lệ hoặc bị trùng lặp: {outer_fold_ids}! "
            f"Yêu cầu đủ chính xác 5 outer fold {1, 2, 3, 4, 5} không lặp."
        )

    cfg_list = [r["selected_config"] for r in outer_results]
    consensus_cfg = Counter(cfg_list).most_common(1)[0][0]

    # [VẤN ĐỀ 3]: Đảm bảo Consensus Features khớp hoàn toàn với Consensus Configuration
    if feature_selection_mode == "nested_inner_cv":
        fold_clinical_cores = [
            [f for f in r.get("clinical_core_features", r.get("feature_list", []))
             if f != "years_since_MCI" and f in CLINICAL_CANDIDATE_POOL]
            for r in outer_results
        ]
        clin_counts = Counter(f for flist in fold_clinical_cores for f in flist)
        top15_clinical = [feat for feat, _ in clin_counts.most_common(15)]
        if len(top15_clinical) < 15:
            raise ValueError(
                f"LỖI CẤU TRÚC ĐẶC TRƯNG: Không đủ 15 biến lâm sàng đồng thuận từ các outer folds! "
                f"Chỉ có {len(top15_clinical)} biến: {top15_clinical}"
            )
        consensus_clinical_core = list(top15_clinical)
        consensus_clinical_core.append("years_since_MCI")
        if len(consensus_clinical_core) != 16:
            raise ValueError(
                f"LỖI CẤU TRÚC ĐẶC TRƯNG: Final Consensus Clinical Core không đạt chuẩn 16 đặc trưng "
                f"({len(consensus_clinical_core)} != 16): {consensus_clinical_core}"
            )

        nested_configs = build_configurations(consensus_clinical_core)
        consensus_feats = nested_configs[consensus_cfg]
    else:
        consensus_feats = CONFIGURATIONS[consensus_cfg]

    hpo_ids = [r["best_hpo_id"] for r in outer_results]
    champion_id = Counter(hpo_ids).most_common(1)[0][0]
    consensus_params = next(r["best_hpo_params"] for r in outer_results if r["best_hpo_id"] == champion_id)

    rounds_list = [r["optimal_rounds"] for r in outer_results]
    consensus_rounds = max(1, int(np.rint(np.median(rounds_list))))

    print("\n" + "=" * 85)
    print("🏆 XÂY DỰNG FINAL MODEL TỪ KẾT QUẢ NESTED CV TRÊN DEV (100% AUDITED)")
    print("=" * 85)
    print(f"  • Feature Selection Mode:     {feature_selection_mode}")
    print(f"  • Consensus Configuration:    {consensus_cfg} (Tần suất: {dict(Counter(cfg_list))})")
    print(f"  • Consensus Features ({len(consensus_feats)}):   {consensus_feats}")
    print(f"  • Consensus HPO Champion ID:  ID {champion_id}")
    print(f"  • Consensus Boosting Rounds:  {consensus_rounds} (Median của: {rounds_list})")
    print(f"  • Refit Strategy:             Consensus Refit (Majority HPO champion + Median rounds across 5 folds)")
    print(f"                                [Lưu ý phương pháp luận: Đây là quy tắc tổng hợp đồng thuận, không phải một lần HPO độc lập mới trên DEV]")

    # [VẤN ĐỀ 2 & KIỂM TRA PHÂN HOẠCH DEV TOÀN DIỆN QUA CẢ 5 OUTER FOLDS]:
    # Bắt buộc kiểm tra tính đối xứng và toàn vẹn của cả 5 Outer Folds, không dựa đơn lẻ vào Fold 1.
    dev_dfs = []
    val_dfs_by_fold = {}
    tr_dfs_by_fold = {}
    val_pats_by_fold = {}
    tr_pats_by_fold = {}
    val_visit_keys_by_fold = {}
    tr_visit_keys_by_fold = {}
    dev_visit_keys_by_fold = {}
    dev_pats_by_fold = {}

    candidate_visit_cols = [
        "VISITDATE", "LANDMARK_DATE", "visit_date", "landmark_date",
        "NACCVNUM", "VISITNUM", "years_since_MCI"
    ]
    date_col = None

    # 0. [XÁC THỰC MẬT MÃ TOÀN BỘ 50 DYNAMIC FOLD CSVS VỚI MANIFEST ĐÃ KHÓA] (P0 Gate & Issue 3):
    verify_dynamic_folds_manifest(outer_folds=list(range(1, 6)))
    manifest_verified = True

    manifest_path = get_manifest_path()
    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            m_data = json.load(mf)
    except Exception as e:
        raise ValueError(f"LỖI MANIFEST DEV: Tệp manifest {manifest_path} không đúng định dạng JSON hợp lệ: {e}")

    if not isinstance(m_data, dict):
        raise ValueError(f"LỖI MANIFEST DEV: Tệp manifest {manifest_path} có cấu trúc không hợp lệ (không phải JSON object)!")

    canonical = {}
    for section in ["files", "canonical_holdout_files", "canonical_fold_files", "legacy_mirror_files", "support_files"]:
        if section in m_data and isinstance(m_data[section], dict):
            canonical.update(m_data[section])

    # Nạp và xác thực mật mã học 5 Outer Scalers từ patch_01_scalers.csv (P0: LOẠI BỎ TOÀN BỘ FALLBACK HARDCODED)
    scalers_candidates = [
        DATA_V2_ROOT / "patch_audit" / "patch_01_scalers.csv",
        BASE_DIR / "patch_audit" / "patch_01_scalers.csv",
        BASE_DIR / "data_v2-20261024T083809Z-1-001" / "data_v2" / "patch_audit" / "patch_01_scalers.csv",
    ]
    sc_path = next((p for p in scalers_candidates if p.exists()), None)
    if sc_path is None:
        raise FileNotFoundError(
            f"LỖI SCALER: Không tìm thấy tệp bảng scaler 'patch_01_scalers.csv'!\n"
            f"Đã tìm kiếm tại: {[str(p) for p in scalers_candidates]}\n"
            f"Quy trình nghiêm ngặt từ chối fallback hardcoded."
        )

    with open(sc_path, "rb") as f_sc:
        actual_sc_sha = hashlib.sha256(f_sc.read()).hexdigest()
    matched_sc_keys = [
        k for k in canonical.keys()
        if is_matching_manifest_key(k, exact_name=sc_path.name)
    ]
    if len(matched_sc_keys) != 1:
        raise ValueError(f"LỖI MANIFEST SCALER: Tệp '{sc_path.name}' không được đăng ký duy nhất trong manifest: {matched_sc_keys}")
    if actual_sc_sha != canonical[matched_sc_keys[0]]:
        raise ValueError(
            f"LỖI TOÀN VẸN SCALER: Mã SHA-256 của '{sc_path.name}' ({actual_sc_sha}) không khớp với manifest ({canonical[matched_sc_keys[0]]})!"
        )

    try:
        sc_df = pd.read_csv(sc_path)
    except Exception as e:
        raise ValueError(f"LỖI SCALER: Không thể đọc tệp bảng scaler {sc_path}: {e}")

    outer_scalers = {}
    for _, r in sc_df[sc_df["inner_fold"].isna()].iterrows():
        outer_scalers[int(r["outer_fold"])] = (float(r["mu"]), float(r["sigma"]))

    if len(outer_scalers) != 5 or set(outer_scalers.keys()) != {1, 2, 3, 4, 5}:
        raise ValueError(
            f"LỖI SCALER: Tệp {sc_path} không cung cấp đủ 5 outer scalers hợp lệ! Nhận được: {outer_scalers}"
        )

    # Xác thực mu và sigma của cả 5 outer folds là số thực hữu hạn và sigma > 0
    for o_f in range(1, 6):
        mu_f, sg_f = outer_scalers[o_f]
        if not (np.isfinite(mu_f) and np.isfinite(sg_f) and sg_f > 0.0):
            raise ValueError(
                f"LỖI SCALER: Thông số scaler của Outer Fold {o_f} không hợp lệ (mu={mu_f}, sigma={sg_f})! "
                f"Bắt buộc mu và sigma phải là số thực hữu hạn và sigma > 0."
            )

    # BẮT BUỘC tồn tại đầy đủ cả outer_val.csv và outer_train.csv ở cả 5 Outer Folds
    for o_f in range(1, 6):
        f_dir = DYNAMIC_DIR / f"outer_fold_{o_f}"
        val_csv = f_dir / "outer_val.csv"
        tr_csv = f_dir / "outer_train.csv"
        if not val_csv.exists():
            raise FileNotFoundError(f"LỖI TOÀN VẸN: Không tìm thấy tệp Outer Val của Fold {o_f} tại: {val_csv}")
        if not tr_csv.exists():
            raise FileNotFoundError(f"LỖI TOÀN VẸN: Không tìm thấy tệp Outer Train của Fold {o_f} tại: {tr_csv}")

        df_val = pd.read_csv(val_csv, dtype={"NACCID": str})
        df_tr = pd.read_csv(tr_csv, dtype={"NACCID": str})
        for _df_tmp, _tag_tmp in ((df_val, f"Outer Val Fold {o_f}"), (df_tr, f"Outer Train Fold {o_f}")):
            if "NACCID" not in _df_tmp.columns or _df_tmp["NACCID"].isna().any():
                raise ValueError(f"LỖI TOÀN VẸN [{_tag_tmp}]: Cột 'NACCID' bị thiếu hoặc chứa NaN!")
            _df_tmp["NACCID"] = _df_tmp["NACCID"].astype(str).str.strip()
            if _df_tmp["NACCID"].str.lower().isin({"", "nan", "none", "null", "<na>", "unknown", "n/a", "na"}).any():
                raise ValueError(f"LỖI TOÀN VẸN [{_tag_tmp}]: Cột 'NACCID' chứa chuỗi rỗng hoặc placeholder NaN!")

        # Unscale COG_ZSCORE về điểm thô ban đầu RAW_COG theo đúng scaler riêng của Outer Fold o_f
        mu_f, sg_f = outer_scalers[o_f]
        if "COG_ZSCORE" in df_val.columns:
            df_val["RAW_COG"] = df_val["COG_ZSCORE"] * sg_f + mu_f
        if "COG_ZSCORE" in df_tr.columns:
            df_tr["RAW_COG"] = df_tr["COG_ZSCORE"] * sg_f + mu_f

        dev_dfs.append(df_val)
        val_dfs_by_fold[o_f] = df_val
        tr_dfs_by_fold[o_f] = df_tr

        if date_col is None:
            date_col = next((c for c in candidate_visit_cols if c in df_val.columns), None)

        if date_col is not None:
            for _df_tmp in (df_val, df_tr):
                if date_col in _df_tmp.columns and pd.api.types.is_string_dtype(_df_tmp[date_col]):
                    _df_tmp[date_col] = _df_tmp[date_col].astype(str).str.strip()

        def _get_keys(df):
            if date_col is not None:
                return set(zip(df["NACCID"].astype(str).str.strip(), df[date_col].astype(str).str.strip()))
            return set(zip(df["NACCID"].astype(str).str.strip(), df.apply(lambda r: tuple(r.values), axis=1)))

        v_keys = _get_keys(df_val)
        t_keys = _get_keys(df_tr)
        v_pats = set(df_val["NACCID"])
        t_pats = set(df_tr["NACCID"])

        # Kiểm tra tính rời nhau nội bộ giữa Train và Val của từng Fold
        internal_overlap_v = v_keys.intersection(t_keys)
        if len(internal_overlap_v) > 0:
            raise ValueError(
                f"LỖI PHÂN HOẠCH NỘI BỘ (Fold {o_f}): Phát hiện rò rỉ {len(internal_overlap_v)} lượt khám giữa Train và Val!"
            )
        internal_overlap_p = v_pats.intersection(t_pats)
        if len(internal_overlap_p) > 0:
            raise ValueError(
                f"LỖI PHÂN HOẠCH NỘI BỘ (Fold {o_f}): Phát hiện rò rỉ {len(internal_overlap_p)} bệnh nhân giữa Train và Val!"
            )

        val_visit_keys_by_fold[o_f] = v_keys
        tr_visit_keys_by_fold[o_f] = t_keys
        val_pats_by_fold[o_f] = v_pats
        tr_pats_by_fold[o_f] = t_pats

        dev_visit_keys_by_fold[o_f] = v_keys.union(t_keys)
        dev_pats_by_fold[o_f] = v_pats.union(t_pats)

    raw_dev = pd.concat(dev_dfs, ignore_index=True)

    # 1. Xác thực 5 tập Outer Validation đôi một rời nhau (Pairwise Disjointness) ở cả cấp độ bệnh nhân và lượt khám
    for i in range(1, 6):
        for j in range(i + 1, 6):
            overlap_pats = val_pats_by_fold[i].intersection(val_pats_by_fold[j])
            if len(overlap_pats) > 0:
                raise ValueError(
                    f"LỖI PHÂN HOẠCH DEV: Phát hiện chồng lấn bệnh nhân giữa Outer Val Fold {i} và Fold {j}! "
                    f"Có {len(overlap_pats)} bệnh nhân chung (ví dụ: {list(overlap_pats)[:5]}). "
                    f"Các Outer Validation bắt buộc phải đôi một rời nhau để đảm bảo phân hoạch chuẩn DEV."
                )
            overlap_visits = val_visit_keys_by_fold[i].intersection(val_visit_keys_by_fold[j])
            if len(overlap_visits) > 0:
                raise ValueError(
                    f"LỖI PHÂN HOẠCH DEV: Phát hiện chồng lấn lượt khám giữa Outer Val Fold {i} và Fold {j}! "
                    f"Có {len(overlap_visits)} lượt khám chung."
                )

    # 2. [GIẢI QUYẾT TRIỆT ĐỂ VẤN ĐỀ THAM CHIẾU FOLD 1]: Đối chiếu chéo tập DEV (Train + Val) qua TẤT CẢ 5 Outer Folds
    ref_dev_visits = dev_visit_keys_by_fold[1]
    ref_dev_pats = dev_pats_by_fold[1]
    for o_f in range(2, 6):
        if dev_visit_keys_by_fold[o_f] != ref_dev_visits:
            diff_visits = dev_visit_keys_by_fold[o_f] ^ ref_dev_visits
            raise ValueError(
                f"LỖI TOÀN VẸN DEV ĐỐI XỨNG: Tập DEV gốc (Train + Val) của Fold {o_f} khác với Fold 1! "
                f"Lệch {len(diff_visits)} lượt khám (ví dụ: {list(diff_visits)[:5]}). "
                f"Tất cả 5 fold bắt buộc phải phân hoạch từ cùng một tập DEV gốc duy nhất!"
            )
        if dev_pats_by_fold[o_f] != ref_dev_pats:
            diff_pats = dev_pats_by_fold[o_f] ^ ref_dev_pats
            raise ValueError(
                f"LỖI TOÀN VẸN DEV ĐỐI XỨNG: Danh sách bệnh nhân DEV của Fold {o_f} khác với Fold 1! "
                f"Lệch {len(diff_pats)} bệnh nhân."
            )

    # 3. Xác thực tính đối ngẫu phân hoạch: outer_train của mỗi fold phải bằng hợp outer_val của 4 fold còn lại
    for o_f in range(1, 6):
        expected_tr_visits = set().union(*[val_visit_keys_by_fold[j] for j in range(1, 6) if j != o_f])
        if tr_visit_keys_by_fold[o_f] != expected_tr_visits:
            diff_tr = tr_visit_keys_by_fold[o_f] ^ expected_tr_visits
            raise ValueError(
                f"LỖI PHÂN HOẠCH ĐỐI NGẪU: outer_train của Fold {o_f} không khớp với hợp 4 outer_val còn lại! "
                f"Lệch {len(diff_tr)} lượt khám."
            )

    # 4. Xác thực hợp của cả 5 Outer Validation khớp 100% với tập DEV chuẩn chung
    union_val_visits = set().union(*val_visit_keys_by_fold.values())
    if union_val_visits != ref_dev_visits:
        missing_v = ref_dev_visits - union_val_visits
        extra_v = union_val_visits - ref_dev_visits
        raise ValueError(
            f"LỖI TOÀN VẸN LƯỢT KHÁM: Hợp 5 Outer Validation không bảo toàn đầy đủ các lượt khám của DEV chuẩn chung!\n"
            f"  • Số lượt khám DEV chuẩn:             {len(ref_dev_visits):,}\n"
            f"  • Số lượt khám gộp từ 5 Outer Val:    {len(union_val_visits):,}\n"
            f"  • Số lượt khám bị thiếu:              {len(missing_v):,} (Ví dụ: {list(missing_v)[:5]})\n"
            f"  • Số lượt khám bị thừa:               {len(extra_v):,} (Ví dụ: {list(extra_v)[:5]})\n"
            f"Dừng chương trình lập tức: Không thể huấn luyện mô hình Final khi thiếu/thừa lượt khám Dynamic Landmark!"
        )

    # 5. [ĐỐI CHIẾU NỘI DUNG TỪNG LƯỢT KHÁM QUA TOÀN BỘ 5 OUTER FOLDS VỚI PHÉP SO SÁNH NHẬN BIẾT NaN]
    # (KHẮC PHỤC TRIỆT ĐỂ VẤN ĐỀ 1 & 2: KIỂM TRA THIẾU CẶP FOLD VÀ KHÔNG PHÁT HIỆN THIẾU DỮ LIỆU CỘT SỐ):
    # Thay vì chỉ so sánh từng cặp liền kề (Val i vs Train i+1), ta gộp Train + Val của từng fold k thành tập DEV hoàn chỉnh (18,472 lượt khám).
    # Đối chiếu toàn bộ 5 bản sao của từng lượt khám qua tất cả 5 folds để đảm bảo không một sửa đổi nào ở bất kỳ fold nào bị bỏ sót.
    # Đồng thời áp dụng phép so sánh nhận biết NaN (nan-aware comparison) để phát hiện ngay lập tức bất kỳ sai khác NaN vs số thực.
    key_cols = ["NACCID", date_col] if date_col is not None else ["NACCID"]
    fold_scaled_cols = {"COG_ZSCORE", "COG_ZSCORE_prev", "COG_ZSCORE_from_baseline", "COG_ZSCORE_slope"}
    cols_to_compare = [c for c in df_val.columns if c not in key_cols and c not in fold_scaled_cols]

    fold_dev_dfs = {}
    for k in range(1, 6):
        fold_dev_dfs[k] = pd.concat([val_dfs_by_fold[k], tr_dfs_by_fold[k]], ignore_index=True)

    ref_dev_indexed = fold_dev_dfs[1].set_index(key_cols)[cols_to_compare].sort_index()

    for k in range(2, 6):
        cur_dev_indexed = fold_dev_dfs[k].set_index(key_cols)[cols_to_compare]
        if not cur_dev_indexed.index.equals(ref_dev_indexed.index):
            cur_dev_indexed = cur_dev_indexed.reindex(ref_dev_indexed.index)

        diff_cols = {}
        for col in cols_to_compare:
            s1 = ref_dev_indexed[col]
            s2 = cur_dev_indexed[col]
            nan_mismatch = (s1.isna() != s2.isna())
            if pd.api.types.is_numeric_dtype(s1):
                val_mismatch = (~s1.isna() & ~s2.isna()) & ((s1 - s2).abs() > 1e-4)
            else:
                val_mismatch = (~s1.isna() & ~s2.isna()) & (s1.astype(str) != s2.astype(str))
            diff = nan_mismatch | val_mismatch
            if diff.any():
                diff_cols[col] = diff

        if diff_cols:
            bad_col = list(diff_cols.keys())[0]
            bad_diff = diff_cols[bad_col]
            bad_key = bad_diff[bad_diff].index[0]
            v1_val = ref_dev_indexed.loc[bad_key, bad_col]
            vk_val = cur_dev_indexed.loc[bad_key, bad_col]
            v1_str = v1_val.iloc[0] if isinstance(v1_val, pd.Series) else v1_val
            vk_str = vk_val.iloc[0] if isinstance(vk_val, pd.Series) else vk_val
            raise ValueError(
                f"LỖI TOÀN VẸN NỘI DUNG LƯỢT KHÁM: Phát hiện sai khác dữ liệu tại cột '{bad_col}' "
                f"cho lượt khám {bad_key} giữa Fold 1 ({v1_str}) và Fold {k} ({vk_str})! "
                f"Đã đối chiếu toàn bộ 5 bản sao của mọi lượt khám giữa tất cả các folds."
            )

    # 6. [XÁC THỰC TOÀN VẸN VÀ KHỬ TRÙNG LƯỢT KHÁM LONGITUDINAL]:
    # (Toàn bộ 50 tệp dynamic fold đã được xác thực mật mã học SHA-256 ở Bước 0).
    # KHÔNG BAO GIỜ drop_duplicates chỉ bằng ['NACCID'] vì sẽ làm mất toàn bộ các lượt khám longitudinal của bệnh nhân!
    if date_col is not None:
        full_dev_df = raw_dev.drop_duplicates(subset=["NACCID", date_col]).reset_index(drop=True)
    else:
        full_dev_df = raw_dev.drop_duplicates().reset_index(drop=True)

    # Kiểm tra toàn vẹn số dòng: không để mất lượt khám longitudinal
    if raw_dev["NACCID"].nunique() < len(raw_dev):
        if len(full_dev_df) == full_dev_df["NACCID"].nunique():
            raise ValueError(
                f"LỖI TOÀN VẸN: Dữ liệu DEV có {len(raw_dev)} lượt khám từ {raw_dev['NACCID'].nunique()} bệnh nhân, "
                f"nhưng sau khử trùng chỉ còn {len(full_dev_df)} dòng (= số bệnh nhân)! "
                f"Toàn bộ các mốc Dynamic Landmark lặp lại đã bị mất không đúng với ngữ nghĩa Dynamic Landmark."
            )
    if len(full_dev_df) != len(ref_dev_visits):
        raise ValueError(
            f"LỖI TOÀN VẸN: Số dòng DEV sau xử lý ({len(full_dev_df)}) không khớp số lượt khám của tập chuẩn DEV ({len(ref_dev_visits)})!"
        )

    # 7. [CHUẨN HÓA THỐNG NHẤT COG_ZSCORE VÀ TÁI TÍNH TOÁN TRAJECTORIES TRÊN 100% DEV]
    # Nạp và xác thực mật mã học DEV Scaler từ final_dev_scaler.json (P0: LOẠI BỎ TOÀN BỘ FALLBACK HARDCODED)
    dev_scaler_candidates = [
        DATA_V2_ROOT / "patch_audit" / "final_dev_scaler.json",
        BASE_DIR / "patch_audit" / "final_dev_scaler.json",
        BASE_DIR / "data_v2-20261024T083809Z-1-001" / "data_v2" / "patch_audit" / "final_dev_scaler.json",
    ]
    dev_scaler_path = next((p for p in dev_scaler_candidates if p.exists()), None)
    if dev_scaler_path is None:
        raise FileNotFoundError(
            f"LỖI SCALER DEV: Không tìm thấy tệp 'final_dev_scaler.json'!\n"
            f"Đã tìm kiếm tại: {[str(p) for p in dev_scaler_candidates]}\n"
            f"Quy trình nghiêm ngặt từ chối fallback hardcoded."
        )

    with open(dev_scaler_path, "rb") as f_ds:
        actual_ds_sha = hashlib.sha256(f_ds.read()).hexdigest()
    matched_ds_keys = [
        k for k in canonical.keys()
        if is_matching_manifest_key(k, exact_name=dev_scaler_path.name)
    ]
    if len(matched_ds_keys) != 1:
        raise ValueError(f"LỖI MANIFEST DEV SCALER: Tệp '{dev_scaler_path.name}' không được đăng ký duy nhất trong manifest: {matched_ds_keys}")
    if actual_ds_sha != canonical[matched_ds_keys[0]]:
        raise ValueError(
            f"LỖI TOÀN VẸN DEV SCALER: Mã SHA-256 của '{dev_scaler_path.name}' ({actual_ds_sha}) không khớp với manifest ({canonical[matched_ds_keys[0]]})!"
        )

    try:
        with open(dev_scaler_path, "r", encoding="utf-8") as f:
            dev_scaler_info = json.load(f)
    except Exception as e:
        raise ValueError(f"LỖI SCALER DEV: Không thể đọc tệp {dev_scaler_path}: {e}")

    if not isinstance(dev_scaler_info, dict):
        raise ValueError(f"LỖI SCALER DEV: Tệp {dev_scaler_path} có cấu trúc không hợp lệ (không phải JSON object)!")

    # [AUDIT FIX - F01 & H02 (Fail-Closed DEV Scaler Gate)]: Bắt buộc manifest & file phải có dev_scaler với đầy đủ mu, sigma, n_obs hữu hạn
    if "dev_scaler" not in m_data or not isinstance(m_data["dev_scaler"], dict):
        raise ValueError(f"LỖI TOÀN VẸN DEV SCALER [F01]: Manifest {manifest_file.name} thiếu trường bắt buộc 'dev_scaler'!")
    mf_ds = m_data["dev_scaler"]
    for field in ["mu", "sigma"]:
        if field not in dev_scaler_info or field not in mf_ds:
            raise ValueError(
                f"LỖI TOÀN VẸN DEV SCALER [F01]: Thiếu trường bắt buộc '{field}' trong "
                f"{dev_scaler_path.name} hoặc trong manifest dev_scaler!"
            )
        val_file = float(dev_scaler_info[field])
        val_mf = float(mf_ds[field])
        if not (np.isfinite(val_file) and np.isfinite(val_mf)):
            raise ValueError(
                f"LỖI TOÀN VẸN DEV SCALER [F01]: Trường '{field}' không phải số thực hữu hạn (file={val_file}, manifest={val_mf})!"
            )
        if abs(val_file - val_mf) > 1e-6:
            raise ValueError(
                f"LỖI TOÀN VẸN DEV SCALER [F01]: Thông số '{field}' trong {dev_scaler_path.name} ({val_file}) "
                f"không khớp với manifest dev_scaler ({val_mf}) theo dung sai 1e-6!"
            )
    def _assert_strict_positive_int(raw_val, field_name, source_name):
        if isinstance(raw_val, bool):
            raise ValueError(f"LỖI TOÀN VẸN DEV SCALER: '{field_name}' trong {source_name} không được là kiểu bool!")
        try:
            num = float(raw_val)
        except (ValueError, TypeError) as e:
            raise ValueError(f"LỖI TOÀN VẸN DEV SCALER: '{field_name}' trong {source_name} ({raw_val}) không phải số hợp lệ!") from e
        if not (np.isfinite(num) and num.is_integer() and num > 0):
            raise ValueError(
                f"LỖI TOÀN VẸN DEV SCALER: '{field_name}' trong {source_name} ({raw_val}) "
                f"bắt buộc phải là số nguyên dương hữu hạn > 0 (không chấp nhận số thực có phần thập phân như 7.9 hay số âm)!"
            )
        return int(num)

    # [AUDIT FIX - Strict Integer Gate for n_obs]:
    if "n_obs" not in dev_scaler_info or "n_obs" not in mf_ds:
        raise ValueError(
            f"LỖI TOÀN VẸN DEV SCALER: Thiếu trường bắt buộc 'n_obs' trong {dev_scaler_path.name} hoặc manifest!"
        )
    val_file_n_obs = _assert_strict_positive_int(dev_scaler_info["n_obs"], "n_obs", dev_scaler_path.name)
    val_mf_n_obs   = _assert_strict_positive_int(mf_ds["n_obs"], "n_obs", "manifest dev_scaler")
    if val_file_n_obs != val_mf_n_obs:
        raise ValueError(
            f"LỖI TOÀN VẸN DEV SCALER: 'n_obs' trong {dev_scaler_path.name} ({val_file_n_obs}) "
            f"không khớp với manifest ({val_mf_n_obs})!"
        )

    # [AUDIT FIX - No Fallback & Strict Population Gate for n_total]:
    if "n_total" not in dev_scaler_info or "n_total" not in mf_ds:
        raise ValueError(
            f"LỖI TOÀN VẸN DEV SCALER: Thiếu trường bắt buộc 'n_total' trong {dev_scaler_path.name} hoặc manifest!"
        )
    val_file_n_total = _assert_strict_positive_int(dev_scaler_info["n_total"], "n_total", dev_scaler_path.name)
    val_mf_n_total   = _assert_strict_positive_int(mf_ds["n_total"], "n_total", "manifest dev_scaler")
    if val_file_n_total != val_mf_n_total:
        raise ValueError(
            f"LỖI TOÀN VẸN DEV SCALER: 'n_total' trong {dev_scaler_path.name} ({val_file_n_total}) "
            f"không khớp với manifest ({val_mf_n_total})!"
        )
    if val_file_n_obs > val_file_n_total:
        raise ValueError(
            f"LỖI TOÀN VẸN DEV SCALER: Số quan sát 'n_obs' ({val_file_n_obs}) không thể lớn hơn 'n_total' ({val_file_n_total})!"
        )

    # Đối chiếu n_total với số bệnh nhân thực tế trong tập DEV đã xác thực
    dev_cohort_n_pats = int(full_dev_df["NACCID"].nunique()) if "NACCID" in full_dev_df.columns else len(full_dev_df)
    if val_file_n_total != dev_cohort_n_pats:
        raise ValueError(
            f"LỖI TOÀN VẸN DEV SCALER: 'n_total' trong scaler ({val_file_n_total}) "
            f"không khớp với số bệnh nhân thực tế trong tập DEV ({dev_cohort_n_pats})!"
        )

    try:
        mu_dev = float(dev_scaler_info["mu"])
        sigma_dev = float(dev_scaler_info["sigma"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"LỖI SCALER DEV: Không thể đọc mu/sigma từ thông tin dev_scaler: {e}")

    # [KIỂM ĐỊNH TÍNH HỢP LỆ CỦA DEV SCALER]:
    if not (np.isfinite(mu_dev) and np.isfinite(sigma_dev) and sigma_dev > 0.0):
        raise ValueError(
            f"LỖI SCALER DEV: Thông số DEV Scaler không hợp lệ (mu={mu_dev}, sigma={sigma_dev})! "
            f"Bắt buộc mu và sigma phải là số thực hữu hạn và sigma > 0."
        )

    if "RAW_COG" in full_dev_df.columns:
        # Chuẩn hóa lại COG_ZSCORE trên toàn bộ DEV bằng single unified DEV scaler
        full_dev_df["COG_ZSCORE"] = (full_dev_df["RAW_COG"] - mu_dev) / sigma_dev

        # [XỬ LÝ THỜI GIAN AN TOÀN VÀ TÁI TÍNH TOÁN TRAJECTORIES] (VẤN ĐỀ 4):
        # 1. Phân biệt rõ ngày lịch thực sự và biến thời gian liên tục (hoặc chỉ số thứ tự lượt khám).
        # 2. Bảo toàn COG_ZSCORE_prev độc lập với tính toán khoảng cách ngày để không bị triệt tiêu do lỗi ngày.
        # 3. Chỉ tính dt_years khi có ngày hợp lệ, hoặc nếu chỉ có years_since_MCI thì tính chênh lệch trực tiếp theo năm.
        out = full_dev_df.copy()
        out["__orig_idx"] = np.arange(len(out))

        has_calendar = False
        calendar_candidates = ["VISITDATE", "LANDMARK_DATE", "visit_date", "landmark_date"]
        cal_col = next((c for c in calendar_candidates if c in out.columns), None)
        if cal_col is not None:
            parsed_dt = _parse_calendar_series_safe(out[cal_col])

            # [P1 KIỂM ĐỊNH BẮT BUỘC - Issue P2]: Kiểm tra các lượt khám không chuyển đổi được
            orig_notna = out[cal_col].notna() & (out[cal_col].astype(str).str.strip() != "")
            failed_parse = orig_notna & parsed_dt.isna()
            if failed_parse.any():
                n_bad = int(failed_parse.sum())
                bad_examples = out.loc[failed_parse, cal_col].head(3).tolist()
                print(f"\n[CẢNH BÁO TRAJECTORY DEV - Issue P2]: Có {n_bad} lượt khám trong '{cal_col}' không chuyển đổi được sang ngày lịch hợp lệ [1980, 2050]: {bad_examples}")

            if (
                parsed_dt.notna().mean() > 0.8
                and parsed_dt.dropna().dt.year.min() >= 1980
                and parsed_dt.dropna().dt.year.max() <= 2050
            ):
                out["__time_dt"] = parsed_dt
                has_calendar = True

        year_candidates = ["years_since_MCI", "time_years", "years_from_baseline"]
        year_col = next((c for c in year_candidates if c in out.columns), None)
        has_years = year_col is not None and pd.api.types.is_numeric_dtype(out[year_col])

        # Sắp xếp thứ tự thời gian bệnh nhân theo đúng ngữ nghĩa lâm sàng (tuyệt đối không dùng left_days/left_time - Tightening 2)
        if has_calendar:
            out = out.sort_values(["NACCID", "__time_dt", "__orig_idx"], kind="mergesort").reset_index(drop=True)
        elif has_years:
            out = out.sort_values(["NACCID", year_col, "__orig_idx"], kind="mergesort").reset_index(drop=True)
        elif "NACCVNUM" in out.columns and pd.api.types.is_numeric_dtype(out["NACCVNUM"]):
            out = out.sort_values(["NACCID", "NACCVNUM", "__orig_idx"], kind="mergesort").reset_index(drop=True)
        else:
            out = out.sort_values(["NACCID", "__orig_idx"], kind="mergesort").reset_index(drop=True)

        valid_z = out["COG_ZSCORE"].where(out["COG_ZSCORE"].notna())
        prev_z = valid_z.groupby(out["NACCID"], sort=False).ffill().groupby(out["NACCID"], sort=False).shift(1)

        # COG_ZSCORE_prev là điểm nhận thức ở lượt khám hợp lệ trước đó của bệnh nhân;
        # bảo toàn nguyên vẹn kể cả khi không có ngày lịch hoặc date_col=NACCVNUM
        out["COG_ZSCORE_prev"] = prev_z

        # Tính toán dt_years chính xác theo đơn vị năm dựa trên nguồn thời gian khả dụng
        if has_calendar:
            valid_date = out["__time_dt"].where(out["COG_ZSCORE"].notna())
            prev_date = valid_date.groupby(out["NACCID"], sort=False).ffill().groupby(out["NACCID"], sort=False).shift(1)
            dt_years = (out["__time_dt"] - prev_date).dt.total_seconds() / (365.25 * 86400.0)
            # Nếu có dòng bị khuyết dt_years do ngày không chuyển đổi được nhưng có years_since_MCI
            if has_years and dt_years.isna().any():
                valid_yrs = out[year_col].where(out["COG_ZSCORE"].notna())
                prev_yrs = valid_yrs.groupby(out["NACCID"], sort=False).ffill().groupby(out["NACCID"], sort=False).shift(1)
                fallback_dt_years = out[year_col] - prev_yrs
                dt_years = dt_years.combine_first(fallback_dt_years)
        elif has_years:
            valid_yrs = out[year_col].where(out["COG_ZSCORE"].notna())
            prev_yrs = valid_yrs.groupby(out["NACCID"], sort=False).ffill().groupby(out["NACCID"], sort=False).shift(1)
            dt_years = out[year_col] - prev_yrs
        else:
            dt_years = pd.Series(np.nan, index=out.index)

        valid_slope_mask = prev_z.notna() & out["COG_ZSCORE"].notna() & dt_years.notna() & (dt_years > 1e-4)
        out["COG_ZSCORE_slope"] = np.where(
            valid_slope_mask,
            (out["COG_ZSCORE"] - prev_z) / dt_years,
            np.nan,
        )

        if "num_previous_visits" in out.columns:
            base_rows = out[out["num_previous_visits"] == 0]
            z_base_map = dict(zip(base_rows["NACCID"], base_rows["COG_ZSCORE"]))
            out["COG_ZSCORE_from_baseline"] = out["COG_ZSCORE"] - out["NACCID"].map(z_base_map)

        out = out.sort_values("__orig_idx", kind="mergesort").reset_index(drop=True)
        drop_cols = [c for c in ["__orig_idx", "__time_dt", "RAW_COG"] if c in out.columns]
        full_dev_df = out.drop(columns=drop_cols)

    print(f"  • Dữ liệu DEV 100%:           {len(full_dev_df):,} lượt khám ({full_dev_df['NACCID'].nunique():,} bệnh nhân duy nhất)")
    print(f"  • Toàn vẹn lượt khám (DEV):   100% COMPLETE (Khớp tuyệt đối {len(full_dev_df):,} lượt khám qua cả 5 Outer Folds)")
    print(f"  • Đôi một rời nhau (5 Folds):  100% PAIRWISE DISJOINT (0 bệnh nhân / 0 lượt khám chồng lấn)")
    print(f"  • Nội dung đặc trưng (DEV):   100% IDENTICAL (Khớp tuyệt đối toàn bộ {len(cols_to_compare)} đặc trưng/nhãn qua các folds)")
    print(f"  • Chuẩn hóa COG_ZSCORE:      100% UNIFIED (DEV Scaler mu={mu_dev:.4f}, sigma={sigma_dev:.4f} đồng nhất giữa DEV và TEST)")
    if manifest_verified:
        print(f"  • Xác thực độc lập Manifest:  100% CRYPTOGRAPHICALLY VERIFIED (SHA-256 khớp 50/50 tệp dynamic fold với data_v2_manifest.json)")
    print("=" * 85)

    dm_dev = validate_and_prepare_dmatrix(full_dev_df, consensus_feats)
    final_bst = xgb.train(consensus_params, dm_dev, num_boost_round=consensus_rounds)

    # [P0 MỚI - Lỗi 3]: Tính toán mã băm mật mã học SHA-256 thực sự của tập dữ liệu huấn luyện 100% DEV
    # Đảm bảo phản ánh chính xác dữ liệu DEV đầu vào, độc lập hoàn toàn với Booster SHA-256
    dev_csv_bytes = full_dev_df.to_csv(index=False).encode("utf-8")
    dev_data_hash = hashlib.sha256(dev_csv_bytes).hexdigest()

    model_filename = (
        "final_model_dynamic_landmark_16feats.json"
        if feature_selection_mode == "baseline_aligned" and consensus_cfg == "C1_Clinical_Core"
        else f"final_model_{feature_selection_mode}_{consensus_cfg}.json"
    )
    model_path = Path(save_dir) / model_filename
    final_bst.save_model(str(model_path))

    # [P0 MỚI - Issue 5]: Ràng buộc mật mã học model Booster với metadata
    with open(model_path, "rb") as f_m:
        model_sha256 = hashlib.sha256(f_m.read()).hexdigest()

    meta_filename = Path(model_filename).stem + "_metadata.json"
    meta_path = Path(save_dir) / meta_filename
    meta = {
        "model_type": f"Final Dynamic Landmark Model ({consensus_cfg})",
        "model_sha256": model_sha256,
        "dev_data_hash": dev_data_hash,
        "protocol_version": EXPECTED_PROTOCOL,
        "feature_selection_mode": feature_selection_mode,
        "training_cohort": "DEV 100% (Union of 5 Outer Folds)",
        "n_rows_dev": len(full_dev_df),
        "n_patients_dev": int(full_dev_df["NACCID"].nunique()),
        "features": consensus_feats,
        "n_features": len(consensus_feats),
        "selected_config": consensus_cfg,
        "hpo_champion_id": champion_id,
        "hyperparameters": consensus_params,
        "locked_boosting_rounds": consensus_rounds,
        "refit_strategy": "consensus_refit_strategy",
        "manifest_verified": manifest_verified,
        "dev_scaler": {
            "mu": mu_dev,
            "sigma": sigma_dev,
            "n_obs": val_file_n_obs,
            "n_total": val_file_n_total,
            "ddof": int(dev_scaler_info.get("ddof", 0)),
            "provenance": "Fitted strictly on 100% DEV baseline observed cognitive scores; unified across DEV and TEST holdouts (zero TEST leakage)"
        },
        "consensus_provenance": {
            "source": "Nested CV across 5 outer folds",
            "refit_type": "Consensus Refit (Majority HPO champion + Median optimal rounds across 5 folds)",
            "outer_fold_configs": cfg_list,
            "outer_fold_optimal_rounds": rounds_list,
            "outer_fold_hpo_ids": hpo_ids,
            "methodology_note": (
                "Hyperparameters represent the majority HPO champion across 5 outer folds, "
                "and locked boosting rounds represent the median optimal rounds. "
                "This is a pre-specified consensus refit strategy, not an independent HPO search on 100% DEV."
            ),
        },
        "xgboost_version": xgb.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # [P0 MỚI - Issue 4 & Lỗi 3]: Khóa chứng chỉ độc lập cho Final Model và Metadata với dev_data_hash thực sự
    record_final_model_certificate(model_path, meta_path, consensus_cfg, consensus_rounds, dev_data_hash=dev_data_hash)

    print(f"✅ Đã huấn luyện và lưu Final Model tại: {model_path}")
    print(f"✅ Đã lưu Final Model Metadata tại: {meta_path}")
    print(f"✅ Đã cấp chứng chỉ Final Model Certificate tại: {MODEL_CERTIFICATE_PATH}")
    return model_path, meta


def evaluate_heldout_test(
    test_csv_path=None,
    model_path=None,
    save_dir=OUT_DIR,
    require_certificate: bool = True
):
    """
    [GIẢI QUYẾT VẤN ĐỀ 5 & LỖI 2, 4: ĐÁNH GIÁ TRÊN INDEPENDENT HELDOUT TEST SET]
    Chỉ nạp và đánh giá mô hình Final Booster đã được huấn luyện trên 100% DEV và khóa metadata.
    Tuyệt đối không tự huấn luyện mô hình mặc định với tham số giả lập.
    """
    if test_csv_path is None:
        test_candidates = [
            DYNAMIC_DIR / "holdouts" / "dynamic_test_cogzscore.csv",
            DATA_V2_ROOT / "nested_folds_dynamic-20261004T135328Z-1-001" / "nested_folds_dynamic" / "holdouts" / "dynamic_test_cogzscore.csv",
            DATA_V2_ROOT / "nested_folds_dynamic-20261004T135328Z-1-001" / "dynamic_test_cogzscore.csv",
            BASE_DIR / "dynamic_test_cogzscore.csv"
        ]
        test_csv_path = next((p for p in test_candidates if p.exists()), None)

    if test_csv_path is None or not Path(test_csv_path).exists():
        raise FileNotFoundError(
            f"FATAL: Không tìm thấy tệp Held-out TEST tại đường dẫn: '{test_csv_path}'. "
            f"Đã rà soát các đường dẫn mặc định nhưng không tìm thấy dữ liệu test. "
            f"Khi đánh giá TEST (run_test=True), bắt buộc phải có tập dữ liệu test hợp lệ để đánh giá độc lập."
        )

    # 1. [LỖI D FIX - Fail-Closed]: Thu thập danh sách bệnh nhân DEV để kiểm tra chống leakage
    # Bắt buộc đủ cả 5 outer_train.csv và 5 outer_val.csv, đối chiếu hash SHA-256 theo manifest
    # và xác thực tập bệnh nhân DEV không rỗng trước khi kết luận độc lập DEV–TEST.
    manifest_path = get_manifest_path()
    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            m_data = json.load(mf)
    except Exception as e:
        raise ValueError(f"LỖI MANIFEST DEV: Tệp manifest {manifest_path} không đúng định dạng JSON hợp lệ: {e}")

    canonical = {}
    for section in ["files", "canonical_holdout_files", "canonical_fold_files", "legacy_mirror_files", "support_files"]:
        if section in m_data and isinstance(m_data[section], dict):
            canonical.update(m_data[section])

    dev_pats = set()
    for o_f in range(1, 6):
        f_dir = DYNAMIC_DIR / f"outer_fold_{o_f}"
        tr_csv = f_dir / "outer_train.csv"
        val_csv = f_dir / "outer_val.csv"

        if not tr_csv.exists():
            raise FileNotFoundError(f"LỖI TOÀN VẸN DEV: Không tìm thấy tệp Outer Train của Fold {o_f} tại: {tr_csv}")
        if not val_csv.exists():
            raise FileNotFoundError(f"LỖI TOÀN VẸN DEV: Không tìm thấy tệp Outer Val của Fold {o_f} tại: {val_csv}")

        for kind, f_path in [("outer_train", tr_csv), ("outer_val", val_csv)]:
            rel_suffix = f"outer_fold_{o_f}/{kind}.csv"
            matched_keys = [
                k for k in canonical.keys()
                if is_matching_manifest_key(k, expected_parts=["nested_folds_dynamic", f"outer_fold_{o_f}", f"{kind}.csv"], exact_name=f"{kind}.csv")
            ]
            if len(matched_keys) != 1:
                raise ValueError(
                    f"LỖI MANIFEST DEV: Khóa không hợp lệ hoặc thiếu trong manifest cho {rel_suffix}: {matched_keys}"
                )
            expected_sha = canonical[matched_keys[0]]
            with open(f_path, "rb") as f_dev_f:
                actual_sha = hashlib.sha256(f_dev_f.read()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"LỖI TOÀN VẸN DEV: Mã SHA-256 của {rel_suffix} ({actual_sha}) không khớp với manifest đã khóa ({expected_sha})!"
                )

        dev_pats.update(pd.read_csv(tr_csv, usecols=["NACCID"], dtype={"NACCID": str})["NACCID"].astype(str).str.strip())
        dev_pats.update(pd.read_csv(val_csv, usecols=["NACCID"], dtype={"NACCID": str})["NACCID"].astype(str).str.strip())

    if len(dev_pats) == 0:
        raise ValueError("LỖI TOÀN VẸN DEV: Tập bệnh nhân DEV rỗng! Không thể thực hiện kiểm tra rò rỉ dữ liệu.")

    test_df = pd.read_csv(test_csv_path, dtype={"NACCID": str})
    if "NACCID" not in test_df.columns:
        raise ValueError(f"LỖI TỆP TEST: Tệp TEST '{test_csv_path}' thiếu cột định danh 'NACCID'!")
    test_df["NACCID"] = test_df["NACCID"].astype(str).str.strip()
    test_pats = set(test_df["NACCID"])
    if len(test_pats) == 0:
        raise ValueError("LỖI TOÀN VẸN TEST: Tập bệnh nhân TEST rỗng! Không thể thực hiện kiểm tra rò rỉ dữ liệu.")

    overlap = dev_pats.intersection(test_pats)
    if len(overlap) != 0:
        raise ValueError(f"FATAL: Phát hiện rò rỉ dữ liệu Test! Có {len(overlap)} bệnh nhân chung giữa DEV và TEST: {list(overlap)[:5]}")

    # [LỖI 2 & 4]: Xác minh sự tồn tại của mô hình đã huấn luyện
    if model_path is None:
        default_model = OUT_DIR / "final_model_dynamic_landmark_16feats.json"
        if default_model.exists():
            model_path = default_model
        else:
            raise FileNotFoundError(
                f"FATAL: Không tìm thấy Final Model tại '{default_model}'. "
                f"Hãy chạy pipeline với cờ --run-test để xây dựng mô hình tối ưu từ DEV trước khi đánh giá TEST."
            )

    model_p = Path(model_path)
    if not model_p.exists():
        raise FileNotFoundError(f"FATAL: File mô hình không tồn tại: {model_p}")

    # [VẤN ĐỀ 1 & LỖI 4]: Bắt buộc phải có file metadata đã khóa, tuyệt đối không tự fallback về C1
    meta_p = model_p.with_name(model_p.stem + "_metadata.json")
    if not meta_p.exists():
        raise FileNotFoundError(
            f"FATAL: Không tìm thấy tệp metadata '{meta_p}' tương ứng với model '{model_p}'. "
            f"Đánh giá Held-out TEST chính thức bắt buộc phải có metadata đã khóa (chứa locked_boosting_rounds, "
            f"danh sách features, AFT distribution/scale, và chứng thực provenance từ DEV). "
            f"Tuyệt đối không tự động fallback về C1 hay tham số mặc định."
        )

    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # [P0 MỚI - Issue 5]: Xác thực mật mã học mã hash SHA-256 của file mô hình với metadata đã khóa
    if "model_sha256" not in meta:
        raise ValueError(
            f"LỖI TOÀN VẸN MÔ HÌNH: Metadata '{meta_p.name}' thiếu trường mã băm mật mã học 'model_sha256'!\n"
            f"Đánh giá Held-out TEST chính thức yêu cầu mô hình phải được ràng buộc mật mã với metadata."
        )
    with open(model_p, "rb") as f_m:
        actual_model_sha = hashlib.sha256(f_m.read()).hexdigest()
    if actual_model_sha != meta["model_sha256"]:
        raise ValueError(
            f"LỖI TOÀN VẸN MÔ HÌNH: Mã SHA-256 của file mô hình ({actual_model_sha}) không khớp với mã lưu trong metadata ({meta['model_sha256']})!\n"
            f"Dừng chương trình: File mô hình '{model_p.name}' đã bị thay thế hoặc chỉnh sửa sau khi huấn luyện!"
        )

    # [P0 MỚI - Issue 4 & Lỗi 4]: Đối chiếu độc lập với chứng chỉ Final Model Certificate đã khóa
    cert_p = model_p.parent / "final_model_certificate.json"
    if not cert_p.exists() and MODEL_CERTIFICATE_PATH.exists():
        cert_p = MODEL_CERTIFICATE_PATH

    if not cert_p.exists():
        if require_certificate:
            raise FileNotFoundError(
                f"LỖI TOÀN VẸN CHỨNG CHỈ: Không tìm thấy tệp chứng chỉ độc lập '{cert_p}' (hoặc '{MODEL_CERTIFICATE_PATH}')!\n"
                f"Quy trình kiểm toán nghiêm ngặt bắt buộc mô hình phải có chứng chỉ Final Model Certificate đã được cấp từ quá trình huấn luyện DEV.\n"
                f"Từ chối đánh giá Held-out TEST để chống gian lận hoặc tráo đổi mô hình không rõ nguồn gốc."
            )
        else:
            print(f"[CẢNH BÁO CHỨNG CHỈ]: Không tìm thấy tệp chứng chỉ {cert_p}. Bỏ qua kiểm tra chứng chỉ theo require_certificate=False.")
    else:
        try:
            with open(cert_p, "r", encoding="utf-8") as cert_f:
                cert_data = json.load(cert_f)
            with open(meta_p, "rb") as metaf:
                actual_meta_sha = hashlib.sha256(metaf.read()).hexdigest()
            if actual_model_sha != cert_data.get("final_model_sha256"):
                raise ValueError(
                    f"LỖI TOÀN VẸN CHỨNG CHỈ: Mã SHA-256 của model ({actual_model_sha}) "
                    f"không khớp với chứng chỉ đã khóa ({cert_data.get('final_model_sha256')})!\n"
                    f"File mô hình '{model_p.name}' đã bị thay thế hoặc chỉnh sửa độc lập khỏi chứng chỉ."
                )
            if actual_meta_sha != cert_data.get("final_metadata_sha256"):
                raise ValueError(
                    f"LỖI TOÀN VẸN CHỨNG CHỈ: Mã SHA-256 của metadata ({actual_meta_sha}) "
                    f"không khớp với chứng chỉ đã khóa ({cert_data.get('final_metadata_sha256')})!\n"
                    f"File metadata '{meta_p.name}' đã bị thay thế hoặc chỉnh sửa độc lập khỏi chứng chỉ."
                )
            # [LỖI 3 & 4]: Đối chiếu thêm dev_data_hash giữa metadata và certificate
            if "dev_data_hash" in meta and cert_data.get("dev_data_hash"):
                if meta["dev_data_hash"] != cert_data["dev_data_hash"]:
                    raise ValueError(
                        f"LỖI TOÀN VẸN CHỨNG CHỈ: Mã dev_data_hash trong metadata ({meta['dev_data_hash']}) "
                        f"không khớp với chứng chỉ ({cert_data['dev_data_hash']})!"
                    )
        except Exception as cert_err:
            if "LỖI TOÀN VẸN" in str(cert_err):
                raise
            raise ValueError(f"LỖI TOÀN VẸN CHỨNG CHỈ: Không thể đọc hoặc xác thực tệp chứng chỉ {cert_p}: {cert_err}")

    # [XÁC THỰC METADATA BẮT BUỘC ĐẦY ĐỦ CÁC THAM SỐ VÀ PHÂN PHỐI AFT]
    if "DEV" not in meta.get("training_cohort", ""):
        raise ValueError(
            f"LỖI TOÀN VẸN: Mô hình không được chứng thực huấn luyện từ DEV! Metadata ghi: '{meta.get('training_cohort')}'"
        )

    print(f"\n[TEST EVALUATION] Nạp mô hình Final Booster từ: {model_p}")
    bst = xgb.Booster()
    bst.load_model(str(model_p))
    actual_rounds = bst.num_boosted_rounds()

    if "features" not in meta or not isinstance(meta["features"], list) or len(meta["features"]) == 0:
        raise ValueError("LỖI METADATA: Metadata thiếu danh sách đặc trưng 'features' hợp lệ!")
    features = meta["features"]

    # 1. Bắt buộc có locked_boosting_rounds là số nguyên dương hợp lệ
    if "locked_boosting_rounds" not in meta:
        raise ValueError("LỖI METADATA: Metadata thiếu trường bắt buộc 'locked_boosting_rounds'!")
    locked_rounds = meta["locked_boosting_rounds"]
    if not isinstance(locked_rounds, int) or isinstance(locked_rounds, bool) or locked_rounds <= 0:
        raise ValueError(
            f"LỖI METADATA: 'locked_boosting_rounds' phải là số nguyên dương hợp lệ, nhận được: {locked_rounds} ({type(locked_rounds).__name__})"
        )
    if locked_rounds != actual_rounds:
        raise ValueError(
            f"LỖI TOÀN VẸN: 'locked_boosting_rounds' trong metadata ({locked_rounds}) không khớp chính xác với số vòng thực tế của mô hình ({actual_rounds})!"
        )

    # 2. Bắt buộc có hyperparameters chứa đầy đủ các tham số AFT
    if "hyperparameters" not in meta or not isinstance(meta["hyperparameters"], dict):
        raise ValueError("LỖI METADATA: Metadata thiếu từ điển tham số 'hyperparameters'!")
    hyperparams = meta["hyperparameters"]

    if "aft_loss_distribution" not in hyperparams:
        raise ValueError("LỖI METADATA: Metadata thiếu tham số AFT bắt buộc 'hyperparameters.aft_loss_distribution'!")
    dist = hyperparams["aft_loss_distribution"]
    valid_dists = ["normal", "logistic", "extreme"]
    if dist not in valid_dists:
        raise ValueError(
            f"LỖI METADATA: 'aft_loss_distribution' ({dist}) không hợp lệ! Phải thuộc {valid_dists}."
        )

    if "aft_loss_distribution_scale" not in hyperparams:
        raise ValueError("LỖI METADATA: Metadata thiếu tham số AFT bắt buộc 'hyperparameters.aft_loss_distribution_scale'!")
    try:
        scale = float(hyperparams["aft_loss_distribution_scale"])
    except (TypeError, ValueError):
        raise ValueError(
            f"LỖI METADATA: 'aft_loss_distribution_scale' không thể chuyển đổi thành float: {hyperparams.get('aft_loss_distribution_scale')}"
        )
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"LỖI METADATA: 'aft_loss_distribution_scale' ({scale}) phải là số thực dương hữu hạn!"
        )

    # 3. Đối chiếu bắt buộc danh sách features với Booster (Fail-Closed nếu thiếu feature_names)
    if bst.feature_names is None:
        raise ValueError("LỖI TOÀN VẸN [G01]: Mô hình Final Booster không lưu trữ feature_names!")
    if list(bst.feature_names) != list(features):
        raise ValueError(
            f"LỖI TOÀN VẸN: Danh sách đặc trưng trong metadata không khớp với đặc trưng được lưu trong Booster!\n"
            f"Booster features: {bst.feature_names}\n"
            f"Metadata features: {features}"
        )

    # 4. Đối chiếu bắt buộc cấu hình AFT nội bộ của Booster với metadata (Fail-Closed)
    try:
        bst_cfg = json.loads(bst.save_config())
    except Exception as cfg_err:
        raise ValueError(f"LỖI TOÀN VẸN: Không thể đọc cấu hình JSON nội tại của Booster: {cfg_err}") from cfg_err
    bst_obj = bst_cfg.get("learner", {}).get("objective", {})
    if bst_obj.get("name") != "survival:aft":
        raise ValueError(f"LỖI TOÀN VẸN: Objective trong Booster ('{bst_obj.get('name')}') != 'survival:aft'!")
    bst_aft = bst_obj.get("aft_loss_param", {})
    if "aft_loss_distribution" not in bst_aft or not bst_aft["aft_loss_distribution"]:
        raise ValueError("LỖI TOÀN VẸN: Cấu hình Booster thiếu 'aft_loss_distribution'!")
    bst_dist = bst_aft["aft_loss_distribution"]
    if str(bst_dist).strip().lower() != str(dist).strip().lower():
        raise ValueError(
            f"LỖI TOÀN VẸN: Phân phối AFT trong metadata ('{dist}') không khớp với cấu hình lưu trong Booster ('{bst_dist}')!"
        )
    if "aft_loss_distribution_scale" not in bst_aft or bst_aft["aft_loss_distribution_scale"] is None:
        raise ValueError("LỖI TOÀN VẸN: Cấu hình Booster thiếu 'aft_loss_distribution_scale'!")
    bst_scale = float(bst_aft["aft_loss_distribution_scale"])
    if not np.isfinite(bst_scale) or not np.isclose(bst_scale, scale, atol=1e-4):
        raise ValueError(
            f"LỖI TOÀN VẸN: Scale AFT trong metadata ({scale}) không khớp với cấu hình lưu trong Booster ({bst_scale})!"
        )

    # 5. [KIỂM ĐỊNH TÍCH HỢP DEV SCALER VÀ XÁC THỰC TẬP TEST ĐỘC LẬP]:
    # Tự xác nhận tập TEST sử dụng đúng DEV Scaler ghi trong metadata và đối chiếu manifest
    if "dev_scaler" not in meta or not isinstance(meta["dev_scaler"], dict):
        raise ValueError("LỖI METADATA: Metadata thiếu trường bắt buộc 'dev_scaler' để kiểm định chuẩn hóa dữ liệu TEST!")
    meta_dev_scaler = meta["dev_scaler"]
    if "mu" not in meta_dev_scaler or "sigma" not in meta_dev_scaler:
        raise ValueError("LỖI METADATA: 'dev_scaler' trong metadata thiếu trường 'mu' hoặc 'sigma'!")
    try:
        mu_meta = float(meta_dev_scaler["mu"])
        sigma_meta = float(meta_dev_scaler["sigma"])
    except (TypeError, ValueError) as err:
        raise ValueError(f"LỖI METADATA: 'dev_scaler' có thông số không thể chuyển sang float: {err}")
    if not (np.isfinite(mu_meta) and np.isfinite(sigma_meta) and sigma_meta > 0.0):
        raise ValueError(
            f"LỖI METADATA: Thông số 'dev_scaler' trong metadata không hợp lệ (mu={mu_meta}, sigma={sigma_meta})! "
            f"Bắt buộc mu và sigma phải là số thực hữu hạn và sigma > 0."
        )

    # 5. [KIỂM ĐỊNH TÍCH HỢP BẮT BUỘC VỀ MANIFEST VÀ NGUỒN GỐC CHUẨN HÓA DEV SCALER TRÊN TEST]:
    # Với đánh giá Held-out TEST chính thức, bắt buộc:
    #   a) Tệp manifest 'data_v2_manifest.json' tồn tại độc lập và hợp lệ.
    #   b) Tệp TEST trên đĩa phải được đăng ký và mã SHA-256 khớp tuyệt đối 100% với manifest đã khóa.
    #   c) dev_scaler trong metadata khớp chính xác với dev_scaler trong manifest độc lập.
    #   d) Kiểm tra công thức chuẩn hóa Z = (COMMON - mu) / sigma từ bảng tra cứu tiền xử lý (holdout_cog_lookup_v2.csv).
    #   e) Chỉ đặt dev_scaler_verified = True khi có đầy đủ bằng chứng kiểm chứng thực sự.
    manifest_candidates = [
        BASE_DIR / "data_v2_manifest.json",
        DATA_V2_ROOT / "data_v2_manifest.json",
        BASE_DIR / "data_v2-20261024T083809Z-1-001" / "data_v2" / "data_v2_manifest.json"
    ]
    manifest_path = next((p for p in manifest_candidates if p.exists()), None)
    if manifest_path is None:
        raise FileNotFoundError(
            f"LỖI MANIFEST TEST: Không tìm thấy tệp manifest 'data_v2_manifest.json' độc lập để xác thực Held-out TEST!\n"
            f"Đã tìm kiếm tại: {[str(p) for p in manifest_candidates]}"
        )

    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            m_data = json.load(mf)
    except Exception as e:
        raise ValueError(f"LỖI MANIFEST TEST: Tệp manifest {manifest_path} không đúng định dạng JSON hợp lệ: {e}")

    canonical = {}
    for section in ["files", "canonical_holdout_files", "canonical_fold_files", "legacy_mirror_files", "support_files"]:
        if section in m_data and isinstance(m_data[section], dict):
            canonical.update(m_data[section])

    test_p = Path(test_csv_path)
    if not test_p.exists():
        raise FileNotFoundError(f"LỖI TỆP TEST: Không tìm thấy tệp Held-out TEST tại: {test_p}")

    with open(test_p, "rb") as f_test:
        actual_test_sha = hashlib.sha256(f_test.read()).hexdigest()
    matched_test_keys = [
        k for k in canonical.keys()
        if is_matching_manifest_key(k, rel_suffix="holdouts/dynamic_test_cogzscore.csv", exact_name=test_p.name)
    ]
    if len(matched_test_keys) == 0:
        matched_test_keys = [
            k for k in canonical.keys()
            if is_matching_manifest_key(k, exact_name=test_p.name, required_sub="nested_folds_dynamic")
        ]
    if len(matched_test_keys) != 1:
        if len(matched_test_keys) == 0:
            raise ValueError(
                f"LỖI TOÀN VẸN TEST: Tệp TEST '{test_p.name}' không được đăng ký trong danh mục canonical của manifest đã khóa!\n"
                f"Đường dẫn kiểm tra: {test_p}\n"
                f"Đánh giá TEST chính thức bắt buộc phải sử dụng tệp TEST canonical đã được phê duyệt trong manifest."
            )
        else:
            raise ValueError(
                f"LỖI TOÀN VẸN TEST: Khóa tệp TEST không duy nhất trong manifest! Tìm thấy {len(matched_test_keys)} mục khớp: {matched_test_keys}"
            )

    expected_test_sha = canonical[matched_test_keys[0]]
    if actual_test_sha != expected_test_sha:
        raise ValueError(
            f"LỖI TOÀN VẸN TEST: Mã hash SHA-256 của tệp TEST không khớp với manifest đã khóa!\n"
            f"  • Tệp TEST:      {test_p}\n"
            f"  • SHA thực tế:   {actual_test_sha}\n"
            f"  • SHA kỳ vọng:   {expected_test_sha}\n"
            f"Dừng chương trình: Dữ liệu Held-out TEST đã bị chỉnh sửa hoặc không phải bản gốc đã khóa!"
        )
    test_manifest_verified = True

    # Xác thực tính nhất quán giữa DEV Scaler trong metadata và manifest (Dung sai tuyệt đối <= 1e-5 - Tightening 4)
    # [AUDIT FIX - F01 (Fail-Closed TEST Scaler Gate)]: Bắt buộc manifest phải có dev_scaler với đầy đủ mu, sigma hữu hạn
    if "dev_scaler" not in m_data or not isinstance(m_data["dev_scaler"], dict):
        raise ValueError("LỖI MANIFEST TEST: Manifest thiếu thông tin 'dev_scaler' độc lập!")
    mf_sc = m_data["dev_scaler"]
    for field in ["mu", "sigma"]:
        if field not in mf_sc:
            raise ValueError(f"LỖI MANIFEST TEST [F01]: Manifest dev_scaler thiếu trường bắt buộc '{field}'!")
    mf_mu = float(mf_sc["mu"])
    mf_sigma = float(mf_sc["sigma"])
    if not (np.isfinite(mf_mu) and np.isfinite(mf_sigma)):
        raise ValueError("LỖI MANIFEST TEST [F01]: Manifest dev_scaler mu hoặc sigma không hữu hạn!")
    if not (abs(mu_meta - mf_mu) <= 1e-5 and abs(sigma_meta - mf_sigma) <= 1e-5):
        raise ValueError(
            f"LỖI TOÀN VẸN SCALER: dev_scaler trong metadata (mu={mu_meta}, sigma={sigma_meta}) "
            f"không khớp với dev_scaler trong manifest (mu={mf_mu}, sigma={mf_sigma}) theo dung sai tuyệt đối 1e-5!"
        )
    scaler_manifest_bound = True

    # Xác thực nguồn gốc công thức chuẩn hóa từ dữ liệu tiền xử lý (Preprocessing Provenance Formula Check)
    lookup_candidates = [
        DATA_V2_ROOT / "patch_audit" / "holdout_cog_lookup_v2.csv",
        BASE_DIR / "patch_audit" / "holdout_cog_lookup_v2.csv",
        BASE_DIR / "data_v2-20261024T083809Z-1-001" / "data_v2" / "patch_audit" / "holdout_cog_lookup_v2.csv",
        DATA_V2_ROOT / "patch_audit" / "holdout_cog_lookup.csv",
        BASE_DIR / "patch_audit" / "holdout_cog_lookup.csv",
    ]
    lookup_path = next((p for p in lookup_candidates if p.exists()), None)
    if lookup_path is None:
        raise FileNotFoundError(
            f"LỖI TRA CỨU TIỀN XỬ LÝ TEST: Không tìm thấy tệp bảng tra cứu nhận thức tiền xử lý 'holdout_cog_lookup_v2.csv'!\n"
            f"Đã tìm kiếm tại: {[str(p) for p in lookup_candidates]}\n"
            f"Giao thức đánh giá Held-out TEST chính thức bắt buộc phải có tệp tra cứu tiền xử lý độc lập để chứng thực công thức chuẩn hóa."
        )

    try:
        lookup_df = pd.read_csv(lookup_path, dtype={"NACCID": str})
        if "NACCID" in lookup_df.columns:
            lookup_df["NACCID"] = lookup_df["NACCID"].astype(str).str.strip()
    except Exception as e:
        raise ValueError(f"LỖI TRA CỨU TIỀN XỬ LÝ TEST: Không thể đọc tệp bảng tra cứu {lookup_path}: {e}")

    if lookup_df.empty:
        raise ValueError(f"LỖI TRA CỨU TIỀN XỬ LÝ TEST: Tệp bảng tra cứu {lookup_path} hoàn toàn rỗng!")

    # 1. Xác thực mật mã học SHA-256 của chính tệp bảng tra cứu lookup (Bắt buộc phải được đăng ký trong manifest)
    with open(lookup_path, "rb") as f_lk:
        actual_lookup_sha = hashlib.sha256(f_lk.read()).hexdigest()
    matched_lookup_keys = [
        k for k in canonical.keys()
        if is_matching_manifest_key(k, exact_name=lookup_path.name)
    ]
    if len(matched_lookup_keys) != 1:
        if len(matched_lookup_keys) == 0:
            raise ValueError(
                f"LỖI TOÀN VẸN TRA CỨU: Tệp bảng tra cứu '{lookup_path.name}' không được đăng ký trong manifest đã khóa!\n"
                f"Đường dẫn kiểm tra: {lookup_path}\n"
                f"Đánh giá Held-out TEST chính thức bắt buộc tệp bảng tra cứu phải có chứng thực mật mã học trong manifest độc lập."
            )
        else:
            raise ValueError(
                f"LỖI TOÀN VẸN TRA CỨU: Tìm thấy nhiều mục ({len(matched_lookup_keys)}) khớp với tệp bảng tra cứu '{lookup_path.name}' trong manifest: {matched_lookup_keys}. "
                f"Yêu cầu khớp duy nhất đúng 1 mục."
            )

    expected_lookup_sha = canonical[matched_lookup_keys[0]]
    if actual_lookup_sha != expected_lookup_sha:
        raise ValueError(
            f"LỖI TOÀN VẸN TRA CỨU: Tệp bảng tra cứu '{lookup_path.name}' có SHA-256 ({actual_lookup_sha}) "
            f"không khớp với manifest ({expected_lookup_sha})!\n"
            f"Dừng chương trình: Nguồn dữ liệu tra cứu tiền xử lý đã bị chỉnh sửa hoặc sai lệch mật mã học."
        )
    lookup_manifest_verified = True

    # 2. Xác định cơ chế khóa định danh lượt khám thực sự có mặt đồng thời ở cả TEST và lookup
    candidate_visit_cols = [
        "VISITDATE", "LANDMARK_DATE", "visit_date", "landmark_date",
        "NACCVNUM", "VISITNUM", "years_since_MCI"
    ]
    common_visit_cols = [c for c in candidate_visit_cols if c in test_df.columns and c in lookup_df.columns]
    v_col = common_visit_cols[0] if common_visit_cols else None

    if v_col is None:
        if test_df["NACCID"].duplicated().any():
            raise ValueError(
                f"LỖI TOÀN VẸN KHÓA: Dữ liệu TEST chứa nhiều lượt khám trên cùng một bệnh nhân (Longitudinal), "
                f"nhưng không tìm thấy cột định danh lượt khám chung nào giữa TEST và lookup!\n"
                f"Các cột ứng viên đã kiểm tra: {candidate_visit_cols}\n"
                f"Cột trong TEST: {list(test_df.columns)}\n"
                f"Cột trong Lookup: {list(lookup_df.columns)}"
            )
        key_cols = ["NACCID"]
    else:
        key_cols = ["NACCID", v_col]

    required_lookup_cols = ["NACCID", "COMMON"] + ([v_col] if v_col else [])
    missing_lookup_cols = [c for c in required_lookup_cols if c not in lookup_df.columns]
    if missing_lookup_cols:
        raise ValueError(
            f"LỖI TRA CỨU TIỀN XỬ LÝ TEST: Bảng tra cứu {lookup_path} thiếu các cột bắt buộc: {missing_lookup_cols}!"
        )

    # 3. Kiểm tra khóa định danh bắt buộc không được chứa giá trị NaN (ở cả TEST và lookup)
    test_key_nan = test_df[key_cols].isna().any(axis=1)
    if test_key_nan.any():
        n_nan = int(test_key_nan.sum())
        sample_nan = test_df[test_key_nan][key_cols].head(3).to_dict(orient="records")
        raise ValueError(
            f"LỖI TOÀN VẸN KHÓA TEST: Có {n_nan}/{len(test_df)} lượt khám trong TEST chứa giá trị NaN ở khóa định danh {key_cols}!\n"
            f"Mẫu khóa bị NaN: {sample_nan}\n"
            f"Khóa định danh lượt khám bắt buộc phải đầy đủ và không được phép chứa giá trị thiếu."
        )

    lookup_key_nan = lookup_df[key_cols].isna().any(axis=1)
    if lookup_key_nan.any():
        n_nan = int(lookup_key_nan.sum())
        sample_nan = lookup_df[lookup_key_nan][key_cols].head(3).to_dict(orient="records")
        raise ValueError(
            f"LỖI TOÀN VẸN KHÓA LOOKUP: Có {n_nan}/{len(lookup_df)} bản ghi trong bảng tra cứu chứa giá trị NaN ở khóa định danh {key_cols}!\n"
            f"Mẫu khóa bị NaN: {sample_nan}"
        )

    # 4. Kiểm tra tính duy nhất của khóa định danh: Không cho phép trùng khóa hoặc lặp lượt khám trong TEST và lookup
    dup_test = test_df.duplicated(subset=key_cols)
    if dup_test.any():
        n_dup = int(dup_test.sum())
        dup_sample = test_df[dup_test][key_cols].head(3).to_dict(orient="records")
        raise ValueError(
            f"LỖI TOÀN VẸN KHÓA TEST: Phát hiện {n_dup} lượt khám bị trùng lặp khóa định danh {key_cols} trong tệp TEST!\n"
            f"Mẫu khóa bị trùng: {dup_sample}\n"
            f"Mỗi lượt khám trong TEST bắt buộc phải là duy nhất để bảo đảm độ chính xác của trọng số AE-IBS."
        )

    dup_lookup = lookup_df.duplicated(subset=key_cols)
    if dup_lookup.any():
        num_dups = int(dup_lookup.sum())
        dup_sample = lookup_df[dup_lookup][key_cols].head(3).to_dict(orient="records")
        raise ValueError(
            f"LỖI TOÀN VẸN KHÓA LOOKUP: Bảng tra cứu {lookup_path.name} bị trùng lặp {num_dups} khóa định danh {key_cols}!\n"
            f"Mẫu khóa bị trùng: {dup_sample}"
        )

    provenance_formula_verified = False
    if "COG_ZSCORE" in test_df.columns:
        test_obs = test_df[test_df["COG_ZSCORE"].notna()]
        n_obs = len(test_obs)
        if n_obs > 0:
            merged = pd.merge(
                test_obs[["NACCID"] + ([v_col] if v_col else []) + ["COG_ZSCORE"]],
                lookup_df[["NACCID"] + ([v_col] if v_col else []) + ["COMMON"]],
                on=key_cols,
                how="left",
                validate="one_to_one"
            )
            unmatched = merged["COMMON"].isna()
            if unmatched.any():
                n_unmatched = int(unmatched.sum())
                sample_missing = merged[unmatched][key_cols].head(3).to_dict(orient="records")
                raise ValueError(
                    f"LỖI ĐỘ BAO PHỦ TRA CỨU TEST: Có {n_unmatched}/{n_obs} lượt khám TEST có COG_ZSCORE quan sát được "
                    f"nhưng không tìm thấy hoặc bị thiếu điểm COMMON trong lookup {lookup_path.name}!\n"
                    f"Mẫu lượt khám thiếu: {sample_missing}\n"
                    f"Yêu cầu mọi lượt khám TEST có COG_ZSCORE quan sát được đều phải ghép đúng một bản ghi lookup hợp lệ."
                )

            expected_z = (merged["COMMON"] - mu_meta) / sigma_meta
            diff_formula = (merged["COG_ZSCORE"] - expected_z).abs()
            max_formula_diff = float(diff_formula.max())
            if max_formula_diff > 1e-4:
                bad_row = merged.loc[diff_formula.idxmax()]
                raise ValueError(
                    f"LỖI NGUỒN GỐC CHUẨN HÓA TEST: COG_ZSCORE trong tệp TEST không tuân thủ công thức chuẩn hóa Z = (COMMON - mu) / sigma!\n"
                    f"  • Lượt khám:         {dict(bad_row[key_cols])}\n"
                    f"  • Điểm COMMON gốc:   {bad_row['COMMON']}\n"
                    f"  • COG_ZSCORE thực tế:{bad_row['COG_ZSCORE']}\n"
                    f"  • COG_ZSCORE kỳ vọng:{expected_z.loc[diff_formula.idxmax()]}\n"
                    f"  • Độ lệch tối đa:    {max_formula_diff:.6e} > 1e-4\n"
                    f"Dừng chương trình trước khi tính AE-IBS: Dữ liệu TEST không được chuẩn hóa đúng từ DEV scaler."
                )
            provenance_formula_verified = True
        else:
            provenance_formula_verified = True
    else:
        provenance_formula_verified = True

    # Kiểm định phân phối điểm nhận thức unscaled của TEST thuộc miền giá trị lâm sàng chuẩn [0, 30]
    clinical_range_verified = False
    if "COG_ZSCORE" in test_df.columns:
        valid_test_z = test_df["COG_ZSCORE"].dropna()
        if len(valid_test_z) > 0:
            raw_cog_test = valid_test_z * sigma_meta + mu_meta
            min_score = float(raw_cog_test.min())
            max_score = float(raw_cog_test.max())
            if min_score < -0.5 or max_score > 30.5:
                raise ValueError(
                    f"LỖI TOÀN VẸN TEST: Điểm nhận thức sau unscale với dev_scaler nằm ngoài dải lâm sàng [0, 30]! "
                    f"min={min_score:.2f}, max={max_score:.2f}. "
                    f"Tập TEST có thể chưa được chuẩn hóa đúng thang đo DEV Scaler (mu={mu_meta:.4f}, sigma={sigma_meta:.4f})."
                )
            clinical_range_verified = True

    # Chỉ đặt dev_scaler_verified = True khi có đầy đủ bằng chứng kiểm chứng thực sự trên toàn bộ lượt khám
    dev_scaler_verified = bool(
        test_manifest_verified and
        scaler_manifest_bound and
        lookup_manifest_verified and
        clinical_range_verified and
        provenance_formula_verified
    )
    if not dev_scaler_verified:
        raise ValueError(
            "LỖI XÁC THỰC CHUẨN HÓA TEST: Không đủ bằng chứng để xác thực DEV scaler trên tập Held-out TEST! "
            "Dừng chương trình trước khi tính AE-IBS."
        )

    dm_test = validate_and_prepare_dmatrix(test_df, features)
    surv_test = predict_survival(
        bst, dm_test, TIME_GRID,
        best_round=locked_rounds,
        distribution=dist,
        scale=scale
    )

    test_ibs_landmark = compute_ibs(test_df, surv_test, TIME_GRID)
    test_ibs_pat_weighted = compute_patient_sensitivity_ibs(test_df, surv_test, TIME_GRID, method="weighted")
    test_ibs_first_visit = compute_patient_sensitivity_ibs(test_df, surv_test, TIME_GRID, method="first_visit")

    bs_1y = compute_brier_at_year(test_df, surv_test[:, np.argmin(np.abs(TIME_GRID - 1.0 * DAYS_PER_YEAR))], 1.0)
    bs_3y = compute_brier_at_year(test_df, surv_test[:, np.argmin(np.abs(TIME_GRID - 3.0 * DAYS_PER_YEAR))], 3.0)
    bs_5y = compute_brier_at_year(test_df, surv_test[:, np.argmin(np.abs(TIME_GRID - 5.0 * DAYS_PER_YEAR))], 5.0)
    n_usable_test = get_n_usable(test_df)

    print("\n" + "=" * 85)
    print("🏆 KẾT QUẢ ĐÁNH GIÁ TRÊN INDEPENDENT HELDOUT TEST SET")
    print("=" * 85)
    print(f"  • Mẫu thử nghiệm (Test):     {len(test_df):,} lượt khám ({test_df['NACCID'].nunique():,} bệnh nhân duy nhất)")
    print(f"  • Patient Isolation:         100% DISJOINT (0 bệnh nhân trùng với DEV)")
    print(f"  • Cấu hình đặc trưng:        {len(features)} đặc trưng ({features[:5]}...)")
    print(f"  • Locked Boosting Rounds:    {locked_rounds} / {actual_rounds} trees")
    if dev_scaler_verified:
        prov_note = f" (Khớp công thức Z = (COMMON - mu)/sigma từ lookup; Khóa 1-1 {key_cols})" if provenance_formula_verified else ""
        print(f"  • Chuẩn hóa DEV Scaler:      100% VERIFIED{prov_note} (mu={mu_meta:.4f}, sigma={sigma_meta:.4f})")
    else:
        print(f"  • Chuẩn hóa DEV Scaler:      CHƯA XÁC THỰC ĐẦY ĐỦ (Thiếu bằng chứng kiểm chứng)")
    if test_manifest_verified:
        print(f"  • Mật mã học tệp TEST:       100% VERIFIED (SHA-256 khớp manifest data_v2_manifest.json)")
    else:
        print(f"  • Mật mã học tệp TEST:       FAILED (Không khớp manifest đã khóa)")
    if lookup_manifest_verified:
        print(f"  • Mật mã học bảng tra cứu:   100% VERIFIED (SHA-256 khớp manifest {Path(manifest_path).name})")
    else:
        print(f"  • Mật mã học bảng tra cứu:   FAILED (Không khớp manifest đã khóa)")
    print(f"  • Landmark-level AE-IBS:     {test_ibs_landmark:.6f} (Primary Estimand)")
    print(f"  • Patient-Weighted AE-IBS:   {test_ibs_pat_weighted:.6f} (Patient-Level Sensitivity)")
    print(f"  • First-Visit AE-IBS:        {test_ibs_first_visit:.6f} (Single-Visit Sensitivity)")
    print(f"  • Brier Score @1y:           {bs_1y:.6f} (Usable Rows: {n_usable_test['usable_rows_1y']}, Pats: {n_usable_test['usable_patients_1y']})")
    print(f"  • Brier Score @3y:           {bs_3y:.6f} (Usable Rows: {n_usable_test['usable_rows_3y']}, Pats: {n_usable_test['usable_patients_3y']})")
    print(f"  • Brier Score @5y:           {bs_5y:.6f} (Usable Rows: {n_usable_test['usable_rows_5y']}, Pats: {n_usable_test['usable_patients_5y']})")
    print("=" * 85)

    test_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_version": EXPECTED_PROTOCOL,
        "xgboost_version": xgb.__version__,
        "model_path": str(model_p),
        "test_dataset_path": str(test_csv_path),
        "test_key_cols": key_cols,
        "lookup_file_path": str(lookup_path),
        "lookup_sha256": actual_lookup_sha,
        "n_rows_test": len(test_df),
        "n_patients_test": int(test_df["NACCID"].nunique()),
        "patient_level_disjoint_verified": True,
        "dev_scaler_verified": dev_scaler_verified,
        "test_manifest_verified": test_manifest_verified,
        "lookup_manifest_verified": lookup_manifest_verified,
        "scaler_manifest_bound": scaler_manifest_bound,
        "clinical_range_verified": clinical_range_verified,
        "provenance_formula_verified": provenance_formula_verified,
        "features": features,
        "n_features": len(features),
        "locked_rounds": locked_rounds,
        "actual_rounds": actual_rounds,
        "distribution": dist,
        "scale": scale,
        "test_ae_ibs_landmark": round(test_ibs_landmark, 6),
        "test_ae_ibs_patient_weighted": round(test_ibs_pat_weighted, 6),
        "test_ae_ibs_first_visit": round(test_ibs_first_visit, 6),
        "brier_scores": {
            "1y": round(bs_1y, 6),
            "3y": round(bs_3y, 6),
            "5y": round(bs_5y, 6)
        },
        "n_usable_test": n_usable_test,
        "estimand_notes": "Primary: Landmark-level AE-IBS; Sensitivity: Patient-weighted AE-IBS. Distinct from IPCW-IBS."
    }
    test_out_path = Path(save_dir) / "heldout_test_evaluation_summary.json"
    with open(test_out_path, "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)
    print(f"✅ Đã lưu kết quả đánh giá Held-out TEST tại: {test_out_path}")
    return test_summary


def run_full_nested_pipeline(
    outer_folds_to_run=[1, 2, 3, 4, 5],
    resume=True,
    force_rerun=False,
    strict_checkpoint=True,
    allow_legacy_hashes=False,
    accept_code_drift=False,
    run_test=False,
    use_subprocess=False,
    feature_selection_mode="baseline_aligned",
    **kwargs
):
    # [AUDIT FIX - A02]: Kiểm tra bắt buộc feature_selection_mode hợp lệ ngay tại đầu entry point
    VALID_FS_MODES = ("baseline_aligned", "nested_inner_cv")
    if feature_selection_mode not in VALID_FS_MODES:
        raise ValueError(
            f"FATAL [A02]: feature_selection_mode='{feature_selection_mode}' không hợp lệ! "
            f"Chỉ chấp nhận một trong hai chế độ: {VALID_FS_MODES}."
        )

    # [METHODOLOGICAL LIMITATION & BENCHMARK CONTEXT - VẤN ĐỀ 1]
    # Ở chế độ 'baseline_aligned' (mặc định), Top-15 đặc trưng lâm sàng cốt lõi được định hình
    # từ toàn bộ Baseline DEV và cố định cho C1 nhằm đối chiếu trực tiếp benchmark.
    # Điều này tạo ra rủi ro tiềm ẩn: thông tin từ Outer Val có thể đã ảnh hưởng đến quyết định
    # chọn đặc trưng, nên điểm Outer Val IBS không được gọi là ước lượng hoàn toàn không chệch
    # (strictly unbiased estimate).
    # Để chạy Nested CV hoàn toàn không chệch (zero leakage), truyền: feature_selection_mode='nested_inner_cv'.

    # [XỬ LÝ ĐIỀU KHIỂN CHẠY LẠI MÔ HÌNH - VẤN ĐỀ 2]
    # Xử lý cả force_rerun trực tiếp lẫn FORCE_RERUN truyền qua kwargs
    if force_rerun or kwargs.get("FORCE_RERUN", False) or kwargs.get("force_rerun", False):
        resume = False
        print("\n[CONFIG] Yêu cầu FORCE_RERUN=True được kích hoạt -> Bỏ qua toàn bộ checkpoint, thực hiện chạy lại.")

    if kwargs.get("ACCEPT_CODE_DRIFT", False) or kwargs.get("accept_code_drift", False):
        accept_code_drift = True

    if kwargs.get("ALLOW_LEGACY_HASHES", False) or kwargs.get("allow_legacy_hashes", False):
        allow_legacy_hashes = True

    if "STRICT_CHECKPOINT" in kwargs or "strict_checkpoint" in kwargs:
        strict_checkpoint = kwargs.get("STRICT_CHECKPOINT", kwargs.get("strict_checkpoint", True))

    if kwargs.get("RUN_TEST", False) or kwargs.get("run_test", False):
        run_test = True

    if "feature_selection_mode" in kwargs:
        feature_selection_mode = kwargs["feature_selection_mode"]

    print("=" * 85)
    print(f"BẮT ĐẦU FULL NESTED SELECTION & HPO (Folds: {outer_folds_to_run})")
    print(f"Protocol: {EXPECTED_PROTOCOL} | Feature Mode: {feature_selection_mode}")
    print(f"Resume: {resume} | Strict Checkpoint: {strict_checkpoint} | Allow Legacy MD5: {allow_legacy_hashes}")
    if feature_selection_mode == "baseline_aligned":
        print("[PHƯƠNG PHÁP LUẬN] Đang dùng 'baseline_aligned' (15 đặc trưng cố định từ DEV Baseline để đối chiếu benchmark).")
        print("   -> Để loại bỏ hoàn toàn leakage và thực hiện nested feature selection độc lập: truyền feature_selection_mode='nested_inner_cv'.")
    else:
        print("[PHƯƠNG PHÁP LUẬN] Đang dùng 'nested_inner_cv' (Tái chọn lọc đặc trưng độc lập trong từng Outer Train, 100% Zero Leakage).")
    print("=" * 85)

    t_start = time.time()
    outer_results = []

    # 0. [XÁC THỰC MẬT MÃ CÁC TỆP DYNAMIC FOLD CSVS VỚI MANIFEST ĐÃ KHÓA TRƯỚC KHI CHẠY NESTED CV] (Issue 3)
    verify_dynamic_folds_manifest(outer_folds=outer_folds_to_run)

    for o_fold in outer_folds_to_run:
        fold_summary_path = OUT_DIR / f"nested_outer_fold_{o_fold}_summary.json"

        fold_res = None
        if resume and fold_summary_path.exists():
            try:
                with open(fold_summary_path, "r", encoding="utf-8") as f:
                    fold_res = json.load(f)
            except Exception as json_err:
                corrupt_path = OUT_DIR / f"nested_outer_fold_{o_fold}_summary.json.corrupt"
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint JSON bị hỏng hoặc chưa ghi hoàn tất ({json_err})!")
                print(f"   -> Đang cách ly file checkpoint hỏng sang '{corrupt_path.name}' và tiến hành huấn luyện lại fold này.")
                try:
                    os.replace(fold_summary_path, corrupt_path)
                except Exception:
                    pass
                fold_res = None

        if resume and fold_res is not None:

            saved_protocol = fold_res.get("protocol_version", "UNKNOWN")
            saved_hash     = fold_res.get("feature_set_hash", None)
            selected_cfg   = fold_res.get("selected_config", None)
            saved_feats    = fold_res.get("feature_list", None)
            saved_fs_mode  = fold_res.get("feature_selection_mode", "baseline_aligned")

            # [LỖI NGHIÊM TRỌNG 1]: Xác thực chế độ feature selection mode giữa checkpoint và runtime
            is_fs_mode_ok  = (saved_fs_mode == feature_selection_mode)

            curr_fold_dir  = DYNAMIC_DIR / f"outer_fold_{o_fold}"
            curr_data_hash = compute_data_hash(curr_fold_dir)
            curr_hpo_hash  = compute_hpo_space_hash(HPO_CONFIGS)
            curr_code_hash = compute_code_hash()

            is_protocol_ok = (saved_protocol == EXPECTED_PROTOCOL)

            # [LỖI NGHIÊM TRỌNG 1]: Cơ chế xác thực feature set phù hợp riêng cho từng mode
            import hashlib
            if feature_selection_mode == "baseline_aligned":
                expected_feats = CONFIGURATIONS.get(selected_cfg, None)
                expected_hash  = compute_feature_set_hash(expected_feats) if expected_feats is not None else None
                _legacy_md5_feat = hashlib.md5(",".join(sorted(expected_feats)).encode("utf-8")).hexdigest()[:8] if expected_feats else None
                if allow_legacy_hashes:
                    is_hash_ok = (saved_hash is not None and (saved_hash == expected_hash or saved_hash == _legacy_md5_feat))
                else:
                    is_hash_ok = (saved_hash is not None and saved_hash == expected_hash)
                is_feat_ok = (saved_feats is not None and saved_feats == expected_feats)
                is_config_ok = (selected_cfg in CONFIGURATIONS)
            else:
                # Mode nested_inner_cv: đặc trưng được chọn động theo từng fold từ inner folds
                is_config_ok = (selected_cfg in ["C1_Clinical_Core", "C2_Plus_Slope", "C3_Plus_Prev", "C4_Plus_FromBase", "C5_Plus_History"])
                is_feat_ok = (isinstance(saved_feats, list) and len(saved_feats) > 0 and "years_since_MCI" in saved_feats)
                expected_hash = compute_feature_set_hash(saved_feats) if is_feat_ok else None
                is_hash_ok = (saved_hash is not None and saved_hash == expected_hash)
                _legacy_md5_feat = None
                if is_feat_ok and (curr_fold_dir / "outer_train.csv").exists():
                    try:
                        sample_cols = set(pd.read_csv(curr_fold_dir / "outer_train.csv", nrows=1).columns)
                        is_feat_ok = is_feat_ok and set(saved_feats).issubset(sample_cols)
                    except Exception:
                        pass

            # [VẤN ĐỀ 3: KIỂM TRA METADATA ĐẦY ĐỦ]
            required_meta = ["protocol_version", "feature_set_hash", "feature_list", "data_hash", "code_hash", "hpo_space_hash", "xgboost_version", "checkpoint_signature"]
            missing_meta = [k for k in required_meta if fold_res.get(k) is None]

            # [VẤN ĐỀ 3: KIỂM SOÁT HASH SHA-256 vs LEGACY MD5]
            _legacy_md5_data = None
            if curr_fold_dir.exists():
                _h_md5 = hashlib.md5()
                for _fn in ["outer_train.csv", "outer_val.csv"] + [f"inner_fold_{_i}_{_t}.csv" for _i in range(1, 5) for _t in ["train", "val"]]:
                    _fp = curr_fold_dir / _fn
                    if _fp.exists(): _h_md5.update(_fp.read_bytes())
                _legacy_md5_data = _h_md5.hexdigest()[:8]
            _legacy_md5_hpo = hashlib.md5(json.dumps([{k: v for k, v in sorted(c.items())} for c in HPO_CONFIGS], sort_keys=True).encode("utf-8")).hexdigest()[:8]

            saved_data_hash = fold_res.get("data_hash", None)
            saved_hpo_hash  = fold_res.get("hpo_space_hash", None)
            saved_code_hash = fold_res.get("code_hash", None)
            saved_xgb_ver   = fold_res.get("xgboost_version", None)

            is_sha256_data = (saved_data_hash is not None and saved_data_hash == curr_data_hash)
            is_sha256_hpo  = (saved_hpo_hash is not None and saved_hpo_hash == curr_hpo_hash)

            is_md5_data = (saved_data_hash is not None and saved_data_hash == _legacy_md5_data)
            is_md5_hpo  = (saved_hpo_hash is not None and saved_hpo_hash == _legacy_md5_hpo)

            if allow_legacy_hashes:
                is_data_ok = is_sha256_data or is_md5_data
                is_hpo_ok  = is_sha256_hpo or is_md5_hpo
            else:
                is_data_ok = is_sha256_data
                is_hpo_ok  = is_sha256_hpo

            # [VẤN ĐỀ 3: KIỂM TRA CODE HASH NGHIÊM NGẶT]
            is_code_ok = True
            if saved_code_hash is None:
                if strict_checkpoint and not allow_legacy_hashes:
                    is_code_ok = False
            elif saved_code_hash != curr_code_hash:
                if not accept_code_drift:
                    is_code_ok = False

            # [VẤN ĐỀ 3: KIỂM TRA TƯƠNG THÍCH XGBOOST VERSION]
            curr_xgb_ver = xgb.__version__
            is_xgb_ok = True
            if saved_xgb_ver is None:
                if strict_checkpoint and not allow_legacy_hashes:
                    is_xgb_ok = False
            else:
                saved_mm = ".".join(str(saved_xgb_ver).split(".")[:2])
                curr_mm  = ".".join(curr_xgb_ver.split(".")[:2])
                if saved_mm != curr_mm:
                    if strict_checkpoint:
                        is_xgb_ok = False

            # [P0 MỚI - Issue 4]: Xác thực mật mã học 10 tệp dynamic fold và các chỉ số thống kê của checkpoint
            try:
                verify_dynamic_folds_manifest(outer_folds=[o_fold])
                is_manifest_ok = True
                manifest_err = None
            except Exception as e:
                is_manifest_ok = False
                manifest_err = str(e)

            saved_ibs = float(fold_res.get("outer_val_IBS", np.nan))
            saved_hpo_id = fold_res.get("best_hpo_id", None)
            saved_rounds = fold_res.get("optimal_rounds", None)
            is_ibs_ok = (np.isfinite(saved_ibs) and 0.0 <= saved_ibs <= 1.0)
            is_hpo_id_ok = (isinstance(saved_hpo_id, int) and 1 <= saved_hpo_id <= len(HPO_CONFIGS))
            is_rounds_ok = (isinstance(saved_rounds, int) and saved_rounds >= 1)

            # [P0 MỚI - Issue B]: Kiểm tra tính toàn vẹn của siêu tham số HPO champion trong checkpoint
            is_hpo_params_ok = True
            if is_hpo_id_ok and "best_hpo_params" in fold_res and isinstance(fold_res["best_hpo_params"], dict):
                saved_params = fold_res["best_hpo_params"]
                expected_cfg = HPO_CONFIGS[saved_hpo_id - 1]
                for param_k, param_v in expected_cfg.items():
                    if param_k == "config_id":
                        continue
                    if param_k not in saved_params or saved_params[param_k] != param_v:
                        is_hpo_params_ok = False
                        break
            else:
                is_hpo_params_ok = False

            # [P0 MỚI - Issue A]: Kiểm tra chữ ký mật mã học của checkpoint payload
            saved_sig = fold_res.get("checkpoint_signature", None)
            expected_sig = compute_checkpoint_signature(fold_res)
            if saved_sig is None:
                is_sig_ok = (not strict_checkpoint or allow_legacy_hashes)
            else:
                is_sig_ok = (saved_sig == expected_sig)

            # [P0 MỚI - Issue P3 & Điểm rà soát 2]: Xác thực nguồn gốc và chống giả mạo kết quả checkpoint độc lập
            fold_model_path = OUT_DIR / f"nested_outer_fold_{o_fold}_model.json"
            outer_val_path = curr_fold_dir / "outer_val.csv"
            strict_prov = (strict_checkpoint and not allow_legacy_hashes)
            is_provenance_ok, provenance_err = verify_checkpoint_provenance(
                o_fold, fold_res, fold_summary_path, fold_model_path, outer_val_path, TIME_GRID, strict=strict_prov
            )

            # Đánh giá điều kiện checkpoint
            if missing_meta and strict_checkpoint and not allow_legacy_hashes:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint thiếu trường metadata bắt buộc: {missing_meta}")
                print(f"   -> Chế độ strict_checkpoint=True từ chối tải checkpoint thiếu metadata. Sẽ chạy lại fold này.")
            elif not is_sig_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint signature mismatch hoặc bị sửa đổi trái phép! (Saved: {saved_sig}, Expected: {expected_sig})")
                print(f"   -> Phát hiện can thiệp nội dung kết quả checkpoint. Bỏ qua checkpoint, sẽ chạy lại fold này.")
            elif not is_provenance_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint vi phạm toàn vẹn nguồn gốc độc lập ({provenance_err})! Bỏ qua checkpoint, sẽ chạy lại fold này.")
            elif not is_manifest_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Dữ liệu nguồn dynamic fold không khớp manifest đã khóa ({manifest_err})! Bỏ qua checkpoint, sẽ chạy lại fold này.")
            elif not is_ibs_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint có điểm IBS không hợp lệ: outer_val_IBS={saved_ibs} (phải nằm trong khoảng [0.0, 1.0])! Bỏ qua checkpoint, sẽ chạy lại fold này.")
            elif not is_hpo_id_ok or not is_rounds_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint có HPO champion ID ({saved_hpo_id}) hoặc số vòng ({saved_rounds}) không hợp lệ! Bỏ qua checkpoint, sẽ chạy lại fold này.")
            elif not is_hpo_params_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Tham số 'best_hpo_params' trong checkpoint không khớp với không gian HPO Config ID {saved_hpo_id}! Bỏ qua checkpoint, sẽ chạy lại fold này.")
            elif not is_fs_mode_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Feature selection mode mismatch!")
                print(f"   Checkpoint Mode : '{saved_fs_mode}'")
                print(f"   Requested Mode  : '{feature_selection_mode}'")
                print(f"   -> Bỏ qua checkpoint do khác chế độ chọn đặc trưng, sẽ chạy lại fold này.")
            elif not is_protocol_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Protocol mismatch! (Saved: '{saved_protocol}', Expected: '{EXPECTED_PROTOCOL}')")
                print(f"   -> Bỏ qua checkpoint cũ, sẽ chạy lại fold này.")
            elif not is_config_ok:
                print(f"\n[WARN] [Outer Fold {o_fold}/5] Unknown configuration: '{selected_cfg}'")
                print(f"   -> Bỏ qua checkpoint cũ, sẽ chạy lại fold này.")
            elif not is_hash_ok or not is_feat_ok:
                if _legacy_md5_feat and not allow_legacy_hashes:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Feature hash sử dụng legacy MD5-8 ('{saved_hash}'). Chế độ nghiêm ngặt yêu cầu SHA-256 ('{expected_hash}').")
                    print(f"   -> Bật allow_legacy_hashes=True nếu muốn chấp nhận checkpoint cũ.")
                else:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Feature set/hash mismatch for config '{selected_cfg}' (Mode: {feature_selection_mode})!")
                    print(f"   Saved Hash   : '{saved_hash}' | Expected Hash: '{expected_hash}'")
                    print(f"   Feature match: {is_feat_ok}")
                print(f"   -> Bỏ qua checkpoint cũ, sẽ chạy lại fold này.")
            elif not is_data_ok:
                if is_md5_data and not allow_legacy_hashes:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Data hash sử dụng legacy MD5-8 ('{saved_data_hash}'). Chế độ nghiêm ngặt yêu cầu SHA-256 ('{curr_data_hash}').")
                elif saved_data_hash is None:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint thiếu trường xác thực 'data_hash'!")
                else:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Data hash mismatch! (Saved: {saved_data_hash}, Current: {curr_data_hash})")
                print(f"   -> Dữ liệu nguồn đã thay đổi hoặc chưa được kiểm chứng, sẽ chạy lại fold này.")
            elif not is_hpo_ok:
                if is_md5_hpo and not allow_legacy_hashes:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] HPO space hash sử dụng legacy MD5-8 ('{saved_hpo_hash}'). Chế độ nghiêm ngặt yêu cầu SHA-256 ('{curr_hpo_hash}').")
                elif saved_hpo_hash is None:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint thiếu trường xác thực 'hpo_space_hash'!")
                else:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] HPO search space mismatch! (Saved: {saved_hpo_hash}, Current: {curr_hpo_hash})")
                print(f"   -> Không gian siêu tham số đã thay đổi hoặc chưa được kiểm chứng, sẽ chạy lại fold này.")
            elif not is_code_ok:
                if saved_code_hash is None:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint thiếu trường 'code_hash' (Chế độ strict từ chối checkpoint thiếu mã băm nguồn).")
                else:
                    print(f"\n[WARN] *** CODE HASH DRIFT DETECTED (Outer Fold {o_fold}) ***")
                    print(f"   checkpoint_hash={saved_code_hash}  vs  current_hash={curr_code_hash}")
                    print(f"   Mã nguồn script đã thay đổi so với khi checkpoint được tạo.")
                    print(f"   => CHECKPOINT BỊ TỪ CHỐI (mặc định an toàn). Fold này sẽ được chạy lại.")
                    print(f"   => Để bỏ qua kiểm tra này, truyền accept_code_drift=True.")
            elif not is_xgb_ok:
                if saved_xgb_ver is None:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] Checkpoint thiếu trường 'xgboost_version'!")
                else:
                    print(f"\n[WARN] [Outer Fold {o_fold}/5] XGBoost version không tương thích! (Checkpoint: {saved_xgb_ver}, Hiện tại: {curr_xgb_ver})")
                    print(f"   -> Khác biệt phiên bản XGBoost có nguy cơ gây sai lệch dự báo sinh tồn. Sẽ chạy lại fold này.")
            else:
                print(f"\n[OK] [Outer Fold {o_fold}/5] Checkpoint hợp lệ (protocol, mode={saved_fs_mode}, feature hash, data SHA-256, HPO, code & XGBoost {saved_xgb_ver} OK cho {selected_cfg}).")
                print(f"   Config       : {fold_res['selected_config']} ({fold_res['n_features']} features, hash: {saved_hash})")
                print(f"   Data Hash    : {saved_data_hash} | XGBoost: {saved_xgb_ver}")
                print(f"   HPO Champion : ID {fold_res['best_hpo_id']} | Rounds: {fold_res['optimal_rounds']}")
                print(f"   Outer IBS    : {fold_res['outer_val_IBS']:.6f} | Ran at: {fold_res.get('timestamp', 'N/A')}")
                outer_results.append(fold_res)
                continue

        # Điều khiển thực thi: subprocess (cách ly RAM) hoặc in-process
        if use_subprocess:
            import subprocess
            if "__file__" in globals():
                script_path = str(Path(__file__).resolve())
            else:
                script_path = str((Path(".") / "current_pipeline.py").resolve())
            if not Path(script_path).exists():
                raise FileNotFoundError(f"Khong tim thay script: {script_path}")
            cmd = [sys.executable, "-u", script_path, "--fold", str(o_fold)]
            if feature_selection_mode != "baseline_aligned":
                cmd.extend(["--feature-selection-mode", feature_selection_mode])
            print(f"\n[RUN] Khởi chạy Outer Fold {o_fold}/5 trong tiến trình con (Memory Isolated via Subprocess)")
            print(f"   Lệnh: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=True)
            print(f"   Tiến trình con kết thúc, mã trả về: {result.returncode}")

            if not fold_summary_path.exists():
                raise FileNotFoundError(
                    f"FATAL: Tiến trình kết thúc nhưng không có summary file: {fold_summary_path}. "
                    f"Kiểm tra log của current_pipeline.py."
                )

            with open(fold_summary_path, "r", encoding="utf-8") as f:
                fold_res = json.load(f)

            if fold_res.get("protocol_version") != EXPECTED_PROTOCOL:
                raise ValueError(f"Subprocess output protocol mismatch: {fold_res.get('protocol_version')}")
            if fold_res.get("feature_set_hash") != compute_feature_set_hash(fold_res["feature_list"]):
                raise ValueError("Subprocess feature hash mismatch")
            print(f"   [OK] Đã xác thực toàn vẹn kết quả từ Outer Fold {o_fold} thành công.")
        else:
            print(f"\n[RUN] Khởi chạy Outer Fold {o_fold}/5 trực tiếp in-process (use_subprocess=False)")
            fold_res = run_single_outer_fold(o_fold, feature_selection_mode=feature_selection_mode)

        outer_results.append(fold_res)

    aggregate_and_report_results(outer_results, t_start)

    # [GIẢI QUYẾT LỖI NGHIÊM TRỌNG 2: XÂY DỰNG FINAL MODEL TỪ DEV VÀ ĐÁNH GIÁ TRÊN TEST]
    if run_test:
        print("\n" + "=" * 85)
        print("🚀 BẮT ĐẦU QUY TRÌNH HUẤN LUYỆN MODEL FINAL TỪ DEV & ĐÁNH GIÁ TRÊN TEST")
        print("=" * 85)
        final_model_path, final_meta = train_and_save_final_model(
            outer_results, feature_selection_mode=feature_selection_mode, save_dir=OUT_DIR
        )
        evaluate_heldout_test(model_path=final_model_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Dynamic Landmark Nested CV Pipeline v2.1\n"
            "Subprocess dispatcher: python current_pipeline.py --fold 2\n"
            "Full pipeline:         python current_pipeline.py\n"
            "With test evaluation: python current_pipeline.py --run-test\n"
            "Force rerun:           python current_pipeline.py --force-rerun"
        )
    )

    parser.add_argument("--fold", type=int, default=None,
                        help="Outer fold cần chạy (1-5). Nếu không truyền, chạy toàn bộ 5 folds.")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Bỏ qua toàn bộ checkpoint, bắt buộc chạy lại pipeline từ đầu.")
    parser.add_argument("--allow-legacy-hashes", action="store_true",
                        help="Bật cơ chế tương thích ngược để nạp checkpoints có MD5 hash cũ.")
    parser.add_argument("--accept-code-drift", action="store_true",
                        help="Chấp nhận nạp checkpoint kể cả khi phát hiện mã nguồn script bị thay đổi.")
    parser.add_argument("--run-test", action="store_true",
                        help="Chạy đánh giá trên Independent Held-out TEST set sau khi hoàn thành Nested CV.")
    parser.add_argument("--feature-selection-mode", type=str, default="baseline_aligned",
                        choices=["baseline_aligned", "nested_inner_cv"],
                        help="Chế độ chọn đặc trưng: 'baseline_aligned' (đối chiếu baseline) hoặc 'nested_inner_cv' (tái chọn không leakage).")

    args, _ = parser.parse_known_args()

    if args.fold is not None:
        if not (1 <= args.fold <= 5):
            raise ValueError(f"--fold phải từ 1 đến 5, nhận được: {args.fold}")
        run_single_outer_fold(args.fold, feature_selection_mode=args.feature_selection_mode)
    else:
        run_full_nested_pipeline(
            outer_folds_to_run=[1, 2, 3, 4, 5],
            resume=not args.force_rerun,
            force_rerun=args.force_rerun,
            allow_legacy_hashes=args.allow_legacy_hashes,
            accept_code_drift=args.accept_code_drift,
            run_test=args.run_test,
            feature_selection_mode=args.feature_selection_mode
        )

