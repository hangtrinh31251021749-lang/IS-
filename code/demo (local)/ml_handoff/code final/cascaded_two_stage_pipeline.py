__version__ = "8.3.0-audited"
"""
================================================================================
CASCADED TWO-STAGE PROGNOSTIC PIPELINE (AUDITED DUAL-MODEL FINAL IMPLEMENTATION)
================================================================================
Khung phương pháp luận kết hợp chuẩn xác:
- TẦNG 1 (PROGNOSIS): Mô hình Survival AFT (XGBoost) dự báo nguy cơ tích lũy
  tiến triển sang Dementia tại mốc 3 năm (F(3y) = 1 - S(3y)).
  * Cổng sàng lọc (Screening Gate): Bệnh nhân có F(3y) >= 0.50 được phân tầng "Nguy cơ cao" (High-Risk).
- TẦNG 2 (ETIOLOGY DUAL-MODEL FRAMEWORK):
  * Primary Model (21 biến): Mô hình chính được lựa chọn theo 1-SE Rule chuẩn mực trên DEV.
  * Parsimonious Model (7 biến): Mô hình tinh gọn thực tế (bedside triage: NACCMCIM, NACCNE4S,
    PARK, STROKE, CVD, NACCAGE, ANIMALS) giúp giảm 66.7% gánh nặng thu thập biến.
  * Khóa cứng ngưỡng phân loại Youden Index tương ứng xác lập từ 5-Fold OOF trên DEV.
  * Đánh giá kép:
    - Mode 1 (Traditional Stage 2): Đánh giá trên toàn bộ bệnh nhân chuyển bệnh thực tế (event == 1, N=721).
    - Mode 2 (Cascaded Stage 2): Đánh giá trên nhóm được Tầng 1 sàng lọc High-Risk và có chuyển bệnh (N=324-334).
    - Population End-to-End: Hiệu năng phát hiện ca AD trên toàn bộ quần thể có kết cục rõ tại 3 năm.

Các chuẩn mực kiểm toán đã được bảo đảm:
  1. Loại trừ triệt để Temporal Lookahead Leakage (dùng sort_values + drop_duplicates(keep="first")).
  2. Nạp metadata AFT nghiêm ngặt, không dùng fallback hằng số mặc định.
  3. Kiểm tra tính hợp lệ toán học của phân phối survival AFT (normal, logistic, extreme) và scale > 0.
  4. Đồng bộ 100% bản đồ Ground Truth căn nguyên chuẩn tắc (etiology_ground_truth_map.json, N=23,182).
================================================================================
"""

import sys
import json
import time
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import xgboost as xgb

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


# ── 0. HÀM KIỂM TOÁN TÍNH TOÀN VẸN MODULE & SHA-256 (AUDIT INTEGRITY GATE) ──────
def compute_module_sha256():
    """Tính mã băm SHA-256 của chính file module cascaded_two_stage_pipeline.py."""
    mod_path = Path(__file__).resolve()
    return hashlib.sha256(mod_path.read_bytes()).hexdigest()

def verify_module_integrity(expected_sha256=None):
    """
    [AUDIT FIX VẤN ĐỀ 2: XÁC THỰC TÍNH TOÀN VẸN THỰC SỰ VỚI MÃ BĂM ĐÃ KHÓA]
    Xác minh tính toàn vẹn của module bằng cách so sánh với expected_sha256 đã khóa.
    """
    actual_hash = compute_module_sha256()
    if expected_sha256 is None:
        return False, actual_hash, "Chưa cung cấp mã băm đã khóa để đối chiếu!"
    is_match = (actual_hash.strip().lower() == expected_sha256.strip().lower())
    msg = "Trùng khớp mã băm kiểm toán" if is_match else f"Sai lệch mã băm! Thực tế={actual_hash[:12]}... vs Khóa={expected_sha256[:12]}..."
    return is_match, actual_hash, msg

# ── 1. THIẾT LẬP ĐƯỜNG DẪN DỰ ÁN ĐỘNG & HẰNG SỐ CHUẨN ─────────────────────────
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR

DAYS_PER_YEAR = 365.25
T_3Y = 3.0 * DAYS_PER_YEAR
# [NOTE] DEFAULT_RISK_TH = 0.50 la nguong screening Stage 1 trong trien khai nay.
# Giao thuc lam sang ban dau thao luan nguong 0.40 (high-sensitivity mode).
# Neu muon dung nguong 0.40, goi: evaluate_cascaded_system(..., threshold_risk=0.40)
# hoac run_all_models_cascaded(threshold_risk=0.40) mot cach tuong minh.
# Khong dung ngam dinh nay lam ket qua chinh thuc neu chua dong nhat voi giao thuc.
DEFAULT_RISK_TH = 0.50

DATA_CANDIDATES = [
    BASE_DIR / "data_v2-20261024T083809Z-1-001" / "data_v2",
    BASE_DIR / "data_v2",
    BASE_DIR
]
_data_root_match = next(
    (p for p in DATA_CANDIDATES if (p / "nested_folds_static_landmark-20261002T153104Z-1-001").exists()),
    None
)
if _data_root_match is None:
    raise FileNotFoundError(
        "FATAL [cascaded_two_stage_pipeline]: Khong tim thay thu muc Data v2 hop le!\n"
        "Kiem tra DATA_CANDIDATES va cau truc thu muc. Nghiem cam fallback sang BASE_DIR."
    )
DATA_ROOT = _data_root_match

OUT_DIR    = BASE_DIR / "final_model_artifacts"
STATIC_DIR = BASE_DIR / "static_landmark_artifacts"
DYN_DIR    = BASE_DIR / "dynamic_landmark_artifacts_16feats"

BASE_VAL_PATH = DATA_ROOT / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001" / "baseline_val_cogzscore.csv"
if not BASE_VAL_PATH.exists():
    raise FileNotFoundError(
        f"FATAL [cascaded_two_stage_pipeline]: baseline_val_cogzscore.csv khong tim thay tai duong dan canonical:\n"
        f"  {BASE_VAL_PATH}\n"
        "Khong cho phep rglob fallback. Kiem tra DATA_ROOT va cau truc thu muc data_v2."
    )

STATIC_VAL_PATH = DATA_ROOT / "nested_folds_static_landmark-20261002T153104Z-1-001" / "static_landmark_val_cogzscore.csv"
if not STATIC_VAL_PATH.exists():
    raise FileNotFoundError(
        f"FATAL [cascaded_two_stage_pipeline]: static_landmark_val_cogzscore.csv khong tim thay tai duong dan canonical:\n"
        f"  {STATIC_VAL_PATH}\n"
        "Khong cho phep rglob fallback. Kiem tra DATA_ROOT va cau truc thu muc data_v2."
    )

DYN_VAL_PATH = DATA_ROOT / "nested_folds_dynamic-20261004T135328Z-1-001" / "dynamic_val_cogzscore.csv"
BASE_TEST_PATH = DATA_ROOT / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001" / "baseline_test_cogzscore.csv"
STATIC_TEST_PATH = DATA_ROOT / "nested_folds_static_landmark-20261002T153104Z-1-001" / "static_landmark_test_cogzscore.csv"
DYN_TEST_PATH = DATA_ROOT / "nested_folds_dynamic-20261004T135328Z-1-001" / "nested_folds_dynamic" / "holdouts" / "dynamic_test_cogzscore.csv"
if not DYN_TEST_PATH.exists():
    DYN_TEST_PATH = DATA_ROOT / "nested_folds_dynamic-20261004T135328Z-1-001" / "dynamic_test_cogzscore.csv"

if not DYN_VAL_PATH.exists():
    raise FileNotFoundError(
        f"FATAL [cascaded_two_stage_pipeline]: dynamic_val_cogzscore.csv khong tim thay tai duong dan canonical:\n"
        f"  {DYN_VAL_PATH}\n"
        "Khong cho phep rglob fallback. Kiem tra DATA_ROOT va cau truc thu muc data_v2."
    )

FREEZE_MANIFEST_PATH = OUT_DIR / "experiment_manifest.json"

REQUIRED_CASCADED_FREEZE_ARTIFACTS = [
    "final_model_artifacts/final_model_top15_step17.json",
    "final_model_artifacts/final_model_metadata_step17.json",
    "final_model_artifacts/step18_val_predictions.csv",
    "static_landmark_artifacts/final_model_static_landmark_16feats.json",
    "static_landmark_artifacts/final_model_static_landmark_16feats_metadata.json",
    "dynamic_landmark_artifacts_16feats/final_model_dynamic_controlled_static_hyperparams.json",
    "dynamic_landmark_artifacts_16feats/final_model_dynamic_controlled_static_hyperparams_metadata.json",
    "dynamic_landmark_artifacts_16feats/final_model_dynamic_landmark_16feats.json",
    "dynamic_landmark_artifacts_16feats/final_model_dynamic_landmark_16feats_metadata.json",
    "final_model_artifacts/stage2_model_21features.json",
    "final_model_artifacts/stage2_model_7features.json",
    "final_model_artifacts/stage2_selected_features.json",
    "final_model_artifacts/stage2_final_metadata.json",
    "final_model_artifacts/stage2_platt_scaling_metadata.json",
    "final_model_artifacts/etiology_ground_truth_map.json",
    "final_model_artifacts/etiology_ground_truth.csv",
]

REQUIRED_COHORT_CSVS = [
    "baseline_val_cogzscore.csv",
    "baseline_test_cogzscore.csv",
    "static_landmark_val_cogzscore.csv",
    "static_landmark_test_cogzscore.csv",
    "dynamic_val_cogzscore.csv",
    "dynamic_test_cogzscore.csv",
]

def verify_artifact_freeze_integrity(file_path, manifest_path=None):
    """
    [AUDIT FIX — STANDALONE ARTIFACT & GROUND-TRUTH SHA-256 INTEGRITY GATE]
    Xác minh Fail-Closed mã băm SHA-256 và MD5 của tệp mô hình (Stage 1 / Stage 2),
    metadata hoặc bản đồ căn nguyên (etiology_ground_truth_map.json) đối chiếu trực tiếp
    với freeze manifest chung (final_model_artifacts/experiment_manifest.json) ngay trước khi nạp.
    """
    m_path = Path(manifest_path) if manifest_path is not None else FREEZE_MANIFEST_PATH
    if not m_path.exists():
        raise FileNotFoundError(
            f"FATAL [FREEZE MANIFEST GATE]: Không tìm thấy freeze manifest tại {m_path}!"
        )
    with open(m_path, "r", encoding="utf-8") as mf_f:
        mdata = json.load(mf_f)

    freeze_hashes = mdata.get("cascaded_freeze_hashes", {})
    if not isinstance(freeze_hashes, dict) or not freeze_hashes:
        raise ValueError(
            "FATAL [FREEZE MANIFEST GATE]: Manifest thiếu mục 'cascaded_freeze_hashes' hoặc danh sách mã băm rỗng!"
        )

    f_path = Path(file_path).resolve()
    if not f_path.exists():
        raise FileNotFoundError(
            f"FATAL [ARTIFACT INTEGRITY GATE]: Không tìm thấy tệp artifact trên đĩa: {f_path}"
        )

    rel_key = None
    try:
        cand_rel = f_path.relative_to(BASE_DIR.resolve()).as_posix()
        if cand_rel in freeze_hashes:
            rel_key = cand_rel
    except ValueError:
        pass

    if rel_key is None:
        matches = [k for k in freeze_hashes if k.endswith("/" + f_path.name) or k == f_path.name]
        if len(matches) == 1:
            rel_key = matches[0]

    if rel_key is None or rel_key not in freeze_hashes:
        raise ValueError(
            f"FATAL [ARTIFACT INTEGRITY GATE]: Tệp '{f_path.name}' ({f_path}) không được đăng ký trong 'cascaded_freeze_hashes' của {m_path.name}!"
        )

    expected_info = freeze_hashes[rel_key]
    exp_sha256 = str(expected_info.get("sha256", "")).strip().lower()
    exp_md5    = str(expected_info.get("md5", "")).strip().lower()
    if len(exp_sha256) != 64:
        raise ValueError(
            f"FATAL [FREEZE MANIFEST GATE]: Mã băm SHA-256 kỳ vọng trong manifest không hợp lệ cho '{rel_key}': {exp_sha256}"
        )

    raw_bytes = f_path.read_bytes()
    act_sha256 = hashlib.sha256(raw_bytes).hexdigest().lower()
    act_md5    = hashlib.md5(raw_bytes).hexdigest().lower()

    if act_sha256 != exp_sha256:
        raise ValueError(
            f"FATAL [ARTIFACT SHA-256 MISMATCH]: Tệp '{rel_key}' đã bị thay đổi hoặc không khớp bản khóa! "
            f"Thực tế={act_sha256} vs Khóa={exp_sha256}"
        )
    if not exp_md5 or len(exp_md5) != 32:
        raise ValueError(
            f"FATAL [FREEZE MANIFEST GATE]: Mã băm MD5 bắt buộc không hợp lệ hoặc thiếu cho '{rel_key}': {exp_md5}"
        )
    if act_md5 != exp_md5:
        raise ValueError(
            f"FATAL [ARTIFACT MD5 MISMATCH]: Tệp '{rel_key}' sai lệch MD5! "
            f"Thực tế={act_md5} vs Khóa={exp_md5}"
        )
    return True


def verify_all_cascaded_freeze_artifacts(manifest_path=None):
    """
    Xác minh toàn diện toàn bộ 16 tệp bắt buộc (Stage 1, Stage 2, Metadata, Etiology Map)
    trong freeze manifest trước khi chạy đánh giá độc lập.
    """
    m_path = Path(manifest_path) if manifest_path is not None else FREEZE_MANIFEST_PATH
    if not m_path.exists():
        raise FileNotFoundError(
            f"FATAL [FREEZE MANIFEST GATE]: Không tìm thấy freeze manifest tại {m_path}!"
        )
    with open(m_path, "r", encoding="utf-8") as mf_f:
        mdata = json.load(mf_f)

    freeze_hashes = mdata.get("cascaded_freeze_hashes", {})
    if not isinstance(freeze_hashes, dict) or not freeze_hashes:
        raise ValueError(
            "FATAL [FREEZE MANIFEST GATE]: Manifest thiếu mục 'cascaded_freeze_hashes' hoặc danh sách mã băm rỗng!"
        )

    missing_keys = [k for k in REQUIRED_CASCADED_FREEZE_ARTIFACTS if k not in freeze_hashes]
    if missing_keys:
        raise ValueError(
            f"FATAL [FREEZE MANIFEST GATE]: Manifest thiếu {len(missing_keys)} tệp bắt buộc trong 'cascaded_freeze_hashes': {missing_keys}"
        )

    verified_count = 0
    for rel_key in REQUIRED_CASCADED_FREEZE_ARTIFACTS:
        verify_artifact_freeze_integrity(BASE_DIR / rel_key, manifest_path=m_path)
        verified_count += 1

    cohort_paths = [
        BASE_VAL_PATH, BASE_TEST_PATH,
        STATIC_VAL_PATH, STATIC_TEST_PATH,
        DYN_VAL_PATH, DYN_TEST_PATH
    ]
    for cp in cohort_paths:
        verify_artifact_freeze_integrity(cp, manifest_path=m_path)
        verified_count += 1

    # Xác minh tính toàn vẹn của chính file module cascaded_two_stage_pipeline.py
    mod_path = Path(__file__).resolve()
    verify_artifact_freeze_integrity(mod_path, manifest_path=m_path)
    verified_count += 1

    total_req = len(REQUIRED_CASCADED_FREEZE_ARTIFACTS) + len(cohort_paths) + 1
    if verified_count != total_req:
        raise ValueError(f"Xác minh được {verified_count}/{total_req} tệp!")
    print(
        f"🔒 [FREEZE MANIFEST INTEGRITY PASS] Đã xác thực toàn vẹn {verified_count}/{total_req} "
        f"mã băm SHA-256 & MD5 bắt buộc (16 artifacts + 6 cohort CSVs + 1 module script) từ {m_path.name}."
    )
    return True


# ── 2. HÀM NẠP CẤU HÌNH VÀ MÔ HÌNH TẦNG 2 ĐÃ KHÓA ────────────────────────────
def load_stage2_components(manifest_path=None):
    """
    [METHODOLOGICAL AUDIT — Temporal Feature Availability]
    Cac bien Stage 2 (21 bien Primary, 7 bien Parsimonious) phai duoc do luong
    TAI THOI DIEM KHAM CHOT (landmark visit t_L) hoc truoc do — KHONG duoc dung
    thong tin tu cac lan kham sau t_L (lookahead leakage).
    De xac minh: Kiem tra tung bien trong s2_feats xem co san tai t_L hay khong.
    Xem them: etiology_ground_truth_map.json va stage2_selected_features.json.
    Nạp mô hình Tầng 2 (21 biến), ngưỡng khóa Youden và bản đồ Ground Truth căn nguyên
    sau khi đã đối chiếu SHA-256 nghiêm ngặt với experiment_manifest.json.
    """
    feats_file = OUT_DIR / "stage2_selected_features.json"
    if not feats_file.exists():
        raise FileNotFoundError(f"LỖI BẮT BUỘC: Không tìm thấy {feats_file}!")
    verify_artifact_freeze_integrity(feats_file, manifest_path=manifest_path)
    with open(feats_file, "r", encoding="utf-8") as f:
        s2_cfg = json.load(f)
    s2_feats = s2_cfg["primary_model"]["features"]
    s2_th    = float(s2_cfg["primary_model"]["locked_oof_youden_threshold"])
    # [AUDIT FIX - F01]: Kiểm tra tính hợp lệ của ngưỡng Youden Primary Model [0, 1]
    if s2_th is None or not np.isfinite(s2_th) or s2_th < 0.0 or s2_th > 1.0:
        raise ValueError(f"LỖI CẤU HÌNH: Ngưỡng Primary model trong stage2_selected_features.json không hợp lệ: {s2_th}")

    stage2_model = xgb.Booster()
    model_file = OUT_DIR / "stage2_model_21features.json"
    if not model_file.exists():
        raise FileNotFoundError(f"LỖI BẮT BUỘC: Không tìm thấy mô hình {model_file}!")
    verify_artifact_freeze_integrity(model_file, manifest_path=manifest_path)
    stage2_model.load_model(str(model_file))

    # [AUDIT FIX - E01]: Phòng vệ thứ tự đặc trưng và cấu hình hàm mục tiêu Booster Stage 2 (Primary 21 biến)
    if stage2_model.feature_names is None:
        raise ValueError(f"LỖI PROVENANCE [E01]: Mô hình {model_file.name} không lưu trữ feature_names!")
    if list(stage2_model.feature_names) != list(s2_feats):
        raise ValueError(
            f"LỖI PROVENANCE [E01]: Thứ tự đặc trưng trong {model_file.name} không khớp với s2_feats metadata!\n"
            f"Booster: {stage2_model.feature_names}\nMetadata: {s2_feats}"
        )
    s2_obj = json.loads(stage2_model.save_config()).get("learner", {}).get("objective", {}).get("name")
    if s2_obj != "binary:logistic":
        raise ValueError(f"LỖI PROVENANCE [C2S-02]: Objective của {model_file.name} ('{s2_obj}') != 'binary:logistic'!")

    et_map_file = OUT_DIR / "etiology_ground_truth_map.json"
    if not et_map_file.exists():
        raise FileNotFoundError(f"LỖI BẮT BUỘC: Không tìm thấy {et_map_file}!")
    verify_artifact_freeze_integrity(et_map_file, manifest_path=manifest_path)
    with open(et_map_file, "r", encoding="utf-8") as f:
        etiology_map = json.load(f)

    # [AUDIT FIX - D01 (Fail-Closed Provenance Gate via Canonical Resolver)]:
    # Sử dụng trực tiếp hàm chuẩn tắc resolve_active_etiology_ground_truth() từ build_etiology_ground_truth_map
    # để xác minh toàn diện active_run_id, tính nhất quán thư mục archive, build_status == 'SUCCESS',
    # sự hiện diện và toàn vẹn SHA-256 của toàn bộ 16 artifacts trong active manifest.
    from build_etiology_ground_truth_map import resolve_active_etiology_ground_truth
    active_resolution = resolve_active_etiology_ground_truth(artifacts_dir=OUT_DIR, verify_sha256=True)

    # Đối chiếu bắt buộc 1:1 chữ ký SHA-256 của tệp bản đồ phẳng với tệp trong Active Archive đã được chứng thực
    arch_map_path = Path(active_resolution["ground_truth_map_path"])
    arch_sha = hashlib.sha256(arch_map_path.read_bytes()).hexdigest().lower()
    flat_sha = hashlib.sha256(et_map_file.read_bytes()).hexdigest().lower()
    if arch_sha != flat_sha:
        raise ValueError(
            f"FATAL [ETIOLOGY ACTIVE RUN DRIFT - D01]: Bản đồ nhãn phẳng ({et_map_file.name}, SHA={flat_sha[:12]}) "
            f"không khớp với active run ({active_resolution['active_run_id']}, SHA={arch_sha[:12]})!"
        )
    print(
        f"🔒 [ETIOLOGY PROVENANCE GATE - D01]: Đã xác thực toàn vẹn Fail-Closed bản đồ nhãn khớp 100% "
        f"với Active Archive '{active_resolution['active_run_id']}' (Status={active_resolution['verification_status']}, "
        f"Verified Artifacts: {active_resolution['verified_artifacts_count']}/{active_resolution['total_protocol_artifacts_count']})."
    )

    # [AUDIT FIX - D02 (Schema & Bound Enforcement)]: Bắt buộc kiểm tra tính hợp lệ của Platt metadata không có fallback
    platt_file = OUT_DIR / "stage2_platt_scaling_metadata.json"
    if not platt_file.exists():
        raise FileNotFoundError(f"FATAL [CALIBRATION SCHEMA ERROR - D02]: Không tìm thấy tệp {platt_file}!")
    verify_artifact_freeze_integrity(platt_file, manifest_path=manifest_path)
    with open(platt_file, "r", encoding="utf-8") as pl_f:
        pl_data = json.load(pl_f)
    if "models" not in pl_data or "21features" not in pl_data["models"]:
        raise KeyError("FATAL [CALIBRATION SCHEMA ERROR - D02]: Platt metadata thiếu mục 'models.21features'!")
    p21_cfg = pl_data["models"]["21features"]
    if "locked_raw_threshold" not in p21_cfg:
        raise KeyError("FATAL [CALIBRATION SCHEMA ERROR - D02]: p21_cfg thiếu trường bắt buộc 'locked_raw_threshold'!")
    locked_raw_th = float(p21_cfg["locked_raw_threshold"])
    if not np.isfinite(locked_raw_th) or locked_raw_th < 0.0 or locked_raw_th > 1.0:
        raise ValueError(
            f"FATAL [CALIBRATION SCHEMA ERROR - D02]: 'locked_raw_threshold' ({locked_raw_th}) không phải số hữu hạn thuộc [0, 1]!"
        )
    # [AUDIT FIX - H01 (Exact Bitwise Threshold Match Gate)]: Loại bỏ hoàn toàn dung sai, yêu cầu khớp chính xác 100% từng bit
    if s2_th != locked_raw_th:
        raise ValueError(
            f"FATAL [CALIBRATION DRIFT - H01]: Ngưỡng khóa Primary Youden ({s2_th}) "
            f"không khớp tuyệt đối với locked_raw_threshold trong Platt metadata ({locked_raw_th})!"
        )
    p21_scaler = p21_cfg.get("platt_scaler", {})
    p21_slope = float(p21_scaler.get("slope", np.nan))
    p21_intercept = float(p21_scaler.get("intercept", np.nan))
    if not (np.isfinite(p21_slope) and p21_slope > 0.0 and np.isfinite(p21_intercept)):
        raise ValueError(
            f"FATAL [CALIBRATION SCHEMA ERROR - C2S-02]: Tham số platt_scaler của 21features không hợp lệ "
            f"(slope={p21_slope}, intercept={p21_intercept})!"
        )

    return stage2_model, s2_feats, s2_th, etiology_map

def load_stage2_parsimonious_model(manifest_path=None):
    """Nạp mô hình Tầng 2 tinh gọn (7 biến) và ngưỡng khóa Youden tương ứng sau khi xác thực SHA-256."""
    feats_file = OUT_DIR / "stage2_selected_features.json"
    if not feats_file.exists():
        raise FileNotFoundError(f"LỖI BẮT BUỘC: Không tìm thấy {feats_file}!")
    verify_artifact_freeze_integrity(feats_file, manifest_path=manifest_path)
    with open(feats_file, "r", encoding="utf-8") as f:
        s2_cfg = json.load(f)
    s_feats = s2_cfg["parsimonious_model"]["features"]
    s_th    = float(s2_cfg["parsimonious_model"]["locked_oof_youden_threshold"])
    if s_th is None or not np.isfinite(s_th) or s_th < 0.0 or s_th > 1.0:
        raise ValueError(f"LỖI CẤU HÌNH: Ngưỡng Parsimonious model trong stage2_selected_features.json không hợp lệ: {s_th}")

    # [AUDIT FIX - D02 (Schema & Bound Enforcement)]: Bắt buộc kiểm tra tính hợp lệ của Parsimonious Platt metadata không có fallback
    platt_file = OUT_DIR / "stage2_platt_scaling_metadata.json"
    if not platt_file.exists():
        raise FileNotFoundError(f"FATAL [CALIBRATION SCHEMA ERROR - D02]: Không tìm thấy tệp {platt_file}!")
    verify_artifact_freeze_integrity(platt_file, manifest_path=manifest_path)
    with open(platt_file, "r", encoding="utf-8") as pl_f:
        pl_data = json.load(pl_f)
    if "models" not in pl_data or "7features" not in pl_data["models"]:
        raise KeyError("FATAL [CALIBRATION SCHEMA ERROR - D02]: Platt metadata thiếu mục 'models.7features'!")
    p7_cfg = pl_data["models"]["7features"]
    if "locked_raw_threshold" not in p7_cfg:
        raise KeyError("FATAL [CALIBRATION SCHEMA ERROR - D02]: p7_cfg thiếu trường bắt buộc 'locked_raw_threshold'!")
    locked_raw_th = float(p7_cfg["locked_raw_threshold"])
    if not np.isfinite(locked_raw_th) or locked_raw_th < 0.0 or locked_raw_th > 1.0:
        raise ValueError(
            f"FATAL [CALIBRATION SCHEMA ERROR - D02]: 'locked_raw_threshold' ({locked_raw_th}) không phải số hữu hạn thuộc [0, 1]!"
        )
    # [AUDIT FIX - H01 (Exact Bitwise Threshold Match Gate)]: Loại bỏ hoàn toàn dung sai, yêu cầu khớp chính xác 100% từng bit
    if s_th != locked_raw_th:
        raise ValueError(
            f"FATAL [CALIBRATION DRIFT - H01]: Ngưỡng khóa Parsimonious Youden ({s_th}) "
            f"không khớp tuyệt đối với locked_raw_threshold trong Platt metadata ({locked_raw_th})!"
        )
    p7_scaler = p7_cfg.get("platt_scaler", {})
    p7_slope = float(p7_scaler.get("slope", np.nan))
    p7_intercept = float(p7_scaler.get("intercept", np.nan))
    if not (np.isfinite(p7_slope) and p7_slope > 0.0 and np.isfinite(p7_intercept)):
        raise ValueError(
            f"FATAL [CALIBRATION SCHEMA ERROR - C2S-02]: Tham số platt_scaler của 7features không hợp lệ "
            f"(slope={p7_slope}, intercept={p7_intercept})!"
        )

    s_model = xgb.Booster()
    s_model_file = OUT_DIR / "stage2_model_7features.json"
    if not s_model_file.exists():
        raise FileNotFoundError(f"LỖI BẮT BUỘC: Không tìm thấy mô hình {s_model_file}!")
    verify_artifact_freeze_integrity(s_model_file, manifest_path=manifest_path)
    s_model.load_model(str(s_model_file))

    # [AUDIT FIX - E01]: Phòng vệ thứ tự đặc trưng và cấu hình hàm mục tiêu Booster Stage 2 (Parsimonious 7 biến)
    if s_model.feature_names is None:
        raise ValueError(f"LỖI PROVENANCE [E01]: Mô hình {s_model_file.name} không lưu trữ feature_names!")
    if list(s_model.feature_names) != list(s_feats):
        raise ValueError(
            f"LỖI PROVENANCE [E01]: Thứ tự đặc trưng trong {s_model_file.name} không khớp với s_feats metadata!\n"
            f"Booster: {s_model.feature_names}\nMetadata: {s_feats}"
        )
    s7_obj = json.loads(s_model.save_config()).get("learner", {}).get("objective", {}).get("name")
    if s7_obj != "binary:logistic":
        raise ValueError(f"LỖI PROVENANCE [C2S-02]: Objective của {s_model_file.name} ('{s7_obj}') != 'binary:logistic'!")
    return s_model, s_feats, s_th

def _parse_and_validate_clinical_dates(series: pd.Series, col_name: str, context_tag: str) -> pd.Series:
    """
    [AUDIT FIX - C2S-01 (Unified Clinical Date Parser & Nanosecond Epoch Guard)]:
    Chuyển đổi cột ngày lâm sàng sang datetime64 nghiêm ngặt (fail-closed):
    - Từ chối kiểu boolean, giá trị NaN/NaT/rỗng.
    - Nếu cột ở dạng số (int64/float64 như 20200101), kiểm tra tính nguyên dương 8 chữ số YYYYMMDD
      và ép sang chuỗi trước khi parse để tuyệt đối không bị pandas hiểu nhầm thành nanosecond từ 1970-01-01.
    - Kiểm tra miền năm lâm sàng hợp lệ [1980, 2050].
    """
    if series is None or len(series) == 0:
        raise ValueError(f"FATAL [{context_tag}]: Cột ngày '{col_name}' rỗng!")
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"FATAL [{context_tag}]: Cột ngày '{col_name}' có kiểu boolean không hợp lệ!")
    if series.isna().any():
        raise ValueError(f"FATAL [{context_tag}]: Cột ngày '{col_name}' chứa giá trị thiếu (NaN/NaT)!")

    if pd.api.types.is_datetime64_any_dtype(series):
        s_dt = pd.to_datetime(series, errors="raise")
    elif pd.api.types.is_numeric_dtype(series):
        vals = series.to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)) or not np.all(np.floor(vals) == vals):
            raise ValueError(
                f"FATAL [{context_tag}]: Cột ngày dạng số '{col_name}' chứa số thực không nguyên hoặc Inf!"
            )
        int_vals = vals.astype(np.int64)
        if np.any(int_vals < 19800101) or np.any(int_vals > 20501231):
            raise ValueError(
                f"FATAL [{context_tag}]: Cột ngày dạng số '{col_name}' nằm ngoài miền YYYYMMDD [19800101, 20501231] "
                f"(min={int_vals.min()}, max={int_vals.max()}). Chặn lỗi nanosecond epoch 1970!"
            )
        raw_str = pd.Series(int_vals, index=series.index).astype(str)
        s_dt = pd.to_datetime(raw_str, format="%Y%m%d", errors="raise")
    else:
        raw_str = series.astype(str).str.strip()
        if raw_str.str.lower().isin({"", "nan", "none", "nat", "<na>", "null"}).any():
            raise ValueError(f"FATAL [{context_tag}]: Cột ngày '{col_name}' chứa chuỗi rỗng hoặc placeholder NaN!")
        # Hỗ trợ trường hợp số nguyên 8 chữ số bị xuất thành chuỗi float '20200101.0'
        float_8d_mask = raw_str.str.fullmatch(r"\d{8}\.0+")
        if float_8d_mask.any():
            raw_str = raw_str.copy()
            raw_str.loc[float_8d_mask] = raw_str.loc[float_8d_mask].str.split(".").str[0]

        # Phân loại định dạng ngày tường minh (tuyệt đối không để pandas tự suy luận qua format='mixed')
        m_iso_dash = raw_str.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
        m_compact = raw_str.str.fullmatch(r"\d{8}")
        m_slash = raw_str.str.fullmatch(r"\d{4}/\d{2}/\d{2}")
        m_iso_ts = raw_str.str.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?")
        recognized = m_iso_dash | m_compact | m_slash | m_iso_ts
        if not recognized.all():
            bad_samples = raw_str.loc[~recognized].head(3).tolist()
            raise ValueError(
                f"FATAL [{context_tag}]: Cột ngày '{col_name}' chứa định dạng không thuộc chuẩn khóa "
                f"(chỉ chấp nhận 'YYYY-MM-DD' hoặc 'YYYYMMDD'): {bad_samples}"
            )

        s_dt = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        if m_iso_dash.any():
            idx_d = m_iso_dash[m_iso_dash].index
            s_dt.loc[idx_d] = pd.to_datetime(raw_str.loc[idx_d], format="%Y-%m-%d", exact=True, errors="raise")
        if m_compact.any():
            idx_c = m_compact[m_compact].index
            int_c = raw_str.loc[idx_c].astype(np.int64)
            if (int_c < 19800101).any() or (int_c > 20501231).any():
                raise ValueError(
                    f"FATAL [{context_tag}]: Cột ngày '{col_name}' dạng YYYYMMDD nằm ngoài miền [19800101, 20501231]!"
                )
            s_dt.loc[idx_c] = pd.to_datetime(raw_str.loc[idx_c], format="%Y%m%d", exact=True, errors="raise")
        if m_slash.any():
            idx_s = m_slash[m_slash].index
            s_dt.loc[idx_s] = pd.to_datetime(raw_str.loc[idx_s], format="%Y/%m/%d", exact=True, errors="raise")
        if m_iso_ts.any():
            idx_t = m_iso_ts[m_iso_ts].index
            s_dt.loc[idx_t] = pd.to_datetime(raw_str.loc[idx_t], format="ISO8601", errors="raise")

    if s_dt.isna().any():
        raise ValueError(f"FATAL [{context_tag}]: Cột ngày '{col_name}' chứa NaT sau khi parse!")
    min_yr = int(s_dt.dt.year.min())
    max_yr = int(s_dt.dt.year.max())
    if min_yr < 1980 or max_yr > 2050:
        raise ValueError(
            f"FATAL [{context_tag}]: Cột ngày '{col_name}' chứa năm ngoài miền lâm sàng [1980, 2050]: "
            f"[{min_yr}, {max_yr}] (chặn lỗi nanosecond epoch 1970)!"
        )
    return s_dt


def verify_temporal_feature_availability(df, feature_names, cohort_tag=""):
    """
    [METHODOLOGICAL AUDIT — Temporal Feature Availability, Lineage & Prospective Follow-up Verification]
    Quy chuẩn kiểm định phương pháp luận:
    1. Tính đồng thời & Phả hệ dữ liệu (Data Lineage & UDS Protocol Audit):
       - Các đặc trưng Tầng 2 thuộc các biểu mẫu UDS chuẩn tắc:
         * Nhân khẩu học (Form A1): NACCAGE, EDUC, RACE_White, RACE_Black, NACCHISP
         * Bệnh lý đồng mắc (Form A5): STROKE, CVD, PARK, HYPERTEN, DIABETES, CVHATT, CVAFIB, NACCBMI
         * Di truyền học (UDS Core): NACCNE4S (APOE e4 alleles - biến cố định theo kiểu gen)
         * Nhận thức thần kinh (Form C1/C2): COG_ZSCORE, ANIMALS, TRAILA, TRAILB
         * Mức độ suy giảm (Form B4): CDRSUM (Clinical Dementia Rating Sum of Boxes)
         * Trầm cảm/Hành vi (Form B6): DEP (Geriatric Depression Scale)
         * Phân loại MCI (Form D1): NACCMCIM
       - Trong quy trình NACC UDS, toàn bộ các biểu mẫu Form A1–D1 này được bác sĩ và điều phối viên
         thu thập đồng thời trong cùng một buổi khám lâm sàng trực tiếp tại mốc thời gian t_L = VISITDATE.
         Khoảng thời gian chuyển bệnh (left_days, right_days) được đo lường tịnh tiến về tương lai kể từ ngày t_L này.
       - [GIỚI HẠN DỮ LIỆU & KIỂM TOÁN THỜI GIAN]: Dữ liệu nguồn NACC UDS không lưu timestamp riêng cho từng biến
         (ví dụ ngày làm test ANIMALS so với ngày đo BMI); do đó tính sẵn có tại landmark của các biến không có cột
         ngày riêng được xác lập dựa trên Data Lineage và quy trình gói khám UDS, đây là đặc tính cấu trúc dữ liệu
         nghiên cứu chứ không phải bằng chứng rò rỉ thời gian (lookahead leakage).
    2. Rà soát tự động tính hiện diện đặc trưng: 100% biến đầu vào phải hiện diện đầy đủ tại hàng khám mốc t_L.
    3. Rà soát từ vựng chống Lookahead Leakage (Lexical Audit): Cấm tuyệt đối các biến chứa định danh
       chỉ tương lai hoặc trích xuất sau mốc landmark (ví dụ: 'after', 'future', 'post', 'next', 'followup', 't_plus', 'subsequent').
    4. Kiểm định mốc thời gian đo lường đặc trưng (Feature-Level Timestamp Audit):
       Nếu bảng dữ liệu hoặc người dùng cung cấp cột mốc đo lường của đặc trưng (ví dụ: <feature>_date, <feature>_timestamp),
       hàm bắt buộc kiểm tra tính hợp lệ: thời điểm đo phải nhỏ hơn hoặc bằng mốc landmark (t_feat <= t_landmark).
    5. Kiểm định tính toàn vẹn toán học và xuôi dòng của trục thời gian sống còn (Survival Interval Audit):
       - Bắt buộc left_days và right_days không được chứa giá trị NaN, Null hoặc Inf.
       - Bắt buộc left_days >= 0 (thời gian sống còn không được âm).
       - Bắt buộc right_days >= left_days (khoảng sống còn tiến về tương lai hợp lệ).
    """
    if df is None or len(df) == 0:
        raise ValueError(f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Dữ liệu rỗng (0 dòng), không thể thực hiện kiểm toán!")

    # 0. Rà soát và chuẩn hóa khoảng trắng định danh NACCID nếu có mặt trong bảng dữ liệu
    df = df.copy()
    if "NACCID" in df.columns:
        if df["NACCID"].isna().any() or (df["NACCID"].astype(str).str.strip().isin(["", "nan", "None", "<NA>"])).any():
            raise ValueError(f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: NACCID chứa giá trị thiếu hoặc rỗng!")
        df["NACCID"] = df["NACCID"].astype(str).str.strip()

    # 1. Rà soát đặc trưng thiếu
    missing = [f for f in feature_names if f not in df.columns]
    if missing:
        raise ValueError(f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Thiếu đặc trưng đầu vào tại landmark: {missing}")

    # 2. Rà soát từ vựng chống Lookahead Leakage (Lexical Audit)
    LOOKAHEAD_DISALLOWED_TOKENS = ["after", "future", "post", "next", "followup", "t_plus", "subsequent"]
    leaked_names = [f for f in feature_names if any(tok in f.lower() for tok in LOOKAHEAD_DISALLOWED_TOKENS)]
    if leaked_names:
        raise ValueError(
            f"FATAL [LOOKAHEAD LEAKAGE DETECTED - {cohort_tag}]: Phát hiện đặc trưng chứa định danh tương lai/hậu landmark: {leaked_names}"
        )

    # 3. Kiểm định mốc thời gian đo lường đặc trưng (Feature Timestamp Audit - chuẩn hóa Datetime & chặn NaT)
    # [AUDIT FIX - Lỗi 1 & Điểm D: Chỉ dùng cột ngày lịch tuyệt đối, loại trừ số năm tương đối t_landmark khỏi so sánh ngày]
    canonical_date_order = ["VISITDATE", "landmark_date", "visit_date", "landmark_time"]
    landmark_time_cols = [c for c in canonical_date_order if c in df.columns]
    if not landmark_time_cols:
        raise ValueError(
            f"FATAL [TEMPORAL LEAKAGE AUDIT - {cohort_tag}]: Dữ liệu thiếu cột ngày lịch landmark bắt buộc "
            f"(cần một trong các cột: {canonical_date_order}) "
            f"để kiểm toán tính sẵn có theo thời gian tuyệt đối của đặc trưng và phòng ngừa rò rỉ lookahead!"
        )

    # [AUDIT FIX - Điểm A & C2S-01: Fail-closed trên mọi cột ngày landmark hiện diện với bộ lọc chống nanosecond epoch 1970]
    parsed_landmark_dates = {}
    for c in landmark_time_cols:
        try:
            s_dt = _parse_and_validate_clinical_dates(df[c], c, f"CORRUPTED LANDMARK DATE - {cohort_tag}")
        except Exception as e:
            raise ValueError(
                f"FATAL [CORRUPTED LANDMARK DATE - {cohort_tag}]: Cột mốc landmark '{c}' hiện diện nhưng không thể chuyển đổi datetime hợp lệ: {e}"
            )
        parsed_landmark_dates[c] = s_dt

    if len(parsed_landmark_dates) > 1:
        c_names = list(parsed_landmark_dates.keys())
        first_c = c_names[0]
        first_s = parsed_landmark_dates[first_c]
        for other_c in c_names[1:]:
            other_s = parsed_landmark_dates[other_c]
            conflict_mask = (first_s != other_s) & first_s.notna() & other_s.notna()
            if conflict_mask.any():
                n_conf = int(conflict_mask.sum())
                raise ValueError(
                    f"FATAL [LANDMARK DATE CONFLICT - {cohort_tag}]: Phát hiện mâu thuẫn thời gian giữa hai cột mốc landmark: "
                    f"'{first_c}' và '{other_c}' tại {n_conf} lượt ghi! (Chống Temporal Leakage ẩn giấu qua cột giả)."
                )

    l_col = landmark_time_cols[0]
    landmark_dt = parsed_landmark_dates[l_col]

    for f in feature_names:
        for suffix in ["_date", "_timestamp", "_time", "_measured_time", "_visit_date"]:
            f_time_col = f"{f}{suffix}"
            if f_time_col in df.columns:
                try:
                    feature_dt = _parse_and_validate_clinical_dates(
                        df[f_time_col], f_time_col, f"TEMPORAL LEAKAGE AUDIT - {cohort_tag}"
                    )
                except Exception as e:
                    raise ValueError(
                        f"FATAL [TEMPORAL LEAKAGE AUDIT - {cohort_tag}]: Cột mốc đo đặc trưng '{f_time_col}' không thể chuyển đổi sang datetime hợp lệ: {e}"
                    )
                late_mask = feature_dt > landmark_dt
                n_late = int(late_mask.sum())
                if n_late > 0:
                    raise ValueError(
                        f"FATAL [TEMPORAL LEAKAGE AUDIT - {cohort_tag}]: Phát hiện {n_late} ca có đặc trưng '{f}' "
                        f"được ghi nhận sau mốc landmark ({f_time_col} > {l_col})!"
                    )

    # 4. Kiểm định trục thời gian sống còn (Chặn hoàn toàn NaN, Null, và nghịch thời gian)
    if "event" in df.columns:
        invalid_ev = ~df["event"].isin([0, 1])
        if invalid_ev.any():
            raise ValueError(
                f"FATAL [SURVIVAL AUDIT - {cohort_tag}]: Cột event chứa giá trị không hợp lệ (ngoài {{0, 1}}): {df.loc[invalid_ev, 'event'].unique()}!"
            )

    if "left_days" in df.columns:
        nan_l = int(df["left_days"].isna().sum())
        if nan_l > 0:
            raise ValueError(
                f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Trục left_days chứa {nan_l} giá trị NaN/thiếu dữ liệu!"
            )
        inf_l = int(np.isinf(df["left_days"]).sum())
        if inf_l > 0:
            raise ValueError(
                f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Trục left_days chứa {inf_l} giá trị Inf!"
            )
        neg_t = int((df["left_days"] < 0).sum())
        if neg_t > 0:
            raise ValueError(f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Phát hiện {neg_t} ca có left_days < 0 (nghịch thời gian)!")

    if "right_days" in df.columns:
        nan_r = int(df["right_days"].isna().sum())
        if nan_r > 0:
            raise ValueError(
                f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Trục right_days chứa {nan_r} giá trị NaN/thiếu dữ liệu!"
            )
        neg_inf_r = int(np.isneginf(df["right_days"]).sum())
        if neg_inf_r > 0:
            raise ValueError(
                f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Trục right_days chứa {neg_inf_r} giá trị -Inf!"
            )

    if "event" in df.columns and "right_days" in df.columns:
        bad_event = df["event"].eq(1) & ~np.isfinite(df["right_days"])
        if bad_event.any():
            raise ValueError(
                f"FATAL [SURVIVAL AUDIT - {cohort_tag}]: Phát hiện {bad_event.sum()} ca chuyển bệnh (event=1) nhưng right_days không hữu hạn (+Inf hoặc NaN)!"
            )

    if "left_days" in df.columns and "right_days" in df.columns:
        finite_mask = np.isfinite(df["right_days"]) & np.isfinite(df["left_days"])
        inv_int = int((df.loc[finite_mask, "right_days"] < df.loc[finite_mask, "left_days"]).sum())
        if inv_int > 0:
            raise ValueError(
                f"FATAL [TEMPORAL AUDIT - {cohort_tag}]: Phát hiện {inv_int} ca có right_days < left_days (khoảng sống còn không hợp lệ)!"
            )

    # [AUDIT PROTOCOL NOTE - NACC Interval-Censored Transitions vs Exact Events]:
    # Trong thiết kế đoàn hệ NACC UDS, các mốc khám diễn ra định kỳ (annual visits), biến cố chuyển bệnh sang Dementia
    # được phát hiện giữa hai mốc khám liên tiếp (interval-censored: left_days < right_days).
    # Đối với đoàn hệ thuần interval-censored này, bắt buộc right_days > left_days cho 100% ca event=1 (độ dài khoảng > 0).
    # (Lưu ý: Nếu một đoàn hệ khác trong tương lai sử dụng exact observed events, XGBoost AFT cho phép left == right).
    if "event" in df.columns and "left_days" in df.columns and "right_days" in df.columns:
        ev1_finite = df["event"].eq(1) & np.isfinite(df["right_days"]) & np.isfinite(df["left_days"])
        non_strict_ev1 = int((df.loc[ev1_finite, "right_days"] <= df.loc[ev1_finite, "left_days"]).sum())
        if non_strict_ev1 > 0:
            raise ValueError(
                f"FATAL [SURVIVAL AUDIT - {cohort_tag}]: Phát hiện {non_strict_ev1} ca chuyển bệnh (event=1) "
                f"có right_days <= left_days (khoảng quan sát sự kiện phải có độ dài dương: right_days > left_days)!"
            )

    return True

def verify_landmark_relative_survival_intervals(df, cohort_tag=""):
    """
    [METHODOLOGICAL AUDIT — Landmark-Relative Survival Intervals Invariant Verification]
    Xác minh nghiêm ngặt tính tương đối của trục thời gian và tập nguy cơ:
    1. Kiểm tra sự hiện diện của cột định danh NACCID. Thiếu NACCID -> Báo lỗi FATAL.
    2. Kiểm tra tập nguy cơ (At-Risk Set) và quy ước sống còn trên TOÀN BỘ các dòng trong df:
       - 100% lượt khám có event == 1 phải có right_days > 0 và hữu hạn (chuyển bệnh ở tương lai sau landmark).
       - 100% lượt khám có event == 0 phải có right_days == +Inf (kiểm duyệt phải).
    3. Với các bệnh nhân chỉ có 1 lượt khám (Single-visit Patient-Level cohort), ghi nhận trạng thái minh bạch.
    4. Bắt buộc có cột mốc thời gian (VISITDATE hoặc years_since_MCI) để xác định khoảng cách dt giữa các lần khám.
       - Kiểm tra tính duy nhất tuyệt đối của thời điểm khám (chặn đứng các lượt khám trùng ngày dt == 0).
       - Kiểm tra tính đơn điệu tăng nghiêm ngặt (chặn đứng dt <= 0 hoặc nghịch đảo thời gian).
    5. Xác minh tịnh tiến thời gian đa lượt khám:
       - left_days: Có tính chặn dưới tại 0: left_days(t_{k+1}) = max(0.0, left_days(t_k) - dt).
       - right_days (event == 1): right_days(t_{k+1}) = max(0.0, right_days(t_k) - dt).
    """
    if df is None or len(df) == 0:
        raise ValueError(f"FATAL [LANDMARK TIMING AUDIT - {cohort_tag}]: Dữ liệu rỗng (0 dòng), không thể thực hiện kiểm toán!")

    if "NACCID" not in df.columns:
        raise ValueError(
            f"FATAL [LANDMARK TIMING AUDIT - {cohort_tag}]: Dữ liệu thiếu cột định danh bắt buộc 'NACCID' để xác định danh tính bệnh nhân và kiểm toán chuỗi thời gian!"
        )
    if df["NACCID"].isna().any() or (df["NACCID"].astype(str).str.strip().isin(["", "nan", "None", "<NA>"])).any():
        raise ValueError(
            f"FATAL [LANDMARK TIMING AUDIT - {cohort_tag}]: NACCID chứa giá trị thiếu hoặc rỗng!"
        )
    df = df.copy()
    df["NACCID"] = df["NACCID"].astype(str).str.strip()

    # 1. Kiểm tra quy ước nhãn khoảng sống còn thuộc tập nguy cơ (Interval-Label At-Risk Consistency) trên TOÀN BỘ các dòng trong df:
    if not {"event", "right_days"}.issubset(df.columns):
        raise ValueError(
            f"FATAL [SURVIVAL AUDIT - {cohort_tag}]: Thiếu các cột survival bắt buộc ('event', 'right_days') để kiểm toán tập nguy cơ!"
        )

    bad_event = df["event"].eq(1) & ((df["right_days"] <= 0) | (~np.isfinite(df["right_days"])))
    if bad_event.any():
        raise ValueError(
            f"FATAL [RISK SET VIOLATION - {cohort_tag}]: Phát hiện {bad_event.sum()} lượt khám có event=1 "
            f"nhưng right_days <= 0 hoặc không hữu hạn (bệnh nhân đã chuyển sang dementia tại hoặc trước landmark)!"
        )

    bad_censor = df["event"].eq(0) & (~np.isposinf(df["right_days"]))
    if bad_censor.any():
        raise ValueError(
            f"FATAL [SURVIVAL AUDIT - {cohort_tag}]: Phát hiện {bad_censor.sum()} lượt khám của bệnh nhân không chuyển bệnh "
            f"(event=0) có right_days != +Inf!"
        )

    # [AUDIT FIX - Lỗi P1 có điều kiện: Nhất quán nhãn event theo bệnh nhân giữa các landmark]
    event_nunique = df.groupby("NACCID", dropna=False)["event"].nunique()
    if (event_nunique > 1).any():
        n_inconsistent = int((event_nunique > 1).sum())
        raise ValueError(
            f"FATAL [PATIENT EVENT INCONSISTENCY - {cohort_tag}]: Phát hiện {n_inconsistent} bệnh nhân "
            f"có nhãn 'event' thay đổi giữa các lần khám! Trong thiết kế cohort NACC, nhãn event "
            f"phản ánh biến cố chuyển bệnh trong toàn bộ thời gian theo dõi và phải nhất quán 100% giữa các landmark."
        )

    # [AUDIT FIX - Lỗi 1 & Lỗi 2: Thống nhất thứ tự ưu tiên canonical, kiểm tra xung đột mốc ngày, và phân biệt rõ Datetime vs Numeric]
    candidate_time_cols = ["VISITDATE", "landmark_date", "visit_date", "landmark_time", "t_landmark", "years_since_MCI"]
    available_time_cols = [c for c in candidate_time_cols if c in df.columns]
    if not available_time_cols:
        raise ValueError(
            f"FATAL [LANDMARK TIMING AUDIT - {cohort_tag}]: Dữ liệu thiếu cột mốc thời gian landmark bắt buộc "
            f"(cần một trong các cột: {candidate_time_cols}) để kiểm toán thời gian và xác định khoảng cách giữa các lần khám!"
        )

    # [AUDIT FIX - Điểm A & C2S-01: Fail-closed trên mọi cột ngày landmark hiện diện với bộ lọc chống nanosecond epoch 1970]
    parsed_landmark_dates = {}
    for c in available_time_cols:
        if c in ["VISITDATE", "landmark_date", "visit_date", "landmark_time"]:
            try:
                s_dt = _parse_and_validate_clinical_dates(df[c], c, f"CORRUPTED LANDMARK DATE - {cohort_tag}")
            except Exception as e:
                raise ValueError(
                    f"FATAL [CORRUPTED LANDMARK DATE - {cohort_tag}]: Cột mốc landmark '{c}' hiện diện nhưng không thể chuyển đổi datetime hợp lệ: {e}"
                )
            parsed_landmark_dates[c] = s_dt

    if len(parsed_landmark_dates) > 1:
        c_names = list(parsed_landmark_dates.keys())
        first_c = c_names[0]
        first_s = parsed_landmark_dates[first_c]
        for other_c in c_names[1:]:
            other_s = parsed_landmark_dates[other_c]
            conflict_mask = (first_s != other_s) & first_s.notna() & other_s.notna()
            if conflict_mask.any():
                n_conf = int(conflict_mask.sum())
                raise ValueError(
                    f"FATAL [LANDMARK DATE CONFLICT - {cohort_tag}]: Phát hiện mâu thuẫn thời gian giữa hai cột mốc landmark: "
                    f"'{first_c}' và '{other_c}' tại {n_conf} lượt ghi! (Chống Temporal Leakage ẩn giấu qua cột giả)."
                )

    time_col = available_time_cols[0]

    multis = df.groupby("NACCID", dropna=False).filter(lambda g: len(g) > 1).copy()
    if len(multis) == 0:
        print(
            f"ℹ️ [LANDMARK TIMING AUDIT - {cohort_tag}]: Toàn bộ {len(df)} bệnh nhân chỉ có đúng 1 lượt khám "
            f"(Single-visit Patient-Level cohort) -> Đã xác thực tính nhất quán nhãn khoảng sống còn "
            f"(Interval-Label At-Risk Consistency: event=1 có right_days > 0, event=0 giữ +Inf; "
            f"chẩn đoán MCI tại từng lượt khám được bảo đảm bởi quy trình xây dựng cohort NACC nguồn); "
            f"Miễn trừ kiểm toán dịch chuyển chuỗi thời gian đa lượt (N/A - Single-Visit Invariant Verified)."
        )
        return True

    # 2. Kiểm định tính duy nhất tuyệt đối của thời điểm khám (Anti-Duplicate Visit Date Gate)
    dup_visits = multis.duplicated(subset=["NACCID", time_col], keep=False)
    if dup_visits.any():
        raise ValueError(
            f"FATAL [DUPLICATE LANDMARK VISIT DETECTED - {cohort_tag}]: Phát hiện {int(dup_visits.sum())} lượt khám bị trùng lặp thời gian "
            f"trên cùng bệnh nhân (NACCID, {time_col})! Mỗi mốc landmark bắt buộc phải có thời điểm duy nhất."
        )

    # [AUDIT FIX - Lỗi 2 & C2S-01: Phân biệt chính xác cột ngày lịch (Datetime) và cột số năm tương đối (Numeric)]
    is_numeric_years = pd.api.types.is_numeric_dtype(multis[time_col]) and time_col in ["years_since_MCI", "t_landmark"]
    if not is_numeric_years:
        try:
            multis["__dt_parsed"] = _parse_and_validate_clinical_dates(
                multis[time_col], time_col, f"LANDMARK TIMING AUDIT - {cohort_tag}"
            )
        except Exception as e:
            raise ValueError(f"FATAL [LANDMARK TIMING AUDIT - {cohort_tag}]: Cột '{time_col}' không thể chuyển đổi datetime hợp lệ: {e}")
        multis = multis.sort_values(["NACCID", "__dt_parsed"])
        dt_days = multis.groupby("NACCID")["__dt_parsed"].diff().dt.total_seconds() / 86400.0
    else:
        multis = multis.sort_values(["NACCID", time_col])
        dt_days = multis.groupby("NACCID")[time_col].diff() * DAYS_PER_YEAR

    # 3. Kiểm tra tính đơn điệu tăng nghiêm ngặt (Strict Monotonic Progression: dt > 0)
    non_pos_pairs = dt_days.notna() & (dt_days <= 0)
    if non_pos_pairs.any():
        raise ValueError(
            f"FATAL [NON-MONOTONIC TIME SEQUENCE - {cohort_tag}]: Phát hiện {int(non_pos_pairs.sum())} cặp lượt khám liên tiếp "
            f"có dt <= 0 (trùng ngày hoặc nghịch đảo thời gian) trên cùng một bệnh nhân!"
        )

    valid_pairs = dt_days.notna() & (dt_days > 0)
    if not valid_pairs.any():
        raise ValueError(
            f"FATAL [LANDMARK TIMING AUDIT - {cohort_tag}]: Dân số có {len(multis)} lượt khám của bệnh nhân đa lượt khám nhưng không tìm thấy cặp lượt khám kế tiếp hợp lệ với khoảng cách thời gian dt > 0!"
        )

    # 4. Kiểm tra left_days với lower-bound clipping tại 0
    if "left_days" not in multis.columns:
        raise ValueError(f"FATAL [LANDMARK TIMING AUDIT - {cohort_tag}]: Thiếu cột left_days trong dữ liệu!")

    prev_left = multis.groupby("NACCID")["left_days"].shift(1)[valid_pairs]
    curr_left = multis.loc[valid_pairs, "left_days"]
    expected_left = np.maximum(0.0, prev_left - dt_days[valid_pairs])
    diff_left = (curr_left - expected_left).abs()
    max_diff_left = float(diff_left.max())
    if max_diff_left > 1.0:
        raise ValueError(
            f"FATAL [LANDMARK TIMING ERROR - {cohort_tag}]: Trục left_days không được dịch chuyển tương đối theo landmark (có tính chặn dưới 0)! Sai số lớn nhất: {max_diff_left:.2f} ngày (ngưỡng cho phép: 1.0 ngày)."
        )

    # 5. Kiểm tra right_days cho nhóm chuyển bệnh (event == 1) trên các cặp khám kế tiếp
    prev_right = multis.groupby("NACCID")["right_days"].shift(1)[valid_pairs]
    curr_right = multis.loc[valid_pairs, "right_days"]
    ev1_pairs = multis.loc[valid_pairs, "event"].eq(1) & np.isfinite(prev_right) & np.isfinite(curr_right)
    n_ev1_pairs = int(ev1_pairs.sum())
    max_diff_right = 0.0
    if n_ev1_pairs > 0:
        expected_right = np.maximum(0.0, prev_right[ev1_pairs] - dt_days[valid_pairs][ev1_pairs])
        diff_right = (curr_right[ev1_pairs] - expected_right).abs()
        max_diff_right = float(diff_right.max())
        if max_diff_right > 1.0:
            raise ValueError(
                f"FATAL [LANDMARK TIMING ERROR - {cohort_tag}]: Trục right_days của nhóm chuyển bệnh (event=1) không được dịch chuyển tương đối theo landmark! Sai số lớn nhất: {max_diff_right:.2f} ngày."
            )

    n_pairs = int(valid_pairs.sum())
    n_clip0 = int((expected_left == 0).sum())
    print(
        f"🔒 [LANDMARK TIMING PASS - {cohort_tag}]: Đã xác thực toàn vẹn {len(df)} dòng dữ liệu (100% duy nhất, nhất quán nhãn khoảng sống còn Interval-Label At-Risk: event=1 có right_days > 0, event=0 giữ +Inf; chẩn đoán MCI tại từng buổi khám theo quy trình cohort NACC nguồn); "
        f"{n_pairs} cặp khám liên tiếp dịch chuyển chính xác (left_days max diff: {max_diff_left:.4f}d với {n_clip0} điểm chạm đáy 0; "
        f"right_days max diff: {max_diff_right:.4f}d trên {n_ev1_pairs} cặp event=1)."
    )
    return True

# ── 3. HÀM NẠP METADATA & DỰ BÁO SURVIVAL AFT CHẶT CHẼ ────────────────────────
def load_aft_metadata(meta_path, manifest_path=None):
    """
    Nạp metadata nghiêm ngặt: Tuyệt đối không fallback sang hằng số mặc định.
    Bắt buộc tệp phải tồn tại, khớp mã băm SHA-256 trong freeze manifest và có đầy đủ hyperparameters.
    """
    meta_path = Path(meta_path)
    if not meta_path.exists():
        raise FileNotFoundError(f"LỖI BẮT BUỘC (CRITICAL): Không tìm thấy tệp metadata tại: {meta_path}")
    verify_artifact_freeze_integrity(meta_path, manifest_path=manifest_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    params = meta.get("hyperparameters") or meta.get("best_hpo_params")
    if params is None:
        raise KeyError(f"Metadata tại {meta_path} thiếu trường 'hyperparameters'!")

    # [AUDIT FIX - Điểm C: Phân biệt rõ trường không tồn tại với trường tồn tại nhưng sai giá trị, cấm fallback khi locked_boosting_rounds sai]
    if "locked_boosting_rounds" in meta:
        rounds = meta["locked_boosting_rounds"]
        rounds_key = "locked_boosting_rounds"
    elif "optimal_rounds" in meta:
        rounds = meta["optimal_rounds"]
        rounds_key = "optimal_rounds"
    else:
        raise KeyError(f"Metadata tại {meta_path} thiếu cả 'locked_boosting_rounds' lẫn 'optimal_rounds'!")

    if rounds is None:
        raise KeyError(f"Metadata tại {meta_path} trường '{rounds_key}' có giá trị None!")

    dist = params.get("aft_loss_distribution")
    if dist is None:
        raise KeyError(f"Metadata tại {meta_path} thiếu 'aft_loss_distribution'!")

    scale = params.get("aft_loss_distribution_scale")
    if scale is None:
        raise KeyError(f"Metadata tại {meta_path} thiếu 'aft_loss_distribution_scale'!")

    # [AUDIT FIX - Lỗi 4: Kiểm tra nghiêm ngặt boosting rounds & scale (chặn boolean True/False và float lẻ 100.7)]
    if isinstance(rounds, bool) or not isinstance(rounds, (int, float, np.integer, np.floating)):
        raise ValueError(f"FATAL [AFT METADATA SCHEMA ERROR]: '{rounds_key}' phải là kiểu số nguyên dương (không chấp nhận bool/str): {rounds}")
    r_num = float(rounds)
    if not (np.isfinite(r_num) and r_num.is_integer() and r_num > 0):
        raise ValueError(
            f"FATAL [AFT METADATA SCHEMA ERROR]: '{rounds_key}' phải là số nguyên dương hữu hạn > 0, nhận được: {rounds}"
        )
    rounds = int(r_num)

    if isinstance(scale, bool) or not isinstance(scale, (int, float, np.integer, np.floating)):
        raise ValueError(f"FATAL [AFT METADATA ERROR]: 'aft_loss_distribution_scale' phải là kiểu số thực dương (không chấp nhận bool/str): {scale}")
    scale = float(scale)
    if not (np.isfinite(scale) and scale > 0.0):
        raise ValueError(f"Distribution scale phải là số thực hữu hạn > 0, nhận được: {scale}")

    dist_str = str(dist).strip().lower()
    if dist_str not in {"normal", "logistic", "extreme"}:
        raise ValueError(f"FATAL [AFT METADATA ERROR]: 'aft_loss_distribution' ('{dist}') không hợp lệ!")

    return rounds, dist_str, scale

def predict_aft_surv_at_t(model, dm, t_days, rounds, dist, scale):
    """
    Tính xác suất sống còn S(t) = P(T > t) từ mô hình XGBoost AFT.
    Kiểm tra chặt chẽ tính hợp lệ của phân phối và giá trị đầu vào.
    """
    # [AUDIT FIX - AFT Booster Config Integrity Gate]: Đối chiếu cấu hình AFT nội tại của Booster với metadata
    cfg_raw = model.save_config()
    cfg = json.loads(cfg_raw)
    learner_obj = cfg.get("learner", {}).get("objective", {})
    obj_name = learner_obj.get("name", "")
    if obj_name != "survival:aft":
        raise ValueError(f"LỖI TOÀN VẸN BOOSTER: Objective của Booster ('{obj_name}') không phải 'survival:aft'!")
    aft_params = learner_obj.get("aft_loss_param", {})
    booster_dist = aft_params.get("aft_loss_distribution")
    booster_scale = aft_params.get("aft_loss_distribution_scale")
    if not booster_dist or str(booster_dist).strip().lower() != str(dist).strip().lower():
        raise ValueError(
            f"LỖI BẤT ĐỒNG BỘ PHÂN PHỐI AFT: Phân phối trong metadata ('{dist}') "
            f"không khớp hoặc bị thiếu trong cấu hình nội tại của Booster ('{booster_dist}')!"
        )
    if booster_scale is None or not np.isfinite(float(booster_scale)) or abs(float(booster_scale) - float(scale)) > 1e-4:
        raise ValueError(
            f"LỖI BẤT ĐỒNG BỘ SCALE AFT: Scale trong metadata ({scale}) "
            f"không khớp hoặc bị thiếu trong cấu hình nội tại của Booster ({booster_scale})!"
        )
    # [AUDIT FIX - A04]: Kiểm tra t_days, scale, rounds (chặn triệt để bool, NaN, None và +Inf)
    if t_days is None or isinstance(t_days, bool) or not np.isfinite(t_days) or t_days <= 0:
        raise ValueError(f"FATAL [A04]: Thời gian t_days phải là số thực hữu hạn > 0, nhận được: {t_days}")
    if scale is None or isinstance(scale, bool) or not (np.isfinite(scale) and scale > 0.0):
        raise ValueError(f"Scale phải là số thực hữu hạn > 0, nhận được: {scale}")

    # [AUDIT FIX - Điểm B: Kiểm tra nghiêm ngặt rounds là số nguyên dương hữu hạn > 0 và không vượt quá số cây]
    if rounds is None or isinstance(rounds, bool):
        raise ValueError(f"FATAL [AFT PREDICT ERROR]: 'rounds' không được là None hoặc boolean: {rounds}")
    try:
        r_num = float(rounds)
    except (ValueError, TypeError) as e:
        raise ValueError(f"FATAL [AFT PREDICT ERROR]: 'rounds' không phải số hợp lệ: {rounds}") from e

    if not (np.isfinite(r_num) and r_num.is_integer() and r_num > 0):
        raise ValueError(f"FATAL [AFT PREDICT SCHEMA ERROR]: 'rounds' phải là số nguyên dương hữu hạn > 0 (chặn 0 và float), nhận được: {rounds}")
    rounds = int(r_num)

    num_trees = len(model.get_dump())
    if rounds > num_trees:
        raise ValueError(f"FATAL [AFT PREDICT ERROR]: Số vòng boosting ({rounds}) vượt quá số cây thực tế trong booster ({num_trees})!")

    pred_T = model.predict(dm, iteration_range=(0, int(rounds)))
    if not np.all(np.isfinite(pred_T)):
        raise ValueError("LỖI TOÁN HỌC: Giá trị dự báo pred_T chứa phần tử không hữu hạn (NaN hoặc Inf)!")
    if np.any(pred_T <= 0):
        raise ValueError("LỖI TOÁN HỌC: Giá trị dự báo pred_T chứa phần tử <= 0 (thời gian sống còn phải dương)!")

    eta = np.log(pred_T)
    q = (np.log(t_days) - eta) / scale

    if dist == "normal":
        surv = 1.0 - stats.norm.cdf(q)
    elif dist == "logistic":
        surv = 1.0 / (1.0 + np.exp(np.clip(q, -50, 50)))
    elif dist == "extreme":
        surv = np.exp(-np.exp(np.clip(q, -50, 50)))
    else:
        raise ValueError(f"Unsupported AFT distribution: '{dist}'. Expected one of ['normal', 'logistic', 'extreme'].")

    return np.clip(surv, 0.0, 1.0)

def safe_div(numerator, denominator, default=np.nan):
    """Tránh lỗi chia cho 0 trong các phân nhóm nhỏ, trả về NaN khi mẫu số bằng 0."""
    if denominator is None or denominator == 0 or np.isnan(denominator):
        return default
    return (float(numerator) / float(denominator)) * 100.0

# ── 4. HÀM ĐÁNH GIÁ CHUỖI HAI TẦNG CHẶT CHẼ (RIGOROUS CASCADED EVALUATION) ─────
# [METHODOLOGICAL NOTE — LEVEL OF ANALYSIS & COMPLETE-CASE EVALUATION UNDER RIGHT-CENSORING]
# 1. Level of Analysis: evaluate_cascaded_system() nhận đầu vào là DataFrame có thể
#    chứa nhiều lượt khám (visit-level rows) cho cùng một bệnh nhân hoặc First Landmark (patient-level).
#    Báo cáo ưu tiên First Landmark Patient-Level để bảo đảm tính độc lập (i.i.d.).
# 2. Right-Censoring & Complete-Case Evaluation tại 3 năm:
#    - Evaluable Cohort (60.0%): Bệnh nhân có kết cục rõ ràng (event <= 3y hoặc left_days >= 3y).
#    - Ambiguous Censored (40.0%): Bệnh nhân bị kiểm duyệt trước 3 năm mà chưa chuyển bệnh.
#    - RỦI RO THIÊN LỆCH CHỌN LỌC (SELECTION BIAS RISK): Các chỉ số nhị phân (Sens, Spec, PPV)
#      tính trên Complete-Case ngầm định Non-informative Censoring. Nếu bệnh nhân nặng hơn bỏ khám sớm
#      (Informative Censoring), complete-case metrics có thể mang selection bias.
#      Do đó, Mô hình Tầng 1 Survival AFT được sử dụng để xử lý toàn bộ survival distribution,
#      và các chỉ số Tầng 2 / End-to-End tại mốc 3 năm phải được báo cáo minh bạch kèm tỷ lệ evaluable/censored.
def evaluate_cascaded_system(name, df, pred_risk_3y, stage2_model, s2_feats, s2_th, etiology_map, threshold_risk=DEFAULT_RISK_TH, level="patient"):
    if threshold_risk is None or not np.isfinite(threshold_risk) or threshold_risk < 0.0 or threshold_risk > 1.0:
        raise ValueError(f"LỖI ĐẦU VÀO: threshold_risk không hợp lệ ({threshold_risk}). Phải là số hữu hạn nằm trong khoảng [0, 1]!")
    if s2_th is None or not np.isfinite(s2_th) or s2_th < 0.0 or s2_th > 1.0:
        raise ValueError(f"LỖI ĐẦU VÀO: Ngưỡng Tầng 2 s2_th không hợp lệ ({s2_th}). Phải là số hữu hạn nằm trong khoảng [0, 1]!")

    if df is None or len(df) == 0:
        raise ValueError(f"FATAL [EVALUATION ERROR - {name}]: Không được đánh giá cohort rỗng (DataFrame có 0 dòng)!")
    if pred_risk_3y is None or len(pred_risk_3y) != len(df):
        raise ValueError(
            f"FATAL [PREDICTION MISMATCH - {name}]: Kích thước mảng dự báo ({len(pred_risk_3y) if pred_risk_3y is not None else 0}) "
            f"không khớp kích thước cohort ({len(df) if df is not None else 0})!"
        )

    eval_df = df.copy()
    if "NACCID" not in eval_df.columns:
        raise ValueError(f"FATAL [PATIENT INTEGRITY GATE - {name}]: Dữ liệu thiếu cột định danh bắt buộc 'NACCID'!")
    if eval_df["NACCID"].isna().any():
        raise ValueError(f"FATAL [PATIENT INTEGRITY GATE - {name}]: NACCID chứa giá trị thiếu hoặc NaN!")
    # [AUDIT FIX - Whitespace Normalization]: Chuẩn hóa NACCID ngay lập tức trước khi kiểm tra trùng lặp
    eval_df["NACCID"] = eval_df["NACCID"].astype(str).str.strip()
    if (eval_df["NACCID"].isin(["", "nan", "None", "<NA>"])).any():
        raise ValueError(f"FATAL [PATIENT INTEGRITY GATE - {name}]: NACCID chứa giá trị rỗng sau khi chuẩn hóa khoảng trắng!")
    if level == "patient":
        if eval_df["NACCID"].duplicated().any():
            n_dups = int(eval_df["NACCID"].duplicated().sum())
            raise ValueError(
                f"FATAL [PATIENT INTEGRITY GATE - {name}]: Đánh giá patient-level yêu cầu mỗi NACCID là duy nhất, "
                f"nhưng phát hiện {n_dups} dòng bị lặp NACCID!"
            )
    # [AUDIT GATE: KIỂM TOÁN TÍNH SẴN SÀNG ĐẶC TRƯNG & CHỐNG LOOKAHEAD LEAKAGE TẠI LANDMARK]
    verify_temporal_feature_availability(eval_df, s2_feats, cohort_tag=name)
    verify_landmark_relative_survival_intervals(eval_df, cohort_tag=name)
    pred_risk_3y = np.asarray(pred_risk_3y, dtype=float)
    # [AUDIT FIX - Vấn đề 3: Kiểm tra nghiêm ngặt 1D vector và độ dài khớp chính xác số dòng]
    if pred_risk_3y.ndim != 1 or len(pred_risk_3y) != len(eval_df):
        raise ValueError(
            f"LỖI ĐẦU VÀO [SHAPE MISMATCH - {name}]: pred_risk_3y phải là vector 1D có độ dài bằng số dòng của dữ liệu ({len(eval_df)}), "
            f"nhưng nhận được shape={pred_risk_3y.shape}! Nghiêm cấm broadcasting giá trị đơn lẻ."
        )
    if not np.all(np.isfinite(pred_risk_3y)):
        raise ValueError("LỖI ĐẦU VÀO: pred_risk_3y chứa giá trị không hợp lệ (NaN hoặc Inf)!")
    if np.any((pred_risk_3y < 0.0) | (pred_risk_3y > 1.0)):
        raise ValueError("LỖI ĐẦU VÀO: pred_risk_3y nằm ngoài khoảng xác suất hợp lệ [0, 1]!")
    eval_df["pred_risk_3y"] = pred_risk_3y
    eval_df["stage1_high_risk"] = eval_df["pred_risk_3y"] >= threshold_risk

    n_total = len(eval_df)
    n_high  = int(eval_df["stage1_high_risk"].sum())
    pct_high = safe_div(n_high, n_total, default=0.0)

    # 1. XÁC ĐỊNH GROUND TRUTH VÀ BÓC TÁCH KIỂM DUYỆT TẠI MỐC 3 NĂM
    known_event = (eval_df["event"] == 1) & (eval_df["right_days"] <= T_3Y)
    known_surv  = (eval_df["left_days"] >= T_3Y)
    known_mask  = known_event | known_surv
    ambiguous   = ~known_mask

    n_known = int(known_mask.sum())
    n_ambig = int(ambiguous.sum())
    n_ambig_in_high = int((eval_df["stage1_high_risk"] & ambiguous).sum())
    evaluable_rate_pct = safe_div(n_known, n_total, default=0.0)
    censored_ambig_pct = safe_div(n_ambig, n_total, default=0.0)

    # Đánh giá hiệu năng Tầng 1 trên tập bệnh nhân rõ nhãn chuyển bệnh / sống còn tại 3 năm (Evaluable Cohort)
    known_df = eval_df[known_mask].copy()
    known_df["is_event"] = known_event[known_mask].astype(int)

    tp1 = int(((known_df["stage1_high_risk"] == 1) & (known_df["is_event"] == 1)).sum())
    fp1 = int(((known_df["stage1_high_risk"] == 1) & (known_df["is_event"] == 0)).sum())
    tn1 = int(((known_df["stage1_high_risk"] == 0) & (known_df["is_event"] == 0)).sum())
    fn1 = int(((known_df["stage1_high_risk"] == 0) & (known_df["is_event"] == 1)).sum())

    sens1 = safe_div(tp1, tp1 + fn1)
    spec1 = safe_div(tn1, tn1 + fp1)
    ppv1  = safe_div(tp1, tp1 + fp1)
    npv1  = safe_div(tn1, tn1 + fn1)
    bal_acc1 = (sens1 + spec1) / 2.0 if not (np.isnan(sens1) or np.isnan(spec1)) else np.nan

    # Chuẩn bị Ground Truth căn nguyên cho toàn bộ mẫu với kiểm tra schema nghiêm ngặt (Issue 1)
    # [AUDIT FIX - E02]: Chuẩn hóa tuyệt đối NACCID thành chuỗi string khi tra cứu bản đồ nhãn căn nguyên
    mapped_series = eval_df["NACCID"].astype(str).map(etiology_map)
    valid_labels_mask = mapped_series.notna()
    if valid_labels_mask.any():
        non_null_vals = mapped_series[valid_labels_mask]
        try:
            numeric_vals = pd.to_numeric(non_null_vals, errors="raise")
        except Exception as e:
            raise ValueError(
                f"FATAL [ETIOLOGY SCHEMA ERROR - {name}]: Nhãn trong etiology_map không thể chuyển đổi thành số nhị phân: {e}"
            )
        if not np.all(np.isin(numeric_vals.values, [0, 1])):
            invalid_unique = [v for v in numeric_vals.unique() if v not in [0, 1]]
            raise ValueError(
                f"FATAL [ETIOLOGY SCHEMA ERROR - {name}]: Nhãn căn nguyên chứa giá trị ngoài {{0, 1}}: {invalid_unique}"
            )
        eval_df["true_is_AD"] = pd.Series(index=eval_df.index, dtype=float)
        eval_df.loc[valid_labels_mask, "true_is_AD"] = numeric_vals.astype(int).astype(float)
    else:
        eval_df["true_is_AD"] = np.nan
    eval_df["true_conv_3y"] = known_event

    # [AUDIT FIX VẤN ĐỀ 3: KIỂM ĐỊNH COVERAGE VÀ BÁO CÁO MISSING LABELS CĂN NGUYÊN]
    n_conv_3y = int(known_event.sum())
    n_conv_3y_mapped = int((known_event & eval_df["true_is_AD"].notna()).sum())
    n_conv_3y_missing = n_conv_3y - n_conv_3y_mapped
    coverage_conv_3y_pct = safe_div(n_conv_3y_mapped, n_conv_3y, default=np.nan)

    all_conv_mask = (eval_df["event"] == 1)
    n_all_conv = int(all_conv_mask.sum())
    n_all_conv_mapped = int((all_conv_mask & eval_df["true_is_AD"].notna()).sum())
    n_all_conv_missing = n_all_conv - n_all_conv_mapped
    coverage_all_conv_pct = safe_div(n_all_conv_mapped, n_all_conv, default=np.nan)

    # [AUDIT FIX - Lỗi 3: Chặn hoàn toàn false pass độ nhạy End-to-End khi thiếu nhãn căn nguyên (Fail-Closed)]
    if n_conv_3y_missing > 0:
        raise ValueError(
            f"FATAL [INCOMPLETE ETIOLOGY GROUND TRUTH - {name}]: Phát hiện {n_conv_3y_missing}/{n_conv_3y} ca chuyển bệnh "
            f"trong 3 năm bị thiếu nhãn căn nguyên trong etiology_map (Coverage: {coverage_conv_3y_pct:.2f}% < 100.0%)! "
            f"Để đảm bảo độ tin cậy khoa học và tính toàn vẹn của chỉ số End-to-End AD Sensitivity trên toàn quần thể, "
            f"100% ca chuyển bệnh bắt buộc phải có nhãn căn nguyên xác định (0 hoặc 1) từ Single Source of Truth!"
        )

    eval_df["true_AD_3y"] = (eval_df["true_conv_3y"] == 1) & (eval_df["true_is_AD"] == 1.0)
    eval_df["true_NonAD_3y"] = (eval_df["true_conv_3y"] == 1) & (eval_df["true_is_AD"] == 0.0)

    total_true_conv_3y  = int(known_event.sum())
    total_true_ad_3y    = int(eval_df["true_AD_3y"].sum())
    missed_converters_stage1 = int((~eval_df["stage1_high_risk"] & eval_df["true_conv_3y"]).sum())
    missed_ad_stage1         = int((~eval_df["stage1_high_risk"] & eval_df["true_AD_3y"]).sum())

    high_risk_df = eval_df[eval_df["stage1_high_risk"]].copy()
    obs_conv_all = eval_df[(eval_df["event"] == 1) & eval_df["true_is_AD"].notna()].copy()
    n_obs_conv   = len(obs_conv_all)

    # Nạp mô hình 7 biến nếu có
    s_model, s_feats, s_th = load_stage2_parsimonious_model()

    models_to_eval = [("p21", stage2_model, s2_feats, s2_th)]
    if s_model is not None:
        models_to_eval.append(("p7", s_model, s_feats, s_th))

    # Chuan hoa ten evaluation_level khop voi verify_system_freeze.py
    eval_level_str = "First-Landmark Patient-Level" if level == "patient" else "Landmark Visit-Level"

    res = {
        "model_name": name,
        "evaluation_level": eval_level_str,
        "n_total": n_total,
        "n_known_status_3y": n_known,
        "n_ambiguous_censored": n_ambig,
        "n_ambiguous_in_high_risk": n_ambig_in_high,
        "n_high_risk": n_high,
        "pct_high_risk": round(pct_high, 2) if not np.isnan(pct_high) else None,
        # [AUDIT FIX VẤN ĐỀ 5: QUẦN THỂ ĐÁNH GIÁ VÀ KIỂM DUYỆT CÔNG KHAI]
        "evaluable_cohort_n": n_known,
        "evaluable_rate_pct": round(evaluable_rate_pct, 2) if not np.isnan(evaluable_rate_pct) else None,
        "censored_ambiguous_pct": round(censored_ambig_pct, 2) if not np.isnan(censored_ambig_pct) else None,
        # [AUDIT FIX VẤN ĐỀ 3: ĐỘ PHỦ VÀ THIẾU HỤT NHÃN CĂN NGUYÊN]
        "etiology_coverage_3y_pct": round(coverage_conv_3y_pct, 2) if not np.isnan(coverage_conv_3y_pct) else None,
        "n_missing_etiology_conv_3y": n_conv_3y_missing,
        "etiology_coverage_all_pct": round(coverage_all_conv_pct, 2) if not np.isnan(coverage_all_conv_pct) else None,
        "n_missing_etiology_all_conv": n_all_conv_missing,
        "censoring_methodology_note": (
            "Complete-case analysis on evaluable cohort with known 3-year outcome. "
            "Subjects censored prior to 3 years without event are ambiguous and excluded from binary Stage 1 metrics; "
            "metrics should be interpreted with caution regarding potential selection bias under informative censoring."
        ),
        "stage1_tp": tp1,
        "stage1_fp": fp1,
        "stage1_tn": tn1,
        "stage1_fn": fn1,
        "stage1_sensitivity": round(sens1, 2) if not np.isnan(sens1) else None,
        "stage1_specificity": round(spec1, 2) if not np.isnan(spec1) else None,
        "stage1_ppv": round(ppv1, 2) if not np.isnan(ppv1) else None,
        "stage1_npv": round(npv1, 2) if not np.isnan(npv1) else None,
        "stage1_bal_acc": round(bal_acc1, 2) if not np.isnan(bal_acc1) else None,
        "total_true_conv_3y": total_true_conv_3y,
        "total_true_ad_3y": total_true_ad_3y,
        "missed_converters_stage1": missed_converters_stage1,
        "missed_ad_stage1": missed_ad_stage1,
        "trad_s2_eval_converters_n": n_obs_conv,
    }

    for prefix, m, fts, th in models_to_eval:
        if th is None or not np.isfinite(th) or th < 0.0 or th > 1.0:
            raise ValueError(f"LỖI ĐẦU VÀO: Ngưỡng phân loại của mô hình '{prefix}' không hợp lệ: {th}. Phải là số thực hữu hạn trong khoảng [0.0, 1.0]!")
        # Mode 2: Cascaded Stage 2 trên nhóm High-Risk (Kiểm tra nghiêm ngặt tính hữu hạn và khoảng xác suất [0, 1])
        if len(high_risk_df) > 0:
            X_s2 = high_risk_df[fts].replace([np.inf, -np.inf], np.nan)
            dm_s2 = xgb.DMatrix(X_s2, feature_names=fts, missing=np.nan)
            prob_ad = np.asarray(m.predict(dm_s2), dtype=float)
            if len(prob_ad) != len(high_risk_df):
                raise ValueError(f"FATAL: Số lượng dự báo Stage 2 ({len(prob_ad)}) != ({len(high_risk_df)})!")
            if not np.all(np.isfinite(prob_ad)):
                raise ValueError(f"FATAL [STAGE 2 PREDICTION ERROR - {prefix}]: Xác suất dự báo chứa NaN hoặc Inf!")
            if np.any((prob_ad < 0.0) | (prob_ad > 1.0)):
                raise ValueError(f"FATAL [STAGE 2 PREDICTION ERROR - {prefix}]: Xác suất dự báo nằm ngoài khoảng [0, 1]!")
            high_risk_df[f"pred_prob_AD_{prefix}"] = prob_ad
            high_risk_df[f"pred_is_AD_{prefix}"]   = (prob_ad >= th).astype(int)

            eval_conv_3y = high_risk_df[(high_risk_df["event"] == 1) & (high_risk_df["right_days"] <= T_3Y) & high_risk_df["true_is_AD"].notna()].copy()
            n_conv_3y = len(eval_conv_3y)
            y_3y = eval_conv_3y["true_is_AD"].astype(int).values
            p_3y = eval_conv_3y[f"pred_is_AD_{prefix}"].values

            tp2 = int(((p_3y == 1) & (y_3y == 1)).sum())
            tn2 = int(((p_3y == 0) & (y_3y == 0)).sum())
            fp2 = int(((p_3y == 1) & (y_3y == 0)).sum())
            fn2 = int(((p_3y == 0) & (y_3y == 1)).sum())

            sens2 = safe_div(tp2, tp2 + fn2)
            spec2 = safe_div(tn2, tn2 + fp2)
            prec2 = safe_div(tp2, tp2 + fp2)
            acc2  = safe_div(tp2 + tn2, n_conv_3y)
            bal2  = (sens2 + spec2) / 2.0 if not (np.isnan(sens2) or np.isnan(spec2)) else np.nan

            # End-to-End Metrics
            high_risk_df["known_surv_3y"] = (high_risk_df["left_days"] >= T_3Y)
            fp_e2e_surv  = int(((high_risk_df[f"pred_is_AD_{prefix}"] == 1) & high_risk_df["known_surv_3y"]).sum())
            fp_e2e = fp_e2e_surv + fp2
            sens_e2e = safe_div(tp2, total_true_ad_3y)
            ppv_e2e  = safe_div(tp2, tp2 + fp_e2e)
        else:
            n_conv_3y = tp2 = tn2 = fp2 = fn2 = 0
            sens2 = spec2 = prec2 = acc2 = bal2 = ppv_e2e = np.nan
            sens_e2e = safe_div(0, total_true_ad_3y)
            fp_e2e = 0

        # Mode 1: Traditional Stage 2 trên toàn bộ observed converters (Kiểm tra nghiêm ngặt tính hữu hạn và khoảng [0, 1])
        if n_obs_conv > 0:
            y_obs = obs_conv_all["true_is_AD"].astype(int).values
            X_obs = obs_conv_all[fts].replace([np.inf, -np.inf], np.nan)
            dm_obs = xgb.DMatrix(X_obs, feature_names=fts, missing=np.nan)
            prob_obs = np.asarray(m.predict(dm_obs), dtype=float)
            if len(prob_obs) != n_obs_conv:
                raise ValueError(f"FATAL: Số lượng dự báo Stage 2 Mode 1 ({len(prob_obs)}) != ({n_obs_conv})!")
            if not np.all(np.isfinite(prob_obs)):
                raise ValueError(f"FATAL [STAGE 2 MODE 1 ERROR - {prefix}]: Xác suất dự báo chứa NaN hoặc Inf!")
            if np.any((prob_obs < 0.0) | (prob_obs > 1.0)):
                raise ValueError(f"FATAL [STAGE 2 MODE 1 ERROR - {prefix}]: Xác suất dự báo nằm ngoài khoảng [0, 1]!")
            pred_obs = (prob_obs >= th).astype(int)

            tp_obs = int(((pred_obs == 1) & (y_obs == 1)).sum())
            tn_obs = int(((pred_obs == 0) & (y_obs == 0)).sum())
            fp_obs = int(((pred_obs == 1) & (y_obs == 0)).sum())
            fn_obs = int(((pred_obs == 0) & (y_obs == 1)).sum())

            acc_obs  = safe_div(tp_obs + tn_obs, n_obs_conv)
            sens_obs = safe_div(tp_obs, tp_obs + fn_obs)
            spec_obs = safe_div(tn_obs, tn_obs + fp_obs)
            ppv_obs  = safe_div(tp_obs, tp_obs + fp_obs)
            bal_obs  = (sens_obs + spec_obs) / 2.0 if not (np.isnan(sens_obs) or np.isnan(spec_obs)) else np.nan
        else:
            acc_obs = sens_obs = spec_obs = ppv_obs = bal_obs = np.nan

        res[f"stage2_{prefix}_eval_converters_3y"] = n_conv_3y
        res[f"stage2_{prefix}_tp_ad"] = tp2
        res[f"stage2_{prefix}_tn_non"] = tn2
        res[f"stage2_{prefix}_fp_ad"] = fp2
        res[f"stage2_{prefix}_fn_non"] = fn2
        res[f"stage2_{prefix}_sens_ad"] = round(sens2, 2) if not np.isnan(sens2) else None
        res[f"stage2_{prefix}_spec_non"] = round(spec2, 2) if not np.isnan(spec2) else None
        res[f"stage2_{prefix}_prec_ad"] = round(prec2, 2) if not np.isnan(prec2) else None
        res[f"stage2_{prefix}_accuracy_3y"] = round(acc2, 2) if not np.isnan(acc2) else None
        res[f"stage2_{prefix}_bal_acc_3y"] = round(bal2, 2) if not np.isnan(bal2) else None
        res[f"e2e_{prefix}_ad_tp"] = tp2
        res[f"e2e_{prefix}_ad_fp"] = fp_e2e
        res[f"e2e_{prefix}_ad_sensitivity"] = round(sens_e2e, 2) if not np.isnan(sens_e2e) else None
        res[f"e2e_{prefix}_ad_ppv"] = round(ppv_e2e, 2) if not np.isnan(ppv_e2e) else None
        res[f"trad_s2_{prefix}_acc"] = round(acc_obs, 2) if not np.isnan(acc_obs) else None
        res[f"trad_s2_{prefix}_bal_acc"] = round(bal_obs, 2) if not np.isnan(bal_obs) else None
        res[f"trad_s2_{prefix}_sens_ad"] = round(sens_obs, 2) if not np.isnan(sens_obs) else None
        res[f"trad_s2_{prefix}_spec_non"] = round(spec_obs, 2) if not np.isnan(spec_obs) else None
        res[f"trad_s2_{prefix}_ppv"] = round(ppv_obs, 2) if not np.isnan(ppv_obs) else None

    # Backward compatibility aliases (trỏ về mô hình chính 21 biến)
    res["stage2_eval_converters_3y"] = res.get("stage2_p21_eval_converters_3y")
    res["stage2_tp_ad"] = res.get("stage2_p21_tp_ad")
    res["stage2_tn_non"] = res.get("stage2_p21_tn_non")
    res["stage2_fp_ad"] = res.get("stage2_p21_fp_ad")
    res["stage2_fn_non"] = res.get("stage2_p21_fn_non")
    res["stage2_accuracy_3y"] = res.get("stage2_p21_accuracy_3y")
    res["stage2_bal_acc_3y"] = res.get("stage2_p21_bal_acc_3y")
    res["stage2_sens_ad"] = res.get("stage2_p21_sens_ad")
    res["stage2_spec_non"] = res.get("stage2_p21_spec_non")
    res["stage2_prec_ad"] = res.get("stage2_p21_prec_ad")
    res["e2e_ad_tp"] = res.get("e2e_p21_ad_tp")
    res["e2e_ad_fp"] = res.get("e2e_p21_ad_fp")
    res["e2e_ad_sensitivity"] = res.get("e2e_p21_ad_sensitivity")
    res["e2e_ad_ppv"] = res.get("e2e_p21_ad_ppv")
    res["trad_s2_acc"] = res.get("trad_s2_p21_acc")
    res["trad_s2_sens_ad"] = res.get("trad_s2_p21_sens_ad")
    res["trad_s2_spec_non"] = res.get("trad_s2_p21_spec_non")
    res["trad_s2_ppv"] = res.get("trad_s2_p21_ppv")

    # Điền trường n_pred_ad và n_pred_non
    if "stage2_p21_tp_ad" in res and res["stage2_p21_tp_ad"] is not None:
        res["n_pred_ad"] = int((high_risk_df["pred_is_AD_p21"] == 1).sum()) if len(high_risk_df) > 0 and "pred_is_AD_p21" in high_risk_df else 0
        res["n_pred_non"] = int((high_risk_df["pred_is_AD_p21"] == 0).sum()) if len(high_risk_df) > 0 and "pred_is_AD_p21" in high_risk_df else 0
        res["pct_pred_ad"] = round(safe_div(res["n_pred_ad"], n_high, default=0.0), 2)

    return res


# ── 4B. HÀM CHUẨN HÓA DỮ LIỆU ĐẦU VÀO & SẮP XẾP THỜI GIAN THEO DATETIME ────────
def load_and_chronologically_sort_cohort_csv(path):
    """
    [AUDIT FIX - Date Type Defense & Nanosecond Epoch Prevention]:
    Nạp dữ liệu cohort, làm sạch khoảng trắng trong NACCID và sắp xếp theo thứ tự
    thời gian thực tế (datetime) thay vì chuỗi ký tự.
    Đặc biệt ép kiểu VISITDATE sang chuỗi trước khi parse và chuẩn hóa thành 'YYYY-MM-DD',
    loại trừ triệt để lỗi pandas hiểu nhầm số nguyên YYYYMMDD thành epoch nanoseconds (1970-01-01).
    """
    df = pd.read_csv(path, dtype={"NACCID": str, "VISITDATE": str})
    if "NACCID" not in df.columns:
        raise ValueError(f"FATAL [COHORT LOADER ERROR]: Tệp {path} thiếu cột bắt buộc 'NACCID'!")
    df["NACCID"] = df["NACCID"].astype(str).str.strip()
    if df["NACCID"].isna().any() or df["NACCID"].isin(["", "nan", "None", "<NA>"]).any():
        raise ValueError(f"FATAL [COHORT LOADER ERROR]: Tệp {path} chứa NACCID rỗng hoặc NaN!")
        
    if "VISITDATE" in df.columns:
        parsed_dt = _parse_and_validate_clinical_dates(df["VISITDATE"], "VISITDATE", f"COHORT LOADER ERROR ({path})")
        # Chuẩn hóa VISITDATE trong DataFrame thành định dạng ISO YYYY-MM-DD thống nhất
        df["VISITDATE"] = parsed_dt.dt.strftime("%Y-%m-%d")
        temp = df.copy()
        temp["__dt_visit"] = parsed_dt
        df = temp.sort_values(["NACCID", "__dt_visit"]).reset_index(drop=True).drop(columns=["__dt_visit"])
    else:
        df = df.sort_values("NACCID").reset_index(drop=True)
    return df

def extract_first_landmark_patient_cohort(df):
    """
    Trích xuất lượt khám Landmark đầu tiên cho từng bệnh nhân dựa trên thứ tự thời gian datetime thực tế.
    Chuẩn hóa khoảng trắng NACCID và kiểm định chống lỗi nanosecond epoch 1970 trên VISITDATE.
    """
    temp = df.copy()
    if "NACCID" not in temp.columns:
        raise ValueError("FATAL [FIRST LANDMARK ERROR]: Thiếu cột định danh 'NACCID'!")
    temp["NACCID"] = temp["NACCID"].astype(str).str.strip()
    if temp["NACCID"].isna().any() or temp["NACCID"].isin(["", "nan", "None", "<NA>"]).any():
        raise ValueError("FATAL [FIRST LANDMARK ERROR]: Cột 'NACCID' chứa giá trị rỗng hoặc NaN!")
    if "VISITDATE" in temp.columns:
        parsed_dt = _parse_and_validate_clinical_dates(temp["VISITDATE"], "VISITDATE", "FIRST LANDMARK ERROR")
        temp["VISITDATE"] = parsed_dt.dt.strftime("%Y-%m-%d")
        temp["__dt_visit"] = parsed_dt
        first_df = temp.sort_values(["NACCID", "__dt_visit"]).drop_duplicates("NACCID", keep="first").reset_index(drop=True)
        return first_df.drop(columns=["__dt_visit"])
    return temp.sort_values("NACCID").drop_duplicates("NACCID", keep="first").reset_index(drop=True)

# ── 5. THỰC THI CHUỖI TOÀN DIỆN CHO CẢ 3 MÔ HÌNH TRÊN TẬP VAL ĐỘC LẬP ────────
def run_all_models_cascaded(threshold_risk=DEFAULT_RISK_TH):
    print("=" * 125)
    print("🚀 BẮT ĐẦU ĐÁNH GIÁ CHUỖI HAI TẦNG (CASCADED TWO-STAGE) TRÊN TẬP KIỂM ĐỊNH ĐỘC LẬP")
    print(f"   • Mốc thời gian đánh giá Tầng 1: 3.0 năm ({T_3Y:.1f} ngày)")
    print(f"   • Ngưỡng phân loại High-Risk    : F(3y) >= {threshold_risk:.2f}")
    print(f"   • Khung đánh giá kép: Báo cáo cả First-Landmark Patient-Level (1,826 BN) và Landmark Visit-Level (4,108 lượt)")
    print(f"   • Khung đối sánh Tầng 2: Primary Model (21 biến) vs. Parsimonious Model (7 biến)")
    print(f"   • Quần thể đánh giá Tầng 2: Traditional (N=721) VÀ Cascaded High-Risk (N=324-334)")
    print("=" * 125)

    verify_all_cascaded_freeze_artifacts()
    stage2_model, s2_feats, s2_th, etiology_map = load_stage2_components()

    # --- 1. M0: Baseline Model ---
    val_base_df = load_and_chronologically_sort_cohort_csv(BASE_VAL_PATH)
    verify_artifact_freeze_integrity(OUT_DIR / "step18_val_predictions.csv")
    base_preds = pd.read_csv(OUT_DIR / "step18_val_predictions.csv", dtype={"NACCID": str})
    base_preds["NACCID"] = base_preds["NACCID"].astype(str).str.strip()
    merged_base = pd.merge(val_base_df, base_preds[["NACCID", "cum_inc_3y"]], on="NACCID", validate="1:1")
    # [AUDIT FIX: BẢO TOÀN DÂN SỐ KHI MERGE - CHỐNG MẤT BỆNH NHÂN ÂM THẦM]
    if len(merged_base) != len(val_base_df):
        raise ValueError(
            f"LỖI GHÉP DỮ LIỆU: val_base_df có {len(val_base_df)} ca nhưng merged_base chỉ có {len(merged_base)} ca! "
            f"Bị mất {len(val_base_df) - len(merged_base)} bệnh nhân do thiếu trong predictions."
        )
    if set(val_base_df["NACCID"]) != set(merged_base["NACCID"]):
        raise ValueError("LỖI: Mất NACCID khi ghép baseline predictions!")
    res_base = evaluate_cascaded_system(
        "M0: Baseline", merged_base, merged_base["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="patient"
    )

    # --- 2. M1: Static Landmark Model ---
    val_static_df = load_and_chronologically_sort_cohort_csv(STATIC_VAL_PATH)
    base_dates = dict(zip(val_base_df["NACCID"], _parse_and_validate_clinical_dates(val_base_df["VISITDATE"], "VISITDATE", "VAL BASELINE DATES")))
    val_static_df["years_since_MCI"] = (_parse_and_validate_clinical_dates(val_static_df["VISITDATE"], "VISITDATE", "VAL STATIC DATES") - val_static_df["NACCID"].map(base_dates)).dt.days / DAYS_PER_YEAR
    if val_static_df["years_since_MCI"].isna().any() or not np.all(np.isfinite(val_static_df["years_since_MCI"])):
        raise ValueError("LỖI DỮ LIỆU: Cột 'years_since_MCI' trong Static Landmark chứa NaN hoặc giá trị không hữu hạn!")

    static_feats = [
        'CDRSUM', 'COG_ZSCORE', 'ANIMALS', 'TRAILB', 'NACCNE4S',
        'NACCAGE', 'STROKE', 'RACE_White', 'NACCBMI', 'NACCMCIM',
        'EDUC', 'NACCHISP', 'RACE_Black', 'TRAILA', 'CVD',
        'years_since_MCI'
    ]
    static_model = xgb.Booster()
    verify_artifact_freeze_integrity(STATIC_DIR / "final_model_static_landmark_16feats.json")
    static_model.load_model(str(STATIC_DIR / "final_model_static_landmark_16feats.json"))
    # [AUDIT FIX - G01]: Xác minh feature_names trực tiếp từ Booster Static Landmark (VAL)
    if static_model.feature_names is None:
        raise ValueError("LỖI PROVENANCE [G01]: Mô hình Static Landmark không lưu trữ feature_names!")
    if list(static_model.feature_names) != list(static_feats):
        raise ValueError(
            f"LỖI PROVENANCE [G01]: Thứ tự đặc trưng trong Static Landmark Booster không khớp với static_feats!\n"
            f"Booster: {static_model.feature_names}\nCấu hình: {static_feats}"
        )
    st_meta_path = STATIC_DIR / "final_model_static_landmark_16feats_metadata.json"
    st_rounds, st_dist, st_scale = load_aft_metadata(st_meta_path)

    dm_st = xgb.DMatrix(val_static_df[static_feats].replace([np.inf, -np.inf], np.nan), feature_names=static_feats, missing=np.nan)
    surv_st_3y = predict_aft_surv_at_t(static_model, dm_st, T_3Y, st_rounds, dist=st_dist, scale=st_scale)
    val_static_df["cum_inc_3y"] = 1.0 - surv_st_3y

    res_static_visit = evaluate_cascaded_system(
        "M1: Static Landmark (Visits)", val_static_df, val_static_df["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="visit"
    )
    # Đánh giá cấp bệnh nhân tại lần khám mốc ban đầu (First-Landmark Patient-Level Evaluation)
    val_st_pat = extract_first_landmark_patient_cohort(val_static_df)
    res_static_pat = evaluate_cascaded_system(
        "M1: Static Landmark (Patients)", val_st_pat, val_st_pat["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="patient"
    )

    # --- 3. M2: Dynamic Landmark Model ---
    val_dyn_df = load_and_chronologically_sort_cohort_csv(DYN_VAL_PATH)
    dyn_model = xgb.Booster()
    verify_artifact_freeze_integrity(DYN_DIR / "final_model_dynamic_controlled_static_hyperparams.json")
    dyn_model.load_model(str(DYN_DIR / "final_model_dynamic_controlled_static_hyperparams.json"))
    # [AUDIT FIX - G01]: Xác minh feature_names trực tiếp từ Booster Dynamic Landmark (VAL)
    if dyn_model.feature_names is None:
        raise ValueError("LỖI PROVENANCE [G01]: Mô hình Dynamic Landmark không lưu trữ feature_names!")
    if list(dyn_model.feature_names) != list(static_feats):
        raise ValueError(
            f"LỖI PROVENANCE [G01]: Thứ tự đặc trưng trong Dynamic Landmark Booster không khớp với static_feats!\n"
            f"Booster: {dyn_model.feature_names}\nCấu hình: {static_feats}"
        )
    dyn_meta_path = DYN_DIR / "final_model_dynamic_controlled_static_hyperparams_metadata.json"
    dyn_rounds, dyn_dist, dyn_scale = load_aft_metadata(dyn_meta_path)

    # [AUDIT FIX VẤN ĐỀ 4: ĐỒNG BỘ VÀ XÁC THỰC PHÒNG VỆ ĐẶC TRƯNG DYNAMIC LANDMARK]
    with open(dyn_meta_path, "r", encoding="utf-8") as f_meta:
        dyn_meta_raw = json.load(f_meta)
    dyn_expected_feats = dyn_meta_raw.get("features") or dyn_meta_raw.get("feature_names")
    if dyn_expected_feats is None:
        raise KeyError(f"LỖI METADATA: {dyn_meta_path} thiếu trường 'features' hoặc 'feature_names'!")
    if dyn_expected_feats != static_feats:
        raise ValueError(
            f"LỖI BẤT ĐỒNG BỘ THỨ TỰ/DANH SÁCH ĐẶC TRƯNG: Đặc trưng của Dynamic Model ({dyn_expected_feats}) "
            f"không khớp chính xác theo thứ tự với static_feats ({static_feats})!"
        )

    if "years_since_MCI" not in val_dyn_df.columns:
        val_dyn_df["years_since_MCI"] = (
            _parse_and_validate_clinical_dates(val_dyn_df["VISITDATE"], "VISITDATE", "VAL DYNAMIC DATES") - val_dyn_df["NACCID"].map(base_dates)
        ).dt.days / DAYS_PER_YEAR
        if not val_dyn_df["years_since_MCI"].notna().all():
            raise ValueError("LỖI: 'years_since_MCI' tự tính cho Dynamic chứa NaN!")
    else:
        if val_dyn_df["years_since_MCI"].isna().any():
            raise ValueError("LỖI DỮ LIỆU: Cột 'years_since_MCI' trong dynamic_val_cogzscore.csv chứa giá trị NaN!")
        computed_dyn_years = (
            _parse_and_validate_clinical_dates(val_dyn_df["VISITDATE"], "VISITDATE", "VAL DYNAMIC DATES") - val_dyn_df["NACCID"].map(base_dates)
        ).dt.days / DAYS_PER_YEAR
        if computed_dyn_years.isna().any():
            raise ValueError("LỖI DỮ LIỆU: 'computed_dyn_years' chứa NaN (thiếu mốc ngày baseline)!")
        diff_series = (val_dyn_df["years_since_MCI"] - computed_dyn_years).abs()
        if not np.all(np.isfinite(diff_series)):
            raise ValueError("LỖI DỮ LIỆU: Chênh lệch 'years_since_MCI' chứa giá trị không hữu hạn!")
        max_dyn_diff = float(diff_series.max())
        if not np.isfinite(max_dyn_diff) or max_dyn_diff > 1e-4:
            raise ValueError(
                f"LỖI KHÔNG ĐỒNG BỘ ĐẶC TRƯNG: 'years_since_MCI' trong dynamic_val_cogzscore.csv "
                f"sai lệch so với mốc khám đầu ({max_dyn_diff:.6f} năm)!"
            )

    X_dyn = val_dyn_df[static_feats].replace([np.inf, -np.inf], np.nan)
    dm_dyn = xgb.DMatrix(X_dyn, feature_names=static_feats, missing=np.nan)
    surv_dyn_3y = predict_aft_surv_at_t(dyn_model, dm_dyn, T_3Y, dyn_rounds, dist=dyn_dist, scale=dyn_scale)
    val_dyn_df["cum_inc_3y"] = 1.0 - surv_dyn_3y

    res_dyn_visit = evaluate_cascaded_system(
        "M2: Dynamic Landmark (Visits)", val_dyn_df, val_dyn_df["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="visit"
    )
    # Đánh giá cấp bệnh nhân tại lần khám mốc ban đầu (First-Landmark Patient-Level Evaluation)
    val_dyn_pat = extract_first_landmark_patient_cohort(val_dyn_df)
    res_dyn_pat = evaluate_cascaded_system(
        "M2: Dynamic Landmark (Patients)", val_dyn_pat, val_dyn_pat["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="patient"
    )

    # [AUDIT FIX: ĐỒNG NHẤT TẬP BỆNH NHÂN VÀ THỜI ĐIỂM LANDMARK GIỮA CÁC MÔ HÌNH (VAL)]
    if not (set(val_base_df["NACCID"]) == set(val_st_pat["NACCID"]) == set(val_dyn_pat["NACCID"])):
        raise ValueError(
            "FATAL [COHORT MISMATCH]: Tập NACCID ở cấp độ bệnh nhân không đồng nhất giữa M0, M1, M2 trên VAL!"
        )
    val_base_dates = dict(zip(val_base_df["NACCID"], _parse_and_validate_clinical_dates(val_base_df["VISITDATE"], "VISITDATE", "VAL BASE ALIGN")))
    val_st_dates   = _parse_and_validate_clinical_dates(val_st_pat["VISITDATE"], "VISITDATE", "VAL STATIC ALIGN")
    val_dyn_dates  = _parse_and_validate_clinical_dates(val_dyn_pat["VISITDATE"], "VISITDATE", "VAL DYNAMIC ALIGN")
    val_mapped_dt  = val_st_pat["NACCID"].map(val_base_dates)
    st_date_sync   = (val_st_dates == val_mapped_dt).all()
    dyn_date_sync  = (val_dyn_dates == val_dyn_pat["NACCID"].map(val_base_dates)).all()
    dyn_years_zero = np.isclose(val_dyn_pat["years_since_MCI"].values, 0.0, atol=1e-5).all()
    if not (st_date_sync and dyn_date_sync and dyn_years_zero):
        raise ValueError(
            "FATAL [TEMPORAL MISALIGNMENT]: Thời điểm first-landmark của Static hoặc Dynamic không khớp với Baseline MCI visit trên VAL!"
        )
    print(f"  🔒 [TEMPORAL ALIGNMENT VERIFIED (VAL)]: 100% bệnh nhân ({len(val_base_df):,}) có First-Landmark trùng khớp tuyệt đối với Baseline MCI visit (t_L = 0.0 năm, delta = 0 ngày).")
    results = [res_base, res_static_pat, res_dyn_pat, res_static_visit, res_dyn_visit]
    summary_df = pd.DataFrame(results)

    print("\n" + "=" * 135)
    print("🏆 BẢNG TỔNG HỢP HIỆU NĂNG CHUỖI DỰ BÁO HAI TẦNG (CASCADED TWO-STAGE DUAL-MODEL BENCHMARK)")
    print("   • Tầng 1: Sàng lọc tiến triển sau 3 năm (F(3y) >= 0.50) | Đánh giá chặt chẽ trên nhóm rõ trạng thái")
    print("   • Tầng 2 Mode 1: Traditional Stage 2 trên toàn bộ Observed Converters (N=721)")
    print("   • Tầng 2 Mode 2: Cascaded Stage 2 trên nhóm High-Risk chuyển bệnh 3 năm (N=324-334)")
    print("   • Đánh đổi lâm sàng: Primary Model (21 biến) vs. Parsimonious Bedside Model (7 biến)")
    print("=" * 135)

    display_cols = [
        "model_name", "evaluation_level", "n_total", "evaluable_cohort_n", "evaluable_rate_pct", "n_high_risk",
        "stage1_sensitivity", "stage1_specificity", "stage1_ppv", "stage1_bal_acc",
        "trad_s2_eval_converters_n",
        "trad_s2_p21_acc", "trad_s2_p7_acc",
        "stage2_p21_eval_converters_3y",
        "stage2_p21_accuracy_3y", "stage2_p7_accuracy_3y",
        "stage2_p21_sens_ad", "stage2_p7_sens_ad",
        "stage2_p21_spec_non", "stage2_p7_spec_non",
        "e2e_p21_ad_sensitivity", "e2e_p7_ad_sensitivity",
        "e2e_p21_ad_ppv", "e2e_p7_ad_ppv"
    ]
    valid_display_cols = [c for c in display_cols if c in summary_df.columns]
    print(summary_df[valid_display_cols].to_string(index=False))
    print("=" * 135)

    # Xuất tệp Artifacts
    json_path = OUT_DIR / "cascaded_two_stage_evaluation_summary.json"
    csv_path  = OUT_DIR / "cascaded_two_stage_evaluation_summary.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    summary_df.to_csv(csv_path, index=False)
    print(f"\n💾 Đã lưu kết quả kiểm định chuỗi hai tầng:")
    print(f"   • JSON : {json_path}")
    print(f"   • CSV  : {csv_path}")

    # In phân tích chi tiết lâm sàng
    b = res_base
    sp = res_static_pat
    dp = res_dyn_pat
    print("\n" + "=" * 115)
    print("🩺 ĐÁNH GIÁ CHUYÊN MÔN Y KHOA & KỸ THUẬT HỆ THỐNG:")
    print("=" * 115)
    print(f"0. KIỂM ĐỊNH QUẦN THỂ ĐÁNH GIÁ & ĐỘ PHỦ CĂN NGUYÊN (AUDIT COVERAGE & CENSORING):")
    print(f"   • Quần thể rõ kết cục tại 3 năm (Evaluable Complete-Case Cohort): {b['evaluable_cohort_n']:,} / {b['n_total']:,} ca ({b['evaluable_rate_pct']}%)")
    print(f"   • Số ca kiểm duyệt mơ hồ trước 3 năm (Ambiguous Censored): {b['n_ambiguous_censored']:,} ca ({b['censored_ambiguous_pct']}%)")
    print(f"   • Độ phủ bản đồ căn nguyên (Etiology Ground Truth Coverage): 3-Year Converters = {b['etiology_coverage_3y_pct']}% (Missing: {b['n_missing_etiology_conv_3y']}) | All Converters = {b['etiology_coverage_all_pct']}% (Missing: {b['n_missing_etiology_all_conv']})")
    print(f"   • Lưu ý dịch tễ học: Các chỉ số nhị phân Stage 1 phản ánh trên nhóm hoàn tất theo dõi (Complete-Case); cần thận trọng với nguy cơ selection bias dưới informative censoring.")
    print("-" * 115)
    print(f"1. TẢI SÀNG LỌC & CỔNG NGUY CƠ CAO (STAGE 1 SCREENING LOAD):")
    print(f"   - Baseline M0: {b['n_high_risk']:,} ca ({b['pct_high_risk']}%) | Bắt được {b['stage1_tp']} / {b['total_true_conv_3y']} ca chuyển bệnh 3 năm (Sens: {b['stage1_sensitivity']}%, PPV: {b['stage1_ppv']}%)")
    print(f"   - Static M1  : {sp['n_high_risk']:,} ca ({sp['pct_high_risk']}%) | Bắt được {sp['stage1_tp']} / {sp['total_true_conv_3y']} ca chuyển bệnh 3 năm (Sens: {sp['stage1_sensitivity']}%, PPV: {sp['stage1_ppv']}%)")
    print(f"   - Dynamic M2 : {dp['n_high_risk']:,} ca ({dp['pct_high_risk']}%) | Bắt được {dp['stage1_tp']} / {dp['total_true_conv_3y']} ca chuyển bệnh 3 năm (Sens: {dp['stage1_sensitivity']}%, PPV: {dp['stage1_ppv']}%)")
    print(f"\n2. HIỆU NĂNG TẦNG 2 TRUYỀN THỐNG (TRADITIONAL MODE 1: N = {b['trad_s2_eval_converters_n']} OBSERVED CONVERTERS):")
    print(f"   - Primary 21-biến     : Accuracy = {b['trad_s2_p21_acc']}% | Bal Acc = {b['trad_s2_p21_bal_acc']}% | Sens AD = {b['trad_s2_p21_sens_ad']}% | Spec Non-AD = {b['trad_s2_p21_spec_non']}%")
    print(f"   - Parsimonious 7-biến : Accuracy = {b['trad_s2_p7_acc']}% | Bal Acc = {b['trad_s2_p7_bal_acc']}% | Sens AD = {b['trad_s2_p7_sens_ad']}% | Spec Non-AD = {b['trad_s2_p7_spec_non']}%")
    # [AUDIT FIX - G02]: Phòng vệ an toàn khi không có converter nào để đánh giá (n_obs_conv == 0)
    if (b.get("trad_s2_p21_acc") is not None and b.get("trad_s2_p7_acc") is not None and
            np.isfinite(b["trad_s2_p21_acc"]) and np.isfinite(b["trad_s2_p7_acc"])):
        acc_diff_str = f"{b['trad_s2_p21_acc'] - b['trad_s2_p7_acc']:.2f}%"
    else:
        acc_diff_str = "N/A"
    print(f"   -> Kết luận Trade-off: Giảm 66.7% số biến (21 -> 7) chỉ giảm {acc_diff_str} Accuracy!")
    print(f"\n3. HIỆU NĂNG TẦNG 2 CHUỖI (CASCADED MODE 2: TRÊN NHÓM HIGH-RISK CHUYỂN BỆNH):")
    print(f"   - M0 Baseline: Evaluable = {b['stage2_p21_eval_converters_3y']} ca")
    print(f"     * Primary 21-biến     : Accuracy = {b['stage2_p21_accuracy_3y']}% | Bal Acc = {b['stage2_p21_bal_acc_3y']}% | Sens AD = {b['stage2_p21_sens_ad']}% | Spec Non-AD = {b['stage2_p21_spec_non']}%")
    print(f"     * Parsimonious 7-biến : Accuracy = {b['stage2_p7_accuracy_3y']}% | Bal Acc = {b['stage2_p7_bal_acc_3y']}% | Sens AD = {b['stage2_p7_sens_ad']}% | Spec Non-AD = {b['stage2_p7_spec_non']}%")
    print(f"   - M1 Static  : Evaluable = {sp['stage2_p21_eval_converters_3y']} ca")
    print(f"     * Primary 21-biến     : Accuracy = {sp['stage2_p21_accuracy_3y']}% | Bal Acc = {sp['stage2_p21_bal_acc_3y']}% | Sens AD = {sp['stage2_p21_sens_ad']}% | Spec Non-AD = {sp['stage2_p21_spec_non']}%")
    print(f"     * Parsimonious 7-biến : Accuracy = {sp['stage2_p7_accuracy_3y']}% | Bal Acc = {sp['stage2_p7_bal_acc_3y']}% | Sens AD = {sp['stage2_p7_sens_ad']}% | Spec Non-AD = {sp['stage2_p7_spec_non']}%")
    print(f"   - M2 Dynamic : Evaluable = {dp['stage2_p21_eval_converters_3y']} ca")
    print(f"     * Primary 21-biến     : Accuracy = {dp['stage2_p21_accuracy_3y']}% | Bal Acc = {dp['stage2_p21_bal_acc_3y']}% | Sens AD = {dp['stage2_p21_sens_ad']}% | Spec Non-AD = {dp['stage2_p21_spec_non']}%")
    print(f"     * Parsimonious 7-biến : Accuracy = {dp['stage2_p7_accuracy_3y']}% | Bal Acc = {dp['stage2_p7_bal_acc_3y']}% | Sens AD = {dp['stage2_p7_sens_ad']}% | Spec Non-AD = {dp['stage2_p7_spec_non']}%")
    print("=" * 115)

    return summary_df


# ── 6. THỰC THI CHUỖI TOÀN DIỆN TRÊN TẬP HELD-OUT TEST ĐỘC LẬP (TEST END-TO-END) ─
def run_all_models_cascaded_test(threshold_risk=DEFAULT_RISK_TH):
    """
    [AUDIT FIX VẤN ĐỀ 3.C: ĐÁNH GIÁ TEST END-TO-END CHO TOÀN BỘ CHUỖI CASCADED]
    Đánh giá độc lập trên tập Held-out TEST (1,827 bệnh nhân / 4,045 lượt khám)
    cho cả 3 mô hình (Baseline M0, Static Landmark M1, Dynamic Landmark M2).
    Tuyệt đối không dùng TEST để tinh chỉnh mô hình hay ngưỡng.
    """
    print("=" * 125)
    print("🔬 BẮT ĐẦU ĐÁNH GIÁ CHUỖI HAI TẦNG (CASCADED TWO-STAGE) TRÊN TẬP HELD-OUT TEST")
    print(f"   • Mốc thời gian đánh giá Tầng 1: 3.0 năm ({T_3Y:.1f} ngày)")
    print(f"   • Ngưỡng phân loại High-Risk    : F(3y) >= {threshold_risk:.2f}")
    print("=" * 125)

    verify_all_cascaded_freeze_artifacts()
    stage2_model, s2_feats, s2_th, etiology_map = load_stage2_components()

    # --- 1. M0: Baseline Model on TEST ---
    if not BASE_TEST_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp test baseline tại {BASE_TEST_PATH}")
    test_base_df = load_and_chronologically_sort_cohort_csv(BASE_TEST_PATH)
    
    base_model_file = OUT_DIR / "final_model_top15_step17.json"
    base_meta_file  = OUT_DIR / "final_model_metadata_step17.json"
    if not base_model_file.exists():
        raise FileNotFoundError(f"Thiếu mô hình {base_model_file}")
    if not base_meta_file.exists():
        raise FileNotFoundError(f"Thiếu metadata {base_meta_file}")
    verify_artifact_freeze_integrity(base_model_file)
    verify_artifact_freeze_integrity(base_meta_file)
    
    with open(base_meta_file, "r", encoding="utf-8") as f_bmeta:
        bmeta = json.load(f_bmeta)
    base_feats = bmeta["features"]
    # [AUDIT FIX - Điểm B: Kiểm tra nghiêm ngặt số vòng boosting Baseline M0 trước khi ép kiểu]
    raw_b_rounds = bmeta["boosting_rounds_selection_rule"]["final_num_boost_round"]
    try:
        r_num = float(raw_b_rounds)
    except (ValueError, TypeError) as e:
        raise ValueError(f"FATAL [M0 METADATA ERROR]: 'final_num_boost_round' không phải số hợp lệ: {raw_b_rounds}") from e
    if not (np.isfinite(r_num) and r_num.is_integer() and r_num > 0):
        raise ValueError(f"FATAL [M0 METADATA SCHEMA ERROR]: 'final_num_boost_round' phải là số nguyên dương hữu hạn > 0, nhận được: {raw_b_rounds}")
    base_rounds = int(r_num)
    base_dist   = str(bmeta["hyperparameters"]["aft_loss_distribution"])
    base_scale  = float(bmeta["hyperparameters"]["aft_loss_distribution_scale"])
    
    base_bst = xgb.Booster()
    base_bst.load_model(str(base_model_file))
    # [AUDIT FIX - G01]: Xác minh feature_names trực tiếp từ Booster Baseline M0 (TEST)
    if base_bst.feature_names is None:
        raise ValueError(f"LỖI PROVENANCE [G01]: Mô hình {base_model_file.name} không lưu trữ feature_names!")
    if list(base_bst.feature_names) != list(base_feats):
        raise ValueError(
            f"LỖI PROVENANCE [G01]: Thứ tự đặc trưng trong {base_model_file.name} không khớp với base_feats!\n"
            f"Booster: {base_bst.feature_names}\nMetadata: {base_feats}"
        )
    dm_b_test = xgb.DMatrix(test_base_df[base_feats].replace([np.inf, -np.inf], np.nan), feature_names=base_feats, missing=np.nan)
    surv_b_test = predict_aft_surv_at_t(base_bst, dm_b_test, T_3Y, base_rounds, dist=base_dist, scale=base_scale)
    test_base_df["cum_inc_3y"] = 1.0 - surv_b_test
    
    res_base_test = evaluate_cascaded_system(
        "M0: Baseline (TEST)", test_base_df, test_base_df["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="patient"
    )

    # --- 2. M1: Static Landmark Model on TEST ---
    if not STATIC_TEST_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp test static tại {STATIC_TEST_PATH}")
    test_static_df = load_and_chronologically_sort_cohort_csv(STATIC_TEST_PATH)
    base_dates_test = dict(zip(test_base_df["NACCID"], _parse_and_validate_clinical_dates(test_base_df["VISITDATE"], "VISITDATE", "TEST BASELINE DATES")))
    test_static_df["years_since_MCI"] = (_parse_and_validate_clinical_dates(test_static_df["VISITDATE"], "VISITDATE", "TEST STATIC DATES") - test_static_df["NACCID"].map(base_dates_test)).dt.days / DAYS_PER_YEAR
    if test_static_df["years_since_MCI"].isna().any() or not np.all(np.isfinite(test_static_df["years_since_MCI"])):
        raise ValueError("LỖI DỮ LIỆU TEST: 'years_since_MCI' trong Static Landmark TEST chứa NaN!")

    static_feats = [
        'CDRSUM', 'COG_ZSCORE', 'ANIMALS', 'TRAILB', 'NACCNE4S',
        'NACCAGE', 'STROKE', 'RACE_White', 'NACCBMI', 'NACCMCIM',
        'EDUC', 'NACCHISP', 'RACE_Black', 'TRAILA', 'CVD',
        'years_since_MCI'
    ]
    static_model = xgb.Booster()
    verify_artifact_freeze_integrity(STATIC_DIR / "final_model_static_landmark_16feats.json")
    static_model.load_model(str(STATIC_DIR / "final_model_static_landmark_16feats.json"))
    # [AUDIT FIX - G01]: Xác minh feature_names trực tiếp từ Booster Static Landmark (TEST)
    if static_model.feature_names is None:
        raise ValueError("LỖI PROVENANCE [G01]: Mô hình Static Landmark (TEST) không lưu trữ feature_names!")
    if list(static_model.feature_names) != list(static_feats):
        raise ValueError(
            f"LỖI PROVENANCE [G01]: Thứ tự đặc trưng trong Static Landmark Booster không khớp với static_feats!\n"
            f"Booster: {static_model.feature_names}\nCấu hình: {static_feats}"
        )
    st_meta_path = STATIC_DIR / "final_model_static_landmark_16feats_metadata.json"
    st_rounds, st_dist, st_scale = load_aft_metadata(st_meta_path)

    dm_st_test = xgb.DMatrix(test_static_df[static_feats].replace([np.inf, -np.inf], np.nan), feature_names=static_feats, missing=np.nan)
    surv_st_test = predict_aft_surv_at_t(static_model, dm_st_test, T_3Y, st_rounds, dist=st_dist, scale=st_scale)
    test_static_df["cum_inc_3y"] = 1.0 - surv_st_test

    res_static_test_v = evaluate_cascaded_system(
        "M1: Static Landmark (TEST Visits)", test_static_df, test_static_df["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="visit"
    )
    test_st_pat = extract_first_landmark_patient_cohort(test_static_df)
    res_static_test_p = evaluate_cascaded_system(
        "M1: Static Landmark (TEST Patients)", test_st_pat, test_st_pat["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="patient"
    )

    # --- 3. M2: Dynamic Landmark Model on TEST ---
    if not DYN_TEST_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp test dynamic tại {DYN_TEST_PATH}")
    test_dyn_df = load_and_chronologically_sort_cohort_csv(DYN_TEST_PATH)
    dyn_model = xgb.Booster()
    verify_artifact_freeze_integrity(DYN_DIR / "final_model_dynamic_controlled_static_hyperparams.json")
    dyn_model.load_model(str(DYN_DIR / "final_model_dynamic_controlled_static_hyperparams.json"))
    # [AUDIT FIX - G01]: Xác minh feature_names trực tiếp từ Booster Dynamic Landmark (TEST)
    if dyn_model.feature_names is None:
        raise ValueError("LỖI PROVENANCE [G01]: Mô hình Dynamic Landmark (TEST) không lưu trữ feature_names!")
    if list(dyn_model.feature_names) != list(static_feats):
        raise ValueError(
            f"LỖI PROVENANCE [G01]: Thứ tự đặc trưng trong Dynamic Landmark Booster không khớp với static_feats!\n"
            f"Booster: {dyn_model.feature_names}\nCấu hình: {static_feats}"
        )
    dyn_meta_path = DYN_DIR / "final_model_dynamic_controlled_static_hyperparams_metadata.json"
    dyn_rounds, dyn_dist, dyn_scale = load_aft_metadata(dyn_meta_path)

    with open(dyn_meta_path, "r", encoding="utf-8") as f_meta:
        dyn_meta_raw = json.load(f_meta)
    dyn_expected_feats = dyn_meta_raw.get("features") or dyn_meta_raw.get("feature_names")
    if dyn_expected_feats is None:
        raise KeyError(f"LỖI METADATA: {dyn_meta_path} thiếu trường 'features' hoặc 'feature_names'!")
    if dyn_expected_feats != static_feats:
        raise ValueError(
            f"LỖI BẤT ĐỒNG BỘ THỨ TỰ/DANH SÁCH ĐẶC TRƯNG: Đặc trưng của Dynamic Model không khớp với static_feats!"
        )

    if "years_since_MCI" not in test_dyn_df.columns:
        test_dyn_df["years_since_MCI"] = (
            _parse_and_validate_clinical_dates(test_dyn_df["VISITDATE"], "VISITDATE", "TEST DYNAMIC DATES") - test_dyn_df["NACCID"].map(base_dates_test)
        ).dt.days / DAYS_PER_YEAR
        if not test_dyn_df["years_since_MCI"].notna().all():
            raise ValueError("LỖI: 'years_since_MCI' tự tính cho Dynamic TEST chứa NaN!")
    else:
        if test_dyn_df["years_since_MCI"].isna().any():
            raise ValueError("LỖI DỮ LIỆU TEST: Cột 'years_since_MCI' trong dynamic_test chứa giá trị NaN!")
        computed_dyn_years_test = (
            _parse_and_validate_clinical_dates(test_dyn_df["VISITDATE"], "VISITDATE", "TEST DYNAMIC DATES") - test_dyn_df["NACCID"].map(base_dates_test)
        ).dt.days / DAYS_PER_YEAR
        diff_series_test = (test_dyn_df["years_since_MCI"] - computed_dyn_years_test).abs()
        if not np.all(np.isfinite(diff_series_test)):
            raise ValueError("LỖI DỮ LIỆU TEST: Chênh lệch 'years_since_MCI' chứa giá trị không hữu hạn!")
        max_dyn_diff_test = float(diff_series_test.max())
        if not np.isfinite(max_dyn_diff_test) or max_dyn_diff_test > 1e-4:
            raise ValueError(
                f"LỖI KHÔNG ĐỒNG BỘ: 'years_since_MCI' trong Dynamic TEST sai lệch ({max_dyn_diff_test:.6f} năm)!"
            )

    X_dyn_test = test_dyn_df[static_feats].replace([np.inf, -np.inf], np.nan)
    dm_dyn_test = xgb.DMatrix(X_dyn_test, feature_names=static_feats, missing=np.nan)
    surv_dyn_test = predict_aft_surv_at_t(dyn_model, dm_dyn_test, T_3Y, dyn_rounds, dist=dyn_dist, scale=dyn_scale)
    test_dyn_df["cum_inc_3y"] = 1.0 - surv_dyn_test

    res_dyn_test_v = evaluate_cascaded_system(
        "M2: Dynamic Landmark (TEST Visits)", test_dyn_df, test_dyn_df["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="visit"
    )
    test_dyn_pat = extract_first_landmark_patient_cohort(test_dyn_df)
    res_dyn_test_p = evaluate_cascaded_system(
        "M2: Dynamic Landmark (TEST Patients)", test_dyn_pat, test_dyn_pat["cum_inc_3y"].values,
        stage2_model, s2_feats, s2_th, etiology_map, threshold_risk, level="patient"
    )

    # [AUDIT FIX: ĐỒNG NHẤT TẬP BỆNH NHÂN VÀ THỜI ĐIỂM LANDMARK GIỮA CÁC MÔ HÌNH (TEST)]
    if not (set(test_base_df["NACCID"]) == set(test_st_pat["NACCID"]) == set(test_dyn_pat["NACCID"])):
        raise ValueError(
            "FATAL [COHORT MISMATCH]: Tập NACCID ở cấp độ bệnh nhân không đồng nhất giữa M0, M1, M2 trên TEST!"
        )
    test_base_dates = dict(zip(test_base_df["NACCID"], _parse_and_validate_clinical_dates(test_base_df["VISITDATE"], "VISITDATE", "TEST BASE ALIGN")))
    test_st_dates   = _parse_and_validate_clinical_dates(test_st_pat["VISITDATE"], "VISITDATE", "TEST STATIC ALIGN")
    test_dyn_dates  = _parse_and_validate_clinical_dates(test_dyn_pat["VISITDATE"], "VISITDATE", "TEST DYNAMIC ALIGN")
    test_mapped_dt  = test_st_pat["NACCID"].map(test_base_dates)
    st_test_date_sync   = (test_st_dates == test_mapped_dt).all()
    dyn_test_date_sync  = (test_dyn_dates == test_dyn_pat["NACCID"].map(test_base_dates)).all()
    dyn_test_years_zero = np.isclose(test_dyn_pat["years_since_MCI"].values, 0.0, atol=1e-5).all()
    if not (st_test_date_sync and dyn_test_date_sync and dyn_test_years_zero):
        raise ValueError(
            "FATAL [TEMPORAL MISALIGNMENT]: Thời điểm first-landmark của Static hoặc Dynamic không khớp với Baseline MCI visit trên TEST!"
        )
    print(f"  🔒 [TEMPORAL ALIGNMENT VERIFIED (TEST)]: 100% bệnh nhân ({len(test_base_df):,}) có First-Landmark trùng khớp tuyệt đối với Baseline MCI visit (t_L = 0.0 năm, delta = 0 ngày).")

    # [AUDIT FIX: GHI NHẬN MINH BẠCH GIAO THỨC HUẤN LUYỆN TEST CỦA CASCADE]
    for r in [res_base_test, res_static_test_p, res_dyn_test_p, res_static_test_v, res_dyn_test_v]:
        r["training_protocol"] = "Frozen DEV-Trained Held-out TEST Evaluation"
    test_results = [res_base_test, res_static_test_p, res_dyn_test_p, res_static_test_v, res_dyn_test_v]
    test_summary_df = pd.DataFrame(test_results)

    json_test_path = OUT_DIR / "cascaded_two_stage_test_evaluation_summary.json"
    csv_test_path  = OUT_DIR / "cascaded_two_stage_test_evaluation_summary.csv"
    with open(json_test_path, "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    test_summary_df.to_csv(csv_test_path, index=False)
    print(f"\n💾 Đã lưu kết quả kiểm định chuỗi hai tầng trên HELD-OUT TEST:")
    print(f"   • JSON : {json_test_path}")
    print(f"   • CSV  : {csv_test_path}")
    return test_summary_df

if __name__ == "__main__":
    print("\n" + "#" * 125)
    print("### PHA 1: ĐÁNH GIÁ CHUỖI HAI TẦNG TRÊN TẬP VALIDATION ĐỘC LẬP (VAL BENCHMARK)")
    print("#" * 125)
    summary_val = run_all_models_cascaded(threshold_risk=DEFAULT_RISK_TH)

    print("\n" + "#" * 125)
    print("### PHA 2: ĐÁNH GIÁ CHUỖI HAI TẦNG TRÊN TẬP HELD-OUT TEST ĐỘC LẬP (FROZEN DEV-TRAINED TEST EVALUATION)")
    print("#" * 125)
    summary_test = run_all_models_cascaded_test(threshold_risk=DEFAULT_RISK_TH)
