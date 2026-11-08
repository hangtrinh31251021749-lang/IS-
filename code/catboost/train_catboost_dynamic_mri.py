"""
Master Training and Independent Validation Pipeline for CatBoost Dynamic MRI.
Executes Truly Nested CV (5 Outer Folds x 4 Inner Folds), Full DEV Refit,
Independent VAL Holdout Evaluation, and 1,000 Paired Patient-Clustered Bootstrap Replicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# Path setup
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import (
    SELECTED_FOLDS_DIR,
    VAL_HOLDOUT_CSV,
    TEST_HOLDOUT_CSV,
    CLINICAL_CORE_FEATURES,
    PER_FOLD_PANELS,
    CONSENSUS_MRI_PANEL,
    OUTER_SPLITS,
    INNER_SPLITS,
    N_BOOTSTRAP,
    RANDOM_SEED,
    TIME_GRID,
    LOCKED_AFT_SCALE,
    LOCKED_AFT_DISTRIBUTION,
    MAX_ITERATIONS,
    EARLY_STOPPING_ROUNDS,
    CATBOOST_REF_PARAMS,
    CATBOOST_HPO_CONFIGS,
    MODELS_DIR,
    REPORTS_DIR,
    PREDICTIONS_DIR,
    ARTIFACTS_DIR,
)
from labels import build_catboost_pool, encode_catboost_aft_targets
from survival import (
    compute_survival_from_log_location,
    predict_catboost_survival,
    compute_predicted_median_days,
)
from evaluation import (
    compute_ae_ibs,
    compute_ipcw_ibs,
    compute_c_index_and_auc3y,
    compute_all_brier_scores,
    paired_cluster_bootstrap,
    fit_km_censoring,
)


def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, (float, np.floating)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    elif isinstance(obj, (int, np.integer)):
        return int(obj)
    elif isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    elif pd.isna(obj):
        return None
    return obj


def load_dev_cohort() -> pd.DataFrame:
    """Reconstruct 100% DEV cohort by concatenating outer_train and outer_val from Fold 1."""
    f1_dir = SELECTED_FOLDS_DIR / "outer_fold_1"
    tr = pd.read_csv(f1_dir / "outer_train.csv")
    va = pd.read_csv(f1_dir / "outer_val.csv")
    dev_df = pd.concat([tr, va], ignore_index=True).drop_duplicates(subset=["NACCID", "LANDMARK_DATE"])
    return dev_df


def run_inner_tuning(
    fold_dir: Path,
    o_fold: int,
    features: List[str],
    model_name: str,
) -> Tuple[int, Dict[str, Any]]:
    """
    Tune boosting rounds and select champion config across 4 inner folds.
    """
    best_iterations = []
    inner_ibs_list = []

    for i_fold in range(1, INNER_SPLITS + 1):
        tr_df = pd.read_csv(fold_dir / f"inner_fold_{i_fold}_train.csv")
        va_df = pd.read_csv(fold_dir / f"inner_fold_{i_fold}_val.csv")

        pool_tr = build_catboost_pool(tr_df, features, context_name=f"{model_name}_o{o_fold}_i{i_fold}_tr")
        pool_va = build_catboost_pool(va_df, features, context_name=f"{model_name}_o{o_fold}_i{i_fold}_va")

        model = CatBoostRegressor(
            iterations=MAX_ITERATIONS,
            **CATBOOST_REF_PARAMS,
        )
        model.fit(
            pool_tr,
            eval_set=pool_va,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose=False,
        )

        best_it = model.get_best_iteration()
        best_iterations.append(best_it)

        surv = predict_catboost_survival(
            model=model,
            df=va_df,
            features=features,
            time_grid_days=TIME_GRID,
            scale=LOCKED_AFT_SCALE,
            distribution=LOCKED_AFT_DISTRIBUTION,
        )
        ibs, _ = compute_ae_ibs(va_df, surv, TIME_GRID)
        inner_ibs_list.append(ibs)

    optimal_rounds = max(10, int(np.rint(np.mean(best_iterations))))
    summary = {
        "inner_mean_ibs": float(np.mean(inner_ibs_list)),
        "inner_ibs_per_fold": [float(x) for x in inner_ibs_list],
        "best_iterations": [int(x) for x in best_iterations],
        "optimal_rounds": optimal_rounds,
    }
    return optimal_rounds, summary


def run_pipeline() -> Dict[str, Any]:
    print("=" * 90)
    print("🚀 BẮT ĐẦU HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH CATBOOST DYNAMIC MRI")
    print(f"   Dữ liệu nguồn: {SELECTED_FOLDS_DIR}")
    print(f"   Bộ biến lâm sàng cốt lõi (11 biến): {CLINICAL_CORE_FEATURES}")
    print(f"   Phân phối AFT: {LOCKED_AFT_DISTRIBUTION} | Scale: {LOCKED_AFT_SCALE}")
    print("=" * 90)
    t0_all = time.time()

    # Verify holdout existence
    if not VAL_HOLDOUT_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy tập VAL tại: {VAL_HOLDOUT_CSV}")
    val_df = pd.read_csv(VAL_HOLDOUT_CSV)
    print(f"  [Tập VAL Holdout độc lập]: {len(val_df)} dòng quan sát trên {val_df['NACCID'].nunique()} bệnh nhân")

    if TEST_HOLDOUT_CSV.exists():
        print(f"  🔒 [Tập TEST Holdout]: ĐÃ ĐƯỢC NIÊM PHONG TUYỆT ĐỐI (Không mở / Không nạp)")

    # --------------------------------------------------------------------------
    # 1. TRULY NESTED 5-FOLD CROSS VALIDATION
    # --------------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("PHẦN 1: TRULY NESTED CROSS-VALIDATION (5 OUTER FOLDS)")
    print("=" * 50)

    cv_results = []
    outer_val_preds = []

    for o_fold in range(1, OUTER_SPLITS + 1):
        t0_fold = time.time()
        print(f"\n--- [OUTER FOLD {o_fold}/5] ---")
        fold_dir = SELECTED_FOLDS_DIR / f"outer_fold_{o_fold}"
        out_tr = pd.read_csv(fold_dir / "outer_train.csv")
        out_va = pd.read_csv(fold_dir / "outer_val.csv")

        mri_panel = PER_FOLD_PANELS.get(f"outer_fold_{o_fold}", [])
        m1_features = CLINICAL_CORE_FEATURES
        m2_features = CLINICAL_CORE_FEATURES + mri_panel

        print(f"  Outer Train: {len(out_tr)} dòng | Outer Val: {len(out_va)} dòng")
        print(f"  Model 1 Features ({len(m1_features)}): Clinical Core")
        print(f"  Model 2 Features ({len(m2_features)}): Clinical Core + MRI panel ({mri_panel})")

        # Inner tuning
        m1_rounds, m1_inner_sum = run_inner_tuning(fold_dir, o_fold, m1_features, "M1_Clinical")
        m2_rounds, m2_inner_sum = run_inner_tuning(fold_dir, o_fold, m2_features, "M2_Clinical_MRI")

        print(f"  -> Model 1 Optimal Rounds: {m1_rounds} (Inner Mean AE-IBS: {m1_inner_sum['inner_mean_ibs']:.5f})")
        print(f"  -> Model 2 Optimal Rounds: {m2_rounds} (Inner Mean AE-IBS: {m2_inner_sum['inner_mean_ibs']:.5f})")

        # Refit on Outer Train
        pool_m1_tr = build_catboost_pool(out_tr, m1_features, context_name=f"refit_m1_o{o_fold}")
        pool_m2_tr = build_catboost_pool(out_tr, m2_features, context_name=f"refit_m2_o{o_fold}")

        model_m1 = CatBoostRegressor(iterations=m1_rounds, **CATBOOST_REF_PARAMS)
        model_m1.fit(pool_m1_tr, verbose=False)

        model_m2 = CatBoostRegressor(iterations=m2_rounds, **CATBOOST_REF_PARAMS)
        model_m2.fit(pool_m2_tr, verbose=False)

        # Save fold models
        model_m1.save_model(str(MODELS_DIR / f"catboost_m1_outer_fold_{o_fold}.cbm"))
        model_m2.save_model(str(MODELS_DIR / f"catboost_m2_outer_fold_{o_fold}.cbm"))

        # Predict Outer Val
        pool_m1_va = Pool(out_va[m1_features], feature_names=m1_features)
        pool_m2_va = Pool(out_va[m2_features], feature_names=m2_features)

        loc_m1 = model_m1.predict(pool_m1_va, prediction_type="RawFormulaVal")
        loc_m2 = model_m2.predict(pool_m2_va, prediction_type="RawFormulaVal")

        surv_m1 = compute_survival_from_log_location(loc_m1, TIME_GRID, LOCKED_AFT_SCALE, LOCKED_AFT_DISTRIBUTION)
        surv_m2 = compute_survival_from_log_location(loc_m2, TIME_GRID, LOCKED_AFT_SCALE, LOCKED_AFT_DISTRIBUTION)

        # Evaluate
        ibs_m1, info_m1 = compute_ae_ibs(out_va, surv_m1, TIME_GRID)
        ibs_m2, info_m2 = compute_ae_ibs(out_va, surv_m2, TIME_GRID)

        km_t, km_g = fit_km_censoring(out_tr)
        ipcw_m1, _ = compute_ipcw_ibs(out_va, surv_m1, km_t, km_g, log_location_a=loc_m1)
        ipcw_m2, _ = compute_ipcw_ibs(out_va, surv_m2, km_t, km_g, log_location_a=loc_m2)

        disc_m1 = compute_c_index_and_auc3y(out_va, -loc_m1, surv_m1, TIME_GRID)
        disc_m2 = compute_c_index_and_auc3y(out_va, -loc_m2, surv_m2, TIME_GRID)

        brier_m1 = compute_all_brier_scores(out_va, surv_m1, TIME_GRID)
        brier_m2 = compute_all_brier_scores(out_va, surv_m2, TIME_GRID)

        delta_ibs = ibs_m2 - ibs_m1
        delta_c = disc_m2["c_index"] - disc_m1["c_index"]

        print(f"  [Outer Val Kết Quả Fold {o_fold}]:")
        print(f"    • AE-IBS:   Model 1 = {ibs_m1:.5f} | Model 2 = {ibs_m2:.5f} | Δ(M2-M1) = {delta_ibs:+.5f}")
        print(f"    • IPCW-IBS: Model 1 = {ipcw_m1:.5f} | Model 2 = {ipcw_m2:.5f} | Δ(M2-M1) = {ipcw_m2-ipcw_m1:+.5f}")
        print(f"    • C-index:  Model 1 = {disc_m1['c_index']:.4f} | Model 2 = {disc_m2['c_index']:.4f} | Δ(M2-M1) = {delta_c:+.4f}")
        print(f"    • AUC @ 3y: Model 1 = {disc_m1['auc_3y']:.4f} | Model 2 = {disc_m2['auc_3y']:.4f}")

        cv_results.append({
            "outer_fold": o_fold,
            "m1_optimal_rounds": m1_rounds,
            "m2_optimal_rounds": m2_rounds,
            "mri_panel": mri_panel,
            "m1_ae_ibs": ibs_m1,
            "m2_ae_ibs": ibs_m2,
            "delta_ae_ibs": delta_ibs,
            "m1_ipcw_ibs": ipcw_m1,
            "m2_ipcw_ibs": ipcw_m2,
            "m1_c_index": disc_m1["c_index"],
            "m2_c_index": disc_m2["c_index"],
            "delta_c_index": delta_c,
            "m1_auc_3y": disc_m1["auc_3y"],
            "m2_auc_3y": disc_m2["auc_3y"],
            "m1_brier_scores": brier_m1,
            "m2_brier_scores": brier_m2,
            "usable_info": info_m1,
            "duration_sec": time.time() - t0_fold,
        })

        # Save predictions
        pred_df = out_va[["NACCID", "LANDMARK_DATE", "event", "left_days", "right_days"]].copy()
        pred_df["outer_fold"] = o_fold
        pred_df["m1_log_location"] = loc_m1
        pred_df["m2_log_location"] = loc_m2
        pred_df["m1_risk_3y"] = 1.0 - surv_m1[:, 49]
        pred_df["m2_risk_3y"] = 1.0 - surv_m2[:, 49]
        outer_val_preds.append(pred_df)

    df_outer_preds = pd.concat(outer_val_preds, ignore_index=True)
    df_outer_preds.to_csv(PREDICTIONS_DIR / "catboost_outer_val_predictions.csv", index=False)

    # Summary across outer folds
    m1_mean_ibs = float(np.mean([r["m1_ae_ibs"] for r in cv_results]))
    m2_mean_ibs = float(np.mean([r["m2_ae_ibs"] for r in cv_results]))
    delta_mean_ibs = float(np.mean([r["delta_ae_ibs"] for r in cv_results]))
    delta_std_ibs = float(np.std([r["delta_ae_ibs"] for r in cv_results], ddof=1))

    m1_mean_c = float(np.mean([r["m1_c_index"] for r in cv_results]))
    m2_mean_c = float(np.mean([r["m2_c_index"] for r in cv_results]))
    delta_mean_c = float(np.mean([r["delta_c_index"] for r in cv_results]))

    print("\n" + "=" * 50)
    print("TỔNG KẾT 5 OUTER FOLDS (TRULY NESTED CV)")
    print("=" * 50)
    print(f"  Model 1 (Clinical Core):  AE-IBS = {m1_mean_ibs:.5f} | C-index = {m1_mean_c:.4f}")
    print(f"  Model 2 (Clinical + MRI): AE-IBS = {m2_mean_ibs:.5f} | C-index = {m2_mean_c:.4f}")
    print(f"  Δ(M2 - M1) AE-IBS:       {delta_mean_ibs:+.5f} ± {delta_std_ibs:.5f}")
    print(f"  Δ(M2 - M1) C-index:      {delta_mean_c:+.4f}")

    # --------------------------------------------------------------------------
    # 2. FULL DEV REFIT & INDEPENDENT VAL HOLDOUT EVALUATION
    # --------------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("PHẦN 2: HUẤN LUYỆN 100% DEV & ĐÁNH GIÁ TRÊN TẬP VAL ĐỘC LẬP")
    print("=" * 50)

    dev_df = load_dev_cohort()
    print(f"  Tập DEV tái lập: {len(dev_df)} dòng quan sát trên {dev_df['NACCID'].nunique()} bệnh nhân duy nhất")
    print(f"  Consensus MRI Panel ({len(CONSENSUS_MRI_PANEL)} biến): {CONSENSUS_MRI_PANEL}")

    # Boosting rounds consensus (median over 5 folds)
    m1_dev_rounds = int(np.median([r["m1_optimal_rounds"] for r in cv_results]))
    m2_dev_rounds = int(np.median([r["m2_optimal_rounds"] for r in cv_results]))
    print(f"  Consensus Boosting Rounds: Model 1 = {m1_dev_rounds} | Model 2 = {m2_dev_rounds}")

    m1_full_feats = CLINICAL_CORE_FEATURES
    m2_full_feats = CLINICAL_CORE_FEATURES + CONSENSUS_MRI_PANEL

    pool_m1_dev = build_catboost_pool(dev_df, m1_full_feats, context_name="dev_refit_m1")
    pool_m2_dev = build_catboost_pool(dev_df, m2_full_feats, context_name="dev_refit_m2")

    final_model_m1 = CatBoostRegressor(iterations=m1_dev_rounds, **CATBOOST_REF_PARAMS)
    final_model_m1.fit(pool_m1_dev, verbose=False)

    final_model_m2 = CatBoostRegressor(iterations=m2_dev_rounds, **CATBOOST_REF_PARAMS)
    final_model_m2.fit(pool_m2_dev, verbose=False)

    # Save final models
    final_model_m1.save_model(str(MODELS_DIR / "catboost_final_m1_clinical.cbm"))
    final_model_m2.save_model(str(MODELS_DIR / "catboost_final_m2_clinical_mri.cbm"))
    final_model_m1.save_model(str(MODELS_DIR / "catboost_final_m1_clinical.json"), format="json")
    final_model_m2.save_model(str(MODELS_DIR / "catboost_final_m2_clinical_mri.json"), format="json")

    # Evaluate on VAL holdout
    pool_m1_val = Pool(val_df[m1_full_feats], feature_names=m1_full_feats)
    pool_m2_val = Pool(val_df[m2_full_feats], feature_names=m2_full_feats)

    val_loc_m1 = final_model_m1.predict(pool_m1_val, prediction_type="RawFormulaVal")
    val_loc_m2 = final_model_m2.predict(pool_m2_val, prediction_type="RawFormulaVal")

    val_surv_m1 = compute_survival_from_log_location(val_loc_m1, TIME_GRID, LOCKED_AFT_SCALE, LOCKED_AFT_DISTRIBUTION)
    val_surv_m2 = compute_survival_from_log_location(val_loc_m2, TIME_GRID, LOCKED_AFT_SCALE, LOCKED_AFT_DISTRIBUTION)

    val_ibs_m1, val_info_m1 = compute_ae_ibs(val_df, val_surv_m1, TIME_GRID)
    val_ibs_m2, val_info_m2 = compute_ae_ibs(val_df, val_surv_m2, TIME_GRID)

    val_km_t, val_km_g = fit_km_censoring(dev_df)
    val_ipcw_m1, _ = compute_ipcw_ibs(val_df, val_surv_m1, val_km_t, val_km_g, log_location_a=val_loc_m1)
    val_ipcw_m2, _ = compute_ipcw_ibs(val_df, val_surv_m2, val_km_t, val_km_g, log_location_a=val_loc_m2)

    val_disc_m1 = compute_c_index_and_auc3y(val_df, -val_loc_m1, val_surv_m1, TIME_GRID)
    val_disc_m2 = compute_c_index_and_auc3y(val_df, -val_loc_m2, val_surv_m2, TIME_GRID)

    val_brier_m1 = compute_all_brier_scores(val_df, val_surv_m1, TIME_GRID)
    val_brier_m2 = compute_all_brier_scores(val_df, val_surv_m2, TIME_GRID)

    # 1,000 Paired Patient-Clustered Bootstrap
    print("\n  Đang thực thi 1,000 Paired Patient-Clustered Bootstrap tại cấp bệnh nhân NACCID...")
    boot_res = paired_cluster_bootstrap(
        df_val=val_df,
        surv_m1=val_surv_m1,
        log_loc_m1=val_loc_m1,
        surv_m2=val_surv_m2,
        log_loc_m2=val_loc_m2,
        df_train=dev_df,
        n_boot=N_BOOTSTRAP,
        seed=RANDOM_SEED,
    )

    print("\n" + "=" * 50)
    print("KẾT QUẢ TRÊN TẬP VAL ĐỘC LẬP (HOLD-OUT VALIDATION)")
    print("=" * 50)
    print(f"  Model 1 (Clinical Core 11 biến):")
    print(f"    • AE-IBS (1-5y): {val_ibs_m1:.5f} (95% CI: {boot_res['m1_ae_ibs_ci95']})")
    print(f"    • Brier Score: 1y={val_brier_m1['bs_1y']:.4f} | 3y={val_brier_m1['bs_3y']:.4f} | 5y={val_brier_m1['bs_5y']:.4f}")
    print(f"    • C-index:     {val_disc_m1['c_index']:.4f} | AUC@3y = {val_disc_m1['auc_3y']:.4f}")
    print(f"  Model 2 (Clinical + Consensus MRI 16 biến):")
    print(f"    • AE-IBS (1-5y): {val_ibs_m2:.5f} (95% CI: {boot_res['m2_ae_ibs_ci95']})")
    print(f"    • Brier Score: 1y={val_brier_m2['bs_1y']:.4f} | 3y={val_brier_m2['bs_3y']:.4f} | 5y={val_brier_m2['bs_5y']:.4f}")
    print(f"    • C-index:     {val_disc_m2['c_index']:.4f} | AUC@3y = {val_disc_m2['auc_3y']:.4f}")

    delta_ae = boot_res["delta_ae_ibs"]
    delta_c = boot_res["delta_c_index"]
    print(f"\n  CHÊNH LỆCH ĐỐI ĐẦU ĐỘC LẬP Δ(M2 - M1) VỚI 1,000 BOOTSTRAP:")
    print(f"    • Δ AE-IBS:  {val_ibs_m2 - val_ibs_m1:+.5f} [95% CI: {delta_ae['ci95']}] (p = {delta_ae['p_value_two_sided']:.4f})")
    print(f"    • Δ C-index: {val_disc_m2['c_index'] - val_disc_m1['c_index']:+.4f} [95% CI: {delta_c['ci95']}]")

    # Feature importances
    fi_m1 = dict(zip(m1_full_feats, [float(x) for x in final_model_m1.get_feature_importance()]))
    fi_m2 = dict(zip(m2_full_feats, [float(x) for x in final_model_m2.get_feature_importance()]))

    # Save validation predictions
    val_preds_df = val_df[["NACCID", "LANDMARK_DATE", "event", "left_days", "right_days"]].copy()
    val_preds_df["m1_log_location"] = val_loc_m1
    val_preds_df["m2_log_location"] = val_loc_m2
    val_preds_df["m1_pred_median_days"] = compute_predicted_median_days(val_loc_m1, LOCKED_AFT_SCALE, LOCKED_AFT_DISTRIBUTION)
    val_preds_df["m2_pred_median_days"] = compute_predicted_median_days(val_loc_m2, LOCKED_AFT_SCALE, LOCKED_AFT_DISTRIBUTION)
    val_preds_df["m1_risk_1y"] = 1.0 - val_surv_m1[:, 0]
    val_preds_df["m1_risk_3y"] = 1.0 - val_surv_m1[:, 49]
    val_preds_df["m1_risk_5y"] = 1.0 - val_surv_m1[:, 98]
    val_preds_df["m2_risk_1y"] = 1.0 - val_surv_m2[:, 0]
    val_preds_df["m2_risk_3y"] = 1.0 - val_surv_m2[:, 49]
    val_preds_df["m2_risk_5y"] = 1.0 - val_surv_m2[:, 98]
    val_preds_df.to_csv(PREDICTIONS_DIR / "catboost_val_predictions.csv", index=False)

    # Compile comprehensive final report
    final_report = {
        "pipeline_name": "CatBoost Dynamic MRI Survival Analysis",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "data_source": str(SELECTED_FOLDS_DIR),
        "protocol": {
            "loss_function": f"SurvivalAft:dist={LOCKED_AFT_DISTRIBUTION};scale={LOCKED_AFT_SCALE}",
            "distribution": LOCKED_AFT_DISTRIBUTION,
            "scale": LOCKED_AFT_SCALE,
            "time_grid_span_years": [1.0, 5.0],
            "n_time_points": 99,
        },
        "feature_taxonomy": {
            "clinical_core_features": CLINICAL_CORE_FEATURES,
            "consensus_mri_panel": CONSENSUS_MRI_PANEL,
            "per_fold_panels": PER_FOLD_PANELS,
        },
        "nested_cv_summary": {
            "outer_splits": OUTER_SPLITS,
            "inner_splits": INNER_SPLITS,
            "m1_mean_ae_ibs": m1_mean_ibs,
            "m2_mean_ae_ibs": m2_mean_ibs,
            "delta_mean_ae_ibs": delta_mean_ibs,
            "delta_std_ae_ibs": delta_std_ibs,
            "m1_mean_c_index": m1_mean_c,
            "m2_mean_c_index": m2_mean_c,
            "delta_mean_c_index": delta_mean_c,
            "per_fold_details": cv_results,
        },
        "dev_refit_summary": {
            "dev_rows": len(dev_df),
            "dev_patients": dev_df["NACCID"].nunique(),
            "m1_rounds": m1_dev_rounds,
            "m2_rounds": m2_dev_rounds,
            "m1_feature_importance": fi_m1,
            "m2_feature_importance": fi_m2,
        },
        "val_holdout_evaluation": {
            "val_rows": len(val_df),
            "val_patients": val_df["NACCID"].nunique(),
            "m1_ae_ibs": val_ibs_m1,
            "m2_ae_ibs": val_ibs_m2,
            "delta_ae_ibs": val_ibs_m2 - val_ibs_m1,
            "m1_ipcw_ibs": val_ipcw_m1,
            "m2_ipcw_ibs": val_ipcw_m2,
            "m1_c_index": val_disc_m1["c_index"],
            "m2_c_index": val_disc_m2["c_index"],
            "m1_auc_3y": val_disc_m1["auc_3y"],
            "m2_auc_3y": val_disc_m2["auc_3y"],
            "m1_annual_brier_scores": val_brier_m1,
            "m2_annual_brier_scores": val_brier_m2,
            "m1_calibration_3y": {
                "obs_event_rate": val_disc_m1["obs_event_rate_3y"],
                "pred_risk": val_disc_m1["pred_risk_3y"],
                "calib_diff": val_disc_m1["calib_diff_3y"],
            },
            "m2_calibration_3y": {
                "obs_event_rate": val_disc_m2["obs_event_rate_3y"],
                "pred_risk": val_disc_m2["pred_risk_3y"],
                "calib_diff": val_disc_m2["calib_diff_3y"],
            },
            "paired_cluster_bootstrap": boot_res,
        },
        "total_runtime_seconds": time.time() - t0_all,
    }

    report_path = REPORTS_DIR / "catboost_dynamic_mri_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(final_report), f, indent=2, ensure_ascii=False)
    print(f"\n✅ Đã lưu toàn bộ báo cáo chi tiết tại: {report_path}")

    # Also save a summary CSV
    summary_rows = [
        {
            "Cohort": "Outer CV (5 folds)",
            "Metric": "AE-IBS (1-5y)",
            "Model_1_Clinical": m1_mean_ibs,
            "Model_2_Clinical_MRI": m2_mean_ibs,
            "Delta_M2_M1": delta_mean_ibs,
            "CI95_or_Std": f"±{delta_std_ibs:.5f}",
            "P_value": "N/A",
        },
        {
            "Cohort": "Outer CV (5 folds)",
            "Metric": "C-index",
            "Model_1_Clinical": m1_mean_c,
            "Model_2_Clinical_MRI": m2_mean_c,
            "Delta_M2_M1": delta_mean_c,
            "CI95_or_Std": "N/A",
            "P_value": "N/A",
        },
        {
            "Cohort": "Independent VAL",
            "Metric": "AE-IBS (1-5y)",
            "Model_1_Clinical": val_ibs_m1,
            "Model_2_Clinical_MRI": val_ibs_m2,
            "Delta_M2_M1": val_ibs_m2 - val_ibs_m1,
            "CI95_or_Std": str(delta_ae["ci95"]),
            "P_value": f"{delta_ae['p_value_two_sided']:.4f}" if delta_ae["p_value_two_sided"] is not None else "N/A",
        },
        {
            "Cohort": "Independent VAL",
            "Metric": "IPCW-IBS",
            "Model_1_Clinical": val_ipcw_m1,
            "Model_2_Clinical_MRI": val_ipcw_m2,
            "Delta_M2_M1": val_ipcw_m2 - val_ipcw_m1,
            "CI95_or_Std": str(boot_res["delta_ipcw_ibs"]["ci95"]),
            "P_value": "N/A",
        },
        {
            "Cohort": "Independent VAL",
            "Metric": "C-index",
            "Model_1_Clinical": val_disc_m1["c_index"],
            "Model_2_Clinical_MRI": val_disc_m2["c_index"],
            "Delta_M2_M1": val_disc_m2["c_index"] - val_disc_m1["c_index"],
            "CI95_or_Std": str(delta_c["ci95"]),
            "P_value": "N/A",
        },
        {
            "Cohort": "Independent VAL",
            "Metric": "ROC-AUC @ 3y",
            "Model_1_Clinical": val_disc_m1["auc_3y"],
            "Model_2_Clinical_MRI": val_disc_m2["auc_3y"],
            "Delta_M2_M1": val_disc_m2["auc_3y"] - val_disc_m1["auc_3y"],
            "CI95_or_Std": "N/A",
            "P_value": "N/A",
        },
        {
            "Cohort": "Independent VAL",
            "Metric": "Brier Score @ 1y",
            "Model_1_Clinical": val_brier_m1["bs_1y"],
            "Model_2_Clinical_MRI": val_brier_m2["bs_1y"],
            "Delta_M2_M1": val_brier_m2["bs_1y"] - val_brier_m1["bs_1y"],
            "CI95_or_Std": "N/A",
            "P_value": "N/A",
        },
        {
            "Cohort": "Independent VAL",
            "Metric": "Brier Score @ 3y",
            "Model_1_Clinical": val_brier_m1["bs_3y"],
            "Model_2_Clinical_MRI": val_brier_m2["bs_3y"],
            "Delta_M2_M1": val_brier_m2["bs_3y"] - val_brier_m1["bs_3y"],
            "CI95_or_Std": "N/A",
            "P_value": "N/A",
        },
        {
            "Cohort": "Independent VAL",
            "Metric": "Brier Score @ 5y",
            "Model_1_Clinical": val_brier_m1["bs_5y"],
            "Model_2_Clinical_MRI": val_brier_m2["bs_5y"],
            "Delta_M2_M1": val_brier_m2["bs_5y"] - val_brier_m1["bs_5y"],
            "CI95_or_Std": "N/A",
            "P_value": "N/A",
        },
    ]
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(REPORTS_DIR / "catboost_dynamic_mri_summary.csv", index=False)
    print(f"✅ Đã lưu tệp tóm tắt số liệu tại: {REPORTS_DIR / 'catboost_dynamic_mri_summary.csv'}")

    return final_report


if __name__ == "__main__":
    run_pipeline()
