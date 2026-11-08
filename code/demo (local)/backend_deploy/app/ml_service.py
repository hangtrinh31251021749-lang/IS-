"""MCI Platform - Trained ML Model Integration Service (Stage 08-R2)
Loads verified frozen XGBoost boosters, verifies cryptographic SHA-256 hashes,
and implements exact training-time mathematical inference functions.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import scipy.stats as stats
import xgboost as xgb

ML_MODELS_DIR = Path(__file__).resolve().parent / "ml_models"

DAYS_PER_YEAR = 365.25
T_3Y_DAYS = 3.0 * DAYS_PER_YEAR  # 1095.75 days

EXPECTED_HASHES = {
    "baseline_model": {
        "file": "baseline/model.json",
        "sha256": "f6e099c8a84320efae61100403c6e781e9c36b2c61ab5230e132d6dafefc1a81",
        "rounds": 519,
        "objective": "survival:aft",
        "distribution": "normal",
        "scale": 0.8,
    },
    "dynamic_luong1_model": {
        "file": "dynamic_luong1/model.json",
        "sha256": "66162556c2419dde358ca6ab2431eaa103e4edea0c8f1dcf9768144f8a624cde",
        "rounds": 280,
        "objective": "survival:aft",
        "distribution": "normal",
        "scale": 0.8,
    },
    "dynamic_mri_stage1": {
        "file": "dynamic_mri/stage1_model.json",
        "sha256": "2708cb7007d8ab2fe83151e531bf019529302515fca8e929332e0cb68ae04feb",
        "rounds": 166,
        "objective": "survival:aft",
        "distribution": "normal",
        "scale": 0.8,
    },
    "dynamic_mri_stage2": {
        "file": "dynamic_mri/stage2_model.json",
        "sha256": "588442f2cf5e5ba7b07aa3b8898582da6289f15f31e08c674507673c112ffbb9",
        "rounds": 120,
        "objective": "binary:logistic",
        "platt_slope": 1.5036,
        "platt_intercept": 1.4321,
        "calibrated_threshold": 0.806,
    },
}

def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    h.update(filepath.read_bytes())
    return h.hexdigest()

class MLModelRegistry:
    def __init__(self):
        self.boosters = {}
        self.metadata = {}
        self.loaded = False
        self._load_and_verify()

    def _load_and_verify(self):
        # 1. Load Baseline
        base_meta = EXPECTED_HASHES["baseline_model"]
        base_path = ML_MODELS_DIR / base_meta["file"]
        actual_hash = compute_sha256(base_path)
        assert actual_hash == base_meta["sha256"], f"Baseline SHA256 mismatch: {actual_hash}"
        bst_base = xgb.Booster()
        bst_base.load_model(str(base_path))
        self.boosters["baseline"] = bst_base

        # 2. Load Dynamic Luong 1
        d1_meta = EXPECTED_HASHES["dynamic_luong1_model"]
        d1_path = ML_MODELS_DIR / d1_meta["file"]
        actual_hash_d1 = compute_sha256(d1_path)
        assert actual_hash_d1 == d1_meta["sha256"], f"Dynamic Luong 1 SHA256 mismatch: {actual_hash_d1}"
        bst_d1 = xgb.Booster()
        bst_d1.load_model(str(d1_path))
        self.boosters["dynamic_luong1"] = bst_d1

        # 3. Load Dynamic MRI Stage 1 & Stage 2
        mri1_meta = EXPECTED_HASHES["dynamic_mri_stage1"]
        mri1_path = ML_MODELS_DIR / mri1_meta["file"]
        actual_hash_mri1 = compute_sha256(mri1_path)
        assert actual_hash_mri1 == mri1_meta["sha256"], f"Dynamic MRI Stage 1 SHA256 mismatch: {actual_hash_mri1}"
        bst_mri1 = xgb.Booster()
        bst_mri1.load_model(str(mri1_path))
        self.boosters["dynamic_mri_stage1"] = bst_mri1

        mri2_meta = EXPECTED_HASHES["dynamic_mri_stage2"]
        mri2_path = ML_MODELS_DIR / mri2_meta["file"]
        actual_hash_mri2 = compute_sha256(mri2_path)
        assert actual_hash_mri2 == mri2_meta["sha256"], f"Dynamic MRI Stage 2 SHA256 mismatch: {actual_hash_mri2}"
        bst_mri2 = xgb.Booster()
        bst_mri2.load_model(str(mri2_path))
        self.boosters["dynamic_mri_stage2"] = bst_mri2

        # Load feature configurations
        self.feature_configs = {
            "baseline": json.loads((ML_MODELS_DIR / "baseline" / "feature_config.json").read_text(encoding="utf-8")),
            "dynamic_luong1": json.loads((ML_MODELS_DIR / "dynamic_luong1" / "feature_config.json").read_text(encoding="utf-8")),
            "dynamic_mri": json.loads((ML_MODELS_DIR / "dynamic_mri" / "feature_config.json").read_text(encoding="utf-8")),
        }
        self.loaded = True

    def get_model_catalog(self):
        return [
            {
                "model_id": "baseline",
                "model_name": "Baseline Model (15 clinical & cognitive features)",
                "artifact_filename": "baseline/model.json",
                "artifact_sha256": EXPECTED_HASHES["baseline_model"]["sha256"],
                "model_type": "XGBoost Survival AFT",
                "features_count": 15,
                "feature_order": self.feature_configs["baseline"]["features"],
                "objective": "survival:aft",
                "distribution": "normal",
                "scale": 0.8,
                "rounds": 519,
                "prediction_horizon": "1 to 5 years (default: 3-year cumulative risk)",
                "status": "MODEL_LOADED",
                "validation_status": "VALIDATION_VERIFIED",
                "inference_engine_ready": True,
            },
            {
                "model_id": "dynamic_luong1",
                "model_name": "Dynamic Luồng 1 Model (16 landmark features with disease duration)",
                "artifact_filename": "dynamic_luong1/model.json",
                "artifact_sha256": EXPECTED_HASHES["dynamic_luong1_model"]["sha256"],
                "model_type": "XGBoost Survival AFT",
                "features_count": 16,
                "feature_order": self.feature_configs["dynamic_luong1"]["features"],
                "objective": "survival:aft",
                "distribution": "normal",
                "scale": 0.8,
                "rounds": 280,
                "prediction_horizon": "1 to 5 years (default: 3-year cumulative risk)",
                "status": "MODEL_LOADED",
                "validation_status": "VALIDATION_VERIFIED",
                "inference_engine_ready": True,
            },
            {
                "model_id": "dynamic_mri",
                "model_name": "Cascaded Two-Stage Dynamic MRI Pipeline",
                "artifact_filename": "dynamic_mri/stage1_model.json & stage2_model.json",
                "artifact_sha256": f"Stage1:{EXPECTED_HASHES['dynamic_mri_stage1']['sha256'][:16]}... Stage2:{EXPECTED_HASHES['dynamic_mri_stage2']['sha256'][:16]}...",
                "model_type": "Cascaded Two-Stage: Stage 1 Survival AFT + Stage 2 Platt-Calibrated Logistic",
                "features_count": 16,  # Stage 1 screening features
                "stage1_features": self.feature_configs["dynamic_mri"]["stage1"]["features"],
                "stage2_features": self.feature_configs["dynamic_mri"]["stage2"]["features"],
                "stage1_objective": "survival:aft",
                "stage2_objective": "binary:logistic",
                "stage1_screening_threshold": 0.5,
                "stage2_calibrated_threshold": 0.806,
                "prediction_horizon": "Stage 1: 3-year risk screening; Stage 2: Conditional AD Etiology Classification",
                "status": "MODEL_LOADED",
                "validation_status": "VALIDATION_VERIFIED",
                "inference_engine_ready": True,
            },
        ]

    # --- INFERENCE CALCULATION METHODS ---
    def predict_baseline(self, features_dict: dict, horizon_years: float = 3.0) -> dict:
        feats = self.feature_configs["baseline"]["features"]
        vector = [float(features_dict[f]) for f in feats]
        X = np.array([vector], dtype=np.float32)
        dm = xgb.DMatrix(X, feature_names=feats)
        
        rounds = EXPECTED_HASHES["baseline_model"]["rounds"]
        scale = EXPECTED_HASHES["baseline_model"]["scale"]
        pred_T_days = float(self.boosters["baseline"].predict(dm, iteration_range=(0, rounds))[0])
        
        t_days = float(horizon_years * DAYS_PER_YEAR)
        q = (np.log(t_days) - np.log(pred_T_days)) / scale
        risk_at_t = float(stats.norm.cdf(q))
        
        return {
            "model_id": "baseline",
            "model_version": "v1.0-frozen-519rounds",
            "predicted_survival_days": round(pred_T_days, 1),
            "predicted_survival_years": round(pred_T_days / DAYS_PER_YEAR, 2),
            "time_horizon_years": horizon_years,
            "cumulative_conversion_risk": round(risk_at_t, 4),
            "risk_percentage": f"{risk_at_t * 100:.1f}%",
            "risk_category": "High Risk" if risk_at_t >= 0.5 else "Low Risk",
        }

    def predict_dynamic_luong1(self, features_dict: dict, horizon_years: float = 3.0) -> dict:
        feats = self.feature_configs["dynamic_luong1"]["features"]
        vector = [float(features_dict[f]) for f in feats]
        X = np.array([vector], dtype=np.float32)
        dm = xgb.DMatrix(X, feature_names=feats)
        
        rounds = EXPECTED_HASHES["dynamic_luong1_model"]["rounds"]
        scale = EXPECTED_HASHES["dynamic_luong1_model"]["scale"]
        pred_T_days = float(self.boosters["dynamic_luong1"].predict(dm, iteration_range=(0, rounds))[0])
        
        t_days = float(horizon_years * DAYS_PER_YEAR)
        q = (np.log(t_days) - np.log(pred_T_days)) / scale
        risk_at_t = float(stats.norm.cdf(q))
        
        return {
            "model_id": "dynamic_luong1",
            "model_version": "v2.1-AE-IBS-280rounds",
            "predicted_survival_days": round(pred_T_days, 1),
            "predicted_survival_years": round(pred_T_days / DAYS_PER_YEAR, 2),
            "time_horizon_years": horizon_years,
            "cumulative_conversion_risk": round(risk_at_t, 4),
            "risk_percentage": f"{risk_at_t * 100:.1f}%",
            "risk_category": "High Risk" if risk_at_t >= 0.5 else "Low Risk",
        }

    def predict_dynamic_mri_cascaded(self, stage1_dict: dict, stage2_dict: dict, horizon_years: float = 3.0) -> dict:
        # Stage 1: Screening Risk
        s1_feats = self.feature_configs["dynamic_mri"]["stage1"]["features"]
        X1 = np.array([[float(stage1_dict[f]) for f in s1_feats]], dtype=np.float32)
        dm1 = xgb.DMatrix(X1, feature_names=s1_feats)
        
        r1 = EXPECTED_HASHES["dynamic_mri_stage1"]["rounds"]
        scale1 = EXPECTED_HASHES["dynamic_mri_stage1"]["scale"]
        pred_T_days = float(self.boosters["dynamic_mri_stage1"].predict(dm1, iteration_range=(0, r1))[0])
        
        t_days = float(horizon_years * DAYS_PER_YEAR)
        q = (np.log(t_days) - np.log(pred_T_days)) / scale1
        risk_3y = float(stats.norm.cdf(q))
        is_high_risk = risk_3y >= 0.5
        
        result = {
            "model_id": "dynamic_mri",
            "model_version": "cascaded-two-stage-v1.0",
            "stage1": {
                "screening_gate": "Positive (High Risk)" if is_high_risk else "Negative (Low Risk)",
                "predicted_survival_days": round(pred_T_days, 1),
                "predicted_survival_years": round(pred_T_days / DAYS_PER_YEAR, 2),
                "cumulative_conversion_risk_3y": round(risk_3y, 4),
                "risk_percentage": f"{risk_3y * 100:.1f}%",
                "screening_threshold": 0.5,
            },
            "stage2": None,
        }

        # Stage 2: Conditional Etiology Classification only if high risk
        if is_high_risk:
            s2_feats = self.feature_configs["dynamic_mri"]["stage2"]["features"]
            X2 = np.array([[float(stage2_dict[f]) for f in s2_feats]], dtype=np.float32)
            dm2 = xgb.DMatrix(X2, feature_names=s2_feats)
            
            r2 = EXPECTED_HASHES["dynamic_mri_stage2"]["rounds"]
            prob_raw = float(self.boosters["dynamic_mri_stage2"].predict(dm2, iteration_range=(0, r2))[0])
            
            slope = EXPECTED_HASHES["dynamic_mri_stage2"]["platt_slope"]
            intercept = EXPECTED_HASHES["dynamic_mri_stage2"]["platt_intercept"]
            th_cal = EXPECTED_HASHES["dynamic_mri_stage2"]["calibrated_threshold"]
            
            # Platt Calibration on logit
            prob_raw_clamped = np.clip(prob_raw, 1e-6, 1.0 - 1e-6)
            logit_p = np.log(prob_raw_clamped / (1.0 - prob_raw_clamped))
            prob_cal = float(1.0 / (1.0 + np.exp(-(slope * logit_p + intercept))))
            
            is_AD = prob_cal >= th_cal
            result["stage2"] = {
                "condition": "Evaluated (Stage 1 High Risk Gate passed)",
                "raw_probability_AD": round(prob_raw, 4),
                "calibrated_probability_AD": round(prob_cal, 4),
                "calibrated_threshold": th_cal,
                "predicted_etiology": "Alzheimer's Disease (AD)" if is_AD else "Non-AD / Other Etiology",
                "interpretation": "Conditional etiology probability among high-risk converters; NOT an unconditional population risk."
            }
        else:
            result["stage2"] = {
                "condition": "Skipped (Stage 1 Low Risk - patient not indicated for etiology classification)",
                "predicted_etiology": "Not applicable (Low dementia conversion risk)",
            }
            
        return result

registry = MLModelRegistry()
