"""
Configuration module for CatBoost Dynamic MRI Survival Analysis.
Fully self-contained within this directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from sklearn.model_selection import ParameterSampler

# ==============================================================================
# 1. DIRECTORY PATHS & DISCOVERY (SELF-CONTAINED)
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

# Self-contained local data and audit paths
SELECTED_FOLDS_DIR = PROJECT_ROOT / "data" / "nested_folds_dynamic_mri_selected"
AUDIT_DIR = PROJECT_ROOT / "audit"

# Fallback if needed
if not SELECTED_FOLDS_DIR.exists():
    SELECTED_FOLDS_DIR = WORKSPACE_ROOT / "preprocessing mri dynamic" / "data" / "nested_folds_dynamic_mri_selected"
if not AUDIT_DIR.exists():
    AUDIT_DIR = WORKSPACE_ROOT / "preprocessing mri dynamic" / "audit"

VAL_HOLDOUT_CSV = SELECTED_FOLDS_DIR / "holdouts" / "dynamic_mri_val.csv"
TEST_HOLDOUT_CSV = SELECTED_FOLDS_DIR / "holdouts" / "dynamic_mri_test.csv"

# Artifact output directories
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"

for d in [ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR, PREDICTIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. FEATURE TAXONOMY & SCHEMAS
# ==============================================================================

MANIFEST_CLINICAL = AUDIT_DIR / "clean_clinical_core_manifest.json"
SCHEMA_JSON = AUDIT_DIR / "mri_selected_dataset_schema.json"

if MANIFEST_CLINICAL.exists():
    with open(MANIFEST_CLINICAL, "r", encoding="utf-8") as f:
        _c_manifest = json.load(f)
    CLINICAL_CORE_FEATURES = _c_manifest.get("clinical_core_features", [
        "CDRSUM", "COG_ZSCORE", "ANIMALS", "NACCNE4S", "TRAILB",
        "RACE_White", "NACCAGE", "NACCBMI", "NACCHISP", "EDUC", "years_since_MCI"
    ])
else:
    CLINICAL_CORE_FEATURES = [
        "CDRSUM", "COG_ZSCORE", "ANIMALS", "NACCNE4S", "TRAILB",
        "RACE_White", "NACCAGE", "NACCBMI", "NACCHISP", "EDUC", "years_since_MCI"
    ]

if SCHEMA_JSON.exists():
    with open(SCHEMA_JSON, "r", encoding="utf-8") as f:
        _schema = json.load(f)
    PER_FOLD_PANELS: Dict[str, List[str]] = _schema.get("per_fold_panels", {})
    CONSENSUS_MRI_PANEL: List[str] = _schema.get("consensus_panel", [
        "RMIDTEMP", "LTRTEM", "RPARSOP", "LENT", "RPARTRI"
    ])
    UNION_MRI_FEATURES: List[str] = _schema.get("union_mri_features", [])
else:
    PER_FOLD_PANELS = {
        "outer_fold_1": ["LENT", "RPARHIPM", "RPARTRI", "RCMF", "LFUS"],
        "outer_fold_2": ["LTRTEM", "RPARSOP", "LENT", "RINFTEMM", "LPARHIPM"],
        "outer_fold_3": ["RMIDTEMP", "RPARHIPM", "LPERCAL", "RPARSOP", "RMEDORBM"],
        "outer_fold_4": [],
        "outer_fold_5": ["LPERCALM", "WMHVOL", "RMIDTEMP", "RCMF", "LLATOCC", "RSUPTEM", "LPARHIP", "LLING", "LPARCENM", "LFUS"]
    }
    CONSENSUS_MRI_PANEL = ["RMIDTEMP", "LTRTEM", "RPARSOP", "LENT", "RPARTRI"]
    UNION_MRI_FEATURES = list(set([feat for p in PER_FOLD_PANELS.values() for feat in p]))

ID_AND_TARGET_COLS: List[str] = [
    "NACCID", "LANDMARK_DATE", "MRI_DATE", "event",
    "left_days", "right_days", "left_time", "right_time"
]

# ==============================================================================
# 3. EVALUATION CONSTANTS & TIME GRID
# ==============================================================================

DAYS_PER_YEAR: float = 365.25
T_START: float = 1.0 * DAYS_PER_YEAR
T_END: float = 5.0 * DAYS_PER_YEAR
N_TIME_GRID: int = 99
TIME_GRID: np.ndarray = np.linspace(T_START, T_END, N_TIME_GRID)

HORIZON_1Y_DAYS: float = 1.0 * DAYS_PER_YEAR
HORIZON_2Y_DAYS: float = 2.0 * DAYS_PER_YEAR
HORIZON_3Y_DAYS: float = 3.0 * DAYS_PER_YEAR
HORIZON_4Y_DAYS: float = 4.0 * DAYS_PER_YEAR
HORIZON_5Y_DAYS: float = 5.0 * DAYS_PER_YEAR

OUTER_SPLITS: int = 5
INNER_SPLITS: int = 4
N_BOOTSTRAP: int = 1000
RANDOM_SEED: int = 42

# ==============================================================================
# 4. CATBOOST SURVIVALAFT SPECIFICATIONS
# ==============================================================================

LOCKED_AFT_DISTRIBUTION: str = "Normal"
LOCKED_AFT_SCALE: float = 0.8
MAX_ITERATIONS: int = 800
EARLY_STOPPING_ROUNDS: int = 40

CATBOOST_REF_PARAMS: Dict[str, Any] = {
    "loss_function": f"SurvivalAft:dist={LOCKED_AFT_DISTRIBUTION};scale={LOCKED_AFT_SCALE}",
    "depth": 3,
    "learning_rate": 0.03,
    "l2_leaf_reg": 5.0,
    "random_strength": 1.0,
    "bootstrap_type": "Bernoulli",
    "subsample": 0.8,
    "rsm": 0.8,
    "thread_count": -1,
    "random_seed": RANDOM_SEED,
    "verbose": False,
}

# Parameter space for HPO
CATBOOST_PARAM_SPACE = {
    "depth": [2, 3, 4],
    "learning_rate": [0.02, 0.03, 0.05],
    "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0, 20.0],
    "subsample": [0.7, 0.8, 1.0],
    "random_strength": [0.5, 1.0, 2.0],
    "rsm": [0.7, 0.8, 1.0],
}

CATBOOST_HPO_CONFIGS = list(
    ParameterSampler(CATBOOST_PARAM_SPACE, n_iter=30, random_state=RANDOM_SEED)
)
for idx, cfg in enumerate(CATBOOST_HPO_CONFIGS):
    cfg["config_id"] = idx + 1
    cfg["loss_function"] = f"SurvivalAft:dist={LOCKED_AFT_DISTRIBUTION};scale={LOCKED_AFT_SCALE}"
    cfg["bootstrap_type"] = "Bernoulli"
    cfg["thread_count"] = -1
    cfg["random_seed"] = RANDOM_SEED
    cfg["verbose"] = False
