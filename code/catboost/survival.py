"""
Survival probability computation and prediction conversion module for CatBoost SurvivalAft
on Dynamic MRI.
Strictly implements:
  - RawFormulaVal conversion z = (ln(t) - a(x)) / scale
  - Cumulative incidence / risk F(t|x) = 1 - S(t|x)
  - Mathematical monotonicity and finite bounds verification
"""

from __future__ import annotations

from typing import Optional, Sequence, Union
import numpy as np
import pandas as pd
import scipy.stats as stats
from catboost import CatBoostRegressor, Pool

try:
    from catboost_dynamic_mri.config import TIME_GRID, DAYS_PER_YEAR, LOCKED_AFT_SCALE
except ImportError:
    from config import TIME_GRID, DAYS_PER_YEAR, LOCKED_AFT_SCALE

LN_LN_2: float = float(np.log(np.log(2.0)))


def compute_survival_from_log_location(
    log_location_a: np.ndarray,
    time_grid_days: np.ndarray,
    scale: float = LOCKED_AFT_SCALE,
    distribution: str = "Normal",
) -> np.ndarray:
    """
    Vectorized computation of survival probabilities S(t|x) from log-location parameter a(x).
    
    Parameters:
      log_location_a: shape (n_samples,) - RawFormulaVal a(x) on log-time scale.
      time_grid_days: shape (n_time_points,) - Evaluation time grid in days from current landmark.
      scale: scale parameter sigma (default 0.8).
      distribution: "Normal", "Logistic", or "Extreme" (case-insensitive).

    Returns:
      surv_matrix: shape (n_samples, n_time_points) with values in [0, 1].
    """
    if not np.all(np.isfinite(log_location_a)):
        raise ValueError("log_location_a chứa giá trị không hữu hạn (NaN/Inf)!")
    if not np.all(time_grid_days > 0.0):
        raise ValueError("time_grid_days phải hoàn toàn dương (> 0)!")
    if scale <= 0.0:
        raise ValueError(f"scale phải dương, nhận được: {scale}")

    a = np.asarray(log_location_a, dtype=np.float64)[:, None]      # (n, 1)
    t = np.asarray(time_grid_days, dtype=np.float64)[None, :]      # (1, m)
    ln_t = np.log(t)                                               # (1, m)

    # Standardized residual z = (ln(t) - a) / scale
    z = (ln_t - a) / scale                                         # (n, m)

    dist_lower = distribution.strip().lower()
    if dist_lower == "normal":
        # S(t|x) = 1 - Phi(z) = norm.sf(z)
        surv = stats.norm.sf(z)
    elif dist_lower == "logistic":
        # S(t|x) = 1 / (1 + exp(z))
        z_clipped = np.clip(z, -60.0, 60.0)
        surv = 1.0 / (1.0 + np.exp(z_clipped))
    elif dist_lower == "extreme":
        # S(t|x) = exp(-exp(z))
        z_clipped = np.clip(z, -60.0, 60.0)
        surv = np.exp(-np.exp(z_clipped))
    else:
        raise ValueError(f"Phân phối không được hỗ trợ: '{distribution}'. Chọn: 'Normal', 'Logistic', 'Extreme'.")

    surv = np.clip(surv, 0.0, 1.0)

    # Invariants verification
    if not np.all(np.isfinite(surv)):
        raise ValueError("surv_matrix chứa giá trị không hữu hạn!")
    if not np.all((surv >= 0.0) & (surv <= 1.0)):
        raise ValueError("surv_matrix vi phạm miền giá trị [0, 1]!")

    # Monotonicity: S(t) must be non-increasing with respect to t
    diffs = np.diff(surv, axis=1)
    if np.any(diffs > 1e-6):
        max_violation = float(np.max(diffs))
        raise ValueError(f"Hàm sống sót S(t) bị vi phạm tính đơn điệu không tăng! Max diff = {max_violation}")

    return surv


def compute_predicted_median_days(
    log_location_a: np.ndarray,
    scale: float = LOCKED_AFT_SCALE,
    distribution: str = "Normal",
) -> np.ndarray:
    """
    Compute exact predicted median survival time T_median(x) in days.
      - Normal / Logistic: exp(a(x))
      - Extreme: exp(a(x) + scale * ln(ln(2)))
    """
    dist_lower = distribution.strip().lower()
    if dist_lower in ("normal", "logistic"):
        return np.exp(log_location_a)
    elif dist_lower == "extreme":
        return np.exp(log_location_a + scale * LN_LN_2)
    else:
        raise ValueError(f"Unsupported distribution: '{distribution}'")


def predict_catboost_survival(
    model: CatBoostRegressor,
    df: pd.DataFrame,
    features: Sequence[str],
    time_grid_days: np.ndarray = TIME_GRID,
    scale: float = LOCKED_AFT_SCALE,
    distribution: str = "Normal",
) -> np.ndarray:
    """
    End-to-end survival probability matrix computation for CatBoostRegressor.
    Returns: surv_matrix with shape (n_samples, len(time_grid_days))
    """
    X = df[list(features)].copy()
    pool = Pool(data=X, feature_names=list(features))
    # Predict location parameter a(x) via RawFormulaVal
    log_location_a = model.predict(pool, prediction_type="RawFormulaVal")
    return compute_survival_from_log_location(
        log_location_a=log_location_a,
        time_grid_days=time_grid_days,
        scale=scale,
        distribution=distribution,
    )
