"""
Rigorous survival evaluation metrics for Dynamic MRI.
Implements:
  - AE-IBS (Ambiguous-Exclusion Integrated Brier Score) on [1y, 5y] grid
  - IPCW-IBS (Inverse Probability of Censoring Weighting with Kaplan-Meier G(t))
  - Annual Brier scores at 1y, 2y, 3y, 4y, 5y
  - Harrell's Concordance Index (C-index)
  - Time-Dependent ROC-AUC and Calibration at 3 years
  - Paired Patient-Clustered Bootstrap (1,000 replicates at NACCID level)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.integrate import trapezoid

try:
    from catboost_dynamic_mri.config import (
        DAYS_PER_YEAR,
        TIME_GRID,
        LOCKED_AFT_SCALE,
        LOCKED_AFT_DISTRIBUTION,
        N_BOOTSTRAP,
        RANDOM_SEED,
    )
except ImportError:
    from config import (
        DAYS_PER_YEAR,
        TIME_GRID,
        LOCKED_AFT_SCALE,
        LOCKED_AFT_DISTRIBUTION,
        N_BOOTSTRAP,
        RANDOM_SEED,
    )


def validate_evaluator_inputs(
    df: pd.DataFrame,
    surv_matrix: np.ndarray,
    time_grid: np.ndarray,
    tol: float = 1e-6,
) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df phải là pd.DataFrame, nhận được: {type(df)}")
    if not isinstance(surv_matrix, np.ndarray):
        raise TypeError(f"surv_matrix phải là np.ndarray, nhận được: {type(surv_matrix)}")
    if not isinstance(time_grid, np.ndarray):
        raise TypeError(f"time_grid phải là np.ndarray, nhận được: {type(time_grid)}")

    if time_grid.ndim != 1 or len(time_grid) < 2:
        raise ValueError("time_grid phải là mảng 1D có ít nhất 2 điểm!")
    if not np.all(np.isfinite(time_grid)) or np.any(time_grid <= 0):
        raise ValueError("time_grid chứa giá trị không hợp lệ (NaN/<=0)!")
    if np.any(np.diff(time_grid) <= 0):
        raise ValueError("time_grid phải tăng nghiêm ngặt!")

    if surv_matrix.ndim != 2:
        raise ValueError(f"surv_matrix phải có 2 chiều, nhận được: {surv_matrix.shape}")
    if len(df) != surv_matrix.shape[0] or len(time_grid) != surv_matrix.shape[1]:
        raise ValueError(
            f"Kích thước không khớp: df={len(df)}, surv_matrix={surv_matrix.shape}, grid={len(time_grid)}"
        )
    if not np.all(np.isfinite(surv_matrix)):
        raise ValueError("surv_matrix chứa NaN hoặc Inf!")
    if np.any(surv_matrix < -tol) or np.any(surv_matrix > 1.0 + tol):
        raise ValueError("surv_matrix vi phạm miền giá trị [0, 1]!")

    for col in ["left_days", "right_days"]:
        if col not in df.columns:
            raise ValueError(f"df thiếu cột '{col}'!")


def compute_ae_ibs(
    df: pd.DataFrame,
    surv_matrix: np.ndarray,
    time_grid: np.ndarray = TIME_GRID,
    row_weights: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Ambiguous-Exclusion Integrated Brier Score (AE-IBS) on time grid [1.0y, 5.0y].
    Excludes subjects whose interval-censoring spans the time horizon (left < t < right).
    """
    validate_evaluator_inputs(df, surv_matrix, time_grid)
    left = df["left_days"].to_numpy(dtype=float)[:, None]
    right = df["right_days"].to_numpy(dtype=float)[:, None]
    T = time_grid[None, :]

    # Ambiguous case: left < T < right (uncertain if event occurred before or after T)
    ambiguous_mask = (left < T) & (right > T)
    usable_weight = 1.0 - ambiguous_mask.astype(float)

    if row_weights is not None:
        rw = np.asarray(row_weights, dtype=float).ravel()[:, None]
        usable_weight = usable_weight * rw

    # True survival status: 1 if still MCI at T (left >= T and right > T), 0 if dementia before/at T
    true_status = ((left >= T) & (right > T)).astype(float)

    sq_err = np.square(surv_matrix - true_status) * usable_weight
    sum_w = np.sum(usable_weight, axis=0)

    bs_grid = np.divide(np.sum(sq_err, axis=0), sum_w, out=np.full_like(sum_w, np.nan), where=sum_w > 0)
    if not np.all(np.isfinite(bs_grid)):
        raise ValueError("Phát hiện NaN trong tính toán AE-IBS grid!")

    ibs = float(trapezoid(bs_grid, time_grid) / (time_grid[-1] - time_grid[0]))

    # Horizon Brier scores
    idx_1y = int(np.argmin(np.abs(time_grid - 1.0 * DAYS_PER_YEAR)))
    idx_3y = int(np.argmin(np.abs(time_grid - 3.0 * DAYS_PER_YEAR)))
    idx_5y = int(np.argmin(np.abs(time_grid - 5.0 * DAYS_PER_YEAR)))

    info = {
        "n_total": len(df),
        "n_usable_1y": int(np.sum((left[:, 0] >= 1 * DAYS_PER_YEAR) | (right[:, 0] <= 1 * DAYS_PER_YEAR))),
        "n_usable_3y": int(np.sum((left[:, 0] >= 3 * DAYS_PER_YEAR) | (right[:, 0] <= 3 * DAYS_PER_YEAR))),
        "n_usable_5y": int(np.sum((left[:, 0] >= 5 * DAYS_PER_YEAR) | (right[:, 0] <= 5 * DAYS_PER_YEAR))),
        "bs_1y": float(bs_grid[idx_1y]),
        "bs_3y": float(bs_grid[idx_3y]),
        "bs_5y": float(bs_grid[idx_5y]),
    }
    return ibs, info


def fit_km_censoring(df_train: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Kaplan-Meier censoring distribution G(t) = P(C > t) on training cohort."""
    ev = df_train["event"].astype(int).values
    t_obs = np.where(ev == 0, df_train["left_days"].astype(float).values, df_train["right_days"].astype(float).values)
    c_ind = 1 - ev  # 1 = censored

    uniq_t = np.sort(np.unique(t_obs[t_obs >= 0]))
    km_t = [0.0]
    km_g = [1.0]
    g_curr = 1.0
    for t_val in uniq_t:
        at_risk = np.sum(t_obs >= t_val)
        d_cens = np.sum((t_obs == t_val) & (c_ind == 1))
        if at_risk > 0 and d_cens > 0:
            g_curr *= (1.0 - d_cens / float(at_risk))
        km_t.append(float(t_val))
        km_g.append(float(max(g_curr, 0.05)))
    return np.array(km_t), np.array(km_g)


def eval_km_g(km_t: np.ndarray, km_g: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(km_t, t_query, side="right") - 1
    idx = np.clip(idx, 0, len(km_g) - 1)
    return km_g[idx]


def compute_ipcw_ibs(
    df_val: pd.DataFrame,
    surv_matrix: np.ndarray,
    km_t: np.ndarray,
    km_g: np.ndarray,
    log_location_a: Optional[np.ndarray] = None,
    scale: float = LOCKED_AFT_SCALE,
    distribution: str = "Normal",
    time_grid: np.ndarray = TIME_GRID,
) -> Tuple[float, np.ndarray]:
    """IPCW-IBS with Kaplan-Meier censoring distribution."""
    validate_evaluator_inputs(df_val, surv_matrix, time_grid)
    left = df_val["left_days"].to_numpy(dtype=float)[:, None]
    right = df_val["right_days"].to_numpy(dtype=float)[:, None]
    ev = df_val["event"].to_numpy(dtype=int)[:, None]
    T = time_grid[None, :]

    is_event_by_t = (ev == 1) & (right <= T)
    is_survivor = (left >= T) & (right > T)
    is_interval_ambig = (ev == 1) & (left < T) & (right > T)

    g_at_left = eval_km_g(km_t, km_g, left[:, 0])[:, None]
    g_at_grid = eval_km_g(km_t, km_g, time_grid)[None, :]

    if log_location_a is not None:
        a = log_location_a[:, None]
        def _get_cdf(t_arr):
            finite_t = np.where(np.isfinite(t_arr) & (t_arr > 0), t_arr, 1.0)
            z = (np.log(finite_t) - a) / scale
            s = stats.norm.sf(z)
            return np.where(t_arr <= 0, 1.0, np.where(~np.isfinite(t_arr), 0.0, s))

        s_t = _get_cdf(T)
        s_l = _get_cdf(left)
        s_r = _get_cdf(np.where(np.isposinf(right), 1e12, right))
        den = np.maximum(s_l - s_r, 1e-12)
        w_cond = np.clip((s_t - s_r) / den, 0.0, 1.0)
    else:
        diff_t = np.maximum(right - left, 1e-6)
        w_cond = np.clip((right - T) / diff_t, 0.0, 1.0)

    sq_err_det = np.square(surv_matrix - is_survivor.astype(float))
    sq_err_amb = w_cond * np.square(1.0 - surv_matrix) + (1.0 - w_cond) * np.square(surv_matrix)
    sq_err_raw = np.where(is_interval_ambig, sq_err_amb, sq_err_det)

    ipcw_w = np.where(
        is_survivor, 1.0 / g_at_grid,
        np.where(is_event_by_t | is_interval_ambig, 1.0 / g_at_left, 0.0)
    )
    sq_err = sq_err_raw * ipcw_w
    sum_w = np.sum(ipcw_w, axis=0)
    bs_ipcw_grid = np.divide(np.sum(sq_err, axis=0), sum_w, out=np.full_like(sum_w, np.nan), where=sum_w > 0)
    ipcw_ibs = float(trapezoid(bs_ipcw_grid, time_grid) / (time_grid[-1] - time_grid[0]))
    return ipcw_ibs, bs_ipcw_grid


def compute_c_index_and_auc3y(
    df: pd.DataFrame,
    pred_risk: np.ndarray,
    surv_matrix: np.ndarray,
    time_grid: np.ndarray = TIME_GRID,
) -> Dict[str, Any]:
    """
    Harrell's C-index for interval-censored data, plus Time-dependent ROC-AUC at 3 years.
    """
    left = df["left_days"].to_numpy(dtype=float)
    right = df["right_days"].to_numpy(dtype=float)
    ev = df["event"].to_numpy(dtype=int)

    # C-index: Pairs where i had event and R_i < L_j
    comp_mask = (ev[:, None] == 1) & (right[:, None] < left[None, :])
    comparable = float(np.sum(comp_mask))
    if comparable > 0:
        # Higher predicted risk -> earlier event
        diff_risk = pred_risk[:, None] - pred_risk[None, :]
        concordant = float(np.sum((diff_risk > 0) & comp_mask) + 0.5 * np.sum((diff_risk == 0) & comp_mask))
        c_index = float(concordant / comparable)
    else:
        c_index = np.nan

    # AUC at 3 years (t = 1095.75 days)
    idx_3y = int(np.argmin(np.abs(time_grid - 3.0 * DAYS_PER_YEAR)))
    t_3y = float(time_grid[idx_3y])
    risk_3y = 1.0 - surv_matrix[:, idx_3y]

    cases_mask = (ev == 1) & (right <= t_3y)
    ctrls_mask = (left >= t_3y) & (~cases_mask)
    r_cases = risk_3y[cases_mask]
    r_ctrls = risk_3y[ctrls_mask]

    if len(r_cases) > 0 and len(r_ctrls) > 0:
        diff = r_cases[:, None] - r_ctrls[None, :]
        u_stat = np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
        auc_3y = float(u_stat / (len(r_cases) * len(r_ctrls)))
    else:
        auc_3y = np.nan

    usable_3y = cases_mask | ctrls_mask
    if np.sum(usable_3y) > 0:
        obs_rate_3y = float(np.mean(cases_mask[usable_3y].astype(float)))
        pred_rate_3y = float(np.mean(risk_3y[usable_3y]))
        calib_diff_3y = pred_rate_3y - obs_rate_3y
    else:
        obs_rate_3y = pred_rate_3y = calib_diff_3y = np.nan

    return {
        "c_index": c_index,
        "comparable_pairs": int(comparable),
        "auc_3y": auc_3y,
        "obs_event_rate_3y": obs_rate_3y,
        "pred_risk_3y": pred_rate_3y,
        "calib_diff_3y": calib_diff_3y,
    }


def compute_all_brier_scores(
    df: pd.DataFrame,
    surv_matrix: np.ndarray,
    time_grid: np.ndarray = TIME_GRID,
) -> Dict[str, float]:
    """Compute annual Brier scores at 1y, 2y, 3y, 4y, 5y."""
    left = df["left_days"].to_numpy(dtype=float)[:, None]
    right = df["right_days"].to_numpy(dtype=float)[:, None]
    res = {}
    for y in [1, 2, 3, 4, 5]:
        target_days = y * DAYS_PER_YEAR
        idx = int(np.argmin(np.abs(time_grid - target_days)))
        t_val = time_grid[idx]

        mask = (left < t_val) & (right > t_val)
        w = 1.0 - mask.astype(float)
        y_true = ((left >= t_val) & (right > t_val)).astype(float)

        s_hat = surv_matrix[:, idx:idx+1]
        sq_err = np.square(s_hat - y_true) * w
        sum_w = np.sum(w)
        res[f"bs_{y}y"] = float(np.sum(sq_err) / sum_w) if sum_w > 0 else np.nan
    return res


def paired_cluster_bootstrap(
    df_val: pd.DataFrame,
    surv_m1: np.ndarray,
    log_loc_m1: np.ndarray,
    surv_m2: np.ndarray,
    log_loc_m2: np.ndarray,
    df_train: pd.DataFrame,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Paired Patient-Clustered Bootstrap at NACCID patient level (1,000 replicates).
    Compares Model 1 (Clinical Core) vs Model 2 (Clinical + MRI).
    """
    rng = np.random.RandomState(seed)
    km_t, km_g = fit_km_censoring(df_train)

    unique_pts = df_val["NACCID"].unique()
    n_pts = len(unique_pts)
    pt_to_rows = {pt: np.where(df_val["NACCID"].values == pt)[0] for pt in unique_pts}

    delta_ae_list = []
    delta_ipcw_list = []
    delta_c_list = []
    m1_ae_list, m2_ae_list = [], []

    risk_m1 = -log_loc_m1
    risk_m2 = -log_loc_m2

    for _ in range(n_boot):
        sampled_pts = rng.choice(unique_pts, size=n_pts, replace=True)
        row_idx = np.concatenate([pt_to_rows[pt] for pt in sampled_pts])
        df_b = df_val.iloc[row_idx].reset_index(drop=True)

        s1_b, l1_b = surv_m1[row_idx], log_loc_m1[row_idx]
        s2_b, l2_b = surv_m2[row_idx], log_loc_m2[row_idx]
        r1_b, r2_b = risk_m1[row_idx], risk_m2[row_idx]

        try:
            ae1, _ = compute_ae_ibs(df_b, s1_b)
            ae2, _ = compute_ae_ibs(df_b, s2_b)
            if np.isfinite(ae1) and np.isfinite(ae2):
                m1_ae_list.append(ae1)
                m2_ae_list.append(ae2)
                delta_ae_list.append(ae2 - ae1)  # negative means M2 is better (lower error)
        except Exception:
            pass

        try:
            ipcw1, _ = compute_ipcw_ibs(df_b, s1_b, km_t, km_g, log_location_a=l1_b)
            ipcw2, _ = compute_ipcw_ibs(df_b, s2_b, km_t, km_g, log_location_a=l2_b)
            if np.isfinite(ipcw1) and np.isfinite(ipcw2):
                delta_ipcw_list.append(ipcw2 - ipcw1)
        except Exception:
            pass

        try:
            c1_res = compute_c_index_and_auc3y(df_b, r1_b, s1_b)
            c2_res = compute_c_index_and_auc3y(df_b, r2_b, s2_b)
            c1 = c1_res.get("c_index")
            c2 = c2_res.get("c_index")
            if c1 is not None and c2 is not None and np.isfinite(c1) and np.isfinite(c2):
                delta_c_list.append(c2 - c1)  # positive means M2 is better
        except Exception:
            pass

    def _calc_stats(arr):
        v = np.array(arr, dtype=float)
        if len(v) < 10:
            return {"mean": None, "se": None, "ci95": None}
        return {
            "mean": float(np.mean(v)),
            "se": float(np.std(v, ddof=1)),
            "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
        }

    # Two-sided p-value for AE-IBS difference
    v_ae = np.array(delta_ae_list, dtype=float)
    if len(v_ae) >= 10:
        p_less = float(np.mean(v_ae <= 0.0))
        p_more = float(np.mean(v_ae >= 0.0))
        p_val_two_sided = float(min(1.0, 2.0 * min(p_less, p_more)))
    else:
        p_val_two_sided = None

    stat_ae = _calc_stats(delta_ae_list)
    stat_ae["p_value_two_sided"] = p_val_two_sided

    return {
        "n_bootstrap": len(delta_ae_list),
        "n_clusters_patients": int(n_pts),
        "delta_ae_ibs": stat_ae,
        "delta_ipcw_ibs": _calc_stats(delta_ipcw_list),
        "delta_c_index": _calc_stats(delta_c_list),
        "m1_ae_ibs_ci95": [float(np.percentile(m1_ae_list, 2.5)), float(np.percentile(m1_ae_list, 97.5))] if len(m1_ae_list) >= 10 else None,
        "m2_ae_ibs_ci95": [float(np.percentile(m2_ae_list, 2.5)), float(np.percentile(m2_ae_list, 97.5))] if len(m2_ae_list) >= 10 else None,
    }
