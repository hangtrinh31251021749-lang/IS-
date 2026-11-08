"""
Target encoding and validation module for CatBoost SurvivalAft on Dynamic MRI.
Strictly implements the official CatBoost SurvivalAft protocol:
  - event == 1: [left_days, right_days]
  - event == 0: [left_days, -1.0]
  - All times in RAW DAYS (strictly no np.log(), no artificial epsilon).
"""

from __future__ import annotations

from typing import List, Sequence
import numpy as np
import pandas as pd
from catboost import Pool


class LabelValidationError(ValueError):
    """Raised when survival targets violate mathematical or protocol constraints."""
    pass


def validate_survival_targets(df: pd.DataFrame, context_name: str = "dataset") -> None:
    """
    Validate interval-censored survival target invariants strictly:
      1. Required columns: 'event', 'left_days', 'right_days'.
      2. event in {0, 1}.
      3. left_days is finite and >= 0.0 (preserves left_days == 0.0 natively).
      4. If event == 1: right_days is finite and right_days > left_days.
      5. If event == 0: right_days == +inf.
      6. No NaN in event, left_days, or right_days.
    Raises LabelValidationError if any violation is detected.
    """
    for col in ("event", "left_days", "right_days"):
        if col not in df.columns:
            raise LabelValidationError(f"[{context_name}] Thiếu cột mục tiêu bắt buộc: '{col}'!")

    event = df["event"].to_numpy()
    left_days = df["left_days"].to_numpy(dtype=float)
    right_days = df["right_days"].to_numpy(dtype=float)

    # 1. Kiểm tra NaN & tính hợp lệ của event
    if np.isnan(event).any():
        raise LabelValidationError(f"[{context_name}] Cột 'event' chứa giá trị NaN!")
    if not np.isin(event, [0, 1]).all():
        unique_invalid = set(np.unique(event)) - {0, 1}
        raise LabelValidationError(f"[{context_name}] Cột 'event' chứa giá trị không hợp lệ: {unique_invalid}!")

    # 2. Kiểm tra left_days
    if not np.isfinite(left_days).all():
        n_bad = int((~np.isfinite(left_days)).sum())
        raise LabelValidationError(f"[{context_name}] Cột 'left_days' chứa {n_bad} giá trị không hữu hạn!")
    if (left_days < 0.0).any():
        n_neg = int((left_days < 0.0).sum())
        raise LabelValidationError(f"[{context_name}] Cột 'left_days' chứa {n_neg} giá trị âm!")

    # 3. Kiểm tra right_days cho ca event == 1
    is_event = (event == 1)
    if is_event.any():
        ev_left = left_days[is_event]
        ev_right = right_days[is_event]

        if not np.isfinite(ev_right).all():
            n_inf = int((~np.isfinite(ev_right)).sum())
            raise LabelValidationError(f"[{context_name}] Có {n_inf} ca event==1 nhưng right_days không hữu hạn!")

        if (ev_right <= ev_left).any():
            n_inv = int((ev_right <= ev_left).sum())
            raise LabelValidationError(f"[{context_name}] Có {n_inv} ca event==1 nhưng right_days <= left_days!")

    # 4. Kiểm tra right_days cho ca event == 0
    is_censored = (event == 0)
    if is_censored.any():
        cens_right = right_days[is_censored]
        is_pos_inf = np.isposinf(cens_right)
        if not is_pos_inf.all():
            n_not_inf = int((~is_pos_inf).sum())
            raise LabelValidationError(f"[{context_name}] Có {n_not_inf} ca event==0 nhưng right_days không phải +inf!")


def encode_catboost_aft_targets(df: pd.DataFrame, context_name: str = "dataset") -> np.ndarray:
    """
    Encode survival targets into CatBoost SurvivalAft label matrix:
      Shape: (n_samples, 2)
      Column 0: lower bound (left_days in raw days)
      Column 1: upper bound (right_days in raw days for event==1, -1.0 for event==0)
    """
    validate_survival_targets(df, context_name=context_name)

    n_samples = len(df)
    left_days = df["left_days"].to_numpy(dtype=np.float64)
    right_days = df["right_days"].to_numpy(dtype=np.float64)
    event = df["event"].to_numpy(dtype=np.int32)

    catboost_labels = np.empty((n_samples, 2), dtype=np.float64)
    catboost_labels[:, 0] = left_days

    # Converter: [left_days, right_days]
    event_mask = (event == 1)
    catboost_labels[event_mask, 1] = right_days[event_mask]

    # Right-censored: [left_days, -1.0]
    censored_mask = (event == 0)
    catboost_labels[censored_mask, 1] = -1.0

    return catboost_labels


def build_catboost_pool(
    df: pd.DataFrame,
    features: Sequence[str],
    context_name: str = "dataset",
) -> Pool:
    """
    Construct a CatBoost Pool with properly encoded survival targets and features.
    """
    for f in features:
        if f not in df.columns:
            raise KeyError(f"[{context_name}] Feature '{f}' not found in dataframe columns!")

    X = df[list(features)].copy()
    y = encode_catboost_aft_targets(df, context_name=context_name)
    return Pool(data=X, label=y, feature_names=list(features))
