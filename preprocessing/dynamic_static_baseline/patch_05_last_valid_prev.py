#!/usr/bin/env python3
"""
patch_05_last_valid_prev.py
===========================
Patches all 50 M2 Dynamic Fold files and 2 M2 Holdout files (+ 2 root mirrors) in Data v2:
  1. Strictly imports `SPECIAL_CODES_MAP`, `VALID_RANGES`, `TARGET_COLS`, `clean_clinical_series`,
     `assert_targets_and_keys_unchanged`, and `validate_survival_targets` from `cog_harmonization.py`
     (single source of truth; no fallback re-definitions).
  2. Cleans sentinel codes in `ANIMALS`, `TRAILA`, `TRAILB`, `CDRSUM` and recomputes synchronized
     longitudinal trajectory features (`_prev`, `_from_baseline` anchored at `num_previous_visits == 0`,
     and `_slope` strictly requiring `prev_valid_date < current_date`, `dt_years > 0`) using the
     controlled-restored clinical observations.
  3. Rejects any duplicate `(NACCID, VISITDATE)` rows and preserves exact row ordering and survival targets.
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(os.environ.get("DATA_V2_ROOT_DIR", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cog_harmonization import (
    SPECIAL_CODES_MAP,
    VALID_RANGES,
    TARGET_COLS,
    clean_clinical_series,
    assert_targets_and_keys_unchanged,
    validate_survival_targets,
)

VARS_TO_UPDATE: List[str] = ["ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]


def update_last_valid_prev(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean sentinel codes and recompute synchronized (prev, from_baseline, slope)
    for ANIMALS, TRAILA, TRAILB, CDRSUM in a dynamic landmark DataFrame.
    Strictly enforces:
      - No duplicate (NACCID, VISITDATE) pairs
      - prev_valid_date < current VISITDATE (dt_years > 0)
      - Baseline anchor strictly at num_previous_visits == 0
      - Original row order preservation
    """
    work = df.copy()
    work["__orig_order"] = np.arange(len(work))
    work["__vd"] = pd.to_datetime(work["VISITDATE"], errors="raise")

    if work.duplicated(subset=["NACCID", "__vd"]).any():
        raise AssertionError("Duplicate (NACCID, VISITDATE) rows detected in dynamic dataframe!")

    work = work.sort_values(["NACCID", "__orig_order"], kind="mergesort").sort_values(
        ["NACCID", "__vd"], kind="mergesort"
    ).reset_index(drop=True)

    for var in VARS_TO_UPDATE:
        if var not in work.columns:
            continue
        cleaned = clean_clinical_series(work[var], var)
        work[var] = cleaned

        valid_val = cleaned.where(cleaned.notna())
        valid_date = work["__vd"].where(cleaned.notna())

        prev_val = (
            valid_val.groupby(work["NACCID"], sort=False)
            .ffill()
            .groupby(work["NACCID"], sort=False)
            .shift(1)
        )
        prev_date = (
            valid_date.groupby(work["NACCID"], sort=False)
            .ffill()
            .groupby(work["NACCID"], sort=False)
            .shift(1)
        )

        dt_years = (work["__vd"] - prev_date).dt.days / 365.25
        valid_prev_mask = prev_val.notna() & prev_date.notna() & (dt_years > 0)
        prev_val = prev_val.where(valid_prev_mask, np.nan)

        if f"{var}_prev" in work.columns:
            work[f"{var}_prev"] = prev_val

        if f"{var}_from_baseline" in work.columns:
            base_rows = work[work["num_previous_visits"] == 0]
            base_map = dict(zip(base_rows["NACCID"], base_rows[var]))
            work[f"{var}_from_baseline"] = cleaned - work["NACCID"].map(base_map)

        if f"{var}_slope" in work.columns:
            slope = np.where(
                valid_prev_mask & cleaned.notna(),
                (cleaned - prev_val) / dt_years,
                np.nan,
            )
            work[f"{var}_slope"] = slope

    work = work.sort_values("__orig_order", kind="mergesort").reset_index(drop=True)
    work = work.drop(columns=["__orig_order", "__vd"])
    return work


def process_file(fpath: Path, canonical_cols: List[str], label: str) -> Dict[str, Dict[str, int]]:
    df_orig = pd.read_csv(fpath)
    df_new = update_last_valid_prev(df_orig)

    assert list(df_new.columns) == canonical_cols and len(df_new.columns) == 58, (
        f"[{label}] Schema mismatch: got {len(df_new.columns)} cols"
    )
    assert_targets_and_keys_unchanged(df_new, df_orig, label=label)
    validate_survival_targets(df_new, label=label)

    stats: Dict[str, Dict[str, int]] = {}
    for var in VARS_TO_UPDATE:
        old_val = pd.to_numeric(df_orig[var], errors="coerce")
        new_val = df_new[var]
        old_prev = pd.to_numeric(df_orig[f"{var}_prev"], errors="coerce")
        new_prev = df_new[f"{var}_prev"]
        old_sl = pd.to_numeric(df_orig[f"{var}_slope"], errors="coerce")
        new_sl = df_new[f"{var}_slope"]

        sentinel_cleaned = int((old_val.notna() & new_val.isna()).sum())
        recovered_prev = int((old_prev.isna() & new_prev.notna()).sum())
        prev_changed = int(
            (~((old_prev.isna() & new_prev.isna()) | np.isclose(old_prev.fillna(-999), new_prev.fillna(-999), atol=1e-9))).sum()
        )
        slope_changed = int(
            (~((old_sl.isna() & new_sl.isna()) | np.isclose(old_sl.fillna(-999), new_sl.fillna(-999), atol=1e-9))).sum()
        )
        stats[var] = {
            "recovered": recovered_prev,
            "prev_changed": prev_changed,
            "sentinel_cleaned": sentinel_cleaned,
            "slope_changed": slope_changed,
        }

    df_new.to_csv(fpath, index=False)
    return stats


def run_self_test() -> None:
    """Synthetic unit tests for sentinel cleaning and last-valid trajectory synchronization."""
    syn = pd.DataFrame({
        "NACCID": ["P1", "P1", "P1"],
        "VISITDATE": ["2020-01-01", "2021-01-01", "2022-01-01"],
        "num_previous_visits": [0, 1, 2],
        "ANIMALS": [10.0, 96.0, 15.0],
        "ANIMALS_prev": [np.nan, 10.0, 96.0],
        "ANIMALS_from_baseline": [0.0, 86.0, 5.0],
        "ANIMALS_slope": [np.nan, 86.0, -81.0],
        "TRAILA": [33.0, 996.0, 45.0],
        "TRAILA_prev": [np.nan, 33.0, 996.0],
        "TRAILA_from_baseline": [0.0, 963.0, 12.0],
        "TRAILA_slope": [np.nan, 963.0, -951.0],
        "TRAILB": [88.0, 998.0, 111.0],
        "TRAILB_prev": [np.nan, 88.0, 998.0],
        "TRAILB_from_baseline": [0.0, 910.0, 23.0],
        "TRAILB_slope": [np.nan, 910.0, -887.0],
        "CDRSUM": [1.0, np.nan, 2.5],
        "CDRSUM_prev": [np.nan, 1.0, np.nan],
        "CDRSUM_from_baseline": [0.0, np.nan, 1.5],
        "CDRSUM_slope": [np.nan, np.nan, np.nan],
    })
    out = update_last_valid_prev(syn)
    dt_0_2 = (pd.Timestamp("2022-01-01") - pd.Timestamp("2020-01-01")).days / 365.25
    assert np.isnan(out.loc[1, "ANIMALS"]) and out.loc[2, "ANIMALS_prev"] == 10.0
    assert np.isclose(out.loc[2, "ANIMALS_slope"], (15.0 - 10.0) / dt_0_2, atol=1e-12)
    assert out.loc[0, "TRAILB"] == 88.0 and np.isnan(out.loc[1, "TRAILB"]) and out.loc[2, "TRAILB_prev"] == 88.0
    assert np.isclose(out.loc[2, "TRAILB_slope"], (111.0 - 88.0) / dt_0_2, atol=1e-12)
    assert out.loc[2, "CDRSUM_prev"] == 1.0 and np.isclose(out.loc[2, "CDRSUM_slope"], (2.5 - 1.0) / dt_0_2, atol=1e-12)
    print("[PASS] patch_05_last_valid_prev.py synthetic unit tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch 05: Clean sentinels and update last-valid prev & slope")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic unit tests only")
    parser.add_argument("--root-dir", type=str, default=os.environ.get("DATA_V2_ROOT_DIR", str(BASE)),
                        help="Project or staging directory root")
    args = parser.parse_args()

    run_self_test()
    if args.self_test:
        return

    root_dir = Path(args.root_dir).resolve()
    dyn_root = root_dir / "nested_folds_dynamic-20261004T135328Z-1-001"
    dyn_dir = dyn_root / "nested_folds_dynamic"
    holdout_dir = dyn_dir / "holdouts"

    print("=" * 80)
    print("PATCH 05 (Data v2): SENTINEL CLEANING + LAST-VALID PREV & SLOPE SYNCHRONIZATION")
    print(f"  Root directory: {root_dir}")
    print("=" * 80)

    sample_file = dyn_dir / "outer_fold_1" / "outer_train.csv"
    canonical_cols = pd.read_csv(sample_file, nrows=1).columns.tolist()
    assert len(canonical_cols) == 58, f"Expected 58 cols, got {len(canonical_cols)}"

    fold_files = sorted(dyn_dir.glob("outer_fold_*/*.csv"))
    assert len(fold_files) == 50, f"Expected 50 fold files, got {len(fold_files)}"

    totals = {v: {"recovered": 0, "prev_changed": 0, "sentinel_cleaned": 0, "slope_changed": 0} for v in VARS_TO_UPDATE}
    outer_val_totals = {v: {"recovered": 0, "prev_changed": 0, "sentinel_cleaned": 0, "slope_changed": 0} for v in VARS_TO_UPDATE}

    for fpath in fold_files:
        label = f"{fpath.parent.name}/{fpath.name}"
        st = process_file(fpath, canonical_cols, label)
        for v in VARS_TO_UPDATE:
            for k in totals[v]:
                totals[v][k] += st[v][k]
                if fpath.name == "outer_val.csv":
                    outer_val_totals[v][k] += st[v][k]

    print("  + Updated all 50 dynamic fold files.")
    print("    [Unique DEV cohort across 5 outer_val folds (18,472 landmarks)]:")
    for v in VARS_TO_UPDATE:
        print(f"      {v}: prev_recovered={outer_val_totals[v]['recovered']:,}, "
              f"prev_changed={outer_val_totals[v]['prev_changed']:,}, "
              f"slope_changed={outer_val_totals[v]['slope_changed']:,}")

    holdout_files = {
        "val": holdout_dir / "dynamic_val_cogzscore.csv",
        "test": holdout_dir / "dynamic_test_cogzscore.csv",
    }
    for split, fpath in holdout_files.items():
        st = process_file(fpath, canonical_cols, f"holdout_{split}")
        mirror_path = dyn_root / f"dynamic_{split}_cogzscore.csv"
        shutil.copy2(fpath, mirror_path)
        print(f"  + Updated holdout {split.upper()} and synced mirror: {mirror_path.name}")
        for v in VARS_TO_UPDATE:
            print(f"      {v}: prev_recovered={st[v]['recovered']:,}, "
                  f"prev_changed={st[v]['prev_changed']:,}, "
                  f"slope_changed={st[v]['slope_changed']:,}")

    print("=" * 80)
    print("PATCH 05 COMPLETE — ALL 50 FOLDS + 2 HOLDOUTS (+ 2 MIRRORS) SYNCHRONIZED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
