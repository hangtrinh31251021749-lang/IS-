#!/usr/bin/env python3
"""
patch_03_dynamic_folds.py
=========================
Patches all 50 M2 Dynamic Landmark Fold files in `nested_folds_dynamic` (Data v2):
  1. Verifies every `(NACCID, VISITDATE)` landmark row exists in `investigator_nacc74.csv`.
  2. Recomputes per-visit `COMMON_COGNITIVE_SCORE` using Monsell Table 3 (PMC4834278) and scales
     with the fold-specific `(mu_train, sigma_train)` from `patch_audit/patch_01_scalers.csv`.
  3. Computes longitudinal cognitive trajectories (`COG_ZSCORE_prev`, `COG_ZSCORE_from_baseline`
     anchored strictly at `num_previous_visits == 0`, and `COG_ZSCORE_slope` requiring `dt_years > 0`)
     while preserving exact original row ordering.
  4. Performs controlled restoration of per-visit clinical variables (`ANIMALS`, `TRAILA`, `TRAILB`,
     `CDRSUM`) from raw NACC at exact `(NACCID, VISITDATE)`, recovering valid `TRAILA`/`TRAILB`
     completion times in `{88, 95, 96, 97, 98, 99}` seconds.
  5. Verifies target & key integrity via `assert_targets_and_keys_unchanged`.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(os.environ.get("DATA_V2_ROOT_DIR", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cog_harmonization import (
    CLINICAL_RESTORE_VARS,
    normalize_date_series,
    load_raw_nacc_harmonized,
    restore_clinical_from_raw,
    assert_targets_and_keys_unchanged,
    validate_survival_targets,
)

NACC_CSV = Path(os.environ.get("NACC_RAW_CSV", str(BASE_DIR / "investigator_nacc74.csv"))).resolve()
DYN_FOLDS_ROOT = (
    BASE_DIR
    / "nested_folds_dynamic-20261004T135328Z-1-001"
    / "nested_folds_dynamic"
)
AUDIT_DIR = BASE_DIR / "patch_audit"
SCALERS_CSV = AUDIT_DIR / "patch_01_scalers.csv"


def compute_cog_trajectories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute COG_ZSCORE_prev, COG_ZSCORE_from_baseline (anchored at num_previous_visits == 0),
    and COG_ZSCORE_slope (strictly requiring prev_valid_date < current_date, dt_years > 0)
    while preserving exact original row order.
    """
    out = df.copy()
    out["__orig_idx"] = np.arange(len(out))
    out["__vd"] = pd.to_datetime(out["VISITDATE"], errors="raise")

    # Reject duplicate (NACCID, VISITDATE) within any file
    if out.duplicated(subset=["NACCID", "VISITDATE"]).any():
        raise AssertionError("Duplicate (NACCID, VISITDATE) rows found in dynamic dataframe")

    out = out.sort_values(["NACCID", "__orig_idx"], kind="mergesort").sort_values(
        ["NACCID", "__vd"], kind="mergesort"
    ).reset_index(drop=True)

    valid_z = out["COG_ZSCORE"].where(out["COG_ZSCORE"].notna())
    valid_date = out["__vd"].where(out["COG_ZSCORE"].notna())

    prev_z = valid_z.groupby(out["NACCID"], sort=False).ffill().groupby(out["NACCID"], sort=False).shift(1)
    prev_date = valid_date.groupby(out["NACCID"], sort=False).ffill().groupby(out["NACCID"], sort=False).shift(1)

    dt_years = (out["__vd"] - prev_date).dt.days / 365.25
    valid_prev_mask = prev_z.notna() & prev_date.notna() & (dt_years > 0)

    out["COG_ZSCORE_prev"] = prev_z.where(valid_prev_mask, np.nan)
    out["COG_ZSCORE_slope"] = np.where(
        valid_prev_mask & out["COG_ZSCORE"].notna(),
        (out["COG_ZSCORE"] - out["COG_ZSCORE_prev"]) / dt_years,
        np.nan,
    )

    # Anchor baseline strictly at num_previous_visits == 0
    base_rows = out[out["num_previous_visits"] == 0]
    z_base_map = dict(zip(base_rows["NACCID"], base_rows["COG_ZSCORE"]))
    out["COG_ZSCORE_from_baseline"] = out["COG_ZSCORE"] - out["NACCID"].map(z_base_map)

    # Restore exact original row order
    out = out.sort_values("__orig_idx", kind="mergesort").reset_index(drop=True)
    out = out.drop(columns=["__orig_idx", "__vd"])
    return out


def main() -> None:
    print("=" * 80)
    print("PATCH 03 (Data v2): UPDATE 50 M2 DYNAMIC LANDMARK FOLDS")
    print(f"  - Root directory: {BASE_DIR}")
    print("=" * 80)

    # 1. Load fold scalers from patch_01
    sc_df = pd.read_csv(SCALERS_CSV)
    scalers_map = {}
    for row in sc_df.itertuples(index=False):
        i_key = None if pd.isna(row.inner_fold) else int(row.inner_fold)
        scalers_map[(int(row.outer_fold), i_key)] = (float(row.mu), float(row.sigma))
    assert len(scalers_map) == 25, f"Expected 25 scalers, got {len(scalers_map)}"

    # 2. Collect all DEV NACCIDs across outer_val folds
    dev_ids = set()
    for o in range(1, 6):
        df_v = pd.read_csv(DYN_FOLDS_ROOT / f"outer_fold_{o}" / "outer_val.csv", usecols=["NACCID"])
        dev_ids.update(df_v["NACCID"])
    assert len(dev_ids) == 8522, f"Expected 8,522 DEV subjects, got {len(dev_ids)}"

    # 3. Load raw NACC visits for all DEV subjects
    print("\n[1] Loading and harmonizing raw NACC longitudinal visits for 8,522 DEV subjects...")
    raw = load_raw_nacc_harmonized(NACC_CSV, cohort_ids=dev_ids)
    common_lookup = dict(
        zip(zip(raw["NACCID"], raw["VISITDATE"]), raw["COMMON_COGNITIVE_SCORE"])
    )
    raw_clinical_lookups = {
        cvar: dict(zip(zip(raw["NACCID"], raw["VISITDATE"]), raw[f"{cvar}_CLEAN"]))
        for cvar in CLINICAL_RESTORE_VARS
    }

    # 4. Update all 50 dynamic fold files
    print("\n[2] Updating 50 M2 dynamic fold files (COG_ZSCORE trajectories + clinical restoration)...")
    audit_rows = []
    clinical_restored_outer_val = {cvar: 0 for cvar in CLINICAL_RESTORE_VARS}

    for o in range(1, 6):
        fdir = DYN_FOLDS_ROOT / f"outer_fold_{o}"
        contexts = [(None, "outer_train.csv", "outer_val.csv")] + [
            (i, f"inner_fold_{i}_train.csv", f"inner_fold_{i}_val.csv") for i in range(1, 5)
        ]

        for inner_idx, train_fn, val_fn in contexts:
            mu, sigma = scalers_map[(o, inner_idx)]

            for fn in (train_fn, val_fn):
                fpath = fdir / fn
                df_orig = pd.read_csv(fpath)
                df_cur = df_orig.copy()
                df_cur["VISITDATE"] = normalize_date_series(df_cur["VISITDATE"])

                keys = list(zip(df_cur["NACCID"], df_cur["VISITDATE"]))
                missing_keys = [k for k in keys if k not in common_lookup]
                assert not missing_keys, (
                    f"Missing {len(missing_keys)} (NACCID, VISITDATE) keys in raw NACC for outer_fold_{o}/{fn}"
                )

                common_s = pd.Series([common_lookup[k] for k in keys], index=df_cur.index, dtype=float)
                df_cur["COG_ZSCORE_missing"] = common_s.isna().astype(int)
                df_cur["COG_ZSCORE"] = (common_s - mu) / sigma

                # Compute COG_ZSCORE trajectories
                df_cur = compute_cog_trajectories(df_cur)

                # Controlled clinical restoration at exact landmark (NACCID, VISITDATE)
                df_cur, c_stats = restore_clinical_from_raw(
                    df_cur, raw_clinical_lookups, label=f"M2_o{o}_{fn}"
                )
                if fn == "outer_val.csv":
                    for cvar in CLINICAL_RESTORE_VARS:
                        clinical_restored_outer_val[cvar] += c_stats[cvar]["restored_from_raw"]

                # Invariants & target checks
                assert (df_cur["COG_ZSCORE"].isna() == (df_cur["COG_ZSCORE_missing"] == 1)).all()
                assert list(df_cur.columns) == list(df_orig.columns) and len(df_cur.columns) == 58
                assert_targets_and_keys_unchanged(df_cur, df_orig, label=f"M2_o{o}_{fn}")
                validate_survival_targets(df_cur, label=f"M2_o{o}_{fn}")

                df_cur.to_csv(fpath, index=False)

                audit_rows.append({
                    "outer_fold": o,
                    "filename": fn,
                    "n_rows": len(df_cur),
                    "n_subjects": df_cur["NACCID"].nunique(),
                    "n_cog_obs": int(df_cur["COG_ZSCORE"].notna().sum()),
                    "n_cog_prev_obs": int(df_cur["COG_ZSCORE_prev"].notna().sum()),
                    "n_cog_slope_obs": int(df_cur["COG_ZSCORE_slope"].notna().sum()),
                    "traila_restored": c_stats["TRAILA"]["restored_from_raw"],
                    "trailb_restored": c_stats["TRAILB"]["restored_from_raw"],
                })

    pd.DataFrame(audit_rows).to_csv(AUDIT_DIR / "patch_03_file_audit.csv", index=False)
    print(f"  + Updated all 50 M2 dynamic fold files.")
    print(f"  + Controlled clinical restoration across 18,472 unique DEV landmark visits: {clinical_restored_outer_val}")
    print("PATCH 03 COMPLETE.")


if __name__ == "__main__":
    main()
