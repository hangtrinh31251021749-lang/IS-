#!/usr/bin/env python3
"""
patch_04_holdouts.py
====================
Patches all 6 Canonical Holdout files (VAL & TEST for M0, M1, M2) and syncs the 2 Legacy Root Mirrors (Data v2):
  1. Uses the single authoritative 100% DEV scaler (`patch_audit/final_dev_scaler.json`:
     `mu=27.33586740`, `sigma=2.48875430`, `ddof=0`, `n_obs=8024`).
  2. M0 Holdouts (`baseline_val_cogzscore.csv`, `baseline_test_cogzscore.csv`):
     - Exact `(NACCID, VISITDATE)` match to first MCI visit in `investigator_nacc74.csv`.
     - Controlled restoration of baseline `ANIMALS`, `TRAILA`, `TRAILB`, `CDRSUM` from raw NACC.
  3. M1 Holdouts (`static_landmark_val_cogzscore.csv`, `static_landmark_test_cogzscore.csv`):
     - Maps static baseline `COG_ZSCORE`, `COG_ZSCORE_missing`, `ANIMALS`, `TRAILA`, `TRAILB`, `CDRSUM`
       from the corresponding M0 holdout by `NACCID` (held constant across all landmarks).
  4. M2 Holdouts (`holdouts/dynamic_val_cogzscore.csv`, `holdouts/dynamic_test_cogzscore.csv` + 2 root mirrors):
     - Exact `(NACCID, VISITDATE)` match to `investigator_nacc74.csv` for per-visit `COG_ZSCORE` & trajectories
       and controlled restoration of per-visit `ANIMALS`, `TRAILA`, `TRAILB`, `CDRSUM`.
"""

import os
import sys
import json
import shutil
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
from patch_03_dynamic_folds import compute_cog_trajectories

NACC_CSV = Path(os.environ.get("NACC_RAW_CSV", str(BASE_DIR / "investigator_nacc74.csv"))).resolve()
BL_ROOT = BASE_DIR / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001"
ST_ROOT = BASE_DIR / "nested_folds_static_landmark-20261002T153104Z-1-001"
DY_ROOT = BASE_DIR / "nested_folds_dynamic-20261004T135328Z-1-001"
DY_HOLDOUT_DIR = DY_ROOT / "nested_folds_dynamic" / "holdouts"
AUDIT_DIR = BASE_DIR / "patch_audit"

STATIC_SYNC_COLS = ["COG_ZSCORE", "COG_ZSCORE_missing"] + CLINICAL_RESTORE_VARS


def main() -> None:
    print("=" * 80)
    print("PATCH 04 (Data v2): UPDATE ALL 6 CANONICAL HOLDOUTS (M0, M1, M2) + 2 MIRRORS")
    print(f"  - Root directory: {BASE_DIR}")
    print("=" * 80)

    scaler_info = json.loads((AUDIT_DIR / "final_dev_scaler.json").read_text(encoding="utf-8"))
    mu = float(scaler_info["mu"])
    sigma = float(scaler_info["sigma"])
    print(f"  + Loaded 100% DEV scaler: mu={mu:.8f}, sigma={sigma:.8f} (n_obs={scaler_info['n_obs']:,})")

    # Collect all holdout NACCIDs
    val_m0_orig = pd.read_csv(BL_ROOT / "baseline_val_cogzscore.csv")
    test_m0_orig = pd.read_csv(BL_ROOT / "baseline_test_cogzscore.csv")
    hold_ids = set(val_m0_orig["NACCID"]) | set(test_m0_orig["NACCID"])
    assert len(val_m0_orig) == 1826 and len(test_m0_orig) == 1827
    assert set(val_m0_orig["NACCID"]).isdisjoint(set(test_m0_orig["NACCID"]))

    print("\n[1] Loading and harmonizing raw NACC visits for 3,653 Holdout subjects (VAL + TEST)...")
    raw = load_raw_nacc_harmonized(NACC_CSV, cohort_ids=hold_ids)

    mci_visits = raw[raw["NACCUDSD"] == 3].sort_values(["NACCID", "VISITDATE"])
    first_mci_df = mci_visits.drop_duplicates(subset=["NACCID"], keep="first")
    first_mci_date_map = dict(zip(first_mci_df["NACCID"], first_mci_df["VISITDATE"]))

    common_lookup = dict(
        zip(zip(raw["NACCID"], raw["VISITDATE"]), raw["COMMON_COGNITIVE_SCORE"])
    )
    raw_clinical_lookups = {
        cvar: dict(zip(zip(raw["NACCID"], raw["VISITDATE"]), raw[f"{cvar}_CLEAN"]))
        for cvar in CLINICAL_RESTORE_VARS
    }

    audit_rows = []

    for split in ("val", "test"):
        print(f"\n[2.{split}] Patching M0, M1, M2 holdouts for split={split.upper()}...")
        m0_path = BL_ROOT / f"baseline_{split}_cogzscore.csv"
        m1_path = ST_ROOT / f"static_landmark_{split}_cogzscore.csv"
        m2_path = DY_HOLDOUT_DIR / f"dynamic_{split}_cogzscore.csv"
        m2_mirror_path = DY_ROOT / f"dynamic_{split}_cogzscore.csv"

        # --- A. M0 Baseline Holdout ---
        df_m0_orig = pd.read_csv(m0_path)
        df_m0 = df_m0_orig.copy()
        df_m0["VISITDATE"] = normalize_date_series(df_m0["VISITDATE"])

        # Verify first MCI visit date matches M0 VISITDATE
        expected_bl_dates = df_m0["NACCID"].map(first_mci_date_map)
        assert (df_m0["VISITDATE"].values == expected_bl_dates.values).all(), (
            f"M0 holdout {split}: VISITDATE != first MCI visit date in raw NACC"
        )

        m0_keys = list(zip(df_m0["NACCID"], df_m0["VISITDATE"]))
        m0_common = pd.Series([common_lookup[k] for k in m0_keys], index=df_m0.index, dtype=float)
        df_m0["COG_ZSCORE_missing"] = m0_common.isna().astype(int)
        df_m0["COG_ZSCORE"] = (m0_common - mu) / sigma

        df_m0, m0_cstats = restore_clinical_from_raw(
            df_m0, raw_clinical_lookups, label=f"M0_holdout_{split}"
        )
        assert (df_m0["COG_ZSCORE"].isna() == (df_m0["COG_ZSCORE_missing"] == 1)).all()
        assert list(df_m0.columns) == list(df_m0_orig.columns) and len(df_m0.columns) == 41
        assert_targets_and_keys_unchanged(df_m0, df_m0_orig, label=f"M0_holdout_{split}")
        validate_survival_targets(df_m0, label=f"M0_holdout_{split}")
        df_m0.to_csv(m0_path, index=False)

        # --- B. M1 Static Landmark Holdout ---
        df_m1_orig = pd.read_csv(m1_path)
        df_m1 = df_m1_orig.copy()
        df_m1["VISITDATE"] = normalize_date_series(df_m1["VISITDATE"])

        assert set(df_m1["NACCID"]) == set(df_m0["NACCID"]), f"M1 holdout {split} subject set != M0"
        for col in STATIC_SYNC_COLS:
            col_map = dict(zip(df_m0["NACCID"], df_m0[col]))
            mapped = df_m1["NACCID"].map(col_map)
            if col == "COG_ZSCORE_missing":
                mapped = mapped.astype(int)
            df_m1[col] = mapped

        assert (df_m1["COG_ZSCORE"].isna() == (df_m1["COG_ZSCORE_missing"] == 1)).all()
        assert list(df_m1.columns) == list(df_m1_orig.columns) and len(df_m1.columns) == 40
        assert_targets_and_keys_unchanged(df_m1, df_m1_orig, label=f"M1_holdout_{split}")
        validate_survival_targets(df_m1, label=f"M1_holdout_{split}")
        df_m1.to_csv(m1_path, index=False)

        # --- C. M2 Dynamic Landmark Holdout ---
        df_m2_orig = pd.read_csv(m2_path)
        df_m2 = df_m2_orig.copy()
        df_m2["VISITDATE"] = normalize_date_series(df_m2["VISITDATE"])

        m2_keys = list(zip(df_m2["NACCID"], df_m2["VISITDATE"]))
        missing_m2_keys = [k for k in m2_keys if k not in common_lookup]
        assert not missing_m2_keys, f"M2 holdout {split}: {len(missing_m2_keys)} keys missing in raw NACC"

        m2_common = pd.Series([common_lookup[k] for k in m2_keys], index=df_m2.index, dtype=float)
        df_m2["COG_ZSCORE_missing"] = m2_common.isna().astype(int)
        df_m2["COG_ZSCORE"] = (m2_common - mu) / sigma
        df_m2 = compute_cog_trajectories(df_m2)

        df_m2, m2_cstats = restore_clinical_from_raw(
            df_m2, raw_clinical_lookups, label=f"M2_holdout_{split}"
        )
        assert (df_m2["COG_ZSCORE"].isna() == (df_m2["COG_ZSCORE_missing"] == 1)).all()
        assert list(df_m2.columns) == list(df_m2_orig.columns) and len(df_m2.columns) == 58
        assert_targets_and_keys_unchanged(df_m2, df_m2_orig, label=f"M2_holdout_{split}")
        validate_survival_targets(df_m2, label=f"M2_holdout_{split}")

        df_m2.to_csv(m2_path, index=False)
        shutil.copy2(m2_path, m2_mirror_path)

        print(
            f"  + {split.upper()} patched: M0 ({len(df_m0)} rows, TRAILA restored={m0_cstats['TRAILA']['restored_from_raw']}, "
            f"TRAILB restored={m0_cstats['TRAILB']['restored_from_raw']}), "
            f"M1 ({len(df_m1)} rows), "
            f"M2 ({len(df_m2)} rows, TRAILA restored={m2_cstats['TRAILA']['restored_from_raw']}, "
            f"TRAILB restored={m2_cstats['TRAILB']['restored_from_raw']})"
        )

        audit_rows.append({
            "split": split.upper(),
            "m0_rows": len(df_m0),
            "m0_cog_obs": int(df_m0["COG_ZSCORE"].notna().sum()),
            "m0_traila_restored": m0_cstats["TRAILA"]["restored_from_raw"],
            "m0_trailb_restored": m0_cstats["TRAILB"]["restored_from_raw"],
            "m1_rows": len(df_m1),
            "m2_rows": len(df_m2),
            "m2_cog_obs": int(df_m2["COG_ZSCORE"].notna().sum()),
            "m2_traila_restored": m2_cstats["TRAILA"]["restored_from_raw"],
            "m2_trailb_restored": m2_cstats["TRAILB"]["restored_from_raw"],
        })

    pd.DataFrame(audit_rows).to_csv(AUDIT_DIR / "patch_04_holdouts_audit.csv", index=False)
    print("\nPATCH 04 COMPLETE.")


if __name__ == "__main__":
    main()
