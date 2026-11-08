#!/usr/bin/env python3
"""
patch_01_baseline_folds.py
==========================
Patches all 50 M0 Baseline Fold files in `nested_folds_baseline_cogzscore` (Data v2):
  1. Exact `(NACCID, VISITDATE)` matching against `investigator_nacc74.csv` (verified against
     the subject's first MCI visit date; zero future-visit borrowing via `groupby().first()`).
  2. Monsell Table 3 (PMC4834278) 31-point crosswalk on NACC's `NACCMOCA` (cleaned of [-4, 88, 99]).
  3. Controlled restoration of baseline clinical variables (`ANIMALS`, `TRAILA`, `TRAILB`, `CDRSUM`)
     from raw NACC at exact `(NACCID, VISITDATE)`, recovering valid `TRAILA`/`TRAILB` completion times
     in `{88, 95, 96, 97, 98, 99}` seconds that were erroneously removed by 2-digit sentinel filters.
  4. Fold-specific `mu_train` and `sigma_train` (`ddof=0`) fit strictly on each fold's `train` split.
  5. Exports `patch_audit/patch_01_scalers.csv` (25 contexts) and `patch_audit/final_dev_scaler.json`
     (100% DEV cohort, 8,522 subjects).
"""

import os
import sys
import json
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
FOLDS_ROOT = (
    BASE_DIR
    / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001"
    / "nested_folds_baseline_cogzscore"
)
AUDIT_DIR = BASE_DIR / "patch_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("=" * 80)
    print("PATCH 01 (Data v2): REBUILD 50 M0 BASELINE FOLDS")
    print("  - Exact (NACCID, VISITDATE) first-MCI provenance")
    print("  - Monsell Table 3 (PMC4834278) crosswalk")
    print("  - Controlled clinical restoration (ANIMALS, TRAILA, TRAILB, CDRSUM)")
    print(f"  - Root directory: {BASE_DIR}")
    print(f"  - Raw NACC (read-only): {NACC_CSV}")
    print("=" * 80)

    # 1. Collect all 8,522 DEV subjects and baseline (NACCID, VISITDATE) pairs across 5 outer_val files
    dev_frames = []
    for o in range(1, 6):
        f_val = FOLDS_ROOT / f"outer_fold_{o}" / "outer_val.csv"
        df_v = pd.read_csv(f_val, usecols=["NACCID", "VISITDATE"])
        df_v["VISITDATE"] = normalize_date_series(df_v["VISITDATE"])
        dev_frames.append(df_v)
    dev_meta = pd.concat(dev_frames, ignore_index=True)
    assert len(dev_meta) == 8522 and dev_meta["NACCID"].nunique() == 8522, (
        f"Expected 8,522 unique DEV subjects, got {len(dev_meta)} rows / {dev_meta['NACCID'].nunique()} unique"
    )
    dev_ids = set(dev_meta["NACCID"])

    # 2. Load and harmonize raw NACC for all DEV subjects
    print("\n[1] Loading and harmonizing raw NACC visits for 8,522 DEV subjects...")
    raw = load_raw_nacc_harmonized(NACC_CSV, cohort_ids=dev_ids)
    print(f"  + Loaded {len(raw):,} raw visits for {raw['NACCID'].nunique():,} DEV subjects.")

    # Verify first MCI visit date matches baseline VISITDATE in M0 folds
    mci_visits = raw[raw["NACCUDSD"] == 3].sort_values(["NACCID", "VISITDATE"])
    first_mci_df = mci_visits.drop_duplicates(subset=["NACCID"], keep="first")
    first_mci_date_map = dict(zip(first_mci_df["NACCID"], first_mci_df["VISITDATE"]))

    # Lookup dictionaries keyed strictly by (NACCID, VISITDATE)
    common_lookup = dict(
        zip(zip(raw["NACCID"], raw["VISITDATE"]), raw["COMMON_COGNITIVE_SCORE"])
    )
    raw_clinical_lookups = {
        cvar: dict(zip(zip(raw["NACCID"], raw["VISITDATE"]), raw[f"{cvar}_CLEAN"]))
        for cvar in CLINICAL_RESTORE_VARS
    }

    # Check all 8,522 DEV baseline keys exist in raw NACC and equal first MCI date
    for row in dev_meta.itertuples(index=False):
        key = (row.NACCID, row.VISITDATE)
        assert key in common_lookup, f"Missing baseline (NACCID, VISITDATE) in raw NACC: {key}"
        assert first_mci_date_map.get(row.NACCID) == row.VISITDATE, (
            f"Baseline date mismatch for {row.NACCID}: fold={row.VISITDATE} vs raw_first_mci={first_mci_date_map.get(row.NACCID)}"
        )

    # 3. Process all 25 training contexts (5 outer + 20 inner) and patch 50 files
    print("\n[2] Fitting 25 fold-specific scalers and updating 50 M0 baseline fold files...")
    scaler_rows = []
    file_audit_rows = []
    clinical_restored_outer_val = {cvar: 0 for cvar in CLINICAL_RESTORE_VARS}

    for o in range(1, 6):
        fdir = FOLDS_ROOT / f"outer_fold_{o}"
        pairs = [("outer", np.nan, "outer_train.csv", "outer_val.csv")]
        for i in range(1, 5):
            pairs.append(("inner", i, f"inner_fold_{i}_train.csv", f"inner_fold_{i}_val.csv"))

        for fold_type, inner_idx, train_fn, val_fn in pairs:
            train_path = fdir / train_fn
            val_path = fdir / val_fn

            df_tr_orig = pd.read_csv(train_path)
            df_va_orig = pd.read_csv(val_path)

            df_tr = df_tr_orig.copy()
            df_va = df_va_orig.copy()
            df_tr["VISITDATE"] = normalize_date_series(df_tr["VISITDATE"])
            df_va["VISITDATE"] = normalize_date_series(df_va["VISITDATE"])

            # Verify zero subject overlap between train and val
            overlap = set(df_tr["NACCID"]) & set(df_va["NACCID"])
            assert not overlap, f"Train/Val overlap in outer={o}, {train_fn}: {len(overlap)} subjects"

            # Lookup COMMON_COGNITIVE_SCORE strictly on (NACCID, VISITDATE)
            tr_keys = list(zip(df_tr["NACCID"], df_tr["VISITDATE"]))
            va_keys = list(zip(df_va["NACCID"], df_va["VISITDATE"]))

            tr_common = pd.Series([common_lookup[k] for k in tr_keys], index=df_tr.index, dtype=float)
            va_common = pd.Series([common_lookup[k] for k in va_keys], index=df_va.index, dtype=float)

            # Fit mu, sigma strictly on TRAIN observed scores (ddof=0)
            tr_obs = tr_common.dropna()
            mu = float(tr_obs.mean())
            sigma = float(tr_obs.std(ddof=0))
            assert sigma > 0, f"Non-positive sigma in outer={o}, {train_fn}"

            scaler_rows.append({
                "outer_fold": o,
                "fold_type": fold_type,
                "inner_fold": inner_idx,
                "n_train_total": len(df_tr),
                "n_obs_train": int(len(tr_obs)),
                "n_missing_train": int(tr_common.isna().sum()),
                "mu": mu,
                "sigma": sigma,
            })

            # Apply transform and controlled clinical restoration to both train and val
            for split_fn, df_orig, df_cur, common_s in [
                (train_fn, df_tr_orig, df_tr, tr_common),
                (val_fn, df_va_orig, df_va, va_common),
            ]:
                df_cur["COG_ZSCORE_missing"] = common_s.isna().astype(int)
                df_cur["COG_ZSCORE"] = (common_s - mu) / sigma

                # Controlled clinical restoration at exact baseline (NACCID, VISITDATE)
                df_cur, c_stats = restore_clinical_from_raw(
                    df_cur, raw_clinical_lookups, label=f"M0_o{o}_{split_fn}"
                )
                if split_fn == "outer_val.csv":
                    for cvar in CLINICAL_RESTORE_VARS:
                        clinical_restored_outer_val[cvar] += c_stats[cvar]["restored_from_raw"]

                # Invariant & survival target checks
                assert (df_cur["COG_ZSCORE"].isna() == (df_cur["COG_ZSCORE_missing"] == 1)).all()
                assert list(df_cur.columns) == list(df_orig.columns) and len(df_cur.columns) == 41
                assert_targets_and_keys_unchanged(df_cur, df_orig, label=f"M0_o{o}_{split_fn}")
                validate_survival_targets(df_cur, label=f"M0_o{o}_{split_fn}")

                out_path = fdir / split_fn
                df_cur.to_csv(out_path, index=False)

                file_audit_rows.append({
                    "outer_fold": o,
                    "filename": split_fn,
                    "n_rows": len(df_cur),
                    "n_obs": int(common_s.notna().sum()),
                    "n_missing": int(common_s.isna().sum()),
                    "mu": mu,
                    "sigma": sigma,
                    "traila_restored": c_stats["TRAILA"]["restored_from_raw"],
                    "trailb_restored": c_stats["TRAILB"]["restored_from_raw"],
                })

    # 4. Save 25 fold scalers
    scaler_df = pd.DataFrame(scaler_rows)
    scaler_df.to_csv(AUDIT_DIR / "patch_01_scalers.csv", index=False)
    pd.DataFrame(file_audit_rows).to_csv(AUDIT_DIR / "patch_01_file_audit.csv", index=False)

    # 5. Compute and save 100% DEV scaler (8,522 unique subjects across the 5 outer_val splits)
    dev_keys = list(zip(dev_meta["NACCID"], dev_meta["VISITDATE"]))
    dev_common = pd.Series([common_lookup[k] for k in dev_keys], dtype=float)
    dev_obs = dev_common.dropna()
    dev_mu = float(dev_obs.mean())
    dev_sigma = float(dev_obs.std(ddof=0))

    dev_scaler_info = {
        "mu": dev_mu,
        "sigma": dev_sigma,
        "n_total": int(len(dev_common)),
        "n_obs": int(len(dev_obs)),
        "ddof": 0,
        "crosswalk": "Monsell_Table3_PMC4834278",
    }
    (AUDIT_DIR / "final_dev_scaler.json").write_text(
        json.dumps(dev_scaler_info, indent=2), encoding="utf-8"
    )

    print(f"  + Updated all 50 M0 fold files and saved 25 scalers to {AUDIT_DIR / 'patch_01_scalers.csv'}")
    print(f"  + 100% DEV Scaler: mu={dev_mu:.8f}, sigma={dev_sigma:.8f} (n_obs={len(dev_obs):,} / {len(dev_common):,})")
    print(f"  + Controlled clinical restoration across 8,522 unique DEV baseline subjects: {clinical_restored_outer_val}")
    print("PATCH 01 COMPLETE.")


if __name__ == "__main__":
    main()
