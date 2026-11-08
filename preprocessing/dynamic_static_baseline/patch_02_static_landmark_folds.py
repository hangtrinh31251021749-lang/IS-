#!/usr/bin/env python3
"""
patch_02_static_landmark_folds.py
=================================
Patches all 50 M1 Static Landmark Fold files in `nested_folds_static_landmark` (Data v2):
  1. Maps fold-specific baseline `COG_ZSCORE`, `COG_ZSCORE_missing`, and restored baseline clinical
     features (`ANIMALS`, `TRAILA`, `TRAILB`, `CDRSUM`) directly from the corresponding M0 fold file
     by `NACCID` (held strictly constant across all landmarks for a given patient).
  2. Guarantees 100% subject-level consistency between M0 and M1 in every fold without redundant
     scaler refitting or follow-up clinical feature leakage.
  3. Verifies target & key integrity via `assert_targets_and_keys_unchanged` (`pd.testing.assert_frame_equal`).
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
    assert_targets_and_keys_unchanged,
    validate_survival_targets,
)

M0_FOLDS_ROOT = (
    BASE_DIR
    / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001"
    / "nested_folds_baseline_cogzscore"
)
M1_FOLDS_ROOT = (
    BASE_DIR
    / "nested_folds_static_landmark-20261002T153104Z-1-001"
    / "nested_folds_static_landmark"
)
AUDIT_DIR = BASE_DIR / "patch_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

STATIC_SYNC_COLS = ["COG_ZSCORE", "COG_ZSCORE_missing"] + CLINICAL_RESTORE_VARS


def main() -> None:
    print("=" * 80)
    print("PATCH 02 (Data v2): UPDATE 50 M1 STATIC LANDMARK FOLDS FROM M0 BASELINE FOLDS")
    print(f"  - Syncing static baseline columns: {STATIC_SYNC_COLS}")
    print(f"  - Root directory: {BASE_DIR}")
    print("=" * 80)

    audit_rows = []
    file_names = ["outer_train.csv", "outer_val.csv"] + [
        f"inner_fold_{i}_{sp}.csv" for i in range(1, 5) for sp in ("train", "val")
    ]

    for o in range(1, 6):
        m0_dir = M0_FOLDS_ROOT / f"outer_fold_{o}"
        m1_dir = M1_FOLDS_ROOT / f"outer_fold_{o}"

        for fn in file_names:
            m0_path = m0_dir / fn
            m1_path = m1_dir / fn

            df_m0 = pd.read_csv(m0_path)
            df_m1_orig = pd.read_csv(m1_path)
            df_m1 = df_m1_orig.copy()

            # Verify identical subject sets between M0 and M1 for the same fold
            m0_ids = set(df_m0["NACCID"])
            m1_ids = set(df_m1["NACCID"])
            assert m0_ids == m1_ids, (
                f"Subject set mismatch between M0 and M1 in outer_fold_{o}/{fn}: "
                f"sym_diff={len(m0_ids ^ m1_ids)}"
            )
            assert df_m0["NACCID"].nunique() == len(df_m0), f"Duplicate NACCID in M0 outer_fold_{o}/{fn}"

            # Map static baseline features from M0 to M1 by NACCID
            for col in STATIC_SYNC_COLS:
                col_map = dict(zip(df_m0["NACCID"], df_m0[col]))
                mapped = df_m1["NACCID"].map(col_map)
                if col == "COG_ZSCORE_missing":
                    mapped = mapped.astype(int)
                df_m1[col] = mapped

            # Invariant checks
            assert (df_m1["COG_ZSCORE"].isna() == (df_m1["COG_ZSCORE_missing"] == 1)).all(), (
                f"Missing indicator mismatch in M1 outer_fold_{o}/{fn}"
            )
            assert list(df_m1.columns) == list(df_m1_orig.columns) and len(df_m1.columns) == 40, (
                f"Schema mismatch in M1 outer_fold_{o}/{fn}"
            )
            assert_targets_and_keys_unchanged(df_m1, df_m1_orig, label=f"M1_o{o}_{fn}")
            validate_survival_targets(df_m1, label=f"M1_o{o}_{fn}")

            df_m1.to_csv(m1_path, index=False)

            audit_rows.append({
                "outer_fold": o,
                "filename": fn,
                "n_landmarks": len(df_m1),
                "n_subjects": df_m1["NACCID"].nunique(),
                "n_cog_obs": int(df_m1["COG_ZSCORE"].notna().sum()),
                "n_cog_missing": int((df_m1["COG_ZSCORE_missing"] == 1).sum()),
                "n_traila_obs": int(df_m1["TRAILA"].notna().sum()),
                "n_trailb_obs": int(df_m1["TRAILB"].notna().sum()),
            })

    pd.DataFrame(audit_rows).to_csv(AUDIT_DIR / "patch_02_file_audit.csv", index=False)
    print("  + Successfully updated all 50 M1 static landmark fold files (100% patient-level match to M0).")
    print("PATCH 02 COMPLETE.")


if __name__ == "__main__":
    main()
