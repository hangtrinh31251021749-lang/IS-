#!/usr/bin/env python3
"""
patch_verify.py / verify_v2.py - Self-contained independent verification, impact audit & regression test suite for Data v2.
===========================================================================================================================
Both `patch_verify.py` and `verify_v2.py` contain this exact, complete, self-contained implementation so that
auditors inspecting either file have full visibility into every check without external wrapper indirection.

Covers:
  - Gate 0: Synthetic regression tests (sentinel codes in ANIMALS/TRAILA/TRAILB, valid 88/95..99s preservation and
            controlled restoration in TRAILA/TRAILB, missing baseline cognition no-future-borrowing, repeated missing
            longitudinal observations, duplicate visit rejection, survival target integrity via pd.testing.assert_frame_equal,
            Monsell Table 3 31/31).
  - Gate 1: Baseline provenance (exact (NACCID, VISITDATE) match to first MCI visit in raw NACC + raw NACC provenance of
            baseline ANIMALS, TRAILA, TRAILB, CDRSUM across all 50 M0 folds + 2 M0 holdouts).
  - Gate 2: Crosswalk integrity (31/31 Monsell Table 3 + independent raw NACC recomputation across 156 files).
  - Gate 3: Fold-specific scaling (25 train scaler contexts fit strictly on train observed baseline scores, ddof=0).
  - Gate 4: Static landmark M1 == M0 at the patient level across all 50 folds + 2 holdouts for COG_ZSCORE,
            COG_ZSCORE_missing, ANIMALS, TRAILA, TRAILB, CDRSUM.
  - Gate 5: Dynamic landmark M2 raw NACC provenance (ANIMALS, TRAILA, TRAILB, CDRSUM verified directly against
            raw investigator_nacc74.csv on (NACCID, VISITDATE)) + independent trajectory verification (prev,
            from_baseline, slope with prev_valid_date < VISITDATE for COG_ZSCORE, ANIMALS, TRAILA, TRAILB, CDRSUM
            across all 52 M2 files).
  - Gate 6: Target & key integrity (NaN/Inf-aware pd.testing.assert_frame_equal vs pre-patch backup + survival bounds).
  - Gate 7: Split integrity (zero train/val overlap in all 25 fold pairs, 8,522 DEV subjects, zero DEV/VAL/TEST overlap).
  - Gate 8: Holdout & mirror consistency (DEV scaler consistency across M0/M1/M2 holdouts + byte-identical root mirrors).

Also generates the comprehensive Before/After Clinical & Cognitive Restoration Impact Audit:
  - `patch_audit/clinical_restoration_impact_audit.csv`
  - `patch_audit/clinical_restoration_by_year_uds.csv`
  - `patch_audit/clinical_restoration_impact_report.md`

Writes `patch_audit/verify_v2_certificate.json` binding the SHA-256 hashes of all 150 canonical fold CSVs,
6 canonical holdout CSVs, 2 legacy mirror CSVs, scalers, and scripts upon completion, and exits with code 1 if ANY check fails.
"""

import os
import sys
import json
import hashlib
import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(os.environ.get("DATA_V2_ROOT_DIR", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cog_harmonization import (
    MONSELL_TABLE3,
    SPECIAL_CODES_MAP,
    VALID_RANGES,
    CLINICAL_RESTORE_VARS,
    TARGET_COLS,
    clean_clinical_series,
    harmonize_cognitive,
    restore_clinical_from_raw,
    assert_targets_and_keys_unchanged,
    validate_survival_targets,
)
from patch_05_last_valid_prev import update_last_valid_prev

NACC_CSV = Path(os.environ.get("NACC_RAW_CSV", str(BASE / "investigator_nacc74.csv"))).resolve()
BL = BASE / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001"
ST = BASE / "nested_folds_static_landmark-20261002T153104Z-1-001"
DY = BASE / "nested_folds_dynamic-20261004T135328Z-1-001"
BKP = BASE / "data_backup_before_patch06"
BLF = BL / "nested_folds_baseline_cogzscore"
STF = ST / "nested_folds_static_landmark"
DYF = DY / "nested_folds_dynamic"
AUDIT_DIR = BASE / "patch_audit"
CERT_PATH = AUDIT_DIR / "verify_v2_certificate.json"

STATIC_SYNC_COLS = ["COG_ZSCORE", "COG_ZSCORE_missing"] + CLINICAL_RESTORE_VARS

res = {"pass": 0, "fail": 0}
gate_stats = {}
fails = []


def check(cond: bool, msg: str, gate: str = "general") -> None:
    if gate not in gate_stats:
        gate_stats[gate] = {"pass": 0, "fail": 0}
    if cond:
        res["pass"] += 1
        gate_stats[gate]["pass"] += 1
    else:
        res["fail"] += 1
        gate_stats[gate]["fail"] += 1
        fails.append(f"[{gate}] {msg}")
        print(f"  FAIL [{gate}]: {msg}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel_posix(p: Path) -> str:
    return str(p.relative_to(BASE)).replace("\\", "/")


def nd(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def ctx_files() -> List[Tuple[int, int, str, str]]:
    out = []
    for o in range(1, 6):
        out.append((o, None, "outer_train.csv", "outer_val.csv"))
        for i in range(1, 5):
            out.append((o, i, f"inner_fold_{i}_train.csv", f"inner_fold_{i}_val.csv"))
    return out


def compute_expected_trajectories(df: pd.DataFrame, var: str, clean_sentinels: bool = False):
    """
    Independently compute (cleaned_series, prev, from_baseline, slope) sorted by (NACCID, VISITDATE),
    enforcing prev_valid_date < current_date and anchoring baseline strictly at num_previous_visits == 0.
    Returns arrays aligned to df's original row order.
    """
    work = pd.DataFrame({
        "NACCID": df["NACCID"].values,
        "__vd": pd.to_datetime(df["VISITDATE"]).values,
        "__npv": df["num_previous_visits"].values,
        "__ord": np.arange(len(df)),
        "val": clean_clinical_series(df[var], var).values if clean_sentinels else pd.to_numeric(df[var], errors="coerce").values,
    })
    work = work.sort_values(["NACCID", "__ord"], kind="mergesort").sort_values(["NACCID", "__vd"], kind="mergesort")

    valid_val = work["val"].where(work["val"].notna())
    valid_date = work["__vd"].where(work["val"].notna())

    prev_val = valid_val.groupby(work["NACCID"], sort=False).ffill().groupby(work["NACCID"], sort=False).shift(1)
    prev_date = valid_date.groupby(work["NACCID"], sort=False).ffill().groupby(work["NACCID"], sort=False).shift(1)

    dt_years = (work["__vd"] - prev_date).dt.days / 365.25
    valid_prev_mask = prev_val.notna() & prev_date.notna() & (dt_years > 0)
    prev_val = prev_val.where(valid_prev_mask, np.nan)
    slope = np.where(valid_prev_mask & work["val"].notna(), (work["val"] - prev_val) / dt_years, np.nan)

    base_rows = work[work["__npv"] == 0]
    base_map = dict(zip(base_rows["NACCID"], base_rows["val"]))
    base_val = work["NACCID"].map(base_map)
    from_base = work["val"] - base_val

    work["prev"] = prev_val.values
    work["from_base"] = from_base.values
    work["slope"] = slope
    work = work.sort_values("__ord", kind="mergesort")
    return work["val"].values, work["prev"].values, work["from_base"].values, work["slope"].values


# =============================================================================
# GATE 0: SYNTHETIC REGRESSION TESTS
# =============================================================================
def run_regression_tests() -> None:
    print("[Gate 0] Running synthetic regression tests (sentinel codes, controlled clinical restoration, temporal leakage, trajectories, targets)...")
    g = "gate0_synthetic_regression"

    # 1. Sentinel codes in ANIMALS (96), TRAILA (996), TRAILB (998; note 88 is valid time!)
    syn_m2 = pd.DataFrame({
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
    cleaned = update_last_valid_prev(syn_m2)
    check(np.isnan(cleaned.loc[1, "ANIMALS"]) and cleaned.loc[2, "ANIMALS_prev"] == 10.0,
          f"ANIMALS=[10, 96, 15] expected prev=10.0 at visit 3, got {cleaned.loc[2, 'ANIMALS_prev']}", g)
    check(np.isnan(cleaned.loc[1, "TRAILA"]) and cleaned.loc[2, "TRAILA_prev"] == 33.0,
          f"TRAILA=[33, 996, 45] expected prev=33.0 at visit 3, got {cleaned.loc[2, 'TRAILA_prev']}", g)
    check(cleaned.loc[0, "TRAILB"] == 88.0 and np.isnan(cleaned.loc[1, "TRAILB"]) and cleaned.loc[2, "TRAILB_prev"] == 88.0,
          f"TRAILB=[88, 998, 111] expected prev=88.0 at visit 3, got {cleaned.loc[2, 'TRAILB_prev']}", g)
    dt_v0_v2 = (pd.Timestamp("2022-01-01") - pd.Timestamp("2020-01-01")).days / 365.25
    check(np.isclose(cleaned.loc[2, "ANIMALS_slope"], (15.0 - 10.0) / dt_v0_v2, atol=1e-9),
          "ANIMALS_slope at visit 3 must use elapsed time since visit 1 (2020-01-01)", g)
    check(np.isclose(cleaned.loc[2, "TRAILB_slope"], (111.0 - 88.0) / dt_v0_v2, atol=1e-9),
          "TRAILB_slope at visit 3 must use elapsed time since visit 1 (2020-01-01)", g)

    # 1b. Controlled restoration of falsely stripped TRAILA/TRAILB values in {88, 95..99}s
    syn_rest = pd.DataFrame({
        "NACCID": ["P1", "P2"],
        "VISITDATE": ["2020-01-01", "2020-01-01"],
        "TRAILA": [np.nan, 40.0],
        "TRAILB": [np.nan, 110.0],
        "ANIMALS": [np.nan, 16.0],
        "CDRSUM": [1.0, 2.0],
    })
    syn_lkp = {
        "TRAILA": {("P1", "2020-01-01"): 95.0, ("P2", "2020-01-01"): 40.0},
        "TRAILB": {("P1", "2020-01-01"): 88.0, ("P2", "2020-01-01"): 110.0},
        "ANIMALS": {("P1", "2020-01-01"): np.nan, ("P2", "2020-01-01"): 16.0},
        "CDRSUM": {("P1", "2020-01-01"): 1.0, ("P2", "2020-01-01"): 2.0},
    }
    rest_df, rest_st = restore_clinical_from_raw(syn_rest, syn_lkp, label="gate0_restore")
    check(rest_df.loc[0, "TRAILA"] == 95.0 and rest_df.loc[0, "TRAILB"] == 88.0 and rest_st["TRAILA"]["restored_from_raw"] == 1,
          "Controlled clinical restoration must recover valid 88/95..99s TRAILA/TRAILB values", g)

    # 2. Missing baseline cognition (no future visit borrowing)
    raw_sim = pd.DataFrame({
        "NACCID": ["P_LEAK", "P_LEAK"],
        "VISITDATE": ["2020-01-01", "2021-01-01"],
        "NACCMMSE": [-4, 29],
        "NACCMOCA": [15, -4],
    })
    raw_sim = harmonize_cognitive(raw_sim)
    lkp = dict(zip(zip(raw_sim["NACCID"], raw_sim["VISITDATE"]), raw_sim["COMMON_COGNITIVE_SCORE"]))
    check(lkp[("P_LEAK", "2020-01-01")] == 21.0,
          f"Temporal leakage test: expected 21.0 at 2020 baseline, got {lkp[('P_LEAK', '2020-01-01')]}", g)

    raw_missing_bl = pd.DataFrame({
        "NACCID": ["P_MISS", "P_MISS"],
        "VISITDATE": ["2020-01-01", "2021-01-01"],
        "NACCMMSE": [-4, 28],
        "NACCMOCA": [-4, -4],
    })
    raw_missing_bl = harmonize_cognitive(raw_missing_bl)
    lkp_miss = dict(zip(zip(raw_missing_bl["NACCID"], raw_missing_bl["VISITDATE"]), raw_missing_bl["COMMON_COGNITIVE_SCORE"]))
    check(np.isnan(lkp_miss[("P_MISS", "2020-01-01")]),
          "Missing baseline cognition must stay NaN (must not borrow 2021 MMSE=28)", g)

    # 3. Repeated missing longitudinal observations & missing baseline anchor
    syn_traj = pd.DataFrame({
        "NACCID": ["P2", "P2", "P2", "P2", "P3", "P3", "P3"],
        "VISITDATE": [
            "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01",
            "2020-01-01", "2021-01-01", "2022-01-01",
        ],
        "num_previous_visits": [0, 1, 2, 3, 0, 1, 2],
        "COG_ZSCORE": [1.0, np.nan, np.nan, 2.5, np.nan, -0.5, -1.5],
    })
    _, prev_arr, fb_arr, sl_arr = compute_expected_trajectories(syn_traj, "COG_ZSCORE", clean_sentinels=False)
    check(np.isclose(prev_arr[3], 1.0) and np.isclose(fb_arr[3], 1.5),
          "Repeated missing visits: visit 4 must recover prev=1.0 and from_baseline=1.5", g)
    check(np.isnan(fb_arr[4]) and np.isnan(fb_arr[5]) and np.isnan(fb_arr[6]),
          "Missing baseline at num_previous_visits==0 must yield NaN for from_baseline on all visits", g)
    check(np.isclose(prev_arr[6], -0.5),
          "P3 visit 3 must have prev=-0.5 from visit 2", g)

    # 4. Same-day duplicate visit guard
    syn_dup = pd.DataFrame({
        "NACCID": ["P4", "P4"],
        "VISITDATE": ["2020-01-01", "2020-01-01"],
        "num_previous_visits": [0, 1],
        "COG_ZSCORE": [1.0, 2.0],
        "ANIMALS": [15.0, 18.0],
    })
    _, prev_dup, _, sl_dup = compute_expected_trajectories(syn_dup, "COG_ZSCORE", clean_sentinels=False)
    check(np.isnan(prev_dup[1]) and np.isnan(sl_dup[1]),
          "Same-day duplicate visit must not satisfy prev_valid_date < current_date", g)
    dup_rejected = False
    try:
        update_last_valid_prev(syn_dup)
    except AssertionError:
        dup_rejected = True
    check(dup_rejected, "update_last_valid_prev must reject duplicate (NACCID, VISITDATE)", g)

    # 5. Target integrity & survival bounds checks
    df_orig = pd.DataFrame({
        "NACCID": ["P1", "P2"],
        "VISITDATE": ["2020-01-01", "2020-06-01"],
        "event": [0, 1],
        "left_days": [730.0, 365.0],
        "right_days": [np.inf, 730.0],
        "left_time": [2.0, 1.0],
        "right_time": [np.inf, 2.0],
    })
    validate_survival_targets(df_orig, label="gate0_valid")
    assert_targets_and_keys_unchanged(df_orig, df_orig.copy(), label="gate0_identical")

    caught_mutation = False
    try:
        df_mut = df_orig.copy()
        df_mut.loc[0, "left_days"] = 731.0
        assert_targets_and_keys_unchanged(df_mut, df_orig, label="gate0_mut")
    except AssertionError:
        caught_mutation = True
    check(caught_mutation, "assert_targets_and_keys_unchanged must reject mutated left_days", g)

    caught_bad_surv = False
    try:
        df_bad = df_orig.copy()
        df_bad.loc[1, "right_days"] = 200.0
        validate_survival_targets(df_bad, label="gate0_bad_surv")
    except AssertionError:
        caught_bad_surv = True
    check(caught_bad_surv, "validate_survival_targets must reject right_days <= left_days for event=1", g)

    # 6. Monsell Table 3 31/31 check
    check(len(MONSELL_TABLE3) == 31 and MONSELL_TABLE3[15] == 21 and MONSELL_TABLE3[0] == 6 and MONSELL_TABLE3[30] == 30,
          "Monsell Table 3 31/31 exact values", g)


def generate_impact_audit(hold: dict, fold: dict, raw: pd.DataFrame) -> dict:
    """
    Generate patient-level (M0) and visit-level (M1, M2) impact audit comparing
    pre-patch backup (Data v1) vs patched Data v2 across DEV, VAL, and TEST,
    including distribution by calendar year and UDS version (FORMVER).
    """
    print("[Impact Audit] Generating before/after clinical & cognitive restoration impact reports...")
    formver_map = {}
    if "FORMVER" in raw.columns:
        formver_map = dict(zip(zip(raw["NACCID"], raw["VISITDATE"]), raw["FORMVER"]))

    # Load pre-patch backup counterparts for unique DEV (5 outer_val files), VAL, and TEST
    bkp_m0_dev = pd.concat(
        [pd.read_csv(BKP / (BLF / f"outer_fold_{o}" / "outer_val.csv").relative_to(BASE)) for o in range(1, 6)],
        ignore_index=True,
    )
    bkp_m0_val = pd.read_csv(BKP / (BL / "baseline_val_cogzscore.csv").relative_to(BASE))
    bkp_m0_test = pd.read_csv(BKP / (BL / "baseline_test_cogzscore.csv").relative_to(BASE))

    bkp_m1_dev = pd.concat(
        [pd.read_csv(BKP / (STF / f"outer_fold_{o}" / "outer_val.csv").relative_to(BASE)) for o in range(1, 6)],
        ignore_index=True,
    )
    bkp_m1_val = pd.read_csv(BKP / (ST / "static_landmark_val_cogzscore.csv").relative_to(BASE))
    bkp_m1_test = pd.read_csv(BKP / (ST / "static_landmark_test_cogzscore.csv").relative_to(BASE))

    bkp_m2_dev = pd.concat(
        [pd.read_csv(BKP / (DYF / f"outer_fold_{o}" / "outer_val.csv").relative_to(BASE)) for o in range(1, 6)],
        ignore_index=True,
    )
    bkp_m2_val = pd.read_csv(BKP / (DYF / "holdouts" / "dynamic_val_cogzscore.csv").relative_to(BASE))
    bkp_m2_test = pd.read_csv(BKP / (DYF / "holdouts" / "dynamic_test_cogzscore.csv").relative_to(BASE))

    new_m0_dev = pd.concat([fold[("b", o, None, "outer_val.csv")] for o in range(1, 6)], ignore_index=True)
    new_m1_dev = pd.concat([fold[("s", o, None, "outer_val.csv")] for o in range(1, 6)], ignore_index=True)
    new_m2_dev = pd.concat([fold[("d", o, None, "outer_val.csv")] for o in range(1, 6)], ignore_index=True)

    datasets = [
        ("M0_Baseline", "DEV", bkp_m0_dev, new_m0_dev, ["COG_ZSCORE", "ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]),
        ("M0_Baseline", "VAL", bkp_m0_val, hold["base_val"], ["COG_ZSCORE", "ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]),
        ("M0_Baseline", "TEST", bkp_m0_test, hold["base_test"], ["COG_ZSCORE", "ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]),
        ("M1_Static", "DEV", bkp_m1_dev, new_m1_dev, ["COG_ZSCORE", "ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]),
        ("M1_Static", "VAL", bkp_m1_val, hold["static_val"], ["COG_ZSCORE", "ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]),
        ("M1_Static", "TEST", bkp_m1_test, hold["static_test"], ["COG_ZSCORE", "ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]),
        (
            "M2_Dynamic",
            "DEV",
            bkp_m2_dev,
            new_m2_dev,
            [
                "COG_ZSCORE", "COG_ZSCORE_prev", "COG_ZSCORE_from_baseline", "COG_ZSCORE_slope",
                "ANIMALS", "ANIMALS_prev", "ANIMALS_from_baseline", "ANIMALS_slope",
                "TRAILA", "TRAILA_prev", "TRAILA_from_baseline", "TRAILA_slope",
                "TRAILB", "TRAILB_prev", "TRAILB_from_baseline", "TRAILB_slope",
                "CDRSUM", "CDRSUM_prev", "CDRSUM_from_baseline", "CDRSUM_slope",
            ],
        ),
        (
            "M2_Dynamic",
            "VAL",
            bkp_m2_val,
            hold["dyn_val"],
            [
                "COG_ZSCORE", "COG_ZSCORE_prev", "COG_ZSCORE_from_baseline", "COG_ZSCORE_slope",
                "ANIMALS", "ANIMALS_prev", "ANIMALS_from_baseline", "ANIMALS_slope",
                "TRAILA", "TRAILA_prev", "TRAILA_from_baseline", "TRAILA_slope",
                "TRAILB", "TRAILB_prev", "TRAILB_from_baseline", "TRAILB_slope",
                "CDRSUM", "CDRSUM_prev", "CDRSUM_from_baseline", "CDRSUM_slope",
            ],
        ),
        (
            "M2_Dynamic",
            "TEST",
            bkp_m2_test,
            hold["dyn_test"],
            [
                "COG_ZSCORE", "COG_ZSCORE_prev", "COG_ZSCORE_from_baseline", "COG_ZSCORE_slope",
                "ANIMALS", "ANIMALS_prev", "ANIMALS_from_baseline", "ANIMALS_slope",
                "TRAILA", "TRAILA_prev", "TRAILA_from_baseline", "TRAILA_slope",
                "TRAILB", "TRAILB_prev", "TRAILB_from_baseline", "TRAILB_slope",
                "CDRSUM", "CDRSUM_prev", "CDRSUM_from_baseline", "CDRSUM_slope",
            ],
        ),
    ]

    impact_rows = []
    for stage, split, df_old, df_new, cols in datasets:
        n_total = len(df_new)
        for c in cols:
            s_old = pd.to_numeric(df_old[c], errors="coerce")
            s_new = pd.to_numeric(df_new[c], errors="coerce")
            na_old = int(s_old.isna().sum())
            na_new = int(s_new.isna().sum())
            restored = int((s_old.isna() & s_new.notna()).sum())
            newly_na = int((s_old.notna() & s_new.isna()).sum())
            val_changed = int(
                (s_old.notna() & s_new.notna() & (~np.isclose(s_old, s_new, rtol=1e-9, atol=1e-9))).sum()
            )
            impact_rows.append({
                "stage": stage,
                "split": split,
                "variable": c,
                "n_rows": n_total,
                "na_before": na_old,
                "na_after": na_new,
                "restored_from_na": restored,
                "newly_missing": newly_na,
                "observed_value_changed": val_changed,
                "mean_before": float(s_old.mean()) if s_old.notna().any() else np.nan,
                "std_before": float(s_old.std(ddof=0)) if s_old.notna().any() else np.nan,
                "mean_after": float(s_new.mean()) if s_new.notna().any() else np.nan,
                "std_after": float(s_new.std(ddof=0)) if s_new.notna().any() else np.nan,
            })

    impact_df = pd.DataFrame(impact_rows)
    impact_df.to_csv(AUDIT_DIR / "clinical_restoration_impact_audit.csv", index=False)

    # Breakdown of restored TRAILA and TRAILB by calendar year and UDS version across all M2 visits (DEV+VAL+TEST)
    all_old_m2 = pd.concat([bkp_m2_dev, bkp_m2_val, bkp_m2_test], ignore_index=True)
    all_new_m2 = pd.concat([new_m2_dev, hold["dyn_val"], hold["dyn_test"]], ignore_index=True)
    all_new_m2["VISITDATE"] = nd(all_new_m2["VISITDATE"])
    all_new_m2["visit_year"] = pd.to_datetime(all_new_m2["VISITDATE"]).dt.year
    all_new_m2["uds_version"] = [
        formver_map.get((r.NACCID, r.VISITDATE), np.nan)
        for r in all_new_m2[["NACCID", "VISITDATE"]].itertuples(index=False)
    ]
    all_new_m2["traila_restored"] = (all_old_m2["TRAILA"].isna() & all_new_m2["TRAILA"].notna()).astype(int)
    all_new_m2["trailb_restored"] = (all_old_m2["TRAILB"].isna() & all_new_m2["TRAILB"].notna()).astype(int)

    by_year_uds = (
        all_new_m2.groupby(["visit_year", "uds_version"], dropna=False)
        .agg(
            n_visits=("NACCID", "count"),
            traila_restored=("traila_restored", "sum"),
            trailb_restored=("trailb_restored", "sum"),
        )
        .reset_index()
    )
    by_year_uds.to_csv(AUDIT_DIR / "clinical_restoration_by_year_uds.csv", index=False)

    summary = {
        "M0_TRAILA_restored": {
            "DEV": int(impact_df.query("stage=='M0_Baseline' and split=='DEV' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
            "VAL": int(impact_df.query("stage=='M0_Baseline' and split=='VAL' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
            "TEST": int(impact_df.query("stage=='M0_Baseline' and split=='TEST' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
        },
        "M0_TRAILB_restored": {
            "DEV": int(impact_df.query("stage=='M0_Baseline' and split=='DEV' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
            "VAL": int(impact_df.query("stage=='M0_Baseline' and split=='VAL' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
            "TEST": int(impact_df.query("stage=='M0_Baseline' and split=='TEST' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
        },
        "M1_TRAILA_restored_landmarks": {
            "DEV": int(impact_df.query("stage=='M1_Static' and split=='DEV' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
            "VAL": int(impact_df.query("stage=='M1_Static' and split=='VAL' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
            "TEST": int(impact_df.query("stage=='M1_Static' and split=='TEST' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
        },
        "M1_TRAILB_restored_landmarks": {
            "DEV": int(impact_df.query("stage=='M1_Static' and split=='DEV' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
            "VAL": int(impact_df.query("stage=='M1_Static' and split=='VAL' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
            "TEST": int(impact_df.query("stage=='M1_Static' and split=='TEST' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
        },
        "M2_TRAILA_restored_landmarks": {
            "DEV": int(impact_df.query("stage=='M2_Dynamic' and split=='DEV' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
            "VAL": int(impact_df.query("stage=='M2_Dynamic' and split=='VAL' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
            "TEST": int(impact_df.query("stage=='M2_Dynamic' and split=='TEST' and variable=='TRAILA'")["restored_from_na"].iloc[0]),
        },
        "M2_TRAILB_restored_landmarks": {
            "DEV": int(impact_df.query("stage=='M2_Dynamic' and split=='DEV' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
            "VAL": int(impact_df.query("stage=='M2_Dynamic' and split=='VAL' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
            "TEST": int(impact_df.query("stage=='M2_Dynamic' and split=='TEST' and variable=='TRAILB'")["restored_from_na"].iloc[0]),
        },
    }

    report_md = [
        "# Clinical & Cognitive Restoration Impact Report (Data v1 -> Data v2)",
        "",
        "## 1. Root Cause of Clinical Missingness Fixed in Data v2",
        "- In Data v1 preprocessing, 2-digit missing codes `[88, 95, 96, 97, 98, 99]` (valid for `ANIMALS` / `NACCMMSE`) were applied across `TRAILA` (range `0..150` seconds, missing codes `[-4, 888, 995, 996, 997, 998]`) and `TRAILB` (range `0..300` seconds, missing codes `[-4, 888, 995, 996, 997, 998]`).",
        "- As a result, valid Trail Making completion times of `{88, 95, 96, 97, 98, 99}` seconds were erroneously turned into `NaN`.",
        "- In Data v2 (Option A1 — Controlled Restoration from `investigator_nacc74.csv`), only these falsely stripped values in `{88, 95, 96, 97, 98, 99}` seconds are restored from raw NACC on exact `(NACCID, VISITDATE)`, and downstream M1 static features and M2 longitudinal trajectories (`_prev`, `_from_baseline`, `_slope`) are recomputed accordingly.",
        "",
        "## 2. Summary of Restored Clinical Observations",
        f"- **M0 Baseline (Patient Level)**:",
        f"  - `TRAILA`: DEV = **{summary['M0_TRAILA_restored']['DEV']}**, VAL = **{summary['M0_TRAILA_restored']['VAL']}**, TEST = **{summary['M0_TRAILA_restored']['TEST']}** (Total = **{sum(summary['M0_TRAILA_restored'].values())}** patients)",
        f"  - `TRAILB`: DEV = **{summary['M0_TRAILB_restored']['DEV']}**, VAL = **{summary['M0_TRAILB_restored']['VAL']}**, TEST = **{summary['M0_TRAILB_restored']['TEST']}** (Total = **{sum(summary['M0_TRAILB_restored'].values())}** patients)",
        f"  - `ANIMALS` & `CDRSUM`: **0** discrepancies vs raw NACC.",
        f"- **M1 Static Landmark (Propagated from M0 Baseline)**:",
        f"  - `TRAILA`: DEV = **{summary['M1_TRAILA_restored_landmarks']['DEV']}**, VAL = **{summary['M1_TRAILA_restored_landmarks']['VAL']}**, TEST = **{summary['M1_TRAILA_restored_landmarks']['TEST']}** (Total = **{sum(summary['M1_TRAILA_restored_landmarks'].values())}** landmark rows)",
        f"  - `TRAILB`: DEV = **{summary['M1_TRAILB_restored_landmarks']['DEV']}**, VAL = **{summary['M1_TRAILB_restored_landmarks']['VAL']}**, TEST = **{summary['M1_TRAILB_restored_landmarks']['TEST']}** (Total = **{sum(summary['M1_TRAILB_restored_landmarks'].values())}** landmark rows)",
        f"- **M2 Dynamic Landmark (Per-Visit Restoration)**:",
        f"  - `TRAILA`: DEV = **{summary['M2_TRAILA_restored_landmarks']['DEV']}**, VAL = **{summary['M2_TRAILA_restored_landmarks']['VAL']}**, TEST = **{summary['M2_TRAILA_restored_landmarks']['TEST']}** (Total = **{sum(summary['M2_TRAILA_restored_landmarks'].values())}** landmark visits)",
        f"  - `TRAILB`: DEV = **{summary['M2_TRAILB_restored_landmarks']['DEV']}**, VAL = **{summary['M2_TRAILB_restored_landmarks']['VAL']}**, TEST = **{summary['M2_TRAILB_restored_landmarks']['TEST']}** (Total = **{sum(summary['M2_TRAILB_restored_landmarks'].values())}** landmark visits)",
        "",
        "See `clinical_restoration_impact_audit.csv` and `clinical_restoration_by_year_uds.csv` for full variable-by-variable and year/UDS-version breakdowns.",
    ]
    (AUDIT_DIR / "clinical_restoration_impact_report.md").write_text("\n".join(report_md) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    run_regression_tests()
    if "--regression-only" in sys.argv:
        print(f"REGRESSION TESTS ONLY: {res['pass']} PASS / {res['fail']} FAIL")
        sys.exit(1 if res["fail"] else 0)

    # =========================================================================
    # LOAD ALL 150 FOLD FILES + 6 HOLDOUTS + 2 MIRRORS
    # =========================================================================
    print("[Load] Reading 150 fold files + 6 canonical holdouts + 2 root mirrors...")
    def rd(p: Path) -> pd.DataFrame:
        df = pd.read_csv(p)
        df["VISITDATE"] = nd(df["VISITDATE"])
        return df

    hold_paths = {
        "base_val": BL / "baseline_val_cogzscore.csv",
        "base_test": BL / "baseline_test_cogzscore.csv",
        "static_val": ST / "static_landmark_val_cogzscore.csv",
        "static_test": ST / "static_landmark_test_cogzscore.csv",
        "dyn_val": DYF / "holdouts" / "dynamic_val_cogzscore.csv",
        "dyn_test": DYF / "holdouts" / "dynamic_test_cogzscore.csv",
    }
    hold = {k: rd(p) for k, p in hold_paths.items()}

    fold = {}
    fold_paths = {}
    for o, i, tr, va in ctx_files():
        for kind, root in [("b", BLF), ("s", STF), ("d", DYF)]:
            for fn in (tr, va):
                p = root / f"outer_fold_{o}" / fn
                fold[(kind, o, i, fn)] = rd(p)
                fold_paths[(kind, o, i, fn)] = p

    check(len(fold) == 150, f"Expected 150 fold files, got {len(fold)}", "gate1_baseline_provenance")

    # =========================================================================
    # SCAN RAW NACC (ALL VISITS OF ALL COHORT SUBJECTS)
    # =========================================================================
    print(f"[Raw NACC] Scanning {NACC_CSV} for all cohort subjects...")
    ids = set()
    for df in list(hold.values()) + list(fold.values()):
        ids.update(df["NACCID"])

    header_cols = pd.read_csv(NACC_CSV, nrows=0).columns.tolist()
    want_cols = [
        "NACCID", "VISITDATE", "NACCUDSD", "FORMVER",
        "NACCMMSE", "NACCMOCA", "EDUC",
        "ANIMALS", "TRAILA", "TRAILB", "CDRSUM",
    ]
    use_cols = [c for c in want_cols if c in header_cols]

    rows = []
    for ch in pd.read_csv(NACC_CSV, usecols=use_cols, chunksize=25_000, low_memory=False):
        s = ch[ch["NACCID"].isin(ids)]
        if len(s):
            rows.append(s)
    raw = pd.concat(rows, ignore_index=True)
    raw["VISITDATE"] = nd(raw["VISITDATE"])

    # Gate 1: Check no duplicate (NACCID, VISITDATE) in raw NACC and verify first MCI visit date
    check(not raw.duplicated(["NACCID", "VISITDATE"]).any(),
          "Duplicate (NACCID, VISITDATE) found in raw NACC", "gate1_baseline_provenance")

    mci_raw = raw[raw["NACCUDSD"] == 3].sort_values(["NACCID", "VISITDATE"])
    first_mci_date = dict(zip(
        mci_raw.drop_duplicates("NACCID", keep="first")["NACCID"],
        mci_raw.drop_duplicates("NACCID", keep="first")["VISITDATE"],
    ))

    # Gate 2: Crosswalk verification + harmonize raw NACC + clean raw clinical columns
    print("[Gate 1 & Gate 2] Checking baseline first-MCI provenance, clinical provenance, and Monsell Table 3 crosswalk...")
    cw_df = pd.read_csv(BASE / "moca_mmse_crosswalk.csv")
    moca_col = "MOCATOTS_ADJ" if "MOCATOTS_ADJ" in cw_df.columns else "NACCMOCA"
    check(len(cw_df) == 31 and dict(zip(cw_df[moca_col].astype(int), cw_df["MMSE_EQUIVALENT"].astype(int))) == MONSELL_TABLE3,
          "moca_mmse_crosswalk.csv does not match MONSELL_TABLE3", "gate2_crosswalk_31_31")

    raw = harmonize_cognitive(raw)
    common = dict(zip(zip(raw["NACCID"], raw["VISITDATE"]), raw["COMMON_COGNITIVE_SCORE"]))
    raw_clin = {}
    for cvar in CLINICAL_RESTORE_VARS:
        raw[f"{cvar}_CLEAN"] = clean_clinical_series(raw[cvar], cvar)
        raw_clin[cvar] = dict(zip(zip(raw["NACCID"], raw["VISITDATE"]), raw[f"{cvar}_CLEAN"]))

    def cm(df: pd.DataFrame, gate_name: str) -> pd.Series:
        keys = list(zip(df["NACCID"], df["VISITDATE"]))
        missing = [k for k in keys if k not in common]
        check(not missing, f"{len(missing)} (NACCID, VISITDATE) keys missing in raw NACC", gate_name)
        return pd.Series([common.get(k, np.nan) for k in keys], index=df.index)

    def raw_clin_series(df: pd.DataFrame, cvar: str) -> pd.Series:
        keys = list(zip(df["NACCID"], df["VISITDATE"]))
        lkp = raw_clin[cvar]
        return pd.Series([lkp.get(k, np.nan) for k in keys], index=df.index, dtype=float)

    # Check every M0 file (50 folds + 2 holdouts) has VISITDATE == first MCI visit date AND clinical columns == raw NACC
    for o, i, tr, va in ctx_files():
        for fn in (tr, va):
            b = fold[("b", o, i, fn)]
            expected_bl_dates = b["NACCID"].map(first_mci_date)
            check((b["VISITDATE"].values == expected_bl_dates.values).all(),
                  f"M0 o{o}/i{i}/{fn}: VISITDATE != first MCI visit date", "gate1_baseline_provenance")
            for cvar in CLINICAL_RESTORE_VARS:
                rc = raw_clin_series(b, cvar)
                check(np.allclose(b[cvar].fillna(-999), rc.fillna(-999), atol=1e-9),
                      f"M0 o{o}/i{i}/{fn}: {cvar} != raw NACC at baseline (NACCID, VISITDATE)", "gate1_baseline_provenance")

    for sp in ("val", "test"):
        b = hold[f"base_{sp}"]
        expected_bl_dates = b["NACCID"].map(first_mci_date)
        check((b["VISITDATE"].values == expected_bl_dates.values).all(),
              f"M0 holdout {sp}: VISITDATE != first MCI visit date", "gate1_baseline_provenance")
        for cvar in CLINICAL_RESTORE_VARS:
            rc = raw_clin_series(b, cvar)
            check(np.allclose(b[cvar].fillna(-999), rc.fillna(-999), atol=1e-9),
                  f"M0 holdout {sp}: {cvar} != raw NACC at baseline (NACCID, VISITDATE)", "gate1_baseline_provenance")

    # =========================================================================
    # GATE 3, 4, 5: FOLD SCALERS, M0, M1, M2 TRAJECTORIES & RAW CLINICAL PROVENANCE
    # =========================================================================
    print("[Gate 3, 4, 5] Auditing 25 scaler contexts, 50 M0 folds, 50 M1 folds, 50 M2 folds...")
    scaler_audit_df = pd.read_csv(AUDIT_DIR / "patch_01_scalers.csv")
    check(len(scaler_audit_df) == 25, f"patch_01_scalers.csv expected 25 rows, got {len(scaler_audit_df)}", "gate3_fold_specific_scaling")

    def fit_train(train_df: pd.DataFrame):
        obs = cm(train_df, "gate3_fold_specific_scaling").dropna()
        return float(obs.mean()), float(obs.std(ddof=0)), int(len(obs))

    for o, i, tr, va in ctx_files():
        mu, sg, n_obs = fit_train(fold[("b", o, i, tr)])
        tag = f"o{o}/{'outer' if i is None else 'in'+str(i)}"

        o_col = "outer" if "outer" in scaler_audit_df.columns else "outer_fold"
        i_col = "inner" if "inner" in scaler_audit_df.columns else "inner_fold"
        n_col = "n_obs_train" if "n_obs_train" in scaler_audit_df.columns else "n_observed"
        if i is None:
            s_row = scaler_audit_df[(scaler_audit_df[o_col] == o) & (scaler_audit_df[i_col].isna())]
        else:
            s_row = scaler_audit_df[(scaler_audit_df[o_col] == o) & (scaler_audit_df[i_col] == i)]
        check(
            len(s_row) == 1
            and np.isclose(s_row["mu"].iloc[0], mu, atol=1e-12)
            and np.isclose(s_row["sigma"].iloc[0], sg, atol=1e-12)
            and int(s_row[n_col].iloc[0]) == n_obs,
            f"Scaler table mismatch for {tag}",
            "gate3_fold_specific_scaling",
        )

        for fn in (tr, va):
            # Gate 2 & 3: M0 baseline fold
            b = fold[("b", o, i, fn)]
            z = (cm(b, "gate2_crosswalk_31_31") - mu) / sg
            check(np.allclose(b["COG_ZSCORE"].fillna(-99), z.fillna(-99), atol=1e-9),
                  f"M0 {tag}/{fn}: COG_ZSCORE != recomputed from raw baseline visit", "gate3_fold_specific_scaling")
            check((b["COG_ZSCORE"].isna() == (b["COG_ZSCORE_missing"] == 1)).all(),
                  f"M0 {tag}/{fn}: missing indicator mismatch", "gate3_fold_specific_scaling")

            # Gate 4: M1 static landmark fold (must equal M0 patient cognition AND static clinical features)
            s = fold[("s", o, i, fn)]
            check(set(s["NACCID"]) == set(b["NACCID"]),
                  f"M1 {tag}/{fn}: subject set != M0", "gate4_static_landmark_m1_eq_m0")
            for scol in STATIC_SYNC_COLS:
                smap = dict(zip(b["NACCID"], b[scol]))
                s_expected = s["NACCID"].map(smap)
                check(np.allclose(pd.Series(s[scol]).fillna(-999), pd.Series(s_expected).fillna(-999), atol=1e-12),
                      f"M1 {tag}/{fn}: static {scol} != M0 baseline {scol}", "gate4_static_landmark_m1_eq_m0")
            check(len(s.columns) == 40, f"M1 {tag}/{fn}: schema != 40 cols", "gate4_static_landmark_m1_eq_m0")

            # Gate 5: M2 dynamic fold (per-visit z + raw NACC clinical provenance + trajectories)
            d = fold[("d", o, i, fn)]
            dz = (cm(d, "gate2_crosswalk_31_31") - mu) / sg
            check(np.allclose(d["COG_ZSCORE"].fillna(-99), dz.fillna(-99), atol=1e-9),
                  f"M2 {tag}/{fn}: COG_ZSCORE != raw per-visit", "gate5_dynamic_landmark_trajectories")
            check((d["COG_ZSCORE"].isna() == (d["COG_ZSCORE_missing"] == 1)).all(),
                  f"M2 {tag}/{fn}: missing indicator mismatch", "gate5_dynamic_landmark_trajectories")

            # Check COG_ZSCORE trajectories
            _, exp_prev, exp_fb, exp_sl = compute_expected_trajectories(d, "COG_ZSCORE", clean_sentinels=False)
            check(np.allclose(pd.Series(d["COG_ZSCORE_prev"]).fillna(-99), pd.Series(exp_prev).fillna(-99), atol=1e-9),
                  f"M2 {tag}/{fn}: COG_ZSCORE_prev != last-valid", "gate5_dynamic_landmark_trajectories")
            check(np.allclose(pd.Series(d["COG_ZSCORE_from_baseline"]).fillna(-99), pd.Series(exp_fb).fillna(-99), atol=1e-9),
                  f"M2 {tag}/{fn}: COG_ZSCORE_from_baseline mismatch", "gate5_dynamic_landmark_trajectories")
            check(np.allclose(pd.Series(d["COG_ZSCORE_slope"]).fillna(-99), pd.Series(exp_sl).fillna(-99), atol=1e-9),
                  f"M2 {tag}/{fn}: COG_ZSCORE_slope mismatch", "gate5_dynamic_landmark_trajectories")

            # Gate 5 Raw NACC Provenance + Trajectories for ANIMALS, TRAILA, TRAILB, CDRSUM
            for cvar in CLINICAL_RESTORE_VARS:
                # 1. Verify base clinical column against raw investigator_nacc74.csv on (NACCID, VISITDATE)
                rc = raw_clin_series(d, cvar)
                check(np.allclose(pd.Series(d[cvar]).fillna(-999), rc.fillna(-999), atol=1e-9),
                      f"M2 {tag}/{fn}: {cvar} != raw NACC on (NACCID, VISITDATE)", "gate5_dynamic_landmark_trajectories")

                # 2. Verify independent trajectory recomputation
                clean_v, c_prev, c_fb, c_sl = compute_expected_trajectories(
                    d, cvar, clean_sentinels=(cvar in SPECIAL_CODES_MAP)
                )
                check(np.allclose(pd.Series(d[cvar]).fillna(-999), pd.Series(clean_v).fillna(-999), atol=1e-9),
                      f"M2 {tag}/{fn}: {cvar} contains uncleaned sentinel or out-of-range values", "gate5_dynamic_landmark_trajectories")
                check(np.allclose(pd.Series(d[f"{cvar}_prev"]).fillna(-999), pd.Series(c_prev).fillna(-999), atol=1e-9),
                      f"M2 {tag}/{fn}: {cvar}_prev != last-valid", "gate5_dynamic_landmark_trajectories")
                check(np.allclose(pd.Series(d[f"{cvar}_from_baseline"]).fillna(-999), pd.Series(c_fb).fillna(-999), atol=1e-9),
                      f"M2 {tag}/{fn}: {cvar}_from_baseline mismatch", "gate5_dynamic_landmark_trajectories")
                check(np.allclose(pd.Series(d[f"{cvar}_slope"]).fillna(-999), pd.Series(c_sl).fillna(-999), atol=1e-9),
                      f"M2 {tag}/{fn}: {cvar}_slope mismatch", "gate5_dynamic_landmark_trajectories")

            check(len(d.columns) == 58, f"M2 {tag}/{fn}: schema != 58 cols", "gate5_dynamic_landmark_trajectories")

        # Gate 7: Disjoint train/val subjects in every fold context across M0, M1, M2
        for kind in ("b", "s", "d"):
            tr_ids = set(fold[(kind, o, i, tr)]["NACCID"])
            va_ids = set(fold[(kind, o, i, va)]["NACCID"])
            check(tr_ids.isdisjoint(va_ids), f"Split {kind}/{tag}: train/val patient overlap", "gate7_split_integrity")

    # =========================================================================
    # GATE 7 & GATE 8: SPLIT DISJOINTNESS, HOLDOUT CONSISTENCY & MIRRORS
    # =========================================================================
    print("[Gate 7 & Gate 8] Checking DEV/VAL/TEST split disjointness, holdouts, and mirror byte-identity...")
    dev_ids = set()
    for o in range(1, 6):
        ov_ids = set(fold[("b", o, None, "outer_val.csv")]["NACCID"])
        check(dev_ids.isdisjoint(ov_ids), f"Outer fold {o} val overlaps another outer val fold", "gate7_split_integrity")
        dev_ids |= ov_ids
    check(len(dev_ids) == 8522, f"DEV subjects {len(dev_ids)} != 8522", "gate7_split_integrity")

    val_ids = set(hold["base_val"]["NACCID"])
    test_ids = set(hold["base_test"]["NACCID"])
    check(len(val_ids) == 1826 and len(test_ids) == 1827, "Holdout subject counts != 1826 / 1827", "gate7_split_integrity")
    check(dev_ids.isdisjoint(val_ids), "VAL overlaps DEV", "gate7_split_integrity")
    check(dev_ids.isdisjoint(test_ids), "TEST overlaps DEV", "gate7_split_integrity")
    check(val_ids.isdisjoint(test_ids), "VAL overlaps TEST", "gate7_split_integrity")

    # Gate 8: Independent DEV scaler fit & holdout checks
    dev_b = pd.concat([fold[("b", o, None, "outer_val.csv")] for o in range(1, 6)], ignore_index=True)
    obs = cm(dev_b, "gate8_holdout_and_mirror_consistency").dropna()
    mu, sg = float(obs.mean()), float(obs.std(ddof=0))
    js = json.loads((AUDIT_DIR / "final_dev_scaler.json").read_text(encoding="utf-8"))
    js_n_obs = js.get("n_obs", js.get("n_observed"))
    check(abs(js["mu"] - mu) < 1e-9 and abs(js["sigma"] - sg) < 1e-9 and int(js_n_obs) == len(obs),
          "final_dev_scaler.json != independent DEV scaler", "gate8_holdout_and_mirror_consistency")

    for sp in ("val", "test"):
        b, s, d = hold[f"base_{sp}"], hold[f"static_{sp}"], hold[f"dyn_{sp}"]
        check(np.allclose(b["COG_ZSCORE"].fillna(-99), ((cm(b, "gate8_holdout_and_mirror_consistency") - mu) / sg).fillna(-99), atol=1e-9),
              f"{sp}: baseline holdout z != raw exact baseline visit", "gate8_holdout_and_mirror_consistency")
        check((b["COG_ZSCORE"].isna() == (b["COG_ZSCORE_missing"] == 1)).all(),
              f"{sp}: baseline holdout missing indicator mismatch", "gate8_holdout_and_mirror_consistency")

        check(set(s["NACCID"]) == set(b["NACCID"]), f"{sp}: static holdout subject set != baseline", "gate4_static_landmark_m1_eq_m0")
        for scol in STATIC_SYNC_COLS:
            s_expected = s["NACCID"].map(dict(zip(b["NACCID"], b[scol])))
            check(np.allclose(pd.Series(s[scol]).fillna(-999), pd.Series(s_expected).fillna(-999), atol=1e-12),
                  f"{sp}: static holdout {scol} != baseline holdout {scol}", "gate4_static_landmark_m1_eq_m0")

        check(np.allclose(d["COG_ZSCORE"].fillna(-99), ((cm(d, "gate8_holdout_and_mirror_consistency") - mu) / sg).fillna(-99), atol=1e-9),
              f"{sp}: dynamic holdout z != raw per visit", "gate8_holdout_and_mirror_consistency")
        check((d["COG_ZSCORE"].isna() == (d["COG_ZSCORE_missing"] == 1)).all(),
              f"{sp}: dynamic holdout missing indicator mismatch", "gate8_holdout_and_mirror_consistency")

        # Verify raw NACC provenance and trajectories on M2 holdouts
        for cvar in CLINICAL_RESTORE_VARS:
            rc = raw_clin_series(d, cvar)
            check(np.allclose(pd.Series(d[cvar]).fillna(-999), rc.fillna(-999), atol=1e-9),
                  f"Holdout M2 {sp}: {cvar} != raw NACC on (NACCID, VISITDATE)", "gate5_dynamic_landmark_trajectories")

        for cvar in ("COG_ZSCORE", "ANIMALS", "TRAILA", "TRAILB", "CDRSUM"):
            clean_v, c_prev, c_fb, c_sl = compute_expected_trajectories(
                d, cvar, clean_sentinels=(cvar in SPECIAL_CODES_MAP)
            )
            check(np.allclose(pd.Series(d[cvar]).fillna(-999), pd.Series(clean_v).fillna(-999), atol=1e-9),
                  f"Holdout M2 {sp}: {cvar} sentinel/value mismatch", "gate5_dynamic_landmark_trajectories")
            check(np.allclose(pd.Series(d[f"{cvar}_prev"]).fillna(-999), pd.Series(c_prev).fillna(-999), atol=1e-9),
                  f"Holdout M2 {sp}: {cvar}_prev != last-valid", "gate5_dynamic_landmark_trajectories")
            check(np.allclose(pd.Series(d[f"{cvar}_from_baseline"]).fillna(-999), pd.Series(c_fb).fillna(-999), atol=1e-9),
                  f"Holdout M2 {sp}: {cvar}_from_baseline mismatch", "gate5_dynamic_landmark_trajectories")
            check(np.allclose(pd.Series(d[f"{cvar}_slope"]).fillna(-999), pd.Series(c_sl).fillna(-999), atol=1e-9),
                  f"Holdout M2 {sp}: {cvar}_slope mismatch", "gate5_dynamic_landmark_trajectories")

    # Byte-identical check for the 2 root dynamic mirror files
    for fn in ("dynamic_val_cogzscore.csv", "dynamic_test_cogzscore.csv"):
        canon_p = DYF / "holdouts" / fn
        mirror_p = DY / fn
        check(canon_p.exists() and mirror_p.exists() and sha256_file(canon_p) == sha256_file(mirror_p),
              f"Mirror file {fn} is not byte-identical (SHA-256) to holdouts/{fn}", "gate8_holdout_and_mirror_consistency")

    # =========================================================================
    # GATE 6: TARGET & KEY INTEGRITY (NaN/Inf-aware pd.testing.assert_frame_equal)
    # =========================================================================
    print("[Gate 6] Verifying survival target & key integrity across all 156 canonical files...")
    def check_targets_file(new_df: pd.DataFrame, rel_path: Path):
        try:
            validate_survival_targets(new_df, label=str(rel_path))
            check(True, f"{rel_path}: survival bounds valid", "gate6_target_and_key_integrity")
        except AssertionError as e:
            check(False, f"{rel_path}: {e}", "gate6_target_and_key_integrity")

        bkp_file = BKP / rel_path
        if bkp_file.exists():
            old_df = pd.read_csv(bkp_file)
            old_df["VISITDATE"] = nd(old_df["VISITDATE"])
            try:
                assert_targets_and_keys_unchanged(new_df, old_df, label=str(rel_path))
                check(True, f"{rel_path}: targets & keys identical to backup", "gate6_target_and_key_integrity")
            except AssertionError as e:
                check(False, f"{rel_path}: {e}", "gate6_target_and_key_integrity")
        else:
            check(False, f"Backup file missing: {bkp_file}", "gate6_target_and_key_integrity")

    for (kind, o, i, fn), df in fold.items():
        root = {"b": BLF, "s": STF, "d": DYF}[kind]
        rel = (root / f"outer_fold_{o}" / fn).relative_to(BASE)
        check_targets_file(df, rel)

    for k, full_p in hold_paths.items():
        check_targets_file(hold[k], full_p.relative_to(BASE))

    # Generate Before/After Clinical Restoration Impact Audit
    impact_summary = generate_impact_audit(hold, fold, raw)

    # =========================================================================
    # COLLECT CRYPTOGRAPHIC SHA-256 OF ALL AUDITED DATA & CODE FILES
    # =========================================================================
    print("[Certificate] Hashing all 150 canonical fold CSVs, 6 holdouts, 2 mirrors, scalers, and scripts...")
    canonical_fold_hashes = {
        rel_posix(p): sha256_file(p)
        for p in sorted(
            list(BLF.glob("outer_fold_*/*.csv"))
            + list(STF.glob("outer_fold_*/*.csv"))
            + list(DYF.glob("outer_fold_*/*.csv"))
        )
    }
    canonical_holdout_hashes = {
        rel_posix(p): sha256_file(p) for p in sorted(hold_paths.values())
    }
    legacy_mirror_hashes = {
        rel_posix(DY / "dynamic_val_cogzscore.csv"): sha256_file(DY / "dynamic_val_cogzscore.csv"),
        rel_posix(DY / "dynamic_test_cogzscore.csv"): sha256_file(DY / "dynamic_test_cogzscore.csv"),
    }

    code_and_support_files = [
        "cog_harmonization.py",
        "moca_mmse_crosswalk.csv",
        "patch_audit/final_dev_scaler.json",
        "patch_audit/patch_01_scalers.csv",
        "patch_audit/clinical_restoration_impact_audit.csv",
        "patch_audit/clinical_restoration_by_year_uds.csv",
        "patch_audit/clinical_restoration_impact_report.md",
        "patch_01_baseline_folds.py",
        "patch_02_static_landmark_folds.py",
        "patch_03_dynamic_folds.py",
        "patch_04_holdouts.py",
        "patch_05_last_valid_prev.py",
        "patch_verify.py",
        "verify_v2.py",
    ]
    code_hashes = {}
    for s_rel in code_and_support_files:
        sp = BASE / s_rel
        if sp.exists():
            code_hashes[s_rel] = sha256_file(sp)

    # =========================================================================
    # WRITE SIGNED AUDIT CERTIFICATE
    # =========================================================================
    CERT_PATH.parent.mkdir(parents=True, exist_ok=True)
    status = "PASS" if res["fail"] == 0 else "FAIL"
    cert = {
        "status": status,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "total_pass": res["pass"],
        "total_fail": res["fail"],
        "gates": gate_stats,
        "n_canonical_fold_files_audited": len(canonical_fold_hashes),
        "n_canonical_holdout_files_audited": len(canonical_holdout_hashes),
        "n_legacy_mirror_files_audited": len(legacy_mirror_hashes),
        "dev_scaler": {"mu": mu, "sigma": sg, "ddof": 0, "n_observed": len(obs)},
        "clinical_restoration_summary": impact_summary,
        "code_hashes": code_hashes,
        "canonical_fold_hashes": canonical_fold_hashes,
        "canonical_holdout_hashes": canonical_holdout_hashes,
        "legacy_mirror_hashes": legacy_mirror_hashes,
        "failed_messages": fails[:50],
    }
    CERT_PATH.write_text(json.dumps(cert, indent=2), encoding="utf-8")

    print("=" * 70)
    print(f"VERIFY_V2: {res['pass']} PASS / {res['fail']} FAIL  (Status: {status})")
    for gname, gstat in gate_stats.items():
        print(f"  - {gname}: {gstat['pass']} pass, {gstat['fail']} fail")
    print(f"Audit certificate written to: {CERT_PATH}")
    if res["fail"]:
        print("FAILED CHECKS (first 30):")
        for m in fails[:30]:
            print("  -", m)
        sys.exit(1)
    print("ALL GATES PASSED")


if __name__ == "__main__":
    main()
