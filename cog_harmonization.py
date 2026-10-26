#!/usr/bin/env python3
"""
cog_harmonization.py
====================
Single source of truth for NACC Cognitive Harmonization & Clinical Variable Cleaning (Data v2):
  1. Monsell et al. (2016) Table 3 (PMC4834278) 31-point equipercentile crosswalk
     mapping education-adjusted MoCA (NACCMOCA, 0..30) -> MMSE_EQUIVALENT (6..30).
  2. Authoritative NACC special/missing code cleaning for cognitive and clinical variables
     (NACCMMSE, NACCMOCA, MOCATOTS, EDUC, ANIMALS, TRAILA, TRAILB, CDRSUM).
  3. Controlled restoration of clinical variables (ANIMALS, TRAILA, TRAILB, CDRSUM) from raw NACC
     strictly by (NACCID, VISITDATE), recovering valid TRAILA/TRAILB completion times in
     {88, 95, 96, 97, 98, 99} seconds that were erroneously removed by 2-digit sentinel filters in v1.
  4. NaN/Inf-aware target and key integrity assertions using pandas.testing.assert_frame_equal
     plus explicit interval-censored survival target validity checks.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# =============================================================================
# 1. AUTHORITATIVE MONSELL TABLE 3 (PMC4834278)
# =============================================================================
# Source: Monsell, S.E., et al. (2016). "Results From the NACC Uniform Data Set
#         Neuropsychological Battery Crosswalk Study." Alzheimer Dis Assoc Disord,
#         30(2), 134-139. PMC4834278, Table 3 ("Equivalent MMSE score for a given MoCA score").
# Input : NACCMOCA (NACC education-adjusted MoCA total score, integer 0..30)
# Output: Equivalent MMSE score (integer 6..30)
MONSELL_TABLE3: Dict[int, int] = {
     0:  6,   1:  9,   2: 10,   3: 11,   4: 12,   5: 12,
     6: 13,   7: 14,   8: 15,   9: 15,  10: 16,  11: 17,
    12: 18,  13: 19,  14: 20,  15: 21,  16: 22,  17: 23,
    18: 24,  19: 25,  20: 26,  21: 27,  22: 28,  23: 28,
    24: 29,  25: 29,  26: 29,  27: 30,  28: 30,  29: 30,
    30: 30,
}

# =============================================================================
# 2. AUTHORITATIVE NACC SPECIAL / SENTINEL CODES & VALID RANGES
# =============================================================================
# Per NACC UDS Researcher's Data Dictionary:
#   - NACCMMSE : valid 0..30; special codes: -4 (not available), 88 (not administered),
#                95 (physical problem), 96 (cognitive/behavioral problem), 97 (other), 98 (verbal refusal)
#   - NACCMOCA : valid 0..30; special codes: -4 (not available), 88 (not administered),
#                99 (unknown / cannot compute because EDUC=99 or MOCATOTS missing)
#   - MOCATOTS : valid 0..30; special codes: -4, 88, 95, 96, 97, 98, 99
#   - EDUC     : valid 0..36; special codes: -4, 99
#   - ANIMALS  : valid 0..77; special codes: -4, 88, 95, 96, 97, 98, 99
#   - TRAILA   : valid 0..150 seconds; special codes: -4, 888, 995, 996, 997, 998, 999
#                (NOTE: 88, 95, 96, 97, 98, 99 are VALID completion times in seconds!)
#   - TRAILB   : valid 0..300 seconds; special codes: -4, 888, 995, 996, 997, 998, 999
#                (NOTE: 88, 95, 96, 97, 98, 99 are VALID completion times in seconds!)
#   - CDRSUM   : valid 0.0..18.0; special codes: -4, 99
SPECIAL_CODES_MAP: Dict[str, List[float]] = {
    "NACCMMSE": [-4, 88, 95, 96, 97, 98, 99],
    "NACCMOCA": [-4, 88, 95, 96, 97, 98, 99],
    "MOCATOTS": [-4, 88, 95, 96, 97, 98, 99],
    "EDUC":     [-4, 99],
    "ANIMALS":  [-4, 88, 95, 96, 97, 98, 99],
    "TRAILA":   [-4, 888, 995, 996, 997, 998, 999],
    "TRAILB":   [-4, 888, 995, 996, 997, 998, 999],
    "CDRSUM":   [-4, 99, 99.0],
}

VALID_RANGES: Dict[str, Tuple[float, float]] = {
    "NACCMMSE": (0.0, 30.0),
    "NACCMOCA": (0.0, 30.0),
    "MOCATOTS": (0.0, 30.0),
    "EDUC":     (0.0, 36.0),
    "ANIMALS":  (0.0, 77.0),
    "TRAILA":   (0.0, 150.0),
    "TRAILB":   (0.0, 300.0),
    "CDRSUM":   (0.0, 18.0),
}

CLINICAL_RESTORE_VARS: List[str] = ["ANIMALS", "TRAILA", "TRAILB", "CDRSUM"]
FALSELY_STRIPPED_TRAIL_TIMES: set = {88.0, 95.0, 96.0, 97.0, 98.0, 99.0}

TARGET_COLS: List[str] = ["event", "left_days", "right_days", "left_time", "right_time"]
KEY_COLS: List[str] = ["NACCID", "VISITDATE"]


def normalize_date_series(s: pd.Series) -> pd.Series:
    """Normalize date series to YYYY-MM-DD strings."""
    return pd.to_datetime(s, errors="raise").dt.strftime("%Y-%m-%d")


def clean_clinical_series(s: pd.Series, var_name: str) -> pd.Series:
    """
    Replace NACC sentinel/special codes with NaN and enforce valid numerical bounds
    for any clinical or cognitive variable defined in SPECIAL_CODES_MAP / VALID_RANGES.
    """
    out = pd.to_numeric(s, errors="coerce").astype(float)
    if var_name in SPECIAL_CODES_MAP:
        out = out.replace(SPECIAL_CODES_MAP[var_name], np.nan)
    if var_name in VALID_RANGES:
        lo, hi = VALID_RANGES[var_name]
        out = out.where((out >= lo) & (out <= hi), np.nan)
    return out


def harmonize_cognitive(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean NACCMMSE and NACCMOCA and compute MMSE_EQUIVALENT and COMMON_COGNITIVE_SCORE
    (MMSE priority, fallback to Monsell Table 3 equipercentile crosswalk of NACCMOCA).
    """
    out = df.copy()
    out["NACCMMSE_CLEAN"] = clean_clinical_series(out["NACCMMSE"], "NACCMMSE")
    out["NACCMOCA_CLEAN"] = clean_clinical_series(out["NACCMOCA"], "NACCMOCA")
    out["MMSE_EQUIVALENT"] = out["NACCMOCA_CLEAN"].round().map(MONSELL_TABLE3)

    # Verify 100% of valid NACCMOCA values mapped
    unmapped = out["NACCMOCA_CLEAN"].notna() & out["MMSE_EQUIVALENT"].isna()
    if unmapped.any():
        bad_vals = out.loc[unmapped, "NACCMOCA_CLEAN"].unique().tolist()
        raise ValueError(f"Unmapped NACCMOCA values encountered: {bad_vals}")

    out["COMMON_COGNITIVE_SCORE"] = np.where(
        out["NACCMMSE_CLEAN"].notna(),
        out["NACCMMSE_CLEAN"],
        out["MMSE_EQUIVALENT"],
    )
    out["COG_SOURCE"] = np.select(
        [
            out["NACCMMSE_CLEAN"].notna(),
            out["NACCMMSE_CLEAN"].isna() & out["MMSE_EQUIVALENT"].notna(),
        ],
        ["MMSE", "MOCA_CROSSWALK"],
        default="MISSING",
    )
    out["COG_ZSCORE_missing"] = out["COMMON_COGNITIVE_SCORE"].isna().astype(int)
    return out


def load_raw_nacc_harmonized(
    nacc_csv_path: Path,
    cohort_ids: Optional[set] = None,
    chunksize: int = 25_000,
) -> pd.DataFrame:
    """
    Stream raw NACC CSV (read-only), filter to cohort NACCIDs (if provided), normalize VISITDATE
    to YYYY-MM-DD, verify zero duplicate (NACCID, VISITDATE) pairs, clean clinical variables
    (ANIMALS, TRAILA, TRAILB, CDRSUM), and compute COMMON_COGNITIVE_SCORE.
    """
    usecols = [
        "NACCID", "VISITDATE", "NACCUDSD", "FORMVER",
        "NACCMMSE", "NACCMOCA", "MOCATOTS", "EDUC",
        "ANIMALS", "TRAILA", "TRAILB", "CDRSUM",
    ]
    # Check available columns in header first in case FORMVER is absent in synthetic test CSVs
    header_cols = pd.read_csv(nacc_csv_path, nrows=0).columns.tolist()
    actual_usecols = [c for c in usecols if c in header_cols]

    chunks = []
    for ch in pd.read_csv(nacc_csv_path, usecols=actual_usecols, chunksize=chunksize, low_memory=False):
        if cohort_ids is not None:
            ch = ch[ch["NACCID"].isin(cohort_ids)]
        if len(ch) > 0:
            chunks.append(ch)

    if not chunks:
        raise ValueError(f"No matching NACCID rows found in {nacc_csv_path}")

    raw = pd.concat(chunks, ignore_index=True)
    raw["VISITDATE"] = normalize_date_series(raw["VISITDATE"])

    dup_mask = raw.duplicated(subset=["NACCID", "VISITDATE"], keep=False)
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        raise AssertionError(f"Found {n_dups} duplicate (NACCID, VISITDATE) rows in raw NACC!")

    raw = harmonize_cognitive(raw)
    for cvar in CLINICAL_RESTORE_VARS:
        if cvar in raw.columns:
            raw[f"{cvar}_CLEAN"] = clean_clinical_series(raw[cvar], cvar)
    return raw


def restore_clinical_from_raw(
    df: pd.DataFrame,
    raw_clinical_Lookups: Dict[str, Dict[Tuple[str, str], float]],
    label: str = "",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """
    Controlled restoration of ANIMALS, TRAILA, TRAILB, CDRSUM from raw NACC by exact (NACCID, VISITDATE):
      1. Clean existing df[var] using clean_clinical_series(df[var], var) to strip any uncleaned sentinels.
      2. Lookup raw cleaned value at exact (NACCID, VISITDATE).
      3. Only restore NaN -> raw_val when the raw value was falsely stripped by preprocessing v1
         (specifically TRAILA/TRAILB completion times in {88, 95, 96, 97, 98, 99} seconds).
      4. Assert 100% agreement between the resulting column and raw NACC cleaned values at (NACCID, VISITDATE),
         guaranteeing zero unexplained NaNs or value discrepancies.
    """
    out = df.copy()
    vd_norm = normalize_date_series(out["VISITDATE"])
    keys = list(zip(out["NACCID"], vd_norm))

    stats: Dict[str, Dict[str, int]] = {}
    for var in CLINICAL_RESTORE_VARS:
        if var not in out.columns or var not in raw_clinical_Lookups:
            continue
        lkp = raw_clinical_Lookups[var]
        missing_keys = [k for k in keys if k not in lkp]
        if missing_keys:
            raise KeyError(
                f"[{label}] {len(missing_keys)} (NACCID, VISITDATE) keys missing in raw NACC lookup for {var}: "
                f"sample={missing_keys[:5]}"
            )

        raw_vals = pd.Series([lkp[k] for k in keys], index=out.index, dtype=float)
        orig_numeric = pd.to_numeric(out[var], errors="coerce").astype(float)
        cleaned_existing = clean_clinical_series(orig_numeric, var)

        sentinel_cleaned = int((orig_numeric.notna() & cleaned_existing.isna()).sum())

        # Controlled restoration: only restore NaN in cleaned_existing if raw_vals is in FALSELY_STRIPPED_TRAIL_TIMES
        if var in ("TRAILA", "TRAILB"):
            restore_mask = cleaned_existing.isna() & raw_vals.isin(FALSELY_STRIPPED_TRAIL_TIMES)
            restored_series = cleaned_existing.where(~restore_mask, raw_vals)
            n_restored = int(restore_mask.sum())
        else:
            restored_series = cleaned_existing
            n_restored = 0

        # Verify 100% match with raw NACC cleaned series (no unexplained NaNs or value drift allowed)
        mismatch_mask = ~(
            (restored_series.isna() & raw_vals.isna())
            | np.isclose(restored_series.fillna(-999.0), raw_vals.fillna(-999.0), rtol=1e-12, atol=1e-12)
        )
        if mismatch_mask.any():
            n_bad = int(mismatch_mask.sum())
            sample_bad = out.loc[mismatch_mask, ["NACCID", "VISITDATE"]].head(5).to_dict(orient="records")
            raise AssertionError(
                f"[{label}] {var} has {n_bad} unexplained mismatches vs raw NACC after controlled restoration: "
                f"{sample_bad}"
            )

        out[var] = restored_series
        stats[var] = {
            "sentinel_cleaned": sentinel_cleaned,
            "restored_from_raw": n_restored,
            "na_before": int(orig_numeric.isna().sum()),
            "na_after": int(restored_series.isna().sum()),
        }

    return out, stats


def assert_targets_and_keys_unchanged(
    df_new: pd.DataFrame,
    df_old: pd.DataFrame,
    check_cols: Optional[List[str]] = None,
    label: str = "",
) -> None:
    """
    NaN-aware and Inf-aware comparison of identifiers and survival target columns
    between df_new and df_old using pandas.testing.assert_frame_equal.
    """
    if check_cols is None:
        check_cols = [c for c in (KEY_COLS + TARGET_COLS) if c in df_old.columns]

    if len(df_new) != len(df_old):
        raise AssertionError(f"[{label}] Row count mismatch: new={len(df_new)} vs old={len(df_old)}")

    a = df_new[check_cols].reset_index(drop=True).copy()
    b = df_old[check_cols].reset_index(drop=True).copy()
    if "VISITDATE" in check_cols:
        a["VISITDATE"] = normalize_date_series(a["VISITDATE"])
        b["VISITDATE"] = normalize_date_series(b["VISITDATE"])

    pd.testing.assert_frame_equal(
        a, b,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
        obj=f"TargetsAndKeys[{label}]",
    )


def validate_survival_targets(df: pd.DataFrame, label: str = "") -> None:
    """
    Validate interval-censored survival target invariants:
      - event in {0, 1} (no NaN)
      - left_days >= 0, left_time >= 0 (no NaN, finite)
      - For event == 1: right_days > left_days, finite; right_time > left_time, finite
      - For event == 0: right_days == +inf, right_time == +inf
    """
    if not set(TARGET_COLS).issubset(df.columns):
        return

    ev = df["event"]
    if ev.isna().any() or not set(ev.unique()).issubset({0, 1}):
        raise AssertionError(f"[{label}] Invalid event values: {ev.unique()}")

    for col in ("left_days", "left_time"):
        s = df[col]
        if s.isna().any() or np.isinf(s).any() or (s < 0).any():
            raise AssertionError(f"[{label}] Invalid {col}: contains NaN, Inf, or negative values")

    conv = df[ev == 1]
    if len(conv) > 0:
        if conv["right_days"].isna().any() or np.isinf(conv["right_days"]).any():
            raise AssertionError(f"[{label}] Converter right_days contains NaN or Inf")
        if not (conv["right_days"] > conv["left_days"]).all():
            raise AssertionError(f"[{label}] Converter right_days <= left_days")
        if not (conv["right_time"] > conv["left_time"]).all():
            raise AssertionError(f"[{label}] Converter right_time <= left_time")

    cens = df[ev == 0]
    if len(cens) > 0:
        if not np.isposinf(cens["right_days"]).all():
            raise AssertionError(f"[{label}] Censored right_days must be +inf")
        if not np.isposinf(cens["right_time"]).all():
            raise AssertionError(f"[{label}] Censored right_time must be +inf")


def run_self_test() -> None:
    """Built-in unit tests for cog_harmonization module."""
    assert len(MONSELL_TABLE3) == 31, f"Expected 31 entries, got {len(MONSELL_TABLE3)}"
    assert MONSELL_TABLE3[0] == 6 and MONSELL_TABLE3[15] == 21 and MONSELL_TABLE3[30] == 30

    # Test sentinel cleaning & valid range preservation (88, 95..99 valid for TRAILA/TRAILB!)
    s_anim = pd.Series([12, 88, 95, 96, 97, 98, 99, -4, 20])
    c_anim = clean_clinical_series(s_anim, "ANIMALS")
    assert c_anim.notna().sum() == 2 and c_anim.iloc[0] == 12.0 and c_anim.iloc[-1] == 20.0

    s_trb = pd.Series([88, 95, 96, 97, 98, 99, 120, 888, 995, 996, 997, 998, -4])
    c_trb = clean_clinical_series(s_trb, "TRAILB")
    assert list(c_trb.dropna()) == [88.0, 95.0, 96.0, 97.0, 98.0, 99.0, 120.0]

    # Test controlled restoration
    df_syn = pd.DataFrame({
        "NACCID": ["P1", "P2"],
        "VISITDATE": ["2020-01-01", "2020-01-01"],
        "TRAILA": [np.nan, 45.0],
        "TRAILB": [np.nan, 120.0],
        "ANIMALS": [np.nan, 18.0],
        "CDRSUM": [1.5, 2.0],
    })
    lkp_syn = {
        "TRAILA": {("P1", "2020-01-01"): 96.0, ("P2", "2020-01-01"): 45.0},
        "TRAILB": {("P1", "2020-01-01"): 88.0, ("P2", "2020-01-01"): 120.0},
        "ANIMALS": {("P1", "2020-01-01"): np.nan, ("P2", "2020-01-01"): 18.0},
        "CDRSUM": {("P1", "2020-01-01"): 1.5, ("P2", "2020-01-01"): 2.0},
    }
    restored_df, st = restore_clinical_from_raw(df_syn, lkp_syn, label="unit_test")
    assert restored_df.loc[0, "TRAILA"] == 96.0 and st["TRAILA"]["restored_from_raw"] == 1
    assert restored_df.loc[0, "TRAILB"] == 88.0 and st["TRAILB"]["restored_from_raw"] == 1

    print("[PASS] cog_harmonization.py unit tests passed.")


if __name__ == "__main__":
    run_self_test()
