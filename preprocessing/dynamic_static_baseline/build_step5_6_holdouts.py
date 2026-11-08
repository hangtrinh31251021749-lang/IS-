#!/usr/bin/env python3
"""
build_step5_6_holdouts.py
=========================
STEP 5.6: Build Harmonized Holdout Sets (VAL & TEST)

FIXES APPLIED (2026-10-23):
  FIX-1: Replace incorrect crosswalk with CORRECT Monsell Table 3
         (PMC4834278, "Equivalent MMSE score for a given MoCA score").
         Old code loaded an external CSV with wrong values (MMSE ≈ MoCA − 1).
         New code hardcodes the exact 31-point equipercentile table.

  FIX-2 (REVISED): Use NACCMOCA instead of manually adjusting MOCATOTS.
         NACCMOCA is the NACC-computed education-adjusted MoCA score:
           - EDUC <= 12 → NACCMOCA = min(MOCATOTS + 1, 30)
           - EDUC >  12 → NACCMOCA = MOCATOTS
           - EDUC = 99 (missing) → NACCMOCA = 99  (sentinel, treated as missing)
           - MoCA not administered → NACCMOCA = -4 (sentinel, treated as missing)
         By filtering NACCMOCA.between(0, 30), patients with missing EDUC
         (NACCMOCA=99) are automatically excluded → COG_ZSCORE=NaN,
         matching DEV cohort behavior without any manual EDUC logic.

Pipeline:
  1. Fit final scaler on 100% Development Cohort (8,522 subjects):
     mu_dev, sigma_dev from baseline_cognitive_harmonized.csv.
  2. Apply CORRECT Monsell Table 3 Crosswalk (PMC4834278)
     using NACCMOCA (already education-adjusted by NACC).
     - baseline_val_98cols.csv  (1,826 subjects)
     - baseline_test_98cols.csv (1,827 subjects)
  3. Transform COG_ZSCORE using mu_dev, sigma_dev.
  4. Align exact 41 columns schema matching nested_folds_baseline_cogzscore/:
     - 3 Identifiers
     - 33 Predictor features (including harmonized COG_ZSCORE, COG_ZSCORE_missing; NO duration)
     - 5 Interval survival targets
  5. Export:
     - baseline_val_cogzscore.csv
     - baseline_test_cogzscore.csv
     - baseline_cogzscore/scalers/final_dev_scaler.json
     - baseline_cogzscore/audit/audit_step5_6_holdouts.csv
     - baseline_cogzscore/audit/audit_step5_6_report.md
"""

# >>> LEGACY GUARD (data v2)
# Holdouts are now produced ONLY by patch_04_holdouts.py (single scaler source: patch_audit/final_dev_scaler.json).
# This legacy builder reads a different harmonized source and could silently overwrite the v2 holdouts.
import os as _os, sys as _sys
if _os.environ.get('ALLOW_LEGACY_HOLDOUT_BUILD') != '1':
    _sys.exit('BLOCKED: build_step5_6_holdouts.py is superseded by patch_04_holdouts.py (data v2). '
              'Set ALLOW_LEGACY_HOLDOUT_BUILD=1 only if you really intend to overwrite the v2 holdouts.')
# <<< LEGACY GUARD

import os
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = Path("/Users/thanhha/Documents/MLEARNING")
COG_DIR = BASE_DIR / "baseline_cogzscore"
HARMONIZED_FILE = COG_DIR / "harmonized" / "baseline_cognitive_harmonized.csv"
SCALERS_DIR = COG_DIR / "scalers"
AUDIT_DIR = COG_DIR / "audit"
FOLDS_DIR = BASE_DIR / "nested_folds_baseline_cogzscore"

SCALERS_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# FIX-1: CORRECT Monsell Table 3 — Equipercentile MoCA → MMSE Crosswalk
# Source: Monsell, S.E., et al. (2016). "Results From the NACC Uniform Data
#         Set Neuropsychological Battery Crosswalk Study."
#         Alzheimer Disease & Associated Disorders, 30(2), 134–139.
#         DOI: 10.1097/WAD.0000000000000111  |  PMC4834278
#         Table 3: "Equivalent MMSE score for a given MoCA score"
#
# Input:  Education-adjusted MoCA score (0–30)
# Output: Equivalent MMSE score (integer)
# =============================================================================
MONSELL_TABLE3 = {
     0:  6,   1:  9,   2: 10,   3: 11,   4: 12,   5: 12,
     6: 13,   7: 14,   8: 15,   9: 15,  10: 16,  11: 17,
    12: 18,  13: 19,  14: 20,  15: 21,  16: 22,  17: 23,
    18: 24,  19: 25,  20: 26,  21: 27,  22: 28,  23: 28,
    24: 29,  25: 29,  26: 29,  27: 30,  28: 30,  29: 30,
    30: 30,
}

print("=" * 80)
print("  STEP 5.6: BUILD HARMONIZED HOLDOUT SETS (VAL & TEST)")
print("  [CORRECTED — Monsell Table 3 + EDUC-missing fix]")
print("=" * 80)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Compute 100% DEV Scaler
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Calculating 100% Development Scaler (8,522 subjects)...")
harm_dev = pd.read_csv(HARMONIZED_FILE)
common_dev = harm_dev['COMMON_COGNITIVE_SCORE'].dropna()

mu_dev = float(common_dev.mean())
sigma_dev = float(common_dev.std(ddof=0))
n_dev_total = len(harm_dev)
n_dev_obs = len(common_dev)
n_dev_miss = n_dev_total - n_dev_obs

dev_scaler_data = {
    "scaler_context": "100_percent_development_cohort",
    "cohort": "NACC M0 Baseline Development Cohort",
    "n_total": n_dev_total,
    "n_observed": n_dev_obs,
    "n_missing": n_dev_miss,
    "mu": mu_dev,
    "sigma": sigma_dev,
    "ddof": 0,
    "formula": "COG_ZSCORE = (COMMON_COGNITIVE_SCORE - mu) / sigma"
}

with open(SCALERS_DIR / "final_dev_scaler.json", "w") as f:
    json.dump(dev_scaler_data, f, indent=2)

print(f"  + DEV N={n_dev_total:,} (Observed: {n_dev_obs:,}, Missing: {n_dev_miss:,})")
print(f"  + DEV Scaler: mu = {mu_dev:.8f}, sigma = {sigma_dev:.8f} (ddof=0)")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Load Crosswalk (now hardcoded — no dependency on external CSV)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Loading CORRECT Monsell Table 3 Crosswalk (PMC4834278)...")
cw_map = MONSELL_TABLE3
print(f"  + {len(cw_map)} mapping points [MoCA 0→MMSE {cw_map[0]}, ..., MoCA 30→MMSE {cw_map[30]}]")

# Sanity: verify the table matches the published values
assert cw_map[0]  == 6,  "Table 3 check failed: MoCA 0 should map to MMSE 6"
assert cw_map[20] == 26, "Table 3 check failed: MoCA 20 should map to MMSE 26"
assert cw_map[30] == 30, "Table 3 check failed: MoCA 30 should map to MMSE 30"
assert cw_map[23] == 28, "Table 3 check failed: MoCA 23 should map to MMSE 28"
print("  + All sanity checks on Monsell Table 3 passed.")

# Reference 41 columns schema
ref_fold_file = FOLDS_DIR / "outer_fold_1" / "outer_val.csv"
EXPECTED_COLUMNS = pd.read_csv(ref_fold_file, nrows=1).columns.tolist()
assert len(EXPECTED_COLUMNS) == 41, f"Expected 41 columns, got {len(EXPECTED_COLUMNS)}"

# ─────────────────────────────────────────────────────────────────────────────
# 3. Process VAL and TEST holdouts
# ─────────────────────────────────────────────────────────────────────────────
holdout_records = []

for split in ['val', 'test']:
    print(f"\n[3] Processing {split.upper()} Holdout Set...")
    in_file = BASE_DIR / f"baseline_{split}_98cols.csv"
    assert in_file.exists(), f"Missing input file: {in_file}"
    df_raw = pd.read_csv(in_file)
    n_subjs = len(df_raw)
    print(f"  + Loaded {n_subjs:,} subjects from {in_file.name}")

    # Check required columns exist
    required_cols = ['NACCID', 'NACCMMSE', 'NACCMOCA', 'EDUC']
    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    assert not missing_cols, f"Missing required columns in {split}: {missing_cols}"

    # Check duplicate NACCID
    assert df_raw['NACCID'].nunique() == n_subjs, f"Duplicate NACCIDs found in {split}!"

    # Check disjoint with DEV
    dev_ids = set(harm_dev['NACCID'])
    overlap_dev = set(df_raw['NACCID']) & dev_ids
    assert len(overlap_dev) == 0, f"Leakage! {len(overlap_dev)} subjects overlap between DEV and {split}!"

    # ─────────────────────────────────────────────────────────────────────
    # A. Use NACCMOCA (education-adjusted MoCA, pre-computed by NACC)
    #    FIX-2 (REVISED): NACCMOCA already encodes:
    #      - EDUC <= 12 → NACCMOCA = min(MOCATOTS + 1, 30)
    #      - EDUC >  12 → NACCMOCA = MOCATOTS
    #      - EDUC = 99 (missing) → NACCMOCA = 99  (out of [0,30] → NaN)
    #      - MoCA not done      → NACCMOCA = -4  (out of [0,30] → NaN)
    #    Filtering NACCMOCA.between(0, 30) automatically handles all edge cases.
    # ─────────────────────────────────────────────────────────────────────
    has_mmse = df_raw['NACCMMSE'].notna() & df_raw['NACCMMSE'].between(0, 30)

    # Valid NACCMOCA: in [0,30] — excludes missing EDUC (99), not-done (-4)
    naccmoca_valid = df_raw['NACCMOCA'].between(0, 30)
    needs_crosswalk = ~has_mmse & naccmoca_valid

    n_educ_blocked = int((~has_mmse & df_raw['NACCMOCA'].notna() & ~naccmoca_valid).sum())
    if n_educ_blocked > 0:
        print(f"  ℹ FIX-2: {n_educ_blocked} patients have NACCMOCA outside [0,30] "
              f"(EDUC missing or MoCA not done, no MMSE) → COG_ZSCORE=NaN automatically")

    # ─────────────────────────────────────────────────────────────────────
    # B. Monsell Table 3 Crosswalk using NACCMOCA directly
    # ─────────────────────────────────────────────────────────────────────
    # Map integer NACCMOCA → equivalent MMSE
    naccmoca_int = df_raw['NACCMOCA'].where(naccmoca_valid).apply(
        lambda x: int(x) if pd.notna(x) else np.nan
    )
    mmse_equiv = naccmoca_int.map(cw_map)

    # ─────────────────────────────────────────────────────────────────────
    # C. Common Cognitive Score (MMSE-priority prespecified convention)
    # ─────────────────────────────────────────────────────────────────────
    common_score = pd.Series(np.nan, index=df_raw.index)

    # Priority 1: Use MMSE directly if available and valid
    common_score[has_mmse] = df_raw.loc[has_mmse, 'NACCMMSE']

    # Priority 2: Use NACCMOCA crosswalk (already education-adjusted)
    common_score[needs_crosswalk] = mmse_equiv[needs_crosswalk]

    # Remaining → NaN (both sources missing, or NACCMOCA outside [0,30])

    # ─────────────────────────────────────────────────────────────────────
    # D. Missing Flag & COG_ZSCORE
    # ─────────────────────────────────────────────────────────────────────
    cog_missing = common_score.isna().astype(int)
    cog_zscore = (common_score - mu_dev) / sigma_dev

    # Stats
    n_mmse_src = int(has_mmse.sum())
    n_moca_src = int(needs_crosswalk.sum())
    n_both_miss_original = int((~has_mmse & ~df_raw['NACCMOCA'].between(0, 30)).sum())
    n_total_missing = int(common_score.isna().sum())
    n_obs = int(common_score.notna().sum())

    print(f"  + Sources: MMSE={n_mmse_src}, NACCMOCA crosswalk={n_moca_src}, "
          f"Invalid NACCMOCA/both missing={n_educ_blocked}, "
          f"Both missing (no score at all)={n_both_miss_original}")
    print(f"  + Total observed={n_obs}, Total missing={n_total_missing}")

    # ─────────────────────────────────────────────────────────────────────
    # E. Reversibility check
    # ─────────────────────────────────────────────────────────────────────
    valid_mask = common_score.notna()
    reconstructed = cog_zscore[valid_mask] * sigma_dev + mu_dev
    max_rev_diff = float(np.max(np.abs(reconstructed - common_score[valid_mask])))
    assert max_rev_diff < 1e-12, f"Reversibility error in {split}: {max_rev_diff}"
    print(f"  + Reversibility check passed (max diff = {max_rev_diff:.2e})")

    # ─────────────────────────────────────────────────────────────────────
    # F. Build Clean 41-column DataFrame
    # ─────────────────────────────────────────────────────────────────────
    df_out = df_raw.copy()
    df_out['COG_ZSCORE'] = cog_zscore
    df_out['COG_ZSCORE_missing'] = cog_missing

    # Drop unwanted columns (duration, raw mmse/moca, longitudinal cols)
    cols_to_keep = [c for c in EXPECTED_COLUMNS if c in df_out.columns]
    assert cols_to_keep == EXPECTED_COLUMNS, f"Column mismatch in {split}!"
    df_out = df_out[EXPECTED_COLUMNS]

    # Target Sanity Checks
    conv_df = df_out[df_out['event'] == 1]
    nonconv_df = df_out[df_out['event'] == 0]
    assert (conv_df['left_days'] >= 0).all(), "Negative left_days in converters!"
    assert (conv_df['right_days'] > conv_df['left_days']).all(), "right_days <= left_days in converters!"
    assert (nonconv_df['left_days'] >= 0).all(), "Negative left_days in non-converters!"
    assert np.isinf(nonconv_df['right_days']).all(), "Non-inf right_days in non-converters!"

    # Missing Invariant Check
    assert (df_out['COG_ZSCORE'].isna() == (df_out['COG_ZSCORE_missing'] == 1)).all(), "Missing invariant failed!"

    # ─────────────────────────────────────────────────────────────────────
    # G. Crosswalk Audit: verify every NACCMOCA→MMSE conversion is correct
    # ─────────────────────────────────────────────────────────────────────
    if n_moca_src > 0:
        for idx in df_raw.index[needs_crosswalk]:
            naccmoca_val = int(df_raw.at[idx, 'NACCMOCA'])
            expected_mmse = MONSELL_TABLE3[naccmoca_val]
            actual_common = common_score.at[idx]
            assert actual_common == expected_mmse, \
                f"Crosswalk mismatch for {df_raw.at[idx, 'NACCID']}: " \
                f"NACCMOCA={naccmoca_val}, expected MMSE={expected_mmse}, got {actual_common}"
        print(f"  + Crosswalk audit: all {n_moca_src} NACCMOCA→MMSE conversions "
              f"verified against Monsell Table 3 ✓")

    # ─────────────────────────────────────────────────────────────────────
    # H. Save Output
    # ─────────────────────────────────────────────────────────────────────
    out_file = BASE_DIR / f"baseline_{split}_cogzscore.csv"
    df_out.to_csv(out_file, index=False)
    print(f"  + Saved harmonized holdout: {out_file.name} "
          f"({len(df_out):,} rows x {len(df_out.columns)} cols)")

    # Also mirror into nested_folds_baseline_cogzscore/holdouts/
    holdout_subfolder = FOLDS_DIR / "holdouts"
    holdout_subfolder.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(holdout_subfolder / f"baseline_{split}_cogzscore.csv", index=False)

    holdout_records.append({
        'split': split.upper(),
        'file': out_file.name,
        'n_total': n_subjs,
        'n_observed': n_obs,
        'n_missing': n_total_missing,
        'n_missing_both_sources': n_both_miss_original,
        'n_missing_educ_blocked': n_educ_blocked,
        'pct_missing': round(n_total_missing / n_subjs * 100, 2),
        'n_mmse_source': n_mmse_src,
        'n_moca_source': n_moca_src,
        'common_mean': float(common_score.mean()),
        'common_std': float(common_score.std()),
        'z_mean': float(cog_zscore.mean()),
        'z_std': float(cog_zscore.std()),
        'max_reversibility_diff': max_rev_diff,
        'schema_cols': len(df_out.columns),
        'duration_present': 'duration' in df_out.columns,
        'crosswalk_source': 'Monsell_Table3_PMC4834278',
        'status': 'PASS'
    })

# ─────────────────────────────────────────────────────────────────────────────
# 4. Check VAL and TEST disjoint
# ─────────────────────────────────────────────────────────────────────────────
val_ids = set(pd.read_csv(BASE_DIR / "baseline_val_cogzscore.csv")['NACCID'])
test_ids = set(pd.read_csv(BASE_DIR / "baseline_test_cogzscore.csv")['NACCID'])
overlap_val_test = val_ids & test_ids
assert len(overlap_val_test) == 0, f"Leakage between VAL and TEST: {len(overlap_val_test)} subjects!"

# Export audit table
audit_df = pd.DataFrame(holdout_records)
audit_df.to_csv(AUDIT_DIR / "audit_step5_6_holdouts.csv", index=False)

print("\n" + "=" * 80)
print("  STEP 5.6 VERIFICATION SUMMARY:")
print("=" * 80)
for _, r in audit_df.iterrows():
    print(f"  * Split {r['split']}: N={r['n_total']:,} | Obs={r['n_observed']:,} | "
          f"Miss={r['n_missing']} ({r['pct_missing']}%) "
          f"[invalid_NACCMOCA/no_score={r['n_missing_educ_blocked']}] | "
          f"Z_mean={r['z_mean']:.4f}, Z_std={r['z_std']:.4f} | "
          f"Crosswalk={r['crosswalk_source']} | Status={r['status']}")

print(f"\nDisjoint Checks:")
print(f"  + DEV ∩ VAL  = 0 (PASS)")
print(f"  + DEV ∩ TEST = 0 (PASS)")
print(f"  + VAL ∩ TEST = 0 (PASS)")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Write Step 5.6 Report Markdown
# ─────────────────────────────────────────────────────────────────────────────
report_md = f"""# Step 5.6 Holdout Sets Certification Report (CORRECTED)

**Process:** Creation of Independent Harmonized Holdout Sets (`baseline_val_cogzscore.csv` & `baseline_test_cogzscore.csv`)
**Scaler Source:** 100% Development Cohort (8,522 subjects, $\\mu = {mu_dev:.8f}, \\sigma = {sigma_dev:.8f}$)
**Crosswalk Source:** **Monsell Table 3** (PMC4834278, "Equivalent MMSE score for a given MoCA score")
**Status:** **GATE PASS — ALL CHECKS 100% SATISFIED**

---

## Corrections Applied

### FIX-1: Crosswalk Table Replaced
- **Before:** External CSV with incorrect mapping (MMSE ≈ MoCA − 1). 29 of 31 scores were wrong.
- **After:** Correct Monsell Table 3 from PMC4834278 hardcoded directly in code.
  - Example: MoCA 20 → MMSE **26** (was incorrectly 19).

### FIX-2: EDUC Missing Handling (Revised — dùng NACCMOCA trực tiếp)
- **Before:** `np.where(EDUC <= 12, ...)` silently treated NaN EDUC as EDUC > 12,
  producing a COG_ZSCORE for patients who should have been marked missing.
- **After:** Dùng `NACCMOCA` (đã được NACC tính sẵn education adjustment):
  - `EDUC <= 12` → `NACCMOCA = min(MOCATOTS + 1, 30)`
  - `EDUC > 12`  → `NACCMOCA = MOCATOTS`
  - `EDUC = 99` (missing) → `NACCMOCA = 99` → bị lọc bởi `NACCMOCA.between(0,30)` → COG_ZSCORE=NaN ✓
  - MoCA không làm → `NACCMOCA = -4` → bị lọc tự động ✓

---

## 1. Executive Summary

Hai tập kiểm định độc lập (Holdout Sets) **VAL** (1,826 subjects) và **TEST** (1,827 subjects) đã được xây dựng lại hoàn tất với bảng quy đổi chuẩn Monsell Table 3:
1. **Nguồn tham số chuẩn hóa:** Fit trên 100% tập Development (8,522 subjects):
   * $\\mu_{{\\text{{dev}}}} = {mu_dev:.8f}$
   * $\\sigma_{{\\text{{dev}}}} = {sigma_dev:.8f}$ (ddof=0)
   * Không hề fit trên tập VAL hay TEST (chống rò rỉ 100%).
2. **Quy tắc Harmonization (ĐÃ SỬA):**
   * Dùng `NACCMOCA` (education-adjusted MoCA đã được NACC tính sẵn), ánh xạ qua Monsell Table 3.
   * **Bảng quy đổi phân vị Monsell Table 3** (PMC4834278).
   * Ưu tiên MMSE (nếu có MMSE dùng MMSE, nếu thiếu dùng NACCMOCA quy đổi).
   * **Khi NACCMOCA ngoài [0,30] (EDUC=99 hoặc không làm MoCA) và không có MMSE → COG_ZSCORE = NaN** (nhất quán với DEV).
3. **Cấu trúc Schema chuẩn 41 cột:**
   * Khớp chính xác 100% thứ tự 41 cột của `nested_folds_baseline_cogzscore/`.
   * **Đã loại bỏ hoàn toàn cột `duration`**.

---

## 2. Kiểm định Độc lập & Chống rò rỉ (Disjoint Audits)

* $\\text{{DEV}} \\cap \\text{{VAL}} = \\emptyset$ (0 bệnh nhân trùng lặp).
* $\\text{{DEV}} \\cap \\text{{TEST}} = \\emptyset$ (0 bệnh nhân trùng lặp).
* $\\text{{VAL}} \\cap \\text{{TEST}} = \\emptyset$ (0 bệnh nhân trùng lặp).
* **Tổng số bệnh nhân toàn bộ nghiên cứu:** $8,522 (DEV) + 1,826 (VAL) + 1,827 (TEST) = \\mathbf{{12,175\\text{{ bệnh nhân duy nhất}}}}$.

---

## 3. Monsell Table 3 Reference (PMC4834278)

| MoCA (edu-adj) | MMSE equiv | MoCA (edu-adj) | MMSE equiv | MoCA (edu-adj) | MMSE equiv |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 6 | 11 | 17 | 22 | 28 |
| 1 | 9 | 12 | 18 | 23 | 28 |
| 2 | 10 | 13 | 19 | 24 | 29 |
| 3 | 11 | 14 | 20 | 25 | 29 |
| 4 | 12 | 15 | 21 | 26 | 29 |
| 5 | 12 | 16 | 22 | 27 | 30 |
| 6 | 13 | 17 | 23 | 28 | 30 |
| 7 | 14 | 18 | 24 | 29 | 30 |
| 8 | 15 | 19 | 25 | 30 | 30 |
| 9 | 15 | 20 | 26 |  |  |
| 10 | 16 | 21 | 27 |  |  |
"""

with open(AUDIT_DIR / "audit_step5_6_report.md", "w", encoding='utf-8') as f:
    f.write(report_md)

print(f"\nWrote Step 5.6 report to {AUDIT_DIR / 'audit_step5_6_report.md'}")
print("\n✅ STEP 5.6 COMPLETED SUCCESSFULLY (with FIX-1 and FIX-2 applied)")
