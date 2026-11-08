# Data v2 Manifest

- **Version**: `data_v2`
- **Created**: 2026-10-24T14:06:28
- **Crosswalk**: Monsell et al. 2016, Table 3 (PMC4834278), NACCMOCA (education-adjusted by NACC)
- **Clinical Restoration**: Controlled restoration of TRAILA/TRAILB valid times {88, 95..99}s from raw NACC across M0, M1, M2
- **DEV Scaler**: `mu=27.33586740`, `sigma=2.48875430` (`ddof=0`, `n=8024`)
- **Canonical Data Files**: **156** (`150` fold files + `6` canonical holdouts)
- **Legacy Mirror Files**: **2** (`dynamic_val_cogzscore.csv` & `dynamic_test_cogzscore.csv` at dynamic root, verified byte-identical to `holdouts/`)
- **Support & Audit Files**: **15**
- **Total Tracked Files**: **173**
- **Audit Certificate**: `status=PASS` (`2705 PASS / 0 FAIL`, SHA-256 `1f7d33b1a54f74ee...`, cryptographically bound to all 158 data files)

## Canonical Execution Order
1. `python patch_01_baseline_folds.py`
2. `python patch_02_static_landmark_folds.py`
3. `python patch_03_dynamic_folds.py`
4. `python patch_04_holdouts.py`
5. `python patch_05_last_valid_prev.py`
6. `python verify_v2.py` (or `python patch_verify.py` — must PASS and generate `patch_audit/verify_v2_certificate.json`)
7. `python build_manifest.py` (verifies certificate snapshot hashes and freezes manifest) and `python build_manifest.py --check`

> **Note**: `build_step5_6_holdouts.py` and scripts in `code preprocessing/` are locked legacy scripts and must NOT be run.
