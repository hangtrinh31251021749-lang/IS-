#!/usr/bin/env python3
"""
build_manifest.py - Freeze and verify Data v2 manifest with strict cryptographic certificate binding.
=====================================================================================================
Usage:
  python build_manifest.py           -> Verifies audit certificate (`patch_audit/verify_v2_certificate.json`
                                        must exist with status=="PASS", total_fail==0, and all 9 gates passed),
                                        verifies that the SHA-256 of EVERY SINGLE ONE of the 150 canonical fold CSVs,
                                        6 canonical holdout CSVs, 2 legacy mirror CSVs, scalers, and scripts matches
                                        the exact snapshot audited in `verify_v2_certificate.json`, and writes
                                        `data_v2_manifest.json` and `data_v2_manifest.md`.
  python build_manifest.py --check   -> Re-hashes all canonical data files, mirror files, and support artifacts,
                                        and re-verifies cryptographic binding against `verify_v2_certificate.json`;
                                        exits with code 1 if ANY file is modified, missing, or if unexpected extra
                                        files exist.

Explicit file accounting:
  - Canonical fold files:     150 (50 M0 baseline + 50 M1 static landmark + 50 M2 dynamic)
  - Canonical holdout files:    6 (2 M0 + 2 M1 + 2 M2 in `nested_folds_dynamic/holdouts/`)
  - Total canonical data:     156 files
  - Legacy root mirror files:   2 (`nested_folds_dynamic-.../dynamic_val_cogzscore.csv` and `dynamic_test_cogzscore.csv`,
                                   kept byte-identical to `holdouts/` for backward compatibility with sensitivity scripts)
  - Support & audit files:     15 (code, crosswalk, scalers, impact audit, certificate)
"""

import os
import sys
import json
import hashlib
import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(os.environ.get("DATA_V2_ROOT_DIR", Path(__file__).resolve().parent)).resolve()
OUT_JSON = BASE / "data_v2_manifest.json"
OUT_MD = BASE / "data_v2_manifest.md"
CERT_PATH = BASE / "patch_audit" / "verify_v2_certificate.json"

BL_ROOT = BASE / "nested_folds_baseline_cogzscore-20261001T142719Z-1-001"
ST_ROOT = BASE / "nested_folds_static_landmark-20261002T153104Z-1-001"
DY_ROOT = BASE / "nested_folds_dynamic-20261004T135328Z-1-001"
DATA_ROOTS = [BL_ROOT, ST_ROOT, DY_ROOT]

LEGACY_MIRROR_PAIRS = {
    "nested_folds_dynamic-20261004T135328Z-1-001/dynamic_val_cogzscore.csv":
        "nested_folds_dynamic-20261004T135328Z-1-001/nested_folds_dynamic/holdouts/dynamic_val_cogzscore.csv",
    "nested_folds_dynamic-20261004T135328Z-1-001/dynamic_test_cogzscore.csv":
        "nested_folds_dynamic-20261004T135328Z-1-001/nested_folds_dynamic/holdouts/dynamic_test_cogzscore.csv",
}

SUPPORT_FILES = [
    "cog_harmonization.py",
    "moca_mmse_crosswalk.csv",
    "patch_audit/final_dev_scaler.json",
    "patch_audit/patch_01_scalers.csv",
    "patch_audit/clinical_restoration_impact_audit.csv",
    "patch_audit/clinical_restoration_by_year_uds.csv",
    "patch_audit/clinical_restoration_impact_report.md",
    "patch_audit/verify_v2_certificate.json",
    "patch_01_baseline_folds.py",
    "patch_02_static_landmark_folds.py",
    "patch_03_dynamic_folds.py",
    "patch_04_holdouts.py",
    "patch_05_last_valid_prev.py",
    "patch_verify.py",
    "verify_v2.py",
]

REQUIRED_GATES = [
    "gate0_synthetic_regression",
    "gate1_baseline_provenance",
    "gate2_crosswalk_31_31",
    "gate3_fold_specific_scaling",
    "gate4_static_landmark_m1_eq_m0",
    "gate5_dynamic_landmark_trajectories",
    "gate6_target_and_key_integrity",
    "gate7_split_integrity",
    "gate8_holdout_and_mirror_consistency",
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel_posix(p: Path) -> str:
    return str(p.relative_to(BASE)).replace("\\", "/")


def collect_categorized():
    canonical_folds = {}
    canonical_holdouts = {}
    legacy_mirrors = {}

    for root in DATA_ROOTS:
        for p in sorted(root.rglob("*.csv")):
            rel = rel_posix(p)
            name = p.name
            if rel in LEGACY_MIRROR_PAIRS:
                legacy_mirrors[rel] = sha(p)
            elif name.startswith(("outer_", "inner_fold_")):
                canonical_folds[rel] = sha(p)
            elif name.endswith("_cogzscore.csv"):
                canonical_holdouts[rel] = sha(p)

    support = {}
    for s in SUPPORT_FILES:
        sp = BASE / s
        if not sp.exists():
            raise FileNotFoundError(f"Required support/audit file missing: {sp}")
        support[s] = sha(sp)

    all_files = {}
    all_files.update(canonical_folds)
    all_files.update(canonical_holdouts)
    all_files.update(legacy_mirrors)
    all_files.update(support)
    return canonical_folds, canonical_holdouts, legacy_mirrors, support, all_files


def verify_certificate_and_invariants(canonical_folds, canonical_holdouts, legacy_mirrors, support):
    errors = []

    if len(canonical_folds) != 150:
        errors.append(f"Expected 150 canonical fold files, found {len(canonical_folds)}")
    if len(canonical_holdouts) != 6:
        errors.append(f"Expected 6 canonical holdout files, found {len(canonical_holdouts)}")
    if len(legacy_mirrors) != 2:
        errors.append(f"Expected 2 legacy mirror holdout files, found {len(legacy_mirrors)}")

    # Check mirror byte-identity
    for mirror_rel, canon_rel in LEGACY_MIRROR_PAIRS.items():
        if legacy_mirrors.get(mirror_rel) != canonical_holdouts.get(canon_rel):
            errors.append(f"Legacy mirror {mirror_rel} SHA-256 != canonical holdout {canon_rel}")

    # Check patch_verify.py and verify_v2.py are byte-identical
    if support.get("patch_verify.py") != support.get("verify_v2.py"):
        errors.append("patch_verify.py and verify_v2.py are not byte-identical")

    # Check audit certificate and cryptographic snapshot binding
    if not CERT_PATH.exists():
        errors.append(f"Audit certificate missing: {CERT_PATH}. Run `python verify_v2.py` first.")
        return errors

    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    if cert.get("status") != "PASS" or cert.get("total_fail", -1) != 0:
        errors.append(f"Audit certificate status is not PASS (status={cert.get('status')}, fail={cert.get('total_fail')})")

    gates = cert.get("gates", {})
    for g in REQUIRED_GATES:
        if g not in gates or gates[g].get("fail", -1) != 0 or gates[g].get("pass", 0) <= 0:
            errors.append(f"Required audit gate '{g}' did not pass in certificate: {gates.get(g)}")

    # Strictly verify SHA-256 of all 150 canonical fold CSVs against certificate snapshot
    cert_folds = cert.get("canonical_fold_hashes", {})
    if cert_folds != canonical_folds:
        diff_keys = [
            k for k in set(cert_folds) | set(canonical_folds)
            if cert_folds.get(k) != canonical_folds.get(k)
        ]
        errors.append(
            f"Certificate fold CSV hash mismatch ({len(diff_keys)} files changed since audit): "
            f"sample={sorted(diff_keys)[:5]}. Re-run `python verify_v2.py` before freezing!"
        )

    # Strictly verify SHA-256 of all 6 canonical holdout CSVs against certificate snapshot
    cert_holdouts = cert.get("canonical_holdout_hashes", {})
    if cert_holdouts != canonical_holdouts:
        diff_keys = [
            k for k in set(cert_holdouts) | set(canonical_holdouts)
            if cert_holdouts.get(k) != canonical_holdouts.get(k)
        ]
        errors.append(
            f"Certificate holdout CSV hash mismatch ({len(diff_keys)} files changed since audit): "
            f"{sorted(diff_keys)}. Re-run `python verify_v2.py` before freezing!"
        )

    # Strictly verify SHA-256 of the 2 legacy mirror CSVs against certificate snapshot
    cert_mirrors = cert.get("legacy_mirror_hashes", {})
    if cert_mirrors != legacy_mirrors:
        diff_keys = [
            k for k in set(cert_mirrors) | set(legacy_mirrors)
            if cert_mirrors.get(k) != legacy_mirrors.get(k)
        ]
        errors.append(
            f"Certificate mirror CSV hash mismatch ({len(diff_keys)} files changed since audit): "
            f"{sorted(diff_keys)}. Re-run `python verify_v2.py` before freezing!"
        )

    # Strictly verify SHA-256 of code, crosswalk, scalers, and audit files recorded in certificate
    cert_code = cert.get("code_hashes", {})
    for k, expected_sha in cert_code.items():
        if support.get(k) != expected_sha:
            errors.append(
                f"Certificate code/support file hash mismatch for '{k}': "
                f"cert={expected_sha} vs current={support.get(k)}"
            )

    return errors


def main() -> None:
    try:
        canonical_folds, canonical_holdouts, legacy_mirrors, support, now_all = collect_categorized()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    if "--check" in sys.argv:
        if not OUT_JSON.exists():
            print(f"ERROR: Manifest file missing: {OUT_JSON}")
            sys.exit(1)
        man = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        recorded_files = man.get("files", {})
        bad = [k for k, v in recorded_files.items() if now_all.get(k) != v]
        extra = [k for k in now_all if k not in recorded_files]
        inv_errors = verify_certificate_and_invariants(canonical_folds, canonical_holdouts, legacy_mirrors, support)

        print(
            f"manifest entries: {len(recorded_files)} "
            f"(canonical_data={man.get('n_canonical_data_files')}, mirrors={man.get('n_legacy_mirror_files')}); "
            f"mismatched/missing: {len(bad)}; extra unlisted: {len(extra)}; invariant errors: {len(inv_errors)}"
        )
        for k in bad[:20]:
            print("  MISMATCH/MISSING:", k)
        for k in extra[:20]:
            print("  EXTRA UNLISTED:", k)
        for err in inv_errors:
            print("  INVARIANT ERROR:", err)
        sys.exit(1 if (bad or extra or inv_errors) else 0)

    # Freeze mode: strictly require passing certificate and 100% hash match with audited snapshot
    inv_errors = verify_certificate_and_invariants(canonical_folds, canonical_holdouts, legacy_mirrors, support)
    if inv_errors:
        print("REFUSING TO FREEZE DATA V2 MANIFEST - Audit / invariant / snapshot hash errors detected:")
        for err in inv_errors:
            print("  -", err)
        sys.exit(1)

    scaler = json.loads((BASE / "patch_audit" / "final_dev_scaler.json").read_text(encoding="utf-8"))
    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))

    man = {
        "version": "data_v2",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "crosswalk": "Monsell et al. 2016, Table 3 (PMC4834278), NACCMOCA (education-adjusted by NACC)",
        "clinical_restoration": "Controlled restoration of TRAILA/TRAILB valid times {88, 95..99}s from raw NACC across M0, M1, M2",
        "dev_scaler": scaler,
        "n_canonical_data_files": len(canonical_folds) + len(canonical_holdouts),
        "n_canonical_fold_files": len(canonical_folds),
        "n_canonical_holdout_files": len(canonical_holdouts),
        "n_legacy_mirror_files": len(legacy_mirrors),
        "n_support_files": len(support),
        "legacy_mirror_mapping": LEGACY_MIRROR_PAIRS,
        "verification": {
            "script": "patch_verify.py / verify_v2.py (self-contained independent recomputation from raw NACC)",
            "certificate_path": "patch_audit/verify_v2_certificate.json",
            "certificate_sha256": support["patch_audit/verify_v2_certificate.json"],
            "status": cert["status"],
            "total_pass": cert["total_pass"],
            "total_fail": cert["total_fail"],
            "timestamp": cert["timestamp"],
            "snapshot_hash_bound": True,
        },
        "canonical_fold_files": canonical_folds,
        "canonical_holdout_files": canonical_holdouts,
        "legacy_mirror_files": legacy_mirrors,
        "support_files": support,
        "files": now_all,
    }

    OUT_JSON.write_text(json.dumps(man, indent=2), encoding="utf-8")
    OUT_MD.write_text(
        f"# Data v2 Manifest\n\n"
        f"- **Version**: `data_v2`\n"
        f"- **Created**: {man['created']}\n"
        f"- **Crosswalk**: {man['crosswalk']}\n"
        f"- **Clinical Restoration**: {man['clinical_restoration']}\n"
        f"- **DEV Scaler**: `mu={scaler['mu']:.8f}`, `sigma={scaler['sigma']:.8f}` (`ddof=0`, `n={scaler.get('n_obs', scaler.get('n_observed'))}`)\n"
        f"- **Canonical Data Files**: **{man['n_canonical_data_files']}** (`{man['n_canonical_fold_files']}` fold files + `{man['n_canonical_holdout_files']}` canonical holdouts)\n"
        f"- **Legacy Mirror Files**: **{man['n_legacy_mirror_files']}** (`dynamic_val_cogzscore.csv` & `dynamic_test_cogzscore.csv` at dynamic root, verified byte-identical to `holdouts/`)\n"
        f"- **Support & Audit Files**: **{man['n_support_files']}**\n"
        f"- **Total Tracked Files**: **{len(now_all)}**\n"
        f"- **Audit Certificate**: `status={cert['status']}` (`{cert['total_pass']} PASS / {cert['total_fail']} FAIL`, SHA-256 `{support['patch_audit/verify_v2_certificate.json'][:16]}...`, cryptographically bound to all 158 data files)\n\n"
        f"## Canonical Execution Order\n"
        f"1. `python patch_01_baseline_folds.py`\n"
        f"2. `python patch_02_static_landmark_folds.py`\n"
        f"3. `python patch_03_dynamic_folds.py`\n"
        f"4. `python patch_04_holdouts.py`\n"
        f"5. `python patch_05_last_valid_prev.py`\n"
        f"6. `python verify_v2.py` (or `python patch_verify.py` — must PASS and generate `patch_audit/verify_v2_certificate.json`)\n"
        f"7. `python build_manifest.py` (verifies certificate snapshot hashes and freezes manifest) and `python build_manifest.py --check`\n\n"
        f"> **Note**: `build_step5_6_holdouts.py` and scripts in `code preprocessing/` are locked legacy scripts and must NOT be run.\n",
        encoding="utf-8",
    )
    print(
        f"manifest written: {len(now_all)} total entries "
        f"({man['n_canonical_data_files']} canonical data files + {man['n_legacy_mirror_files']} legacy mirrors + {man['n_support_files']} support files)"
    )


if __name__ == "__main__":
    main()
