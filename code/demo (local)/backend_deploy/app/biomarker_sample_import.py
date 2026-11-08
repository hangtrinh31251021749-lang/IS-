"""Operator-only local CLI for importing FreeSurfer's bundled `bert` reference.

Usage from backend directory (Windows PowerShell):
python -m app.biomarker_sample_import --subject-dir "\\\\wsl.localhost\\Ubuntu-22.04\\usr\\local\\freesurfer\\7.4.1\\subjects\\bert"
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .biomarker_parser import StatsParseError
from .biomarker_samples import ReferenceImportError, import_reference_subject
from .database import Base, SessionLocal, engine


def main() -> int:
    parser = argparse.ArgumentParser(description="Import only FreeSurfer bert sample biomarkers (no Patient association)")
    parser.add_argument("--subject-dir", required=True, type=Path,
                        help="Full path to FreeSurfer's built-in subjects/bert folder containing stats/")
    args = parser.parse_args()
    try:
        Base.metadata.create_all(bind=engine)
        with SessionLocal() as session:
            record, inserted = import_reference_subject(session, args.subject_dir)
        print(f"Reference sample {'IMPORTED' if inserted else 'ALREADY EXISTS'}: "
              f"id={record.id}, subject={record.source_subject}, "
              f"fingerprint={record.source_stats_fingerprint}")
        print("SAMPLE ONLY. patient_id=null, mri_exam_id=null, clinical_use=false. "
              "This importer only reads existing stats. Historical segmentation execution: UNKNOWN / NOT VERIFIED.")
    except (StatsParseError, ReferenceImportError, OSError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
