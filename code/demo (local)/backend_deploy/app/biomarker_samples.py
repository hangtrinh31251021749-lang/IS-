"""Stage 06.4.3: technical FreeSurfer reference sample in a separate SQLite table.

Read-only HTTP API; import is performed solely through a local operator CLI.
NEVER map bert samples to patient or MRI records. NOT for clinical use.
"""
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .biomarker_parser import extract_biomarkers
from .database import get_db
from .models import FreeSurferReferenceBiomarker, User
from .reference_execution_audit import EXECUTION_NOTE

REQUIRED_SOURCE_FILES = ("aseg.stats", "lh.aparc.stats", "rh.aparc.stats")
EXPECTED_METRICS = frozenset({
    "left_hippocampus_volume_mm3",
    "right_hippocampus_volume_mm3",
    "bilateral_hippocampus_volume_mm3",
    "left_lateral_ventricle_volume_mm3",
    "right_lateral_ventricle_volume_mm3",
    "estimated_intracranial_volume_mm3",
    "left_cortex_mean_thickness_mm",
    "right_cortex_mean_thickness_mm",
    "left_entorhinal_thickness_mm",
    "right_entorhinal_thickness_mm",
})


class ReferenceImportError(ValueError):
    pass


def checked_reference_payload(subject_dir: Path) -> dict:
    """Re-parse ORIGINAL .stats files; never trust a user-supplied JSON summary."""
    subject_dir = Path(subject_dir).expanduser()
    if subject_dir.name != "bert":
        raise ReferenceImportError("Only bundled FreeSurfer subject 'bert' is permitted in 06.4.3")
    doc = extract_biomarkers(subject_dir, sample_only=True)
    if (doc.get("source_type") != "freesurfer_bundled_sample"
            or doc.get("source_subject") != "bert"
            or doc.get("patient_id") is not None
            or doc.get("clinical_use") is not False
            or doc.get("segmentation_run_in_this_project") is not False):
        raise ReferenceImportError("Source must be a non-clinical, unlinked FreeSurfer sample")

    biomarkers = doc["biomarkers"]
    if set(biomarkers) != EXPECTED_METRICS:
        raise ReferenceImportError("Unexpected set of biomarker fields")
    for key, value in biomarkers.items():
        if value is None:
            continue  # optional measures may genuinely be absent
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ReferenceImportError(f"Invalid biomarker {key}")
    left, right, bilateral = [biomarkers[x] for x in (
        "left_hippocampus_volume_mm3", "right_hippocampus_volume_mm3",
        "bilateral_hippocampus_volume_mm3")]
    if left is None or right is None or bilateral is None or not math.isclose(bilateral, left + right, abs_tol=1e-3):
        raise ReferenceImportError("Bilateral hippocampus must equal the sum of left and right")

    provenance = doc["provenance"]
    if set(provenance) != set(REQUIRED_SOURCE_FILES):
        raise ReferenceImportError("Missing FreeSurfer stats provenance")
    for name in REQUIRED_SOURCE_FILES:
        entry = provenance[name]
        if entry["relative_path"] != f"stats/{name}":
            raise ReferenceImportError(f"Unexpected provenance path for {name}")
        if len(entry["sha256"]) != 64 or any(c not in '0123456789abcdef' for c in entry["sha256"]):
            raise ReferenceImportError(f"Invalid sha256 for {name}")
    fingerprint = hashlib.sha256(json.dumps({
        name: provenance[name]["sha256"] for name in REQUIRED_SOURCE_FILES
    }, sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest()

    return {
        "source_type": "freesurfer_bundled_sample",
        "source_subject": "bert",
        "parser_version": doc["schema_version"],
        "source_stats_fingerprint": fingerprint,
        "source_stats_provenance": provenance,
        "biomarkers": biomarkers,
        "warnings": doc["warnings"],
        "clinical_use": False,
    }


def import_reference_subject(db: Session, subject_dir: Path) -> tuple[FreeSurferReferenceBiomarker, bool]:
    """Return (stored_record, inserted). Same source import is idempotent.

    If original .stats changed, reject rather than silently replacing an
    already-reviewed reference. No joins to patients, exams or job outputs.
    """
    data = checked_reference_payload(subject_dir)
    existing = db.scalar(select(FreeSurferReferenceBiomarker).where(
        FreeSurferReferenceBiomarker.source_type == data["source_type"],
        FreeSurferReferenceBiomarker.source_subject == data["source_subject"],
    ))
    if existing is not None:
        if existing.source_stats_fingerprint != data["source_stats_fingerprint"]:
            raise ReferenceImportError("bert .stats changed; do not overwrite saved provenance")
        return existing, False
    record = FreeSurferReferenceBiomarker(**data)
    db.add(record)
    try:
        db.commit()
        db.refresh(record)
    except IntegrityError as exc:
        db.rollback()
        raise ReferenceImportError("Duplicate or conflicting reference sample") from exc
    return record, True


class ReferenceBiomarkerOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    source_type: str
    source_subject: str
    parser_version: str
    source_stats_fingerprint: str
    source_stats_provenance: dict
    biomarkers: dict
    warnings: list
    clinical_use: bool
    imported_at: datetime
    patient_id: None = None
    mri_exam_id: None = None
    segmentation_run_in_this_project: bool = Field(
        default=False, deprecated=True,
        description='Legacy compatibility constant, NOT historical execution evidence. '
                    'Use segmentation_execution_status; UNKNOWN does not establish false.')
    segmentation_execution_status: Literal['UNKNOWN'] = 'UNKNOWN'
    segmentation_execution_note: str = EXECUTION_NOTE


def attach_reference_biomarker_routes(app, allow):
    router = APIRouter(prefix="/api/v1", tags=["Stage 06.4.3 — Reference Biomarkers (Sample Only)"])
    reader = allow("administrator", "data_analyst")

    @router.get("/research-samples/biomarkers", response_model=list[ReferenceBiomarkerOut])
    def list_reference_biomarkers(
        db: Annotated[Session, Depends(get_db)],
        actor: Annotated[User, Depends(reader)],
    ):
        return db.scalars(select(FreeSurferReferenceBiomarker).order_by(FreeSurferReferenceBiomarker.id)).all()

    @router.get("/research-samples/biomarkers/{reference_id}", response_model=ReferenceBiomarkerOut)
    def get_reference_biomarkers(
        reference_id: int,
        db: Annotated[Session, Depends(get_db)],
        actor: Annotated[User, Depends(reader)],
    ):
        item = db.get(FreeSurferReferenceBiomarker, reference_id)
        if item is None:
            raise HTTPException(404, "Reference sample not found")
        return item

    app.include_router(router)
