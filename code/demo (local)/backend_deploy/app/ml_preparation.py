"""Read-only research input readiness. No model adapter or inference implementation."""
import hashlib
import json
import os
from datetime import date, datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.orm import Session

from .database import get_db
from .models import Assessment, AssessmentVersion
from .schemas import AssessmentCreate, _MEASURE_RULES


class ReadinessOut(BaseModel):
    model_config = ConfigDict(extra='forbid')
    contract: Literal['provisional-is-readiness-v1'] = 'provisional-is-readiness-v1'
    status: Literal['MODEL_NOT_READY', 'INSUFFICIENT_DATA']
    research_only: Literal[True] = True
    inference_enabled: Literal[False] = False
    preparation_enabled: bool
    patient_id: str
    assessment_version_id: int
    assessment_id: str
    assessment_version: int
    assessment_date: date
    saved_at: datetime
    snapshot_sha256: str
    available_measurements: list[str]
    absent_measurements: list[str]
    null_measurements: dict[str, str]
    alignment: Literal['UNVERIFIED'] = 'UNVERIFIED'
    reasons: list[str]


def selected_input(db, patient_id, version_id, actor, patient_or_404):
    """Explicit saved-version selection; permission rechecked on every invocation.

    No automatic latest version, longitudinal joins, demographics imputation,
    MRI/reference joins, or inference feature engineering.
    """
    patient_or_404(db, patient_id, actor)
    version = db.get(AssessmentVersion, version_id)
    if version is None or version.patient_id != patient_id:
        raise HTTPException(404, 'Saved assessment version not found for patient')
    assessment = db.get(Assessment, version.assessment_id)
    if (assessment is None or assessment.patient_id != patient_id or
            assessment.status != 'Saved' or assessment.root_id != version.root_id or
            assessment.version != version.version):
        raise HTTPException(409, 'Saved assessment provenance is inconsistent')
    try:
        snapshot = AssessmentCreate.model_validate(version.snapshot)
    except ValidationError:
        raise HTTPException(409, 'Saved assessment snapshot is invalid; no inference permitted')
    canonical = json.dumps(version.snapshot, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False, allow_nan=False)
    return version, snapshot, hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def attach_ml_preparation_routes(app, allow, patient_or_404):
    router = APIRouter(prefix='/api/v1', tags=['Research ML preparation (no inference)'])
    clinical_read = allow('clinical_staff', 'neurologist')

    @router.get('/patients/{patient_id}/ml-readiness', response_model=ReadinessOut)
    def readiness(response: Response,
                  patient_id: str = Path(pattern=r'^MCI-[0-9]{5}$'),
                  assessment_version_id: int = Query(ge=1),
                  db: Session = Depends(get_db), actor=Depends(clinical_read)):
        version, snapshot, checksum = selected_input(
            db, patient_id, assessment_version_id, actor, patient_or_404)
        enabled = os.environ.get('MCI_ML_PREPARATION_ENABLED', '').lower() == 'true'
        available = [k for k, v in snapshot.values.items() if v.v is not None]
        absent = sorted(set(_MEASURE_RULES) - set(snapshot.values))
        nulls = {k: v.reason for k, v in snapshot.values.items() if v.v is None}
        reasons = ['Validated model artifacts, preprocessing and output contract are pending',
                   'Assessment date is not a validated model visit or landmark',
                   'No inference implementation is connected']
        if not enabled:
            reasons.insert(0, 'Preparation feature gate is disabled')
        if not available:
            reasons.append('Selected snapshot has no observed cognitive measurements; model requirements remain unknown')
        response.headers['Cache-Control'] = 'no-store'
        return ReadinessOut(
            status='INSUFFICIENT_DATA' if enabled and not available else 'MODEL_NOT_READY',
            preparation_enabled=enabled, patient_id=patient_id,
            assessment_version_id=version.id, assessment_id=version.assessment_id,
            assessment_version=version.version, assessment_date=snapshot.date,
            saved_at=version.saved_at, snapshot_sha256=checksum,
            available_measurements=sorted(available), absent_measurements=absent,
            null_measurements=nulls, reasons=reasons)

    app.include_router(router)
