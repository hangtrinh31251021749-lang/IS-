"""Stage 06.3.5: authenticated, persistent FreeSurfer *dry-run* queue.

The API never executes FreeSurfer, WSL, background tasks, or shell commands.
The separate operator-invoked worker can perform READ-ONLY environment/file
checks, never recon-all processing. SYNTHETIC DEMO, NOT FOR CLINICAL USE.
"""
from datetime import datetime
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import get_db
from .models import (User, MRIExam, MRIUploadedFile, MRIWorkRequest,
                     FreeSurferDryRunJob)


class DryRunJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    work_request_id: str
    mri_exam_id: str
    upload_id: str
    status: str
    input_readiness: str
    summary: str
    checks: dict
    command_preview: list[str]
    created_by_id: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


def attach_freesurfer_job_routes(app, allow, audit, patient_or_404):
    router = APIRouter(prefix="/api/v1", tags=["Stage 06.3.5 — FreeSurfer Dry-Run Jobs"])
    staff = allow("clinical_staff")
    clinical = allow("clinical_staff", "neurologist")

    def validate_exam(db: Session, exam_id: str, actor: User):
        exam = db.get(MRIExam, exam_id)
        if exam is None or exam.status == "Archived":
            raise HTTPException(404, "MRI metadata record not found")
        patient_or_404(db, exam.patient_id, actor)
        return exam

    @router.post("/mri-scans/{exam_id}/processing-jobs", response_model=DryRunJobOut, status_code=201)
    def queue_dry_run(exam_id: str, db: Annotated[Session, Depends(get_db)],
                      actor: Annotated[User, Depends(clinical)]):
        exam = validate_exam(db, exam_id, actor)
        if exam.sequence != "T1w":
            raise HTTPException(422, "FreeSurfer dry-run requires T1w MRI metadata")
        req = db.scalar(select(MRIWorkRequest).where(
            MRIWorkRequest.mri_exam_id == exam_id, MRIWorkRequest.kind == "FreeSurfer"))
        if req is None:
            raise HTTPException(409, "Record a FreeSurfer work request before queuing a dry-run job")
        uploaded = db.scalar(select(MRIUploadedFile).where(
            MRIUploadedFile.mri_exam_id == exam_id, MRIUploadedFile.status == "Validated"))
        if uploaded is None:
            raise HTTPException(409, "A validated NIfTI upload is required before queueing")
        item = FreeSurferDryRunJob(
            id="FSJ-" + uuid4().hex[:20], work_request_id=req.id,
            mri_exam_id=exam_id, upload_id=uploaded.id,
            status="Queued", input_readiness="Not Checked",
            summary="Queued for a manual, read-only FreeSurfer dry-run; no processing executed.",
            checks={}, command_preview=[], created_by_id=actor.id,
        )
        db.add(item)
        try:
            db.flush()
            audit(db, actor, "FreeSurfer Dry Run Queued", f"MRI {exam_id}",
                  "No FreeSurfer processing launched")
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(409, "Dry-run job already exists for this FreeSurfer work request")
        db.refresh(item)
        return item

    @router.get("/mri-scans/{exam_id}/processing-jobs", response_model=list[DryRunJobOut])
    def list_jobs(exam_id: str, db: Annotated[Session, Depends(get_db)],
                  actor: Annotated[User, Depends(clinical)],
                  limit: int = Query(default=50, ge=1, le=100)):
        validate_exam(db, exam_id, actor)
        return db.scalars(select(FreeSurferDryRunJob).where(
            FreeSurferDryRunJob.mri_exam_id == exam_id)
            .order_by(FreeSurferDryRunJob.created_at.desc()).limit(limit)).all()

    @router.get("/processing-jobs/{job_id}", response_model=DryRunJobOut)
    def get_job(job_id: str, db: Annotated[Session, Depends(get_db)],
                actor: Annotated[User, Depends(clinical)]):
        job = db.get(FreeSurferDryRunJob, job_id)
        if job is None:
            raise HTTPException(404, "Processing job not found")
        validate_exam(db, job.mri_exam_id, actor)
        return job

    app.include_router(router)
