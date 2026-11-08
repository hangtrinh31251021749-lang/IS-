"""Stage 05.4 — Synthetic MRI metadata & administrative boundaries.

No MRI binary is uploaded or read; work requests are inert placeholders until Stage 06.
"""
from uuid import uuid4
import hashlib
import json
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Query, Header
from sqlalchemy import select, func, delete, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import get_db
from .models import (
    User, LoginSession, Patient, AuditEvent, AssessmentVersion, ClinicalConfirmation,
    FollowupAppointment, MRIExam, MRIWorkRequest, MRIMetadataReview,
)
from .schemas import (
    MRIExamCreate, MRIExamUpdate, MRIExamOut, MRIWorkCreate, MRIWorkOut,
    MRIMetadataReviewCreate, MRIMetadataReviewOut, UserActiveUpdate,
    UserOut, AdminOverviewOut, AnalystCohortSummaryOut,
)


def make_id(prefix: str) -> str:
    return prefix + "-" + uuid4().hex[:20]


def attach_mri_admin_routes(app, allow, audit, patient_or_404):
    router = APIRouter(prefix="/api/v1", tags=["Stage 05.4 — MRI Metadata & Admin"])
    staff = allow("clinical_staff")
    neuro = allow("neurologist")
    clinical_read = allow("clinical_staff", "neurologist")
    admin = allow("administrator")
    analyst = allow("data_analyst")

    def exam_or_404(db: Session, exam_id: str, actor: User) -> MRIExam:
        exam = db.get(MRIExam, exam_id)
        if exam is None or exam.status == "Archived":
            raise HTTPException(status_code=404, detail="MRI metadata record not found")
        patient_or_404(db, exam.patient_id, actor)
        return exam

    @router.post("/patients/{patient_id}/mri-scans", response_model=MRIExamOut, status_code=201)
    def register_mri(patient_id: str, payload: MRIExamCreate,
                     db: Session = Depends(get_db), actor: User = Depends(clinical_read),
                     idempotency_key: Annotated[str | None, Header(min_length=1, max_length=128,
                         pattern=r"^[A-Za-z0-9_.:-]+$")] = None):
        # Opt-in durable retries, using the existing transactional audit store.
        # BEGIN IMMEDIATE serializes check/insert across SQLite connections.
        # Unkeyed callers retain the original creation contract; no schema change.
        if idempotency_key is not None:
            db.execute(text("BEGIN IMMEDIATE"))
        patient_or_404(db, patient_id, actor)  # Never bypass current authorization on replay.
        key_hash = hashlib.sha256(idempotency_key.encode()).hexdigest() if idempotency_key is not None else None
        payload_hash = hashlib.sha256(json.dumps({'patient_id': patient_id, **payload.model_dump(mode='json')},
            sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if key_hash is not None:
            for event in db.scalars(select(AuditEvent).where(
                    AuditEvent.actor_user_id == actor.id, AuditEvent.action == 'MRI Metadata Registered')):
                try:
                    saved = json.loads(event.details)
                except (ValueError, TypeError):
                    continue  # Historical audit details remain untouched.
                if not isinstance(saved, dict) or saved.get('contract') != 'mri-create-v1' or saved.get('key_sha256') != key_hash:
                    continue
                if saved.get('payload_sha256') != payload_hash:
                    raise HTTPException(409, 'Submission key already used with different MRI metadata')
                exam = db.get(MRIExam, saved.get('mri_exam_id'))
                if exam is None or exam.patient_id != patient_id or exam.status != 'Registered':
                    raise HTTPException(409, 'Recorded MRI submission is unavailable; reconcile before creating another')
                db.commit()
                return exam
        exam = MRIExam(id=make_id("MRI"), patient_id=patient_id,
                       registered_by_id=actor.id, **payload.model_dump())
        db.add(exam)
        details = json.dumps({'contract': 'mri-create-v1', 'key_sha256': key_hash,
            'payload_sha256': payload_hash, 'mri_exam_id': exam.id}, sort_keys=True) if key_hash is not None else f"MRI {exam.id}"
        audit(db, actor, "MRI Metadata Registered", f"Patient {patient_id}", details)
        db.commit()
        db.refresh(exam)
        return exam

    @router.get("/patients/{patient_id}/mri-scans", response_model=list[MRIExamOut])
    def list_mri(patient_id: str, db: Session = Depends(get_db),
                 actor: User = Depends(clinical_read),
                 limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        patient_or_404(db, patient_id, actor)
        return db.scalars(select(MRIExam).where(MRIExam.patient_id == patient_id,
                                                MRIExam.status == "Registered")
                          .order_by(MRIExam.created_at.desc(), MRIExam.id).offset(offset).limit(limit)).all()

    @router.get("/mri-scans/{exam_id}", response_model=MRIExamOut)
    def get_mri(exam_id: str, db: Session = Depends(get_db), actor: User = Depends(clinical_read)):
        return exam_or_404(db, exam_id, actor)

    @router.patch("/mri-scans/{exam_id}", response_model=MRIExamOut)
    def update_mri_notes(exam_id: str, payload: MRIExamUpdate, db: Session = Depends(get_db),
                         actor: User = Depends(staff)):
        exam = exam_or_404(db, exam_id, actor)
        exam.notes = payload.notes
        audit(db, actor, "MRI Metadata Notes Updated", f"MRI {exam_id}")
        db.commit()
        db.refresh(exam)
        return exam

    @router.delete("/mri-scans/{exam_id}", status_code=204)
    def archive_mri(exam_id: str, db: Session = Depends(get_db), actor: User = Depends(staff)):
        exam = exam_or_404(db, exam_id, actor)
        exam.status = "Archived"
        audit(db, actor, "MRI Metadata Archived", f"MRI {exam_id}")
        db.commit()
        return None

    @router.post("/mri-scans/{exam_id}/work-requests", response_model=MRIWorkOut, status_code=201)
    def create_work_request(exam_id: str, payload: MRIWorkCreate,
                            db: Session = Depends(get_db), actor: User = Depends(staff)):
        exam_or_404(db, exam_id, actor)
        # This API records intent only. No background task, subprocess, or MRI processing.
        item = MRIWorkRequest(id=make_id("MW"), mri_exam_id=exam_id,
                              kind=payload.kind, status="Pending Integration", requested_by_id=actor.id)
        db.add(item)
        try:
            db.flush()
            audit(db, actor, "MRI Work Request Recorded", f"MRI {exam_id}",
                  "Pending Integration — no worker executed")
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(status_code=409, detail="Work request of this kind already recorded")
        db.refresh(item)
        return item

    @router.get("/mri-scans/{exam_id}/work-requests", response_model=list[MRIWorkOut])
    def list_work_requests(exam_id: str, db: Session = Depends(get_db),
                           actor: User = Depends(clinical_read)):
        exam_or_404(db, exam_id, actor)
        return db.scalars(select(MRIWorkRequest).where(MRIWorkRequest.mri_exam_id == exam_id)
                          .order_by(MRIWorkRequest.created_at, MRIWorkRequest.id)).all()

    @router.get("/mri-scans/{exam_id}/work-requests/{request_id}", response_model=MRIWorkOut)
    def get_work_request(exam_id: str, request_id: str, db: Session = Depends(get_db),
                         actor: User = Depends(clinical_read)):
        exam_or_404(db, exam_id, actor)
        item = db.get(MRIWorkRequest, request_id)
        if item is None or item.mri_exam_id != exam_id:
            raise HTTPException(status_code=404, detail="Work request not found for this MRI exam")
        return item

    @router.post("/mri-scans/{exam_id}/metadata-reviews", response_model=MRIMetadataReviewOut, status_code=201,
                 responses={428: {"description": "Missing expected_review_id precondition"},
                            409: {"description": "Stale review history; refresh required"}})
    def review_metadata(exam_id: str, payload: MRIMetadataReviewCreate,
                        db: Session = Depends(get_db), actor: User = Depends(neuro)):
        # SQLite-only application: serialize the read/check/append across sessions
        # and processes, without changing existing tables or review history.
        db.execute(text("BEGIN IMMEDIATE"))
        exam_or_404(db, exam_id, actor)
        if 'expected_review_id' not in payload.model_fields_set:
            raise HTTPException(428, 'expected_review_id is required; refresh review history before submitting')
        notes = payload.notes.strip()
        if len(notes) < 5:
            raise HTTPException(status_code=422, detail="Metadata review notes too short")
        latest = db.scalar(select(MRIMetadataReview).where(
            MRIMetadataReview.mri_exam_id == exam_id).order_by(MRIMetadataReview.id.desc()).limit(1))
        if (latest is not None and latest.reviewed_by_id == actor.id
                and latest.decision == payload.decision and latest.notes == notes):
            db.commit()  # Replay of latest identical review; no new row/audit event.
            return latest
        if ('expected_review_id' in payload.model_fields_set
                and payload.expected_review_id != (latest.id if latest else None)):
            raise HTTPException(status_code=409, detail="Review history changed; refresh before submitting")
        record = MRIMetadataReview(mri_exam_id=exam_id, decision=payload.decision,
                                   notes=notes, reviewed_by_id=actor.id)
        db.add(record)
        db.flush()
        audit(db, actor, "MRI Metadata Reviewed", f"MRI {exam_id}",
              f"Review {record.id}; {payload.decision}; metadata only — not an image-quality certification")
        db.commit()
        db.refresh(record)
        return record

    @router.get("/mri-scans/{exam_id}/metadata-reviews", response_model=list[MRIMetadataReviewOut])
    def list_metadata_reviews(exam_id: str, db: Session = Depends(get_db),
                              actor: User = Depends(clinical_read)):
        exam_or_404(db, exam_id, actor)
        return db.scalars(select(MRIMetadataReview).where(MRIMetadataReview.mri_exam_id == exam_id)
                          .order_by(MRIMetadataReview.id.desc())).all()

    def count(db: Session, entity, *where):
        query = select(func.count()).select_from(entity)
        if where:
            query = query.where(*where)
        return db.scalar(query)

    @router.get("/admin/overview", response_model=AdminOverviewOut)
    def admin_overview(db: Session = Depends(get_db), actor: User = Depends(admin)):
        # Aggregate counts only; admin cannot read identifiable clinical record APIs.
        return AdminOverviewOut(
            active_users=count(db, User, User.active.is_(True)),
            active_patients=count(db, Patient, Patient.archived.is_(False)),
            saved_assessment_versions=count(db, AssessmentVersion),
            mri_metadata_records=count(db, MRIExam, MRIExam.status == "Registered"),
            mri_work_requests_not_executed=count(db, MRIWorkRequest),
            clinical_confirmations=count(db, ClinicalConfirmation),
            appointments=count(db, FollowupAppointment),
            audit_events=count(db, AuditEvent),
        )

    @router.patch("/admin/users/{user_id}/status", response_model=UserOut)
    def set_user_active(user_id: int, payload: UserActiveUpdate,
                        db: Session = Depends(get_db), actor: User = Depends(admin)):
        target = db.get(User, user_id)
        if target is None:
            raise HTTPException(status_code=404, detail="User not found")
        if target.id == actor.id and not payload.active:
            raise HTTPException(status_code=409, detail="Cannot disable your own administrator account")
        if not payload.active and target.role == "administrator":
            remaining = count(db, User, User.role == "administrator", User.active.is_(True))
            if remaining <= 1:
                raise HTTPException(status_code=409, detail="Cannot disable the last active administrator")
        target.active = payload.active
        if not payload.active:
            db.execute(delete(LoginSession).where(LoginSession.user_id == target.id))
        audit(db, actor, "User Activation Changed", f"User {target.id}",
              f"active={payload.active}; sessions revoked on deactivation")
        db.commit()
        db.refresh(target)
        return target

    @router.get("/analytics/cohort-summary", response_model=AnalystCohortSummaryOut)
    def analyst_cohort_summary(db: Session = Depends(get_db), actor: User = Depends(analyst)):
        # Minimal k-anonymity-style suppression: not a full privacy guarantee.
        size = count(db, Patient, Patient.archived.is_(False))
        if size < 5:
            return AnalystCohortSummaryOut(suppressed=True, minimum_cohort_size=5,
                                            active_patients=None, mri_metadata_records=None)
        return AnalystCohortSummaryOut(suppressed=False, minimum_cohort_size=5,
                                        active_patients=size,
                                        mri_metadata_records=count(db, MRIExam, MRIExam.status == "Registered"))

    app.include_router(router)
