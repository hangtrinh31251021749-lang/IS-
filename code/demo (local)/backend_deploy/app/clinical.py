"""Stage 05.3 clinical workflow endpoints. SYNTHETIC DEMO DATA ONLY.

Saved assessments are separate, immutable versions; amendments are new drafts.
Booking must atomically update the source recommendation for the same patient.
"""
from datetime import datetime, timezone, date, time
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import get_db
from .models import (User, Assessment, AssessmentVersion, ClinicalConfirmation,
                     FollowupRecommendation, FollowupAppointment)
from .schemas import (AssessmentCreate, AssessmentPatch, AssessmentOut, AssessmentVersionOut,
                      ClinicalConfirmationCreate, ClinicalConfirmationOut,
                      RecommendationCreate, RecommendationOut, AppointmentCreate,
                      AppointmentOut, AppointmentUpdate)


def utcnow():
    return datetime.now(timezone.utc)


def resource_id(prefix: str):
    return prefix + "-" + uuid4().hex[:20]


def attach_clinical_routes(app, allow, audit, patient_or_404):
    router = APIRouter(prefix="/api/v1", tags=["Stage 05.3: Clinical Workflow"])
    staff = allow("clinical_staff")
    neurologist = allow("neurologist")
    clinical_read = allow("clinical_staff", "neurologist")

    def get_assessment(db: Session, assessment_id: str, actor: User) -> Assessment:
        rec = db.get(Assessment, assessment_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Assessment not found")
        patient_or_404(db, rec.patient_id, actor)
        return rec

    def assessment_fields(rec: Assessment):
        return {
            "date": rec.date.isoformat(), "type": rec.type,
            "values": rec.values, "hypertension": rec.hypertension,
            "diabetes": rec.diabetes, "stroke": rec.stroke,
            "classification": rec.classification, "notes": rec.notes,
        }

    @router.post("/patients/{patient_id}/assessments", response_model=AssessmentOut, status_code=201)
    def create_assessment(patient_id: str, payload: AssessmentCreate, db: Session = Depends(get_db), actor: User = Depends(staff)):
        patient_or_404(db, patient_id, actor)
        rec_id = resource_id("A")
        data = payload.model_dump(mode="json")
        data["date"] = payload.date  # SQLite Date needs a date object, not an ISO string.
        rec = Assessment(id=rec_id, root_id=rec_id, patient_id=patient_id, parent_id=None,
                         version=1, status="Draft", created_by_id=actor.id, **data)
        db.add(rec)
        audit(db, actor, "Assessment Draft Created", f"Assessment {rec_id}", f"Patient {patient_id}")
        db.commit()
        db.refresh(rec)
        return rec

    @router.get("/patients/{patient_id}/assessments", response_model=list[AssessmentOut])
    def list_assessments(patient_id: str, db: Session = Depends(get_db), actor: User = Depends(clinical_read)):
        patient_or_404(db, patient_id, actor)
        return db.scalars(select(Assessment).where(Assessment.patient_id == patient_id).order_by(Assessment.created_at.desc(), Assessment.id)).all()

    @router.get("/assessments/{assessment_id}", response_model=AssessmentOut)
    def read_assessment(assessment_id: str, db: Session = Depends(get_db), actor: User = Depends(clinical_read)):
        return get_assessment(db, assessment_id, actor)

    @router.patch("/assessments/{assessment_id}", response_model=AssessmentOut)
    def update_assessment(assessment_id: str, payload: AssessmentPatch, db: Session = Depends(get_db), actor: User = Depends(staff)):
        rec = get_assessment(db, assessment_id, actor)
        if rec.status != "Draft":
            raise HTTPException(status_code=409, detail="Saved assessment is read-only; use /amend")
        patch = payload.model_dump(exclude_unset=True, mode="json")
        if "date" in patch and patch["date"] is not None:
            patch["date"] = payload.date
        if any(value is None for value in patch.values()):
            raise HTTPException(status_code=422, detail="Draft fields cannot be null")
        for key, value in patch.items():
            setattr(rec, key, value)
        rec.updated_at = utcnow()
        audit(db, actor, "Assessment Draft Updated", f"Assessment {rec.id}")
        db.commit()
        db.refresh(rec)
        return rec

    @router.post("/assessments/{assessment_id}/save", response_model=AssessmentOut)
    def save_assessment(assessment_id: str, db: Session = Depends(get_db), actor: User = Depends(staff)):
        rec = get_assessment(db, assessment_id, actor)
        if rec.status != "Draft":
            raise HTTPException(status_code=409, detail="Assessment already Saved")
        has_measurement = any(item.get("v") is not None for item in rec.values.values())
        has_history = any(getattr(rec, name) in ("Yes", "No") for name in ("hypertension", "diabetes", "stroke"))
        if not has_measurement and not has_history:
            raise HTTPException(status_code=422, detail="Provide a source measurement or medical history item before saving")
        snapshot = assessment_fields(rec)
        snap = AssessmentVersion(assessment_id=rec.id, root_id=rec.root_id, patient_id=rec.patient_id,
                                 version=rec.version, snapshot=snapshot, saved_by_id=actor.id)
        rec.status = "Saved"
        rec.updated_at = utcnow()
        db.add(snap)
        audit(db, actor, "Assessment Saved", f"Assessment {rec.id}", f"Patient {rec.patient_id} v{rec.version}")
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(status_code=409, detail="Saved assessment version already exists")
        db.refresh(rec)
        return rec

    @router.post("/assessments/{assessment_id}/amend", response_model=AssessmentOut, status_code=201)
    def amend_assessment(assessment_id: str, db: Session = Depends(get_db), actor: User = Depends(staff)):
        old = get_assessment(db, assessment_id, actor)
        if old.status != "Saved":
            raise HTTPException(status_code=409, detail="Only Saved assessments can be amended")
        child = db.scalar(select(Assessment).where(Assessment.parent_id == old.id))
        if child is not None:
            raise HTTPException(status_code=409, detail="This version already has an amendment; continue the existing chain")
        rec = Assessment(id=resource_id("A"), root_id=old.root_id, parent_id=old.id,
                         patient_id=old.patient_id, version=old.version + 1,
                         status="Draft", created_by_id=actor.id,
                         date=old.date, type=old.type, values=old.values,
                         hypertension=old.hypertension, diabetes=old.diabetes, stroke=old.stroke,
                         classification=old.classification, notes=old.notes)
        db.add(rec)
        audit(db, actor, "Assessment Amendment Started", f"Assessment {rec.id}",
              f"From {old.id} v{old.version}")
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(status_code=409, detail="An amendment version already exists")
        db.refresh(rec)
        return rec

    @router.get("/assessments/{assessment_id}/versions", response_model=list[AssessmentVersionOut])
    def assessment_versions(assessment_id: str, db: Session = Depends(get_db), actor: User = Depends(clinical_read)):
        rec = get_assessment(db, assessment_id, actor)
        return db.scalars(select(AssessmentVersion).where(AssessmentVersion.root_id == rec.root_id,
                                                         AssessmentVersion.patient_id == rec.patient_id)
                          .order_by(AssessmentVersion.version)).all()

    @router.post("/patients/{patient_id}/clinical-confirmations", response_model=ClinicalConfirmationOut, status_code=201)
    def confirm_status(patient_id: str, payload: ClinicalConfirmationCreate, db: Session = Depends(get_db), actor: User = Depends(neurologist)):
        patient_or_404(db, patient_id, actor)
        # Only a previously Saved version containing source *measurements* is valid evidence.
        # A Saved medical-history-only assessment is insufficient for clinical confirmation.
        versions = db.scalars(select(AssessmentVersion).where(AssessmentVersion.patient_id == patient_id)
                              .order_by(AssessmentVersion.saved_at.desc(), AssessmentVersion.id.desc())).all()
        evidence = next((v for v in versions if any(
            isinstance(item, dict) and item.get("v") is not None
            for item in (v.snapshot.get("values") or {}).values())), None)
        if evidence is None:
            raise HTTPException(status_code=409, detail="A Saved assessment with source measurements is required")
        rec = ClinicalConfirmation(patient_id=patient_id, status=payload.status,
                                   rationale=payload.rationale.strip(), evidence_version_id=evidence.id,
                                   confirmed_by_id=actor.id)
        db.add(rec)
        audit(db, actor, "Clinician Confirmation", f"Patient {patient_id}",
              f"Status: {payload.status}; evidence version {evidence.id}")
        db.commit()
        db.refresh(rec)
        return rec

    @router.get("/patients/{patient_id}/clinical-confirmations", response_model=list[ClinicalConfirmationOut])
    def list_confirmations(patient_id: str, db: Session = Depends(get_db), actor: User = Depends(clinical_read)):
        patient_or_404(db, patient_id, actor)
        return db.scalars(select(ClinicalConfirmation).where(ClinicalConfirmation.patient_id == patient_id)
                          .order_by(ClinicalConfirmation.id.desc())).all()

    @router.post("/patients/{patient_id}/recommendations", response_model=RecommendationOut, status_code=201)
    def recommend_followup(patient_id: str, payload: RecommendationCreate, db: Session = Depends(get_db), actor: User = Depends(neurologist)):
        patient_or_404(db, patient_id, actor)
        rec = FollowupRecommendation(id=resource_id("REC"), patient_id=patient_id,
                                     recommender_id=actor.id, **payload.model_dump())
        db.add(rec)
        audit(db, actor, "Follow-up Recommendation Recorded", f"Patient {patient_id}",
              f"Recommendation {rec.id}")
        db.commit()
        db.refresh(rec)
        return rec

    @router.get("/patients/{patient_id}/recommendations", response_model=list[RecommendationOut])
    def list_recommendations(patient_id: str, db: Session = Depends(get_db), actor: User = Depends(clinical_read)):
        patient_or_404(db, patient_id, actor)
        return db.scalars(select(FollowupRecommendation).where(FollowupRecommendation.patient_id == patient_id)
                          .order_by(FollowupRecommendation.created_at.desc(), FollowupRecommendation.id)).all()

    @router.post("/patients/{patient_id}/appointments", response_model=AppointmentOut, status_code=201)
    def book_followup(patient_id: str, payload: AppointmentCreate, db: Session = Depends(get_db), actor: User = Depends(staff)):
        patient_or_404(db, patient_id, actor)
        # Local wall-clock times follow the backend host's timezone in this dev demo.
        # Configure an explicit site timezone before hosted deployment.
        appointment_local = datetime.combine(payload.date, time.fromisoformat(payload.time))
        if appointment_local <= datetime.now():
            raise HTTPException(status_code=422, detail="Scheduled appointment must be in the future")
        src = None
        if payload.recommendation_id is not None:
            src = db.get(FollowupRecommendation, payload.recommendation_id)
            if src is None:
                raise HTTPException(status_code=404, detail="Recommendation not found")
            if src.patient_id != patient_id:
                raise HTTPException(status_code=409, detail="Recommendation and appointment patient IDs must match")
            if src.status != "Pending Coordinator Review":
                raise HTTPException(status_code=409, detail="Recommendation already booked")
        rec = FollowupAppointment(id=resource_id("F"), patient_id=patient_id,
                                  booked_by_id=actor.id, **payload.model_dump())
        db.add(rec)
        try:
            db.flush()  # SQLite unique partial indexes reject overlapping active bookings.
            if src is not None:
                # Conditional update prevents a recommendation being booked more than once.
                stmt = (update(FollowupRecommendation)
                        .where(FollowupRecommendation.id == src.id,
                               FollowupRecommendation.patient_id == patient_id,
                               FollowupRecommendation.status == "Pending Coordinator Review")
                        .values(status="Appointment Booked", appointment_id=rec.id,
                                booked_by_id=actor.id, booked_at=utcnow()))
                if db.execute(stmt).rowcount != 1:
                    raise HTTPException(status_code=409, detail="Recommendation no longer available")
            audit(db, actor, "Follow-up Appointment Booked", f"Patient {patient_id}",
                  f"Appointment {rec.id}; recommendation {payload.recommendation_id or 'none'}")
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(status_code=409, detail="Appointment or recommendation booking conflicts with an existing record")
        except HTTPException:
            db.rollback()
            raise
        db.refresh(rec)
        return rec

    @router.get("/patients/{patient_id}/appointments", response_model=list[AppointmentOut])
    def list_appointments(patient_id: str, db: Session = Depends(get_db), actor: User = Depends(clinical_read)):
        patient_or_404(db, patient_id, actor)
        return db.scalars(select(FollowupAppointment).where(FollowupAppointment.patient_id == patient_id)
                          .order_by(FollowupAppointment.date.desc(), FollowupAppointment.time)).all()

    @router.patch("/appointments/{appointment_id}", response_model=AppointmentOut)
    def update_appointment_status(appointment_id: str, payload: AppointmentUpdate, db: Session = Depends(get_db), actor: User = Depends(staff)):
        rec = db.get(FollowupAppointment, appointment_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Appointment not found")
        patient_or_404(db, rec.patient_id, actor)
        if rec.status != "Scheduled":
            raise HTTPException(status_code=409, detail="Only Scheduled appointments can change status")
        rec.status = payload.status
        rec.updated_at = utcnow()
        audit(db, actor, "Follow-up Appointment Updated", f"Appointment {rec.id}",
              f"New status {payload.status}")
        db.commit()
        db.refresh(rec)
        return rec

    app.include_router(router)
