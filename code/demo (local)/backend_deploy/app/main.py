"""Backend: auth, RBAC, Patient CRUD, Stage 05.3 clinical workflows, audit.

THIS IS A SYNTHETIC RESEARCH DEMO, NOT A CLINICAL PRODUCTION SYSTEM.
"""
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import Base, engine, get_db
from .models import User, LoginSession, Patient, AuditEvent
from .schemas import LoginIn, UserCreate, UserOut, PatientCreate, PatientUpdate, PatientOut, AuditOut
from .security import verify_password, hash_password, token_digest, issue_token, is_expired
from .patient_access import ensure_grant_schema, grant_scope, require_patient_grant

VALID_ROLES = frozenset({"clinical_staff", "neurologist", "data_analyst", "administrator"})
SESSION_HOURS = 8

@asynccontextmanager
async def lifespan(_: FastAPI):
    # R2: serving requests, restart and auto-reload must never initialize schema.
    # Initialize isolated synthetic databases explicitly; existing stores require
    # an independently approved migration. Missing grant schema remains denied.
    yield

app = FastAPI(
    title="MCI Clinical Platform â€” Synthetic Demo API",
    version="0.4.0",
    description="Stage 05.4 MRI metadata and admin demo. Synthetic records only; clinical use prohibited.",
    lifespan=lifespan,
)
origins = [s.strip() for s in os.getenv("MCI_CORS_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500").split(",") if s.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    allow_credentials=False,
)
bearer = HTTPBearer(auto_error=False)
DB = Annotated[Session, Depends(get_db)]


def actor_from_token(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)], db: DB) -> User:
    if auth is None or auth.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Authentication required", headers={"WWW-Authenticate": "Bearer"})
    sess = db.get(LoginSession, token_digest(auth.credentials))
    if sess is None or is_expired(sess.expires_at):
        raise HTTPException(status_code=401, detail="Session invalid or expired", headers={"WWW-Authenticate": "Bearer"})
    user = db.get(User, sess.user_id)
    if user is None or not user.active or user.role not in VALID_ROLES:
        raise HTTPException(status_code=401, detail="Account unavailable")
    return user

Actor = Annotated[User, Depends(actor_from_token)]


def allow(*roles):
    def require(actor: Actor):
        if actor.role not in roles:
            raise HTTPException(status_code=403, detail="Role not permitted")
        return actor
    return require


def audit(db: Session, actor: User, action: str, resource: str, details: str = ""):
    db.add(AuditEvent(
        actor_user_id=actor.id,
        actor_role=actor.role,
        action=action,
        resource=resource,
        result="Success",
        details=details,
    ))

@app.get("/health")
def health():
    return {"status": "ok", "scope": "synthetic-demo", "api": "0.4.0"}

@app.post("/api/v1/auth/login")
def login(payload: LoginIn, db: DB):
    user = db.scalar(select(User).where(User.email == str(payload.email).lower()))
    if not user or not user.active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token, digest = issue_token()
    expires = datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)
    db.add(LoginSession(token_hash=digest, user_id=user.id, expires_at=expires))
    audit(db, user, "Login", "Auth session")
    db.commit()
    return {"access_token": token, "token_type": "bearer", "expires_at": expires.isoformat(), "role": user.role}

@app.get("/api/v1/auth/me", response_model=UserOut)
def me(actor: Actor):
    return actor

@app.post("/api/v1/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(actor: Actor, db: DB, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
    sess = db.get(LoginSession, token_digest(credentials.credentials))
    if sess is not None:
        db.delete(sess)
    audit(db, actor, "Logout", "Auth session")
    db.commit()
    return None

@app.post("/api/v1/users", response_model=UserOut, status_code=201)
def create_user(payload: UserCreate, db: DB, actor: Annotated[User, Depends(allow("administrator"))]):
    user = User(
        email=str(payload.email).lower(),
        display_name=payload.display_name,
        role=payload.role,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    try:
        db.flush()
        audit(db, actor, "User Created", f"User {user.id}", f"Assigned role: {user.role}")
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Account already exists")
    return user

@app.get("/api/v1/users", response_model=list[UserOut])
def list_users(db: DB, actor: Annotated[User, Depends(allow("administrator"))]):
    return db.scalars(select(User).order_by(User.id)).all()

@app.post("/api/v1/patients", response_model=PatientOut, status_code=201)
def create_patient(payload: PatientCreate, db: DB, actor: Annotated[User, Depends(allow("clinical_staff"))]):
    patient = Patient(**payload.model_dump())
    db.add(patient)
    try:
        db.flush()
        audit(db, actor, "Patient Created", f"Patient {patient.id}")
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Patient ID already exists")
    return patient

@app.get("/api/v1/patients", response_model=list[PatientOut])
def list_patients(
    db: DB,
    actor: Annotated[User, Depends(allow("clinical_staff", "neurologist"))],
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    ensure_grant_schema(db)
    return db.scalars(select(Patient).where(Patient.archived.is_(False), grant_scope(actor.id)).order_by(Patient.id).offset(offset).limit(limit)).all()


def patient_or_404(db: Session, patient_id: str, actor: User) -> Patient:
    patient = db.get(Patient, patient_id)
    if not patient or patient.archived:
        raise HTTPException(status_code=404, detail="Patient not found")
    require_patient_grant(db, patient_id, actor)
    return patient

@app.get("/api/v1/patients/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: str, db: DB, actor: Annotated[User, Depends(allow("clinical_staff", "neurologist"))]):
    return patient_or_404(db, patient_id, actor)

@app.patch("/api/v1/patients/{patient_id}", response_model=PatientOut)
def update_patient(patient_id: str, payload: PatientUpdate, db: DB, actor: Annotated[User, Depends(allow("clinical_staff"))]):
    patient = patient_or_404(db, patient_id, actor)
    for key, value in payload.model_dump(exclude_unset=True).items():
        setattr(patient, key, value)
    patient.updated_at = datetime.now(timezone.utc)
    audit(db, actor, "Patient Updated", f"Patient {patient_id}")
    db.commit()
    return patient

@app.delete("/api/v1/patients/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
def archive_patient(patient_id: str, db: DB, actor: Annotated[User, Depends(allow("clinical_staff"))]):
    # Archive (soft-delete) protects referential integrity for upcoming assessments.
    patient = patient_or_404(db, patient_id, actor)
    patient.archived = True
    patient.updated_at = datetime.now(timezone.utc)
    audit(db, actor, "Patient Archived", f"Patient {patient_id}")
    db.commit()
    return None

@app.get("/api/v1/audit-events", response_model=list[AuditOut])
def list_audit_events(
    db: DB,
    actor: Annotated[User, Depends(allow("administrator"))],
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    return db.scalars(select(AuditEvent).order_by(AuditEvent.id.desc()).offset(offset).limit(limit)).all()

# Stage 05.3 routes are attached after shared authorization / audit dependencies.
from .patient_access import attach_patient_access_routes
attach_patient_access_routes(app, allow, audit)
from .clinical import attach_clinical_routes
attach_clinical_routes(app, allow, audit, patient_or_404)

# Stage 05.4: MRI metadata, nonexecuting work requests, and admin summaries.
from .mri_admin import attach_mri_admin_routes
attach_mri_admin_routes(app, allow, audit, patient_or_404)

# Stage 05.5A: optional, same-origin, API-backed browser workspace.
from .connected_ui import attach_connected_ui
attach_connected_ui(app)

# Stage 05.5B core: original design-aligned API portal.
from .connected_ui import attach_portal
attach_portal(app)

# Stage 06.1: server-side NIfTI-1 validation. No viewer, FreeSurfer, or biomarkers yet.
from .nifti_upload import attach_nifti_upload_routes
attach_nifti_upload_routes(app, allow, audit, patient_or_404)

# Stage 06.2: authenticated orthogonal 3-plane NIfTI slice viewer (no FreeSurfer).
from .mri_viewer import attach_mri_viewer_routes
attach_mri_viewer_routes(app, allow, patient_or_404)

# Stage 06.3.5: Queue inspection jobs only. Worker must be launched manually.
from .freesurfer_jobs import attach_freesurfer_job_routes
attach_freesurfer_job_routes(app, allow, audit, patient_or_404)


# Stage 06.4.3 â€” Research sample biomarker reference only (no patient link).
from .biomarker_samples import attach_reference_biomarker_routes
attach_reference_biomarker_routes(app, allow)

# Stage 15: read-only, authorization-aware input readiness; never inference.
from .ml_preparation import attach_ml_preparation_routes
attach_ml_preparation_routes(app, allow, patient_or_404)

# Stage 08-R2: ML inference endpoints — Frozen XGBoost boosters (SHA-256 verified).
# RESEARCH / SYNTHETIC DEMONSTRATION ONLY — NOT FOR CLINICAL DECISION-MAKING.
from .ml_router import attach_ml_routes
attach_ml_routes(app, allow, audit, patient_or_404)
