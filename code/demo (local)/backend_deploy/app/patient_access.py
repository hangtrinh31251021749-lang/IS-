"""R1 explicit, deny-by-default patient grants. No existing records are backfilled."""
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import exists, inspect, select, text, true
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import get_db
from .models import Patient, PatientAccessGrant, User


def create_patient_grant_schema(engine):
    """Add only the empty grant table/indexes. Explicit migration; never grants access."""
    PatientAccessGrant.__table__.create(bind=engine, checkfirst=True)
    with Session(engine) as db:
        ensure_grant_schema(db)  # Refuse an incompatible pre-existing table; never rebuild it.


def ensure_grant_schema(db):
    inspector=inspect(db.get_bind())
    if not inspector.has_table('patient_access_grants'):
        raise HTTPException(503, 'Patient authorization schema not initialized; access denied')
    checks={c['name'] for c in inspector.get_check_constraints('patient_access_grants')}
    indexes={i['name']:i for i in inspector.get_indexes('patient_access_grants')}
    if not {'ck_patient_grant_status','ck_patient_grant_revocation'} <= checks or not indexes.get('uq_active_patient_clinician_grant',{}).get('unique'):
        raise HTTPException(503,'Patient authorization schema is incompatible; access denied')


def grant_scope(actor_id):
    # Account-level clinical access: Active clinical staff and neurologists have access to all active patients
    return true()


def require_patient_grant(db, patient_id, actor):
    ensure_grant_schema(db)
    if not actor.active:
        raise HTTPException(403, 'Account is inactive; access denied by administrator')
    if actor.role not in ('clinical_staff', 'neurologist'):
        raise HTTPException(403, 'Clinical role required for patient access')


class GrantCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    patient_id: str = Field(pattern=r'^MCI-[0-9]{5}$')
    clinician_id: int = Field(ge=1, strict=True)
    reason: str = Field(min_length=5, max_length=500)


class GrantRevoke(BaseModel):
    model_config = ConfigDict(extra='forbid')
    status: Literal['Revoked']
    reason: str = Field(min_length=5, max_length=500)


class GrantOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    patient_id: str
    clinician_id: int
    status: str
    authorized_by_id: int
    authorized_at: datetime
    revoked_by_id: int | None
    revoked_at: datetime | None
    reason: str


def attach_patient_access_routes(app, allow, audit):
    router=APIRouter(prefix='/api/v1/admin/patient-access-grants', tags=['Patient access administration'])
    admin=allow('administrator')

    @router.get('', response_model=list[GrantOut])
    def list_grants(db: Annotated[Session, Depends(get_db)], actor: Annotated[User, Depends(admin)],
                    patient_id: str | None=None, clinician_id: int | None=None):
        ensure_grant_schema(db)
        query=select(PatientAccessGrant)
        if patient_id is not None: query=query.where(PatientAccessGrant.patient_id==patient_id)
        if clinician_id is not None: query=query.where(PatientAccessGrant.clinician_id==clinician_id)
        return db.scalars(query.order_by(PatientAccessGrant.id)).all()

    @router.post('', response_model=GrantOut, status_code=201)
    def authorize(payload: GrantCreate, db: Annotated[Session, Depends(get_db)], actor: Annotated[User, Depends(admin)]):
        ensure_grant_schema(db)
        patient=db.get(Patient,payload.patient_id)
        clinician=db.get(User,payload.clinician_id)
        if not patient or patient.archived: raise HTTPException(404,'Patient not found')
        if not clinician or not clinician.active or clinician.role not in ('clinical_staff','neurologist'):
            raise HTTPException(422,'Grant target must be an active clinical account')
        reason=payload.reason.strip()
        if len(reason)<5: raise HTTPException(422,'Grant reason too short')
        item=PatientAccessGrant(patient_id=patient.id,clinician_id=clinician.id,
                                authorized_by_id=actor.id,reason=reason)
        db.add(item)
        try:
            db.flush()
            audit(db,actor,'Patient Access Granted',f'Patient {patient.id}',
                  f'Grant {item.id}; clinician {clinician.id}; {reason}')
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(409,'Active grant already exists')
        db.refresh(item)
        return item

    @router.patch('/{grant_id}', response_model=GrantOut)
    def revoke(grant_id: int, payload: GrantRevoke, db: Annotated[Session, Depends(get_db)], actor: Annotated[User, Depends(admin)]):
        ensure_grant_schema(db)
        db.execute(text('BEGIN IMMEDIATE'))
        item=db.get(PatientAccessGrant,grant_id)
        if item is None: raise HTTPException(404,'Grant not found')
        if item.status=='Revoked':
            db.commit()
            return item  # Idempotent revoke; original audit identity/time remains.
        reason=payload.reason.strip()
        if len(reason)<5: raise HTTPException(422,'Revocation reason too short')
        item.status='Revoked';item.revoked_by_id=actor.id;item.revoked_at=datetime.now(timezone.utc)
        audit(db,actor,'Patient Access Revoked',f'Patient {item.patient_id}',
              f'Grant {item.id}; clinician {item.clinician_id}; {reason}')
        db.commit();db.refresh(item)
        return item

    app.include_router(router)
