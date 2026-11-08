"""One current authorization-scoped read for the existing clinical renderers.

Existing resource/write APIs remain unchanged. No client/server data cache,
schema change, inference, reference/patient join or background work.
"""
from typing import Annotated
from fastapi import APIRouter,Depends,HTTPException,Response
from pydantic import BaseModel
from sqlalchemy import select,text,and_
from sqlalchemy.orm import Session
from .database import get_db
from .patient_access import ensure_grant_schema,grant_scope
from .models import (User,Patient,Assessment,AssessmentVersion,FollowupAppointment,
 FollowupRecommendation,ClinicalConfirmation,MRIExam,MRIWorkRequest,MRIMetadataReview)
from .schemas import (PatientOut,AssessmentOut,AssessmentVersionOut,AppointmentOut,
 RecommendationOut,ClinicalConfirmationOut,MRIExamOut,MRIWorkOut,MRIMetadataReviewOut)

class ClinicalWorkspaceOut(BaseModel):
 patients:list[PatientOut]
 assessments:list[AssessmentOut]
 versions:list[AssessmentVersionOut]
 appointments:list[AppointmentOut]
 recommendations:list[RecommendationOut]
 confirmations:list[ClinicalConfirmationOut]
 mri_exams:list[MRIExamOut]
 work_requests:list[MRIWorkOut]
 metadata_reviews:list[MRIMetadataReviewOut]

def attach_workspace_snapshot(app,allow):
 router=APIRouter(prefix='/api/v1',tags=['Current clinical workspace read'])
 workspace_access=allow('clinical_staff','neurologist','data_analyst','administrator')
 @router.get('/clinical/workspace',response_model=ClinicalWorkspaceOut)
 def read_workspace(response:Response,db:Annotated[Session,Depends(get_db)],
                    actor:Annotated[User,Depends(workspace_access)]):
  ensure_grant_schema(db) # Same fail-closed schema/security contract as resource APIs.
  # SQLite SELECTs alone do not begin a physical read transaction in legacy
  # sqlite3 mode. Establish one consistent view for scope and all child rows.
  if not db.connection().connection.driver_connection.in_transaction:db.execute(text('BEGIN'))
  patients=db.scalars(select(Patient).where(Patient.archived.is_(False),grant_scope(actor.id))
                      .order_by(Patient.id).limit(501)).all()
  if len(patients)>500:
   raise HTTPException(413,'Workspace exceeds 500 authorized patients; use existing paginated resource APIs')
  ids=[p.id for p in patients]
  scope=select(Patient.id).where(Patient.archived.is_(False),grant_scope(actor.id),Patient.id.in_(ids))
  exams=select(MRIExam.id).where(MRIExam.patient_id.in_(scope),MRIExam.status=='Registered')
  assessments=db.scalars(select(Assessment).where(Assessment.patient_id.in_(scope))
                         .order_by(Assessment.created_at.desc(),Assessment.id)).all()
  versions=db.scalars(select(AssessmentVersion).join(Assessment,and_(
   Assessment.id==AssessmentVersion.assessment_id,Assessment.patient_id==AssessmentVersion.patient_id,
   Assessment.root_id==AssessmentVersion.root_id,Assessment.version==AssessmentVersion.version))
   .where(AssessmentVersion.patient_id.in_(scope),Assessment.status=='Saved')
   .order_by(AssessmentVersion.version,AssessmentVersion.id)).all()
  result=ClinicalWorkspaceOut(patients=patients,assessments=assessments,versions=versions,
   appointments=db.scalars(select(FollowupAppointment).where(FollowupAppointment.patient_id.in_(scope))
                          .order_by(FollowupAppointment.date.desc(),FollowupAppointment.time)).all(),
   recommendations=db.scalars(select(FollowupRecommendation).where(FollowupRecommendation.patient_id.in_(scope))
                             .order_by(FollowupRecommendation.created_at.desc(),FollowupRecommendation.id)).all(),
   confirmations=db.scalars(select(ClinicalConfirmation).where(ClinicalConfirmation.patient_id.in_(scope))
                            .order_by(ClinicalConfirmation.id.desc())).all(),
   mri_exams=db.scalars(select(MRIExam).where(MRIExam.id.in_(exams))
                        .order_by(MRIExam.created_at.desc(),MRIExam.id)).all(),
   work_requests=db.scalars(select(MRIWorkRequest).where(MRIWorkRequest.mri_exam_id.in_(exams))
                            .order_by(MRIWorkRequest.created_at,MRIWorkRequest.id)).all(),
   metadata_reviews=db.scalars(select(MRIMetadataReview).where(MRIMetadataReview.mri_exam_id.in_(exams))
                               .order_by(MRIMetadataReview.id.desc())).all())
  response.headers['Cache-Control']='no-store'
  response.headers['Pragma']='no-cache'
  return result
 app.include_router(router)
