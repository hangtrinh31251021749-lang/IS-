"""Read-only logical inventory for the explicitly owned synthetic demo only.

No patient rows, notes, identifiers, sessions, grants or exports are returned.
Counts and descriptive summaries are read in one SQLite transaction.
"""
from collections import Counter
from statistics import mean
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel
from sqlalchemy import select, func, inspect
from sqlalchemy.orm import Session
from .database import get_db
from .models import (User, Patient, Assessment, AssessmentVersion, FollowupAppointment,
    FollowupRecommendation, MRIExam, MRIWorkRequest, MRIMetadataReview,
    ClinicalConfirmation, FreeSurferReferenceBiomarker,MRIPreviewImage)

GROUPS = {
 'patients': (Patient, 'NACC-inspired synthetic demographics'),
 'assessments': (Assessment, 'NACC-inspired synthetic longitudinal cognitive assessments'),
 'assessment-versions': (AssessmentVersion, 'Immutable saved assessment versions'),
 'appointments': (FollowupAppointment, 'Synthetic follow-up appointments'),
 'recommendations': (FollowupRecommendation, 'Synthetic follow-up recommendations'),
 'mri': (MRIExam, 'Declared synthetic MRI metadata'),
 'work-requests': (MRIWorkRequest, 'FreeSurfer request records - not executed'),
 'metadata-reviews': (MRIMetadataReview, 'Neurologist metadata review history'),
 'confirmations': (ClinicalConfirmation, 'Synthetic clinician workflow confirmations'),
 'previews': (MRIPreviewImage, 'Synthetic illustrative brain preview references'),
 'reference': (FreeSurferReferenceBiomarker, 'bert technical reference - NON-CLINICAL'),
}
class DatasetOut(BaseModel):
 id: str
 name: str
 version: str
 source: str
 table: str
 cohort: str
 status: str
 record_count: int | None
 suppressed: bool
 minimum_group_size: int
 schema_fields: list[dict]
 field_groups: dict[str,list[str]] = {}
 statistics: dict
 read_only: bool = True
 patient_rows_available: bool = False

def describe(db: Session, key: str):
 model, name = GROUPS[key]
 n = db.scalar(select(func.count()).select_from(model))
 suppressed = n < 5 and key != 'reference'
 fields = [{'name': c['name'], 'type': str(c['type']), 'nullable': c['nullable'],
            'primary_key': bool(c.get('primary_key'))}
           for c in inspect(db.connection()).get_columns(model.__tablename__)]
 stats = {}
 if not suppressed:
  if key == 'patients':
   age = list(db.scalars(select(Patient.age).where(Patient.age.is_not(None))))
   stats['age_years'] = numeric(age, n)
   stats['education_years'] = numeric(list(db.scalars(select(Patient.edu_years).where(Patient.edu_years.is_not(None)))),n)
   stats['comorbidities'] = {k:distribution(list(db.scalars(select(getattr(Patient,k)))))for k in ['hypertension','diabetes','stroke']}
   stats['medication_summary'] = 'Not supported by current schema; not stored in notes'
   stats['sex_distribution'] = distribution(list(db.scalars(select(Patient.sex))))
   stats['language_distribution'] = distribution(list(db.scalars(select(Patient.language))))
  elif key == 'assessments':
   rows = list(db.scalars(select(Assessment)))
   stats['status_distribution'] = distribution([a.status for a in rows])
   stats['source_measurements'] = {
    k: numeric([a.values[k]['v'] for a in rows if a.values.get(k, {}).get('v') is not None], n)
    for k in ('MMSE','MOCA','CDRSB','ANIMALS','TRAILA','TRAILB')}
   visits={(a.patient_id,a.date)for a in rows if a.status=='Saved'}
   stats['distinct_patient_dates_saved'] = len(visits)if len(visits)>=5 else None
   stats['visit_definition'] = 'Logical distinct patient/date of saved assessments; not a formal NACC visit or amendment count'
   stats['interpretation'] = 'Descriptive source values only; no norms, derived score, inference or diagnosis.'
  elif key == 'mri':
   stats['sequence_distribution'] = distribution(list(db.scalars(select(MRIExam.sequence))))
   stats['binary_validation'] = 'Unavailable: declared metadata only'
  elif key == 'confirmations':
   stats={'scenario_assigned_status_distribution':distribution(list(db.scalars(select(ClinicalConfirmation.status)))),'interpretation':'Synthetic clinician-entered teaching labels, not model outputs or official NACC diagnoses'}
  elif hasattr(model, 'status'):
   stats['status_distribution'] = distribution(list(db.scalars(select(model.status))))
  elif key == 'metadata-reviews':
   stats['decision_distribution'] = distribution(list(db.scalars(select(MRIMetadataReview.decision))))
  elif key == 'previews':
   stats={'source_kind':'synthetic_phantom','associated_exams':db.scalar(select(func.count(func.distinct(MRIPreviewImage.mri_exam_id)))),'plane_distribution':distribution(list(db.scalars(select(MRIPreviewImage.plane)))),'interpretation':'Illustrations only; unrelated to acquired MRI or diagnosis. No image or patient rows exported.'}
  elif key == 'reference':
   stats = {'clinical_use': False, 'patient_link': None, 'mri_link': None,
            'historical_segmentation_execution': 'UNKNOWN / NOT VERIFIED',
            'provenance': 'FreeSurfer bundled bert, separate from all synthetic patient measurements'}
 groups={'demographics':['age','sex','edu_level','edu_years','language'],'history':['hypertension','diabetes','stroke','other_history'],'visit_context':['patient_id','date','root_id','version','status'],'cognition':['values','classification'],'imaging':['mri_exam_id','acquisition_date','sequence','file_name','source_kind','plane'],'provenance':['id','created_at','saved_at','confirmed_at','sha256']}
 available={f['name']for f in fields};field_groups={g:[f for f in names if f in available]for g,names in groups.items()if any(f in available for f in names)}
 return DatasetOut(id=key, name=name, version='logical-v1', table=model.__tablename__,
  source=('FreeSurfer bundled reference; historical execution UNKNOWN' if key=='reference'
          else 'NACC-inspired synthetic teaching scenarios; not official NACC data or compliance; existing authenticated workflow APIs'),
  cohort='NON-CLINICAL reference only' if key=='reference' else 'Isolated synthetic teaching cohort; aggregate metadata only',
  status='Suppressed: fewer than 5 records' if suppressed else 'Read-only logical inventory',
  record_count=None if suppressed else n, suppressed=suppressed, minimum_group_size=5,
  schema_fields=fields,field_groups=field_groups, statistics=stats)

def numeric(values, total):
 # Suppress small source measurement groups, including min/max/mean.
 return {'observed':len(values), 'missing':total-len(values),
         'min':min(values) if len(values)>=5 else None,
         'max':max(values) if len(values)>=5 else None,
         'mean':round(mean(values),3) if len(values)>=5 else None}

def distribution(values):
 return {k: v if v>=5 else None for k,v in sorted(Counter(values).items())}

def attach_dataset_catalog(app, allow, synthetic_guard):
 def no_store(response: Response): response.headers['Cache-Control']='no-store'
 router=APIRouter(prefix='/api/v1/analytics/datasets', tags=['Synthetic read-only logical dataset inventory'], dependencies=[Depends(no_store)])
 analyst=allow('data_analyst')
 @router.get('', response_model=list[DatasetOut])
 def catalog(db: Annotated[Session, Depends(get_db)], actor: Annotated[User, Depends(analyst)],
             _: Annotated[None, Depends(synthetic_guard)],
             search: str = Query('', max_length=120), limit: int = Query(20, ge=1, le=50), offset: int = Query(0, ge=0)):
  rows=[describe(db,k) for k in GROUPS]
  q=search.casefold().strip()
  return [r for r in rows if q in (r.name+' '+r.version+' '+r.cohort+' '+r.id).casefold()][offset:offset+limit]
 @router.get('/{dataset_id}', response_model=DatasetOut)
 def detail(dataset_id: str, db: Annotated[Session, Depends(get_db)], actor: Annotated[User, Depends(analyst)],
            _: Annotated[None, Depends(synthetic_guard)]):
  if dataset_id not in GROUPS: raise HTTPException(404,'Logical dataset not found')
  return describe(db,dataset_id)
 app.include_router(router)
