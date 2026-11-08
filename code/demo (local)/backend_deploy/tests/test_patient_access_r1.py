"""R1 explicit grants and unconditional review-precondition enforcement."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine,inspect,select
from sqlalchemy.orm import Session

from test_api import client,login,example_patient,PASSWORD
from test_mri_admin import sample_mri
from test_clinical import assessment_body,rec_data,appointment_data
from test_nifti_upload import upload,FIXTURE
from app.database import Base,SessionLocal,get_db
from app.models import User,Patient,PatientAccessGrant,AuditEvent,MRIMetadataReview
from app.patient_access import create_patient_grant_schema
from app.security import hash_password

BASE='/api/v1';GRANTS=BASE+'/admin/patient-access-grants'
A,B,C='MCI-06561','MCI-06562','MCI-06563'


def setup(client):
    staff,neuro,admin=(login(client,r) for r in ('clinical_staff','neurologist','administrator'))
    users=client.get(BASE+'/users',headers=admin).json()
    ids={u['role']:u['id'] for u in users}
    for patient in (A,B,C):
        assert client.post(BASE+'/patients',headers=staff,json=example_patient(patient)).status_code==201
    return staff,neuro,admin,ids


def grant(client,admin,patient,user):
    result=client.post(GRANTS,headers=admin,json={'patient_id':patient,'clinician_id':user,'reason':'Explicit R1 synthetic access authorization'})
    assert result.status_code==201,result.text
    return result.json()


@pytest.mark.parametrize('role',[None,'clinical_staff','neurologist','data_analyst','administrator'])
def test_only_admin_can_manage_grants(client,role):
    staff,neuro,admin,ids=setup(client)
    first=grant(client,admin,A,ids['clinical_staff'])
    headers=login(client,role) if role else {}
    expected=401 if role is None else (200 if role=='administrator' else 403)
    assert client.get(GRANTS,headers=headers).status_code==expected
    assert client.post(GRANTS,headers=headers,json={'patient_id':B,'clinician_id':ids['neurologist'],'reason':'Explicit test authorization'}).status_code==(201 if expected==200 else expected)
    assert client.patch(GRANTS+'/'+str(first['id']),headers=headers,json={'status':'Revoked','reason':'Explicit test revocation'}).status_code==expected
    if role=='administrator':
        assert client.get(BASE+'/patients/'+A,headers=headers).status_code==403
        assert client.get(BASE+'/patients',headers=headers).status_code==403


def test_grant_lifecycle_attribution_and_audit_history(client):
    staff,neuro,admin,ids=setup(client)
    assert client.get(BASE+'/patients',headers=staff).json()==[]
    assert client.get(BASE+'/patients/'+A,headers=staff).status_code==403
    first=grant(client,admin,A,ids['clinical_staff'])
    assert first['status']=='Active' and first['authorized_by_id']==ids['administrator']
    assert first['authorized_at'] and first['revoked_at'] is None
    assert [p['id'] for p in client.get(BASE+'/patients',headers=staff).json()]==[A]
    assert client.get(BASE+'/patients/'+B,headers=staff).status_code==403
    duplicate=client.post(GRANTS,headers=admin,json={'patient_id':A,'clinician_id':ids['clinical_staff'],'reason':'Duplicate request must conflict'})
    assert duplicate.status_code==409
    revoked=client.patch(GRANTS+'/'+str(first['id']),headers=admin,json={'status':'Revoked','reason':'Scope explicitly withdrawn'})
    assert revoked.status_code==200 and revoked.json()['revoked_by_id']==ids['administrator'] and revoked.json()['revoked_at']
    replay=client.patch(GRANTS+'/'+str(first['id']),headers=admin,json={'status':'Revoked','reason':'Retry revocation safely'})
    assert replay.json()==revoked.json()
    assert client.get(BASE+'/patients',headers=staff).json()==[]
    assert client.get(BASE+'/patients/'+A,headers=staff).status_code==403
    second=grant(client,admin,A,ids['clinical_staff'])
    assert second['id']!=first['id']
    assert [r['status'] for r in client.get(GRANTS+'?patient_id='+A,headers=admin).json()]==['Revoked','Active']
    with SessionLocal() as db:
        events=db.scalars(select(AuditEvent).where(AuditEvent.action.in_(['Patient Access Granted','Patient Access Revoked']))).all()
        assert len(events)==3 and all(e.actor_user_id==ids['administrator'] for e in events)


def test_invalid_targets_and_forged_grant_fields_rejected(client):
    staff,neuro,admin,ids=setup(client)
    for update in ({'clinician_id':ids['administrator']},{'clinician_id':ids['data_analyst']},
                   {'clinician_id':999999},{'clinician_id':True},{'authorized_by_id':ids['clinical_staff']},
                   {'status':'Active'},{'patient_id':'bert'},{'reason':'     '}):
        body={'patient_id':A,'clinician_id':ids['clinical_staff'],'reason':'Valid synthetic grant reason',**update}
        assert client.post(GRANTS,headers=admin,json=body).status_code==422
    assert client.post(GRANTS,headers=admin,json={'patient_id':'MCI-99999','clinician_id':ids['clinical_staff'],'reason':'Unknown patient is not assignable'}).status_code==404
    with SessionLocal() as db:assert db.scalar(select(PatientAccessGrant)) is None


def test_all_patient_resource_paths_deny_revoked_scope(client,tmp_path,monkeypatch):
    staff,neuro,admin,ids=setup(client)
    a=grant(client,admin,A,ids['clinical_staff'])
    denied=[]
    for role in ('clinical_staff','neurologist'):denied.append(grant(client,admin,B,ids[role]))
    exam=client.post(f'{BASE}/patients/{B}/mri-scans',headers=staff,json=sample_mri()).json()['id']
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR',str(tmp_path/'private'))
    assert upload(client,exam,staff).status_code==201
    work=client.post(f'{BASE}/mri-scans/{exam}/work-requests',headers=staff,json={'kind':'FreeSurfer'}).json()['id']
    job=client.post(f'{BASE}/mri-scans/{exam}/processing-jobs',headers=staff).json()['id']
    assessment=client.post(f'{BASE}/patients/{B}/assessments',headers=staff,json=assessment_body()).json()['id']
    appointment=client.post(f'{BASE}/patients/{B}/appointments',headers=staff,json=appointment_data()).json()['id']
    for item in denied:
        assert client.patch(GRANTS+'/'+str(item['id']),headers=admin,json={'status':'Revoked','reason':'Remove synthetic patient scope'}).status_code==200
    reads=[f'/patients/{B}',f'/patients/{B}/mri-scans',f'/mri-scans/{exam}',
           f'/mri-scans/{exam}/work-requests',f'/mri-scans/{exam}/work-requests/{work}',
           f'/mri-scans/{exam}/metadata-reviews',f'/mri-scans/{exam}/upload',
           f'/mri-scans/{exam}/viewer/info',f'/mri-scans/{exam}/viewer/slice?plane=axial&index=0',
           f'/mri-scans/{exam}/processing-jobs',f'/processing-jobs/{job}',
           f'/patients/{B}/assessments',f'/assessments/{assessment}',f'/assessments/{assessment}/versions',
           f'/patients/{B}/clinical-confirmations',f'/patients/{B}/recommendations',f'/patients/{B}/appointments']
    for headers in (staff,neuro):
        for path in reads:assert client.get(BASE+path,headers=headers).status_code==403,path
    writes=[('patch',f'/patients/{B}',{'notes':'Denied'}),('delete',f'/patients/{B}',None),
            ('post',f'/patients/{B}/mri-scans',sample_mri()),('patch',f'/mri-scans/{exam}',{'notes':'Denied'}),
            ('delete',f'/mri-scans/{exam}',None),('post',f'/mri-scans/{exam}/work-requests',{'kind':'FreeSurfer'}),
            ('post',f'/mri-scans/{exam}/processing-jobs',None),
            ('post',f'/patients/{B}/assessments',assessment_body()),('patch',f'/assessments/{assessment}',{'notes':'Denied'}),
            ('post',f'/assessments/{assessment}/save',None),('post',f'/assessments/{assessment}/amend',None),
            ('post',f'/patients/{B}/appointments',appointment_data()),('patch',f'/appointments/{appointment}',{'status':'Completed'})]
    for method,path,body in writes:
        kwargs={'json':body} if body is not None else {}
        assert getattr(client,method)(BASE+path,headers=staff,**kwargs).status_code==403,path
    assert upload(client,exam,staff).status_code==403
    for path,body in [(f'/mri-scans/{exam}/metadata-reviews',{'decision':'Needs Correction','notes':'Denied review','expected_review_id':None}),
                      (f'/patients/{B}/recommendations',rec_data())]:
        assert client.post(BASE+path,headers=neuro,json=body).status_code==403
    assert [p['id'] for p in client.get(BASE+'/patients',headers=staff).json()]==[A]
    assert client.get(BASE+'/patients/'+C,headers=staff).status_code==403  # Never granted.


def test_every_review_writer_requires_version_even_duplicate(client):
    staff,neuro,admin,ids=setup(client)
    for role in ('clinical_staff','neurologist'):grant(client,admin,A,ids[role])
    exam=client.post(f'{BASE}/patients/{A}/mri-scans',headers=staff,json=sample_mri()).json()['id']
    path=f'{BASE}/mri-scans/{exam}/metadata-reviews'
    body={'decision':'Needs Correction','notes':'Mandatory R1 review baseline'}
    assert client.post(path,headers=neuro,json=body).status_code==428
    initial=client.post(path,headers=neuro,json={**body,'expected_review_id':None})
    assert initial.status_code==201
    assert client.post(path,headers=neuro,json=body).status_code==428
    replay=client.post(path,headers=neuro,json={**body,'expected_review_id':None})
    assert replay.json()==initial.json()
    newer=client.post(path,headers=neuro,json={'decision':'Metadata Verified','notes':'New R1 synthetic metadata revision','expected_review_id':initial.json()['id']})
    assert newer.status_code==201
    assert client.post(path,headers=neuro,json={**body,'expected_review_id':initial.json()['id']}).status_code==409
    assert client.post(path,headers=neuro,json=body).status_code==428
    with SessionLocal() as db:
        assert len(db.scalars(select(MRIMetadataReview)).all())==2
        assert len(db.scalars(select(AuditEvent).where(AuditEvent.action=='MRI Metadata Reviewed')).all())==2


def test_additive_migration_is_empty_idempotent_and_startup_does_not_apply_it(client,tmp_path,monkeypatch):
    import app.main as main
    legacy=create_engine('sqlite:///'+str(tmp_path/'legacy.db'),connect_args={'check_same_thread':False})
    Base.metadata.create_all(legacy,tables=[t for t in Base.metadata.sorted_tables if t.name!='patient_access_grants'])
    with Session(legacy) as db:
        db.add(User(email='legacy@example.com',role='clinical_staff',display_name='Synthetic legacy',password_hash=hash_password(PASSWORD)))
        db.add(Patient(**example_patient(A)));db.commit()
    def legacy_db():
        with Session(legacy) as db:yield db
    from app.main import app
    with monkeypatch.context() as patch:
        patch.setattr(main,'engine',legacy);app.dependency_overrides[get_db]=legacy_db
        try:
            with TestClient(app) as c:
                token=c.post(BASE+'/auth/login',json={'email':'legacy@example.com','password':PASSWORD}).json()['access_token']
                assert c.get(BASE+'/patients',headers={'Authorization':'Bearer '+token}).status_code==503
                assert not inspect(legacy).has_table('patient_access_grants')
        finally:app.dependency_overrides.pop(get_db,None)
    create_patient_grant_schema(legacy);create_patient_grant_schema(legacy)
    with Session(legacy) as db:
        assert db.get(Patient,A).notes=='Synthetic record only'
        assert db.scalar(select(PatientAccessGrant)) is None
    legacy.dispose()
