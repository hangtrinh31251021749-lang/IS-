from test_api import create_synthetic_patient
"""Stage 06.5.2 request-only integration. All DBs/files/identities are synthetic."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from test_api import client, login, example_patient
from test_mri_admin import sample_mri
from test_nifti_upload import upload
from test_reference_biomarker_store import bert_fixture
from app.database import SessionLocal
from app.main import app
from app.models import MRIWorkRequest, MRIExam, AuditEvent, FreeSurferDryRunJob, FreeSurferReferenceBiomarker
from app.biomarker_samples import import_reference_subject

BASE='/api/v1'
A,B='MCI-06521','MCI-06522'


def setup_exams(client):
    staff=login(client,'clinical_staff')
    exams=[]
    for patient in (A,B):
        assert create_synthetic_patient(client, BASE+'/patients',headers=staff,json=example_patient(patient)).status_code==201
        result=client.post(f'{BASE}/patients/{patient}/mri-scans',headers=staff,json=sample_mri())
        assert result.status_code==201
        exams.append(result.json()['id'])
    return staff,exams


def url(exam):
    return f'{BASE}/mri-scans/{exam}/work-requests'


def test_metadata_only_request_persistence_prerequisite_and_no_execution(client,monkeypatch):
    staff,(exam,_)=setup_exams(client)
    def forbidden(*args,**kwargs):
        raise AssertionError('Request endpoint must never execute a subprocess')
    monkeypatch.setattr('subprocess.run',forbidden)
    assert client.get(url(exam),headers=staff).json()==[]
    result=client.post(url(exam),headers=staff,json={'kind':'FreeSurfer'})
    assert result.status_code==201
    doc=result.json()
    assert doc['id'].startswith('MW-') and doc['mri_exam_id']==exam
    assert doc['status']=='Pending Integration'
    assert 'availability is not verified' in doc['prerequisites']
    assert 'T1w' in doc['prerequisites'] and 'validated NIfTI upload' in doc['prerequisites']
    assert client.get(url(exam)+'/'+doc['id'],headers=staff).json()==doc
    assert client.get(url(exam),headers=staff).json()==[doc]
    with SessionLocal() as db:
        stored=db.get(MRIWorkRequest,doc['id'])
        assert stored.requested_by_id==doc['requested_by_id']
        assert stored.created_at.isoformat()==doc['created_at']
        assert db.get(MRIExam,exam).status=='Registered'
        assert db.scalar(select(FreeSurferDryRunJob)) is None
        events=db.scalars(select(AuditEvent).where(AuditEvent.action=='MRI Work Request Recorded')).all()
        assert len(events)==1 and events[0].resource=='MRI '+exam
        assert events[0].actor_user_id==stored.requested_by_id
    for payload in ({'status':'Completed'},{'mri_exam_id':'bert'}):
        assert client.patch(url(exam)+'/'+doc['id'],headers=staff,json=payload).status_code==405


@pytest.mark.parametrize('role',[None,'clinical_staff','neurologist','administrator','data_analyst'])
def test_work_rbac_list_detail_create_and_cross_patient_contract(client,role):
    staff,(exam,other)=setup_exams(client)
    first=client.post(url(exam),headers=staff,json={'kind':'FreeSurfer'}).json()
    headers=login(client,role) if role else {}
    read=401 if role is None else (200 if role in ('clinical_staff','neurologist') else 403)
    create=401 if role is None else (201 if role=='clinical_staff' else 403)
    assert client.get(url(exam),headers=headers).status_code==read
    assert client.get(url(exam)+'/'+first['id'],headers=headers).status_code==read
    assert client.get(url(other),headers=headers).status_code==read
    # Different patient context must not retrieve the first patient's request.
    assert client.get(url(other)+'/'+first['id'],headers=headers).status_code==(404 if read==200 else read)
    assert client.post(url(other),headers=headers,json={'kind':'FreeSurfer'}).status_code==create
    if read==200:
        # Existing roles are not restricted to patients assigned to an individual user.
        assert client.get(url(exam),headers=headers).json()[0]['id']==first['id']
    if role=='clinical_staff':
        assert client.get(url(exam),headers=headers).json()[0]['mri_exam_id']==exam
        assert all(x['mri_exam_id']==other for x in client.get(url(other),headers=headers).json())


def test_invalid_and_archived_references_do_not_insert(client):
    staff,(exam,other)=setup_exams(client)
    for payload in ({},{'kind':'recon-all'},{'kind':'FreeSurfer','status':'Queued'},
                    {'kind':'FreeSurfer','mri_exam_id':other},{'kind':'FreeSurfer','requested_by_id':999},
                    {'kind':'FreeSurfer','source_subject':'bert'}):
        assert client.post(url(exam),headers=staff,json=payload).status_code==422
    for invalid in ('MRI-missing','bert','1'):
        assert client.post(url(invalid),headers=staff,json={'kind':'FreeSurfer'}).status_code==404
        assert client.get(url(invalid),headers=staff).status_code==404
        assert client.get(url(invalid)+'/MW-missing',headers=staff).status_code==404
    assert client.get(url(exam)+'/MW-missing',headers=staff).status_code==404
    assert client.delete(f'{BASE}/mri-scans/{exam}',headers=staff).status_code==204
    assert client.delete(f'{BASE}/patients/{B}',headers=staff).status_code==204
    for invalid in (exam,other):
        assert client.post(url(invalid),headers=staff,json={'kind':'FreeSurfer'}).status_code==404
        assert client.get(url(invalid),headers=staff).status_code==404
    with SessionLocal() as db:
        assert db.scalar(select(MRIWorkRequest)) is None
        assert db.scalar(select(AuditEvent).where(AuditEvent.action=='MRI Work Request Recorded')) is None


def test_concurrent_and_repeated_creates_conflict_without_duplicate_audit(client):
    staff,(exam,_)=setup_exams(client)
    barrier=Barrier(2)
    def create(_):
        barrier.wait(timeout=10)
        return client.post(url(exam),headers=staff,json={'kind':'FreeSurfer'})
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses=list(pool.map(create,range(2)))
    assert sorted(r.status_code for r in responses)==[201,409]
    first=next(r.json() for r in responses if r.status_code==201)
    assert client.post(url(exam),headers=staff,json={'kind':'FreeSurfer'}).status_code==409
    assert client.get(url(exam),headers=staff).json()==[first]
    with SessionLocal() as db:
        assert len(db.scalars(select(MRIWorkRequest)).all())==1
        assert len(db.scalars(select(AuditEvent).where(AuditEvent.action=='MRI Work Request Recorded')).all())==1


def test_commit_failure_rolls_back_and_explicit_retry_succeeds(client,monkeypatch):
    staff,(exam,_)=setup_exams(client)
    def fail_commit(db):
        db.flush()
        raise SQLAlchemyError('Injected synthetic request commit failure')
    with monkeypatch.context() as patch:
        patch.setattr(Session,'commit',fail_commit)
        with TestClient(app,raise_server_exceptions=False) as failing:
            assert failing.post(url(exam),headers=staff,json={'kind':'FreeSurfer'}).status_code==500
    with SessionLocal() as db:
        assert db.scalar(select(MRIWorkRequest)) is None
        assert db.scalar(select(AuditEvent).where(AuditEvent.action=='MRI Work Request Recorded')) is None
    assert client.post(url(exam),headers=staff,json={'kind':'FreeSurfer'}).status_code==201
    assert client.post(url(exam),headers=staff,json={'kind':'FreeSurfer'}).status_code==409


def test_validated_synthetic_upload_and_reference_are_independent(client,tmp_path,monkeypatch):
    staff,(exam,_)=setup_exams(client)
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR',str(tmp_path/'uploads'))
    assert upload(client,exam,staff).status_code==201
    with SessionLocal() as db:
        reference,_=import_reference_subject(db,bert_fixture(tmp_path))
        reference_id=reference.id
        provenance=json.dumps(reference.source_stats_provenance,sort_keys=True)
    result=client.post(url(exam),headers=staff,json={'kind':'FreeSurfer'})
    assert result.status_code==201 and result.json()['status']=='Pending Integration'
    assert 'bert' not in json.dumps(result.json()) and 'biomarkers' not in result.json()
    with SessionLocal() as db:
        reference=db.get(FreeSurferReferenceBiomarker,reference_id)
        assert reference.clinical_use is False
        assert provenance==json.dumps(reference.source_stats_provenance,sort_keys=True)
        assert db.scalar(select(FreeSurferDryRunJob)) is None
