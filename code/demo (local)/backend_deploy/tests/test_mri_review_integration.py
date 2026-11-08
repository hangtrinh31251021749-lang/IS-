from test_api import create_synthetic_patient
"""Stage 06.5.3: append-only metadata decisions, never image interpretation."""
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
from test_reference_biomarker_store import bert_fixture
from app.biomarker_samples import import_reference_subject
from app.database import SessionLocal
from app.main import app
from app.models import MRIMetadataReview, MRIExam, MRIWorkRequest, FreeSurferDryRunJob, AuditEvent

BASE='/api/v1'
A,B='MCI-06531','MCI-06532'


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
    return f'{BASE}/mri-scans/{exam}/metadata-reviews'


def payload(**updates):
    return {'decision':'Needs Correction','notes':'Synthetic metadata only; source verification remains deferred',
            'expected_review_id':None,**updates}


def test_review_history_persistence_work_context_and_reference_isolation(client,tmp_path,monkeypatch):
    staff,(exam,other)=setup_exams(client)
    neuro=login(client,'neurologist')
    with SessionLocal() as db:
        reference,_=import_reference_subject(db,bert_fixture(tmp_path))
        fingerprint=reference.source_stats_fingerprint
    def forbidden(*args,**kwargs):
        raise AssertionError('No subprocess allowed in metadata/workflow review')
    monkeypatch.setattr('subprocess.run',forbidden)
    work=client.post(f'{BASE}/mri-scans/{exam}/work-requests',headers=staff,json={'kind':'FreeSurfer'})
    assert work.status_code==201
    assert client.get(f'{BASE}/mri-scans/{exam}',headers=neuro).json()['patient_id']==A
    assert client.get(url(exam),headers=neuro).json()==[]
    first=client.post(url(exam),headers=neuro,json=payload())
    assert first.status_code==201
    doc=first.json()
    assert set(doc)=={'decision','notes','id','mri_exam_id','reviewed_by_id','reviewed_at'}
    assert doc['mri_exam_id']==exam and doc['decision']=='Needs Correction'
    with SessionLocal() as db:
        row=db.get(MRIMetadataReview,doc['id'])
        assert row.reviewed_by_id==doc['reviewed_by_id']
        assert row.reviewed_at.isoformat()==doc['reviewed_at']
        assert row.notes==doc['notes']
        event=db.scalar(select(AuditEvent).where(AuditEvent.action=='MRI Metadata Reviewed'))
        assert event.actor_user_id==row.reviewed_by_id and f'Review {row.id}' in event.details
        assert db.scalar(select(FreeSurferDryRunJob)) is None
    second=client.post(url(exam),headers=neuro,json=payload(expected_review_id=doc['id'],decision='Metadata Verified',notes='Synthetic workflow checklist corrected; no imaging interpretation'))
    assert second.status_code==201 and second.json()['id']!=doc['id']
    third=client.post(url(exam),headers=neuro,json=payload(expected_review_id=second.json()['id'],notes='Synthetic workflow needs another metadata correction'))
    assert third.status_code==201
    history=client.get(url(exam),headers=staff).json()
    assert [r['id'] for r in history]==[third.json()['id'],second.json()['id'],doc['id']]
    assert client.get(url(other),headers=neuro).json()==[]
    assert client.get(f'{BASE}/mri-scans/{exam}',headers=neuro).json()['status']=='Registered'
    assert client.get(f'{BASE}/mri-scans/{exam}/work-requests',headers=neuro).json()[0]['status']=='Pending Integration'
    analyst=login(client,'data_analyst')
    reference=client.get(BASE+'/research-samples/biomarkers',headers=analyst).json()[0]
    assert reference['source_stats_fingerprint']==fingerprint
    assert reference['patient_id'] is None and reference['mri_exam_id'] is None
    assert reference['segmentation_execution_status']=='UNKNOWN'
    assert 'hippocampus' not in json.dumps(history)
    assert client.patch(url(exam)+'/'+str(doc['id']),headers=neuro,json={'notes':'tamper'}).status_code==404


@pytest.mark.parametrize('role',[None,'clinical_staff','neurologist','administrator','data_analyst'])
def test_review_rbac_and_existing_cross_patient_contract(client,role):
    staff,(exam,other)=setup_exams(client)
    headers=login(client,role) if role else {}
    read=401 if role is None else (200 if role in ('clinical_staff','neurologist') else 403)
    create=401 if role is None else (201 if role=='neurologist' else 403)
    for target in (exam,other):
        assert client.get(f'{BASE}/mri-scans/{target}',headers=headers).status_code==read
        assert client.get(url(target),headers=headers).status_code==read
        assert client.get(f'{BASE}/mri-scans/{target}/work-requests',headers=headers).status_code==read
        assert client.post(url(target),headers=headers,json=payload()).status_code==create
    if role=='neurologist':
        assert all(r['mri_exam_id']==exam for r in client.get(url(exam),headers=headers).json())
        assert all(r['mri_exam_id']==other for r in client.get(url(other),headers=headers).json())


def test_duplicate_replay_and_stale_history_conflict(client):
    staff,(exam,_)=setup_exams(client)
    neuro=login(client,'neurologist')
    first=client.post(url(exam),headers=neuro,json=payload())
    repeated=client.post(url(exam),headers=neuro,json=payload())
    assert first.status_code==repeated.status_code==201 and first.json()==repeated.json()
    conflict=client.post(url(exam),headers=neuro,json=payload(notes='Different stale metadata decision',decision='Metadata Verified'))
    assert conflict.status_code==409
    assert len(client.get(url(exam),headers=staff).json())==1
    with SessionLocal() as db:
        assert len(db.scalars(select(AuditEvent).where(AuditEvent.action=='MRI Metadata Reviewed')).all())==1
    # R1: legacy blind writes must fail closed, including otherwise valid bodies.
    legacy={'decision':'Metadata Verified','notes':'Legacy synthetic metadata checklist; no image quality claim'}
    assert client.post(url(exam),headers=neuro,json=legacy).status_code==428


@pytest.mark.parametrize('same_payload',[True,False])
def test_concurrent_review_submission_is_serialized(client,same_payload):
    _,(exam,_)=setup_exams(client)
    neuro=login(client,'neurologist')
    barrier=Barrier(2)
    def post(index):
        barrier.wait(timeout=10)
        body=payload() if same_payload else payload(notes='Different synthetic correction '+str(index))
        return client.post(url(exam),headers=neuro,json=body)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(post,range(2)))
    if same_payload:
        assert [r.status_code for r in results]==[201,201]
        assert results[0].json()==results[1].json()
    else:
        assert sorted(r.status_code for r in results)==[201,409]
    with SessionLocal() as db:
        assert len(db.scalars(select(MRIMetadataReview)).all())==1
        assert len(db.scalars(select(AuditEvent).where(AuditEvent.action=='MRI Metadata Reviewed')).all())==1


def test_invalid_decisions_and_archived_contexts_never_append(client):
    staff,(exam,other)=setup_exams(client)
    neuro=login(client,'neurologist')
    for body in ({},payload(decision='Segmentation Complete'),payload(notes='     '),payload(notes='tiny'),
                 payload(expected_review_id=-1),payload(patient_id=B),payload(mri_exam_id=other),
                 payload(reviewed_by_id=999),payload(status='Processed'),payload(source_subject='bert')):
        assert client.post(url(exam),headers=neuro,json=body).status_code==422
    for invalid in ('MRI-missing','bert','invalid-id'):
        assert client.get(url(invalid),headers=neuro).status_code==404
        assert client.post(url(invalid),headers=neuro,json=payload()).status_code==404
    assert client.delete(f'{BASE}/mri-scans/{exam}',headers=staff).status_code==204
    assert client.delete(f'{BASE}/patients/{B}',headers=staff).status_code==204
    for target in (exam,other):
        assert client.get(url(target),headers=neuro).status_code==404
        assert client.post(url(target),headers=neuro,json=payload()).status_code==404
    with SessionLocal() as db:
        assert db.scalar(select(MRIMetadataReview)) is None
        assert db.scalar(select(AuditEvent).where(AuditEvent.action=='MRI Metadata Reviewed')) is None


def test_review_and_audit_rollback_after_flush_failure(client,monkeypatch):
    _,(exam,_)=setup_exams(client)
    neuro=login(client,'neurologist')
    def fail(db):
        db.flush()
        raise SQLAlchemyError('Injected review commit failure')
    with monkeypatch.context() as patch:
        patch.setattr(Session,'commit',fail)
        with TestClient(app,raise_server_exceptions=False) as failing:
            assert failing.post(url(exam),headers=neuro,json=payload()).status_code==500
    with SessionLocal() as db:
        assert db.scalar(select(MRIMetadataReview)) is None
        assert db.scalar(select(AuditEvent).where(AuditEvent.action=='MRI Metadata Reviewed')) is None
    assert client.post(url(exam),headers=neuro,json=payload()).status_code==201
