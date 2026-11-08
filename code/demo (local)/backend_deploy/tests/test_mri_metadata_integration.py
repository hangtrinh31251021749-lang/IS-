from test_api import create_synthetic_patient
"""Stage 06.5.1 synthetic-only integration using the existing temporary DB."""
from datetime import date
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
from app.models import MRIExam, AuditEvent, FreeSurferReferenceBiomarker, FreeSurferDryRunJob

BASE = '/api/v1'
A, B = 'MCI-06501', 'MCI-06502'


def setup_patients(client):
    staff = login(client, 'clinical_staff')
    for patient in (A, B):
        assert create_synthetic_patient(client, BASE+'/patients', headers=staff, json=example_patient(patient)).status_code == 201
    return staff


def test_full_metadata_lifecycle_linkage_and_reference_isolation(client, tmp_path):
    staff = setup_patients(client)
    with SessionLocal() as db:
        reference, _ = import_reference_subject(db, bert_fixture(tmp_path))
        original_reference = json.dumps(reference.source_stats_provenance, sort_keys=True)
    payload = sample_mri(sha256='a'*64)
    response = client.post(f'{BASE}/patients/{A}/mri-scans', headers=staff, json=payload)
    assert response.status_code == 201
    exam = response.json()
    uri = f"{BASE}/mri-scans/{exam['id']}"
    with SessionLocal() as db:
        stored = db.get(MRIExam, exam['id'])
        assert stored.patient_id == A and stored.acquisition_date == date(2026, 10, 15)
        for field in ('sequence', 'file_name', 'file_size_bytes', 'sha256', 'notes'):
            assert getattr(stored, field) == payload[field]
        assert stored.status == 'Registered'
        assert db.scalar(select(FreeSurferDryRunJob)) is None
    neuro = login(client, 'neurologist')
    assert client.get(uri, headers=neuro).json() == exam
    assert client.get(f'{BASE}/patients/{A}/mri-scans', headers=neuro).json() == [exam]
    assert client.get(f'{BASE}/patients/{B}/mri-scans', headers=neuro).json() == []
    # Existing clinical access is role-wide: another patient's direct MRI ID
    # is readable by both clinical roles. There is no patient ownership ACL.
    assert client.get(uri, headers=staff).status_code == 200
    assert client.patch(uri, headers=staff, json={'patient_id': B}).status_code == 422
    updated = client.patch(uri, headers=staff, json={'notes': 'Updated synthetic notes only'}).json()
    assert updated['patient_id'] == A and updated['file_name'] == payload['file_name']
    review_url = uri+'/metadata-reviews'
    assert client.post(review_url, headers=neuro, json={'expected_review_id':None,'decision':'Metadata Verified','notes':'Synthetic metadata only; no image reviewed'}).status_code == 201
    assert len(client.get(review_url, headers=staff).json()) == 1
    assert client.get(uri, headers=staff).json()['status'] == 'Registered'
    assert not any(word in json.dumps(updated) for word in ('hippocampus', 'biomarkers', 'prediction', 'bert'))
    with SessionLocal() as db:
        reference = db.scalar(select(FreeSurferReferenceBiomarker))
        assert reference.clinical_use is False
        assert json.dumps(reference.source_stats_provenance, sort_keys=True) == original_reference
    analyst = login(client, 'data_analyst')
    assert client.get(BASE+'/research-samples/biomarkers', headers=analyst).json()[0]['segmentation_execution_status'] == 'UNKNOWN'
    assert client.delete(uri, headers=staff).status_code == 204
    for method in ('get', 'patch', 'delete'):
        kwargs = {'json': {'notes':'No change'}} if method == 'patch' else {}
        assert getattr(client, method)(uri, headers=staff, **kwargs).status_code == 404
    with SessionLocal() as db:
        assert db.get(MRIExam, exam['id']).status == 'Archived'


@pytest.mark.parametrize('role', [None, 'clinical_staff', 'neurologist', 'administrator', 'data_analyst'])
def test_all_metadata_routes_rbac(client, role):
    staff = setup_patients(client)
    exam = client.post(f'{BASE}/patients/{A}/mri-scans', headers=staff, json=sample_mri()).json()
    uri = f"{BASE}/mri-scans/{exam['id']}"
    headers = login(client, role) if role else {}
    read = 401 if role is None else (200 if role in ('clinical_staff', 'neurologist') else 403)
    write = 401 if role is None else (201 if role == 'clinical_staff' else 403)
    assert client.get(f'{BASE}/patients/{A}/mri-scans', headers=headers).status_code == read
    assert client.get(uri, headers=headers).status_code == read
    assert client.get(uri+'/metadata-reviews', headers=headers).status_code == read
    assert client.post(f'{BASE}/patients/{A}/mri-scans', headers=headers, json=sample_mri()).status_code == write
    assert client.patch(uri, headers=headers, json={'notes':'Synthetic notes'}).status_code == (200 if write == 201 else write)
    review = 401 if role is None else (201 if role == 'neurologist' else 403)
    assert client.post(uri+'/metadata-reviews', headers=headers, json={'expected_review_id':None,'decision':'Needs Correction','notes':'Synthetic metadata check'}).status_code == review
    assert client.delete(uri, headers=headers).status_code == (204 if write == 201 else write)


def test_validation_errors_are_atomic_and_invalid_context_is_hidden(client):
    staff = setup_patients(client)
    url = f'{BASE}/patients/{A}/mri-scans'
    variants = [{}, {k:v for k,v in sample_mri().items() if k != 'acquisition_date'}]
    variants += [sample_mri(**change) for change in (
        {'acquisition_date':'2026-02-30'}, {'acquisition_date':'not-a-date'},
        {'sequence':'UnknownSequence'}, {'file_name':'../outside.nii'},
        {'file_size_bytes':-1}, {'file_size_bytes':1.5}, {'sha256':'bad'},
        {'patient_id':B}, {'status':'Processed'}, {'notes':'x'*1001})]
    with SessionLocal() as db:
        before = len(db.scalars(select(AuditEvent)).all())
    for payload in variants:
        assert client.post(url, headers=staff, json=payload).status_code == 422
    for patient in ('MCI-99998', 'invalid-id'):
        assert client.post(f'{BASE}/patients/{patient}/mri-scans', headers=staff, json=sample_mri()).status_code == 404
        assert client.get(f'{BASE}/patients/{patient}/mri-scans', headers=staff).status_code == 404
    assert create_synthetic_patient(client, BASE+'/patients', headers=staff, json=example_patient('invalid-id')).status_code == 422
    with SessionLocal() as db:
        assert db.scalar(select(MRIExam)) is None
        assert len(db.scalars(select(AuditEvent)).all()) == before
    assert client.delete(f'{BASE}/patients/{A}', headers=staff).status_code == 204
    assert client.post(url, headers=staff, json=sample_mri()).status_code == 404
    assert client.get(url, headers=staff).status_code == 404


def test_repeated_posts_are_distinct_by_existing_contract(client):
    staff = setup_patients(client)
    url = f'{BASE}/patients/{A}/mri-scans'
    first = client.post(url, headers=staff, json=sample_mri())
    second = client.post(url, headers=staff, json=sample_mri())
    assert first.status_code == second.status_code == 201
    assert first.json()['id'] != second.json()['id']
    assert len(client.get(url, headers=staff).json()) == 2
    assert create_synthetic_patient(client, BASE+'/patients', headers=staff, json=example_patient(A)).status_code == 409


def test_commit_failure_rolls_back_metadata_and_audit(client, monkeypatch):
    staff = setup_patients(client)
    with SessionLocal() as db:
        before = len(db.scalars(select(AuditEvent)).all())
    def failed_commit(db):
        db.flush()  # Force both pending inserts to SQLite before the failure.
        raise SQLAlchemyError('Injected synthetic commit failure')
    with monkeypatch.context() as patch:
        patch.setattr(Session, 'commit', failed_commit)
        with TestClient(app, raise_server_exceptions=False) as failing:
            response = failing.post(f'{BASE}/patients/{A}/mri-scans', headers=staff, json=sample_mri())
        assert response.status_code == 500
    with SessionLocal() as db:
        assert db.scalar(select(MRIExam)) is None
        assert len(db.scalars(select(AuditEvent)).all()) == before
