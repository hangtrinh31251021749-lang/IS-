"""Stage 13 optional keyed MRI creation; all writes use test_api temporary SQLite."""
from concurrent.futures import ThreadPoolExecutor
import pytest
from sqlalchemy import select,func
from test_api import client,login,example_patient,create_synthetic_patient
from app.database import SessionLocal
from app.models import MRIExam,AuditEvent

P='MCI-13301'
DATA={'acquisition_date':'2026-11-03','sequence':'T1w','file_name':'synthetic_retry.nii.gz','file_size_bytes':8192,'notes':'Synthetic metadata only, no image processing'}
def setup(client):
    h=login(client,'clinical_staff')
    assert create_synthetic_patient(client,'/api/v1/patients',headers=h,json=example_patient(P)).status_code==201
    return h

def counts():
    with SessionLocal() as db:
        return db.scalar(select(func.count()).select_from(MRIExam)),db.scalar(select(func.count()).select_from(AuditEvent).where(AuditEvent.action=='MRI Metadata Registered'))

def test_retry_persists_identity_and_single_audit_across_sessions(client):
    h=setup(client);url=f'/api/v1/patients/{P}/mri-scans'
    a=client.post(url,headers={**h,'Idempotency-Key':'retry-one'},json=DATA)
    h=login(client,'clinical_staff')
    b=client.post(url,headers={**h,'Idempotency-Key':'retry-one'},json=DATA)
    assert a.status_code==b.status_code==201
    assert a.json()['id']==b.json()['id'] and counts()==(1,1)
    with SessionLocal() as db:
        event=db.scalar(select(AuditEvent).where(AuditEvent.action=='MRI Metadata Registered'))
        assert 'retry-one' not in event.details and a.json()['id'] in event.details

def test_key_conflict_cannot_change_payload_or_patient(client):
    h=setup(client);url=f'/api/v1/patients/{P}/mri-scans';header={**h,'Idempotency-Key':'payload-bound'}
    assert client.post(url,headers=header,json=DATA).status_code==201
    assert client.post(url,headers=header,json={**DATA,'notes':'Different metadata'}).status_code==409
    assert create_synthetic_patient(client,'/api/v1/patients',headers=h,json=example_patient('MCI-13302')).status_code==201
    assert client.post('/api/v1/patients/MCI-13302/mri-scans',headers=header,json=DATA).status_code==409
    assert counts()==(1,1)

def test_legacy_unkeyed_and_deliberate_new_keys_remain_compatible(client):
    h=setup(client);url=f'/api/v1/patients/{P}/mri-scans'
    responses=[client.post(url,headers=h,json=DATA),client.post(url,headers=h,json=DATA)]
    responses += [client.post(url,headers={**h,'Idempotency-Key':k},json=DATA) for k in ('intent-1','intent-2')]
    assert all(x.status_code==201 for x in responses)
    assert len({x.json()['id'] for x in responses})==4 and counts()==(4,4)

def test_concurrent_same_key_is_one_persisted_record(client):
    h=setup(client);header={**h,'Idempotency-Key':'concurrent-same'};url=f'/api/v1/patients/{P}/mri-scans'
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(lambda _:client.post(url,headers=header,json=DATA),range(2)))
    assert all(x.status_code==201 for x in rows)
    assert len({x.json()['id'] for x in rows})==1 and counts()==(1,1)

@pytest.mark.parametrize('role,status',[(None,401),('neurologist',403),('administrator',403),('data_analyst',403)])
def test_key_does_not_bypass_role(client,role,status):
    setup(client);h=login(client,role) if role else {}
    assert client.post(f'/api/v1/patients/{P}/mri-scans',headers={**h,'Idempotency-Key':'roles'},json=DATA).status_code==status
    assert counts()==(0,0)

def test_replay_rechecks_revoked_patient_access(client):
    h=setup(client);url=f'/api/v1/patients/{P}/mri-scans';header={**h,'Idempotency-Key':'revoked'}
    assert client.post(url,headers=header,json=DATA).status_code==201
    admin=login(client,'administrator');users=client.get('/api/v1/users',headers=admin).json();staff=next(u for u in users if u['role']=='clinical_staff')
    grants=client.get('/api/v1/admin/patient-access-grants',headers=admin).json();g=next(g for g in grants if g['patient_id']==P and g['clinician_id']==staff['id'])
    assert client.patch('/api/v1/admin/patient-access-grants/'+str(g['id']),headers=admin,json={'status':'Revoked','reason':'Synthetic scope withdrawn'}).status_code==200
    assert client.post(url,headers=header,json=DATA).status_code==403 and counts()==(1,1)

@pytest.mark.parametrize('key',['','x'*129,'bad key'])
def test_invalid_key_cannot_write(client,key):
    h=setup(client)
    assert client.post(f'/api/v1/patients/{P}/mri-scans',headers={**h,'Idempotency-Key':key},json=DATA).status_code==422
    assert counts()==(0,0)
