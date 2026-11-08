"""Readiness security and immutable provenance on test_api temporary SQLite only."""
import hashlib
import json
import pytest
from sqlalchemy import select
from test_api import client, login, example_patient, create_synthetic_patient
from app.database import SessionLocal
from app.models import AssessmentVersion, PatientAccessGrant

P='MCI-15001'
def setup(client, values=None):
    h=login(client,'clinical_staff')
    assert create_synthetic_patient(client,'/api/v1/patients',headers=h,json=example_patient(P)).status_code==201
    response=client.post(f'/api/v1/patients/{P}/assessments',headers=h,json={
        'date':'2026-11-03','values':values if values is not None else {'MMSE':{'v':27},'MOCA':{'v':None,'reason':'Unknown'}},'hypertension':'No'})
    assert response.status_code==201,response.text
    a=response.json()
    assert client.post('/api/v1/assessments/'+a['id']+'/save',headers=h).status_code==200
    versions=client.get('/api/v1/assessments/'+a['id']+'/versions',headers=h).json()
    return h,versions[0]

def url(version,patient=P):return f'/api/v1/patients/{patient}/ml-readiness?assessment_version_id={version}'

@pytest.mark.parametrize('role,status',[(None,401),('administrator',403),('data_analyst',403),('clinical_staff',200),('neurologist',200)])
def test_roles(client,role,status):
    _,v=setup(client)
    assert client.get(url(v['id']),headers=login(client,role) if role else {}).status_code==status

@pytest.mark.parametrize('gate',[None,'false','true','1','TRUE','anything'])
def test_gate_never_enables_inference_and_read_is_write_free(client,monkeypatch,gate):
    h,v=setup(client)
    if gate is None:monkeypatch.delenv('MCI_ML_PREPARATION_ENABLED',raising=False)
    else:monkeypatch.setenv('MCI_ML_PREPARATION_ENABLED',gate)
    with SessionLocal() as db:
        before=db.connection().connection.driver_connection.serialize()
    for _ in range(2):
        r=client.get(url(v['id']),headers=h);assert r.status_code==200,r.text
        data=r.json()
        assert data['status']=='MODEL_NOT_READY' and data['inference_enabled'] is False
        assert data['preparation_enabled']==(gate in ('true','TRUE'))
        assert data['available_measurements']==['MMSE']
        assert data['null_measurements']=={'MOCA':'Unknown'}
        assert data['absent_measurements']==['ANIMALS','CDRSB','TRAILA','TRAILB']
        assert data['snapshot_sha256']==hashlib.sha256(json.dumps(v['snapshot'],sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        assert r.headers['cache-control']=='no-store'
        assert not {'risk','prediction','probability','diagnosis','model_version'} & data.keys()
    with SessionLocal() as db:assert db.connection().connection.driver_connection.serialize()==before

def test_insufficient_observations_not_claimed_model_requirements(client,monkeypatch):
    h,v=setup(client,{})
    monkeypatch.setenv('MCI_ML_PREPARATION_ENABLED','true')
    data=client.get(url(v['id']),headers=h).json()
    assert data['status']=='INSUFFICIENT_DATA' and data['available_measurements']==[]
    monkeypatch.setenv('MCI_ML_PREPARATION_ENABLED','false')
    assert client.get(url(v['id']),headers=h).json()['status']=='MODEL_NOT_READY'

def test_explicit_selection_and_invalid_inputs(client):
    h,v=setup(client)
    for suffix in ('','?assessment_version_id=0','?assessment_version_id=abc'):
        assert client.get(f'/api/v1/patients/{P}/ml-readiness'+suffix,headers=h).status_code==422
    assert client.get(url(999999),headers=h).status_code==404
    assert client.get(url(v['id'],'MCI-15999'),headers=h).status_code==404
    assert client.get(url(v['id'],'invalid'),headers=h).status_code==422
    assert create_synthetic_patient(client,'/api/v1/patients',headers=h,json=example_patient('MCI-15002')).status_code==201
    assert client.get(url(v['id'],'MCI-15002'),headers=h).status_code==404

def test_ungranted_revoked_and_archived_patient_denied(client):
    h,v=setup(client)
    assert client.post('/api/v1/patients',headers=h,json=example_patient('MCI-15003')).status_code==201
    assert client.get(url(v['id'],'MCI-15003'),headers=h).status_code==403
    admin=login(client,'administrator')
    grants=client.get('/api/v1/admin/patient-access-grants',headers=admin).json()
    for g in grants:
        assert client.patch('/api/v1/admin/patient-access-grants/'+str(g['id']),headers=admin,json={'status':'Revoked','reason':'Synthetic security test revocation'}).status_code==200
    assert client.get(url(v['id']),headers=h).status_code==403

def test_snapshot_stable_after_demographic_change_and_amendment(client):
    h,v=setup(client)
    before=client.get(url(v['id']),headers=h).json()
    assert client.patch('/api/v1/patients/'+P,headers=h,json={'age':75}).status_code==200
    amendment=client.post('/api/v1/assessments/'+v['assessment_id']+'/amend',headers=h)
    assert amendment.status_code==201
    assert client.patch('/api/v1/assessments/'+amendment.json()['id'],headers=h,json={'values':{'MMSE':{'v':20}}}).status_code==200
    assert client.get(url(v['id']),headers=h).json()==before

@pytest.mark.parametrize('corruption',['nan','extra','broken-link'])
def test_invalid_persisted_provenance_fails_closed(client,corruption):
    h,v=setup(client)
    with SessionLocal.begin() as db:
        version=db.get(AssessmentVersion,v['id'])
        snapshot=dict(version.snapshot)
        if corruption=='nan':snapshot['values']={'MMSE':{'v':float('inf')}}
        elif corruption=='extra':snapshot['values']={'UNVERIFIED_FEATURE':{'v':1}}
        else:version.root_id='invalid-root'
        version.snapshot=snapshot
    assert client.get(url(v['id']),headers=h).status_code==409

def test_no_prediction_or_model_execution_route(client):
    from app.main import app
    assert not any('predict' in getattr(r,'path','').lower() for r in app.routes)
    from app.database import Base
    assert not any('predict' in name for name in Base.metadata.tables)
