"""R3 bulk-read/security regression on test_api's temporary database only."""
from pathlib import Path
import json
import pytest
from sqlalchemy import select,text,event
from test_api import client,login,example_patient,create_synthetic_patient,_TEMP
from app.main import app,allow
from app.database import engine,SessionLocal
from app.models import User,Patient,PatientAccessGrant
from app.workspace_snapshot import attach_workspace_snapshot
attach_workspace_snapshot(app,allow)
URL='/api/v1/clinical/workspace'

@pytest.mark.parametrize('role,status',[(None,401),('administrator',403),('data_analyst',403),('clinical_staff',200),('neurologist',200)])
def test_roles_and_empty_scope(client,role,status):
 r=client.get(URL,headers=login(client,role)if role else{})
 assert r.status_code==status
 if status==200:assert all(v==[]for v in r.json().values())and r.headers['cache-control']=='no-store'

def graph(client,pid,index=0):
 s=login(client,'clinical_staff');n=login(client,'neurologist')
 assert create_synthetic_patient(client,'/api/v1/patients',headers=s,json=example_patient(pid)).status_code==201
 a=client.post('/api/v1/patients/'+pid+'/assessments',headers=s,json={'date':'2026-01-01','values':{'MMSE':{'v':27}},'notes':'Synthetic source'}).json()
 assert client.post('/api/v1/assessments/'+a['id']+'/save',headers=s).status_code==200
 x=client.post('/api/v1/patients/'+pid+'/mri-scans',headers=s,json={'acquisition_date':'2026-01-01','sequence':'T1w','file_name':'SYNTHETIC_METADATA.nii','file_size_bytes':8192}).json()
 assert client.post('/api/v1/mri-scans/'+x['id']+'/work-requests',headers=s,json={'kind':'FreeSurfer'}).status_code==201
 assert client.post('/api/v1/mri-scans/'+x['id']+'/metadata-reviews',headers=n,json={'decision':'Needs Correction','notes':'Synthetic metadata only; binary unavailable','expected_review_id':None}).status_code==201
 assert client.post('/api/v1/patients/'+pid+'/appointments',headers=s,json={'date':f'2030-01-{index+1:02}','time':'09:00','staff':'Coordinator A'}).status_code==201
 assert client.post('/api/v1/patients/'+pid+'/recommendations',headers=n,json={'date':'2030-02-01','time':'11:00','staff':'Coordinator A'}).status_code==201
 assert client.post('/api/v1/patients/'+pid+'/clinical-confirmations',headers=n,json={'status':'Inconclusive / Further review required','rationale':'Synthetic teaching source reviewed','reviewed_source_records':True}).status_code==201
 return s,n,a,x

def test_scoped_graph_and_existing_api_parity(client):
 s,n,a,x=graph(client,'MCI-18001');_,_,b,y=graph(client,'MCI-18002',1)
 admin=login(client,'administrator')
 grants=client.get('/api/v1/admin/patient-access-grants',headers=admin).json()
 for g in grants:
  if g['patient_id']=='MCI-18002':
   assert client.patch('/api/v1/admin/patient-access-grants/'+str(g['id']),headers=admin,json={'status':'Revoked','reason':'Synthetic scope isolation test'}).status_code==200
 for h in [s,n]:
  r=client.get(URL,headers=h);assert r.status_code==200;r=r.json()
  assert [p['id']for p in r['patients']]==['MCI-18001']
  assert 'MCI-18002'not in json.dumps(r)and y['id']not in json.dumps(r)and b['id']not in json.dumps(r)
  mapping={'assessments':'assessments','appointments':'appointments','recommendations':'recommendations','confirmations':'clinical-confirmations','mri_exams':'mri-scans'}
  for k,path in mapping.items():
   expected=client.get('/api/v1/patients/MCI-18001/'+path,headers=h).json()
   assert r[k]==expected
  assert r['versions']==client.get('/api/v1/assessments/'+a['id']+'/versions',headers=h).json()
  for k,path in [('work_requests','work-requests'),('metadata_reviews','metadata-reviews')]:
   assert r[k]==client.get('/api/v1/mri-scans/'+x['id']+'/'+path,headers=h).json()
  assert client.get('/api/v1/patients/MCI-18002',headers=h).status_code==403

def test_revocation_and_deactivation_rechecked_each_read(client):
 s,n,_,_=graph(client,'MCI-18001');admin=login(client,'administrator')
 assert len(client.get(URL,headers=n).json()['patients'])==1
 users=client.get('/api/v1/users',headers=admin).json();neuro=next(u for u in users if u['role']=='neurologist')
 for g in client.get('/api/v1/admin/patient-access-grants',headers=admin).json():
  if g['clinician_id']==neuro['id']:client.patch('/api/v1/admin/patient-access-grants/'+str(g['id']),headers=admin,json={'status':'Revoked','reason':'Synthetic immediate revocation'})
 assert all(v==[]for v in client.get(URL,headers=n).json().values())
 assert len(client.get(URL,headers=s).json()['patients'])==1
 client.patch('/api/v1/admin/users/'+str(neuro['id'])+'/status',headers=admin,json={'active':False})
 assert client.get(URL,headers=n).status_code==401

def test_archived_resources_excluded(client):
 s,n,_,x=graph(client,'MCI-18001')
 assert client.delete('/api/v1/mri-scans/'+x['id'],headers=s).status_code==204
 r=client.get(URL,headers=n).json()
 assert r['mri_exams']==r['metadata_reviews']==r['work_requests']==[]
 assert client.delete('/api/v1/patients/MCI-18001',headers=s).status_code==204
 assert all(v==[]for v in client.get(URL,headers=n).json().values())

@pytest.mark.parametrize('schema',['missing','malformed'])
def test_grant_schema_fail_closed(client,schema):
 h=login(client,'clinical_staff')
 assert Path(engine.url.database).resolve().is_relative_to(Path(_TEMP.name).resolve())
 with engine.begin()as c:
  c.execute(text('DROP TABLE patient_access_grants'))
  if schema=='malformed':c.execute(text('CREATE TABLE patient_access_grants(id INTEGER PRIMARY KEY)'))
 r=client.get(URL,headers=h);assert r.status_code==503 and 'patients'not in r.json()

def test_write_free_and_no_reference_join(client):
 s,_,_,_=graph(client,'MCI-18001')
 with SessionLocal()as d:before=d.connection().connection.driver_connection.serialize()
 r=client.get(URL,headers=s);assert r.status_code==200 and 'biomarkers'not in r.json()and 'bert'not in r.text
 with SessionLocal()as d:after=d.connection().connection.driver_connection.serialize()
 assert before==after

def test_sql_statement_count_does_not_grow_per_patient(client):
 s=login(client,'clinical_staff')
 create_synthetic_patient(client,'/api/v1/patients',headers=s,json=example_patient('MCI-18001'))
 client.get(URL,headers=s)
 counts=[]
 def read_count():
  executed=[]
  def capture(*args):executed.append(1)
  event.listen(engine,'before_cursor_execute',capture)
  try:assert client.get(URL,headers=s).status_code==200
  finally:event.remove(engine,'before_cursor_execute',capture)
  return len(executed)
 counts.append(read_count())
 for i in range(2,12):create_synthetic_patient(client,'/api/v1/patients',headers=s,json=example_patient('MCI-'+str(18000+i)))
 counts.append(read_count());assert counts[0]==counts[1]and counts[1]<30

def test_explicit_limit_rejects_instead_of_fabricating_partial_counts(client):
 h=login(client,'clinical_staff')
 assert Path(engine.url.database).resolve().is_relative_to(Path(_TEMP.name).resolve())
 with SessionLocal.begin()as d:
  staff=d.scalar(select(User).where(User.role=='clinical_staff'));admin=d.scalar(select(User).where(User.role=='administrator'))
  d.add_all(Patient(id='MCI-'+str(19000+i))for i in range(501));d.flush()
  d.add_all(PatientAccessGrant(patient_id='MCI-'+str(19000+i),clinician_id=staff.id,authorized_by_id=admin.id,reason='Explicit synthetic stress fixture grant')for i in range(501))
 assert client.get(URL,headers=h).status_code==413
