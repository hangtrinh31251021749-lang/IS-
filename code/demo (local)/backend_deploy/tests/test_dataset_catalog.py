"""Catalog boundaries on test_api's temporary SQLite, never the demo database."""
import json
import pytest
from fastapi import HTTPException
from test_api import client, login, example_patient, create_synthetic_patient
from app.main import app,allow
from app.database import SessionLocal
from app.dataset_catalog import attach_dataset_catalog

def guard():return None
attach_dataset_catalog(app,allow,guard)
URL='/api/v1/analytics/datasets'

@pytest.mark.parametrize('role,status',[(None,401),('clinical_staff',403),('neurologist',403),('administrator',403),('data_analyst',200)])
def test_catalog_roles(client,role,status):
 assert client.get(URL,headers=login(client,role)if role else{}).status_code==status

@pytest.mark.parametrize('method',['post','patch','delete'])
def test_catalog_read_only(client,method):
 h=login(client,'data_analyst')
 assert getattr(client,method)(URL+'/patients',headers=h).status_code==405

def populate(client):
 h=login(client,'clinical_staff')
 for i in range(6):
  p=example_patient('MCI-'+str(18001+i));p['age']=60+i;p['notes']='SYNTHETIC secret source notes must not leak'
  assert create_synthetic_patient(client,'/api/v1/patients',headers=h,json=p).status_code==201
  assert client.post('/api/v1/patients/'+p['id']+'/assessments',headers=h,json={'date':'2026-01-01','values':{'MMSE':{'v':20+i}}}).status_code==201

def test_counts_statistics_schema_and_no_patient_rows(client):
 populate(client);h=login(client,'data_analyst')
 r=client.get(URL,headers=h);assert r.status_code==200 and r.headers['cache-control']=='no-store'
 rows={x['id']:x for x in r.json()};assert len(rows)==11
 assert rows['patients']['record_count']==6
 assert rows['patients']['statistics']['age_years']=={'observed':6,'missing':0,'min':60,'max':65,'mean':62.5}
 assert rows['assessments']['statistics']['source_measurements']['MMSE']['mean']==22.5
 assert rows['assessments']['statistics']['source_measurements']['MOCA']['missing']==6
 assert all(d['read_only']and not d['patient_rows_available']for d in rows.values())
 assert any(c['name']=='age'and c['type']=='INTEGER'for c in rows['patients']['schema_fields'])
 assert 'MCI-18001'not in r.text and 'secret source notes'not in r.text
 assert not any(d['table']in('users','login_sessions','patient_access_grants','audit_events')for d in rows.values())

def test_suppression_empty_search_and_pagination(client):
 h=login(client,'data_analyst');rows=client.get(URL,headers=h).json()
 assert next(d for d in rows if d['id']=='patients')['record_count']is None
 assert next(d for d in rows if d['id']=='patients')['statistics']=={}
 assert client.get(URL+'?search=absent',headers=h).json()==[]
 assert len(client.get(URL+'?limit=3&offset=3',headers=h).json())==3
 assert len(client.get(URL+'?search=longitudinal',headers=h).json())==1
 assert client.get(URL+'?limit=999',headers=h).status_code==422

def test_identity_guard_fails_closed(client):
 def deny():raise HTTPException(503,'Owned synthetic database identity required')
 app.dependency_overrides[guard]=deny
 try:assert client.get(URL,headers=login(client,'data_analyst')).status_code==503
 finally:app.dependency_overrides.pop(guard)

def test_read_queries_do_not_mutate_any_table(client):
 populate(client);h=login(client,'data_analyst')
 with SessionLocal()as db:before=db.connection().connection.driver_connection.serialize()
 for _ in range(2):assert client.get(URL,headers=h).status_code==200
 with SessionLocal()as db:after=db.connection().connection.driver_connection.serialize()
 assert before==after
 assert client.get(URL+'/missing',headers=h).status_code==404
 assert client.get(URL+'/patients',headers=h).json()['record_count']==6

def test_patient_api_remains_denied_to_analyst(client):
 populate(client);h=login(client,'data_analyst')
 assert client.get('/api/v1/patients/MCI-18001',headers=h).status_code==403
