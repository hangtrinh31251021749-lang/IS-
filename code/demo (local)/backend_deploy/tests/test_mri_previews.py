"""Preview RBAC, patient grants, provenance, failure and schema guards on temp DBs."""
from pathlib import Path
import json,sqlite3,shutil
from contextlib import closing
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from test_api import client,login,example_patient,create_synthetic_patient,_TEMP
from app.main import app,allow,patient_or_404
from app.database import SessionLocal,engine
from app.models import MRIPreviewImage
from app import mri_previews as preview
from datastore import fingerprints
preview.attach_preview_routes(app,allow,patient_or_404)

def graph(client,pid='MCI-18801',planes=3):
 s=login(client,'clinical_staff')
 assert create_synthetic_patient(client,'/api/v1/patients',headers=s,json=example_patient(pid)).status_code==201
 r=client.post('/api/v1/patients/'+pid+'/mri-scans',headers=s,json={'acquisition_date':'2026-08-01','sequence':'T1w','file_name':'synthetic.nii','file_size_bytes':8192});assert r.status_code==201
 exam=r.json()['id'];manifest=json.loads((preview.ASSETS/'manifest.json').read_text())
 with SessionLocal()as db:
  for plane in preview.PLANES[:planes]:
   key='phantom_'+plane+'_v1.png';db.add(MRIPreviewImage(id=exam+'-'+plane,mri_exam_id=exam,plane=plane,asset_key=key,sha256=manifest[key]['sha256'],source_kind='synthetic_phantom'))
  db.commit()
 return s,exam

def listing(exam):return '/api/v1/mri-scans/'+exam+'/previews'
@pytest.mark.parametrize('role,status',[(None,401),('administrator',403),('data_analyst',403),('clinical_staff',200),('neurologist',200)])
def test_both_preview_routes_require_role(client,role,status):
 s,exam=graph(client);headers=login(client,role)if role else{};r=client.get(listing(exam),headers=headers);assert r.status_code==status
 assert client.get(listing(exam)+'/'+exam+'-axial/image',headers=headers).status_code==status
 if status==200:assert len(r.json()['images'])==3 and r.json()['clinical_use']is False
@pytest.mark.parametrize('planes',[0,1,2,3])
def test_expected_image_counts_and_exact_png(client,planes):
 s,exam=graph(client,planes=planes);r=client.get(listing(exam),headers=s);assert r.status_code==200
 body=r.json();assert body['synthetic']and len(body['images'])==planes and body['status']==('available'if planes else'empty')
 assert 'not acquired'in body['label']and 'not official NACC'in body['label']
 for image in body['images']:
  raw=client.get(image['url'],headers=s);assert raw.status_code==200 and raw.content==(preview.ASSETS/('phantom_'+image['plane']+'_v1.png')).read_bytes()
  assert raw.headers['content-type']=='image/png'and raw.headers['cache-control']=='no-store, private'
  assert image['width_px']==image['height_px']==256

def test_revoke_current_grant_denies_existing_image_urls(client):
 s,exam=graph(client);url=client.get(listing(exam),headers=s).json()['images'][0]['url'];admin=login(client,'administrator')
 users=client.get('/api/v1/users',headers=admin).json();uid=next(u['id']for u in users if u['role']=='clinical_staff')
 grant=next(g for g in client.get('/api/v1/admin/patient-access-grants',headers=admin).json()if g['patient_id']=='MCI-18801'and g['clinician_id']==uid)
 assert client.patch('/api/v1/admin/patient-access-grants/'+str(grant['id']),headers=admin,json={'status':'Revoked','reason':'Synthetic preview authorization test'}).status_code==200
 assert client.get(url,headers=s).status_code==403 and client.get(listing(exam),headers=s).status_code==403
 assert client.get(url,headers=login(client,'neurologist')).status_code==200

def test_wrong_exam_reference_and_missing_exam(client):
 s,exam=graph(client);_,other=graph(client,'MCI-18802')
 assert client.get(listing(other)+'/'+exam+'-axial/image',headers=s).status_code==404
 assert client.get(listing('missing'),headers=s).status_code==404
 assert client.get(listing(exam)+'/missing/image',headers=s).status_code==404

def test_archived_exam_cannot_serve_preview(client):
 s,exam=graph(client)
 assert client.delete('/api/v1/mri-scans/'+exam,headers=s).status_code==204
 assert client.get(listing(exam),headers=s).status_code==404
 assert client.get(listing(exam)+'/'+exam+'-axial/image',headers=s).status_code==404

@pytest.mark.parametrize('failure',['missing','corrupt'])
def test_no_fabricated_fallback_on_asset_failure(client,tmp_path,monkeypatch,failure):
 s,exam=graph(client,planes=1);source=preview.ASSETS
 shutil.copytree(source,tmp_path/'assets');monkeypatch.setattr(preview,'ASSETS',tmp_path/'assets')
 image=preview.ASSETS/'phantom_axial_v1.png'
 if failure=='missing':image.unlink()
 else:image.write_bytes(b'corrupted fixture')
 assert client.get(listing(exam),headers=s).status_code==503
 assert client.get(listing(exam)+'/'+exam+'-axial/image',headers=s).status_code==503

@pytest.mark.parametrize('kind,value',[('plane','invalid'),('asset_key','../../private/secret'),('source_kind','patient_scan'),('sha256','bad')])
def test_preview_constraints_reject_untrusted_fields(client,kind,value):
 s,exam=graph(client,planes=0);manifest=json.loads((preview.ASSETS/'manifest.json').read_text());data={'id':'bad','mri_exam_id':exam,'plane':'axial','asset_key':'phantom_axial_v1.png','sha256':manifest['phantom_axial_v1.png']['sha256'],'source_kind':'synthetic_phantom'};data[kind]=value
 with SessionLocal()as db:
  db.add(MRIPreviewImage(**data))
  with pytest.raises(IntegrityError):db.commit()
  db.rollback()

def test_preview_reads_never_mutate_or_join_reference(client):
 s,exam=graph(client);target=Path(engine.url.database).resolve();assert Path(_TEMP.name).resolve()in target.parents
 with closing(sqlite3.connect(target))as c:before=fingerprints(c)
 r=client.get(listing(exam),headers=s)
 for asset in r.json()['images']:assert client.get(asset['url'],headers=s).status_code==200
 assert 'bert'not in r.text and 'biomarker'not in r.text
 with closing(sqlite3.connect(target))as c:assert fingerprints(c)==before

def test_enriched_fixture_supported_fields_and_no_medication_hacks():
 from app.schemas import PatientCreate,AssessmentCreate,ClinicalConfirmationCreate
 root=Path(__file__).resolve().parents[1];data=json.loads((root/'fixtures/synthetic_data.json').read_text());rows=data['tables'];new=[p for p in rows['patients']if p['id'].startswith('MCI-180')];assert len(new)==6
 for p in new:PatientCreate.model_validate({k:v for k,v in p.items()if k in PatientCreate.model_fields})
 for a in rows['assessments']:
  if a['patient_id'].startswith('MCI-180'):
   payload={k:v for k,v in a.items()if k in AssessmentCreate.model_fields};payload['values']=json.loads(payload['values']);AssessmentCreate.model_validate(payload)
 for c in rows['clinical_confirmations']:
  if c['patient_id'].startswith('MCI-180'):ClinicalConfirmationCreate.model_validate({'status':c['status'],'rationale':c['rationale'],'reviewed_source_records':True})
 assert not any('medication'in k for p in new for k in p)
 assert data['schema_version']=='local-r1-v3-frames'
 assert all(r['source_kind']=='synthetic_phantom'for r in rows['mri_preview_images'])
