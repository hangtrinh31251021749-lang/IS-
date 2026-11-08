"""Focused R1 frame and future-relation tests; every DB is a temp fixture."""
from pathlib import Path
import json,sqlite3
from contextlib import closing
import pytest
from sqlalchemy.exc import IntegrityError
from test_api import client,login,example_patient,create_synthetic_patient
from test_mri_previews import graph,listing
from app.database import SessionLocal,engine
from app.models import MRIPreviewFrame
from app import mri_previews as preview
from r1_integrity import GUARD_SQL,audit

@pytest.fixture
def frames(client):
 s,exam=graph(client,planes=1);manifest=json.loads((preview.ASSETS/'manifest.json').read_text())
 with SessionLocal()as db:
  for i in range(5):
   key=f'phantom_axial_s{i}.png';db.add(MRIPreviewFrame(id=f'r1-frame-{i}',preview_id=exam+'-axial',slice_index=i,asset_key=key,sha256=manifest[key]['sha256']))
  db.commit()
 return s,exam

def test_multiframe_metadata_and_real_distinct_bytes(client,frames):
 s,exam=frames;p=client.get(listing(exam),headers=s).json()['images'][0];assert p['frame_count']==5 and [x['slice_index']for x in p['frames']]==list(range(5));results=[client.get(f['url'],headers=s)for f in p['frames']];assert all(x.status_code==200 for x in results);assert len({x.content for x in results})==5
@pytest.mark.parametrize('role,status',[(None,401),('administrator',403),('data_analyst',403),('neurologist',200)])
def test_direct_frame_auth(client,frames,role,status):
 s,exam=frames;url=listing(exam)+'/'+exam+'-axial/frames/2/image';assert client.get(url,headers=login(client,role)if role else{}).status_code==status

def test_frame_wrong_parent_or_index_denied(client,frames):
 s,exam=frames;_,other=graph(client,'MCI-18802',planes=0)
 assert client.get(listing(other)+'/'+exam+'-axial/frames/1/image',headers=s).status_code==404
 assert client.get(listing(exam)+'/'+exam+'-axial/frames/99/image',headers=s).status_code==404

def test_frame_fk_and_duplicate_index_constraints(client,frames):
 s,exam=frames
 with SessionLocal()as db:
  db.add(MRIPreviewFrame(id='orphan',preview_id='absent',slice_index=0,asset_key='x',sha256='a'*64))
  with pytest.raises(IntegrityError):db.commit()
  db.rollback();db.add(MRIPreviewFrame(id='duplicate',preview_id=exam+'-axial',slice_index=0,asset_key='x',sha256='a'*64))
  with pytest.raises(IntegrityError):db.commit()
  db.rollback()

def test_future_cross_patient_version_and_confirmation_rejected(client):
 s,exam=graph(client);create_synthetic_patient(client,'/api/v1/patients',headers=s,json=example_patient('MCI-18802'))
 a=client.post('/api/v1/patients/MCI-18801/assessments',headers=s,json={'date':'2026-01-01','values':{'MMSE':{'v':27}}}).json();assert client.post('/api/v1/assessments/'+a['id']+'/save',headers=s).status_code==200
 path=Path(engine.url.database).resolve()
 with closing(sqlite3.connect(path))as c:
  c.execute('PRAGMA foreign_keys=ON');c.executescript(GUARD_SQL);v=c.execute('SELECT id FROM assessment_versions WHERE assessment_id=?',(a['id'],)).fetchone()[0]
  with pytest.raises(sqlite3.IntegrityError):c.execute("UPDATE assessment_versions SET patient_id='MCI-18802' WHERE id=?",(v,))
  c.rollback()
  with pytest.raises(sqlite3.IntegrityError):c.execute("INSERT INTO clinical_confirmations(patient_id,status,rationale,evidence_version_id,confirmed_by_id,confirmed_at)VALUES('MCI-18802','Inconclusive / Further review required','wrong linkage',?,3,'2026-11-04')",(v,))
  c.rollback()
 assert audit(path)['verdict']=='PASS'

def test_future_cross_patient_followup_rejected(client):
 s,exam=graph(client);create_synthetic_patient(client,'/api/v1/patients',headers=s,json=example_patient('MCI-18802'));n=login(client,'neurologist');rec=client.post('/api/v1/patients/MCI-18801/recommendations',headers=n,json={'date':'2035-01-01','time':'09:00','staff':'Coordinator A'}).json()
 with closing(sqlite3.connect(Path(engine.url.database)))as c:
  c.executescript(GUARD_SQL)
  with pytest.raises(sqlite3.IntegrityError):c.execute("INSERT INTO followup_appointments(id,patient_id,date,time,staff,status,recommendation_id,booked_by_id,created_at,updated_at)VALUES('bad','MCI-18802','2035-01-01','09:00','Coordinator A','Scheduled',?,2,'2026-11-04','2026-11-04')",(rec['id'],))
  c.rollback()
