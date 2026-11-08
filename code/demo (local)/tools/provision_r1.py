"""Explicit offline provisioning of the ONE new R1 copy. Never points at source DB."""
from pathlib import Path
from contextlib import closing
import sys,os,json,hashlib,sqlite3,uuid,datetime
import numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];B=R/'backend_deploy';sys.path.insert(0,str(B))
from app.security import hash_password
from deploy_config import schema_hash,VERSION
from r1_integrity import audit,FRAME_SQL,GUARD_SQL
sha=lambda b:hashlib.sha256(b).hexdigest()
DB=R/'private/persistent/synthetic_online.db';assert DB.is_file()and R.name=='stage18_r1_20261104'
with closing(sqlite3.connect(DB))as c:
 old=c.execute('SELECT version,schema_sha256 FROM deployment_meta').fetchone()
 if old[0]==VERSION:
  print('ALREADY_PROVISIONED; no accounts/rows changed');raise SystemExit(0)
 assert old[0]=='online-sqlite-v2-preview'and old[1]==schema_hash(c)
source_audit=audit(DB);assert source_audit['verdict']=='PASS';(R/'evidence/SOURCE_RELATIONSHIPS.json').write_text(json.dumps(source_audit,indent=2))
A=B/'preview_assets';manifest=json.loads((A/'manifest.json').read_text())
u,v=np.meshgrid(np.linspace(-1.15,1.15,256),np.linspace(1.15,-1.15,256))
for plane in['axial','coronal','sagittal']:
 for i in range(5):
  shift=(i-2)*.035;r=((u+shift)/(.78 if plane!='sagittal'else.92))**2+((v-shift)/.91)**2
  tissue=110+35*np.sin(18*u+i*.7)*np.cos(15*v+i*.4)+20*(1-r)
  grey=np.where(r<.93,tissue,np.where((r>.97)&(r<1.06),145,6));grey=np.where((r<.9)&(((np.abs(u)-.13)/(.07+i*.008))**2+((v-shift)/.25)**2<1),20,grey)
  image=Image.fromarray(np.clip(grey,0,255).astype('uint8')).convert('RGB');d=ImageDraw.Draw(image);d.rectangle((0,0,256,22),fill='#081623');d.text((6,5),'SYNTHETIC SCHEMATIC',fill='#74e5da');d.rectangle((0,234,256,256),fill='#081623');d.text((6,241),f'{plane.upper()} | FRAME {i+1}/5 | DEMO',fill='white')
  key=f'phantom_{plane}_s{i}.png';image.save(A/key);manifest[key]={'sha256':sha((A/key).read_bytes()),'width_px':256,'height_px':256,'plane':plane,'slice_index':i,'source':'Procedural schematic frame; no acquired scan, segmentation or model'}
(A/'manifest.json').write_text(json.dumps(manifest,indent=2))
# Exact associations: no unrelated exam's preview is chosen as a fallback.
def add_refs_and_frames(tables):
 parents=tables['mri_preview_images'];exam=next(e for e in tables['mri_exams']if e['id']=='MRI-0a1fe7bf04a243f6906e');assert exam['patient_id']=='MCI-16023'
 for plane in['axial','coronal','sagittal']:
  key=f'phantom_{plane}_v1.png';parents.append({'id':'PV-R1-16023-'+plane,'mri_exam_id':exam['id'],'plane':plane,'asset_key':key,'sha256':manifest[key]['sha256'],'source_kind':'synthetic_phantom'})
 frames=[]
 for p in parents:
  many=p['mri_exam_id']in[exam['id'],'MRI-N18-001-1']
  for i in range(5 if many else 1):
   key=f"phantom_{p['plane']}_s{i}.png"if many else p['asset_key']
   frames.append({'id':p['id']+'-s'+str(i),'preview_id':p['id'],'slice_index':i,'asset_key':key,'sha256':manifest[key]['sha256']})
 tables['mri_preview_frames']=frames
 return parents,frames
with closing(sqlite3.connect(DB))as c:
 c.row_factory=sqlite3.Row;parents=[dict(x)for x in c.execute('SELECT *FROM mri_preview_images')];exams=[dict(x)for x in c.execute('SELECT *FROM mri_exams')];tables={'mri_preview_images':parents,'mri_exams':exams}
 before_parents=len(parents);parents,frames=add_refs_and_frames(tables)
 c.execute('PRAGMA foreign_keys=ON');c.executescript(FRAME_SQL+'\n'+GUARD_SQL);c.execute('BEGIN IMMEDIATE')
 for row in parents[before_parents:]:c.execute('INSERT INTO mri_preview_images('+','.join(row)+') VALUES('+','.join('?'for _ in row)+')',list(row.values()))
 for row in frames:c.execute('INSERT INTO mri_preview_frames('+','.join(row)+') VALUES('+','.join('?'for _ in row)+')',list(row.values()))
 creds=json.loads((R/'private/LOCAL_CREDENTIALS.json').read_text())
 for role,entry in creds.items():
  uid={'administrator':1,'clinical_staff':2,'neurologist':3,'data_analyst':4}[role]
  assert c.execute('SELECT role FROM users WHERE id=?',(uid,)).fetchone()[0]==role
  c.execute('UPDATE users SET email=?,password_hash=?,active=1 WHERE id=?',(entry['email'],hash_password(entry['password']),uid))
 c.execute('DELETE FROM login_sessions') # Only the new copy: source tokens must not authenticate to this instance.
 c.row_factory=None;newid=uuid.uuid4().hex;c.execute('UPDATE deployment_meta SET version=?,database_id=?,schema_sha256=?',(VERSION,newid,schema_hash(c)))
 c.execute('INSERT INTO audit_events(timestamp,actor_user_id,actor_role,action,resource,result,details)VALUES(?,?,?,?,?,?,?)',(datetime.datetime.now(datetime.timezone.utc).isoformat(),1,'administrator','R1 Isolated Instance Provisioned','Shared synthetic datastore','Success','Approved four-account setup; inherited sessions removed only from newcopy; explicit schematic frame associations; source untouched'))
 c.commit()
# Reproducible NEW-empty-store fixture, not a startup migration/reset.
F=B/'fixtures';payload=json.loads((F/'synthetic_data.json').read_text());add_refs_and_frames(payload['tables']);payload['schema_version']=VERSION
(F/'synthetic_data.json').write_text(json.dumps(payload,indent=2));sql=(F/'online_schema.sql').read_text();(F/'online_schema.sql').write_text(sql+'\n'+FRAME_SQL+'\n-- R1_RELATIONAL_GUARDS\n'+GUARD_SQL)
(F/'online_manifest.json').write_text(json.dumps({n:sha((F/n).read_bytes())for n in['online_schema.sql','synthetic_data.json']},indent=2))
result=audit(DB);assert result['verdict']=='PASS';(R/'evidence/PROVISION.json').write_text(json.dumps({'result':'PASS','database_id':newid,'schema':VERSION,'preview_parents':len(parents),'frame_rows':len(frames),'source_modified':False,'shared_password_publicly_stored':False,'relationship_audit':result},indent=2));print('Provisioned one new canonical database; explicitframes',len(frames),'all-patient audit PASS')
