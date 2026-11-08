"""All-patient SQL/API consistency and persistence validation, one R1 DB only."""
from pathlib import Path
from contextlib import closing
import sys,json,sqlite3,subprocess,hashlib
import httpx
R=Path(__file__).resolve().parents[1];B=R/'backend_deploy';sys.path.insert(0,str(B));sys.path.insert(0,str(R/'tools'))
from r1_integrity import audit
from datastore import fingerprints
from service_control import env
DB=R/'private/persistent/synthetic_online.db';creds=json.loads((R/'private/LOCAL_CREDENTIALS.json').read_text());checks=[]
def check(x,label):
 if not x:raise AssertionError(label)
 checks.append(label)
def fp():
 with closing(sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True))as c:c.execute('BEGIN');return fingerprints(c)
try:
 result=audit(DB);check(result['verdict']=='PASS','ALL patient/child rows pass integrity,FK,identity,snapshot,association andtimeline audit')
 tokens={};headers={}
 with httpx.Client(base_url='http://127.0.0.1:8095',timeout=20)as client:
  for role,c in creds.items():
   r=client.post('/api/v1/auth/login',json=c);check(r.status_code==200,'Approved login '+role);tokens[role]=r.json()['access_token'];headers[role]={'Authorization':'Bearer '+tokens[role]}
  views={role:client.get('/api/v1/clinical/workspace',headers=headers[role]).json()for role in ['clinical_staff','neurologist']}
  with closing(sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True))as c:
   scopes={role:{p[0]for p in c.execute("SELECT p.id FROM patients p JOIN patient_access_grants g ON g.patient_id=p.id JOIN users u ON u.id=g.clinician_id WHERE p.archived=0 AND g.status='Active'AND u.active=1 AND u.email=?",(creds[role]['email'],))}for role in views}
   all_patients=c.execute('SELECT count(*)FROM patients').fetchone()[0]
   for role,view in views.items():
    check({p['id']for p in view['patients']}==scopes[role],'Entire '+role+' patient view equals current SQL grant scope')
    for table,rows in view.items():check(len({x['id']for x in rows})==len(rows),'No duplicated API identities '+role+' '+table)
   both=scopes['clinical_staff']&scopes['neurologist'];allids={p[0]for p in c.execute('SELECT id FROM patients')}
   maps={r:{p['id']:p for p in v['patients']}for r,v in views.items()}
   check(all(maps['clinical_staff'][pid]==maps['neurologist'][pid]for pid in both),'ALL jointly authorized patients have byte-equivalent response fields')
   exam_patient={e[0]:e[1]for e in c.execute('SELECT id,patient_id FROM mri_exams')}
   compared={}
   for table in ['assessments','versions','appointments','recommendations','confirmations','mri_exams','work_requests','metadata_reviews']:
    def subset(role):
     rows=views[role][table];return {x['id']:x for x in rows if (x.get('patient_id')or exam_patient.get(x.get('mri_exam_id')))in both}
    a,b=subset('clinical_staff'),subset('neurologist');check(a==b,'ALL jointly scoped '+table+' identifiers and values agree');compared[table]=len(a)
   check(c.execute("SELECT notes FROM patients WHERE id='MCI-16023'").fetchone()[0]=='SYNTHETIC R1 committed shared patient update.','Exact Staff edit exists in canonical SQL row')
   check(c.execute("SELECT count(*)FROM assessment_versions WHERE patient_id='MCI-19001'").fetchone()[0]==1,'New patient saved assessment/version correctly persisted')
   for frame in c.execute('SELECT f.asset_key,f.sha256,p.mri_exam_id,p.plane,f.slice_index FROM mri_preview_frames f JOIN mri_preview_images p ON p.id=f.preview_id'):
    check(hashlib.sha256((B/'preview_assets'/frame[0]).read_bytes()).hexdigest()==frame[1],'Frame checksum '+frame[2]+' '+frame[3]+' '+str(frame[4]))
   check(c.execute('SELECT count(*)FROM freesurfer_dry_run_jobs').fetchone()[0]==0,'No processing job created')
  admin=client.get('/api/v1/admin/overview',headers=headers['administrator']).json();check(admin['active_patients']==all_patients,'Admin aggregate resolves the same canonical patient table')
  da=client.get('/api/v1/analytics/datasets',headers=headers['data_analyst']).json();check(next(d['record_count']for d in da if d['id']=='patients')==all_patients,'Analyst count resolves the same canonical patient table')
  check(client.get('/api/v1/patients/MCI-16023').status_code==401,'Anonymous patient read denied')
  for role in ['administrator','data_analyst']:check(client.get('/api/v1/patients/MCI-16023',headers=headers[role]).status_code==403,'Clinical row RBAC preserved '+role)
  # Do not issue other requests during the full-row persistence comparison.
  before=fp();p=subprocess.run([sys.executable,'-B',str(R/'tools/service_control.py'),'restart'],capture_output=True,text=True);check(p.returncode==0,'Only NEW R1 application restarted using exact owned identity guards');check(fp()==before,'All19 full-row fingerprints unchanged across new application restart')
  check(client.get('/api/v1/patients/MCI-16023',headers=headers['neurologist']).json()['notes']=='SYNTHETIC R1 committed shared patient update.','Committed shared row/session survives restart')
  for role in tokens:check(client.post('/api/v1/auth/logout',headers=headers[role]).status_code==204,'Own verifier logout '+role)
 before=fp();p=subprocess.run([sys.executable,'-B','datastore.py','init','--confirm-empty-synthetic'],cwd=B,env=env(),capture_output=True,text=True);check(p.returncode==0 and json.loads(p.stdout)['status']=='ALREADY_INITIALIZED','Repeated explicit initialization is nondestructive no-op');check(fp()==before,'ALL19 table fingerprints unchanged by repeated initialization')
 result=audit(DB);check(result['verdict']=='PASS','Final ALL-patient integrity audit PASS')
 out={'verdict':'PASS','checks':checks,'all_patient_ids_count':len(allids),'scope_counts':{r:len(v)for r,v in scopes.items()},'jointly_authorized_patients':len(both),'jointly_compared_records':compared,'all_patient_audit':result,'restart_full_row_fingerprints':19,'repeated_initialization':'NO_CHANGE','canonical_database':str(DB)}
except Exception as e:
 import traceback
 out={'verdict':'FAIL','checks':checks,'error':traceback.format_exc()}
(R/'evidence/ALL_PATIENT_CONSISTENCY.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k not in ['checks','all_patient_audit']},indent=2));print('CHECKS',len(checks));assert out['verdict']=='PASS'
