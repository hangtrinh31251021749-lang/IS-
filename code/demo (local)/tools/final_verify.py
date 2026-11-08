from pathlib import Path
from contextlib import closing
import sqlite3,json,hashlib,psutil,re,sys,datetime
R=Path(__file__).resolve().parents[1];S=Path('D:/MCI_IS_ISOLATED/stage18_synthetic_20261104');B=R/'backend_deploy';sys.path.insert(0,str(B))
from r1_integrity import audit
from app.security import verify_password
before=json.loads((R/'evidence/BEFORE.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();protected={p:sha(Path(p))==h for p,h in before['protected'].items()};connections=psutil.net_connections(kind='tcp');services=[]
for old in before['services']:
 p=psutil.Process(old['pid']);services.append({'port':old['port'],'pid':p.pid,'same_identity':p.create_time()==old['created']and p.cwd()==old['cwd']and p.cmdline()==old['command']and any(c.status=='LISTEN'and c.pid==p.pid and c.laddr.port==old['port']for c in connections)})
source=(S/'netlify_deploy/index.html').read_bytes();live=(R/'netlify_deploy/index.html').read_bytes();css=re.search(rb'<style>([\s\S]*?)</style>',live).group(1);templates=re.findall(rb'<template id="([^"]+)">',live);renderers=re.findall(rb'^function (render\w*)\([^\r\n]*\)\s*\{[\s\S]*?^\}',live,re.M)
visual={'index_identical':source==live,'css_bytes':len(css),'css_sha256':hashlib.sha256(css).hexdigest(),'templates':len(templates),'native_renderers':len(renderers),'manual_review':'STAFF_SHARED_MRI_FINAL.png: originalsidebar,cards,threepanes preserved; explicitpatient/date/sequenceand5framecontrols'}
creds=json.loads((R/'private/LOCAL_CREDENTIALS.json').read_text());cfg_checks=[]
with closing(sqlite3.connect((R/'private/persistent/synthetic_online.db').as_uri()+'?mode=ro',uri=True))as c:
 for role,entry in creds.items():
  row=c.execute('SELECT role,active,password_hash FROM users WHERE email=?',(entry['email'],)).fetchone();cfg_checks.append({'email':entry['email'],'role':role,'active':bool(row[1]),'hash_format':'PBKDF2-SHA256','password_verified':verify_password(entry['password'],row[2]),'plaintext_not_stored':row[2]!=entry['password']})
 frames=[{'patient_id':p,'exam_id':e,'plane':v,'frames':n}for p,e,v,n in c.execute('SELECT e.patient_id,e.id,p.plane,count(f.id)FROM mri_preview_images p JOIN mri_exams e ON e.id=p.mri_exam_id LEFT JOIN mri_preview_frames f ON f.preview_id=p.id GROUP BY p.id ORDER BY e.id,p.plane')]
 current_rows={t:c.execute('SELECT count(*)FROM "'+t+'"').fetchone()[0]for t, in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
 public='\n'.join(p.read_text(encoding='utf-8-sig')for folder in [R/'netlify_deploy',B/'app']for p in folder.rglob('*')if p.is_file()and p.suffix in['.html','.js','.py'])
 leak=any(x['password']in public for x in creds.values())
check=audit(R/'private/persistent/synthetic_online.db');assert check['verdict']=='PASS'and all(protected.values())and all(x['same_identity']for x in services)and all(x['password_verified']and x['active']and x['plaintext_not_stored']for x in cfg_checks)and not leak and visual['index_identical']and len(templates)==27 and len(renderers)==40
out={'verdict':'PASS','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'database':str(R/'private/persistent/synthetic_online.db'),'protected_hashes_unchanged':protected,'all_existing_services_unchanged':services,'visual':visual,'accounts':cfg_checks,'password_in_public_source':leak,'all_patient_audit':check,'current_rows':current_rows,'frame_associations':frames,'source_16023_root_cause':'The exact Stage18 exam existed with activeStaff/Neurogrants andZEROpreview records; not anauthorization or separate-databasefailure. R1 adds explicit schematic associations only in newcopy.'}
(R/'evidence/FINAL.json').write_text(json.dumps(out,indent=2));manifest={p.relative_to(R).as_posix():sha(p)for folder in[B,R/'netlify_deploy',R/'tools',R/'validation']for p in folder.rglob('*')if p.is_file()and '__pycache__'not in p.parts and p.suffix not in['.pyc','.db']};(R/'evidence/MANIFEST.json').write_text(json.dumps(manifest,indent=2));print('PASS: allpatients',current_rows['patients'],'alltables',len(current_rows),'existingservices',len(services),'originalUIunchanged; no publicpassword')
