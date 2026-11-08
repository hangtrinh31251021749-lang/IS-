"""Explicit empty-only setup, backup and independent restore. Never called on startup."""
import argparse,os,json,sqlite3,hashlib,uuid,secrets
from contextlib import closing
from pathlib import Path
from datetime import datetime,timezone
from deploy_config import configuration,verify,readonly,schema_hash,VERSION,PROJECT
from app.security import hash_password
FIX=PROJECT/'fixtures'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprints(c):
 return {t:{'rows':len(rows),'sha256':hashlib.sha256(json.dumps(sorted(rows,key=repr),separators=(',',':'),default=str).encode()).hexdigest()}
  for t, in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
  for rows in[c.execute('SELECT * FROM "'+t+'"').fetchall()]}

def init(confirm=False):
 if not confirm:raise RuntimeError('Explicit --confirm-empty-synthetic required')
 target=configuration(require_exists=False)
 if target.exists():
  with readonly(target)as c:identity=verify(c)
  return {'status':'ALREADY_INITIALIZED','identity':identity,'records_or_credentials_changed':False}
 manifest=json.loads((FIX/'online_manifest.json').read_text())
 for name,digest in manifest.items():
  if sha(FIX/name)!=digest:raise RuntimeError('Fixture checksum mismatch')
 payload=json.loads((FIX/'synthetic_data.json').read_text());assert payload['schema_version']==VERSION
 creds_path=Path(os.environ.get('MCI_SEED_CREDENTIALS_FILE',''))
 if not creds_path.is_absolute()or not creds_path.is_file():raise RuntimeError('Explicit private seed credentials file required')
 creds=json.loads(creds_path.read_text())
 roles={'administrator','clinical_staff','neurologist','data_analyst'}
 if set(creds)!=roles:raise RuntimeError('Four explicit role credentials required')
 from pydantic import TypeAdapter,EmailStr
 passwords=[];emails=[]
 for role,entry in creds.items():
  TypeAdapter(EmailStr).validate_python(entry['email'])
  pw=entry['password']
  if not isinstance(pw,str)or len(pw)<12:raise RuntimeError('Unique local passwords of at least12characters required')
  passwords.append(pw);emails.append(entry['email'].lower())
 if (len(set(passwords))!=4 and os.environ.get('MCI_DEPLOYMENT_MODE')!='isolated') or len(set(emails))!=4:raise RuntimeError('Unique role credentials required')
 staging=target.parent/('.initializing-'+secrets.token_hex(8)+'.db')
 fd=os.open(staging,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
 try:
  with closing(sqlite3.connect(staging))as c:
   c.execute('PRAGMA foreign_keys=ON');schema_parts=(FIX/'online_schema.sql').read_text().split('-- R1_RELATIONAL_GUARDS',1);c.executescript(schema_parts[0])
   c.execute('CREATE TABLE deployment_meta(version TEXT PRIMARY KEY,database_id TEXT NOT NULL UNIQUE,fixture_sha256 TEXT NOT NULL,schema_sha256 TEXT NOT NULL,initialized_at TEXT NOT NULL)')
   c.execute('BEGIN IMMEDIATE');c.execute('PRAGMA defer_foreign_keys=ON')
   for table,rows in payload['tables'].items():
    if table in ['audit_events','login_sessions']and rows:raise RuntimeError('Historical audit/sessions prohibited')
    for original in rows:
     row=dict(original)
     if table=='users':
      row['password_hash']='!disabled-synthetic-account'
      if row['id']<=4:
       row['email']=creds[row['role']]['email'].lower();row['password_hash']=hash_password(creds[row['role']]['password'])
     keys=list(row);c.execute('INSERT INTO "'+table+'"('+','.join('"'+k+'"'for k in keys)+') VALUES('+','.join('?'for k in keys)+')',list(row.values()))
   now=datetime.now(timezone.utc).isoformat()
   c.execute('INSERT INTO deployment_meta VALUES(?,?,?,?,?)',(VERSION,uuid.uuid4().hex,manifest['synthetic_data.json'],schema_hash(c),now))
   c.execute('INSERT INTO audit_events(timestamp,actor_user_id,actor_role,action,resource,result,details) VALUES(?,?,?,?,?,?,?)',(now,1,'administrator','Synthetic Dataset Initialized','Stage18 synthetic datastore','Success','Explicit sanitized synthetic initialization; no historical login sessions imported'))
   if c.execute('PRAGMA foreign_key_check').fetchall():raise RuntimeError('Seed relationship failure')
   c.commit()
   if len(schema_parts)>1:
    c.executescript(schema_parts[1]);c.execute('UPDATE deployment_meta SET schema_sha256=?',(schema_hash(c),));c.commit()
   identity=verify(c)
  # Atomic exclusive publication: never replace an existing database, including a concurrent initializer.
  os.link(staging,target)
  return {'status':'INITIALIZED','identity':identity,'seed_source':'sanitized logical fixture','historical_sessions':0}
 finally:staging.unlink(missing_ok=True)

def backup(destination):
 target=configuration();dest=Path(destination)
 if not dest.is_absolute()or dest.exists()or dest.resolve()==target:raise RuntimeError('Backup destination must be new, absolute and separate')
 if not dest.parent.is_dir():raise RuntimeError('Backup parent must already exist')
 fd=os.open(dest,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
 try:
  with readonly(target)as source,closing(sqlite3.connect(dest))as out:
   source.execute('BEGIN');verify(source);expected=fingerprints(source);source.backup(out)
   identity=verify(out)
   if fingerprints(out)!=expected:raise RuntimeError('Backup full-row fingerprint mismatch')
  return {'status':'BACKUP_VERIFIED','identity':identity,'sha256':sha(dest),'tables':expected}
 except BaseException:dest.unlink(missing_ok=True);raise

def restore(source,destination):
 source=Path(source);dest=Path(destination)
 if not source.is_absolute()or not source.is_file()or not dest.is_absolute()or dest.exists():raise RuntimeError('Restore requires an existing absolute backup and NEW absolute destination')
 if not dest.parent.is_dir():raise RuntimeError('Restore parent must exist')
 fd=os.open(dest,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
 try:
  with readonly(source)as old,closing(sqlite3.connect(dest))as out:
   old.execute('BEGIN');verify(old);expected=fingerprints(old);old.backup(out);identity=verify(out)
   if fingerprints(out)!=expected:raise RuntimeError('Restoration fingerprint mismatch')
  return {'status':'RESTORE_VERIFIED','identity':identity,'sha256':sha(dest),'tables':expected}
 except BaseException:dest.unlink(missing_ok=True);raise

if __name__=='__main__':
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
 a=sub.add_parser('init');a.add_argument('--confirm-empty-synthetic',action='store_true')
 a=sub.add_parser('backup');a.add_argument('--destination',required=True)
 a=sub.add_parser('restore');a.add_argument('--source',required=True);a.add_argument('--destination',required=True)
 a=p.parse_args()
 if a.action=='init':out=init(a.confirm_empty_synthetic)
 elif a.action=='backup':out=backup(a.destination)
 else:out=restore(a.source,a.destination)
 print(json.dumps(out,indent=2))
