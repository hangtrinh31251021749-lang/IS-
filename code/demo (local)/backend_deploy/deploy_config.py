"""Fail-closed deployment identity; no path receipts or fallback datastore."""
import os,sqlite3,json,hashlib
from contextlib import closing
from pathlib import Path
from sqlalchemy.engine import make_url
VERSION='local-r1-v3-frames'
PROJECT=Path(__file__).resolve().parent

def configuration(require_exists=True):
 mode=os.environ.get('MCI_DEPLOYMENT_MODE')
 if mode not in ('cloud','isolated'):raise RuntimeError('Explicit cloud or isolated deployment mode required')
 raw=os.environ.get('MCI_DATA_DIR','');data=Path(raw)
 if not raw or not data.is_absolute()or not data.is_dir():raise RuntimeError('MCI_DATA_DIR must name an existing absolute directory')
 data=data.resolve()
 if data==Path(data.anchor)or data==PROJECT or PROJECT in data.parents:raise RuntimeError('Datastore must be outside application code')
 if mode=='cloud'and(os.environ.get('MCI_PERSISTENCE_ACK')!='mounted-persistent-volume'or not os.path.ismount(data)):
  raise RuntimeError('Cloud mode requires an acknowledged, actual mounted persistent volume')
 url=make_url(os.environ.get('MCI_DB_URL',''))
 target=data/'synthetic_online.db'
 if url.drivername!='sqlite'or url.query or not url.database or Path(url.database).resolve()!=target or not Path(url.database).is_absolute():raise RuntimeError('Explicit SQLite URL must select MCI_DATA_DIR/synthetic_online.db')
 if target.is_symlink():raise RuntimeError('Database symlinks are not allowed')
 if require_exists and not target.is_file():raise RuntimeError('Datastore missing: explicitly initialize empty synthetic storage first')
 return target

def schema_hash(c):
 rows=c.execute("SELECT type,name,tbl_name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name!='deployment_meta' ORDER BY type,name").fetchall()
 return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()

def verify(c):
 try:
  m=c.execute('SELECT version,database_id,fixture_sha256,schema_sha256 FROM deployment_meta').fetchall()
  if len(m)!=1 or m[0][0]!=VERSION or len(m[0][1])!=32 or m[0][3]!=schema_hash(c):raise RuntimeError('Unexpected database identity or schema')
  if c.execute('PRAGMA integrity_check').fetchall()!=[('ok',)]or c.execute('PRAGMA foreign_key_check').fetchall():raise RuntimeError('Database integrity failure')
  return {'version':m[0][0],'database_id':m[0][1]}
 except sqlite3.DatabaseError as e:raise RuntimeError('Explicit versioned schema initialization required')from e

def readonly(path):
 return closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=10))
