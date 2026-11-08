"""Stage17 setup/persistence guards. Every writable database is a pytest temp fixture."""
import os,sys,json,sqlite3,hashlib,subprocess,importlib.util
from pathlib import Path
import pytest
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B))
from deploy_config import configuration,readonly,verify
from datastore import init,backup,restore,fingerprints
@pytest.fixture
def store(tmp_path,monkeypatch):
 data=tmp_path/'persistent';data.mkdir()
 monkeypatch.setenv('MCI_DEPLOYMENT_MODE','isolated');monkeypatch.setenv('MCI_DATA_DIR',str(data));monkeypatch.setenv('MCI_DB_URL','sqlite:///'+(data/'synthetic_online.db').as_posix())
 creds=tmp_path/'credentials.json';creds.write_text(json.dumps({role:{'email':role+'@demo.example.com','password':'temporary-test-only-'+role}for role in ['administrator','clinical_staff','neurologist','data_analyst']}));monkeypatch.setenv('MCI_SEED_CREDENTIALS_FILE',str(creds));return data

def test_explicit_configuration_and_missing_database(store,monkeypatch):
 with pytest.raises(RuntimeError):configuration()
 monkeypatch.delenv('MCI_DB_URL')
 with pytest.raises(Exception):configuration(False)
 assert not (store/'synthetic_online.db').exists()
@pytest.mark.parametrize('url',['sqlite:///./mci_demo.db','sqlite:///:memory:','postgresql://localhost/demo','sqlite:////wrong/synthetic_online.db'])
def test_wrong_urls_fail_closed(store,monkeypatch,url):
 monkeypatch.setenv('MCI_DB_URL',url)
 with pytest.raises((RuntimeError,ValueError)):configuration(False)

def test_cloud_requires_genuine_mount(store,monkeypatch):
 monkeypatch.setenv('MCI_DEPLOYMENT_MODE','cloud');monkeypatch.setenv('MCI_PERSISTENCE_ACK','mounted-persistent-volume')
 with pytest.raises(RuntimeError,match='mounted'):configuration(False)

def test_empty_only_idempotent_and_credentials_not_reset(store,monkeypatch):
 with pytest.raises(RuntimeError):init()
 assert init(True)['status']=='INITIALIZED'
 target=configuration()
 with sqlite3.connect(target)as c:
  assert c.execute('SELECT count(*)FROM login_sessions').fetchone()[0]==0
  assert c.execute('SELECT count(*)FROM users WHERE active=1').fetchone()[0]==4
  c.execute("UPDATE patients SET notes='committed value survives setup retries' WHERE id='MCI-16001'");c.commit()
 old=target.read_bytes();monkeypatch.delenv('MCI_SEED_CREDENTIALS_FILE')
 assert init(True)['status']=='ALREADY_INITIALIZED'and target.read_bytes()==old

def test_existing_unowned_database_untouched(store):
 target=store/'synthetic_online.db';target.write_bytes(b'unowned: do not overwrite')
 with pytest.raises(RuntimeError):init(True)
 assert target.read_bytes()==b'unowned: do not overwrite'

def test_credentials_required_before_any_publication(store,monkeypatch):
 monkeypatch.delenv('MCI_SEED_CREDENTIALS_FILE')
 with pytest.raises(RuntimeError):init(True)
 assert not list(store.glob('*.db'))

def test_failed_publication_rolls_back(store,monkeypatch):
 def fail(*args):raise OSError('simulated interrupted publication')
 monkeypatch.setattr(os,'link',fail)
 with pytest.raises(OSError):init(True)
 assert not list(store.iterdir())

def test_unknown_schema_never_repaired(store):
 init(True);target=configuration()
 with sqlite3.connect(target)as c:c.execute('DROP INDEX uq_active_patient_clinician_grant')
 old=target.read_bytes()
 with readonly(target)as c:
  with pytest.raises(RuntimeError):verify(c)
 with pytest.raises(RuntimeError):init(True)
 assert target.read_bytes()==old

def test_fullrow_backup_restore(store,tmp_path):
 init(True);target=configuration()
 with sqlite3.connect(target)as c:c.execute("UPDATE patients SET notes='independently persisted' WHERE id='MCI-16001'");c.commit()
 a=backup(tmp_path/'backup.db');b=restore(tmp_path/'backup.db',tmp_path/'restore.db')
 assert a['tables']==b['tables']and len(a['tables'])==19
 with readonly(target)as c:assert fingerprints(c)==a['tables']
 with pytest.raises(RuntimeError):backup(tmp_path/'backup.db')
 with pytest.raises(RuntimeError):restore(tmp_path/'missing.db',tmp_path/'new.db')
 with pytest.raises(RuntimeError):restore(tmp_path/'backup.db',target)

@pytest.mark.parametrize('origin',['','http://public.example.com','https://localhost','https://127.0.0.1','https://10.0.0.1','https://u:p@example.com','https://example.com/path','https://example.com?secret=x','https://demo.invalid'])
def test_proxy_invalid_origins(origin):
 spec=importlib.util.spec_from_file_location('netlify_config',B.parent/'tools/configure_netlify.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 with pytest.raises(ValueError):m.rules(origin)

def test_proxy_rules_preserve_api_prefix():
 spec=importlib.util.spec_from_file_location('netlify_config',B.parent/'tools/configure_netlify.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 assert m.rules('https://backend.example.com').splitlines()[0]=='/api/*  https://backend.example.com/api/:splat  200!'

def test_deployment_startup_missing_configuration_no_fallback(tmp_path):
 env={k:v for k,v in os.environ.items()if not k.startswith('MCI_')};env['PYTHONDONTWRITEBYTECODE']='1'
 p=subprocess.run([sys.executable,'-B','-c','from cloud import create_app;create_app()'],cwd=B,env=env,capture_output=True,text=True)
 assert p.returncode!=0 and 'Explicit cloud or isolated'in p.stderr
 assert not (tmp_path/'mci_demo.db').exists()

def test_raw_database_import_has_no_default(tmp_path):
 env={k:v for k,v in os.environ.items()if not k.startswith('MCI_')}
 p=subprocess.run([sys.executable,'-B','-c','from app import database'],cwd=B,env=env,capture_output=True,text=True)
 assert p.returncode!=0 and 'no default local database'in p.stderr
 assert not (B/'mci_demo.db').exists()

def test_concurrent_initializers_never_duplicate(store):
 cmd=[sys.executable,'-B','datastore.py','init','--confirm-empty-synthetic']
 a=subprocess.Popen(cmd,cwd=B,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 b=subprocess.Popen(cmd,cwd=B,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 aa=a.communicate(timeout=30);bb=b.communicate(timeout=30)
 assert 0 in [a.returncode,b.returncode]
 with readonly(configuration())as c:
  verify(c);assert c.execute('SELECT count(*)FROM patients').fetchone()[0]==66
  assert c.execute('SELECT count(*)FROM deployment_meta').fetchone()[0]==1
  assert c.execute('SELECT count(*)FROM audit_events').fetchone()[0]==1
 assert not list(store.glob('.initializing*'))

def test_fixture_contains_no_credentials_or_sessions():
 payload=json.loads((B/'fixtures/synthetic_data.json').read_text())
 assert not payload['tables']['login_sessions']and not payload['tables']['audit_events']
 assert all('password_hash'not in u and u['email'].endswith('@demo.example.com')for u in payload['tables']['users'])
 assert len([u for u in payload['tables']['users']if u['active']])==4
