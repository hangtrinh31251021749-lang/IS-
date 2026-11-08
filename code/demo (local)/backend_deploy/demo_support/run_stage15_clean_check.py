"""Fresh synthetic initialization and real browser validation; no fixed credentials."""
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import socket
import urllib.request
import urllib.error
import sqlite3

root=Path(__file__).resolve().parents[1]
target=Path(tempfile.mkdtemp(prefix='mci_stage15_clean_'))/'workspace'
shutil.copytree(root,target,ignore=shutil.ignore_patterns('demo_data','__pycache__','.pytest_cache','*_evidence.json','pytest_full.txt'))
env=os.environ.copy()
env['MCI_DEMO_PASSWORD']=secrets.token_urlsafe(24)
env.pop('MCI_DB_URL',None)
env.pop('MCI_ML_PREPARATION_ENABLED',None)
started=time.perf_counter()
seed=subprocess.run([sys.executable,'demo_support/distribution.py','seed'],cwd=target,env=env,capture_output=True,text=True)
if seed.returncode:raise RuntimeError(seed.stderr+seed.stdout)
result=subprocess.run([sys.executable,'demo_support/run_stage13_e2e.py','--browser',r'C:\Program Files\Google\Chrome\Application\chrome.exe'],cwd=target,env=env,capture_output=True,text=True)
out=root/'browser_clean_evidence.json'
out.write_text(result.stdout,encoding='utf-8')
try:
    data=json.loads(result.stdout)
except ValueError:
    raise RuntimeError(result.stderr[-3000:]+result.stdout[-1000:])
data.update(clean_workspace=str(target),clean_initialization=json.loads(seed.stdout),total_seconds=round(time.perf_counter()-started,3))
if result.returncode==0:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    env['MCI_DB_URL']='sqlite:///'+(target/'demo_data/synthetic_demo.db').resolve().as_posix()
    env['MCI_MRI_UPLOAD_DIR']=str(target/'demo_data/uploads')
    log=target/'serve_test.log'
    with log.open('w') as output:
        process=subprocess.Popen([sys.executable,'demo_support/distribution.py','serve','--port',str(port)],cwd=target,env=env,stdout=output,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        checks=[]
        def http(path,method='GET',body=None,token=None):
            headers={'Content-Type':'application/json'}
            if token:headers['Authorization']='Bearer '+token
            req=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=json.dumps(body).encode() if body is not None else None,headers=headers,method=method)
            try:
                with urllib.request.urlopen(req,timeout=5) as response:
                    raw=response.read();return response.status,json.loads(raw) if raw else None
            except urllib.error.HTTPError as error:return error.code,json.loads(error.read())
        def check(ok,label):
            if not ok:raise RuntimeError(label)
            checks.append(label)
        try:
            for _ in range(200):
                if process.poll() is not None:raise RuntimeError(log.read_text())
                try:
                    status,info=http('/demo-info')
                    if status==200:break
                except OSError:pass
                time.sleep(.05)
            else:raise RuntimeError('New wrapper server failed to start')
            check(Path(info['database']).resolve()==(target/'demo_data/synthetic_demo.db').resolve(),'Active database is the fresh clean-test copy')
            check(info['inference_enabled'] is False,'Wrapper reports inference disabled')
            tokens={}
            for role in ('administrator','clinical_staff','neurologist','data_analyst'):
                status,auth=http('/api/v1/auth/login','POST',{'email':role+'@demo.example.com','password':env['MCI_DEMO_PASSWORD']})
                check(status==200,'HTTP login '+role);tokens[role]=auth['access_token']
            scenario=data['clean_initialization']['scenario']
            status,versions=http('/api/v1/assessments/'+scenario['assessment_id']+'/versions',token=tokens['clinical_staff'])
            check(status==200 and len(versions)==1,'Saved version retrieved from clean seeded SQLite')
            path='/api/v1/patients/MCI-09001/ml-readiness?assessment_version_id='+str(versions[0]['id'])
            status,readiness=http(path,token=tokens['clinical_staff'])
            check(status==200 and readiness['status']=='MODEL_NOT_READY' and readiness['inference_enabled'] is False,'Default-disabled readiness through actual persistent launcher')
            check(http(path.replace('MCI-09001','MCI-09002'),token=tokens['clinical_staff'])[0]==403,'Patient-level denial through launcher')
            check(http('/api/v1/predict','POST',{},tokens['neurologist'])[0]==403,'Wrapper rejects prediction write without inference')
            check(http('/api/v1/mri-scans/no-exam/processing-jobs','POST',{},tokens['clinical_staff'])[0]==403,'Wrapper rejects processing write')
            for role,token in tokens.items():check(http('/api/v1/auth/logout','POST',token=token)[0]==204,'Logout '+role)
            with sqlite3.connect(target/'demo_data/synthetic_demo.db') as conn:
                check(conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Post-smoke SQLite integrity')
                check(conn.execute('PRAGMA foreign_key_check').fetchall()==[],'Post-smoke foreign keys')
                check(conn.execute('SELECT COUNT(*) FROM freesurfer_dry_run_jobs').fetchone()[0]==0,'No processing jobs created')
                check(not conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%predict%'").fetchall(),'No prediction tables or records introduced')
            data['launcher_http']={'verdict':'PASS','checks':checks,'port':port,'database':str(target/'demo_data/synthetic_demo.db'),'stopped_own_test_process_only':True}
        finally:
            process.terminate();process.wait(timeout=15)
out.write_text(json.dumps(data,indent=2),encoding='utf-8')
print(json.dumps({'verdict':data.get('verdict'),'checks':len(data.get('checks',[])),'error':data.get('error'),'evidence':str(out),'seconds':data['total_seconds']}))
raise SystemExit(result.returncode)
