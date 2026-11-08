"""Real Chrome/portal E2E on a disposable consistent copy of the seeded demo."""
import argparse
import secrets
import asyncio
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', required=True, type=Path)
    args=parser.parse_args()
    started=time.perf_counter()
    source=ROOT/'demo_data/synthetic_demo.db'
    if len(os.environ.get('MCI_DEMO_PASSWORD','')) < 12:raise RuntimeError('Set MCI_DEMO_PASSWORD to the seeded local demo password')
    extra_password=secrets.token_urlsafe(24)
    protected=[ROOT/'fixtures/reference_only.db', ROOT/'fixtures/schema.sql', ROOT/'fixtures/reference.json']
    def hashes(): return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    before=hashes()
    with tempfile.TemporaryDirectory(prefix='mci_final_demo_e2e_') as folder:
        temporary=Path(folder); target=temporary/'test.db'
        with closing(sqlite3.connect(source.as_uri()+'?mode=ro', uri=True)) as src:
            src.execute('PRAGMA query_only=ON')
            with closing(sqlite3.connect(target)) as dest: src.backup(dest)
        os.environ['MCI_DB_URL']='sqlite:///'+target.as_posix()
        os.environ['MCI_MRI_UPLOAD_DIR']=str(temporary/'uploads')
        sys.path.insert(0,str(ROOT))
        import uvicorn
        from fastapi.responses import HTMLResponse, Response
        from fastapi import Request
        from app.main import app
        from app.database import engine
        assert Path(engine.url.database).resolve()==target.resolve()
        requests=[]
        control={'mode':'normal'}
        @app.post('/__stage13/control',include_in_schema=False)
        async def test_control(request: Request):
            control['mode']=(await request.json())['mode'];return {'mode':control['mode']}
        @app.get('/__stage13/observed',include_in_schema=False)
        def observed_requests():return requests
        @app.middleware('http')
        async def observe(request, call_next):
            path=request.url.path;mode=control['mode']
            if path.endswith('/ml-readiness'):await asyncio.sleep(.15)
            if request.method=='GET' and path=='/api/v1/admin/patient-access-grants':await asyncio.sleep(.15)
            denied=(mode=='ml-error' and path.endswith('/ml-readiness')) or (mode=='grant-read-error' and request.method=='GET' and path=='/api/v1/admin/patient-access-grants') or (mode=='grant-write-error' and request.method=='POST' and path=='/api/v1/admin/patient-access-grants') or (mode=='user-write-error' and request.method=='POST' and path=='/api/v1/users') or (mode=='cohort-error' and request.method=='GET' and path=='/api/v1/analytics/cohort-summary')
            if denied:response=Response('{"detail":"Injected Stage 13 failure"}',status_code=503,media_type='application/json')
            else:
                response=await call_next(request)
                if mode=='lost-mri-response' and request.method=='POST' and path.endswith('/mri-scans') and response.status_code==201:
                    response=Response('{"detail":"Injected lost committed MRI response"}',status_code=503,media_type='application/json')
            if request.url.path.startswith('/api/v1/'):
                requests.append({'method':request.method,'path':request.url.path,'status':response.status_code,'key':request.headers.get('Idempotency-Key')})
            return response
        @app.get('/__final/script.js', include_in_schema=False)
        def script(): return Response('window.RELEASE_DEMO_PASSWORD='+json.dumps(os.environ['MCI_DEMO_PASSWORD'])+';window.RELEASE_EXTRA_PASSWORD='+json.dumps(extra_password)+';\n'+(ROOT/'demo_support/stage13_e2e.js').read_text(encoding='utf-8'),media_type='text/javascript')
        headers=next(r.endpoint() for r in app.routes if getattr(r,'path',None)=='/portal').headers
        @app.get('/__final/portal', include_in_schema=False)
        def portal():
            page=(ROOT/'web/portal.html').read_text(encoding='utf-8')
            page=re.sub(r'<link[^>]+https://[^>]+>','',page)
            page=page.replace('</head>','<script src="/__final/script.js" defer></script></head>')
            return HTMLResponse(page.replace('</body>','<pre id="final-result">PENDING</pre></body>'),
                headers={k:v for k,v in headers.items() if k.lower() not in ('content-type','content-length')})
        listener=socket.socket(); listener.bind(('127.0.0.1',0)); port=listener.getsockname()[1]
        server=uvicorn.Server(uvicorn.Config(app,log_level='error'))
        thread=threading.Thread(target=server.run,kwargs={'sockets':[listener]},daemon=True);thread.start()
        try:
            for _ in range(200):
                if server.started: break
                time.sleep(.01)
            if not server.started: raise RuntimeError('Temporary server failed')
            result=subprocess.run([str(args.browser),'--headless','--disable-gpu','--no-first-run',
                '--disable-background-networking','--no-default-browser-check','--user-data-dir='+str(temporary/'chrome'),
                '--window-size=1366,768','--dump-dom','--virtual-time-budget=90000',f'http://127.0.0.1:{port}/__final/portal'],capture_output=True,encoding='utf-8',timeout=120)
            match=re.search(r'<pre id="final-result">(.*?)</pre>',result.stdout,re.S)
            outcome=json.loads(html.unescape(match[1])) if match and match[1]!='PENDING' else {'verdict':'BLOCKED','error':'Browser did not complete','stderr':result.stderr[-2000:]}
            with closing(sqlite3.connect(target)) as c:
                outcome['sqlite']={'integrity_check':c.execute('PRAGMA integrity_check').fetchall(),'foreign_key_check':c.execute('PRAGMA foreign_key_check').fetchall(),
                    'processing_jobs':c.execute('SELECT count(*) FROM freesurfer_dry_run_jobs').fetchone()[0],
                    'work_statuses':c.execute('SELECT DISTINCT status FROM mri_work_requests').fetchall()}
            outcome.update(executed_at_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=round(time.perf_counter()-started,3),
                requests=requests,protected_before=before,protected_after=hashes(),
                transport='real Chrome -> real portal JS -> HTTP FastAPI -> temporary SQLite backup of seeded demo',
                mocked_successes=False,source_demo_written=False)
            if before!=hashes() or any('processing-jobs' in r['path'] for r in requests): outcome['verdict']='FAIL'
            print(json.dumps(outcome,indent=2))
            return 0 if outcome['verdict']=='PASS' else 1
        finally:
            server.should_exit=True;thread.join(timeout=10);listener.close();engine.dispose()


if __name__=='__main__': raise SystemExit(main())
