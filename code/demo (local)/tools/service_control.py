"""Stage 19 Service Control - Independent runner for ports 8100 (API) and 8101 (Proxy).
Supports standard library socket fallback if psutil is unavailable.
"""
from pathlib import Path
import os
import sys
import subprocess
import json
import time
import urllib.request
import socket

# Ensure we use Python 3.11 if current interpreter lacks required packages
PY311 = Path(r"C:\Users\NHU QUYNH\AppData\Local\Programs\Python\Python311\python.exe")
PYTHON_EXE = str(PY311) if PY311.exists() else sys.executable

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

R = Path(__file__).resolve().parents[1]
PID_FILE = R / 'private' / 'PROCESSES.json'

def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def env():
    e = os.environ.copy()
    e.update(
        PYTHONDONTWRITEBYTECODE='1',
        MCI_DEPLOYMENT_MODE='isolated',
        MCI_DATA_DIR=str(R / 'private' / 'persistent'),
        MCI_DB_URL='sqlite:///' + (R / 'private' / 'persistent' / 'synthetic_online.db').as_posix(),
        MCI_SEED_CREDENTIALS_FILE=str(R / 'private' / 'LOCAL_CREDENTIALS.json'),
        MCI_FRONTEND_ORIGIN='http://127.0.0.1:8101',
        MCI_MRI_UPLOAD_DIR=str(R / 'private' / 'mri_uploads'),
        MCI_ML_PREPARATION_ENABLED='false',
        MCI_ML_INFERENCE_ENABLED='true',
        PORT='8100'
    )
    return e

def records():
    if PID_FILE.exists():
        try:
            return json.loads(PID_FILE.read_text(encoding='utf-8'))
        except Exception:
            return {}
    return {}

def start(kind, cwd=None):
    ports = {'api': 8100, 'proxy': 8101}
    port = ports[kind]
    
    if is_port_in_use(port):
        return {'status': 'already_running', 'port': port}

    cwd = Path(cwd or (R / 'backend_deploy' if kind == 'api' else R))
    script = cwd / 'run.py' if kind == 'api' else R / 'tools' / 'local_proxy.py'
    
    log_dir = R / 'evidence'
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir / f'SERVICE_{kind}.txt').open('ab')
    
    creation_flags = 0
    if os.name == 'nt':
        creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS

    p = subprocess.Popen(
        [PYTHON_EXE, '-B', str(script)],
        cwd=str(cwd),
        env=env(),
        stdout=log,
        stderr=log,
        creationflags=creation_flags
    )
    
    old = records()
    create_time = psutil.Process(p.pid).create_time() if HAS_PSUTIL else time.time()
    old[kind] = {
        'pid': p.pid,
        'created': create_time,
        'cwd': str(cwd),
        'script': str(script),
        'port': port
    }
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(json.dumps(old, indent=2), encoding='utf-8')
    
    endpoint = f"http://127.0.0.1:{port}" + ('/readyz' if kind == 'api' else '/')
    for _ in range(60):
        try:
            with urllib.request.urlopen(endpoint, timeout=1) as r:
                if r.status == 200:
                    return old[kind]
        except Exception:
            time.sleep(0.2)
        if p.poll() is not None:
            raise RuntimeError(f"Service {kind} exited unexpectedly with code {p.returncode}")
    raise RuntimeError(f"Service {kind} readiness timeout on port {port}")

def stop():
    rec = records()
    for kind, info in rec.items():
        pid = info.get('pid')
        if pid:
            try:
                if HAS_PSUTIL and psutil.pid_exists(pid):
                    proc = psutil.Process(pid)
                    proc.terminate()
                else:
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/F', '/PID', str(pid)], capture_output=True)
            except Exception:
                pass
    if PID_FILE.exists():
        PID_FILE.unlink(missing_ok=True)

if __name__ == '__main__':
    action = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if action == 'start':
        print(start('api'))
        print(start('proxy'))
    elif action == 'stop':
        stop()
        print('Stopped Stage 19 services.')
    elif action == 'status':
        print({
            'api_8100_listening': is_port_in_use(8100),
            'proxy_8101_listening': is_port_in_use(8101)
        })
