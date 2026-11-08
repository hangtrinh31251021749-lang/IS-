import os, sys, subprocess, signal
from pathlib import Path

R = Path(__file__).resolve().parents[1]
e = os.environ.copy()
e.update(
    PYTHONDONTWRITEBYTECODE='1',
    MCI_DEPLOYMENT_MODE='isolated',
    MCI_DATA_DIR=str(R / 'private/persistent'),
    MCI_DB_URL='sqlite:///' + (R / 'private/persistent/synthetic_online.db').as_posix(),
    MCI_SEED_CREDENTIALS_FILE=str(R / 'private/LOCAL_CREDENTIALS.json'),
    MCI_FRONTEND_ORIGIN='http://127.0.0.1:8095',
    MCI_ML_PREPARATION_ENABLED='false',
    PORT='8094'
)

p_api = subprocess.Popen([sys.executable, '-B', str(R / 'backend_deploy/run.py')], cwd=R / 'backend_deploy', env=e)
p_proxy = subprocess.Popen([sys.executable, '-B', str(R / 'tools/local_proxy.py')], cwd=R, env=e)

try:
    p_api.wait()
except KeyboardInterrupt:
    p_api.terminate()
    p_proxy.terminate()
