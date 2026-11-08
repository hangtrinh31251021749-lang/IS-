"""Sanitized distribution only. Explicit independent setup; never migrates existing databases or controls other services."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo_support import fixture_integrity as r3

FIXTURE_SHA = json.loads((ROOT/'fixtures/manifest.json').read_text(encoding='utf-8'))['fixture_sha256']
PASSWORD = os.environ.get('MCI_DEMO_PASSWORD', '')
ROLES = ('administrator', 'clinical_staff', 'neurologist', 'data_analyst')
PATIENT = 'MCI-09001'
DENIED_PATIENT = 'MCI-09002'
MARKER = 'ONE_DAY_SYNTHETIC_DEMO_V1'


def target_path(root=ROOT):
    root = Path(root).resolve()
    target = root/'demo_data'/'synthetic_demo.db'
    if target.resolve() != target or any(p.is_symlink() for p in (target, target.parent)):
        raise RuntimeError('Demo path must be an ordinary local file at the fixed demo path')
    if target.exists() and (not target.is_file() or target.stat().st_nlink != 1):
        raise RuntimeError('Demo database links are forbidden')
    return target


def inspect(path):
    if any(Path(str(path)+s).exists() for s in ('-wal', '-shm', '-journal')):
        raise RuntimeError('Database is busy or has sidecars; do not inspect as immutable')
    with closing(r3.connect(path, readonly=True, immutable=True)) as c:
        state = r3.snapshot(c)
        r3.healthy(state)
        r3.require_schema(state, r3.TARGET_SQL)
        if len(state['tables']) != 16 or 'schema_migrations' in state['tables']:
            raise RuntimeError('Unexpected distribution schema; no historical migration ledger is distributed')
    return state


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def prepare(root=ROOT):
    root = Path(root).resolve()
    target = target_path(root)
    receipt = target.parent/'PREPARATION.json'
    source = root/'fixtures/reference_only.db'
    if source.is_symlink() or source.stat().st_nlink != 1 or r3.sha256(source) != FIXTURE_SHA:
        raise RuntimeError('Tested distribution fixture identity/hash mismatch')
    original_state = inspect(source)
    if any(v['rows'] != (1 if k == 'freesurfer_reference_biomarkers' else 0) for k,v in original_state['tables'].items()):
        raise RuntimeError('Distribution template must contain only one reference row and no accounts or sessions')
    if target.exists():
        if not receipt.exists():
            raise RuntimeError('Unowned demo database: refuse to overwrite/adopt')
        existing = json.loads(receipt.read_text(encoding='utf-8'))
        if existing.get('marker') != MARKER or existing.get('target') != str(target) or existing.get('fixture_sha256') != FIXTURE_SHA:
            raise RuntimeError('Demo ownership receipt mismatch')
        inspect(target)
        return existing
    if receipt.exists():
        raise RuntimeError('Receipt exists but database is missing; investigate, do not reset')
    target.parent.mkdir(exist_ok=True)
    # Exclusive, independent byte copy. Candidate is pinned, offline and sidecar-free.
    with target.open('xb') as stream:
        stream.write(source.read_bytes())
        stream.flush()
        os.fsync(stream.fileno())
    if r3.sha256(target) != FIXTURE_SHA or inspect(target) != original_state:
        raise RuntimeError('Copy verification failed; preserve evidence and stop')
    data = {'marker': MARKER, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'target': str(target), 'fixture_sha256': FIXTURE_SHA,
            'initial_copy_sha256': r3.sha256(target), 'initial_state': original_state,
            'template_logical_state_matches': True, 'seed_complete': False}
    save(receipt, data)
    return data


def configure(root=ROOT, *, require_environment=False):
    target = target_path(root)
    receipt = target.parent/'PREPARATION.json'
    if not target.exists() or not receipt.exists():
        raise RuntimeError('Run explicit prepare first; no schema creation is available')
    info = json.loads(receipt.read_text(encoding='utf-8'))
    if info.get('marker') != MARKER or info.get('target') != str(target):
        raise RuntimeError('Demo identity receipt mismatch')
    url = 'sqlite:///'+target.as_posix()
    if require_environment and os.environ.get('MCI_DB_URL') != url:
        raise RuntimeError('MCI_DB_URL must explicitly equal '+url)
    os.environ['MCI_DB_URL'] = url
    os.environ['MCI_MRI_UPLOAD_DIR'] = str(target.parent/'uploads')
    inspect(target)
    return target, info


def seed():
    if len(PASSWORD) < 12:
        raise RuntimeError('Set MCI_DEMO_PASSWORD to a demo-only password of at least 12 characters before seed')
    prepare()
    target, info = configure()
    if info['seed_complete']:
        return {'status': 'ALREADY_SEEDED', 'target': str(target), 'scenario': info['scenario']}
    # Import only AFTER the explicit isolated URL is set. Bootstrap creates users only;
    # app.bootstrap is unsuitable here because it calls metadata.create_all.
    from sqlalchemy import select
    from app.database import SessionLocal, engine
    from app.main import app
    from app.models import User
    from app.security import hash_password, verify_password
    from fastapi.testclient import TestClient
    assert Path(engine.url.database).resolve() == target
    with SessionLocal.begin() as db:
        for role in ROLES:
            email = role+'@demo.example.com'
            user = db.scalar(select(User).where(User.email == email))
            if user is None:
                db.add(User(email=email, display_name='SYNTHETIC DEMO '+role,
                            role=role, password_hash=hash_password(PASSWORD)))
            elif user.role != role or not user.active or not verify_password(PASSWORD, user.password_hash):
                raise RuntimeError('Conflicting demo user; no credential reset is permitted')
    requests = []
    with TestClient(app) as client:
        tokens = {}
        def api(role, method, path, body=None, statuses=(200,)):
            response = client.request(method, '/api/v1'+path, json=body,
                headers={'Authorization': 'Bearer '+tokens[role]} if role in tokens else {})
            requests.append({'role': role, 'method': method, 'path': path, 'status': response.status_code})
            if response.status_code not in statuses:
                raise RuntimeError(str(requests[-1])+': '+response.text)
            return response.json() if response.status_code != 204 else None
        for role in ROLES:
            tokens[role] = api(None, 'POST', '/auth/login',
                {'email': role+'@demo.example.com', 'password': PASSWORD})['access_token']
        users = api('administrator', 'GET', '/users')
        ids = {u['role']: u['id'] for u in users if u['email'].endswith('@demo.example.com')}
        # POST/409 is safe for fixed patient identities; never edits an existing record.
        for pid in (PATIENT, DENIED_PATIENT):
            api('clinical_staff', 'POST', '/patients', {'id': pid, 'age': 70,
                'sex': 'Female', 'language': 'Vietnamese',
                'notes': MARKER+'; fictional teaching fixture, no diagnosis'}, statuses=(201,409))
        grants = api('administrator', 'GET', '/admin/patient-access-grants')
        for role in ('clinical_staff', 'neurologist'):
            if not any(g['patient_id'] == PATIENT and g['clinician_id'] == ids[role] and g['status'] == 'Active' for g in grants):
                api('administrator', 'POST', '/admin/patient-access-grants',
                    {'patient_id': PATIENT, 'clinician_id': ids[role],
                     'reason': 'Explicit user-authorized synthetic demo fixture grant'}, statuses=(201,))
        for role in ('clinical_staff', 'neurologist'):
            api(role, 'GET', '/patients/'+DENIED_PATIENT, statuses=(403,))
        assessments = api('clinical_staff', 'GET', '/patients/'+PATIENT+'/assessments')
        matches = [a for a in assessments if a['notes'] == MARKER]
        if len(matches) > 1: raise RuntimeError('Duplicate seed assessments; investigate')
        assessment = matches[0] if matches else api('clinical_staff', 'POST', '/patients/'+PATIENT+'/assessments',
            {'date': '2026-11-03', 'type': 'Cognitive battery',
             'values': {'MMSE': {'v': 27}, 'MOCA': {'v': 24}},
             'classification': 'Unknown', 'notes': MARKER}, statuses=(201,))
        if assessment['status'] == 'Draft':
            api('clinical_staff', 'POST', '/assessments/'+assessment['id']+'/save')
        exams = api('clinical_staff', 'GET', '/patients/'+PATIENT+'/mri-scans')
        matches = [x for x in exams if x['file_name'] == 'SYNTHETIC_DEMO_METADATA_ONLY.nii.gz']
        if len(matches) > 1: raise RuntimeError('Duplicate seed MRI metadata; investigate')
        exam = matches[0] if matches else api('clinical_staff', 'POST', '/patients/'+PATIENT+'/mri-scans',
            {'acquisition_date': '2026-11-03', 'sequence': 'T1w',
             'file_name': 'SYNTHETIC_DEMO_METADATA_ONLY.nii.gz', 'file_size_bytes': 8192,
             'notes': 'Synthetic metadata only. Binary unavailable; validated T1w source is a processing prerequisite. No segmentation.'}, statuses=(201,))
        history = api('neurologist', 'GET', '/mri-scans/'+exam['id']+'/metadata-reviews')
        if not history:
            api('neurologist', 'POST', '/mri-scans/'+exam['id']+'/metadata-reviews',
                {'decision': 'Needs Correction', 'notes': 'Synthetic metadata review: source binary is unavailable; no image interpretation.',
                 'expected_review_id': None}, statuses=(201,))
        for role in ROLES: api(role, 'POST', '/auth/logout', statuses=(204,))
    engine.dispose()
    after = inspect(target)
    info.update(seed_complete=True, seeded_at_utc=datetime.now(timezone.utc).isoformat(),
        scenario={'patient': PATIENT, 'denied_patient': DENIED_PATIENT,
                  'assessment_id': assessment['id'], 'mri_exam_id': exam['id'], 'user_ids': ids},
        seed_api_requests=requests, seeded_sha256=r3.sha256(target),
        seeded_state=after)
    save(target.parent/'PREPARATION.json', info)
    return {'status': 'SEEDED', 'target': str(target), 'scenario': info['scenario']}


def serve(port):
    target, info = configure(require_environment=True)
    if not info['seed_complete']: raise RuntimeError('Run explicit seed before serving')
    if port < 1024 or port in (8000,8001,8010,8030,8040): raise RuntimeError('Use a separate demo port, e.g. 8050')
    from app.database import engine
    from app.main import app
    from fastapi.responses import JSONResponse
    import uvicorn
    assert Path(engine.url.database).resolve() == target
    @app.middleware('http')
    async def demo_boundary(request, call_next):
        if request.method != 'GET' and ('processing-jobs' in request.url.path or 'predict' in request.url.path):
            return JSONResponse({'detail': 'Execution and inference disabled in the synthetic demo'}, status_code=403)
        return await call_next(request)
    @app.get('/demo-info', include_in_schema=False)
    def demo_info():
        return {'scope': MARKER, 'database': str(target), 'MCI_DB_URL': os.environ['MCI_DB_URL'],
                'synthetic_only': True, 'inference_enabled': False,
                'bert_execution_status': 'UNKNOWN / NOT VERIFIED'}
    print(json.dumps({'demo_url': 'http://127.0.0.1:'+str(port)+'/portal', 'database': str(target)}), flush=True)
    uvicorn.run(app, host='127.0.0.1', port=port, reload=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','seed','serve','verify'))
    parser.add_argument('--port', type=int, default=8050)
    args = parser.parse_args()
    if args.action == 'serve': serve(args.port)
    elif args.action == 'seed': print(json.dumps(seed(), indent=2))
    elif args.action == 'prepare': print(json.dumps({'target': prepare()['target'], 'status': 'PREPARED'}))
    else:
        target, info = configure(require_environment=True)
        print(json.dumps({'database': str(target), 'integrity': 'ok', 'seed_complete': info['seed_complete'], 'sha256': r3.sha256(target)}))


if __name__ == '__main__': main()
