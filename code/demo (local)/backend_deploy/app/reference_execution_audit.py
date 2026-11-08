"""Read-only historical evidence collection. Absence in mutable logs is not proof.

Never executes FreeSurfer, shell history, or any command found in a log.
"""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import sqlite3

EXECUTION_NOTE = (
    'Historical segmentation execution in this project is NOT VERIFIED. '
    'The legacy segmentation_run_in_this_project=false field is not historical evidence.'
)
LOG_FILES = ('recon-all.log', 'recon-all.done', 'recon-all.cmd',
             'recon-all-status.log', 'build-stamp.txt', 'lastcall.build-stamp.txt')


def test_dependency_warning_review() -> dict:
    """Identify the installed warning sources without importing pytest plugins."""
    versions, sources = {}, {}
    for package in ('pytest', 'anyio', 'starlette', 'fastapi', 'httpx'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'NOT INSTALLED'
    for package, filename in (('anyio', 'anyio/pytest_plugin.py'),
                              ('starlette', 'starlette/testclient.py'), ('pytest', '_pytest/python.py')):
        try:
            raw = Path(importlib.metadata.distribution(package).locate_file(filename)).read_bytes()
            sources[filename] = {'sha256': hashlib.sha256(raw).hexdigest()}
        except (OSError, importlib.metadata.PackageNotFoundError) as exc:
            sources[filename] = {'availability': 'NOT VERIFIED', 'error': str(exc)}
    return {'installed_versions': versions, 'httpx2_installed': importlib.util.find_spec('httpx2') is not None,
            'source_files': sources, 'warnings_suppressed': False, 'dependencies_changed': False,
            'review': [
                {'warning': 'PytestRemovedIn10Warning',
                 'cause': 'Installed AnyIO plugin imports deprecated pytest CallSpec2 compatibility alias.',
                 'disposition': 'Keep visible; dependency compatibility maintenance outside provenance scope.'},
                {'warning': 'StarletteDeprecationWarning',
                 'cause': 'Installed Starlette TestClient falls back to httpx when httpx2 is unavailable.',
                 'disposition': 'Keep visible; test the separate dependency migration before changing clients.'}]}


def history_summary(path: Path) -> dict:
    """Record file identity and relevant line classifications, not unrelated data."""
    result = {'path': str(path), 'coverage': 'mutable, incomplete command history; execution not attested'}
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return {**result, 'availability': 'NOT VERIFIED', 'error': str(exc)}
    lines = raw.decode('utf-8-sig', errors='replace').splitlines()
    matches = []
    for number, line in enumerate(lines, 1):
        if not re.search(r'recon-all|biomarker_sample_import|biomarker_parser|app\.freesurfer_worker', line):
            continue
        matches.append({'line': number, 'line_sha256': hashlib.sha256(line.encode()).hexdigest(),
                        'mentions_bert': bool(re.search(r'\bbert\b', line)),
                        'mentions_recon_all': 'recon-all' in line,
                        'has_processing_option': bool(re.search(r'(?<![\w-])-(?:all|autorecon\w*)\b', line)),
                        'mentions_version': '-version' in line,
                        'mentions_importer': 'biomarker_sample_import' in line,
                        'mentions_worker': 'app.freesurfer_worker' in line})
    return {**result, 'availability': 'READ', 'sha256': hashlib.sha256(raw).hexdigest(),
            'line_count': len(lines), 'relevant_lines': matches,
            'privacy': 'Only classifications and line digests retained; unrelated subject identifiers omitted'}


def collect_execution_history(database: Path, subject: Path, histories=()) -> dict:
    result = {
        'status': 'UNKNOWN', 'verification': 'NOT VERIFIED', 'gate': 'BLOCKED',
        'observed_at_utc': datetime.now(timezone.utc).isoformat(),
        'note': EXECUTION_NOTE,
        'reason': 'No complete, independently attested project execution history for bert is available. '
                  'Bundled upstream logs, mutable shell histories, current code and unrelated dry-run jobs '
                  'cannot establish the historical negative.',
        'source_logs': {}, 'histories': [history_summary(Path(p)) for p in histories],
        'test_dependency_warning_review': test_dependency_warning_review(),
        'database_write_performed': False,
    }
    for name in LOG_FILES:
        path = subject / 'scripts' / name
        try:
            raw = path.read_bytes()
            lines = raw.decode('utf-8', errors='replace').splitlines()
            selected = []
            for number, line in enumerate(lines, 1):
                if (name in ('recon-all.done', 'build-stamp.txt', 'lastcall.build-stamp.txt')
                        or re.search(r'^(Started at|Ended +at|recon-all -s bert finished|HOST |START_TIME |END_TIME |SUBJECT |VERSION |CMDPATH |CMDARGS )', line)
                        or (number < 20 and ('SUBJECTS_DIR' in line or 'sulc.nmr.mgh.harvard.edu' in line))):
                    selected.append({'line': number, 'text': line})
            result['source_logs'][name] = {
                'availability': 'READ', 'relative_path': 'scripts/' + name,
                'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                'mtime_utc': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                'selected_lines': selected,
                'scope': 'Bundled source history, not an independently attested local project execution log'}
        except OSError as exc:
            result['source_logs'][name] = {'availability': 'NOT VERIFIED', 'error': str(exc)}
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        db.row_factory = sqlite3.Row
        result['processing_jobs'] = [dict(row) for row in db.execute(
            'SELECT id,status,input_readiness,summary,checks,command_preview,created_at,started_at,finished_at '
            'FROM freesurfer_dry_run_jobs ORDER BY id')]
        for row in result['processing_jobs']:
            row['checks'] = json.loads(row['checks'])
            row['command_preview'] = json.loads(row['command_preview'])
        result['relevant_audit_events'] = [dict(row) for row in db.execute(
            "SELECT id,timestamp,action,result FROM audit_events WHERE action LIKE '%FreeSurfer%' "
            "OR action LIKE '%Reference%' OR details LIKE '%bert%' ORDER BY id")]
        result['reference_import_audit_event_count'] = db.execute(
            "SELECT count(*) FROM audit_events WHERE action LIKE '%Reference%Import%' "
            "OR action LIKE '%Biomarker%Import%'").fetchone()[0]
    root = Path(__file__).resolve().parent
    result['inspected_code_sha256'] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ('biomarker_sample_import.py', 'biomarker_samples.py', 'biomarker_parser.py',
                     'models.py', 'freesurfer_worker.py', 'freesurfer_jobs.py',
                     'reference_execution_audit.py', 'reference_biomarker_audit.py')}
    return result
