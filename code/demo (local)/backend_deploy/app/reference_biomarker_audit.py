"""Read-only Stage 06.4.5 evidence collector; never initializes the application DB.

python -m app.reference_biomarker_audit --database mci_demo.db --subject-dir <bert>
Exit 0: all collected gates pass; 1: failure; 2: unavailable evidence/BLOCKED.
Import/RBAC/browser/regression gates require the separately documented tests.
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from .biomarker_parser import PARSER_VERSION, extract_biomarkers
from .reference_execution_audit import collect_execution_history

FILES = ('aseg.stats', 'lh.aparc.stats', 'rh.aparc.stats')


def collect(database: Path, subject: Path, histories=()) -> dict:
    database = database.resolve(strict=True)
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    result = {'stage': '06.4.5', 'audited_at_utc': datetime.now(timezone.utc).isoformat(),
              'database': str(database), 'database_sha256_before': before, 'gates': {}}
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute('SELECT * FROM freesurfer_reference_biomarkers')]
        for row in rows:
            for field in ('biomarkers', 'warnings', 'source_stats_provenance'):
                row[field] = json.loads(row[field])
        result['records'] = rows
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        # Quote identifiers from SQLite metadata, never interpolate arbitrary SQL.
        quote = lambda name: '"' + name.replace('"', '""') + '"'
        fks = {name: [dict(r) for r in db.execute('PRAGMA foreign_key_list(' + quote(name) + ')')]
               for name in tables}
        result['reference_schema'] = db.execute(
            "SELECT sql FROM sqlite_master WHERE name='freesurfer_reference_biomarkers'").fetchone()[0]
        result['foreign_keys'] = fks
        result['integrity_check'] = [r[0] for r in db.execute('PRAGMA integrity_check')]
        result['foreign_key_check'] = [tuple(r) for r in db.execute('PRAGMA foreign_key_check')]
        columns = [r['name'] for r in db.execute('PRAGMA table_info(freesurfer_reference_biomarkers)')]
    if len(rows) != 1:
        raise ValueError(f'Expected exactly one reference record, found {len(rows)}')
    row = rows[0]
    isolated = (not {'patient_id', 'mri_exam_id'} & set(columns)
                and not fks['freesurfer_reference_biomarkers']
                and not any(f['table'] == 'freesurfer_reference_biomarkers'
                            for refs in fks.values() for f in refs)
                and row['clinical_use'] == 0)
    result['gates']['isolation'] = 'PASS' if isolated else 'FAIL'
    result['isolation_contract'] = {
        'patient_id': 'absent column; API emits null', 'mri_exam_id': 'absent column; API emits null',
        'segmentation_run_in_this_project': 'not persisted; API constant false, not an execution log'}
    result['segmentation_execution'] = collect_execution_history(database, subject, histories)
    result['gates']['historical_segmentation_execution'] = result['segmentation_execution']['gate']
    result['verdict'] = 'BLOCKED'
    try:
        originals = {}
        source_tables = {}
        source_measures = {}
        for name in FILES:
            path = subject / 'stats' / name
            raw = path.read_bytes()  # Independent of parser hashing.
            text = raw.decode('utf-8')
            headers = next(line.split()[2:] for line in text.splitlines() if line.startswith('# ColHeaders '))
            source_tables[name] = [dict(zip(headers, line.split())) for line in text.splitlines()
                                   if line.strip() and not line.startswith('#')]
            source_measures[name] = {}
            column_names, column_units = {}, {}
            for line in text.splitlines():
                if line.startswith('# Measure '):
                    parts = [p.strip() for p in line[len('# Measure '):].split(',')]
                    source_measures[name][parts[1]] = {'value': parts[-2], 'unit': parts[-1]}
                match = re.match(r'#\s+TableCol\s+(\d+)\s+(ColHeader|Units)\s+(\S+)', line)
                if match:
                    (column_names if match[2] == 'ColHeader' else column_units)[match[1]] = match[3]
            originals[name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                               'column_units': {column_names[i]: unit for i, unit in column_units.items() if i in column_names},
                               'mtime_utc': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                               'metadata_headers': [line for line in text.splitlines()
                                   if line.startswith(('# subjectname', '# generating_program', '# cvs_version',
                                                       '# CreationTime', '# anatomy_type', '# Measure', '# TableCol'))]}
        result['original_files'] = originals
        fingerprint = hashlib.sha256(json.dumps({n: originals[n]['sha256'] for n in FILES},
                                    sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest()
        parsed = extract_biomarkers(subject)
        result['reparsed'] = parsed
        result['independent_fingerprint'] = fingerprint
        timestamp = datetime.fromisoformat(row['imported_at'])
        provenance_ok = (subject.name == 'bert' and row['source_subject'] == 'bert'
                         and row['source_type'] == 'freesurfer_bundled_sample'
                         and row['parser_version'] == PARSER_VERSION
                         and row['warnings'] == parsed['warnings']
                         and timestamp.replace(tzinfo=timezone.utc) <= datetime.now(timezone.utc)
                         and fingerprint == row['source_stats_fingerprint']
                         and row['source_stats_provenance'] == parsed['provenance']
                         and all(originals[n]['sha256'] == row['source_stats_provenance'][n]['sha256'] for n in FILES))
        result['gates']['provenance'] = 'PASS' if provenance_ok else 'FAIL'
        b = row['biomarkers']
        # Separate simple extraction for the audit: no parser helpers or offsets.
        def cell(filename, structure, column):
            return next(r[column] for r in source_tables[filename] if r['StructName'] == structure)
        independent = {}
        for side, prefix in (('left', 'Left'), ('right', 'Right')):
            independent[f'{side}_hippocampus_volume_mm3'] = cell('aseg.stats', prefix + '-Hippocampus', 'Volume_mm3')
            independent[f'{side}_lateral_ventricle_volume_mm3'] = cell('aseg.stats', prefix + '-Lateral-Ventricle', 'Volume_mm3')
            hemisphere = 'lh' if side == 'left' else 'rh'
            filename = hemisphere + '.aparc.stats'
            independent[f'{side}_cortex_mean_thickness_mm'] = source_measures[filename]['MeanThickness']['value']
            independent[f'{side}_entorhinal_thickness_mm'] = cell(filename, 'entorhinal', 'ThickAvg')
        independent['estimated_intracranial_volume_mm3'] = source_measures['aseg.stats']['eTIV']['value']
        independent['bilateral_hippocampus_volume_mm3'] = str(
            Decimal(independent['left_hippocampus_volume_mm3']) + Decimal(independent['right_hippocampus_volume_mm3']))
        result['independent_source_values'] = independent
        result['source_measure_units'] = {n: {k: v['unit'] for k, v in measures.items()
                                             if k in ('MeanThickness', 'eTIV')} for n, measures in source_measures.items()}
        unit_ok = (source_measures['aseg.stats']['eTIV']['unit'] == 'mm^3'
                   and all(source_measures[n]['MeanThickness']['unit'] == 'mm' for n in FILES[1:])
                   and originals['aseg.stats']['column_units'].get('Volume_mm3') == 'mm^3'
                   and all(originals[n]['column_units'].get('ThickAvg') == 'mm' for n in FILES[1:]))
        result['source_units_verified'] = unit_ok
        finite = all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in b.values())
        delta = Decimal(str(b['bilateral_hippocampus_volume_mm3'])) - (
            Decimal(str(b['left_hippocampus_volume_mm3'])) + Decimal(str(b['right_hippocampus_volume_mm3'])))
        result['bilateral_decimal_difference_mm3'] = str(delta)
        result['gates']['measurements'] = 'PASS' if (
            len(b) == 10 and finite and unit_ok and b == parsed['biomarkers'] and delta == 0
            and all(Decimal(str(b[k])) == Decimal(v) for k, v in independent.items())) else 'FAIL'
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        result['source_error'] = str(exc)
        result['gates']['provenance'] = 'BLOCKED'
        result['gates']['measurements'] = 'BLOCKED'
    result['database_sha256_after'] = hashlib.sha256(database.read_bytes()).hexdigest()
    result['database_unchanged'] = before == result['database_sha256_after']
    if not result['database_unchanged'] or 'FAIL' in result['gates'].values():
        result['verdict'] = 'FAIL'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--subject-dir', type=Path, required=True)
    parser.add_argument('--history-file', type=Path, action='append', default=[],
                        help='Explicit shell history to inspect read-only; repeatable')
    args = parser.parse_args()
    try:
        result = collect(args.database, args.subject_dir, args.history_file)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(json.dumps({'verdict': 'BLOCKED', 'error': str(exc)}, indent=2))
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['database_unchanged'] or 'FAIL' in result['gates'].values():
        return 1
    return 2 if 'BLOCKED' in result['gates'].values() else 0


if __name__ == '__main__':
    raise SystemExit(main())
