"""Explicit offline rebuild of the reference-only fixture; refuses existing files."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demo_support import fixture_integrity as guard

def main():
    folder=ROOT/'fixtures';target=folder/'reference_only.db'
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name,key in [('schema.sql','schema_sha256'),('reference.json','reference_sha256')]:
        if guard.sha256(folder/name)!=manifest[key]:raise RuntimeError('Verified fixture input changed: '+name)
    if target.exists() or target.is_symlink():raise RuntimeError('Refuse to overwrite an existing fixture; rebuild only in a clean separate directory')
    with target.open('xb'):pass
    record=json.loads((folder/'reference.json').read_text(encoding='utf-8'))['record']
    if record['source_subject']!='bert' or record['clinical_use']:raise RuntimeError('Invalid reference attribution')
    with closing(sqlite3.connect(target)) as c:
        c.row_factory=sqlite3.Row
        c.execute('PRAGMA foreign_keys=ON')
        c.executescript((folder/'schema.sql').read_text(encoding='utf-8'))
        row={k:json.dumps(v) if k in ('source_stats_provenance','biomarkers','warnings') else v for k,v in record.items()}
        c.execute('INSERT INTO freesurfer_reference_biomarkers ('+','.join(row)+') VALUES ('+','.join('?' for _ in row)+')',list(row.values()))
        c.commit();c.execute('VACUUM')
        state=guard.snapshot(c);guard.healthy(state);guard.require_schema(state,guard.TARGET_SQL)
        if len(state['tables'])!=16 or any(v['rows']!=(1 if k=='freesurfer_reference_biomarkers' else 0) for k,v in state['tables'].items()):raise RuntimeError('Fixture must contain no authorization or workflow records')
    manifest['fixture_sha256']=guard.sha256(target)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'BUILT_REFERENCE_ONLY_FIXTURE','sha256':manifest['fixture_sha256'],'auth_and_workflow_rows':0}))
if __name__=='__main__':main()
