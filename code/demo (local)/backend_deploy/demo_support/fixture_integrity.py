"""Read-only integrity helpers for the sanitized distribution fixture."""
import base64,hashlib,json,re,sqlite3
from pathlib import Path
GRANT = 'patient_access_grants'
TARGET_SQL = "CREATE TABLE patient_access_grants (\nid INTEGER NOT NULL,\npatient_id VARCHAR(9) NOT NULL,\nclinician_id INTEGER NOT NULL,\nstatus VARCHAR(16) NOT NULL,\nauthorized_by_id INTEGER NOT NULL,\nauthorized_at DATETIME NOT NULL,\nrevoked_by_id INTEGER,\nrevoked_at DATETIME,\nreason VARCHAR(500) NOT NULL,\nPRIMARY KEY (id),\nCONSTRAINT ck_patient_grant_status CHECK (status IN ('Active','Revoked')),\nCONSTRAINT ck_patient_grant_revocation CHECK ((status = 'Active' AND revoked_by_id IS NULL AND revoked_at IS NULL) OR (status = 'Revoked' AND revoked_by_id IS NOT NULL AND revoked_at IS NOT NULL)),\nFOREIGN KEY(patient_id) REFERENCES patients (id),\nFOREIGN KEY(clinician_id) REFERENCES users (id),\nFOREIGN KEY(authorized_by_id) REFERENCES users (id),\nFOREIGN KEY(revoked_by_id) REFERENCES users (id)\n)"
INDEX_SQL = {'ix_patient_access_grants_clinician_id': 'CREATE INDEX ix_patient_access_grants_clinician_id ON patient_access_grants (clinician_id)', 'ix_patient_access_grants_patient_id': 'CREATE INDEX ix_patient_access_grants_patient_id ON patient_access_grants (patient_id)', 'uq_active_patient_clinician_grant': "CREATE UNIQUE INDEX uq_active_patient_clinician_grant ON patient_access_grants (patient_id, clinician_id) WHERE status = 'Active'"}
class MigrationError(RuntimeError): pass
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(sql):
    return re.sub(r'\s+', '', sql or '').casefold()


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def connect(path, *, readonly=False, immutable=False):
    uri = Path(path).resolve().as_uri() + ('?mode=ro' if readonly else '?mode=rw')
    if immutable:
        uri += '&immutable=1'
    connection = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0.2)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA foreign_keys=ON')
    return connection


def snapshot(connection):
    schema = [dict(r) for r in connection.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name")]
    tables = {}
    for item in schema:
        if item['type'] != 'table':
            continue
        name = item['name']
        rows = []
        for row in connection.execute('SELECT * FROM ' + quote(name)):
            values = {k:({'sqlite_blob_base64':base64.b64encode(v).decode()} if isinstance(v, bytes) else v)
                      for k,v in dict(row).items()}
            rows.append(json.dumps(values, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False))
        tables[name] = {
            'rows': len(rows),
            'content_sha256': hashlib.sha256('\n'.join(sorted(rows)).encode()).hexdigest(),
            'columns': [dict(r) for r in connection.execute('PRAGMA table_info(' + quote(name) + ')')],
            'foreign_keys': [dict(r) for r in connection.execute('PRAGMA foreign_key_list(' + quote(name) + ')')],
            'indexes': sorted([{k:v for k,v in dict(r).items() if k!='seq'} for r in connection.execute('PRAGMA index_list(' + quote(name) + ')')], key=lambda r:r['name']),
        }
    return {'schema':schema, 'tables':tables,
            'integrity_check':[r[0] for r in connection.execute('PRAGMA integrity_check')],
            'foreign_key_check':[list(r) for r in connection.execute('PRAGMA foreign_key_check')],
            'user_version':connection.execute('PRAGMA user_version').fetchone()[0]}


def healthy(state):
    if state['integrity_check'] != ['ok'] or state['foreign_key_check']:
        raise MigrationError('Integrity or foreign-key check failed')


def require_schema(state, expected):
    sql = next((o['sql'] for o in state['schema'] if o['type']=='table' and o['name']==GRANT), None)
    if normalized(sql) != normalized(expected):
        raise MigrationError('Grant table differs from the exact supported schema')
    indexes = {o['name']:o['sql'] for o in state['schema'] if o['type']=='index' and o['tbl_name']==GRANT}
    if any(normalized(indexes.get(k)) != normalized(v) for k,v in INDEX_SQL.items()):
        raise MigrationError('Required grant index definition differs')
