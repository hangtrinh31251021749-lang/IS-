"""Demo safeguards on isolated copies; never starts or modifies the active service."""
import json
import os
from pathlib import Path
import shutil
import sqlite3

import pytest
from demo_support import distribution as demo


@pytest.fixture
def isolated(tmp_path):
    folder = tmp_path/'fixtures'
    folder.mkdir(parents=True)
    shutil.copyfile(demo.ROOT/'fixtures/reference_only.db', folder/'reference_only.db')
    return tmp_path


def test_copy_preserves_all_rows_and_never_overwrites(isolated):
    receipt = demo.prepare(isolated)
    target = demo.target_path(isolated)
    assert receipt['initial_copy_sha256'] == demo.FIXTURE_SHA
    assert len(receipt['initial_state']['tables']) == 16
    assert receipt['initial_state']['tables']['patient_access_grants']['rows'] == 0
    before = target.stat().st_mtime_ns
    assert demo.prepare(isolated) == receipt
    assert target.stat().st_mtime_ns == before
    assert demo.inspect(target) == receipt['initial_state']


def test_unowned_existing_database_is_rejected(isolated):
    target = demo.target_path(isolated)
    target.parent.mkdir()
    target.write_bytes(b'do not overwrite')
    with pytest.raises(RuntimeError, match='Unowned'):
        demo.prepare(isolated)
    assert target.read_bytes() == b'do not overwrite'


def test_candidate_drift_is_rejected_before_any_copy(isolated):
    p = isolated/'fixtures/reference_only.db'
    with p.open('ab') as f: f.write(b'drift')
    with pytest.raises(RuntimeError, match='identity/hash'):
        demo.prepare(isolated)
    assert not demo.target_path(isolated).exists()


def test_config_requires_exact_explicit_demo_url(isolated, monkeypatch):
    demo.prepare(isolated)
    target = demo.target_path(isolated)
    for url in ('sqlite:///./mci_demo.db', 'sqlite:///'+str(target.parent/'wrong.db')):
        monkeypatch.setenv('MCI_DB_URL', url)
        with pytest.raises(RuntimeError, match='explicitly equal'):
            demo.configure(isolated, require_environment=True)
    expected = 'sqlite:///'+target.as_posix()
    monkeypatch.setenv('MCI_DB_URL', expected)
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', 'unused')
    actual, _ = demo.configure(isolated, require_environment=True)
    assert actual == target
    assert os.environ['MCI_MRI_UPLOAD_DIR'] == str(target.parent/'uploads')


def test_missing_or_mismatched_receipt_fails_closed(isolated):
    with pytest.raises(RuntimeError, match='prepare first'):
        demo.configure(isolated)
    demo.prepare(isolated)
    receipt = demo.target_path(isolated).parent/'PREPARATION.json'
    data = json.loads(receipt.read_text())
    data['target'] = str(isolated/'mci_demo.db')
    receipt.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match='identity receipt'):
        demo.configure(isolated)


def test_missing_grant_schema_rejected(isolated):
    demo.prepare(isolated)
    target = demo.target_path(isolated)
    with sqlite3.connect(target) as c:
        c.execute('DROP TABLE patient_access_grants')
    with pytest.raises(RuntimeError, match='Grant table differs'):
        demo.inspect(target)


def test_linked_demo_target_rejected(isolated):
    demo.prepare(isolated)
    target = demo.target_path(isolated)
    os.link(target, target.parent/'another.db')
    with pytest.raises(RuntimeError, match='links are forbidden'):
        demo.target_path(isolated)


def test_template_has_no_auth_or_workflow_data():
    state=demo.inspect(demo.ROOT/'fixtures/reference_only.db')
    assert all(v['rows']==(1 if k=='freesurfer_reference_biomarkers' else 0) for k,v in state['tables'].items())
