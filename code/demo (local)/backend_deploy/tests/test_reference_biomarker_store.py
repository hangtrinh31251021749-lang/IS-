from test_api import create_synthetic_patient
"""06.4.3 tests: FreeSurfer sample has provenance and NO Patient link."""
from pathlib import Path
import pytest
from sqlalchemy import inspect, text

from test_api import client, login, example_patient
from test_biomarker_parser import ASEG, APARC_L, APARC_R, bundle
from app.database import SessionLocal, engine
from app.models import FreeSurferReferenceBiomarker
from app.biomarker_samples import import_reference_subject, ReferenceImportError, checked_reference_payload


def bert_fixture(tmp_path):
    subject = tmp_path / 'bert'
    subject.mkdir(parents=True)
    return bundle(subject)


def test_import_finite_biomarkers_and_provenance(client, tmp_path):
    sub = bert_fixture(tmp_path)
    with SessionLocal() as db:
        row, created = import_reference_subject(db, sub)
        assert created is True
        assert row.clinical_use is False
        assert row.biomarkers['left_hippocampus_volume_mm3'] == 4409.9
        assert row.biomarkers['bilateral_hippocampus_volume_mm3'] == pytest.approx(8947.0)
        assert len(row.source_stats_fingerprint) == 64
        assert set(row.source_stats_provenance) == {'aseg.stats','lh.aparc.stats','rh.aparc.stats'}
    analyst = login(client, 'data_analyst')
    result = client.get('/api/v1/research-samples/biomarkers', headers=analyst)
    assert result.status_code == 200
    doc = result.json()[0]
    assert doc['source_subject'] == 'bert'
    assert doc['source_type'] == 'freesurfer_bundled_sample'
    assert doc['patient_id'] is None and doc['mri_exam_id'] is None
    assert doc['clinical_use'] is False and doc['segmentation_run_in_this_project'] is False


def test_same_import_is_idempotent(client, tmp_path):
    sub = bert_fixture(tmp_path)
    with SessionLocal() as db:
        a, first = import_reference_subject(db, sub)
        b, second = import_reference_subject(db, sub)
        assert first and not second and a.id == b.id
        assert db.query(FreeSurferReferenceBiomarker).count() == 1


def test_changed_stats_are_not_silently_overwritten(client, tmp_path):
    sub = bert_fixture(tmp_path)
    with SessionLocal() as db:
        import_reference_subject(db, sub)
        file = sub / 'stats' / 'aseg.stats'
        file.write_text(ASEG.replace('4409.9', '4420.0'), encoding='utf-8')
        with pytest.raises(ReferenceImportError, match='changed'):
            import_reference_subject(db, sub)
        assert db.query(FreeSurferReferenceBiomarker).count() == 1


def test_only_bert_is_accepted(client, tmp_path):
    subject = tmp_path / 'some_patient'
    subject.mkdir(parents=True)
    sub = bundle(subject)
    with SessionLocal() as db:
        with pytest.raises(ReferenceImportError, match="bert"):
            import_reference_subject(db, sub)


def test_reference_api_auth_and_rbac(client, tmp_path):
    sub = bert_fixture(tmp_path)
    with SessionLocal() as db:
        row, _ = import_reference_subject(db, sub)
        reference_id = row.id
    url = '/api/v1/research-samples/biomarkers'
    detail = f'{url}/{reference_id}'
    assert client.get(url).status_code == 401
    assert client.get(detail).status_code == 401
    for role in ('clinical_staff', 'neurologist'):
        headers = login(client, role)
        assert client.get(url, headers=headers).status_code == 403
        assert client.get(detail, headers=headers).status_code == 403
    for role in ('administrator', 'data_analyst'):
        headers = login(client, role)
        assert client.get(url, headers=headers).status_code == 200
        assert client.get(detail, headers=headers).status_code == 200
        assert client.get(url + '/9999999', headers=headers).status_code == 404
        assert client.post(url, headers=headers, json={}).status_code == 405
        assert client.patch(detail, headers=headers, json={}).status_code == 405


def test_no_patient_or_exam_fk_in_reference_table(client):
    columns = {c['name'] for c in inspect(engine).get_columns('freesurfer_reference_biomarkers')}
    assert 'patient_id' not in columns and 'mri_exam_id' not in columns
    foreign_keys = inspect(engine).get_foreign_keys('freesurfer_reference_biomarkers')
    assert foreign_keys == []


def test_patient_api_never_includes_reference_biomarkers(client, tmp_path):
    sub = bert_fixture(tmp_path)
    with SessionLocal() as db:
        import_reference_subject(db, sub)
    staff = login(client, 'clinical_staff')
    assert create_synthetic_patient(client, '/api/v1/patients', headers=staff, json=example_patient()).status_code == 201
    patient = client.get('/api/v1/patients/MCI-00999', headers=staff).json()
    assert 'biomarkers' not in patient
    assert 'hippocampus' not in str(patient).lower()


def test_bad_stats_missing_required_fail(client, tmp_path):
    sub = bert_fixture(tmp_path)
    file = sub / 'stats' / 'aseg.stats'
    file.write_text('\n'.join(x for x in ASEG.splitlines() if 'Right-Hippocampus' not in x), encoding='utf-8')
    with SessionLocal() as db:
        with pytest.raises(Exception, match='Right-Hippocampus'):
            import_reference_subject(db, sub)


def test_sqlite_check_rejects_clinical_flag(client, tmp_path):
    sub = bert_fixture(tmp_path)
    with SessionLocal() as db:
        item,_ = import_reference_subject(db, sub)
        pk = item.id
    with SessionLocal() as db:
        with pytest.raises(Exception):
            db.execute(text('UPDATE freesurfer_reference_biomarkers SET clinical_use=1 WHERE id=:id'), {'id': pk})
            db.commit()
        db.rollback()
        assert db.get(FreeSurferReferenceBiomarker, pk).clinical_use is False
