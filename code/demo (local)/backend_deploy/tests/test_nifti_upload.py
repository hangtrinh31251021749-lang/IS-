from test_api import create_synthetic_patient
"""Stage 06.1 isolated tests; only synthetic 16x16x16 volume data."""
from io import BytesIO
import gzip
import hashlib
import struct
from pathlib import Path

from test_api import client, login, example_patient
from app.database import SessionLocal
from app.models import MRIUploadedFile

FIXTURE = (Path(__file__).parent / 'fixtures' / 'mci_synthetic_16x16x16.nii').read_bytes()


def make_exam(client, staff):
    assert create_synthetic_patient(client, '/api/v1/patients', headers=staff, json=example_patient()).status_code == 201
    r = client.post('/api/v1/patients/MCI-00999/mri-scans', headers=staff, json={
        'acquisition_date': '2026-10-15', 'sequence': 'T1w',
        'file_name': 'synthetic_T1w.nii.gz', 'file_size_bytes': 8192,
        'notes': 'Old metadata-only record; file was not uploaded before'})
    assert r.status_code == 201, r.text
    return r.json()['id']


def upload(client, exam, token, data=FIXTURE, filename='test.nii'):
    return client.post(f'/api/v1/mri-scans/{exam}/upload', headers=token,
                       files={'file': (filename, BytesIO(data), 'application/octet-stream')})


def test_upload_real_nifti1_synthetic_header_and_sqlite(client, tmp_path, monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path/'private_mri'))
    staff = login(client, 'clinical_staff')
    exam = make_exam(client, staff)
    r = upload(client, exam, staff)
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc['mri_exam_id'] == exam
    assert doc['file_size_bytes'] == len(FIXTURE)
    assert doc['sha256'] == hashlib.sha256(FIXTURE).hexdigest()
    assert doc['shape'] == [16,16,16] and doc['bitpix'] == 8
    assert doc['status'] == 'Validated'
    assert doc['orientation_warning'] is not None
    assert 'stored_filename' not in doc
    assert 'mri_uploads' not in str(doc)
    with SessionLocal() as db:
        rec = db.query(MRIUploadedFile).filter_by(mri_exam_id=exam).one()
        assert (tmp_path/'private_mri'/rec.stored_filename).read_bytes() == FIXTURE
        assert rec.stored_filename != doc['file_name']
    got = client.get(f'/api/v1/mri-scans/{exam}/upload', headers=staff)
    assert got.status_code == 200 and got.json()['sha256'] == doc['sha256']
    # Stage 05 metadata is untouched, including its placeholder file_size_bytes.
    old = client.get(f'/api/v1/mri-scans/{exam}', headers=staff).json()
    assert old['status'] == 'Registered' and old['file_size_bytes'] == 8192


def test_gzip_upload_and_neurologist_read_access(client, tmp_path, monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff'); neuro=login(client,'neurologist')
    exam=make_exam(client, staff)
    payload=gzip.compress(FIXTURE)
    r=upload(client,exam,staff,payload,'synthetic.nii.gz')
    assert r.status_code==201, r.text
    assert r.json()['sha256']==hashlib.sha256(payload).hexdigest()
    assert client.get(f'/api/v1/mri-scans/{exam}/upload',headers=neuro).status_code==200


def test_no_token_admin_analyst_and_neurologist_cannot_upload(client, tmp_path, monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff'); exam=make_exam(client,staff)
    assert upload(client,exam,{}).status_code==401
    for role in ('neurologist', 'administrator', 'data_analyst'):
        token=login(client,role)
        assert upload(client,exam,token).status_code==403
        assert client.get(f'/api/v1/mri-scans/{exam}/upload',headers=token).status_code==403 if role != 'neurologist' else True
    assert not list(tmp_path.glob('*'))


def test_duplicate_image_rejected_and_original_preserved(client,tmp_path,monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff'); exam=make_exam(client,staff)
    orig=upload(client,exam,staff)
    assert orig.status_code==201
    dup=upload(client,exam,staff)
    assert dup.status_code==409
    assert len(list(tmp_path.glob('*.nii')))==1
    assert client.get(f'/api/v1/mri-scans/{exam}/upload',headers=staff).json()['sha256']==orig.json()['sha256']


def test_header_missing_payload_rejected_no_file_remains(client,tmp_path,monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff'); exam=make_exam(client,staff)
    r=upload(client,exam,staff,FIXTURE[:352])
    assert r.status_code==422 and 'truncated' in r.text.lower()
    assert not list(tmp_path.iterdir())
    assert client.get(f'/api/v1/mri-scans/{exam}/upload',headers=staff).status_code==404


def test_invalid_extension_and_invalid_magic_rejected(client,tmp_path,monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff'); exam=make_exam(client,staff)
    assert upload(client,exam,staff,FIXTURE,'evil.txt').status_code==422
    bad=bytearray(FIXTURE);bad[344:348]=b'bad!'
    assert upload(client,exam,staff,bytes(bad)).status_code==422
    assert not list(tmp_path.iterdir())


def test_truncated_gzip_stream_rejected(client,tmp_path,monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff');exam=make_exam(client,staff)
    payload=gzip.compress(FIXTURE)[:-5]
    assert upload(client,exam,staff,payload,'test.nii.gz').status_code==422
    assert not list(tmp_path.iterdir())


def test_4d_and_invalid_bitpix_rejected(client,tmp_path,monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff');exam=make_exam(client,staff)
    bad=bytearray(FIXTURE)
    struct.pack_into('<h',bad,40,4)
    assert upload(client,exam,staff,bytes(bad)).status_code==422
    bad=bytearray(FIXTURE)
    struct.pack_into('<h',bad,72,16)
    assert upload(client,exam,staff,bytes(bad)).status_code==422
    assert not list(tmp_path.iterdir())


def test_compression_bomb_rejected_while_streaming(client,tmp_path,monkeypatch):
    import app.nifti_upload as validator
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    monkeypatch.setattr(validator, 'MAX_UNPACKED_BYTES', 10*1024)
    staff=login(client,'clinical_staff');exam=make_exam(client,staff)
    payload=gzip.compress(FIXTURE + b'\0'*15000)
    assert upload(client,exam,staff,payload,'large.nii.gz').status_code==413
    assert not list(tmp_path.iterdir())


def test_sform_singular_rejected_and_valid_orientation_accepted(client,tmp_path,monkeypatch):
    monkeypatch.setenv('MCI_MRI_UPLOAD_DIR', str(tmp_path))
    staff=login(client,'clinical_staff'); exam=make_exam(client,staff)
    bad=bytearray(FIXTURE)
    struct.pack_into('<h',bad,254,1)
    assert upload(client,exam,staff,bytes(bad)).status_code==422
    good=bytearray(bad)
    for offset in (280,296,312):
        vals=[0.,0.,0.,0.];vals[(offset-280)//16]=1.
        struct.pack_into('<4f',good,offset,*vals)
    r=upload(client,exam,staff,bytes(good))
    assert r.status_code==201, r.text
    assert r.json()['sform_code']==1 and r.json()['orientation_warning'] is None
