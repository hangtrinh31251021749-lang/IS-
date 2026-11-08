from test_api import create_synthetic_patient
"""Stage 05.4 tests: synthetic-only metadata, inactive work plans, and admin RBAC."""
from datetime import date
from test_api import client, login, example_patient, PASSWORD
from app.database import SessionLocal
from app.models import MRIExam, MRIWorkRequest, MRIMetadataReview, AuditEvent, LoginSession, User
from sqlalchemy import select

PATH = "/api/v1"
PT = "MCI-00999"


def sample_mri(**updates):
    return {
        "acquisition_date": "2026-10-15", "sequence": "T1w",
        "file_name": "synthetic_T1w.nii.gz", "file_size_bytes": 8192,
        "notes": "Synthetic metadata; no file stored", **updates,
    }


def create_patient(client, staff, patient_id=PT):
    result = create_synthetic_patient(client, f"{PATH}/patients", headers=staff, json=example_patient(patient_id))
    assert result.status_code == 201, result.text


def create_scan(client, staff, patient_id=PT, **updates):
    r = client.post(f"{PATH}/patients/{patient_id}/mri-scans",
                    headers=staff, json=sample_mri(**updates))
    assert r.status_code == 201, r.text
    return r.json()


def test_mri_register_list_get_and_persist(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    create_patient(client, staff)
    exam = create_scan(client, staff)
    assert exam["id"].startswith("MRI-")
    assert exam["status"] == "Registered" and exam["registered_by_id"] > 0
    listing = client.get(f"{PATH}/patients/{PT}/mri-scans", headers=neuro)
    assert listing.status_code == 200 and len(listing.json()) == 1
    assert client.get(f"{PATH}/mri-scans/{exam['id']}", headers=neuro).json()["file_name"] == "synthetic_T1w.nii.gz"
    with SessionLocal() as db:
        assert db.get(MRIExam, exam["id"]).patient_id == PT


def test_mri_requires_staff_to_register(client):
    staff, neuro, admin, analyst = [login(client, r) for r in [
        "clinical_staff", "neurologist", "administrator", "data_analyst"
    ]]
    create_patient(client, staff)
    url = f"{PATH}/patients/{PT}/mri-scans"
    assert client.post(url, json=sample_mri()).status_code == 401
    assert client.post(url, json=sample_mri(), headers=neuro).status_code == 403
    assert client.post(url, json=sample_mri(), headers=admin).status_code == 403
    assert client.post(url, json=sample_mri(), headers=analyst).status_code == 403


def test_mri_path_traversal_and_invalid_extensions_rejected(client):
    staff = login(client, "clinical_staff")
    create_patient(client, staff)
    for bad in ["../../data.nii", "C:\\temp\\scan.nii", "scan.zip", "../../file.nii.gz", "../a.nii", "a..nii", "scan.nii/../../a.nii"]:
        r = client.post(f"{PATH}/patients/{PT}/mri-scans", headers=staff,
                        json=sample_mri(file_name=bad))
        assert r.status_code == 422, (bad, r.text)


def test_mri_input_validation_and_cross_field_rejected(client):
    staff = login(client, "clinical_staff")
    create_patient(client, staff)
    for variant in [
        {"file_size_bytes": 0},
        {"sequence": "ADC"},
        {"sha256": "bogus"},
        {"patient_id": PT},
        {"status": "Processed"},
    ]:
        r = client.post(f"{PATH}/patients/{PT}/mri-scans", headers=staff, json=sample_mri(**variant))
        assert r.status_code == 422, (variant, r.text)


def test_mri_scan_is_metadata_only(client):
    staff = login(client, "clinical_staff")
    create_patient(client, staff)
    exam = create_scan(client, staff)
    assert "file_contents" not in exam and "file_path" not in exam and "segmentation" not in exam
    assert "prediction" not in exam and "mri_volume" not in exam
    with SessionLocal() as db:
        assert db.get(MRIExam, exam["id"]).status == "Registered"


def test_mri_nonexistent_patient_is_404(client):
    staff = login(client, "clinical_staff")
    r = client.post(f"{PATH}/patients/{PT}/mri-scans", headers=staff, json=sample_mri())
    assert r.status_code == 404


def test_mri_patch_notes_and_no_server_field_tampering(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    create_patient(client, staff)
    exam = create_scan(client, staff)
    uri = f"{PATH}/mri-scans/{exam['id']}"
    assert client.patch(uri, headers=neuro, json={"notes": "Tamper"}).status_code == 403
    assert client.patch(uri, headers=staff, json={"patient_id": "MCI-99999"}).status_code == 422
    assert client.patch(uri, headers=staff, json={"file_name": "new.nii"}).status_code == 422
    r = client.patch(uri, headers=staff, json={"notes": "Updated metadata notes"})
    assert r.status_code == 200 and r.json()["notes"] == "Updated metadata notes"
    assert r.json()["patient_id"] == PT


def test_mri_archival_soft_delete_and_audited(client):
    staff, neuro, admin = login(client, "clinical_staff"), login(client, "neurologist"), login(client, "administrator")
    create_patient(client, staff)
    exam = create_scan(client, staff)
    uri = f"{PATH}/mri-scans/{exam['id']}"
    assert client.delete(uri, headers=neuro).status_code == 403
    assert client.delete(uri, headers=staff).status_code == 204
    assert client.get(uri, headers=staff).status_code == 404
    assert client.get(f"{PATH}/patients/{PT}/mri-scans", headers=staff).json() == []
    with SessionLocal() as db:
        assert db.get(MRIExam, exam["id"]).status == "Archived"
    audit = client.get(f"{PATH}/audit-events", headers=admin).json()
    assert any(a["action"] == "MRI Metadata Archived" for a in audit)


def test_mri_work_request_not_executed_and_unique(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    create_patient(client, staff)
    exam = create_scan(client, staff)
    uri = f"{PATH}/mri-scans/{exam['id']}/work-requests"
    assert client.post(uri, headers=neuro, json={"kind": "FreeSurfer"}).status_code == 403
    r = client.post(uri, headers=staff, json={"kind": "FreeSurfer"})
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "Pending Integration"
    assert client.post(uri, headers=staff, json={"kind": "FreeSurfer"}).status_code == 409
    assert client.post(uri, headers=staff, json={"kind": "NIfTI Header Validation"}).status_code == 201
    listing = client.get(uri, headers=neuro)
    assert listing.status_code == 200 and len(listing.json()) == 2
    assert all(row["status"] == "Pending Integration" for row in listing.json())
    with SessionLocal() as db:
        assert all(item.status == "Pending Integration" for item in db.scalars(select(MRIWorkRequest)).all())


def test_mri_metadata_review_only_neuro(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    create_patient(client, staff)
    exam = create_scan(client, staff)
    uri = f"{PATH}/mri-scans/{exam['id']}/metadata-reviews"
    payload = {"expected_review_id": None, "decision": "Metadata Verified", "notes": "Only synthetic metadata checked; image not reviewed"}
    assert client.post(uri, headers=staff, json=payload).status_code == 403
    assert client.post(uri, headers=neuro, json={**payload, "decision": "Image Quality Passed"}).status_code == 422
    r = client.post(uri, headers=neuro, json=payload)
    assert r.status_code == 201, r.text
    assert r.json()["reviewed_by_id"] > 0
    listing = client.get(uri, headers=staff)
    assert listing.status_code == 200 and len(listing.json()) == 1
    with SessionLocal() as db:
        assert len(db.scalars(select(MRIMetadataReview)).all()) == 1


def test_admin_overview_aggregates_only(client):
    staff, admin, analyst = login(client, "clinical_staff"), login(client, "administrator"), login(client, "data_analyst")
    create_patient(client, staff)
    create_scan(client, staff)
    uri = f"{PATH}/admin/overview"
    assert client.get(uri, headers=staff).status_code == 403
    assert client.get(uri, headers=analyst).status_code == 403
    r = client.get(uri, headers=admin)
    assert r.status_code == 200, r.text
    assert r.json()["active_patients"] == 1
    assert r.json()["mri_metadata_records"] == 1
    assert "patient_id" not in r.text and "MCI-" not in r.text


def test_admin_user_disable_revokes_sessions_and_enable(client):
    staff, admin = login(client, "clinical_staff"), login(client, "administrator")
    user = client.get(f"{PATH}/auth/me", headers=staff).json()
    uri = f"{PATH}/admin/users/{user['id']}/status"
    assert client.patch(uri, headers=staff, json={"active": False}).status_code == 403
    r = client.patch(uri, headers=admin, json={"active": False})
    assert r.status_code == 200, r.text
    assert r.json()["active"] is False
    assert client.get(f"{PATH}/auth/me", headers=staff).status_code == 401
    assert client.post(f"{PATH}/auth/login", json={"email": user["email"], "password": PASSWORD}).status_code == 401
    r = client.patch(uri, headers=admin, json={"active": True})
    assert r.status_code == 200 and r.json()["active"] is True
    assert client.post(f"{PATH}/auth/login", json={"email": user["email"], "password": PASSWORD}).status_code == 200
    with SessionLocal() as db:
        assert db.scalars(select(LoginSession).where(LoginSession.user_id == user['id'])).all()


def test_admin_cannot_disable_self(client):
    admin = login(client, "administrator")
    user_id = client.get(f"{PATH}/auth/me", headers=admin).json()["id"]
    r = client.patch(f"{PATH}/admin/users/{user_id}/status", headers=admin, json={"active": False})
    assert r.status_code == 409
    assert client.get(f"{PATH}/auth/me", headers=admin).status_code == 200


def test_admin_status_unknown_user_and_extra_field(client):
    admin = login(client, "administrator")
    assert client.patch(f"{PATH}/admin/users/99999/status", headers=admin, json={"active": False}).status_code == 404
    assert client.patch(f"{PATH}/admin/users/1/status", headers=admin, json={"role": "administrator"}).status_code == 422


def test_analyst_cohort_small_suppressed(client):
    staff, admin, analyst = login(client, "clinical_staff"), login(client, "administrator"), login(client, "data_analyst")
    create_patient(client, staff)
    uri = f"{PATH}/analytics/cohort-summary"
    assert client.get(uri, headers=staff).status_code == 403
    assert client.get(uri, headers=admin).status_code == 403
    r = client.get(uri, headers=analyst)
    assert r.status_code == 200
    assert r.json() == {"suppressed": True, "minimum_cohort_size": 5, "active_patients": None, "mri_metadata_records": None}
    assert client.get(f"{PATH}/patients", headers=analyst).status_code == 403


def test_analyst_cohort_threshold(client):
    staff, analyst = login(client, "clinical_staff"), login(client, "data_analyst")
    for i in range(5):
        create_patient(client, staff, f"MCI-{i+1:05d}")
    r = client.get(f"{PATH}/analytics/cohort-summary", headers=analyst)
    assert r.status_code == 200
    assert r.json()["suppressed"] is False and r.json()["active_patients"] == 5
    assert r.json()["mri_metadata_records"] == 0
