"""Integration tests, all data synthetic and isolated in temporary SQLite."""
import os
import tempfile
import secrets
from pathlib import Path

# Set before importing the app so the test never touches the user's database.
_TEMP = tempfile.TemporaryDirectory(prefix="mci_backend_test_")
os.environ["MCI_DB_URL"] = "sqlite:///" + str(Path(_TEMP.name) / "test.db")
os.environ["MCI_CORS_ORIGINS"] = "http://localhost:5500"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.database import Base, engine, SessionLocal
from app.models import User, Patient, AuditEvent, LoginSession
from app.security import hash_password, token_digest
from app.main import app

PASSWORD = secrets.token_urlsafe(24)
ROLES = ["clinical_staff", "neurologist", "data_analyst", "administrator"]

@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with SessionLocal.begin() as db:
        for role in ROLES:
            db.add(User(email=f"{role}@example.com", display_name=role, password_hash=hash_password(PASSWORD), role=role))
    with TestClient(app) as client:
        yield client


def login(client, role):
    response = client.post("/api/v1/auth/login", json={"email": f"{role}@example.com", "password": PASSWORD})
    assert response.status_code == 200, response.text
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def grant_patient(client, patient_id, roles=('clinical_staff','neurologist')):
    """Explicit synthetic fixture setup through real Administrator actions, never a bypass."""
    assert Path(engine.url.database).resolve().is_relative_to(Path(_TEMP.name).resolve())
    if not hasattr(client,'_grant_admin_headers'):
        client._grant_admin_headers=login(client,'administrator')
        client._grant_users=client.get('/api/v1/users',headers=client._grant_admin_headers).json()
    result=[]
    for role in roles:
        user=next(u for u in client._grant_users if u['role']==role)
        response=client.post('/api/v1/admin/patient-access-grants',headers=client._grant_admin_headers,
            json={'patient_id':patient_id,'clinician_id':user['id'],'reason':'Explicit synthetic regression fixture grant'})
        assert response.status_code in (201,409),response.text
        if response.status_code==201:result.append(response.json())
    return result


def create_synthetic_patient(client, *args, **kwargs):
    """Regression fixtures explicitly create and grant their synthetic clinical scenarios."""
    response=client.post(*args,**kwargs)
    if response.status_code==201:grant_patient(client,response.json()['id'])
    return response


def example_patient(id="MCI-00999"):
    return {"id": id, "age": 70, "sex": "Female", "language": "Vietnamese", "hypertension": "Unknown", "notes": "Synthetic record only"}


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["scope"] == "synthetic-demo"


def test_patients_require_auth(client):
    assert client.get("/api/v1/patients").status_code == 401
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient()).status_code == 401


def test_auth_wrong_password_fails(client):
    r = client.post("/api/v1/auth/login", json={"email": "clinical_staff@example.com", "password": "not-right"})
    assert r.status_code == 401


def test_staff_patient_create_read_and_update(client):
    headers = login(client, "clinical_staff")
    r = create_synthetic_patient(client, "/api/v1/patients", json=example_patient(), headers=headers)
    assert r.status_code == 201, r.text
    assert r.json()["id"] == "MCI-00999"
    assert r.json()["status"] == "Draft"
    r = client.patch("/api/v1/patients/MCI-00999", json={"age": 71}, headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["age"] == 71
    assert client.get("/api/v1/patients/MCI-00999", headers=headers).json()["age"] == 71


def test_duplicate_patient_conflict(client):
    headers = login(client, "clinical_staff")
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient(), headers=headers).status_code == 201
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient(), headers=headers).status_code == 409


def test_invalid_patient_id_and_age_rejected(client):
    headers = login(client, "clinical_staff")
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient("ABC123"), headers=headers).status_code == 422
    data = example_patient()
    data["age"] = 999
    assert create_synthetic_patient(client, "/api/v1/patients", json=data, headers=headers).status_code == 422


def test_cannot_post_unauthorized_field(client):
    headers = login(client, "clinical_staff")
    data = example_patient()
    data["clinical_status"] = "Dementia"
    assert create_synthetic_patient(client, "/api/v1/patients", json=data, headers=headers).status_code == 422


def test_neurologist_read_only(client):
    staff = login(client, "clinical_staff")
    neuro = login(client, "neurologist")
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient(), headers=staff).status_code == 201
    assert client.get("/api/v1/patients", headers=neuro).status_code == 200
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient("MCI-00998"), headers=neuro).status_code == 403
    assert client.patch("/api/v1/patients/MCI-00999", json={"age": 80}, headers=neuro).status_code == 403


def test_analyst_cannot_access_identifiable_patient_api(client):
    analyst = login(client, "data_analyst")
    assert client.get("/api/v1/patients", headers=analyst).status_code == 403
    assert client.get("/api/v1/patients/MCI-00999", headers=analyst).status_code == 403


def test_admin_cannot_edit_clinical_patient(client):
    admin = login(client, "administrator")
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient(), headers=admin).status_code == 403
    assert client.get("/api/v1/audit-events", headers=admin).status_code == 200


def test_archival_is_soft_delete_and_audited(client):
    staff = login(client, "clinical_staff")
    admin = login(client, "administrator")
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient(), headers=staff).status_code == 201
    assert client.delete("/api/v1/patients/MCI-00999", headers=staff).status_code == 204
    assert client.get("/api/v1/patients/MCI-00999", headers=staff).status_code == 404
    with SessionLocal() as db:
        assert db.get(Patient, "MCI-00999").archived is True
    audit = client.get("/api/v1/audit-events", headers=admin).json()
    assert any(e["action"] == "Patient Archived" and e["resource"] == "Patient MCI-00999" for e in audit)


def test_logout_revokes_access(client):
    staff = login(client, "clinical_staff")
    assert client.post("/api/v1/auth/logout", headers=staff).status_code == 204
    assert client.get("/api/v1/auth/me", headers=staff).status_code == 401


def test_admin_create_user_and_no_password_leak(client):
    admin = login(client, "administrator")
    data = {"email":"new.analyst@example.com", "display_name":"New Analyst", "password": PASSWORD, "role":"data_analyst"}
    result = client.post("/api/v1/users", headers=admin, json=data)
    assert result.status_code == 201, result.text
    assert "password" not in result.json()
    assert client.post("/api/v1/users", headers=admin, json=data).status_code == 409
    staff = login(client, "clinical_staff")
    assert client.get("/api/v1/users", headers=staff).status_code == 403


def test_sqlite_persists_across_request_sessions(client):
    staff = login(client, "clinical_staff")
    assert create_synthetic_patient(client, "/api/v1/patients", json=example_patient(), headers=staff).status_code == 201
    with SessionLocal() as separate_session:
        assert separate_session.get(Patient, "MCI-00999").id == "MCI-00999"


def test_cors_allows_only_configured_dev_origin(client):
    preflight = {"Origin":"http://localhost:5500", "Access-Control-Request-Method":"GET"}
    r = client.options("/api/v1/patients", headers=preflight)
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5500"
    preflight["Origin"] = "https://evil.example"
    r = client.options("/api/v1/patients", headers=preflight)
    assert r.headers.get("access-control-allow-origin") is None
