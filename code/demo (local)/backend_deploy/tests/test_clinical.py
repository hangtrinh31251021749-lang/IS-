from test_api import create_synthetic_patient
"""Stage 05.3 integration / negative tests, synthetic SQLite isolated from user DB."""
from datetime import date, timedelta
import pytest
from sqlalchemy import select

from test_api import client, login, example_patient
from app.database import SessionLocal
from app.models import AssessmentVersion, AuditEvent, FollowupRecommendation, FollowupAppointment

PATH = "/api/v1"
PT = "MCI-00999"
OTHER = "MCI-00998"
FUTURE = (date.today() + timedelta(days=30)).isoformat()


def patient(client, headers, patient_id=PT):
    r = create_synthetic_patient(client, f"{PATH}/patients", headers=headers, json=example_patient(patient_id))
    assert r.status_code == 201, r.text


def assessment_body(**kw):
    return {"date": date.today().isoformat(), "type": "Cognitive battery",
            "values": {"MOCA": {"v": 24, "reason": "Not recorded"}},
            "notes": "Synthetic assessment", **kw}


def create_assessment(client, headers, patient_id=PT, data=None):
    r = client.post(f"{PATH}/patients/{patient_id}/assessments", headers=headers, json=data or assessment_body())
    assert r.status_code == 201, r.text
    return r.json()


def rec_data():
    return {"date": FUTURE, "time": "10:00", "staff": "Coordinator A", "notes": "Routine synthetic follow-up"}


def appointment_data(rec_id=None, **extra):
    data = rec_data()
    if rec_id:
        data["recommendation_id"] = rec_id
    return {**data, **extra}


def recommend(client, neuro, patient_id=PT):
    r = client.post(f"{PATH}/patients/{patient_id}/recommendations", headers=neuro, json=rec_data())
    assert r.status_code == 201, r.text
    return r.json()


def test_assessment_draft_patch_save_list_history(client):
    staff = login(client, "clinical_staff")
    patient(client, staff)
    a = create_assessment(client, staff)
    assert a["status"] == "Draft" and a["version"] == 1 and a["date"] == date.today().isoformat()
    r = client.patch(f"{PATH}/assessments/{a['id']}", headers=staff,
                     json={"notes": "Validated source measurements", "values": {"MMSE": {"v": 28}}})
    assert r.status_code == 200, r.text
    assert r.json()["values"]["MMSE"]["v"] == 28
    r = client.post(f"{PATH}/assessments/{a['id']}/save", headers=staff)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "Saved"
    assert client.get(f"{PATH}/assessments/{a['id']}", headers=staff).status_code == 200
    lst = client.get(f"{PATH}/patients/{PT}/assessments", headers=staff)
    assert lst.status_code == 200 and len(lst.json()) == 1
    hist = client.get(f"{PATH}/assessments/{a['id']}/versions", headers=staff)
    assert hist.status_code == 200 and len(hist.json()) == 1
    assert hist.json()[0]["snapshot"]["values"]["MMSE"]["v"] == 28


def test_bad_assessment_measurements_and_derived_score_forbidden(client):
    staff = login(client, "clinical_staff")
    patient(client, staff)
    for key, value in [("MMSE", 38), ("CDRSB", 1.3), ("COG_ZSCORE", -0.12), ("TRAILA", -1)]:
        r = client.post(f"{PATH}/patients/{PT}/assessments", headers=staff,
                        json=assessment_body(values={key: {"v": value}}))
        assert r.status_code == 422, (key, r.text)


def test_empty_or_missing_assessment_cannot_be_saved(client):
    staff = login(client, "clinical_staff")
    patient(client, staff)
    a = create_assessment(client, staff, data=assessment_body(values={}))
    r = client.post(f"{PATH}/assessments/{a['id']}/save", headers=staff)
    assert r.status_code == 422, r.text
    assert client.get(f"{PATH}/assessments/{a['id']}", headers=staff).json()["status"] == "Draft"


def test_saved_assessment_immutable_amend_chain(client):
    staff = login(client, "clinical_staff")
    patient(client, staff)
    old = create_assessment(client, staff)
    assert client.post(f"{PATH}/assessments/{old['id']}/save", headers=staff).status_code == 200
    assert client.patch(f"{PATH}/assessments/{old['id']}", json={"notes": "Tampered"}, headers=staff).status_code == 409
    assert client.post(f"{PATH}/assessments/{old['id']}/save", headers=staff).status_code == 409
    r = client.post(f"{PATH}/assessments/{old['id']}/amend", headers=staff)
    assert r.status_code == 201, r.text
    v2 = r.json()
    assert v2["status"] == "Draft" and v2["version"] == 2 and v2["parent_id"] == old["id"]
    assert client.post(f"{PATH}/assessments/{old['id']}/amend", headers=staff).status_code == 409
    assert client.patch(f"{PATH}/assessments/{v2['id']}", headers=staff,
                        json={"values": {"MOCA": {"v": 21}}, "notes": "Amended"}).status_code == 200
    assert client.post(f"{PATH}/assessments/{v2['id']}/save", headers=staff).status_code == 200
    versions = client.get(f"{PATH}/assessments/{v2['id']}/versions", headers=staff).json()
    assert [(v["version"], v["snapshot"]["values"]["MOCA"]["v"]) for v in versions] == [(1, 24), (2, 21)]
    assert client.get(f"{PATH}/assessments/{old['id']}", headers=staff).json()["values"]["MOCA"]["v"] == 24
    assert client.post(f"{PATH}/assessments/{v2['id']}/amend", headers=staff).status_code == 201
    with SessionLocal() as db:
        assert len(db.scalars(select(AssessmentVersion)).all()) == 2


def test_draft_and_history_only_do_not_allow_clinical_confirmation(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    patient(client, staff)
    payload = {"status": "Mild Cognitive Impairment (MCI)",
               "rationale": "Reviewed synthetic measures", "reviewed_source_records": True}
    a = create_assessment(client, staff)
    url = f"{PATH}/patients/{PT}/clinical-confirmations"
    assert client.post(url, headers=neuro, json=payload).status_code == 409
    assert client.post(f"{PATH}/assessments/{a['id']}/save", headers=staff).status_code == 200
    assert client.post(url, headers=neuro, json={**payload, "reviewed_source_records": False}).status_code == 422
    assert client.post(url, headers=neuro, json=payload).status_code == 201


def test_medical_history_saved_not_enough_for_confirmation(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    patient(client, staff)
    a = create_assessment(client, staff, data=assessment_body(values={}, hypertension="Yes", type="Medical history"))
    assert client.post(f"{PATH}/assessments/{a['id']}/save", headers=staff).status_code == 200
    r = client.post(f"{PATH}/patients/{PT}/clinical-confirmations", headers=neuro,
                    json={"status": "Dementia", "rationale": "Synthetic test review", "reviewed_source_records": True})
    assert r.status_code == 409, r.text


def test_clinical_status_only_neurologist_and_audited(client):
    staff, neuro, admin = login(client, "clinical_staff"), login(client, "neurologist"), login(client, "administrator")
    patient(client, staff)
    a = create_assessment(client, staff)
    assert client.post(f"{PATH}/assessments/{a['id']}/save", headers=staff).status_code == 200
    uri = f"{PATH}/patients/{PT}/clinical-confirmations"
    data = {"status": "Inconclusive / Further review required", "rationale": "Requires additional synthetic screening", "reviewed_source_records": True}
    assert client.post(uri, headers=neuro, json={**data, "rationale": "     "}).status_code == 422
    assert client.post(uri, headers=staff, json=data).status_code == 403
    assert client.post(uri, headers=admin, json=data).status_code == 403
    r = client.post(uri, headers=neuro, json=data)
    assert r.status_code == 201, r.text
    assert r.json()["confirmed_by_id"] > 0 and r.json()["evidence_version_id"] > 0
    assert len(client.get(uri, headers=staff).json()) == 1
    events = client.get(f"{PATH}/audit-events", headers=admin).json()
    assert any(e["action"] == "Clinician Confirmation" for e in events)


def test_recommendation_booking_atomic_and_double_book_protected(client):
    staff, neuro, admin = login(client, "clinical_staff"), login(client, "neurologist"), login(client, "administrator")
    patient(client, staff)
    rec = recommend(client, neuro)
    uri = f"{PATH}/patients/{PT}/appointments"
    r = client.post(uri, headers=staff, json=appointment_data(rec["id"]))
    assert r.status_code == 201, r.text
    appnt = r.json()
    assert appnt["recommendation_id"] == rec["id"] and appnt["status"] == "Scheduled"
    recom = client.get(f"{PATH}/patients/{PT}/recommendations", headers=neuro).json()
    assert recom[0]["appointment_id"] == appnt["id"] and recom[0]["status"] == "Appointment Booked"
    assert client.post(uri, headers=staff, json=appointment_data(rec["id"])).status_code == 409
    assert len(client.get(uri, headers=staff).json()) == 1
    events = client.get(f"{PATH}/audit-events", headers=admin).json()
    assert any(e["action"] == "Follow-up Appointment Booked" for e in events)


def test_recommendation_cannot_book_another_patient_and_remains_pending(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    patient(client, staff)
    patient(client, staff, OTHER)
    rec = recommend(client, neuro)
    r = client.post(f"{PATH}/patients/{OTHER}/appointments", headers=staff, json=appointment_data(rec["id"]))
    assert r.status_code == 409, r.text
    assert client.get(f"{PATH}/patients/{PT}/recommendations", headers=staff).json()[0]["status"] == "Pending Coordinator Review"
    assert client.get(f"{PATH}/patients/{OTHER}/appointments", headers=staff).json() == []


def test_slot_conflict_rolls_back_recommendation_conversion(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    patient(client, staff)
    patient(client, staff, OTHER)
    r = client.post(f"{PATH}/patients/{OTHER}/appointments", headers=staff, json=appointment_data())
    assert r.status_code == 201, r.text
    rec = recommend(client, neuro)
    r2 = client.post(f"{PATH}/patients/{PT}/appointments", headers=staff, json=appointment_data(rec["id"]))
    assert r2.status_code == 409, r2.text
    assert client.get(f"{PATH}/patients/{PT}/recommendations", headers=staff).json()[0]["status"] == "Pending Coordinator Review"
    assert client.get(f"{PATH}/patients/{PT}/appointments", headers=staff).json() == []


def test_one_active_appointment_per_patient_day(client):
    staff = login(client, "clinical_staff")
    patient(client, staff)
    uri = f"{PATH}/patients/{PT}/appointments"
    assert client.post(uri, headers=staff, json=appointment_data()).status_code == 201
    r = client.post(uri, headers=staff, json=appointment_data(staff="Coordinator C", time="14:00"))
    assert r.status_code == 409, r.text


def test_appointment_change_status_frees_slot_but_preserves_audit(client):
    staff = login(client, "clinical_staff")
    patient(client, staff)
    r = client.post(f"{PATH}/patients/{PT}/appointments", headers=staff, json=appointment_data())
    a = r.json()
    url = f"{PATH}/appointments/{a['id']}"
    r2 = client.patch(url, headers=staff, json={"status": "Cancelled"})
    assert r2.status_code == 200 and r2.json()["status"] == "Cancelled"
    assert client.patch(url, headers=staff, json={"status": "Completed"}).status_code == 409
    assert client.post(f"{PATH}/patients/{PT}/appointments", headers=staff, json=appointment_data()).status_code == 201


def test_wrong_role_cannot_recommend_or_book(client):
    staff, neuro, analyst, admin = [login(client, x) for x in ("clinical_staff", "neurologist", "data_analyst", "administrator")]
    patient(client, staff)
    url1 = f"{PATH}/patients/{PT}/recommendations"
    url2 = f"{PATH}/patients/{PT}/appointments"
    assert client.post(url1, headers=staff, json=rec_data()).status_code == 403
    assert client.post(url1, headers=neuro, json=rec_data()).status_code == 201
    assert client.post(url2, headers=neuro, json=appointment_data()).status_code == 403
    assert client.post(url2, headers=admin, json=appointment_data()).status_code == 403
    assert client.get(url1, headers=analyst).status_code == 403
    assert client.get(url2).status_code == 401


def test_archived_patient_cannot_get_new_clinical_records(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    patient(client, staff)
    assert client.delete(f"{PATH}/patients/{PT}", headers=staff).status_code == 204
    assert client.post(f"{PATH}/patients/{PT}/assessments", headers=staff, json=assessment_body()).status_code == 404
    assert client.post(f"{PATH}/patients/{PT}/recommendations", headers=neuro, json=rec_data()).status_code == 404
    assert client.post(f"{PATH}/patients/{PT}/appointments", headers=staff, json=appointment_data()).status_code == 404


def test_invalid_time_and_past_date_rejected(client):
    staff, neuro = login(client, "clinical_staff"), login(client, "neurologist")
    patient(client, staff)
    for time in ["06:30", "14:15", "18:59"]:
        assert client.post(f"{PATH}/patients/{PT}/recommendations", headers=neuro,
                           json={**rec_data(), "time": time}).status_code == 422
    old = (date.today() - timedelta(days=1)).isoformat()
    assert client.post(f"{PATH}/patients/{PT}/appointments", headers=staff,
                       json=appointment_data(date=old)).status_code == 422
