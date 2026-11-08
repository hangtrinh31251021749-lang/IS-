# Stage18-R1 — concise technical handoff

**UNIFIED DATABASE + MRI VIEWER + LOGIN — PASS. Local synthetic demo only.**

URL: **http://127.0.0.1:8095/**. Backend:8094.
Workspace: `D:\MCI_IS_ISOLATED\stage18_r1_20261104`.

**ALL FOUR roles use ONE canonical SQLite file:**
`D:\MCI_IS_ISOLATED\stage18_r1_20261104\private\persistent\synthetic_online.db`.

## Results

- Audited **all68patients and all19tables**, including every assessment/version, appointment/recommendation, MRI, preview/frame, request, review, grant and audit relationship. Integrity OK, FKviolations0, duplicate-identity and semantic-association errors0. Snapshot fields and parent/version links match. Full relationship matrix and exact queries are in`backend_deploy/r1_integrity.py` and`R1_EVIDENCE.json`.
- Entire Staff/Neuro patient views match SQL grants:59Staff,40Neuro; all38jointly authorized patients and all their related APIrecords agree by IDs and values. No role-specific patient copies or business localStorage. Admin/Analyst retain administrative/aggregate permissions, not clinical/image access.
- Verified an authorized Staff edit on MCI-16023 is committed once and visible to Neuro; both resolve **MRI-0a1fe7bf04a243f6906e**,23Aug2026,T2w. Neuro review/history is visible to authorized Staff; Admin sees the same audit event. Analyst reflects68committed patients.
- Source exam had **zero preview references**, not an auth failure. R1 adds explicit schematic references only for that exact exam. It and`MRI-N18-001-1`have5frames perplane. Other single previews use1/1disabled; absent MRI/previews stay empty. No unrelated patient fallback.
-42explicit frame records under18preview parents. Actual distinct PNGs load when sliders move; indices1..5 map to stored0..4. Zoom changes the crop; Refresh reloads authorized data. Images are watermarked **SYNTHETIC SCHEMATIC PREVIEW**, not acquired MRI/patient anatomy or segmentation.
- New patient MCI-19001 was created through the API, explicitly granted and saved with an immutable assessment version. It has no MRI and shows honest empty panels. Future records retain FK/unique constraints plus new cross-patient relationship guards. Bad version, confirmation, follow-up and frame links are rejected.
- Only the NEW R1 backend was restarted for persistence verification. All19full-row fingerprints matched before/after; full page reload/relogin retained committed data. Repeated initialization was a no-op, with all19fingerprints unchanged.

Six active grant rows belong to disabled users. They are preserved and flagged, not guessed away. Disabled users cannot authenticate; no universal grants were added.

## Login

Only this new R1 instance configures the four requested accounts:

-`administrator@gmail.com`
-`clinical_staff@gmail.com`
-`neurologist@gmail.com`
-`data_analyst@gmail.com`

Use the user-approved local-demo password from`private/LOCAL_CREDENTIALS.json`. It is not embedded in HTML/JavaScript or evidence; SQLite stores salted PBKDF2 hashes. This shared-password profile is not approved for public/production use. Old8093and its credentials remain unchanged; use8095forR1.

Visible notifications tested: **Login successful.**, **Incorrect email or password.**, separate network/HTTP502connection errors, loading/duplicate prevention, logout and token clearing. Stale error toasts are cleared on a new attempt.

## Exact tests

- Full relevant regression **once**: **238passed,0failed,0skipped,2existing warnings;506.74s**.
- New frame/relationship tests:9passed. Affected setup rerun:27passed after correcting seed/trigger ordering, required helper copying and v3schema expectations. Initial43passed/16failed result is preserved in`evidence/FOCUSED.txt`; no live store was reset.
- Original-UI browser workflow: **50checks passed**,7.884s.
- All-patient SQL/API/persistence comparison: **94checks passed**.
- Refresh after new-backend restart: **3checks passed**.
- Final targeted login/UI check after toast/HTTP502handling: **13checks passed**.

Warnings: existing AnyIO CallSpec2 and Starlette/httpx TestClient deprecations. No successful business response was fabricated. Login network/502faults were intentional client-side error injections, not service stops. Browser datasets/commits are real FastAPI/SQLite.

Original index/CSS bytes unchanged:42,030-byte CSS,27templates,40native renderer definitions. Only adapter bindings, login feedback and the minimal existing-style MRI Images entry were changed. See`evidence/STAFF_SHARED_MRI_FINAL.png`, `NEUROLOGIST_SHARED_MRI.png` and`EMPTY_PATIENT_MRI.png`.

## Startup and files

Already running. Only if BOTH8094and8095arefree, from workspace root:

```powershell
python -B tools/service_control.py start
```

The controller refuses occupied ports. No startup seed or schema creation. New schema`local-r1-v3-frames`was provisioned only in this offline copy; original databases were not migrated. New instance inherited clinical/audit records; old session tokens were removed only from this new copy during approved account setup.

Changed: models/frame endpoints, strict schema version and fixture/setup, `r1_integrity.py`,15frame assets, adapter viewer/login logic, focused tests and isolated launch/validation tools. Exact list and test evidence:`R1_EVIDENCE.json`.

Protected source HTML/adapter/database/credential file hashes and all pre-existing service identities matched. No existing service, protected database, archive or earlier credential was modified. Only new8094backend was restarted under exact PID/cwd/argv/database checks.

Remaining limits: schematic previews only; binary MRI storage, real segmentation and ML remain disabled. No new medication/formal-visit entity. Unkeyed MRI creation retains its existing limitation. bert UNKNOWN / NOT VERIFIED; Stage06.4.5 and formal Stage07 remain BLOCKED. No cloud or clinical readiness claim. Stop after18-R1.
