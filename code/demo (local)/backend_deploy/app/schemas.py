from __future__ import annotations
from datetime import date, datetime
import datetime as dt
from typing import Literal
from pydantic import BaseModel, ConfigDict, EmailStr, Field

Role = Literal["clinical_staff", "neurologist", "data_analyst", "administrator"]
YNU = Literal["Unknown", "Yes", "No"]
Sex = Literal["Unknown", "Female", "Male", "Not recorded"]

class LoginIn(BaseModel):
    email: EmailStr
    password: str

class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: EmailStr
    display_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=8)
    role: Role

class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: EmailStr
    display_name: str
    role: Role
    active: bool

class PatientFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: int | None = Field(default=None, ge=40, le=105)
    sex: Sex = "Unknown"
    enroll_date: date | None = None
    edu_level: Literal["Unknown", "Primary", "Secondary", "Post-secondary / vocational", "Undergraduate degree", "Postgraduate degree"] = "Unknown"
    edu_years: int | None = Field(default=None, ge=0, le=30)
    language: Literal["Unknown", "English", "Vietnamese", "Spanish", "French", "Mandarin", "Other"] = "Unknown"
    hypertension: YNU = "Unknown"
    diabetes: YNU = "Unknown"
    stroke: YNU = "Unknown"
    other_history: Literal["Not recorded", "None reported", "Present – see notes", "Unknown"] = "Not recorded"
    staff: Literal["Coordinator A", "Coordinator B", "Coordinator C"] = "Coordinator A"
    notes: str = Field(default="", max_length=240)

class PatientCreate(PatientFields):
    id: str = Field(pattern=r"^MCI-[0-9]{5}$")

class PatientUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: int | None = Field(default=None, ge=40, le=105)
    sex: Sex | None = None
    enroll_date: date | None = None
    edu_level: Literal["Unknown", "Primary", "Secondary", "Post-secondary / vocational", "Undergraduate degree", "Postgraduate degree"] | None = None
    edu_years: int | None = Field(default=None, ge=0, le=30)
    language: Literal["Unknown", "English", "Vietnamese", "Spanish", "French", "Mandarin", "Other"] | None = None
    hypertension: YNU | None = None
    diabetes: YNU | None = None
    stroke: YNU | None = None
    other_history: Literal["Not recorded", "None reported", "Present – see notes", "Unknown"] | None = None
    staff: Literal["Coordinator A", "Coordinator B", "Coordinator C"] | None = None
    notes: str | None = Field(default=None, max_length=240)

class PatientOut(PatientFields):
    model_config = ConfigDict(from_attributes=True)
    id: str
    status: str
    created_at: datetime
    updated_at: datetime

class AuditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    timestamp: datetime
    actor_user_id: int
    actor_role: Role
    action: str
    resource: str
    result: str
    details: str

# Stage 05.3 — synthetic Clinical Workflow DTOs. Derived COG_ZSCORE is read-only / absent.
from pydantic import field_validator, model_validator

_MEASURE_RULES = {"MMSE": (0, 30, 1), "MOCA": (0, 30, 1), "CDRSB": (0, 18, 0.5),
                  "ANIMALS": (0, None, 1), "TRAILA": (0, None, 1), "TRAILB": (0, None, 1)}
Staff = Literal["Coordinator A", "Coordinator B", "Coordinator C"]
AssessmentType = Literal["Cognitive battery", "Medical history"]
Classification = Literal["Unknown", "MCI (staff-recorded)", "No MCI (staff-recorded)", "Referred for clinician review"]
ClinicalStatus = Literal["Cognitively Normal (CN)", "Mild Cognitive Impairment (MCI)", "Dementia", "Inconclusive / Further review required"]

class Measurement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    v: float | None = Field(default=None, allow_inf_nan=False)
    reason: Literal["Not recorded", "Unknown"] = "Not recorded"


def validate_values(values: dict[str, Measurement]) -> dict[str, Measurement]:
    for key, measurement in values.items():
        if key not in _MEASURE_RULES:
            raise ValueError(f"Unknown source measure {key}; derived scores cannot be entered")
        if measurement.v is not None:
            low, high, step = _MEASURE_RULES[key]
            v = measurement.v
            if v < low or (high is not None and v > high) or abs(round(v / step) * step - v) > 1e-8:
                raise ValueError(f"{key} is outside its valid range or step")
    return values

class AssessmentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    type: AssessmentType = "Cognitive battery"
    values: dict[str, Measurement] = Field(default_factory=dict)
    hypertension: YNU = "Unknown"
    diabetes: YNU = "Unknown"
    stroke: YNU = "Unknown"
    classification: Classification = "Unknown"
    notes: str = Field(default="", max_length=2000)

    @field_validator("values")
    @classmethod
    def valid_values(cls, values):
        return validate_values(values)

class AssessmentPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: dt.date | None = None
    type: AssessmentType | None = None
    values: dict[str, Measurement] | None = None
    hypertension: YNU | None = None
    diabetes: YNU | None = None
    stroke: YNU | None = None
    classification: Classification | None = None
    notes: str | None = Field(default=None, max_length=2000)

    @field_validator("values")
    @classmethod
    def valid_values(cls, values):
        return validate_values(values) if values is not None else None

class AssessmentOut(AssessmentCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    root_id: str
    parent_id: str | None
    patient_id: str
    version: int
    status: Literal["Draft", "Saved"]
    created_by_id: int
    created_at: datetime
    updated_at: datetime

class AssessmentVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    assessment_id: str
    root_id: str
    patient_id: str
    version: int
    snapshot: dict
    saved_by_id: int
    saved_at: datetime

class ClinicalConfirmationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: ClinicalStatus
    rationale: str = Field(min_length=5, max_length=2000)
    reviewed_source_records: Literal[True]

    @field_validator("rationale")
    @classmethod
    def valid_rationale(cls, value: str):
        clean = value.strip()
        if len(clean) < 5:
            raise ValueError("Clinical rationale must contain at least five non-space characters")
        return clean

class ClinicalConfirmationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    patient_id: str
    status: ClinicalStatus
    rationale: str
    evidence_version_id: int
    confirmed_by_id: int
    confirmed_at: datetime

class RecommendationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    time: str = Field(pattern=r"^(0[7-9]|1[0-8]):(00|30)$")
    staff: Staff
    notes: str = Field(default="", max_length=1000)

class RecommendationOut(RecommendationCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    patient_id: str
    status: Literal["Pending Coordinator Review", "Appointment Booked"]
    recommender_id: int
    appointment_id: str | None
    booked_by_id: int | None
    booked_at: datetime | None
    created_at: datetime

class AppointmentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    time: str = Field(pattern=r"^(0[7-9]|1[0-8]):(00|30)$")
    staff: Staff
    notes: str = Field(default="", max_length=1000)
    recommendation_id: str | None = None

class AppointmentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["Completed", "Cancelled", "No-show"]

class AppointmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    patient_id: str
    date: date
    time: str
    staff: Staff
    notes: str
    status: Literal["Scheduled", "Completed", "Cancelled", "No-show"]
    recommendation_id: str | None
    booked_by_id: int
    created_at: datetime
    updated_at: datetime

# Stage 05.4: ONLY metadata. No raw image upload, preprocessing or clinical MRI QC.
class MRIExamCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    acquisition_date: date
    sequence: Literal["T1w", "T2w", "FLAIR", "Other"]
    file_name: str = Field(min_length=5, max_length=200)
    file_size_bytes: int = Field(ge=1, le=1000000000000)
    sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    notes: str = Field(default="", max_length=1000)

    @field_validator("file_name")
    @classmethod
    def safe_basename(cls, name: str):
        import re
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.nii(?:\.gz)?", name, flags=re.IGNORECASE):
            raise ValueError("Provide a basename ending in .nii or .nii.gz (no paths)")
        if ".." in name:
            raise ValueError("Filename cannot contain '..'")
        return name

class MRIExamUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    notes: str = Field(max_length=1000)

class MRIExamOut(MRIExamCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    patient_id: str
    status: Literal["Registered", "Archived"]
    registered_by_id: int
    created_at: datetime
    updated_at: datetime

class MRIWorkCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["FreeSurfer", "NIfTI Header Validation"]

class MRIWorkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    mri_exam_id: str
    kind: Literal["FreeSurfer", "NIfTI Header Validation"]
    status: Literal["Pending Integration"]
    requested_by_id: int
    created_at: datetime
    prerequisites: str = (
        "Request record only; source-file availability is not verified here. "
        "The separate FreeSurfer dry-run requires T1w MRI metadata and a validated NIfTI upload. "
        "A request does not queue a job, start processing, or certify segmentation."
    )

class MRIMetadataReviewFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["Metadata Verified", "Needs Correction"]
    notes: str = Field(min_length=5, max_length=1000)

class MRIMetadataReviewCreate(MRIMetadataReviewFields):
    # Default allows a deliberate HTTP 428 instead of generic body-validation 422.
    expected_review_id: int | None = Field(default=None, ge=1,
        description='REQUIRED precondition: explicitly send null for unreviewed or the latest review ID. Omission is rejected with HTTP 428.')

class MRIMetadataReviewOut(MRIMetadataReviewFields):
    model_config = ConfigDict(from_attributes=True)
    id: int
    mri_exam_id: str
    reviewed_by_id: int
    reviewed_at: datetime

class UserActiveUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    active: bool

class AdminOverviewOut(BaseModel):
    active_users: int
    active_patients: int
    saved_assessment_versions: int
    mri_metadata_records: int
    mri_work_requests_not_executed: int
    clinical_confirmations: int
    appointments: int
    audit_events: int

class AnalystCohortSummaryOut(BaseModel):
    suppressed: bool
    minimum_cohort_size: int
    active_patients: int | None
    mri_metadata_records: int | None
