"""Stage 05.1 schema; Assessment/Follow-up/MRI tables arrive in later sprints."""
from datetime import datetime, timezone
from sqlalchemy import String, Integer, Boolean, ForeignKey, DateTime, Text, Date
from sqlalchemy.orm import Mapped, mapped_column
from .database import Base

def utcnow():
    return datetime.now(timezone.utc)

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(220), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class LoginSession(Base):
    __tablename__ = "login_sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[str] = mapped_column(String(9), primary_key=True)
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sex: Mapped[str] = mapped_column(String(24), default="Unknown", nullable=False)
    enroll_date: Mapped[datetime | None] = mapped_column(Date, nullable=True)
    edu_level: Mapped[str] = mapped_column(String(64), default="Unknown")
    edu_years: Mapped[int | None] = mapped_column(Integer)
    language: Mapped[str] = mapped_column(String(32), default="Unknown")
    hypertension: Mapped[str] = mapped_column(String(12), default="Unknown")
    diabetes: Mapped[str] = mapped_column(String(12), default="Unknown")
    stroke: Mapped[str] = mapped_column(String(12), default="Unknown")
    other_history: Mapped[str] = mapped_column(String(48), default="Not recorded")
    staff: Mapped[str] = mapped_column(String(64), default="Coordinator A")
    notes: Mapped[str] = mapped_column(String(240), default="")
    status: Mapped[str] = mapped_column(String(16), default="Draft")
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    actor_user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    actor_role: Mapped[str] = mapped_column(String(32))
    action: Mapped[str] = mapped_column(String(80))
    resource: Mapped[str] = mapped_column(String(100))
    result: Mapped[str] = mapped_column(String(20), default="Success")
    details: Mapped[str] = mapped_column(Text, default="")

# Stage 05.3: append-only saved assessments and clinical confirmations.
# New tables can be created by create_all without altering the existing patient table.
from sqlalchemy import JSON, UniqueConstraint, Index, and_

class Assessment(Base):
    __tablename__ = "assessments"
    __table_args__ = (UniqueConstraint("root_id", "version", name="uq_assessment_root_version"),)
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    root_id: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    parent_id: Mapped[str | None] = mapped_column(ForeignKey("assessments.id"), nullable=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), index=True, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(12), nullable=False, default="Draft")
    date: Mapped[datetime] = mapped_column(Date, nullable=False)
    type: Mapped[str] = mapped_column(String(40), nullable=False, default="Cognitive battery")
    values: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    hypertension: Mapped[str] = mapped_column(String(12), default="Unknown", nullable=False)
    diabetes: Mapped[str] = mapped_column(String(12), default="Unknown", nullable=False)
    stroke: Mapped[str] = mapped_column(String(12), default="Unknown", nullable=False)
    classification: Mapped[str] = mapped_column(String(64), default="Unknown", nullable=False)
    notes: Mapped[str] = mapped_column(String(2000), default="", nullable=False)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

class AssessmentVersion(Base):
    __tablename__ = "assessment_versions"
    __table_args__ = (UniqueConstraint("root_id", "version", name="uq_saved_version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_id: Mapped[str] = mapped_column(ForeignKey("assessments.id"), unique=True, nullable=False)
    root_id: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    snapshot: Mapped[dict] = mapped_column(JSON, nullable=False)
    saved_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    saved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class ClinicalConfirmation(Base):
    __tablename__ = "clinical_confirmations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False)
    rationale: Mapped[str] = mapped_column(String(2000), nullable=False)
    evidence_version_id: Mapped[int] = mapped_column(ForeignKey("assessment_versions.id"), nullable=False)
    confirmed_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    confirmed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class FollowupRecommendation(Base):
    __tablename__ = "followup_recommendations"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), index=True, nullable=False)
    date: Mapped[datetime] = mapped_column(Date, nullable=False)
    time: Mapped[str] = mapped_column(String(5), nullable=False)
    staff: Mapped[str] = mapped_column(String(40), nullable=False)
    notes: Mapped[str] = mapped_column(String(1000), default="", nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="Pending Coordinator Review", nullable=False)
    recommender_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    appointment_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    booked_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    booked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class FollowupAppointment(Base):
    __tablename__ = "followup_appointments"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), index=True, nullable=False)
    date: Mapped[datetime] = mapped_column(Date, nullable=False)
    time: Mapped[str] = mapped_column(String(5), nullable=False)
    staff: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(12), default="Scheduled", nullable=False)
    notes: Mapped[str] = mapped_column(String(1000), default="", nullable=False)
    recommendation_id: Mapped[str | None] = mapped_column(ForeignKey("followup_recommendations.id"), nullable=True)
    booked_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

# Database-level constraints also protect against concurrent requests / replayed booking.
Index("uq_active_staff_slot", FollowupAppointment.staff, FollowupAppointment.date, FollowupAppointment.time,
      unique=True, sqlite_where=(FollowupAppointment.status == "Scheduled"))
Index("uq_active_patient_day", FollowupAppointment.patient_id, FollowupAppointment.date,
      unique=True, sqlite_where=(FollowupAppointment.status == "Scheduled"))
Index("uq_appointment_recommendation", FollowupAppointment.recommendation_id, unique=True,
      sqlite_where=FollowupAppointment.recommendation_id.is_not(None))

# Stage 05.4: MRI metadata, work requests (NOT executed), and metadata-only QC.
# Adding tables is safe for the existing SQLite demo; do not edit baseline tables.
class MRIExam(Base):
    __tablename__ = "mri_exams"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), index=True, nullable=False)
    acquisition_date: Mapped[datetime] = mapped_column(Date, nullable=False)
    sequence: Mapped[str] = mapped_column(String(12), nullable=False)
    file_name: Mapped[str] = mapped_column(String(200), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    notes: Mapped[str] = mapped_column(String(1000), default="", nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="Registered", nullable=False)
    registered_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

class MRIWorkRequest(Base):
    __tablename__ = "mri_work_requests"
    __table_args__ = (UniqueConstraint("mri_exam_id", "kind", name="uq_exam_work_kind"),)
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    mri_exam_id: Mapped[str] = mapped_column(ForeignKey("mri_exams.id"), index=True, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="Pending Integration", nullable=False)
    requested_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class MRIMetadataReview(Base):
    __tablename__ = "mri_metadata_reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mri_exam_id: Mapped[str] = mapped_column(ForeignKey("mri_exams.id"), index=True, nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    notes: Mapped[str] = mapped_column(String(1000), nullable=False)
    reviewed_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

# Stage 06.1: genuine NIfTI binary registrations, stored outside the static web root.
# New standalone table; no destructive migrations to Stage 05 tables.
class MRIUploadedFile(Base):
    __tablename__ = "mri_uploaded_files"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    mri_exam_id: Mapped[str] = mapped_column(ForeignKey("mri_exams.id"), unique=True, nullable=False)
    original_filename: Mapped[str] = mapped_column(String(200), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    shape: Mapped[list] = mapped_column(JSON, nullable=False)
    voxel_spacing_mm: Mapped[list] = mapped_column(JSON, nullable=False)
    dtype_code: Mapped[int] = mapped_column(Integer, nullable=False)
    bitpix: Mapped[int] = mapped_column(Integer, nullable=False)
    byte_order: Mapped[str] = mapped_column(String(8), nullable=False)
    qform_code: Mapped[int] = mapped_column(Integer, nullable=False)
    sform_code: Mapped[int] = mapped_column(Integer, nullable=False)
    orientation_warning: Mapped[str | None] = mapped_column(String(200), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="Validated", nullable=False)
    uploaded_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

# Stage 06.3.5: DRY-RUN ONLY worker jobs. No subprocess is launched by HTTP handlers.
# Separate table preserves the legacy MRIWorkRequest 'Pending Integration' semantics.
class FreeSurferDryRunJob(Base):
    __tablename__ = "freesurfer_dry_run_jobs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    work_request_id: Mapped[str] = mapped_column(ForeignKey("mri_work_requests.id"), unique=True, nullable=False)
    mri_exam_id: Mapped[str] = mapped_column(ForeignKey("mri_exams.id"), index=True, nullable=False)
    upload_id: Mapped[str] = mapped_column(ForeignKey("mri_uploaded_files.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="Queued", nullable=False)
    input_readiness: Mapped[str] = mapped_column(String(48), default="Not Checked", nullable=False)
    summary: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    checks: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    command_preview: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# Stage 06.4.3 — Technical FreeSurfer reference-only biomarkers.
# Intentionally NO patient_id or mri_exam_id FK: never attribute bert to a patient.
from sqlalchemy import CheckConstraint, text

class FreeSurferReferenceBiomarker(Base):
    __tablename__ = "freesurfer_reference_biomarkers"
    __table_args__ = (
        UniqueConstraint("source_type", "source_subject", name="uq_reference_subject"),
        UniqueConstraint("source_stats_fingerprint", name="uq_reference_stats_sha"),
        CheckConstraint("source_type = 'freesurfer_bundled_sample'", name="ck_reference_sample_only"),
        CheckConstraint("clinical_use = 0", name="ck_reference_not_clinical"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_subject: Mapped[str] = mapped_column(String(120), nullable=False)
    parser_version: Mapped[str] = mapped_column(String(16), nullable=False)
    source_stats_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    source_stats_provenance: Mapped[dict] = mapped_column(JSON, nullable=False)
    biomarkers: Mapped[dict] = mapped_column(JSON, nullable=False)
    warnings: Mapped[list] = mapped_column(JSON, nullable=False)
    clinical_use: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class PatientAccessGrant(Base):
    """Explicit administrator authorization; no inference from clinical attribution."""
    __tablename__ = "patient_access_grants"
    __table_args__ = (
        CheckConstraint("status IN ('Active','Revoked')", name="ck_patient_grant_status"),
        CheckConstraint("(status = 'Active' AND revoked_by_id IS NULL AND revoked_at IS NULL) OR "
                        "(status = 'Revoked' AND revoked_by_id IS NOT NULL AND revoked_at IS NOT NULL)",
                        name="ck_patient_grant_revocation"),
        Index("uq_active_patient_clinician_grant", "patient_id", "clinician_id", unique=True,
              sqlite_where=text("status = 'Active'")),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), nullable=False, index=True)
    clinician_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="Active")
    authorized_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    authorized_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    revoked_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    reason: Mapped[str] = mapped_column(String(500), nullable=False)


class MRIPreviewImage(Base):
    """Read-only illustrative phantom reference; never an acquired MRI measurement."""
    __tablename__ = 'mri_preview_images'
    __table_args__ = (
        UniqueConstraint('mri_exam_id','plane',name='uq_preview_exam_plane'),
        CheckConstraint("plane IN ('axial','coronal','sagittal')",name='ck_preview_plane'),
        CheckConstraint("source_kind = 'synthetic_phantom'",name='ck_preview_synthetic'),
        CheckConstraint("asset_key IN ('phantom_axial_v1.png','phantom_coronal_v1.png','phantom_sagittal_v1.png')",name='ck_preview_asset'),
        CheckConstraint('length(sha256)=64',name='ck_preview_hash'),
    )
    id: Mapped[str] = mapped_column(String(40),primary_key=True)
    mri_exam_id: Mapped[str] = mapped_column(ForeignKey('mri_exams.id'),index=True,nullable=False)
    plane: Mapped[str] = mapped_column(String(12),nullable=False)
    asset_key: Mapped[str] = mapped_column(String(80),nullable=False)
    sha256: Mapped[str] = mapped_column(String(64),nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32),nullable=False,default='synthetic_phantom')


class MRIPreviewFrame(Base):
    __tablename__='mri_preview_frames'
    __table_args__=(UniqueConstraint('preview_id','slice_index',name='uq_preview_slice'),CheckConstraint('slice_index >= 0 AND slice_index < 5',name='ck_frame_index'),CheckConstraint('length(sha256)=64',name='ck_frame_hash'))
    id: Mapped[str]=mapped_column(String(100),primary_key=True)
    preview_id: Mapped[str]=mapped_column(ForeignKey('mri_preview_images.id'),nullable=False,index=True)
    slice_index: Mapped[int]=mapped_column(Integer,nullable=False)
    asset_key: Mapped[str]=mapped_column(String(100),nullable=False)
    sha256: Mapped[str]=mapped_column(String(64),nullable=False)
