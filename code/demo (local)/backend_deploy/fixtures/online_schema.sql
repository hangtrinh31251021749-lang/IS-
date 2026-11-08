CREATE TABLE assessment_versions (
	id INTEGER NOT NULL, 
	assessment_id VARCHAR(40) NOT NULL, 
	root_id VARCHAR(40) NOT NULL, 
	patient_id VARCHAR(9) NOT NULL, 
	version INTEGER NOT NULL, 
	snapshot JSON NOT NULL, 
	saved_by_id INTEGER NOT NULL, 
	saved_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_saved_version UNIQUE (root_id, version), 
	UNIQUE (assessment_id), 
	FOREIGN KEY(assessment_id) REFERENCES assessments (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(saved_by_id) REFERENCES users (id)
);
CREATE TABLE assessments (
	id VARCHAR(40) NOT NULL, 
	root_id VARCHAR(40) NOT NULL, 
	parent_id VARCHAR(40), 
	patient_id VARCHAR(9) NOT NULL, 
	version INTEGER NOT NULL, 
	status VARCHAR(12) NOT NULL, 
	date DATE NOT NULL, 
	type VARCHAR(40) NOT NULL, 
	"values" JSON NOT NULL, 
	hypertension VARCHAR(12) NOT NULL, 
	diabetes VARCHAR(12) NOT NULL, 
	stroke VARCHAR(12) NOT NULL, 
	classification VARCHAR(64) NOT NULL, 
	notes VARCHAR(2000) NOT NULL, 
	created_by_id INTEGER NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_assessment_root_version UNIQUE (root_id, version), 
	FOREIGN KEY(parent_id) REFERENCES assessments (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(created_by_id) REFERENCES users (id)
);
CREATE TABLE audit_events (
	id INTEGER NOT NULL, 
	timestamp DATETIME NOT NULL, 
	actor_user_id INTEGER NOT NULL, 
	actor_role VARCHAR(32) NOT NULL, 
	action VARCHAR(80) NOT NULL, 
	resource VARCHAR(100) NOT NULL, 
	result VARCHAR(20) NOT NULL, 
	details TEXT NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(actor_user_id) REFERENCES users (id)
);
CREATE TABLE clinical_confirmations (
	id INTEGER NOT NULL, 
	patient_id VARCHAR(9) NOT NULL, 
	status VARCHAR(64) NOT NULL, 
	rationale VARCHAR(2000) NOT NULL, 
	evidence_version_id INTEGER NOT NULL, 
	confirmed_by_id INTEGER NOT NULL, 
	confirmed_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(evidence_version_id) REFERENCES assessment_versions (id), 
	FOREIGN KEY(confirmed_by_id) REFERENCES users (id)
);
CREATE TABLE followup_appointments (
	id VARCHAR(40) NOT NULL, 
	patient_id VARCHAR(9) NOT NULL, 
	date DATE NOT NULL, 
	time VARCHAR(5) NOT NULL, 
	staff VARCHAR(40) NOT NULL, 
	status VARCHAR(12) NOT NULL, 
	notes VARCHAR(1000) NOT NULL, 
	recommendation_id VARCHAR(40), 
	booked_by_id INTEGER NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(recommendation_id) REFERENCES followup_recommendations (id), 
	FOREIGN KEY(booked_by_id) REFERENCES users (id)
);
CREATE TABLE followup_recommendations (
	id VARCHAR(40) NOT NULL, 
	patient_id VARCHAR(9) NOT NULL, 
	date DATE NOT NULL, 
	time VARCHAR(5) NOT NULL, 
	staff VARCHAR(40) NOT NULL, 
	notes VARCHAR(1000) NOT NULL, 
	status VARCHAR(40) NOT NULL, 
	recommender_id INTEGER NOT NULL, 
	appointment_id VARCHAR(40), 
	booked_by_id INTEGER, 
	booked_at DATETIME, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(recommender_id) REFERENCES users (id), 
	FOREIGN KEY(booked_by_id) REFERENCES users (id)
);
CREATE TABLE freesurfer_dry_run_jobs (
	id VARCHAR(40) NOT NULL, 
	work_request_id VARCHAR(40) NOT NULL, 
	mri_exam_id VARCHAR(40) NOT NULL, 
	upload_id VARCHAR(40) NOT NULL, 
	status VARCHAR(32) NOT NULL, 
	input_readiness VARCHAR(48) NOT NULL, 
	summary VARCHAR(500) NOT NULL, 
	checks JSON NOT NULL, 
	command_preview JSON NOT NULL, 
	created_by_id INTEGER NOT NULL, 
	created_at DATETIME NOT NULL, 
	started_at DATETIME, 
	finished_at DATETIME, 
	PRIMARY KEY (id), 
	UNIQUE (work_request_id), 
	FOREIGN KEY(work_request_id) REFERENCES mri_work_requests (id), 
	FOREIGN KEY(mri_exam_id) REFERENCES mri_exams (id), 
	FOREIGN KEY(upload_id) REFERENCES mri_uploaded_files (id), 
	FOREIGN KEY(created_by_id) REFERENCES users (id)
);
CREATE TABLE freesurfer_reference_biomarkers (
	id INTEGER NOT NULL, 
	source_type VARCHAR(64) NOT NULL, 
	source_subject VARCHAR(120) NOT NULL, 
	parser_version VARCHAR(16) NOT NULL, 
	source_stats_fingerprint VARCHAR(64) NOT NULL, 
	source_stats_provenance JSON NOT NULL, 
	biomarkers JSON NOT NULL, 
	warnings JSON NOT NULL, 
	clinical_use BOOLEAN NOT NULL, 
	imported_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_reference_subject UNIQUE (source_type, source_subject), 
	CONSTRAINT uq_reference_stats_sha UNIQUE (source_stats_fingerprint), 
	CONSTRAINT ck_reference_sample_only CHECK (source_type = 'freesurfer_bundled_sample'), 
	CONSTRAINT ck_reference_not_clinical CHECK (clinical_use = 0)
);
CREATE TABLE login_sessions (
	token_hash VARCHAR(64) NOT NULL, 
	user_id INTEGER NOT NULL, 
	expires_at DATETIME NOT NULL, 
	PRIMARY KEY (token_hash), 
	FOREIGN KEY(user_id) REFERENCES users (id)
);
CREATE TABLE mri_exams (
	id VARCHAR(40) NOT NULL, 
	patient_id VARCHAR(9) NOT NULL, 
	acquisition_date DATE NOT NULL, 
	sequence VARCHAR(12) NOT NULL, 
	file_name VARCHAR(200) NOT NULL, 
	file_size_bytes INTEGER NOT NULL, 
	sha256 VARCHAR(64), 
	notes VARCHAR(1000) NOT NULL, 
	status VARCHAR(16) NOT NULL, 
	registered_by_id INTEGER NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(registered_by_id) REFERENCES users (id)
);
CREATE TABLE mri_metadata_reviews (
	id INTEGER NOT NULL, 
	mri_exam_id VARCHAR(40) NOT NULL, 
	decision VARCHAR(32) NOT NULL, 
	notes VARCHAR(1000) NOT NULL, 
	reviewed_by_id INTEGER NOT NULL, 
	reviewed_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(mri_exam_id) REFERENCES mri_exams (id), 
	FOREIGN KEY(reviewed_by_id) REFERENCES users (id)
);
CREATE TABLE mri_uploaded_files (
	id VARCHAR(40) NOT NULL, 
	mri_exam_id VARCHAR(40) NOT NULL, 
	original_filename VARCHAR(200) NOT NULL, 
	stored_filename VARCHAR(80) NOT NULL, 
	file_size_bytes INTEGER NOT NULL, 
	sha256 VARCHAR(64) NOT NULL, 
	shape JSON NOT NULL, 
	voxel_spacing_mm JSON NOT NULL, 
	dtype_code INTEGER NOT NULL, 
	bitpix INTEGER NOT NULL, 
	byte_order VARCHAR(8) NOT NULL, 
	qform_code INTEGER NOT NULL, 
	sform_code INTEGER NOT NULL, 
	orientation_warning VARCHAR(200), 
	status VARCHAR(24) NOT NULL, 
	uploaded_by_id INTEGER NOT NULL, 
	uploaded_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (mri_exam_id), 
	FOREIGN KEY(mri_exam_id) REFERENCES mri_exams (id), 
	UNIQUE (stored_filename), 
	FOREIGN KEY(uploaded_by_id) REFERENCES users (id)
);
CREATE TABLE mri_work_requests (
	id VARCHAR(40) NOT NULL, 
	mri_exam_id VARCHAR(40) NOT NULL, 
	kind VARCHAR(32) NOT NULL, 
	status VARCHAR(32) NOT NULL, 
	requested_by_id INTEGER NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_exam_work_kind UNIQUE (mri_exam_id, kind), 
	FOREIGN KEY(mri_exam_id) REFERENCES mri_exams (id), 
	FOREIGN KEY(requested_by_id) REFERENCES users (id)
);
CREATE TABLE patient_access_grants (
id INTEGER NOT NULL,
patient_id VARCHAR(9) NOT NULL,
clinician_id INTEGER NOT NULL,
status VARCHAR(16) NOT NULL,
authorized_by_id INTEGER NOT NULL,
authorized_at DATETIME NOT NULL,
revoked_by_id INTEGER,
revoked_at DATETIME,
reason VARCHAR(500) NOT NULL,
PRIMARY KEY (id),
CONSTRAINT ck_patient_grant_status CHECK (status IN ('Active','Revoked')),
CONSTRAINT ck_patient_grant_revocation CHECK ((status = 'Active' AND revoked_by_id IS NULL AND revoked_at IS NULL) OR (status = 'Revoked' AND revoked_by_id IS NOT NULL AND revoked_at IS NOT NULL)),
FOREIGN KEY(patient_id) REFERENCES patients (id),
FOREIGN KEY(clinician_id) REFERENCES users (id),
FOREIGN KEY(authorized_by_id) REFERENCES users (id),
FOREIGN KEY(revoked_by_id) REFERENCES users (id)
);
CREATE TABLE patients (
	id VARCHAR(9) NOT NULL, 
	age INTEGER, 
	sex VARCHAR(24) NOT NULL, 
	enroll_date DATE, 
	edu_level VARCHAR(64) NOT NULL, 
	edu_years INTEGER, 
	language VARCHAR(32) NOT NULL, 
	hypertension VARCHAR(12) NOT NULL, 
	diabetes VARCHAR(12) NOT NULL, 
	stroke VARCHAR(12) NOT NULL, 
	other_history VARCHAR(48) NOT NULL, 
	staff VARCHAR(64) NOT NULL, 
	notes VARCHAR(240) NOT NULL, 
	status VARCHAR(16) NOT NULL, 
	archived BOOLEAN NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id)
);
CREATE TABLE users (
	id INTEGER NOT NULL, 
	email VARCHAR(254) NOT NULL, 
	display_name VARCHAR(120) NOT NULL, 
	password_hash VARCHAR(220) NOT NULL, 
	role VARCHAR(32) NOT NULL, 
	active BOOLEAN NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id)
);
CREATE INDEX ix_assessment_versions_root_id ON assessment_versions (root_id);
CREATE INDEX ix_assessments_patient_id ON assessments (patient_id);
CREATE INDEX ix_assessments_root_id ON assessments (root_id);
CREATE INDEX ix_audit_events_actor_user_id ON audit_events (actor_user_id);
CREATE INDEX ix_clinical_confirmations_patient_id ON clinical_confirmations (patient_id);
CREATE INDEX ix_followup_appointments_patient_id ON followup_appointments (patient_id);
CREATE INDEX ix_followup_recommendations_patient_id ON followup_recommendations (patient_id);
CREATE INDEX ix_freesurfer_dry_run_jobs_mri_exam_id ON freesurfer_dry_run_jobs (mri_exam_id);
CREATE INDEX ix_login_sessions_user_id ON login_sessions (user_id);
CREATE INDEX ix_mri_exams_patient_id ON mri_exams (patient_id);
CREATE INDEX ix_mri_metadata_reviews_mri_exam_id ON mri_metadata_reviews (mri_exam_id);
CREATE INDEX ix_mri_work_requests_mri_exam_id ON mri_work_requests (mri_exam_id);
CREATE INDEX ix_patient_access_grants_clinician_id ON patient_access_grants (clinician_id);
CREATE INDEX ix_patient_access_grants_patient_id ON patient_access_grants (patient_id);
CREATE UNIQUE INDEX ix_users_email ON users (email);
CREATE UNIQUE INDEX uq_active_patient_clinician_grant ON patient_access_grants (patient_id, clinician_id) WHERE status = 'Active';
CREATE UNIQUE INDEX uq_active_patient_day ON followup_appointments (patient_id, date) WHERE status = 'Scheduled';
CREATE UNIQUE INDEX uq_active_staff_slot ON followup_appointments (staff, date, time) WHERE status = 'Scheduled';
CREATE UNIQUE INDEX uq_appointment_recommendation ON followup_appointments (recommendation_id) WHERE recommendation_id IS NOT NULL;
CREATE TABLE mri_preview_images (
 id VARCHAR(40) NOT NULL PRIMARY KEY,
 mri_exam_id VARCHAR(40) NOT NULL REFERENCES mri_exams(id),
 plane VARCHAR(12) NOT NULL,asset_key VARCHAR(80) NOT NULL,sha256 VARCHAR(64) NOT NULL,
 source_kind VARCHAR(32) NOT NULL DEFAULT 'synthetic_phantom',
 CONSTRAINT uq_preview_exam_plane UNIQUE(mri_exam_id,plane),
 CONSTRAINT ck_preview_plane CHECK(plane IN ('axial','coronal','sagittal')),
 CONSTRAINT ck_preview_synthetic CHECK(source_kind='synthetic_phantom'),
 CONSTRAINT ck_preview_asset CHECK(asset_key IN ('phantom_axial_v1.png','phantom_coronal_v1.png','phantom_sagittal_v1.png')),
 CONSTRAINT ck_preview_hash CHECK(length(sha256)=64)
);
CREATE INDEX ix_mri_preview_images_mri_exam_id ON mri_preview_images(mri_exam_id);

CREATE TABLE mri_preview_frames(id VARCHAR(100) PRIMARY KEY NOT NULL,preview_id VARCHAR(40) NOT NULL REFERENCES mri_preview_images(id),slice_index INTEGER NOT NULL CHECK(slice_index>=0 AND slice_index<5),asset_key VARCHAR(100)NOT NULL,sha256 VARCHAR(64)NOT NULL CHECK(length(sha256)=64),CONSTRAINT uq_preview_slice UNIQUE(preview_id,slice_index));
CREATE INDEX ix_mri_preview_frames_preview_id ON mri_preview_frames(preview_id);
-- R1_RELATIONAL_GUARDS
CREATE TRIGGER IF NOT EXISTS r1_assessment_versions_insert BEFORE INSERT ON assessment_versions WHEN NOT EXISTS(SELECT 1 FROM assessments a WHERE a.id=NEW.assessment_id AND a.patient_id=NEW.patient_id AND a.root_id=NEW.root_id AND a.version=NEW.version AND a.status='Saved') BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_assessment_versions_update BEFORE UPDATE ON assessment_versions WHEN NOT EXISTS(SELECT 1 FROM assessments a WHERE a.id=NEW.assessment_id AND a.patient_id=NEW.patient_id AND a.root_id=NEW.root_id AND a.version=NEW.version AND a.status='Saved') BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_assessments_insert BEFORE INSERT ON assessments WHEN NEW.parent_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM assessments p WHERE p.id=NEW.parent_id AND p.patient_id=NEW.patient_id AND p.root_id=NEW.root_id AND p.version+1=NEW.version) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_assessments_update BEFORE UPDATE ON assessments WHEN NEW.parent_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM assessments p WHERE p.id=NEW.parent_id AND p.patient_id=NEW.patient_id AND p.root_id=NEW.root_id AND p.version+1=NEW.version) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_clinical_confirmations_insert BEFORE INSERT ON clinical_confirmations WHEN NEW.evidence_version_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM assessment_versions v WHERE v.id=NEW.evidence_version_id AND v.patient_id=NEW.patient_id) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_clinical_confirmations_update BEFORE UPDATE ON clinical_confirmations WHEN NEW.evidence_version_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM assessment_versions v WHERE v.id=NEW.evidence_version_id AND v.patient_id=NEW.patient_id) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_followup_appointments_insert BEFORE INSERT ON followup_appointments WHEN NEW.recommendation_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM followup_recommendations r WHERE r.id=NEW.recommendation_id AND r.patient_id=NEW.patient_id) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_followup_appointments_update BEFORE UPDATE ON followup_appointments WHEN NEW.recommendation_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM followup_recommendations r WHERE r.id=NEW.recommendation_id AND r.patient_id=NEW.patient_id) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_patient_access_grants_insert BEFORE INSERT ON patient_access_grants WHEN NOT EXISTS(SELECT 1 FROM users u WHERE u.id=NEW.clinician_id AND u.role IN('clinical_staff','neurologist')) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;
CREATE TRIGGER IF NOT EXISTS r1_patient_access_grants_update BEFORE UPDATE ON patient_access_grants WHEN NOT EXISTS(SELECT 1 FROM users u WHERE u.id=NEW.clinician_id AND u.role IN('clinical_staff','neurologist')) BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;