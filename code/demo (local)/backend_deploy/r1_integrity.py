"""Comprehensive whole-database relational audit, not sampled patient checking."""
import json,sqlite3,hashlib
from pathlib import Path
from contextlib import closing
QUERIES={
'duplicate_patient_ids':"SELECT id FROM patients GROUP BY id HAVING count(*)>1",
'duplicate_user_emails':"SELECT lower(email)FROM users GROUP BY lower(email)HAVING count(*)>1",
'duplicate_assessment_identity':"SELECT root_id,version FROM assessments GROUP BY root_id,version HAVING count(*)>1",
'duplicate_saved_version':"SELECT root_id,version FROM assessment_versions GROUP BY root_id,version HAVING count(*)>1",
'version_assessment_mismatch':"SELECT v.id FROM assessment_versions v JOIN assessments a ON a.id=v.assessment_id WHERE a.patient_id!=v.patient_id OR a.root_id!=v.root_id OR a.version!=v.version OR a.status!='Saved'",
'saved_without_version':"SELECT a.id FROM assessments a WHERE a.status='Saved' AND NOT EXISTS(SELECT 1 FROM assessment_versions v WHERE v.assessment_id=a.id)",
'cross_patient_assessment_root':"SELECT root_id FROM assessments GROUP BY root_id HAVING count(DISTINCT patient_id)>1",
'parent_chain_mismatch':"SELECT a.id FROM assessments a JOIN assessments p ON p.id=a.parent_id WHERE a.patient_id!=p.patient_id OR a.root_id!=p.root_id OR a.version!=p.version+1",
'confirmation_patient_mismatch':"SELECT c.id FROM clinical_confirmations c JOIN assessment_versions v ON v.id=c.evidence_version_id WHERE c.patient_id!=v.patient_id",
'followup_patient_mismatch':"SELECT f.id FROM followup_appointments f JOIN followup_recommendations r ON r.id=f.recommendation_id WHERE f.patient_id!=r.patient_id",
'duplicate_active_grant':"SELECT patient_id,clinician_id FROM patient_access_grants WHERE status='Active'GROUP BY patient_id,clinician_id HAVING count(*)>1",
'invalid_grant_role':"SELECT g.id FROM patient_access_grants g JOIN users u ON u.id=g.clinician_id WHERE u.role NOT IN('clinical_staff','neurologist')",
'duplicate_work_request':"SELECT mri_exam_id,kind FROM mri_work_requests GROUP BY mri_exam_id,kind HAVING count(*)>1",
'duplicate_preview_plane':"SELECT mri_exam_id,plane FROM mri_preview_images GROUP BY mri_exam_id,plane HAVING count(*)>1",
'invalid_review_role':"SELECT r.id FROM mri_metadata_reviews r JOIN users u ON u.id=r.reviewed_by_id WHERE u.role!='neurologist'",
'review_before_exam':"SELECT r.id FROM mri_metadata_reviews r JOIN mri_exams e ON e.id=r.mri_exam_id WHERE r.reviewed_at<e.created_at",
'save_before_assessment_creation':"SELECT v.id FROM assessment_versions v JOIN assessments a ON a.id=v.assessment_id WHERE v.saved_at<a.created_at",
}
GUARDS=[]
for table,condition in [
('assessment_versions',"NOT EXISTS(SELECT 1 FROM assessments a WHERE a.id=NEW.assessment_id AND a.patient_id=NEW.patient_id AND a.root_id=NEW.root_id AND a.version=NEW.version AND a.status='Saved')"),
('assessments',"NEW.parent_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM assessments p WHERE p.id=NEW.parent_id AND p.patient_id=NEW.patient_id AND p.root_id=NEW.root_id AND p.version+1=NEW.version)"),
('clinical_confirmations',"NEW.evidence_version_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM assessment_versions v WHERE v.id=NEW.evidence_version_id AND v.patient_id=NEW.patient_id)"),
('followup_appointments',"NEW.recommendation_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM followup_recommendations r WHERE r.id=NEW.recommendation_id AND r.patient_id=NEW.patient_id)"),
('patient_access_grants',"NOT EXISTS(SELECT 1 FROM users u WHERE u.id=NEW.clinician_id AND u.role IN('clinical_staff','neurologist'))")]:
 for event in['INSERT','UPDATE']:
  GUARDS.append(f"CREATE TRIGGER IF NOT EXISTS r1_{table}_{event.lower()} BEFORE {event} ON {table} WHEN {condition} BEGIN SELECT RAISE(ABORT,'R1 relational association mismatch'); END;")
GUARD_SQL='\n'.join(GUARDS)
FRAME_SQL='''CREATE TABLE mri_preview_frames(id VARCHAR(100) PRIMARY KEY NOT NULL,preview_id VARCHAR(40) NOT NULL REFERENCES mri_preview_images(id),slice_index INTEGER NOT NULL CHECK(slice_index>=0 AND slice_index<5),asset_key VARCHAR(100)NOT NULL,sha256 VARCHAR(64)NOT NULL CHECK(length(sha256)=64),CONSTRAINT uq_preview_slice UNIQUE(preview_id,slice_index));
CREATE INDEX ix_mri_preview_frames_preview_id ON mri_preview_frames(preview_id);'''
def audit(path):
 with closing(sqlite3.connect(Path(path).as_uri()+'?mode=ro',uri=True))as c:
  c.execute('BEGIN');names=[x[0]for x in c.execute("SELECT name FROM sqlite_master WHERE type='table'")];matrix={t:{'rows':c.execute('SELECT count(*)FROM "'+t+'"').fetchone()[0],'primary_key':[x[1]for x in c.execute('PRAGMA table_info("'+t+'")')if x[5]],'foreign_keys':[{'from':x[3],'table':x[2],'to':x[4]}for x in c.execute('PRAGMA foreign_key_list("'+t+'")')]}for t in names}
  checks={k:[list(x)for x in c.execute(q).fetchall()]for k,q in QUERIES.items()}
  if 'mri_preview_frames'in names:checks['duplicate_frame_index']=[list(x)for x in c.execute('SELECT preview_id,slice_index FROM mri_preview_frames GROUP BY preview_id,slice_index HAVING count(*)>1')]
  mismatches=[];c.row_factory=sqlite3.Row
  for v in c.execute('SELECT *FROM assessment_versions').fetchall():
   a=c.execute('SELECT *FROM assessments WHERE id=?',(v['assessment_id'],)).fetchone();snap=json.loads(v['snapshot'])
   if a:
    for k in['date','type','values','hypertension','diabetes','stroke','classification','notes']:
     if snap.get(k)!=(json.loads(a[k])if k=='values'else a[k]):mismatches.append({'version_id':v['id'],'field':k})
  checks['snapshot_field_mismatch']=mismatches
  integrity=[x[0]for x in c.execute('PRAGMA integrity_check')];fk=[list(x)for x in c.execute('PRAGMA foreign_key_check')]
  dormant=[{'grant_id':x[0],'patient_id':x[1],'clinician_id':x[2]}for x in c.execute("SELECT g.id,g.patient_id,g.clinician_id FROM patient_access_grants g JOIN users u ON u.id=g.clinician_id WHERE g.status='Active'AND u.active=0")]
  chronology={k:c.execute(q).fetchone()[0]for k,q in{'assessment_before_enrolment':"SELECT count(*)FROM assessments a JOIN patients p ON p.id=a.patient_id WHERE a.date<p.enroll_date",'mri_before_enrolment':"SELECT count(*)FROM mri_exams e JOIN patients p ON p.id=e.patient_id WHERE e.acquisition_date<p.enroll_date"}.items()}
  return {'verdict':'PASS'if integrity==['ok']and not fk and not any(checks.values())else'BLOCKED','integrity':integrity,'foreign_key_violations':fk,'relationship_matrix':matrix,'semantic_errors':checks,'dormant_grants_disabled_accounts':dormant,'chronology_flags_preserved_not_guessed':chronology,'scope':'ALL patients and ALL related rows; no sample restriction'}

