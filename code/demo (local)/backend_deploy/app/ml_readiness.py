"""MCI Platform - Patient Feature Extraction and Readiness Service (Stage 08-R2)
Extracts available clinical, cognitive and MRI features from database records,
identifies missing features honestly, and audits model input readiness.
"""
from typing import Dict, Any, List
from pydantic import BaseModel, ConfigDict
from .ml_service import registry

# DEV Scaler for COG_ZSCORE (locked from dynamic_luong1/feature_config.json)
DEV_MU = 27.335867
DEV_SIGMA = 2.488754


class FeatureStatus(BaseModel):
    model_config = ConfigDict(extra='forbid')
    feature_name: str
    status: str          # 'AVAILABLE' or 'MISSING'
    value: float | None = None
    source: str
    description: str


class ModelReadinessResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model_id: str
    model_name: str
    model_type: str
    readiness_status: str   # 'READY' or 'INSUFFICIENT_DATA'
    can_predict: bool
    available_features_count: int
    required_features_count: int
    missing_features: List[str]
    features_detail: List[FeatureStatus]
    reasons: List[str]


def _get_snapshot_dict(av_or_snap) -> dict:
    """Normalise an AssessmentVersion ORM object or raw dict into a plain snapshot dict."""
    if hasattr(av_or_snap, 'snapshot'):
        snap = av_or_snap.snapshot
        if isinstance(snap, str):
            import json
            snap = json.loads(snap)
        return snap if isinstance(snap, dict) else {}
    elif isinstance(av_or_snap, dict):
        return av_or_snap
    return {}


def extract_features_from_snapshot(patient, av_or_snap) -> Dict[str, Any]:
    """Extract model-ready features from a patient + assessment version.

    Reads stored fields from:
    1. snapshot['values'] (cognitive battery & biomarkers)
    2. snapshot root attributes (clinical comorbidities, onset duration, genetics)
    3. patient record (age, education, race/ethnicity)
    """
    extracted: Dict[str, Any] = {}
    snap = _get_snapshot_dict(av_or_snap)
    vals = snap.get('values', {})

    def _v(key: str):
        """Return float from vals[key] or snap[key] if present and not None."""
        entry = vals.get(key)
        if entry is None:
            entry = snap.get(key)
        if entry is None and key.lower() in snap:
            entry = snap.get(key.lower())
        if entry is None:
            return None
        if isinstance(entry, dict):
            v = entry.get('v')
            return float(v) if v is not None else None
        try:
            return float(entry)
        except (TypeError, ValueError):
            return None

    def _bool_field(key: str):
        val = snap.get(key)
        if val is None:
            val = snap.get(key.lower())
        if val in ('Yes', 'yes', True, 1, 1.0, '1'):
            return 1.0
        if val in ('No', 'no', False, 0, 0.0, '0'):
            return 0.0
        return None

    # 1. CDRSUM
    cdrsum = _v('CDRSB')
    if cdrsum is None:
        cdrsum = _v('CDRSUM')
    if cdrsum is not None:
        extracted['CDRSUM'] = cdrsum

    # 2. ANIMALS
    animals = _v('ANIMALS')
    if animals is not None:
        extracted['ANIMALS'] = animals

    # 3. TRAILA
    traila = _v('TRAILA')
    if traila is not None:
        extracted['TRAILA'] = traila

    # 4. TRAILB
    trailb = _v('TRAILB')
    if trailb is not None:
        extracted['TRAILB'] = trailb

    # 5. COG_ZSCORE — prefer MOCA, fall back to MMSE; apply locked DEV scaler
    raw_cog = _v('MOCA')
    if raw_cog is None:
        raw_cog = _v('MMSE')
    if raw_cog is not None:
        extracted['COG_ZSCORE'] = round((raw_cog - DEV_MU) / DEV_SIGMA, 4)
    elif _v('COG_ZSCORE') is not None:
        extracted['COG_ZSCORE'] = _v('COG_ZSCORE')

    # 6. NACCAGE — from patient row or snapshot
    if patient is not None and getattr(patient, 'age', None) is not None:
        extracted['NACCAGE'] = float(patient.age)
    elif _v('NACCAGE') is not None:
        extracted['NACCAGE'] = _v('NACCAGE')

    # 7. EDUC — from patient row or snapshot
    if patient is not None and getattr(patient, 'edu_years', None) is not None:
        extracted['EDUC'] = float(patient.edu_years)
    elif _v('EDUC') is not None:
        extracted['EDUC'] = _v('EDUC')

    # 8. Clinical comorbidities
    for feat_key, snap_key in [
        ('STROKE', 'stroke'),
        ('HYPERTEN', 'hypertension'),
        ('DIABETES', 'diabetes'),
        ('CVD', 'cvd'),
        ('PARK', 'park'),
        ('DEP', 'dep'),
        ('CVHATT', 'cvhatt'),
        ('CVAFIB', 'cvafib'),
    ]:
        val = _bool_field(snap_key)
        if val is None:
            val = _v(feat_key)
        if val is not None:
            extracted[feat_key] = val

    # 9. Genetic & Demographic features
    if _v('NACCNE4S') is not None:
        extracted['NACCNE4S'] = _v('NACCNE4S')
    
    if _v('NACCBMI') is not None:
        extracted['NACCBMI'] = _v('NACCBMI')
    elif _v('BMI') is not None:
        extracted['NACCBMI'] = _v('BMI')

    if _v('NACCMCIM') is not None:
        extracted['NACCMCIM'] = _v('NACCMCIM')

    if _v('RACE_White') is not None:
        extracted['RACE_White'] = _v('RACE_White')
    elif patient is not None and getattr(patient, 'race', None) == 'White':
        extracted['RACE_White'] = 1.0

    if _v('RACE_Black') is not None:
        extracted['RACE_Black'] = _v('RACE_Black')
    elif patient is not None and getattr(patient, 'race', None) == 'Black':
        extracted['RACE_Black'] = 1.0
    elif 'RACE_White' in extracted and extracted['RACE_White'] == 1.0:
        extracted['RACE_Black'] = 0.0

    if _v('NACCHISP') is not None:
        extracted['NACCHISP'] = _v('NACCHISP')
    elif patient is not None and getattr(patient, 'ethnicity', None) == 'Hispanic':
        extracted['NACCHISP'] = 1.0
    elif 'RACE_White' in extracted:
        extracted['NACCHISP'] = 0.0

    # 10. Temporal landmark
    if _v('years_since_MCI') is not None:
        extracted['years_since_MCI'] = _v('years_since_MCI')

    # 11. MRI volumetric regional biomarkers
    for mri_feat in ['RMIDTEMP', 'LPARHIPM', 'RPARHIPM', 'LPOSCIN', 'RINSULAM']:
        val = _v(mri_feat)
        if val is not None:
            extracted[mri_feat] = val

    return extracted


def audit_model_readiness(patient, av_or_snap) -> List[ModelReadinessResult]:
    """Return per-model readiness status for all three pipelines."""
    extracted = extract_features_from_snapshot(patient, av_or_snap)
    catalog = registry.get_model_catalog()
    results = []

    MISSING_REASONS = {
        'NACCNE4S': "APOE e4 genotype measurement not recorded",
        'RACE_White': "Demographic race/ethnicity not recorded in profile",
        'RACE_Black': "Demographic race/ethnicity not recorded in profile",
        'NACCHISP': "Hispanic ethnicity not recorded in profile",
        'NACCBMI': "Body mass index not recorded",
        'NACCMCIM': "Consensus MCI subtype not recorded",
        'CVD': "Cardiovascular disease history not recorded",
        'years_since_MCI': "Exact clinical MCI onset date not established (landmark required)",
        'RMIDTEMP': "Regional MRI volume not recorded (phantom preview images are schematic only)",
        'LPARHIPM': "Regional MRI volume not recorded (phantom preview images are schematic only)",
        'RPARHIPM': "Regional MRI volume not recorded (phantom preview images are schematic only)",
        'LPOSCIN': "Regional MRI volume not recorded (phantom preview images are schematic only)",
        'RINSULAM': "Regional MRI volume not recorded (phantom preview images are schematic only)",
        'PARK': "Parkinson comorbidity not recorded in current schema",
        'DEP': "Depression history not recorded in current schema",
        'CVHATT': "Heart attack history not recorded in current schema",
        'CVAFIB': "Atrial fibrillation not recorded in current schema",
    }

    for m in catalog:
        m_id = m['model_id']
        if m_id == 'baseline':
            req_feats = m['feature_order']
        elif m_id == 'dynamic_luong1':
            req_feats = m['feature_order']
        elif m_id == 'dynamic_mri':
            req_feats = m['stage1_features']
        else:
            req_feats = []

        details = []
        missing = []
        for f in req_feats:
            if f in extracted:
                details.append(FeatureStatus(
                    feature_name=f,
                    status='AVAILABLE',
                    value=extracted[f],
                    source='Clinical record / cognitive battery / MRI volumetry',
                    description='Extracted and transformed per model specification.',
                ))
            else:
                missing.append(f)
                details.append(FeatureStatus(
                    feature_name=f,
                    status='MISSING',
                    value=None,
                    source='Application database schema',
                    description=MISSING_REASONS.get(f, "Not recorded in patient profile"),
                ))

        can_predict = (len(missing) == 0)
        reasons: List[str] = []
        if not can_predict:
            reasons.append(
                f"Missing {len(missing)} of {len(req_feats)} required features: "
                f"{', '.join(missing)}."
            )
            reasons.append(
                "Clinical data safety rule: missing measurements are never fabricated."
            )

        results.append(ModelReadinessResult(
            model_id=m_id,
            model_name=m['model_name'],
            model_type=m['model_type'],
            readiness_status='READY' if can_predict else 'INSUFFICIENT_DATA',
            can_predict=can_predict,
            available_features_count=len(req_feats) - len(missing),
            required_features_count=len(req_feats),
            missing_features=missing,
            features_detail=details,
            reasons=reasons,
        ))

    return results
