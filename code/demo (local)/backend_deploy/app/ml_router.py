"""Stage 08-R2: ML Prediction & Multi-Model Readiness API endpoints.

Endpoints:
  GET  /api/v1/ml/models                                  - Model catalog (Admin, Neurologist, Staff, Analyst)
  GET  /api/v1/patients/{patient_id}/ml-readiness         - Real multi-model feature readiness (Neurologist, Staff)
  POST /api/v1/patients/{patient_id}/ml-predict           - Run authorised inference (Neurologist only)

RESEARCH / SYNTHETIC DEMONSTRATION ONLY — NOT FOR CLINICAL DECISION-MAKING.
"""
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, desc
from sqlalchemy.orm import Session

from .database import get_db
from .models import User, AssessmentVersion
from .ml_service import registry
from .ml_readiness import audit_model_readiness, extract_features_from_snapshot


def attach_ml_routes(app, allow, audit_fn, patient_or_404):
    """Register ML endpoints on an APIRouter prefixed with /api/v1."""
    router = APIRouter(prefix="/api/v1", tags=["Stage 08-R2: Trained ML Integration"])

    all_roles = allow("administrator", "neurologist", "clinical_staff", "data_analyst")
    clinical_read = allow("clinical_staff", "neurologist")
    neuro_only = allow("neurologist")

    # ------------------------------------------------------------------
    # GET /api/v1/ml/models  — model catalog (read-only, broad access)
    # ------------------------------------------------------------------
    @router.get("/ml/models")
    def get_ml_models(actor: User = Depends(all_roles)):
        """Return model catalog with integration status and artifact SHA-256 hashes."""
        catalog = registry.get_model_catalog()
        return {
            "disclaimer": (
                "RESEARCH / SYNTHETIC DEMONSTRATION ONLY — "
                "NOT FOR CLINICAL DECISION-MAKING"
            ),
            "registry_status": "BACKEND_INTEGRATION_COMPLETE",
            "models_loaded": registry.loaded,
            "models": catalog,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # GET /api/v1/patients/{patient_id}/model-readiness
    # ------------------------------------------------------------------
    @router.get("/patients/{patient_id}/model-readiness")
    @router.get("/ml/patients/{patient_id}/readiness")
    def get_ml_readiness(
        patient_id: str,
        assessment_version_id: int | None = Query(
            default=None,
            description="Specific saved assessment version; omit for most recent saved"
        ),
        db: Session = Depends(get_db),
        actor: User = Depends(clinical_read),
    ):
        """Return per-model feature readiness for a specific patient / assessment snapshot."""
        patient = patient_or_404(db, patient_id, actor)

        # Resolve assessment version
        if assessment_version_id is not None:
            av = db.get(AssessmentVersion, assessment_version_id)
            if av is None or av.patient_id != patient_id:
                raise HTTPException(
                    status_code=404,
                    detail="Assessment version not found for this patient"
                )
        else:
            av = db.scalar(
                select(AssessmentVersion)
                .where(
                    AssessmentVersion.patient_id == patient_id,
                )
                .order_by(desc(AssessmentVersion.id))
            )
            if av is None:
                return {
                    "patient_id": patient_id,
                    "assessment_version_id": None,
                    "message": "No assessment version found for this patient.",
                    "readiness": [],
                }

        readiness_results = audit_model_readiness(patient, av)
        audit_fn(
            db, actor,
            "ML Readiness Check",
            f"Patient {patient_id}",
            f"AV {av.id}"
        )
        db.commit()

        return {
            "patient_id": patient_id,
            "assessment_version_id": av.id,
            "readiness": [r.model_dump() for r in readiness_results],
        }

    # ------------------------------------------------------------------
    # POST /api/v1/patients/{patient_id}/ml-predict  (Neurologist only)
    # ------------------------------------------------------------------
    @router.post("/patients/{patient_id}/ml-predict")
    def run_ml_predict(
        patient_id: str,
        body: dict,
        db: Session = Depends(get_db),
        actor: User = Depends(neuro_only),
    ):
        """Execute authorised model inference.

        Body (JSON):
          model_id              : "baseline" | "dynamic_luong1" | "dynamic_mri"
          assessment_version_id : int (required)
          horizon_years         : float, default 3.0 (range 0.5–5.0)

        Returns prediction result or INSUFFICIENT_DATA with missing feature list.
        Never fabricates missing measurements.
        """
        model_id = body.get("model_id")
        av_id = body.get("assessment_version_id")
        horizon_years = float(body.get("horizon_years", 3.0))

        VALID_MODELS = {"baseline", "dynamic_luong1", "dynamic_mri"}
        if model_id not in VALID_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"model_id must be one of {sorted(VALID_MODELS)}"
            )
        if av_id is None:
            raise HTTPException(status_code=400, detail="assessment_version_id is required")
        if not (0.5 <= horizon_years <= 5.0):
            raise HTTPException(
                status_code=400,
                detail="horizon_years must be between 0.5 and 5.0"
            )

        patient = patient_or_404(db, patient_id, actor)

        av = db.get(AssessmentVersion, int(av_id))
        if av is None or av.patient_id != patient_id:
            raise HTTPException(
                status_code=404,
                detail="Assessment version not found for this patient"
            )

        # Feature extraction (honest — only what the DB actually contains)
        features = extract_features_from_snapshot(patient, av)

        # Readiness check for the requested model
        all_readiness = audit_model_readiness(patient, av)
        this_readiness = next(
            (r for r in all_readiness if r.model_id == model_id), None
        )
        if this_readiness is None:
            raise HTTPException(status_code=500, detail="Internal: model readiness check failed")

        if not this_readiness.can_predict:
            audit_fn(
                db, actor,
                "ML Predict Blocked — INSUFFICIENT_DATA",
                f"Patient {patient_id}",
                f"Model {model_id}: missing {', '.join(this_readiness.missing_features)}",
            )
            db.commit()
            return {
                "status": "INSUFFICIENT_DATA",
                "disclaimer": (
                    "RESEARCH / SYNTHETIC DEMONSTRATION ONLY — "
                    "NOT FOR CLINICAL DECISION-MAKING"
                ),
                "model_id": model_id,
                "patient_id": patient_id,
                "assessment_version_id": av_id,
                "missing_features": this_readiness.missing_features,
                "available_features_count": this_readiness.available_features_count,
                "required_features_count": this_readiness.required_features_count,
                "reasons": this_readiness.reasons,
            }

        # Execute inference if all inputs available
        try:
            if model_id == "baseline":
                prediction = registry.predict_baseline(features, horizon_years=horizon_years)
            elif model_id == "dynamic_luong1":
                prediction = registry.predict_dynamic_luong1(
                    features, horizon_years=horizon_years
                )
            elif model_id == "dynamic_mri":
                prediction = registry.predict_dynamic_mri_cascaded(
                    stage1_dict=features,
                    stage2_dict=features,
                    horizon_years=horizon_years,
                )
            else:
                raise ValueError(f"Unknown model_id: {model_id}")

        except (KeyError, ValueError) as exc:
            audit_fn(
                db, actor,
                "ML Predict Error",
                f"Patient {patient_id}",
                f"Model {model_id}: {exc}",
            )
            db.commit()
            return {
                "status": "INFERENCE_ERROR",
                "model_id": model_id,
                "patient_id": patient_id,
                "assessment_version_id": av_id,
                "error": str(exc),
            }

        audit_fn(
            db, actor,
            "ML Prediction Executed",
            f"Patient {patient_id}",
            f"Model {model_id}, AV {av_id}, horizon {horizon_years}y",
        )
        db.commit()

        return {
            "status": "PREDICTION_COMPLETE",
            "disclaimer": (
                "RESEARCH / SYNTHETIC DEMONSTRATION ONLY — "
                "NOT FOR CLINICAL DECISION-MAKING"
            ),
            "patient_id": patient_id,
            "assessment_version_id": av_id,
            "model_id": model_id,
            "horizon_years": horizon_years,
            "prediction": prediction,
            "executed_at": datetime.now(timezone.utc).isoformat(),
        }

    app.include_router(router)
