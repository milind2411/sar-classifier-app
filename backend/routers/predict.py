import io
import json
import math
import os
import time
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, Request, Response
from fastapi.concurrency import run_in_threadpool

from schemas import (
    ChipInput, PredictionOutput, AngleSweepInput, AngleSweepOutput,
    AngleSweepPoint, GradCamOutput, ModelComparisonOutput,
    ModelPredictionResult, ModelConsensus, RadarTextureHighlights,
    RadarQualityTelemetry, BatchChipInput, BatchPredictionOutput,
    PredictionHistoryItem, ModelVoteOutput, ModelsInfoResponse,
    ConformalSetOutput, ExplainV3Output, AnalystReviewRequest
)
from explain_v3 import ExplainV3Service
import inference as inference_v1
from inference import SARClassifier, DEFAULT_SWEEP_ANGLES
from inference_cache import (
    compute_inference_cache_key,
    get_cached_inference,
    set_cached_inference,
)
from inference_v2 import SARClassifierV2
from inference_v3 import SARClassifierV3
from gradcam import GradCamService
from ort_utils import get_model_swap_lock, is_low_memory_mode
from routers.samples import are_samples_available
from xgb_inference import XGBoostBaselineClassifier
from preprocessing.radar_telemetry import extract_radar_quality_telemetry
from history import (
    log_prediction,
    get_history,
    is_history_enabled,
    update_prediction_review,
    export_history_csv,
    get_audit_records,
)
from limiter import limiter
from logging_config import get_logger, safe_log_filename

logger = get_logger("router.predict")


def _extract_telemetry_obj(band_1: list, band_2: list) -> RadarQualityTelemetry | None:
    """Helper to safely build RadarQualityTelemetry without repeating error handling or threshold rules."""
    try:
        data = extract_radar_quality_telemetry(band_1, band_2)
        return RadarQualityTelemetry(**data)
    except Exception:
        return None

router = APIRouter()

V1_NAME = "resnet50"
V2_NAME = "ensemble_v2"
V3_NAME = "ensemble_v3"
V3_LITE_NAME = "ensemble_v3_lite"
ModelChoice = Literal["v1", "v2", "v3", "v3-lite"]


def resolve_default_model() -> str:
    """Default to v3 when all 6 artifacts exist; fall back to v2 when v2 exists (or v3-lite in slim v2-less deploys)."""
    if SARClassifierV3.is_available():
        return "v3"
    if SARClassifierV2.is_available():
        return "v2"
    if SARClassifierV3.is_available_lite():
        return "v3-lite"
    return "v2"


def _format_ensemble_fields(version: str, out: dict) -> dict:
    fields = {
        "probability_iceberg": out["probability_iceberg"],
        "predicted_class": out["predicted_class"],
        "confidence": out["confidence"],
        "model_version": version,
        "needs_review": out["needs_review"],
        "review_threshold": out["review_threshold"],
        "models": {name: ModelVoteOutput(**vote) for name, vote in out["models"].items()},
    }
    conformal_val = out.get("conformal")
    if isinstance(conformal_val, dict):
        fields["conformal"] = ConformalSetOutput(**conformal_val)
    return fields


def _unload_other_engines_for(target_model: str) -> None:
    """Under LOW_MEMORY_MODE=1, release competing heavy ONNX sessions before loading another engine."""
    if not is_low_memory_mode():
        return
    if target_model == "v1":
        SARClassifierV3.unload_sessions()
        SARClassifierV2.unload_sessions()
    elif target_model == "v2":
        SARClassifier.unload_sessions()
        SARClassifierV3.unload_sessions()
    elif target_model == "v3-lite":
        SARClassifier.unload_sessions()
        SARClassifierV2.unload_sessions()
    elif target_model == "v3":
        SARClassifier.unload_sessions()


def _classify(model: str, band_1, band_2, inc_angle):
    """Run the chosen model. Returns (fields for PredictionOutput, model name for the history table).
    v1 uses image + inc_angle; v2, v3, and v3-lite ignore inc_angle."""
    if model == "v1" and inc_angle is None:
        raise HTTPException(
            status_code=400,
            detail="inc_angle is required when model='v1' (use v2, v3, or v3-lite for angle-free inference)",
        )
    with get_model_swap_lock():
        _unload_other_engines_for(model)
        if model == "v3":
            return _format_ensemble_fields("v3", SARClassifierV3.predict(band_1, band_2, inc_angle)), V3_NAME
        if model == "v3-lite":
            return _format_ensemble_fields("v3-lite", SARClassifierV3.predict_lite(band_1, band_2, inc_angle)), V3_LITE_NAME
        if model == "v2":
            return _format_ensemble_fields("v2", SARClassifierV2.predict(band_1, band_2, inc_angle)), V2_NAME
        prob, predicted_class, confidence = SARClassifier.predict(band_1, band_2, inc_angle)
        return {"probability_iceberg": prob, "predicted_class": predicted_class, "confidence": confidence}, V1_NAME


def _classify_or_http_error(model: str, band_1, band_2, inc_angle, context: str, idx: Optional[int] = None):
    """Run _classify and translate missing-model or runtime errors into clean HTTP exceptions."""
    try:
        return _classify(model, band_1, band_2, inc_angle)
    except HTTPException:
        raise
    except FileNotFoundError as e:
        suffix = f" at index {idx}" if idx is not None else ""
        logger.error("%s failed%s - model file missing: %s", context, suffix, e)
        raise HTTPException(status_code=503, detail="Model file not found; see README for setup")
    except Exception as e:
        err_text = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        suffix = f" at index {idx}" if idx is not None else ""
        logger.warning("%s calculation failed%s: %s", context, suffix, err_text)
        raise HTTPException(status_code=400, detail=f"Prediction failed{suffix}: {err_text}")


def _serialize_prediction_fields(fields: dict) -> dict:
    """Convert Pydantic sub-models inside _classify output into plain compact JSON dicts."""
    out = {}
    for key, val in fields.items():
        if key == "models" and isinstance(val, dict):
            out[key] = {
                mk: mv.model_dump() if hasattr(mv, "model_dump") else dict(mv)
                for mk, mv in val.items()
            }
        elif key == "conformal" and val is not None and hasattr(val, "model_dump"):
            out[key] = val.model_dump()
        else:
            out[key] = val
    return out


def _classify_and_telemetry_cached(
    model: str,
    band_1,
    band_2,
    inc_angle,
    context: str,
    idx: Optional[int] = None,
):
    """Return (fields_dict, model_used, telemetry_dict_or_obj) using bounded LRU cache outside SQLite logging."""
    if model == "v1" and inc_angle is None:
        raise HTTPException(
            status_code=400,
            detail="inc_angle is required when model='v1' (use v2, v3, or v3-lite for angle-free inference)",
        )
    cache_key = compute_inference_cache_key("/api/predict", model, inc_angle, band_1, band_2)
    cached = get_cached_inference(cache_key)
    if cached is not None:
        return cached["fields"], cached["model_used"], cached.get("telemetry")

    fields, model_used = _classify_or_http_error(
        model, band_1, band_2, inc_angle, context=context, idx=idx
    )
    telemetry_obj = _extract_telemetry_obj(band_1, band_2)
    serial_fields = _serialize_prediction_fields(fields)
    telemetry_dict = telemetry_obj.model_dump() if telemetry_obj is not None else None
    set_cached_inference(
        cache_key,
        {
            "fields": serial_fields,
            "model_used": model_used,
            "telemetry": telemetry_dict,
        },
    )
    return serial_fields, model_used, telemetry_dict


def _explain_v3_cached(band_1, band_2, target_version: str) -> dict:
    """Compute or retrieve cached native v3 explainability dict (TreeSHAP + Eigen-CAM)."""
    cache_key = compute_inference_cache_key(
        "/api/predict/explain-v3", target_version, None, band_1, band_2
    )
    cached = get_cached_inference(cache_key)
    if cached is not None:
        return cached

    with get_model_swap_lock():
        _unload_other_engines_for(target_version)
        try:
            payload = ExplainV3Service.explain(band_1, band_2)
        except FileNotFoundError as e:
            logger.error("v3 explainability failed - artifact missing: %s", e)
            raise HTTPException(
                status_code=503,
                detail="v3 explainability artifacts not found; see README for setup",
            )
        except Exception as e:
            logger.warning("v3 explainability calculation failed: %s", e)
            raise HTTPException(status_code=400, detail=f"v3 explainability failed: {e}")

    out_payload = {**payload, "model_version": target_version}
    set_cached_inference(cache_key, out_payload)
    return out_payload


@router.get("/models", response_model=ModelsInfoResponse)
def get_models():
    """Return available classification engines, resolved default model, and dynamic v3/v3-lite metadata."""
    available_models = []
    if inference_v1.MODEL_PATH.exists():
        available_models.append("v1")
    if SARClassifierV2.is_available():
        available_models.append("v2")
    if SARClassifierV3.is_available():
        available_models.append("v3")
    if SARClassifierV3.is_available_lite():
        available_models.append("v3-lite")
    return {
        "default_model": resolve_default_model(),
        "available_models": available_models,
        "samples_available": are_samples_available(),
        "v3": SARClassifierV3.get_metadata(),
        "v3_lite": SARClassifierV3.get_lite_metadata(),
    }


MAX_UPLOAD_SIZE_BYTES = 2 * 1024 * 1024  # 2MB limit (typical chips are ~46KB .npz or ~200KB .json)


@router.post("/predict", response_model=PredictionOutput)
def predict(chip: ChipInput, model: Optional[ModelChoice] = None, include_explain: bool = False):
    """
    Classify a single SAR chip as ship or iceberg.
    Defaults to v3 when v3 weights are present, otherwise falls back to v3-lite or v2.
    Set include_explain=true to attach TF-free TreeSHAP + ONNX Eigen-CAM explanations.
    """
    selected_model = model or resolve_default_model()
    angle_str = f"{chip.inc_angle:.2f}°" if chip.inc_angle is not None else "none"
    logger.info(
        "Single chip prediction requested (model=%s, inc_angle=%s, explain=%s)",
        selected_model, angle_str, include_explain,
    )
    fields, model_used, telemetry_obj = _classify_and_telemetry_cached(
        selected_model, chip.band_1, chip.band_2, chip.inc_angle, context="Prediction"
    )
    prob, predicted_class, confidence = fields["probability_iceberg"], fields["predicted_class"], fields["confidence"]

    explain_obj = None
    if include_explain:
        explain_version = selected_model if selected_model in ("v3", "v3-lite") else "v3"
        explain_payload = _explain_v3_cached(chip.band_1, chip.band_2, explain_version)
        explain_obj = ExplainV3Output(**explain_payload)

    pred_id = log_prediction(
        predicted_class=predicted_class,
        probability_iceberg=prob,
        confidence=confidence,
        inc_angle=chip.inc_angle,
        model_used=model_used,
        source="predict",
    )

    logger.info("Single prediction completed: model=%s, class=%s, prob=%.4f, conf=%.4f", selected_model, predicted_class, prob, confidence)

    return PredictionOutput(
        **fields,
        telemetry=telemetry_obj,
        explain_v3=explain_obj,
        prediction_id=pred_id if isinstance(pred_id, int) else None,
    )


@router.post("/predict/batch", response_model=BatchPredictionOutput)
@limiter.limit("5/minute")
def predict_batch(request: Request, response: Response, payload: BatchChipInput, model: Optional[ModelChoice] = None):
    """
    Classify a batch of SAR chips as ship or iceberg (capped at 50 chips).
    Defaults to v3 when v3 weights are present, otherwise falls back to v2.
    """
    selected_model = model or resolve_default_model()
    logger.info("Batch prediction requested for %d chips (model=%s)", len(payload.chips), selected_model)
    results = []
    for idx, chip in enumerate(payload.chips):
        fields, model_used, telemetry_obj = _classify_and_telemetry_cached(
            selected_model, chip.band_1, chip.band_2, chip.inc_angle, context="Batch prediction", idx=idx
        )
        prob, predicted_class, confidence = fields["probability_iceberg"], fields["predicted_class"], fields["confidence"]

        pred_id = log_prediction(
            predicted_class=predicted_class,
            probability_iceberg=prob,
            confidence=confidence,
            inc_angle=chip.inc_angle,
            model_used=model_used,
            source="batch",
        )

        results.append(
            PredictionOutput(
                **fields,
                telemetry=telemetry_obj,
                prediction_id=pred_id if isinstance(pred_id, int) else None,
            )
        )

    logger.info("Batch prediction completed successfully for %d chips", len(results))
    return BatchPredictionOutput(results=results)


def _process_upload_sync(contents: bytes, ext: str, selected_model: str):
    """CPU-heavy JSON/NPZ parsing, array validation, model inference, and telemetry (runs in threadpool)."""
    if ext == ".json":
        try:
            data = json.loads(contents.decode("utf-8"))
        except Exception as e:
            logger.warning("Upload rejected: malformed JSON: %s", e)
            raise HTTPException(status_code=400, detail=f"Malformed JSON file: {e}")
    else:  # .npz
        try:
            with np.load(io.BytesIO(contents)) as npz:
                data = {k: npz[k] for k in npz.files}
        except Exception as e:
            logger.warning("Upload rejected: malformed .npz: %s", e)
            raise HTTPException(status_code=400, detail=f"Failed to parse .npz file: {e}")

    if not isinstance(data, dict):
        logger.warning("Upload rejected: payload is not a dictionary (format='%s')", ext)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file payload: expected a dictionary/object, got {type(data).__name__}",
        )

    missing_fields = [f for f in ["band_1", "band_2"] if f not in data]
    if missing_fields:
        logger.warning("Upload rejected: missing fields %s (format='%s')", missing_fields, ext)
        raise HTTPException(
            status_code=400,
            detail=f"Missing required field(s): {', '.join(missing_fields)}",
        )

    band_1 = data["band_1"]
    band_2 = data["band_2"]
    inc_angle_val = data.get("inc_angle")

    if hasattr(band_1, "tolist"):
        band_1 = band_1.tolist()
    if hasattr(band_2, "tolist"):
        band_2 = band_2.tolist()
    if hasattr(inc_angle_val, "item") and np.ndim(inc_angle_val) == 0:
        inc_angle_val = inc_angle_val.item()

    if not isinstance(band_1, (list, tuple)) or len(band_1) != 5625:
        length_str = str(len(band_1)) if hasattr(band_1, "__len__") else "non-sequence"
        logger.warning("Upload rejected: invalid band_1 length (%s, format='%s')", length_str, ext)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid length for band_1: expected 5625 floats, got {length_str}",
        )

    if not isinstance(band_2, (list, tuple)) or len(band_2) != 5625:
        length_str = str(len(band_2)) if hasattr(band_2, "__len__") else "non-sequence"
        logger.warning("Upload rejected: invalid band_2 length (%s, format='%s')", length_str, ext)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid length for band_2: expected 5625 floats, got {length_str}",
        )

    try:
        band_1 = [float(x) for x in band_1]
        band_2 = [float(x) for x in band_2]
    except (ValueError, TypeError) as e:
        logger.warning("Upload rejected: non-numerical band data (format='%s'): %s", ext, e)
        raise HTTPException(
            status_code=400,
            detail=f"Band arrays must contain numerical values: {e}",
        )

    if any(not math.isfinite(x) for x in band_1) or any(not math.isfinite(x) for x in band_2):
        logger.warning("Upload rejected: non-finite (NaN/Inf) band data (format='%s')", ext)
        raise HTTPException(
            status_code=400,
            detail="Band array values must be finite numbers (NaN and Infinity are not permitted)",
        )

    inc_angle: Optional[float] = None
    if inc_angle_val is not None and str(inc_angle_val).strip().lower() not in ("", "na", "none"):
        try:
            inc_angle = float(inc_angle_val)
        except (ValueError, TypeError) as e:
            logger.warning("Upload rejected: invalid angle (format='%s'): %s", ext, e)
            raise HTTPException(
                status_code=400,
                detail=f"Invalid incidence angle: {e}",
            )

        if not math.isfinite(inc_angle) or not (15.0 <= inc_angle <= 60.0):
            logger.warning("Upload rejected: angle %s out of bounds (format='%s')", inc_angle_val, ext)
            raise HTTPException(
                status_code=400,
                detail=f"Incidence angle {inc_angle_val} out of valid range [15, 60] degrees",
            )
    elif selected_model == "v1":
        logger.warning("Upload rejected: missing inc_angle for v1 (format='%s')", ext)
        raise HTTPException(
            status_code=400,
            detail="Missing required field(s): inc_angle (required when model='v1')",
        )

    fields, model_used, telemetry_obj = _classify_and_telemetry_cached(
        selected_model, band_1, band_2, inc_angle, context="Upload prediction"
    )
    return fields, model_used, inc_angle, telemetry_obj


@router.post("/predict/upload", response_model=PredictionOutput)
async def predict_upload(file: UploadFile = File(...), model: Optional[ModelChoice] = None):
    """
    Classify a SAR chip uploaded as a raw file (.json or .npz).
    Defaults to v3 when v3 weights are present, otherwise falls back to v2.
    Offloads CPU-heavy parsing, inference, and telemetry to a worker threadpool so the async loop never blocks.
    """
    selected_model = model or resolve_default_model()
    raw_name = os.path.basename((file.filename or "").replace("\\", "/"))
    safe_filename = safe_log_filename(file.filename)
    ext = Path(raw_name).suffix.lower()
    logger.info("File upload prediction requested (format='%s', model=%s)", ext, selected_model)

    if ext not in [".json", ".npz"]:
        logger.warning("Upload rejected: unsupported file extension '%s'", ext)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Supported formats: .json, .npz",
        )

    # Check file size before reading full payload into memory
    file_size = file.size
    if file_size is None:
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

    if file_size > MAX_UPLOAD_SIZE_BYTES:
        logger.warning("Upload rejected: payload (%d bytes, format='%s') exceeds 2MB limit", file_size, ext)
        raise HTTPException(
            status_code=413,
            detail=(
                f"File size exceeds maximum limit of {MAX_UPLOAD_SIZE_BYTES} bytes (2MB). "
                f"Received: {file_size} bytes."
            ),
        )

    try:
        contents = await file.read()
    except Exception as e:
        logger.warning("Upload rejected: failed to read payload (format='%s'): %s", ext, e)
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    fields, model_used, inc_angle, telemetry_obj = await run_in_threadpool(
        _process_upload_sync, contents, ext, selected_model
    )
    prob = fields["probability_iceberg"]
    predicted_class = fields["predicted_class"]
    confidence = fields["confidence"]

    pred_id = log_prediction(
        predicted_class=predicted_class,
        probability_iceberg=prob,
        confidence=confidence,
        inc_angle=inc_angle,
        model_used=model_used,
        source="upload",
    )

    logger.info(
        "File upload prediction completed: file='%s', model=%s, class=%s, prob=%.4f, conf=%.4f",
        safe_filename, selected_model, predicted_class, prob, confidence
    )

    return PredictionOutput(
        **fields,
        telemetry=telemetry_obj,
        prediction_id=pred_id if isinstance(pred_id, int) else None,
    )


@router.get("/history", response_model=list[PredictionHistoryItem])
def history(limit: int = 50):
    """
    Retrieve recent prediction history (default limit 50, capped at 200).
    Returns 404 if history collection/retrieval is disabled via HISTORY_ENABLED=false.
    """
    if not is_history_enabled():
        raise HTTPException(status_code=404, detail="Prediction history is disabled on this deployment")

    capped_limit = min(max(1, limit), 200)
    logger.info("Prediction history requested (limit=%d)", capped_limit)
    return get_history(limit=capped_limit)


@router.patch("/history/{prediction_id}/review", response_model=PredictionHistoryItem)
def review_prediction(prediction_id: int, payload: AnalystReviewRequest):
    """
    Record an analyst Human-in-the-Loop confirmation or override on a logged prediction.
    """
    if not is_history_enabled():
        raise HTTPException(status_code=404, detail="Prediction history is disabled on this deployment")

    try:
        updated = update_prediction_review(
            prediction_id=prediction_id,
            analyst_label=payload.analyst_label,
            analyst_notes=payload.analyst_notes,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if updated is None:
        raise HTTPException(status_code=404, detail=f"Prediction record #{prediction_id} not found")

    logger.info("HITL review recorded: id=%d, analyst_label=%s", prediction_id, updated["analyst_label"])
    return updated


@router.get("/history/export")
def export_history(format: Literal["csv", "json"] = "csv", reviewed_only: bool = False):
    """
    Export prediction audit history and HITL overrides as a retraining-ready CSV or JSON payload.
    """
    if not is_history_enabled():
        raise HTTPException(status_code=404, detail="Prediction history is disabled on this deployment")

    if format == "json":
        return get_audit_records(reviewed_only=reviewed_only)

    csv_content = export_history_csv(reviewed_only=reviewed_only)
    return Response(
        content=csv_content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sar_audit_log.csv"'},
    )



@router.post("/predict/angle-sweep", response_model=AngleSweepOutput)
def angle_sweep(payload: AngleSweepInput):
    """
    Sweep the incidence angle input across a range (default 30-46 degrees,
    step 2) while holding the chip's image content fixed. Powers the
    interactive angle-sensitivity chart in the frontend.
    """
    num_angles = len(payload.angles) if payload.angles else len(DEFAULT_SWEEP_ANGLES)
    logger.info("Angle sweep requested for %d angles", num_angles)
    angles_extra = [round(float(a), 4) for a in payload.angles] if payload.angles is not None else None
    cache_key = compute_inference_cache_key(
        "/api/predict/angle-sweep", "v1", None, payload.band_1, payload.band_2, extra=angles_extra
    )
    cached = get_cached_inference(cache_key)
    if cached is not None:
        return AngleSweepOutput(points=[AngleSweepPoint(**p) for p in cached["points"]])

    with get_model_swap_lock():
        low_mem = is_low_memory_mode()
        if low_mem:
            _unload_other_engines_for("v1")
        try:
            points = SARClassifier.angle_sweep(payload.band_1, payload.band_2, payload.angles)
        except FileNotFoundError as e:
            logger.error("Angle sweep failed - model missing: %s", e)
            raise HTTPException(status_code=503, detail="Model file not found; see README for setup")
        except Exception as e:
            logger.warning("Angle sweep failed: %s", e)
            raise HTTPException(status_code=400, detail=f"Angle sweep failed: {e}")
        finally:
            if low_mem:
                SARClassifier.unload_sessions()

    set_cached_inference(cache_key, {"points": points})
    logger.info("Angle sweep completed successfully (%d points evaluated)", len(points))
    return AngleSweepOutput(
        points=[AngleSweepPoint(**p) for p in points]
    )


@router.post("/predict/explain-v3", response_model=ExplainV3Output)
def explain_v3(chip: ChipInput, model: Optional[Literal["v3", "v3-lite"]] = None):
    """
    Compute native TensorFlow-free v3 explainability:
      - XGBoost TreeSHAP exact per-feature contributions
      - ConvNeXt-Tiny ONNX rank-1 SVD Eigen-CAM (75x75 heatmap + RGBA PNG overlay)
    """
    target_version = model or ("v3" if SARClassifierV3.is_available() else "v3-lite")
    logger.info("Native v3 explanation requested (model=%s)", target_version)
    payload = _explain_v3_cached(chip.band_1, chip.band_2, target_version)
    return ExplainV3Output(**payload)


@router.post("/predict/gradcam", response_model=GradCamOutput)
@limiter.limit("10/minute")
def gradcam(request: Request, response: Response, chip: ChipInput):
    """
    Compute a Grad-CAM explainability heatmap for a chip, showing which
    regions of the image most influenced the model's prediction.
    """
    if chip.inc_angle is None:
        raise HTTPException(
            status_code=400,
            detail="inc_angle is required for ResNet50 (v1) Grad-CAM attribution",
        )
    logger.info("Grad-CAM requested (inc_angle=%.2f°)", chip.inc_angle)
    try:
        heatmap, layer_used = GradCamService.compute_heatmap(
            chip.band_1, chip.band_2, chip.inc_angle
        )
    except ImportError as e:
        logger.info("Grad-CAM disabled - TensorFlow runtime missing: %s", e)
        raise HTTPException(
            status_code=503,
            detail=(
                "Grad-CAM requires optional TensorFlow runtime (not installed in slim production builds). "
                "Use POST /api/predict/explain-v3 for native ONNX Eigen-CAM and XGBoost TreeSHAP explanations."
            ),
        )
    except FileNotFoundError as e:
        logger.error("Grad-CAM failed - Keras model missing: %s", e)
        raise HTTPException(
            status_code=503,
            detail="Grad-CAM model file not found; see README for setup (Grad-CAM is optional)",
        )
    except Exception as e:
        logger.warning("Grad-CAM computation failed: %s", e)
        raise HTTPException(status_code=400, detail=f"Grad-CAM failed: {e}")

    logger.info("Grad-CAM heatmap computed successfully using layer '%s'", layer_used)
    return GradCamOutput(
        heatmap=heatmap.tolist(),
        layer_used=layer_used,
    )


@router.post("/predict/compare", response_model=ModelComparisonOutput)
@limiter.limit("10/minute")
def compare_models(request: Request, response: Response, chip: ChipInput):
    """
    Run multi-model comparison: ResNet50 Deep Learning vs. GLCM + XGBoost Baseline.
    Evaluates agreement, probability delta, inference latencies, and radar texture highlights.
    """
    if chip.inc_angle is None:
        raise HTTPException(
            status_code=400,
            detail="inc_angle is required for ResNet50 (v1) model comparison",
        )
    logger.info("Multi-model comparison requested (inc_angle=%.2f°)", chip.inc_angle)
    cache_key = compute_inference_cache_key(
        "/api/predict/compare", "v1+xgb", chip.inc_angle, chip.band_1, chip.band_2
    )
    cached = get_cached_inference(cache_key)
    if cached is not None:
        return ModelComparisonOutput(**cached)

    with get_model_swap_lock():
        low_mem = is_low_memory_mode()
        if low_mem:
            _unload_other_engines_for("v1")
        # 1. ResNet50 Inference (strictly sequential; unloaded before next model in LOW_MEMORY_MODE=1)
        try:
            t0_resnet = time.perf_counter()
            resnet_prob, resnet_class, resnet_conf = SARClassifier.predict(
                chip.band_1, chip.band_2, chip.inc_angle
            )
            resnet_latency_ms = (time.perf_counter() - t0_resnet) * 1000.0
        except FileNotFoundError as e:
            logger.error("Model comparison failed - ResNet model missing: %s", e)
            raise HTTPException(status_code=503, detail="Model file not found; see README for setup")
        except Exception as e:
            logger.warning("Model comparison failed - ResNet inference error: %s", e)
            raise HTTPException(status_code=400, detail=f"ResNet prediction failed: {e}")
        finally:
            if low_mem:
                SARClassifier.unload_sessions()

        # 2. XGBoost Baseline Inference (strictly sequential after ResNet50 session release)
        try:
            xgb_prob, xgb_class, xgb_conf, xgb_latency_ms, feats = XGBoostBaselineClassifier.predict(
                chip.band_1, chip.band_2, chip.inc_angle
            )
        except FileNotFoundError as e:
            logger.error("Model comparison failed - XGBoost baseline missing: %s", e)
            raise HTTPException(status_code=503, detail="Model file not found; see README for setup")
        except Exception as e:
            logger.warning("Model comparison failed - XGBoost inference error: %s", e)
            raise HTTPException(status_code=400, detail=f"XGBoost prediction failed: {e}")

    # 3. Model Consensus Calculation
    agreement = (resnet_class == xgb_class)
    consensus_class = resnet_class if agreement else "divergent"
    conf_delta = abs(resnet_prob - xgb_prob)
    lead_model = "ResNet50 Deep Learning" if resnet_conf >= xgb_conf else "GLCM + XGBoost Baseline"

    # 4. Extract Key Physical Texture Highlights
    texture_highlights = RadarTextureHighlights(
        hh_contrast=round(feats.get("glcm_hh_contrast_d1", 0.0), 4),
        hh_homogeneity=round(feats.get("glcm_hh_homogeneity_d1", 0.0), 4),
        hh_skewness=round(feats.get("hh_skew", 0.0), 4),
        hv_contrast=round(feats.get("glcm_hv_contrast_d1", 0.0), 4),
        hv_homogeneity=round(feats.get("glcm_hv_homogeneity_d1", 0.0), 4),
        diff_skewness=round(feats.get("diff_skew", 0.0), 4),
    )

    top_names = XGBoostBaselineClassifier.get_top_feature_names(limit=7)
    top_classical = {
        name: round(float(feats.get(name, 0.0)), 4)
        for name in top_names
    }

    telemetry_obj = _extract_telemetry_obj(chip.band_1, chip.band_2)

    logger.info(
        "Model comparison completed: resnet=%s (prob=%.4f), xgboost=%s (prob=%.4f), agreement=%s",
        resnet_class, resnet_prob, xgb_class, xgb_prob, agreement
    )

    output = ModelComparisonOutput(
        resnet=ModelPredictionResult(
            model_name="ResNet50 Deep Learning",
            model_type="deep_learning",
            probability_iceberg=round(resnet_prob, 4),
            predicted_class=resnet_class,
            confidence=round(resnet_conf, 4),
            latency_ms=round(resnet_latency_ms, 2),
        ),
        xgboost=ModelPredictionResult(
            model_name="GLCM + XGBoost Baseline",
            model_type="classical_ml",
            probability_iceberg=round(xgb_prob, 4),
            predicted_class=xgb_class,
            confidence=round(xgb_conf, 4),
            latency_ms=round(xgb_latency_ms, 2),
        ),
        consensus=ModelConsensus(
            agreement=agreement,
            consensus_class=consensus_class,
            confidence_delta=round(conf_delta, 4),
            lead_model=lead_model,
        ),
        texture_highlights=texture_highlights,
        top_classical_features=top_classical,
        telemetry=telemetry_obj,
    )
    set_cached_inference(cache_key, output.model_dump())
    return output
