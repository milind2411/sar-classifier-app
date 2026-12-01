"""
Pydantic request/response models for the SAR classifier API.

Both bands must be flattened 75x75 arrays (5625 floats), matching the
raw format used in training (df_train['band_1'] / ['band_2']).
"""

import math
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

CHIP_LENGTH = 75 * 75  # 5625


class ChipInput(BaseModel):
    band_1: List[float] = Field(
        ..., min_length=CHIP_LENGTH, max_length=CHIP_LENGTH,
        description="Flattened 75x75 HH band, raw (unfiltered) values."
    )
    band_2: List[float] = Field(
        ..., min_length=CHIP_LENGTH, max_length=CHIP_LENGTH,
        description="Flattened 75x75 HV band, raw (unfiltered) values."
    )
    inc_angle: Optional[float] = Field(
        default=None,
        ge=15.0,
        le=60.0,
        description="Satellite incidence angle in degrees (optional for v2/v3; required for v1).",
    )

    @field_validator("band_1", "band_2")
    @classmethod
    def validate_finite_bands(cls, v: List[float]) -> List[float]:
        if any(not math.isfinite(x) for x in v):
            raise ValueError("Band array values must be finite numbers (NaN and Infinity are not permitted)")
        return v

    @field_validator("inc_angle")
    @classmethod
    def validate_finite_angle(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(v):
            raise ValueError("Incidence angle must be a finite number")
        return v


class RadarQualityTelemetry(BaseModel):
    target_to_clutter_ratio_db: float = Field(..., description="Target-to-Clutter Ratio (SNR) in dB for the HH band.")
    target_contrast_assessment: str = Field(..., description="'High Contrast Target' or 'Low Contrast / High Clutter'")
    speckle_reduction_pct: float = Field(..., description="Speckle reduction percentage achieved by adaptive Lee filtering.")
    enl_filtered: float = Field(..., description="Equivalent Number of Looks (ENL) after Lee filtering.")
    cross_pol_delta_db: float = Field(..., description="Cross-polarization delta (HH - HV in dB).")
    dynamic_range_db: float = Field(..., description="Dynamic range (max - min in dB).")


class ModelVoteOutput(BaseModel):
    """One model's contribution inside a v2 or v3 ensemble prediction."""
    probability_iceberg: float = Field(..., description="Calibrated probability of iceberg from this model, in [0,1].")
    raw_tta_probability: float = Field(..., description="Probability averaged over the 8 orientation views, before temperature scaling.")
    orientation_spread: float = Field(..., description="Std. dev. of the 8 orientation-view probabilities (experimental; not validated as an uncertainty signal).")


class ConformalSetOutput(BaseModel):
    """Class-conditional Mondrian conformal prediction set with coverage guarantees."""
    prediction_set: List[str] = Field(..., description="Guaranteed label set: ['Ship'], ['Iceberg'], ['Ship', 'Iceberg'], or [].")
    alpha_iceberg: float = Field(..., description="Target miscoverage rate bounded for true icebergs.")
    alpha_ship: float = Field(..., description="Target miscoverage rate bounded for true ships.")
    is_ambiguous: bool = Field(..., description="True when conformal set size != 1 (e.g. ['Ship', 'Iceberg'] or empty).")
    q_iceberg: float = Field(..., description="Calibrated finite-sample nonconformity quantile for iceberg class.")
    q_ship: float = Field(..., description="Calibrated finite-sample nonconformity quantile for ship class.")


class ShapContribution(BaseModel):
    feature: str = Field(..., description="Angle-free physical/GLCM feature name.")
    value: float = Field(..., description="Computed feature value for this chip.")
    shap_value: float = Field(..., description="Exact TreeSHAP log-odds contribution (+ favors iceberg, - favors ship).")


class TreeShapExplainOutput(BaseModel):
    base_bias: float = Field(..., description="XGBoost baseline expected margin prior to features.")
    raw_margin: float = Field(..., description="Total raw log-odds margin (base_bias + sum of all SHAP contributions).")
    shap_probability: float = Field(..., description="Sigmoid(raw_margin) probability from XGBoost branch.")
    top_positive: List[ShapContribution] = Field(default_factory=list, description="Top iceberg-driving features (positive SHAP).")
    top_negative: List[ShapContribution] = Field(default_factory=list, description="Top ship-driving features (negative SHAP).")
    top_features: List[ShapContribution] = Field(default_factory=list, description="Highest absolute-impact features.")
    latency_ms: float = Field(..., description="TreeSHAP execution time in milliseconds.")


class EigenCamOutput(BaseModel):
    heatmap: List[List[float]] = Field(..., description="75x75 Eigen-CAM heatmap normalized to [0, 1].")
    overlay_png_base64: str = Field(..., description="Transparent RGBA PNG heatmap overlay as a data URI.")
    layer_used: str = Field(..., description="Intermediate ConvNeXt ONNX tensor tapped for spatial SVD.")
    convnext_raw_logit: Optional[float] = Field(default=None, description="ConvNeXt unflipped logit on raw mean composite.")
    spatial_shape: Optional[List[int]] = Field(default=None, description="Extracted pre-GAP feature tensor shape (N, C, H, W).")
    active_focus_pct: Optional[float] = Field(default=None, description="Percentage of normalized [0, 1] Eigen-CAM pixels >= 0.5.")
    mean_activation_pct: Optional[float] = Field(default=None, description="Mean intensity of normalized [0, 1] Eigen-CAM heatmap (%).")
    latency_ms: float = Field(..., description="ONNX Eigen-CAM execution time in milliseconds.")


class ExplainV3Output(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    tree_shap: TreeShapExplainOutput
    eigencam: EigenCamOutput
    latency_ms: float = Field(..., description="Total native v3 explanation latency in milliseconds.")
    model_version: str = Field(default="v3", description="Target stack explained ('v3' or 'v3-lite').")


class PredictionOutput(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    probability_iceberg: float = Field(..., description="Model probability that the chip is an iceberg, in [0,1].")
    predicted_class: str = Field(..., description="'ship' or 'iceberg' based on a 0.5 threshold.")
    confidence: float = Field(..., description="Probability of the predicted class (always >= 0.5).")
    telemetry: Optional[RadarQualityTelemetry] = Field(default=None, description="Radar signal-to-clutter ratio (SNR) and image quality metrics.")
    model_version: str = Field(
        default="v1",
        description="'v1' (ResNet50 + angle), 'v2' (EfficientNetV2-S + small CNN), 'v3' (6-model stack), or 'v3-lite' (4-model native stack).",
    )
    needs_review: Optional[bool] = Field(
        default=None,
        description="v2/v3: True when confidence is below the review threshold and a person should check the chip.",
    )
    review_threshold: Optional[float] = Field(
        default=None,
        description="v2/v3: the confidence threshold used for needs_review.",
    )
    models: Optional[Dict[str, ModelVoteOutput]] = Field(
        default=None,
        description="v2/v3: per-model votes.",
    )
    conformal: Optional[ConformalSetOutput] = Field(
        default=None,
        description="v3/v3-lite: Mondrian conformal prediction set guarantees.",
    )
    explain_v3: Optional[ExplainV3Output] = Field(
        default=None,
        description="Optional TF-free TreeSHAP + Eigen-CAM explanation payload when include_explain=true.",
    )
    prediction_id: Optional[int] = Field(
        default=None,
        description="Assigned SQLite audit record ID when history logging is enabled.",
    )


class BatchChipInput(BaseModel):
    chips: List[ChipInput] = Field(
        ...,
        max_length=50,
        description="List of SAR chips to classify (maximum 50 chips per batch)."
    )



class BatchPredictionOutput(BaseModel):
    results: List[PredictionOutput] = Field(
        ...,
        description="List of prediction outputs corresponding 1:1 to the input chips."
    )


class AngleSweepInput(BaseModel):
    band_1: List[float] = Field(..., min_length=CHIP_LENGTH, max_length=CHIP_LENGTH)
    band_2: List[float] = Field(..., min_length=CHIP_LENGTH, max_length=CHIP_LENGTH)
    angles: Optional[List[float]] = Field(
        default=None,
        description="Angles to sweep in degrees. Defaults to 30-46 in steps of 2 if omitted."
    )

    @field_validator("band_1", "band_2")
    @classmethod
    def validate_finite_bands(cls, v: List[float]) -> List[float]:
        if any(not math.isfinite(x) for x in v):
            raise ValueError("Band array values must be finite numbers (NaN and Infinity are not permitted)")
        return v

    @field_validator("angles")
    @classmethod
    def validate_finite_angles(cls, v: Optional[List[float]]) -> Optional[List[float]]:
        if v is not None and any(not math.isfinite(x) or not (0.0 <= x <= 90.0) for x in v):
            raise ValueError("Angles must be finite numbers between 0 and 90 degrees")
        return v


class AngleSweepPoint(BaseModel):
    angle: float
    probability_iceberg: float


class AngleSweepOutput(BaseModel):
    points: List[AngleSweepPoint]


class GradCamOutput(BaseModel):
    heatmap: List[List[float]] = Field(..., description="75x75 grid, values in [0,1]. Frontend applies its own colormap/overlay.")
    layer_used: str = Field(..., description="Which conv layer the heatmap was computed from.")


class ModelPredictionResult(BaseModel):
    model_name: str = Field(..., description="Name of the model (e.g. 'ResNet50 Deep Learning' or 'GLCM + XGBoost Baseline').")
    model_type: str = Field(..., description="'deep_learning' or 'classical_ml'")
    probability_iceberg: float = Field(..., description="Probability of iceberg in [0, 1].")
    predicted_class: str = Field(..., description="'iceberg' or 'ship'")
    confidence: float = Field(..., description="Confidence score in [0.5, 1.0].")
    latency_ms: float = Field(..., description="Inference latency in milliseconds.")


class ModelConsensus(BaseModel):
    agreement: bool = Field(..., description="True if both models agree on the predicted class.")
    consensus_class: str = Field(..., description="'iceberg', 'ship', or 'divergent'")
    confidence_delta: float = Field(..., description="Absolute difference in iceberg probabilities.")
    lead_model: str = Field(..., description="Model with higher confidence.")


class RadarTextureHighlights(BaseModel):
    hh_contrast: float = Field(..., description="HH band GLCM contrast.")
    hh_homogeneity: float = Field(..., description="HH band GLCM homogeneity.")
    hh_skewness: float = Field(..., description="HH radar scattering asymmetry/skewness.")
    hv_contrast: float = Field(..., description="HV band GLCM contrast.")
    hv_homogeneity: float = Field(..., description="HV band GLCM homogeneity.")
    diff_skewness: float = Field(..., description="Polarimetric difference skewness.")


class ModelComparisonOutput(BaseModel):
    resnet: ModelPredictionResult
    xgboost: ModelPredictionResult
    consensus: ModelConsensus
    texture_highlights: RadarTextureHighlights
    top_classical_features: Dict[str, float] = Field(..., description="Top contributing features for this prediction.")
    telemetry: Optional[RadarQualityTelemetry] = Field(default=None, description="Radar signal-to-clutter ratio (SNR) and image quality metrics.")


class PredictionHistoryItem(BaseModel):
    id: int = Field(..., description="Unique database ID of prediction")
    timestamp: str = Field(..., description="ISO timestamp of prediction")
    predicted_class: str = Field(..., description="'ship' or 'iceberg'")
    probability_iceberg: float = Field(..., description="Probability score in [0, 1]")
    confidence: float = Field(..., description="Confidence score in [0.5, 1.0]")
    inc_angle: Optional[float] = Field(default=None, description="Satellite incidence angle in degrees (nullable for angle-free models)")
    model_used: str = Field(..., description="Model identifier (e.g. 'resnet50')")
    source: str = Field(..., description="Source route (e.g. 'predict', 'upload', 'batch')")
    analyst_label: Optional[str] = Field(default=None, description="Operator HITL confirmation or override ('Ship' | 'Iceberg')")
    analyst_notes: Optional[str] = Field(default=None, description="Optional analyst verification notes")
    reviewed_at: Optional[str] = Field(default=None, description="ISO timestamp when analyst recorded feedback")


class AnalystReviewRequest(BaseModel):
    analyst_label: Literal["Ship", "Iceberg"] = Field(
        ...,
        description="Analyst-verified ground-truth label ('Ship' or 'Iceberg').",
    )
    analyst_notes: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Optional analyst observation or override rationale.",
    )

    @field_validator("analyst_label", mode="before")
    @classmethod
    def normalize_label(cls, v: object) -> object:
        if isinstance(v, str):
            low = v.strip().lower()
            if low == "ship":
                return "Ship"
            if low == "iceberg":
                return "Iceberg"
        return v


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., description="System health status ('ok')")
    default_model: Optional[str] = Field(default=None, description="Resolved default inference model ('v3' or 'v2')")
    v3_available: Optional[bool] = Field(default=None, description="True when all v3 ONNX/XGBoost artifacts are present")
    samples_available: Optional[bool] = Field(default=None, description="True when real sample chip files exist on disk")
    models_loaded: Optional[Dict[str, bool]] = Field(default=None, description="Loaded state for v1, v2, and v3 engines")


class V3ModelMetadata(BaseModel):
    loaded: bool = Field(..., description="True when v3 ONNX/XGBoost sessions are initialized")
    uses_inc_angle: bool = Field(default=False, description="Whether incidence angle affects predictions")
    review_threshold: Optional[float] = Field(default=None, description="Calibrated confidence gate for needs_review")
    stack_mode: Optional[str] = Field(default=None, description="Level-2 stacking strategy")
    members: List[str] = Field(default_factory=list, description="Ordered Level-1 member identifiers")
    weights: Dict[str, float] = Field(default_factory=dict, description="Meta-learner coefficient per Level-1 member")
    nested_cv_metrics: Optional[Dict[str, object]] = Field(default=None, description="Nested 5-fold CV performance metrics")
    conformal: Optional[Dict[str, object]] = Field(default=None, description="Mondrian conformal calibration parameters and coverage")


class ModelsInfoResponse(BaseModel):
    default_model: str = Field(..., description="Default classification model ('v3', 'v3-lite', or 'v2')")
    available_models: List[str] = Field(default_factory=list, description="Available model versions on disk")
    samples_available: Optional[bool] = Field(default=None, description="True when real sample chip files exist on disk")
    v3: V3ModelMetadata = Field(..., description="Dynamic metadata and stacking weights read from v3_config.json")
    v3_lite: Optional[V3ModelMetadata] = Field(default=None, description="Dynamic metadata for the 4-model native v3-lite stack")


# ─── Phase 22: Full-Scene Ingestion & CFAR Prescreener ───────────────────────

class CFARTarget(BaseModel):
    """A single target detection returned by the CFAR prescreener."""
    target_id: str = Field(..., description="Unique target identifier (e.g. 'T001')")
    row: int = Field(..., description="Top-left row in the full scene (pixels)")
    col: int = Field(..., description="Top-left column in the full scene (pixels)")
    center_row: int = Field(..., description="Center row of the detection chip (pixels)")
    center_col: int = Field(..., description="Center column of the detection chip (pixels)")
    chip_rows: int = Field(default=75, description="Chip height in pixels")
    chip_cols: int = Field(default=75, description="Chip width in pixels")
    cfar_snr_db: float = Field(..., description="CFAR detection SNR in dB above clutter threshold")
    area_px: Optional[int] = Field(default=None, description="Connected target pixel count")
    estimated_length_m: Optional[float] = Field(default=None, description="Estimated major target span in meters using ground pixel spacing")
    estimated_area_m2: Optional[float] = Field(default=None, description="Estimated target backscatter footprint in square meters")
    band_1: List[float] = Field(
        ..., min_length=CHIP_LENGTH, max_length=CHIP_LENGTH,
        description="Flattened 75×75 HH chip extracted from scene"
    )
    band_2: List[float] = Field(
        ..., min_length=CHIP_LENGTH, max_length=CHIP_LENGTH,
        description="Flattened 75×75 HV chip extracted from scene"
    )
    inc_angle: float = Field(..., description="Incidence angle passed through from scene metadata")


class SceneManifest(BaseModel):
    """Full-scene ingestion result: scene metadata + list of CFAR-detected targets."""
    scene_id: str = Field(..., description="Unique scene identifier")
    scene_rows: int = Field(..., description="Full scene height in pixels")
    scene_cols: int = Field(..., description="Full scene width in pixels")
    pixel_spacing_m: float = Field(default=10.0, description="Ground pixel spacing in meters (extracted from GeoTIFF tags or default 10 m)")
    scene_bounds: Optional[List[float]] = Field(default=None, description="Optional GeoTIFF geographic/projected bounding box [min_x, min_y, max_x, max_y]")
    crs: Optional[str] = Field(default=None, description="Coordinate reference info extracted from GeoTIFF metadata")
    tile_size: int = Field(default=75, description="Chip tile size used for extraction")
    overlap: float = Field(default=0.5, description="Tile overlap fraction used during sliding window")
    cfar_guard_size: int = Field(..., description="CFAR guard window half-size used")
    cfar_train_size: int = Field(..., description="CFAR training window half-size used")
    cfar_threshold_factor: float = Field(..., description="CFAR threshold scaling factor (Pfa-equivalent)")
    num_detections: int = Field(..., description="Number of CFAR targets detected before deduplication")
    targets: List[CFARTarget] = Field(..., description="List of detected CFAR targets with extracted chips")


