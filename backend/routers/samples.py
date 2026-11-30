"""
Sample Datasets Router — provides benchmark SAR target chips for quick analysis and evaluation.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_chips"
FALLBACK_DIR = Path(__file__).resolve().parents[2] / "local_data" / "sample_chips"


def are_samples_available() -> bool:
    """Return True when real sample chip files exist in SAMPLES_DIR or FALLBACK_DIR."""
    for entry in SAMPLE_CATALOG:
        sample_id = entry["id"]
        if (SAMPLES_DIR / f"{sample_id}.json").exists() or (FALLBACK_DIR / f"{sample_id}.npz").exists():
            return True
    return False

SAMPLE_CATALOG = [
    {
        "id": "ship_1",
        "title": "Cargo Vessel Alpha",
        "target_type": "ship",
        "label": 0,
        "inc_angle": 43.92,
        "tcr_db": 12.7,
        "scenario": "High Contrast Hull",
        "description": "Commercial vessel profile with strong double-bounce corner reflection from metallic superstructure.",
        "tags": ["Vessel", "Commercial", "High TCR"],
    },
    {
        "id": "ship_2",
        "title": "Patrol Vessel Bravo",
        "target_type": "ship",
        "label": 0,
        "inc_angle": 38.16,
        "tcr_db": 14.4,
        "scenario": "Optimal Incidence Geometry",
        "description": "Fast maritime craft exhibiting high polarimetric contrast and 100% model certainty.",
        "tags": ["Vessel", "High SNR", "Benchmark"],
    },
    {
        "id": "ship_3",
        "title": "Bulk Carrier Charlie",
        "target_type": "ship",
        "label": 0,
        "inc_angle": 43.83,
        "tcr_db": 12.9,
        "scenario": "Elongated Signature",
        "description": "Large displacement cargo ship with extended radar shadow and prominent stern return.",
        "tags": ["Vessel", "Bulk Carrier", "Steep Angle"],
    },
    {
        "id": "ship_4",
        "title": "Offshore Tender Delta",
        "target_type": "ship",
        "label": 0,
        "inc_angle": 38.40,
        "tcr_db": 12.7,
        "scenario": "Mid-Swath Observation",
        "description": "Compact metallic target centered in nominal Sentinel-1 incidence angle swath (38.4°).",
        "tags": ["Vessel", "Mid-Swath"],
    },
    {
        "id": "ship_5",
        "title": "Coastal Vessel Echo",
        "target_type": "ship",
        "label": 0,
        "inc_angle": 36.20,
        "tcr_db": 13.2,
        "scenario": "Low Incidence Angle",
        "description": "Surface vessel observed at shallow grazing angle with elevated sea surface clutter.",
        "tags": ["Vessel", "Coastal", "Low Angle"],
    },
    {
        "id": "ship_6",
        "title": "Fast Supply Foxtrot",
        "target_type": "ship",
        "label": 0,
        "inc_angle": 41.50,
        "tcr_db": 12.9,
        "scenario": "Steep Pass Observation",
        "description": "High-speed supply craft with concentrated point-source scatterers.",
        "tags": ["Vessel", "Steep Pass"],
    },
    {
        "id": "iceberg_2",
        "title": "Tabular Iceberg Kilo",
        "target_type": "iceberg",
        "label": 1,
        "inc_angle": 36.90,
        "tcr_db": 13.8,
        "scenario": "Massive Glacial Ice",
        "description": "Extensive tabular glacial iceberg displaying classic volumetric backscatter across HH and HV channels.",
        "tags": ["Iceberg", "Tabular", "High Confidence"],
    },
    {
        "id": "iceberg_3",
        "title": "Pinnacled Iceberg Lima",
        "target_type": "iceberg",
        "label": 1,
        "inc_angle": 34.48,
        "tcr_db": 5.6,
        "scenario": "Low Angle / Rough Sea",
        "description": "Irregular pinnacled iceberg in elevated background clutter (+5.6 dB TCR), testing speckle filtering.",
        "tags": ["Iceberg", "Pinnacled", "Rough Clutter"],
    },
    {
        "id": "iceberg_1",
        "title": "Marginal Target Juliet",
        "target_type": "iceberg",
        "label": 1,
        "inc_angle": 45.29,
        "tcr_db": 3.1,
        "scenario": "Edge-Case / Angle Sensitivity",
        "description": "High incidence angle boundary target (+3.1 dB TCR). Ideal for testing angle sweep sensitivity and model divergence.",
        "tags": ["Iceberg", "Edge Case", "Model Divergence"],
    },
]


class SampleMetadata(BaseModel):
    id: str
    title: str
    target_type: str
    label: int
    inc_angle: float
    tcr_db: float
    scenario: str
    description: str
    tags: List[str]


class SampleChipResponse(BaseModel):
    id: str
    name: str
    title: str
    target_type: str
    band_1: List[float]
    band_2: List[float]
    inc_angle: float
    label: int
    tcr_db: Optional[float] = None
    scenario: Optional[str] = None
    description: Optional[str] = None


@router.get("/samples", response_model=List[SampleMetadata], tags=["datasets"])
def list_sample_datasets():
    """
    Returns curated benchmark SAR target datasets available for instant analysis.
    """
    return SAMPLE_CATALOG


@router.get("/samples/{sample_id}", response_model=SampleChipResponse, tags=["datasets"])
def get_sample_dataset(sample_id: str):
    """
    Retrieve the full radar chip (band_1, band_2, inc_angle, label) for a given sample ID.
    """
    # Find metadata
    meta = next((s for s in SAMPLE_CATALOG if s["id"] == sample_id), None)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Sample target '{sample_id}' not found in catalog")

    # Try JSON from backend/data/sample_chips
    json_path = SAMPLES_DIR / f"{sample_id}.json"
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {
                    "id": sample_id,
                    "name": f"{sample_id}.json",
                    "title": meta["title"],
                    "target_type": meta["target_type"],
                    "band_1": data["band_1"],
                    "band_2": data["band_2"],
                    "inc_angle": data["inc_angle"],
                    "label": data["label"],
                    "tcr_db": meta["tcr_db"],
                    "scenario": meta["scenario"],
                    "description": meta["description"],
                }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read sample JSON: {e}")

    # Fallback to local_data/sample_chips/*.npz
    npz_path = FALLBACK_DIR / f"{sample_id}.npz"
    if npz_path.exists():
        import numpy as np
        try:
            with np.load(npz_path) as d:
                return {
                    "id": sample_id,
                    "name": f"{sample_id}.json",
                    "title": meta["title"],
                    "target_type": meta["target_type"],
                    "band_1": [round(float(x), 4) for x in d["band_1"]],
                    "band_2": [round(float(x), 4) for x in d["band_2"]],
                    "inc_angle": round(float(d["inc_angle"]), 2),
                    "label": int(d["label"]),
                    "tcr_db": meta["tcr_db"],
                    "scenario": meta["scenario"],
                    "description": meta["description"],
                }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read sample NPZ: {e}")

    raise HTTPException(status_code=404, detail=f"Sample chip data file for '{sample_id}' not found on server")
