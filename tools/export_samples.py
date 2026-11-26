#!/usr/bin/env python3
"""
Export sample chips from local_data/sample_chips/*.npz to frontend/public/sample_chips/*.json
and backend/data/sample_chips/*.json.
"""

import json
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "local_data" / "sample_chips"
OUTPUT_DIR = PROJECT_ROOT / "frontend" / "public" / "sample_chips"
BACKEND_DIR = PROJECT_ROOT / "backend" / "data" / "sample_chips"

def export_all():
    if not INPUT_DIR.exists():
        print(f"Error: {INPUT_DIR} does not exist")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BACKEND_DIR.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(INPUT_DIR.glob("*.npz"))
    print(f"Found {len(npz_files)} .npz chips to export...")

    for npz_path in npz_files:
        stem = npz_path.stem
        with np.load(npz_path) as data:
            chip_dict = {
                "id": stem,
                "name": f"{stem}.json",
                "band_1": [round(float(x), 4) for x in data["band_1"]],
                "band_2": [round(float(x), 4) for x in data["band_2"]],
                "inc_angle": round(float(data["inc_angle"]), 2),
                "label": int(data["label"]),
            }

        # Write to frontend/public/sample_chips
        out_frontend = OUTPUT_DIR / f"{stem}.json"
        with open(out_frontend, "w", encoding="utf-8") as f:
            json.dump(chip_dict, f)

        # Write to backend/data/sample_chips
        out_backend = BACKEND_DIR / f"{stem}.json"
        with open(out_backend, "w", encoding="utf-8") as f:
            json.dump(chip_dict, f)

        size_kb = out_frontend.stat().st_size / 1024
        print(f"  [OK] Exported {stem}.json ({size_kb:.1f} KB)")

    print(f"\nAll {len(npz_files)} sample chips exported successfully to {OUTPUT_DIR} and {BACKEND_DIR}!")

if __name__ == "__main__":
    export_all()
