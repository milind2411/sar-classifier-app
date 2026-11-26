#!/usr/bin/env python3
"""
Chip extraction tool for Kaggle Statoil/C-CORE Iceberg Classifier Challenge data.

Extracts an individual radar chip from a user-provided `train.json` file and
writes a standalone chip file (.json or .npz) that the SAR-Vision Dropzone accepts.

Contains NO dataset contents or proprietary competition data.

Usage:
    python tools/make_chip.py --train /path/to/train.json --index 0 --out chip_0.json
    python tools/make_chip.py --train /path/to/train.json --id dfd5f152 --out chip.json
    python tools/make_chip.py --train /path/to/train.json --id <na_angle_id> --angle 39.5 --out chip.json
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Extract a single SAR chip from train.json for use with SAR-Vision."
    )
    parser.add_argument(
        "--train",
        type=str,
        required=True,
        help="Path to the user's local train.json from the Kaggle competition.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--index",
        type=int,
        help="0-based integer index of the chip in train.json.",
    )
    group.add_argument(
        "--id",
        type=str,
        help="String target ID of the chip in train.json.",
    )
    parser.add_argument(
        "--angle",
        type=float,
        default=None,
        help="Incidence angle in degrees. Required if the record's angle in train.json is 'na'.",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output filepath (must end in .json or .npz).",
    )

    args = parser.parse_args()

    train_path = Path(args.train)
    if not train_path.exists():
        print(f"Error: Dataset file not found: {train_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {train_path}...")
    try:
        with open(train_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading {train_path}: {e}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(data, list):
        print(f"Error: Expected a JSON array of records in {train_path}.", file=sys.stderr)
        sys.exit(1)

    # Locate the target record
    record = None
    if args.index is not None:
        if args.index < 0 or args.index >= len(data):
            print(
                f"Error: --index {args.index} is out of bounds (dataset contains {len(data)} items, valid range 0..{len(data)-1}).",
                file=sys.stderr,
            )
            sys.exit(1)
        record = data[args.index]
    elif args.id is not None:
        for item in data:
            if str(item.get("id")) == args.id:
                record = item
                break
        if record is None:
            print(f"Error: Chip with id '{args.id}' not found in {train_path}.", file=sys.stderr)
            sys.exit(1)

    # Validate required bands
    if "band_1" not in record or "band_2" not in record:
        print("Error: Record is missing 'band_1' or 'band_2'.", file=sys.stderr)
        sys.exit(1)

    band_1 = record["band_1"]
    band_2 = record["band_2"]

    if len(band_1) != 5625 or len(band_2) != 5625:
        print(
            f"Error: Invalid band dimensions. Expected 5625 floats (75x75), got {len(band_1)} and {len(band_2)}.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Validate incidence angle
    raw_angle = record.get("inc_angle")
    angle = None

    if raw_angle is not None and str(raw_angle).strip().lower() != "na":
        try:
            angle = float(raw_angle)
        except (ValueError, TypeError):
            pass

    if angle is None:
        if args.angle is None:
            print(
                f"Error: Record '{record.get('id', 'unknown')}' has inc_angle '{raw_angle}'. "
                "You must supply an angle via --angle (e.g. --angle 39.5).",
                file=sys.stderr,
            )
            sys.exit(1)
        angle = float(args.angle)
    elif args.angle is not None:
        # User explicitly supplied angle override
        angle = float(args.angle)

    chip_id = str(record.get("id", f"chip_{args.index if args.index is not None else args.id}"))
    label = record.get("is_iceberg", record.get("label"))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.suffix.lower() == ".json":
        payload = {
            "id": chip_id,
            "band_1": [float(v) for v in band_1],
            "band_2": [float(v) for v in band_2],
            "inc_angle": float(angle),
        }
        if label is not None:
            payload["is_iceberg"] = int(label)
            payload["label"] = int(label)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        print(f"Successfully wrote chip {chip_id} to JSON: {out_path}")

    elif out_path.suffix.lower() == ".npz":
        b1_arr = np.array(band_1, dtype=np.float32)
        b2_arr = np.array(band_2, dtype=np.float32)
        save_dict = {
            "band_1": b1_arr,
            "band_2": b2_arr,
            "inc_angle": float(angle),
        }
        if label is not None:
            save_dict["label"] = int(label)
        np.savez(out_path, **save_dict)
        print(f"Successfully wrote chip {chip_id} to NPZ: {out_path}")

    else:
        print(f"Error: Unsupported output extension '{out_path.suffix}'. Use .json or .npz.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
