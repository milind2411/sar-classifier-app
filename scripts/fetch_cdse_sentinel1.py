#!/usr/bin/env python3
"""
Query Copernicus Data Space Ecosystem (CDSE) STAC catalog for Sentinel-1 GRD scenes.

Queries public Sentinel-1 IW GRD metadata by Area-of-Interest (AOI) bounding box
and UTC date window via the CDSE STAC v1 API (`https://stac.dataspace.copernicus.eu/v1`).
Browse results visually at `https://browser.stac.dataspace.copernicus.eu/`.

No credentials are embedded or required for STAC metadata search. To download
protected SAFE/GeoTIFF product assets from CDSE S3/ODATA endpoints, supply a
short-lived bearer token via the `CDSE_ACCESS_TOKEN` environment variable.

Example:
    python scripts/fetch_cdse_sentinel1.py \\
        --bbox -54.5 46.5 -51.5 48.5 \\
        --start 2025-05-01 --end 2025-05-15 \\
        --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"
DEFAULT_COLLECTION = "sentinel-1-grd"


def search_sentinel1_grd(
    bbox: List[float],
    start_date: str,
    end_date: str,
    limit: int = 10,
    collection: str = DEFAULT_COLLECTION,
    polarizations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Execute an unauthenticated STAC /search POST against CDSE for Sentinel-1 GRD scenes.
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 numbers [west, south, east, north], got {bbox}")

    datetime_range = f"{start_date}T00:00:00Z/{end_date}T23:59:59Z"
    payload: Dict[str, Any] = {
        "collections": [collection],
        "bbox": [float(v) for v in bbox],
        "datetime": datetime_range,
        "limit": int(limit),
    }
    if polarizations:
        payload["query"] = {
            "sar:polarizations": {"in": polarizations},
        }

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/geo+json, application/json",
        "User-Agent": "sar-classifier-app/1.0",
    }
    token = os.getenv("CDSE_ACCESS_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        STAC_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def summarize_features(stac_response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract concise product summaries and measurement asset URLs from STAC features."""
    summaries = []
    for feat in stac_response.get("features", []):
        props = feat.get("properties", {})
        assets = feat.get("assets", {})
        tif_assets = {
            k: v.get("href")
            for k, v in assets.items()
            if isinstance(v, dict)
            and (
                "tiff" in str(v.get("type", "")).lower()
                or str(v.get("href", "")).lower().endswith((".tif", ".tiff"))
            )
        }
        summaries.append(
            {
                "id": feat.get("id"),
                "datetime": props.get("datetime"),
                "instrument_mode": props.get("sar:instrument_mode"),
                "polarizations": props.get("sar:polarizations"),
                "orbit_state": props.get("sat:orbit_state"),
                "bbox": feat.get("bbox"),
                "geotiff_assets": tif_assets,
            }
        )
    return summaries


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Query CDSE STAC v1 for Sentinel-1 GRD scenes by AOI bbox and date range."
    )
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        default=[-54.5, 46.5, -51.5, 48.5],
        help="Geographic WGS84 bounding box (default: Grand Banks Iceberg Alley).",
    )
    parser.add_argument("--start", default="2025-05-01", help="Start UTC date YYYY-MM-DD.")
    parser.add_argument("--end", default="2025-05-15", help="End UTC date YYYY-MM-DD.")
    parser.add_argument("--limit", type=int, default=5, help="Max STAC items to return.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary instead of table.")
    args = parser.parse_args(argv)

    try:
        raw = search_sentinel1_grd(
            bbox=args.bbox,
            start_date=args.start,
            end_date=args.end,
            limit=args.limit,
        )
    except urllib.error.HTTPError as exc:
        print(f"CDSE STAC query failed: HTTP {exc.code} {exc.reason}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Network error contacting {STAC_SEARCH_URL}: {exc.reason}", file=sys.stderr)
        return 1

    items = summarize_features(raw)
    if args.json:
        print(json.dumps({"count": len(items), "items": items}, indent=2))
        return 0

    print(f"Found {len(items)} Sentinel-1 GRD item(s) matching bbox={args.bbox} [{args.start}..{args.end}]:")
    for idx, item in enumerate(items, start=1):
        print(
            f"  [{idx}] {item['id']} | dt={item['datetime']} | mode={item['instrument_mode']} "
            f"| pol={item['polarizations']} | orbit={item['orbit_state']} | tiffs={len(item['geotiff_assets'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
