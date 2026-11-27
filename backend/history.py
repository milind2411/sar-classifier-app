"""
Prediction history tracking using SQLite (built-in sqlite3).
Persists predictions made by the API into backend/data/predictions.db.
"""

import csv
import io
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).parent / "data" / "predictions.db"
_current_db_path: Path = DEFAULT_DB_PATH
_HITL_COLUMNS = (
    ("analyst_label", "TEXT"),
    ("analyst_notes", "TEXT"),
    ("reviewed_at", "TEXT"),
)


def _ensure_hitl_columns(conn: sqlite3.Connection) -> None:
    """Safely migrate existing predictions tables to include HITL feedback columns."""
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(predictions)")
    existing = {row[1] for row in cursor.fetchall()}
    for col_name, col_type in _HITL_COLUMNS:
        if col_name not in existing:
            cursor.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}")


def get_db_path() -> Path:
    env_path = os.environ.get("PREDICTIONS_DB_PATH")
    if env_path:
        return Path(env_path)
    return _current_db_path


def set_db_path(path: Path):
    global _current_db_path
    _current_db_path = path
    init_db(path)


def init_db(db_path: Optional[Path] = None):
    """Initialize SQLite database, ensure predictions table exists, and migrate HITL columns."""
    target_path = db_path or get_db_path()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                probability_iceberg REAL NOT NULL,
                confidence REAL NOT NULL,
                inc_angle REAL,
                model_used TEXT NOT NULL,
                source TEXT NOT NULL,
                analyst_label TEXT,
                analyst_notes TEXT,
                reviewed_at TEXT
            )
            """
        )
        _ensure_hitl_columns(conn)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions(timestamp DESC)"
        )
        conn.commit()


def is_history_enabled() -> bool:
    """
    Check if prediction history collection and retrieval are enabled via environment variable.
    Defaults to True. If HISTORY_ENABLED is '0', 'false', 'no', or 'off', returns False.
    """
    val = os.environ.get("HISTORY_ENABLED", "true").strip().lower()
    return val not in ("0", "false", "no", "off")


def is_logging_enabled() -> bool:
    """
    Guard: if history is disabled, or if TESTING environment variable is set and we are pointing
    at the production default database, do not log to prevent test noise.
    """
    if not is_history_enabled():
        return False
    if os.environ.get("DISABLE_PREDICTION_LOGGING", "").lower() in ("1", "true", "yes"):
        return False
    is_testing = os.environ.get("TESTING", "").lower() in ("1", "true", "yes")
    if is_testing and get_db_path().resolve() == DEFAULT_DB_PATH.resolve():
        return False
    return True



def log_prediction(
    predicted_class: str,
    probability_iceberg: float,
    confidence: float,
    inc_angle: Optional[float],
    model_used: str = "resnet50",
    source: str = "predict",
    timestamp: Optional[str] = None,
) -> Optional[int]:
    """
    Insert a prediction record into the SQLite database.
    """
    if not is_logging_enabled():
        return None

    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()

    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO predictions (
                    timestamp, predicted_class, probability_iceberg,
                    confidence, inc_angle, model_used, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    predicted_class,
                    float(probability_iceberg),
                    float(confidence),
                    float(inc_angle) if inc_angle is not None else None,
                    model_used,
                    source,
                ),
            )
            conn.commit()
            return cursor.lastrowid
    except Exception as e:
        logger.error(f"Failed to log prediction to {db_path}: {e}")
        return None


_SELECT_COLUMNS = (
    "id, timestamp, predicted_class, probability_iceberg, confidence, "
    "inc_angle, model_used, source, analyst_label, analyst_notes, reviewed_at"
)


def _normalize_analyst_label(label: str) -> str:
    cleaned = str(label).strip().lower()
    if cleaned == "ship":
        return "Ship"
    if cleaned == "iceberg":
        return "Iceberg"
    raise ValueError("analyst_label must be 'Ship' or 'Iceberg'")


def _safe_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula-injection prefixes on untrusted free-text cells."""
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def get_history(limit: int = 50) -> List[Dict[str, Any]]:
    """
    Fetch the most recent predictions ordered newest-first (capped at 200).
    """
    limit = min(max(1, limit), 200)
    db_path = get_db_path()
    if not db_path.exists():
        return []

    try:
        with sqlite3.connect(db_path) as conn:
            _ensure_hitl_columns(conn)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    except Exception as e:
        logger.error(f"Failed to fetch history from {db_path}: {e}")
        return []


def update_prediction_review(
    prediction_id: int,
    analyst_label: str,
    analyst_notes: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Record operator confirmation/override on a logged prediction row."""
    canonical_label = _normalize_analyst_label(analyst_label)
    cleaned_notes = analyst_notes.strip() if isinstance(analyst_notes, str) and analyst_notes.strip() else None
    reviewed_at = datetime.now(timezone.utc).isoformat()

    db_path = get_db_path()
    if not db_path.exists():
        return None

    with sqlite3.connect(db_path) as conn:
        _ensure_hitl_columns(conn)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE predictions
            SET analyst_label = ?, analyst_notes = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (canonical_label, cleaned_notes, reviewed_at, int(prediction_id)),
        )
        if cursor.rowcount == 0:
            conn.commit()
            return None
        conn.commit()
        cursor.execute(f"SELECT {_SELECT_COLUMNS} FROM predictions WHERE id = ?", (int(prediction_id),))
        row = cursor.fetchone()
        return dict(row) if row is not None else None


def get_audit_records(reviewed_only: bool = False) -> List[Dict[str, Any]]:
    """Return full audit history ordered oldest-to-newest for audit/retraining export."""
    db_path = get_db_path()
    if not db_path.exists():
        return []

    with sqlite3.connect(db_path) as conn:
        _ensure_hitl_columns(conn)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        where = "WHERE analyst_label IS NOT NULL" if reviewed_only else ""
        cursor.execute(f"SELECT {_SELECT_COLUMNS} FROM predictions {where} ORDER BY id ASC")
        return [dict(row) for row in cursor.fetchall()]


def export_history_csv(reviewed_only: bool = False) -> str:
    """Serialize prediction history and HITL overrides as a retraining-ready CSV string."""
    records = get_audit_records(reviewed_only=reviewed_only)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "timestamp",
            "predicted_class",
            "probability_iceberg",
            "confidence",
            "inc_angle",
            "model_used",
            "source",
            "analyst_label",
            "ground_truth_binary",
            "is_override",
            "analyst_notes",
            "reviewed_at",
        ]
    )
    for rec in records:
        label = rec.get("analyst_label")
        if label == "Iceberg":
            gt_bin = 1
            is_override = str(rec.get("predicted_class", "").lower() != "iceberg").lower()
        elif label == "Ship":
            gt_bin = 0
            is_override = str(rec.get("predicted_class", "").lower() != "ship").lower()
        else:
            gt_bin = ""
            is_override = ""

        writer.writerow(
            [
                rec["id"],
                rec["timestamp"],
                rec["predicted_class"],
                f"{float(rec['probability_iceberg']):.6f}",
                f"{float(rec['confidence']):.6f}",
                f"{float(rec['inc_angle']):.3f}" if rec.get("inc_angle") is not None else "",
                rec["model_used"],
                rec["source"],
                label or "",
                gt_bin,
                is_override,
                _safe_csv_cell(rec.get("analyst_notes")),
                rec.get("reviewed_at") or "",
            ]
        )
    return buf.getvalue()


# On import, initialize database at backend/data/predictions.db
init_db(DEFAULT_DB_PATH)
