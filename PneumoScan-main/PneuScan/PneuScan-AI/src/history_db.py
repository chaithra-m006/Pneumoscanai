"""
PneuScan AI - Patient Diagnostic History Database
-------------------------------------------------
Stores patient diagnostic screening history in a local SQLite database
(patient metadata, detection results, bounding boxes, and image artifacts).
"""

from pathlib import Path
import sqlite3
import json
from datetime import datetime
import uuid

DB_PATH = Path(__file__).resolve().parent.parent / "pneuscan_history.db"


def get_db_connection():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patient_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_uuid TEXT UNIQUE NOT NULL,
            patient_name TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            patient_age TEXT,
            patient_gender TEXT,
            clinical_notes TEXT,
            test_timestamp TEXT NOT NULL,
            result_summary TEXT NOT NULL,
            detections_count INTEGER NOT NULL,
            peak_confidence REAL NOT NULL,
            localization TEXT NOT NULL,
            risk_category TEXT NOT NULL,
            total_area_pct REAL NOT NULL,
            original_image TEXT,
            result_image TEXT,
            heatmap_image TEXT,
            boxes_json TEXT
        )
    """)

    conn.commit()
    conn.close()


def ensure_history_owner_column():
    """Add account ownership without deleting existing records."""
    conn = get_db_connection()

    try:
        columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(patient_history)"
            ).fetchall()
        }

        if "owner_username" not in columns:
            conn.execute("""
                ALTER TABLE patient_history
                ADD COLUMN owner_username TEXT
            """)
            conn.commit()
    finally:
        conn.close()


def add_history_record(
    patient_name,
    patient_id,
    patient_age,
    patient_gender,
    clinical_notes,
    result_summary,
    detections_count,
    peak_confidence,
    localization,
    risk_category,
    total_area_pct,
    original_image,
    result_image,
    heatmap_image,
    boxes,
    owner_username=None
):
    """Save a diagnostic history record."""
    init_db()
    ensure_history_owner_column()

    conn = get_db_connection()

    try:
        cursor = conn.cursor()

        record_uuid = uuid.uuid4().hex[:12].upper()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cursor.execute("""
            INSERT INTO patient_history (
                record_uuid,
                patient_name,
                patient_id,
                patient_age,
                patient_gender,
                clinical_notes,
                test_timestamp,
                result_summary,
                detections_count,
                peak_confidence,
                localization,
                risk_category,
                total_area_pct,
                original_image,
                result_image,
                heatmap_image,
                boxes_json,
                owner_username
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record_uuid,
            patient_name or "Anonymous Patient",
            patient_id or f"MRN-{record_uuid[:6]}",
            patient_age or "N/A",
            patient_gender or "Unspecified",
            clinical_notes or "Routine radiographic screening",
            now_str,
            result_summary,
            int(detections_count),
            float(peak_confidence),
            localization,
            risk_category,
            float(total_area_pct),
            original_image,
            result_image,
            heatmap_image,
            json.dumps(boxes or []),
            owner_username
        ))

        conn.commit()
        return record_uuid

    finally:
        conn.close()


def get_all_records(limit=100, owner_username=None):
    """Retrieve records, optionally filtered by patient account."""
    init_db()
    ensure_history_owner_column()

    conn = get_db_connection()

    try:
        if owner_username is not None:
            rows = conn.execute("""
                SELECT *
                FROM patient_history
                WHERE owner_username = ?
                ORDER BY id DESC
                LIMIT ?
            """, (owner_username, limit)).fetchall()
        else:
            rows = conn.execute("""
                SELECT *
                FROM patient_history
                ORDER BY id DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def get_record_by_uuid(record_uuid):
    """Retrieve one record by its unique ID."""
    init_db()

    conn = get_db_connection()

    try:
        row = conn.execute("""
            SELECT *
            FROM patient_history
            WHERE record_uuid = ?
        """, (record_uuid,)).fetchone()

        return dict(row) if row else None

    finally:
        conn.close()


def delete_record_by_uuid(record_uuid):
    """Delete one record by its unique ID."""
    init_db()

    conn = get_db_connection()

    try:
        conn.execute("""
            DELETE FROM patient_history
            WHERE record_uuid = ?
        """, (record_uuid,))

        conn.commit()

    finally:
        conn.close()


# Initialize and safely update the existing database.
init_db()
ensure_history_owner_column()