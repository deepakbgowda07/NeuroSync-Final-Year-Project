"""
shared/unified_db.py
====================
Unified SQLite persistence layer for the integrated NeuroSync Patient &
Doctor Dashboard. Stores linked EEG sessions, Rehab sessions, BBSI scores,
patient profiles/preferences, daily plans, appointments, and AI summaries.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UNIFIED_DB_PATH = str(REPO_ROOT / "outputs" / "neurosync_unified.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS unified_patients (
    patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_code TEXT UNIQUE NOT NULL,
    email TEXT,
    password_hash TEXT DEFAULT '',
    full_name TEXT NOT NULL,
    age INTEGER DEFAULT 45,
    gender TEXT DEFAULT 'Male',
    condition_title TEXT DEFAULT 'Stroke Rehabilitation',
    affected_side TEXT DEFAULT 'Left',
    recovery_week INTEGER DEFAULT 1,
    assigned_doctor TEXT DEFAULT 'Dr. Priya Sharma',
    status_tier TEXT DEFAULT 'Stable',
    estimated_recovery_weeks REAL DEFAULT 4.2,
    recovery_estimate_delta_pct REAL DEFAULT -18.0,
    compliance_percent REAL DEFAULT 90.0,
    sessions_completed INTEGER DEFAULT 9,
    sessions_target INTEGER DEFAULT 10,
    next_session_at TEXT DEFAULT 'Tomorrow, 10:00 AM',
    eeg_device TEXT DEFAULT 'NeuroSync 8-Ch EEG Headset',
    camera_device TEXT DEFAULT 'Integrated Laptop Webcam (720p)',
    share_with_doctor INTEGER DEFAULT 1,
    notify_alerts INTEGER DEFAULT 1,
    notes TEXT DEFAULT '',
    cv_patient_id INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS eeg_sessions (
    eeg_session_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    recorded_at TEXT NOT NULL,
    duration_seconds REAL DEFAULT 30.0,
    total_windows INTEGER DEFAULT 14,
    dominant_state TEXT DEFAULT 'normal',
    state_confidence REAL DEFAULT 0.86,
    predicted_polarity TEXT DEFAULT 'NEUTRAL',
    brain_state_score REAL DEFAULT 76.0,
    cognitive_load_score REAL DEFAULT 52.0,
    relaxation_score REAL DEFAULT 74.0,
    activation_score REAL DEFAULT 64.0,
    fatigue_indicator REAL DEFAULT 38.0,
    eeg_stability_score REAL DEFAULT 88.0,
    delta_relative REAL DEFAULT 0.12,
    theta_relative REAL DEFAULT 0.18,
    alpha_relative REAL DEFAULT 0.32,
    beta_relative REAL DEFAULT 0.24,
    gamma_relative REAL DEFAULT 0.14,
    signal_quality TEXT DEFAULT 'Good',
    anomaly_score_mean REAL DEFAULT 0.24,
    anomaly_score_peak REAL DEFAULT 0.51,
    candidate_windows INTEGER DEFAULT 0,
    persistent_windows INTEGER DEFAULT 0,
    persistent_percent REAL DEFAULT 0.0,
    persistent_episodes INTEGER DEFAULT 0,
    longest_episode_seconds REAL DEFAULT 0.0,
    session_anomaly_status TEXT DEFAULT 'STABLE',
    prob_angry REAL DEFAULT 0.04,
    prob_happy REAL DEFAULT 0.06,
    prob_normal REAL DEFAULT 0.86,
    prob_sad REAL DEFAULT 0.04,
    waveform_json TEXT,
    window_results_json TEXT,
    patient_ai_report TEXT,
    doctor_ai_report TEXT,
    source_filename TEXT DEFAULT 'sample_recording.csv',
    FOREIGN KEY (patient_id) REFERENCES unified_patients (patient_id)
);

CREATE TABLE IF NOT EXISTS rehab_sessions (
    rehab_session_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    recorded_at TEXT NOT NULL,
    exercise_name TEXT NOT NULL,
    reps_completed INTEGER DEFAULT 12,
    reps_target INTEGER DEFAULT 15,
    movement_quality REAL DEFAULT 87.0,
    form_accuracy REAL DEFAULT 87.0,
    rom_deg REAL DEFAULT 82.0,
    rom_score REAL DEFAULT 84.0,
    posture_status TEXT DEFAULT 'Good',
    smoothness_score REAL DEFAULT 85.0,
    compensation_count INTEGER DEFAULT 0,
    duration_seconds REAL DEFAULT 180.0,
    feedback_summary TEXT DEFAULT 'Smooth, controlled motion with good shoulder alignment.',
    source_mode TEXT DEFAULT 'webcam',
    cv_session_id INTEGER,
    joint_angles_json TEXT,
    FOREIGN KEY (patient_id) REFERENCES unified_patients (patient_id)
);

CREATE TABLE IF NOT EXISTS bbsi_records (
    bbsi_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    recorded_at TEXT NOT NULL,
    bbsi_score REAL NOT NULL,
    brain_contribution REAL NOT NULL,
    body_contribution REAL NOT NULL,
    sync_label TEXT NOT NULL,
    status_tier TEXT NOT NULL,
    eeg_session_id INTEGER,
    rehab_session_id INTEGER,
    interpretation TEXT,
    FOREIGN KEY (patient_id) REFERENCES unified_patients (patient_id)
);

CREATE TABLE IF NOT EXISTS daily_plan_items (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    category TEXT DEFAULT 'rehab',
    progress_text TEXT DEFAULT 'Waiting',
    is_completed INTEGER DEFAULT 0,
    sort_order INTEGER DEFAULT 0,
    FOREIGN KEY (patient_id) REFERENCES unified_patients (patient_id)
);

CREATE TABLE IF NOT EXISTS doctor_notes_messages (
    msg_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    sender TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES unified_patients (patient_id)
);

CREATE TABLE IF NOT EXISTS appointments (
    appt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    scheduled_for TEXT NOT NULL,
    title TEXT NOT NULL,
    doctor_name TEXT DEFAULT 'Dr. Priya Sharma',
    status TEXT DEFAULT 'Scheduled',
    FOREIGN KEY (patient_id) REFERENCES unified_patients (patient_id)
);

CREATE TABLE IF NOT EXISTS patient_calibrations (
    calibration_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER UNIQUE NOT NULL,
    calibrated_at TEXT NOT NULL,
    calibrated_by TEXT DEFAULT 'Doctor',
    model_path TEXT NOT NULL,
    total_windows INTEGER DEFAULT 0,
    normal_windows INTEGER DEFAULT 0,
    window_counts_json TEXT DEFAULT '{}',
    source_filenames_json TEXT DEFAULT '{}',
    baseline_summary_json TEXT DEFAULT '{}',
    FOREIGN KEY (patient_id) REFERENCES unified_patients (patient_id)
);

CREATE TABLE IF NOT EXISTS doctors (
    doctor_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_code TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    specialty TEXT DEFAULT 'Neuro-Rehabilitation',
    license_number TEXT DEFAULT '',
    password_hash TEXT NOT NULL,
    is_active INTEGER DEFAULT 1,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS doctor_invite_codes (
    invite_id INTEGER PRIMARY KEY AUTOINCREMENT,
    code_hash TEXT UNIQUE NOT NULL,
    code_hint TEXT DEFAULT '',
    issued_by TEXT DEFAULT 'Clinic Admin',
    intended_email TEXT DEFAULT '',
    max_uses INTEGER DEFAULT 1,
    uses_count INTEGER DEFAULT 0,
    is_active INTEGER DEFAULT 1,
    expires_at TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    token_id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    token_hash TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used INTEGER DEFAULT 0,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def _migrate_unified_db(conn: sqlite3.Connection) -> None:
    """Apply idempotent schema migrations for existing SQLite databases."""
    cols = {
        row[1]
        for row in conn.execute("PRAGMA table_info(unified_patients)").fetchall()
    }
    if "email" not in cols:
        conn.execute("ALTER TABLE unified_patients ADD COLUMN email TEXT")
    if "password_hash" not in cols:
        conn.execute("ALTER TABLE unified_patients ADD COLUMN password_hash TEXT DEFAULT ''")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_unified_patients_email "
        "ON unified_patients(LOWER(email)) WHERE email IS NOT NULL AND email != ''"
    )


def init_unified_db(db_path: str = DEFAULT_UNIFIED_DB_PATH) -> str:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(SCHEMA)
        _migrate_unified_db(conn)
        conn.commit()
    finally:
        conn.close()
    return str(path)


@contextmanager
def get_unified_conn(db_path: str = DEFAULT_UNIFIED_DB_PATH) -> Iterator[sqlite3.Connection]:
    init_unified_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def rows_to_dicts(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


def safe_json_loads(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback
