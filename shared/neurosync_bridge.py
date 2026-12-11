"""
shared/neurosync_bridge.py
==========================
Unified Python bridge connecting:
  1. Neurotechnology EEG pipeline (`neurotechnology/neurosync_core.py`, `gemini_report.py`)
  2. Computer Vision Rehab pipeline (`ai-computer-vision/StrokeRehabAI_LOCAL/`)
  3. Brain-Body Synchronization Index (`shared/bbsi.py`)
  4. Unified SQLite persistence (`shared/unified_db.py`)
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from shared.auth_utils import (
    get_bootstrap_doctor_invite_code,
    hash_password,
    hash_secret_code,
    normalize_email,
)
from shared.bbsi import BBSIResult, compute_bbsi
from shared.unified_db import (
    DEFAULT_UNIFIED_DB_PATH,
    get_unified_conn,
    init_unified_db,
    rows_to_dicts,
    safe_json_loads,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NEUROTECH_DIR = REPO_ROOT / "neurotechnology"
NEUROTECH_DATA_DIR = NEUROTECH_DIR / "data"
CV_DIR = REPO_ROOT / "ai-computer-vision" / "StrokeRehabAI_LOCAL"
CV_DB_PATH = CV_DIR / "outputs" / "database" / "stroke_rehab.db"


def _ensure_neurotech_on_path() -> None:
    s = str(NEUROTECH_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)


def _ensure_cv_on_path() -> None:
    s = str(CV_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)


def get_system_capabilities() -> Dict[str, Any]:
    """Check which optional engines (EEG ML, CV MediaPipe/PyTorch, Gemini) are available."""
    caps: Dict[str, Any] = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "eeg_available": False,
        "eeg_error": None,
        "cv_available": False,
        "cv_error": None,
        "gemini_available": False,
        "sample_eeg_files": [],
    }

    try:
        _ensure_neurotech_on_path()
        import neurosync_core  # noqa: F401
        caps["eeg_available"] = True
    except Exception as exc:
        caps["eeg_error"] = str(exc)

    if NEUROTECH_DATA_DIR.exists():
        caps["sample_eeg_files"] = sorted(p.name for p in NEUROTECH_DATA_DIR.glob("*.csv"))

    try:
        import cv2  # noqa: F401
        import mediapipe as mp  # noqa: F401
        if hasattr(mp, "solutions"):
            caps["cv_available"] = True
        else:
            caps["cv_error"] = "mediapipe missing mp.solutions (requires mediapipe==0.10.14 on Python 3.10)"
    except Exception as exc:
        caps["cv_error"] = str(exc)

    try:
        from google import genai  # noqa: F401
        caps["gemini_available"] = True
    except Exception:
        caps["gemini_available"] = False

    return caps


# ------------------------------------------------------------------
# EEG Calibration & Analysis
# ------------------------------------------------------------------

def get_sample_calibration_paths() -> Dict[str, Path]:
    """Return paths to the 4 bundled calibration CSVs if present."""
    mapping = {
        "happy": NEUROTECH_DATA_DIR / "happy(1).csv",
        "normal": NEUROTECH_DATA_DIR / "normal.csv",
        "sad": NEUROTECH_DATA_DIR / "sad(1).csv",
        "angry": NEUROTECH_DATA_DIR / "angry(1).csv",
    }
    return {k: v for k, v in mapping.items() if v.exists()}


def extract_waveform_preview(csv_source: Any, max_points: int = 180) -> Dict[str, List[float]]:
    """Read raw 8-channel EEG CSV into a compact downsampled dict for fast UI plotting."""
    try:
        if hasattr(csv_source, "seek"):
            csv_source.seek(0)
        df = pd.read_csv(csv_source)
        if hasattr(csv_source, "seek"):
            csv_source.seek(0)
    except Exception:
        return _generate_synthetic_waveform()

    time_col = None
    for c in df.columns:
        if str(c).strip().lower() in ("time", "timestamp", "ts", "t"):
            time_col = c
            break

    channels = [c for c in df.columns if c != time_col and pd.api.types.is_numeric_dtype(df[c])][:8]
    if not channels:
        return _generate_synthetic_waveform()

    # Use up to first 12 seconds (~3072 rows at 256Hz) and downsample cleanly
    n_take = min(len(df), 3072)
    step = max(1, n_take // max_points)
    sub = df.iloc[:n_take:step]

    t_vals = (
        pd.to_numeric(sub[time_col], errors="coerce").fillna(0).round(3).tolist()
        if time_col
        else [round(i * 0.05, 3) for i in range(len(sub))]
    )
    out: Dict[str, List[float]] = {"time": t_vals}
    for idx, ch in enumerate(channels, start=1):
        vals = pd.to_numeric(sub[ch], errors="coerce").fillna(0.0).values
        vals = vals - np.mean(vals)
        out[f"ch{idx}"] = [round(float(v), 3) for v in vals]
    return out


def _generate_synthetic_waveform(seed: int = 7, points: int = 160) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8.0, points)
    out: Dict[str, List[float]] = {"time": [round(float(x), 3) for x in t]}
    for ch in range(1, 9):
        freq1 = 8.0 + ch * 0.6
        freq2 = 15.0 + ch * 0.4
        sig = 6.5 * np.sin(2 * np.pi * freq1 * t * 0.25 + ch) + 3.0 * np.cos(2 * np.pi * freq2 * t * 0.2) + rng.normal(0, 1.5, points)
        out[f"ch{ch}"] = [round(float(v), 3) for v in sig]
    return out


def train_personal_eeg_model(recordings: List[Tuple[Any, str]]) -> Tuple[pd.DataFrame, Any]:
    """Run the real NeuroSync calibration + SVM + IsolationForest training."""
    _ensure_neurotech_on_path()
    from neurosync_core import build_calibration_dataset, train_personalized_model

    calibration_df = build_calibration_dataset(recordings)
    model = train_personalized_model(calibration_df)
    return calibration_df, model


def get_models_dir(db_path: str = DEFAULT_UNIFIED_DB_PATH) -> Path:
    """Return directory for persisted per-patient EEG models alongside the DB."""
    models_dir = Path(db_path).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def calibrate_patient_eeg_model(
    *,
    patient_id: int,
    recordings: List[Tuple[Any, str]],
    source_filenames: Optional[Dict[str, str]] = None,
    calibrated_by: str = "Doctor",
    db_path: str = DEFAULT_UNIFIED_DB_PATH,
) -> Dict[str, Any]:
    """
    Calibrate a patient's personal EEG baseline (normal) and 4-state classifier
    (normal, happy, sad, angry), persist the trained model to disk, and record
    calibration metadata in `patient_calibrations`.
    """
    for src, _ in recordings:
        if hasattr(src, "seek"):
            src.seek(0)

    calibration_df, model = train_personal_eeg_model(recordings)

    models_dir = get_models_dir(db_path)
    model_file = models_dir / f"patient_{patient_id}_eeg_model.pkl"
    with open(model_file, "wb") as fh:
        pickle.dump(model, fh)

    label_series = calibration_df["label"].astype(str).str.lower().str.strip()
    window_counts = {str(k): int(v) for k, v in label_series.value_counts().to_dict().items()}
    total_windows = int(len(calibration_df))
    normal_windows = int(window_counts.get("normal", 0))

    baseline_summary: Dict[str, float] = {}
    if getattr(model, "baseline", None) is not None and model.baseline.mean is not None:
        for col in (
            "delta_relative",
            "theta_relative",
            "alpha_relative",
            "beta_relative",
            "gamma_relative",
            "spectral_entropy",
            "theta_beta_ratio",
            "alpha_beta_ratio",
        ):
            if col in model.baseline.mean:
                baseline_summary[col] = round(float(model.baseline.mean[col]), 4)

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filenames_clean = source_filenames or {}
    with get_unified_conn(db_path) as conn:
        conn.execute(
            """INSERT INTO patient_calibrations (
                patient_id, calibrated_at, calibrated_by, model_path,
                total_windows, normal_windows, window_counts_json,
                source_filenames_json, baseline_summary_json
            ) VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(patient_id) DO UPDATE SET
                calibrated_at = excluded.calibrated_at,
                calibrated_by = excluded.calibrated_by,
                model_path = excluded.model_path,
                total_windows = excluded.total_windows,
                normal_windows = excluded.normal_windows,
                window_counts_json = excluded.window_counts_json,
                source_filenames_json = excluded.source_filenames_json,
                baseline_summary_json = excluded.baseline_summary_json""",
            (
                patient_id,
                now_iso,
                calibrated_by,
                str(model_file),
                total_windows,
                normal_windows,
                json.dumps(window_counts),
                json.dumps(filenames_clean),
                json.dumps(baseline_summary),
            ),
        )

    return {
        "patient_id": patient_id,
        "calibrated_at": now_iso,
        "calibrated_by": calibrated_by,
        "model_path": str(model_file),
        "total_windows": total_windows,
        "normal_windows": normal_windows,
        "window_counts": window_counts,
        "source_filenames": filenames_clean,
        "baseline_summary": baseline_summary,
        "calibration_df": calibration_df,
        "model": model,
    }


def get_patient_calibration_info(
    patient_id: int,
    db_path: str = DEFAULT_UNIFIED_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Return stored calibration metadata for a patient, or None if uncalibrated."""
    with get_unified_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM patient_calibrations WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    model_exists = Path(d["model_path"]).exists()
    return {
        "patient_id": int(d["patient_id"]),
        "calibrated_at": d["calibrated_at"],
        "calibrated_by": d["calibrated_by"],
        "model_path": d["model_path"],
        "model_exists": model_exists,
        "total_windows": int(d["total_windows"]),
        "normal_windows": int(d["normal_windows"]),
        "window_counts": safe_json_loads(d.get("window_counts_json"), {}),
        "source_filenames": safe_json_loads(d.get("source_filenames_json"), {}),
        "baseline_summary": safe_json_loads(d.get("baseline_summary_json"), {}),
    }


def load_patient_eeg_model(
    patient_id: int,
    db_path: str = DEFAULT_UNIFIED_DB_PATH,
) -> Optional[Any]:
    """Load the persisted `NeuroSyncPersonalModel` for a patient if calibrated."""
    info = get_patient_calibration_info(patient_id, db_path)
    if not info or not info["model_exists"]:
        return None
    _ensure_neurotech_on_path()
    try:
        with open(info["model_path"], "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


def analyze_eeg_for_patient(
    *,
    file_source: Any,
    personal_model: Any,
    patient_id: int,
    source_filename: str = "uploaded_eeg.csv",
    db_path: str = DEFAULT_UNIFIED_DB_PATH,
) -> Dict[str, Any]:
    """Analyze a new EEG CSV with NeuroSyncPersonalModel, compute BBSI, and save to unified DB."""
    _ensure_neurotech_on_path()
    from neurosync_core import analyze_new_recording, calculate_session_anomaly_summary

    waveform = extract_waveform_preview(file_source)
    if hasattr(file_source, "seek"):
        file_source.seek(0)

    result_df = analyze_new_recording(file_source, personal_model)
    anomaly_summary = calculate_session_anomaly_summary(result_df)

    dominant_state = str(result_df["predicted_state"].mode().iloc[0])
    latest = result_df.iloc[-1]

    start_t = float(result_df["start_time"].min())
    end_t = float(result_df["end_time"].max())
    duration_sec = round(max(0.0, end_t - start_t), 2)

    avg_conf = float(result_df["state_confidence"].mean())
    brain_score = float(result_df["brain_state_score"].mean())
    cog_load = float(result_df["cognitive_load_score"].mean())
    relax = float(result_df["relaxation_score"].mean())
    activ = float(result_df["activation_score"].mean())
    fatigue = float(result_df["fatigue_indicator"].mean())
    stability = float(result_df["eeg_stability_score"].mean())

    delta_r = float(result_df["delta_relative"].mean())
    theta_r = float(result_df["theta_relative"].mean())
    alpha_r = float(result_df["alpha_relative"].mean())
    beta_r = float(result_df["beta_relative"].mean())
    gamma_r = float(result_df["gamma_relative"].mean())

    signal_quality = "Good" if stability >= 65.0 else ("Moderate" if stability >= 40.0 else "Noisy")

    prob_angry = float(result_df["prob_angry"].mean()) if "prob_angry" in result_df.columns else 0.0
    prob_happy = float(result_df["prob_happy"].mean()) if "prob_happy" in result_df.columns else 0.0
    prob_normal = float(result_df["prob_normal"].mean()) if "prob_normal" in result_df.columns else 0.0
    prob_sad = float(result_df["prob_sad"].mean()) if "prob_sad" in result_df.columns else 0.0

    # Keep compact window rows for Advanced view & Gemini report reconstruction
    compact_cols = [c for c in result_df.columns if c in (
        "window_id", "start_time", "end_time", "predicted_state", "predicted_polarity",
        "state_confidence", "brain_state_score", "cognitive_load_score", "relaxation_score",
        "activation_score", "fatigue_indicator", "eeg_stability_score",
        "cognitive_load_level", "relaxation_level", "activation_level", "fatigue_level", "stability_level",
        "delta_power", "delta_relative", "theta_power", "theta_relative",
        "alpha_power", "alpha_relative", "beta_power", "beta_relative", "gamma_power", "gamma_relative",
        "theta_beta_ratio", "alpha_beta_ratio", "spectral_entropy", "spectral_centroid", "spectral_bandwidth",
        "slow_wave_index", "fast_wave_index", "alpha_dominance", "activation_ratio", "relaxation_ratio",
        "hjorth_activity", "hjorth_mobility", "hjorth_complexity", "signal_std", "signal_rms", "signal_ptp",
        "prob_angry", "prob_happy", "prob_normal", "prob_sad",
        "anomaly_raw_score", "anomaly_score", "anomaly_prediction", "persistent_anomaly", "deviation_status",
    )]
    window_records = result_df[compact_cols].replace({np.nan: None}).to_dict(orient="records")

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_unified_conn(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO eeg_sessions (
                patient_id, recorded_at, duration_seconds, total_windows,
                dominant_state, state_confidence, predicted_polarity, brain_state_score,
                cognitive_load_score, relaxation_score, activation_score, fatigue_indicator, eeg_stability_score,
                delta_relative, theta_relative, alpha_relative, beta_relative, gamma_relative,
                signal_quality, anomaly_score_mean, anomaly_score_peak, candidate_windows,
                persistent_windows, persistent_percent, persistent_episodes, longest_episode_seconds,
                session_anomaly_status, prob_angry, prob_happy, prob_normal, prob_sad,
                waveform_json, window_results_json, source_filename
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                patient_id, now_iso, duration_sec, int(len(result_df)),
                dominant_state, avg_conf, str(latest["predicted_polarity"]), brain_score,
                cog_load, relax, activ, fatigue, stability,
                delta_r, theta_r, alpha_r, beta_r, gamma_r,
                signal_quality,
                float(anomaly_summary["mean_anomaly_score"]),
                float(anomaly_summary["peak_anomaly_score"]),
                int(anomaly_summary["candidate_anomalous_windows"]),
                int(anomaly_summary["persistent_anomalous_windows"]),
                float(anomaly_summary["persistent_deviation_percent"]),
                int(anomaly_summary["persistent_episodes"]),
                float(anomaly_summary["longest_episode_seconds"]),
                str(anomaly_summary["session_anomaly_status"]),
                prob_angry, prob_happy, prob_normal, prob_sad,
                json.dumps(waveform), json.dumps(window_records), source_filename,
            ),
        )
        eeg_session_id = cur.lastrowid

        # Pair with latest rehab session to update BBSI
        latest_rehab = conn.execute(
            "SELECT * FROM rehab_sessions WHERE patient_id = ? ORDER BY recorded_at DESC, rehab_session_id DESC LIMIT 1",
            (patient_id,),
        ).fetchone()
        mq = float(latest_rehab["movement_quality"]) if latest_rehab else 80.0
        fa = float(latest_rehab["form_accuracy"]) if latest_rehab else 80.0
        rs = float(latest_rehab["rom_score"]) if latest_rehab else 80.0
        comp = float(latest_rehab["compensation_count"] * 4.0) if latest_rehab else 0.0
        rehab_id = latest_rehab["rehab_session_id"] if latest_rehab else None

        bbsi = compute_bbsi(
            brain_state_score=brain_score,
            eeg_stability_score=stability,
            cognitive_load_score=cog_load,
            relaxation_score=relax,
            fatigue_indicator=fatigue,
            persistent_deviation_percent=float(anomaly_summary["persistent_deviation_percent"]),
            movement_quality=mq,
            rom_score=rs,
            form_accuracy=fa,
            compensation_penalty=comp,
        )

        conn.execute(
            """INSERT INTO bbsi_records (
                patient_id, recorded_at, bbsi_score, brain_contribution, body_contribution,
                sync_label, status_tier, eeg_session_id, rehab_session_id, interpretation
            ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                patient_id, now_iso, bbsi.bbsi_score, bbsi.brain_contribution,
                bbsi.body_contribution, bbsi.sync_label, bbsi.status_tier,
                eeg_session_id, rehab_id, bbsi.patient_summary,
            ),
        )
        conn.execute(
            "UPDATE unified_patients SET status_tier = ? WHERE patient_id = ?",
            (bbsi.status_tier, patient_id),
        )

    return {
        "eeg_session_id": eeg_session_id,
        "result_df": result_df,
        "anomaly_summary": anomaly_summary,
        "bbsi": bbsi,
        "waveform": waveform,
    }


def generate_ai_reports(
    *,
    patient_id: int,
    eeg_session: Dict[str, Any],
    rehab_session: Optional[Dict[str, Any]],
    bbsi: Optional[Dict[str, Any]],
    gemini_api_key: str = "",
    db_path: str = DEFAULT_UNIFIED_DB_PATH,
) -> Tuple[str, str, str]:
    """
    Generate Patient + Doctor AI reports.
    Uses real `neurotechnology/gemini_report.py` when an API key & window dataframe exist,
    or builds a transparent, non-diagnostic structured summary locally.
    Returns (patient_report, doctor_report, mode_used).
    """
    window_rows = safe_json_loads(eeg_session.get("window_results_json"), [])
    mode_used = "local_structured"
    patient_report = ""
    doctor_report = ""

    if gemini_api_key and window_rows:
        try:
            _ensure_neurotech_on_path()
            from gemini_report import generate_neurosync_gemini_report

            df = pd.DataFrame(window_rows)
            report_dict, _ = generate_neurosync_gemini_report(df, gemini_api_key)
            patient_report = str(report_dict.get("patient_response", ""))
            doctor_report = str(report_dict.get("doctor_response", ""))
            mode_used = "gemini-2.5-flash"
        except Exception as exc:
            mode_used = f"local_fallback ({exc})"

    if not patient_report or not doctor_report:
        state = str(eeg_session.get("dominant_state", "normal")).upper()
        conf = float(eeg_session.get("state_confidence", 0.85)) * 100.0
        stab = float(eeg_session.get("eeg_stability_score", 85.0))
        cog = float(eeg_session.get("cognitive_load_score", 50.0))
        fat = float(eeg_session.get("fatigue_indicator", 35.0))
        rel = float(eeg_session.get("relaxation_score", 70.0))
        dev_status = str(eeg_session.get("session_anomaly_status", "STABLE"))
        pers_pct = float(eeg_session.get("persistent_percent", 0.0))
        bbsi_val = float(bbsi["bbsi_score"]) if bbsi else 80.0
        ex_name = rehab_session["exercise_name"] if rehab_session else "Shoulder Flexion"
        mq = float(rehab_session["movement_quality"]) if rehab_session else 85.0
        rom = float(rehab_session["rom_deg"]) if rehab_session else 82.0

        patient_report = (
            f"### Overall Result\n"
            f"Your brain activity stayed mostly in a **{state}** state ({conf:.0f}% confidence) "
            f"with **{dev_status.lower()}** baseline tracking. During your **{ex_name}** rehabilitation "
            f"session, movement quality reached **{mq:.0f}%** and your Brain–Body Sync (BBSI) is **{bbsi_val:.0f}/100**.\n\n"
            f"### What You're Doing Well\n"
            f"- EEG stability remained strong at **{stab:.0f}/100**.\n"
            f"- Physical movement quality averaged **{mq:.0f}%** with **{rom:.0f}°** range of motion.\n"
            f"- Persistent EEG deviation remained at **{pers_pct:.1f}%**.\n\n"
            f"### Things to Pay Attention To\n"
            f"- Cognitive load averaged **{cog:.0f}/100** and fatigue indicator was **{fat:.0f}/100**.\n"
            f"- Take short rest breaks between exercise sets if mental strain rises.\n\n"
            f"### Important Note\n"
            f"*NeuroSync labels and BBSI scores are monitoring indicators, not a medical diagnosis.*"
        )

        doctor_report = (
            f"### 1. Clinical Session Synthesis\n"
            f"- **EEG Dominant State:** `{state}` (mean confidence `{conf:.1f}%`, polarity `{eeg_session.get('predicted_polarity', 'NEUTRAL')}`)\n"
            f"- **Baseline Deviation:** `{dev_status}` (persistent `{pers_pct:.1f}%`, episodes `{eeg_session.get('persistent_episodes', 0)}`, peak `{eeg_session.get('anomaly_score_peak', 0):.3f}`)\n"
            f"- **Functional Indicators:** Cognitive Load `{cog:.1f}`, Relaxation `{rel:.1f}`, Fatigue `{fat:.1f}`, EEG Stability `{stab:.1f}`\n"
            f"- **Rehabilitation Performance:** `{ex_name}` — Movement Quality `{mq:.1f}%`, ROM `{rom:.1f}°`, Posture `{rehab_session.get('posture_status', 'Good') if rehab_session else 'Good'}`\n"
            f"- **Brain–Body Synchronization (BBSI):** `{bbsi_val:.1f}/100`\n\n"
            f"### 2. Clinical Context & Limitations\n"
            f"Personalized EEG deviation reflects difference from the user's calibrated NORMAL baseline only. "
            f"All EEG indicators and BBSI scores should be interpreted alongside clinical examination and rehabilitation context."
        )

    with get_unified_conn(db_path) as conn:
        conn.execute(
            "UPDATE eeg_sessions SET patient_ai_report = ?, doctor_ai_report = ? WHERE eeg_session_id = ?",
            (patient_report, doctor_report, eeg_session["eeg_session_id"]),
        )

    return patient_report, doctor_report, mode_used


# ------------------------------------------------------------------
# Computer Vision / StrokeRehabAI_LOCAL Integration
# ------------------------------------------------------------------

def launch_live_rehab_session(cv_patient_id: Optional[int] = None, skip_calibration: bool = False) -> Tuple[bool, str]:
    """Launch StrokeRehabAI_LOCAL real-time webcam pipeline as a background subprocess."""
    caps = get_system_capabilities()
    if not caps["cv_available"]:
        return False, (
            "Live camera engine requires Python 3.10 + OpenCV + MediaPipe 0.10.14. "
            f"Current environment check: {caps['cv_error']}"
        )

    cmd = [sys.executable, str(CV_DIR / "main.py"), "infer"]
    if cv_patient_id is not None:
        cmd.extend(["--patient-id", str(cv_patient_id)])
    if skip_calibration:
        cmd.append("--skip-calibration")

    try:
        subprocess.Popen(cmd, cwd=str(CV_DIR))
        return True, "Live webcam session launched! A camera window will open shortly (press 'q' in that window to finish)."
    except Exception as exc:
        return False, f"Failed to launch webcam session: {exc}"


def analyze_uploaded_rehab_video(
    *,
    video_bytes: bytes,
    filename: str,
    patient_id: int,
    exercise_key: Optional[str] = None,
    db_path: str = DEFAULT_UNIFIED_DB_PATH,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Run StrokeRehabAI_LOCAL OfflineVideoAnalyzer when CV dependencies exist, else report clearly."""
    caps = get_system_capabilities()
    if not caps["cv_available"]:
        return False, (
            "Offline video pose analysis requires Python 3.10 with `mediapipe==0.10.14` and `opencv-python`. "
            f"Detected issue: {caps['cv_error']}"
        ), None

    import tempfile
    _ensure_cv_on_path()
    sys.modules.setdefault("tensorflow", None)  # avoids protobuf conflict in StrokeRehabAI_LOCAL

    from configs.config_loader import load_config
    from inference.offline_analyzer import OfflineVideoAnalyzer

    cfg = load_config()
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        analyzer = OfflineVideoAnalyzer(cfg)
        analysis = analyzer.analyze_video(
            video_path=tmp_path,
            expected_exercise=exercise_key,
        )
        # Extract summary fields safely from OfflineVideoAnalyzer output
        reps = int(getattr(analysis, "total_reps", 0) or analysis.get("total_reps", 0) if isinstance(analysis, dict) else getattr(analysis, "total_reps", 0))
        mq = float(analysis.get("mean_quality", 80.0) if isinstance(analysis, dict) else getattr(analysis, "mean_quality", 80.0))
        if mq <= 1.0:
            mq *= 100.0
        rom = float(analysis.get("max_rom_deg", 85.0) if isinstance(analysis, dict) else getattr(analysis, "max_rom_deg", 85.0))
        ex_name = str(analysis.get("exercise_name", exercise_key or "Shoulder Flexion") if isinstance(analysis, dict) else getattr(analysis, "exercise_name", exercise_key or "Shoulder Flexion")).replace("_", " ").title()
        dur = float(analysis.get("duration_seconds", 30.0) if isinstance(analysis, dict) else getattr(analysis, "duration_seconds", 30.0))

        record_rehab_session(
            patient_id=patient_id,
            exercise_name=ex_name,
            reps_completed=max(1, reps),
            reps_target=15,
            movement_quality=mq,
            form_accuracy=mq,
            rom_deg=rom,
            rom_score=min(100.0, max(35.0, rom * 0.95)),
            posture_status="Good" if mq >= 75.0 else "Needs Form Check",
            smoothness_score=mq,
            compensation_count=0 if mq >= 75.0 else 2,
            duration_seconds=dur,
            feedback_summary=f"Analyzed uploaded video '{filename}': {ex_name}, quality {mq:.0f}%, ROM {rom:.0f}°.",
            source_mode="offline_video",
            db_path=db_path,
        )
        return True, f"Video '{filename}' analyzed successfully!", {"exercise_name": ex_name, "reps": reps, "quality": mq, "rom": rom}
    except Exception as exc:
        return False, f"Offline video analysis failed: {exc}", None
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def record_rehab_session(
    *,
    patient_id: int,
    exercise_name: str,
    reps_completed: int,
    reps_target: int,
    movement_quality: float,
    form_accuracy: float,
    rom_deg: float,
    rom_score: float,
    posture_status: str,
    smoothness_score: float,
    compensation_count: int,
    duration_seconds: float,
    feedback_summary: str,
    source_mode: str = "webcam",
    cv_session_id: Optional[int] = None,
    db_path: str = DEFAULT_UNIFIED_DB_PATH,
) -> Dict[str, Any]:
    """Save a rehabilitation session and recalculate BBSI against the patient's latest EEG."""
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_unified_conn(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO rehab_sessions (
                patient_id, recorded_at, exercise_name, reps_completed, reps_target,
                movement_quality, form_accuracy, rom_deg, rom_score, posture_status,
                smoothness_score, compensation_count, duration_seconds, feedback_summary,
                source_mode, cv_session_id
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                patient_id, now_iso, exercise_name, reps_completed, reps_target,
                movement_quality, form_accuracy, rom_deg, rom_score, posture_status,
                smoothness_score, compensation_count, duration_seconds, feedback_summary,
                source_mode, cv_session_id,
            ),
        )
        rehab_id = cur.lastrowid

        latest_eeg = conn.execute(
            "SELECT * FROM eeg_sessions WHERE patient_id = ? ORDER BY recorded_at DESC, eeg_session_id DESC LIMIT 1",
            (patient_id,),
        ).fetchone()

        bbsi = compute_bbsi(
            brain_state_score=float(latest_eeg["brain_state_score"]) if latest_eeg else 75.0,
            eeg_stability_score=float(latest_eeg["eeg_stability_score"]) if latest_eeg else 80.0,
            cognitive_load_score=float(latest_eeg["cognitive_load_score"]) if latest_eeg else 50.0,
            relaxation_score=float(latest_eeg["relaxation_score"]) if latest_eeg else 70.0,
            fatigue_indicator=float(latest_eeg["fatigue_indicator"]) if latest_eeg else 35.0,
            persistent_deviation_percent=float(latest_eeg["persistent_percent"]) if latest_eeg else 0.0,
            movement_quality=movement_quality,
            rom_score=rom_score,
            form_accuracy=form_accuracy,
            compensation_penalty=compensation_count * 4.0,
        )

        conn.execute(
            """INSERT INTO bbsi_records (
                patient_id, recorded_at, bbsi_score, brain_contribution, body_contribution,
                sync_label, status_tier, eeg_session_id, rehab_session_id, interpretation
            ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                patient_id, now_iso, bbsi.bbsi_score, bbsi.brain_contribution,
                bbsi.body_contribution, bbsi.sync_label, bbsi.status_tier,
                latest_eeg["eeg_session_id"] if latest_eeg else None,
                rehab_id, bbsi.patient_summary,
            ),
        )
        conn.execute(
            "UPDATE unified_patients SET status_tier = ? WHERE patient_id = ?",
            (bbsi.status_tier, patient_id),
        )

    return {"rehab_session_id": rehab_id, "bbsi": bbsi}


def sync_cv_database_sessions(db_path: str = DEFAULT_UNIFIED_DB_PATH) -> int:
    """Pull any new sessions logged by StrokeRehabAI_LOCAL's live webcam pipeline into unified DB."""
    if not CV_DB_PATH.exists():
        return 0
    import sqlite3

    imported = 0
    try:
        cv_conn = sqlite3.connect(str(CV_DB_PATH))
        cv_conn.row_factory = sqlite3.Row
        cv_sessions = cv_conn.execute(
            "SELECT * FROM sessions ORDER BY session_id DESC LIMIT 20"
        ).fetchall()
    except Exception:
        return 0

    try:
        with get_unified_conn(db_path) as uconn:
            existing_ids = {
                r["cv_session_id"]
                for r in uconn.execute("SELECT cv_session_id FROM rehab_sessions WHERE cv_session_id IS NOT NULL").fetchall()
            }
            default_patient = uconn.execute("SELECT patient_id FROM unified_patients ORDER BY patient_id LIMIT 1").fetchone()
            fallback_pid = int(default_patient["patient_id"]) if default_patient else 1

            for row in cv_sessions:
                sid = int(row["session_id"])
                if sid in existing_ids:
                    continue
                mq = float(row["mean_quality"] or 0.80)
                if mq <= 1.0:
                    mq *= 100.0
                reps = int(row["total_reps"] or 0)
                dur = float(row["duration_seconds"] or 60.0)
                ex = str(row["exercise_name"] or "Shoulder Flexion").replace("_", " ").title()

                # Check mapped patient
                mapped_pid = fallback_pid
                if row["patient_id"]:
                    p_match = uconn.execute(
                        "SELECT patient_id FROM unified_patients WHERE cv_patient_id = ?",
                        (int(row["patient_id"]),),
                    ).fetchone()
                    if p_match:
                        mapped_pid = int(p_match["patient_id"])

                record_rehab_session(
                    patient_id=mapped_pid,
                    exercise_name=ex,
                    reps_completed=reps,
                    reps_target=15,
                    movement_quality=round(mq, 1),
                    form_accuracy=round(mq, 1),
                    rom_deg=round(min(170.0, 60.0 + mq * 0.4), 1),
                    rom_score=round(mq, 1),
                    posture_status="Good" if mq >= 75 else "Attention",
                    smoothness_score=round(mq, 1),
                    compensation_count=0 if mq >= 75 else 2,
                    duration_seconds=dur,
                    feedback_summary=f"Synced from live StrokeRehabAI camera session #{sid}.",
                    source_mode="live_webcam",
                    cv_session_id=sid,
                    db_path=db_path,
                )
                imported += 1
    finally:
        cv_conn.close()

    return imported


# ------------------------------------------------------------------
# Alerts Engine (Persistence + Severity Rules per PDF Section 6)
# ------------------------------------------------------------------

def compute_patient_alerts(patient_id: int, db_path: str = DEFAULT_UNIFIED_DB_PATH) -> List[Dict[str, Any]]:
    """
    Generate structured, non-noisy alerts combining EEG persistence + Rehab form/ROM.
    Never treats a single isolated anomaly window as a major event.
    """
    alerts: List[Dict[str, Any]] = []
    with get_unified_conn(db_path) as conn:
        eegs = rows_to_dicts(conn.execute(
            "SELECT * FROM eeg_sessions WHERE patient_id = ? ORDER BY recorded_at DESC LIMIT 5", (patient_id,)
        ).fetchall())
        rehabs = rows_to_dicts(conn.execute(
            "SELECT * FROM rehab_sessions WHERE patient_id = ? ORDER BY recorded_at DESC LIMIT 5", (patient_id,)
        ).fetchall())

    if eegs:
        latest_eeg = eegs[0]
        pers_pct = float(latest_eeg["persistent_percent"])
        cog = float(latest_eeg["cognitive_load_score"])
        fat = float(latest_eeg["fatigue_indicator"])
        stab = float(latest_eeg["eeg_stability_score"])

        if pers_pct >= 15.0:
            alerts.append({
                "severity": "Important",
                "level_key": "critical",
                "category": "Persistent EEG Deviation",
                "title": "Persistent EEG deviation detected",
                "message": f"{pers_pct:.1f}% of windows showed consecutive deviation across {latest_eeg['persistent_episodes']} episode(s).",
                "time_label": latest_eeg["recorded_at"],
            })
        elif pers_pct >= 5.0:
            alerts.append({
                "severity": "Attention",
                "level_key": "warning",
                "category": "Mild EEG Deviation",
                "title": "Mild persistent EEG shift",
                "message": f"{pers_pct:.1f}% consecutive deviation from personal NORMAL baseline.",
                "time_label": latest_eeg["recorded_at"],
            })

        if cog >= 68.0:
            alerts.append({
                "severity": "Attention",
                "level_key": "warning",
                "category": "High Cognitive Load",
                "title": "Elevated cognitive load",
                "message": f"Cognitive load reached {cog:.0f}/100. Consider a short rest break.",
                "time_label": latest_eeg["recorded_at"],
            })

        if fat >= 65.0:
            alerts.append({
                "severity": "Attention",
                "level_key": "warning",
                "category": "Fatigue",
                "title": "Fatigue indicator elevated",
                "message": f"Fatigue-related EEG proxy rose to {fat:.0f}/100.",
                "time_label": latest_eeg["recorded_at"],
            })

        if stab < 55.0:
            alerts.append({
                "severity": "Important",
                "level_key": "critical",
                "category": "Low Signal / EEG Stability",
                "title": "Low EEG stability",
                "message": f"EEG stability dropped to {stab:.0f}/100. Check electrode contact or rest.",
                "time_label": latest_eeg["recorded_at"],
            })

    if rehabs:
        latest_rehab = rehabs[0]
        mq = float(latest_rehab["movement_quality"])
        rom = float(latest_rehab["rom_deg"])
        comp = int(latest_rehab["compensation_count"])

        if mq < 65.0 or comp >= 4:
            alerts.append({
                "severity": "Important",
                "level_key": "critical",
                "category": "Poor Movement Form",
                "title": f"Movement form & compensation alert ({latest_rehab['exercise_name']})",
                "message": f"Movement quality {mq:.0f}% with {comp} compensation event(s).",
                "time_label": latest_rehab["recorded_at"],
            })
        elif len(rehabs) >= 2 and mq > float(rehabs[1]["movement_quality"]) + 3.0:
            alerts.append({
                "severity": "Normal",
                "level_key": "info",
                "category": "Rehab Progress",
                "title": "Exercise form improved",
                "message": f"Your {latest_rehab['exercise_name']} quality improved to {mq:.0f}% vs last session.",
                "time_label": latest_rehab["recorded_at"],
            })

        if rom < 60.0:
            alerts.append({
                "severity": "Attention",
                "level_key": "warning",
                "category": "Reduced ROM",
                "title": "Reduced range of motion",
                "message": f"Measured ROM was {rom:.0f}° during {latest_rehab['exercise_name']}.",
                "time_label": latest_rehab["recorded_at"],
            })

    if not alerts:
        alerts.append({
            "severity": "Normal",
            "level_key": "normal",
            "category": "Baseline Stable",
            "title": "EEG & movement stable",
            "message": "No persistent EEG deviations or movement irregularities detected.",
            "time_label": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })

    # Sort Important -> Attention -> Normal
    order = {"Important": 0, "Attention": 1, "Normal": 2}
    alerts.sort(key=lambda a: order.get(a["severity"], 3))
    return alerts


# ------------------------------------------------------------------
# Demo Seeder (Matches Mockup Patients + Real Bundled EEG Data)
# ------------------------------------------------------------------

def ensure_auth_seed_data(db_path: str = DEFAULT_UNIFIED_DB_PATH) -> None:
    """Ensure demo patients have emails/passwords and default doctor + clinic invite code exist."""
    init_unified_db(db_path)
    with get_unified_conn(db_path) as conn:
        patients = conn.execute(
            "SELECT patient_id, patient_code, full_name, email, password_hash FROM unified_patients"
        ).fetchall()
        for p in patients:
            updates = {}
            if not (p["email"] or "").strip():
                slug = ".".join(part.lower() for part in str(p["full_name"]).split() if part.isalpha())
                if not slug:
                    slug = str(p["patient_code"]).lower()
                updates["email"] = normalize_email(f"{slug}@neurosync.local")
            if not (p["password_hash"] or "").strip():
                updates["password_hash"] = hash_password("patient123")
            if updates:
                set_clause = ", ".join(f"{k} = ?" for k in updates)
                conn.execute(
                    f"UPDATE unified_patients SET {set_clause} WHERE patient_id = ?",
                    list(updates.values()) + [p["patient_id"]],
                )

        doc_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM doctors").fetchone()["cnt"]
        if doc_cnt == 0:
            conn.execute(
                """INSERT INTO doctors (
                    doctor_code, full_name, email, specialty, license_number, password_hash, is_active
                ) VALUES (?,?,?,?,?,?,1)""",
                (
                    "DR1001",
                    "Dr. Priya Sharma",
                    "priya.sharma@neurosync.local",
                    "Neuro-Rehabilitation",
                    "NMC-NR-2021-4418",
                    hash_password("doctor123"),
                ),
            )

        inv_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM doctor_invite_codes").fetchone()["cnt"]
        if inv_cnt == 0:
            bootstrap_code = get_bootstrap_doctor_invite_code()
            conn.execute(
                """INSERT INTO doctor_invite_codes (
                    code_hash, code_hint, issued_by, intended_email, max_uses, uses_count, is_active, expires_at
                ) VALUES (?,?,?,?,?,0,1,?)""",
                (
                    hash_secret_code(bootstrap_code),
                    f"{bootstrap_code[:4]}...{bootstrap_code[-4:]}",
                    "Clinic Admin (Bootstrap)",
                    "",
                    25,
                    (datetime.now() + timedelta(days=365)).strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )


def seed_demo_data_if_empty(db_path: str = DEFAULT_UNIFIED_DB_PATH, force: bool = False) -> None:
    """Populate realistic integrated EEG + Rehab + BBSI history if DB is empty."""
    init_unified_db(db_path)
    with get_unified_conn(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) AS cnt FROM unified_patients").fetchone()["cnt"]
        if count > 0 and not force:
            ensure_auth_seed_data(db_path)
            return
        if force:
            for tbl in (
                "password_reset_tokens",
                "patient_calibrations",
                "appointments",
                "doctor_notes_messages",
                "daily_plan_items",
                "bbsi_records",
                "rehab_sessions",
                "eeg_sessions",
                "unified_patients",
            ):
                conn.execute(f"DELETE FROM {tbl}")

    # Load real sample EEG waveform if bundled CSV exists
    normal_csv = NEUROTECH_DATA_DIR / "normal.csv"
    base_waveform = extract_waveform_preview(normal_csv) if normal_csv.exists() else _generate_synthetic_waveform()

    patients_spec = [
        {
            "code": "NS1024", "name": "Rohan Mehta", "age": 28, "gender": "Male",
            "cond": "Post-Stroke Upper Limb Rehab", "side": "Left", "week": 6,
            "tier": "Stable", "est_wks": 4.2, "est_delta": -18.0, "comp": 90.0,
            "s_done": 9, "s_tgt": 10, "next_at": "3 Oct 2026, 10:00 AM",
            "base_mq": 84.0, "base_rom": 82.0, "base_stab": 88.0, "base_cog": 52.0,
            "base_fat": 36.0, "base_pers": 0.0, "state": "normal", "conf": 0.86,
        },
        {
            "code": "NS1001", "name": "Deepak Verma", "age": 42, "gender": "Male",
            "cond": "Stroke Rehabilitation", "side": "Right", "week": 5,
            "tier": "Stable", "est_wks": 4.8, "est_delta": -14.0, "comp": 88.0,
            "s_done": 8, "s_tgt": 10, "next_at": "Tomorrow, 10:30 AM",
            "base_mq": 87.0, "base_rom": 85.0, "base_stab": 89.0, "base_cog": 62.0,
            "base_fat": 38.0, "base_pers": 0.0, "state": "normal", "conf": 0.86,
        },
        {
            "code": "NS1031", "name": "Priya Nair", "age": 45, "gender": "Female",
            "cond": "Stroke Rehabilitation", "side": "Left", "week": 4,
            "tier": "Attention", "est_wks": 6.0, "est_delta": -7.0, "comp": 78.0,
            "s_done": 7, "s_tgt": 10, "next_at": "Tomorrow, 02:00 PM",
            "base_mq": 72.0, "base_rom": 74.0, "base_stab": 74.0, "base_cog": 69.0,
            "base_fat": 58.0, "base_pers": 8.5, "state": "sad", "conf": 0.74,
        },
        {
            "code": "NS1042", "name": "Arjun Kumar", "age": 35, "gender": "Male",
            "cond": "Neural Disorder Rehab", "side": "Right", "week": 7,
            "tier": "Stable", "est_wks": 3.5, "est_delta": -20.0, "comp": 92.0,
            "s_done": 9, "s_tgt": 10, "next_at": "Friday, 11:00 AM",
            "base_mq": 82.0, "base_rom": 88.0, "base_stab": 85.0, "base_cog": 49.0,
            "base_fat": 34.0, "base_pers": 0.0, "state": "happy", "conf": 0.88,
        },
        {
            "code": "NS1057", "name": "Sneha Joshi", "age": 52, "gender": "Female",
            "cond": "Hemiparesis Motor Rehab", "side": "Left", "week": 2,
            "tier": "Critical", "est_wks": 9.5, "est_delta": 5.0, "comp": 55.0,
            "s_done": 4, "s_tgt": 10, "next_at": "Today, 04:00 PM",
            "base_mq": 56.0, "base_rom": 54.0, "base_stab": 51.0, "base_cog": 76.0,
            "base_fat": 72.0, "base_pers": 22.0, "state": "angry", "conf": 0.79,
        },
        {
            "code": "NS1061", "name": "Karthik Rao", "age": 40, "gender": "Male",
            "cond": "Upper Limb Motor Recovery", "side": "Left", "week": 5,
            "tier": "Stable", "est_wks": 4.4, "est_delta": -15.0, "comp": 86.0,
            "s_done": 8, "s_tgt": 10, "next_at": "Monday, 09:30 AM",
            "base_mq": 81.0, "base_rom": 84.0, "base_stab": 84.0, "base_cog": 51.0,
            "base_fat": 39.0, "base_pers": 0.0, "state": "normal", "conf": 0.84,
        },
        {
            "code": "NS1073", "name": "Ananya Das", "age": 30, "gender": "Female",
            "cond": "Cognitive + Motor Rehab", "side": "Right", "week": 3,
            "tier": "Attention", "est_wks": 5.8, "est_delta": -8.0, "comp": 75.0,
            "s_done": 6, "s_tgt": 10, "next_at": "Saturday, 11:30 AM",
            "base_mq": 70.0, "base_rom": 72.0, "base_stab": 71.0, "base_cog": 71.0,
            "base_fat": 61.0, "base_pers": 9.0, "state": "normal", "conf": 0.72,
        },
        {
            "code": "NS1085", "name": "Vikram Singh", "age": 60, "gender": "Male",
            "cond": "Stroke Rehabilitation", "side": "Left", "week": 6,
            "tier": "Stable", "est_wks": 5.1, "est_delta": -12.0, "comp": 85.0,
            "s_done": 8, "s_tgt": 10, "next_at": "Tuesday, 10:00 AM",
            "base_mq": 78.0, "base_rom": 80.0, "base_stab": 82.0, "base_cog": 55.0,
            "base_fat": 42.0, "base_pers": 2.0, "state": "normal", "conf": 0.83,
        },
        {
            "code": "NS1093", "name": "Meera Iyer", "age": 27, "gender": "Female",
            "cond": "Post-Stroke Reach Recovery", "side": "Right", "week": 8,
            "tier": "Stable", "est_wks": 2.9, "est_delta": -24.0, "comp": 95.0,
            "s_done": 10, "s_tgt": 10, "next_at": "Next Week",
            "base_mq": 88.0, "base_rom": 91.0, "base_stab": 90.0, "base_cog": 44.0,
            "base_fat": 29.0, "base_pers": 0.0, "state": "happy", "conf": 0.91,
        },
    ]

    exercises_cycle = ["Shoulder Flexion", "Shoulder Abduction", "Elbow Flexion", "Hand-to-Mouth Reach"]
    now = datetime.now()

    with get_unified_conn(db_path) as conn:
        for idx, p in enumerate(patients_spec):
            cur = conn.execute(
                """INSERT INTO unified_patients (
                    patient_code, full_name, age, gender, condition_title, affected_side,
                    recovery_week, assigned_doctor, status_tier, estimated_recovery_weeks,
                    recovery_estimate_delta_pct, compliance_percent, sessions_completed,
                    sessions_target, next_session_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    p["code"], p["name"], p["age"], p["gender"], p["cond"], p["side"],
                    p["week"], "Dr. Priya Sharma", p["tier"], p["est_wks"],
                    p["est_delta"], p["comp"], p["s_done"], p["s_tgt"], p["next_at"],
                ),
            )
            pid = cur.lastrowid

            # Seed 7 days of historical sessions so trends look rich immediately
            for day_offset in range(6, -1, -1):
                dt = (now - timedelta(days=day_offset)).replace(hour=10, minute=15, second=0)
                dt_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                progress_shift = (6 - day_offset) * 1.4 if p["tier"] != "Critical" else -(6 - day_offset) * 0.8

                mq = round(max(40.0, min(96.0, p["base_mq"] - 6.0 + progress_shift)), 1)
                rom = round(max(42.0, min(160.0, p["base_rom"] - 5.0 + progress_shift)), 1)
                stab = round(max(38.0, min(96.0, p["base_stab"] - 4.0 + progress_shift * 0.8)), 1)
                cog = round(max(25.0, min(88.0, p["base_cog"] + (2.0 if day_offset == 2 else 0.0))), 1)
                fat = round(max(20.0, min(85.0, p["base_fat"] + (4.0 if day_offset == 2 else 0.0))), 1)
                rel = round(max(25.0, min(92.0, 100.0 - cog * 0.45)), 1)
                b_score = round(max(35.0, min(95.0, 78.0 + progress_shift * 0.6 if p["state"] in ("normal", "happy") else 54.0)), 1)
                pers = round(max(0.0, p["base_pers"] + (4.0 if day_offset == 2 and p["tier"] != "Stable" else 0.0)), 1)

                wf = base_waveform if idx == 0 else _generate_synthetic_waveform(seed=idx * 10 + day_offset + 1)

                ecur = conn.execute(
                    """INSERT INTO eeg_sessions (
                        patient_id, recorded_at, duration_seconds, total_windows,
                        dominant_state, state_confidence, predicted_polarity, brain_state_score,
                        cognitive_load_score, relaxation_score, activation_score, fatigue_indicator, eeg_stability_score,
                        delta_relative, theta_relative, alpha_relative, beta_relative, gamma_relative,
                        signal_quality, anomaly_score_mean, anomaly_score_peak, candidate_windows,
                        persistent_windows, persistent_percent, persistent_episodes, longest_episode_seconds,
                        session_anomaly_status, prob_angry, prob_happy, prob_normal, prob_sad,
                        waveform_json, source_filename
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        pid, dt_str, 45.0, 21,
                        p["state"], p["conf"],
                        "POSITIVE" if p["state"] == "happy" else ("NEGATIVE" if p["state"] in ("sad", "angry") else "NEUTRAL"),
                        b_score, cog, rel, round(100.0 - rel * 0.35, 1), fat, stab,
                        0.12, 0.18, 0.32, 0.24, 0.14,
                        "Good" if stab >= 65 else "Moderate",
                        round(0.22 + pers * 0.01, 3), round(0.45 + pers * 0.015, 3),
                        1 if pers > 0 else 0, int(round(pers / 5.0)), pers,
                        1 if pers >= 5.0 else 0, 6.0 if pers >= 5.0 else 0.0,
                        "SIGNIFICANT DEVIATION" if pers >= 15 else ("MILD DEVIATION" if pers >= 5 else "STABLE"),
                        0.04, 0.06, p["conf"], 0.04,
                        json.dumps(wf), f"{p['code'].lower()}_day{7-day_offset}.csv",
                    ),
                )
                esid = ecur.lastrowid

                ex_name = exercises_cycle[(idx + day_offset) % len(exercises_cycle)]
                comp_cnt = 0 if mq >= 78 else (2 if mq >= 65 else 4)
                rcur = conn.execute(
                    """INSERT INTO rehab_sessions (
                        patient_id, recorded_at, exercise_name, reps_completed, reps_target,
                        movement_quality, form_accuracy, rom_deg, rom_score, posture_status,
                        smoothness_score, compensation_count, duration_seconds, feedback_summary, source_mode
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        pid, dt_str, ex_name, 12 if mq >= 75 else 8, 15,
                        mq, mq, rom, min(100.0, rom * 0.98),
                        "Good" if comp_cnt == 0 else "Needs Alignment",
                        round(mq - 2.0, 1), comp_cnt, 210.0,
                        "Smooth upward reach with controlled return." if comp_cnt == 0 else "Reduce shoulder hiking during peak reach.",
                        "demo_synced",
                    ),
                )
                rsid = rcur.lastrowid

                bbsi = compute_bbsi(
                    brain_state_score=b_score,
                    eeg_stability_score=stab,
                    cognitive_load_score=cog,
                    relaxation_score=rel,
                    fatigue_indicator=fat,
                    persistent_deviation_percent=pers,
                    movement_quality=mq,
                    rom_score=min(100.0, rom * 0.98),
                    form_accuracy=mq,
                    compensation_penalty=comp_cnt * 4.0,
                )

                conn.execute(
                    """INSERT INTO bbsi_records (
                        patient_id, recorded_at, bbsi_score, brain_contribution, body_contribution,
                        sync_label, status_tier, eeg_session_id, rehab_session_id, interpretation
                    ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        pid, dt_str, bbsi.bbsi_score, bbsi.brain_contribution,
                        bbsi.body_contribution, bbsi.sync_label, bbsi.status_tier,
                        esid, rsid, bbsi.patient_summary,
                    ),
                )

            # Seed Today's Plan items
            plan_rows = [
                ("EEG Monitoring Session", "neuro", "Completed · 10 min", 1, 1),
                ("Shoulder Flexion", "rehab", "12 / 15 reps", 0, 2),
                ("Elbow Flexion", "rehab", "0 / 15 reps", 0, 3),
                ("Breathing & Relaxation", "neuro", "Waiting", 0, 4),
            ]
            for title, cat, prog, done, order_i in plan_rows:
                conn.execute(
                    "INSERT INTO daily_plan_items (patient_id, title, category, progress_text, is_completed, sort_order) VALUES (?,?,?,?,?,?)",
                    (pid, title, cat, prog, done, order_i),
                )

            conn.execute(
                "INSERT INTO appointments (patient_id, scheduled_for, title, doctor_name, status) VALUES (?,?,?,?,?)",
                (pid, p["next_at"], "Neuro-Rehab Progress Review", "Dr. Priya Sharma", "Scheduled"),
            )

    ensure_auth_seed_data(db_path)
