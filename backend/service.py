"""
backend/service.py
==================
High-level backend facade for the unified NeuroSync Patient & Doctor UI.
Handles patient CRUD, dashboard aggregations, session timelines, profile
updates, messages/appointments, and unified PDF/JSON/CSV/TXT report exports.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from shared.neurosync_bridge import (
    analyze_eeg_for_patient,
    calibrate_patient_eeg_model,
    compute_patient_alerts,
    get_patient_calibration_info,
    load_patient_eeg_model,
    seed_demo_data_if_empty,
    sync_cv_database_sessions,
)
from shared.unified_db import (
    DEFAULT_UNIFIED_DB_PATH,
    get_unified_conn,
    rows_to_dicts,
)


class NeuroSyncBackend:
    """Unified backend service for Patient and Doctor dashboard views."""

    def __init__(self, db_path: str = DEFAULT_UNIFIED_DB_PATH):
        self.db_path = db_path
        seed_demo_data_if_empty(self.db_path)

    def sync_live_cv(self) -> int:
        return sync_cv_database_sessions(self.db_path)

    def list_patients(self, status_filter: str = "All", search: str = "") -> List[Dict[str, Any]]:
        with get_unified_conn(self.db_path) as conn:
            patients = rows_to_dicts(conn.execute("SELECT * FROM unified_patients ORDER BY patient_id").fetchall())
            enriched: List[Dict[str, Any]] = []
            for p in patients:
                pid = p["patient_id"]
                bbsi_row = conn.execute(
                    "SELECT * FROM bbsi_records WHERE patient_id = ? ORDER BY recorded_at DESC, bbsi_id DESC LIMIT 1",
                    (pid,),
                ).fetchone()
                eeg_row = conn.execute(
                    "SELECT dominant_state, state_confidence, eeg_stability_score, session_anomaly_status, recorded_at "
                    "FROM eeg_sessions WHERE patient_id = ? ORDER BY recorded_at DESC, eeg_session_id DESC LIMIT 1",
                    (pid,),
                ).fetchone()
                cal_row = conn.execute(
                    "SELECT calibrated_at, model_path FROM patient_calibrations WHERE patient_id = ?",
                    (pid,),
                ).fetchone()
                p["latest_bbsi"] = float(bbsi_row["bbsi_score"]) if bbsi_row else 78.0
                p["latest_sync_label"] = bbsi_row["sync_label"] if bbsi_row else "GOOD SYNCHRONIZATION"
                p["latest_state"] = eeg_row["dominant_state"] if eeg_row else "normal"
                p["latest_confidence"] = float(eeg_row["state_confidence"]) if eeg_row else 0.85
                p["latest_stability"] = float(eeg_row["eeg_stability_score"]) if eeg_row else 85.0
                p["latest_anomaly_status"] = eeg_row["session_anomaly_status"] if eeg_row else "STABLE"
                p["last_session_at"] = eeg_row["recorded_at"] if eeg_row else "Today"
                p["is_calibrated"] = bool(cal_row is not None)
                p["calibrated_at"] = cal_row["calibrated_at"] if cal_row else None

                if status_filter != "All" and p["status_tier"].lower() != status_filter.lower():
                    continue
                if search.strip():
                    q = search.strip().lower()
                    hay = f"{p['full_name']} {p['patient_code']} {p['condition_title']}".lower()
                    if q not in hay:
                        continue
                enriched.append(p)
        return enriched

    def get_patient_snapshot(self, patient_id: int, days: Optional[int] = None) -> Dict[str, Any]:
        with get_unified_conn(self.db_path) as conn:
            patient = conn.execute("SELECT * FROM unified_patients WHERE patient_id = ?", (patient_id,)).fetchone()
            if not patient:
                raise ValueError(f"Patient {patient_id} not found")
            patient_d = dict(patient)

            cutoff_sql = ""
            params: List[Any] = [patient_id]
            if days is not None:
                cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
                cutoff_sql = " AND recorded_at >= ?"
                params.append(cutoff)

            eeg_list = rows_to_dicts(conn.execute(
                f"SELECT * FROM eeg_sessions WHERE patient_id = ?{cutoff_sql} ORDER BY recorded_at DESC, eeg_session_id DESC",
                params,
            ).fetchall())
            rehab_list = rows_to_dicts(conn.execute(
                f"SELECT * FROM rehab_sessions WHERE patient_id = ?{cutoff_sql} ORDER BY recorded_at DESC, rehab_session_id DESC",
                params,
            ).fetchall())
            bbsi_list = rows_to_dicts(conn.execute(
                f"SELECT * FROM bbsi_records WHERE patient_id = ?{cutoff_sql} ORDER BY recorded_at DESC, bbsi_id DESC",
                params,
            ).fetchall())
            plan_items = rows_to_dicts(conn.execute(
                "SELECT * FROM daily_plan_items WHERE patient_id = ? ORDER BY sort_order, item_id",
                (patient_id,),
            ).fetchall())
            appointments = rows_to_dicts(conn.execute(
                "SELECT * FROM appointments WHERE patient_id = ? ORDER BY appt_id DESC",
                (patient_id,),
            ).fetchall())
            messages = rows_to_dicts(conn.execute(
                "SELECT * FROM doctor_notes_messages WHERE patient_id = ? ORDER BY msg_id DESC LIMIT 10",
                (patient_id,),
            ).fetchall())

        alerts = compute_patient_alerts(patient_id, self.db_path)
        calibration_info = get_patient_calibration_info(patient_id, self.db_path)

        # Compute BBSI delta vs previous record
        bbsi_delta = 0.0
        if len(bbsi_list) >= 2:
            bbsi_delta = round(float(bbsi_list[0]["bbsi_score"]) - float(bbsi_list[1]["bbsi_score"]), 1)

        return {
            "patient": patient_d,
            "calibration": calibration_info,
            "latest_eeg": eeg_list[0] if eeg_list else None,
            "latest_rehab": rehab_list[0] if rehab_list else None,
            "latest_bbsi": bbsi_list[0] if bbsi_list else None,
            "bbsi_delta": bbsi_delta,
            "eeg_history": list(reversed(eeg_list)),
            "rehab_history": list(reversed(rehab_list)),
            "bbsi_history": list(reversed(bbsi_list)),
            "daily_plan": plan_items,
            "alerts": alerts,
            "appointments": appointments,
            "messages": messages,
        }

    def add_patient(
        self,
        *,
        full_name: str,
        age: int,
        gender: str,
        condition_title: str,
        affected_side: str,
        assigned_doctor: str = "Dr. Priya Sharma",
        notes: str = "",
    ) -> int:
        with get_unified_conn(self.db_path) as conn:
            max_id = conn.execute("SELECT COALESCE(MAX(patient_id), 0) AS m FROM unified_patients").fetchone()["m"]
            code = f"NS{1100 + int(max_id) + 1}"
            cur = conn.execute(
                """INSERT INTO unified_patients (
                    patient_code, full_name, age, gender, condition_title, affected_side,
                    assigned_doctor, status_tier, notes
                ) VALUES (?,?,?,?,?,?,?,?,?)""",
                (code, full_name, age, gender, condition_title, affected_side, assigned_doctor, "Stable", notes),
            )
            pid = cur.lastrowid
            for title, cat, prog, done, order_i in [
                ("EEG Monitoring Session", "neuro", "Waiting", 0, 1),
                ("Shoulder Flexion", "rehab", "0 / 15 reps", 0, 2),
                ("Elbow Flexion", "rehab", "0 / 15 reps", 0, 3),
            ]:
                conn.execute(
                    "INSERT INTO daily_plan_items (patient_id, title, category, progress_text, is_completed, sort_order) VALUES (?,?,?,?,?,?)",
                    (pid, title, cat, prog, done, order_i),
                )
        return pid

    def delete_patient(self, patient_id: int) -> None:
        with get_unified_conn(self.db_path) as conn:
            for tbl in ("patient_calibrations", "appointments", "doctor_notes_messages", "daily_plan_items", "bbsi_records", "rehab_sessions", "eeg_sessions", "unified_patients"):
                conn.execute(f"DELETE FROM {tbl} WHERE patient_id = ?", (patient_id,))

    def calibrate_patient_eeg(
        self,
        *,
        patient_id: int,
        recordings: List[tuple],
        source_filenames: Optional[Dict[str, str]] = None,
        calibrated_by: str = "Doctor",
    ) -> Dict[str, Any]:
        return calibrate_patient_eeg_model(
            patient_id=patient_id,
            recordings=recordings,
            source_filenames=source_filenames,
            calibrated_by=calibrated_by,
            db_path=self.db_path,
        )

    def get_patient_eeg_model(self, patient_id: int) -> Optional[Any]:
        return load_patient_eeg_model(patient_id, self.db_path)

    def analyze_patient_eeg_csv(
        self,
        *,
        patient_id: int,
        file_source: Any,
        personal_model: Any,
        source_filename: str = "uploaded_eeg.csv",
    ) -> Dict[str, Any]:
        return analyze_eeg_for_patient(
            file_source=file_source,
            personal_model=personal_model,
            patient_id=patient_id,
            source_filename=source_filename,
            db_path=self.db_path,
        )

    def update_patient_profile(self, patient_id: int, **fields: Any) -> None:
        allowed = {
            "full_name", "age", "gender", "condition_title", "affected_side",
            "assigned_doctor", "eeg_device", "camera_device", "share_with_doctor",
            "notify_alerts", "notes", "next_session_at",
        }
        clean = {k: v for k, v in fields.items() if k in allowed}
        if not clean:
            return
        set_sql = ", ".join(f"{k} = ?" for k in clean)
        vals = list(clean.values()) + [patient_id]
        with get_unified_conn(self.db_path) as conn:
            conn.execute(f"UPDATE unified_patients SET {set_sql} WHERE patient_id = ?", vals)

    def toggle_plan_item(self, item_id: int, completed: bool) -> None:
        with get_unified_conn(self.db_path) as conn:
            conn.execute(
                "UPDATE daily_plan_items SET is_completed = ?, progress_text = ? WHERE item_id = ?",
                (1 if completed else 0, "Completed" if completed else "Waiting", item_id),
            )

    def add_plan_item(self, patient_id: int, title: str, category: str, target_text: str) -> None:
        with get_unified_conn(self.db_path) as conn:
            conn.execute(
                "INSERT INTO daily_plan_items (patient_id, title, category, progress_text, is_completed, sort_order) VALUES (?,?,?,?,0,99)",
                (patient_id, title, category, target_text),
            )

    def add_message_or_note(self, patient_id: int, sender: str, body: str) -> None:
        with get_unified_conn(self.db_path) as conn:
            conn.execute(
                "INSERT INTO doctor_notes_messages (patient_id, sender, body) VALUES (?,?,?)",
                (patient_id, sender, body),
            )

    def add_appointment(self, patient_id: int, scheduled_for: str, title: str, doctor_name: str) -> None:
        with get_unified_conn(self.db_path) as conn:
            conn.execute(
                "INSERT INTO appointments (patient_id, scheduled_for, title, doctor_name) VALUES (?,?,?,?)",
                (patient_id, scheduled_for, title, doctor_name),
            )
            conn.execute(
                "UPDATE unified_patients SET next_session_at = ? WHERE patient_id = ?",
                (scheduled_for, patient_id),
            )

    def build_unified_report_bytes(self, patient_id: int, fmt: str = "pdf") -> bytes:
        """Export unified Neuro + Rehab + BBSI session report as PDF, JSON, CSV, or TXT."""
        snap = self.get_patient_snapshot(patient_id)
        p = snap["patient"]
        eeg = snap["latest_eeg"] or {}
        rehab = snap["latest_rehab"] or {}
        bbsi = snap["latest_bbsi"] or {}

        payload = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "patient": {
                "code": p["patient_code"],
                "name": p["full_name"],
                "age": p["age"],
                "gender": p["gender"],
                "condition": p["condition_title"],
                "recovery_week": p["recovery_week"],
                "assigned_doctor": p["assigned_doctor"],
            },
            "bbsi": {
                "score": bbsi.get("bbsi_score", 0),
                "brain_contribution": bbsi.get("brain_contribution", 0),
                "body_contribution": bbsi.get("body_contribution", 0),
                "sync_label": bbsi.get("sync_label", "N/A"),
                "interpretation": bbsi.get("interpretation", ""),
            },
            "eeg_session": {
                "recorded_at": eeg.get("recorded_at"),
                "duration_seconds": eeg.get("duration_seconds"),
                "total_windows": eeg.get("total_windows"),
                "dominant_state": eeg.get("dominant_state"),
                "state_confidence": eeg.get("state_confidence"),
                "brain_state_score": eeg.get("brain_state_score"),
                "cognitive_load": eeg.get("cognitive_load_score"),
                "relaxation": eeg.get("relaxation_score"),
                "activation": eeg.get("activation_score"),
                "fatigue": eeg.get("fatigue_indicator"),
                "eeg_stability": eeg.get("eeg_stability_score"),
                "persistent_windows": eeg.get("persistent_windows"),
                "persistent_episodes": eeg.get("persistent_episodes"),
                "longest_episode_seconds": eeg.get("longest_episode_seconds"),
                "peak_anomaly_score": eeg.get("anomaly_score_peak"),
                "session_status": eeg.get("session_anomaly_status"),
            },
            "rehab_session": {
                "exercise_name": rehab.get("exercise_name"),
                "reps_completed": rehab.get("reps_completed"),
                "reps_target": rehab.get("reps_target"),
                "movement_quality": rehab.get("movement_quality"),
                "rom_deg": rehab.get("rom_deg"),
                "posture_status": rehab.get("posture_status"),
                "feedback": rehab.get("feedback_summary"),
            },
            "ai_patient_summary": eeg.get("patient_ai_report") or "",
            "ai_doctor_summary": eeg.get("doctor_ai_report") or "",
            "disclaimer": (
                "NeuroSync EEG indicators, personalized baseline deviations, and BBSI scores "
                "are monitoring proxies and NOT medical diagnoses."
            ),
        }

        if fmt == "json":
            return json.dumps(payload, indent=2).encode("utf-8")

        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["Section", "Metric", "Value"])
            for sec in ("patient", "bbsi", "eeg_session", "rehab_session"):
                for k, v in payload[sec].items():
                    writer.writerow([sec, k, v])
            return buf.getvalue().encode("utf-8")

        if fmt == "txt":
            lines = [
                "=" * 68,
                "NEUROSYNC INTEGRATED SESSION REPORT",
                "=" * 68,
                f"Patient: {p['full_name']} ({p['patient_code']}) | Doctor: {p['assigned_doctor']}",
                f"Condition: {p['condition_title']} (Week {p['recovery_week']})",
                f"Generated: {payload['generated_at']}",
                "",
                f"BBSI Score: {payload['bbsi']['score']}/100 ({payload['bbsi']['sync_label']})",
                f"  - Brain Contribution: {payload['bbsi']['brain_contribution']}/100",
                f"  - Body Contribution : {payload['bbsi']['body_contribution']}/100",
                "",
                "EEG Summary:",
                f"  - Dominant State    : {payload['eeg_session']['dominant_state']} ({float(payload['eeg_session']['state_confidence'] or 0)*100:.1f}%)",
                f"  - Brain-State Score : {payload['eeg_session']['brain_state_score']}/100",
                f"  - EEG Stability     : {payload['eeg_session']['eeg_stability']}/100",
                f"  - Deviation Status  : {payload['eeg_session']['session_status']} (Peak {payload['eeg_session']['peak_anomaly_score']})",
                "",
                "Rehabilitation Summary:",
                f"  - Exercise          : {payload['rehab_session']['exercise_name']}",
                f"  - Repetitions       : {payload['rehab_session']['reps_completed']} / {payload['rehab_session']['reps_target']}",
                f"  - Movement Quality  : {payload['rehab_session']['movement_quality']}% | ROM: {payload['rehab_session']['rom_deg']} deg",
                "",
                "NOTE: " + payload["disclaimer"],
            ]
            return "\n".join(lines).encode("utf-8")

        # PDF via ReportLab (clean fallback to TXT bytes if reportlab absent)
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

            buf = io.BytesIO()
            doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
            styles = getSampleStyleSheet()
            story = [
                Paragraph("NeuroSync Integrated Neuro-Rehabilitation Report", styles["Title"]),
                Paragraph(
                    f"<b>Patient:</b> {p['full_name']} ({p['patient_code']}) &nbsp;|&nbsp; "
                    f"<b>Condition:</b> {p['condition_title']} &nbsp;|&nbsp; "
                    f"<b>Doctor:</b> {p['assigned_doctor']}",
                    styles["Normal"],
                ),
                Spacer(1, 12),
                Paragraph("Brain-Body Synchronization (BBSI)", styles["Heading2"]),
            ]

            bbsi_tbl = Table([
                ["Metric", "Value"],
                ["BBSI Score", f"{payload['bbsi']['score']} / 100 ({payload['bbsi']['sync_label']})"],
                ["Brain Contribution", f"{payload['bbsi']['brain_contribution']} / 100"],
                ["Body / Movement Contribution", f"{payload['bbsi']['body_contribution']} / 100"],
            ], colWidths=[210, 300])
            bbsi_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
            story.extend([bbsi_tbl, Spacer(1, 12), Paragraph("EEG & Rehabilitation Metrics", styles["Heading2"])])

            metrics_tbl = Table([
                ["Domain", "Parameter", "Result"],
                ["EEG", "Dominant State / Confidence", f"{str(payload['eeg_session']['dominant_state']).upper()} ({float(payload['eeg_session']['state_confidence'] or 0)*100:.1f}%)"],
                ["EEG", "Brain-State Score / Stability", f"{payload['eeg_session']['brain_state_score']} / 100 | Stability {payload['eeg_session']['eeg_stability']}/100"],
                ["EEG", "Cognitive Load / Fatigue", f"{payload['eeg_session']['cognitive_load']} / 100 | Fatigue {payload['eeg_session']['fatigue']}/100"],
                ["EEG", "Deviation Status", f"{payload['eeg_session']['session_status']} (Episodes: {payload['eeg_session']['persistent_episodes']})"],
                ["Rehab", "Exercise & Reps", f"{payload['rehab_session']['exercise_name']} ({payload['rehab_session']['reps_completed']}/{payload['rehab_session']['reps_target']})"],
                ["Rehab", "Movement Quality & ROM", f"{payload['rehab_session']['movement_quality']}% | ROM {payload['rehab_session']['rom_deg']}° ({payload['rehab_session']['posture_status']})"],
            ], colWidths=[70, 180, 260])
            metrics_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
            story.extend([metrics_tbl, Spacer(1, 14)])
            if payload["ai_patient_summary"]:
                story.append(Paragraph("Patient Summary", styles["Heading3"]))
                story.append(Paragraph(payload["ai_patient_summary"].replace("\n", "<br/>"), styles["Normal"]))
                story.append(Spacer(1, 10))
            if payload["ai_doctor_summary"]:
                story.append(Paragraph("Doctor / Rehabilitation Summary", styles["Heading3"]))
                story.append(Paragraph(payload["ai_doctor_summary"].replace("\n", "<br/>"), styles["Normal"]))
                story.append(Spacer(1, 10))
            story.append(Paragraph(f"<i>Note: {payload['disclaimer']}</i>", styles["Normal"]))
            doc.build(story)
            return buf.getvalue()
        except Exception:
            return self.build_unified_report_bytes(patient_id, fmt="txt")
