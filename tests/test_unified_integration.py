"""Smoke & unit tests for the unified NeuroSync integration layer."""

import tempfile
import unittest
from pathlib import Path

from backend.service import NeuroSyncBackend
from shared.bbsi import compute_bbsi
from shared.neurosync_bridge import get_sample_calibration_paths, get_system_capabilities
from shared.unified_db import get_unified_conn, init_unified_db


class TestUnifiedIntegration(unittest.TestCase):
    def test_bbsi_ranges_and_tiers(self):
        good = compute_bbsi(
            brain_state_score=85.0,
            eeg_stability_score=90.0,
            cognitive_load_score=50.0,
            relaxation_score=75.0,
            fatigue_indicator=30.0,
            persistent_deviation_percent=0.0,
            movement_quality=88.0,
            rom_score=85.0,
            form_accuracy=88.0,
            compensation_penalty=0.0,
        )
        self.assertGreaterEqual(good.bbsi_score, 75.0)
        self.assertEqual(good.status_tier, "Stable")
        self.assertEqual(good.sync_label, "GOOD SYNCHRONIZATION")

        poor = compute_bbsi(
            brain_state_score=35.0,
            eeg_stability_score=42.0,
            cognitive_load_score=85.0,
            relaxation_score=25.0,
            fatigue_indicator=80.0,
            persistent_deviation_percent=25.0,
            movement_quality=48.0,
            rom_score=45.0,
            form_accuracy=46.0,
            compensation_penalty=15.0,
        )
        self.assertLess(poor.bbsi_score, 58.0)
        self.assertEqual(poor.status_tier, "Critical")

    def test_unified_db_schema_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "test_unified.db")
            init_unified_db(db_path)
            with get_unified_conn(db_path) as conn:
                tables = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
            expected = {
                "unified_patients",
                "eeg_sessions",
                "rehab_sessions",
                "bbsi_records",
                "daily_plan_items",
                "doctor_notes_messages",
                "appointments",
                "patient_calibrations",
            }
            self.assertTrue(expected.issubset(tables))

    def test_doctor_patient_4state_calibration_and_csv_analysis(self):
        caps = get_system_capabilities()
        sample_paths = get_sample_calibration_paths()
        if not caps["eeg_available"] or len(sample_paths) < 4:
            self.skipTest("EEG libraries or sample CSVs unavailable in test runtime")

        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "test_unified.db")
            backend = NeuroSyncBackend(db_path=db_path)

            pid = backend.add_patient(
                full_name="Test Calibration Patient",
                age=44,
                gender="Female",
                condition_title="Stroke Rehabilitation",
                affected_side="Left",
                assigned_doctor="Dr. Priya Sharma",
            )
            patients_before = {p["patient_id"]: p for p in backend.list_patients()}
            self.assertFalse(patients_before[pid]["is_calibrated"])

            recs = [(str(sample_paths[s]), s) for s in ("happy", "normal", "sad", "angry")]
            fnames = {s: sample_paths[s].name for s in ("happy", "normal", "sad", "angry")}
            cal_res = backend.calibrate_patient_eeg(
                patient_id=pid,
                recordings=recs,
                source_filenames=fnames,
                calibrated_by="Doctor (Dr. Priya Sharma)",
            )
            self.assertTrue(Path(cal_res["model_path"]).exists())
            self.assertEqual(set(cal_res["window_counts"].keys()), {"happy", "normal", "sad", "angry"})
            self.assertIn("alpha_relative", cal_res["baseline_summary"])

            reloaded_model = backend.get_patient_eeg_model(pid)
            self.assertIsNotNone(reloaded_model)

            analysis = backend.analyze_patient_eeg_csv(
                patient_id=pid,
                file_source=str(sample_paths["normal"]),
                personal_model=reloaded_model,
                source_filename="analysis_check.csv",
            )
            self.assertGreater(len(analysis["result_df"]), 0)

            snap = backend.get_patient_snapshot(pid)
            self.assertIsNotNone(snap["calibration"])
            self.assertTrue(snap["calibration"]["model_exists"])
            self.assertEqual(snap["latest_eeg"]["source_filename"], "analysis_check.csv")
            self.assertIsNotNone(snap["latest_bbsi"])

            patients_after = {p["patient_id"]: p for p in backend.list_patients()}
            self.assertTrue(patients_after[pid]["is_calibrated"])


if __name__ == "__main__":
    unittest.main()
