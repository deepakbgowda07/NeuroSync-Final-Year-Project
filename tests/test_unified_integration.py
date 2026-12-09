"""Smoke & unit tests for the unified NeuroSync integration layer."""

import tempfile
import unittest
from pathlib import Path

from shared.bbsi import compute_bbsi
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
            }
            self.assertTrue(expected.issubset(tables))


if __name__ == "__main__":
    unittest.main()
