"""Unit and Streamlit UI tests for Patient & Doctor authentication, registration, recovery, and role isolation."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from backend.service import NeuroSyncBackend
from shared.auth_utils import (
    can_access_doctor_dashboard,
    can_access_patient_dashboard,
    resolve_authorized_portal,
)
from shared.neurosync_bridge import seed_demo_data_if_empty
from shared.unified_db import get_unified_conn, init_unified_db


class TestAuthAndRoleIsolation(unittest.TestCase):
    def test_legacy_db_migration_and_demo_auth_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "legacy.db")
            conn = sqlite3.connect(db_path)
            conn.execute(
                """CREATE TABLE unified_patients (
                    patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_code TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL
                )"""
            )
            conn.execute(
                "INSERT INTO unified_patients (patient_code, full_name) VALUES ('NS1001', 'Deepak Verma')"
            )
            conn.commit()
            conn.close()

            init_unified_db(db_path)
            seed_demo_data_if_empty(db_path)

            backend = NeuroSyncBackend(db_path=db_path)
            patient = backend.authenticate_patient("NS1001", "patient123")
            self.assertIsNotNone(patient)
            self.assertEqual(patient["email"], "deepak.verma@neurosync.local")
            self.assertNotIn("password_hash", patient)

            doctor = backend.authenticate_doctor("DR1001", "doctor123")
            self.assertIsNotNone(doctor)
            self.assertEqual(doctor["email"], "priya.sharma@neurosync.local")
            self.assertNotIn("password_hash", doctor)

    def test_patient_login_registration_and_password_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "auth_patient.db")
            backend = NeuroSyncBackend(db_path=db_path)

            # Register a new patient
            created = backend.register_patient(
                full_name="Aarav Patel",
                email="Aarav.Patel@Example.COM",
                password="securePass99",
                age=38,
                gender="Male",
                condition_title="Stroke Rehabilitation",
                affected_side="Right",
                assigned_doctor="Dr. Priya Sharma",
            )
            self.assertTrue(created["patient_code"].startswith("NS"))
            self.assertEqual(created["email"], "aarav.patel@example.com")
            self.assertNotIn("password_hash", created)

            # Duplicate email rejected
            with self.assertRaises(ValueError):
                backend.register_patient(
                    full_name="Duplicate",
                    email="aarav.patel@example.com",
                    password="securePass99",
                )

            # Login by Patient ID (case-insensitive) and by Email
            by_code = backend.authenticate_patient(created["patient_code"].lower(), "securePass99")
            by_email = backend.authenticate_patient("aarav.patel@example.com", "securePass99")
            self.assertIsNotNone(by_code)
            self.assertIsNotNone(by_email)
            self.assertEqual(by_code["patient_id"], created["patient_id"])
            self.assertIsNone(backend.authenticate_patient(created["patient_code"], "wrongPass"))

            # Cannot log in as a doctor using patient credentials
            self.assertIsNone(backend.authenticate_doctor("aarav.patel@example.com", "securePass99"))

            # Snapshot strips password_hash
            snap = backend.get_patient_snapshot(created["patient_id"])
            self.assertNotIn("password_hash", snap["patient"])

            # Forgot password recovery flow
            reset_info = backend.request_password_reset("patient", "aarav.patel@example.com")
            self.assertIsNotNone(reset_info)
            with self.assertRaises(ValueError):
                backend.reset_password_with_code("patient", created["patient_code"], "000000", "newPass123")

            backend.reset_password_with_code(
                "patient",
                created["patient_code"],
                reset_info["reset_code"],
                "newPass123",
            )
            self.assertIsNone(backend.authenticate_patient(created["patient_code"], "securePass99"))
            self.assertIsNotNone(backend.authenticate_patient(created["patient_code"], "newPass123"))

            # Reuse of already-consumed recovery code rejected
            with self.assertRaises(ValueError):
                backend.reset_password_with_code(
                    "patient",
                    created["patient_code"],
                    reset_info["reset_code"],
                    "anotherPass123",
                )

    def test_doctor_login_controlled_registration_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "auth_doctor.db")
            backend = NeuroSyncBackend(db_path=db_path)

            # Seeded doctor authenticates by Doctor ID or Registered Email
            doc_by_id = backend.authenticate_doctor("dr1001", "doctor123")
            doc_by_email = backend.authenticate_doctor("priya.sharma@neurosync.local", "doctor123")
            self.assertIsNotNone(doc_by_id)
            self.assertIsNotNone(doc_by_email)
            self.assertIsNone(backend.authenticate_patient("DR1001", "doctor123"))

            # Open registration without valid invite code is rejected
            with self.assertRaises(ValueError):
                backend.register_doctor(
                    full_name="Unauthorized User",
                    email="unauth@example.com",
                    password="DoctorPass123",
                    invite_code="FAKE-CODE",
                )

            # Authorized clinician issues a restricted single-use invite code
            inv = backend.create_doctor_invite_code(
                issued_by="Dr. Priya Sharma (DR1001)",
                intended_email="vikram.menon@neurosync.local",
                max_uses=1,
                valid_days=7,
            )

            # Wrong email for restricted invite code is rejected
            with self.assertRaises(ValueError):
                backend.register_doctor(
                    full_name="Other Doctor",
                    email="someone.else@neurosync.local",
                    password="DoctorPass123",
                    invite_code=inv["code"],
                    license_number="NMC-1234",
                )

            # Valid invite code + matching email succeeds
            new_doc = backend.register_doctor(
                full_name="Vikram Menon",
                email="vikram.menon@neurosync.local",
                password="DoctorPass123",
                invite_code=inv["code"],
                specialty="Stroke Neurologist",
                license_number="NMC-NR-2026-991",
            )
            self.assertTrue(new_doc["doctor_code"].startswith("DR"))
            self.assertTrue(new_doc["full_name"].startswith("Dr. "))

            # Single-use invite code cannot be reused
            with self.assertRaises(ValueError):
                backend.register_doctor(
                    full_name="Second Doctor",
                    email="second@neurosync.local",
                    password="DoctorPass123",
                    invite_code=inv["code"],
                )

            # Doctor password recovery
            reset_info = backend.request_password_reset("doctor", new_doc["doctor_code"])
            self.assertIsNotNone(reset_info)
            backend.reset_password_with_code(
                "doctor",
                "vikram.menon@neurosync.local",
                reset_info["reset_code"],
                "UpdatedDocPass99",
            )
            self.assertIsNone(backend.authenticate_doctor(new_doc["doctor_code"], "DoctorPass123"))
            self.assertIsNotNone(backend.authenticate_doctor(new_doc["doctor_code"], "UpdatedDocPass99"))

    def test_strict_role_isolation_guards(self):
        self.assertFalse(can_access_patient_dashboard(None, False))
        self.assertFalse(can_access_doctor_dashboard(None, False))
        self.assertEqual(resolve_authorized_portal(False, None, "role_select"), "role_select")
        self.assertEqual(resolve_authorized_portal(False, "patient", "patient_login"), "patient_login")

        # Patient cannot access Doctor Dashboard
        self.assertTrue(can_access_patient_dashboard("patient", True))
        self.assertFalse(can_access_doctor_dashboard("patient", True))
        self.assertEqual(resolve_authorized_portal(True, "patient", "doctor_login"), "patient_dashboard")

        # Doctor cannot access Patient Dashboard as a patient
        self.assertTrue(can_access_doctor_dashboard("doctor", True))
        self.assertFalse(can_access_patient_dashboard("doctor", True))
        self.assertEqual(resolve_authorized_portal(True, "doctor", "patient_login"), "doctor_dashboard")

    def test_streamlit_role_selection_and_login_navigation(self):
        app_path = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception)

        # Step 1: Role Selection page renders Patient and Doctor navigation buttons
        btn_keys = [b.key for b in at.button]
        self.assertIn("btn_nav_patient_login", btn_keys)
        self.assertIn("btn_nav_doctor_login", btn_keys)

        # Navigate to Patient Login
        at.button(key="btn_nav_patient_login").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["auth_view"], "patient_login")
        self.assertIn("patient_login_identifier", [t.key for t in at.text_input])
        self.assertIn("patient_login_password", [t.key for t in at.text_input])

        # Log in with wrong password first -> error displayed, still unauthenticated
        at.text_input(key="patient_login_identifier").set_value("NS1001")
        at.text_input(key="patient_login_password").set_value("wrongpass")
        at.button[1].click().run()
        self.assertFalse(at.session_state["auth_authenticated"])
        self.assertGreater(len(at.error), 0)

        # Verify Forgot Password & New Patient Registration navigation buttons exist
        self.assertIn("btn_patient_forgot", [b.key for b in at.button])
        self.assertIn("btn_patient_register", [b.key for b in at.button])

        # Log in as seeded patient NS1001
        at.text_input(key="patient_login_identifier").set_value("NS1001")
        at.text_input(key="patient_login_password").set_value("patient123")
        at.button[1].click().run()  # form submit button ("Login")
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["auth_authenticated"])
        self.assertEqual(at.session_state["auth_role"], "patient")
        self.assertEqual(at.session_state["patient_page"], "Dashboard")
        # Patient sidebar has Logout and NO Portal View radio to switch to Doctor
        self.assertIn("btn_patient_logout", [b.key for b in at.button])
        self.assertNotIn("Portal View", [r.label for r in at.radio])
        self.assertNotIn("Doctor Navigation", [r.label for r in at.radio])

        # Logout and navigate to Doctor Login
        at.button(key="btn_patient_logout").click().run()
        self.assertFalse(at.session_state["auth_authenticated"])
        self.assertEqual(at.session_state["auth_view"], "role_select")

        at.button(key="btn_nav_doctor_login").click().run()
        self.assertEqual(at.session_state["auth_view"], "doctor_login")
        self.assertIn("btn_doctor_forgot", [b.key for b in at.button])
        self.assertIn("btn_doctor_register", [b.key for b in at.button])

        at.text_input(key="doctor_login_identifier").set_value("DR1001")
        at.text_input(key="doctor_login_password").set_value("doctor123")
        at.button[1].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["auth_authenticated"])
        self.assertEqual(at.session_state["auth_role"], "doctor")
        self.assertEqual(at.session_state["doctor_page"], "Overview")
        self.assertIn("btn_doctor_logout", [b.key for b in at.button])
        self.assertNotIn("Portal View", [r.label for r in at.radio])
        self.assertNotIn("Today's Session", [m.value for m in at.markdown])


if __name__ == "__main__":
    unittest.main()
