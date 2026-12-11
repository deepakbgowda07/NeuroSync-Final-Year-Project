"""
shared/auth_utils.py
====================
Password hashing, token/invite hashing, validation, and strict role-access
helpers for Patient and Doctor authentication.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from typing import Optional

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PBKDF2_ITERATIONS = 120_000


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def is_valid_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(normalize_email(email)))


def mask_email(email: str) -> str:
    norm = normalize_email(email)
    if "@" not in norm:
        return "***"
    local, domain = norm.split("@", 1)
    if len(local) <= 2:
        masked_local = local[0] + "*" * max(1, len(local) - 1)
    else:
        masked_local = local[0] + "*" * (len(local) - 2) + local[-1]
    return f"{masked_local}@{domain}"


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
    except ValueError:
        return False
    salt = parts[2]
    expected_digest = parts[3]
    actual_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    ).hex()
    return hmac.compare_digest(actual_digest, expected_digest)


def hash_secret_code(code: str) -> str:
    """Hash an invite code or reset token deterministically for indexed lookup."""
    normalized = (code or "").strip().upper()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def generate_reset_code() -> str:
    """Generate a 6-digit numeric password recovery code."""
    return f"{secrets.randbelow(900_000) + 100_000}"


def generate_doctor_invite_code() -> str:
    """Generate a human-readable single-use clinic authorization code."""
    part1 = secrets.token_hex(2).upper()
    part2 = secrets.token_hex(2).upper()
    return f"NS-DOC-{part1}-{part2}"


def get_bootstrap_doctor_invite_code() -> str:
    """Return the clinic bootstrap doctor invite code (configurable via env var)."""
    return os.getenv("NEUROSYNC_DOCTOR_INVITE_CODE", "NS-CLINIC-2026").strip().upper()


def can_access_patient_dashboard(auth_role: Optional[str], authenticated: bool = True) -> bool:
    """Only authenticated patients may access the Patient Dashboard."""
    return bool(authenticated and auth_role == "patient")


def can_access_doctor_dashboard(auth_role: Optional[str], authenticated: bool = True) -> bool:
    """Only authenticated doctors may access the Doctor Dashboard."""
    return bool(authenticated and auth_role == "doctor")


def resolve_authorized_portal(
    authenticated: bool,
    auth_role: Optional[str],
    auth_view: str = "role_select",
) -> str:
    """
    Resolve which top-level portal or auth view may be rendered.
    Enforces strict role isolation:
      - Unauthenticated sessions can only render auth views.
      - Authenticated patients can only render 'patient_dashboard'.
      - Authenticated doctors can only render 'doctor_dashboard'.
    """
    if not authenticated or auth_role not in ("patient", "doctor"):
        allowed_auth_views = {
            "role_select",
            "patient_login",
            "patient_register",
            "patient_forgot",
            "doctor_login",
            "doctor_register",
            "doctor_forgot",
        }
        return auth_view if auth_view in allowed_auth_views else "role_select"
    if auth_role == "patient":
        return "patient_dashboard"
    return "doctor_dashboard"
