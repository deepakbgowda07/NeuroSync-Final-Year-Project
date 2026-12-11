"""
frontend/auth_views.py
======================
Role selection landing page, dedicated Patient Login / Registration /
Forgot Password pages, and dedicated Doctor Login / Controlled Registration /
Forgot Password pages.
"""

from __future__ import annotations

from textwrap import dedent

import streamlit as st

from backend.service import NeuroSyncBackend


def _set_auth_view(view: str) -> None:
    st.session_state["auth_view"] = view


def _go_auth_view(view: str) -> None:
    st.session_state["auth_view"] = view
    st.rerun()


def logout_user() -> None:
    """Clear authenticated session state and return to the role selection portal."""
    for key in (
        "auth_authenticated",
        "auth_role",
        "auth_user",
        "active_patient_id",
        "selected_patient_id",
        "pending_patient_reset",
        "pending_doctor_reset",
    ):
        st.session_state.pop(key, None)
    st.session_state["auth_authenticated"] = False
    st.session_state["auth_role"] = None
    st.session_state["auth_user"] = None
    st.session_state["auth_view"] = "role_select"


def _complete_patient_login(user: dict) -> None:
    st.session_state["auth_authenticated"] = True
    st.session_state["auth_role"] = "patient"
    st.session_state["auth_user"] = user
    st.session_state["active_patient_id"] = user["patient_id"]
    st.session_state["patient_page"] = "Dashboard"
    st.session_state.pop("selected_patient_id", None)
    st.session_state.pop("doctor_page", None)
    st.session_state.pop("pending_patient_reset", None)


def _complete_doctor_login(user: dict) -> None:
    st.session_state["auth_authenticated"] = True
    st.session_state["auth_role"] = "doctor"
    st.session_state["auth_user"] = user
    st.session_state["doctor_page"] = "Overview"
    st.session_state.pop("active_patient_id", None)
    st.session_state.pop("patient_page", None)
    st.session_state.pop("pending_doctor_reset", None)


def _render_auth_header(subtitle: str) -> None:
    st.markdown(
        dedent(
            f"""
            <div style="text-align:center;padding:8px 0 22px 0;">
              <div class="ns-hero-title">🧠 NeuroSync</div>
              <div class="ns-hero-tagline">Brain · Body · Better Tomorrow</div>
              <div class="ns-hero-subtitle">{subtitle}</div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def _render_auth_card_banner(title: str, desc_html: str, accent_color: str = "#2563EB", title_color: str = "#1E3A8A") -> None:
    st.markdown(
        dedent(
            f"""
            <div class="ns-card" style="border-top:4px solid {accent_color};">
              <div class="ns-auth-card-title" style="color:{title_color};">{title}</div>
              <div class="ns-auth-card-desc">{desc_html}</div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def render_role_selection() -> None:
    _render_auth_header("Select your portal to navigate to its dedicated sign-in page.")

    _, center_col, _ = st.columns([0.45, 3.1, 0.45])
    with center_col:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                dedent(
                    """
                    <div class="ns-role-card" style="border-top:4px solid #2563EB;">
                      <div class="ns-role-card-title" style="color:#1E3A8A;">🧑 Patient Portal</div>
                      <p class="ns-role-card-desc">
                        View your daily EEG brain-state insights, computer-vision rehabilitation plan,
                        Brain–Body Sync (BBSI) progress, and clinical reports.
                      </p>
                      <div class="ns-role-card-list">
                        • Sign in with Patient ID or Email<br>
                        • Self-registration &amp; password recovery
                      </div>
                    </div>
                    """
                ).strip(),
                unsafe_allow_html=True,
            )
            st.button(
                "Continue to Patient Login →",
                type="primary",
                width="stretch",
                key="btn_nav_patient_login",
                on_click=_set_auth_view,
                args=("patient_login",),
            )

        with c2:
            st.markdown(
                dedent(
                    """
                    <div class="ns-role-card" style="border-top:4px solid #0F766E;">
                      <div class="ns-role-card-title" style="color:#0F766E;">🩺 Doctor Portal</div>
                      <p class="ns-role-card-desc">
                        Monitor assigned patients, calibrate 4-state EEG baselines, review persistent
                        deviation alerts, and manage clinic reports.
                      </p>
                      <div class="ns-role-card-list">
                        • Sign in with Doctor ID or Registered Email<br>
                        • Controlled clinician onboarding
                      </div>
                    </div>
                    """
                ).strip(),
                unsafe_allow_html=True,
            )
            st.button(
                "Continue to Doctor Login →",
                type="primary",
                width="stretch",
                key="btn_nav_doctor_login",
                on_click=_set_auth_view,
                args=("doctor_login",),
            )


def _submit_patient_login(backend: NeuroSyncBackend) -> None:
    identifier = st.session_state.get("patient_login_identifier", "")
    password = st.session_state.get("patient_login_password", "")
    user = backend.authenticate_patient(identifier, password)
    if user:
        _complete_patient_login(user)
        st.session_state.pop("patient_auth_error", None)
    else:
        st.session_state["patient_auth_error"] = "Invalid Patient ID / Email or password."


def render_patient_login(backend: NeuroSyncBackend) -> None:
    _render_auth_header("Patient Portal Authentication")

    _, col, _ = st.columns([1.0, 1.8, 1.0])
    with col:
        st.button(
            "← Back to Role Selection",
            key="btn_back_from_patient_login",
            on_click=_set_auth_view,
            args=("role_select",),
        )

        flash = st.session_state.pop("patient_auth_flash", None)
        if flash:
            st.success(flash)
        err = st.session_state.pop("patient_auth_error", None)
        if err:
            st.error(err)

        _render_auth_card_banner(
            "🧑 Patient Login",
            "Sign in with your Patient ID (e.g., <code>NS1001</code>) or registered email address.",
            accent_color="#2563EB",
            title_color="#1E3A8A",
        )

        with st.form("patient_login_form", clear_on_submit=False):
            st.text_input(
                "Patient ID / Email",
                value=st.session_state.pop("patient_login_prefill", ""),
                placeholder="NS1001 or patient@neurosync.local",
                key="patient_login_identifier",
            )
            st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password",
                key="patient_login_password",
            )
            st.form_submit_button(
                "Login",
                type="primary",
                width="stretch",
                on_click=_submit_patient_login,
                args=(backend,),
            )

        a1, a2 = st.columns(2)
        with a1:
            if st.button("Forgot Password?", width="stretch", key="btn_patient_forgot"):
                st.session_state.pop("pending_patient_reset", None)
                _go_auth_view("patient_forgot")
        with a2:
            if st.button("New Patient Registration", width="stretch", key="btn_patient_register"):
                _go_auth_view("patient_register")

        with st.expander("Demo Patient Credentials"):
            st.markdown(
                "- **Patient ID:** `NS1001` (or `deepak.verma@neurosync.local`)\n"
                "- **Password:** `patient123`\n"
                "- Other seeded patient IDs (`NS1024`, `NS1031`, `NS1057`, ...) also use `patient123`."
            )


def render_patient_registration(backend: NeuroSyncBackend) -> None:
    _render_auth_header("Create Your Patient Account")

    _, col, _ = st.columns([0.8, 2.2, 0.8])
    with col:
        if st.button("← Back to Patient Login", key="btn_back_from_patient_reg"):
            _go_auth_view("patient_login")

        _render_auth_card_banner(
            "📝 New Patient Registration",
            "Register to receive your unique Patient ID and access your personal Patient Dashboard.",
            accent_color="#2563EB",
            title_color="#1E3A8A",
        )

        doctors = backend.list_doctors()
        doc_names = [d["full_name"] for d in doctors] or ["Dr. Priya Sharma"]

        with st.form("patient_register_form"):
            r1, r2 = st.columns(2)
            full_name = r1.text_input("Full Name *", placeholder="e.g., Aarav Patel")
            email = r2.text_input("Email Address *", placeholder="aarav.patel@example.com")

            r3, r4, r5 = st.columns(3)
            age = r3.number_input("Age", min_value=1, max_value=110, value=45)
            gender = r4.selectbox("Gender", ["Male", "Female", "Other"])
            affected_side = r5.selectbox("Affected Side", ["Left", "Right", "Bilateral"])

            r6, r7 = st.columns(2)
            condition_title = r6.text_input("Recovery Program / Condition", value="Stroke Rehabilitation")
            assigned_doctor = r7.selectbox("Assigned Doctor", doc_names)

            r8, r9 = st.columns(2)
            password = r8.text_input("Password * (min 6 chars)", type="password")
            confirm_pw = r9.text_input("Confirm Password *", type="password")

            notes = st.text_area("Health / Therapy Notes (Optional)", height=70)
            submit_reg = st.form_submit_button("Create Patient Account", type="primary", width="stretch")

        if submit_reg:
            if password != confirm_pw:
                st.error("Passwords do not match.")
            else:
                try:
                    created = backend.register_patient(
                        full_name=full_name,
                        email=email,
                        password=password,
                        age=int(age),
                        gender=gender,
                        condition_title=condition_title,
                        affected_side=affected_side,
                        assigned_doctor=assigned_doctor,
                        notes=notes,
                    )
                    st.session_state["patient_login_prefill"] = created["patient_code"]
                    st.session_state["patient_auth_flash"] = (
                        f"Registration successful! Your Patient ID is {created['patient_code']}. "
                        "You can now log in."
                    )
                    _go_auth_view("patient_login")
                except ValueError as exc:
                    st.error(str(exc))


def _render_forgot_password_page(
    backend: NeuroSyncBackend,
    *,
    role: str,
    header_subtitle: str,
    card_title: str,
    accent_color: str,
    id_label: str,
    id_placeholder: str,
    back_label: str,
    back_view: str,
    min_pw_len: int,
) -> None:
    _render_auth_header(header_subtitle)
    pending_key = f"pending_{role}_reset"

    _, col, _ = st.columns([1.0, 1.8, 1.0])
    with col:
        if st.button(back_label, key=f"btn_back_from_{role}_forgot"):
            st.session_state.pop(pending_key, None)
            _go_auth_view(back_view)

        _render_auth_card_banner(
            card_title,
            f"Enter your {id_label} to generate a 15-minute recovery verification code.",
            accent_color=accent_color,
            title_color=accent_color,
        )

        with st.form(f"{role}_forgot_request_form"):
            ident = st.text_input(
                id_label,
                value=st.session_state.get(pending_key, {}).get("identifier", ""),
                placeholder=id_placeholder,
            )
            req_btn = st.form_submit_button("Send Recovery Code", type="primary", width="stretch")

        if req_btn:
            res = backend.request_password_reset(role, ident)
            if not res:
                st.error(f"No matching {role} account found for that {id_label}.")
            else:
                st.session_state[pending_key] = {
                    "identifier": ident.strip(),
                    "masked_email": res["masked_email"],
                    "demo_code": res["reset_code"],
                    "user_code": res["user_code"],
                }

        pending = st.session_state.get(pending_key)
        if pending:
            st.info(
                f"Recovery code issued for **{pending['user_code']}** ({pending['masked_email']}).\n\n"
                f"**Local Verification Code:** `{pending['demo_code']}`"
            )
            with st.form(f"{role}_forgot_confirm_form"):
                code_in = st.text_input("6-Digit Verification Code")
                new_pw = st.text_input(f"New Password (min {min_pw_len} chars)", type="password")
                conf_pw = st.text_input("Confirm New Password", type="password")
                reset_btn = st.form_submit_button("Reset Password", type="primary", width="stretch")

            if reset_btn:
                if new_pw != conf_pw:
                    st.error("New passwords do not match.")
                else:
                    try:
                        backend.reset_password_with_code(role, pending["identifier"], code_in, new_pw)
                        st.session_state[f"{role}_login_prefill"] = pending["user_code"]
                        st.session_state[f"{role}_auth_flash"] = (
                            f"Password updated for {pending['user_code']}. Please sign in with your new password."
                        )
                        st.session_state.pop(pending_key, None)
                        _go_auth_view(back_view)
                    except ValueError as exc:
                        st.error(str(exc))


def render_patient_forgot_password(backend: NeuroSyncBackend) -> None:
    _render_forgot_password_page(
        backend,
        role="patient",
        header_subtitle="Patient Password Recovery",
        card_title="🔑 Patient Forgot Password",
        accent_color="#1E3A8A",
        id_label="Patient ID / Email",
        id_placeholder="NS1001 or patient@neurosync.local",
        back_label="← Back to Patient Login",
        back_view="patient_login",
        min_pw_len=6,
    )


def _submit_doctor_login(backend: NeuroSyncBackend) -> None:
    identifier = st.session_state.get("doctor_login_identifier", "")
    password = st.session_state.get("doctor_login_password", "")
    user = backend.authenticate_doctor(identifier, password)
    if user:
        _complete_doctor_login(user)
        st.session_state.pop("doctor_auth_error", None)
    else:
        st.session_state["doctor_auth_error"] = "Invalid Doctor ID / Registered Email or password."


def render_doctor_login(backend: NeuroSyncBackend) -> None:
    _render_auth_header("Clinician Portal Authentication")

    _, col, _ = st.columns([1.0, 1.8, 1.0])
    with col:
        st.button(
            "← Back to Role Selection",
            key="btn_back_from_doctor_login",
            on_click=_set_auth_view,
            args=("role_select",),
        )

        flash = st.session_state.pop("doctor_auth_flash", None)
        if flash:
            st.success(flash)
        err = st.session_state.pop("doctor_auth_error", None)
        if err:
            st.error(err)

        _render_auth_card_banner(
            "🩺 Doctor Login",
            "Sign in with your Doctor ID (e.g., <code>DR1001</code>) or registered clinical email.",
            accent_color="#0F766E",
            title_color="#0F766E",
        )

        with st.form("doctor_login_form", clear_on_submit=False):
            st.text_input(
                "Doctor ID / Registered Email",
                value=st.session_state.pop("doctor_login_prefill", ""),
                placeholder="DR1001 or priya.sharma@neurosync.local",
                key="doctor_login_identifier",
            )
            st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password",
                key="doctor_login_password",
            )
            st.form_submit_button(
                "Login",
                type="primary",
                width="stretch",
                on_click=_submit_doctor_login,
                args=(backend,),
            )

        d1, d2 = st.columns(2)
        with d1:
            if st.button("Forgot Password?", width="stretch", key="btn_doctor_forgot"):
                st.session_state.pop("pending_doctor_reset", None)
                _go_auth_view("doctor_forgot")
        with d2:
            if st.button("Authorized Doctor Registration", width="stretch", key="btn_doctor_register"):
                _go_auth_view("doctor_register")

        with st.expander("Demo Clinician Credentials & Controlled Registration Info"):
            st.markdown(
                "- **Doctor ID:** `DR1001` (or `priya.sharma@neurosync.local`)\n"
                "- **Password:** `doctor123`\n"
                "- **Controlled Registration:** New doctor accounts require a valid clinic authorization "
                "code issued by an authorized clinician (Doctor Settings) or clinic bootstrap code (`NS-CLINIC-2026`)."
            )


def render_doctor_registration(backend: NeuroSyncBackend) -> None:
    _render_auth_header("Controlled Clinician Onboarding")

    _, col, _ = st.columns([0.8, 2.2, 0.8])
    with col:
        if st.button("← Back to Doctor Login", key="btn_back_from_doctor_reg"):
            _go_auth_view("doctor_login")

        _render_auth_card_banner(
            "🛡️ Controlled Doctor Registration",
            "Doctor accounts cannot be self-created openly. A valid <b>Clinic Authorization / Invite Code</b> and medical registration details are required.",
            accent_color="#0F766E",
            title_color="#0F766E",
        )

        with st.form("doctor_register_form"):
            r1, r2 = st.columns(2)
            full_name = r1.text_input("Full Name *", placeholder="e.g., Dr. Vikram Menon")
            email = r2.text_input("Registered Clinical Email *", placeholder="vikram.menon@neurosync.local")

            r3, r4 = st.columns(2)
            specialty = r3.text_input("Specialty", value="Neuro-Rehabilitation")
            license_no = r4.text_input("Medical License / Reg. No. *", placeholder="e.g., NMC-NR-2024-8821")

            invite_code = st.text_input(
                "Clinic Authorization / Invite Code *",
                placeholder="Issued by Clinic Admin or authorized clinician",
            )

            r5, r6 = st.columns(2)
            password = r5.text_input("Password * (min 8 chars)", type="password")
            confirm_pw = r6.text_input("Confirm Password *", type="password")

            submit_doc = st.form_submit_button("Verify Authorization & Register Doctor", type="primary", width="stretch")

        if submit_doc:
            if not (license_no or "").strip():
                st.error("Medical License / Registration Number is required.")
            elif password != confirm_pw:
                st.error("Passwords do not match.")
            else:
                try:
                    created = backend.register_doctor(
                        full_name=full_name,
                        email=email,
                        password=password,
                        invite_code=invite_code,
                        specialty=specialty,
                        license_number=license_no,
                    )
                    st.session_state["doctor_login_prefill"] = created["doctor_code"]
                    st.session_state["doctor_auth_flash"] = (
                        f"Doctor account authorized! Your Doctor ID is {created['doctor_code']}. "
                        "Please sign in."
                    )
                    _go_auth_view("doctor_login")
                except ValueError as exc:
                    st.error(str(exc))


def render_doctor_forgot_password(backend: NeuroSyncBackend) -> None:
    _render_forgot_password_page(
        backend,
        role="doctor",
        header_subtitle="Clinician Password Recovery",
        card_title="🔑 Doctor Forgot Password",
        accent_color="#0F766E",
        id_label="Doctor ID / Registered Email",
        id_placeholder="DR1001 or priya.sharma@neurosync.local",
        back_label="← Back to Doctor Login",
        back_view="doctor_login",
        min_pw_len=8,
    )


def render_auth_router(backend: NeuroSyncBackend, auth_view: str) -> None:
    """Render the active unauthenticated portal selection / login / registration view."""
    if auth_view == "patient_login":
        render_patient_login(backend)
    elif auth_view == "patient_register":
        render_patient_registration(backend)
    elif auth_view == "patient_forgot":
        render_patient_forgot_password(backend)
    elif auth_view == "doctor_login":
        render_doctor_login(backend)
    elif auth_view == "doctor_register":
        render_doctor_registration(backend)
    elif auth_view == "doctor_forgot":
        render_doctor_forgot_password(backend)
    else:
        render_role_selection()
