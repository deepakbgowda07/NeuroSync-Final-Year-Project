"""
frontend/app.py
===============
Unified NeuroSync Streamlit Dashboard integrating:
  - Neurotechnology EEG Brain-State & Gemini AI Reports (`neurotechnology/`)
  - StrokeRehabAI Computer Vision Rehabilitation (`ai-computer-vision/StrokeRehabAI_LOCAL/`)
  - Brain-Body Synchronization Index (`shared/bbsi.py`)

Run from the repository root:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repository root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from backend.service import NeuroSyncBackend
from frontend.auth_views import logout_user, render_auth_router
from frontend.doctor_views import (
    render_doctor_alerts,
    render_doctor_bbsi_trends,
    render_doctor_neuro_analysis,
    render_doctor_overview,
    render_doctor_patients,
    render_doctor_rehab,
    render_doctor_reports,
    render_doctor_settings,
)
from frontend.patient_views import (
    render_patient_alerts,
    render_patient_bbsi,
    render_patient_dashboard,
    render_patient_neuro,
    render_patient_profile,
    render_patient_progress,
    render_patient_rehab,
    render_patient_reports,
)
from frontend.styles import inject_theme_css, svg_ring_html
from shared.auth_utils import (
    can_access_doctor_dashboard,
    can_access_patient_dashboard,
    resolve_authorized_portal,
)


st.set_page_config(
    page_title="NeuroSync — Brain · Body · Better Tomorrow",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()


@st.cache_resource
def get_backend() -> NeuroSyncBackend:
    return NeuroSyncBackend()


backend = get_backend()

# Authentication & session defaults
if "auth_authenticated" not in st.session_state:
    st.session_state["auth_authenticated"] = False
if "auth_role" not in st.session_state:
    st.session_state["auth_role"] = None
if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None
if "auth_view" not in st.session_state:
    st.session_state["auth_view"] = "role_select"
if "patient_page" not in st.session_state:
    st.session_state["patient_page"] = "Dashboard"
if "doctor_page" not in st.session_state:
    st.session_state["doctor_page"] = "Overview"
if "gemini_api_key" not in st.session_state:
    st.session_state["gemini_api_key"] = os.getenv("GEMINI_API_KEY", "")

authorized_portal = resolve_authorized_portal(
    bool(st.session_state.get("auth_authenticated")),
    st.session_state.get("auth_role"),
    st.session_state.get("auth_view", "role_select"),
)

def _render_sidebar_brand() -> None:
    st.markdown(
        '<div style="padding:4px 0 10px 0;">'
        '  <div class="ns-brand-title">🧠 NeuroSync</div>'
        '  <div class="ns-brand-tagline">Brain · Body · Better Tomorrow</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Unauthenticated Flow: Role Selection -> Dedicated Login Pages
# ------------------------------------------------------------------
if authorized_portal not in ("patient_dashboard", "doctor_dashboard"):
    with st.sidebar:
        _render_sidebar_brand()
        st.info("Please select your portal and sign in to access clinical dashboards.")
    render_auth_router(backend, authorized_portal)
    st.stop()


# ------------------------------------------------------------------
# Authenticated Sidebar & Strict Role-Isolated Navigation
# ------------------------------------------------------------------
auth_role = st.session_state.get("auth_role")
auth_user = st.session_state.get("auth_user") or {}

with st.sidebar:
    _render_sidebar_brand()

    if can_access_patient_dashboard(auth_role, True):
        st.markdown(
            f'<div class="ns-card" style="padding:11px 13px;margin-bottom:8px;border-left:4px solid #2563EB;">'
            f'  <div class="ns-portal-eyebrow" style="color:#1E40AF;">Patient Portal</div>'
            f'  <div class="ns-portal-user">{auth_user.get("full_name", "Patient")}</div>'
            f'  <div class="ns-meta">ID: <code>{auth_user.get("patient_code", "")}</code></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.button("🚪 Logout", width="stretch", key="btn_patient_logout", on_click=logout_user)

        st.divider()

        # Lock active_patient_id strictly to the authenticated patient
        sel_pid = int(auth_user["patient_id"])
        st.session_state["active_patient_id"] = sel_pid

        patient_nav = [
            "Dashboard",
            "Neuro Monitoring",
            "Rehabilitation",
            "Brain–Body Sync",
            "Progress & History",
            "Alerts",
            "Reports",
            "Profile & Settings",
        ]
        icons = {
            "Dashboard": "🏠",
            "Neuro Monitoring": "🧠",
            "Rehabilitation": "🏃",
            "Brain–Body Sync": "🔗",
            "Progress & History": "📈",
            "Alerts": "🚨",
            "Reports": "📄",
            "Profile & Settings": "👤",
        }
        cur_p_page = st.session_state["patient_page"]
        p_idx = patient_nav.index(cur_p_page) if cur_p_page in patient_nav else 0
        chosen_p = st.radio(
            "Navigation",
            patient_nav,
            index=p_idx,
            format_func=lambda x: f"{icons[x]}  {x}",
            label_visibility="collapsed",
        )
        st.session_state["patient_page"] = chosen_p

        st.divider()
        snap = backend.get_patient_snapshot(sel_pid)
        done_cnt = sum(1 for item in snap["daily_plan"] if item["is_completed"])
        total_cnt = max(1, len(snap["daily_plan"]))
        pct_today = int(round(100 * done_cnt / total_cnt))
        mins_done = done_cnt * 10
        mins_total = total_cnt * 10
        st.markdown(
            f'<div class="ns-card" style="text-align:center;padding:12px;">'
            f'  <div class="ns-card-title" style="margin-bottom:8px;">Today\'s Session</div>'
            f'  {svg_ring_html(pct_today, size=76, stroke_color="#2563EB", subtitle="%")}'
            f'  <div class="ns-meta" style="margin-top:6px;">{mins_done} / {mins_total} min</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("▶ Continue Session", type="primary", width='stretch'):
            st.session_state["patient_page"] = "Rehabilitation"
            st.rerun()

    elif can_access_doctor_dashboard(auth_role, True):
        all_patients = backend.list_patients()
        if all_patients and "selected_patient_id" not in st.session_state:
            st.session_state["selected_patient_id"] = all_patients[0]["patient_id"]

        st.markdown(
            f'<div class="ns-card" style="padding:11px 13px;margin-bottom:8px;border-left:4px solid #0F766E;">'
            f'  <div class="ns-portal-eyebrow" style="color:#0F766E;">Doctor Portal</div>'
            f'  <div class="ns-portal-user">{auth_user.get("full_name", "Doctor")}</div>'
            f'  <div class="ns-meta">ID: <code>{auth_user.get("doctor_code", "")}</code> · {auth_user.get("specialty", "Clinician")}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.button("🚪 Logout", width="stretch", key="btn_doctor_logout", on_click=logout_user)

        st.divider()

        doctor_nav = [
            "Overview",
            "Patients",
            "Alerts",
            "Neuro Analysis",
            "Rehabilitation",
            "BBSI & Trends",
            "Recovery Trends",
            "Reports",
            "Settings",
        ]
        d_icons = {
            "Overview": "🏠",
            "Patients": "👥",
            "Alerts": "🚨",
            "Neuro Analysis": "🧠",
            "Rehabilitation": "🏃",
            "BBSI & Trends": "🔗",
            "Recovery Trends": "📈",
            "Reports": "📄",
            "Settings": "⚙️",
        }
        cur_d_page = st.session_state["doctor_page"]
        d_idx = doctor_nav.index(cur_d_page) if cur_d_page in doctor_nav else 0
        chosen_d = st.radio(
            "Doctor Navigation",
            doctor_nav,
            index=d_idx,
            format_func=lambda x: f"{d_icons[x]}  {x}",
            label_visibility="collapsed",
        )
        st.session_state["doctor_page"] = chosen_d

        st.divider()
        s_cnt = sum(1 for p in all_patients if p["status_tier"] == "Stable")
        a_cnt = sum(1 for p in all_patients if p["status_tier"] == "Attention")
        c_cnt = sum(1 for p in all_patients if p["status_tier"] == "Critical")
        st.markdown(
            f'<div class="ns-card" style="padding:12px;">'
            f'  <div class="ns-card-title">Total Patients</div>'
            f'  <div class="ns-kpi-big">{len(all_patients)}</div>'
            f'  <div class="ns-body-sm" style="margin-top:6px;">'
            f'    🟢 {s_cnt} Stable<br>🟠 {a_cnt} Attention<br>🔴 {c_cnt} Critical'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with st.expander("🔑 Gemini AI Key (Optional)"):
        key_in = st.text_input(
            "GEMINI_API_KEY",
            value=st.session_state["gemini_api_key"],
            type="password",
            help="Used only in this browser session to generate Patient & Doctor Gemini 2.5 Flash reports.",
        )
        st.session_state["gemini_api_key"] = key_in
        if key_in:
            st.success("Gemini key active")
        else:
            st.caption("Without a key, NeuroSync uses a local structured summary.")


# ------------------------------------------------------------------
# Main Content Router (Strictly Role-Guarded)
# ------------------------------------------------------------------
if can_access_patient_dashboard(auth_role, True):
    pid = int(auth_user["patient_id"])
    page = st.session_state["patient_page"]
    if page == "Dashboard":
        render_patient_dashboard(backend, pid)
    elif page == "Neuro Monitoring":
        render_patient_neuro(backend, pid)
    elif page == "Rehabilitation":
        render_patient_rehab(backend, pid)
    elif page == "Brain–Body Sync":
        render_patient_bbsi(backend, pid)
    elif page == "Progress & History":
        render_patient_progress(backend, pid)
    elif page == "Alerts":
        render_patient_alerts(backend, pid)
    elif page == "Reports":
        render_patient_reports(backend, pid)
    elif page == "Profile & Settings":
        render_patient_profile(backend, pid)
elif can_access_doctor_dashboard(auth_role, True):
    dpage = st.session_state["doctor_page"]
    if dpage == "Overview":
        render_doctor_overview(backend)
    elif dpage == "Patients":
        render_doctor_patients(backend)
    elif dpage == "Alerts":
        render_doctor_alerts(backend)
    elif dpage == "Neuro Analysis":
        render_doctor_neuro_analysis(backend)
    elif dpage == "Rehabilitation":
        render_doctor_rehab(backend)
    elif dpage in ("BBSI & Trends", "Recovery Trends"):
        render_doctor_bbsi_trends(backend)
    elif dpage == "Reports":
        render_doctor_reports(backend)
    elif dpage == "Settings":
        render_doctor_settings(backend)
else:
    st.error("Access denied: unauthorized portal session.")
    logout_user()
    st.rerun()
