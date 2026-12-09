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
all_patients = backend.list_patients()

# Session defaults
if "role_mode" not in st.session_state:
    st.session_state["role_mode"] = "Patient"
if "patient_page" not in st.session_state:
    st.session_state["patient_page"] = "Dashboard"
if "doctor_page" not in st.session_state:
    st.session_state["doctor_page"] = "Patients"
if "active_patient_id" not in st.session_state:
    # Default Patient view to Deepak Verma if present, matching mockup
    deepak = next((p for p in all_patients if "deepak" in p["full_name"].lower()), all_patients[0])
    st.session_state["active_patient_id"] = deepak["patient_id"]
if "selected_patient_id" not in st.session_state:
    st.session_state["selected_patient_id"] = all_patients[0]["patient_id"]
if "gemini_api_key" not in st.session_state:
    st.session_state["gemini_api_key"] = os.getenv("GEMINI_API_KEY", "")


# ------------------------------------------------------------------
# Sidebar Brand, Role Switcher, Navigation & Summary Widget
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="padding:4px 0 10px 0;">'
        '  <div style="font-size:1.35rem;font-weight:800;color:#1E3A8A;">🧠 NeuroSync</div>'
        '  <div style="font-size:0.75rem;color:#64748B;">Brain · Body · Better Tomorrow</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    role = st.radio(
        "Portal View",
        ["Patient", "Doctor"],
        index=0 if st.session_state["role_mode"] == "Patient" else 1,
        horizontal=True,
        format_func=lambda r: "🧑 Patient" if r == "Patient" else "🩺 Doctor",
    )
    st.session_state["role_mode"] = role

    st.divider()

    if role == "Patient":
        pid_list = [p["patient_id"] for p in all_patients]
        cur_pid = st.session_state["active_patient_id"]
        idx = pid_list.index(cur_pid) if cur_pid in pid_list else 0
        sel_pid = st.selectbox(
            "Logged-in Patient",
            pid_list,
            index=idx,
            format_func=lambda i: next(f"{p['full_name']} ({p['patient_code']})" for p in all_patients if p["patient_id"] == i),
        )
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
        # Today's Session Card (matching Mockup 1)
        snap = backend.get_patient_snapshot(sel_pid)
        done_cnt = sum(1 for item in snap["daily_plan"] if item["is_completed"])
        total_cnt = max(1, len(snap["daily_plan"]))
        pct_today = int(round(100 * done_cnt / total_cnt))
        mins_done = done_cnt * 10
        mins_total = total_cnt * 10
        st.markdown(
            f'<div class="ns-card" style="text-align:center;padding:12px;">'
            f'  <div style="font-size:0.82rem;font-weight:700;color:#334155;margin-bottom:6px;">Today\'s Session</div>'
            f'  {svg_ring_html(pct_today, size=76, stroke_color="#2563EB", subtitle="%")}'
            f'  <div style="font-size:0.78rem;color:#64748B;margin-top:4px;">{mins_done} / {mins_total} min</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("▶ Continue Session", type="primary", width='stretch'):
            st.session_state["patient_page"] = "Rehabilitation"
            st.rerun()

    else:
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
        d_idx = doctor_nav.index(cur_d_page) if cur_d_page in doctor_nav else 1
        chosen_d = st.radio(
            "Doctor Navigation",
            doctor_nav,
            index=d_idx,
            format_func=lambda x: f"{d_icons[x]}  {x}",
            label_visibility="collapsed",
        )
        st.session_state["doctor_page"] = chosen_d

        st.divider()
        # Total Patients card (matching Mockup 2)
        s_cnt = sum(1 for p in all_patients if p["status_tier"] == "Stable")
        a_cnt = sum(1 for p in all_patients if p["status_tier"] == "Attention")
        c_cnt = sum(1 for p in all_patients if p["status_tier"] == "Critical")
        st.markdown(
            f'<div class="ns-card" style="padding:12px;">'
            f'  <div style="font-size:0.8rem;color:#64748B;font-weight:600;">Total Patients</div>'
            f'  <div style="font-size:1.7rem;font-weight:800;color:#0F172A;">{len(all_patients)}</div>'
            f'  <div style="font-size:0.8rem;margin-top:4px;">'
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
# Main Content Router
# ------------------------------------------------------------------
if st.session_state["role_mode"] == "Patient":
    pid = st.session_state["active_patient_id"]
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
else:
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
