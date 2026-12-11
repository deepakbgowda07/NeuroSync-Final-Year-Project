"""
frontend/doctor_views.py
========================
All Doctor / Clinician-facing views for the integrated NeuroSync dashboard,
answering "Why is the patient doing this way, and how has it changed?"
"""

from __future__ import annotations

import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.service import NeuroSyncBackend
from frontend.charts import (
    PLOTLY_FONT,
    plot_deviation_timeline,
    plot_eeg_8ch_waveform,
    plot_recovery_progress,
    render_frequency_band_bars,
    render_key_indicators_bars,
    render_pose_preview_card,
)
from frontend.eeg_components import (
    render_4state_csv_uploaders,
    render_patient_eeg_calibration_and_analysis,
    set_cached_patient_model,
)
from frontend.styles import status_badge_html, svg_ring_html
from shared.neurosync_bridge import (
    compute_patient_alerts,
    generate_ai_reports,
    get_sample_calibration_paths,
    get_system_capabilities,
    launch_live_rehab_session,
    seed_demo_data_if_empty,
)
from shared.unified_db import safe_json_loads


def _status_dot(tier: str) -> str:
    t = tier.lower()
    if t == "stable":
        return "🟢"
    if t == "attention":
        return "🟠"
    return "🔴"


def render_doctor_overview(backend: NeuroSyncBackend) -> None:
    st.markdown("## 🩺 Clinic Overview")
    st.caption("High-level status across all monitored patients: BBSI, EEG stability, alerts, and recent sessions.")

    all_patients = backend.list_patients()
    total_cnt = len(all_patients)
    stable_cnt = sum(1 for p in all_patients if p["status_tier"] == "Stable")
    attn_cnt = sum(1 for p in all_patients if p["status_tier"] == "Attention")
    crit_cnt = sum(1 for p in all_patients if p["status_tier"] == "Critical")
    avg_bbsi = sum(p["latest_bbsi"] for p in all_patients) / max(1, total_cnt)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Patients", total_cnt)
    k2.metric("Stable", stable_cnt)
    k3.metric("Needing Attention", attn_cnt + crit_cnt)
    k4.metric("Critical", crit_cnt)
    k5.metric("Avg Clinic BBSI", f"{avg_bbsi:.1f}/100")

    c1, c2 = st.columns([1.45, 1.0])
    with c1:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Patient Monitoring Roster</span></div>', unsafe_allow_html=True)
        rows = []
        for p in all_patients:
            rows.append({
                "Code": p["patient_code"],
                "Patient": p["full_name"],
                "Condition": p["condition_title"],
                "Baseline": "✅ Ready" if p.get("is_calibrated") else "⏳ Pending",
                "Status": f"{_status_dot(p['status_tier'])} {p['status_tier']}",
                "BBSI": round(p["latest_bbsi"], 1),
                "EEG Stability": round(p["latest_stability"], 1),
                "Brain State": str(p["latest_state"]).upper(),
                "Last Session": p["last_session_at"][:16],
            })
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

        sel_name = st.selectbox("Open Patient Detail", [f"{p['patient_code']} — {p['full_name']}" for p in all_patients])
        if st.button("Inspect Selected Patient →", type="primary"):
            code = sel_name.split(" — ")[0]
            match = next(p for p in all_patients if p["patient_code"] == code)
            st.session_state["selected_patient_id"] = match["patient_id"]
            st.session_state["doctor_page"] = "Patients"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Priority Clinic Alerts</span></div>', unsafe_allow_html=True)
        shown = 0
        for p in all_patients:
            for a in compute_patient_alerts(p["patient_id"], backend.db_path):
                if a["severity"] in ("Important", "Attention"):
                    st.markdown(
                        f'<div class="ns-alert-box ns-alert-{a["level_key"]}">'
                        f'  <div class="ns-alert-title">{p["full_name"]} ({p["patient_code"]}) — {a["title"]}</div>'
                        f'  <div class="ns-alert-msg">{a["message"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    shown += 1
                    if shown >= 5:
                        break
            if shown >= 5:
                break
        if shown == 0:
            st.success("All patients are currently stable.")
        st.markdown("</div>", unsafe_allow_html=True)


def render_doctor_patients(backend: NeuroSyncBackend) -> None:
    if st.session_state.pop("close_add_patient_pending", False):
        st.session_state["show_add_patient"] = False
    if "show_add_patient" not in st.session_state:
        st.session_state["show_add_patient"] = False

    flash_msg = st.session_state.pop("doctor_flash_success", None)
    if flash_msg:
        st.success(flash_msg)

    # Top bar matching Mockup 2 ("Patients" + "+ Add New Patient")
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown(
            '<div class="ns-greeting">Patients</div>'
            '<div class="ns-subgreeting">Monitor, analyze and support your patients\' recovery journey.</div>',
            unsafe_allow_html=True,
        )
    with h2:
        show_add = st.toggle("➕ Add New Patient", key="show_add_patient")

    if show_add:
        caps = get_system_capabilities()
        sample_paths = get_sample_calibration_paths()
        st.markdown('<div class="ns-card">', unsafe_allow_html=True)
        st.markdown("#### Register New Patient & Set Personal 4-State EEG Baseline")
        st.caption(
            "Step 1 collects clinical details. Step 2 uploads the patient's 4 initial EEG CSV datasets "
            "(**Normal** baseline, **Happy**, **Sad**, **Angry**) to calibrate their personalized model at registration."
        )
        fc1, fc2, fc3 = st.columns(3)
        new_name = fc1.text_input("Full Name", key="reg_full_name")
        new_age = fc2.number_input("Age", 1, 110, 48, key="reg_age")
        new_gender = fc3.selectbox("Gender", ["Male", "Female", "Other"], key="reg_gender")
        fc4, fc5, fc6 = st.columns(3)
        new_cond = fc4.text_input("Condition", "Stroke Rehabilitation", key="reg_cond")
        new_side = fc5.selectbox("Affected Side", ["Left", "Right", "Bilateral"], key="reg_side")
        new_doc = fc6.text_input("Assigned Doctor", "Dr. Priya Sharma", key="reg_doc")
        new_notes = st.text_area("Clinical Notes", key="reg_notes")

        st.markdown("##### Initial 4-State EEG Calibration Datasets (Normal, Happy, Sad, Angry)")
        use_sample_reg = False
        if caps["eeg_available"]:
            if len(sample_paths) == 4:
                use_sample_reg = st.checkbox(
                    "⚡ Use bundled sample 4-state EEG datasets (`normal`, `happy`, `sad`, `angry`) instead of uploading files",
                    value=False,
                    key="reg_use_sample",
                )
            reg_files = {} if use_sample_reg else render_4state_csv_uploaders("reg_patient")
        else:
            st.warning(f"EEG calibration libraries unavailable in current runtime: {caps['eeg_error']}")
            reg_files = {}

        all_4_uploaded = all(reg_files.get(s) is not None for s in ("normal", "happy", "sad", "angry"))
        any_uploaded = any(reg_files.get(s) is not None for s in ("normal", "happy", "sad", "angry"))
        btn_label = (
            "Register Patient & Calibrate 4-State Baseline"
            if (use_sample_reg or all_4_uploaded)
            else "Register Patient (Calibrate Later in EEG Analysis)"
        )
        if st.button(btn_label, type="primary", key="btn_reg_patient_submit"):
            if not new_name.strip():
                st.error("Patient name is required.")
            elif any_uploaded and not all_4_uploaded:
                missing = [s.upper() for s in ("normal", "happy", "sad", "angry") if reg_files.get(s) is None]
                st.error(f"Please upload all 4 EEG calibration CSVs (Normal, Happy, Sad, Angry). Missing: {', '.join(missing)}")
            else:
                pid = backend.add_patient(
                    full_name=new_name.strip(),
                    age=int(new_age),
                    gender=new_gender,
                    condition_title=new_cond,
                    affected_side=new_side,
                    assigned_doctor=new_doc,
                    notes=new_notes,
                )
                if use_sample_reg or all_4_uploaded:
                    try:
                        with st.spinner("Calibrating personal NORMAL baseline & 4-state SVM + Isolation Forest model..."):
                            if use_sample_reg:
                                recs = [(str(sample_paths[s]), s) for s in ("happy", "normal", "sad", "angry")]
                                fnames = {s: sample_paths[s].name for s in ("happy", "normal", "sad", "angry")}
                            else:
                                recs = [(io.BytesIO(reg_files[s].getvalue()), s) for s in ("happy", "normal", "sad", "angry")]
                                fnames = {s: reg_files[s].name for s in ("happy", "normal", "sad", "angry")}
                            cal_res = backend.calibrate_patient_eeg(
                                patient_id=pid,
                                recordings=recs,
                                source_filenames=fnames,
                                calibrated_by=f"Doctor ({new_doc.strip() or 'Clinician'})",
                            )
                            set_cached_patient_model(pid, cal_res["model"])
                        st.session_state["selected_patient_id"] = pid
                        st.session_state["close_add_patient_pending"] = True
                        st.session_state["doctor_flash_success"] = (
                            f"Registered {new_name.strip()} and calibrated personal 4-state EEG baseline! "
                            "You can now upload a new CSV in the EEG Analysis tab for analysis."
                        )
                        st.rerun()
                    except Exception as exc:
                        backend.delete_patient(pid)
                        st.error(f"Registration halted because 4-state calibration failed: {exc}")
                else:
                    st.session_state["selected_patient_id"] = pid
                    st.session_state["close_add_patient_pending"] = True
                    st.session_state["doctor_flash_success"] = (
                        f"Registered {new_name.strip()}! Open their EEG Analysis tab to upload the 4 calibration CSVs."
                    )
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    all_patients = backend.list_patients()

    # Split Panel: Left Patient List | Right Patient Detail (Mockup 2)
    list_col, detail_col = st.columns([1.0, 2.55])

    with list_col:
        search_q = st.text_input("🔍 Search patients...", placeholder="Name, ID, condition...", label_visibility="collapsed")
        counts = {
            "All": len(all_patients),
            "Stable": sum(1 for p in all_patients if p["status_tier"] == "Stable"),
            "Attention": sum(1 for p in all_patients if p["status_tier"] == "Attention"),
            "Critical": sum(1 for p in all_patients if p["status_tier"] == "Critical"),
        }
        filter_choice = st.radio(
            "Filter",
            ["All", "Stable", "Attention", "Critical"],
            format_func=lambda x: f"{x} ({counts[x]})",
            horizontal=True,
            label_visibility="collapsed",
        )
        filtered = backend.list_patients(status_filter=filter_choice, search=search_q)
        if not filtered:
            st.info("No matching patients.")
            return

        current_pid = st.session_state.get("selected_patient_id", filtered[0]["patient_id"])
        if current_pid not in [p["patient_id"] for p in filtered]:
            current_pid = filtered[0]["patient_id"]
            st.session_state["selected_patient_id"] = current_pid

        for p in filtered:
            is_sel = p["patient_id"] == current_pid
            border = "border:2px solid #2563EB;background:#EFF6FF;" if is_sel else "border:1px solid #E2E8F0;background:#FFFFFF;"
            cal_pill = "🧠 Baseline Ready" if p.get("is_calibrated") else "⏳ Calibration Pending"
            st.markdown(
                f'<div style="{border}border-radius:12px;padding:10px 12px;margin-bottom:6px;">'
                f'  <div style="display:flex;justify-content:space-between;align-items:center;">'
                f'    <span class="ns-portal-user" style="font-size:0.88rem;">{p["patient_code"]} · {p["full_name"]}</span>'
                f'    <span class="ns-meta" style="font-weight:700;color:#1E3A8A;">BBSI {p["latest_bbsi"]:.0f}</span>'
                f'  </div>'
                f'  <div class="ns-meta">{p["age"]} yrs · {p["condition_title"]}</div>'
                f'  <div class="ns-meta" style="display:flex;justify-content:space-between;margin-top:3px;">'
                f'    <span>{_status_dot(p["status_tier"])} {p["status_tier"]}</span>'
                f'    <span style="color:#475569;">{cal_pill}</span>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if not is_sel:
                if st.button(f"Select {p['full_name'].split()[0]}", key=f"sel_pat_{p['patient_id']}", width='stretch'):
                    st.session_state["selected_patient_id"] = p["patient_id"]
                    st.rerun()

    with detail_col:
        snap = backend.get_patient_snapshot(current_pid, days=30)
        p = snap["patient"]
        eeg = snap["latest_eeg"] or {}
        rehab = snap["latest_rehab"] or {}
        bbsi = snap["latest_bbsi"] or {"bbsi_score": 82.0, "brain_contribution": 84.0, "body_contribution": 79.0, "sync_label": "GOOD SYNCHRONIZATION"}

        # Patient Header Banner
        ph1, ph2 = st.columns([2.1, 1.1])
        with ph1:
            st.markdown(
                f'<div class="ns-card" style="margin-bottom:8px;">'
                f'  <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">'
                f'    <span class="ns-auth-card-title" style="color:#0F172A;">{p["full_name"]}</span>'
                f'    <span class="ns-body-sm" style="font-weight:600;color:#64748B;">({p["patient_code"]})</span>'
                f'    {status_badge_html(p["status_tier"] + " Recovery")}'
                f'  </div>'
                f'  <div class="ns-body-sm" style="margin-top:5px;">'
                f'    {p["age"]} yrs | {p["gender"]} | {p["condition_title"]} · Week {p["recovery_week"]}'
                f'    <br>Last session: <b>{eeg.get("recorded_at", "Today")[:16]}</b> &nbsp;|&nbsp; Next session: <b>{p["next_session_at"]}</b>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with ph2:
            b_msg, b_sch = st.columns(2)
            if b_msg.button("💬 Message", width='stretch'):
                st.session_state["show_msg_box"] = not st.session_state.get("show_msg_box", False)
            if b_sch.button("📅 Schedule", width='stretch'):
                st.session_state["show_sched_box"] = not st.session_state.get("show_sched_box", False)

        if st.session_state.get("show_msg_box"):
            with st.form("msg_form"):
                msg_txt = st.text_input("Send clinical note / message to patient")
                if st.form_submit_button("Send"):
                    if msg_txt.strip():
                        backend.add_message_or_note(current_pid, p["assigned_doctor"], msg_txt.strip())
                        st.session_state["show_msg_box"] = False
                        st.success("Message saved.")
                        st.rerun()

        if st.session_state.get("show_sched_box"):
            with st.form("sched_form"):
                sc1, sc2 = st.columns(2)
                when_txt = sc1.text_input("Date & Time", "Tomorrow, 10:30 AM")
                appt_title = sc2.text_input("Session Title", "Neuro-Rehab Assessment")
                if st.form_submit_button("Confirm Appointment"):
                    backend.add_appointment(current_pid, when_txt, appt_title, p["assigned_doctor"])
                    st.session_state["show_sched_box"] = False
                    st.success("Appointment scheduled.")
                    st.rerun()

        # 7 Tabs matching Mockup 2
        t_ov, t_eeg, t_reh, t_bbsi, t_hist, t_alrt, t_med = st.tabs([
            "Overview", "EEG Analysis", "Rehabilitation", "BBSI & Trends", "Session History", "Alerts", "Medical Info"
        ])

        with t_ov:
            # 5 KPI Cards (Mockup 2)
            m1, m2, m3, m4, m5 = st.columns(5)
            bbsi_val = float(bbsi.get("bbsi_score", 82.0))
            delta = snap["bbsi_delta"]
            with m1:
                st.markdown(
                    f'<div class="ns-kpi-card"><div class="ns-card-title">BBSI Score</div>'
                    f'<div style="display:flex;align-items:center;gap:8px;">'
                    f'{svg_ring_html(bbsi_val, size=62, stroke_color="#0EA5E9")}'
                    f'<div class="ns-meta" style="color:{"#16A34A" if delta >= 0 else "#D97706"};font-weight:700;">{"↑" if delta>=0 else "↓"} {abs(delta):.1f}%<br><span style="color:#64748B;font-weight:500;">vs last</span></div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            with m2:
                dom_state = str(eeg.get("dominant_state", "normal")).upper()
                conf_pct = float(eeg.get("state_confidence", 0.86)) * 100.0
                st.markdown(
                    f'<div class="ns-kpi-card"><div class="ns-card-title">Brain State</div>'
                    f'{status_badge_html(dom_state)}'
                    f'<div class="ns-body-sm" style="margin-top:6px;">Confidence: <b>{conf_pct:.0f}%</b></div></div>',
                    unsafe_allow_html=True,
                )
            with m3:
                est_wks = float(p["estimated_recovery_weeks"])
                est_d = float(p["recovery_estimate_delta_pct"])
                st.markdown(
                    f'<div class="ns-kpi-card"><div class="ns-card-title">Recovery Prediction</div>'
                    f'<div class="ns-kpi-big" style="font-size:1.3rem;">{est_wks:.1f} weeks</div>'
                    f'<div class="ns-meta" style="color:#16A34A;font-weight:600;margin-top:2px;">{est_d:+.0f}% estimate trend</div></div>',
                    unsafe_allow_html=True,
                )
            with m4:
                anom_s = str(eeg.get("session_anomaly_status", "STABLE"))
                pers_ep = int(eeg.get("persistent_episodes", 0))
                st.markdown(
                    f'<div class="ns-kpi-card"><div class="ns-card-title">Anomaly Status</div>'
                    f'{status_badge_html(anom_s)}'
                    f'<div class="ns-body-sm" style="margin-top:6px;">Episodes: <b>{pers_ep}</b></div></div>',
                    unsafe_allow_html=True,
                )
            with m5:
                comp_pct = float(p["compliance_percent"])
                st.markdown(
                    f'<div class="ns-kpi-card"><div class="ns-card-title">Session Compliance</div>'
                    f'<div style="display:flex;align-items:center;gap:8px;">'
                    f'{svg_ring_html(comp_pct, size=62, stroke_color="#10B981", subtitle="%")}'
                    f'<div class="ns-meta" style="color:#475569;"><b>{p["sessions_completed"]}/{p["sessions_target"]}</b><br>sessions</div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

            # Live EEG Overview + Rehabilitation Performance
            row2_l, row2_r = st.columns([1.35, 1.0])
            with row2_l:
                st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🧠 Live EEG Overview (Last Session)</span>' + status_badge_html(eeg.get("session_anomaly_status", "STABLE")) + '</div>', unsafe_allow_html=True)
                wf = safe_json_loads(eeg.get("waveform_json"), {})
                st.plotly_chart(plot_eeg_8ch_waveform(wf, height=195), width='stretch', config={"displayModeBar": False})
                render_frequency_band_bars(eeg)
                st.markdown("</div>", unsafe_allow_html=True)
            with row2_r:
                st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🏃 Rehabilitation Performance</span></div>', unsafe_allow_html=True)
                render_pose_preview_card(rehab)
                rp1, rp2 = st.columns(2)
                rp1.metric("Reps", f"{int(rehab.get('reps_completed', 12))}/{int(rehab.get('reps_target', 15))}")
                rp2.metric("Form Accuracy", f"{float(rehab.get('form_accuracy', 87)):.0f}%")
                rp3, rp4 = st.columns(2)
                rp3.metric("ROM", f"{float(rehab.get('rom_deg', 82)):.0f}°")
                rp4.metric("Posture", str(rehab.get("posture_status", "Good")))
                st.markdown("</div>", unsafe_allow_html=True)

            # Bottom row: Recovery Progress + Recent Sessions + AI Clinical Summary
            b1, b2, b3 = st.columns([1.15, 1.0, 1.0])
            with b1:
                st.markdown('<div class="ns-card"><div class="ns-card-header"><span>📈 Recovery Progress</span></div>', unsafe_allow_html=True)
                st.plotly_chart(plot_recovery_progress(snap["bbsi_history"], snap["eeg_history"], snap["rehab_history"], height=195), width='stretch', config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)
            with b2:
                st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🗓️ Recent Sessions</span></div>', unsafe_allow_html=True)
                for b in list(reversed(snap["bbsi_history"]))[:5]:
                    st.markdown(
                        f'<div class="ns-body-sm" style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #F1F5F9;">'
                        f'<span>{b["recorded_at"][:10]}</span>'
                        f'<span>{status_badge_html(b["status_tier"])}</span>'
                        f'<span><b>BBSI {float(b["bbsi_score"]):.0f}</b></span></div>',
                        unsafe_allow_html=True,
                    )
                st.markdown("</div>", unsafe_allow_html=True)
            with b3:
                st.markdown('<div class="ns-card"><div class="ns-card-header"><span>✨ AI Clinical Summary</span></div>', unsafe_allow_html=True)
                doc_ai = eeg.get("doctor_ai_report")
                if not doc_ai:
                    doc_ai = (
                        f"EEG remained predominantly <b>{str(eeg.get('dominant_state', 'normal')).lower()}</b> "
                        f"(stability {float(eeg.get('eeg_stability_score', 88)):.0f}/100). "
                        f"Movement quality is <b>{float(rehab.get('movement_quality', 87)):.0f}%</b> "
                        f"with ROM <b>{float(rehab.get('rom_deg', 82)):.0f}°</b>."
                    )
                else:
                    doc_ai = doc_ai[:260] + ("..." if len(doc_ai) > 260 else "")
                st.markdown(f'<div class="ns-body-sm" style="color:#334155;">{doc_ai}</div>', unsafe_allow_html=True)
                if st.button("Generate / Refresh AI Summary", key=f"doc_gen_ai_{current_pid}", width='stretch'):
                    _, _, mode = generate_ai_reports(
                        patient_id=current_pid,
                        eeg_session=eeg,
                        rehab_session=rehab,
                        bbsi=bbsi,
                        gemini_api_key=st.session_state.get("gemini_api_key", ""),
                        db_path=backend.db_path,
                    )
                    st.success(f"Updated via {mode}")
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

        with t_eeg:
            st.markdown("#### EEG Calibration, CSV Upload & Technical Analysis")
            render_patient_eeg_calibration_and_analysis(
                backend,
                current_pid,
                actor_label=f"Doctor ({p['assigned_doctor']})",
                key_prefix="doc_tab",
            )
            wf = safe_json_loads(eeg.get("waveform_json"), {})
            st.plotly_chart(plot_eeg_8ch_waveform(wf, height=280), width='stretch')
            ec1, ec2 = st.columns(2)
            with ec1:
                st.markdown("**SVM State Probabilities**")
                st.write({
                    "Normal": round(float(eeg.get("prob_normal", 0.86)), 3),
                    "Happy": round(float(eeg.get("prob_happy", 0.06)), 3),
                    "Sad": round(float(eeg.get("prob_sad", 0.04)), 3),
                    "Angry": round(float(eeg.get("prob_angry", 0.04)), 3),
                })
                render_frequency_band_bars(eeg)
            with ec2:
                st.markdown("**Functional Indicators & Deviation**")
                render_key_indicators_bars(eeg)
                st.write(f"Persistent deviation: `{float(eeg.get('persistent_percent', 0)):.1f}%` · Peak score: `{float(eeg.get('anomaly_score_peak', 0.45)):.3f}`")
            win_recs = safe_json_loads(eeg.get("window_results_json"), [])
            st.plotly_chart(plot_deviation_timeline(win_recs, height=220), width='stretch')

        with t_reh:
            st.markdown("#### Rehabilitation Performance & Plan")
            rc1, rc2 = st.columns(2)
            with rc1:
                render_pose_preview_card(rehab)
                if st.button("▶ Launch Live Camera Assessment for Patient", width='stretch'):
                    ok, msg = launch_live_rehab_session(p.get("cv_patient_id"))
                    st.info(msg if ok else msg)
            with rc2:
                st.write(f"**Current Exercise:** {rehab.get('exercise_name', 'Shoulder Flexion')}")
                st.write(f"**Reps:** {rehab.get('reps_completed', 12)} / {rehab.get('reps_target', 15)}")
                st.write(f"**Movement Quality:** {rehab.get('movement_quality', 87)}%")
                st.write(f"**ROM:** {rehab.get('rom_deg', 82)}°")
                st.write(f"**Compensations:** {rehab.get('compensation_count', 0)}")
                st.info(rehab.get("feedback_summary", ""))

            with st.form("doc_assign_plan"):
                ex_add = st.selectbox("Add Exercise to Patient Daily Plan", ["Shoulder Flexion", "Shoulder Abduction", "Elbow Flexion", "Elbow Extension", "Hand-to-Mouth Reach", "Hand-to-Head Reach"])
                tgt_add = st.text_input("Target Reps/Duration", "0 / 15 reps")
                if st.form_submit_button("Assign to Today's Plan"):
                    backend.add_plan_item(current_pid, ex_add, "rehab", tgt_add)
                    st.success(f"Assigned {ex_add} to {p['full_name']}.")
                    st.rerun()

        with t_bbsi:
            st.markdown("#### BBSI & Brain–Body Trajectory")
            st.plotly_chart(plot_recovery_progress(snap["bbsi_history"], snap["eeg_history"], snap["rehab_history"], height=280), width='stretch')
            st.info(bbsi.get("interpretation", ""))

        with t_hist:
            st.markdown("#### Session History")
            hist_rows = []
            for e, r, b in zip(reversed(snap["eeg_history"]), reversed(snap["rehab_history"]), reversed(snap["bbsi_history"])):
                hist_rows.append({
                    "Date": b["recorded_at"],
                    "BBSI": b["bbsi_score"],
                    "EEG State": str(e["dominant_state"]).upper(),
                    "EEG Stability": e["eeg_stability_score"],
                    "Deviation": e["session_anomaly_status"],
                    "Exercise": r["exercise_name"],
                    "Quality %": r["movement_quality"],
                    "ROM (°)": r["rom_deg"],
                })
            st.dataframe(pd.DataFrame(hist_rows), width='stretch', hide_index=True)

        with t_alrt:
            st.markdown("#### Patient Alerts")
            for a in snap["alerts"]:
                st.markdown(
                    f'<div class="ns-alert-box ns-alert-{a["level_key"]}">'
                    f'<div class="ns-alert-title">{a["severity"]} — {a["title"]}</div>'
                    f'<div class="ns-alert-msg">{a["message"]}</div></div>',
                    unsafe_allow_html=True,
                )

        with t_med:
            st.markdown("#### Medical Info, Appointments & Notes")
            st.write(f"- **Patient Code:** {p['patient_code']}")
            st.write(f"- **Age / Gender:** {p['age']} / {p['gender']}")
            st.write(f"- **Diagnosis / Program:** {p['condition_title']} (Affected side: {p['affected_side']})")
            st.write(f"- **Recovery Week:** {p['recovery_week']}")
            st.write(f"- **Devices:** {p['eeg_device']} | {p['camera_device']}")
            st.write(f"- **Sharing Consent:** {'Enabled' if p['share_with_doctor'] else 'Restricted'}")
            if snap["messages"]:
                st.markdown("**Recent Clinical Messages**")
                for m in snap["messages"]:
                    st.write(f"- *{m['created_at']}* **{m['sender']}**: {m['body']}")


def render_doctor_alerts(backend: NeuroSyncBackend) -> None:
    st.markdown("## 🚨 Clinic-Wide Alerts & Triage")
    all_patients = backend.list_patients()
    for p in all_patients:
        alerts = compute_patient_alerts(p["patient_id"], backend.db_path)
        non_normal = [a for a in alerts if a["severity"] != "Normal"]
        if non_normal:
            st.markdown(f"### {p['full_name']} ({p['patient_code']}) — {p['condition_title']}")
            for a in non_normal:
                st.markdown(
                    f'<div class="ns-alert-box ns-alert-{a["level_key"]}">'
                    f'<b>{a["severity"]} ({a["category"]})</b>: {a["title"]} — {a["message"]}</div>',
                    unsafe_allow_html=True,
                )


def render_doctor_neuro_analysis(backend: NeuroSyncBackend) -> None:
    st.markdown("## 🧠 Doctor EEG Calibration & Technical Analysis")
    all_patients = backend.list_patients()
    pid = st.session_state.get("selected_patient_id", all_patients[0]["patient_id"])
    sel = st.selectbox("Select Patient", [p["patient_id"] for p in all_patients], index=next((i for i, p in enumerate(all_patients) if p["patient_id"] == pid), 0), format_func=lambda i: next(f"{p['patient_code']} — {p['full_name']}" for p in all_patients if p["patient_id"] == i))
    st.session_state["selected_patient_id"] = sel
    snap = backend.get_patient_snapshot(sel)
    patient = snap["patient"]
    render_patient_eeg_calibration_and_analysis(
        backend,
        sel,
        actor_label=f"Doctor ({patient['assigned_doctor']})",
        key_prefix="doc_nav",
    )
    eeg = snap["latest_eeg"] or {}
    wf = safe_json_loads(eeg.get("waveform_json"), {})
    st.plotly_chart(plot_eeg_8ch_waveform(wf, height=300), width='stretch')
    c1, c2 = st.columns(2)
    with c1:
        render_frequency_band_bars(eeg)
    with c2:
        render_key_indicators_bars(eeg)
    st.plotly_chart(plot_deviation_timeline(safe_json_loads(eeg.get("window_results_json"), []), height=250), width='stretch')


def render_doctor_rehab(backend: NeuroSyncBackend) -> None:
    from frontend.patient_views import render_patient_rehab
    all_patients = backend.list_patients()
    pid = st.session_state.get("selected_patient_id", all_patients[0]["patient_id"])
    sel = st.selectbox("Patient for Rehabilitation Review", [p["patient_id"] for p in all_patients], index=next((i for i, p in enumerate(all_patients) if p["patient_id"] == pid), 0), format_func=lambda i: next(f"{p['patient_code']} — {p['full_name']}" for p in all_patients if p["patient_id"] == i))
    st.session_state["selected_patient_id"] = sel
    render_patient_rehab(backend, sel)


def render_doctor_bbsi_trends(backend: NeuroSyncBackend) -> None:
    st.markdown("## 🔗 Clinic BBSI & Recovery Trends")
    all_patients = backend.list_patients()
    fig = go.Figure()
    for p in all_patients:
        snap = backend.get_patient_snapshot(p["patient_id"])
        hist = snap["bbsi_history"]
        if hist:
            fig.add_trace(go.Scatter(
                x=[r["recorded_at"][:10] for r in hist],
                y=[r["bbsi_score"] for r in hist],
                name=f"{p['patient_code']} ({p['full_name'].split()[0]})",
                mode="lines+markers",
            ))
    fig.update_layout(height=360, yaxis=dict(range=[0, 105], title="BBSI Score"), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=PLOTLY_FONT)
    st.plotly_chart(fig, width='stretch')


def render_doctor_reports(backend: NeuroSyncBackend) -> None:
    from frontend.patient_views import render_patient_reports
    all_patients = backend.list_patients()
    pid = st.session_state.get("selected_patient_id", all_patients[0]["patient_id"])
    sel = st.selectbox("Select Patient for Clinical Report", [p["patient_id"] for p in all_patients], index=next((i for i, p in enumerate(all_patients) if p["patient_id"] == pid), 0), format_func=lambda i: next(f"{p['patient_code']} — {p['full_name']}" for p in all_patients if p["patient_id"] == i))
    st.session_state["selected_patient_id"] = sel
    render_patient_reports(backend, sel)


def render_doctor_settings(backend: NeuroSyncBackend) -> None:
    st.markdown("## ⚙️ Platform Settings & Access Control")
    st.info("Manage controlled doctor registration invite codes, account security, database path, or demo clinic data.")

    auth_user = st.session_state.get("auth_user") or {}

    st.markdown("### 🛡️ Controlled Doctor Registration — Invite Codes")
    st.caption(
        "New doctors can only register with a valid clinic authorization code generated below. "
        "You may optionally restrict an invite code to a specific clinician email."
    )
    with st.form("doctor_invite_create_form"):
        ic1, ic2, ic3 = st.columns([2, 1, 1])
        intended_email = ic1.text_input("Intended Clinician Email (Optional)", placeholder="new.doctor@neurosync.local")
        max_uses = ic2.number_input("Max Uses", min_value=1, max_value=25, value=1)
        valid_days = ic3.number_input("Valid Days", min_value=1, max_value=90, value=7)
        gen_btn = st.form_submit_button("Generate Clinic Invite Code", type="primary")

    if gen_btn:
        try:
            issued_by = f"{auth_user.get('full_name', 'Doctor')} ({auth_user.get('doctor_code', '')})".strip()
            created_inv = backend.create_doctor_invite_code(
                issued_by=issued_by,
                intended_email=intended_email,
                max_uses=int(max_uses),
                valid_days=int(valid_days),
            )
            st.success(
                f"Invite Code Generated: `{created_inv['code']}` "
                f"(Expires: {created_inv['expires_at']}, Max Uses: {created_inv['max_uses']}). "
                "Copy and share this code securely—plaintext codes are shown only once."
            )
        except ValueError as exc:
            st.error(str(exc))

    invites = backend.list_doctor_invite_codes()
    if invites:
        inv_rows = [
            {
                "ID": inv["invite_id"],
                "Code Hint": inv["code_hint"],
                "Issued By": inv["issued_by"],
                "Restricted Email": inv["intended_email"] or "Any",
                "Uses": f"{inv['uses_count']} / {inv['max_uses']}",
                "Status": "Active" if inv["is_active"] else "Inactive",
                "Expires": inv["expires_at"],
            }
            for inv in invites
        ]
        st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True)

        active_ids = [inv["invite_id"] for inv in invites if inv["is_active"]]
        if active_ids:
            rc1, rc2 = st.columns([2, 1])
            revoke_id = rc1.selectbox(
                "Revoke Active Invite Code",
                active_ids,
                format_func=lambda i: next(f"#{x['invite_id']} ({x['code_hint']})" for x in invites if x["invite_id"] == i),
            )
            if rc2.button("Revoke Selected Code"):
                backend.revoke_doctor_invite_code(int(revoke_id))
                st.success(f"Invite code #{revoke_id} revoked.")
                st.rerun()

    if auth_user.get("doctor_id"):
        st.divider()
        st.markdown("### 🔐 Change Doctor Password")
        with st.form("doctor_change_pw_form"):
            cur_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password (min 8 chars)", type="password")
            conf_pw = st.text_input("Confirm New Password", type="password")
            if st.form_submit_button("Update Password"):
                if new_pw != conf_pw:
                    st.error("New passwords do not match.")
                else:
                    try:
                        backend.change_password("doctor", int(auth_user["doctor_id"]), cur_pw, new_pw)
                        st.success("Doctor password updated successfully.")
                    except ValueError as exc:
                        st.error(str(exc))

    st.divider()
    st.write(f"**Unified SQLite Database:** `{backend.db_path}`")
    if st.button("🔄 Reset & Re-Seed Demo Clinic Data"):
        seed_demo_data_if_empty(backend.db_path, force=True)
        st.success("Demo clinic data re-seeded cleanly!")
        st.rerun()
