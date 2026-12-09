"""
frontend/patient_views.py
=========================
All Patient-facing views for the integrated NeuroSync dashboard,
answering "How am I doing?" in simple, visual, reassuring, actionable terms.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.service import NeuroSyncBackend
from frontend.charts import (
    plot_deviation_timeline,
    plot_eeg_8ch_waveform,
    plot_recovery_progress,
    render_frequency_band_bars,
    render_key_indicators_bars,
    render_pose_preview_card,
)
from frontend.styles import status_badge_html, svg_ring_html
from shared.neurosync_bridge import (
    analyze_eeg_for_patient,
    analyze_uploaded_rehab_video,
    generate_ai_reports,
    get_sample_calibration_paths,
    get_system_capabilities,
    launch_live_rehab_session,
    record_rehab_session,
    train_personal_eeg_model,
)
from shared.unified_db import safe_json_loads


def _nav_to(page_name: str) -> None:
    st.session_state["patient_page"] = page_name
    st.rerun()


def render_patient_dashboard(backend: NeuroSyncBackend, patient_id: int) -> None:
    snap = backend.get_patient_snapshot(patient_id, days=30)
    p = snap["patient"]
    eeg = snap["latest_eeg"] or {}
    rehab = snap["latest_rehab"] or {}
    bbsi = snap["latest_bbsi"] or {"bbsi_score": 82.0, "brain_contribution": 84.0, "body_contribution": 79.0, "sync_label": "GOOD SYNCHRONIZATION"}

    first_name = p["full_name"].split()[0]
    today_str = datetime.now().strftime("%a, %d %b %Y · %I:%M %p")

    # Greeting header
    h1, h2 = st.columns([3, 1.2])
    with h1:
        st.markdown(
            f'<div class="ns-greeting">Good Morning, {first_name} 👋</div>'
            f'<div class="ns-subgreeting">Stay consistent. Here is how your brain and body are recovering today.</div>',
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            f'<div style="text-align:right;padding-top:8px;color:#64748B;font-size:0.86rem;">'
            f'📅 {today_str}<br><b>{p["patient_code"]}</b> · {p["assigned_doctor"]}</div>',
            unsafe_allow_html=True,
        )

    # Top 4 KPI Cards (matching Mockup 1 & PDF Section 2)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        tier = p.get("status_tier", "Stable")
        st.markdown(
            f'<div class="ns-kpi-card">'
            f'<div class="ns-card-title">Recovery Status</div>'
            f'<div style="margin:6px 0;">{status_badge_html(tier.upper())}</div>'
            f'<div style="font-size:0.82rem;color:#475569;">Week {p["recovery_week"]} · Compliance {p["compliance_percent"]:.0f}%</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k2:
        dom_state = str(eeg.get("dominant_state", "normal")).upper()
        conf_pct = float(eeg.get("state_confidence", 0.86)) * 100.0
        st.markdown(
            f'<div class="ns-kpi-card">'
            f'<div class="ns-card-title">Current Brain State</div>'
            f'<div style="margin:6px 0;">{status_badge_html(dom_state)}</div>'
            f'<div style="font-size:0.82rem;color:#475569;">Confidence: <b>{conf_pct:.0f}%</b> · Stability {float(eeg.get("eeg_stability_score", 88)):.0f}/100</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k3:
        bbsi_val = float(bbsi.get("bbsi_score", 82.0))
        delta = snap["bbsi_delta"]
        delta_txt = f"↑ +{delta:.1f}%" if delta >= 0 else f"↓ {delta:.1f}%"
        delta_col = "#16A34A" if delta >= 0 else "#D97706"
        st.markdown(
            f'<div class="ns-kpi-card" style="display:flex;align-items:center;justify-content:space-between;">'
            f'  <div>'
            f'    <div class="ns-card-title">Brain–Body Sync (BBSI)</div>'
            f'    <div style="font-size:0.82rem;color:{delta_col};font-weight:700;">{delta_txt} from last session</div>'
            f'    <div style="font-size:0.76rem;color:#64748B;">{bbsi.get("sync_label", "GOOD SYNCHRONIZATION")}</div>'
            f'  </div>'
            f'  {svg_ring_html(bbsi_val, size=74, stroke_color="#2563EB")}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k4:
        anom_status = str(eeg.get("session_anomaly_status", "STABLE"))
        pers_ep = int(eeg.get("persistent_episodes", 0))
        sub_anom = "No persistent deviations" if pers_ep == 0 else f"{pers_ep} persistent episode(s)"
        st.markdown(
            f'<div class="ns-kpi-card">'
            f'<div class="ns-card-title">Anomaly Status</div>'
            f'<div style="margin:6px 0;">{status_badge_html(anom_status)}</div>'
            f'<div style="font-size:0.82rem;color:#475569;">{sub_anom}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Main 2-column Dashboard Grid: Left (EEG + Rehab + BBSI + Trends) | Right (AI Assistant + Alerts + Plan)
    left_col, right_col = st.columns([2.15, 1.0])

    with left_col:
        # Row 1: Live EEG Monitoring + Rehabilitation Monitoring
        c_eeg, c_rehab = st.columns([1.25, 1.0])
        with c_eeg:
            st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🧠 Live EEG Monitoring</span>' + status_badge_html("Live Ready") + '</div>', unsafe_allow_html=True)
            wf = safe_json_loads(eeg.get("waveform_json"), {})
            st.plotly_chart(plot_eeg_8ch_waveform(wf, height=195), width='stretch', config={"displayModeBar": False})
            render_frequency_band_bars(eeg)
            sq = eeg.get("signal_quality", "Good")
            cog = float(eeg.get("cognitive_load_score", 52.0))
            cog_lvl = "Low" if cog < 35 else ("Moderate" if cog < 65 else "High")
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-top:6px;">'
                f'<span>Signal Quality: <b>{sq}</b></span>'
                f'<span>Cognitive Load: <b>{cog_lvl} ({cog:.0f})</b></span></div>',
                unsafe_allow_html=True,
            )
            if st.button("View Detailed EEG Analysis →", key="btn_home_eeg", width='stretch'):
                _nav_to("Neuro Monitoring")
            st.markdown("</div>", unsafe_allow_html=True)

        with c_rehab:
            st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🏃 Rehabilitation Monitoring</span>' + status_badge_html(rehab.get("posture_status", "Good")) + '</div>', unsafe_allow_html=True)
            render_pose_preview_card(rehab)
            r1, r2 = st.columns(2)
            r1.metric("Repetitions", f"{int(rehab.get('reps_completed', 12))} / {int(rehab.get('reps_target', 15))}")
            r2.metric("Form Accuracy", f"{float(rehab.get('form_accuracy', 87)):.0f}%")
            r3, r4 = st.columns(2)
            r3.metric("Range of Motion", f"{float(rehab.get('rom_deg', 82)):.0f}°")
            r4.metric("Posture", str(rehab.get("posture_status", "Good")))
            if st.button("View Exercise Details →", key="btn_home_rehab", width='stretch'):
                _nav_to("Rehabilitation")
            st.markdown("</div>", unsafe_allow_html=True)

        # Row 2: Brain-Body Synchronization Summary Card
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🔗 Brain–Body Synchronization</span>' + status_badge_html(bbsi.get("sync_label", "GOOD SYNCHRONIZATION")) + '</div>', unsafe_allow_html=True)
        bc1, bc2, bc3 = st.columns([1.0, 0.9, 1.3])
        with bc1:
            brain_c = float(bbsi.get("brain_contribution", 84.0))
            body_c = float(bbsi.get("body_contribution", 79.0))
            st.markdown(
                f'<div style="padding-top:6px;">'
                f'<div class="ns-bar-row"><span class="ns-bar-label">Brain Activity</span><div class="ns-bar-track"><div class="ns-bar-fill" style="width:{brain_c:.0f}%;background:#2563EB;"></div></div><span class="ns-bar-val">{brain_c:.0f}</span></div>'
                f'<div class="ns-bar-row"><span class="ns-bar-label">Movement Quality</span><div class="ns-bar-track"><div class="ns-bar-fill" style="width:{body_c:.0f}%;background:#0D9488;"></div></div><span class="ns-bar-val">{body_c:.0f}</span></div>'
                f'<p style="font-size:0.82rem;color:#475569;margin-top:8px;">{bbsi.get("interpretation", "Brain activity and physical movement are aligned.")}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with bc2:
            st.markdown(
                f'<div style="text-align:center;">{svg_ring_html(bbsi_val, size=104, stroke_color="#10B981")}'
                f'<div style="font-size:0.75rem;font-weight:700;color:#059669;margin-top:4px;">{bbsi.get("sync_label", "GOOD SYNCHRONIZATION")}</div></div>',
                unsafe_allow_html=True,
            )
        with bc3:
            st.markdown("<div style='font-size:0.85rem;font-weight:700;margin-bottom:6px;'>Key Indicators</div>", unsafe_allow_html=True)
            render_key_indicators_bars(eeg)
        st.markdown("</div>", unsafe_allow_html=True)

        # Row 3: Recovery Progress & Recent Sessions
        rp1, rp2 = st.columns([1.35, 1.0])
        with rp1:
            st.markdown('<div class="ns-card"><div class="ns-card-header"><span>📈 Recovery Progress</span></div>', unsafe_allow_html=True)
            st.plotly_chart(
                plot_recovery_progress(snap["bbsi_history"], snap["eeg_history"], snap["rehab_history"], height=205),
                width='stretch',
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with rp2:
            st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🗓️ Recent Sessions</span></div>', unsafe_allow_html=True)
            for row in list(reversed(snap["bbsi_history"]))[:4]:
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;padding:6px 0;border-bottom:1px solid #F1F5F9;font-size:0.83rem;">'
                    f'  <span><b>{row["recorded_at"][:10]}</b></span>'
                    f'  <span>{status_badge_html(row["status_tier"])}</span>'
                    f'  <span><b>BBSI {float(row["bbsi_score"]):.0f}</b></span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            if st.button("View Report & History →", key="btn_home_report", width='stretch'):
                _nav_to("Reports")
            st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        # AI Health Assistant
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>✨ AI Health Assistant</span></div>', unsafe_allow_html=True)
        ai_txt = eeg.get("patient_ai_report")
        if not ai_txt:
            ai_txt = (
                f"Your brain activity stayed mostly <b>{str(eeg.get('dominant_state', 'normal')).lower()}</b> "
                f"with <b>{float(eeg.get('eeg_stability_score', 88)):.0f}/100</b> stability. "
                f"Movement quality during <b>{rehab.get('exercise_name', 'Shoulder Flexion')}</b> reached "
                f"<b>{float(rehab.get('movement_quality', 87)):.0f}%</b>. Keep following your rehab plan!"
            )
        else:
            ai_txt = ai_txt[:260] + ("..." if len(ai_txt) > 260 else "")
        st.markdown(f'<div style="font-size:0.86rem;color:#334155;line-height:1.45;">{ai_txt}</div>', unsafe_allow_html=True)
        if st.button("View Full AI Summary →", key="btn_home_ai", width='stretch'):
            _nav_to("Reports")
        st.markdown("</div>", unsafe_allow_html=True)

        # Alerts & Notifications (max 2 prioritized on home screen per PDF Section 2)
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🔔 Alerts & Notifications</span></div>', unsafe_allow_html=True)
        for alert in snap["alerts"][:2]:
            st.markdown(
                f'<div class="ns-alert-box ns-alert-{alert["level_key"]}">'
                f'  <div style="font-weight:700;font-size:0.85rem;">{alert["title"]}</div>'
                f'  <div style="font-size:0.8rem;color:#475569;">{alert["message"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        if st.button("View All Alerts →", key="btn_home_alerts", width='stretch'):
            _nav_to("Alerts")
        st.markdown("</div>", unsafe_allow_html=True)

        # Today's Plan
        done_cnt = sum(1 for item in snap["daily_plan"] if item["is_completed"])
        total_cnt = max(1, len(snap["daily_plan"]))
        pct_done = int(round(100 * done_cnt / total_cnt))
        st.markdown(f'<div class="ns-card"><div class="ns-card-header"><span>📋 Today\'s Plan</span>{status_badge_html(f"{pct_done}%")}</div>', unsafe_allow_html=True)
        for item in snap["daily_plan"]:
            checked = st.checkbox(
                f"{item['title']}  ({item['progress_text']})",
                value=bool(item["is_completed"]),
                key=f"plan_chk_{patient_id}_{item['item_id']}",
            )
            if checked != bool(item["is_completed"]):
                backend.toggle_plan_item(item["item_id"], checked)
                st.rerun()
        if st.button("View Full Rehab Plan →", key="btn_home_plan", width='stretch'):
            _nav_to("Rehabilitation")
        st.markdown("</div>", unsafe_allow_html=True)


def render_patient_neuro(backend: NeuroSyncBackend, patient_id: int) -> None:
    st.markdown("## 🧠 Neuro Monitoring & Personal Calibration")
    snap = backend.get_patient_snapshot(patient_id)
    eeg = snap["latest_eeg"] or {}
    caps = get_system_capabilities()

    # Personal Calibration Wizard (PDF Section 12: Step 1/4 Normal -> Happy -> Sad -> Angry -> Baseline Ready)
    with st.expander("🎯 Personal EEG Calibration Wizard (Normal → Happy → Sad → Angry)", expanded=st.session_state.get("personal_model") is None):
        if st.session_state.get("personal_model") is not None:
            st.success("Personal EEG baseline & classifier are calibrated and ready for analysis!")
        else:
            st.info("Step-by-step flow: **Step 1/4 Normal → Step 2/4 Happy → Step 3/4 Sad → Step 4/4 Angry → Baseline Ready**.")

        if not caps["eeg_available"]:
            st.warning(f"EEG signal libraries (`scipy`, `scikit-learn`, `pandas`) are not active in this Python runtime: {caps['eeg_error']}")
        else:
            sample_paths = get_sample_calibration_paths()
            c_left, c_right = st.columns([1.4, 1.0])
            with c_left:
                f_norm = st.file_uploader("Step 1/4 — NORMAL baseline EEG CSV", type=["csv"], key="cal_norm")
                f_hap = st.file_uploader("Step 2/4 — HAPPY EEG CSV", type=["csv"], key="cal_hap")
                f_sad = st.file_uploader("Step 3/4 — SAD EEG CSV", type=["csv"], key="cal_sad")
                f_ang = st.file_uploader("Step 4/4 — ANGRY EEG CSV", type=["csv"], key="cal_ang")
                self_confirm = st.checkbox("I confirm these recordings represent each calibration state accurately.", value=True)
                if st.button("Build Personal Baseline & Train Model", type="primary", width='stretch'):
                    if not (f_norm and f_hap and f_sad and f_ang):
                        st.error("Please upload all 4 calibration CSV files, or click the sample button on the right.")
                    elif not self_confirm:
                        st.warning("Please confirm the calibration state self-check.")
                    else:
                        with st.spinner("Extracting 26 EEG features & training RBF SVM + Isolation Forest..."):
                            recs = [
                                (io.BytesIO(f_hap.getvalue()), "happy"),
                                (io.BytesIO(f_norm.getvalue()), "normal"),
                                (io.BytesIO(f_sad.getvalue()), "sad"),
                                (io.BytesIO(f_ang.getvalue()), "angry"),
                            ]
                            cal_df, model = train_personal_eeg_model(recs)
                            st.session_state["personal_model"] = model
                            st.session_state["calibration_df"] = cal_df
                        st.success("Baseline Ready! Personal EEG model calibrated.")
                        st.rerun()

            with c_right:
                st.markdown("**Quick Test With Bundled Sample EEG Data**")
                st.caption("Uses the 4 recordings included in `neurotechnology/data/` (`normal.csv`, `happy(1).csv`, `sad(1).csv`, `angry(1).csv`).")
                if len(sample_paths) == 4:
                    if st.button("⚡ Calibrate Using Bundled Sample Data", width='stretch'):
                        with st.spinner("Calibrating personal model from bundled samples..."):
                            recs = [(str(sample_paths[s]), s) for s in ("happy", "normal", "sad", "angry")]
                            cal_df, model = train_personal_eeg_model(recs)
                            st.session_state["personal_model"] = model
                            st.session_state["calibration_df"] = cal_df
                        st.success("Baseline Ready! Trained on bundled sample EEG recordings.")
                        st.rerun()
                else:
                    st.info("Sample CSVs not found in `neurotechnology/data/`.")

    # Analyze New EEG Recording
    st.markdown('<div class="ns-card"><div class="ns-card-header"><span>📡 Analyze New EEG Recording</span></div>', unsafe_allow_html=True)
    ac1, ac2 = st.columns([2, 1])
    with ac1:
        test_csv = st.file_uploader("Upload an unlabeled EEG CSV (`time,ch1..ch8`)", type=["csv"], key="pat_test_eeg")
    with ac2:
        sample_paths = get_sample_calibration_paths()
        sample_choice = st.selectbox("Or test with bundled sample", ["None"] + [f"{k} ({v.name})" for k, v in sample_paths.items()])
        if st.button("Run EEG Analysis & Update BBSI", type="primary", width='stretch'):
            if st.session_state.get("personal_model") is None:
                st.error("Complete Personal EEG Calibration above first!")
            elif test_csv is None and sample_choice == "None":
                st.error("Upload an EEG CSV or choose a bundled sample.")
            else:
                with st.spinner("Running NeuroSync EEG preprocessing, SVM & Isolation Forest..."):
                    src = io.BytesIO(test_csv.getvalue()) if test_csv is not None else str(sample_paths[sample_choice.split(" ")[0]])
                    fname = test_csv.name if test_csv is not None else sample_choice
                    out = analyze_eeg_for_patient(
                        file_source=src,
                        personal_model=st.session_state["personal_model"],
                        patient_id=patient_id,
                        source_filename=fname,
                        db_path=backend.db_path,
                    )
                    st.session_state["latest_eeg_df"] = out["result_df"]
                st.success(f"Analysis saved! Updated BBSI: {out['bbsi'].bbsi_score:.1f}/100")
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # Tabs per PDF Section 3 & Section 14 (Overview | EEG Waves | Frequency Bands | Advanced)
    tab_ov, tab_wav, tab_bands, tab_adv = st.tabs(["Overview", "EEG Waves", "Frequency Bands", "Advanced"])

    with tab_ov:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Brain State", str(eeg.get("dominant_state", "normal")).upper())
        m2.metric("Confidence", f"{float(eeg.get('state_confidence', 0.86))*100:.1f}%")
        m3.metric("Signal Quality", str(eeg.get("signal_quality", "Good")))
        m4.metric("Deviation Status", str(eeg.get("session_anomaly_status", "STABLE")))

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Functional Indicators</span></div>', unsafe_allow_html=True)
            render_key_indicators_bars(eeg)
            st.markdown("</div>", unsafe_allow_html=True)
        with col_b:
            st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Baseline Deviation Summary</span></div>', unsafe_allow_html=True)
            st.write(f"- **Mean Deviation Score:** `{float(eeg.get('anomaly_score_mean', 0.24)):.3f}`")
            st.write(f"- **Peak Deviation Score:** `{float(eeg.get('anomaly_score_peak', 0.51)):.3f}`")
            st.write(f"- **Persistent Episodes:** `{int(eeg.get('persistent_episodes', 0))}` (`{float(eeg.get('persistent_percent', 0)):.1f}%` of windows)")
            st.caption("Deviation measures difference from your calibrated NORMAL EEG baseline — not a medical abnormality.")
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_wav:
        wf = safe_json_loads(eeg.get("waveform_json"), {})
        st.plotly_chart(plot_eeg_8ch_waveform(wf, height=340), width='stretch')

    with tab_bands:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Relative EEG Frequency Band Power</span></div>', unsafe_allow_html=True)
        render_frequency_band_bars(eeg)
        st.markdown("</div>", unsafe_allow_html=True)
        vals = [
            float(eeg.get("delta_relative", 0.12)) * 100,
            float(eeg.get("theta_relative", 0.18)) * 100,
            float(eeg.get("alpha_relative", 0.32)) * 100,
            float(eeg.get("beta_relative", 0.24)) * 100,
            float(eeg.get("gamma_relative", 0.14)) * 100,
        ]
        fig_bar = go.Figure(go.Bar(
            x=["Delta", "Theta", "Alpha", "Beta", "Gamma"],
            y=vals,
            marker_color=["#10B981", "#34D399", "#3B82F6", "#F59E0B", "#8B5CF6"],
        ))
        fig_bar.update_layout(height=260, yaxis_title="Relative Power (%)", plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_bar, width='stretch')

    with tab_adv:
        st.caption("Technical details (SVM probabilities, Isolation Forest anomaly windows, spectral & Hjorth parameters) per PDF Section 14.")
        win_records = safe_json_loads(eeg.get("window_results_json"), [])
        st.plotly_chart(plot_deviation_timeline(win_records, height=250), width='stretch')
        if win_records:
            st.dataframe(pd.DataFrame(win_records).tail(15), width='stretch', hide_index=True)
        else:
            st.info("Run a live EEG CSV analysis above to inspect per-window raw vectors and model probabilities.")


def render_patient_rehab(backend: NeuroSyncBackend, patient_id: int) -> None:
    st.markdown("## 🏃 Rehabilitation Monitoring")
    snap = backend.get_patient_snapshot(patient_id)
    p = snap["patient"]
    rehab = snap["latest_rehab"] or {}
    caps = get_system_capabilities()

    c1, c2 = st.columns([1.1, 1.2])
    with c1:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>📷 Live Camera / Pose Panel</span>' + status_badge_html("CV Ready" if caps["cv_available"] else "Needs Py3.10 CV") + '</div>', unsafe_allow_html=True)
        render_pose_preview_card(rehab)
        skip_cal = st.checkbox("Skip 12-second neutral pose calibration", value=False)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("▶ Start Live Webcam Session", type="primary", width='stretch'):
                ok, msg = launch_live_rehab_session(p.get("cv_patient_id"), skip_calibration=skip_cal)
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)
        with b2:
            if st.button("🔄 Sync Live Session Results", width='stretch'):
                cnt = backend.sync_live_cv()
                st.info(f"Synced {cnt} new session(s) from StrokeRehabAI database.")
                if cnt > 0:
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Latest Exercise Performance</span></div>', unsafe_allow_html=True)
        ex_name = rehab.get("exercise_name", "Shoulder Flexion")
        reps = int(rehab.get("reps_completed", 12))
        tgt = int(rehab.get("reps_target", 15))
        mq = float(rehab.get("movement_quality", 87.0))
        rom = float(rehab.get("rom_deg", 82.0))
        st.markdown(f"**{ex_name}** — **{reps}/{tgt} reps**, Movement Quality **{mq:.0f}%**, ROM **{rom:.0f}°**, Form **{rehab.get('posture_status', 'Good')}**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Reps", f"{reps}/{tgt}")
        m2.metric("Quality", f"{mq:.0f}%")
        m3.metric("ROM", f"{rom:.0f}°")
        m4.metric("Compensations", int(rehab.get("compensation_count", 0)))
        st.info(f"**Form Feedback:** {rehab.get('feedback_summary', 'Good posture and smooth control.')}")
        st.markdown("</div>", unsafe_allow_html=True)

        # Offline video upload
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🎬 Analyze Recorded Rehab Video</span></div>', unsafe_allow_html=True)
        vid = st.file_uploader("Upload exercise video (MP4, AVI, MOV)", type=["mp4", "avi", "mov", "mkv", "webm"], key="pat_vid_up")
        ex_choice = st.selectbox("Exercise (optional)", ["Auto-Detect", "shoulder_flexion", "shoulder_abduction", "elbow_flexion", "elbow_extension", "hand_to_mouth", "hand_to_head"])
        if st.button("Analyze Uploaded Video", width='stretch'):
            if vid is None:
                st.warning("Please upload a video file first.")
            else:
                ok, msg, _ = analyze_uploaded_rehab_video(
                    video_bytes=vid.getvalue(),
                    filename=vid.name,
                    patient_id=patient_id,
                    exercise_key=None if ex_choice == "Auto-Detect" else ex_choice,
                    db_path=backend.db_path,
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.warning(msg)
        st.markdown("</div>", unsafe_allow_html=True)

    # Log quick practice session (useful when testing without webcam)
    with st.expander("➕ Log Manual Exercise / Practice Session (For Testing Without Webcam)"):
        mc1, mc2, mc3, mc4 = st.columns(4)
        ex_in = mc1.selectbox("Exercise", ["Shoulder Flexion", "Shoulder Abduction", "Elbow Flexion", "Elbow Extension", "Hand-to-Mouth Reach"])
        reps_in = mc2.number_input("Reps Completed", 1, 30, 12)
        qual_in = mc3.slider("Movement Quality (%)", 30, 100, 86)
        rom_in = mc4.slider("ROM (deg)", 30, 175, 118)
        if st.button("Save Exercise & Recalculate BBSI"):
            res = record_rehab_session(
                patient_id=patient_id,
                exercise_name=ex_in,
                reps_completed=int(reps_in),
                reps_target=15,
                movement_quality=float(qual_in),
                form_accuracy=float(qual_in),
                rom_deg=float(rom_in),
                rom_score=min(100.0, float(rom_in) * 0.75),
                posture_status="Good" if qual_in >= 75 else "Needs Form Check",
                smoothness_score=float(qual_in),
                compensation_count=0 if qual_in >= 78 else 2,
                duration_seconds=180.0,
                feedback_summary=f"Recorded {ex_in} session ({reps_in}/15 reps, quality {qual_in}%).",
                source_mode="manual_practice",
                db_path=backend.db_path,
            )
            st.success(f"Saved! New BBSI: {res['bbsi'].bbsi_score:.1f}/100")
            st.rerun()


def render_patient_bbsi(backend: NeuroSyncBackend, patient_id: int) -> None:
    st.markdown("## 🔗 Brain–Body Synchronization (BBSI)")
    st.caption("How your brain activity (EEG) and physical rehabilitation movement work together during recovery.")
    snap = backend.get_patient_snapshot(patient_id)
    eeg = snap["latest_eeg"] or {}
    rehab = snap["latest_rehab"] or {}
    bbsi = snap["latest_bbsi"] or {"bbsi_score": 82.0, "brain_contribution": 84.0, "body_contribution": 79.0, "sync_label": "GOOD SYNCHRONIZATION"}

    c1, c2, c3 = st.columns([1.0, 1.2, 1.2])
    with c1:
        st.markdown(
            f'<div class="ns-card" style="text-align:center;padding:24px 16px;">'
            f'<div class="ns-card-title">BRAIN–BODY SYNC SCORE</div>'
            f'{svg_ring_html(float(bbsi["bbsi_score"]), size=150, stroke_color="#2563EB")}'
            f'<div style="margin-top:10px;">{status_badge_html(bbsi.get("sync_label", "GOOD SYNCHRONIZATION"))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c2:
        brain_c = float(bbsi.get("brain_contribution", 84.0))
        body_c = float(bbsi.get("body_contribution", 79.0))
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Brain vs Body Contribution</span></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="ns-bar-row"><span class="ns-bar-label">🧠 Brain Contribution</span><div class="ns-bar-track"><div class="ns-bar-fill" style="width:{brain_c:.0f}%;background:#2563EB;"></div></div><span class="ns-bar-val">{brain_c:.0f}/100</span></div>'
            f'<div class="ns-bar-row"><span class="ns-bar-label">🏃 Body Contribution</span><div class="ns-bar-track"><div class="ns-bar-fill" style="width:{body_c:.0f}%;background:#0D9488;"></div></div><span class="ns-bar-val">{body_c:.0f}/100</span></div>',
            unsafe_allow_html=True,
        )
        st.info(bbsi.get("interpretation", "Your brain activity and physical movement are well aligned."))
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>EEG & Movement Drivers</span></div>', unsafe_allow_html=True)
        render_key_indicators_bars(eeg)
        st.caption(f"Latest Rehab: {rehab.get('exercise_name', 'Shoulder Flexion')} · Quality {float(rehab.get('movement_quality', 87)):.0f}% · ROM {float(rehab.get('rom_deg', 82)):.0f}°")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Session-to-Session BBSI Trend</span></div>', unsafe_allow_html=True)
    hist = snap["bbsi_history"]
    fig = go.Figure()
    if hist:
        fig.add_trace(go.Scatter(x=[r["recorded_at"][:16] for r in hist], y=[r["bbsi_score"] for r in hist], name="BBSI", mode="lines+markers", line=dict(color="#2563EB", width=3)))
        fig.add_trace(go.Scatter(x=[r["recorded_at"][:16] for r in hist], y=[r["brain_contribution"] for r in hist], name="Brain", mode="lines", line=dict(color="#8B5CF6", dash="dot")))
        fig.add_trace(go.Scatter(x=[r["recorded_at"][:16] for r in hist], y=[r["body_contribution"] for r in hist], name="Body", mode="lines", line=dict(color="#10B981", dash="dot")))
    fig.update_layout(height=260, yaxis=dict(range=[0, 105]), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
    st.plotly_chart(fig, width='stretch')
    st.markdown("</div>", unsafe_allow_html=True)


def render_patient_progress(backend: NeuroSyncBackend, patient_id: int) -> None:
    st.markdown("## 📈 Progress & Session History")
    range_label = st.radio("Time Range", ["7 days", "30 days", "90 days", "All sessions"], horizontal=True, index=1)
    days_map = {"7 days": 7, "30 days": 30, "90 days": 90, "All sessions": None}
    snap = backend.get_patient_snapshot(patient_id, days=days_map[range_label])

    st.markdown('<div class="ns-card"><div class="ns-card-header"><span>BBSI, Movement Quality, Cognitive Load & Fatigue Trends</span></div>', unsafe_allow_html=True)
    st.plotly_chart(plot_recovery_progress(snap["bbsi_history"], snap["eeg_history"], snap["rehab_history"], height=280), width='stretch')
    st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>EEG Stability & Relaxation Trend</span></div>', unsafe_allow_html=True)
        eh = snap["eeg_history"]
        fig = go.Figure()
        if eh:
            fig.add_trace(go.Scatter(x=[r["recorded_at"][:10] for r in eh], y=[r["eeg_stability_score"] for r in eh], name="EEG Stability", line=dict(color="#10B981", width=2.4)))
            fig.add_trace(go.Scatter(x=[r["recorded_at"][:10] for r in eh], y=[r["relaxation_score"] for r in eh], name="Relaxation", line=dict(color="#3B82F6", width=2.0)))
            fig.add_trace(go.Scatter(x=[r["recorded_at"][:10] for r in eh], y=[r["activation_score"] for r in eh], name="Activation", line=dict(color="#F59E0B", width=1.8)))
        fig.update_layout(height=240, yaxis=dict(range=[0, 105]), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig, width='stretch')
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="ns-card"><div class="ns-card-header"><span>ROM & Persistent EEG Deviation History</span></div>', unsafe_allow_html=True)
        rh = snap["rehab_history"]
        fig2 = go.Figure()
        if rh:
            fig2.add_trace(go.Bar(x=[r["recorded_at"][:10] for r in rh], y=[r["rom_deg"] for r in rh], name="ROM (deg)", marker_color="#0D9488"))
        if eh:
            fig2.add_trace(go.Scatter(x=[r["recorded_at"][:10] for r in eh], y=[r["persistent_percent"] for r in eh], name="Persistent Dev %", line=dict(color="#EF4444", width=2.2)))
        fig2.update_layout(height=240, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig2, width='stretch')
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Combined Session Log</span></div>', unsafe_allow_html=True)
    rows = []
    for b in reversed(snap["bbsi_history"]):
        rows.append({
            "Date": b["recorded_at"],
            "Status": b["status_tier"],
            "BBSI": round(float(b["bbsi_score"]), 1),
            "Brain": round(float(b["brain_contribution"]), 1),
            "Body": round(float(b["body_contribution"]), 1),
            "Interpretation": b["interpretation"],
        })
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_patient_alerts(backend: NeuroSyncBackend, patient_id: int) -> None:
    st.markdown("## 🔔 Alerts & Notifications")
    st.caption("Uses persistence and severity rules so a single brief EEG spike does not cause unnecessary alarm.")
    snap = backend.get_patient_snapshot(patient_id)
    for alert in snap["alerts"]:
        icon = {"Important": "🔴", "Attention": "🟡", "Normal": "🟢"}.get(alert["severity"], "🔵")
        st.markdown(
            f'<div class="ns-alert-box ns-alert-{alert["level_key"]}">'
            f'  <div style="display:flex;justify-content:space-between;">'
            f'    <b>{icon} {alert["severity"]} — {alert["title"]}</b>'
            f'    <span style="font-size:0.78rem;color:#64748B;">{alert["category"]} · {alert["time_label"]}</span>'
            f'  </div>'
            f'  <div style="margin-top:4px;font-size:0.88rem;color:#334155;">{alert["message"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_patient_reports(backend: NeuroSyncBackend, patient_id: int) -> None:
    st.markdown("## 📄 Session Report & AI Explanation")
    snap = backend.get_patient_snapshot(patient_id)
    p = snap["patient"]
    eeg = snap["latest_eeg"] or {}
    rehab = snap["latest_rehab"] or {}
    bbsi = snap["latest_bbsi"] or {}

    # Session Report Summary Grid (PDF Section 8)
    st.markdown('<div class="ns-card"><div class="ns-card-header"><span>Latest Integrated Session Summary</span>' + status_badge_html(eeg.get("session_anomaly_status", "STABLE")) + '</div>', unsafe_allow_html=True)
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Duration", f"{float(eeg.get('duration_seconds', 45)):.0f} s")
    r2.metric("Dominant State", str(eeg.get("dominant_state", "normal")).upper())
    r3.metric("Brain-State Score", f"{float(eeg.get('brain_state_score', 76)):.1f}/100")
    r4.metric("BBSI", f"{float(bbsi.get('bbsi_score', 82)):.1f}/100")
    r5.metric("EEG Stability", f"{float(eeg.get('eeg_stability_score', 88)):.1f}/100")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Persistent Windows", f"{int(eeg.get('persistent_windows', 0))} / {int(eeg.get('total_windows', 21))}")
    s2.metric("Persistent Episodes", int(eeg.get("persistent_episodes", 0)))
    s3.metric("Longest Episode", f"{float(eeg.get('longest_episode_seconds', 0)):.1f} s")
    s4.metric("Peak Anomaly Score", f"{float(eeg.get('anomaly_score_peak', 0.45)):.3f}")
    st.markdown("</div>", unsafe_allow_html=True)

    # AI Session Summary (PDF Section 11)
    st.markdown('<div class="ns-card"><div class="ns-card-header"><span>🤖 AI Session Summary</span></div>', unsafe_allow_html=True)
    gemini_key = st.session_state.get("gemini_api_key", "")
    if st.button("✨ Generate / Refresh AI Session Summary", type="primary"):
        if not eeg:
            st.warning("No EEG session available yet.")
        else:
            with st.spinner("Generating Patient & Doctor AI Session Summary..."):
                pat_r, doc_r, mode = generate_ai_reports(
                    patient_id=patient_id,
                    eeg_session=eeg,
                    rehab_session=rehab,
                    bbsi=bbsi,
                    gemini_api_key=gemini_key,
                    db_path=backend.db_path,
                )
            st.success(f"Summary updated (engine: `{mode}`).")
            st.rerun()

    t1, t2 = st.tabs(["🧑 Patient Summary", "🩺 Doctor Technical Summary"])
    with t1:
        st.markdown(eeg.get("patient_ai_report") or "_Click **Generate / Refresh AI Session Summary** above to produce your plain-language session report._")
    with t2:
        st.markdown(eeg.get("doctor_ai_report") or "_Doctor technical summary will appear here after generation._")
    st.caption("Disclaimer: NeuroSync labels, personalized baseline deviations, and BBSI scores support recovery monitoring and are not a medical diagnosis.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Exports
    st.markdown("### Download & Share Report")
    d1, d2, d3, d4 = st.columns(4)
    code = p["patient_code"]
    d1.download_button("⬇️ Download PDF", backend.build_unified_report_bytes(patient_id, "pdf"), file_name=f"NeuroSync_{code}_Report.pdf", mime="application/pdf", width='stretch')
    d2.download_button("⬇️ Download CSV", backend.build_unified_report_bytes(patient_id, "csv"), file_name=f"NeuroSync_{code}_Report.csv", mime="text/csv", width='stretch')
    d3.download_button("⬇️ Download JSON", backend.build_unified_report_bytes(patient_id, "json"), file_name=f"NeuroSync_{code}_Report.json", mime="application/json", width='stretch')
    d4.download_button("⬇️ Download TXT", backend.build_unified_report_bytes(patient_id, "txt"), file_name=f"NeuroSync_{code}_Report.txt", mime="text/plain", width='stretch')


def render_patient_profile(backend: NeuroSyncBackend, patient_id: int) -> None:
    st.markdown("## 👤 Profile, Devices & Settings")
    snap = backend.get_patient_snapshot(patient_id)
    p = snap["patient"]

    with st.form("patient_profile_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Full Name", p["full_name"])
        age = c2.number_input("Age", 1, 110, int(p["age"]))
        cond = c1.text_input("Condition / Recovery Program", p["condition_title"])
        doc = c2.text_input("Assigned Doctor", p["assigned_doctor"])
        eeg_dev = c1.text_input("Connected EEG Device", p["eeg_device"])
        cam_dev = c2.text_input("Connected Camera Device", p["camera_device"])
        share_doc = c1.checkbox("Share EEG, Rehab & BBSI reports with assigned doctor", value=bool(p["share_with_doctor"]))
        notify = c2.checkbox("Receive persistent deviation & rehab reminders", value=bool(p["notify_alerts"]))
        notes = st.text_area("Patient Notes", p["notes"] or "")
        if st.form_submit_button("Save Profile & Preferences", type="primary"):
            backend.update_patient_profile(
                patient_id,
                full_name=name,
                age=int(age),
                condition_title=cond,
                assigned_doctor=doc,
                eeg_device=eeg_dev,
                camera_device=cam_dev,
                share_with_doctor=1 if share_doc else 0,
                notify_alerts=1 if notify else 0,
                notes=notes,
            )
            st.success("Profile & privacy settings saved.")
            st.rerun()
