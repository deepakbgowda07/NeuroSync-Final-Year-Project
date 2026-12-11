"""
frontend/eeg_components.py
==========================
Reusable Streamlit UI components for per-patient 4-state EEG calibration
(Normal baseline + Happy + Sad + Angry) and CSV-based EEG analysis, shared
across Doctor POV and Patient POV.
"""

from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import streamlit as st

from backend.service import NeuroSyncBackend
from frontend.styles import status_badge_html
from shared.neurosync_bridge import get_sample_calibration_paths, get_system_capabilities


def get_or_load_patient_model(backend: NeuroSyncBackend, patient_id: int) -> Optional[Any]:
    """Return the patient's calibrated EEG model from session cache or disk."""
    cache = st.session_state.setdefault("personal_models", {})
    if patient_id in cache and cache[patient_id] is not None:
        return cache[patient_id]
    model = backend.get_patient_eeg_model(patient_id)
    if model is not None:
        cache[patient_id] = model
    return model


def set_cached_patient_model(patient_id: int, model: Any) -> None:
    cache = st.session_state.setdefault("personal_models", {})
    cache[patient_id] = model


def render_4state_csv_uploaders(
    key_prefix: str,
) -> Dict[str, Any]:
    """
    Render a 2x2 uploader grid for the 4 calibration states:
    Normal (baseline), Happy, Sad, and Angry.
    """
    c1, c2 = st.columns(2)
    with c1:
        f_norm = st.file_uploader(
            "😐 1/4 — NORMAL EEG CSV (Personal Baseline)",
            type=["csv"],
            key=f"{key_prefix}_cal_normal",
            help="Resting/neutral EEG recording used to establish the patient's personal NORMAL baseline.",
        )
        f_sad = st.file_uploader(
            "😔 3/4 — SAD EEG CSV",
            type=["csv"],
            key=f"{key_prefix}_cal_sad",
        )
    with c2:
        f_hap = st.file_uploader(
            "😊 2/4 — HAPPY EEG CSV",
            type=["csv"],
            key=f"{key_prefix}_cal_happy",
        )
        f_ang = st.file_uploader(
            "😠 4/4 — ANGRY EEG CSV",
            type=["csv"],
            key=f"{key_prefix}_cal_angry",
        )

    files = {
        "normal": f_norm,
        "happy": f_hap,
        "sad": f_sad,
        "angry": f_ang,
    }
    status_pills = " &nbsp;|&nbsp; ".join(
        f"{'✅' if f is not None else '⬜'} <b>{state.upper()}</b>"
        for state, f in files.items()
    )
    st.markdown(
        f'<div class="ns-body-sm" style="color:#334155;background:#F8FAFC;border:1px solid #E2E8F0;'
        f'border-radius:10px;padding:8px 12px;margin:4px 0 10px 0;">4-State Dataset Status: {status_pills}</div>',
        unsafe_allow_html=True,
    )
    return files


def _build_recordings_from_uploads(
    files: Dict[str, Any],
) -> Tuple[list, Dict[str, str]]:
    recordings = []
    source_filenames: Dict[str, str] = {}
    for state in ("happy", "normal", "sad", "angry"):
        up = files[state]
        recordings.append((io.BytesIO(up.getvalue()), state))
        source_filenames[state] = getattr(up, "name", f"{state}.csv")
    return recordings, source_filenames


def render_patient_eeg_calibration_and_analysis(
    backend: NeuroSyncBackend,
    patient_id: int,
    *,
    actor_label: str = "Doctor",
    key_prefix: str = "doc",
) -> None:
    """
    Render the two-stage EEG workflow for a specific patient:
      1. First / Baseline Setup: Upload 4 datasets (Normal, Happy, Sad, Angry)
         to calibrate the personalized SVM + Isolation Forest baseline model.
      2. Second / Analysis Purpose: Upload a new unlabeled EEG CSV to analyze
         brain state, baseline deviation, and update BBSI.
    """
    snap = backend.get_patient_snapshot(patient_id)
    patient = snap["patient"]
    cal_info = snap.get("calibration")
    caps = get_system_capabilities()
    model = get_or_load_patient_model(backend, patient_id)
    is_calibrated = model is not None

    # ------------------------------------------------------------------
    # Stage 1: Personal Baseline & 4-State Calibration
    # ------------------------------------------------------------------
    badge = status_badge_html("BASELINE READY" if is_calibrated else "CALIBRATION NEEDED")
    st.markdown(
        f'<div class="ns-card"><div class="ns-card-header">'
        f'<span>🎯 Step 1 — 4-State EEG Calibration &amp; Personal Baseline ({patient["full_name"]})</span>'
        f'{badge}</div>',
        unsafe_allow_html=True,
    )

    if is_calibrated and cal_info:
        counts = cal_info.get("window_counts", {})
        counts_txt = ", ".join(f"{k.upper()}: {v}w" for k, v in counts.items()) or "Ready"
        st.success(
            f"Personal baseline calibrated on **{cal_info['calibrated_at']}** "
            f"by **{cal_info['calibrated_by']}** · Windows ({cal_info['total_windows']} total): {counts_txt}"
        )
        base_sum = cal_info.get("baseline_summary", {})
        if base_sum:
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Baseline Delta", f"{base_sum.get('delta_relative', 0.0) * 100:.1f}%")
            b2.metric("Baseline Theta", f"{base_sum.get('theta_relative', 0.0) * 100:.1f}%")
            b3.metric("Baseline Alpha", f"{base_sum.get('alpha_relative', 0.0) * 100:.1f}%")
            b4.metric("Baseline Beta", f"{base_sum.get('beta_relative', 0.0) * 100:.1f}%")
            b5.metric("Baseline Gamma", f"{base_sum.get('gamma_relative', 0.0) * 100:.1f}%")
    elif is_calibrated:
        st.success("Personal EEG baseline & 4-state classifier are calibrated and ready for analysis.")
    else:
        st.info(
            "No personal EEG baseline is calibrated for this patient yet. Upload **4 EEG CSV datasets** "
            "(**Normal**, **Happy**, **Sad**, **Angry**) to set their personal baseline and train their model."
        )

    with st.expander(
        "📂 Upload 4 Calibration Datasets (Normal, Happy, Sad, Angry)"
        if not is_calibrated
        else "🔄 Recalibrate / Replace 4-State Calibration Datasets",
        expanded=not is_calibrated,
    ):
        if not caps["eeg_available"]:
            st.warning(
                f"EEG signal libraries (`scipy`, `scikit-learn`, `pandas`) are not active in this runtime: "
                f"{caps['eeg_error']}"
            )
        else:
            st.caption(
                "Expected CSV format: `time,ch1,ch2,ch3,ch4,ch5,ch6,ch7,ch8` (256 Hz). "
                "The **NORMAL** recording sets the personal baseline for Isolation Forest deviation detection, "
                "and all 4 states train the personalized RBF SVM classifier."
            )
            files = render_4state_csv_uploaders(f"{key_prefix}_{patient_id}")
            confirm = st.checkbox(
                "Confirm each CSV corresponds to the labeled mental/emotional state for this patient.",
                value=True,
                key=f"{key_prefix}_cal_confirm_{patient_id}",
            )

            btn_col1, btn_col2 = st.columns([1.4, 1.0])
            with btn_col1:
                if st.button(
                    "🔧 Calibrate Personal Baseline & Train 4-State Model",
                    type="primary",
                    width="stretch",
                    key=f"{key_prefix}_btn_cal_{patient_id}",
                ):
                    missing = [s.upper() for s in ("normal", "happy", "sad", "angry") if files[s] is None]
                    if missing:
                        st.error(f"Please upload all 4 calibration CSV files. Missing: {', '.join(missing)}")
                    elif not confirm:
                        st.warning("Please confirm the calibration state self-check.")
                    else:
                        try:
                            with st.spinner("Extracting 26 EEG features & training personal RBF SVM + Isolation Forest..."):
                                recs, fnames = _build_recordings_from_uploads(files)
                                res = backend.calibrate_patient_eeg(
                                    patient_id=patient_id,
                                    recordings=recs,
                                    source_filenames=fnames,
                                    calibrated_by=actor_label,
                                )
                                set_cached_patient_model(patient_id, res["model"])
                                st.session_state["calibration_df"] = res["calibration_df"]
                            st.success(f"Baseline Ready! Personal 4-state model saved for {patient['full_name']}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Calibration failed: {exc}")

            with btn_col2:
                sample_paths = get_sample_calibration_paths()
                if len(sample_paths) == 4:
                    if st.button(
                        "⚡ Calibrate With Bundled Sample 4-State CSVs",
                        width="stretch",
                        key=f"{key_prefix}_btn_sample_cal_{patient_id}",
                    ):
                        try:
                            with st.spinner("Calibrating personal baseline from bundled sample CSVs..."):
                                recs = [(str(sample_paths[s]), s) for s in ("happy", "normal", "sad", "angry")]
                                fnames = {s: sample_paths[s].name for s in ("happy", "normal", "sad", "angry")}
                                res = backend.calibrate_patient_eeg(
                                    patient_id=patient_id,
                                    recordings=recs,
                                    source_filenames=fnames,
                                    calibrated_by=f"{actor_label} (Sample Data)",
                                )
                                set_cached_patient_model(patient_id, res["model"])
                                st.session_state["calibration_df"] = res["calibration_df"]
                            st.success(f"Baseline Ready! Sample 4-state model saved for {patient['full_name']}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Sample calibration failed: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Stage 2: Upload New EEG CSV for Analysis Purpose
    # ------------------------------------------------------------------
    st.markdown(
        '<div class="ns-card"><div class="ns-card-header">'
        f'<span>📡 Step 2 — Upload EEG CSV for Brain-State &amp; Deviation Analysis ({patient["full_name"]})</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    if not caps["eeg_available"]:
        st.warning(f"EEG analysis requires `scipy`, `scikit-learn`, and `pandas`: {caps['eeg_error']}")
    else:
        ac1, ac2 = st.columns([2.0, 1.1])
        with ac1:
            test_csv = st.file_uploader(
                "Upload unlabeled EEG CSV for analysis (`time,ch1..ch8`)",
                type=["csv"],
                key=f"{key_prefix}_analysis_csv_{patient_id}",
                help="Second-stage CSV upload: evaluated against this patient's calibrated baseline & 4-state model.",
            )
        with ac2:
            sample_paths = get_sample_calibration_paths()
            sample_choice = st.selectbox(
                "Or test with bundled sample CSV",
                ["None"] + [f"{k} ({v.name})" for k, v in sample_paths.items()],
                key=f"{key_prefix}_analysis_sample_{patient_id}",
            )
            if st.button(
                "🧠 Run EEG Analysis & Update BBSI",
                type="primary",
                width="stretch",
                key=f"{key_prefix}_btn_analyze_{patient_id}",
            ):
                active_model = get_or_load_patient_model(backend, patient_id)
                if active_model is None:
                    st.error(
                        "This patient does not have a calibrated baseline yet. "
                        "Complete Step 1 (upload Normal, Happy, Sad, Angry CSVs) first."
                    )
                elif test_csv is None and sample_choice == "None":
                    st.error("Please upload an EEG CSV file or select a bundled sample.")
                else:
                    try:
                        with st.spinner("Running preprocessing, 4-state SVM classification & Isolation Forest deviation..."):
                            src = (
                                io.BytesIO(test_csv.getvalue())
                                if test_csv is not None
                                else str(sample_paths[sample_choice.split(" ")[0]])
                            )
                            fname = test_csv.name if test_csv is not None else sample_choice
                            out = backend.analyze_patient_eeg_csv(
                                patient_id=patient_id,
                                file_source=src,
                                personal_model=active_model,
                                source_filename=fname,
                            )
                            st.session_state["latest_eeg_df"] = out["result_df"]
                        st.success(
                            f"EEG analysis saved for {patient['full_name']}! "
                            f"Updated BBSI: {out['bbsi'].bbsi_score:.1f}/100 ({out['anomaly_summary']['session_anomaly_status']})"
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"EEG analysis failed: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)
