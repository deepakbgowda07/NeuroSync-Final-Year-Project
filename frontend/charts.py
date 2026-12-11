"""
frontend/charts.py
==================
Plotly charts and HTML progress-bar renderers for the NeuroSync dashboard.
"""

from __future__ import annotations

from textwrap import dedent
from typing import Any, Dict, List

import plotly.graph_objects as go
import streamlit as st


from frontend.styles import FONT_STACK

PLOTLY_FONT = dict(family=FONT_STACK, size=12, color="#334155")

CHANNEL_COLORS = [
    "#3B82F6", "#0EA5E9", "#10B981", "#22C55E",
    "#EAB308", "#F97316", "#EF4444", "#8B5CF6",
]


def plot_eeg_8ch_waveform(waveform: Dict[str, List[float]], height: int = 240) -> go.Figure:
    """Plot stacked 8-channel EEG waveform matching the mockup layout."""
    fig = go.Figure()
    t = waveform.get("time", [])
    ch_keys = [f"ch{i}" for i in range(1, 9) if f"ch{i}" in waveform]
    if not ch_keys or not t:
        fig.update_layout(height=height, template="plotly_white", title="No EEG waveform loaded")
        return fig

    # Normalize & stack vertically for clear multi-channel readability
    spacing = 28.0
    tick_vals = []
    tick_text = []
    for idx, key in enumerate(ch_keys):
        y = waveform[key]
        offset = (len(ch_keys) - 1 - idx) * spacing
        shifted = [float(v) + offset for v in y]
        fig.add_trace(
            go.Scatter(
                x=t,
                y=shifted,
                mode="lines",
                name=f"Ch{idx+1}",
                line=dict(color=CHANNEL_COLORS[idx % len(CHANNEL_COLORS)], width=1.25),
                hovertemplate=f"Ch{idx+1} t=%{{x:.2f}}s<extra></extra>",
            )
        )
        tick_vals.append(offset)
        tick_text.append(f"Ch{idx+1}")

    fig.update_layout(
        height=height,
        margin=dict(l=44, r=10, t=8, b=26),
        showlegend=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=PLOTLY_FONT,
        xaxis=dict(title="Time (s)", showgrid=True, gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_text,
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
        ),
    )
    return fig


def render_frequency_band_bars(eeg: Dict[str, Any]) -> None:
    """Render relative Delta, Theta, Alpha, Beta, Gamma progress bars."""
    bands = [
        ("Delta (0.5-4 Hz)", float(eeg.get("delta_relative", 0.12)) * 100.0, "#10B981"),
        ("Theta (4-8 Hz)", float(eeg.get("theta_relative", 0.18)) * 100.0, "#34D399"),
        ("Alpha (8-13 Hz)", float(eeg.get("alpha_relative", 0.32)) * 100.0, "#3B82F6"),
        ("Beta (13-30 Hz)", float(eeg.get("beta_relative", 0.24)) * 100.0, "#F59E0B"),
        ("Gamma (30-45 Hz)", float(eeg.get("gamma_relative", 0.14)) * 100.0, "#8B5CF6"),
    ]
    rows_html = []
    for label, pct, color in bands:
        clamped = max(0.0, min(100.0, pct))
        rows_html.append(
            f'<div class="ns-bar-row">'
            f'  <span class="ns-bar-label">{label}</span>'
            f'  <div class="ns-bar-track"><div class="ns-bar-fill" style="width:{clamped:.1f}%;background:{color};"></div></div>'
            f'  <span class="ns-bar-val">{pct:.0f}%</span>'
            f'</div>'
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def render_key_indicators_bars(eeg: Dict[str, Any]) -> None:
    """Render the 5 NeuroSync EEG-derived functional indicators."""
    items = [
        ("Cognitive Load", float(eeg.get("cognitive_load_score", 52.0)), "#2563EB"),
        ("Relaxation", float(eeg.get("relaxation_score", 74.0)), "#10B981"),
        ("Activation", float(eeg.get("activation_score", 64.0)), "#0EA5E9"),
        ("Fatigue", float(eeg.get("fatigue_indicator", 38.0)), "#14B8A6"),
        ("EEG Stability", float(eeg.get("eeg_stability_score", 88.0)), "#059669"),
    ]
    rows_html = []
    for label, val, color in items:
        clamped = max(0.0, min(100.0, val))
        rows_html.append(
            f'<div class="ns-bar-row">'
            f'  <span class="ns-bar-label">{label}</span>'
            f'  <div class="ns-bar-track"><div class="ns-bar-fill" style="width:{clamped:.1f}%;background:{color};"></div></div>'
            f'  <span class="ns-bar-val">{val:.0f}</span>'
            f'</div>'
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def plot_recovery_progress(
    bbsi_history: List[Dict[str, Any]],
    eeg_history: List[Dict[str, Any]],
    rehab_history: List[Dict[str, Any]],
    height: int = 230,
) -> go.Figure:
    """Multi-line trend chart matching the Recovery Progress card in both mockups."""
    fig = go.Figure()

    if bbsi_history:
        fig.add_trace(go.Scatter(
            x=[r["recorded_at"][:10] for r in bbsi_history],
            y=[float(r["bbsi_score"]) for r in bbsi_history],
            mode="lines+markers",
            name="BBSI",
            line=dict(color="#2563EB", width=2.5),
        ))
    if rehab_history:
        fig.add_trace(go.Scatter(
            x=[r["recorded_at"][:10] for r in rehab_history],
            y=[float(r["movement_quality"]) for r in rehab_history],
            mode="lines+markers",
            name="Movement Quality",
            line=dict(color="#10B981", width=2.2),
        ))
    if eeg_history:
        fig.add_trace(go.Scatter(
            x=[r["recorded_at"][:10] for r in eeg_history],
            y=[float(r["cognitive_load_score"]) for r in eeg_history],
            mode="lines+markers",
            name="Cognitive Load",
            line=dict(color="#F59E0B", width=2.0),
        ))
        fig.add_trace(go.Scatter(
            x=[r["recorded_at"][:10] for r in eeg_history],
            y=[float(r["fatigue_indicator"]) for r in eeg_history],
            mode="lines+markers",
            name="Fatigue",
            line=dict(color="#EF4444", width=1.8, dash="dot"),
        ))

    fig.update_layout(
        height=height,
        margin=dict(l=35, r=12, t=28, b=28),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=PLOTLY_FONT,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=12)),
        yaxis=dict(range=[0, 105], showgrid=True, gridcolor="#F1F5F9"),
        xaxis=dict(showgrid=False),
    )
    return fig


def plot_deviation_timeline(window_records: List[Dict[str, Any]], height: int = 230) -> go.Figure:
    """Plot per-window Isolation Forest deviation score & persistent flags."""
    fig = go.Figure()
    if not window_records:
        fig.update_layout(height=height, template="plotly_white", title="Run EEG analysis to view window-level deviation")
        return fig

    x = [w.get("start_time", i * 2.0) for i, w in enumerate(window_records)]
    y = [w.get("anomaly_score", 0.0) for w in window_records]
    pers_x = [xi for xi, w in zip(x, window_records) if str(w.get("persistent_anomaly", "")).lower() in ("true", "1")]
    pers_y = [yi for yi, w in zip(y, window_records) if str(w.get("persistent_anomaly", "")).lower() in ("true", "1")]

    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="Deviation Score", line=dict(color="#2563EB", width=2)))
    if pers_x:
        fig.add_trace(go.Scatter(
            x=pers_x, y=pers_y, mode="markers", name="Persistent Deviation",
            marker=dict(color="#EF4444", size=10, symbol="x"),
        ))
    fig.add_hline(y=0.70, line_dash="dash", line_color="#F59E0B", annotation_text="Threshold (0.70)")
    fig.update_layout(
        height=height,
        margin=dict(l=36, r=12, t=24, b=28),
        yaxis=dict(range=[0, 1.05], title="Deviation Score"),
        xaxis=dict(title="Time (s)"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=PLOTLY_FONT,
    )
    return fig


def render_pose_preview_card(rehab: Dict[str, Any]) -> None:
    """Visual pose/exercise preview SVG banner matching the Rehabilitation card in Mockup 1 & 2."""
    ex = rehab.get("exercise_name", "Shoulder Flexion")
    reps = int(rehab.get("reps_completed", 12))
    tgt = int(rehab.get("reps_target", 15))
    posture = rehab.get("posture_status", "Good")
    badge_bg = "#16A34A" if "good" in str(posture).lower() else "#D97706"

    html = dedent(
        f"""
        <div style="background:linear-gradient(135deg,#334155 0%,#1E293B 100%);border-radius:12px;padding:12px 14px;color:#FFFFFF;position:relative;margin-bottom:10px;font-family:{FONT_STACK};">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <div style="background:rgba(15,23,42,0.75);padding:5px 10px;border-radius:8px;">
              <div style="font-size:0.85rem;font-weight:700;">{ex}</div>
              <div style="font-size:0.78rem;color:#CBD5E1;">Rep {reps} / {tgt}</div>
            </div>
            <div style="background:{badge_bg};padding:3px 10px;border-radius:999px;font-size:0.78rem;font-weight:700;">
              ✓ {posture} Form
            </div>
          </div>
          <div style="text-align:center;padding:4px 0;">
            <svg width="190" height="92" viewBox="0 0 220 110" xmlns="http://www.w3.org/2000/svg">
              <circle cx="110" cy="22" r="11" fill="#94A3B8" stroke="#38BDF8" stroke-width="2"/>
              <line x1="110" y1="33" x2="110" y2="85" stroke="#38BDF8" stroke-width="3"/>
              <line x1="78" y1="45" x2="142" y2="45" stroke="#22C55E" stroke-width="3"/>
              <line x1="78" y1="45" x2="42" y2="34" stroke="#22C55E" stroke-width="3"/>
              <line x1="42" y1="34" x2="18" y2="26" stroke="#22C55E" stroke-width="3"/>
              <line x1="142" y1="45" x2="178" y2="34" stroke="#22C55E" stroke-width="3"/>
              <line x1="178" y1="34" x2="202" y2="26" stroke="#22C55E" stroke-width="3"/>
              <circle cx="78" cy="45" r="4" fill="#FACC15"/>
              <circle cx="142" cy="45" r="4" fill="#FACC15"/>
              <circle cx="42" cy="34" r="4" fill="#38BDF8"/>
              <circle cx="178" cy="34" r="4" fill="#38BDF8"/>
              <circle cx="18" cy="26" r="4" fill="#22C55E"/>
              <circle cx="202" cy="26" r="4" fill="#22C55E"/>
              <line x1="88" y1="85" x2="132" y2="85" stroke="#64748B" stroke-width="3"/>
            </svg>
          </div>
        </div>
        """
    ).strip()
    st.markdown(html, unsafe_allow_html=True)
