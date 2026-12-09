"""
frontend/styles.py
==================
Custom CSS & reusable HTML card/badge/ring helpers styled after the
NeuroSync Patient & Doctor clinical UI mockups.
"""

from __future__ import annotations

import streamlit as st


def inject_theme_css() -> None:
    st.markdown(
        """
        <style>
        /* App background & forced readable light theme */
        .stApp {
            background-color: #F4F7FB !important;
            color: #0F172A !important;
            font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(244, 247, 251, 0.92) !important;
        }
        .block-container {
            padding-top: 3.1rem !important;
            padding-bottom: 2rem;
            max-width: 1460px;
        }
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0;
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] * {
            color: #0F172A;
        }
        /* Force readable labels, metrics, buttons even when OS prefers dark mode */
        label, .stRadio label, .stCheckbox label, .stSelectbox label,
        div[data-testid="stMetricLabel"] p, div[data-testid="stMetricValue"],
        div[data-testid="stMarkdownContainer"] p, h1, h2, h3, h4 {
            color: #0F172A !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
            font-weight: 750 !important;
        }
        .stButton > button {
            background-color: #EFF6FF !important;
            color: #1E3A8A !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }
        .stButton > button[kind="primary"] {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: none !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        /* Card containers */
        .ns-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 12px;
        }
        .ns-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px 16px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            min-height: 112px;
        }
        .ns-card-title {
            font-size: 0.85rem;
            color: #64748B;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .ns-card-header {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        /* Status badges */
        .ns-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.3px;
        }
        .ns-badge-green { background: #DCFCE7; color: #166534; }
        .ns-badge-blue  { background: #DBEAFE; color: #1E40AF; }
        .ns-badge-amber { background: #FEF3C7; color: #92400E; }
        .ns-badge-red   { background: #FEE2E2; color: #991B1B; }
        .ns-badge-gray  { background: #F1F5F9; color: #475569; }

        /* Horizontal progress bars */
        .ns-bar-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
            font-size: 0.84rem;
        }
        .ns-bar-label {
            width: 38%;
            color: #334155;
            font-weight: 500;
        }
        .ns-bar-track {
            width: 48%;
            height: 8px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }
        .ns-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        .ns-bar-val {
            width: 12%;
            text-align: right;
            font-weight: 700;
            color: #0F172A;
        }

        /* Alert items */
        .ns-alert-box {
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 8px;
            border-left: 4px solid #3B82F6;
            background: #F8FAFC;
        }
        .ns-alert-critical { border-left-color: #EF4444; background: #FEF2F2; }
        .ns-alert-warning  { border-left-color: #F59E0B; background: #FFFBEB; }
        .ns-alert-info     { border-left-color: #3B82F6; background: #EFF6FF; }
        .ns-alert-normal   { border-left-color: #10B981; background: #ECFDF5; }

        /* Top bar */
        .ns-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
        }
        .ns-greeting {
            font-size: 1.7rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0;
        }
        .ns-subgreeting {
            font-size: 0.9rem;
            color: #64748B;
            margin-top: 2px;
        }

        /* Patient directory row */
        .ns-patient-pill {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 10px 12px;
            margin-bottom: 8px;
        }
        .ns-patient-pill.active {
            background: #EFF6FF;
            border-color: #3B82F6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(label: str) -> str:
    upper = str(label).upper()
    if any(k in upper for k in ("STABLE", "GOOD", "NORMAL", "POSITIVE", "COMPLETED", "IMPROV")):
        cls = "ns-badge-green"
    elif any(k in upper for k in ("ATTENTION", "MILD", "MODERATE", "WARNING")):
        cls = "ns-badge-amber"
    elif any(k in upper for k in ("CRITICAL", "SIGNIFICANT", "PERSISTENT", "ANOMALY", "NEGATIVE")):
        cls = "ns-badge-red"
    else:
        cls = "ns-badge-blue"
    return f'<span class="ns-badge {cls}">{label}</span>'


def svg_ring_html(score: float, size: int = 86, stroke_color: str = "#2563EB", subtitle: str = "/ 100") -> str:
    pct = max(0.0, min(100.0, float(score)))
    r = 36
    circ = 2 * 3.14159 * r
    offset = circ * (1.0 - pct / 100.0)
    return f"""
    <div style="display:inline-flex;align-items:center;justify-content:center;position:relative;width:{size}px;height:{size}px;">
      <svg width="{size}" height="{size}" viewBox="0 0 90 90">
        <circle cx="45" cy="45" r="{r}" fill="none" stroke="#E2E8F0" stroke-width="8"/>
        <circle cx="45" cy="45" r="{r}" fill="none" stroke="{stroke_color}" stroke-width="8"
                stroke-linecap="round" stroke-dasharray="{circ:.1f}" stroke-dashoffset="{offset:.1f}"
                transform="rotate(-90 45 45)"/>
      </svg>
      <div style="position:absolute;text-align:center;line-height:1.1;">
        <div style="font-size:{int(size*0.24)}px;font-weight:800;color:#0F172A;">{pct:.0f}</div>
        <div style="font-size:{int(size*0.12)}px;color:#64748B;">{subtitle}</div>
      </div>
    </div>
    """
