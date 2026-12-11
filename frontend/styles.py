"""
frontend/styles.py
==================
Unified typography, color palette, and reusable HTML card/badge/ring helpers
for the NeuroSync Patient, Doctor, and Authentication portals.
"""

from __future__ import annotations

import streamlit as st


FONT_STACK = '"Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
MONO_STACK = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'


def inject_theme_css() -> None:
    css = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root {{
    --ns-font: {FONT_STACK};
    --ns-mono: {MONO_STACK};
    --ns-text-xs: 0.78rem;
    --ns-text-sm: 0.85rem;
    --ns-text-base: 0.92rem;
    --ns-text-lg: 1.05rem;
    --ns-text-xl: 1.3rem;
    --ns-text-2xl: 1.65rem;
    --ns-text-hero: 2.05rem;
    --ns-bg: #F4F7FB;
    --ns-surface: #FFFFFF;
    --ns-border: #E2E8F0;
    --ns-border-strong: #CBD5E1;
    --ns-ink: #0F172A;
    --ns-ink-muted: #475569;
    --ns-ink-subtle: #64748B;
    --ns-primary: #2563EB;
    --ns-primary-dark: #1E3A8A;
    --ns-teal: #0F766E;
}}
html, body, .stApp {{
    font-family: var(--ns-font) !important;
    background-color: var(--ns-bg) !important;
    color: var(--ns-ink) !important;
    -webkit-font-smoothing: antialiased;
}}
header[data-testid="stHeader"] {{
    background-color: rgba(244, 247, 251, 0.92) !important;
}}
.block-container {{
    padding-top: 2.8rem !important;
    padding-bottom: 2.25rem;
    max-width: 1460px;
}}
h1, h2, .ns-greeting {{
    font-family: var(--ns-font) !important;
    font-size: var(--ns-text-2xl) !important;
    font-weight: 750 !important;
    line-height: 1.24 !important;
    letter-spacing: -0.02em !important;
    color: var(--ns-ink) !important;
    margin-top: 0.25rem !important;
    margin-bottom: 0.35rem !important;
}}
h3 {{
    font-family: var(--ns-font) !important;
    font-size: var(--ns-text-xl) !important;
    font-weight: 700 !important;
    line-height: 1.3 !important;
    letter-spacing: -0.01em !important;
    color: var(--ns-ink) !important;
    margin-top: 0.75rem !important;
}}
h4 {{
    font-family: var(--ns-font) !important;
    font-size: var(--ns-text-lg) !important;
    font-weight: 700 !important;
    line-height: 1.35 !important;
    color: var(--ns-ink) !important;
}}
p, li,
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li,
.stCheckbox label p,
.stRadio label p,
.stTextInput label p,
.stNumberInput label p,
.stSelectbox label p,
.stTextArea label p,
.stFileUploader label p {{
    font-family: var(--ns-font) !important;
    font-size: var(--ns-text-base) !important;
    line-height: 1.5 !important;
    color: var(--ns-ink) !important;
}}
.stCaption, div[data-testid="stCaptionContainer"] p {{
    font-size: var(--ns-text-sm) !important;
    color: var(--ns-ink-subtle) !important;
    line-height: 1.45 !important;
}}
code, pre {{
    font-family: var(--ns-mono) !important;
    font-size: 0.84rem !important;
}}
code {{
    background: #F1F5F9 !important;
    color: var(--ns-primary-dark) !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
}}
section[data-testid="stSidebar"] {{
    background-color: var(--ns-surface) !important;
    border-right: 1px solid var(--ns-border);
    color: var(--ns-ink) !important;
    font-family: var(--ns-font) !important;
}}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label {{
    font-family: var(--ns-font) !important;
    color: var(--ns-ink);
}}
section[data-testid="stSidebar"] .stRadio > div {{
    gap: 4px;
}}
section[data-testid="stSidebar"] .stRadio label {{
    padding: 6px 10px;
    border-radius: 9px;
    transition: background-color 0.15s ease;
}}
section[data-testid="stSidebar"] .stRadio label:hover {{
    background-color: #F1F5F9;
}}
div[data-testid="stForm"] {{
    background: var(--ns-surface);
    border: 1px solid var(--ns-border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 12px;
}}
input, textarea {{
    font-family: var(--ns-font) !important;
    font-size: var(--ns-text-base) !important;
    color: var(--ns-ink) !important;
    background-color: var(--ns-surface) !important;
}}
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {{
    background-color: var(--ns-surface) !important;
    color: var(--ns-ink) !important;
    border: 1px solid var(--ns-border-strong) !important;
    border-radius: 10px !important;
    font-size: var(--ns-text-base) !important;
}}
div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="textarea"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {{
    border-color: var(--ns-primary) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14) !important;
}}
.stButton > button,
div[data-testid="stFormSubmitButton"] > button {{
    font-family: var(--ns-font) !important;
    font-size: var(--ns-text-base) !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 0.5rem 1rem !important;
    min-height: 40px !important;
    transition: all 0.16s ease !important;
    background-color: #EFF6FF !important;
    color: var(--ns-primary-dark) !important;
    border: 1px solid #BFDBFE !important;
}}
.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {{
    background-color: #DBEAFE !important;
    border-color: #93C5FD !important;
}}
.stButton > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"] {{
    background-color: var(--ns-primary) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.22);
}}
.stButton > button[kind="primary"] p,
div[data-testid="stFormSubmitButton"] > button[kind="primary"] p {{
    color: #FFFFFF !important;
}}
.stButton > button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {{
    background-color: #1D4ED8 !important;
    box-shadow: 0 4px 10px rgba(37, 99, 235, 0.28);
}}
div[data-testid="stMetricLabel"] p {{
    font-size: var(--ns-text-xs) !important;
    font-weight: 600 !important;
    color: var(--ns-ink-subtle) !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}}
div[data-testid="stMetricValue"] {{
    font-family: var(--ns-font) !important;
    font-size: 1.45rem !important;
    font-weight: 750 !important;
    font-variant-numeric: tabular-nums;
    color: var(--ns-ink) !important;
}}
button[data-baseweb="tab"] p {{
    font-family: var(--ns-font) !important;
    font-size: var(--ns-text-base) !important;
    font-weight: 600 !important;
}}
details[data-testid="stExpander"] {{
    background: var(--ns-surface) !important;
    border: 1px solid var(--ns-border) !important;
    border-radius: 12px !important;
}}
.ns-brand-title {{
    font-size: 1.32rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ns-primary-dark);
    line-height: 1.2;
}}
.ns-brand-tagline {{
    font-size: var(--ns-text-xs);
    color: var(--ns-ink-subtle);
    margin-top: 2px;
}}
.ns-hero-title {{
    font-size: var(--ns-text-hero);
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--ns-primary-dark);
    line-height: 1.15;
}}
.ns-hero-tagline {{
    font-size: var(--ns-text-base);
    font-weight: 600;
    color: var(--ns-ink-muted);
    margin-top: 4px;
}}
.ns-hero-subtitle {{
    font-size: var(--ns-text-base);
    color: var(--ns-ink-subtle);
    margin-top: 8px;
}}
.ns-portal-eyebrow {{
    font-size: var(--ns-text-xs);
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 2px;
}}
.ns-portal-user {{
    font-size: var(--ns-text-base);
    font-weight: 700;
    color: var(--ns-ink);
    line-height: 1.3;
}}
.ns-meta {{
    font-size: var(--ns-text-xs);
    color: var(--ns-ink-subtle);
    line-height: 1.4;
}}
.ns-body-sm {{
    font-size: var(--ns-text-sm);
    color: var(--ns-ink-muted);
    line-height: 1.5;
}}
.ns-subgreeting {{
    font-size: var(--ns-text-base);
    color: var(--ns-ink-subtle);
    margin-top: 2px;
    line-height: 1.45;
}}
.ns-card {{
    background: var(--ns-surface);
    border: 1px solid var(--ns-border);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 12px;
}}
.ns-role-card {{
    background: var(--ns-surface);
    border: 1px solid var(--ns-border);
    border-radius: 16px;
    padding: 22px 22px 18px 22px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    min-height: 215px;
    margin-bottom: 12px;
}}
.ns-role-card-title {{
    font-size: var(--ns-text-xl);
    font-weight: 800;
    letter-spacing: -0.015em;
    line-height: 1.25;
}}
.ns-role-card-desc {{
    font-size: var(--ns-text-base);
    color: var(--ns-ink-muted);
    margin-top: 10px;
    line-height: 1.55;
}}
.ns-role-card-list {{
    font-size: var(--ns-text-sm);
    color: var(--ns-ink-subtle);
    margin-top: 12px;
    line-height: 1.55;
}}
.ns-auth-card-title {{
    font-size: var(--ns-text-xl);
    font-weight: 800;
    letter-spacing: -0.015em;
    line-height: 1.25;
}}
.ns-auth-card-desc {{
    font-size: var(--ns-text-sm);
    color: var(--ns-ink-subtle);
    margin-top: 5px;
    line-height: 1.45;
}}
.ns-kpi-card {{
    background: var(--ns-surface);
    border: 1px solid var(--ns-border);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    min-height: 118px;
}}
.ns-kpi-big {{
    font-size: 1.65rem;
    font-weight: 800;
    color: var(--ns-ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}}
.ns-card-title {{
    font-size: var(--ns-text-xs);
    color: var(--ns-ink-subtle);
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 6px;
}}
.ns-card-header {{
    font-size: var(--ns-text-lg);
    font-weight: 700;
    color: var(--ns-ink);
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}}
.ns-badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: var(--ns-text-xs);
    font-weight: 700;
    letter-spacing: 0.02em;
    line-height: 1.3;
}}
.ns-badge-green {{ background: #DCFCE7; color: #166534; }}
.ns-badge-blue  {{ background: #DBEAFE; color: #1E40AF; }}
.ns-badge-amber {{ background: #FEF3C7; color: #92400E; }}
.ns-badge-red   {{ background: #FEE2E2; color: #991B1B; }}
.ns-badge-gray  {{ background: #F1F5F9; color: #475569; }}
.ns-bar-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
    font-size: var(--ns-text-sm);
}}
.ns-bar-label {{
    width: 38%;
    color: #334155;
    font-weight: 500;
}}
.ns-bar-track {{
    width: 48%;
    height: 8px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}}
.ns-bar-fill {{
    height: 100%;
    border-radius: 999px;
}}
.ns-bar-val {{
    width: 12%;
    text-align: right;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--ns-ink);
}}
.ns-alert-box {{
    border-radius: 10px;
    padding: 11px 13px;
    margin-bottom: 8px;
    border-left: 4px solid #3B82F6;
    background: #F8FAFC;
}}
.ns-alert-title {{
    font-size: var(--ns-text-sm);
    font-weight: 700;
    color: var(--ns-ink);
    line-height: 1.35;
}}
.ns-alert-msg {{
    font-size: var(--ns-text-sm);
    color: var(--ns-ink-muted);
    margin-top: 3px;
    line-height: 1.45;
}}
.ns-alert-critical {{ border-left-color: #EF4444; background: #FEF2F2; }}
.ns-alert-warning  {{ border-left-color: #F59E0B; background: #FFFBEB; }}
.ns-alert-info     {{ border-left-color: #3B82F6; background: #EFF6FF; }}
.ns-alert-normal   {{ border-left-color: #10B981; background: #ECFDF5; }}
.ns-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
}}
.ns-patient-pill {{
    background: var(--ns-surface);
    border: 1px solid var(--ns-border);
    border-radius: 12px;
    padding: 10px 12px;
    margin-bottom: 8px;
}}
.ns-patient-pill.active {{
    background: #EFF6FF;
    border-color: #3B82F6;
}}
</style>"""
    st.markdown(css, unsafe_allow_html=True)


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
    return (
        f'<div style="display:inline-flex;align-items:center;justify-content:center;position:relative;width:{size}px;height:{size}px;font-family:{FONT_STACK};">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 90 90">'
        f'<circle cx="45" cy="45" r="{r}" fill="none" stroke="#E2E8F0" stroke-width="8"/>'
        f'<circle cx="45" cy="45" r="{r}" fill="none" stroke="{stroke_color}" stroke-width="8" '
        f'stroke-linecap="round" stroke-dasharray="{circ:.1f}" stroke-dashoffset="{offset:.1f}" transform="rotate(-90 45 45)"/>'
        f'</svg>'
        f'<div style="position:absolute;text-align:center;line-height:1.1;">'
        f'<div style="font-size:{int(size*0.24)}px;font-weight:800;font-variant-numeric:tabular-nums;color:#0F172A;">{pct:.0f}</div>'
        f'<div style="font-size:{int(size*0.12)}px;color:#64748B;">{subtitle}</div>'
        f'</div></div>'
    )
