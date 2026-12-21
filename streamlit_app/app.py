"""Lab Assignment Modul 6 — Multi-Modal ML Studio (100% Streamlit Deployment).

Fast, Responsive, Editorial Flat-Matte Interface integrating all 3 REAL Module 5 models + 1 Extra Model:
- Lazy model loading: landing page & tab switches load ONLY lightweight metadata (<5 ms) for instant navigation.
- Explicit "Mulai Prediksi" buttons on all 4 models so users can comfortably customize inputs before inference.
- Fixed standard-CSS probability bars & SVG radial gauges (immune to DOMPurify custom-property stripping).
- Dark matte native & CSS-enforced text/form inputs (zero unreadable white backgrounds).
- Fluid responsive layout adapting smoothly across desktop, laptop, tablet, and mobile screens.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

# =============================================================================
# Paths, Custom Component Declaration & Page Config
# =============================================================================
APP_DIR = Path(__file__).resolve().parent
LAB_ROOT = APP_DIR.parent
MODELS_ROOT = LAB_ROOT / "models_modul5"
EXTRA_ROOT = LAB_ROOT / "models_extra"
CAROUSEL_COMP_DIR = APP_DIR / "components" / "model_carousel"
HANDOFF_COMP_DIR = APP_DIR / "components" / "crack_handoff"

model_carousel = components.declare_component(
    "model_carousel",
    path=str(CAROUSEL_COMP_DIR),
)
crack_handoff = components.declare_component(
    "crack_handoff",
    path=str(HANDOFF_COMP_DIR),
)

st.set_page_config(
    page_title="ML STUDIO — Modul 6",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# Harmonized Flat-Matte Editorial Palette per Feature (Zero Neon, Zero Glow)
# =============================================================================
PALETTE = {
    "amber": "#D89B4A",
    "amber_cta": "#B87A2F",
    "amber_soft": "#E8BA6D",
    "amber_bg": "#281D14",
    "amber_panel": "#1B1510",
    "emerald": "#4AA88D",
    "emerald_cta": "#357F6A",
    "emerald_soft": "#7CCCB3",
    "emerald_bg": "#132722",
    "emerald_panel": "#101E1B",
    "cobalt": "#5B92EA",
    "cobalt_cta": "#2F66C2",
    "cobalt_soft": "#8DB6F2",
    "cobalt_gold": "#E5B75B",
    "cobalt_bg": "#16233E",
    "cobalt_panel": "#111A2E",
    "berry": "#C86E97",
    "berry_cta": "#9E4C72",
    "berry_soft": "#E1A1BE",
    "berry_bg": "#2A1728",
    "berry_panel": "#1F131E",
}

ICONS = {
    "brand": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "image": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>',
    "text": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "tabular": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "extra": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "sliders": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
    "check": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "play": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
    "info": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
}


def icon_badge(name: str, bg: str, border: str, color: str, size: str = "sm") -> str:
    dim = "36px" if size == "sm" else "44px"
    return (
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:{dim};height:{dim};border-radius:50%;background:{bg};'
        f'border:1px solid {border};color:{color};flex-shrink:0;">'
        f'{ICONS.get(name, "")}</span>'
    )


# =============================================================================
# Global Responsive Editorial Matte CSS (Dark Inputs Enforced, Full-Pill)
# =============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,SOFT,wght@9..144,100,600;9..144,100,700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes barGrowX {
        from { transform: scaleX(0); }
        to   { transform: scaleX(1); }
    }
    @keyframes orbitSpin {
        from { transform: rotate(0deg); }
        to   { transform: rotate(360deg); }
    }
    @keyframes orbitSpinRev {
        from { transform: rotate(360deg); }
        to   { transform: rotate(0deg); }
    }
    @keyframes pulseCore {
        0%, 100% { transform: scale(0.88); opacity: 0.72; }
        50%      { transform: scale(1.12); opacity: 1; }
    }
    @keyframes scanSweep {
        0%   { transform: translateX(-105%); }
        100% { transform: translateX(225%); }
    }
    @keyframes stepPulse {
        0%, 100% { opacity: 0.52; transform: translateY(0); }
        50%      { opacity: 1; transform: translateY(-2px); }
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    section[data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Deep Ink Charcoal-Navy Matte Canvas (#0C1018) with Quiet Concentric Orbit Backdrop */
    [data-testid="stAppViewContainer"], .stApp {
        background-color: #0C1018 !important;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 900' fill='none'%3E%3Ccircle cx='720' cy='470' r='310' stroke='%23FFFFFF' stroke-opacity='0.045' stroke-width='1'/%3E%3Ccircle cx='720' cy='470' r='470' stroke='%23FFFFFF' stroke-opacity='0.038' stroke-width='1'/%3E%3Ccircle cx='720' cy='470' r='640' stroke='%23FFFFFF' stroke-opacity='0.03' stroke-width='1'/%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: center top;
        background-size: cover;
        color: #F2F4F8 !important;
    }

    .block-container {
        padding-top: clamp(0.65rem, 1.4vw, 1.05rem) !important;
        padding-bottom: 2rem !important;
        padding-left: clamp(0.75rem, 2.2vw, 2rem) !important;
        padding-right: clamp(0.75rem, 2.2vw, 2rem) !important;
        max-width: min(1360px, 98vw) !important;
    }

    iframe[title*="model_carousel"] {
        border: none !important;
        border-radius: 0 !important;
        background: #0C1018 !important;
        display: block !important;
        width: 100% !important;
    }
    iframe[title*="crack_handoff"] {
        border: none !important;
        width: 1px !important;
        height: 1px !important;
        min-height: 1px !important;
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        opacity: 0.01 !important;
        margin: 0 !important;
        padding: 0 !important;
        pointer-events: none !important;
        z-index: -1 !important;
    }

    .stApp, .stApp p, .stApp label, .stApp li, .stApp span {
        color: #EDF1F7;
    }
    .stApp h1, .stApp h2, .stApp h3, .serif-heading {
        font-family: 'Fraunces', Georgia, serif !important;
        font-variation-settings: 'SOFT' 100, 'opsz' 36;
        color: #F4F6FA;
    }
    [data-testid="stCaptionContainer"] * {
        color: #93A0B5 !important;
    }

    /* =====================================================================
       DARK MATTE INPUTS ENFORCED (Fixes White Background in Text Area & Inputs!)
       ===================================================================== */
    .stTextArea textarea,
    .stTextInput input,
    .stNumberInput input,
    div[data-baseweb="textarea"],
    div[data-baseweb="textarea"] > textarea,
    div[data-baseweb="base-input"],
    div[data-baseweb="input"],
    div[data-baseweb="input"] > input,
    div[data-baseweb="select"] > div {
        background-color: #141A26 !important;
        color: #F4F6FA !important;
        -webkit-text-fill-color: #F4F6FA !important;
        caret-color: #8DB6F2 !important;
        border-color: rgba(255, 255, 255, 0.14) !important;
        border-radius: 14px !important;
    }
    .stTextArea textarea:focus,
    .stTextInput input:focus,
    .stNumberInput input:focus,
    div[data-baseweb="textarea"]:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        background-color: #172030 !important;
        border-color: rgba(141, 182, 242, 0.48) !important;
        box-shadow: none !important;
    }
    .stTextArea textarea::placeholder,
    .stTextInput input::placeholder {
        color: #79869C !important;
        -webkit-text-fill-color: #79869C !important;
        opacity: 1 !important;
    }
    /* Selectbox dropdown menu popovers */
    ul[role="listbox"],
    div[data-baseweb="popover"] > div,
    div[data-baseweb="menu"] {
        background-color: #141A26 !important;
        color: #F4F6FA !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
    }
    ul[role="listbox"] li,
    li[role="option"] {
        background-color: #141A26 !important;
        color: #EDF1F7 !important;
    }
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #202A3D !important;
        color: #FFFFFF !important;
    }
    /* Number input +/- buttons */
    .stNumberInput button {
        background-color: #1A2233 !important;
        color: #EDF1F7 !important;
        border-color: rgba(255, 255, 255, 0.12) !important;
    }

    /* Brand & Top Status */
    .brand-left {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-icon-box {
        width: 36px;
        height: 36px;
        border-radius: 12px;
        background: #171E2E;
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: #B4C4DC;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .brand-name {
        font-weight: 800;
        font-size: clamp(0.88rem, 1.1vw, 0.98rem);
        letter-spacing: 0.03em;
        color: #F3F5F8;
        line-height: 1.15;
    }
    .brand-sub {
        font-size: clamp(0.68rem, 0.9vw, 0.74rem);
        color: #8693A8;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 0.36rem 0.88rem;
        border-radius: 9999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: #141A26;
        border: 1px solid rgba(255, 255, 255, 0.11);
        color: #D2DBE8 !important;
        white-space: nowrap;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #4AA88D;
    }

    /* Unified Center Top-Nav Pill Capsule */
    .st-key-nav_pill_track {
        background: #141A26;
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 9999px;
        padding: 4px 5px;
    }
    .st-key-nav_pill_track [data-testid="stHorizontalBlock"] {
        gap: 4px !important;
        align-items: center !important;
    }
    .st-key-nav_pill_track div.stButton > button[kind="secondary"] {
        background: transparent !important;
        border-color: transparent !important;
        color: #9AA6BA !important;
    }
    .st-key-nav_pill_track div.stButton > button[kind="secondary"]:hover {
        background: rgba(255, 255, 255, 0.06) !important;
        color: #F2F4F8 !important;
        transform: none !important;
    }
    .st-key-nav_pill_track div.stButton > button[kind="primary"] {
        background: #2F66C2 !important;
        border-color: rgba(255, 255, 255, 0.14) !important;
        color: #FFFFFF !important;
    }

    /* ALL Buttons Strictly Full-Pill */
    div.stButton > button,
    div.stDownloadButton > button {
        background: #141A26;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 9999px !important;
        color: #DCE4F0;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 0.84rem;
        padding: 0.48rem 1.05rem;
        min-height: 40px;
        box-shadow: none !important;
        transition: background 150ms ease, border-color 150ms ease, transform 130ms cubic-bezier(0.22, 1, 0.36, 1), color 150ms ease;
    }
    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: #1D2536;
        border-color: rgba(255, 255, 255, 0.24);
        color: #FFFFFF;
        transform: translateY(-1px);
    }
    div.stButton > button:active,
    div.stDownloadButton > button:active {
        transform: scale(0.96);
        background: var(--theme-bg, #1C2D4C) !important;
        border-color: var(--theme-accent, #5B92EA) !important;
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"] {
        background: var(--theme-cta, #2F66C2) !important;
        color: #FFFFFF !important;
        border: 1.5px solid rgba(255, 255, 255, 0.24) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.1);
        border-color: rgba(255, 255, 255, 0.36) !important;
    }
    div.stButton > button:disabled {
        opacity: 0.55 !important;
        background: #171E2C !important;
        border-color: rgba(255, 255, 255, 0.10) !important;
        color: #9BA7BC !important;
    }

    /* Radio Input Styled as Distinct Matte Full-Pill Choices */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        gap: 8px;
        flex-wrap: wrap;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        background: #141A26;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 9999px;
        padding: 0.34rem 0.85rem 0.34rem 0.55rem;
        margin-right: 0 !important;
        transition: background 150ms ease, border-color 150ms ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
        background: #1B2435;
        border-color: rgba(255, 255, 255, 0.24);
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background: var(--theme-bg, #16233E) !important;
        border: 1.6px solid var(--theme-accent, #5B92EA) !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* Matte Containers, Expanders, Uploaders, Metrics */
    div[data-testid="stForm"],
    details[data-testid="stExpander"],
    div[data-testid="stFileUploader"] > section {
        background: #131823 !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 18px !important;
        box-shadow: none !important;
    }
    div[data-testid="stMetric"] {
        background: #131823;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 18px;
        padding: 0.85rem 1rem;
    }

    .ws-enter { animation: fadeInUp 360ms cubic-bezier(0.22, 1, 0.36, 1) both; }

    .crumb-bar {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 0.82rem;
        color: #8F9BB0;
        padding: 0.35rem 0.92rem;
        border-radius: 9999px;
        background: #141A26;
        border: 1px solid rgba(255, 255, 255, 0.09);
    }
    .crumb-bar strong { color: #F4F6FA; font-weight: 700; }

    .rail-card {
        background: var(--theme-panel, #131823);
        border: 1px solid var(--theme-border-soft, rgba(255, 255, 255, 0.11));
        border-radius: 18px;
        padding: 0.95rem;
        margin-bottom: 0.75rem;
    }
    .rail-sec-label {
        font-size: 0.67rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #79859B !important;
        margin: 0.8rem 0 0.42rem 6px;
    }

    .ws-header {
        background: var(--theme-panel, #131823);
        border: 1px solid var(--theme-border-soft, rgba(255, 255, 255, 0.11));
        border-radius: 20px;
        padding: clamp(0.95rem, 1.5vw, 1.2rem) clamp(1rem, 1.8vw, 1.35rem);
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 14px;
        flex-wrap: wrap;
        animation: fadeInUp 340ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .ws-title {
        font-family: 'Fraunces', Georgia, serif;
        font-variation-settings: 'SOFT' 100, 'opsz' 36;
        font-size: clamp(1.22rem, 1.8vw, 1.48rem);
        font-weight: 600;
        color: #F4F6FA;
        line-height: 1.16;
    }
    .ws-pills { display: flex; gap: 8px; flex-wrap: wrap; }
    .ws-pill {
        background: rgba(8, 12, 20, 0.48);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 9999px;
        padding: 0.38rem 0.9rem;
        text-align: center;
        min-width: 96px;
    }
    .ws-pill-lbl { font-size: 0.62rem; text-transform: uppercase; letter-spacing: 0.08em; color: #8894A9 !important; }
    .ws-pill-val { font-size: 0.86rem; font-weight: 700; color: #F2F4F8 !important; }

    .matte-panel {
        background: #131823;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 18px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.85rem;
    }

    .sec-title {
        display: flex;
        align-items: center;
        gap: 9px;
        font-family: 'Fraunces', Georgia, serif;
        font-variation-settings: 'SOFT' 100, 'opsz' 24;
        font-size: clamp(0.98rem, 1.2vw, 1.06rem);
        font-weight: 600;
        color: #F4F6FA;
        margin: 0 0 0.65rem 0;
    }

    /* Verdict Gauge Card */
    .verdict-card {
        background: var(--theme-panel, #141B29);
        border: 1px solid var(--theme-border-soft, rgba(255, 255, 255, 0.12));
        border-radius: 20px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        display: flex;
        align-items: center;
        gap: 16px;
        flex-wrap: wrap;
        animation: fadeInUp 320ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .gauge-box {
        position: relative;
        width: 100px;
        height: 100px;
        flex-shrink: 0;
    }
    .gauge-box svg { transform: rotate(-90deg); display: block; }
    .gauge-center {
        position: absolute;
        inset: 0;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }
    .gauge-pct { font-size: 1.12rem; font-weight: 800; line-height: 1.1; }
    .gauge-sub { font-size: 0.62rem; text-transform: uppercase; letter-spacing: 0.08em; color: #8F9BB0 !important; }

    /* Probability Bars — Standard CSS width + scaleX animation (100% Immune to DOMPurify!) */
    .pbar-row { margin: 0.62rem 0; }
    .pbar-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .pbar-track {
        width: 100%;
        height: 11px;
        border-radius: 9999px;
        background: #222B3C;
        border: 1px solid rgba(255, 255, 255, 0.06);
        overflow: hidden;
    }
    .pbar-fill {
        height: 100%;
        border-radius: 9999px;
        transform-origin: left center;
        animation: barGrowX 520ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    /* Empty / Ready-to-Predict Placeholder Card */
    .ready-card {
        background: #121722;
        border: 1px dashed rgba(255, 255, 255, 0.16);
        border-radius: 20px;
        padding: 2rem 1.4rem;
        text-align: center;
        margin-top: 0.2rem;
    }
    .ready-title {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.12rem;
        font-weight: 600;
        color: #E8EEF7;
        margin: 0.65rem 0 0.35rem 0;
    }
    .ready-desc {
        font-size: 0.84rem;
        color: #93A0B5 !important;
        line-height: 1.55;
        max-width: 360px;
        margin: 0 auto;
    }

    .stale-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 5px 13px;
        border-radius: 9999px;
        background: rgba(216, 155, 74, 0.16);
        border: 1px solid rgba(216, 155, 74, 0.35);
        color: #ECC078 !important;
        font-size: 0.76rem;
        font-weight: 600;
        margin-bottom: 0.65rem;
    }

    .tok-box {
        background: #101520;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 16px;
        padding: 0.9rem 1.05rem;
        line-height: 1.95;
        font-size: 0.92rem;
        margin-top: 0.45rem;
    }
    .tok-pos { background: rgba(74, 168, 141, 0.24); border: 1px solid rgba(124, 204, 179, 0.34); padding: 2px 9px; border-radius: 9999px; font-weight: 600; color: #A6D9C9 !important; }
    .tok-neg { background: rgba(200, 110, 151, 0.22); border: 1px solid rgba(225, 161, 190, 0.34); padding: 2px 9px; border-radius: 9999px; font-weight: 600; color: #EAB8CE !important; }
    .tok-neu { background: rgba(216, 155, 74, 0.22); border: 1px solid rgba(232, 186, 109, 0.34); padding: 2px 9px; border-radius: 9999px; font-weight: 600; color: #EED09B !important; }

    .badge-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-top: 7px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(8, 12, 20, 0.48);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }

    .hint-strip {
        background: #121722;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 0.65rem 0.9rem;
        font-size: 0.81rem;
        color: #9AA6BA !important;
        margin-bottom: 0.75rem;
        line-height: 1.5;
    }

    .sum-card {
        border-radius: 20px;
        padding: 1.05rem 1.15rem;
        min-height: 158px;
        margin-bottom: 0.6rem;
        transition: transform 160ms ease;
    }
    .sum-card:hover { transform: translateY(-2px); }

    /* =====================================================================
       FRIENDLY MODEL GUIDE CARD (Plain-Indonesian Explanation per Model)
       ===================================================================== */
    .guide-card {
        background: #121824;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 18px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.95rem;
        animation: fadeInUp 340ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .guide-head {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.65rem;
    }
    .guide-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
    }
    .guide-item {
        background: rgba(8, 12, 20, 0.44);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 14px;
        padding: 0.68rem 0.82rem;
    }
    .guide-kicker {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 4px;
    }
    .guide-text {
        font-size: 0.80rem;
        color: #B8C4D6 !important;
        line-height: 1.48;
    }

    /* =====================================================================
       CALM MATTE PREDICTION SCANNER ANIMATION (Zero Neon, Pure Editorial)
       ===================================================================== */
    .pred-anim-card {
        border-radius: 20px;
        padding: 1.55rem 1.3rem;
        text-align: center;
        margin-bottom: 0.85rem;
        animation: fadeInUp 220ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .pred-orb-box {
        position: relative;
        width: 88px;
        height: 88px;
        margin: 0 auto 0.9rem auto;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .pred-ring-outer {
        position: absolute;
        inset: 0;
        animation: orbitSpin 2.4s linear infinite;
    }
    .pred-ring-inner {
        position: absolute;
        inset: 11px;
        animation: orbitSpinRev 1.65s linear infinite;
    }
    .pred-core-dot {
        width: 24px;
        height: 24px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        animation: pulseCore 1.15s ease-in-out infinite;
    }
    .pred-anim-title {
        font-family: 'Fraunces', Georgia, serif;
        font-variation-settings: 'SOFT' 100, 'opsz' 28;
        font-size: 1.16rem;
        font-weight: 600;
        color: #F4F6FA;
        margin-bottom: 0.28rem;
    }
    .pred-anim-sub {
        font-size: 0.81rem;
        color: #A2AFC3 !important;
        margin-bottom: 0.95rem;
        line-height: 1.45;
    }
    .pred-bar-track {
        position: relative;
        width: 100%;
        max-width: 340px;
        height: 8px;
        margin: 0 auto 0.95rem auto;
        border-radius: 9999px;
        background: rgba(255, 255, 255, 0.08);
        overflow: hidden;
    }
    .pred-bar-sweep {
        position: absolute;
        top: 0;
        left: 0;
        width: 44%;
        height: 100%;
        border-radius: 9999px;
        animation: scanSweep 1.15s cubic-bezier(0.4, 0, 0.2, 1) infinite;
    }
    .pred-steps-row {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 7px;
        flex-wrap: wrap;
    }
    .pred-step-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 11px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        background: rgba(8, 12, 20, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: #DCE4F0 !important;
        animation: stepPulse 1.35s ease-in-out infinite;
    }
    .pred-step-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
    }

    .mode-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 11px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        margin: 2px 0 8px 0;
    }

    /* Responsive Breakpoints (Tablet & Mobile) */
    @media (max-width: 900px) {
        .ws-header { flex-direction: column; align-items: flex-start; }
        .ws-pills { width: 100%; }
        .ws-pill { flex: 1 1 90px; }
        .guide-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 640px) {
        .verdict-card { flex-direction: column; text-align: center; justify-content: center; }
        .status-pill { font-size: 0.72rem; padding: 0.3rem 0.72rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Ultra-Fast Metadata Loader (Runs Instantly on Boot — Zero Heavy ML Imports!)
# =============================================================================
@st.cache_data(show_spinner=False)
def load_all_metadata() -> tuple[dict, dict, dict, dict]:
    with open(MODELS_ROOT / "image" / "metadata.json", "r", encoding="utf-8") as f:
        img_m = json.load(f)
    with open(MODELS_ROOT / "text" / "metadata.json", "r", encoding="utf-8") as f:
        txt_m = json.load(f)
    with open(MODELS_ROOT / "tabular" / "metadata.json", "r", encoding="utf-8") as f:
        tab_m = json.load(f)
    with open(EXTRA_ROOT / "metadata.json", "r", encoding="utf-8") as f:
        ext_m = json.load(f)
    return img_m, txt_m, tab_m, ext_m


# =============================================================================
# Lazy Cached Model Loaders (Loaded Only When User Clicks Start Prediction!)
# =============================================================================
@st.cache_resource(show_spinner="Memuat bobot MobileNetV2...")
def load_image_model():
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    img_dir = MODELS_ROOT / "image"
    ckpt = torch.load(img_dir / "mobilenetv2_rps.pt", map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    dropout_p = float(ckpt.get("dropout", 0.3))
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(1280, len(class_names)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize(mean=ckpt["mean"], std=ckpt["std"]),
        ]
    )
    return model, preprocess


@st.cache_resource(show_spinner="Memuat bobot Fine-Tuned BERT...")
def load_text_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    bert_dir = MODELS_ROOT / "text" / "bert_sentiment"
    tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="Memuat bobot PyTorch TabNet...")
def load_tabular_model():
    import joblib
    from pytorch_tabnet.tab_model import TabNetClassifier

    tab_dir = MODELS_ROOT / "tabular"
    prep = joblib.load(tab_dir / "tabular_preprocessors.pkl")
    clf = TabNetClassifier()
    clf.load_model(str(tab_dir / "tabnet_adult_income.zip"))
    return prep, clf


@st.cache_resource(show_spinner="Memuat bobot Breast Cancer Diagnostic...")
def load_extra_model():
    import joblib

    scaler = joblib.load(EXTRA_ROOT / "scaler.pkl")
    clf = joblib.load(EXTRA_ROOT / "extra_model.pkl")
    return scaler, clf


# =============================================================================
# Real Model Inference Helpers (Optimized Single-Pass)
# =============================================================================
def predict_image(img: Image.Image, class_names: list[str]):
    import torch

    model, preprocess = load_image_model()
    rgb_img = img.convert("RGB")
    tensor = preprocess(rgb_img).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    pred_idx = int(np.argmax(probs))
    return class_names[pred_idx], probs.tolist(), rgb_img.resize((160, 160))


def predict_text_bert(texts: list[str], max_length: int = 128) -> np.ndarray:
    import torch

    if not texts:
        return np.zeros((0, 3), dtype=np.float32)
    tokenizer, model = load_text_model()
    cleaned = [str(t).strip() if str(t).strip() else "empty" for t in texts]
    all_probs = []
    with torch.no_grad():
        for start in range(0, len(cleaned), 32):
            batch_txt = cleaned[start : start + 32]
            enc = tokenizer(
                batch_txt,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            all_probs.append(torch.softmax(logits, dim=-1).numpy())
    return np.vstack(all_probs)


def explain_bert_tokens(raw_text: str, base_probs: np.ndarray, max_length: int = 128):
    stop_w = {
        "the", "and", "for", "with", "this", "that", "from", "have", "has", "had",
        "was", "were", "are", "you", "your", "they", "them", "its", "it's", "our",
    }
    tokens = re.findall(r"[A-Za-z0-9']+|\W+", raw_text)
    word_positions = [
        i for i, tok in enumerate(tokens)
        if re.match(r"^[A-Za-z0-9']+$", tok) and len(tok) >= 3 and tok.lower() not in stop_w
    ]
    pred_idx = int(np.argmax(base_probs))
    if not word_positions:
        return html.escape(raw_text), []

    eval_positions = word_positions[:14]
    occluded_texts = []
    for pos in eval_positions:
        occluded = "".join(tok for idx, tok in enumerate(tokens) if idx != pos).strip()
        occluded_texts.append(occluded if occluded else "empty")

    occ_probs = predict_text_bert(occluded_texts, max_length=max_length)
    deltas = base_probs[pred_idx] - occ_probs[:, pred_idx]
    class_deltas = base_probs[None, :] - occ_probs

    pos_to_info = {}
    contribs = []
    for idx_in_batch, pos in enumerate(eval_positions):
        word = tokens[pos]
        d_neg, d_neu, d_pos = class_deltas[idx_in_batch]
        best_cls = int(np.argmax([d_neg, d_neu, d_pos]))
        best_gain = float([d_neg, d_neu, d_pos][best_cls])
        pos_to_info[pos] = (best_cls, best_gain)
        contribs.append(
            {
                "Kata": word,
                "Dampak pada Prediksi": round(float(deltas[idx_in_batch]), 4),
                "Arah Sentimen": ["negative", "neutral", "positive"][best_cls],
            }
        )

    rendered = []
    for idx, tok in enumerate(tokens):
        if idx in pos_to_info:
            cls_i, gain = pos_to_info[idx]
            if gain >= 0.035:
                css_cls = {0: "tok-neg", 1: "tok-neu", 2: "tok-pos"}[cls_i]
                cname = ["Negative", "Neutral", "Positive"][cls_i]
                rendered.append(
                    f'<span class="{css_cls}" title="{cname} (+{gain * 100:.1f}% prob)">{html.escape(tok)}</span>'
                )
                continue
        rendered.append(html.escape(tok))

    contribs.sort(key=lambda r: r["Dampak pada Prediksi"], reverse=True)
    return "".join(rendered), contribs


def encode_tabular_matrix(df_in: pd.DataFrame, prep: dict) -> np.ndarray:
    df_proc = df_in[prep["feature_cols"]].copy()
    for col in prep["cat_cols"]:
        le = prep["encoders"][col]
        valid = set(le.classes_)
        df_proc[col] = (
            df_proc[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .apply(lambda v: v if v in valid else "Unknown")
        )
        df_proc[col] = le.transform(df_proc[col])

    for col in prep["num_cols"]:
        df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce").fillna(0)

    X_mat = df_proc[prep["feature_cols"]].values.astype(np.float64)
    num_idx = prep.get("num_idx", [prep["feature_cols"].index(c) for c in prep["num_cols"]])
    X_mat[:, num_idx] = prep["scaler"].transform(X_mat[:, num_idx])
    return X_mat


def predict_tabular_df(df_in: pd.DataFrame, return_explain: bool = False):
    prep, clf = load_tabular_model()
    X_mat = encode_tabular_matrix(df_in, prep)
    probs = clf.predict_proba(X_mat)
    preds = (probs[:, 1] >= 0.5).astype(int)
    out = df_in.copy()
    out["prediction"] = [">50K" if int(p) == 1 else "<=50K" for p in preds]
    out["prob_<=50K"] = np.round(probs[:, 0], 4)
    out["prob_>50K"] = np.round(probs[:, 1], 4)
    if return_explain:
        exp_mat, _ = clf.explain(X_mat)
        return out, exp_mat
    return out


def predict_extra_df(df_in: pd.DataFrame, meta: dict) -> pd.DataFrame:
    scaler, clf = load_extra_model()
    feat_cols = meta["feature_names"]
    class_names = meta["class_names"]
    df_proc = df_in[feat_cols].apply(pd.to_numeric, errors="coerce")
    for col in feat_cols:
        df_proc[col] = df_proc[col].fillna(meta["feature_stats"][col]["mean"])
    scaled = scaler.transform(df_proc)
    probs = clf.predict_proba(scaled)
    preds = np.argmax(probs, axis=1)

    out = df_in.copy()
    out["prediction"] = [class_names[int(p)] for p in preds]
    out["prob_malignant"] = np.round(probs[:, 0], 4)
    out["prob_benign"] = np.round(probs[:, 1], 4)
    out["confidence"] = np.round(np.max(probs, axis=1), 4)
    return out


# =============================================================================
# Visual Helpers (Bulletproof HTML — Zero Stripped CSS Vars, Zero 4-Space Indent!)
# =============================================================================
def render_verdict_gauge(
    confidence: float,
    eyebrow: str,
    verdict: str,
    accent: str,
    sub_html: str = "",
) -> None:
    pct = max(0.0, min(100.0, float(confidence) * 100.0))
    radius = 40.0
    circ = 2.0 * np.pi * radius
    target_offset = circ * (1.0 - pct / 100.0)
    html_str = (
        '<div class="verdict-card">'
        '<div class="gauge-box">'
        '<svg width="100" height="100" viewBox="0 0 100 100">'
        f'<circle cx="50" cy="50" r="{radius}" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="8"></circle>'
        f'<circle cx="50" cy="50" r="{radius}" fill="none" stroke="{accent}" stroke-width="8" '
        f'stroke-linecap="round" stroke-dasharray="{circ:.2f}" stroke-dashoffset="{target_offset:.2f}"></circle>'
        "</svg>"
        '<div class="gauge-center">'
        f'<span class="gauge-pct" style="color:{accent};">{pct:.1f}%</span>'
        '<span class="gauge-sub">Yakin</span>'
        "</div></div>"
        '<div style="flex:1;min-width:165px;">'
        f'<div style="font-size:0.71rem;text-transform:uppercase;letter-spacing:0.09em;color:#8F9BB0;font-weight:700;">{html.escape(eyebrow)}</div>'
        f'<div class="serif-heading" style="font-size:1.68rem;font-weight:600;line-height:1.15;color:#F4F6FA;margin-top:3px;">{html.escape(verdict)}</div>'
        f"{sub_html}"
        "</div></div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_prob_bars(items: list[tuple[str, float, str]], title: str = "Distribusi Probabilitas") -> None:
    rows = []
    for label, prob, color in items:
        pct = max(0.0, min(100.0, float(prob) * 100.0))
        vis_w = max(pct, 1.2) if pct > 0.05 else 0.0
        rows.append(
            '<div class="pbar-row">'
            '<div class="pbar-head">'
            f'<span style="color:#DCE4F0;">{html.escape(label)}</span>'
            f'<span style="color:#F4F6FA;font-variant-numeric:tabular-nums;">{pct:.2f}%</span>'
            "</div>"
            '<div class="pbar-track">'
            f'<div class="pbar-fill" style="width:{vis_w:.2f}%;background:{color};"></div>'
            "</div></div>"
        )
    html_str = (
        '<div class="matte-panel">'
        f'<div style="font-size:0.84rem;font-weight:700;color:#C8D3E4;margin-bottom:0.55rem;">{html.escape(title)}</div>'
        f'{"".join(rows)}'
        "</div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_ready_placeholder(card: dict, action_name: str) -> None:
    html_str = (
        '<div class="ready-card">'
        f'{icon_badge("play", card["bg"], card["border_soft"], card["accent_soft"], "md")}'
        '<div class="ready-title">Siap Menjalankan Prediksi</div>'
        f'<p class="ready-desc">Atur input kustom atau pilih preset cepat di panel kiri, lalu tekan tombol '
        f'<strong style="color:#F4F6FA;">{html.escape(action_name)}</strong> untuk melihat hasil prediksi &amp; probabilitas dari model asli.</p>'
        "</div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_model_guide(card: dict) -> None:
    g = card["guide"]
    html_str = (
        f'<div class="guide-card" style="border-color:{card["border_soft"]};">'
        f'<div class="guide-head" style="color:{card["accent_soft"]};">'
        f'{ICONS["info"]}<span>Panduan Singkat — Apa yang Dilakukan Model Ini?</span>'
        "</div>"
        '<div class="guide-grid">'
        '<div class="guide-item">'
        f'<div class="guide-kicker" style="color:{card["accent_soft"]};">1. Fungsi Model</div>'
        f'<div class="guide-text">{html.escape(g["fungsi"])}</div>'
        "</div>"
        '<div class="guide-item">'
        f'<div class="guide-kicker" style="color:{card["accent_soft"]};">2. Cara Mencoba</div>'
        f'<div class="guide-text">{html.escape(g["cara"])}</div>'
        "</div>"
        '<div class="guide-item">'
        f'<div class="guide-kicker" style="color:{card["accent_soft"]};">3. Arti Output</div>'
        f'<div class="guide-text">{html.escape(g["hasil"])}</div>'
        "</div>"
        "</div></div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_predicting_animation(
    slot,
    card: dict,
    custom_title: str = "",
    custom_sub: str = "",
) -> None:
    title = custom_title or card["anim_title"]
    sub = custom_sub or card["anim_sub"]
    accent = card["accent"]
    accent_soft = card["accent_soft"]
    bg = card["bg"]
    border_soft = card["border_soft"]
    steps_html = "".join(
        f'<span class="pred-step-pill" style="animation-delay:{idx * 0.22:.2f}s;border-color:{border_soft};">'
        f'<span class="pred-step-dot" style="background:{accent};"></span>'
        f'{html.escape(st_lbl)}</span>'
        for idx, st_lbl in enumerate(card["anim_steps"])
    )
    html_str = (
        f'<div class="pred-anim-card" style="background:{bg};border:1px solid {border_soft};">'
        '<div class="pred-orb-box">'
        '<svg class="pred-ring-outer" width="88" height="88" viewBox="0 0 88 88">'
        f'<circle cx="44" cy="44" r="39" fill="none" stroke="{accent}" stroke-opacity="0.28" stroke-width="2" stroke-dasharray="10 8"></circle>'
        f'<circle cx="44" cy="44" r="39" fill="none" stroke="{accent}" stroke-width="2.6" stroke-linecap="round" stroke-dasharray="58 190"></circle>'
        "</svg>"
        '<svg class="pred-ring-inner" width="66" height="66" viewBox="0 0 66 66">'
        f'<circle cx="33" cy="33" r="27" fill="none" stroke="{accent_soft}" stroke-opacity="0.45" stroke-width="2" stroke-linecap="round" stroke-dasharray="36 135"></circle>'
        "</svg>"
        f'<span class="pred-core-dot" style="background:{accent};color:#0C1018;">'
        f'{ICONS.get(card["icon"], "")}</span>'
        "</div>"
        f'<div class="pred-anim-title">{html.escape(title)}</div>'
        f'<div class="pred-anim-sub">{html.escape(sub)}</div>'
        '<div class="pred-bar-track">'
        f'<div class="pred-bar-sweep" style="background:{accent};"></div>'
        "</div>"
        f'<div class="pred-steps-row">{steps_html}</div>'
        "</div>"
    )
    slot.markdown(html_str, unsafe_allow_html=True)


def inject_dynamic_css(rules: list[str]) -> None:
    if rules:
        st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)


def style_matte_ax(fig, ax) -> None:
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.tick_params(colors="#A6B2C5")
    ax.xaxis.label.set_color("#A6B2C5")
    ax.yaxis.label.set_color("#A6B2C5")
    ax.title.set_color("#F2F4F8")
    for spine in ax.spines.values():
        spine.set_color("#475569")
        spine.set_alpha(0.32)


def plot_confusion_matrix(cm: list[list[int]], labels: list[str], title: str, cmap: str = "Blues"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 3.7))
    arr = np.array(cm)
    im = ax.imshow(arr, cmap=cmap)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=16)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title, fontweight="bold")
    style_matte_ax(fig, ax)

    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "#ffffff" if arr[i, j] >= thresh else "#0f172a"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontweight="bold", fontsize=11)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#A6B2C5")
    plt.setp(cbar.ax.get_yticklabels(), color="#A6B2C5")
    fig.tight_layout()
    return fig


# =============================================================================
# Load Lightweight Metadata Only (Instant Boot!)
# =============================================================================
img_meta, txt_meta, tab_meta, extra_meta = load_all_metadata()

MODEL_ORDER = ["image", "text", "tabular", "extra"]

MODEL_CARDS = {
    "image": {
        "key": "image",
        "num": "01",
        "icon": "image",
        "bg": PALETTE["amber_bg"],
        "panel": PALETTE["amber_panel"],
        "accent": PALETTE["amber"],
        "accent_soft": PALETTE["amber_soft"],
        "cta": PALETTE["amber_cta"],
        "border_soft": "rgba(216, 155, 74, 0.30)",
        "tag": "TASK 01 • VISION",
        "short_name": "Image (RPS)",
        "title": "Rock Paper Scissors",
        "hint": "Deteksi gestur tangan Batu, Kertas, atau Gunting dari foto.",
        "subtitle": "MobileNetV2 Transfer Learning (2.520 gambar). Mengenali gestur tangan Batu, Kertas, atau Gunting secara otomatis dari foto.",
        "desc": "Mengenali bentuk tangan Batu (Rock), Kertas (Paper), atau Gunting (Scissors) dari foto atau kamera.",
        "acc": f"{img_meta['accuracy'] * 100:.2f}%",
        "input_mode": "Gambar / Kamera",
        "guide": {
            "fungsi": "Mengklasifikasikan foto tangan Anda ke dalam 3 gestur: Rock (Batu), Paper (Kertas), atau Scissors (Gunting) menggunakan jaringan neural MobileNetV2.",
            "cara": "Pilih salah satu contoh di Galeri Contoh, unggah foto tangan Anda sendiri, atau ambil langsung dari kamera, lalu klik tombol Mulai Prediksi Gambar.",
            "hasil": "Menampilkan gestur terdeteksi, persentase keyakinan (0–100%), serta perbandingan peluang ketiga kelas gestur.",
        },
        "anim_title": "Memindai Gestur Tangan...",
        "anim_sub": "MobileNetV2 sedang mengekstraksi fitur visual dari gambar 160×160 RGB.",
        "anim_steps": ["1. Resize 160×160 RGB", "2. MobileNetV2 Backbone", "3. Softmax 3 Kelas"],
        "pills": [
            ("Akurasi", f"{img_meta['accuracy'] * 100:.2f}%"),
            ("F1 Macro", f"{img_meta['f1_macro']:.4f}"),
            ("Dataset", "2.520 Gambar"),
        ],
    },
    "text": {
        "key": "text",
        "num": "02",
        "icon": "text",
        "bg": PALETTE["emerald_bg"],
        "panel": PALETTE["emerald_panel"],
        "accent": PALETTE["emerald"],
        "accent_soft": PALETTE["emerald_soft"],
        "cta": PALETTE["emerald_cta"],
        "border_soft": "rgba(74, 168, 141, 0.30)",
        "tag": "TASK 02 • NLP",
        "short_name": "Text (Sentiment)",
        "title": "Sentiment Analysis",
        "hint": "Tentukan nada ulasan produk: Positif, Netral, atau Negatif.",
        "subtitle": "Fine-Tuned BERT pada 13.100 ulasan produk riil. Membaca konteks kalimat ulasan untuk menebak apakah pelanggan puas, netral, atau kecewa.",
        "desc": "Membaca ulasan produk berbahasa Inggris untuk menilai apakah sentimennya Positif, Netral, atau Negatif.",
        "acc": f"{txt_meta['accuracy'] * 100:.2f}%",
        "input_mode": "Teks / CSV",
        "guide": {
            "fungsi": "Menganalisis nada dan emosi dari teks ulasan produk berbahasa Inggris (Positif, Netral, atau Negatif) dengan model Transformer BERT yang sudah di-fine-tune.",
            "cara": "Klik salah satu tombol preset contoh (Positif/Netral/Negatif) atau ketik kalimat ulasan Bahasa Inggris Anda sendiri, lalu klik Mulai Prediksi Sentimen.",
            "hasil": "Menampilkan kategori sentimen, distribusi probabilitas 3 kelas, jumlah token WordPiece, dan sorotan kata paling berpengaruh (opsional).",
        },
        "anim_title": "Menganalisis Konteks Ulasan...",
        "anim_sub": "Fine-Tuned BERT sedang memproses token WordPiece dan relasi antar kata.",
        "anim_steps": ["1. WordPiece Tokenize", "2. BERT Attention", "3. Softmax Sentimen"],
        "pills": [
            ("Akurasi", f"{txt_meta['accuracy'] * 100:.2f}%"),
            ("F1 Macro", f"{txt_meta['f1_macro']:.4f}"),
            ("Arsitektur", "BERT Transformer"),
        ],
    },
    "tabular": {
        "key": "tabular",
        "num": "03",
        "icon": "tabular",
        "bg": PALETTE["cobalt_bg"],
        "panel": PALETTE["cobalt_panel"],
        "accent": PALETTE["cobalt"],
        "accent_soft": PALETTE["cobalt_soft"],
        "cta": PALETTE["cobalt_cta"],
        "border_soft": "rgba(91, 146, 234, 0.30)",
        "tag": "TASK 03 • TABULAR",
        "short_name": "Tabular (Income)",
        "title": "Adult Income Census",
        "hint": "Estimasi kategori gaji <=50K atau >50K dari profil sensus.",
        "subtitle": "PyTorch TabNet 2-tahap (Pretraining + Fine-Tuning). Memperkirakan apakah profil demografis seseorang berpenghasilan <=50K atau >50K USD/tahun.",
        "desc": "Memperkirakan kategori penghasilan tahunan (<=50K atau >50K USD) dari data usia, pendidikan, pekerjaan, & jam kerja.",
        "acc": f"{tab_meta['accuracy'] * 100:.2f}%",
        "input_mode": "Profil / CSV",
        "guide": {
            "fungsi": "Memprediksi golongan penghasilan tahunan (<=50K atau >50K USD) berdasarkan 14 data profil sensus seperti usia, pendidikan, pekerjaan, dan jam kerja.",
            "cara": "Pilih preset cepat (Profil >50K, <=50K, atau Borderline) atau ubah slider & dropdown secara bebas, lalu klik Mulai Prediksi Penghasilan.",
            "hasil": "Menampilkan estimasi kategori gaji, probabilitas masing-masing golongan, dan fitur profil mana yang paling diperhatikan Attention Mask TabNet.",
        },
        "anim_title": "Menghitung Attention Mask TabNet...",
        "anim_sub": "PyTorch TabNet sedang menyeleksi fitur sensus paling berpengaruh di 4 tahap keputusan.",
        "anim_steps": ["1. Encode & Scale 14 Fitur", "2. 4-Step Attention Mask", "3. Probabilitas Gaji"],
        "pills": [
            ("Akurasi", f"{tab_meta['accuracy'] * 100:.2f}%"),
            ("ROC-AUC", f"{tab_meta['roc_auc']:.4f}"),
            ("Arsitektur", "PyTorch TabNet"),
        ],
    },
    "extra": {
        "key": "extra",
        "num": "04",
        "icon": "extra",
        "bg": PALETTE["berry_bg"],
        "panel": PALETTE["berry_panel"],
        "accent": PALETTE["berry"],
        "accent_soft": PALETTE["berry_soft"],
        "cta": PALETTE["berry_cta"],
        "border_soft": "rgba(200, 110, 151, 0.30)",
        "tag": "EXTRA • CLINICAL",
        "short_name": "Clinical (Cancer)",
        "title": "Breast Cancer Diagnostic",
        "hint": "Klasifikasi profil sel tumor Jinak (Benign) vs Ganas (Malignant).",
        "subtitle": "Klasifikasi diagnostik tumor (Benign/Jinak vs Malignant/Ganas) berdasarkan 30 pengukuran mikroskopis inti sel (demo edukasi Machine Learning).",
        "desc": "Mengklasifikasikan profil pengukuran inti sel tumor ke kategori Jinak (Benign) atau Ganas (Malignant).",
        "acc": f"{extra_meta['best_metrics']['accuracy'] * 100:.2f}%",
        "input_mode": "Slider / CSV",
        "guide": {
            "fungsi": "Membedakan profil sel tumor payudara Jinak (Benign) vs Ganas (Malignant) dari 30 parameter ukuran, tekstur, dan bentuk inti sel (khusus demo edukasi ML).",
            "cara": "Klik preset contoh kasus (Benign, Malignant, atau Borderline) atau geser slider fitur medis sesuai keinginan, lalu klik Mulai Prediksi Diagnostik.",
            "hasil": "Menampilkan hasil Benign/Malignant, level risiko, probabilitas diagnostik, dan grafik kedekatan tiap parameter terhadap profil Malignant.",
        },
        "anim_title": "Menganalisis 30 Parameter Klinis...",
        "anim_sub": "StandardScaler & model klasifikasi sedang mengevaluasi profil risiko sel pasien.",
        "anim_steps": ["1. StandardScaler 30 Fitur", "2. Model Klasifikasi", "3. Skor Risiko Klinis"],
        "pills": [
            ("Akurasi", f"{extra_meta['best_metrics']['accuracy'] * 100:.2f}%"),
            ("ROC-AUC", f"{extra_meta['best_metrics']['roc_auc']:.4f}"),
            ("Model", extra_meta["best_model_name"]),
        ],
    },
}

# =============================================================================
# Session State Initialization
# =============================================================================
if "app_view" not in st.session_state:
    st.session_state.app_view = "carousel"
if "carousel_idx" not in st.session_state:
    st.session_state.carousel_idx = 2
if "active_model" not in st.session_state:
    st.session_state.active_model = "tabular"
if "feature_subtab" not in st.session_state:
    st.session_state.feature_subtab = "try"
if "last_carousel_event_id" not in st.session_state:
    st.session_state.last_carousel_event_id = None


def preload_model_silent(model_key: str) -> None:
    """Warm up the selected model's @st.cache_resource weights behind the cracked overlay."""
    try:
        if model_key == "image":
            load_image_model()
        elif model_key == "text":
            load_text_model()
        elif model_key == "tabular":
            load_tabular_model()
        elif model_key == "extra":
            load_extra_model()
    except Exception:
        pass


def switch_feature_direct(model_key: str, from_crack: bool = False, event_id: str | None = None) -> None:
    st.session_state.active_model = model_key
    st.session_state.carousel_idx = MODEL_ORDER.index(model_key)
    st.session_state.feature_subtab = "try"
    st.session_state.app_view = "feature"
    if from_crack and event_id:
        st.session_state["crack_handoff"] = {
            "stage": "cracked_ready",
            "model_id": model_key,
            "event_id": str(event_id),
        }
    else:
        st.session_state.pop("crack_handoff", None)
    st.rerun()


def go_home_carousel() -> None:
    st.session_state.pop("crack_handoff", None)
    st.session_state.app_view = "carousel"
    st.rerun()


if st.session_state.app_view == "feature":
    _ac = MODEL_CARDS[st.session_state.active_model]
    _ak = st.session_state.active_model
    _st = st.session_state.feature_subtab
    st.markdown(
        f"<style>"
        f":root{{"
        f"--theme-cta:{_ac['cta']};"
        f"--theme-accent:{_ac['accent']};"
        f"--theme-accent-soft:{_ac['accent_soft']};"
        f"--theme-bg:{_ac['bg']};"
        f"--theme-panel:{_ac['panel']};"
        f"--theme-border-soft:{_ac['border_soft']};"
        f"}}"
        f".st-key-rail_tab_{_st} button{{"
        f"background:{_ac['cta']} !important;"
        f"border:1.8px solid {_ac['accent_soft']} !important;"
        f"color:#FFFFFF !important;font-weight:700 !important;"
        f"}}"
        f".st-key-rail_switch_{_ak} button,"
        f".st-key-rail_switch_{_ak} button:disabled{{"
        f"opacity:1 !important;"
        f"background:{_ac['bg']} !important;"
        f"border:1.8px solid {_ac['accent']} !important;"
        f"color:#FFFFFF !important;font-weight:700 !important;"
        f"}}"
        f"</style>",
        unsafe_allow_html=True,
    )


# =============================================================================
# Persistent Minimal Responsive Top Navbar
# =============================================================================
nav_left, nav_center_wrap, nav_right = st.columns([2.2, 1.9, 1.7], vertical_alignment="center")
with nav_left:
    st.markdown(
        f'<div class="brand-left"><span class="brand-icon-box">{ICONS["brand"]}</span>'
        '<div><div class="brand-name">ML STUDIO</div>'
        '<div class="brand-sub">Modul 6 &bull; Web Model Deployment</div></div></div>',
        unsafe_allow_html=True,
    )
with nav_center_wrap:
    with st.container(key="nav_pill_track"):
        nc1, nc2 = st.columns(2, gap="small")
        with nc1:
            if st.button(
                "Pilih Fitur",
                key="top_btn_carousel",
                use_container_width=True,
                type="primary" if st.session_state.app_view == "carousel" else "secondary",
            ):
                go_home_carousel()
        with nc2:
            if st.button(
                "Ringkasan Model",
                key="top_btn_summary",
                use_container_width=True,
                type="primary" if st.session_state.app_view == "summary" else "secondary",
            ):
                st.session_state.pop("crack_handoff", None)
                st.session_state.app_view = "summary"
                st.rerun()
with nav_right:
    st.markdown(
        '<div style="display:flex;justify-content:flex-end;">'
        '<span class="status-pill"><span class="status-dot"></span>4 Model Aktif</span></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    "<hr style='border:none;border-top:1px solid rgba(255,255,255,0.07);margin:0.45rem 0 0.35rem 0;'>",
    unsafe_allow_html=True,
)


# =============================================================================
# SCREEN 01: ORNAMENTAL COLLECTIBLE CAROUSEL (INSTANT — ZERO HEAVY MODEL LOAD)
# =============================================================================
if st.session_state.app_view == "carousel":
    carousel_payload = [
        {
            "id": MODEL_CARDS[k]["key"],
            "num": MODEL_CARDS[k]["num"],
            "short_name": MODEL_CARDS[k]["short_name"],
            "title": MODEL_CARDS[k]["title"],
            "tag": MODEL_CARDS[k]["tag"],
            "hint": MODEL_CARDS[k]["hint"],
            "acc": MODEL_CARDS[k]["acc"],
            "input_mode": MODEL_CARDS[k]["input_mode"],
        }
        for k in MODEL_ORDER
    ]

    comp_val = model_carousel(
        models=carousel_payload,
        initial_index=int(st.session_state.carousel_idx),
        key="ml_studio_ornamental_carousel",
        default=None,
    )

    if isinstance(comp_val, dict):
        ev_id = comp_val.get("event_id")
        if ev_id and ev_id != st.session_state.get("last_carousel_event_id"):
            st.session_state["last_carousel_event_id"] = ev_id
            if comp_val.get("action") == "open_model":
                chosen_id = comp_val.get("model_id")
                if chosen_id in MODEL_CARDS:
                    switch_feature_direct(chosen_id, from_crack=True, event_id=str(ev_id))


# =============================================================================
# VIEW: RINGKASAN 4 MODEL (INSTANT — METADATA ONLY)
# =============================================================================
elif st.session_state.app_view == "summary":
    h_left, h_right = st.columns([3.7, 1.1], vertical_alignment="center")
    with h_left:
        st.markdown(
            '<div class="crumb-bar">Beranda &nbsp;&rsaquo;&nbsp; <strong>Ringkasan 4 Model</strong></div>',
            unsafe_allow_html=True,
        )
    with h_right:
        if st.button("← Kembali ke Fitur", key="sum_back_btn", use_container_width=True):
            go_home_carousel()

    st.markdown(
        '<div class="ws-header" style="margin-top:0.55rem;">'
        '<div><div class="ws-title">Ringkasan Artefak &amp; Performa Model</div>'
        '<div style="font-size:0.85rem;color:#98A3B6;margin-top:4px;">'
        'Keempat model dimuat <em>on-demand</em> dengan <code>@st.cache_resource</code> agar navigasi tetap cepat dan bobot asli langsung siap dipakai.'
        "</div></div></div>",
        unsafe_allow_html=True,
    )

    summary_rows = [
        {
            "Task": "01 — Image (RPS)",
            "Dataset": img_meta["dataset_name"],
            "Preprocessing": "Resize 160x160 RGB + ImageNet Norm",
            "Model": img_meta["model_name"],
            "Akurasi Test": f"{img_meta['accuracy'] * 100:.2f}%",
        },
        {
            "Task": "02 — Text (Sentiment)",
            "Dataset": txt_meta["dataset_name"],
            "Preprocessing": f"BERT WordPiece Tokenizer (max_len={txt_meta.get('max_length', 128)})",
            "Model": txt_meta["model_name"],
            "Akurasi Test": f"{txt_meta['accuracy'] * 100:.2f}%",
        },
        {
            "Task": "03 — Tabular (Income)",
            "Dataset": tab_meta["dataset_name"],
            "Preprocessing": "LabelEncoder (Unknown) + StandardScaler (.pkl)",
            "Model": tab_meta["model_name"],
            "Akurasi Test": f"{tab_meta['accuracy'] * 100:.2f}%",
        },
        {
            "Task": "04 — Extra Model",
            "Dataset": extra_meta["dataset_name"],
            "Preprocessing": "StandardScaler 30 Fitur (.pkl)",
            "Model": extra_meta["best_model_name"],
            "Akurasi Test": f"{extra_meta['best_metrics']['accuracy'] * 100:.2f}%",
        },
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    inject_dynamic_css(
        [
            f".st-key-sum_open_{k} button{{background:{MODEL_CARDS[k]['bg']} !important;border:1.4px solid {MODEL_CARDS[k]['accent']} !important;color:#F4F6FA !important;}}"
            f".st-key-sum_open_{k} button:hover{{background:{MODEL_CARDS[k]['cta']} !important;color:#FFFFFF !important;}}"
            for k in MODEL_ORDER
        ]
    )
    scols = st.columns(4, gap="medium")
    for idx, mkey in enumerate(MODEL_ORDER):
        mc = MODEL_CARDS[mkey]
        with scols[idx]:
            st.markdown(
                f'<div class="sum-card" style="background:{mc["bg"]};border:1px solid {mc["border_soft"]};">'
                '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">'
                f'{icon_badge(mc["icon"], "rgba(8,12,20,0.42)", mc["border_soft"], mc["accent_soft"], "sm")}'
                f'<span style="font-size:0.78rem;font-weight:700;padding:4px 11px;border-radius:9999px;background:rgba(8,12,20,0.42);border:1px solid rgba(255,255,255,0.10);color:#F2F4F8;">{html.escape(mc["acc"])}</span>'
                "</div>"
                f'<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.09em;text-transform:uppercase;color:{mc["accent_soft"]};">{html.escape(mc["tag"])}</div>'
                f'<div class="serif-heading" style="font-size:1.1rem;font-weight:600;margin:3px 0 6px 0;color:#F4F6FA;">{html.escape(mc["title"])}</div>'
                f'<div style="font-size:0.79rem;color:#B2BDCE;line-height:1.48;">{html.escape(mc["desc"])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button(f"Buka {mc['short_name']} →", key=f"sum_open_{mkey}", use_container_width=True):
                switch_feature_direct(mkey)


# =============================================================================
# SCREEN 02: INTERACTIVE FEATURE WORKSPACE (EXPLICIT START PREDICTION & FAST NAV)
# =============================================================================
elif st.session_state.app_view == "feature":
    active_key = st.session_state.active_model
    card = MODEL_CARDS[active_key]
    subtab = st.session_state.feature_subtab

    # Keep crack_handoff active across reruns while on this feature so the component iframe
    # is NEVER unmounted during S3/S4/S5/S6! Once DONE, client marks eventId completed (0-cost no-op).
    handoff = st.session_state.get("crack_handoff")
    active_handoff = handoff if (handoff and handoff.get("model_id") == active_key) else None

    bc_left, bc_right = st.columns([3.7, 1.15], vertical_alignment="center")
    with bc_left:
        st.markdown(
            f'<div class="crumb-bar">Pilih Fitur &nbsp;&rsaquo;&nbsp; <strong>{html.escape(card["title"])}</strong></div>',
            unsafe_allow_html=True,
        )
    with bc_right:
        if st.button("← Kembali ke Fitur", key="feat_back_btn", use_container_width=True):
            go_home_carousel()

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    rail_col, main_col = st.columns([0.23, 0.77], gap="large")

    with rail_col:
        st.markdown(
            '<div class="rail-card ws-enter"><div style="display:flex;align-items:center;gap:11px;">'
            f'{icon_badge(card["icon"], card["bg"], card["border_soft"], card["accent_soft"], "sm")}'
            f'<div><div style="font-size:0.66rem;text-transform:uppercase;letter-spacing:0.08em;color:{card["accent_soft"]};font-weight:700;">{html.escape(card["tag"])}</div>'
            f'<div class="serif-heading" style="font-size:0.98rem;font-weight:600;color:#F4F6FA;">{html.escape(card["short_name"])}</div></div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="rail-sec-label">Menu Fitur</div>', unsafe_allow_html=True)
        batch_label = "Uji Multi-Gambar" if active_key == "image" else "Uji Batch CSV"
        for m_id, m_lbl in [("try", "Coba Prediksi"), ("batch", batch_label), ("eval", "Evaluasi Model")]:
            is_act_tab = subtab == m_id
            if st.button(
                f"● {m_lbl}" if is_act_tab else m_lbl,
                key=f"rail_tab_{m_id}",
                use_container_width=True,
                type="primary" if is_act_tab else "secondary",
            ):
                st.session_state.feature_subtab = m_id
                st.rerun()

        st.markdown('<div class="rail-sec-label" style="margin-top:1.1rem;">Pindah Model</div>', unsafe_allow_html=True)
        for mkey in MODEL_ORDER:
            mc = MODEL_CARDS[mkey]
            is_cur = mkey == active_key
            lbl_sw = f"● {mc['num']}. {mc['short_name']}" if is_cur else f"{mc['num']}. {mc['short_name']}"
            if st.button(
                lbl_sw,
                key=f"rail_switch_{mkey}",
                use_container_width=True,
                disabled=is_cur,
            ):
                switch_feature_direct(mkey)

    with main_col:
        pills_html = "".join(
            f'<div class="ws-pill"><div class="ws-pill-lbl">{html.escape(pl)}</div>'
            f'<div class="ws-pill-val">{html.escape(pv)}</div></div>'
            for pl, pv in card["pills"]
        )
        st.markdown(
            '<div class="ws-header">'
            '<div style="flex:1;min-width:220px;">'
            f'<div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:{card["accent_soft"]};margin-bottom:3px;">{html.escape(card["tag"])}</div>'
            f'<div class="ws-title">{html.escape(card["title"])}</div>'
            f'<div style="font-size:0.84rem;color:#A5B1C4;margin-top:4px;line-height:1.5;">{html.escape(card["subtitle"])}</div>'
            f'</div><div class="ws-pills">{pills_html}</div></div>',
            unsafe_allow_html=True,
        )

        # =====================================================================
        # FEATURE 1: IMAGE CLASSIFICATION (MOBILENETV2 — 2,520 IMAGES)
        # =====================================================================
        if active_key == "image":
            if subtab == "try":
                render_model_guide(card)
                col_in, col_out = st.columns([1.08, 1.0], gap="medium")
                selected_image = None
                ground_truth = None
                img_sig = ""

                with col_in:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("image", card["bg"], card["border_soft"], card["accent_soft"])}<span>1. Pilih Sumber Gambar</span></div>',
                        unsafe_allow_html=True,
                    )
                    mode = st.radio(
                        "Cara input gambar:",
                        ["Galeri Contoh", "Upload Foto", "Kamera Langsung"],
                        horizontal=True,
                        key="img_input_mode",
                        label_visibility="collapsed",
                    )

                    if mode == "Galeri Contoh":
                        samples = img_meta["samples"]
                        samples_dir = MODELS_ROOT / "image" / "samples"
                        if "selected_sample_idx" not in st.session_state:
                            st.session_state.selected_sample_idx = 0
                        st.session_state.selected_sample_idx = min(
                            st.session_state.selected_sample_idx, len(samples) - 1
                        )
                        sel_idx = st.session_state.selected_sample_idx
                        inject_dynamic_css(
                            [
                                f".st-key-img_sample_{sel_idx} button{{"
                                f"background:#B87A2F !important;"
                                f"border:2px solid #F2C982 !important;"
                                f"color:#FFFFFF !important;font-weight:700 !important;"
                                f"}}"
                            ]
                        )

                        for row_start in range(0, len(samples), 3):
                            rcols = st.columns(3, gap="small")
                            for offset, item in enumerate(samples[row_start : row_start + 3]):
                                idx = row_start + offset
                                with rcols[offset]:
                                    st.image(
                                        str(samples_dir / item["file"]),
                                        caption=f"{item['true_label'].title()}",
                                        use_container_width=True,
                                    )
                                    is_sel = sel_idx == idx
                                    if st.button(
                                        "✓ Terpilih" if is_sel else f"Pilih #{idx + 1}",
                                        key=f"img_sample_{idx}",
                                        use_container_width=True,
                                        type="primary" if is_sel else "secondary",
                                    ):
                                        st.session_state.selected_sample_idx = idx
                                        st.rerun()

                        chosen = samples[sel_idx]
                        selected_image = Image.open(samples_dir / chosen["file"])
                        ground_truth = chosen["true_label"]
                        img_sig = f"sample:{chosen['file']}"

                    elif mode == "Upload Foto":
                        st.markdown(
                            '<div class="hint-strip">Unggah foto tangan membentuk <strong>Rock</strong>, <strong>Paper</strong>, atau <strong>Scissors</strong>, lalu klik <strong>Mulai Prediksi Gambar</strong>.</div>',
                            unsafe_allow_html=True,
                        )
                        uploaded = st.file_uploader(
                            "Pilih file gambar (PNG / JPG / JPEG):",
                            type=["png", "jpg", "jpeg"],
                            key="img_single_upload",
                        )
                        if uploaded is not None:
                            raw_bytes = uploaded.getvalue()
                            img_sig = "upload:" + hashlib.md5(raw_bytes).hexdigest()
                            selected_image = Image.open(uploaded)
                            st.image(selected_image, caption=f"Preview: {uploaded.name}", use_container_width=True)
                    else:
                        cam_img = st.camera_input("Ambil foto gestur tangan:", key="img_camera_input")
                        if cam_img is not None:
                            raw_bytes = cam_img.getvalue()
                            img_sig = "cam:" + hashlib.md5(raw_bytes).hexdigest()
                            selected_image = Image.open(cam_img)

                    prev_img_res = st.session_state.get("pred_image")
                    img_is_synced = bool(prev_img_res and img_sig and prev_img_res.get("sig") == img_sig)
                    if img_is_synced:
                        inject_dynamic_css(
                            [
                                ".st-key-btn_start_pred_image button{"
                                "background:#1B3D34 !important;"
                                "border:1.8px solid #5CC9A7 !important;"
                                "color:#E4F7F0 !important;font-weight:700 !important;"
                                "}"
                            ]
                        )

                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    run_img_btn = st.button(
                        "✓ Prediksi Selesai — Uji Ulang →" if img_is_synced else "Mulai Prediksi Gambar →",
                        key="btn_start_pred_image",
                        type="primary",
                        use_container_width=True,
                        disabled=selected_image is None,
                    )

                with col_out:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("check", card["bg"], card["border_soft"], card["accent_soft"])}<span>2. Hasil Prediksi</span></div>',
                        unsafe_allow_html=True,
                    )
                    pred_anim_slot = st.empty()
                    if run_img_btn and selected_image is not None:
                        render_predicting_animation(pred_anim_slot, card)
                        t0 = time.perf_counter()
                        pred_label, probs_list, resized_prev = predict_image(
                            selected_image, img_meta["class_names"]
                        )
                        rem = 0.72 - (time.perf_counter() - t0)
                        if rem > 0:
                            time.sleep(rem)
                        st.session_state["pred_image"] = {
                            "sig": img_sig,
                            "label": pred_label,
                            "probs": probs_list,
                            "gt": ground_truth,
                            "orig_size": selected_image.size,
                            "orig_img": selected_image.copy(),
                            "resized_img": resized_prev,
                        }
                        pred_anim_slot.empty()
                        st.rerun()

                    res = st.session_state.get("pred_image")
                    if res:
                        if img_sig and res.get("sig") != img_sig:
                            st.markdown(
                                '<div class="stale-pill">Gambar berubah — klik Mulai Prediksi Gambar untuk memperbarui</div>',
                                unsafe_allow_html=True,
                            )
                        pred_label = res["label"]
                        probs = res["probs"]
                        conf = float(max(probs))
                        class_accent = {
                            "paper": PALETTE["cobalt"],
                            "rock": PALETTE["emerald"],
                            "scissors": PALETTE["amber"],
                        }.get(pred_label.lower(), PALETTE["amber"])

                        gt_html = ""
                        if res.get("gt"):
                            match_ok = res["gt"] == pred_label
                            gt_col = PALETTE["emerald_soft"] if match_ok else PALETTE["berry_soft"]
                            gt_html = (
                                f'<div class="badge-chip" style="color:{gt_col};">'
                                f'Label Asli: {html.escape(res["gt"].upper())} &bull; '
                                f'{"Cocok" if match_ok else "Berbeda"}</div>'
                            )

                        render_verdict_gauge(
                            confidence=conf,
                            eyebrow="Gestur Terdeteksi (MobileNetV2)",
                            verdict=pred_label.upper(),
                            accent=class_accent,
                            sub_html=gt_html,
                        )
                        render_prob_bars(
                            [
                                ("Paper", probs[0], PALETTE["cobalt"]),
                                ("Rock", probs[1], PALETTE["emerald"]),
                                ("Scissors", probs[2], PALETTE["amber"]),
                            ],
                            title="Distribusi Probabilitas Gestur",
                        )
                        with st.expander("Lihat Preview Preprocessing (160×160 RGB)"):
                            p1, p2 = st.columns(2)
                            p1.image(
                                res["orig_img"],
                                caption=f"Asli ({res['orig_size'][0]}×{res['orig_size'][1]})",
                                use_container_width=True,
                            )
                            p2.image(res["resized_img"], caption="Input Model (160×160)", use_container_width=True)
                    else:
                        render_ready_placeholder(card, "Mulai Prediksi Gambar →")

            elif subtab == "batch":
                st.markdown(
                    '<div class="hint-strip"><strong>Uji Multi-Gambar:</strong> Unggah beberapa foto gestur tangan sekaligus (PNG/JPG/JPEG), lalu klik <strong>Mulai Prediksi Batch Gambar</strong> untuk mengklasifikasikan semuanya sekaligus dan mengunduh hasilnya sebagai CSV.</div>',
                    unsafe_allow_html=True,
                )
                multi_imgs = st.file_uploader(
                    "Pilih satu atau lebih file gambar:",
                    type=["png", "jpg", "jpeg"],
                    accept_multiple_files=True,
                    key="img_batch_uploader",
                )
                if multi_imgs and st.button("Mulai Prediksi Batch Gambar →", key="btn_batch_img", type="primary"):
                    batch_anim = st.empty()
                    render_predicting_animation(
                        batch_anim,
                        card,
                        custom_title=f"Memindai {len(multi_imgs)} Gambar Sekaligus...",
                        custom_sub="MobileNetV2 sedang mengklasifikasikan seluruh gambar batch Anda.",
                    )
                    t0 = time.perf_counter()
                    rows = []
                    decoded_items = []
                    for fobj in multi_imgs:
                        pil_img = Image.open(fobj)
                        plbl, pprobs, _ = predict_image(pil_img, img_meta["class_names"])
                        conf = float(max(pprobs))
                        rows.append(
                            {
                                "file": fobj.name,
                                "prediction": plbl,
                                "confidence": round(conf, 4),
                                "prob_paper": round(float(pprobs[0]), 4),
                                "prob_rock": round(float(pprobs[1]), 4),
                                "prob_scissors": round(float(pprobs[2]), 4),
                            }
                        )
                        decoded_items.append((pil_img, plbl, conf))
                    rem = 0.55 - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
                    batch_anim.empty()
                    gcols = st.columns(min(4, len(decoded_items)), gap="small")
                    for idx, (pil_img, plbl, conf) in enumerate(decoded_items):
                        with gcols[idx % len(gcols)]:
                            st.image(pil_img, caption=f"{plbl.upper()} ({conf * 100:.1f}%)", use_container_width=True)
                    df_res = pd.DataFrame(rows)
                    st.dataframe(df_res, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Hasil Batch (CSV)",
                        data=df_res.to_csv(index=False).encode("utf-8"),
                        file_name="rps_batch_predictions.csv",
                        mime="text/csv",
                    )

            else:  # eval
                import matplotlib.pyplot as plt

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Test Accuracy", f"{img_meta['accuracy'] * 100:.2f}%")
                m2.metric("F1 Macro", f"{img_meta['f1_macro']:.4f}")
                m3.metric("Train / Val", f"{img_meta['num_train_images']:,} / {img_meta.get('num_val_images', 0):,}")
                m4.metric("Test Images", f"{img_meta['num_test_images']:,}")

                e1, e2 = st.columns(2, gap="medium")
                with e1:
                    hist = img_meta["history"]
                    fig_h, ax = plt.subplots(figsize=(5.2, 3.6))
                    epochs = range(1, len(hist["train_acc"]) + 1)
                    ax.plot(epochs, hist["train_acc"], label="Train Acc", marker="o", markersize=3, color=PALETTE["amber"], linewidth=2)
                    ax.plot(epochs, hist["val_acc"], label="Val Acc", marker="s", markersize=3, color=PALETTE["emerald"], linewidth=2)
                    ax.set_xlabel("Epoch")
                    ax.set_ylabel("Accuracy")
                    ax.set_title("Kurva Akurasi Training vs Validation", fontweight="bold")
                    ax.grid(alpha=0.18, color="#64748b")
                    style_matte_ax(fig_h, ax)
                    leg = ax.legend(framealpha=0.18)
                    for txt in leg.get_texts():
                        txt.set_color("#F2F4F8")
                    fig_h.tight_layout()
                    st.pyplot(fig_h, use_container_width=True)
                    plt.close(fig_h)
                with e2:
                    fig_cm = plot_confusion_matrix(
                        img_meta["confusion_matrix"],
                        img_meta["class_names"],
                        "Confusion Matrix (Test Set)",
                        cmap="YlOrBr",
                    )
                    st.pyplot(fig_cm, use_container_width=True)
                    plt.close(fig_cm)

                if "val_loss" in hist:
                    fig_l, ax_l = plt.subplots(figsize=(10.4, 2.8))
                    epochs = range(1, len(hist["train_loss"]) + 1)
                    ax_l.plot(epochs, hist["train_loss"], label="Train Loss", marker="o", markersize=3, color=PALETTE["amber"], linewidth=2)
                    ax_l.plot(epochs, hist["val_loss"], label="Val Loss", marker="s", markersize=3, color=PALETTE["cobalt"], linewidth=2)
                    ax_l.set_xlabel("Epoch")
                    ax_l.set_ylabel("Loss")
                    ax_l.set_title("Kurva Loss Training vs Validation (EarlyStopping)", fontweight="bold")
                    ax_l.grid(alpha=0.18, color="#64748b")
                    style_matte_ax(fig_l, ax_l)
                    leg_l = ax_l.legend(framealpha=0.18)
                    for txt in leg_l.get_texts():
                        txt.set_color("#F2F4F8")
                    fig_l.tight_layout()
                    st.pyplot(fig_l, use_container_width=True)
                    plt.close(fig_l)

        # =====================================================================
        # FEATURE 2: TEXT CLASSIFICATION (FINE-TUNED BERT — DARK TEXTAREA + START BTN)
        # =====================================================================
        elif active_key == "text":
            max_len = int(txt_meta.get("max_length", 128))
            if subtab == "try":
                render_model_guide(card)
                if "review_text_input" not in st.session_state:
                    st.session_state.review_text_input = txt_meta["sample_reviews"][0]["text"]

                cur_txt_clean = str(st.session_state.review_text_input).strip()
                active_txt_preset = next(
                    (
                        i
                        for i, s in enumerate(txt_meta["sample_reviews"])
                        if s["text"].strip() == cur_txt_clean
                    ),
                    None,
                )
                txt_preset_styles = [
                    ("#1C4A3D", "#5CC9A7"),
                    ("#4A3418", "#E8BA6D"),
                    ("#4D2038", "#E18EB3"),
                ]
                if active_txt_preset is not None:
                    p_bg, p_bd = txt_preset_styles[active_txt_preset % len(txt_preset_styles)]
                    inject_dynamic_css(
                        [
                            f".st-key-txt_preset_{active_txt_preset} button{{"
                            f"background:{p_bg} !important;"
                            f"border:2px solid {p_bd} !important;"
                            f"color:#FFFFFF !important;font-weight:700 !important;"
                            f"}}"
                        ]
                    )

                col_in, col_out = st.columns([1.15, 0.95], gap="medium")

                with col_in:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("text", card["bg"], card["border_soft"], card["accent_soft"])}<span>1. Masukkan Ulasan Produk</span></div>',
                        unsafe_allow_html=True,
                    )
                    if active_txt_preset is None:
                        st.markdown(
                            f'<div class="mode-chip" style="background:{card["bg"]};border:1px solid {card["border_soft"]};color:{card["accent_soft"]};">Mode Input: Teks Kustom Anda</div>',
                            unsafe_allow_html=True,
                        )

                    preset_labels = ["Contoh Positif", "Contoh Netral", "Contoh Negatif"]
                    pcols = st.columns(len(txt_meta["sample_reviews"]), gap="small")
                    for idx, sample in enumerate(txt_meta["sample_reviews"]):
                        lbl = preset_labels[idx] if idx < len(preset_labels) else sample["label"]
                        is_act = active_txt_preset == idx
                        if pcols[idx].button(
                            f"✓ {lbl}" if is_act else lbl,
                            key=f"txt_preset_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state.review_text_input = sample["text"]
                            st.rerun()

                    user_text = st.text_area(
                        "Teks Ulasan (Bahasa Inggris):",
                        key="review_text_input",
                        height=135,
                        placeholder="Contoh: Great battery life and very comfortable to use every day!",
                    )

                    show_attr = st.toggle(
                        "Sertakan Sorotan Sensitivitas Kata (BERT Occlusion)",
                        value=False,
                        key="bert_show_occlusion",
                        help="Opsional: menampilkan kata yang paling memengaruhi prediksi BERT.",
                    )

                    txt_sig = f"{user_text.strip()}|occ={int(show_attr)}"
                    prev_txt_res = st.session_state.get("pred_text")
                    txt_is_synced = bool(prev_txt_res and prev_txt_res.get("sig") == txt_sig)
                    if txt_is_synced:
                        inject_dynamic_css(
                            [
                                ".st-key-btn_start_pred_text button{"
                                "background:#1B3D34 !important;"
                                "border:1.8px solid #5CC9A7 !important;"
                                "color:#E4F7F0 !important;font-weight:700 !important;"
                                "}"
                            ]
                        )

                    run_txt_btn = st.button(
                        "✓ Prediksi Selesai — Uji Ulang →" if txt_is_synced else "Mulai Prediksi Sentimen →",
                        key="btn_start_pred_text",
                        type="primary",
                        use_container_width=True,
                        disabled=not user_text.strip(),
                    )

                with col_out:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("check", card["bg"], card["border_soft"], card["accent_soft"])}<span>2. Hasil Analisis BERT</span></div>',
                        unsafe_allow_html=True,
                    )
                    pred_anim_slot = st.empty()
                    if run_txt_btn and user_text.strip():
                        render_predicting_animation(pred_anim_slot, card)
                        t0 = time.perf_counter()
                        probs_arr = predict_text_bert([user_text], max_length=max_len)[0]
                        pred_idx = int(np.argmax(probs_arr))
                        pred_label = txt_meta["class_names"][pred_idx]
                        tok, _ = load_text_model()
                        tok_count = len(tok.encode(user_text, truncation=True, max_length=max_len))
                        highlighted, contribs = "", []
                        if show_attr:
                            highlighted, contribs = explain_bert_tokens(user_text, probs_arr, max_length=max_len)
                        rem = 0.72 - (time.perf_counter() - t0)
                        if rem > 0:
                            time.sleep(rem)
                        st.session_state["pred_text"] = {
                            "sig": txt_sig,
                            "text": user_text.strip(),
                            "label": pred_label,
                            "probs": probs_arr.tolist(),
                            "word_count": len(user_text.split()),
                            "tok_count": tok_count,
                            "highlighted": highlighted,
                            "contribs": contribs,
                        }
                        pred_anim_slot.empty()
                        st.rerun()

                    res = st.session_state.get("pred_text")
                    if res:
                        if res.get("sig") != txt_sig:
                            st.markdown(
                                '<div class="stale-pill">Teks atau opsi berubah — klik Mulai Prediksi Sentimen untuk memperbarui</div>',
                                unsafe_allow_html=True,
                            )
                        probs = res["probs"]
                        pred_label = res["label"]
                        conf = float(max(probs))
                        accent_map = {
                            "positive": PALETTE["emerald"],
                            "neutral": PALETTE["amber"],
                            "negative": PALETTE["berry"],
                        }
                        render_verdict_gauge(
                            confidence=conf,
                            eyebrow="Sentimen Terdeteksi (BERT)",
                            verdict=pred_label.upper(),
                            accent=accent_map.get(pred_label, PALETTE["emerald"]),
                            sub_html=f'<div class="badge-chip" style="color:#CBD5E4;">{res["word_count"]} kata &bull; {res["tok_count"]} WordPiece token</div>',
                        )
                        render_prob_bars(
                            [
                                ("Positive", probs[2], PALETTE["emerald"]),
                                ("Neutral", probs[1], PALETTE["amber"]),
                                ("Negative", probs[0], PALETTE["berry"]),
                            ],
                            title="Probabilitas Softmax BERT",
                        )

                        if res.get("highlighted"):
                            st.markdown(
                                '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-top:0.4rem;">'
                                '<span style="font-size:0.84rem;font-weight:700;color:#DCE4F0;">Sorotan Kata Berpengaruh</span>'
                                '<span style="font-size:0.72rem;display:flex;gap:6px;">'
                                '<span class="tok-pos">Positif</span><span class="tok-neu">Netral</span><span class="tok-neg">Negatif</span>'
                                "</span></div>"
                                f'<div class="tok-box">{res["highlighted"]}</div>',
                                unsafe_allow_html=True,
                            )
                        if res.get("contribs"):
                            with st.expander("Lihat Detail Sensitivitas Kata BERT"):
                                st.dataframe(pd.DataFrame(res["contribs"][:6]), use_container_width=True, hide_index=True)
                    else:
                        render_ready_placeholder(card, "Mulai Prediksi Sentimen →")

            elif subtab == "batch":
                sample_csv_path = MODELS_ROOT / "text" / "sample_reviews.csv"
                st.markdown(
                    '<div class="hint-strip"><strong>Uji Batch CSV Ulasan:</strong> Unggah file CSV berisi kolom <code>review</code> untuk memprediksi sentimen puluhan hingga ratusan ulasan sekaligus, lalu unduh hasilnya.</div>',
                    unsafe_allow_html=True,
                )
                st.download_button(
                    "Download Contoh CSV Ulasan",
                    data=sample_csv_path.read_bytes(),
                    file_name="sample_reviews.csv",
                    mime="text/csv",
                )
                uploaded_csv = st.file_uploader("Upload CSV ulasan:", type=["csv"], key="txt_batch_csv")
                if uploaded_csv is not None and st.button("Mulai Prediksi Batch CSV →", key="btn_batch_txt", type="primary"):
                    df_rev = pd.read_csv(uploaded_csv)
                    text_col = "review" if "review" in df_rev.columns else df_rev.columns[0]
                    raw_list = df_rev[text_col].fillna("").astype(str).tolist()
                    batch_anim = st.empty()
                    render_predicting_animation(
                        batch_anim,
                        card,
                        custom_title=f"Menganalisis {len(raw_list)} Ulasan...",
                        custom_sub="Fine-Tuned BERT sedang memproses batch ulasan Anda.",
                    )
                    t0 = time.perf_counter()
                    probs = predict_text_bert(raw_list, max_length=max_len)
                    rem = 0.55 - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
                    batch_anim.empty()
                    preds = [txt_meta["class_names"][int(i)] for i in np.argmax(probs, axis=1)]

                    out_df = df_rev.copy()
                    out_df["predicted_sentiment"] = preds
                    out_df["confidence"] = np.round(np.max(probs, axis=1), 4)

                    counts = out_df["predicted_sentiment"].value_counts()
                    b1, b2, b3 = st.columns(3)
                    b1.metric("Positive", int(counts.get("positive", 0)))
                    b2.metric("Neutral", int(counts.get("neutral", 0)))
                    b3.metric("Negative", int(counts.get("negative", 0)))

                    st.dataframe(out_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Hasil Prediksi (CSV)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="bert_sentiment_predictions.csv",
                        mime="text/csv",
                    )

            else:  # eval
                import matplotlib.pyplot as plt

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Test Accuracy", f"{txt_meta['accuracy'] * 100:.2f}%")
                m2.metric("F1 Macro", f"{txt_meta['f1_macro']:.4f}")
                m3.metric("WordPiece Vocab", f"{txt_meta['vocab_size']:,}")
                m4.metric("Unique Reviews", f"{txt_meta['num_samples']:,}")

                e1, e2 = st.columns(2, gap="medium")
                with e1:
                    fig_cm = plot_confusion_matrix(
                        txt_meta["confusion_matrix"],
                        txt_meta["class_names"],
                        "Confusion Matrix BERT (Test Set)",
                        cmap="GnBu",
                    )
                    st.pyplot(fig_cm, use_container_width=True)
                    plt.close(fig_cm)
                with e2:
                    hist = txt_meta.get("history")
                    if hist and "train_acc" in hist:
                        fig_bh, ax = plt.subplots(figsize=(5.2, 3.7))
                        ep = range(1, len(hist["train_acc"]) + 1)
                        ax.plot(ep, hist["train_acc"], "o-", label="Train Acc", color=PALETTE["emerald"], linewidth=2)
                        ax.plot(ep, hist["val_acc"], "s-", label="Val Acc", color=PALETTE["cobalt"], linewidth=2)
                        ax.set_xticks(list(ep))
                        ax.set_xlabel("Epoch")
                        ax.set_ylabel("Accuracy")
                        ax.set_title("Kurva Fine-Tuning BERT (3 Epoch)", fontweight="bold")
                        ax.grid(alpha=0.18, color="#64748b")
                        style_matte_ax(fig_bh, ax)
                        leg = ax.legend(framealpha=0.18)
                        for txt in leg.get_texts():
                            txt.set_color("#F2F4F8")
                        fig_bh.tight_layout()
                        st.pyplot(fig_bh, use_container_width=True)
                        plt.close(fig_bh)

                st.markdown("**Kata Paling Sering Muncul per Kelas pada Dataset Riil:**")
                kw_cols = st.columns(3)
                for idx, cname in enumerate(txt_meta["class_names"]):
                    with kw_cols[idx]:
                        st.caption(f"Kelas: **{cname.upper()}**")
                        st.dataframe(
                            pd.DataFrame(txt_meta["top_keywords"][cname][:8]),
                            use_container_width=True,
                            hide_index=True,
                        )

        # =====================================================================
        # FEATURE 3: TABULAR CLASSIFICATION (PYTORCH TABNET + START PREDICTION)
        # =====================================================================
        elif active_key == "tabular":
            if subtab == "try":
                render_model_guide(card)
                cat_opts = tab_meta["cat_options"]
                num_stats = tab_meta["num_stats"]
                edu_map = tab_meta.get("education_num_map", {})
                default_preset = tab_meta["presets"]["high_income"]["values"]

                for col, val in default_preset.items():
                    skey = f"tab_{col}"
                    if skey not in st.session_state:
                        st.session_state[skey] = int(val) if col in tab_meta["num_cols"] else str(val)

                def _sync_edu_num() -> None:
                    chosen_edu = st.session_state.get("tab_education")
                    if chosen_edu in edu_map:
                        st.session_state["tab_educational-num"] = int(edu_map[chosen_edu])

                active_tab_preset = None
                for pk in ["high_income", "low_income", "borderline"]:
                    pvals = tab_meta["presets"][pk]["values"]
                    if all(
                        (
                            int(st.session_state[f"tab_{c}"]) == int(v)
                            if c in tab_meta["num_cols"]
                            else str(st.session_state[f"tab_{c}"]) == str(v)
                        )
                        for c, v in pvals.items()
                    ):
                        active_tab_preset = pk
                        break

                tab_preset_styles = {
                    "high_income": ("#423519", "#E5B75B"),
                    "low_income": ("#1E3A6C", "#76A8F4"),
                    "borderline": ("#3B2D1B", "#D89B4A"),
                }
                if active_tab_preset is not None:
                    t_bg, t_bd = tab_preset_styles[active_tab_preset]
                    inject_dynamic_css(
                        [
                            f".st-key-tab_preset_{active_tab_preset} button{{"
                            f"background:{t_bg} !important;"
                            f"border:2px solid {t_bd} !important;"
                            f"color:#FFFFFF !important;font-weight:700 !important;"
                            f"}}"
                        ]
                    )

                col_in, col_out = st.columns([1.18, 0.92], gap="medium")

                with col_in:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("sliders", card["bg"], card["border_soft"], card["accent_soft"])}<span>1. Atur Profil Sensus</span></div>',
                        unsafe_allow_html=True,
                    )
                    if active_tab_preset is None:
                        st.markdown(
                            f'<div class="mode-chip" style="background:{card["bg"]};border:1px solid {card["border_soft"]};color:{card["accent_soft"]};">Mode Input: Profil Kustom Anda</div>',
                            unsafe_allow_html=True,
                        )

                    pcols = st.columns(3, gap="small")
                    preset_btn_names = {
                        "high_income": "Profil >50K",
                        "low_income": "Profil <=50K",
                        "borderline": "Borderline",
                    }
                    for idx, pkey in enumerate(["high_income", "low_income", "borderline"]):
                        pinfo = tab_meta["presets"][pkey]
                        is_act = active_tab_preset == pkey
                        lbl_p = f"✓ {preset_btn_names[pkey]}" if is_act else preset_btn_names[pkey]
                        if pcols[idx].button(lbl_p, key=f"tab_preset_{pkey}", use_container_width=True):
                            for col, val in pinfo["values"].items():
                                st.session_state[f"tab_{col}"] = (
                                    int(val) if col in tab_meta["num_cols"] else str(val)
                                )
                            st.rerun()

                    st.caption("Sesuaikan fitur profil secara bebas (cepat tanpa lag), lalu tekan Mulai Prediksi:")
                    f1, f2 = st.columns(2, gap="small")
                    with f1:
                        st.slider("Usia (Age)", int(num_stats["age"]["min"]), int(num_stats["age"]["max"]), key="tab_age")
                        st.selectbox(
                            "Pendidikan (Education)",
                            cat_opts["education"],
                            key="tab_education",
                            on_change=_sync_edu_num,
                            help="Level pendidikan (educational-num) otomatis ikut menyesuaikan.",
                        )
                        st.selectbox("Status Pernikahan", cat_opts["marital-status"], key="tab_marital-status")
                    with f2:
                        st.slider(
                            "Jam Kerja / Minggu",
                            int(num_stats["hours-per-week"]["min"]),
                            int(num_stats["hours-per-week"]["max"]),
                            key="tab_hours-per-week",
                        )
                        st.selectbox("Pekerjaan (Occupation)", cat_opts["occupation"], key="tab_occupation")
                        st.number_input(
                            "Capital Gain (USD)",
                            min_value=0,
                            max_value=int(num_stats["capital-gain"]["max"]),
                            step=500,
                            key="tab_capital-gain",
                        )

                    with st.expander("Atur 8 Fitur Tambahan (Opsional — Semua 14 Fitur)"):
                        a1, a2 = st.columns(2, gap="small")
                        with a1:
                            st.selectbox("Relationship", cat_opts["relationship"], key="tab_relationship")
                            st.selectbox("Workclass", cat_opts["workclass"], key="tab_workclass")
                            st.selectbox("Gender", cat_opts["gender"], key="tab_gender")
                            st.selectbox("Race", cat_opts["race"], key="tab_race")
                        with a2:
                            st.slider(
                                "Educational-Num",
                                int(num_stats["educational-num"]["min"]),
                                int(num_stats["educational-num"]["max"]),
                                key="tab_educational-num",
                            )
                            st.number_input(
                                "Capital Loss (USD)",
                                min_value=0,
                                max_value=int(num_stats["capital-loss"]["max"]),
                                step=100,
                                key="tab_capital-loss",
                            )
                            st.selectbox("Native Country", cat_opts["native-country"], key="tab_native-country")
                            st.number_input(
                                "Census Weight (fnlwgt)",
                                min_value=int(num_stats["fnlwgt"]["min"]),
                                max_value=int(num_stats["fnlwgt"]["max"]),
                                step=1000,
                                key="tab_fnlwgt",
                            )

                    row_data = {col: st.session_state[f"tab_{col}"] for col in tab_meta["feature_cols"]}
                    tab_sig = json.dumps(row_data, sort_keys=True)
                    prev_tab_res = st.session_state.get("pred_tabular")
                    tab_is_synced = bool(prev_tab_res and prev_tab_res.get("sig") == tab_sig)
                    if tab_is_synced:
                        inject_dynamic_css(
                            [
                                ".st-key-btn_start_pred_tabular button{"
                                "background:#1B3D34 !important;"
                                "border:1.8px solid #5CC9A7 !important;"
                                "color:#E4F7F0 !important;font-weight:700 !important;"
                                "}"
                            ]
                        )

                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    run_tab_btn = st.button(
                        "✓ Prediksi Selesai — Uji Ulang →" if tab_is_synced else "Mulai Prediksi Penghasilan →",
                        key="btn_start_pred_tabular",
                        type="primary",
                        use_container_width=True,
                    )

                with col_out:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("check", card["bg"], card["border_soft"], card["accent_soft"])}<span>2. Hasil Prediksi TabNet</span></div>',
                        unsafe_allow_html=True,
                    )
                    pred_anim_slot = st.empty()
                    if run_tab_btn:
                        render_predicting_animation(pred_anim_slot, card)
                        t0 = time.perf_counter()
                        res_df, exp_mat = predict_tabular_df(pd.DataFrame([row_data]), return_explain=True)
                        exp_row = np.asarray(exp_mat[0], dtype=float)
                        exp_sum = float(exp_row.sum()) + 1e-12
                        attn_pairs = [
                            (f"{feat} ({row_data[feat]})", float(w))
                            for feat, w in sorted(
                                zip(tab_meta["feature_cols"], exp_row / exp_sum),
                                key=lambda kv: kv[1],
                                reverse=True,
                            )[:5]
                            if w > 0.005
                        ]
                        rem = 0.72 - (time.perf_counter() - t0)
                        if rem > 0:
                            time.sleep(rem)
                        st.session_state["pred_tabular"] = {
                            "sig": tab_sig,
                            "label": str(res_df["prediction"].iloc[0]),
                            "p_low": float(res_df["prob_<=50K"].iloc[0]),
                            "p_high": float(res_df["prob_>50K"].iloc[0]),
                            "summary": f"{row_data['age']} th • {row_data['education']} • {row_data['hours-per-week']} jam/mgg",
                            "attn": attn_pairs,
                        }
                        pred_anim_slot.empty()
                        st.rerun()

                    res = st.session_state.get("pred_tabular")
                    if res:
                        if res["sig"] != tab_sig:
                            st.markdown(
                                '<div class="stale-pill">Profil berubah — klik Mulai Prediksi Penghasilan untuk memperbarui</div>',
                                unsafe_allow_html=True,
                            )
                        pred_lbl = res["label"]
                        p_low, p_high = res["p_low"], res["p_high"]
                        conf = max(p_low, p_high)
                        accent_c = PALETTE["cobalt_gold"] if pred_lbl == ">50K" else PALETTE["cobalt"]
                        render_verdict_gauge(
                            confidence=conf,
                            eyebrow="Estimasi Penghasilan (TabNet)",
                            verdict=pred_lbl,
                            accent=accent_c,
                            sub_html=f'<div class="badge-chip" style="color:#CBD5E4;">{html.escape(res["summary"])}</div>',
                        )
                        render_prob_bars(
                            [
                                ("Penghasilan >50K", p_high, PALETTE["cobalt_gold"]),
                                ("Penghasilan <=50K", p_low, PALETTE["cobalt"]),
                            ],
                            title="Probabilitas Kategori Penghasilan",
                        )
                        if res.get("attn"):
                            render_prob_bars(
                                [(lbl, w, PALETTE["cobalt"]) for lbl, w in res["attn"]],
                                title="Fokus Attention Mask TabNet (Profil Ini)",
                            )
                    else:
                        render_ready_placeholder(card, "Mulai Prediksi Penghasilan →")

            elif subtab == "batch":
                sample_tab_path = MODELS_ROOT / "tabular" / "sample_tabular.csv"
                st.markdown(
                    '<div class="hint-strip"><strong>Uji Batch CSV Sensus:</strong> Unggah CSV berisi 14 kolom fitur Adult Income untuk memprediksi banyak profil sekaligus, lalu unduh hasilnya.</div>',
                    unsafe_allow_html=True,
                )
                st.download_button(
                    "Download Contoh CSV Adult Income",
                    data=sample_tab_path.read_bytes(),
                    file_name="sample_tabular.csv",
                    mime="text/csv",
                )
                uploaded_tab = st.file_uploader("Upload CSV Adult Income:", type=["csv"], key="tab_batch_csv")
                if uploaded_tab is not None and st.button("Mulai Prediksi Batch CSV →", key="btn_batch_tab", type="primary"):
                    df_up = pd.read_csv(uploaded_tab)
                    missing = [c for c in tab_meta["feature_cols"] if c not in df_up.columns]
                    if missing:
                        st.error(f"Kolom wajib belum lengkap: {missing}")
                    else:
                        batch_anim = st.empty()
                        render_predicting_animation(
                            batch_anim,
                            card,
                            custom_title=f"Memprediksi {len(df_up)} Profil Sensus...",
                            custom_sub="PyTorch TabNet sedang menghitung probabilitas seluruh baris CSV.",
                        )
                        t0 = time.perf_counter()
                        pred_out = predict_tabular_df(df_up)
                        rem = 0.55 - (time.perf_counter() - t0)
                        if rem > 0:
                            time.sleep(rem)
                        batch_anim.empty()
                        vc = pred_out["prediction"].value_counts()
                        bc1, bc2, bc3 = st.columns(3)
                        bc1.metric("Total Baris", len(pred_out))
                        bc2.metric("Prediksi >50K", int(vc.get(">50K", 0)))
                        bc3.metric("Prediksi <=50K", int(vc.get("<=50K", 0)))
                        st.dataframe(pred_out, use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download Hasil Prediksi (CSV)",
                            data=pred_out.to_csv(index=False).encode("utf-8"),
                            file_name="adult_income_predictions.csv",
                            mime="text/csv",
                        )

            else:  # eval
                import matplotlib.pyplot as plt

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Test Accuracy", f"{tab_meta['accuracy'] * 100:.2f}%")
                m2.metric("F1 Macro", f"{tab_meta['f1_macro']:.4f}")
                m3.metric("ROC-AUC", f"{tab_meta['roc_auc']:.4f}")
                m4.metric("Total Records", f"{tab_meta['num_samples']:,}")

                e1, e2 = st.columns([1.0, 1.3], gap="medium")
                with e1:
                    fig_cm = plot_confusion_matrix(
                        tab_meta["confusion_matrix"],
                        tab_meta["class_names"],
                        "Confusion Matrix TabNet (Test Set)",
                        cmap="Blues",
                    )
                    st.pyplot(fig_cm, use_container_width=True)
                    plt.close(fig_cm)
                with e2:
                    imp_df = pd.DataFrame(tab_meta["feature_importance"]).head(10)
                    bar_colors = [
                        PALETTE["cobalt"],
                        PALETTE["cobalt_gold"],
                        PALETTE["emerald"],
                        PALETTE["amber"],
                        PALETTE["berry"],
                    ] * 2
                    fig_i, ax = plt.subplots(figsize=(5.6, 3.7))
                    ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1] * 100, color=bar_colors[: len(imp_df)][::-1])
                    ax.set_xlabel("Importance (%)")
                    ax.set_title("Top 10 Feature Importance (TabNet)", fontweight="bold")
                    ax.grid(axis="x", alpha=0.18, color="#64748b")
                    style_matte_ax(fig_i, ax)
                    fig_i.tight_layout()
                    st.pyplot(fig_i, use_container_width=True)
                    plt.close(fig_i)

                tab_hist = tab_meta.get("history")
                if tab_hist and "train_acc" in tab_hist:
                    th1, th2 = st.columns(2, gap="medium")
                    ep = range(1, len(tab_hist["train_acc"]) + 1)
                    with th1:
                        fig_ta, ax_ta = plt.subplots(figsize=(5.2, 3.0))
                        ax_ta.plot(ep, tab_hist["train_acc"], label="Train Acc", color=PALETTE["cobalt_gold"], linewidth=2)
                        ax_ta.plot(ep, tab_hist["val_acc"], label="Valid Acc", color=PALETTE["cobalt"], linewidth=2)
                        ax_ta.set_xlabel("Epoch")
                        ax_ta.set_ylabel("Accuracy")
                        ax_ta.set_title("Kurva Akurasi TabNet Fine-Tuning", fontweight="bold")
                        ax_ta.grid(alpha=0.18, color="#64748b")
                        style_matte_ax(fig_ta, ax_ta)
                        leg_ta = ax_ta.legend(framealpha=0.18)
                        for txt in leg_ta.get_texts():
                            txt.set_color("#F2F4F8")
                        fig_ta.tight_layout()
                        st.pyplot(fig_ta, use_container_width=True)
                        plt.close(fig_ta)
                    with th2:
                        fig_tl, ax_tl = plt.subplots(figsize=(5.2, 3.0))
                        ax_tl.plot(ep, tab_hist["train_loss"], label="Train LogLoss", color=PALETTE["berry"], linewidth=2)
                        ax_tl.plot(ep, tab_hist["val_loss"], label="Valid LogLoss", color=PALETTE["emerald"], linewidth=2)
                        ax_tl.set_xlabel("Epoch")
                        ax_tl.set_ylabel("LogLoss")
                        ax_tl.set_title("Kurva Loss TabNet Fine-Tuning", fontweight="bold")
                        ax_tl.grid(alpha=0.18, color="#64748b")
                        style_matte_ax(fig_tl, ax_tl)
                        leg_tl = ax_tl.legend(framealpha=0.18)
                        for txt in leg_tl.get_texts():
                            txt.set_color("#F2F4F8")
                        fig_tl.tight_layout()
                        st.pyplot(fig_tl, use_container_width=True)
                        plt.close(fig_tl)

        # =====================================================================
        # FEATURE 4: EXTRA MODEL — BREAST CANCER DIAGNOSTIC + START PREDICTION
        # =====================================================================
        elif active_key == "extra":
            bm = extra_meta["best_metrics"]
            if subtab == "try":
                render_model_guide(card)
                default_dx = extra_meta["presets"]["benign_case"]["values"]
                fstats = extra_meta["feature_stats"]
                for fname in extra_meta["feature_names"]:
                    skey = f"dx_{fname}"
                    if skey not in st.session_state:
                        lo, hi = float(fstats[fname]["min"]), float(fstats[fname]["max"])
                        st.session_state[skey] = max(lo, min(hi, float(default_dx[fname])))

                active_dx_preset = None
                for pk in ["benign_case", "malignant_case", "borderline_case"]:
                    pvals = extra_meta["presets"][pk]["values"]
                    matched_all = True
                    for fname, val in pvals.items():
                        lo, hi = float(fstats[fname]["min"]), float(fstats[fname]["max"])
                        target_v = max(lo, min(hi, float(val)))
                        tol = max(float(fstats[fname]["step"]) * 1.5, 1e-3)
                        if abs(float(st.session_state[f"dx_{fname}"]) - target_v) > tol:
                            matched_all = False
                            break
                    if matched_all:
                        active_dx_preset = pk
                        break

                dx_preset_styles = {
                    "benign_case": ("#1A4539", "#5CC9A7"),
                    "malignant_case": ("#52203A", "#E18EB3"),
                    "borderline_case": ("#473118", "#E8BA6D"),
                }
                if active_dx_preset is not None:
                    d_bg, d_bd = dx_preset_styles[active_dx_preset]
                    inject_dynamic_css(
                        [
                            f".st-key-dx_preset_{active_dx_preset} button{{"
                            f"background:{d_bg} !important;"
                            f"border:2px solid {d_bd} !important;"
                            f"color:#FFFFFF !important;font-weight:700 !important;"
                            f"}}"
                        ]
                    )

                col_in, col_out = st.columns([1.18, 0.95], gap="medium")

                with col_in:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("sliders", card["bg"], card["border_soft"], card["accent_soft"])}<span>1. Parameter Klinis Pasien</span></div>',
                        unsafe_allow_html=True,
                    )
                    if active_dx_preset is None:
                        st.markdown(
                            f'<div class="mode-chip" style="background:{card["bg"]};border:1px solid {card["border_soft"]};color:{card["accent_soft"]};">Mode Input: Parameter Klinis Kustom</div>',
                            unsafe_allow_html=True,
                        )

                    pcols = st.columns(3, gap="small")
                    dx_preset_labels = {
                        "benign_case": "Kasus Benign (Jinak)",
                        "malignant_case": "Kasus Malignant (Ganas)",
                        "borderline_case": "Kasus Borderline",
                    }
                    for idx, pkey in enumerate(["benign_case", "malignant_case", "borderline_case"]):
                        pinfo = extra_meta["presets"][pkey]
                        is_act = active_dx_preset == pkey
                        lbl_dx = f"✓ {dx_preset_labels[pkey]}" if is_act else dx_preset_labels[pkey]
                        if pcols[idx].button(lbl_dx, key=f"dx_preset_{pkey}", use_container_width=True):
                            for fname, val in pinfo["values"].items():
                                lo, hi = float(fstats[fname]["min"]), float(fstats[fname]["max"])
                                st.session_state[f"dx_{fname}"] = max(lo, min(hi, float(val)))
                            st.rerun()

                    st.caption("Atur slider klinis secara bebas (tanpa lag), lalu tekan Mulai Prediksi:")
                    top_feats = extra_meta["top_features"][:8]
                    other_feats = [f for f in extra_meta["feature_names"] if f not in set(top_feats)]

                    s_cols = st.columns(2, gap="small")
                    for idx, fname in enumerate(top_feats):
                        st_info = fstats[fname]
                        with s_cols[idx % 2]:
                            st.slider(
                                fname,
                                min_value=float(st_info["min"]),
                                max_value=float(st_info["max"]),
                                step=float(st_info["step"]),
                                key=f"dx_{fname}",
                                help=f"Rata-rata Benign: {st_info['benign_mean']:.3f} | Malignant: {st_info['malignant_mean']:.3f}",
                            )

                    with st.expander("Atur 22 Fitur Klinis Tambahan (Semua 30 Fitur)"):
                        o_cols = st.columns(2, gap="small")
                        for idx, fname in enumerate(other_feats):
                            st_info = fstats[fname]
                            with o_cols[idx % 2]:
                                st.slider(
                                    fname,
                                    min_value=float(st_info["min"]),
                                    max_value=float(st_info["max"]),
                                    step=float(st_info["step"]),
                                    key=f"dx_{fname}",
                                    help=f"Rata-rata Benign: {st_info['benign_mean']:.3f} | Malignant: {st_info['malignant_mean']:.3f}",
                                )

                    current_row = {fname: round(float(st.session_state[f"dx_{fname}"]), 5) for fname in extra_meta["feature_names"]}
                    dx_sig = json.dumps(current_row, sort_keys=True)
                    prev_dx_res = st.session_state.get("pred_extra")
                    dx_is_synced = bool(prev_dx_res and prev_dx_res.get("sig") == dx_sig)
                    if dx_is_synced:
                        inject_dynamic_css(
                            [
                                ".st-key-btn_start_pred_extra button{"
                                "background:#1B3D34 !important;"
                                "border:1.8px solid #5CC9A7 !important;"
                                "color:#E4F7F0 !important;font-weight:700 !important;"
                                "}"
                            ]
                        )

                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    run_dx_btn = st.button(
                        "✓ Prediksi Selesai — Uji Ulang →" if dx_is_synced else "Mulai Prediksi Diagnostik →",
                        key="btn_start_pred_extra",
                        type="primary",
                        use_container_width=True,
                    )

                with col_out:
                    st.markdown(
                        f'<div class="sec-title">{icon_badge("check", card["bg"], card["border_soft"], card["accent_soft"])}<span>2. Hasil Prediksi Klinis</span></div>',
                        unsafe_allow_html=True,
                    )
                    pred_anim_slot = st.empty()
                    if run_dx_btn:
                        render_predicting_animation(pred_anim_slot, card)
                        t0 = time.perf_counter()
                        dx_res = predict_extra_df(pd.DataFrame([current_row]), extra_meta)
                        rel_bars = []
                        for fname in extra_meta["top_features"][:6]:
                            st_info = fstats[fname]
                            b_mean = float(st_info["benign_mean"])
                            m_mean = float(st_info["malignant_mean"])
                            span = max(abs(m_mean - b_mean), 1e-6)
                            rel = float(np.clip((current_row[fname] - b_mean) / span, 0.0, 1.0))
                            col_b = PALETTE["berry"] if rel >= 0.65 else (PALETTE["amber"] if rel >= 0.35 else PALETTE["emerald"])
                            rel_bars.append((f"{fname} ({current_row[fname]:.3g})", rel, col_b))
                        rem = 0.72 - (time.perf_counter() - t0)
                        if rem > 0:
                            time.sleep(rem)
                        st.session_state["pred_extra"] = {
                            "sig": dx_sig,
                            "label": str(dx_res["prediction"].iloc[0]),
                            "p_mal": float(dx_res["prob_malignant"].iloc[0]),
                            "p_ben": float(dx_res["prob_benign"].iloc[0]),
                            "conf": float(dx_res["confidence"].iloc[0]),
                            "rel_bars": rel_bars,
                        }
                        pred_anim_slot.empty()
                        st.rerun()

                    res = st.session_state.get("pred_extra")
                    if res:
                        if res["sig"] != dx_sig:
                            st.markdown(
                                '<div class="stale-pill">Parameter klinis berubah — klik Mulai Prediksi Diagnostik untuk memperbarui</div>',
                                unsafe_allow_html=True,
                            )
                        dx_label = res["label"]
                        p_mal, p_ben, dx_conf = res["p_mal"], res["p_ben"], res["conf"]
                        is_benign = dx_label == "Benign"

                        if p_mal >= 0.70:
                            risk_txt, risk_col = "Risiko Tinggi", PALETTE["berry_soft"]
                        elif p_mal >= 0.35:
                            risk_txt, risk_col = "Borderline / Perlu Evaluasi", PALETTE["amber_soft"]
                        else:
                            risk_txt, risk_col = "Risiko Rendah", PALETTE["emerald_soft"]

                        verdict_accent = PALETTE["emerald"] if is_benign else PALETTE["berry"]
                        render_verdict_gauge(
                            confidence=dx_conf,
                            eyebrow="Klasifikasi Diagnostik",
                            verdict=f"{dx_label.upper()} ({'Jinak' if is_benign else 'Ganas'})",
                            accent=verdict_accent,
                            sub_html=f'<div class="badge-chip" style="color:{risk_col};">Profil Risiko: {risk_txt}</div>',
                        )
                        render_prob_bars(
                            [
                                ("Benign (Jinak)", p_ben, PALETTE["emerald"]),
                                ("Malignant (Ganas)", p_mal, PALETTE["berry"]),
                            ],
                            title="Probabilitas Diagnostik",
                        )
                        if res.get("rel_bars"):
                            render_prob_bars(
                                res["rel_bars"],
                                title="Skor Kedekatan Fitur ke Profil Malignant (0% = Benign, 100% = Malignant)",
                            )
                    else:
                        render_ready_placeholder(card, "Mulai Prediksi Diagnostik →")

            elif subtab == "batch":
                sample_dx_path = EXTRA_ROOT / "sample_batch.csv"
                st.markdown(
                    '<div class="hint-strip"><strong>Uji Batch CSV Klinis:</strong> Unggah CSV berisi 30 kolom parameter Breast Cancer untuk mengklasifikasikan beberapa sampel sekaligus, lalu unduh hasilnya.</div>',
                    unsafe_allow_html=True,
                )
                st.download_button(
                    "Download Contoh CSV Breast Cancer (10 Pasien)",
                    data=sample_dx_path.read_bytes(),
                    file_name="breast_cancer_sample_batch.csv",
                    mime="text/csv",
                )
                uploaded_dx = st.file_uploader("Upload CSV Breast Cancer:", type=["csv"], key="dx_batch_csv")
                if uploaded_dx is not None and st.button("Mulai Prediksi Batch CSV →", key="btn_batch_dx", type="primary"):
                    df_dx = pd.read_csv(uploaded_dx)
                    missing = [c for c in extra_meta["feature_names"] if c not in df_dx.columns]
                    if missing:
                        st.error(f"Kolom wajib belum lengkap ({len(missing)} kolom): {missing[:6]}")
                    else:
                        batch_anim = st.empty()
                        render_predicting_animation(
                            batch_anim,
                            card,
                            custom_title=f"Menganalisis {len(df_dx)} Sampel Klinis...",
                            custom_sub="Model diagnostik sedang mengevaluasi seluruh baris data pasien.",
                        )
                        t0 = time.perf_counter()
                        pred_dx = predict_extra_df(df_dx, extra_meta)
                        rem = 0.55 - (time.perf_counter() - t0)
                        if rem > 0:
                            time.sleep(rem)
                        batch_anim.empty()
                        vc = pred_dx["prediction"].value_counts()
                        dc1, dc2, dc3 = st.columns(3)
                        dc1.metric("Total Pasien", len(pred_dx))
                        dc2.metric("Prediksi Benign", int(vc.get("Benign", 0)))
                        dc3.metric("Prediksi Malignant", int(vc.get("Malignant", 0)))
                        show_cols = ["prediction", "prob_benign", "prob_malignant", "confidence"] + extra_meta["top_features"][:4]
                        st.dataframe(pred_dx[show_cols], use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download Hasil Prediksi (CSV)",
                            data=pred_dx.to_csv(index=False).encode("utf-8"),
                            file_name="breast_cancer_predictions.csv",
                            mime="text/csv",
                        )

            else:  # eval
                import matplotlib.pyplot as plt

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Best Model", extra_meta["best_model_name"])
                m2.metric("Test Accuracy", f"{bm['accuracy'] * 100:.2f}%")
                m3.metric("F1-Score", f"{bm['f1_score'] * 100:.2f}%")
                m4.metric("ROC-AUC", f"{bm['roc_auc']:.4f}")

                st.markdown("**Perbandingan 3 Kandidat Model Extra Experiment:**")
                comp_rows = [
                    {
                        "Model": m["model_name"],
                        "Accuracy": f"{m['accuracy'] * 100:.2f}%",
                        "Precision": f"{m['precision'] * 100:.2f}%",
                        "Recall": f"{m['recall'] * 100:.2f}%",
                        "F1-Score": f"{m['f1_score'] * 100:.2f}%",
                        "ROC-AUC": f"{m['roc_auc']:.4f}",
                        "5-Fold CV AUC": f"{m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f}",
                    }
                    for m in extra_meta["model_comparison"]
                ]
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

                e1, e2 = st.columns([1.0, 1.3], gap="medium")
                with e1:
                    fig_cm = plot_confusion_matrix(
                        bm["confusion_matrix"],
                        extra_meta["class_names"],
                        "Confusion Matrix (Best Model)",
                        cmap="PuRd",
                    )
                    st.pyplot(fig_cm, use_container_width=True)
                    plt.close(fig_cm)
                with e2:
                    imp_df = pd.DataFrame(extra_meta["feature_importance"]).head(10)
                    bar_cols = [
                        PALETTE["berry"],
                        PALETTE["cobalt"],
                        PALETTE["emerald"],
                        PALETTE["amber"],
                        PALETTE["cobalt_gold"],
                    ] * 2
                    fig_imp, ax = plt.subplots(figsize=(5.6, 3.7))
                    ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1] * 100, color=bar_cols[: len(imp_df)][::-1])
                    ax.set_xlabel("Normalized Importance (%)")
                    ax.set_title("Top 10 Clinical Feature Importance", fontweight="bold")
                    ax.grid(axis="x", alpha=0.18, color="#64748b")
                    style_matte_ax(fig_imp, ax)
                    fig_imp.tight_layout()
                    st.pyplot(fig_imp, use_container_width=True)
                    plt.close(fig_imp)

    # Mount zero-height live handoff controller FIRST so S3/S4/S5/S6 run smoothly at 60 FPS
    # while the chosen model's @st.cache_resource weights warm up behind the cracked glass!
    if active_handoff:
        crack_handoff(
            event_id=str(active_handoff["event_id"]),
            model_id=active_key,
            title=card["title"],
            border=card["accent"],
            bg=card["bg"],
            key=f"crack_handoff_{active_handoff['event_id']}",
            default=None,
        )
        if not active_handoff.get("preloaded"):
            preload_model_silent(active_key)
            active_handoff["preloaded"] = True
