"""HomiQ – Public Smart Property Price Predictor (Streamlit Application)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluation import get_metric_explanations
from src.i18n import LANGUAGES, REGION_PRESETS, format_currency, t
from src.preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    HOUSE_STYLE_NAMES,
    NEIGHBORHOOD_NAMES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    inspect_dataset,
    load_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "housing.csv"
MODEL_PATH = BASE_DIR / "models" / "house_price_model.pkl"
RF_MODEL_PATH = BASE_DIR / "models" / "rf_model.pkl"
REPORT_PATH = BASE_DIR / "models" / "evaluation_report.json"
PDF_REPORT_PATH = BASE_DIR / "HomiQ_LT_EduTech_Report.pdf"
LOGO_PATH = BASE_DIR / "assets" / "project_logo.png"

LIGHT_GREEN = "#E06D53"
MINT_ACCENT = "#C2410C"
BG_DARK = "#16100E"
SURFACE_DARK = "#231916"
SURFACE_ELEVATED = "#2E211D"
BORDER_DARK = "#4B3630"
TEXT_LIGHT = "#FAF5F2"
TEXT_MUTED = "#C7B8B2"
USD_TO_INR = 84.5

AREA_UNITS: dict[str, dict[str, float | str]] = {
    "Sq Ft": {"to_sqft": 1.0, "short": "sq ft"},
    "Gaj (Sq Yard)": {"to_sqft": 9.0, "short": "Gaj"},
    "Sq Meters": {"to_sqft": 10.7639, "short": "sq m"},
    "Marla": {"to_sqft": 272.25, "short": "Marla"},
}

FRIENDLY_LABELS: dict[str, str] = {
    "GrLivArea": "Living Area (sq ft)",
    "LotArea": "Plot / Lot Area (sq ft)",
    "BedroomAbvGr": "Bedrooms",
    "FullBath": "Full Bathrooms",
    "YearBuilt": "Year Built",
    "YearRemodAdd": "Remodel Year",
    "GarageCars": "Garage Capacity (Cars)",
    "OverallQual": "Build Quality (1–10)",
    "OverallCond": "House Condition (1–10)",
    "TotalBsmtSF": "Basement Area (sq ft)",
    "Neighborhood": "Neighborhood",
    "HouseStyle": "Stories / House Style",
    "SalePrice": "Sale Price",
}

NAV_PAGES = [
    ("Home Dashboard", "nav_home"),
    ("Explore Dataset", "nav_explore"),
    ("House Price Prediction", "nav_predict"),
    ("Model Performance", "nav_perf"),
    ("About Project", "nav_about"),
]

SVG_ICONS = {
    "database": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>',
    "layers": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "cpu": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "activity": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "home": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 10.5 12 3l9 7.5"/><path d="M6 10v9"/><path d="M18 10v9"/><path d="M6 14.5h12"/><circle cx="12" cy="3" r="1.5" fill="currentColor"/></svg>',
}

st.set_page_config(
    page_title="HomiQ – Public Property Valuation Platform",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Design System Tokens + Glassmorphism + Accessible Interactions
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

    :root {{
        --bg-base: {BG_DARK};
        --surface: {SURFACE_DARK};
        --surface-elevated: {SURFACE_ELEVATED};
        --border: {BORDER_DARK};
        --border-accent: rgba(224, 109, 83, 0.48);
        --primary: {LIGHT_GREEN};
        --primary-strong: {MINT_ACCENT};
        --text-primary: {TEXT_LIGHT};
        --text-muted: {TEXT_MUTED};
        --radius: 12px;
        --transition: 200ms cubic-bezier(0.4, 0, 0.2, 1);
    }}

    html, body, .stApp {{
        background: radial-gradient(ellipse 85% 45% at 50% -8%, rgba(194, 65, 12, 0.18), transparent 62%), var(--bg-base);
        color: var(--text-primary);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    header[data-testid="stHeader"] {{
        background: rgba(22, 16, 14, 0.88);
        backdrop-filter: blur(8px);
    }}

    h1, h2, h3, .navbar-title, .metric-value, .prediction-banner .price {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
    }}

    [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
        display: none;
    }}

    .block-container {{
        padding-top: 3.25rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }}

    /* Visible elevated surfaces for forms, expanders, and charts */
    [data-testid="stForm"] {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        padding: 1.5rem !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4) !important;
    }}
    [data-testid="stExpander"] {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
    }}

    /* Tabs & Inputs */
    [data-baseweb="tab-list"] {{
        gap: 0.5rem;
        background-color: var(--surface);
        padding: 0.35rem;
        border-radius: var(--radius);
        border: 1px solid var(--border);
    }}
    [data-baseweb="tab"] {{
        border-radius: 8px !important;
        color: var(--text-muted) !important;
        font-weight: 600 !important;
        padding: 0.45rem 1rem !important;
    }}
    [data-baseweb="tab"][aria-selected="true"] {{
        background-color: rgba(224, 109, 83, 0.14) !important;
        color: var(--primary) !important;
    }}

    /* Bento Snapshot & Feature Cards */
    .bento-card {{
        background: linear-gradient(160deg, var(--surface) 0%, var(--surface-elevated) 100%);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.4rem 1.5rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        height: 100%;
    }}
    .bento-card h4 {{
        margin: 0 0 0.5rem 0;
        color: var(--primary);
        font-size: 1rem;
        font-weight: 700;
    }}
    .bento-card p {{
        margin: 0;
        color: #D1D5DB;
        font-size: 0.9rem;
        line-height: 1.55;
    }}
    .bento-stat {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 0.55rem 0;
        border-bottom: 1px solid var(--border);
    }}
    .bento-stat:last-child {{
        border-bottom: none;
    }}
    .bento-stat-label {{
        color: var(--text-muted);
        font-size: 0.85rem;
    }}
    .bento-stat-val {{
        color: var(--text-primary);
        font-weight: 700;
        font-size: 0.98rem;
    }}
    .app-footer {{
        margin-top: 2.5rem;
        padding: 1rem 0;
        border-top: 1px solid var(--border);
        text-align: center;
        color: var(--text-muted);
        font-size: 0.82rem;
    }}

    /* Accessible Focus & Pointer States */
    button, a, input, select, [role="button"] {{
        cursor: pointer;
    }}
    button:focus-visible, input:focus-visible, select:focus-visible {{
        outline: 2px solid var(--primary) !important;
        outline-offset: 2px !important;
    }}

    /* Brand Header Strip */
    .navbar-brand {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.6rem 1rem;
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 3px solid var(--primary);
        border-radius: var(--radius);
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    }}
    .brand-icon {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 40px;
        height: 40px;
        border-radius: 10px;
        background: rgba(224, 109, 83, 0.14);
        border: 1px solid var(--border-accent);
        color: var(--primary);
    }}
    .navbar-title {{
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1.15;
    }}
    .navbar-title span {{
        color: var(--primary);
    }}
    .navbar-sub {{
        font-size: 0.8rem;
        color: var(--text-muted);
    }}

    /* Elevated Hero Surface */
    .hero-card {{
        background: linear-gradient(135deg, var(--surface) 0%, var(--surface-elevated) 65%, #3a1f19 100%);
        padding: 2rem 2.25rem;
        border-radius: 16px;
        border: 1.5px solid var(--border-accent);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        margin-bottom: 1.5rem;
    }}
    .hero-badge {{
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        background: rgba(224, 109, 83, 0.16);
        border: 1px solid var(--border-accent);
        color: var(--primary);
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.75rem;
    }}
    .hero-card h1 {{
        margin: 0;
        font-size: clamp(1.65rem, 2.8vw, 2.35rem);
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.025em;
        line-height: 1.2;
    }}
    .hero-card h1 span {{
        color: var(--primary);
    }}
    .hero-card p {{
        margin: 0.65rem 0 0 0;
        color: #D1D5DB;
        font-size: 1rem;
        line-height: 1.6;
        max-width: 780px;
    }}

    /* Elevated KPI Metric Cards */
    .metric-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-top: 3px solid var(--primary);
        border-radius: var(--radius);
        padding: 1.15rem 1.25rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.04);
        margin-bottom: 0.75rem;
        transition: transform var(--transition), border-color var(--transition), box-shadow var(--transition);
    }}
    .metric-card:hover {{
        transform: translateY(-2px);
        background: var(--surface-elevated);
        border-color: var(--border-accent);
        box-shadow: 0 10px 26px rgba(224, 109, 83, 0.14);
    }}
    .metric-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        color: var(--text-muted);
    }}
    .metric-label {{
        font-size: 0.76rem;
        color: var(--text-muted);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }}
    .metric-icon {{
        color: var(--primary);
        opacity: 0.9;
    }}
    .metric-value {{
        font-size: 1.55rem;
        color: var(--text-primary);
        font-weight: 700;
        margin-top: 0.4rem;
        letter-spacing: -0.02em;
    }}

    /* Prediction Result Banner */
    .prediction-banner {{
        background: linear-gradient(135deg, #231916 0%, #3b1c15 100%);
        backdrop-filter: blur(12px);
        color: var(--text-primary);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin: 1.25rem 0;
        border: 1.5px solid var(--primary);
        box-shadow: 0 0 28px rgba(224, 109, 83, 0.2);
    }}
    .prediction-banner .price {{
        font-size: clamp(2rem, 4vw, 2.85rem);
        font-weight: 700;
        color: var(--primary);
        margin: 0.35rem 0;
    }}

    /* Buttons (Primary CTA & Navigation Pills) */
    div.stFormSubmitButton > button,
    div.stButton > button[kind="primary"] {{
        background-color: var(--primary-strong) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: 1px solid var(--primary) !important;
        border-radius: 10px !important;
        transition: transform var(--transition), box-shadow var(--transition), background-color var(--transition) !important;
    }}
    div.stFormSubmitButton > button:hover,
    div.stButton > button[kind="primary"]:hover {{
        background-color: var(--primary) !important;
        color: #16100E !important;
        box-shadow: 0 0 18px rgba(224, 109, 83, 0.4) !important;
        transform: translateY(-1px);
    }}
    div.stButton > button[kind="secondary"] {{
        background-color: var(--surface) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        transition: border-color var(--transition), color var(--transition), background-color var(--transition) !important;
    }}
    div.stButton > button[kind="secondary"]:hover {{
        border-color: var(--primary) !important;
        color: var(--primary) !important;
        background-color: rgba(224, 109, 83, 0.1) !important;
    }}

    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
            transition: none !important;
            animation: none !important;
        }}
        .metric-card:hover, div.stButton > button:hover {{
            transform: none !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def format_inr(amount_inr: float) -> str:
    """Format an amount in Indian Rupees with Cr/Lakhs shorthand for large values."""
    if amount_inr >= 1e7:
        return f"₹{amount_inr:,.0f} ({amount_inr / 1e7:.2f} Cr)"
    if amount_inr >= 1e5:
        return f"₹{amount_inr:,.0f} ({amount_inr / 1e5:.2f} L)"
    return f"₹{amount_inr:,.0f}"


def style_plotly(fig: go.Figure) -> go.Figure:
    """Apply consistent greyish-black and light-green dark styling to Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=SURFACE_DARK,
        plot_bgcolor=BG_DARK,
        font=dict(color=TEXT_LIGHT, family="Inter, sans-serif"),
        title_font=dict(color=LIGHT_GREEN, size=16, family="Space Grotesk, sans-serif"),
        xaxis=dict(gridcolor=BORDER_DARK, zerolinecolor=BORDER_DARK),
        yaxis=dict(gridcolor=BORDER_DARK, zerolinecolor=BORDER_DARK),
        margin=dict(l=20, r=20, t=48, b=20),
    )
    return fig


@st.cache_data
def cached_dataset() -> pd.DataFrame:
    """Load the Ames Housing CSV once and cache it."""
    return load_dataset(DATA_PATH)


@st.cache_resource
def cached_model():
    """Load the persisted Decision Tree Joblib pipeline without retraining."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. Run 'python train.py' first."
        )
    return joblib.load(MODEL_PATH)


@st.cache_resource
def cached_rf_model():
    """Load the persisted Random Forest Joblib pipeline if available."""
    if RF_MODEL_PATH.exists():
        return joblib.load(RF_MODEL_PATH)
    return None


@st.cache_data
def cached_report() -> dict:
    """Load the JSON evaluation report generated by train.py."""
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation report not found at '{REPORT_PATH}'. Run 'python train.py' first."
        )
    with REPORT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def render_metric_card(label: str, value: str, icon_key: str = "activity") -> None:
    icon_svg = SVG_ICONS.get(icon_key, SVG_ICONS["activity"])
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-header">
                <div class="metric-label">{label}</div>
                <div class="metric-icon">{icon_svg}</div>
            </div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_top_navbar() -> tuple[str, str, str]:
    """Render brand strip, independent state/currency & language selectors, and full-width navigation."""
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home Dashboard"
    if "region" not in st.session_state:
        st.session_state.region = "India — Maharashtra (INR ₹)"
    if "lang" not in st.session_state:
        st.session_state.lang = "en"

    lang = st.session_state.lang
    region_list = list(REGION_PRESETS.keys())
    lang_keys = list(LANGUAGES.keys())

    brand_col, reg_col, lang_col = st.columns([2.4, 1.8, 1.3], vertical_alignment="center")
    with brand_col:
        st.markdown(
            f"""
            <div class="navbar-brand">
                <div class="brand-icon">{SVG_ICONS['home']}</div>
                <div>
                    <div class="navbar-title">Hom<span>iQ</span></div>
                    <div class="navbar-sub">{t(lang, 'brand_sub')}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with reg_col:
        st.markdown(
            f'<div style="font-size:0.85rem;color:{TEXT_MUTED};margin-bottom:0.25rem;">{t(lang, "region_label")}</div>',
            unsafe_allow_html=True,
        )
        region = st.selectbox(
            "State / Region & Currency",
            options=region_list,
            key="region",
            label_visibility="collapsed",
        )
    with lang_col:
        st.markdown(
            f'<div style="font-size:0.85rem;color:{TEXT_MUTED};margin-bottom:0.25rem;">{t(lang, "lang_label")}</div>',
            unsafe_allow_html=True,
        )
        lang = st.selectbox(
            "Language",
            options=lang_keys,
            format_func=lambda k: LANGUAGES[k],
            key="lang",
            label_visibility="collapsed",
        )

    nav_cols = st.columns(len(NAV_PAGES), gap="small")
    for idx, (page_key, label_key) in enumerate(NAV_PAGES):
        is_active = st.session_state.active_page == page_key
        if nav_cols[idx].button(
            t(lang, label_key),
            key=f"nav_{page_key}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state.active_page = page_key
            st.rerun()

    st.divider()
    return st.session_state.active_page, lang, region


def page_home(df: pd.DataFrame, report: dict, lang: str, region: str) -> None:
    """Page 1: Home Dashboard."""
    cfg = REGION_PRESETS[region]
    median_usd = float(df["SalePrice"].median())
    max_usd = float(df["SalePrice"].max())
    neigh_count = int(df["Neighborhood"].nunique())

    hero_col, snap_col = st.columns([2.1, 1.1], gap="medium")
    with hero_col:
        st.markdown(
            f"""
            <div class="hero-card" style="margin-bottom: 0;">
                <div class="hero-badge">{t(lang, 'hero_badge')}</div>
                <h1>{t(lang, 'hero_title_prefix')} <span>{cfg['currency_code']} ({cfg['symbol'].strip()})</span></h1>
                <p>{t(lang, 'hero_desc')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with snap_col:
        st.markdown(
            f"""
            <div class="bento-card">
                <h4>{t(lang, 'market_pulse')} ({cfg['currency_code']})</h4>
                <div class="bento-stat">
                    <span class="bento-stat-label">{t(lang, 'median_price')}</span>
                    <span class="bento-stat-val">{format_currency(median_usd, region)}</span>
                </div>
                <div class="bento-stat">
                    <span class="bento-stat-label">{t(lang, 'peak_sale')}</span>
                    <span class="bento-stat-val">{format_currency(max_usd, region)}</span>
                </div>
                <div class="bento-stat">
                    <span class="bento-stat-label">{t(lang, 'covered_neigh')}</span>
                    <span class="bento-stat-val">{neigh_count} Districts</span>
                </div>
                <div class="bento-stat">
                    <span class="bento-stat-label">{t(lang, 'conv_rate')}</span>
                    <span class="bento-stat-val">1 USD = {cfg['symbol']}{cfg['rate']:.2f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    cta1, cta2, cta3 = st.columns([2, 2, 2])
    with cta1:
        if st.button(t(lang, "cta_predict"), key="hero_cta_predict", type="primary", width="stretch"):
            st.session_state.active_page = "House Price Prediction"
            st.rerun()
    with cta2:
        if st.button(t(lang, "cta_explore"), key="hero_cta_explore", type="secondary", width="stretch"):
            st.session_state.active_page = "Explore Dataset"
            st.rerun()
    with cta3:
        if PDF_REPORT_PATH.exists():
            st.download_button(
                label="Download Report (PDF)",
                data=PDF_REPORT_PATH.read_bytes(),
                file_name="HomiQ_LT_EduTech_Report.pdf",
                mime="application/pdf",
                key="hero_download_pdf",
                width="stretch",
            )

    st.write("")
    metrics = report["primary_metrics"]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card(t(lang, "kpi_records"), f"{len(df):,}", "database")
    with col2:
        render_metric_card(t(lang, "kpi_features"), f"{len(FEATURE_COLUMNS)} Core", "layers")
    with col3:
        render_metric_card(t(lang, "kpi_algo"), "Decision Tree", "cpu")
    with col4:
        render_metric_card(t(lang, "kpi_r2"), f"{metrics['r2']:.4f}", "activity")

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown(
            f"""
            <div class="bento-card">
                <h4>Instant {cfg['currency_code']} Valuation</h4>
                <p>Enter living area, bedrooms, quality, and neighborhood to get a real-time Decision Tree estimate in {cfg['currency_code']} ({cfg['symbol'].strip()}).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="bento-card">
                <h4>Interactive Market EDA</h4>
                <p>Explore price distributions, neighborhood benchmarks, correlation matrices, and square-footage trends with Plotly.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="bento-card">
                <h4>Verified ML Benchmarks</h4>
                <p>Compare Decision Tree Regression against Linear Regression and Random Forest with R², MAE, RMSE, and residual plots.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"#### {t(lang, 'accuracy_snap')}")
        st.write(f"- **R² Score:** `{metrics['r2']:.4f}`")
        st.write(f"- **Mean Absolute Error (MAE):** `{format_currency(metrics['mae'], region)}`")
        st.write(f"- **Root Mean Squared Error (RMSE):** `{format_currency(metrics['rmse'], region)}`")
        st.write(f"- **5-Fold Cross-Validation R²:** `{report['cv_r2']:.4f}`")
        st.caption(
            f"Region: {region} (1 USD = {cfg['symbol']}{cfg['rate']:.2f}). "
            "Estimates are statistical projections based on Ames Housing sales records."
        )

    with c2:
        st.markdown(f"#### {t(lang, 'core_features')}")
        feat_df = pd.DataFrame(
            [{"Feature": FRIENDLY_LABELS.get(col, col), "Description": FEATURE_DESCRIPTIONS[col]} for col in FEATURE_COLUMNS]
        )
        st.dataframe(feat_df, width="stretch", hide_index=True)

    # Expanded Front-Page Sections: States/Languages/Currencies, Predict Price, Explore Data, Performance, About
    st.divider()
    st.subheader(f"{t(lang, 'region_label')} & {t(lang, 'lang_label')} Directory")
    dir_rows = [
        {
            "State / Region": r_name,
            "Currency": f"{r_cfg['currency_code']} ({r_cfg['symbol'].strip()})",
            "Rate (per 1 USD)": f"{r_cfg['symbol']}{r_cfg['rate']:.2f}",
            "Regional Language": LANGUAGES[r_cfg.get("regional_lang", r_cfg["default_lang"])],
            "Sample Median Price": format_currency(median_usd, r_name),
        }
        for r_name, r_cfg in REGION_PRESETS.items()
    ]
    st.dataframe(pd.DataFrame(dir_rows), width="stretch", hide_index=True)

    st.divider()
    with st.expander(f"1. {t(lang, 'predict_title')} (Interactive)", expanded=True):
        page_predict(df, cached_model(), report, lang, region, key_prefix="home_")

    st.divider()
    with st.expander(f"2. {t(lang, 'explore_title')}", expanded=True):
        reg_df = df.copy()
        reg_df["SalePriceLocal"] = reg_df["SalePrice"] * cfg["rate"]
        col_ea, col_eb = st.columns(2)
        with col_ea:
            fig_h = px.histogram(
                reg_df, x="SalePriceLocal", nbins=35,
                labels={"SalePriceLocal": f"Price ({cfg['currency_code']})"},
                title=f"Price Distribution ({cfg['currency_code']})",
                color_discrete_sequence=[LIGHT_GREEN],
            )
            st.plotly_chart(style_plotly(fig_h), width="stretch")
        with col_eb:
            neigh_avg = reg_df.groupby("Neighborhood", as_index=False)["SalePriceLocal"].mean().sort_values("SalePriceLocal").tail(10)
            fig_n = px.bar(
                neigh_avg, x="SalePriceLocal", y="Neighborhood", orientation="h",
                labels={"SalePriceLocal": f"Avg Price ({cfg['currency_code']})"},
                title=f"Top 10 Neighborhoods ({cfg['currency_code']})",
                color="SalePriceLocal",
                color_continuous_scale=["#2E211D", MINT_ACCENT, LIGHT_GREEN],
            )
            st.plotly_chart(style_plotly(fig_n), width="stretch")

    st.divider()
    with st.expander(f"3. {t(lang, 'perf_title')}", expanded=True):
        comp_df = pd.DataFrame(report["model_comparison"]).copy()
        comp_df[f"MAE ({cfg['currency_code']})"] = (comp_df["mae"] * cfg["rate"]).round(0).map(lambda x: f"{cfg['symbol']}{x:,.0f}")
        comp_df[f"RMSE ({cfg['currency_code']})"] = (comp_df["rmse"] * cfg["rate"]).round(0).map(lambda x: f"{cfg['symbol']}{x:,.0f}")
        comp_df = comp_df[["Model", "r2", f"MAE ({cfg['currency_code']})", f"RMSE ({cfg['currency_code']})"]].rename(columns={"r2": "R² Score"})
        st.dataframe(comp_df, width="stretch", hide_index=True)

        imp_df = pd.DataFrame(report["feature_importance"]).head(8)
        fig_i = px.bar(
            imp_df.sort_values("Importance", ascending=True),
            x="Importance", y="Feature", orientation="h",
            title="Top 8 Feature Importances (Decision Tree)",
            color="Importance",
            color_continuous_scale=["#2E211D", MINT_ACCENT, LIGHT_GREEN],
        )
        st.plotly_chart(style_plotly(fig_i), width="stretch")

    st.divider()
    with st.expander(f"4. {t(lang, 'about_title')}", expanded=True):
        page_about(lang, region)


def page_explore(df: pd.DataFrame, lang: str, region: str) -> None:
    """Page 2: Explore Dataset."""
    cfg = REGION_PRESETS[region]
    rate = cfg["rate"]
    code = cfg["currency_code"]
    sym = cfg["symbol"]
    st.title(t(lang, "explore_title"))
    info = inspect_dataset(df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Rows", f"{info['shape'][0]:,}", "database")
    with c2:
        render_metric_card("Total Columns", f"{info['shape'][1]}", "layers")
    with c3:
        render_metric_card("Duplicate Rows", f"{info['duplicate_count']}", "cpu")
    with c4:
        render_metric_card("Missing Cells", f"{info['total_missing_cells']:,}", "activity")

    tab1, tab2, tab3 = st.tabs(["Dataset Preview & Stats", "Missing Value Analysis", "Interactive EDA Charts"])

    with tab1:
        st.subheader("Property Sales Records (Readable View)")
        show_raw = st.toggle("Show all 81 raw dataset columns", value=False, key="explore_show_raw")
        if show_raw:
            st.dataframe(df.head(20), width="stretch")
        else:
            readable_df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].head(20).copy()
            readable_df["Neighborhood"] = readable_df["Neighborhood"].map(lambda c: NEIGHBORHOOD_NAMES.get(c, c))
            readable_df["HouseStyle"] = readable_df["HouseStyle"].map(lambda s: HOUSE_STYLE_NAMES.get(s, s))
            readable_df[TARGET_COLUMN] = readable_df[TARGET_COLUMN].map(lambda p: format_currency(float(p), region))
            readable_df = readable_df.rename(columns={**FRIENDLY_LABELS, TARGET_COLUMN: f"Sale Price ({code})"})
            st.dataframe(readable_df, width="stretch", hide_index=True)

        st.subheader(f"Statistical Summary (Prices in {code})")
        stats_src = df[NUMERIC_FEATURES + [TARGET_COLUMN]].copy()
        stats_src[TARGET_COLUMN] = stats_src[TARGET_COLUMN] * rate
        stats_df = stats_src.describe().round(2).rename(
            columns={**FRIENDLY_LABELS, TARGET_COLUMN: f"Sale Price ({code})"},
            index={
                "count": "Total Records",
                "mean": "Average",
                "std": "Std. Deviation",
                "min": "Minimum",
                "25%": "25th Percentile",
                "50%": "Median (50%)",
                "75%": "75th Percentile",
                "max": "Maximum",
            },
        )
        st.dataframe(stats_df.T, width="stretch")

    with tab2:
        st.subheader("Missing Values Across All 81 Columns")
        missing_df = info["missing_table"]
        if missing_df.empty:
            st.success("No missing values found.")
        else:
            st.dataframe(missing_df, width="stretch", hide_index=True)
            fig_miss = px.bar(
                missing_df.head(15),
                x="Missing %",
                y="Column",
                orientation="h",
                title="Top 15 Columns by Missing Value Percentage",
                color="Missing %",
                color_continuous_scale=["#2E211D", MINT_ACCENT, LIGHT_GREEN],
            )
            fig_miss.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(style_plotly(fig_miss), width="stretch")

    with tab3:
        reg_df = df.copy()
        reg_df["SalePriceLocal"] = reg_df["SalePrice"] * rate
        price_label = f"Sale Price ({sym.strip()} {code})"

        st.subheader(f"1. House Price Distribution ({code})")
        fig_hist = px.histogram(
            reg_df, x="SalePriceLocal", nbins=40, marginal="box",
            labels={"SalePriceLocal": price_label},
            title=f"Distribution of SalePrice ({code})", color_discrete_sequence=[LIGHT_GREEN]
        )
        st.plotly_chart(style_plotly(fig_hist), width="stretch")
        q25_usd, q75_usd = df["SalePrice"].quantile([0.25, 0.75])
        st.caption(f"Most homes sell between {format_currency(q25_usd, region)} and {format_currency(q75_usd, region)}, with a right-skewed tail of luxury homes.")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader(f"2. Living Area vs SalePrice ({code})")
            fig_scat = px.scatter(
                reg_df, x="GrLivArea", y="SalePriceLocal", color="OverallQual",
                hover_data=["Neighborhood", "YearBuilt"],
                labels={"SalePriceLocal": price_label, "GrLivArea": "Living Area (sq ft)"},
                title=f"Above-Ground Living Area (sq ft) vs SalePrice ({code})",
                color_continuous_scale=["#4B3630", MINT_ACCENT, LIGHT_GREEN],
            )
            st.plotly_chart(style_plotly(fig_scat), width="stretch")
            st.caption("Larger living areas strongly correlate with higher prices, especially at higher quality ratings.")

        with col_b:
            st.subheader(f"3. House Age vs SalePrice ({code})")
            reg_df["HouseAge"] = reg_df["YrSold"] - reg_df["YearBuilt"]
            fig_age = px.scatter(
                reg_df, x="HouseAge", y="SalePriceLocal", opacity=0.7,
                labels={"SalePriceLocal": price_label, "HouseAge": "House Age (Years)"},
                title=f"House Age at Sale vs SalePrice ({code})", color_discrete_sequence=[MINT_ACCENT]
            )
            st.plotly_chart(style_plotly(fig_age), width="stretch")
            st.caption("Newer homes (lower age) generally command higher sale prices.")

        col_c, col_d = st.columns(2)
        with col_c:
            st.subheader(f"4. Bedrooms vs SalePrice ({code})")
            fig_bed = px.box(
                reg_df, x="BedroomAbvGr", y="SalePriceLocal",
                labels={"SalePriceLocal": price_label, "BedroomAbvGr": "Bedrooms"},
                title=f"Bedrooms Above Grade vs SalePrice ({code})",
                color_discrete_sequence=[LIGHT_GREEN],
            )
            st.plotly_chart(style_plotly(fig_bed), width="stretch")
            st.caption("Prices rise from 1 to 4 bedrooms; 5+ bedroom homes show wider variance.")

        with col_d:
            st.subheader(f"5. Full Bathrooms vs SalePrice ({code})")
            fig_bath = px.box(
                reg_df, x="FullBath", y="SalePriceLocal",
                labels={"SalePriceLocal": price_label, "FullBath": "Full Bathrooms"},
                title=f"Full Bathrooms vs SalePrice ({code})",
                color_discrete_sequence=[MINT_ACCENT],
            )
            st.plotly_chart(style_plotly(fig_bath), width="stretch")
            st.caption("Properties with 2 or 3 full bathrooms have substantially higher median prices.")

        st.subheader(f"6. Neighborhood-wise Average SalePrice ({code})")
        neigh_avg = (
            reg_df.groupby("Neighborhood", as_index=False)["SalePriceLocal"]
            .mean()
            .sort_values("SalePriceLocal", ascending=True)
        )
        neigh_avg["Neighborhood Name"] = neigh_avg["Neighborhood"].map(lambda c: NEIGHBORHOOD_NAMES.get(c, c))
        fig_neigh = px.bar(
            neigh_avg, x="SalePriceLocal", y="Neighborhood Name", orientation="h",
            labels={"SalePriceLocal": f"Average Price ({code})", "Neighborhood Name": "Neighborhood"},
            title=f"Average House Price by Neighborhood ({code})",
            color="SalePriceLocal",
            color_continuous_scale=["#2E211D", MINT_ACCENT, LIGHT_GREEN],
        )
        fig_neigh.update_layout(height=600)
        st.plotly_chart(style_plotly(fig_neigh), width="stretch")
        st.caption("Location strongly impacts value: Northridge, Northridge Heights, and Stone Brook lead the market.")

        st.subheader("7. Correlation Heatmap (Core Numerical Features)")
        corr_df = df[NUMERIC_FEATURES + [TARGET_COLUMN]].rename(columns=FRIENDLY_LABELS)
        corr = corr_df.corr().round(2)
        fig_corr = px.imshow(
            corr, text_auto=True,
            color_continuous_scale=["#231916", "#4B3630", MINT_ACCENT, LIGHT_GREEN],
            zmin=-1, zmax=1, title="Correlation Matrix",
        )
        st.plotly_chart(style_plotly(fig_corr), width="stretch")
        st.caption("OverallQual (0.79) and GrLivArea (0.71) show the strongest linear correlation with SalePrice.")


def page_predict(df: pd.DataFrame, model, report: dict, lang: str, region: str, key_prefix: str = "") -> None:
    """Page 3: Interactive House Price Prediction."""
    cfg = REGION_PRESETS[region]
    rate = cfg["rate"]
    code = cfg["currency_code"]
    sym = cfg["symbol"]
    if not key_prefix:
        st.title(t(lang, "predict_title"))
    st.write(f"{t(lang, 'predict_desc')} ({region})")

    neighborhoods = sorted(df["Neighborhood"].dropna().unique().tolist())
    house_styles = sorted(df["HouseStyle"].dropna().unique().tolist())

    u_col, m_col = st.columns([1.4, 1.2])
    with u_col:
        area_unit = st.segmented_control(
            "Area Measurement Unit (Living Area, Plot & Basement)",
            options=list(AREA_UNITS.keys()),
            default="Gaj (Sq Yard)",
            key=f"{key_prefix}area_unit_ctrl",
        )
        if not area_unit:
            area_unit = "Gaj (Sq Yard)"
    with m_col:
        model_choice = st.selectbox(
            "Prediction Model",
            options=[
                "Random Forest (High Accuracy — R² 0.88)",
                "Decision Tree (Primary — R² 0.68)",
            ],
            index=0,
            key=f"{key_prefix}model_choice",
        )

    unit_factor = float(AREA_UNITS[area_unit]["to_sqft"])
    unit_short = str(AREA_UNITS[area_unit]["short"])

    liv_max = max(10, int(round(6000 / unit_factor)))
    liv_def = min(liv_max, max(1, int(round(1650 / unit_factor))))

    lot_max = max(10, int(round(50000 / unit_factor)))
    lot_def = min(lot_max, max(1, int(round(9500 / unit_factor))))

    bsmt_max = max(10, int(round(4000 / unit_factor)))
    bsmt_def = min(bsmt_max, int(round(950 / unit_factor)))

    with st.form(f"{key_prefix}prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            living_area_unit = st.slider(
                f"Living Area ({unit_short})",
                min_value=0,
                max_value=liv_max,
                value=liv_def,
                key=f"{key_prefix}liv_{unit_short}",
                help=f"{FEATURE_DESCRIPTIONS['GrLivArea']} (1 {unit_short} = {unit_factor:g} sq ft)",
            )
            lot_area_unit = st.slider(
                f"Lot / Plot Area ({unit_short})",
                min_value=0,
                max_value=lot_max,
                value=lot_def,
                key=f"{key_prefix}lot_{unit_short}",
                help=f"{FEATURE_DESCRIPTIONS['LotArea']} (1 {unit_short} = {unit_factor:g} sq ft)",
            )
            bedrooms = st.select_slider(
                "Bedrooms",
                options=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                value=3,
                key=f"{key_prefix}bed",
                help=FEATURE_DESCRIPTIONS["BedroomAbvGr"],
            )
            bathrooms = st.select_slider(
                "Full Bathrooms",
                options=[0, 1, 2, 3, 4],
                value=2,
                key=f"{key_prefix}bath",
                help=FEATURE_DESCRIPTIONS["FullBath"],
            )

        with c2:
            neighborhood = st.selectbox(
                "Neighborhood",
                options=neighborhoods,
                format_func=lambda code_n: f"{code_n} — {NEIGHBORHOOD_NAMES.get(code_n, code_n)}",
                help=FEATURE_DESCRIPTIONS["Neighborhood"],
            )
            house_style = st.selectbox(
                "Stories / House Style",
                options=house_styles,
                format_func=lambda style_s: f"{style_s} — {HOUSE_STYLE_NAMES.get(style_s, style_s)}",
                help=FEATURE_DESCRIPTIONS["HouseStyle"],
            )
            year_built = st.slider(
                "Year Built",
                min_value=1872,
                max_value=2026,
                value=2002,
                help=FEATURE_DESCRIPTIONS["YearBuilt"],
            )
            year_remod = st.slider(
                "Remodel / Renovation Year",
                min_value=1950,
                max_value=2026,
                value=2006,
                help=FEATURE_DESCRIPTIONS["YearRemodAdd"],
            )

        with c3:
            garage_cars = st.select_slider(
                "Garage Capacity (Cars)",
                options=[0, 1, 2, 3, 4],
                value=2,
                help=FEATURE_DESCRIPTIONS["GarageCars"],
            )
            overall_qual = st.slider(
                "Overall Quality (1–10)",
                min_value=1,
                max_value=10,
                value=7,
                help=FEATURE_DESCRIPTIONS["OverallQual"],
            )
            overall_cond = st.slider(
                "Overall Condition (1–10)",
                min_value=1,
                max_value=10,
                value=5,
                help=FEATURE_DESCRIPTIONS["OverallCond"],
            )
            bsmt_area_unit = st.slider(
                f"Total Basement Area ({unit_short})",
                min_value=0,
                max_value=bsmt_max,
                value=bsmt_def,
                key=f"{key_prefix}bsmt_{unit_short}",
                help=f"{FEATURE_DESCRIPTIONS['TotalBsmtSF']} (1 {unit_short} = {unit_factor:g} sq ft)",
            )

        submitted = st.form_submit_button(t(lang, "predict_btn"), type="primary", width="stretch")

    if submitted:
        if living_area_unit <= 0 or lot_area_unit <= 0 or (bedrooms == 0 and bathrooms == 0):
            st.error(
                "Invalid property input: **Living Area**, **Lot / Plot Area**, and at least **1 Bedroom or Bathroom** "
                "must be greater than zero to estimate a house price."
            )
            return

        gr_liv_area = int(round(living_area_unit * unit_factor))
        lot_area = int(round(lot_area_unit * unit_factor))
        total_bsmt_sf = int(round(bsmt_area_unit * unit_factor))
        input_data = pd.DataFrame(
            [
                {
                    "GrLivArea": gr_liv_area,
                    "LotArea": lot_area,
                    "BedroomAbvGr": int(bedrooms),
                    "FullBath": int(bathrooms),
                    "YearBuilt": int(year_built),
                    "YearRemodAdd": int(max(year_remod, year_built)),
                    "GarageCars": int(garage_cars),
                    "OverallQual": int(overall_qual),
                    "OverallCond": int(overall_cond),
                    "TotalBsmtSF": total_bsmt_sf,
                    "Neighborhood": str(neighborhood),
                    "HouseStyle": str(house_style),
                }
            ]
        )

        active_model = model
        if model_choice.startswith("Random Forest"):
            rf_model = cached_rf_model()
            if rf_model is not None:
                active_model = rf_model

        try:
            predicted_usd = float(active_model.predict(input_data)[0])
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        predicted_local = predicted_usd * rate
        mae_usd = float(report["primary_metrics"]["mae"])
        low_usd = max(10000.0, predicted_usd - mae_usd)
        high_usd = predicted_usd + mae_usd
        price_per_unit = predicted_local / max(1, living_area_unit)
        neigh_avg_usd = float(df.loc[df["Neighborhood"] == neighborhood, "SalePrice"].mean())
        overall_avg_usd = float(df["SalePrice"].mean())
        diff_pct = ((predicted_usd - neigh_avg_usd) / neigh_avg_usd) * 100
        direction = "above" if diff_pct >= 0 else "below"

        st.markdown(
            f"""
            <div class="prediction-banner">
                <div>{t(lang, 'est_val')} ({code})</div>
                <div class="price">{format_currency(predicted_usd, region)}</div>
                <div>Neighborhood: {neighborhood} ({NEIGHBORHOOD_NAMES.get(neighborhood, neighborhood)}) • {region}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pk1, pk2, pk3 = st.columns(3)
        with pk1:
            render_metric_card(
                "Estimated Range (± Test MAE)",
                f"{format_currency(low_usd, region)} – {format_currency(high_usd, region)}",
                "activity",
            )
        with pk2:
            render_metric_card(
                f"Rate per {unit_short}",
                f"{sym}{price_per_unit:,.0f} / {unit_short}",
                "layers",
            )
        with pk3:
            render_metric_card(
                f"vs {neighborhood} Avg",
                f"{diff_pct:+.1f}% ({direction})",
                "database",
            )

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Entered Property Details")
            readable_rows = [
                {"Property Feature": "Living Area", "Entered Value": f"{living_area_unit} {unit_short} ({gr_liv_area:,} sq ft)"},
                {"Property Feature": "Plot / Lot Area", "Entered Value": f"{lot_area_unit} {unit_short} ({lot_area:,} sq ft)"},
                {"Property Feature": "Basement Area", "Entered Value": f"{bsmt_area_unit} {unit_short} ({total_bsmt_sf:,} sq ft)"},
                {"Property Feature": "Bedrooms", "Entered Value": str(bedrooms)},
                {"Property Feature": "Full Bathrooms", "Entered Value": str(bathrooms)},
                {"Property Feature": "Neighborhood", "Entered Value": f"{NEIGHBORHOOD_NAMES.get(neighborhood, neighborhood)} ({neighborhood})"},
                {"Property Feature": "Stories / Style", "Entered Value": HOUSE_STYLE_NAMES.get(house_style, house_style)},
                {"Property Feature": "Year Built", "Entered Value": str(year_built)},
                {"Property Feature": "Remodel Year", "Entered Value": str(max(year_remod, year_built))},
                {"Property Feature": "Garage Capacity", "Entered Value": f"{garage_cars} Car(s)"},
                {"Property Feature": "Build Quality", "Entered Value": f"{overall_qual} / 10"},
                {"Property Feature": "House Condition", "Entered Value": f"{overall_cond} / 10"},
            ]
            st.dataframe(pd.DataFrame(readable_rows), width="stretch", hide_index=True)

        with col_right:
            st.subheader(f"Market Context Comparison ({code})")
            comp_df = pd.DataFrame(
                {
                    "Benchmark": ["Your Predicted Home", f"{neighborhood} Average", "Overall Market Average"],
                    f"Price ({code})": [predicted_local, neigh_avg_usd * rate, overall_avg_usd * rate],
                }
            )
            fig_comp = px.bar(
                comp_df, x="Benchmark", y=f"Price ({code})", color="Benchmark",
                text_auto=",.0f", title=f"Predicted Price vs Market Averages ({sym.strip()} {code})",
                color_discrete_sequence=[LIGHT_GREEN, "#6B7280", "#4B3630"],
            )
            fig_comp.update_traces(texttemplate=f"{sym}%{{y:,.0f}}")
            fig_comp.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig_comp), width="stretch")

        st.info(
            f"**Prediction Explanation:** Based on an overall quality rating of **{overall_qual}/10**, "
            f"**{gr_liv_area:,} sq ft** of living area, **{total_bsmt_sf:,} sq ft** basement, "
            f"**{garage_cars}-car** garage, and construction year **{year_built}**, the Decision Tree model "
            f"estimates **{format_currency(predicted_usd, region)}**, which is **{abs(diff_pct):.1f}% {direction}** the "
            f"{neighborhood} neighborhood average ({format_currency(neigh_avg_usd, region)})."
        )


def page_performance(report: dict, lang: str, region: str) -> None:
    """Page 4: Model Performance."""
    cfg = REGION_PRESETS[region]
    rate = cfg["rate"]
    code = cfg["currency_code"]
    sym = cfg["symbol"]
    st.title(t(lang, "perf_title"))
    metrics = report["primary_metrics"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("R² Score", f"{metrics['r2']:.4f}", "activity")
    with c2:
        render_metric_card(f"MAE ({code})", format_currency(metrics["mae"], region), "layers")
    with c3:
        render_metric_card(f"MSE ({code}²)", f"{metrics['mse'] * (rate ** 2):,.0f}", "cpu")
    with c4:
        render_metric_card(f"RMSE ({code})", format_currency(metrics["rmse"], region), "database")

    with st.expander("What do these metrics mean? (Simple Explanations)", expanded=False):
        for name, desc in get_metric_explanations().items():
            st.markdown(f"- **{name}:** {desc}")

    st.subheader("Best Hyperparameters (GridSearchCV, 5-Fold CV)")
    st.json(report["best_params"])

    st.subheader("Model Performance Comparison (Test Set)")
    comp_df = pd.DataFrame(report["model_comparison"]).copy()
    comp_df[f"MAE ({sym.strip()} {code})"] = (comp_df["mae"] * rate).round(0).map(lambda x: f"{sym}{x:,.0f}")
    comp_df[f"RMSE ({sym.strip()} {code})"] = (comp_df["rmse"] * rate).round(0).map(lambda x: f"{sym}{x:,.0f}")
    comp_df = comp_df[["Model", "r2", f"MAE ({sym.strip()} {code})", f"RMSE ({sym.strip()} {code})"]].rename(columns={"r2": "R² Score"})
    st.dataframe(comp_df, width="stretch", hide_index=True)

    fig_cmp = px.bar(
        comp_df, x="Model", y="R² Score", color="Model", text_auto=".4f",
        title="R² Score Comparison Across Models",
        color_discrete_sequence=[LIGHT_GREEN, "#6B7280", MINT_ACCENT],
    )
    fig_cmp.update_layout(showlegend=False, yaxis_range=[0, 1])
    st.plotly_chart(style_plotly(fig_cmp), width="stretch")

    actual = np.array(report["test_predictions"]["actual"]) * rate
    predicted = np.array(report["test_predictions"]["predicted"]) * rate
    residuals = actual - predicted

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader(f"Actual vs Predicted House Prices ({code})")
        fig_avp = px.scatter(
            x=actual, y=predicted, opacity=0.75,
            labels={"x": f"Actual SalePrice ({sym.strip()} {code})", "y": f"Predicted SalePrice ({sym.strip()} {code})"},
            title="Actual vs Predicted (Decision Tree)",
            color_discrete_sequence=[LIGHT_GREEN],
        )
        min_val, max_val = float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))
        fig_avp.add_trace(
            go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode="lines", name="Ideal Fit", line=dict(color="#C7B8B2", dash="dash")
            )
        )
        st.plotly_chart(style_plotly(fig_avp), width="stretch")

    with col_r:
        st.subheader(f"Residual Analysis ({code})")
        fig_res = px.scatter(
            x=predicted, y=residuals, opacity=0.75,
            labels={"x": f"Predicted SalePrice ({sym.strip()} {code})", "y": f"Residual ({sym.strip()} {code})"},
            title="Residuals vs Predicted Values",
            color_discrete_sequence=[MINT_ACCENT],
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="#9CA3AF")
        st.plotly_chart(style_plotly(fig_res), width="stretch")

    st.subheader("Top Feature Importances (Decision Tree)")
    imp_df = pd.DataFrame(report["feature_importance"])
    fig_imp = px.bar(
        imp_df.sort_values("Importance", ascending=True),
        x="Importance", y="Feature", orientation="h",
        title="Feature Importance Ranking",
        color="Importance",
        color_continuous_scale=["#2E211D", MINT_ACCENT, LIGHT_GREEN],
    )
    st.plotly_chart(style_plotly(fig_imp), width="stretch")


def page_about(lang: str, region: str) -> None:
    """Page 5: About Project."""
    cfg = REGION_PRESETS[region]
    st.title(t(lang, "about_title"))
    st.markdown(
        f"""
        ### Public Real-Estate Valuation Platform
        **HomiQ** is an open, interactive Machine Learning web application designed to estimate residential
        property prices from structural and location features using the **Ames Housing Dataset** (1,460 verified
        property sales).

        ### Multi-State & Multi-Language Support
        - **Active Region / Currency:** `{region}` (`1 USD = {cfg['symbol']}{cfg['rate']:.2f}`)
        - **Active Language:** `{LANGUAGES[lang]}`
        - Supported Indian States & Global Regions: Maharashtra, Delhi NCR, Karnataka, Tamil Nadu, Telangana, Gujarat, West Bengal, USA, UK, EU, UAE, and Japan.

        ### How It Works
        1. **Data Cleaning:** Deduplication, target validation, and removal of 2 extreme Ames partial-sale outliers (`GrLivArea > 4000` & `SalePrice < $300k`).
        2. **Consistent Preprocessing:** `ColumnTransformer` applying median `SimpleImputer` to numeric features and `OneHotEncoder(handle_unknown="ignore")` to `Neighborhood`.
        3. **Model Training & Tuning:** 80:20 train-test split (`random_state=42`) with 5-fold `GridSearchCV` tuning `DecisionTreeRegressor` (`max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`).
        4. **Benchmarking & Evaluation:** Evaluated with R², MAE, MSE, and RMSE on unseen test data alongside Linear Regression and Random Forest.

        ### Technology Stack
        - **Backend & ML:** Python 3, NumPy, Pandas, Scikit-learn, Joblib
        - **Frontend & Analytics:** Streamlit, Plotly, Matplotlib, Seaborn
        """
    )


def main() -> None:
    page, lang, region = render_top_navbar()
    cfg = REGION_PRESETS[region]

    try:
        df = cached_dataset()
        model = cached_model()
        report = cached_report()
    except Exception as exc:
        st.error(f"Application initialization error: {exc}")
        st.stop()

    if page == "Home Dashboard":
        page_home(df, report, lang, region)
    elif page == "Explore Dataset":
        page_explore(df, lang, region)
    elif page == "House Price Prediction":
        page_predict(df, model, report, lang, region)
    elif page == "Model Performance":
        page_performance(report, lang, region)
    elif page == "About Project":
        page_about(lang, region)

    st.markdown(
        f'<div class="app-footer">HomiQ • Ames Housing Dataset (1,460 Records) • Decision Tree Regression • {region} ({LANGUAGES[lang]})</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
