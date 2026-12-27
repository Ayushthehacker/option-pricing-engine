"""DerivaQuant: options pricing and quantitative risk analytics (Streamlit entry point).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from config.settings import configure_logging  # noqa: E402
from src.utils.ui import apply_style, init_state, sidebar_inputs  # noqa: E402

st.set_page_config(page_title="DerivaQuant", page_icon="◆", layout="wide", initial_sidebar_state="expanded")
configure_logging()
init_state()
apply_style()

PAGES = {
    "Platform": [
        st.Page("views/overview.py", title="Overview Dashboard", icon=":material/dashboard:", url_path="overview", default=True),
    ],
    "Pricing": [
        st.Page("views/options_pricer.py", title="Options Pricing", icon=":material/calculate:", url_path="pricing"),
        st.Page("views/model_comparison.py", title="Model Comparison", icon=":material/compare_arrows:", url_path="models"),
        st.Page("views/monte_carlo_lab.py", title="Monte Carlo Lab", icon=":material/scatter_plot:", url_path="monte-carlo"),
        st.Page("views/greeks_analysis.py", title="Greeks Analysis", icon=":material/functions:", url_path="greeks"),
        st.Page("views/implied_volatility.py", title="Implied Volatility", icon=":material/ssid_chart:", url_path="implied-vol"),
    ],
    "Risk": [
        st.Page("views/risk_analytics.py", title="Portfolio Risk", icon=":material/shield:", url_path="risk"),
        st.Page("views/delta_hedging.py", title="Delta Hedging", icon=":material/balance:", url_path="hedging"),
    ],
    "Data & Docs": [
        st.Page("views/market_data.py", title="Market Data Explorer", icon=":material/candlestick_chart:", url_path="market-data"),
        st.Page("views/methodology.py", title="Methodology", icon=":material/menu_book:", url_path="methodology"),
    ],
}

nav = st.navigation(PAGES)
with st.sidebar:
    st.markdown("<div style='font-family:monospace;font-size:1.15rem;font-weight:700;color:#F5A524;"
                "letter-spacing:0.08em;margin-top:-8px'>◆ DERIVAQUANT</div>"
                "<div style='color:#8C98A6;font-size:0.75rem;margin-bottom:6px'>Options pricing &amp; risk analytics</div>",
                unsafe_allow_html=True)
sidebar_inputs()
with st.sidebar:
    st.caption("Educational tool. Model outputs are estimates, not investment advice.")
nav.run()
