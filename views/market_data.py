"""Market data explorer: yfinance, CSV upload or labelled synthetic data."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import norm

from config.settings import SETTINGS
from src.market_data.loader import (fetch_yfinance, historical_volatility, load_sample_data, log_returns,
                                    parkinson_volatility, parse_price_csv, summary_statistics, synthetic_prices)
from src.utils.ui import (AMBER, CYAN, GREEN, GREY, RED, banner, download_csv, fmt, guard, kpi_row, page_header, pct,
                          show_chart)
from src.utils.validation import ValidationError

page_header("Market Data Explorer", "Price history and historical volatility", "Data")


@st.cache_data(show_spinner=False, ttl=900)
def cached_fetch(ticker: str, period: str):
    return fetch_yfinance(ticker, period, SETTINGS.request_timeout)


def render():
    source = st.radio("Source", ["Yahoo Finance (yfinance)", "Upload CSV", "Synthetic sample"], horizontal=True,
                      index=0 if SETTINGS.enable_live_data else 2)
    md = None
    if source.startswith("Yahoo"):
        c = st.columns([1, 1, 1, 3])
        ticker = c[0].text_input("Ticker", st.session_state.get("md_ticker", SETTINGS.default_ticker),
                                 help="Yahoo symbol, e.g. AAPL, MSFT, ^NSEI, RELIANCE.NS").strip().upper()
        period = c[1].selectbox("Period", ["6mo", "1y", "2y", "5y", "10y"], index=2)
        c[2].write("")
        if c[2].button("Fetch data", type="primary", width="stretch"):
            st.session_state["md_ticker"] = ticker
            try:
                with st.spinner(f"Downloading {ticker}..."):
                    st.session_state["market_data"] = cached_fetch(ticker, period)
            except ValidationError as exc:
                st.error(str(exc))
            except ConnectionError as exc:
                st.error(f"Could not get live data: {exc}. Check the ticker and your internet connection, "
                         "or use Upload CSV / Synthetic sample instead.")
        md = st.session_state.get("market_data")
        if md is not None and not md.source.startswith("Yahoo"):
            md = None  # don't show data from another source under the Yahoo heading
    elif source == "Upload CSV":
        up = st.file_uploader("CSV with a Date column and a Close (or Adj Close) column; Open/High/Low/Volume optional",
                              type=["csv"])
        if up is not None:
            try:
                st.session_state["market_data"] = parse_price_csv(up, up.name.rsplit(".", 1)[0].upper())
            except ValidationError as exc:
                st.error(f"Could not use this file: {exc}")
        md = st.session_state.get("market_data")
        if md is not None and not md.source.startswith("Uploaded"):
            md = None
    else:
        c = st.columns([1, 1, 1, 3])
        sig = c[0].number_input("Synthetic vol %", 5.0, 150.0, 22.0) / 100
        mu = c[1].number_input("Synthetic drift %", -50.0, 50.0, 7.0) / 100
        seed = int(c[2].number_input("Seed", 0, 10_000, 2024))
        md = load_sample_data() if (abs(sig - 0.22) < 1e-9 and abs(mu - 0.07) < 1e-9 and seed == 2024) else synthetic_prices(756, 100, mu, sig, seed)
        st.session_state["market_data"] = md

    if md is None:
        st.info("No data loaded yet. Fetch a ticker, upload a CSV, or choose the synthetic sample.")
        return
    if md.is_synthetic:
        banner(f"SYNTHETIC DATA · {md.source}. Generated for demonstration; these are not real market prices.", "synth")
    else:
        banner(f"{'LIVE' if md.source.startswith('Yahoo') else 'USER'} DATA · {md.ticker} · {md.source} · "
               f"{md.prices.index[0]:%d %b %Y} to {md.prices.index[-1]:%d %b %Y}", "live")
    for w in md.warnings:
        st.caption(f"⚠ {w}")

    stats = summary_statistics(md)
    pk = parkinson_volatility(md.prices)
    kpi_row([("Last close", fmt(md.last_price, 2), f"{md.prices.index[-1]:%d %b %Y}"),
             ("Historical vol", pct(stats["Historical volatility"]), "close-to-close, annualised", "cyan"),
             ("Parkinson vol", pct(pk) if pk else "n/a", "high-low range estimator", "cyan"),
             ("Ann. log return", pct(stats["Annualised return (log)"]), f"{int(stats['Observations'])} prices", "green"),
             ("Max drawdown", pct(stats["Max drawdown"]), "peak to trough", "red"),
             ("Excess kurtosis", f"{stats['Excess kurtosis']:.2f}", "0 for a normal distribution", "violet")])
    if md.info:
        st.caption("  ·  ".join(f"{k.replace('_', ' ').title()}: {v:,.2f}" if isinstance(v, (int, float)) else f"{k.title()}: {v}"
                                for k, v in md.info.items()))

    px_ = md.prices
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05,
                        subplot_titles=("Price", "Rolling annualised volatility"))
    if {"Open", "High", "Low"}.issubset(px_.columns):
        fig.add_trace(go.Candlestick(x=px_.index, open=px_.Open, high=px_.High, low=px_.Low, close=px_.Close, name="OHLC",
                                     increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    else:
        fig.add_scatter(x=px_.index, y=px_.Close, name="Close", line=dict(color=AMBER), row=1, col=1)
    for w, c_ in ((21, AMBER), (63, CYAN)):
        fig.add_scatter(x=px_.index, y=100 * historical_volatility(md.close, w), name=f"{w}-day vol %", line=dict(color=c_), row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    show_chart(fig, 620, "price")

    r = log_returns(md.close)
    a, b = st.columns(2)
    with a:
        x = np.linspace(r.min(), r.max(), 300)
        fig = go.Figure()
        fig.add_histogram(x=r, nbinsx=80, histnorm="probability density", name="Daily log returns", marker_color=CYAN, opacity=0.7)
        fig.add_scatter(x=x, y=norm.pdf(x, r.mean(), r.std()), name="Normal fit", line=dict(color=AMBER, width=2.5))
        fig.update_layout(title="Return distribution vs normal", xaxis_title="Daily log return")
        show_chart(fig, 360, "hist")
    with b:
        st.markdown("##### Summary statistics")
        st.dataframe(pd.DataFrame({"Statistic": list(stats),
                                   "Value": [f"{v:,.0f}" if k == "Observations" else f"{v:,.4f}" for k, v in stats.items()]}),
                     hide_index=True, width="stretch", height=330)

    st.markdown("##### Use this data elsewhere")
    c = st.columns([1, 1, 2])
    if c[0].button("Set sidebar spot & vol from this data", help="Spot = last close, σ = historical volatility."):
        st.session_state["pending_params"] = {"g_spot": round(md.last_price, 2),
                                              "g_vol_pct": round(100 * stats["Historical volatility"], 2)}
        st.rerun()
    with c[1]:
        download_csv(px_.assign(Source=md.source), f"derivaquant_{md.ticker.lower()}_prices.csv", "Download price history")
    c[2].caption("The Portfolio Risk page uses the loaded returns for historical VaR.")


guard(render)
