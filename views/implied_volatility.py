"""Implied volatility solver, smile, skew and surface."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import SETTINGS
from src.greeks.analytical import bs_greeks
from src.market_data.loader import fetch_option_chain, fetch_yfinance
from src.pricing.black_scholes import bs_price, option_bounds
from src.pricing.heston import HestonParams
from src.utils.ui import (AMBER, CYAN, GREEN, GREY, RED, VIOLET, banner, download_csv, fmt, guard, kpi, kpi_row, page_header,
                          params, option_type, pct, show_chart)
from src.volatility.implied_vol import implied_volatility
from src.volatility.surface import chain_to_iv, skew_metrics, synthetic_heston_surface

page_header("Implied Volatility", "Brent's-method inversion, smile, skew and surface", "IV")


@st.cache_data(show_spinner=False)
def heston_surface(spot, rate, q, v0, kappa, theta, xi, rho):
    return synthetic_heston_surface(spot, rate, q, HestonParams(v0, kappa, theta, xi, rho))


@st.cache_data(show_spinner=False, ttl=900)
def live_surface(ticker, rate, q):
    md = fetch_yfinance(ticker, "5d", SETTINGS.request_timeout)
    chain = fetch_option_chain(ticker)
    return chain_to_iv(chain, md.last_price, rate, q, pd.Timestamp.today().normalize()), md.last_price


def calculator():
    p = params()
    no_v = {k: v for k, v in p.items() if k != "volatility"}
    c = st.columns(4)
    kind = c[0].selectbox("Option", ["call", "put"], index=0 if option_type() == "call" else 1, key="iv_kind")
    default_price = float(round(bs_price(**p, option_type=kind), 4)) if p["maturity"] > 0 else 1.0
    price = c[1].number_input("Market option price", min_value=0.0, value=default_price, step=0.05, format="%.4f",
                              help="Enter a quoted premium. Default = BSM price at the sidebar σ, so the solver should return that σ.")
    lo, hi = option_bounds(**no_v, option_type=kind)
    with c[2]:
        kpi("Arbitrage lower bound", fmt(lo), "no σ below this price", "red")
    with c[3]:
        kpi("Arbitrage upper bound", fmt(hi), "no σ above this price", "red")
    st.write("")
    res = implied_volatility(price, **no_v, option_type=kind)
    if res.converged:
        vega = bs_greeks(**no_v, volatility=res.implied_vol, option_type=kind).vega
        kpi_row([("Implied volatility", pct(res.implied_vol, 4), "annualised"),
                 ("Status", "Converged", res.message, "green"),
                 ("Iterations", str(res.iterations), "Brent's method", "cyan"),
                 ("Repricing error", f"{res.price_error:.1e}", "BS(σ_imp) − market", "violet"),
                 ("IV per +0.01 price", f"{0.01 / vega:.4f} pts" if vega > 0 else "n/a", "= 0.01 / vega", "violet")])
    else:
        kpi_row([("Implied volatility", "Not defined", "no value is invented", "red"),
                 ("Status", "Not converged", "", "red")])
        st.error(res.message)
    vols = np.linspace(0.005, 1.5, 300)
    curve = bs_price(**no_v, volatility=vols, option_type=kind) if p["maturity"] > 0 else np.zeros_like(vols)
    fig = go.Figure()
    fig.add_scatter(x=100 * vols, y=curve, name="BSM price(σ)", line=dict(color=AMBER, width=2.5))
    fig.add_hline(y=price, line=dict(color=CYAN, dash="dash"), annotation_text="market price")
    fig.add_hline(y=lo, line=dict(color=RED, dash="dot"), annotation_text="lower bound")
    if res.converged:
        fig.add_scatter(x=[100 * res.implied_vol], y=[price], mode="markers", marker=dict(size=12, color=GREEN), name="Solution")
    fig.update_layout(title="The solver finds where the model price curve crosses the market price",
                      xaxis_title="Volatility (%)", yaxis_title="Option price")
    show_chart(fig, 380, "ivcurve")
    st.caption("Price is strictly increasing in σ (vega > 0), so there is at most one solution. Brent's method "
               "brackets it between 0.0001% and 500%. If the price breaks an arbitrage bound, no σ exists and none is reported.")


def surface_view():
    p = params()
    src = st.radio("Data source", ["Synthetic (Heston model)", "Live option chain (yfinance)"], horizontal=True,
                   help="Live needs internet access to Yahoo Finance. Synthetic prices come from the Heston model.")
    if src.startswith("Live"):
        c1, c2 = st.columns([1, 3])
        ticker = c1.text_input("Ticker", SETTINGS.default_ticker).strip().upper()
        if not c1.button("Fetch option chain", type="primary"):
            st.info("Enter a ticker with listed options and press **Fetch option chain**.")
            return
        try:
            with st.spinner(f"Downloading option chain for {ticker}..."):
                df, spot = live_surface(ticker, p["rate"], p["dividend_yield"])
        except Exception as exc:  # network, ticker, or data errors
            st.error(f"Live option data unavailable: {exc}. Switch to the synthetic source to explore the tools.")
            return
        banner(f"LIVE DATA · {ticker} option chain from Yahoo Finance via yfinance. Spot {spot:.2f}. "
               f"Mid prices inverted with Brent's method; {int((~df.converged).sum())} of {len(df)} quotes could not be "
               "inverted and are excluded (not filled in). Rates and dividends taken from the sidebar.", "live")
        df = df[df.converged]
        df = df[((df["type"] == "put") & (df["moneyness"] < 1)) | ((df["type"] == "call") & (df["moneyness"] >= 1))]
    else:
        with st.container(border=True):
            c = st.columns(5)
            v0 = c[0].slider("v0 (initial variance)", 0.01, 0.25, 0.04, 0.005, help="0.04 = 20% instantaneous vol.")
            theta = c[1].slider("θ (long-run variance)", 0.01, 0.25, 0.04, 0.005)
            kappa = c[2].slider("κ (mean reversion)", 0.1, 10.0, 2.0, 0.1)
            xi = c[3].slider("ξ (vol of vol)", 0.05, 1.5, 0.5, 0.05, help="Drives smile curvature.")
            rho = c[4].slider("ρ (spot-vol correlation)", -0.95, 0.95, -0.7, 0.05, help="Negative ρ gives equity-style downside skew.")
        hp = HestonParams(v0, kappa, theta, xi, rho)
        with st.spinner("Pricing a Heston grid and inverting every price..."):
            df = heston_surface(p["spot"], p["rate"], p["dividend_yield"], v0, kappa, theta, xi, rho)
        failed = int((~df.converged).sum())
        banner("SYNTHETIC DATA · Option prices generated by the Heston stochastic-volatility model with the parameters "
               "above, then inverted to Black-Scholes implied volatility exactly as market quotes would be. These are not "
               f"market prices. Feller condition 2κθ ≥ ξ²: {'met' if hp.feller_satisfied else 'NOT met'}. "
               f"{failed} grid points could not be inverted and are left blank.", "synth")
        df = df[df.converged]
    if df.empty:
        st.warning("No implied volatilities could be computed.")
        return
    mats = sorted(df["maturity"].unique())
    t1, t2, t3 = st.tabs(["Smile by maturity", "Skew term structure", "3-D surface"])
    with t1:
        fig = go.Figure()
        palette = [AMBER, CYAN, GREEN, VIOLET, RED, GREY]
        for m, c in zip(mats, palette * 5):
            s = df[df.maturity == m].sort_values("moneyness")
            fig.add_scatter(x=s.moneyness, y=100 * s.implied_vol, mode="lines+markers", name=f"T = {m:.2f}y",
                            line=dict(color=c), marker=dict(size=5))
        fig.add_vline(x=1.0, line=dict(color=GREY, dash="dash"))
        fig.update_layout(title="Implied volatility smile (OTM puts left of spot, OTM calls right)",
                          xaxis_title="Moneyness K / S", yaxis_title="Implied vol (%)")
        show_chart(fig, 420, "smile")
    with t2:
        met = pd.DataFrame([{"Maturity": m, **skew_metrics(df[df.maturity == m])} for m in mats])
        fig = go.Figure()
        fig.add_scatter(x=met.Maturity, y=100 * met["ATM vol"], name="ATM vol (%)", line=dict(color=AMBER, width=2.5))
        fig.add_scatter(x=met.Maturity, y=100 * met["Skew (90%-110%)"], name="Skew: IV(90%) − IV(110%), pts", line=dict(color=CYAN, width=2.5))
        fig.add_scatter(x=met.Maturity, y=100 * met["Smile curvature"], name="Curvature, pts", line=dict(color=GREEN, width=2.5))
        fig.update_layout(title="ATM level, skew and curvature by maturity", xaxis_title="Maturity (years)", yaxis_title="Vol points")
        show_chart(fig, 400, "skew")
        st.dataframe(met.style.format({"Maturity": "{:.3f}", "ATM vol": "{:.2%}", "Skew (90%-110%)": "{:+.2%}",
                                       "Smile curvature": "{:+.2%}"}), hide_index=True, width="stretch")
        st.caption("Positive skew means downside puts trade at higher implied vol than upside calls, the usual equity "
                   "pattern (crash risk and spot-vol correlation). Skew typically flattens with maturity.")
    with t3:
        piv = df.pivot_table(index="maturity", columns=df["moneyness"].round(3), values="implied_vol")
        fig = go.Figure(go.Surface(x=piv.columns.values, y=piv.index.values, z=100 * piv.values, colorscale="Cividis",
                                   colorbar=dict(title="IV %")))
        fig.update_layout(title="Implied volatility surface", scene=dict(xaxis_title="K / S", yaxis_title="Maturity (y)",
                          zaxis_title="IV (%)", camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8))), margin=dict(l=0, r=0, t=50, b=0))
        show_chart(fig, 560, "surf")
    download_csv(df.reset_index(drop=True), "derivaquant_iv_surface.csv", "Download surface data")


tab_a, tab_b = st.tabs(["Implied volatility calculator", "Smile, skew & surface"])
with tab_a:
    guard(calculator)
with tab_b:
    guard(surface_view)
