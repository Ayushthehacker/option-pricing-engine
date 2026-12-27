"""Overview dashboard: live snapshot of the current inputs and a validation check."""

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.greeks.analytical import bs_greeks
from src.pricing.binomial import binomial_price
from src.pricing.black_scholes import bs_price, bsm_report
from src.pricing.finite_difference import crank_nicolson_price
from src.simulation.monte_carlo import monte_carlo_price
from src.utils.ui import AMBER, CYAN, GREY, banner, fmt, guard, kpi_row, page_header, params, show_chart

page_header("Overview", "Options pricing & quantitative risk analytics", "Dashboard")


@st.cache_data(show_spinner=False)
def benchmark_checks() -> pd.DataFrame:
    """Run every engine on the standard benchmark and compare to the reference values."""
    b = dict(spot=100, strike=100, maturity=1.0, rate=0.05, volatility=0.20, dividend_yield=0.0)
    rows = []

    def add(name, ref, fn, tol):
        t = time.perf_counter()
        val = fn()
        ms = 1000 * (time.perf_counter() - t)
        rows.append({"Check": name, "Reference": ref, "DerivaQuant": val, "Abs. error": abs(val - ref),
                     "Tolerance": tol, "Status": "PASS" if abs(val - ref) <= tol else "FAIL", "Time (ms)": ms})

    add("BSM call", 10.4506, lambda: bs_price(**b, option_type="call"), 1e-4)
    add("BSM put", 5.5735, lambda: bs_price(**b, option_type="put"), 1e-4)
    add("CRR binomial call, 2,000 steps", 10.4506, lambda: binomial_price(**b, n_steps=2000), 2e-3)
    add("Monte Carlo call, 200k paths, antithetic + control variate", 10.4506,
        lambda: monte_carlo_price(**b, n_paths=200_000, antithetic=True, control_variate=True, seed=42).price, 3e-2)
    add("Crank-Nicolson PDE call, 400 x 400", 10.4506, lambda: crank_nicolson_price(**b), 2e-3)
    add("American put, CRR 4,000 steps", 6.0904,
        lambda: binomial_price(**b, option_type="put", n_steps=4000, exercise="american"), 2e-3)
    return pd.DataFrame(rows)


def snapshot():
    p = params()
    rep = bsm_report(**p)
    gc = bs_greeks(**p, option_type="call")
    gp = bs_greeks(**p, option_type="put")
    kpi_row([
        ("Call (BSM)", fmt(rep.call_price), f"Δ {gc.delta:+.4f}   Γ {gc.gamma:.4f}"),
        ("Put (BSM)", fmt(rep.put_price), f"Δ {gp.delta:+.4f}   Γ {gp.gamma:.4f}", "cyan"),
        ("Forward", fmt(rep.forward), "S·e^{(r−q)T}", "violet"),
        ("Vega / 1 vol pt", fmt(gc.vega), "same for call and put", "green"),
        ("Parity gap", f"{rep.parity_gap:.1e}", "C − P − (Se^{−qT} − Ke^{−rT})", "green"),
    ])
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        spots = np.linspace(0.5 * p["spot"], 1.5 * p["spot"], 161)
        pp = {k: v for k, v in p.items() if k != "spot"}
        fig = go.Figure()
        fig.add_scatter(x=spots, y=bs_price(spots, **pp, option_type="call"), name="Call value", line=dict(color=AMBER, width=2.5))
        fig.add_scatter(x=spots, y=bs_price(spots, **pp, option_type="put"), name="Put value", line=dict(color=CYAN, width=2.5))
        fig.add_scatter(x=spots, y=np.maximum(spots - p["strike"], 0), name="Call payoff", line=dict(color=AMBER, dash="dot", width=1))
        fig.add_scatter(x=spots, y=np.maximum(p["strike"] - spots, 0), name="Put payoff", line=dict(color=CYAN, dash="dot", width=1))
        fig.add_vline(x=p["spot"], line=dict(color=GREY, dash="dash"), annotation_text="spot")
        fig.update_layout(title="Option value against spot (current sidebar inputs)", xaxis_title="Spot", yaxis_title="Value")
        show_chart(fig, 390)
    with right:
        st.markdown("##### Current inputs")
        st.dataframe(pd.DataFrame({
            "Input": ["Spot S", "Strike K", "Maturity T", "Rate r", "Dividend q", "Volatility σ", "d1", "d2"],
            "Value": [fmt(p["spot"], 2), fmt(p["strike"], 2), f"{p['maturity']:.4f} y", f"{100*p['rate']:.2f}%",
                      f"{100*p['dividend_yield']:.2f}%", f"{100*p['volatility']:.2f}%", fmt(rep.d1), fmt(rep.d2)],
        }), hide_index=True, width="stretch", height=318)


guard(snapshot)

st.markdown("#### Live validation against the benchmark")
st.caption("Recomputed when the app starts: S=100, K=100, r=5%, q=0, σ=20%, T=1. Reference values are from the "
           "project brief (European) and the standard American-put value 6.0904.")
with st.spinner("Running benchmark checks..."):
    checks = benchmark_checks()
st.dataframe(checks.style.format({"Reference": "{:.4f}", "DerivaQuant": "{:.6f}", "Abs. error": "{:.2e}",
                                  "Tolerance": "{:.0e}", "Time (ms)": "{:.1f}"})
             .map(lambda v: f"color: {'#5BD68A' if v == 'PASS' else '#FF6B6B'}; font-weight:600", subset=["Status"]),
             hide_index=True, width="stretch")
n_pass = int((checks["Status"] == "PASS").sum())
banner(f"{n_pass} of {len(checks)} benchmark checks pass. The full automated suite lives in <code>tests/</code> "
       "(run <code>pytest</code>).", "live" if n_pass == len(checks) else "synth")

st.markdown("#### Modules")
cards = [
    ("views/options_pricer.py", "Options Pricing", "Black-Scholes-Merton with dividends, parity, bounds, payoff and sensitivity charts."),
    ("views/model_comparison.py", "Model Comparison", "BSM vs binomial vs Monte Carlo vs Crank-Nicolson: price, speed and convergence."),
    ("views/monte_carlo_lab.py", "Monte Carlo Lab", "GBM paths, confidence intervals, antithetic and control variates, MC Greeks."),
    ("views/greeks_analysis.py", "Greeks Analysis", "Analytical vs finite-difference Greeks and their profiles; American Greeks."),
    ("views/implied_volatility.py", "Implied Volatility", "Brent's-method solver, smile, skew and surface (live or Heston-synthetic)."),
    ("views/risk_analytics.py", "Portfolio Risk", "Book Greeks, scenario grid, stress tests, historical / parametric / MC VaR and ES."),
    ("views/delta_hedging.py", "Delta Hedging", "Real-world paths, discrete rebalancing, costs, financing and P&L attribution."),
    ("views/market_data.py", "Market Data", "yfinance download, CSV upload or labelled synthetic data; historical volatility."),
]
for row in range(0, len(cards), 4):
    cols = st.columns(4)
    for col, (path, title, text) in zip(cols, cards[row:row + 4]):
        with col:
            st.markdown(f'<div class="dq-card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)
            st.page_link(path, label=f"Open {title}", icon=":material/arrow_forward:")
