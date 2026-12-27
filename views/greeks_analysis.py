"""Greeks: analytical values, finite-difference validation and sensitivity profiles."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.greeks.analytical import bs_greeks
from src.greeks.numerical import finite_difference_greeks
from src.pricing.binomial import binomial_price
from src.pricing.black_scholes import bs_price
from src.utils.ui import (AMBER, CYAN, GREEN, GREY, RED, VIOLET, download_csv, guard, kpi_row, page_header, params,
                          option_type, show_chart)

page_header("Greeks Analysis", "Sensitivities of option value to each input", "Greeks")
st.caption("Units: Delta per 1.00 move in spot · Gamma per 1.00 move in spot · Vega per 1 volatility point "
           "(20% → 21%) · Theta per calendar day · Rho per 1 rate point (5% → 6%).")

UNITS = {"Delta": "per 1.00 spot", "Gamma": "per 1.00 spot", "Vega": "per 1 vol pt", "Theta": "per day", "Rho": "per 1 rate pt"}


def render():
    p = params()
    kind = st.radio("Option", ["call", "put"], horizontal=True, index=0 if option_type() == "call" else 1, key="gk_kind")
    g = bs_greeks(**p, option_type=kind)
    kpi_row([("Delta", f"{g.delta:+.5f}", UNITS["Delta"]), ("Gamma", f"{g.gamma:.5f}", UNITS["Gamma"], "cyan"),
             ("Vega", f"{g.vega:.5f}", UNITS["Vega"], "green"), ("Theta", f"{g.theta:+.5f}", UNITS["Theta"], "red"),
             ("Rho", f"{g.rho:+.5f}", UNITS["Rho"], "violet")])

    st.markdown("##### Analytical vs finite-difference validation")
    num = finite_difference_greeks(bs_price, **p, option_type=kind)
    rows = []
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        a, n = getattr(g, name), getattr(num, name)
        rows.append({"Greek": name.capitalize(), "Units": UNITS[name.capitalize()], "Analytical": a, "Finite difference": n,
                     "Abs. difference": abs(a - n), "Relative difference": abs(a - n) / abs(a) if abs(a) > 1e-12 else np.nan})
    val = pd.DataFrame(rows)
    st.dataframe(val.style.format({"Analytical": "{:+.8f}", "Finite difference": "{:+.8f}", "Abs. difference": "{:.2e}",
                                   "Relative difference": "{:.2e}"}, na_rep="–"), hide_index=True, width="stretch")
    st.caption("Central differences: spot bump 0.1% of S, vol and rate bumps 0.0001, time bump one day. "
               "Agreement to many decimals confirms the closed forms are implemented correctly.")

    with st.expander("American option Greeks (binomial tree + finite differences)"):
        if p["maturity"] > 0 and p["volatility"] > 0:
            steps = st.select_slider("Tree steps", [200, 500, 1000, 2000], value=500, key="gk_steps")
            am = finite_difference_greeks(binomial_price, **p, option_type=kind, n_steps=steps, exercise="american")
            eu = finite_difference_greeks(binomial_price, **p, option_type=kind, n_steps=steps, exercise="european")
            st.dataframe(pd.DataFrame({"Greek": list(UNITS), "European (tree)": [getattr(eu, k.lower()) for k in UNITS],
                                       "American (tree)": [getattr(am, k.lower()) for k in UNITS]})
                         .style.format(precision=5), hide_index=True, width="stretch")
            st.caption("No closed form exists for American Greeks, so they come from bumping the tree. Tree Greeks "
                       "are noisier than analytical ones (gamma especially).")
        else:
            st.caption("Needs T > 0 and σ > 0.")

    st.markdown("##### Sensitivity profiles")
    no = lambda *keys: {k: v for k, v in p.items() if k not in keys}  # noqa: E731
    mats = sorted({max(p["maturity"], 0.02), 0.1, 0.5, 1.0})
    colors = [AMBER, CYAN, GREEN, VIOLET, RED]
    tabs = st.tabs(["Delta vs spot", "Gamma vs spot", "Vega vs volatility", "Theta vs time", "Rho vs rate"])
    spots = np.linspace(0.5 * p["strike"], 1.5 * p["strike"], 201)
    out = {}

    def multi(tab, x, xlabel, attr, title, key, mk):
        with tab:
            fig = go.Figure()
            data = {xlabel: x}
            for t, c in zip(mats, colors):
                y = getattr(mk(t), attr)
                fig.add_scatter(x=x if "vol" not in xlabel and "rate" not in xlabel else 100 * x, y=y, name=f"T = {t:g}y",
                                line=dict(color=c, width=2.2))
                data[f"T={t:g}"] = y
            fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title=f"{attr.capitalize()} ({UNITS[attr.capitalize()]})")
            show_chart(fig, 400, key)
            out[attr] = pd.DataFrame(data)

    multi(tabs[0], spots, "Spot", "delta", "Delta against spot: steepens as expiry nears", "d",
          lambda t: bs_greeks(spots, **no("spot", "maturity"), maturity=t, option_type=kind))
    multi(tabs[1], spots, "Spot", "gamma", "Gamma against spot: peaks at the money, spikes near expiry", "g",
          lambda t: bs_greeks(spots, **no("spot", "maturity"), maturity=t, option_type=kind))
    vols = np.linspace(0.02, 1.0, 200)
    multi(tabs[2], vols, "Volatility (%)", "vega", "Vega against volatility", "v",
          lambda t: bs_greeks(**no("volatility", "maturity"), volatility=vols, maturity=t, option_type=kind))
    with tabs[3]:
        ts = np.linspace(1 / 365, 2.0, 300)
        fig = go.Figure()
        data = {"T": ts}
        for m, c in zip((0.9, 1.0, 1.1), (CYAN, AMBER, GREEN)):
            y = bs_greeks(m * p["strike"], **no("spot", "maturity"), maturity=ts, option_type=kind).theta
            fig.add_scatter(x=ts, y=y, name=f"S/K = {m:.1f}", line=dict(color=c, width=2.2))
            data[f"S/K={m}"] = y
        fig.update_layout(title="Theta against time to expiry: at-the-money decay accelerates near expiry",
                          xaxis_title="Years to expiry", yaxis_title="Theta (per day)")
        show_chart(fig, 400, "t")
        out["theta"] = pd.DataFrame(data)
    rates = np.linspace(-0.02, 0.15, 200)
    multi(tabs[4], rates, "Rate (%)", "rho", "Rho against interest rate", "r",
          lambda t: bs_greeks(**no("rate", "maturity"), rate=rates, maturity=t, option_type=kind))
    pick = st.selectbox("Download a profile", list(out), format_func=str.capitalize)
    download_csv(out[pick], f"derivaquant_{pick}_profile.csv")
    download_csv(val, "derivaquant_greeks_validation.csv", "Download validation table", key="dl_val")


guard(render)
