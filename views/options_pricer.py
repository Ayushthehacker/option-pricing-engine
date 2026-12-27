"""Black-Scholes-Merton pricer with payoff and sensitivity charts."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pricing.binomial import binomial_price
from src.pricing.black_scholes import bs_price, bsm_report
from src.utils.ui import AMBER, CYAN, GREEN, GREY, RED, download_csv, fmt, guard, kpi_row, page_header, params, show_chart

page_header("Options Pricing", "Black-Scholes-Merton for European calls and puts", "BSM")
st.caption("Edit the market inputs in the sidebar. Every number and chart on this page updates immediately.")


def render():
    p = params()
    rep = bsm_report(**p)
    kpi_row([
        ("Call price", fmt(rep.call_price), f"intrinsic {fmt(rep.call_intrinsic)} · time {fmt(rep.call_time_value)}"),
        ("Put price", fmt(rep.put_price), f"intrinsic {fmt(rep.put_intrinsic)} · time {fmt(rep.put_time_value)}", "cyan"),
        ("d1", fmt(rep.d1), "undefined if σ√T = 0" if rep.d1 is None else "", "violet"),
        ("d2", fmt(rep.d2), "N(d2) = risk-neutral P(S_T > K)" if rep.d2 is not None else "", "violet"),
        ("Put-call parity gap", f"{rep.parity_gap:.2e}", "should be ~0", "green"),
    ])
    if rep.put_time_value < -1e-9 or rep.call_time_value < -1e-9:
        st.info("Negative time value: a European option deep in the money can be worth less than immediate exercise, "
                "because early exercise is not allowed (here the strike is received only at expiry).")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("##### No-arbitrage bounds")
        st.dataframe(pd.DataFrame({
            "Option": ["Call", "Put"],
            "Lower bound": [rep.call_lower_bound, rep.put_lower_bound],
            "Model price": [rep.call_price, rep.put_price],
            "Upper bound": [rep.call_upper_bound, rep.put_upper_bound],
            "Within bounds": [rep.call_lower_bound - 1e-9 <= rep.call_price <= rep.call_upper_bound + 1e-9,
                              rep.put_lower_bound - 1e-9 <= rep.put_price <= rep.put_upper_bound + 1e-9],
        }).style.format(precision=4), hide_index=True, width="stretch")
        st.caption("Call: max(Se^{−qT} − Ke^{−rT}, 0) ≤ C ≤ Se^{−qT}.  Put: max(Ke^{−rT} − Se^{−qT}, 0) ≤ P ≤ Ke^{−rT}.")
    with c2:
        st.markdown("##### American comparison (CRR, 1,000 steps)")
        if p["maturity"] > 0 and p["volatility"] > 0:
            am = {k: binomial_price(**p, option_type=k, n_steps=1000, exercise="american") for k in ("call", "put")}
            eu = {k: binomial_price(**p, option_type=k, n_steps=1000, exercise="european") for k in ("call", "put")}
            st.dataframe(pd.DataFrame({"Option": ["Call", "Put"], "European (BSM)": [rep.call_price, rep.put_price],
                                       "European (CRR)": [eu["call"], eu["put"]], "American (CRR)": [am["call"], am["put"]],
                                       "Early-exercise premium": [am["call"] - eu["call"], am["put"] - eu["put"]]})
                         .style.format(precision=4), hide_index=True, width="stretch")
            st.caption("Premium = American − European on the same tree, so discretisation error cancels. With no "
                       "dividends an American call is never exercised early: its premium is exactly zero.")
        else:
            st.caption("Needs T > 0 and σ > 0.")

    st.markdown("##### Charts")
    side = st.radio("Payoff diagram position", ["Long", "Short"], horizontal=True,
                    help="Long = you bought the option and paid the premium; short = you sold it.")
    sgn = 1 if side == "Long" else -1
    tabs = st.tabs(["Payoff & P&L at expiry", "Value vs spot", "Value vs volatility", "Value vs time to maturity"])
    k, s0 = p["strike"], p["spot"]
    spots = np.linspace(max(0.01, 0.4 * min(s0, k)), 1.6 * max(s0, k), 241)
    no_s = {kk: v for kk, v in p.items() if kk != "spot"}
    grids = {}
    with tabs[0]:
        call_pnl = sgn * (np.maximum(spots - k, 0) - rep.call_price * np.exp(p["rate"] * p["maturity"]))
        put_pnl = sgn * (np.maximum(k - spots, 0) - rep.put_price * np.exp(p["rate"] * p["maturity"]))
        fig = go.Figure()
        fig.add_scatter(x=spots, y=sgn * np.maximum(spots - k, 0), name="Call payoff", line=dict(color=AMBER, dash="dot"))
        fig.add_scatter(x=spots, y=call_pnl, name="Call P&L (premium carried at r)", line=dict(color=AMBER, width=2.5))
        fig.add_scatter(x=spots, y=sgn * np.maximum(k - spots, 0), name="Put payoff", line=dict(color=CYAN, dash="dot"))
        fig.add_scatter(x=spots, y=put_pnl, name="Put P&L", line=dict(color=CYAN, width=2.5))
        fig.add_hline(y=0, line=dict(color=GREY))
        fig.add_vline(x=k, line=dict(color=GREY, dash="dash"), annotation_text="K")
        be_c, be_p = k + rep.call_price * np.exp(p["rate"] * p["maturity"]), k - rep.put_price * np.exp(p["rate"] * p["maturity"])
        fig.update_layout(title=f"{side} option at expiry · breakevens: call {be_c:.2f}, put {be_p:.2f}",
                          xaxis_title="Spot at expiry S_T", yaxis_title="Value / P&L")
        show_chart(fig, 420, "payoff")
        grids["payoff"] = pd.DataFrame({"S_T": spots, "call_payoff": sgn * np.maximum(spots - k, 0), "call_pnl": call_pnl,
                                        "put_payoff": sgn * np.maximum(k - spots, 0), "put_pnl": put_pnl})
    with tabs[1]:
        fig = go.Figure()
        call_v, put_v = bs_price(spots, **no_s, option_type="call"), bs_price(spots, **no_s, option_type="put")
        fig.add_scatter(x=spots, y=call_v, name="Call value today", line=dict(color=AMBER, width=2.5))
        fig.add_scatter(x=spots, y=put_v, name="Put value today", line=dict(color=CYAN, width=2.5))
        fig.add_scatter(x=spots, y=np.maximum(spots - k, 0), name="Call intrinsic", line=dict(color=AMBER, dash="dot", width=1))
        fig.add_scatter(x=spots, y=np.maximum(k - spots, 0), name="Put intrinsic", line=dict(color=CYAN, dash="dot", width=1))
        fig.add_vline(x=s0, line=dict(color=GREY, dash="dash"), annotation_text="spot")
        fig.update_layout(title="Value against spot: the gap above intrinsic is time value", xaxis_title="Spot", yaxis_title="Value")
        show_chart(fig, 420, "vs_spot")
        grids["vs_spot"] = pd.DataFrame({"spot": spots, "call": call_v, "put": put_v})
    with tabs[2]:
        vols = np.linspace(0.01, max(1.0, 2 * p["volatility"]), 200)
        no_v = {kk: v for kk, v in p.items() if kk != "volatility"}
        call_v, put_v = bs_price(**no_v, volatility=vols, option_type="call"), bs_price(**no_v, volatility=vols, option_type="put")
        fig = go.Figure()
        fig.add_scatter(x=100 * vols, y=call_v, name="Call", line=dict(color=AMBER, width=2.5))
        fig.add_scatter(x=100 * vols, y=put_v, name="Put", line=dict(color=CYAN, width=2.5))
        fig.add_vline(x=100 * p["volatility"], line=dict(color=GREY, dash="dash"), annotation_text="σ")
        fig.update_layout(title="Value against volatility (slope = vega, always ≥ 0)", xaxis_title="Volatility (%)", yaxis_title="Value")
        show_chart(fig, 420, "vs_vol")
        grids["vs_vol"] = pd.DataFrame({"vol": vols, "call": call_v, "put": put_v})
    with tabs[3]:
        ts = np.linspace(0, max(2.0, 2 * p["maturity"]), 200)
        no_t = {kk: v for kk, v in p.items() if kk != "maturity"}
        call_v, put_v = bs_price(**no_t, maturity=ts, option_type="call"), bs_price(**no_t, maturity=ts, option_type="put")
        fig = go.Figure()
        fig.add_scatter(x=ts, y=call_v, name="Call", line=dict(color=AMBER, width=2.5))
        fig.add_scatter(x=ts, y=put_v, name="Put", line=dict(color=CYAN, width=2.5))
        fig.add_vline(x=p["maturity"], line=dict(color=GREY, dash="dash"), annotation_text="T")
        fig.update_layout(title="Value against time to maturity (T = 0 is intrinsic value)", xaxis_title="Years to expiry", yaxis_title="Value")
        show_chart(fig, 420, "vs_t")
        grids["vs_time"] = pd.DataFrame({"T": ts, "call": call_v, "put": put_v})
    pick = st.selectbox("Choose a chart's data to download", list(grids), format_func=lambda x: x.replace("_", " "))
    download_csv(grids[pick], f"derivaquant_{pick}.csv")


guard(render)
