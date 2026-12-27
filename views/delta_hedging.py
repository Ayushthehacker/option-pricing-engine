"""Delta-hedging simulator."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.hedging.delta_hedge import HedgeConfig, rebalancing_study, simulate_delta_hedge
from src.utils.ui import (AMBER, CYAN, GREEN, GREY, RED, VIOLET, MONO, banner, download_csv, fmt, guard, kpi_row, page_header,
                          params, option_type, show_chart)

page_header("Delta Hedging", "Discrete rebalancing on real-world paths", "Hedging")
banner("<b>Two measures.</b> The option is priced and its delta computed with Black-Scholes at the <i>implied</i> vol "
       "and the risk-free rate (risk-neutral). The stock path is simulated in the <i>real world</i>: GBM with drift μ "
       "and a <i>realised</i> vol you choose. A perfect continuous hedge earns the risk-free rate whatever μ is; what "
       "remains comes from discrete rebalancing, costs, and realised ≠ implied vol.", "info")


@st.cache_data(show_spinner=False, max_entries=20)
def run(cfg_dict, n_paths, seed):
    return simulate_delta_hedge(HedgeConfig(**cfg_dict), n_paths, seed)


@st.cache_data(show_spinner=False, max_entries=10)
def study(cfg_dict, freqs):
    return rebalancing_study(HedgeConfig(**cfg_dict), freqs, n_paths=2000)


def render():
    p = params()
    with st.container(border=True):
        c = st.columns(6)
        kind = c[0].selectbox("Option", ["call", "put"], index=0 if option_type() == "call" else 1)
        pos = c[1].selectbox("Our position", ["short", "long"], help="Short = we sold the option (the usual dealer case).")
        maturity = c[2].number_input("Maturity (years)", 0.02, 5.0, 0.25, 0.01, help="Separate from the sidebar T so a typical 3-month hedge is the default.")
        iv = c[3].number_input("Implied vol %", 1.0, 200.0, float(round(100 * p["volatility"], 2)), help="Used for the premium and delta.") / 100
        rv = c[4].number_input("Realised vol %", 0.0, 200.0, float(round(100 * p["volatility"], 2)), help="Vol of the simulated stock.") / 100
        mu = c[5].number_input("Real-world drift μ %", -100.0, 100.0, 8.0, help="Expected stock return. Does not enter pricing.") / 100
        d = st.columns(6)
        steps_per_year = d[0].selectbox("Simulation steps / year", [252, 504, 1008], help="252 = daily.")
        freq_label = d[1].selectbox("Rebalance", ["Every step", "Daily", "Every 2 days", "Weekly", "Every 2 weeks", "Monthly", "Never (static)"], index=1)
        cost = d[2].number_input("Transaction cost (bps)", 0.0, 200.0, 0.0, 0.5, help="Charged on the notional of every share trade.")
        spread = d[3].number_input("Borrow spread (%)", 0.0, 20.0, 0.0, 0.25, help="Extra interest paid when the cash balance is negative.") / 100
        n_paths = d[4].select_slider("Paths for distribution", [200, 500, 1000, 2000, 5000], value=2000)
        seed = int(d[5].number_input("Seed", 0, 1_000_000, 1))
    n_steps = max(1, int(round(maturity * steps_per_year)))
    per_day = steps_per_year / 252
    freq_map = {"Every step": 1, "Daily": per_day, "Every 2 days": 2 * per_day, "Weekly": 5 * per_day,
                "Every 2 weeks": 10 * per_day, "Monthly": 21 * per_day, "Never (static)": n_steps}
    k = int(min(max(1, round(freq_map[freq_label])), n_steps))
    cfg = dict(spot=p["spot"], strike=p["strike"], maturity=maturity, rate=p["rate"], dividend_yield=p["dividend_yield"],
               implied_vol=iv, realised_vol=rv, real_world_drift=mu, option_type=kind, position=pos,
               n_steps=n_steps, rebalance_every=k, cost_bps=cost, borrow_spread=spread)
    with st.spinner("Simulating hedges..."):
        res = run(cfg, n_paths, seed)
    single = res.path_detail
    hstd, ustd = res.hedged_pnl.std(ddof=1), res.unhedged_pnl.std(ddof=1)
    kpi_row([("Premium (BSM @ implied)", fmt(res.premium), f"{pos} {kind}"),
             ("Mean hedged P&L", fmt(res.hedged_pnl.mean()), f"± {1.96 * hstd / np.sqrt(n_paths):.4f} (95%)", "green"),
             ("Std hedged P&L", fmt(hstd), f"unhedged std {fmt(ustd)}", "cyan"),
             ("Risk reduction", f"{(1 - hstd / ustd):.1%}" if ustd > 0 else "n/a", "1 − std ratio", "violet"),
             ("Rebalances", f"{res.n_rebalances}", f"every {k} step(s) · {n_steps} steps", "violet"),
             ("Mean costs", fmt(res.total_costs.mean()), f"{cost:g} bps per trade", "red")])

    t1, t2, t3 = st.tabs(["One path in detail", "P&L distribution", "Rebalancing frequency"])
    with t1:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            subplot_titles=("Stock price (real-world path 1)", "Option delta and hedge shares", "Cumulative P&L (mark-to-market)"))
        fig.add_scatter(x=single.time, y=single.spot, name="Spot", line=dict(color=CYAN), row=1, col=1)
        fig.add_hline(y=p["strike"], line=dict(color=RED, dash="dash"), row=1, col=1)
        fig.add_scatter(x=single.time, y=single.delta, name="Option delta", line=dict(color=AMBER), row=2, col=1)
        fig.add_scatter(x=single.time, y=single.shares, name="Shares held", line=dict(color=VIOLET, shape="hv"), row=2, col=1)
        fig.add_scatter(x=single.time, y=single.mtm_pnl, name="Hedged P&L", line=dict(color=GREEN, width=2.5), row=3, col=1)
        fig.add_scatter(x=single.time, y=single.unhedged_pnl, name="Unhedged P&L", line=dict(color=RED), row=3, col=1)
        fig.update_layout(height=720, xaxis3_title="Years")
        show_chart(fig, 720, "one")
        st.caption("Hedged P&L = cash account + shares × spot ± option value. Unhedged P&L = premium carried at r ± option value.")
        download_csv(single, "derivaquant_hedge_ledger.csv", "Download step-by-step ledger (path 1)")
    with t2:
        fig = go.Figure()
        fig.add_histogram(x=res.unhedged_pnl, nbinsx=80, name="Unhedged", marker_color=RED, opacity=0.5, histnorm="probability density")
        fig.add_histogram(x=res.hedged_pnl, nbinsx=80, name="Delta hedged", marker_color=GREEN, opacity=0.7, histnorm="probability density")
        fig.update_layout(barmode="overlay", title=f"Final P&L across {n_paths:,} paths", xaxis_title="P&L at expiry", yaxis_title="Density")
        show_chart(fig, 420, "dist")
        stats = pd.DataFrame({"Hedged": pd.Series(res.hedged_pnl).describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]),
                              "Unhedged": pd.Series(res.unhedged_pnl).describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99])})
        st.dataframe(stats.style.format("{:,.4f}"), width="stretch")
        if abs(rv - iv) > 1e-9:
            sign = "loses" if (pos == "short") == (rv > iv) else "gains"
            st.info(f"Realised vol ({rv:.0%}) differs from implied ({iv:.0%}). The {pos} option position {sign} on average: "
                    "the hedger is short (or long) gamma, and gamma P&L ≈ ½ Γ S² (σ_realised² − σ_implied²) dt.")
        download_csv(pd.DataFrame({"hedged_pnl": res.hedged_pnl, "unhedged_pnl": res.unhedged_pnl, "costs": res.total_costs}),
                     "derivaquant_hedge_distribution.csv", key="dl_dist")
    with t3:
        freqs = sorted({f for f in (1, 2, 4, 8, 16, 32, 64) if f <= n_steps})
        with st.spinner("Re-running for each rebalancing interval on the same paths..."):
            sd = study(cfg, tuple(freqs))
        x = sd["Rebalances"].clip(lower=1).to_numpy(float)
        fig = go.Figure()
        fig.add_scatter(x=x, y=sd["Std hedged P&L"], mode="lines+markers", name="Std of hedged P&L", line=dict(color=AMBER, width=2.5))
        fig.add_scatter(x=x, y=sd["Std hedged P&L"].iloc[0] * np.sqrt(x[0] / x), name="1/√N reference", line=dict(color=GREY, dash="dot"))
        fig.update_layout(title="Hedging error against number of rebalances (log-log)", xaxis_type="log", yaxis_type="log",
                          xaxis_title="Number of rebalances", yaxis_title="Std of final P&L")
        show_chart(fig, 400, "freq")
        st.dataframe(sd.style.format(precision=4), hide_index=True, width="stretch")
        st.caption("Hedging error shrinks roughly like 1/√N with more frequent rebalancing, but each rebalance pays costs, "
                   "so with transaction costs there is an optimal frequency rather than 'as often as possible'.")
        download_csv(sd, "derivaquant_rebalancing_study.csv", key="dl_study")

    with st.expander("The mathematics of delta hedging"):
        st.markdown(r"""
A portfolio short one option and long $\Delta = \partial V/\partial S$ shares has no first-order exposure to the
stock. Over a short interval its value changes by (Itô's lemma, Black-Scholes PDE)

$$ d\Pi \;\approx\; -\tfrac12\,\Gamma S^2\big(\sigma_{\text{realised}}^2-\sigma_{\text{implied}}^2\big)\,dt \;+\; r\,\Pi\,dt .$$

The drift $\mu$ cancels: the hedge removes the directional bet, which is why option prices do not depend on
expected returns. With continuous rebalancing and $\sigma_{\text{realised}}=\sigma_{\text{implied}}$ the hedge
replicates the option exactly. In practice:

* **Discrete rebalancing** leaves a random error with zero mean and standard deviation roughly proportional to $1/\sqrt{N}$.
* **Realised ≠ implied volatility** creates a systematic gamma P&L: a short-option hedger loses when the stock moves more than implied.
* **Transaction costs** reduce the mean P&L and grow with rebalancing frequency and gamma.
* **Financing:** the cash account earns $r$, or pays $r$ + spread when negative; shares receive the dividend yield.
""")


guard(render)
