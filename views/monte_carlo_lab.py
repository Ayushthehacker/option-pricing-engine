"""Monte Carlo simulation lab."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import lognorm, norm

from config.settings import SETTINGS
from src.greeks.analytical import bs_greeks
from src.pricing.black_scholes import bs_price
from src.simulation.gbm import simulate_gbm_paths
from src.simulation.monte_carlo import geometric_asian_price, monte_carlo_greeks, monte_carlo_price
from src.utils.ui import (AMBER, CYAN, GREEN, GREY, RED, banner, download_csv, fmt, guard, kpi_row, page_header,
                          params, option_type, show_chart)

page_header("Monte Carlo Lab", "Risk-neutral GBM simulation with variance reduction", "Simulation")


@st.cache_data(show_spinner=False, max_entries=20)
def run_mc(p, kind, n, steps, seed, anti, cv, style, conf):
    return monte_carlo_price(**p, option_type=kind, n_paths=n, n_steps=steps, seed=seed, antithetic=anti,
                             control_variate=cv, payoff_style=style, confidence=conf)


@st.cache_data(show_spinner=False, max_entries=10)
def method_table(p, kind, n, steps, seed, style, ref):
    rows = []
    for anti, cv in ((False, False), (True, False), (False, True), (True, True)):
        r = monte_carlo_price(**p, option_type=kind, n_paths=n, n_steps=steps, seed=seed, antithetic=anti,
                              control_variate=cv, payoff_style=style)
        rows.append({"Method": r.method, "Price": r.price, "Std. error": r.std_error, "95% CI low": r.ci_low,
                     "95% CI high": r.ci_high, "Error vs reference": r.price - ref, "Time (ms)": 1000 * r.elapsed_seconds})
    df = pd.DataFrame(rows)
    df["Variance reduction factor"] = (df["Std. error"].iloc[0] / df["Std. error"]) ** 2
    return df


def render():
    p = params()
    if p["maturity"] <= 0 or p["volatility"] <= 0:
        st.warning("Monte Carlo needs maturity > 0 and volatility > 0 (set them in the sidebar).")
        return
    with st.container(border=True):
        c = st.columns(6)
        n = c[0].select_slider("Paths", [1_000, 5_000, 10_000, 50_000, 100_000, 200_000, 500_000], value=50_000,
                               help=f"Number of simulated paths (server cap {SETTINGS.max_mc_paths:,}).")
        n = min(n, SETTINGS.max_mc_paths)
        steps = c[1].select_slider("Time steps", [1, 12, 52, 126, 252], value=52,
                                   help="Steps per path. Exact GBM: European prices do not depend on it; Asian averaging dates do.")
        seed = int(c[2].number_input("Seed", 0, 10_000_000, SETTINGS.default_seed, help="Same seed = same numbers."))
        style = c[3].selectbox("Payoff", ["european", "asian"], format_func=lambda s: {"european": "European", "asian": "Asian (arithmetic avg) – experimental"}[s])
        conf = c[4].selectbox("Confidence", [0.90, 0.95, 0.99], index=1, format_func=lambda x: f"{x:.0%}")
        kind = c[5].selectbox("Option", ["call", "put"], index=0 if option_type() == "call" else 1)
        d1, d2, _ = st.columns([1, 1, 4])
        anti = d1.toggle("Antithetic variates", value=True, help="Pair each draw Z with −Z.")
        cv = d2.toggle("Control variate", value=True,
                       help="European: discounted S_T (known mean S·e^{−qT}). Asian: geometric-average Asian (closed form).")

    with st.spinner(f"Simulating {n:,} paths x {steps} steps..."):
        res = run_mc(p, kind, n, steps, seed, anti, cv, style, conf)
    if style == "european":
        ref, ref_name = bs_price(**p, option_type=kind), "BSM"
    else:
        ref, ref_name = geometric_asian_price(**p, n_steps=steps, option_type=kind), "Geometric Asian (closed form, lower bound for call)"
    z = (res.price - ref) / res.std_error if res.std_error > 0 else float("nan")
    kpi_row([
        ("MC price", fmt(res.price), res.method.replace("Plain MC+", "").replace("Antithetic", "AV").replace("Control variate", "CV").replace("+", " + ")),
        ("Standard error", fmt(res.std_error, 5), f"{res.n_paths:,} paths · {res.n_steps} steps", "cyan"),
        (f"{conf:.0%} CI half-width", f"±{(res.ci_high - res.ci_low) / 2:.4f}", f"[{res.ci_low:.3f}, {res.ci_high:.3f}]", "violet"),
        (ref_name.split(" (")[0], fmt(ref), "reference" if style == "european" else "arithmetic ≥ geometric", "green"),
        ("Error / SE" if style == "european" else "MC − geometric", f"{z:+.2f}" if style == "european" else fmt(res.price - ref),
         "|z| < 2 expected ~95% of seeds" if style == "european" else "averaging premium", "green" if abs(z) < 3 or style != "european" else "red"),
        ("Run time", f"{1000 * res.elapsed_seconds:,.0f} ms", "this server", "violet"),
    ])

    t1, t2, t3, t4, t5 = st.tabs(["Sample paths", "Terminal distribution", "Convergence", "Variance reduction", "Monte Carlo Greeks"])
    with t1:
        n_show = st.slider("Paths to draw", 10, 200, 60, 10)
        paths = simulate_gbm_paths(p["spot"], p["rate"], p["volatility"], p["maturity"], n_show, max(steps, 12), seed,
                                   dividend_yield=p["dividend_yield"])
        tgrid = np.linspace(0, p["maturity"], paths.shape[1])
        fig = go.Figure()
        for i in range(n_show):
            fig.add_scatter(x=tgrid, y=paths[i], mode="lines", line=dict(width=0.8, color=CYAN), opacity=0.35, showlegend=False,
                            hoverinfo="skip")
        mean_line = p["spot"] * np.exp((p["rate"] - p["dividend_yield"]) * tgrid)
        fig.add_scatter(x=tgrid, y=mean_line, name="Risk-neutral mean S·e^{(r−q)t}", line=dict(color=AMBER, width=2.5))
        fig.add_hline(y=p["strike"], line=dict(color=RED, dash="dash"), annotation_text="K")
        fig.update_layout(title=f"{n_show} simulated risk-neutral GBM paths", xaxis_title="Years", yaxis_title="Price")
        show_chart(fig, 430, "paths")
        download_csv(pd.DataFrame(paths.T, index=pd.Index(tgrid, name="t"), columns=[f"path_{i}" for i in range(n_show)]),
                     "derivaquant_mc_paths.csv", "Download these paths")
    with t2:
        st_ = res.terminal_sample
        sigma_t = p["volatility"] * np.sqrt(p["maturity"])
        mu_t = np.log(p["spot"]) + (p["rate"] - p["dividend_yield"] - 0.5 * p["volatility"] ** 2) * p["maturity"]
        x = np.linspace(st_.min(), st_.max(), 300)
        fig = go.Figure()
        fig.add_histogram(x=st_, histnorm="probability density", nbinsx=90, name="Simulated S_T", marker_color=CYAN, opacity=0.65)
        fig.add_scatter(x=x, y=lognorm.pdf(x, s=sigma_t, scale=np.exp(mu_t)), name="Theoretical lognormal density", line=dict(color=AMBER, width=2.5))
        fig.add_vline(x=p["strike"], line=dict(color=RED, dash="dash"), annotation_text="K")
        fig.update_layout(title=f"Terminal price distribution (first {len(st_):,} paths)", xaxis_title="S_T", yaxis_title="Density")
        show_chart(fig, 400, "term")
        itm = np.mean(st_ > p["strike"]) if kind == "call" else np.mean(st_ < p["strike"])
        d2 = (mu_t - np.log(p["strike"])) / sigma_t
        theory = norm.cdf(d2) if kind == "call" else norm.cdf(-d2)
        st.caption(f"Share of simulated paths finishing in the money: {itm:.2%}. Theoretical risk-neutral probability "
                   f"N({'' if kind == 'call' else '−'}d2) = {theory:.2%}. The payoff is zero on every other path.")
    with t3:
        sample = res.payoff_sample
        cum = np.cumsum(sample) / np.arange(1, len(sample) + 1)
        sd = pd.Series(sample).expanding().std().to_numpy()
        idx = np.arange(1, len(sample) + 1)
        half = 1.96 * sd / np.sqrt(idx)
        keep = np.unique(np.geomspace(10, len(sample), 300).astype(int)) - 1
        fig = go.Figure()
        fig.add_scatter(x=idx[keep], y=(cum + half)[keep], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=idx[keep], y=(cum - half)[keep], fill="tonexty", fillcolor="rgba(63,182,255,0.15)", line=dict(width=0),
                        name="95% band")
        fig.add_scatter(x=idx[keep], y=cum[keep], name="Running estimate (plain MC)", line=dict(color=CYAN))
        euro_ref = bs_price(**p, option_type=kind)
        fig.add_hline(y=euro_ref, line=dict(color=AMBER, dash="dash"), annotation_text="BSM")
        fig.update_layout(title="Running mean of discounted European payoffs", xaxis_type="log", xaxis_title="Paths used",
                          yaxis_title="Estimate")
        show_chart(fig, 400, "conv")
        st.caption("Plain European estimator on the stored terminal sample (no variance reduction), to show raw "
                   "convergence towards the BSM price. The band narrows as 1/√N."
                   + (" This tab always uses the European payoff, even when Asian is selected above." if style == "asian" else ""))
        download_csv(pd.DataFrame({"paths": idx[keep], "estimate": cum[keep], "ci_half_width": half[keep]}),
                     "derivaquant_mc_convergence.csv", "Download convergence data")
    with t4:
        with st.spinner("Re-running with each method on the same seed..."):
            mt = method_table(p, kind, n, steps, seed, style, ref)
        st.dataframe(mt.style.format({"Price": "{:.5f}", "Std. error": "{:.5f}", "95% CI low": "{:.4f}", "95% CI high": "{:.4f}",
                                      "Error vs reference": "{:+.5f}", "Time (ms)": "{:.0f}", "Variance reduction factor": "{:.1f}x"}),
                     hide_index=True, width="stretch")
        st.caption("Variance reduction factor = (plain SE / method SE)²: how many times more plain paths you would need "
                   "for the same precision. Same seed for every row." + (" For Asian payoffs the reference is the geometric "
                   "Asian price, so the error column is the averaging premium, not a pricing error." if style == "asian" else ""))
        download_csv(mt, "derivaquant_mc_methods.csv", key="dl_mt")
    with t5:
        if style != "european":
            st.info("Monte Carlo Greeks are shown for European payoffs.")
        else:
            g = monte_carlo_greeks(**p, option_type=kind, n_paths=min(n, 200_000), seed=seed)
            a = bs_greeks(**p, option_type=kind, per_unit=True)
            st.dataframe(pd.DataFrame([
                ["Delta", "Pathwise (IPA)", g.pathwise_delta, g.pathwise_delta_se, a.delta],
                ["Delta", "Bump & reprice, common random numbers", g.crn_delta, g.crn_delta_se, a.delta],
                ["Delta", "Bump & reprice, independent draws", g.independent_delta, g.independent_delta_se, a.delta],
                ["Gamma", "Bump & reprice, common random numbers", g.crn_gamma, g.crn_gamma_se, a.gamma],
                ["Vega (per 1.00 σ)", "Pathwise (IPA)", g.pathwise_vega, g.pathwise_vega_se, a.vega],
            ], columns=["Greek", "Estimator", "MC estimate", "Std. error", "Analytical"])
                .style.format(precision=5), hide_index=True, width="stretch")
            banner(f"Common random numbers cut the delta standard error by a factor of "
                   f"{g.independent_delta_se / g.crn_delta_se:,.0f} compared with independent draws: the noise in the up "
                   "and down revaluations cancels when they share the same random numbers.", "info")

    with st.expander("Financial intuition: why simulation prices an option"):
        st.markdown(r"""
Under the risk-neutral measure every asset grows on average at the risk-free rate, so the option price is the
**discounted expected payoff**: $V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[\text{payoff}(S_T)]$.
Monte Carlo replaces the expectation with an average over simulated paths,
$S_{t+\Delta t} = S_t \exp\!\big((r-q-\tfrac12\sigma^2)\Delta t + \sigma\sqrt{\Delta t}\,Z\big)$.
By the law of large numbers the average converges to the price; by the central limit theorem its error is
roughly normal with standard deviation $s/\sqrt{N}$, which gives the confidence interval.

The drift is $r-q$, **not** the stock's expected return: this is a pricing simulation, not a forecast.
**Antithetic variates** pair $Z$ with $-Z$, so up and down shocks offset. A **control variate** subtracts a
correlated quantity whose mean is known exactly (here the discounted terminal price) to remove most of the noise.
""")


guard(render)
