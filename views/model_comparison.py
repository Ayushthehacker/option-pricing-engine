"""Compare BSM, CRR binomial, Monte Carlo and Crank-Nicolson."""

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pricing.binomial import binomial_price
from src.pricing.black_scholes import bs_price
from src.pricing.finite_difference import crank_nicolson_price
from src.simulation.monte_carlo import monte_carlo_price
from src.utils.ui import AMBER, CYAN, GREEN, GREY, VIOLET, download_csv, guard, page_header, params, option_type, show_chart

page_header("Model Comparison", "Same option, four numerical methods", "Numerics")


def timed(fn):
    t = time.perf_counter()
    v = fn()
    return v, 1000 * (time.perf_counter() - t)


@st.cache_data(show_spinner=False)
def compare(p: dict, kind: str, style: str, n_tree: int, n_mc: int, n_fd: int, seed: int):
    rows = []
    if style == "european":
        ref, ms = timed(lambda: bs_price(**p, option_type=kind))
        ref_name = "BSM closed form"
        rows.append(("Black-Scholes-Merton", ref, ms, 0.0, "Exact under GBM; European only"))
    else:
        ref = binomial_price(**p, option_type=kind, n_steps=8000, exercise="american")
        ref_name = "CRR 8,000 steps"
        euro, ms = timed(lambda: bs_price(**p, option_type=kind))
        rows.append(("Black-Scholes-Merton (European)", euro, ms, None, "Cannot value early exercise: shown as the European lower bound"))
    v, ms = timed(lambda: binomial_price(**p, option_type=kind, n_steps=n_tree, exercise=style))
    rows.append((f"CRR binomial ({n_tree} steps)", v, ms, None, "O(N²) work, error ~O(1/N), oscillates odd/even"))
    v, ms = timed(lambda: crank_nicolson_price(**p, option_type=kind, exercise=style, n_space=n_fd, n_time=n_fd))
    rows.append((f"Crank-Nicolson PDE ({n_fd}×{n_fd})", v, ms, None, "2nd order; American by projection"))
    if style == "european":
        r, ms = timed(lambda: monte_carlo_price(**p, option_type=kind, n_paths=n_mc, seed=seed, antithetic=True, control_variate=True))
        rows.append((f"Monte Carlo ({n_mc:,} paths, AV+CV)", r.price, ms, r.std_error, "Error ~O(1/√N); scales to many factors"))
    df = pd.DataFrame(rows, columns=["Model", "Price", "Time (ms)", "MC std. error", "Notes"])
    df["Abs. error vs reference"] = (df["Price"] - ref).abs()
    if style == "american":
        df.loc[0, "Abs. error vs reference"] = np.nan
    return df, ref, ref_name


@st.cache_data(show_spinner=False)
def binomial_curve(p: dict, kind: str, style: str, ref: float):
    ns = np.unique(np.round(np.geomspace(10, 2000, 40)).astype(int))
    vals = [binomial_price(**p, option_type=kind, n_steps=int(n), exercise=style) for n in ns]
    return pd.DataFrame({"steps": ns, "price": vals, "abs_error": np.abs(np.array(vals) - ref)})


@st.cache_data(show_spinner=False)
def fd_curve(p: dict, kind: str, style: str, ref: float):
    ns = [25, 50, 100, 200, 400, 800]
    vals = [crank_nicolson_price(**p, option_type=kind, exercise=style, n_space=n, n_time=n) for n in ns]
    return pd.DataFrame({"grid": ns, "price": vals, "abs_error": np.abs(np.array(vals) - ref)})


@st.cache_data(show_spinner=False)
def mc_curve(p: dict, kind: str, seed: int):
    ns = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000]
    plain = [monte_carlo_price(**p, option_type=kind, n_paths=n, seed=seed) for n in ns]
    cv = [monte_carlo_price(**p, option_type=kind, n_paths=n, seed=seed, antithetic=True, control_variate=True) for n in ns]
    return pd.DataFrame({"paths": ns, "plain": [r.price for r in plain], "plain_se": [r.std_error for r in plain],
                         "av_cv": [r.price for r in cv], "av_cv_se": [r.std_error for r in cv]})


def render():
    p = params()
    if p["maturity"] <= 0 or p["volatility"] <= 0:
        st.warning("Set maturity and volatility above zero in the sidebar to compare numerical methods.")
        return
    c = st.columns(5)
    style = c[0].selectbox("Exercise", ["european", "american"], help="American: BSM has no closed form; the reference becomes an 8,000-step tree.")
    kind = c[1].selectbox("Option", ["call", "put"], index=0 if option_type() == "call" else 1)
    n_tree = c[2].select_slider("Binomial steps", [50, 100, 200, 500, 1000, 2000, 5000], value=500)
    n_mc = c[3].select_slider("MC paths", [10_000, 50_000, 100_000, 200_000, 500_000], value=100_000,
                              help="Monte Carlo is shown for European exercise only (American needs Longstaff-Schwartz).")
    n_fd = c[4].select_slider("PDE grid (space = time)", [50, 100, 200, 400, 800], value=400)
    with st.spinner("Pricing with every model..."):
        df, ref, ref_name = compare(p, kind, style, n_tree, n_mc, n_fd, 42)
    st.caption(f"Reference value: **{ref:.6f}** ({ref_name}). Times are measured on this server for this run.")
    st.dataframe(df.style.format({"Price": "{:.6f}", "Time (ms)": "{:.2f}", "MC std. error": "{:.5f}",
                                  "Abs. error vs reference": "{:.2e}"}, na_rep="–"), hide_index=True, width="stretch")
    download_csv(df, "derivaquant_model_comparison.csv", key="dl_cmp")

    st.markdown("##### Convergence")
    t1, t2, t3 = st.tabs(["Binomial tree", "Monte Carlo", "Crank-Nicolson"])
    with t1:
        bc = binomial_curve(p, kind, style, ref)
        a, b = st.columns(2)
        fig = go.Figure()
        fig.add_scatter(x=bc.steps, y=bc.price, mode="lines+markers", name="CRR price", line=dict(color=AMBER))
        fig.add_hline(y=ref, line=dict(color=GREEN, dash="dash"), annotation_text=ref_name)
        fig.update_layout(title="Price against number of steps", xaxis_type="log", xaxis_title="Steps N", yaxis_title="Price")
        with a:
            show_chart(fig, 360, "bc1")
        fig = go.Figure()
        fig.add_scatter(x=bc.steps, y=bc.abs_error, mode="markers", name="|error|", marker=dict(color=AMBER))
        x = bc.steps.to_numpy(float)
        fig.add_scatter(x=x, y=bc.abs_error.iloc[0] * x[0] / x, name="O(1/N) reference", line=dict(color=GREY, dash="dot"))
        fig.update_layout(title="Absolute error (log-log)", xaxis_type="log", yaxis_type="log", xaxis_title="Steps N")
        with b:
            show_chart(fig, 360, "bc2")
        st.caption("CRR error falls roughly as 1/N but oscillates, because the strike sits at a different place "
                   "between nodes for each N. Averaging N and N+1 steps damps the oscillation.")
    with t2:
        if style == "american":
            st.info("Monte Carlo for American options needs a regression method (Longstaff-Schwartz), not "
                    "implemented here. Switch to European to see Monte Carlo convergence.")
        else:
            mc = mc_curve(p, kind, 42)
            fig = go.Figure()
            for col, name, colr in (("plain", "Plain MC", CYAN), ("av_cv", "Antithetic + control variate", AMBER)):
                fig.add_scatter(x=mc.paths, y=mc[col], name=name, mode="lines+markers", line=dict(color=colr),
                                error_y=dict(type="data", array=1.96 * mc[f"{col}_se"], visible=True, color=colr))
            fig.add_hline(y=ref, line=dict(color=GREEN, dash="dash"), annotation_text="BSM")
            fig.update_layout(title="Monte Carlo estimate with 95% intervals", xaxis_type="log", xaxis_title="Paths", yaxis_title="Price")
            show_chart(fig, 380, "mcc")
            st.caption("The interval halves only when the path count quadruples (O(1/√N)); variance reduction "
                       "shrinks it far more cheaply than adding paths.")
    with t3:
        fc = fd_curve(p, kind, style, ref)
        fig = go.Figure()
        fig.add_scatter(x=fc.grid, y=fc.abs_error, mode="lines+markers", name="|error|", line=dict(color=VIOLET))
        x = np.array(fc.grid, float)
        fig.add_scatter(x=x, y=fc.abs_error.iloc[2] * (x[2] / x) ** 2, name="O(1/N²) reference", line=dict(color=GREY, dash="dot"))
        fig.update_layout(title="Crank-Nicolson error against grid size (log-log)", xaxis_type="log", yaxis_type="log",
                          xaxis_title="Grid points in space (= time steps)")
        show_chart(fig, 380, "fdc")

    st.markdown("##### Assumptions, strengths and limitations")
    st.dataframe(pd.DataFrame([
        ["Black-Scholes-Merton", "GBM, constant σ and r, continuous trading, no costs", "Exact, instant, analytic Greeks", "European only; no smile"],
        ["CRR binomial", "Discrete-time limit of GBM", "Simple; handles early exercise", "Slow convergence with oscillation; O(N²) cost"],
        ["Monte Carlo", "Simulated risk-neutral GBM paths", "Path-dependent and multi-asset payoffs; error bars", "Slow O(1/√N); American needs regression"],
        ["Crank-Nicolson PDE", "BS PDE on a grid, Dirichlet boundaries", "Accurate and fast in 1-2 dimensions; American via projection", "Boundary and grid choices matter; curse of dimensionality"],
    ], columns=["Model", "Assumptions", "Strengths", "Limitations"]), hide_index=True, width="stretch")


guard(render)
