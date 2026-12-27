"""Portfolio risk: Greeks, scenarios, stress tests, VaR and Expected Shortfall."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.market_data.loader import load_sample_data, log_returns
from src.risk.portfolio import (DEFAULT_STRESSES, MarketState, Position, aggregate_greeks, example_portfolio,
                                portfolio_value, position_table, run_stress_tests, scenario_grid)
from src.risk.var import historical_var, monte_carlo_var, parametric_var
from src.utils.ui import (AMBER, CYAN, GREEN, GREY, RED, VIOLET, banner, download_csv, fmt, guard, kpi_row, page_header,
                          params, show_chart)

page_header("Portfolio Risk", "Book Greeks, scenarios, stress tests, VaR and Expected Shortfall", "Risk")


def default_book() -> pd.DataFrame:
    return pd.DataFrame([{"Label": p.label, "Instrument": p.instrument, "Quantity": p.quantity,
                          "Strike": p.strike if p.instrument != "stock" else None,
                          "Maturity (y)": p.maturity if p.instrument != "stock" else None,
                          "Implied vol %": 100 * p.implied_vol if p.instrument != "stock" else None,
                          "Multiplier": p.multiplier} for p in example_portfolio()])


def to_positions(df: pd.DataFrame) -> list[Position]:
    out = []
    for _, r in df.dropna(subset=["Instrument", "Quantity"]).iterrows():
        inst = str(r["Instrument"])
        if inst == "stock":
            out.append(Position("stock", float(r["Quantity"]), multiplier=float(r.get("Multiplier") or 1), label=str(r["Label"] or "")))
        else:
            if pd.isna(r["Strike"]) or pd.isna(r["Maturity (y)"]) or pd.isna(r["Implied vol %"]):
                raise ValueError(f"row '{r['Label']}': options need strike, maturity and implied vol")
            out.append(Position(inst, float(r["Quantity"]), float(r["Strike"]), float(r["Maturity (y)"]),
                                float(r["Implied vol %"]) / 100, float(r.get("Multiplier") or 1), str(r["Label"] or "")))
    if not out:
        raise ValueError("the portfolio is empty: add at least one position")
    for p in out:
        p.validate()
    return out


def render():
    p = params()
    mkt = MarketState(p["spot"], p["rate"], p["dividend_yield"])
    st.markdown("##### Positions")
    st.caption("Edit the table: add or delete rows, change quantities (negative = short). Single underlying at the "
               "sidebar spot; each option has its own implied vol. Values are per share × multiplier.")
    if st.button("Reset to example book", help="Long call, short put spread, short stock hedge."):
        st.session_state.pop("book", None)
        st.session_state["book_version"] = st.session_state.get("book_version", 0) + 1
    book = st.data_editor(
        st.session_state.get("book", default_book()), num_rows="dynamic", width="stretch",
        key=f"book_editor_{st.session_state.get('book_version', 0)}",
        column_config={
            "Instrument": st.column_config.SelectboxColumn(options=["call", "put", "stock"], required=True),
            "Quantity": st.column_config.NumberColumn(help="Positive = long, negative = short", format="%.2f"),
            "Strike": st.column_config.NumberColumn(min_value=0.01, format="%.2f"),
            "Maturity (y)": st.column_config.NumberColumn(min_value=0.0, max_value=30.0, format="%.3f"),
            "Implied vol %": st.column_config.NumberColumn(min_value=0.0, max_value=500.0, format="%.1f"),
            "Multiplier": st.column_config.NumberColumn(min_value=0.0001, format="%.0f", help="Contract size, e.g. a lot size."),
        })
    try:
        positions = to_positions(book)
    except (ValueError, TypeError) as exc:
        st.error(f"Portfolio problem: {exc}")
        return

    agg = aggregate_greeks(positions, mkt)
    kpi_row([("Market value", fmt(agg["Market value"], 2), "long − short"),
             ("Delta", f"{agg['Delta']:+.3f}", f"≈ {agg['Delta'] * p['spot']:+,.0f} in shares value", "cyan"),
             ("Gamma", f"{agg['Gamma']:+.4f}", "per 1.00 spot", "cyan"),
             ("Vega", f"{agg['Vega']:+.3f}", "per 1 vol pt", "green"),
             ("Theta", f"{agg['Theta']:+.3f}", "per day", "red"),
             ("Rho", f"{agg['Rho']:+.3f}", "per 1 rate pt", "violet")])
    table = position_table(positions, mkt)
    st.dataframe(table.style.format({"Quantity": "{:+.2f}", "Strike": "{:.2f}", "Maturity (y)": "{:.3f}", "Implied vol": "{:.1%}",
                                     "Unit price": "{:.4f}", "Market value": "{:,.2f}", "Delta": "{:+.4f}", "Gamma": "{:+.5f}",
                                     "Vega": "{:+.4f}", "Theta": "{:+.4f}", "Rho": "{:+.4f}"}, na_rep="–"),
                 hide_index=True, width="stretch")
    download_csv(table, "derivaquant_positions.csv", "Download positions and Greeks", key="dl_pos")

    t1, t2, t3 = st.tabs(["Scenario analysis", "Stress tests", "Value at Risk & Expected Shortfall"])
    with t1:
        c1, c2 = st.columns([1, 3])
        horizon = c1.slider("Days elapsed", 0, 60, 0, help="Revalue after this many calendar days (options lose time value).")
        spot_shocks = np.round(np.arange(-0.25, 0.2501, 0.05), 2)
        vol_shocks = [-10, -5, 0, 5, 10, 15]
        grid = scenario_grid(positions, mkt, spot_shocks, vol_shocks, horizon / 365)
        fig = go.Figure(go.Heatmap(z=grid.values, x=[f"{s:+.0%}" for s in spot_shocks], y=[f"{v:+d}" for v in vol_shocks],
                                   colorscale=[[0, RED], [0.5, "#1A222C"], [1, GREEN]], zmid=0, text=np.round(grid.values, 1),
                                   texttemplate="%{text}", colorbar=dict(title="P&L")))
        fig.update_layout(title=f"Full-revaluation P&L: spot move × implied-vol shift, after {horizon} days",
                          xaxis_title="Spot move", yaxis_title="Vol shift (points)")
        show_chart(fig, 420, "heat")
        spots = np.linspace(0.6 * p["spot"], 1.4 * p["spot"], 161)
        base = portfolio_value(positions, mkt)
        fig = go.Figure()
        fig.add_scatter(x=spots, y=portfolio_value(positions, mkt, spot=spots) - base, name="Today", line=dict(color=AMBER, width=2.5))
        if horizon:
            fig.add_scatter(x=spots, y=portfolio_value(positions, mkt, spot=spots, time_elapsed=horizon / 365) - base,
                            name=f"After {horizon} days", line=dict(color=CYAN, width=2.5))
        fig.add_scatter(x=spots, y=agg["Delta"] * (spots - p["spot"]), name="Delta approximation", line=dict(color=GREY, dash="dot"))
        fig.add_scatter(x=spots, y=agg["Delta"] * (spots - p["spot"]) + 0.5 * agg["Gamma"] * (spots - p["spot"]) ** 2,
                        name="Delta-gamma approximation", line=dict(color=VIOLET, dash="dash"))
        fig.add_vline(x=p["spot"], line=dict(color=GREY, dash="dash"))
        fig.update_layout(title="Portfolio P&L against spot: full revaluation vs Taylor approximations", xaxis_title="Spot", yaxis_title="P&L")
        show_chart(fig, 400, "pnl_spot")
        download_csv(grid, "derivaquant_scenario_grid.csv", "Download scenario grid", key="dl_grid")
    with t2:
        stress = run_stress_tests(positions, mkt)
        fig = go.Figure(go.Bar(x=stress["P&L"], y=stress["Scenario"], orientation="h",
                               marker_color=[GREEN if v >= 0 else RED for v in stress["P&L"]]))
        fig.update_layout(title="P&L under named stress scenarios (full revaluation)", xaxis_title="P&L", yaxis=dict(autorange="reversed"))
        show_chart(fig, 380, "stress")
        st.dataframe(stress.style.format({"Spot move": "{:+.0%}", "Vol shift (pts)": "{:+.0f}", "Rate shift (bp)": "{:+.0f}",
                                          "Days elapsed": "{:.0f}", "Portfolio value": "{:,.2f}", "P&L": "{:+,.2f}"}),
                     hide_index=True, width="stretch")
        st.caption("Scenarios are hypothetical shocks, not forecasts. Implied vols shift in parallel; correlations between "
                   "spot and vol moves are set by each scenario's definition.")
        download_csv(stress, "derivaquant_stress_tests.csv", key="dl_stress")
    with t3:
        md = st.session_state.get("market_data") or load_sample_data()
        if md.is_synthetic:
            banner(f"SYNTHETIC RETURN HISTORY · {md.source}. Load real prices on the Market Data page to run historical VaR "
                   "on actual returns.", "synth")
        else:
            banner(f"Historical returns: {md.ticker} from {md.source} ({len(md.close)} prices). The portfolio is assumed to "
                   "be on this underlying, rescaled to the sidebar spot.", "live")
        rets = log_returns(md.close).to_numpy()
        hist_vol = float(np.std(rets, ddof=1) * np.sqrt(252))
        c = st.columns(4)
        conf = c[0].selectbox("Confidence", [0.95, 0.975, 0.99], index=2, format_func=lambda x: f"{x:.1%}")
        h = c[1].selectbox("Horizon (trading days)", [1, 5, 10], help="10-day 99% is the classic Basel horizon.")
        vol = c[2].number_input("Annual vol for parametric & MC %", 1.0, 300.0, round(100 * hist_vol, 2),
                                help="Defaults to the historical volatility of the loaded returns.") / 100
        mu = c[3].number_input("Real-world drift % (MC)", -50.0, 50.0, 0.0,
                               help="Expected return used only in the risk simulation. Not the risk-neutral r − q.") / 100
        res = [parametric_var(positions, mkt, vol / np.sqrt(252), conf, h),
               historical_var(positions, mkt, rets, conf, h),
               monte_carlo_var(positions, mkt, vol, mu, conf, h, 50_000)]
        out = pd.DataFrame([{"Method": r.method, f"VaR {conf:.1%}": r.var, "Expected Shortfall": r.expected_shortfall,
                             "Scenarios": r.n_scenarios, "Notes": r.note} for r in res])
        kpi_row([(f"Historical VaR {conf:.1%} · {h}d", fmt(res[1].var, 2), "loss not exceeded in (1−α) of history"),
                 ("Historical ES", fmt(res[1].expected_shortfall, 2), "mean loss beyond VaR", "red"),
                 ("Monte Carlo VaR", fmt(res[2].var, 2), f"ES {fmt(res[2].expected_shortfall, 2)}", "cyan"),
                 ("Delta-normal VaR", fmt(res[0].var, 2), f"ES {fmt(res[0].expected_shortfall, 2)}", "violet")])
        st.dataframe(out.style.format({f"VaR {conf:.1%}": "{:,.2f}", "Expected Shortfall": "{:,.2f}", "Scenarios": "{:,}"}),
                     hide_index=True, width="stretch")
        fig = go.Figure()
        fig.add_histogram(x=res[1].losses, nbinsx=60, name="Historical losses", marker_color=CYAN, opacity=0.6, histnorm="probability density")
        fig.add_histogram(x=res[2].losses, nbinsx=80, name="MC losses", marker_color=AMBER, opacity=0.45, histnorm="probability density")
        for r, c_ in ((res[1], CYAN), (res[2], AMBER)):
            fig.add_vline(x=r.var, line=dict(color=c_, dash="dash"))
            fig.add_vline(x=r.expected_shortfall, line=dict(color=c_, dash="dot"))
        fig.update_layout(barmode="overlay", title="Loss distributions (dashed = VaR, dotted = ES)", xaxis_title="Loss (positive = money lost)",
                          yaxis_title="Density")
        show_chart(fig, 380, "loss")
        banner("VaR and ES are statistical estimates under stated assumptions, <b>not guaranteed loss limits</b>. Losses "
               "can exceed them, especially when markets move more than the history or model allows. Delta-normal VaR "
               "ignores gamma and vega and can badly misstate risk for option books; compare it with the full-revaluation methods.", "info")
        download_csv(out, "derivaquant_var_es.csv", key="dl_var")


guard(render)
