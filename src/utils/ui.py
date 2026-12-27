"""Shared Streamlit look-and-feel: CSS, Plotly template, KPI cards, parameters.

Keeping this in one module means every page shares the same colours, number
formats and parameter handling.
"""

from __future__ import annotations

import io

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

AMBER, CYAN, GREEN, RED, VIOLET, GREY = "#F5A524", "#3FB6FF", "#5BD68A", "#FF6B6B", "#B69CFF", "#8C98A6"
COLORWAY = [AMBER, CYAN, GREEN, RED, VIOLET, GREY]
BG, PANEL, GRID, TEXT, MUTED = "#0A0E13", "#121922", "#1F2A36", "#D9E1EA", "#8C98A6"
MONO = "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, 'Liberation Mono', monospace"
SANS = "Inter, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

DEFAULTS = {
    "g_spot": 100.0, "g_strike": 100.0, "g_maturity": 1.0, "g_rate_pct": 5.0,
    "g_div_pct": 0.0, "g_vol_pct": 20.0, "g_type": "call",
}

pio.templates["derivaquant"] = go.layout.Template(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL, colorway=COLORWAY,
        font=dict(family=SANS, color=TEXT, size=13),
        title=dict(font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT), orientation="h", y=1.02, x=1,
                    xanchor="right", yanchor="bottom"),
        margin=dict(l=55, r=20, t=55, b=45), hoverlabel=dict(font=dict(family=MONO)),
        scene=dict(xaxis=dict(backgroundcolor=PANEL, gridcolor=GRID), yaxis=dict(backgroundcolor=PANEL, gridcolor=GRID),
                   zaxis=dict(backgroundcolor=PANEL, gridcolor=GRID)),
    )
)
pio.templates.default = "derivaquant"

CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: {SANS}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
h1 {{ font-weight: 650; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {GRID}; }}
section[data-testid="stSidebar"] .stNumberInput label, section[data-testid="stSidebar"] .stRadio label {{ font-size: 0.82rem; }}
.dq-header {{ display:flex; align-items:baseline; gap:14px; border-bottom:1px solid {GRID}; padding-bottom:10px; margin-bottom:18px; }}
.dq-header .t {{ font-size:1.65rem; font-weight:650; color:{TEXT}; }}
.dq-header .s {{ color:{MUTED}; font-size:0.95rem; }}
.dq-tag {{ font-family:{MONO}; font-size:0.7rem; color:{AMBER}; border:1px solid {AMBER}55; padding:1px 6px; border-radius:3px; text-transform:uppercase; letter-spacing:0.06em; }}
.dq-kpi {{ background:{PANEL}; border:1px solid {GRID}; border-left:3px solid {AMBER}; border-radius:4px; padding:10px 14px; height:100%; }}
.dq-kpi .l {{ color:{MUTED}; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.07em; }}
.dq-kpi .v {{ font-family:{MONO}; font-size:1.42rem; color:{TEXT}; margin-top:2px; white-space:nowrap; }}
.dq-kpi .d {{ color:{MUTED}; font-size:0.74rem; font-family:{MONO}; margin-top:1px; }}
.dq-kpi.cyan {{ border-left-color:{CYAN}; }} .dq-kpi.green {{ border-left-color:{GREEN}; }}
.dq-kpi.red {{ border-left-color:{RED}; }} .dq-kpi.violet {{ border-left-color:{VIOLET}; }}
.dq-banner {{ border:1px solid {GRID}; border-radius:4px; padding:9px 13px; margin:6px 0 14px 0; font-size:0.9rem; }}
.dq-banner.synth {{ border-color:{AMBER}; background:{AMBER}14; color:#FFD88A; }}
.dq-banner.live {{ border-color:{GREEN}; background:{GREEN}12; color:#B5F2C9; }}
.dq-banner.info {{ border-color:{CYAN}66; background:{CYAN}10; color:#BFE6FF; }}
.dq-card {{ background:{PANEL}; border:1px solid {GRID}; border-radius:4px; padding:14px 16px; height:100%; }}
.dq-card h4 {{ margin:0 0 4px 0; font-size:1rem; color:{TEXT}; }}
.dq-card p {{ margin:0; color:{MUTED}; font-size:0.86rem; line-height:1.4; }}
div[data-testid="stDataFrame"] {{ border:1px solid {GRID}; border-radius:4px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{ padding: 6px 14px; }}
code {{ font-family:{MONO}; }}
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, tag: str | None = None) -> None:
    tag_html = f'<span class="dq-tag">{tag}</span>' if tag else ""
    st.markdown(f'<div class="dq-header"><span class="t">{title}</span>{tag_html}'
                f'<span class="s">{subtitle}</span></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, detail: str = "", tone: str = "", help_text: str | None = None) -> None:
    title = f' title="{help_text}"' if help_text else ""
    st.markdown(f'<div class="dq-kpi {tone}"{title}><div class="l">{label}</div><div class="v">{value}</div>'
                f'<div class="d">{detail or "&nbsp;"}</div></div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple]) -> None:
    """``items``: tuples of (label, value, detail="", tone="", help=None)."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            kpi(*item)


def banner(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="dq-banner {kind}">{text}</div>', unsafe_allow_html=True)


def init_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    pending = st.session_state.pop("pending_params", None)
    if pending:  # values pushed from another page (applied before widgets exist)
        st.session_state.update(pending)


def params() -> dict:
    """Global market inputs from the sidebar, as decimals."""
    s = st.session_state
    return dict(spot=float(s.g_spot), strike=float(s.g_strike), maturity=float(s.g_maturity),
                rate=float(s.g_rate_pct) / 100, volatility=float(s.g_vol_pct) / 100,
                dividend_yield=float(s.g_div_pct) / 100)


def option_type() -> str:
    return str(st.session_state.g_type)


def sidebar_inputs() -> None:
    with st.sidebar:
        st.markdown("##### Market inputs")
        st.caption("Shared by every page. Rates and volatility in percent.")
        c1, c2 = st.columns(2)
        c1.number_input("Spot S", min_value=0.01, max_value=1e7, step=1.0, key="g_spot",
                        help="Current price of the underlying.")
        c2.number_input("Strike K", min_value=0.01, max_value=1e7, step=1.0, key="g_strike",
                        help="Exercise price of the option.")
        c1.number_input("Maturity T (yrs)", min_value=0.0, max_value=30.0, step=0.05, format="%.4f",
                        key="g_maturity", help="Time to expiry in years (0.25 = 3 months). 0 means at expiry.")
        c2.number_input("Volatility σ %", min_value=0.0, max_value=500.0, step=1.0, key="g_vol_pct",
                        help="Annualised volatility in percent (20 = 20%).")
        c1.number_input("Rate r %", min_value=-10.0, max_value=50.0, step=0.25, key="g_rate_pct",
                        help="Continuously compounded risk-free rate, percent.")
        c2.number_input("Dividend q %", min_value=-10.0, max_value=50.0, step=0.25, key="g_div_pct",
                        help="Continuous dividend yield, percent.")
        st.radio("Option type", ["call", "put"], horizontal=True, key="g_type",
                 help="Used by pages that price a single option.")
        if st.button("Reset to benchmark", width="stretch",
                     help="S=100, K=100, T=1, r=5%, q=0, σ=20%: call 10.4506, put 5.5735."):
            st.session_state["pending_params"] = dict(DEFAULTS)
            st.rerun()


def fmt(x: float | None, d: int = 4) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:,.{d}f}"


def pct(x: float | None, d: int = 2) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{100 * x:,.{d}f}%"


def download_csv(df: pd.DataFrame, filename: str, label: str = "Download CSV", key: str | None = None) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=isinstance(df.index, pd.DatetimeIndex) or df.index.name is not None)
    st.download_button(label, buf.getvalue().encode(), file_name=filename, mime="text/csv",
                       key=key or f"dl_{filename}", help=f"Save {filename} as CSV.")


def show_chart(fig: go.Figure, height: int = 380, key: str | None = None) -> None:
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def guard(fn):
    """Run a page section; show validation errors as messages, not tracebacks."""
    from src.utils.validation import ValidationError

    try:
        return fn()
    except ValidationError as exc:
        st.error(f"Input problem: {exc}")
    except ValueError as exc:
        st.error(f"Cannot compute with these inputs: {exc}")
    return None
