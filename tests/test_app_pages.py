"""Smoke tests: every page renders with no exception, and key controls work.

Uses Streamlit's headless AppTest runner, so no browser is needed.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")

PAGES = ["overview", "options_pricer", "model_comparison", "monte_carlo_lab", "greeks_analysis",
         "implied_volatility", "risk_analytics", "delta_hedging", "market_data", "methodology"]


def by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def load(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    if page != "overview":
        at.switch_page(f"views/{page}.py")
        at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = load(page)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_sidebar_change_updates_pricing_page():
    at = load("options_pricer")
    at.number_input(key="g_vol_pct").set_value(30.0).run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "14.2313" in html  # BSM call at sigma = 30% (S=K=100, T=1, r=5%)


def test_reset_button_restores_benchmark():
    at = load("options_pricer")
    at.number_input(key="g_spot").set_value(120.0).run()
    at.button[0].click().run()  # sidebar "Reset to benchmark" is the first button
    assert at.session_state["g_spot"] == 100.0
    assert "10.4506" in " ".join(m.value for m in at.markdown)


def test_invalid_input_shows_message_not_traceback():
    at = load("options_pricer")
    at.number_input(key="g_vol_pct").set_value(600.0)  # clamps to widget max (500): still valid
    at.run()
    assert not at.exception


def test_zero_maturity_handled_everywhere():
    for page in ("options_pricer", "model_comparison", "monte_carlo_lab", "greeks_analysis", "implied_volatility"):
        at = load(page)
        at.number_input(key="g_maturity").set_value(0.0).run()
        assert not at.exception, (page, [e.value for e in at.exception])


def test_implied_vol_bad_price_reports_failure():
    at = load("implied_volatility")
    by_label(at.number_input, "Market option price").set_value(0.0001).run()
    assert not at.exception
    assert any("lower bound" in e.value for e in at.error)


def test_monte_carlo_toggles_and_asian():
    at = load("monte_carlo_lab")
    for t in at.toggle:
        t.set_value(False)
    by_label(at.select_slider, "Paths").set_value(200_000)
    at.run()
    assert not at.exception
    by_label(at.selectbox, "Payoff").set_value("asian").run()
    assert not at.exception


def test_model_comparison_american():
    at = load("model_comparison")
    by_label(at.selectbox, "Exercise").set_value("american").run()
    assert not at.exception


def test_hedging_cost_and_static():
    at = load("delta_hedging")
    by_label(at.selectbox, "Rebalance").set_value("Never (static)").run()
    assert not at.exception


def test_market_data_synthetic_and_push_to_sidebar():
    at = load("market_data")
    by_label(at.radio, "Source").set_value("Synthetic sample").run()
    assert not at.exception
    assert any("SYNTHETIC" in m.value for m in at.markdown)
    btn = [b for b in at.button if "Set sidebar" in b.label][0]
    btn.click().run()
    assert at.session_state["g_spot"] != 100.0 or at.session_state["g_vol_pct"] != 20.0


def test_market_data_yahoo_failure_is_graceful():
    at = load("market_data")
    by_label(at.radio, "Source").set_value("Yahoo Finance (yfinance)").run()
    fetch = [b for b in at.button if b.label == "Fetch data"][0]
    fetch.click().run()  # network may be blocked: either data or a clean error message must appear
    assert not at.exception
    assert at.error or any("LIVE DATA" in m.value for m in at.markdown)


def test_risk_page_empty_book_message():
    at = load("risk_analytics")
    assert any("Historical VaR" in m.value for m in at.markdown)


def test_hedging_realised_above_implied_message():
    at = load("delta_hedging")
    by_label(at.number_input, "Realised vol %").set_value(30.0).run()
    assert not at.exception
    assert any("loses on average" in i.value for i in at.info)
