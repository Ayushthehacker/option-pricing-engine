import io

import numpy as np
import pandas as pd
import pytest

from src.greeks.analytical import bs_greeks
from src.hedging.delta_hedge import HedgeConfig, rebalancing_study, simulate_delta_hedge
from src.market_data.loader import (
    clean_price_frame, fetch_yfinance, historical_volatility, load_sample_data, parse_price_csv,
    synthetic_prices,
)
from src.pricing.black_scholes import bs_price
from src.risk.portfolio import (
    MarketState, Position, aggregate_greeks, example_portfolio, portfolio_value, run_stress_tests, scenario_grid,
)
from src.risk.var import empirical_var_es, historical_var, monte_carlo_var, parametric_var
from src.utils.validation import ValidationError

MKT = MarketState(100.0, 0.05, 0.0)


# ---------- portfolio aggregation ----------
def test_greek_aggregation_is_signed_sum():
    pos = [Position("call", 2, 100, 1, 0.2), Position("put", -3, 95, 0.5, 0.25), Position("stock", 1)]
    agg = aggregate_greeks(pos, MKT)
    c = bs_greeks(100, 100, 1, 0.05, 0.2, 0, "call")
    p = bs_greeks(100, 95, 0.5, 0.05, 0.25, 0, "put")
    assert agg["Delta"] == pytest.approx(2 * c.delta - 3 * p.delta + 1)
    assert agg["Gamma"] == pytest.approx(2 * c.gamma - 3 * p.gamma)
    assert agg["Vega"] == pytest.approx(2 * c.vega - 3 * p.vega)
    assert agg["Market value"] == pytest.approx(2 * bs_price(100, 100, 1, 0.05, 0.2) - 3 * bs_price(100, 95, 0.5, 0.05, 0.25, 0, "put") + 100)


def test_long_short_cancel():
    pos = [Position("call", 5, 100, 1, 0.2), Position("call", -5, 100, 1, 0.2)]
    agg = aggregate_greeks(pos, MKT)
    assert all(abs(v) < 1e-12 for v in agg.values())


def test_multiplier_scales():
    a = aggregate_greeks([Position("call", 1, 100, 1, 0.2, multiplier=50)], MKT)
    b = aggregate_greeks([Position("call", 1, 100, 1, 0.2)], MKT)
    assert a["Delta"] == pytest.approx(50 * b["Delta"])


def test_scenario_grid_zero_at_origin_and_delta_consistent():
    pos = example_portfolio()
    grid = scenario_grid(pos, MKT, [-0.001, 0.0, 0.001], [0.0])
    assert grid.loc[0.0, 0.0] == pytest.approx(0.0, abs=1e-12)
    slope = (grid.loc[0.0, 0.001] - grid.loc[0.0, -0.001]) / 0.2
    assert slope == pytest.approx(aggregate_greeks(pos, MKT)["Delta"], rel=1e-3)


def test_stress_tests_and_time_decay():
    df = run_stress_tests(example_portfolio(), MKT)
    assert len(df) == 7
    week = df[df["Scenario"].str.contains("week")]["P&L"].iloc[0]
    assert week == pytest.approx(7 * aggregate_greeks(example_portfolio(), MKT)["Theta"], rel=0.1)


def test_invalid_position():
    with pytest.raises(ValidationError):
        aggregate_greeks([Position("future", 1)], MKT)
    with pytest.raises(ValidationError):
        aggregate_greeks([Position("call", 1, -5, 1, 0.2)], MKT)


# ---------- VaR / ES ----------
def test_parametric_var_formula():
    pos = [Position("stock", 10)]
    res = parametric_var(pos, MKT, daily_vol=0.01, confidence=0.99, horizon_days=4)
    assert res.var == pytest.approx(2.326348 * 10 * 100 * 0.01 * 2, rel=1e-5)
    assert res.expected_shortfall > res.var


def test_empirical_var_es_on_known_sample():
    losses = np.arange(1, 1001, dtype=float)
    var, es = empirical_var_es(losses, 0.99)
    assert var == pytest.approx(990.01, abs=0.01)
    assert es == pytest.approx(np.mean(losses[losses >= var]))


def test_mc_var_close_to_parametric_for_linear_book():
    pos = [Position("stock", 10)]
    vol = 0.2
    mc = monte_carlo_var(pos, MKT, vol, 0.0, 0.99, 1, 200_000, seed=1)
    para = parametric_var(pos, MKT, vol / np.sqrt(252), 0.99, 1)
    assert mc.var == pytest.approx(para.var, rel=0.03)
    assert mc.expected_shortfall >= mc.var


def test_historical_var_uses_full_revaluation():
    r = np.random.default_rng(0).normal(0, 0.015, 500)
    short_straddle = [Position("call", -1, 100, 0.25, 0.2), Position("put", -1, 100, 0.25, 0.2)]
    res = historical_var(short_straddle, MKT, r, 0.99, 1)
    assert res.var > 0 and res.expected_shortfall >= res.var
    assert parametric_var(short_straddle, MKT, 0.015).var < res.var  # delta-normal misses gamma


def test_var_input_checks():
    with pytest.raises(ValidationError):
        historical_var([Position("stock", 1)], MKT, [0.01] * 5)
    with pytest.raises(ValidationError):
        parametric_var([Position("stock", 1)], MKT, 0.01, confidence=1.2)


# ---------- delta hedging ----------
def test_hedge_reduces_dispersion_and_is_unbiased():
    res = simulate_delta_hedge(HedgeConfig(n_steps=252, maturity=0.25), n_paths=3000, seed=11)
    assert res.hedged_pnl.std() < 0.1 * res.unhedged_pnl.std()
    assert abs(res.hedged_pnl.mean()) < 4 * res.hedged_pnl.std() / np.sqrt(3000) + 0.02


def test_hedge_error_falls_with_frequency():
    df = rebalancing_study(HedgeConfig(n_steps=256), [1, 4, 16], n_paths=3000)
    stds = df["Std hedged P&L"].to_numpy()
    assert stds[0] < stds[1] < stds[2]
    assert stds[1] / stds[0] == pytest.approx(2.0, rel=0.25)  # ~ sqrt(4)


def test_transaction_costs_reduce_pnl():
    a = simulate_delta_hedge(HedgeConfig(), 2000, seed=4)
    b = simulate_delta_hedge(HedgeConfig(cost_bps=10), 2000, seed=4)
    assert b.total_costs.mean() > 0
    assert np.allclose(a.hedged_pnl - b.hedged_pnl, b.total_costs, atol=0.05)


def test_short_gamma_loses_when_realised_exceeds_implied():
    res = simulate_delta_hedge(HedgeConfig(realised_vol=0.30, n_steps=252), 3000, seed=5)
    assert res.hedged_pnl.mean() < -1.0


def test_real_world_drift_does_not_bias_hedged_pnl():
    lo = simulate_delta_hedge(HedgeConfig(real_world_drift=-0.3, n_steps=252), 3000, seed=6).hedged_pnl.mean()
    hi = simulate_delta_hedge(HedgeConfig(real_world_drift=0.5, n_steps=252), 3000, seed=6).hedged_pnl.mean()
    assert abs(lo) < 0.05 and abs(hi) < 0.05


def test_long_position_mirrors_short():
    s = simulate_delta_hedge(HedgeConfig(position="short"), 500, seed=2)
    long_ = simulate_delta_hedge(HedgeConfig(position="long"), 500, seed=2)
    assert np.allclose(s.hedged_pnl, -long_.hedged_pnl, atol=1e-9)


def test_ledger_reconciles_with_final_pnl():
    res = simulate_delta_hedge(HedgeConfig(), 1, seed=8)
    assert res.path_detail["mtm_pnl"].iloc[-1] == pytest.approx(res.hedged_pnl[0])
    assert res.path_detail["mtm_pnl"].iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_hedge_config_validation():
    with pytest.raises(ValidationError):
        simulate_delta_hedge(HedgeConfig(rebalance_every=0))
    with pytest.raises(ValidationError):
        simulate_delta_hedge(HedgeConfig(implied_vol=-0.1))


# ---------- market data ----------
def test_csv_parsing_cleans_bad_rows():
    csv = "Date,Close\n2024-01-03,101\n2024-01-02,100\nnot-a-date,5\n2024-01-04,\n2024-01-05,-3\n2024-01-03,102\n2024-01-08,103\n"
    md = parse_price_csv(csv.encode(), "TEST")
    assert list(md.close) == [100, 102, 103]
    assert not md.is_synthetic and len(md.warnings) >= 3


def test_csv_missing_columns():
    with pytest.raises(ValidationError):
        parse_price_csv(b"Date,Open\n2024-01-01,1\n2024-01-02,2\n")
    with pytest.raises(ValidationError):
        parse_price_csv(b"Close\n1\n2\n")
    with pytest.raises(ValidationError):
        parse_price_csv(b"")


def test_adj_close_fallback():
    df = pd.DataFrame({"Adj Close": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01", periods=3))
    out, warns = clean_price_frame(df)
    assert "Close" in out and warns


def test_synthetic_data_is_labelled():
    md = synthetic_prices(300, sigma=0.25, seed=1)
    assert md.is_synthetic and "SYNTHETIC" in md.source
    assert historical_volatility(md.close) == pytest.approx(0.25, rel=0.15)
    sample = load_sample_data()
    assert sample.is_synthetic and "SYNTHETIC" in sample.source


def test_rolling_vol_length():
    md = synthetic_prices(100, seed=2)
    roll = historical_volatility(md.close, window=21)
    assert len(roll) == 99 and roll.iloc[:20].isna().all()


def test_invalid_ticker_format():
    with pytest.raises(ValidationError):
        fetch_yfinance("not a ticker!!")


def test_network_failure_raises_connection_error(monkeypatch):
    import yfinance as yf

    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(yf, "download", boom)
    with pytest.raises(ConnectionError):
        fetch_yfinance("AAPL")


def test_empty_download_raises_connection_error(monkeypatch):
    import yfinance as yf

    monkeypatch.setattr(yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ConnectionError):
        fetch_yfinance("ZZZZZZ")
