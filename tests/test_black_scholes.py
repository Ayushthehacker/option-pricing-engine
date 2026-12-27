import numpy as np
import pytest

from src.pricing.black_scholes import (
    bs_price, bsm_report, d1_d2, intrinsic_value, option_bounds, put_call_parity_gap,
)
from src.utils.validation import ValidationError


def test_benchmark_call_and_put(bench):
    assert bs_price(**bench, option_type="call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(**bench, option_type="put") == pytest.approx(5.5735, abs=1e-4)


def test_d1_d2_benchmark(bench):
    d1, d2 = d1_d2(**bench)
    assert d1 == pytest.approx(0.35)
    assert d2 == pytest.approx(0.15)


@pytest.mark.parametrize("q", [0.0, 0.03, -0.01])
@pytest.mark.parametrize("strike", [60, 100, 160])
@pytest.mark.parametrize("t", [0.01, 0.5, 3.0])
def test_put_call_parity_holds(q, strike, t):
    c = bs_price(100, strike, t, 0.04, 0.3, q, "call")
    p = bs_price(100, strike, t, 0.04, 0.3, q, "put")
    assert put_call_parity_gap(c, p, 100, strike, t, 0.04, q) == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_prices_within_no_arbitrage_bounds(kind):
    rng = np.random.default_rng(0)
    for _ in range(300):
        s, k = rng.uniform(20, 200, 2)
        t, r, v, q = rng.uniform(0.01, 3), rng.uniform(-0.01, 0.1), rng.uniform(0.05, 1.0), rng.uniform(0, 0.05)
        price = bs_price(s, k, t, r, v, q, kind)
        lo, hi = option_bounds(s, k, t, r, q, kind)
        assert lo - 1e-9 <= price <= hi + 1e-9


def test_vectorised_matches_scalar():
    spots = np.linspace(50, 150, 11)
    vec = bs_price(spots, 100, 0.5, 0.03, 0.25, 0.01, "put")
    for s, v in zip(spots, vec):
        assert v == pytest.approx(bs_price(s, 100, 0.5, 0.03, 0.25, 0.01, "put"))


def test_expiry_gives_intrinsic():
    assert bs_price(110, 100, 0.0, 0.05, 0.2, 0, "call") == pytest.approx(10.0)
    assert bs_price(90, 100, 0.0, 0.05, 0.2, 0, "call") == 0.0
    assert bs_price(90, 100, 0.0, 0.05, 0.2, 0, "put") == pytest.approx(10.0)


def test_zero_vol_gives_discounted_forward_payoff():
    expected = 100 - 90 * np.exp(-0.05)
    assert bs_price(100, 90, 1.0, 0.05, 0.0, 0, "call") == pytest.approx(expected)
    assert bs_price(100, 90, 1.0, 0.05, 0.0, 0, "put") == 0.0


def test_monotonicity():
    vols = np.linspace(0.05, 1.0, 20)
    assert np.all(np.diff(bs_price(100, 100, 1, 0.05, vols, 0, "call")) > 0)
    spots = np.linspace(50, 150, 20)
    assert np.all(np.diff(bs_price(spots, 100, 1, 0.05, 0.2, 0, "call")) > 0)
    assert np.all(np.diff(bs_price(spots, 100, 1, 0.05, 0.2, 0, "put")) < 0)


def test_extreme_inputs_are_finite():
    assert bs_price(100, 1e-6, 1, 0.05, 0.2) == pytest.approx(100 - 1e-6 * np.exp(-0.05), rel=1e-9)
    assert bs_price(100, 1e6, 1, 0.05, 0.2) == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(bs_price(100, 100, 50, 0.05, 4.9))


def test_report_time_value_and_bounds(bench):
    rep = bsm_report(**bench)
    assert rep.call_time_value == pytest.approx(rep.call_price)  # ATM: intrinsic 0
    assert rep.parity_gap == pytest.approx(0, abs=1e-12)
    itm = bsm_report(50, 100, 1, 0.1, 0.1, 0)
    assert itm.put_time_value < 0  # deep ITM European put can be worth less than intrinsic
    assert intrinsic_value(150, 100, "call") == 50


@pytest.mark.parametrize("bad", [
    dict(spot=-1), dict(spot=0), dict(strike=0), dict(maturity=-0.1), dict(volatility=-0.2),
    dict(volatility=20), dict(rate=float("nan")), dict(spot="abc"), dict(rate=5.0),
])
def test_invalid_inputs_rejected(bench, bad):
    with pytest.raises(ValidationError):
        bs_price(**{**bench, **bad})


def test_invalid_option_type(bench):
    with pytest.raises(ValidationError):
        bs_price(**bench, option_type="straddle")
    assert bs_price(**bench, option_type="C") == bs_price(**bench, option_type="call")
