import numpy as np
import pytest

from src.pricing.black_scholes import bs_price, option_bounds
from src.volatility.implied_vol import implied_vol_array, implied_volatility


def test_benchmark_recovery(bench):
    price = bs_price(**bench)
    res = implied_volatility(price, 100, 100, 1, 0.05)
    assert res.converged and res.implied_vol == pytest.approx(0.20, abs=1e-8)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_round_trip_grid(kind):
    for k in (60, 90, 100, 110, 150):
        for t in (0.05, 0.5, 2.0):
            for v in (0.05, 0.25, 0.8, 2.0):
                p = bs_price(100, k, t, 0.03, v, 0.01, kind)
                lower, _ = option_bounds(100, k, t, 0.03, 0.01, kind)
                if p - lower < 1e-6:  # no time value left: sigma is not identifiable
                    continue
                res = implied_volatility(p, 100, k, t, 0.03, 0.01, kind)
                assert res.converged, (k, t, v, res.message)
                assert res.implied_vol == pytest.approx(v, rel=1e-5, abs=1e-6)


def test_below_lower_bound_is_not_fabricated():
    lower = 100 - 80 * np.exp(-0.05)
    res = implied_volatility(lower - 0.5, 100, 80, 1, 0.05)
    assert not res.converged and res.implied_vol is None
    assert "lower bound" in res.message


def test_above_upper_bound_is_rejected():
    res = implied_volatility(101.0, 100, 100, 1, 0.05)
    assert not res.converged and res.implied_vol is None and "upper bound" in res.message


@pytest.mark.parametrize("price", [0, -1, float("nan")])
def test_nonpositive_price(price):
    assert not implied_volatility(price, 100, 100, 1, 0.05).converged


def test_expiry_is_rejected():
    assert not implied_volatility(5, 100, 100, 0.0, 0.05).converged


def test_array_marks_failures_as_nan():
    good = bs_price(100, 100, 1, 0.05, 0.3)
    out = implied_vol_array([good, 0.0001, 200.0], 100, [100, 50, 100], 1, 0.05)
    assert out[0] == pytest.approx(0.3, abs=1e-7)
    assert np.isnan(out[1]) and np.isnan(out[2])
