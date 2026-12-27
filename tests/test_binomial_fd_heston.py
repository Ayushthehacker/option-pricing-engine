import numpy as np
import pytest

from src.pricing.binomial import binomial_price, binomial_tree, early_exercise_boundary
from src.pricing.black_scholes import bs_price
from src.pricing.finite_difference import crank_nicolson_price
from src.pricing.heston import HestonParams, heston_monte_carlo, heston_price
from src.utils.validation import ValidationError

AM_PUT_REF = 6.0904  # S=K=100, r=5%, sigma=20%, T=1; widely quoted, matched by 10k-step CRR


def test_binomial_converges_to_bs(bench):
    errors = [abs(binomial_price(**bench, n_steps=n) - 10.450583572185565) for n in (50, 200, 1000, 4000)]
    assert errors[-1] < 1e-3
    assert errors[-1] < errors[0]


def test_binomial_error_order_one_over_n(bench):
    e1 = abs(binomial_price(**bench, n_steps=500) - 10.450583572185565)
    e2 = abs(binomial_price(**bench, n_steps=2000) - 10.450583572185565)
    assert e2 < e1 / 2.5  # roughly O(1/N) (even N, CRR)


def test_american_put_benchmark(bench):
    assert binomial_price(**bench, option_type="put", n_steps=4000, exercise="american") == pytest.approx(AM_PUT_REF, abs=2e-3)


def test_american_call_no_dividend_equals_european(bench):
    am = binomial_price(**bench, n_steps=1000, exercise="american")
    eu = binomial_price(**bench, n_steps=1000, exercise="european")
    assert am == pytest.approx(eu, abs=1e-10)


def test_american_call_with_dividend_has_premium():
    eu = binomial_price(100, 90, 1, 0.03, 0.2, 0.08, "call", 1000, "european")
    am = binomial_price(100, 90, 1, 0.03, 0.2, 0.08, "call", 1000, "american")
    assert am > eu + 0.05


@pytest.mark.parametrize("k", [80, 100, 120])
def test_american_put_at_least_european_and_intrinsic(k):
    am = binomial_price(100, k, 1, 0.05, 0.25, 0, "put", 500, "american")
    eu = binomial_price(100, k, 1, 0.05, 0.25, 0, "put", 500, "european")
    assert am >= eu - 1e-12 and am >= max(k - 100, 0)


def test_tree_structure_and_price_match():
    tree = binomial_tree(100, 100, 1, 0.05, 0.2, 0, "put", n_steps=5, exercise="american")
    assert len(tree.stock) == 6 and len(tree.stock[5]) == 6
    assert tree.price == pytest.approx(binomial_price(100, 100, 1, 0.05, 0.2, 0, "put", 5, "american"))
    assert tree.up * tree.down == pytest.approx(1.0)
    assert any(f.any() for f in tree.exercise[:-1])  # early exercise somewhere


def test_exercise_boundary_below_strike():
    _, b = early_exercise_boundary(100, 100, 1, 0.05, 0.2, 0, "put", 300)
    finite = b[np.isfinite(b)]
    assert finite.size > 100 and np.all(finite < 100)


def test_binomial_invalid_probability():
    with pytest.raises(ValidationError):
        binomial_price(100, 100, 1, 0.5, 0.01, 0, "call", n_steps=2)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_crank_nicolson_matches_bs(bench, kind):
    assert crank_nicolson_price(**bench, option_type=kind) == pytest.approx(bs_price(**bench, option_type=kind), abs=2e-3)


def test_crank_nicolson_other_inputs():
    args = (100, 130, 0.5, 0.03, 0.3, 0.02)
    assert crank_nicolson_price(*args, "put") == pytest.approx(bs_price(*args, "put"), abs=2e-3)


def test_crank_nicolson_american_put(bench):
    assert crank_nicolson_price(**bench, option_type="put", exercise="american", n_space=600, n_time=600) == \
        pytest.approx(AM_PUT_REF, abs=5e-3)


def test_heston_reduces_to_bs():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=0.0)
    assert heston_price(100, 100, 1, 0.05, p) == pytest.approx(bs_price(100, 100, 1, 0.05, 0.2), abs=1e-5)


def test_heston_put_call_parity_and_mc():
    p = HestonParams()
    strikes = np.array([80.0, 100.0, 120.0])
    c = heston_price(100, strikes, 1, 0.03, p, 0.01, "call")
    put = heston_price(100, strikes, 1, 0.03, p, 0.01, "put")
    assert np.allclose(c - put, 100 * np.exp(-0.01) - strikes * np.exp(-0.03), atol=1e-8)
    mc, se = heston_monte_carlo(100, 100, 1, 0.03, p, 0.01, n_paths=200_000, n_steps=400)
    assert abs(mc - c[1]) < 4 * se + 0.03  # small Euler bias allowance


def test_heston_negative_rho_creates_skew():
    from src.volatility.implied_vol import implied_volatility
    p = HestonParams(rho=-0.7)
    lo = implied_volatility(heston_price(100, 85, 1, 0.0, p, option_type="put"), 100, 85, 1, 0.0, option_type="put")
    hi = implied_volatility(heston_price(100, 115, 1, 0.0, p), 100, 115, 1, 0.0)
    assert lo.implied_vol > hi.implied_vol


def test_heston_parameter_validation():
    with pytest.raises(ValidationError):
        heston_price(100, 100, 1, 0.05, HestonParams(rho=1.5))


def test_heston_quadrature_converged_for_short_maturity():
    """Regression: a fixed cut-off at u=200 distorted tiny OTM prices at T ~ 1 month."""
    p = HestonParams()
    strikes = np.array([80.0, 100.0, 120.0, 125.0, 130.0])
    default = heston_price(100, strikes, 0.083, 0.05, p)
    reference = heston_price(100, strikes, 0.083, 0.05, p, upper_limit=20_000.0)
    assert np.allclose(default, reference, atol=1e-12)


def test_heston_short_dated_smile_is_smooth():
    from src.volatility.implied_vol import implied_volatility
    p = HestonParams()
    ks = np.array([115.0, 120.0, 125.0, 130.0])
    ivs = [implied_volatility(heston_price(100, k, 0.083, 0.05, p), 100, k, 0.083, 0.05).implied_vol for k in ks]
    assert all(v is not None for v in ivs)
    assert np.max(np.abs(np.diff(ivs, 2))) < 0.005  # no spikes in the wing
