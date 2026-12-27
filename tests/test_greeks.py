import numpy as np
import pytest

from src.greeks.analytical import bs_greeks
from src.greeks.numerical import finite_difference_greeks
from src.pricing.binomial import binomial_price
from src.pricing.black_scholes import bs_price


def test_benchmark_greeks_values(bench):
    g = bs_greeks(**bench, option_type="call")
    assert g.delta == pytest.approx(0.636831, abs=1e-6)
    assert g.gamma == pytest.approx(0.018762, abs=1e-6)
    assert g.vega == pytest.approx(0.375240, abs=1e-6)       # per 1 vol point
    assert g.theta == pytest.approx(-6.414028 / 365, abs=1e-6)  # per calendar day
    assert g.rho == pytest.approx(0.532325, abs=1e-6)        # per 1 rate point


def test_unit_conventions(bench):
    a, b = bs_greeks(**bench, per_unit=False), bs_greeks(**bench, per_unit=True)
    assert b.vega == pytest.approx(100 * a.vega)
    assert b.rho == pytest.approx(100 * a.rho)
    assert b.theta == pytest.approx(365 * a.theta)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("s,k,t,r,v,q", [
    (100, 100, 1, 0.05, 0.2, 0.0), (80, 100, 0.25, 0.02, 0.35, 0.01),
    (130, 100, 2, 0.06, 0.15, 0.03), (100, 120, 0.1, 0.0, 0.6, 0.0),
])
def test_analytical_vs_finite_difference(kind, s, k, t, r, v, q):
    a = bs_greeks(s, k, t, r, v, q, kind, per_unit=True)
    n = finite_difference_greeks(bs_price, s, k, t, r, v, q, kind, per_unit=True)
    assert n.delta == pytest.approx(a.delta, abs=1e-5)
    assert n.gamma == pytest.approx(a.gamma, abs=1e-4)
    assert n.vega == pytest.approx(a.vega, rel=1e-4, abs=1e-5)
    assert n.rho == pytest.approx(a.rho, rel=1e-4, abs=1e-5)
    assert n.theta == pytest.approx(a.theta, rel=1e-3, abs=1e-3)


def test_greek_relationships(bench):
    c = bs_greeks(**bench, option_type="call")
    p = bs_greeks(**bench, option_type="put")
    assert c.delta - p.delta == pytest.approx(1.0)  # e^{-qT} with q = 0
    assert c.gamma == pytest.approx(p.gamma)
    assert c.vega == pytest.approx(p.vega)
    q = bs_greeks(100, 100, 1, 0.05, 0.2, 0.03, "call").delta - bs_greeks(100, 100, 1, 0.05, 0.2, 0.03, "put").delta
    assert q == pytest.approx(np.exp(-0.03))


def test_bs_pde_identity(bench):
    """Theta + (r-q) S Delta + 1/2 sigma^2 S^2 Gamma = r V."""
    s, r, v = bench["spot"], bench["rate"], bench["volatility"]
    for kind in ("call", "put"):
        g = bs_greeks(**bench, option_type=kind, per_unit=True)
        price = bs_price(**bench, option_type=kind)
        assert g.theta + r * s * g.delta + 0.5 * v**2 * s**2 * g.gamma == pytest.approx(r * price)


def test_greeks_at_expiry_and_zero_vol():
    g = bs_greeks(110, 100, 0.0, 0.05, 0.2, 0, "call")
    assert (g.delta, g.gamma, g.vega) == (1.0, 0.0, 0.0)
    g = bs_greeks(90, 100, 0.0, 0.05, 0.2, 0, "put")
    assert g.delta == -1.0
    g = bs_greeks(100, 90, 1.0, 0.05, 0.0, 0, "call", per_unit=True)
    assert g.gamma == 0 and g.vega == 0
    assert g.rho == pytest.approx(90 * np.exp(-0.05))


def test_vectorised_greeks():
    g = bs_greeks(np.linspace(80, 120, 5), 100, 1, 0.05, 0.2)
    assert g.delta.shape == (5,) and np.all(np.diff(g.delta) > 0)


def test_american_put_greeks_by_finite_difference():
    g = finite_difference_greeks(binomial_price, 100, 100, 1, 0.05, 0.2, 0, "put", n_steps=800, exercise="american")
    euro = bs_greeks(100, 100, 1, 0.05, 0.2, 0, "put")
    assert -1 < g.delta < euro.delta < 0  # early exercise makes the put more negative-delta
    assert g.gamma > 0
