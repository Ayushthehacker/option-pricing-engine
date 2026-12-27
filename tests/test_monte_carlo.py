import numpy as np
import pytest

from src.pricing.black_scholes import bs_price
from src.simulation.gbm import simulate_gbm_paths
from src.simulation.monte_carlo import (
    convergence_study, geometric_asian_price, monte_carlo_greeks, monte_carlo_price,
)
from src.utils.validation import ValidationError

BS_CALL = 10.450583572185565


@pytest.mark.parametrize("anti,cv", [(False, False), (True, False), (False, True), (True, True)])
def test_mc_within_confidence_of_bs(bench, anti, cv):
    r = monte_carlo_price(**bench, n_paths=200_000, antithetic=anti, control_variate=cv, seed=1)
    assert abs(r.price - BS_CALL) < 4 * r.std_error
    assert r.ci_low < r.price < r.ci_high


def test_put_mc(bench):
    r = monte_carlo_price(**bench, option_type="put", n_paths=200_000, seed=2)
    assert abs(r.price - bs_price(**bench, option_type="put")) < 4 * r.std_error


def test_reproducible_with_seed(bench):
    a = monte_carlo_price(**bench, n_paths=10_000, seed=7)
    b = monte_carlo_price(**bench, n_paths=10_000, seed=7)
    c = monte_carlo_price(**bench, n_paths=10_000, seed=8)
    assert a.price == b.price and a.price != c.price


def test_variance_reduction_lowers_standard_error(bench):
    plain = monte_carlo_price(**bench, n_paths=100_000, seed=3)
    anti = monte_carlo_price(**bench, n_paths=100_000, seed=3, antithetic=True)
    cv = monte_carlo_price(**bench, n_paths=100_000, seed=3, control_variate=True)
    assert anti.std_error < plain.std_error
    assert cv.std_error < 0.5 * plain.std_error


def test_standard_error_shrinks_like_one_over_root_n(bench):
    res = convergence_study([10_000, 160_000], **bench, seed=5)
    ratio = res[0].std_error / res[1].std_error
    assert ratio == pytest.approx(4.0, rel=0.1)


def test_time_steps_do_not_bias_european(bench):
    r = monte_carlo_price(**bench, n_paths=50_000, n_steps=50, seed=4, antithetic=True)
    assert abs(r.price - BS_CALL) < 4 * r.std_error


def test_asian_geometric_control_variate(bench):
    geo = geometric_asian_price(**bench, n_steps=12)
    plain = monte_carlo_price(**bench, n_paths=100_000, n_steps=12, payoff_style="asian", seed=6)
    cv = monte_carlo_price(**bench, n_paths=100_000, n_steps=12, payoff_style="asian", seed=6, control_variate=True)
    assert cv.std_error < plain.std_error / 10
    assert abs(cv.price - plain.price) < 4 * plain.std_error
    assert cv.price > geo  # arithmetic mean >= geometric mean (AM-GM)
    assert cv.price < BS_CALL  # averaging lowers volatility


def test_gbm_paths_shape_and_moments():
    paths = simulate_gbm_paths(100, 0.05, 0.2, 1.0, 200_000, 4, seed=9, antithetic=True)
    assert paths.shape == (200_000, 5)
    assert np.all(paths[:, 0] == 100)
    assert paths[:, -1].mean() == pytest.approx(100 * np.exp(0.05), rel=3e-3)


def test_mc_greeks(bench):
    g = monte_carlo_greeks(**bench, n_paths=200_000)
    assert abs(g.pathwise_delta - 0.636831) < 4 * g.pathwise_delta_se
    assert abs(g.pathwise_vega - 37.524) < 4 * g.pathwise_vega_se
    assert g.crn_delta_se < g.independent_delta_se / 5  # CRN removes most noise
    assert abs(g.crn_gamma - 0.018762) < 4 * g.crn_gamma_se + 5e-4


def test_mc_invalid_inputs(bench):
    with pytest.raises(ValidationError):
        monte_carlo_price(**bench, n_paths=1)
    with pytest.raises(ValidationError):
        monte_carlo_price(**{**bench, "maturity": 0.0})
    with pytest.raises(ValidationError):
        monte_carlo_price(**bench, payoff_style="barrier")
