"""Heston stochastic-volatility model (experimental).

    dS = (r - q) S dt + sqrt(v) S dW1
    dv = kappa (theta - v) dt + xi sqrt(v) dW2,     dW1 dW2 = rho dt

Semi-closed-form European prices come from the characteristic function in the
"little Heston trap" form of Albrecher et al. (2007), which avoids the branch-cut
discontinuity of the original 1993 formula, integrated with composite
Gauss-Legendre quadrature up to an adaptive cut-off. A full-truncation Euler Monte Carlo is provided as an independent
check. In DerivaQuant the model is used to generate *synthetic* option prices
with a realistic smile and skew, which the implied-volatility engine then
inverts; those prices are always labelled synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.utils.validation import ValidationError, normalise_option_type, validate_market_inputs


@dataclass(frozen=True)
class HestonParams:
    """Heston parameters. ``v0`` and ``theta`` are variances (0.04 = 20% vol)."""

    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.5
    rho: float = -0.7

    def validate(self) -> None:
        if self.v0 < 0 or self.theta <= 0 or self.kappa <= 0 or self.xi <= 0:
            raise ValidationError("Heston needs v0 >= 0 and kappa, theta, xi > 0")
        if not -1 < self.rho < 1:
            raise ValidationError("Heston rho must be strictly between -1 and 1")

    @property
    def feller_satisfied(self) -> bool:
        """2 kappa theta >= xi^2 keeps the variance strictly positive."""
        return 2 * self.kappa * self.theta >= self.xi**2


def heston_characteristic_function(u, spot, maturity, rate, dividend_yield, p: HestonParams):
    """E[exp(i u ln S_T)] under the risk-neutral measure (u may be complex)."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    beta = p.kappa - p.rho * p.xi * iu
    d = np.sqrt(beta**2 + p.xi**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    exp_dt = np.exp(-d * maturity)
    big_c = (rate - dividend_yield) * iu * maturity + p.kappa * p.theta / p.xi**2 * (
        (beta - d) * maturity - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))
    )
    big_d = (beta - d) / p.xi**2 * (1.0 - exp_dt) / (1.0 - g * exp_dt)
    return np.exp(big_c + big_d * p.v0 + iu * np.log(spot))


_PANEL_NODES, _PANEL_WEIGHTS = np.polynomial.legendre.leggauss(32)
_PANEL_WIDTH = 10.0
_TAIL_TOL = 1e-15


def _integration_grid(maturity, rate, dividend_yield, params: HestonParams, upper_limit: float | None):
    """Composite Gauss-Legendre nodes on (0, U].

    U is chosen so the integrand |psi(u - i)| / u has decayed below 1e-15
    (at short maturities the characteristic function decays slowly, and a fixed
    cut-off visibly distorts tiny out-of-the-money prices). Panels of width 10
    with 32 nodes each resolve the oscillation.
    """
    if upper_limit is None:
        upper_limit = 50.0
        while upper_limit < 50_000:
            tail = abs(heston_characteristic_function(upper_limit - 1j, 1.0, maturity, rate, dividend_yield, params))
            if tail / upper_limit < _TAIL_TOL:
                break
            upper_limit *= 1.5
    edges = np.arange(0.0, upper_limit + _PANEL_WIDTH, _PANEL_WIDTH)
    mid = 0.5 * (edges[1:] + edges[:-1])[:, None]
    half = 0.5 * np.diff(edges)[:, None]
    u = (mid + half * _PANEL_NODES[None, :]).ravel()
    w = (half * _PANEL_WEIGHTS[None, :]).ravel()
    return u, w


def heston_price(spot, strike, maturity, rate, params: HestonParams, dividend_yield=0.0,
                 option_type="call", upper_limit: float | None = None) -> float | np.ndarray:
    """Heston European price; ``strike`` may be an array (one integral grid for all).

    C = S e^{-qT} P1 - K e^{-rT} P2,  P = K e^{-rT} (1 - P2) - S e^{-qT} (1 - P1), with
    P1 = 1/2 + 1/pi Int Re[e^{-iu k} psi(u - i) / (iu psi(-i))] du
    P2 = 1/2 + 1/pi Int Re[e^{-iu k} psi(u) / (iu)] du
    where k = ln(K/S) and psi is the characteristic function of ln(S_T/S).

    Working in log-moneyness k (rather than ln K) keeps the integrand from
    oscillating, which matters for tiny out-of-the-money prices at short
    maturities. Puts are computed directly, not through parity, to avoid
    cancellation. Accuracy is checked against adaptive quadrature in the tests.
    """
    kind = normalise_option_type(option_type)
    params.validate()
    strikes = np.atleast_1d(np.asarray(strike, dtype=float))
    validate_market_inputs(spot, strikes, maturity, rate, 0.2, dividend_yield)
    if maturity <= 0:
        raise ValidationError("Heston pricing needs maturity > 0")

    u, w = _integration_grid(maturity, rate, dividend_yield, params, upper_limit)
    psi_u = heston_characteristic_function(u, 1.0, maturity, rate, dividend_yield, params)
    psi_shift = heston_characteristic_function(u - 1j, 1.0, maturity, rate, dividend_yield, params)
    growth = np.exp((rate - dividend_yield) * maturity)  # = psi(-i) for S = 1

    k = np.log(strikes / spot)[:, None]
    kernel = np.exp(-1j * u[None, :] * k) / (1j * u[None, :])
    i1 = (np.real(kernel * psi_shift[None, :] / growth) @ w) / np.pi
    i2 = (np.real(kernel * psi_u[None, :]) @ w) / np.pi
    disc_s = spot * np.exp(-dividend_yield * maturity)
    disc_k = strikes * np.exp(-rate * maturity)
    if kind == "call":
        out = disc_s * (0.5 + i1) - disc_k * (0.5 + i2)
    else:
        out = disc_k * (0.5 - i2) - disc_s * (0.5 - i1)
    out = np.maximum(out, 0.0)
    return float(out[0]) if np.ndim(strike) == 0 else out


def heston_monte_carlo(spot, strike, maturity, rate, params: HestonParams, dividend_yield=0.0,
                       option_type="call", n_paths: int = 100_000, n_steps: int = 200, seed: int = 7):
    """Full-truncation Euler simulation. Returns ``(price, standard_error)``."""
    kind = normalise_option_type(option_type)
    params.validate()
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    log_s = np.full(n_paths, np.log(spot))
    v = np.full(n_paths, params.v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = params.rho * z1 + np.sqrt(1 - params.rho**2) * rng.standard_normal(n_paths)
        v_pos = np.maximum(v, 0.0)
        log_s += (rate - dividend_yield - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z1
        v = v + params.kappa * (params.theta - v_pos) * dt + params.xi * np.sqrt(v_pos * dt) * z2
    s_t = np.exp(log_s)
    payoff = np.maximum(s_t - strike, 0) if kind == "call" else np.maximum(strike - s_t, 0)
    disc = np.exp(-rate * maturity) * payoff
    return float(disc.mean()), float(disc.std(ddof=1) / np.sqrt(n_paths))
