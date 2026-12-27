"""Closed-form Black-Scholes-Merton Greeks.

Units and conventions (used everywhere in DerivaQuant unless ``per_unit=True``)
------------------------------------------------------------------------------
=======  ============================================================
Delta    change in option value for a +1.00 change in spot
Gamma    change in delta for a +1.00 change in spot
Vega     change in value for a +1 volatility *percentage point*
         (sigma 20% -> 21%), i.e. dV/dsigma / 100
Theta    change in value for one *calendar day* passing,
         i.e. (dV/dt) / 365 with t = calendar time (usually negative)
Rho      change in value for a +1 *percentage point* move in r
         (5% -> 6%), i.e. dV/dr / 100
=======  ============================================================

With ``per_unit=True`` vega and rho are per 1.00 (100 points) and theta is per
year, which is what the finite-difference validator compares against.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm

from src.utils.validation import normalise_option_type, scalar_or_array, validate_market_inputs

DAYS_PER_YEAR = 365.0
_TINY = 1e-12


@dataclass(frozen=True)
class Greeks:
    """Container for the five principal Greeks (scalars or arrays)."""

    delta: float | np.ndarray
    gamma: float | np.ndarray
    vega: float | np.ndarray
    theta: float | np.ndarray
    rho: float | np.ndarray

    def as_dict(self) -> dict:
        return asdict(self)


def bs_greeks(spot, strike, maturity, rate, volatility, dividend_yield=0.0,
              option_type: str = "call", per_unit: bool = False) -> Greeks:
    """Analytical Greeks for a European option (vectorised).

    At expiry or with zero volatility the option is a deterministic forward
    payoff, so gamma and vega are zero and delta, theta and rho take the
    deterministic limit (documented in docs/formulas.md).
    """
    kind = normalise_option_type(option_type)
    s, k, t, r, v, q = np.broadcast_arrays(
        *validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    )
    sqrt_t = np.sqrt(t)
    vol_sqrt_t = v * sqrt_t
    deterministic = vol_sqrt_t <= _TINY
    safe = np.where(deterministic, 1.0, vol_sqrt_t)
    safe_sqrt_t = np.where(sqrt_t <= _TINY, 1.0, sqrt_t)

    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(s / k) + (r - q + 0.5 * v**2) * t) / safe
    d2 = d1 - safe
    pdf_d1 = norm.pdf(d1)
    df_q = np.exp(-q * t)
    df_r = np.exp(-r * t)

    gamma = np.where(deterministic, 0.0, df_q * pdf_d1 / (s * safe))
    vega = np.where(deterministic, 0.0, s * df_q * pdf_d1 * sqrt_t)
    decay = -s * df_q * pdf_d1 * v / (2.0 * safe_sqrt_t)

    # Deterministic limit: option is worth max(S e^-qT - K e^-rT, 0).
    itm_forward = (s * df_q > k * df_r).astype(float)
    if kind == "call":
        delta = df_q * norm.cdf(d1)
        theta = decay - r * k * df_r * norm.cdf(d2) + q * s * df_q * norm.cdf(d1)
        rho = k * t * df_r * norm.cdf(d2)
        det_delta = df_q * itm_forward
        det_theta = (q * s * df_q - r * k * df_r) * itm_forward
        det_rho = k * t * df_r * itm_forward
    else:
        otm = 1.0 - itm_forward
        delta = df_q * (norm.cdf(d1) - 1.0)
        theta = decay + r * k * df_r * norm.cdf(-d2) - q * s * df_q * norm.cdf(-d1)
        rho = -k * t * df_r * norm.cdf(-d2)
        det_delta = -df_q * otm
        det_theta = (r * k * df_r - q * s * df_q) * otm
        det_rho = -k * t * df_r * otm

    delta = np.where(deterministic, det_delta, delta)
    theta = np.where(deterministic, det_theta, theta)
    rho = np.where(deterministic, det_rho, rho)

    if not per_unit:
        vega = vega / 100.0
        rho = rho / 100.0
        theta = theta / DAYS_PER_YEAR

    return Greeks(*(scalar_or_array(x) for x in (delta, gamma, vega, theta, rho)))
