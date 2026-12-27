"""Finite-difference Greeks for any pricer.

Used to (a) validate the analytical Greeks and (b) give Greeks for models
without closed forms, such as American options on the binomial tree.

Central differences are used throughout. Bump sizes are relative to the input
so the same code works for a 10-rupee stock and a 10,000-point index.
Output follows the same units as :mod:`src.greeks.analytical`.
"""

from __future__ import annotations

from typing import Callable

from src.greeks.analytical import DAYS_PER_YEAR, Greeks

Pricer = Callable[..., float]


def finite_difference_greeks(
    pricer: Pricer,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    per_unit: bool = False,
    spot_bump: float = 1e-3,
    vol_bump: float = 1e-4,
    rate_bump: float = 1e-4,
    time_bump: float = 1.0 / DAYS_PER_YEAR,
    **pricer_kwargs,
) -> Greeks:
    """Estimate Greeks by bump-and-reprice.

    ``pricer`` must accept ``(spot, strike, maturity, rate, volatility,
    dividend_yield, option_type, **pricer_kwargs)`` and return a float.

    * Delta, gamma: central differences with ``h = spot_bump * spot``.
    * Vega, rho: central differences with absolute bumps.
    * Theta: ``-(V(T+h) - V(T-h)) / 2h``; one-sided when ``T < h``.
    """

    def price(s=spot, t=maturity, r=rate, v=volatility) -> float:
        return float(pricer(s, strike, t, r, v, dividend_yield, option_type, **pricer_kwargs))

    h_s = spot_bump * spot
    base = price()
    up, down = price(s=spot + h_s), price(s=spot - h_s)
    delta = (up - down) / (2 * h_s)
    gamma = (up - 2 * base + down) / h_s**2

    h_v = min(vol_bump, volatility) if volatility > 0 else vol_bump
    if volatility - h_v > 0:
        vega = (price(v=volatility + h_v) - price(v=volatility - h_v)) / (2 * h_v)
    else:
        vega = (price(v=volatility + h_v) - base) / h_v

    rho = (price(r=rate + rate_bump) - price(r=rate - rate_bump)) / (2 * rate_bump)

    if maturity > time_bump:
        theta = -(price(t=maturity + time_bump) - price(t=maturity - time_bump)) / (2 * time_bump)
    elif maturity > 0:
        theta = -(base - price(t=0.0)) / maturity
    else:
        theta = 0.0

    if not per_unit:
        vega /= 100.0
        rho /= 100.0
        theta /= DAYS_PER_YEAR
    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
