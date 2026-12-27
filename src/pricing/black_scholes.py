"""Black-Scholes-Merton pricing of European options with continuous dividend yield.

Notation (all rates continuously compounded, annualised decimals)::

    S  spot price            K  strike             T  years to expiry
    r  risk-free rate        q  dividend yield     sigma  volatility

    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)
    C  = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    P  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

Every function is vectorised: pass NumPy arrays to price a whole grid at once
(the charts rely on this). When ``sigma * sqrt(T)`` is zero (at expiry, or zero
volatility) the price is the deterministic limit
``max(S e^{-qT} - K e^{-rT}, 0)`` for a call, which equals intrinsic value at
``T = 0``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm

from src.utils.validation import (
    OptionType,
    normalise_option_type,
    scalar_or_array,
    validate_market_inputs,
)

_TINY = 1e-12


def d1_d2(spot, strike, maturity, rate, volatility, dividend_yield=0.0):
    """Return ``(d1, d2)``. Requires ``volatility * sqrt(maturity) > 0``."""
    s, k, t, r, v, q = validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    vol_sqrt_t = v * np.sqrt(t)
    if np.any(vol_sqrt_t <= _TINY):
        raise ValueError("d1/d2 are undefined when volatility or maturity is zero")
    d1 = (np.log(s / k) + (r - q + 0.5 * v**2) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return scalar_or_array(d1), scalar_or_array(d2)


def _price_arrays(s, k, t, r, v, q, option_type: OptionType) -> np.ndarray:
    """Vectorised core on validated arrays."""
    s, k, t, r, v, q = np.broadcast_arrays(s, k, t, r, v, q)
    disc_spot = s * np.exp(-q * t)
    disc_strike = k * np.exp(-r * t)
    vol_sqrt_t = v * np.sqrt(t)
    deterministic = vol_sqrt_t <= _TINY
    safe_vol = np.where(deterministic, 1.0, vol_sqrt_t)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(s / k) + (r - q + 0.5 * v**2) * t) / safe_vol
    d2 = d1 - safe_vol
    if option_type == "call":
        analytic = disc_spot * norm.cdf(d1) - disc_strike * norm.cdf(d2)
        limit = np.maximum(disc_spot - disc_strike, 0.0)
    else:
        analytic = disc_strike * norm.cdf(-d2) - disc_spot * norm.cdf(-d1)
        limit = np.maximum(disc_strike - disc_spot, 0.0)
    # Clip tiny negative values caused by floating-point cancellation deep OTM.
    return np.where(deterministic, limit, np.maximum(analytic, 0.0))


def bs_price(spot, strike, maturity, rate, volatility, dividend_yield=0.0, option_type: str = "call"):
    """Black-Scholes-Merton price of a European call or put.

    Returns a float for scalar inputs, otherwise a NumPy array.

    >>> round(bs_price(100, 100, 1.0, 0.05, 0.20, 0.0, "call"), 4)
    10.4506
    """
    kind = normalise_option_type(option_type)
    arrays = validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    return scalar_or_array(_price_arrays(*arrays, kind))


def intrinsic_value(spot, strike, option_type: str = "call"):
    """Payoff if exercised now: ``max(S-K, 0)`` or ``max(K-S, 0)``."""
    kind = normalise_option_type(option_type)
    s = np.asarray(spot, dtype=float)
    k = np.asarray(strike, dtype=float)
    value = np.maximum(s - k, 0.0) if kind == "call" else np.maximum(k - s, 0.0)
    return scalar_or_array(value)


def put_call_parity_gap(call_price, put_price, spot, strike, maturity, rate, dividend_yield=0.0):
    """Return ``C - P - (S e^{-qT} - K e^{-rT})``; zero when parity holds."""
    s, k, t, r, _, q = validate_market_inputs(spot, strike, maturity, rate, 0.0, dividend_yield)
    gap = np.asarray(call_price) - np.asarray(put_price) - (s * np.exp(-q * t) - k * np.exp(-r * t))
    return scalar_or_array(gap)


def option_bounds(spot, strike, maturity, rate, dividend_yield=0.0, option_type: str = "call"):
    """No-arbitrage bounds for a European option, model-free.

    Call: ``max(S e^{-qT} - K e^{-rT}, 0) <= C <= S e^{-qT}``
    Put:  ``max(K e^{-rT} - S e^{-qT}, 0) <= P <= K e^{-rT}``
    """
    kind = normalise_option_type(option_type)
    s, k, t, r, _, q = validate_market_inputs(spot, strike, maturity, rate, 0.0, dividend_yield)
    disc_spot = s * np.exp(-q * t)
    disc_strike = k * np.exp(-r * t)
    if kind == "call":
        return scalar_or_array(np.maximum(disc_spot - disc_strike, 0.0)), scalar_or_array(disc_spot)
    return scalar_or_array(np.maximum(disc_strike - disc_spot, 0.0)), scalar_or_array(disc_strike)


@dataclass(frozen=True)
class BSMReport:
    """Everything the Options Pricing page shows for one set of inputs."""

    call_price: float
    put_price: float
    d1: float | None
    d2: float | None
    call_intrinsic: float
    put_intrinsic: float
    call_time_value: float
    put_time_value: float
    parity_gap: float
    call_lower_bound: float
    call_upper_bound: float
    put_lower_bound: float
    put_upper_bound: float
    forward: float

    def as_dict(self) -> dict[str, float | None]:
        return asdict(self)


def bsm_report(spot: float, strike: float, maturity: float, rate: float, volatility: float,
               dividend_yield: float = 0.0) -> BSMReport:
    """Compute call, put, d1/d2, intrinsic/time value, parity gap and bounds."""
    call = float(bs_price(spot, strike, maturity, rate, volatility, dividend_yield, "call"))
    put = float(bs_price(spot, strike, maturity, rate, volatility, dividend_yield, "put"))
    try:
        d1, d2 = d1_d2(spot, strike, maturity, rate, volatility, dividend_yield)
    except ValueError:
        d1 = d2 = None
    call_iv = float(intrinsic_value(spot, strike, "call"))
    put_iv = float(intrinsic_value(spot, strike, "put"))
    c_lo, c_hi = option_bounds(spot, strike, maturity, rate, dividend_yield, "call")
    p_lo, p_hi = option_bounds(spot, strike, maturity, rate, dividend_yield, "put")
    return BSMReport(
        call_price=call,
        put_price=put,
        d1=None if d1 is None else float(d1),
        d2=None if d2 is None else float(d2),
        call_intrinsic=call_iv,
        put_intrinsic=put_iv,
        # Time value = price - intrinsic. It can be negative for deep ITM
        # European puts (and calls with high q): early exercise is not allowed.
        call_time_value=call - call_iv,
        put_time_value=put - put_iv,
        parity_gap=float(put_call_parity_gap(call, put, spot, strike, maturity, rate, dividend_yield)),
        call_lower_bound=float(c_lo),
        call_upper_bound=float(c_hi),
        put_lower_bound=float(p_lo),
        put_upper_bound=float(p_hi),
        forward=float(spot * np.exp((rate - dividend_yield) * maturity)),
    )
