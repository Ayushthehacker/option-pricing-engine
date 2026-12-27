"""Implied volatility by Brent's method.

The solver never invents a number. If the market price is outside the
no-arbitrage bounds, or no volatility in the search range reproduces it, the
result has ``converged=False``, ``implied_vol=None`` and a message saying why.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from src.pricing.black_scholes import bs_price, option_bounds
from src.utils.validation import ValidationError, normalise_option_type, validate_market_inputs

VOL_LOWER = 1e-6
VOL_UPPER = 5.0


@dataclass(frozen=True)
class IVResult:
    """Outcome of one implied-volatility solve."""

    implied_vol: float | None
    converged: bool
    iterations: int
    price_error: float | None
    message: str


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    tol: float = 1e-10,
    max_iter: int = 200,
) -> IVResult:
    """Solve ``BS(sigma) = market_price`` for sigma on [1e-6, 5.0].

    The Black-Scholes price is strictly increasing in sigma (vega > 0), so a
    root exists and is unique whenever the price lies strictly between the
    no-arbitrage lower bound and the price at sigma = 500%.
    """
    kind = normalise_option_type(option_type)
    try:
        market_price = float(market_price)
    except (TypeError, ValueError) as exc:
        raise ValidationError("market_price must be numeric") from exc
    if not np.isfinite(market_price) or market_price <= 0:
        return IVResult(None, False, 0, None, "Market price must be a positive finite number.")
    validate_market_inputs(spot, strike, maturity, rate, 0.2, dividend_yield)
    if maturity <= 0:
        return IVResult(None, False, 0, None, "Implied volatility is undefined at expiry (T = 0).")

    lower, upper = option_bounds(spot, strike, maturity, rate, dividend_yield, kind)
    price_tol = 1e-12 * max(1.0, spot)
    if market_price <= lower + price_tol:
        return IVResult(None, False, 0, None,
                        f"Price {market_price:.6f} is at or below the no-arbitrage lower bound "
                        f"{lower:.6f}: no volatility reproduces it.")
    if market_price >= upper - price_tol:
        return IVResult(None, False, 0, None,
                        f"Price {market_price:.6f} is at or above the no-arbitrage upper bound "
                        f"{upper:.6f}: no volatility reproduces it.")

    def objective(sigma: float) -> float:
        return float(bs_price(spot, strike, maturity, rate, sigma, dividend_yield, kind)) - market_price

    f_low, f_high = objective(VOL_LOWER), objective(VOL_UPPER)
    if f_low > 0:
        return IVResult(None, False, 0, None,
                        "Price is below the model price at sigma = 0.0001%; implied volatility "
                        "would be essentially zero and is not reliably defined.")
    if f_high < 0:
        return IVResult(None, False, 0, None,
                        "Price is above the model price at sigma = 500%; outside the search range.")

    try:
        root, info = brentq(objective, VOL_LOWER, VOL_UPPER, xtol=tol, maxiter=max_iter, full_output=True)
    except (RuntimeError, ValueError) as exc:  # pragma: no cover - defensive
        return IVResult(None, False, 0, None, f"Root finder failed: {exc}")
    err = objective(root)
    if not info.converged:
        return IVResult(None, False, info.iterations, err, "Brent's method did not converge.")
    return IVResult(float(root), True, int(info.iterations), float(err), "Converged (Brent's method).")


def implied_vol_array(prices, spot, strikes, maturities, rate, dividend_yield=0.0, option_types="call") -> np.ndarray:
    """Solve many implied vols; failures come back as NaN (never filled in)."""
    prices = np.atleast_1d(np.asarray(prices, dtype=float))
    strikes = np.broadcast_to(np.asarray(strikes, dtype=float), prices.shape)
    maturities = np.broadcast_to(np.asarray(maturities, dtype=float), prices.shape)
    kinds = np.broadcast_to(np.asarray(option_types, dtype=object), prices.shape)
    out = np.full(prices.shape, np.nan)
    for idx in np.ndindex(prices.shape):
        res = implied_volatility(prices[idx], spot, strikes[idx], maturities[idx], rate,
                                 dividend_yield, str(kinds[idx]))
        if res.converged:
            out[idx] = res.implied_vol
    return out
