"""Geometric Brownian Motion path generation.

Under a drift ``mu`` (``r - q`` for risk-neutral pricing, a real-world
expected return for risk or hedging studies) GBM has the exact solution::

    S_{t+dt} = S_t * exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z),   Z ~ N(0, 1)

so the simulation has no discretisation bias at any step size.
"""

from __future__ import annotations

import numpy as np

from src.utils.validation import ValidationError, require_positive_int


def standard_normals(rng: np.random.Generator, n_paths: int, n_steps: int, antithetic: bool) -> np.ndarray:
    """Draw an ``(n_paths, n_steps)`` matrix of N(0,1); antithetic pairs are stacked.

    With ``antithetic=True`` the first half of the rows are Z and the second
    half are -Z, so row ``i`` and row ``i + n_paths/2`` form a pair.
    """
    if antithetic:
        if n_paths % 2:
            raise ValidationError("n_paths must be even when antithetic variates are used")
        half = rng.standard_normal((n_paths // 2, n_steps))
        return np.vstack([half, -half])
    return rng.standard_normal((n_paths, n_steps))


def simulate_gbm_paths(
    spot: float,
    drift: float,
    volatility: float,
    maturity: float,
    n_paths: int,
    n_steps: int,
    seed: int | None = 42,
    antithetic: bool = False,
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """Return an ``(n_paths, n_steps + 1)`` array of prices, column 0 = spot.

    ``drift`` is the total expected return; the dividend yield is subtracted
    from it, so pass ``drift=r`` and ``dividend_yield=q`` for risk-neutral paths.
    """
    n_paths = require_positive_int("n_paths", n_paths, 1, 5_000_000)
    n_steps = require_positive_int("n_steps", n_steps, 1, 10_000)
    if spot <= 0 or maturity <= 0 or volatility < 0:
        raise ValidationError("spot and maturity must be positive and volatility non-negative")
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = standard_normals(rng, n_paths, n_steps, antithetic)
    increments = (drift - dividend_yield - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return spot * np.exp(log_paths)
