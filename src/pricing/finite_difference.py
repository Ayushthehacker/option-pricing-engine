"""Crank-Nicolson finite-difference solver for the Black-Scholes PDE.

Solved in log-price ``x = ln S`` and time-to-expiry ``tau``::

    V_tau = 1/2 sigma^2 V_xx + (r - q - sigma^2/2) V_x - r V

* Uniform grid in x spanning ln(S0) +/- ``width`` standard deviations, with
  S0 placed exactly on a node (no interpolation error at the quoted spot).
* Crank-Nicolson (theta = 1/2), second order in space and time.
* Rannacher start: the first ``rannacher_steps`` steps are fully implicit, which
  damps the oscillations Crank-Nicolson produces from the payoff kink.
* Dirichlet boundaries from the asymptotic option value.
* American options by projection: after each step V = max(V, intrinsic).
  Projection is simple and stable but only first-order accurate in time
  near the exercise boundary; PSOR would be the next refinement.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from src.utils.validation import (
    ValidationError,
    normalise_exercise,
    normalise_option_type,
    require_positive_int,
    validate_market_inputs,
)


def crank_nicolson_price(spot, strike, maturity, rate, volatility, dividend_yield=0.0, option_type="call",
                         exercise="european", n_space: int = 400, n_time: int = 400,
                         width: float = 5.0, rannacher_steps: int = 4) -> float:
    """Price a European or American option with Crank-Nicolson."""
    kind = normalise_option_type(option_type)
    style = normalise_exercise(exercise)
    validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    n_space = require_positive_int("n_space", n_space, 20, 5_000)
    n_time = require_positive_int("n_time", n_time, 5, 10_000)
    if maturity == 0:
        return float(max(spot - strike, 0.0) if kind == "call" else max(strike - spot, 0.0))
    if volatility <= 0:
        raise ValidationError("Crank-Nicolson needs positive volatility")

    sig2 = volatility**2
    nu = rate - dividend_yield - 0.5 * sig2
    half_width = width * volatility * np.sqrt(maturity) + abs(nu) * maturity
    # Make sure the strike is inside the grid even for far-from-spot strikes.
    half_width = max(half_width, abs(np.log(strike / spot)) + 2 * volatility * np.sqrt(maturity))
    if n_space % 2:
        n_space += 1
    x0 = np.log(spot)
    x = np.linspace(x0 - half_width, x0 + half_width, n_space + 1)  # spot at index n_space/2
    dx = x[1] - x[0]
    s = np.exp(x)
    dt = maturity / n_time
    sign = 1.0 if kind == "call" else -1.0
    payoff = np.maximum(sign * (s - strike), 0.0)
    v = payoff.copy()

    a = 0.5 * sig2 / dx**2 - nu / (2 * dx)   # coefficient on V_{j-1}
    b = -sig2 / dx**2 - rate                   # on V_j
    c = 0.5 * sig2 / dx**2 + nu / (2 * dx)   # on V_{j+1}
    m = n_space - 1  # interior nodes

    def boundary(tau: float) -> tuple[float, float]:
        if kind == "call":
            low = 0.0
            high = s[-1] * np.exp(-dividend_yield * tau) - strike * np.exp(-rate * tau)
            if style == "american":
                high = max(high, s[-1] - strike)
        else:
            low = strike * np.exp(-rate * tau) - s[0] * np.exp(-dividend_yield * tau)
            if style == "american":
                low = max(low, strike - s[0])
            high = 0.0
        return low, high

    def banded(theta: float) -> np.ndarray:
        ab = np.zeros((3, m))
        ab[0, 1:] = -theta * dt * c
        ab[1, :] = 1 - theta * dt * b
        ab[2, :-1] = -theta * dt * a
        return ab

    lhs = {1.0: banded(1.0), 0.5: banded(0.5)}
    tau = 0.0
    for step in range(n_time):
        theta = 1.0 if step < rannacher_steps else 0.5
        tau_new = tau + dt
        v_in = v[1:-1]
        rhs = v_in + (1 - theta) * dt * (a * v[:-2] + b * v_in + c * v[2:])
        # The explicit (old-time) boundary terms are already in the line above via
        # v[0] and v[-1]; add the implicit (new-time) boundary terms here.
        low_new, high_new = boundary(tau_new)
        rhs[0] += theta * dt * a * low_new
        rhs[-1] += theta * dt * c * high_new
        v_interior = solve_banded((1, 1), lhs[theta], rhs)
        v = np.concatenate([[low_new], v_interior, [high_new]])
        if style == "american":
            v = np.maximum(v, payoff)
        tau = tau_new
    return float(v[n_space // 2])
