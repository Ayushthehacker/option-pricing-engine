"""Cox-Ross-Rubinstein (CRR) binomial tree for European and American options.

    dt = T/N,  u = e^{sigma sqrt(dt)},  d = 1/u,
    p  = (e^{(r-q) dt} - d) / (u - d)        (risk-neutral up probability)

Backward induction: V_i,j = e^{-r dt} [p V_{i+1,j+1} + (1-p) V_{i+1,j}];
American options take ``max(continuation, intrinsic)`` at every node.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.utils.validation import (
    ValidationError,
    normalise_exercise,
    normalise_option_type,
    require_positive_int,
    validate_market_inputs,
)

MAX_STEPS = 10_000
MAX_TREE_DISPLAY = 15


@dataclass
class BinomialTree:
    """Full tree for display (small N only). Row i holds nodes j = 0..i (j = up moves)."""

    stock: list[np.ndarray]
    value: list[np.ndarray]
    exercise: list[np.ndarray]
    price: float
    up: float
    down: float
    prob_up: float
    dt: float


def _crr_parameters(maturity: float, rate: float, volatility: float, dividend_yield: float, n_steps: int):
    dt = maturity / n_steps
    up = np.exp(volatility * np.sqrt(dt))
    down = 1.0 / up
    growth = np.exp((rate - dividend_yield) * dt)
    if up == down:
        raise ValidationError("volatility must be positive for a binomial tree")
    prob = (growth - down) / (up - down)
    if not 0.0 < prob < 1.0:
        raise ValidationError(
            f"risk-neutral probability {prob:.4f} is outside (0, 1): increase the number of steps "
            "or the volatility (the tree would admit arbitrage)"
        )
    return dt, up, down, prob


def binomial_price(spot, strike, maturity, rate, volatility, dividend_yield=0.0, option_type="call",
                   n_steps: int = 500, exercise: str = "european") -> float:
    """Price an option on an ``n_steps`` CRR tree (vectorised over nodes)."""
    kind = normalise_option_type(option_type)
    style = normalise_exercise(exercise)
    validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    n_steps = require_positive_int("n_steps", n_steps, 1, MAX_STEPS)
    if maturity == 0:
        return float(max(spot - strike, 0.0) if kind == "call" else max(strike - spot, 0.0))
    dt, up, down, prob = _crr_parameters(maturity, rate, volatility, dividend_yield, n_steps)
    disc = np.exp(-rate * dt)
    sign = 1.0 if kind == "call" else -1.0

    j = np.arange(n_steps + 1)
    stock = spot * up**j * down ** (n_steps - j)
    values = np.maximum(sign * (stock - strike), 0.0)
    for i in range(n_steps - 1, -1, -1):
        values = disc * (prob * values[1:] + (1.0 - prob) * values[:-1])
        if style == "american":
            stock = stock[:-1] * up  # node prices at step i: S u^j d^(i-j)
            values = np.maximum(values, sign * (stock - strike))
    return float(values[0])


def binomial_tree(spot, strike, maturity, rate, volatility, dividend_yield=0.0, option_type="call",
                  n_steps: int = 5, exercise: str = "american") -> BinomialTree:
    """Return every node of a small tree for visualisation (``n_steps <= 15``)."""
    kind = normalise_option_type(option_type)
    style = normalise_exercise(exercise)
    validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    n_steps = require_positive_int("n_steps", n_steps, 1, MAX_TREE_DISPLAY)
    if maturity <= 0:
        raise ValidationError("maturity must be positive to draw a tree")
    dt, up, down, prob = _crr_parameters(maturity, rate, volatility, dividend_yield, n_steps)
    disc = np.exp(-rate * dt)
    sign = 1.0 if kind == "call" else -1.0
    stock = [spot * up ** np.arange(i + 1) * down ** (i - np.arange(i + 1)) for i in range(n_steps + 1)]
    value: list[np.ndarray] = [np.empty(0)] * (n_steps + 1)
    exercise_flags: list[np.ndarray] = [np.zeros(0, bool)] * (n_steps + 1)
    value[n_steps] = np.maximum(sign * (stock[n_steps] - strike), 0.0)
    exercise_flags[n_steps] = value[n_steps] > 0
    for i in range(n_steps - 1, -1, -1):
        cont = disc * (prob * value[i + 1][1:] + (1 - prob) * value[i + 1][:-1])
        intrinsic = np.maximum(sign * (stock[i] - strike), 0.0)
        if style == "american":
            ex = (intrinsic > cont + 1e-12) & (intrinsic > 0)
            value[i] = np.where(ex, intrinsic, cont)
            exercise_flags[i] = ex
        else:
            value[i] = cont
            exercise_flags[i] = np.zeros(i + 1, bool)
    return BinomialTree(stock, value, exercise_flags, float(value[0][0]), up, down, prob, dt)


def early_exercise_boundary(spot, strike, maturity, rate, volatility, dividend_yield=0.0,
                            option_type="put", n_steps: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Critical stock price at each tree step for an American option.

    For a put: the highest node price at which immediate exercise is optimal.
    For a call: the lowest such price. NaN where exercise is never optimal.
    Returns ``(times, boundary)``.
    """
    kind = normalise_option_type(option_type)
    validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    n_steps = require_positive_int("n_steps", n_steps, 2, 3_000)
    dt, up, down, prob = _crr_parameters(maturity, rate, volatility, dividend_yield, n_steps)
    disc = np.exp(-rate * dt)
    sign = 1.0 if kind == "call" else -1.0
    j = np.arange(n_steps + 1)
    stock = spot * up**j * down ** (n_steps - j)
    values = np.maximum(sign * (stock - strike), 0.0)
    times = np.arange(n_steps) * dt
    boundary = np.full(n_steps, np.nan)
    for i in range(n_steps - 1, -1, -1):
        stock = stock[:-1] * up
        cont = disc * (prob * values[1:] + (1 - prob) * values[:-1])
        intrinsic = sign * (stock - strike)
        ex = (intrinsic > cont + 1e-12) & (intrinsic > 0)
        if ex.any():
            boundary[i] = stock[ex].max() if kind == "put" else stock[ex].min()
        values = np.maximum(cont, intrinsic)
    return times, boundary
