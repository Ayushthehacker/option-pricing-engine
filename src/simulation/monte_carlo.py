"""Monte Carlo option pricing under risk-neutral GBM.

Features
--------
* European calls and puts, plus arithmetic-average Asian options (experimental).
* Antithetic variates and control variates (discounted terminal price for
  Europeans; the closed-form geometric Asian for Asians).
* Standard error and normal-approximation confidence interval for every run.
* Paths are simulated step by step, in chunks, so the configured number of
  time steps really is used. For European payoffs the exact GBM scheme makes
  the price independent of the step count; for Asian payoffs the step count
  sets the averaging dates.
* Reproducible: the same seed gives the same result.
* Monte Carlo Greeks: pathwise delta and vega, plus bump-and-reprice with and
  without common random numbers (CRN) to show the variance reduction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from src.simulation.gbm import standard_normals
from src.utils.validation import (
    ValidationError,
    normalise_option_type,
    require_positive_int,
    validate_market_inputs,
)

MAX_PATHS = 2_000_000
CHUNK_PATHS = 20_000


@dataclass
class MCResult:
    """Price estimate with its sampling uncertainty."""

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    n_steps: int
    method: str
    elapsed_seconds: float
    confidence: float
    control_beta: float | None = None
    terminal_sample: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    payoff_sample: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)


def geometric_asian_price(spot, strike, maturity, rate, volatility, dividend_yield, n_steps, option_type="call") -> float:
    """Closed form for a discretely monitored geometric-average Asian option.

    Averaging dates are t_i = i*T/n, i = 1..n. ln(G) is normal with
    mean ln S + (r - q - sigma^2/2) dt (n+1)/2 and
    variance sigma^2 dt (n+1)(2n+1)/(6n).
    """
    kind = normalise_option_type(option_type)
    n = n_steps
    dt = maturity / n
    mean = np.log(spot) + (rate - dividend_yield - 0.5 * volatility**2) * dt * (n + 1) / 2.0
    var = volatility**2 * dt * (n + 1) * (2 * n + 1) / (6.0 * n)
    sd = np.sqrt(var)
    d2 = (mean - np.log(strike)) / sd
    d1 = d2 + sd
    forward_g = np.exp(mean + 0.5 * var)
    disc = np.exp(-rate * maturity)
    if kind == "call":
        return float(disc * (forward_g * norm.cdf(d1) - strike * norm.cdf(d2)))
    return float(disc * (strike * norm.cdf(-d2) - forward_g * norm.cdf(-d1)))


def _payoff(prices: np.ndarray, strike: float, kind: str) -> np.ndarray:
    return np.maximum(prices - strike, 0.0) if kind == "call" else np.maximum(strike - prices, 0.0)


def monte_carlo_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    n_paths: int = 100_000,
    n_steps: int = 1,
    seed: int | None = 42,
    antithetic: bool = False,
    control_variate: bool = False,
    payoff_style: str = "european",
    confidence: float = 0.95,
    keep_sample: int = 20_000,
) -> MCResult:
    """Estimate an option price by simulation.

    The estimator is the sample mean of discounted payoffs. Its standard error
    is ``s / sqrt(m)`` where ``m`` is the number of independent observations
    (paths, or antithetic *pairs*).
    """
    kind = normalise_option_type(option_type)
    validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    if maturity <= 0:
        raise ValidationError("Monte Carlo needs maturity > 0")
    n_paths = require_positive_int("n_paths", n_paths, 2, MAX_PATHS)
    n_steps = require_positive_int("n_steps", n_steps, 1, 2_000)
    if antithetic and n_paths % 2:
        n_paths += 1
    if not 0.5 < confidence < 1.0:
        raise ValidationError("confidence must be between 0.5 and 1")
    style = payoff_style.lower()
    if style not in {"european", "asian"}:
        raise ValidationError("payoff_style must be 'european' or 'asian'")

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    drift = (rate - dividend_yield - 0.5 * volatility**2) * dt
    diffusion = volatility * np.sqrt(dt)
    disc = np.exp(-rate * maturity)

    ys, xs, terminals = [], [], []
    remaining = n_paths
    chunk = CHUNK_PATHS - CHUNK_PATHS % 2
    while remaining > 0:
        m = min(chunk, remaining)
        if antithetic and m % 2:
            m += 1
        z = standard_normals(rng, m, n_steps, antithetic)
        log_s = np.log(spot) + np.cumsum(drift + diffusion * z, axis=1)
        s_t = np.exp(log_s[:, -1])
        if style == "european":
            y = disc * _payoff(s_t, strike, kind)
            x = disc * s_t  # control: E[x] = S e^{-qT}
        else:
            arith = np.exp(log_s).mean(axis=1)
            geo = np.exp(log_s.mean(axis=1))
            y = disc * _payoff(arith, strike, kind)
            x = disc * _payoff(geo, strike, kind)
        if antithetic:  # average each pair -> independent observations
            h = m // 2
            y = 0.5 * (y[:h] + y[h:])
            x = 0.5 * (x[:h] + x[h:])
        ys.append(y)
        xs.append(x)
        if sum(len(t) for t in terminals) < keep_sample:
            terminals.append(s_t[: max(0, keep_sample - sum(len(t) for t in terminals))])
        remaining -= m

    y = np.concatenate(ys)
    beta = None
    if control_variate:
        x = np.concatenate(xs)
        if style == "european":
            expected_x = spot * np.exp(-dividend_yield * maturity)
        else:
            expected_x = geometric_asian_price(spot, strike, maturity, rate, volatility,
                                               dividend_yield, n_steps, kind)
        var_x = np.var(x, ddof=1)
        beta = float(np.cov(y, x, ddof=1)[0, 1] / var_x) if var_x > 0 else 0.0
        y = y - beta * (x - expected_x)

    m_obs = len(y)
    price = float(np.mean(y))
    se = float(np.std(y, ddof=1) / np.sqrt(m_obs))
    z_crit = float(norm.ppf(0.5 + confidence / 2.0))
    method = "+".join(
        ["Plain MC"] + (["Antithetic"] if antithetic else []) + (["Control variate"] if control_variate else [])
    )
    terminal_sample = np.concatenate(terminals) if terminals else np.empty(0)
    return MCResult(
        price=price,
        std_error=se,
        ci_low=price - z_crit * se,
        ci_high=price + z_crit * se,
        n_paths=n_paths,
        n_steps=n_steps,
        method=method,
        elapsed_seconds=time.perf_counter() - start,
        confidence=confidence,
        control_beta=beta,
        terminal_sample=terminal_sample,
        payoff_sample=_payoff(terminal_sample, strike, kind) * disc,
    )


def convergence_study(path_counts, **kwargs) -> list[MCResult]:
    """Run :func:`monte_carlo_price` for each path count with the same seed."""
    return [monte_carlo_price(n_paths=int(n), **kwargs) for n in path_counts]


@dataclass(frozen=True)
class MCGreeks:
    """Monte Carlo Greek estimates with standard errors (per-unit conventions)."""

    pathwise_delta: float
    pathwise_delta_se: float
    pathwise_vega: float
    pathwise_vega_se: float
    crn_delta: float
    crn_delta_se: float
    independent_delta: float
    independent_delta_se: float
    crn_gamma: float
    crn_gamma_se: float


def monte_carlo_greeks(spot, strike, maturity, rate, volatility, dividend_yield=0.0, option_type="call",
                       n_paths=100_000, seed=42, bump=0.01) -> MCGreeks:
    """European delta, vega and gamma by simulation.

    * Pathwise (IPA) estimators differentiate the discounted payoff along each path:
      delta = e^{-rT} 1{S_T>K} S_T/S0 (calls; puts use -1{S_T<K}),
      vega  = e^{-rT} 1{S_T>K} S_T (ln(S_T/S0) - (r - q + sigma^2/2)T) / sigma.
    * Bump-and-reprice with *common random numbers* reuses the same normals in
      the up and down revaluations, so their noise cancels. The *independent*
      version uses fresh normals for each revaluation and is far noisier.
    Vega is per 1.00 volatility (divide by 100 for per-point).
    """
    kind = normalise_option_type(option_type)
    validate_market_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    n_paths = require_positive_int("n_paths", n_paths, 100, MAX_PATHS)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    disc = np.exp(-rate * maturity)
    sqrt_t = np.sqrt(maturity)

    def terminal(s0: float, zz: np.ndarray) -> np.ndarray:
        return s0 * np.exp((rate - dividend_yield - 0.5 * volatility**2) * maturity + volatility * sqrt_t * zz)

    s_t = terminal(spot, z)
    sign = 1.0 if kind == "call" else -1.0
    in_money = (s_t > strike) if kind == "call" else (s_t < strike)
    pd = disc * sign * in_money * s_t / spot
    pv = disc * sign * in_money * s_t * (np.log(s_t / spot) - (rate - dividend_yield + 0.5 * volatility**2) * maturity) / volatility

    h = bump * spot
    up = disc * _payoff(terminal(spot + h, z), strike, kind)
    mid = disc * _payoff(s_t, strike, kind)
    dn = disc * _payoff(terminal(spot - h, z), strike, kind)
    crn_d = (up - dn) / (2 * h)
    crn_g = (up - 2 * mid + dn) / h**2
    z_up, z_dn = rng.standard_normal(n_paths), rng.standard_normal(n_paths)
    ind_d = (disc * _payoff(terminal(spot + h, z_up), strike, kind)
             - disc * _payoff(terminal(spot - h, z_dn), strike, kind)) / (2 * h)

    def mean_se(a: np.ndarray) -> tuple[float, float]:
        return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))

    return MCGreeks(*mean_se(pd), *mean_se(pv), *mean_se(crn_d), *mean_se(ind_d), *mean_se(crn_g))
