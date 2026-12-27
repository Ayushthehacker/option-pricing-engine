"""Value at Risk and Expected Shortfall for an options portfolio.

Losses are reported as **positive numbers** (a VaR of 120 means a loss of 120).
VaR at confidence alpha over horizon h is the alpha-quantile of the loss
distribution; Expected Shortfall (CVaR) is the mean loss given that the loss is
at least VaR. Both are statistical estimates from a model or a sample of the
past; they are **not** a maximum possible loss.

Three methods
-------------
* **Parametric (delta-normal):** linearise the portfolio (loss ~ -Delta * dS),
  assume normal returns. Fast, but it ignores gamma and vega, which matters a
  lot for option books.
* **Historical simulation:** apply each past h-day log return of the
  underlying to today's spot, revalue in full, read off the empirical quantile.
  Uses the real return distribution, but assumes the past window is
  representative; overlapping h-day windows are not independent.
* **Monte Carlo:** draw h-day returns from GBM with a *real-world* drift (not
  the risk-neutral r - q) and full revaluation. Normal log returns by
  construction, so it misses fat tails unless calibrated to stress.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from src.risk.portfolio import MarketState, Position, aggregate_greeks, portfolio_value
from src.utils.validation import ValidationError, require_positive_int

TRADING_DAYS = 252


@dataclass(frozen=True)
class VaRResult:
    method: str
    confidence: float
    horizon_days: int
    var: float
    expected_shortfall: float
    n_scenarios: int
    note: str
    losses: np.ndarray | None = None


def _check(confidence: float, horizon_days: int) -> int:
    if not 0.5 < confidence < 1.0:
        raise ValidationError("confidence must be between 0.5 and 1 (e.g. 0.99)")
    return require_positive_int("horizon_days", horizon_days, 1, 252)


def empirical_var_es(losses: np.ndarray, confidence: float) -> tuple[float, float]:
    """VaR = alpha-quantile of losses; ES = mean of losses >= VaR."""
    losses = np.asarray(losses, dtype=float)
    if losses.size < 10:
        raise ValidationError("need at least 10 loss scenarios")
    var = float(np.quantile(losses, confidence))
    tail = losses[losses >= var]
    return var, float(tail.mean()) if tail.size else var


def parametric_var(positions: list[Position], mkt: MarketState, daily_vol: float,
                   confidence: float = 0.99, horizon_days: int = 1) -> VaRResult:
    """Delta-normal VaR. ``daily_vol`` is the std of daily log returns."""
    h = _check(confidence, horizon_days)
    delta = aggregate_greeks(positions, mkt)["Delta"]
    sigma_pnl = abs(delta) * mkt.spot * daily_vol * np.sqrt(h)
    z = norm.ppf(confidence)
    return VaRResult("Parametric (delta-normal)", confidence, h, float(z * sigma_pnl),
                     float(sigma_pnl * norm.pdf(z) / (1 - confidence)), 0,
                     "Linear in delta, normal returns, zero mean. Ignores gamma and vega.")


def historical_var(positions: list[Position], mkt: MarketState, log_returns,
                   confidence: float = 0.99, horizon_days: int = 1) -> VaRResult:
    """Historical simulation with full revaluation (options age by the horizon)."""
    h = _check(confidence, horizon_days)
    r = np.asarray(log_returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 30 + h:
        raise ValidationError("need at least 30 daily returns (plus the horizon) for historical VaR")
    h_returns = np.convolve(r, np.ones(h), mode="valid") if h > 1 else r  # overlapping h-day sums
    base = float(portfolio_value(positions, mkt))
    values = portfolio_value(positions, mkt, spot=mkt.spot * np.exp(h_returns), time_elapsed=h / 365.0)
    losses = base - np.asarray(values, dtype=float)
    var, es = empirical_var_es(losses, confidence)
    note = f"{r.size} daily returns" + (f"; {h_returns.size} overlapping {h}-day windows" if h > 1 else "")
    return VaRResult("Historical simulation", confidence, h, var, es, int(losses.size), note, losses)


def monte_carlo_var(positions: list[Position], mkt: MarketState, annual_vol: float,
                    real_world_drift: float = 0.0, confidence: float = 0.99, horizon_days: int = 1,
                    n_scenarios: int = 20_000, seed: int | None = 11) -> VaRResult:
    """GBM scenarios under a real-world drift, full revaluation."""
    h = _check(confidence, horizon_days)
    n = require_positive_int("n_scenarios", n_scenarios, 100, 1_000_000)
    if annual_vol <= 0:
        raise ValidationError("annual_vol must be positive")
    rng = np.random.default_rng(seed)
    dt = h / TRADING_DAYS
    rets = (real_world_drift - 0.5 * annual_vol**2) * dt + annual_vol * np.sqrt(dt) * rng.standard_normal(n)
    base = float(portfolio_value(positions, mkt))
    values = portfolio_value(positions, mkt, spot=mkt.spot * np.exp(rets), time_elapsed=h / 365.0)
    losses = base - np.asarray(values, dtype=float)
    var, es = empirical_var_es(losses, confidence)
    return VaRResult("Monte Carlo (GBM, full revaluation)", confidence, h, var, es, n,
                     f"Real-world drift {real_world_drift:.1%}, vol {annual_vol:.1%}; implied vols held fixed.",
                     losses)
