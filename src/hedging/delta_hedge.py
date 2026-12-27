"""Discrete delta-hedging simulator.

Two measures, kept separate on purpose
---------------------------------------
* **Pricing and hedge ratios** use Black-Scholes with the *implied* volatility
  and the risk-free rate (the risk-neutral world). This is what a trader
  quotes and how she computes delta.
* **The stock path** is simulated in the *real world*: GBM with an expected
  return ``mu`` and a *realised* volatility that may differ from implied.

For a continuously hedged option the drift mu does not affect the hedged P&L;
the realised-versus-implied volatility gap does:
``dP&L ~ 1/2 Gamma S^2 (sigma_implied^2 - sigma_realised^2) dt`` for a short
option. Discrete rebalancing adds noise that shrinks roughly as
1/sqrt(rebalances), and transaction costs subtract from the mean.

Accounting (short option example)
---------------------------------
t=0: receive premium C0, buy Delta0 shares, pay costs; the rest sits in a cash
account. Cash accrues interest at ``r`` (lend) or ``r + borrow_spread`` (when
negative). Dividends on shares held are credited at yield ``q``. At each
rebalance date trade to the new delta and pay ``cost_bps`` on traded notional.
At expiry pay the option payoff and sell the shares (also costed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.greeks.analytical import bs_greeks
from src.pricing.black_scholes import bs_price
from src.utils.validation import ValidationError, normalise_option_type, require_positive_int


@dataclass(frozen=True)
class HedgeConfig:
    spot: float = 100.0
    strike: float = 100.0
    maturity: float = 0.25
    rate: float = 0.05
    dividend_yield: float = 0.0
    implied_vol: float = 0.20     # used for pricing and delta
    realised_vol: float = 0.20    # used to simulate the stock
    real_world_drift: float = 0.08  # mu: expected return in the real world
    option_type: str = "call"
    position: str = "short"       # we sold the option and hedge it
    n_steps: int = 63             # simulation steps (63 ~ trading days in 3 months)
    rebalance_every: int = 1      # rebalance every k steps
    cost_bps: float = 0.0         # transaction cost, basis points of traded notional
    borrow_spread: float = 0.0    # extra rate paid on negative cash
    contracts: float = 1.0

    def validate(self) -> None:
        normalise_option_type(self.option_type)
        if self.position not in {"short", "long"}:
            raise ValidationError("position must be 'short' or 'long'")
        if min(self.spot, self.strike, self.maturity) <= 0:
            raise ValidationError("spot, strike and maturity must be positive")
        if not (0 < self.implied_vol <= 5 and 0 <= self.realised_vol <= 5):
            raise ValidationError("volatilities must be decimals in (0, 5]")
        require_positive_int("n_steps", self.n_steps, 1, 5_000)
        require_positive_int("rebalance_every", self.rebalance_every, 1, self.n_steps)
        if self.cost_bps < 0 or self.borrow_spread < 0:
            raise ValidationError("costs and spreads cannot be negative")


@dataclass
class HedgeResult:
    times: np.ndarray
    paths: np.ndarray            # (n_paths, n_steps + 1)
    hedged_pnl: np.ndarray       # final P&L per path
    unhedged_pnl: np.ndarray
    total_costs: np.ndarray
    n_rebalances: int
    premium: float
    path_detail: pd.DataFrame    # step-by-step ledger for path 0


def simulate_delta_hedge(cfg: HedgeConfig, n_paths: int = 1, seed: int | None = 1) -> HedgeResult:
    """Simulate the hedge on ``n_paths`` real-world paths (vectorised)."""
    cfg.validate()
    kind = normalise_option_type(cfg.option_type)
    n_paths = require_positive_int("n_paths", n_paths, 1, 200_000)
    sgn = -1.0 if cfg.position == "short" else 1.0  # sign of the option holding
    qty = cfg.contracts
    dt = cfg.maturity / cfg.n_steps
    times = np.linspace(0.0, cfg.maturity, cfg.n_steps + 1)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, cfg.n_steps))
    incr = (cfg.real_world_drift - cfg.dividend_yield - 0.5 * cfg.realised_vol**2) * dt \
        + cfg.realised_vol * np.sqrt(dt) * z
    paths = cfg.spot * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(incr, axis=1)], axis=1))

    def opt_value(s, t_left):
        return bs_price(s, cfg.strike, t_left, cfg.rate, cfg.implied_vol, cfg.dividend_yield, kind)

    def opt_delta(s, t_left):
        return bs_greeks(s, cfg.strike, t_left, cfg.rate, cfg.implied_vol, cfg.dividend_yield, kind).delta

    cost_rate = cfg.cost_bps / 1e4
    premium = float(opt_value(cfg.spot, cfg.maturity))
    s0 = paths[:, 0]
    shares = -sgn * qty * np.atleast_1d(opt_delta(s0, cfg.maturity)) * np.ones(n_paths)
    costs = cost_rate * np.abs(shares) * s0
    cash = -sgn * qty * premium - shares * s0 - costs  # short option: +premium
    total_costs = costs.copy()
    n_reb = 0
    delta0 = float(np.asarray(opt_delta(cfg.spot, cfg.maturity)))
    ledger = [dict(step=0, time=0.0, spot=s0[0], option_value=premium, delta=delta0,
                   shares=shares[0], trade=shares[0], cost=costs[0], cash=cash[0],
                   mtm_pnl=0.0)]

    for i in range(1, cfg.n_steps + 1):
        s = paths[:, i]
        rate_paid = np.where(cash >= 0, cfg.rate, cfg.rate + cfg.borrow_spread)
        cash = cash * np.exp(rate_paid * dt) + shares * paths[:, i - 1] * (np.exp(cfg.dividend_yield * dt) - 1.0)
        t_left = cfg.maturity - times[i]
        trade = np.zeros(n_paths)
        cost = np.zeros(n_paths)
        if i < cfg.n_steps and i % cfg.rebalance_every == 0:
            new_shares = -sgn * qty * np.asarray(opt_delta(s, t_left))
            trade = new_shares - shares
            cost = cost_rate * np.abs(trade) * s
            cash = cash - trade * s - cost
            shares = new_shares
            total_costs += cost
            n_reb += 1
        value_now = np.asarray(opt_value(s, max(t_left, 0.0)))
        mtm = cash + shares * s + sgn * qty * value_now
        ledger.append(dict(step=i, time=times[i], spot=s[0], option_value=float(value_now.flat[0]),
                           delta=float(np.asarray(opt_delta(s[0], max(t_left, 0.0)))),
                           shares=shares[0], trade=trade[0], cost=cost[0], cash=cash[0], mtm_pnl=mtm[0]))

    s_t = paths[:, -1]
    payoff = np.maximum(s_t - cfg.strike, 0) if kind == "call" else np.maximum(cfg.strike - s_t, 0)
    close_cost = cost_rate * np.abs(shares) * s_t
    total_costs += close_cost
    hedged = cash + shares * s_t - close_cost + sgn * qty * payoff
    unhedged = -sgn * qty * premium * np.exp(cfg.rate * cfg.maturity) + sgn * qty * payoff
    ledger[-1]["mtm_pnl"] = hedged[0]
    ledger[-1]["cost"] = ledger[-1]["cost"] + close_cost[0]
    detail = pd.DataFrame(ledger)
    detail["unhedged_pnl"] = -sgn * qty * premium * np.exp(cfg.rate * detail["time"]) + sgn * qty * detail["option_value"]
    return HedgeResult(times, paths, hedged, unhedged, total_costs, n_reb, premium, detail)


def rebalancing_study(cfg: HedgeConfig, frequencies, n_paths: int = 2000, seed: int = 3) -> pd.DataFrame:
    """Mean and std of hedged P&L for several rebalancing intervals (same paths)."""
    rows = []
    for k in frequencies:
        res = simulate_delta_hedge(HedgeConfig(**{**cfg.__dict__, "rebalance_every": int(k)}), n_paths, seed)
        rows.append({"Rebalance every (steps)": int(k), "Rebalances": res.n_rebalances,
                     "Mean hedged P&L": res.hedged_pnl.mean(), "Std hedged P&L": res.hedged_pnl.std(ddof=1),
                     "Mean unhedged P&L": res.unhedged_pnl.mean(), "Std unhedged P&L": res.unhedged_pnl.std(ddof=1),
                     "Mean costs": res.total_costs.mean()})
    return pd.DataFrame(rows)
