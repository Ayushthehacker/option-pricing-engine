"""Portfolio of options (and shares) on a single underlying.

Assumptions
-----------
* One underlying, priced with Black-Scholes-Merton (European exercise).
* Each option position carries its own implied volatility; scenarios shift all
  implied vols by the same number of points (a parallel vol shift).
* Quantities are signed: positive = long, negative = short. ``multiplier``
  converts per-share values to contract values (e.g. lot size).
* Greeks follow the units in :mod:`src.greeks.analytical` (vega and rho per 1
  percentage point, theta per calendar day) multiplied by quantity x multiplier.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.greeks.analytical import bs_greeks
from src.pricing.black_scholes import bs_price
from src.utils.validation import ValidationError

INSTRUMENTS = ("call", "put", "stock")


@dataclass
class Position:
    """One line of the portfolio."""

    instrument: str  # "call", "put" or "stock"
    quantity: float  # signed: + long, - short
    strike: float = 100.0
    maturity: float = 0.5  # years
    implied_vol: float = 0.20
    multiplier: float = 1.0
    label: str = ""

    def validate(self) -> None:
        if self.instrument not in INSTRUMENTS:
            raise ValidationError(f"instrument must be one of {INSTRUMENTS}, got {self.instrument!r}")
        if not np.isfinite(self.quantity):
            raise ValidationError("quantity must be finite")
        if self.multiplier <= 0:
            raise ValidationError("multiplier must be positive")
        if self.instrument != "stock":
            if self.strike <= 0 or self.maturity < 0 or not 0 <= self.implied_vol <= 5:
                raise ValidationError(
                    f"invalid option position {self.label or self.instrument}: strike > 0, maturity >= 0 "
                    "and 0 <= implied vol <= 5 required"
                )


@dataclass(frozen=True)
class MarketState:
    """Spot, rates and the time shift used by a revaluation."""

    spot: float
    rate: float
    dividend_yield: float = 0.0


def position_value(pos: Position, mkt: MarketState, spot=None, vol_shift=0.0, rate_shift=0.0,
                   time_elapsed=0.0):
    """Value of one position; ``spot`` may be an array for scenario grids.

    ``time_elapsed`` (years) shortens the option's remaining life; an option
    that would expire inside the horizon is valued at intrinsic.
    """
    s = mkt.spot if spot is None else spot
    scale = pos.quantity * pos.multiplier
    if pos.instrument == "stock":
        return scale * np.asarray(s, dtype=float)
    t = max(pos.maturity - time_elapsed, 0.0)
    vol = max(pos.implied_vol + vol_shift, 1e-4)
    return scale * bs_price(s, pos.strike, t, mkt.rate + rate_shift, vol, mkt.dividend_yield, pos.instrument)


def portfolio_value(positions: list[Position], mkt: MarketState, **shifts):
    """Sum of position values (vectorised over ``spot`` if an array is passed)."""
    return sum(position_value(p, mkt, **shifts) for p in positions)


def position_table(positions: list[Position], mkt: MarketState) -> pd.DataFrame:
    """One row per position with value and Greeks (already scaled by size)."""
    rows = []
    for p in positions:
        p.validate()
        scale = p.quantity * p.multiplier
        if p.instrument == "stock":
            g = dict(delta=1.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)
            unit_price = mkt.spot
        else:
            g = bs_greeks(mkt.spot, p.strike, p.maturity, mkt.rate, p.implied_vol, mkt.dividend_yield,
                          p.instrument).as_dict()
            unit_price = bs_price(mkt.spot, p.strike, p.maturity, mkt.rate, p.implied_vol,
                                  mkt.dividend_yield, p.instrument)
        rows.append({
            "Position": p.label or f"{'Long' if p.quantity >= 0 else 'Short'} {abs(p.quantity):g} {p.instrument}",
            "Instrument": p.instrument,
            "Quantity": p.quantity,
            "Strike": None if p.instrument == "stock" else p.strike,
            "Maturity (y)": None if p.instrument == "stock" else p.maturity,
            "Implied vol": None if p.instrument == "stock" else p.implied_vol,
            "Unit price": float(unit_price),
            "Market value": float(scale * unit_price),
            **{k.capitalize(): float(scale * v) for k, v in g.items()},
        })
    return pd.DataFrame(rows)


def aggregate_greeks(positions: list[Position], mkt: MarketState) -> dict[str, float]:
    """Portfolio market value and Greeks: the sum over positions."""
    table = position_table(positions, mkt)
    cols = ["Market value", "Delta", "Gamma", "Vega", "Theta", "Rho"]
    return {c: float(table[c].sum()) if len(table) else 0.0 for c in cols}


def scenario_grid(positions: list[Position], mkt: MarketState, spot_shocks, vol_shocks,
                  time_elapsed: float = 0.0) -> pd.DataFrame:
    """Full-revaluation P&L for every (spot shock, vol shock) pair.

    Rows are vol shifts in volatility points (e.g. +5 = +0.05), columns are
    relative spot moves (e.g. -0.10 = -10%).
    """
    base = portfolio_value(positions, mkt)
    spot_shocks = np.asarray(spot_shocks, dtype=float)
    grid = {}
    for dv in vol_shocks:
        values = portfolio_value(positions, mkt, spot=mkt.spot * (1 + spot_shocks), vol_shift=dv / 100.0,
                                 time_elapsed=time_elapsed)
        grid[dv] = np.asarray(values, dtype=float) - base
    df = pd.DataFrame(grid, index=spot_shocks).T
    df.index.name = "Vol shift (pts)"
    df.columns.name = "Spot move"
    return df


@dataclass(frozen=True)
class StressScenario:
    name: str
    spot_move: float  # relative, -0.2 = -20%
    vol_shift_pts: float = 0.0
    rate_shift_bp: float = 0.0
    days_elapsed: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_STRESSES = [
    StressScenario("Crash: spot -20%, vol +15 pts", -0.20, 15.0),
    StressScenario("Sell-off: spot -10%, vol +8 pts", -0.10, 8.0),
    StressScenario("Rally: spot +10%, vol -4 pts", 0.10, -4.0),
    StressScenario("Melt-up: spot +20%, vol +5 pts", 0.20, 5.0),
    StressScenario("Vol crush: vol -8 pts", 0.0, -8.0),
    StressScenario("Rates +100 bp", 0.0, 0.0, 100.0),
    StressScenario("One week passes, nothing moves", 0.0, 0.0, 0.0, 7.0),
]


def run_stress_tests(positions: list[Position], mkt: MarketState,
                     scenarios: list[StressScenario] | None = None) -> pd.DataFrame:
    """Full revaluation under each named scenario."""
    scenarios = scenarios or DEFAULT_STRESSES
    base = float(portfolio_value(positions, mkt))
    rows = []
    for sc in scenarios:
        value = float(portfolio_value(positions, mkt, spot=mkt.spot * (1 + sc.spot_move),
                                      vol_shift=sc.vol_shift_pts / 100.0, rate_shift=sc.rate_shift_bp / 1e4,
                                      time_elapsed=sc.days_elapsed / 365.0))
        rows.append({"Scenario": sc.name, "Spot move": sc.spot_move, "Vol shift (pts)": sc.vol_shift_pts,
                     "Rate shift (bp)": sc.rate_shift_bp, "Days elapsed": sc.days_elapsed,
                     "Portfolio value": value, "P&L": value - base})
    return pd.DataFrame(rows)


def example_portfolio() -> list[Position]:
    """Demo book: a short put spread, a long call and a delta hedge."""
    return [
        Position("call", 10, 105, 0.5, 0.22, label="Long 10 x 105C 6M"),
        Position("put", -15, 95, 0.25, 0.26, label="Short 15 x 95P 3M"),
        Position("put", 15, 90, 0.25, 0.28, label="Long 15 x 90P 3M"),
        Position("stock", -3, label="Short 3 shares (hedge)"),
    ]
