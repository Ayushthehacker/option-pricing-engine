"""Market data: yfinance (live), CSV upload, or clearly labelled synthetic data.

Every loader returns a :class:`MarketData` whose ``source`` and
``is_synthetic`` fields travel with the data into the UI, so synthetic prices
can never be shown as real ones.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.validation import ValidationError

logger = logging.getLogger(__name__)
TRADING_DAYS = 252
SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "sample_data" / "synthetic_prices.csv"
_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^=]{1,15}$")


@dataclass
class MarketData:
    """Cleaned daily price history plus provenance."""

    prices: pd.DataFrame  # index: DatetimeIndex, columns include "Close"
    source: str
    is_synthetic: bool
    ticker: str
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def close(self) -> pd.Series:
        return self.prices["Close"]

    @property
    def last_price(self) -> float:
        return float(self.close.iloc[-1])


def clean_price_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Sort, de-duplicate, coerce to numbers and drop bad rows; report what changed."""
    warnings: list[str] = []
    df = df.copy()
    df.columns = [str(c).strip().title() if str(c).lower() != "adj close" else "Adj Close" for c in df.columns]
    if "Close" not in df.columns:
        if "Adj Close" in df.columns:
            df["Close"] = df["Adj Close"]
            warnings.append("No 'Close' column; used 'Adj Close'.")
        else:
            raise ValidationError("price data needs a 'Close' (or 'Adj Close') column")
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    n0 = len(df)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < n0:
        warnings.append(f"Removed {n0 - len(df)} duplicate dates.")
    bad = df["Close"].isna() | (df["Close"] <= 0)
    if bad.any():
        warnings.append(f"Dropped {int(bad.sum())} rows with missing or non-positive closes.")
        df = df[~bad]
    if len(df) < 2:
        raise ValidationError("fewer than 2 valid price rows after cleaning")
    return df, warnings


def parse_price_csv(file_or_bytes, ticker: str = "UPLOADED") -> MarketData:
    """Read a CSV with a date column and a Close column."""
    raw = file_or_bytes.read() if hasattr(file_or_bytes, "read") else file_or_bytes
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig", errors="replace")
    try:
        df = pd.read_csv(io.StringIO(raw))
    except Exception as exc:  # pandas raises several types
        raise ValidationError(f"could not read CSV: {exc}") from exc
    if df.empty:
        raise ValidationError("the CSV is empty")
    date_cols = [c for c in df.columns if str(c).strip().lower() in {"date", "datetime", "timestamp", "time"}]
    if not date_cols:
        raise ValidationError("CSV needs a 'Date' column")
    df[date_cols[0]] = pd.to_datetime(df[date_cols[0]], errors="coerce")
    n_bad_dates = int(df[date_cols[0]].isna().sum())
    df = df.dropna(subset=[date_cols[0]]).set_index(date_cols[0])
    df.index.name = "Date"
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df.drop(columns=[c for c in ["Is_Synthetic", "Is Synthetic", "is_synthetic"] if c in df.columns])
    clean, warnings = clean_price_frame(df)
    if n_bad_dates:
        warnings.insert(0, f"Dropped {n_bad_dates} rows with unreadable dates.")
    synthetic = "synthetic" in raw[:2000].lower()
    if synthetic:
        warnings.append("This file is marked synthetic.")
    return MarketData(clean, "Uploaded CSV" + (" (synthetic)" if synthetic else ""), synthetic, ticker, warnings)


def synthetic_prices(n_days: int = 756, spot: float = 100.0, mu: float = 0.07, sigma: float = 0.22,
                     seed: int = 2024, end: str = "2026-12-24") -> MarketData:
    """GBM-generated daily OHLC prices, labelled SYNTHETIC everywhere."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=n_days)
    sub = 16  # intraday sub-steps, so High/Low come from a simulated path
    dt = 1 / (TRADING_DAYS * sub)
    rets = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_days, sub))
    log_path = np.log(spot) + np.cumsum(rets.ravel()).reshape(n_days, sub)
    close = np.exp(log_path[:, -1])
    open_ = np.concatenate([[spot], close[:-1]])
    high = np.maximum(np.exp(log_path.max(axis=1)), open_)
    low = np.minimum(np.exp(log_path.min(axis=1)), open_)
    vol = rng.integers(800_000, 3_000_000, n_days)
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
                      index=pd.DatetimeIndex(dates, name="Date"))
    return MarketData(df, f"SYNTHETIC (GBM, mu={mu:.0%}, sigma={sigma:.0%}, seed={seed})", True, "SYNTH",
                      ["Synthetic data generated by DerivaQuant. Not real market prices."])


def load_sample_data() -> MarketData:
    """Bundled synthetic sample (falls back to regenerating it)."""
    if SAMPLE_FILE.exists():
        md = parse_price_csv(SAMPLE_FILE.read_bytes(), "SYNTH")
        md.source = "SYNTHETIC sample file (data/sample_data/synthetic_prices.csv)"
        md.is_synthetic = True
        return md
    return synthetic_prices()


def fetch_yfinance(ticker: str, period: str = "2y", timeout: float = 10.0) -> MarketData:
    """Download daily history from Yahoo Finance via yfinance.

    Raises :class:`ValidationError` for an invalid ticker format and
    ``ConnectionError`` when no data comes back (network blocked, unknown
    ticker, or Yahoo outage), so the UI can fall back explicitly.
    """
    ticker = (ticker or "").strip().upper()
    if not _TICKER_RE.match(ticker):
        raise ValidationError(f"{ticker!r} is not a valid ticker format")
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ConnectionError("yfinance is not installed") from exc
    try:
        df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False,
                         threads=False, timeout=timeout)
    except Exception as exc:  # yfinance raises many types on network failure
        logger.warning("yfinance download failed for %s: %s", ticker, exc)
        raise ConnectionError(f"download failed for {ticker}: {exc}") from exc
    if df is None or df.empty:
        raise ConnectionError(f"no data returned for {ticker} (unknown ticker, or Yahoo Finance unreachable)")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    clean, warnings = clean_price_frame(df)
    info: dict = {}
    try:
        fi = yf.Ticker(ticker).fast_info
        for key in ("currency", "exchange", "market_cap", "year_high", "year_low"):
            try:
                info[key] = fi[key]
            except Exception:
                pass
    except Exception:  # basic info is optional
        warnings.append("Basic company information unavailable.")
    return MarketData(clean, "Yahoo Finance via yfinance (live)", False, ticker, warnings, info)


def fetch_option_chain(ticker: str, max_expiries: int = 6) -> pd.DataFrame:
    """Live option chain (mid prices) for up to ``max_expiries`` expiries.

    Raises ``ConnectionError`` when unavailable. Rows with no bid/ask are
    dropped, never filled in.
    """
    import yfinance as yf

    try:
        tk = yf.Ticker(ticker)
        expiries = list(tk.options)[:max_expiries]
    except Exception as exc:
        raise ConnectionError(f"option chain unavailable for {ticker}: {exc}") from exc
    if not expiries:
        raise ConnectionError(f"no listed options found for {ticker}")
    frames = []
    for exp in expiries:
        try:
            chain = tk.option_chain(exp)
        except Exception:
            continue
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            d = df[["strike", "bid", "ask", "lastPrice", "volume", "openInterest"]].copy()
            d["type"], d["expiry"] = kind, pd.Timestamp(exp)
            frames.append(d)
    if not frames:
        raise ConnectionError(f"option chain empty for {ticker}")
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["bid"] > 0) & (out["ask"] > out["bid"])]
    out["mid"] = 0.5 * (out["bid"] + out["ask"])
    return out


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).dropna()


def historical_volatility(close: pd.Series, window: int | None = None) -> float | pd.Series:
    """Annualised close-to-close volatility (sample std of log returns x sqrt(252)).

    With ``window`` returns a rolling series; otherwise one number for the
    full sample.
    """
    r = log_returns(close)
    if window is None:
        if len(r) < 2:
            raise ValidationError("need at least 3 prices for volatility")
        return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return r.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def parkinson_volatility(prices: pd.DataFrame) -> float | None:
    """High-low range estimator (Parkinson 1980); None if no High/Low columns."""
    if not {"High", "Low"}.issubset(prices.columns):
        return None
    hl = np.log(prices["High"] / prices["Low"]).dropna()
    hl = hl[hl > 0]
    if len(hl) < 10:
        return None
    return float(np.sqrt((hl**2).mean() / (4 * np.log(2))) * np.sqrt(TRADING_DAYS))


def summary_statistics(md: MarketData) -> dict[str, float]:
    r = log_returns(md.close)
    return {
        "Last close": md.last_price,
        "Observations": float(len(md.close)),
        "Annualised return (log)": float(r.mean() * TRADING_DAYS),
        "Historical volatility": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "Skewness": float(r.skew()),
        "Excess kurtosis": float(r.kurt()),
        "Worst day": float(r.min()),
        "Best day": float(r.max()),
        "Max drawdown": float((md.close / md.close.cummax() - 1).min()),
    }
