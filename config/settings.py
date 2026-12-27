"""Runtime settings, read from environment variables (see .env.example).

No secrets are needed: yfinance uses Yahoo's public endpoints.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    default_ticker: str = os.getenv("DQ_DEFAULT_TICKER", "AAPL")
    enable_live_data: bool = _bool("DQ_ENABLE_LIVE_DATA", True)
    request_timeout: int = _int("DQ_REQUEST_TIMEOUT", 10)
    max_mc_paths: int = _int("DQ_MAX_MC_PATHS", 500_000)
    default_seed: int = _int("DQ_DEFAULT_SEED", 42)
    log_level: str = os.getenv("DQ_LOG_LEVEL", "INFO").upper()


SETTINGS = Settings()


def configure_logging() -> None:
    logging.basicConfig(level=getattr(logging, SETTINGS.log_level, logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
