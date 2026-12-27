"""Input validation shared by every pricing engine.

All engines call :func:`validate_market_inputs` before doing any arithmetic so
that bad inputs fail loudly with a readable message instead of producing NaN
prices deep inside a chart.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]
ExerciseStyle = Literal["european", "american"]


class ValidationError(ValueError):
    """Raised when a user or programmatic input is outside its valid domain."""


def normalise_option_type(option_type: str) -> OptionType:
    """Return ``"call"`` or ``"put"``; accept common spellings (C, P, Call...)."""
    if not isinstance(option_type, str):
        raise ValidationError(f"option_type must be a string, got {type(option_type).__name__}")
    key = option_type.strip().lower()
    if key in {"call", "c"}:
        return "call"
    if key in {"put", "p"}:
        return "put"
    raise ValidationError(f"option_type must be 'call' or 'put', got {option_type!r}")


def normalise_exercise(exercise: str) -> ExerciseStyle:
    """Return ``"european"`` or ``"american"``."""
    key = str(exercise).strip().lower()
    if key in {"european", "eu", "e"}:
        return "european"
    if key in {"american", "am", "a"}:
        return "american"
    raise ValidationError(f"exercise must be 'european' or 'american', got {exercise!r}")


def _as_array(name: str, value: object) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric, got {value!r}") from exc
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must be finite (no NaN or infinity), got {value!r}")
    return arr


def validate_market_inputs(
    spot: object,
    strike: object,
    maturity: object,
    rate: object,
    volatility: object,
    dividend_yield: object = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate and convert the six Black-Scholes inputs to float arrays.

    Rules
    -----
    * spot > 0 and strike > 0
    * maturity >= 0 (years). ``0`` means the option is at expiry.
    * volatility >= 0 (annualised decimal, 0.20 = 20%). ``0`` is allowed and
      gives the deterministic (discounted intrinsic) limit.
    * rate and dividend_yield may be negative but must be finite and > -1.
    * volatility above 5.0 (500%) is rejected as almost certainly a unit error
      (e.g. 20 typed instead of 0.20).
    """
    s = _as_array("spot", spot)
    k = _as_array("strike", strike)
    t = _as_array("maturity", maturity)
    r = _as_array("rate", rate)
    v = _as_array("volatility", volatility)
    q = _as_array("dividend_yield", dividend_yield)

    if np.any(s <= 0):
        raise ValidationError("spot must be strictly positive")
    if np.any(k <= 0):
        raise ValidationError("strike must be strictly positive")
    if np.any(t < 0):
        raise ValidationError("maturity (years) cannot be negative")
    if np.any(v < 0):
        raise ValidationError("volatility cannot be negative")
    if np.any(v > 5.0):
        raise ValidationError(
            "volatility above 500% looks like a unit error: enter 0.20 for 20%"
        )
    if np.any(r <= -1) or np.any(r > 1):
        raise ValidationError("rate must be a decimal between -1 and 1 (0.05 = 5%)")
    if np.any(q <= -1) or np.any(q > 1):
        raise ValidationError("dividend_yield must be a decimal between -1 and 1")
    return s, k, t, r, v, q


def require_positive_int(name: str, value: object, minimum: int = 1, maximum: int | None = None) -> int:
    """Validate an integer parameter such as a step or path count."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        if isinstance(value, float) and float(value).is_integer():
            value = int(value)
        else:
            raise ValidationError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum:
        raise ValidationError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValidationError(f"{name} must be at most {maximum}, got {value}")
    return value


def scalar_or_array(arr: np.ndarray) -> float | np.ndarray:
    """Return a Python float for 0-d arrays, otherwise the array itself."""
    return float(arr) if np.ndim(arr) == 0 else arr
