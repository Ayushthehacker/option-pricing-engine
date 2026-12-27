import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Benchmark from the project brief: S=100, K=100, r=5%, q=0, sigma=20%, T=1.
BENCH = dict(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20, dividend_yield=0.0)


@pytest.fixture
def bench():
    return dict(BENCH)
