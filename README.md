# ◆ DerivaQuant

**Options pricing & quantitative risk analytics engine.** A Python library and a ten-page Streamlit application
that prices European and American options with four independent numerical methods, validates its Greeks, inverts
prices to implied volatility, and measures portfolio risk with scenarios, stress tests, VaR and Expected Shortfall.

![Overview dashboard](docs/screenshots/01_overview.png)

## Why this project

Option pricing looks like one formula, but trustworthy numbers need much more: edge cases where formulas break
(expiry, zero volatility), estimators that come with sampling error, discretisation that converges at known rates,
market prices that admit no implied volatility, and a clear line between **risk-neutral pricing** and **real-world
risk**. DerivaQuant implements each piece, cross-checks it against an independent method, and reports uncertainty
instead of hiding it.

**Benchmark** (S = 100, K = 100, r = 5%, q = 0, σ = 20%, T = 1): call **10.450584**, put **5.573526**
(reference 10.4506 / 5.5735). **155 automated tests pass** on Python 3.11 and 3.13.

## Features

| Page | What it does |
|---|---|
| **Overview** | Live snapshot of the current inputs and a benchmark validation table re-run when the app starts |
| **Options Pricing** | Black-Scholes-Merton with dividend yield; d1/d2, intrinsic and time value, put-call parity, no-arbitrage bounds, American comparison; payoff/P&L diagram and value vs spot, volatility and time |
| **Model Comparison** | BSM vs CRR binomial vs Monte Carlo vs Crank-Nicolson PDE: prices, measured run times, errors, convergence charts, assumptions; European and American |
| **Monte Carlo Lab** | GBM paths, terminal distribution vs lognormal density, confidence intervals, running convergence, antithetic and control variates, seeds, arithmetic Asian options (experimental), pathwise and common-random-number Greeks |
| **Greeks Analysis** | Delta, gamma, vega, theta, rho with stated units; analytical vs finite-difference validation; profiles vs spot, vol, time and rate; American Greeks from the tree |
| **Implied Volatility** | Brent's-method solver with convergence status and arbitrage checks (never invents a value); smile, skew term structure and 3-D surface from a live option chain or Heston-generated synthetic prices |
| **Portfolio Risk** | Editable multi-position book (long/short calls, puts, stock); aggregated Greeks; spot × vol scenario heatmap; delta and delta-gamma vs full revaluation; stress tests; parametric, historical and Monte Carlo VaR and ES |
| **Delta Hedging** | Real-world GBM paths with separate implied and realised vol and drift; rebalancing frequency, transaction costs, financing spread; step-by-step ledger; hedged vs unhedged P&L distributions; error vs frequency |
| **Market Data Explorer** | yfinance download, CSV upload, or clearly labelled synthetic data; candlesticks, rolling volatility, Parkinson volatility, return distribution; push spot and vol to the sidebar |
| **Methodology** | All documentation rendered in the app |

Every table can be downloaded as CSV, every input has a tooltip, and validation errors appear as messages instead of
tracebacks.

## Technology stack

Python 3.11+ · NumPy · SciPy · pandas · Streamlit · Plotly · Matplotlib (report figures) · yfinance · pytest ·
GitHub Actions · Docker · Streamlit Community Cloud.

## Installation

```bash
git clone https://github.com/Ayushthehacker/option-pricing-engine.git
cd option-pricing-engine
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

```bash
streamlit run app.py             # opens http://localhost:8501
pytest                           # 155 tests, about 20 seconds
python scripts/generate_report_results.py   # regenerate docs/validation_results.md and figures
```

Screenshots (optional): `pip install -r requirements-dev.txt && playwright install chromium`, start the app, then
`python scripts/take_screenshots.py`.

### Docker

```bash
docker build -t derivaquant .
docker run -p 8501:8501 --env-file .env.example derivaquant
```

### Configuration

Copy `.env.example` to `.env` and adjust if needed. No API keys or secrets are required.

| Variable | Default | Meaning |
|---|---|---|
| `DQ_DEFAULT_TICKER` | `AAPL` | Default ticker on the data and IV pages |
| `DQ_ENABLE_LIVE_DATA` | `true` | Open the Market Data page on Yahoo Finance (or the synthetic sample) |
| `DQ_REQUEST_TIMEOUT` | `10` | Seconds for Yahoo Finance requests |
| `DQ_MAX_MC_PATHS` | `500000` | Cap on Monte Carlo paths in the UI |
| `DQ_DEFAULT_SEED` | `42` | Default random seed |
| `DQ_LOG_LEVEL` | `INFO` | Logging level |

## Screenshots

| | |
|---|---|
| ![Options pricing](docs/screenshots/02_options_pricing.png) | ![Model comparison](docs/screenshots/03_model_comparison.png) |
| ![Monte Carlo lab](docs/screenshots/04_monte_carlo_lab.png) | ![Greeks](docs/screenshots/05_greeks_analysis.png) |
| ![Volatility surface](docs/screenshots/06b_volatility_surface.png) | ![Portfolio risk](docs/screenshots/07_portfolio_risk.png) |
| ![VaR and ES](docs/screenshots/07b_var_expected_shortfall.png) | ![Delta hedging](docs/screenshots/08_delta_hedging.png) |

All screenshots are in [`docs/screenshots/`](docs/screenshots/). They were captured from the running app in headless
Chrome. The market data and volatility-surface screenshots show **synthetic** data, because Yahoo Finance could not
be reached from the build environment.

## Project architecture

```
app.py                 entry point: theme, shared sidebar inputs, navigation
config/settings.py     environment-variable settings
src/                   quantitative library (no UI code)
  pricing/             black_scholes, binomial, finite_difference (Crank-Nicolson), heston
  greeks/              analytical, numerical (finite differences for any pricer)
  volatility/          implied_vol (Brent), surface (smile / skew / surface)
  simulation/          gbm, monte_carlo (variance reduction, MC Greeks, Asian)
  risk/                portfolio (Greeks, scenarios, stress), var (VaR / ES)
  hedging/             delta_hedge
  market_data/         loader (yfinance, CSV, synthetic, volatility estimators)
  utils/               validation, ui (Streamlit helpers)
views/                 one Streamlit page per feature
tests/                 155 pytest tests (engines + headless UI)
scripts/               report generator, screenshot tool
docs/                  methodology, formulas, architecture, report, figures, screenshots
```

Pages live in `views/`, not `pages/`. Streamlit treats a `pages/` folder as its legacy multipage app, which bypasses
`app.py` when a page URL is opened directly. Details in [docs/architecture.md](docs/architecture.md).

## Documentation

* [Methodology](docs/methodology.md): assumptions, limitations, numerical methods, data sources, validation, risk methodology
* [Formulas](docs/formulas.md): every formula implemented, with units
* [Architecture](docs/architecture.md): modules, data flow, design decisions
* [Technical report](docs/technical_report.md): implementation and measured results
* [Validation results](docs/validation_results.md): generated output of the report script

## Example use cases

* **Quick demo:** show the benchmark passing live on the Overview page, then explain why the American put is worth
  more than the European one, using the exercise boundary.
* **Learning:** see the 1/√N Monte Carlo law, the O(1/N) binomial oscillation and the O(1/N²) Crank-Nicolson
  convergence on log-log charts.
* **Risk intuition:** build a short straddle and compare delta-normal VaR with full-revaluation VaR.
* **Hedging intuition:** set realised vol above implied and watch a short-gamma hedger lose money regardless of drift.

## Limitations

* Core models assume constant volatility. Heston (experimental) generates synthetic smiles but is not calibrated.
* No Monte Carlo method for American options. American PDE pricing uses projection rather than PSOR.
* The portfolio has a single underlying with parallel implied-vol shifts. Dividends are a continuous yield and the
  rate curve is flat.
* VaR is not backtested.
* Live data relies on Yahoo Finance's unofficial API via yfinance and can fail or be rate-limited. It could not be
  tested end to end from the build environment (Yahoo was blocked); the fallback paths were tested.
* The Docker image was written but not built in the build environment (no Docker daemon). CI builds nothing but runs
  the tests and a start-up check.

## Future improvements

SVI or Heston calibration to live chains with no-arbitrage constraints · Dupire local volatility ·
Longstaff-Schwartz American Monte Carlo · PSOR · vanna, volga and charm · multi-asset portfolios with correlated
simulation · VaR backtesting (Kupiec, Christoffersen) · discrete dividends and a yield curve.

## Deployment

### Push to GitHub

```bash
git remote add origin https://github.com/Ayushthehacker/option-pricing-engine.git
git branch -M main
git push -u origin main
```

GitHub Actions (`.github/workflows/ci.yml`) then runs the tests on Python 3.11 and 3.12 and checks the app starts.

### Streamlit Community Cloud

1. Go to share.streamlit.io and sign in with GitHub.
2. Click **Create app**, choose the repository, branch `main` and main file `app.py`.
3. Under **Advanced settings** choose Python 3.11 or 3.12. Environment variables are optional (see the table above).
4. Click **Deploy**. Dependencies install from `requirements.txt`; the theme comes from `.streamlit/config.toml`.

Live Yahoo Finance data generally works from Streamlit Cloud, but Yahoo sometimes rate-limits shared cloud IPs. The
app then shows an error and the synthetic and CSV sources still work.

## Disclaimer

Educational software. Model outputs are estimates under stated assumptions, not investment advice. VaR and Expected
Shortfall are not guaranteed loss limits.
