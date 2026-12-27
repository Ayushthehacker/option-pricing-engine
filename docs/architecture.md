# Architecture

DerivaQuant separates a **pure-Python quantitative library** (`src/`) from a **thin Streamlit interface**
(`views/`). The library has no Streamlit imports, so every calculation can be tested, scripted or reused in a
notebook without the UI.

```
DerivaQuant/
├── app.py                     Streamlit entry point: page config, theme, sidebar inputs, navigation
├── config/settings.py         Environment-variable settings (no secrets)
├── src/                       Quantitative library (no UI code)
│   ├── utils/validation.py    Input checks shared by every engine (ValidationError)
│   ├── utils/ui.py            Streamlit helpers: CSS, Plotly template, KPI cards, sidebar, downloads
│   ├── pricing/
│   │   ├── black_scholes.py   BSM prices, d1/d2, parity, bounds, intrinsic/time value
│   │   ├── binomial.py        CRR European/American, tree for display, exercise boundary
│   │   ├── finite_difference.py  Crank-Nicolson PDE (European/American)
│   │   └── heston.py          Heston characteristic function, pricing, MC (experimental)
│   ├── greeks/
│   │   ├── analytical.py      Closed-form Greeks and unit conventions
│   │   └── numerical.py       Finite-difference Greeks for any pricer
│   ├── volatility/
│   │   ├── implied_vol.py     Brent's-method solver with arbitrage checks
│   │   └── surface.py         Smile/skew/surface from live chains or Heston prices
│   ├── simulation/
│   │   ├── gbm.py             Exact GBM paths, antithetic draws
│   │   └── monte_carlo.py     MC pricer, variance reduction, MC Greeks, Asian options
│   ├── risk/
│   │   ├── portfolio.py       Positions, aggregation, scenario grid, stress tests
│   │   └── var.py             Parametric, historical and Monte Carlo VaR / ES
│   ├── hedging/delta_hedge.py Discrete delta-hedging simulator
│   └── market_data/loader.py  yfinance, CSV parsing, synthetic data, volatility estimators
├── views/                     One file per Streamlit page (UI only)
├── tests/                     pytest suite (engines + headless UI)
├── scripts/                   Report generator, screenshot tool
├── data/sample_data/          Labelled synthetic price history
├── docs/                      This documentation, figures, screenshots
├── .streamlit/config.toml     Dark theme
├── Dockerfile, requirements*.txt, .github/workflows/ci.yml
```

## Dependency direction

```
views/*  ──▶  src/utils/ui  ──▶  streamlit, plotly
   │
   └──────▶  src/{pricing, greeks, volatility, simulation, risk, hedging, market_data}
                                   │
                                   └──▶  src/utils/validation  ──▶  numpy, scipy, pandas
```

* Lower layers never import higher ones. `risk` uses `pricing` and `greeks`; `volatility.surface` uses
  `pricing.heston` and `volatility.implied_vol`; `hedging` uses `pricing` and `greeks`.
* `greeks/numerical.py` accepts **any pricer with the standard signature** `(S, K, T, r, sigma, q, option_type, **kw)`.
  That is how the same code validates analytical Greeks and produces American Greeks from the binomial tree.

## Data flow for one interaction

1. The user changes an input in the sidebar. `app.py` re-runs: it initialises session state, applies the theme,
   draws the sidebar (`src/utils/ui.sidebar_inputs`) and calls `st.navigation(...).run()` for the current page.
2. The page reads the inputs with `ui.params()` (percent → decimal conversion happens in one place).
3. The page calls library functions inside `ui.guard(...)`, which turns `ValidationError` and `ValueError` into a
   readable message instead of a traceback.
4. Expensive results (Monte Carlo runs, Heston surfaces, convergence studies, benchmark checks) are memoised with
   `st.cache_data`, keyed on their inputs, so moving between tabs does not recompute them.
5. Results are drawn with Plotly using the shared `derivaquant` template, and every table offers a CSV download.

## Design decisions

| Decision | Reason |
|---|---|
| `views/` instead of `pages/` | Streamlit treats a folder named `pages/` as its legacy auto-discovered multipage app. When a browser opens a page URL directly, it bypasses `app.py`, so the sidebar, theme and shared inputs disappear. This was found during browser testing and fixed by renaming. |
| Vectorised NumPy engines | One call prices a whole grid of spots, vols or maturities for charts (e.g. 241 prices for a payoff chart). |
| `ValidationError` subclassing `ValueError` | Callers can catch one type; the UI shows the message. Invalid inputs fail fast and loudly. |
| Implied volatility returns a result object, not a float | It carries `converged`, `iterations`, `price_error` and a message, so a failure can never be mistaken for a number. |
| Monte Carlo returns standard errors and confidence intervals | A simulated price without its error is not a result. |
| Exact GBM discretisation | No time-step bias, so differences from BSM are pure sampling error, which makes the tests statistically meaningful. |
| Separate risk-neutral and real-world drifts in the API | `monte_carlo_price` has no drift argument (it is always $r$); `monte_carlo_var` and `HedgeConfig` take `real_world_drift`. |
| Synthetic data carries `is_synthetic` and `source` | Provenance travels with the data into every banner and file. |
| Settings via environment variables | Same image runs locally, in Docker and on Streamlit Cloud; nothing secret is stored. |

## Testing layers

* `tests/test_black_scholes.py`, `test_greeks.py`, `test_implied_vol.py`, `test_monte_carlo.py`,
  `test_binomial_fd_heston.py`, `test_risk_hedging_data.py`: engine correctness.
* `tests/test_app_pages.py`: runs every page with Streamlit's `AppTest` and exercises key controls.
* `scripts/take_screenshots.py`: opens every page in headless Chrome and fails if any page shows an exception.
* `.github/workflows/ci.yml`: runs the whole suite on Python 3.11 and 3.12 on every push.

## Extending the platform

* **New pricer:** add a function with the standard signature under `src/pricing/`; it automatically works with
  `finite_difference_greeks` and can be added to `views/model_comparison.py`.
* **New page:** add `views/new_page.py`, register it in the `PAGES` dict in `app.py`, and add its name to
  `PAGES` in `tests/test_app_pages.py` so it is smoke-tested.
