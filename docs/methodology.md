# Methodology

This document explains what DerivaQuant assumes, how each number is computed, where data comes from and how the
results were validated. Formulas are in [formulas.md](formulas.md); measured results are in
[validation_results.md](validation_results.md).

## 1. Financial assumptions

| Assumption | Where it is used | Why it matters |
|---|---|---|
| The underlying follows geometric Brownian motion with constant volatility | BSM, binomial, Monte Carlo, PDE, hedging paths | Real markets show volatility smiles, jumps and fat tails. All four "core" models share this assumption, so their agreement validates the numerics, not the model. |
| Constant, continuously compounded risk-free rate $r$ and dividend yield $q$ | All pricing | Real rates have a term structure; dividends are discrete cash amounts. |
| Frictionless, continuous trading, no arbitrage, unlimited borrowing at $r$ | Pricing theory | The hedging simulator relaxes this: discrete rebalancing, transaction costs and a borrow spread. |
| Risk-neutral measure for pricing; real-world measure for risk and hedging | Monte Carlo pricing uses drift $r-q$; VaR and hedging paths use a user-set real-world drift $\mu$ | Confusing the two is a classic error. Pricing does not depend on $\mu$; a P&L distribution does. |
| European exercise unless stated | BSM, Monte Carlo, portfolio revaluation | American options are priced only on the binomial tree and the PDE. |
| Single underlying for the portfolio, parallel implied-vol shifts in scenarios | Portfolio risk | No cross-asset correlation, no smile dynamics (sticky-strike vs sticky-delta is not modelled). |

## 2. Model limitations

* **Black-Scholes-Merton** is exact only under its assumptions. It cannot price early exercise and produces one
  volatility for all strikes, while markets quote a smile. Implied volatility is therefore a quoting convention.
* **CRR binomial** converges as $O(1/N)$ with an odd/even oscillation (the strike falls at different points between
  nodes). It needs $0<p<1$, which fails for very small $\sigma\sqrt{\Delta t}$ relative to $|r-q|\Delta t$; the code
  refuses such trees rather than returning negative probabilities.
* **Monte Carlo** converges as $O(1/\sqrt N)$; prices are estimates with standard errors. It is not used for
  American options (that needs Longstaff-Schwartz regression, listed under future work).
* **Crank-Nicolson** depends on the grid width and boundary conditions. The payoff kink causes oscillations, which
  are damped by four fully implicit (Rannacher) start-up steps. American exercise uses projection, which is simple
  but less accurate near the exercise boundary than PSOR or a penalty method (measured: 6.0889 vs 6.0903 for the
  benchmark American put).
* **Heston** is marked experimental. It is used to generate a realistic synthetic smile; it is not calibrated to market
  data. The Euler Monte Carlo check has a small discretisation bias.
* **VaR and Expected Shortfall** are estimates under stated assumptions, never guaranteed loss limits.
  Delta-normal VaR ignores gamma and vega; historical VaR assumes the window is representative and uses overlapping
  windows for multi-day horizons (not independent); Monte Carlo VaR inherits normal log returns.
* **Delta hedging** uses Black-Scholes deltas at a fixed implied volatility. Real desks re-mark implied vol and hedge
  vega and gamma too.

## 3. Numerical methods

| Task | Method | Key settings |
|---|---|---|
| Normal CDF/PDF | `scipy.stats.norm` | Vectorised over NumPy arrays |
| Implied volatility | Brent's method (`scipy.optimize.brentq`) | Bracket $[10^{-6}, 5]$, `xtol = 1e-10`, arbitrage-bound pre-check |
| Greeks validation | Central finite differences | $h_S = 10^{-3}S$, $h_\sigma = h_r = 10^{-4}$, $h_t$ = 1 day |
| Monte Carlo | Exact GBM steps, chunks of 20,000 paths | `numpy.random.default_rng(seed)` (PCG64); antithetic pairs; control variates with estimated $\beta$ |
| Binomial | CRR, vectorised backward induction | Up to 10,000 steps |
| PDE | Crank-Nicolson in $\ln S$, tridiagonal solve (`scipy.linalg.solve_banded`) | Default 400 × 400, ±5σ√T grid, spot on a node, Rannacher 4 steps |
| Heston | Characteristic function in log-moneyness, composite Gauss-Legendre | 32-node panels of width 10, adaptive cut-off |
| Tree Greeks (American) | Bump-and-reprice on the tree | Same finite-difference code as the validator |

**Edge cases handled explicitly:** $T=0$ (intrinsic value, Greeks at their limits), $\sigma=0$ (deterministic
forward payoff), extreme strikes, negative rates, invalid types, NaN or infinite inputs, volatilities entered as 20
instead of 0.20 (rejected), Monte Carlo with odd path counts and antithetic variates (rounded up), and implied
volatility for prices on or outside the arbitrage bounds (no value returned).

## 4. Data sources

| Source | How it is labelled | Notes |
|---|---|---|
| Yahoo Finance via `yfinance` (live) | "LIVE DATA", green banner, with source and date range | Unofficial public API; can fail or be rate-limited. Failures raise a clear error and the UI suggests alternatives. **Not verifiable in the build environment, where Yahoo hosts were blocked**; the failure path was tested. |
| User CSV upload | "USER DATA" | Needs `Date` and `Close` (or `Adj Close`). Unreadable dates, missing or non-positive closes and duplicate dates are dropped and reported. |
| Synthetic sample (`data/sample_data/synthetic_prices.csv`) | "SYNTHETIC" amber banner everywhere it is used, and an `Is_Synthetic` column in the file | GBM with μ = 7%, σ = 22%, seed 2024, 756 business days, intraday high/low from 16 sub-steps. Never presented as real. |
| Heston-generated option prices | "SYNTHETIC (Heston)" banner and `source` column | Used for the smile and surface when no live option chain is available. |

No API keys or secrets are needed. Settings are read from environment variables (see `.env.example`).

## 5. Validation approach

1. **Benchmarks.** BSM call 10.4506 and put 5.5735 from the published reference case; American put 6.0904 (widely quoted for this
   benchmark and matched by an 8,000-step tree at 6.09028).
2. **Identities that must hold exactly:** put-call parity, no-arbitrage bounds, the Black-Scholes PDE
   $\Theta+(r-q)S\Delta+\tfrac12\sigma^2S^2\Gamma=rV$, call-put delta difference $e^{-qT}$, equal call and put gamma and vega.
3. **Independent methods must agree:** analytical vs finite-difference Greeks; BSM vs binomial vs Monte Carlo vs PDE;
   Heston characteristic function vs Heston Monte Carlo; Heston with vol-of-vol → 0 vs BSM.
4. **Convergence rates must match theory:** binomial slope −1, Crank-Nicolson −2, Monte Carlo standard error
   $\propto N^{-1/2}$; hedging error $\propto$ rebalances$^{-1/2}$.
5. **Statistical tests use the estimator's own error:** Monte Carlo results must lie within 4 standard errors of the
   closed form, so the tests are meaningful and not flaky (fixed seeds).
6. **Round trips:** implied volatility recovers the input σ to better than 2e-9 over a grid of strikes, maturities, vols and types.
7. **Behavioural tests:** American ≥ European; American call without dividends = European; short-gamma hedger loses
   when realised vol > implied; transaction costs lower P&L by exactly the costs paid; drift does not bias hedged P&L.
8. **Interface tests:** every page is executed headlessly with Streamlit's `AppTest`, including edge-case inputs
   (T = 0, bad market prices, network failure), and in a real Chrome browser for the screenshots.

## 6. Risk methodology

* **Portfolio Greeks** are signed sums of position Greeks × quantity × multiplier, in the same units as single-option
  Greeks.
* **Scenario grid:** full revaluation for spot moves of −25% to +25% and parallel implied-vol shifts of −10 to +15
  points, optionally after a chosen number of days.
* **Stress tests:** seven named scenarios (crash, sell-off, rally, melt-up, vol crush, rates +100 bp, one week of
  decay), each a joint shock, fully revalued.
* **VaR and ES:** reported as positive losses for three methods side by side so their differences are visible. The
  confidence level and horizon are user choices; the 10-day 99% setting mirrors the classic Basel market-risk
  horizon. Historical VaR uses whatever return history is loaded and labels it (synthetic or real).
* **Interpretation:** a 1-day 99% VaR of 10 means "under this method's assumptions, losses above 10 should occur on
  about 1 day in 100". It does not say how large those losses can be (ES addresses that) and it is not a limit.
