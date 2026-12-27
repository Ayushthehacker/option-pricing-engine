# DerivaQuant: technical report

**Options pricing and quantitative risk analytics engine**
Version 1.0 · December 2026

## Summary

DerivaQuant is a Python library and Streamlit application that prices European and American options with four
independent numerical methods, computes and validates Greeks, inverts market prices to implied volatility, and
measures the risk of option portfolios through Greeks, scenarios, stress tests, Value at Risk and Expected Shortfall.
A delta-hedging simulator separates risk-neutral pricing from real-world dynamics.

All results below were produced by `scripts/generate_report_results.py` (full output in
[validation_results.md](validation_results.md)) and the automated test suite. Accuracy figures use fixed seeds and
are reproducible; timings are from the build machine (Linux x86_64, Python 3.13, NumPy 2.5) and will vary.

Key results:

* Black-Scholes benchmark reproduced exactly: call **10.450584** (reference: 10.4506), put **5.573526** (reference: 5.5735).
* Analytical Greeks agree with finite differences to within **9e-7** (delta) and **2e-8** (gamma, vega, theta, rho).
* Implied-volatility round trip: **116 of 120** cases recovered σ with maximum error **1.9e-9**. The other 4 have
  essentially no time value (0 to 1e-16), so no volatility is identifiable, and the solver correctly declined them.
* Convergence rates match theory: binomial error slope **−1.00**, Crank-Nicolson **−2.00**, Monte Carlo standard
  error ∝ N^−½.
* Variance reduction: antithetic + control variate cut Monte Carlo variance **28×** for a European call. A
  geometric-Asian control cut it **1,267×** for an arithmetic Asian option.
* Delta hedging a short 3-month call daily reduces P&L standard deviation by **96.9%**. Hedging error falls as
  1/√(rebalances). The drift has no measurable effect; realised-versus-implied volatility drives P&L.
* **155 automated tests pass** (133 engine tests and 22 interface tests). Every page also opens in headless Chrome
  with no exceptions.

## 1. Problem statement

Pricing and risk-managing options requires (a) a model price, (b) sensitivities to hedge with, (c) a way to read
market prices as implied volatilities, and (d) an honest measure of portfolio risk. Each step has numerical
pitfalls: edge cases where formulas divide by zero, estimators with sampling error, discretisation bias, and the
confusion between pricing measures and real-world measures. The goal was a platform whose numbers can be trusted and
explained, so correctness and transparency came before feature count.

## 2. Methodology

The models and their assumptions are documented in [methodology.md](methodology.md) and every formula in
[formulas.md](formulas.md). In brief:

| Component | Method |
|---|---|
| European pricing | Black-Scholes-Merton with continuous dividend yield; parity and bounds checked |
| American pricing | CRR binomial tree (vectorised); Crank-Nicolson PDE with projection |
| Simulation | Exact GBM; antithetic and control variates; arithmetic Asian with geometric control |
| Greeks | Closed form; central finite differences for validation and American options; MC pathwise and CRN estimators |
| Implied volatility | Brent's method with no-arbitrage pre-checks; no value returned when none exists |
| Stochastic volatility (experimental) | Heston characteristic function (Albrecher form) and full-truncation Euler MC |
| Portfolio risk | Signed Greek aggregation, full-revaluation scenario grid, stress tests, parametric / historical / MC VaR and ES |
| Hedging | Discrete delta hedge on real-world GBM paths with costs, financing and dividends |

## 3. Implementation

The code is split into a quantitative library (`src/`, no UI imports) and thin Streamlit pages (`views/`); see
[architecture.md](architecture.md). Engines are vectorised with NumPy, inputs are validated centrally, and
expensive UI computations are cached. Simulations take explicit seeds. Synthetic data is labelled at the source
and in the interface.

One design note: the page folder is `views/`, not `pages/`. Browser testing showed that
Streamlit treats a `pages/` folder as its legacy multipage app, which bypasses `app.py` when a page URL is opened
directly. Renaming fixed it.

## 4. Validation results

### 4.1 Black-Scholes benchmark and Greeks

| Quantity | Reference | DerivaQuant |
|---|---|---|
| Call | 10.4506 | 10.450584 |
| Put | 5.5735 | 5.573526 |
| Put-call parity gap | 0 | 0.000000 |

| Greek (call) | Analytical | Finite difference | Difference |
|---|---|---|---|
| Delta | 0.63683065 | 0.63682979 | 8.6e-7 |
| Gamma | 0.01876202 | 0.01876199 | 2e-8 |
| Vega (per vol point) | 0.37524035 | 0.37524034 | <1e-8 |
| Theta (per day) | −0.01757268 | −0.01757269 | 1e-8 |
| Rho (per rate point) | 0.53232482 | 0.53232481 | 1e-8 |

The tests also verify the Black-Scholes PDE identity, call-put delta and gamma relations, behaviour at expiry and
zero volatility, monotonicity, no-arbitrage bounds on 600 random inputs, and rejection of invalid inputs.

### 4.2 Model comparison (European call, benchmark inputs)

| Model | Price | Abs. error vs BSM | Time (ms) |
|---|---|---|---|
| Black-Scholes-Merton | 10.450584 | – | 0.10 |
| CRR binomial, 500 steps | 10.446585 | 0.0040 | 0.88 |
| CRR binomial, 2,000 steps | 10.449584 | 0.0010 | 4.7 |
| Crank-Nicolson, 400 × 400 | 10.449961 | 0.0006 | 11.0 |
| Monte Carlo, 100k paths, plain (SE 0.0468) | 10.420541 | 0.0300 (0.64 SE) | 2.1 |
| Monte Carlo, 100k paths, antithetic + CV (SE 0.0088) | 10.440935 | 0.0096 (1.10 SE) | 1.9 |

American put (European BSM value 5.5735): CRR 500 steps 6.088810, 2,000 steps 6.089990, 8,000 steps 6.090277;
Crank-Nicolson 600 × 600 with projection 6.088910. All agree with the widely quoted value of about 6.0904. Projection
is the least accurate near the exercise boundary, as expected.

![Convergence of the binomial tree, Crank-Nicolson and Monte Carlo](figures/convergence.png)

Fitted slopes: binomial −1.00 (theory −1), Crank-Nicolson −2.00 (theory −2, achieved thanks to Rannacher start-up
steps), Monte Carlo standard error parallel to the N^−½ line.

### 4.3 Monte Carlo variance reduction (100,000 paths, seed 42)

| Method | Price | Std. error | Variance reduction |
|---|---|---|---|
| Plain | 10.4205 | 0.0468 | 1.0× |
| Antithetic | 10.4673 | 0.0331 | 2.0× |
| Control variate (discounted S_T) | 10.4668 | 0.0179 | 6.8× |
| Antithetic + control variate | 10.4409 | 0.0088 | 28.3× |

Every estimate is within 1.1 standard errors of the closed form. For an arithmetic-average Asian call with 12
fixings, plain Monte Carlo gives 6.1589 (SE 0.0270) and the geometric-Asian control variate 6.1571 (SE 0.00076).
Monte Carlo Greeks: common random numbers reduce the bump-and-reprice delta standard error about 18-fold compared
with independent draws.

### 4.4 Implied volatility

A grid of 5 strikes × 4 maturities × 3 volatilities × call/put (120 cases) was priced and inverted. 116 converged
(median 8 iterations, maximum 26) with maximum error 1.9e-9. The 4 failures were all 0.1-year options with 10%
volatility, 30% in or out of the money. Their time value was between 0 and 1e-16, so their prices equal the arbitrage
bound to machine precision and σ is not identifiable. The solver returned no value and an explanation, by design.
Tests confirm that prices outside the bounds, non-positive prices and T = 0 are all rejected rather than given
invented volatilities.

### 4.5 Heston model (experimental)

* With vol-of-vol near zero and v0 = θ = 0.04, the Heston price is 10.450584, identical to Black-Scholes to six
  decimals.
* Default parameters (v0 = θ = 0.04, κ = 2, ξ = 0.5, ρ = −0.7), S = K = 100, r = 3%, T = 1: characteristic function
  8.9294; Euler Monte Carlo (200k paths, 400 steps) 8.8915 ± 0.0231, a difference of −1.6 standard errors.
* The synthetic surface inverted all 125 grid points. At T = 1 implied volatility runs from 26.2% (K/S = 0.7) to
  14.1% (K/S = 1.3): an equity-style skew produced by negative spot-vol correlation.

**Bug found and fixed during validation.** The first version integrated the characteristic function with fixed
256-point quadrature up to u = 200. In the browser, the 1-month smile turned sharply upward at 125–130% strikes. A
comparison with adaptive quadrature showed this was numerical, not financial. At short maturities the characteristic
function decays slowly, so truncating at 200 left errors of about 1e-7 in prices of the same size, which inflated the
130% implied volatility from about 15.8% to 17.3% and made the 125% point impossible to invert. The integrator now
works in log-moneyness, chooses its cut-off adaptively (until |ψ(u − i)|/u < 1e-15) and uses composite 32-point
panels. It agrees with a 20,000-wide reference to 1e-14, and two regression tests guard the fix.

![Synthetic Heston smile recovered by Brent inversion](figures/heston_smile.png)

### 4.6 Delta hedging

Short 3-month ATM call, implied = realised = 20%, real-world drift 8%, 252 steps per year, 5,000 paths. Premium
4.6150. Hedging every step: mean P&L +0.0005, std 0.2183. Unhedged: mean −0.4284, std 6.9341.

| Rebalance every (steps) | Rebalances | Mean hedged P&L | Std hedged P&L |
|---|---|---|---|
| 1 | 251 | +0.0005 | 0.2183 |
| 4 | 62 | +0.0068 | 0.4294 |
| 16 | 15 | −0.0134 | 0.8274 |
| 63 | 3 | −0.0344 | 1.5940 |

| Scenario (hedging every step) | Mean hedged P&L | Std |
|---|---|---|
| Realised 30% > implied 20% | −1.9668 | 0.9678 |
| Realised 10% < implied 20% | +1.9463 | 0.5234 |
| 10 bps transaction costs | −0.6152 (costs 0.6118) | 0.2982 |
| Drift −30% | −0.0033 | 0.2048 |
| Drift +50% | −0.0053 | 0.1837 |

The results match theory. Hedging error scales as 1/√N (quadrupling rebalances roughly halves the std). The short-
gamma hedger loses when realised volatility exceeds implied and gains when it is lower. Costs reduce P&L by almost
exactly the amount paid. The real-world drift has no effect on the hedged P&L.

![Hedged vs unhedged P&L and hedging error vs rebalancing](figures/delta_hedging.png)

### 4.7 Portfolio risk (illustrative, synthetic returns)

Example book: long 10 × 105-strike calls (6 months), short 15 × 95 puts and long 15 × 90 puts (3 months), short 3
shares. Market value −264.36, delta +3.325, gamma +0.1433, vega +2.223 per vol point. The return history is the
**synthetic** sample (755 daily returns, historical volatility 22.14%), so these figures are illustrative and say
nothing about any real market.

| 99% | Delta-normal VaR / ES | Historical VaR / ES | Monte Carlo VaR / ES |
|---|---|---|---|
| 1-day | 10.79 / 12.36 | 10.18 / 11.04 | 10.16 / 11.41 |
| 10-day | 34.11 / 39.07 | 25.93 / 26.99 | 27.58 / 29.59 |

Over one day the three methods agree, because moves are small and the book is close to linear. Over ten days the
full-revaluation methods give about 20–25% less risk than delta-normal, because the book's positive gamma cushions
large moves, which a linear method cannot see. A test also builds the opposite case (a short straddle, where
delta-normal understates risk). VaR and ES are estimates under stated assumptions, not loss limits.

## 5. Testing

| Suite | Tests | What it checks |
|---|---|---|
| `test_black_scholes.py` | 47 | Benchmark, parity (27 cases), bounds (600 random inputs), edge cases, monotonicity, invalid inputs |
| `test_greeks.py` | 15 | Benchmark values, units, analytical vs numerical (8 cases), identities, limits, American Greeks |
| `test_implied_vol.py` | 10 | Benchmark and grid round trips, arbitrage-bound rejection, bad inputs, array failures |
| `test_monte_carlo.py` | 13 | Within 4 SE of BSM for each method, reproducibility, variance reduction, 1/√N, Asian, MC Greeks |
| `test_binomial_fd_heston.py` | 21 | Convergence and order, American benchmark, American ≥ European, tree, boundary, PDE, Heston checks incl. quadrature regression |
| `test_risk_hedging_data.py` | 27 | Greek aggregation, scenarios, stress, VaR formulas, hedging behaviour, CSV cleaning, network failure |
| `test_app_pages.py` | 22 | Every page renders; sidebar updates; reset; T = 0 on all pricing pages; bad IV price; toggles; data sources |

Result of the final run: **155 passed** (command `pytest`). The browser check (`scripts/take_screenshots.py`) opened
all ten pages plus four tabs in headless Chrome and found no exceptions.

## 6. Limitations

* Core models assume constant volatility. Heston is used only to generate synthetic surfaces and is not
  calibrated to market data.
* There is no Monte Carlo method for American options (Longstaff-Schwartz), and American PDE pricing uses projection.
* The portfolio has a single underlying with parallel implied-vol shifts: no correlation and no smile dynamics.
* Dividends are a continuous yield; rates are flat.
* VaR is not backtested. Historical VaR uses overlapping windows for multi-day horizons.
* Live market data depends on Yahoo Finance's unofficial API. Yahoo was blocked in the build environment, so live
  downloads were **not** verified end to end; the failure handling was tested, and the code follows yfinance's
  documented interface. CSV upload and synthetic data were fully tested.
* The app was run and screenshotted locally. It has not been deployed to Streamlit Community Cloud, which needs the
  owner's GitHub and Streamlit accounts.

## 7. Future work

Calibrating SVI or Heston to live chains with arbitrage-free constraints; local volatility (Dupire);
Longstaff-Schwartz; PSOR for American PDEs; higher-order Greeks; multi-asset portfolios with correlated simulation;
VaR backtesting (Kupiec, Christoffersen); discrete dividends; and a yield-curve input.

## References

* Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy*.
* Merton, R. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science*.
* Cox, J., Ross, S. and Rubinstein, M. (1979). Option pricing: a simplified approach. *Journal of Financial Economics*.
* Heston, S. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies*.
* Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J. (2007). The little Heston trap. *Wilmott Magazine*.
* Rannacher, R. (1984). Finite element solution of diffusion problems with irregular data. *Numerische Mathematik*.
* Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
* Hull, J. *Options, Futures, and Other Derivatives*. Pearson.
* Brent, R. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall.
