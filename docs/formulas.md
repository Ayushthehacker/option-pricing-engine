# Formulas

Every formula below is the one implemented in the code; the module is named under each heading.
Notation: $S$ spot, $K$ strike, $T$ years to expiry, $r$ risk-free rate, $q$ dividend yield (both continuously
compounded), $\sigma$ volatility, $N(\cdot)$ standard normal CDF, $\varphi(\cdot)$ its density.

## 1. Black-Scholes-Merton (`src/pricing/black_scholes.py`)

$$
d_1=\frac{\ln(S/K)+(r-q+\tfrac12\sigma^2)T}{\sigma\sqrt{T}},\qquad d_2=d_1-\sigma\sqrt{T}
$$

$$
C=S e^{-qT}N(d_1)-K e^{-rT}N(d_2),\qquad P=K e^{-rT}N(-d_2)-S e^{-qT}N(-d_1)
$$

* $N(d_2)$ is the risk-neutral probability that a call finishes in the money; $e^{-qT}N(d_1)$ is the call delta.
* **Deterministic limit** ($\sigma\sqrt{T}=0$, i.e. $T=0$ or $\sigma=0$): $C=\max(Se^{-qT}-Ke^{-rT},0)$,
  $P=\max(Ke^{-rT}-Se^{-qT},0)$. At $T=0$ this is intrinsic value.
* **Intrinsic value:** $\max(S-K,0)$ (call), $\max(K-S,0)$ (put). **Time value** = price − intrinsic value
  (can be negative for deep in-the-money European puts, and calls with a high dividend yield).
* **Forward:** $F=Se^{(r-q)T}$.

### Put-call parity (model-free, European)

$$
C-P=Se^{-qT}-Ke^{-rT}
$$

### No-arbitrage bounds (model-free, European)

$$
\max(Se^{-qT}-Ke^{-rT},0)\le C\le Se^{-qT},\qquad \max(Ke^{-rT}-Se^{-qT},0)\le P\le Ke^{-rT}
$$

## 2. Greeks (`src/greeks/analytical.py`)

| Greek | Call | Put |
|---|---|---|
| Delta $\partial V/\partial S$ | $e^{-qT}N(d_1)$ | $e^{-qT}\big(N(d_1)-1\big)$ |
| Gamma $\partial^2V/\partial S^2$ | $\dfrac{e^{-qT}\varphi(d_1)}{S\sigma\sqrt T}$ | same |
| Vega $\partial V/\partial\sigma$ | $Se^{-qT}\varphi(d_1)\sqrt T$ | same |
| Theta $\partial V/\partial t$ | $-\dfrac{Se^{-qT}\varphi(d_1)\sigma}{2\sqrt T}-rKe^{-rT}N(d_2)+qSe^{-qT}N(d_1)$ | $-\dfrac{Se^{-qT}\varphi(d_1)\sigma}{2\sqrt T}+rKe^{-rT}N(-d_2)-qSe^{-qT}N(-d_1)$ |
| Rho $\partial V/\partial r$ | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |

**Display units (the default everywhere in DerivaQuant).**
Delta and gamma per 1.00 change in spot. **Vega per 1 volatility percentage point** (the table value ÷ 100).
**Theta per calendar day** (÷ 365). **Rho per 1 rate percentage point** (÷ 100). Pass `per_unit=True` for raw derivatives.

**Black-Scholes PDE identity** (used as a test): $\Theta + (r-q)S\Delta + \tfrac12\sigma^2S^2\Gamma = rV$ (theta per year).

**Finite-difference validation** (`src/greeks/numerical.py`), central differences with $h_S=10^{-3}S$:

$$
\Delta\approx\frac{V(S+h)-V(S-h)}{2h},\quad \Gamma\approx\frac{V(S+h)-2V(S)+V(S-h)}{h^2},\quad
\mathcal{V}\approx\frac{V(\sigma+h_\sigma)-V(\sigma-h_\sigma)}{2h_\sigma},\quad \Theta\approx-\frac{V(T+h_t)-V(T-h_t)}{2h_t}
$$

## 3. Implied volatility (`src/volatility/implied_vol.py`)

Find $\sigma^\*$ with $\mathrm{BS}(\sigma^\*)=P_{\text{market}}$. Because vega $>0$, $\mathrm{BS}$ is strictly increasing in
$\sigma$, so a solution exists and is unique if and only if the market price lies strictly between the no-arbitrage
lower bound and $\mathrm{BS}(\sigma_{\max})$. DerivaQuant uses **Brent's method** on $[10^{-6},\,5]$ (it combines bisection,
secant and inverse quadratic interpolation, so it always converges once the root is bracketed). Prices outside the
bounds return *no value* and an explanation.
Sensitivity of implied vol to the price: $\partial\sigma^\*/\partial P = 1/\mathcal V$.

## 4. Geometric Brownian Motion (`src/simulation/gbm.py`)

$$
dS_t=(\mu-q)S_t\,dt+\sigma S_t\,dW_t\quad\Longrightarrow\quad
S_{t+\Delta t}=S_t\exp\!\Big[\big(\mu-q-\tfrac12\sigma^2\big)\Delta t+\sigma\sqrt{\Delta t}\,Z\Big],\ Z\sim N(0,1)
$$

Pricing uses the risk-neutral drift $\mu=r$. Risk and hedging simulations use a real-world $\mu$. The scheme is
exact, so it has no time-discretisation bias. $\ln S_T\sim N\big(\ln S+(\mu-q-\tfrac12\sigma^2)T,\ \sigma^2T\big)$.

## 5. Monte Carlo estimation (`src/simulation/monte_carlo.py`)

$$
\hat V=\frac1M\sum_{i=1}^M Y_i,\quad Y_i=e^{-rT}\,\text{payoff}\big(S^{(i)}\big),\qquad
\mathrm{SE}=\frac{s_Y}{\sqrt M},\qquad \text{CI}_{1-\alpha}=\hat V\pm z_{1-\alpha/2}\,\mathrm{SE}
$$

* **Antithetic variates:** for each $Z$ also use $-Z$; $Y_i$ is the average of the pair, $M$ = number of pairs.
* **Control variate:** $Y_i^{\text{cv}}=Y_i-\hat\beta\,(X_i-\mathbb E[X])$ with $\hat\beta=\widehat{\mathrm{Cov}}(Y,X)/\widehat{\mathrm{Var}}(X)$.
  European: $X=e^{-rT}S_T$, $\mathbb E[X]=Se^{-qT}$. Asian: $X$ = discounted geometric-Asian payoff (closed form below).
  Variance falls by the factor $1-\rho_{XY}^2$.
* **Geometric Asian (discrete, $n$ fixings at $t_i=iT/n$):** $\ln G\sim N(m,v)$ with
  $m=\ln S+(r-q-\tfrac12\sigma^2)\,\Delta t\,\tfrac{n+1}{2}$, $v=\sigma^2\Delta t\,\tfrac{(n+1)(2n+1)}{6n}$;
  $C_G=e^{-rT}\big[e^{m+v/2}N(d_1)-KN(d_2)\big]$, $d_2=(m-\ln K)/\sqrt v$, $d_1=d_2+\sqrt v$.
* **Pathwise Greeks (European call):** $\Delta=e^{-rT}\mathbf 1\{S_T>K\}\,S_T/S_0$;
  $\mathcal V=e^{-rT}\mathbf 1\{S_T>K\}\,S_T\big[\ln(S_T/S_0)-(r-q+\tfrac12\sigma^2)T\big]/\sigma$.
* **Common random numbers:** bump-and-reprice using the *same* normals for $V(S\pm h)$.

## 6. Cox-Ross-Rubinstein binomial tree (`src/pricing/binomial.py`)

$$
\Delta t=T/N,\quad u=e^{\sigma\sqrt{\Delta t}},\quad d=1/u,\quad p=\frac{e^{(r-q)\Delta t}-d}{u-d}
$$

$$
V_{i,j}=e^{-r\Delta t}\big[pV_{i+1,j+1}+(1-p)V_{i+1,j}\big],\qquad
V^{\text{Am}}_{i,j}=\max\big(V_{i,j},\ \text{intrinsic}(S_0u^jd^{i-j})\big)
$$

Requires $0<p<1$ (otherwise the tree admits arbitrage; the code raises an error). European error is $O(1/N)$ with
odd/even oscillation.

## 7. Crank-Nicolson PDE (`src/pricing/finite_difference.py`)

In $x=\ln S$ and time to expiry $\tau$: $\;V_\tau=\tfrac12\sigma^2V_{xx}+\nu V_x-rV,\ \nu=r-q-\tfrac12\sigma^2.$
With $a=\tfrac{\sigma^2}{2\Delta x^2}-\tfrac{\nu}{2\Delta x}$, $b=-\tfrac{\sigma^2}{\Delta x^2}-r$, $c=\tfrac{\sigma^2}{2\Delta x^2}+\tfrac{\nu}{2\Delta x}$
and $L V_j=aV_{j-1}+bV_j+cV_{j+1}$:

$$
(I-\theta\Delta\tau L)V^{n+1}=(I+(1-\theta)\Delta\tau L)V^n+\text{boundary terms}
$$

$\theta=\tfrac12$ (Crank-Nicolson), with the first 4 steps at $\theta=1$ (Rannacher smoothing). Dirichlet boundaries:
call $V(x_{\min})=0$, $V(x_{\max})=S_{\max}e^{-q\tau}-Ke^{-r\tau}$; put $V(x_{\min})=Ke^{-r\tau}-S_{\min}e^{-q\tau}$,
$V(x_{\max})=0$. American: $V\leftarrow\max(V,\text{payoff})$ after each step.

## 8. Heston model (`src/pricing/heston.py`, experimental)

$$
dS=(r-q)S\,dt+\sqrt v\,S\,dW_1,\qquad dv=\kappa(\theta-v)\,dt+\xi\sqrt v\,dW_2,\qquad dW_1dW_2=\rho\,dt
$$

$C=Se^{-qT}P_1-Ke^{-rT}P_2$ with
$P_1=\tfrac12+\tfrac1\pi\int_0^\infty\mathrm{Re}\!\left[\frac{e^{-iu\ln K}\phi(u-i)}{iu\,\phi(-i)}\right]du$,
$P_2=\tfrac12+\tfrac1\pi\int_0^\infty\mathrm{Re}\!\left[\frac{e^{-iu\ln K}\phi(u)}{iu}\right]du$,
where $\phi$ is the characteristic function of $\ln S_T$ in the Albrecher et al. (2007) "little trap" form:
$\beta=\kappa-\rho\xi iu$, $d=\sqrt{\beta^2+\xi^2(iu+u^2)}$, $g=(\beta-d)/(\beta+d)$,
$\phi(u)=\exp\{iu[\ln S+(r-q)T]+\tfrac{\kappa\theta}{\xi^2}[(\beta-d)T-2\ln\tfrac{1-ge^{-dT}}{1-g}]+\tfrac{\beta-d}{\xi^2}\tfrac{1-e^{-dT}}{1-ge^{-dT}}v_0\}$.
Integrated in log-moneyness $k=\ln(K/S)$ with composite 32-point Gauss-Legendre panels up to an adaptive cut-off where $|\phi(u-i)|/u<10^{-15}$. Feller condition: $2\kappa\theta\ge\xi^2$.

## 9. Value at Risk and Expected Shortfall (`src/risk/var.py`)

Loss $L=-\Delta\Pi$ over horizon $h$; confidence $\alpha$ (e.g. 99%).

$$
\mathrm{VaR}_\alpha=\inf\{\ell:\ P(L\le\ell)\ge\alpha\},\qquad \mathrm{ES}_\alpha=\mathbb E[L\mid L\ge\mathrm{VaR}_\alpha]
$$

* **Parametric (delta-normal):** $L\approx-\Delta_{\text{book}}\,S\,R$ with $R\sim N(0,\sigma_d^2h)$:
  $\mathrm{VaR}=z_\alpha\,|\Delta_{\text{book}}|\,S\,\sigma_d\sqrt h$, $\ \mathrm{ES}=|\Delta_{\text{book}}|\,S\,\sigma_d\sqrt h\;\varphi(z_\alpha)/(1-\alpha)$.
* **Historical simulation:** $L_k=\Pi(S)-\Pi\big(Se^{R_k^{(h)}},\ \text{options aged by }h\big)$ for each past $h$-day log return $R_k^{(h)}$ (overlapping windows); empirical quantile and tail mean.
* **Monte Carlo:** same full revaluation with $R\sim N\big((\mu-\tfrac12\sigma^2)h/252,\ \sigma^2h/252\big)$, $\mu$ = real-world drift.

## 10. Delta hedging (`src/hedging/delta_hedge.py`)

Short one option, hold $\Delta_t$ shares, cash account $B_t$:

$$
B_{t+\Delta t}=B_te^{r_B\Delta t}+\Delta_tS_t\big(e^{q\Delta t}-1\big)-(\Delta_{t+\Delta t}-\Delta_t)S_{t+\Delta t}-c\,|\Delta_{t+\Delta t}-\Delta_t|\,S_{t+\Delta t}
$$

$r_B=r$ when $B\ge0$, $r+\text{spread}$ otherwise; $c$ = cost in decimal (bps/10⁴); rebalancing only on scheduled
dates. Final P&L $=B_T+\Delta_TS_T(1-c)-\text{payoff}(S_T)$. Unhedged P&L $=C_0e^{rT}-\text{payoff}(S_T)$.

Continuous-time P&L of the hedged short option (why realised vs implied matters):

$$
d\Pi\approx-\tfrac12\Gamma S^2\big(\sigma_{\text{real}}^2-\sigma_{\text{impl}}^2\big)dt + r\Pi\,dt
$$

## 11. Market data (`src/market_data/loader.py`)

* Log return $r_t=\ln(S_t/S_{t-1})$. Historical volatility $\hat\sigma=\mathrm{std}(r_t)\sqrt{252}$ (sample std).
* Parkinson range estimator: $\hat\sigma_P=\sqrt{\frac{1}{4\ln2}\,\overline{\ln^2(H_t/L_t)}}\,\sqrt{252}$.
* Maximum drawdown: $\min_t\big(S_t/\max_{s\le t}S_s-1\big)$.
