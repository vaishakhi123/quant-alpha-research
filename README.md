# Cross-Sectional Equity Alpha Research: ML vs. Classic Factors

A research pipeline in the style of a systematic equity fund. It forecasts the **cross-section** of
weekly US large-cap stock returns with machine learning, turns the forecasts into **market-neutral
long/short portfolios**, and then asks whether any "alpha" survives transaction costs, known risk
factors, and multiple-testing corrections.

The main point of the project is **research discipline**, not a high backtest Sharpe ratio:
no look-ahead, walk-forward validation with purging, realistic costs, factor attribution, and a
deflated Sharpe ratio.

---

## Key findings

| | Dollar-neutral `ensemble` | Beta-neutral `ensemble` |
|---|---|---|
| Sharpe, gross of costs | 0.36 | 0.19 |
| Sharpe, net of 5 bps costs | 0.06 | -0.18 |
| Market beta (t-stat) | **0.21 (10.1)** | 0.04 (1.4) |
| Alpha after FF5 + momentum | -2.5% / yr (t = -1.4) | -1.8% / yr (t = -1.0) |

1. **ML beats the textbook factor composite.** LightGBM and Ridge have a positive
   out-of-sample IC (~0.011, t ≈ 1.9 for LightGBM). The equal-weight momentum / reversal / low-vol
   composite has an IC of about zero and loses money, mostly because the low-volatility anomaly worked
   *against* it in the 2013–2026 mega-cap bull market.
2. **Dollar-neutral ≠ market-neutral.** The models learned to favour high-volatility, high-beta
   stocks. The dollar-neutral book carried a market beta of 0.21 (t = 10), so most of its
   gross Sharpe was disguised market exposure.
3. **After beta-neutralising and controlling for Fama-French 5 + momentum, no alpha is left.** The
   deflated Sharpe ratio, which corrects for testing 10 model/construction combinations, is far
   below significance.
4. **Costs matter more than the model.** Weekly turnover is about 90% of gross. Break-even costs are
   roughly 5 bps one-way. Smoothing the signal over 4 weeks cut turnover by 61%, but it halved the
   gross Sharpe, which shows the signal decays within days.

**Conclusion:** using only price and volume features on 110 heavily researched mega-caps, a weekly ML
signal shows statistically weak predictive power that does not survive realistic implementation. This
matches what the literature finds for liquid large caps, and the pipeline is built to make that
conclusion trustworthy rather than to hide it.

Full auto-generated tables and charts: **[reports/RESULTS.md](reports/RESULTS.md)**

![equity curves](reports/equity_curves.png)

---

## Methodology

### Data
* Daily adjusted OHLCV for 110 US large caps across all 11 GICS sectors, plus SPY, from 2008 to
  the present (Yahoo Finance via `yfinance`).
* Daily Fama-French 5 factors + momentum from the
  [Ken French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

### Features (`src/features.py`): 14 price/volume signals, each grounded in published research
| Family | Features |
|---|---|
| Momentum | 12-1m, 6-1m momentum; distance to 52-week high |
| Short-term reversal | 1-week, 1-month return; sector-relative 1-month return |
| Risk / low-vol | 20d & 60d volatility, idiosyncratic vol, 126d beta, max daily return, skewness |
| Liquidity / attention | Amihud illiquidity, volume trend |

Each feature is **rank-normalised cross-sectionally** every date, so the model sees relative
standing rather than regime-dependent raw levels.

### Target and timing
* Rebalance on the last trading day of each week.
* **One-day execution lag:** signals use data up to the close of day *t*, the trade happens at the
  close of *t+1*, and the forward return runs from *t+1* to the next rebalance's *t+1*. This avoids
  trading at the same close the signal was computed from.
* The training target is the cross-sectional **rank** of the forward return. The model learns to
  order stocks, not to time the market.

### Validation (`src/models.py`)
* **Expanding-window walk-forward:** 4 years of initial training, then retraining every 26 weeks.
  Out-of-sample period: Dec 2012 to Nov 2026, about 700 weekly rebalances.
* **Purging + embargo:** training data stops 2 rebalances before each test block, so no
  training label overlaps information that wasn't yet known at prediction time
  (López de Prado, 2018).
* LightGBM hyperparameters are fixed and conservative (shallow trees, large leaves, subsampling),
  **not tuned on the test period**.

### Models
| Name | Description |
|---|---|
| `composite` | No-ML baseline: +momentum − reversal − volatility − lottery, equal weight |
| `ridge` | Ridge regression on all features |
| `lgbm` | LightGBM gradient-boosted trees (captures non-linearity and interactions) |
| `ensemble` | Average cross-sectional rank of ridge and lgbm |
| `ensemble_smooth` | 4-week moving average of the ensemble (turnover control) |

### Portfolio and evaluation (`src/backtest.py`)
* Long top quintile, short bottom quintile, gross exposure 1.
  * **Dollar-neutral:** equal dollars long and short.
  * **Beta-neutral:** leg sizes solved so that portfolio beta = 0.
* 5 bps one-way transaction costs on turnover, plus a sensitivity analysis from 0 to 20 bps.
* Metrics: information coefficient (IC) and IC t-stat, quintile monotonicity, Sharpe (gross/net),
  drawdown, turnover, calendar-year returns.
* **Probabilistic Sharpe Ratio** and **Deflated Sharpe Ratio** (Bailey & López de Prado), which
  adjust for track-record length, non-normal returns, and the number of strategies tried.
* **Factor attribution:** OLS on FF5 + momentum with Newey-West standard errors.

---

## Project structure
```
src/
  config.py     universe, dates, research parameters
  data.py       price + Fama-French downloads, cached to data/
  features.py   signal construction, look-ahead-safe forward returns
  models.py     walk-forward training with purge/embargo
  backtest.py   portfolio construction, costs, statistics, attribution
  run.py        end-to-end pipeline -> reports/
reports/        RESULTS.md and charts (regenerated on every run)
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run            # first run downloads data (~2 min), total ~3-4 min
python -m src.run --refresh  # force re-download
```
Requires Python 3.10+. On macOS, LightGBM may need `brew install libomp`.

---

## Limitations (known, and deliberately documented)
* **Survivorship bias:** the universe is today's large caps chosen with hindsight. Stocks that
  were delisted or shrank are missing. A production study would use point-in-time index
  membership (e.g. CRSP / Compustat).
* **Small, efficient universe:** 110 mega-caps are the most heavily arbitraged stocks in the world.
  Cross-sectional anomalies are much stronger in small and mid caps.
* **Simplified costs:** a flat bps charge with no market impact, short-borrow fees, or
  intra-period weight drift.
* **Price/volume features only:** no fundamentals, earnings, analyst revisions, or alternative data.

## Possible extensions
* Point-in-time universe (Russell 1000/3000) to remove survivorship bias.
* Fundamental features (value, quality, accruals) and earnings-surprise / revision signals.
* Mean-variance portfolio optimisation with a risk model and turnover penalty (e.g. `cvxpy`),
  instead of quintile sorts.
* Sector-neutral construction and Barra-style risk-factor neutralisation.
* Combinatorial purged cross-validation (CPCV) for a distribution of out-of-sample Sharpe ratios.
* Placebo test: shuffle the target and confirm the pipeline finds no signal.

## References
* Jegadeesh & Titman (1993), *Returns to Buying Winners and Selling Losers*
* Ang, Hodrick, Xing & Zhang (2006), *The Cross-Section of Volatility and Expected Returns*
* Frazzini & Pedersen (2014), *Betting Against Beta*
* Fama & French (2015), *A Five-Factor Asset Pricing Model*
* Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning*
* Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*
* López de Prado (2018), *Advances in Financial Machine Learning*
