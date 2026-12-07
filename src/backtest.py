"""Portfolio construction, transaction costs and performance / significance statistics."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .config import COST_BPS, QUANTILE

PERIODS_PER_YEAR = 52


# ----------------------------------------------------------------------------- portfolio
def long_short_weights(score: pd.Series, q: float = QUANTILE) -> pd.Series:
    """Dollar-neutral: equal-weight long top q, short bottom q. Gross exposure = 1."""
    def one_date(s: pd.Series) -> pd.Series:
        r = s.rank(pct=True)
        long, short = r > 1 - q, r <= q
        w = pd.Series(0.0, index=s.index)
        w[long] = 0.5 / long.sum()
        w[short] = -0.5 / short.sum()
        return w
    return score.groupby(level="date", group_keys=False).apply(one_date)


def beta_neutralize(w: pd.Series, beta: pd.Series) -> pd.Series:
    """Rescale the long and short legs so that portfolio beta = 0 while gross exposure stays 1.

    Dollar-neutral is NOT market-neutral: if the longs have beta 1.3 and the shorts 0.8, the
    book is net long the market. Solve L + S = 1 and L*beta_long = S*beta_short.
    """
    def one_date(d: pd.DataFrame) -> pd.Series:
        w, b = d["w"], d["b"].fillna(1.0).clip(0.2, 3.0)
        long, short = w > 0, w < 0
        b_long = (w[long] * b[long]).sum() / w[long].sum()
        b_short = (w[short] * b[short]).sum() / w[short].sum()
        L = b_short / (b_long + b_short)
        out = w.copy()
        out[long] = w[long] / w[long].sum() * L
        out[short] = w[short] / w[short].sum() * -(1 - L)
        return out
    df = pd.concat({"w": w, "b": beta.reindex(w.index)}, axis=1)
    return df.groupby(level="date", group_keys=False).apply(one_date)


def run_backtest(score: pd.Series, fwd_ret: pd.Series, cost_bps: float = COST_BPS,
                 beta: pd.Series | None = None) -> pd.DataFrame:
    w = long_short_weights(score)
    if beta is not None:
        w = beta_neutralize(w, beta)
    w = w.unstack("ticker").fillna(0.0)
    r = fwd_ret.unstack("ticker").reindex_like(w).fillna(0.0)
    gross = (w * r).sum(axis=1)
    # Turnover: sum of absolute weight changes (ignoring intra-period drift; a common simplification)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    cost = turnover * cost_bps / 1e4
    return pd.DataFrame({"gross": gross, "net": gross - cost, "turnover": turnover})


# ----------------------------------------------------------------------------- signal quality
def information_coefficient(score: pd.Series, fwd_ret: pd.Series) -> pd.Series:
    """Spearman rank correlation between prediction and realised return, per date."""
    df = pd.concat({"s": score, "r": fwd_ret}, axis=1).dropna()
    return df.groupby(level="date").apply(lambda d: stats.spearmanr(d["s"], d["r"])[0])


def quantile_returns(score: pd.Series, fwd_ret: pd.Series, n: int = 5) -> pd.Series:
    """Mean annualised return of each score quintile, demeaned cross-sectionally.
    A good signal is monotonic: Q1 < Q2 < ... < Q5."""
    df = pd.concat({"s": score, "r": fwd_ret}, axis=1).dropna()
    df["r"] = df["r"] - df.groupby(level="date")["r"].transform("mean")
    df["q"] = df.groupby(level="date")["s"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n, labels=False) + 1)
    return df.groupby("q")["r"].mean() * PERIODS_PER_YEAR


# ----------------------------------------------------------------------------- performance
def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def probabilistic_sharpe(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > benchmark) accounting for sample length, skew and fat tails
    (Bailey & Lopez de Prado 2012). Works on per-period (not annualised) Sharpe."""
    sr = r.mean() / r.std()
    n, skew, kurt = len(r), stats.skew(r), stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sharpes: list[float]) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014): PSR against the Sharpe you would
    expect from the BEST of n_trials strategies that are all pure noise. Corrects for the
    multiple-testing / selection bias of trying several models and reporting the winner."""
    gamma = 0.5772156649  # Euler-Mascheroni
    var_sr = np.var(trial_sharpes, ddof=1) if len(trial_sharpes) > 1 else 0.0
    e_max = np.sqrt(var_sr) * ((1 - gamma) * stats.norm.ppf(1 - 1 / n_trials)
                               + gamma * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    return probabilistic_sharpe(r, sr_benchmark=e_max)


def performance_summary(bt: pd.DataFrame, ic: pd.Series) -> dict:
    net, gross = bt["net"], bt["gross"]
    ann = PERIODS_PER_YEAR
    ic_t = ic.mean() / ic.std() * np.sqrt(len(ic))
    return {
        "Ann. return (net)": net.mean() * ann,
        "Ann. vol": net.std() * np.sqrt(ann),
        "Sharpe (gross)": gross.mean() / gross.std() * np.sqrt(ann),
        "Sharpe (net)": net.mean() / net.std() * np.sqrt(ann),
        "Max drawdown": max_drawdown(net),
        "Hit rate": (net > 0).mean(),
        "Avg weekly turnover": bt["turnover"].mean(),
        "Mean IC": ic.mean(),
        "IC IR (ann.)": ic.mean() / ic.std() * np.sqrt(ann),
        "IC t-stat": ic_t,
        "PSR (SR>0)": probabilistic_sharpe(net),
    }


# ----------------------------------------------------------------------------- attribution
def period_returns(daily_level: pd.DataFrame, rebal_dates: pd.DatetimeIndex,
                   trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Compound a daily price/level series onto the same lagged holding periods as the strategy."""
    pos = trading_days.get_indexer(rebal_dates) + 1
    pos = np.clip(pos, 0, len(trading_days) - 1)
    exec_days = trading_days[pos]
    lvl = daily_level.reindex(trading_days).ffill().loc[exec_days]
    lvl.index = rebal_dates
    return lvl.shift(-1) / lvl - 1


def factor_regression(strategy: pd.Series, factors: pd.DataFrame) -> pd.DataFrame:
    """OLS of strategy returns on factor returns with Newey-West (HAC) standard errors.
    Alpha that survives known factors is what a systematic fund actually pays for."""
    df = pd.concat([strategy.rename("y"), factors], axis=1).dropna()
    X = sm.add_constant(df.drop(columns="y"))
    res = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    out = pd.DataFrame({"coef": res.params, "t-stat": res.tvalues})
    out.loc["const", "coef"] *= PERIODS_PER_YEAR  # annualise alpha
    out = out.rename(index={"const": "alpha (ann.)"})
    out.attrs["r2"] = res.rsquared
    return out
