"""Feature engineering: turn daily prices into a (date, ticker) panel of signals + forward returns.

Design choices worth knowing for interviews:
  * Signals are computed only from data available at the close of the rebalance date t.
  * We assume we TRADE at the NEXT day's close (t+1), so the forward return runs from
    close[t+1] to close[next_rebalance + 1]. This one-day execution lag avoids the classic
    "trade at the same close you computed the signal on" look-ahead.
  * Every feature is rank-normalised cross-sectionally each date. Raw levels (e.g. volatility
    in 2008 vs 2017) are not comparable across time; ranks are, and they kill outliers.
"""
import numpy as np
import pandas as pd

from .config import BENCHMARK, SECTOR_OF

TD_YEAR, TD_MONTH, TD_WEEK = 252, 21, 5


def _wide(px: pd.DataFrame, col: str) -> pd.DataFrame:
    return px[col].unstack("ticker").sort_index()


def rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of every week."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("W-FRI")).max().values)


def rolling_beta(rets: pd.DataFrame, mkt: pd.Series, window: int) -> pd.DataFrame:
    cov = rets.rolling(window).cov(mkt)
    var = mkt.rolling(window).var()
    return cov.div(var, axis=0)


def compute_daily_signals(px: pd.DataFrame) -> dict[str, pd.DataFrame]:
    close, volume = _wide(px, "Close"), _wide(px, "Volume")
    mkt = close.pop(BENCHMARK).pct_change()
    volume = volume.drop(columns=BENCHMARK)
    rets = close.pct_change()
    dollar_vol = close * volume

    beta = rolling_beta(rets, mkt, 126)
    resid = rets - beta.mul(mkt, axis=0)

    ret_1m = close / close.shift(TD_MONTH) - 1
    sector = pd.Series(SECTOR_OF)
    sector_mean_1m = ret_1m.T.groupby(sector).transform("mean").T

    sig = {
        # --- momentum family (Jegadeesh & Titman 1993; skip last month to avoid reversal)
        "mom_12_1": close.shift(TD_MONTH) / close.shift(TD_YEAR) - 1,
        "mom_6_1": close.shift(TD_MONTH) / close.shift(6 * TD_MONTH) - 1,
        "dist_52w_high": close / close.rolling(TD_YEAR).max() - 1,  # George & Hwang 2004
        # --- short-term reversal (Lehmann 1990, Jegadeesh 1990)
        "rev_1w": close / close.shift(TD_WEEK) - 1,
        "rev_1m": ret_1m,
        "rev_1m_sector_rel": ret_1m - sector_mean_1m,
        # --- risk / low-volatility anomaly (Ang et al. 2006, Frazzini & Pedersen 2014)
        "vol_20d": rets.rolling(20).std() * np.sqrt(TD_YEAR),
        "vol_60d": rets.rolling(60).std() * np.sqrt(TD_YEAR),
        "idio_vol_60d": resid.rolling(60).std() * np.sqrt(TD_YEAR),
        "beta_126d": beta,
        "max_ret_21d": rets.rolling(TD_MONTH).max(),  # lottery demand, Bali et al. 2011
        "skew_60d": rets.rolling(60).skew(),
        # --- liquidity / attention
        "amihud_21d": np.log((rets.abs() / dollar_vol).rolling(TD_MONTH).mean() + 1e-12),
        "volume_trend": np.log(volume.rolling(5).mean() / volume.rolling(60).mean()),
    }
    return sig, close


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank mapped to [-0.5, 0.5]; NaN -> 0 (the neutral cross-sectional value)."""
    r = df.rank(axis=1, pct=True) - 0.5
    return r.fillna(0.0).where(df.notna().any(axis=1), np.nan, axis=0)


def build_panel(px: pd.DataFrame, min_history: int = TD_YEAR) -> tuple[pd.DataFrame, list[str]]:
    """Return panel indexed by (date, ticker) with rank features, fwd_ret and target."""
    sig, close = compute_daily_signals(px)
    dates = rebalance_dates(close.index)

    # Forward return with 1-day execution lag: close[t+1] -> close[next_rebal + 1]
    exec_px = close.shift(-1)
    fwd_ret = exec_px.reindex(dates).shift(-1) / exec_px.reindex(dates) - 1

    # Only trade stocks that have a full year of history and a price that day
    has_hist = close.notna().rolling(min_history).sum().reindex(dates) >= min_history

    pieces = {name: cs_rank(df.reindex(dates).where(has_hist)) for name, df in sig.items()}
    pieces["fwd_ret"] = fwd_ret
    pieces["beta_raw"] = sig["beta_126d"].reindex(dates)  # unranked, used for beta-neutral sizing
    pieces["eligible"] = has_hist.astype(float)

    panel = pd.concat({k: v.stack(future_stack=True) for k, v in pieces.items()}, axis=1)
    panel.index.names = ["date", "ticker"]
    panel = panel[panel["eligible"] == 1.0].drop(columns="eligible")
    feature_cols = list(sig.keys())

    # Training target: cross-sectional rank of forward return. Models learn the ORDERING of
    # stocks, not the market's direction - exactly what a market-neutral portfolio needs.
    panel["target"] = panel.groupby(level="date")["fwd_ret"].rank(pct=True) - 0.5
    panel = panel.dropna(subset=feature_cols)
    return panel, feature_cols
