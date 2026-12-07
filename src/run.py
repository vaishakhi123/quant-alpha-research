"""End-to-end pipeline:  python -m src.run   (add --refresh to re-download data)."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import backtest as bt
from .config import BENCHMARK, REPORT_DIR
from .data import load_factors, load_prices
from .features import build_panel
from .models import walk_forward

MODELS = ["composite", "ridge", "lgbm", "ensemble", "ensemble_smooth"]
COLORS = {"composite": "#8c8c8c", "ridge": "#1f77b4", "lgbm": "#2ca02c", "ensemble": "#d62728",
          "ensemble_smooth": "#9467bd"}


def fmt_table(df: pd.DataFrame, pct_rows=(), digits: int = 2) -> str:
    """DataFrame -> GitHub markdown table without needing the `tabulate` package."""
    def f(row, v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.{digits}%}" if row in pct_rows else f"{v:.{digits + 1}f}"
        return str(v)
    cols = [""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f(idx, v) for v in row]) + " |")
    return "\n".join(lines)


def main(refresh: bool = False) -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    print("1) Loading data")
    px = load_prices(refresh)
    ff = load_factors(refresh)
    trading_days = px.index.get_level_values("date").unique().sort_values()

    print("2) Building features")
    panel, features = build_panel(px)
    print(f"   panel: {len(panel):,} rows, {panel.index.get_level_values('ticker').nunique()} "
          f"stocks, {len(features)} features")

    print("3) Walk-forward training")
    preds, importance = walk_forward(panel, features)
    oos = preds.join(panel[["fwd_ret", "beta_raw"]]).dropna(subset=["fwd_ret"])
    print(f"   out-of-sample: {oos.index.get_level_values('date').min().date()} -> "
          f"{oos.index.get_level_values('date').max().date()}")

    print("4) Backtesting")
    results, results_bn, ics = {}, {}, {}
    for m in MODELS:
        ics[m] = bt.information_coefficient(oos[m], oos["fwd_ret"])
        results[m] = bt.run_backtest(oos[m], oos["fwd_ret"])
        results_bn[m] = bt.run_backtest(oos[m], oos["fwd_ret"], beta=oos["beta_raw"])

    # Every (model, construction) combination is a "trial" for the deflated Sharpe ratio.
    all_runs = list(results.values()) + list(results_bn.values())
    trial_srs = [r["net"].mean() / r["net"].std() for r in all_runs]

    def summarize(res: dict) -> pd.DataFrame:
        s = pd.DataFrame({m: bt.performance_summary(res[m], ics[m]) for m in MODELS})
        s.loc["Deflated SR prob."] = [bt.deflated_sharpe(res[m]["net"], len(all_runs), trial_srs)
                                      for m in MODELS]
        return s

    summary, summary_bn = summarize(results), summarize(results_bn)
    best = summary.loc["Sharpe (net)"].idxmax()

    # Benchmark & factor returns on identical holding periods
    rebal = results[best].index
    spy = bt.period_returns(px["Close"].xs(BENCHMARK, level="ticker").to_frame("SPY"),
                            rebal, trading_days)["SPY"]
    if ff is not None:
        f_ret = bt.period_returns((1 + ff).cumprod(), rebal, trading_days)
        f_ret = f_ret[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]]
    else:
        f_ret = spy.to_frame("SPY")
    attr_dn = bt.factor_regression(results[best]["net"], f_ret)
    attr_bn = bt.factor_regression(results_bn[best]["net"], f_ret)
    attribution = pd.concat({"dollar-neutral": attr_dn, "beta-neutral": attr_bn}, axis=1)
    attribution.columns = [f"{a} {b}" for a, b in attribution.columns]
    attribution.attrs["r2"] = (attr_dn.attrs["r2"], attr_bn.attrs["r2"])

    # Robustness: costs, sub-periods, single features
    cost_sens = pd.DataFrame({
        f"{c} bps": bt.performance_summary(bt.run_backtest(oos[best], oos["fwd_ret"], c),
                                           ics[best])
        for c in [0, 2, 5, 10, 20]
    }).loc[["Ann. return (net)", "Sharpe (net)"]]

    yearly = pd.DataFrame({m: results[m]["net"].groupby(results[m].index.year).sum()
                           for m in MODELS})
    yearly["SPY"] = spy.groupby(spy.index.year).sum()

    feat_panel = panel.loc[oos.index.get_level_values("date").unique()]
    feat_ic = pd.DataFrame({
        f: {"Mean IC": (ic := bt.information_coefficient(feat_panel[f], feat_panel["fwd_ret"])).mean(),
            "IC t-stat": ic.mean() / ic.std() * np.sqrt(len(ic))}
        for f in features}).T.sort_values("IC t-stat")
    imp_mean = (importance.div(importance.sum(axis=1), axis=0)).mean().sort_values()
    quint = pd.DataFrame({m: bt.quantile_returns(oos[m], oos["fwd_ret"]) for m in MODELS})

    print("5) Plots & report")
    make_plots(results, ics, spy, quint, imp_mean, best)
    write_report(summary, summary_bn, attribution, cost_sens, yearly, feat_ic, quint, best, oos,
                 panel, features)
    print("Dollar-neutral:\n" + summary.round(3).to_string())
    print("\nBeta-neutral:\n" + summary_bn.round(3).to_string())
    print("\nFactor attribution:\n" + attribution.round(3).to_string())
    print(f"\nReport written to {REPORT_DIR / 'RESULTS.md'}")


def make_plots(results, ics, spy, quint, imp, best):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for m, r in results.items():
        ax.plot((1 + r["net"]).cumprod(), label=m, color=COLORS[m], lw=2 if m == best else 1.2)
    ax.plot((1 + spy.reindex(results[best].index).fillna(0)).cumprod(), label="SPY (long-only)",
            color="black", ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_title("Out-of-sample cumulative return, net of 5 bps costs (log scale)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(REPORT_DIR / "equity_curves.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for m, ic in ics.items():
        axes[0].plot(ic.rolling(52).mean(), label=m, color=COLORS[m])
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title("Rolling 1-year mean IC"); axes[0].legend(); axes[0].grid(alpha=0.3)
    net = results[best]["net"]
    dd = (1 + net).cumprod() / (1 + net).cumprod().cummax() - 1
    axes[1].fill_between(dd.index, dd, 0, color=COLORS[best], alpha=0.4)
    axes[1].set_title(f"Drawdown: {best}"); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(REPORT_DIR / "ic_and_drawdown.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    quint.plot.bar(ax=axes[0], color=[COLORS[m] for m in quint.columns])
    axes[0].set_title("Annualised excess return by prediction quintile")
    axes[0].set_xlabel("Quintile (1 = lowest prediction)"); axes[0].grid(alpha=0.3, axis="y")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    imp.plot.barh(ax=axes[1], color=COLORS["lgbm"])
    axes[1].set_title("LightGBM feature importance (share of gain)")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "quintiles_and_importance.png", dpi=130); plt.close(fig)


def write_report(summary, summary_bn, attribution, cost_sens, yearly, feat_ic, quint, best, oos,
                 panel, features):
    pct = ("Ann. return (net)", "Ann. vol", "Max drawdown", "Hit rate", "Avg weekly turnover")
    d0, d1 = oos.index.get_level_values("date").min(), oos.index.get_level_values("date").max()
    md = f"""# Results

_Auto-generated by `python -m src.run`. Out-of-sample period: **{d0.date()} to {d1.date()}**
({oos.index.get_level_values('date').nunique()} weekly rebalances, {panel.index.get_level_values('ticker').nunique()} stocks, {len(features)} features)._

Best model by net Sharpe: **{best}**

## 1. Strategy performance (dollar-neutral long/short quintiles, 5 bps one-way costs)

{fmt_table(summary, pct_rows=pct)}

**Same signals, beta-neutral construction** (long/short legs sized so portfolio beta = 0):

{fmt_table(summary_bn, pct_rows=pct)}

![equity](equity_curves.png)
![ic](ic_and_drawdown.png)

## 2. Does the signal rank stocks monotonically?

{fmt_table(quint.rename(index=lambda q: f"Q{q}"), pct_rows=tuple(f"Q{i}" for i in range(1, 6)))}

![quintiles](quintiles_and_importance.png)

## 3. Factor attribution of `{best}` (Newey-West t-stats; R² dollar-neutral = {attribution.attrs['r2'][0]:.3f}, beta-neutral = {attribution.attrs['r2'][1]:.3f})

{fmt_table(attribution)}

## 4. Transaction-cost sensitivity (`{best}`)

{fmt_table(cost_sens, pct_rows=("Ann. return (net)",))}

## 5. Calendar-year net returns

{fmt_table(yearly, pct_rows=tuple(yearly.index), digits=1)}

## 6. Single-feature information coefficients (out-of-sample period)

{fmt_table(feat_ic)}
"""
    (REPORT_DIR / "RESULTS.md").write_text(md)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true", help="re-download prices and factors")
    main(p.parse_args().refresh)
