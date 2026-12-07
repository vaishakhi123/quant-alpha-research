"""Walk-forward (expanding window) model training with purging + embargo.

Why not plain k-fold cross-validation? Financial data is a time series: random folds let the
model train on the future and test on the past, and overlapping labels leak information
across the fold boundary (Lopez de Prado, "Advances in Financial ML", ch. 7).

Here, for every test block starting at rebalance index s:
  * training uses only dates with index < s - 1 - EMBARGO
      - the "-1" is the purge: the label of date s-1 (return from s-1+1d to s+1d) is not yet
        known at the close of date s, so it cannot be in the training set;
      - EMBARGO adds extra safety margin against serial correlation.
  * the model is frozen for RETRAIN_EVERY dates, then refit with the new data.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import EMBARGO, MIN_TRAIN_YEARS, RETRAIN_EVERY, SEED


def composite_baseline(X: pd.DataFrame) -> np.ndarray:
    """No-ML benchmark: equal-weight blend of textbook anomalies with signs from the literature.
    Any ML model has to beat this to justify its complexity."""
    return (X["mom_12_1"] - X["rev_1m"] - X["vol_60d"] - X["max_ret_21d"]).to_numpy() / 4


def make_ridge():
    return Ridge(alpha=10.0)


def make_lgbm():
    # Deliberately conservative: shallow trees, big leaves, subsampling. Financial signals have
    # a tiny signal-to-noise ratio, so the main enemy is overfitting, not underfitting.
    return lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=500,
        subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
        random_state=SEED, verbose=-1,
    )


def walk_forward(panel: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return out-of-sample predictions for every model and LightGBM feature importances."""
    dates = panel.index.get_level_values("date").unique().sort_values()
    first_test = MIN_TRAIN_YEARS * 52
    preds, importances = [], []

    for s in range(first_test, len(dates), RETRAIN_EVERY):
        train_dates = dates[: s - 1 - EMBARGO]
        test_dates = dates[s : s + RETRAIN_EVERY]
        train = panel.loc[train_dates].dropna(subset=["target"])
        test = panel.loc[test_dates]

        ridge = make_ridge().fit(train[features], train["target"])
        gbm = make_lgbm().fit(train[features], train["target"])

        out = pd.DataFrame(index=test.index)
        out["composite"] = composite_baseline(test[features])
        out["ridge"] = ridge.predict(test[features])
        out["lgbm"] = gbm.predict(test[features])
        preds.append(out)

        importances.append(pd.Series(gbm.booster_.feature_importance("gain"), index=features,
                                     name=test_dates[0]))
        print(f"  trained through {train_dates[-1].date()} -> predicting "
              f"{test_dates[0].date()}..{test_dates[-1].date()} ({len(train):,} rows)")

    preds = pd.concat(preds)
    # Ensemble: average of cross-sectional ranks (scale-free way to combine models)
    ranks = preds[["ridge", "lgbm"]].groupby(level="date").rank(pct=True)
    preds["ensemble"] = ranks.mean(axis=1)
    # Turnover control: average each stock's ensemble score over the last 4 weeks. Slower signal
    # -> far fewer trades -> less cost, at the price of reacting later. Uses only past scores.
    wide = preds["ensemble"].unstack("ticker").sort_index()
    preds["ensemble_smooth"] = wide.rolling(4, min_periods=1).mean().stack().reindex(preds.index)
    imp = pd.concat(importances, axis=1).T
    return preds, imp
