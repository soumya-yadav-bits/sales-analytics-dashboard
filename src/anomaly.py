"""
Anomaly detection: find days where sales behaved unusually.

Two complementary methods:

1. Rolling robust z-score (statistical, easy to explain)
   For each day, compare it with the *same weekday* over the previous few
   weeks. We use the median and MAD (median absolute deviation) instead of
   mean and standard deviation, because one huge spike would otherwise
   distort the "normal" range it is being compared against.

       score = (value - rolling median) / (1.4826 * rolling MAD)

   |score| > threshold  ->  anomaly.  Positive = spike, negative = drop.

2. Isolation Forest (machine learning)
   Builds many random trees that split the data. Unusual points are
   "isolated" in fewer splits, so they get a higher anomaly score. We give
   it several features per day (revenue, orders, average order value,
   weekday, deviation from the weekly median), so it can catch days that
   look odd in combination even when no single number is extreme.

A day flagged by both methods is a high-confidence anomaly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def build_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(df["order_date"].dt.normalize())
        .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"), units=("units", "sum"))
    )
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full, fill_value=0)
    daily.index.name = "date"
    daily["aov"] = np.where(daily["orders"] > 0, daily["revenue"] / daily["orders"], 0)
    daily["weekday"] = daily.index.dayofweek
    return daily


def rolling_zscore(
    daily: pd.DataFrame, col: str = "revenue", weeks: int = 8, noise_floor: float = 0.10
) -> pd.Series:
    """
    Robust z-score vs the same weekday over the previous `weeks` weeks.

    noise_floor: the spread is never allowed to be smaller than this share
    of the median (10%). Without it, a few unusually calm weeks make the
    MAD tiny, and then any ordinary 15% wobble looks like a 5-sigma event.
    """
    scores = pd.Series(np.nan, index=daily.index)
    for wd in range(7):
        s = daily.loc[daily["weekday"] == wd, col]
        # shift(1) so a day is never compared against itself
        past = s.shift(1)
        med = past.rolling(weeks, min_periods=3).median()
        mad = past.rolling(weeks, min_periods=3).apply(
            lambda w: np.median(np.abs(w - np.median(w))), raw=True
        )
        robust_std = np.maximum(1.4826 * mad, noise_floor * med)
        scores.loc[s.index] = (s - med) / robust_std.replace(0, np.nan)
    return scores


def detect_anomalies(
    df: pd.DataFrame,
    z_threshold: float = 3.5,
    contamination: float = 0.01,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Returns one row per day with both methods' results.
    Columns: revenue, orders, aov, z_score, z_flag, iforest_score,
             iforest_flag, anomaly (either), confidence, direction, expected
    """
    daily = build_daily_features(df)
    daily["z_score"] = rolling_zscore(daily, "revenue")
    daily["z_flag"] = daily["z_score"].abs() > z_threshold

    # Expected value = rolling median for that weekday (useful in the UI)
    expected = pd.Series(np.nan, index=daily.index)
    for wd in range(7):
        s = daily.loc[daily["weekday"] == wd, "revenue"]
        expected.loc[s.index] = s.shift(1).rolling(8, min_periods=3).median()
    daily["expected"] = expected

    # Isolation Forest on several features
    feats = pd.DataFrame(index=daily.index)
    feats["log_revenue"] = np.log1p(daily["revenue"])
    feats["log_orders"] = np.log1p(daily["orders"])
    feats["aov"] = daily["aov"]
    feats["dev_from_expected"] = np.log1p(daily["revenue"]) - np.log1p(daily["expected"].fillna(daily["revenue"]))
    feats["weekday"] = daily["weekday"]
    feats = (feats - feats.mean()) / feats.std(ddof=0)

    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state)
    model.fit(feats)
    daily["iforest_score"] = -model.score_samples(feats)   # higher = more anomalous
    daily["iforest_flag"] = model.predict(feats) == -1

    daily["anomaly"] = daily["z_flag"] | daily["iforest_flag"]
    daily["confidence"] = np.select(
        [daily["z_flag"] & daily["iforest_flag"], daily["anomaly"]],
        ["High (both methods)", "Medium (one method)"],
        default="",
    )
    daily["direction"] = np.where(daily["revenue"] >= daily["expected"].fillna(daily["revenue"]), "Spike", "Drop")
    return daily


def anomaly_table(daily: pd.DataFrame) -> pd.DataFrame:
    a = daily[daily["anomaly"]].copy()
    a["deviation_%"] = (100 * (a["revenue"] - a["expected"]) / a["expected"]).round(1)
    a = a.reset_index()
    a["date"] = a["date"].dt.strftime("%a %d %b %Y")
    return a[["date", "direction", "revenue", "expected", "deviation_%", "orders",
              "z_score", "confidence"]].round({"revenue": 0, "expected": 0, "z_score": 2})
