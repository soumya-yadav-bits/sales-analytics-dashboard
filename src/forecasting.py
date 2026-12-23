"""
Sales forecasting with Holt-Winters exponential smoothing.

Idea in one line: the forecast is a weighted average of the past, where
recent days count more, broken into three parts:
    level  - where sales are right now
    trend  - which direction they are moving
    season - the repeating pattern (here: the weekly cycle)

We also:
  * hold out the last N days to measure accuracy (backtest), so we can say
    how wrong the model typically is (MAPE), and
  * compare against a "seasonal naive" baseline (next week = last week).
    A model is only worth using if it beats that.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


@dataclass
class ForecastResult:
    history: pd.Series        # actual values used for training
    forecast: pd.Series       # point forecast
    lower: pd.Series          # lower bound of the prediction interval
    upper: pd.Series          # upper bound
    backtest_mape: float      # model error on the hold-out period (%)
    baseline_mape: float      # seasonal-naive error on the same period (%)
    backtest_actual: pd.Series
    backtest_pred: pd.Series


def mape(actual: pd.Series, predicted: pd.Series) -> float:
    """Mean Absolute Percentage Error, ignoring days with zero actuals."""
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    mask = a != 0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def _fit(series: pd.Series, seasonal_periods: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            series,
            trend="add",
            damped_trend=True,        # stops the trend running away in long forecasts
            seasonal="mul",           # weekend lift scales with the level of sales
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
        return model.fit(optimized=True)


def _seasonal_naive(train: pd.Series, horizon: int, period: int) -> np.ndarray:
    last_cycle = train.iloc[-period:].to_numpy()
    reps = int(np.ceil(horizon / period))
    return np.tile(last_cycle, reps)[:horizon]


def forecast_series(
    series: pd.Series,
    horizon: int = 60,
    seasonal_periods: int = 7,
    test_days: int = 56,
    interval: float = 0.90,
) -> ForecastResult:
    """
    series: daily values indexed by date (no gaps).
    horizon: how many days ahead to forecast.
    """
    series = series.astype(float).asfreq("D").fillna(0)
    # Multiplicative seasonality needs strictly positive values
    series = series.clip(lower=1.0)

    # ---- 1. Backtest: train on everything except the last `test_days`
    train, test = series.iloc[:-test_days], series.iloc[-test_days:]
    bt_fit = _fit(train, seasonal_periods)
    bt_pred = pd.Series(bt_fit.forecast(test_days).to_numpy(), index=test.index)
    naive_pred = _seasonal_naive(train, test_days, seasonal_periods)

    # ---- 2. Final model on all the data
    fit = _fit(series, seasonal_periods)
    future_index = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    point = pd.Series(fit.forecast(horizon).to_numpy(), index=future_index)

    # ---- 3. Prediction interval from in-sample residuals.
    # The spread grows with the square root of the horizon: the further out,
    # the less certain we are.
    resid = (series - fit.fittedvalues) / fit.fittedvalues   # relative errors
    z = {0.80: 1.282, 0.90: 1.645, 0.95: 1.96}.get(interval, 1.645)
    sigma = float(resid.std())
    steps = np.arange(1, horizon + 1)
    width = z * sigma * np.sqrt(1 + steps / seasonal_periods / 4)
    lower = (point * (1 - width)).clip(lower=0)
    upper = point * (1 + width)

    return ForecastResult(
        history=series,
        forecast=point,
        lower=lower,
        upper=upper,
        backtest_mape=mape(test, bt_pred),
        baseline_mape=mape(test, naive_pred),
        backtest_actual=test,
        backtest_pred=bt_pred,
    )


def monthly_forecast_table(result: ForecastResult) -> pd.DataFrame:
    """Roll the daily forecast up to months for a manager-friendly table."""
    df = pd.DataFrame({"forecast": result.forecast, "lower": result.lower, "upper": result.upper})
    m = df.resample("MS").sum()
    m["days_covered"] = df.resample("MS").size()
    full_days = m.index.days_in_month
    m.index = [
        f"{d:%b %Y}" + ("" if n == full else f" (partial: {n} days)")
        for d, n, full in zip(m.index, m["days_covered"], full_days)
    ]
    m.index.name = "month"
    return m.round(0)
