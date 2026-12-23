"""
Tests: run with `pytest` from the project folder.

They use a small generated dataset, so they are fast, and they check the
things that would silently produce wrong numbers if they broke.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_data import PLANTED_ANOMALIES, generate  # noqa: E402
from src.anomaly import detect_anomalies  # noqa: E402
from src.data_pipeline import clean, daily_series, summary_by  # noqa: E402
from src.forecasting import forecast_series, mape  # noqa: E402
from src.kpis import compute_kpis, format_inr, pct_change  # noqa: E402


@pytest.fixture(scope="module")
def clean_df():
    raw = generate().astype(str).replace("nan", np.nan)
    df, _ = clean(raw)
    return df


# ---------------------------------------------------------------- Pipeline
def test_cleaning_handles_messy_values():
    raw = pd.DataFrame({
        "order_id": ["A1", "A2", "A2", "A3", "A4"],
        "order_date": ["2025-01-05", "06/01/2025", "06/01/2025", "2025-01-07", "2025-01-08"],
        "customer_id": ["C1", None, None, "C3", "C4"],
        "region": [" NORTH ", "south", "south", None, "East"],
        "channel": ["website", "Mobile App", "Mobile App", "Website", "Website"],
        "category": ["Fashion"] * 5,
        "product": ["Backpack"] * 5,
        "units": ["2", "1", "1", "0", "1"],
        "unit_price": ["₹1,000.00", "500", "500", "300", "200"],
        "discount": ["0.1", None, None, "0", "0"],
        "unit_cost": ["400", "200", "200", "100", "80"],
    })
    df, report = clean(raw)
    assert len(df) == 3                                   # duplicate and units=0 removed
    assert df["order_date"].isna().sum() == 0
    assert set(df["region"]) == {"North", "South", "East"}
    assert df.loc[df["order_id"] == "A1", "revenue"].item() == pytest.approx(1800.0)  # 2*1000*0.9
    assert df.loc[df["order_id"] == "A2", "customer_id"].item() == "GUEST"
    assert report.rows_in == 5 and report.rows_out == 3


def test_no_duplicates_or_invalid_rows(clean_df):
    assert clean_df["order_id"].is_unique
    assert (clean_df["units"] > 0).all()
    assert (clean_df["unit_price"] > 0).all()


def test_revenue_formula(clean_df):
    expected = clean_df["units"] * clean_df["unit_price"] * (1 - clean_df["discount"])
    assert np.allclose(clean_df["revenue"], expected, atol=0.01)


def test_daily_series_has_no_gaps(clean_df):
    s = daily_series(clean_df)
    assert len(s) == (s.index.max() - s.index.min()).days + 1


def test_summary_shares_sum_to_100(clean_df):
    assert summary_by(clean_df, "region")["share_%"].sum() == pytest.approx(100, abs=0.5)


# -------------------------------------------------------------------- KPIs
def test_kpis(clean_df):
    k = compute_kpis(clean_df)
    assert k.revenue == pytest.approx(clean_df["revenue"].sum())
    assert k.aov == pytest.approx(k.revenue / k.orders)


def test_helpers():
    assert pct_change(110, 100) == pytest.approx(10)
    assert pct_change(5, 0) is None
    assert format_inr(25_000_000) == "₹2.50 Cr"
    assert format_inr(450_000) == "₹4.50 L"


# ------------------------------------------------------------- Forecasting
def test_mape():
    assert mape(pd.Series([100, 200]), pd.Series([110, 180])) == pytest.approx(10)


def test_forecast_shape_and_beats_baseline(clean_df):
    r = forecast_series(daily_series(clean_df), horizon=30)
    assert len(r.forecast) == 30
    assert (r.lower <= r.forecast).all() and (r.forecast <= r.upper).all()
    assert r.backtest_mape < r.baseline_mape


# ---------------------------------------------------------------- Anomalies
def test_planted_anomalies_are_found(clean_df):
    daily = detect_anomalies(clean_df)
    flagged = set(daily.index[daily["anomaly"]].strftime("%Y-%m-%d"))
    assert set(PLANTED_ANOMALIES) <= flagged


def test_anomaly_directions(clean_df):
    daily = detect_anomalies(clean_df)
    for d, mult in PLANTED_ANOMALIES.items():
        assert daily.loc[d, "direction"] == ("Spike" if mult > 1 else "Drop")
