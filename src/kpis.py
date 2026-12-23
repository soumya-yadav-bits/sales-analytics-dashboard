"""
KPI calculations.

A KPI (Key Performance Indicator) is a single number a manager watches to
judge how the business is doing. Each function takes the cleaned
DataFrame (already filtered by the user's choices in the sidebar) and
returns plain numbers, so it is easy to test.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class KPIs:
    revenue: float
    profit: float
    margin_pct: float
    orders: int
    units: int
    customers: int
    aov: float  # average order value


def compute_kpis(df: pd.DataFrame) -> KPIs:
    revenue = float(df["revenue"].sum())
    profit = float(df["profit"].sum())
    orders = int(df["order_id"].nunique())
    return KPIs(
        revenue=revenue,
        profit=profit,
        margin_pct=100 * profit / revenue if revenue else 0.0,
        orders=orders,
        units=int(df["units"].sum()),
        customers=int(df.loc[df["customer_id"] != "GUEST", "customer_id"].nunique()),
        aov=revenue / orders if orders else 0.0,
    )


def previous_period(df_all: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """
    The window of the same length immediately before [start, end].
    Used for "vs previous period" deltas on the KPI cards.
    """
    length = end - start
    prev_end = start - pd.Timedelta(days=1)
    prev_start = prev_end - length
    mask = (df_all["order_date"] >= prev_start) & (df_all["order_date"] <= prev_end + pd.Timedelta(hours=23, minutes=59))
    return df_all.loc[mask]


def pct_change(current: float, previous: float) -> float | None:
    if not previous:
        return None
    return 100 * (current - previous) / previous


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, profit and orders per month, plus month-over-month growth."""
    m = (
        df.groupby("order_month")
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"))
        .reset_index()
    )
    m["mom_growth_%"] = (m["revenue"].pct_change() * 100).round(1)
    m["aov"] = (m["revenue"] / m["orders"]).round(2)
    return m


def top_products(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (
        df.groupby(["product", "category"])
        .agg(revenue=("revenue", "sum"), units=("units", "sum"), profit=("profit", "sum"))
        .sort_values("revenue", ascending=False)
        .head(n)
        .reset_index()
    )


def format_inr(value: float) -> str:
    """Short Indian-style money format: ₹1.23 Cr, ₹4.5 L, ₹12.3K."""
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1e7:
        return f"{sign}₹{v / 1e7:.2f} Cr"
    if v >= 1e5:
        return f"{sign}₹{v / 1e5:.2f} L"
    if v >= 1e3:
        return f"{sign}₹{v / 1e3:.1f}K"
    return f"{sign}₹{v:,.0f}"
