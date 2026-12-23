"""
Plotly chart builders.

Kept separate from app.py so the app file reads like a page layout and
every chart looks the same: one palette, thin lines, light gridlines,
hover tooltips on everything, and one y-axis per chart.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.kpis import format_inr

# Categorical colours, assigned in a fixed order and tied to the *entity*
# (e.g. "North" is always blue), so filtering never repaints a series.
# Dark-mode steps of the validated categorical palette (tuned for a near-black surface)
PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
FIXED_COLORS = {
    # regions
    "North": PALETTE[0], "South": PALETTE[1], "East": PALETTE[2], "West": PALETTE[3], "Unknown": "#6b6b70",
    # channels
    "Website": PALETTE[0], "Mobile App": PALETTE[1], "Marketplace": PALETTE[2], "Retail Store": PALETTE[3],
    # categories
    "Electronics": PALETTE[0], "Home & Kitchen": PALETTE[1], "Fashion": PALETTE[2], "Beauty": PALETTE[3],
}
PRIMARY = "#338ced"
PRIMARY_LIGHT = "#24476d"   # faint blue for raw daily values behind the average
SECONDARY = "#e76624"
GOOD = "#0aac23"
CRITICAL = "#dc3c3d"
BG = "#0e0e10"      # chart surface = page background
INK = "#ececee"
INK_2 = "#8b8b93"
GRID = "#232327"


def color_for(name: str, i: int) -> str:
    return FIXED_COLORS.get(name, PALETTE[i % len(PALETTE)])


def _style(fig: go.Figure, height: int = 380, yprefix: str = "₹") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor=BG,
        paper_bgcolor=BG,
        font=dict(color=INK, size=12, family="Inter, -apple-system, Segoe UI, sans-serif"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK_2)),
        hoverlabel=dict(bgcolor="#1a1a1e", bordercolor="#2e2e33", font_color=INK),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_2), tickprefix=yprefix)
    return fig


def monthly_revenue_profit(monthly: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(
        x=monthly["order_month"], y=monthly["revenue"], name="Revenue",
        marker=dict(color=PRIMARY, cornerradius=4),
        hovertemplate="Revenue: ₹%{y:,.0f}<extra></extra>",
    )
    fig.add_scatter(
        x=monthly["order_month"], y=monthly["profit"], name="Profit", mode="lines+markers",
        line=dict(color=SECONDARY, width=2), marker=dict(size=8, line=dict(color=BG, width=2)),
        hovertemplate="Profit: ₹%{y:,.0f}<extra></extra>",
    )
    fig.update_layout(bargap=0.25)
    fig.update_xaxes(dtick="M2", tickformat="%b %y")
    return _style(fig)


def trend_by_dimension(df: pd.DataFrame, dim: str) -> go.Figure:
    m = df.groupby(["order_month", dim])["revenue"].sum().reset_index()
    order = m.groupby(dim)["revenue"].sum().sort_values(ascending=False).index
    fig = go.Figure()
    for i, val in enumerate(order):
        s = m[m[dim] == val]
        fig.add_scatter(
            x=s["order_month"], y=s["revenue"], name=val, mode="lines",
            line=dict(color=color_for(val, i), width=2),
            hovertemplate=f"{val}: ₹%{{y:,.0f}}<extra></extra>",
        )
    fig.update_xaxes(dtick="M2", tickformat="%b %y")
    return _style(fig)


def ranked_bar(summary: pd.DataFrame, dim: str, value: str = "revenue", height: int = 360) -> go.Figure:
    s = summary.sort_values(value)
    fig = go.Figure(
        go.Bar(
            x=s[value], y=s[dim], orientation="h",
            marker=dict(color=PRIMARY, cornerradius=4),
            text=[format_inr(v) for v in s[value]], textposition="outside",
            textfont=dict(color=INK_2),
            customdata=s[["share_%", "margin_%"]] if "share_%" in s else None,
            hovertemplate="<b>%{y}</b><br>Revenue: ₹%{x:,.0f}"
                          + ("<br>Share: %{customdata[0]}%<br>Margin: %{customdata[1]}%" if "share_%" in s else "")
                          + "<extra></extra>",
        )
    )
    fig = _style(fig, height=height)
    fig.update_layout(hovermode="closest", bargap=0.35)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, tickprefix="₹", range=[0, s[value].max() * 1.18])
    fig.update_yaxes(showgrid=False, tickprefix="")
    return fig


def forecast_chart(result, history_days: int = 180, unit_prefix: str = "₹") -> go.Figure:
    hist = result.history.iloc[-history_days:]
    hist_smooth = hist.rolling(7, min_periods=1).mean()
    fig = go.Figure()
    fig.add_scatter(
        x=hist.index, y=hist, name="Actual (daily)", mode="lines",
        line=dict(color=PRIMARY_LIGHT, width=1.5),
        hovertemplate=f"Actual: {unit_prefix}%{{y:,.0f}}<extra></extra>",
    )
    fig.add_scatter(
        x=hist_smooth.index, y=hist_smooth, name="Actual (7-day avg)", mode="lines",
        line=dict(color=PRIMARY, width=2),
        hovertemplate=f"7-day avg: {unit_prefix}%{{y:,.0f}}<extra></extra>",
    )
    # Prediction interval as a shaded band
    fig.add_scatter(
        x=list(result.upper.index) + list(result.lower.index[::-1]),
        y=list(result.upper) + list(result.lower[::-1]),
        fill="toself", fillcolor="rgba(231,102,36,0.14)", line=dict(width=0),
        name="90% prediction interval", hoverinfo="skip",
    )
    fig.add_scatter(
        x=result.forecast.index, y=result.forecast, name="Forecast", mode="lines",
        line=dict(color=SECONDARY, width=2, dash="dash"),
        customdata=list(zip(result.lower, result.upper)),
        hovertemplate=f"Forecast: {unit_prefix}%{{y:,.0f}}<br>Range: {unit_prefix}%{{customdata[0]:,.0f}} – {unit_prefix}%{{customdata[1]:,.0f}}<extra></extra>",
    )
    fig.add_vline(x=result.history.index[-1], line=dict(color=INK_2, width=1, dash="dot"))
    return _style(fig, height=420, yprefix=unit_prefix)


def backtest_chart(result, unit_prefix: str = "₹") -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=result.backtest_actual.index, y=result.backtest_actual, name="Actual",
                    mode="lines", line=dict(color=PRIMARY, width=2),
                    hovertemplate=f"Actual: {unit_prefix}%{{y:,.0f}}<extra></extra>")
    fig.add_scatter(x=result.backtest_pred.index, y=result.backtest_pred, name="Model prediction",
                    mode="lines", line=dict(color=SECONDARY, width=2, dash="dash"),
                    hovertemplate=f"Predicted: {unit_prefix}%{{y:,.0f}}<extra></extra>")
    return _style(fig, height=300, yprefix=unit_prefix)


def anomaly_chart(daily: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(
        x=daily.index, y=daily["revenue"], name="Daily revenue", mode="lines",
        line=dict(color=PRIMARY, width=1.5),
        hovertemplate="Revenue: ₹%{y:,.0f}<extra></extra>",
    )
    fig.add_scatter(
        x=daily.index, y=daily["expected"], name="Expected (same-weekday median)", mode="lines",
        line=dict(color=INK_2, width=1, dash="dot"),
        hovertemplate="Expected: ₹%{y:,.0f}<extra></extra>",
    )
    a = daily[daily["anomaly"]]
    for direction, color, symbol in [("Spike", GOOD, "triangle-up"), ("Drop", CRITICAL, "triangle-down")]:
        pts = a[a["direction"] == direction]
        fig.add_scatter(
            x=pts.index, y=pts["revenue"], name=f"{direction} ({len(pts)})", mode="markers",
            marker=dict(color=color, size=12, symbol=symbol, line=dict(color=BG, width=2)),
            customdata=pts[["confidence"]],
            hovertemplate=f"<b>{direction}</b> ₹%{{y:,.0f}}<br>%{{customdata[0]}}<extra></extra>",
        )
    return _style(fig, height=420)
