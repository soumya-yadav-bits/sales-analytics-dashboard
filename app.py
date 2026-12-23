"""
Sales Analytics Dashboard — Streamlit app.

Run with:
    streamlit run app.py

How Streamlit works (the one thing to understand):
    Every time the user clicks or changes anything, Streamlit re-runs this
    whole file from top to bottom. Widgets (sliders, selects) return their
    current value. @st.cache_data stops slow steps (loading, cleaning,
    model fitting) from re-running when their inputs haven't changed.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src import charts
from src.anomaly import anomaly_table, detect_anomalies
from src.data_pipeline import RAW_PATH, clean, daily_series, load_raw, summary_by
from src.forecasting import forecast_series, monthly_forecast_table
from src.kpis import compute_kpis, format_inr, monthly_trend, pct_change, previous_period, top_products
from src.report import build_excel_report

st.set_page_config(page_title="Sales Analytics Dashboard", page_icon="▪", layout="wide")

# Minimal dark styling on top of the dark theme in .streamlit/config.toml
st.markdown(
    """
    <style>
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden; height: 0;}
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
    h1 {font-weight: 600; letter-spacing: -0.02em; font-size: 1.9rem !important;}
    h2, h3 {font-weight: 500; letter-spacing: -0.01em; font-size: 1.05rem !important; color: #c9c9cf;}
    [data-testid="stMetric"] {
        background: #141417; border: 1px solid #222226; border-radius: 10px; padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] p {color: #8b8b93; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em;}
    [data-testid="stMetricValue"] {font-weight: 500; font-size: 1.6rem;}
    [data-testid="stSidebar"] {background: #0a0a0c; border-right: 1px solid #1c1c20;}
    [data-testid="stSidebar"] h1 {font-size: 1.05rem !important; letter-spacing: 0.02em;}
    .stTabs [data-baseweb="tab-list"] {gap: 1.6rem; border-bottom: 1px solid #222226;}
    .stTabs [data-baseweb="tab"] {padding: 0 0 10px 0; color: #8b8b93;}
    .stTabs [aria-selected="true"] {color: #ececee;}
    [data-testid="stDataFrame"] {border: 1px solid #222226; border-radius: 10px;}
    .stDownloadButton button, .stButton button {border: 1px solid #2e2e33; background: #141417;}
    .stDownloadButton button:hover {border-color: #338ced; color: #ececee;}
    hr {border-color: #1c1c20;}
    [data-testid="stMultiSelectTagsContainer"] [data-tag] {
        background-color: #1c1c21 !important; border: 1px solid #2e2e33; color: #c9c9cf !important;
    }
    [data-testid="stMultiSelectTagsContainer"] [data-tag] * {color: #c9c9cf !important;}
    [data-testid="stMultiSelectTagsContainer"] [data-tag] button {color: #6b6b72 !important;}
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="input"],
    [data-testid="stFileUploaderDropzone"] {background-color: #111114 !important; border-color: #222226 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ Data
@st.cache_data(show_spinner="Cleaning data…")
def get_data(file_bytes: bytes | None):
    """Run the pipeline on an uploaded CSV, or on the bundled sample data."""
    if file_bytes is None:
        if not RAW_PATH.exists():
            from scripts.generate_data import generate
            RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
            generate().to_csv(RAW_PATH, index=False)
        raw = load_raw(RAW_PATH)
    else:
        from io import BytesIO
        raw = load_raw(BytesIO(file_bytes))
    df, report = clean(raw)
    return df, report.to_frame(), report.rows_in, report.rows_out


@st.cache_data(show_spinner="Fitting forecast model…")
def get_forecast(series: pd.Series, horizon: int):
    return forecast_series(series, horizon=horizon)


@st.cache_data(show_spinner="Scanning for anomalies…")
def get_anomalies(df: pd.DataFrame, z: float, contamination: float):
    return detect_anomalies(df, z_threshold=z, contamination=contamination)


# --------------------------------------------------------------- Sidebar
st.sidebar.title("Sales Analytics")
uploaded = st.sidebar.file_uploader(
    "Upload your own sales CSV (optional)", type="csv",
    help="Needs the same columns as the sample: order_id, order_date, customer_id, region, "
         "channel, category, product, units, unit_price, discount, unit_cost",
)
try:
    df_all, clean_report, rows_in, rows_out = get_data(uploaded.getvalue() if uploaded else None)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.sidebar.caption(f"Using **{'uploaded file' if uploaded else 'sample dataset'}** · {rows_out:,} clean orders")
st.sidebar.divider()
st.sidebar.subheader("Filters")

min_d, max_d = df_all["order_date"].min().date(), df_all["order_date"].max().date()
date_range = st.sidebar.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
if not isinstance(date_range, tuple) or len(date_range) != 2:
    st.info("Pick an end date to apply the date range.")
    st.stop()
start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])


def multiselect(label: str, col: str) -> list[str]:
    options = sorted(df_all[col].unique())
    return st.sidebar.multiselect(label, options, default=options)


regions = multiselect("Region", "region")
channels = multiselect("Channel", "channel")
categories = multiselect("Category", "category")

dim_mask = (
    df_all["region"].isin(regions) & df_all["channel"].isin(channels) & df_all["category"].isin(categories)
)
df_dims = df_all[dim_mask]                                   # dimension filters only
in_range = (df_dims["order_date"] >= start) & (df_dims["order_date"] < end + pd.Timedelta(days=1))
df = df_dims[in_range]                                       # dimension + date filters

if df.empty:
    st.warning("No orders match these filters. Widen the selection in the sidebar.")
    st.stop()

# ------------------------------------------------------------------ Header
st.title("Sales Analytics Dashboard")
st.caption(f"{start:%d %b %Y} – {end:%d %b %Y} · {len(df):,} orders in view")

tab_overview, tab_breakdown, tab_forecast, tab_anomaly, tab_data = st.tabs(
    ["Overview", "Breakdown", "Forecast", "Anomalies", "Data & Export"]
)

# ---------------------------------------------------------------- Overview
with tab_overview:
    k = compute_kpis(df)
    prev = previous_period(df_dims, start, end)
    kp = compute_kpis(prev) if not prev.empty else None

    def delta(cur, old, suffix="%"):
        if kp is None:
            return None
        ch = pct_change(cur, old)
        return None if ch is None else f"{ch:+.1f}{suffix}"

    c = st.columns(6)
    c[0].metric("Revenue", format_inr(k.revenue), delta(k.revenue, kp.revenue if kp else 0))
    c[1].metric("Profit", format_inr(k.profit), delta(k.profit, kp.profit if kp else 0))
    c[2].metric("Margin", f"{k.margin_pct:.1f}%",
                None if kp is None else f"{k.margin_pct - kp.margin_pct:+.1f} pts")
    c[3].metric("Orders", f"{k.orders:,}", delta(k.orders, kp.orders if kp else 0))
    c[4].metric("Avg order value", format_inr(k.aov), delta(k.aov, kp.aov if kp else 0))
    c[5].metric("Customers", f"{k.customers:,}", delta(k.customers, kp.customers if kp else 0))
    if kp is None:
        st.caption("No earlier data of the same length, so no comparison is shown.")
    else:
        st.caption("Changes compare with the period of the same length just before the selected dates.")

    monthly = monthly_trend(df)
    st.subheader("Monthly revenue and profit")
    st.plotly_chart(charts.monthly_revenue_profit(monthly), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Revenue trend by category")
        st.plotly_chart(charts.trend_by_dimension(df, "category"), width="stretch")
    with right:
        st.subheader("Top 10 products")
        tp = top_products(df, 10)
        tp["share_%"] = (100 * tp["revenue"] / df["revenue"].sum()).round(1)
        tp["margin_%"] = (100 * tp["profit"] / tp["revenue"]).round(1)
        st.plotly_chart(charts.ranked_bar(tp, "product"), width="stretch")

# --------------------------------------------------------------- Breakdown
with tab_breakdown:
    labels = {"Region": "region", "Channel": "channel", "Category": "category", "Product": "product"}
    choice = st.radio("Break down by", list(labels), horizontal=True)
    dim = labels[choice]
    summary = summary_by(df, dim)

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(charts.ranked_bar(summary, dim, height=max(300, 45 * len(summary))),
                        width="stretch")
    with right:
        st.dataframe(
            summary, hide_index=True, width="stretch",
            column_config={
                "revenue": st.column_config.NumberColumn("Revenue (₹)", format="localized"),
                "profit": st.column_config.NumberColumn("Profit (₹)", format="localized"),
                "orders": st.column_config.NumberColumn("Orders", format="localized"),
                "units": st.column_config.NumberColumn("Units", format="localized"),
                "margin_%": st.column_config.NumberColumn("Margin %", format="%.1f%%"),
                "share_%": st.column_config.ProgressColumn("Share", format="%.1f%%", min_value=0, max_value=100),
            },
        )
    if dim != "product":
        st.subheader(f"Monthly revenue by {choice.lower()}")
        st.plotly_chart(charts.trend_by_dimension(df, dim), width="stretch")

# ---------------------------------------------------------------- Forecast
with tab_forecast:
    st.markdown(
        "Forecasts daily sales with **Holt-Winters exponential smoothing** (level + trend + weekly "
        "seasonality). The model is trained on the filters you've picked and the dates up to the end of your range."
    )
    a, b = st.columns(2)
    metric = a.selectbox("What to forecast", ["Revenue", "Orders"])
    horizon = b.slider("Days ahead", 14, 120, 60, step=7)

    # Forecast uses all history up to the selected end date (more history = better model)
    hist_df = df_dims[df_dims["order_date"] < end + pd.Timedelta(days=1)]
    if metric == "Revenue":
        series = daily_series(hist_df, "revenue")
        prefix = "₹"
    else:
        series = hist_df.groupby(hist_df["order_date"].dt.normalize())["order_id"].nunique()
        series = series.reindex(pd.date_range(series.index.min(), series.index.max()), fill_value=0)
        prefix = ""

    if len(series) < 120:
        st.warning("Need at least 120 days of history to forecast. Widen the date range.")
    else:
        result = get_forecast(series, horizon)
        m1, m2, m3 = st.columns(3)
        total = result.forecast.sum()
        m1.metric(f"Forecast total, next {horizon} days",
                  format_inr(total) if prefix else f"{total:,.0f}")
        m2.metric("Model error (MAPE, last 8 weeks)", f"{result.backtest_mape:.1f}%")
        improvement = result.baseline_mape - result.backtest_mape
        m3.metric("Naive baseline error", f"{result.baseline_mape:.1f}%",
                  f"model is {abs(improvement):.1f} pts {'better' if improvement > 0 else 'worse'}",
                  delta_color="normal" if improvement > 0 else "inverse")

        st.plotly_chart(charts.forecast_chart(result, unit_prefix=prefix), width="stretch")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Backtest: how the model did on the last 8 weeks it hadn't seen")
            st.plotly_chart(charts.backtest_chart(result, unit_prefix=prefix), width="stretch")
        with right:
            st.subheader("Monthly forecast")
            st.dataframe(monthly_forecast_table(result), width="stretch",
                         column_config={c: st.column_config.NumberColumn(c.title() + (" (₹)" if prefix else ""), format="localized")
                                        for c in ["forecast", "lower", "upper"]})
        st.caption("MAPE = average % gap between predicted and actual. The baseline simply repeats "
                   "last week; a model is only worth using if it beats it.")

# --------------------------------------------------------------- Anomalies
with tab_anomaly:
    st.markdown(
        "Flags days where revenue was unusually high or low, using two methods: a **robust z-score** "
        "against the same weekday in recent weeks, and an **Isolation Forest** model. "
        "Days caught by both are high-confidence."
    )
    a, b = st.columns(2)
    z = a.slider("Z-score threshold (higher = fewer flags)", 2.0, 6.0, 3.5, 0.5)
    contamination = b.slider("Isolation Forest: expected share of anomalies", 0.005, 0.05, 0.01, 0.005,
                             format="%.3f")
    daily = get_anomalies(df, z, contamination)
    table = anomaly_table(daily)

    m1, m2, m3 = st.columns(3)
    m1.metric("Anomalous days", len(table))
    m2.metric("High confidence", int((table["confidence"] == "High (both methods)").sum()))
    m3.metric("▼ Drops / ▲ Spikes",
              f"{(table['direction'] == 'Drop').sum()} / {(table['direction'] == 'Spike').sum()}")

    st.plotly_chart(charts.anomaly_chart(daily), width="stretch")
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "revenue": st.column_config.NumberColumn("Revenue (₹)", format="localized"),
            "expected": st.column_config.NumberColumn("Expected (₹)", format="localized"),
            "deviation_%": st.column_config.NumberColumn("Deviation", format="%+.1f%%"),
            "orders": st.column_config.NumberColumn("Orders"),
            "z_score": st.column_config.NumberColumn("Z-score", format="%.2f"),
            "date": "Date", "direction": "Direction", "confidence": "Confidence",
        },
    )

# ---------------------------------------------------------- Data & Export
with tab_data:
    st.subheader("Data quality report")
    st.caption(f"The pipeline turned {rows_in:,} raw rows into {rows_out:,} clean orders automatically.")
    st.dataframe(clean_report, hide_index=True, width="stretch")

    st.subheader("Filtered data preview")
    st.dataframe(df.head(500), hide_index=True, width="stretch",
                 column_config={"order_date": st.column_config.DateColumn("order_date", format="YYYY-MM-DD"),
                                "order_month": st.column_config.DateColumn("order_month", format="MMM YYYY")})

    st.subheader("Download")
    stamp = datetime.now().strftime("%Y%m%d")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download filtered data (CSV)", df.to_csv(index=False).encode("utf-8"),
        file_name=f"sales_filtered_{stamp}.csv", mime="text/csv", width="stretch",
    )

    k = compute_kpis(df)
    kpi_sheet = pd.DataFrame({
        "KPI": ["Period", "Revenue", "Profit", "Margin %", "Orders", "Units", "Customers", "Avg order value"],
        "Value": [f"{start:%Y-%m-%d} to {end:%Y-%m-%d}", round(k.revenue, 2), round(k.profit, 2),
                  round(k.margin_pct, 2), k.orders, k.units, k.customers, round(k.aov, 2)],
    })
    report_bytes = build_excel_report({
        "KPIs": kpi_sheet,
        "Monthly": monthly_trend(df),
        "By Region": summary_by(df, "region"),
        "By Channel": summary_by(df, "channel"),
        "By Category": summary_by(df, "category"),
        "By Product": summary_by(df, "product"),
        "Anomalies": anomaly_table(get_anomalies(df, 3.5, 0.01)),
        "Data Quality": clean_report,
    })
    d2.download_button(
        "Download full report (Excel, 8 sheets)", report_bytes,
        file_name=f"sales_report_{stamp}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
