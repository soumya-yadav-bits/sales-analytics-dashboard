"""
Data pipeline: raw export -> clean, validated table -> aggregated tables.

This is the "ETL" part of the project:
    Extract   -> load_raw()
    Transform -> clean()
    Load      -> save_processed() writes a Parquet file the app reads fast

Each cleaning step is logged in a report so you can see exactly what
changed. That report is what makes the pipeline trustworthy: nobody has
to clean the file by hand in Excel any more.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "sales_raw.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "sales_clean.parquet"

REQUIRED_COLUMNS = [
    "order_id", "order_date", "customer_id", "region", "channel",
    "category", "product", "units", "unit_price", "discount", "unit_cost",
]


@dataclass
class CleaningReport:
    """Keeps a record of every change the pipeline makes."""
    rows_in: int = 0
    rows_out: int = 0
    steps: list[tuple[str, int]] = field(default_factory=list)

    def log(self, step: str, affected: int) -> None:
        self.steps.append((step, int(affected)))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["Step", "Rows affected"])


# ---------------------------------------------------------------- Extract
def load_raw(path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Read the raw CSV (or an uploaded file-like object)."""
    df = pd.read_csv(path, dtype=str)  # read everything as text; we parse explicitly
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input file is missing required columns: {sorted(missing)}")
    return df


# -------------------------------------------------------------- Transform
def _parse_dates(s: pd.Series) -> pd.Series:
    """Handle both YYYY-MM-DD and DD/MM/YYYY in the same column."""
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(dmy)


def _parse_money(s: pd.Series) -> pd.Series:
    """'₹2,499.00' -> 2499.0"""
    cleaned = s.astype(str).str.replace(r"[^\d.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    report = CleaningReport(rows_in=len(raw))
    df = raw.copy()

    # 1. Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    report.log("Removed exact duplicate rows", before - len(df))

    # 2. Duplicate order IDs (keep first)
    before = len(df)
    df = df.drop_duplicates(subset="order_id", keep="first")
    report.log("Removed duplicate order IDs", before - len(df))

    # 3. Standardise text columns
    for col in ["region", "channel", "category", "product"]:
        original = df[col].copy()
        df[col] = df[col].str.strip().str.title()
        changed = (original.fillna("") != df[col].fillna("")).sum()
        report.log(f"Standardised text in '{col}'", changed)

    # 4. Parse dates
    df["order_date"] = _parse_dates(df["order_date"])
    bad_dates = df["order_date"].isna().sum()
    df = df.dropna(subset=["order_date"])
    report.log("Dropped rows with unparseable dates", bad_dates)

    # 5. Parse numbers
    price_text = df["unit_price"].str.contains(r"[^\d.]", regex=True, na=False).sum()
    df["unit_price"] = _parse_money(df["unit_price"])
    report.log("Converted text prices (e.g. '₹2,499.00') to numbers", price_text)
    df["unit_cost"] = _parse_money(df["unit_cost"])
    df["units"] = pd.to_numeric(df["units"], errors="coerce")

    # 6. Missing values
    n = df["discount"].isna().sum()
    df["discount"] = pd.to_numeric(df["discount"], errors="coerce").fillna(0.0)
    report.log("Filled missing discount with 0", n)

    n = df["region"].isna().sum()
    df["region"] = df["region"].fillna("Unknown")
    report.log("Filled missing region with 'Unknown'", n)

    n = df["customer_id"].isna().sum()
    df["customer_id"] = df["customer_id"].fillna("GUEST")
    report.log("Filled missing customer_id with 'GUEST'", n)

    # 7. Invalid rows
    invalid = (df["units"] <= 0) | df["units"].isna() | df["unit_price"].isna() | (df["unit_price"] <= 0)
    report.log("Dropped invalid rows (units <= 0 or bad price)", invalid.sum())
    df = df[~invalid]

    # 8. Derived business columns
    df["units"] = df["units"].astype(int)
    df["gross_revenue"] = df["units"] * df["unit_price"]
    df["revenue"] = (df["gross_revenue"] * (1 - df["discount"])).round(2)
    df["cost"] = (df["units"] * df["unit_cost"]).round(2)
    df["profit"] = (df["revenue"] - df["cost"]).round(2)
    df["order_month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()

    df = df.sort_values("order_date").reset_index(drop=True)
    report.rows_out = len(df)
    return df, report


# ------------------------------------------------------------------- Load
def save_processed(df: pd.DataFrame, path: str | Path = PROCESSED_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def run_pipeline(raw_path: str | Path = RAW_PATH) -> tuple[pd.DataFrame, CleaningReport]:
    """Full pipeline in one call."""
    raw = load_raw(raw_path)
    clean_df, report = clean(raw)
    save_processed(clean_df)
    return clean_df, report


# ------------------------------------------------------------ Aggregation
def daily_series(df: pd.DataFrame, value: str = "revenue") -> pd.Series:
    """One value per calendar day, with missing days filled as 0."""
    s = df.groupby(df["order_date"].dt.normalize())[value].sum()
    full_range = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full_range, fill_value=0).rename(value)


def summary_by(df: pd.DataFrame, dim: str) -> pd.DataFrame:
    """Revenue, profit, orders and margin per value of a dimension."""
    out = (
        df.groupby(dim)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"),
             orders=("order_id", "nunique"), units=("units", "sum"))
        .sort_values("revenue", ascending=False)
    )
    out["margin_%"] = np.where(out["revenue"] > 0, 100 * out["profit"] / out["revenue"], 0).round(1)
    out["share_%"] = (100 * out["revenue"] / out["revenue"].sum()).round(1)
    out[["revenue", "profit"]] = out[["revenue", "profit"]].round(0)
    return out.reset_index()


if __name__ == "__main__":
    data, rep = run_pipeline()
    print(rep.to_frame().to_string(index=False))
    print(f"\nRows in: {rep.rows_in:,}  ->  rows out: {rep.rows_out:,}")
    print(f"Saved to {PROCESSED_PATH}")
