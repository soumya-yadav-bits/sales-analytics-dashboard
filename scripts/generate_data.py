"""
Generate a realistic synthetic sales dataset.

Why synthetic? It lets us control the "truth": we know the trend, the
seasonality, and exactly where we planted anomalies, so we can check that
the forecasting and anomaly detection actually find them.

The output is deliberately a bit messy (duplicates, missing values, mixed
formats) because real exports always are, and cleaning them is the job of
the data pipeline.

Usage:
    python scripts/generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = "2024-01-01"
END = "2025-12-31"
BASE_ORDERS_PER_DAY = 120

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "sales_raw.csv"

# Product catalogue: category -> list of (product name, base price, cost ratio)
CATALOGUE = {
    "Electronics": [
        ("Wireless Earbuds", 2499, 0.55),
        ("Smartwatch", 7999, 0.60),
        ("Bluetooth Speaker", 3499, 0.50),
        ("Power Bank", 1499, 0.45),
    ],
    "Home & Kitchen": [
        ("Air Fryer", 5999, 0.58),
        ("Mixer Grinder", 3299, 0.55),
        ("Water Bottle", 499, 0.35),
        ("Cookware Set", 4499, 0.52),
    ],
    "Fashion": [
        ("Running Shoes", 2999, 0.40),
        ("Denim Jacket", 2199, 0.38),
        ("Cotton T-Shirt", 599, 0.30),
        ("Backpack", 1799, 0.42),
    ],
    "Beauty": [
        ("Face Serum", 899, 0.30),
        ("Sunscreen", 549, 0.28),
        ("Hair Dryer", 1999, 0.50),
    ],
}
CATEGORY_WEIGHTS = {"Electronics": 0.30, "Home & Kitchen": 0.25, "Fashion": 0.30, "Beauty": 0.15}

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.28, 0.30, 0.17, 0.25]

CHANNELS = ["Website", "Mobile App", "Marketplace", "Retail Store"]
CHANNEL_WEIGHTS = [0.30, 0.35, 0.20, 0.15]

# Planted anomalies: date -> multiplier on number of orders
# (>1 = spike, <1 = drop). The anomaly detector should find these.
PLANTED_ANOMALIES = {
    "2024-03-15": 2.6,   # flash sale
    "2024-07-04": 0.25,  # website outage
    "2024-11-29": 3.0,   # Black Friday style mega sale
    "2025-02-10": 0.30,  # payment gateway failure
    "2025-06-21": 2.4,   # viral social media post
    "2025-09-12": 0.20,  # warehouse strike
}


def daily_demand_multiplier(dates: pd.DatetimeIndex) -> np.ndarray:
    """Trend x yearly seasonality x weekly pattern x festive bump."""
    t = np.arange(len(dates))
    trend = 1 + 0.35 * t / len(dates)  # ~35% growth over two years

    day_of_year = dates.dayofyear.to_numpy()
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25)

    weekly_pattern = {0: 0.92, 1: 0.90, 2: 0.95, 3: 1.00, 4: 1.08, 5: 1.18, 6: 1.12}
    weekly = np.array([weekly_pattern[d] for d in dates.dayofweek])

    # Festive season (roughly Diwali to New Year) gets a lift
    festive = np.where((dates.month == 10) | (dates.month == 11), 1.25, 1.0)
    festive = np.where(dates.month == 12, festive * 1.10, festive)

    return trend * yearly * weekly * festive


def generate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END, freq="D")
    expected = BASE_ORDERS_PER_DAY * daily_demand_multiplier(dates)

    for d, mult in PLANTED_ANOMALIES.items():
        expected[dates.get_loc(pd.Timestamp(d))] *= mult

    orders_per_day = rng.poisson(expected)

    # Flatten the catalogue for sampling
    products = []
    for cat, items in CATALOGUE.items():
        for name, price, cost_ratio in items:
            products.append((cat, name, price, cost_ratio))
    prod_weights = np.array(
        [CATEGORY_WEIGHTS[p[0]] / len(CATALOGUE[p[0]]) for p in products]
    )
    prod_weights /= prod_weights.sum()

    n = int(orders_per_day.sum())
    order_dates = np.repeat(dates.to_numpy(), orders_per_day)
    prod_idx = rng.choice(len(products), size=n, p=prod_weights)

    category = np.array([products[i][0] for i in prod_idx])
    product = np.array([products[i][1] for i in prod_idx])
    base_price = np.array([products[i][2] for i in prod_idx], dtype=float)
    cost_ratio = np.array([products[i][3] for i in prod_idx])

    # Prices drift a little (+/- 5%) and rise ~4% a year
    years_in = (order_dates - np.datetime64(START)).astype("timedelta64[D]").astype(int) / 365.25
    unit_price = np.round(base_price * (1 + 0.04 * years_in) * rng.uniform(0.95, 1.05, n), 2)

    units = rng.choice([1, 1, 1, 1, 2, 2, 3, 4], size=n)
    discount = rng.choice([0, 0, 0, 0.05, 0.10, 0.15, 0.20], size=n)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:07d}" for i in range(1, n + 1)],
            "order_date": pd.to_datetime(order_dates),
            "customer_id": [f"CUST-{c:05d}" for c in rng.integers(1, 18000, n)],
            "region": rng.choice(REGIONS, size=n, p=REGION_WEIGHTS),
            "channel": rng.choice(CHANNELS, size=n, p=CHANNEL_WEIGHTS),
            "category": category,
            "product": product,
            "units": units,
            "unit_price": unit_price,
            "discount": discount,
            "unit_cost": np.round(base_price * cost_ratio, 2),
        }
    )
    return _make_messy(df, rng)


def _make_messy(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject the kind of problems real exports have."""
    df = df.copy()
    n = len(df)

    # 1. Mixed date formats (some rows exported as DD/MM/YYYY strings)
    df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d")
    idx = rng.choice(n, size=int(n * 0.03), replace=False)
    df.loc[idx, "order_date"] = pd.to_datetime(df.loc[idx, "order_date"]).dt.strftime("%d/%m/%Y")

    # 2. Inconsistent text casing / whitespace in categorical columns
    idx = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[idx, "region"] = df.loc[idx, "region"].str.upper() + " "
    idx = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[idx, "channel"] = " " + df.loc[idx, "channel"].str.lower()

    # 3. Missing values
    for col, frac in [("region", 0.005), ("discount", 0.01), ("customer_id", 0.004)]:
        idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    # 4. Prices stored as text with currency symbols
    df["unit_price"] = df["unit_price"].astype(object)
    idx = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[idx, "unit_price"] = ["₹" + f"{v:,.2f}" for v in df.loc[idx, "unit_price"].astype(float)]

    # 5. Bad rows: zero / negative units (test orders, data entry errors)
    idx = rng.choice(n, size=int(n * 0.003), replace=False)
    df.loc[idx, "units"] = rng.choice([0, -1], size=len(idx))

    # 6. Exact duplicate rows (export ran twice for some batches)
    dupes = df.sample(frac=0.01, random_state=1)
    df = pd.concat([df, dupes], ignore_index=True)

    return df.sample(frac=1, random_state=2).reset_index(drop=True)


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(data):,} rows to {OUT_PATH}")
