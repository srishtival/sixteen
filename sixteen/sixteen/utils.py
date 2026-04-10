"""
utils.py — All data loading, preprocessing, and computation logic.
Every calculation is done in pure Python/Pandas (no LLM calls).
"""

import pandas as pd
import numpy as np
import os


# ═══════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════

def load_data(file_path, candidates=None):
    """
    Load CSV data from file_path.
    Falls back to candidate paths if not found.
    """
    if os.path.exists(file_path):
        print(f"✅ Loaded data from: {file_path}")
        return pd.read_csv(file_path)

    if candidates is None:
        candidates = [
            "data/train_cleaned.csv",
            "data/cleaned_data.csv",
            "data/train_data.csv",
        ]

    for path in candidates:
        if os.path.exists(path):
            print(f"⚠️  {file_path} not found → using {path}")
            return pd.read_csv(path)

    raise FileNotFoundError(
        f"No data file found. Tried: {file_path} and {candidates}"
    )


# ═══════════════════════════════════════════
# PREPROCESSING
# ═══════════════════════════════════════════

def preprocess(df):
    """
    Normalize column names, convert types, clean strings.
    Returns the cleaned DataFrame (in-place modification).
    """
    # 1. Normalize column names → lowercase + underscores
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r'\s+', '_', regex=True)
    )

    # 2. Convert numeric columns (coerce bad values → NaN)
    numeric_cols = ['quantity', 'unit_price', 'discount_percent', 'delivery_days']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # 3. Clean string columns (strip whitespace, keep NaN as NaN)
    string_cols = [
        'product_category', 'customer_region',
        'payment_method', 'return_status', 'order_id'
    ]
    for col in string_cols:
        if col in df.columns:
            df[col] = df[col].str.strip()

    return df


# ═══════════════════════════════════════════
# Q1: Revenue per Product Category
# ═══════════════════════════════════════════

def compute_q1(df):
    """
    Revenue = quantity × unit_price × (1 − discount_percent / 100)
    Grouped by product_category, sorted DESCENDING.
    """
    required = ['quantity', 'unit_price', 'discount_percent', 'product_category']
    temp = df.dropna(subset=required).copy()

    temp['revenue'] = (
        temp['quantity']
        * temp['unit_price']
        * (1 - temp['discount_percent'] / 100)
    )

    result = (
        temp
        .groupby('product_category')['revenue']
        .sum()
        .sort_values(ascending=False)
    )
    return result


# ═══════════════════════════════════════════
# Q2: Average Delivery Days per Region
# ═══════════════════════════════════════════

def compute_q2(df):
    """
    Average delivery_days per customer_region, sorted DESCENDING.
    """
    required = ['delivery_days', 'customer_region']
    temp = df.dropna(subset=required)

    result = (
        temp
        .groupby('customer_region')['delivery_days']
        .mean()
        .sort_values(ascending=False)
    )
    return result


# ═══════════════════════════════════════════
# Q3: Data Quality Metrics
# ═══════════════════════════════════════════

def compute_q3(df_raw):
    """
    Count data quality issues on the RAW (pre-processed) DataFrame.

    Returns an OrderedDict with:
      - Duplicate Order IDs
      - Quantity Outliers  (quantity > 1000)
      - Price Format Errors  (null or non-numeric unit_price)
      - Invalid Discounts  (< 0 or > 100)
      - Total Null Cells
    """
    from collections import OrderedDict

    # 1. Duplicate Order IDs (rows whose order_id appeared before)
    dup_ids = int(df_raw['order_id'].duplicated().sum())

    # 2. Quantity Outliers: quantity > 1000
    qty = pd.to_numeric(df_raw['quantity'], errors='coerce')
    qty_outliers = int((qty > 1000).sum())

    # 3. Price Format Errors: null OR non-numeric unit_price
    up_numeric = pd.to_numeric(df_raw['unit_price'], errors='coerce')
    price_errors = int(up_numeric.isna().sum())

    # 4. Invalid Discounts: < 0 or > 100 (non-null values only)
    disc = pd.to_numeric(df_raw['discount_percent'], errors='coerce')
    invalid_disc = int(((disc < 0) | (disc > 100)).sum())

    # 5. Total Null Cells across entire DataFrame
    total_nulls = int(df_raw.isnull().sum().sum())

    return OrderedDict([
        ("Duplicate Order IDs", dup_ids),
        ("Quantity Outliers", qty_outliers),
        ("Price Format Errors", price_errors),
        ("Invalid Discounts", invalid_disc),
        ("Total Null Cells", total_nulls),
    ])


# ═══════════════════════════════════════════
# Q4: Return Rate per Payment Method
# ═══════════════════════════════════════════

def compute_q4(df):
    """
    Return rate = (returned / total) × 100  per payment_method.
    Sorted DESCENDING.
    """
    temp = df.dropna(subset=['payment_method', 'return_status']).copy()

    total = temp.groupby('payment_method')['return_status'].count()
    returned = (
        temp[temp['return_status'] == 'Returned']
        .groupby('payment_method')['return_status']
        .count()
    )

    # Fill methods with zero returns, avoid division by zero
    rate = (returned.reindex(total.index, fill_value=0) / total * 100).fillna(0)
    rate = rate.sort_values(ascending=False)
    return rate


# ═══════════════════════════════════════════
# Q5: Key Insights (helper)
# ═══════════════════════════════════════════

def extract_key_insights(q1, q2, q4):
    """Pull the top values from Q1, Q2, Q4 for the summary."""
    return {
        "top_category":      q1.index[0]  if len(q1) > 0 else "Unknown",
        "top_revenue":       f"{q1.iloc[0]:.2f}" if len(q1) > 0 else "0.00",
        "slow_region":       q2.index[0]  if len(q2) > 0 else "Unknown",
        "slow_days":         f"{q2.iloc[0]:.2f}" if len(q2) > 0 else "0.00",
        "high_return_method": q4.index[0] if len(q4) > 0 else "Unknown",
        "high_return_rate":  f"{q4.iloc[0]:.2f}" if len(q4) > 0 else "0.00",
    }


def generate_q5_fallback(q1, q2, q4):
    """
    Template-based Q5 (used if LLM/CrewAI fails).
    Exactly 3 sentences.
    """
    info = extract_key_insights(q1, q2, q4)
    s1 = (f"{info['top_category']} generated the highest revenue of "
          f"{info['top_revenue']}, making it the top-performing product category.")
    s2 = (f"{info['slow_region']} had the slowest average delivery time of "
          f"{info['slow_days']} days, indicating potential logistics challenges.")
    s3 = (f"{info['high_return_method']} had the highest return rate at "
          f"{info['high_return_rate']}%, suggesting issues with this payment channel.")
    return f"{s1} {s2} {s3}"


# ═══════════════════════════════════════════
# OUTPUT FORMATTER
# ═══════════════════════════════════════════

def format_output(q1, q2, q3, q4, q5):
    """
    Build the EXACT required plain-text output (Q1–Q5).
    No markdown, no extra text.
    """
    lines = []

    # Q1
    lines.append("Q1:")
    for cat, val in q1.items():
        lines.append(f"{cat}: {val:.2f}")

    lines.append("")

    # Q2
    lines.append("Q2:")
    for region, val in q2.items():
        lines.append(f"{region}: {val:.2f}")

    lines.append("")

    # Q3
    lines.append("Q3:")
    for key, val in q3.items():
        lines.append(f"{key}: {val}")

    lines.append("")

    # Q4
    lines.append("Q4:")
    for method, val in q4.items():
        lines.append(f"{method}: {val:.2f}%")

    lines.append("")

    # Q5
    lines.append("Q5:")
    lines.append(q5)

    return "\n".join(lines)