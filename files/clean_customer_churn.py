"""
Data Cleaning & Structural Validation
Dataset: customer_churn_sample.csv

Pipeline:
1. Load raw data
2. Standardize column headers
3. Check / drop duplicate records
4. Check & handle missing values (documented reasoning)
5. Validate & coerce data types
6. Standardize categorical string values (trim/case) and date formats (if any)
7. Cross-field consistency check (TotalCharges vs MonthlyCharges * TenureMonths)
8. Export cleaned CSV + QA log
"""

import pandas as pd
import numpy as np

RAW_PATH = "/mnt/user-data/uploads/customer_churn_sample.csv"
CLEAN_PATH = "/mnt/user-data/outputs/customer_churn_clean.csv"
LOG_PATH = "/mnt/user-data/outputs/data_cleaning_log.txt"

log_lines = []


def log(msg):
    print(msg)
    log_lines.append(str(msg))


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW_PATH)
log(f"Loaded raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")
log(f"Raw columns: {list(df.columns)}")

# ---------------------------------------------------------------------------
# 2. Standardize column headers -> snake_case
# ---------------------------------------------------------------------------
def to_snake_case(col):
    out = []
    for i, ch in enumerate(col):
        if ch.isupper() and i != 0 and not col[i - 1].isupper():
            out.append("_")
        out.append(ch.lower())
    return "".join(out)

df.columns = [to_snake_case(c.strip()) for c in df.columns]
log(f"Standardized column headers: {list(df.columns)}")

# ---------------------------------------------------------------------------
# 3. Duplicate records
# ---------------------------------------------------------------------------
full_dupes = df.duplicated().sum()
id_dupes = df["customer_id"].duplicated().sum()
log(f"Full-row duplicates found: {full_dupes}")
log(f"Duplicate customer_id values found: {id_dupes}")

if full_dupes > 0:
    df = df.drop_duplicates()
    log(f"-> Dropped {full_dupes} full-row duplicate(s).")
if id_dupes > 0:
    # Keep first occurrence per customer_id (documented assumption:
    # first record is the authoritative one, later rows treated as re-submissions)
    before = len(df)
    df = df.drop_duplicates(subset="customer_id", keep="first")
    log(f"-> Dropped {before - len(df)} duplicate customer_id row(s), kept first occurrence.")
if full_dupes == 0 and id_dupes == 0:
    log("-> No duplicates present. No rows dropped.")

# ---------------------------------------------------------------------------
# 4. Missing values
# ---------------------------------------------------------------------------
null_counts = df.isnull().sum()
log("Missing value counts per column:")
log(null_counts.to_string())

numeric_cols = ["age", "tenure_months", "monthly_charges", "total_charges", "support_tickets"]
categorical_cols = ["gender", "subscription_type", "contract_type", "payment_method", "churn"]

for col in numeric_cols:
    if col in df.columns and df[col].isnull().any():
        median_val = df[col].median()
        n = df[col].isnull().sum()
        df[col] = df[col].fillna(median_val)
        log(f"-> Imputed {n} missing value(s) in '{col}' with median ({median_val}). "
            f"Reasoning: median is robust to outliers for a right-skewed billing/usage field.")

for col in categorical_cols:
    if col in df.columns and df[col].isnull().any():
        n = df[col].isnull().sum()
        df[col] = df[col].fillna("Unknown")
        log(f"-> Filled {n} missing value(s) in '{col}' with 'Unknown'. "
            f"Reasoning: preserves the row for analysis rather than dropping it; "
            f"'Unknown' is analyzed as its own category.")

# Drop rows missing the primary key or target label (cannot be usefully imputed)
critical_cols = [c for c in ["customer_id", "churn"] if c in df.columns]
before = len(df)
df = df.dropna(subset=critical_cols)
dropped_critical = before - len(df)
if dropped_critical:
    log(f"-> Dropped {dropped_critical} row(s) missing customer_id or churn "
        f"(no reliable way to impute an identifier or the target label).")
else:
    log("-> No rows missing customer_id or churn.")

if null_counts.sum() == 0:
    log("-> Dataset had zero missing values; no imputation was necessary.")

# ---------------------------------------------------------------------------
# 5. Data type validation / coercion
# ---------------------------------------------------------------------------
expected_types = {
    "customer_id": str,
    "gender": str,
    "age": "int",
    "tenure_months": "int",
    "subscription_type": str,
    "monthly_charges": "float",
    "total_charges": "float",
    "contract_type": str,
    "support_tickets": "int",
    "payment_method": str,
    "churn": str,
}

for col, expected in expected_types.items():
    if col not in df.columns:
        continue
    if expected == "int":
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = coerced.isnull() & df[col].notnull()
        if bad.any():
            log(f"-> WARNING: {bad.sum()} non-numeric value(s) in '{col}' coerced to NaN.")
        df[col] = coerced.round().astype("Int64")
    elif expected == "float":
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = coerced.isnull() & df[col].notnull()
        if bad.any():
            log(f"-> WARNING: {bad.sum()} non-numeric value(s) in '{col}' coerced to NaN.")
        df[col] = coerced.astype(float).round(2)
    else:
        df[col] = df[col].astype(str).str.strip()

log("Data types after validation:")
log(df.dtypes.to_string())

# ---------------------------------------------------------------------------
# 6. Standardize categorical strings
# ---------------------------------------------------------------------------
df["gender"] = df["gender"].str.title()
df["subscription_type"] = df["subscription_type"].str.title()
df["contract_type"] = df["contract_type"].str.replace("-", " ").str.title().str.replace(" ", "-")
df["payment_method"] = df["payment_method"].str.title()
df["churn"] = df["churn"].str.title()
df["customer_id"] = df["customer_id"].str.upper()
log("Standardized categorical text fields (Title Case) and customer_id (UPPER).")

# No date columns present in this sample; step included for pipeline completeness.
date_cols = [c for c in df.columns if "date" in c]
if date_cols:
    for c in date_cols:
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d")
    log(f"Standardized date columns to YYYY-MM-DD: {date_cols}")
else:
    log("No date columns present in this dataset.")

# ---------------------------------------------------------------------------
# 7. Cross-field consistency check: total_charges ~= monthly_charges * tenure_months
# ---------------------------------------------------------------------------
if {"monthly_charges", "tenure_months", "total_charges"}.issubset(df.columns):
    expected_total = (df["monthly_charges"] * df["tenure_months"]).round(2)
    mismatch = (expected_total - df["total_charges"]).abs() > 0.01
    log(f"Rows where total_charges != monthly_charges * tenure_months: {mismatch.sum()}")
    if mismatch.sum() > 0:
        log(df.loc[mismatch, ["customer_id", "monthly_charges", "tenure_months", "total_charges"]].to_string())

# Range sanity checks
for col, lo, hi in [("age", 0, 120), ("tenure_months", 0, 600), ("support_tickets", 0, 1000)]:
    if col in df.columns:
        out_of_range = ~df[col].between(lo, hi)
        if out_of_range.any():
            log(f"-> WARNING: {out_of_range.sum()} value(s) in '{col}' outside plausible range [{lo}, {hi}].")

# ---------------------------------------------------------------------------
# 8. Export
# ---------------------------------------------------------------------------
import os
os.makedirs("/mnt/user-data/outputs", exist_ok=True)
df.to_csv(CLEAN_PATH, index=False)
log(f"\nFinal cleaned dataset: {df.shape[0]} rows, {df.shape[1]} columns")
log(f"Saved cleaned CSV to: {CLEAN_PATH}")

with open(LOG_PATH, "w") as f:
    f.write("\n".join(log_lines))

print(f"\nLog written to: {LOG_PATH}")
