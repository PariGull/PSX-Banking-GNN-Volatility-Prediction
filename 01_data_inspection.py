import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATA
# ==========================================

file_path = "data/PSX_Banking_Daily_All.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("PSX BANKING DATA INSPECTION")
print("=" * 60)

# ==========================================
# 2. BASIC INFORMATION
# ==========================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nFirst 10 Rows:")
print(df.head(10))

# ==========================================
# 3. MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMissing Values Percentage:")
print((df.isnull().sum() / len(df)) * 100)

# ==========================================
# 4. DUPLICATE ROWS
# ==========================================

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nDuplicate Company-Date Records:")

if "ticker" in df.columns and "date" in df.columns:

    print(
        df.duplicated(
            subset=["ticker", "date"]
        ).sum()
    )

# ==========================================
# 5. COMPANIES
# ==========================================

if "ticker" in df.columns:

    print("\nCompanies in Dataset:")
    print(df["ticker"].unique())

    print("\nRecords Per Company:")
    print(df["ticker"].value_counts())

# ==========================================
# 6. DATE RANGE
# ==========================================

if "date" in df.columns:

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    print("\nDate Range:")
    print("Start:", df["date"].min())
    print("End:", df["date"].max())

# ==========================================
# 7. NUMERICAL SUMMARY
# ==========================================

print("\nNumerical Statistics:")
print(df.describe())

# ==========================================
# 8. PRICE VALIDATION
# ==========================================

price_columns = [
    "open",
    "high",
    "low",
    "close"
]

for column in price_columns:

    if column in df.columns:

        print(f"\nInvalid values in {column}:")

        print(
            (df[column] <= 0).sum()
        )

# ==========================================
# 9. CHECK VOLUME
# ==========================================

if "volume" in df.columns:

    print("\nZero Volume Records:")
    print((df["volume"] == 0).sum())

    print("\nNegative Volume Records:")
    print((df["volume"] < 0).sum())

# ==========================================
# 10. COMPANY DATA QUALITY SUMMARY
# ==========================================

if "ticker" in df.columns:

    print("\nCompany Data Quality:")

    summary = df.groupby("ticker").agg(
        total_records=("date", "count"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        missing_close=("close", "count")
    )

    print(summary)

print("\nINSPECTION COMPLETED")