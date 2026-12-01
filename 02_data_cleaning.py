import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD ORIGINAL DATA
# ==========================================

df = pd.read_csv("data/PSX_Banking_Daily_All.csv")

print("Original shape:", df.shape)

# ==========================================
# 2. CONVERT DATA TYPES
# ==========================================

df["date"] = pd.to_datetime(df["date"])

numeric_columns = [
    "open",
    "high",
    "low",
    "close",
    "volume"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# ==========================================
# 3. SORT DATA
# ==========================================

df = df.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

# ==========================================
# 4. CHECK DUPLICATES
# ==========================================

df = df.drop_duplicates(
    subset=["ticker", "date"]
)

# ==========================================
# 5. CHECK INVALID PRICE RECORDS
# ==========================================

invalid_prices = df[
    (df["open"] <= 0) |
    (df["high"] <= 0) |
    (df["low"] <= 0) |
    (df["close"] <= 0)
]

print("\nInvalid price records:", len(invalid_prices))

# ==========================================
# 6. CHECK OHLC LOGIC
# ==========================================

invalid_ohlc = df[
    (df["high"] < df["low"]) |
    (df["high"] < df["open"]) |
    (df["high"] < df["close"]) |
    (df["low"] > df["open"]) |
    (df["low"] > df["close"])
]

print("Invalid OHLC records:", len(invalid_ohlc))

# ==========================================
# 7. CHECK VOLUME
# ==========================================

invalid_volume = df[df["volume"] < 0]

print("Invalid volume records:", len(invalid_volume))

# ==========================================
# 8. CHECK ANOMALIES
# ==========================================

print("\nAnomaly records:")

if "is_anomaly" in df.columns:

    print(df["is_anomaly"].value_counts())

    anomaly_data = df[
        df["is_anomaly"] == True
    ]

    print("\nAnomalies by company:")

    print(
        anomaly_data["ticker"].value_counts()
    )

    anomaly_data.to_csv(
        "data/anomaly_records.csv",
        index=False
    )

# ==========================================
# 9. RECOMPUTE DAILY RETURNS
# ==========================================

df["daily_return"] = (
    df.groupby("ticker")["close"]
    .pct_change()
)

# ==========================================
# 10. RECOMPUTE 21-DAY ROLLING VOLATILITY
# ==========================================

df["rolling_volatility_21d"] = (
    df.groupby("ticker")["daily_return"]
    .transform(
        lambda x: x.rolling(
            window=21,
            min_periods=21
        ).std() * np.sqrt(21)
    )
)

# ==========================================
# 11. SAVE CLEAN DATA
# ==========================================

df.to_csv(
    "data/PSX_Banking_Clean.csv",
    index=False
)

# ==========================================
# 12. FINAL REPORT
# ==========================================

print("\n" + "=" * 50)
print("CLEANING COMPLETED")
print("=" * 50)

print("\nFinal shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nCompany counts:")
print(df["ticker"].value_counts())

print("\nSaved file:")
print("data/PSX_Banking_Clean.csv")