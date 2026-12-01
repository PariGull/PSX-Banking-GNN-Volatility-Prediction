# ============================================================
# 04_FEATURE_ENGINEERING.PY
# PSX Banking GNN - Feature Engineering
# ============================================================

import pandas as pd
import numpy as np
import os

print("=" * 60)
print("PSX BANKING - FEATURE ENGINEERING")
print("=" * 60)

# ------------------------------------------------------------
# 1. LOAD CLEANED DATA
# ------------------------------------------------------------

input_file = "data/PSX_Banking_Clean.csv"

df = pd.read_csv(input_file)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

print("\nDataset loaded successfully")
print("Original shape:", df.shape)


# ------------------------------------------------------------
# 2. CREATE FEATURES
# ------------------------------------------------------------

# Features are calculated separately for each bank.

# Daily return
df["daily_return"] = df.groupby("ticker")["close"].pct_change()

# 5-day average return
df["return_mean_5d"] = (
    df.groupby("ticker")["daily_return"]
    .transform(lambda x: x.rolling(5).mean())
)

# 30-day average return
df["return_mean_30d"] = (
    df.groupby("ticker")["daily_return"]
    .transform(lambda x: x.rolling(30).mean())
)

# 30-day historical volatility
df["volatility_30d"] = (
    df.groupby("ticker")["daily_return"]
    .transform(lambda x: x.rolling(30).std())
    * np.sqrt(21)
)

# 21-day historical volatility
df["volatility_21d"] = (
    df.groupby("ticker")["daily_return"]
    .transform(lambda x: x.rolling(21).std())
    * np.sqrt(21)
)

# 30-day average trading volume
df["volume_mean_30d"] = (
    df.groupby("ticker")["volume"]
    .transform(lambda x: x.rolling(30).mean())
)

# Daily price range
df["daily_price_range"] = (
    (df["high"] - df["low"]) / df["close"]
)

# Daily price change
df["price_change"] = (
    (df["close"] - df["open"]) / df["open"]
)

# Volume change
df["volume_change"] = (
    df.groupby("ticker")["volume"]
    .pct_change()
)

# Calendar features
df["month"] = df["date"].dt.month

df["day_of_week"] = df["date"].dt.dayofweek


# ------------------------------------------------------------
# 3. CREATE TARGET VARIABLE
# ------------------------------------------------------------

# Target:
# Volatility over the NEXT 21 trading days
#
# We use future daily returns ONLY to create the target.
# They will NOT be used as input features.

future_returns = pd.DataFrame(index=df.index)

for i in range(1, 22):

    future_returns[f"day_{i}"] = (
        df.groupby("ticker")["daily_return"].shift(-i)
    )

# Standard deviation of future 21 daily returns
df["future_21d_volatility"] = (
    future_returns.std(axis=1)
    * np.sqrt(21)
)

# Ensure all 21 future days are available
valid_future_days = future_returns.notna().sum(axis=1)

df.loc[
    valid_future_days != 21,
    "future_21d_volatility"
] = np.nan

# Future target date (21 trading days ahead)
df["target_date"] = (
    df.groupby("ticker")["date"].shift(-21)
)

# ------------------------------------------------------------
# 4. SELECT MODEL FEATURES
# ------------------------------------------------------------

feature_columns = [
    "daily_return",
    "return_mean_5d",
    "return_mean_30d",
    "volatility_21d",
    "volatility_30d",
    "volume",
    "volume_mean_30d",
    "volume_change",
    "daily_price_range",
    "price_change",
    "month",
    "day_of_week",
    "is_anomaly"
]

target_column = "future_21d_volatility"


# ------------------------------------------------------------
# 5. REMOVE ROWS WITH MISSING VALUES
# ------------------------------------------------------------

df_model = df.dropna(
    subset=feature_columns + [target_column]
).copy()

# Remove infinite values
df_model = df_model.replace(
    [np.inf, -np.inf],
    np.nan
)

df_model = df_model.dropna(
    subset=feature_columns + [target_column]
)

print("\nFeature engineering completed")

print("Final dataset shape:", df_model.shape)

print("\nNumber of banks:", df_model["ticker"].nunique())

print("\nFeatures used:")
for feature in feature_columns:
    print("-", feature)

print("\nTarget variable:", target_column)


# ------------------------------------------------------------
# 6. SAVE FEATURE-ENGINEERED DATA
# ------------------------------------------------------------

os.makedirs("data", exist_ok=True)

output_file = "data/PSX_Banking_Feature_Engineered.csv"

df_model.to_csv(output_file, index=False)

print("\nFile saved successfully:")
print(output_file)


# ------------------------------------------------------------
# 7. DISPLAY DATASET INFORMATION
# ------------------------------------------------------------

print("\nFirst 5 rows:")

print(
    df_model[
        ["date", "ticker", "close",
         "volatility_21d", "volatility_30d",
         "future_21d_volatility"]
    ].head()
)

print("\nRows per bank:")

print(df_model.groupby("ticker").size())

print("\nTarget variable statistics:")

print(df_model[target_column].describe())

print("\nMissing values:")

print(df_model[feature_columns + [target_column]].isnull().sum())

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
print("=" * 60)