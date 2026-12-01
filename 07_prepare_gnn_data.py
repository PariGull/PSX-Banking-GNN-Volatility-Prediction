
# ============================================================
# 07_PREPARE_GNN_DATA.PY
# PSX Banking GNN - Prepare Node Features
# ============================================================

import pandas as pd
import numpy as np
import os

print("=" * 60)
print("PSX BANKING - PREPARING GNN DATA")
print("=" * 60)

# ------------------------------------------------------------
# 1. LOAD TRAINING AND TESTING DATA
# ------------------------------------------------------------

train = pd.read_csv("data/splits/PSX_Banking_Train.csv")
test = pd.read_csv("data/splits/PSX_Banking_Test.csv")

train["date"] = pd.to_datetime(train["date"])
test["date"] = pd.to_datetime(test["date"])

print("\nTraining shape:", train.shape)
print("Testing shape:", test.shape)


# ------------------------------------------------------------
# 2. LOAD NODE MAPPING
# ------------------------------------------------------------

nodes = pd.read_csv("data/graph/node_mapping.csv")

tickers = nodes["ticker"].tolist()

print("\nNumber of nodes:", len(tickers))
print("Banks:", tickers)


# ------------------------------------------------------------
# 3. SELECT NODE FEATURES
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
# 4. PREPARE DATA FOR EACH DATE
# ------------------------------------------------------------

def prepare_snapshots(data, dataset_name):

    data = data.sort_values(
        ["date", "ticker"]
    ).copy()

    # Keep dates containing all 10 banks
    counts = data.groupby("date")["ticker"].nunique()

    valid_dates = counts[counts == len(tickers)].index

    data = data[data["date"].isin(valid_dates)].copy()

    # Ensure exactly one row per bank per date
    if data.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate bank/date records found.")

    data = data[data["ticker"].isin(tickers)]

    data["ticker"] = pd.Categorical(
        data["ticker"],
        categories=tickers,
        ordered=True
    )

    data = data.sort_values(
        ["date", "ticker"]
    )

    # Confirm node order for every date
    for date, group in data.groupby("date", observed=True):

        if group["ticker"].tolist() != tickers:
            raise ValueError(
                f"Incorrect node order on {date}"
            )

    # Save the prepared long-format dataset
    output_file = (
        f"data/splits/{dataset_name}_GNN.csv"
    )

    data.to_csv(output_file, index=False)

    print(f"\n{dataset_name.upper()} SNAPSHOTS")
    print("Number of dates:", data["date"].nunique())
    print("Number of rows:", len(data))
    print("Banks per date:", len(tickers))
    print("Saved:", output_file)

    return data


# ------------------------------------------------------------
# 5. PREPARE TRAINING SNAPSHOTS
# ------------------------------------------------------------

train_gnn = prepare_snapshots(
    train,
    "train"
)


# ------------------------------------------------------------
# 6. PREPARE TESTING SNAPSHOTS
# ------------------------------------------------------------

test_gnn = prepare_snapshots(
    test,
    "test"
)


# ------------------------------------------------------------
# 7. CHECK FEATURES AND TARGET
# ------------------------------------------------------------

for name, data in [
    ("Training", train_gnn),
    ("Testing", test_gnn)
]:

    if data[feature_columns + [target_column]].isnull().any().any():
        raise ValueError(
            f"Missing feature or target values in {name}"
        )

    if not np.isfinite(
        data[feature_columns + [target_column]].to_numpy(
            dtype=float
        )
    ).all():
        raise ValueError(
            f"Infinite values found in {name}"
        )

    print(f"\n{name} data validation: PASSED")


# ------------------------------------------------------------
# 8. DISPLAY FINAL SUMMARY
# ------------------------------------------------------------

print("\nFEATURES FOR EACH BANK:")

for feature in feature_columns:
    print("-", feature)

print("\nTARGET:", target_column)

print("\nTraining dates:")
print(train_gnn["date"].min(), "to", train_gnn["date"].max())

print("\nTesting dates:")
print(test_gnn["date"].min(), "to", test_gnn["date"].max())

print("\n" + "=" * 60)
print("GNN DATA PREPARATION COMPLETED")
print("=" * 60)
