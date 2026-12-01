# ============================================================
# 08. PREPARE MODEL DATA
# PSX Banking GNN Volatility Prediction
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import pickle

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "data" / "splits" / "train_GNN.csv"
TEST_FILE = BASE_DIR / "data" / "splits" / "test_GNN.csv"
NODE_FILE = BASE_DIR / "data" / "graph" / "node_mapping.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. Define features and target
# ------------------------------------------------------------

FEATURES = [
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

TARGET = "future_21d_volatility"

# ------------------------------------------------------------
# 3. Load datasets
# ------------------------------------------------------------

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)
node_mapping = pd.read_csv(NODE_FILE)
# Convert model features and target to numeric values
for df in [train_df, test_df]:
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce") 
train_df["date"] = pd.to_datetime(train_df["date"])
test_df["date"] = pd.to_datetime(test_df["date"])

print("=" * 60)
print("PREPARING MODEL DATA")
print("=" * 60)

print("\nOriginal training shape:", train_df.shape)
print("Original testing shape:", test_df.shape)

# ------------------------------------------------------------
# 4. Validate columns
# ------------------------------------------------------------

required_columns = FEATURES + [TARGET, "date", "ticker"]

for df, name in [(train_df, "Training"), (test_df, "Testing")]:
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing columns: {missing_columns}"
        )

# ------------------------------------------------------------
# 5. Convert features and target to numeric
# ------------------------------------------------------------

for df in [train_df, test_df]:
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ------------------------------------------------------------
# 5.1 Check missing values and infinity
# ------------------------------------------------------------

for name, df in [("Train", train_df), ("Test", test_df)]:

    missing = df[FEATURES + [TARGET]].isnull().sum()

    if missing.sum() > 0:
        print(f"\nMissing values in {name}:")
        print(missing[missing > 0])
        raise ValueError(f"Missing values detected in {name} data!")

    values = df[FEATURES + [TARGET]].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(f"Infinity values detected in {name} data!")

print("\nNumeric conversion: PASSED")
print("Missing values check: PASSED")
print("Infinity check: PASSED")
# 6. Sort datasets
# ------------------------------------------------------------

train_df = train_df.sort_values(
    ["date", "ticker"]
).reset_index(drop=True)

test_df = test_df.sort_values(
    ["date", "ticker"]
).reset_index(drop=True)

# ------------------------------------------------------------
# 7. Standardize features
# IMPORTANT: Fit scaler ONLY on training data
# ------------------------------------------------------------

scaler = StandardScaler()

train_df[FEATURES] = scaler.fit_transform(
    train_df[FEATURES]
)

test_df[FEATURES] = scaler.transform(
    test_df[FEATURES]
)

print("\nFeature scaling completed.")
print("Scaler fitted on training data only.")

# ------------------------------------------------------------
# 8. Save scaler
# ------------------------------------------------------------

scaler_path = OUTPUT_DIR / "feature_scaler.pkl"

with open(scaler_path, "wb") as file:
    pickle.dump(scaler, file)

# ------------------------------------------------------------
# 9. Save processed datasets
# ------------------------------------------------------------

train_output = OUTPUT_DIR / "train_GNN_scaled.csv"
test_output = OUTPUT_DIR / "test_GNN_scaled.csv"

train_df.to_csv(train_output, index=False)
test_df.to_csv(test_output, index=False)

# ------------------------------------------------------------
# 10. Dataset summary
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATA PREPARATION COMPLETED")
print("=" * 60)

print("\nTraining dataset:")
print("Rows:", len(train_df))
print("Unique dates:", train_df["date"].nunique())
print("Banks:", train_df["ticker"].nunique())

print("\nTesting dataset:")
print("Rows:", len(test_df))
print("Unique dates:", test_df["date"].nunique())
print("Banks:", test_df["ticker"].nunique())

print("\nFeature count:", len(FEATURES))
print("Target:", TARGET)

print("\nTarget statistics (training):")
print(train_df[TARGET].describe())

print("\nTarget statistics (testing):")
print(test_df[TARGET].describe())

print("\nFeature scaling verification:")
print("Training feature means (approximately 0):")
print(train_df[FEATURES].mean().round(4))

print("\nTraining feature standard deviations (approximately 1):")
print(train_df[FEATURES].std().round(4))

print("\nSaved files:")
print(train_output)
print(test_output)
print(scaler_path)

print("\n" + "=" * 60)
print("ALL CHECKS COMPLETED SUCCESSFULLY")
print("=" * 60)