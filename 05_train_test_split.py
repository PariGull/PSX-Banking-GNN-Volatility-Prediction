
# ============================================================
# 05_TRAIN_TEST_SPLIT.PY
# PSX Banking GNN - Chronological Train-Test Split
# ============================================================

import pandas as pd
import os

print("=" * 60)
print("PSX BANKING - TRAIN TEST SPLIT")
print("=" * 60)

# ------------------------------------------------------------
# 1. LOAD FEATURE-ENGINEERED DATA
# ------------------------------------------------------------

input_file = "data/PSX_Banking_Feature_Engineered.csv"

df = pd.read_csv(input_file)

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

print("\nDataset loaded:", df.shape)


# ------------------------------------------------------------
# 2. FIND CHRONOLOGICAL SPLIT DATE
# ------------------------------------------------------------

# Use unique dates so all banks share the same split.

unique_dates = sorted(df["date"].unique())

split_index = int(len(unique_dates) * 0.80)

split_date = pd.Timestamp(unique_dates[split_index])

print("\nTotal unique dates:", len(unique_dates))
print("Training/testing boundary:", split_date.date())


# ------------------------------------------------------------
# 3. CREATE TRAINING DATA
# ------------------------------------------------------------

# Training targets must finish BEFORE the testing period.
# This creates a 21-trading-day purge gap where necessary.

train_df = df[
    (df["date"] < split_date) &
    (df["target_date"] < split_date)
].copy()


# ------------------------------------------------------------
# 4. CREATE TESTING DATA
# ------------------------------------------------------------

test_df = df[
    df["date"] >= split_date
].copy()


# ------------------------------------------------------------
# 5. CHECK DATA LEAKAGE
# ------------------------------------------------------------

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")

if train_df["target_date"].max() >= test_df["date"].min():
    raise ValueError("Potential target leakage detected!")

print("\nLeakage check: PASSED")

print(
    "Last training target date:",
    train_df["target_date"].max().date()
)

print(
    "First testing date:",
    test_df["date"].min().date()
)


# ------------------------------------------------------------
# 6. SAVE TRAINING AND TESTING DATA
# ------------------------------------------------------------

os.makedirs("data/splits", exist_ok=True)

train_file = "data/splits/PSX_Banking_Train.csv"
test_file = "data/splits/PSX_Banking_Test.csv"

train_df.to_csv(train_file, index=False)
test_df.to_csv(test_file, index=False)

print("\nFiles saved successfully:")
print(train_file)
print(test_file)


# ------------------------------------------------------------
# 7. DISPLAY SPLIT SUMMARY
# ------------------------------------------------------------

print("\nTRAINING DATA")
print("Rows:", len(train_df))
print("Banks:", train_df["ticker"].nunique())
print("Date range:",
      train_df["date"].min().date(),
      "to",
      train_df["date"].max().date())

print("\nTESTING DATA")
print("Rows:", len(test_df))
print("Banks:", test_df["ticker"].nunique())
print("Date range:",
      test_df["date"].min().date(),
      "to",
      test_df["date"].max().date())

print("\nTraining rows per bank:")
print(train_df.groupby("ticker").size())

print("\nTesting rows per bank:")
print(test_df.groupby("ticker").size())

print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT COMPLETED SUCCESSFULLY")
print("=" * 60)
