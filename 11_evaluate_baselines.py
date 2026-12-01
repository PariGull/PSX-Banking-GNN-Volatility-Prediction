from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "data/processed/train_GNN_scaled.csv"
SCALER_FILE = BASE_DIR / "data/processed/feature_scaler.pkl"
GCN_FILE = BASE_DIR / "results/gcn/GCN_validation_predictions.csv"

OUTPUT_DIR = BASE_DIR / "results/baselines"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_TRAIN_DATES = 87
PURGE_DATES = 21
VALIDATION_DATES = 28

VOLATILITY_FEATURE = "volatility_21d"


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates, description):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find {description}. Available columns: {list(df.columns)}"
    )


def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


# ============================================================
# 3. CHECK FILES
# ============================================================

for path in [TRAIN_FILE, SCALER_FILE, GCN_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

print("=" * 65)
print("STEP 11: VALIDATION BASELINE EVALUATION")
print("=" * 65)


# ============================================================
# 4. LOAD TRAINING DATA
# ============================================================

train_df = pd.read_csv(TRAIN_FILE)

train_df["date"] = pd.to_datetime(train_df["date"])
train_df["ticker"] = train_df["ticker"].astype(str)

train_dates = sorted(train_df["date"].unique())

if len(train_dates) != 136:
    raise ValueError(
        f"Expected 136 training dates, found {len(train_dates)}."
    )

print("\nTraining rows:", len(train_df))
print("Training dates:", len(train_dates))


# ============================================================
# 5. RECREATE THE GCN CHRONOLOGICAL SPLIT
# ============================================================

model_train_dates = train_dates[:MODEL_TRAIN_DATES]

validation_dates = train_dates[
    MODEL_TRAIN_DATES + PURGE_DATES:
]

if len(validation_dates) != VALIDATION_DATES:
    raise ValueError(
        f"Expected 28 validation dates, found {len(validation_dates)}."
    )

model_train_df = train_df[
    train_df["date"].isin(model_train_dates)
].copy()

validation_df = train_df[
    train_df["date"].isin(validation_dates)
].copy()

print("\nModel-training dates:", len(model_train_dates))
print("Purged dates:", PURGE_DATES)
print("Validation dates:", len(validation_dates))


# ============================================================
# 6. LOAD SCALER AND RECONSTRUCT CURRENT VOLATILITY
# ============================================================

with open(SCALER_FILE, "rb") as file:
    scaler = pickle.load(file)

if VOLATILITY_FEATURE not in scaler.feature_names_in_:
    raise ValueError(
        f"{VOLATILITY_FEATURE} was not found in scaler feature names."
    )

feature_index = list(scaler.feature_names_in_).index(
    VOLATILITY_FEATURE
)

feature_mean = scaler.mean_[feature_index]
feature_scale = scaler.scale_[feature_index]

# Reverse StandardScaler transformation.
validation_df["persistence_prediction"] = (
    validation_df[VOLATILITY_FEATURE] * feature_scale + feature_mean
)

print("\nPersistence predictions reconstructed.")


# ============================================================
# 7. CALCULATE MEAN BASELINE
# ============================================================

# Use the actual target values from the model-training period.
# The target column is not scaled in the processed CSV.

target_col = find_column(
    model_train_df,
    ["future_21d_volatility"],
    "future volatility target"
)

mean_prediction = model_train_df[target_col].mean()

print(f"Training-period mean volatility: {mean_prediction:.6f}")

validation_df["mean_prediction"] = mean_prediction


# ============================================================
# 8. LOAD GCN VALIDATION PREDICTIONS
# ============================================================

gcn_df = pd.read_csv(GCN_FILE)

date_col = find_column(
    gcn_df,
    ["date"],
    "GCN date"
)

ticker_col = find_column(
    gcn_df,
    ["ticker"],
    "GCN ticker"
)

actual_col = find_column(
    gcn_df,
    ["actual_future_21d_volatility", "actual"],
    "actual target"
)

predicted_col = find_column(
    gcn_df,
    ["predicted_future_21d_volatility", "predicted"],
    "GCN prediction"
)

gcn_df = gcn_df.rename(columns={
    date_col: "date",
    ticker_col: "ticker",
    actual_col: "actual",
    predicted_col: "gcn_prediction"
})

gcn_df["date"] = pd.to_datetime(gcn_df["date"]).dt.normalize()
gcn_df["ticker"] = gcn_df["ticker"].astype(str)

validation_df["date"] = pd.to_datetime(
    validation_df["date"]
).dt.normalize()

# Use the GCN validation dates only.
validation_df = validation_df[
    validation_df["date"].isin(gcn_df["date"].unique())
].copy()

comparison = gcn_df.merge(
    validation_df[
        ["date", "ticker", "mean_prediction", "persistence_prediction"]
    ],
    on=["date", "ticker"],
    how="inner",
    validate="one_to_one"
)

if len(comparison) != 280:
    raise ValueError(
        f"Expected 280 matched observations, found {len(comparison)}."
    )

print("\nMatched validation observations:", len(comparison))
print("Validation dates:", comparison["date"].nunique())
print("Banks:", comparison["ticker"].nunique())


# ============================================================
# 9. CALCULATE MODEL METRICS
# ============================================================

actual = comparison["actual"].to_numpy(dtype=float)

predictions = {
    "Mean Baseline": comparison["mean_prediction"].to_numpy(dtype=float),
    "Persistence Baseline": comparison[
        "persistence_prediction"
    ].to_numpy(dtype=float),
    "GCN": comparison["gcn_prediction"].to_numpy(dtype=float)
}

results = []

for model_name, prediction in predictions.items():

    result = metrics(actual, prediction)

    results.append({
        "Model": model_name,
        "MAE": result["MAE"],
        "RMSE": result["RMSE"],
        "R2": result["R2"],
        "Observations": len(actual)
    })

metrics_df = pd.DataFrame(results)


# ============================================================
# 10. SAVE RESULTS
# ============================================================

metrics_file = OUTPUT_DIR / "validation_baseline_metrics.csv"
predictions_file = OUTPUT_DIR / "validation_baseline_predictions.csv"

metrics_df.to_csv(metrics_file, index=False)
comparison.to_csv(predictions_file, index=False)


# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("VALIDATION BASELINE COMPARISON")
print("=" * 65)

print(metrics_df.to_string(
    index=False,
    formatters={
        "MAE": "{:.6f}".format,
        "RMSE": "{:.6f}".format,
        "R2": "{:.6f}".format
    }
))

print("\nValidation target statistics:")
print(f"Mean: {actual.mean():.6f}")
print(f"Standard deviation: {actual.std():.6f}")
print(f"Minimum: {actual.min():.6f}")
print(f"Maximum: {actual.max():.6f}")

print("\nSaved files:")
print(metrics_file)
print(predictions_file)

print("\nSTEP 11 COMPLETED SUCCESSFULLY.")
print("=" * 65)