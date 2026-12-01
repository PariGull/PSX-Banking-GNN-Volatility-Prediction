
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
OUTPUT = RESULTS / "final_graphs"
OUTPUT.mkdir(parents=True, exist_ok=True)

BASELINE_FILE = RESULTS / "baselines" / "validation_baseline_predictions.csv"
METRICS_FILE = RESULTS / "baselines" / "validation_baseline_metrics.csv"
HISTORY_FILE = RESULTS / "gcn" / "GCN_training_history.csv"

print("=" * 60)
print("STEP 12: GENERATING FINAL RESULTS AND GRAPHS")
print("=" * 60)

# Load saved validation results
df = pd.read_csv(BASELINE_FILE)
metrics = pd.read_csv(METRICS_FILE)

actual_col = "actual"
if actual_col not in df.columns:
    actual_col = "actual_future_21d_volatility"

gcn_col = "gcn_prediction"
if gcn_col not in df.columns:
    gcn_col = "predicted_future_21d_volatility"

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["date", "ticker"])

# 1. Model metric comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(metrics["Model"], metrics["MAE"])
axes[0].set_title("Validation MAE Comparison")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].tick_params(axis="x", rotation=20)

axes[1].bar(metrics["Model"], metrics["RMSE"])
axes[1].set_title("Validation RMSE Comparison")
axes[1].set_ylabel("Root Mean Squared Error")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(OUTPUT / "01_model_comparison.png", dpi=180)
plt.close()

# 2. Actual vs predicted volatility over time
daily = df.groupby("date")[[actual_col, gcn_col]].mean()

plt.figure(figsize=(12, 5))
plt.plot(daily.index, daily[actual_col], label="Actual volatility")
plt.plot(daily.index, daily[gcn_col], label="GCN predicted volatility")
plt.title("Actual vs GCN Predicted Banking-Sector Volatility")
plt.xlabel("Date")
plt.ylabel("21-day volatility")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT / "02_actual_vs_predicted.png", dpi=180)
plt.close()

# 3. Actual vs predicted scatter plot
plt.figure(figsize=(7, 7))
plt.scatter(df[actual_col], df[gcn_col], alpha=0.65)

lower = min(df[actual_col].min(), df[gcn_col].min())
upper = max(df[actual_col].max(), df[gcn_col].max())

plt.plot([lower, upper], [lower, upper], linestyle="--")
plt.title("GCN: Actual vs Predicted Volatility")
plt.xlabel("Actual volatility")
plt.ylabel("Predicted volatility")
plt.tight_layout()
plt.savefig(OUTPUT / "03_prediction_scatter.png", dpi=180)
plt.close()

# 4. Bank-wise mean absolute error
df["absolute_error_gcn"] = (
    df[actual_col] - df[gcn_col]
).abs()

bank_errors = (
    df.groupby("ticker")["absolute_error_gcn"]
    .mean()
    .sort_values()
)

plt.figure(figsize=(10, 5))
bank_errors.plot(kind="bar")
plt.title("GCN Validation MAE by Bank")
plt.xlabel("Bank")
plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT / "04_bank_wise_error.png", dpi=180)
plt.close()

# 5. Training history
if HISTORY_FILE.exists():
    history = pd.read_csv(HISTORY_FILE)
    numeric_columns = history.select_dtypes(include=np.number).columns.tolist()

    print("\nTraining history columns:", list(history.columns))

    # Find likely loss columns automatically
    loss_columns = [
        col for col in numeric_columns
        if "loss" in col.lower()
    ]

    if loss_columns:
        plt.figure(figsize=(9, 5))

        for col in loss_columns:
            plt.plot(history[col], label=col)

        plt.title("GCN Training History")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT / "05_training_history.png", dpi=180)
        plt.close()
    else:
        print("No loss columns found; skipping training history graph.")
else:
    print("Training history file not found; skipping training graph.")

# Save bank-wise results
bank_errors.to_csv(OUTPUT / "bank_wise_validation_mae.csv")

print("\nGenerated files:")
for file in sorted(OUTPUT.iterdir()):
    print(file.name)

print("\nValidation observations:", len(df))
print("Validation dates:", df["date"].nunique())
print("Banks:", df["ticker"].nunique())

print("\nSTEP 12 COMPLETED.")
print("Graphs folder:", OUTPUT)
print("=" * 60)
