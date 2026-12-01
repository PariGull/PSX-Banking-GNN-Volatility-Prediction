import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. LOAD CLEAN DATA
# ==========================================

df = pd.read_csv("data/PSX_Banking_Clean.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

# Create output folder
Path("results/eda").mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(style="whitegrid")

print("EDA STARTED")
print("Dataset shape:", df.shape)

# ==========================================
# 2. STOCK PRICE TRENDS
# ==========================================

plt.figure(figsize=(14, 7))

for ticker, group in df.groupby("ticker"):

    plt.plot(
        group["date"],
        group["close"],
        label=ticker
    )

plt.title(
    "PSX Banking Stocks - Daily Closing Prices",
    fontsize=16
)

plt.xlabel("Date")
plt.ylabel("Closing Price (PKR)")

plt.legend(
    title="Bank",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    "results/eda/01_stock_price_trends.png",
    dpi=300
)

plt.show()

# ==========================================
# 3. NORMALIZED STOCK PRICE COMPARISON
# ==========================================

plt.figure(figsize=(14, 7))

for ticker, group in df.groupby("ticker"):

    group = group.sort_values("date")

    initial_price = group["close"].iloc[0]

    normalized_price = (
        group["close"] / initial_price
    ) * 100

    plt.plot(
        group["date"],
        normalized_price,
        label=ticker
    )

plt.title(
    "Normalized Stock Price Performance",
    fontsize=16
)

plt.xlabel("Date")
plt.ylabel("Normalized Price (Initial = 100)")

plt.axhline(
    100,
    linestyle="--",
    linewidth=1
)

plt.legend(
    title="Bank",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    "results/eda/02_normalized_prices.png",
    dpi=300
)

plt.show()

# ==========================================
# 4. DAILY RETURN DISTRIBUTION
# ==========================================

plt.figure(figsize=(14, 7))

sns.boxplot(
    data=df,
    x="ticker",
    y="daily_return"
)

plt.title(
    "Daily Return Distribution by Bank",
    fontsize=16
)

plt.xlabel("Bank")
plt.ylabel("Daily Return")

plt.tight_layout()

plt.savefig(
    "results/eda/03_daily_return_distribution.png",
    dpi=300
)

plt.show()

# ==========================================
# 5. VOLATILITY COMPARISON
# ==========================================

volatility_summary = (
    df.groupby("ticker")["daily_return"]
    .std()
    * np.sqrt(252)
)

volatility_summary = volatility_summary.sort_values()

plt.figure(figsize=(12, 7))

sns.barplot(
    x=volatility_summary.index,
    y=volatility_summary.values
)

plt.title(
    "Annualized Historical Volatility by Bank",
    fontsize=16
)

plt.xlabel("Bank")
plt.ylabel("Annualized Volatility")

plt.tight_layout()

plt.savefig(
    "results/eda/04_volatility_comparison.png",
    dpi=300
)

plt.show()

print("\nAnnualized Volatility:")
print(volatility_summary)

# ==========================================
# 6. ROLLING VOLATILITY
# ==========================================

plt.figure(figsize=(14, 7))

for ticker, group in df.groupby("ticker"):

    plt.plot(
        group["date"],
        group["rolling_volatility_21d"],
        label=ticker
    )

plt.title(
    "21-Day Rolling Volatility",
    fontsize=16
)

plt.xlabel("Date")
plt.ylabel("Annualized Rolling Volatility")

plt.legend(
    title="Bank",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    "results/eda/05_rolling_volatility.png",
    dpi=300
)

plt.show()

# ==========================================
# 7. CORRELATION MATRIX
# ==========================================

returns = df.pivot(
    index="date",
    columns="ticker",
    values="daily_return"
)

correlation_matrix = returns.corr()

plt.figure(figsize=(12, 10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0,
    square=True
)

plt.title(
    "Banking Stocks Daily Return Correlation",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "results/eda/06_correlation_matrix.png",
    dpi=300
)

plt.show()

correlation_matrix.to_csv(
    "results/eda/correlation_matrix.csv"
)

# ==========================================
# 8. MONTHLY RETURNS
# ==========================================

monthly_close = df.pivot(
    index="date",
    columns="ticker",
    values="close"
)

monthly_close = monthly_close.resample("ME").last()

monthly_returns = monthly_close.pct_change()

plt.figure(figsize=(14, 7))

monthly_returns.plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title(
    "Monthly Returns of PSX Banking Stocks",
    fontsize=16
)

plt.xlabel("Month")
plt.ylabel("Monthly Return")

plt.legend(
    title="Bank",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    "results/eda/07_monthly_returns.png",
    dpi=300
)

plt.show()

monthly_returns.to_csv(
    "results/eda/monthly_returns.csv"
)

# ==========================================
# 9. SUMMARY REPORT
# ==========================================

summary = df.groupby("ticker").agg(
    average_daily_return=("daily_return", "mean"),
    daily_return_std=("daily_return", "std"),
    average_volume=("volume", "mean"),
    highest_price=("high", "max"),
    lowest_price=("low", "min"),
    last_close=("close", "last")
)

summary["annualized_volatility"] = (
    summary["daily_return_std"] * np.sqrt(252)
)

summary["annualized_average_return"] = (
    summary["average_daily_return"] * 252
)

summary = summary.sort_values(
    "annualized_volatility",
    ascending=False
)

summary.to_csv(
    "results/eda/bank_summary.csv"
)

print("\nBANK SUMMARY:")
print(summary.round(4))

print("\nHIGHEST VOLATILITY:")
print(summary.index[0])

print("\nLOWEST VOLATILITY:")
print(summary.index[-1])

print("\nEDA COMPLETED SUCCESSFULLY!")

print("\nCharts saved in:")
print("results/eda/")