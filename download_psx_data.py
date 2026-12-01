import psxdata
import pandas as pd
import numpy as np
from datetime import date
from pathlib import Path

# =========================================
# 1. PROJECT SETTINGS
# =========================================

companies = {
    "HBL": "Habib Bank Limited",
    "UBL": "United Bank Limited",
    "MEBL": "Meezan Bank Limited",
    "MCB": "MCB Bank Limited",
    "BAFL": "Bank Alfalah Limited",
    "ABL": "Allied Bank Limited",
    "BAHL": "Bank AL Habib Limited",
    "AKBL": "Askari Bank Limited",
    "FABL": "Faysal Bank Limited",
    "NBP": "National Bank of Pakistan"
}

end_date = date.today()
start_date = date(end_date.year - 1, end_date.month, end_date.day)

print("Start date:", start_date)
print("End date:", end_date)

# Create folders
Path("data").mkdir(exist_ok=True)
Path("data/daily").mkdir(exist_ok=True)
Path("data/monthly").mkdir(exist_ok=True)

# =========================================
# 2. DOWNLOAD DAILY DATA
# =========================================

all_data = []

for ticker, company_name in companies.items():

    print(f"\nDownloading {ticker} - {company_name}")

    try:
        df = psxdata.stocks(
            ticker,
            start=start_date.isoformat(),
            end=end_date.isoformat()
        )

        if df.empty:
            print(f"No data found for {ticker}")
            continue

        df = df.copy()

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")

        df["ticker"] = ticker
        df["company_name"] = company_name

        # Save individual company file
        df.to_csv(
            f"data/daily/{ticker}_daily.csv",
            index=False
        )

        all_data.append(df)

        print(f"Downloaded {len(df)} rows for {ticker}")

    except Exception as e:
        print(f"Error downloading {ticker}: {e}")

# =========================================
# 3. COMBINE ALL COMPANIES
# =========================================

if not all_data:
    raise RuntimeError(
        "No stock data downloaded. Check internet connection or ticker availability."
    )

daily = pd.concat(all_data, ignore_index=True)

daily = daily.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

# Calculate daily returns
daily["daily_return"] = (
    daily.groupby("ticker")["close"].pct_change()
)

# Calculate rolling volatility (21 trading days)
daily["rolling_volatility_21d"] = (
    daily.groupby("ticker")["daily_return"]
    .transform(lambda x: x.rolling(21).std() * np.sqrt(21))
)

daily.to_csv("data/PSX_Banking_Daily_All.csv", index=False)

# =========================================
# 4. CREATE CORRECT MONTHLY DATA
# =========================================

daily["month"] = daily["date"].dt.to_period("M")

monthly_rows = []

for ticker, group in daily.groupby("ticker"):

    group = group.sort_values("date").copy()

    # Month-end closing prices
    month_end_close = (
        group.groupby("month")["close"].last()
    )

    # Monthly return uses previous month's close
    monthly_return = month_end_close.pct_change()

    for month, monthly_group in group.groupby("month"):

        monthly_group = monthly_group.sort_values("date")

        # Calculate returns within the current month
        monthly_daily_returns = (
            monthly_group["close"].pct_change().dropna()
        )

        # Realized monthly volatility
        volatility = (
            monthly_daily_returns.std() * np.sqrt(21)
            if len(monthly_daily_returns) > 1
            else np.nan
        )

        monthly_rows.append({
            "ticker": ticker,
            "company_name": monthly_group["company_name"].iloc[0],
            "month": str(month),
            "month_end": monthly_group["date"].max(),
            "month_end_close": monthly_group["close"].iloc[-1],
            "monthly_return": monthly_return.loc[month],
            "monthly_volatility": volatility,
            "total_volume": monthly_group["volume"].sum(),
            "trading_days": len(monthly_group)
        })

monthly = pd.DataFrame(monthly_rows)

monthly.to_csv(
    "data/monthly/PSX_Banking_Monthly_All.csv",
    index=False
)

print("Correct monthly data created!")

# =========================================
# 5. CREATE CLOSE PRICE MATRIX
# =========================================

close_matrix = daily.pivot(
    index="date",
    columns="ticker",
    values="close"
)

close_matrix.to_csv(
    "data/PSX_Banking_Close_Matrix.csv"
)

# =========================================
# 6. CREATE CORRELATION MATRIX
# =========================================

return_matrix = close_matrix.pct_change()

correlation_matrix = return_matrix.corr()

correlation_matrix.to_csv(
    "data/PSX_Banking_Correlation.csv"
)

# =========================================
# 7. FINAL OUTPUT
# =========================================

print("\n" + "=" * 50)
print("DATA DOWNLOAD COMPLETED")
print("=" * 50)

print("\nDaily dataset shape:", daily.shape)
print("\nMonthly dataset shape:", monthly.shape)

print("\nCompanies successfully downloaded:")
print(daily["ticker"].unique())

print("\nMonthly dataset preview:")
print(monthly.head(10))

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

print("\nFiles saved in the data folder.")