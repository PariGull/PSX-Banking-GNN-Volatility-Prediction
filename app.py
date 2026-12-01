
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="PSX Banking | GNN Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RESULTS = BASE / "results"

GNN_RESULTS = RESULTS / "gnn_comparison"
GNN_GRAPHS = GNN_RESULTS / "graphs"


# ==========================================================
# PROFESSIONAL DESIGN
# ==========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #081426 0%, #101f35 100%);
    color: #edf3fa;
}
[data-testid="stSidebar"] {
    background: #0b1729;
    border-right: 1px solid #243b56;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #f0f6ff !important;
}
p, label, .stMarkdown {
    color: #cbd7e6;
}
[data-testid="stMetric"] {
    background: #142941;
    border: 1px solid #294765;
    border-radius: 12px;
    padding: 17px;
}
[data-testid="stMetricLabel"] {
    color: #a9bfd5 !important;
}
[data-testid="stMetricValue"] {
    color: #5de0c1 !important;
}
div[data-testid="stDataFrame"] {
    border: 1px solid #294765;
    border-radius: 10px;
}
.stButton button, .stDownloadButton button {
    background: #167d83;
    color: white;
    border-radius: 8px;
    border: none;
}
hr {
    border-color: #294765;
}
.hero {
    background: linear-gradient(110deg, #123452, #126b70);
    border: 1px solid #367d89;
    padding: 25px;
    border-radius: 16px;
    margin-bottom: 22px;
}
.hero h1 {
    margin-bottom: 6px;
    color: white !important;
}
.hero p {
    color: #d5eaf0;
    margin-bottom: 0;
}
.small-note {
    color: #9fb5ca;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data
def load_csv(path):
    path = Path(path)

    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as error:
            st.warning(f"Could not read {path.name}: {error}")

    return pd.DataFrame()


clean = load_csv(DATA / "PSX_Banking_Clean.csv")

# Original GCN/baseline files
predictions = load_csv(
    RESULTS / "baselines" / "validation_baseline_predictions.csv"
)

metrics = load_csv(
    RESULTS / "baselines" / "validation_baseline_metrics.csv"
)

history = load_csv(
    RESULTS / "gcn" / "GCN_training_history.csv"
)

mapping = load_csv(DATA / "graph" / "node_mapping.csv")
edges = load_csv(DATA / "graph" / "edge_list.csv")
correlation = load_csv(DATA / "graph" / "correlation_matrix.csv")

# New Colab GNN comparison files
gnn_comparison = load_csv(
    GNN_RESULTS / "GNN_validation_comparison.csv"
)

graphsage_test_metrics = load_csv(
    GNN_RESULTS / "GraphSAGE_test_metrics.csv"
)

graphsage_test_predictions = load_csv(
    GNN_RESULTS / "GraphSAGE_test_predictions.csv"
)

graphsage_bank_errors = load_csv(
    GNN_RESULTS / "GraphSAGE_bank_wise_errors.csv"
)

# New graph images
gnn_comparison_image = GNN_GRAPHS / "GNN_model_comparison.png"

graphsage_actual_image = (
    GNN_GRAPHS / "GraphSAGE_actual_vs_predicted.png"
)

graphsage_bank_image = (
    GNN_GRAPHS / "GraphSAGE_bank_wise_MAE.png"
)

gnn_learning_image = (
    GNN_GRAPHS / "GNN_validation_learning_curves.png"
)


# ==========================================================
# DATA VALIDATION
# ==========================================================

if clean.empty:
    st.error(
        "Historical data missing. Expected file: "
        "data/PSX_Banking_Clean.csv"
    )
    st.stop()

required_columns = ["date", "ticker"]

missing_columns = [
    column for column in required_columns
    if column not in clean.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
clean["ticker"] = clean["ticker"].astype(str)
clean = clean.dropna(subset=["date"])

if not predictions.empty and "date" in predictions.columns:
    predictions["date"] = pd.to_datetime(
        predictions["date"], errors="coerce"
    )

banks = sorted(clean["ticker"].dropna().unique())

if not banks:
    st.error("No banking companies found in the historical dataset.")
    st.stop()


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def find_column(df, possible_names):
    """Find a column using a list of possible column names."""

    if df.empty:
        return None

    for name in possible_names:
        if name in df.columns:
            return name

    return None


def find_model_row(df, model_name):
    """Find a model row without depending on capitalization."""

    if df.empty:
        return pd.DataFrame()

    model_col = find_column(df, ["Model", "model", "Model_Name"])

    if model_col is None:
        return pd.DataFrame()

    return df[
        df[model_col].astype(str).str.strip().str.lower()
        == model_name.lower()
    ]


def get_numeric_value(row, possible_names):
    """Safely retrieve a numeric value from a dataframe row."""

    for name in possible_names:
        if name in row.index:
            value = pd.to_numeric(row[name], errors="coerce")

            if pd.notna(value):
                return float(value)

    return None


def show_metric(label, value, decimals=6):
    if value is None:
        st.metric(label, "Unavailable")
    else:
        st.metric(label, f"{value:.{decimals}f}")


def show_volatility_interpretation(value):
    if pd.isna(value):
        st.info("Volatility is unavailable for this selection.")
    elif value < 1:
        st.success("Relatively low daily-return volatility.")
    elif value < 3:
        st.info("Moderate daily-return volatility.")
    else:
        st.warning("Relatively high daily-return volatility.")


def show_image_if_exists(path, title=None):
    """Display an image only if its file exists."""

    if Path(path).exists():
        if title:
            st.markdown(f"### {title}")

        st.image(str(path), use_container_width=True)
        return True

    if title:
        st.warning(f"Image not found: {Path(path).name}")

    return False


def get_metric_column(df, metric):
    """Find MAE, RMSE or R2 columns with common naming variations."""

    alternatives = {
        "MAE": ["MAE", "mae", "Mean Absolute Error"],
        "RMSE": ["RMSE", "rmse", "Root Mean Squared Error"],
        "R2": ["R2", "r2", "R²", "r_squared"]
    }

    return find_column(df, alternatives.get(metric, [metric]))


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.markdown("## 📈 PSX Banking Analytics")
st.sidebar.caption("Graph Neural Network Research Dashboard")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Volatility Analysis",
        "Bank Analysis",
        "GNN Predictions",
        "Model Comparison",
        "Graph Network",
        "Training History",
        "Data Explorer"
    ]
)

selected_bank = st.sidebar.selectbox(
    "Select Banking Company",
    ["All Banks"] + banks
)

min_date = clean["date"].min().date()
max_date = clean["date"].max().date()

date_range = st.sidebar.date_input(
    "Analysis Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

annualized = st.sidebar.checkbox(
    "Show annualized volatility",
    value=False
)

st.sidebar.divider()
st.sidebar.caption("Sector: PSX Banking")
st.sidebar.caption(f"Companies: {len(banks)}")
st.sidebar.caption("Target: Future 21-trading-day volatility")
st.sidebar.caption("Data: Historical saved observations")


# ==========================================================
# APPLY FILTERS
# ==========================================================

filtered = clean[
    (clean["date"].dt.date >= start_date) &
    (clean["date"].dt.date <= end_date)
].copy()

if selected_bank != "All Banks":
    filtered = filtered[
        filtered["ticker"] == selected_bank
    ]

vol_col = find_column(
    filtered,
    ["rolling_volatility_21d", "volatility_21d"]
)


# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="hero">
    <h1>PSX Banking Sector Analytics</h1>
    <p>
    Graph Neural Network-Based Stock Volatility Prediction
    and Risk Analysis
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# 1. OVERVIEW
# ==========================================================

if page == "Overview":

    st.subheader("Market Overview")

    total_banks = clean["ticker"].nunique()
    total_records = len(clean)
    latest_date = clean["date"].max().date()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Banking Companies", total_banks)
    c2.metric("Historical Records", f"{total_records:,}")
    c3.metric("Graph Nodes", total_banks)
    c4.metric("Latest Data Date", str(latest_date))

    st.divider()

    st.subheader("Bank Closing Price Trends")

    if filtered.empty:
        st.warning("No data available for the selected filters.")

    elif "close" in filtered.columns:

        if selected_bank == "All Banks":
            chart = filtered.pivot_table(
                index="date",
                columns="ticker",
                values="close",
                aggfunc="mean"
            )
        else:
            chart = filtered.set_index("date")[["close"]]

        st.line_chart(chart, height=350)

    st.subheader("Banking Sector Information")

    left, right = st.columns(2)

    with left:
        st.markdown("### Research Objective")

        st.write(
            "Investigate whether relationships between PSX banking "
            "companies can improve the prediction of future stock "
            "volatility using Graph Neural Networks."
        )

    with right:
        st.markdown("### GNN Methodology")

        st.write(
            "Each bank is represented as a graph node. Correlations "
            "represent relationships between nodes. GCN, GAT and "
            "GraphSAGE architectures are compared using financial "
            "features and graph structure."
        )

    st.divider()

    st.markdown("### Selected GNN Model")

    st.success(
        "GraphSAGE was selected based on its validation performance."
    )

    st.caption(
        "The final test evaluation is displayed separately in the "
        "GNN Predictions and Model Comparison pages."
    )

    st.caption(
        "This is a historical research demonstration, not a live PSX feed."
    )


# ==========================================================
# 2. VOLATILITY ANALYSIS
# ==========================================================

elif page == "Volatility Analysis":

    st.subheader("Historical Volatility Analysis")

    st.write(
        "This section measures the variation in daily stock returns "
        "over a rolling 21-trading-day window."
    )

    if vol_col is None or filtered.empty:

        st.warning("Volatility data is unavailable for these filters.")

    else:

        volatility = filtered.copy()

        volatility["volatility_display"] = (
            pd.to_numeric(volatility[vol_col], errors="coerce") * 100
        )

        if annualized:
            volatility["volatility_display"] *= np.sqrt(252)
            unit = "Annualized volatility (%)"
        else:
            unit = "21-day rolling daily volatility (%)"

        latest = (
            volatility.sort_values("date")
            .groupby("ticker")
            .tail(1)
        )

        average_vol = volatility["volatility_display"].mean()

        highest = latest.sort_values(
            "volatility_display", ascending=False
        ).iloc[0]

        lowest = latest.sort_values(
            "volatility_display", ascending=True
        ).iloc[0]

        a, b, c = st.columns(3)

        a.metric("Average Volatility", f"{average_vol:.2f}%")

        b.metric(
            "Highest Latest Volatility",
            f"{highest['volatility_display']:.2f}%",
            highest["ticker"]
        )

        c.metric(
            "Lowest Latest Volatility",
            f"{lowest['volatility_display']:.2f}%",
            lowest["ticker"]
        )

        st.divider()

        st.markdown("### Volatility Trend")

        if selected_bank == "All Banks":

            chart = volatility.pivot_table(
                index="date",
                columns="ticker",
                values="volatility_display",
                aggfunc="mean"
            )

        else:

            chart = volatility.set_index("date")[
                ["volatility_display"]
            ]

        st.line_chart(chart, height=380)

        st.markdown("### Latest Volatility by Bank")

        ranking = latest[
            ["ticker", "date", "volatility_display"]
        ].sort_values(
            "volatility_display", ascending=False
        )

        ranking = ranking.rename(columns={
            "ticker": "Bank",
            "date": "Latest Observation",
            "volatility_display": "Volatility (%)"
        })

        st.dataframe(
            ranking.style.format({"Volatility (%)": "{:.3f}%"}),
            use_container_width=True
        )

        st.bar_chart(
            ranking.set_index("Bank")[["Volatility (%)"]],
            height=300
        )

        st.divider()

        st.markdown("### Understand the Selected Volatility")

        st.write(f"Measurement: **{unit}**")

        st.write(
            "A higher value means returns have fluctuated more during "
            "the measurement window. A lower value means returns have "
            "been relatively more stable."
        )

        show_volatility_interpretation(average_vol)

        with st.expander("Mathematical calculation"):

            st.latex(
                r"r_t = \frac{P_t-P_{t-1}}{P_{t-1}}"
            )

            st.latex(
                r"\sigma_{21,t} = "
                r"\sqrt{\frac{1}{20}"
                r"\sum_{i=t-20}^{t}(r_i-\bar r)^2}"
            )

            st.write(
                "Annualized volatility = daily-return standard "
                "deviation × √252. The calculation uses daily returns, "
                "not the standard deviation of prices."
            )


# ==========================================================
# 3. BANK ANALYSIS
# ==========================================================

elif page == "Bank Analysis":

    st.subheader("Individual Bank Analysis")

    if selected_bank == "All Banks":
        st.info("Select one bank in the sidebar for detailed analysis.")
        bank = banks[0]
    else:
        bank = selected_bank

    bank_data = filtered[
        filtered["ticker"] == bank
    ].sort_values("date")

    if bank_data.empty:

        st.warning("No observations found for this bank and date range.")

    else:

        latest = bank_data.iloc[-1]

        c1, c2, c3 = st.columns(3)

        if "close" in bank_data.columns:
            c1.metric("Latest Closing Price", f"{latest['close']:.2f}")

        if "volume" in bank_data.columns:
            c2.metric("Latest Volume", f"{latest['volume']:,.0f}")

        c3.metric("Observations", len(bank_data))

        if "close" in bank_data.columns:

            st.markdown("### Closing Price")

            st.line_chart(
                bank_data.set_index("date")["close"],
                height=300
            )

        if vol_col:

            st.markdown("### Historical 21-Day Volatility")

            chart_vol = (
                pd.to_numeric(bank_data[vol_col], errors="coerce") * 100
            )

            if annualized:
                chart_vol = chart_vol * np.sqrt(252)

            st.line_chart(
                chart_vol.set_axis(bank_data["date"]),
                height=300
            )

            valid = chart_vol.dropna()

            if not valid.empty:
                st.metric(
                    "Latest Volatility",
                    f"{valid.iloc[-1]:.3f}%"
                )

        st.markdown("### Daily Returns")

        if "daily_return" in bank_data.columns:

            st.line_chart(
                bank_data.set_index("date")["daily_return"] * 100,
                height=250
            )

        st.markdown("### Historical OHLCV Records")

        columns = [
            c for c in [
                "date", "open", "high", "low",
                "close", "volume", "daily_return",
                "rolling_volatility_21d"
            ] if c in bank_data.columns
        ]

        st.dataframe(
            bank_data[columns].tail(30),
            use_container_width=True
        )


# ==========================================================
# 4. GNN PREDICTIONS
# ==========================================================

elif page == "GNN Predictions":

    st.subheader("GraphSAGE Future Volatility Predictions")

    st.info(
        "GraphSAGE was selected using validation data. The following "
        "metrics and prediction records come from its separate test period."
    )

    if graphsage_test_metrics.empty:

        st.error(
            "GraphSAGE test metrics file not found. "
            "Expected: results/gnn_comparison/GraphSAGE_test_metrics.csv"
        )

    else:

        mae_col = get_metric_column(graphsage_test_metrics, "MAE")
        rmse_col = get_metric_column(graphsage_test_metrics, "RMSE")
        r2_col = get_metric_column(graphsage_test_metrics, "R2")

        if mae_col and rmse_col and r2_col:

            row = graphsage_test_metrics.iloc[0]

            mae = get_numeric_value(row, [mae_col])
            rmse = get_numeric_value(row, [rmse_col])
            r2 = get_numeric_value(row, [r2_col])

            st.markdown("### Final GraphSAGE Test Performance")

            c1, c2, c3 = st.columns(3)

            with c1:
                show_metric("Test MAE", mae)

            with c2:
                show_metric("Test RMSE", rmse)

            with c3:
                show_metric("Test R²", r2)

            if r2 is not None and r2 < 0:

                st.warning(
                    "The negative test R² indicates that GraphSAGE "
                    "did not outperform a test-set mean prediction "
                    "in explained variance. Its test performance "
                    "should therefore be interpreted cautiously."
                )

        else:

            st.warning(
                "Could not identify MAE, RMSE and R² columns in "
                "GraphSAGE_test_metrics.csv."
            )

            st.dataframe(graphsage_test_metrics)

    st.divider()

    show_image_if_exists(
        graphsage_actual_image,
        "Actual vs Predicted Test Volatility"
    )

    show_image_if_exists(
        graphsage_bank_image,
        "Bank-wise Test Prediction Error"
    )

    if not graphsage_bank_errors.empty:

        st.markdown("### Bank-wise Test MAE")

        st.dataframe(
            graphsage_bank_errors,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Bank-wise error CSV is unavailable."
        )

    if not graphsage_test_predictions.empty:

        st.divider()

        st.markdown("### Test Prediction Records")

        pred_view = graphsage_test_predictions.copy()

        if (
            selected_bank != "All Banks"
            and "ticker" in pred_view.columns
        ):

            pred_view = pred_view[
                pred_view["ticker"].astype(str) == selected_bank
            ]

        st.write(f"Test observations displayed: {len(pred_view)}")

        st.dataframe(
            pred_view,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download GraphSAGE Test Predictions",
            data=pred_view.to_csv(index=False).encode("utf-8"),
            file_name="GraphSAGE_Test_Predictions.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "GraphSAGE test prediction CSV is unavailable."
        )


# ==========================================================
# 5. MODEL COMPARISON
# ==========================================================

elif page == "Model Comparison":

    st.subheader("GNN Architecture Comparison")

    st.write(
        "GCN, GAT and GraphSAGE were compared using the same financial "
        "features, graph structure and chronological validation period."
    )

    if gnn_comparison.empty:

        st.error(
            "GNN comparison CSV not found. Expected: "
            "results/gnn_comparison/GNN_validation_comparison.csv"
        )

    else:

        st.markdown("### Validation Results")

        st.dataframe(
            gnn_comparison,
            use_container_width=True,
            hide_index=True
        )

        model_col = find_column(
            gnn_comparison,
            ["Model", "model", "Model_Name"]
        )

        mae_col = get_metric_column(gnn_comparison, "MAE")
        rmse_col = get_metric_column(gnn_comparison, "RMSE")
        r2_col = get_metric_column(gnn_comparison, "R2")

        if model_col and mae_col and rmse_col:

            chart_data = gnn_comparison.copy()

            chart_data[mae_col] = pd.to_numeric(
                chart_data[mae_col], errors="coerce"
            )

            chart_data[rmse_col] = pd.to_numeric(
                chart_data[rmse_col], errors="coerce"
            )

            chart_data = chart_data.dropna(
                subset=[mae_col, rmse_col]
            )

            st.markdown("### Validation MAE Comparison")

            st.bar_chart(
                chart_data.set_index(model_col)[[mae_col]]
            )

            st.markdown("### Validation RMSE Comparison")

            st.bar_chart(
                chart_data.set_index(model_col)[[rmse_col]]
            )

        st.divider()

        st.markdown("### Validation-Based Model Selection")

        st.success(
            "GraphSAGE was selected because it achieved the lowest "
            "validation MAE and RMSE and the only positive validation R²."
        )

        st.write(
            "**GraphSAGE validation results:** "
            "MAE = 0.019530, RMSE = 0.025425, R² = 0.200084."
        )

        st.caption(
            "Its positive validation R² indicates modest explanatory "
            "performance, not strong predictive power."
        )

        show_image_if_exists(
            gnn_comparison_image,
            "GNN Model Comparison Graph"
        )

        show_image_if_exists(
            gnn_learning_image,
            "GNN Validation Learning Curves"
        )

    st.divider()

    st.markdown("### Final GraphSAGE Test Evaluation")

    st.write(
        "After selecting GraphSAGE using validation data, we evaluated "
        "it separately on the untouched test period."
    )

    if not graphsage_test_metrics.empty:

        row = graphsage_test_metrics.iloc[0]

        mae_col = get_metric_column(graphsage_test_metrics, "MAE")
        rmse_col = get_metric_column(graphsage_test_metrics, "RMSE")
        r2_col = get_metric_column(graphsage_test_metrics, "R2")

        if mae_col and rmse_col and r2_col:

            a, b, c = st.columns(3)

            with a:
                show_metric(
                    "Test MAE",
                    get_numeric_value(row, [mae_col])
                )

            with b:
                show_metric(
                    "Test RMSE",
                    get_numeric_value(row, [rmse_col])
                )

            with c:
                show_metric(
                    "Test R²",
                    get_numeric_value(row, [r2_col])
                )

            st.warning(
                "The negative test R² shows weak out-of-sample "
                "explanatory performance. GraphSAGE is the validation "
                "winner, but its test results do not establish strong "
                "predictive performance."
            )

    else:

        st.warning("Final GraphSAGE test metrics are unavailable.")

    if not gnn_comparison.empty:

        st.download_button(
            "Download GNN Validation Comparison",
            data=gnn_comparison.to_csv(index=False).encode("utf-8"),
            file_name="GNN_Validation_Comparison.csv",
            mime="text/csv"
        )

    if not graphsage_test_metrics.empty:

        st.download_button(
            "Download GraphSAGE Test Metrics",
            data=graphsage_test_metrics.to_csv(index=False).encode("utf-8"),
            file_name="GraphSAGE_Test_Metrics.csv",
            mime="text/csv"
        )


# ==========================================================
# 6. GRAPH NETWORK
# ==========================================================

elif page == "Graph Network":

    st.subheader("PSX Banking Correlation Network")

    st.write(
        "Each node represents a banking company. Edges represent "
        "correlation-based relationships."
    )

    if not mapping.empty and not edges.empty:

        ticker_col = find_column(
            mapping, ["ticker", "symbol"]
        )

        source_col = find_column(
            edges, ["source", "source_ticker"]
        )

        target_col = find_column(
            edges, ["target", "target_ticker"]
        )

        if ticker_col and source_col and target_col:

            nodes = mapping[ticker_col].astype(str).tolist()
            n = len(nodes)

            fig, ax = plt.subplots(figsize=(10, 8))

            fig.patch.set_facecolor("#101f35")
            ax.set_facecolor("#101f35")

            angles = np.linspace(
                0, 2 * np.pi, n, endpoint=False
            )

            positions = {
                node: (np.cos(angle), np.sin(angle))
                for node, angle in zip(nodes, angles)
            }

            for _, edge in edges.iterrows():

                source = str(edge[source_col])
                target = str(edge[target_col])

                if (
                    source in positions
                    and target in positions
                ):

                    x1, y1 = positions[source]
                    x2, y2 = positions[target]

                    ax.plot(
                        [x1, x2],
                        [y1, y2],
                        linewidth=1.5,
                        alpha=0.5
                    )

            for node, (x, y) in positions.items():

                ax.scatter(
                    x, y,
                    s=1100,
                    color="#13a89e",
                    edgecolors="white",
                    linewidths=1.5,
                    zorder=3
                )

                ax.text(
                    x, y, node,
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=10,
                    zorder=4
                )

            ax.set_title(
                "Banking Sector Graph Structure",
                color="white",
                fontsize=15
            )

            ax.axis("off")

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Graph Edge Information")

            st.dataframe(
                edges,
                use_container_width=True
            )

        else:

            st.warning(
                "Could not identify graph node/edge columns."
            )

    else:

        st.warning(
            "Graph mapping or edge list is missing."
        )

    if not correlation.empty:

        st.markdown("### Correlation Matrix")

        st.dataframe(
            correlation,
            use_container_width=True
        )


# ==========================================================
# 7. TRAINING HISTORY
# ==========================================================

elif page == "Training History":

    st.subheader("GCN Training Performance")

    if history.empty:

        st.warning("GCN training history file not found.")

    else:

        st.dataframe(
            history.tail(10),
            use_container_width=True
        )

        loss_cols = [
            c for c in [
                "training_loss",
                "validation_loss"
            ]
            if c in history.columns
        ]

        if loss_cols and "epoch" in history.columns:

            st.markdown("### Training and Validation Loss")

            st.line_chart(
                history.set_index("epoch")[loss_cols]
            )

        metric_cols = [
            c for c in [
                "validation_mae",
                "validation_rmse",
                "validation_r2"
            ]
            if c in history.columns
        ]

        if metric_cols and "epoch" in history.columns:

            st.markdown("### Validation Metrics")

            st.line_chart(
                history.set_index("epoch")[metric_cols]
            )

    st.divider()

    st.markdown("### GNN Architecture Learning Curves")

    show_image_if_exists(
        gnn_learning_image,
        "GCN, GAT and GraphSAGE Validation Learning Curves"
    )


# ==========================================================
# 8. DATA EXPLORER
# ==========================================================

elif page == "Data Explorer":

    st.subheader("Historical Data Explorer")

    st.write(f"Records displayed: {len(filtered):,}")

    st.dataframe(
        filtered.sort_values(
            "date", ascending=False
        ).head(200),
        use_container_width=True
    )

    st.download_button(
        "Download Historical Data CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="PSX_Banking_Historical_Data.csv",
        mime="text/csv"
    )

    if not predictions.empty:

        st.markdown("### Original Validation Prediction Data")

        st.download_button(
            "Download Original Validation Predictions",
            data=predictions.to_csv(index=False).encode("utf-8"),
            file_name="PSX_Validation_Predictions.csv",
            mime="text/csv"
        )

    if not gnn_comparison.empty:

        st.markdown("### GNN Validation Comparison Data")

        st.download_button(
            "Download GNN Comparison CSV",
            data=gnn_comparison.to_csv(index=False).encode("utf-8"),
            file_name="GNN_Validation_Comparison.csv",
            mime="text/csv"
        )

    if not graphsage_test_predictions.empty:

        st.markdown("### GraphSAGE Test Prediction Data")

        st.download_button(
            "Download GraphSAGE Test Predictions",
            data=graphsage_test_predictions.to_csv(index=False).encode("utf-8"),
            file_name="GraphSAGE_Test_Predictions.csv",
            mime="text/csv"
        )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#91a9bf; padding:10px;">
    PSX Banking GNN Analytics | Academic Research Demonstration<br>
    Historical data and experimental model predictions.<br>
    Not investment advice.
    </div>
    """,
    unsafe_allow_html=True
)
