
# ============================================================
# 06_GRAPH_CONSTRUCTION.PY
# PSX Banking GNN - Graph Construction
# ============================================================

import pandas as pd
import numpy as np
import os

print("=" * 60)
print("PSX BANKING - GRAPH CONSTRUCTION")
print("=" * 60)

# ------------------------------------------------------------
# 1. LOAD TRAINING DATA
# ------------------------------------------------------------

input_file = "data/splits/PSX_Banking_Train.csv"

df = pd.read_csv(input_file)

df["date"] = pd.to_datetime(df["date"])

print("\nTraining data loaded:", df.shape)


# ------------------------------------------------------------
# 2. CREATE COMPANY NODES
# ------------------------------------------------------------

tickers = sorted(df["ticker"].unique())

node_mapping = pd.DataFrame({
    "ticker": tickers,
    "node_id": range(len(tickers))
})

print("\nTotal graph nodes:", len(tickers))
print("\nNode mapping:")
print(node_mapping)


# ------------------------------------------------------------
# 3. CALCULATE RETURN CORRELATIONS
# ------------------------------------------------------------

# Each column represents one bank.
# Each row represents one trading date.

returns_matrix = df.pivot(
    index="date",
    columns="ticker",
    values="daily_return"
)

returns_matrix = returns_matrix[tickers]

correlation_matrix = returns_matrix.corr()

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))


# ------------------------------------------------------------
# 4. SELECT TOP 3 CONNECTIONS PER BANK
# ------------------------------------------------------------

# Connect each bank to its three strongest
# absolute correlations with other banks.

selected_pairs = set()

for ticker in tickers:

    correlations = correlation_matrix[ticker].drop(ticker)

    top_connections = (
        correlations.abs()
        .nlargest(min(3, len(correlations)))
    )

    for other_ticker in top_connections.index:

        pair = tuple(sorted([ticker, other_ticker]))

        selected_pairs.add(pair)


# ------------------------------------------------------------
# 5. CREATE UNDIRECTED EDGE LIST
# ------------------------------------------------------------

edges = []

for bank1, bank2 in sorted(selected_pairs):

    corr_value = correlation_matrix.loc[bank1, bank2]

    node1 = int(
        node_mapping.loc[
            node_mapping["ticker"] == bank1, "node_id"
        ].iloc[0]
    )

    node2 = int(
        node_mapping.loc[
            node_mapping["ticker"] == bank2, "node_id"
        ].iloc[0]
    )

    edges.append({
        "source": bank1,
        "target": bank2,
        "source_id": node1,
        "target_id": node2,
        "correlation": corr_value,
        "edge_weight": abs(corr_value)
    })

    # Reverse edge for an undirected graph
    edges.append({
        "source": bank2,
        "target": bank1,
        "source_id": node2,
        "target_id": node1,
        "correlation": corr_value,
        "edge_weight": abs(corr_value)
    })

edges_df = pd.DataFrame(edges)

print("\nTotal directed edges:", len(edges_df))
print("\nGraph edges:")
print(edges_df.round(3))


# ------------------------------------------------------------
# 6. CREATE ADJACENCY MATRIX
# ------------------------------------------------------------

adjacency_matrix = pd.DataFrame(
    0.0,
    index=tickers,
    columns=tickers
)

for _, edge in edges_df.iterrows():

    adjacency_matrix.loc[
        edge["source"], edge["target"]
    ] = edge["edge_weight"]


# ------------------------------------------------------------
# 7. SAVE GRAPH FILES
# ------------------------------------------------------------

output_folder = "data/graph"

os.makedirs(output_folder, exist_ok=True)

node_mapping.to_csv(
    f"{output_folder}/node_mapping.csv",
    index=False
)

correlation_matrix.to_csv(
    f"{output_folder}/correlation_matrix.csv"
)

edges_df.to_csv(
    f"{output_folder}/edge_list.csv",
    index=False
)

adjacency_matrix.to_csv(
    f"{output_folder}/adjacency_matrix.csv"
)


# ------------------------------------------------------------
# 8. DISPLAY GRAPH SUMMARY
# ------------------------------------------------------------

print("\nGRAPH SUMMARY")

print("Number of nodes:", len(tickers))
print("Number of directed edges:", len(edges_df))

print("\nBanks included:")
print(tickers)

print("\nSaved graph files:")

print("- node_mapping.csv")
print("- correlation_matrix.csv")
print("- edge_list.csv")
print("- adjacency_matrix.csv")

print("\nGraph folder:", output_folder)

print("\n" + "=" * 60)
print("GRAPH CONSTRUCTION COMPLETED SUCCESSFULLY")
print("=" * 60)
