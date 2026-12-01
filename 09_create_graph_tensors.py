# ============================================================
# STEP 09: CREATE GRAPH TENSORS FOR PYTORCH GEOMETRIC
# PSX BANKING GNN VOLATILITY PREDICTION PROJECT
# ============================================================

import os
import pandas as pd
import numpy as np
import torch

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

BASE_DIR = os.getcwd()

TRAIN_FILE = os.path.join(
    BASE_DIR, "data", "processed", "train_GNN_scaled.csv"
)

TEST_FILE = os.path.join(
    BASE_DIR, "data", "processed", "test_GNN_scaled.csv"
)

NODE_FILE = os.path.join(
    BASE_DIR, "data", "graph", "node_mapping.csv"
)

EDGE_FILE = os.path.join(
    BASE_DIR, "data", "graph", "edge_list.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed", "graph_tensors"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. FEATURES AND TARGET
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
    "is_anomaly",
]

TARGET = "future_21d_volatility"

print("=" * 65)
print("CREATING GRAPH TENSORS")
print("=" * 65)

# ------------------------------------------------------------
# 3. LOAD DATA
# ------------------------------------------------------------

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)
node_df = pd.read_csv(NODE_FILE)
edge_df = pd.read_csv(EDGE_FILE)

print("\nFiles loaded successfully.")

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("Node mapping shape:", node_df.shape)
print("Edge list shape:", edge_df.shape)

# ------------------------------------------------------------
# 4. IDENTIFY NODE MAPPING COLUMNS
# ------------------------------------------------------------

node_df.columns = [
    str(col).strip().lower() for col in node_df.columns
]

ticker_candidates = [
    "ticker",
    "symbol",
    "company",
    "stock",
]

node_candidates = [
    "node_id",
    "node",
    "id",
    "index",
]

ticker_col = next(
    (col for col in ticker_candidates if col in node_df.columns),
    None
)

node_id_col = next(
    (col for col in node_candidates if col in node_df.columns),
    None
)

if ticker_col is None or node_id_col is None:
    raise ValueError(
        "Could not identify ticker and node ID columns "
        "in node_mapping.csv."
    )

node_df = node_df.sort_values(node_id_col).reset_index(drop=True)

node_df[ticker_col] = node_df[ticker_col].astype(str).str.strip()

node_df[node_id_col] = pd.to_numeric(
    node_df[node_id_col],
    errors="raise"
).astype(int)

TICKERS = node_df[ticker_col].tolist()

TICKER_TO_NODE = dict(
    zip(node_df[ticker_col], node_df[node_id_col])
)

NUM_NODES = len(TICKERS)

print("\nNode mapping:")
for ticker, node_id in TICKER_TO_NODE.items():
    print(f"{node_id}: {ticker}")

print("\nTotal nodes:", NUM_NODES)

# ------------------------------------------------------------
# 5. IDENTIFY EDGE LIST COLUMNS
# ------------------------------------------------------------

edge_df.columns = [
    str(col).strip().lower() for col in edge_df.columns
]

source_candidates = [
    "source",
    "source_node",
    "src",
    "from",
    "from_node",
    "node1",
    "node_i",
]

target_candidates = [
    "target",
    "target_node",
    "dst",
    "to",
    "to_node",
    "node2",
    "node_j",
]

weight_candidates = [
    "weight",
    "edge_weight",
    "correlation",
    "corr",
    "correlation_value",
]

source_col = next(
    (col for col in source_candidates if col in edge_df.columns),
    None
)

target_col = next(
    (col for col in target_candidates if col in edge_df.columns),
    None
)

weight_col = next(
    (col for col in weight_candidates if col in edge_df.columns),
    None
)

print("\nEdge list columns:", edge_df.columns.tolist())

if source_col is None or target_col is None:

    raise ValueError(
        "Could not identify source and target columns "
        "in edge_list.csv. Please send me its column names."
    )

# ------------------------------------------------------------
# 6. CONVERT EDGE LIST TO PYTORCH EDGE INDEX
# ------------------------------------------------------------

edge_pairs = []
edge_weights = []

for _, row in edge_df.iterrows():

    source_value = row[source_col]
    target_value = row[target_col]

    # Convert ticker names to node IDs if needed
    if isinstance(source_value, str):
        source_value = source_value.strip()

    if isinstance(target_value, str):
        target_value = target_value.strip()

    if source_value in TICKER_TO_NODE:
        source_id = TICKER_TO_NODE[source_value]
    else:
        source_id = int(source_value)

    if target_value in TICKER_TO_NODE:
        target_id = TICKER_TO_NODE[target_value]
    else:
        target_id = int(target_value)

    # Edge weight
    if weight_col is not None:
        weight = float(row[weight_col])
    else:
        weight = 1.0

    edge_pairs.append([source_id, target_id])
    edge_weights.append(weight)

edge_index = torch.tensor(
    edge_pairs,
    dtype=torch.long
).t().contiguous()

edge_weight = torch.tensor(
    edge_weights,
    dtype=torch.float32
)

print("\nGraph information:")
print("Number of nodes:", NUM_NODES)
print("Number of edges:", edge_index.shape[1])
print("Edge index shape:", tuple(edge_index.shape))
print("Edge weights shape:", tuple(edge_weight.shape))

print("\nEdge index example:")
print(edge_index[:, :5])

# ------------------------------------------------------------
# 7. VALIDATE GRAPH STRUCTURE
# ------------------------------------------------------------

if edge_index.shape[0] != 2:
    raise ValueError("Edge index must have shape (2, number_of_edges).")

if edge_index.min() < 0:
    raise ValueError("Negative node IDs found.")

if edge_index.max() >= NUM_NODES:
    raise ValueError("Edge index contains invalid node IDs.")

if len(edge_weights) != edge_index.shape[1]:
    raise ValueError("Edge weights and edges do not match.")

print("\nGraph validation: PASSED")

# ------------------------------------------------------------
# 8. VALIDATE DATASET COLUMNS
# ------------------------------------------------------------

REQUIRED_COLUMNS = FEATURES + [TARGET, "date", "ticker"]

for name, df in [
    ("Training", train_df),
    ("Testing", test_df),
]:

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing columns: {missing_columns}"
        )

# ------------------------------------------------------------
# 9. PREPARE EACH DATE AS A GRAPH SNAPSHOT
# ------------------------------------------------------------

def create_graph_snapshots(df, dataset_name):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df["ticker"] = df["ticker"].astype(str).str.strip()

    snapshots = []

    unique_dates = sorted(df["date"].unique())

    print(f"\nCreating {dataset_name} snapshots...")
    print("Total dates:", len(unique_dates))

    for current_date in unique_dates:

        daily_df = df[df["date"] == current_date].copy()

        # Sort banks according to fixed node mapping
        daily_df["node_id"] = daily_df["ticker"].map(
            TICKER_TO_NODE
        )

        daily_df = daily_df.sort_values("node_id")

        # Every graph must have all 10 banks
        if len(daily_df) != NUM_NODES:
            raise ValueError(
                f"Date {current_date} does not have "
                f"{NUM_NODES} bank observations."
            )

        if daily_df["ticker"].nunique() != NUM_NODES:
            raise ValueError(
                f"Duplicate or missing banks on {current_date}."
            )

        if daily_df["node_id"].isnull().any():
            raise ValueError(
                f"Unknown ticker found on {current_date}."
            )

        # Check correct node ordering
        expected_node_ids = list(range(NUM_NODES))

        actual_node_ids = daily_df["node_id"].tolist()

        if actual_node_ids != expected_node_ids:
            raise ValueError(
                f"Incorrect node order on {current_date}."
            )

        # Node features: 10 banks x 13 features
        X = daily_df[FEATURES].to_numpy(dtype=np.float32)

        # Target: future volatility for each bank
        y = daily_df[TARGET].to_numpy(dtype=np.float32)

        # Convert arrays to PyTorch tensors
        X_tensor = torch.tensor(
            X,
            dtype=torch.float32
        )

        y_tensor = torch.tensor(
            y,
            dtype=torch.float32
        )

        # Create snapshot
        snapshot = {
            "date": pd.Timestamp(current_date).strftime("%Y-%m-%d"),
            "tickers": TICKERS,
            "x": X_tensor,
            "y": y_tensor,
            "edge_index": edge_index,
            "edge_weight": edge_weight,
        }

        snapshots.append(snapshot)

    print(f"{dataset_name} snapshots created:", len(snapshots))

    return snapshots

# ------------------------------------------------------------
# 10. CREATE TRAINING AND TEST GRAPH SNAPSHOTS
# ------------------------------------------------------------

train_snapshots = create_graph_snapshots(
    train_df,
    "TRAINING"
)

test_snapshots = create_graph_snapshots(
    test_df,
    "TESTING"
)

# ------------------------------------------------------------
# 11. SAVE GRAPH TENSORS
# ------------------------------------------------------------

train_output = os.path.join(
    OUTPUT_DIR,
    "train_graph_snapshots.pt"
)

test_output = os.path.join(
    OUTPUT_DIR,
    "test_graph_snapshots.pt"
)

graph_output = os.path.join(
    OUTPUT_DIR,
    "graph_structure.pt"
)

torch.save(
    train_snapshots,
    train_output
)

torch.save(
    test_snapshots,
    test_output
)

torch.save(
    {
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "tickers": TICKERS,
        "ticker_to_node": TICKER_TO_NODE,
        "num_nodes": NUM_NODES,
        "num_features": len(FEATURES),
    },
    graph_output
)

# ------------------------------------------------------------
# 12. FINAL VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL GRAPH TENSOR VALIDATION")
print("=" * 65)

first_snapshot = train_snapshots[0]

print("\nFirst training snapshot:")
print("Date:", first_snapshot["date"])
print("X shape:", tuple(first_snapshot["x"].shape))
print("Y shape:", tuple(first_snapshot["y"].shape))
print("Edge index shape:", tuple(first_snapshot["edge_index"].shape))
print("Edge weights shape:", tuple(first_snapshot["edge_weight"].shape))

print("\nFeature tensor:")
print(first_snapshot["x"])

print("\nTarget tensor:")
print(first_snapshot["y"])

print("\nTrain snapshots:", len(train_snapshots))
print("Test snapshots:", len(test_snapshots))

# Confirm dimensions
assert first_snapshot["x"].shape == (NUM_NODES, len(FEATURES))
assert first_snapshot["y"].shape == (NUM_NODES,)
assert first_snapshot["edge_index"].shape[0] == 2

# Confirm no NaN or infinity
assert torch.isfinite(first_snapshot["x"]).all()
assert torch.isfinite(first_snapshot["y"]).all()
assert torch.isfinite(first_snapshot["edge_weight"]).all()

print("\nTensor validation: PASSED")

# ------------------------------------------------------------
# 13. REPORT SAVED FILES
# ------------------------------------------------------------

print("\nSaved files:")

print(train_output)
print(test_output)
print(graph_output)

print("\n" + "=" * 65)
print("GRAPH TENSOR CREATION COMPLETED SUCCESSFULLY")
print("=" * 65)