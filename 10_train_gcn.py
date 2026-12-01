# ============================================================
# STEP 10: TRAIN FIRST GNN MODEL - GCN
# PSX BANKING VOLATILITY PREDICTION
# ============================================================

import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch_geometric.nn import GCNConv
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

print("=" * 65)
print("GCN MODEL TRAINING")
print("=" * 65)

print("Device:", DEVICE)
print("PyTorch version:", torch.__version__)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = os.getcwd()

TENSOR_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "graph_tensors"
)

TRAIN_FILE = os.path.join(
    TENSOR_DIR,
    "train_graph_snapshots.pt"
)

TEST_FILE = os.path.join(
    TENSOR_DIR,
    "test_graph_snapshots.pt"
)

GRAPH_FILE = os.path.join(
    TENSOR_DIR,
    "graph_structure.pt"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "gcn"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 3. LOAD GRAPH DATA
# ============================================================

print("\nLoading graph snapshots...")

train_snapshots = torch.load(
    TRAIN_FILE,
    map_location="cpu"
)

test_snapshots = torch.load(
    TEST_FILE,
    map_location="cpu"
)

graph_structure = torch.load(
    GRAPH_FILE,
    map_location="cpu"
)

edge_index = graph_structure["edge_index"].to(DEVICE)

edge_weight = graph_structure["edge_weight"].to(DEVICE)

TICKERS = graph_structure["tickers"]

NUM_NODES = graph_structure["num_nodes"]

NUM_FEATURES = graph_structure["num_features"]

print("Training snapshots:", len(train_snapshots))
print("Testing snapshots:", len(test_snapshots))
print("Nodes:", NUM_NODES)
print("Features:", NUM_FEATURES)
print("Edges:", edge_index.shape[1])


# ============================================================
# 4. CHRONOLOGICAL TRAIN-VALIDATION SPLIT
# ============================================================

print("\nCreating chronological validation split...")

total_train_dates = len(train_snapshots)

split_index = int(total_train_dates * 0.80)

# Validation is the final 20% of training dates
validation_snapshots = train_snapshots[split_index:]

# Purge 21 trading-date snapshots from the end of
# model-training data to reduce target-window overlap
PURGE_DAYS = 21

training_end_index = split_index - PURGE_DAYS

if training_end_index <= 0:
    raise ValueError("Not enough dates after purging.")

model_train_snapshots = train_snapshots[
    :training_end_index
]

print("\nChronological split:")
print("Original training dates:", total_train_dates)
print("Model training dates:", len(model_train_snapshots))
print("Purged dates:", PURGE_DAYS)
print("Validation dates:", len(validation_snapshots))

print(
    "\nModel training start:",
    model_train_snapshots[0]["date"]
)

print(
    "Model training end:",
    model_train_snapshots[-1]["date"]
)

print(
    "Validation start:",
    validation_snapshots[0]["date"]
)

print(
    "Validation end:",
    validation_snapshots[-1]["date"]
)


# ============================================================
# 5. GCN MODEL ARCHITECTURE
# ============================================================

class GCNModel(nn.Module):

    def __init__(
        self,
        input_features,
        hidden_channels_1=32,
        hidden_channels_2=16,
        dropout=0.20
    ):

        super().__init__()

        # First graph convolution
        self.conv1 = GCNConv(
            input_features,
            hidden_channels_1
        )

        # Second graph convolution
        self.conv2 = GCNConv(
            hidden_channels_1,
            hidden_channels_2
        )

        # Dropout regularization
        self.dropout = nn.Dropout(dropout)

        # Output layer: one prediction per bank
        self.output_layer = nn.Linear(
            hidden_channels_2,
            1
        )

        self.relu = nn.ReLU()

    def forward(
        self,
        x,
        edge_index,
        edge_weight
    ):

        # Graph convolution layer 1
        x = self.conv1(
            x,
            edge_index,
            edge_weight=edge_weight
        )

        x = self.relu(x)

        x = self.dropout(x)

        # Graph convolution layer 2
        x = self.conv2(
            x,
            edge_index,
            edge_weight=edge_weight
        )

        x = self.relu(x)

        # Final prediction layer
        x = self.output_layer(x)

        # Shape: (10, 1) -> (10,)
        x = x.squeeze(-1)

        return x


# ============================================================
# 6. INITIALIZE MODEL
# ============================================================

model = GCNModel(
    input_features=NUM_FEATURES,
    hidden_channels_1=32,
    hidden_channels_2=16,
    dropout=0.20
).to(DEVICE)

print("\nModel architecture:")
print(model)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nTrainable parameters:", total_parameters)


# ============================================================
# 7. LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=0.0005
)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=10
)


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate_model(snapshots):

    model.eval()

    actual_values = []
    predicted_values = []

    total_loss = 0.0

    with torch.no_grad():

        for snapshot in snapshots:

            x = snapshot["x"].to(DEVICE)

            y = snapshot["y"].to(DEVICE)

            prediction = model(
                x,
                edge_index,
                edge_weight
            )

            loss = criterion(
                prediction,
                y
            )

            total_loss += loss.item()

            actual_values.extend(
                y.cpu().numpy().tolist()
            )

            predicted_values.extend(
                prediction.cpu().numpy().tolist()
            )

    actual_values = np.array(actual_values)

    predicted_values = np.array(predicted_values)

    average_loss = total_loss / len(snapshots)

    mae = mean_absolute_error(
        actual_values,
        predicted_values
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_values,
            predicted_values
        )
    )

    r2 = r2_score(
        actual_values,
        predicted_values
    )

    return {
        "loss": average_loss,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "actual": actual_values,
        "predicted": predicted_values
    }


# ============================================================
# 9. TRAINING SETTINGS
# ============================================================

MAX_EPOCHS = 300

PATIENCE = 30

best_validation_loss = float("inf")

epochs_without_improvement = 0

best_model_state = None

training_history = []

print("\n" + "=" * 65)
print("STARTING GCN TRAINING")
print("=" * 65)

start_training_time = time.time()


# ============================================================
# 10. TRAINING LOOP
# ============================================================

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    epoch_training_loss = 0.0

    # Shuffle graph dates only inside the training period
    shuffled_snapshots = model_train_snapshots.copy()

    random.shuffle(shuffled_snapshots)

    for snapshot in shuffled_snapshots:

        x = snapshot["x"].to(DEVICE)

        y = snapshot["y"].to(DEVICE)

        optimizer.zero_grad()

        prediction = model(
            x,
            edge_index,
            edge_weight
        )

        loss = criterion(
            prediction,
            y
        )

        loss.backward()

        optimizer.step()

        epoch_training_loss += loss.item()

    average_training_loss = (
        epoch_training_loss / len(model_train_snapshots)
    )

    # Evaluate on chronological validation data
    validation_metrics = evaluate_model(
        validation_snapshots
    )

    validation_loss = validation_metrics["loss"]

    scheduler.step(validation_loss)

    current_learning_rate = optimizer.param_groups[0]["lr"]

    training_history.append({
        "epoch": epoch,
        "training_loss": average_training_loss,
        "validation_loss": validation_loss,
        "validation_mae": validation_metrics["mae"],
        "validation_rmse": validation_metrics["rmse"],
        "validation_r2": validation_metrics["r2"],
        "learning_rate": current_learning_rate
    })

    # Display progress
    if epoch == 1 or epoch % 10 == 0:

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {average_training_loss:.6f} | "
            f"Val Loss: {validation_loss:.6f} | "
            f"Val MAE: {validation_metrics['mae']:.6f} | "
            f"Val RMSE: {validation_metrics['rmse']:.6f} | "
            f"Val R2: {validation_metrics['r2']:.4f}"
        )

    # Early stopping
    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print(
            f"\nEarly stopping at epoch {epoch}."
        )

        break


# ============================================================
# 11. RESTORE BEST MODEL
# ============================================================

if best_model_state is None:

    raise RuntimeError(
        "Training did not produce a valid model."
    )

model.load_state_dict(best_model_state)

model.eval()

training_time = time.time() - start_training_time

print("\nTraining completed.")

print(
    f"Total training time: {training_time:.4f} seconds"
)


# ============================================================
# 12. FINAL VALIDATION RESULTS
# ============================================================

final_validation = evaluate_model(
    validation_snapshots
)

print("\n" + "=" * 65)
print("FINAL GCN VALIDATION RESULTS")
print("=" * 65)

print(
    f"Validation MAE:  "
    f"{final_validation['mae']:.6f}"
)

print(
    f"Validation RMSE: "
    f"{final_validation['rmse']:.6f}"
)

print(
    f"Validation R2:   "
    f"{final_validation['r2']:.6f}"
)

print(
    f"Validation Loss: "
    f"{final_validation['loss']:.6f}"
)


# ============================================================
# 13. SAVE MODEL
# ============================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "GCN_best_model.pt"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_features": NUM_FEATURES,
        "hidden_channels_1": 32,
        "hidden_channels_2": 16,
        "dropout": 0.20,
        "tickers": TICKERS,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "best_validation_loss": best_validation_loss,
        "validation_mae": final_validation["mae"],
        "validation_rmse": final_validation["rmse"],
        "validation_r2": final_validation["r2"],
        "training_time_seconds": training_time
    },
    MODEL_PATH
)

print("\nBest model saved:")
print(MODEL_PATH)


# ============================================================
# 14. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    training_history
)

HISTORY_PATH = os.path.join(
    OUTPUT_DIR,
    "GCN_training_history.csv"
)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)

print("\nTraining history saved:")
print(HISTORY_PATH)


# ============================================================
# 15. SAVE VALIDATION PREDICTIONS
# ============================================================

validation_actual = final_validation["actual"]

validation_predicted = final_validation["predicted"]

validation_records = []

for snapshot_index, snapshot in enumerate(
    validation_snapshots
):

    start_index = snapshot_index * NUM_NODES

    end_index = start_index + NUM_NODES

    actual_for_date = validation_actual[
        start_index:end_index
    ]

    predicted_for_date = validation_predicted[
        start_index:end_index
    ]

    for node_index, ticker in enumerate(TICKERS):

        validation_records.append({

            "date": snapshot["date"],

            "ticker": ticker,

            "actual_future_21d_volatility":
                actual_for_date[node_index],

            "predicted_future_21d_volatility":
                predicted_for_date[node_index],

            "absolute_error": abs(
                actual_for_date[node_index]
                - predicted_for_date[node_index]
            )

        })


validation_predictions_df = pd.DataFrame(
    validation_records
)

PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "GCN_validation_predictions.csv"
)

validation_predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

print("\nValidation predictions saved:")
print(PREDICTIONS_PATH)


# ============================================================
# 16. SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame([{

    "Model": "GCN",

    "Validation_MAE": final_validation["mae"],

    "Validation_RMSE": final_validation["rmse"],

    "Validation_R2": final_validation["r2"],

    "Training_Time_Seconds": training_time,

    "Best_Epoch": len(training_history),

    "Training_Snapshots": len(model_train_snapshots),

    "Validation_Snapshots": len(validation_snapshots),

    "Number_of_Nodes": NUM_NODES,

    "Number_of_Edges": edge_index.shape[1],

    "Number_of_Features": NUM_FEATURES

}])

METRICS_PATH = os.path.join(
    OUTPUT_DIR,
    "GCN_validation_metrics.csv"
)

metrics_df.to_csv(
    METRICS_PATH,
    index=False
)

print("\nMetrics saved:")
print(METRICS_PATH)


# ============================================================
# 17. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("GCN TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nModel:", "GCN")

print("Training dates:", len(model_train_snapshots))

print("Validation dates:", len(validation_snapshots))

print("Test dates:", len(test_snapshots))

print("\nValidation MAE:", final_validation["mae"])

print("Validation RMSE:", final_validation["rmse"])

print("Validation R2:", final_validation["r2"])

print("\nSaved files:")

print("1.", MODEL_PATH)

print("2.", HISTORY_PATH)

print("3.", PREDICTIONS_PATH)

print("4.", METRICS_PATH)

print("\nNOTE:")
print(
    "The test dataset has not been evaluated yet. "
    "It will remain untouched until model comparison "
    "and selection are completed."
)

print("\n" + "=" * 65)