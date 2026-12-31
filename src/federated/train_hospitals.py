
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "Data"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR = OUTPUT_DIR / "local_models"
RESULT_DIR = OUTPUT_DIR / "local_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cpu")

# =====================================
# 2. MLP NEURAL NETWORK
# =====================================

class HeartDiseaseModel(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)

        )

    def forward(self, x):

        return self.network(x)


# =====================================
# 3. LOAD HOSPITAL DATASETS
# =====================================

hospital_data = {}

for hospital in range(1, 4):

    file_path = DATA_DIR / f"hospital_{hospital}.csv"

    print(f"\nLoading Hospital {hospital} dataset...")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    print("Dataset shape:", data.shape)

    hospital_data[hospital] = data


# =====================================
# 4. IDENTIFY TARGET COLUMN
# =====================================

possible_targets = [
    "num",
    "target",
    "condition",
    "HeartDisease",
    "heart_disease"
]

columns = hospital_data[1].columns.tolist()

target_column = next(
    (col for col in possible_targets if col in columns),
    None
)

if target_column is None:

    raise ValueError(
        "Target column not found. "
        "Check the CSV column names."
    )

print("\nTarget column:", target_column)


# =====================================
# 5. PREPARE DATA
# =====================================

hospital_splits = {}

for hospital, data in hospital_data.items():

    if target_column not in data.columns:
        raise ValueError(
            f"Target column missing in Hospital {hospital}"
        )

    X = data.drop(columns=[target_column]).copy()

    # Convert categorical text columns if present
    X = pd.get_dummies(X, dtype=int)

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    raw_y = data[target_column]

    # Heart disease: num > 0 means disease
    if target_column == "num":
        y = (raw_y > 0).astype(int)
    else:
        y = raw_y.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    hospital_splits[hospital] = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }


# =====================================
# 6. COMMON FEATURE SCALING
# =====================================

# Common feature order for all hospitals
feature_columns = list(
    hospital_splits[1]["X_train"].columns
)

for hospital in range(1, 4):

    split = hospital_splits[hospital]

    # Align columns across hospitals
    split["X_train"] = split["X_train"].reindex(
        columns=feature_columns,
        fill_value=0
    )

    split["X_test"] = split["X_test"].reindex(
        columns=feature_columns,
        fill_value=0
    )

# Fit one common scaler on the combined training data.
# This is a simulated project preprocessing step.
combined_training_data = pd.concat(
    [
        hospital_splits[h]["X_train"]
        for h in range(1, 4)
    ],
    ignore_index=True
)

scaler = StandardScaler()
scaler.fit(combined_training_data)

joblib.dump(
    scaler,
    OUTPUT_DIR / "shared_scaler.pkl"
)

print("\nCommon feature scaling completed.")


# =====================================
# 7. TRAIN THREE HOSPITAL MODELS
# =====================================

hospital_results = []

for hospital in range(1, 4):

    print("\n" + "=" * 40)
    print(f"TRAINING HOSPITAL {hospital}")
    print("=" * 40)

    split = hospital_splits[hospital]

    X_train = scaler.transform(split["X_train"])
    X_test = scaler.transform(split["X_test"])

    y_train = split["y_train"].to_numpy()
    y_test = split["y_test"].to_numpy()

    X_train = torch.tensor(
        X_train, dtype=torch.float32
    )

    X_test = torch.tensor(
        X_test, dtype=torch.float32
    )

    y_train = torch.tensor(
        y_train.reshape(-1, 1),
        dtype=torch.float32
    )

    # Create independent model
    model = HeartDiseaseModel(
        input_size=X_train.shape[1]
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # =================================
    # 8. MODEL TRAINING
    # =================================

    epochs = 50

    for epoch in range(epochs):

        model.train()

        optimizer.zero_grad()

        outputs = model(X_train)

        loss = criterion(outputs, y_train)

        loss.backward()

        optimizer.step()

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Loss: {loss.item():.4f}"
            )

    # =================================
    # 9. MODEL EVALUATION
    # =================================

    model.eval()

    with torch.no_grad():

        predictions = model(X_test)

        probabilities = torch.sigmoid(predictions)

        predicted_labels = (
            probabilities >= 0.5
        ).int().numpy().flatten()

    actual_labels = y_test.flatten()

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    precision = precision_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    # =================================
    # 10. SAVE MODEL
    # =================================

    model_path = MODEL_DIR / f"hospital_{hospital}.pth"

    torch.save(
        model.state_dict(),
        model_path
    )

    print("\nHospital", hospital, "Results:")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    hospital_results.append({

        "Hospital": f"Hospital {hospital}",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1

    })


# =====================================
# 11. SAVE ALL RESULTS
# =====================================

results = pd.DataFrame(hospital_results)

results.to_csv(
    RESULT_DIR / "hospital_results.csv",
    index=False
)

print("\n" + "=" * 45)
print("ALL THREE HOSPITALS TRAINED SUCCESSFULLY!")
print("=" * 45)

print("\nFinal Performance Results:")
print(results.to_string(index=False))

print("\nModels saved in:", MODEL_DIR)
print("Results saved in:", RESULT_DIR)
