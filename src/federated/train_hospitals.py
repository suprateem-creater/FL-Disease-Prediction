import sys
from pathlib import Path

import joblib
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.model import Model, evaluate

DATA_DIR = BASE_DIR / "Data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "local_models"
RESULT_DIR = OUTPUT_DIR / "local_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 45
EPOCHS = 200
LR = 1e-3
WEIGHT_DECAY = 1e-4

device = torch.device("cpu")

# Load the shared unseen test set (61 rows) used by Centralized & Flower FL
test_df = pd.read_csv(DATA_DIR / "test.csv")
X_test_df = test_df.drop(columns=["target"])
y_test_t = torch.tensor(test_df["target"].values, dtype=torch.float32).unsqueeze(1).to(device)

criterion = nn.BCEWithLogitsLoss()
hospital_results = []

for hospital in range(1, 4):
    print("\n" + "=" * 40)
    print(f"TRAINING HOSPITAL {hospital} (LOCAL ONLY)")
    print("=" * 40)

    h_df = pd.read_csv(DATA_DIR / f"hospital_{hospital}.csv")
    X_train_df = h_df.drop(columns=["target"])
    y_train_t = torch.tensor(h_df["target"].values, dtype=torch.float32).unsqueeze(1).to(device)

    # Strict local-only scaling (fit only on this hospital's own rows)
    scaler = StandardScaler()
    X_train_t = torch.tensor(scaler.fit_transform(X_train_df), dtype=torch.float32).to(device)
    X_test_t = torch.tensor(scaler.transform(X_test_df), dtype=torch.float32).to(device)

    # Independent, reproducible model matching src/model.py
    torch.manual_seed(SEED)
    model = Model(in_features=X_train_t.shape[1]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = criterion(model(X_train_t), y_train_t)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}] Loss: {loss.item():.4f}")

    train_metrics = evaluate(model, X_train_t, y_train_t, criterion)
    test_metrics = evaluate(model, X_test_t, y_test_t, criterion)

    # Save compatible .pt model + its matching local scaler
    torch.save(model.state_dict(), MODEL_DIR / f"hospital_{hospital}.pt")
    joblib.dump(scaler, MODEL_DIR / f"hospital_{hospital}_scaler.pkl")

    print(
        f"\nHospital {hospital} ({len(h_df)} rows) | "
        f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f} | "
        f"Test Loss: {test_metrics['loss']:.4f}, Acc: {test_metrics['accuracy']:.4f}, "
        f"F1: {test_metrics['f1']:.4f}, AUC: {test_metrics['roc_auc']:.4f}"
    )

    hospital_results.append(
        {
            "Hospital": f"Hospital {hospital}",
            "Train Rows": len(h_df),
            "Train Loss": train_metrics["loss"],
            "Train Acc": train_metrics["accuracy"],
            "Test Loss": test_metrics["loss"],
            "Accuracy": test_metrics["accuracy"],
            "Precision": test_metrics["precision"],
            "Recall": test_metrics["recall"],
            "F1 Score": test_metrics["f1"],
            "ROC-AUC": test_metrics["roc_auc"],
        }
    )

results = pd.DataFrame(hospital_results)
results.to_csv(RESULT_DIR / "hospital_results.csv", index=False)

print("\n" + "=" * 45)
print("ALL THREE HOSPITALS TRAINED SUCCESSFULLY!")
print("=" * 45)
print("\nFinal Performance Results (shared Data/test.csv, 61 rows):")
print(results.to_string(index=False))
print("\nModels saved in:", MODEL_DIR)
print("Results saved in:", RESULT_DIR)
