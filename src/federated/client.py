import argparse
from pathlib import Path

import flwr as fl
import joblib
import pandas as pd
import torch
import torch.nn as nn

from src.model import Model, evaluate, get_weights, set_weights

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "Data"
SCALER_PATH = BASE_DIR / "src" / "centralized" / "mlp_scaler.pkl"

LOCAL_EPOCHS = 5
LR = 1e-3
WEIGHT_DECAY = 1e-4


def load_hospital_data(hospital_id):
    df = pd.read_csv(DATA_DIR / f"hospital_{hospital_id}.csv")
    X = df.drop("target", axis=1)
    y = df["target"]

    scaler = joblib.load(SCALER_PATH)
    X_scaled = scaler.transform(X)

    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    y_t = torch.tensor(y.values, dtype=torch.float32).unsqueeze(1)
    return X_t, y_t


class HospitalClient(fl.client.NumPyClient):
    def __init__(self, hospital_id):
        self.hospital_id = hospital_id
        self.model = Model()
        self.criterion = nn.BCEWithLogitsLoss()
        self.X_t, self.y_t = load_hospital_data(hospital_id)

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
        )
        self.model.train()
        for _ in range(LOCAL_EPOCHS):
            optimizer.zero_grad()
            logits = self.model(self.X_t)
            loss = self.criterion(logits, self.y_t)
            loss.backward()
            optimizer.step()

        return get_weights(self.model), len(self.X_t), {}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        metrics = evaluate(self.model, self.X_t, self.y_t, self.criterion)
        return (
            float(metrics["loss"]),
            len(self.X_t),
            {"accuracy": float(metrics["accuracy"])},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, required=True, choices=[1, 2, 3])
    args = parser.parse_args()

    print(f"Starting Hospital {args.id} client...")
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=HospitalClient(args.id).to_client(),
    )
