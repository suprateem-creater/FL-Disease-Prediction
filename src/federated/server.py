from pathlib import Path

import flwr as fl
import joblib
import pandas as pd
import torch
import torch.nn as nn

from src.model import Model, evaluate, get_weights, set_weights

BASE_DIR = Path(__file__).resolve().parent.parent.parent
TEST_PATH = BASE_DIR / "Data" / "test.csv"
SCALER_PATH = BASE_DIR / "src" / "centralized" / "mlp_scaler.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

NUM_ROUNDS = 25


def load_test_data():
    df = pd.read_csv(TEST_PATH)
    X = df.drop("target", axis=1)
    y = df["target"]

    scaler = joblib.load(SCALER_PATH)
    X_scaled = scaler.transform(X)

    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    y_t = torch.tensor(y.values, dtype=torch.float32).unsqueeze(1)
    return X_t, y_t


def make_evaluate_fn(X_test_t, y_test_t, history):
    model = Model()
    criterion = nn.BCEWithLogitsLoss()

    def evaluate_fn(server_round, parameters, config):
        set_weights(model, parameters)
        metrics = evaluate(model, X_test_t, y_test_t, criterion)

        history.append(
            {
                "round": server_round,
                "loss": metrics["loss"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
            }
        )

        print(
            f"[Round {server_round:2d}] "
            f"Loss: {metrics['loss']:.4f} | "
            f"Acc: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1']:.4f} | "
            f"AUC: {metrics['roc_auc']:.4f}"
        )

        if server_round == NUM_ROUNDS:
            torch.save(model.state_dict(), OUTPUT_DIR / "fl_model.pt")
            print("\nFinal Confusion Matrix:\n", metrics["confusion_matrix"])
            print(f"Saved global model to {OUTPUT_DIR / 'fl_model.pt'}")

        return metrics["loss"], {
            "accuracy": metrics["accuracy"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
        }

    return evaluate_fn


if __name__ == "__main__":
    torch.manual_seed(45)
    init_model = Model()
    X_test_t, y_test_t = load_test_data()
    history = []

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        initial_parameters=fl.common.ndarrays_to_parameters(get_weights(init_model)),
        evaluate_fn=make_evaluate_fn(X_test_t, y_test_t, history),
    )

    print(f"Starting Flower FedAvg server for {NUM_ROUNDS} rounds...")
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "fl_history.csv", index=False)
    print(f"Saved training history to {OUTPUT_DIR / 'fl_history.csv'}")
