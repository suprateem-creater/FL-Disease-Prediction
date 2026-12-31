import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_shap_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cds import FEATURE_NAMES, load_fl_model_and_scaler

DATA_DIR = BASE_DIR / "Data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def make_predict_fn(model, scaler):
    """Wrap PyTorch FL model + scaler into a NumPy -> probability function for SHAP."""
    def predict_fn(X):
        if isinstance(X, pd.DataFrame):
            X_df = X[FEATURE_NAMES]
        else:
            X_df = pd.DataFrame(X, columns=FEATURE_NAMES)
        X_scaled = scaler.transform(X_df)
        X_t = torch.tensor(X_scaled, dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(X_t)).cpu().numpy().ravel()
        return probs

    return predict_fn


def load_background_data(n_samples=60, random_state=45):
    """Sample a background reference set from Data/train.csv (never test.csv)."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")[FEATURE_NAMES]
    if len(train_df) > n_samples:
        return train_df.sample(n=n_samples, random_state=random_state).reset_index(drop=True)
    return train_df.reset_index(drop=True)


def build_explainer(model, scaler, background_df=None):
    """Create a SHAP KernelExplainer for the global Flower FedAvg model."""
    if background_df is None:
        background_df = load_background_data()
    predict_fn = make_predict_fn(model, scaler)
    # Use a compact k-means summary of training rows for fast, stable SHAP values
    background_summary = shap.kmeans(background_df.values, 20)
    explainer = shap.KernelExplainer(predict_fn, background_summary)
    return explainer, predict_fn


def explain_patient(patient: dict, explainer, predict_fn, nsamples=200) -> dict:
    """Compute per-feature SHAP contributions for a single patient dict."""
    row_df = pd.DataFrame([{col: float(patient[col]) for col in FEATURE_NAMES}])
    prob = float(predict_fn(row_df)[0])
    shap_vals = explainer.shap_values(row_df.values, nsamples=nsamples, silent=True)
    shap_arr = np.asarray(shap_vals).ravel()
    base_value = float(np.asarray(explainer.expected_value).ravel()[0])

    contributions = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "value": [float(patient[col]) for col in FEATURE_NAMES],
            "shap_value": shap_arr,
            "abs_shap": np.abs(shap_arr),
            "effect": ["Increases risk" if v > 0 else "Decreases risk" for v in shap_arr],
        }
    ).sort_values("abs_shap", ascending=False).reset_index(drop=True)

    return {
        "probability": prob,
        "base_value": base_value,
        "contributions": contributions,
    }


def save_patient_plot(explanation: dict, out_path: Path, title="Single Patient SHAP Explanation"):
    """Save a horizontal bar chart showing how each feature shifted one patient's risk."""
    df = explanation["contributions"].sort_values("shap_value", ascending=True)
    colors = ["#E11D48" if v > 0 else "#0D9488" for v in df["shap_value"]]
    labels = [f"{f} = {val:g}" for f, val in zip(df["feature"], df["value"])]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh(labels, df["shap_value"], color=colors)
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_xlabel("SHAP Value (impact on predicted disease probability)")
    ax.set_title(
        f"{title}\nBase risk: {explanation['base_value']*100:.1f}%  →  "
        f"Predicted risk: {explanation['probability']*100:.1f}%",
        fontsize=11,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    model, scaler = load_fl_model_and_scaler()
    background_df = load_background_data()
    explainer, predict_fn = build_explainer(model, scaler, background_df)

    test_full = pd.read_csv(DATA_DIR / "test.csv")
    X_test_df = test_full[FEATURE_NAMES]

    print(f"Computing SHAP values for {len(X_test_df)} unseen test patients...")
    shap_values = explainer.shap_values(X_test_df.values, nsamples=200, silent=True)
    shap_arr = np.asarray(shap_values)

    # 1. Ranked global feature importance CSV
    mean_abs = np.abs(shap_arr).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": FEATURE_NAMES, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)

    print("\nGlobal Feature Importance (mean |SHAP| on Data/test.csv):")
    print(importance_df.to_string(index=False))

    # 2. Global beeswarm summary plot
    plt.figure(figsize=(8.5, 5.5))
    shap.summary_plot(shap_arr, X_test_df, show=False)
    plt.title("SHAP Summary — Federated Heart Disease MLP (FedAvg)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Global mean |SHAP| bar plot
    plt.figure(figsize=(8.0, 4.8))
    shap.summary_plot(shap_arr, X_test_df, plot_type="bar", show=False)
    plt.title("Global Feature Importance (mean |SHAP|)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Single positive test patient explanation + chart
    pos_row = test_full[test_full["target"] == 1].iloc[0]
    sample_patient = {col: float(pos_row[col]) for col in FEATURE_NAMES}
    explanation = explain_patient(sample_patient, explainer, predict_fn)
    save_patient_plot(
        explanation,
        OUTPUT_DIR / "shap_sample_patient.png",
        title="Single Patient Explanation (Actual Target = 1)",
    )

    print(
        f"\nSample positive patient: base={explanation['base_value']*100:.1f}%, "
        f"predicted={explanation['probability']*100:.1f}%"
    )
    print("Top 5 contributing features:")
    print(explanation["contributions"].head(5).to_string(index=False))

    print("\nSaved:")
    print("  -", OUTPUT_DIR / "shap_importance.csv")
    print("  -", OUTPUT_DIR / "shap_summary.png")
    print("  -", OUTPUT_DIR / "shap_bar.png")
    print("  -", OUTPUT_DIR / "shap_sample_patient.png")


if __name__ == "__main__":
    main()
