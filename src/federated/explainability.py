print("XAI SCRIPT STARTED")
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import shap
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_PATH = BASE_DIR / "outputs" / "fl_model.pt"
SCALER_PATH = BASE_DIR / "src" / "centralized" / "mlp_scaler.pkl"
TEST_PATH = BASE_DIR / "Data" / "test.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "explainability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cpu")


# ==========================================
# 2. DEFINE EXISTING MLP ARCHITECTURE
# ==========================================

class Model(nn.Module):

    def __init__(self, in_features=13, h1=32, h2=16, out_features=1):

        super().__init__()

        self.drop = nn.Dropout(0.3)
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, out_features)

    def forward(self, x):

        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        x = self.fc3(x)

        return torch.sigmoid(x)


# ==========================================
# 3. LOAD GLOBAL FEDERATED MODEL
# ==========================================

print("\nLoading global federated model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Global model not found: {MODEL_PATH}"
    )

model = Model().to(device)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

model.eval()

print("Global model loaded successfully!")


# ==========================================
# 4. LOAD SCALER AND TEST DATA
# ==========================================

print("\nLoading test dataset...")

scaler = joblib.load(SCALER_PATH)

data = pd.read_csv(TEST_PATH)

X = data.drop(columns=["target"])
y = data["target"]

feature_names = X.columns.tolist()

X_scaled = scaler.transform(X)

X_tensor = torch.tensor(
    X_scaled,
    dtype=torch.float32
)

print("Dataset shape:", X.shape)
print("Features:", len(feature_names))


# ==========================================
# 5. SELECT BACKGROUND DATA
# ==========================================

# Background samples help SHAP
# establish a reference prediction.

background_size = min(50, len(X_tensor))

background = X_tensor[:background_size]


# ==========================================
# 6. CALCULATE SHAP VALUES
# ==========================================

print("\nCalculating SHAP values...")

explainer = shap.GradientExplainer(
    model,
    background
)

explain_size = min(100, len(X_tensor))

X_explain = X_tensor[:explain_size]

shap_values = explainer.shap_values(X_explain)

# Handle different SHAP output formats

if isinstance(shap_values, list):
    shap_values = shap_values[0]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 0]

shap_values = np.squeeze(shap_values)

print("SHAP values calculated successfully!")


# ==========================================
# 7. CREATE SHAP SUMMARY PLOT
# ==========================================

print("\nGenerating SHAP summary plot...")

plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values,
    X_explain.numpy(),
    feature_names=feature_names,
    show=False
)

plt.title("SHAP Feature Impact - Global Federated Model")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 8. CREATE FEATURE IMPORTANCE BAR CHART
# ==========================================

print("\nGenerating feature importance chart...")

importance = np.mean(
    np.abs(shap_values),
    axis=0
)

importance_df = pd.DataFrame({

    "Feature": feature_names,
    "Importance": importance

}).sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 7))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Mean Absolute SHAP Value")

plt.ylabel("Health Features")

plt.title("Feature Importance - Federated Model")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 9. SAVE FEATURE IMPORTANCE DATA
# ==========================================

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)


# ==========================================
# 10. SAVE INDIVIDUAL EXPLANATIONS
# ==========================================

explanation_df = pd.DataFrame(
    shap_values,
    columns=feature_names
)

explanation_df.to_csv(
    OUTPUT_DIR / "shap_values.csv",
    index=False
)


# ==========================================
# 11. DISPLAY TOP FEATURES
# ==========================================

print("\nTOP 5 IMPORTANT FEATURES")

print(
    importance_df.head(5).to_string(index=False)
)

print("\n===================================")
print("EXPLAINABLE AI COMPLETED!")
print("===================================")

print("\nGenerated files:")

print("1. shap_summary.png")
print("2. feature_importance.png")
print("3. feature_importance.csv")
print("4. shap_values.csv")

print("\nSaved inside:", OUTPUT_DIR)
