import sys
from pathlib import Path
import joblib
import pandas as pd
import torch

base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))

from src.model import Model

model_path = base_dir / "outputs" / "fl_model.pt"
scaler_path = base_dir / "src" / "centralized" / "mlp_scaler.pkl"

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

DISCLAIMER = "Educational/research prototype only — NOT a medical diagnosis."


def predict_probability(patient: dict, model, scaler) -> float:
    row = pd.DataFrame([{col: patient[col] for col in FEATURE_NAMES}])
    X_scaled = scaler.transform(row)
    X_t = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        logit = model(X_t)
        prob = torch.sigmoid(logit).item()

    return prob


def classify_risk(prob: float) -> tuple[str, str]:
    if prob < 0.35:
        return "Low Risk", "Continue routine preventive care and regular checkups."
    elif prob < 0.65:
        return "Moderate Risk", "Follow up with a physician; consider ECG or stress testing."
    else:
        return "High Risk", "Recommend prompt cardiology evaluation and diagnostic workup."


def get_flags(patient: dict) -> list[str]:
    flags = []
    if patient["age"] >= 60:
        flags.append(f"Age {int(patient['age'])} (older adult risk factor)")
    if patient["cp"] == 4:
        flags.append("Asymptomatic chest pain (cp = 4)")
    if patient["trestbps"] >= 140:
        flags.append(f"High blood pressure ({int(patient['trestbps'])} mm Hg)")
    if patient["chol"] >= 240:
        flags.append(f"High cholesterol ({int(patient['chol'])} mg/dl)")
    if patient["fbs"] == 1:
        flags.append("High fasting blood sugar (> 120 mg/dl)")
    if patient["restecg"] in (1, 2):
        flags.append(f"Abnormal resting ECG (restecg = {int(patient['restecg'])})")
    if patient["thalach"] < 120:
        flags.append(f"Low max heart rate ({int(patient['thalach'])} bpm)")
    if patient["exang"] == 1:
        flags.append("Exercise-induced angina present")
    if patient["oldpeak"] >= 1.5:
        flags.append(f"Elevated ST depression (oldpeak = {patient['oldpeak']})")
    if patient["slope"] == 2:
        flags.append("Flat ST segment slope (slope = 2)")
    if patient["ca"] >= 1:
        flags.append(f"{int(patient['ca'])} major vessel(s) colored")
    if patient["thal"] in (6, 7):
        flags.append(f"Abnormal thalassemia result (thal = {int(patient['thal'])})")
    return flags


if __name__ == "__main__":
    model = Model()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    scaler = joblib.load(scaler_path)

    test_df = pd.read_csv(base_dir / "Data" / "test.csv")

    for actual in [0, 1]:
        row = test_df[test_df["target"] == actual].iloc[0]
        patient = {col: float(row[col]) for col in FEATURE_NAMES}

        prob = predict_probability(patient, model, scaler)
        tier, advice = classify_risk(prob)
        flags = get_flags(patient)

        print(f"\n=== Actual Target: {actual} ===")
        print(f"Probability : {prob * 100:.1f}%")
        print(f"Risk Tier   : {tier}")
        print("Flags       :", flags if flags else "None")
        print(f"Next Step   : {advice}")
        print(f"Disclaimer  : {DISCLAIMER}")
