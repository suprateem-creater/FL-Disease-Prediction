import sys
from pathlib import Path

import joblib
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.model import Model

MODEL_PATH = BASE_DIR / "outputs" / "fl_model.pt"
SCALER_PATH = BASE_DIR / "src" / "centralized" / "mlp_scaler.pkl"

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

DISCLAIMER = (
    "Educational/research decision-support prototype only — NOT a medical diagnosis. "
    "Always consult a qualified clinician for clinical decisions."
)


def load_fl_model_and_scaler(model_path=MODEL_PATH, scaler_path=SCALER_PATH):
    """Load the trained global Flower FedAvg model and its scaler."""
    model = Model()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict_risk_probability(patient: dict, model=None, scaler=None) -> float:
    """Return predicted heart-disease probability in [0, 1] for one patient."""
    if model is None or scaler is None:
        model, scaler = load_fl_model_and_scaler()

    row = pd.DataFrame([{col: patient[col] for col in FEATURE_NAMES}])
    X_scaled = scaler.transform(row)
    X_t = torch.tensor(X_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(X_t)).item()
    return float(prob)


def classify_risk(probability: float) -> dict:
    """Map predicted probability into Low / Moderate / High risk tier."""
    if probability < 0.35:
        return {
            "tier": "Low Risk",
            "color": "green",
            "recommendation": (
                "Continue routine preventive care, balanced diet, regular exercise, "
                "and periodic blood-pressure and cholesterol screening."
            ),
        }
    if probability < 0.65:
        return {
            "tier": "Moderate Risk",
            "color": "orange",
            "recommendation": (
                "Recommend clinical follow-up with a physician to review symptoms, "
                "risk factors, and consider confirmatory testing (e.g., ECG/stress test)."
            ),
        }
    return {
        "tier": "High Risk",
        "color": "red",
        "recommendation": (
            "Recommend prompt cardiology evaluation and diagnostic workup "
            "(e.g., stress testing, echocardiogram, or angiography as clinically indicated)."
        ),
    }


def extract_clinical_flags(patient: dict) -> list[str]:
    """Identify notable clinical risk factors from raw patient measurements."""
    flags = []

    if patient["age"] >= 60:
        flags.append(f"Age {int(patient['age'])} (older adult risk factor)")
    if patient["cp"] == 4:
        flags.append("Asymptomatic chest pain type (cp = 4, strongly associated with CAD)")
    if patient["trestbps"] >= 140:
        flags.append(f"Elevated resting blood pressure ({int(patient['trestbps'])} mm Hg >= 140)")
    if patient["chol"] >= 240:
        flags.append(f"High serum cholesterol ({int(patient['chol'])} mg/dl >= 240)")
    if patient["fbs"] == 1:
        flags.append("Elevated fasting blood sugar (> 120 mg/dl)")
    if patient["restecg"] in (1, 2):
        flags.append(f"Abnormal resting ECG (restecg = {int(patient['restecg'])})")
    if patient["thalach"] < 120:
        flags.append(f"Low max heart rate achieved ({int(patient['thalach'])} bpm < 120)")
    if patient["exang"] == 1:
        flags.append("Exercise-induced angina present (exang = 1)")
    if patient["oldpeak"] >= 1.5:
        flags.append(f"Elevated ST depression (oldpeak = {patient['oldpeak']:.1f} >= 1.5)")
    if patient["slope"] == 2:
        flags.append("Flat ST segment slope (slope = 2)")
    if patient["ca"] >= 1:
        flags.append(f"{int(patient['ca'])} major vessel(s) colored by fluoroscopy (ca >= 1)")
    if patient["thal"] == 7:
        flags.append("Reversible thalassemia defect (thal = 7)")
    elif patient["thal"] == 6:
        flags.append("Fixed thalassemia defect (thal = 6)")

    return flags


def assess_patient(patient: dict, model=None, scaler=None) -> dict:
    """Full Clinical Decision Support output for one patient."""
    prob = predict_risk_probability(patient, model=model, scaler=scaler)
    tier_info = classify_risk(prob)
    flags = extract_clinical_flags(patient)

    return {
        "probability": prob,
        "prediction": int(prob >= 0.5),
        "risk_tier": tier_info["tier"],
        "color": tier_info["color"],
        "recommendation": tier_info["recommendation"],
        "clinical_flags": flags,
        "disclaimer": DISCLAIMER,
    }


def format_report(assessment: dict) -> str:
    """Pretty text report for terminal display."""
    lines = [
        "=" * 55,
        "CLINICAL DECISION SUPPORT (CDS) REPORT",
        "=" * 55,
        f"Predicted Disease Probability : {assessment['probability'] * 100:.1f}%",
        f"Binary Prediction (>= 50%)    : {'Disease Present (1)' if assessment['prediction'] == 1 else 'No Disease (0)'}",
        f"Risk Tier                     : {assessment['risk_tier']}",
        "",
        "Clinical Risk Flags:",
    ]
    if assessment["clinical_flags"]:
        for flag in assessment["clinical_flags"]:
            lines.append(f"  - {flag}")
    else:
        lines.append("  - None triggered by rule thresholds.")

    lines.extend(
        [
            "",
            "Suggested Next Step:",
            f"  {assessment['recommendation']}",
            "",
            "Disclaimer:",
            f"  {assessment['disclaimer']}",
            "=" * 55,
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    test_df = pd.read_csv(BASE_DIR / "Data" / "test.csv")
    model, scaler = load_fl_model_and_scaler()

    # Demo on 2 real test rows: one target=0 and one target=1
    sample_low = test_df[test_df["target"] == 0].iloc[0]
    sample_high = test_df[test_df["target"] == 1].iloc[0]

    for label, row in [("Sample Low/Negative Patient (actual=0)", sample_low), ("Sample Positive Patient (actual=1)", sample_high)]:
        patient = {col: float(row[col]) for col in FEATURE_NAMES}
        print(f"\n>>> {label}")
        print(format_report(assess_patient(patient, model=model, scaler=scaler)))
