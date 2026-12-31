# FL-Disease-Prediction

Heart disease prediction comparing centralized machine learning (Logistic Regression & MLP) against Federated Learning (**Flower FedAvg**) across 3 virtual hospitals using the UCI Cleveland Heart Disease dataset (303 rows, 13 features, binary target).

## Project Structure

```text
Data/
  heart.csv, heart_raw.csv       # Raw UCI Cleveland dataset
  heart_clean.csv                # Cleaned dataset (303 rows, 0 nulls, binary target)
  train.csv, test.csv            # Stratified 80/20 split (242 train / 61 unseen test)
  hospital_1.csv .. hospital_3.csv  # Balanced non-overlapping hospital splits (81/81/80 from train.csv)
src/
  download_data.py               # Download raw dataset from UCI
  inspect_data.py                # Basic dataset inspection
  clean_data.py                  # Clean raw data -> Data/heart_clean.csv
  split_data.py                  # Create leak-free train/test & 3 hospital splits
  model.py                       # Shared PyTorch MLP (13->32->16->1, Dropout 0.3) & helpers
  centralized/
    train_logistic_regression.py # Centralized Logistic Regression baseline
    train_mlp.py                 # Centralized PyTorch MLP baseline
    prepare_data.ipynb           # Logistic Regression notebook
    heart_mlp.ipynb              # MLP notebook
  federated/
    train_hospitals.py           # Local-only baselines (one model per hospital)
    server.py                    # Flower FedAvg coordinator (evaluates on Data/test.csv)
    client.py                    # Flower hospital client (id = 1, 2, 3)
outputs/
  fl_model.pt                    # Final federated global model weights
  fl_history.csv                 # Per-round global metrics (rounds 0–25)
  local_models/                  # Local-only hospital models & scalers (hospital_1..3)
  local_results/
    hospital_results.csv         # Local-only evaluation metrics on Data/test.csv
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run

Run all commands from the project root:

### 1. Prepare data (already generated in `Data/`)
```bash
python src/clean_data.py
python src/split_data.py
```
*(Note: `clean_data.py` mode-imputes the 6 missing values in `ca` and `thal` before splitting.)*

### 2. Centralized baselines
```bash
python src/centralized/train_logistic_regression.py
python src/centralized/train_mlp.py
```

### 3. Local-only hospital baselines
```bash
python src/federated/train_hospitals.py
```

### 4. Federated Learning (Flower FedAvg — 4 terminals)
Start the server first, then start all 3 hospital clients in parallel using `-m`:

```bash
# Terminal 1
python -m src.federated.server

# Terminals 2, 3, 4
python -m src.federated.client --id 1
python -m src.federated.client --id 2
python -m src.federated.client --id 3
```

## Current Results (`Data/test.csv`, 61 unseen rows)

| Model | Train Rows | Test Loss | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hospital 1 (local-only) | 81 | `0.3861` | `0.8361` | `0.8000` | `0.8571` | `0.8276` | `0.9275` |
| Hospital 2 (local-only) | 81 | `0.2983` | `0.8689` | `0.8846` | `0.8214` | `0.8519` | `0.9297` |
| Hospital 3 (local-only) | 80 | `0.3527` | `0.8525` | `0.8276` | `0.8571` | `0.8421` | `0.9329` |
| Centralized Logistic Regression | 242 | — | `0.9016` | `0.9231` | `0.8571` | `0.8889` | `0.9286` |
| Centralized MLP | 242 | `0.2821` | `0.8689` | `0.8571` | `0.8571` | `0.8571` | `0.9405` |
| Federated MLP (FedAvg, R25) | 242 | `0.2995` | `0.9016` | `0.9231` | `0.8571` | `0.8889` | `0.9329` |

*(Note: `client.py` and `server.py` share `src/centralized/mlp_scaler.pkl`, fit only on `train.csv` — zero test leakage, simulating securely aggregated feature statistics.)*

## Remaining Work
- Clinical Decision Support risk tiers (Step 7)
- Explainable AI with SHAP (Step 8)
- Streamlit web app (Step 9)
- End-to-end testing & plots (Step 10)
