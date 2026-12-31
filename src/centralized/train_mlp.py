from pathlib import Path
import joblib
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent


class Model(nn.Module):
    def __init__(self, in_features=13, h1=32, h2=16, out_features=1):
        super().__init__()
        self.drop = nn.Dropout(0.3)
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, out_features)

    def forward(self, x):
        x = self.drop(F.relu(self.fc1(x)))    # rectified linear unit
        x = self.drop(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x


torch.manual_seed(45)     # random seed for reproducibility

train_df = pd.read_csv(BASE_DIR / "Data" / "train.csv")
test_df = pd.read_csv(BASE_DIR / "Data" / "test.csv")
print("Train shape:", train_df.shape, "| Test shape:", test_df.shape)

X_train = train_df.drop("target", axis=1)
y_train = train_df["target"]
X_test = test_df.drop("target", axis=1)
y_test = test_df["target"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_t  = torch.tensor(X_test_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
y_test_t  = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

model = Model()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

epochs = 200
losses = []
model.train()
for i in range(epochs):
    y_pred = model(X_train_t)
    loss = criterion(y_pred, y_train_t)
    losses.append(loss.item())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if i % 10 == 0:
        print(f'Epoch {i} and Loss: {loss}')

model.eval()
with torch.no_grad():
    train_logits = model(X_train_t)
    test_logits = model(X_test_t)

    train_loss = criterion(train_logits, y_train_t).item()
    test_loss = criterion(test_logits, y_test_t).item()

    train_acc = ((torch.sigmoid(train_logits) >= 0.5).float() == y_train_t).float().mean().item()
    test_acc = ((torch.sigmoid(test_logits) >= 0.5).float() == y_test_t).float().mean().item()

print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
print(f"Test  Loss: {test_loss:.4f} | Test  Acc: {test_acc:.4f}")

with torch.no_grad():
    test_probs = torch.sigmoid(test_logits).numpy().ravel()
    test_preds = (test_probs >= 0.5).astype(int)

y_true = y_test_t.numpy().ravel().astype(int)

print(f"Accuracy:  {accuracy_score(y_true, test_preds):.4f}")
print(f"Precision: {precision_score(y_true, test_preds):.4f}")
print(f"Recall:    {recall_score(y_true, test_preds):.4f}")
print(f"F1 Score:  {f1_score(y_true, test_preds):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_true, test_probs):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_true, test_preds))
print("\nClassification Report:\n", classification_report(y_true, test_preds))

torch.save(model.state_dict(), OUT_DIR / "heart_mlp.pt")
joblib.dump(scaler, OUT_DIR / "mlp_scaler.pkl")
