from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent

train_df = pd.read_csv(BASE_DIR / "Data" / "train.csv")
test_df = pd.read_csv(BASE_DIR / "Data" / "test.csv")

X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]
X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

scaler = StandardScaler()
X_train_prepared = pd.DataFrame(
    scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
)
X_test_prepared = pd.DataFrame(
    scaler.transform(X_test), columns=X_test.columns, index=X_test.index
)

model = LogisticRegression()
model.fit(X_train_prepared, y_train)

y_pred = model.predict(X_test_prepared)
y_prob = model.predict_proba(X_test_prepared)[:, 1]

acc = accuracy_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)
cl = classification_report(y_test, y_pred)
print("Accuracy:", acc)
print("ROC AUC Score:", roc)
print("Confusion Matrix:\n", cm)
print("Classification Report:\n", cl)

joblib.dump(model, OUT_DIR / "logistic_regression_model.pkl")
joblib.dump(scaler, OUT_DIR / "scaler.pkl")
joblib.dump(X_train_prepared, OUT_DIR / "X_train_prepared.pkl")
