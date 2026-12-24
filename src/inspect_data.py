
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
file_path = BASE_DIR / "Data" / "heart.csv"
print("Dataset path:", file_path)
print("File exists:", file_path.exists())

# Correct Cleveland dataset column names
columns = [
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
    "num"
]

# Read CSV without treating first row as header
df = pd.read_csv(
    file_path,
    header=None,
    names=columns,
    na_values="?"
)

# Convert columns to numeric
for column in columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE ROWS =====")
print(df.duplicated().sum())

print("\n===== TARGET DISTRIBUTION =====")
print(df["num"].value_counts().sort_index())

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

print("\nInspection completed successfully!")
