from pathlib import Path
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
input_path = BASE_DIR / "Data" / "heart_raw.csv"
output_path = BASE_DIR / "Data" / "heart_clean.csv"

# 1. Load dataset
df = pd.read_csv(input_path, na_values="?")

# 2. Ensure all columns are numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 3. Remove duplicates (good practice even if currently 0)
df = df.drop_duplicates()

# 4. Fill missing values in 'ca' and 'thal' with their mode (most frequent value)
for col in ["ca", "thal"]:
    df[col] = df[col].fillna(df[col].mode()[0])

# 5. Convert target 'num' to binary (0 = No Disease, 1 = Disease)
df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns=["num"])

# 6. Save cleaned dataset
df.to_csv(output_path, index=False)

print("Cleaned dataset saved to:", output_path)
print("Shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("\nTarget distribution:\n", df["target"].value_counts())
