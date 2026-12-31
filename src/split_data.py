from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"

df = pd.read_csv(DATA_DIR / "heart_clean.csv")
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=12, stratify=df["target"]
)

train_df.to_csv(DATA_DIR / "train.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=12)
for i, (_, hospital_idx) in enumerate(skf.split(train_df, train_df["target"]), start=1):
    h_df = train_df.iloc[hospital_idx]
    out_path = DATA_DIR / f"hospital_{i}.csv"
    h_df.to_csv(out_path, index=False)
    print(f"hospital_{i}.csv: {h_df.shape}, target={h_df['target'].value_counts().sort_index().to_dict()}")


h_all = pd.concat([pd.read_csv(DATA_DIR / f"hospital_{i}.csv") for i in range(1, 4)])
overlap = pd.merge(h_all, test_df, how="inner", on=list(df.columns))
print(f"\ntrain.csv: {train_df.shape} | test.csv: {test_df.shape}")
print(f"Overlap between hospitals and test.csv: {len(overlap)}")