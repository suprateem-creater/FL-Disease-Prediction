
from pathlib import Path
from ucimlrepo import fetch_ucirepo
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
output_path = BASE_DIR / "Data" / "heart_raw.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

# Step 1: Download dataset from UCI
heart = fetch_ucirepo(id=45)

# Step 2: Get input features
X = heart.data.features

# Step 3: Get target column
y = heart.data.targets

# Step 4: Combine features and target
df = pd.concat([X, y], axis=1)

# Step 5: Save original dataset
df.to_csv(output_path, index=False)
print("Original dataset downloaded to:", output_path)
print(df.head())
print("Dataset shape:", df.shape)
