
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Locate project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "password_features.csv"
DATA_DIR = BASE_DIR / "data"

# Required input columns
FEATURES = [
    "length",
    "uppercase_count",
    "lowercase_count",
    "digit_count",
    "special_char_count",
    "repetition_ratio",
    "common_pattern_flag"
]

TARGET = "strength"

print("\n========== DATA PREPROCESSING ==========")

# Load dataset
if not DATA_FILE.exists():
    raise FileNotFoundError("password_features.csv was not found.")

df = pd.read_csv(DATA_FILE)

# Check required columns
required_columns = FEATURES + [TARGET]
missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Keep only required columns
df = df[required_columns].copy()

print("\nOriginal dataset shape:", df.shape)

# Convert feature columns to numeric values
for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove records with missing values
before = len(df)
df = df.dropna(subset=required_columns)
print("Missing-value records removed:", before - len(df))

# Check target labels
valid_labels = ["Weak", "Medium", "Strong"]
df = df[df[TARGET].isin(valid_labels)].copy()

# Separate features and target
X = df[FEATURES]
y = df[TARGET]

# Ensure each class has enough records
class_counts = y.value_counts()

if len(class_counts) != 3 or class_counts.min() < 2:
    raise ValueError(
        "Each strength class needs at least two records for stratified splitting."
    )

# Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine features and labels for saving
train_data = X_train.copy()
train_data[TARGET] = y_train

test_data = X_test.copy()
test_data[TARGET] = y_test

# Save prepared datasets
train_path = DATA_DIR / "train.csv"
test_path = DATA_DIR / "test.csv"

train_data.to_csv(train_path, index=False)
test_data.to_csv(test_path, index=False)

# Display results
print("\n========== SPLIT RESULTS ==========")
print("Training records:", len(train_data))
print("Testing records:", len(test_data))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\n========== FILES SAVED ==========")
print(train_path)
print(test_path)

print("\nPreprocessing completed successfully!")
