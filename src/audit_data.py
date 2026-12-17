
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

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

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
original = pd.read_csv(DATA_DIR / "password_features.csv")

print("\n========== DATASET AUDIT ==========")

# Dataset sizes
print("\nDataset sizes:")
print("Original:", len(original))
print("Training:", len(train))
print("Testing:", len(test))

# Duplicate records inside each dataset
print("\nDuplicate complete records:")
print("Original:", original.duplicated().sum())
print("Training:", train.duplicated().sum())
print("Testing:", test.duplicated().sum())

# Check overlapping feature combinations
train_features = train[FEATURES].drop_duplicates()
test_features = test[FEATURES].drop_duplicates()

overlap = train_features.merge(
    test_features,
    on=FEATURES,
    how="inner"
)

print("\nIdentical feature combinations in both datasets:")
print(len(overlap))

# Check whether overlapping features have conflicting labels
train_pairs = train[FEATURES + [TARGET]].drop_duplicates()
test_pairs = test[FEATURES + [TARGET]].drop_duplicates()

comparison = train_pairs.merge(
    test_pairs,
    on=FEATURES,
    how="inner",
    suffixes=("_train", "_test")
)

conflicts = comparison[
    comparison[TARGET + "_train"] != comparison[TARGET + "_test"]
]

print("Overlapping combinations with different labels:", len(conflicts))

# Class distribution
print("\nTraining class distribution:")
print(train[TARGET].value_counts())

print("\nTesting class distribution:")
print(test[TARGET].value_counts())

print("\n========== AUDIT COMPLETED ==========")
