
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save graphs without opening windows

import matplotlib.pyplot as plt
import seaborn as sns

# Find project directory automatically
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "password_features.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Check whether dataset exists
if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

# Load dataset
df = pd.read_csv(DATA_FILE)

print("\n========== DATASET INFORMATION ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("\nColumns:", list(df.columns))

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== STRENGTH DISTRIBUTION ==========")
print(df["strength"].value_counts())

sns.set_theme(style="whitegrid")

# 1. Strength distribution
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="strength",
    order=["Weak", "Medium", "Strong"]
)
plt.title("Password Strength Distribution")
plt.xlabel("Strength")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(REPORT_DIR / "strength_distribution.png", dpi=300)
plt.close()

# 2. Length distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="length", bins=20, kde=True)
plt.title("Length Feature Distribution")
plt.xlabel("Length")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(REPORT_DIR / "length_distribution.png", dpi=300)
plt.close()

# 3. Character feature comparison
features = [
    "uppercase_count",
    "lowercase_count",
    "digit_count",
    "special_char_count"
]

plt.figure(figsize=(9, 5))
df[features].mean().plot(kind="bar")
plt.title("Average Character Feature Values")
plt.ylabel("Average Count")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(REPORT_DIR / "character_features.png", dpi=300)
plt.close()

# 4. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

# 5. Combined dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.countplot(
    data=df,
    x="strength",
    order=["Weak", "Medium", "Strong"],
    ax=axes[0, 0]
)
axes[0, 0].set_title("Strength Distribution")

sns.histplot(data=df, x="length", bins=20, kde=True, ax=axes[0, 1])
axes[0, 1].set_title("Length Distribution")

df[features].mean().plot(kind="bar", ax=axes[1, 0])
axes[1, 0].set_title("Average Character Features")
axes[1, 0].tick_params(axis="x", rotation=25)

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Correlation Heatmap")

plt.tight_layout()
fig.savefig(REPORT_DIR / "all_graphs.png", dpi=300)
plt.close(fig)

print("\n========== EDA COMPLETED ==========")
print("All five graph files saved successfully!")

for file in sorted(REPORT_DIR.glob("*.png")):
    print("Saved:", file.name)

print("\nReports folder:", REPORT_DIR)
