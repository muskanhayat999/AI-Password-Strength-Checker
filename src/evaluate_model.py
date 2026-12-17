
from pathlib import Path

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
TEST_PATH = BASE_DIR / "data" / "test.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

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

# Check files
if not MODEL_PATH.exists():
    raise FileNotFoundError("best_model.joblib not found.")

if not TEST_PATH.exists():
    raise FileNotFoundError("test.csv not found. Run preprocess.py first.")

# Load model and test data
model = joblib.load(MODEL_PATH)
test_df = pd.read_csv(TEST_PATH)

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# Generate predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

# Print results
print("\n========== FINAL MODEL EVALUATION ==========")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")
report = classification_report(
    y_test,
    y_pred,
    labels=["Weak", "Medium", "Strong"],
    zero_division=0
)

print(report)

# Save classification report
report_path = REPORT_DIR / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("FINAL MODEL EVALUATION\n\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1-score: {f1:.4f}\n\n")
    file.write(report)

# Create confusion matrix
labels = ["Weak", "Medium", "Strong"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Final Model Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "final_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nEvaluation completed successfully!")
print("Report saved:", report_path)
print("Confusion matrix saved: final_confusion_matrix.png")
