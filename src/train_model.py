
from pathlib import Path

import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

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

TRAIN_FILE = BASE_DIR / "data" / "train.csv"
TEST_FILE = BASE_DIR / "data" / "test.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Feature columns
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

print("\n========== MODEL TRAINING ==========")

# Load datasets
train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

X = train_data[FEATURES]
y = train_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

print("Total training records:", len(X))
print("Testing records:", len(X_test))

# Split training data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Model training records:", len(X_train))
print("Validation records:", len(X_val))

# Define machine learning models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
}

results = {}
trained_models = {}

# Train and compare models using validation data only
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_val, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, average="macro", zero_division=0
    )

    results[name] = {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    trained_models[name] = model

    print("Validation Accuracy:", round(accuracy, 4))
    print("Validation F1 Score:", round(f1, 4))

# Compare validation results
results_df = pd.DataFrame(results.values())

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== VALIDATION MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select the best model using validation F1 score
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

print("\nSelected model:", best_name)

# Retrain selected model using all 4,000 training records
print("\nRetraining selected model using all training records...")

best_model.fit(X, y)

# Save final model
joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)

print("Final model saved successfully.")

# Evaluate the final model once on the untouched test dataset
best_predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, best_predictions)
precision = precision_score(
    y_test, best_predictions, average="macro", zero_division=0
)
recall = recall_score(
    y_test, best_predictions, average="macro", zero_division=0
)
f1 = f1_score(
    y_test, best_predictions, average="macro", zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

# Generate classification report
report = classification_report(
    y_test,
    best_predictions,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(REPORT_DIR / "classification_report.txt", "w") as file:
    file.write(f"Selected Model: {best_name}\n\n")
    file.write(report)

# Generate confusion matrix
labels = ["Weak", "Medium", "Strong"]

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=labels
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("\n========== PROCESS COMPLETED ==========")
print("Best model:", best_name)
print("Model saved:", MODEL_DIR / "best_model.joblib")
print("Comparison saved:", REPORT_DIR / "model_comparison.csv")
print("Classification report saved.")
print("Confusion matrix saved.")
