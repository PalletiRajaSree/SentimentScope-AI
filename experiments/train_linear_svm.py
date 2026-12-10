
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse
import joblib

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed" / "imdb_tfidf"

MODEL_DIR = ROOT_DIR / "models" / "classifiers"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"

MODEL_PATH = MODEL_DIR / "linear_svm.joblib"
METRICS_PATH = METRICS_DIR / "linear_svm.json"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("=" * 60)
print("SENTIMENTSCOPE AI - LINEAR SVM")
print("=" * 60)

print("\nLoading TF-IDF features...")

X_train = scipy.sparse.load_npz(DATA_DIR / "X_train.npz")
X_test = scipy.sparse.load_npz(DATA_DIR / "X_test.npz")

y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training matrix:", X_train.shape)
print("Testing matrix:", X_test.shape)


# --------------------------------------------------
# 3. INITIALIZE MODEL
# --------------------------------------------------

print("\nInitializing Linear SVM...")

model = LinearSVC(
    C=1.0,
    max_iter=2000,
    random_state=42
)


# --------------------------------------------------
# 4. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Linear SVM...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print(f"Training completed in {training_time:.4f} seconds.")


# --------------------------------------------------
# 5. PREDICTIONS
# --------------------------------------------------

print("\nPredicting test data...")

y_pred = model.predict(X_test)


# --------------------------------------------------
# 6. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="binary", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="binary", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="binary", zero_division=0
)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"],
    output_dict=True,
    zero_division=0
)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("LINEAR SVM EVALUATION RESULTS")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Accuracy percentage: {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(cm)


# --------------------------------------------------
# 8. SAVE MODEL
# --------------------------------------------------

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel saved at:", MODEL_PATH)


# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "Linear Support Vector Machine",
    "algorithm": "LinearSVC",
    "parameters": {
        "C": 1.0,
        "max_iter": 2000,
        "random_state": 42
    },
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "training_time_seconds": float(training_time),
    "confusion_matrix": cm.tolist(),
    "classification_report": report,
    "training_samples": int(X_train.shape[0]),
    "testing_samples": int(X_test.shape[0]),
    "feature_count": int(X_train.shape[1])
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved at:", METRICS_PATH)

print("\n" + "=" * 60)
print("LINEAR SVM TRAINING COMPLETED!")
print("=" * 60)
