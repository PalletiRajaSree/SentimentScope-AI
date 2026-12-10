
from pathlib import Path
import json
import time

import joblib
import numpy as np

from scipy.sparse import load_npz
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

FEATURE_DIR = Path("data/processed/imdb_tfidf")
MODEL_DIR = Path("models/classifiers")
REPORT_DIR = Path("reports/metrics")

MODEL_PATH = MODEL_DIR / "naive_bayes.joblib"
METRICS_PATH = REPORT_DIR / "naive_bayes.json"


# --------------------------------------------------
# 2. LOAD FEATURES AND LABELS
# --------------------------------------------------

def train_naive_bayes():

    print("=" * 60)
    print("SENTIMENTSCOPE AI - MULTINOMIAL NAIVE BAYES")
    print("=" * 60)

    required_files = [
        FEATURE_DIR / "X_train.npz",
        FEATURE_DIR / "X_test.npz",
        FEATURE_DIR / "y_train.npy",
        FEATURE_DIR / "y_test.npy"
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    print("\nLoading TF-IDF features...")

    X_train = load_npz(FEATURE_DIR / "X_train.npz")
    X_test = load_npz(FEATURE_DIR / "X_test.npz")

    y_train = np.load(FEATURE_DIR / "y_train.npy")
    y_test = np.load(FEATURE_DIR / "y_test.npy")

    print("Training matrix:", X_train.shape)
    print("Testing matrix:", X_test.shape)


    # --------------------------------------------------
    # 3. INITIALIZE MODEL
    # --------------------------------------------------

    print("\nInitializing Multinomial Naive Bayes...")

    model = MultinomialNB(
        alpha=1.0
    )


    # --------------------------------------------------
    # 4. TRAIN MODEL
    # --------------------------------------------------

    print("\nTraining model...")

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print(
        f"Training completed in {training_time:.2f} seconds"
    )


    # --------------------------------------------------
    # 5. MAKE PREDICTIONS
    # --------------------------------------------------

    print("\nPredicting test data...")

    y_pred = model.predict(X_test)


    # --------------------------------------------------
    # 6. EVALUATE MODEL
    # --------------------------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Accuracy percentage: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(matrix)


    # --------------------------------------------------
    # 7. SAVE MODEL
    # --------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSaving trained model...")

    joblib.dump(
        model,
        MODEL_PATH
    )


    # --------------------------------------------------
    # 8. SAVE METRICS
    # --------------------------------------------------

    metrics = {
        "model": "Multinomial Naive Bayes",
        "accuracy": float(accuracy),
        "training_time_seconds": float(training_time),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "training_samples": int(len(y_train)),
        "testing_samples": int(len(y_test)),
        "feature_count": int(X_train.shape[1]),
        "alpha": 1.0
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )


    # --------------------------------------------------
    # 9. COMPLETION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("NAIVE BAYES TRAINING COMPLETED!")
    print("=" * 60)

    print("Model saved at:", MODEL_PATH)
    print("Metrics saved at:", METRICS_PATH)


if __name__ == "__main__":
    train_naive_bayes()
