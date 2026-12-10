
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from datasets import load_from_disk
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, classification_report


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "imdb_cleaned"

MODEL_PATH = (
    ROOT / "models" / "validation" / "linear_svm_tuned.joblib"
)

VECTORIZER_PATH = (
    ROOT / "models" / "vectorizers"
    / "tfidf_validation_vectorizer.joblib"
)

REPORT_DIR = ROOT / "reports" / "analysis"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("SENTIMENTSCOPE AI - LINEAR SVM ERROR ANALYSIS")
    print("=" * 65)

    # -------------------------------------------------
    # 1. Load dataset
    # -------------------------------------------------

    dataset = load_from_disk(str(DATA_PATH))
    train_data = dataset["train"]

    texts = np.array(train_data["clean_text"])
    labels = np.array(train_data["label"])

    # -------------------------------------------------
    # 2. Recreate the exact validation split
    # -------------------------------------------------

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    train_indices, val_indices = next(
        splitter.split(texts, labels, groups=texts)
    )

    X_val_text = texts[val_indices]
    y_val = labels[val_indices]

    # -------------------------------------------------
    # 3. Load vectorizer and model
    # -------------------------------------------------

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)

    X_val = vectorizer.transform(X_val_text)

    print(f"\nValidation reviews: {len(X_val_text)}")

    # -------------------------------------------------
    # 4. Generate predictions
    # -------------------------------------------------

    predictions = model.predict(X_val)

    # Absolute distance from decision boundary.
    # Larger values indicate stronger decision scores.
    decision_scores = model.decision_function(X_val)

    confidence = np.abs(decision_scores)

    cm = confusion_matrix(y_val, predictions)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            target_names=["Negative", "Positive"],
            zero_division=0,
        )
    )

    # -------------------------------------------------
    # 5. Identify error categories
    # -------------------------------------------------

    false_positive_indices = np.where(
        (y_val == 0) & (predictions == 1)
    )[0]

    false_negative_indices = np.where(
        (y_val == 1) & (predictions == 0)
    )[0]

    correct_indices = np.where(
        y_val == predictions
    )[0]

    print("\nError Summary:")
    print(f"False Positives: {len(false_positive_indices)}")
    print(f"False Negatives: {len(false_negative_indices)}")
    print(f"Correct Predictions: {len(correct_indices)}")

    # -------------------------------------------------
    # 6. Create detailed error records
    # -------------------------------------------------

    records = []

    for index in range(len(X_val_text)):

        actual = int(y_val[index])
        predicted = int(predictions[index])

        if actual == predicted:
            error_type = "Correct"
        elif actual == 0 and predicted == 1:
            error_type = "False Positive"
        else:
            error_type = "False Negative"

        records.append({
            "review": X_val_text[index],
            "actual_sentiment": (
                "Positive" if actual == 1 else "Negative"
            ),
            "predicted_sentiment": (
                "Positive" if predicted == 1 else "Negative"
            ),
            "error_type": error_type,
            "decision_score": float(decision_scores[index]),
            "confidence": float(confidence[index]),
        })

    results_df = pd.DataFrame(records)

    # -------------------------------------------------
    # 7. Save all incorrect predictions
    # -------------------------------------------------

    errors_df = results_df[
        results_df["error_type"] != "Correct"
    ].copy()

    errors_path = REPORT_DIR / "svm_misclassified_reviews.csv"

    errors_df.to_csv(errors_path, index=False)

    # -------------------------------------------------
    # 8. Find high-confidence incorrect predictions
    # -------------------------------------------------

    high_confidence_errors = errors_df.sort_values(
        by="confidence",
        ascending=False,
    ).head(20)

    high_confidence_path = (
        REPORT_DIR / "svm_high_confidence_errors.csv"
    )

    high_confidence_errors.to_csv(
        high_confidence_path,
        index=False,
    )

    # -------------------------------------------------
    # 9. Save error statistics
    # -------------------------------------------------

    summary = {
        "validation_samples": int(len(y_val)),
        "correct_predictions": int(len(correct_indices)),
        "false_positives": int(len(false_positive_indices)),
        "false_negatives": int(len(false_negative_indices)),
        "total_errors": int(len(errors_df)),
        "high_confidence_errors_saved": int(
            len(high_confidence_errors)
        ),
    }

    summary_path = REPORT_DIR / "svm_error_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nSaved files:")
    print(f"All errors: {errors_path}")
    print(f"High-confidence errors: {high_confidence_path}")
    print(f"Summary: {summary_path}")

    print("\nError analysis completed.")


if __name__ == "__main__":
    main()
