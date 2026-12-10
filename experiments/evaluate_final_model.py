
import json
import time
from pathlib import Path

import joblib
import numpy as np

from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "imdb_cleaned"

MODEL_PATH = ROOT / "models" / "final" / "final_linear_svm.joblib"

VECTORIZER_PATH = (
    ROOT / "models" / "final" /
    "final_combined_tfidf_vectorizer.joblib"
)

REPORT_DIR = ROOT / "reports" / "final"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. MAIN
# --------------------------------------------------

def main():

    print("=" * 70)
    print("SENTIMENTSCOPE AI - FINAL MODEL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------
    # 3. LOAD DATA
    # --------------------------------------------------

    dataset = load_from_disk(str(DATA_PATH))

    train_data = dataset["train"]
    test_data = dataset["test"]

    train_texts = np.array(train_data["clean_text"])
    test_texts = np.array(test_data["clean_text"])

    y_test = np.array(test_data["label"])

    print("\nOriginal training reviews:", len(train_texts))
    print("Original test reviews:", len(test_texts))

    # --------------------------------------------------
    # 4. IDENTIFY EXACT TEXT OVERLAPS
    # --------------------------------------------------

    print("\nChecking train-test exact duplicates...")

    train_text_set = set(train_texts.tolist())

    overlap_mask = np.array([
        text in train_text_set
        for text in test_texts
    ])

    overlap_count = int(np.sum(overlap_mask))

    # Exclude exact train-test overlapping reviews.
    clean_test_texts = test_texts[~overlap_mask]
    clean_y_test = y_test[~overlap_mask]

    print("Exact overlapping reviews:", overlap_count)
    print("Excluded reviews:", overlap_count)
    print("Remaining evaluation reviews:", len(clean_test_texts))

    # --------------------------------------------------
    # 5. LOAD FINAL MODEL
    # --------------------------------------------------

    print("\nLoading final model and vectorizer...")

    model = joblib.load(MODEL_PATH)

    vectorizer = joblib.load(VECTORIZER_PATH)

    print("Model loaded successfully.")
    print("Vectorizer loaded successfully.")

    # --------------------------------------------------
    # 6. TRANSFORM TEST REVIEWS
    # --------------------------------------------------

    print("\nExtracting test TF-IDF features...")

    start_time = time.time()

    X_test = vectorizer.transform(clean_test_texts)

    transformation_time = time.time() - start_time

    print("Test feature matrix:", X_test.shape)

    print(
        "Transformation time:",
        round(transformation_time, 2),
        "seconds"
    )

    # --------------------------------------------------
    # 7. PREDICTIONS
    # --------------------------------------------------

    print("\nGenerating predictions...")

    start_time = time.time()

    predictions = model.predict(X_test)

    prediction_time = time.time() - start_time

    # --------------------------------------------------
    # 8. EVALUATION METRICS
    # --------------------------------------------------

    accuracy = accuracy_score(clean_y_test, predictions)

    precision = precision_score(
        clean_y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        clean_y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    f1 = f1_score(
        clean_y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        clean_y_test,
        predictions,
        labels=[0, 1],
    )

    class_report = classification_report(
        clean_y_test,
        predictions,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        output_dict=True,
        zero_division=0,
    )

    # --------------------------------------------------
    # 9. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL MODEL EVALUATION RESULTS")
    print("=" * 70)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:  {precision:.4f}")
    print(f"Macro Recall:     {recall:.4f}")
    print(f"Macro F1:         {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            clean_y_test,
            predictions,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            zero_division=0,
        )
    )

    print("\nPrediction time:", round(prediction_time, 2), "seconds")

    # --------------------------------------------------
    # 10. SAVE EVALUATION RESULTS
    # --------------------------------------------------

    results = {
        "model": "Combined TF-IDF + Linear SVM",
        "evaluation_dataset": "IMDb official test split",
        "evaluation_note": (
            "Previously accessed benchmark. Exact cleaned-text "
            "overlaps with training data were excluded. This is not "
            "a pristine independent test because the official test "
            "set was inspected during earlier development."
        ),
        "original_training_size": int(len(train_texts)),
        "original_test_size": int(len(test_texts)),
        "excluded_exact_overlaps": overlap_count,
        "evaluation_size": int(len(clean_test_texts)),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": class_report,
        "transformation_time_seconds": float(transformation_time),
        "prediction_time_seconds": float(prediction_time),
    }

    output_path = REPORT_DIR / "final_model_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation report saved:")
    print(output_path)

    print("\nStage 8.2 completed.")


if __name__ == "__main__":
    main()
