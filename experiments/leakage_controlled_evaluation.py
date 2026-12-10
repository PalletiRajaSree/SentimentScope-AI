
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
CLEAN_DATA_PATH = DATA_DIR / "imdb_cleaned"
VECTORIZER_PATH = ROOT / "models" / "vectorizers" / "tfidf_vectorizer.joblib"
MODEL_DIR = ROOT / "models" / "classifiers"
METRICS_DIR = ROOT / "reports" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("LEAKAGE-CONTROLLED SENTIMENT EVALUATION")
    print("=" * 65)

    # Load the cleaned IMDb dataset
    dataset = load_from_disk(str(CLEAN_DATA_PATH))

    train_data = dataset["train"]
    test_data = dataset["test"]

    # Collect exact cleaned training reviews
    train_texts = set(train_data["clean_text"])

    # Keep only test reviews that do not occur in training
    filtered_texts = []
    filtered_labels = []

    excluded_count = 0

    for review, label in zip(
        test_data["clean_text"],
        test_data["label"]
    ):
        if review in train_texts:
            excluded_count += 1
        else:
            filtered_texts.append(review)
            filtered_labels.append(label)

    print(f"\nOriginal training reviews: {len(train_data)}")
    print(f"Original test reviews:     {len(test_data)}")
    print(f"Overlapping test reviews excluded: {excluded_count}")
    print(f"Remaining test reviews:    {len(filtered_texts)}")

    if not filtered_texts:
        raise ValueError("No test reviews remain after filtering.")

    # Load the previously fitted TF-IDF vectorizer
    vectorizer = joblib.load(VECTORIZER_PATH)

    # Transform filtered test data.
    # IMPORTANT: Do not fit the vectorizer again.
    X_test_filtered = vectorizer.transform(filtered_texts)
    y_test_filtered = np.array(filtered_labels)

    models = {
        "Logistic Regression": MODEL_DIR / "logistic_regression.joblib",
        "Multinomial Naive Bayes": MODEL_DIR / "naive_bayes.joblib",
        "Linear SVM": MODEL_DIR / "linear_svm.joblib",
    }

    results = []
    detailed_results = {}

    for model_name, model_path in models.items():

        print(f"\nEvaluating: {model_name}")

        model = joblib.load(model_path)
        predictions = model.predict(X_test_filtered)

        accuracy = accuracy_score(y_test_filtered, predictions)

        precision = precision_score(
            y_test_filtered,
            predictions,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            y_test_filtered,
            predictions,
            average="macro",
            zero_division=0,
        )

        f1 = f1_score(
            y_test_filtered,
            predictions,
            average="macro",
            zero_division=0,
        )

        cm = confusion_matrix(y_test_filtered, predictions)

        report = classification_report(
            y_test_filtered,
            predictions,
            target_names=["Negative", "Positive"],
            output_dict=True,
            zero_division=0,
        )

        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro F1": f1,
        })

        detailed_results[model_name] = {
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }

        print(f"Accuracy:        {accuracy:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall:    {recall:.4f}")
        print(f"Macro F1:        {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)

    comparison_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("LEAKAGE-CONTROLLED MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison_df.to_string(
            index=False,
            float_format="%.4f"
        )
    )

    # Save the comparison table
    csv_path = METRICS_DIR / "leakage_controlled_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)

    # Save detailed evaluation results and filtering information
    output = {
        "evaluation": "Exact train-test overlap excluded",
        "original_test_size": len(test_data),
        "excluded_test_reviews": excluded_count,
        "remaining_test_size": len(filtered_texts),
        "results": detailed_results,
    }

    json_path = METRICS_DIR / "leakage_controlled_comparison.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nSaved:")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")

    print("\nLeakage-controlled evaluation completed.")


if __name__ == "__main__":
    main()
