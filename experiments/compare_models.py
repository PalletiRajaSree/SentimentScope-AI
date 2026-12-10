
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# Project directories
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "imdb_tfidf"
MODEL_DIR = ROOT / "models" / "classifiers"
METRICS_DIR = ROOT / "reports" / "metrics"
FIGURE_DIR = ROOT / "reports" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("SENTIMENTSCOPE AI - BASELINE MODEL COMPARISON")
    print("=" * 65)

    # Load the same test data for every model
    X_test = load_npz(DATA_DIR / "X_test.npz")
    y_test = np.load(DATA_DIR / "y_test.npy")

    models = {
        "Logistic Regression": MODEL_DIR / "logistic_regression.joblib",
        "Multinomial Naive Bayes": MODEL_DIR / "naive_bayes.joblib",
        "Linear SVM": MODEL_DIR / "linear_svm.joblib",
    }

    results = []

    detailed_results = {}

    for model_name, model_path in models.items():

        print(f"\nEvaluating: {model_name}")

        # Load the already trained model
        model = joblib.load(model_path)

        # Generate predictions
        y_pred = model.predict(X_test)

        # Calculate consistent evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        cm = confusion_matrix(y_test, y_pred)

        report = classification_report(
            y_test,
            y_pred,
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

    # Create comparison table
    comparison_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(comparison_df.to_string(index=False, float_format="%.4f"))

    # Save comparison as CSV
    csv_path = METRICS_DIR / "model_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)

    # Save detailed metrics as JSON
    json_path = METRICS_DIR / "model_comparison.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(detailed_results, file, indent=4)

    # Visualize Accuracy and Macro F1
    ax = comparison_df.set_index("Model")[
        ["Accuracy", "Macro F1"]
    ].plot(
        kind="bar",
        figsize=(10, 6),
        ylim=(0, 1),
        rot=15,
    )

    ax.set_title("Baseline Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    figure_path = FIGURE_DIR / "model_comparison.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()

    print("\nComparison files saved successfully:")
    print(f"CSV:    {csv_path}")
    print(f"JSON:   {json_path}")
    print(f"Figure: {figure_path}")

    print("\nBaseline comparison completed.")


if __name__ == "__main__":
    main()
