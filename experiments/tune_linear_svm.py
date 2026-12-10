
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "imdb_tfidf"
MODEL_DIR = ROOT / "models" / "validation"
METRICS_DIR = ROOT / "reports" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("SENTIMENTSCOPE AI - LINEAR SVM HYPERPARAMETER TUNING")
    print("=" * 65)

    # Load the validation TF-IDF matrices created earlier
    vectorizer = joblib.load(
        ROOT / "models" / "vectorizers"
        / "tfidf_validation_vectorizer.joblib"
    )

    dataset = __import__("datasets").load_from_disk(
        str(ROOT / "data" / "processed" / "imdb_cleaned")
    )

    from sklearn.model_selection import StratifiedGroupKFold

    texts = np.array(dataset["train"]["clean_text"])
    labels = np.array(dataset["train"]["label"])

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    train_indices, val_indices = next(
        splitter.split(texts, labels, groups=texts)
    )

    X_train = vectorizer.transform(texts[train_indices])
    X_val = vectorizer.transform(texts[val_indices])

    y_train = labels[train_indices]
    y_val = labels[val_indices]

    print(f"\nTraining matrix:   {X_train.shape}")
    print(f"Validation matrix: {X_val.shape}")

    # Hyperparameter combinations
    c_values = [0.01, 0.1, 1, 10]

    results = []
    trained_models = {}

    for c_value in c_values:

        print("\n" + "-" * 55)
        print(f"Training Linear SVM with C = {c_value}")

        model = LinearSVC(
            C=c_value,
            max_iter=5000,
            random_state=42,
        )

        start_time = time.time()

        model.fit(X_train, y_train)

        training_time = time.time() - start_time

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        precision = precision_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0,
        )

        f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0,
        )

        results.append({
            "C": c_value,
            "Accuracy": accuracy,
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro F1": f1,
            "Training Time (seconds)": training_time,
        })

        trained_models[c_value] = model

        print(f"Training time: {training_time:.4f} seconds")
        print(f"Accuracy:      {accuracy:.4f}")
        print(f"Macro F1:      {f1:.4f}")

    # Create results table
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("LINEAR SVM HYPERPARAMETER COMPARISON")
    print("=" * 65)

    print(
        results_df.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    # Select best model using validation Macro F1
    best_index = results_df["Macro F1"].idxmax()
    best_c = float(results_df.loc[best_index, "C"])

    best_model = trained_models[best_c]

    print("\nBest C value:", best_c)
    print(
        "Best validation Macro F1:",
        f"{results_df.loc[best_index, 'Macro F1']:.4f}"
    )

    # Save best tuned model separately
    model_path = MODEL_DIR / "linear_svm_tuned.joblib"
    joblib.dump(best_model, model_path)

    # Save comparison CSV
    csv_path = METRICS_DIR / "linear_svm_tuning.csv"
    results_df.to_csv(csv_path, index=False)

    # Save detailed tuning results
    output = {
        "selected_parameter": "C",
        "tested_values": c_values,
        "best_C": best_c,
        "selection_metric": "macro_f1",
        "best_validation_macro_f1": float(
            results_df.loc[best_index, "Macro F1"]
        ),
        "results": results_df.to_dict(orient="records"),
    }

    json_path = METRICS_DIR / "linear_svm_tuning.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nSaved:")
    print(f"Model: {model_path}")
    print(f"CSV:   {csv_path}")
    print(f"JSON:  {json_path}")

    print("\nLinear SVM tuning completed.")


if __name__ == "__main__":
    main()
