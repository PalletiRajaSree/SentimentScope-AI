
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from datasets import load_from_disk
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "imdb_cleaned"

MODEL_DIR = ROOT / "models" / "validation"
VECTORIZER_DIR = ROOT / "models" / "vectorizers"

METRICS_DIR = ROOT / "reports" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
VECTORIZER_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("SENTIMENTSCOPE AI - VALIDATION MODEL COMPARISON")
    print("=" * 65)

    # -------------------------------------------------
    # 1. Load the original training data
    # -------------------------------------------------

    dataset = load_from_disk(str(DATA_PATH))
    train_data = dataset["train"]

    texts = np.array(train_data["clean_text"])
    labels = np.array(train_data["label"])

    print(f"\nTotal training reviews: {len(texts)}")

    # -------------------------------------------------
    # 2. Create a stratified, group-aware 80/20 split
    # -------------------------------------------------

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    train_indices, val_indices = next(
        splitter.split(texts, labels, groups=texts)
    )

    X_train_text = texts[train_indices]
    X_val_text = texts[val_indices]

    y_train = labels[train_indices]
    y_val = labels[val_indices]

    print(f"Training subset:   {len(X_train_text)}")
    print(f"Validation subset: {len(X_val_text)}")

    print("\nTraining class distribution:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nValidation class distribution:")
    print(pd.Series(y_val).value_counts().sort_index())

    # -------------------------------------------------
    # 3. Extract TF-IDF features
    # -------------------------------------------------

    print("\nExtracting TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
        stop_words=None,
        dtype=np.float32,
    )

    # Fit only on the training subset
    X_train = vectorizer.fit_transform(X_train_text)

    # Transform validation data without fitting
    X_val = vectorizer.transform(X_val_text)

    print(f"Training matrix:   {X_train.shape}")
    print(f"Validation matrix: {X_val.shape}")

    vectorizer_path = (
        VECTORIZER_DIR / "tfidf_validation_vectorizer.joblib"
    )

    joblib.dump(vectorizer, vectorizer_path)

    # -------------------------------------------------
    # 4. Define the three baseline algorithms
    # -------------------------------------------------

    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            solver="liblinear",
            max_iter=1000,
            random_state=42,
        ),

        "Multinomial Naive Bayes": MultinomialNB(
            alpha=1.0
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            max_iter=2000,
            random_state=42,
        ),
    }

    results = []
    detailed_results = {}

    # -------------------------------------------------
    # 5. Train and evaluate each model
    # -------------------------------------------------

    for model_name, model in models.items():

        print("\n" + "-" * 60)
        print(f"Training: {model_name}")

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

        cm = confusion_matrix(y_val, predictions)

        report = classification_report(
            y_val,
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
            "Training Time (seconds)": training_time,
        })

        detailed_results[model_name] = {
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
            "training_time_seconds": float(training_time),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }

        # Save separately from original baseline models
        model_filename = (
            model_name.lower().replace(" ", "_") + ".joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / model_filename,
        )

        print(f"Training time: {training_time:.4f} seconds")
        print(f"Accuracy:      {accuracy:.4f}")
        print(f"Macro F1:      {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)

    # -------------------------------------------------
    # 6. Generate comparison table
    # -------------------------------------------------

    comparison_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison_df.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    # -------------------------------------------------
    # 7. Save results
    # -------------------------------------------------

    csv_path = METRICS_DIR / "validation_model_comparison.csv"

    comparison_df.to_csv(csv_path, index=False)

    output = {
        "split_method": "StratifiedGroupKFold",
        "training_subset_size": len(X_train_text),
        "validation_subset_size": len(X_val_text),
        "random_state": 42,
        "results": detailed_results,
    }

    json_path = METRICS_DIR / "validation_model_comparison.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nSaved comparison files:")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Vectorizer: {vectorizer_path}")
    print(f"Validation models: {MODEL_DIR}")

    print("\nValidation experiment completed.")


if __name__ == "__main__":
    main()
