
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from datasets import load_from_disk
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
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
    print("SENTIMENTSCOPE AI - CHARACTER TF-IDF EXPERIMENT")
    print("=" * 65)

    # 1. Load dataset
    dataset = load_from_disk(str(DATA_PATH))
    train_data = dataset["train"]

    texts = np.array(train_data["clean_text"])
    labels = np.array(train_data["label"])

    print(f"\nTotal training reviews: {len(texts)}")

    # 2. Re-create the same group-aware validation split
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

    print(f"Training reviews:   {len(X_train_text)}")
    print(f"Validation reviews: {len(X_val_text)}")

    # 3. Extract character-level TF-IDF features
    print("\nExtracting character-level TF-IDF features...")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float32,
    )

    start_time = time.time()

    # Fit only on training data
    X_train = vectorizer.fit_transform(X_train_text)

    # Transform validation data
    X_val = vectorizer.transform(X_val_text)

    vectorization_time = time.time() - start_time

    print(f"Training matrix:   {X_train.shape}")
    print(f"Validation matrix: {X_val.shape}")
    print(f"Vocabulary size:   {len(vectorizer.vocabulary_)}")
    print(f"Vectorization time: {vectorization_time:.2f} seconds")

    # 4. Train Linear SVM
    print("\nTraining Linear SVM with C = 1.0...")

    model = LinearSVC(
        C=1.0,
        max_iter=5000,
        random_state=42,
    )

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    # 5. Evaluate model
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

    # 6. Display results
    print("\n" + "=" * 65)
    print("CHARACTER TF-IDF EXPERIMENT RESULTS")
    print("=" * 65)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1:          {f1:.4f}")
    print(f"Training time:     {training_time:.4f} seconds")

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

    # 7. Save model and vectorizer separately
    model_path = (
        MODEL_DIR / "linear_svm_char_ngrams.joblib"
    )

    vectorizer_path = (
        VECTORIZER_DIR / "tfidf_char_ngrams_vectorizer.joblib"
    )

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    # 8. Save metrics
    result = {
        "experiment": "character_tfidf_ngrams_3_to_5",
        "split_method": "StratifiedGroupKFold",
        "n_splits": 5,
        "random_state": 42,
        "training_size": len(X_train_text),
        "validation_size": len(X_val_text),
        "vectorizer_parameters": {
            "analyzer": "char",
            "ngram_range": [3, 5],
            "max_features": 50000,
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True,
            "lowercase": True,
        },
        "model": "LinearSVC",
        "C": 1.0,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "vectorization_time_seconds": vectorization_time,
        "training_time_seconds": training_time,
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    json_path = METRICS_DIR / "tfidf_char_ngrams.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    csv_path = METRICS_DIR / "tfidf_char_ngrams.csv"

    pd.DataFrame([{
        "Experiment": "Character TF-IDF (3-5)",
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Training Time (seconds)": training_time,
        "Vocabulary Size": len(vectorizer.vocabulary_),
    }]).to_csv(csv_path, index=False)

    print("\nSaved experiment artifacts:")
    print(f"Model:      {model_path}")
    print(f"Vectorizer: {vectorizer_path}")
    print(f"JSON:       {json_path}")
    print(f"CSV:        {csv_path}")

    print("\nExperiment 7.2 completed.")


if __name__ == "__main__":
    main()
