
import json
import time
from pathlib import Path

import joblib
import numpy as np

from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "imdb_cleaned"

MODEL_DIR = ROOT / "models" / "final"
VECTORIZER_DIR = ROOT / "models" / "final"

REPORT_DIR = ROOT / "reports" / "final"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD TRAINING DATA
# --------------------------------------------------

def main():

    print("=" * 70)
    print("SENTIMENTSCOPE AI - FINAL MODEL TRAINING")
    print("=" * 70)

    dataset = load_from_disk(str(DATA_PATH))

    train_data = dataset["train"]

    texts = np.array(train_data["clean_text"])
    labels = np.array(train_data["label"])

    print(f"\nTraining reviews: {len(texts)}")

    print("\nClass distribution:")
    print("Negative:", np.sum(labels == 0))
    print("Positive:", np.sum(labels == 1))


    # --------------------------------------------------
    # 3. CREATE COMBINED WORD + CHARACTER VECTORIZER
    # --------------------------------------------------

    print("\nCreating combined TF-IDF vectorizer...")

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
        stop_words=None,
        dtype=np.float32,
    )

    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float32,
    )

    combined_vectorizer = FeatureUnion([
        ("word", word_vectorizer),
        ("char", char_vectorizer),
    ])

    # Fit only on the complete training data.
    start_time = time.time()

    X_train = combined_vectorizer.fit_transform(texts)

    vectorization_time = time.time() - start_time

    print("\nFeature extraction completed.")

    print("Training matrix:", X_train.shape)

    print(
        "Word features:",
        len(combined_vectorizer.transformer_list[0][1].vocabulary_)
    )

    print(
        "Character features:",
        len(combined_vectorizer.transformer_list[1][1].vocabulary_)
    )

    print("Vectorization time:", round(vectorization_time, 2), "seconds")


    # --------------------------------------------------
    # 4. TRAIN FINAL LINEAR SVM
    # --------------------------------------------------

    print("\nTraining final Linear SVM...")

    final_model = LinearSVC(
        C=1.0,
        max_iter=5000,
        random_state=42,
    )

    start_time = time.time()

    final_model.fit(X_train, labels)

    training_time = time.time() - start_time

    print("\nModel training completed.")

    print("Training time:", round(training_time, 2), "seconds")


    # --------------------------------------------------
    # 5. SAVE FINAL MODEL AND VECTORIZER
    # --------------------------------------------------

    model_path = MODEL_DIR / "final_linear_svm.joblib"

    vectorizer_path = (
        VECTORIZER_DIR / "final_combined_tfidf_vectorizer.joblib"
    )

    joblib.dump(final_model, model_path)

    joblib.dump(combined_vectorizer, vectorizer_path)


    # --------------------------------------------------
    # 6. SAVE TRAINING METADATA
    # --------------------------------------------------

    metadata = {
        "model_name": "Combined TF-IDF + Linear SVM",
        "algorithm": "LinearSVC",
        "C": 1.0,
        "max_iter": 5000,
        "training_samples": int(len(texts)),
        "negative_samples": int(np.sum(labels == 0)),
        "positive_samples": int(np.sum(labels == 1)),
        "word_features": int(
            len(combined_vectorizer.transformer_list[0][1].vocabulary_)
        ),
        "character_features": int(
            len(combined_vectorizer.transformer_list[1][1].vocabulary_)
        ),
        "total_features": int(X_train.shape[1]),
        "vectorization_time_seconds": float(vectorization_time),
        "training_time_seconds": float(training_time),
        "random_state": 42,
        "note": (
            "Model fitted on all original training reviews. "
            "Validation metrics from earlier experiments are not "
            "training-set performance metrics."
        ),
    }

    metadata_path = REPORT_DIR / "final_model_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)


    # --------------------------------------------------
    # 7. FINAL STATUS
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL MODEL TRAINING COMPLETED")
    print("=" * 70)

    print("Model:", model_path)
    print("Vectorizer:", vectorizer_path)
    print("Metadata:", metadata_path)

    print("\nNext: evaluate the model on the cleaned official test set.")


if __name__ == "__main__":
    main()
