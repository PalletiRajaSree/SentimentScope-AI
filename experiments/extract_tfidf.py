
from pathlib import Path

import joblib
import numpy as np
from datasets import load_from_disk
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATASET_PATH = Path("data/processed/imdb_cleaned")

FEATURE_DIR = Path("data/processed/imdb_tfidf")

VECTORIZER_DIR = Path("models/vectorizers")

MAX_FEATURES = 50_000


# --------------------------------------------------
# 2. LOAD PROCESSED DATASET
# --------------------------------------------------

def extract_tfidf():

    print("=" * 60)
    print("SENTIMENTSCOPE AI - TF-IDF FEATURE EXTRACTION")
    print("=" * 60)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATASET_PATH}"
        )

    print("\nLoading processed IMDb dataset...")

    dataset = load_from_disk(str(DATASET_PATH))

    train_texts = dataset["train"]["clean_text"]
    test_texts = dataset["test"]["clean_text"]

    y_train = np.asarray(dataset["train"]["label"])
    y_test = np.asarray(dataset["test"]["label"])

    print("Training reviews:", len(train_texts))
    print("Testing reviews:", len(test_texts))


    # --------------------------------------------------
    # 3. INITIALIZE TF-IDF VECTORIZER
    # --------------------------------------------------

    print("\nInitializing TF-IDF vectorizer...")

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
        stop_words=None,
        dtype=np.float32
    )


    # --------------------------------------------------
    # 4. FIT ON TRAINING DATA
    # --------------------------------------------------

    print("\nFitting vectorizer on training data...")

    X_train = vectorizer.fit_transform(train_texts)


    # --------------------------------------------------
    # 5. TRANSFORM TEST DATA
    # --------------------------------------------------

    print("\nTransforming testing data...")

    X_test = vectorizer.transform(test_texts)


    # --------------------------------------------------
    # 6. DISPLAY FEATURE INFORMATION
    # --------------------------------------------------

    print("\nFEATURE EXTRACTION RESULTS")
    print("-" * 60)

    print("Training feature matrix:", X_train.shape)
    print("Testing feature matrix:", X_test.shape)

    print("Vocabulary size:", len(vectorizer.vocabulary_))

    print("Training non-zero values:", X_train.nnz)
    print("Testing non-zero values:", X_test.nnz)

    print(
        "Training matrix density:",
        f"{(X_train.nnz / (X_train.shape[0] * X_train.shape[1])) * 100:.4f}%"
    )

    print("Training matrix format:", X_train.getformat())


    # --------------------------------------------------
    # 7. SAVE FEATURES AND LABELS
    # --------------------------------------------------

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    VECTORIZER_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSaving feature matrices...")

    save_npz(
        FEATURE_DIR / "X_train.npz",
        X_train
    )

    save_npz(
        FEATURE_DIR / "X_test.npz",
        X_test
    )

    np.save(
        FEATURE_DIR / "y_train.npy",
        y_train
    )

    np.save(
        FEATURE_DIR / "y_test.npy",
        y_test
    )

    joblib.dump(
        vectorizer,
        VECTORIZER_DIR / "tfidf_vectorizer.joblib"
    )


    # --------------------------------------------------
    # 8. COMPLETION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("TF-IDF FEATURE EXTRACTION COMPLETED!")
    print("=" * 60)

    print("\nFeature files saved at:", FEATURE_DIR)
    print("Vectorizer saved at:", VECTORIZER_DIR)


if __name__ == "__main__":
    extract_tfidf()
