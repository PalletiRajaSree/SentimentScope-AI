
from pathlib import Path

import joblib
import numpy as np

from src.text_cleaning import clean_text


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT / "models" / "final" / "final_linear_svm.joblib"
)

VECTORIZER_PATH = (
    PROJECT_ROOT
    / "models"
    / "final"
    / "final_combined_tfidf_vectorizer.joblib"
)


# --------------------------------------------------
# LOAD TRAINED ARTIFACTS
# --------------------------------------------------

def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Vectorizer not found: {VECTORIZER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


MODEL, VECTORIZER = load_artifacts()


# --------------------------------------------------
# PREPARE REVIEW
# --------------------------------------------------

def prepare_review(review: str):

    if not isinstance(review, str):
        raise TypeError("Review must be a string.")

    if not review.strip():
        raise ValueError("Review cannot be empty.")

    cleaned_review = clean_text(review)

    if not cleaned_review:
        raise ValueError(
            "Review contains no readable text after cleaning."
        )

    features = VECTORIZER.transform([cleaned_review])

    return cleaned_review, features


# --------------------------------------------------
# EXTRACT FEATURE CONTRIBUTIONS
# --------------------------------------------------

def get_feature_explanations(features, top_n=5):
    """
    Extract the strongest positive and negative
    feature contributions from the Linear SVM.
    """

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    feature_names = VECTORIZER.get_feature_names_out()

    # Linear SVM coefficients
    coefficients = MODEL.coef_[0]

    # Only features present in this review
    feature_indices = features.indices
    feature_values = features.data

    # Contribution = TF-IDF value * SVM coefficient
    contributions = (
        feature_values * coefficients[feature_indices]
    )

    positive_positions = np.where(contributions > 0)[0]
    negative_positions = np.where(contributions < 0)[0]

    # Strongest positive contributions
    positive_positions = positive_positions[
        np.argsort(contributions[positive_positions])[::-1]
    ][:top_n]

    # Strongest negative contributions
    negative_positions = negative_positions[
        np.argsort(contributions[negative_positions])
    ][:top_n]

    positive_features = [
        {
            "feature": str(feature_names[feature_indices[i]]),
            "contribution": float(contributions[i])
        }
        for i in positive_positions
    ]

    negative_features = [
        {
            "feature": str(feature_names[feature_indices[i]]),
            "contribution": float(contributions[i])
        }
        for i in negative_positions
    ]

    return {
        "positive_evidence": positive_features,
        "negative_evidence": negative_features
    }


# --------------------------------------------------
# SENTIMENT PREDICTION
# --------------------------------------------------

def predict_sentiment(review: str) -> dict:

    cleaned_review, features = prepare_review(review)

    prediction = MODEL.predict(features)[0]

    decision_score = float(
        MODEL.decision_function(features)[0]
    )

    sentiment = (
        "Positive" if prediction == 1 else "Negative"
    )

    explanations = get_feature_explanations(features)

    return {
        "sentiment": sentiment,
        "label": int(prediction),
        "decision_score": decision_score,
        "cleaned_review": cleaned_review,
        "positive_evidence": explanations["positive_evidence"],
        "negative_evidence": explanations["negative_evidence"]
    }
