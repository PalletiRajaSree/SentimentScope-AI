
import pytest

from src.predictor import predict_sentiment


def test_positive_review():
    result = predict_sentiment(
        "This movie was absolutely wonderful. I loved every moment!"
    )

    assert result["sentiment"] == "Positive"
    assert result["label"] == 1
    assert result["decision_score"] > 0


def test_negative_review():
    result = predict_sentiment(
        "This movie was terrible. The acting was boring and the story was disappointing."
    )

    assert result["sentiment"] == "Negative"
    assert result["label"] == 0
    assert result["decision_score"] < 0


def test_html_review():
    result = predict_sentiment(
        "<p>This movie was amazing!</p>"
    )

    assert result["sentiment"] == "Positive"


def test_empty_review():
    with pytest.raises(ValueError):
        predict_sentiment("")


def test_whitespace_review():
    with pytest.raises(ValueError):
        predict_sentiment("     ")


def test_non_string_review():
    with pytest.raises(TypeError):
        predict_sentiment(123)


def test_html_without_readable_text():
    with pytest.raises(ValueError):
        predict_sentiment("<p></p>")
