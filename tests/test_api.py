
from fastapi.testclient import TestClient
from backend import main


client = TestClient(main.app)


# --------------------------------------------------
# ROOT ENDPOINT TEST
# --------------------------------------------------

def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "SentimentScope AI"
    assert data["status"] == "running"


# --------------------------------------------------
# HEALTH CHECK TEST
# --------------------------------------------------

def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


# --------------------------------------------------
# PREDICTION ENDPOINT TEST
# --------------------------------------------------

def test_predict_positive_review(monkeypatch):

    def mock_predict(review):

        return {
            "sentiment": "Positive",
            "label": 1,
            "decision_score": 1.25,
            "cleaned_review": review,
            "positive_evidence": [],
            "negative_evidence": []
        }

    def mock_save(**kwargs):
        return 101

    monkeypatch.setattr(
        main,
        "predict_sentiment",
        mock_predict
    )

    monkeypatch.setattr(
        main,
        "save_analysis",
        mock_save
    )

    response = client.post(
        "/predict",
        json={"review": "This movie was amazing!"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Positive"
    assert data["label"] == 1
    assert data["record_id"] == 101
    assert data["database_status"] == "saved"


# --------------------------------------------------
# EMPTY REVIEW VALIDATION TEST
# --------------------------------------------------

def test_predict_empty_review():

    response = client.post(
        "/predict",
        json={"review": ""}
    )

    assert response.status_code == 422


# --------------------------------------------------
# WHITESPACE REVIEW VALIDATION TEST
# --------------------------------------------------

def test_predict_whitespace_review(monkeypatch):

    def mock_predict(review):
        raise ValueError("Review cannot be empty.")

    monkeypatch.setattr(
        main,
        "predict_sentiment",
        mock_predict
    )

    response = client.post(
        "/predict",
        json={"review": "   "}
    )

    assert response.status_code == 400


# --------------------------------------------------
# HISTORY ENDPOINT TEST
# --------------------------------------------------

def test_history_endpoint(monkeypatch):

    mock_history = [
        {
            "id": 1,
            "review": "Amazing movie!",
            "sentiment": "Positive",
            "label": 1,
            "decision_score": 1.5,
            "created_at": "2026-12-10T10:00:00+00:00"
        }
    ]

    def mock_get_history(limit):
        return mock_history[:limit]

    monkeypatch.setattr(
        main,
        "get_analysis_history",
        mock_get_history
    )

    response = client.get("/history?limit=10")

    assert response.status_code == 200

    data = response.json()

    assert data["total_records_returned"] == 1
    assert data["history"][0]["sentiment"] == "Positive"


# --------------------------------------------------
# INVALID HISTORY LIMIT TEST
# --------------------------------------------------

def test_invalid_history_limit():

    response = client.get("/history?limit=150")

    assert response.status_code == 400
