from database.db_manager import save_analysis, get_analysis_history
from database.db_manager import save_analysis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predictor import predict_sentiment

# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="SentimentScope AI API",
    description=(
        "REST API for AI-powered sentiment analysis "
        "using TF-IDF and Linear Support Vector Machine."
    ),
    version="1.0.0"
)

# --------------------------------------------------
# REQUEST SCHEMA
# --------------------------------------------------

class ReviewRequest(BaseModel):

    review: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Movie review text to analyze"
    )


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "project": "SentimentScope AI",
        "message": "Welcome to SentimentScope AI REST API",
        "version": "1.0.0",
        "status": "running"
    }


# --------------------------------------------------
# HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "SentimentScope AI",
        "message": "API is running successfully"
    }


# --------------------------------------------------
# SENTIMENT PREDICTION ENDPOINT
# --------------------------------------------------


# --------------------------------------------------
# SENTIMENT PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict(request: ReviewRequest):

    try:

        # Generate sentiment prediction
        result = predict_sentiment(request.review)

        # Extract prediction details
        sentiment = result["sentiment"]
        label = result["label"]
        decision_score = result["decision_score"]

        # Save prediction to SQLite
        record_id = save_analysis(
            review=request.review,
            sentiment=sentiment,
            label=label,
            decision_score=decision_score
        )

        # Return prediction and database information
        return {
            "record_id": record_id,
            "review": request.review,
            "sentiment": sentiment,
            "label": label,
            "decision_score": decision_score,
            "cleaned_review": result["cleaned_review"],
            "positive_evidence": result["positive_evidence"],
            "negative_evidence": result["negative_evidence"],
            "database_status": "saved"
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

# --------------------------------------------------
# ANALYSIS HISTORY ENDPOINT
# --------------------------------------------------

@app.get("/history")
def get_history(limit: int = 10):

    try:

        if limit < 1 or limit > 100:
            raise HTTPException(
                status_code=400,
                detail="Limit must be between 1 and 100."
            )

        history = get_analysis_history(limit=limit)

        return {
            "total_records_returned": len(history),
            "history": history
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve history: {str(error)}"
        )
