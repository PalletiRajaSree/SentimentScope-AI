\# SentimentScope AI – API Documentation



\## 1. Project Overview



SentimentScope AI is a machine-learning-based sentiment analysis system that classifies movie reviews as Positive or Negative.



The backend uses:

\- TF-IDF for text feature extraction.

\- Word and character-level features.

\- Linear Support Vector Classifier (LinearSVC) for sentiment classification.

\- FastAPI for REST API development.

\- SQLite for storing prediction history.



\*\*Current dataset:\*\* IMDb movie reviews.



\*\*Model:\*\* Final combined Word + Character TF-IDF with LinearSVC.



\## 2. Technologies Used



| Technology | Purpose |

|---|---|

| Python | Backend programming |

| FastAPI | REST API |

| Scikit-learn | Machine learning |

| TF-IDF | Text vectorization |

| LinearSVC | Sentiment classification |

| SQLite | Prediction history |

| Pydantic | Request validation |

| Uvicorn | API server |



\## 3. Installation and Execution



\### Activate virtual environment



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### Start the API server



From the project root:



```powershell

python -m uvicorn backend.main:app --reload

```



The API will be available at:



`http://127.0.0.1:8000`



\### Interactive API documentation



Open:



`http://127.0.0.1:8000/docs`



\## 4. API Endpoints



\### 4.1 Root Endpoint



\*\*Method:\*\* GET



\*\*URL:\*\* `/`



Purpose: Returns basic application information.



Example response:



```json

{

&#x20; "project": "SentimentScope AI",

&#x20; "message": "Welcome to SentimentScope AI REST API",

&#x20; "version": "1.0.0",

&#x20; "status": "running"

}

```



\### 4.2 Health Check



\*\*Method:\*\* GET



\*\*URL:\*\* `/health`



Purpose: Checks whether the API is running.



Example response:



```json

{

&#x20; "status": "healthy",

&#x20; "application": "SentimentScope AI",

&#x20; "message": "API is running successfully"

}

```



\### 4.3 Sentiment Prediction



\*\*Method:\*\* POST



\*\*URL:\*\* `/predict`



Purpose:

\- Accepts a movie review.

\- Cleans and preprocesses the text.

\- Extracts TF-IDF features.

\- Predicts sentiment using LinearSVC.

\- Generates positive and negative feature evidence.

\- Stores the prediction in SQLite.



Request body:



```json

{

&#x20; "review": "This movie was amazing. The acting and story were excellent."

}

```



Example response structure:



```json

{

&#x20; "record\_id": 101,

&#x20; "review": "This movie was amazing. The acting and story were excellent.",

&#x20; "sentiment": "Positive",

&#x20; "label": 1,

&#x20; "decision\_score": 1.25,

&#x20; "cleaned\_review": "This movie was amazing. The acting and story were excellent.",

&#x20; "positive\_evidence": \[],

&#x20; "negative\_evidence": \[],

&#x20; "database\_status": "saved"

}

```



Note: The record ID, decision score, and evidence values are illustrative. Actual values depend on the input review and database state.



\*\*Sentiment labels:\*\*



| Label | Sentiment |

|---|---|

| 0 | Negative |

| 1 | Positive |



\*\*Decision score interpretation:\*\*



\- Positive score: Positive side of the SVM decision boundary.

\- Negative score: Negative side of the SVM decision boundary.

\- The decision score is not a probability or calibrated confidence percentage.



\### 4.4 Prediction History



\*\*Method:\*\* GET



\*\*URL:\*\* `/history`



Optional query parameter:



`limit` — number of records to retrieve. Default: 10. Allowed range: 1–100.



Example:



`http://127.0.0.1:8000/history?limit=5`



Purpose: Retrieves the most recent saved sentiment predictions.



Example response structure:



```json

{

&#x20; "total\_records\_returned": 1,

&#x20; "history": \[

&#x20;   {

&#x20;     "id": 101,

&#x20;     "review": "This movie was amazing.",

&#x20;     "sentiment": "Positive",

&#x20;     "label": 1,

&#x20;     "decision\_score": 1.25,

&#x20;     "created\_at": "2026-12-10T12:00:00+00:00"

&#x20;   }

&#x20; ]

}

```



The example record is illustrative. Timestamps are stored in UTC.



\## 5. HTTP Status Codes



| Status Code | Meaning |

|---|---|

| 200 | Request successful |

| 400 | Invalid review or query parameter |

| 422 | Request validation failed |

| 500 | Internal prediction or server error |



Examples of validation failures:

\- Missing review field.

\- Empty review.

\- Review longer than 10,000 characters.



A whitespace-only review is rejected by the prediction pipeline with HTTP 400.



\## 6. Testing



Run the API tests from the project root:



```powershell

python -m pytest tests/test\_api.py -v

```



Run the database tests:



```powershell

python -m pytest tests/test\_database.py -v

```



Run the prediction pipeline tests:



```powershell

python -m pytest tests/test\_predictor.py -v

```



\## 7. Database



Prediction records are stored in:



`database/sentiment\_history.db`



The `analysis\_history` table stores:

\- Record ID

\- Original review

\- Predicted sentiment

\- Numeric label

\- SVM decision score

\- UTC timestamp



\## 8. Important Notes



\- The current trained model is based on IMDb movie reviews.

\- Predictions outside the movie-review domain may be less reliable.

\- Feature evidence represents model feature contributions, not causal explanations.

\- SVM decision scores must not be interpreted as probabilities.

\- The current API is a development implementation and does not yet include authentication, rate limiting, or production deployment hardening.



\---



\*\*Project:\*\* SentimentScope AI

\*\*API Framework:\*\* FastAPI

\*\*Model:\*\* TF-IDF + LinearSVC
