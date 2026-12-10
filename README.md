# SentimentScope AI

### Explainable NLP-Based Sentiment Analysis Platform

SentimentScope AI is a machine learning and natural language processing application that analyzes textual reviews and predicts whether the expressed sentiment is **Positive** or **Negative**.

The project uses TF-IDF feature extraction and a Linear Support Vector Machine (Linear SVM), with an interactive Streamlit dashboard, REST API, SQLite analysis history, and feature-level explanations.

## Project Overview

The current implementation is trained and evaluated using the Stanford IMDb movie review dataset. The architecture is designed to support future experimentation with additional domains and sentiment-analysis capabilities.

## Features Implemented

- **Text preprocessing:** HTML tag removal, entity decoding, and whitespace normalization.
- **Sentiment classification:** Positive and Negative review prediction.
- **Machine learning experiments:** Logistic Regression, Multinomial Naive Bayes, and Linear SVM.
- **TF-IDF experiments:** Word n-grams, character n-grams, and combined word-character features.
- **Model evaluation:** Accuracy, precision, recall, F1-score, and confusion matrices.
- **Error analysis:** False-positive, false-negative, and high-margin error investigation.
- **Explainable predictions:** Positive and negative feature contributions.
- **Interactive dashboard:** Streamlit interface with sentiment visualizations and analysis history.
- **REST API:** FastAPI endpoints for predictions, health checks, and history retrieval.
- **Database integration:** SQLite storage for prediction history.
- **Automated testing:** Pytest tests for preprocessing, prediction, database operations, and API endpoints.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, NLTK |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Backend API | FastAPI |
| Database | SQLite |
| Model persistence | Joblib |
| Testing | Pytest |
| Dataset | Stanford IMDb Movie Reviews |

## Model Performance

The selected model is a Linear SVM trained using combined word-level and character-level TF-IDF features.

**Previously accessed, overlap-filtered IMDb benchmark results:**

| Metric | Score |
|---|---:|
| Accuracy | 90.00% |
| Macro Precision | 90.00% |
| Macro Recall | 90.00% |
| Macro F1-score | 90.00% |

The evaluation excluded 123 exact review-text overlaps between the original training and test splits, leaving 24,877 test examples.

**Evaluation note:** The IMDb test split was accessed during earlier experiments. These results should therefore be treated as benchmark results, not as an untouched independent final evaluation.

## Project Structure

```text
SentimentScopeAI/
│
├── backend/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── database/
│   └── db_manager.py
│
├── docs/
│   └── API_DOCUMENTATION.md
│
├── experiments/
│   ├── download_imdb.py
│   ├── preprocess_imdb.py
│   ├── train_logistic_regression.py
│   ├── train_naive_bayes.py
│   ├── train_linear_svm.py
│   ├── train_final_model.py
│   ├── evaluate_final_model.py
│   └── ...
│
├── models/
│   └── final/
│       ├── final_linear_svm.joblib
│       └── final_combined_tfidf_vectorizer.joblib
│
├── reports/
│   ├── analysis/
│   ├── figures/
│   ├── final/
│   └── metrics/
│
├── src/
│   ├── predictor.py
│   └── text_cleaning.py
│
├── tests/
│   ├── test_api.py
│   ├── test_database.py
│   └── test_predictor.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/PalletiRajaSree/SentimentScope-AI.git
cd SentimentScope-AI
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The final trained model and vectorizer are included in the repository, so you can run the prediction application without retraining the model.

## Running the Application

### 1. Streamlit Dashboard

```bash
python -m streamlit run dashboard/app.py
```

### 2. FastAPI Backend

```bash
uvicorn backend.main:app --reload
```

API documentation:

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 3. Running Tests

```bash
python -m pytest -v
```

The current test suite contains 20 tests covering the prediction pipeline, database operations, and API functionality.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Health check |
| POST | `/predict` | Predict review sentiment |
| GET | `/history` | Retrieve prediction history |

Refer to [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md) for detailed request and response examples.

## Future Enhancements

- Multi-domain sentiment classification.
- Emotion detection.
- Aspect-based sentiment analysis.
- Topic extraction.
- Sentiment trend analysis.
- Domain adaptation and external dataset evaluation.
- Advanced explainability techniques.

These are planned extensions and are not part of the current implemented feature set.

## Project Status

**Current stage:** Core IMDb sentiment-analysis pipeline, model experiments, final model, prediction dashboard, REST API, database integration, documentation, and automated tests completed.

Further work will focus on broader domain evaluation, model improvements, and deployment.

---

**Project:** SentimentScope AI
**Developer:** Palleti Raja Sree
**GitHub:** https://github.com/PalletiRajaSree/SentimentScope-AI
