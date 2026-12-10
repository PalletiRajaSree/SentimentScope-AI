
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

# --------------------------------------------------
# PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --------------------------------------------------
# PROJECT MODULE IMPORTS
# --------------------------------------------------

from src.predictor import predict_sentiment

from database.db_manager import (
    save_analysis,
    get_analysis_history,
    clear_analysis_history
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SentimentScope AI",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📊 SentimentScope AI")
st.subheader("AI-Powered Sentiment Analysis Dashboard")

st.markdown(
    """
    Analyze movie reviews using a machine learning model
    trained with TF-IDF features and Linear Support Vector Machine (SVM).
    """
)

st.divider()

# --------------------------------------------------
# REVIEW INPUT
# --------------------------------------------------

st.header("Analyze Your Review")

user_text = st.text_area(
    "Enter your review below:",
    height=180,
    placeholder="Example: The movie was amazing, and I loved the performances..."
)

analyze_button = st.button(
    "Analyze Sentiment",
    type="primary"
)

# --------------------------------------------------
# SENTIMENT ANALYSIS
# --------------------------------------------------

if analyze_button:

    if not user_text.strip():

        st.warning("Please enter a review before analyzing.")

    else:

        try:

            with st.spinner("Analyzing your review..."):
                result = predict_sentiment(user_text)

            sentiment = result["sentiment"]
            label = result["label"]
            decision_score = result["decision_score"]
            cleaned_review = result["cleaned_review"]

            # --------------------------------------------------
            # SAVE ANALYSIS TO SQLITE DATABASE
            # --------------------------------------------------

            try:

                record_id = save_analysis(
                    review=user_text,
                    sentiment=sentiment,
                    label=label,
                    decision_score=decision_score
                )

                st.success(
                    f"Analysis saved to history. Record ID: {record_id}"
                )

            except Exception as db_error:

                st.warning(
                    f"Prediction completed, but saving to history failed: {db_error}"
                )

            # --------------------------------------------------
            # PREDICTION RESULT
            # --------------------------------------------------

            st.divider()
            st.header("Analysis Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                if sentiment == "Positive":
                    st.success("Predicted Sentiment: POSITIVE")
                else:
                    st.error("Predicted Sentiment: NEGATIVE")

            with col2:

                st.metric(
                    label="Predicted Label",
                    value=label
                )

            with col3:

                st.metric(
                    label="SVM Decision Score",
                    value=f"{decision_score:.4f}"
                )

            # --------------------------------------------------
            # DECISION SCORE INTERPRETATION
            # --------------------------------------------------

            st.subheader("Understanding the Result")

            if decision_score > 0:

                st.write(
                    "The decision score is positive, placing the review "
                    "on the Positive side of the SVM decision boundary."
                )

            else:

                st.write(
                    "The decision score is negative, placing the review "
                    "on the Negative side of the SVM decision boundary."
                )

            st.caption(
                "Note: The SVM decision score is a distance-related margin, "
                "not a probability or confidence percentage."
            )

            # --------------------------------------------------
            # REVIEW STATISTICS
            # --------------------------------------------------

            st.divider()
            st.header("Review Statistics")

            word_count = len(cleaned_review.split())
            character_count = len(cleaned_review)

            sentence_count = sum(
                cleaned_review.count(punctuation)
                for punctuation in [".", "!", "?"]
            )

            stat1, stat2, stat3 = st.columns(3)

            with stat1:
                st.metric("Word Count", word_count)

            with stat2:
                st.metric("Character Count", character_count)

            with stat3:
                st.metric("Sentence Count", sentence_count)

            # --------------------------------------------------
            # FEATURE EXPLAINABILITY
            # --------------------------------------------------

            st.divider()
            st.header("Model Explainability")

            st.markdown(
                """
                The following features show which words and phrases
                contributed most strongly to the model's prediction.
                """
            )

            positive_evidence = result["positive_evidence"]
            negative_evidence = result["negative_evidence"]

            explanation_col1, explanation_col2 = st.columns(2)

            with explanation_col1:

                st.subheader("Positive Evidence")

                if positive_evidence:

                    for item in positive_evidence:

                        st.write(
                            f"🟢 **{item['feature']}** "
                            f"({item['contribution']:+.4f})"
                        )

                else:
                    st.info("No strong positive features found.")

            with explanation_col2:

                st.subheader("Negative Evidence")

                if negative_evidence:

                    for item in negative_evidence:

                        st.write(
                            f"🔴 **{item['feature']}** "
                            f"({item['contribution']:+.4f})"
                        )

                else:
                    st.info("No strong negative features found.")

            # --------------------------------------------------
            # FEATURE CONTRIBUTION VISUALIZATION
            # --------------------------------------------------

            st.divider()
            st.header("Feature Contribution Visualization")

            all_evidence = (
                positive_evidence + negative_evidence
            )

            if all_evidence:

                all_evidence = sorted(
                    all_evidence,
                    key=lambda item: item["contribution"]
                )

                features = [
                    item["feature"]
                    for item in all_evidence
                ]

                contributions = [
                    item["contribution"]
                    for item in all_evidence
                ]

                bar_colors = [
                    "green" if value > 0 else "red"
                    for value in contributions
                ]

                fig = go.Figure()

                fig.add_trace(
                    go.Bar(
                        x=contributions,
                        y=features,
                        orientation="h",
                        marker=dict(color=bar_colors),
                        text=[
                            f"{value:+.3f}"
                            for value in contributions
                        ],
                        textposition="auto"
                    )
                )

                fig.add_vline(
                    x=0,
                    line_width=1,
                    line_dash="dash",
                    line_color="gray"
                )

                fig.update_layout(
                    title="Top Positive and Negative Feature Contributions",
                    xaxis_title="Contribution to SVM Decision Score",
                    yaxis_title="TF-IDF Features",
                    template="plotly_white",
                    height=450,
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Green features push the prediction towards Positive. "
                    "Red features push it towards Negative. "
                    "Only the top five features in each direction are displayed."
                )

            else:

                st.info(
                    "No feature contributions available for visualization."
                )

            # --------------------------------------------------
            # SUBMITTED AND CLEANED REVIEW
            # --------------------------------------------------

            st.divider()
            st.header("Review Details")

            with st.expander("View Submitted Review"):
                st.write(user_text)

            with st.expander("View Cleaned Review"):
                st.write(cleaned_review)

        except Exception as error:

            st.error(
                f"An error occurred while analyzing the review: {error}"
            )

# --------------------------------------------------
# ANALYSIS HISTORY
# --------------------------------------------------

st.divider()
st.header("📚 Analysis History")

try:

    history = get_analysis_history(limit=100)

    if history:

        # Convert UTC timestamps to Indian Standard Time
        for record in history:

            timestamp = datetime.fromisoformat(
                record["created_at"]
            )

            record["created_at"] = timestamp.astimezone(
                ZoneInfo("Asia/Kolkata")
            ).strftime("%d-%m-%Y %I:%M:%S %p")

        # --------------------------------------------------
        # HISTORY STATISTICS
        # --------------------------------------------------

        total = len(history)

        positive_count = sum(
            1 for record in history
            if record["sentiment"] == "Positive"
        )

        negative_count = sum(
            1 for record in history
            if record["sentiment"] == "Negative"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Analyses", total)
        col2.metric("Positive Reviews", positive_count)
        col3.metric("Negative Reviews", negative_count)

        # --------------------------------------------------
        # HISTORY TABLE
        # --------------------------------------------------

        st.subheader("Recent Analysis Records")

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # MANAGE HISTORY
        # --------------------------------------------------

        st.divider()
        st.subheader("Manage Analysis History")

        if "confirm_clear_history" not in st.session_state:
            st.session_state.confirm_clear_history = False

        if st.button(
            "Clear Analysis History",
            type="secondary"
        ):

            st.session_state.confirm_clear_history = True

        if st.session_state.confirm_clear_history:

            st.warning(
                "Are you sure? This will permanently delete "
                "all stored analysis records."
            )

            confirm_col, cancel_col = st.columns(2)

            with confirm_col:

                if st.button(
                    "Yes, Delete All Records",
                    type="primary"
                ):

                    clear_analysis_history()

                    st.session_state.confirm_clear_history = False

                    st.success(
                        "Analysis history cleared successfully."
                    )

                    st.rerun()

            with cancel_col:

                if st.button("Cancel"):

                    st.session_state.confirm_clear_history = False

                    st.rerun()

    else:

        st.info(
            "No analysis history available yet. "
            "Analyze a review to get started."
        )

except Exception as history_error:

    st.warning(
        f"Unable to retrieve analysis history: {history_error}"
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "SentimentScope AI | Machine Learning | TF-IDF | Linear SVM | "
    "Feature Explainability | SQLite"
)
