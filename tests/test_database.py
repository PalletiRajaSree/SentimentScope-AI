
import pytest

from database.db_manager import (
    initialize_database,
    save_analysis,
    get_analysis_history,
    clear_analysis_history
)


@pytest.fixture(autouse=True)
def clean_database():

    initialize_database()
    clear_analysis_history()

    yield

    clear_analysis_history()


def test_save_analysis():

    record_id = save_analysis(
        review="This movie was amazing!",
        sentiment="Positive",
        label=1,
        decision_score=1.25
    )

    assert record_id is not None
    assert record_id > 0


def test_retrieve_analysis():

    save_analysis(
        review="This movie was terrible.",
        sentiment="Negative",
        label=0,
        decision_score=-2.15
    )

    history = get_analysis_history()

    assert len(history) == 1
    assert history[0]["review"] == "This movie was terrible."
    assert history[0]["sentiment"] == "Negative"
    assert history[0]["label"] == 0


def test_retrieve_multiple_analyses():

    save_analysis(
        "Excellent movie!",
        "Positive",
        1,
        1.5
    )

    save_analysis(
        "Very disappointing movie.",
        "Negative",
        0,
        -1.5
    )

    history = get_analysis_history()

    assert len(history) == 2


def test_history_limit():

    for i in range(5):

        save_analysis(
            f"Movie review {i}",
            "Positive",
            1,
            1.0
        )

    history = get_analysis_history(limit=2)

    assert len(history) == 2


def test_clear_history():

    save_analysis(
        "Good movie!",
        "Positive",
        1,
        1.0
    )

    clear_analysis_history()

    history = get_analysis_history()

    assert len(history) == 0


def test_invalid_history_limit():

    with pytest.raises(ValueError):
        get_analysis_history(limit=0)
