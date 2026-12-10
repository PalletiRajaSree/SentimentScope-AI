
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


# --------------------------------------------------
# DATABASE CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_DIR = PROJECT_ROOT / "database"

DATABASE_PATH = DATABASE_DIR / "sentiment_history.db"


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# --------------------------------------------------
# CREATE DATABASE TABLE
# --------------------------------------------------

def initialize_database():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                review TEXT NOT NULL,

                sentiment TEXT NOT NULL,

                label INTEGER NOT NULL,

                decision_score REAL NOT NULL,

                created_at TEXT NOT NULL

            )
            """
        )

        connection.commit()

    finally:

        connection.close()


# --------------------------------------------------
# SAVE ANALYSIS
# --------------------------------------------------

def save_analysis(review, sentiment, label, decision_score):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        cursor.execute(
            """
            INSERT INTO analysis_history
            (
                review,
                sentiment,
                label,
                decision_score,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                review,
                sentiment,
                label,
                decision_score,
                created_at
            )
        )

        connection.commit()

        return cursor.lastrowid

    finally:

        connection.close()


# --------------------------------------------------
# FETCH ANALYSIS HISTORY
# --------------------------------------------------

def get_analysis_history(limit=100):

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM analysis_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        )

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    finally:

        connection.close()


# --------------------------------------------------
# DELETE ANALYSIS HISTORY
# --------------------------------------------------

def clear_analysis_history():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            "DELETE FROM analysis_history"
        )

        connection.commit()

    finally:

        connection.close()


# --------------------------------------------------
# INITIALIZE DATABASE
# --------------------------------------------------

initialize_database()
