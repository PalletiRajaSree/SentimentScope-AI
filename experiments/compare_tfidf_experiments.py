
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD JSON METRICS
# --------------------------------------------------

def load_json(filename):
    file_path = METRICS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


baseline_data = load_json(
    "validation_model_comparison.json"
)

word_data = load_json(
    "tfidf_word_trigrams.json"
)

char_data = load_json(
    "tfidf_char_ngrams.json"
)

combined_data = load_json(
    "tfidf_combined.json"
)


# --------------------------------------------------
# 3. EXTRACT BASELINE LINEAR SVM RESULTS
# --------------------------------------------------

baseline = baseline_data["results"]["Linear SVM"]


# --------------------------------------------------
# 4. BUILD COMPARISON DATA
# --------------------------------------------------

experiments = [
    {
        "experiment": "Baseline Word Uni + Bi",
        "features": 50000,
        "accuracy": baseline["accuracy"],
        "macro_precision": baseline["macro_precision"],
        "macro_recall": baseline["macro_recall"],
        "macro_f1": baseline["macro_f1"],
        "vectorization_time_seconds": None,
        "training_time_seconds": baseline["training_time_seconds"],
    },
    {
        "experiment": "Word Uni + Bi + Trigrams",
        "features": word_data["vocabulary_size"],
        "accuracy": word_data["accuracy"],
        "macro_precision": word_data["macro_precision"],
        "macro_recall": word_data["macro_recall"],
        "macro_f1": word_data["macro_f1"],
        "vectorization_time_seconds": word_data[
            "vectorization_time_seconds"
        ],
        "training_time_seconds": word_data[
            "training_time_seconds"
        ],
    },
    {
        "experiment": "Character 3-5 Grams",
        "features": char_data["vocabulary_size"],
        "accuracy": char_data["accuracy"],
        "macro_precision": char_data["macro_precision"],
        "macro_recall": char_data["macro_recall"],
        "macro_f1": char_data["macro_f1"],
        "vectorization_time_seconds": char_data[
            "vectorization_time_seconds"
        ],
        "training_time_seconds": char_data[
            "training_time_seconds"
        ],
    },
    {
        "experiment": "Combined Word + Character",
        "features": combined_data["total_features"],
        "accuracy": combined_data["accuracy"],
        "macro_precision": combined_data["macro_precision"],
        "macro_recall": combined_data["macro_recall"],
        "macro_f1": combined_data["macro_f1"],
        "vectorization_time_seconds": combined_data[
            "vectorization_time_seconds"
        ],
        "training_time_seconds": combined_data[
            "training_time_seconds"
        ],
    },
]


# --------------------------------------------------
# 5. CREATE DATAFRAME
# --------------------------------------------------

df = pd.DataFrame(experiments)

df["total_time_seconds"] = (
    df["vectorization_time_seconds"]
    + df["training_time_seconds"]
)

# Rank experiments based on macro F1.
df["macro_f1_rank"] = (
    df["macro_f1"]
    .rank(ascending=False, method="min")
    .astype(int)
)

df = df.sort_values(
    by="macro_f1",
    ascending=False
).reset_index(drop=True)


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("SENTIMENTSCOPE AI - TF-IDF EXPERIMENT COMPARISON")
print("=" * 75)

display_columns = [
    "experiment",
    "features",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "vectorization_time_seconds",
    "training_time_seconds",
    "total_time_seconds",
    "macro_f1_rank",
]

print(
    df[display_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)


# --------------------------------------------------
# 7. IDENTIFY BEST EXPERIMENT
# --------------------------------------------------

best_model = df.iloc[0]

print("\n" + "=" * 75)
print("BEST TF-IDF EXPERIMENT")
print("=" * 75)

print(f"Experiment: {best_model['experiment']}")
print(f"Accuracy:   {best_model['accuracy']:.4f}")
print(f"Macro F1:   {best_model['macro_f1']:.4f}")
print(f"Features:   {best_model['features']}")


# --------------------------------------------------
# 8. SAVE CSV REPORT
# --------------------------------------------------

csv_path = METRICS_DIR / "tfidf_experiment_comparison.csv"

df.to_csv(csv_path, index=False)


# --------------------------------------------------
# 9. SAVE JSON REPORT
# --------------------------------------------------

# --------------------------------------------------
# 9. SAVE JSON REPORT
# --------------------------------------------------

json_path = METRICS_DIR / "tfidf_experiment_comparison.json"

# Convert Pandas records into JSON-safe Python values.
records = []

for record in df.to_dict(orient="records"):

    clean_record = {}

    for key, value in record.items():

        if pd.isna(value):
            clean_record[key] = None

        elif hasattr(value, "item"):
            clean_record[key] = value.item()

        else:
            clean_record[key] = value

    records.append(clean_record)


report = {
    "comparison": records,
    "best_experiment": best_model["experiment"],
    "validation_method": "StratifiedGroupKFold",
    "training_size": 20000,
    "validation_size": 5000,
    "note": (
        "All experiments use the same group-aware validation fold. "
        "Baseline vectorization time was not recorded. "
        "Repeated comparison on this validation fold is exploratory."
    ),
}

with open(json_path, "w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False
    )

print(f"JSON report saved: {json_path}")


# --------------------------------------------------
# 10. CREATE MACRO F1 COMPARISON CHART
# --------------------------------------------------

plt.figure(figsize=(11, 6))

bars = plt.bar(
    df["experiment"],
    df["macro_f1"]
)

plt.title(
    "TF-IDF Feature Engineering - Macro F1 Comparison"
)

plt.xlabel("Feature Extraction Experiment")
plt.ylabel("Macro F1 Score")

plt.ylim(0.85, 0.92)
plt.xticks(rotation=15, ha="right")

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

for bar, score in zip(bars, df["macro_f1"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{score:.4f}",
        ha="center",
        fontsize=9
    )

plt.tight_layout()

figure_path = FIGURES_DIR / "tfidf_experiment_comparison.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 11. FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 75)
print("COMPARISON REPORT SAVED SUCCESSFULLY")
print("=" * 75)

print(f"CSV:    {csv_path}")
print(f"JSON:   {json_path}")
print(f"Chart:  {figure_path}")

print("\nStage 7.4 completed.")
