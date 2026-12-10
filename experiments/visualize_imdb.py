
from pathlib import Path

from datasets import load_from_disk
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

DATASET_PATH = "data/raw/imdb"
OUTPUT_DIR = Path("reports/figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

dataset = load_from_disk(DATASET_PATH)

splits = ["train", "test"]

sentiment_counts = []
review_lengths = []
html_percentages = []


# --------------------------------------------------
# 2. COLLECT DATA FOR VISUALIZATION
# --------------------------------------------------

for split_name in splits:

    data = dataset[split_name]

    labels = data["label"]
    texts = data["text"]

    # Sentiment distribution
    negative = labels.count(0)
    positive = labels.count(1)

    sentiment_counts.append([negative, positive])

    # Review word lengths
    lengths = [len(text.split()) for text in texts]

    review_lengths.append(lengths)

    # Reviews containing HTML-like markup
    html_count = sum(
        "<" in text and ">" in text
        for text in texts
    )

    html_percentage = (
        html_count / len(texts)
    ) * 100

    html_percentages.append(html_percentage)


# --------------------------------------------------
# 3. CREATE FIGURE
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 12)
)

fig.suptitle(
    "SentimentScope AI - IMDb Dataset EDA",
    fontsize=17,
    y=0.98
)


# --------------------------------------------------
# 4. PLOT 1 - SENTIMENT DISTRIBUTION
# --------------------------------------------------

x = [0, 1]
width = 0.35

axes[0, 0].bar(
    [i - width / 2 for i in x],
    [row[0] for row in sentiment_counts],
    width,
    label="Negative"
)

axes[0, 0].bar(
    [i + width / 2 for i in x],
    [row[1] for row in sentiment_counts],
    width,
    label="Positive"
)

axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(["Train", "Test"])

axes[0, 0].set_title(
    "Sentiment Distribution",
    pad=12
)

axes[0, 0].set_ylabel("Number of Reviews")
axes[0, 0].legend()


# --------------------------------------------------
# 5. PLOT 2 - REVIEW LENGTH DISTRIBUTION
# --------------------------------------------------

axes[0, 1].hist(
    review_lengths[0],
    bins=50,
    alpha=0.5,
    label="Train"
)

axes[0, 1].hist(
    review_lengths[1],
    bins=50,
    alpha=0.5,
    label="Test"
)

axes[0, 1].set_xlim(0, 1000)

axes[0, 1].set_title(
    "Review Length Distribution",
    pad=12
)

axes[0, 1].set_xlabel(
    "Review Length (Words)",
    labelpad=2
)

axes[0, 1].set_ylabel("Frequency")
axes[0, 1].legend()


# --------------------------------------------------
# 6. PLOT 3 - REVIEW LENGTH COMPARISON
# --------------------------------------------------

axes[1, 0].boxplot(
    review_lengths,
    tick_labels=["Train", "Test"],
    showfliers=False
)

axes[1, 0].set_title(
    "Review Length Comparison",
    pad=12
)

axes[1, 0].set_ylabel("Number of Words")
axes[1, 0].set_ylim(bottom=0)


# --------------------------------------------------
# 7. PLOT 4 - HTML MARKUP ANALYSIS
# --------------------------------------------------

bars = axes[1, 1].bar(
    ["Train", "Test"],
    html_percentages
)

axes[1, 1].set_title(
    "Reviews with HTML Markup",
    pad=12
)

axes[1, 1].set_ylabel("Percentage of Reviews")
axes[1, 1].set_ylim(0, 100)

for bar, percentage in zip(bars, html_percentages):

    axes[1, 1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{percentage:.2f}%",
        ha="center",
        fontsize=11
    )


# --------------------------------------------------
# 8. IMPROVE SPACING
# --------------------------------------------------

fig.tight_layout(
    rect=[0, 0, 1, 0.94],
    h_pad=5.0
)


# --------------------------------------------------
# 9. SAVE AND DISPLAY
# --------------------------------------------------

output_path = OUTPUT_DIR / "imdb_eda.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"\nVisualization saved at: {output_path}")
