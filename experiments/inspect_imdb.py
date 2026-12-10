
from pathlib import Path
from collections import Counter
from statistics import mean, median
import re

from datasets import load_from_disk


# Load locally saved dataset
DATA_PATH = Path("data/raw/imdb")

dataset = load_from_disk(str(DATA_PATH))

print("=" * 60)
print("SENTIMENTSCOPE AI - IMDb DATASET INSPECTION")
print("=" * 60)

# Dataset information
print("\n1. DATASET INFORMATION")
print(dataset)
print("\nFeatures:", dataset["train"].features)

# Inspect each split
for split_name in ["train", "test"]:

    split = dataset[split_name]

    texts = split["text"]
    labels = split["label"]

    print(f"\n{'=' * 60}")
    print(f"2. {split_name.upper()} DATA ANALYSIS")
    print("=" * 60)

    print("Total records:", len(split))

    # Missing and empty text
    missing_text = sum(text is None for text in texts)

    empty_text = sum(
        isinstance(text, str) and not text.strip()
        for text in texts
    )

    print("Missing text:", missing_text)
    print("Empty text:", empty_text)

    # Duplicate reviews within this split
    duplicate_count = len(texts) - len(set(texts))

    print("Duplicate reviews:", duplicate_count)

    # Label distribution
    label_counts = Counter(labels)

    print("\nSentiment distribution:")

    for label, count in sorted(label_counts.items()):
        sentiment = "Negative" if label == 0 else "Positive"
        percentage = count / len(labels) * 100

        print(
            f"{sentiment}: {count} "
            f"({percentage:.2f}%)"
        )

    # Review length analysis
    lengths = [
        len(text.split())
        for text in texts
        if isinstance(text, str)
    ]

    print("\nReview length statistics:")
    print("Minimum words:", min(lengths))
    print("Maximum words:", max(lengths))
    print("Average words:", round(mean(lengths), 2))
    print("Median words:", median(lengths))

    # HTML tag detection
    html_reviews = sum(
        bool(re.search(r"<[^>]+>", text))
        for text in texts
        if isinstance(text, str)
    )

    print("\nReviews containing HTML tags:", html_reviews)

    # Display sample reviews
    print("\nSample reviews:")

    for index in range(2):
        sentiment = "Positive" if labels[index] == 1 else "Negative"

        print(f"\nReview {index + 1} | {sentiment}")
        print(texts[index][:300])


# Check exact overlap between train and test
print("\n" + "=" * 60)
print("3. TRAIN-TEST OVERLAP CHECK")
print("=" * 60)

train_texts = set(dataset["train"]["text"])
test_texts = set(dataset["test"]["text"])

overlap = train_texts.intersection(test_texts)

print("Exact reviews appearing in both splits:", len(overlap))

print("\nDataset inspection completed.")
