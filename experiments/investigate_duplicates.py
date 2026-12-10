
from collections import defaultdict
from datasets import load_from_disk

dataset = load_from_disk("data/raw/imdb")

train = dataset["train"]
test = dataset["test"]

# Map review text to its labels
train_map = defaultdict(set)
test_map = defaultdict(set)

for text, label in zip(train["text"], train["label"]):
    train_map[text].add(label)

for text, label in zip(test["text"], test["label"]):
    test_map[text].add(label)

# Find overlapping reviews
overlapping_texts = set(train_map) & set(test_map)

print("=" * 60)
print("DUPLICATE INVESTIGATION")
print("=" * 60)

print("\nExact train-test overlap:", len(overlapping_texts))

# Check whether overlapping reviews have different labels
conflicting_overlaps = [
    text for text in overlapping_texts
    if train_map[text] != test_map[text]
]

print("Overlapping reviews with conflicting labels:",
      len(conflicting_overlaps))

# Display sample overlapping reviews
print("\nSample overlapping reviews:")

for index, text in enumerate(list(overlapping_texts)[:5], start=1):
    print(f"\nReview {index}")
    print("Training labels:", train_map[text])
    print("Testing labels:", test_map[text])
    print("Text:", text[:200])

# Check conflicting labels within each split
def count_conflicts(review_map):
    return sum(
        1 for labels in review_map.values()
        if len(labels) > 1
    )

print("\nConflicting duplicate texts within training:",
      count_conflicts(train_map))

print("Conflicting duplicate texts within testing:",
      count_conflicts(test_map))

print("\nInvestigation completed.")
