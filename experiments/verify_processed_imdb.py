
from datasets import load_from_disk

dataset = load_from_disk("data/processed/imdb_cleaned")

print("Processed dataset:")
print(dataset)

for split in ["train", "test"]:
    data = dataset[split]

    print(f"\n{split.upper()}")
    print("Total reviews:", len(data))
    print("Columns:", data.column_names)
    print("Empty cleaned reviews:", sum(
        not text.strip() for text in data["clean_text"]
    ))

    print("\nSample cleaned review:")
    print(data[0]["clean_text"][:300])
