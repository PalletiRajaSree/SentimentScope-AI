
from pathlib import Path
from collections import Counter

from datasets import DatasetDict, load_dataset


# Dataset storage location
OUTPUT_DIR = Path("data/raw/imdb")


def download_imdb():

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "Inspect it before downloading again."
        )

    print("Downloading IMDb training dataset...")

    train_data = load_dataset(
        "stanfordnlp/imdb",
        split="train"
    )

    print("Downloading IMDb testing dataset...")

    test_data = load_dataset(
        "stanfordnlp/imdb",
        split="test"
    )

    # Combine the two official splits
    imdb_data = DatasetDict({
        "train": train_data,
        "test": test_data
    })

    # Save the original data locally
    imdb_data.save_to_disk(str(OUTPUT_DIR))

    print("\nDataset downloaded successfully!")

    print("\nDataset structure:")
    print(imdb_data)

    print("\nTraining samples:", len(train_data))
    print("Testing samples:", len(test_data))

    print("\nTraining label distribution:")

    label_counts = Counter(train_data["label"])

    for label, count in sorted(label_counts.items()):
        sentiment = "Negative" if label == 0 else "Positive"
        print(f"{sentiment}: {count}")

    print("\nSample review:")
    print(train_data[0]["text"])

    print("\nDataset saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    download_imdb()
