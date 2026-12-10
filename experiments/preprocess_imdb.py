
from pathlib import Path

from datasets import load_from_disk
from src.text_cleaning import clean_text


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

INPUT_DIR = Path("data/raw/imdb")
OUTPUT_DIR = Path("data/processed/imdb_cleaned")


# --------------------------------------------------
# 2. LOAD ORIGINAL DATASET
# --------------------------------------------------

def preprocess_imdb():

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {INPUT_DIR}"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "Inspect it before running again."
        )

    print("=" * 60)
    print("SENTIMENTSCOPE AI - IMDb PREPROCESSING")
    print("=" * 60)

    print("\nLoading original IMDb dataset...")

    dataset = load_from_disk(str(INPUT_DIR))

    print("\nOriginal dataset:")
    print(dataset)


    # --------------------------------------------------
    # 3. DEFINE BATCH CLEANING FUNCTION
    # --------------------------------------------------

    def clean_batch(batch):

        cleaned_reviews = [
            clean_text(review)
            for review in batch["text"]
        ]

        return {
            "clean_text": cleaned_reviews
        }


    # --------------------------------------------------
    # 4. PROCESS TRAIN AND TEST SPLITS
    # --------------------------------------------------

    print("\nCleaning IMDb reviews...")

    processed_dataset = dataset.map(
        clean_batch,
        batched=True,
        batch_size=500,
        desc="Cleaning reviews"
    )


    # --------------------------------------------------
    # 5. VERIFY PROCESSED DATASET
    # --------------------------------------------------

    print("\nProcessed dataset:")
    print(processed_dataset)

    for split_name in ["train", "test"]:

        original_count = len(dataset[split_name])
        processed_count = len(processed_dataset[split_name])

        empty_cleaned = sum(
            not review.strip()
            for review in processed_dataset[split_name]["clean_text"]
        )

        print(f"\n{split_name.upper()} RESULTS")
        print("Original reviews:", original_count)
        print("Processed reviews:", processed_count)
        print("Empty cleaned reviews:", empty_cleaned)


    # --------------------------------------------------
    # 6. DISPLAY A SAMPLE
    # --------------------------------------------------

    print("\nSAMPLE COMPARISON")
    print("-" * 60)

    sample = processed_dataset["train"][0]

    print("\nOriginal review:")
    print(sample["text"][:500])

    print("\nCleaned review:")
    print(sample["clean_text"][:500])

    print("\nSentiment label:", sample["label"])


    # --------------------------------------------------
    # 7. SAVE PROCESSED DATASET
    # --------------------------------------------------

    OUTPUT_DIR.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSaving processed dataset...")

    processed_dataset.save_to_disk(
        str(OUTPUT_DIR)
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("Saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    preprocess_imdb()
