
import json
import random
from pathlib import Path

ORIGINAL_DIR = Path("data/raid/processed")
CONTROLLED_DIR = Path("data/raid/controlled")
SPLITS = ("train", "val", "test")


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    rng = random.Random(42)

    for split in SPLITS:
        original_path = ORIGINAL_DIR / f"raid_{split}.jsonl"
        controlled_path = CONTROLLED_DIR / f"raid_{split}.jsonl"

        original = load_jsonl(original_path)
        controlled = load_jsonl(controlled_path)

        print(f"\n{'=' * 65}")
        print(f"SPLIT: {split.upper()}")
        print(f"Original rows: {len(original):,}")
        print(f"Controlled rows: {len(controlled):,}")

        if len(original) != len(controlled):
            print("ERROR: row counts differ!")
            continue

        errors = []
        for index, (before, after) in enumerate(zip(original, controlled)):
            if before.get("label") != after.get("label"):
                errors.append(f"Row {index}: label changed")
            if before.get("domain") != after.get("domain"):
                errors.append(f"Row {index}: domain changed")
            if not after.get("text", "").strip():
                errors.append(f"Row {index}: empty text")

        if errors:
            print("VALIDATION ERRORS:")
            for error in errors[:10]:
                print(" -", error)
        else:
            print("Labels, domains, and nonempty text: OK")

        indices = list(range(len(original)))
        for index in rng.sample(indices, min(3, len(indices))):
            before = original[index]["text"]
            after = controlled[index]["text"]

            print("\n--- ORIGINAL ---")
            print(before[:700])
            print("\n--- CONTROLLED ---")
            print(after[:700])

    print("\nInspection complete.")


if __name__ == "__main__":
    main()
