
import json
import random
import re
import csv
from pathlib import Path
from collections import defaultdict

RAW_FILE = Path("data/text/raw/hc3_all.jsonl")
OUTPUT_DIR = Path("data/text/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


def clean_text(text):
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")

    # Keep each original question as a group to prevent split leakage.
    groups = defaultdict(list)

    with RAW_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            item = json.loads(line)
            question = clean_text(item.get("question", ""))

            if not question:
                continue

            group_id = question.casefold()

            for answer in item.get("human_answers", []):
                answer = clean_text(answer)
                if len(answer) >= 30:
                    groups[group_id].append({
                        "text": answer,
                        "label": 0,
                        "question": question,
                    })

            for answer in item.get("chatgpt_answers", []):
                answer = clean_text(answer)
                if len(answer) >= 30:
                    groups[group_id].append({
                        "text": answer,
                        "label": 1,
                        "question": question,
                    })

    # Remove exact duplicate answers within the same question group.
    for group_id in list(groups):
        seen = set()
        unique_rows = []

        for row in groups[group_id]:
            key = (row["label"], row["text"].casefold())
            if key not in seen:
                seen.add(key)
                unique_rows.append(row)

        groups[group_id] = unique_rows

        if not unique_rows:
            del groups[group_id]

    # Split by question group before balancing, preventing question leakage.
    group_ids = list(groups)
    random.shuffle(group_ids)

    n = len(group_ids)
    train_ids = set(group_ids[:int(n * 0.80)])
    val_ids = set(group_ids[int(n * 0.80):int(n * 0.90)])
    test_ids = set(group_ids[int(n * 0.90):])

    splits = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }

    # Balance each split independently by randomly sampling each class.
    for split_name, selected_groups in splits.items():
        rows = [
            row
            for group_id in selected_groups
            for row in groups[group_id]
        ]

        by_label = {0: [], 1: []}
        for row in rows:
            by_label[row["label"]].append(row)

        sample_count = min(len(by_label[0]), len(by_label[1]))
        if sample_count == 0:
            raise ValueError(f"No usable examples for both classes in {split_name}")

        rng = random.Random(RANDOM_SEED + len(split_name))
        selected_rows = (
            rng.sample(by_label[0], sample_count)
            + rng.sample(by_label[1], sample_count)
        )
        rng.shuffle(selected_rows)

        output_file = OUTPUT_DIR / f"{split_name}.csv"
        with output_file.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["text", "label", "question"],
            )
            writer.writeheader()
            writer.writerows(selected_rows)

        print(f"\n{split_name.upper()}")
        print(f"Examples: {len(selected_rows):,}")
        print(f"Human: {sample_count:,}")
        print(f"AI: {sample_count:,}")
        print(f"Saved: {output_file}")

    print("\nDataset preparation complete.")
    print(f"Question groups: {n:,}")
    print("Split proportions: approximately 80% train / 10% val / 10% test")
    print("Labels: 0 = Human, 1 = AI")


if __name__ == "__main__":
    main()
