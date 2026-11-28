
import json
import re
from pathlib import Path

INPUT_DIR = Path("data/raid/processed")
OUTPUT_DIR = Path("data/raid/controlled")

SPLITS = ("train", "val", "test")


def reduce_formatting(text: str) -> str:
    """Reduce presentation cues without intentionally changing labels."""
    # Remove HTML tags while preserving surrounding text.
    text = re.sub(r"<[^>]*>", " ", text)

    # Remove common Markdown heading and quote prefixes.
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s{0,3}>\s?", "", text)

    # Remove common Markdown list prefixes.
    text = re.sub(r"(?m)^\s*[-+*]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)

    # Remove Markdown emphasis/code markers, preserving enclosed words.
    text = re.sub(r"(\*\*|__|~~|`{1,3}|\*|_)", "", text)

    # Reduce excessive line breaks and repeated whitespace.
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        source = INPUT_DIR / f"raid_{split}.jsonl"
        destination = OUTPUT_DIR / f"raid_{split}.jsonl"

        if not source.exists():
            raise FileNotFoundError(f"Missing source file: {source}")

        rows = 0
        changed = 0

        with source.open("r", encoding="utf-8") as src, \
             destination.open("w", encoding="utf-8") as dst:

            for line in src:
                record = json.loads(line)
                original = record.get("text", "")

                if not isinstance(original, str):
                    continue

                cleaned = reduce_formatting(original)

                # Never write an empty example into the controlled dataset.
                # Preserve the original text if cleanup removes everything.
                if not cleaned:
                    cleaned = original.strip()

                # Keep the label and metadata unchanged.
                record["text"] = cleaned

                dst.write(json.dumps(record, ensure_ascii=False) + "\n")
                rows += 1
                changed += original != cleaned

        print(
            f"{split}: {rows:,} records; "
            f"{changed:,} texts changed; saved to {destination}"
        )

    print("\nControlled dataset created.")
    print("Original data remains unchanged.")


if __name__ == "__main__":
    main()

