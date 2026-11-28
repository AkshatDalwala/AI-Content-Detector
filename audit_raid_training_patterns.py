
import json
import re
from collections import defaultdict
from pathlib import Path

INPUT = Path("data/raid/processed/raid_train.jsonl")

PATTERNS = {
    "URL_placeholder": re.compile(r"\bURL_\d+\b", re.I),
    "Markdown_quote": re.compile(r"^\s*>", re.M),
    "Markdown_link": re.compile(r"\[[^\]]+\]\([^)]+\)"),
    "Asterisk_marker": re.compile(r"\*{1,2}"),
    "HTML_tag": re.compile(r"<[^>]+>"),
    "Newline": re.compile(r"\n"),
}


def main():
    stats = defaultdict(
        lambda: defaultdict(
            lambda: {
                "total": 0,
                "words": 0,
                "patterns": defaultdict(int),
            }
        )
    )

    with INPUT.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            text = record["text"]
            domain = record["domain"]
            label_name = "Human" if record["label"] == 0 else "AI"

            item = stats[domain][label_name]
            item["total"] += 1
            item["words"] += len(text.split())

            for name, pattern in PATTERNS.items():
                if pattern.search(text):
                    item["patterns"][name] += 1

    for domain in sorted(stats):
        print(f"\n{'=' * 65}")
        print(f"DOMAIN: {domain}")

        for label_name in ("Human", "AI"):
            item = stats[domain][label_name]
            total = item["total"]

            if total == 0:
                continue

            print(
                f"\n{label_name}: {total:,} records | "
                f"Average words: {item['words'] / total:.1f}"
            )

            for name in PATTERNS:
                count = item["patterns"][name]
                pct = count / total * 100
                print(f"  {name}: {count:,} ({pct:.2f}%)")


if __name__ == "__main__":
    main()
