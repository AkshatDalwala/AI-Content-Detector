
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.text_detector.tokenizer import CustomTokenizer

ROOT = Path(__file__).resolve().parent

RAID_PATH = ROOT / "data" / "raid" / "processed" / "raid_train.jsonl"
HC3_PATH = ROOT / "data" / "text" / "processed" / "train.csv"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"


def load_raid(path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                if isinstance(row.get("text"), str) and row.get("label") in (0, 1):
                    records.append((row["text"], int(row["label"])))
    return pd.DataFrame(records, columns=["text", "label"])


def load_hc3(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df[df["label"].isin([0, 1])][["text", "label"]].reset_index(drop=True)


def summarize(name, df, tokenizer):
    word_counts = []
    token_counts = []
    unknown_rates = []

    for text in df["text"]:
        word_counts.append(len(text.split()))
        encoded = tokenizer.encode(text)

        active_ids = [
            token_id
            for token_id, active in zip(
                encoded["input_ids"], encoded["attention_mask"]
            )
            if active and token_id != tokenizer.cls_id
        ]

        token_counts.append(len(active_ids))
        unknown_rates.append(
            sum(token_id == tokenizer.unk_id for token_id in active_ids)
            / max(1, len(active_ids))
        )

    temp = df.copy()
    temp["words"] = word_counts
    temp["tokens"] = token_counts
    temp["unknown_rate"] = unknown_rates

    print(f"\n{name} — overall")
    print(f"Examples: {len(temp):,}")
    print(
        temp[["words", "tokens", "unknown_rate"]]
        .describe(percentiles=[0.5, 0.9, 0.95])
        .round(4)
        .to_string()
    )

    print(f"\n{name} — by class (0=Human, 1=AI)")
    print(
        temp.groupby("label")[
            ["words", "tokens", "unknown_rate"]
        ].mean().round(4).to_string()
    )


def main():
    for path in (RAID_PATH, HC3_PATH, VOCAB_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    tokenizer = CustomTokenizer.load(VOCAB_PATH)
    raid = load_raid(RAID_PATH)
    hc3 = load_hc3(HC3_PATH)

    summarize("RAID TRAIN", raid, tokenizer)
    summarize("HC3 TRAIN", hc3, tokenizer)


if __name__ == "__main__":
    main()
