
import json
from pathlib import Path

from src.text_detector.tokenizer import CustomTokenizer

PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_FILE = PROJECT_DIR / "data" / "raid" / "processed" / "raid_train.jsonl"
VOCAB_FILE = PROJECT_DIR / "models" / "raid_text_vocab.json"

VOCAB_SIZE = 16000
MAX_LENGTH = 256
MIN_FREQUENCY = 2


def main():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_FILE}")

    # Build vocabulary exclusively from the RAID training split.
    tokenizer = CustomTokenizer(max_length=MAX_LENGTH)

    from collections import Counter

    token_counts = Counter()
    record_count = 0

    with TRAIN_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            record = json.loads(line)
            text = record.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            token_counts.update(tokenizer.split_text(text))
            record_count += 1

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
    }

    candidates = [
        (token, count)
        for token, count in token_counts.items()
        if count >= MIN_FREQUENCY and token not in vocab
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))

    for token, _ in candidates[: VOCAB_SIZE - len(vocab)]:
        vocab[token] = len(vocab)

    tokenizer = CustomTokenizer(vocab=vocab, max_length=MAX_LENGTH)
    tokenizer.save(VOCAB_FILE)

    total_tokens = sum(token_counts.values())
    unknown_tokens = sum(
        count for token, count in token_counts.items()
        if token not in vocab
    )

    print("\nRAID TOKENIZER PREPARATION")
    print("=" * 40)
    print(f"Training records processed: {record_count:,}")
    print(f"Unique tokens observed: {len(token_counts):,}")
    print(f"Vocabulary size: {len(vocab):,}")
    print(f"Maximum sequence length: {MAX_LENGTH}")
    print(f"Minimum token frequency: {MIN_FREQUENCY}")
    print(f"Total token occurrences: {total_tokens:,}")
    print(
        "Unknown-token rate in training vocabulary: "
        f"{unknown_tokens / max(total_tokens, 1) * 100:.2f}%"
    )
    print(f"Saved vocabulary: {VOCAB_FILE}")
    print("\nExisting HC3 vocabulary and model were not modified.")


if __name__ == "__main__":
    main()
