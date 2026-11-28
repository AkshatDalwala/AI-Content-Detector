
import csv
import json
import re
from collections import Counter
from pathlib import Path


PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
CLS_TOKEN = "[CLS]"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN]

TOKEN_PATTERN = re.compile(
    r"\w+(?:['’]\w+)*|[^\w\s]",
    flags=re.UNICODE,
)


class CustomTokenizer:
    def __init__(self, vocab=None, max_length=256):
        self.max_length = max_length
        self.vocab = vocab or {}

        self.pad_id = self.vocab.get(PAD_TOKEN, 0)
        self.unk_id = self.vocab.get(UNK_TOKEN, 1)
        self.cls_id = self.vocab.get(CLS_TOKEN, 2)

    @staticmethod
    def split_text(text):
        return TOKEN_PATTERN.findall(text.lower())

    @classmethod
    def build_from_csv(
        cls,
        csv_path,
        vocab_size=16000,
        min_frequency=2,
        max_length=256,
    ):
        csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(f"Training CSV not found: {csv_path}")

        counter = Counter()

        with csv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            if "text" not in (reader.fieldnames or []):
                raise ValueError("CSV must contain a 'text' column.")

            for row in reader:
                counter.update(cls.split_text(row["text"]))

        vocab = {
            token: index
            for index, token in enumerate(SPECIAL_TOKENS)
        }

        available_slots = max(0, vocab_size - len(vocab))

        frequent_tokens = [
            (token, count)
            for token, count in counter.items()
            if count >= min_frequency and token not in vocab
        ]

        frequent_tokens.sort(key=lambda item: (-item[1], item[0]))

        for token, _ in frequent_tokens[:available_slots]:
            vocab[token] = len(vocab)

        tokenizer = cls(vocab=vocab, max_length=max_length)

        print(f"Vocabulary size: {len(vocab):,}")
        print(f"Unique tokens observed: {len(counter):,}")
        print(f"Maximum sequence length: {max_length}")
        print(f"Padding ID: {tokenizer.pad_id}")
        print(f"Unknown-token ID: {tokenizer.unk_id}")
        print(f"Classification-token ID: {tokenizer.cls_id}")

        return tokenizer

    
    @classmethod
    def build_from_jsonl(
        cls,
        jsonl_path,
        vocab_size=16000,
        min_frequency=2,
        max_length=256,
    ):
        jsonl_path = Path(jsonl_path)

        if not jsonl_path.exists():
            raise FileNotFoundError(
                f"Training JSONL not found: {jsonl_path}"
            )

        counter = Counter()

        with jsonl_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                record = json.loads(line)
                text = record.get("text")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Empty text at {jsonl_path}:{line_number}"
                    )

                counter.update(cls.split_text(text))

        vocab = {
            token: index
            for index, token in enumerate(SPECIAL_TOKENS)
        }

        available_slots = max(0, vocab_size - len(vocab))

        frequent_tokens = [
            (token, count)
            for token, count in counter.items()
            if count >= min_frequency and token not in vocab
        ]

        frequent_tokens.sort(key=lambda item: (-item[1], item[0]))

        for token, _ in frequent_tokens[:available_slots]:
            vocab[token] = len(vocab)

        tokenizer = cls(vocab=vocab, max_length=max_length)

        print(f"Vocabulary size: {len(vocab):,}")
        print(f"Unique tokens observed: {len(counter):,}")
        print(f"Maximum sequence length: {max_length}")

        return tokenizer


    def encode(self, text):
        tokens = self.split_text(text)
        token_ids = [self.cls_id]

        token_ids.extend(
            self.vocab.get(token, self.unk_id)
            for token in tokens[: self.max_length - 1]
        )

        token_ids = token_ids[: self.max_length]
        attention_mask = [1] * len(token_ids)

        padding_needed = self.max_length - len(token_ids)
        token_ids.extend([self.pad_id] * padding_needed)
        attention_mask.extend([0] * padding_needed)

        return {
            "input_ids": token_ids,
            "attention_mask": attention_mask,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "vocab": self.vocab,
                    "max_length": self.max_length,
                },
                file,
                ensure_ascii=False,
            )

        print(f"Tokenizer saved to: {path}")

    @classmethod
    def load(cls, path):
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        return cls(
            vocab=data["vocab"],
            max_length=data["max_length"],
        )
