
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer

ROOT = Path(__file__).resolve().parent

TEST_PATH = ROOT / "data" / "raid" / "processed" / "raid_test.jsonl"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"

BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    records = []

    with TEST_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)
            text = row.get("text")
            label = row.get("label")

            if isinstance(text, str) and label in (0, 1):
                records.append({
                    "text": text,
                    "label": int(label),
                    "words": len(text.split()),
                })

    return pd.DataFrame(records)


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer.encode(self.texts[index])

        return (
            torch.tensor(encoded["input_ids"], dtype=torch.long),
            torch.tensor(encoded["attention_mask"], dtype=torch.long),
        )


def main():
    for path in (TEST_PATH, VOCAB_PATH, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print(f"Device: {DEVICE}")

    df = load_data()
    if df.empty:
        raise ValueError(f"No valid test records found: {TEST_PATH}")

    tokenizer = CustomTokenizer.load(VOCAB_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = CustomTextTransformer(
        vocab_size=len(tokenizer.vocab),
        max_length=tokenizer.max_length,
        pad_id=tokenizer.pad_id,
    ).to(DEVICE)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    predictions = []
    dataset = TextDataset(
        df["text"].tolist(),
        df["label"].tolist(),
        tokenizer,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    with torch.no_grad():
        for input_ids, attention_mask in loader:
            logits = model(
                input_ids.to(DEVICE),
                attention_mask.to(DEVICE),
            )
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    df["prediction"] = predictions

    groups = [
        ("1-50 words", 1, 50),
        ("51-100 words", 51, 100),
        ("101-200 words", 101, 200),
        ("201-500 words", 201, 500),
        ("501+ words", 501, float("inf")),
    ]

    print("\nRAID TEST: ACCURACY BY TEXT LENGTH")
    print("=" * 82)
    print(
        f"{'Length group':<18}{'N':>7}{'Accuracy':>12}"
        f"{'Macro-F1':>12}{'Human recall':>15}{'AI recall':>12}"
    )

    results = []

    for name, lower, upper in groups:
        subset = df[
            (df["words"] >= lower) & (df["words"] <= upper)
        ]

        if subset.empty:
            continue

        accuracy = accuracy_score(subset["label"], subset["prediction"])
        macro_f1 = f1_score(
            subset["label"],
            subset["prediction"],
            average="macro",
            zero_division=0,
        )

        human = subset[subset["label"] == 0]
        ai = subset[subset["label"] == 1]

        human_recall = (
            (human["prediction"] == 0).mean()
            if not human.empty else float("nan")
        )
        ai_recall = (
            (ai["prediction"] == 1).mean()
            if not ai.empty else float("nan")
        )

        print(
            f"{name:<18}{len(subset):>7,}{accuracy:>11.2%}"
            f"{macro_f1:>12.4f}{human_recall:>14.2%}"
            f"{ai_recall:>12.2%}"
        )

        results.append({
            "length_group": name,
            "count": len(subset),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "human_recall": human_recall,
            "ai_recall": ai_recall,
        })

    output_path = ROOT / "logs" / "raid_length_group_evaluation.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False)

    print(f"\nCheckpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Test examples: {len(df):,}")
    print(f"Overall test accuracy: {accuracy_score(df['label'], df['prediction']):.2%}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
