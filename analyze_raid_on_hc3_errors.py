
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer

ROOT = Path(__file__).resolve().parent
TEST_PATH = ROOT / "data" / "text" / "processed" / "test.csv"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(TEST_PATH).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    tokenizer = CustomTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location=device, weights_only=True
    )
    model = CustomTextTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = []
    unknown_rates = []
    token_lengths = []

    with torch.inference_mode():
        for start in range(0, len(df), 32):
            batch = df["text"].iloc[start:start + 32].tolist()
            encoded = [tokenizer.encode(text) for text in batch]

            ids = torch.tensor(
                [item["input_ids"] for item in encoded],
                dtype=torch.long,
                device=device,
            )
            masks = torch.tensor(
                [item["attention_mask"] for item in encoded],
                dtype=torch.long,
                device=device,
            )

            logits = model(ids, masks)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

            for item in encoded:
                active = [
                    token_id
                    for token_id, mask in zip(
                        item["input_ids"], item["attention_mask"]
                    )
                    if mask and token_id != tokenizer.cls_id
                ]
                token_lengths.append(len(active))
                unknown_rates.append(
                    sum(token_id == tokenizer.unk_id for token_id in active)
                    / max(len(active), 1)
                )

    df["prediction"] = predictions
    df["words"] = df["text"].str.split().str.len()
    df["tokens"] = token_lengths
    df["unknown_rate"] = unknown_rates
    df["correct"] = df["label"] == df["prediction"]

    bins = [0, 50, 100, 200, 500, float("inf")]
    names = ["1-50", "51-100", "101-200", "201-500", "501+"]
    df["word_range"] = pd.cut(
        df["words"], bins=bins, labels=names, include_lowest=True
    )

    print("\nACCURACY BY ANSWER LENGTH")
    print("=" * 65)
    print(
        df.groupby("word_range", observed=False)
        .agg(
            examples=("correct", "size"),
            accuracy=("correct", "mean"),
            avg_tokens=("tokens", "mean"),
            avg_unknown_rate=("unknown_rate", "mean"),
        )
        .to_string(float_format=lambda x: f"{x:.4f}")
    )

    print("\nACCURACY BY TRUE CLASS")
    print("=" * 65)
    print(
        df.groupby("label")
        .agg(
            examples=("correct", "size"),
            accuracy=("correct", "mean"),
            avg_words=("words", "mean"),
            avg_tokens=("tokens", "mean"),
            avg_unknown_rate=("unknown_rate", "mean"),
        )
        .to_string(float_format=lambda x: f"{x:.4f}")
    )

    print("\nOVERALL")
    print(f"Accuracy: {accuracy_score(df['label'], df['prediction']):.2%}")
    print(f"Mean words: {df['words'].mean():.1f}")
    print(f"Mean tokens before truncation/padding: {df['tokens'].mean():.1f}")
    print(f"Mean unknown-token rate: {df['unknown_rate'].mean():.2%}")

    output = ROOT / "logs" / "raid_on_hc3_error_analysis.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"\nPer-example analysis saved: {output}")


if __name__ == "__main__":
    main()
