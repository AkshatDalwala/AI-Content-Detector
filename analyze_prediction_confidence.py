
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parent

RAID_CSV = ROOT / "logs" / "raid_test_predictions.csv"
HC3_CSV = ROOT / "logs" / "raid_on_hc3_error_analysis.csv"

HC3_TEST = ROOT / "data" / "text" / "processed" / "test.csv"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"

OUTPUT_CSV = ROOT / "logs" / "prediction_confidence_analysis.csv"

BATCH_SIZE = 32


def load_hc3_confidence():
    """Calculate confidence using the existing RAID model on HC3."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(HC3_TEST)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    tokenizer = CustomTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model = CustomTextTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    confidence_values = []
    predictions = []

    with torch.inference_mode():
        for start in range(0, len(df), BATCH_SIZE):
            batch_texts = df["text"].iloc[start:start + BATCH_SIZE].tolist()
            encoded = [tokenizer.encode(text) for text in batch_texts]

            input_ids = torch.tensor(
                [item["input_ids"] for item in encoded],
                dtype=torch.long,
                device=device,
            )
            masks = torch.tensor(
                [item["attention_mask"] for item in encoded],
                dtype=torch.long,
                device=device,
            )

            probabilities = F.softmax(model(input_ids, masks), dim=1)
            confidence, predicted = probabilities.max(dim=1)

            confidence_values.extend(confidence.cpu().tolist())
            predictions.extend(predicted.cpu().tolist())

            print(
                f"\rHC3 processed {min(start + len(batch_texts), len(df)):,}"
                f"/{len(df):,}",
                end="",
                flush=True,
            )

    print()

    df["prediction"] = predictions
    df["confidence"] = confidence_values
    df["correct"] = df["label"] == df["prediction"]
    df["dataset"] = "HC3"
    return df[["dataset", "label", "prediction", "confidence", "correct", "text"]]


def main():
    if not RAID_CSV.exists():
        raise FileNotFoundError(f"Missing RAID predictions: {RAID_CSV}")

    if not HC3_CSV.exists():
        raise FileNotFoundError(f"Missing HC3 analysis: {HC3_CSV}")

    raid = pd.read_csv(RAID_CSV)
    required = {"label", "prediction", "confidence", "correct", "text"}
    missing = required - set(raid.columns)
    if missing:
        raise ValueError(f"RAID CSV missing columns: {sorted(missing)}")

    raid["dataset"] = "RAID"
    raid = raid[
        ["dataset", "label", "prediction", "confidence", "correct", "text"]
    ].copy()

    print("Calculating HC3 confidence with the existing RAID model...")
    hc3 = load_hc3_confidence()

    combined = pd.concat([raid, hc3], ignore_index=True)
    combined["confidence"] = combined["confidence"].astype(float)
    combined["correct"] = combined["correct"].astype(bool)

    print("\nCONFIDENCE ANALYSIS")
    print("=" * 78)

    for dataset_name, part in combined.groupby("dataset", sort=False):
        print(f"\n{dataset_name} — {len(part):,} examples")

        for status, group in part.groupby("correct", sort=False):
            label = "Correct" if status else "Incorrect"
            if group.empty:
                continue

            print(
                f"{label:<12}: n={len(group):,}, "
                f"mean confidence={group['confidence'].mean():.2%}, "
                f"median={group['confidence'].median():.2%}"
            )

        wrong = part[~part["correct"]]
        for threshold in (0.80, 0.90, 0.95, 0.99):
            count = int((wrong["confidence"] >= threshold).sum())
            print(
                f"Incorrect predictions with confidence >= {threshold:.0%}: "
                f"{count:,}/{len(wrong):,}"
            )

    # Save per-example confidence and correctness for future analysis.
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"\nSaved per-example results: {OUTPUT_CSV}")
    print(
        "\nNote: confidence is the model's softmax probability, "
        "not a guarantee that a prediction is correct."
    )


if __name__ == "__main__":
    main()
