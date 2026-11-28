
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parent
TEST_PATH = ROOT / "data" / "text" / "processed" / "test.csv"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"
OUTPUT_PATH = ROOT / "logs" / "raid_hc3_threshold_comparison.csv"

BATCH_SIZE = 32
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def main():
    for path in [TEST_PATH, VOCAB_PATH, CHECKPOINT_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(TEST_PATH).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    labels = df["label"].to_numpy(dtype=np.int64)
    texts = df["text"].tolist()

    tokenizer = CustomTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model = CustomTextTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    probabilities = []

    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            encoded = [tokenizer.encode(text) for text in batch]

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

            logits = model(input_ids, masks)
            probabilities.extend(
                torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist()
            )

    probabilities = np.asarray(probabilities)
    results = []

    print("RAID MODEL — HC3 THRESHOLD COMPARISON")
    print("Exploratory analysis; not for final threshold selection.")
    print("-" * 105)
    print(
        f"{'Threshold':>10} {'Accuracy':>10} {'Macro-F1':>10} "
        f"{'AI precision':>13} {'AI recall':>10} "
        f"{'Human recall':>13} {'False AI rate':>14}"
    )

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)

        human_mask = labels == 0
        ai_mask = labels == 1

        accuracy = accuracy_score(labels, predictions)
        macro_f1 = f1_score(
            labels, predictions, average="macro", zero_division=0
        )
        ai_precision = precision_score(
            labels, predictions, pos_label=1, zero_division=0
        )
        ai_recall = recall_score(
            labels, predictions, pos_label=1, zero_division=0
        )
        human_recall = recall_score(
            labels, predictions, pos_label=0, zero_division=0
        )
        false_ai_rate = (
            (predictions[human_mask] == 1).mean()
            if human_mask.any() else float("nan")
        )

        print(
            f"{threshold:>10.2f} {accuracy:>9.2%} {macro_f1:>10.4f} "
            f"{ai_precision:>12.2%} {ai_recall:>9.2%} "
            f"{human_recall:>12.2%} {false_ai_rate:>13.2%}"
        )

        results.append({
            "threshold": threshold,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "ai_precision": ai_precision,
            "ai_recall": ai_recall,
            "human_recall": human_recall,
            "false_ai_rate": false_ai_rate,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
