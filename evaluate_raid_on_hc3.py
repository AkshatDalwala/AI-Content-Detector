
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parent

TEST_PATH = ROOT / "data" / "text" / "processed" / "test.csv"
VOCAB_PATH = ROOT / "models" / "raid_controlled_text_vocab.json"
CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "best_raid_controlled_text_transformer.pth"
)

OUTPUT_JSON = ROOT / "logs" / "raid_controlled_on_hc3_report.json"
OUTPUT_TXT = ROOT / "logs" / "raid_controlled_on_hc3_report.txt"

BATCH_SIZE = 32


def main():
    required_paths = [TEST_PATH, VOCAB_PATH, CHECKPOINT_PATH]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv(TEST_PATH)

    required_columns = {"text", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Expected columns {required_columns}; found {set(df.columns)}"
        )

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid HC3 test examples found.")

    texts = df["text"].tolist()
    labels = df["label"].to_numpy(dtype=np.int64)

    print(f"HC3 test examples: {len(df):,}")
    print(f"Human examples: {(labels == 0).sum():,}")
    print(f"AI examples: {(labels == 1).sum():,}")
    print("Loading RAID tokenizer and checkpoint...")

    tokenizer = CustomTokenizer.load(VOCAB_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model = CustomTextTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_logits = []

    print("Evaluating HC3 examples without retraining...")

    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start:start + BATCH_SIZE]
            encoded = [tokenizer.encode(text) for text in batch_texts]

            input_ids = torch.tensor(
                [item["input_ids"] for item in encoded],
                dtype=torch.long,
                device=device,
            )
            attention_mask = torch.tensor(
                [item["attention_mask"] for item in encoded],
                dtype=torch.long,
                device=device,
            )

            logits = model(input_ids, attention_mask)
            all_logits.append(logits.cpu())

            completed = min(start + len(batch_texts), len(texts))
            print(
                f"\rProcessed {completed:,}/{len(texts):,}",
                end="",
                flush=True,
            )

    print()

    logits = torch.cat(all_logits, dim=0)
    predictions = logits.argmax(dim=1).numpy()

    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Human", "AI-generated"],
        output_dict=True,
        zero_division=0,
    )

    # Unknown-token rate helps identify tokenizer mismatch.
    total_tokens = 0
    unknown_tokens = 0

    for text in texts:
        encoded = tokenizer.encode(text)
        ids = encoded["input_ids"]
        mask = encoded["attention_mask"]

        valid_ids = [
            token_id
            for token_id, active in zip(ids, mask)
            if active and token_id != 2  # Exclude [CLS]
        ]

        total_tokens += len(valid_ids)
        unknown_tokens += sum(token_id == 1 for token_id in valid_ids)

    unknown_rate = (
        unknown_tokens / total_tokens if total_tokens else 0.0
    )

    results = {
        "evaluation": "Formatting-controlled RAID model evaluated on HC3 test set",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "test_examples": len(df),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "confusion_matrix": matrix.tolist(),
        "class_order": ["Human", "AI-generated"],
        "classification_report": report,
        "unknown_token_rate": float(unknown_rate),
        "note": (
            "No retraining or HC3-specific calibration was performed. "
            "This measures cross-dataset generalization."
        ),
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "=" * 60,
        "CONTROLLED RAID MODEL — HC3 CROSS-DATASET EVALUATION",
        "=" * 60,
        f"Checkpoint epoch: {checkpoint['epoch']}",
        f"HC3 test examples: {len(df):,}",
        f"Accuracy: {accuracy * 100:.2f}%",
        f"Macro F1: {macro_f1 * 100:.2f}%",
        f"Unknown-token rate: {unknown_rate * 100:.2f}%",
        "",
        "Confusion matrix (rows=true, columns=predicted)",
        "Class order: Human, AI-generated",
        str(matrix),
        "",
        classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=["Human", "AI-generated"],
            zero_division=0,
        ),
        "No retraining or HC3-specific calibration was performed.",
    ]

    OUTPUT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nJSON report saved: {OUTPUT_JSON}")
    print(f"Text report saved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
