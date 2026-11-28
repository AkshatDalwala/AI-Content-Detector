
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, log_loss

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parent
TEST_PATH = ROOT / "data" / "raid" / "processed" / "raid_test.jsonl"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"
CALIBRATION_PATH = ROOT / "checkpoints" / "raid_temperature.json"


def load_records(path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                text = row.get("text")
                label = row.get("label")

                if isinstance(text, str) and label in (0, 1):
                    records.append((text, int(label)))

    if not records:
        raise ValueError(f"No valid records found in {path}")

    return records


def calculate_ece(probabilities, labels, bins=15):
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == labels).astype(float)
    ece = 0.0

    edges = np.linspace(0.0, 1.0, bins + 1)

    for index in range(bins):
        if index == bins - 1:
            mask = (confidence >= edges[index]) & (
                confidence <= edges[index + 1]
            )
        else:
            mask = (confidence >= edges[index]) & (
                confidence < edges[index + 1]
            )

        if mask.any():
            bin_accuracy = correct[mask].mean()
            bin_confidence = confidence[mask].mean()
            ece += mask.mean() * abs(bin_accuracy - bin_confidence)

    return float(ece)


def calculate_metrics(probabilities, labels):
    predictions = probabilities.argmax(axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "log_loss": log_loss(labels, probabilities, labels=[0, 1]),
        "brier": np.mean(
            np.sum(
                (probabilities - np.eye(2)[labels]) ** 2,
                axis=1,
            )
        ),
        "ece": calculate_ece(probabilities, labels),
        "human_predictions": int((predictions == 0).sum()),
        "ai_predictions": int((predictions == 1).sum()),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
    }


def main():
    required = [
        TEST_PATH,
        VOCAB_PATH,
        CHECKPOINT_PATH,
        CALIBRATION_PATH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    records = load_records(TEST_PATH)
    labels = np.array([label for _, label in records], dtype=np.int64)

    print(f"Test examples: {len(records):,}")
    print("Loading tokenizer and model...")

    tokenizer = CustomTokenizer.load(VOCAB_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model = CustomTextTransformer(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    calibration = json.loads(
        CALIBRATION_PATH.read_text(encoding="utf-8")
    )
    temperature = float(calibration["temperature"])

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    all_logits = []
    batch_size = 32

    print("Evaluating held-out test data...")

    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]

            encoded = [
                tokenizer.encode(text)
                for text, _ in batch
            ]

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

            completed = min(start + len(batch), len(records))
            print(
                f"\rProcessed {completed:,}/{len(records):,}",
                end="",
                flush=True,
            )

    print()

    logits = torch.cat(all_logits, dim=0)

    original_probabilities = F.softmax(
        logits, dim=1
    ).numpy()

    calibrated_probabilities = F.softmax(
        logits / temperature, dim=1
    ).numpy()

    original = calculate_metrics(original_probabilities, labels)
    calibrated = calculate_metrics(calibrated_probabilities, labels)

    print("\n" + "=" * 60)
    print("RAID HELD-OUT TEST CALIBRATION REPORT")
    print("=" * 60)
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Temperature: {temperature:.6f}")
    print("\nMetric                  Before       After")
    print("-" * 45)

    metric_rows = [
        ("Accuracy", "accuracy"),
        ("Cross-entropy loss", "log_loss"),
        ("Brier score", "brier"),
        ("ECE (15 bins)", "ece"),
        ("Mean confidence", "mean_confidence"),
    ]

    for label, key in metric_rows:
        print(
            f"{label:<23} "
            f"{original[key]:>10.4f} "
            f"{calibrated[key]:>11.4f}"
        )

    print("\nPrediction counts")
    print(
        f"Before: Human={original['human_predictions']:,}, "
        f"AI={original['ai_predictions']:,}"
    )
    print(
        f"After:  Human={calibrated['human_predictions']:,}, "
        f"AI={calibrated['ai_predictions']:,}"
    )

    output = {
        "test_examples": len(records),
        "temperature": temperature,
        "before_calibration": original,
        "after_calibration": calibrated,
        "note": (
            "Temperature was fitted on validation data. "
            "These test results are evaluation only."
        ),
    }

    output_path = ROOT / "logs" / "raid_calibration_test_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()

