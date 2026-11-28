import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parent
TEST_PATH = ROOT / "data" / "raid" / "processed" / "raid_test.jsonl"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"
CALIBRATION_PATH = ROOT / "checkpoints" / "raid_temperature.json"
PREDICTIONS_PATH = ROOT / "logs" / "raid_test_predictions.csv"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CustomTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )
    temperature = json.loads(
        CALIBRATION_PATH.read_text(encoding="utf-8")
    )["temperature"]

    model = CustomTextTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records = []
    with TEST_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("text"), str) and row.get("label") in (0, 1):
                records.append(row)

    results = []
    batch_size = 32

    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            encoded = [tokenizer.encode(row["text"]) for row in batch]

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

            probabilities = F.softmax(
                model(input_ids, masks) / temperature,
                dim=1,
            ).cpu().numpy()

            for row, probs in zip(batch, probabilities):
                text = row["text"]
                tokens = tokenizer.split_text(text)
                true_label = int(row["label"])
                predicted = int(np.argmax(probs))

                results.append({
                    "true": true_label,
                    "predicted": predicted,
                    "confidence": float(probs[predicted]),
                    "words": len(text.split()),
                    "tokens": len(tokens),
                    "domain": row.get("domain", "unknown"),
                    "text": text,
                })

    # Export every test prediction for later analysis.
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    prediction_df = __import__("pandas").DataFrame([
        {
            "text": r["text"],
            "label": r["true"],
            "prediction": r["predicted"],
            "confidence": r["confidence"],
            "words": r["words"],
            "tokens": r["tokens"],
            "domain": r["domain"],
            "correct": r["true"] == r["predicted"],
        }
        for r in results
    ])

    prediction_df.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8")

    print(f"Full predictions saved: {PREDICTIONS_PATH}")

    y_true = [r["true"] for r in results]
    y_pred = [r["predicted"] for r in results]

    print("\nRAID ERROR AUDIT")
    print("=" * 60)
    print(f"Test records: {len(results):,}")
    print("Labels: 0 = Human, 1 = AI-generated")
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print("\nAccuracy by word-count range:")
    ranges = [
        ("1-50", 1, 50),
        ("51-100", 51, 100),
        ("101-200", 101, 200),
        ("201-500", 201, 500),
        ("501+", 501, float("inf")),
    ]

    for name, low, high in ranges:
        group = [
            r for r in results
            if low <= r["words"] <= high
        ]
        if group:
            accuracy = np.mean([
                r["true"] == r["predicted"] for r in group
            ])
            human_ai_rate = np.mean([
                r["predicted"] == 1 and r["true"] == 0
                for r in group
            ])
            print(
                f"{name:>9} words: n={len(group):4d}, "
                f"accuracy={accuracy:.3%}, "
                f"human falsely flagged AI={human_ai_rate:.3%}"
            )

    print("\nAccuracy by domain:")
    domains = defaultdict(list)
    for row in results:
        domains[str(row["domain"])].append(row)

    for domain, group in sorted(
        domains.items(),
        key=lambda item: len(item[1]),
        reverse=True,
    ):
        accuracy = np.mean([
            r["true"] == r["predicted"] for r in group
        ])
        false_ai = [
            r for r in group
            if r["true"] == 0 and r["predicted"] == 1
        ]
        human_count = sum(r["true"] == 0 for r in group)
        false_ai_rate = len(false_ai) / human_count if human_count else 0.0

        print(
            f"{domain:>12}: n={len(group):4d}, "
            f"accuracy={accuracy:.3%}, "
            f"human false-AI rate={false_ai_rate:.3%}"
        )

    mistakes = [
        r for r in results
        if r["true"] != r["predicted"]
    ]

    print("\nExamples of misclassified records:")
    for row in mistakes[:8]:
        true_name = "Human" if row["true"] == 0 else "AI"
        pred_name = "Human" if row["predicted"] == 0 else "AI"
        print("-" * 60)
        print(
            f"True={true_name}, Predicted={pred_name}, "
            f"Confidence={row['confidence']:.2%}, "
            f"Words={row['words']}, Domain={row['domain']}"
        )
        print(row["text"][:450].replace("\n", " "))

    output_path = ROOT / "logs" / "raid_error_audit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "test_records": len(results),
                "confusion_matrix": confusion_matrix(
                    y_true, y_pred, labels=[0, 1]
                ).tolist(),
                "mistakes": [
                    {
                        **row,
                        "true_label": (
                            "Human" if row["true"] == 0 else "AI"
                        ),
                        "predicted_label": (
                            "Human" if row["predicted"] == 0 else "AI"
                        ),
                    }
                    for row in mistakes
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"\nFull error report saved to: {output_path}")


if __name__ == "__main__":
    main()
