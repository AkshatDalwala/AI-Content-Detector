
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parent
TEST_FILE = ROOT / "data" / "raid" / "processed" / "raid_test.jsonl"
VOCAB_FILE = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_FILE = ROOT / "checkpoints" / "best_raid_text_transformer.pth"
REPORT_FILE = ROOT / "logs" / "raid_text_test_report.txt"
METRICS_FILE = ROOT / "logs" / "raid_text_test_metrics.csv"

BATCH_SIZE = 32
LABEL_NAMES = ["Human", "AI-generated"]


class RAIDTestDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.records = []

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                record = json.loads(line)
                text = record.get("text", "")
                label = record.get("label")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Empty text at line {line_number}")
                if label not in (0, 1):
                    raise ValueError(f"Invalid label at line {line_number}")

                encoded = tokenizer.encode(text)
                self.records.append(
                    (
                        encoded["input_ids"],
                        encoded["attention_mask"],
                        int(label),
                    )
                )

        print(f"Test examples loaded: {len(self.records):,}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        ids, mask, label = self.records[index]
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def main():
    for path in (TEST_FILE, VOCAB_FILE, CHECKPOINT_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")

    tokenizer = CustomTokenizer.load(VOCAB_FILE)
    dataset = RAIDTestDataset(TEST_FILE, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["model_config"]
    model = CustomTextTransformer(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(
        all_labels, all_predictions, zero_division=0
    )
    recall = recall_score(
        all_labels, all_predictions, zero_division=0
    )
    f1 = f1_score(all_labels, all_predictions, zero_division=0)
    matrix = confusion_matrix(all_labels, all_predictions, labels=[0, 1])
    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )
    average_loss = total_loss / len(dataset)

    print("\nRAID TEST RESULTS")
    print("=" * 45)
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation accuracy: {checkpoint['val_accuracy'] * 100:.2f}%")
    print(f"Test examples: {len(dataset):,}")
    print(f"Test loss: {average_loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"AI precision: {precision * 100:.2f}%")
    print(f"AI recall: {recall * 100:.2f}%")
    print(f"AI F1-score: {f1 * 100:.2f}%")
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print("Class order: Human, AI-generated")
    print(matrix)
    print("\nClassification report:")
    print(report)

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        f"Checkpoint epoch: {checkpoint['epoch']}\n"
        f"Best validation accuracy: {checkpoint['val_accuracy'] * 100:.2f}%\n"
        f"Test examples: {len(dataset)}\n"
        f"Test loss: {average_loss:.6f}\n"
        f"Test accuracy: {accuracy:.6f}\n"
        f"AI precision: {precision:.6f}\n"
        f"AI recall: {recall:.6f}\n"
        f"AI F1-score: {f1:.6f}\n\n"
        f"Confusion matrix:\n{matrix}\n\n"
        f"Classification report:\n{report}",
        encoding="utf-8",
    )

    with METRICS_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "test_loss",
                "accuracy",
                "ai_precision",
                "ai_recall",
                "ai_f1",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "test_loss": average_loss,
            "accuracy": accuracy,
            "ai_precision": precision,
            "ai_recall": recall,
            "ai_f1": f1,
        })

    print(f"\nReport saved: {REPORT_FILE}")
    print(f"Metrics saved: {METRICS_FILE}")


if __name__ == "__main__":
    main()
