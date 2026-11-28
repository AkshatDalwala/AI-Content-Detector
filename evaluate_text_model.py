
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.text_detector.tokenizer import CustomTokenizer
from src.text_detector.model import CustomTextTransformer


TEST_FILE = Path("data/text/processed/test.csv")
VOCAB_FILE = Path("models/text_vocab.json")
CHECKPOINT_FILE = Path("checkpoints/best_text_transformer.pth")
REPORT_FILE = Path("logs/text_test_report.txt")
METRICS_FILE = Path("logs/text_test_metrics.csv")

BATCH_SIZE = 16


def main():
    for path in (TEST_FILE, VOCAB_FILE, CHECKPOINT_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Evaluation device: {device}")

    tokenizer = CustomTokenizer.load(VOCAB_FILE)

    # Load the untouched test split.
    test_texts = []
    test_labels = []

    with TEST_FILE.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            text = row["text"].strip()
            label = int(row["label"])

            if text and label in (0, 1):
                test_texts.append(text)
                test_labels.append(label)

    if not test_texts:
        raise ValueError("No valid test examples found.")

    class TestDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(test_texts)

        def __getitem__(self, index):
            encoded = tokenizer.encode(test_texts[index])
            return (
                torch.tensor(encoded["input_ids"], dtype=torch.long),
                torch.tensor(encoded["attention_mask"], dtype=torch.long),
                torch.tensor(test_labels[index], dtype=torch.long),
            )

    test_loader = DataLoader(
        TestDataset(),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=True,
    )

    if checkpoint["vocab_size"] != len(tokenizer.vocab):
        raise ValueError("Checkpoint vocabulary size does not match tokenizer.")

    if checkpoint["max_length"] != tokenizer.max_length:
        raise ValueError("Checkpoint sequence length does not match tokenizer.")

    model = CustomTextTransformer(
        vocab_size=len(tokenizer.vocab),
        max_length=tokenizer.max_length,
        pad_id=tokenizer.pad_id,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for input_ids, attention_mask, labels in test_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(input_ids, attention_mask)

            predictions = logits.argmax(dim=1).cpu().tolist()

            all_predictions.extend(predictions)
            all_labels.extend(labels.tolist())

    class_names = ["Human", "AI-generated"]
    accuracy = accuracy_score(all_labels, all_predictions)

    matrix = confusion_matrix(
        all_labels, all_predictions, labels=[0, 1]
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=[0, 1],
        zero_division=0,
    )

    print(f"\nCheckpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation accuracy: {checkpoint['val_accuracy'] * 100:.2f}%")
    print(f"Test examples: {len(all_labels):,}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print("Class order: ['Human', 'AI-generated']")
    print(matrix)

    print("\nClassification report:")
    print(report)

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        file.write(f"Checkpoint epoch: {checkpoint['epoch']}\n")
        file.write(
            f"Best validation accuracy: "
            f"{checkpoint['val_accuracy'] * 100:.2f}%\n"
        )
        file.write(f"Test examples: {len(all_labels):,}\n")
        file.write(f"Test accuracy: {accuracy * 100:.2f}%\n\n")
        file.write("Class order: ['Human', 'AI-generated']\n")
        file.write(f"Confusion matrix:\n{matrix}\n\n")
        file.write(report)

    with METRICS_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "class", "precision", "recall", "f1_score", "support"
        ])

        for i, name in enumerate(class_names):
            writer.writerow([
                name,
                f"{precision[i]:.6f}",
                f"{recall[i]:.6f}",
                f"{f1[i]:.6f}",
                int(support[i]),
            ])

    print("\nSaved reports:")
    print(REPORT_FILE)
    print(METRICS_FILE)


if __name__ == "__main__":
    main()
