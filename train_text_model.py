
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from src.text_detector.tokenizer import CustomTokenizer
from src.text_detector.model import CustomTextTransformer


TRAIN_FILE = Path("data/text/processed/train.csv")
VAL_FILE = Path("data/text/processed/val.csv")
VOCAB_FILE = Path("models/text_vocab.json")
CHECKPOINT_FILE = Path("checkpoints/best_text_transformer.pth")
HISTORY_FILE = Path("logs/text_training_history.csv")

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
PATIENCE = 3
SEED = 42


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, csv_path, tokenizer):
        self.examples = []
        self.tokenizer = tokenizer

        with csv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                text = row["text"].strip()
                label = int(row["label"])

                if text and label in (0, 1):
                    self.examples.append((text, label))

        if not self.examples:
            raise ValueError(f"No valid examples found in {csv_path}")

        print(f"Loaded {len(self.examples):,} examples from {csv_path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        text, label = self.examples[index]
        encoded = self.tokenizer.encode(text)

        return (
            torch.tensor(encoded["input_ids"], dtype=torch.long),
            torch.tensor(encoded["attention_mask"], dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def run_epoch(model, loader, criterion, optimizer, scaler, device, training):
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    context = torch.enable_grad if training else torch.no_grad

    with context():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size

    return (
        total_loss / total_examples,
        total_correct / total_examples,
    )


def main():
    set_seed(SEED)

    for path in (TRAIN_FILE, VAL_FILE, VOCAB_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Training device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = CustomTokenizer.load(VOCAB_FILE)

    train_dataset = TextDataset(TRAIN_FILE, tokenizer)
    val_dataset = TextDataset(VAL_FILE, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = CustomTextTransformer(
        vocab_size=len(tokenizer.vocab),
        max_length=tokenizer.max_length,
        pad_id=tokenizer.pad_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
    )

    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    with HISTORY_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
        ])

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_accuracy = run_epoch(
                model, train_loader, criterion, optimizer,
                scaler, device, training=True,
            )

            val_loss, val_accuracy = run_epoch(
                model, val_loader, criterion, optimizer,
                scaler, device, training=False,
            )

            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{train_accuracy:.6f}",
                f"{val_loss:.6f}",
                f"{val_accuracy:.6f}",
            ])
            file.flush()

            print(
                f"\nEpoch {epoch}/{EPOCHS}"
                f"\nTrain loss: {train_loss:.4f}"
                f" | Train accuracy: {train_accuracy * 100:.2f}%"
                f"\nVal loss:   {val_loss:.4f}"
                f" | Val accuracy:   {val_accuracy * 100:.2f}%"
            )

            improved = (
                val_accuracy > best_val_accuracy
                or (
                    val_accuracy == best_val_accuracy
                    and val_loss < best_val_loss
                )
            )

            if improved:
                best_val_accuracy = val_accuracy
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "vocab_size": len(tokenizer.vocab),
                        "max_length": tokenizer.max_length,
                        "pad_id": tokenizer.pad_id,
                        "epoch": epoch,
                        "val_accuracy": val_accuracy,
                        "val_loss": val_loss,
                        "seed": SEED,
                    },
                    CHECKPOINT_FILE,
                )
                print(f"Saved best checkpoint: {CHECKPOINT_FILE}")
            else:
                epochs_without_improvement += 1
                print(
                    "No improvement: "
                    f"{epochs_without_improvement}/{PATIENCE}"
                )

            if epochs_without_improvement >= PATIENCE:
                print("\nEarly stopping triggered.")
                break

    print("\nTraining completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {CHECKPOINT_FILE}")
    print(f"Training history: {HISTORY_FILE}")


if __name__ == "__main__":
    main()
