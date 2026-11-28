import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "raid" / "controlled"
VOCAB_PATH = PROJECT_DIR / "models" / "raid_controlled_text_vocab.json"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
LOG_DIR = PROJECT_DIR / "logs"

TRAIN_PATH = DATA_DIR / "raid_train.jsonl"
VAL_PATH = DATA_DIR / "raid_val.jsonl"
BEST_PATH = CHECKPOINT_DIR / "best_raid_controlled_text_transformer.pth"
HISTORY_PATH = LOG_DIR / "raid_controlled_text_training_history.csv"

SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05
MAX_GRAD_NORM = 1.0
NUM_WORKERS = 0

EARLY_STOPPING_PATIENCE = 3
LR_SCHEDULER_PATIENCE = 1
LR_MIN = 1e-6
MIN_DELTA = 0.001


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RAIDTextDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.records = []

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                record = json.loads(line)
                text = record.get("text")
                label = record.get("label")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Empty text at {path}:{line_number}"
                    )

                if label not in (0, 1):
                    raise ValueError(
                        f"Invalid label at {path}:{line_number}"
                    )

                encoded = tokenizer.encode(text)

                self.records.append(
                    (
                        encoded["input_ids"],
                        encoded["attention_mask"],
                        int(label),
                    )
                )

        if not self.records:
            raise ValueError(f"No records found in {path}")

        print(f"Loaded {len(self.records):,} examples from {path.name}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        input_ids, attention_mask, label = self.records[index]

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM,
                )

                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            total_examples += batch_size

    return (
        total_loss / max(total_examples, 1),
        total_correct / max(total_examples, 1),
    )


def main():
    set_seed(SEED)

    for path in (TRAIN_PATH, VAL_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )
            
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = CustomTokenizer.build_from_jsonl(
        TRAIN_PATH,
        vocab_size=16000,
        min_frequency=2,
        max_length=256,
    )

    tokenizer.save(VOCAB_PATH)

    train_dataset = RAIDTextDataset(TRAIN_PATH, tokenizer)
    val_dataset = RAIDTextDataset(VAL_PATH, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    model = CustomTextTransformer(
        vocab_size=len(tokenizer.vocab),
        max_length=tokenizer.max_length,
        pad_id=tokenizer.pad_id,
        num_classes=2,
    ).to(device)

    total_params = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print(f"Model parameters: {total_params:,}")
    print("All model weights are initialized from scratch.")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Maximum epochs: {EPOCHS}")
    print(f"Initial learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=LR_SCHEDULER_PATIENCE,
        min_lr=LR_MIN,
    )

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )

        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": current_lr,
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy * 100:.2f}% | "
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_accuracy * 100:.2f}% | "
            f"LR: {current_lr:.2e}"
        )

        improved = val_loss < best_val_loss - MIN_DELTA

        if improved:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_accuracy,
                    "val_loss": val_loss,
                    "model_config": {
                        "vocab_size": len(tokenizer.vocab),
                        "max_length": tokenizer.max_length,
                        "embedding_dim": 256,
                        "num_heads": 4,
                        "num_layers": 4,
                        "feedforward_dim": 1024,
                        "dropout": 0.2,
                        "num_classes": 2,
                        "pad_id": tokenizer.pad_id,
                    },
                    "seed": SEED,
                },
                BEST_PATH,
            )

            print(f"Saved best checkpoint: {BEST_PATH}")

        else:
            epochs_without_improvement += 1
            print(
                "No meaningful validation-loss improvement: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        with HISTORY_PATH.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(history[0].keys()),
            )
            writer.writeheader()
            writer.writerows(history)

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                "\nEarly stopping triggered. "
                "Validation loss stopped improving."
            )
            break

    print("\nRAID TRAINING COMPLETE")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Validation accuracy at best loss: "
          f"{best_val_accuracy * 100:.2f}%")
    print(f"Best checkpoint: {BEST_PATH}")
    print(f"Training history: {HISTORY_PATH}")


if __name__ == "__main__":
    main()