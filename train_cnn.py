
from pathlib import Path
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.image_detector.cnn import CustomImageCNN


# ---------------- Configuration ----------------

DATA_DIR = Path("data/cifake")
CHECKPOINT_DIR = Path("checkpoints")
LOG_DIR = Path("logs")

EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
PATIENCE = 3
SEED = 42

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- Reproducibility ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training device: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ---------------- Dataset ----------------

# CIFAKE images are 32x32 RGB images.
# Normalize each channel from [0, 1] to approximately [-1, 1].
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ),
])

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=transform,
)
val_dataset = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=transform,
)

# ImageFolder sorts class names alphabetically:
# FAKE = 0, REAL = 1.
print("Class mapping:", train_dataset.class_to_idx)

if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("Training and validation class mappings differ.")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,  # Safe default for Windows
    pin_memory=(device.type == "cuda"),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda"),
)

print(f"Training images: {len(train_dataset):,}")
print(f"Validation images: {len(val_dataset):,}")


# ---------------- Model ----------------

model = CustomImageCNN(num_classes=2).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4,
)

best_val_accuracy = 0.0
epochs_without_improvement = 0
history_path = LOG_DIR / "cnn_training_history.csv"

with history_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    ])


# ---------------- Training loop ----------------

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{EPOCHS} [train]",
    )

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        train_loss_sum += loss.item() * batch_size
        train_correct += (logits.argmax(dim=1) == labels).sum().item()
        train_total += batch_size

        progress.set_postfix(loss=f"{loss.item():.4f}")

    train_loss = train_loss_sum / train_total
    train_accuracy = train_correct / train_total

    # Validation: evaluate without updating model weights.
    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0

    with torch.inference_mode():
        for images, labels in tqdm(
            val_loader,
            desc=f"Epoch {epoch}/{EPOCHS} [val]",
        ):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            val_loss_sum += loss.item() * batch_size
            val_correct += (logits.argmax(dim=1) == labels).sum().item()
            val_total += batch_size

    val_loss = val_loss_sum / val_total
    val_accuracy = val_correct / val_total

    print(
        f"\nEpoch {epoch}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Train accuracy: {train_accuracy:.2%} | "
        f"Val loss: {val_loss:.4f} | "
        f"Val accuracy: {val_accuracy:.2%}"
    )

    with history_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            epoch,
            f"{train_loss:.6f}",
            f"{train_accuracy:.6f}",
            f"{val_loss:.6f}",
            f"{val_accuracy:.6f}",
        ])

    # Save the best checkpoint according to validation accuracy.
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        epochs_without_improvement = 0

        checkpoint_path = CHECKPOINT_DIR / "best_cnn.pth"
        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_dataset.class_to_idx,
            "epoch": epoch,
            "val_accuracy": val_accuracy,
            "val_loss": val_loss,
        }, checkpoint_path)

        print(f"Saved best checkpoint: {checkpoint_path}")
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(f"Early stopping after epoch {epoch}.")
        break

print("\nTraining finished.")
print(f"Best validation accuracy: {best_val_accuracy:.2%}")
print(f"Checkpoint: {CHECKPOINT_DIR / 'best_cnn.pth'}")
print(f"Training history: {history_path}")
print("The original test set was not used.")
