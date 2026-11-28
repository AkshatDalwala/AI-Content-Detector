
from pathlib import Path
import csv

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.image_detector.cnn import CustomImageCNN


DATA_DIR = Path("data/cifake")
CHECKPOINT_PATH = Path("checkpoints/best_cnn.pth")
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Evaluation device: {device}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ),
])

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=transform,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda"),
)

# Load the saved checkpoint.
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True,
)

saved_mapping = checkpoint["class_to_idx"]

if test_dataset.class_to_idx != saved_mapping:
    raise ValueError(
        f"Class mapping mismatch. Saved: {saved_mapping}; "
        f"test: {test_dataset.class_to_idx}"
    )

model = CustomImageCNN(num_classes=2).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_labels = []
all_predictions = []

with torch.inference_mode():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)

        logits = model(images)
        predictions = logits.argmax(dim=1).cpu().tolist()

        all_predictions.extend(predictions)
        all_labels.extend(labels.tolist())

# ImageFolder sorts alphabetically: FAKE=0, REAL=1.
class_names = [
    name for name, index in sorted(
        saved_mapping.items(), key=lambda item: item[1]
    )
]

accuracy = accuracy_score(all_labels, all_predictions)
matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
)

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    digits=4,
    zero_division=0,
)

print(f"\nCheckpoint epoch: {checkpoint['epoch']}")
print(f"Best validation accuracy: {checkpoint['val_accuracy']:.2%}")
print(f"Test images: {len(test_dataset):,}")
print(f"Test accuracy: {accuracy:.2%}")

print("\nConfusion matrix (rows=true, columns=predicted):")
print(f"Class order: {class_names}")
print(matrix)

print("\nClassification report:")
print(report)

# Save results for project documentation.
with (LOG_DIR / "cnn_test_report.txt").open(
    "w", encoding="utf-8"
) as file:
    file.write(f"Checkpoint epoch: {checkpoint['epoch']}\n")
    file.write(f"Test accuracy: {accuracy:.6f}\n")
    file.write(f"Class order: {class_names}\n\n")
    file.write("Confusion matrix (rows=true, columns=predicted):\n")
    file.write(str(matrix) + "\n\n")
    file.write(report)

with (LOG_DIR / "cnn_test_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow(["metric", "value"])
    writer.writerow(["test_accuracy", f"{accuracy:.6f}"])

    for class_name, metrics in classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    ).items():
        if isinstance(metrics, dict):
            for metric_name, value in metrics.items():
                writer.writerow([
                    f"{class_name}_{metric_name}",
                    f"{value:.6f}",
                ])

print("\nSaved reports:")
print("logs/cnn_test_report.txt")
print("logs/cnn_test_metrics.csv")
