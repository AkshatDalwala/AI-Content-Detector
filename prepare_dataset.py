
from pathlib import Path
import random
import shutil

# Dataset locations
ROOT = Path("data/cifake")
TRAIN_DIR = ROOT / "train"
VAL_DIR = ROOT / "val"

CLASSES = ["REAL", "FAKE"]
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VALIDATION_RATIO = 0.10
RANDOM_SEED = 42


def main():
    # Prevent accidentally splitting the dataset more than once.
    if VAL_DIR.exists():
        raise FileExistsError(
            f"{VAL_DIR} already exists. "
            "Stopping to prevent an accidental second split."
        )

    for class_name in CLASSES:
        if not (TRAIN_DIR / class_name).is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {TRAIN_DIR / class_name}"
            )

    random.seed(RANDOM_SEED)
    moved_total = 0

    for class_name in CLASSES:
        source_dir = TRAIN_DIR / class_name
        destination_dir = VAL_DIR / class_name

        images = sorted(
            p for p in source_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )

        if len(images) < 10:
            raise ValueError(
                f"Not enough images in {source_dir}: {len(images)}"
            )

        random.shuffle(images)
        validation_count = max(1, round(len(images) * VALIDATION_RATIO))
        selected = images[:validation_count]

        destination_dir.mkdir(parents=True, exist_ok=True)

        for image_path in selected:
            target = destination_dir / image_path.name

            if target.exists():
                raise FileExistsError(f"File already exists: {target}")

            shutil.move(str(image_path), str(target))

        moved_total += len(selected)
        print(
            f"{class_name}: {len(images) - len(selected)} training, "
            f"{len(selected)} validation"
        )

    print(f"\nTotal moved to validation: {moved_total}")
    print("Original test directory was not changed.")


if __name__ == "__main__":
    main()
