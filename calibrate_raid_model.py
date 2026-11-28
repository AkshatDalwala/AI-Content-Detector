
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer

ROOT = Path(__file__).resolve().parent
VAL_PATH = ROOT / "data" / "raid" / "processed" / "raid_val.jsonl"
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"
OUTPUT_PATH = ROOT / "checkpoints" / "raid_temperature.json"


class ValidationDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.items = []

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                encoded = tokenizer.encode(record["text"])
                self.items.append((
                    encoded["input_ids"],
                    encoded["attention_mask"],
                    int(record["label"]),
                ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        ids, mask, label = self.items[index]
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CustomTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model = CustomTextTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = DataLoader(
        ValidationDataset(VAL_PATH, tokenizer),
        batch_size=64,
        shuffle=False,
    )

    logits_list = []
    labels_list = []

    with torch.inference_mode():
        for ids, masks, labels in loader:
            logits = model(ids.to(device), masks.to(device))
            logits_list.append(logits.cpu())
            labels_list.append(labels)

    logits = torch.cat(logits_list).double()
    labels = torch.cat(labels_list).long()

    original_loss = F.cross_entropy(logits, labels).item()
    original_accuracy = (
        logits.argmax(dim=1) == labels
    ).double().mean().item()

    # Optimize log-temperature so temperature remains positive.
    log_temperature = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.1,
        max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp()
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)

    temperature = log_temperature.detach().exp().item()
    calibrated_loss = F.cross_entropy(logits / temperature, labels).item()
    calibrated_accuracy = (
        (logits / temperature).argmax(dim=1) == labels
    ).double().mean().item()

    result = {
        "temperature": temperature,
        "validation_examples": len(labels),
        "validation_loss_before": original_loss,
        "validation_loss_after": calibrated_loss,
        "validation_accuracy_before": original_accuracy,
        "validation_accuracy_after": calibrated_accuracy,
        "method": "temperature_scaling",
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nRAID TEMPERATURE CALIBRATION")
    print("=" * 42)
    print(f"Validation examples: {len(labels):,}")
    print(f"Learned temperature: {temperature:.6f}")
    print(f"Validation loss before: {original_loss:.6f}")
    print(f"Validation loss after:  {calibrated_loss:.6f}")
    print(f"Validation accuracy before: {original_accuracy * 100:.2f}%")
    print(f"Validation accuracy after:  {calibrated_accuracy * 100:.2f}%")
    print(f"Saved calibration: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
