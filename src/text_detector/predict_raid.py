
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.text_detector.model import CustomTextTransformer
from src.text_detector.tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = ROOT / "models" / "raid_text_vocab.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "best_raid_text_transformer.pth"
CALIBRATION_PATH = ROOT / "checkpoints" / "raid_temperature.json"


class RAIDTextDetector:
    def __init__(self):
        for path in (VOCAB_PATH, CHECKPOINT_PATH, CALIBRATION_PATH):
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = CustomTokenizer.load(VOCAB_PATH)

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=True,
        )

        calibration = json.loads(
            CALIBRATION_PATH.read_text(encoding="utf-8")
        )
        self.temperature = float(calibration["temperature"])

        if self.temperature <= 0:
            raise ValueError("Calibration temperature must be positive.")

        self.model = CustomTextTransformer(
            **checkpoint["model_config"]
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        print(f"RAID model loaded on: {self.device}")
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
        print(f"Temperature: {self.temperature:.4f}")
        print("Calibrated scores are estimates, not proof of authorship.")

    @torch.inference_mode()
    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide non-empty text.")

        tokens = self.tokenizer.split_text(text)
        encoded = self.tokenizer.encode(text)

        input_ids = torch.tensor(
            [encoded["input_ids"]],
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.tensor(
            [encoded["attention_mask"]],
            dtype=torch.long,
            device=self.device,
        )

        logits = self.model(input_ids, attention_mask)
        probabilities = F.softmax(
            logits / self.temperature, dim=1
        )[0]

        human_score = probabilities[0].item()
        ai_score = probabilities[1].item()

        return {
            "prediction": (
                "AI-generated" if ai_score > human_score else "Human"
            ),
            "human_score": human_score,
            "ai_score": ai_score,
            "device": str(self.device),
            "input_tokens": min(
                len(tokens), self.tokenizer.max_length - 1
            ),
            "truncated": len(tokens) > self.tokenizer.max_length - 1,
        }


def main():
    detector = RAIDTextDetector()

    print("\nRAID TEXT DETECTOR")
    print("Enter text to classify, or type 'exit' to quit.")

    while True:
        try:
            text = input("\nText: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if text.casefold() in {"exit", "quit"}:
            break

        if not text:
            print("Please enter some text.")
            continue

        try:
            result = detector.predict(text)

            print(f"\nPrediction: {result['prediction']}")
            print(f"Human score: {result['human_score'] * 100:.2f}%")
            print(f"AI score: {result['ai_score'] * 100:.2f}%")
            print(f"Input tokens used: {result['input_tokens']}")
            print(f"Truncated: {result['truncated']}")
            print(f"Device: {result['device']}")
            print(
                "Note: Calibrated scores are not proof of authorship."
            )

        except Exception as exc:
            print(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
