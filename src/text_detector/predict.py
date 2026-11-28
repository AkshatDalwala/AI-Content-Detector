
from pathlib import Path

import torch

from src.text_detector.tokenizer import CustomTokenizer
from src.text_detector.model import CustomTextTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VOCAB_FILE = PROJECT_ROOT / "models" / "text_vocab.json"
CHECKPOINT_FILE = (
    PROJECT_ROOT / "checkpoints" / "best_text_transformer.pth"
)


class TextDetector:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if not VOCAB_FILE.exists():
            raise FileNotFoundError(f"Vocabulary not found: {VOCAB_FILE}")

        if not CHECKPOINT_FILE.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {CHECKPOINT_FILE}"
            )

        self.tokenizer = CustomTokenizer.load(VOCAB_FILE)

        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=self.device,
            weights_only=True,
        )

        self.model = CustomTextTransformer(
            vocab_size=len(self.tokenizer.vocab),
            max_length=self.tokenizer.max_length,
            pad_id=self.tokenizer.pad_id,
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide non-empty text.")

        encoded = self.tokenizer.encode(text)

        input_ids = torch.tensor(
            [encoded["input_ids"]], dtype=torch.long
        ).to(self.device)

        attention_mask = torch.tensor(
            [encoded["attention_mask"]], dtype=torch.long
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(logits.float(), dim=1)[0]

        human_score = probabilities[0].item()
        ai_score = probabilities[1].item()

        return {
            "prediction": (
                "AI-generated"
                if ai_score >= human_score
                else "Human-written"
            ),
            "human_score": round(human_score * 100, 2),
            "ai_score": round(ai_score * 100, 2),
            "device": str(self.device),
        }


if __name__ == "__main__":
    detector = TextDetector()

    print(f"Model loaded on: {detector.device}")
    print("\nEnter text to analyze. Type 'exit' to stop.")

    while True:
        text = input("\nText: ").strip()

        if text.lower() == "exit":
            break

        try:
            result = detector.predict(text)
            print(f"Prediction: {result['prediction']}")
            print(f"Human score: {result['human_score']}%")
            print(f"AI score: {result['ai_score']}%")
        except ValueError as error:
            print(f"Error: {error}")
