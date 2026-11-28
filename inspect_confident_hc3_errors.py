
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "logs" / "prediction_confidence_analysis.csv"
OUTPUT = ROOT / "logs" / "confident_hc3_errors.csv"


def main():
    df = pd.read_csv(INPUT)

    hc3 = df[df["dataset"] == "HC3"].copy()
    hc3["correct"] = hc3["correct"].astype(str).str.lower().eq("true")

    errors = hc3[~hc3["correct"]].copy()
    errors = errors.sort_values("confidence", ascending=False).head(20)

    if errors.empty:
        print("No HC3 errors found.")
        return

    errors["true_label"] = errors["label"].map({0: "Human", 1: "AI"})
    errors["predicted_label"] = errors["prediction"].map(
        {0: "Human", 1: "AI"}
    )

    for index, row in enumerate(errors.itertuples(index=False), start=1):
        print("\n" + "=" * 80)
        print(
            f"{index}. True: {row.true_label} | "
            f"Predicted: {row.predicted_label} | "
            f"Confidence: {row.confidence:.2%}"
        )
        print(row.text[:900].replace("\n", " "))

    errors.to_csv(OUTPUT, index=False, encoding="utf-8")
    print(f"\nSaved top 20 confident errors to: {OUTPUT}")


if __name__ == "__main__":
    main()
