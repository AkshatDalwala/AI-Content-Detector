
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "logs" / "raid_on_hc3_error_analysis.csv"
OUTPUT_PATH = ROOT / "logs" / "raid_on_hc3_length_groups.csv"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"File not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required = {"label", "prediction", "words"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["label", "prediction", "words"]).copy()
    df["label"] = df["label"].astype(int)
    df["prediction"] = df["prediction"].astype(int)
    df["words"] = df["words"].astype(int)

    groups = [
        ("1-50 words", 1, 50),
        ("51-100 words", 51, 100),
        ("101-200 words", 101, 200),
        ("201-500 words", 201, 500),
        ("501+ words", 501, float("inf")),
    ]

    print("RAID MODEL — HC3 ACCURACY BY TEXT LENGTH")
    print("=" * 90)
    print(
        f"{'Length group':<18}{'N':>7}{'Accuracy':>12}"
        f"{'Macro-F1':>12}{'Human recall':>15}{'AI recall':>12}"
    )

    results = []

    for name, lower, upper in groups:
        part = df[(df["words"] >= lower) & (df["words"] <= upper)]

        if part.empty:
            continue

        y_true = part["label"]
        y_pred = part["prediction"]

        human = part[part["label"] == 0]
        ai = part[part["label"] == 1]

        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
        human_recall = (
            (human["prediction"] == 0).mean()
            if not human.empty else float("nan")
        )
        ai_recall = (
            (ai["prediction"] == 1).mean()
            if not ai.empty else float("nan")
        )

        print(
            f"{name:<18}{len(part):>7,}{accuracy:>11.2%}"
            f"{macro_f1:>12.4f}{human_recall:>14.2%}"
            f"{ai_recall:>12.2%}"
        )

        results.append({
            "length_group": name,
            "count": len(part),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "human_recall": human_recall,
            "ai_recall": ai_recall,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

    print(f"\nTotal examples: {len(df):,}")
    print(f"Overall accuracy: {accuracy_score(df['label'], df['prediction']):.2%}")
    print(f"Saved results: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

