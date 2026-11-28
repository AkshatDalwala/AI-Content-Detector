
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

DATASETS = {
    "RAID test": ROOT / "logs" / "raid_test_predictions.csv",
    "HC3 test": ROOT / "logs" / "raid_on_hc3_error_analysis.csv",
}

GROUPS = [
    ("1-50", 1, 50),
    ("51-100", 51, 100),
    ("101-200", 101, 200),
    ("201-500", 201, 500),
    ("501+", 501, float("inf")),
]


def load_dataset(name, path):
    if not path.exists():
        raise FileNotFoundError(f"{name} file not found: {path}")

    df = pd.read_csv(path)

    required = {"label", "prediction", "words"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")

    df = df.dropna(subset=["label", "prediction", "words"]).copy()
    df["label"] = df["label"].astype(int)
    df["prediction"] = df["prediction"].astype(int)
    df["words"] = df["words"].astype(int)
    return df


def percentage(mask):
    return 100 * mask.mean() if len(mask) else float("nan")


def main():
    all_results = []

    for dataset_name, path in DATASETS.items():
        df = load_dataset(dataset_name, path)

        print(f"\n{dataset_name.upper()}")
        print("=" * 105)
        print(
            f"{'Words':<12}{'N':>7}"
            f"{'Actual Human':>15}{'Actual AI':>12}"
            f"{'Pred Human':>13}{'Pred AI':>11}{'Accuracy':>12}"
        )

        for group_name, low, high in GROUPS:
            part = df[(df["words"] >= low) & (df["words"] <= high)]

            if part.empty:
                continue

            actual_human = percentage(part["label"] == 0)
            actual_ai = percentage(part["label"] == 1)
            predicted_human = percentage(part["prediction"] == 0)
            predicted_ai = percentage(part["prediction"] == 1)
            accuracy = percentage(part["label"] == part["prediction"])

            print(
                f"{group_name:<12}{len(part):>7,}"
                f"{actual_human:>14.2f}%{actual_ai:>11.2f}%"
                f"{predicted_human:>12.2f}%{predicted_ai:>10.2f}%"
                f"{accuracy:>11.2f}%"
            )

            all_results.append({
                "dataset": dataset_name,
                "length_group": group_name,
                "count": len(part),
                "actual_human_pct": actual_human,
                "actual_ai_pct": actual_ai,
                "predicted_human_pct": predicted_human,
                "predicted_ai_pct": predicted_ai,
                "accuracy_pct": accuracy,
            })

    output = ROOT / "logs" / "prediction_rate_comparison.csv"
    pd.DataFrame(all_results).to_csv(output, index=False)

    print(f"\nComparison saved to: {output}")


if __name__ == "__main__":
    main()
