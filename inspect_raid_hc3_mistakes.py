
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "logs" / "raid_on_hc3_error_analysis.csv"

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing analysis file: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    mistakes = df[df["correct"] == False].copy()

    print(f"Total examples: {len(df):,}")
    print(f"Misclassified examples: {len(mistakes):,}")
    print(f"Error rate: {len(mistakes) / len(df):.2%}")

    categories = {
        "Human predicted as AI": mistakes[
            (mistakes["label"] == 0) & (mistakes["prediction"] == 1)
        ],
        "AI predicted as Human": mistakes[
            (mistakes["label"] == 1) & (mistakes["prediction"] == 0)
        ],
    }

    for name, subset in categories.items():
        print(f"\n{'=' * 70}\n{name}: {len(subset):,}\n{'=' * 70}")

        # Show varied answer lengths rather than only the shortest samples.
        if not subset.empty:
            subset = subset.assign(
                word_group=pd.cut(
                    subset["words"],
                    bins=[0, 50, 100, 200, 500, float("inf")],
                    labels=["1-50", "51-100", "101-200", "201-500", "501+"],
                    include_lowest=True,
                )
            )
            sample = (
                subset.groupby("word_group", observed=False, group_keys=False)
                .head(2)
                .head(8)
            )

            for _, row in sample.iterrows():
                print(
                    f"\nTrue label: {'Human' if row['label'] == 0 else 'AI'}"
                    f" | Predicted: {'Human' if row['prediction'] == 0 else 'AI'}"
                    f" | Words: {int(row['words'])}"
                    f" | Tokens: {int(row['tokens'])}"
                )
                print(str(row["text"])[:1000].replace("\n", " "))
                print("-" * 50)

if __name__ == "__main__":
    main()
