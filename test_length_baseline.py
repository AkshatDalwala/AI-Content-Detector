
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent

RAID_TRAIN = ROOT / "data" / "raid" / "processed" / "raid_train.jsonl"
RAID_TEST = ROOT / "data" / "raid" / "processed" / "raid_test.jsonl"
HC3_TRAIN = ROOT / "data" / "text" / "processed" / "train.csv"
HC3_TEST = ROOT / "data" / "text" / "processed" / "test.csv"


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                if isinstance(row.get("text"), str) and row.get("label") in (0, 1):
                    records.append((row["text"], int(row["label"])))
    return pd.DataFrame(records, columns=["text", "label"])


def load_csv(path):
    df = pd.read_csv(path).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df[df["label"].isin([0, 1])][["text", "label"]].reset_index(drop=True)


def features(df):
    words = df["text"].str.split().str.len().to_numpy()
    return np.log1p(words).reshape(-1, 1)


def evaluate(name, model, df):
    y_true = df["label"].to_numpy()
    y_pred = model.predict(features(df))
    print(
        f"{name:<34} "
        f"Accuracy={accuracy_score(y_true, y_pred):.2%}  "
        f"Macro-F1={f1_score(y_true, y_pred, average='macro'):.4f}"
    )


def main():
    raid_train = load_jsonl(RAID_TRAIN)
    raid_test = load_jsonl(RAID_TEST)
    hc3_train = load_csv(HC3_TRAIN)
    hc3_test = load_csv(HC3_TEST)

    # A shallow tree learns a few length-based decision boundaries.
    raid_model = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=100, random_state=42
    )
    hc3_model = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=100, random_state=42
    )

    raid_model.fit(features(raid_train), raid_train["label"])
    hc3_model.fit(features(hc3_train), hc3_train["label"])

    print("LENGTH-ONLY BASELINE")
    print("=" * 78)
    print("No text content is used; only log(1 + word count).")
    print(f"RAID training majority-class baseline: {max(raid_train['label'].mean(), 1-raid_train['label'].mean()):.2%}")
    print(f"HC3 training majority-class baseline:  {max(hc3_train['label'].mean(), 1-hc3_train['label'].mean()):.2%}")
    print()

    evaluate("RAID length model -> RAID test", raid_model, raid_test)
    evaluate("RAID length model -> HC3 test", raid_model, hc3_test)
    evaluate("HC3 length model -> HC3 test", hc3_model, hc3_test)


if __name__ == "__main__":
    main()
