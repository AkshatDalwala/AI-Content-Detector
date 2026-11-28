
import json
import random
import re
from collections import defaultdict, Counter
from pathlib import Path

INPUT_FILE = Path("data/raid/raw/raid_full_clean.jsonl")
OUTPUT_DIR = Path("data/raid/processed")

SEED = 42
SPLIT_RATIOS = (0.80, 0.10, 0.10)


def normalize_text(text):
    return " ".join(text.casefold().split())


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing dataset: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # One normalized text is one group. Keep all labels to detect conflicts.
    groups = defaultdict(lambda: {"labels": set(), "records": []})
    input_rows = 0

    print("Reading RAID dataset...", flush=True)

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            text = record.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            label = record.get("label")
            if label not in (0, 1):
                continue

            key = normalize_text(text)
            if not key:
                continue

            groups[key]["labels"].add(label)
            groups[key]["records"].append({
                "text": text.strip(),
                "label": int(label),
                "domain": str(record.get("domain", "unknown")),
                "model": str(record.get("model", "unknown")),
            })
            input_rows += 1

    conflicting = {
        key for key, group in groups.items()
        if len(group["labels"]) > 1
    }

    usable_by_domain_label = defaultdict(list)
    conflicting_rows = 0

    for key, group in groups.items():
        if key in conflicting:
            conflicting_rows += len(group["records"])
            continue

        label = next(iter(group["labels"]))

        # Use one representative per exact-text group.
        # Domain is taken from that representative.
        record = group["records"][0]
        record["label"] = label
        usable_by_domain_label[(record["domain"], label)].append(record)

    print(f"Input records: {input_rows:,}")
    print(f"Unique normalized text groups: {len(groups):,}")
    print(f"Groups with conflicting labels: {len(conflicting):,}")
    print(f"Rows excluded for conflicting labels: {conflicting_rows:,}")

    # Balance human and AI records independently within each domain.
    selected = []
    domain_report = {}

    for domain in sorted({key[0] for key in usable_by_domain_label}):
        human = usable_by_domain_label[(domain, 0)][:]
        ai = usable_by_domain_label[(domain, 1)][:]

        rng.shuffle(human)
        rng.shuffle(ai)

        count = min(len(human), len(ai))
        if count == 0:
            continue

        selected.extend(human[:count])
        selected.extend(ai[:count])

        domain_report[domain] = {
            "human_available": len(human),
            "ai_available": len(ai),
            "selected_per_class": count,
            "selected_total": count * 2,
        }

    rng.shuffle(selected)

    # Split each domain/class separately, after deduplication and balancing.
    buckets = defaultdict(list)
    for record in selected:
        buckets[(record["domain"], record["label"])].append(record)

    splits = {"train": [], "val": [], "test": []}

    for bucket in buckets.values():
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = int(n * SPLIT_RATIOS[0])
        n_val = int(n * SPLIT_RATIOS[1])

        splits["train"].extend(bucket[:n_train])
        splits["val"].extend(bucket[n_train:n_train + n_val])
        splits["test"].extend(bucket[n_train + n_val:])

    for split_name, records in splits.items():
        rng.shuffle(records)
        output_file = OUTPUT_DIR / f"raid_{split_name}.jsonl"

        with output_file.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = []
    report.append("RAID PREPARATION REPORT")
    report.append("=" * 45)
    report.append(f"Input records: {input_rows:,}")
    report.append(f"Unique normalized groups: {len(groups):,}")
    report.append(f"Conflicting-label groups excluded: {len(conflicting):,}")
    report.append(f"Conflicting rows excluded: {conflicting_rows:,}")
    report.append(f"Selected balanced records: {len(selected):,}")

    for split_name, records in splits.items():
        counts = Counter(r["label"] for r in records)
        report.append(
            f"{split_name}: {len(records):,} records | "
            f"Human={counts[0]:,} | AI={counts[1]:,}"
        )

    report.append("\nBALANCE BY DOMAIN")
    for domain, stats in domain_report.items():
        report.append(
            f"{domain}: Human available={stats['human_available']:,}, "
            f"AI available={stats['ai_available']:,}, "
            f"selected per class={stats['selected_per_class']:,}"
        )

    report_text = "\n".join(report)
    report_file = OUTPUT_DIR / "raid_preparation_report.txt"
    report_file.write_text(report_text + "\n", encoding="utf-8")

    print("\n" + report_text)
    print(f"\nFiles saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
