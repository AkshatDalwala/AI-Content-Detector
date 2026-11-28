
import json
import os
import time
from collections import Counter
from datasets import load_dataset

OUTPUT = "data/raid/raw/raid_full.jsonl"
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

# Count records already saved so the download can resume.
existing = set()
if os.path.exists(OUTPUT):
    with open(OUTPUT, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                key = (row.get("source_id"), row.get("model"), row.get("domain"))
                existing.add(key)
            except json.JSONDecodeError:
                continue

print(f"Existing unique records: {len(existing):,}", flush=True)
print("Connecting to RAID stream...", flush=True)

dataset = load_dataset(
    "liamdugan/raid",
    name="raid",
    split="train",
    streaming=True
)

domains = Counter()
models = Counter()
saved = 0
scanned = 0
start = time.time()

with open(OUTPUT, "a", encoding="utf-8") as f:
    for row in dataset:
        scanned += 1
        text = row.get("generation")
        model = str(row.get("model") or "unknown")
        domain = str(row.get("domain") or "unknown")
        source_id = row.get("source_id")
        key = (source_id, model, domain)

        if not isinstance(text, str) or not text.strip():
            continue

        domains[domain] += 1
        models[model] += 1

        if key in existing:
            if scanned % 5000 == 0:
                print(f"Scanned: {scanned:,} | New records: {saved:,}", flush=True)
            continue

        record = {
            "text": text,
            "label": 0 if model.lower() == "human" else 1,
            "model": model,
            "domain": domain,
            "source_id": source_id,
            "attack": str(row.get("attack") or "unknown")
        }

        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        existing.add(key)
        saved += 1

        if scanned % 1000 == 0:
            f.flush()
            print(
                f"Scanned: {scanned:,} | New records: {saved:,} | "
                f"Total saved: {len(existing):,} | "
                f"Elapsed: {(time.time()-start)/60:.1f} min",
                flush=True
            )

print("\nStream finished.")
print(f"New records added: {saved:,}")
print(f"Unique records saved: {len(existing):,}")
print(f"File: {OUTPUT}")
print("Domains encountered:", dict(domains))
print("Models encountered:", dict(models))
