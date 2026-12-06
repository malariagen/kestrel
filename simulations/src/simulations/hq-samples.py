import csv
import gzip
import json
import sys

tsv_path = sys.argv[1]
out_path = sys.argv[2]

with gzip.open(tsv_path, mode="rt") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

hq_set = { row["s"] for row in rows if row["high_quality"].strip().lower() == "true" }

related_hq_samples = []
for row in rows:
    sample_id = row["s"]
    if sample_id not in hq_set:
        continue

    raw_rel = row.get("relatedness_inference", "").strip()

    rel_data = json.loads(raw_rel)
    related_list = rel_data.get("related_samples")

    if any(rel["s"] != sample_id and rel["s"] in hq_set for rel in related_list):
        related_hq_samples.append(sample_id)

with open(out_path, mode="w") as out:
    for sample in related_hq_samples:
        out.write(sample + "\n")

print(f"Wrote {len(related_hq_samples)} related high_quality samples to {out_path}")
