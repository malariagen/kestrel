import csv
import gzip
import json
import sys

tsv_path = sys.argv[1]
out_path = sys.argv[2]
pairs_out_path = "gnomad_related_pairs.csv"

with gzip.open(tsv_path, mode="rt", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

hq_set = { row["s"] for row in rows if row["high_quality"].strip().lower() == "true" }

related_hq_samples = []
hq_pairs = {}

for row in rows:
    sample_id = row["s"]
    if sample_id not in hq_set:
        continue

    raw_rel = row.get("relatedness_inference", "").strip()

    rel_data = json.loads(raw_rel)
    related_list = rel_data.get("related_samples")

    has_hq_relative = False
    for rel in related_list:
        other_id = rel["s"]
        if other_id != sample_id and other_id in hq_set:
            has_hq_relative = True
            pair_key = tuple(sorted((sample_id, other_id)))
            if pair_key not in hq_pairs:
                hq_pairs[pair_key] = {
                    "sample1": pair_key[0],
                    "sample2": pair_key[1],
                    "kinship": rel.get("kin"),
                    "k0": rel.get("ibd0"),
                    "k1": rel.get("ibd1"),
                    "k2": rel.get("ibd2"),
                }

    if has_hq_relative:
        related_hq_samples.append(sample_id)

with open(out_path, mode="w", encoding="utf-8") as out:
  for sample in related_hq_samples:
    out.write(sample + "\n")

sorted_pairs = sorted(
    hq_pairs.values(),
    key=lambda p: (p["sample1"], p["sample2"]),
)

with open(pairs_out_path, mode="w", newline="", encoding="utf-8") as csv_out:
  writer = csv.DictWriter(csv_out, fieldnames=["sample1", "sample2", "kinship", "k0", "k1", "k2"])
  writer.writeheader()
  writer.writerows(sorted_pairs)

print(f"Wrote {len(related_hq_samples)} related high_quality samples to {out_path}")
print(f"Wrote {len(sorted_pairs)} unique related high_quality pairs to {pairs_out_path}")
