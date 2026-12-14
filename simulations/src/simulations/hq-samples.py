import csv
import gzip
import json
import sys

tsv_path = sys.argv[1]
out_path = "high_quality_samples.txt"
pops = sys.argv[2:]

with gzip.open(tsv_path, mode="rt", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

pop_samples = dict()
for row in rows:
    sample = row["s"]
    if row["high_quality"].strip().lower() == "true":

        meta_str = row.get("hgdp_tgp_meta").strip()
        meta = json.loads(meta_str)
        pop = meta["population"]
        if pop not in pop_samples:
            pop_samples[pop] = [sample]
        else:
            pop_samples[pop].append(sample)

hq_samples = set()
for samples in pop_samples.values():
    hq_samples.update(samples)

with open(out_path, mode="w", encoding="utf-8") as out:
  for sample in sorted(hq_samples):
    out.write(sample + "\n")

with open("CEU.txt", mode="w", encoding="utf-8") as out:
  for sample in sorted(pop_samples["CEU"]):
    out.write(sample + "\n")

with open("PJL.txt", mode="w", encoding="utf-8") as out:
  for sample in sorted(pop_samples["PJL"]):
    out.write(sample + "\n")

print(f"Wrote {len(hq_samples)} high_quality samples to {out_path}")

