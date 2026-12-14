import argparse
import gzip
import hashlib
import os
import subprocess

import numpy as np

import util
from util import ResourceTracker

def calculate(rep_dir, seed_seq, threads):

    rng = np.random.default_rng(seed_seq)

    print(f"Calculating {rep_dir}...")

    seed = rng.integers(low=1, high=2**31)
    ngsrelate = ["ngsRelate", "-h", f"{rep_dir}/GT.vcf.bgz", "-O", f"{rep_dir}/ngsrelate.tsv", "-T", "GT", "-l", "0.01", "-r", str(seed), "-p", f"{threads}"]
    ngs_cmd = " ".join(ngsrelate)
    print(ngs_cmd)
    with open(f"{rep_dir}/ngsrelate.out", "w") as f:
        f.write(ngs_cmd + "\n")
        f.flush()
        subprocess.run(ngsrelate, check=True, stdout=f, stderr=f)

    # Must build the gt-sqp branch for this to work
    kestrel = ["kestrel-gt-sqp", "-m", "0.01", "-t", f"{threads}", "-f", "GT", f"{rep_dir}/GT.vcf.bgz", f"{rep_dir}/kestrel.tsv"]
    print(" ".join(kestrel))
    with open(f"{rep_dir}/kestrel.out", "w") as f:
        subprocess.run(kestrel, check=True, stdout=f, stderr=f)

if __name__ == '__main__':

    random_seed = 0x7b6487444a601ababb499d55df9816cd

    p = argparse.ArgumentParser()
    p.add_argument("dir", type=str, help="VCF file directory")
    p.add_argument("-s", "--seed", type=int, default=random_seed, help="random seed")
    p.add_argument("-t", "--threads", type=int, default=os.cpu_count(), help="number of threads to use for simulations")

    args = p.parse_args()

    digest = hashlib.shake_128(args.dir.encode("utf-8")).digest(16)
    context_seed = int.from_bytes(digest)

    # https://numpy.org/doc/stable/reference/random/parallel.html#seedsequence-spawning
    seed_seq = np.random.SeedSequence([context_seed, args.seed])

    rep_dirs = util.list_dirs(args.dir)

    with ResourceTracker():
        for (rep_dir, seq) in zip(rep_dirs, seed_seq.spawn(len(rep_dirs))):
            calculate(rep_dir, seq, args.threads)

