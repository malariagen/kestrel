import argparse
import gzip
import hashlib
import os
import subprocess

from cyvcf2 import VCF
import numpy as np

import util
from util import ResourceTracker

def count_samples(path):
    vcf = VCF(path)
    samples = len(vcf.samples)
    vcf.close()
    return samples

def extract_freq(infile, outfile):
    print("Extracting frequencies from", infile)
    with gzip.open(infile, "rt") as fin, open(outfile, "w") as fout:
        header = fin.readline().strip().split()
        em_idx = header.index("knownEM")

        for line in fin:
            fields = line.strip().split()
            if fields:
                fout.write(f"{fields[em_idx]}\n")

def extract_samples(infile, outfile, samples_keep, samples_total):
    print("Extracting samples of interest from", infile)

    # Shortcut if we keep everything
    if samples_keep == samples_total:
        os.rename(infile, outfile)
        return

    BYTES_PER_SAMPLE = 3 * 8  # 3 doubles
    BLOCK_KEEP = samples_keep * BYTES_PER_SAMPLE
    BLOCK_TOTAL = samples_total * BYTES_PER_SAMPLE

    # Calculating all pairwise coeffs for pairs takes very long and is unnecessary
    # We only care about the family samples
    with gzip.open(infile, "rb") as fin, gzip.open(outfile, "wb") as fout:
        while chunk := fin.read(BLOCK_TOTAL):
            fout.write(chunk[:BLOCK_KEEP])

def calculate(rep_dir, seed_seq, threads, samples_keep, field, maf):

    rng = np.random.default_rng(seed_seq)

    depth_dirs = util.list_dirs(rep_dir)

    for depth_dir in depth_dirs:
        print(f"Calculating {depth_dir}...")

        samples_total = count_samples(f"{depth_dir}/GL.vcf.gz")

        # -1 means keep all samples
        if samples_keep == -1:
            samples_keep = samples_total

        seed = rng.integers(low=1, high=2**31)
        # https://popgen.dk/angsd/index.php/Allele_Frequencies
        # https://popgen.dk/angsd/index.php/Major_Minor
        # https://popgen.dk/angsd/index.php/Genotype_Likelihoods
        angsd = ["angsd", f"-vcf-{field.lower()}", f"{depth_dir}/GL.vcf.gz", "-P", f"{threads}", "-nInd", f"{samples_total}", "-doMajorMinor", "1", "-doMaf", "1", "-doGlf", "3", "-out", f"{depth_dir}/GL-angsd"]
        print(" ".join(angsd))
        subprocess.run(angsd, check=True, text=True, capture_output=True)

        extract_freq(f"{depth_dir}/GL-angsd.mafs.gz", f"{depth_dir}/angsd-freq.txt")
        extract_samples(f"{depth_dir}/GL-angsd.glf.gz", f"{depth_dir}/GL-angsd-{samples_keep}.glf.gz", samples_keep, samples_total)

        seed = rng.integers(low=1, high=2**31)
        ngsrelate = ["ngsRelate", "-g", f"{depth_dir}/GL-angsd-{samples_keep}.glf.gz", "-n", f"{samples_keep}", "-f", f"{depth_dir}/angsd-freq.txt", "-O", f"{depth_dir}/ngsrelate.tsv", "-l", str(maf), "-r", str(seed), "-p", f"{threads}"]
        ngs_cmd = " ".join(ngsrelate)
        print(ngs_cmd)
        with open(f"{depth_dir}/ngsrelate.out", "w") as f:
            f.write(ngs_cmd + "\n")
            f.flush()
            subprocess.run(ngsrelate, check=True, stdout=f, stderr=f)

        kestrel = ["kestrel", "-s", f"{samples_keep}", "-m", str(maf), "-t", f"{threads}", "-f", field, f"{depth_dir}/GL.vcf.gz", f"{depth_dir}/kestrel.tsv"]
        print(" ".join(kestrel))
        with open(f"{depth_dir}/kestrel.out", "w") as f:
            subprocess.run(kestrel, check=True, stdout=f, stderr=f)

if __name__ == '__main__':

    random_seed = 0x1fab56ee315a6aeb7cb4c58c7a85bb61

    p = argparse.ArgumentParser()
    p.add_argument("dir", type=str, help="VCF file directory")
    p.add_argument("-f", "--field", type=str, default="GL", help="genotype likelihood field")
    p.add_argument("-s", "--seed", type=int, default=random_seed, help="random seed")
    p.add_argument("-m", "--maf", type=float, default=0.01, help="minimum allele frequency")
    p.add_argument("-t", "--threads", type=int, default=os.cpu_count(), help="number of threads to use for simulations")
    p.add_argument("-k", "--samples-keep", type=int, default=-1, help="number of samples to keep for analysis")

    args = p.parse_args()

    digest = hashlib.shake_128(args.dir.encode("utf-8")).digest(16)
    context_seed = int.from_bytes(digest)

    # https://numpy.org/doc/stable/reference/random/parallel.html#seedsequence-spawning
    seed_seq = np.random.SeedSequence([context_seed, args.seed])

    rep_dirs = util.list_dirs(args.dir)

    with ResourceTracker():
        for (rep_dir, seq) in zip(rep_dirs, seed_seq.spawn(len(rep_dirs))):
            calculate(rep_dir, seq, args.threads, args.samples_keep, args.field, args.maf)


# angsd -vcf-gl AnoGam-2L-GL.vcf.bgz -domajorminor 1 -domaf 1 -doGlf 3 -out sim
# zcat sim.mafs.gz | cut -f5 | sed 1d > freqs.txt
# then only keep the first 16 samples and calculate pair-wise for that
# ngsRelate -g sim.glf.gz -n 516 -f freqs.txt -O newres -l 0.0

