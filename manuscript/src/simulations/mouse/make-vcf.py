import argparse
import subprocess
import os

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Copy your reference files to /dev/shm so it's faster to load (already in memory)
REF = "/dev/shm/GRCm38.fa"

def write_bam_list(bam_dir: Path, bam_list_path: str):
    bams = sorted(str(p) for p in bam_dir.glob("*.bam"))
    with open(bam_list_path, "w") as ofile:
        for bam in bams:
            ofile.write(str(bam) + "\n")

def make_vcf(chrom: str):

    tmpvcf = f"vcf/chr{chrom}.vcf.bgz.tmp"
    vcf = f"vcf/chr{chrom}.vcf.bgz"

    # https://samtools.github.io/bcftools/howtos/variant-calling.html
    # This matches the quality filters in the paper for the 30x sequencing
    pileup = [
        "bcftools", "mpileup",
        "-I",
        "-f", REF,
        "-r", chrom,
        "-T", "targets.tsv.gz",
        "-b", "bam_list.txt",
        "-q", "20",
        "-Q", "20",
        "-a", "FORMAT/DP,FORMAT/AD",
        "-Oz",
        "-o", tmpvcf
    ]
    print(" ".join(pileup))
    subprocess.run(pileup, check=True, text=True, capture_output=True)

    # Prevents partially written files if the pileup was cancelled
    os.rename(tmpvcf, vcf)

if __name__ == '__main__':

    p = argparse.ArgumentParser()
    p.add_argument("bams", type=str, help="bam dir")
    p.add_argument("-t", "--threads", type=int, default=4, help="number of threads run in parallel")

    args = p.parse_args()

    Path("vcf").mkdir(exist_ok=True)

    write_bam_list(Path(args.bams), "bam_list.txt")

    #chroms = list(range(1, 20))
    chroms = [1]

    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = [executor.submit(make_vcf, str(chrom)) for chrom in chroms]
        for f in as_completed(futures):
            f.result()
