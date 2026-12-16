import argparse
import subprocess
#from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tempfile import TemporaryDirectory

import pandas as pd
from tqdm import tqdm

# Copy your reference files to /dev/shm so it's faster to load (already in memory)
REF = "/dev/shm/GRCm38.fa"

def load_samples(metadata_path: str) -> list[tuple[str, str, str]]:
    df = pd.read_csv(metadata_path, sep='\t', dtype=str)

    df["sample"] = df["title"].str.split().str[5]

    df.sort_values(by="accession")

    return list(zip(df["accession"].str.strip(), df["platform"].str.strip(), df["sample"].str.strip()))

def process_sample(srr: str, platform: str, sample: str, threads: int, tmpdir: str):
    bam = Path(f"bam/{srr}.markdup.bam")
    bai = Path(f"bam/{srr}.markdup.bam.bai")

    if bam.exists():
        qc = subprocess.run(["samtools", "quickcheck", str(bam)], capture_output=True)
        if qc.returncode == 0:
            # Nothing to do, already done
            return

    rg = f"@RG\\tID:{srr}\\tSM:{sample}\\tPL:{platform}"
    # https://www.htslib.org/workflow/fastq.html
    cmd_bwa = ["minibwa", "map", "-t", str(threads), "-x", "sr", "-R", rg, REF, f"fastq/{srr}_1.fastq.gz", f"fastq/{srr}_2.fastq.gz"]
    # The intermediate steps use uncompressed output
    cmd_fixmate = ["samtools", "fixmate", "-u", "-m", "-@", str(threads), "-", "-"]
    # tmpdir should be mounted to RAM
    cmd_sort = [ "samtools", "sort", "-u", "-@", str(threads), "-T", tmpdir, "-"]
    cmd_markdup = [ "samtools", "markdup", "-@", str(threads), "-T", tmpdir, "-", str(bam)]

    procs = []
    try:
        p1 = subprocess.Popen(cmd_bwa, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        procs.append(p1)

        p2 = subprocess.Popen(cmd_fixmate, stdin=p1.stdout, stdout=subprocess.PIPE)
        p1.stdout.close()  # Allow SIGPIPE propagation if downstream exits early
        procs.append(p2)

        p3 = subprocess.Popen(cmd_sort, stdin=p2.stdout, stdout=subprocess.PIPE)
        p2.stdout.close()
        procs.append(p3)

        p4 = subprocess.Popen(cmd_markdup, stdin=p3.stdout)
        p3.stdout.close()
        procs.append(p4)

        # Wait from consumer to producer and check every exit code (set -o pipefail)
        codes = [p.wait() for p in reversed(procs)][::-1]
    except Exception:
        for p in procs:
            p.kill()
            p.wait()
        bam.unlink(missing_ok=True)
        raise

    if any(rc != 0 for rc in codes):
        bam.unlink(missing_ok=True)
        raise RuntimeError(f"Exit codes: minibwa={codes[0]}, fixmate={codes[1]}, sort={codes[2]}, markdup={codes[3]}")

    subprocess.run(["samtools", "quickcheck", str(bam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)

if __name__ == '__main__':

    p = argparse.ArgumentParser()
    p.add_argument("metadata", type=str, help="metadata of accessions and samples")
    p.add_argument("-t", "--threads", type=int, default=4, help="number of threads run in parallel")

    args = p.parse_args()

    Path("bam").mkdir(exist_ok=True)

    samples = load_samples(args.metadata)

    with TemporaryDirectory() as tmpdir, tqdm(samples) as pbar:
        for (srr, platform, sample) in pbar:
            pbar.set_description(f"Processing {srr}")
            process_sample(srr, platform, sample, args.threads, tmpdir)

